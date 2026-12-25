//! What a chain hop owes its coordinator for each forward it handed on.
//!
//! A node that forwards a request id it RECEIVED is a hop of a chained run
//! (`verify_may_chain`, direct peer chaining): the coordinator waits on the
//! run as a whole and the hop holds no wait of its own. So a failure that
//! reaches the hop about its onward forward reaches nobody unless the hop
//! passes it on — and the coordinator then waits out the chain's deadline for
//! a failure known in milliseconds. Two such failures:
//!
//! - **This node could not deliver the onward forward** (no route, a seal
//!   that failed, no receipt acknowledgement, `OutboundFailure`): reported by
//!   `NetworkManager::fail_tensor_forward`, the one place a forward fails.
//! - **The next hop refused it** after acknowledging it — a forward whose seal
//!   did not open is answered on the connection it came in on
//!   (`pipeline_stream::refusal_for_undecryptable`), which is THIS node, not
//!   the coordinator. The next hop cannot answer the coordinator itself: the
//!   frame's `requester_node_id` is cleartext the seal did not authenticate,
//!   so a forger could make an honest hop refuse another node's request
//!   (FUTURE_WORK #305). This node recorded the coordinator when it handed
//!   the forward on, from a forward whose seal DID open.
//!
//! Both go through [`HopForwards::take_onward_failure`]: only an error, only
//! from the node this hop handed the request to, only about the step it
//! handed on (or naming none), and only once. What goes to the coordinator is
//! this node's own report — the same reason, answering the recorded step,
//! with no refusal type (the refusal's "send it again" is the next hop's
//! claim about the next hop's link, which the coordinator cannot act on: a
//! chained run resends nothing) — attributed to this node, a chain member the
//! coordinator's wait already accepts. Measured with `split_rig.sh
//! refusechain` (TinyLlama over B → C, C refusing one chained step): v0.3.244
//! dropped the refusal at B and the request took 45.8 s, its coordinator
//! timing the step out; with this, 1.5 s. Being step-named, the report may be
//! resent once after an `OutboundFailure` (`resend_lost_result`); the
//! coordinator's wait takes one copy and logs the other as moved on.
//!
//! A record is kept past the next hop's receipt acknowledgement (a refusal
//! comes after it) for as long as a forward may run, and then forgotten; a
//! newer forward for the same request replaces it. A streamed check
//! (`LayerForward::stream_seq`, handed down a chain since #318) is the one
//! exception: several of one request are out at once, each with its own
//! record, so a failure of the first is not lost when the second is handed on
//! — at most [`MAX_STREAM_RECORDS`] of one request, the newest. At most
//! [`MAX_HOP_FORWARDS`] are held in all: a peer choosing request ids cannot
//! grow this without bound.

//!
//! **A numbered check lost on the way to the next hop is handed on once more**
//! (#761), by this node, before anyone is told: the next hop runs a number once
//! (`daemon::state::forward_streams`), and only this node knows of the loss
//! while the checks behind it already wait there. Its copy is kept as long as a
//! loss is repaired at all ([`COPY_KEPT`]), all of them within
//! [`MOST_COPY_BYTES`].

use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use crate::types::{LayerForward, LayerResult, NetworkFinishReason, NodeId, ResultStep};

/// How long after it went a lost check is handed on again: the coordinator's
/// own limit for its first leg.
pub(super) const COPY_KEPT: Duration = crate::inference::pipeline::LOST_FORWARD_RESEND_WITHIN;

/// The most bytes of copies held at once, over every chain this node is a hop
/// of; the oldest go first. A flow's window of checks is under 10 MB.
pub(super) const MOST_COPY_BYTES: usize = 32 << 20;

/// How long a hop remembers a forward it handed on: as long as one may run
/// (`MAX_TENSOR_FORWARD_SECS`, request-response's own timeout). Past it the
/// coordinator's wait is over whatever the hop says.
pub(super) const HOP_FORWARD_KEEP: Duration = Duration::from_secs(super::MAX_TENSOR_FORWARD_SECS);

/// The most forwards a hop remembers at once — one per chained run this node
/// is a hop of. Past it the oldest record goes; it only means that run's
/// coordinator learns of a failure at its own deadline, as before #305.
pub(super) const MAX_HOP_FORWARDS: usize = 1024;

/// The most streamed checks of one request a hop remembers: as many as one
/// stream may hold at a node (`forward_streams::MAX_STREAM_CHUNKS_HERE`). A
/// coordinator keeps at most half that out, so an older record's check has
/// been answered or abandoned.
pub(super) const MAX_STREAM_RECORDS: usize =
    crate::daemon::state::forward_streams::MAX_STREAM_CHUNKS_HERE;

/// A record's key: the request, and the check's number in its stream (`None`
/// for every forward that is not a streamed check).
type HopKey = (uuid::Uuid, Option<u32>);

/// One forward this node handed on as a hop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct HopForward {
    /// The node waiting on the run — named by a forward whose seal opened.
    pub coordinator: NodeId,
    /// The node this hop handed the forward to.
    pub onward: NodeId,
    /// The forward handed on: what a failure must answer for the
    /// coordinator's wait to find it.
    pub step: ResultStep,
    pub sent_at: Instant,
}

/// The forwards this node handed on as a hop, by request id and stream number.
#[derive(Debug, Default)]
pub(super) struct HopForwards {
    by_request: HashMap<HopKey, HopForward>,
    /// The numbered checks handed on lately, oldest first.
    copies: VecDeque<HandedOn>,
}

/// A numbered check as it was handed on, and to which address.
#[derive(Debug)]
struct HandedOn {
    key: HopKey,
    at: Instant,
    to: Vec<u8>,
    forward: LayerForward,
}

impl HopForwards {
    /// Remember a forward handed on. A newer forward for the same request
    /// replaces the older one's record — a chained run sends its next step
    /// only once the last was answered — except a streamed check's, which is
    /// kept beside the others of its stream (module doc).
    pub(super) fn record(&mut self, request_id: uuid::Uuid, hop: HopForward) {
        let key = (request_id, hop.step.stream_seq);
        if hop.step.stream_seq.is_some() && !self.by_request.contains_key(&key) {
            let streamed: Vec<HopKey> = self
                .by_request
                .keys()
                .filter(|(id, seq)| *id == request_id && seq.is_some())
                .copied()
                .collect();
            if streamed.len() >= MAX_STREAM_RECORDS {
                self.forget_oldest(|k| streamed.contains(k));
            }
        }
        if !self.by_request.contains_key(&key) && self.by_request.len() >= MAX_HOP_FORWARDS {
            self.forget_oldest(|_| true);
        }
        self.by_request.insert(key, hop);
    }

    /// Keep a copy of `forward`, a check with a number, as it is handed on.
    pub(super) fn keep_a_copy(&mut self, to: &[u8], forward: &LayerForward, now: Instant) {
        if forward.stream_seq.is_none() || forward.activations.len() > MOST_COPY_BYTES {
            return;
        }
        self.copies.push_back(HandedOn {
            key: (forward.request_id, forward.stream_seq),
            at: now,
            to: to.to_vec(),
            forward: forward.clone(),
        });
        let mut held: usize = self
            .copies
            .iter()
            .map(|c| c.forward.activations.len())
            .sum();
        while let Some(oldest) = self.copies.front() {
            if held <= MOST_COPY_BYTES && now.saturating_duration_since(oldest.at) <= COPY_KEPT {
                break;
            }
            held -= oldest.forward.activations.len();
            self.copies.pop_front();
        }
    }

    /// The check whose loss `result` reports — this node's own word about its
    /// way to `sender`, the next hop — to be handed on again, and to which
    /// address. Taken: once. `None` for anything the next hop said itself.
    pub(super) fn take_the_lost(
        &mut self,
        sender: Option<&NodeId>,
        result: &LayerResult,
        now: Instant,
    ) -> Option<(Vec<u8>, LayerForward)> {
        if !result.locally_constructed
            || !matches!(result.finish_reason, Some(NetworkFinishReason::Error(_)))
        {
            return None;
        }
        let step = result.answers_step?;
        let key = (result.request_id, step.stream_seq);
        let hop = self.by_request.get(&key)?;
        if sender != Some(&hop.onward) || hop.step != step {
            return None;
        }
        let i = self.copies.iter().rposition(|c| c.key == key)?;
        let copy = self.copies.remove(i)?;
        (now.saturating_duration_since(copy.at) <= COPY_KEPT).then_some((copy.to, copy.forward))
    }

    fn forget_oldest(&mut self, among: impl Fn(&HopKey) -> bool) {
        let oldest = self
            .by_request
            .iter()
            .filter(|(k, _)| among(k))
            .min_by_key(|(_, h)| h.sent_at)
            .map(|(k, _)| *k);
        if let Some(k) = oldest {
            self.by_request.remove(&k);
        }
    }

    /// If `result`, received from `sender`, is a failure of a forward this
    /// node handed on, the record and the report owed to its coordinator.
    /// Taken: a forward's failure is passed on once.
    pub(super) fn take_onward_failure(
        &mut self,
        sender: Option<&NodeId>,
        result: &LayerResult,
    ) -> Option<(HopForward, LayerResult)> {
        let Some(NetworkFinishReason::Error(reason)) = &result.finish_reason else {
            return None;
        };
        // A streamed check's failure names its number; anything else is
        // about the request's one unstreamed record.
        let key = (
            result.request_id,
            result.answers_step.and_then(|s| s.stream_seq),
        );
        let hop = self.by_request.get(&key)?;
        if sender != Some(&hop.onward) {
            return None;
        }
        // A failure naming another step is about a forward this record no
        // longer describes (an older step, or one never handed on from here).
        if result.answers_step.is_some_and(|s| s != hop.step) {
            return None;
        }
        let hop = self.by_request.remove(&key)?;
        let report = LayerResult::error(result.request_id, reason.clone()).answering_step(hop.step);
        Some((hop, report))
    }

    /// Forget every record older than [`HOP_FORWARD_KEEP`]; how many went.
    pub(super) fn expire(&mut self, now: Instant) -> usize {
        self.copies
            .retain(|c| now.saturating_duration_since(c.at) <= COPY_KEPT);
        let before = self.by_request.len();
        self.by_request
            .retain(|_, h| now.saturating_duration_since(h.sent_at) < HOP_FORWARD_KEEP);
        before - self.by_request.len()
    }

    pub(super) fn len(&self) -> usize {
        self.by_request.len()
    }
}

#[cfg(test)]
mod tests {
    use super::super::relay::tests::relayed_forward;
    use super::*;

    fn node(b: u8) -> NodeId {
        NodeId([b; 32])
    }

    fn step(index_pos: u32) -> ResultStep {
        ResultStep {
            index_pos,
            layer_range: (14, 28),
            stream_seq: None,
        }
    }

    fn hop(at: Instant) -> HopForward {
        HopForward {
            coordinator: node(1),
            onward: node(3),
            step: step(40),
            sent_at: at,
        }
    }

    fn streamed(turn: u32) -> ResultStep {
        ResultStep {
            index_pos: 40 + turn * 3,
            layer_range: (14, 28),
            stream_seq: Some(turn),
        }
    }

    /// #318: a chain hop hands on several checks of one stream before the
    /// first is answered. The next hop refusing the FIRST still reaches the
    /// coordinator — with one record per request, handing on the second had
    /// replaced it and the refusal reached nobody.
    #[test]
    fn each_streamed_check_handed_on_keeps_its_own_record() {
        let mut hops = HopForwards::default();
        let rid = uuid::Uuid::new_v4();
        let t0 = Instant::now();
        for turn in 0..3 {
            hops.record(
                rid,
                HopForward {
                    step: streamed(turn),
                    sent_at: t0 + Duration::from_millis(turn as u64),
                    ..hop(t0)
                },
            );
        }
        let refusal =
            LayerResult::error(rid, "streamed check 0 was refused").answering_step(streamed(0));
        let (_, report) = hops
            .take_onward_failure(Some(&node(3)), &refusal)
            .expect("the first check's record is still there");
        assert_eq!(report.answers_step, Some(streamed(0)));
        assert_eq!(hops.len(), 2, "the others wait for their own answers");

        // One stream holds at most its window of records, the newest.
        for turn in 3..(3 + MAX_STREAM_RECORDS as u32) {
            hops.record(
                rid,
                HopForward {
                    step: streamed(turn),
                    sent_at: t0 + Duration::from_millis(turn as u64),
                    ..hop(t0)
                },
            );
        }
        assert_eq!(hops.len(), MAX_STREAM_RECORDS);
        let oldest = LayerResult::error(rid, "x").answering_step(streamed(1));
        assert!(hops.take_onward_failure(Some(&node(3)), &oldest).is_none());
        let newest =
            LayerResult::error(rid, "x").answering_step(streamed(2 + MAX_STREAM_RECORDS as u32));
        assert!(hops.take_onward_failure(Some(&node(3)), &newest).is_some());
    }

    /// A numbered check lost on the way to the next hop comes back once, to be
    /// handed on again; the next hop's own refusal of it, a check without a
    /// number, another step or a loss heard too late do not.
    #[test]
    fn a_lost_check_is_taken_back_once_to_be_handed_on_again() {
        let mut hops = HopForwards::default();
        let t0 = Instant::now();
        let rid = uuid::Uuid::new_v4();
        let check = |turn: Option<u32>| {
            let mut f = relayed_forward(rid);
            f.stream_seq = turn;
            f
        };
        let hand_on = |hops: &mut HopForwards, f: &LayerForward, at| {
            hops.record(
                rid,
                HopForward {
                    step: f.step(),
                    sent_at: at,
                    ..hop(at)
                },
            );
            hops.keep_a_copy(&[3, 3], f, at);
        };
        let lost = |f: &LayerForward| {
            LayerResult::error(rid, "OutboundFailure: gone").answering_step(f.step())
        };
        let from = node(3);
        let (first, second) = (check(Some(1)), check(Some(2)));
        hand_on(&mut hops, &first, t0);
        hand_on(&mut hops, &second, t0);

        let mut refused = lost(&first);
        refused.locally_constructed = false;
        assert!(
            hops.take_the_lost(Some(&from), &refused, t0).is_none(),
            "its own word"
        );
        assert!(
            hops.take_the_lost(Some(&node(9)), &lost(&first), t0)
                .is_none(),
            "another peer"
        );
        let (to, again) = hops
            .take_the_lost(Some(&from), &lost(&first), t0)
            .expect("the first");
        assert_eq!((to, again.stream_seq), (vec![3, 3], Some(1)));
        assert!(
            hops.take_the_lost(Some(&from), &lost(&first), t0).is_none(),
            "once"
        );
        assert!(
            hops.take_onward_failure(Some(&from), &lost(&first))
                .is_some(),
            "lost again, the coordinator is told"
        );
        let late = t0 + COPY_KEPT + Duration::from_millis(1);
        assert!(
            hops.take_the_lost(Some(&from), &lost(&second), late)
                .is_none(),
            "too late"
        );

        let plain = check(None);
        hand_on(&mut hops, &plain, t0);
        assert!(
            hops.take_the_lost(Some(&from), &lost(&plain), t0).is_none(),
            "no number"
        );
    }

    /// What is kept stays within its bytes, the oldest going first.
    #[test]
    fn copies_stay_within_their_bytes() {
        let mut hops = HopForwards::default();
        let t0 = Instant::now();
        for turn in 0..5 {
            let mut f = relayed_forward(uuid::Uuid::nil());
            f.stream_seq = Some(turn);
            f.activations = vec![0; MOST_COPY_BYTES / 4];
            hops.keep_a_copy(&[1], &f, t0);
        }
        let turns: Vec<_> = hops.copies.iter().map(|c| c.key.1).collect();
        assert_eq!(turns, [Some(1), Some(2), Some(3), Some(4)]);
    }

    /// The refusal the next hop sends back on the connection it came in on
    /// becomes this node's report to the coordinator: same reason, the step
    /// handed on, no refusal type — once.
    #[test]
    fn the_next_hops_refusal_is_passed_to_the_coordinator_once() {
        let mut hops = HopForwards::default();
        let rid = uuid::Uuid::new_v4();
        hops.record(rid, hop(Instant::now()));
        let refusal = LayerResult::error(rid, "Could not decrypt forward")
            .answering_step(step(40))
            .with_refusal(crate::types::ForwardRefusal::Undecryptable);

        let (to, report) = hops
            .take_onward_failure(Some(&node(3)), &refusal)
            .expect("passed on");
        assert_eq!(to.coordinator, node(1));
        assert_eq!(report.request_id, rid);
        assert_eq!(report.answers_step, Some(step(40)));
        assert_eq!(
            report.refusal, None,
            "the next hop's link is not the coordinator's to re-key"
        );
        assert!(matches!(
            &report.finish_reason,
            Some(NetworkFinishReason::Error(r)) if r == "Could not decrypt forward"
        ));
        assert!(
            hops.take_onward_failure(Some(&node(3)), &refusal).is_none(),
            "once"
        );
    }

    /// Only the node the forward went to, only a failure, only the step that
    /// went: anything else leaves the record where it is.
    #[test]
    fn nothing_else_is_passed_on() {
        let mut hops = HopForwards::default();
        let rid = uuid::Uuid::new_v4();
        hops.record(rid, hop(Instant::now()));
        let error = LayerResult::error(rid, "Peer departed");

        assert!(
            hops.take_onward_failure(Some(&node(9)), &error).is_none(),
            "a stranger"
        );
        assert!(
            hops.take_onward_failure(None, &error).is_none(),
            "unauthenticated"
        );
        let other_step = error.clone().answering_step(step(41));
        assert!(
            hops.take_onward_failure(Some(&node(3)), &other_step)
                .is_none(),
            "another step"
        );
        let mut success = LayerResult::error(rid, "x");
        success.finish_reason = None;
        assert!(
            hops.take_onward_failure(Some(&node(3)), &success).is_none(),
            "not a failure"
        );
        let other_request = LayerResult::error(uuid::Uuid::new_v4(), "x");
        assert!(hops
            .take_onward_failure(Some(&node(3)), &other_request)
            .is_none());

        assert_eq!(hops.len(), 1, "the record waits for its own failure");
        // A failure naming no step — an older next hop, or this node's own
        // delivery failure built before the step was known — still counts.
        assert!(hops.take_onward_failure(Some(&node(3)), &error).is_some());
    }

    /// A record outlives the receipt acknowledgement for as long as a forward
    /// may run, then goes; the map never holds more than its ceiling.
    #[test]
    fn records_expire_and_are_capped() {
        let mut hops = HopForwards::default();
        let t0 = Instant::now();
        let old = uuid::Uuid::new_v4();
        hops.record(old, hop(t0));
        assert_eq!(
            hops.expire(t0 + HOP_FORWARD_KEEP.saturating_sub(Duration::from_secs(1))),
            0
        );
        assert_eq!(hops.expire(t0 + HOP_FORWARD_KEEP), 1);

        let first = uuid::Uuid::new_v4();
        hops.record(first, hop(t0));
        for i in 1..MAX_HOP_FORWARDS + 10 {
            hops.record(
                uuid::Uuid::new_v4(),
                hop(t0 + Duration::from_millis(i as u64)),
            );
        }
        assert_eq!(hops.len(), MAX_HOP_FORWARDS);
        let error = LayerResult::error(first, "x");
        assert!(
            hops.take_onward_failure(Some(&node(3)), &error).is_none(),
            "the oldest went first"
        );
    }
}
