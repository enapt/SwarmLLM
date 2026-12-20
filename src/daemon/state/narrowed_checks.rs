//! The replies whose checks' hidden rows this node sends narrowed to peers
//! that read them (FUTURE_WORK #652, the coordinator half).
//!
//! A check (a decode step carrying guesses, a tree, a flow) sends a handful
//! of hidden-state rows each way every round; on the 27B's far split (TH →
//! AU → TH, 2026-12-20 field profile) ~38 KB a round at Q8_0, 25-100 ms of a
//! ~400 ms round. #647 narrows a PROMPT pass's rows; #650 measured the same
//! for decode rows and found the one cost: where a far-run stand-in
//! (`ngram_only_spec::FarRunGuesses`) learns the far run's Δ from the rows
//! that crossed, 5-bit noise is large next to Δ and it kept fewer guesses
//! (gotcha #1344). So an attempt narrows its checks only where no stand-in
//! may learn ([`SharedState::narrowing_checks`], taken ONLY by
//! `PipelineExecutor::execute`, dropped when the attempt ends), and the one
//! sender gate (`network::pipeline_stream::rows_as_read_by`) reads the mark —
//! no path that BUILDS a check (verify, stream, flow, chain) has to remember
//! it. A serving node never reads this: it narrows its answer and its onward
//! hop where the check it received ARRIVED narrowed, so the coordinator's
//! choice travels the chain with no new wire bit.
//!
//! Prior art: Petals sends every step's hidden states 8-bit blockwise
//! (arXiv 2209.01188); none found that keeps a learner's rows exact while
//! narrowing the rest.

use std::sync::Arc;

use dashmap::DashMap;

use super::SharedState;

/// The attempts in flight that narrow their checks, counted by request id —
/// two attempts of one request never run at once, but a count keeps one
/// attempt's end from taking back another's mark if they ever did. Kept in
/// `state.metrics.narrowed_checks`.
#[derive(Default)]
pub struct NarrowedChecks {
    replies: Arc<DashMap<uuid::Uuid, Marked>>,
}

/// A marked reply: the attempts holding its mark, and what its checks'
/// narrowed sends saved — told once, when the mark goes, so a field log
/// shows the mechanism fired (`docs/invariants/network.md` § "A check's rows
/// cross rotated where nothing learns from them").
#[derive(Default)]
struct Marked {
    holders: u32,
    sends: u64,
    built_bytes: u64,
    sent_bytes: u64,
}

/// Held while an attempt that narrows its checks runs: its mark stands
/// until it drops.
#[must_use = "the mark ends when this drops"]
pub struct NarrowingChecks {
    replies: Arc<DashMap<uuid::Uuid, Marked>>,
    request: uuid::Uuid,
}

impl Drop for NarrowingChecks {
    fn drop(&mut self) {
        let gone = self.replies.remove_if_mut(&self.request, |_, marked| {
            marked.holders = marked.holders.saturating_sub(1);
            marked.holders == 0
        });
        if let Some((request, marked)) = gone.filter(|(_, m)| m.sends > 0) {
            tracing::info!(
                target: "swarmllm::daemon::state::narrowed_checks",
                %request,
                sends = marked.sends,
                built_kb = marked.built_bytes / 1024,
                sent_kb = marked.sent_bytes / 1024,
                "DIAG: this reply's checks crossed at 5 bits to peers that read them"
            );
        }
    }
}

impl NarrowedChecks {
    fn mark(&self, request: uuid::Uuid) -> NarrowingChecks {
        self.replies.entry(request).or_default().holders += 1;
        NarrowingChecks {
            replies: self.replies.clone(),
            request,
        }
    }

    fn holds(&self, request: &uuid::Uuid) -> bool {
        self.replies.get(request).is_some_and(|m| m.holders > 0)
    }

    fn note_sent(&self, request: &uuid::Uuid, built: usize, sent: usize) {
        if let Some(mut marked) = self.replies.get_mut(request) {
            marked.sends += 1;
            marked.built_bytes += built as u64;
            marked.sent_bytes += sent as u64;
        }
    }
}

impl SharedState {
    /// Mark `request`'s checks narrowed until the returned guard drops.
    /// Taken ONLY by `PipelineExecutor::execute`, for an attempt no far-run
    /// stand-in may learn from.
    pub(crate) fn narrowing_checks(&self, request: uuid::Uuid) -> NarrowingChecks {
        self.metrics.narrowed_checks.mark(request)
    }

    /// Whether an attempt in flight here narrows `request`'s checks — read
    /// ONLY by the sender gate (`pipeline_stream::rows_as_read_by`).
    pub(crate) fn checks_narrowed(&self, request: &uuid::Uuid) -> bool {
        self.metrics.narrowed_checks.holds(request)
    }

    /// A check of `request` went out narrowed: `built` bytes as made, `sent`
    /// as they crossed — counted for the mark's one line at its end. Called
    /// ONLY by the sender gate (`pipeline_stream::as_this_peer_reads_it`); a
    /// serving node's sends count nothing, its requests unmarked here.
    pub(crate) fn note_check_narrowed(&self, request: &uuid::Uuid, built: usize, sent: usize) {
        self.metrics.narrowed_checks.note_sent(request, built, sent);
    }
}

#[cfg(test)]
mod tests {
    use super::NarrowedChecks;

    /// The mark stands while any attempt holding it runs, and goes with the
    /// last; another reply is never marked by it.
    #[test]
    fn a_reply_is_narrowed_while_an_attempt_holds_its_mark() {
        let checks = NarrowedChecks::default();
        let (request, other) = (uuid::Uuid::new_v4(), uuid::Uuid::new_v4());
        assert!(!checks.holds(&request));
        let first = checks.mark(request);
        let second = checks.mark(request);
        assert!(checks.holds(&request));
        assert!(!checks.holds(&other));
        drop(first);
        assert!(checks.holds(&request), "the second still holds it");
        checks.note_sent(&request, 9_000, 6_000);
        checks.note_sent(&other, 9_000, 6_000);
        assert_eq!(checks.replies.get(&request).map(|m| m.sends), Some(1));
        assert!(
            checks.replies.get(&other).is_none(),
            "an unmarked reply counts nothing"
        );
        drop(second);
        assert!(!checks.holds(&request));
        assert!(checks.replies.is_empty(), "nothing left behind");
    }
}
