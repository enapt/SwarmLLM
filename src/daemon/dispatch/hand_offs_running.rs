//! A hand-off this node is already running is not run a second time when the
//! SAME message arrives again (the #610 review, 2026-12-16).
//!
//! A relayed hand-off is sent again through another relay, or over the
//! circuit, when the relay leaves its hop unanswered
//! (`network::manager::relay::relay_hand_off_again`). That rests on "a relay
//! that leaves the hop unanswered forwarded nothing", which holds for a relay
//! that refused — not for one whose onward hop ended AFTER the target took the
//! message: the target acknowledged past the relay's hold
//! (`RELAY_ANSWER_WITHIN_SECS`), or a connection dropped between the target's
//! acknowledgement and the sender. The second copy is byte for byte the first
//! (`RelayedHandOff` keeps the message as sent), and admission keyed nothing
//! by the request id, so the target ran the reply twice: twice the work, and
//! two sampled streams under one id, which the requester's reassembler takes
//! by sequence number only — a reply spliced from two generations.
//!
//! So the target remembers, for each hand-off it runs, the sender and a digest
//! of the message, and a copy with the same id, sender and digest is taken and
//! left to the run already answering it. It is not refused: a refusal under
//! that id would fail the requester's reply while the first copy writes it.
//! A message under the same id that DIFFERS is run as before — a continued
//! reply can go back to the same peer under the same id
//! (`remote_generate::reply_stream_bound`), with a new prompt.
//!
//! Prior art: an idempotent receiver (Hohpe & Woolf, *Enterprise Integration
//! Patterns*: at-least-once delivery made exactly-once by the receiver
//! remembering what it handled) — and Stripe's idempotency keys, which serve a
//! repeated key once only when its parameters match the first request, and
//! treat a reused key with different parameters as a different request. Taken:
//! the key is the request id, the parameters are the message's digest.

use dashmap::mapref::entry::Entry;
use dashmap::DashMap;
use std::sync::Arc;

use crate::types::NodeId;

/// The hand-offs this node runs now: request id → the sender and the digest of
/// the message that started it.
pub(super) type HandOffsRunning = Arc<DashMap<uuid::Uuid, (NodeId, blake3::Hash)>>;

/// What admission does with a hand-off ([`claim`]).
#[must_use = "a Run holds the claim until the reply ends"]
pub(super) enum HandOff {
    /// Not running here: run it, holding this until the reply ends.
    Run(HandOffRun),
    /// The same message from the same sender is running here already: that
    /// run answers it.
    AlreadyRunning,
}

/// A hand-off's place in [`HandOffsRunning`], given back by `Drop` — so a
/// refusal at a later gate, an abort and a finish all return it. Holds no
/// place for a message another computer sent under an id this node runs for
/// someone else: the owner check refuses it (#512), and its end must not take
/// the running reply's place.
pub(super) struct HandOffRun {
    held: Option<(HandOffsRunning, uuid::Uuid, NodeId, blake3::Hash)>,
}

impl HandOffRun {
    fn holding(
        running: &HandOffsRunning,
        request_id: uuid::Uuid,
        sender: &NodeId,
        digest: blake3::Hash,
    ) -> Self {
        Self {
            held: Some((running.clone(), request_id, sender.clone(), digest)),
        }
    }
}

impl Drop for HandOffRun {
    fn drop(&mut self) {
        // Only its own entry: a continuation under the same id may have taken
        // the place since, and its run is still going.
        if let Some((running, request_id, sender, digest)) = self.held.take() {
            running.remove_if(&request_id, |_, held| held.0 == sender && held.1 == digest);
        }
    }
}

/// The digest a hand-off is recognised by: the message as it arrived, before
/// this node stamps anything on it.
pub(super) fn digest_of<T: serde::Serialize>(msg: &T) -> blake3::Hash {
    match serde_json::to_vec(msg) {
        Ok(bytes) => blake3::hash(&bytes),
        // A message that cannot be written out is never a repeat of one: a
        // digest of nothing matched with nothing else's would merge them.
        Err(_) => blake3::hash(uuid::Uuid::new_v4().as_bytes()),
    }
}

/// Take `request_id` for `sender`'s message with `digest`, or find that very
/// message already running here.
pub(super) fn claim(
    running: &HandOffsRunning,
    request_id: uuid::Uuid,
    sender: &NodeId,
    digest: blake3::Hash,
) -> HandOff {
    match running.entry(request_id) {
        Entry::Occupied(held) if held.get().0 != *sender => HandOff::Run(HandOffRun { held: None }),
        Entry::Occupied(held) if held.get().1 == digest => HandOff::AlreadyRunning,
        Entry::Occupied(mut held) => {
            held.insert((sender.clone(), digest));
            HandOff::Run(HandOffRun::holding(running, request_id, sender, digest))
        }
        Entry::Vacant(free) => {
            free.insert((sender.clone(), digest));
            HandOff::Run(HandOffRun::holding(running, request_id, sender, digest))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(b: u8) -> NodeId {
        NodeId([b; 32])
    }

    fn running() -> HandOffsRunning {
        Arc::new(DashMap::new())
    }

    /// The review's case: the relay let the hop go after the target took the
    /// message, so the sender's second relay delivers the same message again
    /// while the first copy runs. It must not run twice.
    #[test]
    fn the_same_message_again_while_it_runs_is_left_to_the_run() {
        let map = running();
        let id = uuid::Uuid::new_v4();
        let digest = digest_of(&("prompt", 160u32));
        let first = claim(&map, id, &node(1), digest);
        assert!(matches!(first, HandOff::Run(_)));
        assert!(matches!(
            claim(&map, id, &node(1), digest),
            HandOff::AlreadyRunning
        ));
        drop(first);
    }

    /// Once the run has ended its place is free: nothing is remembered past
    /// the reply.
    #[test]
    fn a_run_that_ended_leaves_nothing_behind() {
        let map = running();
        let id = uuid::Uuid::new_v4();
        let digest = digest_of(&"prompt");
        let first = claim(&map, id, &node(1), digest);
        drop(first);
        assert!(map.is_empty());
        assert!(matches!(claim(&map, id, &node(1), digest), HandOff::Run(_)));
    }

    /// A continued reply goes back under the same id with a new prompt: it is
    /// a different request and runs, and the earlier run's end does not take
    /// the continuation's place.
    #[test]
    fn a_different_message_under_the_same_id_runs_and_keeps_its_place() {
        let map = running();
        let id = uuid::Uuid::new_v4();
        let first = claim(&map, id, &node(1), digest_of(&"prompt"));
        let continued_digest = digest_of(&"prompt and what was streamed");
        let continued = claim(&map, id, &node(1), continued_digest);
        assert!(matches!(continued, HandOff::Run(_)));
        drop(first);
        assert_eq!(
            map.get(&id).map(|held| held.1),
            Some(continued_digest),
            "the earlier run's end must leave the continuation's place"
        );
        drop(continued);
        assert!(map.is_empty());
    }

    /// Another computer naming the id is not this sender's repeat (the owner
    /// check refuses it at admission, #512) — and its end leaves the running
    /// reply's place, so this sender's repeat is still recognised.
    #[test]
    fn the_same_message_from_another_sender_is_not_a_repeat_and_takes_no_place() {
        let map = running();
        let id = uuid::Uuid::new_v4();
        let digest = digest_of(&"prompt");
        let _first = claim(&map, id, &node(1), digest);
        let stranger = claim(&map, id, &node(2), digest);
        assert!(matches!(stranger, HandOff::Run(_)));
        drop(stranger);
        assert!(matches!(
            claim(&map, id, &node(1), digest),
            HandOff::AlreadyRunning
        ));
    }
}
