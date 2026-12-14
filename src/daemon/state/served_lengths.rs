//! The longest conversation a peer has REFUSED past for a model, kept a while —
//! a fact it stated, which outranks the ceiling it advertises (FUTURE_WORK #598).
//!
//! A peer advertises one ceiling for every model (`NodeCapability::
//! context_ceiling_tokens`: its `max_seq_len_override`, else the shipped default,
//! 65,536 since 2026-12-14),
//! but the window its worker LOADS a model with can be smaller: a worker shrinks
//! a context its memory cannot hold rather than refuse to load. Field report
//! (2026-12-13, v0.3.343): Australia's 12 GB card advertised 65,536; its worker
//! for Qwen3-30B-A3B loaded 8,192 positions. `/v1/models` listed the model at
//! 65,536 (OpenClaw sized its 40,191-token turns by it), the door's length check
//! (#590) and the planner both took the peer at its word, and every request was
//! handed to it whole, waited 20 s for its load and was refused at 8,192 — eight
//! times in a row, since the refusal barred the peer for that request only
//! (`blacklist_holder_for_request`).
//!
//! Learned here from the refusal itself (`error::served_context_refusal`'s
//! limit, written by the peer's worker from the window it loaded), and read only
//! through `SharedState::peer_served_context` — the one reading of what a peer
//! serves for a model, behind the listing, the door's check and the planner's
//! filter alike — as the lesser of the two figures.
//!
//! Prior art: path MTU discovery (RFC 1191 § 6.3) — a router's "fragmentation
//! needed" names the MTU it can carry, the sender keeps that figure for the path
//! and ages it out (10 minutes recommended) so a path that has grown is found
//! again. A worker's window changes the same way: when it unloads and loads
//! again with more memory free, or its owner raises the ceiling.

use std::time::{Duration, Instant};

use dashmap::DashMap;

use crate::types::{ModelId, NodeId};

/// How long a refused-at length is kept: RFC 1191's recommended PMTU aging,
/// and about as long as an idle worker stays loaded.
pub const KEPT_FOR: Duration = Duration::from_secs(10 * 60);

/// Lives on `state.metrics` beside the other per-peer measurements.
#[derive(Default)]
pub struct ServedLengths {
    refused_past: DashMap<(NodeId, ModelId), (usize, Instant)>,
}

impl ServedLengths {
    /// `node` refused a conversation as longer than the `limit` it serves for
    /// `model`. A lower limit replaces a higher one; each refusal restarts the
    /// aging.
    pub fn note_refused_past(&self, node: &NodeId, model: &ModelId, limit: usize) {
        self.note_refused_past_at(node, model, limit, Instant::now());
    }

    fn note_refused_past_at(&self, node: &NodeId, model: &ModelId, limit: usize, now: Instant) {
        self.refused_past
            .entry((node.clone(), model.clone()))
            .and_modify(|(kept, at)| {
                if limit <= *kept || now.duration_since(*at) >= KEPT_FOR {
                    *kept = limit;
                }
                *at = now;
            })
            .or_insert((limit, now));
    }

    /// The length `node` last refused past for `model`, while it is kept.
    pub fn refused_past(&self, node: &NodeId, model: &ModelId) -> Option<usize> {
        self.refused_past_as_of(node, model, Instant::now())
    }

    fn refused_past_as_of(&self, node: &NodeId, model: &ModelId, now: Instant) -> Option<usize> {
        let (limit, at) = *self.refused_past.get(&(node.clone(), model.clone()))?;
        (now.saturating_duration_since(at) < KEPT_FOR).then_some(limit)
    }

    /// Drop what has aged out (the health tick), so a departed peer's figures
    /// do not linger.
    pub fn evict_aged(&self) {
        let now = Instant::now();
        self.refused_past
            .retain(|_, (_, at)| now.saturating_duration_since(*at) < KEPT_FOR);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids() -> (NodeId, ModelId) {
        (NodeId([7u8; 32]), ModelId("m".into()))
    }

    /// A refusal is kept for `KEPT_FOR`, then forgotten — a worker loaded
    /// again with more room is found again.
    #[test]
    fn a_refused_length_is_kept_then_ages_out() {
        let lengths = ServedLengths::default();
        let (node, model) = ids();
        let then = Instant::now();
        lengths.note_refused_past_at(&node, &model, 8192, then);
        assert_eq!(lengths.refused_past_as_of(&node, &model, then), Some(8192));
        assert_eq!(
            lengths.refused_past_as_of(
                &node,
                &model,
                then + KEPT_FOR.saturating_sub(Duration::from_secs(1))
            ),
            Some(8192)
        );
        assert_eq!(
            lengths.refused_past_as_of(&node, &model, then + KEPT_FOR),
            None
        );
        assert_eq!(
            lengths.refused_past_as_of(&node, &ModelId("other".into()), then),
            None,
            "per model: the same machine may serve another model longer"
        );
    }

    /// While kept, the lower figure stands; once aged, a new refusal's own
    /// figure replaces it, higher or not.
    #[test]
    fn the_lower_refusal_stands_until_it_ages() {
        let lengths = ServedLengths::default();
        let (node, model) = ids();
        let then = Instant::now();
        lengths.note_refused_past_at(&node, &model, 4096, then);
        lengths.note_refused_past_at(&node, &model, 8192, then);
        assert_eq!(lengths.refused_past_as_of(&node, &model, then), Some(4096));
        let later = then + KEPT_FOR;
        lengths.note_refused_past_at(&node, &model, 8192, later);
        assert_eq!(lengths.refused_past_as_of(&node, &model, later), Some(8192));
    }
}
