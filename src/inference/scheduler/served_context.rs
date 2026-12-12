//! The longest conversation each part of a model can be run for by the
//! computers this node can reach NOW — one reading for what `/v1/models`
//! advertises (`api::openai::max_model_len_for`), for the request refused at
//! once when no route in reach serves its prompt, and for the plan that leaves
//! out a holder that has said it serves less (FUTURE_WORK #590).
//!
//! Before #590 the plan picked holders by speed alone and learned a holder's
//! limit only from its refusal, one holder at a time: a 28,089-token prompt was
//! refused "at most 8192" for layers 0-47 after 433 s, every holder's ceiling
//! having been advertised all along (field report, 2026-12-12).
//!
//! Prior art: vLLM refuses a prompt longer than `max_model_len` before it is
//! scheduled (`Processor::_validate_model_input`: "The decoder prompt (length
//! N) is longer than the maximum model length of M"), and OpenAI answers
//! `context_length_exceeded` at the door. A swarm has one limit per HOLDER, so
//! the door asks the holders' advertised limits, part by part.

use crate::daemon::SharedState;
use crate::types::{KeepAsked, ModelId, NodeId, ShardId};

/// A holder of one part this node can reach, and what it serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Holder {
    /// This node: its own setting, applied by its own worker (which shrinks
    /// a context that does not fit rather than refuse it).
    Here,
    /// A peer, and the longest conversation it has ADVERTISED it serves for
    /// this model (`SharedState::peer_served_context`). `None`: it has not
    /// said — an older build — which is unknown, never short.
    Peer(Option<usize>),
}

impl Holder {
    /// The holder `node` is, for `model_id`.
    pub(crate) fn of(shared: &SharedState, node: &NodeId, model_id: &ModelId) -> Self {
        if node == shared.identity.node_id() {
            Holder::Here
        } else {
            Holder::Peer(shared.peer_served_context(node, model_id))
        }
    }

    /// Would it take a prompt of `tokens` positions? A peer refuses past its
    /// limit (`model_worker::refuse_a_prompt_past_the_served_context`:
    /// `total > context_window`); anything not known to refuse is a yes.
    pub(crate) fn serves(self, tokens: usize) -> bool {
        match self {
            Holder::Here | Holder::Peer(None) => true,
            Holder::Peer(Some(limit)) => tokens <= limit,
        }
    }
}

/// One part of a model: the layers it carries and its holders in reach.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Part {
    /// `[start, end)`, as `ShardInfo::layer_range`.
    pub(crate) layers: (u32, u32),
    pub(crate) holders: Vec<Holder>,
}

/// Every part of `model_id` with the holders a request asked `keep` could be
/// planned onto: this node, and each peer inside the request's scope that is
/// connected or reachable through a relay — the reach
/// `PipelineScheduler::gather_candidates` plans with. `None` without a manifest.
pub(crate) fn parts_in_reach(
    shared: &SharedState,
    model_id: &ModelId,
    keep: KeepAsked,
) -> Option<Vec<Part>> {
    let manifest = shared.model_registry.get_manifest(model_id)?;
    let scope = crate::pool::scope::request_scope(shared, model_id, keep);
    let local = shared.identity.node_id();
    Some(
        manifest
            .shards
            .iter()
            .map(|s| {
                let shard = ShardId {
                    model_id: model_id.clone(),
                    index: s.index,
                };
                let holders = shared
                    .model_registry
                    .shard_holders(&shard)
                    .iter()
                    .filter(|h| {
                        *h == local
                            || ((shared.connected_node_ids.contains(*h)
                                || shared.peer_reachable_via_relay(h))
                                && scope.as_ref().is_none_or(|allowed| allowed.contains(*h)))
                    })
                    .map(|h| Holder::of(shared, h, model_id))
                    .collect();
                Part {
                    layers: s.layer_range,
                    holders,
                }
            })
            .collect(),
    )
}

/// Where no route in reach serves a prompt of `tokens` positions: the most a
/// holder of the binding part serves, and the layers of every part no holder
/// in reach serves (`[start, end)`, from the first such part to the last).
///
/// `None` while every part has a holder that serves it, has not said, or is
/// this node. A part with no holder in reach at all is not this answer's to
/// give: that is a missing part (`ModelIncompleteInSwarm`), which the router
/// waits on.
pub(crate) fn no_route_serves(parts: &[Part], tokens: usize) -> Option<(usize, (u32, u32))> {
    let mut answer: Option<(usize, (u32, u32))> = None;
    for part in parts {
        if part.holders.iter().any(|h| h.serves(tokens)) {
            continue;
        }
        let Some(most) = part
            .holders
            .iter()
            .filter_map(|h| match h {
                Holder::Peer(Some(limit)) => Some(*limit),
                _ => None,
            })
            .max()
        else {
            continue;
        };
        answer = Some(match answer {
            None => (most, part.layers),
            Some((limit, (from, to))) => (
                limit.min(most),
                (from.min(part.layers.0), to.max(part.layers.1)),
            ),
        });
    }
    answer
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(layers: (u32, u32), holders: &[Holder]) -> Part {
        Part {
            layers,
            holders: holders.to_vec(),
        }
    }

    /// The field report's shape: every holder in reach has said 8192, a
    /// 28,089-token prompt — refused naming the most any of them serves and
    /// every layer.
    #[test]
    fn a_prompt_longer_than_every_holder_in_reach_serves_is_refused_naming_the_most() {
        let parts = [
            part(
                (0, 24),
                &[Holder::Peer(Some(4096)), Holder::Peer(Some(8192))],
            ),
            part((24, 48), &[Holder::Peer(Some(8192))]),
        ];
        assert_eq!(no_route_serves(&parts, 28_089), Some((8192, (0, 48))));
        // At the limit it is served: a peer refuses only past it.
        assert_eq!(no_route_serves(&parts, 8192), None);
    }

    /// Any holder that serves the part, or might, clears it — and only the
    /// parts nobody serves are named.
    #[test]
    fn a_part_with_a_holder_that_serves_it_or_might_is_never_the_refusal() {
        let short = Holder::Peer(Some(8192));
        for clears in [Holder::Here, Holder::Peer(None), Holder::Peer(Some(32_768))] {
            let parts = [part((0, 24), &[short, clears]), part((24, 48), &[clears])];
            assert_eq!(no_route_serves(&parts, 20_000), None, "{clears:?}");
        }
        let parts = [
            part((0, 19), &[Holder::Peer(Some(65_536))]),
            part(
                (19, 48),
                &[Holder::Peer(Some(32_768)), Holder::Peer(Some(16_384))],
            ),
        ];
        assert_eq!(no_route_serves(&parts, 37_889), Some((32_768, (19, 48))));
    }

    /// A part nobody in reach holds is a missing part, waited on elsewhere —
    /// not a context refusal.
    #[test]
    fn a_part_nobody_in_reach_holds_is_not_a_context_refusal() {
        let parts = [part((0, 24), &[]), part((24, 48), &[Holder::Here])];
        assert_eq!(no_route_serves(&parts, 100_000), None);
    }
}
