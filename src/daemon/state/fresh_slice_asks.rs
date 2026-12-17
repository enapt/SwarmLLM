//! The slices this node's attempts ask peers to load on their own
//! (FUTURE_WORK #574, the coordinator half).
//!
//! The planner prices a peer holding an idle copy wider than its card once
//! more as asked for its slice loaded on its own, and marks the segment it
//! chose that way (`PipelineSegment::fresh_slice`, never serialized). The ask
//! is one forward — the pass that starts the segment — so it is not written by
//! the paths that BUILD forwards (a dozen of them, and a failover stand-in
//! among them): the attempt records which segments it asks ([`AskingFresh`],
//! taken ONLY by `PipelineExecutor::execute`, dropped when the attempt ends),
//! and the one sender gate (`network::pipeline_stream::as_this_peer_reads_it`)
//! sets the ask on a forward that starts a pass of exactly that segment, for
//! a peer that reads it. A stand-in built for a failed segment is a different
//! machine or range and is never asked.
//!
//! The same record lengthens the wait for the peer's first answer
//! (`pipeline::LoadAllowance::for_peer`): a warm peer asked fresh first lets
//! its copy go and loads the slice, and is given a cold peer's allowance until
//! it has answered this model since the ask.
//!
//! Prior art: Kubernetes' scheduler cache overlays its own placements on a
//! node's view until the bind is done (`AssumePod`), as `peer_worker_use`
//! does here; this record is the same shape, scoped to one attempt.

use std::sync::Arc;
use std::time::Instant;

use dashmap::DashMap;

use crate::types::{ModelId, NodeId, PipelineSegment};

use super::SharedState;

/// One segment an attempt asks for, loaded on its own.
#[derive(Debug, Clone)]
struct Ask {
    model: ModelId,
    range: (u32, u32),
    at: Instant,
}

/// The asks of every attempt in flight, keyed by (request, peer). Kept in
/// `state.metrics.fresh_slice_asks`.
#[derive(Default)]
pub struct FreshSliceAsks {
    asks: Arc<DashMap<(uuid::Uuid, NodeId), Ask>>,
}

/// Held while an attempt that asks for fresh slices runs: its asks stand
/// until it drops.
#[must_use = "the asks end when this drops"]
pub struct AskingFresh {
    asks: Arc<DashMap<(uuid::Uuid, NodeId), Ask>>,
    keys: Vec<(uuid::Uuid, NodeId)>,
}

impl Drop for AskingFresh {
    fn drop(&mut self) {
        for key in &self.keys {
            self.asks.remove(key);
        }
    }
}

impl SharedState {
    /// An attempt of `request_id` starts on `segments`: each segment the plan
    /// marked `fresh_slice` on a peer is asked for, until the guard drops.
    /// Taken ONLY by `PipelineExecutor::execute`, the one way an attempt
    /// reaches a peer.
    pub fn asking_fresh(
        &self,
        request_id: uuid::Uuid,
        model: &ModelId,
        segments: &[PipelineSegment],
    ) -> AskingFresh {
        let asks = &self.metrics.fresh_slice_asks.asks;
        let me = self.identity.node_id();
        let now = Instant::now();
        let mut keys = Vec::new();
        for segment in segments
            .iter()
            .filter(|s| s.fresh_slice && s.node_id != *me)
        {
            let key = (request_id, segment.node_id.clone());
            asks.insert(
                key.clone(),
                Ask {
                    model: model.clone(),
                    range: segment.layer_range,
                    at: now,
                },
            );
            keys.push(key);
        }
        AskingFresh {
            asks: Arc::clone(asks),
            keys,
        }
    }

    /// Whether `forward`, sent to `node`, carries the ask for its slice loaded
    /// on its own: an attempt of its request asks `node` for exactly its
    /// model and range, and it starts a pass
    /// (`process_pool::starts_a_pass` — never a decode step, a later piece of
    /// a prompt, or a pass resumed past a kept prompt). The ONE reading, asked
    /// only by the sender gate.
    pub fn fresh_slice_asked(&self, forward: &crate::types::LayerForward, node: &NodeId) -> bool {
        crate::inference::process_pool::starts_a_pass(forward)
            && self
                .metrics
                .fresh_slice_asks
                .asks
                .get(&(forward.request_id, node.clone()))
                .is_some_and(|ask| {
                    ask.model == forward.model_id && ask.range == forward.layer_range
                })
    }

    /// Whether an attempt in flight asked `node` for a slice of `model` loaded
    /// on its own, and `node` has answered no forward of `model` since — its
    /// first answer waits behind a load, however warm it was
    /// (`pipeline::LoadAllowance::for_peer`).
    pub fn fresh_slice_unanswered(&self, node: &NodeId, model: &ModelId) -> bool {
        let answered_at = self
            .metrics
            .peer_model_warm_at
            .get(&(node.clone(), model.clone()))
            .map(|at| *at);
        self.metrics.fresh_slice_asks.asks.iter().any(|entry| {
            entry.key().1 == *node
                && entry.model == *model
                && answered_at.is_none_or(|answered| answered < entry.at)
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::types::{LayerForward, ModelId, NodeId, PipelineSegment, ShardId};

    fn segment(byte: u8, range: (u32, u32), fresh_slice: bool) -> PipelineSegment {
        PipelineSegment {
            node_id: NodeId([byte; 32]),
            shard_id: ShardId {
                model_id: ModelId("m".into()),
                index: 0,
            },
            layer_range: range,
            fresh_slice,
        }
    }

    fn forward(request_id: uuid::Uuid, range: (u32, u32), index_pos: u32) -> LayerForward {
        LayerForward {
            request_id,
            sequence_num: index_pos,
            index_pos,
            activations: vec![0u8; 8],
            format: crate::types::TensorFormat::FP16,
            model_id: ModelId("m".into()),
            layer_range: range,
            tp_meta: None,
            vision_embeddings: None,
            chain: Vec::new(),
            sender_peer_bytes: None,
            requester_node_id: None,
            pre_embedded: false,
            generated_ids: Vec::new(),
            adapter_id: None,
            draft_tokens: Vec::new(),
            spec_logits_requested: false,
            spec_walk_at_tail: false,
            rows_may_skip: false,
            coupling_seed: None,
            stream_seq: None,
            truncate_kv_to: None,
            prompt_cache: None,
            chunk_meta: None,
            sampling: None,
            prompt_span: None,
            image_spans: Vec::new(),
            draft_parents: Vec::new(),
            draft_tree_from: None,
            stream_lookahead: None,
            block_rows_wanted: None,
            stream_branch: None,
            flow_walk: None,
            fresh_slice: false,
        }
    }

    fn test_state() -> std::sync::Arc<crate::daemon::SharedState> {
        let temp = tempfile::tempdir().unwrap();
        let db = crate::storage::db::Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = crate::daemon::SharedState::new(
            crate::config::Config::default(),
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        state
    }

    /// FUTURE_WORK #574: the attempt asks only the segments the plan marked,
    /// only on the forward that starts that segment's pass, and only while it
    /// runs.
    #[test]
    fn only_the_pass_starting_forward_to_an_asked_segment_carries_the_ask() {
        let state = test_state();
        let request = uuid::Uuid::new_v4();
        let model = ModelId("m".into());
        let asked = NodeId([2; 32]);
        let other = NodeId([3; 32]);
        let plan = [segment(1, (0, 33), false), segment(2, (33, 64), true)];
        let guard = state.asking_fresh(request, &model, &plan);
        assert!(state.fresh_slice_asked(&forward(request, (33, 64), 0), &asked));
        assert!(
            !state.fresh_slice_asked(&forward(request, (33, 64), 7), &asked),
            "a decode step"
        );
        assert!(
            !state.fresh_slice_asked(&forward(request, (40, 64), 0), &asked),
            "another range"
        );
        assert!(
            !state.fresh_slice_asked(&forward(request, (33, 64), 0), &other),
            "another peer"
        );
        assert!(
            !state.fresh_slice_asked(&forward(uuid::Uuid::new_v4(), (33, 64), 0), &asked),
            "another request"
        );
        let mut resumed = forward(request, (33, 64), 0);
        resumed.truncate_kv_to = Some(0);
        assert!(!state.fresh_slice_asked(&resumed, &asked), "a resumed pass");
        drop(guard);
        assert!(
            !state.fresh_slice_asked(&forward(request, (33, 64), 0), &asked),
            "the attempt ended"
        );
    }

    /// FUTURE_WORK #574: a stand-in built for a failed segment is never
    /// asked — the plan the attempt started with names who is.
    #[test]
    fn a_stand_in_is_not_asked() {
        let state = test_state();
        let request = uuid::Uuid::new_v4();
        let model = ModelId("m".into());
        let _guard = state.asking_fresh(
            request,
            &model,
            &[segment(1, (0, 33), false), segment(2, (33, 64), true)],
        );
        let stand_in = NodeId([4; 32]);
        assert!(!state.fresh_slice_asked(&forward(request, (33, 64), 0), &stand_in));
    }

    /// FUTURE_WORK #574: a peer answered this model a moment ago is warm, but
    /// asked fresh it lets its copy go and loads the slice first — unanswered
    /// until it answers since the ask.
    #[test]
    fn a_warm_peer_asked_fresh_waits_as_a_cold_one_until_it_answers() {
        let state = test_state();
        let model = ModelId("m".into());
        let peer = NodeId([2; 32]);
        state
            .metrics
            .peer_model_warm_at
            .insert((peer.clone(), model.clone()), std::time::Instant::now());
        assert!(!state.fresh_slice_unanswered(&peer, &model));
        std::thread::sleep(std::time::Duration::from_millis(2));
        let guard = state.asking_fresh(
            uuid::Uuid::new_v4(),
            &model,
            &[segment(1, (0, 33), false), segment(2, (33, 64), true)],
        );
        assert!(state.fresh_slice_unanswered(&peer, &model));
        assert!(!state.fresh_slice_unanswered(&peer, &ModelId("other".into())));
        std::thread::sleep(std::time::Duration::from_millis(2));
        state
            .metrics
            .peer_model_warm_at
            .insert((peer.clone(), model.clone()), std::time::Instant::now());
        assert!(
            !state.fresh_slice_unanswered(&peer, &model),
            "answered since"
        );
        drop(guard);
    }
}
