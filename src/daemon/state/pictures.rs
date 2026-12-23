//! What happens to a picture sent to a model NOW — the one answer `/v1/models`,
//! the dashboard's picker and attach button, and the refusal all read (#709).
//!
//! Prior art: OpenRouter's and llama.cpp's model lists carry
//! `architecture.input_modalities`; Ollama and LM Studio flag a `vision`
//! capability; none has a state for "it reads pictures, but the part that does
//! is on no computer in reach", which a swarm needs — llama.cpp answers a
//! missing projector with a 500. So the modalities say what works now, and
//! [`PictureSupport`] says why the rest does not.

use std::sync::Arc;
use std::time::Instant;

use super::prompt_progress::ProgressSeen;
use super::SharedState;
use crate::inference::trace::RequestTrace;
use crate::types::{ModelId, NodeId, ShardId};

/// A request waiting for another computer to read its picture (#725), in
/// `pending_vision_results` under the request's id. Only `reader` may answer it
/// or say how far it is; a report that moves lengthens the wait (`seen`) and
/// shows in the asker's chat line (`trace`).
pub struct PictureWait {
    pub reader: NodeId,
    pub rows: tokio::sync::oneshot::Sender<crate::types::VisionEncodeResponse>,
    pub seen: Arc<ProgressSeen>,
    pub trace: Option<Arc<RequestTrace>>,
}

impl PictureWait {
    /// The reader says it has read `done` of `total` layers. Answers whether it
    /// moved ([`ProgressSeen::note`]).
    pub(crate) fn note_report(&self, done: u32, total: u32, now: Instant) -> bool {
        let moved = self.seen.note(done, total, now);
        if let (true, Some(trace)) = (moved, self.trace.as_ref()) {
            trace.set_progress(PICTURE_PHASE, done, total);
        }
        moved
    }
}

/// A picture's read as `RequestTrace::set_progress` names it.
pub(crate) const PICTURE_PHASE: &str = "picture";

/// Room this computer must have for a model's image reader before it promises
/// to fetch one: Gemma 3's is 851 MB, LLaVA 1.5's 624 MB.
const READER_ROOM_BYTES: u64 = 1024 * 1024 * 1024;

/// What a picture sent to a model meets now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PictureSupport {
    /// A computer in reach holds the part that reads pictures.
    Now,
    /// None does, and this computer fetches it for the first picture sent.
    AfterAFetch,
    /// The model reads pictures, but nobody in reach holds the part that does
    /// and this computer cannot fetch it now.
    NoReader,
    /// Text only: the model has no such part, or one this build cannot read.
    TextOnly,
}

impl PictureSupport {
    /// Is a picture answered, now or once the reader is fetched for it?
    pub fn answers(self) -> bool {
        matches!(self, Self::Now | Self::AfterAFetch)
    }
}

/// Does a model of this family and size come with an image reader this build
/// reads (`vision::reads_projector_type`: Gemma 3's and LLaVA's)? Its header
/// decides where it is held; the id only where it is not, or for LLaVA, whose
/// header says `llama`. Gemma 3's 270M (18 layers) and 1B (26) have none.
fn family_has_a_reader(id: &str, header: Option<(&str, usize)>) -> bool {
    if id.contains("llava") {
        return true;
    }
    match header {
        Some((arch, layers)) => arch == "gemma3" && layers > 26,
        None => id.contains("gemma-3-") && !["-270m", "-1b"].iter().any(|small| id.contains(small)),
    }
}

impl SharedState {
    /// What a picture sent to this model meets now.
    pub fn picture_support(&self, model_id: &ModelId) -> PictureSupport {
        if self.reads_pictures_itself(model_id) {
            return PictureSupport::Now;
        }
        let holders = self.model_registry.mmproj_holders(model_id);
        let pinned = self
            .model_registry
            .get_manifest(model_id)
            .is_some_and(|m| m.mmproj.is_some());
        // Its header read only where the name leaves a question: a list of
        // models asks this for every one of them.
        let id = model_id.0.to_ascii_lowercase();
        let header = id
            .contains("gemma")
            .then(|| self.gguf_meta_for(model_id))
            .flatten()
            .map(|m| (m.architecture.clone(), m.block_count));
        let named = family_has_a_reader(
            &id,
            header
                .as_ref()
                .map(|(arch, layers)| (arch.as_str(), *layers)),
        );
        // A peer's word that it holds a reader counts only for a model whose
        // reader this build loads: releases before 0.3.359 announce any kind.
        if (pinned || named) && self.a_reader_in_reach(model_id, &holders) {
            return PictureSupport::Now;
        }
        // The repository was asked and lists none this build reads: a text-only
        // build of a family that has one.
        let none_listed = crate::model::huggingface::vision_encoder::asked_recently(model_id);
        if !pinned && (!named || none_listed) {
            return PictureSupport::TextOnly;
        }
        if self.may_fetch_a_picture_reader(model_id) {
            PictureSupport::AfterAFetch
        } else {
            PictureSupport::NoReader
        }
    }

    /// Does this computer hold `model_id`'s image reader?
    pub(crate) fn reads_pictures_itself(&self, model_id: &ModelId) -> bool {
        self.pictures.has_reader(model_id)
            || self
                .model_registry
                .mmproj_holders(model_id)
                .contains(self.identity.node_id())
    }

    /// `holder` was asked to read a picture and did not. Its claim to the reader
    /// goes until it announces it again, so the next picture is not sent to wait
    /// there too and, with no other reader in reach, this computer may fetch one
    /// (`vision_encoder::reason_not_to_fetch` counts every connected holder).
    pub(crate) fn note_a_picture_went_unread(&self, model_id: &ModelId, holder: &NodeId) {
        self.model_registry
            .retract_shard_holder(&ShardId::mmproj_for(model_id.clone()), holder);
    }

    /// Is one of `holders` connected AND a computer a picture for `model_id` may
    /// be sent to (`pool::scope::scope_of_a_picture`)? Private mode with a
    /// reader only outside the pool said yes here, fetched none, and refused
    /// every picture after the plan.
    pub(crate) fn a_reader_in_reach(&self, model_id: &ModelId, holders: &[NodeId]) -> bool {
        let scope = crate::pool::scope::scope_of_a_picture(self, model_id);
        let in_scope: Vec<NodeId> = holders
            .iter()
            .filter(|h| scope.as_ref().is_none_or(|scope| scope.contains(h)))
            .cloned()
            .collect();
        self.any_holder_reachable(&in_scope)
    }

    /// May this computer fetch a model's image reader because a picture was
    /// sent to it? Only where it fetches parts itself: automatic, online, not
    /// held by a metered connection, the model's upload known, its repository not
    /// found without one lately, and room for it.
    pub(crate) fn may_fetch_a_picture_reader(&self, model_id: &ModelId) -> bool {
        if crate::model::huggingface::vision_encoder::asked_recently(model_id) {
            return false;
        }
        let reading = crate::model::auto_manage::StorageReading::now(self);
        self.models
            .auto_manage_enabled
            .load(std::sync::atomic::Ordering::Relaxed)
            && !crate::http::offline_now()
            && !self.metered_hold_now()
            && self.models.hf_sources.contains_key(model_id)
            && reading.budget().remaining(reading.held_bytes) >= READER_ROOM_BYTES
    }

    /// A model a picture can be sent to now, for the refusal of one that reads
    /// none: servable, able to chat, and answering pictures. The first by id,
    /// one that reads them now before one whose reader is still to be fetched.
    pub(crate) fn a_model_that_reads_pictures(&self) -> Option<ModelId> {
        let mut able: Vec<(bool, ModelId)> = self
            .model_registry
            .models()
            .into_iter()
            .map(|m| m.id)
            .filter(|id| {
                self.model_registry.model_is_servable(id)
                    && self.refused_model(id).is_none()
                    && !self.unchosen_uncensored_model(id)
            })
            .filter_map(|id| {
                let support = self.picture_support(&id);
                support
                    .answers()
                    .then_some((support != PictureSupport::Now, id))
            })
            .collect();
        able.sort_by(|a, b| (a.0, &a.1 .0).cmp(&(b.0, &b.1 .0)));
        able.into_iter().next().map(|(_, id)| id)
    }
}

#[cfg(test)]
pub(in crate::daemon::state) mod tests {
    use super::*;

    pub(in crate::daemon::state) fn test_state() -> std::sync::Arc<SharedState> {
        let dir = tempfile::tempdir().unwrap().keep();
        let mut config = crate::config::Config::default();
        config.node.data_dir = dir.clone();
        let db = crate::storage::db::Database::open(&dir).unwrap();
        let executor = std::sync::Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = SharedState::new(
            config,
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        state
    }

    /// The families whose reader this build loads, by header where it is held
    /// and by name where it is not. Gemma 3's small sizes read no picture, and
    /// Qwen3-VL and Gemma 4 have readers of kinds this build does not load.
    #[test]
    fn only_a_family_whose_reader_this_build_loads_is_said_to_read_pictures() {
        for (id, header, reads) in [
            ("gemma-3-4b-it-q4-k-m", Some(("gemma3", 34)), true),
            ("gemma-3-1b-it-q4-k-m", Some(("gemma3", 26)), false),
            ("medgemma-4b-q4-k-m", Some(("gemma3", 34)), true),
            ("llava-v1.5-7b-q4-k-m", Some(("llama", 32)), true),
            ("gemma-3-12b-it-q4-k-m", None, true),
            ("gemma-3-270m-it-q8-0", None, false),
            ("gemma-3-1b-it-q8-0", None, false),
            ("gemma-3n-e4b-it-q4-k-m", None, false),
            ("gemma-4-12b-it-q4-k-m", Some(("gemma4", 48)), false),
            ("qwen3-vl-8b-instruct-q4-k-m", Some(("qwen3vl", 36)), false),
            ("qwen2.5-7b-instruct-q4-k-m", None, false),
        ] {
            assert_eq!(family_has_a_reader(id, header), reads, "{id}");
        }
    }

    /// A reader held by a computer that has left reads nothing: only one in
    /// reach counts, and this computer's own always does.
    #[tokio::test]
    async fn a_reader_counts_only_while_its_holder_is_in_reach() {
        let state = test_state();
        let model = ModelId("gemma-3-4b-it-q4-k-m".into());
        assert!(!state.picture_support(&model).answers(), "nobody holds it");

        let peer = crate::types::NodeId([7u8; 32]);
        let reader = crate::types::ShardId::mmproj_for(model.clone());
        state
            .model_registry
            .record_shard_holder(reader, peer.clone());
        assert_eq!(state.picture_support(&model), PictureSupport::NoReader);
        state.connected_node_ids.insert(peer.clone());
        assert_eq!(
            state.picture_support(&model),
            PictureSupport::Now,
            "a newcomer too: its request waits until it may use the swarm"
        );
        // Asked, and it read nothing (#725): no reader until it says so again.
        state.note_a_picture_went_unread(&model, &peer);
        assert_eq!(state.picture_support(&model), PictureSupport::NoReader);
        state.model_registry.record_shard_holder(
            crate::types::ShardId::mmproj_for(model.clone()),
            peer.clone(),
        );
        assert_eq!(state.picture_support(&model), PictureSupport::Now);
        // Private mode sends a picture to no computer outside the pool.
        let private = &state.credits.private_mode;
        private.store(true, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(state.picture_support(&model), PictureSupport::NoReader);
        private.store(false, std::sync::atomic::Ordering::Relaxed);

        // Announced by an older release, of a kind this build does not load.
        let other_kind = ModelId("qwen3-vl-8b-instruct-q4-k-m".into());
        state
            .model_registry
            .record_shard_holder(crate::types::ShardId::mmproj_for(other_kind.clone()), peer);
        assert_eq!(state.picture_support(&other_kind), PictureSupport::TextOnly);

        let text = ModelId("qwen2.5-7b-instruct-q4-k-m".into());
        assert_eq!(state.picture_support(&text), PictureSupport::TextOnly);
    }
}
