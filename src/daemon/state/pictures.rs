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
        // The largest image readers have under 50 layers; a total of thousands
        // could report itself moving for ever.
        const MOST_READER_LAYERS: u32 = 128;
        if total > MOST_READER_LAYERS {
            return false;
        }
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
/// to fetch one: Gemma 3's is 851 MB, LLaVA 1.5's 624 MB, Gemma 4 26B's 1,193.
const READER_ROOM_BYTES: u64 = 1280 * 1024 * 1024;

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
/// reads (`vision::reads_projector_type`: Gemma 3's and 4's and LLaVA's)? Its
/// header decides where it is held; the id only where it is not, or for LLaVA,
/// whose header says `llama`. Gemma 3's 270M (18 layers) and 1B (26) have none;
/// every Gemma 4 has one.
fn family_has_a_reader(id: &str, header: Option<(&str, usize)>) -> bool {
    if id.contains("llava") {
        return true;
    }
    match header {
        Some((arch, layers)) => arch == "gemma4" || arch == "gemma3" && layers > 26,
        None => {
            id.contains("gemma-4-")
                || id.contains("gemma-3-")
                    && !["-270m", "-1b"].iter().any(|small| id.contains(small))
        }
    }
}

/// Does a manifest's pin of an image reader say that this build reads the
/// model's pictures? Only beside a header of an architecture whose readers it
/// loads: releases before 0.3.359 took every kind they did not know for LLaVA's
/// and pinned it (#744).
fn a_pin_counts(header: Option<(&str, usize)>) -> bool {
    header.is_some_and(|(arch, _)| matches!(arch, "gemma3" | "gemma4" | "llama"))
}

/// Does this build read pictures for the model a HuggingFace repo or file of
/// this name holds? For a model not fetched yet, whose name is all there is.
pub(crate) fn reads_pictures_by_name(name: &str) -> bool {
    family_has_a_reader(&name.to_ascii_lowercase(), None)
}

/// The first release between whose computers a picture's rows cross. Before it a
/// reader's answer went as a JSON message no model's fit in, and whoever had
/// asked waited two minutes for nothing (#738); and a prompt went to a first
/// segment on another computer without them (#740). Ends by itself, as
/// `peer_runs_at_least` says.
const PICTURES_CROSS_SINCE: &str = "0.3.359";

/// The first release whose layers place Gemma 4's pictures: each its own number
/// of rows, read both ways in the windowed layers only (#115 (4)).
const GEMMA_4_PICTURES_SINCE: &str = "0.3.359";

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
        let header = (pinned || id.contains("gemma"))
            .then(|| self.gguf_meta_for(model_id))
            .flatten()
            .map(|m| (m.architecture.clone(), m.block_count));
        let header = header
            .as_ref()
            .map(|(arch, layers)| (arch.as_str(), *layers));
        let named = family_has_a_reader(&id, header);
        let pinned = pinned && a_pin_counts(header);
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
        let may_be_asked: Vec<NodeId> = holders
            .iter()
            .filter(|h| self.may_be_sent_a_picture(h, scope.as_ref()))
            .cloned()
            .collect();
        self.any_holder_reachable(&may_be_asked)
    }

    /// May `holder` be shown a picture of a request held to `scope`? Of a release
    /// whose answer arrives ([`PICTURES_CROSS_SINCE`]), inside the scope, and trusted with what a user writes: a picture went to any
    /// computer that said it holds the reader, one after another, where the
    /// words beside it go only past `DELEGATE_MIN_TRUST` (pre-release review,
    /// 2026-12-24). The one answer for sending a picture, for "is a reader in
    /// reach" and for fetching one because none is.
    pub(crate) fn may_be_sent_a_picture(
        &self,
        holder: &NodeId,
        scope: Option<&std::collections::HashSet<NodeId>>,
    ) -> bool {
        scope.is_none_or(|scope| scope.contains(holder))
            && crate::inference::scheduler::peer_may_see_the_prompt(self, holder)
            && self.pictures_cross_to(holder)
    }

    /// Is `node` reached over a connection of its own, not only through another
    /// computer that passes its messages on?
    pub(crate) fn reached_without_a_relay(&self, node: &NodeId) -> bool {
        use crate::daemon::state::Reached;
        crate::network::transport::node_id_to_peer_id(node)
            .and_then(|peer| self.metrics.peer_links.reached(&peer))
            .is_some_and(|how| how == Reached::Direct)
    }

    /// Would `node`'s layers read `model_id`'s pictures as this computer's do?
    /// Asked of every computer that runs some of them. A model this computer
    /// knows no header of may be a Gemma 4.
    pub(crate) fn places_the_pictures_of(&self, node: &NodeId, model_id: &ModelId) -> bool {
        node == self.identity.node_id()
            || self
                .gguf_meta_for(model_id)
                .is_some_and(|m| m.architecture != "gemma4")
            || self.peer_runs_at_least(node, GEMMA_4_PICTURES_SINCE)
    }

    /// Does a picture's rows' way to `node`, and back, work
    /// ([`PICTURES_CROSS_SINCE`])? Here it needs none.
    pub(crate) fn pictures_cross_to(&self, node: &NodeId) -> bool {
        node == self.identity.node_id() || self.peer_runs_at_least(node, PICTURES_CROSS_SINCE)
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
pub(crate) mod tests {
    use super::*;

    pub(crate) fn test_state() -> std::sync::Arc<SharedState> {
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

    /// `node` as this computer knows a peer it has met, trusted at `trust`.
    pub(crate) fn known_at(state: &SharedState, node: &NodeId, trust: f32) {
        let peer = crate::types::PeerInfo {
            node_id: node.clone(),
            addresses: vec![],
            capability: None,
            last_seen: chrono::Utc::now(),
            latency_ms: None,
            trust_score: trust,
            peer_id_bytes: None,
            ack_srtt_ms: None,
            active_request_count: 0,
            first_seen: 0,
            verified_transaction_count: 0,
            is_lan_peer: false,
            goodput_bytes_per_sec: None,
            goodput_samples: 0,
        };
        state.peer_registry.insert(node.clone(), peer);
        let release = PICTURES_CROSS_SINCE.to_string();
        state.peers_own_versions.insert(node.clone(), release);
    }

    /// **A picture goes only to a computer trusted with what the user writes.**
    /// One that is not is no reader in reach either, so this computer fetches its
    /// own; and a report of thousands of layers lengthens no wait.
    #[tokio::test]
    async fn a_picture_goes_only_to_a_computer_trusted_with_the_words_beside_it() {
        let state = test_state();
        let holder = NodeId([7u8; 32]);
        assert!(!state.may_be_sent_a_picture(&holder, None), "not heard of");
        for (trust, may) in [(0.49, false), (0.5, true)] {
            known_at(&state, &holder, trust);
            assert_eq!(state.may_be_sent_a_picture(&holder, None), may, "{trust}");
        }
        // One whose release loses the rows on their way back is not asked (#738).
        let earlier = "0.3.358-alpha".to_string();
        state.peers_own_versions.insert(holder.clone(), earlier);
        assert!(!state.may_be_sent_a_picture(&holder, None));
        known_at(&state, &holder, 0.5);
        let elsewhere = std::collections::HashSet::from([NodeId([8u8; 32])]);
        assert!(!state.may_be_sent_a_picture(&holder, Some(&elsewhere)));
        let me = state.identity.node_id().clone();
        assert!(state.may_be_sent_a_picture(&me, None));

        let (rows, _rx) = tokio::sync::oneshot::channel();
        let wait = PictureWait {
            reader: holder,
            rows,
            seen: Default::default(),
            trace: None,
        };
        assert!(!wait.note_report(1, 4_000_000, Instant::now()));
        assert!(wait.note_report(1, 27, Instant::now()));
    }

    /// A computer whose release reads Gemma 4's pictures in order, or as rows of
    /// one length, runs no part of a Gemma 4 prompt with one. Every other family
    /// is as before.
    #[tokio::test]
    async fn gemma_4s_pictures_go_only_to_layers_that_place_them() {
        let state = test_state();
        let (gemma4, gemma3) = (ModelId("gemma-4-12b".into()), ModelId("gemma-3-4b".into()));
        let mut header = crate::inference::split::tests::gemma2::gemma4_12b_geometry();
        state.gguf_meta.insert(gemma4.clone(), header.clone());
        header.architecture = "gemma3".into();
        state.gguf_meta.insert(gemma3.clone(), header);
        let peer = NodeId([7u8; 32]);
        for (release, places) in [("0.3.358", false), (GEMMA_4_PICTURES_SINCE, true)] {
            state
                .peers_own_versions
                .insert(peer.clone(), format!("{release}-alpha"));
            assert_eq!(
                state.places_the_pictures_of(&peer, &gemma4),
                places,
                "{release}"
            );
            assert!(state.places_the_pictures_of(&peer, &gemma3), "{release}");
        }
        let earlier = "0.3.358-alpha".to_string();
        state.peers_own_versions.insert(peer.clone(), earlier);
        let unread = ModelId("no-header-here".into());
        assert!(!state.places_the_pictures_of(&peer, &unread));
        state.peers_own_versions.remove(&peer);
        assert!(!state.places_the_pictures_of(&peer, &gemma4), "not known");
        let me = state.identity.node_id().clone();
        assert!(state.places_the_pictures_of(&me, &gemma4));
    }

    /// The families whose reader this build loads, by header where it is held
    /// and by name where it is not. Gemma 3's small sizes read no picture, and
    /// Qwen3-VL has a reader of a kind this build does not load.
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
            ("gemma-4-12b-it-q4-k-m", Some(("gemma4", 48)), true),
            ("nemotron-3.5-bolt-e4b-q4-k-m", Some(("gemma4", 42)), true),
            ("gemma-4-26b-a4b-it-q4-k-m", None, true),
            ("qwen3-vl-8b-instruct-q4-k-m", Some(("qwen3vl", 36)), false),
            ("qwen2.5-7b-instruct-q4-k-m", None, false),
        ] {
            assert_eq!(family_has_a_reader(id, header), reads, "{id}");
        }
        for (arch, counts) in [
            ("gemma3", true),
            ("llama", true),
            ("gemma4", true),
            ("qwen3vl", false),
        ] {
            assert_eq!(a_pin_counts(Some((arch, 42))), counts, "{arch}");
        }
        assert!(!a_pin_counts(None), "nothing says what the model is");
    }

    /// Seen 2026-12-23: five Gemma 4 models were offered as reading pictures by a
    /// build that read none of theirs. Computers on releases that took any kind of
    /// reader for LLaVA's had fetched one, pinned it in the manifest and announced it.
    #[tokio::test]
    async fn a_pinned_reader_this_build_cannot_load_is_not_believed() {
        let state = test_state();
        let model = ModelId("nemotron-3.5-bolt-e4b-q4-k-m".into());
        let peer = NodeId([7u8; 32]);
        state.connected_node_ids.insert(peer.clone());
        known_at(&state, &peer, 0.5);
        state
            .model_registry
            .register_manifest(crate::types::ModelManifest {
                id: model.clone(),
                name: "Nemotron 3.5 Bolt E4B".into(),
                architecture: crate::types::ModelArchitecture::Llama,
                num_layers: 42,
                num_params_billions: 4.0,
                quantization: crate::types::Quantization::Q4KM,
                total_size_bytes: 1024,
                shard_count: 1,
                shards: vec![],
                tokenizer_hash: [0u8; 32],
                manifest_hash: [0u8; 32],
                publisher: peer.clone(),
                publish_date: chrono::Utc::now(),
                license: "MIT".into(),
                mmproj: Some(crate::types::MmprojInfo {
                    size_bytes: 1_000_000_000,
                    hash: [1u8; 32],
                    sha256: [2u8; 32],
                }),
                context_length: None,
                header: None,
            });
        let reader = ShardId::mmproj_for(model.clone());
        state.model_registry.record_shard_holder(reader, peer);
        let pinned = state.model_registry.get_manifest(&model).unwrap().mmproj;
        assert!(pinned.is_some(), "the pin is what misled");
        assert_eq!(state.picture_support(&model), PictureSupport::TextOnly);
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
        known_at(&state, &peer, 0.5);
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
