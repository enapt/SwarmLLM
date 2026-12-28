//! Which upload of each model this node uses — the state half of
//! `model::canonical`. The pure rule lives there; the driver that checks
//! uploads against HuggingFace and replaces this node's wrong parts lives in
//! `model::auto_manage::canonical`. These are the only writers of
//! `origin_claims`, `canonical_builds` and `hf_sources`.

use std::sync::Arc;

use super::models::SideFilesFetch;
use super::{HfSource, SharedState};
use crate::inference::split::{
    GgufTensorMeta, HeldParts, SidecarSpec, ROPE_FREQS_FILENAME, TIED_OUTPUT_FILENAME,
};
use crate::model::canonical::{self, CanonicalBuild, Holding};
use crate::types::ModelId;

/// How long an upload HuggingFace would not serve is left alone before it is
/// asked about again. Long for "not there / private", short for anything
/// that may be a passing network fault.
pub const ORIGIN_REFUSED_PERMANENT_SECS: u64 = 24 * 60 * 60;
pub const ORIGIN_REFUSED_TRANSIENT_SECS: u64 = 30 * 60;

/// A side file a load here would do without, and where its bytes lie in the
/// model's upload.
#[derive(Clone, Debug, PartialEq, Eq)]
struct LackedSideFile {
    name: &'static str,
    what: &'static str,
    /// `(offset, bytes)` in the upload.
    at: (u64, u64),
}

impl LackedSideFile {
    /// `None` where the header's figure for it makes no sense: RoPE factors are
    /// an f32 a rotated pair, and any other size is no such list.
    fn of(spec: &SidecarSpec<'_>, meta: &GgufTensorMeta) -> Option<Self> {
        let size = spec.location.size;
        let sound = spec.filename != ROPE_FREQS_FILENAME || size == meta.rope_dim as u64 / 2 * 4;
        let offset = meta.tensor_data_offset.checked_add(spec.location.offset)?;
        (size > 0 && sound).then_some(Self {
            name: spec.filename,
            what: spec.what,
            at: (offset, size),
        })
    }
}

/// [`SharedState::judge_peer_manifest`]'s answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeerManifest {
    /// Register it (`register_manifest` still adjudicates against origin
    /// knowledge).
    Adopt,
    /// It describes another upload than the one the swarm uses.
    AnotherUpload,
    /// It describes another build than the manifest a download running here
    /// is fetching against.
    ReplacesTheOneBeingDownloaded,
    /// A model new to this node with no room left for it, or a manifest
    /// heavier than any real one (`peer_models`, #333).
    NoRoom,
}

fn origin_key(source: &HfSource) -> String {
    format!("{}/{}", source.repo_id.to_lowercase(), source.filename)
}

impl SharedState {
    /// Remember that `source` is an upload of `model_id` — from a peer's
    /// gossip, a dashboard download, a search. Returns whether it was new.
    ///
    /// A model with no `hf_sources` entry yet gets this one provisionally, as
    /// it always did, so discovery keeps working before anything is verified;
    /// nothing may ACQUIRE from a provisional source
    /// (`canonical_allows_acquisition`), and the driver replaces it with the
    /// canonical upload once one is verified.
    pub fn note_origin_claim(&self, model_id: &ModelId, source: HfSource) -> bool {
        if !canonical::origin_names_model(&source, model_id) {
            return false;
        }
        let changed = {
            let mut claims = self
                .models
                .origin_claims
                .entry(model_id.clone())
                .or_default();
            canonical::note_claim(&mut claims, model_id, source.clone())
        };
        if !self.models.hf_sources.contains_key(model_id) {
            self.write_hf_source(model_id, source, false);
        }
        changed
    }

    /// Make `build` the upload this node uses for `model_id`, and point
    /// `hf_sources` at it. The ONLY writer of `canonical_builds`.
    pub fn adopt_canonical_build(&self, model_id: &ModelId, build: CanonicalBuild) {
        let source = build.source.clone();
        if let Err(e) = self
            .db
            .put_json(canonical::CANONICAL_BUILDS_TREE, &model_id.0, &build)
        {
            tracing::warn!(model = %model_id, error = %e, "Could not persist the canonical upload — it is re-checked after a restart");
        }
        self.model_registry
            .pin_origin_header(model_id, build.header_digest());
        self.models
            .canonical_builds
            .insert(model_id.clone(), build.clone());
        self.write_hf_source(model_id, source, true);
        self.note_origin_claim(model_id, build.source);
    }

    /// Record what this node's copy of `model_id` is against the canonical
    /// upload (`None`: not judged — the choice moved, or the model was
    /// deleted). Returns whether it changed.
    ///
    /// The ONE writer of `canonical_holding`, and with it of whether the copy
    /// is offered to the swarm: a copy waiting to have its parts replaced is
    /// withheld (`ModelRegistry::set_model_withheld`) — not announced, not
    /// gossiped, not served — until they are. It used to keep serving "until the
    /// new parts are in", and a coordinator that took its hashes (the first a
    /// node holding none of the model hears) routed layers to bytes that were
    /// not the upload; with a header from the upload beside them, that is the
    /// garbage #156 answered. The owner's own requests still use it.
    pub fn note_canonical_holding(&self, model_id: &ModelId, holding: Option<Holding>) -> bool {
        // And of what this node tells peers it CHECKED: only a copy the heal
        // has compared with the upload on HuggingFace this run, never one
        // settled by agreeing with peers — an attestation that came from other
        // attestations would let one checked holder count as several.
        self.model_registry
            .set_model_origin_checked(model_id, holding == Some(Holding::Canonical));
        let withhold = holding.as_ref().is_some_and(Holding::is_another_upload);
        if self.model_registry.set_model_withheld(model_id, withhold) {
            if withhold {
                tracing::info!(model = %model_id, "DIAG: this node's copy is not the swarm's upload — no longer offering it to peers");
            } else {
                tracing::info!(model = %model_id, "DIAG: offering this node's copy of the model to peers again");
            }
        }
        let changed = match holding {
            Some(h) => self
                .models
                .canonical_holding
                .insert(model_id.clone(), h.clone())
                .is_none_or(|was| was != h),
            None => self.models.canonical_holding.remove(model_id).is_some(),
        };
        if changed {
            self.signal_dashboard(super::DashboardSignal::ModelsChanged);
        }
        changed
    }

    /// The upload the swarm uses for `model_id`, when this node has verified one.
    pub fn canonical_build(&self, model_id: &ModelId) -> Option<CanonicalBuild> {
        self.models
            .canonical_builds
            .get(model_id)
            .map(|b| b.value().clone())
    }

    /// Is `manifest` a description of some OTHER upload than the one this
    /// node knows the swarm uses? `false` when no canonical upload is known.
    pub fn manifest_is_another_upload(&self, manifest: &crate::types::ModelManifest) -> bool {
        canonical::canonical_uploads_enabled()
            && self
                .models
                .canonical_builds
                .get(&manifest.id)
                .is_some_and(|b| !b.describes(manifest))
    }

    /// What this node does with a manifest a PEER sent — the one decision for
    /// the dispatcher, the only door a peer's manifest comes in by.
    pub fn judge_peer_manifest(&self, manifest: &crate::types::ModelManifest) -> PeerManifest {
        if self.manifest_is_another_upload(manifest) {
            return PeerManifest::AnotherUpload;
        }
        // Before the canonical upload is known there is nothing to compare a
        // peer's manifest with, and adoption is last-writer-wins — except
        // while this node is downloading the model: its parts are being
        // fetched against the manifest registered now, and replacing that
        // with another build's leaves the parts described by one upload and
        // the registry by another (FUTURE_WORK #158, the root of gotcha #776).
        // Origin knowledge settles the same question inside `register_manifest`
        // once a part has landed; this closes the window before it does.
        let ours_is_another_build =
            self.model_registry
                .get_manifest(&manifest.id)
                .is_some_and(|ours| {
                    crate::model::registry::ModelRegistry::describes_a_different_build(
                        &ours, manifest,
                    )
                });
        if ours_is_another_build && self.models.model_download_under_way(&manifest.id) {
            return PeerManifest::ReplacesTheOneBeingDownloaded;
        }
        // Last: it may make room, which no other verdict should pay for.
        if !self.admit_a_peers_manifest(manifest) {
            return PeerManifest::NoRoom;
        }
        PeerManifest::Adopt
    }

    /// May this node fetch parts of `model_id` right now?
    ///
    /// The gate that stops a node acquiring parts of an upload the swarm does
    /// not use. Yes when the model's canonical upload is known AND the manifest
    /// this node fetches against describes it AND this node is not waiting to
    /// delete parts of another upload (`Holding::Replacing`);
    /// no while an upload still waits to be checked — fetching then would take
    /// whichever upload this node happened to hear of first, which is how the
    /// swarm split in the first place. A model with no HuggingFace origin at
    /// all, or a node in offline mode (which never reaches HuggingFace), keeps
    /// the old behaviour.
    pub fn canonical_allows_acquisition(&self, model_id: &ModelId) -> bool {
        if !canonical::canonical_uploads_enabled()
            || self
                .credits
                .offline_mode
                .load(std::sync::atomic::Ordering::Relaxed)
        {
            return true;
        }
        if let Some(build) = self.canonical_build(model_id) {
            let replacing = matches!(
                self.models
                    .canonical_holding
                    .get(model_id)
                    .map(|h| h.value().clone()),
                Some(Holding::Replacing { .. } | Holding::OwnFile)
            );
            return !replacing
                && self
                    .model_registry
                    .get_manifest(model_id)
                    .is_some_and(|m| build.describes(&m));
        }
        !self.origin_pending_validation(model_id)
    }

    /// Is there an upload of `model_id` this node has heard of and not yet
    /// been refused by HuggingFace for? Then the canonical choice is still to
    /// be made.
    pub fn origin_pending_validation(&self, model_id: &ModelId) -> bool {
        let claims = self
            .models
            .origin_claims
            .get(model_id)
            .map(|c| c.value().clone())
            .unwrap_or_default();
        let provisional = self.models.hf_sources.get(model_id).map(|s| s.clone());
        claims.iter().chain(provisional.iter()).any(|c| {
            canonical::origin_names_model(c, model_id) && !self.origin_refused(model_id, c)
        })
    }

    /// Every upload of `model_id` this node knows of, best-first: the claims
    /// plus whatever `hf_sources` holds.
    pub fn origin_candidates(&self, model_id: &ModelId) -> Vec<HfSource> {
        let mut all = self
            .models
            .origin_claims
            .get(model_id)
            .map(|c| c.value().clone())
            .unwrap_or_default();
        if let Some(current) = self.models.hf_sources.get(model_id).map(|s| s.clone()) {
            canonical::note_claim(&mut all, model_id, current);
        }
        all
    }

    pub fn origin_refused(&self, model_id: &ModelId, source: &HfSource) -> bool {
        self.models
            .origin_refusals
            .get(&(model_id.clone(), origin_key(source)))
            .is_some_and(|until| std::time::Instant::now() < *until)
    }

    pub fn note_origin_refused(&self, model_id: &ModelId, source: &HfSource, for_secs: u64) {
        self.models.origin_refusals.insert(
            (model_id.clone(), origin_key(source)),
            std::time::Instant::now() + std::time::Duration::from_secs(for_secs),
        );
    }

    /// Forget every origin-derived hash of `model_id`, in memory and on disk.
    /// See `ModelRegistry::forget_origin_verified_for_model`.
    pub fn forget_origin_verified_for_model(&self, model_id: &ModelId) {
        self.forget_origin_verified_on_disk(
            model_id,
            self.model_registry
                .forget_origin_verified_for_model(model_id),
        );
    }

    /// The same for some parts only. See
    /// `ModelRegistry::forget_origin_verified_for_parts`.
    pub fn forget_origin_verified_for_parts(&self, model_id: &ModelId, parts: &[u32]) {
        self.forget_origin_verified_on_disk(
            model_id,
            self.model_registry
                .forget_origin_verified_for_parts(model_id, parts),
        );
    }

    fn forget_origin_verified_on_disk(&self, model_id: &ModelId, gone: Vec<crate::types::ShardId>) {
        for shard in gone {
            if let Ok(key) = serde_json::to_string(&shard) {
                if let Err(e) = self
                    .db
                    .remove(crate::model::registry::ORIGIN_VERIFIED_TREE, &key)
                {
                    tracing::warn!(model = %model_id, shard = shard.index, error = %e, "Could not forget an origin hash on disk");
                }
            }
        }
    }

    /// Fetch `model_id`'s GGUF header from its HuggingFace source into the
    /// model's directory — and only from a source that IS the upload this
    /// node's manifest describes. The ONE way a header is fetched for a model
    /// a node already knows (startup, routing, prompt rendering, chat
    /// templates). Each site used to fetch from whatever `hf_sources` held, so
    /// a node whose parts came from peers could put another upload's header
    /// beside them — the file that says where every tensor in them is.
    pub async fn fetch_model_header(
        &self,
        model_id: &ModelId,
    ) -> Result<(std::path::PathBuf, HfSource), String> {
        let source = self
            .models
            .hf_sources
            .get(model_id)
            .map(|s| s.value().clone())
            .ok_or_else(|| "no HuggingFace source is known for this model".to_string())?;
        let info = crate::model::huggingface::probe_gguf_file(
            &source.repo_id,
            &source.filename,
            canonical::canonical_shard_size_bytes(),
        )
        .await?;
        if let Some(manifest) = self.model_registry.get_manifest(model_id) {
            if manifest.total_size_bytes != info.total_size {
                return Err(format!(
                    "{}/{} is another upload of this model than the one this node fetches \
                     parts of ({} bytes, not {}) — its header would not describe them",
                    source.repo_id, source.filename, info.total_size, manifest.total_size_bytes
                ));
            }
        }
        let path = crate::model::huggingface::download_gguf_header(
            &source.repo_id,
            &source.filename,
            &self.model_dir(&model_id.0),
            info.header_size,
        )
        .await?;
        Ok((path, source))
    }

    /// The side files a request here is about to load `model_id`'s parts with,
    /// where this node lacks them ([`Self::side_files_lacked`]): a part that
    /// comes from another computer brings none, and a Llama 3's layers were
    /// then served with plain RoPE — words that drift as the conversation grows
    /// (#124, #672) — and a weight-tied model's last part could not be loaded
    /// at all (#673).
    ///
    /// Waits for the fetch ([`Self::side_files_asked_for`]) only until
    /// [`super::GEOMETRY_PROBE_BUDGET`] past its START, the header's own rule
    /// (`model_header_here`), and only where no worker holds the model yet: one
    /// that does has read its parts already. Nor once a fetch has failed: a
    /// computer that cannot reach HuggingFace would wait on every hold-off's
    /// end. A request that goes on without the factors is served as before,
    /// which says so (`split::rope::rope_freqs_here`); one that finishes the
    /// model without its output head fails at the load, and is asked elsewhere.
    pub async fn side_files_for_a_load(self: &Arc<Self>, model_id: &ModelId) {
        let Some(fetch) = self.side_files_asked_for(model_id, None) else {
            return;
        };
        let failed_before = fetch.not_before.lock().is_some();
        if failed_before || self.model_process_pool.is_loaded(model_id) {
            return;
        }
        let started = *fetch.started.lock();
        if let Some(deadline) = started.map(|at| at + super::GEOMETRY_PROBE_BUDGET) {
            let _ = tokio::time::timeout_at(deadline, fetch.running.lock()).await;
        }
    }

    /// Start the fetch of the side files `model_id`'s parts here lack —
    /// counting `landing`, a part on its way — in a task of its own, one at a
    /// time a model, none for [`super::GEOMETRY_PROBE_COOLDOWN`] after one
    /// failed, and never wait for it. `None` where nothing is lacked, or no
    /// source is known to ask yet. Asked wherever a part here may load: as its
    /// download from another computer starts, as it lands (through
    /// `header_for_a_load`), and by a request or a load ahead of one
    /// ([`Self::side_files_for_a_load`]), which finds a failed fetch due again.
    pub(crate) fn side_files_asked_for(
        self: &Arc<Self>,
        model_id: &ModelId,
        landing: Option<u32>,
    ) -> Option<Arc<SideFilesFetch>> {
        let lacked = self.side_files_lacked(model_id, landing);
        if lacked.is_empty() {
            return None;
        }
        // Known a moment after a start, and no failure of HuggingFace's: the
        // next to ask finds it.
        let source = self.models.hf_sources.get(model_id).map(|s| s.clone())?;
        let upload_bytes = self.model_registry.get_manifest(model_id)?.total_size_bytes;
        let fetch = self.side_file_fetch(model_id);
        let now = tokio::time::Instant::now();
        let held_off = fetch.not_before.lock().is_some_and(|until| now < until);
        if held_off {
            return Some(fetch);
        }
        let Ok(running) = fetch.running.clone().try_lock_owned() else {
            return Some(fetch);
        };
        *fetch.started.lock() = Some(now);
        let (state, model, this) = (self.clone(), model_id.clone(), fetch.clone());
        tokio::spawn(async move {
            let mut failures = Vec::new();
            for file in &lacked {
                if let Err(why) = state
                    .fetch_side_file(&model, &source, upload_bytes, file)
                    .await
                {
                    failures.push(format!("{}: {why}", file.what));
                }
            }
            let hold = super::GEOMETRY_PROBE_COOLDOWN;
            if failures.is_empty() {
                *this.not_before.lock() = None;
            } else {
                *this.not_before.lock() = Some(tokio::time::Instant::now() + hold);
                tracing::warn!(
                    model = %model,
                    why = %failures.join("; "),
                    retry_in_secs = hold.as_secs(),
                    "Could not fetch the side files this model's parts here are read with: until \
                     they are, its layers turn by plain RoPE, or its last part cannot be loaded"
                );
            }
            drop(running);
            if failures.is_empty() {
                tracing::info!(
                    model = %model,
                    files = ?lacked.iter().map(|f| f.name).collect::<Vec<_>>(),
                    "Fetched the side files this model's parts here are read with"
                );
                // A worker that read the model before its factors turns by plain
                // RoPE, and its caches are written so.
                if lacked.iter().any(|f| f.name != TIED_OUTPUT_FILENAME) {
                    let landed = std::time::Instant::now();
                    let pool = &state.model_process_pool;
                    pool.unload_once_unused(&model, landed).await;
                }
            }
        });
        Some(fetch)
    }

    fn side_file_fetch(&self, model_id: &ModelId) -> Arc<SideFilesFetch> {
        self.models
            .side_file_fetches
            .entry(model_id.clone())
            .or_default()
            .clone()
    }

    /// The side files the parts here and `landing` are read with, fetched
    /// before `landing` is — what a download from HuggingFace, which has just
    /// probed its `source`, waits for: a last part is counted as held the
    /// moment it lands, and is no use without its output head. `cut` says how
    /// the probe cuts the file.
    ///
    /// One fetch a model at a time, with the load's own
    /// ([`Self::side_files_asked_for`]): the second of two parts that started
    /// together finds the first one's files. Each fetched its own until
    /// 2026-12-22 — 826 MB of Gemma 4 12B twice over, on a computer's first
    /// minute in the swarm (#673).
    pub async fn side_files_before_a_download(
        &self,
        model_id: &ModelId,
        source: &HfSource,
        cut: &crate::model::huggingface::GgufFileInfo,
        landing: &[u32],
    ) -> Result<(), String> {
        if self.models.is_shard_in_progress(model_id, 0) {
            return Ok(());
        }
        let mut parts = self
            .model_registry
            .local_shard_indices(model_id, self.identity.node_id());
        parts.extend_from_slice(landing);
        let num_layers = cut.tensor_meta.block_count as u32;
        let held = HeldParts::of_layouts(&cut.layouts, num_layers, &parts);
        if cut.tensor_meta.side_files_for(held).is_empty() {
            return Ok(());
        }
        let fetch = self.side_file_fetch(model_id);
        let _running = fetch.running.lock().await;
        *fetch.started.lock() = Some(tokio::time::Instant::now());
        crate::model::huggingface::download_sidecar_tensors(
            &source.repo_id,
            &source.filename,
            &self.model_dir(&model_id.0),
            &cut.tensor_meta,
            held,
            cut.total_size,
        )
        .await
    }

    /// Whether the parts of `model_id` here wait for a side file from
    /// HuggingFace: a start asks for those last, once the network is up.
    pub(crate) fn lacks_side_files(&self, model_id: &ModelId) -> bool {
        !self.side_files_lacked(model_id, None).is_empty()
    }

    /// The side files the parts of `model_id` here, and `landing` with them,
    /// are read with (`GgufTensorMeta::side_files_for`) and this node has not.
    ///
    /// None while part 0 is here or on its way, which carries them. An output
    /// head — hundreds of MB — is left out on a metered connection: no part's
    /// load starts that download on its own.
    fn side_files_lacked(&self, model_id: &ModelId, landing: Option<u32>) -> Vec<LackedSideFile> {
        let dir = self.model_dir(&model_id.0);
        // Cheapest first: a request's every first forward asks.
        let named: Vec<LackedSideFile> = match self.gguf_meta_for(model_id) {
            Some(meta) => meta
                .sidecar_tensors()
                .into_iter()
                .filter(|spec| !dir.join(spec.filename).exists())
                .filter_map(|spec| LackedSideFile::of(&spec, &meta))
                .collect(),
            None => return Vec::new(),
        };
        if named.is_empty()
            || dir.join(crate::model::shard::shard_filename(0)).exists()
            || self.models.is_shard_in_progress(model_id, 0)
        {
            return Vec::new();
        }
        let Some(manifest) = self.model_registry.get_manifest(model_id) else {
            return Vec::new();
        };
        let mut parts = self
            .model_registry
            .local_shard_indices_in(&manifest, self.identity.node_id());
        parts.extend(landing);
        let read: Vec<&str> = self
            .gguf_meta_for(model_id)
            .map(|meta| {
                meta.side_files_for(HeldParts::of(&manifest, &parts))
                    .iter()
                    .map(|spec| spec.filename)
                    .collect()
            })
            .unwrap_or_default();
        let metered = self.metered_hold_now();
        named
            .into_iter()
            .filter(|file| read.contains(&file.name))
            .filter(|file| file.name != TIED_OUTPUT_FILENAME || !metered)
            .collect()
    }

    /// The side files on disk that no part of `manifest` here reads — nor one
    /// on its way, nor while a download of the model is under way: what prune
    /// gives back (`reclaim_orphaned_model_files`). A computer holding part 0
    /// kept a second copy of the token table it never read: 1.6 GB over three
    /// models on one laptop (#673).
    pub fn side_files_no_part_reads(
        &self,
        manifest: &crate::types::ModelManifest,
    ) -> Vec<&'static str> {
        let dir = self.model_dir(&manifest.id.0);
        let here = [TIED_OUTPUT_FILENAME, ROPE_FREQS_FILENAME]
            .into_iter()
            .filter(|name| dir.join(name).exists());
        let mut unread: Vec<&'static str> = here.collect();
        if unread.is_empty() || self.models.model_download_under_way(&manifest.id) {
            return Vec::new();
        }
        let Some(meta) = self.gguf_meta_for(&manifest.id) else {
            return Vec::new();
        };
        let parts = self
            .model_registry
            .local_shard_indices_in(manifest, self.identity.node_id());
        let read = meta.side_files_for(HeldParts::of(manifest, &parts));
        unread.retain(|name| !read.iter().any(|spec| spec.filename == *name));
        unread
    }

    async fn fetch_side_file(
        &self,
        model_id: &ModelId,
        source: &HfSource,
        upload_bytes: u64,
        file: &LackedSideFile,
    ) -> Result<(), String> {
        if file.name == ROPE_FREQS_FILENAME {
            return self.fetch_rope_factors(model_id, source, file.at).await;
        }
        let from = (
            source.repo_id.as_str(),
            source.filename.as_str(),
            upload_bytes,
        );
        let dir = self.model_dir(&model_id.0);
        crate::model::huggingface::download_side_file(from, &dir, file.name, file.at).await
    }

    /// Read them from the model's `source` and keep them. Bytes of ANOTHER
    /// upload at that offset are weights, not a list of positive divisors:
    /// `check_rope_freqs` refuses them, so nothing else is probed first.
    async fn fetch_rope_factors(
        &self,
        model_id: &ModelId,
        source: &HfSource,
        (offset, len): (u64, u64),
    ) -> Result<(), String> {
        let (repo, file) = (&source.repo_id, &source.filename);
        let bytes = crate::model::huggingface::read_public_range(repo, file, offset, len).await?;
        self.keep_rope_factors(model_id, &bytes)
    }

    fn keep_rope_factors(&self, model_id: &ModelId, bytes: &[u8]) -> Result<(), String> {
        let factors: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        crate::inference::split::check_rope_freqs(&factors, bytes.len() / 2)?;
        let dir = self.model_dir(&model_id.0);
        let staged = dir.join(format!("rope_freqs.{}.tmp", uuid::Uuid::new_v4()));
        std::fs::write(&staged, bytes)
            .and_then(|()| {
                std::fs::rename(
                    &staged,
                    dir.join(crate::inference::split::ROPE_FREQS_FILENAME),
                )
            })
            .map_err(|e| {
                let _ = std::fs::remove_file(&staged);
                e.to_string()
            })
    }

    /// `hf_sources` in memory, then in the DB and — once canonical —
    /// `hf_source.json` beside the model's parts, which startup reads back.
    ///
    /// The disk writes run OFF the calling task when there is a runtime: a
    /// gossip claim arrives on the message dispatcher, the one consumer of
    /// `network_out`, and redb serialises writers — a write waiting there
    /// stalls every message behind it (gotcha #74, FUTURE_WORK #90). Every
    /// reader consults the in-memory map, which is updated first.
    fn write_hf_source(&self, model_id: &ModelId, source: HfSource, canonical: bool) {
        let previous = self
            .models
            .hf_sources
            .insert(model_id.clone(), source.clone());
        // An origin this model did not have is one the trust check has not
        // asked about: wake it (`HfWatcher`), or peers wait up to its hourly
        // poll before fetching any part of a model they hold none of.
        if previous.is_none_or(|p| p.repo_id != source.repo_id) {
            self.models.origin_trust_notify.notify_one();
        }
        let db = self.db.clone();
        let key = model_id.0.clone();
        let file = Some(self.model_dir(&model_id.0))
            .filter(|dir| canonical && dir.is_dir())
            .map(|dir| dir.join(crate::model::shard::HF_SOURCE_FILENAME));
        let persist = move || {
            if let Err(e) = db.put_json("hf_sources", &key, &source) {
                tracing::warn!(model = %key, error = %e, "Could not persist a model's HuggingFace source");
            }
            if let Some(path) = file {
                if let Ok(json) = serde_json::to_string_pretty(&source) {
                    if let Err(e) = std::fs::write(&path, json) {
                        tracing::warn!(path = %path.display(), error = %e, "Could not write hf_source.json");
                    }
                }
            }
        };
        match tokio::runtime::Handle::try_current() {
            Ok(rt) => {
                rt.spawn_blocking(persist);
            }
            Err(_) => persist(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ShardId;

    /// A state whose data directory is its own — `write_hf_source` writes
    /// beside a model's parts, and must never reach the developer's real node.
    fn test_state() -> std::sync::Arc<SharedState> {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.keep();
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

    /// FUTURE_WORK #672, #673: a computer whose parts came from other computers
    /// has none of what part 0 carries for them: it served a Llama 3 with plain
    /// RoPE, and could not load a weight-tied model's last part. It is told what
    /// it lacks and where the bytes lie, exactly while it lacks them; another
    /// upload's bytes in the factors' place are never kept.
    #[test]
    fn a_computer_without_part_0_is_told_which_side_files_its_parts_lack() {
        const FACTORS: (&str, u64) = ("rope_freqs.weight", 256);
        const TABLE: (&str, u64) = ("token_embd.weight", 4096);
        let state = test_state();
        let lacked = |model: &ModelId, landing| -> Vec<(&'static str, (u64, u64))> {
            state
                .side_files_lacked(model, landing)
                .into_iter()
                .map(|file| (file.name, file.at))
                .collect()
        };
        let tied = in_two_parts(&state, "tied", "llama", &[FACTORS, TABLE]);
        assert_eq!(lacked(&tied, None), [], "held in no part");
        let both = [
            (TIED_OUTPUT_FILENAME, (1032, 4096)),
            (ROPE_FREQS_FILENAME, (1032, 256)),
        ];
        assert_eq!(lacked(&tied, Some(1)), both, "its last part on its way");
        hold(&state, &tied, 1);
        assert_eq!(lacked(&tied, None), both);
        assert_eq!(lacked(&tied, Some(0)), [], "part 0 on its way carries them");

        let claim = ShardId {
            model_id: tied.clone(),
            index: 0,
        };
        let coming = state.models.claim_shard_download(&claim).unwrap();
        assert_eq!(lacked(&tied, None), [], "part 0 being fetched");
        drop(coming);

        let dir = state.model_dir(&tied.0);
        std::fs::write(dir.join(TIED_OUTPUT_FILENAME), b"head").unwrap();
        assert_eq!(lacked(&tied, None), both[1..], "the head is here now");
        let weights: Vec<u8> = (0..=255).collect();
        assert!(state.keep_rope_factors(&tied, &weights).is_err());
        assert_eq!(lacked(&tied, None), both[1..]);
        let factors: Vec<u8> = [8.0f32; 64].iter().flat_map(|f| f.to_le_bytes()).collect();
        state.keep_rope_factors(&tied, &factors).unwrap();
        assert_eq!(lacked(&tied, None), [], "it has them now");

        let first = in_two_parts(&state, "first", "llama", &[FACTORS, TABLE]);
        hold(&state, &first, 1);
        std::fs::write(state.model_dir(&first.0).join("shard_000.bin"), b"part 0").unwrap();
        assert_eq!(lacked(&first, None), [], "part 0 is here");
        let odd = [("rope_freqs.weight", 1 << 40)];
        let odd = in_two_parts(&state, "odd", "llama", &odd);
        assert_eq!(lacked(&odd, Some(1)), [], "no list of factors is that long");
        assert_eq!(lacked(&ModelId("unknown".into()), Some(1)), []);
    }

    /// A model cut into two parts, its header here naming `tensors`, all of them
    /// in part 0, which is not. Its source names no repository, so a fetch fails
    /// at once and off the network.
    fn in_two_parts(
        state: &SharedState,
        id: &str,
        architecture: &str,
        tensors: &[(&str, u64)],
    ) -> ModelId {
        let model = ModelId(id.into());
        let dir = state.model_dir(&model.0);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(crate::model::shard::HEADER_FILENAME), b"GGUF").unwrap();
        std::fs::write(dir.join("shard_001.bin"), [0u8; 8]).unwrap();
        let part = |index: u32| crate::types::ShardInfo {
            index,
            layer_range: (index, index + 1),
            size_bytes: 8,
            hash: [index as u8 + 1; 32],
            tensors: vec![],
        };
        state
            .model_registry
            .register_manifest(crate::types::ModelManifest {
                id: model.clone(),
                name: id.into(),
                architecture: crate::types::ModelArchitecture::Llama,
                num_layers: 2,
                num_params_billions: 0.001,
                quantization: crate::types::Quantization::Q4KM,
                total_size_bytes: 16,
                shard_count: 2,
                shards: vec![part(0), part(1)],
                tokenizer_hash: [0; 32],
                manifest_hash: [0; 32],
                publisher: crate::types::NodeId([0; 32]),
                publish_date: chrono::Utc::now(),
                license: String::new(),
                mmproj: None,
                context_length: None,
                header: None,
            });
        let tensors: serde_json::Map<_, _> = tensors
            .iter()
            .map(|(name, size)| {
                let at = serde_json::json!({ "offset": 32, "size": size });
                (name.to_string(), at)
            })
            .collect();
        let meta = serde_json::from_value(serde_json::json!({
            "tensors": tensors,
            "tensor_data_offset": 1000, "model_name": null,
            "head_count": 8, "head_count_kv": 8, "block_count": 2,
            "embedding_length": 64, "rope_dim": 128, "rope_freq_base": 500000.0,
            "rms_norm_eps": 1e-5, "architecture": architecture,
        }))
        .unwrap();
        state.gguf_meta.insert(model.clone(), meta);
        let nowhere = src("no repository", "x.gguf");
        state.models.hf_sources.insert(model.clone(), nowhere);
        model
    }

    /// Count part `index` of `model` as held here.
    fn hold(state: &SharedState, model: &ModelId, index: u32) {
        let shard = ShardId {
            model_id: model.clone(),
            index,
        };
        let here = state.identity.node_id().clone();
        state.model_registry.record_shard_holder(shard, here);
    }

    fn a_llama_3(state: &SharedState, id: &str) -> ModelId {
        let tensors = [("rope_freqs.weight", 256), ("output.weight", 1024)];
        in_two_parts(state, id, "llama", &tensors)
    }

    /// #673: a side file no part here is read with is given back — a tied head
    /// beside part 0, or beside a middle part — and one a part reads stays.
    #[test]
    fn a_side_file_no_part_here_reads_is_given_back() {
        let state = test_state();
        let tensors = [("rope_freqs.weight", 256), ("token_embd.weight", 4096)];
        let model = in_two_parts(&state, "tied", "llama", &tensors);
        let dir = state.model_dir(&model.0);
        for file in [TIED_OUTPUT_FILENAME, ROPE_FREQS_FILENAME] {
            std::fs::write(dir.join(file), b"bytes").unwrap();
        }
        let manifest = state.model_registry.get_manifest(&model).unwrap();
        hold(&state, &model, 1);
        assert_eq!(state.side_files_no_part_reads(&manifest), [""; 0]);
        hold(&state, &model, 0);
        assert_eq!(
            state.side_files_no_part_reads(&manifest),
            [TIED_OUTPUT_FILENAME, ROPE_FREQS_FILENAME],
            "part 0 carries both"
        );
    }

    /// #673: part 0 given back while the last part stays leaves what that part
    /// is read with, cut out of it; with no other part here, nothing.
    #[test]
    fn what_part_0_carries_for_the_parts_that_stay_is_kept_as_it_goes() {
        let state = test_state();
        let tensors = [("token_embd.weight", 5)];
        let model = in_two_parts(&state, "tied", "llama", &tensors);
        let dir = state.model_dir(&model.0);
        std::fs::write(dir.join("shard_000.bin"), b"..a head..").unwrap();
        let mut manifest = state.model_registry.get_manifest(&model).unwrap();
        manifest.shards[0].size_bytes = 10;
        manifest.shards[0].tensors = vec![crate::types::ShardTensorEntry {
            name: "token_embd.weight".into(),
            gguf_offset: 1032,
            shard_offset: 3,
            size: 5,
        }];
        state.model_registry.remove_manifest(&model);
        state.model_registry.register_manifest(manifest);
        let head = dir.join(TIED_OUTPUT_FILENAME);
        hold(&state, &model, 0);
        crate::daemon::manifest::keep_what_part_0_carries(&state, &model);
        assert!(!head.exists(), "no other part of it is here");
        hold(&state, &model, 1);
        crate::daemon::manifest::keep_what_part_0_carries(&state, &model);
        assert_eq!(std::fs::read(&head).unwrap(), b" head");
    }

    /// FUTURE_WORK #672: the factors are asked for as a part lands, by the path
    /// every landing takes, and again by a request once a failed fetch is due:
    /// the landing alone asked, and a computer that held all its parts never
    /// asked again. A model held in no part here is never asked about.
    #[tokio::test(start_paused = true)]
    async fn a_landing_part_asks_for_its_models_rope_factors_and_a_request_asks_again() {
        let state = test_state();
        let model = a_llama_3(&state, "llama-3-in-parts");
        assert!(
            state.side_files_asked_for(&model, None).is_none(),
            "no part of it is here yet"
        );
        state.model_registry.record_shard_holder(
            crate::types::ShardId {
                model_id: model.clone(),
                index: 1,
            },
            state.identity.node_id().clone(),
        );

        crate::model::auto_manage::check_and_load_model(&state, &model, None).await;
        let fetch = state
            .models
            .side_file_fetches
            .get(&model)
            .map(|f| f.clone())
            .expect("the landing asked");
        drop(fetch.running.lock().await);
        let first = fetch.started.lock().expect("started");
        assert!(fetch.not_before.lock().is_some(), "and is held off");

        tokio::time::advance(std::time::Duration::from_secs(1)).await;
        state.side_files_for_a_load(&model).await;
        assert_eq!(*fetch.started.lock(), Some(first), "not asked again yet");
        tokio::time::advance(super::super::GEOMETRY_PROBE_COOLDOWN).await;
        let asked = tokio::time::Instant::now();
        state.side_files_for_a_load(&model).await;
        assert_eq!(*fetch.started.lock(), Some(asked), "a request asks again");
        assert_eq!(asked.elapsed(), std::time::Duration::ZERO, "and goes on");
    }

    /// FUTURE_WORK #672: a request about to load the model waits for a fetch
    /// under way, once, up to the budget past its start — offline it would
    /// otherwise wait out every retry, on every request.
    #[tokio::test(start_paused = true)]
    async fn a_request_waits_for_its_models_rope_factors_only_up_to_the_budget() {
        let state = test_state();
        let model = a_llama_3(&state, "llama-3-slow-link");
        state.model_registry.record_shard_holder(
            crate::types::ShardId {
                model_id: model.clone(),
                index: 1,
            },
            state.identity.node_id().clone(),
        );
        let fetch = state
            .models
            .side_file_fetches
            .entry(model.clone())
            .or_default()
            .clone();
        let _running = fetch.running.clone().try_lock_owned().unwrap();
        *fetch.started.lock() = Some(tokio::time::Instant::now());
        let waited = tokio::time::Instant::now();
        state.side_files_for_a_load(&model).await;
        assert_eq!(waited.elapsed(), super::super::GEOMETRY_PROBE_BUDGET);
        state.side_files_for_a_load(&model).await;
        assert_eq!(waited.elapsed(), super::super::GEOMETRY_PROBE_BUDGET);
    }

    /// #580: a header on disk is the answer as it is; with none and no source
    /// to fetch it from, the failure is remembered — the next request does not
    /// ask HuggingFace again — and a header that lands meanwhile is still found.
    #[tokio::test]
    async fn a_missing_header_is_fetched_by_one_accessor_and_a_failure_is_remembered() {
        let state = test_state();
        let model = ModelId("m-580".into());
        assert!(state.model_header_here(&model).await.is_none());
        assert!(
            state.models.header_fetch_retry_after.contains_key(&model),
            "a failed fetch is remembered for the cooldown"
        );
        let dir = state.model_dir(&model.0);
        std::fs::create_dir_all(&dir).unwrap();
        let header = dir.join(crate::model::shard::HEADER_FILENAME);
        std::fs::write(&header, b"GGUF").unwrap();
        assert_eq!(
            state.model_header_here(&model).await,
            Some(header),
            "a header on disk is used as it is, cooldown or not"
        );
    }

    /// #589: a caller waits for a fetch in flight only until the budget past
    /// that fetch's START — one wait for the several reads of a request, not
    /// one each — and a fetch it stopped waiting for has not failed: nothing
    /// is held off, and the header it lands is the next caller's.
    #[tokio::test(start_paused = true)]
    async fn a_header_fetch_outrunning_a_callers_wait_goes_on_for_the_next() {
        let state = test_state();
        let model = ModelId("m-589".into());
        let fetch = state
            .models
            .header_fetches
            .entry(model.clone())
            .or_default()
            .clone();
        // A fetch in flight, started now: its task holds `running`.
        let running = fetch.running.clone().try_lock_owned().unwrap();
        *fetch.started.lock() = Some(tokio::time::Instant::now());
        let waited = tokio::time::Instant::now();
        assert!(state.model_header_here(&model).await.is_none());
        assert!(
            waited.elapsed() >= super::super::GEOMETRY_PROBE_BUDGET,
            "a caller waits for the fetch in flight up to its budget"
        );
        assert!(
            !state.models.header_fetch_retry_after.contains_key(&model),
            "a fetch a caller stopped waiting for has not failed"
        );
        // Past the fetch's budget, the next read of the same request does not
        // wait again.
        let again = tokio::time::Instant::now();
        assert!(state.model_header_here(&model).await.is_none());
        assert_eq!(again.elapsed(), std::time::Duration::ZERO);
        // The fetch lands: the next caller finds the header.
        let dir = state.model_dir(&model.0);
        std::fs::create_dir_all(&dir).unwrap();
        let header = dir.join(crate::model::shard::HEADER_FILENAME);
        std::fs::write(&header, b"GGUF").unwrap();
        drop(running);
        assert_eq!(state.model_header_here(&model).await, Some(header));
    }

    fn src(repo: &str, file: &str) -> HfSource {
        HfSource {
            repo_id: repo.into(),
            filename: file.into(),
        }
    }

    fn build_for(source: HfSource, total: u64) -> CanonicalBuild {
        CanonicalBuild {
            source,
            total_size: total,
            header_size: 10,
            shard_sizes: vec![total - 10],
            shard_layers: vec![(0, 4)],
            shard_first_tensor: vec![(10, total - 10)],
            header_hash: [3; 32],
            resolved_at_ms: 0,
        }
    }

    /// Until an upload is verified a node must not fetch parts — it would
    /// take whichever upload it heard of first. Once one is verified, it may,
    /// but only against a manifest of THAT upload.
    #[test]
    fn nothing_is_fetched_until_the_canonical_upload_is_known_and_registered() {
        let state = test_state();
        let id = ModelId("x-q4-k-m".into());
        let a = src("stranger/X-GGUF", "X-Q4_K_M.gguf");
        assert!(
            state.canonical_allows_acquisition(&id),
            "no origin known at all: nothing to choose between"
        );
        state.note_origin_claim(&id, a.clone());
        assert!(
            !state.canonical_allows_acquisition(&id),
            "an unchecked upload waits"
        );

        state.adopt_canonical_build(&id, build_for(a.clone(), 1_000));
        assert!(
            !state.canonical_allows_acquisition(&id),
            "no manifest of the canonical upload registered yet"
        );
        assert!(crate::model::canonical::same_origin(
            &state.models.hf_sources.get(&id).unwrap(),
            &a
        ));
    }

    /// A peer's manifest of another upload is refused only once this node
    /// knows which upload the swarm uses — before that there is nothing to
    /// compare it with.
    #[test]
    fn a_manifest_of_another_upload_is_recognised_once_the_choice_is_known() {
        let state = test_state();
        let id = ModelId("x-q4-k-m".into());
        let shaped = |total: u64| {
            crate::model::manifest::build_manifest_from_gguf(
                crate::model::manifest::ManifestFromGguf {
                    id: id.clone(),
                    name: "x".into(),
                    architecture: crate::types::ModelArchitecture::Llama,
                    num_layers: 4,
                    total_size_bytes: total,
                    shard_count: 1,
                    shards: vec![crate::types::ShardInfo {
                        index: 0,
                        layer_range: (0, 4),
                        size_bytes: total - 10,
                        hash: [0; 32],
                        tensors: Vec::new(),
                    }],
                    publisher: crate::types::NodeId([0; 32]),
                    context_length: None,
                },
            )
        };
        let theirs = shaped(1_234);
        assert!(!state.manifest_is_another_upload(&theirs));
        state.adopt_canonical_build(
            &id,
            build_for(src("bartowski/X-GGUF", "X-Q4_K_M.gguf"), 1_000),
        );
        assert!(state.manifest_is_another_upload(&theirs));
        assert!(!state.manifest_is_another_upload(&shaped(1_000)));
    }

    /// FUTURE_WORK #158, the root of gotcha #776: before the canonical upload
    /// is known, a peer's manifest of another build replaced the one a running
    /// download was fetching against. While a download is under way — a part
    /// being written, or the gap before or between parts — it may not; once
    /// nothing is downloading, adoption is as before. A same-build manifest
    /// (hash updates) is never held back.
    #[test]
    fn a_peers_manifest_of_another_build_never_replaces_the_one_being_downloaded() {
        let state = test_state();
        let id = ModelId("x-q8-0".into());
        let shaped = |total: u64| {
            crate::model::manifest::build_manifest_from_gguf(
                crate::model::manifest::ManifestFromGguf {
                    id: id.clone(),
                    name: "x".into(),
                    architecture: crate::types::ModelArchitecture::Llama,
                    num_layers: 4,
                    total_size_bytes: total,
                    shard_count: 1,
                    shards: vec![crate::types::ShardInfo {
                        index: 0,
                        layer_range: (0, 4),
                        size_bytes: total - 10,
                        hash: [0; 32],
                        tensors: Vec::new(),
                    }],
                    publisher: crate::types::NodeId([0; 32]),
                    context_length: None,
                },
            )
        };
        // Ours: the upload a dashboard download is fetching. Theirs: another
        // upload, 3,808 bytes apart — the .220 gate's pair.
        state
            .model_registry
            .register_manifest(shaped(1_321_079_200));
        let theirs = shaped(1_321_083_008);
        assert_eq!(
            state.judge_peer_manifest(&theirs),
            PeerManifest::Adopt,
            "nothing downloading: last writer wins, as before"
        );

        let claim = state
            .models
            .claim_shard_download(&crate::types::ShardId {
                model_id: id.clone(),
                index: 0,
            })
            .unwrap();
        assert_eq!(
            state.judge_peer_manifest(&theirs),
            PeerManifest::ReplacesTheOneBeingDownloaded
        );
        assert_eq!(
            state.judge_peer_manifest(&shaped(1_321_079_200)),
            PeerManifest::Adopt,
            "the same build is not another build"
        );
        drop(claim);

        // The gap before the first part (or between parts): no claim, but a
        // download that began and has not finished.
        state.models.acquisition_progress.insert(
            id.clone(),
            crate::model::acquisition::AcquisitionStatus::new_downloading(
                id.clone(),
                1,
                1_321_079_200,
                "huggingface",
                "dashboard",
                "test",
            ),
        );
        assert_eq!(
            state.judge_peer_manifest(&theirs),
            PeerManifest::ReplacesTheOneBeingDownloaded
        );

        // And once the swarm's upload is known, another upload is that.
        state.adopt_canonical_build(
            &id,
            build_for(src("bartowski/X-GGUF", "X-Q8_0.gguf"), 1_321_079_200),
        );
        assert_eq!(
            state.judge_peer_manifest(&theirs),
            PeerManifest::AnotherUpload
        );
    }

    /// A refused upload is not "pending": a node whose HuggingFace access
    /// fails for every candidate falls back to fetching as before rather than
    /// never fetching at all.
    #[test]
    fn a_node_huggingface_refuses_is_not_held_waiting_for_ever() {
        let state = test_state();
        let id = ModelId("x-q4-k-m".into());
        let a = src("stranger/X-GGUF", "X-Q4_K_M.gguf");
        state.note_origin_claim(&id, a.clone());
        state.note_origin_refused(&id, &a, ORIGIN_REFUSED_TRANSIENT_SECS);
        assert!(state.canonical_allows_acquisition(&id));
    }

    /// The first claim becomes the provisional source; a later, better claim
    /// does NOT overwrite it — only a verified canonical upload does.
    #[test]
    fn only_a_verified_upload_replaces_the_source_a_node_fetches_from() {
        let state = test_state();
        let id = ModelId("x-q4-k-m".into());
        let first = src("stranger/X-GGUF", "X-Q4_K_M.gguf");
        let better = src("bartowski/X-GGUF", "X-Q4_K_M.gguf");
        state.note_origin_claim(&id, first.clone());
        state.note_origin_claim(&id, better.clone());
        assert!(crate::model::canonical::same_origin(
            &state.models.hf_sources.get(&id).unwrap(),
            &first
        ));
        assert!(crate::model::canonical::same_origin(
            &state.origin_candidates(&id)[0],
            &better
        ));
        state.adopt_canonical_build(&id, build_for(better.clone(), 1_000));
        assert!(crate::model::canonical::same_origin(
            &state.models.hf_sources.get(&id).unwrap(),
            &better
        ));
    }
}
