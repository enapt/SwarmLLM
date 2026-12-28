use std::collections::HashMap;
use std::sync::Arc;

use tokio::sync::{mpsc, watch};

use crate::daemon::SharedState;
use crate::error::SwarmError;
use crate::model::distribution;
use crate::model::manifest::ModelManifestExt;
use crate::model::shard::ShardStore;
use crate::types::{ModelId, ModelManifest, NetworkCommand, NodeId, ShardId};

/// Status of a model acquisition job.
#[derive(Clone, Debug, serde::Serialize)]
pub struct AcquisitionStatus {
    pub model_id: ModelId,
    pub state: AcquisitionState,
    pub total_shards: u32,
    pub downloaded_shards: u32,
    pub verified_shards: u32,
    pub failed_shards: u32,
    pub total_bytes: u64,
    pub downloaded_bytes: u64,
    /// Per-shard progress: index → bytes received so far.
    #[serde(default)]
    pub shard_progress: HashMap<u32, ShardProgress>,
    /// Bytes/sec download speed (rolling average).
    #[serde(default)]
    pub speed_bytes_per_sec: u64,
    /// Timestamp when acquisition started.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at: Option<chrono::DateTime<chrono::Utc>>,
    /// Recent log lines for the UI.
    #[serde(default)]
    pub log: std::collections::VecDeque<String>,
    /// Download source: "peers", "huggingface", or "mixed".
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub source: String,
    /// What triggered this: "auto_manage", "user", "encrypted_pipeline".
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub trigger: String,
}

const MAX_ACQUISITION_LOG_ENTRIES: usize = 200;

/// Rolling window (seconds) for computing per-job download speed from byte samples.
const SPEED_WINDOW_SECS: u64 = 10;

impl AcquisitionStatus {
    /// Create a new "Downloading" status with zeroed counters.
    pub fn new_downloading(
        model_id: ModelId,
        total_shards: u32,
        total_bytes: u64,
        source: impl Into<String>,
        trigger: impl Into<String>,
        initial_log: impl Into<String>,
    ) -> Self {
        Self {
            model_id,
            state: AcquisitionState::Downloading,
            total_shards,
            downloaded_shards: 0,
            verified_shards: 0,
            failed_shards: 0,
            total_bytes,
            downloaded_bytes: 0,
            shard_progress: HashMap::new(),
            speed_bytes_per_sec: 0,
            started_at: Some(chrono::Utc::now()),
            log: std::collections::VecDeque::from([initial_log.into()]),
            source: source.into(),
            trigger: trigger.into(),
        }
    }

    /// Take one more part into this job, keeping its totals at least what its
    /// parts add up to.
    ///
    /// Auto-manage fetches a model's parts from peers one at a time, into ONE
    /// job per model. The job was sized for its FIRST part (`total_shards` 1,
    /// that part's bytes) and every later part joined `shard_progress` with
    /// the totals reset to its own size, so the downloads panel read "2 of 1
    /// parts · 109 %" and the job read complete while a part still moved
    /// (2026-12-21, the live node completing Qwen3.5-9B). A job sized from
    /// the manifest (a Hugging Face download) already counts the part and
    /// keeps its totals.
    ///
    /// Prior art: Transmission's `tr_stat` measures a partial fetch against
    /// `sizeWhenDone`, the pieces WANTED, never the whole torrent, and
    /// `percentDone` stays in [0, 1]; taken whole.
    pub fn take_on_part(&mut self, index: u32, part_bytes: u64) {
        let part = self
            .shard_progress
            .entry(index)
            .or_insert_with(|| ShardProgress::new_downloading(index, part_bytes));
        // A part tried before and failed is moving again; a finished one
        // keeps its mark, which is what stops it being counted twice.
        if matches!(part.state, ShardState::Failed | ShardState::Pending) {
            part.state = ShardState::Downloading;
        }
        let parts = u32::try_from(self.shard_progress.len()).unwrap_or(u32::MAX);
        let bytes: u64 = self
            .shard_progress
            .values()
            .fold(0u64, |sum, part| sum.saturating_add(part.total_bytes));
        self.total_shards = self.total_shards.max(parts);
        self.total_bytes = self.total_bytes.max(bytes);
    }

    /// Whether a part of this job is still moving or being checked: a job is
    /// not done while one is, whatever its counts say.
    pub fn a_part_in_flight(&self) -> bool {
        self.shard_progress
            .values()
            .any(|part| matches!(part.state, ShardState::Downloading | ShardState::Verifying))
    }

    /// Append a log line, capping total entries to prevent unbounded growth.
    pub fn log_push(&mut self, msg: String) {
        if self.log.len() >= MAX_ACQUISITION_LOG_ENTRIES {
            self.log.pop_front();
        }
        self.log.push_back(msg);
    }
}

/// Progress for a single shard.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ShardProgress {
    pub index: u32,
    pub total_bytes: u64,
    pub downloaded_bytes: u64,
    pub state: ShardState,
}

impl ShardProgress {
    pub fn new_downloading(index: u32, total_bytes: u64) -> Self {
        Self {
            index,
            total_bytes,
            downloaded_bytes: 0,
            state: ShardState::Downloading,
        }
    }
}

/// Compute download progress as a 0–100 percentage (truncated).
///
/// Never over 100: a part fetched again after a failed check, or resumed,
/// can count bytes past the total.
pub fn shard_pct(downloaded_bytes: u64, total_bytes: u64) -> u32 {
    if total_bytes > 0 {
        ((downloaded_bytes as f64 / total_bytes as f64 * 100.0) as u32).min(100)
    } else {
        0
    }
}

/// The highest percentage an IN-FLIGHT download may advertise to the swarm.
///
/// This broadcast reports bytes moved, not a verified shard: the BLAKE3 check
/// runs after the last byte, and only `auto_manage::download` broadcasts
/// `DownloadState::Complete` once it passes. Advertising a literal 100 here is
/// indistinguishable from completion to a receiver that reads the percentage —
/// which every node released up to and including v0.3.184 does, via
/// `state == Complete || progress_pct >= 100`. Those nodes recorded the peer as
/// a HOLDER the moment the bytes landed, kept the claim when the hash check
/// failed, and only dropped it at the peer's next announce, which the next
/// retry then undid: 3039 reinstatements over 9 days on the live node.
///
/// Capping at 99 means an older peer never sees the value that trips it, so
/// the fleet is fixed without waiting for every node to update. The receiving
/// side is fixed properly in `daemon::dispatch::progress_claims_the_peer_holds_it`.
const IN_FLIGHT_MAX_PCT: u32 = 99;

/// The message telling the swarm this node is fetching `shard_id`, `pct` of
/// the way — every path that announces a download in flight builds it here,
/// so none can advertise the 100 that older receivers read as "holds it"
/// ([`IN_FLIGHT_MAX_PCT`]). Other computers count the fetch as a holder on
/// its way (`peer_shard_downloads`), so they do not fetch the same part too.
pub fn in_flight_progress(
    node_id: &NodeId,
    shard_id: &ShardId,
    pct: u32,
) -> crate::types::SwarmMessage {
    crate::types::SwarmMessage::ShardDownloadProgress(crate::types::ShardDownloadProgress {
        node_id: node_id.clone(),
        shard_id: shard_id.clone(),
        progress_pct: pct.min(IN_FLIGHT_MAX_PCT),
        state: crate::types::DownloadState::Downloading,
    })
}

/// How far a part moves before this node says so again.
const TELL_EVERY_PCT: u32 = 5;

/// The longest a moving part goes unmentioned: receivers forget a fetch whose
/// figure has not moved in 90 s (`health::monitor::DOWNLOAD_STALL_THRESHOLD`),
/// and a slow link can take longer than that to move [`TELL_EVERY_PCT`].
const TELL_AT_LEAST_EVERY: std::time::Duration = std::time::Duration::from_secs(45);

/// What the swarm was last told of one part on its way here, and when. The one
/// rule for how often that is said, wherever the part comes from (#620).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProgressTold(Option<(u32, std::time::Instant)>);

impl ProgressTold {
    /// The figure to tell now that the part is `pct` of the way, if one is due:
    /// the first always, then every [`TELL_EVERY_PCT`], or any movement after
    /// [`TELL_AT_LEAST_EVERY`].
    pub fn due(&mut self, pct: u32, now: std::time::Instant) -> Option<u32> {
        let due = self.0.is_none_or(|(last, at)| {
            pct >= last + TELL_EVERY_PCT
                || (pct > last && now.saturating_duration_since(at) >= TELL_AT_LEAST_EVERY)
        });
        due.then(|| {
            self.0 = Some((pct, now));
            pct
        })
    }
}

/// Tell the swarm a part this node fetches from its origin is `pct` of the way,
/// where that is due ([`ProgressTold::due`]).
pub fn tell_progress_if_due(
    net_tx: &tokio::sync::mpsc::Sender<crate::types::NetworkCommand>,
    node_id: &NodeId,
    shard_id: &ShardId,
    pct: u32,
    told: &mut ProgressTold,
) {
    if let Some(pct) = told.due(pct, std::time::Instant::now()) {
        let msg = in_flight_progress(node_id, shard_id, pct);
        let _ = net_tx.try_send(crate::types::NetworkCommand::Broadcast(msg));
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ShardState {
    Pending,
    Downloading,
    Verifying,
    Complete,
    Failed,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AcquisitionState {
    /// Waiting for manifest from network.
    AwaitingManifest,
    /// Manifest received, downloading shards.
    Downloading,
    /// All shards downloaded and verified.
    Complete,
    /// Acquisition failed.
    Failed { reason: String },
    /// The user stopped it.
    ///
    /// Distinct from `Failed` because it is not a failure: somebody pressed
    /// Cancel and got what they asked for. It was reported as
    /// `Failed { reason: "Cancelled by user" }`, which the dashboard renders in
    /// red as "Download failed — check Activity log for details", telling a
    /// non-technical user that something went wrong with the thing they had
    /// just deliberately done.
    Cancelled,
}

/// How often a job reads which of its parts are on disk (#420).
const RECONCILE_EVERY: std::time::Duration = std::time::Duration::from_secs(10);

/// A job that has ended — finished, failed or cancelled — is never reconciled.
fn job_is_over(state: &AcquisitionState) -> bool {
    matches!(
        state,
        AcquisitionState::Complete | AcquisitionState::Failed { .. } | AcquisitionState::Cancelled
    )
}

/// Command sent to the AcquisitionManager.
#[derive(Debug)]
pub enum AcquisitionCommand {
    /// Request acquisition of a model by ID.
    /// The manifest must already be known in the model_registry.
    Acquire { model_id: ModelId },
    /// A chunk of a part reached the disk: where it starts and how long it
    /// is. The network manager writes the bytes; a job only counts progress,
    /// so the chunk itself is not sent — it was cloned on the network loop,
    /// 8 MiB a chunk, to be read for its length (#619).
    ShardDataReceived {
        shard_id: ShardId,
        offset: u64,
        chunk_len: u64,
        total_size: u64,
    },
}

/// Manages the lifecycle of acquiring models from the network.
///
/// Security model:
/// - Only downloads models whose manifest is known from the network (via GossipSub/DHT)
/// - Manifests must pass BLAKE3 hash verification before being trusted
/// - Each downloaded shard is BLAKE3-verified against the manifest
/// - Failed shards are quarantined and the serving peer's trust score is penalized
pub struct AcquisitionManager {
    shared_state: Arc<SharedState>,
    shard_store: ShardStore,
    network_tx: mpsc::Sender<NetworkCommand>,
    command_rx: mpsc::Receiver<AcquisitionCommand>,
    shutdown_rx: watch::Receiver<bool>,
    /// Active acquisition jobs keyed by model ID.
    jobs: HashMap<ModelId, AcquisitionJob>,
}

struct AcquisitionJob {
    manifest: ModelManifest,
    status: AcquisitionStatus,
    /// How far along each part is on disk: the end of its latest chunk.
    shard_bytes: HashMap<u32, u64>,
    /// For speed calculation: (timestamp, cumulative_bytes) samples.
    speed_samples: Vec<(std::time::Instant, u64)>,
}

impl AcquisitionManager {
    pub fn new(
        shared_state: Arc<SharedState>,
        network_tx: mpsc::Sender<NetworkCommand>,
        command_rx: mpsc::Receiver<AcquisitionCommand>,
        shutdown_rx: watch::Receiver<bool>,
    ) -> Self {
        let shard_store = shared_state.shard_store();
        Self {
            shared_state,
            shard_store,
            network_tx,
            command_rx,
            shutdown_rx,
            jobs: HashMap::new(),
        }
    }

    pub async fn run(mut self) -> Result<(), SwarmError> {
        tracing::info!(target: "swarmllm::model::acquisition", "AcquisitionManager running");

        let mut reconcile = tokio::time::interval(RECONCILE_EVERY);
        reconcile.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                // Commands before the tick, so the chunks already queued are
                // counted before the disk is read.
                biased;
                _ = self.shutdown_rx.changed() => {
                    if *self.shutdown_rx.borrow() {
                        tracing::info!(target: "swarmllm::model::acquisition", "AcquisitionManager shutting down");
                        break;
                    }
                }
                cmd = self.command_rx.recv() => {
                    match cmd {
                        Some(AcquisitionCommand::Acquire { model_id }) => {
                            self.handle_acquire(model_id).await;
                        }
                        Some(AcquisitionCommand::ShardDataReceived {
                            shard_id, offset, chunk_len, total_size,
                        }) => {
                            self.handle_shard_data(shard_id, offset, chunk_len, total_size).await;
                        }
                        None => break,
                    }
                }
                _ = reconcile.tick() => self.reconcile_parts_on_disk(),
            }
        }

        Ok(())
    }

    /// A job learns a part's progress from the chunks the network manager
    /// sends it, and a part another download writes sends it none: refused a
    /// second writer (#418), the job showed the part downloading for good while
    /// the other download — the automatic pass from HuggingFace, or one handed
    /// on after this job's peers failed — landed it (#420). So each tick reads
    /// the parts whole and credited here, whoever wrote them (Kubernetes'
    /// level-triggered reconcile: the next pass converges whatever message was
    /// missed). A job the owner cancelled is dropped: Cancel writes only the
    /// published entry, and the job would otherwise call the model ready.
    fn reconcile_parts_on_disk(&mut self) {
        let progress_map = &self.shared_state.models.acquisition_progress;
        let mut cancelled = Vec::new();
        let mut changed = Vec::new();
        for (model_id, job) in self.jobs.iter_mut() {
            if job_is_over(&job.status.state) {
                continue;
            }
            if progress_map
                .get(model_id)
                .is_some_and(|s| s.state == AcquisitionState::Cancelled)
            {
                cancelled.push(model_id.clone());
                continue;
            }
            // Every part not yet settled, tracked or not: a part handed to the
            // automatic pass is no longer in `shard_progress` at all.
            let unsettled: Vec<u32> = job
                .manifest
                .shards
                .iter()
                .map(|s| s.index)
                .filter(|index| {
                    !job.status.shard_progress.get(index).is_some_and(|sp| {
                        matches!(
                            sp.state,
                            ShardState::Verifying | ShardState::Complete | ShardState::Failed
                        )
                    })
                })
                .collect();
            if unsettled.is_empty() {
                continue;
            }
            let here = self.shared_state.parts_landed_here(&job.manifest);
            let landed: Vec<u32> = unsettled
                .into_iter()
                .filter(|index| here.contains(index))
                .collect();
            if landed.is_empty() {
                continue;
            }
            for index in landed {
                let total = job
                    .manifest
                    .shards
                    .iter()
                    .find(|s| s.index == index)
                    .map(|s| s.size_bytes)
                    .unwrap_or(0);
                let sp = job
                    .status
                    .shard_progress
                    .entry(index)
                    .or_insert_with(|| ShardProgress {
                        index,
                        total_bytes: total,
                        downloaded_bytes: 0,
                        state: ShardState::Pending,
                    });
                sp.downloaded_bytes = total;
                sp.state = ShardState::Complete;
                job.status.downloaded_shards += 1;
                job.status.verified_shards += 1;
                job.status
                    .log_push(format!("Shard {index} arrived through another download"));
            }
            progress_map.insert(model_id.clone(), job.status.clone());
            changed.push(model_id.clone());
        }
        for model_id in cancelled {
            self.jobs.remove(&model_id);
        }
        for model_id in changed {
            self.finish_if_all_done(&model_id);
        }
    }

    /// Start acquiring a model from the network.
    async fn handle_acquire(&mut self, model_id: ModelId) {
        // Check if already acquiring
        if self.jobs.contains_key(&model_id) {
            tracing::info!(model = %model_id, "Model acquisition already in progress");
            return;
        }

        // SECURITY: The manifest MUST come from the network registry, not from disk.
        // This ensures we're downloading a model that the network knows about.
        let manifest = match self.shared_state.model_registry.get_manifest(&model_id) {
            Some(m) => m,
            None => {
                tracing::warn!(
                    model = %model_id,
                    "Cannot acquire model: manifest not found in network registry"
                );
                let status = AcquisitionStatus {
                    model_id: model_id.clone(),
                    state: AcquisitionState::AwaitingManifest,
                    total_shards: 0,
                    downloaded_shards: 0,
                    verified_shards: 0,
                    failed_shards: 0,
                    total_bytes: 0,
                    downloaded_bytes: 0,
                    shard_progress: HashMap::new(),
                    speed_bytes_per_sec: 0,
                    started_at: Some(chrono::Utc::now()),
                    log: std::collections::VecDeque::from([
                        "Waiting for manifest from network...".into()
                    ]),
                    source: "peers".to_string(),
                    trigger: "user".to_string(),
                };
                self.publish_progress(&model_id, &status);
                self.jobs.insert(
                    model_id.clone(),
                    AcquisitionJob {
                        manifest: ModelManifest {
                            id: model_id.clone(),
                            name: String::new(),
                            architecture: crate::types::ModelArchitecture::Llama,
                            num_layers: 0,
                            num_params_billions: 0.0,
                            quantization: crate::types::Quantization::Q4KM,
                            total_size_bytes: 0,
                            shard_count: 0,
                            shards: vec![],
                            tokenizer_hash: [0u8; 32],
                            manifest_hash: [0u8; 32],
                            publisher: NodeId([0u8; 32]),
                            publish_date: chrono::Utc::now(),
                            license: String::new(),
                            mmproj: None,
                            context_length: None,
                            header: None,
                        },
                        status,
                        shard_bytes: HashMap::new(),
                        speed_samples: Vec::new(),
                    },
                );
                return;
            }
        };

        // SECURITY: Strict verification for peer-received manifests
        if let Err(e) = manifest.verify_hash_strict() {
            tracing::error!(
                model = %model_id,
                error = %e,
                "Manifest hash verification failed — refusing to download (possible poisoning)"
            );
            return;
        }

        tracing::info!(
            model = %model_id,
            shards = manifest.shard_count,
            size_bytes = manifest.total_size_bytes,
            "DIAG: handle_acquire starting"
        );

        // Save the verified manifest to disk
        let model_dir = self.shard_store.model_dir(&model_id);
        if let Err(e) = manifest.save_to_dir(&model_dir) {
            let reason = format!("Failed to save manifest: {e}");
            tracing::error!(model = %model_id, error = %e, "Failed to save manifest");
            // Mark the job Failed so the dashboard doesn't show it stuck in
            // Downloading forever (we already inserted progress as Downloading
            // when the job was registered).
            if let Some(job) = self.jobs.get_mut(&model_id) {
                job.status.state = AcquisitionState::Failed {
                    reason: reason.clone(),
                };
                self.shared_state
                    .models
                    .acquisition_progress
                    .insert(model_id.clone(), job.status.clone());
            }
            self.shared_state
                .schedule_acquisition_cleanup(model_id.clone());
            return;
        }

        let total_bytes = manifest.total_size_bytes;
        let total_shards = manifest.shard_count;

        // Determine which shards we need (rarest-first)
        let needed =
            distribution::select_rarest_shards(&manifest, &self.shared_state.model_registry);

        // Filter out shards we already have locally and verified
        let needed: Vec<_> = needed
            .into_iter()
            .filter(|sid| {
                let path = self.shard_store.shard_path(&sid.model_id, sid.index);
                if !path.exists() {
                    return true;
                }
                // If file exists, verify it against manifest.
                //
                // KeepBytes because this is a QUESTION — "is this shard still
                // missing?" — not a verdict. It ran with the accept-gate's
                // behaviour and so quarantined as a side effect of being
                // asked, which is a destructive answer to a read-only
                // question. What it needs is the boolean; the decision about
                // the bytes belongs to the passes that own it.
                let shard_info = manifest.shards.iter().find(|s| s.index == sid.index);
                match shard_info {
                    Some(info) => self
                        .shard_store
                        .verify_shard(
                            &sid.model_id,
                            info,
                            crate::model::shard::OnMismatch::KeepBytes,
                            &self.shared_state.parts_checked(),
                            crate::model::shard::Reread::IfChanged,
                        )
                        .is_err(),
                    None => true,
                }
            })
            .collect();

        // Build initial per-shard progress
        let mut shard_prog: HashMap<u32, ShardProgress> = HashMap::new();
        for s in &manifest.shards {
            let already_local = !needed.iter().any(|sid| sid.index == s.index);
            shard_prog.insert(
                s.index,
                ShardProgress {
                    index: s.index,
                    total_bytes: s.size_bytes,
                    downloaded_bytes: if already_local { s.size_bytes } else { 0 },
                    state: if already_local {
                        ShardState::Complete
                    } else {
                        ShardState::Pending
                    },
                },
            );
        }

        let already_bytes: u64 = manifest
            .shards
            .iter()
            .filter(|s| !needed.iter().any(|sid| sid.index == s.index))
            .map(|s| s.size_bytes)
            .sum();

        let already_done = total_shards.saturating_sub(needed.len() as u32);
        let mut status = AcquisitionStatus::new_downloading(
            model_id.clone(),
            total_shards,
            total_bytes,
            "peers",
            "user",
            format!(
                "Starting acquisition: {} shards to download ({} total)",
                needed.len(),
                format_bytes_short(total_bytes)
            ),
        );
        status.downloaded_shards = already_done;
        status.verified_shards = already_done;
        status.downloaded_bytes = already_bytes;
        status.shard_progress = shard_prog;
        self.publish_progress(&model_id, &status);

        self.jobs.insert(
            model_id.clone(),
            AcquisitionJob {
                manifest: manifest.clone(),
                status,
                shard_bytes: HashMap::new(),
                speed_samples: vec![(std::time::Instant::now(), already_bytes)],
            },
        );

        if needed.is_empty() {
            tracing::info!(model = %model_id, "All shards already present and verified");
            if let Some(job) = self.jobs.get_mut(&model_id) {
                job.status.state = AcquisitionState::Complete;
                job.status
                    .log_push("All shards already present and verified".into());
                self.shared_state
                    .models
                    .acquisition_progress
                    .insert(model_id.clone(), job.status.clone());
            }
            self.register_model(&model_id, &manifest);
            return;
        }

        tracing::info!(
            model = %model_id,
            needed_shards = needed.len(),
            total_shards,
            "DIAG: handle_acquire requesting shards"
        );

        // Request each needed shard from the network with retry logic
        for shard_id in &needed {
            let mut failed_peers: Vec<NodeId> = Vec::new();
            let mut success = false;

            for attempt in 0..3u32 {
                // Find peers that hold this shard, excluding previously failed ones
                let holders = self.shared_state.model_registry.places_to_ask(shard_id);
                let eligible: Vec<_> = holders
                    .iter()
                    .filter(|h| !failed_peers.contains(h))
                    .cloned()
                    .collect();

                if eligible.is_empty() {
                    if attempt == 0 && holders.is_empty() {
                        tracing::warn!(
                            model = %model_id,
                            shard = shard_id.index,
                            "No known holders for shard"
                        );
                    } else {
                        tracing::warn!(
                            model = %model_id,
                            shard = shard_id.index,
                            attempt = attempt + 1,
                            "No eligible holders remaining after excluding failed peers"
                        );
                    }
                    break;
                }

                // Pick the best peer (lowest latency, highest trust). The
                // helper also drops the local node and, in private mode,
                // anything outside the pool.
                let eligible_vec: Vec<NodeId> = eligible.to_vec();
                let Some(target) = self
                    .shared_state
                    .select_best_allowed_peer(&eligible_vec, shard_id)
                else {
                    tracing::warn!(
                        model = %model_id,
                        shard = shard_id.index,
                        holders = eligible_vec.len(),
                        "No permitted peer holds this shard (all local, or outside the pool \
                         in private mode) — cannot download"
                    );
                    break;
                };

                // Send directed shard transfer request to the target peer.
                // Resume from any existing partial `.tmp` so we don't truncate
                // bytes already on disk (write_chunk truncates on offset==0).
                let resume_offset = self
                    .shard_store
                    .tmp_size(&shard_id.model_id, shard_id.index);
                let request = crate::types::ShardRequest {
                    shard_id: shard_id.clone(),
                    chunk_offset: resume_offset,
                    chunk_size: crate::network::protocol::SHARD_CHUNK_SIZE,
                };

                // Look up the peer's libp2p PeerId bytes for directed request_response
                let peer_id_bytes = self
                    .shared_state
                    .peer_registry
                    .get(&target)
                    .and_then(|p| p.peer_id_bytes.clone());

                match peer_id_bytes {
                    Some(bytes) => {
                        let cmd = NetworkCommand::SendShardRequest {
                            target_peer_bytes: bytes,
                            request,
                        };
                        if let Err(e) = self.network_tx.send(cmd).await {
                            tracing::warn!(
                                error = %e,
                                attempt = attempt + 1,
                                "Failed to send shard request; NetworkManager handles actual retries on OutboundFailure"
                            );
                            failed_peers.push(target);
                            continue;
                        }
                        success = true;
                    }
                    None => {
                        tracing::warn!(
                            peer = %target,
                            attempt = attempt + 1,
                            "Cannot send shard request: peer_id_bytes not available"
                        );
                        failed_peers.push(target);
                        continue;
                    }
                }

                tracing::info!(
                    model = %model_id,
                    shard = shard_id.index,
                    peer = %target,
                    attempt = attempt + 1,
                    "Requested shard transfer"
                );
                break;
            }

            // Update status log and mark shard as downloading
            if let Some(job) = self.jobs.get_mut(&model_id) {
                let msg = if success {
                    format!("Requesting shard {}", shard_id.index)
                } else {
                    format!(
                        "Failed to request shard {} after 3 attempts",
                        shard_id.index
                    )
                };
                job.status.log_push(msg);
                if success {
                    if let Some(sp) = job.status.shard_progress.get_mut(&shard_id.index) {
                        sp.state = ShardState::Downloading;
                    }
                }
                self.shared_state
                    .models
                    .acquisition_progress
                    .insert(model_id.clone(), job.status.clone());
            }

            // If we never managed to dispatch a request (no reachable holder), mark
            // this shard as P2P-exhausted so auto-manage takes the HF fallback path
            // on its next evaluation. Without this, handle_acquire silently gives up
            // when every holder has disconnected. Also reset shard_progress state so
            // auto_manage/scoring.rs's is_shard_in_progress gate doesn't block HF.
            if !success {
                self.shared_state
                    .models
                    .shard_p2p_failed
                    .insert(shard_id.clone());
                // Remove the shard_progress entry from BOTH the job status and the
                // published progress map, so auto_manage/scoring.rs's is_shard_in_progress
                // gate no longer blocks HF fallback. The job also has its own copy
                // that gets re-published on each iteration of the outer loop.
                if let Some(job) = self.jobs.get_mut(&model_id) {
                    job.status.shard_progress.remove(&shard_id.index);
                }
                if let Some(mut entry) = self
                    .shared_state
                    .models
                    .acquisition_progress
                    .get_mut(&model_id)
                {
                    entry.shard_progress.remove(&shard_id.index);
                }
                tracing::warn!(
                    model = %model_id,
                    shard = shard_id.index,
                    "P2P exhausted in handle_acquire — marking for HF fallback"
                );
                let display = self.shared_state.model_registry.display_name(&model_id);
                self.shared_state.emit_activity(
                    crate::daemon::state::ActivityEvent::new(
                        "download",
                        "shard_p2p_exhausted",
                        format!(
                            "No computers served part {} of {} — falling back to HuggingFace",
                            shard_id.index + 1,
                            display
                        ),
                    )
                    .with_model(model_id.0.clone())
                    .with_detail_num(shard_id.index as i64)
                    .with_toast("warning", 5000),
                );
                self.shared_state.models.auto_manage_notify.notify_one();
            }
        }
    }

    /// Handle incoming shard data from a peer.
    async fn handle_shard_data(
        &mut self,
        shard_id: ShardId,
        offset: u64,
        chunk_len: u64,
        total_size: u64,
    ) {
        let model_id = shard_id.model_id.clone();
        let shard_index = shard_id.index;

        // NOTE: chunk bytes and `.tmp → .bin` finalize are owned by NetworkManager
        // (src/network/manager.rs handle_response::ShardData path). Writing here too
        // created a race: if this mpsc-queued task fell behind manager.rs's direct
        // writes and ran finalize_shard on a partial `.tmp`, it clobbered the
        // already-finalized `.bin` with mostly-zero content. AcquisitionManager now
        // just tracks progress and verifies the file that manager.rs produced.
        let progress_map = &self.shared_state.models.acquisition_progress;
        let node_id = self.shared_state.identity.node_id().clone();

        let Some(job) = self.jobs.get_mut(&model_id) else {
            tracing::debug!(model = %model_id, "Received shard chunk for unknown job — ignoring");
            return;
        };
        // A part already settled — verified, failed, or found on disk by
        // `reconcile_parts_on_disk` — has nothing more to say: a late chunk set
        // it back to downloading and verified it, and counted it, again (#420).
        if job
            .status
            .shard_progress
            .get(&shard_index)
            .is_some_and(|sp| matches!(sp.state, ShardState::Complete | ShardState::Failed))
        {
            return;
        }

        // Track progress. A part is as far along as the end of its latest
        // chunk on disk, not the sum of what this run received (#191): a
        // transfer resumed from a partial file — an earlier run's, or a
        // computer that stopped answering — starts past 0, and summed it never
        // reached the part's size, while a restart from 0 counted twice.
        let received = job.shard_bytes.entry(shard_index).or_insert(0);
        *received = offset.saturating_add(chunk_len);
        job.status.downloaded_bytes += chunk_len;

        // Update per-shard progress
        if let Some(sp) = job.status.shard_progress.get_mut(&shard_index) {
            sp.downloaded_bytes = *received;
            sp.state = ShardState::Downloading;
        }

        // Update speed using the rolling SPEED_WINDOW_SECS window.
        let now = std::time::Instant::now();
        job.speed_samples.push((now, job.status.downloaded_bytes));
        let window = std::time::Duration::from_secs(SPEED_WINDOW_SECS);
        job.speed_samples
            .retain(|(t, _)| now.duration_since(*t) <= window);
        if job.speed_samples.len() >= 2 {
            let first = &job.speed_samples[0];
            let last = &job.speed_samples[job.speed_samples.len() - 1];
            let dt = last.0.duration_since(first.0).as_secs_f64();
            if dt > 0.1 {
                job.status.speed_bytes_per_sec = ((last.1 - first.1) as f64 / dt) as u64;
            }
        }

        // Publish progress
        progress_map.insert(model_id.clone(), job.status.clone());

        // Check if this shard is complete (guard against duplicate completion)
        let already_done = job
            .status
            .shard_progress
            .get(&shard_index)
            .map(|sp| matches!(sp.state, ShardState::Complete | ShardState::Failed))
            .unwrap_or(false);
        if *received >= total_size && !already_done {
            // manager.rs has already finalized (.tmp → .bin) before we see this
            // message (synchronous in its handler; we're async-processing a queue).
            // Verify the finalized .bin against the manifest hash.

            // SECURITY: Verify the completed shard against the manifest hash
            let shard_info_cloned = job
                .manifest
                .shards
                .iter()
                .find(|s| s.index == shard_index)
                .cloned();

            match shard_info_cloned {
                Some(info) => {
                    // Mark as verifying
                    if let Some(sp) = job.status.shard_progress.get_mut(&shard_index) {
                        sp.state = ShardState::Verifying;
                    }
                    job.status.log_push(format!(
                        "Shard {} complete ({}) — verifying BLAKE3 hash...",
                        shard_index,
                        format_bytes_short(total_size)
                    ));
                    progress_map.insert(model_id.clone(), job.status.clone());

                    // Bytes just written by a download: if they are not what
                    // was asked for they are worth nothing and no other copy is
                    // lost by discarding them.
                    match self.shard_store.verify_shard(
                        &model_id,
                        &info,
                        crate::model::shard::OnMismatch::Quarantine,
                        &self.shared_state.parts_checked(),
                        crate::model::shard::Reread::Always,
                    ) {
                        Ok(_) => {
                            job.status.downloaded_shards += 1;
                            job.status.verified_shards += 1;
                            if let Some(sp) = job.status.shard_progress.get_mut(&shard_index) {
                                sp.state = ShardState::Complete;
                            }
                            job.status.log_push(format!(
                                "Shard {} verified OK ({}/{})",
                                shard_index, job.status.verified_shards, job.status.total_shards
                            ));
                            tracing::info!(
                                model = %model_id,
                                shard = shard_index,
                                "Shard downloaded and verified"
                            );

                            // Register as shard holder
                            self.shared_state
                                .model_registry
                                .record_shard_holder(shard_id, node_id);
                        }
                        Err(e) => {
                            job.status.failed_shards += 1;
                            if let Some(sp) = job.status.shard_progress.get_mut(&shard_index) {
                                sp.state = ShardState::Failed;
                            }
                            job.status.log_push(format!(
                                "Shard {} FAILED verification: {}",
                                shard_index, e
                            ));
                            tracing::warn!(
                                model = %model_id,
                                shard = shard_index,
                                error = %e,
                                "Downloaded shard failed verification — quarantined, penalizing peer"
                            );
                            let display = self.shared_state.model_registry.display_name(&model_id);
                            self.shared_state.emit_activity(
                                crate::daemon::state::ActivityEvent::new(
                                    "download",
                                    "shard_verify_failed",
                                    format!(
                                        "Part {} of {} failed BLAKE3 verification: {}",
                                        shard_index + 1,
                                        display,
                                        e
                                    ),
                                )
                                .with_model(model_id.0.clone())
                                .with_detail_num(shard_index as i64)
                                .with_toast("error", 6000),
                            );
                        }
                    }
                }
                None => {
                    job.status.failed_shards += 1;
                    if let Some(sp) = job.status.shard_progress.get_mut(&shard_index) {
                        sp.state = ShardState::Failed;
                    }
                    job.status.log_push(format!(
                        "Shard {} not found in manifest — discarding",
                        shard_index
                    ));
                    tracing::error!(
                        model = %model_id,
                        shard = shard_index,
                        "Shard not found in manifest — discarding"
                    );
                    let _ = self.shard_store.delete_shard(&model_id, shard_index);
                }
            }

            // Publish updated progress
            progress_map.insert(model_id.clone(), job.status.clone());

            self.finish_if_all_done(&model_id);
        }
    }

    /// Declare a job finished once every part is verified or failed — from a
    /// chunk's verdict or a part found on disk (#420).
    fn finish_if_all_done(&mut self, model_id: &ModelId) {
        let progress_map = &self.shared_state.models.acquisition_progress;
        let Some(job) = self.jobs.get_mut(model_id) else {
            return;
        };
        if job_is_over(&job.status.state) {
            return;
        }
        // Check if all shards are done
        // Guard: don't declare completion when total_shards is 0 (dummy/placeholder manifest)
        let all_done = job.status.total_shards > 0
            && job.status.verified_shards + job.status.failed_shards >= job.status.total_shards;
        if all_done {
            if job.status.failed_shards == 0 {
                job.status.state = AcquisitionState::Complete;
                job.status.speed_bytes_per_sec = 0;
                let elapsed = job
                    .status
                    .started_at
                    .map(|s| (chrono::Utc::now() - s).num_seconds().max(1) as u64)
                    .unwrap_or(1);
                let avg_speed = job.status.total_bytes / elapsed;
                job.status.log_push(format!(
                    "Acquisition complete! {} in {}s (avg {})",
                    format_bytes_short(job.status.total_bytes),
                    elapsed,
                    format_speed(avg_speed)
                ));
                progress_map.insert(model_id.clone(), job.status.clone());
                let manifest = job.manifest.clone();
                tracing::info!(model = %model_id, "Model acquisition complete");
                self.register_model(model_id, &manifest);
                let display = self.shared_state.model_registry.display_name(model_id);
                self.shared_state.emit_activity(
                    crate::daemon::state::ActivityEvent::new(
                        "download",
                        "model_download_complete",
                        format!(
                            "All parts of {} downloaded and verified — model ready",
                            display
                        ),
                    )
                    .with_model(model_id.0.clone())
                    .with_detail_str("p2p".to_string())
                    .with_toast("success", 8000),
                );
                self.shared_state
                    .schedule_acquisition_cleanup(model_id.clone());
            } else {
                let reason = format!(
                    "{} of {} shards failed verification",
                    job.status.failed_shards, job.status.total_shards
                );
                job.status.log_push(format!("FAILED: {}", reason));
                job.status.state = AcquisitionState::Failed {
                    reason: reason.clone(),
                };
                progress_map.insert(model_id.clone(), job.status.clone());
                let display = self.shared_state.model_registry.display_name(model_id);
                self.shared_state.emit_activity(
                    crate::daemon::state::ActivityEvent::new(
                        "download",
                        "model_acquisition_failed",
                        format!("Acquisition of {} failed: {}", display, reason),
                    )
                    .with_model(model_id.0.clone())
                    .with_toast("error", 8000),
                );
                self.shared_state
                    .schedule_acquisition_cleanup(model_id.clone());
            }
        }
    }

    /// Publish acquisition progress to SharedState for WebSocket/API consumption.
    fn publish_progress(&self, model_id: &ModelId, status: &AcquisitionStatus) {
        self.shared_state
            .models
            .acquisition_progress
            .insert(model_id.clone(), status.clone());
    }

    /// Register a fully acquired model and load available shards for inference.
    fn register_model(&self, model_id: &ModelId, manifest: &ModelManifest) {
        // Persist manifest to DB
        if let Err(e) = self
            .shared_state
            .model_registry
            .persist_manifest(&self.shared_state.db, manifest)
        {
            tracing::error!(model = %model_id, error = %e, "Failed to persist manifest to DB");
        }

        if let Some(mut entry) = self
            .shared_state
            .models
            .acquisition_progress
            .get_mut(model_id)
        {
            entry.log_push("Loading model from shards for inference...".into());
        }

        // Load from shards — no full GGUF reconstruction needed.
        // check_and_load_model handles both partial and complete shard sets.
        // The dashboard signal in spawn_check_and_load was previously missing
        // here; aligning with the other two sites means a freshly acquired
        // model triggers an immediate Models tab refresh (the subsequent
        // model_download_complete activity event would refresh anyway, but
        // the explicit signal removes the dependency on event ordering).
        crate::model::auto_manage::spawn_check_and_load(
            self.shared_state.clone(),
            model_id.clone(),
        );
    }
}

fn format_bytes_short(bytes: u64) -> String {
    if bytes >= 1_073_741_824 {
        format!("{:.1} GB", bytes as f64 / 1_073_741_824.0)
    } else if bytes >= 1_048_576 {
        format!("{:.1} MB", bytes as f64 / 1_048_576.0)
    } else {
        format!("{} KB", bytes / 1024)
    }
}

fn format_speed(bytes_per_sec: u64) -> String {
    if bytes_per_sec >= 1_048_576 {
        format!("{:.1} MB/s", bytes_per_sec as f64 / 1_048_576.0)
    } else if bytes_per_sec >= 1024 {
        format!("{:.0} KB/s", bytes_per_sec as f64 / 1024.0)
    } else {
        format!("{} B/s", bytes_per_sec)
    }
}

// ── Torrent-style parallel P2P download ────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// 2026-12-21: auto-manage fetched three parts of one model from peers
    /// into one job made for the first, and the downloads panel read "2 of 1
    /// parts · 109 %" — complete while the third still moved. The job counts
    /// every part it takes on, and is done only when none is moving.
    #[test]
    fn a_job_fetching_parts_one_at_a_time_counts_every_part_it_took_on() {
        let mut job = AcquisitionStatus::new_downloading(
            ModelId("m".into()),
            1,
            700,
            "peers",
            "auto_manage",
            "P2P: downloading part 1 from another computer",
        );
        job.shard_progress
            .insert(0, ShardProgress::new_downloading(0, 700));
        job.take_on_part(1, 500);
        job.take_on_part(9, 300);
        job.take_on_part(1, 500);
        assert_eq!(job.total_shards, 3, "each part counted once");
        assert_eq!(job.total_bytes, 1_500);

        for index in [0, 1] {
            let part = job.shard_progress.get_mut(&index).unwrap();
            part.state = ShardState::Complete;
            job.downloaded_shards += 1;
        }
        assert!(
            job.a_part_in_flight(),
            "part 10 still moves, so the job is not done"
        );
        job.shard_progress.get_mut(&9).unwrap().state = ShardState::Failed;
        assert!(!job.a_part_in_flight());
        job.take_on_part(9, 300);
        assert!(job.a_part_in_flight(), "a failed part tried again moves");
        assert_eq!(job.total_shards, 3);
    }

    /// A job sized from the manifest keeps its totals when a peer's part joins it.
    #[test]
    fn a_job_sized_from_the_manifest_keeps_its_totals() {
        let mut job = AcquisitionStatus::new_downloading(
            ModelId("m".into()),
            10,
            7_000,
            "huggingface",
            "auto_manage",
            "",
        );
        job.take_on_part(4, 700);
        assert_eq!((job.total_shards, job.total_bytes), (10, 7_000));
    }

    #[test]
    fn a_percentage_never_reads_past_100() {
        assert_eq!(shard_pct(782_023_392, 714_523_392), 100);
        assert_eq!(shard_pct(357, 714), 50);
        assert_eq!(shard_pct(1, 0), 0);
    }

    /// #420: a part another download writes sends the job no chunks (#418
    /// refuses the job's peer start while it has another writer), and the job
    /// showed it downloading for good while that download landed it. The job
    /// reads what is on disk on its tick; a late chunk for a settled part is
    /// not counted again.
    #[tokio::test]
    async fn a_part_another_download_landed_completes_the_job() {
        let dir = tempfile::tempdir().unwrap().keep();
        let mut config = crate::config::Config::default();
        config.node.data_dir = dir.clone();
        let db = crate::storage::db::Database::open(&dir).unwrap();
        let executor = Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = SharedState::new(
            config,
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        let (net_tx, _net_rx) = mpsc::channel(4);
        let (_cmd_tx, cmd_rx) = mpsc::channel(4);
        let (_shutdown_tx, shutdown_rx) = watch::channel(false);
        let mut manager = AcquisitionManager::new(state.clone(), net_tx, cmd_rx, shutdown_rx);

        const PART: u64 = 4096;
        let id = ModelId("landed-elsewhere".into());
        let shards: Vec<crate::types::ShardInfo> = (0..2u32)
            .map(|index| crate::types::ShardInfo {
                index,
                layer_range: (index * 2, index * 2 + 2),
                size_bytes: PART,
                hash: [0u8; 32],
                tensors: vec![],
            })
            .collect();
        let manifest = ModelManifest {
            id: id.clone(),
            name: "Landed elsewhere".into(),
            architecture: crate::types::ModelArchitecture::Llama,
            num_layers: 4,
            num_params_billions: 0.001,
            quantization: crate::types::Quantization::Q4KM,
            total_size_bytes: 2 * PART,
            shard_count: 2,
            shards,
            tokenizer_hash: [0u8; 32],
            manifest_hash: [0u8; 32],
            publisher: NodeId([0u8; 32]),
            publish_date: chrono::Utc::now(),
            license: "MIT".into(),
            mmproj: None,
            context_length: None,
            header: None,
        };
        state.model_registry.register_manifest(manifest.clone());
        let mut status =
            AcquisitionStatus::new_downloading(id.clone(), 2, 2 * PART, "peers", "user", "start");
        for index in 0..2u32 {
            status.shard_progress.insert(
                index,
                ShardProgress {
                    index,
                    total_bytes: PART,
                    downloaded_bytes: 0,
                    state: ShardState::Downloading,
                },
            );
        }
        manager.jobs.insert(
            id.clone(),
            AcquisitionJob {
                manifest,
                status,
                shard_bytes: HashMap::new(),
                speed_samples: vec![],
            },
        );
        // Another download lands a part: its file whole, this node credited.
        let land = |index: u32| {
            let path = state.shard_store().shard_path(&id, index);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::File::create(&path).unwrap().set_len(PART).unwrap();
            state.model_registry.record_shard_holder(
                ShardId {
                    model_id: id.clone(),
                    index,
                },
                state.identity.node_id().clone(),
            );
        };
        let job_state = |m: &AcquisitionManager| m.jobs[&id].status.clone();

        manager.reconcile_parts_on_disk();
        assert_eq!(
            job_state(&manager).verified_shards,
            0,
            "control: nothing landed yet"
        );

        land(0);
        manager.reconcile_parts_on_disk();
        let s = job_state(&manager);
        assert_eq!(s.shard_progress[&0].state, ShardState::Complete);
        assert_eq!(s.verified_shards, 1);
        assert_eq!(
            s.state,
            AcquisitionState::Downloading,
            "one part still to come"
        );

        // A chunk of part 0 still queued from its transfer is not counted again.
        manager
            .handle_shard_data(
                ShardId {
                    model_id: id.clone(),
                    index: 0,
                },
                0,
                PART,
                PART,
            )
            .await;
        let s = job_state(&manager);
        assert_eq!(s.shard_progress[&0].state, ShardState::Complete);
        assert_eq!((s.verified_shards, s.failed_shards), (1, 0));

        land(1);
        manager.reconcile_parts_on_disk();
        let s = job_state(&manager);
        assert_eq!(s.verified_shards, 2);
        assert_eq!(
            s.state,
            AcquisitionState::Complete,
            "every part is here: the job is done"
        );
    }

    #[test]
    fn acquisition_state_serializes() {
        let state = AcquisitionState::Downloading;
        let json = serde_json::to_string(&state).unwrap();
        assert_eq!(json, "\"downloading\"");

        let failed = AcquisitionState::Failed {
            reason: "bad hash".into(),
        };
        let json = serde_json::to_string(&failed).unwrap();
        assert!(json.contains("bad hash"));
    }

    fn broadcast_pct_for(pct: u32) -> u32 {
        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        let shard_id = ShardId {
            model_id: crate::types::ModelId("tinyllama-1.1b-chat-v1.0.q4-k-m".to_string()),
            index: 1,
        };
        // The first figure is always told, so the cap is what is measured.
        let mut told = ProgressTold::default();
        tell_progress_if_due(&tx, &NodeId([3u8; 32]), &shard_id, pct, &mut told);
        match rx.try_recv().expect("a broadcast should have been sent") {
            crate::types::NetworkCommand::Broadcast(
                crate::types::SwarmMessage::ShardDownloadProgress(p),
            ) => {
                assert_eq!(
                    p.state,
                    crate::types::DownloadState::Downloading,
                    "an in-flight broadcast never asserts completion"
                );
                p.progress_pct
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    /// A part fetched from its origin at the pace of a good line: its figure moves
    /// 1 % at a time, and the swarm hears every 5 % of it.
    #[test]
    fn a_part_on_its_way_is_told_every_five_percent() {
        let (tx, mut rx) = tokio::sync::mpsc::channel(200);
        let part = ShardId {
            model_id: crate::types::ModelId("on-its-way".into()),
            index: 1,
        };
        let mut told = ProgressTold::default();
        for pct in 0..=100 {
            tell_progress_if_due(&tx, &NodeId([3u8; 32]), &part, pct, &mut told);
        }
        assert_eq!(rx.len(), 21, "0, 5, 10 … 100");
        assert!(rx.try_recv().is_ok());
    }

    /// **An in-flight download must never put 100 on the wire.** Every node up
    /// to v0.3.184 reads `progress_pct >= 100` as "this peer holds the shard",
    /// so a literal 100 sent before the BLAKE3 check registers a holder for a
    /// shard that may fail verification seconds later. Capping at 99 fixes
    /// those already-deployed nodes too, which is the only reason the cap is on
    /// the sending side at all.
    #[test]
    fn an_unverified_download_never_advertises_one_hundred() {
        assert_eq!(broadcast_pct_for(100), 99);
        assert_eq!(broadcast_pct_for(250), 99, "a bogus figure is capped too");
    }

    /// The cap must not distort ordinary progress, which the peer-download
    /// display reads straight off these messages.
    #[test]
    fn progress_below_the_cap_is_reported_verbatim() {
        for pct in [0, 1, 37, 99] {
            assert_eq!(broadcast_pct_for(pct), pct);
        }
    }
}
