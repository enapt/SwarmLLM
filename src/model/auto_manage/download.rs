use crate::types::{ModelId, NetworkCommand, ShardId};

use super::manager::{AutoShardManager, RoomFor, ShardCandidate};
use super::scan::check_and_load_model;
use super::vram::compute_vram_budget;

/// Say, once per decision, that a model was not acquired because this build
/// will not run it. Both acquisition branches end here, so the refusal reads
/// the same whichever source the shard would have come from.
///
/// An embedding model is passed over quietly: nobody asked for it, and the
/// owner is not helped by hearing that a model they never chose was skipped.
fn report_refused_model(
    shared: &crate::daemon::state::SharedState,
    model_id: &ModelId,
    refusal: &crate::inference::split::ModelRefusal,
) {
    let arch = match refusal {
        crate::inference::split::ModelRefusal::Architecture(arch) => arch,
        crate::inference::split::ModelRefusal::EmbeddingModel => {
            tracing::info!(
                model = %model_id,
                "AutoShardManager: skipping an embedding model — it cannot write replies"
            );
            return;
        }
        crate::inference::split::ModelRefusal::UnreadableWeights(code) => {
            tracing::info!(
                model = %model_id,
                ggml_type = code,
                "AutoShardManager: skipping a model whose weights this build cannot read"
            );
            return;
        }
    };
    tracing::warn!(
        model = %model_id,
        arch = %arch,
        "AutoShardManager: skipping unsupported architecture"
    );
    shared.emit_activity(
        crate::daemon::state::ActivityEvent::new(
            "auto_manage",
            "unsupported_architecture",
            format!("Skipped {} — unsupported architecture: {}", model_id, arch),
        )
        .with_model(&model_id.0)
        .with_detail_str(arch)
        .with_toast("warning", 5000),
    );
}

/// Below this much upload to spare for a part, a holder is slower than
/// HuggingFace usually is (a 512 MB part in about a minute, measured 11-28 and
/// 11-29 on this project's node): what a Moderate holder gives a part on its
/// own. A holder at the default Minimal limit (10 Mbit/s, ~7 minutes a part)
/// is under it; one with no limit is over it. Also the line below which a
/// part mid-transfer may try a holder not yet measured
/// (`SharedState::faster_part_source`, #517 C).
pub(crate) const ORIGIN_FIRST_BELOW_MBPS: u64 = 50;

/// Whether a part comes from the origin although peers hold it: only while
/// somebody is `waiting` for it — this computer is still one held part fewer
/// than `PARTS_TO_USE_THE_SWARM` from using the swarm (#517), or
/// [`a_reply_waits_for`] it (#670) —, the origin may serve it
/// (`can_fetch_shard_from_origin`: online, and the swarm's own upload), the
/// part has not `failed_recently` (a failed origin must not be asked again
/// first — peers are), and no permitted holder was MEASURED with
/// `ORIGIN_FIRST_BELOW_MBPS` of upload to spare for it
/// (`SharedState::most_upload_to_spare_kbps`: a newcomer has measured nobody,
/// so its first parts come from the origin). Every other part goes to peers
/// first, as the swarm is meant to seed itself.
///
/// Prior art: Windows Delivery Optimization downloads from the HTTP source
/// beside peers and trims HTTP only once peers reach a target speed; BitTorrent
/// web seeds (BEP 19) are an HTTP source asked beside slow peers. Here the
/// choice is made up front from the holders' advertised limits
/// (`NodeCapability::part_upload_mbps`), so no part is fetched twice.
fn origin_before_peers(
    waiting: bool,
    origin_usable: bool,
    failed_recently: bool,
    most_upload_kbps: Option<u64>,
) -> bool {
    waiting
        && origin_usable
        && !failed_recently
        && most_upload_kbps.is_none_or(|kbps| kbps < ORIGIN_FIRST_BELOW_MBPS * 1000)
}

/// `SWARMLLM_NEWCOMER_ORIGIN_FIRST=0` takes a newcomer's parts from peers
/// whenever any holds them, as before #517 — the control arm of its A/B.
fn newcomer_origin_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SWARMLLM_NEWCOMER_ORIGIN_FIRST").map_or(true, |v| v.trim() != "0")
    })
}

/// Does a reply wait for this part (#670)? A model somebody `asked_for` that
/// no chain of its holders can run ([`RoomFor::Carried`], [`RoomFor::Hole`]),
/// or that runs slowly until this computer holds its planned part
/// ([`RoomFor::Placed`]): the part repairs what a person is looking at. A
/// further copy ([`RoomFor::Scarce`], none) and a model nobody asked for stay
/// with the peers, whose speed is measured by exactly those fetches.
///
/// Measured (2026-12-22): Gemma 4 26B-A4B, refused three times, was repaired
/// by parts of 508 MB that took 13 to 17 minutes each from holders
/// advertising no limit, whose uploads step aside for the replies crossing
/// them (#642); the one part the origin sent took 7 s.
///
/// Prior art: Windows Delivery Optimization sets the wait before it goes to
/// the HTTP source apart for a FOREGROUND download, one somebody looks at,
/// and a background one (`DODelayForegroundDownloadFromHttp`,
/// `DODelayBackgroundDownloadFromHttp`). A/B `SWARMLLM_REPAIR_ORIGIN_FIRST=0`.
fn a_reply_waits_for(asks_room: Option<RoomFor>, asked_for: bool) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    asked_for
        && matches!(
            asks_room,
            Some(RoomFor::Hole | RoomFor::Carried | RoomFor::Placed)
        )
        && *ON.get_or_init(|| {
            std::env::var("SWARMLLM_REPAIR_ORIGIN_FIRST").map_or(true, |v| v.trim() != "0")
        })
}

/// Is a peer's copy of `sid` worth fetching? Only when it can be checked: with
/// no hash for the part, the accept path discards it and fetches from the
/// origin anyway (`classify_p2p_shard_acceptance`) — the same rule, asked
/// first, so the transfer is not made to be thrown away. A part pruned for not
/// being the canonical upload's has no hash until a holder's gossip supplies
/// one. With no origin the accept path keeps an unchecked copy.
pub(super) fn a_peers_copy_can_be_checked(
    state: &crate::daemon::state::SharedState,
    sid: &ShardId,
) -> bool {
    state
        .model_registry
        .get_manifest(&sid.model_id)
        .and_then(|m| {
            m.shards
                .iter()
                .find(|s| s.index == sid.index)
                .map(|s| s.hash != [0u8; 32])
        })
        .unwrap_or(false)
        || !state.can_fetch_shard_from_origin(&sid.model_id)
}

impl AutoShardManager {
    /// Whether a part somebody waits for comes from the origin now
    /// ([`origin_before_peers`] on its holders as measured), with the best
    /// measured holder's share for the line that says so. The one answer for
    /// `trigger_download`, which fetches it so, and for the selection, which
    /// takes such parts first while this computer is short of the swarm
    /// (`select_within_budget`).
    pub(super) fn awaited_part_from_the_origin(&self, part: &ShardId) -> (bool, Option<u64>) {
        let offline = self
            .shared_state
            .credits
            .offline_mode
            .load(std::sync::atomic::Ordering::Relaxed);
        if offline || !newcomer_origin_first() {
            return (false, None);
        }
        let most_upload_kbps = self
            .shared_state
            .most_upload_to_spare_kbps(&self.shared_state.model_registry.places_to_ask(part), part);
        let first = origin_before_peers(
            true,
            self.shared_state
                .can_fetch_shard_from_origin(&part.model_id),
            self.shared_state
                .models
                .shard_download_backoff
                .contains_key(part),
            most_upload_kbps,
        );
        (first, most_upload_kbps)
    }

    /// Trigger download of a single shard.
    ///
    /// Strategy: try peers first if any hold the shard, fall back to HuggingFace.
    /// After download, register the shard and check if the model is now complete.
    /// Acquires a semaphore permit to limit concurrent downloads.
    pub(super) async fn trigger_download(&self, candidate: &ShardCandidate) {
        // Every path into a download passes here — the scorer, the repair
        // queue, the origin fallback — so this is where a part of an upload
        // the swarm does not use is refused, whoever asked for it.
        if !self
            .shared_state
            .canonical_allows_acquisition(&candidate.model_id)
        {
            tracing::debug!(
                model = %candidate.model_id,
                shard = candidate.shard_index,
                "Not fetching — this model's canonical upload is not settled here yet"
            );
            return;
        }
        // Try to acquire a semaphore permit non-blocking. If all download slots
        // are occupied, defer to next evaluation cycle instead of blocking the loop.
        // Wrapped in an Option so both the HF branch (moves permit into a
        // spawned task) and the P2P branch (parks permit in p2p_download_permits
        // until the network event loop releases it) can `.take()` without the
        // compiler seeing a use-after-move across mutually-exclusive paths.
        let mut permit = Some(match self.download_semaphore.clone().try_acquire_owned() {
            Ok(p) => p,
            Err(_) => {
                tracing::debug!(
                    model = %candidate.model_id,
                    shard = candidate.shard_index,
                    "Download semaphore full, deferring to next cycle"
                );
                return;
            }
        });

        // Reject duplicate downloads early. Without this, a re-trigger that
        // arrives while a download is mid-flight (and the .bin doesn't exist
        // yet) starts a SECOND parallel task that appends concurrently to the
        // same .tmp file — producing the right size but corrupted bytes.
        // The .bin-exists path below has its own in-progress check; this one
        // covers the more common partial-.tmp case.
        //
        // Asking and claiming are ONE step. Asking `is_shard_in_progress` and
        // then spawning leaves a window in between, and what the question reads
        // is a map another task may clear inside it. The claim is held for the
        // whole download — moved into the spawned task on the HuggingFace path,
        // parked beside the semaphore permit on the P2P one — and released only
        // by being dropped.
        let shard_id_for_claim = ShardId {
            model_id: candidate.model_id.clone(),
            index: candidate.shard_index,
        };
        let mut claim = match self
            .shared_state
            .models
            .claim_shard_download(&shard_id_for_claim)
        {
            Some(c) => Some(c),
            None => {
                tracing::debug!(
                    model = %candidate.model_id,
                    shard = candidate.shard_index,
                    "Shard download already in progress, deferring"
                );
                return;
            }
        };
        // Queued-but-not-yet-writing work (a P2P request sitting in the
        // acquisition manager, a verify) has no claim, so the progress map is
        // still worth asking once we hold ours.
        if self
            .shared_state
            .models
            .shard_marked_in_progress(&candidate.model_id, candidate.shard_index)
        {
            tracing::debug!(
                model = %candidate.model_id,
                shard = candidate.shard_index,
                "Shard already marked in progress, deferring"
            );
            return;
        }

        tracing::info!(
            model = %candidate.model_id,
            shard = candidate.shard_index,
            holders = candidate.holder_count,
            score = candidate.score,
            asks_room = ?candidate.asks_room,
            "AutoShardManager: requesting shard download"
        );
        self.note_part_move(
            &shard_id_for_claim,
            super::part_moves::why_taken(
                candidate,
                self.shared_state.parts_short_of_using_the_swarm(),
            ),
        );

        // Activity events are emitted at the point of download:
        // - HF downloads: shard_download_started (below in HF path)
        // - P2P downloads: shard_download_p2p (below in P2P path)
        // This avoids double-logging when a generic start + specific start both fire.

        let model_dir = crate::model::shard::model_dir(
            &self.shared_state.config.node.data_dir,
            &candidate.model_id.0,
        );

        // Check if we already have the shard file locally.
        // Guard: only treat it as complete if there is NO active download for this
        // shard AND the file size matches expected.  A partially-downloaded file
        // will exist on disk but be smaller than `shard_size_bytes`.
        let shard_path = model_dir.join(format!("shard_{:03}.bin", candidate.shard_index));
        if shard_path.exists() {
            // Check if this shard is currently being downloaded (by API handler
            // or another cycle). The map, not `is_shard_in_progress` — we hold
            // this shard's writer claim ourselves from here on, so asking the
            // full predicate would only find us.
            let is_downloading = self
                .shared_state
                .models
                .shard_marked_in_progress(&candidate.model_id, candidate.shard_index);

            if is_downloading {
                tracing::debug!(
                    model = %candidate.model_id,
                    shard = candidate.shard_index,
                    "Shard file exists but download is in progress, skipping"
                );
                return;
            }

            // Verify shard integrity: the BLAKE3 hash where there is one,
            // else the exact size (`shard_file_is_whole`, #334 (1): with no
            // manifest this took a file within 10% and registered it unchecked).
            let shard_store = self.shared_state.shard_store();
            let size_ok = || {
                crate::model::shard::shard_file_is_whole(&shard_path, candidate.shard_size_bytes)
            };
            let file_ok = if let Some(manifest) = self
                .shared_state
                .model_registry
                .get_manifest(&candidate.model_id)
            {
                if let Some(shard_info) = manifest
                    .shards
                    .iter()
                    .find(|s| s.index == candidate.shard_index)
                {
                    if shard_info.hash != [0u8; 32] {
                        // Hash available -- verify properly.
                        //
                        // KeepBytes: this asks whether the file already on disk
                        // is good enough to SKIP a download, and a "no" is
                        // answered by downloading over it. Quarantining here
                        // deleted the file as a side effect of the question,
                        // which turns a skipped download into a mandatory one
                        // and loses the bytes in between.
                        shard_store
                            .verify_shard(
                                &candidate.model_id,
                                shard_info,
                                crate::model::shard::OnMismatch::KeepBytes,
                                &self.shared_state.parts_checked(),
                                crate::model::shard::Reread::IfChanged,
                            )
                            .is_ok()
                    } else {
                        size_ok()
                    }
                } else {
                    size_ok()
                }
            } else {
                size_ok()
            };

            if file_ok {
                tracing::debug!(
                    model = %candidate.model_id,
                    shard = candidate.shard_index,
                    "Shard file already exists on disk, registering"
                );
                self.register_local_shard(candidate);
                self.check_model_complete(&candidate.model_id).await;
                return;
            } else {
                tracing::debug!(
                    model = %candidate.model_id,
                    shard = candidate.shard_index,
                    "Shard file exists but is too small (partial download?), re-downloading"
                );
                // Fall through to download
            }
        }

        let mid = candidate.model_id.clone();

        // NOTE: We do NOT send a ShardAnnounce before the download starts.
        // Premature announces cause peers to register us as a holder before
        // the shard is actually on disk, making the UI show "peer-held" instead
        // of "peer-downloading".  The ShardDownloadProgress gossip broadcasts
        // our progress, and the completion message triggers holder registration
        // on remote nodes.

        // Prefer P2P over HuggingFace when peers hold the shard — P2P is faster
        // for LAN peers and doesn't depend on external CDN availability.
        // Exception: if P2P has already exhausted all peer attempts for this shard
        // in this session, skip P2P and go straight to HF fallback.
        let sid_for_failed_check = ShardId {
            model_id: candidate.model_id.clone(),
            index: candidate.shard_index,
        };
        let p2p_exhausted = self
            .shared_state
            .models
            .shard_p2p_failed
            .contains(&sid_for_failed_check);
        let peer_copy_checkable =
            a_peers_copy_can_be_checked(&self.shared_state, &sid_for_failed_check);

        // Download from HuggingFace when no peer holds the shard — or, for a
        // part somebody waits for (a computer short of the parts it needs to
        // use the swarm, #517; a model asked for that this part repairs,
        // #670), when no holder can send it faster (`origin_before_peers`).
        // In offline mode, skip automatic HF downloads (user must trigger manually)
        let offline_mode = self
            .shared_state
            .credits
            .offline_mode
            .load(std::sync::atomic::Ordering::Relaxed);
        // Held only by computers this one may not ask (private mode), it is the
        // origin's — which offline mode leaves alone, saying so below.
        let has_peer_holders = candidate.holder_count > 0
            && !p2p_exhausted
            && peer_copy_checkable
            && (offline_mode
                || self
                    .shared_state
                    .a_holder_may_be_asked_for(&sid_for_failed_check));
        let waiting_on_parts = self.shared_state.parts_toward_using_the_swarm()
            < crate::daemon::state::swarm_use::PARTS_TO_USE_THE_SWARM;
        // The holders are weighed only for a part somebody waits for.
        let origin_first = has_peer_holders
            && !offline_mode
            && (waiting_on_parts
                || a_reply_waits_for(candidate.asks_room, self.asked_for(&candidate.model_id)))
            && {
                let (first, most_upload_kbps) =
                    self.awaited_part_from_the_origin(&sid_for_failed_check);
                if first && !waiting_on_parts {
                    tracing::info!(
                        model = %candidate.model_id,
                        shard = candidate.shard_index,
                        most_upload_kbps = ?most_upload_kbps,
                        "DIAG: a part of a model somebody asked for comes from HuggingFace — no holder was measured sending faster (#670)"
                    );
                } else if first {
                    tracing::info!(
                        model = %candidate.model_id,
                        shard = candidate.shard_index,
                        most_upload_kbps = ?most_upload_kbps,
                        "DIAG: a part this computer needs to use the swarm comes from HuggingFace — no holder was measured sending faster"
                    );
                }
                first
            };
        if (!has_peer_holders || origin_first) && !offline_mode {
            if let Some(hf_source) = self.shared_state.models.hf_sources.get(&candidate.model_id) {
                // Create progress entry with per-shard tracking for the specific shard
                let mut shard_progress = std::collections::HashMap::new();
                shard_progress.insert(
                    candidate.shard_index,
                    crate::model::acquisition::ShardProgress::new_downloading(
                        candidate.shard_index,
                        candidate.shard_size_bytes,
                    ),
                );
                // Merge with existing progress entry rather than overwriting.
                // Multiple shards of the same model may be downloading concurrently
                // and each needs its own shard_progress entry tracked.
                if let Some(mut entry) = self.shared_state.models.acquisition_progress.get_mut(&mid)
                {
                    revive_as_auto_manage(&mut entry);
                    // Set total_shards from the manifest, not by incrementing
                    // (incrementing causes inflated counts when merging progress entries)
                    if let Some(manifest) = self.shared_state.model_registry.get_manifest(&mid) {
                        entry.total_shards = manifest.shard_count;
                        entry.total_bytes = manifest.total_size_bytes;
                    }
                    // Only add this shard's progress if not already tracked
                    entry
                        .shard_progress
                        .entry(candidate.shard_index)
                        .or_insert_with(|| {
                            crate::model::acquisition::ShardProgress::new_downloading(
                                candidate.shard_index,
                                candidate.shard_size_bytes,
                            )
                        });
                    entry.log_push(format!(
                        "Auto-manage: downloading shard {} (score: {:.1})",
                        candidate.shard_index, candidate.score
                    ));
                } else {
                    let (total_shards, total_bytes) = self
                        .shared_state
                        .model_registry
                        .get_manifest(&mid)
                        .map(|m| (m.shard_count, m.total_size_bytes))
                        .unwrap_or((1, candidate.shard_size_bytes));
                    let mut status = crate::model::acquisition::AcquisitionStatus::new_downloading(
                        mid.clone(),
                        total_shards,
                        total_bytes,
                        "peers",
                        "auto_manage",
                        format!(
                            "Auto-manage: downloading shard {} of {} (score: {:.1})",
                            candidate.shard_index, candidate.model_name, candidate.score
                        ),
                    );
                    status.shard_progress = shard_progress;
                    self.shared_state
                        .models
                        .acquisition_progress
                        .insert(mid.clone(), status);
                }
                let repo_id = hf_source.repo_id.clone();
                let filename = hf_source.filename.clone();
                drop(hf_source); // release DashMap ref

                let shared = self.shared_state.clone();
                let model_id = candidate.model_id.clone();
                let shard_idx = candidate.shard_index;
                let dest = model_dir.clone();

                tracing::info!(
                    model = %model_id,
                    shard = shard_idx,
                    repo = %repo_id,
                    "AutoShardManager: downloading shard from HuggingFace"
                );

                // Emit HF-specific download start event
                {
                    let display = shared.model_registry.display_name(&model_id);
                    shared.emit_activity(
                        crate::daemon::state::ActivityEvent::new(
                            "download",
                            "shard_download_started",
                            format!(
                                "Downloading part {} of {} from HuggingFace",
                                shard_idx + 1,
                                display
                            ),
                        )
                        .with_model(model_id.0.clone())
                        .with_detail_num(shard_idx as i64)
                        .with_detail_str("huggingface".to_string()),
                    );
                }

                let net_tx = self.network_tx.clone();

                // Spawn the download so we don't block the evaluation loop.
                // The semaphore permit is moved into the task and dropped on completion,
                // releasing the slot for the next download.
                let hf_permit = permit.take().expect("permit present on entry");
                let hf_claim = claim.take().expect("claim present on entry");
                // Watch the model's cancel flag. Auto-manage used to pass
                // `None` and never register one, so `cancel_download` found
                // nothing in the map, set nothing, and reported success while
                // the download carried on — on the connection the user was
                // trying to free up.
                let hf_cancel = shared.models.live_cancel_flag(&model_id);
                tokio::spawn(async move {
                    let _permit = hf_permit; // Hold permit for duration of download
                                             // Held for the duration too: releasing it is what lets the
                                             // next cycle fetch this shard, and it must not happen while
                                             // we are still writing the .tmp.
                    let _claim = hf_claim;
                    let (ptx, mut prx) = tokio::sync::mpsc::channel::<
                        crate::model::huggingface::DownloadProgress,
                    >(32);

                    // Progress updater -- updates per-shard progress + broadcasts to network
                    let prog_mid = model_id.clone();
                    let prog_shared = shared.clone();
                    let prog_net_tx = net_tx.clone();
                    tokio::spawn(async move {
                        let mut told = crate::model::acquisition::ProgressTold::default();
                        while let Some(prog) = prx.recv().await {
                            let pct = crate::model::acquisition::shard_pct(
                                prog.downloaded_bytes,
                                prog.total_bytes,
                            );

                            if let Some(mut entry) =
                                prog_shared.models.acquisition_progress.get_mut(&prog_mid)
                            {
                                entry.downloaded_bytes = prog.downloaded_bytes;
                                entry.total_bytes = prog.total_bytes;
                                // Update per-shard progress
                                if let Some(sp) = entry.shard_progress.get_mut(&shard_idx) {
                                    sp.downloaded_bytes = prog.downloaded_bytes;
                                    sp.total_bytes = prog.total_bytes;
                                }
                            }

                            let sid = crate::types::ShardId {
                                model_id: prog_mid.clone(),
                                index: shard_idx,
                            };
                            crate::model::acquisition::tell_progress_if_due(
                                &prog_net_tx,
                                prog_shared.identity.node_id(),
                                &sid,
                                pct,
                                &mut told,
                            );
                        }
                    });

                    // Probe to get shard layouts, then download the specific shard.
                    // Cut at the canonical size, as every manifest of this upload
                    // is — any other size would cut other parts.
                    // Kept per upload while its HEAD names the same bytes, so a
                    // model's later parts skip the 16 MB re-read (`probe_for_parts`).
                    let probe_result = crate::model::huggingface::probe_for_parts(
                        &repo_id,
                        &filename,
                        crate::model::canonical::canonical_shard_size_bytes(),
                    )
                    .await;
                    let probe = match probe_result {
                        Ok(probe) => probe,
                        Err(e) => {
                            // Transient (network / rate-limit) — back off so we
                            // don't re-probe the same shard every eval cycle.
                            let sid = crate::types::ShardId {
                                model_id: model_id.clone(),
                                index: shard_idx,
                            };
                            let (fails, delay) = shared.models.record_shard_download_failure(&sid);
                            tracing::warn!(
                                model = %model_id,
                                shard = shard_idx,
                                error = %e,
                                fails,
                                backoff_secs = delay,
                                "AutoShardManager: GGUF probe failed — backing off"
                            );
                            if let Some(mut entry) =
                                shared.models.acquisition_progress.get_mut(&model_id)
                            {
                                entry.state = crate::model::acquisition::AcquisitionState::Failed {
                                    reason: format!("GGUF probe failed: {}", e),
                                };
                                // SEC: clear the per-shard progress entry so
                                // is_shard_in_progress() doesn't keep returning
                                // true forever — without this, the failed shard
                                // is locked out of every subsequent eval cycle
                                // and the dashboard shows a permanent
                                // "downloading" spinner.
                                entry.shard_progress.remove(&shard_idx);
                            }
                            shared.schedule_acquisition_cleanup(model_id.clone());
                            return;
                        }
                    };
                    let info = &probe.info;
                    // Check this build would run it before downloading.
                    if let Some(refusal) = info.tensor_meta.refusal() {
                        report_refused_model(&shared, &model_id, &refusal);
                        // SEC: same cleanup as GGUF probe failure — without it
                        // the shard's progress entry sits in `Downloading`
                        // forever, locking it out of future eval cycles.
                        if let Some(mut entry) =
                            shared.models.acquisition_progress.get_mut(&model_id)
                        {
                            entry.state = crate::model::acquisition::AcquisitionState::Failed {
                                reason: refusal.into_error().to_string(),
                            };
                            entry.shard_progress.remove(&shard_idx);
                        }
                        shared.schedule_acquisition_cleanup(model_id.clone());
                        return;
                    }

                    // The part must be cut from the very file the manifest
                    // describes. Fetching from a source of another upload and
                    // writing its hash into this manifest made a manifest of
                    // two files at once — parts that can never be split
                    // together with anyone's (#151).
                    let expected_part = shared.model_registry.get_manifest(&model_id).map(|m| {
                        (
                            m.total_size_bytes,
                            m.shards
                                .iter()
                                .find(|s| s.index == shard_idx)
                                .map(|s| s.size_bytes),
                        )
                    });
                    let cut_from_this_upload = expected_part.is_some_and(|(total, part)| {
                        total == info.total_size
                            && part.is_some_and(|size| {
                                info.layouts
                                    .get(shard_idx as usize)
                                    .is_some_and(|l| l.size_bytes == size)
                            })
                    });
                    if !cut_from_this_upload {
                        // A failed ask of the origin like any other, so the
                        // next pass goes to the computers holding the part
                        // (`origin_before_peers`). Unrecorded, a part repaired
                        // from the origin first (#670) was asked of this same
                        // file on every pass, and never of them (pre-release
                        // review, 2026-12-22).
                        let (fails, delay) =
                            shared
                                .models
                                .record_shard_download_failure(&crate::types::ShardId {
                                    model_id: model_id.clone(),
                                    index: shard_idx,
                                });
                        tracing::warn!(
                            model = %model_id,
                            shard = shard_idx,
                            repo = %repo_id,
                            source_bytes = info.total_size,
                            manifest = ?expected_part,
                            fails,
                            backoff_secs = delay,
                            "Not fetching — this source is another upload than the manifest describes"
                        );
                        if let Some(mut entry) =
                            shared.models.acquisition_progress.get_mut(&model_id)
                        {
                            entry.shard_progress.remove(&shard_idx);
                        }
                        shared.schedule_acquisition_cleanup(model_id.clone());
                        return;
                    }
                    let layout = match info.layouts.get(shard_idx as usize) {
                        Some(l) => l,
                        None => {
                            tracing::warn!(
                                model = %model_id,
                                shard = shard_idx,
                                total_shards = info.shard_count(),
                                "AutoShardManager: shard index out of range"
                            );
                            // SEC: same cleanup pattern — see above.
                            if let Some(mut entry) =
                                shared.models.acquisition_progress.get_mut(&model_id)
                            {
                                entry.state = crate::model::acquisition::AcquisitionState::Failed {
                                    reason: format!(
                                        "Shard index {shard_idx} out of range (have {})",
                                        info.shard_count()
                                    ),
                                };
                                entry.shard_progress.remove(&shard_idx);
                            }
                            shared.schedule_acquisition_cleanup(model_id.clone());
                            return;
                        }
                    };

                    // Header (once per model: skipped when the one here is this
                    // upload's) + tied output weight (if weight-tied) + shard
                    if let Err(e) = crate::model::huggingface::ensure_gguf_header(
                        &repo_id,
                        &filename,
                        &dest,
                        info.header_size,
                        probe.header_digest,
                    )
                    .await
                    {
                        tracing::warn!(
                            model = %model_id,
                            shard = shard_idx,
                            error = %e,
                            "AutoShardManager: gguf_header.bin download failed — shard registered but first-segment local inference will be unavailable until header is re-downloaded"
                        );
                        shared.emit_activity(
                            crate::daemon::state::ActivityEvent::new(
                                "auto_manage",
                                "header_download_failed",
                                format!(
                                    "GGUF header download failed for {} (first-segment inference unavailable)",
                                    model_id
                                ),
                            )
                            .with_model(&model_id.0)
                            .with_detail_str(e.to_string())
                            .with_toast("warning", 5000),
                        );
                    }

                    // What this part is read with and part 0 carries (#673)
                    let source = crate::daemon::HfSource {
                        repo_id: repo_id.clone(),
                        filename: filename.clone(),
                    };
                    if let Err(e) = shared
                        .side_files_before_a_download(&model_id, &source, info, &[shard_idx])
                        .await
                    {
                        tracing::warn!(error = %e, "Sidecar tensor download failed (non-fatal)");
                        shared.emit_activity(
                            crate::daemon::state::ActivityEvent::new(
                                "auto_manage",
                                "tied_output_failed",
                                format!(
                                    "Tied output weight download failed for {} (non-fatal)",
                                    model_id
                                ),
                            )
                            .with_model(&model_id.0)
                            .with_detail_str(e.to_string()),
                        );
                    }

                    let origin_sid = crate::types::ShardId {
                        model_id: model_id.clone(),
                        index: shard_idx,
                    };
                    // Kept only if something corroborates the bytes; a part
                    // that is not kept fails like any other download.
                    let downloaded = crate::model::huggingface::download_shard(
                        &repo_id,
                        &filename,
                        &dest,
                        layout,
                        Some(ptx),
                        Some(hf_cancel.as_ref()),
                    )
                    .await
                    .and_then(|part| {
                        if shared.accept_origin_part(&origin_sid, part) {
                            Ok(())
                        } else {
                            Err("it arrived as other bytes than the computers that checked \
                                 their copies hold — fetching it again"
                                .to_string())
                        }
                    });
                    match downloaded {
                        Ok(()) => {
                            tracing::info!(
                                model = %model_id,
                                shard = shard_idx,
                                "AutoShardManager: shard downloaded from HF"
                            );
                            // Emit per-shard completion activity
                            {
                                let display = shared.model_registry.display_name(&model_id);
                                shared.emit_activity(
                                    crate::daemon::state::ActivityEvent::new(
                                        "download",
                                        "shard_download_complete",
                                        format!(
                                            "Downloaded part {} of {} from HuggingFace — verifying",
                                            shard_idx + 1,
                                            display
                                        ),
                                    )
                                    .with_model(model_id.0.clone())
                                    .with_detail_num(shard_idx as i64)
                                    .with_detail_str("huggingface".to_string()),
                                );
                            }

                            // Register + announce the shard to the network
                            let sid = crate::types::ShardId {
                                model_id: model_id.clone(),
                                index: shard_idx,
                            };
                            shared.announce_shard_acquired(&net_tx, &sid);
                            // Success clears any accumulated download backoff.
                            shared.models.clear_shard_download_backoff(&sid);

                            // A vision model's image reader, fetched by its
                            // origin (#422) beside the part — a download nobody
                            // asked for, so it waits on a metered connection.
                            {
                                let (shared, net_tx) = (shared.clone(), net_tx.clone());
                                let (model_id, repo_id, filename) =
                                    (model_id.clone(), repo_id.clone(), filename.clone());
                                tokio::spawn(async move {
                                    if shared.metered_hold().await {
                                        return;
                                    }
                                    crate::model::huggingface::vision_encoder::fetch_from_origin(
                                        &shared, &net_tx, &model_id, &repo_id, &filename,
                                    )
                                    .await;
                                });
                            }

                            // Broadcast download completion progress
                            let complete_msg = crate::types::SwarmMessage::ShardDownloadProgress(
                                crate::types::ShardDownloadProgress {
                                    node_id: shared.identity.node_id().clone(),
                                    shard_id: sid,
                                    progress_pct: 100,
                                    state: crate::types::DownloadState::Complete,
                                },
                            );
                            let _ = net_tx
                                .try_send(crate::types::NetworkCommand::Broadcast(complete_msg));

                            // Update progress
                            let model_just_completed = if let Some(mut entry) =
                                shared.models.acquisition_progress.get_mut(&model_id)
                            {
                                let was_complete = entry
                                    .shard_progress
                                    .get(&shard_idx)
                                    .map(|sp| {
                                        matches!(
                                            sp.state,
                                            crate::model::acquisition::ShardState::Complete
                                        )
                                    })
                                    .unwrap_or(false);
                                if let Some(sp) = entry.shard_progress.get_mut(&shard_idx) {
                                    sp.state = crate::model::acquisition::ShardState::Complete;
                                    sp.downloaded_bytes = sp.total_bytes;
                                }
                                if !was_complete {
                                    entry.downloaded_shards =
                                        entry.downloaded_shards.saturating_add(1);
                                    entry.verified_shards = entry.verified_shards.saturating_add(1);
                                }
                                let all_shards_done = entry.total_shards > 0
                                    && entry.verified_shards >= entry.total_shards
                                    && !entry.a_part_in_flight();
                                let was_already_complete = matches!(
                                    entry.state,
                                    crate::model::acquisition::AcquisitionState::Complete
                                );
                                if all_shards_done {
                                    entry.state =
                                        crate::model::acquisition::AcquisitionState::Complete;
                                }
                                entry.log_push("Shard downloaded and registered".into());
                                all_shards_done && !was_already_complete
                            } else {
                                false
                            };
                            // Emit shard registered activity
                            {
                                let display = shared.model_registry.display_name(&model_id);
                                shared.emit_activity(
                                    crate::daemon::state::ActivityEvent::new(
                                        "download",
                                        "shard_verified",
                                        format!(
                                            "Part {} of {} verified and registered",
                                            shard_idx + 1,
                                            display
                                        ),
                                    )
                                    .with_model(model_id.0.clone())
                                    .with_detail_num(shard_idx as i64),
                                );
                            }

                            // Load whatever shards are now available for inference
                            let vram_budget = compute_vram_budget(&shared);
                            check_and_load_model(&shared, &model_id, vram_budget).await;

                            // Emit model_download_complete only when this shard finished
                            // the model. Without the guard every single shard triggers the
                            // "model ready" toast.
                            if model_just_completed {
                                let display = shared.model_registry.display_name(&model_id);
                                shared.emit_activity(
                                    crate::daemon::state::ActivityEvent::new(
                                        "download",
                                        "model_download_complete",
                                        format!(
                                            "All parts of {} downloaded and verified — model ready",
                                            display
                                        ),
                                    )
                                    .with_model(model_id.0.clone())
                                    .with_detail_str("huggingface".to_string())
                                    .with_toast("success", 8000),
                                );
                            }

                            // Self-wake so we immediately re-evaluate and download
                            // more shards (libp2p gossipsub doesn't deliver our own
                            // broadcasts back to us, so we must notify ourselves).
                            shared.models.auto_manage_notify.notify_one();

                            // Clean up acquisition_progress after a delay so the
                            // frontend sees "complete" before we remove it.
                            shared.schedule_acquisition_cleanup(model_id.clone());
                        }
                        Err(e) => {
                            // A download the user cancelled is not a download
                            // that failed. Asked of the FLAG, not of the error
                            // text: the message is prose and gets rewritten,
                            // and reporting a cancel as a failure earns the
                            // shard a backoff and the user a red toast for
                            // doing exactly what they meant to do.
                            if hf_cancel.load(std::sync::atomic::Ordering::Acquire) {
                                tracing::info!(
                                    model = %model_id,
                                    shard = shard_idx,
                                    "AutoShardManager: shard download cancelled"
                                );
                                if let Some(mut entry) =
                                    shared.models.acquisition_progress.get_mut(&model_id)
                                {
                                    entry.shard_progress.remove(&shard_idx);
                                }
                                shared.schedule_acquisition_cleanup(model_id.clone());
                                return;
                            }
                            // Back this shard off before logging so the next
                            // eval cycle skips it and a competing candidate can
                            // take the freed download slot.
                            let sid = crate::types::ShardId {
                                model_id: model_id.clone(),
                                index: shard_idx,
                            };
                            let (fails, delay) = shared.models.record_shard_download_failure(&sid);
                            tracing::warn!(
                                model = %model_id,
                                shard = shard_idx,
                                error = %e,
                                fails,
                                backoff_secs = delay,
                                "AutoShardManager: HF shard download failed — backing off"
                            );
                            {
                                let mname = shared
                                    .model_registry
                                    .get_manifest(&model_id)
                                    .map(|m| m.name.clone());
                                shared.emit_activity(
                                    crate::daemon::state::ActivityEvent::new(
                                        "download",
                                        "shard_download_failed",
                                        format!(
                                            "Failed to download part {} of {} from HuggingFace: {}",
                                            shard_idx + 1,
                                            mname.as_deref().unwrap_or(&model_id.0),
                                            e
                                        ),
                                    )
                                    .with_model(model_id.0.clone())
                                    .with_detail_num(shard_idx as i64)
                                    .with_detail_str(e.clone())
                                    .with_toast("error", 6000),
                                );
                            }
                            if let Some(mut entry) =
                                shared.models.acquisition_progress.get_mut(&model_id)
                            {
                                entry.state = crate::model::acquisition::AcquisitionState::Failed {
                                    reason: e,
                                };
                                // Give THIS shard a terminal mark, as the
                                // probe-failure and index-out-of-range arms
                                // above already do. Without it the shard stays
                                // `Downloading` in the progress entry forever,
                                // which now means the entry is never removed
                                // (`remove_acquisition_if_idle`) and
                                // `is_shard_in_progress` keeps returning true,
                                // locking the shard out of every later cycle.
                                // It used to be masked by the cleanup removing
                                // the whole entry unconditionally — which is the
                                // behaviour that caused the duplicate downloads
                                // in the first place.
                                entry.shard_progress.remove(&shard_idx);
                                entry.log_push("HF download failed".into());
                            }
                            shared.schedule_acquisition_cleanup(model_id.clone());
                        }
                    }
                });
            } // end hf_source check
        } // end !has_peer_holders

        // `permit` is spent by whichever source takes this part: the origin
        // branch above took it when it ran, which it may now do although peers
        // hold the part (#517) — asking peers as well would fetch it twice,
        // and the second `take()` of the slot panics.
        if has_peer_holders && permit.is_some() {
            // A peer holding a shard says nothing about whether THIS build can
            // run it: a node on an older release may hold parts of a family
            // this one refuses (#116-#118). The HuggingFace branch learns the
            // architecture from its probe; this one had nothing to learn it
            // from, and moved the bytes regardless. Fetch the header first — a
            // few MB, bounded, the same fetch routing makes, and one this node
            // needs to serve the model anyway — and refuse before any shard
            // moves. With no header and no HuggingFace source there is nothing
            // to ask, and offline mode forbids asking; the loader still refuses
            // such a model at load.
            if !offline_mode {
                self.shared_state
                    .ensure_model_geometry(&candidate.model_id)
                    .await;
            }
            if let Some(refusal) = self.shared_state.refused_model(&candidate.model_id) {
                report_refused_model(&self.shared_state, &candidate.model_id, &refusal);
                return;
            }
            // P2P: download from peers who hold this shard. The request goes
            // straight to the network manager (`NetworkCommand::SendShardRequest`),
            // which writes the chunks that come back and verifies the finished
            // shard (`requests.rs::finish_p2p_shard`) — no AcquisitionManager job.
            let sid = ShardId {
                model_id: candidate.model_id.clone(),
                index: candidate.shard_index,
            };
            // Private mode and the self-exclusion both live in
            // `select_best_allowed_peer` now, so this path and the retry that
            // follows a failure cannot disagree about who is in scope.
            let holders = self.shared_state.model_registry.places_to_ask(&sid);
            let Some(target) = self.shared_state.select_best_allowed_peer(&holders, &sid) else {
                tracing::debug!(
                    model = %candidate.model_id,
                    shard = candidate.shard_index,
                    "No HF source and no peer holders — cannot download"
                );
                {
                    let mname = self
                        .shared_state
                        .model_registry
                        .get_manifest(&candidate.model_id)
                        .map(|m| m.name.clone());
                    self.shared_state.emit_activity(crate::daemon::state::ActivityEvent::new(
                        "download",
                        "shard_no_source",
                        format!("Cannot download {} of {} — no HuggingFace source and no computers hold it", crate::types::ShardId::display_index(candidate.shard_index), mname.as_deref().unwrap_or(&candidate.model_id.0)),
                    )
                    .with_model(candidate.model_id.0.clone())
                    .with_detail_num(candidate.shard_index as i64)
                    .with_toast("warning", 6000));
                }
                return;
            };
            {
                let peer_id_bytes = self
                    .shared_state
                    .peer_registry
                    .get(&target)
                    .and_then(|p| p.peer_id_bytes.clone());

                if let Some(bytes) = peer_id_bytes {
                    // Create/update acquisition_progress so frontend shows a download bar.
                    // Peers send one part at a time into ONE job per model, which counts
                    // every part it took on (`take_on_part`), never the whole model.
                    let shard_bytes = candidate.shard_size_bytes;
                    if let Some(mut entry) = self
                        .shared_state
                        .models
                        .acquisition_progress
                        .get_mut(&candidate.model_id)
                    {
                        revive_as_auto_manage(&mut entry);
                        entry.speed_bytes_per_sec = 0;
                        entry.take_on_part(candidate.shard_index, shard_bytes);
                        entry.log_push(format!(
                            "P2P: downloading {} from another computer",
                            crate::types::ShardId::display_index(candidate.shard_index)
                        ));
                    } else {
                        let mut shard_progress = std::collections::HashMap::new();
                        shard_progress.insert(
                            candidate.shard_index,
                            crate::model::acquisition::ShardProgress::new_downloading(
                                candidate.shard_index,
                                shard_bytes,
                            ),
                        );
                        let mut p2p_status =
                            crate::model::acquisition::AcquisitionStatus::new_downloading(
                                candidate.model_id.clone(),
                                1,
                                shard_bytes,
                                "peers",
                                "auto_manage",
                                format!(
                                    "P2P: downloading {} from another computer",
                                    crate::types::ShardId::display_index(candidate.shard_index)
                                ),
                            );
                        p2p_status.shard_progress = shard_progress;
                        self.shared_state
                            .models
                            .acquisition_progress
                            .insert(candidate.model_id.clone(), p2p_status);
                    }

                    // Resume: pick up where a previous interrupted P2P attempt
                    // (or daemon restart) left off in the .tmp file.
                    let resume_offset = self
                        .shared_state
                        .shard_store()
                        .tmp_size(&candidate.model_id, candidate.shard_index);
                    let request = crate::types::ShardRequest {
                        shard_id: sid.clone(),
                        chunk_offset: resume_offset,
                        chunk_size: crate::network::protocol::SHARD_CHUNK_SIZE,
                    };
                    tracing::info!(
                        model = %candidate.model_id,
                        shard = candidate.shard_index,
                        peer = %target,
                        "AutoShardManager: downloading shard from peer"
                    );
                    {
                        let mname = self
                            .shared_state
                            .model_registry
                            .get_manifest(&candidate.model_id)
                            .map(|m| m.name.clone());
                        let peer_label = crate::identity::nickname::short_display_name(
                            &target,
                            &self.shared_state.nickname_registry,
                        );
                        self.shared_state.emit_activity(
                            crate::daemon::state::ActivityEvent::new(
                                "download",
                                "shard_download_p2p",
                                format!(
                                    "Requesting {} of {} from computer {}",
                                    crate::types::ShardId::display_index(candidate.shard_index),
                                    mname.as_deref().unwrap_or(&candidate.model_id.0),
                                    peer_label
                                ),
                            )
                            .with_model(candidate.model_id.0.clone())
                            .with_node(format!("{}", target))
                            .with_detail_num(candidate.shard_index as i64)
                            .with_detail_str("p2p".to_string()),
                        );
                    }
                    // Park the semaphore permit under this shard_id — the
                    // P2P flow is request/response across the network event
                    // loop, so we can't hold the permit on this stack.
                    // Released from network/manager/mod.rs on shard completion,
                    // from shard_transfer.rs when retry_shard_or_fallback
                    // gives up, or from the stall watchdog on silent drop.
                    let p2p_permit = permit.take().expect("permit present on entry");
                    // The writer claim is parked with the permit, so the three
                    // places that release the permit (success, retry give-up,
                    // stall watchdog) release the claim too — by dropping the
                    // tuple, with no release call of their own to forget.
                    let p2p_claim = claim.take().expect("claim present on entry");
                    self.shared_state.models.p2p_download_permits.insert(
                        sid.clone(),
                        crate::daemon::state::P2pDownloadSlot {
                            _permit: Some(p2p_permit),
                            _claim: p2p_claim,
                            cancel: self
                                .shared_state
                                .models
                                .live_cancel_flag(&candidate.model_id),
                            last_progress_at: std::time::Instant::now(),
                            // Named here, not only when the network manager
                            // sends the ask: this pass picks its next part's
                            // holder before that command is read (#517).
                            source: Some(target.clone()),
                        },
                    );
                    // A holder sends the part alone. What it is read with and
                    // part 0 carries — a last part's output head — is fetched
                    // while it travels, to be here when it lands (#673).
                    let _ = self
                        .shared_state
                        .side_files_asked_for(&candidate.model_id, Some(candidate.shard_index));
                    let cmd = NetworkCommand::SendShardRequest {
                        target_peer_bytes: bytes,
                        request,
                    };
                    if let Err(e) = self.network_tx.send(cmd).await {
                        tracing::warn!(
                            error = %e,
                            model = %candidate.model_id,
                            "Failed to send P2P shard request"
                        );
                        // Request never left — drop the parked permit so the
                        // slot isn't held indefinitely waiting for a
                        // completion event that will never fire.
                        self.shared_state.models.p2p_download_permits.remove(&sid);
                    }
                } else {
                    tracing::debug!(
                        model = %candidate.model_id,
                        shard = candidate.shard_index,
                        "Peer holds shard but peer_id_bytes unavailable"
                    );
                }
            }
        }
    }

    /// Register a shard file that already exists on disk.
    pub(super) fn register_local_shard(&self, candidate: &ShardCandidate) {
        tracing::debug!(
            model = %candidate.model_id,
            shard = candidate.shard_index,
            "DIAG: register_local_shard"
        );
        let node_id = self.shared_state.identity.node_id().clone();
        let shard_id = ShardId {
            model_id: candidate.model_id.clone(),
            index: candidate.shard_index,
        };
        self.shared_state
            .model_registry
            .record_shard_holder(shard_id, node_id);
    }

    /// Check if any local shards are available for this model and load them.
    /// A node does NOT need all shards -- it loads whatever it has and participates
    /// in distributed inference for the layers it covers.
    pub(super) async fn check_model_complete(&self, model_id: &ModelId) {
        let vram_budget = compute_vram_budget(&self.shared_state);
        check_and_load_model(&self.shared_state, model_id, vram_budget).await;
        self.shared_state
            .signal_dashboard(crate::daemon::state::DashboardSignal::ModelsChanged);
    }
}

/// An auto-manage fetch joining a model's progress entry: `Downloading`, and,
/// where the entry had ENDED (a finished, failed or cancelled owner's
/// download), no longer the owner's — else it would read as the owner
/// downloading again and hold every other model back
/// (`scoring::owners_downloads`, review of `1010229bd`). An owner's download
/// still running keeps its mark.
fn revive_as_auto_manage(entry: &mut crate::model::acquisition::AcquisitionStatus) {
    use crate::model::acquisition::AcquisitionState;
    if !matches!(entry.state, AcquisitionState::Downloading) {
        entry.trigger = "auto_manage".to_string();
    }
    entry.state = AcquisitionState::Downloading;
}

#[cfg(test)]
mod origin_first_tests {
    use super::super::manager::RoomFor;
    use super::{a_reply_waits_for, origin_before_peers};

    /// #517: a computer still short of the parts it needs to use the swarm
    /// takes a part from the origin when no holder can send it faster — a
    /// holder at the default 10 Mbit/s took ~7 minutes a part, the origin
    /// about one.
    #[test]
    fn a_newcomers_part_comes_from_the_origin_only_when_no_holder_is_faster() {
        let minimal_holder = Some(10_000);
        let unlimited_holder = Some(1_000_000);
        assert!(origin_before_peers(true, true, false, minimal_holder));
        assert!(
            origin_before_peers(true, true, false, None),
            "no holder this node may ask"
        );
        assert!(
            !origin_before_peers(true, true, false, unlimited_holder),
            "a holder with no limit is faster than the origin"
        );
        assert!(
            !origin_before_peers(false, true, false, minimal_holder),
            "a computer that can use the swarm already seeds from peers"
        );
        assert!(
            !origin_before_peers(true, false, false, minimal_holder),
            "offline, or the origin is not the swarm's upload"
        );
        assert!(
            !origin_before_peers(true, true, true, minimal_holder),
            "a part that just failed is asked of peers first, so an origin \
             that fails cannot hold a newcomer back"
        );
    }

    /// #670: the parts that repair a model somebody asked for are waited for;
    /// a further copy of one, and any part of a model nobody asked for, are
    /// not — those come from peers, whatever their speed.
    #[test]
    fn only_a_part_that_repairs_a_model_asked_for_is_waited_for() {
        for repairs in [RoomFor::Hole, RoomFor::Carried, RoomFor::Placed] {
            assert!(a_reply_waits_for(Some(repairs), true), "{repairs:?}");
            assert!(!a_reply_waits_for(Some(repairs), false), "{repairs:?}");
        }
        for a_copy in [Some(RoomFor::Scarce), None] {
            assert!(!a_reply_waits_for(a_copy, true), "{a_copy:?}");
        }
    }
}

#[cfg(test)]
mod revive_tests {
    use super::revive_as_auto_manage;
    use crate::model::acquisition::{AcquisitionState, AcquisitionStatus};
    use crate::types::ModelId;

    /// An auto-manage fetch that reopens an owner's ENDED download entry takes
    /// the owner's mark off it, or the owner would read as downloading again and
    /// every other model's parts would wait (`scoring::owners_downloads`); an
    /// owner's download still running keeps its mark.
    #[test]
    fn a_reopened_entry_is_the_owners_only_while_their_download_runs() {
        let entry = |state: AcquisitionState| {
            let mut s = AcquisitionStatus::new_downloading(
                ModelId("m".into()),
                2,
                2,
                "peers",
                "user",
                "start",
            );
            s.state = state;
            s
        };
        let mut ended = entry(AcquisitionState::Complete);
        revive_as_auto_manage(&mut ended);
        assert!(matches!(ended.state, AcquisitionState::Downloading));
        assert_eq!(
            ended.trigger, "auto_manage",
            "an ended download is not reopened as the owner's"
        );

        let mut running = entry(AcquisitionState::Downloading);
        revive_as_auto_manage(&mut running);
        assert_eq!(
            running.trigger, "user",
            "the owner's running download keeps its mark"
        );
    }
}
