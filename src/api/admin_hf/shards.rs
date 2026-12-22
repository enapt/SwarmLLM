use crate::api::server::JsonBody;
use axum::extract::State;
use axum::Json;
use serde::Deserialize;

use crate::api::server::AppState;
use crate::error::ApiError;

use super::{gguf_filename_to_model_id, progress::spawn_progress_updater, validate_hf_inputs};

#[derive(Debug, Deserialize)]
pub struct HfShardDownloadRequest {
    pub repo_id: String,
    /// The GGUF file of `repo_id`. Left out (or empty), the repository's own
    /// listing chooses it by `quant` (`huggingface::file_for_quant`): what
    /// `swarmllm get-model user/repo[:QUANT]` sends.
    #[serde(default)]
    pub filename: String,
    /// The quantisation to fetch when `filename` is left out (`Q4_K_M`,
    /// `q8_0`, the Hub's `UD-Q4_K_XL`, or a file's own name); without it, the
    /// search's own pick. Ignored with a filename.
    #[serde(default)]
    pub quant: Option<String>,
    /// Which shard indices to download (e.g. `[0, 1, 2]` for the first 3 shards).
    ///
    /// Required unless `peer_fair_share` or `all_shards` is set — a request
    /// naming none of the three is a `Validation` error, because it names no
    /// work to do (`validate_shard_selection`). To learn a
    /// file's shard layout first, call `GET /api/admin/hf/probe`, which answers
    /// `shard_count`, `total_size` and `architecture` without downloading
    /// anything.
    ///
    /// This comment used to say an empty list would probe and return shard info
    /// here. It never did, and the validation twelve lines into the handler says
    /// so — a comment describing an endpoint's contract is the first thing a
    /// caller reads and the last thing anyone re-checks.
    #[serde(default)]
    pub shards: Vec<u32>,
    /// Optional: target an existing model_id so downloaded shards merge into its directory.
    /// If omitted, a new model_id is derived from the filename.
    #[serde(default)]
    pub model_id: Option<String>,
    /// When true AND `shards` is empty: download ONE seed shard, chosen by
    /// BLAKE3(node_id || model_id) so different nodes seed different shards.
    /// (This said each node claims `ceil(shard_count / (peers + 1))` shards; the
    /// handler has only ever taken one — see the `peer_fair_share` arm below.)
    ///
    /// Peers with auto-manage enabled then acquire the rest — **but only once the
    /// model clears the auto-manage trust gate** (`ModelTrustLevel::DemandVerified`),
    /// which is a property of its ORIGIN, not of us seeding it. A peer cannot make
    /// another node download gigabytes by gossiping a manifest, and that gate is
    /// what stops it.
    ///
    /// This comment used to promise the acquisition unconditionally, and it was
    /// measured false on 2026-08-31: a seeded 16-shard model sat at 1/16 with six
    /// auto-managing peers ignoring it, because trust was only ever granted to
    /// models appearing in the HuggingFace *trending* feed. Promotion now also
    /// asks the origin directly (`promote_trust_for_known_sources`), so a seeded
    /// model from a repo that meets the download and age thresholds is picked up
    /// within an hourly tick — and one that does not meet them still is not,
    /// which is the intended behaviour rather than a gap.
    #[serde(default)]
    pub peer_fair_share: bool,
    /// When true AND `shards` is empty: every shard of the file, resolved from
    /// the probe this handler runs anyway. What a person means by "Download" on
    /// a model that fits this computer — they want to chat with it, and a share
    /// of it cannot answer anything on its own.
    ///
    /// Exists so a caller that has only searched HuggingFace — and so does not
    /// know the shard count — need not probe first: that is a second 16 MB
    /// range fetch, ~25 s on a home connection, before this one repeats it.
    /// Still shards, never the whole GGUF (CLAUDE.md "No full model download").
    #[serde(default)]
    pub all_shards: bool,
}

/// Which work a request names. Exactly one of an explicit list, a fair share
/// or every shard — anything else is refused, because it names no work (the
/// Models tab's Download button sent that for four months, 2026-05-11 →
/// 2026-09-23, and every click was a 400) or two contradictory pieces of it.
fn validate_shard_selection(
    shards: &[u32],
    peer_fair_share: bool,
    all_shards: bool,
) -> Result<(), crate::error::SwarmError> {
    let named = [!shards.is_empty(), peer_fair_share, all_shards]
        .iter()
        .filter(|&&b| b)
        .count();
    match named {
        1 => Ok(()),
        0 => Err(crate::error::SwarmError::Validation(
            "say which parts to download: a shards array (e.g. [0, 1, 2]), \
             peer_fair_share=true, or all_shards=true"
                .into(),
        )),
        _ => Err(crate::error::SwarmError::Validation(
            "pass only one of: a shards array, peer_fair_share=true, all_shards=true".into(),
        )),
    }
}

/// The parts of this file this computer already holds, which a download never
/// fetches again (#393: a "Get" of a model held in part re-downloaded every
/// part it had, whole). A part counts when
/// [`crate::daemon::SharedState::parts_servable_here`] — the one answer to
/// which parts this computer can serve from its disk: credited here, whole, no
/// download under way — names it AND it is cut exactly as this probe cuts the
/// file (the same total and count, each part's layers and size). A disputed
/// part is fetched, since a download from the upload is how it is settled, and
/// so is every part of a copy waiting to be replaced (withheld).
///
/// Ask it BEFORE the download is registered: a part the progress map marks as
/// under way is not servable. huggingface_hub's `snapshot_download` and
/// Ollama's `pull` skip a file they hold with the right digest; a part is
/// credited here only once its BLAKE3 check against the manifest passed.
fn parts_already_here(
    shared: &crate::daemon::SharedState,
    model_id: &crate::types::ModelId,
    layouts: &[crate::inference::split::LayerShardLayout],
    total_size: u64,
) -> std::collections::BTreeSet<u32> {
    let Some(manifest) = shared.model_registry.get_manifest(model_id) else {
        return Default::default();
    };
    if manifest.total_size_bytes != total_size
        || manifest.shard_count as usize != layouts.len()
        || shared.model_registry.model_is_withheld(model_id)
    {
        return Default::default();
    }
    shared
        .parts_servable_here(&manifest)
        .into_iter()
        .filter(|&index| {
            let cut_alike = manifest
                .shards
                .iter()
                .find(|part| part.index == index)
                .zip(layouts.get(index as usize))
                .is_some_and(|(part, layout)| {
                    part.size_bytes == layout.size_bytes
                        && part.layer_range == (layout.layer_start, layout.layer_end)
                });
            cut_alike
                && !shared.shard_is_disputed(&crate::types::ShardId {
                    model_id: model_id.clone(),
                    index,
                })
        })
        .collect()
}

/// What a part download that finished without failing writes into the
/// model's progress entry, given how many parts it was asked for and which of
/// those it left to another download that has not landed them yet.
///
/// The entry is one per model, so it may be that other download's own — a
/// model added from the swarm, say. Calling it complete while those parts were
/// on their way read 100% for a model still downloading; they are the other
/// download's to report, and it settles the entry when they land (#420's
/// reconcile, for a model added from the swarm).
fn settle_finished_download(
    entry: &mut crate::model::acquisition::AcquisitionStatus,
    asked: usize,
    still_on_the_way: &[u32],
) {
    if still_on_the_way.is_empty() {
        entry.state = crate::model::acquisition::AcquisitionState::Complete;
        entry.verified_shards = asked as u32;
        entry.log_push("All shards downloaded and registered".to_string());
    } else {
        entry.log_push(format!(
            "Shards {still_on_the_way:?} are still on their way through another download"
        ));
    }
}

/// The file of `repo_id` to fetch for `quant` (`huggingface::file_for_quant`),
/// or the failure: no such repository, or none of its files fits, is 404 (the
/// second naming what it offers); HuggingFace's own trouble is 502.
async fn file_of_the_repository(repo_id: &str, quant: Option<&str>) -> Result<String, ApiError> {
    if !super::is_valid_hf_repo_id(repo_id) {
        return Err(ApiError(crate::error::SwarmError::Validation(
            "Invalid repo_id format. Expected: owner/repo (alphanumeric, hyphens, dots, underscores)"
                .into(),
        )));
    }
    // Long enough for a file's own name, which `quant` may carry.
    if quant.is_some_and(|q| q.len() > 128) {
        return Err(ApiError(crate::error::SwarmError::Validation(
            "quant must be 128 characters or fewer".into(),
        )));
    }
    use crate::model::huggingface::FileChoice;
    match crate::model::huggingface::file_for_quant(repo_id, quant).await {
        Ok(file) => {
            tracing::info!(repo = %repo_id, quant = ?quant, file = %file, "Chose the repository's file to fetch");
            Ok(file)
        }
        Err(FileChoice::Listing(message)) => {
            Err(ApiError(crate::error::SwarmError::ProviderError {
                status: 502,
                body: format!(
                    "HuggingFace could not list {repo_id}: {}",
                    crate::api::scrub_truncate_error(&message)
                ),
            }))
        }
        Err(FileChoice::NoSuchRepository(message) | FileChoice::NoneFits(message)) => {
            Err(ApiError(crate::error::SwarmError::NotFound(message)))
        }
    }
}

pub async fn hf_download_shards(
    State(state): State<AppState>,
    JsonBody(body): JsonBody<HfShardDownloadRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let mut repo_id = body.repo_id;
    let mut filename = body.filename;
    let mut shard_indices = body.shards;
    let peer_fair_share = body.peer_fair_share;
    let all_shards = body.all_shards;

    // A repository without a file: its listing chooses one, by the quantisation
    // asked for (llama.cpp's `-hf user/repo[:quant]`).
    if filename.is_empty() && !repo_id.is_empty() {
        filename = file_of_the_repository(&repo_id, body.quant.as_deref()).await?;
    }
    validate_hf_inputs(&repo_id, &filename)?;

    // Exactly one way of naming the work. peer_fair_share and all_shards are
    // each resolved from the probe, so mixing either with an explicit list
    // would silently ignore one of them — and the dashboard would label the
    // download with a mode it is not in.
    validate_shard_selection(&shard_indices, peer_fair_share, all_shards).map_err(ApiError)?;

    if shard_indices.len() > 256 {
        return Err(ApiError(crate::error::SwarmError::Validation(
            "Too many shards requested (max 256)".into(),
        )));
    }

    tracing::info!(
        repo_id = %repo_id,
        filename = %filename,
        shard_count = shard_indices.len(),
        peer_fair_share,
        all_shards,
        "DIAG: hf_download_shards handler"
    );

    // peer_fair_share: compute shard assignment deterministically.
    // Deferred until after probe (we need shard_count), so store the peer count now.
    // Count only peers that are actually CONNECTED. `peer_registry` is
    // deliberately preserved across disconnects (see the scheduler-liveness
    // rule), so using it divides the model among peers that may be long gone —
    // this node then takes a small slice of a model nobody else is holding and
    // every request fails with "No node available for layer 0". Reported
    // 2026-07-29: a fair-share fetch of 4 shards left an unusable model while
    // none of the 4 connected peers advertised it at all.
    //
    // `connected_node_ids` is the same oracle the scheduler uses to decide who
    // can serve a segment, which is exactly the question being asked here.
    let fair_share_peer_count = if peer_fair_share && shard_indices.is_empty() {
        Some(state.shared_state.connected_node_ids.len())
    } else {
        None
    };
    let fair_share_node_id = state.shared_state.identity.node_id().clone();

    // The FILE names the model: a download goes into the directory of the id
    // its own file name gives, never into another model's. Honouring a
    // caller's `model_id` whenever that directory existed merged one upload's
    // parts into another's (#151).
    if let Some(ref mid) = body.model_id {
        if mid.len() > 256 {
            return Err(ApiError(crate::error::SwarmError::Validation(
                "model_id must be 256 characters or fewer".into(),
            )));
        }
        if *mid != gguf_filename_to_model_id(&filename) {
            tracing::info!(
                asked = %mid,
                file = %filename,
                "Download names a model id its file does not give — using the file's"
            );
        }
    }
    let safe_name = gguf_filename_to_model_id(&filename);

    // One upload per model across the swarm (`model::canonical`). What was
    // clicked is a claim like any other; when the swarm already uses a better
    // one, that is the file fetched — the same model and quantisation, and the
    // one every other computer holding it can work together with.
    {
        let mid = crate::types::ModelId(safe_name.clone());
        let asked = crate::daemon::HfSource {
            repo_id: repo_id.clone(),
            filename: filename.clone(),
        };
        state.shared_state.note_origin_claim(&mid, asked.clone());
        if let Some(build) = state.shared_state.canonical_build(&mid) {
            if !crate::model::canonical::same_origin(&build.source, &asked)
                && crate::model::canonical::outranks(&mid, &build.source, &asked)
            {
                tracing::info!(
                    model = %mid,
                    asked = %asked.repo_id,
                    using = %build.source.repo_id,
                    "Downloading the swarm's shared upload of this model instead of the one clicked"
                );
                repo_id = build.source.repo_id.clone();
                filename = build.source.filename.clone();
            }
        }
    }

    let dest_dir = state.model_dir(&safe_name);
    // What is fetched, as the answer names it: the repository's chosen file
    // where none was named, the swarm's shared upload where it outranks the one
    // asked for.
    let fetched = serde_json::json!({ "repo_id": repo_id.clone(), "filename": filename.clone() });

    tracing::info!(
        repo = %repo_id,
        file = %filename,
        shards = ?shard_indices,
        dest = %dest_dir.display(),
        "Starting HuggingFace shard download"
    );

    let model_id_str = safe_name.clone();
    let mid = crate::types::ModelId(model_id_str.clone());
    // An explicit request outranks an earlier removal: the shards named here
    // (or, for a fair-share request, every shard of the model) may be
    // acquired again by auto-manage from here on.
    let forgotten = if shard_indices.is_empty() {
        state.shared_state.clear_removed_by_user_for_model(&mid)
    } else {
        shard_indices
            .iter()
            .filter(|&&index| {
                state
                    .shared_state
                    .clear_shard_removed_by_user(&crate::types::ShardId {
                        model_id: mid.clone(),
                        index,
                    })
            })
            .count()
    };
    if forgotten > 0 {
        tracing::info!(model = %mid, forgotten, "User asked for these shards again — cleared their removal records");
    }

    // ── Trust: the owner's download pins the model ──────────────────────
    // Auto-manage then spreads its parts across the network.
    if let Err(e) = state.shared_state.owner_fetches(&mid) {
        tracing::warn!(error = %e, model = %mid.0, "Failed to persist model trust pin — may be lost on restart");
    }

    // ── Synchronous probe + architecture check ──────────────────────────
    // Probe before spawning the download task so we can return an immediate
    // HTTP error for unsupported architectures.
    //
    // **This is NOT fast**, whatever an earlier comment here claimed ("reads
    // ~few KB header"). `GGUF_HEADER_PROBE_SIZE` is **16 MB**, fetched as a
    // range request, on top of a HEAD — and both retry with 5/30/120s backoff.
    // On an ordinary home connection that is the ~25 seconds a tester reported
    // sitting on a zero-byte `.tmp` before anything appeared to happen
    // (2026-07-26). It is the FIRST thing a new user does after picking a
    // model, and a stalled-looking download is exactly when someone concludes
    // it is broken and kills it.
    //
    // The size is deliberate — large-vocabulary headers approach 10 MB, so the
    // margin avoids a second round trip — so the honest fix is to say what is
    // happening rather than to pretend it is instant.
    state.shared_state.emit_activity(
        crate::daemon::state::ActivityEvent::new(
            "download",
            "hf_probe_started",
            format!("Checking {filename} on HuggingFace before downloading"),
        )
        .with_detail_str(&repo_id)
        .with_toast("info", 4000),
    );
    // Cut as every manifest of this upload is (`model::canonical`, #151).
    let shard_size = crate::model::canonical::canonical_shard_size_bytes();
    // The probe the parts fetched next are cut by (`probe_for_parts`): kept, so
    // auto-manage's later parts of this upload skip its 16 MB re-read.
    let probe = crate::model::huggingface::probe_for_parts(&repo_id, &filename, shard_size)
        .await
        .map_err(|e| {
            // Consult the same predicate the status does, BEFORE choosing a
            // level: a mistyped repo name is the caller's to fix, and
            // recording their typo as `ERROR` tells an operator this node
            // is broken. This site already knew the difference one line
            // further down and logged first anyway.
            if crate::model::huggingface::probe_failure_is_user_fixable(&e) {
                tracing::info!(error = %e, "HuggingFace probe: not a file this node can use");
            } else {
                tracing::warn!(error = %e, "HuggingFace probe failed");
            }
            // The same answer as `hf/probe` gives, from the one mapping:
            // this endpoint once answered a typo `502 Bad Gateway` with
            // the cloud-provider hint ("Try again") while probe.rs had
            // learned to tell the two apart.
            super::probe_failure_error(&e)
        })?;
    let header_digest = probe.header_digest;
    let info = probe.info.clone();

    // Never mix two uploads in one model directory. A node holding parts of
    // another upload switches them by itself (`auto_manage::canonical`).
    {
        let mid = crate::types::ModelId(safe_name.clone());
        let me = state.shared_state.identity.node_id().clone();
        let holds_another_upload = state
            .shared_state
            .model_registry
            .get_manifest(&mid)
            .is_some_and(|m| {
                m.total_size_bytes != info.total_size
                    && !state
                        .shared_state
                        .model_registry
                        .local_shard_indices_in(&m, &me)
                        .is_empty()
            });
        if holds_another_upload {
            return Err(ApiError(crate::error::SwarmError::Validation(
                "This computer already holds parts of a different upload of this model. It is \
                 switching them to the swarm's shared copy by itself — download more once that \
                 has finished."
                    .into(),
            )));
        }
    }

    // A model this build will not run is refused before a byte moves — a
    // family it has no loader for, or an embedding model, which a tester
    // downloaded from the browser and then chatted with to 30 s of one word
    // repeated (field report 2026-10-15).
    if let Some(refusal) = info.tensor_meta.refusal() {
        tracing::warn!(refusal = ?refusal, "Refusing download: this build will not run it");
        return Err(ApiError(refusal.into_error()));
    }

    // all_shards is resolved here, from the probe that has just run, so every
    // step below — progress entries, the response, the download loop — sees
    // the explicit list exactly as if the caller had sent it.
    if all_shards {
        shard_indices = (0..info.shard_count()).collect();
    }

    // A part this computer already holds is not fetched again (#393). The
    // request still pins the model (above), which is all some callers want.
    let already_here =
        parts_already_here(&state.shared_state, &mid, &info.layouts, info.total_size);
    let asked_for = shard_indices.len();
    shard_indices.retain(|index| !already_here.contains(index));
    let not_fetched_again = asked_for - shard_indices.len();
    if not_fetched_again > 0 {
        tracing::info!(
            model = %model_id_str,
            parts = not_fetched_again,
            fetching = ?shard_indices,
            "parts already on this computer — not fetched again"
        );
    }

    // Create initial acquisition progress entry with per-shard progress so that
    // auto-manage can detect these downloads are already in flight and skip them.
    let log_msg = if peer_fair_share && shard_indices.is_empty() {
        format!("Computing fair share of {} from HuggingFace...", filename)
    } else {
        format!(
            "Downloading shards {:?} of {} from HuggingFace...",
            shard_indices, filename
        )
    };
    let mut initial_shard_progress = std::collections::HashMap::new();
    for &idx in &shard_indices {
        initial_shard_progress.insert(
            idx,
            crate::model::acquisition::ShardProgress::new_downloading(idx, 0),
        );
    }
    let mut status = crate::model::acquisition::AcquisitionStatus::new_downloading(
        mid.clone(),
        shard_indices.len() as u32,
        0,
        "huggingface",
        "user",
        log_msg,
    );
    status.shard_progress = initial_shard_progress;
    if not_fetched_again > 0 {
        status.log_push(format!(
            "{not_fetched_again} part(s) already on this computer — not downloaded again"
        ));
    }
    let shared = state.shared_state.clone();

    // Clone values needed both in the spawn and the response
    let response_model_id = model_id_str.clone();
    let response_shards = shard_indices.clone();

    // Register download: AcquisitionStatus + cancel flag atomically.
    let (cancel_flag, already_in_flight) = shared.models.begin_download(mid.clone(), status);
    // A shard already on its way is left to the download that owns it. Starting
    // a second fetch puts two writers on one `.tmp`: one finishes and registers
    // the shard, the other keeps going and reports a size mismatch against a
    // file it no longer owns. Field report, 2026-09-11.
    let shard_indices: Vec<u32> = shard_indices
        .into_iter()
        .filter(|i| !already_in_flight.contains(i))
        .collect();
    if !already_in_flight.is_empty() {
        tracing::info!(
            model = %model_id_str,
            shards = ?already_in_flight,
            remaining = shard_indices.len(),
            "shards already downloading — not starting a second fetch for them"
        );
    }

    // Capture network_tx for broadcasting HfSourceGossip + ModelManifest after download
    let network_tx = state.network_tx.clone();

    tokio::spawn(async move {
        let shutdown_rx = shared.shutdown_rx();
        let download_mid = mid.clone();
        let download_shared = shared.clone();

        // peer_fair_share: download just ONE seed shard. Auto-manage handles the rest.
        // Each node picks a deterministic shard (based on node_id hash) so that
        // different nodes seed different shards when they add the same model.
        let shard_indices = if let Some(peer_count) = fair_share_peer_count {
            let total_shards = info.shard_count() as u32;

            // Deterministic shard selection: hash(node_id || model_id) → shard index
            let seed_shard = crate::types::hash_parts_to_u32(&[
                fair_share_node_id.0.as_ref(),
                model_id_str.as_bytes(),
            ]) % total_shards;

            // A seed this computer already holds is not fetched again (#393).
            let held = already_here.contains(&seed_shard);
            let assigned = if held { Vec::new() } else { vec![seed_shard] };

            tracing::info!(
                total_shards,
                peers = peer_count,
                seed_shard,
                already_here = held,
                "peer_fair_share: seeding 1 shard (auto-manage will acquire more as needed)"
            );

            // Update acquisition progress with the single seed shard
            if let Some(mut entry) = download_shared
                .models
                .acquisition_progress
                .get_mut(&download_mid)
            {
                entry.total_shards = assigned.len() as u32;
                if held {
                    entry.log_push(format!(
                        "Part {seed_shard}/{total_shards} is already on this computer — auto-manage will acquire more as peers join"
                    ));
                } else {
                    entry.log_push(format!(
                        "Seeding shard {seed_shard}/{total_shards} — auto-manage will acquire more as peers join"
                    ));
                    entry.shard_progress.insert(
                        seed_shard,
                        crate::model::acquisition::ShardProgress::new_downloading(seed_shard, 0),
                    );
                }
            }
            assigned
        } else {
            shard_indices
        };

        if let Some(mut entry) = download_shared
            .models
            .acquisition_progress
            .get_mut(&download_mid)
        {
            // Set total_bytes to the sum of requested shards only (not full model size)
            let requested_bytes: u64 = shard_indices
                .iter()
                .filter_map(|&idx| info.layouts.get(idx as usize))
                .map(|l| l.size_bytes)
                .sum();
            entry.total_bytes = requested_bytes;
            // Don't overwrite total_shards — keep as the requested count, not the full model count
            entry.log_push(format!(
                "Probed: {} shards, {:.1} MB total",
                info.shard_count(),
                info.total_size as f64 / (1024.0 * 1024.0)
            ));
            // Set per-shard total_bytes now that we know sizes from the probe
            for &idx in &shard_indices {
                if let Some(layout) = info.layouts.get(idx as usize) {
                    if let Some(sp) = entry.shard_progress.get_mut(&idx) {
                        sp.total_bytes = layout.size_bytes;
                    }
                }
            }
        }

        // Download GGUF header (~6MB) — needed for manifest generation
        if let Err(e) = crate::model::huggingface::ensure_gguf_header(
            &repo_id,
            &filename,
            &dest_dir,
            info.header_size,
            header_digest,
        )
        .await
        {
            crate::log_at_level!(
                crate::model::huggingface::hf_failure_log_level(&e),
                error = %e,
                "GGUF header download failed"
            );
            if let Some(mut entry) = download_shared
                .models
                .acquisition_progress
                .get_mut(&download_mid)
            {
                entry.state =
                    crate::model::acquisition::AcquisitionState::Failed { reason: e.clone() };
                entry.log_push(format!("Header download failed: {}", e));
            }
            download_shared.emit_activity(
                crate::daemon::state::ActivityEvent::new(
                    "download",
                    "hf_download_failed",
                    format!("GGUF header download failed: {}", e),
                )
                .with_model(download_mid.0.clone())
                .with_detail_str(e)
                .with_toast("error", 6000),
            );
            return;
        }

        // What the parts asked for are read with and part 0 carries: nothing
        // where part 0 comes too, as in a whole model's download (#673).
        let source = crate::daemon::HfSource {
            repo_id: repo_id.clone(),
            filename: filename.clone(),
        };
        if let Err(e) = download_shared
            .side_files_before_a_download(&download_mid, &source, &info, &shard_indices)
            .await
        {
            tracing::warn!(error = %e, "Sidecar tensor download failed (non-fatal)");
        }

        // Generate manifest from header BEFORE downloading shard data.
        let header_path = dest_dir.join(crate::model::shard::HEADER_FILENAME);
        let manifest_result = crate::model::manifest::generate_manifest_from_header(
            &crate::model::manifest::ManifestGenParams {
                header_path: &header_path,
                model_id_str: &model_id_str,
                filename: &filename,
                total_size: info.total_size,
                shard_count: info.shard_count(),
                shared: &download_shared,
                precomputed_layouts: Some(&info.layouts),
            },
        );

        if let Err(e) = &manifest_result {
            tracing::error!(error = %e, "Manifest generation failed (early broadcast skipped)");
            if let Some(mut entry) = download_shared
                .models
                .acquisition_progress
                .get_mut(&download_mid)
            {
                entry.log_push(format!("Manifest generation failed: {e}"));
            }
            let display = download_shared.model_registry.display_name(&download_mid);
            download_shared.emit_activity(
                crate::daemon::state::ActivityEvent::new(
                    "download",
                    "manifest_gen_failed",
                    format!(
                        "Early manifest generation failed for {} — will retry after parts download: {}",
                        display, e
                    ),
                )
                .with_model(download_mid.0.clone())
                .with_toast("warning", 6000),
            );
            // Continue with downloads anyway — manifest can be regenerated later
        }

        // Record HF source so auto-manager (and peers) know where to fetch shards
        let hf_source = crate::daemon::HfSource {
            repo_id: repo_id.clone(),
            filename: filename.clone(),
        };
        // A claim, not an overwrite: when this upload is (or becomes) the
        // swarm's, `auto_manage::canonical` adopts it and records it beside the
        // parts; a node that already uses another keeps using it.
        download_shared.note_origin_claim(
            &crate::types::ModelId(model_id_str.clone()),
            hf_source.clone(),
        );

        // Broadcast HfSourceGossip + ModelManifest EARLY so peers can start
        // auto-acquiring shards immediately (before our shard data downloads finish).
        if let Some(ref ntx) = network_tx {
            let gossip_msg =
                crate::types::SwarmMessage::HfSourceGossip(crate::types::HfSourceGossip {
                    model_id: crate::types::ModelId(model_id_str.clone()),
                    repo_id: repo_id.clone(),
                    filename: filename.clone(),
                    publisher: download_shared.identity.node_id().clone(),
                });
            let _ = ntx
                .send(crate::types::NetworkCommand::Broadcast(gossip_msg))
                .await;

            if let Some(manifest) = download_shared
                .model_registry
                .get_manifest(&crate::types::ModelId(model_id_str.clone()))
            {
                let _ = ntx
                    .send(crate::types::NetworkCommand::Broadcast(
                        crate::types::SwarmMessage::ModelManifest(manifest),
                    ))
                    .await;
            }

            tracing::info!(model = %model_id_str, "Broadcast manifest + HF source EARLY (before shard downloads)");

            // Broadcast download intent for each shard so peers know we're
            // working on them and auto-manage won't duplicate the download.
            let our_node_id = download_shared.identity.node_id().clone();
            for &idx in &shard_indices {
                let intent_msg = crate::types::SwarmMessage::ShardDownloadProgress(
                    crate::types::ShardDownloadProgress {
                        node_id: our_node_id.clone(),
                        shard_id: crate::types::ShardId {
                            model_id: crate::types::ModelId(model_id_str.clone()),
                            index: idx,
                        },
                        progress_pct: 0,
                        state: crate::types::DownloadState::Downloading,
                    },
                );
                let _ = ntx
                    .send(crate::types::NetworkCommand::Broadcast(intent_msg))
                    .await;
            }
        }

        // NOTE: Do NOT wake auto-manage here. Shards aren't downloaded yet,
        // so holder_count == 0 and auto-manage would race to download them
        // from HF. The notify happens AFTER downloads complete (line ~1666).

        // ── Phase 2: Download shard data ────────────────────────────────

        let (ptx, prx) =
            tokio::sync::mpsc::channel::<crate::model::huggingface::DownloadProgress>(64);

        spawn_progress_updater(shared.clone(), mid.clone(), prx);

        // Download individual layer-aligned shards
        let total_shard_bytes: u64 = shard_indices
            .iter()
            .filter_map(|&idx| info.layouts.get(idx as usize))
            .map(|layout| layout.size_bytes)
            .sum();

        let mut cumulative_downloaded: u64 = 0;
        let mut failed = false;
        // A cancel is a third outcome, not a kind of failure. Without it the
        // post-loop `if failed { .. } else { .. }` would mark a cancelled
        // download Complete.
        let mut cancelled = false;
        // What this download did with each part it was asked for: fetched it,
        // or left it to the download that already had it. Only the first kind
        // is this download's to credit or report — a part left to another one
        // was registered as held here, and the model called complete, while
        // its bytes were still on their way.
        // Prior art: BitTorrent (BEP 3) — "the 'have' message's payload is
        // the index which that downloader just completed and checked the hash
        // of"; a piece requested elsewhere is in flight, not had.
        let mut landed: Vec<u32> = Vec::new();
        let mut left_to_another: Vec<u32> = Vec::new();

        // Every part this job will fetch is charged to the storage reading from
        // now, not one at a time as the loop claims them (#567): a pass reading
        // the disk mid-job judged room the next parts were about to take.
        // Taken back when the job ends, however it ends.
        let _parts_promised =
            download_shared
                .models
                .promise_parts(shard_indices.iter().filter_map(|&idx| {
                    info.layouts.get(idx as usize).map(|layout| {
                        (
                            crate::types::ShardId {
                                model_id: download_mid.clone(),
                                index: idx,
                            },
                            layout.size_bytes,
                        )
                    })
                }));

        for &shard_idx in &shard_indices {
            // Claim this shard's `.tmp` before writing a byte of it. The
            // already-in-flight list from `begin_download` filtered the shards
            // auto-manage had marked, but that list is a snapshot taken before
            // this loop started and a download can begin at any point during
            // it. Dropped at the end of each iteration, so the claim covers
            // exactly this shard's transfer.
            let _shard_claim = match download_shared.models.claim_shard_download(
                &crate::types::ShardId {
                    model_id: download_mid.clone(),
                    index: shard_idx,
                },
            ) {
                Some(c) => c,
                None => {
                    tracing::info!(
                        model = %model_id_str,
                        shard = shard_idx,
                        "Shard is already being downloaded — leaving it to the download that has it"
                    );
                    if let Some(mut entry) = download_shared
                        .models
                        .acquisition_progress
                        .get_mut(&download_mid)
                    {
                        entry.log_push(format!(
                            "Shard {shard_idx} is already being fetched by another download"
                        ));
                    }
                    left_to_another.push(shard_idx);
                    continue;
                }
            };
            // Check cancellation flag and shutdown before each shard download
            if cancel_flag.load(std::sync::atomic::Ordering::Acquire) || *shutdown_rx.borrow() {
                let reason = if *shutdown_rx.borrow() {
                    "Cancelled by daemon shutdown"
                } else {
                    "Cancelled by user"
                };
                tracing::info!(model = %model_id_str, reason, "Download cancelled");
                if let Some(mut entry) = download_shared
                    .models
                    .acquisition_progress
                    .get_mut(&download_mid)
                {
                    // `Cancelled`, not `Failed` — the line logged directly above
                    // says "Download cancelled" and the state used to contradict
                    // it, which the dashboard rendered in red as "Download
                    // failed". Whether it was the user or a shutdown stays in
                    // the log entry below; neither is a failure.
                    entry.state = crate::model::acquisition::AcquisitionState::Cancelled;
                    entry.log_push(reason.to_string());
                }
                // Clean up cancel flag
                download_shared
                    .models
                    .download_cancel_flags
                    .remove(&download_mid);
                return;
            }

            let layout = match info.layouts.get(shard_idx as usize) {
                Some(l) => l,
                None => {
                    tracing::error!(
                        shard_idx,
                        max = info.layouts.len().saturating_sub(1),
                        "Shard index out of range"
                    );
                    failed = true;
                    break;
                }
            };

            let (shard_tx, mut shard_rx) =
                tokio::sync::mpsc::channel::<crate::model::huggingface::DownloadProgress>(64);
            let progress_tx = ptx.clone();
            let base_downloaded = cumulative_downloaded;
            let total = total_shard_bytes;
            let shard_progress_shared = shared.clone();
            let shard_progress_mid = mid.clone();
            let gossip_ntx = network_tx.clone();
            let gossip_node_id = shared.identity.node_id().clone();
            let gossip_model_id = model_id_str.clone();
            let progress_task = tokio::spawn(async move {
                let mut last_broadcast_pct: u32 = 0;
                while let Some(prog) = shard_rx.recv().await {
                    // Forward cumulative bytes to the overall progress updater
                    let _ = progress_tx.try_send(crate::model::huggingface::DownloadProgress {
                        downloaded_bytes: base_downloaded + prog.downloaded_bytes,
                        total_bytes: total,
                    });
                    // Update per-shard progress directly
                    if let Some(mut entry) = shard_progress_shared
                        .models
                        .acquisition_progress
                        .get_mut(&shard_progress_mid)
                    {
                        if let Some(sp) = entry.shard_progress.get_mut(&shard_idx) {
                            sp.downloaded_bytes = prog.downloaded_bytes;
                            if sp.total_bytes == 0 {
                                sp.total_bytes = prog.total_bytes;
                            }
                        }
                    }
                    // Broadcast progress to peers every ~2% so they see near real-time updates
                    let pct = crate::model::acquisition::shard_pct(
                        prog.downloaded_bytes,
                        prog.total_bytes,
                    );
                    if let Some(ref ntx) = gossip_ntx {
                        let sid = crate::types::ShardId {
                            model_id: crate::types::ModelId(gossip_model_id.clone()),
                            index: shard_idx,
                        };
                        last_broadcast_pct =
                            crate::model::acquisition::maybe_broadcast_shard_progress(
                                ntx,
                                &gossip_node_id,
                                &sid,
                                pct,
                                last_broadcast_pct,
                                2,
                            );
                    }
                }
            });

            // These bytes came from the model's ORIGIN: kept — their hash
            // recorded as the origin's, which outranks anything a peer gossips
            // (#384) — only if something corroborates them, exactly as on the
            // auto-manage path (`SharedState::accept_origin_part`).
            let origin_sid = crate::types::ShardId {
                model_id: download_mid.clone(),
                index: shard_idx,
            };
            let downloaded = crate::model::huggingface::download_shard(
                &repo_id,
                &filename,
                &dest_dir,
                layout,
                Some(shard_tx),
                Some(cancel_flag.as_ref()),
            )
            .await
            .and_then(|part| {
                if download_shared.accept_origin_part(&origin_sid, part) {
                    Ok(())
                } else {
                    Err("it arrived as other bytes than the computers that checked \
                         their copies hold — try again"
                        .to_string())
                }
            });
            match downloaded {
                Ok(()) => {
                    progress_task.abort();
                    cumulative_downloaded += layout.size_bytes;
                    landed.push(shard_idx);

                    if let Some(mut entry) = download_shared
                        .models
                        .acquisition_progress
                        .get_mut(&download_mid)
                    {
                        entry.downloaded_shards += 1;
                        entry.log_push(format!("Shard {} downloaded", shard_idx));
                        // Mark this shard's progress as complete so check_and_load_model
                        // won't skip it as "still downloading"
                        if let Some(sp) = entry.shard_progress.get_mut(&shard_idx) {
                            sp.state = crate::model::acquisition::ShardState::Complete;
                            sp.downloaded_bytes = sp.total_bytes;
                        }
                    }

                    // Register + announce the shard to the network
                    let shard_id = crate::types::ShardId {
                        model_id: crate::types::ModelId(model_id_str.clone()),
                        index: shard_idx,
                    };
                    if let Some(ref ntx) = network_tx {
                        download_shared.announce_shard_acquired(ntx, &shard_id);
                    } else {
                        // No network channel — just register locally
                        download_shared.model_registry.record_shard_holder(
                            shard_id,
                            download_shared.identity.node_id().clone(),
                        );
                    }
                }
                Err(e) => {
                    progress_task.abort();
                    // A cancel that lands DURING a shard arrives here as an
                    // ordinary error. The between-shards check ~150 lines above
                    // already gets this right — INFO, `Cancelled`, and a comment
                    // saying the state "used to contradict it, which the
                    // dashboard rendered in red as 'Download failed'" — and this
                    // sibling path did not, so pressing Cancel produced an ERROR
                    // line, a red "Part 1 download failed" toast and an
                    // acquisition recorded as Failed. Asking the flag rather than
                    // matching the message, because the wording is prose.
                    if cancel_flag.load(std::sync::atomic::Ordering::Acquire)
                        || *shutdown_rx.borrow()
                    {
                        let reason = if *shutdown_rx.borrow() {
                            "Cancelled by daemon shutdown"
                        } else {
                            "Cancelled by user"
                        };
                        tracing::info!(model = %model_id_str, reason, shard_idx, "Download cancelled");
                        if let Some(mut entry) = download_shared
                            .models
                            .acquisition_progress
                            .get_mut(&download_mid)
                        {
                            entry.state = crate::model::acquisition::AcquisitionState::Cancelled;
                            entry.log_push(reason.to_string());
                        }
                        cancelled = true;
                        break;
                    }
                    tracing::error!(error = %e, shard_idx, "Shard download failed");
                    if let Some(mut entry) = download_shared
                        .models
                        .acquisition_progress
                        .get_mut(&download_mid)
                    {
                        entry.failed_shards += 1;
                        entry.log_push(format!("Shard {} failed: {}", shard_idx, e));
                    }
                    download_shared.emit_activity(
                        crate::daemon::state::ActivityEvent::new(
                            "download",
                            "shard_download_failed",
                            format!("Part {} download failed: {}", shard_idx + 1, e),
                        )
                        .with_model(download_mid.0.clone())
                        .with_detail_num(shard_idx as i64)
                        .with_detail_str(e.to_string())
                        .with_toast("error", 6000),
                    );
                    failed = true;
                    break;
                }
            }
        }

        // Drop the progress sender so the updater task exits
        drop(ptx);

        // Clean up cancel flag
        download_shared
            .models
            .download_cancel_flags
            .remove(&download_mid);

        if cancelled {
            // State was set to `Cancelled` where the cancel was seen. Nothing
            // further to record: it is neither a failure nor a completion.
        } else if failed {
            if let Some(mut entry) = download_shared
                .models
                .acquisition_progress
                .get_mut(&download_mid)
            {
                entry.state = crate::model::acquisition::AcquisitionState::Failed {
                    reason: "One or more shard downloads failed".to_string(),
                };
            }
        } else {
            tracing::info!(
                model = %model_id_str,
                landed = ?landed,
                left_to_another = ?left_to_another,
                "All shard downloads complete"
            );

            // Regenerate manifest with correct BLAKE3 hashes now that shard files
            // exist on disk. The early manifest had [0u8; 32] placeholders. It
            // credits no part: each one this download fetched was registered
            // and announced as it landed, above.
            if let Err(e) = crate::model::manifest::generate_manifest_from_header(
                &crate::model::manifest::ManifestGenParams {
                    header_path: &header_path,
                    model_id_str: &model_id_str,
                    filename: &filename,
                    total_size: info.total_size,
                    shard_count: info.shard_count(),
                    shared: &download_shared,
                    precomputed_layouts: Some(&info.layouts),
                },
            ) {
                tracing::error!(error = %e, model = %model_id_str, "Final manifest regeneration failed after shard download");
                let display = download_shared.model_registry.display_name(&download_mid);
                download_shared.emit_activity(
                    crate::daemon::state::ActivityEvent::new(
                        "download",
                        "manifest_gen_failed",
                        format!(
                            "Could not finalize manifest for {} — model may not register correctly: {}",
                            display, e
                        ),
                    )
                    .with_model(download_mid.0.clone())
                    .with_toast("error", 8000),
                );
            }

            // A part left to another download counts once it has landed here,
            // whoever fetched it; read before the entry's guard is taken.
            let here = download_shared
                .model_registry
                .get_manifest(&download_mid)
                .map(|m| download_shared.parts_landed_here(&m))
                .unwrap_or_default();
            let still_on_the_way: Vec<u32> = left_to_another
                .iter()
                .copied()
                .filter(|index| !here.contains(index))
                .collect();
            if let Some(mut entry) = download_shared
                .models
                .acquisition_progress
                .get_mut(&download_mid)
            {
                settle_finished_download(&mut entry, shard_indices.len(), &still_on_the_way);
            }

            // Load available shards for inference (partial is fine)
            let vram_budget = crate::model::auto_manage::compute_vram_budget(&download_shared);
            crate::model::auto_manage::check_and_load_model(
                &download_shared,
                &crate::types::ModelId(model_id_str.clone()),
                vram_budget,
            )
            .await;

            // Notify dashboard that models have changed
            download_shared.signal_dashboard(crate::daemon::state::DashboardSignal::ModelsChanged);

            // Emit activity event for HF download completion — only for a
            // download that fetched something; the one that has the rest
            // reports its own.
            if !landed.is_empty() {
                download_shared.emit_activity(
                    crate::daemon::state::ActivityEvent::new(
                        "download",
                        "hf_download_complete",
                        format!("HuggingFace download complete: {}", model_id_str),
                    )
                    .with_model(model_id_str.clone())
                    .with_detail_str("huggingface".to_string())
                    .with_toast("success", 8000),
                );
            }

            // Wake auto-manage again to re-evaluate (maybe download more shards)
            download_shared.models.auto_manage_notify.notify_one();

            // Clean up acquisition_progress after a delay so the frontend sees
            // the "complete" state and triggers a re-render before we remove it.
            download_shared.schedule_acquisition_cleanup(download_mid.clone());

            // A vision model's image reader, fetched by its origin (#422) —
            // after the parts, which the model needs first.
            if let Some(ref ntx) = network_tx {
                crate::model::huggingface::vision_encoder::fetch_from_origin(
                    &download_shared,
                    ntx,
                    &download_mid,
                    &repo_id,
                    &filename,
                )
                .await;
            }
        }
    });

    Ok(Json(serde_json::json!({
        "status": "started",
        "model_id": response_model_id,
        "shards": response_shards,
        "peer_fair_share": peer_fair_share,
        "repo_id": fetched["repo_id"],
        "filename": fetched["filename"],
    })))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A request must name exactly one kind of work. The empty case is the
    /// Models tab's Download button as it shipped: `{repo_id, filename}` and
    /// nothing else, refused on every click for four months.
    #[test]
    fn a_download_request_names_exactly_one_kind_of_work() {
        assert!(validate_shard_selection(&[], false, false).is_err());

        assert!(validate_shard_selection(&[0, 1], false, false).is_ok());
        assert!(validate_shard_selection(&[], true, false).is_ok());
        assert!(validate_shard_selection(&[], false, true).is_ok());

        assert!(validate_shard_selection(&[0], true, false).is_err());
        assert!(validate_shard_selection(&[0], false, true).is_err());
        assert!(validate_shard_selection(&[], true, true).is_err());
    }

    /// `all_shards` reaches the handler from the JSON a browser sends, with
    /// the other two left to their defaults.
    #[test]
    fn a_whole_model_request_parses_without_a_shard_list() {
        let body: HfShardDownloadRequest = serde_json::from_str(
            r#"{"repo_id": "a/b-GGUF", "filename": "b-Q4_K_M.gguf", "all_shards": true}"#,
        )
        .unwrap();
        assert!(body.all_shards);
        assert!(body.shards.is_empty() && !body.peer_fair_share);
        assert!(
            validate_shard_selection(&body.shards, body.peer_fair_share, body.all_shards).is_ok()
        );
    }

    /// #393: a part this computer holds — credited here, whole, cut as the
    /// probe cuts the file — is not fetched again. One not on disk, one in
    /// dispute, one cut otherwise and every part of a withheld copy are.
    #[tokio::test(flavor = "current_thread")]
    async fn a_part_already_here_is_not_fetched_again() {
        use crate::types::*;
        const PART: u64 = 1000;
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::config::Config::default();
        config.node.data_dir = temp.path().join("data");
        let db = crate::storage::db::Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = crate::daemon::SharedState::new(
            config,
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        let id = ModelId("held".into());
        let manifest = ModelManifest {
            id: id.clone(),
            name: "Held".into(),
            architecture: ModelArchitecture::Llama,
            num_layers: 4,
            num_params_billions: 0.001,
            quantization: Quantization::Q4KM,
            total_size_bytes: 4 * PART,
            shard_count: 4,
            shards: (0..4)
                .map(|i| ShardInfo {
                    index: i,
                    layer_range: (i, i + 1),
                    size_bytes: PART,
                    hash: [9u8; 32],
                    tensors: vec![],
                })
                .collect(),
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
        let part = |index| ShardId {
            model_id: id.clone(),
            index,
        };
        // Parts 0, 1 and 2 are held whole; part 3 is not on this computer.
        let store = state.shard_store();
        for index in 0..3 {
            let path = store.shard_path(&id, index);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, vec![0u8; PART as usize]).unwrap();
            state
                .model_registry
                .record_shard_holder(part(index), state.identity.node_id().clone());
        }
        // Part 2's bytes are in dispute: a download from the upload settles it.
        state.note_shard_disputed(
            &part(2),
            &crate::error::SwarmError::ShardIntegrity {
                expected: hex::encode([9u8; 32]),
                actual: hex::encode([7u8; 32]),
            },
        );
        let probe: Vec<crate::inference::split::LayerShardLayout> = (0..4)
            .map(|i| crate::inference::split::LayerShardLayout {
                index: i,
                layer_start: i,
                layer_end: i + 1,
                tensors: vec![],
                size_bytes: PART,
            })
            .collect();
        let here = |layouts: &[crate::inference::split::LayerShardLayout]| {
            parts_already_here(&state, &id, layouts, 4 * PART)
                .into_iter()
                .collect::<Vec<_>>()
        };

        assert_eq!(here(&probe), vec![0, 1]);

        // The probe cuts part 1 elsewhere (another part size): it is another
        // part of the file, whatever its index.
        let mut recut = probe.clone();
        recut[1].layer_end = 3;
        assert_eq!(here(&recut), vec![0]);

        // A copy waiting to be replaced keeps nothing.
        state.model_registry.set_model_withheld(&id, true);
        assert!(here(&probe).is_empty());
    }

    /// A part download that left a part to another download does not call the
    /// model complete while that part is still on its way: the entry is one
    /// per model, and here it is the swarm download's, still at 0% (seen live
    /// on a probe, 2026-11-07: "complete, 2 verified" for a download that
    /// fetched nothing).
    #[test]
    fn a_part_left_to_another_download_keeps_the_model_downloading() {
        use crate::model::acquisition::{AcquisitionState, AcquisitionStatus};
        let id = crate::types::ModelId("left-to-another".into());
        let fresh = || {
            AcquisitionStatus::new_downloading(id.clone(), 3, 3 * 4096, "peers", "user", "start")
        };

        let mut entry = fresh();
        settle_finished_download(&mut entry, 2, &[2]);
        assert_eq!(entry.state, AcquisitionState::Downloading);
        assert_eq!(
            entry.verified_shards, 0,
            "nothing verified by this download's say-so"
        );

        let mut entry = fresh();
        settle_finished_download(&mut entry, 2, &[]);
        assert_eq!(entry.state, AcquisitionState::Complete);
        assert_eq!(entry.verified_shards, 2);
    }
}
