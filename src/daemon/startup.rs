//! Daemon startup helpers: rebuild in-memory state from persistent storage.
//!
//! Runs once before subsystems are spawned. Pulls manifests from the DB,
//! scans local shard directories, registers shard holders for this node,
//! restores HF sources, and (if needed) re-downloads missing GGUF headers
//! from HuggingFace. This is the most side-effect-heavy startup phase.

use std::sync::Arc;

use crate::config::Config;
use crate::model::manifest::ModelManifestExt;
use crate::storage::db::Database;
use crate::types::ShardId;

use super::manifest::regenerate_manifest_from_header;
use super::state::{HfSource, SharedState};

/// Rehydrate SharedState from on-disk artifacts: DB-persisted manifests,
/// local shard files, mmproj sentinel shards, HF source sidecars, and any
/// needed HF header downloads.
pub(super) async fn restore_persistent_state(
    shared_state: &Arc<SharedState>,
    config: &Config,
    db: &Database,
) {
    // Restore persisted manifests from the DB and register shard holders.
    // This handles the case where a node restarts with --shards but no --model:
    // the manifest was generated in a previous run and persisted, so we restore
    // it and re-register ourselves as holder of our shard range.
    {
        let node_id = shared_state.identity.node_id().clone();
        if let Ok(manifests) = db.iter_json::<crate::types::ModelManifest>("model_meta") {
            for manifest in manifests {
                let model_id = manifest.id.clone();
                if manifest.verify_hash().is_err() {
                    tracing::warn!(
                        model = %model_id,
                        "Manifest from DB failed hash verification — skipping"
                    );
                    continue;
                }
                if shared_state
                    .model_registry
                    .get_manifest(&model_id)
                    .is_none()
                {
                    shared_state
                        .model_registry
                        .register_manifest(manifest.clone());
                    tracing::info!(
                        model = %model_id,
                        shards = manifest.shard_count,
                        "Restored manifest from DB"
                    );
                }
                let shard_store_reg = shared_state.shard_store();
                for shard_info in &manifest.shards {
                    let in_range = config.inference.claims_shard(shard_info.index);
                    if in_range {
                        let shard_path = shard_store_reg.shard_path(&model_id, shard_info.index);
                        if !shard_path.exists() {
                            // Not a problem, and not worth a warning: this loop
                            // walks every shard of every manifest the node KNOWS
                            // about, and a node is only ever expected to hold
                            // some of them. Not holding a piece another machine
                            // holds is the normal state of a node in a swarm.
                            //
                            // It was logged at WARN, which made it the loudest
                            // line at every startup — a dozen alarming "missing
                            // on disk" warnings about models the user had
                            // deliberately removed, or never had. Noise at WARN
                            // is worse than silence: it is what a real problem
                            // has to be spotted among.
                            //
                            // A shard that IS held but has gone bad is caught
                            // just below by the size check, which quarantines it
                            // so the ordinary acquisition path repairs it.
                            tracing::debug!(
                                model = %model_id,
                                shard = shard_info.index,
                                path = %shard_path.display(),
                                "Shard not held by this node — skipping registration"
                            );
                            continue;
                        }
                        // Existence alone is not enough, and this was the path
                        // that mattered: it is what records us as a HOLDER.
                        // Registering on existence while every loader rejects
                        // the file on size left the node believing it held a
                        // shard it could not serve — so nothing ever
                        // re-downloaded it, and peers could still be routed to
                        // us for it. An external report tracked exactly that for
                        // 16 releases. Quarantine frees the name so the ordinary
                        // acquisition path repairs it.
                        if crate::model::shard::quarantine_shard_if_size_mismatch(
                            &shard_path,
                            shard_info.size_bytes,
                        )
                        .is_some()
                        {
                            continue;
                        }
                        let shard_id = crate::types::ShardId {
                            model_id: model_id.clone(),
                            index: shard_info.index,
                        };
                        shared_state
                            .model_registry
                            .record_shard_holder(shard_id, node_id.clone());
                    }
                }
                // Load GGUF metadata for the model if we have a source path
                if !shared_state.gguf_meta.contains_key(&model_id) {
                    let shard_store_tmp = shared_state.shard_store();
                    let model_dir = shard_store_tmp.model_dir(&model_id);
                    let source_path_file = model_dir.join("source_path");
                    if let Ok(path_str) = std::fs::read_to_string(&source_path_file) {
                        let path = std::path::PathBuf::from(path_str.trim());
                        // SEC: Containment check — source_path must be within data directory.
                        // If canonicalize fails (path doesn't exist), skip entirely — never
                        // fall back to the raw path which could contain ".." traversal.
                        let canonical = match path.canonicalize() {
                            Ok(c) => c,
                            Err(e) => {
                                tracing::warn!(
                                    model = %model_id,
                                    path = %path.display(),
                                    error = %e,
                                    "source_path canonicalize failed — skipping"
                                );
                                continue;
                            }
                        };
                        let data_models = shard_store_tmp.models_dir();
                        if !canonical.starts_with(&data_models) {
                            tracing::warn!(
                                model = %model_id,
                                path = %path.display(),
                                "source_path outside data directory — ignoring"
                            );
                        } else if let Ok(meta) =
                            crate::inference::split::GgufTensorMeta::from_gguf_file(&path)
                        {
                            tracing::info!(
                                model = %model_id,
                                layers = meta.block_count,
                                "Loaded GGUF metadata from source path"
                            );
                            shared_state.gguf_meta.insert(model_id.clone(), meta);
                        }
                    }
                }
            }
        }
    }

    // Pre-pass: regenerate any missing manifests from GGUF headers + shard files.
    // load_all_local() requires a manifest to exist (security check), so we must
    // create one first if gguf_header.bin + shard files are present.
    let shard_store = shared_state.shard_store();
    {
        let models_dir = shard_store.models_dir();
        if models_dir.exists() {
            if let Ok(entries) = std::fs::read_dir(&models_dir) {
                for entry in entries.flatten() {
                    let model_dir = entry.path();
                    if !model_dir.is_dir() {
                        continue;
                    }
                    let manifest_path = model_dir.join(crate::model::shard::MANIFEST_FILENAME);
                    let header_path = model_dir.join(crate::model::shard::HEADER_FILENAME);
                    if !header_path.exists() {
                        let _ = crate::inference::split::ensure_gguf_header(&model_dir);
                    }
                    if !manifest_path.exists() && header_path.exists() {
                        let model_id_str = model_dir
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("")
                            .to_string();
                        let model_id = crate::types::ModelId(model_id_str);
                        if let Ok(meta) =
                            crate::inference::split::GgufTensorMeta::from_gguf_file(&header_path)
                        {
                            tracing::info!(
                                model = %model_id,
                                "Regenerating missing manifest from GGUF header"
                            );
                            if regenerate_manifest_from_header(&model_id, &model_dir, &meta)
                                .is_some()
                            {
                                shared_state.gguf_meta.insert(model_id, meta);
                            }
                        }
                    }
                }
            }
        }
    }

    // Clean up leftover .tmp files from interrupted downloads
    shard_store.cleanup_tmp_files();

    // Scan local shards and register them + their manifests
    match shard_store.load_all_local() {
        Ok(shards) => {
            let mut registered_manifests = std::collections::HashSet::new();
            let mut model_shard_counts: std::collections::HashMap<crate::types::ModelId, u32> =
                std::collections::HashMap::new();
            // Folders named as a backup copy (`<model>.FULLBACKUP`, `.old`),
            // by the bytes their parts take.
            let mut backup_copies: std::collections::BTreeMap<String, u64> =
                std::collections::BTreeMap::new();

            // The held models' headers, parsed side by side: the loop below
            // reads each, and so does the pass that registers the models.
            let headers: Vec<_> = shards
                .iter()
                .map(|(model_id, _)| model_id)
                .filter(|id| !crate::model::manifest::is_backup_artifact_id(&id.0))
                .collect::<std::collections::HashSet<_>>()
                .into_iter()
                .map(|id| {
                    shard_store
                        .model_dir(id)
                        .join(crate::model::shard::HEADER_FILENAME)
                })
                .collect();
            crate::inference::split::HeaderCache::of_this_process().read_ahead(&headers);
            let mut to_store = Vec::new();

            for (model_id, shard_info) in &shards {
                // Left alone whole: not registered, its parts not claimed, no
                // file in it written. The manifest alone was skipped until
                // 2026-12-22, and its parts were claimed all the same (#679).
                // Never adopted under the model's real name either — it is
                // somebody's backup, and prune deletes parts it may give back.
                if crate::model::manifest::is_backup_artifact_id(&model_id.0) {
                    *backup_copies.entry(model_id.0.clone()).or_default() += shard_info.size_bytes;
                    continue;
                }
                // `inference.shard_range` says which shard indices this node
                // claims. It was applied ONLY to the manifests restored from the
                // database a few hundred lines above, and not here — where a
                // node registers what it actually found on disk.
                //
                // So on any machine that has the files, the setting did nothing:
                // it registered every shard, announced every shard, and kept
                // serving the whole model. No error, no warning, and the config
                // key parsed fine, so the only way to notice was to look at the
                // registry and find four shards claimed after asking for two —
                // which is how this was found (2026-08-09).
                //
                // That matters most for the thing the setting exists to do:
                // deliberately splitting one model across two machines. Anyone
                // setting it up had it silently not happen.
                if !config.inference.claims_shard(shard_info.index) {
                    tracing::debug!(
                        model = %model_id,
                        shard = shard_info.index,
                        "Not claiming shard — outside inference.shard_range"
                    );
                    continue;
                }
                if registered_manifests.insert(model_id.clone()) {
                    let model_dir = shard_store.model_dir(model_id);

                    // Materialise the header (extracting it from shard_000 if
                    // that is all we have), then let `gguf_meta_for` learn the
                    // geometry from it — the one place that does, so this and
                    // the runtime shard-landing path cannot disagree.
                    if let Ok(()) = crate::inference::split::ensure_gguf_header(&model_dir) {
                        let _ = shared_state.gguf_meta_for(model_id);
                    }

                    let manifest_loaded = if let Ok(manifest) =
                        crate::types::ModelManifest::load_from_dir(&model_dir)
                    {
                        // A manifest states its own model id, but shard scanning
                        // and manifest regeneration both key off the directory
                        // name. Nothing reconciled the two, so copying a model
                        // directory — `<model>.FULLBACKUP`, `<model>.old` —
                        // produced a model the swarm was told about under a name
                        // that resolves to nothing: peers record shard holders
                        // for it, replica counts double, and no one can ever
                        // acquire it because the identity is local invention
                        // rather than anything upstream.
                        //
                        // A model's identity has to come from the model, not from
                        // whatever a directory happens to be called. Mismatches
                        // are skipped rather than renamed: the copy is almost
                        // always a deliberate local backup, and silently
                        // adopting it under the real id would let a stale copy
                        // race the live one.
                        if manifest.id.0 != model_id.0 {
                            tracing::warn!(
                                dir = %model_id,
                                manifest_id = %manifest.id,
                                "Skipping model: directory name does not match the \
                                 manifest's own id. Rename the directory to match \
                                 if this is a real model; a copy kept as a backup \
                                 is being ignored on purpose."
                            );
                            false
                        } else if manifest.verify_hash().is_ok() {
                            // Deliberately does NOT rewrite `publisher` to this
                            // node. That claim existed only to earn broadcast
                            // rights, and broadcasting is now driven by what we
                            // HOLD (`ModelRegistry::manifests_to_gossip`), so the
                            // rewrite bought nothing and cost a great deal: every
                            // holder claimed the same model, `register_manifest`
                            // overwrites unconditionally, so holders erased each
                            // other's claim until none of them broadcast at all.
                            // It also changed `manifest_hash` on every restart,
                            // making an unchanged model look changed to every
                            // peer — 81 registrations under 50 publishers for one
                            // model on a 5-node swarm. `publisher` now means what
                            // it says: who published it.
                            shared_state
                                .model_registry
                                .register_manifest(manifest.clone());
                            tracing::info!(
                                model = %model_id,
                                shards = manifest.shard_count,
                                "Registered manifest from local shard directory"
                            );
                            to_store.push(manifest);
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };

                    // Regenerate manifest if missing/invalid and GGUF header available
                    if !manifest_loaded {
                        if let Some(meta) = shared_state.gguf_meta_for(model_id) {
                            tracing::info!(
                                model = %model_id,
                                "Regenerating manifest from GGUF header + shard files"
                            );
                            if let Some(manifest) =
                                regenerate_manifest_from_header(model_id, &model_dir, &meta)
                            {
                                shared_state
                                    .model_registry
                                    .register_manifest(manifest.clone());
                                to_store.push(manifest);
                            }
                        }
                    }

                    // Prompt privacy's embedder is loaded when a request first
                    // asks (`local_embedder::local_embedder_for`), not here: a
                    // model fetched after startup never had one (#316).
                }

                let shard_id = ShardId {
                    model_id: model_id.clone(),
                    index: shard_info.index,
                };
                let node_id = shared_state.identity.node_id().clone();
                shared_state
                    .model_registry
                    .record_shard_holder(shard_id, node_id);
                *model_shard_counts.entry(model_id.clone()).or_insert(0) += 1;
            }

            if let Err(e) = shared_state
                .model_registry
                .persist_manifests(&shared_state.db, &to_store)
            {
                tracing::warn!(error = %e, "Failed to persist the held models' manifests to DB");
            }

            // Said to the owner, who can rename or delete it: its bytes count
            // against the room this computer has for models all the same.
            for (folder, bytes) in &backup_copies {
                let size = format!("{:.1} GB", *bytes as f64 / 1e9);
                tracing::warn!(
                    dir = %folder,
                    %size,
                    "Skipping model: name looks like a local backup copy \
                     (`.FULLBACKUP`, `.old`, …), not a real model. Rename \
                     to the real model id if this is genuine."
                );
                shared_state.emit_activity(
                    crate::daemon::state::ActivityEvent::new(
                        "model",
                        "backup_copy_not_used",
                        format!(
                            "The model folder {folder} ({size}) is named as a backup copy, so it \
                             is not used or shared. To use it, rename it to the model's own name \
                             and restart SwarmLLM. To free the space, delete it."
                        ),
                    )
                    .with_model(folder.clone())
                    .with_detail_str(size),
                );
            }

            // Emit startup activity events so the dashboard shows them
            for (mid, count) in &model_shard_counts {
                let name = shared_state
                    .model_registry
                    .get_manifest(mid)
                    .map(|m| m.name.clone())
                    .unwrap_or_else(|| mid.0.clone());
                shared_state.emit_activity(
                    crate::daemon::state::ActivityEvent::new(
                        "model",
                        "shards_loaded",
                        format!(
                            "Loaded {} part{} for {}",
                            count,
                            if *count == 1 { "" } else { "s" },
                            name
                        ),
                    )
                    .with_model(mid.0.clone()),
                );
            }
        }
        Err(e) => {
            tracing::warn!(error = %e, "Failed to scan local shards");
        }
    }

    // Register local mmproj files as sentinel shards.
    {
        let models_dir = shard_store.models_dir();
        if models_dir.is_dir() {
            if let Ok(entries) = std::fs::read_dir(&models_dir) {
                let node_id = shared_state.identity.node_id().clone();
                for entry in entries.flatten() {
                    if !entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                        continue;
                    }
                    let mmproj_path = entry.path().join(crate::model::shard::MMPROJ_FILENAME);
                    let model_id_str = entry.file_name().to_string_lossy().to_string();
                    if mmproj_path.exists()
                        && !crate::model::manifest::is_backup_artifact_id(&model_id_str)
                        && crate::inference::vision::file_is_a_reader_this_build_loads(&mmproj_path)
                    {
                        let model_id = crate::types::ModelId(model_id_str.clone());
                        let mmproj_sid = ShardId::mmproj_for(model_id);
                        shared_state
                            .model_registry
                            .record_shard_holder(mmproj_sid, node_id.clone());
                        tracing::info!(
                            model = %model_id_str,
                            "Registered local mmproj.gguf as vision encoder shard"
                        );
                    }
                }
            }
        }
    }

    // Discover HF sources from hf_source.json files alongside manifests.
    // Models always originate from HuggingFace, so this ensures the source
    // is known even after a DB wipe or fresh node with pre-seeded shards.
    {
        let models_dir = shard_store.models_dir();
        if models_dir.is_dir() {
            if let Ok(entries) = std::fs::read_dir(&models_dir) {
                for entry in entries.flatten() {
                    if !entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                        continue;
                    }
                    let model_id_str = entry.file_name().to_string_lossy().to_string();
                    let mid = crate::types::ModelId(model_id_str.clone());
                    if shared_state.models.hf_sources.contains_key(&mid) {
                        continue;
                    }
                    let hf_path = entry.path().join(crate::model::shard::HF_SOURCE_FILENAME);
                    if hf_path.exists() {
                        if let Ok(data) = std::fs::read_to_string(&hf_path) {
                            if let Ok(source) = serde_json::from_str::<HfSource>(&data) {
                                tracing::info!(
                                    model = %model_id_str,
                                    repo = %source.repo_id,
                                    file = %source.filename,
                                    "Loaded HF source from disk"
                                );
                                // A claim like any other: which upload this
                                // node uses is chosen among all of them
                                // (`model::canonical`).
                                shared_state.note_origin_claim(&mid, source.clone());
                            }
                        }
                    }
                }
            }
        }
    }

    // Auto-download missing GGUF headers from HuggingFace.
    // If a model directory has shard files but no gguf_header.bin (and no shard_000
    // to extract it from), try to download the header using hf_source.json.
    {
        let models_dir = shard_store.models_dir();
        if models_dir.is_dir() {
            if let Ok(entries) = std::fs::read_dir(&models_dir) {
                for entry in entries.flatten() {
                    if !entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                        continue;
                    }
                    let model_dir = entry.path();
                    let header_path = model_dir.join(crate::model::shard::HEADER_FILENAME);
                    if header_path.exists() {
                        continue;
                    }
                    let has_shards = model_dir.join("shard_000.bin").exists()
                        || model_dir.join("shard_001.bin").exists();
                    if !has_shards {
                        continue;
                    }
                    if model_dir.join("shard_000.bin").exists()
                        && crate::inference::split::ensure_gguf_header(&model_dir).is_ok()
                    {
                        continue;
                    }
                    let model_id_str = entry.file_name().to_string_lossy().to_string();
                    let mid = crate::types::ModelId(model_id_str.clone());
                    if !shared_state.models.hf_sources.contains_key(&mid) {
                        continue;
                    }
                    tracing::info!(
                        model = %model_id_str,
                        "Downloading GGUF header from HuggingFace (no local shard_000)"
                    );
                    // Only from the upload this node's parts are
                    // (`fetch_model_header`): a header from another upload
                    // would describe other bytes.
                    match shared_state.fetch_model_header(&mid).await {
                        Ok((hp, _)) => {
                            tracing::info!(
                                model = %model_id_str,
                                path = %hp.display(),
                                "Downloaded GGUF header from HuggingFace"
                            );
                            if let Ok(meta) =
                                crate::inference::split::GgufTensorMeta::from_gguf_file(&hp)
                            {
                                shared_state.gguf_meta.insert(mid.clone(), meta.clone());
                                let manifest_path =
                                    model_dir.join(crate::model::shard::MANIFEST_FILENAME);
                                if !manifest_path.exists() {
                                    regenerate_manifest_from_header(&mid, &model_dir, &meta);
                                }
                            }
                        }
                        Err(e) => {
                            tracing::warn!(
                                model = %model_id_str,
                                error = %e,
                                "Could not fetch this model's GGUF header from HuggingFace"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::daemon::state::swarm_use::PARTS_TO_USE_THE_SWARM;
    use crate::types::{ModelArchitecture, ModelId, ModelManifest, Quantization, ShardInfo};

    /// A model folder as a node leaves one: its manifest, and `parts` parts of
    /// four bytes each. The manifest's hash is left for the scan to compute.
    fn folder_with_parts(data_dir: &std::path::Path, name: &str, parts: u32) {
        let dir = crate::model::shard::model_dir(data_dir, name);
        std::fs::create_dir_all(&dir).unwrap();
        let manifest = ModelManifest {
            id: ModelId(name.into()),
            name: name.into(),
            architecture: ModelArchitecture::Llama,
            num_layers: parts,
            num_params_billions: 0.001,
            quantization: Quantization::Q4KM,
            total_size_bytes: u64::from(parts) * 4,
            shard_count: parts,
            shards: (0..parts)
                .map(|index| ShardInfo {
                    index,
                    hash: [index as u8 + 1; 32],
                    size_bytes: 4,
                    layer_range: (index, index + 1),
                    tensors: Vec::new(),
                })
                .collect(),
            tokenizer_hash: [0; 32],
            manifest_hash: [0; 32],
            publisher: crate::types::NodeId([7; 32]),
            publish_date: chrono::Utc::now(),
            license: String::new(),
            mmproj: None,
            context_length: None,
            header: None,
        };
        manifest.save_to_dir(&dir).unwrap();
        for index in 0..parts {
            std::fs::write(dir.join(format!("shard_{index:03}.bin")), b"part").unwrap();
        }
    }

    /// **A folder named as a backup copy is left alone whole** (#679). Its
    /// manifest was skipped and its parts were claimed all the same: a computer
    /// with nine such parts told the swarm of them for a minute at every start,
    /// and counted them as parts it shares, while every peer read none and
    /// refused its requests. Its owner was told "Loaded 9 parts".
    #[tokio::test]
    async fn a_backup_copys_parts_are_not_claimed_and_its_owner_is_told() {
        let temp = tempfile::tempdir().unwrap();
        let mut config = Config::default();
        config.node.data_dir = temp.path().to_path_buf();
        let backup = "meta-llama-3.1-8b-instruct-q4-k-m.FULLBACKUP";
        folder_with_parts(temp.path(), backup, 9);
        folder_with_parts(temp.path(), "real-model-q4-k-m", 1);

        let db = Database::open(temp.path()).unwrap();
        let (state, _, _) = SharedState::new(
            config.clone(),
            crate::identity::Identity::generate(),
            db.clone(),
            Arc::new(tokio::sync::Mutex::new(
                crate::inference::executor::ModelExecutor::new(),
            )),
            None,
        );
        restore_persistent_state(&state, &config, &db).await;

        let me = state.identity.node_id();
        let claimed: Vec<String> = state
            .model_registry
            .shards_for_node(me)
            .into_iter()
            .map(|part| part.model_id.0)
            .collect();
        assert_eq!(
            claimed,
            vec!["real-model-q4-k-m".to_string()],
            "the real model beside it is claimed, the control; the copy is not"
        );
        assert_eq!(
            state.parts_short_of_using_the_swarm(),
            PARTS_TO_USE_THE_SWARM - 1,
            "parts no peer credits do not count as shared"
        );

        let events = state.events.activity_history.lock();
        let about_the_copy: Vec<_> = events
            .iter()
            .filter(|e| e.model_id.as_deref() == Some(backup))
            .collect();
        assert_eq!(about_the_copy.len(), 1, "said once, for the folder");
        assert_eq!(about_the_copy[0].kind, "backup_copy_not_used");
        drop(events);

        // Somebody's backup: every file is as they left it.
        let dir = crate::model::shard::model_dir(temp.path(), backup);
        for index in 0..9 {
            let part = dir.join(format!("shard_{index:03}.bin"));
            assert_eq!(std::fs::read(part).unwrap(), b"part");
        }
    }

    /// The registry's own net, for a path that does not ask first: no computer
    /// is credited with a part of a copied folder, whoever says so.
    #[test]
    fn no_computer_is_credited_with_a_backup_copys_part() {
        let registry = crate::model::registry::ModelRegistry::new();
        let part = |model: &str| ShardId {
            model_id: ModelId(model.into()),
            index: 0,
        };
        let peer = crate::types::NodeId([9; 32]);
        assert!(registry.record_shard_holder(part("m"), peer.clone()));
        assert!(!registry.record_shard_holder(part("m.old"), peer.clone()));
        assert_eq!(registry.shards_for_node(&peer), vec![part("m")]);
    }
}
