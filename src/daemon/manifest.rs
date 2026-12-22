use std::sync::Arc;

use crate::model::manifest::ModelManifestExt;

use super::helpers::map_gguf_architecture;
use super::state::{LoadedModelInfo, SharedState};

/// Generate a ModelManifest for a locally loaded GGUF file and register it.
///
/// This solves the "bootstrap deadlock" — without a manifest, peers can't discover
/// or request the model. By generating a manifest from the loaded GGUF at startup,
/// we can broadcast it to the network so other nodes can acquire shards.
pub fn generate_and_register_local_manifest(
    shared_state: &Arc<SharedState>,
    info: &LoadedModelInfo,
    model_path: &std::path::Path,
) {
    // Filesystem-safe slug for the model ID. This is the id that gets
    // registered, persisted and gossiped, so it MUST come from the shared
    // helper — every surface that resolves a display name, builds this model's
    // directory path, or announces that we host it derives the same string
    // there. This site used to carry its own copy of the algorithm (#310).
    let model_id = crate::types::ModelId(crate::types::slugify_model_name(&info.name));

    // Check if we already have a manifest for this model (e.g. persisted from a previous run).
    // Even if the manifest exists, we must still register ourselves as shard holders.
    if let Some(existing) = shared_state.model_registry.get_manifest(&model_id) {
        tracing::debug!(model = %model_id, "Manifest already registered, registering shard holders");
        let node_id = shared_state.identity.node_id().clone();
        for shard_info in &existing.shards {
            // Fourth site to ask this question, and the copies had already
            // drifted — two applied the range, two did not. One predicate now.
            if shared_state.config.inference.claims_shard(shard_info.index) {
                let shard_id = crate::types::ShardId {
                    model_id: model_id.clone(),
                    index: shard_info.index,
                };
                shared_state
                    .model_registry
                    .record_shard_holder(shard_id, node_id.clone());
            }
        }
        // Also load GGUF metadata if not already cached
        if !shared_state.gguf_meta.contains_key(&model_id) {
            let path = std::path::Path::new(model_path);
            if let Ok(meta) = crate::inference::split::GgufTensorMeta::from_gguf_file(path) {
                shared_state.gguf_meta.insert(model_id.clone(), meta);
            }
        }
        return;
    }

    let path = std::path::Path::new(model_path);
    if !path.exists() {
        tracing::warn!(path = %model_path.display(), "Model file not found, cannot generate manifest");
        return;
    }

    let file_size = std::fs::metadata(path)
        .map(|m| m.len())
        .unwrap_or(info.size_bytes);

    // Split model into shards for torrent-style distribution.
    // Cut at the upload's own size (`model::canonical`, #151): a node that
    // cut its own way would hold parts no other node has.
    let shard_size: u64 = crate::model::canonical::canonical_shard_size_bytes();
    let node_id = shared_state.identity.node_id().clone();

    // Extract model metadata from GGUF header (num_layers, architecture, etc.)
    // and compute layer-aligned shard layouts. The layout count determines shard_count
    // (NOT file_size / shard_size, which can differ from the actual layout count).
    let (num_layers, architecture, shard_count, shards, context_length) =
        match crate::inference::split::GgufTensorMeta::from_gguf_file(path) {
            Ok(meta) => {
                let num_layers = meta.block_count as u32;
                // Estimate shard count from file size for layout computation
                let estimated_count = file_size.div_ceil(shard_size).max(1) as u32;
                let layouts =
                    crate::inference::split::compute_layer_shard_layouts(&meta, estimated_count);
                let actual_shard_count = layouts.len() as u32;
                tracing::info!(
                    model = %model_id,
                    num_layers,
                    embedding_length = meta.embedding_length,
                    shard_count = actual_shard_count,
                    "Extracted GGUF metadata for manifest"
                );

                // Build shard infos from layouts (handles hashing, tensor entries, layer ranges)
                let model_dir = shared_state.model_dir(&model_id.0);
                let shards =
                    crate::model::manifest::build_shard_infos_from_layouts(&model_dir, &layouts);

                // Read before the metadata moves into the cache below.
                let context_length = crate::model::manifest::declared_context(&meta);
                // Store the metadata for later use in layer range computation
                shared_state.gguf_meta.insert(model_id.clone(), meta);
                // Map GGUF general.architecture string to our ModelArchitecture enum
                let arch = map_gguf_architecture(path);
                (num_layers, arch, actual_shard_count, shards, context_length)
            }
            Err(e) => {
                tracing::warn!(error = %e, "Failed to extract GGUF metadata, using defaults");
                let shard_count = file_size.div_ceil(shard_size).max(1) as u32;
                let shards = vec![];
                (
                    0u32,
                    crate::types::ModelArchitecture::Llama,
                    shard_count,
                    shards,
                    None,
                )
            }
        };

    let manifest = crate::model::manifest::build_manifest_from_gguf(
        crate::model::manifest::ManifestFromGguf {
            id: model_id.clone(),
            name: info.name.clone(),
            architecture,
            num_layers,
            total_size_bytes: file_size,
            shard_count,
            shards,
            publisher: node_id.clone(),
            context_length,
        },
    );

    // Store the source GGUF path so the shard server can read byte ranges from it.
    // We write a small metadata file alongside the manifest.
    let shard_store = shared_state.shard_store();
    let model_dir = shard_store.model_dir(&model_id);
    let _ = std::fs::create_dir_all(&model_dir);

    // Write a source_path file so the shard server knows where the original GGUF lives
    if let Ok(canonical) = path.canonicalize() {
        let source_path_file = model_dir.join("source_path");
        if let Err(e) = std::fs::write(&source_path_file, canonical.to_string_lossy().as_bytes()) {
            tracing::warn!(error = %e, "Failed to write source_path file");
        }
    }

    // Save GGUF header for shard-only operation.
    // This allows nodes without the full model file to use ShardReader.
    let header_path = model_dir.join(crate::model::shard::HEADER_FILENAME);
    if !header_path.exists() {
        if let Err(e) = crate::inference::split::save_gguf_header(path, &header_path) {
            tracing::warn!(error = %e, "Failed to save GGUF header (shard-only mode won't work)");
        }
    }

    // Save manifest to disk
    if let Err(e) = manifest.save_to_dir(&model_dir) {
        tracing::warn!(error = %e, "Failed to save generated manifest");
        return;
    }

    // If shards live in a differently-named directory (e.g. from HF download),
    // also save manifest + header there so shard scanning finds them.
    let shard0_in_model_dir = model_dir.join("shard_000.bin");
    if !shard0_in_model_dir.exists() {
        // Shards might be in a different directory — scan for them
        let models_dir = shard_store.models_dir();
        if let Ok(entries) = std::fs::read_dir(&models_dir) {
            for entry in entries.flatten() {
                let dir = entry.path();
                if dir.is_dir() && dir != model_dir && dir.join("shard_000.bin").exists() {
                    // Verify this directory is for the SAME model by checking if the
                    // directory name contains the model slug (prevent cross-model contamination)
                    let dir_name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    let model_slug = model_dir.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if !dir_name.is_empty() && !model_slug.is_empty() {
                        // Only match if the directory names share a significant common prefix
                        // (e.g. "tinyllama-1.1b-chat-v1.0" matches "tinyllama-1.1b-chat-v1.0.q4-k-m")
                        let shorter = model_slug.len().min(dir_name.len()).min(20);
                        if model_slug[..shorter] != dir_name[..shorter] {
                            continue; // Different model — skip to prevent cross-contamination
                        }
                    }
                    if !dir.join(crate::model::shard::MANIFEST_FILENAME).exists() {
                        if let Err(e) = manifest.save_to_dir(&dir) {
                            tracing::warn!(error = %e, path = %dir.display(), "Failed to save manifest to shard dir");
                        } else {
                            tracing::info!(
                                model = %model_id,
                                shard_dir = %dir.display(),
                                "Also saved manifest to shard directory"
                            );
                        }
                    }
                    let alt_header = dir.join(crate::model::shard::HEADER_FILENAME);
                    if !alt_header.exists() {
                        if let Err(e) = crate::inference::split::save_gguf_header(path, &alt_header)
                        {
                            tracing::warn!(error = %e, "Failed to save GGUF header to shard dir");
                        }
                    }
                }
            }
        }
    }

    // Register in model_registry
    shared_state
        .model_registry
        .register_manifest(manifest.clone());

    // Register ourselves as holder of our shards.
    // If --shards range is set, only claim those indices; otherwise claim all.
    // Only register shards that actually exist on disk.
    let shard_range = shared_state.config.inference.shard_range;
    let shard_store_check = shared_state.shard_store();
    for shard_info in &manifest.shards {
        // Fifth site. See `InferenceConfig::claims_shard` for why they are all
        // routed through one predicate now.
        if !shared_state.config.inference.claims_shard(shard_info.index) {
            continue;
        }
        // Verify file exists on disk before registering
        let shard_path = shard_store_check.shard_path(&model_id, shard_info.index);
        if !shard_path.exists() {
            // Same reasoning as the sibling check in `daemon::startup` — a node
            // is only ever expected to hold some of a model's shards, so this
            // is the normal case and not a warning.
            tracing::debug!(
                model = %model_id,
                shard = shard_info.index,
                "Shard not held by this node — skipping registration"
            );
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
    if let Some((s, e)) = shard_range {
        tracing::info!(
            model = %model_id,
            shard_start = s,
            shard_end = e,
            "Registered as holder of shard range only"
        );
    }

    // Persist to DB
    if let Err(e) = shared_state
        .model_registry
        .persist_manifest(&shared_state.db, &manifest)
    {
        tracing::warn!(error = %e, "Failed to persist manifest to DB");
    }

    tracing::info!(
        model = %model_id,
        size = file_size,
        shards = shard_count,
        "Generated and registered multi-shard manifest for local model"
    );
}

/// Regenerate a manifest from GGUF header metadata and on-disk shard files.
/// Used when manifest.json is missing but gguf_header.bin + shards exist.
pub(super) fn regenerate_manifest_from_header(
    model_id: &crate::types::ModelId,
    model_dir: &std::path::Path,
    meta: &crate::inference::split::GgufTensorMeta,
) -> Option<crate::types::ModelManifest> {
    let shard_size = crate::model::canonical::canonical_shard_size_bytes();

    // Compute total GGUF file size from tensor metadata (header + all tensor data).
    // This is the REAL total, even when we only have a subset of shards locally.
    let total_size = {
        let max_end = meta
            .tensors
            .values()
            .map(|loc| {
                meta.tensor_data_offset
                    .saturating_add(loc.offset)
                    .saturating_add(loc.size)
            })
            .max()
            .unwrap_or(meta.tensor_data_offset);
        // Round up to alignment (GGUF tensors are 32-byte aligned)
        (max_end.saturating_add(31)) & !31
    };

    // Check if this is actually a single full GGUF file stored as shard_000.bin
    // (not a real byte-range shard). If shard_000 exists and its size >= total_size,
    // treat as a 1-shard model.
    let shard0_path = model_dir.join("shard_000.bin");
    let is_single_full_gguf = shard0_path.exists()
        && !model_dir.join("shard_001.bin").exists()
        && shard0_path
            .metadata()
            .map(|m| m.len() >= total_size.saturating_sub(4096))
            .unwrap_or(false);

    let (shard_count, shards) = if is_single_full_gguf {
        // Single full GGUF — 1 shard containing all layers
        let file_size = shard0_path.metadata().map(|m| m.len()).unwrap_or(0);
        let hash: crate::types::Blake3Hash =
            crate::model::shard::hash_file_blake3(&shard0_path).unwrap_or([0u8; 32]);
        let shard_info = crate::types::ShardInfo {
            index: 0,
            layer_range: (0, meta.block_count as u32),
            size_bytes: file_size,
            hash,
            tensors: Vec::new(),
        };
        (1u32, vec![shard_info])
    } else {
        let estimated_count = total_size.div_ceil(shard_size).max(1) as u32;
        let layouts = crate::inference::split::compute_layer_shard_layouts(meta, estimated_count);
        let sc = layouts.len() as u32;
        let sh = crate::model::manifest::build_shard_infos_from_layouts(model_dir, &layouts);
        (sc, sh)
    };

    let model_name = meta
        .model_name
        .clone()
        .unwrap_or_else(|| model_id.0.clone());

    // Map GGUF architecture string to our ModelArchitecture enum
    let architecture = crate::model::manifest::gguf_arch_to_model_architecture(&meta.architecture);

    let manifest = crate::model::manifest::build_manifest_from_gguf(
        crate::model::manifest::ManifestFromGguf {
            id: model_id.clone(),
            name: model_name,
            architecture,
            num_layers: meta.block_count as u32,
            total_size_bytes: total_size,
            shard_count,
            shards,
            publisher: crate::types::NodeId([0u8; 32]),
            context_length: crate::model::manifest::declared_context(meta),
        },
    );

    // Save to disk
    if let Err(e) = manifest.save_to_dir(model_dir) {
        tracing::warn!(model = %model_id, error = %e, "Failed to save regenerated manifest");
    } else {
        tracing::info!(
            model = %model_id,
            shard_count,
            num_layers = meta.block_count,
            "Regenerated and saved manifest with accurate layer ranges"
        );
    }

    Some(manifest)
}

/// Part 0 of `model_id` is about to be deleted here: first keep what the parts
/// that stay are read with and it carries (`GgufTensorMeta::side_files_for` —
/// a last part's tied output head, the RoPE factors), cut out of it rather
/// than fetched again from HuggingFace. Blocking: it copies up to a gigabyte.
///
/// Cut here and not at every start, beside a part 0 that stays: nothing reads
/// a side file while part 0 is here, and one laptop held 1.6 GB of them over
/// three models (2026-12-22, #673). What could not be cut is fetched by the
/// next load (`SharedState::side_files_asked_for`).
pub(crate) fn keep_what_part_0_carries(state: &SharedState, model_id: &crate::types::ModelId) {
    let Some(manifest) = state.model_registry.get_manifest(model_id) else {
        return;
    };
    let mut staying = state
        .model_registry
        .local_shard_indices_in(&manifest, state.identity.node_id());
    staying.retain(|&index| index != 0);
    let held = crate::inference::split::HeldParts::of(&manifest, &staying);
    // Cloned out: the geometry map's guard must not be held across file I/O.
    let Some(meta) = state.gguf_meta_for(model_id).map(|m| m.clone()) else {
        return;
    };
    let model_dir = state.model_dir(&model_id.0);
    let part_0 = model_dir.join(crate::model::shard::shard_filename(0));
    if meta.side_files_for(held).is_empty() || !part_0.exists() {
        return;
    }
    // Part 0's own tensor table: the manifest's, or rebuilt from the header and
    // checked against the published sizes when the manifest carries none.
    let table = manifest
        .shards
        .iter()
        .find(|s| s.index == 0)
        .map(|s| s.tensors.clone())
        .filter(|t| !t.is_empty())
        .or_else(|| {
            let part = [(0, part_0.clone())];
            super::shard_loader::derive_tensor_entries(&model_dir, &manifest, &part)
                .and_then(|mut v| (!v.is_empty()).then(|| v.remove(0)))
        })
        .unwrap_or_default();
    if let Err(e) = extract_sidecar_tensors(&part_0, &table, &model_dir, &meta, held) {
        tracing::warn!(
            model = %model_id,
            error = %e,
            "Could not keep what this model's other parts read of its first part — fetched again when they load"
        );
    }
}

/// Cut the side files the parts `held` are read with
/// (`GgufTensorMeta::side_files_for`: the tied output head, the RoPE frequency
/// factors) out of a local `shard_000.bin`, for the loads after it is gone.
///
/// Skips a sidecar already on disk. **The tensor is found through shard 0's OWN
/// tensor table** (`shard0_entries`, from the manifest), never at its GGUF
/// offset: a shard file is PACKED tensor data (what `ShardReader` maps), so on
/// llama-3.2-3b `rope_freqs.weight` sits at shard offset 0 while its GGUF offset
/// is 7,837,984. This function's predecessor assumed "shard_000 preserves the
/// header" and read the GGUF offset, which on a packed shard writes garbage — for
/// the tied head, harmlessly only because a node holding shard 0 never reads
/// the sidecar (2026-09-27). A tensor absent from the table, or whose size
/// disagrees with the header, is refused rather than guessed at.
///
/// **The copy is streamed, and its size is checked only against the bytes
/// present**: the header's figure must agree with shard 0's own table and lie
/// inside `shard_000.bin`, and nothing is allocated by it. A fixed 512 MB cap
/// stood here until 2026-12-14 and refused every Gemma-sized tied head (Gemma 4
/// 12B's is 825,753,600 bytes; Gemma 3 27B's ~1.1 GB), so a node that later lost
/// shard 0 could not finish such a model's last segment. The file lands through
/// a `.tmp` sibling, synced before its rename, so a crash mid-copy never leaves
/// a short sidecar that the `exists()` check above would keep for good.
/// Prior art: llama.cpp's `gguf-split` (`copy_file_to_file`) sizes one buffer to
/// the whole tensor and caps nothing, trusting its own input; its TODO asks for
/// `copy_file_range`, which `std::io::copy` over `Take<File>` → `File` already
/// uses on Linux.
fn extract_sidecar_tensors(
    shard0_path: &std::path::Path,
    shard0_entries: &[crate::types::ShardTensorEntry],
    model_dir: &std::path::Path,
    meta: &crate::inference::split::GgufTensorMeta,
    held: crate::inference::split::HeldParts,
) -> Result<(), String> {
    use std::io::{Read, Seek, SeekFrom};

    let mut failures = Vec::new();
    for spec in meta.side_files_for(held) {
        let dest_path = model_dir.join(spec.filename);
        if dest_path.exists() {
            continue;
        }
        let size = spec.location.size;
        let result = (|| -> Result<usize, String> {
            let entry = shard0_entries
                .iter()
                .find(|e| e.name == spec.tensor)
                .ok_or_else(|| format!("{} is not in shard 0's tensor table", spec.tensor))?;
            if entry.size != size {
                return Err(format!(
                    "shard 0 lists {} at {} bytes, the header says {size}",
                    spec.tensor, entry.size
                ));
            }
            let abs_offset = entry.shard_offset;
            let mut file = std::fs::File::open(shard0_path)
                .map_err(|e| format!("cannot open shard_000.bin: {e}"))?;
            let file_len = file
                .metadata()
                .map_err(|e| format!("cannot stat shard_000.bin: {e}"))?
                .len();
            if abs_offset
                .checked_add(size)
                .is_none_or(|end| end > file_len)
            {
                return Err(format!(
                    "extends beyond shard_000.bin ({size} bytes at {abs_offset}, have {file_len})"
                ));
            }
            file.seek(SeekFrom::Start(abs_offset))
                .map_err(|e| format!("cannot seek in shard_000.bin: {e}"))?;
            let tmp_path = model_dir.join(format!("{}.tmp", spec.filename));
            let copied = (|| -> std::io::Result<u64> {
                let mut out = std::fs::File::create(&tmp_path)?;
                let n = std::io::copy(&mut (&mut file).take(size), &mut out)?;
                out.sync_all()?;
                Ok(n)
            })();
            match copied {
                Ok(n) if n == size => std::fs::rename(&tmp_path, &dest_path)
                    .map_err(|e| format!("cannot rename {}: {e}", spec.filename))
                    .map(|()| n as usize),
                Ok(n) => {
                    let _ = std::fs::remove_file(&tmp_path);
                    Err(format!("shard_000.bin gave {n} of {size} bytes"))
                }
                Err(e) => {
                    let _ = std::fs::remove_file(&tmp_path);
                    Err(format!("cannot copy out of shard_000.bin: {e}"))
                }
            }
        })();
        match result {
            Ok(len) => tracing::info!(
                size = len,
                path = %dest_path.display(),
                what = spec.what,
                "Extracted a sidecar tensor from shard_000.bin"
            ),
            Err(e) => failures.push(format!("{}: {e}", spec.what)),
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

#[cfg(test)]
mod sidecar_extraction_tests {
    use super::extract_sidecar_tensors;
    use crate::inference::split::{
        GgufTensorMeta, HeldParts, LayerShardLayout, ROPE_FREQS_FILENAME,
    };

    const HEADER_LEN: u64 = 4096;

    /// A llama-3-shaped model: a real output head (so no tied sidecar) and a
    /// 256-byte `rope_freqs.weight` first in the data, at GGUF offset
    /// HEADER_LEN + 0.
    fn meta() -> GgufTensorMeta {
        serde_json::from_value(serde_json::json!({
            "tensors": {
                "rope_freqs.weight": { "offset": 0, "size": 256 },
                "token_embd.weight": { "offset": 256, "size": 1024 },
                "output.weight": { "offset": 1280, "size": 1024 },
            },
            "tensor_data_offset": HEADER_LEN,
            "model_name": null,
            "head_count": 8, "head_count_kv": 8, "block_count": 2,
            "embedding_length": 64, "rope_dim": 128,
            "rope_freq_base": 500000.0, "rms_norm_eps": 1e-5,
        }))
        .unwrap()
    }

    /// The second of the two parts these models are cut into, alone: read with
    /// everything part 0 carries.
    fn the_last_part() -> HeldParts {
        let part = |index: u32| LayerShardLayout {
            index,
            layer_start: index,
            layer_end: index + 1,
            tensors: Vec::new(),
            size_bytes: 0,
        };
        HeldParts::of_layouts(&[part(0), part(1)], 2, &[1])
    }

    fn entry(
        name: &str,
        gguf_offset: u64,
        shard_offset: u64,
        size: u64,
    ) -> crate::types::ShardTensorEntry {
        crate::types::ShardTensorEntry {
            name: name.into(),
            gguf_offset,
            shard_offset,
            size,
        }
    }

    /// A shard file is PACKED: `rope_freqs.weight` at shard offset 0, whatever
    /// its GGUF offset. Reading the GGUF offset — what the tied-head extractor
    /// this replaced did — lands in unrelated bytes. The factors must come from
    /// the shard's own table.
    #[test]
    fn a_sidecar_is_cut_from_the_packed_shard_at_its_shard_offset() {
        let dir = tempfile::tempdir().unwrap();
        let shard0 = dir.path().join("shard_000.bin");
        // Packed: factors (0x3F…) at 0, then the embedding (0x11…); nothing at
        // the GGUF offset 4096 but the embedding's bytes.
        let mut bytes = vec![0x3Fu8; 256];
        bytes.extend(vec![0x11u8; 8192]);
        std::fs::write(&shard0, &bytes).unwrap();
        let entries = vec![
            entry("rope_freqs.weight", HEADER_LEN, 0, 256),
            entry("token_embd.weight", HEADER_LEN + 256, 256, 1024),
        ];
        extract_sidecar_tensors(&shard0, &entries, dir.path(), &meta(), the_last_part()).unwrap();
        let got = std::fs::read(dir.path().join(ROPE_FREQS_FILENAME)).unwrap();
        assert_eq!(
            got,
            vec![0x3Fu8; 256],
            "bytes from the shard offset, not the GGUF offset"
        );
    }

    /// No table entry, no guess: nothing is written and the reason is returned.
    #[test]
    fn a_tensor_missing_from_the_shard_table_is_not_guessed_at() {
        let dir = tempfile::tempdir().unwrap();
        let shard0 = dir.path().join("shard_000.bin");
        std::fs::write(&shard0, vec![0x3Fu8; 8192]).unwrap();
        let err = extract_sidecar_tensors(&shard0, &[], dir.path(), &meta(), the_last_part())
            .unwrap_err();
        assert!(err.contains("not in shard 0's tensor table"), "{err}");
        assert!(!dir.path().join(ROPE_FREQS_FILENAME).exists());
    }

    /// A weight-tied model (no `output.weight`) whose embedding is `size` bytes.
    fn tied_meta(size: u64) -> GgufTensorMeta {
        serde_json::from_value(serde_json::json!({
            "tensors": { "token_embd.weight": { "offset": 0, "size": size } },
            "tensor_data_offset": HEADER_LEN,
            "model_name": null,
            "head_count": 8, "head_count_kv": 8, "block_count": 2,
            "embedding_length": 64, "rope_dim": 128,
            "rope_freq_base": 10000.0, "rms_norm_eps": 1e-6,
        }))
        .unwrap()
    }

    /// Gemma 4 12B's tied head is 825,753,600 bytes; a fixed 512 MB cap
    /// refused it, so a node that later lost shard 0 could not finish the
    /// model. The shard here is SPARSE: only its marked first and last bytes
    /// are written, so the test copies holes, not 600 MB of data.
    #[test]
    fn a_tied_head_past_half_a_gigabyte_is_extracted_byte_for_byte() {
        use crate::inference::split::TIED_OUTPUT_FILENAME;
        use std::io::{Seek, SeekFrom, Write};
        const SIZE: u64 = 600 * 1024 * 1024;
        const AT: u64 = 4096; // the head sits past another tensor in the packed shard
        let dir = tempfile::tempdir().unwrap();
        let shard0 = dir.path().join("shard_000.bin");
        let mut f = std::fs::File::create(&shard0).unwrap();
        f.set_len(AT + SIZE + 64).unwrap();
        f.seek(SeekFrom::Start(AT)).unwrap();
        f.write_all(b"HEAD").unwrap();
        f.seek(SeekFrom::Start(AT + SIZE - 4)).unwrap();
        f.write_all(b"TAIL").unwrap();
        drop(f);
        let entries = vec![entry("token_embd.weight", HEADER_LEN, AT, SIZE)];
        extract_sidecar_tensors(
            &shard0,
            &entries,
            dir.path(),
            &tied_meta(SIZE),
            the_last_part(),
        )
        .unwrap();
        let out = dir.path().join(TIED_OUTPUT_FILENAME);
        assert_eq!(std::fs::metadata(&out).unwrap().len(), SIZE);
        let mut got = std::fs::File::open(&out).unwrap();
        let mut four = [0u8; 4];
        std::io::Read::read_exact(&mut got, &mut four).unwrap();
        assert_eq!(&four, b"HEAD");
        got.seek(SeekFrom::Start(SIZE - 4)).unwrap();
        std::io::Read::read_exact(&mut got, &mut four).unwrap();
        assert_eq!(&four, b"TAIL");
        assert!(
            !dir.path()
                .join(format!("{TIED_OUTPUT_FILENAME}.tmp"))
                .exists(),
            "the staging file is renamed into place"
        );
    }

    /// A shard offset near `u64::MAX` is refused as past the file — it must
    /// not wrap (release) or panic (debug) on the way to the length check.
    #[test]
    fn a_sidecar_whose_end_overflows_is_refused_not_wrapped() {
        let dir = tempfile::tempdir().unwrap();
        let shard0 = dir.path().join("shard_000.bin");
        std::fs::write(&shard0, vec![0x3Fu8; 8192]).unwrap();
        let entries = vec![entry("rope_freqs.weight", HEADER_LEN, u64::MAX - 8, 256)];
        let err = extract_sidecar_tensors(&shard0, &entries, dir.path(), &meta(), the_last_part())
            .unwrap_err();
        assert!(err.contains("extends beyond shard_000.bin"), "{err}");
        assert!(!dir.path().join(ROPE_FREQS_FILENAME).exists());
    }
}
