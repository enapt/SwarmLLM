use std::path::Path;

use crate::error::SwarmError;
use crate::types::{Blake3Hash, ModelManifest};

/// The most parts a peer's manifest may name, and the highest part number +1
/// (R105, #333). A part holds only whole layers (`shard_layout`), so a model's
/// parts are about its size over the 512 MiB cut CAPPED at its layer count:
/// a 397B is 61 parts, Llama 3.3 70B 79, a 405B at most ~127. Reaching 256 takes
/// a model of ~256 layers (FUTURE_WORK #476, withdrawn).
/// Refused past at the network door (`daemon::dispatch`); a part number past it
/// would key heard hashes no forget could find.
pub const MAX_SHARDS_PER_MANIFEST: usize = 256;

/// The most tensor entries one part of a peer's manifest may list (R105).
pub const MAX_TENSORS_PER_SHARD: usize = 16_384;

/// The longest model name a peer's manifest may carry (#333): it reaches the
/// activity feed and the INFO log. Real names are under 100 bytes.
pub const MAX_NAME_BYTES: usize = 512;

/// The most layers a model may declare: llama.cpp's `LLAMA_MAX_LAYERS` (512,
/// `llama-hparams.h`; its loader asserts `n_layer_all`, next-token blocks
/// included, within it), so no model it can load is refused. A manifest's
/// `num_layers` SIZES things here — `available_layer_ranges_from_manifest`
/// allocates a flag per layer on every plan — and a peer's is only its word: one
/// naming 4 billion layers cost 4 GB per plan (security review, 2026-11-05).
pub const MAX_LAYERS_PER_MANIFEST: u32 = 512;

/// Does this manifest declare more layers than any model llama.cpp loads — in
/// its count, or a part's layer range past it? Asked at the network door
/// (`daemon::dispatch`, beside the part-number bound) AND by
/// `ModelRegistry::register_manifest`, the point every adoption path passes
/// (a manifest stored before the bound reloads through it at start-up).
pub fn declares_more_layers_than_any_model(manifest: &ModelManifest) -> bool {
    manifest.num_layers > MAX_LAYERS_PER_MANIFEST
        || manifest
            .shards
            .iter()
            .filter(|s| s.index != crate::types::MMPROJ_SHARD_INDEX)
            .any(|s| s.layer_range.1 > MAX_LAYERS_PER_MANIFEST)
}

/// Backup-copy artifacts a file manager (or a stray `cp`) leaves on disk.
/// A model id whose final dotted segment is one of these — or that ends in a
/// `~` / " copy" marker — is a local copy of a model, not a real upstream
/// model, and must never be adopted from disk *or* gossip.
///
/// A model's identity has to come from the model, not from whatever a directory
/// happened to be called: a copied folder (`<model>.FULLBACKUP`, `<model>.old`)
/// used to be announced to the swarm under a name that resolves to nothing, so
/// peers recorded shard holders for it and replica counts doubled while no one
/// could ever actually download it. The v0.3.10 fix caught this on the local
/// disk scan, but nothing filtered the name back out once a peer on an older
/// build re-gossiped it — see the raw-pc `.FULLBACKUP` report, 2026-07-23.
const BACKUP_ARTIFACT_SEGMENTS: &[&str] = &[
    "fullbackup",
    "backup",
    "bak",
    "old",
    "orig",
    "copy",
    "save",
    "tmp",
    "temp",
];

/// True if `id` looks like a local backup/copy of a model rather than a real
/// model identity. Used at every point a model id enters the registry
/// (`register_manifest`, gossip ingress) so a copied-folder name can neither be
/// stored nor propagated. Deliberately conservative: it only matches the LAST
/// dotted segment against a fixed keyword list, so a legitimate id carrying
/// dots from its source filename — `tinyllama-1.1b-chat-v1.0.q4-k-m` — is never
/// caught.
pub fn is_backup_artifact_id(id: &str) -> bool {
    let lower = id.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    // `model~`, "Model copy", "model - copy", "model (copy)" — desktop copies.
    if lower.ends_with('~')
        || lower.ends_with(" copy")
        || lower.ends_with("-copy")
        || lower.ends_with("(copy)")
    {
        return true;
    }
    // Final dotted segment is a known backup keyword: `model.FULLBACKUP`,
    // `model.old`. Guarded to the last segment only.
    match lower.rsplit('.').next() {
        Some(last) => BACKUP_ARTIFACT_SEGMENTS.contains(&last),
        None => false,
    }
}

/// Extension methods for ModelManifest (defined in swarmllm-types crate).
pub trait ModelManifestExt {
    fn load_from_dir(dir: &Path) -> Result<ModelManifest, SwarmError>;
    fn verify_hash(&self) -> Result<(), SwarmError>;
    fn verify_hash_strict(&self) -> Result<(), SwarmError>;
    fn compute_hash(&self) -> Blake3Hash;
    fn save_to_dir(&self, dir: &Path) -> Result<(), SwarmError>;
}

/// Map a GGUF `general.architecture` string to our `ModelArchitecture` enum.
/// Unknown architectures default to Llama (which shares the standard transformer
/// manifest layout). Logs a warning for unrecognized values.
///
/// Delegates string parsing to `ModelArch::from_gguf_arch` so the two enums stay
/// in sync. Handles the bare `"phi"` alias that split inference doesn't recognize.
pub fn gguf_arch_to_model_architecture(arch: &str) -> crate::types::ModelArchitecture {
    // Bare `"phi"` only appears in the manifest path (split inference requires phi3).
    if arch == "phi" {
        return crate::types::ModelArchitecture::Phi;
    }
    let detected = crate::inference::model_arch::ModelArch::from_gguf_arch(arch);
    if matches!(
        detected,
        crate::inference::model_arch::ModelArch::Unknown(_)
    ) {
        // Deliberately does NOT say "defaulting to Llama". That is true of this
        // manifest field only — it exists so a model can still be catalogued,
        // sized and gossiped — and reads as though inference will proceed with
        // Llama handling. It will not: `split::loader` refuses an unrecognised
        // architecture outright (`ModelArch::is_supported`). A tester reading
        // this line reasonably concluded a Qwen3-MoE checkpoint would be run as
        // a dense model and produce garbage; in fact it is rejected at load.
        tracing::warn!(
            arch,
            "This model's architecture is not one this build can run — it can be \
             catalogued and shared, but loading it for inference will be refused. \
             The manifest records it as Llama-like for sizing purposes only."
        );
    }
    detected.to_manifest_architecture()
}

/// Parameters for building a ModelManifest from GGUF metadata.
pub struct ManifestFromGguf {
    pub id: crate::types::ModelId,
    pub name: String,
    pub architecture: crate::types::ModelArchitecture,
    pub num_layers: u32,
    pub total_size_bytes: u64,
    pub shard_count: u32,
    pub shards: Vec<crate::types::ShardInfo>,
    pub publisher: crate::types::NodeId,
    /// The context the model declares (`declared_context`), or `None` when the
    /// header could not be read. Required, so every builder says which.
    pub context_length: Option<u32>,
}

/// The context length a model declares in its header, for its manifest
/// (`ModelManifest::context_length`, FUTURE_WORK #189). A header that declares
/// none reads as 0, which is unknown, not a zero-token model.
pub fn declared_context(meta: &crate::inference::split::GgufTensorMeta) -> Option<u32> {
    u32::try_from(meta.context_length).ok().filter(|&c| c > 0)
}

/// A manifest for one upload, built from its GGUF header and the layouts its
/// parts are cut at. Parts already in the header's directory are hashed; the
/// rest carry placeholders. Returns the parsed header too, which callers cache.
///
/// Shared by the dashboard download and the switch onto the canonical upload
/// (`auto_manage::canonical`), so both describe an upload identically.
pub fn manifest_from_header(
    header_path: &Path,
    model_id: &crate::types::ModelId,
    filename: &str,
    total_size: u64,
    layouts: &[crate::inference::split::LayerShardLayout],
    publisher: crate::types::NodeId,
) -> Result<(ModelManifest, crate::inference::split::GgufTensorMeta), String> {
    let meta = crate::inference::split::GgufTensorMeta::from_gguf_file(header_path)
        .map_err(|e| format!("Failed to parse GGUF header: {e}"))?;
    let model_dir = header_path
        .parent()
        .ok_or_else(|| "GGUF header path has no parent directory".to_string())?;
    let name = meta
        .model_name
        .clone()
        .unwrap_or_else(|| crate::model::canonical::upload_stem(filename).to_string());
    let manifest = build_manifest_from_gguf(ManifestFromGguf {
        id: model_id.clone(),
        name,
        architecture: gguf_arch_to_model_architecture(&meta.architecture),
        num_layers: meta.block_count as u32,
        total_size_bytes: total_size,
        shard_count: layouts.len() as u32,
        shards: build_shard_infos_from_layouts(model_dir, layouts),
        publisher,
        context_length: declared_context(&meta),
    });
    Ok((manifest, meta))
}

/// What [`generate_manifest_from_header`] needs.
pub(crate) struct ManifestGenParams<'a> {
    pub(crate) header_path: &'a std::path::Path,
    pub(crate) model_id_str: &'a str,
    pub(crate) filename: &'a str,
    pub(crate) total_size: u64,
    pub(crate) shard_count: u32,
    pub(crate) shared: &'a std::sync::Arc<crate::daemon::SharedState>,
    /// Pre-computed layouts from probe. When provided, these are used directly
    /// instead of recomputing (avoids shard_count mismatch between probe and manifest).
    pub(crate) precomputed_layouts: Option<&'a [crate::inference::split::LayerShardLayout]>,
}

/// Generate a manifest from a downloaded GGUF header and register it.
/// The dashboard's shard download and the registration of a model people run
/// (`huggingface::popular::register_without_parts`, #389 (b)) — one step, so
/// both describe an upload alike.
///
/// It credits this computer with NO part: a part is credited where its bytes
/// were accepted (`announce_shard_acquired`). A list passed in here once
/// credited the parts a download had left to another one, still on their way.
pub(crate) fn generate_manifest_from_header(params: &ManifestGenParams<'_>) -> Result<(), String> {
    let model_id = crate::types::ModelId(params.model_id_str.to_string());
    let node_id = params.shared.identity.node_id().clone();
    let computed_layouts;
    let layouts: &[crate::inference::split::LayerShardLayout] =
        if let Some(precomputed) = params.precomputed_layouts {
            precomputed
        } else {
            let meta = crate::inference::split::GgufTensorMeta::from_gguf_file(params.header_path)
                .map_err(|e| format!("Failed to parse GGUF header: {e}"))?;
            computed_layouts =
                crate::inference::split::compute_layer_shard_layouts(&meta, params.shard_count);
            &computed_layouts
        };
    let (mut manifest, meta) = manifest_from_header(
        params.header_path,
        &model_id,
        params.filename,
        params.total_size,
        layouts,
        node_id,
    )?;
    // A header names no vision encoder: the copy saved to disk keeps the pin
    // this build already has (#422), as the registry's merge does in memory.
    if let Some(known) = params.shared.model_registry.get_manifest(&model_id) {
        if !crate::model::registry::ModelRegistry::describes_a_different_build(&known, &manifest) {
            manifest.mmproj = known.mmproj.clone();
        }
    }
    let num_layers = manifest.num_layers;
    let model_dir = params
        .header_path
        .parent()
        .ok_or_else(|| "GGUF header path has no parent directory".to_string())?;

    // Save manifest to disk
    manifest.save_to_dir(model_dir).map_err(|e| e.to_string())?;

    // Register manifest in the model registry
    params
        .shared
        .model_registry
        .register_manifest(manifest.clone());

    // Store GGUF metadata
    params.shared.gguf_meta.insert(model_id.clone(), meta);

    tracing::info!(
        model = %model_id,
        num_layers,
        "Generated manifest from a HuggingFace header"
    );

    Ok(())
}

/// Build a `ModelManifest` with standard zero-defaults for fields that are
/// filled in later (params, quantization, tokenizer hash, license).
/// Computes and sets `manifest_hash` automatically.
pub fn build_manifest_from_gguf(p: ManifestFromGguf) -> ModelManifest {
    let mut manifest = ModelManifest {
        id: p.id,
        name: p.name,
        architecture: p.architecture,
        num_layers: p.num_layers,
        num_params_billions: 0.0,
        quantization: crate::types::Quantization::Q4KM,
        total_size_bytes: p.total_size_bytes,
        shard_count: p.shard_count,
        shards: p.shards,
        tokenizer_hash: [0u8; 32],
        manifest_hash: [0u8; 32],
        publisher: p.publisher,
        publish_date: chrono::Utc::now(),
        license: "Unknown".to_string(),
        mmproj: None,
        context_length: p.context_length,
        header: None,
    };
    manifest.manifest_hash = manifest.compute_hash();
    manifest
}

impl ModelManifestExt for ModelManifest {
    fn load_from_dir(dir: &Path) -> Result<ModelManifest, SwarmError> {
        let manifest_path = dir.join(crate::model::shard::MANIFEST_FILENAME);
        if !manifest_path.exists() {
            return Err(SwarmError::ModelNotAvailable(crate::types::ModelId(
                format!("Manifest not found: {}", manifest_path.display()),
            )));
        }

        let contents = std::fs::read_to_string(&manifest_path).map_err(SwarmError::Io)?;
        let manifest: ModelManifest =
            serde_json::from_str(&contents).map_err(SwarmError::Serialization)?;

        tracing::debug!(
            model = %manifest.id,
            shard_count = manifest.shard_count,
            dir_path = %dir.display(),
            "DIAG: load_from_dir manifest loaded"
        );

        Ok(manifest)
    }

    /// Verify the manifest hash by recomputing it from the manifest content
    /// (excluding the manifest_hash field itself).
    ///
    /// Allows zero-hash manifests (not yet computed, e.g. from local HF downloads).
    /// For network-received manifests, use `verify_hash_strict()` instead.
    fn verify_hash(&self) -> Result<(), SwarmError> {
        // Allow manifests with a zero hash (not yet computed, e.g. from partial
        // HF downloads before hash is set). Local-only — see verify_hash_strict.
        if self.manifest_hash == [0u8; 32] {
            return Ok(());
        }
        let computed = self.compute_hash();
        if computed != self.manifest_hash {
            tracing::debug!(
                model = %self.id,
                expected = %hex::encode(self.manifest_hash),
                actual = %hex::encode(computed),
                "DIAG: verify_hash FAILED"
            );
            return Err(SwarmError::ShardIntegrity {
                expected: hex::encode(self.manifest_hash),
                actual: hex::encode(computed),
            });
        }
        Ok(())
    }

    /// Strict hash verification for network-received manifests.
    /// Rejects zero-hash manifests to prevent gossip-based poisoning.
    fn verify_hash_strict(&self) -> Result<(), SwarmError> {
        if self.manifest_hash == [0u8; 32] {
            return Err(SwarmError::ShardIntegrity {
                expected: "non-zero manifest hash".into(),
                actual: "zero hash (unsigned manifest)".into(),
            });
        }
        let computed = self.compute_hash();
        if computed != self.manifest_hash {
            return Err(SwarmError::ShardIntegrity {
                expected: hex::encode(self.manifest_hash),
                actual: hex::encode(computed),
            });
        }
        Ok(())
    }

    /// Compute the BLAKE3 hash of the manifest content.
    ///
    /// Hashes a canonical representation that excludes the manifest_hash field.
    fn compute_hash(&self) -> Blake3Hash {
        let mut hasher = blake3::Hasher::new();
        hasher.update(self.id.0.as_bytes());
        hasher.update(self.name.as_bytes());
        // Include publisher, license, architecture, quantization in hash
        hasher.update(&self.publisher.0);
        hasher.update(self.license.as_bytes());
        hasher.update(format!("{:?}", self.architecture).as_bytes());
        hasher.update(format!("{:?}", self.quantization).as_bytes());
        hasher.update(&self.num_layers.to_le_bytes());
        hasher.update(&self.num_params_billions.to_le_bytes());
        hasher.update(&self.total_size_bytes.to_le_bytes());
        hasher.update(self.publish_date.to_rfc3339().as_bytes());
        hasher.update(&self.shard_count.to_le_bytes());
        for shard in &self.shards {
            hasher.update(&shard.index.to_le_bytes());
            hasher.update(&shard.layer_range.0.to_le_bytes());
            hasher.update(&shard.layer_range.1.to_le_bytes());
            hasher.update(&shard.size_bytes.to_le_bytes());
            hasher.update(&shard.hash);
            for entry in &shard.tensors {
                hasher.update(entry.name.as_bytes());
                hasher.update(&entry.gguf_offset.to_le_bytes());
                hasher.update(&entry.shard_offset.to_le_bytes());
                hasher.update(&entry.size.to_le_bytes());
            }
        }
        hasher.update(&self.tokenizer_hash);
        *hasher.finalize().as_bytes()
    }

    /// Save the manifest to a model directory as `manifest.json`.
    ///
    /// **Each save stages to its own file.** The staging name used to be a
    /// fixed `manifest.json.tmp`, shared by every caller — and there are more
    /// than ten, several of which run concurrently for the SAME model by
    /// design: each completed HuggingFace shard updates its own hash from its
    /// own `tokio::spawn`, and `auto_manage/download.rs` says so in a comment
    /// ("Multiple shards of the same model may be downloading concurrently").
    /// Two of those landing together both `fs::write` the same path with
    /// `O_TRUNC` and then both rename it, so the file promoted to
    /// `manifest.json` could be a mix of two JSON documents — and a manifest
    /// that will not parse means the model is skipped entirely at startup. The
    /// loser's rename also fails with `ENOENT`, which surfaces as the
    /// "failed to persist manifest" warning rather than as the corruption it
    /// signals.
    ///
    /// The lock serialises the writers inside this process, which is where the
    /// race is. The unique name is what makes it safe anyway if one ever gets
    /// past the lock — a second process, or a future path that does not take
    /// it. That is the order `huggingface_hub` settled on after the same class
    /// of bug (PR #4306): correctness comes from not sharing the partial file,
    /// and the lock only saves duplicated work.
    ///
    /// **This does NOT fix the lost UPDATE.** Callers snapshot the manifest,
    /// change one field and save, so a caller holding a stale snapshot still
    /// writes a version missing a sibling's field. In memory that is covered —
    /// `register_manifest` runs `merge_known_shard_hashes`, and a hash may go
    /// from unknown to known but never back — and on disk the startup load
    /// merges against what redb holds, which the persist hook keeps current.
    /// Closing it properly means saving what the registry holds AFTER
    /// registering rather than the caller's copy; see `docs/FUTURE_WORK.md`
    /// § 66.
    fn save_to_dir(&self, dir: &Path) -> Result<(), SwarmError> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static MANIFEST_SAVE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        static STAGE_COUNTER: AtomicU64 = AtomicU64::new(0);

        std::fs::create_dir_all(dir).map_err(SwarmError::Io)?;
        let json = serde_json::to_string_pretty(self).map_err(SwarmError::Serialization)?;

        // A poisoned lock means some other save panicked mid-write. That tells
        // us nothing about this one, and refusing to save would turn one
        // panic into a permanent inability to record a shard hash.
        let _serialised = MANIFEST_SAVE_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let tmp_path = dir.join(format!(
            "{}.{}.{}.tmp",
            crate::model::shard::MANIFEST_FILENAME,
            std::process::id(),
            STAGE_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&tmp_path, json).map_err(SwarmError::Io)?;
        if let Err(e) = std::fs::rename(&tmp_path, dir.join(crate::model::shard::MANIFEST_FILENAME))
        {
            // Take our own staging file with us; it is named after this
            // process and nothing else will ever pick it up.
            let _ = std::fs::remove_file(&tmp_path);
            return Err(SwarmError::Io(e));
        }
        Ok(())
    }
}

/// What to do with a P2P shard transfer that has just finished arriving.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum P2pShardAcceptance {
    /// The manifest carries a hash — check the bytes against it.
    Verify,
    /// No hash to check against, but we know where the model came from.
    /// Discard the peer's copy and fetch this shard from the origin, which
    /// both supplies trustworthy bytes and teaches us the real hash.
    FetchFromOrigin,
    /// No hash and no origin. Accept, but the shard is UNCHECKED — it must be
    /// reported as such and verified once a hash reaches us.
    AcceptUnchecked,
    /// A vision encoder with no pin to check it against (#422): discard it.
    /// It has no byte-range origin fetch, and taken unchecked, any GGUF a peer
    /// sent would become this model's image reader.
    Refuse,
}

/// The single policy for "may these bytes be accepted, and on what basis?".
///
/// **"No hash available" is not a verdict.** Treating it as one turned the
/// accept path into a corruption PROPAGATION channel: a shard taken on trust is
/// recorded as held and re-served to other peers, so one bad copy becomes
/// several, and every extra holder makes it look more authoritative. Measured
/// 2026-08-24 — two independent peers serving byte-identical corrupt bytes for
/// one shard, proven corrupt against the origin repo (gotcha #382).
///
/// The way out is that a node is not limited to what its peers tell it: it
/// knows the model's origin. Fetching the shard from there supplies bytes worth
/// trusting AND the real hash, which then spreads by gossip (see
/// `merge_known_shard_hashes`) so later transfers verify normally. So the
/// fallback is self-limiting — one origin download for a model whose hashes
/// nobody knew yet, not a permanent retreat from P2P.
///
/// `AcceptUnchecked` remains for a model with no origin to consult (published
/// locally by a peer). Refusing outright was shipped once and soak-caught: it
/// makes such a model impossible to acquire at all.
///
/// **`origin_fetch_available` means the fetch will actually HAPPEN, not merely
/// that an origin exists.** Passing a bare "we know the repo id" would discard a
/// perfectly usable copy and replace it with nothing. **Never throw away data
/// you cannot actually replace** — so every condition that can stop the fetch
/// has to be folded into that argument by the caller. Offline mode is one
/// (`trigger_download` skips the HuggingFace branch by design). Auto-manage
/// being switched off is deliberately NOT one: the fetch runs outside that gate,
/// because it means "do not decide what to fetch for me", not "abandon a shard I
/// already asked for".
///
/// **A vision encoder is checked against its pin or refused** (`vision_encoder`,
/// #422): neither fallback fits it — the origin path fetches a layer part's
/// bytes by range, and an unchecked encoder is a file a peer chose.
pub fn classify_p2p_shard_acceptance(
    manifest_has_hash: bool,
    origin_fetch_available: bool,
    vision_encoder: bool,
) -> P2pShardAcceptance {
    match (manifest_has_hash, origin_fetch_available) {
        (true, _) => P2pShardAcceptance::Verify,
        (false, _) if vision_encoder => P2pShardAcceptance::Refuse,
        (false, true) => P2pShardAcceptance::FetchFromOrigin,
        (false, false) => P2pShardAcceptance::AcceptUnchecked,
    }
}

/// What a part of this model must be — its size and BLAKE3 — before a copy
/// from a peer is taken in: a layer part's from `shards`, the vision encoder's
/// from the origin's pin (#422). `None`: nothing to check it against.
pub fn expected_part(manifest: &ModelManifest, index: u32) -> Option<crate::types::ShardInfo> {
    if index == crate::types::MMPROJ_SHARD_INDEX {
        return manifest.mmproj.as_ref().map(|pin| crate::types::ShardInfo {
            index,
            layer_range: (0, 0),
            size_bytes: pin.size_bytes,
            hash: pin.hash,
            tensors: Vec::new(),
        });
    }
    manifest.shards.iter().find(|s| s.index == index).cloned()
}

/// How large a peer may say a part of a model is before its transfer is
/// refused (the size a sender states sizes the file this node writes, so it
/// is checked first): twice the size every upload is cut at — room for a
/// layer-aligned part longer than the target — or, where this model's
/// manifest gives the part a larger size, that size, never past
/// [`MOST_PART_BYTES`]. `Some(bound)` when `claimed` is past it.
///
/// A part holding a tensor cut whole runs past twice the cut: Llama 3.3 70B's
/// last part, its output head, is 1,405,992,960 bytes, and one computer
/// refused it 57 times on 2026-12-17 under the cut-only bound, so no computer
/// could fetch it from another; a vision encoder may be pinned at up to
/// [`MAX_VISION_ENCODER_BYTES`]. Never stricter than the cut-only bound, and
/// the manifest is read only for a claim past it (`manifest`: called at most
/// once, on the network loop's rare path).
pub fn part_claim_past_its_bound(
    claimed: u64,
    index: u32,
    manifest: impl FnOnce() -> Option<ModelManifest>,
) -> Option<u64> {
    let cut = crate::model::canonical::CANONICAL_SHARD_SIZE_BYTES * 2;
    if claimed <= cut {
        return None;
    }
    let bound = manifest()
        .and_then(|m| expected_part(&m, index))
        .map_or(cut, |part| part.size_bytes.min(MOST_PART_BYTES).max(cut));
    (claimed > bound).then_some(bound)
}

/// The largest part this node takes from a peer, whatever a manifest says:
/// the largest vision encoder a manifest may pin, which is also past every
/// tensor a layer part holds whole (a 405B's output head at Q6_K is ~1.7 GB).
pub const MOST_PART_BYTES: u64 = MAX_VISION_ENCODER_BYTES;

/// The largest vision encoder a manifest may pin (#422). The largest real file
/// of a type this build reads is Gemma 3 27B's at f32, 1,692,266,400 bytes (its
/// f16: 857,739,168; HuggingFace listings, 2026-11-07); twice that, rounded up,
/// leaves room for the next type. A pin past it is dropped, never the manifest.
pub const MAX_VISION_ENCODER_BYTES: u64 = 4 << 30;

/// Which vision-encoder pin a manifest being registered keeps (#422). The pin
/// is trusted exactly as a part's hash is, so it follows the same rules:
/// - a pin that is empty or past [`MAX_VISION_ENCODER_BYTES`] is no pin;
/// - this node's own origin fetch (`origin`: the encoder's origin-verified
///   BLAKE3) outranks any gossiped pin — only a pin carrying it is kept;
/// - otherwise a known pin is kept over none (v0.3.276 re-gossips a manifest
///   without the field) and over a contradicting one, as
///   `keep_known_hashes_over_contradicting_ones` keeps a part's hash — unless
///   the manifest describes a different build, whose encoder is its own.
///
/// Returns whether the incoming pin was set aside.
pub fn keep_known_vision_encoder(
    incoming: &mut ModelManifest,
    known: Option<&ModelManifest>,
    different_build: bool,
    origin: Option<Blake3Hash>,
) -> bool {
    let usable = |pin: &crate::types::MmprojInfo| {
        pin.size_bytes > 0 && pin.size_bytes <= MAX_VISION_ENCODER_BYTES && pin.hash != [0u8; 32]
    };
    let theirs = incoming.mmproj.take();
    let ours = known
        .filter(|_| !different_build)
        .and_then(|k| k.mmproj.clone())
        .filter(usable);
    let candidates = [ours, theirs.clone().filter(usable)];
    let kept = match origin {
        Some(fetched) => candidates.into_iter().flatten().find(|p| p.hash == fetched),
        None => candidates.into_iter().flatten().next(),
    };
    let set_aside = theirs.is_some_and(|t| kept.as_ref() != Some(&t));
    incoming.mmproj = kept;
    set_aside
}

/// Adopt shard hashes we already know for shards `incoming` leaves as
/// placeholders, returning how many were recovered.
///
/// A shard's BLAKE3 hash is a property of the MODEL, not of this node — but a
/// manifest is generated from what the generating node happens to hold on disk
/// (`build_shard_infos_from_layouts` hashes a shard file only when it exists,
/// and writes all-zero otherwise). So every partial holder publishes a manifest
/// that is authoritative for its own shards and blank for the rest.
///
/// The registry's `insert` is blind, so a blank used to overwrite a hash we
/// already held — and that is how a node ends up with nothing to verify a
/// download against: the P2P accept path checks a completed transfer ONLY when
/// the manifest carries a non-zero hash, so a placeholder means the bytes are
/// taken on trust, recorded as held, and re-served to other peers unchecked.
/// Measured on the live node 2026-08-24: five shards fetched from peers against
/// a manifest carrying placeholders for exactly those five, one of them corrupt
/// and surfacing only hours later, after a restart.
///
/// Merging makes hash knowledge MONOTONIC — a hash may go from unknown to
/// known, but never back to unknown.
///
/// Replacing a known hash with a DIFFERENT known one is the sibling rule, and
/// it lives in `keep_known_hashes_over_contradicting_ones` below — it used to
/// be "deliberately not protected", and that is what let the registry
/// oscillate.
pub fn merge_known_shard_hashes(incoming: &mut ModelManifest, known: &ModelManifest) -> usize {
    let mut recovered = 0usize;
    for shard in incoming.shards.iter_mut() {
        if shard.hash != [0u8; 32] {
            continue;
        }
        if let Some(prev) = known
            .shards
            .iter()
            .find(|s| s.index == shard.index && s.hash != [0u8; 32])
        {
            shard.hash = prev.hash;
            recovered += 1;
        }
    }
    recovered
}

/// Keep a shard hash we already hold rather than take a stranger's
/// contradicting one, returning how many were kept.
///
/// **Only call this when the two manifests describe the same SHAPE** — the
/// caller checks with `ModelRegistry::describes_a_different_build`, which is
/// the single answer to that question. That gate is the whole argument: a
/// genuine re-publish is a new FILE, so its shard sizes and total size move and
/// the shape check sees it. Shape-identical with a different hash is not a
/// re-publish; it is two peers disagreeing about one file.
///
/// **`held_locally` names the shards this node has on disk, and they are
/// exempt.** For those, a contradicting hash is not an unanswerable claim — it
/// is a testable one, and adopting it is what makes `register_manifest` queue
/// the shard for re-check, which is the ONLY way a node learns from the swarm
/// that the bytes it is serving are wrong (gotcha #382; the startup sweep runs
/// before any corrected hash can arrive). Stabilising those would trade a log
/// flood for a corrupt shard nobody can report. The oscillation this fixes is
/// on shards the node does NOT hold, where there is no file to hash and so
/// nothing that could ever settle the disagreement.
///
/// Until 2026-09-18 a real incoming hash simply won, and with two such peers
/// gossiping on a timer neither ever did: the stored hash alternated for ever,
/// every flip counted as a genuine change, and on the live node three models —
/// exactly the three it held 0, 0 and 1-of-16 shards of — re-registered 10-12
/// times a minute, **2,260 of 3,392 log lines (67%) in 71 minutes**, after the
/// routing flood had already been fixed. Reproduced as a unit test: the stored
/// hash read `[1, 3, 1, 3, 1, 3, 1, 3]`.
///
/// The cost is not only the log. `ModelRegistry::shard_holders` filters holders
/// by `expected_build_tag`, which is **this node's own manifest hash for that
/// shard** — so an oscillating hash oscillates the set of peers the node
/// believes can serve those layers, and a request's candidate set depended on
/// which half of the flip it arrived in.
///
/// Keeping ours is the same asymmetry every neighbouring rule already uses: a
/// gossiped hash is a claim about the claimant's build, not evidence about the
/// model (`ModelRegistry::mismatch_policy`), and provenance we fetched
/// ourselves outranks it (`origin_verified_hash`, applied after this and still
/// winning). It is not a claim that ours is the right one — it is that
/// alternating between two unevidenced claims is worse than holding either,
/// and that the disagreement should be settled by an origin download rather
/// than by whichever peer gossiped last.
pub fn keep_known_hashes_over_contradicting_ones(
    incoming: &mut ModelManifest,
    known: &ModelManifest,
    held_locally: &std::collections::HashSet<u32>,
) -> usize {
    let mut kept = 0usize;
    for shard in incoming.shards.iter_mut() {
        if shard.hash == [0u8; 32] || held_locally.contains(&shard.index) {
            continue;
        }
        if let Some(ours) = known
            .shards
            .iter()
            .find(|s| s.index == shard.index && s.hash != [0u8; 32])
        {
            if ours.hash != shard.hash {
                shard.hash = ours.hash;
                kept += 1;
            }
        }
    }
    kept
}

/// Build ShardInfo entries from `LayerShardLayout` computed by `compute_layer_shard_layouts`.
///
/// For each layout, hashes the on-disk shard file (if present) and builds the
/// `ShardTensorEntry` list from the layout's tensor data.
pub fn build_shard_infos_from_layouts(
    model_dir: &Path,
    layouts: &[crate::inference::split::LayerShardLayout],
) -> Vec<crate::types::ShardInfo> {
    layouts
        .iter()
        .map(|layout| {
            let shard_path = model_dir.join(format!("shard_{:03}.bin", layout.index));
            let hash = if shard_path.exists() {
                crate::model::shard::hash_file_blake3(&shard_path).unwrap_or([0u8; 32])
            } else {
                [0u8; 32]
            };
            let file_size = std::fs::metadata(&shard_path)
                .map(|m| m.len())
                .unwrap_or(layout.size_bytes);

            let tensors = layout.tensor_entries();

            crate::types::ShardInfo {
                index: layout.index,
                layer_range: (layout.layer_start, layout.layer_end),
                size_bytes: file_size,
                hash,
                tensors,
            }
        })
        .collect()
}

// ── Repeat-rejection suppression ────────────────────────────────────────────
//
// Lives here rather than beside any one caller: a manifest we have decided
// against is a manifest-identity fact, and there are now two places that reach
// that verdict — the gossip ingress (hash verification) and the registry (a
// different BUILD of the same model). Two suppression maps would each report
// the other's rejections as new.

/// A manifest we have already verified and rejected, so the next identical
/// copy costs neither a re-hash nor another log line.
///
/// Keyed by `(model, the manifest hash we rejected)`. Keying on the HASH is
/// what keeps this self-correcting: if the publisher fixes its copy the hash
/// changes, the key misses, and the new manifest is verified normally. It can
/// therefore never latch a model into permanent rejection.
pub(crate) struct RejectedManifest {
    last_logged: std::time::Instant,
    /// Rejections swallowed since then, reported with the next emitted line so
    /// the rate is visible even though the repetition is not.
    suppressed: u64,
}

/// How long to hold an identical manifest rejection before logging it again.
///
/// Measured on the live node 2026-08-26: two peers re-gossiped one contradicted
/// `qwen2.5-coder` manifest every 30 s, producing **4709 WARN lines** — 14% of
/// every warning in a month-long log — for a condition correctly handled the
/// first time. An hour against a 30-second cadence turns 120 lines into 1.
pub(crate) const REJECTED_MANIFEST_LOG_WINDOW: std::time::Duration =
    std::time::Duration::from_secs(3600);

/// Bound on the rejection map.
///
/// The bound is only safe because entries that have outlived the window are
/// evicted to make room (see `note_rejection_in`). Without that this map is
/// insert-only, and the cap becomes a CLIFF rather than a limit: once full,
/// every key not already present logs on EVERY rejection for the life of the
/// process, which is precisely the flood the window exists to stop — and it
/// reports `suppressed_since_last=0` while doing it, so the log claims nothing
/// was swallowed.
///
/// It is not a spam-only threshold. A key is `(model, shard, claimed hash)`,
/// and gotcha #406 established that several independent builds of one popular
/// model are live on the swarm at once, each with its own per-shard hashes —
/// so the count grows with models x shards x builds. A peer sending fabricated
/// hashes reaches it deliberately in one round.
pub(crate) const MAX_REJECTED_MANIFESTS: usize = 512;

/// What is being repeatedly rejected.
///
/// One rate limiter covers both because they are the same event seen at two
/// granularities: a peer re-gossiping a manifest we disagree with. Keying them
/// separately would let the finer-grained one flood while the coarser one was
/// quiet, which is exactly what happened — the manifest arm was rate-limited on
/// 2026-08-26 and the per-shard arm was not, so the same publisher on the same
/// 30 s cadence produced **16-28 WARN lines a minute, indefinitely** (one per
/// shard), measured live 2026-08-29.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) enum RejectionKey {
    /// A whole manifest describing a different build.
    Manifest {
        model: crate::types::ModelId,
        manifest_hash: [u8; 32],
    },
    /// One shard hash contradicting what we took from the model's origin.
    ShardHash {
        model: crate::types::ModelId,
        shard: u32,
        claimed: [u8; 32],
    },
    /// Any model a peer named while this node had no room for it (#333). One
    /// key for all: a flood names a new id each time, which a per-model key
    /// would log once each.
    NoRoom,
}

pub(crate) static REJECTED_MANIFESTS: std::sync::LazyLock<
    dashmap::DashMap<RejectionKey, RejectedManifest>,
> = std::sync::LazyLock::new(dashmap::DashMap::new);

/// Should this rejection be logged, and how many were swallowed since the last
/// one? `None` means "already known and still inside the quiet window".
///
/// Returns `Some(suppressed_count)` the first time a given (model, hash) is
/// rejected and once per window thereafter.
pub(crate) fn note_manifest_rejection(key: RejectionKey) -> Option<u64> {
    note_rejection_in(
        &REJECTED_MANIFESTS,
        key,
        REJECTED_MANIFEST_LOG_WINDOW,
        MAX_REJECTED_MANIFESTS,
    )
}

/// The policy, over an explicit map, window and bound.
///
/// Split out from the globals so the full-map behaviour can be tested against a
/// four-entry map and a zero-length window, rather than against a 512-entry
/// process-wide map and an hour of wall clock — and so a test cannot perturb the
/// real map that other tests share.
fn note_rejection_in(
    map: &dashmap::DashMap<RejectionKey, RejectedManifest>,
    key: RejectionKey,
    window: std::time::Duration,
    max: usize,
) -> Option<u64> {
    if let Some(mut prev) = map.get_mut(&key) {
        if prev.last_logged.elapsed() >= window {
            let n = prev.suppressed;
            prev.last_logged = std::time::Instant::now();
            prev.suppressed = 0;
            return Some(n);
        }
        prev.suppressed = prev.suppressed.saturating_add(1);
        return None;
    }
    if map.len() >= max {
        // Full. Drop the entries that have outlived the window before giving
        // up. Such an entry suppresses NOTHING — the next rejection matching it
        // would be logged anyway — so it is pure occupancy, and evicting it
        // costs at most the suppressed-count on a line that was going to be
        // emitted regardless.
        //
        // This is what keeps the bound a limit rather than a cliff. No guard is
        // held here (the `get_mut` above returns inside its own block), so
        // taking the map's shard locks is safe.
        map.retain(|_, v| v.last_logged.elapsed() < window);
        if map.len() >= max {
            // Still full, so every entry is actively suppressing something.
            // Log rather than silently dropping the report.
            return Some(0);
        }
    }
    map.insert(
        key,
        RejectedManifest {
            last_logged: std::time::Instant::now(),
            suppressed: 0,
        },
    );
    Some(0)
}

/// Build a `ShardAnnounce` — the ONE place that struct is constructed.
///
/// **Every announcement carries a build tag per shard** — the tag of the
/// part's BYTES (`ModelRegistry::announced_build_tag`) — so a receiver can tell
/// a holder of THIS build from a holder of a different GGUF build sharing the
/// same model id (gotcha #406). Getting that from a call site would mean eight
/// copies of the derivation and eight chances to send an announcement that
/// silently claims nothing; a receiver cannot distinguish "older peer" from
/// "newer peer that forgot", so a missed site is invisible.
///
/// **A withheld model's parts are left out** (`ModelRegistry::model_is_withheld`
/// — this node's copy is not the swarm's upload), whatever the caller passed.
/// `complete_for_models` is kept as given, so an announcement complete for such
/// a model retracts every part of it on the peers that receive it.
///
/// **It says which models' parts were checked against the origin**
/// (`origin_checked_models`, from `ModelRegistry::model_is_origin_checked`) — of
/// the models it announces parts of, so a node that cannot reach HuggingFace
/// can tell a checked holder's bytes from anybody's.
///
/// Adding a field to `ShardAnnounce` extends this helper, not the call sites —
/// the same contract `build_spec_verify_forward` keeps for `LayerForward`.
/// `shard_announce_is_built_in_one_place` in `tests/repo_consistency.rs` fails
/// the build on a bare struct literal anywhere else.
pub fn shard_announce(
    registry: &crate::model::registry::ModelRegistry,
    node_id: crate::types::NodeId,
    mut shards: Vec<crate::types::ShardId>,
    complete_for_models: Vec<crate::types::ModelId>,
) -> crate::types::ShardAnnounce {
    shards.retain(|s| !registry.model_is_withheld(&s.model_id));
    let shard_builds = shards
        .iter()
        .map(|s| registry.announced_build_tag(s))
        .collect();
    let mut origin_checked_models: Vec<crate::types::ModelId> = shards
        .iter()
        .map(|s| s.model_id.clone())
        .filter(|m| registry.model_is_origin_checked(m))
        .collect();
    origin_checked_models.sort_by(|a, b| a.0.cmp(&b.0));
    origin_checked_models.dedup();
    crate::types::ShardAnnounce {
        node_id,
        shards,
        timestamp: chrono::Utc::now(),
        complete_for_models,
        shard_builds,
        origin_checked_models,
    }
}

#[cfg(test)]
mod tests {
    use super::{classify_p2p_shard_acceptance as classify, P2pShardAcceptance as A};
    use super::{note_rejection_in, RejectionKey};
    use std::time::Duration;

    fn shard_key(shard: u32) -> RejectionKey {
        RejectionKey::ShardHash {
            model: crate::types::ModelId("m".to_string()),
            shard,
            claimed: [0u8; 32],
        }
    }

    /// A full map must still make room for a new key by dropping entries that
    /// have outlived the window, or the bound is a cliff: every key not already
    /// present logs on every rejection, for ever.
    ///
    /// Zero-length window, so every entry is inert the moment it is written —
    /// the same state the real map reaches an hour after an entry's last line,
    /// without an hour of wall clock.
    #[test]
    fn a_full_rejection_map_makes_room_by_dropping_entries_that_suppress_nothing() {
        let map = dashmap::DashMap::new();
        for shard in 0..4 {
            note_rejection_in(&map, shard_key(shard), Duration::ZERO, 4);
        }
        assert_eq!(map.len(), 4, "map should be full");

        let fresh = shard_key(99);
        note_rejection_in(&map, fresh.clone(), Duration::ZERO, 4);

        // Without the eviction this returns early and the key is never stored,
        // so the next rejection of it logs again, and the one after that.
        assert!(
            map.contains_key(&fresh),
            "a new key must be admitted to a full map of inert entries"
        );
    }

    /// The converse, and the reason eviction is filtered rather than wholesale:
    /// an entry still inside its window is actively swallowing repeats, so it
    /// must survive. Dropping it would let the same rejection log twice.
    #[test]
    fn entries_still_inside_their_window_are_never_evicted() {
        let map = dashmap::DashMap::new();
        let window = Duration::from_secs(3600);
        for shard in 0..4 {
            note_rejection_in(&map, shard_key(shard), window, 4);
        }

        let fresh = shard_key(99);
        assert_eq!(
            note_rejection_in(&map, fresh.clone(), window, 4),
            Some(0),
            "a full map of live entries still reports rather than dropping silently"
        );
        assert_eq!(map.len(), 4, "live entries must not be evicted");
        assert!(!map.contains_key(&fresh));
    }

    /// The suppression contract the window exists for, checked on the same
    /// helper the production path uses: the first rejection logs, identical
    /// repeats inside the window do not, and the count comes back with the next
    /// emitted line.
    #[test]
    fn repeats_inside_the_window_are_swallowed_and_counted() {
        let map = dashmap::DashMap::new();
        let window = Duration::from_secs(3600);
        let k = shard_key(0);

        assert_eq!(note_rejection_in(&map, k.clone(), window, 8), Some(0));
        assert_eq!(note_rejection_in(&map, k.clone(), window, 8), None);
        assert_eq!(note_rejection_in(&map, k.clone(), window, 8), None);

        // Window elapsed: the two swallowed repeats are reported.
        assert_eq!(note_rejection_in(&map, k, Duration::ZERO, 8), Some(2));
    }

    /// A distinct key is its own budget — eight shards disagreeing is eight
    /// genuine reports, not one. Guards the granularity the shared limiter was
    /// given so neither arm can silence the other.
    #[test]
    fn each_shard_keeps_its_own_suppression_budget() {
        let map = dashmap::DashMap::new();
        let window = Duration::from_secs(3600);
        for shard in 0..8 {
            assert_eq!(
                note_rejection_in(&map, shard_key(shard), window, 64),
                Some(0),
                "shard {shard} is a different disagreement"
            );
        }
        assert_eq!(map.len(), 8);
    }

    /// Bytes we cannot check are never simply accepted when the origin is
    /// reachable — that is what let a corrupt shard spread between peers.
    #[test]
    fn an_uncheckable_shard_is_fetched_from_the_origin_instead() {
        assert_eq!(classify(false, true, false), A::FetchFromOrigin);
        // The second argument means the fetch will actually happen. When it
        // cannot (auto-manage off, so nothing performs the fallback), the copy
        // in hand is kept rather than discarded for nothing.
        assert_eq!(classify(false, false, false), A::AcceptUnchecked);
        // With a hash present the origin is irrelevant — check locally.
        assert_eq!(classify(true, true, false), A::Verify);
        assert_eq!(classify(true, false, false), A::Verify);
        // No hash AND no origin: accepting is the only way such a model can be
        // acquired, but it must be reported as unchecked, never as verified.
        assert_eq!(classify(false, false, false), A::AcceptUnchecked);
    }

    /// A vision encoder from a peer is checked against the origin's pin or
    /// refused (#422): never taken on trust, never sent to the byte-range
    /// origin fetch, which has nothing to fetch for it.
    #[test]
    fn a_vision_encoder_with_no_pin_is_refused_not_taken_on_trust() {
        assert_eq!(classify(false, true, true), A::Refuse);
        assert_eq!(classify(false, false, true), A::Refuse);
        assert_eq!(classify(true, true, true), A::Verify);
        assert_eq!(classify(true, false, true), A::Verify);

        // The pin is what it is checked against.
        let mut manifest = test_manifest();
        let sentinel = crate::types::MMPROJ_SHARD_INDEX;
        assert!(super::expected_part(&manifest, sentinel).is_none());
        manifest.mmproj = Some(pin(7));
        let expected = super::expected_part(&manifest, sentinel).expect("pinned");
        assert_eq!((expected.size_bytes, expected.hash), (700, [7u8; 32]));
        assert_eq!(super::expected_part(&manifest, 0).map(|s| s.index), Some(0));
    }

    /// A part whose manifest gives it more than twice the cut size is taken
    /// at that size (2026-12-17: the 70B's output-head part, 1.41 GB, was
    /// refused at 1 GiB from every holder); a claim past the manifest's
    /// size, or past the ceiling, is refused; without a manifest the cut-only
    /// bound stands; a claim under it never reads the manifest.
    #[test]
    fn a_part_is_bounded_by_its_manifests_size_not_only_the_cut() {
        const HEAD: u64 = 1_405_992_960;
        let cut = crate::model::canonical::CANONICAL_SHARD_SIZE_BYTES * 2;
        let mut manifest = test_manifest();
        manifest.shards[0].size_bytes = HEAD;
        let with = || Some(manifest.clone());
        assert_eq!(super::part_claim_past_its_bound(HEAD, 0, with), None);
        assert_eq!(
            super::part_claim_past_its_bound(HEAD + 1, 0, with),
            Some(HEAD)
        );
        // Another part of the same model: the manifest gives it nothing.
        assert_eq!(super::part_claim_past_its_bound(HEAD, 9, with), Some(cut));
        assert_eq!(
            super::part_claim_past_its_bound(HEAD, 0, || None),
            Some(cut)
        );
        // Never stricter than the cut-only bound, never past the ceiling.
        manifest.shards[0].size_bytes = 1024;
        let small = || Some(manifest.clone());
        assert_eq!(super::part_claim_past_its_bound(cut, 0, small), None);
        manifest.shards[0].size_bytes = super::MOST_PART_BYTES * 4;
        let huge = || Some(manifest.clone());
        assert_eq!(
            super::part_claim_past_its_bound(super::MOST_PART_BYTES + 1, 0, huge),
            Some(super::MOST_PART_BYTES)
        );
        assert_eq!(
            super::part_claim_past_its_bound(cut, 0, || -> Option<ModelManifest> {
                panic!("a claim under the cut-only bound reads no manifest")
            }),
            None
        );
    }

    fn pin(byte: u8) -> crate::types::MmprojInfo {
        crate::types::MmprojInfo {
            size_bytes: byte as u64 * 100,
            hash: [byte; 32],
            sha256: [byte; 32],
        }
    }

    /// The pin is kept as a part's hash is (#422): over none, over a stranger's
    /// contradicting one, never past this node's own origin fetch, and never
    /// when empty or past the cap.
    #[test]
    fn a_known_vision_encoder_pin_is_kept_as_a_parts_hash_is() {
        use super::keep_known_vision_encoder as keep;
        let known = {
            let mut m = test_manifest();
            m.mmproj = Some(pin(1));
            m
        };
        let with = |p: Option<crate::types::MmprojInfo>| {
            let mut m = test_manifest();
            m.mmproj = p;
            m
        };

        // An older node re-gossips the manifest without the field.
        let mut m = with(None);
        assert!(!keep(&mut m, Some(&known), false, None));
        assert_eq!(m.mmproj, Some(pin(1)));

        // A stranger's contradicting pin is set aside.
        let mut m = with(Some(pin(2)));
        assert!(keep(&mut m, Some(&known), false, None));
        assert_eq!(m.mmproj, Some(pin(1)));

        // A different build's encoder is its own.
        let mut m = with(Some(pin(2)));
        assert!(!keep(&mut m, Some(&known), true, None));
        assert_eq!(m.mmproj, Some(pin(2)));

        // This node's own origin fetch outranks every gossiped pin.
        let mut m = with(Some(pin(2)));
        assert!(!keep(&mut m, Some(&known), false, Some([2u8; 32])));
        assert_eq!(m.mmproj, Some(pin(2)));
        let mut m = with(Some(pin(3)));
        assert!(keep(&mut m, None, false, Some([2u8; 32])));
        assert_eq!(m.mmproj, None);

        // First sight: taken, unless it is no pin at all.
        let mut m = with(Some(pin(2)));
        assert!(!keep(&mut m, None, false, None));
        assert_eq!(m.mmproj, Some(pin(2)));
        let mut too_big = pin(2);
        too_big.size_bytes = super::MAX_VISION_ENCODER_BYTES + 1;
        let mut m = with(Some(too_big));
        assert!(keep(&mut m, None, false, None));
        assert_eq!(m.mmproj, None);
        let mut m = with(Some(crate::types::MmprojInfo {
            hash: [0u8; 32],
            ..pin(2)
        }));
        assert!(keep(&mut m, None, false, None));
        assert_eq!(m.mmproj, None);
    }

    /// The pin travels under a key v0.3.276 ignores (#422): under `mmproj` that
    /// release makes it a download candidate it cannot fetch, every pass.
    #[test]
    fn a_pinned_vision_encoder_travels_under_a_key_older_nodes_ignore() {
        let mut manifest = test_manifest();
        manifest.mmproj = Some(pin(4));
        let json = serde_json::to_value(&manifest).unwrap();
        assert!(json.get("mmproj").is_none(), "{json}");
        assert!(json.get("vision_encoder").is_some(), "{json}");
        let back: crate::types::ModelManifest = serde_json::from_value(json).unwrap();
        assert_eq!(back.mmproj, Some(pin(4)));
    }

    use super::is_backup_artifact_id;
    use crate::types::*;

    #[test]
    fn backup_artifact_ids_are_rejected() {
        // The exact name from the raw-pc report, plus common copy suffixes.
        assert!(is_backup_artifact_id(
            "meta-llama-3.1-8b-instruct-q4-k-m.FULLBACKUP"
        ));
        assert!(is_backup_artifact_id("some-model.old"));
        assert!(is_backup_artifact_id("some-model.bak"));
        assert!(is_backup_artifact_id("some-model.backup"));
        assert!(is_backup_artifact_id("some-model.orig"));
        assert!(is_backup_artifact_id("some-model.COPY")); // case-insensitive
        assert!(is_backup_artifact_id("some-model.tmp"));
        assert!(is_backup_artifact_id("some-model~"));
        assert!(is_backup_artifact_id("some model copy"));
        assert!(is_backup_artifact_id("some-model-copy"));
        assert!(is_backup_artifact_id("some-model(copy)"));
    }

    #[test]
    fn real_model_ids_are_kept() {
        // Real ids carry dots from their source filename — the last segment is a
        // quant tag, not a backup keyword — and must never be caught.
        assert!(!is_backup_artifact_id("tinyllama-1.1b-chat-v1.0.q4-k-m"));
        assert!(!is_backup_artifact_id("qwen2.5-0.5b-instruct-fp16"));
        assert!(!is_backup_artifact_id("meta-llama-3.1-8b-instruct-q4-k-m"));
        assert!(!is_backup_artifact_id("llama-3.2-3b-instruct-q4-k-m"));
        assert!(!is_backup_artifact_id("gemma-2-2b-it-q4-k-m"));
        assert!(!is_backup_artifact_id("")); // empty is not an artifact
    }

    pub(super) fn test_manifest() -> ModelManifest {
        ModelManifest {
            id: ModelId("test-model".into()),
            name: "Test Model".into(),
            architecture: ModelArchitecture::Llama,
            num_layers: 2,
            num_params_billions: 0.001,
            quantization: Quantization::Q4KM,
            total_size_bytes: 1024,
            shard_count: 1,
            shards: vec![ShardInfo {
                index: 0,
                layer_range: (0, 2),
                size_bytes: 1024,
                hash: [0u8; 32],
                tensors: vec![],
            }],
            tokenizer_hash: [0u8; 32],
            manifest_hash: [0u8; 32],
            publisher: NodeId([0u8; 32]),
            publish_date: chrono::Utc::now(),
            license: "MIT".into(),
            mmproj: None,
            context_length: None,
            header: None,
        }
    }

    #[test]
    fn compute_hash_is_deterministic() {
        let manifest = test_manifest();
        let hash1 = manifest.compute_hash();
        let hash2 = manifest.compute_hash();
        assert_eq!(hash1, hash2);
    }

    #[test]
    fn save_and_load_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let mut manifest = test_manifest();
        manifest.manifest_hash = manifest.compute_hash();

        manifest.save_to_dir(dir.path()).unwrap();
        let loaded = ModelManifest::load_from_dir(dir.path()).unwrap();

        assert_eq!(loaded.id, manifest.id);
        assert_eq!(loaded.name, manifest.name);
        assert_eq!(loaded.shard_count, manifest.shard_count);
    }

    #[test]
    fn verify_hash_with_correct_hash() {
        let mut manifest = test_manifest();
        manifest.manifest_hash = manifest.compute_hash();
        assert!(manifest.verify_hash().is_ok());
    }

    #[test]
    fn verify_hash_with_zero_hash_allowed() {
        let manifest = test_manifest(); // manifest_hash is all zeros
                                        // Zero hash should be allowed (manifest not yet signed)
        assert!(manifest.verify_hash().is_ok());
    }

    #[test]
    fn verify_hash_with_wrong_nonzero_hash() {
        let mut manifest = test_manifest();
        manifest.manifest_hash = [1u8; 32]; // non-zero but wrong
        let result = manifest.verify_hash();
        assert!(result.is_err());
    }

    #[test]
    fn verify_hash_strict_rejects_zero_hash() {
        // A network-received manifest with an unsigned zero hash must
        // be rejected by the strict path; the lenient `verify_hash`
        // accepts zero (for local pre-signing flows).
        let manifest = test_manifest();
        assert_eq!(manifest.manifest_hash, [0u8; 32]);
        assert!(manifest.verify_hash().is_ok());
        assert!(
            manifest.verify_hash_strict().is_err(),
            "strict path must reject unsigned (zero) hash"
        );
    }

    #[test]
    fn verify_hash_strict_rejects_wrong_nonzero_hash() {
        let mut manifest = test_manifest();
        manifest.manifest_hash = [1u8; 32];
        let err = manifest
            .verify_hash_strict()
            .expect_err("wrong hash must be rejected");
        // Verify the error type is ShardIntegrity (mapped to 404 for the API).
        assert!(matches!(
            err,
            crate::error::SwarmError::ShardIntegrity { .. }
        ));
    }

    #[test]
    fn verify_hash_strict_accepts_correct_hash() {
        let mut manifest = test_manifest();
        manifest.manifest_hash = manifest.compute_hash();
        assert!(manifest.verify_hash_strict().is_ok());
    }

    #[test]
    fn shard_path_format() {
        let store = crate::model::shard::ShardStore::new(std::path::Path::new("/data"));
        let path = store.shard_path(&crate::types::ModelId("llama3-70b".into()), 5);
        assert_eq!(
            path.to_string_lossy(),
            "/data/models/llama3-70b/shard_005.bin"
        );
    }
}

#[cfg(test)]
mod wire_roundtrip_tests {
    use super::*;

    /// A manifest that has crossed the wire must still verify.
    ///
    /// `compute_hash` folds in `publish_date.to_rfc3339()`, and the gossip path
    /// is `serde_json`. If that round trip does not preserve the timestamp
    /// exactly, every manifest a peer sends fails `verify_hash_strict` on
    /// arrival and the model becomes undiscoverable through gossip — while
    /// verifying perfectly on the node that built it.
    #[test]
    fn a_manifest_still_verifies_after_a_json_round_trip() {
        let mut m = super::tests::test_manifest();
        // A timestamp with sub-second precision, which is what `Utc::now()`
        // produces and therefore what a real publisher stamps.
        m.publish_date = chrono::DateTime::from_timestamp_nanos(1_788_659_061_123_456_789);
        m.manifest_hash = m.compute_hash();
        m.verify_hash_strict().expect("must verify before the wire");

        let wire = serde_json::to_vec(&m).expect("serialize");
        let back: crate::types::ModelManifest = serde_json::from_slice(&wire).expect("deserialize");

        assert_eq!(
            back.publish_date, m.publish_date,
            "the timestamp did not survive the wire"
        );
        assert_eq!(
            hex::encode(back.compute_hash()),
            hex::encode(m.compute_hash()),
            "the manifest hashes to something different after a round trip, so a \
             peer would reject a manifest its publisher considers valid"
        );
        back.verify_hash_strict()
            .expect("a manifest that crossed the wire must still verify");
    }
}

#[cfg(test)]
mod concurrent_save_tests {
    use super::*;
    use crate::types::ModelManifest;

    /// Ten shards of one model finishing at once is the everyday case — each
    /// completed HuggingFace download updates its own hash from its own task,
    /// and `auto_manage/download.rs` says so in a comment. They all staged to
    /// one `manifest.json.tmp`, so two `fs::write`s with `O_TRUNC` could
    /// interleave into it and then both rename, promoting a mix of two JSON
    /// documents. A manifest that will not parse means the model is skipped
    /// entirely at startup.
    ///
    /// The assertion is on the property that matters: whatever ends up at
    /// `manifest.json` parses, every time.
    #[test]
    fn concurrent_saves_never_leave_an_unparseable_manifest() {
        let dir = tempfile::tempdir().unwrap();
        let base = super::tests::test_manifest();

        std::thread::scope(|scope| {
            for n in 0..10u32 {
                let dir = dir.path();
                let mut m = base.clone();
                // Make each writer's document a different length, so an
                // interleaved write is far more likely to be caught.
                m.name = format!("{}{}", base.name, "x".repeat(n as usize * 64));
                scope.spawn(move || {
                    for _ in 0..20 {
                        m.save_to_dir(dir).expect("save");
                        // Read back from under the other writers.
                        ModelManifest::load_from_dir(dir).expect("manifest.json must always parse");
                    }
                });
            }
        });

        ModelManifest::load_from_dir(dir.path()).expect("the final manifest must parse");
    }

    /// Every save stages under its own name, and takes that name with it —
    /// a model directory must not fill up with abandoned staging files.
    #[test]
    fn saving_leaves_no_staging_files_behind() {
        let dir = tempfile::tempdir().unwrap();
        let m = super::tests::test_manifest();
        for _ in 0..5 {
            m.save_to_dir(dir.path()).expect("save");
        }
        let strays: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().to_string())
            .filter(|n| n.ends_with(".tmp"))
            .collect();
        assert!(strays.is_empty(), "staging files left behind: {strays:?}");
    }
}
