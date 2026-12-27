use crate::error::ApiError;

mod cancel;
mod download;
mod probe;
mod progress;
mod search;
mod shards;
mod source;

pub use cancel::cancel_download;
pub use download::{hf_download, HfDownloadRequest};
pub use probe::{hf_probe, HfProbeParams};
pub use search::{hf_search, HfSearchParams};
pub use shards::{hf_download_shards, HfShardDownloadRequest};
pub use source::hf_source;

/// Count unique peers holding shards of the given model IDs.
///
/// **Deliberately the RAW holder list, not `shard_holders`.** Everything that
/// puts a holder count in front of a person goes through the filtered accessor
/// — a holder on a different GGUF build cannot send us bytes we would accept
/// (`docs/invariants/network.md` § "A holder record names a BUILD"). This one
/// answers a different question: how many copies of a model exist in the swarm
/// at all, for an HF search or probe result the user has NOT downloaded yet.
/// There a different build is still a real copy, and filtering would report 0
/// replicas for a model three peers have — less true, not more.
///
/// It is also a no-op in the case it is actually used: with no local manifest
/// the expected build tag is `BUILD_TAG_UNKNOWN`, which never conflicts.
pub(super) fn count_unique_shard_holders(
    registry: &crate::model::registry::ModelRegistry,
    model_ids: &[crate::types::ModelId],
) -> usize {
    // Every build, but only holders on their own word: a DHT provider record
    // names a place to ask, never a copy (#177, 2026-11-22).
    let mut unique = std::collections::HashSet::new();
    for (shard_id, holders) in registry.all_shard_entries() {
        if model_ids.contains(&shard_id.model_id) {
            for h in holders {
                if registry.holder_on_its_word(&shard_id, &h) {
                    unique.insert(h);
                }
            }
        }
    }
    unique.len()
}

/// SEC: Validate HuggingFace repo_id format — delegates to the canonical validator.
pub(super) fn is_valid_hf_repo_id(repo_id: &str) -> bool {
    crate::model::huggingface::validate_hf_repo_id(repo_id).is_ok()
}

/// Convert a GGUF filename to a model ID slug — `model::canonical` owns the
/// rule, because the canonical-upload check must derive exactly what this does.
pub(super) fn gguf_filename_to_model_id(filename: &str) -> String {
    crate::model::canonical::model_id_for_gguf_filename(filename)
}

/// Validate HF repo_id and filename inputs, returning ApiError on failure.
///
/// Path-traversal safety: rejects `..`, a hidden name and any
/// non-allowlisted character (`huggingface::is_a_repo_file`). A filename may
/// name a folder of the repository, so it is an address and never a path here:
/// what reaches the disk is the model's own directory and the parts' own names.
/// Every handler in `admin_hf/` calls this first.
pub(super) fn validate_hf_inputs(repo_id: &str, filename: &str) -> Result<(), ApiError> {
    if repo_id.is_empty() || filename.is_empty() {
        return Err(ApiError(crate::error::SwarmError::Validation(
            "repo_id and filename are required".into(),
        )));
    }
    if !is_valid_hf_repo_id(repo_id) {
        return Err(ApiError(crate::error::SwarmError::Validation(
            "Invalid repo_id format. Expected: owner/repo (alphanumeric, hyphens, dots, underscores)"
                .into(),
        )));
    }
    if !crate::model::huggingface::is_a_repo_file(filename) {
        return Err(ApiError(crate::error::SwarmError::Validation(
            "Invalid filename. Must be letters, digits, hyphens, dots and underscores, ending in \
             .gguf. A file in a folder of the repository is written with the folder in front, and \
             must name its quantisation itself (Q4_K_M/model-Q4_K_M.gguf)"
                .into(),
        )));
    }
    use crate::model::huggingface::several_files::piece_of;
    if let Some(piece) = piece_of(filename).filter(|piece| piece.number != 1) {
        return Err(ApiError(crate::error::SwarmError::Validation(format!(
            "This is file {} of a model that comes in {}. Name the first, {}, and all of them \
             are used.",
            piece.number,
            piece.of,
            piece.name_of(1)
        ))));
    }
    Ok(())
}

/// The answer to a failed probe, for both endpoints that probe (`hf/probe`,
/// `hf/download-shards`) — by [`crate::model::huggingface::probe_failure`]:
/// a wrong name is 404, a build this engine cannot read is 400 with what to
/// choose instead, and only HuggingFace's own trouble is 502. Answered 502,
/// a file in an unreadable quantization read as "HuggingFace is broken, try
/// again" — advice that can never work.
pub(super) fn probe_failure_error(message: &str) -> ApiError {
    use crate::model::huggingface::ProbeFailure;
    let detail = crate::api::scrub_truncate_error(message);
    ApiError(match crate::model::huggingface::probe_failure(message) {
        ProbeFailure::NoSuchFile => crate::error::SwarmError::NotFound(detail),
        ProbeFailure::UnreadableFile => crate::error::SwarmError::Validation(detail),
        ProbeFailure::Upstream => crate::error::SwarmError::ProviderError {
            status: 502,
            body: format!("HuggingFace probe failed: {detail}"),
        },
    })
}

/// Extract EOS token IDs from a GGUF file, with architecture-specific fallbacks.
pub(super) fn extract_eos_token_ids(path: &std::path::Path, arch: &str) -> Vec<u32> {
    match crate::inference::split::GgufTokenizerMeta::from_gguf_file(path) {
        Ok(tok) => tok.eos_tokens_with_arch_fallback(arch),
        // An unreadable GGUF says nothing about where the model ends its turn,
        // and Llama-2's id 2 is an ordinary token in every later family.
        Err(_) => Vec::new(),
    }
}
