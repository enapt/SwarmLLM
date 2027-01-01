//! HuggingFace API client: search, download, probe, byte-range shard fetching.

pub(crate) mod block_drafter;
mod download;
mod landing;
pub(crate) mod popular;
mod private_types;
mod probe;
pub(crate) mod purpose;
mod search;
pub(crate) mod several_files;
mod shards;
pub(crate) mod vision_encoder;
pub mod watcher;

pub use download::{download_model, download_url};
pub(crate) use probe::download_side_file;
pub use probe::{
    download_gguf_header, download_sidecar_tensors, ensure_gguf_header, file_hashes_to,
    hf_failure_log_level, probe_failure, probe_failure_is_user_fixable, probe_for_parts,
    probe_gguf_file, probe_public_upload, read_public_range, PartsProbe, ProbeFailure,
};
pub use search::{
    cannot_host, extract_quant_tag, file_for_quant, is_a_last_resort, is_the_model_file,
    makers_pick, quant_is_unreadable, search_gguf_models, CannotHost, FileChoice,
};
pub use shards::{download_shard, parse_retry_after, DownloadedPart};
pub use watcher::{
    is_trusted_publisher, trusted_publisher_count, trusted_publisher_position, HfTrendingEntry,
    HfTrendingSnapshot, HfWatcher,
};

/// Size of the GGUF header probe download (16 MB).
/// Most GGUF headers are <10MB; 16MB gives margin for large vocab models.
const GGUF_HEADER_PROBE_SIZE: u64 = 16 * 1024 * 1024;
/// Gap tolerance for coalescing byte-range requests (4MB).
const BYTE_RANGE_COALESCE_GAP: u64 = 4 * 1024 * 1024;
/// HTTP connect timeout for HuggingFace API/download requests.
const HF_CONNECT_TIMEOUT_SECS: u64 = 15;
/// HTTP total timeout for metadata/probe requests.
const HF_METADATA_TIMEOUT_SECS: u64 = 120;
/// How long a shard download may go SILENT before we give up.
///
/// Was a *total* one-hour timeout, which sets an implicit minimum connection
/// speed: a 512 MB shard has to average ~145 KB/s to finish inside it, and a
/// user below that could never complete the download no matter how many times
/// they retried. Measuring silence bounds a stalled transfer without punishing
/// a slow one. Per-shard backoff already handles a source that keeps failing.
const HF_DOWNLOAD_STALL_SECS: u64 = 120;

/// Shared HTTP client for metadata/search/probe requests (short timeout).
static HF_META_CLIENT: std::sync::LazyLock<reqwest::Client> = std::sync::LazyLock::new(|| {
    crate::http::build_client(|b| {
        b.connect_timeout(std::time::Duration::from_secs(HF_CONNECT_TIMEOUT_SECS))
            .timeout(std::time::Duration::from_secs(HF_METADATA_TIMEOUT_SECS))
    })
});

/// Shared HTTP client for large file downloads (long timeout, connection pooling).
static HF_DOWNLOAD_CLIENT: std::sync::LazyLock<reqwest::Client> = std::sync::LazyLock::new(|| {
    crate::http::build_client(|b| {
        b.connect_timeout(std::time::Duration::from_secs(HF_CONNECT_TIMEOUT_SECS))
            .read_timeout(std::time::Duration::from_secs(HF_DOWNLOAD_STALL_SECS))
    })
});

/// SEC: Validate HuggingFace repo ID format to prevent SSRF via crafted repo_id.
pub(crate) fn validate_hf_repo_id(repo_id: &str) -> Result<(), String> {
    let parts: Vec<&str> = repo_id.split('/').collect();
    if parts.len() != 2 {
        return Err(format!("Invalid HuggingFace repo ID: {repo_id}"));
    }
    for p in &parts {
        if p.is_empty()
            || p.len() > 96
            || !p
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.')
        {
            return Err(format!("Invalid HuggingFace repo ID: {repo_id}"));
        }
        if *p == ".." || *p == "." {
            return Err(format!("Invalid HuggingFace repo ID: {repo_id}"));
        }
    }
    Ok(())
}

/// May `filename`, a path inside a HuggingFace repository, name a model file
/// this node fetches? The one check on a name before it goes into an address,
/// a model id or a log — a person's (`api::admin_hf`), a peer's
/// (`HfSourceGossip`) and a listing's (`popular::pick_file`) alike. Folders
/// are allowed since #404 (3), most models in several files being kept in one:
/// plain names, none of them hidden or `..`. A file in one names its own
/// quantisation: a model's id is made from the file's name alone, so
/// `Q4_K_M/model.gguf` and `Q8_0/model.gguf` would be one model here. **Never a
/// path on this disk**: a model's parts have names of their own.
pub fn is_a_repo_file(filename: &str) -> bool {
    const MOST_FOLDERS: usize = 4;
    let plain = |name: &str| {
        !name.is_empty()
            && !name.starts_with('.')
            && !name.contains("..")
            && name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    };
    filename.len() <= 256
        && filename.ends_with(".gguf")
        && filename.split('/').count() <= MOST_FOLDERS + 1
        && filename.split('/').all(plain)
        && (!filename.contains('/') || extract_quant_tag(filename).is_some())
}

/// Is `filename` one file at the top of its repository — the only kind releases
/// up to v0.3.363 can take? It comes before one in a folder or in several files
/// wherever a repository or the swarm (`model::canonical`) has both, so those
/// releases and this one choose alike.
pub(crate) fn is_one_file_at_the_top(filename: &str) -> bool {
    !filename.contains('/') && several_files::piece_of(filename).is_none()
}

/// Apply auth + user-agent headers to a reqwest builder.
fn hf_headers(builder: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
    let b = builder.header("User-Agent", "SwarmLLM/0.1");
    if let Some(token) = crate::config::hf_api_token() {
        b.header("Authorization", format!("Bearer {token}"))
    } else {
        b
    }
}

#[derive(Debug, Clone)]
pub struct HfModelResult {
    pub repo_id: String,
    pub filename: String,
    pub size_bytes: u64,
    pub downloads: u64,
    pub likes: u64,
    /// The repo's own metadata says it holds an embedding or ranking model
    /// ([`is_embedding_repo`]).
    pub embedding: bool,
    /// The model family HuggingFace read off the repo's GGUF header
    /// (`gguf.architecture`, the same reply that lists the files); `None`
    /// where it named none.
    pub architecture: Option<String>,
}

/// HuggingFace tasks a model that cannot write replies is filed under:
/// embeddings, similarity, reranking and classification.
const NOT_CHAT_TASKS: &[&str] = &[
    "feature-extraction",
    "sentence-similarity",
    "text-ranking",
    "text-classification",
];

/// Does a repo's HuggingFace metadata say it holds an embedding (or ranking)
/// model rather than one that writes replies?
///
/// The pipeline tag decides when there is one: `Qwen/Qwen3-Embedding-0.6B`
/// is `feature-extraction` while also tagged `text-generation`, and a
/// speculative drafter is `text-generation` while also tagged
/// `feature-extraction`. Without one — `Qwen/Qwen3-Embedding-0.6B-GGUF` has
/// none — an embedding task among the tags decides, unless a generation task
/// is there too. The header settles it once the file is fetched
/// (`GgufTensorMeta::refusal`); this keeps such a model out of the lists a
/// person picks a chat model from before then (field report 2026-10-15).
pub fn is_embedding_repo(pipeline_tag: Option<&str>, tags: &[String]) -> bool {
    match pipeline_tag {
        Some(task) => NOT_CHAT_TASKS.contains(&task),
        None => {
            let tagged = |tasks: &[&str]| tags.iter().any(|t| tasks.contains(&t.as_str()));
            tagged(NOT_CHAT_TASKS) && !tagged(&["text-generation", "conversational"])
        }
    }
}

/// The quantisation a download of a repo offering `filenames` would take,
/// by the search's rule (`api::admin_hf::search`): Q4_K_M, else a Q4, else —
/// with no sizes to compare — the lightest offered (`capacity_plan::
/// bits_per_weight`), of the files this node could host ([`cannot_host`]); a
/// format of one to three bits only where nothing else is, and then the
/// heaviest ([`is_a_last_resort`]). Before all of it, a file the repository's makers
/// fitted to its format ([`makers_pick`]).
/// A projector file is not a quantisation of the model ([`is_the_model_file`]). The
/// trending list estimated every repo as Q4_K_M, so a repo offering only Q8_0
/// read 337 MB there and 609.5 MB in the search (field report 2026-10-15).
pub fn offered_quant<'a>(filenames: impl IntoIterator<Item = &'a str>) -> Option<String> {
    let filenames: Vec<&str> = filenames
        .into_iter()
        .filter(|f| f.ends_with(".gguf"))
        .collect();
    let quants: Vec<String> = filenames
        .iter()
        .copied()
        .filter(|f| is_the_model_file(f))
        .filter(|f| cannot_host(f).is_none())
        .filter_map(extract_quant_tag)
        .collect();
    let weighed = |last_resort: bool| {
        let of = move |q: &&String| is_a_last_resort(q) == last_resort;
        quants.iter().filter(of).filter_map(|q| {
            crate::daemon::state::capacity_plan::bits_per_weight(q).map(|b| (b, q.clone()))
        })
    };
    let lightest = || weighed(false).min_by(|a, b| a.0.total_cmp(&b.0));
    let heaviest_of_the_rest = || weighed(true).max_by(|a, b| a.0.total_cmp(&b.0));
    if let Some(picked) = makers_pick(filenames.iter().copied()) {
        return extract_quant_tag(picked);
    }
    quants
        .iter()
        .find(|q| *q == "Q4_K_M")
        .or_else(|| quants.iter().find(|q| q.starts_with("Q4")))
        .cloned()
        .or_else(|| Some(lightest()?.1))
        .or_else(|| quants.iter().find(|q| !is_a_last_resort(q)).cloned())
        .or_else(|| Some(heaviest_of_the_rest()?.1))
        .or_else(|| quants.first().cloned())
}

/// What a model's name carries when its safety training was removed —
/// "abliterated" (the refusal direction ablated out of the weights),
/// "obliterated", "uncensored", "heretic" (tools that ablate it by themselves) — or when it is
/// marked as adult content.
const UNCENSORED_MARKS: &[&str] = &["abliterat", "obliterat", "uncensored", "heretic", "nsfw"];

/// Does `word` of a model's name say its refusals were taken out of the weights,
/// which are otherwise the model's own ([`UNCENSORED_MARKS`], adult content
/// aside: that is trained in)?
fn says_its_refusals_are_gone(word: &str) -> bool {
    let word = word.to_ascii_lowercase();
    word != "nsfw" && UNCENSORED_MARKS.iter().any(|mark| word.starts_with(mark))
}

/// HuggingFace's own mark for such a repo. The Hub shows a warning a person
/// clicks through before the model card: a choice they make, not a ban.
const NOT_FOR_ALL_AUDIENCES: &str = "not-for-all-audiences";

/// Is this a model with its safety training removed, or one marked as adult
/// content — by a name (a model id, a display name or a repo id) and, where
/// known, its HuggingFace tags?
///
/// Such a model is never pre-selected for someone who did not pick it
/// (`SharedState::unchosen_uncensored_model`: `auto` and the chat picker's
/// default) — a fresh node's picker once pre-selected one (field report
/// 2026-10-15). Hosting it follows use like any model (#389 (c)).
/// HuggingFace's own handling of the tag is the model — a click-through, so
/// it is still listed and can still be picked.
pub fn is_uncensored_model(name: &str, tags: &[String]) -> bool {
    let name = name.to_ascii_lowercase();
    UNCENSORED_MARKS.iter().any(|mark| name.contains(mark))
        || tags.iter().any(|t| t == NOT_FOR_ALL_AUDIENCES)
}

#[derive(Debug, Clone)]
pub struct DownloadProgress {
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
}

/// Information about a remote GGUF file needed to plan shard downloads.
#[derive(Debug, Clone)]
pub struct GgufFileInfo {
    pub total_size: u64,
    pub header_size: u64,
    pub tensor_meta: crate::inference::split::GgufTensorMeta,
    pub layouts: Vec<crate::inference::split::LayerShardLayout>,
}

impl GgufFileInfo {
    /// Number of shards (derived from layouts).
    pub fn shard_count(&self) -> u32 {
        self.layouts.len() as u32
    }
}

/// URL-encode a string for use in query parameters.
pub(super) mod urlencoding {
    pub fn encode(s: &str) -> String {
        let mut result = String::new();
        for b in s.bytes() {
            match b {
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                    result.push(b as char);
                }
                _ => {
                    result.push('%');
                    result.push_str(&format!("{:02X}", b));
                }
            }
        }
        result
    }
}

#[cfg(test)]
mod tests;
