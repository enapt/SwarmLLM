// ── Split model entry with LRU tracking ──

use candle_core::Tensor;

/// Fallback EOS token IDs covering major architectures when GGUF metadata is unavailable.
/// 2=LLaMA `</s>`, 107=Gemma `<end_of_turn>`, 32000=Mistral/Mixtral `</s>`.
const FALLBACK_EOS_TOKEN_IDS: &[u32] = &[2, 107, 32000];

/// Key type for split_models DashMap: (model_id, layer_start, layer_end).
pub type SplitModelKey = (crate::types::ModelId, usize, usize);

/// Metadata entry for a loaded model segment.
///
/// GPU memory lives in a worker subprocess managed by `ModelProcessPool`.
/// This struct holds only lightweight metadata for routing and token decoding.
pub struct SplitModelEntry {
    pub last_used: std::sync::atomic::AtomicU64,
    /// Estimated VRAM usage in MB for this model segment.
    pub estimated_vram_mb: u64,
    /// True if this entry has both embedding (first) and output head (last) — i.e., all layers.
    pub is_complete: bool,
    /// Cached EOS token IDs for lock-free sampling.
    pub eos_tokens: Vec<u32>,
    /// EOS token string (e.g., "<|endoftext|>").
    pub eos_token_str: String,
    /// BOS token string (e.g., `"<s>"`).
    pub bos_token: String,
    /// Chat template from GGUF metadata (Jinja2 format).
    pub cached_chat_template: Option<String>,
    /// Its words, for writing the reply of a split led from here.
    pub vocab: std::sync::Arc<VocabularyOnDemand>,
    /// Layer range this entry covers.
    pub layer_start: usize,
    pub layer_end: usize,
}

/// A model's vocabulary, read off its header the first time a reply is written
/// from it here and kept from then on. Only a split's coordinator writes words
/// in the daemon, and only of the models it leads; until 2026-12-28 a start read
/// every held model's, and each request copied its 128,000 strings.
#[derive(Default)]
pub struct VocabularyOnDemand {
    header: std::path::PathBuf,
    words: std::sync::OnceLock<std::sync::Arc<Vec<String>>>,
}

impl VocabularyOnDemand {
    /// The vocabulary of the model whose header is at `path`.
    pub fn of(path: &std::path::Path) -> Self {
        Self {
            header: path.to_path_buf(),
            words: std::sync::OnceLock::new(),
        }
    }

    /// The words by token id; empty where the header names none. A header that
    /// cannot be read this time is read again the next: kept, one refused open
    /// would leave every later reply without a word.
    pub fn words(&self) -> std::sync::Arc<Vec<String>> {
        if let Some(words) = self.words.get() {
            return words.clone();
        }
        match super::gguf_meta::vocabulary_of(&self.header) {
            Ok(words) => self.words.get_or_init(|| words.into()).clone(),
            Err(e) => {
                tracing::warn!(
                    header = %self.header.display(),
                    error = %e,
                    "Could not read a model's words off its header; the next reply tries again"
                );
                Default::default()
            }
        }
    }
}

impl SplitModelEntry {
    fn now_secs() -> u64 {
        crate::types::unix_now_secs()
    }

    /// Build a metadata entry from a GGUF header file on disk, without loading model weights.
    /// Used when routing inference to worker subprocesses.
    pub fn from_header(
        header_path: &std::path::Path,
        layer_start: usize,
        layer_end: usize,
        is_first: bool,
        is_last: bool,
        vram_estimate_mb: u64,
    ) -> Self {
        let (cached_chat_template, bos_token, eos_token_str, mut eos_tokens) =
            match super::gguf_meta::HeaderCache::of_this_process().read(header_path) {
                Ok(header) => {
                    let (template, bos, eos) = header.template_bos_eos.clone();
                    (template, bos, eos, header.end_of_reply_ids.clone())
                }
                Err(_) => (None, String::new(), String::new(), Vec::new()),
            };
        if eos_tokens.is_empty() {
            eos_tokens = FALLBACK_EOS_TOKEN_IDS.to_vec();
        }

        Self {
            last_used: std::sync::atomic::AtomicU64::new(Self::now_secs()),
            estimated_vram_mb: vram_estimate_mb,
            is_complete: is_first && is_last,
            eos_tokens,
            eos_token_str,
            bos_token,
            cached_chat_template,
            vocab: std::sync::Arc::new(VocabularyOnDemand::of(header_path)),
            layer_start,
            layer_end,
        }
    }

    /// Touch this entry to update its last-used time.
    pub fn touch(&self) {
        self.last_used
            .store(Self::now_secs(), std::sync::atomic::Ordering::Relaxed);
    }

    /// Get the last-used timestamp in seconds since epoch.
    pub fn last_used_secs(&self) -> u64 {
        self.last_used.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// A single item in a batched forward pass (used internally by SplitModel::forward_batch).
pub struct BatchItem<'a> {
    /// Input tensor for this request.
    pub input: &'a Tensor,
    /// Sequence position for RoPE and KV-cache.
    pub index_pos: usize,
    /// Request ID for per-request KV-cache isolation.
    pub request_id: &'a str,
}

// A `split_models` sum used to live here, and the budget in
// `auto_manage::scan` was charged from it. Its own doc called it "a
// registration figure, not a residency figure" and named
// `ModelProcessPool::vram_committed_mb` as the residency one; the budget used
// it anyway, so it filled at scan time with memory nothing held and never fell
// (`docs/FUTURE_WORK.md` #55). `SharedState::committed_memory_mb` asks the pool
// instead. Do not reintroduce a budget charged by this map — every entry in it
// is a GGUF header read from disk, not a loaded model.

/// Bound the split-model METADATA cache to `max_entries`, least-recently-used
/// first. Entries whose model has an active pipeline are kept.
///
/// Returns the keys removed so the caller can synchronise the secondary
/// `split_model_index` (without this, the index Vec accumulates stale
/// `(layer_start, layer_end)` tuples indefinitely — readers compensate with a
/// `split_models.contains_key` check per range, but every check pays for the
/// stale entries until daemon restart).
///
/// **This replaced a VRAM-budget eviction, and the difference is the whole
/// point.** A `SplitModelEntry` is metadata read out of `gguf_header.bin`; it
/// occupies no device memory, and the weights it describes belong to a worker
/// subprocess that `ModelProcessPool` admits, charges and reclaims. Enforcing a
/// graphics budget here made a SECOND accountant for one card — with a
/// different estimate (weights only, against the pool's weights + KV), a
/// different in-flight oracle (`active_pipelines`, which per gotcha #194 cannot
/// see peer-served work or the split fast path), and no idle floor at all. It
/// evicted a model that had answered a request three seconds earlier;
/// `ModelProcessPool::free_vram_for_admission` refuses to touch one used inside
/// the last minute. Ollama's scheduler is the same shape and keeps one owner:
/// a single centralised free-space tracker, victims chosen by refCount then
/// keep-alive then last-used.
///
/// **Do not restore the unload that used to hang off this.** It was added
/// (2026-07-21) because evicting an entry was *supposed* to free graphics
/// memory and did not, so the budget was enforced against a phantom. That
/// premise is gone: this no longer claims to free anything, and the pool frees
/// on its own schedule (`free_vram_for_admission` on demand,
/// `try_idle_vram_unload` on the timer, which runs outside the auto-manage
/// gate). Trimming an entry that is still wanted now costs a re-read of the
/// header — `ensure_split_model_entry` rebuilds it — rather than a killed
/// worker.
pub fn trim_split_model_cache(
    split_models: &dashmap::DashMap<SplitModelKey, SplitModelEntry>,
    active_pipelines: &dashmap::DashMap<uuid::Uuid, crate::types::PipelineAssignment>,
    max_entries: usize,
) -> Vec<SplitModelKey> {
    if split_models.len() <= max_entries {
        return Vec::new();
    }

    let active_model_ids: std::collections::HashSet<crate::types::ModelId> = {
        let mut ids = std::collections::HashSet::new();
        for entry in active_pipelines.iter() {
            for seg in &entry.value().segments {
                ids.insert(seg.shard_id.model_id.clone());
            }
        }
        ids
    };

    let mut candidates: Vec<(SplitModelKey, u64)> = split_models
        .iter()
        .filter(|e| !active_model_ids.contains(&e.key().0))
        .map(|e| (e.key().clone(), e.value().last_used_secs()))
        .collect();
    candidates.sort_by_key(|(_key, last_used)| *last_used);

    let mut removed = Vec::new();
    for (key, _last_used) in candidates {
        if split_models.len() <= max_entries {
            break;
        }
        if split_models.remove(&key).is_some() {
            removed.push(key);
        }
    }
    removed
}
