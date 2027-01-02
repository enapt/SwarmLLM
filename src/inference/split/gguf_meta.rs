use std::collections::HashMap;
use std::io::Read as IoRead;
use std::path::Path;

use candle_core::quantized::gguf_file;

use crate::error::SwarmError;
use crate::inference::tokenizer::{SpecialTokenSpacing, SplitTokenizer};

/// Sidecar file carrying `token_embd.weight` for weight-tied models.
///
/// A node serving the LAST pipeline segment needs the output head, but for a
/// weight-tied model that tensor physically lives in shard 0 — which that node
/// often does not hold. This file carries the raw tensor bytes so the head can
/// be loaded without shard 0. Written by `extract_sidecar_tensors` and
/// `download_sidecar_tensors`; read back by `ShardReader`.
pub const TIED_OUTPUT_FILENAME: &str = "tied_output_weight.bin";

/// Sidecar file carrying `rope_freqs.weight` — Llama 3.1/3.2's per-dimension
/// RoPE frequency divisors, 256 bytes. It lives in shard 0 like the tied head,
/// and EVERY layer's rotation needs it, so a node serving later layers without
/// shard 0 would otherwise rotate with plain RoPE and drift from the model the
/// longer the conversation (#124).
pub const ROPE_FREQS_FILENAME: &str = "rope_freqs.bin";

/// The GGUF tensor carried by [`ROPE_FREQS_FILENAME`].
pub const ROPE_FREQS_TENSOR: &str = "rope_freqs.weight";

/// One tensor a node may need although it lives in shard 0, and the sidecar
/// file that carries it for a node without shard 0.
pub struct SidecarSpec<'a> {
    /// File name inside the model directory.
    pub filename: &'static str,
    /// What it is, for logs and errors.
    pub what: &'static str,
    /// The GGUF tensor it carries — also how it is found in a PACKED shard's
    /// own tensor table, where its offset is not its GGUF offset.
    pub tensor: &'static str,
    /// Where the tensor sits in the GGUF.
    pub location: &'a TensorLocation,
}

/// Parse a GGUF header from a file on disk.
///
/// **The single way to read a GGUF header off a path**, and the buffering is
/// the whole reason it exists. `gguf_file::Content::read` walks the metadata
/// with many tiny reads — for every string, a length and then its bytes — so
/// handing it a bare `File` turns each of those into a syscall. A 7.8 MB header
/// carrying a 128k-token vocabulary and 280k merges is roughly 820k reads.
///
/// Measured on the live node 2026-08-29 (gotcha #410): `GET /api/admin/models`
/// took 11.2 s of which **9.6 s was kernel time** — the request parses every
/// local model's header, and seven call sites were passing an unbuffered
/// `File`. Optimisation cannot touch that cost, which is why the release binary
/// was no faster than a debug one on this path; only buffering removes it.
/// Direct comparison on one 7.8 MB header: 980 ms unbuffered against 98 ms
/// buffered.
///
/// The capacity is deliberately larger than `BufReader`'s 8 KB default: headers
/// run to several MB, and at 1 MB a whole one costs single-digit syscalls. It
/// is transient — freed when this returns.
///
/// Call sites that already hold the bytes in memory (a `Cursor` over a slice or
/// an mmap) do not need this and must not pay for a second copy;
/// `a_gguf_header_is_never_parsed_straight_off_an_unbuffered_file` in
/// `tests/repo_consistency.rs` recognises exactly those.
pub fn read_gguf_header(path: &Path) -> Result<gguf_file::Content, SwarmError> {
    let file = std::fs::File::open(path).map_err(SwarmError::Io)?;
    let mut reader = std::io::BufReader::with_capacity(GGUF_HEADER_READ_BUFFER_BYTES, file);
    parse_gguf_header(&mut reader)
}

/// Parse a GGUF header from `reader` — [`read_gguf_header`]'s parse, for bytes
/// already read ([`HeaderCache`]'s racy parse hashes the bytes it parses).
fn parse_gguf_header<R: std::io::Read + std::io::Seek>(
    reader: &mut R,
) -> Result<gguf_file::Content, SwarmError> {
    gguf_file::Content::read(reader).map_err(|e| {
        SwarmError::Internal(format!(
            "Failed to read GGUF header: {}",
            explain_gguf_parse_error(&e)
        ))
    })
}

/// Only the words of the header at `path`, by token id, as
/// [`GgufTokenizerMeta::from_content`] reads them.
pub(super) fn vocabulary_of(path: &Path) -> Result<Vec<String>, SwarmError> {
    let mut content = read_gguf_header(path)?;
    let Some(gguf_file::Value::Array(tokens)) = content.metadata.remove("tokenizer.ggml.tokens")
    else {
        return Ok(Vec::new());
    };
    Ok(tokens
        .into_iter()
        .filter_map(|token| match token {
            gguf_file::Value::String(word) => Some(word),
            _ => None,
        })
        .collect())
}

/// What a failure to parse a GGUF header means, in words a person can act on.
///
/// The case that needs it: a file whose tensors use a quantization type this
/// engine does not implement. candle refuses it as `unknown dtype for tensor
/// 34`, which says nothing to someone who picked `TQ1_0` off a model page.
/// Every other failure is passed through as it was.
pub fn explain_gguf_parse_error(e: &candle_core::Error) -> String {
    let text = e.to_string();
    unreadable_type(&text).map_or(text, unreadable_weights)
}

/// The ggml type a header's parse stopped at because candle cannot read it.
fn unreadable_type(error: &str) -> Option<u32> {
    let rest = error.split("unknown dtype for tensor ").nth(1)?;
    let number = rest.split(|c: char| !c.is_ascii_digit()).next()?;
    number.parse().ok()
}

/// What to say of a file whose weights are in ggml type `code`.
fn unreadable_weights(code: u32) -> String {
    let name = UNREADABLE_GGML_TYPES
        .iter()
        .find(|&&(id, _)| id == code)
        .map_or("a type this build does not know", |&(_, name)| name);
    format!(
        "this GGUF stores its weights as {name} (ggml type {code}), {UNREADABLE_QUANTIZATION}. \
         Choose a K-quant build of the model instead — Q2_K, Q3_K_M, Q4_K_M, Q5_K_M, Q6_K or \
         Q8_0"
    )
}

/// The ggml types people meet that candle cannot read (`ggml.h`, `enum
/// ggml_type`: every `TQ*` and llama.cpp master's Q1_0 — the vendored
/// `GgmlDType::from_u32` reads the rest), by number and name —
/// what [`explain_gguf_parse_error`] names a refused file's type with, and
/// what `model::huggingface::quant_is_unreadable` reads, so a file name is
/// judged by the same list a header is refused by.
pub const UNREADABLE_GGML_TYPES: &[(u32, &str)] = &[(34, "TQ1_0"), (35, "TQ2_0"), (41, "Q1_0")];

/// The words [`explain_gguf_parse_error`] says a file's quantization with, and
/// that `model::huggingface::probe_failure` recognises it by — one constant,
/// so the two cannot drift apart.
pub const UNREADABLE_QUANTIZATION: &str = "a quantization this engine cannot read";

/// Read-ahead window for [`read_gguf_header`]. See that function for why.
const GGUF_HEADER_READ_BUFFER_BYTES: usize = 1 << 20;

/// A model's GGUF header, parsed once and kept while its file is unchanged —
/// for code that reads a header's GEOMETRY many times (#360).
///
/// Planning one request for a 70B split opened its 7.8 MB `gguf_header.bin` 73
/// times (counted with inotify on the live node, 2026-10-27; none in an idle
/// window of the same length): every memory estimate the planner asks the pool
/// — `fresh_run_layers_for_planning`'s bisection most of all — re-parsed the
/// 128k-token vocabulary to read the tensor table. A plan took 2.7 s, on a
/// runtime thread.
///
/// **A hit is checked against the file on every read** — its length and
/// modification time, as Python's `linecache.checkcache` does — so a header
/// replaced on disk (a canonical-upload switch, a re-fetch) is parsed again
/// without any writer having to remember to forget it. A file modified within
/// [`HEADER_STAMP_RACY_WITHIN`] of the read could be written again inside a
/// coarse timestamp's resolution and keep its stamp — Git's "racily clean"
/// entry (`Documentation/technical/racy-git.txt`). Git answers such an entry
/// by comparing CONTENT, and so does this cache: a racy parse is kept with the
/// BLAKE3 digest of the bytes it was parsed from, and answered only while the
/// file still hashes to it; checked once its stamp has settled, it is trusted
/// by the stamp from then on. Until 2026-12-21 a racy parse was not kept at
/// all (ccache's refusal), and the first plan after a header was fetched
/// parsed it on every one of its dozens of reads until the stamp was 2 s old:
/// a cold 35B plan sat 2.0 s on it (11 MB, ~50 ms a parse). A/B
/// `SWARMLLM_HEADER_RACY_CHECK=0` restores the refusal.
///
/// What is kept is the header WITHOUT its tokenizer's vocabulary-sized arrays
/// (a 70B's weigh ~25 MB as parsed values); [`CachedHeader::vocabulary_strings`]
/// keeps the one figure geometry reads from them. Anything that needs the
/// vocabulary itself parses the file with [`read_gguf_header`].
/// `SWARMLLM_HEADER_CACHE=0` parses on every read, as before.
///
/// A header whose weights candle cannot read is remembered too, by the type it
/// stopped at ([`Self::unreadable_weights`]): the file will not change, and
/// everyone who asks of its model would parse it again.
pub struct HeaderCache {
    entries: dashmap::DashMap<std::path::PathBuf, KeptHeader>,
    unreadable: dashmap::DashMap<std::path::PathBuf, (HeaderStamp, u32)>,
    enabled: bool,
    /// A racy parse is kept against its content's digest (`true`), or not
    /// kept at all (`false`, the A/B arm).
    checks_racy_content: bool,
    parses: std::sync::atomic::AtomicU64,
}

/// One kept parse (see [`HeaderCache`]).
struct KeptHeader {
    stamp: HeaderStamp,
    header: std::sync::Arc<CachedHeader>,
    /// `Some` while the stamp alone cannot be trusted — the parse came within
    /// [`HEADER_STAMP_RACY_WITHIN`] of the file's modification time: the digest
    /// of the bytes parsed, which the file must still hash to.
    racy_digest: Option<blake3::Hash>,
}

/// The largest file a racy parse is kept for: its bytes are read whole to be
/// hashed with what is parsed. A `gguf_header.bin` is the header alone, 1-25 MB.
const RACY_KEPT_UP_TO_BYTES: u64 = 64 << 20;

/// A parsed header with its tokenizer's arrays left out (see [`HeaderCache`]).
pub struct CachedHeader {
    /// The header as [`read_gguf_header`] returned it, less every
    /// `tokenizer.ggml.*` ARRAY (tokens, merges, scores, token types): the
    /// tensor table and every other key are as in the file.
    pub content_without_vocabulary: gguf_file::Content,
    /// How many entries of `tokenizer.ggml.tokens` are strings, counted before
    /// it was dropped — a vocabulary size for a file that declares none.
    pub vocabulary_strings: u64,
    /// What every prompt of the model is rendered with: its chat template, and
    /// the text of its BOS and EOS tokens, as [`GgufTokenizerMeta`] reads them
    /// off the vocabulary before it is dropped (#700).
    pub template_bos_eos: (Option<String>, String, String),
    /// The ids that end a reply: the file's own EOS ids and the turn-enders its
    /// vocabulary names. Empty where it has neither.
    pub end_of_reply_ids: Vec<u32>,
}

/// A header file whose modification time is this close to the read, before
/// or after it, is parsed but not kept: FAT's timestamps are 2 s apart, so two
/// writes inside one look alike (see [`HeaderCache`]).
pub const HEADER_STAMP_RACY_WITHIN: std::time::Duration = std::time::Duration::from_secs(2);

/// The most headers one cache keeps. A node holds headers only for models it
/// has met; a 70B's table is ~100 KB without its vocabulary.
const MOST_CACHED_HEADERS: usize = 64;

/// How many headers [`HeaderCache::read_ahead`] parses at a time. Each holds
/// its whole vocabulary while it is parsed, tens of megabytes for a large one.
const HEADERS_PARSED_AT_ONCE: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct HeaderStamp {
    len: u64,
    modified: std::time::SystemTime,
}

impl HeaderStamp {
    /// Is this stamp at least [`HEADER_STAMP_RACY_WITHIN`] from now? Racy only
    /// NEAR now, either side: a later write is stamped about now, so it cannot
    /// land on a stamp further off. A stamp AHEAD of the clock (skew, a copied
    /// file) is not "never settled" — `duration_since`'s error carries how far
    /// ahead (gotcha #192: that error's natural fallback is the backwards
    /// answer).
    fn settled(&self) -> bool {
        let distance = match std::time::SystemTime::now().duration_since(self.modified) {
            Ok(age) => age,
            Err(ahead) => ahead.duration(),
        };
        distance >= HEADER_STAMP_RACY_WITHIN
    }
}

/// The BLAKE3 digest of a file's bytes, read as a stream.
fn content_digest(path: &Path) -> std::io::Result<blake3::Hash> {
    let mut hasher = blake3::Hasher::new();
    hasher.update_reader(std::fs::File::open(path)?)?;
    Ok(hasher.finalize())
}

impl Default for HeaderCache {
    fn default() -> Self {
        let mut cache = Self::with_caching(header_cache_enabled());
        cache.checks_racy_content = header_racy_check_enabled();
        cache
    }
}

impl HeaderCache {
    /// The one cache this process keeps: a request's plan and its prompt read
    /// the same file (#700).
    pub fn of_this_process() -> std::sync::Arc<Self> {
        static KEPT: std::sync::OnceLock<std::sync::Arc<HeaderCache>> = std::sync::OnceLock::new();
        std::sync::Arc::clone(KEPT.get_or_init(Default::default))
    }

    /// A cache that keeps headers (`true`) or parses on every read (`false`).
    pub fn with_caching(enabled: bool) -> Self {
        Self {
            entries: dashmap::DashMap::new(),
            unreadable: dashmap::DashMap::new(),
            enabled,
            checks_racy_content: true,
            parses: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// The ggml type of the header at `path` that this build cannot read, where
    /// that is why it does not parse. Whoever parts of the model are offered to
    /// asks (`SharedState::refused_model`): a node that took them would announce
    /// them, be asked for its share of a reply, and fail as it loaded them.
    pub fn unreadable_weights(&self, path: &Path) -> Option<u32> {
        let meta = std::fs::metadata(path).ok()?;
        let stamp = HeaderStamp {
            len: meta.len(),
            modified: meta.modified().ok()?,
        };
        let known = self.unreadable.get(path).map(|kept| *kept);
        if let Some((_, code)) = known.filter(|(kept, _)| *kept == stamp) {
            return Some(code);
        }
        // A header that parses is kept for whoever asks next. One that does not
        // is read again for candle's own words: `read` has put them in a
        // person's (`explain_gguf_parse_error`).
        if self.read(path).is_ok() {
            return None;
        }
        let file = std::fs::File::open(path).ok()?;
        let mut file = std::io::BufReader::with_capacity(GGUF_HEADER_READ_BUFFER_BYTES, file);
        let code = unreadable_type(&gguf_file::Content::read(&mut file).err()?.to_string())?;
        // As a kept parse: a stamp that may still hide a second write is not.
        if self.enabled && stamp.settled() {
            self.unreadable.insert(path.to_path_buf(), (stamp, code));
        }
        Some(code)
    }

    /// The header at `path`: the kept parse while the file's stamp is the one
    /// it was parsed at — and, for a stamp that was racy, while the file still
    /// hashes to what was parsed — else a fresh [`read_gguf_header`].
    pub fn read(&self, path: &Path) -> Result<std::sync::Arc<CachedHeader>, SwarmError> {
        let stamp = match std::fs::metadata(path) {
            Ok(meta) => meta.modified().ok().map(|modified| HeaderStamp {
                len: meta.len(),
                modified,
            }),
            Err(e) => {
                self.entries.remove(path);
                return Err(SwarmError::Io(e));
            }
        };
        if self.enabled {
            if let Some(stamp) = stamp {
                // Cloned out: no map guard is held while the file is hashed.
                let hit = self
                    .entries
                    .get(path)
                    .filter(|kept| kept.stamp == stamp)
                    .map(|kept| (std::sync::Arc::clone(&kept.header), kept.racy_digest));
                match hit {
                    Some((header, None)) => return Ok(header),
                    Some((header, Some(digest)))
                        if content_digest(path).is_ok_and(|now| now == digest) =>
                    {
                        // The bytes are the ones parsed. Read again once the
                        // stamp has settled, a later write can only move it,
                        // so the stamp is enough from here (Git rewrites a
                        // racily clean entry once its content has been
                        // checked).
                        if stamp.settled() {
                            if let Some(mut kept) = self.entries.get_mut(path) {
                                if kept.stamp == stamp && kept.racy_digest == Some(digest) {
                                    kept.racy_digest = None;
                                }
                            }
                        }
                        return Ok(header);
                    }
                    Some(_) | None => {}
                }
            }
        }
        // A racy parse is kept only with the digest of the very bytes parsed.
        let racy = stamp.is_some_and(|stamp| !stamp.settled());
        let keeps_racy = self.enabled
            && self.checks_racy_content
            && racy
            && stamp.is_some_and(|stamp| stamp.len <= RACY_KEPT_UP_TO_BYTES);
        let (content, racy_digest) = if keeps_racy {
            let bytes = std::fs::read(path).map_err(SwarmError::Io)?;
            (
                parse_gguf_header(&mut std::io::Cursor::new(&bytes))?,
                Some(blake3::hash(&bytes)),
            )
        } else {
            (read_gguf_header(path)?, None)
        };
        self.parses
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let header = std::sync::Arc::new(CachedHeader::without_vocabulary(content));
        let kept = match stamp {
            Some(stamp) if self.enabled && (!racy || racy_digest.is_some()) => Some(KeptHeader {
                stamp,
                header: std::sync::Arc::clone(&header),
                racy_digest,
            }),
            _ => None,
        };
        match kept {
            Some(kept) => {
                if self.entries.len() >= MOST_CACHED_HEADERS && !self.entries.contains_key(path) {
                    let evicted = self.entries.iter().next().map(|e| e.key().clone());
                    if let Some(evicted) = evicted {
                        self.entries.remove(&evicted);
                    }
                }
                self.entries.insert(path.to_path_buf(), kept);
            }
            None => {
                self.entries.remove(path);
            }
        }
        Ok(header)
    }

    /// The model's geometry, off the kept header.
    pub fn geometry(&self, path: &Path) -> Result<GgufTensorMeta, SwarmError> {
        GgufTensorMeta::from_content(&self.read(path)?.content_without_vocabulary)
    }

    /// Parse several headers side by side into what is kept, for a caller about
    /// to read each of them: a starting node's own models, one after another,
    /// were 25-40 ms each. One that does not parse is met by its reader.
    pub fn read_ahead(&self, paths: &[std::path::PathBuf]) {
        if !self.enabled {
            return;
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|threads| {
            for _ in 0..HEADERS_PARSED_AT_ONCE.min(paths.len()) {
                threads.spawn(|| {
                    while let Some(path) =
                        paths.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                    {
                        let _ = self.read(path);
                    }
                });
            }
        });
    }

    /// How many times this cache has parsed a file — what a test of it counts.
    pub fn parses(&self) -> u64 {
        self.parses.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl CachedHeader {
    fn without_vocabulary(mut content: gguf_file::Content) -> Self {
        let vocabulary_strings = content
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.to_vec().ok())
            .map(|arr| arr.iter().filter(|v| v.to_string().is_ok()).count() as u64)
            .unwrap_or(0);
        let tokenizer = GgufTokenizerMeta::from_content(&content);
        let (bos, eos) = (tokenizer.bos_string(), tokenizer.eos_string());
        // A declared EOS is trusted but not assumed complete (the rule of
        // `eos_tokens_with_arch_fallback`): without the turn-enders the
        // vocabulary names, a Phi GGUF claims `<|endoftext|>` is the only
        // end-of-turn token while the model ends every turn with `<|end|>`.
        let mut end_of_reply_ids = tokenizer.eos_token_ids.clone();
        for id in tokenizer.end_of_generation_ids_from_vocab() {
            if !end_of_reply_ids.contains(&id) {
                end_of_reply_ids.push(id);
            }
        }
        content.metadata.retain(|key, value| {
            !(key.starts_with("tokenizer.ggml.") && matches!(value, gguf_file::Value::Array(_)))
        });
        Self {
            content_without_vocabulary: content,
            vocabulary_strings,
            template_bos_eos: (tokenizer.chat_template, bos, eos),
            end_of_reply_ids,
        }
    }
}

/// `SWARMLLM_HEADER_CACHE=0` turns [`HeaderCache`] off (the A/B switch, #360).
fn header_cache_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_HEADER_CACHE").ok().as_deref(),
            Some("0")
        )
    })
}

/// `SWARMLLM_HEADER_RACY_CHECK=0` keeps no racy parse: a header written in the
/// last [`HEADER_STAMP_RACY_WITHIN`] is parsed on every read, as before
/// 2026-12-21 (the A/B switch of [`HeaderCache`]'s content check).
fn header_racy_check_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_HEADER_RACY_CHECK").ok().as_deref(),
            Some("0")
        )
    })
}

/// Extract the GGUF `general.architecture` string, defaulting to `"llama"` when absent.
pub fn gguf_arch_str(ct: &gguf_file::Content) -> String {
    ct.metadata
        .get("general.architecture")
        .and_then(|v| v.to_string().ok().cloned())
        .unwrap_or_else(|| "llama".to_string())
}

/// Is layer `layer_idx` a RECURRENT layer — Qwen 3.5's or Qwen3-Next's Gated
/// DeltaNet, or LFM2's short convolution — which carries a fixed-size state
/// instead of a KV cache that grows per position?
///
/// Read off the tensor table: the loader builds a DeltaNet layer exactly where
/// `blk.N.ssm_conv1d.weight` exists — every DeltaNet layer has its
/// convolution, whether its file keeps beta and alpha apart (Qwen 3.5) or
/// fused (Qwen3-Next's `ssm_ba`, #390) — so this is the loader's own test, and a
/// header answers it for a segment whose parts are not on disk. llama.cpp
/// derives the same layers from `full_attention_interval`
/// (`(il + 1) % interval != 0`); the file is the stronger witness.
pub(crate) fn layer_is_recurrent(ct: &gguf_file::Content, layer_idx: usize) -> bool {
    recurrent_layer_markers(layer_idx)
        .iter()
        .any(|name| ct.tensor_infos.contains_key(name))
}

/// One Gated DeltaNet layer's state and one row of a flowing tree's inputs, in
/// bytes, as `layers::qwen35` keeps them (f32): the state is the convolution's
/// window (`channels × (conv_kernel − 1)`) and the delta rule's
/// (`inner_size × state_size`); a row is its convolution's inputs and outputs and
/// two gates a value head (`SsmState::bytes_a_flowing_forward_may_add`), where
/// `channels` is q, k and v side by side (`2 · group_count · state_size +
/// inner_size`). On the 27B (Qwen 3.5 family, 10,240 channels, 48 value heads)
/// that is 3.27 MB and 80 KB. `None` for a family that runs no such layer.
pub(crate) fn recurrent_state_and_row_bytes(ct: &gguf_file::Content) -> Option<(u64, u64)> {
    let arch = gguf_arch_str(ct);
    if !crate::inference::model_arch::ModelArch::from_gguf_arch(&arch).is_hybrid_ssm() {
        return None;
    }
    let read = |key: &str| {
        ct.metadata
            .get(&format!("{arch}.ssm.{key}"))
            .and_then(|v| v.to_u32().ok())
            .map(u64::from)
    };
    let kernel = read("conv_kernel")?;
    let state = read("state_size")?;
    let inner = read("inner_size")?;
    let channels = read("group_count")?
        .checked_mul(2 * state)?
        .checked_add(inner)?;
    let value_heads = read("time_step_rank")?;
    let f32_bytes = 4u64;
    let slot = channels
        .checked_mul(kernel.saturating_sub(1))?
        .checked_add(inner.checked_mul(state)?)?
        .checked_mul(f32_bytes)?;
    let row = channels
        .checked_add(value_heads)?
        .checked_mul(2 * f32_bytes)?;
    Some((slot, row))
}

/// A model's sliding-window attention, read as llama.cpp reads it — the ONE
/// reading: the loader sets each layer's `LayerWeights::sliding_window` from
/// [`Self::for_layer`].
///
/// Only the families whose window llama.cpp APPLIES and this build runs.
/// Gemma 2 (`llama_model_gemma2::load_arch_hparams`): every other layer from
/// layer 0, 4,096 positions unless the file says otherwise. Read without it,
/// every Gemma 2 layer attended the whole conversation past 4,096 tokens, and
/// its replies drifted from llama.cpp's there (FUTURE_WORK #278). Gemma 3
/// (`llama_model_gemma3`): five layers in six, only when the file names a
/// window above 0 — 512 on the 1B, 1,024 from the 4B up. Phi-3
/// declares a window that llama.cpp switches OFF (`llama_model_phi3`, "Phi SWA
/// is currently disabled", ggml-org/llama.cpp#13676), so it is not read here
/// either: a reply is judged against llama.cpp. Llama 4's chunked attention
/// is a different rule (`LLAMA_SWA_TYPE_CHUNKED`), not this one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SlidingWindow {
    /// Positions a windowed layer's query sees, its own included.
    pub(crate) size: usize,
    pattern: SwaPattern,
}

/// Does this node attend a sliding window where a model has one —
/// `SWARMLLM_SLIDING_WINDOW=0` is the A/B arm that does not
/// ([`SlidingWindow::read`]).
pub(crate) fn windows_attended() -> bool {
    std::env::var("SWARMLLM_SLIDING_WINDOW").as_deref() != Ok("0")
}

/// Which layers are windowed: llama.cpp's
/// `{arch}.attention.sliding_window_pattern`, one flag per layer or a period
/// (`llama_model_base::load_swa_pattern`), else the family's own period.
#[derive(Debug, Clone, PartialEq, Eq)]
enum SwaPattern {
    /// Layer `il` is windowed when `il % n < n - 1`, every layer when `n` is
    /// 0 (`llama_hparams::set_swa_pattern`, no dense layer first).
    Period(usize),
    Layers(Vec<bool>),
}

impl SlidingWindow {
    /// The window `ct` describes, or `None` for a model with none.
    /// `SWARMLLM_SLIDING_WINDOW=0` reads none — the A/B arm, every layer
    /// attending the whole conversation as before #278.
    pub(crate) fn read(ct: &gguf_file::Content) -> Option<Self> {
        if !windows_attended() {
            return None;
        }
        Self::from_file(ct)
    }

    /// The window as the file and family describe it, whatever the A/B arm
    /// says — for what follows the layer pattern rather than the masking
    /// (`split::rope::LayerRope`, the windowed layers' own rotation).
    pub(crate) fn from_file(ct: &gguf_file::Content) -> Option<Self> {
        let arch = gguf_arch_str(ct);
        // (the window when the file names none, the period)
        let (default_size, period) = match arch.as_str() {
            "gemma2" => (4096, 2),
            "gemma3" | "gemma4" => (0, 6),
            // gpt-oss: `load_swa_pattern(ml, 2)`, the even layers windowed
            // (`openai-moe.cpp`). llama.cpp requires the window's key; 128 is
            // the only figure gpt-oss ships with.
            "gpt-oss" => (128, 2),
            // Muse Glimmer: `load_swa_pattern(ml, 4)`, every fourth layer
            // attends everything; the file must name the window.
            "muse-glimmer" => (0, 4),
            // Inkling 2 names both, a flag a layer (`inkling2.cpp`).
            "inkling2" | "inkling2_loop" => (0, 6),
            // LFM3 as well; every other layer that attends, as released.
            "lfm3" => (0, 4),
            _ => return None,
        };
        let size = ct
            .metadata
            .get(&format!("{arch}.attention.sliding_window"))
            .and_then(|v| v.to_u32().ok())
            .map_or(default_size, |v| v as usize);
        let pattern = match ct
            .metadata
            .get(&format!("{arch}.attention.sliding_window_pattern"))
        {
            Some(gguf_file::Value::Array(flags)) => {
                SwaPattern::Layers(flags.iter().map(|f| f.to_bool().unwrap_or(false)).collect())
            }
            Some(v) => SwaPattern::Period(v.to_u32().map_or(period, |n| n as usize)),
            None => SwaPattern::Period(period),
        };
        (size > 0).then_some(Self { size, pattern })
    }

    /// The window of layer `il` (its index in the WHOLE model), or `None`
    /// for a layer that attends the whole conversation.
    pub(crate) fn for_layer(&self, il: usize) -> Option<usize> {
        let windowed = match &self.pattern {
            SwaPattern::Period(0) => true,
            SwaPattern::Period(n) => il % n < n - 1,
            SwaPattern::Layers(flags) => flags.get(il).copied().unwrap_or(false),
        };
        windowed.then_some(self.size)
    }
}

/// One layer's attention: its K/V heads, its head width and how much of the
/// head RoPE turns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AttentionShape {
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) rope_dim: usize,
}

impl AttentionShape {
    /// K or V elements this layer keeps per position.
    pub(crate) fn kv_width(&self) -> usize {
        self.n_kv_head * self.head_dim
    }
}

/// A count stored as any integer type: llama.cpp's `get_arr` takes signed and
/// unsigned alike, and gguf-py writes a Python list as INT32.
fn count(v: &gguf_file::Value) -> Option<usize> {
    match *v {
        gguf_file::Value::U8(n) => Some(n as usize),
        gguf_file::Value::U16(n) => Some(n as usize),
        gguf_file::Value::U32(n) => Some(n as usize),
        gguf_file::Value::U64(n) => usize::try_from(n).ok(),
        gguf_file::Value::I8(n) => usize::try_from(n).ok(),
        gguf_file::Value::I16(n) => usize::try_from(n).ok(),
        gguf_file::Value::I32(n) => usize::try_from(n).ok(),
        gguf_file::Value::I64(n) => usize::try_from(n).ok(),
        _ => None,
    }
}

/// The model's query heads (`attention.head_count`): one count, or one a layer
/// where all agree (Inkling 2's files). `None` where they differ — no family
/// here runs such a model — and where the file names none.
pub(crate) fn head_count_of(ct: &gguf_file::Content) -> Option<usize> {
    let key = format!("{}.attention.head_count", gguf_arch_str(ct));
    match ct.metadata.get(&key)? {
        gguf_file::Value::Array(per_layer) => {
            let first = count(per_layer.first()?)?;
            (per_layer.iter())
                .all(|n| count(n) == Some(first))
                .then_some(first)
        }
        one => count(one),
    }
}

/// The layers Inkling-2-Mini runs several times over (`inkling2_loop.loop.*`);
/// `None` for every other model.
pub(crate) fn looped_layers(
    ct: &gguf_file::Content,
) -> Option<crate::inference::layers::inkling2::Loop> {
    if gguf_arch_str(ct) != "inkling2_loop" {
        return None;
    }
    let figure = |key: &str| count(ct.metadata.get(&format!("inkling2_loop.loop.{key}"))?);
    Some(crate::inference::layers::inkling2::Loop {
        start: figure("start")?,
        end: figure("end")?,
        count: figure("count")?,
    })
}

/// The part of an Inkling 2 file this build does not run, or `None`: what
/// `layers::inkling2` takes as given, each a key llama.cpp's loader checks or
/// reads too (`inkling2.cpp`, `inkling2-loop.cpp` `load_arch_hparams`).
fn unbuilt_inkling_part(ct: &gguf_file::Content) -> Option<&'static str> {
    use crate::inference::fast_math::{SITU_BETA, SITU_LINEAR_BETA};
    let arch = gguf_arch_str(ct);
    if !matches!(arch.as_str(), "inkling2" | "inkling2_loop") {
        return None;
    }
    let value = |key: &str| ct.metadata.get(&format!("{arch}.{key}"));
    let figure = |key: &str| value(key).and_then(count).unwrap_or(0);
    let number = |key: &str| value(key).and_then(|v| v.to_f32().ok());
    let (layers, block) = (figure("block_count"), figure("attn_res.block_size"));
    if number("activation.situ_beta") != Some(SITU_BETA)
        || number("activation.situ_linear_beta") != Some(SITU_LINEAR_BETA)
    {
        return Some("another activation");
    }
    if block == 0 || !(2..=64).contains(&figure("shortconv.l_cache")) {
        return Some("residual blocks or convolutions of no size");
    }
    if arch == "inkling2" {
        return None;
    }
    if value("loop.varying").and_then(|v| v.to_bool().ok()) == Some(true) {
        return Some("a loop whose passes differ");
    }
    // llama.cpp runs at least two passes, over whole blocks, behind the first.
    let whole = looped_layers(ct).is_some_and(|l| {
        (2..=16).contains(&l.count)
            && l.start > 0
            && l.start < l.end
            && l.end <= layers
            && l.start.is_multiple_of(block)
            && l.end.is_multiple_of(block)
    });
    (!whole).then_some("a loop this build cannot follow")
}

/// Every layer's [`AttentionShape`], read as llama.cpp reads it for every
/// family (`llama_hparams::n_head_kv(il)`, `n_embd_head_k(il)`, `n_rot(il)`):
/// `attention.head_count_kv` is one count or one per layer, and a windowed
/// layer ([`SlidingWindow`]) takes `attention.key_length_swa` and
/// `rope.dimension_count_swa` where the file names them. Gemma 4 does: 256-wide
/// heads on its windowed layers against 512 on its global ones, and 8 K/V heads
/// against 1 on the 12B. A file naming neither gets one shape for every layer —
/// the model-wide reading every release before took.
pub(crate) fn attention_shapes(ct: &gguf_file::Content) -> Result<Vec<AttentionShape>, SwarmError> {
    let arch = gguf_arch_str(ct);
    let key = |suffix: &str| ct.metadata.get(&format!("{arch}.{suffix}"));
    let u32_of = |suffix: &str| {
        key(suffix)
            .and_then(|v| v.to_u32().ok())
            .map(|v| v as usize)
    };
    let bad = |what: &str| SwarmError::Inference(format!("GGUF metadata error: {arch}.{what}"));
    let n_layer = u32_of("block_count").ok_or_else(|| bad("block_count is missing"))?;
    let n_head = head_count_of(ct).ok_or_else(|| bad("attention.head_count is missing"))?;
    let embd = u32_of("embedding_length").ok_or_else(|| bad("embedding_length is missing"))?;
    let n_kv: Vec<usize> = match key("attention.head_count_kv") {
        Some(gguf_file::Value::Array(per_layer)) => {
            let counts: Vec<usize> = per_layer
                .iter()
                .map(count)
                .collect::<Option<_>>()
                .ok_or_else(|| bad("attention.head_count_kv holds a value that is not a count"))?;
            if counts.len() < n_layer {
                return Err(bad(
                    "attention.head_count_kv names fewer layers than block_count",
                ));
            }
            counts
        }
        Some(v) => {
            vec![count(v).ok_or_else(|| bad("attention.head_count_kv is not a count"))?; n_layer]
        }
        // Optional, as in llama.cpp ("n_head_kv is optional, default to
        // n_head", `llama_model_base::load_hparams`): its own small test
        // models leave it out.
        None => vec![n_head; n_layer],
    };
    let head_dim = u32_of("attention.key_length").unwrap_or(embd / n_head.max(1));
    let rope_dim = u32_of("rope.dimension_count").unwrap_or(head_dim);
    let head_dim_swa = u32_of("attention.key_length_swa").unwrap_or(head_dim);
    let rope_dim_swa = u32_of("rope.dimension_count_swa").unwrap_or(rope_dim);
    let window = SlidingWindow::from_file(ct);
    Ok((0..n_layer)
        .map(|il| {
            let windowed = window.as_ref().is_some_and(|w| w.for_layer(il).is_some());
            AttentionShape {
                n_kv_head: n_kv[il],
                head_dim: if windowed { head_dim_swa } else { head_dim },
                rope_dim: if windowed { rope_dim_swa } else { rope_dim },
            }
        })
        .collect())
}

/// What a layer's queries are multiplied by so that the attention's own
/// `1/sqrt(head_dim)` leaves the family's scale (`LayerWeights::query_scale`),
/// or `None` where the two agree; `head_dim` is the layer's own
/// ([`AttentionShape`]). Gemma 4 scales by nothing at all — its queries and
/// keys are already normalised per head (llama.cpp's `f_attention_scale =
/// 1.0`, "no pre-attn scaling"), so its queries are multiplied by
/// `sqrt(head_dim)`. Read as llama.cpp reads it: Gemma 2's 27B —
/// the size llama.cpp knows by its 46 layers — scales by
/// `1/sqrt(n_embd / n_head)` (`llama_model_gemma2::load_arch_hparams`, after
/// gemma_pytorch `config.py`), every other size by `1/sqrt(head_dim)`; Gemma
/// 3's 27B (62 layers) the same way (`llama_model_gemma3`). On the
/// 27B that is 1/sqrt(144) against 1/sqrt(128): read without it, every
/// attention score was 6% too large (FUTURE_WORK #279).
/// `SWARMLLM_QUERY_SCALE=0` reads none — the A/B arm.
pub(crate) fn query_scale(ct: &gguf_file::Content, head_dim: usize) -> Option<f64> {
    if std::env::var("SWARMLLM_QUERY_SCALE").as_deref() == Ok("0") {
        return None;
    }
    let arch = gguf_arch_str(ct);
    if arch == "gemma4" {
        return Some((head_dim as f64).sqrt());
    }
    // Granite scales by `attention.scale` itself, 1/sqrt(head_dim) only where
    // that is 0 or absent (llama.cpp `granite.cpp`, `kq_scale`): Granite
    // 4.2's 1/64 on 64-wide heads, an eighth of the usual 1/8.
    if arch == "granite" {
        return ct
            .metadata
            .get("granite.attention.scale")
            .and_then(|v| v.to_f32().ok())
            .filter(|&s| s != 0.0)
            .map(|s| f64::from(s) * (head_dim as f64).sqrt());
    }
    let read = |key: &str| {
        ct.metadata
            .get(&format!("{arch}.{key}"))
            .and_then(|v| v.to_u32().ok())
            .map(|v| v as usize)
    };
    let scaled_by_width = match arch.as_str() {
        "gemma2" => read("block_count") == Some(46),
        "gemma3" => read("block_count") == Some(62),
        _ => false,
    };
    if !scaled_by_width {
        return None;
    }
    let (n_embd, n_head) = (read("embedding_length")?, read("attention.head_count")?);
    // llama.cpp divides in integers before the square root.
    let width = n_embd.checked_div(n_head)?;
    let head_dim = read("attention.key_length").unwrap_or(width);
    (width != head_dim && width > 0).then(|| (head_dim as f64 / width as f64).sqrt())
}

/// What a layer's queries are multiplied by ([`query_scale`]), or by their place in the text:
/// Mistral 3's `attention.temperature_scale`, a step for every original context of its YaRN
/// (llama.cpp `mistral3.cpp`, `n_attn_temp_floor_scale`). `SWARMLLM_QUERY_SCALE=0` reads
/// neither.
pub(crate) fn queries_scaled(
    ct: &gguf_file::Content,
    head_dim: usize,
) -> Option<crate::inference::layers::QueryScale> {
    use crate::inference::layers::QueryScale;
    if gguf_arch_str(ct) != "mistral3" {
        return query_scale(ct, head_dim).map(QueryScale::Even);
    }
    if std::env::var("SWARMLLM_QUERY_SCALE").as_deref() == Ok("0") {
        return None;
    }
    let value = |key: &str| ct.metadata.get(&format!("mistral3.{key}"));
    let by = value("attention.temperature_scale")?.to_f32().ok()?;
    let every = value("rope.scaling.original_context_length")
        .or_else(|| value("context_length"))
        .and_then(count)
        .filter(|&n| n > 0)?;
    (by != 0.0).then_some(QueryScale::ByPlace {
        by: f64::from(by),
        every,
    })
}

/// The part of a Mistral 3 file this build does not run, or `None`. llama.cpp's `mistral3.cpp`
/// reads each of these: Voxtral's norms told by a delay, biases, experts, and a YaRN ramp
/// between other counts of turns than [`super::rope::RopeScaling::per_pair`]'s 32 and 1.
fn unbuilt_mistral3_part(ct: &gguf_file::Content) -> Option<&'static str> {
    if gguf_arch_str(ct) != "mistral3" {
        return None;
    }
    let value = |key: &str| ct.metadata.get(&format!("mistral3.{key}"));
    let number = |key: &str| value(key).and_then(|v| v.to_f32().ok());
    let names = || ct.tensor_infos.keys().filter(|n| n.starts_with("blk."));
    if names().any(|name| name.contains("ffn_norm_ada")) {
        return Some("norms told by a delay");
    }
    if names().any(|name| name.ends_with(".bias")) {
        return Some("biases");
    }
    if value("expert_count").and_then(count).unwrap_or(0) > 0 {
        return Some("experts");
    }
    let turns = ["rope.scaling.yarn_beta_fast", "rope.scaling.yarn_beta_slow"];
    (turns.map(number) != [Some(32.0), Some(1.0)] && turns.iter().any(|key| value(key).is_some()))
        .then_some("another ramp of its rotation")
}

/// The part of a Hunyuan file this build does not run, or `None`. llama.cpp raises the
/// rotation's base by `rope.scaling.alpha` where a file names one; its converter has done that
/// already in the text models' files, and names it in the picture models' alone.
fn unbuilt_hunyuan_part(ct: &gguf_file::Content) -> Option<&'static str> {
    if gguf_arch_str(ct) != "hunyuan-dense" {
        return None;
    }
    let value = |key: &str| ct.metadata.get(&format!("hunyuan-dense.{key}"));
    let alpha = value("rope.scaling.alpha").and_then(|v| v.to_f32().ok());
    if alpha.is_some_and(|a| a > 0.0) {
        return Some("another base of its rotation");
    }
    (value("expert_count").and_then(count).unwrap_or(0) > 1).then_some("experts")
}

/// The part of a Qwen4 file this build does not run, or `None`: a table of word
/// groups it does not read ([`super::word_groups::Described::read`]), or a sparse
/// index the header does not describe (`layers::IndexShape::read`).
fn unbuilt_qwen4_part(ct: &gguf_file::Content) -> Option<&'static str> {
    if let Err(part) = super::word_groups::Described::read(ct) {
        return Some(part);
    }
    let layers = super::kv_layers(
        ct,
        0,
        ct.metadata
            .get("qwen4exp.block_count")
            .and_then(|v| v.to_u32().ok())
            .unwrap_or(0) as usize,
    );
    layers
        .into_iter()
        .any(|layer| crate::inference::layers::IndexShape::read(ct, layer).is_err())
        .then_some("a sparse index of another shape")
}

/// The part of a Granite file this build does not run yet, or `None` (llama.cpp
/// `granite.cpp`, `build_inp_embd`). Granite is Llama read with four
/// multipliers; its attention scale is read ([`query_scale`]), and Granite 4.1
/// and 4.2 write the other three as 1. A file whose embedding, residual or
/// logit multiplier is not 1 (Granite 3.x), that turns no position at all
/// (`rope.scaling.finetuned` false), that takes picture inputs (Granite
/// Vision's `deepstack_mapping`), carries biases, or has experts would run
/// without that part and write nonsense, so it is refused with the part named.
fn unbuilt_granite_part(ct: &gguf_file::Content) -> Option<&'static str> {
    if gguf_arch_str(ct) != "granite" {
        return None;
    }
    let value = |key: &str| ct.metadata.get(&format!("granite.{key}"));
    let number = |key: &str| value(key).and_then(|v| v.to_f32().ok());
    // 0 means "none" for the first two, as llama.cpp reads them; the logit
    // scale divides, and llama.cpp requires it.
    let multiplies = |key: &str| number(key).is_some_and(|s| s != 0.0 && s != 1.0);
    if multiplies("embedding_scale") {
        return Some("an embedding multiplier");
    }
    if multiplies("residual_scale") {
        return Some("a residual multiplier");
    }
    if number("logit_scale") != Some(1.0) {
        return Some("a logit multiplier");
    }
    if value("rope.scaling.finetuned").and_then(|v| v.to_bool().ok()) == Some(false) {
        return Some("no position rotation");
    }
    if value("deepstack_mapping").is_some() {
        return Some("picture inputs");
    }
    if value("expert_count")
        .and_then(|v| v.to_u32().ok())
        .unwrap_or(0)
        > 0
    {
        return Some("experts");
    }
    ct.tensor_infos
        .keys()
        .any(|name| name.starts_with("blk.") && name.ends_with(".bias"))
        .then_some("biases")
}

/// The tensors whose presence marks layer `layer_idx` as one that keeps a state
/// of a fixed size and attends nothing — the ONE spelling, for the header
/// ([`layer_is_recurrent`]) and the manifest's tensor table
/// ([`GgufTensorMeta::layers_keeping_kv`]) alike: the convolution of a DeltaNet
/// layer, or the one that IS the layer (LFM2's, `layers::short_conv`).
fn recurrent_layer_markers(layer_idx: usize) -> [String; 2] {
    ["ssm_conv1d", "shortconv.conv"].map(|what| format!("blk.{layer_idx}.{what}.weight"))
}

/// The part of an LFM2 or LFM3 file this build does not run, or `None`: llama.cpp's
/// `lfm2.cpp` and `lfm3.cpp` read each of these, and both also carry models that
/// rank, embed or decide (a head of their own, rows reading both ways).
fn unbuilt_lfm2_part(ct: &gguf_file::Content) -> Option<&'static str> {
    let arch = gguf_arch_str(ct);
    if !matches!(arch.as_str(), "lfm2" | "lfm2moe" | "lfm3") {
        return None;
    }
    let value = |key: &str| ct.metadata.get(&format!("{arch}.{key}"));
    let window = value("attention.sliding_window").and_then(count);
    if arch != "lfm3" && window.unwrap_or(0) > 0 {
        return Some("a sliding window");
    }
    let pattern = value("attention.sliding_window_pattern");
    if arch == "lfm3"
        && !(window.unwrap_or(0) > 0 && matches!(pattern, Some(gguf_file::Value::Array(_))))
    {
        return Some("windows this build cannot follow");
    }
    if value("attention.causal").and_then(|v| v.to_bool().ok()) == Some(false) {
        return Some("rows that read both ways");
    }
    if ct
        .tensor_infos
        .keys()
        .any(|name| name.starts_with("dense_2") || name.starts_with("cls"))
    {
        return Some("a head that ranks or embeds");
    }
    let taps = value("shortconv.l_cache").and_then(count).unwrap_or(0);
    let layers = value("block_count").and_then(count).unwrap_or(0);
    let keeps_kv = attention_shapes(ct).ok()?;
    let as_said = |layer: usize| {
        let read_by_taps = ct.tensor_infos.get(&recurrent_layer_markers(layer)[1]);
        match read_by_taps {
            Some(w) => {
                keeps_kv.get(layer).is_some_and(|s| s.n_kv_head == 0)
                    && w.shape.dims().last() == Some(&taps)
            }
            None => keeps_kv.get(layer).is_some_and(|s| s.n_kv_head > 0),
        }
    };
    // LFM3 norms both halves' outputs or neither.
    let named = |layer: usize, what: &str| {
        ct.tensor_infos
            .contains_key(&format!("blk.{layer}.{what}.weight"))
    };
    let normed = |layer| named(layer, "post_attention_norm") == named(layer, "post_ffw_norm");
    let whole = (2..=64).contains(&taps) && (0..layers).all(|l| as_said(l) && normed(l));
    (!whole).then_some("convolutions this build cannot follow")
}

/// Gemma 4 E2B/E4B's per-layer token embeddings: `[n_layer × n_embd_per_layer,
/// n_vocab]`, each token's row holding every layer's input — over half the
/// E2B's file (1.9 of 3.5 GB at Q4_K_M). The loader keeps it in the machine's
/// memory, as llama.cpp does (`TENSOR_READ_LAZY`, its input layer on the
/// processor), so no estimate charges it to a card ([`host_resident`]).
pub(crate) const PER_LAYER_TOKEN_TABLE: &str = "per_layer_token_embd.weight";

/// Is tensor `name` kept off the card whatever card the segment runs on? The ONE
/// answer for the loader, which places it, and every estimate of a card's
/// weights (`segment_weight_bytes`, the pool's footprint). Gemma 4's table is
/// then in the machine's memory; Qwen4's, of the same name, is in neither — its
/// rows are read from the disk ([`KeptOffTheCard::on_disk`]).
pub(crate) fn host_resident(name: &str) -> bool {
    name == PER_LAYER_TOKEN_TABLE
}

/// The bytes of a model's file that no card holds, by where they are instead
/// ([`GgufTensorMeta::kept_off_the_card`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KeptOffTheCard {
    /// In the machine's memory, on every device.
    pub in_memory: u64,
    /// Read from the disk a row at a time: room on no device, and no part of
    /// what a load reads.
    pub on_disk: u64,
}

/// Does the segment that starts a model keep `token_embd.weight` in the
/// machine's memory rather than on its device? Yes, of a model shipping its
/// own `output.weight`: nothing reads the table but the lookup — a few rows a
/// forward, copied up — so on a card it is hundreds of megabytes doing almost
/// nothing: two layers of a split 27B (#507), or the room a 9B's helper needs
/// on an 8 GB card, beside which it writes 1.4 times as fast (2027-01-01). A
/// tied table IS a last segment's output head, and a block drafter beside a
/// tied first segment reads its guesses through it
/// (`TokenEmbedding::quantized_table`), so a tied table stays where the
/// segment runs.
///
/// **A whole model small enough to guess for a larger one keeps its table on
/// the card** ([`TableFacts::bytes`], up to the most a drafter is fetched at):
/// its guesses are picked there and fed straight back in
/// (`SplitModel::argmax_guesses_on_card`), and with the table away every pick is
/// read back first. Qwen2.5-Coder 7B beside its 0.5B wrote 44-50 words a second
/// so against 62-88 (2027-01-01). **So does a whole mixture of experts**
/// ([`TableFacts::experts`]): one too large for the card keeps its experts in
/// the machine's memory, which is then the scarce one. With Inkling 2 Mini's
/// 470 MB table there too, a computer with 10,150 MB to give refused the
/// 10,211 the model came to, and where it fitted it wrote no faster.
///
/// Prior art: llama.cpp keeps its input layer on the processor always — "there
/// is very little benefit to offloading the input layer, so always keep it on
/// the CPU" (`llama_model::load_tensors`, `dev_input = cpu`).
///
/// The ONE answer for the loader, which places the table, its own count of a
/// card's weights (`segment_weight_bytes`) and the pool's
/// (`process_pool::ModelWeights::segment`). A/B `SWARMLLM_TOKEN_TABLE=card`
/// keeps every table on the card, `=whole` a whole model's.
pub(crate) fn token_table_in_system_memory(
    is_first: bool,
    is_last: bool,
    model: TableFacts,
) -> bool {
    static KEPT_ON_THE_CARD: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let kept = KEPT_ON_THE_CARD.get_or_init(|| std::env::var("SWARMLLM_TOKEN_TABLE").ok());
    table_home_is_the_machine(is_first, is_last, model, kept.as_deref())
}

/// [`token_table_in_system_memory`] with its switch handed in, for tests.
pub(crate) fn table_home_is_the_machine(
    is_first: bool,
    is_last: bool,
    model: TableFacts,
    kept: Option<&str>,
) -> bool {
    let may_guess = model.bytes <= crate::inference::pipeline::MOST_DRAFTER_BYTES_TO_FETCH;
    let on_the_card = match kept {
        Some("card") => true,
        Some("whole") => is_last,
        _ => is_last && (may_guess || model.experts),
    };
    is_first && !model.tied && !on_the_card
}

/// What of a model's file decides where its token table is kept
/// ([`token_table_in_system_memory`]), read alike by the loader and the pool.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct TableFacts {
    /// No `output.weight`: the token table doubles as the output head.
    pub tied: bool,
    /// What every tensor weighs together.
    pub bytes: u64,
    /// Some layer routes its words to experts (`ffn_{gate,up,down}_exps`).
    pub experts: bool,
}

impl TableFacts {
    pub(crate) fn of<'a>(tensors: impl Iterator<Item = (&'a str, u64)>) -> Self {
        let none = Self {
            tied: true,
            ..Self::default()
        };
        tensors.fold(none, |facts, (name, bytes)| Self {
            tied: facts.tied && name != "output.weight",
            bytes: facts.bytes.saturating_add(bytes),
            experts: facts.experts || name.ends_with("_exps.weight"),
        })
    }

    pub(crate) fn read(ct: &candle_core::quantized::gguf_file::Content) -> Self {
        Self::of(
            ct.tensor_infos
                .iter()
                .map(|(name, info)| (name.as_str(), tensor_byte_size(info))),
        )
    }
}

/// Which segment of a model loads a GGUF tensor ([`segment_tensor`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SegmentTensor {
    /// `blk.N.*`: the segment holding layer N.
    Layer(usize),
    /// `blk.*` with no layer number: no segment.
    Unplaced,
    /// `token_embd.weight`: the first segment, and — weight-tied, when the
    /// file has no `output.weight` — the last one too, as its output head.
    TokenTable,
    /// `output.weight` and `output_norm.weight` (Qwen4's `output_hc_*`, the
    /// head's mix of the residual streams, in its place): the last segment.
    OutputHead,
    /// Kept in the machine's memory whatever the device ([`host_resident`]):
    /// the first segment.
    HostResident,
    /// `per_layer_*` projection and norm, beside the embedding: the first segment.
    BesideEmbedding,
    /// Small odds and ends (rope factors, per-model extras): every segment.
    Shared,
}

/// Where tensor `name` is loaded in a split — the ONE classification both the
/// loader's KV budget (`segment_weight_bytes`) and the pool's footprint
/// (`process_pool::segment_weights`) count a segment's weights by. The pool
/// once spread every weight evenly over the layers instead, and charged a 70B's
/// first segment ~7 MB of the 564 MB token table the loader puts on its card
/// (2026-10-25, FUTURE_WORK #342).
pub(crate) fn segment_tensor(name: &str) -> SegmentTensor {
    if let Some(rest) = name.strip_prefix("blk.") {
        return rest
            .split_once('.')
            .and_then(|(n, _)| n.parse::<usize>().ok())
            .map_or(SegmentTensor::Unplaced, SegmentTensor::Layer);
    }
    if name == "token_embd.weight" {
        SegmentTensor::TokenTable
    } else if name == "output.weight"
        || name == "output_norm.weight"
        || name == "output_res_query.weight"
        || name.starts_with("output_hc_")
    {
        SegmentTensor::OutputHead
    } else if host_resident(name) {
        // Before the `per_layer_` prefix: the per-layer TABLE shares it.
        SegmentTensor::HostResident
    } else if name.starts_with("per_layer_") || name == "token_embd_norm.weight" {
        SegmentTensor::BesideEmbedding
    } else {
        SegmentTensor::Shared
    }
}

/// Which of layers `[start, end)` keep a KV cache: all of them for a
/// transformer, the full-attention ones only for a model that interleaves
/// recurrent layers ([`layer_is_recurrent`]). The ONE answer for everything
/// that charges a memory for conversations — the loader's KV budget and every
/// estimate before a load, through `kv_budget::KvLayout`. Charging every layer
/// of Qwen 3.5 3B-9B as attention overstated it fourfold: ~805 MB at the
/// admission context for the 9B, the margin by which it missed an 8 GB card
/// (FUTURE_WORK #228).
pub(crate) fn kv_layers(
    ct: &gguf_file::Content,
    start: usize,
    end: usize,
) -> impl Iterator<Item = usize> + '_ {
    let sources = kv_sources(ct);
    (start..end).filter(move |&layer| {
        !layer_is_recurrent(ct, layer) && sources.get(layer).is_none_or(Option::is_none)
    })
}

/// The layers that keep no KV cache of their own and attend an earlier layer's
/// instead — Gemma 4's E2B/E4B, whose last `{arch}.attention.shared_kv_layers`
/// layers compute only their queries. One entry per layer: the layer whose
/// cache it reads, `None` for a layer that keeps its own. Empty for a model
/// with no shared layers.
///
/// The source is HF's rule (`Gemma4TextAttention`, as `Gemma3n`'s before it):
/// the LAST layer before the shared ones with the same attention — windowed or
/// global ([`SlidingWindow::from_file`]). llama.cpp's reuse callback
/// (`llama_model::create_memory`, read at `4b1a27f`) hard-codes the two layers
/// before the boundary, `n_layer_kv_from_start - (is_swa ? 2 : 1)`, which is
/// the same pair on every file whose last kept layer is global — the E2B's 13
/// and 14. A shared layer with no earlier layer of its kind answers its own
/// index, which the loader refuses rather than run with no cache to read.
///
/// The ONE reading: the loader points each shared layer at its source
/// (`LayerWeights::kv_source`) and [`kv_layers`] charges no cache for it.
pub(crate) fn kv_sources(ct: &gguf_file::Content) -> Vec<Option<usize>> {
    let arch = gguf_arch_str(ct);
    let shared = ct
        .metadata
        .get(&format!("{arch}.attention.shared_kv_layers"))
        .and_then(|v| v.to_u32().ok())
        .unwrap_or(0) as usize;
    let layers = ct
        .metadata
        .get(&format!("{arch}.block_count"))
        .and_then(|v| v.to_u32().ok())
        .unwrap_or(0) as usize;
    if shared == 0 {
        return Vec::new();
    }
    let first_shared = layers.saturating_sub(shared);
    let window = SlidingWindow::from_file(ct);
    let windowed = |il: usize| window.as_ref().is_some_and(|w| w.for_layer(il).is_some());
    (0..layers)
        .map(|il| {
            (il >= first_shared).then(|| {
                (0..first_shared)
                    .rev()
                    .find(|&j| windowed(j) == windowed(il))
                    .unwrap_or(il)
            })
        })
        .collect()
}

/// The bytes of layers `[start, end)`'s routed expert stacks
/// (`ffn_{gate,up,down}_exps`, or Gemma 4's fused `ffn_gate_up_exps`), 0 for
/// a dense layer — what keeping their
/// experts in the machine's memory takes off the card (#138 (3)). The ONE
/// answer for the loader, which places them, and the pool, which chooses how
/// many and charges each device for them.
pub(crate) fn routed_expert_bytes(ct: &gguf_file::Content, start: usize, end: usize) -> u64 {
    (start..end)
        .flat_map(|layer| {
            [
                "ffn_gate_exps",
                "ffn_up_exps",
                "ffn_gate_up_exps",
                "ffn_down_exps",
            ]
            .map(|t| format!("blk.{layer}.{t}.weight"))
        })
        .filter_map(|name| ct.tensor_infos.get(&name))
        .map(tensor_byte_size)
        .fold(0u64, u64::saturating_add)
}

/// The card bytes an expert bank of `slots` slots takes in each of layers
/// `start..end` (#366 (5), `layers::moe_bank`): each bankable layer's slot
/// ([`bank_shape`]) times the slots, never more than its experts. 0 for a
/// layer that cannot keep a bank — the loader makes none there.
pub(crate) fn banked_expert_bytes(
    ct: &gguf_file::Content,
    start: usize,
    end: usize,
    slots: usize,
) -> u64 {
    (start..end)
        .filter_map(|layer| bank_shape(ct, layer))
        .map(|b| b.slot_bytes.saturating_mul(slots.min(b.experts) as u64))
        .fold(0u64, u64::saturating_add)
}

/// What one layer's expert bank is made of (#366 (5), `layers::moe_bank`):
/// the bytes one slot holds (one expert's gate, up and down), the layer's
/// experts, and the picks one token makes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BankShape {
    pub slot_bytes: u64,
    pub experts: usize,
    pub picks: usize,
    /// The model's width and an expert's own.
    pub hidden: usize,
    pub mid: usize,
    /// A dense feed-forward runs beside the experts (`layers::DenseBeside`).
    pub dense_beside: bool,
}

impl BankShape {
    /// Card bytes a prompt forward of `tokens` takes for this layer: the stack
    /// of its experts, every token's own rows and a block's picks' (#829) — what
    /// `SplitModel::prompt_reader` predicts of it before one is measured.
    pub fn prompt_forward_bytes(&self, tokens: usize) -> u64 {
        use crate::inference::layers::{
            copied_experts_block, experts_own_row_elems, picks_rows_bytes,
        };
        let own = 4 * experts_own_row_elems(self.experts, self.hidden, self.dense_beside) * tokens;
        let block = tokens.min(copied_experts_block().unwrap_or(tokens));
        let picks = picks_rows_bytes(self.picks, self.hidden, self.mid, 1) * block;
        self.slot_bytes * self.experts as u64 + (own + picks) as u64
    }

    /// The fewest slots worth a bank: an eighth of the layer's experts and
    /// two tokens' picks. Fewer, and the experts it misses cost more to copy
    /// over the bus than the processor takes to compute them. On
    /// Qwen3-30B-A3B's own picks (`experts.trace`, 48 layers × 4 replies ×
    /// 128 tokens, `examples/expert_locality.py`) slots for an eighth of the
    /// experts held 61.5% of a token's by recency, a quarter 79.9%, 46% 91.3%;
    /// at a sixteenth (44%) the misses' ~0.26 ms each over this laptop's
    /// 6.5 GB/s link outweigh the processor's whole share.
    pub fn fewest_slots(&self) -> usize {
        (self.experts.div_ceil(8))
            .max(2 * self.picks)
            .min(self.experts)
    }

    /// The share of a token's picks a bank of `slots` of a layer's `experts`
    /// serves from the card, by recency: read between the points measured on
    /// Qwen3-30B-A3B's own picks ([`Self::fewest_slots`]'s trace). What a
    /// placement by use is worth in work, where its bytes are worth `slots /
    /// experts`.
    pub fn share_served(slots: usize, experts: usize) -> f64 {
        const MEASURED: [(f64, f64); 6] = [
            (0.0, 0.0),
            (0.0625, 0.44),
            (0.125, 0.615),
            (0.25, 0.799),
            (0.46, 0.913),
            (1.0, 1.0),
        ];
        let held = (slots as f64 / experts.max(1) as f64).clamp(0.0, 1.0);
        MEASURED
            .windows(2)
            .find(|w| held <= w[1].0)
            .map_or(1.0, |w| {
                let ((x0, y0), (x1, y1)) = (w[0], w[1]);
                y0 + (y1 - y0) * (held - x0) / (x1 - x0)
            })
    }
}

/// Layer `layer`'s [`BankShape`], or `None` where its routed experts cannot
/// live in a bank: none in the file, or a stack the card's expert kernel cannot read
/// (`StackedExperts::fit` — a type `moe_card::kernel_type` lacks, a width not
/// a multiple of 8, Llama 4's weight applied to the expert's input). The ONE
/// answer the pool places a bank by and the loader makes one by.
pub(crate) fn bank_shape(ct: &gguf_file::Content, layer: usize) -> Option<BankShape> {
    let info = |t: &str| ct.tensor_infos.get(&format!("blk.{layer}.{t}.weight"));
    let dims3 = |i: &gguf_file::TensorInfo| match i.shape.dims() {
        &[e, rows, cols] => Some((i.ggml_dtype, e, rows, cols)),
        _ => None,
    };
    let down = dims3(info("ffn_down_exps")?)?;
    let (gate, up) = match info("ffn_gate_up_exps") {
        Some(fused) => {
            let (t, e, rows, cols) = dims3(fused)?;
            if rows % 2 != 0 {
                return None;
            }
            ((t, e, rows / 2, cols), (t, e, rows / 2, cols))
        }
        None => (dims3(info("ffn_gate_exps")?)?, dims3(info("ffn_up_exps")?)?),
    };
    let experts = down.1;
    if experts == 0 || gate.1 != experts || up.1 != experts {
        return None;
    }
    let arch = gguf_arch_str(ct);
    let routing = crate::inference::layers::MoeRoutingConfig {
        weight_before_ffn: arch == "llama4",
        ..Default::default()
    };
    if !crate::inference::layers::StackedExperts::fit(
        true,
        [gate.0, up.0, down.0],
        [gate.3, down.3],
        routing,
    ) {
        return None;
    }
    let bytes = |(t, _, rows, cols): (candle_core::quantized::GgmlDType, usize, usize, usize)| {
        (rows * cols / t.block_size() * t.type_size()) as u64
    };
    let picks = ct
        .metadata
        .get(&format!("{arch}.expert_used_count"))
        .and_then(|v| v.to_u32().ok())
        .map_or(1, |k| k as usize);
    Some(BankShape {
        slot_bytes: bytes(gate) + bytes(up) + bytes(down),
        experts,
        picks: picks.clamp(1, experts),
        hidden: down.2,
        mid: down.3,
        dense_beside: info("ffn_down").is_some(),
    })
}

/// Metadata extracted from GGUF header, stored in manifest for all nodes.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct GgufTensorMeta {
    /// Tensor name → (offset from tensor_data_start, size in bytes, dtype tag).
    pub tensors: HashMap<String, TensorLocation>,
    /// Offset in the GGUF file where tensor data begins.
    pub tensor_data_offset: u64,
    /// Friendly model name from GGUF `general.name` metadata.
    pub model_name: Option<String>,
    /// Model hyperparameters extracted from GGUF metadata.
    pub head_count: usize,
    pub head_count_kv: usize,
    pub block_count: usize,
    pub embedding_length: usize,
    /// Per-head dimension. Prefers `<arch>.attention.key_length` from GGUF
    /// (Qwen3 uses 128 vs embed/heads=64); falls back to `embedding_length /
    /// head_count`. `serde(default)` so older manifests still deserialize.
    #[serde(default)]
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rms_norm_eps: f64,
    /// DeepSeek-V2/V3 expert count (0 for non-MoE models).
    #[serde(default)]
    pub expert_count: usize,
    /// Experts each token is routed to (`<arch>.expert_used_count`), 0 for a
    /// dense model or a header that does not say. What a token READS of a
    /// mixture-of-experts layer: [`Self::active_bytes_per_layer`].
    #[serde(default)]
    pub expert_used_count: usize,
    /// Raw GGUF architecture string (e.g. "llama", "qwen2", "qwen35").
    #[serde(default)]
    pub architecture: String,
    /// The context the model DECLARES (`<arch>.context_length`), 0 when the
    /// header does not say. What a given node serves is this capped by that
    /// node's ceiling — `split::effective_context_length_with` — so this is the
    /// half a coordinator can know about a peer from the header alone.
    #[serde(default)]
    pub context_length: usize,
    /// How the model pools its hidden states into ONE vector
    /// (`<arch>.pooling_type`: 1 mean, 2 cls, 3 last, 4 rank), 0 when the
    /// header does not say — every generative model. A non-zero value is an
    /// embedding model: [`Self::is_embedding_model`].
    #[serde(default)]
    pub pooling_type: u32,
    /// The last layers that attend an earlier layer's cache instead of keeping
    /// their own (`<arch>.attention.shared_kv_layers`, Gemma 4's E2B/E4B —
    /// [`kv_sources`]), 0 for every other model. A manifest from a build that
    /// predates it reads 0, which charges those layers a cache: the safe side.
    #[serde(default)]
    pub shared_kv_layers: usize,
    /// How each layer keeps a conversation's cache (`kv_budget::KvLayout`),
    /// read off the header with the rest — what a coordinator prices a
    /// peer's room for a prompt by (`scheduler::prompt_kv_bytes_per_layer`):
    /// each layer by its own shape, a windowed one by its window where the
    /// peer's caches slide (#281 (4)). Never carried in a serialized copy;
    /// `None` there, and the bound charges the widest layer at every position.
    #[serde(skip)]
    pub(crate) kv_layout: Option<super::kv_budget::KvLayout>,
    /// A part of this file the loader does not run yet, read off its header
    /// ([`unbuilt_granite_part`]): the model is refused as its family with that
    /// part named ([`Self::refusal`]). An older build's copy reads `None`; the
    /// loader reads the header itself.
    #[serde(default)]
    pub(crate) unbuilt_part: Option<String>,
    /// Weights stored TURNED (`candle_core::quantized::turn`, FUTURE_WORK #837):
    /// a build that does not read the header's word for it multiplies them as they
    /// stand and answers nonsense without an error, so a request for the model goes
    /// only to computers that say they do (`pool::scope::request_scope`). `false`
    /// in an older build's copy.
    #[serde(default)]
    pub(crate) turned: bool,
}

/// Why this build will not run a model to write replies, read off its header.
/// The one answer the loader, the router and auto-manage all act on
/// ([`GgufTensorMeta::refusal`], `SharedState::refused_model`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelRefusal {
    /// A family this build has no loader for (`ModelArch::is_supported`).
    Architecture(String),
    /// An embedding model: it turns text into one vector for search and has
    /// no head trained to predict the next token. Run as a chat model it
    /// repeats a word for as long as it is allowed to (field report
    /// 2026-10-15: Qwen3-Embedding-0.6B, 30 s of "IP address").
    EmbeddingModel,
    /// Weights in a ggml type candle does not read
    /// ([`HeaderCache::unreadable_weights`]).
    UnreadableWeights(u32),
}

impl ModelRefusal {
    /// The error a request for this model is refused with — 400, because no
    /// node and no retry can make this model answer a chat.
    pub fn into_error(self) -> SwarmError {
        match self {
            Self::Architecture(arch) => SwarmError::Validation(format!(
                "Unsupported model architecture '{arch}'. Supported architectures: {}",
                super::ModelArch::supported_list().join(", ")
            )),
            Self::EmbeddingModel => SwarmError::Validation(
                "This model is an embedding model: it turns text into numbers for search \
                 tools and cannot write replies. Choose a chat model instead."
                    .into(),
            ),
            Self::UnreadableWeights(code) => SwarmError::Validation(unreadable_weights(code)),
        }
    }

    /// The tag the model list carries (`cannot_chat`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Architecture(_) => "unsupported_architecture",
            Self::EmbeddingModel => "embedding_model",
            Self::UnreadableWeights(_) => "unreadable_weights",
        }
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TensorLocation {
    /// Byte offset relative to tensor_data_offset.
    pub offset: u64,
    /// Total size in bytes.
    pub size: u64,
}

/// What a header's entry takes of the machine's memory once its weight is read
/// for products: more than its bytes in the file where a processor's kernel
/// reads another layout (`repack::bytes_held`). A shared token table, which
/// stays as the file has it, is charged a little too much.
pub(crate) fn tensor_bytes_in_memory(info: &candle_core::quantized::gguf_file::TensorInfo) -> u64 {
    candle_core::quantized::repack::bytes_held(info.ggml_dtype, tensor_byte_size(info))
}

/// How many bytes of tensor data a header's entry describes — the size every
/// tensor table is cut by (`TensorLocation::size`, and through it
/// `compute_layer_shard_layouts`), so the shard loader compares a table
/// against its header with this same computation.
///
/// Checked arithmetic, because a header can arrive from a peer: a crafted
/// shape must not overflow. `elem_count` is capped at 2^40 (~1 trillion) — no
/// legitimate tensor exceeds it — and an impossible entry answers 0.
pub(crate) fn tensor_byte_size(info: &candle_core::quantized::gguf_file::TensorInfo) -> u64 {
    let block_size = info.ggml_dtype.block_size();
    let elem_count = info.shape.elem_count();
    const MAX_ELEM_COUNT: usize = 1 << 40;
    if block_size == 0 || elem_count > MAX_ELEM_COUNT {
        return 0;
    }
    info.ggml_dtype
        .type_size()
        .checked_mul(elem_count)
        .map(|v| (v / block_size) as u64)
        .unwrap_or(0)
}

impl GgufTensorMeta {
    /// How many of [`kv_layers`] there are, read off the manifest's tensor table — for a
    /// node that prices a model from its manifest rather than its header (the
    /// scheduler's peer bound, `kv_bytes_per_position_per_layer`).
    pub(crate) fn layers_keeping_kv(&self, start: usize, end: usize) -> usize {
        let first_shared = self.block_count.saturating_sub(self.shared_kv_layers);
        (start..end.min(first_shared))
            .filter(|&layer| {
                let markers = recurrent_layer_markers(layer);
                !markers.iter().any(|name| self.tensors.contains_key(name))
            })
            .count()
    }

    /// Does this model run only where ONE computer holds every layer? Gemma 4's
    /// E2B/E4B: each layer adds an input looked up from the prompt's TOKENS
    /// (`per_layer_token_embd`), which only the embedding step has — a later
    /// segment receives hidden states — and the shared layers attend the cache
    /// of a layer that may sit on another computer ([`kv_sources`]). vLLM
    /// forwards the per-layer inputs with the hidden states between pipeline
    /// stages (`Gemma4Model.forward`, `IntermediateTensors["per_layer_inputs"]`);
    /// this build does not, so the planner keeps such a model whole — on this
    /// computer or handed whole to one peer — and the loader refuses a part of
    /// it. A card/processor split inside one worker is whole here.
    ///
    /// Not Qwen4, whose table of the same name one early layer reads: it splits
    /// behind that layer ([`Self::first_cut`]).
    ///
    /// Inkling 2: a layer reads every residual block before it and, in a later
    /// pass of the loop, what the pass before made of them
    /// (`layers::inkling2::Carried`), none of which crosses between computers
    /// yet.
    pub fn runs_only_whole(&self) -> bool {
        let hands_on_more_than_a_row = matches!(
            super::ModelArch::from_gguf_arch(&self.architecture),
            super::ModelArch::Inkling2
        );
        hands_on_more_than_a_row
            || self.shared_kv_layers > 0
            || (self.tensors.contains_key(PER_LAYER_TOKEN_TABLE)
                && self.word_groups_layer().is_none())
    }

    /// The layer that reads Qwen4's table of word groups, by the prompt's words
    /// (`split::word_groups`); `None` for a model with none.
    pub fn word_groups_layer(&self) -> Option<usize> {
        super::word_groups::reading_layer(self.tensors.keys().map(String::as_str))
    }

    /// The first layer a split of this model may be cut at: 1, but behind the
    /// layer that reads the prompt's words where one does
    /// ([`Self::word_groups_layer`]) — only the first segment has them.
    pub fn first_cut(&self) -> u32 {
        self.word_groups_layer()
            .and_then(|layer| u32::try_from(layer + 1).ok())
            .map_or(1, |cut| cut.max(1))
    }

    /// Values one position's row carries between two layers, and so between two
    /// computers: the embedding's width, or Qwen4's residual streams side by
    /// side — the width of the norm that reads them, whose values are f32 as
    /// every one-dimensional tensor's are. What a crossing is priced at and a
    /// peer's rows are believed at.
    pub fn row_width(&self) -> usize {
        self.tensors
            .iter()
            .find(|(name, _)| name.ends_with("hc_attn_norm.weight"))
            .map_or(self.embedding_length, |(_, norm)| {
                (norm.size / std::mem::size_of::<f32>() as u64) as usize
            })
    }

    /// Whether this model reads trees of guesses (#134): its family does
    /// (`ModelArch::reads_draft_trees`) and no layer of it attends another
    /// layer's cache — Gemma 4's E2B/E4B, whose worker refuses one
    /// (`SplitModel::draft_tree_refusal`). Asked of a drafter as of a target: a
    /// drafter that cannot would fail its first tree and end the reply's
    /// guessing, where a chain would have kept it.
    pub fn reads_draft_trees(&self) -> bool {
        self.shared_kv_layers == 0
            && self.word_groups_layer().is_none()
            && crate::inference::model_arch::ModelArch::from_gguf_arch(&self.architecture)
                .reads_draft_trees()
    }

    /// Bytes of the tensors no card holds whatever device the model runs on
    /// ([`host_resident`]) — 1.9 GB of Gemma 4 E2B's 3.4 GB at Q4_K_M, in the
    /// machine's memory; Qwen4's 11.5 GB table, on the disk; 0 for every other
    /// model. A coordinator's bound on a computer's room leaves out what is not
    /// in it (FUTURE_WORK #296).
    pub fn kept_off_the_card(&self) -> KeptOffTheCard {
        let bytes = self
            .tensors
            .iter()
            .filter(|(name, _)| host_resident(name))
            .fold(0u64, |sum, (_, loc)| sum.saturating_add(loc.size));
        if self.word_groups_layer().is_some() {
            KeptOffTheCard {
                in_memory: 0,
                on_disk: bytes,
            }
        } else {
            KeptOffTheCard {
                in_memory: bytes,
                on_disk: 0,
            }
        }
    }

    /// Location of the tensor doubling as the output head on a weight-tied
    /// model, or `None` when the model ships a separate `output.weight`.
    ///
    /// Weight tying means reusing `token_embd.weight` as the LM head, so the
    /// GGUF carries no `output.weight` at all. This is the single definition of
    /// "is this model weight-tied" — the two sidecar writers
    /// (`extract_sidecar_tensors`, `download_sidecar_tensors`) and the
    /// reader (`ShardReader`) all consult it, so a producer can never disagree
    /// with the consumer about which tensor the sidecar holds.
    pub fn tied_output_location(&self) -> Option<&TensorLocation> {
        if self.tensors.contains_key("output.weight") {
            return None;
        }
        self.tensors.get("token_embd.weight")
    }

    /// Every shard-0 tensor this model has that a node WITHOUT shard 0 still
    /// needs: the output head of a weight-tied model, and the RoPE frequency
    /// factors of a model that ships them. **The single list**: the producers
    /// (`extract_sidecar_tensors`, `download_sidecar_tensors`, a load's own
    /// fetch) walk what the parts held need of it ([`Self::side_files_for`]),
    /// the reader (`resolve_sidecars`) all of it, so adding one here reaches
    /// them all — the tied head was the only one until 2026-09-27, and the
    /// factors' absence cost every Llama 3 model its long-context accuracy (#124).
    pub fn sidecar_tensors(&self) -> Vec<SidecarSpec<'_>> {
        let mut out = Vec::new();
        if let Some(location) = self.tied_output_location() {
            out.push(SidecarSpec {
                filename: TIED_OUTPUT_FILENAME,
                what: "tied output head (token_embd.weight)",
                tensor: "token_embd.weight",
                location,
            });
        }
        if let Some(location) = self.tensors.get(ROPE_FREQS_TENSOR) {
            out.push(SidecarSpec {
                filename: ROPE_FREQS_FILENAME,
                what: "RoPE frequency factors (rope_freqs.weight)",
                tensor: ROPE_FREQS_TENSOR,
                location,
            });
        }
        out
    }

    /// Which of [`Self::sidecar_tensors`] a computer holding `held` reads from
    /// a file of their own — **the one answer** for everything that fetches,
    /// cuts or gives back a side file (#673).
    ///
    /// None beside part 0, which carries them, nor for a model held in no part.
    /// The tied head only beside a part that finishes the model: until
    /// 2026-12-22 it was fetched with ANY part, 826 MB of Gemma 4 12B beside a
    /// middle part that never reads it. Gemma 4's RoPE factors are made at the
    /// load (`split::rope::rope_freqs_here`).
    pub fn side_files_for(&self, held: crate::inference::split::HeldParts) -> Vec<SidecarSpec<'_>> {
        if !held.reads_part_0_from_a_file() {
            return Vec::new();
        }
        self.sidecar_tensors()
            .into_iter()
            .filter(|spec| {
                if spec.filename == TIED_OUTPUT_FILENAME {
                    held.finishes()
                } else {
                    self.architecture != "gemma4"
                }
            })
            .collect()
    }

    /// Extract tensor metadata from a GGUF file header on disk.
    /// Only needs to read the header, not the full file.
    pub fn from_gguf_file(path: &Path) -> Result<Self, SwarmError> {
        let ct = read_gguf_header(path)?;
        Self::from_content(&ct)
    }

    /// Extract tensor metadata from an already-parsed GGUF `Content`.
    /// Supports multiple architecture prefixes (llama, qwen2, mistral, etc.).
    pub fn from_content(ct: &gguf_file::Content) -> Result<Self, SwarmError> {
        let model_name = ct
            .metadata
            .get("general.name")
            .and_then(|v| v.to_string().ok().cloned());

        let arch = gguf_arch_str(ct);

        let md_get = |suffix: &str| {
            let key = format!("{arch}.{suffix}");
            ct.metadata
                .get(&key)
                .ok_or_else(|| SwarmError::Internal(format!("Missing GGUF metadata: {key}")))
        };
        let md_u32 = |suffix: &str| -> Result<usize, SwarmError> {
            Ok(md_get(suffix)?
                .to_u32()
                .map_err(|e| SwarmError::Internal(format!("Bad metadata: {e}")))?
                as usize)
        };

        let head_count = head_count_of(ct).ok_or_else(|| {
            SwarmError::Inference(format!(
                "GGUF metadata error: {arch}.attention.head_count is missing or differs by layer"
            ))
        })?;
        if head_count == 0 {
            return Err(SwarmError::Inference(
                "GGUF metadata error: attention.head_count is zero".into(),
            ));
        }
        // Sanity caps on peer-supplied GGUF dimensions. Without these a crafted
        // GGUF file (downloaded from network or from HF) can drive the worker
        // into oversized KV cache / mask allocations and OOM the subprocess.
        // Limits chosen well above any current real architecture:
        // - block_count (= layer count): 256 is 2× DeepSeek's 128
        // - embedding_length: 65 536 is 4× any current 70B model's hidden dim
        // - head_count: 256 (Llama-3 70B has 64)
        const MAX_BLOCK_COUNT: usize = 256;
        const MAX_EMBEDDING_LENGTH: usize = 65_536;
        const MAX_HEAD_COUNT: usize = 256;
        if head_count > MAX_HEAD_COUNT {
            return Err(SwarmError::Inference(format!(
                "GGUF metadata error: attention.head_count={head_count} exceeds cap {MAX_HEAD_COUNT}"
            )));
        }
        let block_count = md_u32("block_count")?;
        if block_count > MAX_BLOCK_COUNT {
            return Err(SwarmError::Inference(format!(
                "GGUF metadata error: block_count={block_count} exceeds cap {MAX_BLOCK_COUNT}"
            )));
        }
        // Next-token-prediction (MTP) blocks are stored as extra decoder blocks
        // after the model's own and are NOT run by an ordinary forward —
        // llama.cpp: `n_layer() = n_layer_all - n_layer_nextn`, "loaded as extra
        // decoder blocks but not executed in the main pass" (`models/qwen35.cpp`).
        // Every planner and loader reads this count as the layers to run.
        let block_count = block_count.saturating_sub(md_u32("nextn_predict_layers").unwrap_or(0));
        let embedding_length = md_u32("embedding_length")?;
        if embedding_length == 0 || embedding_length > MAX_EMBEDDING_LENGTH {
            return Err(SwarmError::Inference(format!(
                "GGUF metadata error: embedding_length={embedding_length} out of range (1..={MAX_EMBEDDING_LENGTH})"
            )));
        }
        // The KV shape of the WIDEST layer (`attention_shapes`): one shape for
        // most families; Gemma 4's windowed and global layers differ, and every
        // estimate that charges each layer this one shape is then an upper
        // bound (9-14% over on the real files) rather than an undercount.
        // head_dim: attention.key_length when named (Qwen3 uses 128 vs embed/heads=64).
        let widest = attention_shapes(ct)?
            .into_iter()
            .max_by_key(AttentionShape::kv_width)
            .ok_or_else(|| SwarmError::Inference("GGUF metadata error: no layers".into()))?;
        let (head_count_kv, head_dim) = (widest.n_kv_head, widest.head_dim);
        if head_count_kv > MAX_HEAD_COUNT {
            return Err(SwarmError::Inference(format!(
                "GGUF metadata error: attention.head_count_kv={head_count_kv} exceeds cap {MAX_HEAD_COUNT}"
            )));
        }
        // rope.dimension_count may not exist for all architectures — derive from
        // head_dim. The global layers' (a windowed layer's own is in its shape).
        let rope_dim = md_get("rope.dimension_count")
            .and_then(|v| v.to_u32().map_err(SwarmError::internal))
            .unwrap_or_else(|_| {
                ct.metadata
                    .get(&format!("{arch}.attention.key_length"))
                    .and_then(|v| v.to_u32().ok())
                    .unwrap_or((embedding_length / head_count) as u32)
            }) as usize;
        let rms_norm_eps = md_get("attention.layer_norm_rms_epsilon")?
            .to_f32()
            .map_err(|e| SwarmError::Internal(format!("Bad metadata: {e}")))?
            as f64;
        let rope_freq_base = ct
            .metadata
            .get(&format!("{arch}.rope.freq_base"))
            .and_then(|v| v.to_f32().ok())
            .unwrap_or(10000f32);

        let mut tensors = HashMap::new();
        for (name, info) in &ct.tensor_infos {
            tensors.insert(
                name.clone(),
                TensorLocation {
                    offset: info.offset,
                    size: tensor_byte_size(info),
                },
            );
        }

        // Read expert count for DeepSeek-V2/V3 models
        let expert_count = ct
            .metadata
            .get(&format!("{arch}.expert_count"))
            .and_then(|v| v.to_u32().ok())
            .unwrap_or(0) as usize;
        let expert_used_count = ct
            .metadata
            .get(&format!("{arch}.expert_used_count"))
            .and_then(|v| v.to_u32().ok())
            .unwrap_or(0) as usize;
        let context_length = ct
            .metadata
            .get(&format!("{arch}.context_length"))
            .and_then(|v| v.to_u32().ok())
            .unwrap_or(0) as usize;
        // Ollama's rule (`server/images.go`, `ggufCapabilities`): a GGUF that
        // names a pooling type is an embedding model, not a completion one.
        // llama.cpp's converter writes the key only for embedding models;
        // NONE (0) is read as "not said", so a generative file that spells it
        // out still loads.
        let pooling_type = ct
            .metadata
            .get(&format!("{arch}.pooling_type"))
            .and_then(|v| v.to_u32().ok())
            .unwrap_or(0);
        let shared_kv_layers = kv_sources(ct).iter().filter(|s| s.is_some()).count();

        let mut meta = GgufTensorMeta {
            tensors,
            tensor_data_offset: ct.tensor_data_offset,
            model_name,
            head_count,
            head_count_kv,
            block_count,
            embedding_length,
            head_dim,
            rope_dim,
            rope_freq_base,
            rms_norm_eps,
            expert_count,
            expert_used_count,
            architecture: arch,
            context_length,
            pooling_type,
            shared_kv_layers,
            kv_layout: None,
            unbuilt_part: unbuilt_granite_part(ct)
                .or_else(|| unbuilt_qwen4_part(ct))
                .or_else(|| unbuilt_inkling_part(ct))
                .or_else(|| unbuilt_lfm2_part(ct))
                .or_else(|| unbuilt_mistral3_part(ct))
                .or_else(|| unbuilt_hunyuan_part(ct))
                .map(str::to_string),
            turned: candle_core::quantized::turn::is_said_in(&ct.metadata),
        };
        meta.kv_layout =
            super::kv_budget::KvLayout::read(ct, &meta, meta.context_length.max(1)).ok();
        Ok(meta)
    }

    /// An embedding model — see [`Self::pooling_type`].
    pub fn is_embedding_model(&self) -> bool {
        self.pooling_type != 0
    }

    /// Why this build will not run this model to write replies, or `None`.
    pub fn refusal(&self) -> Option<ModelRefusal> {
        if !super::ModelArch::from_gguf_arch(&self.architecture).is_supported() {
            return Some(ModelRefusal::Architecture(self.architecture.clone()));
        }
        if let Some(part) = self.unbuilt_gemma4_part() {
            return Some(ModelRefusal::Architecture(format!("gemma4 with {part}")));
        }
        if let Some(part) = &self.unbuilt_part {
            return Some(ModelRefusal::Architecture(format!(
                "{} with {part}",
                self.architecture
            )));
        }
        self.is_embedding_model()
            .then_some(ModelRefusal::EmbeddingModel)
    }

    /// The part of a Gemma 4 file the loader does not run yet, read off its
    /// tensor table: a scale on its experts' gate or up projection, which
    /// llama.cpp reads and no file met so far carries. Loaded without it, the
    /// model would run with that part missing and write nonsense, so it is
    /// refused instead. The 26B-A4B's experts run (#115 (3b)), and the
    /// E2B/E4B's per-layer embeddings and shared caches (#115 (3c)).
    fn unbuilt_gemma4_part(&self) -> Option<&'static str> {
        if self.architecture != "gemma4" {
            return None;
        }
        const UNREAD_SCALES: [&str; 3] = [
            ".ffn_gate_exps.scale",
            ".ffn_up_exps.scale",
            ".ffn_gate_up_exps.scale",
        ];
        self.tensors
            .keys()
            .any(|name| UNREAD_SCALES.iter().any(|s| name.ends_with(s)))
            .then_some("a scale on its experts' gate or up projection")
    }

    /// The weight bytes ONE token reads per layer, on average over the model:
    /// every `blk.*` tensor, a mixture-of-experts layer's expert stacks
    /// (`_exps`) only for the share a token is routed to (`expert_used_count /
    /// expert_count`), and the output projection, which every token reads whole
    /// (the token embedding is one row, so it counts only where it IS the
    /// output projection — a tied model; Gemma 4 E2B/E4B's per-layer table,
    /// [`host_resident`], is a row per token too and never counts — it is over
    /// half the E2B's file). Decode reads these bytes once per token,
    /// so time per layer scales with them — the quantity the route planner's
    /// per-layer prior is a fraction of (FUTURE_WORK #250; Petals measures each
    /// model's own blocks for the same reason).
    ///
    /// `None` when the header lists no layers, or lists expert stacks but not
    /// how many experts a token uses: a guess at the active share could be off
    /// by the whole expert count.
    pub fn active_bytes_per_layer(&self) -> Option<f64> {
        self.bytes_per_layer(true)
    }

    /// The weight bytes per layer the model HOLDS — every expert of a
    /// mixture-of-experts layer, not the share a token is routed to — counted
    /// over the same tensors as [`Self::active_bytes_per_layer`]. Over it, how
    /// many times more a model holds than one token reads: 1 for a dense model,
    /// 8.5 for Qwen3-30B-A3B at Q2_K and 9.6 at Q4_K_M (8 of 128 experts; its
    /// attention and output projection are read whole). `None` where the active figure
    /// is, so the two are always read as a pair.
    pub fn stored_bytes_per_layer(&self) -> Option<f64> {
        self.active_bytes_per_layer()?;
        self.bytes_per_layer(false)
    }

    /// The share of [`Self::active_bytes_per_layer`] a token reads from
    /// routed expert stacks — the tensors [`routed_expert_bytes`] counts, at
    /// `expert_used_count / expert_count` — 0 for a dense model. What a layer
    /// keeping its experts in the machine's memory (`process_pool::card_split`,
    /// #138 (3)) reads on the processor while its card reads the rest, so the
    /// route planner prices such a layer by it (FUTURE_WORK #481 (1); Fiddler,
    /// arXiv 2402.07033). `None` where the active figure is.
    pub fn active_expert_share(&self) -> Option<f64> {
        let active = self.active_bytes_per_layer()?;
        if active <= 0.0 || self.block_count == 0 {
            return None;
        }
        const ROUTED: [&str; 4] = [
            ".ffn_gate_exps.weight",
            ".ffn_up_exps.weight",
            ".ffn_gate_up_exps.weight",
            ".ffn_down_exps.weight",
        ];
        let routed: f64 = self
            .tensors
            .iter()
            .filter(|(name, _)| {
                name.starts_with("blk.") && ROUTED.iter().any(|t| name.ends_with(t))
            })
            .map(|(_, loc)| loc.size as f64)
            .sum();
        if routed == 0.0 {
            return Some(0.0);
        }
        let used = self.expert_used_count.min(self.expert_count) as f64 / self.expert_count as f64;
        Some((routed * used / self.block_count as f64 / active).clamp(0.0, 1.0))
    }

    fn bytes_per_layer(&self, routed_share_only: bool) -> Option<f64> {
        if self.block_count == 0 {
            return None;
        }
        let tied = !self.tensors.contains_key("output.weight");
        // A layer the model runs several times is read as many times a token.
        let passes = |name: &str| match (segment_tensor(name), &self.kv_layout) {
            (SegmentTensor::Layer(layer), Some(layout)) if routed_share_only => {
                layout.passes(layer) as f64
            }
            _ => 1.0,
        };
        let mut bytes = 0.0_f64;
        for (name, loc) in &self.tensors {
            let size = loc.size as f64 * passes(name);
            if name.starts_with("blk.") {
                if name.contains("_exps") && routed_share_only {
                    if self.expert_count == 0 || self.expert_used_count == 0 {
                        return None;
                    }
                    bytes += size * self.expert_used_count.min(self.expert_count) as f64
                        / self.expert_count as f64;
                } else {
                    bytes += size;
                }
            } else if (name != "token_embd.weight" || tied) && !host_resident(name) {
                bytes += size;
            }
        }
        Some(bytes / self.block_count as f64)
    }
}

/// Tokenizer metadata extracted from GGUF header — consolidates all vocab/BOS/EOS/template
/// extraction that was previously duplicated across 9 call sites.
#[derive(Clone, Debug, Default)]
pub struct GgufTokenizerMeta {
    pub vocab: Vec<String>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    /// All EOS token IDs (primary + extras from `eos_token_ids` array).
    pub eos_token_ids: Vec<u32>,
    pub chat_template: Option<String>,
    pub merges: Vec<String>,
    pub pre_tokenizer: String,
    pub tokenizer_model: String,
    pub scores: Vec<f32>,
    pub add_space_prefix: bool,
    pub add_bos_token: bool,
    /// `tokenizer.ggml.token_type`, one per vocabulary entry (GGUF's
    /// `llama_token_type`: 1 normal, 2 unknown, 3 CONTROL, 4 USER_DEFINED,
    /// 5 unused, 6 byte). Empty when the file carries none. **The vocabulary's
    /// own answer to "is this a special token"** — see
    /// `tokenizer::declared_special`.
    pub token_types: Vec<i32>,
    /// `general.architecture` ("llama" when absent, as [`gguf_arch_str`]
    /// answers). Read by [`special_token_spacing_for`] — a property of the
    /// family's tokenizer the GGUF has no key for.
    pub architecture: String,
}

/// Pre-tokenizers that make a GPT-2-style BPE vocabulary prepend BOS when the
/// GGUF does not say — llama.cpp's own list (`llama_vocab::impl::load`, the
/// `add_bos = true` arms of the pre-tokenizer switch). Every OTHER BPE vocabulary
/// defaults to no BOS there, which is what the model was converted against.
const BPE_PRE_TOKENIZERS_THAT_ADD_BOS: &[&str] = &[
    "llama3",
    "llama-v3",
    "llama-bpe",
    "falcon3",
    "falcon-h1",
    "pixtral",
    "midm-2.0",
    "lfm2",
    "jina-v5-nano",
    "tekken",
    "tekken-num3",
    "chameleon",
];

/// Pre-tokenizers whose models take NO BOS whatever the file declares:
/// llama.cpp sets `special_bos_id = LLAMA_TOKEN_NULL` for them. GLM-4's GGUF
/// declares `bos_token_id = <|endoftext|>` — which is also one of its EOS
/// tokens — and omits `add_bos_token`; prepending it put an end-of-text marker
/// in front of every prompt (FUTURE_WORK #97).
const BPE_PRE_TOKENIZERS_WITHOUT_BOS: &[&str] = &["glm4", "glm5", "chatglm-bpe", "inkling2"];

/// Whether a prompt gets a BOS token, by llama.cpp's rules
/// (`llama_vocab::impl::load`): the file's own `add_bos_token` when present;
/// otherwise TRUE for a SentencePiece vocabulary (`tokenizer.ggml.model =
/// "llama"`) and, for a GPT-2-style BPE one, true only for the pre-tokenizers
/// that ask for it. A pre-tokenizer with no BOS at all overrides the key.
///
/// The old rule defaulted every vocabulary to true, on a comment saying the
/// flag "is consumed solely by the SPM path" — it was not: `SplitTokenizer`
/// prepends BOS for every variant.
///
/// Gemma 4's vocabulary takes BOS even where its file says not to: llama.cpp
/// overrides the key "for Gemma4" (llama.cpp PR #21500).
fn add_bos_by_llama_cpp_rules(declared: Option<bool>, tokenizer_model: &str, pre: &str) -> bool {
    if BPE_PRE_TOKENIZERS_WITHOUT_BOS.contains(&pre) {
        return false;
    }
    if tokenizer_model == "gemma4" {
        return true;
    }
    declared.unwrap_or(match tokenizer_model {
        "llama" => true,
        "gpt2" => BPE_PRE_TOKENIZERS_THAT_ADD_BOS.contains(&pre),
        _ => false,
    })
}

/// How a SentencePiece vocabulary of this ARCHITECTURE treats the text beside
/// a special token — the one place it is decided.
///
/// `phi3` is the one family that differs: its Hugging Face `tokenizer.json`
/// marks every added token but `<unk>`, `<s>` and `<|endoftext|>` `rstrip`,
/// and prefixes `▁` per segment. Checked against that file on this fleet's
/// Phi-3.5-mini: 5 of 8 prompts matched before, every chat prompt differing,
/// each by the newline after `<|user|>`/`<|end|>`/`<|assistant|>`. A `phi3`
/// GGUF with a GPT-2 vocabulary (Phi-4-mini) never reaches the SentencePiece
/// encoder, so this cannot touch it.
///
/// Keyed on the architecture, not on `general.name` as llama.cpp keys it
/// ("phi-3"/"phi3" in the lowercased name), which misses this fleet's
/// "Phi 3.5 Mini Instruct".
pub(crate) fn special_token_spacing_for(architecture: &str) -> SpecialTokenSpacing {
    match architecture {
        "phi3" => SpecialTokenSpacing::StripAfterSpecialAndPrefixEach,
        _ => SpecialTokenSpacing::FirstSegmentOnly,
    }
}

/// Token strings that END GENERATION, searched for BY NAME in the vocabulary.
///
/// **A model's declared EOS is not reliably the token it ends its turn with.**
/// Phi-3/3.5/4 declare `eos_token_id = <|endoftext|>` and close every assistant
/// turn with `<|end|>` — a different token, 32007 in Phi-3.5 — and their GGUFs
/// carry no `eot_token_id` key to say so. Nothing then stopped generation: the
/// model ended its turn and carried on, inventing a second assistant turn and a
/// fabricated user turn until `max_tokens`. Reproduced on v0.3.171 with a plain
/// no-tools request to Phi-3.5 ("Say exactly: hello" → 120/120 tokens,
/// `finish_reason: "length"`, a fabricated Chinese user turn at the end).
///
/// The symptom differs by vocabulary family, from this one cause, which is why
/// it read as two unrelated bugs in the field:
///
/// - **SentencePiece vocab** (Phi-3.5's GGUF): `PieceDecoder::decode` maps a
///   `<…>` token the vocabulary does not declare text to empty, so the CONTROL
///   `<|end|>` vanishes and the run-on is INVISIBLE.
/// - **GPT-2 byte BPE vocab** (Phi-4-mini's GGUF): the same token decodes to
///   its literal characters, so `<|end|>` LEAKS into visible content and the
///   reply runs on after it.
///
/// Searching the vocabulary by name is llama.cpp's approach
/// (`llama_vocab::impl::load`, which populates `special_eog_ids` from this same
/// kind of candidate list) rather than a per-architecture table of ids: a name
/// is stable across quantisations and vocab sizes, an id is not.
///
/// Kept to markers whose ONLY role is ending a turn. Three deliberate absences,
/// each one a way this could go wrong:
///
/// - **`<|user|>` / `<|assistant|>` / `<|system|>`** open a turn. A model
///   emitting one has gone wrong, but that is a stop-string concern
///   (`chat_template::extract_stop_strings`), not an end-of-generation token.
/// - **`</s>` and `<eos>`**, which llama.cpp's own candidate list does carry.
///   Every marker above is a `<|…|>` form whose only role in any family is
///   ending a turn; these two instead sit in the vocabulary of families that
///   never emit them — Phi-3.5's SPM vocab holds `</s>` at id 2 and ends its
///   turns with `<|end|>`. Adopting them would add a silent-truncation risk to
///   every such model with nothing demonstrating it is needed, and the severity
///   ordering below settles that: a wrong EOS truncates SILENTLY, an unknown one
///   at worst runs to `max_tokens`. A genuine Llama-2 vocabulary still gets id 2
///   from the narrowly-scoped `ids.is_empty() && plausible(2)` branch in
///   [`GgufTokenizerMeta::eos_tokens_with_arch_fallback`], which fires only when
///   the model declared nothing at all.
const END_OF_GENERATION_TOKENS: &[&str] = &[
    "<|end|>",
    "<|eot_id|>",
    // Muse closes its turn with `<|eot|>`; its `<|eom|>` ends a message INSIDE
    // a reply (`inference::harmony`) and is not on this list or llama.cpp's.
    "<|eot|>",
    "<|eom_id|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|end_of_text|>",
    "<end_of_turn>",
    "<|return|>",
    "<|call|>",
    // Gemma 4 closes a turn with `<turn|>` and hands a tool call back with
    // `<|tool_response>` — both on llama.cpp's list, both found only there.
    "<turn|>",
    "<|tool_response>",
];

/// The token whose end-of-generation meaning is CONDITIONAL on its neighbours.
const CONDITIONAL_END_TOKEN: &str = "<|end|>";

/// A vocabulary carrying any of these uses `<|end|>` to close a MESSAGE, not to
/// end generation — so `<|end|>` must NOT stop the reply there.
///
/// `<|return|>` + `<|call|>` is OpenAI's harmony format (gpt-oss); `<|calls|>` +
/// `<|flush|>` is solar-open. Both emit `<|end|>` between messages of a reply
/// that is still being written, so stopping on it truncates every such reply at
/// its first message. **This guard is the reason to read upstream before
/// shipping a one-line fix**: adding `<|end|>` unconditionally is correct for
/// Phi and silently breaks harmony models, and llama.cpp carries the same
/// exclusion for the same reason.
const END_IS_MESSAGE_BOUNDARY_MARKERS: &[&str] =
    &["<|return|>", "<|call|>", "<|calls|>", "<|flush|>"];

/// Whether `<|end|>` ends a reply in this vocabulary ([`END_IS_MESSAGE_BOUNDARY_MARKERS`]).
fn end_ends_a_reply(vocab: &[String]) -> bool {
    !vocab
        .iter()
        .any(|t| END_IS_MESSAGE_BOUNDARY_MARKERS.contains(&t.as_str()))
}

/// The token that ends a turn where the file names one beside its EOS
/// (`tokenizer.ggml.eot_token_id`, which llama.cpp reads), and whether the EOS is then no
/// marker at all but an ordinary word: Hy-MT2 7B's file calls `$` its EOS, so a translation
/// with a price in it ended there, and names `<|eos|>` here. Both are read off the file's own
/// kinds of token (1 an ordinary word, 3 a control token), never off their spelling.
fn named_end_of_turn(
    eot: Option<u32>,
    eos: Option<u32>,
    vocab: &[String],
    kinds: &[i32],
) -> Option<(u32, bool)> {
    let is = |id: u32, kind: i32| kinds.get(id as usize) == Some(&kind);
    let eot = eot.filter(|&id| is(id, 3))?;
    let between_messages = vocab.get(eot as usize).map(String::as_str)
        == Some(CONDITIONAL_END_TOKEN)
        && !end_ends_a_reply(vocab);
    (!between_messages).then(|| (eot, eos.is_some_and(|id| is(id, 1))))
}

/// Does this vocabulary entry look like an end-of-turn marker rather than an
/// ordinary token?
///
/// Every family wraps its turn markers in angle brackets — `</s>`, `<|eot_id|>`,
/// `<|im_end|>`, `<end_of_turn>` — while ordinary tokens (`#`, `$`, `the`) are
/// bare. Byte tokens are wrapped too (`<0x0A>`) and are explicitly NOT turn
/// markers, which is the one case a naive bracket check gets wrong.
///
/// This exists so a fallback EOS id can be VERIFIED instead of assumed. See
/// [`GgufTokenizerMeta::eos_tokens_with_arch_fallback`] for what assuming cost.
pub fn looks_like_end_of_turn(token: &str) -> bool {
    let t = token.trim();
    if t.len() <= 2 || !t.starts_with('<') || !t.ends_with('>') {
        return false;
    }
    let inner = &t[1..t.len() - 1];
    let inner = inner.strip_prefix('|').unwrap_or(inner);
    let inner = inner.strip_suffix('|').unwrap_or(inner);
    !inner.to_ascii_lowercase().starts_with("0x")
}

impl GgufTokenizerMeta {
    /// Extract tokenizer metadata from a GGUF header file on disk.
    pub fn from_gguf_file(path: &Path) -> Result<Self, SwarmError> {
        let ct = read_gguf_header(path)?;
        Ok(Self::from_content(&ct))
    }

    /// Extract tokenizer metadata from an already-parsed GGUF Content.
    pub fn from_content(ct: &gguf_file::Content) -> Self {
        let md = &ct.metadata;

        let vocab: Vec<String> = md
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.to_vec().ok())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.to_string().ok().cloned())
                    .collect()
            })
            .unwrap_or_default();

        let bos_token_id = md
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.to_u32().ok());

        let mut eos_token_id = md
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.to_u32().ok());

        // Collect all EOS IDs: primary + extras array
        let mut eos_ids = Vec::new();
        if let Some(id) = eos_token_id {
            eos_ids.push(id);
        }
        if let Some(extra) = md
            .get("tokenizer.ggml.eos_token_ids")
            .and_then(|v| v.to_vec().ok())
        {
            for v in extra {
                if let Ok(id) = v.to_u32() {
                    if !eos_ids.contains(&id) {
                        eos_ids.push(id);
                    }
                }
            }
        }

        let token_types: Vec<i32> = md
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.to_vec().ok())
            .map(|arr| arr.iter().filter_map(|v| v.to_i32().ok()).collect())
            .unwrap_or_default();
        let eot = md
            .get("tokenizer.ggml.eot_token_id")
            .and_then(|v| v.to_u32().ok());
        if let Some((eot, in_place_of_eos)) =
            named_end_of_turn(eot, eos_token_id, &vocab, &token_types)
        {
            if in_place_of_eos {
                eos_ids.retain(|&id| Some(id) != eos_token_id);
                eos_token_id = Some(eot);
            }
            if !eos_ids.contains(&eot) {
                eos_ids.push(eot);
            }
        }

        let chat_template = md
            .get("tokenizer.chat_template")
            .and_then(|v| v.to_string().ok().cloned());

        let merges: Vec<String> = md
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.to_vec().ok())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.to_string().ok().cloned())
                    .collect()
            })
            .unwrap_or_default();

        let pre_tokenizer = md
            .get("tokenizer.ggml.pre")
            .and_then(|v| v.to_string().ok().cloned())
            .unwrap_or_else(|| "gpt2".to_string());

        let tokenizer_model = md
            .get("tokenizer.ggml.model")
            .and_then(|v| v.to_string().ok().cloned())
            .unwrap_or_else(|| "gpt2".to_string());

        let scores: Vec<f32> = md
            .get("tokenizer.ggml.scores")
            .and_then(|v| v.to_vec().ok())
            .map(|arr| arr.iter().filter_map(|v| v.to_f32().ok()).collect())
            .unwrap_or_default();

        let add_space_prefix = md
            .get("tokenizer.ggml.add_space_prefix")
            .and_then(|v| v.to_bool().ok())
            .unwrap_or(true);

        // Defaulting to false meant every Llama-family GGUF that simply omits
        // the key — TinyLlama and Phi-3.5 among them — was prefilled with no
        // BOS at position 0, which is out-of-distribution for models trained
        // with one and produced degenerate replies. Defaulting to TRUE for
        // every vocabulary then gave GLM-4 an end-of-text marker in front of
        // every prompt. llama.cpp's per-tokenizer rule is the reference.
        let add_bos_token = add_bos_by_llama_cpp_rules(
            md.get("tokenizer.ggml.add_bos_token")
                .and_then(|v| v.to_bool().ok()),
            &tokenizer_model,
            &pre_tokenizer,
        );

        Self {
            vocab,
            bos_token_id,
            eos_token_id,
            eos_token_ids: eos_ids,
            chat_template,
            merges,
            pre_tokenizer,
            tokenizer_model,
            scores,
            add_space_prefix,
            add_bos_token,
            token_types,
            architecture: gguf_arch_str(ct),
        }
    }

    /// Resolve BOS token ID to its string representation from the vocab.
    pub fn bos_string(&self) -> String {
        self.bos_token_id
            .and_then(|id| self.vocab.get(id as usize))
            .cloned()
            .unwrap_or_default()
    }

    /// Resolve primary EOS token ID to its string representation from the vocab.
    pub fn eos_string(&self) -> String {
        self.eos_token_id
            .and_then(|id| self.vocab.get(id as usize))
            .cloned()
            .unwrap_or_default()
    }

    /// End-of-generation ids found by NAME in this model's own vocabulary.
    ///
    /// The answer to "which tokens actually end a reply", independent of what
    /// the GGUF declared as EOS — see [`END_OF_GENERATION_TOKENS`] for the
    /// Phi-3/3.5/4 case that made this necessary and
    /// [`END_IS_MESSAGE_BOUNDARY_MARKERS`] for the harmony exclusion.
    ///
    /// Needs only the vocabulary, so every path that resolves EOS ids can share
    /// it whether or not it knows the architecture.
    pub fn end_of_generation_ids_from_vocab(&self) -> Vec<u32> {
        if self.vocab.is_empty() {
            return Vec::new();
        }
        // `<|end|>` ends generation only when this vocabulary is not one of the
        // formats that use it as a message separator.
        let end_is_terminal = end_ends_a_reply(&self.vocab);

        self.vocab
            .iter()
            .enumerate()
            .filter(|(_, tok)| {
                let t = tok.as_str();
                END_OF_GENERATION_TOKENS.contains(&t)
                    && (end_is_terminal || t != CONDITIONAL_END_TOKEN)
            })
            .map(|(id, _)| id as u32)
            .collect()
    }

    /// Get EOS token IDs with architecture-specific fallbacks.
    ///
    /// **Every candidate this adds is checked against the vocabulary first.**
    /// The old `ids.push(2)` — commented "common default" — is Llama-2's `</s>`
    /// and an ORDINARY TOKEN in every later family: `#` in Qwen2.5, an
    /// unremarkable byte token in Llama-3 and Gemma. Treating it as end-of-turn
    /// truncates a reply at its first `#`, which for a coding model is a Rust
    /// attribute, a Python comment or a markdown heading — i.e. the first token
    /// of a perfectly good answer. The caller sees `completion_tokens: 1` and
    /// `finish_reason: "stop"` with no error and no stop sequence matched.
    ///
    /// A wrong EOS truncates SILENTLY; an unknown one at worst lets the reply
    /// run to `max_tokens`. Those are not close in severity, so when nothing can
    /// be verified this returns EMPTY rather than guessing.
    ///
    /// **A declared EOS is trusted but never assumed complete.** The per-family
    /// id lists below only ever ran when a GGUF declared NOTHING, so a model
    /// that declares one EOS and ends its turns with another got no help from
    /// them at all — which is every Phi-3/3.5/4 GGUF. The vocabulary search in
    /// [`Self::end_of_generation_ids_from_vocab`] is merged in unconditionally
    /// for that reason.
    pub fn eos_tokens_with_arch_fallback(&self, arch: &str) -> Vec<u32> {
        let mut ids = self.eos_token_ids.clone();
        // A declared EOS is trusted, but it is not assumed to be COMPLETE: a
        // model that ends its turns with a token it did not declare stops on
        // nothing. Merged before the `ids.is_empty()` fallback below so a
        // vocabulary that names its own turn-ender is never given a guess
        // instead.
        for id in self.end_of_generation_ids_from_vocab() {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        // Verify against the vocabulary when we have one; trust the
        // architecture when we do not, since an unreadable vocab is not
        // evidence against an id the architecture is sure of.
        let plausible = |id: u32| {
            self.vocab.is_empty()
                || self
                    .vocab
                    .get(id as usize)
                    .is_some_and(|t| looks_like_end_of_turn(t))
        };
        if ids.is_empty() && plausible(2) {
            ids.push(2); // Llama-2's `</s>`, and only when the vocab agrees
        }
        // Qwen2 uses additional EOS tokens
        if arch.starts_with("qwen") {
            for &extra in &[151643u32, 151645] {
                if !ids.contains(&extra) && plausible(extra) {
                    ids.push(extra);
                }
            }
        }
        // Gemma uses token 107 (<end_of_turn>) as EOS
        if (arch == "gemma" || arch == "gemma2") && !ids.contains(&107) && plausible(107) {
            ids.push(107);
        }
        // Gemma 4 declares `<turn|>` and also ends a plain completion with
        // `<eos>` (id 1), which llama.cpp stops on: `<eos>` is on its list "for
        // gemma4" (`llama_vocab::impl::load`). Kept to this family — see
        // `END_OF_GENERATION_TOKENS` on why `<eos>` is not on that list.
        if arch == "gemma4" && !ids.contains(&1) && plausible(1) {
            ids.push(1);
        }
        ids
    }

    /// Build a `SplitTokenizer` from extracted metadata, or `None` if vocab is empty.
    pub fn build_tokenizer(&self) -> Option<SplitTokenizer> {
        if self.vocab.is_empty() {
            return None;
        }
        if !self.merges.is_empty() {
            Some(SplitTokenizer::from_bpe(
                &self.vocab,
                &self.merges,
                &self.pre_tokenizer,
                &self.tokenizer_model,
                self.add_bos_token,
                self.bos_token_id,
                &self.token_types,
            ))
        } else if self.tokenizer_model == "llama" && !self.scores.is_empty() {
            Some(
                SplitTokenizer::from_sentencepiece(
                    &self.vocab,
                    &self.scores,
                    self.add_space_prefix,
                    self.add_bos_token,
                    self.bos_token_id,
                    &self.token_types,
                )
                .with_special_token_spacing(special_token_spacing_for(&self.architecture)),
            )
        } else {
            None
        }
    }
}

// ── GGUF Header Extraction ──

/// Save the raw GGUF header (metadata + tensor info table) to a file.
/// The header is everything from byte 0 up to (but not including) `tensor_data_offset`.
/// This allows nodes without shard_000 to reconstruct the GGUF parsing context.
///
/// The source can be a full GGUF file, OR shard_000.bin (which is the first
/// 512MB of the GGUF and always contains the complete header, since headers
/// are typically only a few MB).
pub fn save_gguf_header(gguf_or_shard0_path: &Path, output_path: &Path) -> Result<(), SwarmError> {
    let ct = read_gguf_header(gguf_or_shard0_path)?;

    let header_size = ct.tensor_data_offset as usize;
    // SEC: Cap header allocation to prevent OOM from malicious GGUF files
    const MAX_GGUF_HEADER_SIZE: usize = 64 * 1024 * 1024; // 64 MB
    if header_size > MAX_GGUF_HEADER_SIZE {
        return Err(SwarmError::Internal(format!(
            "GGUF header too large: {} bytes (max {})",
            header_size, MAX_GGUF_HEADER_SIZE
        )));
    }
    let mut header_buf = vec![0u8; header_size];
    // A second, unbuffered handle on purpose: this is one `read_exact` of the
    // whole header, not the parse's thousands of small reads, so a buffer would
    // only copy the bytes twice. Freshly opened, so it is already at offset 0.
    let mut file = std::fs::File::open(gguf_or_shard0_path).map_err(SwarmError::Io)?;
    file.read_exact(&mut header_buf).map_err(SwarmError::Io)?;

    if let Some(parent) = output_path.parent() {
        std::fs::create_dir_all(parent).map_err(SwarmError::Io)?;
    }
    // SEC: Atomic write to prevent corruption on kill/crash
    let tmp_path = output_path.with_extension("bin.tmp");
    std::fs::write(&tmp_path, &header_buf).map_err(SwarmError::Io)?;
    std::fs::rename(&tmp_path, output_path).map_err(SwarmError::Io)?;

    tracing::info!(
        header_bytes = header_size,
        path = %output_path.display(),
        "Saved GGUF header for shard-only operation"
    );
    Ok(())
}

/// Cut `gguf_header.bin` from a file in the model directory that begins with
/// the GGUF: `shard_000.bin` where the model is held as ONE part, the whole
/// file, or the GGUF `source_path` names.
///
/// A part cut at its layers' tensors (every model of more than one part)
/// begins with its first tensor and holds no header (#589): its parse fails
/// and the source path is tried next. Such a node takes the header from
/// HuggingFace or a holder (`SharedState::model_header_here`).
pub fn ensure_gguf_header(model_dir: &Path) -> Result<(), SwarmError> {
    let header_path = model_dir.join(crate::model::shard::HEADER_FILENAME);
    if header_path.exists() {
        return Ok(());
    }

    let shard0_path = model_dir.join("shard_000.bin");
    if shard0_path.exists() {
        match save_gguf_header(&shard0_path, &header_path) {
            Ok(()) => return Ok(()),
            Err(e) => tracing::debug!(
                model_dir = %model_dir.display(),
                error = %e,
                "shard_000.bin does not begin with the GGUF header: a part cut at its layers"
            ),
        }
    }

    // Try source_path as a fallback (with path containment check)
    let source_path_file = model_dir.join("source_path");
    if source_path_file.exists() {
        if let Ok(path_str) = std::fs::read_to_string(&source_path_file) {
            let gguf_path = std::path::PathBuf::from(path_str.trim());
            // SEC: Canonicalize both paths to prevent traversal bypass.
            // If either fails, skip — don't fall back to raw uncanonicalized paths.
            let canonical = match gguf_path.canonicalize() {
                Ok(c) => c,
                Err(_) => {
                    tracing::warn!(path = %gguf_path.display(), "source_path canonicalize failed — skipping");
                    return Err(SwarmError::Internal("source_path not resolvable".into()));
                }
            };
            // Allow source_path to be anywhere (it's typically the original GGUF
            // outside the model dir). Just verify the path exists and is a file.
            if canonical.exists() && canonical.is_file() {
                tracing::info!(
                    gguf = %canonical.display(),
                    "Extracting GGUF header from source path"
                );
                return save_gguf_header(&canonical, &header_path);
            }
        }
    }

    Err(SwarmError::Internal(format!(
        "Cannot create gguf_header.bin: no shard_000.bin or source GGUF found in {}",
        model_dir.display()
    )))
}

#[cfg(test)]
mod gguf_parse_error_tests {
    use super::explain_gguf_parse_error;

    /// A `TQ*` file is named for what it is and what to pick instead; the
    /// number alone told a reader nothing.
    #[test]
    fn an_unreadable_quantization_is_named_with_the_way_out() {
        let e = candle_core::Error::Msg("unknown dtype for tensor 34".into());
        let msg = explain_gguf_parse_error(&e);
        assert!(msg.contains("TQ1_0") && msg.contains("Q4_K_M"), "{msg}");
    }

    /// Any other failure is left exactly as candle said it.
    #[test]
    fn other_parse_failures_pass_through() {
        let e = candle_core::Error::Msg("invalid magic 0x0".into());
        assert_eq!(explain_gguf_parse_error(&e), "invalid magic 0x0");
    }
}

#[cfg(test)]
mod segment_tensor_tests {
    use super::{segment_tensor, SegmentTensor, PER_LAYER_TOKEN_TABLE};

    /// Each tensor goes to the segment that loads it — and the per-layer
    /// TABLE, which shares its `per_layer_` prefix with the projection beside
    /// the embedding, stays in the machine's memory (#296, #342).
    #[test]
    fn each_tensor_is_placed_with_the_segment_that_loads_it() {
        assert_eq!(
            segment_tensor("blk.17.ffn_down.weight"),
            SegmentTensor::Layer(17)
        );
        assert_eq!(
            segment_tensor("blk.x.ffn_down.weight"),
            SegmentTensor::Unplaced
        );
        assert_eq!(
            segment_tensor("token_embd.weight"),
            SegmentTensor::TokenTable
        );
        assert_eq!(segment_tensor("output.weight"), SegmentTensor::OutputHead);
        assert_eq!(
            segment_tensor("output_norm.weight"),
            SegmentTensor::OutputHead
        );
        assert_eq!(
            segment_tensor("output_hc_up.weight"),
            SegmentTensor::OutputHead
        );
        assert_eq!(
            segment_tensor(PER_LAYER_TOKEN_TABLE),
            SegmentTensor::HostResident
        );
        assert_eq!(
            segment_tensor("per_layer_model_proj.weight"),
            SegmentTensor::BesideEmbedding
        );
        assert_eq!(segment_tensor("rope_freqs.weight"), SegmentTensor::Shared);
    }
}

#[cfg(test)]
mod add_bos_rule_tests {
    use super::add_bos_by_llama_cpp_rules as rule;

    /// Phi-3 is the one SentencePiece family whose turn markers strip the
    /// whitespace after them, and it is recognised by ARCHITECTURE — the file on
    /// this fleet is named "Phi 3.5 Mini Instruct", which llama.cpp's name match
    /// misses. Every other architecture keeps what the encoder always did.
    #[test]
    fn phi3_spacing_is_chosen_by_architecture() {
        use super::special_token_spacing_for as spacing;
        use crate::inference::tokenizer::SpecialTokenSpacing::*;
        assert_eq!(spacing("phi3"), StripAfterSpecialAndPrefixEach);
        for arch in ["llama", "gemma2", "qwen2", "glm4", "mistral", ""] {
            assert_eq!(spacing(arch), FirstSegmentOnly, "{arch}");
        }
    }

    /// llama.cpp's rules (`llama_vocab::impl::load`), one arm each — the
    /// reference the old blanket `unwrap_or(true)` disagreed with (#97).
    #[test]
    fn bos_follows_llama_cpp_when_the_file_does_not_say() {
        // GLM-4 declares <|endoftext|> as BOS and omits the key: no BOS.
        assert!(!rule(None, "gpt2", "glm4"), "glm4 takes no BOS");
        // ...and none even if a converter wrote the key, as llama.cpp nulls it.
        assert!(!rule(Some(true), "gpt2", "chatglm-bpe"));
        // Llama-3 omits the key too, and DOES take one: the pre-tokenizer says so.
        assert!(rule(None, "gpt2", "llama-bpe"));
        // Any other BPE vocabulary defaults to none.
        assert!(!rule(None, "gpt2", "qwen2"));
        assert!(!rule(None, "gpt2", "deepseek-llm"));
        // SentencePiece defaults to one — TinyLlama and Phi-3.5 depend on it.
        assert!(rule(None, "llama", "default"));
        // A key that is present is the answer.
        assert!(!rule(Some(false), "llama", "default"));
        assert!(rule(Some(true), "gpt2", "qwen2"));
        // ...except Gemma 4's, which llama.cpp gives a BOS whatever it says.
        assert!(rule(Some(false), "gemma4", ""));
        assert!(rule(None, "gemma4", ""));
    }
}

#[cfg(test)]
mod eos_fallback_tests {
    use super::*;

    fn meta(vocab: Vec<&str>, declared: Vec<u32>) -> GgufTokenizerMeta {
        GgufTokenizerMeta {
            vocab: vocab.into_iter().map(String::from).collect(),
            eos_token_ids: declared,
            ..Default::default()
        }
    }

    /// A vocabulary where id 2 is an ordinary character — the shape of every
    /// modern family. Qwen2.5-Coder's real vocabulary starts `!`, `"`, `#`.
    fn qwen_like() -> Vec<&'static str> {
        let mut v = vec!["!", "\"", "#", "$", "%"];
        v.resize(151_646, "tok");
        v[151_643] = "<|endoftext|>";
        v[151_645] = "<|im_end|>";
        v
    }

    /// The reported failure, in miniature. A model whose GGUF declares no EOS
    /// must NOT be given Llama-2's id 2 when its own vocabulary says that id is
    /// `#` — a coding reply opening with `#[derive(...)]` or a markdown heading
    /// was cut to one token and reported as `finish_reason: "stop"`.
    #[test]
    fn an_ordinary_token_is_never_adopted_as_end_of_turn() {
        let ids = meta(qwen_like(), vec![]).eos_tokens_with_arch_fallback("qwen2");
        assert!(
            !ids.contains(&2),
            "id 2 is '#' in this vocabulary and must not end a turn: {ids:?}"
        );
        assert!(ids.contains(&151_645), "the real <|im_end|> must be there");
    }

    /// The case the old default was actually written for still works: a
    /// Llama-2-era vocabulary really does end its turn on id 2, and its own
    /// vocabulary says so.
    #[test]
    fn a_genuine_llama2_end_of_turn_is_still_adopted() {
        let mut v = vec!["<unk>", "<s>", "</s>", "a", "b"];
        v.resize(32_000, "tok");
        let ids = meta(v, vec![]).eos_tokens_with_arch_fallback("llama");
        assert_eq!(ids, vec![2], "'</s>' is a real turn marker: {ids:?}");
    }

    /// What the model declares always wins — this must not start second-guessing
    /// a GGUF that states its own EOS.
    #[test]
    fn a_declared_end_of_turn_is_left_alone() {
        let ids = meta(qwen_like(), vec![151_645]).eos_tokens_with_arch_fallback("qwen2");
        assert!(ids.contains(&151_645));
        assert!(!ids.contains(&2));
    }

    /// Hy-MT2 7B's file calls `$` its EOS and names the real one beside it: a reply ends at the
    /// second and writes the first. An EOS that is a marker stays beside the named one, and a
    /// named one that is no marker, or parts a reply's messages, is not taken.
    #[test]
    fn an_end_of_turn_the_file_names_takes_the_place_of_an_ordinary_eos() {
        use gguf_file::Value::{Array, String as Text, I32, U32};
        let empty_header = || gguf_file::Content {
            magic: gguf_file::VersionedMagic::GgufV3,
            metadata: HashMap::new(),
            tensor_infos: HashMap::new(),
            tensor_data_offset: 0,
        };
        let ends = |eos: u32, eot: Option<u32>, fourth: &str| {
            let words = ["a", "$", "<|eos|>", "<|im_x|>", fourth];
            let mut ct = empty_header();
            let mut say = |k: &str, v| ct.metadata.insert(format!("tokenizer.ggml.{k}"), v);
            say("tokens", Array(words.map(|w| Text(w.into())).to_vec()));
            say("token_type", Array([1, 1, 3, 3, 3].map(I32).to_vec()));
            say("eos_token_id", U32(eos));
            if let Some(eot) = eot {
                say("eot_token_id", U32(eot));
            }
            let meta = GgufTokenizerMeta::from_content(&ct);
            (meta.eos_token_id, meta.eos_token_ids)
        };
        assert_eq!(ends(1, Some(2), ""), (Some(2), vec![2]), "`$` ends nothing");
        assert_eq!(
            ends(3, Some(2), ""),
            (Some(3), vec![3, 2]),
            "both are markers"
        );
        assert_eq!(ends(2, Some(2), ""), (Some(2), vec![2]));
        assert_eq!(
            ends(1, None, ""),
            (Some(1), vec![1]),
            "nothing better is named"
        );
        assert_eq!(
            ends(2, Some(0), ""),
            (Some(2), vec![2]),
            "a word ends no turn"
        );
        assert_eq!(ends(2, Some(4), "<|end|>"), (Some(2), vec![2, 4]));
        let parted = named_end_of_turn(
            Some(0),
            Some(1),
            &["<|end|>".to_string(), "<|return|>".to_string()],
            &[3, 3],
        );
        assert_eq!(parted, None, "harmony parts a reply's messages with it");
    }

    /// An unreadable vocabulary is not evidence against an id the architecture
    /// is sure of — otherwise a model with no vocab loses its EOS entirely.
    #[test]
    fn an_empty_vocabulary_still_trusts_the_architecture() {
        let ids = meta(vec![], vec![]).eos_tokens_with_arch_fallback("qwen2");
        assert!(ids.contains(&151_643) && ids.contains(&151_645));
    }

    /// A vocabulary shaped like Phi-3/3.5: it DECLARES `<|endoftext|>` as EOS
    /// and ends every turn with `<|end|>`, a different token.
    fn phi_like() -> Vec<&'static str> {
        let mut v = vec!["<unk>", "<s>", "</s>", "a", "b"];
        v.resize(32_011, "tok");
        v[32_000] = "<|endoftext|>";
        v[32_001] = "<|assistant|>";
        v[32_006] = "<|system|>";
        v[32_007] = "<|end|>";
        v[32_010] = "<|user|>";
        v
    }

    /// The field failure, in miniature. Phi declares one EOS and ends its turns
    /// with another, and the per-family lists only ever ran when a GGUF declared
    /// NOTHING — so the declared `<|endoftext|>` suppressed them and `<|end|>`
    /// stopped nothing. The model ended its turn and carried on inventing
    /// further turns to `max_tokens`.
    #[test]
    fn a_turn_ender_the_model_did_not_declare_is_still_found() {
        let ids = meta(phi_like(), vec![32_000]).eos_tokens_with_arch_fallback("phi3");
        assert!(
            ids.contains(&32_007),
            "<|end|> is how phi3 ends every turn and must stop generation: {ids:?}"
        );
        assert!(
            ids.contains(&32_000),
            "the declared EOS must survive: {ids:?}"
        );
    }

    /// The absence that keeps this fix from trading one silent failure for
    /// another. Phi-3.5's SPM vocabulary carries `</s>` at id 2 and never emits
    /// it — it ends turns with `<|end|>` — so adopting `</s>` would truncate
    /// silently, which this file documents as much worse than running on.
    #[test]
    fn a_marker_the_family_never_emits_is_not_adopted() {
        let ids = meta(phi_like(), vec![32_000]).eos_tokens_with_arch_fallback("phi3");
        assert!(
            !ids.contains(&2),
            "phi ends turns with <|end|>, not </s>: {ids:?}"
        );
    }

    /// Opening a turn is not ending one. `<|user|>` and `<|assistant|>` mean the
    /// model has gone wrong and belong in the stop STRINGS, but adopting them as
    /// end-of-generation tokens would end a reply on a token the model may
    /// legitimately be unable to avoid in some templates.
    #[test]
    fn a_turn_opener_is_not_adopted_as_end_of_generation() {
        let ids = meta(phi_like(), vec![32_000]).eos_tokens_with_arch_fallback("phi3");
        assert!(!ids.contains(&32_010), "<|user|> opens a turn: {ids:?}");
        assert!(
            !ids.contains(&32_001),
            "<|assistant|> opens a turn: {ids:?}"
        );
    }

    /// The trap that makes the one-line version of this fix wrong. In OpenAI's
    /// harmony format (gpt-oss) `<|end|>` separates messages INSIDE one reply,
    /// so stopping there truncates every such reply at its first message.
    /// llama.cpp carries the same exclusion, keyed on the same neighbours.
    #[test]
    fn end_does_not_stop_generation_where_it_separates_messages() {
        let mut v = vec!["!", "\"", "#"];
        v.resize(201_000, "tok");
        v[200_002] = "<|end|>";
        v[200_007] = "<|return|>";
        v[200_008] = "<|call|>";
        v[200_009] = "<|endoftext|>";
        let ids = meta(v, vec![200_009]).eos_tokens_with_arch_fallback("gpt-oss");
        assert!(
            !ids.contains(&200_002),
            "<|end|> only separates harmony messages and must not end the reply: {ids:?}"
        );
        assert!(
            ids.contains(&200_007) && ids.contains(&200_008),
            "harmony ends a reply on <|return|> / <|call|>: {ids:?}"
        );
    }

    /// Muse Glimmer closes each message of a reply with `<|eom|>` (its thinking,
    /// a remark before a call) and the reply itself with `<|eot|>`.
    #[test]
    fn a_message_that_ends_does_not_end_muse_glimmers_reply() {
        let mut v = vec!["!", "\"", "#"];
        v.resize(201_000, "tok");
        v[200_001] = "<|end_of_text|>";
        v[200_007] = "<|eom|>";
        v[200_008] = "<|eot|>";
        let ids = meta(v, vec![200_001]).eos_tokens_with_arch_fallback("muse-glimmer");
        assert!(!ids.contains(&200_007), "{ids:?}");
        assert!(ids.contains(&200_001) && ids.contains(&200_008), "{ids:?}");
    }

    /// An empty vocabulary yields no name matches, and must not change what the
    /// architecture fallbacks already did.
    #[test]
    fn the_vocabulary_search_is_silent_without_a_vocabulary() {
        assert!(meta(vec![], vec![])
            .end_of_generation_ids_from_vocab()
            .is_empty());
        let ids = meta(vec![], vec![]).eos_tokens_with_arch_fallback("qwen2");
        assert!(ids.contains(&151_643) && ids.contains(&151_645));
    }

    #[test]
    fn turn_markers_are_told_apart_from_ordinary_and_byte_tokens() {
        for marker in ["</s>", "<|eot_id|>", "<|im_end|>", "<end_of_turn>", "<eos>"] {
            assert!(looks_like_end_of_turn(marker), "{marker} is a turn marker");
        }
        // Byte tokens are bracketed but are NOT turn markers — the one case a
        // naive bracket check gets wrong.
        for ordinary in ["#", "$", "the", "<0x0A>", "<0xFF>", "<>", ""] {
            assert!(
                !looks_like_end_of_turn(ordinary),
                "{ordinary:?} must not be treated as a turn marker"
            );
        }
    }
}

#[cfg(test)]
mod kv_layer_tests {
    use super::*;

    /// A header whose tensor table names `names`.
    fn header(names: &[String]) -> gguf_file::Content {
        gguf_file::Content {
            magic: gguf_file::VersionedMagic::GgufV3,
            metadata: HashMap::new(),
            tensor_infos: names
                .iter()
                .map(|n| {
                    (
                        n.clone(),
                        gguf_file::TensorInfo {
                            ggml_dtype: candle_core::quantized::GgmlDType::F32,
                            shape: candle_core::Shape::from(1usize),
                            offset: 0,
                            stored: Default::default(),
                        },
                    )
                })
                .collect(),
            tensor_data_offset: 0,
        }
    }

    /// Qwen 3.5's shape: a full-attention layer every fourth (llama.cpp:
    /// recurrent where `(il + 1) % 4 != 0`), told apart as the loader tells
    /// them — by `ssm_conv1d`.
    #[test]
    fn only_a_models_attention_layers_keep_a_kv_cache() {
        let names: Vec<String> = (0..8)
            .map(|il| {
                if (il + 1) % 4 != 0 {
                    format!("blk.{il}.ssm_conv1d.weight")
                } else {
                    format!("blk.{il}.attn_k.weight")
                }
            })
            .collect();
        let ct = header(&names);
        assert!(layer_is_recurrent(&ct, 0));
        assert!(!layer_is_recurrent(&ct, 3));
        assert_eq!(kv_layers(&ct, 0, 8).collect::<Vec<_>>(), [3, 7]);
        assert_eq!(kv_layers(&ct, 0, 4).count(), 1);
        assert_eq!(kv_layers(&ct, 4, 7).count(), 0);
    }

    /// The 27B's own header figures (Qwen 3.5 family): 16 key groups and 48
    /// value heads of 128, a 4-wide convolution — the 3.27 MB state and 80 KB
    /// row a part reserves its flows' room by (#530). A family with no Gated
    /// DeltaNet layer reserves none, whatever its `ssm.*` keys say.
    #[test]
    fn a_recurrent_layers_state_and_row_are_read_off_the_header() {
        use gguf_file::Value;
        let with = |arch: &str| {
            let mut ct = header(&[]);
            ct.metadata.insert(
                "general.architecture".into(),
                Value::String(arch.to_string()),
            );
            for (key, value) in [
                ("conv_kernel", 4u32),
                ("state_size", 128),
                ("group_count", 16),
                ("time_step_rank", 48),
                ("inner_size", 6144),
            ] {
                ct.metadata
                    .insert(format!("{arch}.ssm.{key}"), Value::U32(value));
            }
            ct
        };
        let (state, row) = recurrent_state_and_row_bytes(&with("qwen35")).expect("a qwen35 file");
        // 10,240 channels × 3 of window + 6,144 × 128 of delta-rule state, f32.
        assert_eq!(state, (10_240 * 3 + 6_144 * 128) * 4);
        // Inputs and outputs of 10,240 channels and two gates a value head, f32.
        assert_eq!(row, (2 * 10_240 + 2 * 48) * 4);
        assert!(recurrent_state_and_row_bytes(&with("mamba2")).is_none());
        assert!(recurrent_state_and_row_bytes(&header(&[])).is_none());
    }

    /// A transformer: every layer keeps one.
    #[test]
    fn every_layer_of_a_transformer_keeps_a_kv_cache() {
        let names: Vec<String> = (0..6).map(|il| format!("blk.{il}.attn_k.weight")).collect();
        assert_eq!(kv_layers(&header(&names), 0, 6).count(), 6);
        assert_eq!(kv_layers(&header(&names), 2, 5).count(), 3);
    }
}

#[cfg(test)]
mod active_bytes_tests {
    use super::*;

    /// A header of `layers` layers whose tensors have the given sizes.
    fn meta(layers: usize, experts: (usize, usize), tensors: &[(&str, u64)]) -> GgufTensorMeta {
        GgufTensorMeta {
            tensors: tensors
                .iter()
                .map(|(n, size)| {
                    (
                        n.to_string(),
                        TensorLocation {
                            offset: 0,
                            size: *size,
                        },
                    )
                })
                .collect(),
            tensor_data_offset: 0,
            model_name: None,
            head_count: 1,
            head_count_kv: 1,
            block_count: layers,
            embedding_length: 1,
            head_dim: 1,
            rope_dim: 1,
            rope_freq_base: 1.0,
            rms_norm_eps: 1e-6,
            expert_count: experts.0,
            expert_used_count: experts.1,
            architecture: "qwen3moe".into(),
            context_length: 0,
            pooling_type: 0,
            kv_layout: None,
            unbuilt_part: None,
            turned: false,
            shared_kv_layers: 0,
        }
    }

    /// A row between two layers is the embedding's width, and Qwen4's is every
    /// residual stream side by side: priced at one, a split of it looked four
    /// times cheaper to cross than it is.
    #[test]
    fn a_row_is_as_wide_as_all_its_residual_streams() {
        assert_eq!(
            meta(2, (0, 0), &[("blk.1.attn_norm.weight", 4)]).row_width(),
            1
        );
        let streams = meta(2, (0, 0), &[("blk.1.hc_attn_norm.weight", 4 * 4)]);
        assert_eq!(streams.row_width(), 4);
    }

    /// FUTURE_WORK #250: a token reads 8 of a layer's 128 experts, so the
    /// expert stacks count for 1/16 of their bytes; attention counts whole; the
    /// output projection is read every token and the embedding is one row.
    #[test]
    fn a_token_reads_the_experts_it_is_routed_to_and_the_layers_whole() {
        let m = meta(
            2,
            (128, 8),
            &[
                ("token_embd.weight", 1_000),
                ("output.weight", 200),
                ("blk.0.attn_q.weight", 100),
                ("blk.0.ffn_up_exps.weight", 1_600),
                ("blk.1.attn_q.weight", 100),
                ("blk.1.ffn_up_exps.weight", 1_600),
            ],
        );
        // (100 + 1600/16) × 2 layers + 200 output = 600, over 2 layers.
        assert_eq!(m.active_bytes_per_layer(), Some(300.0));
        // Held, every expert counts: (100 + 1600) × 2 + 200 = 3600, over 2.
        assert_eq!(m.stored_bytes_per_layer(), Some(1_800.0));
        // The routed experts' share of what a token reads: 100 of the 300
        // a layer (FUTURE_WORK #481 (1)) — what a layer keeping its experts in
        // the machine's memory reads on the processor.
        assert_eq!(m.active_expert_share(), Some(100.0 / 300.0));
    }

    /// A dense model's layer reads no routed experts, so a layer of it beside
    /// a card is all processor work (#481 (1)).
    #[test]
    fn a_dense_layer_reads_no_routed_experts() {
        let m = meta(
            1,
            (0, 0),
            &[("output.weight", 50), ("blk.0.attn_q.weight", 100)],
        );
        assert_eq!(m.active_expert_share(), Some(0.0));
    }

    /// A dense model holds exactly what a token reads.
    #[test]
    fn a_dense_model_holds_what_a_token_reads() {
        let m = meta(
            1,
            (0, 0),
            &[("output.weight", 50), ("blk.0.attn_q.weight", 100)],
        );
        assert_eq!(m.stored_bytes_per_layer(), m.active_bytes_per_layer());
        assert_eq!(m.stored_bytes_per_layer(), Some(150.0));
    }

    /// A tied model reads its embedding as the output projection every token.
    #[test]
    fn a_tied_embedding_is_read_whole_as_the_output() {
        let m = meta(
            1,
            (0, 0),
            &[("token_embd.weight", 500), ("blk.0.attn_q.weight", 100)],
        );
        assert_eq!(m.active_bytes_per_layer(), Some(600.0));
    }

    /// Gemma 4 E2B/E4B's per-layer table is gathered a row per token, like an
    /// untied embedding, and lives in the machine's memory (#296): counted in
    /// neither figure, though it is over half the file, and named apart.
    #[test]
    fn the_per_layer_token_table_is_a_row_per_token_held_off_the_card() {
        let m = meta(
            1,
            (0, 0),
            &[
                ("token_embd.weight", 500),
                ("per_layer_token_embd.weight", 4_000),
                ("blk.0.attn_q.weight", 100),
            ],
        );
        assert_eq!(m.active_bytes_per_layer(), Some(600.0));
        assert_eq!(m.stored_bytes_per_layer(), Some(600.0));
        let kept = |in_memory, on_disk| super::KeptOffTheCard { in_memory, on_disk };
        assert_eq!(m.kept_off_the_card(), kept(4_000, 0));
        assert!(m.runs_only_whole());
        assert_eq!(m.first_cut(), 1);
        let without = meta(1, (0, 0), &[("blk.0.attn_q.weight", 100)]);
        assert_eq!(without.kept_off_the_card(), kept(0, 0));

        // Qwen4's table of the same name: one layer's, read from the disk. The
        // model splits, but not in front of that layer.
        let words = meta(
            3,
            (0, 0),
            &[
                ("token_embd.weight", 500),
                ("per_layer_token_embd.weight", 4_000),
                ("blk.0.attn_qkv.weight", 100),
                ("blk.1.ple_key.weight", 100),
                ("blk.2.attn_qkv.weight", 100),
            ],
        );
        assert_eq!(words.kept_off_the_card(), kept(0, 4_000));
        assert!(!words.runs_only_whole());
        assert_eq!((words.word_groups_layer(), words.first_cut()), (Some(1), 2));
    }

    /// Experts listed with no count of how many a token uses: unknown, never a
    /// guess that could be off by the whole expert count.
    #[test]
    fn experts_without_a_used_count_are_unknown() {
        let m = meta(
            1,
            (128, 0),
            &[("output.weight", 1), ("blk.0.ffn_up_exps.weight", 1_600)],
        );
        assert_eq!(m.active_bytes_per_layer(), None);
        assert_eq!(m.stored_bytes_per_layer(), None, "read as a pair");
    }
}

#[cfg(test)]
mod refusal_tests {
    use super::*;
    use candle_core::quantized::gguf_file::Value;

    /// A header with the keys `from_content` requires, for `arch`, plus
    /// `<arch>.pooling_type` when given — written and parsed in memory.
    fn header(arch: &str, pooling_type: Option<u32>) -> GgufTensorMeta {
        let key = |k: &str| format!("{arch}.{k}");
        let mut md: Vec<(String, Value)> = vec![
            ("general.architecture".into(), Value::String(arch.into())),
            (key("attention.head_count"), Value::U32(16)),
            (key("attention.head_count_kv"), Value::U32(8)),
            (key("block_count"), Value::U32(28)),
            (key("embedding_length"), Value::U32(1024)),
            (key("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        ];
        if let Some(p) = pooling_type {
            md.push((key("pooling_type"), Value::U32(p)));
        }
        let refs: Vec<(&str, &Value)> = md.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let mut buf = std::io::Cursor::new(Vec::new());
        gguf_file::write(&mut buf, &refs, &[]).unwrap();
        buf.set_position(0);
        GgufTensorMeta::from_content(&gguf_file::Content::read(&mut buf).unwrap()).unwrap()
    }

    /// A file that names no K/V head count has as many as it has heads, as
    /// llama.cpp reads it (`load_hparams`: "n_head_kv is optional, default to
    /// n_head"): refused until 2026-12-27, llama.cpp's own test model with it.
    #[test]
    fn a_file_naming_no_kv_heads_has_one_for_each_head() {
        use gguf_file::Value;
        let md = [
            ("general.architecture", Value::String("llama".into())),
            ("llama.attention.head_count", Value::U32(6)),
            ("llama.block_count", Value::U32(2)),
            ("llama.embedding_length", Value::U32(288)),
            ("llama.attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ];
        let refs: Vec<(&str, &Value)> = md.iter().map(|(k, v)| (*k, v)).collect();
        let mut buf = std::io::Cursor::new(Vec::new());
        gguf_file::write(&mut buf, &refs, &[]).unwrap();
        buf.set_position(0);
        let ct = gguf_file::Content::read(&mut buf).unwrap();
        let shapes = attention_shapes(&ct).unwrap();
        assert!(shapes.iter().all(|s| (s.n_kv_head, s.head_dim) == (6, 48)));
        assert_eq!(GgufTensorMeta::from_content(&ct).unwrap().head_count_kv, 6);
    }

    /// A file whose converter wrote four dimensions of every tensor is read
    /// like one that wrote only those it has (`Content::read`, patched): its
    /// token table is a matrix whose rows are read on demand. Muse Glimmer's
    /// uploads are written so (2026-12-27), and so is a drafter of Llama 3.1's;
    /// the table went onto the card whole, at f16. Three dimensions a tensor
    /// has stay three, and a shape of two is kept as written.
    #[test]
    fn dimensions_of_one_a_converter_added_are_not_read() {
        use candle_core::quantized::{GgmlDType, QTensor};
        use candle_core::{DType, Device, Tensor};
        let read = |written: &[(&str, Vec<usize>, GgmlDType)]| {
            let tensors: Vec<(&str, QTensor)> = written
                .iter()
                .map(|(name, dims, dtype)| {
                    let zeros = Tensor::zeros(dims.clone(), DType::F32, &Device::Cpu).unwrap();
                    (*name, QTensor::quantize(&zeros, *dtype).unwrap())
                })
                .collect();
            let refs: Vec<(&str, &QTensor)> = tensors.iter().map(|(n, t)| (*n, t)).collect();
            let mut buf = std::io::Cursor::new(Vec::new());
            gguf_file::write(&mut buf, &[], &refs).unwrap();
            buf.set_position(0);
            gguf_file::Content::read(&mut buf)
        };
        let f32s = GgmlDType::F32;
        let ct = read(&[
            ("token_embd.weight", vec![1, 1, 3, 512], GgmlDType::Q4K),
            ("output_norm.weight", vec![1, 1, 1, 8], f32s),
            ("blk.0.attn_conv_base", vec![2, 2, 8], f32s),
            ("blk.0.ffn_gate_exps.weight", vec![1, 4, 2, 8], f32s),
            ("blk.0.attn_k.weight", vec![4, 8], f32s),
            ("blk.0.ffn_down.weight", vec![1, 8], f32s),
        ])
        .unwrap();
        let dims = |name: &str| ct.tensor_infos[name].shape.dims().to_vec();
        assert_eq!(dims("token_embd.weight"), [3, 512]);
        assert!(crate::inference::split::table_supports_row_gather(
            GgmlDType::Q4K,
            &dims("token_embd.weight")
        ));
        assert_eq!(dims("output_norm.weight"), [8]);
        assert_eq!(dims("blk.0.attn_conv_base"), [2, 2, 8]);
        assert_eq!(dims("blk.0.ffn_gate_exps.weight"), [4, 2, 8]);
        assert_eq!(dims("blk.0.attn_k.weight"), [4, 8]);
        assert_eq!(dims("blk.0.ffn_down.weight"), [1, 8]);
        // More than the format holds is refused before it sizes a read.
        assert!(read(&[("x", vec![1, 1, 1, 1, 8], f32s)]).is_err());
    }

    /// A header whose numbers say more than its bytes hold is an error, not the
    /// end of the process: it may have come from another computer. Each of
    /// these aborted or panicked before 2026-12-27 (a buffer or a list made at
    /// the stated size, a call a level, a division by zero).
    #[test]
    fn a_header_whose_numbers_lie_is_refused_and_ends_nothing() {
        let header = |tensors: u64, keys: u64, body: &[u8]| {
            let mut b = b"GGUF".to_vec();
            b.extend(3u32.to_le_bytes());
            b.extend(tensors.to_le_bytes());
            b.extend(keys.to_le_bytes());
            b.extend(body);
            gguf_file::Content::read(&mut std::io::Cursor::new(b)).map(|_| ())
        };
        let string = |s: &str| [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat();
        let value =
            |kind: u32, bytes: &[u8]| [&string("k")[..], &kind.to_le_bytes()[..], bytes].concat();
        const STRING: u32 = 8;
        const ARRAY: u32 = 9;
        const U32: u32 = 4;
        // The key's own length, a string's, an array's.
        for len in [u64::MAX, 1 << 62, 1 << 45] {
            let len = len.to_le_bytes();
            assert!(header(0, 1, &len).is_err());
            assert!(header(0, 1, &value(STRING, &len)).is_err());
            let array = [&U32.to_le_bytes()[..], &len[..]].concat();
            assert!(header(0, 1, &value(ARRAY, &array)).is_err());
        }
        // Arrays of one array each, a hundred thousand deep.
        let level = [&ARRAY.to_le_bytes()[..], &1u64.to_le_bytes()[..]].concat();
        assert!(header(0, 1, &value(ARRAY, &level.repeat(100_000))).is_err());
        // An alignment of zero, and a shape whose size does not fit a number.
        let zero = [
            &string("general.alignment")[..],
            &U32.to_le_bytes()[..],
            &0u32.to_le_bytes()[..],
        ]
        .concat();
        assert!(header(0, 1, &zero).is_err());
        let huge = [
            &string("t")[..],
            &2u32.to_le_bytes()[..],
            &(1u64 << 40).to_le_bytes()[..],
            &(1u64 << 40).to_le_bytes()[..],
            &0u32.to_le_bytes()[..],
            &0u64.to_le_bytes()[..],
        ]
        .concat();
        assert!(header(1, 0, &huge).is_err());
        // A size that does fit a number and no computer: read, then refused
        // where the tensor is.
        let mut file = std::io::Cursor::new(
            [
                &b"GGUF"[..],
                &3u32.to_le_bytes()[..],
                &1u64.to_le_bytes()[..],
                &0u64.to_le_bytes()[..],
                &string("t")[..],
                &2u32.to_le_bytes()[..],
                &4096u64.to_le_bytes()[..],
                &(1u64 << 40).to_le_bytes()[..],
                &0u32.to_le_bytes()[..],
                &0u64.to_le_bytes()[..],
            ]
            .concat(),
        );
        let ct = gguf_file::Content::read(&mut file).expect("the header alone says nothing wrong");
        assert!(ct
            .tensor(&mut file, "t", &candle_core::Device::Cpu)
            .is_err());
        assert!(header(0, 0, &[]).is_ok());
    }

    /// Field report 2026-10-15: Qwen3-Embedding-0.6B's header is a `qwen3`
    /// with `qwen3.pooling_type = 3` (LAST) — read off the real file. Ollama
    /// classes any GGUF naming a pooling type as an embedding model; NONE (0)
    /// or no key is a model that writes replies.
    #[test]
    fn a_header_that_names_a_pooling_type_is_an_embedding_model() {
        let embedding = header("qwen3", Some(3));
        assert_eq!(embedding.pooling_type, 3);
        assert_eq!(embedding.refusal(), Some(ModelRefusal::EmbeddingModel));
        assert!(matches!(
            ModelRefusal::EmbeddingModel.into_error(),
            SwarmError::Validation(m) if m.contains("embedding model")
        ));

        assert_eq!(header("qwen3", None).refusal(), None, "a chat model");
        assert_eq!(header("qwen3", Some(0)).refusal(), None, "NONE is not said");
        assert_eq!(
            header("starcoder2", None).refusal(),
            Some(ModelRefusal::Architecture("starcoder2".into())),
            "a family this build has no loader for is still refused for that"
        );
    }

    /// A Gemma 4 size whose layers this build does not run yet is refused by
    /// name, read off its tensor table — loaded as the dense layout it would
    /// run with its experts or per-layer embeddings missing.
    #[test]
    fn gemma4_sizes_this_build_cannot_run_are_refused() {
        let with = |tensor: &str| {
            let mut meta = header("gemma4", None);
            meta.tensors
                .insert(tensor.into(), TensorLocation { offset: 0, size: 1 });
            meta.refusal()
        };
        assert_eq!(header("gemma4", None).refusal(), None, "12B / 31B");
        assert_eq!(with("blk.0.attn_q.weight"), None);
        let refused = |r: Option<ModelRefusal>, part: &str| matches!(r, Some(ModelRefusal::Architecture(a)) if a.starts_with("gemma4 with") && a.contains(part));
        // The 26B-A4B's experts run (#115 (3b)); a scale on their gate or up
        // projection is not read, so a file carrying one is refused.
        assert_eq!(with("blk.3.ffn_gate_inp.weight"), None, "26B-A4B");
        assert_eq!(with("blk.3.ffn_down_exps.scale"), None);
        for scale in [
            "blk.3.ffn_gate_exps.scale",
            "blk.3.ffn_up_exps.scale",
            "blk.3.ffn_gate_up_exps.scale",
        ] {
            assert!(refused(with(scale), "gate or up projection"), "{scale}");
        }
        // The E2B/E4B run (#115 (3c)) — only whole on one computer.
        assert_eq!(with("per_layer_token_embd.weight"), None, "E2B/E4B");
        let mut e2b = header("gemma4", None);
        e2b.tensors.insert(
            PER_LAYER_TOKEN_TABLE.into(),
            TensorLocation { offset: 0, size: 1 },
        );
        assert!(e2b.runs_only_whole());
        let mut shared = header("gemma4", None);
        shared.shared_kv_layers = 20;
        assert!(shared.runs_only_whole());
        assert!(!header("gemma4", None).runs_only_whole(), "12B / 31B split");
    }
}

#[cfg(test)]
pub(super) mod sliding_window_tests {
    use super::*;

    /// A header naming `arch` and the keys given — shared with `split::rope`'s,
    /// `split::hybrid`'s and `split::kv_budget`'s tests, which read the same keys.
    pub(crate) fn header(arch: &str, extra: Vec<(&str, gguf_file::Value)>) -> gguf_file::Content {
        let mut metadata = HashMap::new();
        metadata.insert(
            "general.architecture".to_string(),
            gguf_file::Value::String(arch.to_string()),
        );
        for (k, v) in extra {
            metadata.insert(k.to_string(), v);
        }
        gguf_file::Content {
            magic: gguf_file::VersionedMagic::GgufV3,
            metadata,
            tensor_infos: HashMap::new(),
            tensor_data_offset: 0,
        }
    }

    fn windowed_layers(w: &SlidingWindow, layers: usize) -> Vec<usize> {
        (0..layers)
            .filter(|&il| w.for_layer(il).is_some())
            .collect()
    }

    /// Gemma 2 as llama.cpp reads it: the file's window on every EVEN layer
    /// (`set_swa_pattern(2)`), 4,096 when the file names none.
    #[test]
    fn gemma2_windows_every_other_layer_from_the_first() {
        let w = SlidingWindow::read(&header(
            "gemma2",
            vec![(
                "gemma2.attention.sliding_window",
                gguf_file::Value::U32(4096),
            )],
        ))
        .expect("gemma2 has a window");
        assert_eq!(w.size, 4096);
        assert_eq!(windowed_layers(&w, 6), vec![0, 2, 4]);
        assert_eq!(w.for_layer(1), None);

        let unnamed = SlidingWindow::read(&header("gemma2", vec![])).unwrap();
        assert_eq!(unnamed.size, 4096, "the family default");
    }

    /// gpt-oss as llama.cpp reads it (`openai-moe.cpp`: `load_swa_pattern(ml,
    /// 2)`): the file's window, 128 on the real 20B, on every EVEN layer.
    #[test]
    fn gpt_oss_windows_its_even_layers() {
        let w = SlidingWindow::read(&header(
            "gpt-oss",
            vec![(
                "gpt-oss.attention.sliding_window",
                gguf_file::Value::U32(128),
            )],
        ))
        .expect("gpt-oss has a window");
        // Muse Glimmer names its window: three layers in four attend it.
        assert_eq!(SlidingWindow::read(&header("muse-glimmer", vec![])), None);
        let muse = SlidingWindow::read(&header(
            "muse-glimmer",
            vec![(
                "muse-glimmer.attention.sliding_window",
                gguf_file::Value::U32(2048),
            )],
        ))
        .expect("Muse Glimmer has a window");
        let windows: Vec<_> = (0..5).map(|il| muse.for_layer(il)).collect();
        assert_eq!(
            windows,
            [Some(2048), Some(2048), Some(2048), None, Some(2048)]
        );
        assert_eq!(w.size, 128);
        assert_eq!(windowed_layers(&w, 24).len(), 12);
        assert_eq!(windowed_layers(&w, 5), vec![0, 2, 4]);
    }

    /// The pattern key wins over the family's period: an integer is a period
    /// (`il % n < n - 1`, 0 = every layer), an array one flag per layer.
    #[test]
    fn a_declared_pattern_overrides_the_family_period() {
        let period6 = SlidingWindow::read(&header(
            "gemma2",
            vec![(
                "gemma2.attention.sliding_window_pattern",
                gguf_file::Value::U32(6),
            )],
        ))
        .unwrap();
        assert_eq!(
            windowed_layers(&period6, 12),
            vec![0, 1, 2, 3, 4, 6, 7, 8, 9, 10]
        );

        let every = SlidingWindow::read(&header(
            "gemma2",
            vec![(
                "gemma2.attention.sliding_window_pattern",
                gguf_file::Value::U32(0),
            )],
        ))
        .unwrap();
        assert_eq!(windowed_layers(&every, 3), vec![0, 1, 2]);

        let flags = SlidingWindow::read(&header(
            "gemma2",
            vec![(
                "gemma2.attention.sliding_window_pattern",
                gguf_file::Value::Array(vec![
                    gguf_file::Value::Bool(false),
                    gguf_file::Value::Bool(true),
                    gguf_file::Value::Bool(true),
                ]),
            )],
        ))
        .unwrap();
        assert_eq!(
            windowed_layers(&flags, 5),
            vec![1, 2],
            "past the list: none"
        );
    }

    /// Gemma 3 as llama.cpp reads it (`llama_model_gemma3`): five layers in
    /// six — all but every sixth — and only when the file names a window, since
    /// the family has no default.
    #[test]
    fn gemma3_windows_five_layers_in_six_only_when_the_file_names_a_window() {
        let w = SlidingWindow::read(&header(
            "gemma3",
            vec![(
                "gemma3.attention.sliding_window",
                gguf_file::Value::U32(512),
            )],
        ))
        .expect("the 1B names 512");
        assert_eq!(w.size, 512);
        assert_eq!(windowed_layers(&w, 12), vec![0, 1, 2, 3, 4, 6, 7, 8, 9, 10]);
        assert_eq!(SlidingWindow::read(&header("gemma3", vec![])), None);
    }

    fn gemma_shape(
        arch: &str,
        layers: u32,
        n_embd: u32,
        n_head: u32,
        key_length: u32,
    ) -> gguf_file::Content {
        let key = |k: &str| format!("{arch}.{k}");
        let (a, b, c, d) = (
            key("block_count"),
            key("embedding_length"),
            key("attention.head_count"),
            key("attention.key_length"),
        );
        header(
            arch,
            vec![
                (a.as_str(), gguf_file::Value::U32(layers)),
                (b.as_str(), gguf_file::Value::U32(n_embd)),
                (c.as_str(), gguf_file::Value::U32(n_head)),
                (d.as_str(), gguf_file::Value::U32(key_length)),
            ],
        )
    }

    fn gemma2_shape(layers: u32, n_embd: u32, n_head: u32, key_length: u32) -> gguf_file::Content {
        gemma_shape("gemma2", layers, n_embd, n_head, key_length)
    }

    /// Gemma 3's 27B (62 layers, 5376 / 32 = 168 against a head of 128) is
    /// scaled by the model width; the 1B and 4B, whose width ratios also
    /// differ from their heads (288 and 320 against 256), by the head.
    #[test]
    fn only_gemma3_27b_scales_its_queries_by_the_model_width() {
        let scale =
            query_scale(&gemma_shape("gemma3", 62, 5376, 32, 128), 128).expect("the 27B is scaled");
        assert!((scale - (128f64 / 168f64).sqrt()).abs() < 1e-12, "{scale}");
        assert_eq!(
            query_scale(&gemma_shape("gemma3", 34, 2560, 8, 256), 256),
            None,
            "4B"
        );
        assert_eq!(
            query_scale(&gemma_shape("gemma3", 26, 1152, 4, 256), 256),
            None,
            "1B"
        );
    }

    /// The real 12B's attention keys (read off unsloth's Q4_K_M, 2026-10-16):
    /// 48 layers, five in six windowed over 1,024 positions, 256-wide heads and
    /// 8 K/V heads on those against 512-wide and 1 on every sixth. The counts
    /// are a per-layer list, written as INT32 by gguf-py.
    pub(crate) fn gemma4_12b() -> gguf_file::Content {
        use gguf_file::Value::{Array, Bool, F32, I32, U32};
        let windowed = |il: u32| il % 6 != 5;
        header(
            "gemma4",
            vec![
                ("gemma4.block_count", U32(48)),
                ("gemma4.embedding_length", U32(3840)),
                ("gemma4.attention.head_count", U32(16)),
                (
                    "gemma4.attention.head_count_kv",
                    Array(
                        (0..48)
                            .map(|il| I32(if windowed(il) { 8 } else { 1 }))
                            .collect(),
                    ),
                ),
                ("gemma4.attention.key_length", U32(512)),
                ("gemma4.attention.key_length_swa", U32(256)),
                ("gemma4.rope.dimension_count", U32(512)),
                ("gemma4.rope.dimension_count_swa", U32(256)),
                ("gemma4.rope.freq_base", F32(1_000_000.0)),
                ("gemma4.rope.freq_base_swa", F32(10_000.0)),
                ("gemma4.attention.sliding_window", U32(1024)),
                (
                    "gemma4.attention.sliding_window_pattern",
                    Array((0..48).map(|il| Bool(windowed(il))).collect()),
                ),
            ],
        )
    }

    /// Each layer's shape is read from its own keys, as llama.cpp reads
    /// `n_head_kv(il)`, `n_embd_head_k(il)` and `n_rot(il)`; a file with one
    /// count and no `_swa` keys gets one shape everywhere.
    #[test]
    fn gemma4_reads_each_layers_attention_shape() {
        let shapes = attention_shapes(&gemma4_12b()).unwrap();
        assert_eq!(shapes.len(), 48);
        let windowed = AttentionShape {
            n_kv_head: 8,
            head_dim: 256,
            rope_dim: 256,
        };
        let global = AttentionShape {
            n_kv_head: 1,
            head_dim: 512,
            rope_dim: 512,
        };
        for (il, shape) in shapes.iter().enumerate() {
            let want = if il % 6 == 5 { global } else { windowed };
            assert_eq!(*shape, want, "layer {il}");
        }

        let one = attention_shapes(&header(
            "llama",
            vec![
                ("llama.block_count", gguf_file::Value::U32(4)),
                ("llama.embedding_length", gguf_file::Value::U32(4096)),
                ("llama.attention.head_count", gguf_file::Value::U32(32)),
                ("llama.attention.head_count_kv", gguf_file::Value::U32(8)),
            ],
        ))
        .unwrap();
        let shape = AttentionShape {
            n_kv_head: 8,
            head_dim: 128,
            rope_dim: 128,
        };
        assert_eq!(one, vec![shape; 4]);
    }

    /// Gemma 4 normalises Q and K per head and scales by nothing
    /// (`f_attention_scale = 1.0`): each layer's queries are multiplied by its
    /// own `sqrt(head_dim)`, which the attention's `1/sqrt(head_dim)` cancels.
    #[test]
    fn gemma4_attention_is_not_scaled_on_any_layer() {
        let ct = gemma4_12b();
        assert_eq!(query_scale(&ct, 256), Some(16.0));
        assert_eq!(query_scale(&ct, 512), Some(512f64.sqrt()));
    }

    /// llama.cpp's sizes: only the 27B (46 layers) scales by `n_embd / n_head`
    /// — 144 against a head of 128. The 9B's `n_embd / n_head` is 224 against
    /// a head of 256, and llama.cpp scales it by the HEAD, so it reads none.
    #[test]
    fn only_gemma2_27b_scales_its_queries_by_the_model_width() {
        let scale = query_scale(&gemma2_shape(46, 4608, 32, 128), 128).expect("the 27B is scaled");
        assert!((scale - (128f64 / 144f64).sqrt()).abs() < 1e-12, "{scale}");
        assert_eq!(
            query_scale(&gemma2_shape(42, 3584, 16, 256), 256),
            None,
            "9B"
        );
        assert_eq!(
            query_scale(&gemma2_shape(26, 2304, 8, 256), 256),
            None,
            "2B"
        );
        assert_eq!(
            query_scale(
                &header(
                    "llama",
                    vec![("llama.block_count", gguf_file::Value::U32(46))]
                ),
                128
            ),
            None
        );
    }

    /// Granite 4.2's header as IBM ships it: the attention scale is 1/64 on
    /// 64-wide heads and every other multiplier is 1.
    fn granite42(extra: Vec<(&str, gguf_file::Value)>) -> gguf_file::Content {
        let mut keys = vec![
            ("granite.attention.scale", gguf_file::Value::F32(0.015625)),
            ("granite.embedding_scale", gguf_file::Value::F32(1.0)),
            ("granite.residual_scale", gguf_file::Value::F32(1.0)),
            ("granite.logit_scale", gguf_file::Value::F32(1.0)),
        ];
        keys.extend(extra);
        header("granite", keys)
    }

    /// Granite's queries are scaled by its own `attention.scale` (llama.cpp
    /// `granite.cpp`'s `kq_scale`), not 1/sqrt(head_dim): 1/64 on 64-wide
    /// heads is 1/8 of the usual scale, so the queries carry 1/64 × 8. A scale
    /// of 0, or none, is the usual one.
    #[test]
    fn granite_queries_are_scaled_by_the_files_own_attention_scale() {
        let scale = query_scale(&granite42(vec![]), 64).expect("Granite is scaled");
        assert!((scale - 0.125).abs() < 1e-12, "{scale}");
        let unscaled = header(
            "granite",
            vec![("granite.attention.scale", gguf_file::Value::F32(0.0))],
        );
        assert_eq!(query_scale(&unscaled, 64), None);
        assert_eq!(query_scale(&header("granite", vec![]), 64), None);
    }

    /// A Qwen4 file whose table of word groups is not in it is refused by name:
    /// run without, the model would answer from a prompt it half reads.
    #[test]
    fn a_qwen4_file_missing_its_table_is_refused() {
        let mut ct = header("qwen4exp", vec![]);
        assert_eq!(unbuilt_qwen4_part(&ct), None);
        ct.tensor_infos.insert(
            "per_layer_token_embd.weight".to_string(),
            gguf_file::TensorInfo {
                ggml_dtype: candle_core::quantized::GgmlDType::F32,
                shape: candle_core::Shape::from((16, 128)),
                offset: 0,
                stored: Default::default(),
            },
        );
        // A table no layer here reads: one piece of a file in several.
        assert_eq!(
            unbuilt_qwen4_part(&ct),
            Some("a table of word groups that is not in this file")
        );
    }

    /// Ministral 3's own keys are read, and what would change its words in silence is refused.
    #[test]
    fn a_mistral_3_part_not_built_is_refused_by_name() {
        use gguf_file::Value::{F32, U32};
        let ministral = |extra: Vec<(&str, gguf_file::Value)>| {
            let mut keys = vec![
                ("mistral3.attention.temperature_scale", F32(0.1)),
                ("mistral3.rope.scaling.original_context_length", U32(16_384)),
                ("mistral3.context_length", U32(262_144)),
                ("mistral3.rope.scaling.yarn_beta_fast", F32(32.0)),
                ("mistral3.rope.scaling.yarn_beta_slow", F32(1.0)),
            ];
            keys.extend(extra);
            header("mistral3", keys)
        };
        assert_eq!(unbuilt_mistral3_part(&ministral(vec![])), None);
        assert_eq!(unbuilt_mistral3_part(&header("mistral3", vec![])), None);
        assert_eq!(
            queries_scaled(&ministral(vec![]), 128),
            Some(crate::inference::layers::QueryScale::ByPlace {
                by: f64::from(0.1f32),
                every: 16_384
            })
        );
        let refused = |key: &str, value| unbuilt_mistral3_part(&ministral(vec![(key, value)]));
        assert_eq!(
            refused("mistral3.rope.scaling.yarn_beta_fast", F32(16.0)),
            Some("another ramp of its rotation")
        );
        assert_eq!(refused("mistral3.expert_count", U32(8)), Some("experts"));
    }

    /// Every family's own list is asked where a header is read (`GgufTensorMeta::from_content`):
    /// one that is not would be right in its own test and refuse no file.
    #[test]
    fn a_part_not_built_is_asked_about_as_a_header_is_read() {
        use gguf_file::Value::{Bool, F32, U32};
        for (arch, key, value, part) in [
            (
                "granite",
                "embedding_scale",
                F32(12.0),
                "an embedding multiplier",
            ),
            (
                "qwen4exp",
                "",
                U32(0),
                "a table of word groups that is not in this file",
            ),
            (
                "inkling2",
                "activation.situ_beta",
                F32(9.0),
                "another activation",
            ),
            (
                "lfm2",
                "attention.causal",
                Bool(false),
                "rows that read both ways",
            ),
            (
                "lfm3",
                "attention.sliding_window",
                U32(256),
                "windows this build cannot follow",
            ),
            ("mistral3", "expert_count", U32(8), "experts"),
            ("hunyuan-dense", "expert_count", U32(8), "experts"),
            (
                "hunyuan-dense",
                "rope.scaling.alpha",
                F32(1000.0),
                "another base of its rotation",
            ),
        ] {
            let mut ct = header(arch, vec![]);
            let mut say = |key: &str, value| ct.metadata.insert(format!("{arch}.{key}"), value);
            say("block_count", U32(2));
            say("embedding_length", U32(64));
            say("attention.head_count", U32(4));
            say("attention.layer_norm_rms_epsilon", F32(1e-5));
            say(key, value);
            if arch == "qwen4exp" {
                let table = gguf_file::TensorInfo {
                    ggml_dtype: candle_core::quantized::GgmlDType::F32,
                    shape: candle_core::Shape::from((16, 128)),
                    offset: 0,
                    stored: Default::default(),
                };
                ct.tensor_infos
                    .insert("per_layer_token_embd.weight".to_string(), table);
            }
            let meta = GgufTensorMeta::from_content(&ct).unwrap();
            assert_eq!(meta.unbuilt_part.as_deref(), Some(part), "{arch}");
            assert!(meta.refusal().is_some(), "{arch}");
        }
    }

    /// A Granite file is refused with the part this build does not run named —
    /// Granite 3.x's multipliers, no rotation, pictures, experts, biases — and
    /// Granite 4.2 as shipped is not refused at all.
    #[test]
    fn a_granite_part_not_built_is_refused_by_name() {
        use gguf_file::Value::{Bool, F32, U32};
        assert_eq!(unbuilt_granite_part(&granite42(vec![])), None);
        let refused = |extra: Vec<(&str, gguf_file::Value)>| {
            let mut ct = granite42(vec![]);
            for (k, v) in extra {
                ct.metadata.insert(k.to_string(), v);
            }
            unbuilt_granite_part(&ct)
        };
        assert_eq!(
            refused(vec![("granite.embedding_scale", F32(12.0))]),
            Some("an embedding multiplier")
        );
        assert_eq!(
            refused(vec![("granite.residual_scale", F32(0.22))]),
            Some("a residual multiplier")
        );
        assert_eq!(
            refused(vec![("granite.logit_scale", F32(8.0))]),
            Some("a logit multiplier")
        );
        assert_eq!(
            refused(vec![("granite.rope.scaling.finetuned", Bool(false))]),
            Some("no position rotation")
        );
        assert_eq!(
            refused(vec![("granite.expert_count", U32(40))]),
            Some("experts")
        );
        // A multiplier of 0 is llama.cpp's "none"; the logit scale is required.
        assert_eq!(refused(vec![("granite.embedding_scale", F32(0.0))]), None);
        let mut no_logit_scale = granite42(vec![]);
        no_logit_scale.metadata.remove("granite.logit_scale");
        assert_eq!(
            unbuilt_granite_part(&no_logit_scale),
            Some("a logit multiplier")
        );
        let mut biased = granite42(vec![]);
        biased.tensor_infos.insert(
            "blk.0.attn_q.bias".to_string(),
            gguf_file::TensorInfo {
                ggml_dtype: candle_core::quantized::GgmlDType::F32,
                shape: candle_core::Shape::from(1usize),
                offset: 0,
                stored: Default::default(),
            },
        );
        assert_eq!(unbuilt_granite_part(&biased), Some("biases"));
        // Another family is never asked.
        assert_eq!(
            unbuilt_granite_part(&header("llama", vec![("llama.logit_scale", F32(8.0))])),
            None
        );
    }

    /// Families whose window llama.cpp does not apply read none: Phi-3
    /// declares one that llama.cpp switches off, and a family with no window
    /// key is unwindowed. A window of 0 is no window.
    #[test]
    fn only_a_window_llama_cpp_applies_is_read() {
        assert_eq!(
            SlidingWindow::read(&header(
                "phi3",
                vec![("phi3.attention.sliding_window", gguf_file::Value::U32(2047))],
            )),
            None
        );
        assert_eq!(SlidingWindow::read(&header("llama", vec![])), None);
        assert_eq!(
            SlidingWindow::read(&header(
                "gemma2",
                vec![("gemma2.attention.sliding_window", gguf_file::Value::U32(0))],
            )),
            None
        );
    }
}

#[cfg(test)]
mod shared_kv_tests {
    use super::sliding_window_tests::header;
    use super::*;
    use gguf_file::Value::{Array, Bool, U32};

    /// The E2B's header (#115 (3c)): 35 layers, the last 20 shared, four
    /// windowed layers to one global.
    fn e2b() -> gguf_file::Content {
        header(
            "gemma4",
            vec![
                ("gemma4.block_count", U32(35)),
                ("gemma4.attention.shared_kv_layers", U32(20)),
                ("gemma4.attention.sliding_window", U32(512)),
                (
                    "gemma4.attention.sliding_window_pattern",
                    Array((0..35).map(|il| Bool(il % 5 != 4)).collect()),
                ),
            ],
        )
    }

    /// Each shared layer reads the last kept layer of its own kind — the E2B's
    /// 13 (windowed) and 14 (global), llama.cpp's `n_layer_kv_from_start - 2`
    /// and `- 1` — and only the 15 kept layers are charged a cache.
    #[test]
    fn the_e2bs_shared_layers_read_the_last_kept_layer_of_their_kind() {
        let ct = e2b();
        let sources = kv_sources(&ct);
        assert_eq!(sources.len(), 35);
        assert!(sources[..15].iter().all(Option::is_none), "{sources:?}");
        for (il, source) in sources.iter().enumerate().skip(15) {
            let want = if il % 5 == 4 { 14 } else { 13 };
            assert_eq!(*source, Some(want), "layer {il}");
        }
        assert_eq!(
            kv_layers(&ct, 0, 35).collect::<Vec<_>>(),
            (0..15).collect::<Vec<_>>()
        );
        assert_eq!(kv_layers(&ct, 10, 20).count(), 5);
    }

    /// A model with no shared layers shares nothing; one whose every layer is
    /// "shared" has no layer to read, and each answers itself — which the
    /// loader refuses rather than run a layer on a cache nothing wrote.
    #[test]
    fn a_shared_layer_with_nothing_before_it_names_itself() {
        let none = header("gemma4", vec![("gemma4.block_count", U32(12))]);
        assert!(kv_sources(&none).is_empty());
        let all = header(
            "gemma4",
            vec![
                ("gemma4.block_count", U32(3)),
                ("gemma4.attention.shared_kv_layers", U32(3)),
            ],
        );
        assert_eq!(kv_sources(&all), vec![Some(0), Some(1), Some(2)]);
    }
}

#[cfg(test)]
mod header_cache_tests {
    use super::*;
    use candle_core::quantized::gguf_file::Value;
    use std::time::{Duration, SystemTime};

    /// A header of `block_count` layers and a three-token vocabulary, written
    /// to a fresh file under `tag` and dated `age` ago.
    fn header_at(tag: &str, block_count: u32, age: Duration) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "swarmllm-header-cache-{tag}-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("gguf_header.bin");
        rewrite(&path, block_count, age);
        path
    }

    fn rewrite(path: &Path, block_count: u32, age: Duration) {
        let word = |s: &str| Value::String(s.into());
        let md: Vec<(&str, Value)> = vec![
            ("general.architecture", word("llama")),
            ("llama.block_count", Value::U32(block_count)),
            ("llama.attention.head_count", Value::U32(2)),
            ("llama.embedding_length", Value::U32(8)),
            ("llama.attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
            (
                "tokenizer.ggml.tokens",
                Value::Array(vec![word("a"), word("b"), word("c")]),
            ),
            (
                "tokenizer.ggml.scores",
                Value::Array(vec![Value::F32(0.0); 3]),
            ),
            ("tokenizer.ggml.model", word("llama")),
            ("tokenizer.ggml.bos_token_id", Value::U32(1)),
            ("tokenizer.ggml.eos_token_id", Value::U32(2)),
            (
                "tokenizer.chat_template",
                word(&format!("template of {block_count} layers")),
            ),
        ];
        let refs: Vec<(&str, &Value)> = md.iter().map(|(k, v)| (*k, v)).collect();
        let mut buf = std::io::Cursor::new(Vec::new());
        gguf_file::write(&mut buf, &refs, &[]).unwrap();
        std::fs::write(path, buf.into_inner()).unwrap();
        std::fs::File::options()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(SystemTime::now() - age)
            .unwrap();
    }

    /// A header whose one tensor is stored in ggml type `code`, dated an hour ago.
    fn stored_as(path: &Path, code: u32) {
        let tensor =
            candle_core::Tensor::zeros((8, 32), candle_core::DType::F32, &candle_core::Device::Cpu);
        let tensor = candle_core::quantized::QTensor::quantize(
            &tensor.unwrap(),
            candle_core::quantized::GgmlDType::F32,
        );
        let arch = Value::String("llama".into());
        let mut buf = std::io::Cursor::new(Vec::new());
        gguf_file::write(
            &mut buf,
            &[("general.architecture", &arch)],
            &[("odd.weight", &tensor.unwrap())],
        )
        .unwrap();
        let mut bytes = buf.into_inner();
        // After the name: how many dimensions, the two of them, then the type.
        let name = b"odd.weight";
        let at = bytes.windows(name.len()).position(|w| w == name).unwrap();
        let at = at + name.len() + 4 + 2 * 8;
        assert_eq!(
            bytes[at..at + 4],
            0u32.to_le_bytes(),
            "the type is not here"
        );
        bytes[at..at + 4].copy_from_slice(&code.to_le_bytes());
        std::fs::write(path, bytes).unwrap();
        let file = std::fs::File::options().write(true).open(path).unwrap();
        file.set_modified(SystemTime::now() - AN_HOUR).unwrap();
    }

    /// The type a header stops at is told, remembered while the file is the
    /// same, and asked again once it is another; a header that parses has none.
    #[test]
    fn the_type_a_header_cannot_be_read_for_is_told_and_remembered() {
        let path = header_at("unreadable", 2, AN_HOUR);
        let cache = HeaderCache::with_caching(true);
        assert_eq!(cache.unreadable_weights(&path), None);
        assert_eq!(cache.parses(), 1, "a header that parses is parsed once");
        for &(code, _) in UNREADABLE_GGML_TYPES {
            stored_as(&path, code);
            assert_eq!(cache.unreadable_weights(&path), Some(code));
            assert_eq!(cache.unreadable.get(&path).unwrap().1, code);
            assert_eq!(cache.unreadable_weights(&path), Some(code));
        }
        rewrite(&path, 3, AN_HOUR / 2);
        assert_eq!(cache.unreadable_weights(&path), None);
        cleanup(&path);
        assert_eq!(cache.unreadable_weights(&path), None, "no file");
    }

    /// Such a model is refused by the node, which so fetches no parts of it.
    #[test]
    fn a_model_whose_weights_cannot_be_read_is_refused() {
        let state = crate::daemon::state::pictures::tests::test_state();
        let id = crate::types::ModelId("ternary".into());
        let dir = state.model_dir(&id.0);
        std::fs::create_dir_all(&dir).unwrap();
        assert!(state.refused_model(&id).is_none(), "no header, not known");
        stored_as(&dir.join(crate::model::shard::HEADER_FILENAME), 34);
        let refusal = state.refused_model(&id).expect("refused");
        assert_eq!(refusal, ModelRefusal::UnreadableWeights(34));
        let said = refusal.into_error().to_string();
        assert!(said.contains("TQ1_0"), "{said}");
    }

    fn layers(header: &CachedHeader) -> u32 {
        header.content_without_vocabulary.metadata["llama.block_count"]
            .to_u32()
            .unwrap()
    }

    fn cleanup(path: &Path) {
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    const AN_HOUR: Duration = Duration::from_secs(3600);

    #[test]
    fn a_header_is_parsed_once_while_its_file_is_unchanged() {
        let path = header_at("once", 2, AN_HOUR);
        let cache = HeaderCache::with_caching(true);
        let first = cache.read(&path).unwrap();
        let second = cache.read(&path).unwrap();
        assert_eq!(cache.parses(), 1);
        assert!(std::sync::Arc::ptr_eq(&first, &second));
        assert_eq!(layers(&first), 2);
        // The vocabulary's arrays are gone, their string count and every
        // other key kept.
        assert_eq!(first.vocabulary_strings, 3);
        let md = &first.content_without_vocabulary.metadata;
        assert!(!md.contains_key("tokenizer.ggml.tokens"));
        assert!(!md.contains_key("tokenizer.ggml.scores"));
        assert!(md.contains_key("tokenizer.ggml.model"));
        cleanup(&path);
    }

    /// Every request renders its prompt from the header, and each one parsed
    /// the whole file for it: 36-60 ms before the first word of a Qwen2.5 14B
    /// (#700). Kept with the header, and as a fresh parse reads it — a header
    /// replaced on disk is answered from the new file.
    #[test]
    fn a_prompts_template_is_read_off_the_kept_header() {
        use crate::inference::pipeline::template_from_header;
        let path = header_at("template", 2, AN_HOUR);
        let cache = HeaderCache::of_this_process();
        let of = |layers: u32| {
            Some((
                Some(format!("template of {layers} layers")),
                "b".to_string(),
                "c".to_string(),
            ))
        };
        assert_eq!(template_from_header(&path), of(2));
        let kept = cache.read(&path).unwrap();
        assert_eq!(template_from_header(&path), of(2));
        assert!(
            std::sync::Arc::ptr_eq(&kept, &cache.read(&path).unwrap()),
            "the second request parsed the file again"
        );
        rewrite(&path, 3, AN_HOUR / 2);
        assert_eq!(template_from_header(&path), of(3));
        cleanup(&path);
        assert_eq!(template_from_header(&path), None, "no file, no template");
    }

    /// What a start reads of a held model — its geometry, its template, the ids
    /// that end its replies — is what a fresh parse gives, and comes off ONE
    /// parse: a start read each header twice (2026-12-28).
    #[test]
    fn a_start_reads_a_held_models_header_once() {
        let paths: Vec<_> = (0..6u32)
            .map(|i| header_at(&format!("start{i}"), 2 + i, AN_HOUR))
            .collect();
        let cache = HeaderCache::with_caching(true);
        cache.read_ahead(&paths);
        assert_eq!(cache.parses(), 6, "each of them, once");
        for path in &paths {
            let kept = cache.read(path).unwrap();
            let fresh = read_gguf_header(path).unwrap();
            assert_eq!(
                format!("{:?}", cache.geometry(path).map_err(|e| e.to_string())),
                format!(
                    "{:?}",
                    GgufTensorMeta::from_content(&fresh).map_err(|e| e.to_string())
                ),
            );
            assert!(cache.geometry(path).is_ok(), "a geometry was compared");
            assert_eq!(kept.end_of_reply_ids, vec![2]);
        }
        assert_eq!(
            cache.parses(),
            6,
            "nothing after the first parse read a file"
        );

        // And the entry a model is registered by is made from the kept parse:
        // the file is swapped for another of its length and time, and the
        // entry still tells of the one that was read.
        let kept = &paths[0];
        let stamp = std::fs::metadata(kept).unwrap().modified().unwrap();
        HeaderCache::of_this_process().read(kept).unwrap();
        rewrite(kept, 9, AN_HOUR);
        std::fs::File::options()
            .write(true)
            .open(kept)
            .unwrap()
            .set_modified(stamp)
            .unwrap();
        let entry =
            crate::inference::split::SplitModelEntry::from_header(kept, 0, 2, true, true, 1);
        assert_eq!(
            entry.cached_chat_template.as_deref(),
            Some("template of 2 layers"),
            "registering a model parsed its header again"
        );
        assert_eq!(entry.eos_tokens, vec![2]);
        assert_eq!(
            *entry.vocab.words(),
            ["a", "b", "c"],
            "its words, on demand"
        );
        paths.iter().for_each(|p| cleanup(p));
    }

    /// The same length, a later write: the stamp's time is what tells them apart.
    #[test]
    fn a_header_replaced_on_disk_is_parsed_again() {
        let path = header_at("replaced", 2, AN_HOUR);
        let cache = HeaderCache::with_caching(true);
        assert_eq!(layers(&cache.read(&path).unwrap()), 2);
        rewrite(&path, 3, AN_HOUR / 2);
        assert_eq!(layers(&cache.read(&path).unwrap()), 3);
        assert_eq!(cache.parses(), 2);
        cleanup(&path);
    }

    /// A header written this moment — the first plan after it was fetched
    /// reads it dozens of times — is parsed once and kept against its bytes'
    /// digest (2026-12-21: a cold 35B plan re-parsed it for 2.0 s).
    #[test]
    fn a_header_written_just_now_is_parsed_once_and_checked_by_its_content() {
        let path = header_at("racy-kept", 2, Duration::ZERO);
        let cache = HeaderCache::with_caching(true);
        let first = cache.read(&path).unwrap();
        for _ in 0..15 {
            assert!(std::sync::Arc::ptr_eq(&first, &cache.read(&path).unwrap()));
        }
        assert_eq!(
            cache.parses(),
            1,
            "sixteen reads of a racy stamp, one parse"
        );
        let kept = cache.entries.get(&path).unwrap();
        assert!(kept.racy_digest.is_some(), "kept against its content");
        drop(kept);
        cleanup(&path);
    }

    /// A second write inside a timestamp's resolution leaves the stamp as it
    /// was (same length, same time): the content check is what tells them
    /// apart, as Git's racily clean entry is checked.
    #[test]
    fn a_racy_header_written_again_under_the_same_stamp_is_parsed_again() {
        let path = header_at("racy-rewritten", 2, Duration::ZERO);
        let stamp = std::fs::metadata(&path).unwrap().modified().unwrap();
        let cache = HeaderCache::with_caching(true);
        assert_eq!(layers(&cache.read(&path).unwrap()), 2);
        rewrite(&path, 3, Duration::ZERO);
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(stamp)
            .unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().modified().unwrap(), stamp);
        assert_eq!(layers(&cache.read(&path).unwrap()), 3, "the new bytes");
        assert_eq!(cache.parses(), 2);
        cleanup(&path);
    }

    /// Switched off (`SWARMLLM_HEADER_RACY_CHECK=0`), a file written this
    /// moment is parsed on every read until it has settled, as before.
    #[test]
    fn without_the_content_check_a_header_written_just_now_is_not_kept() {
        let path = header_at("racy", 2, Duration::ZERO);
        let mut cache = HeaderCache::with_caching(true);
        cache.checks_racy_content = false;
        cache.read(&path).unwrap();
        cache.read(&path).unwrap();
        assert_eq!(cache.parses(), 2);
        rewrite(&path, 2, AN_HOUR);
        cache.read(&path).unwrap();
        cache.read(&path).unwrap();
        assert_eq!(cache.parses(), 3, "kept once settled");
        cleanup(&path);
    }

    /// A racy entry whose content was checked after its stamp settled is
    /// trusted by the stamp from then on: the digest is dropped.
    #[test]
    fn a_racy_entry_checked_once_settled_is_kept_by_its_stamp() {
        let path = header_at("racy-settles", 2, Duration::ZERO);
        let cache = HeaderCache::with_caching(true);
        cache.read(&path).unwrap();
        // The stamp as it would read two seconds on: the entry's stamp moved
        // back with the file's, so the next read meets a settled stamp whose
        // entry is still racy.
        let settled = std::fs::metadata(&path).unwrap().modified().unwrap() - AN_HOUR;
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(settled)
            .unwrap();
        cache.entries.get_mut(&path).unwrap().stamp.modified = settled;
        cache.read(&path).unwrap();
        assert_eq!(cache.parses(), 1);
        assert!(cache.entries.get(&path).unwrap().racy_digest.is_none());
        cleanup(&path);
    }

    /// A stamp an hour AHEAD of the clock cannot be written again now, so it
    /// is kept like one an hour behind — never parsed on every read (#192).
    #[test]
    fn a_header_dated_ahead_of_the_clock_is_kept() {
        let path = header_at("ahead", 2, Duration::ZERO);
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(SystemTime::now() + AN_HOUR)
            .unwrap();
        let cache = HeaderCache::with_caching(true);
        cache.read(&path).unwrap();
        cache.read(&path).unwrap();
        assert_eq!(cache.parses(), 1);
        cleanup(&path);
    }

    #[test]
    fn a_header_that_is_gone_is_forgotten() {
        let path = header_at("gone", 2, AN_HOUR);
        let cache = HeaderCache::with_caching(true);
        cache.read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(cache.read(&path).is_err());
        assert!(cache.entries.is_empty());
        cleanup(&path);
    }

    #[test]
    fn switched_off_it_parses_on_every_read() {
        let path = header_at("off", 2, AN_HOUR);
        let cache = HeaderCache::with_caching(false);
        cache.read(&path).unwrap();
        cache.read(&path).unwrap();
        assert_eq!(cache.parses(), 2);
        assert!(cache.entries.is_empty());
        cleanup(&path);
    }
}
