//! A block drafter (DFlash, #428): a small model trained beside its target
//! that guesses a whole block of tokens in ONE forward.
//!
//! A chain drafter (a small model, the file's own guess head) makes one guess
//! a forward, each reading its own output, so its guesses are kept less often
//! the deeper they go and its time grows with their number. A block drafter
//! reads the target's own hidden states — several of its layers' outputs at
//! every committed position — and fills a block of mask tokens after the
//! last token at once: one forward, every guess conditioned on what the
//! target computed, and the check is the ordinary chain check
//! (`model_worker::ngram_spec_round`). Its guesses are kept 5.4-5.8 a check
//! at a block of 8 on Qwen3.5-9B (z-lab's card, greedy, maths and code).
//!
//! Prior art: DFlash (arXiv 2602.06036, z-lab), its reference
//! `dflash/model.py` (github.com/z-lab/dflash, read at `95c8aeca`,
//! 2026-08-18) and llama.cpp's `draft-dflash` (`src/models/dflash.cpp`,
//! `common/speculative.cpp`, `conversion/qwen.py` `DFlashModel`, read at
//! `~/llama.cpp-ref` `4b1a27f`). The shape, as both run it:
//!
//! - context rows: the target's outputs of layers `target_layer_ids`
//!   (`hidden_states[id + 1]`; llama.cpp stores `id + 1` as
//!   `dflash.target_layers` and reads the INPUT of that layer), concatenated
//!   in that order, through `fc` and `hidden_norm` (`enc.output_norm`);
//! - a block `[last token, mask × (B − 1)]` at the next positions, embedded
//!   with the TARGET's token table;
//! - each drafter layer: queries from the block alone; keys and values from
//!   the context rows AND the block (the context rows are NOT normed by the
//!   layer's input norm), `k_norm` on the keys, NEOX RoPE; the context rows'
//!   keys and values stay in the drafter's cache, the block's are cut away
//!   after the draft (z-lab's `_crop_to(start)`);
//! - the output norm, then the TARGET's output head; row `i ≥ 1` guesses the
//!   token AT position `start + i`.
//!
//! Beside a model that carries several residual streams (Qwen4) a context row
//! is what the layer's attention reads of them ([`tap_refusal`]).
//!
//! What a layer sees is the one place the two references part:
//! llama.cpp attends both ways everywhere unless the file writes
//! `dflash.attention.causal`; z-lab's reference, since its DFlash 2 commit
//! (`c2394722`, 2026-08-17), makes a `sliding_attention` layer one-way when
//! the config names no `is_causal` — and Qwen3.5-9B-DFlash's names none.
//! [`attention_rule`] reads the file first, then takes z-lab's: on ONE fixed
//! reply of Qwen3.5-9B (81 positions each, 2026-11-08) its drafter kept 6.47
//! of 15 a block on code and 1.44 on a story, against 5.98 and 1.30 both
//! ways (`a_block_drafters_acceptance_over_a_fixed_reply`).
//!
//! Ours differs in one place: the context rows of a long prompt are its last
//! [`BLOCK_PROMPT_ROWS`] only (the references take every row), so a long
//! agent prompt costs one bounded catch-up after the first token.
//!
//! **DFlash 2** (Qwen3.8-27B's drafter, 2026-11-22; llama.cpp
//! `build_dflash2_conv` / `build_dflash2_selector` and `common/speculative.cpp`'s
//! `is_dflash2` walk, read at `4b1a27f`) adds two things, both built here:
//!
//! - four dynamic convolutions a layer ([`DynamicConv`], [`convolve`]) over
//!   the BLOCK's rows only — the attention's normed input and its output after
//!   `wo`, the feed-forward's normed input and its output after `down` — each
//!   row's taps the sublayer's `base` plus coefficients projected from that
//!   row's normed input; the context rows are taken in exactly as DFlash 1's;
//! - a selector ([`Selector`]): each guess is the candidate among its row's
//!   `top_k` likeliest that scores best AFTER the guess before it (the
//!   anchor, for the first) — its own score plus a low-rank pair score
//!   between the two words, gated by the row. llama.cpp packs the whole
//!   `k × k` lattice on the device and walks it greedily on the host; the
//!   walk reads one predecessor a row, so here only that row of the lattice
//!   is scored, on the host, from the two codebooks (kept as the file stores
//!   them, in system memory: 135 MB at Q8_0 for a 248K vocabulary).

use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;

use candle_core::quantized::gguf_file;
use candle_core::{DType, Device, Tensor};
use candle_nn::Module;

use super::kv_cache::{KvHome, KvStorage, LayerKv};
use super::model::SplitModel;
use super::QMatMul;
use crate::error::SwarmError;
use crate::inference::layers::rows_of;
use crate::inference::residual_norm::{Residual, RmsNorm};

#[cfg(feature = "candle-cuda")]
pub(crate) mod card;

/// The drafter's file, beside the model's parts in its directory.
pub(crate) const BLOCK_DRAFTER_FILE: &str = "block_drafter.gguf";

/// The most prompt positions the drafter takes in before its first block:
/// the prompt's last ones (the head's [`super::MTP_PROMPT_ROWS`] reasoning;
/// eight layers' rows are kept for each, so half as many).
pub(crate) const BLOCK_PROMPT_ROWS: usize = 2_048;

/// The newest of a prompt's rows a drafter starts from: [`BLOCK_PROMPT_ROWS`]
/// on a card, and on the processor as few as a split's drafter starts from
/// (`PROMPT_WINDOW`).
///
/// A card takes 1,800 rows in in 15-30 ms, and from all of them a Qwen3.5 4B's
/// drafter kept 3.1-5.7 words a check of a long question, from 64 2.4-3.5. A
/// processor took 1.3-3 ms a ROW of Qwen3.8 27B's, before the first guess: 2-5
/// seconds of every reply to a long question. And each draft after read them
/// all again: 25-33 ms of Qwen3 4B's against 16-20 from 64 rows, so questions
/// of 1,200 to 1,800 tokens were answered at 16-25 words a second from 2,048
/// rows, 21-23 from 64 and 16-22 with no drafter (2027-01-01). A/B
/// `SWARMLLM_BLOCK_PROMPT_ROWS=<rows>` (read once), on any device.
///
/// Prior art: llama.cpp feeds its draft context every row as the prompt is read
/// (`common_speculative_impl_draft_dflash::process`), on any device.
fn prompt_rows(on_the_processor: bool) -> usize {
    static ASKED: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let asked = ASKED.get_or_init(|| {
        std::env::var("SWARMLLM_BLOCK_PROMPT_ROWS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    });
    let rows = if on_the_processor {
        crate::inference::pipeline::block_draft::PROMPT_WINDOW as usize
    } else {
        BLOCK_PROMPT_ROWS
    };
    asked.unwrap_or(rows).clamp(1, BLOCK_PROMPT_ROWS)
}

/// A/B `SWARMLLM_BLOCK_RECORD=0` (read once): every reply tries its drafter
/// afresh on the processor too, as before 2027-01-01
/// ([`BlockDrafter::last_record`]).
fn a_drafters_record_is_carried() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_BLOCK_RECORD").as_deref() != Ok("0"))
}

/// The positions a drafter's rotation table covers and the reservation its
/// cache may be handed; a cache that does not slide ends here
/// ([`drafter_cache_ends_at`]).
pub(crate) const BLOCK_MOST_POSITIONS: usize = 8_192;

/// The newest positions a drafter's layer keeps of a reply where the file gives
/// it no window, or a wider one: twice the prompt rows it starts from
/// ([`BLOCK_PROMPT_ROWS`]).
const DRAFTER_LAYER_KEEPS: usize = 4_096;

/// Does a drafter's cache slide: each layer keeps the positions it can still
/// read and drops the oldest, as a model's windowed layers do
/// (`kv_cache::LayerKv::slide_beyond`), so a reply of any length keeps its
/// drafter? Kept whole, a cache ended the drafter at 8,192 positions, one long
/// answer of a model that thinks, and all of it was charged beside the model:
/// 320 MB for Muse Glimmer's, whose every layer reads the last 2,048.
/// `SWARMLLM_DRAFTER_SLIDES=0` (read once) keeps it whole. Prior art: llama.cpp
/// keeps a windowed layer's `n_swa + n_ubatch` cells (`llama_kv_cache_iswa`).
fn drafter_caches_slide() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    super::kv_cache::windowed_caches_slide()
        && *ON.get_or_init(|| std::env::var("SWARMLLM_DRAFTER_SLIDES").as_deref() != Ok("0"))
}

/// Where a reply's drafter cache is full and no round fits it any more; `None`
/// where it slides ([`drafter_caches_slide`]).
pub(crate) fn drafter_cache_ends_at() -> Option<usize> {
    (!drafter_caches_slide()).then_some(BLOCK_MOST_POSITIONS)
}

/// What a sliding cache keeps for a layer whose file gives it `window`.
fn window_the_cache_keeps(window: Option<usize>) -> usize {
    window.map_or(DRAFTER_LAYER_KEEPS, |w| w.min(DRAFTER_LAYER_KEEPS))
}

/// Each layer's sliding window, `None` for one that reads its whole history:
/// the ONE reading, by the load and by what the cache is charged.
fn windows_in(ct: &gguf_file::Content, n_layers: usize) -> Vec<Option<usize>> {
    let md = |key: &str| ct.metadata.get(key);
    let window = md("dflash.attention.sliding_window")
        .and_then(meta_u32)
        .map(|w| w as usize)
        .filter(|&w| w > 0);
    let pattern: Vec<bool> = md("dflash.attention.sliding_window_pattern")
        .and_then(|v| v.to_vec().ok())
        .map(|v| v.iter().map(|b| b.to_bool().unwrap_or(false)).collect())
        .unwrap_or_default();
    (0..n_layers)
        .map(|l| window.filter(|_| pattern.get(l).copied().unwrap_or(false)))
        .collect()
}

/// The rows one draft reads: the context rows it takes in (`[1, n, hidden]`)
/// and its block, the anchor and `guesses` masks — what `pace::CardStep`
/// weighs it by (#146 (4)); a first draft after a long prompt reads many.
fn rows_read(context: Option<&Tensor>, guesses: usize) -> usize {
    context.map_or(0, |c| c.dim(1).unwrap_or(0)) + guesses + 1
}

/// Context rows taken in per forward when the drafter catches up.
pub(crate) const BLOCK_CATCH_UP_CHUNK: usize = 512;

/// What a drafter layer's block rows see of the block (the context rows are
/// seen whole by every row, inside a sliding layer's window).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AttentionRule {
    /// Every layer both ways — llama.cpp's default.
    BothWays,
    /// Sliding layers one way, full layers both ways — z-lab's reference
    /// since 2026-08-17 for a config naming no `is_causal`, and ours.
    SlidingOneWay,
    /// Every layer one way — a file writing `dflash.attention.causal = true`.
    OneWay,
}

/// The rule a drafter's layers attend by: the file's `dflash.attention.causal`
/// where it writes one, else z-lab's (sliding layers one way) —
/// `SWARMLLM_BLOCK_DRAFTER_CAUSAL=none` attends both ways as llama.cpp does,
/// for A/B inside one binary.
pub(crate) fn attention_rule(file_says: Option<bool>) -> AttentionRule {
    match file_says {
        Some(true) => AttentionRule::OneWay,
        Some(false) => AttentionRule::BothWays,
        None => match std::env::var("SWARMLLM_BLOCK_DRAFTER_CAUSAL").as_deref() {
            Ok("none") => AttentionRule::BothWays,
            _ => AttentionRule::SlidingOneWay,
        },
    }
}

/// `SWARMLLM_BLOCK_DRAFTER=0`: no block drafter is attached, for A/B inside
/// one binary (a Qwen 3.5 file's own guess head guesses instead).
pub(crate) fn block_drafter_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_BLOCK_DRAFTER").as_deref() != Ok("0"))
}

/// `SWARMLLM_DFLASH2_SELECTOR=0`: a DFlash 2 drafter guesses each row's
/// likeliest word, as DFlash 1 does, instead of its selector's pick — the A/B
/// that shows the selector (its codebooks read the right way round) keeps
/// more guesses than the rows alone. Prior art: llama.cpp has no such switch
/// (`common/speculative.cpp`: a file with `selector_top_k > 0` always walks
/// the lattice), so this is our own measuring tool, never a setting.
fn dflash2_selector_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_DFLASH2_SELECTOR").as_deref() != Ok("0"))
}

/// A drafter its card/processor split's card has no room for goes to system
/// memory ([`drafter_home`], #451) — ON since measured (2026-11-14, Qwen3.5-9B
/// at 25 of 32 layers on an RTX 3070, 12 runs a prompt: code 30.4 against 20.9
/// tok/s at the median, prose and a story no slower). `SWARMLLM_BLOCK_DRAFTER_IN_RAM=0`
/// leaves it off, for A/B inside one binary.
fn block_drafter_in_system_memory_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_BLOCK_DRAFTER_IN_RAM").as_deref() != Ok("0"))
}

/// `SWARMLLM_BLOCK_DRAFTER_IN_RAM=1`: system memory holds the drafter of a cut
/// model whose card guesses for itself too, as before 2026-12-31
/// ([`SplitModel::drafter_may_sit_in_system_memory`]), for A/B inside one binary.
fn block_drafter_in_system_memory_anyway() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_BLOCK_DRAFTER_IN_RAM").as_deref() == Ok("1"))
}

/// `SWARMLLM_BLOCK_DRAFTER=processor`: attach the drafter beside a whole
/// model on the processor even where its own guess head guesses
/// ([`SplitModel::head_guesses_better_here`]), for A/B inside one binary.
pub(crate) fn block_drafter_on_the_processor_anyway() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_BLOCK_DRAFTER").as_deref() == Ok("processor"))
}

/// `SWARMLLM_BLOCK_KERNELS=0`: a drafter on a card is composed from candle's ops, as before
/// 2027-01-02 (for A/B inside one binary), not run on the kernels the models' own layers and
/// trees have ([`BlockDrafter::heads_of`], [`BlockDrafter::attended`], [`convolve`]). Read once.
fn drafter_kernels_on() -> bool {
    #[cfg(all(test, feature = "candle-cuda"))]
    if COMPOSED_IN_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    drafter_kernels_wanted()
}

/// [`drafter_kernels_on`] as the switch has it: what the cache goes by, which the composed
/// attention reads too wherever a kernel stands aside.
fn drafter_kernels_wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_BLOCK_KERNELS").map_or(true, |v| v.trim() != "0"))
}

/// Projections a card made into heads in one launch ([`BlockDrafter::heads_of`]).
#[cfg(all(test, feature = "candle-cuda"))]
static HEADS_ON_THE_CARD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A card test's hold on [`drafter_kernels_on`], set only under `cuda_graph::card_to_itself`.
#[cfg(all(test, feature = "candle-cuda"))]
static COMPOSED_IN_TEST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The rows a block may have whose attention the card's tree kernel reads
/// ([`BlockDrafter::attended`]): a bit each in one word.
const MOST_BLOCK_ROWS_SEEN: usize = 32;

/// What a block's rows read of the block itself, a word of bits a row
/// (`draft_tree::RowVisibility`'s, which a tree's rows are read by): every row, and each row
/// those before it and itself. Made once, for every block the drafter writes.
fn block_rows_seen(device: &Device) -> candle_core::Result<[Tensor; 2]> {
    let table = |of: fn(u32) -> u32| {
        let words: Vec<u32> = (0..MOST_BLOCK_ROWS_SEEN as u32).map(of).collect();
        Tensor::from_vec(words, (MOST_BLOCK_ROWS_SEEN, 1), device)
    };
    Ok([table(|_| u32::MAX)?, table(|row| u32::MAX >> (31 - row))?])
}

struct DrafterLayer {
    attn_norm: RmsNorm,
    wq: QMatMul,
    wk: QMatMul,
    wv: QMatMul,
    wo: QMatMul,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    ffn_norm: RmsNorm,
    gate: QMatMul,
    up: QMatMul,
    down: QMatMul,
    biases: AttentionBiases,
    /// DFlash 2's convolutions around the attention and the feed-forward.
    attn_conv: Option<DynamicConv>,
    ffn_conv: Option<DynamicConv>,
    /// Reads only this many of the last positions (`sliding_attention`).
    window: Option<usize>,
    /// A block row sees no later block row.
    one_way: bool,
}

impl DrafterLayer {
    /// On a card, its K and V one weight and its gate and up one ([`QMatMul::joined`]): each pair
    /// reads one activation, and a joined product is three launches where two were six. Q reads
    /// the block's rows alone and stays apart.
    ///
    /// Prior art: vLLM's `MergedColumnParallelLinear`, as the models' own layers are joined
    /// (`layers::merge_projections_sharing_an_input`).
    fn joined_on_a_card(mut self, device: &Device) -> candle_core::Result<Self> {
        if !device.is_cuda() || !drafter_kernels_on() {
            return Ok(self);
        }
        let pair = |a: &QMatMul, b: &QMatMul| {
            QMatMul::joined(&[a, b]).map(|both| both.and_then(|b| <[QMatMul; 2]>::try_from(b).ok()))
        };
        if let Some([k, v]) = pair(&self.wk, &self.wv)? {
            (self.wk, self.wv) = (k, v);
        }
        if let Some([gate, up]) = pair(&self.gate, &self.up)? {
            (self.gate, self.up) = (gate, up);
        }
        Ok(self)
    }
}

/// A drafter layer's attention biases (`attn_q.bias` … `attn_output.bias`),
/// each added straight after its projection — before `q_norm` / `k_norm`, as
/// z-lab's `dflash.py` adds them inside `q_proj` / `k_proj` (`nn.Linear(...,
/// bias=config.attention_bias)`, read 2026-12-02). gpt-oss's drafters carry all
/// four (`attention_bias: true`); a file carrying none has none. llama.cpp's
/// `dflash.cpp` (our ref `4b1a27f`) reads no attention bias, so it refuses such
/// a file on its tensor count rather than run it.
#[derive(Default)]
struct AttentionBiases {
    q: Option<Tensor>,
    k: Option<Tensor>,
    v: Option<Tensor>,
    o: Option<Tensor>,
}

/// `x` with `bias` added to every row, where there is one.
fn plus_bias(x: Tensor, bias: Option<&Tensor>) -> candle_core::Result<Tensor> {
    match bias {
        Some(b) => x.broadcast_add(b),
        None => Ok(x),
    }
}

/// Layer `layer`'s attention biases off the file, as f32 on `device`: each
/// read where `has` names it, and refused unless it is as wide as its
/// projection's output (`widths`: the queries', keys', values' and output's).
fn attention_biases(
    has: impl Fn(&str) -> bool,
    tensor: &mut impl FnMut(String) -> Result<candle_core::quantized::QTensor, SwarmError>,
    layer: usize,
    widths: [usize; 4],
    device: &Device,
) -> Result<AttentionBiases, String> {
    let mut read = |part: &str, width: usize| -> Result<Option<Tensor>, String> {
        let name = format!("blk.{layer}.{part}.bias");
        if !has(&name) {
            return Ok(None);
        }
        let bias = tensor(name.clone())
            .map_err(|e| e.to_string())?
            .dequantize(device)
            .and_then(|t| t.to_dtype(DType::F32))
            .map_err(|e| format!("{name}: {e}"))?;
        if bias.dims() != [width] {
            return Err(format!("{name} is {:?}, not [{width}]", bias.dims()));
        }
        Ok(Some(bias))
    };
    let [q, k, v, o] = widths;
    Ok(AttentionBiases {
        q: read("attn_q", q)?,
        k: read("attn_k", k)?,
        v: read("attn_v", v)?,
        o: read("attn_output", o)?,
    })
}

/// The RoPE scaling a drafter's file names, refused where this build would
/// turn it otherwise than the file says: a type other than none, linear or
/// YaRN, or YaRN ramps other than `RopeScaling::per_pair`'s (`beta_fast` 32,
/// `beta_slow` 1 — gpt-oss's drafter names exactly those).
fn rope_scaling_refusal(ct: &gguf_file::Content) -> Option<String> {
    let md = |key: &str| ct.metadata.get(&format!("dflash.rope.scaling.{key}"));
    let kind = md("type").and_then(|v| v.to_string().ok()).cloned();
    match kind.as_deref() {
        None | Some("none" | "linear") => None,
        Some("yarn") => [("yarn_beta_fast", 32.0), ("yarn_beta_slow", 1.0)]
            .into_iter()
            .find_map(|(key, built)| {
                let named = md(key).and_then(|v| v.to_f32().ok())?;
                (named != built)
                    .then(|| format!("dflash.rope.scaling.{key} = {named}, built {built}"))
            }),
        Some(other) => Some(format!("dflash.rope.scaling.type = {other:?} is not built")),
    }
}

/// One sublayer's DFlash 2 convolution (`attention_conv` / `mlp_conv`): its
/// input side (`side` 0) and output side (1) share one projection and one
/// base, and both read the coefficients projected from the sublayer's
/// normed input.
struct DynamicConv {
    /// `*_conv_proj`: a normed row → `2 · kernel · (hidden / group)`
    /// coefficients.
    proj: QMatMul,
    /// `*_conv_base` `[2, kernel, hidden]` (side, tap, channel), f32.
    base: Tensor,
    kernel: usize,
    group: usize,
}

impl DynamicConv {
    fn coefficients(&self, normed: &Tensor) -> candle_core::Result<Tensor> {
        self.proj.forward(normed)
    }

    fn apply(&self, x: &Tensor, coefficients: &Tensor, side: usize) -> candle_core::Result<Tensor> {
        convolve(x, coefficients, &self.base, self.kernel, self.group, side)
    }
}

/// DFlash 2's dynamic convolution of a block's rows `x` (`[1, rows, hidden]`),
/// llama.cpp's `build_dflash2_conv`: row `p`'s channel `c` is
/// `Σ_tap (coefficients[p][g + G·(tap + kernel·side)] + base[side][tap][c]) ·
/// x[p − tap][c]`, with `G = hidden / group` and `g = c / group` — causal,
/// within the block, a row before its first reading zero.
fn convolve(
    x: &Tensor,
    coefficients: &Tensor,
    base: &Tensor,
    kernel: usize,
    group: usize,
    side: usize,
) -> candle_core::Result<Tensor> {
    #[cfg(feature = "candle-cuda")]
    if let Some(out) = card::convolve(x, coefficients, &base.get(side)?, group, side)? {
        return Ok(out);
    }
    let (b, rows, hidden) = x.dims3()?;
    let groups = hidden / group;
    let per_channel = coefficients
        .reshape((b, rows, 2, kernel, groups))?
        .narrow(2, side, 1)?
        .squeeze(2)?
        .unsqueeze(4)?
        .broadcast_as((b, rows, kernel, groups, group))?
        .contiguous()?
        .reshape((b, rows, kernel, hidden))?;
    let taps = per_channel.broadcast_add(&base.get(side)?)?;
    let mut out: Option<Tensor> = None;
    for tap in 0..kernel {
        let earlier = if tap == 0 {
            x.clone()
        } else if tap >= rows {
            x.zeros_like()?
        } else {
            Tensor::cat(
                &[
                    &Tensor::zeros((b, tap, hidden), x.dtype(), x.device())?,
                    &x.narrow(1, 0, rows - tap)?,
                ],
                1,
            )?
        };
        let term = (taps.narrow(2, tap, 1)?.squeeze(2)? * earlier)?;
        out = Some(match out {
            Some(sum) => (sum + term)?,
            None => term,
        });
    }
    out.ok_or_else(|| candle_core::Error::Msg("a convolution with no taps".into()))
}

/// Layer `layer`'s `part` (`attn` / `ffn`) convolution off the file:
/// `blk.N.{part}_conv_base` (no `.weight`, as llama.cpp names it)
/// `[2, kernel, hidden]` and `blk.N.{part}_conv_proj.weight` from `hidden`
/// to `2 · kernel · hidden / group`.
fn dynamic_conv(
    tensor: &mut impl FnMut(String) -> Result<candle_core::quantized::QTensor, SwarmError>,
    layer: usize,
    part: &str,
    (kernel, group): (usize, usize),
    hidden: usize,
    device: &Device,
) -> Result<DynamicConv, String> {
    let base_name = format!("blk.{layer}.{part}_conv_base");
    let base = tensor(base_name.clone())
        .map_err(|e| e.to_string())?
        .dequantize(device)
        .and_then(|t| t.to_dtype(DType::F32))
        .map_err(|e| format!("{base_name}: {e}"))?;
    if base.dims() != [2, kernel, hidden] {
        return Err(format!(
            "{base_name} is {:?}, not [2, {kernel}, {hidden}]",
            base.dims()
        ));
    }
    let proj_name = format!("blk.{layer}.{part}_conv_proj.weight");
    let proj = tensor(proj_name.clone()).map_err(|e| e.to_string())?;
    let coefficients = 2 * kernel * (hidden / group);
    if proj.shape().dims() != [coefficients, hidden] {
        return Err(format!(
            "{proj_name} is {:?}, not [{coefficients}, {hidden}]",
            proj.shape().dims()
        ));
    }
    let proj = QMatMul::from_qtensor(proj).map_err(|e| format!("{proj_name}: {e}"))?;
    Ok(DynamicConv {
        proj,
        base,
        kernel,
        group,
    })
}

/// A selector codebook (`selector_predecessor` / `selector_successor`): one
/// row of `rank` values a word, kept as the file stores it in system memory
/// and read a row at a time.
struct Codebook {
    table: candle_core::quantized::QTensor,
    words: usize,
}

impl Codebook {
    /// `name` off the file into system memory: `[words, rank]`, its rows
    /// whole blocks of its type (llama.cpp reads them with `ggml_get_rows`).
    fn read(
        ct: &gguf_file::Content,
        file: &mut std::io::BufReader<std::fs::File>,
        name: &str,
        rank: usize,
    ) -> Result<Self, String> {
        let table = ct
            .tensor(file, name, &Device::Cpu)
            .map_err(|e| format!("{name}: {e}"))?;
        let (words, width) = table.shape().dims2().map_err(|e| format!("{name}: {e}"))?;
        if width != rank || !rank.is_multiple_of(table.dtype().block_size()) {
            return Err(format!(
                "{name} rows of {width} {:?}, the selector's rank is {rank}",
                table.dtype()
            ));
        }
        Ok(Self { table, words })
    }

    /// The row of `word`, as f32.
    fn row(&self, word: u32) -> Result<Vec<f32>, SwarmError> {
        let word = word as usize;
        if word >= self.words {
            return Err(SwarmError::Internal(format!(
                "block drafter: word {word} is past the selector's {} rows",
                self.words
            )));
        }
        // The one row (`QTensor::rows_on`): never the whole table copied out for
        // one word (#559).
        let row = self
            .table
            .rows_on(&[word], &Device::Cpu)
            .and_then(|t| t.dequantize(&Device::Cpu))
            .and_then(|t| t.flatten_all()?.to_vec1::<f32>())
            .map_err(SwarmError::internal)?;
        Ok(row)
    }
}

/// DFlash 2's selector: each guess chosen among its row's `top_k` likeliest
/// words by its own score plus the pair score after the guess before it.
struct Selector {
    /// `selector_hidden`: a guess's normed row → `rank` gates.
    hidden: QMatMul,
    predecessor: Codebook,
    successor: Codebook,
    top_k: usize,
}

impl Selector {
    /// The guesses after `anchor`, one a row of `ranked` (each row's
    /// likeliest words with their log-probabilities, `out` the rows' normed
    /// states that gate the pair score).
    fn pick(
        &self,
        anchor: u32,
        ranked: &[Vec<(u32, f32)>],
        out: &Tensor,
    ) -> Result<Vec<u32>, SwarmError> {
        // The walk chooses among a row's `top_k` likeliest words only, as
        // llama.cpp's lattice does, however long the rows it is handed.
        let trimmed: Vec<Vec<(u32, f32)>>;
        let ranked = if ranked.iter().any(|r| r.len() > self.top_k) {
            trimmed = ranked
                .iter()
                .map(|r| r[..r.len().min(self.top_k)].to_vec())
                .collect();
            &trimmed[..]
        } else {
            ranked
        };
        selector_walk(
            anchor,
            ranked,
            &self.gates_beside(out, || Ok(()))?.0,
            |w| self.predecessor.row(w),
            |w| self.successor.row(w),
        )
    }

    /// Each guess row's gates of the pair score, from the rows' normed states, and what
    /// `meanwhile` answers: work whose own answer is waited for while a card makes the gates, so
    /// the two are one wait.
    fn gates_beside<T>(
        &self,
        out: &Tensor,
        meanwhile: impl FnOnce() -> Result<T, SwarmError>,
    ) -> Result<(Vec<Vec<f32>>, T), SwarmError> {
        let err = |e| SwarmError::Internal(format!("block drafter selector gates: {e}"));
        let made = (self.hidden.forward(out))
            .and_then(|g| g.squeeze(0)?.to_dtype(DType::F32))
            .map_err(err)?;
        let answer = meanwhile()?;
        Ok((made.to_vec2().map_err(err)?, answer))
    }
}

/// [`selector_walk`]'s scores, for a tree: of a row's candidates, each one's share of the
/// likelihood after ANY word that may stand before it, not the walk's pick alone.
struct SharesAfter<'a> {
    ranked: &'a [Vec<(u32, f32)>],
    gates: &'a [Vec<f32>],
    /// The candidates' successor rows, read once for every word before them.
    successors: HashMap<u32, Vec<f32>>,
}

impl SharesAfter<'_> {
    fn of(
        &mut self,
        row: usize,
        before: u32,
        predecessor: impl Fn(u32) -> Result<Vec<f32>, SwarmError>,
        successor: impl Fn(u32) -> Result<Vec<f32>, SwarmError>,
    ) -> Result<Vec<(u32, f32)>, SwarmError> {
        let (Some(candidates), Some(gate)) = (self.ranked.get(row), self.gates.get(row)) else {
            return Ok(Vec::new());
        };
        let before = predecessor(before)?;
        let gated: Vec<f32> = before.iter().zip(gate).map(|(p, g)| p * g).collect();
        let mut scores = Vec::with_capacity(candidates.len());
        for &(word, unary) in candidates {
            let after = match self.successors.entry(word) {
                std::collections::hash_map::Entry::Occupied(held) => held.into_mut(),
                std::collections::hash_map::Entry::Vacant(room) => room.insert(successor(word)?),
            };
            let pair: f32 = after.iter().zip(&gated).map(|(a, b)| a * b).sum();
            scores.push(pair + unary);
        }
        let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let all: f32 = scores.iter().map(|s| (s - best).exp()).sum();
        let words = candidates.iter().map(|c| c.0);
        Ok(words
            .zip(scores.iter().map(|s| (s - best).exp() / all))
            .filter(|(_, share)| share.is_finite())
            .collect())
    }
}

/// llama.cpp's DFlash 2 walk (`common/speculative.cpp`, `is_dflash2`): at
/// each guess, the candidate whose score after the guess before it (the
/// anchor first) is the greatest — `unary[s] + Σ_r succ[cand_s][r] ·
/// pred[before][r] · gate[r]`, the first of equal maxima as
/// `std::max_element` keeps. Its `p_min` cut is off by default there and
/// not built here: how many guesses a round makes is the caller's.
/// A row's unary scores may be its log-probabilities instead of its logits:
/// the two differ by one figure a row, which moves no choice.
fn selector_walk(
    anchor: u32,
    ranked: &[Vec<(u32, f32)>],
    gates: &[Vec<f32>],
    predecessor: impl Fn(u32) -> Result<Vec<f32>, SwarmError>,
    successor: impl Fn(u32) -> Result<Vec<f32>, SwarmError>,
) -> Result<Vec<u32>, SwarmError> {
    if gates.len() != ranked.len() {
        return Err(SwarmError::Internal(format!(
            "block drafter selector: {} rows of gates for {} guesses",
            gates.len(),
            ranked.len()
        )));
    }
    let mut before = anchor;
    let mut picks = Vec::with_capacity(ranked.len());
    for (candidates, gate) in ranked.iter().zip(gates) {
        let gated: Vec<f32> = predecessor(before)?
            .iter()
            .zip(gate)
            .map(|(p, g)| p * g)
            .collect();
        let scores: Vec<f32> = candidates
            .iter()
            .map(|&(word, unary)| {
                successor(word)
                    .map(|s| s.iter().zip(&gated).map(|(a, b)| a * b).sum::<f32>() + unary)
            })
            .collect::<Result<_, _>>()?;
        let best = crate::inference::sampling::argmax(&scores) as usize;
        before = candidates.get(best).map(|c| c.0).ok_or_else(|| {
            SwarmError::Internal("block drafter selector: a guess with no candidates".into())
        })?;
        picks.push(before);
    }
    Ok(picks)
}

/// Each ranked row with the selector's pick moved first, the rest in their
/// rank order, cut to `k`: what [`BlockDrafter::draft_ranked`] answers for a
/// DFlash 2 drafter, so a row's first is the guess `draft` makes there and a
/// tree's trunk (`draft_tree::GrownTree::from_marginals`, `rows[d][0]`) is
/// the selector's chain. Measured 2026-11-22 before it: the prose trees'
/// trunks were each row's likeliest word, a chain the selector never chose.
fn with_picks_first(
    mut rows: Vec<Vec<(u32, f32)>>,
    picks: &[u32],
    k: usize,
) -> Vec<Vec<(u32, f32)>> {
    for (row, &pick) in rows.iter_mut().zip(picks) {
        if let Some(at) = row.iter().position(|w| w.0 == pick) {
            let word = row.remove(at);
            row.insert(0, word);
        }
        row.truncate(k);
    }
    rows
}

/// A loaded block drafter, attached to the whole model it guesses for.
pub(crate) struct BlockDrafter {
    fc: QMatMul,
    hidden_norm: RmsNorm,
    /// The norm a block's rows pass before the first layer, where the file brings one: a copy of
    /// its target's own (Inkling 2's `token_embd_norm`; llama.cpp `dflash.cpp`, `tok_norm`).
    block_norm: Option<RmsNorm>,
    layers: Vec<DrafterLayer>,
    norm: RmsNorm,
    /// The target layers (absolute) whose outputs make a context row, in the
    /// order `fc` reads them.
    target_layers: Vec<usize>,
    block_size: usize,
    mask_token: u32,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    /// The turns of positions `0..BLOCK_MOST_POSITIONS + block`; later ones are
    /// made as they come ([`Self::turns`]), from the two figures below.
    cos: Tensor,
    sin: Tensor,
    rope_base: f32,
    rope_scaling: super::rope::RopeScaling,
    rule: AttentionRule,
    reads: ReadsItsTarget,
    /// DFlash 2's selector; `None` for DFlash 1, whose guess is a row's
    /// likeliest word.
    selector: Option<Selector>,
    /// [`block_rows_seen`]: both ways, one way.
    seen: [Tensor; 2],
    device: Device,
    /// Weights and a full cache, charged when attached — the selector's
    /// codebooks included, though they sit in system memory whatever the
    /// device (an over-count of the card by their size, never an under-count).
    pub(crate) bytes: u64,
    /// Of [`Self::bytes`], one reply's cache at its longest.
    pub(crate) cache_bytes: u64,
    /// What its newest rounds wrote, for the next reply ([`Self::last_record`]).
    record: std::sync::Mutex<crate::inference::dsd_controller::Delivered>,
    /// How often its guesses held, for the next reply's trees ([`Self::last_chances`]).
    chances: std::sync::Mutex<crate::inference::guess_worth::TreeChances>,
}

/// One request's drafter cache: each layer's keys and values of the context
/// rows taken in. Its positions count from the first row taken in — RoPE is
/// relative and the mask reads only distances, so a drafter starting
/// mid-prompt attends as one started at 0 would over the same rows — and go on
/// counting where a layer has dropped its oldest ([`drafter_caches_slide`]).
#[derive(Default)]
pub(crate) struct BlockCache {
    kv: Vec<Option<LayerKv>>,
    /// Context rows taken in — the next block's first position.
    len: usize,
}

/// Where one forward's rows stand, and how the layers' caches take them: the
/// same for every layer of it.
struct Placed {
    /// The first row's position.
    base: usize,
    /// The turns (cos, sin) of every row of the forward.
    turns: (Tensor, Tensor),
    /// What the caches' first allocation covers.
    reserve: usize,
    /// [`drafter_caches_slide`], asked once a forward.
    slides: bool,
}

impl Placed {
    /// The newest positions `layer`'s cache keeps when it is full, if it slides.
    fn kept(&self, layer: &DrafterLayer) -> Option<usize> {
        self.slides.then(|| window_the_cache_keeps(layer.window))
    }
}

/// One reply's place in a forward that guesses for one reply or several
/// ([`BlockDrafter::draft_together`]).
pub(crate) struct Drafting<'a> {
    pub(crate) cache: &'a mut BlockCache,
    /// The reply's rows not taken in yet (`[1, n, hidden]`, from
    /// [`BlockDrafter::context_rows`]): this forward takes them in.
    pub(crate) context: Option<Tensor>,
    /// The reply's last word, not yet read by the target.
    pub(crate) anchor: u32,
    pub(crate) guesses: usize,
    pub(crate) kv_reserve: usize,
    pub(crate) for_the_owner: bool,
    pub(crate) over: super::GuessOver<'a>,
}

/// One reply's block among the blocks of a forward, laid end to end.
struct BlockInTheForward {
    /// Its rows among the blocks' rows.
    rows: Range<usize>,
    /// Its context rows and then its block, among the rows the keys and values
    /// are made of.
    read: Range<usize>,
    context: Option<Tensor>,
    at: Placed,
}

/// The blocks of one forward, end to end (#790), as a target's layers read
/// several requests' rows (`layers::RequestInStack`): a weight is read once for
/// all of them, and what one row reads of others — attention, a cache, a
/// convolution — is each reply's own.
struct Blocks {
    each: Vec<BlockInTheForward>,
    /// The turns of every row the keys are made of, and of the blocks' rows.
    key_turns: (Tensor, Tensor),
    query_turns: (Tensor, Tensor),
}

impl Blocks {
    fn of(each: Vec<BlockInTheForward>) -> candle_core::Result<Self> {
        let turns = |of: &dyn Fn(&BlockInTheForward, &Tensor) -> candle_core::Result<Tensor>| {
            let cos: Vec<Tensor> = each
                .iter()
                .map(|b| of(b, &b.at.turns.0))
                .collect::<Result<_, _>>()?;
            let sin: Vec<Tensor> = each
                .iter()
                .map(|b| of(b, &b.at.turns.1))
                .collect::<Result<_, _>>()?;
            candle_core::Result::Ok((Tensor::cat(&cos, 0)?, Tensor::cat(&sin, 0)?))
        };
        let key_turns = turns(&|_, t| Ok(t.clone()))?;
        let query_turns = turns(&|b, t| t.narrow(0, b.read.len() - b.rows.len(), b.rows.len()))?;
        Ok(Self {
            each,
            key_turns,
            query_turns,
        })
    }

    /// The rows keys and values are made of: each reply's context, then its
    /// block's rows out of `normed`.
    fn read(&self, normed: &Tensor) -> candle_core::Result<Tensor> {
        if self.each.iter().all(|b| b.context.is_none()) {
            return Ok(normed.clone());
        }
        let mut parts = Vec::with_capacity(2 * self.each.len());
        for b in &self.each {
            parts.extend(b.context.clone());
            parts.push(rows_of(normed, &b.rows)?);
        }
        Tensor::cat(&parts, 1)
    }

    /// `conv` over each block's own rows of `x`: a row's convolution reads the
    /// rows before it, never another reply's.
    fn convolved(
        &self,
        conv: &DynamicConv,
        x: &Tensor,
        coefficients: &Tensor,
        side: usize,
    ) -> candle_core::Result<Tensor> {
        let each: Vec<Tensor> = self
            .each
            .iter()
            .map(|b| {
                conv.apply(
                    &rows_of(x, &b.rows)?,
                    &rows_of(coefficients, &b.rows)?,
                    side,
                )
            })
            .collect::<Result<_, _>>()?;
        Tensor::cat(&each, 1)
    }
}

/// Positions `at` of heads (`[1, heads, positions, d]`), laid out as a cache or
/// a kernel reads them.
fn positions_of(heads: &Tensor, at: &Range<usize>) -> candle_core::Result<Tensor> {
    heads.narrow(2, at.start, at.len())?.contiguous()
}

/// Whether the replies of a shared pass have their guesses made in one forward
/// of the block drafter too. A/B `SWARMLLM_DRAFTS_IN_ONE_PASS=0`: each reply's
/// apart, as before 2026-12-28.
pub(crate) fn drafts_go_together() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_DRAFTS_IN_ONE_PASS").map_or(true, |v| v != "0"))
}

/// The additive mask of one layer's block rows, `rows` queries from position
/// `start` over the keys `0..start + rows` — `None` where every key is seen.
/// A row at `p` sees a key at `j` where (one-way) `j ≤ p`, and (windowed)
/// `|p − j| < window`: z-lab's `_attention_mask` with `query_position =
/// key_len − q_len + i` — a key AHEAD of the row (a both-ways block) is held
/// to the window too, which binds only where the block is longer than it.
pub(crate) fn block_mask(
    rows: usize,
    start: usize,
    one_way: bool,
    window: Option<usize>,
    device: &Device,
) -> candle_core::Result<Option<Tensor>> {
    let keys = start + rows;
    let window_binds = window.is_some_and(|w| start + rows > w);
    if !one_way && !window_binds {
        return Ok(None);
    }
    let mask: Vec<f32> = (0..rows)
        .flat_map(|i| {
            let p = start + i;
            (0..keys).map(move |j| {
                let seen = (!one_way || j <= p) && window.is_none_or(|w| p.abs_diff(j) < w);
                if seen {
                    0.0
                } else {
                    f32::NEG_INFINITY
                }
            })
        })
        .collect();
    Tensor::from_slice(&mask, (rows, keys), device).map(Some)
}

fn meta_u32(v: &gguf_file::Value) -> Option<u32> {
    v.to_u32()
        .ok()
        .or_else(|| v.to_i32().ok().and_then(|x| u32::try_from(x).ok()))
        .or_else(|| v.to_u64().ok().and_then(|x| u32::try_from(x).ok()))
}

/// Do two figures name the same value — one stored as an f32 in a file, the
/// other the f64 it was written from (Gemma 4 12B's √3840 is 61.9677353… in
/// f64, 61.967735 in the drafter's header)?
fn same_figure(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-5 * a.abs().max(b.abs()).max(1.0)
}

/// A drafter file's scales, as its header states them (`None`: not stated).
#[derive(Clone, Copy, Debug, Default)]
struct DrafterFigures {
    /// `dflash.embedding_scale`: what the block's table rows are multiplied by.
    embedding_scale: Option<f32>,
    /// `dflash.final_logit_softcapping`: the cap on the head's scores.
    final_softcap: Option<f32>,
    /// `dflash.logit_scale`.
    logit_scale: Option<f32>,
}

impl DrafterFigures {
    /// Why these figures cannot run beside a target whose lookup multiplies a
    /// row by `target_scale` ([`SplitModel::embedding_scale`]) and whose head
    /// caps at `target_cap` — `None` where they are the target's own, since
    /// the block goes through that lookup and that head. A scale not stated
    /// is the target's; a logit scale other than 1 is not built.
    fn refusal_beside(self, target_scale: f64, target_cap: Option<f32>) -> Option<String> {
        if let Some(v) = self.embedding_scale {
            if !same_figure(f64::from(v), target_scale) {
                return Some(format!(
                    "dflash.embedding_scale = {v}, the model's lookup scales by {target_scale}"
                ));
            }
        }
        if let Some(v) = self.final_softcap.filter(|&v| v != 0.0) {
            let own = target_cap.unwrap_or(0.0);
            if !same_figure(f64::from(v), f64::from(own)) {
                return Some(format!(
                    "dflash.final_logit_softcapping = {v}, the model's head caps at {own}"
                ));
            }
        }
        if let Some(v) = self.logit_scale.filter(|&v| v != 1.0) {
            return Some(format!("dflash.logit_scale = {v} is not built"));
        }
        None
    }
}

/// How a drafter reads the model it sits beside, where that model norms its
/// embeddings or scales its logits (Muse Glimmer): the bare table and the bare
/// head, as it was trained. A/B `SWARMLLM_DRAFTER_READS_MODELS=norm,scale`
/// (either; the scale where the whole head is read).
///
/// Prior art: transformers' `candidate_generator.py` goes past the target's
/// embedding norm for DFlash ("which should not be used"); z-lab's `model.py`
/// looks the block up in the target's weight and scales or caps the head's
/// scores only as the drafter's own config says, and Meta's names neither.
/// Bare scores matter past their order: a DFlash 2 selector adds its pair
/// score to them, and a tree is grown from their probabilities.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ReadsItsTarget {
    /// The block is the token table's own rows, not the first layer's input.
    bare_rows: bool,
    /// The guesses are the output head's own scores, before the model's scale
    /// and cap ([`SplitModel::logits_from`]).
    bare_scores: bool,
    /// The scores go to the selector before the model's soft cap, which the drafter was
    /// trained to put behind the pair score (Inkling 2's: `selector_softcap_after_correction`,
    /// llama.cpp `dflash2.cpp`). The cap keeps the order of what it levels, so the selector's
    /// choices need none at all.
    before_the_cap: bool,
}

impl ReadsItsTarget {
    fn beside(figures: &super::model::FamilyFigures) -> Self {
        let named = |arm: &str| {
            std::env::var("SWARMLLM_DRAFTER_READS_MODELS")
                .is_ok_and(|v| v.split(',').any(|v| v.trim() == arm))
        };
        Self {
            bare_rows: figures.embedding_norm.is_some() && !named("norm"),
            bare_scores: figures.logit_scale.is_some() && !named("scale"),
            before_the_cap: false,
        }
    }
}

/// The model's layers a drafter reads, off its file: `dflash.target_layers`
/// stores each as its id + 1 (llama.cpp reads that layer's INPUT, the output
/// of the id). `None` where the key is missing or names no layer.
fn target_layers_in(ct: &gguf_file::Content) -> Option<Vec<usize>> {
    ct.metadata
        .get("dflash.target_layers")?
        .to_vec()
        .ok()?
        .iter()
        .map(|v| meta_u32(v).and_then(|id| (id as usize).checked_sub(1)))
        .collect()
}

/// Does this DFlash 2 file cap its scores after the selector's correction? Two converters, two
/// names for it (llama.cpp's own and sglang's export); a mode nobody has named is refused.
fn caps_after_the_correction(ct: &gguf_file::Content) -> Result<bool, String> {
    let value = |key: &str| ct.metadata.get(&format!("dflash.selector_softcap_{key}"));
    let after = value("after_correction").is_some_and(|v| v.to_bool().unwrap_or(false));
    match value("mode")
        .and_then(|v| v.to_string().ok())
        .map(String::as_str)
    {
        None => Ok(after),
        Some("after_correction") => Ok(true),
        Some("before_correction") => Ok(false),
        Some(mode) => Err(format!(
            "dflash.selector_softcap_mode = {mode:?} is not built"
        )),
    }
}

/// Why the rows a drafter was trained on are not the ones it would be given
/// beside a target that carries several residual streams (`mixes_streams`,
/// Qwen4) or one. Of several the forward keeps what a layer's attention reads
/// (`SplitModel::keep_what_attention_reads`); a drafter of the streams' mean
/// (Qwen3.8 Flash Next's) is not built. The file says which it is in
/// `dflash.target_feature_tap`; Qwen4 35B-A3B's read the attention's input
/// "without saying so" (llama.cpp `conversion/qwen.py`, PR 33695), and files
/// converted before that name the model they were trained for.
fn tap_refusal(ct: &gguf_file::Content, mixes_streams: bool) -> Option<String> {
    let text = |key: &str| ct.metadata.get(key).and_then(|v| v.to_string().ok());
    let tap = text("dflash.target_feature_tap").map(String::as_str);
    let of_qwen4 = || {
        text("general.base_model.0.name").is_some_and(|name| {
            name.to_ascii_lowercase()
                .replace(['-', '_'], " ")
                .starts_with("qwen4 ")
        })
    };
    match (tap, mixes_streams) {
        (Some("attn_input"), true) | (None | Some("layer_input"), false) => None,
        (None, true) if of_qwen4() => None,
        (tap, _) => Some(format!(
            "dflash.target_feature_tap = {tap:?} is not built beside a model with {} \
             residual stream{}",
            if mixes_streams { "several" } else { "one" },
            if mixes_streams { "s" } else { "" },
        )),
    }
}

/// Why a drafter file cannot run as written when it carries tensors the
/// loader never read (`read`): the first by name, and how many more — `None`
/// where every one was read. "A GGUF tensor the loader ignores is a feature
/// silently missing" (`arch-inference.md`): llama.cpp's DFlash layer reads
/// optional post-norms, an output scale, per-layer `rope_freqs` and sinks that
/// no drafter here carries yet, and gpt-oss's carries attention biases.
fn unread_tensors<'a>(
    names: impl Iterator<Item = &'a String>,
    read: &std::collections::HashSet<String>,
) -> Option<String> {
    let mut unread: Vec<&String> = names.filter(|name| !read.contains(*name)).collect();
    unread.sort();
    let first = unread.first()?;
    Some(match unread.len() {
        1 => format!("tensor {first} is not built"),
        n => format!("tensor {first} and {} more are not built", n - 1),
    })
}

/// What a split's coordinator needs of the drafter beside its first segment
/// before it asks the segments for rows (#428 stage 3), read off the file's
/// header ([`plan_in`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BlockPlan {
    /// The model's layers whose outputs the drafter reads.
    pub target_layers: Vec<usize>,
    /// Its block: the next token and as many guesses less one.
    pub block_size: usize,
}

/// [`BlockPlan`] of the drafter in `dir` ([`BLOCK_DRAFTER_FILE`]); `None`
/// where there is none, it is switched off ([`block_drafter_on`]) or its
/// header does not name its layers. Whether the worker attached it is the
/// worker's answer, at the first draft.
pub(crate) fn plan_in(dir: &Path) -> Option<BlockPlan> {
    if !block_drafter_on() {
        return None;
    }
    plan_of(&dir.join(BLOCK_DRAFTER_FILE))
}

/// [`BlockPlan`] of the drafter at `path`, off the header this process keeps
/// (`HeaderCache`, checked against the file each time). Asked for every reply
/// of a split, and a drafter's file carries its model's whole word list: 60-80 ms
/// before the first word of each Gemma 4 26B reply (#811).
pub(super) fn plan_of(path: &Path) -> Option<BlockPlan> {
    let header = super::gguf_meta::HeaderCache::of_this_process()
        .read(path)
        .ok()?;
    let ct = &header.content_without_vocabulary;
    let target_layers = target_layers_in(ct).filter(|l| !l.is_empty())?;
    let block_size = ct
        .metadata
        .get("dflash.block_size")
        .and_then(meta_u32)
        .unwrap_or(16) as usize;
    Some(BlockPlan {
        target_layers,
        block_size,
    })
}

impl BlockDrafter {
    /// Where its weights and cache live: the target's device, or system
    /// memory beside a card/processor split (`drafter_home`).
    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    /// Load `path` for `target`, refusing a file it cannot run as written:
    /// not a `dflash` file, a part this loader does not build (a draft
    /// vocabulary, scaled logits, M-RoPE sections that are not plain, DFlash
    /// 2's convolutions without its selector), or one that does not fit the target (its
    /// width, its layers, its token table, an embedding scale or soft cap that
    /// is not the target's own — [`DrafterFigures`]). It runs on the
    /// target's own device — the card where the model's first layers are, as
    /// llama.cpp loads a DFlash drafter on the target's devices.
    pub(crate) fn load(
        path: &Path,
        target: &SplitModel,
        device: &Device,
    ) -> Result<Self, SwarmError> {
        let fail = |what: String| {
            SwarmError::Internal(format!("block drafter {}: {what}", path.display()))
        };
        // The block is embedded by the model's token table and read by its
        // head: a whole model, or a first segment beside the head's part
        // (`SplitModel::drafter_head`), whose other layers' rows its peers
        // send (#428 stage 3), or a split's last segment with the table on
        // disk beside it (`super::end_drafter`, #772).
        let head_here = target.output.is_some() || target.drafter_head.is_some();
        if (target.layer_start != 0 && !target.ends_a_split())
            || target.words_a_drafter_looks_up().is_none()
            || !head_here
        {
            return Err(fail(
                "the model's token table and output head are not both here".into(),
            ));
        }
        let file = std::fs::File::open(path).map_err(|e| fail(e.to_string()))?;
        let mut file = std::io::BufReader::new(file);
        let ct = gguf_file::Content::read(&mut file).map_err(|e| fail(e.to_string()))?;
        let md = |key: &str| ct.metadata.get(key);
        let arch = md("general.architecture")
            .and_then(|v| v.to_string().ok())
            .cloned()
            .unwrap_or_default();
        if arch != "dflash" {
            return Err(fail(format!("architecture {arch:?}, not \"dflash\"")));
        }
        let num = |key: &str| md(&format!("dflash.{key}")).and_then(meta_u32);
        let shape = DrafterShape::read(&ct).map_err(fail)?;
        let DrafterShape {
            hidden,
            n_layers,
            n_head,
            n_kv_head,
            head_dim,
            positions: _,
        } = shape;
        let block_size = num("block_size").unwrap_or(16) as usize;
        let eps = md("dflash.attention.layer_norm_rms_epsilon")
            .and_then(|v| v.to_f32().ok())
            .unwrap_or(1e-6) as f64;
        let theta = md("dflash.rope.freq_base")
            .and_then(|v| v.to_f32().ok())
            .unwrap_or(10_000.0);
        let mask_token = md("tokenizer.ggml.mask_token_id")
            .and_then(meta_u32)
            .ok_or_else(|| fail("no tokenizer.ggml.mask_token_id".into()))?;
        let target_layers = target_layers_in(&ct)
            .ok_or_else(|| fail("no dflash.target_layers, or one that is not a layer".into()))?;
        // What this loader does not build is refused by name, never skipped.
        // The block is embedded by the TARGET's lookup and read by its head
        // (`SplitModel::embed_ids`, `logits_from`), so a file's embedding
        // scale and final soft cap are built exactly where they are the
        // target's own: Gemma's √hidden (llama.cpp's converter writes it for
        // a Gemma target since PR #29802 — without it the drafter ran on
        // embeddings ~62× too small, 3.77 → 4.38 kept a block on Gemma 4
        // 26B-A4B) and its cap of 30. A file naming no scale is embedded as
        // its target embeds. Any other figure is refused.
        let figure = |key: &str| md(key).and_then(|v| v.to_f32().ok());
        let figures = DrafterFigures {
            embedding_scale: figure("dflash.embedding_scale"),
            final_softcap: figure("dflash.final_logit_softcapping"),
            logit_scale: figure("dflash.logit_scale"),
        };
        if let Some(why) =
            figures.refusal_beside(target.embedding_scale(), target.final_logit_softcap)
        {
            return Err(fail(why));
        }
        let mut reads = ReadsItsTarget::beside(&target.figures);
        reads.before_the_cap = caps_after_the_correction(&ct).map_err(fail)?;
        if reads.bare_scores && figures.final_softcap.is_some_and(|v| v != 0.0) {
            return Err(fail("a soft cap over bare scores is not built".into()));
        }
        if let Some(sections) = md("dflash.rope.dimension_sections").and_then(|v| v.to_vec().ok()) {
            let s: Vec<u32> = sections.iter().filter_map(meta_u32).collect();
            if s.first().copied() != Some((head_dim / 2) as u32)
                || s.iter().skip(1).any(|&x| x != 0)
            {
                return Err(fail(format!("rope sections {s:?} are not plain")));
            }
        }
        if let Some(why) = rope_scaling_refusal(&ct) {
            return Err(fail(why));
        }
        // DFlash 2: convolutions in every layer and a selector, read only
        // together, as llama.cpp reads them (`selector_hidden.weight` names
        // the file DFlash 2, its keys required).
        let dflash2 = ct.tensor_infos.contains_key("selector_hidden.weight");
        let dflash2_shape = if dflash2 {
            let need = |key: &str| {
                num(key)
                    .map(|v| v as usize)
                    .filter(|&v| v > 0)
                    .ok_or_else(|| fail(format!("DFlash 2 without dflash.{key}")))
            };
            let (kernel, group) = (need("conv_kernel_size")?, need("conv_group_size")?);
            let (rank, top_k) = (need("selector_rank")?, need("selector_top_k")?);
            if !hidden.is_multiple_of(group) {
                return Err(fail(format!(
                    "convolution groups of {group} in a width of {hidden}"
                )));
            }
            Some((kernel, group, rank, top_k))
        } else {
            if let Some(name) = ct
                .tensor_infos
                .keys()
                .find(|name| name.contains("conv_") || name.contains("selector"))
            {
                return Err(fail(format!(
                    "tensor {name} without selector_hidden.weight is not built"
                )));
            }
            None
        };
        if let Some(name) = ct.tensor_infos.keys().find(|name| {
            [
                "d2t",
                "markov",
                "conf_proj",
                "hc_",
                "attn_sinks",
                "_exps",
                "attn_q_a",
                "attn_kv",
            ]
            .iter()
            .any(|part| name.contains(part))
        }) {
            return Err(fail(format!("tensor {name} is not built")));
        }
        if hidden != target.hidden_dim {
            return Err(fail(format!(
                "width {hidden}, the model's is {}",
                target.hidden_dim
            )));
        }
        if let Some(why) = tap_refusal(&ct, target.mixes_streams()) {
            return Err(fail(why));
        }
        // Of a model with several streams, a row is what the NEXT layer reads.
        let past = usize::from(target.mixes_streams());
        if target_layers.is_empty()
            || target_layers
                .iter()
                .any(|&l| l + past >= target.total_layers.max(target.layers_as_run().end))
        {
            return Err(fail(format!(
                "target layers {target_layers:?} of a {}-layer model",
                target.total_layers
            )));
        }
        if target
            .words_a_drafter_looks_up()
            .is_none_or(|rows| mask_token as usize >= rows)
        {
            return Err(fail(format!(
                "mask token {mask_token} is past the token table"
            )));
        }
        if block_size < 2 || n_head == 0 || n_kv_head == 0 || !n_head.is_multiple_of(n_kv_head) {
            return Err(fail(format!(
                "block {block_size}, heads {n_head}/{n_kv_head}"
            )));
        }
        let windows = windows_in(&ct, n_layers);
        let rule = attention_rule(md("dflash.attention.causal").and_then(|v| v.to_bool().ok()));

        // The model's device, or system memory beside a card that has no
        // room for it ([`drafter_home`]).
        let device = device.clone();
        let shape_on_a_card = device.is_cuda();
        // What it is charged: the one figure the rule before the load weighed.
        let bytes = charged(&ct, &shape, device.is_cuda());
        // The selector's codebooks stay in system memory: the walk reads a
        // few rows of them on the host. Every candidate is a word of the
        // model's head, so each must have a row.
        let codebooks = match dflash2_shape {
            Some((_, _, rank, _)) => {
                let predecessor =
                    Codebook::read(&ct, &mut file, "selector_predecessor.weight", rank)
                        .map_err(fail)?;
                let successor = Codebook::read(&ct, &mut file, "selector_successor.weight", rank)
                    .map_err(fail)?;
                let words = target.words_a_drafter_may_guess()?;
                if predecessor.words < words || successor.words < words {
                    return Err(fail(format!(
                        "selector codebooks of {} and {} words, the model's head has {words}",
                        predecessor.words, successor.words
                    )));
                }
                Some((predecessor, successor))
            }
            None => None,
        };
        // Every tensor read is named here, so one the file carries and this
        // loader never reads is refused below, never skipped: until 2026-12-02
        // gpt-oss's drafter would have loaded without its attention biases
        // and guessed from the wrong arithmetic, saying nothing.
        let mut read: std::collections::HashSet<String> = if codebooks.is_some() {
            ["selector_predecessor.weight", "selector_successor.weight"]
                .into_iter()
                .map(String::from)
                .collect()
        } else {
            Default::default()
        };
        let mut tensor = |name: String| {
            if !ct.tensor_infos.contains_key(&name) {
                return Err(fail(format!("no {name}")));
            }
            let t = ct
                .tensor(&mut file, &name, &device)
                .map_err(|e| fail(format!("{name}: {e}")));
            read.insert(name);
            t
        };
        let has = |name: &str| ct.tensor_infos.contains_key(name);
        let mm = |t: candle_core::quantized::QTensor| {
            QMatMul::from_qtensor(t).map_err(SwarmError::internal)
        };
        let norm = |t: candle_core::quantized::QTensor| {
            RmsNorm::from_qtensor(t, eps).map_err(SwarmError::internal)
        };
        let fc_weight = tensor("fc.weight".into())?;
        let fc_in = fc_weight.shape().dims().get(1).copied().unwrap_or(0);
        if fc_in != target_layers.len() * hidden {
            return Err(fail(format!(
                "fc reads {fc_in} values, {} layers of {hidden} are {}",
                target_layers.len(),
                target_layers.len() * hidden
            )));
        }
        let fc = mm(fc_weight)?;
        let hidden_norm = norm(tensor("enc.output_norm.weight".into())?)?;
        let out_norm = norm(tensor("output_norm.weight".into())?)?;
        let block_norm = has("token_embd_norm.weight")
            .then(|| norm(tensor("token_embd_norm.weight".into())?))
            .transpose()?;
        let mut layers = Vec::with_capacity(n_layers);
        for (l, &window) in windows.iter().enumerate() {
            let p = |what: &str| format!("blk.{l}.{what}.weight");
            let (attn_conv, ffn_conv) = match dflash2_shape {
                Some((kernel, group, _, _)) => (
                    Some(
                        dynamic_conv(&mut tensor, l, "attn", (kernel, group), hidden, &device)
                            .map_err(fail)?,
                    ),
                    Some(
                        dynamic_conv(&mut tensor, l, "ffn", (kernel, group), hidden, &device)
                            .map_err(fail)?,
                    ),
                ),
                None => (None, None),
            };
            let biases = attention_biases(
                has,
                &mut tensor,
                l,
                [
                    n_head * head_dim,
                    n_kv_head * head_dim,
                    n_kv_head * head_dim,
                    hidden,
                ],
                &device,
            )
            .map_err(fail)?;
            let layer = DrafterLayer {
                attn_norm: norm(tensor(p("attn_norm"))?)?,
                wq: mm(tensor(p("attn_q"))?)?,
                wk: mm(tensor(p("attn_k"))?)?,
                wv: mm(tensor(p("attn_v"))?)?,
                wo: mm(tensor(p("attn_output"))?)?,
                q_norm: norm(tensor(p("attn_q_norm"))?)?,
                k_norm: norm(tensor(p("attn_k_norm"))?)?,
                ffn_norm: norm(tensor(p("ffn_norm"))?)?,
                gate: mm(tensor(p("ffn_gate"))?)?,
                up: mm(tensor(p("ffn_up"))?)?,
                down: mm(tensor(p("ffn_down"))?)?,
                biases,
                attn_conv,
                ffn_conv,
                window,
                one_way: match rule {
                    AttentionRule::BothWays => false,
                    AttentionRule::SlidingOneWay => window.is_some(),
                    AttentionRule::OneWay => true,
                },
            };
            let layer = layer.joined_on_a_card(&device);
            layers.push(layer.map_err(|e| fail(format!("layer {l}: {e}")))?);
        }
        // What the joins held beside the weights goes back before the next thing asks for room.
        crate::inference::cuda_pool::trim(&device);
        // Its positions turn as the file says, read as a model's are
        // (`rope::LayerRope`, its `dflash.rope.scaling.*` keys): gpt-oss's
        // drafter turns by its target's YaRN (a factor of 32 over 4,096
        // positions, z-lab's `rope_scaling`), every other drafter here names no
        // scaling and keeps the plain tables bit for bit. llama.cpp's
        // `dflash.cpp` turns it the same way (`ggml_rope_ext` with the file's
        // YaRN figures); z-lab's config says `truncate: false`, which rounds
        // the ramp's ends a fraction of a pair differently from llama.cpp's
        // `ggml_rope_yarn_corr_dims`, whose rounding the target's own layers
        // take here too.
        let scaling = super::rope::LayerRope::read(&ct, theta).scaling;
        let (cos, sin) = super::rope::tables_for(
            head_dim,
            theta,
            &scaling,
            None,
            0..BLOCK_MOST_POSITIONS + block_size,
            &device,
        )
        .map_err(|e| fail(format!("rope tables: {e}")))?;
        let selector = match (dflash2_shape, codebooks) {
            (Some((_, _, rank, top_k)), Some((predecessor, successor))) => {
                let gates = tensor("selector_hidden.weight".into())?;
                if gates.shape().dims() != [rank, hidden] {
                    return Err(fail(format!(
                        "selector_hidden.weight is {:?}, not [{rank}, {hidden}]",
                        gates.shape().dims()
                    )));
                }
                Some(Selector {
                    hidden: mm(gates)?,
                    predecessor,
                    successor,
                    top_k,
                })
            }
            _ => None,
        };
        if let Some(why) = unread_tensors(ct.tensor_infos.keys(), &read) {
            return Err(fail(why));
        }
        let seen =
            block_rows_seen(&device).map_err(|e| fail(format!("the block's own rows: {e}")))?;
        Ok(Self {
            fc,
            hidden_norm,
            block_norm,
            layers,
            norm: out_norm,
            target_layers,
            block_size,
            mask_token,
            n_head,
            n_kv_head,
            head_dim,
            cos,
            sin,
            rope_base: theta,
            rope_scaling: scaling,
            rule,
            reads,
            selector,
            seen,
            device,
            bytes,
            cache_bytes: shape.cache_at_longest(shape_on_a_card),
            record: Default::default(),
            chances: Default::default(),
        })
    }

    /// A drafter with no layers reading `target_layers` of a `hidden`-wide
    /// model on the processor — for tests that ask where one sits, never
    /// what it guesses.
    #[cfg(test)]
    pub(crate) fn placeholder(hidden: usize, target_layers: Vec<usize>) -> Self {
        let quantized = |rows: usize, cols: usize| {
            let w = Tensor::zeros((rows, cols), candle_core::DType::F32, &Device::Cpu).unwrap();
            let q = candle_core::quantized::QTensor::quantize(
                &w,
                candle_core::quantized::GgmlDType::F32,
            )
            .unwrap();
            QMatMul::from_qtensor(q).unwrap()
        };
        let norm = || {
            let w = Tensor::ones((hidden,), candle_core::DType::F32, &Device::Cpu).unwrap();
            let q = candle_core::quantized::QTensor::quantize(
                &w,
                candle_core::quantized::GgmlDType::F32,
            )
            .unwrap();
            RmsNorm::from_qtensor(q, 1e-6).unwrap()
        };
        let empty = Tensor::zeros((1, 1), candle_core::DType::F32, &Device::Cpu).unwrap();
        Self {
            fc: quantized(hidden, target_layers.len() * hidden),
            hidden_norm: norm(),
            block_norm: None,
            layers: Vec::new(),
            norm: norm(),
            target_layers,
            block_size: 16,
            mask_token: 0,
            n_head: 1,
            n_kv_head: 1,
            head_dim: hidden,
            cos: empty.clone(),
            sin: empty,
            rope_base: 10_000.0,
            rope_scaling: super::rope::RopeScaling::NONE,
            rule: AttentionRule::BothWays,
            reads: ReadsItsTarget::default(),
            selector: None,
            seen: block_rows_seen(&Device::Cpu).unwrap(),
            device: Device::Cpu,
            bytes: 0,
            cache_bytes: 0,
            record: Default::default(),
            chances: Default::default(),
        }
    }

    /// The target layers (absolute) a forward keeps for the drafter.
    pub(crate) fn target_layers(&self) -> &[usize] {
        &self.target_layers
    }

    /// The block the drafter was trained on: the most guesses a draft makes
    /// is one less.
    pub(crate) fn block_size(&self) -> usize {
        self.block_size
    }

    /// The newest of a prompt's rows this drafter starts from
    /// ([`prompt_rows`]).
    pub(crate) fn prompt_rows(&self) -> usize {
        prompt_rows(self.device.is_cpu())
    }

    /// What its newest rounds wrote, which a reply starts from: on the processor
    /// alone, and worth one round. Tried afresh by every reply, a drafter that
    /// loses to plain steps there cost each reply a dozen dear rounds (Qwen3.8
    /// 27B beside an 8 GB card, drafter in system memory: 12 words a second
    /// against 15-16 without it, 2027-01-01). Not on a card: there a round is
    /// cheap, and one reply's all-or-nothing rounds say little of the next.
    pub(crate) fn last_record(&self) -> crate::inference::dsd_controller::Delivered {
        if !self.device.is_cpu() || !a_drafters_record_is_carried() {
            return Default::default();
        }
        self.record
            .lock()
            .map(|r| r.worth_one_round())
            .unwrap_or_default()
    }

    /// How often its guesses held in the last reply, by the shares it gave them.
    pub(crate) fn last_chances(&self) -> crate::inference::guess_worth::TreeChances {
        (self.chances.lock()).map_or_else(|_| Default::default(), |c| c.for_the_next_reply())
    }

    /// A reply's trees so far ([`Self::last_chances`]).
    pub(crate) fn keep_the_chances(&self, held: &crate::inference::guess_worth::TreeChances) {
        if let Ok(mut chances) = self.chances.lock() {
            chances.clone_from(held);
        }
    }

    /// A reply's rounds so far ([`Self::last_record`]).
    pub(crate) fn keep_the_record(&self, wrote: &crate::inference::dsd_controller::Delivered) {
        if let Ok(mut record) = self.record.lock() {
            *record = wrote.clone();
        }
    }

    /// Context rows (`[1, n, hidden]`) from the target's kept outputs — one
    /// `[1, n, hidden]` per [`Self::target_layers`] entry, in that order. A
    /// prompt's on the cores the prompt itself is read on
    /// (`cpu_pools::in_phase_pool`): the first weight is the larger half of
    /// taking a row in, and read half the cores' worth of the owner's.
    pub(crate) fn context_rows(
        &self,
        kept: &[Tensor],
        for_the_owner: bool,
    ) -> Result<Tensor, SwarmError> {
        let rows = kept.first().map_or(0, |t| t.dim(1).unwrap_or(0));
        let on_the_processor = usize::from(self.device.is_cpu() && rows > 1);
        crate::inference::cpu_pools::in_phase_pool(
            rows.max(2),
            on_the_processor,
            for_the_owner,
            false,
            || self.normed(&self.fused(kept)?),
        )
    }

    /// The target's kept outputs through the drafter's first weight, which has
    /// no bias: the sum over the layers of what each adds, so the layers one
    /// computer runs and the layers another runs may be fused apart (zeros for
    /// the other's) and added.
    pub(crate) fn fused(&self, kept: &[Tensor]) -> Result<Tensor, SwarmError> {
        let err = |what: &'static str| {
            move |e: candle_core::Error| SwarmError::Internal(format!("block drafter {what}: {e}"))
        };
        let on: Vec<Tensor> = kept
            .iter()
            .map(|t| {
                t.to_device(&self.device)
                    .and_then(|t| t.to_dtype(DType::F32))
            })
            .collect::<Result<_, _>>()
            .map_err(err("context to its device"))?;
        let joined = Tensor::cat(&on, 2).map_err(err("context rows"))?;
        self.fc.forward(&joined).map_err(err("fc"))
    }

    /// Fused rows ([`Self::fused`]) as the drafter's layers read them.
    pub(crate) fn normed(&self, fused: &Tensor) -> Result<Tensor, SwarmError> {
        self.hidden_norm
            .forward(fused)
            .map_err(|e| SwarmError::Internal(format!("block drafter hidden norm: {e}")))
    }

    /// One layer over the blocks' rows `x` (`[1, rows, hidden]`), each reply's
    /// context rows taken in at its own cache's next positions. Its sums are
    /// left to the norms that read them, one launch on a card.
    fn layer_forward<'a>(
        &self,
        layer: &DrafterLayer,
        x: Residual,
        blocks: &Blocks,
        caches: impl Iterator<Item = &'a mut Option<LayerKv>>,
    ) -> candle_core::Result<Residual> {
        let (h, d) = (self.n_head, self.head_dim);
        let (x, normed) = x.add_norm(&layer.attn_norm)?;
        // DFlash 2: the block's normed rows are convolved before their
        // queries, keys and values; the coefficients, projected from the
        // rows before it, serve the output's convolution too.
        let (normed, attn_coefficients) = match &layer.attn_conv {
            Some(conv) => {
                let c = conv.coefficients(&normed)?;
                (blocks.convolved(conv, &normed, &c, 0)?, Some(c))
            }
            None => (normed, None),
        };
        // The context rows feed keys and values unnormed by this layer.
        let (_, k, v) = self.keys_and_values(layer, &blocks.read(&normed)?, &blocks.key_turns)?;
        let q = self.heads_of(
            layer.wq.forward(&normed)?,
            layer.biases.q.as_ref(),
            Some((&layer.q_norm, &blocks.query_turns)),
            h,
        )?;
        let mut attended = Vec::with_capacity(blocks.each.len());
        for (b, kv) in blocks.each.iter().zip(caches) {
            let rows = b.rows.len();
            let (k_all, v_all) = crate::inference::layers::append_to_cache(
                kv,
                &positions_of(&k, &b.read)?,
                &positions_of(&v, &b.read)?,
                b.at.base,
                self.keeps(),
                BLOCK_MOST_POSITIONS,
                b.at.reserve,
                b.at.kept(layer),
            )?;
            let y = self.attended(layer, &positions_of(&q, &b.rows)?, &k_all, &v_all)?;
            attended.push(y.transpose(1, 2)?.reshape((1, rows, h * d))?);
        }
        let y = Tensor::cat(&attended, 1)?;
        let y = plus_bias(layer.wo.forward(&y)?, layer.biases.o.as_ref())?;
        let y = match (&layer.attn_conv, &attn_coefficients) {
            (Some(conv), Some(c)) => blocks.convolved(conv, &y, c, 1)?,
            _ => y,
        };
        let (x, normed) = Residual::pending(y, x).add_norm(&layer.ffn_norm)?;
        let (normed, ffn_coefficients) = match &layer.ffn_conv {
            Some(conv) => {
                let c = conv.coefficients(&normed)?;
                (blocks.convolved(conv, &normed, &c, 0)?, Some(c))
            }
            None => (normed, None),
        };
        let gated = QMatMul::forward_shared(&normed, &[&layer.gate, &layer.up])?;
        let ff = crate::inference::fast_math::silu_mul(&gated[0], &gated[1])?;
        let ff = layer.down.forward(&ff)?;
        let ff = match (&layer.ffn_conv, &ffn_coefficients) {
            (Some(conv), Some(c)) => blocks.convolved(conv, &ff, c, 1)?,
            _ => ff,
        };
        Ok(Residual::pending(ff, x))
    }

    /// How a layer's keys and values are kept: in halves where the card's tree kernel, which
    /// reads them in place, answers a block's attention ([`Self::attended`]).
    fn keeps(&self) -> KvStorage {
        cache_kept_in(
            self.device.is_cuda(),
            (self.n_head, self.n_kv_head, self.head_dim),
        )
    }

    /// One reply's block rows `q` over `layer`'s keys and values, the block's own the last of
    /// them: `[1, heads, rows, head_dim]`.
    ///
    /// On a card the tree kernel reads it, as it reads a tree's rows (one launch or two, over
    /// the half cache where it lies), where the matmuls around a mask were eight and the mask
    /// was sent over for every layer. A window the cache has outgrown is cut once for the whole
    /// block there, at its last row's: the first of 16 rows reads 15 positions fewer, of the
    /// 2,048 or 4,096 behind it.
    fn attended(
        &self,
        layer: &DrafterLayer,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
    ) -> candle_core::Result<Tensor> {
        let (rows, held) = (q.dim(2)?, k.dim(2)?);
        // The mask reads distances alone, so it counts from the oldest key held.
        let start = held - rows;
        let past = layer.window.map_or(0, |w| held.saturating_sub(w));
        let cut_for_all = past == 0 || layer.window.is_some_and(|w| w >= 32 * rows);
        let halves = k.dtype() == DType::F16;
        if halves && rows <= MOST_BLOCK_ROWS_SEEN && cut_for_all {
            let of = held - past;
            let y = crate::inference::decode_attn::gqa_tree_attention_cuda(
                q,
                &k.narrow(2, past, of)?,
                &v.narrow(2, past, of)?,
                &self.seen[usize::from(layer.one_way)].narrow(0, 0, rows)?,
                start - past,
                1.0 / (self.head_dim as f32).sqrt(),
                None,
            )?;
            if let Some(y) = y {
                return Ok(y);
            }
        }
        let mask = block_mask(rows, start, layer.one_way, layer.window, &self.device)?;
        let f32s = |t: &Tensor| t.to_dtype(DType::F32);
        let widened = halves.then(|| Ok::<_, candle_core::Error>((f32s(k)?, f32s(v)?)));
        let widened = widened.transpose()?;
        let (k, v) = widened.as_ref().map_or((k, v), |(k, v)| (k, v));
        crate::inference::layers::matmul_attention(
            q,
            k,
            v,
            mask.as_ref(),
            self.head_dim,
            self.n_head,
            self.n_kv_head,
            None,
            None,
        )
    }

    /// A projection's rows `lin` (`[1, n, heads · head_dim]`), with its bias, as heads first
    /// `[1, heads, n, head_dim]`: each head normed and turned to its position where `turned`
    /// says by what. One launch on a card (`heads_first::on_the_card`, the models' own layers').
    fn heads_of(
        &self,
        lin: Tensor,
        bias: Option<&Tensor>,
        turned: Option<(&RmsNorm, &(Tensor, Tensor))>,
        heads: usize,
    ) -> candle_core::Result<Tensor> {
        let d = self.head_dim;
        #[cfg(feature = "candle-cuda")]
        if drafter_kernels_on() {
            use crate::inference::heads_first::{on_the_card, Rotation};
            let norm = turned.map(|(norm, _)| norm.as_head_norm());
            let rotation = turned.map(|(_, (cos, sin))| Rotation {
                cos,
                sin,
                rope_dim: d,
                contiguous_halves: true,
            });
            if let Some(made) = on_the_card(&lin, bias, norm, rotation, heads, d)? {
                #[cfg(test)]
                HEADS_ON_THE_CARD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(made);
            }
        }
        let rows = plus_bias(lin, bias)?;
        let rows = rows.reshape((1, rows.dim(1)?, heads, d))?;
        let Some((norm, (cos, sin))) = turned else {
            return rows.transpose(1, 2)?.contiguous();
        };
        let rows = norm.forward(&rows)?.transpose(1, 2)?.contiguous()?;
        self.rope(&rows, cos, sin)
    }

    /// Take in `context` alone (`[1, n, hidden]`) — a long catch-up's earlier
    /// pieces: each layer's keys and values of those rows, no block. A
    /// context row's keys depend on nothing else, so they are the ones a
    /// draft would have made of them.
    pub(crate) fn take_in(
        &self,
        cache: &mut BlockCache,
        context: &Tensor,
        kv_reserve: usize,
        for_the_owner: bool,
    ) -> Result<(), SwarmError> {
        let err = |what: &'static str| {
            move |e: candle_core::Error| SwarmError::Internal(format!("block drafter {what}: {e}"))
        };
        let n = context.dim(1).map_err(err("context"))?;
        if drafter_cache_ends_at().is_some_and(|most| cache.len + n > most) {
            return Err(SwarmError::Internal(format!(
                "block drafter: its cache would pass {BLOCK_MOST_POSITIONS} positions"
            )));
        }
        if cache.kv.len() != self.layers.len() {
            cache.kv.resize_with(self.layers.len(), || None);
        }
        let ctx = context.to_device(&self.device).map_err(err("context"))?;
        let at = self
            .placed(cache.len, n, kv_reserve)
            .map_err(err("turns"))?;
        crate::inference::cpu_pools::in_phase_pool(n, 1, for_the_owner, false, || {
            for (layer, kv) in self.layers.iter().zip(cache.kv.iter_mut()) {
                let (_, k, v) = self.keys_and_values(layer, &ctx, &at.turns)?;
                crate::inference::layers::append_to_cache(
                    kv,
                    &k,
                    &v,
                    at.base,
                    self.keeps(),
                    BLOCK_MOST_POSITIONS,
                    at.reserve,
                    at.kept(layer),
                )?;
            }
            Ok::<_, candle_core::Error>(())
        })
        .map_err(err("take in"))?;
        cache.len += n;
        Ok(())
    }

    /// A forward of `n` rows from position `base` on.
    fn placed(&self, base: usize, n: usize, reserve: usize) -> candle_core::Result<Placed> {
        Ok(Placed {
            base,
            turns: self.turns(base, n)?,
            reserve,
            slides: drafter_caches_slide(),
        })
    }

    /// The cos and sin of positions `at..at + n`: the table's rows, or made
    /// here by the same builder where a long reply has passed its end.
    fn turns(&self, at: usize, n: usize) -> candle_core::Result<(Tensor, Tensor)> {
        if at + n <= self.cos.dim(0)? {
            return Ok((self.cos.narrow(0, at, n)?, self.sin.narrow(0, at, n)?));
        }
        super::rope::tables_for(
            self.head_dim,
            self.rope_base,
            &self.rope_scaling,
            None,
            at..at + n,
            &self.device,
        )
    }

    /// `rows` (`[1, n, hidden]`, their positions' `turns`) as one layer's keys
    /// and values, heads first and turned: `(n, k, v)`.
    fn keys_and_values(
        &self,
        layer: &DrafterLayer,
        rows: &Tensor,
        turns: &(Tensor, Tensor),
    ) -> candle_core::Result<(usize, Tensor, Tensor)> {
        let heads = self.n_kv_head;
        let mut made = QMatMul::forward_shared(rows, &[&layer.wk, &layer.wv])?.into_iter();
        let (Some(k), Some(v)) = (made.next(), made.next()) else {
            candle_core::bail!("keys and values were not both made")
        };
        let turned = Some((&layer.k_norm, turns));
        let k = self.heads_of(k, layer.biases.k.as_ref(), turned, heads)?;
        let v = self.heads_of(v, layer.biases.v.as_ref(), None, heads)?;
        Ok((rows.dim(1)?, k, v))
    }

    /// NEOX RoPE over every channel of `t` (`[1, heads, n, d]`) by its `n`
    /// positions' turns.
    fn rope(&self, t: &Tensor, cos: &Tensor, sin: &Tensor) -> candle_core::Result<Tensor> {
        crate::inference::layers::rope_over_heads(t, cos, sin, self.head_dim, true)
    }

    /// Take in `context` (`[1, n, hidden]`, from [`Self::context_rows`]) at
    /// the cache's next positions, then guess `guesses` tokens after `anchor`
    /// — the last token, not yet read by the target — in one forward of the
    /// block `[anchor, mask × guesses]`. The block's own keys are cut from
    /// the cache after; the context rows stay. The target's table embeds the
    /// block and its head reads the rows OUTSIDE the drafter's forward, so
    /// no closure here holds the target (a card build's `SplitModel` is not
    /// `Sync`, gotcha #912).
    ///
    /// One paced step (`inference::pace`, #440 step 4): a draft is a forward of
    /// its own, beside the target's.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft(
        &self,
        target: &SplitModel,
        cache: &mut BlockCache,
        context: Option<&Tensor>,
        anchor: u32,
        guesses: usize,
        kv_reserve: usize,
        for_the_owner: bool,
        over: super::GuessOver<'_>,
    ) -> Result<Vec<u32>, SwarmError> {
        let one = Drafting {
            cache,
            context: context.cloned(),
            anchor,
            guesses,
            kv_reserve,
            for_the_owner,
            over,
        };
        self.draft_together(target, vec![one])
            .pop()
            .unwrap_or_else(|| Ok(Vec::new()))
    }

    /// [`Self::draft`]'s forward, its guesses as a TREE for one check
    /// ([`crate::inference::draft_tree::BlockTree::grown`]): up to `most` of them by `chances`,
    /// and as many of those as `how_many` says. A DFlash 2 drafter's shares are its selector's,
    /// after the word that stands before each in the tree; another's are its rows' own.
    pub(crate) fn grow(
        &self,
        target: &SplitModel,
        mut reply: Drafting<'_>,
        most: usize,
        chances: &crate::inference::guess_worth::TreeChances,
        how_many: impl FnOnce(&[f64]) -> usize,
    ) -> Result<crate::inference::draft_tree::BlockTree, SwarmError> {
        use crate::inference::draft_tree::{BlockTree, MARGINAL_WORDS};
        reply.guesses = reply.guesses.min(self.block_size - 1);
        if reply.guesses == 0 {
            return Ok(BlockTree::default());
        }
        self.room_for(&reply)?;
        let (anchor, over) = (reply.anchor, reply.over);
        let rows = rows_read(reply.context.as_ref(), reply.guesses);
        self.paced(rows, || {
            let out = self.rows_of_each(target, &mut [reply])?;
            match self.selector.as_ref().filter(|_| dflash2_selector_on()) {
                Some(selector) => {
                    let (gates, ranked) = selector
                        .gates_beside(&out, || self.ranked(target, &out, over, selector.top_k))?;
                    let mut shares = SharesAfter {
                        ranked: &ranked,
                        gates: &gates,
                        successors: HashMap::new(),
                    };
                    let after = |row: usize, before: u32| {
                        shares.of(
                            row,
                            before,
                            |w| selector.predecessor.row(w),
                            |w| selector.successor.row(w),
                        )
                    };
                    BlockTree::grown(anchor, most, chances, after, how_many)
                }
                None => {
                    let ranked = self.ranked(target, &out, over, MARGINAL_WORDS)?;
                    let after = |row: usize, _: u32| {
                        let words = ranked.get(row).map_or(&[][..], Vec::as_slice);
                        Ok(words
                            .iter()
                            .map(|&(word, logp)| (word, logp.exp()))
                            .collect())
                    };
                    BlockTree::grown(anchor, most, chances, after, how_many)
                }
            }
        })
    }

    /// [`Self::draft`] for several replies in ONE forward, its weights and the
    /// output head read once for all of them (#790); each reply's guesses, in
    /// the order asked. One whose cache is full is refused alone; a forward
    /// that fails is every reply's failure.
    ///
    /// Prior art: llama.cpp's DFlash drafter lays every drafting sequence's
    /// noise block in one batch and decodes once
    /// (`common_speculative_impl_draft_dflash::draft`). It has taken each
    /// sequence's context in before; here a reply's unread context rows are in
    /// the same forward.
    pub(crate) fn draft_together(
        &self,
        target: &SplitModel,
        replies: Vec<Drafting<'_>>,
    ) -> Vec<Result<Vec<u32>, SwarmError>> {
        let mut answers = Vec::with_capacity(replies.len());
        let mut drafting = Vec::with_capacity(replies.len());
        let mut places = Vec::with_capacity(replies.len());
        for (place, mut reply) in replies.into_iter().enumerate() {
            reply.guesses = reply.guesses.min(self.block_size - 1);
            answers.push(self.room_for(&reply).map(|()| Vec::new()));
            if reply.guesses > 0 && answers[place].is_ok() {
                places.push(place);
                drafting.push(reply);
            }
        }
        if drafting.is_empty() {
            return answers;
        }
        let rows = drafting
            .iter()
            .map(|r| rows_read(r.context.as_ref(), r.guesses))
            .sum();
        match self.paced(rows, || self.draft_unpaced(target, &mut drafting)) {
            Ok(guesses) => {
                for (place, guesses) in places.into_iter().zip(guesses) {
                    answers[place] = Ok(guesses);
                }
            }
            Err(e) => {
                let why = e.to_string();
                let mut first = Some(e);
                for place in places {
                    answers[place] = Err(first
                        .take()
                        .unwrap_or_else(|| SwarmError::Internal(why.clone())));
                }
            }
        }
        answers
    }

    /// Refuses a reply whose cache would pass its end.
    fn room_for(&self, reply: &Drafting<'_>) -> Result<(), SwarmError> {
        let upto = reply.cache.len + rows_read(reply.context.as_ref(), reply.guesses);
        match drafter_cache_ends_at() {
            Some(most) if upto > most => Err(SwarmError::Internal(format!(
                "block drafter: its cache would pass {BLOCK_MOST_POSITIONS} positions"
            ))),
            _ => Ok(()),
        }
    }

    /// [`Self::draft`]'s forward, answered with each guess's `k` likeliest
    /// words and their log-probabilities, likeliest first — a row's first is
    /// the guess `draft` makes there (a tie to the smaller id on both). The
    /// marginals a tree of guesses is grown from (#437: DDTree, arXiv
    /// 2604.12989; `draft_tree::GrownTree::from_marginals`). Over the hot
    /// rows and the reply's own words where `draft` reads them (#425 (b)); on
    /// a card ranked there (`split::draft::likeliest_rows`), so only `k` pairs
    /// a guess cross to the host. A guess with nothing finite stops the
    /// drafter for the reply, as it does `draft`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_ranked(
        &self,
        target: &SplitModel,
        cache: &mut BlockCache,
        context: Option<&Tensor>,
        anchor: u32,
        guesses: usize,
        kv_reserve: usize,
        for_the_owner: bool,
        over: super::GuessOver<'_>,
        k: usize,
    ) -> Result<Vec<Vec<(u32, f32)>>, SwarmError> {
        self.paced(rows_read(context, guesses), || {
            let guesses = guesses.min(self.block_size - 1);
            if guesses == 0 || k == 0 {
                return Ok(Vec::new());
            }
            let out = self.block_rows(
                target,
                cache,
                context,
                anchor,
                guesses,
                kv_reserve,
                for_the_owner,
            )?;
            // DFlash 2: a row's first is its selector's pick, as `draft`
            // guesses, so a tree's trunk is the selector's chain. Prior art:
            // llama.cpp drafts DFlash 2 as a chain only (`common/speculative.cpp`,
            // one draft a sequence); the branches here are the marginals'.
            match self.selector.as_ref().filter(|_| dflash2_selector_on()) {
                Some(selector) => {
                    let rows = self.ranked(target, &out, over, k.max(selector.top_k))?;
                    let picks = selector.pick(anchor, &rows, &out)?;
                    Ok(with_picks_first(rows, &picks, k))
                }
                None => self.ranked(target, &out, over, k),
            }
        })
    }

    /// Each of a block's guess rows' (`out`) `k` likeliest words, likeliest
    /// first, with their log-probabilities: over the hot rows and the reply's
    /// own words where `over` names them and the head keeps hot rows (#425
    /// (b)), else every word, ranked on a card where the rows are. What a
    /// tree is grown from ([`Self::draft_ranked`], a DFlash 2 drafter's with
    /// its selector's picks put first: [`with_picks_first`]) and what a
    /// DFlash 2 selector chooses among ([`Self::draft`]). A guess with nothing finite
    /// stops the drafter for the reply.
    fn ranked(
        &self,
        target: &SplitModel,
        out: &Tensor,
        over: super::GuessOver<'_>,
        k: usize,
    ) -> Result<super::draft::RankedRows, SwarmError> {
        let ranked =
            if matches!(over, super::GuessOver::HotAnd(_)) && target.mtp_hot_rows().is_some() {
                target.mtp_ranked(out, over, k)?
            } else {
                let logits = self.block_logits(target, out)?;
                let rows = logits
                    .squeeze(0)
                    .map_err(|e| SwarmError::Internal(format!("block drafter logits: {e}")))?;
                super::draft::likeliest_rows(&rows, k)?
            };
        ranked.ok_or_else(|| {
            SwarmError::Internal("block drafter: a guess's scores are not finite".into())
        })
    }

    /// `work` as one paced step (`inference::pace`, #440 step 4), judged as a
    /// card step by the `rows` it reads (#146 (4)): the context it takes in
    /// and the block. Every weight of the drafter is on its own device.
    fn paced<T>(&self, rows: usize, work: impl FnOnce() -> T) -> T {
        let step = crate::inference::pace::Step::begin(crate::inference::pace::CardStep::of(
            rows,
            self.device.is_cuda(),
        ));
        let out = work();
        step.end(
            || {
                let _ = self.device.synchronize();
            },
            || false,
        );
        out
    }

    /// [`Self::draft_together`]'s forward and picks: every reply asks for one
    /// guess at least.
    fn draft_unpaced(
        &self,
        target: &SplitModel,
        replies: &mut [Drafting<'_>],
    ) -> Result<Vec<Vec<u32>>, SwarmError> {
        let err = |what: &'static str| {
            move |e: candle_core::Error| SwarmError::Internal(format!("block drafter {what}: {e}"))
        };
        let out = self.rows_of_each(target, replies)?;
        let mut upto = 0;
        let rows: Vec<Range<usize>> = replies
            .iter()
            .map(|r| {
                upto += r.guesses;
                upto - r.guesses..upto
            })
            .collect();
        // On the processor the guesses read the hot rows and the
        // conversation's own words (#425 (b), FR-Spec), where the model's
        // head keeps them: there the head read for every row was most of a
        // draft (247 ms at 15 guesses on a 9B). The check reads every word,
        // so the reply is the same; only a guess past them is lost. Each
        // reply has words of its own, so each is read apart.
        let own_words = target.mtp_hot_rows().is_some()
            && replies
                .iter()
                .any(|r| matches!(r.over, super::GuessOver::HotAnd(_)));
        // DFlash 2: each guess is chosen among its row's likeliest words by
        // its selector, after the guess before it.
        if let Some(selector) = self.selector.as_ref().filter(|_| dflash2_selector_on()) {
            let together = (!own_words)
                .then(|| self.ranked(target, &out, super::GuessOver::Everything, selector.top_k))
                .transpose()?;
            return replies
                .iter()
                .zip(&rows)
                .map(|(r, at)| {
                    let out = rows_of(&out, at).map_err(err("a reply's rows"))?;
                    match &together {
                        Some(ranked) => selector.pick(r.anchor, &ranked[at.clone()], &out),
                        None => {
                            let ranked = self.ranked(target, &out, r.over, selector.top_k)?;
                            selector.pick(r.anchor, &ranked, &out)
                        }
                    }
                })
                .collect();
        }
        if own_words {
            return replies
                .iter()
                .zip(&rows)
                .map(|(r, at)| {
                    let out = rows_of(&out, at).map_err(err("a reply's rows"))?;
                    match r.over {
                        super::GuessOver::HotAnd(_) => target.mtp_guesses(&out, r.over),
                        super::GuessOver::Everything => self.likeliest_words(target, &out),
                    }
                })
                .collect();
        }
        let words = self.likeliest_words(target, &out)?;
        Ok(rows.into_iter().map(|at| words[at].to_vec()).collect())
    }

    /// The likeliest word at each of a block's rows (`[1, rows, hidden]`), over
    /// the whole vocabulary.
    fn likeliest_words(&self, target: &SplitModel, out: &Tensor) -> Result<Vec<u32>, SwarmError> {
        let err = |what: &'static str| {
            move |e: candle_core::Error| SwarmError::Internal(format!("block drafter {what}: {e}"))
        };
        let logits = self.block_logits(target, out)?;
        // On a card the guesses are picked there, so only their ids cross
        // to the host (llama.cpp samples a draft on the device too): the
        // ONE greedy pick, the first of equal maxima. A score that is not
        // finite stops the drafter for the reply.
        #[cfg(feature = "candle-cuda")]
        if logits.device().is_cuda() {
            let rows = logits.squeeze(0).map_err(err("logits"))?;
            return crate::inference::tree_rank::greedy_picks(&rows)
                .map_err(err("guesses picked on the card"))?
                .ok_or_else(|| {
                    SwarmError::Internal("block drafter: a guess's scores are not finite".into())
                });
        }
        let rows: Vec<Vec<f32>> = logits
            .to_dtype(DType::F32)
            .and_then(|l| l.squeeze(0))
            .and_then(|l| l.to_vec2())
            .map_err(err("logits"))?;
        Ok(rows
            .iter()
            .map(|row| crate::inference::sampling::argmax(row))
            .collect())
    }

    /// Every word's score at each of a block's guesses, `[1, guesses,
    /// vocabulary]`, from the same forward and head [`Self::draft`] reads
    /// with every word — for a probe that ranks the outcomes a check could
    /// reach (#436), never a reply.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_scores(
        &self,
        target: &SplitModel,
        cache: &mut BlockCache,
        context: Option<&Tensor>,
        anchor: u32,
        guesses: usize,
        kv_reserve: usize,
    ) -> Result<Tensor, SwarmError> {
        let guesses = guesses.min(self.block_size - 1);
        let out = self.block_rows(target, cache, context, anchor, guesses, kv_reserve, false)?;
        self.block_logits(target, &out)
    }

    /// The target's head over a block's rows: moved beside it first where
    /// the drafter sits elsewhere (system memory beside a card's head hands
    /// it the rows, a few hundred KB — llama.cpp's copy between backends);
    /// a split's first segment reads the head it borrowed.
    fn block_logits(&self, target: &SplitModel, out: &Tensor) -> Result<Tensor, SwarmError> {
        let err = |what: &'static str| {
            move |e: candle_core::Error| SwarmError::Internal(format!("block drafter {what}: {e}"))
        };
        let out = if out.device().same_device(target.device()) {
            out.clone()
        } else {
            out.to_device(target.device())
                .map_err(err("block to the output head"))?
        };
        match (&target.output, &target.drafter_head) {
            (None, Some(head)) => head.forward(&out).map_err(err("output head")),
            (Some(head), _) if self.reads.bare_scores => {
                head.forward(&out).map_err(err("output head"))
            }
            _ if self.reads.before_the_cap => target.scores_before_the_cap(&out),
            _ => target.logits_from(&out),
        }
    }

    /// One reply's block forward ([`Self::rows_of_each`]): `context` into the
    /// cache's next positions, then `[anchor, mask × guesses]` through every
    /// layer and the output norm — the guesses' rows `[1, guesses, hidden]`,
    /// before any head reads them.
    #[allow(clippy::too_many_arguments)]
    fn block_rows(
        &self,
        target: &SplitModel,
        cache: &mut BlockCache,
        context: Option<&Tensor>,
        anchor: u32,
        guesses: usize,
        kv_reserve: usize,
        for_the_owner: bool,
    ) -> Result<Tensor, SwarmError> {
        let one = Drafting {
            cache,
            context: context.cloned(),
            anchor,
            guesses,
            kv_reserve,
            for_the_owner,
            over: super::GuessOver::Everything,
        };
        self.room_for(&one)?;
        self.rows_of_each(target, &mut [one])
    }

    /// The forward of every reply's block, the blocks end to end: the guesses'
    /// rows of each in turn, `[1, every reply's guesses, hidden]`.
    fn rows_of_each(
        &self,
        target: &SplitModel,
        replies: &mut [Drafting<'_>],
    ) -> Result<Tensor, SwarmError> {
        let ids: Vec<i64> = replies
            .iter()
            .flat_map(|r| {
                std::iter::once(i64::from(r.anchor))
                    .chain(std::iter::repeat_n(i64::from(self.mask_token), r.guesses))
            })
            .collect();
        let embedded = target
            .embedded_for_a_drafter(&ids, self.reads.bare_rows)?
            .to_device(&self.device)
            .and_then(|t| t.to_dtype(DType::F32))
            .and_then(|t| match &self.block_norm {
                Some(norm) => norm.forward(&t),
                None => Ok(t),
            })
            .map_err(|e| SwarmError::Internal(format!("block drafter block embedding: {e}")))?;
        self.blocks_forward(embedded, replies)
    }

    /// The blocks' embedded rows, end to end, through every layer and the
    /// output norm. A block's own keys are cut from its cache whatever the
    /// forward did; the context rows stay.
    fn blocks_forward(
        &self,
        embedded: Tensor,
        replies: &mut [Drafting<'_>],
    ) -> Result<Tensor, SwarmError> {
        let err = |what: &'static str| {
            move |e: candle_core::Error| SwarmError::Internal(format!("block drafter {what}: {e}"))
        };
        let (mut rows, mut read) = (0, 0);
        let mut each = Vec::with_capacity(replies.len());
        for r in replies.iter_mut() {
            r.cache.kv.resize_with(self.layers.len(), || None);
            let context = r
                .context
                .as_ref()
                .map(|c| c.to_device(&self.device))
                .transpose()
                .map_err(err("context"))?;
            let block = r.guesses + 1;
            let reads = rows_read(context.as_ref(), r.guesses);
            each.push(BlockInTheForward {
                rows: rows..rows + block,
                read: read..read + reads,
                context,
                at: self
                    .placed(r.cache.len, reads, r.kv_reserve)
                    .map_err(err("turns"))?,
            });
            rows += block;
            read += reads;
        }
        let blocks = Blocks::of(each).map_err(err("turns"))?;
        let for_the_owner = replies.iter().any(|r| r.for_the_owner);
        let mut caches: Vec<&mut Vec<Option<LayerKv>>> =
            replies.iter_mut().map(|r| &mut r.cache.kv).collect();
        let out = crate::inference::cpu_pools::in_phase_pool(read, 1, for_the_owner, false, || {
            let mut x = Residual::Ready(embedded);
            for (l, layer) in self.layers.iter().enumerate() {
                let caches = caches.iter_mut().map(|kv| &mut kv[l]);
                x = self
                    .layer_forward(layer, x, &blocks, caches)
                    .map_err(err("layer"))?;
            }
            let (_, x) = x.add_norm(&self.norm).map_err(err("output norm"))?;
            let guessed: Vec<Tensor> = blocks
                .each
                .iter()
                .map(|b| x.narrow(1, b.rows.start + 1, b.rows.len() - 1))
                .collect::<Result<_, _>>()
                .map_err(err("the guesses' rows"))?;
            Tensor::cat(&guessed, 1).map_err(err("the guesses' rows"))
        });
        // A block's own keys go, the context rows stay — whatever the forward did.
        for (r, b) in replies.iter_mut().zip(&blocks.each) {
            let start = b.at.base + b.read.len() - b.rows.len();
            for kv in r.cache.kv.iter_mut().flatten() {
                kv.truncate(start);
            }
            r.cache.len = start;
        }
        out
    }
}

/// A drafter's widths, read off its header: the ONE reading, by
/// [`BlockDrafter::load`] and by what it is charged ([`charged`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DrafterShape {
    hidden: usize,
    n_layers: usize,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    /// The positions its layers' caches hold at their longest, summed.
    positions: usize,
}

/// The most layers a drafter's header may name: theirs have 5 to 8. A larger
/// count is a damaged file's, refused before it sizes anything.
const MOST_DRAFTER_LAYERS: usize = 256;

impl DrafterShape {
    /// The widths, or the key a drafter must carry and this header does not.
    fn read(ct: &gguf_file::Content) -> Result<Self, String> {
        let num = |key: &str| ct.metadata.get(&format!("dflash.{key}")).and_then(meta_u32);
        let need = |key: &str| {
            num(key)
                .map(|v| v as usize)
                .ok_or_else(|| format!("no dflash.{key}"))
        };
        let hidden = need("embedding_length")?;
        let n_head = need("attention.head_count")?;
        let n_layers = need("block_count")?;
        if n_layers > MOST_DRAFTER_LAYERS {
            return Err(format!("dflash.block_count is {n_layers}"));
        }
        // The widest forward a cache is handed: a catch-up's piece and a block.
        let widest = BLOCK_CATCH_UP_CHUNK + num("block_size").unwrap_or(16) as usize;
        let quantum = crate::inference::layers::kv_growth_quantum(BLOCK_MOST_POSITIONS);
        let held = |window| {
            drafter_cache_ends_at().unwrap_or_else(|| {
                super::kv_cache::most_positions_a_window_holds(
                    window_the_cache_keeps(window),
                    quantum,
                    widest,
                )
            })
        };
        Ok(Self {
            hidden,
            n_layers,
            n_head,
            n_kv_head: need("attention.head_count_kv")?,
            head_dim: num("attention.key_length").map_or(hidden / n_head.max(1), |d| d as usize),
            positions: windows_in(ct, n_layers).into_iter().map(held).sum(),
        })
    }

    /// Its cache at its longest where it sits `on_a_card` or off one: keys and values, as
    /// [`cache_kept_in`] says, every layer's [`Self::positions`].
    fn cache_at_longest(&self, on_a_card: bool) -> u64 {
        let heads = (self.n_head, self.n_kv_head, self.head_dim);
        let each = match cache_kept_in(on_a_card, heads) {
            KvStorage::F16 => 2,
            _ => 4,
        };
        (2 * each * self.positions as u64)
            .saturating_mul(self.n_kv_head as u64)
            .saturating_mul(self.head_dim as u64)
    }
}

/// How a drafter's keys and values are kept where it sits `on_a_card` or off one, by its heads
/// (queries', keys', each one's width): the one answer, for the cache ([`BlockDrafter::keeps`])
/// and its price ([`DrafterShape::cache_at_longest`]).
fn cache_kept_in(
    on_a_card: bool,
    (n_head, n_kv_head, head_dim): (usize, usize, usize),
) -> KvStorage {
    use crate::inference::decode_attn;
    if on_a_card
        && drafter_kernels_wanted()
        && crate::inference::layers::kv_half_on_card_enabled()
        && decode_attn::tree_kernel_enabled()
        && decode_attn::tree_rows_tiled(1)
        && decode_attn::card_kernel_covers(n_head, n_kv_head, head_dim)
    {
        KvStorage::F16
    } else {
        KvStorage::F32
    }
}

/// What a drafter is charged when attached: every tensor in its file and its
/// cache at its longest, as it is kept where it would sit ([`cache_kept_in`]). The ONE figure — weighed off the header before any
/// weight is loaded ([`charged_in`]) and kept as [`BlockDrafter::bytes`] after
/// — so the device chosen before the load is the one the rule after it keeps.
/// Weighed apart (the weights alone before, the cache added after), a drafter
/// whose weights fitted its card and whose cache did not was loaded there,
/// refused, and never offered system memory: Qwen3.5-9B's 1,309 MB of weights
/// and 384 MB of cache beside 1,715 MB a card had left (#451, 2026-11-14).
/// llama.cpp's `common/fit.cpp` likewise sizes a load's weights AND its
/// context before it places anything.
fn charged(ct: &gguf_file::Content, shape: &DrafterShape, on_a_card: bool) -> u64 {
    ct.tensor_infos
        .values()
        .map(super::tensor_byte_size)
        .fold(0u64, u64::saturating_add)
        .saturating_add(shape.cache_at_longest(on_a_card))
}

/// [`charged`] for the drafter file at `path`, `on_a_card` or off one, read off its header alone.
/// `None` where the header cannot be read or lacks a width (the load then
/// says why).
///
/// Kept per file while its size and modified time stand: the planner asks
/// this on every plan of a model with a drafter beside it
/// (`pipeline::block_drafter_room_mb`), and a drafter's header carries the
/// target's whole vocabulary — Qwen3.6-27B's is 10.9 MB, 248,320 tokens and
/// 247,587 merges in 1,661 reads — to learn one number. Measured on the live
/// node 2026-12-16: every 27B plan read those 11 MB again, ~80 ms a plan
/// where the 35B with no drafter planned in 30; with the pages dropped
/// (WSL gives the page cache back under pressure) the first plan after took
/// 420-490 ms, every few minutes in the field log. A/B
/// `SWARMLLM_DRAFTER_CHARGE_KEPT=0` reads the header every time. Prior art:
/// Python's `linecache.checkcache` keeps a file's parsed form until its size
/// or modified time changes; Cargo's fingerprints and make judge "unchanged"
/// by mtime the same way.
pub(super) fn charged_in(path: &Path, on_a_card: bool) -> Option<u64> {
    type Stamp = (u64, Option<std::time::SystemTime>);
    /// Off a card, and on one.
    type Both = Option<[u64; 2]>;
    static KEPT: std::sync::OnceLock<dashmap::DashMap<std::path::PathBuf, (Stamp, Both)>> =
        std::sync::OnceLock::new();
    let here = |both: Both| both.map(|b| b[usize::from(on_a_card)]);
    let read = || -> Both {
        let file = std::fs::File::open(path).ok()?;
        let ct = gguf_file::Content::read(&mut std::io::BufReader::new(file)).ok()?;
        let shape = DrafterShape::read(&ct).ok()?;
        Some([false, true].map(|on_a_card| charged(&ct, &shape, on_a_card)))
    };
    if !drafter_charge_kept() {
        return here(read());
    }
    let meta = std::fs::metadata(path).ok()?;
    let stamp: Stamp = (meta.len(), meta.modified().ok());
    let kept = KEPT.get_or_init(dashmap::DashMap::new);
    if let Some(hit) = kept.get(path).filter(|e| e.0 == stamp).map(|e| e.1) {
        return here(hit);
    }
    let charged = read();
    kept.insert(path.to_path_buf(), (stamp, charged));
    here(charged)
}

/// Is a drafter's charge kept per file ([`charged_in`])?
/// `SWARMLLM_DRAFTER_CHARGE_KEPT=0` (read once): read its header every time.
fn drafter_charge_kept() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*OFF.get_or_init(|| std::env::var("SWARMLLM_DRAFTER_CHARGE_KEPT").is_ok_and(|v| v == "0"))
}

/// What the block drafter in `dir` takes off the device of a split's first
/// segment, for the PLANNER (#481 (3)): [`charged`] off its header, plus the
/// output head it borrows there (`head_bytes`: `output.weight`'s size, 0 where
/// the head is the token table the segment holds) — the figure
/// `SplitModel::attach_block_drafter` weighs, so a plan leaving this room is
/// one the worker attaches the drafter beside. `None` where there is no
/// drafter, it is switched off ([`block_drafter_on`]) or its header cannot be
/// read.
/// `on_a_card`: the computer runs its models on one.
pub(crate) fn charged_beside_a_first_segment(
    dir: &Path,
    head_bytes: u64,
    on_a_card: bool,
) -> Option<u64> {
    if !block_drafter_on() {
        return None;
    }
    charged_in(&dir.join(BLOCK_DRAFTER_FILE), on_a_card).map(|b| b.saturating_add(head_bytes))
}

/// May a drafter taking `takes` bytes come off a conversation `budget`?
/// Only while one conversation of the context memory is planned for
/// (`one_conversation`, at [`SplitModel::planned_seq_len`] — never the ceiling
/// a node accepts, #608) still fits in what is left; an unknown budget refuses
/// nothing ([`SplitModel::attach_block_drafter`]).
pub(super) fn fits_beside_one_conversation(
    budget: Option<u64>,
    takes: u64,
    one_conversation: u64,
) -> bool {
    budget.is_none_or(|b| takes.saturating_add(one_conversation) <= b)
}

/// Where a block drafter's weights go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DrafterHome {
    /// The model's own device.
    OwnDevice,
    /// System memory, beside a card/processor split whose card has no room.
    SystemMemory,
    /// Neither.
    NoRoom,
}

/// Where a drafter that `takes` bytes goes, on the model's device and in system memory
/// (its cache may be kept in halves on one and not in the other): the model's device
/// while one conversation (`device.1`) still fits beside it in that budget
/// (`device.0`) — else, where `system` is offered (a whole model split
/// between a card and the processor, [`block_drafter_in_system_memory_on`]),
/// system memory, under the same rule against the processor-held layers'
/// budget and conversation, which must be KNOWN: a new placement in the
/// machine's memory is never unchecked. llama.cpp places a draft model on
/// devices of its own (`--spec-draft-device`, `--spec-draft-ngl auto`); a 27B
/// on a 12 GB card had no room for its 1.85 GB drafter, and its machine had.
fn drafter_home(
    (takes, in_system_memory): (u64, u64),
    device: (Option<u64>, u64),
    system: Option<(Option<u64>, u64)>,
) -> DrafterHome {
    if fits_beside_one_conversation(device.0, takes, device.1) {
        return DrafterHome::OwnDevice;
    }
    match system {
        Some((Some(budget), one)) if in_system_memory.saturating_add(one) <= budget => {
            DrafterHome::SystemMemory
        }
        _ => DrafterHome::NoRoom,
    }
}

/// What a whole model's drafter lends of its conversations' room, or waits for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DrafterRoom {
    /// What the attached drafter takes and gives back to a conversation that
    /// needs it: 0 where one of the whole context fits beside it.
    lent: u64,
    /// What one refused for room, or that gave it back, would take.
    waits_for: Option<u64>,
}

/// `SWARMLLM_DRAFTER_LENDS=0`: a block drafter sits beside a whole model only
/// where a conversation of the whole context still fits, as before 2026-12-27
/// (for A/B inside one binary). Read once.
fn drafter_lends_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_DRAFTER_LENDS").map_or(true, |v| v.trim() != "0"))
}

impl SplitModel {
    /// May this model's drafter take room beside half the context and give it
    /// back (`DrafterRoom`)? A whole model on one device alone: a split's
    /// segment is admitted by its asker, and a view's budget is a copy.
    fn drafter_may_lend(&self) -> bool {
        drafter_lends_on()
            && self.layer_start == 0
            && self.layer_end == self.total_layers
            && self.output.is_some()
            && self.viewed_from().is_none()
            && self.runs_whole_on(&self.device)
    }

    /// What the attached drafter lends in `home`
    /// ([`Self::room_a_guesser_lends_in`]).
    pub(super) fn room_the_drafter_lends_in(&self, home: super::KvHome) -> u64 {
        if home == self.kv_home() {
            self.drafter_room.lent
        } else {
            0
        }
    }

    /// Let a drafter that lends go ([`Self::give_back_the_lent_room`]): its
    /// guesses stop for the reply (`model_worker::BlockGuesses::stop`), and the
    /// next reply it fits beside attaches it again.
    pub(super) fn give_back_the_block_drafter(&mut self) -> Option<u64> {
        let lent = std::mem::take(&mut self.drafter_room.lent);
        if lent == 0 {
            return None;
        }
        self.block_drafter = None;
        self.drop_drafter_head();
        if let Some(b) = self.kv_budget_bytes.as_mut() {
            *b = b.saturating_add(lent);
        }
        self.drafter_room.waits_for = Some(lent);
        self.block_drafter_state = swarmllm_types::BlockDrafterState::NoRoom;
        Some(lent)
    }

    /// Would the drafter that waits for room fit now, beside what `holds`? The
    /// bytes of saved prompts that must go first; `None` where none waits or it
    /// would not fit. A sibling guessing meanwhile gives way to it.
    pub(crate) fn room_for_the_waiting_drafter(
        &self,
        holds: super::ConversationsHold,
    ) -> Option<u64> {
        let takes = self
            .drafter_room
            .waits_for
            .filter(|_| self.drafter_may_lend())?;
        let more = takes.saturating_sub(self.sibling_drafter().map_or(0, |s| s.takes));
        let beside = self.sibling_beside(holds);
        beside.fits(more).then(|| {
            let held = holds.live.saturating_add(holds.promised);
            beside.over_by(held.saturating_add(holds.cached).saturating_add(more))
        })
    }

    /// Attach the drafter that waits for room
    /// ([`Self::room_for_the_waiting_drafter`] said it fits).
    pub(crate) fn attach_the_waiting_drafter(
        &mut self,
        dir: &Path,
        holds: super::ConversationsHold,
    ) {
        self.detach_sibling_drafter();
        self.attach_block_drafter_beside(dir, holds);
    }

    /// Take `takes` off the conversation budget a drafter sits in, where it
    /// leaves one conversation of the whole context, or else the room `beside`
    /// says, which it then lends. `false`: it does not fit, nothing is taken.
    fn takes_the_room(
        &mut self,
        takes: u64,
        in_system_memory: bool,
        beside: Option<super::sibling_drafter::SiblingBeside>,
    ) -> bool {
        let (budget, one_conversation) = if in_system_memory {
            let one_conversation = self.one_conversation_in(KvHome::Host);
            (&mut self.host_kv_budget_bytes, one_conversation)
        } else {
            let one_conversation = self.one_conversation_in(self.kv_home());
            (&mut self.kv_budget_bytes, one_conversation)
        };
        let whole = (!in_system_memory || budget.is_some())
            && fits_beside_one_conversation(*budget, takes, one_conversation);
        let lends = !whole && beside.is_some_and(|b| b.fits(takes));
        if whole || lends {
            if let Some(b) = budget.as_mut() {
                *b = b.saturating_sub(takes);
            }
        }
        self.drafter_room = DrafterRoom {
            lent: if lends { takes } else { 0 },
            waits_for: beside.filter(|_| !whole && !lends).map(|_| takes),
        };
        whole || lends
    }

    /// A drafter of `takes` bytes beside this model, weighed as a real one is.
    #[cfg(test)]
    pub(crate) fn a_placeholder_drafter_beside(&mut self, takes: u64) -> bool {
        let beside = self
            .drafter_may_lend()
            .then(|| self.sibling_beside(super::ConversationsHold::default()));
        let fits = self.takes_the_room(takes, false, beside);
        if fits {
            let drafter = BlockDrafter::placeholder(self.hidden_dim, vec![0]);
            self.block_drafter = Some(std::sync::Arc::new(drafter));
            self.block_drafter_state = swarmllm_types::BlockDrafterState::Attached;
        }
        fits
    }

    /// Attach the block drafter in `dir` ([`BLOCK_DRAFTER_FILE`]), where
    /// there is one and the switch is on. What it takes — its weights, its
    /// cache at its longest and, beside a split's first segment, the output
    /// head it borrows — comes off this model's conversation budget for its
    /// device, and it is attached only while ONE conversation of the model's
    /// whole context still fits in what is left: vLLM's rule, which sizes
    /// the cache from what every model's weights leave and refuses only where
    /// one `max_model_len` sequence would not fit
    /// (`_check_enough_kv_cache_memory`). The guess head's quarter refused
    /// this 1.7 GB drafter beside a 9B's first segment on a 16 GB machine
    /// (6.1 GB budget) that had room for 137K positions beside it. Not
    /// attached, the borrowed head goes too. A file that cannot be used is
    /// logged and left; the model serves without it.
    /// A whole model on the processor with its own guess head: there the head
    /// writes faster than a block drafter beside it — a block's draft costs
    /// 25-105 ms and its 16-position check ~4 steps, where the head guesses at
    /// ~6 ms a word (Qwen3.5-4B Q4_K_M, 8 threads: drafter on 16.8-19.0 /
    /// 16.8-17.8 / 11.1-11.7 / 14.5-17.2 tok/s on a palindrome, a BST class, a
    /// story and a hash map against 16.0-18.0 / 17.0-19.2 / 11.9-12.2 /
    /// 15.6-19.4 without it; `~/rig428/cpu2`, 2026-11-08 night). A split's first
    /// segment, a card, or a model without a guess head keep the drafter.
    fn head_guesses_better_here(&self) -> bool {
        self.mtp.is_some()
            && self.output.is_some()
            && self.layer_start == 0
            && self.layer_end == self.total_layers
            && self.device().is_cpu()
    }

    ///
    /// **Whole on one device, it may lend instead** (2026-12-27): refused beside
    /// the whole context, it takes room beside HALF of it
    /// ([`Self::sibling_beside`], the sibling's rule, #541 (c)) and gives it
    /// back to a prompt or a growing reply that needs it. Llama 3.1 8B on an
    /// 8 GB card was 211 MB short of the helper it writes 1.6-3.5x faster with.
    pub(crate) fn attach_block_drafter(&mut self, dir: &Path) {
        self.attach_block_drafter_beside(dir, super::ConversationsHold::default());
    }

    fn attach_block_drafter_beside(&mut self, dir: &Path, holds: super::ConversationsHold) {
        self.drafter_room = DrafterRoom::default();
        self.block_drafter_state = self.try_attach_block_drafter(dir, holds);
        // Weighed last, in the room every other guesser left.
        self.copy_the_guess_head_beside(0, 0, 0);
    }

    /// Whether a block drafter sits beside these layers, and if not, why —
    /// the word a hand-off's last frame carries (`HowGuessed::block_drafter`).
    pub(crate) fn block_drafter_state(&self) -> swarmllm_types::BlockDrafterState {
        self.block_drafter_state
    }

    /// Was this first segment, or the one it is a view of, read for another
    /// computer's reply without what guesses beside one (#782)? Its
    /// [`Self::block_drafter_state`] stays `Unknown`: any other word stops the
    /// next plan from asking (`pipeline::block_draft::block_refused`).
    pub(crate) fn guessers_left_out(&self) -> bool {
        self.guessers_left_out
    }

    /// [`Self::attach_block_drafter`]'s work, answering what came of it.
    fn try_attach_block_drafter(
        &mut self,
        dir: &Path,
        holds: super::ConversationsHold,
    ) -> swarmllm_types::BlockDrafterState {
        use swarmllm_types::BlockDrafterState;
        // A guess head beside a split's first segment keeps the output head
        // it reads, charged before any drafter, which then shares it.
        let head_charged = self.keep_the_split_guess_head();
        let path = dir.join(BLOCK_DRAFTER_FILE);
        let head_here = self.output.is_some() || self.drafter_head.is_some();
        let refused = if !block_drafter_on() {
            Some(BlockDrafterState::Off)
        } else if self.layer_start != 0 || !head_here {
            Some(BlockDrafterState::NotThisSegment)
        } else if !path.is_file() {
            Some(BlockDrafterState::NotHeld)
        } else {
            None
        };
        if let Some(refused) = refused {
            // A drafter file here that a first segment cannot read: the part
            // holding the output head is not held here whole (`shards`), so
            // nothing would say why no block was ever guessed.
            if refused == BlockDrafterState::NotThisSegment && path.is_file() {
                tracing::info!(
                    layers = format!("[{}..{})", self.layer_start, self.layer_end),
                    "block drafter not attached: the model's output head is not held here \
                     whole beside this first segment"
                );
            }
            self.drop_drafter_head();
            return refused;
        }
        if self.head_guesses_better_here() && !block_drafter_on_the_processor_anyway() {
            tracing::info!(
                "block drafter not attached: on the processor this model's own guess head writes faster"
            );
            self.drop_drafter_head();
            return BlockDrafterState::HeadWritesFaster;
        }
        // Gemma 4's helper guesses in a tenth of a drafter's time and holds
        // under half its memory (#749's table).
        if self.has_shared_kv_head() {
            tracing::info!("block drafter not attached: Gemma 4's own helper guesses here");
            self.drop_drafter_head();
            return BlockDrafterState::HeadWritesFaster;
        }
        // What it is charged is known off its header before any weight is
        // loaded ([`charged`]: its weights AND its cache, the figure the rule
        // below weighs, which only hot rows can raise — and only on the
        // processor, never beside a card): a device it does not fit beside one
        // conversation is never handed it, and a card that cannot hold it
        // hands it to system memory BEFORE the load, where that is offered.
        // Loaded first, Qwen3.6-27B's 1.85 GB drafter beside the 27 of 64
        // layers a 12 GB card held ran the card out of memory on every load
        // (field report v0.3.280, 2026-11-11). Prior art: llama.cpp's
        // `common/fit.cpp` sizes what a load takes before it allocates.
        let mut home = DrafterHome::OwnDevice;
        // Read before the load: after it, the device's free memory would count
        // the drafter's own weights against it.
        let beside = self.drafter_may_lend().then(|| self.sibling_beside(holds));
        if let Some(drafter_charged) = charged_in(&path, self.device.is_cuda()) {
            let head = if head_charged {
                0
            } else {
                self.drafter_head_bytes
            };
            let takes = drafter_charged.saturating_add(head);
            let off_a_card = charged_in(&path, false).unwrap_or(drafter_charged);
            let one_conversation = self.one_conversation_in(self.kv_home());
            home = drafter_home(
                (takes, off_a_card.saturating_add(head)),
                (self.kv_budget_bytes, one_conversation),
                self.drafter_may_sit_in_system_memory(),
            );
            if home == DrafterHome::NoRoom && !beside.is_some_and(|b| b.fits(takes)) {
                self.drafter_room.waits_for = beside.map(|_| takes);
                tracing::info!(
                    mb = takes >> 20,
                    budget_mb = ?self.kv_budget_bytes.map(|b| b >> 20),
                    one_conversation_mb = one_conversation >> 20,
                    system_memory = ?self.drafter_may_sit_in_system_memory()
                        .map(|(b, one)| (b.map(|b| b >> 20), one >> 20)),
                    "block drafter not attached: it does not fit beside one conversation \
                     of this model on its device"
                );
                self.drop_drafter_head();
                return BlockDrafterState::NoRoom;
            }
        }
        let device = match home {
            DrafterHome::SystemMemory => Device::Cpu,
            _ => self.device.clone(),
        };
        let drafter = match BlockDrafter::load(&path, self, &device) {
            Ok(d) => d,
            Err(e) => {
                tracing::warn!(error = %e, "block drafter not attached");
                self.drop_drafter_head();
                return BlockDrafterState::FailedToLoad;
            }
        };
        // The head's first rows, where the drafter reads it on the processor
        // and no guess head keeps them (`SplitModel::drafter_hot`).
        let hot = if self.mtp_hot_rows().is_some() {
            None
        } else {
            let head = self.output.as_ref().or(self.drafter_head.as_ref());
            match head.and_then(|h| super::mtp::hot_rows_for(Some(h), false).map(|r| (h, r))) {
                Some((h, (rows, bytes))) => {
                    match super::mtp::head_rows(h, super::mtp::HeadRows::First(rows)) {
                        Ok(rows) => Some((rows, bytes)),
                        Err(e) => {
                            tracing::warn!(error = %e, "block drafter: reads every word");
                            None
                        }
                    }
                }
                None => None,
            }
        };
        let hot_bytes = hot.as_ref().map_or(0, |(_, bytes)| *bytes);
        let head_bytes = if head_charged {
            0
        } else {
            self.drafter_head_bytes
        };
        let takes = drafter
            .bytes
            .saturating_add(head_bytes)
            .saturating_add(hot_bytes);
        // The drafter and the head it borrows sit on the model's own device
        // (`BlockDrafter::load`): its budget pays — or, for a drafter in
        // system memory beside a card/processor split, the split's
        // processor-side one (`host_kv_budget_bytes`), which must be known.
        let in_system_memory = home == DrafterHome::SystemMemory;
        let fits = self.takes_the_room(takes, in_system_memory, beside);
        let (budget, home) = if in_system_memory {
            (self.host_kv_budget_bytes, KvHome::Host)
        } else {
            (self.kv_budget_bytes, self.kv_home())
        };
        let one_conversation = self.one_conversation_in(home);
        tracing::info!(
            mb = takes >> 20,
            head_mb = self.drafter_head_bytes >> 20,
            hot_rows_mb = hot_bytes >> 20,
            budget_left_mb = ?budget.map(|b| b >> 20),
            one_conversation_mb = one_conversation >> 20,
            layers = drafter.layers.len(),
            block = drafter.block_size,
            target_layers = ?drafter.target_layers,
            rule = ?drafter.rule,
            in_system_memory,
            attached = fits,
            lends = self.drafter_room.lent > 0,
            "block drafter (#428)"
        );
        if fits {
            self.block_drafter = Some(std::sync::Arc::new(drafter));
            self.drafter_hot = hot.map(|(rows, _)| rows);
            if in_system_memory {
                BlockDrafterState::AttachedInSystemMemory
            } else {
                BlockDrafterState::Attached
            }
        } else {
            self.drop_drafter_head();
            BlockDrafterState::NoRoom
        }
    }

    /// Whether a drafter the card has no room for may sit in system memory,
    /// and if so the processor-held layers' budget and one conversation's
    /// cache there ([`drafter_home`]): a WHOLE model (its own head here, none
    /// borrowed) split between a card and the processor, with the switch on.
    /// Not a split's first segment, even where the head it borrows sits in
    /// system memory (#485): offered there, the Qwen3.8-27B split ran slower
    /// on every prompt (2026-12-19, `docs/invariants/inference.md` § "In
    /// system memory beside a card with no room for it"). Nor where the card
    /// guesses for itself ([`Self::card_guess_skips`]), which a drafter takes
    /// the place of: a draft took 53 ms there and slowed the plain step by a
    /// fifth, so Qwen3-14B wrote 8.9 words a second for 12.9 (2026-12-31).
    pub(super) fn drafter_may_sit_in_system_memory(&self) -> Option<(Option<u64>, u64)> {
        (block_drafter_in_system_memory_on()
            && self.device.is_cuda()
            && self.output.is_some()
            && self.drafter_head.is_none()
            && self.host_kv_growth.per_position() > 0
            && (self.card_guess_skips().is_none() || block_drafter_in_system_memory_anyway()))
        .then(|| {
            (
                self.host_kv_budget_bytes,
                self.one_conversation_in(KvHome::Host),
            )
        })
    }

    /// The output head a split's first segment read for its drafter, given
    /// back where no drafter is attached — unless a guess head beside the
    /// segment reads it ([`Self::keep_the_split_guess_head`]).
    fn drop_drafter_head(&mut self) {
        self.drafter_hot = None;
        if self.split_head_reads_layer().is_some() {
            return;
        }
        self.drafter_head = None;
        self.drafter_head_bytes = 0;
    }

    /// A guess head beside a split's first segment (#425 (a)) keeps the output
    /// head it reads (`drafter_head`) and, on the processor, that head's first
    /// rows (`MtpHead::hot`, #425 (b)), charged to the model's own budget while
    /// one conversation of its whole context still fits beside them — the block
    /// drafter's rule (`fits_beside_one_conversation`). Without the head, or
    /// past that, the guess head goes. `true` where the borrowed head stays,
    /// charged.
    fn keep_the_split_guess_head(&mut self) -> bool {
        if self.split_head_reads_layer().is_none() {
            return false;
        }
        let Some(head) = self.drafter_head.as_ref() else {
            tracing::info!(
                "guess head beside the split's first segment not kept: the output head could not be read"
            );
            self.mtp = None;
            return false;
        };
        let on_card = self.mtp.as_ref().is_some_and(|m| m.device.is_cuda());
        let hot = match super::mtp::hot_rows_for(Some(head), on_card) {
            Some((rows, bytes)) => {
                match super::mtp::head_rows(head, super::mtp::HeadRows::First(rows)) {
                    Ok(rows) => Some((rows, bytes)),
                    Err(e) => {
                        tracing::warn!(error = %e, "guess head beside the first segment: reads every word");
                        None
                    }
                }
            }
            None => None,
        };
        let hot_bytes = hot.as_ref().map_or(0, |(_, bytes)| *bytes);
        let takes = self.drafter_head_bytes.saturating_add(hot_bytes);
        let one_conversation = self.one_conversation_in(self.kv_home());
        // Read into the machine's memory beside its block (#485), it is
        // weighed there: against the processor-held layers' budget and one
        // conversation of theirs where the segment has them; a segment wholly
        // on its card weighed it with its block at load
        // (`mtp::split_head_home`).
        let in_system_memory = self.split_head_reads_from_system_memory();
        let fits = if in_system_memory {
            fits_beside_one_conversation(
                self.host_kv_budget_bytes,
                takes,
                self.one_conversation_in(KvHome::Host),
            )
        } else {
            fits_beside_one_conversation(self.kv_budget_bytes, takes, one_conversation)
        };
        if fits {
            let budget = if in_system_memory {
                self.host_kv_budget_bytes.as_mut()
            } else {
                self.kv_budget_bytes.as_mut()
            };
            if let Some(b) = budget {
                *b = b.saturating_sub(takes);
            }
        }
        tracing::info!(
            head_mb = self.drafter_head_bytes >> 20,
            hot_rows_mb = hot_bytes >> 20,
            on_card,
            in_system_memory,
            reads_layer = ?self.split_head_reads_layer(),
            budget_left_mb = ?self.kv_budget_bytes.map(|b| b >> 20),
            one_conversation_mb = one_conversation >> 20,
            kept = fits,
            "guess head beside the split's first segment (#425 (a))"
        );
        if !fits {
            self.mtp = None;
            return false;
        }
        if let (Some(m), Some((rows, _))) = (self.mtp.as_mut(), hot) {
            m.hot = Some(rows);
        }
        true
    }

    pub(crate) fn block_drafter(&self) -> Option<&BlockDrafter> {
        self.block_drafter.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::{GgmlDType, QTensor};

    /// #816: a guesser leaves a conversation priced as admission prices it, a
    /// sliding window's caches at the window AND the widest prompt forward. One
    /// that fits only beside the narrow price took the room a placement had
    /// left for a long question.
    #[test]
    fn a_guesser_leaves_a_conversation_the_room_admission_will_ask_for() {
        use crate::inference::split::kv_budget::KvGrowth;
        use crate::inference::split::tests::gemma2::windowed_model_with_budget;
        // A quantum under this fixture's prompt chunk: the forward's width is
        // what the window's caches hold beside it.
        let growth = KvGrowth::with_window(1_000, 5_000, 256, 16);
        let build = |budget| windowed_model_with_budget(4_096, &[Some(256), None], growth, budget);
        let model = build(0);
        let planned = model.planned_seq_len();
        let home = model.kv_home();
        let admitted = model.kv_budget(home).1.bytes_for(planned);
        assert!(
            growth.bytes_for(planned) < admitted,
            "fixture: the width must cost something"
        );
        assert_eq!(model.one_conversation_in(home), admitted);
        let takes = 1_000_000;
        assert!(!build(takes + admitted - 1).a_placeholder_drafter_beside(takes));
        let mut fits = build(takes + admitted);
        assert!(fits.a_placeholder_drafter_beside(takes));
        assert_eq!(fits.kv_budget(home).0, Some(admitted));
    }

    /// A Gemma 4 drafter states the √hidden its block is embedded at and
    /// its target's cap (Anbeeld's `gemma4-12B-it-DFlash-Q8_0.gguf`,
    /// llama.cpp's converter since PR #29802: 61.967735 and 30): beside the
    /// Gemma target whose lookup and head apply exactly those, it runs; beside
    /// a target that scales by 1 or caps elsewhere, the block would be read at
    /// the wrong size, so it is refused by name. A Qwen drafter (no figures)
    /// runs beside its target as before.
    #[test]
    fn a_drafter_runs_where_its_scales_are_its_targets_own() {
        let gemma4_12b = DrafterFigures {
            embedding_scale: Some(61.967_735),
            final_softcap: Some(30.0),
            logit_scale: None,
        };
        let gemma_lookup = 3840f64.sqrt();
        assert_eq!(gemma4_12b.refusal_beside(gemma_lookup, Some(30.0)), None);
        let refused = |why: Option<String>, key: &str| {
            assert!(
                why.as_deref().is_some_and(|w| w.contains(key)),
                "{key}: {why:?}"
            )
        };
        refused(
            gemma4_12b.refusal_beside(1.0, Some(30.0)),
            "embedding_scale",
        );
        refused(
            gemma4_12b.refusal_beside(4096f64.sqrt(), Some(30.0)),
            "embedding_scale",
        );
        refused(gemma4_12b.refusal_beside(gemma_lookup, None), "softcapping");
        refused(
            gemma4_12b.refusal_beside(gemma_lookup, Some(50.0)),
            "softcapping",
        );
        // A file naming no scale is embedded as its target embeds; a cap of
        // 0 is no cap.
        let unstated = DrafterFigures::default();
        assert_eq!(unstated.refusal_beside(1.0, None), None);
        assert_eq!(unstated.refusal_beside(gemma_lookup, Some(30.0)), None);
        let no_cap = DrafterFigures {
            final_softcap: Some(0.0),
            ..DrafterFigures::default()
        };
        assert_eq!(no_cap.refusal_beside(1.0, None), None);
        let scaled_logits = DrafterFigures {
            logit_scale: Some(0.5),
            ..DrafterFigures::default()
        };
        refused(scaled_logits.refusal_beside(1.0, None), "logit_scale");
    }

    /// Muse Glimmer norms its embeddings and scales its logits; its drafter was
    /// trained on neither. Every other model's reads them as the model does.
    #[test]
    fn a_drafter_reads_the_bare_table_and_head_of_a_model_that_norms_them() {
        use crate::inference::split::model::FamilyFigures;
        let ones = Tensor::ones(4, DType::F32, &Device::Cpu).unwrap();
        let muse = FamilyFigures {
            embedding_norm: Some(RmsNorm::new(ones, 1e-5)),
            logit_scale: Some(0.196),
            ..Default::default()
        };
        let bare = ReadsItsTarget::beside(&muse);
        assert!(bare.bare_rows && bare.bare_scores, "{bare:?}");
        assert_eq!(
            ReadsItsTarget::beside(&FamilyFigures::default()),
            ReadsItsTarget::default()
        );
    }

    /// Both converters' words for a cap behind the selector's correction (Inkling 2's drafter);
    /// neither stated is a cap before it, a third word is not guessed at.
    #[test]
    fn a_cap_after_the_correction_is_read_by_either_name() {
        use gguf_file::Value;
        let read = |md: &[(&str, Value)]| {
            let refs: Vec<(&str, &Value)> = md.iter().map(|(k, v)| (*k, v)).collect();
            let mut buf = std::io::Cursor::new(Vec::new());
            gguf_file::write(&mut buf, &refs, &[]).unwrap();
            buf.set_position(0);
            caps_after_the_correction(&gguf_file::Content::read(&mut buf).unwrap())
        };
        let mode = |word: &str| [("dflash.selector_softcap_mode", Value::String(word.into()))];
        let after = |yes| [("dflash.selector_softcap_after_correction", Value::Bool(yes))];
        assert_eq!(read(&[]), Ok(false));
        assert_eq!(read(&after(true)), Ok(true));
        assert_eq!(read(&after(false)), Ok(false));
        assert_eq!(read(&mode("after_correction")), Ok(true));
        assert_eq!(read(&mode("before_correction")), Ok(false));
        assert!(read(&mode("beside_it")).is_err());
    }

    /// A drafter its card has no room for goes to system memory only where
    /// that is offered and its budget is KNOWN and holds it beside one
    /// conversation of the processor-held layers; the card is asked first.
    /// The shape: a 27B on a 12 GB card, the 1.85 GB drafter.
    #[test]
    fn a_drafter_the_card_cannot_hold_goes_to_system_memory_only_where_it_fits() {
        const MB: u64 = 1 << 20;
        let takes = 1_900 * MB;
        let card_full = (Some(1_000 * MB), 600 * MB);
        let card_room = (Some(4_000 * MB), 600 * MB);
        let machine = Some((Some(9_000 * MB), 3_000 * MB));
        assert_eq!(
            drafter_home((takes, takes), card_room, machine),
            DrafterHome::OwnDevice
        );
        assert_eq!(
            drafter_home((takes, takes), card_full, machine),
            DrafterHome::SystemMemory
        );
        // Not offered (a model on one device, the switch off): as before.
        assert_eq!(
            drafter_home((takes, takes), card_full, None),
            DrafterHome::NoRoom
        );
        // Offered, but the machine's budget is unknown: never unchecked.
        assert_eq!(
            drafter_home((takes, takes), card_full, Some((None, 3_000 * MB))),
            DrafterHome::NoRoom
        );
        // Offered, and one conversation would not fit beside it there.
        assert_eq!(
            drafter_home(
                (takes, takes),
                card_full,
                Some((Some(4_000 * MB), 3_000 * MB))
            ),
            DrafterHome::NoRoom
        );
    }

    /// Every reply of a split asks what its drafter reads, and each one parsed
    /// the drafter's whole header for it (#811). Swapped for another of its
    /// length and time, the file is still answered from the parse that is kept;
    /// with a time of its own it is read again.
    #[test]
    fn a_drafters_plan_is_read_off_the_kept_header() {
        use gguf_file::Value;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(BLOCK_DRAFTER_FILE);
        let an_hour_ago = std::time::SystemTime::now() - std::time::Duration::from_secs(3_600);
        let write = |block: u32, at: std::time::SystemTime| {
            let layers = Value::Array(vec![Value::U32(3), Value::U32(9)]);
            let block = Value::U32(block);
            let md = [
                ("dflash.target_layers", &layers),
                ("dflash.block_size", &block),
            ];
            let mut file = std::fs::File::create(&path).unwrap();
            gguf_file::write(&mut file, &md, &[]).unwrap();
            file.set_modified(at).unwrap();
        };
        let plan = |block_size| {
            Some(BlockPlan {
                target_layers: vec![2, 8],
                block_size,
            })
        };
        write(8, an_hour_ago);
        assert_eq!(plan_of(&path), plan(8));
        write(16, an_hour_ago);
        assert_eq!(plan_of(&path), plan(8), "parsed again for the next reply");
        write(16, an_hour_ago + std::time::Duration::from_secs(60));
        assert_eq!(plan_of(&path), plan(16), "another file is another plan");
        std::fs::remove_file(&path).unwrap();
        assert_eq!(plan_of(&path), None);
    }

    /// What a drafter is charged before its load is what it is charged after:
    /// its tensors AND its cache at its longest, read off the header. Weighed
    /// as its weights alone, Qwen3.5-9B's drafter (1,309 MB, 6 layers of 8 KV
    /// heads × 128) fitted a card with 1,715 MB left beside a 192 MB
    /// conversation, was loaded there, refused once its 384 MB cache joined,
    /// and never offered system memory (#451's probe, 2026-11-14).
    #[test]
    fn a_drafter_is_charged_its_cache_before_it_is_placed() {
        use gguf_file::Value;
        const MB: u64 = 1 << 20;
        let md: Vec<(&str, Value)> = vec![
            ("general.architecture", Value::String("dflash".into())),
            ("dflash.embedding_length", Value::U32(4096)),
            ("dflash.block_count", Value::U32(6)),
            ("dflash.attention.head_count", Value::U32(32)),
            ("dflash.attention.head_count_kv", Value::U32(8)),
            ("dflash.attention.key_length", Value::U32(128)),
        ];
        let refs: Vec<(&str, &Value)> = md.iter().map(|(k, v)| (*k, v)).collect();
        let weight = QTensor::quantize(
            &Tensor::zeros((4, 64), candle_core::DType::F32, &Device::Cpu).unwrap(),
            GgmlDType::F32,
        )
        .unwrap();
        let mut buf = std::io::Cursor::new(Vec::new());
        gguf_file::write(&mut buf, &refs, &[("fc.weight", &weight)]).unwrap();
        buf.set_position(0);
        let ct = gguf_file::Content::read(&mut buf).unwrap();
        let shape = DrafterShape::read(&ct).unwrap();
        // Six layers with no window: 4,095 positions, 64 to cut back to and a
        // catch-up's piece with a block, of 8 heads × 128, keys and values, f32.
        let cache = 6 * (4_095 + 64 + 528) * 8 * 128 * 2 * 4;
        assert_eq!(shape.cache_at_longest(false), cache);
        assert_eq!(charged(&ct, &shape, false), 4 * 64 * 4 + cache);
        // On a card its keys and values are halves wherever the cache is kept so there.
        let halves = match cache_kept_in(true, (32, 8, 128)) {
            KvStorage::F16 => cache / 2,
            _ => cache,
        };
        assert_eq!(shape.cache_at_longest(true), halves);
        // Kept whole it was 384 MB; a window of 2,048 holds 2,639 a layer.
        assert!(cache < 220 * MB, "{cache}");
        let mut windowed = md.clone();
        windowed.push(("dflash.attention.sliding_window", Value::U32(2_048)));
        let every = Value::Array(vec![Value::Bool(true); 6]);
        windowed.push(("dflash.attention.sliding_window_pattern", every));
        let refs: Vec<(&str, &Value)> = windowed.iter().map(|(k, v)| (*k, v)).collect();
        let mut narrow = std::io::Cursor::new(Vec::new());
        gguf_file::write(&mut narrow, &refs, &[]).unwrap();
        narrow.set_position(0);
        let narrow = gguf_file::Content::read(&mut narrow).unwrap();
        assert_eq!(
            DrafterShape::read(&narrow).unwrap().positions,
            6 * (2_047 + 64 + 528)
        );

        // A damaged count is refused before it sizes a list of layers.
        let mut damaged = md.clone();
        damaged.push(("dflash.block_count", Value::U32(u32::MAX)));
        let refs: Vec<(&str, &Value)> = damaged.iter().map(|(k, v)| (*k, v)).collect();
        let mut far = std::io::Cursor::new(Vec::new());
        gguf_file::write(&mut far, &refs, &[]).unwrap();
        far.set_position(0);
        let far = gguf_file::Content::read(&mut far).unwrap();
        assert!(DrafterShape::read(&far)
            .unwrap_err()
            .contains("block_count"));

        // The probe's figures: the card is refused it, system memory takes it.
        let weights = 1_309 * MB;
        let card = (Some(1_715 * MB), 192 * MB);
        let machine = Some((Some(9_000 * MB), 1_000 * MB));
        let takes = weights + shape.cache_at_longest(false);
        assert_eq!(
            drafter_home((takes, takes), card, machine),
            DrafterHome::SystemMemory
        );
        // Its weights alone chose the card the check after the load refused.
        assert_eq!(
            drafter_home((weights, weights), card, machine),
            DrafterHome::OwnDevice
        );
        assert!(!fits_beside_one_conversation(card.0, takes, card.1));

        // Read off a file, the figure is kept while the file's size and time
        // stand — the same bytes of garbage under the same stamp still answer
        // it, unread — and read again once either changes.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(BLOCK_DRAFTER_FILE);
        let header = buf.into_inner();
        std::fs::write(&path, &header).unwrap();
        let first = charged_in(&path, false);
        assert_eq!(first, Some(4 * 64 * 4 + cache));
        assert_eq!(charged_in(&path, true), Some(4 * 64 * 4 + halves));
        if drafter_charge_kept() {
            let stamp = std::fs::metadata(&path).unwrap().modified().unwrap();
            std::fs::write(&path, vec![0u8; header.len()]).unwrap();
            std::fs::File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_modified(stamp)
                .unwrap();
            assert_eq!(
                charged_in(&path, false),
                first,
                "unchanged stamp: kept, not read"
            );
            std::fs::write(&path, vec![0u8; header.len() + 1]).unwrap();
            assert_eq!(
                charged_in(&path, false),
                None,
                "a changed file is read again"
            );
            std::fs::write(&path, &header).unwrap();
            assert_eq!(charged_in(&path, false), first);
        }

        // A header without a width charges nothing it cannot read.
        let bare = [("general.architecture", Value::String("dflash".into()))];
        let refs: Vec<(&str, &Value)> = bare.iter().map(|(k, v)| (*k, v)).collect();
        let mut buf = std::io::Cursor::new(Vec::new());
        gguf_file::write(&mut buf, &refs, &[]).unwrap();
        buf.set_position(0);
        let ct = gguf_file::Content::read(&mut buf).unwrap();
        assert_eq!(
            DrafterShape::read(&ct),
            Err("no dflash.embedding_length".to_string())
        );
    }

    /// The drafter comes off the conversation budget while one conversation
    /// of the model's context still fits beside it — the case that refused
    /// it under the guess head's quarter: Qwen3.5-9B's first segment on a
    /// 16 GB machine, 6,069 MB of budget, the drafter and its borrowed head
    /// 2,527 MB, 8,192 positions at 32 KB.
    #[test]
    fn a_drafter_takes_room_while_one_whole_conversation_still_fits() {
        const MB: u64 = 1 << 20;
        let one = 8_192 * 32 * 1024;
        assert!(fits_beside_one_conversation(
            Some(6_069 * MB),
            2_527 * MB,
            one
        ));
        assert!(fits_beside_one_conversation(
            Some(2_527 * MB + one),
            2_527 * MB,
            one
        ));
        assert!(!fits_beside_one_conversation(
            Some(2_527 * MB + one - 1),
            2_527 * MB,
            one
        ));
        assert!(!fits_beside_one_conversation(
            Some(2_000 * MB),
            2_527 * MB,
            0
        ));
        assert!(fits_beside_one_conversation(None, u64::MAX, u64::MAX));
    }

    /// **A reply of any length keeps its drafter, in a cache that stays small.**
    /// A cache that slides holds the newest positions its layer reads and the
    /// block answers as beside a cache kept whole; one kept whole ends the
    /// drafter at [`BLOCK_MOST_POSITIONS`], where a long answer of a model that
    /// thinks lost it (2026-12-27).
    #[test]
    fn a_long_replys_drafter_goes_on_in_a_cache_that_slides(
    ) -> Result<(), Box<dyn std::error::Error>> {
        use crate::inference::split::kv_cache::NO_SLIDE_IN_TEST;
        const WIDE: usize = 8;
        let tensor = |rows: usize, seed: u64| {
            Tensor::from_vec(values(rows * WIDE, seed), (rows, WIDE), &Device::Cpu).unwrap()
        };
        let quantized = |t: &Tensor| QTensor::quantize(t, GgmlDType::F32).unwrap();
        let norm = || {
            let ones = Tensor::ones((WIDE,), DType::F32, &Device::Cpu).unwrap();
            RmsNorm::from_qtensor(quantized(&ones), 1e-6).unwrap()
        };
        let drafter = |window: Option<usize>| {
            let square = |seed| QMatMul::from_qtensor(quantized(&tensor(WIDE, seed))).unwrap();
            let mut d = BlockDrafter::placeholder(WIDE, vec![0]);
            d.layers.push(DrafterLayer {
                attn_norm: norm(),
                wq: square(1),
                wk: square(2),
                wv: square(3),
                wo: square(4),
                q_norm: norm(),
                k_norm: norm(),
                ffn_norm: norm(),
                gate: square(5),
                up: square(6),
                down: square(7),
                biases: AttentionBiases::default(),
                attn_conv: None,
                ffn_conv: None,
                window,
                one_way: false,
            });
            d
        };
        // A block of four after `upto` rows: its rows out, and the positions held.
        type Answer = Result<(Vec<f32>, usize), Box<dyn std::error::Error>>;
        let after = |window: Option<usize>, upto: usize, slides: bool| -> Answer {
            NO_SLIDE_IN_TEST.with(|c| c.set(!slides));
            let run = || -> Answer {
                let d = drafter(window);
                let mut cache = BlockCache::default();
                for from in (0..upto).step_by(300) {
                    let rows = tensor(300usize.min(upto - from), from as u64).unsqueeze(0)?;
                    d.take_in(&mut cache, &rows, 0, false)?;
                }
                let blocks = Blocks::of(vec![BlockInTheForward {
                    rows: 0..4,
                    read: 0..4,
                    context: None,
                    at: d.placed(cache.len, 4, 0)?,
                }])?;
                let block = tensor(4, 99).unsqueeze(0)?;
                let block = Residual::Ready(block);
                let out = d.layer_forward(&d.layers[0], block, &blocks, cache.kv.iter_mut())?;
                let out = out.into_tensor()?;
                let kv = cache.kv[0].as_ref().expect("written");
                assert_eq!(kv.positions(), upto + 4);
                Ok((
                    out.flatten_all()?.to_vec1::<f32>()?,
                    kv.positions() - kv.held_from(),
                ))
            };
            let answer = run();
            NO_SLIDE_IN_TEST.with(|c| c.set(false));
            answer
        };
        let (whole, all) = after(Some(6), 1_500, false)?;
        let (slid, held) = after(Some(6), 1_500, true)?;
        assert_eq!(all, 1_504);
        assert!(held < 600, "{held} positions held for a window of 6");
        for (a, b) in whole.iter().zip(&slid) {
            assert!((a - b).abs() < 1e-5, "{a} {b}");
        }
        // Past the end of a cache kept whole, windowed or not.
        for window in [Some(2_048), None] {
            let (rows, held) = after(window, 9_000, true)?;
            assert!(rows.iter().all(|v| v.is_finite()));
            assert!(held <= 4_096 + 64 + 528, "{held}");
            let ended = after(window, 9_000, false);
            assert!(ended.is_err_and(|e| e.to_string().contains("8192 positions")));
        }
        Ok(())
    }

    /// Deterministic values in (−1, 1) for a test's tensors.
    fn values(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    /// The convolution is llama.cpp's `build_dflash2_conv`, read off its
    /// flat ggml indices: `coeffs` `{G, K, 2, n_tok}` (`g + G·(tap + K·side)`
    /// a token), repeated over each group's channels (channel `i + gs·g`),
    /// plus `base` `{C, K, 2}` at `c + C·tap + C·K·side`; tap `t` multiplies
    /// the row `t` before, zero before the block — for both sides, at several
    /// kernels, block lengths and group sizes, against our tensor ops.
    #[test]
    fn a_dynamic_convolution_is_llama_cpps() -> candle_core::Result<()> {
        let dev = Device::Cpu;
        for &(kernel, group, hidden, rows) in &[
            (2usize, 4usize, 8usize, 5usize),
            (2, 16, 32, 8),
            (3, 2, 6, 4),
            (3, 4, 8, 2),
            (1, 8, 8, 3),
        ] {
            let groups = hidden / group;
            let x = values(rows * hidden, 1 + kernel as u64);
            let dynamic = values(rows * 2 * kernel * groups, 7 + hidden as u64);
            let base = values(2 * kernel * hidden, 13 + rows as u64);
            let xt = Tensor::from_slice(&x, (1, rows, hidden), &dev)?;
            let dt = Tensor::from_slice(&dynamic, (1, rows, 2 * kernel * groups), &dev)?;
            let bt = Tensor::from_slice(&base, (2, kernel, hidden), &dev)?;
            for side in 0..2 {
                let got: Vec<f32> = convolve(&xt, &dt, &bt, kernel, group, side)?
                    .flatten_all()?
                    .to_vec1()?;
                for p in 0..rows {
                    for c in 0..hidden {
                        let (g, i) = (c / group, c % group);
                        let mut want = 0f32;
                        for tap in 0..kernel {
                            let coeff = dynamic
                                [p * 2 * kernel * groups + g + groups * (tap + kernel * side)];
                            let weight = coeff
                                + base[(i + group * g) + hidden * tap + hidden * kernel * side];
                            let earlier = if p >= tap {
                                x[(p - tap) * hidden + c]
                            } else {
                                0.0
                            };
                            want += weight * earlier;
                        }
                        let have = got[p * hidden + c];
                        assert!(
                            (have - want).abs() <= 1e-5,
                            "kernel {kernel} group {group} side {side} row {p} channel {c}: {have} vs {want}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// A drafter of made-up weights: a windowed layer that sees one way, then
    /// one that sees both, with DFlash 2's convolutions or without.
    fn a_made_up_drafter(convolutions: bool) -> candle_core::Result<BlockDrafter> {
        let made = (convolutions, GgmlDType::F32, GgmlDType::F32);
        a_made_up_drafter_on(&Device::Cpu, (16, 4, 2, 4, 24), Some(6), made)
    }

    /// [`a_made_up_drafter`] on `device`: as wide as the figures say (hidden, heads, heads of
    /// keys, a head, the feed-forward), its first layer reading `window` positions, its weights
    /// what `rounded_as` leaves of the made-up ones, kept as `kept_as`.
    fn a_made_up_drafter_on(
        device: &Device,
        (hidden, n_head, n_kv_head, head_dim, ffn): (usize, usize, usize, usize, usize),
        window: Option<usize>,
        (convolutions, rounded_as, kept_as): (bool, GgmlDType, GgmlDType),
    ) -> candle_core::Result<BlockDrafter> {
        let weight = |out: usize, of: usize, seed: u64| {
            let w = Tensor::from_vec(values(out * of, seed), (out, of), device)?;
            let w = QTensor::quantize(&w, rounded_as)?.dequantize(device)?;
            QMatMul::from_qtensor(QTensor::quantize(&w, kept_as)?)
        };
        let norm = |width: usize, seed: u64| {
            let w = Tensor::from_vec(values(width, seed), width, device)?;
            candle_core::Result::Ok(RmsNorm::new((w.abs()? + 0.5)?, 1e-6))
        };
        let conv = |seed: u64| {
            let (kernel, group) = (3, 4);
            candle_core::Result::Ok(DynamicConv {
                proj: weight(2 * kernel * (hidden / group), hidden, seed)?,
                base: Tensor::from_vec(
                    values(2 * kernel * hidden, seed + 1),
                    (2, kernel, hidden),
                    device,
                )?,
                kernel,
                group,
            })
        };
        let layer = |seed: u64, one_way: bool, window: Option<usize>| {
            candle_core::Result::Ok(DrafterLayer {
                attn_norm: norm(hidden, seed)?,
                wq: weight(n_head * head_dim, hidden, seed + 1)?,
                wk: weight(n_kv_head * head_dim, hidden, seed + 2)?,
                wv: weight(n_kv_head * head_dim, hidden, seed + 3)?,
                wo: weight(hidden, n_head * head_dim, seed + 4)?,
                q_norm: norm(head_dim, seed + 5)?,
                k_norm: norm(head_dim, seed + 6)?,
                ffn_norm: norm(hidden, seed + 7)?,
                gate: weight(ffn, hidden, seed + 8)?,
                up: weight(ffn, hidden, seed + 9)?,
                down: weight(hidden, ffn, seed + 10)?,
                biases: AttentionBiases::default(),
                attn_conv: convolutions.then(|| conv(seed + 11)).transpose()?,
                ffn_conv: convolutions.then(|| conv(seed + 13)).transpose()?,
                window,
                one_way,
            })
        };
        let plain = super::super::rope::RopeScaling::NONE;
        let (cos, sin) =
            super::super::rope::tables_for(head_dim, 1e4, &plain, None, 0..1024, device)?;
        Ok(BlockDrafter {
            layers: vec![layer(100, true, window)?, layer(200, false, None)?],
            norm: norm(hidden, 3)?,
            block_size: 8,
            n_head,
            n_kv_head,
            head_dim,
            cos,
            sin,
            seen: block_rows_seen(device)?,
            device: device.clone(),
            ..BlockDrafter::placeholder(hidden, vec![0])
        })
    }

    /// On a card a drafter's layers run on the kernels the models' own layers and trees have,
    /// and on one of its own for the convolution: its rows are the composed ones', over a few
    /// rounds of blocks and context, out of a cache of halves either way. A window the cache
    /// has outgrown is cut once for the block there, so a few positions of hundreds differ.
    ///
    /// ⚠ Needs a card: look for no SKIPPED line.
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn cuda_the_cards_drafter_reads_as_the_composed_one() -> Result<(), SwarmError> {
        use std::sync::atomic::Ordering::Relaxed;
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let Ok(card) = Device::new_cuda(0) else {
            eprintln!("SKIPPED: no card");
            return Ok(());
        };
        const WIDE: usize = 512;
        let rows = |n: usize, seed: usize| {
            Tensor::from_vec(values(n * WIDE, seed as u64), (1, n, WIDE), &card)
                .map_err(SwarmError::internal)
        };
        let (plain, eight) = (GgmlDType::F32, GgmlDType::Q8_0);
        for (convolutions, kept_as, read_before, off) in [
            (false, plain, 300, 5e-3),
            (true, plain, 300, 5e-3),
            (true, plain, 700, 5e-2),
            (true, eight, 300, 0.0),
        ] {
            let made_up = |rounded_as: GgmlDType, kept_as: GgmlDType| {
                let made = (convolutions, rounded_as, kept_as);
                a_made_up_drafter_on(&card, (WIDE, 4, 2, 128, 640), Some(600), made)
                    .map_err(SwarmError::internal)
            };
            let mut drafter = made_up(kept_as, kept_as)?;
            let run = |drafter: &BlockDrafter, composed: bool| -> Result<Vec<f32>, SwarmError> {
                COMPOSED_IN_TEST.store(composed, Relaxed);
                let mut cache = BlockCache::default();
                let mut written = Vec::new();
                let mut drafted = || -> Result<(), SwarmError> {
                    drafter.take_in(&mut cache, &rows(read_before, 77)?, 0, false)?;
                    for (round, (unread, guesses)) in
                        [(3, 15), (0, 4), (16, 15), (1, 1)].into_iter().enumerate()
                    {
                        let reply = Drafting {
                            cache: &mut cache,
                            context: (unread > 0).then(|| rows(unread, 5 + round)).transpose()?,
                            anchor: 0,
                            guesses,
                            kv_reserve: 0,
                            for_the_owner: false,
                            over: super::super::GuessOver::Everything,
                        };
                        let out =
                            drafter.blocks_forward(rows(guesses + 1, 50 + round)?, &mut [reply])?;
                        let out = out.flatten_all().and_then(|o| o.to_vec1::<f32>());
                        written.extend(out.map_err(SwarmError::internal)?);
                    }
                    Ok(())
                };
                let done = drafted();
                COMPOSED_IN_TEST.store(false, Relaxed);
                done.map(|()| written)
            };
            let composed = run(&drafter, true)?;
            // Its weights of eight bits joined as a load joins them: the same products.
            let layers = std::mem::take(&mut drafter.layers).into_iter();
            drafter.layers = layers
                .map(|layer| layer.joined_on_a_card(&card))
                .collect::<candle_core::Result<_>>()
                .map_err(SwarmError::internal)?;
            for layer in &drafter.layers {
                let joined = kept_as == eight;
                assert_eq!(layer.wk.one_weight_with(&layer.wv), joined);
                assert_eq!(layer.gate.one_weight_with(&layer.up), joined);
            }
            // None of the three stood aside: two layers, four blocks; Q and K of each and K of what
            // was read before, and V where it is a share of a joined product (alone it is a copy,
            // which the kernel leaves be); each layer's two convolutions, before and after.
            let launched = || {
                [
                    crate::inference::decode_attn::tiled_tree_calls(),
                    HEADS_ON_THE_CARD.load(Relaxed),
                    card::LAUNCHED.load(Relaxed),
                ]
            };
            let before = launched();
            let on_kernels = run(&drafter, false)?;
            let after = launched();
            let (attended, heads, convolved) = (
                after[0] - before[0],
                after[1] - before[1],
                after[2] - before[2],
            );
            assert_eq!(attended, 8);
            let values = if kept_as == eight { 10 } else { 0 };
            assert_eq!(heads, 18 + values, "projections of {kept_as:?}");
            assert_eq!(convolved > 0, convolutions, "{convolved} convolutions");
            let apart = |(a, b): (&f32, &f32)| (a - b).abs() / a.abs().max(1.0);
            let apart = composed.iter().zip(&on_kernels).map(apart);
            let (at, most) = (apart.enumerate())
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            let what = format!("convolutions {convolutions}, {kept_as:?}, {read_before} read");
            eprintln!("{what}: {most:.1e} apart at most");
            if kept_as == eight {
                // A product of eight bits rounds its input, and the kernel for a joined weight is
                // not always the one for its parts: each is held to the same weights in floats.
                let exact = run(&made_up(eight, plain)?, true)?;
                let from_exact = |got: &[f32]| {
                    let squares = got
                        .iter()
                        .zip(&exact)
                        .map(|(g, e)| f64::from(g - e).powi(2));
                    (squares.sum::<f64>() / exact.len() as f64).sqrt()
                };
                let (apart, joined) = (from_exact(&composed), from_exact(&on_kernels));
                eprintln!("{what}: rms {apart:.4} from the exact products, joined {joined:.4}");
                assert!(joined < apart * 1.5, "{what}: {joined} against {apart}");
                continue;
            }
            let (a, b) = (composed[at], on_kernels[at]);
            assert!(most <= off, "{what}: value {at} {a} composed, {b}");
        }
        Ok(())
    }

    /// Several replies' blocks in one forward are each the block it is alone
    /// (#790): whatever the others' lengths, their unread rows and how many
    /// guesses they ask, and each cache is left as its own forward leaves it,
    /// so the round after is the same too.
    #[test]
    fn blocks_drafted_together_are_each_the_block_drafted_alone() -> Result<(), SwarmError> {
        // Of each reply and round: rows not read yet, guesses asked.
        const ROUNDS: [[(usize, usize); 3]; 3] = [
            [(3, 4), (9, 2), (1, 7)],
            [(2, 7), (0, 3), (5, 1)],
            [(1, 1), (4, 7), (1, 5)],
        ];
        let rows = |n: usize, seed: usize| {
            Tensor::from_vec(values(n * 16, seed as u64), (1, n, 16), &Device::Cpu)
                .map_err(SwarmError::internal)
        };
        for convolutions in [false, true] {
            let drafter = a_made_up_drafter(convolutions).map_err(SwarmError::internal)?;
            let run = |together: bool| -> Result<Vec<Vec<f32>>, SwarmError> {
                let mut caches: [BlockCache; 3] = Default::default();
                // One has read a stretch of its prompt before.
                drafter.take_in(&mut caches[1], &rows(11, 77)?, 0, false)?;
                let mut written = Vec::new();
                for (turn, asked) in ROUNDS.iter().enumerate() {
                    let mut replies = Vec::new();
                    let mut embedded = Vec::new();
                    for (i, (cache, &(unread, guesses))) in caches.iter_mut().zip(asked).enumerate()
                    {
                        let seed = 1000 + 10 * turn + i;
                        embedded.push(rows(guesses + 1, seed)?);
                        replies.push(Drafting {
                            cache,
                            context: (unread > 0).then(|| rows(unread, 5 * seed)).transpose()?,
                            anchor: 0,
                            guesses,
                            kv_reserve: 0,
                            for_the_owner: false,
                            over: super::super::GuessOver::Everything,
                        });
                    }
                    let out = if together {
                        let all = Tensor::cat(&embedded, 1).map_err(SwarmError::internal)?;
                        drafter.blocks_forward(all, &mut replies)?
                    } else {
                        let each: Vec<Tensor> = embedded
                            .into_iter()
                            .zip(replies.chunks_mut(1))
                            .map(|(block, reply)| drafter.blocks_forward(block, reply))
                            .collect::<Result<_, _>>()?;
                        Tensor::cat(&each, 1).map_err(SwarmError::internal)?
                    };
                    let out: Vec<Vec<f32>> = out
                        .squeeze(0)
                        .and_then(|o| o.to_vec2())
                        .map_err(SwarmError::internal)?;
                    assert_eq!(out.len(), asked.iter().map(|(_, g)| g).sum::<usize>());
                    written.extend(out);
                }
                assert_eq!([caches[0].len, caches[1].len, caches[2].len], [6, 24, 7]);
                Ok(written)
            };
            let (alone, together) = (run(false)?, run(true)?);
            for (row, (a, b)) in alone.iter().zip(&together).enumerate() {
                for (a, b) in a.iter().zip(b) {
                    assert!(
                        (a - b).abs() <= 1e-4 * a.abs().max(1.0),
                        "convolutions {convolutions}, guess {row}: {a} alone, {b} together"
                    );
                }
            }
        }
        Ok(())
    }

    /// The walk is llama.cpp's: the whole `k × k` lattice as
    /// `build_dflash2_selector` packs it (position 1 against the anchor,
    /// repeated over every predecessor; the rest against the row before's
    /// candidates; `score[s][q] = succ[cand_s]·(pred[q] ⊙ gate) + unary[s]`),
    /// walked as `common/speculative.cpp` does — from predecessor 0, each
    /// position's best successor (`std::max_element`, the first of equal
    /// maxima) the next one's predecessor. A tie is planted to show the first
    /// is kept.
    #[test]
    fn the_selectors_walk_is_llama_cpps() -> Result<(), SwarmError> {
        let (words, rank, k, positions) = (40usize, 8usize, 4usize, 6usize);
        let prev_book = values(words * rank, 3);
        let next_book = values(words * rank, 5);
        let row = |book: &[f32], w: u32| book[w as usize * rank..(w as usize + 1) * rank].to_vec();
        for seed in 0..20u64 {
            let picks = values(positions * k, 100 + seed);
            let ranked: Vec<Vec<(u32, f32)>> = (0..positions)
                .map(|p| {
                    (0..k)
                        .map(|s| {
                            let w = ((picks[p * k + s] + 1.0) * 0.5 * words as f32) as u32;
                            (w.min(words as u32 - 1), picks[p * k + s] * 3.0)
                        })
                        .collect()
                })
                .collect();
            let gates: Vec<Vec<f32>> = (0..positions)
                .map(|p| values(rank, 900 + seed * 31 + p as u64))
                .collect();
            let anchor = (seed % words as u64) as u32;
            // llama.cpp's lattice, then its walk.
            let mut predecessor = 0usize;
            let mut want = Vec::new();
            for p in 0..positions {
                let preds: Vec<u32> = if p == 0 {
                    vec![anchor]
                } else {
                    ranked[p - 1].iter().map(|c| c.0).collect()
                };
                let lattice: Vec<Vec<f32>> = (0..k)
                    .map(|q| {
                        let pred = row(&prev_book, preds[if preds.len() == 1 { 0 } else { q }]);
                        (0..k)
                            .map(|s| {
                                let succ = row(&next_book, ranked[p][s].0);
                                (0..rank)
                                    .map(|r| succ[r] * pred[r] * gates[p][r])
                                    .sum::<f32>()
                                    + ranked[p][s].1
                            })
                            .collect()
                    })
                    .collect();
                let scores = &lattice[predecessor];
                let best = scores
                    .iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                        if v > bv {
                            (i, v)
                        } else {
                            (bi, bv)
                        }
                    })
                    .0;
                predecessor = best;
                want.push(ranked[p][best].0);
            }
            let got = selector_walk(
                anchor,
                &ranked,
                &gates,
                |w| Ok(row(&prev_book, w)),
                |w| Ok(row(&next_book, w)),
            )?;
            assert_eq!(got, want, "seed {seed}");
        }
        // Two candidates tie: the first is kept, as `std::max_element` keeps it.
        let ranked = vec![vec![(3u32, 1.0f32), (4, 1.0)]];
        let flat = |_: u32| Ok(vec![0.0f32; rank]);
        assert_eq!(
            selector_walk(0, &ranked, &[vec![1.0; rank]], flat, flat)?,
            vec![3]
        );
        Ok(())
    }

    /// A DFlash 2 tree's trunk is the selector's chain: each row's pick goes
    /// first, wherever it ranked (past the tree's `k` too), and the rest keep
    /// their rank order, cut to `k` — so `GrownTree::from_marginals` takes
    /// the picks whole and offers siblings best first after them.
    #[test]
    fn a_dflash2_trees_trunk_is_the_selectors_chain() {
        let rows = vec![
            vec![(10, -0.1), (11, -0.5), (12, -1.0), (13, -2.0)],
            vec![(20, -0.2), (21, -0.3), (22, -0.9), (23, -3.0)],
            vec![(30, -0.1), (31, -0.4), (32, -0.6), (33, -0.7)],
        ];
        let first = with_picks_first(rows.clone(), &[10, 22, 33], 3);
        assert_eq!(
            first,
            vec![
                vec![(10, -0.1), (11, -0.5), (12, -1.0)],
                vec![(22, -0.9), (20, -0.2), (21, -0.3)],
                vec![(33, -0.7), (30, -0.1), (31, -0.4)],
            ]
        );
        let tree = crate::inference::draft_tree::GrownTree::from_marginals(&first, 3, 3);
        assert_eq!(tree.tokens, vec![10, 22, 33]);
        assert_eq!(tree.parents, vec![None, Some(0), Some(1)]);
    }

    /// A codebook row read on its own is the row the whole table
    /// dequantizes to — at Q8_0 (the published file's type) and f32.
    #[test]
    fn a_codebook_row_is_the_tables_row() -> Result<(), Box<dyn std::error::Error>> {
        let (words, rank) = (37usize, 64usize);
        let table = Tensor::from_slice(&values(words * rank, 11), (words, rank), &Device::Cpu)?;
        for dtype in [GgmlDType::Q8_0, GgmlDType::F32] {
            let q = QTensor::quantize(&table, dtype)?;
            let whole: Vec<Vec<f32>> = q.dequantize(&Device::Cpu)?.to_vec2()?;
            let dir = tempfile::tempdir()?;
            let path = dir.path().join("codebook.gguf");
            let mut out = std::fs::File::create(&path)?;
            gguf_file::write(&mut out, &[], &[("selector_successor.weight", &q)])?;
            drop(out);
            let mut file = std::io::BufReader::new(std::fs::File::open(&path)?);
            let ct = gguf_file::Content::read(&mut file)?;
            let book = Codebook::read(&ct, &mut file, "selector_successor.weight", rank)?;
            assert_eq!(book.words, words);
            for (w, want) in whole.iter().enumerate() {
                assert_eq!(&book.row(w as u32)?, want, "{dtype:?} word {w}");
            }
            assert!(book.row(words as u32).is_err(), "a word past the table");
            assert!(
                Codebook::read(&ct, &mut file, "selector_successor.weight", rank / 2).is_err(),
                "a table whose rows are not the rank"
            );
        }
        Ok(())
    }

    /// z-lab's `_attention_mask`, written out: query `i` of `q_len` at
    /// `key_len − q_len + i`, key `j`.
    fn reference_sees(
        i: usize,
        j: usize,
        q_len: usize,
        key_len: usize,
        causal: bool,
        w: Option<usize>,
    ) -> bool {
        let qp = (key_len - q_len + i) as i64;
        let kp = j as i64;
        let mut seen = true;
        if causal {
            seen &= kp <= qp;
        }
        if let Some(w) = w.map(|w| w as i64) {
            seen &= qp - kp < w;
            if !causal {
                seen &= kp - qp < w;
            }
        }
        seen
    }

    /// The block's mask is the reference's at every shape it is asked:
    /// one way and both, a window that binds and one that does not.
    #[test]
    fn a_blocks_mask_is_the_references() -> candle_core::Result<()> {
        let dev = Device::Cpu;
        for &(rows, start) in &[(1usize, 0usize), (4, 0), (8, 3), (16, 40), (16, 5)] {
            for &one_way in &[false, true] {
                for &window in &[None, Some(8usize), Some(4096)] {
                    let keys = start + rows;
                    let mask = block_mask(rows, start, one_way, window, &dev)?;
                    let got: Vec<Vec<f32>> = match &mask {
                        Some(m) => m.to_vec2()?,
                        None => vec![vec![0.0; keys]; rows],
                    };
                    for (i, row) in got.iter().enumerate() {
                        for (j, &v) in row.iter().enumerate() {
                            let want = reference_sees(i, j, rows, keys, one_way, window);
                            assert_eq!(
                                v == 0.0,
                                want,
                                "rows {rows} start {start} one_way {one_way} window {window:?} at ({i}, {j})"
                            );
                        }
                    }
                    if !one_way && window.is_none_or(|w| keys <= w) {
                        assert!(mask.is_none(), "a mask that hides nothing is not built");
                    }
                }
            }
        }
        Ok(())
    }

    /// A drafter file runs only as written: a tensor the loader never read is
    /// refused by name — gpt-oss's drafter's attention biases were skipped in
    /// silence before 2026-12-02 — the first by name and the rest counted; a
    /// file read whole is not refused.
    #[test]
    fn a_drafter_tensor_the_loader_never_read_is_refused_by_name() {
        let names: Vec<String> = [
            "fc.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_q.bias",
            "blk.0.attn_k.bias",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let mut read: std::collections::HashSet<String> = names[..2].iter().cloned().collect();
        assert_eq!(
            unread_tensors(names.iter(), &read).as_deref(),
            Some("tensor blk.0.attn_k.bias and 1 more are not built")
        );
        read.insert("blk.0.attn_k.bias".into());
        assert_eq!(
            unread_tensors(names.iter(), &read).as_deref(),
            Some("tensor blk.0.attn_q.bias is not built")
        );
        read.insert("blk.0.attn_q.bias".into());
        assert_eq!(unread_tensors(names.iter(), &read), None);
    }

    /// gpt-oss's drafter names its target's YaRN (EntityDeletr's
    /// `gpt-oss-20b-DFlash.gguf`, header read 2026-12-02: a factor of 32 over
    /// 4,096, ramps 32 and 1): read as a model's scaling is read, and run. A
    /// type or a ramp this build would turn otherwise is refused by name; a
    /// file naming none — every other drafter here — turns plainly.
    #[test]
    fn a_drafters_rope_scaling_is_run_as_its_file_says_or_refused() {
        use crate::inference::split::gguf_meta::sliding_window_tests::header;
        use crate::inference::split::rope::{LayerRope, RopeScaling, Yarn};
        use gguf_file::Value;
        let gpt_oss = |beta_fast: f32| {
            vec![
                ("dflash.rope.scaling.type", Value::String("yarn".into())),
                ("dflash.rope.scaling.factor", Value::F32(32.0)),
                (
                    "dflash.rope.scaling.original_context_length",
                    Value::U32(4_096),
                ),
                ("dflash.rope.scaling.yarn_beta_fast", Value::F32(beta_fast)),
                ("dflash.rope.scaling.yarn_beta_slow", Value::F32(1.0)),
            ]
        };
        let file = header("dflash", gpt_oss(32.0));
        assert_eq!(rope_scaling_refusal(&file), None);
        assert_eq!(
            LayerRope::read(&file, 150_000.0).scaling,
            RopeScaling::Yarn(Yarn {
                freq_scale: 1.0 / 32.0,
                original_context: 4_096.0,
                attn_factor: 1.0,
            })
        );
        let steeper = rope_scaling_refusal(&header("dflash", gpt_oss(16.0)));
        assert!(
            steeper
                .as_deref()
                .is_some_and(|why| why.contains("yarn_beta_fast")),
            "{steeper:?}"
        );
        let longrope = header(
            "dflash",
            vec![("dflash.rope.scaling.type", Value::String("longrope".into()))],
        );
        assert!(rope_scaling_refusal(&longrope).is_some());
        let plain = header("dflash", vec![]);
        assert_eq!(rope_scaling_refusal(&plain), None);
        assert_eq!(LayerRope::read(&plain, 10_000.0).scaling, RopeScaling::NONE);
    }

    /// A drafter is given the rows it was trained on or refused by name: beside
    /// a model with several streams what the attention reads, said outright or
    /// by a file for Qwen4 written before there was a key for it.
    #[test]
    fn a_drafter_trained_on_other_rows_is_refused() {
        use crate::inference::split::gguf_meta::sliding_window_tests::header;
        use gguf_file::Value;
        let refused = |key: Option<(&'static str, &str)>, mixes_streams| {
            let keys = key.map(|(k, v)| (k, Value::String(v.into())));
            tap_refusal(&header("dflash", keys.into_iter().collect()), mixes_streams)
        };
        let tap = |v| Some(("dflash.target_feature_tap", v));
        let of = |v| Some(("general.base_model.0.name", v));
        assert_eq!(refused(tap("attn_input"), true), None);
        assert_eq!(refused(of("Qwen4 35B A3B"), true), None);
        assert_eq!(refused(of("Qwen4-35B-A3B"), true), None);
        assert_eq!(refused(None, false), None);
        assert_eq!(refused(tap("layer_input"), false), None);

        for (key, mixes_streams) in [
            (tap("layer_input"), true),
            (of("Qwen3.8 Flash Next"), true),
            (None, true),
            (tap("attn_input"), false),
            (tap("something new"), false),
        ] {
            let why = refused(key, mixes_streams);
            assert!(
                why.is_some_and(|w| w.contains("target_feature_tap")),
                "{key:?}"
            );
        }
    }

    /// A layer's attention biases are read where the file has them, as f32
    /// and each as wide as its projection's output — one of another width is
    /// refused by name — and each is added to every row of its projection.
    #[test]
    fn a_drafters_attention_biases_are_read_at_their_widths_and_added_to_every_row(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let dev = Device::Cpu;
        let file: std::collections::HashMap<String, usize> = [
            ("blk.0.attn_q.bias", 4usize),
            ("blk.0.attn_k.bias", 2),
            ("blk.0.attn_output.bias", 3),
        ]
        .into_iter()
        .map(|(name, width)| (name.to_string(), width))
        .collect();
        let mut tensor = |name: String| -> Result<QTensor, SwarmError> {
            let counting = Tensor::arange(0f32, file[&name] as f32, &Device::Cpu)
                .map_err(SwarmError::internal)?;
            QTensor::quantize(&counting, GgmlDType::F32).map_err(SwarmError::internal)
        };
        let has = |name: &str| file.contains_key(name);
        let biases = attention_biases(has, &mut tensor, 0, [4, 2, 2, 3], &dev)?;
        assert!(biases.v.is_none(), "a bias the file lacks is none");
        assert_eq!(biases.k.as_ref().map(|k| k.dims().to_vec()), Some(vec![2]));
        assert_eq!(biases.o.as_ref().map(|o| o.dims().to_vec()), Some(vec![3]));
        let rows = plus_bias(
            Tensor::ones((1, 2, 4), DType::F32, &dev)?,
            biases.q.as_ref(),
        )?;
        assert_eq!(
            rows.to_vec3::<f32>()?,
            vec![vec![vec![1.0, 2.0, 3.0, 4.0], vec![1.0, 2.0, 3.0, 4.0]]]
        );
        let narrow = attention_biases(has, &mut tensor, 0, [4, 2, 2, 5], &dev);
        assert!(
            narrow
                .as_ref()
                .is_err_and(|why| why.contains("attn_output.bias")),
            "{:?}",
            narrow.err()
        );
        Ok(())
    }
}
