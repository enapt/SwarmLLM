//! Gemma 4's own helper (`gemma4-assistant`, FUTURE_WORK #745): four small layers that guess the next words by attending the BIG
//! model's cache. They have a query and no key or value, so the helper reads no prompt and keeps no cache of its own.
//!
//! Prior art: llama.cpp master `src/models/gemma4-assistant.cpp` (the graph), `src/llama-model.cpp` (`share`: a windowed layer reads the
//! big model's layer n-2, a global one n-1), `common/speculative.cpp` (`is_mem_shared`); HF `gemma4_assistant`. Followed step by step.
//! The one thing to get wrong: every guess of a round stands at the SAME position, that of the first word not yet in the cache, because
//! the cache holds nothing for the guesses. A position that advanced per guess would ask about rows that are not there.
//!
//! Standing at one position and writing nothing, any number of guesses can be asked at once: a tree of them costs one forward a LEVEL
//! ([`SplitModel::shared_kv_tree`]), as many as a chain of that depth. And it needs only the model's last two layers, so it sits as well on
//! a split's LAST segment, whose answer then carries the next round's guesses (`inference::far_guesses`): no hidden state travels for them.

use std::path::Path;

use candle_core::quantized::gguf_file::Content;
use candle_core::{DType, Device, IndexOp, Tensor, D};
use candle_nn::Module;

use super::kv_cache::{KvCacheEntry, KvHome, LayerKv};
use super::model::SplitModel;
use super::mtp::{coupled_pick, GuessPick};
use super::token_embedding::TokenEmbedding;
use super::{CoupledGuessing, KvCacheStore, QMatMul};
use crate::error::SwarmError;
use crate::inference::residual_norm::RmsNorm;

/// The helper's file, beside the model's parts.
pub(crate) const SHARED_KV_HEAD_FILE: &str = "assistant.gguf";

/// How many of the big model's last layers it reads the caches of.
pub(crate) const HELPER_READS_LAYERS: u32 = 2;

struct Block {
    attn_norm: RmsNorm,
    wq: QMatMul,
    q_norm: RmsNorm,
    wo: QMatMul,
    after_attn: RmsNorm,
    ffn_norm: RmsNorm,
    up: QMatMul,
    gate: QMatMul,
    down: QMatMul,
    after_ffn: RmsNorm,
    scale: f64,
    /// Reads the big model's last global layer; else its last windowed one.
    global: bool,
    heads: usize,
    head_dim: usize,
    /// Radians a position turns each pair by.
    turns: Tensor,
}

/// The rows of the big model's cache one round's guesses read: its first `until` positions, then the rows `past` them (counted from `until`,
/// ascending) that the reply kept of the check which wrote them. A walked check leaves the guesses it refused in the cache until the next
/// forward cuts them, and a tree's kept path need not sit in consecutive rows.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReplyRows<'a> {
    pub until: usize,
    pub past: &'a [usize],
}

impl ReplyRows<'_> {
    /// Every row of a cache that holds the reply and nothing else.
    pub(crate) fn all(positions: usize) -> Self {
        Self {
            until: positions,
            past: &[],
        }
    }

    /// The position of the first word the cache does not hold.
    pub(crate) fn at(&self) -> usize {
        self.until + self.past.len()
    }
}

/// One layer's keys and values as a round's guesses read them: the cache's own rows on a processor, whose kernels read them as they are
/// stored; a copy in f32, consecutive in memory, on a card.
struct Seen {
    k: Tensor,
    v: Tensor,
    /// `[1, 1, 1, rows]`, minus infinity over rows between those read; `None` where they are consecutive.
    hidden: Option<Tensor>,
}

impl Seen {
    /// `rows` of `kv`, for a layer that sees `window` positions, its own included.
    fn of(
        kv: &LayerKv,
        rows: ReplyRows<'_>,
        window: Option<usize>,
        device: &Device,
    ) -> candle_core::Result<Self> {
        let (Some(k), Some(v)) = (kv.k()?, kv.v()?) else {
            candle_core::bail!("the big model's cache is empty")
        };
        let from = kv.held_from();
        let first = window
            .map_or(0, |w| (rows.at() + 1).saturating_sub(w))
            .max(from);
        // Each row the round reads, by its place in the buffer.
        let mut read: Vec<usize> = (first.min(rows.until)..rows.until)
            .map(|p| p - from)
            .collect();
        let past = rows.past.get(first.saturating_sub(rows.until)..);
        read.extend(past.unwrap_or(&[]).iter().map(|&r| rows.until - from + r));
        let (Some(&start), Some(&last)) = (read.first(), read.last()) else {
            candle_core::bail!("the big model's cache holds none of the rows a guess reads")
        };
        let held = k.dim(2)?;
        if last >= held || read.windows(2).any(|w| w[0] >= w[1]) {
            candle_core::bail!("a guess reads row {last} of a cache of {held}")
        }
        let len = last + 1 - start;
        let hidden = (len > read.len())
            .then(|| {
                let mut mask = vec![f32::NEG_INFINITY; len];
                for r in &read {
                    mask[r - start] = 0.0;
                }
                Tensor::from_vec(mask, (1, 1, 1, len), device)
            })
            .transpose()?;
        let in_place = device.is_cpu() && k.device().is_cpu();
        let taken = |t: Tensor| {
            let rows = t.narrow(2, start, len)?;
            if in_place {
                Ok(rows)
            } else {
                Self::wide(&rows)?.to_device(device)?.contiguous()
            }
        };
        Ok(Self {
            k: taken(k)?,
            v: taken(v)?,
            hidden,
        })
    }

    /// `rows` as f32 VALUES: a processor keeps a row as 8-bit blocks (#606), whose bytes are no numbers.
    fn wide(rows: &Tensor) -> candle_core::Result<Tensor> {
        super::kv_write::values_of(rows, DType::F32)
    }

    /// What `q`, `[1, heads, words, head]`, reads of these rows, in the same shape; every word sees all of them. No 1/sqrt(head): the
    /// helper's queries are normed. On a processor by the big model's own attention kernels, which take the rows as the cache holds them:
    /// widened for a matrix product, both layers' whole history would be written out once a round.
    fn attended_by(&self, q: &Tensor) -> candle_core::Result<Tensor> {
        use crate::inference::{decode_attn, prefill_attn};
        let asked = q.dim(2)?;
        if q.device().is_cpu() {
            let len = self.k.dim(2)?;
            let mask = self
                .hidden
                .as_ref()
                .map(|m| m.broadcast_as((1, 1, asked, len)))
                .transpose()?;
            let kernel = if asked == 1 {
                decode_attn::gqa_decode_attention_cpu
            } else {
                prefill_attn::gqa_prefill_attention_cpu
            };
            if let Some(read) = kernel(q, &self.k, &self.v, mask.as_ref(), 1.0, None, 0, None)? {
                return Ok(read);
            }
        }
        self.by_products(q)
    }

    /// [`Self::attended_by`] as two matrix products: a card, and whatever the processor's kernels decline.
    fn by_products(&self, q: &Tensor) -> candle_core::Result<Tensor> {
        let (_, heads, asked, head) = q.dims4()?;
        // [1, key heads, queries a key head x words, head] against [1, key heads, rows, head].
        let (k, v) = (Self::wide(&self.k)?, Self::wide(&self.v)?);
        let groups = k.dim(1)?;
        let q = q.reshape((1, groups, heads / groups * asked, head))?;
        let mut scores = q.contiguous()?.matmul(&k.transpose(2, 3)?.contiguous()?)?;
        if let Some(hidden) = &self.hidden {
            scores = scores.broadcast_add(hidden)?;
        }
        candle_nn::ops::softmax_last_dim(&scores)?
            .matmul(&v.contiguous()?)?
            .reshape((1, heads, asked, head))
    }
}

/// The most guesses a round grows on a processor, and how many of them one forward asks. A forward there reads the whole helper from memory
/// (428 MB for the 12B's) whatever it asks, and every guess scores 262,144 words: the card's 63 guesses, fifteen a forward, took ~301 ms a
/// round on 8 cores, more than the plain step they were to save (2026-12-26), while the asking computer sent 6-10 of them. Two a forward buy
/// the same dozen guesses six words deep. And no forward is taken for a guess whose path has less than e^-1 = 37% to be reached (#778): the
/// followers read by then fill the dozen. Measured: -3 and -2 save nothing, -1 a tenth of a reply, -0.6 no more than that.
const GUESSES_ON_A_PROCESSOR: super::row_tree::RowTree = super::row_tree::RowTree {
    nodes: 12,
    per_step: 2,
    least_path_logp: -1.0,
};

/// [`GUESSES_ON_A_PROCESSOR`]'s `least_path_logp`, or `SWARMLLM_HELPER_STOP` for a measurement (-99: every guess of the dozen is grown).
fn least_path_logp_on_a_processor() -> f32 {
    static LEAST: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *LEAST.get_or_init(|| {
        std::env::var("SWARMLLM_HELPER_STOP")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| *v <= 0.0)
            .unwrap_or(GUESSES_ON_A_PROCESSOR.least_path_logp)
    })
}

pub(crate) struct SharedKvHead {
    /// The big model's token table, and what a row of it is multiplied by: the helper reads each word as that model does.
    table: TokenEmbedding,
    scale: f64,
    pre: QMatMul,
    post: QMatMul,
    blocks: Vec<Block>,
    norm: RmsNorm,
    /// Its own table, `[words, width]`, read as the output head.
    words: QMatMul,
    /// Positions a windowed layer sees, its own included.
    window: usize,
    /// The big model's width, and its last windowed and last global layer.
    target_width: usize,
    pub(crate) windowed_layer: usize,
    pub(crate) global_layer: usize,
    device: Device,
    pub(crate) bytes: u64,
}

fn err(what: &str) -> impl Fn(candle_core::Error) -> SwarmError + '_ {
    move |e| SwarmError::Internal(format!("Gemma 4 helper, {what}: {e}"))
}

impl SharedKvHead {
    pub(super) fn on_a_card(&self) -> bool {
        self.device.is_cuda()
    }

    /// The tree grown here for one asked for in `shape`: no larger than pays on a processor ([`GUESSES_ON_A_PROCESSOR`]).
    fn shape_here(&self, shape: super::row_tree::RowTree) -> super::row_tree::RowTree {
        if !self.device.is_cpu() {
            return shape;
        }
        super::row_tree::RowTree {
            nodes: shape.nodes.min(GUESSES_ON_A_PROCESSOR.nodes),
            per_step: shape.per_step.min(GUESSES_ON_A_PROCESSOR.per_step),
            least_path_logp: shape.least_path_logp.max(least_path_logp_on_a_processor()),
        }
    }

    /// The helper in `dir`, for a model of `layers` layers and `width` values a row. An error names what does not match: a helper made for
    /// another size must never guess.
    pub(crate) fn load(
        dir: &Path,
        layers: usize,
        width: usize,
        (table, scale): (TokenEmbedding, f64),
        device: &Device,
    ) -> Result<Self, SwarmError> {
        let unusable = |why: String| {
            SwarmError::Validation(format!(
                "The Gemma 4 helper beside this model cannot be used: {why}"
            ))
        };
        let path = dir.join(SHARED_KV_HEAD_FILE);
        let mut file =
            std::io::BufReader::new(std::fs::File::open(&path).map_err(SwarmError::internal)?);
        let ct = Content::read(&mut file).map_err(err("header"))?;
        let arch = ct
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .cloned()
            .unwrap_or_default();
        if arch != "gemma4-assistant" {
            return Err(unusable(format!("its family is '{arch}'")));
        }
        let key = |k: &str| format!("gemma4-assistant.{k}");
        let number = |k: &str| {
            ct.metadata
                .get(&key(k))
                .and_then(|v| v.to_u32().ok())
                .map(|n| n as usize)
                .ok_or_else(|| unusable(format!("it does not say its {k}")))
        };
        let target_width = number("embedding_length_out")?;
        if target_width != width || layers < 2 {
            return Err(unusable(format!(
                "it was made for rows of {target_width} values, this model's have {width}"
            )));
        }
        let eps = ct
            .metadata
            .get(&key("attention.layer_norm_rms_epsilon"))
            .and_then(|v| v.to_f32().ok())
            .unwrap_or(1e-6) as f64;
        let base = |k: &str, or: f32| {
            ct.metadata
                .get(&key(k))
                .and_then(|v| v.to_f32().ok())
                .unwrap_or(or)
        };
        let (base_global, base_windowed) = (
            base("rope.freq_base", 1_000_000.0),
            base("rope.freq_base_swa", 10_000.0),
        );
        let windowed: Vec<bool> = match ct
            .metadata
            .get(&key("attention.sliding_window_pattern"))
            .and_then(|v| v.to_vec().ok())
        {
            Some(each) => each.iter().map(|v| v.to_bool().unwrap_or(false)).collect(),
            None => return Err(unusable("it does not say which layers are windowed".into())),
        };
        let blocks = number("block_count")?;
        if blocks == 0 || blocks > 64 || windowed.len() < blocks {
            return Err(unusable(format!(
                "{blocks} layers, {} of them described",
                windowed.len()
            )));
        }
        let mut bytes = 0u64;
        let mut tensor = |name: String| {
            ct.tensor(&mut file, &name, device)
                .inspect(|t| bytes += t.storage_size_in_bytes() as u64)
                .map_err(|e| SwarmError::Inference(format!("Gemma 4 helper, {name}: {e}")))
        };
        // Divisors of a global layer's turns (`rope_freqs.weight`), 1 where the file has none.
        let stretch: Option<Vec<f32>> = match ct.tensor_infos.contains_key("rope_freqs.weight") {
            true => Some(
                tensor("rope_freqs.weight".into())?
                    .dequantize(&Device::Cpu)
                    .and_then(|t| t.flatten_all()?.to_vec1())
                    .map_err(err("rope_freqs"))?,
            ),
            false => None,
        };
        let heads = number("attention.head_count")?;
        let mut held = Vec::with_capacity(blocks);
        for (i, &windowed) in windowed.iter().take(blocks).enumerate() {
            let head_dim = number(if windowed {
                "attention.key_length_swa"
            } else {
                "attention.key_length"
            })?;
            let base = if windowed { base_windowed } else { base_global };
            let turns: Vec<f32> = (0..head_dim / 2)
                .map(|p| {
                    let by = match (&stretch, windowed) {
                        (Some(s), false) => s.get(p).copied().unwrap_or(1.0),
                        _ => 1.0,
                    };
                    1.0 / (by * base.powf(2.0 * p as f32 / head_dim as f32))
                })
                .collect();
            let mut weight = |part: &str| tensor(format!("blk.{i}.{part}.weight"));
            let scale = weight("layer_output_scale")?
                .dequantize(&Device::Cpu)
                .and_then(|t| t.flatten_all()?.get(0)?.to_scalar::<f32>())
                .map_err(err("scale"))?;
            let norm = |t| RmsNorm::from_qtensor(t, eps).map_err(err("norm"));
            let matrix = |t| QMatMul::from_qtensor(t).map_err(err("matrix"));
            held.push(Block {
                attn_norm: norm(weight("attn_norm")?)?,
                wq: matrix(weight("attn_q")?)?,
                q_norm: norm(weight("attn_q_norm")?)?,
                wo: matrix(weight("attn_output")?)?,
                after_attn: norm(weight("post_attention_norm")?)?,
                ffn_norm: norm(weight("ffn_norm")?)?,
                up: matrix(weight("ffn_up")?)?,
                gate: matrix(weight("ffn_gate")?)?,
                down: matrix(weight("ffn_down")?)?,
                after_ffn: norm(weight("post_ffw_norm")?)?,
                scale: f64::from(scale),
                global: !windowed,
                heads,
                head_dim,
                turns: Tensor::new(turns, device).map_err(err("turns"))?,
            });
        }
        let pre = QMatMul::from_qtensor(tensor("nextn.pre_projection.weight".into())?)
            .map_err(err("pre_projection"))?;
        let post = QMatMul::from_qtensor(tensor("nextn.post_projection.weight".into())?)
            .map_err(err("post_projection"))?;
        let norm = RmsNorm::from_qtensor(tensor("output_norm.weight".into())?, eps)
            .map_err(err("output_norm"))?;
        let words =
            QMatMul::from_qtensor(tensor("token_embd.weight".into())?).map_err(err("words"))?;
        let window = number("attention.sliding_window")?;
        Ok(Self {
            table,
            scale,
            pre,
            post,
            blocks: held,
            norm,
            words,
            window,
            target_width,
            windowed_layer: layers - 2,
            global_layer: layers - 1,
            device: device.clone(),
            bytes,
        })
    }

    /// A tree of guesses after a word, the row before it and its position, no larger than pays on this helper's device ([`Self::shape_here`]).
    fn grown(
        &self,
        (next_token, hidden, at): (u32, &Tensor, usize),
        shape: super::row_tree::RowTree,
        reply: (
            &crate::types::SamplingParams,
            &[u32],
            Option<&crate::inference::coupled_noise::CoupledNoise>,
        ),
        ask: &mut super::row_tree::AskRows<'_>,
    ) -> Result<crate::inference::draft_tree::GrownTree, SwarmError> {
        super::row_tree::grown_by_rows(next_token, hidden, at, self.shape_here(shape), reply, ask)
    }

    /// `words` as the big model reads them: `[1, words, target width]`, scaled, on the helper's device.
    fn embedded(&self, words: &[u32]) -> candle_core::Result<Tensor> {
        let rows = self
            .table
            .forward(&Tensor::new(words, &self.table.device())?.unsqueeze(0)?)?
            .to_device(&self.device)?
            .to_dtype(DType::F32)?;
        rows.affine(self.scale, 0.0)
    }

    /// Guesses, one a word of `words`: each one's scores of the word after it, `[words, vocabulary]`, and the hidden rows the guesses after
    /// them start from.
    ///
    /// `hidden`, `[1, words, target width]`: for each, the big model's row before it, after the final norm (the first guess of a round), or
    /// this function's own. `at`: the position of the first word the cache does not hold, the same for every guess of a round. `windowed`,
    /// `global`: the big model's last two layers' rows. No guess reads another of the same call.
    fn guess(
        &self,
        words: &[u32],
        hidden: &Tensor,
        at: usize,
        windowed: &Seen,
        global: &Seen,
    ) -> Result<(Tensor, Tensor), SwarmError> {
        let hidden = hidden.to_device(&self.device).map_err(err("hidden"))?;
        if hidden.dims() != [1, words.len(), self.target_width] {
            return Err(SwarmError::Internal(format!(
                "Gemma 4 helper: rows of {:?} for {} words",
                hidden.dims(),
                words.len()
            )));
        }
        let both = self
            .embedded(words)
            .and_then(|e| Tensor::cat(&[e, hidden], 2))
            .map_err(err("input"))?;
        let mut x = self.pre.forward(&both).map_err(err("pre_projection"))?;
        for block in &self.blocks {
            let seen = if block.global { global } else { windowed };
            x = block.forward(&x, at, seen).map_err(err("layer"))?;
        }
        let row = self.norm.forward(&x).map_err(err("output_norm"))?;
        let scores = self
            .words
            .forward(&row)
            .and_then(|t| t.squeeze(0))
            .map_err(err("words"))?;
        let next = self.post.forward(&row).map_err(err("post_projection"))?;
        Ok((scores, next))
    }
}

impl Block {
    fn forward(&self, x: &Tensor, at: usize, seen: &Seen) -> candle_core::Result<Tensor> {
        let asked = x.dim(1)?;
        let q = self
            .wq
            .forward(&self.attn_norm.forward(x)?)?
            .reshape((1, asked, self.heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let q = self.turned(&self.q_norm.forward(&q)?, at)?;
        let read = seen
            .attended_by(&q)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((1, asked, self.heads * self.head_dim))?;
        let attended = self.wo.forward(&read)?;
        let x = (x + self.after_attn.forward(&attended)?)?;
        let h = self.ffn_norm.forward(&x)?;
        let h = self
            .down
            .forward(&(self.gate.forward(&h)?.gelu()? * self.up.forward(&h)?)?)?;
        (x + self.after_ffn.forward(&h)?)? * self.scale
    }

    /// `q`, `[1, heads, words, head]`, every row turned to position `at` in pairs half a head apart (ggml's NEOX order, as Gemma's).
    fn turned(&self, q: &Tensor, at: usize) -> candle_core::Result<Tensor> {
        let angles = (&self.turns * at as f64)?;
        let (cos, sin) = (angles.cos()?, angles.sin()?);
        let half = self.head_dim / 2;
        let (a, b) = (
            q.narrow(D::Minus1, 0, half)?,
            q.narrow(D::Minus1, half, half)?,
        );
        Tensor::cat(
            &[
                (a.broadcast_mul(&cos)? - b.broadcast_mul(&sin)?)?,
                (a.broadcast_mul(&sin)? + b.broadcast_mul(&cos)?)?,
            ],
            D::Minus1,
        )
    }
}

/// `SWARMLLM_GEMMA_HELPER=0` leaves the helper out: the A/B arm.
pub(crate) fn gemma_helper_on() -> bool {
    std::env::var("SWARMLLM_GEMMA_HELPER").map_or(true, |v| v != "0")
}

/// What the helper held in `dir` is charged beside the layers it reads: the figure [`SplitModel::attach_shared_kv_head`] weighs and a placement
/// leaves room for (`process_pool::LayerBytes::drafter`). `None` where none is held, or it is switched off.
pub(crate) fn helper_charged_in(dir: &Path) -> Option<u64> {
    if !gemma_helper_on() {
        return None;
    }
    std::fs::metadata(dir.join(SHARED_KV_HEAD_FILE))
        .ok()
        .filter(std::fs::Metadata::is_file)
        .map(|m| m.len())
}

/// Would a load of layers `run` of the model `ct` describes carry the helper, off the header: a Gemma 4 that keeps every layer's cache
/// (`SplitModel::a_run_the_helper_reads`, `attach_shared_kv_head`)?
pub(crate) fn helper_reads_a_run(ct: &Content, run: (usize, usize), block_count: usize) -> bool {
    super::gguf_arch_str(ct) == "gemma4"
        && run.1 >= block_count
        && run.0 + HELPER_READS_LAYERS as usize <= run.1
        && !ct.tensor_infos.contains_key(super::PER_LAYER_TOKEN_TABLE)
}

impl SplitModel {
    /// May a run of layers from `start` to this one's end carry the helper: the model's last two layers, whose caches it reads, its final
    /// norm and its output head?
    pub(super) fn a_run_the_helper_reads(&self, start: usize) -> bool {
        self.layer_end == self.total_layers
            && start + HELPER_READS_LAYERS as usize <= self.layer_end
            && self.output.is_some()
            && self.norm.is_some()
    }

    /// Attach Gemma 4's helper from `dir`, where it is there and this range ends the model: it reads the last two layers' caches and the row
    /// the output head reads. Charged like a block drafter: only while one conversation of the whole context still fits beside it.
    pub(crate) fn attach_shared_kv_head(&mut self, dir: &Path) {
        self.shared_kv_head = None;
        // An E2B or E4B shares its caches among its own layers: the last two hold none.
        if self.arch != super::ModelArch::Gemma4 || self.per_layer_inputs.is_some() {
            return;
        }
        let Some(takes) = helper_charged_in(dir) else {
            return;
        };
        let table = match self.word_rows() {
            Some(table) if self.a_run_the_helper_reads(self.layer_start) => table,
            _ => {
                tracing::info!(
                    "Gemma 4 helper not attached: this range does not end the model with the layers it reads"
                );
                return;
            }
        };
        // Beside the caches it reads, and paid from that memory's budget: a card split whose LAST layers the processor runs keeps both in
        // system memory, whose budget must be known (`block_drafter`'s rule).
        let device = self
            .layer_devices
            .last()
            .cloned()
            .unwrap_or_else(|| self.device.clone());
        let beside_a_card =
            !device.is_cuda() && self.layer_devices.iter().any(|device| device.is_cuda());
        let (budget, home) = if beside_a_card {
            (self.host_kv_budget_bytes, KvHome::Host)
        } else {
            (self.kv_budget_bytes, self.kv_home())
        };
        let one_conversation = self.one_conversation_in(home);
        if (beside_a_card && budget.is_none())
            || !super::block_drafter::fits_beside_one_conversation(budget, takes, one_conversation)
        {
            tracing::info!(
                mb = takes >> 20,
                budget_mb = ?budget.map(|b| b >> 20),
                one_conversation_mb = one_conversation >> 20,
                beside_a_card,
                "Gemma 4 helper not attached: no room beside one conversation"
            );
            self.no_helper_here(swarmllm_types::BlockDrafterState::NoRoom);
            return;
        }
        let table = (table, self.embedding_scale());
        match SharedKvHead::load(dir, self.total_layers, self.hidden_dim, table, &device) {
            Ok(head) => {
                let pays = if beside_a_card {
                    &mut self.host_kv_budget_bytes
                } else {
                    &mut self.kv_budget_bytes
                };
                if let Some(budget) = pays.as_mut() {
                    *budget = budget.saturating_sub(head.bytes);
                }
                let budget_left = *pays;
                tracing::info!(
                    mb = head.bytes >> 20,
                    budget_left_mb = ?budget_left.map(|b| b >> 20),
                    one_conversation_mb = one_conversation >> 20,
                    layers = head.blocks.len(),
                    on_card = device.is_cuda(),
                    from_layer = self.layer_start,
                    "Gemma 4 helper attached (#745)"
                );
                self.shared_kv_head = Some(std::sync::Arc::new(head));
            }
            Err(e) => {
                tracing::warn!(error = %e, "Gemma 4 helper not attached");
                self.no_helper_here(swarmllm_types::BlockDrafterState::FailedToLoad);
            }
        }
    }

    /// Why no helper sits where a split ends here ([`SplitModel::guesser_at_the_end`]). Beside a whole model the block drafter's own word
    /// stands: its replies say how they were guessed.
    fn no_helper_here(&mut self, why: swarmllm_types::BlockDrafterState) {
        if self.ends_a_split() {
            self.block_drafter_state = why;
        }
    }

    pub(crate) fn has_shared_kv_head(&self) -> bool {
        self.shared_kv_head.is_some()
    }

    /// The helper and what a round's guesses read of the reply's cache. `rows` must be held: a row short, or a rejected guess's read as the
    /// reply's, would answer about another text.
    fn helper_reads(
        &self,
        entry: &KvCacheEntry,
        rows: ReplyRows<'_>,
    ) -> Result<(&SharedKvHead, Seen, Seen), SwarmError> {
        let missing = |what: &str| SwarmError::Internal(format!("Gemma 4 helper: {what}"));
        let head = self
            .shared_kv_head
            .as_ref()
            .ok_or_else(|| missing("not attached"))?;
        // A segment's caches are counted from its own first layer.
        let seen = |layer: usize, window: Option<usize>| {
            let kv = layer
                .checked_sub(self.layer_start)
                .and_then(|slot| entry.layers.get(slot))
                .and_then(Option::as_ref)
                .ok_or_else(|| missing("a layer it reads has no cache"))?;
            if kv.positions() < rows.at() || (rows.past.is_empty() && kv.positions() != rows.at()) {
                return Err(missing(&format!(
                    "the cache ends at {}, the reply at {}",
                    kv.positions(),
                    rows.at()
                )));
            }
            Seen::of(kv, rows, window, &head.device).map_err(err("the model's rows"))
        };
        let windowed = seen(head.windowed_layer, Some(head.window))?;
        let global = seen(head.global_layer, None)?;
        Ok((head, windowed, global))
    }

    /// `scores` with the words the file never lets out taken off.
    fn without_suppressed(&self, scores: Tensor) -> Result<Tensor, SwarmError> {
        match &self.suppressed_logits {
            Some(s) => s
                .to_dtype(scores.dtype())
                .and_then(|s| s.to_device(scores.device()))
                .and_then(|s| scores.broadcast_add(&s))
                .map_err(err("suppressed words")),
            None => Ok(scores),
        }
    }

    /// Up to `gamma` words the helper guesses after `next_token`, the first word `rows` do not hold; `hidden` is the big model's normed row
    /// before it. `chosen` hears each sampled guess's two candidates and says which is sent.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn shared_kv_guesses(
        &self,
        kv_store: &KvCacheStore,
        request_id: &str,
        next_token: u32,
        hidden: &Tensor,
        rows: ReplyRows<'_>,
        gamma: usize,
        coupled: Option<CoupledGuessing<'_>>,
        mut chosen: impl FnMut(GuessPick) -> u32,
    ) -> Result<Vec<u32>, SwarmError> {
        let key = KvCacheStore::cache_key(&self.kv_model_key, request_id);
        let entry = kv_store
            .get_entry(&key)
            .ok_or_else(|| SwarmError::Internal("Gemma 4 helper: the reply has no cache".into()))?;
        let (head, windowed, global) = self.helper_reads(&entry, rows)?;
        let mut row = hidden.clone();
        let mut word = next_token;
        let mut out = Vec::with_capacity(gamma);
        while out.len() < gamma {
            let (scores, next) = head.guess(&[word], &row, rows.at(), &windowed, &global)?;
            let scores = self
                .without_suppressed(scores)?
                .i(0)
                .map_err(err("scores"))?;
            word = match coupled {
                Some(c) => {
                    let scores = scores
                        .to_dtype(DType::F32)
                        .and_then(|t| t.to_vec1::<f32>())
                        .map_err(err("scores"))?;
                    chosen(coupled_pick(
                        &scores,
                        None,
                        c.noise,
                        c.sampling,
                        c.place + out.len() as u64,
                    )?)
                }
                None => scores
                    .argmax(D::Minus1)
                    .and_then(|t| t.to_scalar::<u32>())
                    .map_err(err("the likeliest word"))?,
            };
            out.push(word);
            row = next;
        }
        Ok(out)
    }

    /// A tree of the words the helper guesses after `next_token` (as [`Self::shared_kv_guesses`]), its likeliest path first, each rated by its
    /// path's log-probability: best first, `shape.per_step` of them asked in one forward. The rule is a drafter's (`draft_tree_after`,
    /// SpecExec's), and so are a row's followers and a sampled reply's draw; only the forward differs, which here needs no cache of its own.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn shared_kv_tree(
        &self,
        kv_store: &KvCacheStore,
        request_id: &str,
        next_token: u32,
        hidden: &Tensor,
        rows: ReplyRows<'_>,
        shape: super::row_tree::RowTree,
        sampling: &crate::types::SamplingParams,
        history: &[u32],
        noise: Option<&crate::inference::coupled_noise::CoupledNoise>,
    ) -> Result<crate::inference::draft_tree::GrownTree, SwarmError> {
        let key = KvCacheStore::cache_key(&self.kv_model_key, request_id);
        let entry = kv_store
            .get_entry(&key)
            .ok_or_else(|| SwarmError::Internal("Gemma 4 helper: the reply has no cache".into()))?;
        let (head, windowed, global) = self.helper_reads(&entry, rows)?;
        let at = rows.at();
        head.grown(
            (next_token, hidden, at),
            shape,
            (sampling, history, noise),
            &mut |words, from| {
                let (scores, next) = head.guess(words, from, at, &windowed, &global)?;
                Ok((self.without_suppressed(scores)?, next))
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values that repeat nowhere, from a seed.
    fn values(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 + 1.0) * 0.7311 + seed as f32 * 1.913).sin() * 0.6)
            .collect()
    }

    fn tensor(shape: &[usize], seed: u32) -> Tensor {
        Tensor::from_vec(values(shape.iter().product(), seed), shape, &Device::Cpu).unwrap()
    }

    const WIDTH: usize = 8;
    const TARGET: usize = 6;
    const HEADS: usize = 4;
    const HEAD: usize = 4;
    const WINDOW: usize = 3;

    fn block(global: bool, seed: u32) -> Block {
        let matrix = |out, from, s| QMatMul::from_dense(tensor(&[out, from], seed + s));
        let norm =
            |w, s| RmsNorm::new((tensor(&[w], seed + s).abs().unwrap() + 0.5).unwrap(), 1e-6);
        Block {
            attn_norm: norm(WIDTH, 1),
            wq: matrix(HEADS * HEAD, WIDTH, 2),
            q_norm: norm(HEAD, 3),
            wo: matrix(WIDTH, HEADS * HEAD, 4),
            after_attn: norm(WIDTH, 5),
            ffn_norm: norm(WIDTH, 6),
            up: matrix(12, WIDTH, 7),
            gate: matrix(12, WIDTH, 8),
            down: matrix(WIDTH, 12, 9),
            after_ffn: norm(WIDTH, 10),
            scale: 0.75,
            global,
            heads: HEADS,
            head_dim: HEAD,
            turns: Tensor::new(&[1.0f32, 0.1], &Device::Cpu).unwrap(),
        }
    }

    fn helper() -> SharedKvHead {
        SharedKvHead {
            table: TokenEmbedding::Dense(candle_nn::Embedding::new(
                tensor(&[10, TARGET], 103),
                TARGET,
            )),
            scale: 2.0,
            pre: QMatMul::from_dense(tensor(&[WIDTH, 2 * TARGET], 100)),
            post: QMatMul::from_dense(tensor(&[TARGET, WIDTH], 101)),
            blocks: vec![block(false, 200), block(true, 300)],
            norm: RmsNorm::new(Tensor::ones(WIDTH, DType::F32, &Device::Cpu).unwrap(), 1e-6),
            words: QMatMul::from_dense(tensor(&[10, WIDTH], 102)),
            window: WINDOW,
            target_width: TARGET,
            windowed_layer: 0,
            global_layer: 1,
            device: Device::Cpu,
            bytes: 0,
        }
    }

    /// A layer's cache of `rows` positions with `groups` key heads.
    fn cache(groups: usize, rows: usize, seed: u32) -> LayerKv {
        let mut kv = LayerKv::with_capacity(2, 16, 16);
        kv.append(
            &tensor(&[1, groups, rows, HEAD], seed),
            &tensor(&[1, groups, rows, HEAD], seed + 1),
        )
        .unwrap();
        kv
    }

    /// One layer's attention written out: each head, each row it may see.
    fn attended_by_hand(q: &[f32], kv: &LayerKv, first: usize) -> Vec<f32> {
        let (k, v) = (kv.k().unwrap().unwrap(), kv.v().unwrap().unwrap());
        let groups = k.dim(1).unwrap();
        let row =
            |t: &Tensor, g: usize, r: usize| t.i((0, g, r)).unwrap().to_vec1::<f32>().unwrap();
        let mut out = Vec::new();
        for h in 0..HEADS {
            let g = h / (HEADS / groups);
            let q = &q[h * HEAD..(h + 1) * HEAD];
            let rows: Vec<usize> = (first..k.dim(2).unwrap()).collect();
            let scores: Vec<f32> = rows
                .iter()
                .map(|&r| {
                    row(&k, g, r)
                        .iter()
                        .zip(q)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        .exp()
                })
                .collect();
            let all: f32 = scores.iter().sum();
            let mut head = vec![0.0; HEAD];
            for (&r, s) in rows.iter().zip(&scores) {
                for (o, v) in head.iter_mut().zip(row(&v, g, r)) {
                    *o += s / all * v;
                }
            }
            out.extend(head);
        }
        out
    }

    fn assert_close(a: &Tensor, b: &Tensor) {
        let worst = (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap();
        assert!(worst.to_scalar::<f32>().unwrap() < 1e-4, "{a} against {b}");
    }

    /// Each layer reads the big model's rows as the sum written out does: a windowed one only the last `WINDOW` positions, its own
    /// included, a global one all of them; one key head serves its group of query heads.
    #[test]
    fn a_layer_attends_the_big_models_rows_as_written_out_by_hand() {
        let x = tensor(&[1, 1, WIDTH], 7);
        for (global, groups, rows, first) in [(false, 2, 6, 4), (true, 1, 6, 0), (false, 2, 2, 0)] {
            let (b, kv) = (block(global, 200), cache(groups, rows, 40));
            let q = b.wq.forward(&b.attn_norm.forward(&x).unwrap()).unwrap();
            let q = b
                .q_norm
                .forward(&q.reshape((1, HEADS, 1, HEAD)).unwrap())
                .unwrap();
            let q: Vec<f32> = b
                .turned(&q, rows)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            let seen = Tensor::from_vec(
                attended_by_hand(&q, &kv, first),
                (1, 1, HEADS * HEAD),
                &Device::Cpu,
            )
            .unwrap();
            let h = (&x + b.after_attn.forward(&b.wo.forward(&seen).unwrap()).unwrap()).unwrap();
            let f = b.ffn_norm.forward(&h).unwrap();
            let f =
                (b.gate.forward(&f).unwrap().gelu().unwrap() * b.up.forward(&f).unwrap()).unwrap();
            let by_hand = ((h + b.after_ffn.forward(&b.down.forward(&f).unwrap()).unwrap())
                .unwrap()
                * b.scale)
                .unwrap();
            let seen = self::seen(&kv, ReplyRows::all(rows), global);
            assert_close(&b.forward(&x, rows, &seen).unwrap(), &by_hand);
        }
    }

    /// A turn is the rotation of each pair, half a head apart, by the position.
    #[test]
    fn a_query_is_turned_by_its_position() {
        let b = block(true, 200);
        let q = Tensor::new(&[1.0f32, 2.0, 3.0, 4.0], &Device::Cpu)
            .unwrap()
            .reshape((1, 1, 1, 4))
            .unwrap();
        let (s1, c1) = 5.0f32.sin_cos();
        let (s2, c2) = 0.5f32.sin_cos();
        let by_hand = Tensor::new(
            &[
                c1 - 3.0 * s1,
                2.0 * c2 - 4.0 * s2,
                s1 + 3.0 * c1,
                2.0 * s2 + 4.0 * c2,
            ],
            &Device::Cpu,
        )
        .unwrap();
        assert_close(&b.turned(&q, 5).unwrap().flatten_all().unwrap(), &by_hand);
    }

    fn seen(kv: &LayerKv, rows: ReplyRows<'_>, global: bool) -> Seen {
        Seen::of(kv, rows, (!global).then_some(WINDOW), &Device::Cpu).unwrap()
    }

    /// Several guesses asked at once are the guesses asked one by one, each from its own row, and none writes into the caches.
    #[test]
    fn guesses_asked_together_are_the_guesses_asked_one_by_one() {
        let (head, windowed, global) = (helper(), cache(2, 6, 50), cache(1, 6, 60));
        let rows = ReplyRows::all(6);
        let (w, g) = (seen(&windowed, rows, false), seen(&global, rows, true));
        let states = tensor(&[1, 3, TARGET], 2);
        let (scores, next) = head.guess(&[4, 9, 4], &states, 6, &w, &g).unwrap();
        assert_eq!(
            (scores.dims(), next.dims()),
            (&[3usize, 10][..], &[1usize, 3, TARGET][..])
        );
        for (i, word) in [4, 9, 4].into_iter().enumerate() {
            let (alone, after) = head
                .guess(&[word], &states.narrow(1, i, 1).unwrap(), 6, &w, &g)
                .unwrap();
            assert_close(&scores.narrow(0, i, 1).unwrap(), &alone);
            assert_close(&next.narrow(1, i, 1).unwrap(), &after);
        }
        let apart = (scores.narrow(0, 0, 1).unwrap() - scores.narrow(0, 2, 1).unwrap()).unwrap();
        let apart = apart.abs().unwrap().flatten_all().unwrap().max(0).unwrap();
        assert!(
            apart.to_scalar::<f32>().unwrap() > 1e-4,
            "each reads its own row"
        );
        assert_eq!((windowed.positions(), global.positions()), (6, 6));
        assert!(head.guess(&[4], &tensor(&[1, 1, 5], 1), 6, &w, &g).is_err());
    }

    /// A processor keeps the big model's rows as 8-bit blocks (#606): a guess reads their values, never their bytes. Read as they lie, a row
    /// of 32 is 34 wide, and every guess of v0.3.359 and v0.3.360 made on a processor failed there. Read by the big model's own kernels and
    /// widened for a matrix product, they say the same, for one guess and for several, with rows between them the reply refused or without.
    #[test]
    fn rows_kept_in_eight_bits_are_read_as_values() {
        let (k, v) = (tensor(&[1, 2, 6, 32], 70), tensor(&[1, 2, 6, 32], 71));
        let of = |storage| {
            let mut kv = LayerKv::with_storage(2, 16, 16, storage);
            kv.append(&k, &v).unwrap();
            kv
        };
        use super::super::kv_cache::KvStorage;
        let (small, plain) = (of(KvStorage::Q8), of(KvStorage::F32));
        assert_eq!(small.k().unwrap().unwrap().dtype(), DType::U8);
        let refused = ReplyRows {
            until: 3,
            past: &[0, 2],
        };
        for rows in [ReplyRows::all(6), refused] {
            for window in [None, Some(WINDOW)] {
                let here = |kv| Seen::of(kv, rows, window, &Device::Cpu).unwrap();
                let (small, plain) = (here(&small), here(&plain));
                // Read where they lie: no copy of the history a round.
                assert_eq!(small.k.dtype(), DType::U8);
                // As a card reads them: a copy in f32.
                let copied = Seen {
                    k: Seen::wide(&small.k).unwrap(),
                    v: Seen::wide(&small.v).unwrap(),
                    hidden: small.hidden.clone(),
                };
                for asked in [1, 3] {
                    let q = tensor(&[1, HEADS, asked, 32], 72);
                    let read = small.attended_by(&q).unwrap();
                    assert_eq!(read.dims(), [1, HEADS, asked, 32]);
                    assert_close(&read, &copied.attended_by(&q).unwrap());
                    assert_close(&read, &copied.by_products(&q).unwrap());
                    let apart = (read - plain.attended_by(&q).unwrap()).unwrap();
                    let apart = apart.abs().unwrap().flatten_all().unwrap();
                    let worst = apart.max(0).unwrap().to_scalar::<f32>().unwrap();
                    assert!(worst < 0.03, "{worst}");
                }
            }
        }
    }

    /// A processor grows a small, deep tree whatever it is asked for, and never more than it is asked for: a dozen guesses, two a forward, so
    /// it stands up to six deep where fifteen a forward stood one or two.
    #[test]
    fn a_processor_grows_a_smaller_tree_than_a_card() {
        use super::super::row_tree::RowTree;
        let (head, windowed, global) = (helper(), cache(2, 6, 50), cache(1, 6, 60));
        let rows = ReplyRows::all(6);
        let (w, g) = (seen(&windowed, rows, false), seen(&global, rows, true));
        let hidden = tensor(&[1, 1, TARGET], 2);
        let sampling = crate::types::SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        let grown = |nodes, per_step| {
            let mut asked = Vec::new();
            let tree = head
                .grown(
                    (4, &hidden, 6),
                    RowTree::whole(nodes, per_step),
                    (&sampling, &[], None),
                    &mut |words, from| {
                        asked.push(words.len());
                        head.guess(words, from, 6, &w, &g)
                    },
                )
                .unwrap();
            (tree.tokens.len(), asked)
        };
        let (guesses, forwards) = grown(63, 15);
        assert_eq!(guesses, 12);
        // How many of them it takes is `a_tree_stops_where_the_next_guess_is_unlikely_to_be_reached`'s: this helper's words are random.
        assert!(
            forwards[0] == 1 && forwards.len() > 1 && forwards[1..].iter().all(|n| *n == 2),
            "two guesses a forward: {forwards:?}"
        );
        assert_eq!(grown(3, 1).1, vec![1; 3]);
    }

    /// A check's refused guesses are still in the cache when the next round's are made: what is read is the rows the reply kept.
    #[test]
    fn rows_the_reply_refused_are_not_read() {
        let (b, x) = (block(true, 200), tensor(&[1, 1, WIDTH], 7));
        // Four positions of the reply, then a check of five rows of which it kept the first, third and fourth.
        let whole = cache(2, 9, 40);
        let kept = ReplyRows {
            until: 4,
            past: &[0, 2, 3],
        };
        assert_eq!(kept.at(), 7);
        let mut without = LayerKv::with_capacity(2, 16, 16);
        let rows = Tensor::new(&[0u32, 1, 2, 3, 4, 6, 7], &Device::Cpu).unwrap();
        let of = |t: Option<Tensor>| {
            let held = t.unwrap().contiguous().unwrap();
            held.index_select(&rows, 2).unwrap()
        };
        without
            .append(&of(whole.k().unwrap()), &of(whole.v().unwrap()))
            .unwrap();
        for global in [true, false] {
            assert_close(
                &b.forward(&x, 7, &seen(&whole, kept, global)).unwrap(),
                &b.forward(&x, 7, &seen(&without, ReplyRows::all(7), global))
                    .unwrap(),
            );
        }
        // A row the cache does not hold is refused.
        let beyond = ReplyRows {
            until: 4,
            past: &[0, 7],
        };
        assert!(Seen::of(&whole, beyond, None, &Device::Cpu).is_err());
    }
}
