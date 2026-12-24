//! Gemma 4's own helper (`gemma4-assistant`, FUTURE_WORK #745): four small layers that guess the next words by attending the BIG
//! model's cache. They have a query and no key or value, so the helper reads no prompt and keeps no cache of its own.
//!
//! Prior art: llama.cpp master `src/models/gemma4-assistant.cpp` (the graph), `src/llama-model.cpp` (`share`: a windowed layer reads the
//! big model's layer n-2, a global one n-1), `common/speculative.cpp` (`is_mem_shared`); HF `gemma4_assistant`. Followed step by step.
//! The one thing to get wrong: every guess of a round stands at the SAME position, that of the first word not yet in the cache, because
//! the cache holds nothing for the guesses. A position that advanced per guess would ask about rows that are not there.

use std::path::Path;

use candle_core::quantized::gguf_file::Content;
use candle_core::{DType, Device, IndexOp, Tensor, D};
use candle_nn::Module;

use super::kv_cache::LayerKv;
use super::model::SplitModel;
use super::mtp::{coupled_pick, GuessPick};
use super::{CoupledGuessing, KvCacheStore, QMatMul};
use crate::error::SwarmError;
use crate::inference::residual_norm::RmsNorm;

/// The helper's file, beside the model's parts.
pub(crate) const SHARED_KV_HEAD_FILE: &str = "assistant.gguf";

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

pub(crate) struct SharedKvHead {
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

    /// The helper in `dir`, for a model of `layers` layers and `width` values a row. An error names what does not match: a helper made for
    /// another size must never guess.
    pub(crate) fn load(
        dir: &Path,
        layers: usize,
        width: usize,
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

    /// One guess: the scores of the word after `embedded`'s, and the hidden row the next guess of the round starts from.
    ///
    /// `embedded` and `hidden`, `[1, 1, target width]`: the last word's embedding as the big model scales it, and its hidden row after the
    /// final norm (first guess) or this function's own (later ones). `at`: the position of the first word the cache does not hold, the
    /// same for every guess of a round. `windowed`, `global`: the big model's last two layers' caches.
    pub(crate) fn guess(
        &self,
        embedded: &Tensor,
        hidden: &Tensor,
        at: usize,
        windowed: &LayerKv,
        global: &LayerKv,
    ) -> Result<(Tensor, Tensor), SwarmError> {
        let both = Tensor::cat(
            &[
                embedded.to_device(&self.device).map_err(err("embedding"))?,
                hidden.to_device(&self.device).map_err(err("hidden"))?,
            ],
            2,
        )
        .map_err(err("input"))?;
        if both.dims() != [1, 1, 2 * self.target_width] {
            return Err(SwarmError::Internal(format!(
                "Gemma 4 helper: an input of {:?}",
                both.dims()
            )));
        }
        let mut x = self.pre.forward(&both).map_err(err("pre_projection"))?;
        for block in &self.blocks {
            let kv = if block.global { global } else { windowed };
            x = block
                .forward(&x, at, kv, (!block.global).then_some(self.window))
                .map_err(err("layer"))?;
        }
        let row = self.norm.forward(&x).map_err(err("output_norm"))?;
        let scores = self
            .words
            .forward(&row)
            .and_then(|t| t.i((0, 0)))
            .map_err(err("words"))?;
        let next = self.post.forward(&row).map_err(err("post_projection"))?;
        Ok((scores, next))
    }
}

impl Block {
    fn forward(
        &self,
        x: &Tensor,
        at: usize,
        kv: &LayerKv,
        window: Option<usize>,
    ) -> candle_core::Result<Tensor> {
        let q = self.wq.forward(&self.attn_norm.forward(x)?)?.reshape((
            1,
            self.heads,
            1,
            self.head_dim,
        ))?;
        let q = self.turned(&self.q_norm.forward(&q)?, at)?;
        let (Some(k), Some(v)) = (kv.k()?, kv.v()?) else {
            candle_core::bail!("the big model's cache is empty")
        };
        // The rows a windowed layer may see: positions past `at - window`. The cache may already have let go of the older ones.
        let (from, held) = (kv.held_from(), k.dim(2)?);
        let skip = window
            .map_or(0, |w| (at + 1).saturating_sub(w).saturating_sub(from))
            .min(held.saturating_sub(1));
        let (k, v) = (
            k.narrow(2, skip, held - skip)?,
            v.narrow(2, skip, held - skip)?,
        );
        // [1, key heads, queries a key head, head] against [1, key heads, rows, head]; no 1/sqrt(head): the queries are normed.
        let groups = k.dim(1)?;
        let q = q.reshape((1, groups, self.heads / groups, self.head_dim))?;
        let scores = q
            .contiguous()?
            .matmul(&k.to_dtype(DType::F32)?.transpose(2, 3)?.contiguous()?)?;
        let seen = candle_nn::ops::softmax_last_dim(&scores)?
            .matmul(&v.to_dtype(DType::F32)?.contiguous()?)?;
        let attended = self
            .wo
            .forward(&seen.reshape((1, 1, self.heads * self.head_dim))?)?;
        let x = (x + self.after_attn.forward(&attended)?)?;
        let h = self.ffn_norm.forward(&x)?;
        let h = self
            .down
            .forward(&(self.gate.forward(&h)?.gelu()? * self.up.forward(&h)?)?)?;
        (x + self.after_ffn.forward(&h)?)? * self.scale
    }

    /// `q`, `[1, heads, 1, head]`, turned to position `at` in pairs half a head apart (ggml's NEOX order, as Gemma's).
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

impl SplitModel {
    /// Attach Gemma 4's helper from `dir`, where it is there and this is the whole model: it reads the last two layers' caches and the row
    /// the output head reads. Charged like a block drafter: only while one conversation of the whole context still fits beside it.
    pub(crate) fn attach_shared_kv_head(&mut self, dir: &Path) {
        self.shared_kv_head = None;
        let whole = self.layer_start == 0
            && self.layer_end == self.total_layers
            && self.output.is_some()
            && self.norm.is_some();
        // An E2B or E4B shares its caches among its own layers: the last two hold none.
        if !gemma_helper_on()
            || self.arch != super::ModelArch::Gemma4
            || self.per_layer_inputs.is_some()
            || !dir.join(SHARED_KV_HEAD_FILE).is_file()
        {
            return;
        }
        if !whole {
            tracing::info!(
                "Gemma 4 helper not attached: this computer does not run the whole model"
            );
            return;
        }
        let takes = std::fs::metadata(dir.join(SHARED_KV_HEAD_FILE)).map_or(u64::MAX, |m| m.len());
        // Beside the caches it reads, and paid from that memory's budget: a card split whose LAST layers the processor runs keeps both in
        // system memory, whose budget must be known (`block_drafter`'s rule).
        let device = self
            .layer_devices
            .last()
            .cloned()
            .unwrap_or_else(|| self.device.clone());
        let beside_a_card =
            !device.is_cuda() && self.layer_devices.iter().any(|device| device.is_cuda());
        let planned = self.planned_seq_len();
        let (budget, one_conversation) = if beside_a_card {
            (
                self.host_kv_budget_bytes,
                self.host_kv_growth.bytes_for(planned),
            )
        } else {
            (self.kv_budget_bytes, self.kv_growth.bytes_for(planned))
        };
        if (beside_a_card && budget.is_none())
            || !super::block_drafter::fits_beside_one_conversation(budget, takes, one_conversation)
        {
            tracing::info!(
                mb = takes >> 20,
                beside_a_card,
                "Gemma 4 helper not attached: no room beside one conversation"
            );
            return;
        }
        match SharedKvHead::load(dir, self.total_layers, self.hidden_dim, &device) {
            Ok(head) => {
                let pays = if beside_a_card {
                    &mut self.host_kv_budget_bytes
                } else {
                    &mut self.kv_budget_bytes
                };
                if let Some(budget) = pays.as_mut() {
                    *budget = budget.saturating_sub(head.bytes);
                }
                tracing::info!(
                    mb = head.bytes >> 20,
                    layers = head.blocks.len(),
                    on_card = device.is_cuda(),
                    "Gemma 4 helper attached (#745)"
                );
                self.shared_kv_head = Some(std::sync::Arc::new(head));
            }
            Err(e) => tracing::warn!(error = %e, "Gemma 4 helper not attached"),
        }
    }

    pub(crate) fn has_shared_kv_head(&self) -> bool {
        self.shared_kv_head.is_some()
    }

    /// Up to `gamma` words the helper guesses after `next_token`, the word at `at` that the cache does not hold yet; `hidden` is the big
    /// model's normed row at `at - 1`. `chosen` hears each sampled guess's two candidates and says which is sent.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn shared_kv_guesses(
        &self,
        kv_store: &KvCacheStore,
        request_id: &str,
        next_token: u32,
        hidden: &Tensor,
        at: usize,
        gamma: usize,
        coupled: Option<CoupledGuessing<'_>>,
        mut chosen: impl FnMut(GuessPick) -> u32,
    ) -> Result<Vec<u32>, SwarmError> {
        let missing = |what: &str| SwarmError::Internal(format!("Gemma 4 helper: {what}"));
        let head = self
            .shared_kv_head
            .as_ref()
            .ok_or_else(|| missing("not attached"))?;
        let key = KvCacheStore::cache_key(&self.kv_model_key, request_id);
        let entry = kv_store
            .get_entry(&key)
            .ok_or_else(|| missing("the reply has no cache"))?;
        let cache = |layer: usize| {
            entry
                .layers
                .get(layer)
                .and_then(Option::as_ref)
                .ok_or_else(|| missing("a layer it reads has no cache"))
        };
        let (windowed, global) = (cache(head.windowed_layer)?, cache(head.global_layer)?);
        // Rows of a rejected guess, or a row short: it would answer about another text.
        for kv in [windowed, global] {
            if kv.positions() != at {
                return Err(missing(&format!(
                    "the cache ends at {}, the reply at {at}",
                    kv.positions()
                )));
            }
        }
        let mut row = hidden.clone();
        let mut word = next_token;
        let mut out = Vec::with_capacity(gamma);
        while out.len() < gamma {
            let (mut scores, next) = head.guess(
                &self.embed_ids(&[i64::from(word)])?,
                &row,
                at,
                windowed,
                global,
            )?;
            if let Some(s) = &self.suppressed_logits {
                scores = s
                    .to_dtype(scores.dtype())
                    .and_then(|s| s.to_device(scores.device()))
                    .and_then(|s| scores.broadcast_add(&s))
                    .map_err(err("suppressed words"))?;
            }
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
            assert_close(
                &b.forward(&x, rows, &kv, (!global).then_some(WINDOW))
                    .unwrap(),
                &by_hand,
            );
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

    /// The second guess of a round is asked at the first one's position: only what it is fed differs.
    #[test]
    fn every_guess_of_a_round_reads_the_same_rows() {
        let (head, windowed, global) = (helper(), cache(2, 6, 50), cache(1, 6, 60));
        let (word, state) = (tensor(&[1, 1, TARGET], 1), tensor(&[1, 1, TARGET], 2));
        let (scores, next) = head.guess(&word, &state, 6, &windowed, &global).unwrap();
        assert_eq!(
            (scores.dims(), next.dims()),
            (&[10usize][..], &[1usize, 1, TARGET][..])
        );
        let (again, _) = head.guess(&word, &state, 6, &windowed, &global).unwrap();
        assert_close(&scores, &again);
        let (later, _) = head.guess(&word, &next, 6, &windowed, &global).unwrap();
        assert!(
            (&scores - &later)
                .unwrap()
                .abs()
                .unwrap()
                .max(0)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
                > 1e-4
        );
        assert_eq!(
            (windowed.positions(), global.positions()),
            (6, 6),
            "it writes nothing into the caches"
        );
        assert!(head
            .guess(&tensor(&[1, 1, 5], 1), &state, 6, &windowed, &global)
            .is_err());
    }
}
