//! Forward-pass and execution code for `SplitModel`: masks, `forward()`
//! variants, batched forward, and tensor-parallel phase execution.
//! Split out of `model.rs` so loading and execution live in separate files.

// ── Split model: loads only a range of layers from a GGUF ──

use std::collections::HashMap;

use crate::inference::split::kv_cache::LayerKv;
use candle_core::{IndexOp, Result as CandleResult, Tensor};
use candle_nn::Module;

use crate::error::SwarmError;
use crate::model::lora::LoraAdapter;

use super::entry::BatchItem;
use super::kv_cache::KvCacheStore;
use super::model::SplitModel;
use super::token_embedding::TokenEmbedding;
use super::{FfnVariant, LayerVariant, SsmState};
use crate::inference::layers::{rows_of, LayerOnTheCard, LayerWeights, RequestInStack};
use crate::inference::residual_norm::Residual;
use crate::inference::residual_streams::every_stream_starts_as;
use candle_core::Device;

/// The logit a suppressed token is given (#282). llama.cpp merges a model's
/// `suppress_tokens` as a -INFINITY bias (`common/sampling.cpp`); this is
/// FINITE because logits cross trust boundaries that refuse a non-finite value
/// — a speculative check's rows from a peer (`verify_rows_are_finite`) — and
/// far enough down that no temperature, penalty or caller bias brings the
/// token back: its probability is exactly 0 after softmax, as with -inf.
pub(crate) const SUPPRESSED_LOGIT: f32 = -1.0e30;

/// Did this forward run into the context window because the REPLY grew into it,
/// rather than because the prompt was too long to start?
///
/// One position arriving after the conversation has already begun is a decode
/// step, and a decode step reaching the wall means the model generated until it
/// got there — a reply finished for length. Everything else is prefill, or a
/// chunk of one, where the caller really did send more than fits and the 400 is
/// correct.
///
/// A named predicate rather than an inline condition because it is the whole
/// distinction `docs/FUTURE_WORK.md` #85 turns on, and because the inline form
/// is not testable without a loaded model.
fn window_overflow_is_a_finished_reply(seq_len: usize, index_pos: usize) -> bool {
    seq_len == 1 && index_pos > 0
}

/// The rows a forward's input carries — batch × positions, for token ids
/// `[b, seq]` and hidden states `[b, seq, d]` alike: what `pace::CardStep`
/// weighs a step by (#146 (4)).
fn rows_in(input: &Tensor) -> usize {
    let dims = input.dims();
    dims.first().copied().unwrap_or(1) * dims.get(1).copied().unwrap_or(1)
}

impl SplitModel {
    /// A forward's paced step over `rows` (`inference::pace`, #440 step 4).
    fn a_step_of(&self, rows: usize) -> crate::inference::pace::Step {
        use crate::inference::pace::{CardStep, Step};
        let step = Step::begin(CardStep::of(rows, self.runs_entirely_on_card()));
        if self.spelled.guesses {
            step
        } else {
            step.reads(rows)
        }
    }
}

/// What only a decode step being recorded as a CUDA graph hands its forward
/// (`decode_step_with_graph`); every other forward passes `None`.
struct RecordedStep<'a> {
    /// Called after each layer with the layer's index (within the segment)
    /// and the residual stream, which it hands back — possibly moved — so the
    /// step is launched in groups while the next is recorded.
    at_layer_end: &'a mut dyn FnMut(usize, Residual) -> Result<Residual, SwarmError>,
    /// What the step's forward is handed already built, outside the capture.
    prepared: Prepared<'a>,
    /// A tree's rows are set on this thread already, their visibility and
    /// rope rows made before the capture (`layers::stage_tree_forward`): the
    /// forward keeps that scope and builds no mask — the card's tree
    /// attention reads the bits.
    tree_staged: bool,
}

/// What a recorded decode step's forward is handed already built — before
/// the capture began, in memory made outside it (#295).
enum Prepared<'a> {
    /// Nothing: the forward embeds the tokens itself.
    Nothing,
    /// Gemma 4 E2B/E4B's per-layer rows (`per_layer::PerLayerInputs::rows_on`),
    /// gathered on the processor and copied to the card. Made inside the
    /// capture, that copy is replayed from a host address that no longer holds
    /// this step's rows, and the capture is refused (`htod_copies_so_far`).
    /// The inputs are then built from them inside the first group — the A/B
    /// arm `SWARMLLM_PER_LAYER_INPUTS=in-graph`.
    PerLayerRows(&'a Tensor),
    /// The token embedding and every layer's per-layer input (Gemma 4
    /// E2B/E4B), built whole before the capture. Built inside the first
    /// group, the inputs were graph-allocated memory every later group reads,
    /// and the driver remaps or waits for such memory at each LAUNCH ("physical
    /// pages cannot be reused if they are bound to more than one executing
    /// graph at the same time", CUDA Programming Guide § 4.2.5): launching an
    /// E2B step's 17 groups took 5.8 ms, 0.7 ms once the inputs came from the
    /// pool (2026-10-19, `SWARMLLM_PROFILE`'s "of which: launch it"), and the
    /// E2B decodes 60.4-60.9 → 92.9-93.3 tokens a second, replies identical.
    Inputs {
        embedded: &'a Tensor,
        per_layer: &'a Tensor,
    },
    /// The step's token rows, looked up in a table kept in the machine's
    /// memory (#507) and copied to the card before the capture: copied inside
    /// it, they would be replayed from a host address that no longer holds
    /// this step's rows (`htod_copies_so_far`).
    Embedded(&'a Tensor),
}

/// Gemma 4 E2B/E4B: build a recorded step's token embedding and per-layer
/// inputs before the capture (the default), or record them in the first group
/// from rows copied before it (`SWARMLLM_PER_LAYER_INPUTS=in-graph`), the A/B
/// inside one binary (#295). Read once.
fn per_layer_inputs_before_capture() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_PER_LAYER_INPUTS").as_deref() != Ok("in-graph"))
}

/// What [`Prepared`] borrows, owned by `decode_step_with_graph` until the
/// capture is over: memory made outside a capture must not be freed inside it.
enum Staged {
    Nothing,
    Rows(Tensor),
    Inputs(Tensor, Tensor),
    Embedded(Tensor),
}

impl Staged {
    fn prepared(&self) -> Prepared<'_> {
        match self {
            Staged::Nothing => Prepared::Nothing,
            Staged::Rows(rows) => Prepared::PerLayerRows(rows),
            Staged::Inputs(embedded, per_layer) => Prepared::Inputs {
                embedded,
                per_layer,
            },
            Staged::Embedded(embedded) => Prepared::Embedded(embedded),
        }
    }
}

/// The layers a forward skips ([`SplitModel::forward_with_skip_mask`]), and
/// what stands in for their run where it ends.
#[derive(Clone, Copy)]
pub(super) struct SkipLayers<'a> {
    mask: &'a [bool],
    bridge: Option<&'a SkipBridge>,
}

/// A forward's output and the hidden states it kept ([`Capture`]).
type ForwardOut = (Tensor, HashMap<usize, Tensor>);

#[cfg(test)]
thread_local! {
    /// The most positions one forward on this thread read since the last
    /// [`take_widest_forward`] — what a test asks of a prompt pass.
    static WIDEST_FORWARD: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The most positions one forward on this thread read since the last call.
#[cfg(test)]
pub(crate) fn take_widest_forward() -> usize {
    WIDEST_FORWARD.with(|w| w.replace(0))
}

/// The hidden states a forward keeps ([`SplitModel::forward_keeping`]): after
/// each layer in `layers`, its last `last` positions, on the model's own device
/// ([`Capture::kept_on`]) — copied where that is fewer than the forward read, so a prompt pass does not hold a
/// prompt-wide buffer per layer to the end of the forward (37 MB on the card
/// for a 14B's 1,800-token prompt) when a stand-in keeps 256 rows
/// (`stand_in::RunStandIn`).
#[derive(Clone, Copy)]
pub struct Capture<'a> {
    pub layers: &'a std::collections::HashSet<usize>,
    pub last: usize,
}

impl Capture<'_> {
    /// `hidden`'s last `last` positions, on `home` — the model's own device
    /// (`SplitModel::device`), REQUIRED so no site keeps rows where its layer
    /// happened to run. A card/processor split's processor layer reads a chunk
    /// of 32 positions or more ON THE CARD (#138 (1c)) and a shorter one on the
    /// processor, so a first prompt cut 512 + room + 8 kept one layer's rows on
    /// both, and joining them failed the reply: "device mismatch in cat, lhs:
    /// Cuda, rhs: Cpu" (FUTURE_WORK #478, the v0.3.298 and v0.3.299 gates).
    /// Prior art: llama.cpp asks the scheduler which backend computed a kept
    /// hidden state and copies it to ONE buffer from there
    /// (`llama-context.cpp`: `ggml_backend_sched_get_tensor_backend`, then
    /// `ggml_backend_tensor_get_async` into `embd`). A row already on `home` is
    /// not copied; a stand-in and a block drafter take their rows to their own
    /// device too, so on a split (never graph-captured) this moves a copy
    /// earlier, never adds one.
    fn kept_on(&self, hidden: &Tensor, home: &Device) -> Result<Tensor, SwarmError> {
        let positions = hidden.dim(1).map_err(SwarmError::internal)?;
        let kept = if self.last >= positions {
            hidden.clone()
        } else {
            hidden
                .narrow(1, positions - self.last, self.last)
                .and_then(|t| t.force_contiguous())
                .map_err(SwarmError::internal)?
        };
        if kept.device().same_device(home) {
            return Ok(kept);
        }
        // A view's upload carries its whole buffer: contiguous first.
        kept.force_contiguous()
            .and_then(|t| t.to_device(home))
            .map_err(SwarmError::internal)
    }

    /// The rows a pass run as two forwards keeps — `earlier`'s caught rows,
    /// then `later`'s, each layer held to its last `last` on `home`: what one
    /// forward over both keeps. A split of a model with recurrent layers runs
    /// its prompt pass to the save point, saves, then runs the rest (#10,
    /// `model_worker::save_split_prompt_at_its_position`); a block drafter's
    /// rows (#428) span the cut whenever fewer than `last` positions follow
    /// it, which they do on three turns in four (`last` 64 against 16-79).
    /// Asked to keep only the later forward's, that pass skipped the save,
    /// answered 0, and the next turn read its prompt from position 0 (the
    /// 27B's TH→AU→TH conversation, 2026-12-20: 14.4 s to the first word).
    /// Prior art: this file's own chunked pass joins a chunk's rows to the
    /// last ones the same way ([`SplitModel::forward_prompt_in_chunks_keeping`]).
    pub fn joined(
        &self,
        earlier: HashMap<usize, Tensor>,
        mut later: HashMap<usize, Tensor>,
        home: &Device,
    ) -> Result<HashMap<usize, Tensor>, SwarmError> {
        let mut out = HashMap::with_capacity(earlier.len().max(later.len()));
        for (layer, first) in earlier {
            let rows = match later.remove(&layer) {
                Some(then) => Tensor::cat(&[first, then], 1).map_err(SwarmError::internal)?,
                None => first,
            };
            out.insert(layer, self.kept_on(&rows, home)?);
        }
        for (layer, rows) in later {
            out.insert(layer, self.kept_on(&rows, home)?);
        }
        Ok(out)
    }
}

/// A stand-in for a skipped run of layers ([`SplitModel::forward_with_skip_bridge`]):
/// what the run would have added to the hidden state, estimated from the
/// real forwards before it, so a card guessing alone is not handed the hidden
/// state as if those layers wrote nothing (2026-10-28, probe). LLM-Streamline
/// (Chen et al., ICLR 2025, arxiv 2403.19135) found that deleting a block of
/// layers without a stand-in costs far more than replacing it with a small
/// trained network; this one is fitted per conversation, with no training.
#[derive(Clone)]
pub enum SkipBridge {
    /// A constant: `h + shift`, `shift` `[hidden]` — e.g. the run's mean
    /// effect, or its effect at the latest real position.
    Shift { run_end: usize, shift: Tensor },
    /// Linear kernel ridge over earlier positions: `h + base + φ(h)·Fᵀ·W`,
    /// where `φ(h) = h / ‖h‖`, `features` (`F`, `[n, hidden]`) are the
    /// earlier positions' φ at the run's start, `base` (`[hidden]`) their
    /// mean effect and `weights` (`W`, `[n, hidden]`) `(F·Fᵀ + λI)⁻¹ ·
    /// (Δ − base)` for their effects `Δ`.
    Recall {
        run_end: usize,
        base: Tensor,
        features: Tensor,
        weights: Tensor,
        /// A second kernel ridge added to the first, `φ(h)·Hᵀ·A`: the
        /// model's earlier conversations (`stand_in::PriorFit` — features `H`
        /// and weights `A`, `[m, hidden]` each), which `F` and `W` then
        /// correct. `None` where this reply's positions are all it has.
        prior: Option<(Tensor, Tensor)>,
    },
}

impl SkipBridge {
    /// The absolute layer index just past the run it stands in for.
    pub fn run_end(&self) -> usize {
        match self {
            Self::Shift { run_end, .. } | Self::Recall { run_end, .. } => *run_end,
        }
    }

    /// `h` (`[batch, rows, hidden]`) as it would leave the run: the one
    /// arithmetic of a guess through a stand-in — a skipped run inside one
    /// model (`forward_inner_body`) and a chain's far layers
    /// (`model_worker`'s guess at the head) alike.
    pub fn apply(&self, h: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            Self::Shift { shift, .. } => {
                let shift = shift.to_device(h.device())?.to_dtype(h.dtype())?;
                h.broadcast_add(&shift)
            }
            Self::Recall { base, .. } => {
                let (b, t, d) = h.dims3()?;
                let rows = h.reshape((b * t, d))?.to_dtype(candle_core::DType::F32)?;
                let norm = rows.sqr()?.sum_keepdim(1)?.sqrt()?.clamp(1e-6, f64::MAX)?;
                let phi = rows.broadcast_div(&norm)?;
                let Some(effect) = self.recalled(&phi)? else {
                    return Ok(h.clone());
                };
                (rows + effect)?
                    .broadcast_add(&base.to_device(h.device())?)?
                    .reshape((b, t, d))?
                    .to_dtype(h.dtype())
            }
        }
    }

    /// What a `Recall` bridge estimates the run adds at the normalised starts
    /// `phi` (`[n, hidden]` f32), its base included — the arithmetic every
    /// guess adds to the hidden state, and what the stand-in measures its
    /// misses against. `None` for a `Shift`.
    pub fn effect(&self, phi: &Tensor) -> candle_core::Result<Option<Tensor>> {
        let Self::Recall { base, .. } = self else {
            return Ok(None);
        };
        self.recalled(phi)?
            .map(|e| e.broadcast_add(&base.to_device(phi.device())?))
            .transpose()
    }

    /// [`Self::effect`] less the base.
    fn recalled(&self, phi: &Tensor) -> candle_core::Result<Option<Tensor>> {
        let Self::Recall {
            features,
            weights,
            prior,
            ..
        } = self
        else {
            return Ok(None);
        };
        let f = features.to_device(phi.device())?;
        let w = weights.to_device(phi.device())?;
        // `Fᵀ` as a transposed view: the matmul reads it in place, where a
        // copy cost the window's whole table per guess.
        let mut effect = phi.matmul(&f.t()?)?.matmul(&w)?;
        if let Some((prior_f, prior_w)) = prior {
            let prior_f = prior_f.to_device(phi.device())?;
            let prior_w = prior_w.to_device(phi.device())?;
            effect = (effect + phi.matmul(&prior_f.t()?)?.matmul(&prior_w)?)?;
        }
        Ok(Some(effect))
    }
}

impl SplitModel {
    /// Build an ADDITIVE causal mask: `0.0` where a query may attend, `-inf`
    /// where it may not.
    ///
    /// One representation, used by every attention backend — the standard
    /// path adds it to the logits inside
    /// [`crate::inference::attn_softmax::scaled_masked_softmax`], and
    /// `run_flash_attn_cpu` takes exactly this form. It used to be a `u8`
    /// predicate that each consumer converted or applied its own way, which
    /// cost 15.9 ms per layer against 4.5 for the additive form and forced the
    /// flash arm to rebuild the float version on every call.
    ///
    /// `kv_len` is the total key length; `query_len` of it are the new
    /// positions, so the first `kv_len - query_len` columns are prefix that
    /// every query attends to.
    pub(super) fn causal_mask(&self, query_len: usize, kv_len: usize) -> CandleResult<Tensor> {
        causal_mask_with_spans(query_len, kv_len, &[], &self.device)
    }

    /// Causal mask for a prefill with no cached prefix, cached across calls.
    ///
    /// Prompt chunking makes `t` essentially constant for a given workload, so
    /// an exact-size cache hits nearly always and rebuilding on a miss is a
    /// `t * t` fill — microseconds at the chunk sizes actually used.
    ///
    /// This deliberately does NOT pre-allocate a `max_seq_len`-sized mask and
    /// hand out `narrow()` views of it, which is what it used to do. Views are
    /// strided, and every consumer is materially slower on a strided mask: the
    /// fused softmax kernel declines them outright and falls back, and
    /// `broadcast_add` measured 9.7 ms against 4.5 for the same data
    /// contiguous. The old scheme also allocated 16 MB up front to serve
    /// 128-token chunks that need 64 KB.
    fn mask(&mut self, t: usize) -> CandleResult<Tensor> {
        if let Some((cached_t, ref mask)) = self.masks {
            if cached_t == t {
                return Ok(mask.clone());
            }
        }
        let mask = self.causal_mask(t, t)?;
        self.masks = Some((t, mask.clone()));
        Ok(mask)
    }

    /// Causal mask with a KV offset, for prefix-cached inference.
    ///
    /// Not cached: `kv_len` grows with every chunk, so a cache keyed on it
    /// would miss every time and only hold memory.
    fn mask_with_offset(&self, query_len: usize, kv_len: usize) -> CandleResult<Tensor> {
        self.causal_mask(query_len, kv_len)
    }

    /// The masks a forward of `seq_len` positions after `kv_offset` cached
    /// ones reads: none for one position, else the causal mask and — where a
    /// sliding window keeps keys out (#278) — the windowed one beside it.
    /// `spans` are the pictures inside this forward whose rows attend both
    /// ways ([`Self::spans_in_forward`], #115 (2b)): both masks are built
    /// for them, never taken from the cached causal one. A family that reads a
    /// picture both ways in its windowed layers only
    /// (`ModelArch::reads_a_picture_both_ways_in_windowed_layers_only`) has the
    /// two masks differ wherever there is a picture, so there the windowed one is
    /// built whether its window binds or not.
    fn attention_masks(
        &mut self,
        seq_len: usize,
        kv_offset: usize,
        spans: &[std::ops::Range<usize>],
    ) -> CandleResult<ForwardMasks> {
        if seq_len == 1 {
            return Ok(ForwardMasks::default());
        }
        let apart = !spans.is_empty()
            && self
                .arch
                .reads_a_picture_both_ways_in_windowed_layers_only();
        let causal = if !spans.is_empty() && !apart {
            causal_mask_with_spans(seq_len, kv_offset + seq_len, spans, &self.device)?
        } else if kv_offset > 0 {
            // Prefix cache: suffix query attends to (offset + seq_len) key positions
            self.mask_with_offset(seq_len, kv_offset + seq_len)?
        } else {
            self.mask(seq_len)?
        };
        let windowed = self
            .sliding_window()
            .and_then(|w| {
                crate::inference::layers::window_start(w, kv_offset, seq_len)
                    .or(apart.then_some(0))
                    .map(|start| window_mask(seq_len, kv_offset, w, start, spans, &self.device))
            })
            .transpose()?;
        Ok(ForwardMasks {
            causal: Some(causal),
            windowed,
        })
    }

    /// Run `f` with `spans` — the prompt's pictures, as absolute positions
    /// (`vision::image_spans`) — attending both ways in every forward it
    /// makes, then forget them. The one way spans reach a forward; a worker
    /// wraps the prompt pass of a request that carries them.
    pub fn with_image_spans<R>(
        &mut self,
        spans: &[std::ops::Range<usize>],
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let before = std::mem::replace(&mut self.image_spans, spans.to_vec());
        let out = f(self);
        self.image_spans = before;
        out
    }

    /// Run `f` with `tree` — a tree of guesses (`inference::draft_tree`, #134) —
    /// shaping every forward it makes: each row at its tree position, reading
    /// the confirmed context and its own ancestors. The one way a tree reaches
    /// a forward; the worker wraps a check that carries one, the drafter each
    /// step of the tree it grows. Refused, before `f` runs, by a model whose
    /// layers cannot read one ([`Self::draft_tree_refusal`]).
    ///
    /// `walk`: the row the walk stood on, for a tree that FLOWS
    /// (`LayerForward::flow_walk`) — REQUIRED, so no caller forgets it: a
    /// recurrent layer reads a flowing tree only from the checkpoint it keeps
    /// there (`docs/plans/recurrent_flow.md`), and refuses one without it.
    pub fn with_draft_tree<R>(
        &mut self,
        tree: crate::inference::draft_tree::DraftTree,
        walk: Option<u32>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> Result<R, SwarmError> {
        if let Some(why) = self.draft_tree_refusal() {
            return Err(SwarmError::Inference(format!(
                "this model cannot check a tree of guesses: {why}"
            )));
        }
        let before = (self.draft_tree.replace(tree), self.flow_walk);
        self.flow_walk = walk;
        let out = f(self);
        (self.draft_tree, self.flow_walk) = before;
        Ok(out)
    }

    /// Why this segment's layers cannot read a tree of guesses, if they cannot.
    /// A tree's rows sit at positions that are not consecutive and attend a
    /// mask that is not causal: a layer reading another layer's cache must
    /// reach exactly the forward's end, and MLA ropes on its own path. A layer
    /// with a sliding window reads each row's own window
    /// (`DraftTree::rows_in_window`, #753; before v0.3.360 it refused, so such
    /// a tree is sent only to a peer advertising `features::WINDOWED_TREES`).
    /// Qwen 3.5's recurrent layers keep one state, and read a tree
    /// row by row from each row's parent's (#437: `qwen35::tree_parents_now`,
    /// up to `SsmState::MOST_ROWS_KEPT` rows, the whole tree in one forward);
    /// the verdict takes the state back into the kept path by the rows the
    /// step kept. The coordinator asks the same question of the model's family
    /// first (`ModelArch::block_tree_features`); this is the answer that holds.
    pub(crate) fn draft_tree_refusal(&self) -> Option<&'static str> {
        for layer in &self.layers {
            match layer {
                LayerVariant::Dense(lw) => {
                    if lw.kv_source.is_some() {
                        return Some("its layers share another layer's cache");
                    }
                }
                LayerVariant::DeepSeek { .. } => return Some("its attention is MLA"),
                LayerVariant::Inkling2(_) | LayerVariant::ShortConv(_) => {
                    return Some("its layers read the words just before each one")
                }
                LayerVariant::Qwen35Ssm { words: Some(_), .. } => {
                    return Some("a layer reads a table of word groups")
                }
                LayerVariant::Qwen35Attn { weights, .. } if weights.index.is_some() => {
                    return Some("a layer chooses the positions it reads")
                }
                LayerVariant::Qwen35Attn { .. } | LayerVariant::Qwen35Ssm { .. } => {}
            }
        }
        if !self.image_spans.is_empty() {
            return Some("it is reading a picture");
        }
        None
    }

    /// The pictures whose rows fall in a forward of `seq_len` positions from
    /// `first`. A picture must lie wholly inside the forward that reads it:
    /// a row cannot attend to a row a later forward has not computed yet, so
    /// a forward that cuts one in two is refused — the chunking that issues
    /// forwards keeps each picture in one ([`Self::forward_prompt_in_chunks`]).
    fn spans_in_forward(
        &self,
        first: usize,
        seq_len: usize,
    ) -> Result<Vec<std::ops::Range<usize>>, SwarmError> {
        let end = first + seq_len;
        let mut inside = Vec::new();
        for span in self
            .image_spans
            .iter()
            .filter(|s| s.start < end && first < s.end)
        {
            if span.start < first || span.end > end {
                return Err(SwarmError::Internal(format!(
                    "a forward of positions {first}..{end} cuts the picture at {}..{} in two",
                    span.start, span.end
                )));
            }
            inside.push(span.clone());
        }
        Ok(inside)
    }

    /// The sliding window this segment's windowed layers share (#278) — one
    /// size per model (`split::SlidingWindow`).
    fn sliding_window(&self) -> Option<usize> {
        self.layers.iter().find_map(|layer| match layer {
            LayerVariant::Dense(lw) => lw.sliding_window,
            _ => None,
        })
    }

    /// Run the forward pass for this segment's layer range.
    ///
    /// - For the first segment: `input` is token IDs (i64 tensor, shape [1, seq_len]).
    ///   We apply the embedding lookup and return hidden states.
    /// - For intermediate segments: `input` is hidden state activations (f32, [1, seq, hidden_dim]).
    /// - For the last segment: returns logits (f32, [vocab_size]) for the last token position.
    /// - For intermediate segments: returns hidden states (f32, [1, seq, hidden_dim]).
    ///
    /// `kv_cache_store` and `request_id` provide per-request KV-cache isolation.
    /// The cache is stored externally in the `KvCacheStore`, keyed by request_id.
    pub fn forward(
        &mut self,
        input: &Tensor,
        index_pos: usize,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
    ) -> Result<Tensor, SwarmError> {
        self.forward_with_lora(input, index_pos, kv_cache_store, request_id, None)
    }

    /// Speculative verify forward: run the model over γ positions and return
    /// logits at EVERY position (shape `[1, seq_len, vocab_size]`) instead of
    /// only the final one. Used by the distributed speculative-decoding path
    /// so the coordinator can accept/reject each draft without γ round trips.
    ///
    /// Used by the single-segment Item 2 path (first AND last segment on the
    /// same peer). The DSD multi-segment path (Item 12) uses
    /// `forward_verify_all_positions_pre_embedded` instead, since its input
    /// is hidden states from the previous segment.
    pub fn forward_verify_all_positions(
        &mut self,
        input: &Tensor,
        index_pos: usize,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
    ) -> Result<Tensor, SwarmError> {
        let (output, _) = self.forward_inner_impl(
            input,
            index_pos,
            kv_cache_store,
            request_id,
            None,
            None,
            false,
            true,
            None,
        )?;
        Ok(output)
    }

    /// Multi-segment DSD verify (Item 12): like `forward_verify_all_positions`
    /// but expects pre-embedded hidden state input (shape `[1, γ, hidden_dim]`)
    /// from the previous pipeline segment. Skips the embedding lookup and
    /// returns logits at every position (shape `[1, γ, vocab_size]`). Only
    /// valid on the last segment (has `output` head).
    pub fn forward_verify_all_positions_pre_embedded(
        &mut self,
        input: &Tensor,
        index_pos: usize,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
    ) -> Result<Tensor, SwarmError> {
        let (output, _) = self.forward_inner_impl(
            input,
            index_pos,
            kv_cache_store,
            request_id,
            None,
            None,
            true,
            true,
            None,
        )?;
        Ok(output)
    }

    /// SWIFT draft forward (arxiv 2410.06916): run the model with a layer
    /// skip mask. For each layer index `abs_layer` where
    /// `skip_mask[abs_layer]` is true, the hidden state passes through
    /// unchanged — no attention, no MLP, no KV-cache write. Layers outside
    /// this segment's range are ignored.
    ///
    /// Skipped layers' K/V cache entries remain whatever they were before
    /// this call. The verify pass (full forward over the same positions) is
    /// expected to re-populate them for all accepted positions.
    pub fn forward_with_skip_mask(
        &mut self,
        input: &Tensor,
        index_pos: usize,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
        skip_mask: &[bool],
    ) -> Result<Tensor, SwarmError> {
        let (output, _) = self.forward_inner_impl(
            input,
            index_pos,
            kv_cache_store,
            request_id,
            None,
            None,
            false,
            false,
            Some(SkipLayers {
                mask: skip_mask,
                bridge: None,
            }),
        )?;
        Ok(output)
    }

    /// [`Self::forward_with_skip_mask`] with the skipped run's effect stood in
    /// for by `bridge` ([`SkipBridge`]) where the run ends, instead of passing
    /// the hidden state through unchanged. Read by
    /// `examples/skip_agreement_probe.rs` to measure whether a stand-in fitted
    /// from the real forwards raises how often the card's guess agrees.
    pub fn forward_with_skip_bridge(
        &mut self,
        input: &Tensor,
        index_pos: usize,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
        skip_mask: &[bool],
        bridge: &SkipBridge,
    ) -> Result<Tensor, SwarmError> {
        let (output, _) = self.forward_inner_impl(
            input,
            index_pos,
            kv_cache_store,
            request_id,
            None,
            None,
            false,
            false,
            Some(SkipLayers {
                mask: skip_mask,
                bridge: Some(bridge),
            }),
        )?;
        Ok(output)
    }

    /// A forward that also returns the hidden state after each layer in
    /// `layers` (absolute indices), `[1, positions, hidden]` on the device
    /// that layer ran on — what a [`SkipBridge`] is fitted from.
    pub fn forward_capturing(
        &mut self,
        input: &Tensor,
        index_pos: usize,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
        layers: &std::collections::HashSet<usize>,
    ) -> Result<(Tensor, HashMap<usize, Tensor>), SwarmError> {
        self.forward_inner(
            input,
            index_pos,
            kv_cache_store,
            request_id,
            None,
            Some(layers),
        )
    }

    /// A forward that keeps the hidden states `capture` names ([`Capture`]),
    /// with logits at every position where `all_positions` (a speculative
    /// check, as [`Self::forward_verify_all_positions`]) — what a card's
    /// stand-in for the run it skips is fitted from
    /// (`stand_in::RunStandIn::learn`).
    pub fn forward_keeping(
        &mut self,
        input: &Tensor,
        index_pos: usize,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
        capture: Capture<'_>,
        all_positions: bool,
    ) -> Result<(Tensor, HashMap<usize, Tensor>), SwarmError> {
        self.forward_inner_impl(
            input,
            index_pos,
            kv_cache_store,
            request_id,
            None,
            Some(capture),
            false,
            all_positions,
            None,
        )
    }

    /// A speculative check — logits at every position, as
    /// [`Self::forward_verify_all_positions`] (`skip_embedding` as its
    /// `_pre_embedded` sibling) — that keeps the hidden states `capture`
    /// names: a block drafter's rows, for the computer that drafts (#428
    /// stage 3).
    pub fn forward_verify_keeping(
        &mut self,
        input: &Tensor,
        index_pos: usize,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
        skip_embedding: bool,
        capture: Capture<'_>,
    ) -> Result<ForwardOut, SwarmError> {
        self.forward_inner_impl(
            input,
            index_pos,
            kv_cache_store,
            request_id,
            None,
            Some(capture),
            skip_embedding,
            true,
            None,
        )
    }

    /// Forward pass with pre-embedded hidden states (local embedding privacy).
    ///
    /// The input tensor is already in hidden-state space (shape [1, seq, hidden_dim])
    /// — the embedding lookup is skipped even if this segment has `tok_embeddings`.
    /// Used when the requesting node performed embedding locally for privacy.
    pub fn forward_pre_embedded(
        &mut self,
        input: &Tensor,
        index_pos: usize,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
    ) -> Result<Tensor, SwarmError> {
        let (output, _) = self.forward_inner_impl(
            input,
            index_pos,
            kv_cache_store,
            request_id,
            None,
            None,
            true,
            false,
            None,
        )?;
        Ok(output)
    }

    /// A prompt pass issued in chunks of `chunk_tokens` positions.
    ///
    /// The same forward the one-shot call performs, run once per chunk with
    /// `index_pos` advancing, so the KV cache fills exactly as it would have
    /// and the answer is the same tensor — pinned by
    /// `a_prompt_pass_in_chunks_matches_the_whole_pass`. What changes is what
    /// happens BETWEEN chunks: the request's cancel flag is read (gotcha #445),
    /// and the hidden-state intermediates are one chunk wide instead of the
    /// whole prompt.
    ///
    /// Why the segment path needs this when the `Generate` path already chunks:
    /// the between-layers cancel probe (gotcha #441) has nowhere to fire on a
    /// segment of ONE layer, and the local ends of a privacy pipeline are
    /// exactly one layer each — so on a processor an agent-sized prompt ran
    /// for minutes after its client had gone, uninterruptible. A chunk
    /// boundary is a place to stop that every segment has.
    ///
    /// A segment that is not last returns hidden states, concatenated back to
    /// `[1, seq, hidden]`; the last segment returns the logits of the final
    /// position, which is the final chunk's output alone — the same as the
    /// one-shot call. `chunk_tokens == 0`, or a prompt no longer than one
    /// chunk, is the one-shot call unchanged.
    ///
    /// On a model that runs entirely on the card the chunk is at least
    /// `prefill_pacer::CARD_CHUNK_TOKENS` (`prompt_chunk_ceiling`): 128 is
    /// milliseconds there, so a cancel still lands within a fraction of a
    /// second, and the larger chunk reads the prompt ~15% faster. On a split
    /// copying its weights to the card each chunk is sized as it starts, from
    /// the card's room then (`SplitModel::prompt_reader`, #138 (1e)).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prompt_in_chunks(
        &mut self,
        input: &Tensor,
        index_pos: usize,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
        lora_adapter: Option<&LoraAdapter>,
        skip_embedding: bool,
        chunk_tokens: usize,
    ) -> Result<Tensor, SwarmError> {
        self.forward_prompt_in_chunks_keeping(
            input,
            index_pos,
            kv_cache_store,
            request_id,
            lora_adapter,
            skip_embedding,
            chunk_tokens,
            None,
        )
        .map(|(out, _)| out)
    }

    /// [`Self::forward_prompt_in_chunks`], keeping the hidden states `capture`
    /// names: each layer's last `capture.last` positions of the WHOLE pass,
    /// however it was cut — a block drafter's rows (#428 stage 3).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prompt_in_chunks_keeping(
        &mut self,
        input: &Tensor,
        index_pos: usize,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
        lora_adapter: Option<&LoraAdapter>,
        skip_embedding: bool,
        chunk_tokens: usize,
        capture: Option<Capture<'_>>,
    ) -> Result<ForwardOut, SwarmError> {
        // Each chunk sized beside the cache it allocates for THIS request.
        let ceiling = |model: &Self, at: usize| match chunk_tokens {
            0 => 0,
            n => crate::inference::prefill_pacer::prompt_chunk_ceiling(
                n,
                model.prompt_reader_for(at, kv_cache_store, request_id),
            ),
        };
        let first_chunk = ceiling(self, index_pos);
        let seq_len = input.dim(1).map_err(SwarmError::internal)?;
        // A tree of guesses is read in ONE forward: its mask and positions
        // cover the whole tree (`DraftTree::rows_for` refuses a part), and a
        // tree is at most `draft_tree::MAX_TREE_ROWS` rows — a card's prompt
        // chunk. Cut at a smaller `prefill_chunk_tokens`, a middle segment
        // refused every honest tree and failed the reply (security review of
        // #134).
        if first_chunk == 0 || seq_len <= first_chunk || self.draft_tree.is_some() {
            return self.forward_inner_impl(
                input,
                index_pos,
                kv_cache_store,
                request_id,
                lora_adapter,
                capture,
                skip_embedding,
                false,
                None,
            );
        }
        let last_segment = self.is_last();
        let mut outputs: Vec<Tensor> = Vec::new();
        // Each chunk's last rows per layer: the pass's last are among them.
        let mut kept: HashMap<usize, Vec<Tensor>> = HashMap::new();
        let mut start = 0usize;
        while start < seq_len {
            // The whole point of the chunking: a place to notice the client has
            // gone. The forward itself probes between layers; this probes
            // between chunks, which a one-layer segment otherwise never reaches.
            if start > 0 && kv_cache_store.request_cancelled(request_id) {
                return Err(SwarmError::Inference(
                    super::kv_cache::CANCELLED_MID_FORWARD.to_string(),
                ));
            }
            let chunk_tokens = if start == 0 {
                first_chunk
            } else {
                ceiling(self, index_pos + start)
            };
            // A chunk never ends inside a picture whose rows attend both ways:
            // it runs on to the picture's end (#115 (2b), `spans_in_forward`).
            let chunk_end = index_pos + start + chunk_tokens;
            let len = self
                .image_spans
                .iter()
                .find(|s| s.start < chunk_end && chunk_end < s.end)
                .map_or(chunk_tokens, |s| s.end - (index_pos + start))
                .min(seq_len - start);
            let part = input
                .narrow(1, start, len)
                .and_then(|t| t.contiguous())
                .map_err(SwarmError::internal)?;
            let (out, caught) = self.forward_inner_impl(
                &part,
                index_pos + start,
                kv_cache_store,
                request_id,
                lora_adapter,
                capture,
                skip_embedding,
                false,
                None,
            )?;
            // Held to the capture chunk by chunk: kept whole to the pass's
            // end, a long prompt's rows of every asked layer were a buffer per
            // layer the prompt's size (security review, 2026-11-08).
            for (layer, rows) in caught {
                let pieces = kept.entry(layer).or_default();
                pieces.push(rows);
                if let (Some(capture), true) = (capture.as_ref(), pieces.len() > 1) {
                    let joined = Tensor::cat(pieces, 1).map_err(SwarmError::internal)?;
                    *pieces = vec![capture.kept_on(&joined, &self.device)?];
                }
            }
            if last_segment {
                // Only the final position's logits are the answer; an earlier
                // chunk's are the cost of having somewhere to stop.
                outputs.clear();
            }
            outputs.push(out);
            start += len;
        }
        let mut caught = HashMap::with_capacity(kept.len());
        if let Some(capture) = capture {
            for (layer, pieces) in kept {
                let rows = Tensor::cat(&pieces, 1).map_err(SwarmError::internal)?;
                caught.insert(layer, capture.kept_on(&rows, &self.device)?);
            }
        }
        let out = if outputs.len() == 1 {
            outputs.pop().expect("one output")
        } else {
            Tensor::cat(&outputs, 1).map_err(SwarmError::internal)?
        };
        Ok((out, caught))
    }

    /// A prompt pass as this worker reads prompts: cut at its configured chunk
    /// (`split::PROMPT_CHUNK_TOKENS`, `inference.prefill_chunk_tokens`), raised
    /// as `prefill_pacer::prompt_chunk_ceiling` raises it — the width
    /// [`SplitModel::widest_prompt_forward`] tells the KV budget a prompt
    /// forward takes. The way in for a prompt pass that is handed no chunk of
    /// its own (`model_worker::handle_generate`, every lone request's since a
    /// lone request always guesses, gotcha #1104).
    ///
    /// **Why.** Read in ONE forward, a 15,288-token prompt on Llama-3.1-8B (29
    /// of 32 layers on an 8 GB card) held each layer's gate and up products
    /// whole — 836 MiB each — and the pool, already holding the weights and
    /// the prompt's cache, reached 8.95 GB at its peak: Windows lent the rest
    /// from system memory, and the prompt took 128-140 s to its first word,
    /// decode 2.6-3.4 tokens a second (FUTURE_WORK #456). llama.cpp cuts every
    /// batch into `n_ubatch` inside `llama_decode`, and sizes its buffers for
    /// that, never for the prompt. `SWARMLLM_PROMPT_PASS=whole` reads it in
    /// one forward, as before — the A/B.
    pub fn forward_prompt_keeping(
        &mut self,
        input: &Tensor,
        index_pos: usize,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
        capture: Option<Capture<'_>>,
    ) -> Result<ForwardOut, SwarmError> {
        static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let whole =
            *WHOLE.get_or_init(|| std::env::var("SWARMLLM_PROMPT_PASS").as_deref() == Ok("whole"));
        let chunk = if whole {
            0
        } else {
            super::PROMPT_CHUNK_TOKENS.load(std::sync::atomic::Ordering::Relaxed)
        };
        self.forward_prompt_in_chunks_keeping(
            input,
            index_pos,
            kv_cache_store,
            request_id,
            None,
            false,
            chunk,
            capture,
        )
    }

    /// Forward pass with optional LoRA adapter applied per-layer.
    ///
    /// When `lora_adapter` is `Some`, the adapter's low-rank deltas are applied
    /// to attention (Q/K/V/O) and MLP (gate/up/down) projections at each layer.
    pub fn forward_with_lora(
        &mut self,
        input: &Tensor,
        index_pos: usize,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
        lora_adapter: Option<&LoraAdapter>,
    ) -> Result<Tensor, SwarmError> {
        let (output, _) = self.forward_inner(
            input,
            index_pos,
            kv_cache_store,
            request_id,
            lora_adapter,
            None,
        )?;
        Ok(output)
    }

    /// Inner forward pass implementation. When `capture_layers` is Some, captures
    /// hidden states at the specified absolute layer indices.
    fn forward_inner(
        &mut self,
        input: &Tensor,
        index_pos: usize,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
        lora_adapter: Option<&LoraAdapter>,
        capture_layers: Option<&std::collections::HashSet<usize>>,
    ) -> Result<(Tensor, HashMap<usize, Tensor>), SwarmError> {
        self.forward_inner_impl(
            input,
            index_pos,
            kv_cache_store,
            request_id,
            lora_adapter,
            capture_layers.map(|layers| Capture {
                layers,
                last: usize::MAX,
            }),
            false,
            false,
            None,
        )
    }

    /// Bring a segment's output back to the primary device — the ONE place
    /// every forward path does it, single and batched alike.
    ///
    /// The final norm, the output head and the embedding table all live there,
    /// and a caller that serialises this for the next node expects one known
    /// device rather than "wherever the last layer happened to be". Costs
    /// nothing when the segment was never split. The batched path used to
    /// skip it, so a model split between the card and the processor answered
    /// every burst of concurrent requests with "final_norm: device mismatch"
    /// (a 500) while single requests were fine — its last layers ran on the
    /// processor and the norm sat on the card.
    ///
    /// The KV caches are deliberately NOT moved: each one belongs to its layer
    /// and must stay on that layer's device, which is what makes the
    /// card-resident layers actually fast.
    fn output_on_primary_device(&self, hidden: Residual) -> Result<Residual, SwarmError> {
        if self.layer_devices.is_empty() || hidden.device().same_device(&self.device) {
            return Ok(hidden);
        }
        hidden
            .into_tensor()
            .and_then(|t| t.to_device(&self.device))
            .map(Residual::Ready)
            .map_err(|e| SwarmError::Internal(format!("segment output to primary device: {e}")))
    }

    /// The output head: a normed hidden state → logits. The ONE place a
    /// forward makes them — single, batched and captured alike — so what the
    /// head owes every row (Gemma 2's soft cap; the file's suppressed tokens,
    /// #282) cannot be skipped by a path. The batched loop used to carry its
    /// own copy of the soft cap.
    pub(super) fn logits_from(&self, x: &Tensor) -> Result<Tensor, SwarmError> {
        self.scores_from(x, self.final_logit_softcap)
    }

    /// [`Self::logits_from`] before the model's soft cap: what a guesser reads that
    /// corrects the scores first and levels them off afterwards (`ReadsItsTarget`).
    pub(super) fn scores_before_the_cap(&self, x: &Tensor) -> Result<Tensor, SwarmError> {
        self.scores_from(x, None)
    }

    fn scores_from(&self, x: &Tensor, cap: Option<f32>) -> Result<Tensor, SwarmError> {
        let output = self
            .output
            .as_ref()
            .ok_or_else(|| SwarmError::Internal("Missing output head".into()))?;
        // What follows keeps the order of the scores but for the suppressed
        // words, any of which may stand among the highest.
        let turned = self.figures.logit_scale.is_some_and(|scale| scale <= 0.0);
        let mut logits = match self.reads_best.filter(|_| !turned) {
            Some(best) => output.forward_likeliest(x, best + self.suppressed_words()?),
            None => output.forward(x),
        }
        .map_err(|e| SwarmError::Internal(format!("output_proj: {e}")))?;
        // Muse Glimmer's, before its soft cap (llama.cpp `f_logit_scale`).
        if let Some(scale) = self.figures.logit_scale {
            logits =
                (logits * scale).map_err(|e| SwarmError::Internal(format!("logit_scale: {e}")))?;
        }
        // Gemma's final logit soft cap: tanh(logits / cap) * cap.
        if let Some(cap) = cap {
            logits = crate::inference::fast_math::softcap(&logits, cap)
                .map_err(|e| SwarmError::Internal(format!("final_logit_softcap: {e}")))?;
        }
        if let Some(suppressed) = &self.suppressed_logits {
            logits = suppressed
                .to_dtype(logits.dtype())
                .and_then(|row| logits.broadcast_add(&row))
                .map_err(|e| SwarmError::Internal(format!("suppressed_tokens: {e}")))?;
        }
        Ok(logits)
    }

    /// How many words the file suppresses ([`Self::suppressed_logits`]).
    fn suppressed_words(&self) -> Result<usize, SwarmError> {
        let Some(row) = &self.suppressed_logits else {
            return Ok(0);
        };
        if !row.device().is_cpu() {
            return Ok(0);
        }
        let row = row.to_vec1::<f32>().map_err(SwarmError::internal)?;
        Ok(row.iter().filter(|v| **v != 0.0).count())
    }

    /// Core forward pass. When `skip_embedding` is true, the input is treated as
    /// pre-embedded hidden states even if this segment has `tok_embeddings`.
    /// When `all_positions` is true AND this is the last segment, the logits
    /// are computed at every input position and returned as `[1, seq_len,
    /// vocab]` (used by speculative-decoding verification). Default: slice to
    /// the final position only.
    /// When `skip_mask` is `Some`, layers `i` for which `skip_mask[abs_layer_i]`
    /// is true are skipped entirely (identity pass-through, no KV write) — the
    /// SWIFT self-speculative draft path.
    ///
    /// Phase-dispatching wrapper around [`Self::forward_inner_body`].
    ///
    /// **The single place a forward pass is bound to a CPU thread pool.**
    /// Every public entry point — plain forward, LoRA, speculative verify,
    /// pre-embedded segment, SWIFT skip-mask — funnels through here, so none of
    /// them has to remember to do it and a new one inherits it. Reading a
    /// prompt and writing a reply want opposite thread counts; see
    /// [`crate::inference::cpu_pools`] for the measurements.
    ///
    /// **And the one place a forward the card ran out of memory for is run
    /// once more** (FUTURE_WORK #367 (d), fix (3b)): the room the card lends is
    /// let go first ([`Self::let_lent_room_go`]: a guess head's copy, then the
    /// saved prompts) — caches, where the conversation is not — and only where
    /// the request's caches stand where the forward began (the layer loop's error arm cuts them
    /// back; an error after the write-back leaves them advanced, and a
    /// recurrent state that could not be rewound is dropped), so the second
    /// run reads exactly what the first did. The allocator has already asked
    /// the driver twice by then (`CudaDevice::ask_again_after_a_refusal`, fix
    /// (3a)); what it could not find idle, the saved prompts may hold. Without
    /// this, ANY such error ends the worker and pins the model to the
    /// processor (`worker_ipc::permanent_gpu_failure`). A/B
    /// `SWARMLLM_FORWARD_RERUN=0`.
    ///
    /// Every single forward is one paced step (`inference::pace`, #440 step
    /// 4): while the computer is hot it is followed by a pause as long as it
    /// took, cut short if the request is cancelled.
    #[allow(clippy::too_many_arguments)]
    fn forward_inner_impl(
        &mut self,
        input: &Tensor,
        index_pos: usize,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
        lora_adapter: Option<&LoraAdapter>,
        capture_layers: Option<Capture<'_>>,
        skip_embedding: bool,
        all_positions: bool,
        skip_mask: Option<SkipLayers<'_>>,
    ) -> Result<(Tensor, HashMap<usize, Tensor>), SwarmError> {
        #[cfg(test)]
        if let Ok(read) = input.dim(1) {
            WIDEST_FORWARD.with(|w| w.set(w.get().max(read)));
        }
        let rows = rows_in(input);
        let step = self.a_step_of(rows);
        let out = self.forward_inner_unpaced(
            input,
            index_pos,
            kv_cache_store,
            request_id,
            lora_adapter,
            capture_layers,
            skip_embedding,
            all_positions,
            skip_mask,
        );
        step.end(
            || {
                let _ = self.device.synchronize();
            },
            || kv_cache_store.request_cancelled(request_id),
        );
        out
    }

    /// [`Self::forward_inner_impl`] before its pace: the forward, and its one
    /// run again after the card's saved prompts go.
    #[allow(clippy::too_many_arguments)]
    fn forward_inner_unpaced(
        &mut self,
        input: &Tensor,
        index_pos: usize,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
        lora_adapter: Option<&LoraAdapter>,
        capture_layers: Option<Capture<'_>>,
        skip_embedding: bool,
        all_positions: bool,
        skip_mask: Option<SkipLayers<'_>>,
    ) -> Result<(Tensor, HashMap<usize, Tensor>), SwarmError> {
        let num_layers = self.layers.len();
        let held_before =
            kv_cache_store.positions_in_place(&self.kv_model_key, request_id, num_layers);
        let first =
            if self.flow_walk.is_some() && self.device.is_cuda() && fault_flow_out_of_memory() {
                Err(SwarmError::Internal(
                    r#"fault: DriverError(CUDA_ERROR_OUT_OF_MEMORY, "out of memory")"#.into(),
                ))
            } else {
                self.forward_once(
                    input,
                    index_pos,
                    kv_cache_store,
                    request_id,
                    lora_adapter,
                    capture_layers,
                    skip_embedding,
                    all_positions,
                    skip_mask,
                )
            };
        let mut e = match first {
            Err(e)
                if worth_running_again(
                    &e,
                    self.device.is_cuda(),
                    held_before,
                    kv_cache_store.positions_in_place(&self.kv_model_key, request_id, num_layers),
                ) =>
            {
                e
            }
            Err(e) => {
                return Err(self.a_flows_step_without_room(
                    e,
                    kv_cache_store,
                    request_id,
                    held_before,
                ))
            }
            ok => return ok,
        };
        while let Some((let_go, freed)) = self.let_lent_room_go(kv_cache_store) {
            let again = self.forward_once(
                input,
                index_pos,
                kv_cache_store,
                request_id,
                lora_adapter,
                capture_layers,
                skip_embedding,
                all_positions,
                skip_mask,
            );
            tracing::info!(
                request_id,
                index_pos,
                positions = input.dim(1).unwrap_or(1),
                let_go,
                let_go_mb = freed >> 20,
                ran_again = again.is_ok(),
                first_error = %e,
                "The graphics card ran out of memory in a forward; room it lends was let go and \
                 the forward run again"
            );
            match again {
                Err(still) => {
                    let held = kv_cache_store.positions_in_place(
                        &self.kv_model_key,
                        request_id,
                        num_layers,
                    );
                    let once_more =
                        worth_running_again(&still, self.device.is_cuda(), held_before, held);
                    e = still;
                    if !once_more {
                        break;
                    }
                }
                ok => return ok,
            }
        }
        Err(self.a_flows_step_without_room(e, kv_cache_store, request_id, held_before))
    }

    /// Give back room this model's card lends, for a step it ran out of memory
    /// for: a guess head's copy first (#481 (3c)) — guesses go on without it —
    /// and every saved prompt once there is none. What went and its bytes;
    /// `None` once nothing is left, so a step runs again at most twice.
    pub(crate) fn let_lent_room_go(
        &self,
        kv_cache_store: &KvCacheStore,
    ) -> Option<(&'static str, u64)> {
        if let Some(bytes) = self.give_back_the_guess_copy() {
            return Some(("the guess head's copy", bytes));
        }
        let freed = kv_cache_store.let_saved_prompts_go(self.kv_home());
        (freed > 0).then_some(("the saved prompts", freed))
    }

    /// `e`, or — where `e` is the card running out of memory in a step of a
    /// FLOW (`flow_walk` set, the one marker of a flowing forward here), its
    /// caches put back where the step began — the refusal for room the flow
    /// already answers ([`crate::error::NO_ROOM_TO_CONTINUE`], what this
    /// executor's own budget says when it sees the step coming): the
    /// requester's flow finishes the reply in tree rounds and its run's next
    /// flows keep fewer rows ahead of the walk (`dsd_flow::note_flow_refused_for_room`),
    /// and this worker stays on its card.
    ///
    /// Raw, the error is fatal (`worker_ipc::worker_error_is_fatal`): the
    /// worker is recycled and the model pinned to the processor
    /// (`CpuPins`). The 27B's far end in Australia ran out inside its output
    /// head 87 forwards into a flow (2026-12-02, and on 11-30): its 55 layers
    /// reloaded with none on its card and the next reply read 1.78 tok/s, for
    /// a step whose caches were whole and whose memory went with the flow.
    /// Only a flow's: a flow is the one forward whose requester answers a
    /// refusal by asking for less (any other check fails its reply, and would
    /// fail the next one the same way on a worker that kept the card). Not
    /// where the caches could not be put back — that conversation is lost
    /// whatever answers. The refusal carries the card's state
    /// (`kv_budget::what_the_card_held`) and no word the fatal reading
    /// matches. `SWARMLLM_FLOW_OUT_OF_MEMORY=fatal`: the raw error, as before.
    ///
    /// Prior art: llama.cpp's server answers a decode with no room by halving
    /// its batch and trying again, resetting it on success, and fails only the
    /// slots at a batch of one — never the process (`server.cpp`, "retrying
    /// with smaller batch", #6637/#13746); fairseq's trainer catches an
    /// out-of-memory in one step and goes on (`trainer.py`, "attempting to
    /// recover from OOM").
    fn a_flows_step_without_room(
        &self,
        e: SwarmError,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
        held_before: Option<usize>,
    ) -> SwarmError {
        let held_after =
            kv_cache_store.positions_in_place(&self.kv_model_key, request_id, self.layers.len());
        if !(flow_out_of_memory_refuses()
            && refused_for_room_in_a_flow(
                &e,
                self.flow_walk.is_some(),
                self.device.is_cuda(),
                held_before,
                held_after,
            ))
        {
            return e;
        }
        let card =
            super::kv_budget::what_the_card_held(&self.device, kv_cache_store).unwrap_or_default();
        tracing::warn!(
            request_id,
            error = %e,
            card = %card,
            "DIAG: the graphics card had no room for a step of a flow — refused for room, the worker keeps its card"
        );
        a_flows_refusal_for_room(&card)
    }

    /// One forward, bound to its phase's thread pool — the body of
    /// [`Self::forward_inner_impl`], which may run it twice.
    #[allow(clippy::too_many_arguments)]
    fn forward_once(
        &mut self,
        input: &Tensor,
        index_pos: usize,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
        lora_adapter: Option<&LoraAdapter>,
        capture_layers: Option<Capture<'_>>,
        skip_embedding: bool,
        all_positions: bool,
        skip_mask: Option<SkipLayers<'_>>,
    ) -> Result<(Tensor, HashMap<usize, Tensor>), SwarmError> {
        // Query positions, i.e. which phase this is. Dim 1 is `seq_len` for
        // both token ids [1, seq] and pre-embedded hidden states [1, seq, d].
        let seq_len = input.dim(1).unwrap_or(1);
        // The processor layers this forward RUNS — a skipped one does no work
        // (`cpu_layers_run`).
        let cpu_layers = self.cpu_layers_run(skip_mask.map(|s| s.mask));
        // Whose prompt this is decides how many cores may read it — the
        // owner's on every one, the swarm's within the contribution level.
        let for_the_owner = kv_cache_store.serves_the_owner(request_id);
        let every_core = self.a_step_may_use_every_core();
        crate::inference::cpu_pools::in_phase_pool(
            seq_len,
            cpu_layers,
            for_the_owner,
            every_core,
            || {
                // One position, the whole model's own weights: a decode step,
                // which may go to the card as one CUDA graph.
                // A decode step, or a speculative check of a few positions — the
                // latter only where no causal mask is read, since the mask is
                // built on the host (`mask_is_read`) — or a level of a tree's rows
                // where the card's tree attention reads their visibility on every
                // layer (#134).
                let shape_may_be_captured = match &self.draft_tree {
                    None => seq_len == 1 || !self.mask_is_read(),
                    Some(_) => self.tree_steps_may_be_captured(),
                };
                // The rows a guess head or a block drafter reads are kept by
                // the graph itself (`graph_keeps_rows`); any other capture
                // runs plainly.
                let capture_in_graph = match capture_layers {
                    None => true,
                    Some(capture) => self.graph_keeps_rows(capture),
                };
                // Past 8 rows: a recurrent model's flowing tree, or any check
                // or tree of a dense model (#523).
                let widest = if (self.draft_tree.is_some()
                    && self.wide_tree_may_be_captured(seq_len))
                    || self.wide_check_may_be_captured(seq_len)
                {
                    crate::inference::cuda_graph::MAX_TREE_POSITIONS
                } else {
                    crate::inference::cuda_graph::MAX_POSITIONS
                };
                if seq_len <= widest
                    && shape_may_be_captured
                    && self.image_spans.is_empty()
                    && lora_adapter.is_none()
                    && capture_in_graph
                    && skip_mask.is_none()
                {
                    if let Some(out) = self.forward_decode_as_graph(
                        input,
                        index_pos,
                        kv_cache_store,
                        request_id,
                        skip_embedding,
                        all_positions,
                        capture_layers,
                    )? {
                        return Ok(out);
                    }
                }
                self.forward_inner_body(
                    input,
                    index_pos,
                    kv_cache_store,
                    request_id,
                    lora_adapter,
                    capture_layers,
                    skip_embedding,
                    all_positions,
                    skip_mask,
                    None,
                )
            },
        )
    }

    /// Whether a forward of several positions on this segment reads the causal
    /// mask. On a card with flash-attention built in, every attention call of a
    /// dense layer over several positions goes to the flash kernel, which
    /// takes causality as a flag and never reads the mask
    /// (`layers::run_attention`) — unless standard attention is forced (a
    /// speculation session's numerics, `SWARMLLM_FORCE_STANDARD_ATTN`) or
    /// flash is barred from an offset causal mask
    /// (`SWARMLLM_FLASH_OFFSET_CAUSAL=0`). Building it anyway was a
    /// host→device copy on every prompt chunk and every speculative check on a
    /// card, and the one thing that kept a check from being captured.
    /// `run_attention` refuses standard attention over several positions with
    /// no mask, so a disagreement here fails loudly.
    ///
    /// Qwen 3.5's layers count as dense here (2026-10-25, #228 (5)): its
    /// attention layers call the same `run_attention`, and its DeltaNet layers
    /// read no mask at all — leaving them out kept every Qwen 3.5 check of
    /// several positions off the graph, at 2-3× a captured step.
    ///
    /// An Inkling 2 run tells what a row reads from the positions
    /// (`inkling2::Weights::attend`), on every device.
    pub(super) fn mask_is_read(&self) -> bool {
        let positions_tell =
            (self.layers.iter()).all(|layer| matches!(layer, LayerVariant::Inkling2(_)));
        #[cfg(feature = "flash-attn")]
        {
            let flash_takes_it = self.device.is_cuda()
                && self.layer_devices.is_empty()
                && self.layers.iter().all(LayerVariant::flash_may_attend)
                && !crate::inference::attn_kernel::is_force_standard_attn()
                && crate::inference::layers::flash_handles_offset_causal();
            !flash_takes_it && !positions_tell
        }
        #[cfg(not(feature = "flash-attn"))]
        {
            !positions_tell
        }
    }

    /// Whether a forward of a tree's rows may be captured like a check (#134):
    /// held whole on the card, every layer a dense one whose attention the
    /// card's tree kernel takes (`decode_attn::card_kernel_covers`, the kernel
    /// on). Its attention then reads the tree's visibility bits — made before
    /// the capture with the rope rows (`layers::stage_tree_forward`) — and no
    /// mask, which would be a host copy inside it. Uncaptured, a level of the
    /// 0.5B drafter's tree was ~530 launches, nearly all host time (~12 ms on
    /// an idle card). `SWARMLLM_TREE_GRAPH=0` keeps it op by op. Qwen 3.5's
    /// recurrent layers read the tree's parents, which are made on the card
    /// before the capture too (`layers::stage_a_tree_check`; until 2027-01-02
    /// such a check ran op by op, 2-3x a captured one).
    fn tree_steps_may_be_captured(&self) -> bool {
        self.a_trees_steps_may_be_captured(self.flow_walk.is_some())
    }

    /// Are the steps of a tree that FLOWS sent to this segment recorded, so
    /// that a few rows gain by all having ONE shape? What a far end that skips
    /// rows asks before it pads them (`draft_tree::live_rows_width`): a segment
    /// with a layer, or a layer's experts, on the processor records nothing
    /// ([`Self::decode_graph_ineligibility`]), nor does one whose recording
    /// gave up.
    pub(crate) fn records_a_flowing_trees_steps(&mut self) -> bool {
        self.settle_decode_graph();
        matches!(
            self.decode_graph,
            crate::inference::cuda_graph::DecodeGraphSlot::On(_)
        ) && self.a_trees_steps_may_be_captured(true)
    }

    fn a_trees_steps_may_be_captured(&self, flows: bool) -> bool {
        use crate::inference::decode_attn::card_kernel_covers;
        // Qwen 3.5's recurrent layers' tables are staged before the capture:
        // `layers::stage_flowing_states` for a tree that FLOWS, else
        // `layers::stage_a_tree_check`.
        crate::inference::cuda_graph::tree_steps_requested()
            && crate::inference::decode_attn::tree_kernel_enabled()
            && self.device.is_cuda()
            && self.layer_devices.is_empty()
            && self.layers.iter().all(|layer| match layer {
                LayerVariant::Dense(lw) => {
                    lw.attn_sinks.is_none()
                        && card_kernel_covers(lw.n_head, lw.n_kv_head, lw.head_dim)
                }
                LayerVariant::Qwen35Attn { weights, .. } => {
                    card_kernel_covers(weights.n_head, weights.n_kv_head, weights.head_dim)
                }
                LayerVariant::Qwen35Ssm { weights, .. } if flows => {
                    weights.flowing_level_may_be_captured()
                }
                LayerVariant::Qwen35Ssm { weights, .. } => weights.tree_check_may_be_captured(),
                LayerVariant::DeepSeek { .. }
                | LayerVariant::Inkling2(_)
                | LayerVariant::ShortConv(_) => false,
            })
    }

    /// Whether a FLOWING tree's forward of `rows` may be captured past
    /// `cuda_graph::MAX_POSITIONS`, up to `MAX_TREE_POSITIONS` — beside
    /// [`Self::tree_steps_may_be_captured`], which the caller asks too. Only a
    /// flow's (a tree check that does not flow sizes its rows by price, so its
    /// widths are many) — and a walk is set only for a flow through recurrent
    /// layers (`model_worker::flow_walk_to_apply`); a dense model's forwards,
    /// flowing or not, are [`Self::wide_check_may_be_captured`]'s (#523) — and
    /// only where every attention layer reads the tree
    /// through the tiled kernel over the half cache
    /// (`decode_attn::tree_rows_tiled`, `layers::kv_half_on_card_enabled`): past
    /// 8 rows the other kernel declines and the matmul path would read a mask
    /// made on the host, which refuses the capture. `SWARMLLM_TREE_GRAPH_WIDE=0`
    /// keeps every tree's capture to 8 rows.
    ///
    /// **And only where no layer has experts** (pre-release review of v0.3.309):
    /// a Qwen 3.5 mixture of experts (Qwen3.6-35B-A3B) with its experts stacked
    /// on the card multiplies more than a few rows with `moe_gemm_gguf_prefill`,
    /// whose sort runs through Thrust — scratch it may take with a plain
    /// `cudaMalloc`, which a capture in thread-local mode refuses. Only the 8-row
    /// path was ever captured with experts; the wide capture measured within
    /// the link's spread (`docs/invariants/inference.md` § "A flowing forward of
    /// up to 16 rows is captured too"), so such a model keeps 8 rows rather
    /// than spend refusals and leaked scratch finding out.
    /// Prior art: CUDA's stream-capture rules (`cudaStreamCaptureModeThreadLocal`
    /// refuses a potentially unsafe call such as `cudaMalloc` on the capturing
    /// thread); llama.cpp captures only after a warm-up shows the graph stable.
    fn wide_tree_may_be_captured(&self, rows: usize) -> bool {
        self.flow_walk.is_some()
            && crate::inference::cuda_graph::wide_trees_requested()
            && crate::inference::layers::kv_half_on_card_enabled()
            && crate::inference::decode_attn::tree_rows_tiled(rows)
            && self.layers.iter().all(|layer| match layer {
                LayerVariant::Dense(lw) => matches!(lw.ffn, FfnVariant::Dense(_)),
                LayerVariant::Qwen35Attn { ffn, .. } | LayerVariant::Qwen35Ssm { ffn, .. } => {
                    matches!(ffn, FfnVariant::Dense(_))
                }
                LayerVariant::DeepSeek { .. }
                | LayerVariant::Inkling2(_)
                | LayerVariant::ShortConv(_) => false,
            })
    }

    /// Whether a DENSE model's check or tree of `rows` may be captured past
    /// `cuda_graph::MAX_POSITIONS`, up to `MAX_TREE_POSITIONS` (2026-11-30,
    /// #523) — beside what the caller asks of every capture (no mask read for
    /// a chain, [`Self::tree_steps_may_be_captured`] for a tree). A split's
    /// coordinator asks a segment for up to 16 guesses a check
    /// (`MAX_GUESSES_PER_CHECK`), a tree's price picks any row count, and op by
    /// op past 8 rows a small model's check cost what one of 32 does (0.5B
    /// Q8_0 at 2,052 positions: 8 rows 3.9 ms captured, 16 rows 7.6, 32 rows
    /// 7.8). Every layer with a dense FFN — experts keep 8 rows, for the reason
    /// [`Self::wide_tree_may_be_captured`] gives — and its attention tiled over the half
    /// cache, as a wide flowing tree's (`decode_attn::tree_rows_tiled`,
    /// `layers::kv_half_on_card_enabled`): a chain past 8 rows reads the same
    /// kernel through `layers::chain_visibility_on`. The widths a reply may
    /// meet are recorded while the worker is idle ([`Self::widths_to_record`]).
    /// `SWARMLLM_CHECK_GRAPH_WIDE=0` keeps 8 rows, as before.
    ///
    /// **Qwen 3.5's layers too** (2027-01-02, #837): its recurrent layers read a
    /// flowing tree's 16 rows in a capture since 2026-11-23, and a chain's are fewer
    /// tables. A block drafter trained for 15 guesses had 7 of them checked.
    fn wide_check_may_be_captured(&self, rows: usize) -> bool {
        crate::inference::cuda_graph::wide_checks_requested()
            && self.device.is_cuda()
            && crate::inference::layers::kv_half_on_card_enabled()
            && crate::inference::decode_attn::tree_rows_tiled(rows)
            && self.layers.iter().all(|layer| match layer {
                LayerVariant::Dense(lw) => matches!(lw.ffn, FfnVariant::Dense(_)),
                LayerVariant::Qwen35Attn { ffn, .. } | LayerVariant::Qwen35Ssm { ffn, .. } => {
                    matches!(ffn, FfnVariant::Dense(_))
                }
                _ => false,
            })
    }

    /// The most rows a check of a TREE of guesses on this computer may read: of a model whole on
    /// a card, what a captured check may ([`Self::widest_captured_check`]) where its tree checks
    /// are captured; of one whole on the processor, as many as its rows are kept to come back
    /// over, each at the price of a row there. 0 elsewhere: op by op on a card a branch costs more
    /// than it keeps.
    pub(crate) fn rows_of_a_local_tree_check(&self) -> usize {
        if !self.is_first() || !self.is_last() || self.draft_tree_refusal().is_some() {
            0
        } else if self.device.is_cpu() {
            crate::inference::cuda_graph::MAX_TREE_POSITIONS
        } else if self.runs_entirely_on_card() && self.a_trees_steps_may_be_captured(false) {
            self.widest_captured_check()
        } else {
            0
        }
    }

    /// Does a tree check of any size cost what its rows do? Not on a card, which keeps a recorded
    /// graph for each.
    pub(crate) fn tree_checks_of_any_size(&self) -> bool {
        self.device.is_cpu()
    }

    /// Does a layer here mix experts?
    pub(crate) fn mixes_experts(&self) -> bool {
        (self.layers.iter()).any(|l| matches!(l.ffn(), FfnVariant::MoE(_)))
    }

    /// The most positions one captured check of this model may carry: 16 where
    /// a model's wide checks are captured
    /// ([`Self::wide_check_may_be_captured`]), else 8 — the widest the worker's
    /// own guesses check on a card (`model_worker::LocalSpec`) and the widest
    /// the idle recording names. Fewer where a layer keeps its experts in a bank
    /// that could not hold so many words' picks at once
    /// ([`super::moe_bank::ExpertBank::widest_check`]).
    pub(crate) fn widest_captured_check(&self) -> usize {
        use crate::inference::cuda_graph::{MAX_POSITIONS, MAX_TREE_POSITIONS};
        if self.wide_check_may_be_captured(MAX_TREE_POSITIONS) {
            MAX_TREE_POSITIONS
        } else {
            let banks = self.layers.iter().filter_map(|l| match l.ffn() {
                FfnVariant::MoE(m) => Some(m.bank.as_ref()?.widest_check(m.n_experts_used)),
                FfnVariant::Dense(_) => None,
            });
            banks.min().unwrap_or(MAX_POSITIONS).min(MAX_POSITIONS)
        }
    }

    /// Why this model's decode steps may NOT be captured, if they may not. The
    /// capture has been checked on dense layers held whole on one device, and
    /// on Qwen 3.5's: its DeltaNet layers write their state into buffers kept
    /// for it, never the state they read (`SsmState`, #228 (4)), and on the
    /// card kernel only. A mixture-of-experts feed-forward is checked where its
    /// experts are stacked on the card ([`ffn_capture_ineligibility`]).
    fn decode_graph_ineligibility(&self) -> Option<&'static str> {
        if !self.layer_devices.is_empty() {
            return Some("the model is split between the card and the processor");
        }
        // Gemma 4 E2B/E4B's per-layer rows are gathered on the processor; a
        // captured step builds its per-layer inputs BEFORE its capture
        // (`Prepared`, #295).
        if self.mixes_streams() {
            return Some("a layer that mixes several residual streams (#788)");
        }
        for layer in &self.layers {
            let ffn = match layer {
                LayerVariant::Dense(lw) => &lw.ffn,
                LayerVariant::Qwen35Attn { ffn, .. } => ffn,
                LayerVariant::Qwen35Ssm { weights, ffn, .. } => {
                    if !weights.delta_rule_runs_on_the_card_kernel() {
                        return Some(
                            "a recurrent layer whose state is not updated by the card kernel",
                        );
                    }
                    ffn
                }
                LayerVariant::DeepSeek { .. } => {
                    return Some("a layer type the capture has not been checked on (MLA)")
                }
                LayerVariant::Inkling2(_) => {
                    return Some("a layer that mixes several residual streams (#390)")
                }
                LayerVariant::ShortConv(w) => &w.ffn,
            };
            if let Some(why) = ffn_capture_ineligibility(ffn) {
                return Some(why);
            }
        }
        None
    }

    /// A decode step sent to the card as one CUDA graph where that is safe —
    /// see [`crate::inference::cuda_graph`] for the conditions and why each
    /// exists. `Ok(None)` hands the step to the ordinary path untouched: this
    /// model does not capture at all.
    #[allow(clippy::too_many_arguments)]
    fn forward_decode_as_graph(
        &mut self,
        input: &Tensor,
        index_pos: usize,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
        skip_embedding: bool,
        all_positions: bool,
        capture_layers: Option<Capture<'_>>,
    ) -> Result<Option<ForwardOut>, SwarmError> {
        use crate::inference::cuda_graph::DecodeGraphSlot;
        self.settle_decode_graph();
        let mut graph = match std::mem::replace(&mut self.decode_graph, DecodeGraphSlot::Off) {
            DecodeGraphSlot::On(graph) => graph,
            other => {
                self.decode_graph = other;
                return Ok(None);
            }
        };
        let out = self.decode_step_with_graph(
            &mut graph,
            input,
            index_pos,
            kv_cache_store,
            request_id,
            skip_embedding,
            all_positions,
            capture_layers,
        );
        self.decode_graph = DecodeGraphSlot::On(graph);
        out.map(Some)
    }

    /// Decide, once, whether this model's decode steps are captured: at its
    /// first decode step, or before it where an idle worker records the
    /// widths ahead ([`Self::widths_to_record`]).
    fn settle_decode_graph(&mut self) {
        use crate::inference::cuda_graph::DecodeGraphSlot;
        if matches!(self.decode_graph, DecodeGraphSlot::Unchecked) {
            self.decode_graph =
                DecodeGraphSlot::decide(&self.device, self.decode_graph_ineligibility());
        }
    }

    /// The step shapes, widest first, a reply on this card may ask for and
    /// whose graph is not recorded yet — what `model_worker::warm_check_widths`
    /// records while the worker has nothing to do
    /// ([`crate::inference::cuda_graph::shapes_to_record`]): every check width,
    /// then every tree row count where a tree's rows are captured
    /// ([`Self::tree_steps_may_be_captured`]) and read
    /// ([`Self::draft_tree_refusal`]), each up to
    /// [`Self::widest_captured_check`] (16 without experts, #523). A whole model, or a split's FIRST
    /// segment — its forwards carry token ids, as the recording's do (#357
    /// (b)); a later segment's carry another computer's rows. Empty where
    /// nothing is captured (off a card, a card/processor split) and once
    /// recorded. A check of several positions is captured only where no mask
    /// is read ([`Self::mask_is_read`]); there only the step is named.
    pub(crate) fn widths_to_record(&mut self) -> Vec<crate::inference::cuda_graph::StepShape> {
        use crate::inference::cuda_graph::DecodeGraphSlot;
        if !self.widths_recorded_ahead() || self.draft_tree.is_some() {
            return Vec::new();
        }
        self.settle_decode_graph();
        let widest_check = self.widest_captured_check();
        let widest = if self.mask_is_read() { 1 } else { widest_check };
        let trees = self.tree_steps_may_be_captured() && self.draft_tree_refusal().is_none();
        let widest_tree = if trees { widest_check } else { 0 };
        match &self.decode_graph {
            DecodeGraphSlot::On(graph) if !graph.widths_recorded() => {
                crate::inference::cuda_graph::shapes_to_record(widest, widest_tree, |shape| {
                    graph.has_graph(shape)
                })
            }
            _ => Vec::new(),
        }
    }

    /// Whether an idle worker records this model's step shapes ahead
    /// ([`Self::widths_to_record`]): a card's whole model or first segment,
    /// unless `SWARMLLM_CUDA_GRAPH_WARM=0`. Where it does, a reply leaves a
    /// shape's first graph to that recording
    /// ([`crate::inference::cuda_graph::DecodeGraph::may_make_graph`]).
    fn widths_recorded_ahead(&self) -> bool {
        crate::inference::cuda_graph::record_widths_ahead()
            && self.device.is_cuda()
            && self.is_first()
    }

    /// Of a layer that mixes several residual streams (Qwen4), a guesser reads
    /// what its attention reads: one row a position, the mix the layer computes
    /// anyway, kept as layer `l - 1`'s, whose output it is the reading of. The
    /// streams themselves are kept of the model's last layer alone, for the
    /// output head's own mix ([`Self::keeps_a_layers_output`]).
    ///
    /// Prior art: llama.cpp's `embeddings_layer_inp_attn` (PR 33695,
    /// `qwen4exp.cpp`: `t_layer_inp[il] = attn_mix.cur`). Its default, the mean
    /// of the streams, kept 3.33 guesses a block of Qwen4 35B-A3B's drafter
    /// where this kept 3.74.
    fn keep_what_attention_reads(
        &self,
        layer_idx: usize,
        reads: &Tensor,
        capture: Option<Capture<'_>>,
        kept: &mut HashMap<usize, Tensor>,
    ) -> Result<(), SwarmError> {
        let Some(capture) = capture.filter(|_| self.layers[layer_idx].mixes_streams()) else {
            return Ok(());
        };
        let before = (self.layer_start + layer_idx).checked_sub(1);
        if let Some(before) = before.filter(|l| capture.layers.contains(l)) {
            kept.insert(before, capture.kept_on(reads, &self.device)?);
        }
        Ok(())
    }

    /// Whether `capture` is answered with `layer`'s own output: every layer it
    /// names, but of a model that mixes streams the last one only
    /// ([`Self::keep_what_attention_reads`]).
    fn keeps_a_layers_output(&self, capture: Capture<'_>, layer: usize) -> bool {
        capture.layers.contains(&layer) && (layer + 1 == self.total_layers || !self.mixes_streams())
    }

    /// The layers (absolute) whose rows a forward of this range keeps for a
    /// guesser: those it runs; of a model that mixes streams, those whose NEXT
    /// layer it runs, and the model's last.
    pub(crate) fn keeps_the_rows_of(&self, layer: usize) -> bool {
        let runs = self.layers_as_run();
        if self.mixes_streams() && layer + 1 < self.total_layers {
            runs.contains(&(layer + 1))
        } else {
            runs.contains(&layer)
        }
    }

    /// This range's layers, one the model runs several times counted each time: Inkling 2
    /// Mini's file holds 24 and a word goes through 48, which is how a drafter names them.
    pub(crate) fn layers_as_run(&self) -> std::ops::Range<usize> {
        self.layer_start..self.layer_end.max(self.layer_start + self.layers.len())
    }

    /// Does this model carry several residual streams between its layers (Qwen4)?
    pub(crate) fn mixes_streams(&self) -> bool {
        self.layers.first().is_some_and(LayerVariant::mixes_streams)
    }

    /// The layers (absolute) whose output EVERY captured step of this model
    /// copies out, asked or not, so a step that keeps them and one that does
    /// not record the same graph: the trunk's last layer where a guess head
    /// (#425) or a guesser the reply teaches (#751) reads it, and the layers a
    /// block drafter reads that this segment runs (#428 — llama.cpp marks them
    /// as outputs of every target graph, `llama-graph.cpp`'s
    /// `embeddings_layer_inp`).
    fn layers_every_captured_step_keeps(&self) -> Vec<usize> {
        let mut layers: Vec<usize> = self
            .block_drafter()
            .map(|d| {
                d.target_layers()
                    .iter()
                    .copied()
                    .filter(|&l| self.keeps_the_rows_of(l))
                    .collect()
            })
            .unwrap_or_default();
        // Beside the model's end only: a head beside a split's first segment
        // reads another segment's last layer (`split_head_reads_layer`).
        layers.extend(
            self.mtp_capture_layer()
                .or_else(|| self.a_reply_teaches_from()),
        );
        layers.sort_unstable();
        layers.dedup();
        layers
    }

    /// Does a captured step keep what `capture` asks for? Only layers every
    /// captured step copies out ([`Self::layers_every_captured_step_keeps`]).
    fn graph_keeps_rows(&self, capture: Capture<'_>) -> bool {
        let kept = self.layers_every_captured_step_keeps();
        !capture.layers.is_empty() && capture.layers.iter().all(|l| kept.contains(l))
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_step_with_graph(
        &mut self,
        graph: &mut crate::inference::cuda_graph::DecodeGraph,
        input: &Tensor,
        index_pos: usize,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
        skip_embedding: bool,
        all_positions: bool,
        capture_layers: Option<Capture<'_>>,
    ) -> Result<(Tensor, HashMap<usize, Tensor>), SwarmError> {
        let follows = graph.follows_previous_step(request_id, index_pos);
        let cache_key = KvCacheStore::cache_key(&self.kv_model_key, request_id);
        let positions = input.dim(1).map_err(SwarmError::internal)?;
        // A tree's rows run other kernels than a check of as many positions,
        // so they keep a graph of their own.
        let shape = if self.draft_tree.is_some() {
            crate::inference::cuda_graph::StepShape::tree(positions)
        } else {
            crate::inference::cuda_graph::StepShape::chain(positions)
        };
        // Every step is timed on the card, so a shape's rest is weighed against
        // what its graph measurably costs (`DecodeGraph::note_uncaptured`).
        let began = graph.begin_step(&self.device, shape);
        // A step that grows a KV buffer frees memory allocated outside the
        // capture and keeps memory allocated inside it — never captured. Nor
        // is a conversation's first decode step: it is the one that may shed a
        // hydrated snapshot's mirror, and it loads the kernel modules.
        let template = graph.template(all_positions, shape).cloned();
        let caches_ready = template.is_some()
            && follows
            && kv_cache_store.every_cache_holds(&cache_key, index_pos + positions, |slot| {
                self.slot_keeps_no_cache(slot)
            });
        let not_ready = template.is_some() && !caches_ready;
        if not_ready && tracing::enabled!(tracing::Level::DEBUG) {
            let why = kv_cache_store.why_a_cache_does_not_hold(
                &cache_key,
                index_pos + positions,
                |slot| self.slot_keeps_no_cache(slot),
            );
            tracing::debug!(index_pos, positions, follows, %why, "DIAG: a step to capture was not ready");
        }
        let ready = template.filter(|_| caches_ready);
        // A shape with no graph yet is left to the idle recording, never made
        // inside a reply (FUTURE_WORK #357 (d)).
        let left_to_the_recording = ready.is_some()
            && !graph.declines(shape)
            && !graph.may_make_graph(shape, self.widths_recorded_ahead());
        let template = match ready {
            Some(t) if !graph.declines(shape) && !left_to_the_recording => t,
            ready => {
                let (out, caught) = self.forward_inner_body(
                    input,
                    index_pos,
                    kv_cache_store,
                    request_id,
                    None,
                    capture_layers,
                    skip_embedding,
                    all_positions,
                    None,
                    None,
                )?;
                graph.note_uncaptured(all_positions, shape, &out, began, ready.is_some());
                if not_ready {
                    graph.note_not_ready(shape, all_positions);
                }
                if left_to_the_recording {
                    graph.note_left_to_the_recording(shape);
                }
                return Ok((out, caught));
            }
        };
        // A tree's rows (#134): set on this thread, with their visibility on
        // the card and every layer's rope rows gathered, BEFORE the capture —
        // a pageable upload inside it is replayed from the host address
        // (gotcha #758), and memory one group makes and a later group reads
        // costs a remap at every launch (#295's 5.8 ms a step). The forward
        // keeps this scope and builds no mask (`RecordedStep::tree_staged`).
        let staged_tree = match &self.draft_tree {
            None => None,
            Some(tree) => {
                let (rows, seen) = tree
                    .rows_for(index_pos, positions)
                    .map_err(|e| SwarmError::Inference(format!("a tree of guesses: {e}")))?;
                let in_window = self
                    .sliding_window()
                    .and_then(|w| tree.rows_in_window(index_pos, positions, w));
                let scope = crate::inference::layers::RowPositions::for_tree_walked(
                    rows,
                    seen,
                    in_window,
                    self.flow_walk,
                );
                let tables: Vec<(&Tensor, &Tensor)> = self
                    .layers
                    .iter()
                    .filter_map(|layer| match layer {
                        LayerVariant::Dense(lw) => Some((&lw.cos, &lw.sin)),
                        LayerVariant::Qwen35Attn { weights, .. } => {
                            Some((&weights.cos, &weights.sin))
                        }
                        _ => None,
                    })
                    .collect();
                let mut staged =
                    crate::inference::layers::stage_tree_forward(&self.device, &tables)
                        .map_err(SwarmError::internal)?;
                if staged && self.flow_walk.is_none() && self.carries_recurrent_state() {
                    crate::inference::layers::stage_a_tree_check(positions, &self.device)
                        .map_err(SwarmError::internal)?;
                }
                // A flowing tree's recurrent layers: their row tables, the
                // walk's replay and their scratch, made here
                // (`stage_flowing_states`). A refusal — or a failure, which the
                // ordinary forward meets and reports itself — runs it the
                // ordinary way. The room for the rows it keeps is claimed here
                // too, outside the capture (`claim_room_for_forward`).
                if staged && self.flow_walk.is_some() && self.carries_recurrent_state() {
                    let kv_reserve = kv_cache_store
                        .reserved_positions(request_id)
                        .min(self.max_seq_len);
                    self.claim_room_for_forward(
                        kv_cache_store,
                        &cache_key,
                        request_id,
                        index_pos,
                        positions,
                        kv_reserve,
                        true,
                    )?;
                    let mut entry =
                        kv_cache_store.get_or_create_keyed(&cache_key, self.layers.len());
                    staged = matches!(
                        crate::inference::layers::stage_flowing_states(
                            &mut entry.ssm_states,
                            index_pos,
                            positions,
                            &self.device,
                        ),
                        Ok(true)
                    );
                }
                if !staged {
                    tracing::debug!(
                        index_pos,
                        positions,
                        "DIAG: a tree level was not staged: it runs uncaptured"
                    );
                    // Nothing to stage it with (`SWARMLLM_TREE_ROPE=per-call`), or
                    // a flowing level that would make something inside the
                    // capture: the ordinary way.
                    drop(scope);
                    let (out, caught) = self.forward_inner_body(
                        input,
                        index_pos,
                        kv_cache_store,
                        request_id,
                        None,
                        capture_layers,
                        skip_embedding,
                        all_positions,
                        None,
                        None,
                    )?;
                    graph.note_uncaptured(all_positions, shape, &out, began, false);
                    return Ok((out, caught));
                }
                Some(scope)
            }
        };
        // Everything that crosses from the host happens BEFORE the capture:
        // the input (a hidden state from the previous node arrives on the
        // processor), the tensor the result is copied into, and Gemma 4
        // E2B/E4B's per-layer rows, gathered on the processor from the step's
        // tokens (#295) and read by the graph from a card buffer made here, as
        // `input` is.
        let device = self.device.clone();
        // Token ids arrive as i64 from the host and as u32 from the card's own
        // argmax — the drafter feeds both into one conversation — and the
        // embedding casts i64 to u32. Inside the capture that cast is one more
        // kernel and allocation in the first group, so the graph changed shape
        // at every switch and was rebuilt (#233: 49 ↔ 50 kernels, three
        // launches in four). Made u32 here, every step records one graph.
        let input = if input.dtype() == candle_core::DType::I64
            && crate::inference::cuda_graph::cast_ids_before_capture()
        {
            input
                .to_dtype(candle_core::DType::U32)
                .map_err(SwarmError::internal)?
        } else {
            input.clone()
        };
        // A table kept in the machine's memory (#507) is read here, from the
        // ids as they arrived, its rows copied up outside the capture.
        let embedded_at_home = (!skip_embedding && self.token_table_at_home())
            .then(|| self.embed_tokens(&input))
            .transpose()?;
        let input = input.to_device(&device).map_err(SwarmError::internal)?;
        // Gemma 4 E2B/E4B's per-layer inputs, from the step's tokens: the rows
        // are gathered on the processor, so at least they are copied up here.
        let staged = match &self.per_layer_inputs {
            Some(p) if !skip_embedding && self.tok_embeddings.is_some() => {
                if per_layer_inputs_before_capture() {
                    let embedded = self.embed_tokens(&input)?;
                    let per_layer =
                        self.per_layer_inputs_for(&input, &embedded)?
                            .ok_or_else(|| {
                                SwarmError::Internal("per-layer inputs were not built".into())
                            })?;
                    Staged::Inputs(embedded, per_layer)
                } else {
                    Staged::Rows(
                        p.rows_on(&input, &device)
                            .map_err(|e| SwarmError::Internal(format!("per-layer rows: {e}")))?,
                    )
                }
            }
            _ => embedded_at_home.map_or(Staged::Nothing, Staged::Embedded),
        };
        let (dims, dtype) = template;
        let out = Tensor::zeros(dims, dtype, &device).map_err(SwarmError::internal)?;
        let boundaries = graph.boundaries(&device, positions, self.hidden_dim)?;
        // A model with a guess head or a block drafter copies the rows they
        // read out of every captured step, into memory made here, whether
        // this one asked or not: one graph either way (#425, #428).
        let kept_rows: Vec<(usize, Tensor)> = self
            .layers_every_captured_step_keeps()
            .into_iter()
            .map(|layer| {
                Tensor::zeros(
                    (1, positions, self.hidden_dim),
                    boundaries[0].dtype(),
                    &device,
                )
                .map(|t| (layer, t))
            })
            .collect::<candle_core::Result<_>>()
            .map_err(SwarmError::internal)?;
        let layer_start = self.layer_start;
        // A multi-position step catches the f16 mirror up before appending to
        // it; done inside the capture, a refusal leaves the mirror claiming
        // positions it never received (`LayerKv::catch_up_mirror`). A single
        // position leaves the mirror alone, so only a multi-position step asks.
        if positions > 1 {
            kv_cache_store.catch_up_mirrors(&self.kv_model_key, request_id);
        }
        let per_group = crate::inference::cuda_graph::group_layers();
        let num_layers = self.layers.len();
        let captured = graph.capture(&device, shape, began, |cutter| {
            // Every `per_group` layers: park the residual stream in memory
            // made outside the capture, launch what is recorded, and carry on
            // recording from the parked copy — so the card runs this group
            // while the next is recorded. The sum a layer leaves pending is
            // added into the parked memory here rather than fused into the
            // next norm (`Residual::write_into`).
            let mut crossed = 0usize;
            let mut at_layer_end = |layer_idx: usize, hidden: Residual| {
                let mut hidden = hidden;
                if let Some((_, kept)) = kept_rows
                    .iter()
                    .find(|(layer, _)| *layer == layer_start + layer_idx)
                {
                    let value = hidden.into_tensor().map_err(SwarmError::internal)?;
                    kept.slice_set(&value, 0, 0).map_err(SwarmError::internal)?;
                    hidden = Residual::Ready(value);
                }
                if !(layer_idx + 1).is_multiple_of(per_group) || layer_idx + 1 >= num_layers {
                    return Ok(hidden);
                }
                let parked = &boundaries[crossed % 2];
                crossed += 1;
                // The pending sum added straight into the parked state (one
                // launch where the sum and its copy were two).
                hidden.write_into(parked).map_err(SwarmError::internal)?;
                cutter.cut()?;
                Ok(Residual::Ready(parked.clone()))
            };
            let (step, _) = self.forward_inner_body(
                &input,
                index_pos,
                kv_cache_store,
                request_id,
                None,
                None,
                skip_embedding,
                all_positions,
                None,
                Some(RecordedStep {
                    at_layer_end: &mut at_layer_end,
                    prepared: staged.prepared(),
                    tree_staged: staged_tree.is_some(),
                }),
            )?;
            // The step's own output is graph memory, freed inside the graph
            // when `step` drops at the end of this closure; `out` was made
            // outside it and so outlives the launch.
            out.slice_set(&step, 0, 0).map_err(SwarmError::internal)
        });
        if captured.is_ok() {
            // A card probe's relaunch of the step just recorded, while every
            // buffer it read is still held here (`level_replay.md` Stage 0).
            #[cfg(all(test, feature = "candle-cuda"))]
            crate::inference::cuda_graph::relaunch_probe::after_capture(
                graph, &device, shape, &out,
            );
            let mut caught = HashMap::new();
            if let Some(capture) = capture_layers {
                for (layer, kept) in kept_rows {
                    if capture.layers.contains(&layer) {
                        caught.insert(layer, capture.kept_on(&kept, &self.device)?);
                    }
                }
            }
            return Ok((out, caught));
        }
        // A flowing level refused inside its capture: its shape, for the
        // refusals the TH↔AU link met and the card alone never did
        // (`q35_deltanet: CUDA_ERROR_INVALID_VALUE`, 2026-11-23).
        if staged_tree.is_some() && self.flow_walk.is_some() {
            if let Err(refused) = &captured {
                tracing::debug!(
                    index_pos,
                    positions,
                    walk = ?self.flow_walk,
                    tree_rows = self.draft_tree.as_ref().map(|t| t.len()),
                    flow = %kv_cache_store.a_flow_in_words(&cache_key, index_pos + positions),
                    kind = refused.kind,
                    detail = %refused.detail,
                    "DIAG: a flowing level's capture was refused"
                );
            }
        }
        // The ordinary way below sets the tree's scope itself.
        drop(staged_tree);
        // Refused: nothing the capture recorded will run, but the forward
        // still moved each layer's cache length on by one on the host. Put it
        // back, then take the step the ordinary way. `index_pos` is this
        // cache's own position (a far that skips rows runs from past only the
        // rows it ran, #510/#535): cut there, never translated again.
        kv_cache_store.truncate_request_to_local(&self.kv_model_key, request_id, index_pos)?;
        let began = graph.begin_step(&device, shape);
        let (out, caught) = self.forward_inner_body(
            &input,
            index_pos,
            kv_cache_store,
            request_id,
            None,
            capture_layers,
            skip_embedding,
            all_positions,
            None,
            None,
        )?;
        // Not a step of its own: the refused capture's time is in it.
        graph.note_uncaptured(all_positions, shape, &out, began, false);
        Ok((out, caught))
    }

    /// Head-Room Admission: refuse before claiming GPU memory we do not
    /// have, rather than letting `Tensor::cat` OOM part-way through a
    /// conversation.
    ///
    /// Only runs on the forwards that actually grow the cache — a
    /// conversation claims memory when it crosses a quantum boundary and at
    /// no other time — so the store walk below costs nothing on the
    /// per-token path. A tree that FLOWS through recurrent layers grows it
    /// on every forward (the rows the flow keeps,
    /// `SsmState::bytes_a_flowing_forward_may_add`), so each of those
    /// claims too.
    ///
    /// `ServiceUnavailable`, not `Validation`: the request is well-formed
    /// and THIS server cannot serve it right now. That is a 503, which is
    /// what lets a coordinator route it to a peer that can — the reason a
    /// swarm can refuse where vLLM has to preempt and recompute.
    ///
    /// Every memory this segment's caches live in is asked — the card's,
    /// and a card/processor split's machine memory too, each with its own
    /// layers' bytes (#262).
    ///
    /// `count_flowing_rows`: false where the rows a FLOWING forward keeps were
    /// claimed already — by `decode_step_with_graph` before a captured level's
    /// capture. The claim reads the card's free memory after a synchronize
    /// (`kv_budget::device_free_and_total_bytes`), and a synchronize inside a
    /// capture invalidates it: every captured flowing level was refused that
    /// way until the claim moved out (2026-11-23).
    #[allow(clippy::too_many_arguments)]
    fn claim_room_for_forward(
        &mut self,
        kv_cache_store: &KvCacheStore,
        cache_key: &str,
        request_id: &str,
        index_pos: usize,
        seq_len: usize,
        kv_reserve: usize,
        count_flowing_rows: bool,
    ) -> Result<(), SwarmError> {
        let total_seq = index_pos + seq_len;
        let mut claiming_once: Option<usize> = None;
        for home in self.kv_homes() {
            let (Some(load_time_budget), _) = self.kv_budget(home) else {
                continue;
            };
            // Positions this forward newly ALLOCATES — zero for almost every
            // decode step, and a whole prompt's worth on a prefill; the old
            // arithmetic, from `index_pos`, charged a reply at every quantum
            // boundary inside memory it already had.
            let claiming = *claiming_once.get_or_insert_with(|| {
                self.kv_positions_a_forward_adds(kv_cache_store, cache_key, kv_reserve, total_seq)
            });
            // The walk as the layers read it (`RowPositions::for_tree_walked`
            // hands them `flow_walk` and the tree), set together by
            // `with_draft_tree`.
            let walk = self
                .flow_walk
                .zip(self.draft_tree.as_ref())
                .map(|(row, tree)| crate::inference::layers::WalkAt {
                    row: row as usize,
                    base: tree.base(),
                });
            let flowing = match walk {
                Some(walk) if count_flowing_rows => {
                    kv_cache_store.bytes_a_flowing_forward_may_add(cache_key, seq_len, walk, home)
                }
                _ => 0,
            };
            if claiming > 0 || flowing > 0 {
                // What this forward's caches newly allocate here.
                let claim = self
                    .kv_bytes_a_forward_adds(
                        kv_cache_store,
                        cache_key,
                        index_pos,
                        seq_len,
                        claiming,
                        home,
                    )
                    .saturating_add(flowing);
                // A forward that allocates nothing here needs no room — a
                // windowed cache reaching the end of its buffer slides in
                // place — so it is never refused, nor its conversation cleared,
                // for memory other programs took since.
                if claim == 0 {
                    continue;
                }
                // The budget as the device can honour it at this moment — the
                // load-time figure capped by what the device actually has
                // left (`kv_budget_now`). Asked only here, at a growth
                // boundary, so the device query stays off the per-token path.
                let budget_now = || {
                    let occ = kv_cache_store.occupancy();
                    self.kv_budget_now(home, occ.allocated_in(home), occ.external_in(home))
                        .0
                        .unwrap_or(load_time_budget)
                };
                // A flowing level that newly allocates no position claims the
                // walk's checkpoint pair again, no growth boundary: it reuses
                // the budget a level of no smaller a claim read within the
                // lease (`KvCacheStore::leased_flow_budget`, 2026-11-25). A
                // lease never refuses — a claim it would refuse is weighed
                // against the device as it stands first.
                let leasable = claiming == 0 && super::kv_cache::flow_room_is_leased();
                let leased = if leasable {
                    kv_cache_store.leased_flow_budget(home, flowing)
                } else {
                    None
                };
                let mut fresh = leased.is_none();
                let mut budget = match leased {
                    Some(budget) => budget,
                    None => budget_now(),
                };
                // Live caches PLUS the prefix cache's snapshots: the same
                // device memory, and charged nowhere until gotcha #440 —
                // and evictable, which `claim_room` does before refusing.
                // The room a guess head's copy on the card holds (#481 (3c)) is
                // this reply's before a saved prompt goes for it, and after
                // conversations that are over: `claim_room` frees both, and
                // would take the prompts while the copy stood.
                if self.guess_copy_lent_in(home) > 0
                    && kv_cache_store.short_of_room(home, budget, claim)
                {
                    kv_cache_store.release_finished_conversations(
                        super::kv_cache::FINISHED_CONVERSATION_AFTER,
                        request_id,
                    );
                    if kv_cache_store.short_of_room(home, budget, claim)
                        && self.give_back_the_guess_copy().is_some()
                    {
                        budget = budget_now();
                        fresh = true;
                    }
                }
                let mut claimed = kv_cache_store.claim_room(home, budget, claim, request_id);
                if claimed.is_err() && !fresh {
                    budget = budget_now();
                    fresh = true;
                    claimed = kv_cache_store.claim_room(home, budget, claim, request_id);
                }
                if leasable && fresh && claimed.is_ok() {
                    kv_cache_store.lease_flow_budget(home, flowing, budget);
                }
                // A reply growing past what its admission reserved takes back
                // the room a sibling drafter lends (#541 (c)) before it is
                // refused — and before the refusal below clears its cache. The
                // admission reserves a reply's first quantum only, so a long
                // reply claims the rest here, mid-reply; the sibling's guesses
                // stop with it (`sibling_drafter_mut` answers none).
                if claimed.is_err() && self.room_a_guesser_lends_in(home) > 0 {
                    let given_back = self.give_back_the_lent_room().unwrap_or(0);
                    tracing::info!(
                        request_id,
                        total_seq,
                        given_back_mb = given_back >> 20,
                        "the small model that guesses gave its room back to a reply that grew past it; \
                         claiming again (#541 (c))"
                    );
                    let occ = kv_cache_store.occupancy();
                    budget = self
                        .kv_budget_now(home, occ.allocated_in(home), occ.external_in(home))
                        .0
                        .unwrap_or(load_time_budget.saturating_add(given_back));
                    claimed = kv_cache_store.claim_room(home, budget, claim, request_id);
                }
                if let Err(refused) = claimed {
                    let in_use = refused.in_use_bytes;
                    // Whether OTHER conversations hold the room this one needs
                    // — read before `clear_request` below takes this request's
                    // own entry away. The two causes need opposite advice
                    // (`docs/FUTURE_WORK.md` #122): an over-long conversation
                    // is helped by a shorter one, one that met other live
                    // chats only by waiting.
                    let own = kv_cache_store.allocated_bytes_of(cache_key, home);
                    let others = refused.live_bytes.saturating_sub(own);
                    let wanted = own.saturating_add(claim);
                    let busy = others > 0 && wanted <= budget;
                    // Decomposed, because the total is store-wide and reads as
                    // if it were this request's. `entries > 1` says outright
                    // that it is not — the absence of that is what left ~1 GB
                    // recorded as an unexplained wander (FUTURE_WORK item 11).
                    tracing::warn!(
                        request_id,
                        total_seq,
                        claiming_positions = claiming,
                        claim_mb = claim / (1024 * 1024),
                        flowing_rows_mb = flowing / (1024 * 1024),
                        in_use_mb = in_use / (1024 * 1024),
                        live_caches_mb = refused.live_bytes / (1024 * 1024),
                        snapshots_mb = refused.external_bytes / (1024 * 1024),
                        live_entries = refused.entries,
                        budget_mb = budget / (1024 * 1024),
                        graphs_reserved_mb =
                            crate::inference::cuda_graph::graph_memory_reserved_mb(&self.device),
                        memory = ?home,
                        "DIAG: refusing to grow the KV cache past this worker's budget"
                    );
                    // Give back what THIS request already took.
                    //
                    // A long prompt is prefilled in chunks and claims a quantum
                    // whenever it crosses one, so a request refused here has
                    // usually allocated several already. Leaving them behind
                    // makes a refusal a RATCHET: the request fails, its cache
                    // survives until the session expires ten minutes later, and
                    // the next attempt starts from a higher `in_use`. Measured
                    // on this node 2026-08-25 — refusals at 1152, then 2304,
                    // then 3456 MB against a 1166 MB budget, in exact
                    // one-quantum steps, until the card was at 97% and decode
                    // had fallen from 29 tok/s to 1.0 (gotcha #387).
                    //
                    // Freeing here is safe because the request is over: we are
                    // returning an error, no later forward will reuse this
                    // cache, and a retry rebuilds it from the prompt.
                    //
                    // Except a FLOWING forward's: that refusal ends the tree, not
                    // the reply. The coordinator finishes it in tree rounds from
                    // the tree's start (`dsd_flow::rounds_may_finish`,
                    // `rounds_take_over`), which allocate nothing here — so the
                    // conversation stays as the flow found it (nothing of this
                    // forward was claimed). Cleared, the take-over's first check
                    // was answered "no longer holds the conversation" and a 9B
                    // reply TH↔AU failed outright (2026-11-22). A reply that ends
                    // anyway is released at its end (`router::release_request_on_peers`).
                    // Prior art: llama.cpp's server sizes a draft to the room its
                    // slot has left (`get_n_draft_max`) and with none decodes on
                    // unspeculated, the slot kept.
                    if self.flow_walk.is_none() {
                        kv_cache_store.clear_request(&self.kv_model_key, request_id);
                    }
                    // This node's own budget refused it, which is a different
                    // fact from "this server cannot serve" — see
                    // `SwarmError::LocalMemoryUnavailable`. The router re-plans
                    // it, and the re-plan is barred from handing this node the
                    // whole model again; a request that has already streamed is
                    // excluded by `should_retry_after`, so a refusal mid-reply
                    // still ends the reply rather than restarting it.
                    let mb = |b: u64| b / (1024 * 1024);
                    return Err(SwarmError::LocalMemoryUnavailable(if busy {
                        format!(
                            "{} right now: other conversations on this node are using {} MB of \
                             the {} MB budget. It fits once they finish, so try again in a \
                             moment; a shorter conversation will not help.",
                            crate::error::NO_ROOM_TO_CONTINUE,
                            mb(others),
                            mb(budget),
                        )
                    } else {
                        // What the step asked rides along: a peer's refusal
                        // reaches its coordinator only as these words, and
                        // without the claim a far end refused at every flow
                        // width read the same as one refused by its rows (#530).
                        format!(
                            "{} ({} MB of KV cache already in use, budget {} MB, this step \
                             asked {} MB more). Shorter conversations still work; free memory \
                             on this node (close other programs, or raise its memory budget) \
                             to raise this.",
                            crate::error::NO_ROOM_TO_CONTINUE,
                            mb(in_use),
                            mb(budget),
                            mb(claim).max(1),
                        )
                    }));
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_inner_body(
        &mut self,
        input: &Tensor,
        index_pos: usize,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
        lora_adapter: Option<&LoraAdapter>,
        capture_layers: Option<Capture<'_>>,
        skip_embedding: bool,
        all_positions: bool,
        skip_mask: Option<SkipLayers<'_>>,
        mut recording: Option<RecordedStep<'_>>,
    ) -> Result<(Tensor, HashMap<usize, Tensor>), SwarmError> {
        let _rows = crate::inference::residual_norm::q8_rows::unread_while(
            self.layers
                .first()
                .is_some_and(LayerVariant::multiplies_turned_weights),
        );
        // Skip the clock_gettime syscall when DEBUG tracing is off — fires per
        // token per layer-forward, and the elapsed time is consumed only by
        // the debug! at the end of this fn.
        // **Each diagnostic flag must be sufficient on its own.** This has now
        // caught out two of them the same way: the block below is what prints
        // them, and it is reached only if this clock was started, so a flag
        // missing from this condition is a flag that silently prints nothing at
        // the default log level — which is how anyone reaching for it would
        // first try it. `SWARMLLM_PROFILE=1` was the first (it gated only the
        // dump); `SWARMLLM_COUNT_KERNELS=1` was the second, found 2026-09-22
        // while measuring a fusion with it. **Add the flag here as well as at
        // its dump.**
        let forward_start = (tracing::enabled!(tracing::Level::DEBUG)
            || crate::inference::prof::enabled()
            || crate::inference::prof::counting_kernels())
        .then(std::time::Instant::now);
        // Build the cache key once — reused for the measure, the guard, take
        // and writeback (zero alloc on hot path).
        let cache_key = KvCacheStore::cache_key(&self.kv_model_key, request_id);
        // What the first allocation of each layer's cache should cover: the
        // admitted prompt plus its reply reserve, recorded by the worker in
        // `ensure_room_for_prompt`; 0 — a cache built before the worker saw
        // the prompt — means one quantum, grown from there as before.
        let kv_reserve = kv_cache_store
            .reserved_positions(request_id)
            .min(self.max_seq_len);
        // What the card takes for a prompt forward of a split copying its
        // weights there sizes the next one (#138 (1e)); read before the
        // profile's report below resets the pool's high-water mark.
        let prompt_measure = self.begin_prompt_measure(
            kv_cache_store,
            &cache_key,
            kv_reserve,
            input.dim(1).unwrap_or(1),
            index_pos,
        );
        // Use component presence rather than layer indices for shard-aware is_first/is_last
        let is_first = self.tok_embeddings.is_some();
        let is_last = self.output.is_some();

        // The ids as they arrived: a table kept in the machine's memory
        // (#507) is read from these, never from a copy on the card.
        let arrived = input;
        // Move input to model's device if needed (e.g. CPU → CUDA)
        let input = input
            .to_device(&self.device)
            .map_err(|e| SwarmError::Internal(format!("Device transfer failed: {e}")))?;

        let word_ids = (is_first && !skip_embedding)
            .then(|| self.tokens_for_word_groups(arrived))
            .transpose()?
            .flatten();

        // Determine the hidden state to start from, and — for Gemma 4 E2B/E4B —
        // every layer's per-layer input, built from the same tokens.
        let (layer_in, per_layer_inputs) = if is_first && !skip_embedding {
            // First segment: input is token IDs → apply embedding
            crate::inference::prof::timed!(crate::inference::prof::Stage::Embedding, {
                match recording.as_ref().map(|r| &r.prepared) {
                    Some(Prepared::Inputs {
                        embedded,
                        per_layer,
                    }) => (Tensor::clone(embedded), Some(Tensor::clone(per_layer))),
                    Some(Prepared::Embedded(embedded)) => (Tensor::clone(embedded), None),
                    Some(Prepared::PerLayerRows(rows)) => {
                        let embedded = self.embed_tokens(&input)?;
                        let per_layer = self.per_layer_inputs_from_rows(rows, &embedded)?;
                        (embedded, per_layer)
                    }
                    Some(Prepared::Nothing) | None => {
                        let embedded = self.embed_tokens(if self.token_table_at_home() {
                            arrived
                        } else {
                            &input
                        })?;
                        let per_layer = self.per_layer_inputs_for(&input, &embedded)?;
                        (embedded, per_layer)
                    }
                }
            })
        } else {
            // Non-first segment or pre-embedded: input is already hidden states,
            // or a prompt's with its pictures, whose per-layer inputs are made.
            // Kept: a forward that ran out of card memory runs again on them.
            let made = self.per_layer_inputs_made.clone();
            if made.is_none() {
                self.refuse_hidden_states_without_their_tokens()?;
            }
            (input, made)
        };

        // Get seq_len for mask
        let seq_len = layer_in.dim(1).map_err(SwarmError::internal)?;

        // Pre-flight check: reject sequences that exceed the model's context window
        // to avoid cryptic tensor dimension errors in attention.
        let total_seq = index_pos + seq_len;
        if total_seq > self.max_seq_len {
            // A single position arriving after the conversation has already
            // started is a DECODE step: the server accepted this request and
            // generated until it reached the wall, so the length is the
            // model's doing and not the caller's. That is a reply finished for
            // length, and the coordinator's loop turns it into exactly that —
            // it is only an error here because a forward has no way to end a
            // generation. Reporting it as a 400 blamed the caller for the
            // server's own output and, on the non-streaming surface, discarded
            // the whole reply to do it (`docs/FUTURE_WORK.md` #85).
            //
            // Everything else reaching this line IS a prompt too long to
            // start — prefill, or a chunk of one — and keeps the 400 and the
            // wording below, which is correct there.
            if window_overflow_is_a_finished_reply(seq_len, index_pos) {
                return Err(SwarmError::ContextWindowReached {
                    used: total_seq,
                    window: self.max_seq_len,
                });
            }
            // Name the setting. "Reduce your prompt" is not an action the
            // caller can always take — an agentic client's prompt is its tool
            // schema, sent before the user has typed anything — and it points
            // away from the one thing that does fix it. The wording is wire
            // format: a coordinator reads the numbers back to tell this node's
            // limit from the model's (`error::served_context_refusal`).
            return Err(crate::error::longer_than_served(
                total_seq,
                self.max_seq_len,
            ));
        }

        let tree_staged = recording.as_ref().is_some_and(|r| r.tree_staged);
        // A captured flowing level's rows were claimed before its capture
        // (`decode_step_with_graph`): the claim synchronizes the stream.
        self.claim_room_for_forward(
            kv_cache_store,
            &cache_key,
            request_id,
            index_pos,
            seq_len,
            kv_reserve,
            !tree_staged,
        )?;

        let num_layers = self.layers.len();
        // How many times a cache grew by concatenation during THIS forward —
        // the number a reserved prompt pass must leave at zero (FUTURE_WORK
        // #32). Process-wide, so only meaningful on a worker serving one
        // request, which is what a mechanism check runs.
        let growth_before = super::kv_cache::kv_growth_steps();
        let slides_before = super::kv_cache::kv_slides();
        let moves_before = super::kv_cache::kv_caches_moved();

        // Get or create the per-request cache entry, extract the layer caches,
        // then drop the DashMap guard before running the (potentially slow) forward pass.
        // Use mem::take instead of clone to avoid copying the KV cache Vec.
        let (mut layer_kv_caches, mut layer_ssm_states): (
            Vec<Option<LayerKv>>,
            Vec<Option<SsmState>>,
        ) = {
            let mut entry = kv_cache_store.get_or_create_keyed(&cache_key, num_layers);
            if !entry.holds_every_layer(num_layers) {
                return Err(conversation_lost(request_id));
            }
            (
                std::mem::take(&mut entry.layers),
                std::mem::take(&mut entry.ssm_states),
            )
        };
        // A failure before the first layer has written nothing: the caches go
        // back exactly as they were taken, so the conversation survives it.
        let untouched = |layers: Vec<Option<LayerKv>>, states: Vec<Option<SsmState>>| {
            let mut entry = kv_cache_store.get_or_create_keyed(&cache_key, num_layers);
            entry.layers = layers;
            entry.ssm_states = states;
        };

        // Detect pre-populated prefix cache entries (KV already present from prefix
        // cache restoration). If so, build an offset causal mask that allows the
        // suffix query tokens to attend to all prefix KV positions.
        //
        // R108: scan for the first attention layer's cache rather than just
        // `.first()`. Qwen3.5 hybrid models interleave SSM layers (no KV
        // cache → `None`) with attention layers (every 4th); a segment
        // beginning with SSM layers used to read `None` here and fall
        // through to `kv_offset = 0`, leaving subsequent attention layers
        // with a square `(seq_len × seq_len)` mask instead of the offset
        // mask required for the populated KV.
        // A segment with no attention layer at all stands where its recurrent
        // states do (`positions_without_attention`, gotcha #1161).
        let kv_offset = layer_kv_caches
            .iter()
            .find_map(|c| c.as_ref())
            .map(|c| c.current_seq_len())
            .or_else(|| super::kv_cache::positions_without_attention(&layer_ssm_states))
            .unwrap_or(0);

        // The pictures in this forward whose rows attend both ways (#115
        // (2b)). Their masks are not causal, so they are always built and
        // every attention call reads them: the card's flash kernel takes
        // causality as a flag and would read none. The guard is set on the
        // thread that runs the layers, which `run_attention` asks.
        let spans_here = match self.spans_in_forward(kv_offset, seq_len) {
            Ok(spans) => spans,
            Err(e) => {
                untouched(layer_kv_caches, layer_ssm_states);
                return Err(e);
            }
        };
        // A tree of guesses (#134): each row at its tree position, reading the
        // context and its own ancestors through the mask. A shape that does not
        // match the cache is refused with the caches put back as they were.
        let tree_rows = match self.draft_tree.as_ref() {
            None => None,
            Some(tree) => match tree.rows_for(kv_offset, seq_len) {
                Ok((positions, seen)) => {
                    let in_window = self
                        .sliding_window()
                        .and_then(|w| tree.rows_in_window(kv_offset, seq_len, w));
                    Some((positions, seen, in_window))
                }
                Err(e) => {
                    untouched(layer_kv_caches, layer_ssm_states);
                    return Err(SwarmError::Inference(format!("a tree of guesses: {e}")));
                }
            },
        };
        let _reads_the_mask = (!spans_here.is_empty() || tree_rows.is_some())
            .then(|| crate::inference::attn_kernel::ForceStandardAttnGuard::new(true));
        // A captured level of a tree: its scope is set and staged already
        // (`decode_step_with_graph`), the same rows as these.
        if tree_staged {
            let staged = crate::inference::layers::tree_scope_now().map(|s| s.positions);
            if staged.as_ref() != tree_rows.as_ref().map(|(positions, ..)| positions) {
                untouched(layer_kv_caches, layer_ssm_states);
                return Err(SwarmError::Internal(
                    "a captured tree's staged rows are not the forward's".into(),
                ));
            }
        }

        // `mut` because a hybrid segment moves it across the device boundary
        // with the activation — see the transition at the head of the loop.
        let masks = if tree_staged {
            // The card's tree attention reads the staged bits on every layer
            // (`tree_steps_may_be_captured`); a call it declined fails loudly
            // (`layers::standard_attention`), never runs unmasked.
            Ok(ForwardMasks::default())
        } else if let Some((_, seen, in_window)) = &tree_rows {
            let made = |seen: &crate::inference::draft_tree::RowVisibility| {
                Tensor::from_slice(&seen.mask(), (seen.rows(), seen.kv_len), &self.device)
            };
            made(seen).and_then(|causal| {
                Ok(ForwardMasks {
                    causal: Some(causal),
                    windowed: in_window.as_ref().map(|w| made(&w.seen)).transpose()?,
                })
            })
        } else if self.mask_is_read() || !spans_here.is_empty() {
            self.attention_masks(seq_len, kv_offset, &spans_here)
        } else {
            Ok(ForwardMasks::default())
        };
        let mut masks = match masks {
            Ok(masks) => masks,
            Err(e) => {
                untouched(layer_kv_caches, layer_ssm_states);
                return Err(SwarmError::internal(e));
            }
        };
        // Set here, on the thread that runs the layers, like the guard above.
        let _row_positions =
            tree_rows
                .filter(|_| !tree_staged)
                .map(|(positions, seen, in_window)| {
                    crate::inference::layers::RowPositions::for_tree_walked(
                        positions,
                        seen,
                        in_window,
                        self.flow_walk,
                    )
                });

        let max_seq_len = self.max_seq_len;
        let mut captured: HashMap<usize, Tensor> = HashMap::new();

        // The residual stream, carried between norm points so each layer's
        // closing add can be fused into the next norm (`inference::residual_norm`).
        let mut hidden = Residual::Ready(layer_in);
        // What Inkling 2's runs hand on beside it.
        let mut carried = crate::inference::layers::inkling2::Carried::default();

        // Run through our layers. A step that fails part-way comes back
        // through ONE place, which puts the caches back (below).
        let layers_run = (|| -> Result<Residual, SwarmError> {
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                let abs_layer = self.layer_start + layer_idx;
                // A client that has gone away must not keep a processor pegged
                // for the rest of a prompt pass it will never read (gotcha #441):
                // a 14k-token prompt on a CPU node is minutes of work in ONE
                // forward, and the per-token cancel check lives in the decode
                // loop, after it. One map probe per layer is nothing beside a
                // layer.
                if layer_idx > 0 && kv_cache_store.request_cancelled(request_id) {
                    return Err(SwarmError::Inference(
                        super::kv_cache::CANCELLED_MID_FORWARD.to_string(),
                    ));
                }
                // And how far it has got, for a worker reading a long prompt
                // to say so while it reads, chunk after chunk (#430). A prompt
                // pass only; nothing is told where nobody listens.
                if layer_idx > 0 {
                    kv_cache_store.note_prompt_progress(
                        request_id,
                        super::kv_cache::PassProgress {
                            index_pos,
                            positions: seq_len,
                            layers_done: layer_idx,
                            layers: self.layers.len(),
                        },
                    );
                }
                let lora_param = lora_adapter.map(|a| (a, abs_layer));

                // SWIFT skip: identity pass-through, no attention, no MLP, no KV write.
                // Never a layer another reads its keys from (`lends_its_kv`).
                // Where a bridge stands in for the run, it is added as the run ends.
                if let Some(skip) = skip_mask {
                    if skip.mask.get(abs_layer).copied().unwrap_or(false)
                        && !self.lends_its_kv(layer_idx)
                    {
                        if let Some(bridge) = skip.bridge.filter(|b| b.run_end() == abs_layer + 1) {
                            let h = hidden.into_tensor().map_err(SwarmError::internal)?;
                            hidden =
                                Residual::Ready(bridge.apply(&h).map_err(SwarmError::internal)?);
                        }
                        continue;
                    }
                }

                // Hybrid placement: bring the activation, and the mask that goes
                // with it, to this layer's device.
                //
                // `layer_devices` is EMPTY unless the segment is actually split, so
                // a model on one device pays a single `get` returning `None` per
                // layer and nothing else — this is the decode hot path.
                //
                // The processor holds ONE contiguous run of layers
                // (`hybrid::processor_run`), so this fires at most twice per
                // forward — into the run and, for a whole model whose run sits
                // in the middle, back out of it: a copy of the hidden state (a
                // few KB while decoding, a few MB during prefill) and of the
                // mask each time. That is the whole per-token cost of hybrid
                // placement, and it is why the run has to stay contiguous. A
                // card guess skips the run (`skip_mask` above), so it never
                // crosses.
                // A processor layer of a prompt chunk runs whole on the card
                // (#138 (1c)), so the activation and its mask go there instead.
                let card_layer = self
                    .layer_devices
                    .get(layer_idx)
                    .filter(|d| d.is_cpu())
                    .and_then(|_| layer.card_for_a_prompt(seq_len, lora_param.is_some()));
                if let Some(target) = card_layer.or(self.layer_devices.get(layer_idx)) {
                    if !hidden.device().same_device(target) {
                        // A pending residual sum is taken on the device it was
                        // produced on, then moved — a fused add+norm cannot span
                        // two devices.
                        let moved = hidden
                            .into_tensor()
                            .and_then(|t| t.to_device(target))
                            .map_err(|e| {
                                SwarmError::Internal(format!(
                                    "layer {abs_layer} activation to device: {e}"
                                ))
                            })?;
                        hidden = Residual::Ready(moved);
                        masks = masks.to_device(target).map_err(|e| {
                            SwarmError::Internal(format!("layer {abs_layer} mask to device: {e}"))
                        })?;
                    }
                }

                // Time per-layer only when TRACE is enabled — at default log
                // level the syscall and Instant allocation are pure overhead
                // on the per-token decode hot path (28 syscalls/token on a
                // 28-layer model). Compute once outside the match so the
                // .elapsed() call below has something to measure.
                let layer_start_time = if tracing::enabled!(tracing::Level::TRACE) {
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                match layer {
                    LayerVariant::Dense(lw) => {
                        let input = per_layer_input(per_layer_inputs.as_ref(), abs_layer)?;
                        // A shared-KV layer reads its source layer's cache,
                        // written earlier in this same forward.
                        let cache = &mut layer_kv_caches[lw.kv_slot(layer_idx)];
                        hidden = match card_layer {
                            None => dense_layer(
                                lw,
                                None,
                                hidden,
                                masks.for_layer(lw),
                                index_pos,
                                cache,
                                max_seq_len,
                                kv_reserve,
                                lora_param,
                                input.as_ref(),
                            )?,
                            Some(card) => {
                                let (h, m) = dense_layer_on_the_card(
                                    lw,
                                    card,
                                    hidden,
                                    std::mem::take(&mut masks),
                                    index_pos,
                                    seq_len,
                                    cache,
                                    max_seq_len,
                                    kv_reserve,
                                    input.as_ref(),
                                )?;
                                masks = m;
                                h
                            }
                        };
                    }
                    LayerVariant::DeepSeek {
                        attention,
                        ffn,
                        attention_norm,
                        ffn_norm,
                    } => {
                        let (residual, x) = hidden
                            .add_norm(attention_norm)
                            .map_err(|e| SwarmError::Internal(format!("ds_attn_norm: {e}")))?;
                        let attn = attention
                            .forward_mla(
                                &x,
                                masks.causal.as_ref(),
                                index_pos,
                                &mut layer_kv_caches[layer_idx],
                                max_seq_len,
                                kv_reserve,
                            )
                            .map_err(|e| SwarmError::Internal(format!("mla: {e}")))?;
                        let (residual, normed) = Residual::pending(attn, residual)
                            .add_norm(ffn_norm)
                            .map_err(|e| SwarmError::Internal(format!("ds_ffn_norm: {e}")))?;
                        let ffn_out = ffn
                            .forward(&normed, &residual, None)
                            .map_err(|e| SwarmError::Internal(format!("ds_ffn: {e}")))?;
                        hidden = Residual::pending(ffn_out, residual);
                    }
                    LayerVariant::ShortConv(w) => {
                        let out = (|| {
                            let (residual, x) = hidden.add_norm(&w.attention_norm)?;
                            let normed = |out: Tensor, half: usize| match &w.after {
                                Some(norms) => norms[half].forward(&out),
                                None => Ok(out),
                            };
                            let mixed =
                                w.forward(&x, &mut layer_ssm_states[layer_idx], index_pos)?;
                            let mixed = normed(mixed, 0)?;
                            let (residual, x) =
                                Residual::pending(mixed, residual).add_norm(&w.ffn_norm)?;
                            let out = normed(w.ffn.forward(&x, &residual, None)?, 1)?;
                            Ok::<_, candle_core::Error>(Residual::pending(out, residual))
                        })();
                        hidden = out.map_err(|e| {
                            SwarmError::Internal(format!("short convolution {abs_layer}: {e}"))
                        })?;
                    }
                    LayerVariant::Qwen35Attn { .. } | LayerVariant::Qwen35Ssm { .. } => {
                        let step = Qwen35Step {
                            index_pos,
                            max_seq_len,
                            kv_reserve,
                            word_ids: word_ids.as_deref(),
                            cache_home: None,
                        };
                        let cache = &mut layer_kv_caches[layer_idx];
                        let state = &mut layer_ssm_states[layer_idx];
                        let mut keep = |x: &Tensor| {
                            self.keep_what_attention_reads(
                                layer_idx,
                                x,
                                capture_layers,
                                &mut captured,
                            )
                        };
                        hidden = match card_layer {
                            None => qwen35_layer(
                                layer,
                                hidden,
                                masks.causal.as_ref(),
                                &step,
                                cache,
                                state,
                                &mut keep,
                            )?,
                            Some(card) => {
                                let (h, m) = qwen35_layer_on_the_card(
                                    layer,
                                    card,
                                    hidden,
                                    std::mem::take(&mut masks),
                                    seq_len,
                                    &step,
                                    cache,
                                    state,
                                    &mut keep,
                                )?;
                                masks = m;
                                h
                            }
                        };
                    }
                    LayerVariant::Inkling2(run) => {
                        let step = crate::inference::layers::inkling2::Step {
                            index_pos,
                            max_seq_len,
                            kv_reserve,
                        };
                        let out = hidden
                            .into_tensor()
                            .and_then(|h| {
                                run.forward(
                                    &h,
                                    &mut carried,
                                    &mut layer_kv_caches[layer_idx],
                                    &mut layer_ssm_states[layer_idx],
                                    step,
                                )
                            })
                            .map_err(|e| {
                                SwarmError::Internal(format!("inkling run {layer_idx}: {e}"))
                            })?;
                        hidden = Residual::Ready(out);
                    }
                }
                if let Some(start) = layer_start_time {
                    tracing::trace!(
                        layer = abs_layer,
                        layer_ms = start.elapsed().as_millis() as u64,
                        "DIAG: layer forward complete"
                    );
                }

                // Capture hidden state if requested (zero overhead when not capturing)
                if let Some(capture) = capture_layers {
                    if self.keeps_a_layers_output(capture, abs_layer) {
                        // A captured layer needs the value itself, so its closing
                        // add is taken here rather than fused forward.
                        let taken = hidden.into_tensor().map_err(SwarmError::internal)?;
                        let mut kept = capture.kept_on(&taken, &self.device)?;
                        // Of Inkling 2's last pass a guesser reads what the head does: the
                        // mix of every stream through the output norm (llama.cpp
                        // `inkling2.cpp`, `t_layer_inp[n_layer]`).
                        let ends = matches!(layer, LayerVariant::Inkling2(_))
                            && layer_idx + 1 == num_layers;
                        if let Some(norm) = self.norm.as_ref().filter(|_| ends) {
                            kept = norm.forward(&kept).map_err(SwarmError::internal)?;
                        }
                        captured.insert(abs_layer, kept);
                        hidden = Residual::Ready(taken);
                    }
                }
                if let Some(recording) = recording.as_mut() {
                    hidden = (recording.at_layer_end)(layer_idx, hidden)?;
                }
            }
            // Inside the closure: on a card/processor split this is a copy the
            // card can refuse, after every layer has written its cache. Outside
            // it, a refusal dropped the taken-out lists and emptied the entry
            // (the batched path's `stepped` closure already did this).
            self.output_on_primary_device(hidden)
        })();
        let hidden = match layers_run {
            Ok(hidden) => hidden,
            Err(e) => {
                // The caches go back cut to where this step began — the one
                // error arm both forwards share.
                if let Err(lost) = put_back_where_the_step_began(
                    kv_cache_store,
                    &cache_key,
                    num_layers,
                    layer_kv_caches,
                    layer_ssm_states,
                    kv_offset,
                    index_pos,
                ) {
                    return Err(SwarmError::Internal(format!(
                        "{e}; the recurrent state was not put back: {lost}"
                    )));
                }
                return Err(e);
            }
        };

        // Write the updated KV-caches and SSM states back to the store.
        {
            let mut entry = kv_cache_store.get_or_create_keyed(&cache_key, num_layers);
            entry.layers = layer_kv_caches;
            entry.ssm_states = layer_ssm_states;
            entry.last_accessed = std::time::Instant::now();
        }
        // A prompt chunk is where a reservation earns its keep — every chunk,
        // not only the first: without a reservation the first chunk fits its
        // quantum and the growth lands on the ones after it. A decode step
        // grows at most once per quantum and is not worth a line.
        // Windowed caches that slid instead of growing (FUTURE_WORK #281) —
        // the one thing a decode step reports here, once per ~512 steps.
        let slid = super::kv_cache::kv_slides().saturating_sub(slides_before);
        // Held caches that followed their layers to another device (a worker
        // re-placed under a standing conversation) — as rare as a slide.
        let moved = super::kv_cache::kv_caches_moved().saturating_sub(moves_before);
        if seq_len > 1 || slid > 0 || moved > 0 {
            let grew = super::kv_cache::kv_growth_steps().saturating_sub(growth_before);
            tracing::debug!(
                request_id,
                chunk_positions = seq_len,
                index_pos,
                reserved_positions = kv_reserve,
                growth_steps = grew,
                windowed_slides = slid,
                caches_moved = moved,
                "DIAG: KV cache growth during a prompt chunk"
            );
        }

        let result = if is_last {
            // Last segment: apply final norm, extract last token, project to logits
            let norm = self
                .norm
                .as_ref()
                .ok_or_else(|| SwarmError::Internal("Missing final norm".into()))?;

            crate::inference::prof::timed!(crate::inference::prof::Stage::OutputHead, {
                // The last layer's closing add, fused into the final norm.
                let x = norm
                    .read_for_the_head(hidden)
                    .map_err(|e| SwarmError::Internal(format!("final_norm: {e}")))?;
                let x = if all_positions {
                    x
                } else {
                    x.i((.., seq_len - 1, ..))
                        .map_err(|e| SwarmError::Internal(format!("last_token_select: {e}")))?
                };
                self.logits_from(&x)
            })
        } else {
            // Intermediate segment: return hidden states for next segment —
            // a plain tensor of its own, since this is what gets serialised
            // for the next node.
            hidden.into_tensor().map_err(SwarmError::internal)
        };

        if result.is_ok() {
            self.end_prompt_measure(
                prompt_measure,
                kv_cache_store,
                &cache_key,
                seq_len,
                index_pos,
            );
        }
        if let Some(start) = forward_start {
            let forward_ms = start.elapsed().as_millis() as u64;
            tracing::debug!(
                request_id,
                index_pos,
                seq_len,
                num_layers,
                is_first,
                is_last,
                kv_offset,
                forward_ms,
                "DIAG: SplitModel forward pass complete"
            );
            if crate::inference::prof::enabled() {
                crate::inference::prof::dump_and_reset(
                    &format!("seq_len={seq_len} index_pos={index_pos} layers={num_layers}"),
                    start.elapsed().as_secs_f64() * 1000.0,
                    self.card(),
                );
            }
            crate::inference::prof::dump_kernel_launches(seq_len, index_pos, num_layers);
        }

        result.map(|t| (t, captured))
    }

    /// Forward pass for multimodal (vision + text) inference.
    ///
    /// On the first segment with `vision_embeddings`, the input is the prompt's
    /// ids with one `vision::IMAGE_TOKEN_ID` (-1) per image
    /// (`vision::encode_prompt_with_images`); each is replaced by that image's
    /// rows (`vision::splice_image_rows` — the text scaled as this model
    /// scales a token's embedding, the image rows not), and the merged hidden
    /// states run through the layers. A prompt with no marker is refused.
    ///
    /// `vision_embeddings`: `(rows, hidden_dim)`, and how many are each picture's.
    ///
    /// A model whose layers read per-layer inputs (Gemma 4 E2B/E4B) builds them
    /// from the prompt's tokens; at a picture's rows they are token 0's, the
    /// padding (llama.cpp's `build_inp_per_layer`).
    pub fn forward_multimodal(
        &mut self,
        input: &Tensor,
        index_pos: usize,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
        vision_embeddings: Option<(&Tensor, &crate::inference::vision::RowsOfEach)>,
    ) -> Result<Tensor, SwarmError> {
        let is_first = self.tok_embeddings.is_some();

        match (is_first, vision_embeddings) {
            (true, Some((vision_emb, each))) => {
                let token_ids: Vec<i64> = input
                    .flatten_all()
                    .and_then(|t| t.to_vec1())
                    .map_err(|e| SwarmError::Internal(format!("image prompt ids: {e}")))?;
                let merged = {
                    let device = &self.device;
                    // The text goes through `embed_tokens`, the lookup every
                    // forward uses: the table is f16 and a processor's norms
                    // read only f32. A lookup of its own here failed every
                    // picture on a processor with `attn_norm: unsupported
                    // dtype for rmsnorm F16` — gotcha #241's batch failure
                    // again (2026-10-19, #901).
                    crate::inference::vision::splice_image_rows(
                        &token_ids,
                        vision_emb,
                        each,
                        |run| {
                            let ids = Tensor::new(run, device)
                                .and_then(|t| t.reshape(&[1, run.len()]))
                                .map_err(|e| SwarmError::Internal(format!("text ids: {e}")))?;
                            let mut emb = self.embed_tokens(&ids)?;
                            if emb.dims().len() == 2 {
                                emb = emb.unsqueeze(0).map_err(|e| {
                                    SwarmError::Internal(format!("text unsqueeze: {e}"))
                                })?;
                            }
                            Ok(emb)
                        },
                    )?
                };

                self.per_layer_inputs_made = match self.per_layer_inputs.is_some() {
                    true => {
                        let mut ids = Vec::with_capacity(merged.dims()[1]);
                        let mut pictures =
                            crate::inference::vision::image_spans(&token_ids, each).into_iter();
                        for &id in &token_ids {
                            if id == crate::inference::vision::IMAGE_TOKEN_ID {
                                let rows = pictures.next().map_or(0, |p| p.len());
                                ids.resize(ids.len() + rows, 0i64);
                            } else {
                                ids.push(id);
                            }
                        }
                        let ids = Tensor::new(ids, &candle_core::Device::Cpu)
                            .and_then(|t| t.unsqueeze(0))
                            .map_err(|e| SwarmError::Internal(format!("per-layer ids: {e}")))?;
                        self.per_layer_inputs_for(&ids, &merged)?
                    }
                    false => None,
                };

                // Run through layers with merged hidden states.
                // Temporarily remove tok_embeddings so forward() treats input as hidden states.
                let tok_emb = self.tok_embeddings.take();
                let result = self.forward(&merged, index_pos, kv_cache_store, request_id);
                self.tok_embeddings = tok_emb;
                self.per_layer_inputs_made = None;
                result
            }
            _ => {
                // No vision embeddings or not the first segment — regular forward
                self.forward(input, index_pos, kv_cache_store, request_id)
            }
        }
    }

    /// Run a batched forward pass for multiple requests.
    ///
    /// Supports two homogeneous batch shapes:
    /// - **Decode batch**: every item has `seq_len = 1` (no mask needed).
    /// - **Prefill-chunk batch (Item 7 Phase 4)**: every item has the same
    ///   `seq_len > 1` AND the same `index_pos`. One causal mask (built once
    ///   from the first slot's KV length) serves every per-request attention
    ///   call because same index_pos ⇒ same kv_offset ⇒ same mask.
    ///
    /// Stacks inputs along the batch dimension so that MLP/norm computations
    /// benefit from GPU parallelism. Attention is still per-request because
    /// each request has its own KV-cache.
    ///
    /// Returns one output tensor per request in the same order as `items`.
    /// Falls back to sequential `forward()` when the batch is heterogeneous
    /// (mixed seq_lens or differing index_pos for seq_len > 1).
    /// Embed tokens into the hidden state every downstream layer expects.
    ///
    /// **Every lookup goes through this** — the single-item and batched
    /// forwards, the picture splice, tensor parallelism's embed step (guard
    /// `every_token_lookup_goes_through_embed_tokens`).
    /// The embedding table is resident at `EMBEDDING_DTYPE` (f16) to keep a
    /// large-vocabulary model inside a modest GPU, while every layer downstream
    /// works in f32 — so the LOOKUP RESULT has to be widened. `forward_batch`
    /// did the lookup and the Gemma scale but not the cast, so as soon as two
    /// requests arrived together the f16 tensor reached the first norm and the
    /// whole batch failed with `attn_norm: unsupported dtype for rmsnorm F16`.
    ///
    /// Measured 2026-08-05 on a CPU-only node running the released binary: one
    /// request succeeded, two concurrent requests both returned 500, and a
    /// single request succeeded again immediately after. Every request on that
    /// node failed for as long as a second one overlapped it.
    ///
    /// Widening the result rather than the table costs a few KB per step
    /// instead of gigabytes of residency.
    fn embed_tokens(&self, input: &Tensor) -> Result<Tensor, SwarmError> {
        self.as_the_first_layer_reads(self.table_rows(input)?)
    }

    /// The token table's own rows for `input`, widened to f32: what
    /// [`Self::embed_tokens`] scales or norms, and what a drafter trained on
    /// the bare table reads ([`Self::rows_for_a_drafter`]). Nothing else.
    fn table_rows(&self, input: &Tensor) -> Result<Tensor, SwarmError> {
        let table = self
            .tok_embeddings
            .as_ref()
            .ok_or_else(|| SwarmError::Internal("Missing embedding table".into()))?;
        // A table kept in the machine's memory (#507) is read there and its
        // rows copied to the segment's device — the ids go to it first, a
        // no-op where they arrived from the host. Never inside a capture: a
        // captured step is handed its rows made before it (`Prepared::Embedded`).
        let at_home = self.token_table_at_home();
        let ids = if at_home {
            input
                .to_device(&table.device())
                .map_err(|e| SwarmError::Internal(format!("Embedding ids: {e}")))?
        } else {
            input.clone()
        };
        let mut emb = table
            .forward(&ids)
            .map_err(|e| SwarmError::Internal(format!("Embedding forward failed: {e}")))?;
        if at_home {
            emb = emb
                .to_device(&self.device)
                .map_err(|e| SwarmError::Internal(format!("Embedding rows to the card: {e}")))?;
        }
        if emb.dtype() != candle_core::DType::F32 {
            emb = emb
                .to_dtype(candle_core::DType::F32)
                .map_err(|e| SwarmError::Internal(format!("Embedding cast failed: {e}")))?;
        }
        Ok(emb)
    }

    /// Rows of the token table, f32, as the first layer reads them:
    /// [`Self::one_row_a_word`], on every residual stream the model carries.
    pub(super) fn as_the_first_layer_reads(&self, rows: Tensor) -> Result<Tensor, SwarmError> {
        let rows = self.one_row_a_word(rows)?;
        match self.figures.streams {
            Some(streams) => every_stream_starts_as(&rows, streams)
                .map_err(|e| SwarmError::Internal(format!("Embedding streams failed: {e}"))),
            None => Ok(rows),
        }
    }

    /// Rows of the token table, f32, scaled ([`Self::embedding_scale`]) or
    /// normed ([`super::model::FamilyFigures`]) as the family does. What a
    /// drafter reads, beside a model of several streams too (llama.cpp's
    /// `llama_model_dflash::get_tok_embd`: the target's table, no stream).
    pub(super) fn one_row_a_word(&self, rows: Tensor) -> Result<Tensor, SwarmError> {
        let scale = self.embedding_scale();
        let rows = if scale == 1.0 {
            rows
        } else {
            rows.affine(scale, 0.0)
                .map_err(|e| SwarmError::Internal(format!("Embedding scale failed: {e}")))?
        };
        match &self.figures.embedding_norm {
            Some(norm) => norm
                .forward(&rows)
                .map_err(|e| SwarmError::Internal(format!("Embedding norm failed: {e}"))),
            None => Ok(rows),
        }
    }

    /// Is the token table kept in the machine's memory while the segment
    /// runs elsewhere (`split::token_table_in_system_memory`, #507)? Then a
    /// lookup copies its rows up, and a captured step is handed them.
    pub(crate) fn token_table_at_home(&self) -> bool {
        self.tok_embeddings
            .as_ref()
            .map(TokenEmbedding::device)
            .is_some_and(|table| !table.same_device(&self.device))
    }

    /// What [`Self::embed_tokens`] multiplies a table row by: Gemma models
    /// scale embeddings by sqrt(hidden_dim), every other family by 1. A block
    /// drafter's file names the scale its block is embedded at
    /// (`dflash.embedding_scale`), and is loaded only where it is this one.
    pub(crate) fn embedding_scale(&self) -> f64 {
        if self.arch.use_gemma_norm() {
            (self.hidden_dim as f64).sqrt()
        } else {
            1.0
        }
    }

    /// The first layer's input for `ids` — `[1, n, hidden]`, f32, scaled as
    /// the model scales it — through the one lookup ([`Self::embed_tokens`]).
    /// For a caller outside the forward: the local embedder (prompt privacy,
    /// `inference::local_embedder`), whose rows a first segment on another
    /// computer reads as if it had looked them up itself, so they must be
    /// this lookup's, bit for bit (FUTURE_WORK #316).
    pub(crate) fn embed_ids(&self, ids: &[i64]) -> Result<Tensor, SwarmError> {
        self.embed_tokens(&self.ids_beside_the_table(ids)?)
    }

    /// [`Self::embed_ids`] as a drafter beside this model reads them: one row
    /// a word ([`Self::one_row_a_word`]), or the bare table's (`bare`).
    pub(super) fn rows_for_a_drafter(&self, ids: &[i64], bare: bool) -> Result<Tensor, SwarmError> {
        let rows = self.table_rows(&self.ids_beside_the_table(ids)?)?;
        if bare {
            Ok(rows)
        } else {
            self.one_row_a_word(rows)
        }
    }

    fn ids_beside_the_table(&self, ids: &[i64]) -> Result<Tensor, SwarmError> {
        let at = if self.token_table_at_home() {
            candle_core::Device::Cpu
        } else {
            self.device.clone()
        };
        Tensor::new(ids, &at)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| SwarmError::Internal(format!("Token tensor: {e}")))
    }

    /// Every layer's per-layer input for this forward (`[b, seq, layers,
    /// width]`), built from the tokens `input` and their embedding — `None`
    /// for a model without them.
    pub(super) fn per_layer_inputs_for(
        &self,
        input: &Tensor,
        embedded: &Tensor,
    ) -> Result<Option<Tensor>, SwarmError> {
        self.per_layer_inputs
            .as_ref()
            .map(|p| p.forward(input, embedded))
            .transpose()
            .map_err(|e| SwarmError::Internal(format!("per-layer inputs: {e}")))
    }

    /// [`Self::per_layer_inputs_for`] from the step's rows, already on the
    /// card ([`Prepared::PerLayerRows`]).
    fn per_layer_inputs_from_rows(
        &self,
        rows: &Tensor,
        embedded: &Tensor,
    ) -> Result<Option<Tensor>, SwarmError> {
        self.per_layer_inputs
            .as_ref()
            .map(|p| p.forward_from_rows(rows, embedded))
            .transpose()
            .map_err(|e| SwarmError::Internal(format!("per-layer inputs: {e}")))
    }

    /// Whether cache slot `slot` stays empty by design: its layer attends an
    /// earlier layer's cache (Gemma 4 E2B/E4B, `LayerWeights::kv_source`) and
    /// computes no K or V of its own — what `KvCacheStore::every_cache_holds`
    /// must not read as a cache yet to be built.
    fn slot_keeps_no_cache(&self, slot: usize) -> bool {
        matches!(self.layers.get(slot), Some(LayerVariant::Dense(lw)) if lw.kv_source.is_some())
    }

    /// The tokens of `input`, one row of them, where a layer here reads the
    /// table of word groups — `None` for every other model.
    fn tokens_for_word_groups(&self, input: &Tensor) -> Result<Option<Vec<u32>>, SwarmError> {
        if !self.layers.iter().any(LayerVariant::reads_word_groups) {
            return Ok(None);
        }
        input
            .flatten_all()
            .and_then(|ids| ids.to_dtype(candle_core::DType::U32)?.to_vec1::<u32>())
            .map(Some)
            .map_err(|e| SwarmError::Internal(format!("tokens for the word groups: {e}")))
    }

    /// A model whose layers read per-layer inputs is handed hidden states
    /// with no tokens to build them from — a pre-embedded forward or a later
    /// segment. The loader keeps such a model whole and the planner sends it
    /// nowhere else, so this is a path that forgot to ask
    /// (`GgufTensorMeta::runs_only_whole`); it fails here rather than running
    /// every layer without its input.
    fn refuse_hidden_states_without_their_tokens(&self) -> Result<(), SwarmError> {
        if self.layers.iter().any(LayerVariant::reads_word_groups) {
            return Err(SwarmError::Internal(
                "one of these layers reads a table of word groups by the prompt's tokens; it \
                 runs only behind the layers before it, from the tokens"
                    .into(),
            ));
        }
        if self.per_layer_inputs.is_some() {
            return Err(SwarmError::Internal(
                "this model's layers read per-layer inputs built from the prompt's tokens; \
                 it runs only from its tokens, whole on one computer"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Does another layer of this segment read layer `layer_idx`'s KV cache
    /// (Gemma 4's shared-KV layers)? Such a layer is never skipped — the
    /// layers reading it would find its cache short.
    pub(super) fn lends_its_kv(&self, layer_idx: usize) -> bool {
        self.layers.iter().any(|l| match l {
            LayerVariant::Dense(lw) => lw.kv_source == Some(layer_idx),
            _ => false,
        })
    }

    pub fn forward_batch(
        &mut self,
        items: &[BatchItem<'_>],
        kv_cache_store: &KvCacheStore,
    ) -> Result<Vec<Tensor>, SwarmError> {
        let out = self.forward_batch_keeping(items, kv_cache_store, None, false)?;
        Ok(out.into_iter().map(|(out, _)| out).collect())
    }

    /// [`Self::forward_batch`], each request handed the hidden states `capture`
    /// names too, as [`Self::forward_keeping`] hands a request that runs by
    /// itself: what lets a reply's guessers go on where a batch left it (#790).
    /// `every_row`: the scores of every row, `[1, rows, vocab]` a request, as
    /// [`Self::forward_verify_all_positions`] answers one: a check of guesses.
    pub(crate) fn forward_batch_keeping(
        &mut self,
        items: &[BatchItem<'_>],
        kv_cache_store: &KvCacheStore,
        capture: Option<Capture<'_>>,
        every_row: bool,
    ) -> Result<Vec<ForwardOut>, SwarmError> {
        // One paced step for the whole batch (`inference::pace`, #440 step 4);
        // a batch of one goes through `forward`, which does not pause again.
        // Judged as a card step by every row it carries (#146 (4)).
        let rows = items.iter().map(|i| rows_in(i.input)).sum();
        let step = self.a_step_of(rows);
        let out = self.forward_batch_unpaced(items, kv_cache_store, capture, every_row);
        step.end(
            || {
                let _ = self.device.synchronize();
            },
            || {
                items
                    .iter()
                    .all(|i| kv_cache_store.request_cancelled(i.request_id))
            },
        );
        out
    }

    /// One request of a batch by itself, with what [`Self::forward_batch_keeping`]
    /// hands back for it.
    fn forward_one_of_a_batch(
        &mut self,
        item: &BatchItem<'_>,
        kv_cache_store: &KvCacheStore,
        capture: Option<Capture<'_>>,
        every_row: bool,
    ) -> Result<ForwardOut, SwarmError> {
        let (input, at, request) = (item.input, item.index_pos, item.request_id);
        match capture {
            Some(c) => self.forward_keeping(input, at, kv_cache_store, request, c, every_row),
            None if every_row => self
                .forward_verify_all_positions(input, at, kv_cache_store, request)
                .map(|out| (out, HashMap::new())),
            None => self
                .forward(input, at, kv_cache_store, request)
                .map(|out| (out, HashMap::new())),
        }
    }

    fn forward_batch_unpaced(
        &mut self,
        items: &[BatchItem<'_>],
        kv_cache_store: &KvCacheStore,
        capture: Option<Capture<'_>>,
        every_row: bool,
    ) -> Result<Vec<ForwardOut>, SwarmError> {
        // One request has nothing to share. It goes via `forward`, so it picks
        // up the phase pool at the usual choke point — and its own run again
        // after the card's saved prompts go.
        let by_itself = |layer: &LayerVariant| {
            matches!(
                layer,
                LayerVariant::Inkling2(_) | LayerVariant::ShortConv(_)
            )
        };
        if items.len() < 2 || every_request_by_itself() || self.layers.iter().any(by_itself) {
            return items
                .iter()
                .map(|i| self.forward_one_of_a_batch(i, kv_cache_store, capture, every_row))
                .collect();
        }

        // A step the card ran out of memory for, with every item's caches put
        // back where it began, is run again — llama.cpp's server order
        // (`server-context.cpp`, a decode with no room: `try_clear_idle_slots()`,
        // else `n_batch /= 2`, then retry): the saved prompts go first and the
        // step runs once more; still refused, it runs as two halves, each by
        // this same rule, down to single forwards, which have their own rerun.
        // SGLang's `retract_decode` sheds requests from the batch instead; here
        // every request keeps its place (FUTURE_WORK #367 (d) (3c)). A second
        // half refused after the first ran leaves the first half's caches a step
        // on — every caller ends every request of the step on an error.
        let model_key = self.kv_model_key.clone();
        let num_layers = self.layers.len();
        let positions_held = |kv: &KvCacheStore| -> Vec<Option<usize>> {
            items
                .iter()
                .map(|i| kv.positions_in_place(&model_key, i.request_id, num_layers))
                .collect()
        };
        let held_before = positions_held(kv_cache_store);
        let on_card = self.device.is_cuda();
        let worth_it = |e: &SwarmError, held_now: Vec<Option<usize>>| {
            held_before
                .iter()
                .zip(held_now)
                .all(|(&before, now)| worth_running_again(e, on_card, before, now))
        };
        let mut e = match self.forward_batch_once(items, kv_cache_store, capture, every_row) {
            Err(e) if worth_it(&e, positions_held(kv_cache_store)) => e,
            other => return other,
        };
        while let Some((let_go, freed)) = self.let_lent_room_go(kv_cache_store) {
            let again = self.forward_batch_once(items, kv_cache_store, capture, every_row);
            tracing::info!(
                batch_size = items.len(),
                let_go,
                let_go_mb = freed >> 20,
                ran_again = again.is_ok(),
                first_error = %e,
                "The graphics card ran out of memory in a batched step; room it lends was let go \
                 and the step run again"
            );
            e = match again {
                Err(still) if worth_it(&still, positions_held(kv_cache_store)) => still,
                other => return other,
            };
        }
        tracing::info!(
            batch_size = items.len(),
            first_error = %e,
            "The graphics card ran out of memory in a batched step; it is run again as two halves"
        );
        let (first_half, second_half) = items.split_at(items.len() / 2);
        let mut outputs =
            self.forward_batch_keeping(first_half, kv_cache_store, capture, every_row)?;
        outputs.extend(self.forward_batch_keeping(
            second_half,
            kv_cache_store,
            capture,
            every_row,
        )?);
        Ok(outputs)
    }

    /// One batched step, bound to its phase's thread pool — the body of
    /// [`Self::forward_batch`], which may run it again or in halves.
    fn forward_batch_once(
        &mut self,
        items: &[BatchItem<'_>],
        kv_cache_store: &KvCacheStore,
        capture: Option<Capture<'_>>,
        every_row: bool,
    ) -> Result<Vec<ForwardOut>, SwarmError> {
        // A batch is a decode step only when EVERY item contributes one query
        // position — batched prefill chunks come through here too, and they
        // want the wide pool. `max` rather than `any`: one prefill item in the
        // batch makes the whole call prefill-shaped work.
        let seq_len = items
            .iter()
            .map(|i| i.input.dim(1).unwrap_or(1))
            .max()
            .unwrap_or(1);
        let cpu_layers = self.cpu_layer_count();
        // One owner's prompt in the batch makes the call the owner's: the
        // batch runs as one forward, so the swarm items ride along.
        let for_the_owner = items
            .iter()
            .any(|i| kv_cache_store.serves_the_owner(i.request_id));
        let every_core = self.a_step_may_use_every_core();
        crate::inference::cpu_pools::in_phase_pool(
            seq_len,
            cpu_layers,
            for_the_owner,
            every_core,
            || self.forward_batch_body(items, kv_cache_store, capture, every_row),
        )
    }

    fn forward_batch_body(
        &mut self,
        items: &[BatchItem<'_>],
        kv_cache_store: &KvCacheStore,
        capture: Option<Capture<'_>>,
        every_row: bool,
    ) -> Result<Vec<ForwardOut>, SwarmError> {
        let _rows = crate::inference::residual_norm::q8_rows::unread_while(
            self.layers
                .first()
                .is_some_and(LayerVariant::multiplies_turned_weights),
        );
        // The batched path had NO profiling, which is why a flat aggregate
        // throughput curve sat in `docs/FUTURE_WORK.md` as "MEASURED, NOT
        // DIAGNOSED" — every tool for looking inside a forward pass was wired
        // to `forward_inner_impl`, and a node serving several users does not go
        // through it. `SWARMLLM_PROFILE=1` now covers both.
        let forward_start = (tracing::enabled!(tracing::Level::DEBUG)
            || crate::inference::prof::enabled()
            || crate::inference::prof::counting_kernels())
        .then(std::time::Instant::now);
        let is_first = self.tok_embeddings.is_some();
        let is_last = self.output.is_some();

        // Convert each input to its hidden state (apply embedding if first segment)
        let mut per_request: Vec<Tensor> = Vec::with_capacity(items.len());
        // Each item's per-layer inputs, where the model has them.
        let mut per_layer_per_request: Vec<Tensor> = Vec::new();
        // And its tokens, where a layer reads the table of word groups.
        let mut word_ids: Vec<Option<Vec<u32>>> = Vec::with_capacity(items.len());
        for item in items {
            let input = item
                .input
                .to_device(&self.device)
                .map_err(|e| SwarmError::Internal(format!("Device transfer: {e}")))?;
            word_ids.push(if is_first {
                self.tokens_for_word_groups(item.input)?
            } else {
                None
            });
            let hidden = if is_first {
                let embedded = self.embed_tokens(&input)?;
                if let Some(inputs) = self.per_layer_inputs_for(&input, &embedded)? {
                    per_layer_per_request.push(inputs);
                }
                embedded
            } else {
                self.refuse_hidden_states_without_their_tokens()?;
                input
            };
            per_request.push(hidden);
        }

        // The requests' rows lie end to end in one stack, `[1, every request's
        // rows, hidden]`: as many as each has, wherever it stands in its
        // conversation. What reads the model's weights runs once for the stack;
        // RoPE, the masks, the caches and the recurrent states are each
        // request's own (`layers::RequestInStack`). Stacked `[requests, rows,
        // hidden]`, as this was until 2026-12-28, they had to have as many rows
        // each and, for more than one, to stand at the same position: anything
        // else ran one request after another (#790).
        let mut stacked = 0;
        let rows = per_request
            .iter()
            .map(|t| {
                let from = stacked;
                stacked += t.dim(1).map_err(SwarmError::internal)?;
                Ok(from..stacked)
            })
            .collect::<Result<Vec<std::ops::Range<usize>>, SwarmError>>()?;
        self.note_shared_pass(items.len(), stacked);

        // Timed so the batched path is comparable against the per-item
        // `forward()` line below it ("SplitModel forward pass complete").
        // Without both, the only way to price batching was to assume it.
        let batch_started = std::time::Instant::now();

        // See the same snapshot in `forward_inner_impl`: how many times a
        // cache grew by concatenation during THIS batch forward.
        let growth_before = super::kv_cache::kv_growth_steps();
        let slides_before = super::kv_cache::kv_slides();
        let moves_before = super::kv_cache::kv_caches_moved();

        // Context window check: reject any item whose rows go past max_seq_len
        // (same guard as forward_inner_impl, prevents RoPE table out-of-bounds).
        for (item, own) in items.iter().zip(&rows) {
            if item.index_pos + own.len() > self.max_seq_len {
                return Err(SwarmError::Validation(format!(
                    "Batch item index_pos+seq_len ({}) exceeds model context window ({})",
                    item.index_pos + own.len(),
                    self.max_seq_len
                )));
            }
        }

        let batch_size = items.len();
        // Clone rather than borrow so the later `self.mask(...)` mutable borrow
        // doesn't conflict with reuse of this key below.
        let model_key: String = self.kv_model_key.clone();
        let num_layers = self.layers.len();

        // A request whose caches an earlier failed step could not put back is
        // refused before anything is taken, as the single path refuses it.
        for item in items.iter() {
            let key = KvCacheStore::cache_key(&model_key, item.request_id);
            if kv_cache_store
                .get_entry(&key)
                .is_some_and(|entry| !entry.holds_every_layer(num_layers))
            {
                return Err(conversation_lost(item.request_id));
            }
        }

        // Extract all per-request KV-caches and SSM states up front (drop DashMap guards immediately).
        // Use mem::take instead of clone to avoid deep-copying all KV tensors.
        let mut all_kv_caches: Vec<Vec<Option<LayerKv>>> = Vec::with_capacity(batch_size);
        let mut all_ssm_states: Vec<Vec<Option<SsmState>>> = Vec::with_capacity(batch_size);
        for item in items.iter() {
            let key = KvCacheStore::cache_key(&model_key, item.request_id);
            let mut entry = kv_cache_store.get_or_create_keyed(&key, num_layers);
            entry.last_accessed = std::time::Instant::now();
            all_kv_caches.push(std::mem::take(&mut entry.layers));
            all_ssm_states.push(std::mem::take(&mut entry.ssm_states));
        }

        let max_seq_len = self.max_seq_len;
        // Each slot's first allocation covers its own admitted prompt — the
        // batched path is where admission and prefill are furthest apart, and
        // where a prompt grown into place a quantum at a time cost the most.
        let kv_reserves: Vec<usize> = items
            .iter()
            .map(|i| {
                kv_cache_store
                    .reserved_positions(i.request_id)
                    .min(max_seq_len)
            })
            .collect();

        // Where each request's caches stand before the step — the single
        // path's `kv_offset`, per item: a failed step puts them back there.
        let kv_offsets: Vec<usize> = all_kv_caches
            .iter()
            .zip(&all_ssm_states)
            .map(|(slot, states)| {
                slot.iter()
                    .find_map(|c| c.as_ref())
                    .map(|c| c.current_seq_len())
                    .or_else(|| super::kv_cache::positions_without_attention(states))
                    .unwrap_or(0)
            })
            .collect();
        // The rows kept for the requests' guessers, by layer, the whole batch's.
        let mut kept: HashMap<usize, Tensor> = HashMap::new();
        // The step runs as one closure so that ANY failure in it reaches the
        // one error arm below with every item's caches still in hand.
        let stepped = (|| -> Result<Tensor, SwarmError> {
            // Each request's own masks, where a kernel reads one. `mut` as in the
            // single-request path: a split segment carries them across the
            // device boundary with the stack. Two prompts' chunks at one place
            // share one.
            let masked = self.mask_is_read();
            let mut masks: Vec<ForwardMasks> = Vec::with_capacity(batch_size);
            for i in 0..batch_size {
                let shape = |i: usize| (rows[i].len(), kv_offsets[i]);
                masks.push(if !masked {
                    ForwardMasks::default()
                } else if i > 0 && shape(i - 1) == shape(i) {
                    masks[i - 1].clone()
                } else {
                    let (own, at) = shape(i);
                    self.attention_masks(own, at, &[])
                        .map_err(SwarmError::internal)?
                });
            }

            let batched = Tensor::cat(&per_request, 1)
                .map_err(|e| SwarmError::Internal(format!("Batch stack: {e}")))?;
            // The items' per-layer inputs laid out the same way, row for row.
            let per_layer_inputs = (!per_layer_per_request.is_empty())
                .then(|| Tensor::cat(&per_layer_per_request, 1))
                .transpose()
                .map_err(|e| SwarmError::Internal(format!("Batch per-layer stack: {e}")))?;
            // Carried between norm points exactly as in `forward_inner_impl`, so
            // the batched path fuses the same add+norm pairs.
            let mut hidden = Residual::Ready(batched);
            // The guessers' rows are cut from the stack request by request below.
            let whole = capture.map(|c| Capture {
                last: usize::MAX,
                ..c
            });

            // Process through layers
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                // Hybrid placement, same contract as the single-request loop: the
                // batch and its mask follow the layer. Empty `layer_devices` means
                // an unsplit segment and this costs one `get` per layer.
                //
                // The batched path needs this independently — a segment can be
                // split across devices whichever loop is running it, and a missing
                // transition here would fail only under concurrency, which is the
                // hardest kind of device bug to attribute.
                if let Some(target) = self.layer_devices.get(layer_idx) {
                    if !hidden.device().same_device(target) {
                        let moved = hidden
                            .into_tensor()
                            .and_then(|t| t.to_device(target))
                            .map_err(|e| {
                                SwarmError::Internal(format!(
                                    "batch to device at layer {layer_idx}: {e}"
                                ))
                            })?;
                        hidden = Residual::Ready(moved);
                        for own in masks.iter_mut() {
                            *own = own.to_device(target).map_err(|e| {
                                SwarmError::Internal(format!("batch mask to device: {e}"))
                            })?;
                        }
                    }
                }
                match layer {
                    LayerVariant::Dense(lw) => {
                        let (residual, normed) = hidden
                            .add_norm(&lw.attention_norm)
                            .map_err(|e| SwarmError::Internal(format!("attn_norm: {e}")))?;

                        // The projections once for the stack, the cache and
                        // the attention per conversation.
                        let slot = lw.kv_slot(layer_idx);
                        let requests = all_kv_caches
                            .iter_mut()
                            .enumerate()
                            .map(|(i, caches)| RequestInStack {
                                rows: rows[i].clone(),
                                index_pos: items[i].index_pos,
                                own: &mut caches[slot],
                                mask: masks[i].for_layer(lw),
                                kv_reserve: kv_reserves[i],
                            })
                            .collect();
                        let mut attn_batched = lw
                            .forward_attn_of_requests(&normed, requests, max_seq_len)
                            .map_err(|e| SwarmError::Internal(format!("attn batched: {e}")))?;
                        if let Some(ref post_norm) = lw.post_attention_norm {
                            attn_batched = post_norm.forward(&attn_batched).map_err(|e| {
                                SwarmError::Internal(format!("post_attn_norm: {e}"))
                            })?;
                        }
                        let (residual2, x) = Residual::pending(attn_batched, residual)
                            .add_norm(&lw.ffn_norm)
                            .map_err(|e| SwarmError::Internal(format!("ffn_norm: {e}")))?;
                        let mut x = lw
                            .ffn
                            .forward(&x, &residual2, None)
                            .map_err(|e| SwarmError::Internal(format!("ffn: {e}")))?;
                        if let Some(ref post_norm) = lw.post_ffw_norm {
                            x = post_norm
                                .forward(&x)
                                .map_err(|e| SwarmError::Internal(format!("post_ffw_norm: {e}")))?;
                        }
                        let input = per_layer_input(
                            per_layer_inputs.as_ref(),
                            self.layer_start + layer_idx,
                        )?;
                        hidden =
                            scaled_output(lw, Residual::pending(x, residual2), input.as_ref())?;
                    }
                    LayerVariant::DeepSeek {
                        attention,
                        ffn,
                        attention_norm,
                        ffn_norm,
                    } => {
                        // DeepSeek batch: per-request attention (MLA), batched FFN
                        let (residual, normed) = hidden
                            .add_norm(attention_norm)
                            .map_err(|e| SwarmError::Internal(format!("ds_attn_norm: {e}")))?;

                        let mut attn_outputs: Vec<Tensor> = Vec::with_capacity(batch_size);
                        for (req_idx, item) in items.iter().enumerate() {
                            let x_i = rows_of(&normed, &rows[req_idx])
                                .map_err(|e| SwarmError::Internal(format!("narrow: {e}")))?;
                            let attn_out = attention
                                .forward_mla(
                                    &x_i,
                                    masks[req_idx].causal.as_ref(),
                                    item.index_pos,
                                    &mut all_kv_caches[req_idx][layer_idx],
                                    max_seq_len,
                                    kv_reserves[req_idx],
                                )
                                .map_err(|e| SwarmError::Internal(format!("mla_batch: {e}")))?;
                            attn_outputs.push(attn_out);
                        }

                        let attn_batched = Tensor::cat(&attn_outputs, 1)
                            .map_err(|e| SwarmError::Internal(format!("mla restack: {e}")))?;
                        let (residual, normed) = Residual::pending(attn_batched, residual)
                            .add_norm(ffn_norm)
                            .map_err(|e| SwarmError::Internal(format!("ds_ffn_norm: {e}")))?;
                        let ffn_out = ffn
                            .forward(&normed, &residual, None)
                            .map_err(|e| SwarmError::Internal(format!("ds_ffn: {e}")))?;
                        hidden = Residual::pending(ffn_out, residual);
                    }
                    LayerVariant::Qwen35Attn {
                        ref weights,
                        ref ffn,
                        ref attention_norm,
                        ref post_attention_norm,
                    } => {
                        // As a dense layer: the projections once for the
                        // batch, the cache and the attention per request.
                        let (joins, normed) = attention_norm
                            .read(hidden)
                            .map_err(|e| SwarmError::Internal(format!("q35b_attn_norm: {e}")))?;
                        self.keep_what_attention_reads(layer_idx, &normed, whole, &mut kept)?;
                        let requests = all_kv_caches
                            .iter_mut()
                            .enumerate()
                            .map(|(i, caches)| RequestInStack {
                                rows: rows[i].clone(),
                                index_pos: items[i].index_pos,
                                own: &mut caches[layer_idx],
                                mask: masks[i].causal.as_ref(),
                                kv_reserve: kv_reserves[i],
                            })
                            .collect();
                        let attn_batched = weights
                            .forward_attn_of_requests(&normed, requests, max_seq_len)
                            .map_err(|e| SwarmError::Internal(format!("q35b_attn: {e}")))?;
                        let (joins, normed2) = joins
                            .with(attn_batched)
                            .and_then(|h| post_attention_norm.read(h))
                            .map_err(|e| {
                                SwarmError::Internal(format!("q35b_post_attn_norm: {e}"))
                            })?;
                        let ffn_out = ffn
                            .forward(&normed2, joins.before(), None)
                            .map_err(|e| SwarmError::Internal(format!("q35b_ffn: {e}")))?;
                        hidden = joins.with(ffn_out).map_err(SwarmError::internal)?;
                    }
                    LayerVariant::Qwen35Ssm {
                        ref weights,
                        ref words,
                        ref ffn,
                        ref attention_norm,
                        ref post_attention_norm,
                    } => {
                        // The table's rows are each request's own, and so is
                        // what its state keeps of them.
                        let mut beside: Vec<Tensor> = Vec::new();
                        if let Some(words) = words {
                            let streams = hidden.into_tensor().map_err(SwarmError::internal)?;
                            let mut joined = Vec::with_capacity(batch_size);
                            for (req_idx, req_ssm) in all_ssm_states.iter().enumerate() {
                                let (one, kept) = join_word_groups(
                                    words,
                                    &rows_of(&streams, &rows[req_idx])
                                        .and_then(|one| one.contiguous())
                                        .map_err(SwarmError::internal)?,
                                    word_ids[req_idx].as_deref(),
                                    req_ssm[layer_idx].as_ref(),
                                    items[req_idx].index_pos,
                                )?;
                                joined.push(one);
                                beside.push(kept);
                            }
                            hidden = Residual::Ready(
                                Tensor::cat(&joined, 1).map_err(SwarmError::internal)?,
                            );
                        }
                        // The projections once for the batch, the recurrence
                        // over each request's own state.
                        let (joins, normed) = attention_norm
                            .read(hidden)
                            .map_err(|e| SwarmError::Internal(format!("q35b_ssm_norm: {e}")))?;
                        self.keep_what_attention_reads(layer_idx, &normed, whole, &mut kept)?;
                        let requests = all_ssm_states
                            .iter_mut()
                            .enumerate()
                            .map(|(i, states)| RequestInStack {
                                rows: rows[i].clone(),
                                index_pos: items[i].index_pos,
                                own: &mut states[layer_idx],
                                mask: None,
                                kv_reserve: 0,
                            })
                            .collect();
                        let ssm_batched = weights
                            .forward_deltanet_of_requests(&normed, &beside, requests)
                            .map_err(|e| SwarmError::Internal(format!("q35b_deltanet: {e}")))?;
                        let (joins, normed2) = joins
                            .with(ssm_batched)
                            .and_then(|h| post_attention_norm.read(h))
                            .map_err(|e| {
                                SwarmError::Internal(format!("q35b_post_ssm_norm: {e}"))
                            })?;
                        let ffn_out = ffn
                            .forward(&normed2, joins.before(), None)
                            .map_err(|e| SwarmError::Internal(format!("q35b_ssm_ffn: {e}")))?;
                        hidden = joins.with(ffn_out).map_err(SwarmError::internal)?;
                    }
                    LayerVariant::Inkling2(_) | LayerVariant::ShortConv(_) => {
                        return Err(SwarmError::Internal(
                            "several conversations in one pass of a layer that takes one".into(),
                        ))
                    }
                }
                // As the single path keeps them (`forward_inner_body`).
                let abs_layer = self.layer_start + layer_idx;
                if let Some(whole) = whole.filter(|c| self.keeps_a_layers_output(*c, abs_layer)) {
                    let taken = hidden.into_tensor().map_err(SwarmError::internal)?;
                    kept.insert(abs_layer, whole.kept_on(&taken, &self.device)?);
                    hidden = Residual::Ready(taken);
                }
            }
            // The per-request split and final norm below read the whole batch, so
            // the last layer's closing add is taken here (once per forward, not
            // per layer — not worth a fused path of its own).
            self.output_on_primary_device(hidden)?
                .into_tensor()
                .map_err(SwarmError::internal)
        })();
        let batched = match stepped {
            Ok(batched) => batched,
            Err(e) => {
                // Every item's caches go back cut to where its step began (the
                // single path's error arm, per item) — dropped, they ended
                // every conversation in the batch, and `forward_batch` could
                // not run the step again (#367 (d) (3c)).
                let mut lost = None;
                for (req_idx, item) in items.iter().enumerate() {
                    let key = KvCacheStore::cache_key(&model_key, item.request_id);
                    if let Err(why) = put_back_where_the_step_began(
                        kv_cache_store,
                        &key,
                        num_layers,
                        std::mem::take(&mut all_kv_caches[req_idx]),
                        std::mem::take(&mut all_ssm_states[req_idx]),
                        kv_offsets[req_idx],
                        item.index_pos,
                    ) {
                        lost.get_or_insert(why);
                    }
                }
                return Err(match lost {
                    Some(lost) => SwarmError::Internal(format!(
                        "{e}; the recurrent state was not put back: {lost}"
                    )),
                    None => e,
                });
            }
        };

        // Write updated KV-caches and SSM states back (take instead of clone to avoid copying)
        for (req_idx, item) in items.iter().enumerate() {
            let key = KvCacheStore::cache_key(&model_key, item.request_id);
            let mut entry = kv_cache_store.get_or_create_keyed(&key, num_layers);
            entry.layers = std::mem::take(&mut all_kv_caches[req_idx]);
            entry.ssm_states = std::mem::take(&mut all_ssm_states[req_idx]);
            entry.last_accessed = std::time::Instant::now();
        }
        // Same DIAG as the single-request path, for a fused prefill batch.
        // Windowed caches that slid instead of growing (FUTURE_WORK #281) —
        // the one thing a decode step reports here, once per ~512 steps.
        let slid = super::kv_cache::kv_slides().saturating_sub(slides_before);
        // Held caches that followed their layers to another device (a worker
        // re-placed under a standing conversation) — as rare as a slide.
        let moved = super::kv_cache::kv_caches_moved().saturating_sub(moves_before);
        if stacked > batch_size || slid > 0 || moved > 0 {
            let grew = super::kv_cache::kv_growth_steps().saturating_sub(growth_before);
            tracing::debug!(
                batch_size,
                chunk_positions = stacked,
                index_pos = items.first().map(|i| i.index_pos).unwrap_or(0),
                reserved_positions = ?kv_reserves,
                growth_steps = grew,
                windowed_slides = slid,
                caches_moved = moved,
                "DIAG: KV cache growth during a prompt chunk"
            );
        }

        let scores = is_last
            .then(|| self.scores_of_a_stack(&batched, &rows, every_row))
            .transpose()?;

        // Split batch back into per-request outputs
        let mut results: Vec<ForwardOut> = Vec::with_capacity(batch_size);
        for (req_idx, own) in rows.iter().enumerate() {
            let last = capture.map_or(own.len(), |c| c.last.min(own.len()));
            let own_rows = kept
                .iter()
                .map(|(&layer, t)| Ok((layer, rows_of(t, &(own.end - last..own.end))?)))
                .collect::<candle_core::Result<HashMap<_, _>>>()
                .map_err(SwarmError::internal)?;
            // Scores a request's own: what brings them to the host copies all of
            // the buffer they lie in, the other requests' too.
            let out = match &scores {
                None => rows_of(&batched, own),
                Some(s) if every_row => s
                    .narrow(0, own.start, own.len())
                    .and_then(|s| s.unsqueeze(0)?.force_contiguous()),
                Some(s) => s.narrow(0, req_idx, 1).and_then(|s| s.force_contiguous()),
            }
            .map_err(|e| SwarmError::Internal(format!("split: {e}")))?;
            results.push((out, own_rows));
        }

        tracing::debug!(
            model_key = %model_key,
            batch_size,
            rows = stacked,
            batch_ms = batch_started.elapsed().as_millis() as u64,
            "DIAG: SplitModel batched forward complete"
        );
        if let Some(start) = forward_start {
            if crate::inference::prof::enabled() {
                crate::inference::prof::dump_and_reset(
                    &format!("BATCH batch_size={batch_size} rows={stacked}"),
                    start.elapsed().as_secs_f64() * 1000.0,
                    self.card(),
                );
            }
        }

        Ok(results)
    }

    /// The scores of a stack's rows, `[scored rows, vocab]`, from its closing
    /// states `[1, every request's rows, hidden]`: every row's (`every_row`), or
    /// each request's last. The final norm and the output head run once for all
    /// of them, as every projection of the layers does. Row by row
    /// (`SWARMLLM_BATCH_HEAD=apart`, the A/B in one binary) the head's weight,
    /// often the largest a step reads, was read once a request (#790).
    ///
    /// Prior art: llama.cpp gathers the rows a batch wants scores of
    /// (`inp_out_ids`) and runs its head on them in one product.
    fn scores_of_a_stack(
        &self,
        stack: &Tensor,
        rows: &[std::ops::Range<usize>],
        every_row: bool,
    ) -> Result<Tensor, SwarmError> {
        static APART: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let apart =
            *APART.get_or_init(|| std::env::var("SWARMLLM_BATCH_HEAD").as_deref() == Ok("apart"));
        let norm = self
            .norm
            .as_ref()
            .ok_or_else(|| SwarmError::Internal("Missing final norm".into()))?;
        let scored = if every_row || rows.iter().all(|r| r.len() == 1) {
            stack.clone()
        } else {
            rows.iter()
                .map(|r| stack.narrow(1, r.end - 1, 1))
                .collect::<candle_core::Result<Vec<_>>>()
                .and_then(|last| Tensor::cat(&last, 1))
                .map_err(SwarmError::internal)?
        };
        let scores_of = |rows: &Tensor| -> Result<Tensor, SwarmError> {
            let rows = norm
                .forward(rows)
                .and_then(|normed| normed.squeeze(0))
                .map_err(|e| SwarmError::Internal(format!("final_norm: {e}")))?;
            self.logits_from(&rows)
        };
        if !apart {
            return scores_of(&scored);
        }
        let each = (0..scored.dim(1).map_err(SwarmError::internal)?)
            .map(|i| scores_of(&scored.narrow(1, i, 1).map_err(SwarmError::internal)?))
            .collect::<Result<Vec<_>, SwarmError>>()?;
        Tensor::cat(&each, 0).map_err(SwarmError::internal)
    }

    /// Return a reference to the loaded vocabulary, if available.
    /// Pre-split all layer weights for tensor parallelism.
    ///
    /// Reduces VRAM per rank by splitting attention heads and FFN columns.
    /// Must be called once before any TP forward passes.
    pub fn pre_split_for_tp(&mut self, tp_rank: usize, tp_size: usize) -> Result<(), SwarmError> {
        if tp_size <= 1 {
            return Ok(());
        }
        if self.carries_recurrent_state() {
            return Err(SwarmError::Internal(
                "a model that keeps more than its attention caches is not cut for tensor \
                 parallelism"
                    .into(),
            ));
        }
        let device = self.device.clone();
        for (i, layer) in self.layers.iter_mut().enumerate() {
            if let LayerVariant::Dense(ref mut lw) = layer {
                lw.pre_split_for_tp(tp_rank, tp_size, &device)
                    .map_err(|e| SwarmError::Internal(format!("TP split layer {i}: {e}")))?;
            }
        }
        tracing::info!(
            tp_rank,
            tp_size,
            layers = self.layers.len(),
            "Pre-split weights for tensor parallelism"
        );
        Ok(())
    }

    /// Forward a single layer in a specific TP phase (AttnOnly or FfnOnly).
    ///
    /// Unlike the full `forward()`, this processes exactly ONE layer and does NOT
    /// add the residual connection — the coordinator adds residuals after AllReduce.
    ///
    /// - **AttnOnly**: attention_norm → head-sliced attention → return partial
    /// - **FfnOnly**: ffn_norm → column-sliced FFN → return partial
    ///
    /// The model must have been pre-split via `pre_split_for_tp()`.
    ///
    /// One paced step (`inference::pace`, #440 step 4).
    pub fn forward_tp_phase(
        &mut self,
        input: &Tensor,
        index_pos: usize,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
        abs_layer: usize,
        phase: &crate::types::TpPhase,
    ) -> Result<Tensor, SwarmError> {
        // A phase waits on the other computers of its group: its length says
        // nothing about this card (#146 (4)).
        let step = crate::inference::pace::Step::begin(crate::inference::pace::CardStep::NotJudged);
        let out = self.forward_tp_phase_unpaced(
            input,
            index_pos,
            kv_cache_store,
            request_id,
            abs_layer,
            phase,
        );
        step.end(
            || {
                let _ = self.device.synchronize();
            },
            || kv_cache_store.request_cancelled(request_id),
        );
        out
    }

    fn forward_tp_phase_unpaced(
        &mut self,
        input: &Tensor,
        index_pos: usize,
        kv_cache_store: &KvCacheStore,
        request_id: &str,
        abs_layer: usize,
        phase: &crate::types::TpPhase,
    ) -> Result<Tensor, SwarmError> {
        let input = input
            .to_device(&self.device)
            .map_err(|e| SwarmError::Internal(format!("Device transfer: {e}")))?;

        // EmbedOnly: just tokenize + embed, no layer processing
        if *phase == crate::types::TpPhase::EmbedOnly {
            if self.tok_embeddings.is_some() {
                // The one lookup (`embed_tokens`, gotcha #241): widened to the
                // f32 the layers read, then Gemma's scale.
                return self.embed_tokens(&input);
            } else {
                return Err(SwarmError::Internal(
                    "EmbedOnly requested but model has no tok_embeddings".into(),
                ));
            }
        }

        let local_layer_idx = abs_layer.checked_sub(self.layer_start).ok_or_else(|| {
            SwarmError::Internal(format!(
                "TP layer {abs_layer} below model range [{}, {})",
                self.layer_start,
                self.layer_start + self.layers.len()
            ))
        })?;
        if local_layer_idx >= self.layers.len() {
            return Err(SwarmError::Internal(format!(
                "TP layer {abs_layer} above model range [{}, {})",
                self.layer_start,
                self.layer_start + self.layers.len()
            )));
        }

        let seq_len = input.dim(1).map_err(SwarmError::internal)?;

        let num_layers = self.layers.len();
        let cache_key = KvCacheStore::cache_key(&self.kv_model_key, request_id);

        // Hold the DashMap RefMut for the duration of the single-layer forward
        // and access only `entry.layers[local_layer_idx]`. Avoids `mem::take`
        // of the full layers Vec (28 entries on a 7B segment) on every
        // AttnOnly + FfnOnly call — that's 56 full-Vec moves per token in TP
        // decode, all to touch one slot. RefMut still serializes per-request
        // KV access (correct: the cache key is `{model_key}\0{request_id}`).
        let mut entry = kv_cache_store.get_or_create_keyed(&cache_key, num_layers);
        let layer_slot = entry.layers.get_mut(local_layer_idx).ok_or_else(|| {
            SwarmError::Internal(format!(
                "TP layer slot {local_layer_idx} out of range (num_layers={num_layers})"
            ))
        })?;
        let kv_offset = layer_slot.as_ref().map_or(0, |c| c.current_seq_len());
        let masks = self
            .attention_masks(seq_len, kv_offset, &[])
            .map_err(SwarmError::internal)?;

        let result = match &self.layers[local_layer_idx] {
            // Gemma 4 E2B/E4B: a layer reading another's cache, or a per-layer
            // input only the embedding step builds, runs only in a whole
            // forward (`GgufTensorMeta::runs_only_whole`) — refused, never
            // answered from its own cache or without its input.
            LayerVariant::Dense(lw)
                if lw.kv_source.is_some() || lw.per_layer_embedding.is_some() =>
            {
                Err(SwarmError::Internal(
                    "tensor parallelism cannot run a layer that reads another layer's \
                     cache or a per-layer input"
                        .into(),
                ))
            }
            LayerVariant::Dense(lw) => match phase {
                crate::types::TpPhase::AttnOnly => {
                    let x = lw
                        .attention_norm
                        .forward(&input)
                        .map_err(|e| SwarmError::Internal(format!("tp attn_norm: {e}")))?;
                    lw.forward_attn(
                        &x,
                        masks.for_layer(lw),
                        index_pos,
                        layer_slot,
                        self.max_seq_len,
                        kv_cache_store
                            .reserved_positions(request_id)
                            .min(self.max_seq_len),
                        None,
                    )
                    .map_err(|e| SwarmError::Internal(format!("tp attn: {e}")))
                }
                // A column slice of a branch that is normed whole (Gemma 4's
                // dense and expert branches, `DenseBeside`) cannot be summed
                // across ranks: refused, never answered wrong.
                crate::types::TpPhase::FfnOnly if matches!(&lw.ffn, FfnVariant::MoE(m) if m.beside.is_some()) => {
                    Err(SwarmError::Internal(
                        "tensor parallelism cannot split a layer whose dense and expert \
                         branches are each normed whole"
                            .into(),
                    ))
                }
                crate::types::TpPhase::FfnOnly => {
                    let x = lw
                        .ffn_norm
                        .forward(&input)
                        .map_err(|e| SwarmError::Internal(format!("tp ffn_norm: {e}")))?;
                    lw.ffn
                        .forward(&x, &input, None)
                        .map_err(|e| SwarmError::Internal(format!("tp ffn: {e}")))
                }
                crate::types::TpPhase::Full | crate::types::TpPhase::EmbedOnly => {
                    Err(SwarmError::Internal(
                        "TpPhase::Full/EmbedOnly not valid for single-layer TP".into(),
                    ))
                }
            },
            _ => Err(SwarmError::Internal(
                "TP not supported for non-Dense layers".into(),
            )),
        }?;

        Ok(result)
    }
}

/// `SWARMLLM_BATCH_DECODE=0`: every request of a batch runs by itself. The A/B
/// of sharing a pass at all, and a switch to turn off the path every computer
/// that serves several people takes. Read once.
fn every_request_by_itself() -> bool {
    static APART: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *APART.get_or_init(|| std::env::var("SWARMLLM_BATCH_DECODE").as_deref() == Ok("0"))
}

/// One request's streams once `words` has joined them, and what its state is to
/// keep of the step (`WordGroups::join`). `tokens` is `None` only where a
/// path forgot them: refused rather than run without the table.
fn join_word_groups(
    words: &super::WordGroups,
    streams: &Tensor,
    tokens: Option<&[u32]>,
    state: Option<&crate::inference::layers::SsmState>,
    index_pos: usize,
) -> Result<(Tensor, Tensor), SwarmError> {
    let Some(tokens) = tokens else {
        return Err(SwarmError::Internal(
            "a layer that reads a table of word groups was handed no tokens".into(),
        ));
    };
    words
        .join(streams, tokens, state, index_pos)
        .map_err(|e| SwarmError::Internal(format!("word groups: {e}")))
}

/// Why a decode step through this feed-forward may NOT be captured, if it may
/// not. A mixture-of-experts layer whose experts are stacked on the card
/// (`MoeFfn::experts_on_the_card`) routes, sorts and multiplies on the card: no
/// host copy, no memset into memory the capture allocates (the one-row
/// `moe_gemm_gguf` takes its scratch with `cudaMallocAsync`, which becomes a
/// graph memory node and updates like candle's own, #221). Every other MoE path
/// copies the router's scores to the host ([`crate::inference::layers::MoeFfn`]'s
/// `route`) — experts kept in the machine's memory (#138 (3)), and the card's
/// per-expert fallback — and a copy inside a capture is refused.
fn ffn_capture_ineligibility(ffn: &FfnVariant) -> Option<&'static str> {
    match ffn {
        FfnVariant::Dense(_) => None,
        FfnVariant::MoE(moe) if moe.stacked.is_some() => None,
        // A layer with an expert bank places, copies and multiplies on the
        // card for every captured width (`cuda_graph::MAX_POSITIONS` is
        // `moe_bank::BANK_MOST_TOKENS`, asserted there) — no host round trip
        // (#366 (5)).
        FfnVariant::MoE(moe) if moe.bank.is_some() => None,
        FfnVariant::MoE(moe) if moe.experts_on_the_processor() => {
            Some("a mixture-of-experts layer keeps its experts in the machine's memory")
        }
        FfnVariant::MoE(_) => {
            Some("a mixture-of-experts layer routes its experts on the processor")
        }
    }
}

/// The attention masks one forward's layers read: the causal mask, and — where
/// a sliding window keeps keys out (#278) — the windowed mask beside it, over
/// the keys `LayerWeights::keys_in_window` leaves that layer. Built once per
/// forward ([`SplitModel::attention_masks`]); they cross a device boundary
/// together, with the activation.
#[derive(Clone, Default)]
struct ForwardMasks {
    causal: Option<Tensor>,
    windowed: Option<Tensor>,
}

impl ForwardMasks {
    /// The mask `lw` reads: the windowed one for a windowed layer while its
    /// window binds, the causal one otherwise.
    fn for_layer(&self, lw: &LayerWeights) -> Option<&Tensor> {
        match (&self.windowed, lw.sliding_window) {
            (Some(windowed), Some(_)) => Some(windowed),
            _ => self.causal.as_ref(),
        }
    }

    fn to_device(&self, target: &Device) -> CandleResult<Self> {
        let move_one = |m: &Option<Tensor>| m.as_ref().map(|t| t.to_device(target)).transpose();
        Ok(Self {
            causal: move_one(&self.causal)?,
            windowed: move_one(&self.windowed)?,
        })
    }
}

/// The last key a query at absolute position `query` may see: itself, or —
/// inside a picture whose rows attend both ways (#115 (2b)) — that picture's
/// last row. llama.cpp decodes such a picture as one batch with causal
/// attention off, so each row sees every row of it and everything before it.
fn last_key_seen(query: usize, spans: &[std::ops::Range<usize>]) -> usize {
    spans
        .iter()
        .find(|s| s.contains(&query))
        .map_or(query, |s| s.end - 1)
}

/// The additive causal mask: `0.0` where a query may attend, `-inf` where it
/// may not, for `query_len` queries that are the LAST of `kv_len` keys (the
/// first `kv_len - query_len` are prefix every query sees). `spans` are the
/// pictures whose rows attend both ways ([`last_key_seen`]); empty is the
/// plain causal mask.
fn causal_mask_with_spans(
    query_len: usize,
    kv_len: usize,
    spans: &[std::ops::Range<usize>],
    device: &Device,
) -> CandleResult<Tensor> {
    // Caller contract: kv_len = prefix_len + query_len, so kv_len >= query_len.
    // The call sites derive kv_len as kv_offset + seq_len, but assert
    // defensively in case a future edit changes the math — bare usize
    // subtraction would silently wrap in release mode.
    debug_assert!(
        kv_len >= query_len,
        "causal_mask contract: kv_len ({}) must be >= query_len ({})",
        kv_len,
        query_len
    );
    let offset = kv_len - query_len;
    let mask: Vec<f32> = (0..query_len)
        .flat_map(|i| {
            let last = last_key_seen(offset + i, spans);
            (0..kv_len).map(move |j| if j > last { f32::NEG_INFINITY } else { 0.0 })
        })
        .collect();
    Tensor::from_slice(&mask, (query_len, kv_len), device)
}

/// The additive mask of a windowed layer (#278): `query_len` queries after
/// `offset` cached positions, over the keys from `start`
/// (`layers::window_start`) to the end. A query at `p` sees a key at `k` when
/// `k <= p` and `p - k < window` — llama.cpp's `LLAMA_SWA_TYPE_STANDARD`
/// (`llama_hparams::is_masked_swa`). Inside a picture in `spans` it also sees
/// the picture's later rows ([`last_key_seen`]); the window still bounds the
/// keys before it, as llama.cpp's `LLAMA_NON_CAUSAL_TYPE_ALL` does.
fn window_mask(
    query_len: usize,
    offset: usize,
    window: usize,
    start: usize,
    spans: &[std::ops::Range<usize>],
    device: &Device,
) -> CandleResult<Tensor> {
    let keys = offset + query_len - start;
    let mask: Vec<f32> = (0..query_len)
        .flat_map(|i| {
            let query = offset + i;
            let last = last_key_seen(query, spans);
            (start..start + keys).map(move |key| {
                if key > last || (key <= query && query - key >= window) {
                    f32::NEG_INFINITY
                } else {
                    0.0
                }
            })
        })
        .collect();
    Tensor::from_slice(&mask, (query_len, keys), device)
}

/// One dense layer's forward, from the residual stream to the residual stream.
/// `on_card` runs a processor layer's copy readied on the card
/// ([`LayerOnTheCard`], #138 (1c)) — the same steps, its cache kept where it
/// lives.
#[allow(clippy::too_many_arguments)]
fn dense_layer(
    lw: &LayerWeights,
    on_card: Option<&LayerOnTheCard>,
    hidden: Residual,
    mask: Option<&Tensor>,
    index_pos: usize,
    cache: &mut Option<LayerKv>,
    max_seq_len: usize,
    kv_reserve: usize,
    lora_param: Option<(&LoraAdapter, usize)>,
    per_layer_input: Option<&Tensor>,
) -> Result<Residual, SwarmError> {
    let lw = on_card.map_or(lw, |c| &c.weights);
    // The previous layer's closing residual add is resolved
    // HERE, fused into this norm — see `inference::residual_norm`.
    let (residual, x) = crate::inference::prof::timed!(
        crate::inference::prof::Stage::Norms,
        hidden.add_norm(&lw.attention_norm)
    )
    .map_err(|e| SwarmError::Internal(format!("attn_norm: {e}")))?;
    let mut attn = match on_card {
        Some(c) => c.forward_attn(&x, mask, index_pos, cache, max_seq_len, kv_reserve),
        None => lw.forward_attn(
            &x,
            mask,
            index_pos,
            cache,
            max_seq_len,
            kv_reserve,
            lora_param,
        ),
    }
    .map_err(|e| SwarmError::Internal(format!("attn: {e}")))?;
    // Gemma 2 post-attention norm: normalize before residual add
    if let Some(ref post_norm) = lw.post_attention_norm {
        attn = post_norm
            .forward(&attn)
            .map_err(|e| SwarmError::Internal(format!("post_attn_norm: {e}")))?;
    }
    let (residual, x) = crate::inference::prof::timed!(
        crate::inference::prof::Stage::Norms,
        Residual::pending(attn, residual).add_norm(&lw.ffn_norm)
    )
    .map_err(|e| SwarmError::Internal(format!("ffn_norm: {e}")))?;
    let mut x = lw
        .ffn
        .forward(&x, &residual, lora_param)
        .map_err(|e| SwarmError::Internal(format!("ffn: {e}")))?;
    // Gemma 2 post-FFN norm: normalize before residual add
    if let Some(ref post_norm) = lw.post_ffw_norm {
        x = post_norm
            .forward(&x)
            .map_err(|e| SwarmError::Internal(format!("post_ffw_norm: {e}")))?;
    }
    // Not added here: the next norm point takes this sum
    // (`Residual::add_norm`), fused on CUDA.
    scaled_output(lw, Residual::pending(x, residual), per_layer_input)
}

/// Layer `layer`'s slice of this forward's per-layer inputs — `None` for a
/// model without them.
fn per_layer_input(inputs: Option<&Tensor>, layer: usize) -> Result<Option<Tensor>, SwarmError> {
    inputs
        .map(|t| super::per_layer::layer_input(t, layer))
        .transpose()
        .map_err(|e| SwarmError::Internal(format!("layer {layer}'s per-layer input: {e}")))
}

/// A layer's output with its per-layer embedding added
/// ([`LayerWeights::per_layer_embedding`], Gemma 4 E2B/E4B, from this
/// forward's `per_layer_input` for the layer), then times its
/// [`LayerWeights::output_scale`] (Gemma 4) — llama.cpp `models/gemma4.cpp`'s
/// order, both after the feed-forward's residual add. The sum is taken here
/// for such a layer, and left to the next norm point for every other. Every
/// dense layer's path ends here, so none can skip the embedding.
fn scaled_output(
    lw: &LayerWeights,
    out: Residual,
    per_layer_input: Option<&Tensor>,
) -> Result<Residual, SwarmError> {
    if lw.per_layer_embedding.is_none() && lw.output_scale.is_none() {
        return Ok(out);
    }
    crate::inference::prof::timed!(
        crate::inference::prof::Stage::LayerOutput,
        scaled_output_of(lw, out, per_layer_input)
    )
}

/// [`scaled_output`] for a layer that has an embedding or a scale.
fn scaled_output_of(
    lw: &LayerWeights,
    out: Residual,
    per_layer_input: Option<&Tensor>,
) -> Result<Residual, SwarmError> {
    let out = match (&lw.per_layer_embedding, per_layer_input) {
        (None, _) => out,
        (Some(embedding), Some(input)) => out
            .into_tensor()
            .and_then(|sum| {
                let input = super::per_layer::beside(input, &sum)?;
                embedding.forward(&sum, &input)
            })
            .map(Residual::Ready)
            .map_err(|e| SwarmError::Internal(format!("per-layer embedding: {e}")))?,
        (Some(_), None) => {
            return Err(SwarmError::Internal(
                "a layer reads a per-layer input this forward did not build".into(),
            ))
        }
    };
    match lw.output_scale {
        None => Ok(out),
        Some(scale) => out
            .into_tensor()
            .and_then(|x| x * scale)
            .map(Residual::Ready)
            .map_err(|e| SwarmError::Internal(format!("layer output scale: {e}"))),
    }
}

/// [`dense_layer`] for a processor layer run whole on `card` for a prompt
/// chunk (#138 (1c)). Anything the card refuses — out of its memory, most
/// likely — runs the layer on the processor from the same input, its cache cut
/// back to where it stood, exactly as it ran before the card was offered.
/// Answers the mask on the device the layer finished on, which the next
/// layer's move reads.
#[allow(clippy::too_many_arguments)]
fn dense_layer_on_the_card(
    lw: &LayerWeights,
    card: &Device,
    hidden: Residual,
    masks: ForwardMasks,
    index_pos: usize,
    seq_len: usize,
    cache: &mut Option<LayerKv>,
    max_seq_len: usize,
    kv_reserve: usize,
    per_layer_input: Option<&Tensor>,
) -> Result<(Residual, ForwardMasks), SwarmError> {
    // A forward from position 0 starts the cache over, whatever it held. A
    // layer reading another's cache (`kv_source`) wrote nothing to cut back —
    // the cache it was handed is that layer's, already this forward's.
    let held = match cache.as_ref() {
        _ if lw.kv_source.is_some() => None,
        Some(c) if index_pos > 0 => Some(c.current_seq_len()),
        _ => Some(0),
    };
    let tried = LayerOnTheCard::of(lw, card, index_pos, seq_len)
        .map_err(|e| SwarmError::Internal(format!("layer to the card: {e}")))
        .and_then(|on_card| {
            dense_layer(
                lw,
                Some(&on_card),
                hidden.clone(),
                masks.for_layer(lw),
                index_pos,
                cache,
                max_seq_len,
                kv_reserve,
                None,
                per_layer_input,
            )
        });
    let e = match tried {
        Ok(h) => {
            note_a_layer_ran_on_the_card();
            return Ok((h, masks));
        }
        Err(e) => e,
    };
    let (hidden, masks) = back_to_the_processor(&e, cache, held, hidden, masks)?;
    let h = dense_layer(
        lw,
        None,
        hidden,
        masks.for_layer(lw),
        index_pos,
        cache,
        max_seq_len,
        kv_reserve,
        None,
        per_layer_input,
    )?;
    Ok((h, masks))
}

/// What a processor-held layer the card refused is run again from: its input
/// and mask on the processor, its cache cut back to the `held` positions it
/// had.
fn back_to_the_processor(
    refused: &SwarmError,
    cache: &mut Option<LayerKv>,
    held: Option<usize>,
    hidden: Residual,
    masks: ForwardMasks,
) -> Result<(Residual, ForwardMasks), SwarmError> {
    note_a_layer_stayed_on_the_processor(refused);
    if let (Some(c), Some(held)) = (cache.as_mut(), held) {
        c.truncate(held);
    }
    let hidden = hidden
        .into_tensor()
        .and_then(|t| t.to_device(&Device::Cpu))
        .map_err(|e| SwarmError::Internal(format!("activation back to the processor: {e}")))?;
    let masks = masks
        .to_device(&Device::Cpu)
        .map_err(|e| SwarmError::Internal(format!("mask back to the processor: {e}")))?;
    Ok((Residual::Ready(hidden), masks))
}

/// What a Qwen 3.5 layer's forward reads besides its weights, its rows and
/// what the conversation keeps in it.
#[derive(Clone, Copy)]
struct Qwen35Step<'a> {
    index_pos: usize,
    max_seq_len: usize,
    kv_reserve: usize,
    /// The step's tokens, for a layer that reads the table of word groups.
    word_ids: Option<&'a [u32]>,
    /// Where the attention's cache is kept, when that is not where the layer
    /// runs.
    cache_home: Option<&'a Device>,
}

/// One Qwen 3.5 layer's forward, attention or recurrent, from the residual
/// stream to the residual stream. `keep` is shown what its first half reads.
fn qwen35_layer(
    layer: &LayerVariant,
    hidden: Residual,
    mask: Option<&Tensor>,
    step: &Qwen35Step<'_>,
    cache: &mut Option<LayerKv>,
    state: &mut Option<SsmState>,
    keep: &mut dyn FnMut(&Tensor) -> Result<(), SwarmError>,
) -> Result<Residual, SwarmError> {
    let failed = |what: &str, e: candle_core::Error| SwarmError::Internal(format!("{what}: {e}"));
    let (ffn, norm, post_norm) = match layer {
        LayerVariant::Qwen35Attn {
            ffn,
            attention_norm,
            post_attention_norm,
            ..
        }
        | LayerVariant::Qwen35Ssm {
            ffn,
            attention_norm,
            post_attention_norm,
            ..
        } => (ffn, attention_norm, post_attention_norm),
        _ => {
            return Err(SwarmError::Internal(
                "not a layer of the Qwen 3.5 kinds".into(),
            ))
        }
    };
    let mut hidden = hidden;
    let mut beside = None;
    if let LayerVariant::Qwen35Ssm {
        words: Some(words), ..
    } = layer
    {
        let streams = hidden.into_tensor().map_err(SwarmError::internal)?;
        let (joined, kept) = join_word_groups(
            words,
            &streams,
            step.word_ids,
            state.as_ref(),
            step.index_pos,
        )?;
        hidden = Residual::Ready(joined);
        beside = Some(kept);
    }
    let (joins, x) = norm.read(hidden).map_err(|e| failed("q35_norm", e))?;
    keep(&x)?;
    let out = match layer {
        LayerVariant::Qwen35Attn { weights, .. } => weights
            .forward_attn(
                &x,
                mask,
                step.index_pos,
                cache,
                step.cache_home,
                step.max_seq_len,
                step.kv_reserve,
            )
            .map_err(|e| failed("q35_attn", e))?,
        LayerVariant::Qwen35Ssm { weights, .. } => weights
            .forward_deltanet(&x, beside.as_ref(), state, step.index_pos)
            .map_err(|e| failed("q35_deltanet", e))?,
        _ => unreachable!("matched above"),
    };
    let (joins, normed) = joins
        .with(out)
        .and_then(|h| post_norm.read(h))
        .map_err(|e| failed("q35_post_norm", e))?;
    let ffn_out = ffn
        .forward(&normed, joins.before(), None)
        .map_err(|e| failed("q35_ffn", e))?;
    joins.with(ffn_out).map_err(SwarmError::internal)
}

/// [`dense_layer_on_the_card`] for a Qwen 3.5 layer: whole on `card` for a
/// prompt chunk, its attention cache kept at home and its recurrent state LENT
/// (`SsmState::lent_to`), so a chunk the card refuses — at the layer's last
/// product, or as its state comes home — runs on the processor from what the
/// conversation held before it.
#[allow(clippy::too_many_arguments)]
fn qwen35_layer_on_the_card(
    layer: &LayerVariant,
    card: &Device,
    hidden: Residual,
    masks: ForwardMasks,
    seq_len: usize,
    step: &Qwen35Step<'_>,
    cache: &mut Option<LayerKv>,
    state: &mut Option<SsmState>,
    keep: &mut dyn FnMut(&Tensor) -> Result<(), SwarmError>,
) -> Result<(Residual, ForwardMasks), SwarmError> {
    let from = step.index_pos;
    let held = cache.as_ref().filter(|_| from > 0);
    let held = Some(held.map_or(0, |c| c.current_seq_len()));
    let home = Device::Cpu;
    let mut on_the_card = || -> Result<Residual, SwarmError> {
        let moving =
            |e: candle_core::Error| SwarmError::Internal(format!("layer to the card: {e}"));
        let readied = layer.readied_on(card, from + seq_len).map_err(moving)?;
        let mut lent = match state.as_mut().filter(|_| from > 0) {
            None => None,
            Some(own) => {
                own.follow(&home).map_err(moving)?;
                Some(own.lent_to(card).map_err(moving)?)
            }
        };
        let there = Qwen35Step {
            cache_home: Some(&home),
            ..*step
        };
        let out = qwen35_layer(
            &readied,
            hidden.clone(),
            masks.causal.as_ref(),
            &there,
            cache,
            &mut lent,
            keep,
        )?;
        if let Some(stepped) = lent {
            SsmState::bring_home(state, stepped, from, &home)
                .map_err(|e| SwarmError::Internal(format!("recurrent state home: {e}")))?;
        }
        Ok(out)
    };
    let e = match on_the_card() {
        Ok(h) => {
            note_a_layer_ran_on_the_card();
            return Ok((h, masks));
        }
        Err(e) => e,
    };
    let (hidden, masks) = back_to_the_processor(&e, cache, held, hidden, masks)?;
    let mask = masks.causal.as_ref();
    let h = qwen35_layer(layer, hidden, mask, step, cache, state, keep)?;
    Ok((h, masks))
}

#[cfg(test)]
thread_local! {
    /// Processor-held layers that read a prompt chunk whole on the card in this
    /// thread — how a test tells one that ran there from one refused, whatever
    /// the test beside it does.
    static LAYERS_RUN_WHOLE_ON_THE_CARD: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn layers_run_whole_on_the_card() -> usize {
    LAYERS_RUN_WHOLE_ON_THE_CARD.with(std::cell::Cell::get)
}

/// Logged once per process: a processor-held layer has read a prompt chunk
/// whole on the card (#138 (1c)) — the mechanism fired.
fn note_a_layer_ran_on_the_card() {
    #[cfg(test)]
    LAYERS_RUN_WHOLE_ON_THE_CARD.with(|n| n.set(n.get() + 1));
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            min_tokens = crate::inference::layers::PROMPT_ON_CARD_MIN_TOKENS,
            "DIAG: a processor-held layer read a prompt chunk whole on the card"
        )
    });
}

/// Logged where it begins a hold (`layers::prompt_card_hold`): a
/// processor-held layer could not read its prompt chunk on the card and the
/// processor ran it.
fn note_a_layer_stayed_on_the_processor(e: &SwarmError) {
    if let Some(narrow_for_min) =
        crate::inference::layers::prompt_card_hold::note_prompt_card_fallback()
    {
        tracing::warn!(
            error = %e,
            narrow_for_min,
            "DIAG: a processor-held layer could not read a prompt chunk on the card; the processor ran it"
        );
    }
}

/// Whether a forward that failed with `e` is a flow's step the card ran out of
/// memory for, with its caches where they began
/// (`SplitModel::a_flows_step_without_room`): it `flows`, ran `on_card`, the
/// error is the card's out-of-memory (`worker_ipc::permanent_gpu_failure` →
/// `OutOfMemory`, the reading that would pin the model) and the request's
/// caches hold as many positions as before, in place — as
/// [`worth_running_again`] reads them.
fn refused_for_room_in_a_flow(
    e: &SwarmError,
    flows: bool,
    on_card: bool,
    held_before: Option<usize>,
    held_after: Option<usize>,
) -> bool {
    use crate::inference::worker_ipc::{permanent_gpu_failure, PermanentGpuFailure};
    flows
        && on_card
        && held_before.is_some()
        && held_before == held_after
        && permanent_gpu_failure(&e.to_string()) == Some(PermanentGpuFailure::OutOfMemory)
}

/// The refusal a flow's step the card had no room for answers with
/// (`SplitModel::a_flows_step_without_room`), `card` the clause saying what
/// the card held (`kv_budget::what_the_card_held`, empty where unread): the
/// phrase the requester narrows a flow by ([`crate::error::NO_ROOM_TO_CONTINUE`])
/// and no word `worker_ipc::worker_error_is_fatal` reads.
fn a_flows_refusal_for_room(card: &str) -> SwarmError {
    SwarmError::LocalMemoryUnavailable(format!(
        "{} (the graphics card had no room left for this step of a flow{card}). A flow that \
         keeps fewer rows ahead still fits.",
        crate::error::NO_ROOM_TO_CONTINUE,
    ))
}

/// `SWARMLLM_FAULT_FLOW_OUT_OF_MEMORY_AT=<n>`: the `n`th flowing forward this
/// worker runs on a card (counted from 1) fails before it runs, as the card's
/// out-of-memory does — the far end in Australia's, 87 forwards into a flow
/// (#530) — so a rig sees `SplitModel::a_flows_step_without_room` fire end to
/// end. Unset in production. Read once.
fn fault_flow_out_of_memory() -> bool {
    static AT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    static RUN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let Some(at) = *AT.get_or_init(|| {
        let at = std::env::var("SWARMLLM_FAULT_FLOW_OUT_OF_MEMORY_AT")
            .ok()?
            .trim()
            .parse()
            .ok()?;
        tracing::warn!(
            at,
            "FAULT: a flowing forward will fail as the card's out-of-memory \
             (SWARMLLM_FAULT_FLOW_OUT_OF_MEMORY_AT)"
        );
        Some(at)
    }) else {
        return false;
    };
    RUN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1 == at
}

/// Whether a flow's step the card ran out of memory for is refused for room
/// (`SplitModel::a_flows_step_without_room`): yes unless
/// `SWARMLLM_FLOW_OUT_OF_MEMORY=fatal`, the A/B. Read once.
fn flow_out_of_memory_refuses() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_FLOW_OUT_OF_MEMORY").as_deref() != Ok("fatal"))
}

/// Whether a forward that failed with `e` is run once more after the card's
/// saved prompts are let go (`SplitModel::forward_inner_impl`, FUTURE_WORK
/// #367 (d) (3b)): it ran on a card, the error is the one that would pin the
/// model to the processor for want of memory
/// (`worker_ipc::permanent_gpu_failure` → `OutOfMemory`, the same reading the
/// pool takes), and the request's caches hold as many positions as before the
/// forward, in place (`KvCacheStore::positions_in_place`) — or the second run
/// would read a different conversation, or index the empty lists of one a
/// failed step could not put back. `SWARMLLM_FORWARD_RERUN=0`: never.
fn worth_running_again(
    e: &SwarmError,
    on_card: bool,
    held_before: Option<usize>,
    held_after: Option<usize>,
) -> bool {
    use crate::inference::worker_ipc::{permanent_gpu_failure, PermanentGpuFailure};
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    on_card
        && held_before.is_some()
        && held_before == held_after
        && *ON.get_or_init(|| std::env::var("SWARMLLM_FORWARD_RERUN").as_deref() != Ok("0"))
        && permanent_gpu_failure(&e.to_string()) == Some(PermanentGpuFailure::OutOfMemory)
}

/// Put one request's caches back into the store, cut to where a failed step
/// began, so the step costs the step and not the conversation — the ONE error
/// arm of both forwards (`forward_inner_body`, and `forward_batch_body` per
/// item). Dropping them with the error left the store holding an entry with no
/// layers at all; a refused CUDA graph capture re-runs its step on what is put
/// back here (`forward_decode_as_graph`), and so does a forward the card ran
/// out of memory for ([`worth_running_again`]).
///
/// `kv_offset` is the caches' own length before the step (the first cache the
/// segment holds), `index_pos` the step's position, the target only where the
/// segment holds no cache. A recurrent state is put back to that ONE position
/// when every layer's can be — a card keeps the state each step read
/// (`SsmState`) — because `index_pos` and `kv_offset` have disagreed before
/// (`docs/invariants/inference.md`), and two targets would leave the state and
/// the caches apart. A sliding-window cache the step slid past that position
/// cannot be cut back to it (`LayerKv::can_truncate_to`). Either way, nothing is
/// put back: the store's entry stays empty, `KvCacheStore::positions_in_place`
/// reads `None`, no rerun reads a history it no longer holds and a later forward
/// is refused ([`conversation_lost`]). A step from position 0 always goes back:
/// a window slides only on a later append, and a recurrent state made in the
/// step keeps the zero state it read (`SsmState::advance`). `Err` carries a
/// recurrent state's own failure to rewind.
fn put_back_where_the_step_began(
    kv_cache_store: &KvCacheStore,
    cache_key: &str,
    num_layers: usize,
    mut layer_kv_caches: Vec<Option<LayerKv>>,
    mut layer_ssm_states: Vec<Option<SsmState>>,
    kv_offset: usize,
    index_pos: usize,
) -> Result<(), String> {
    let back_to = if layer_kv_caches.iter().any(Option::is_some) {
        kv_offset
    } else {
        index_pos
    };
    let states_rewind = layer_ssm_states
        .iter()
        .flatten()
        .all(|s| s.can_rewind_to(back_to));
    let caches_cut = layer_kv_caches
        .iter()
        .flatten()
        .all(|c| c.can_truncate_to(kv_offset));
    if !(states_rewind && caches_cut) {
        return Ok(());
    }
    // To the step's start: a swap, never a replay.
    for state in layer_ssm_states.iter_mut().flatten() {
        state.rewind_to(back_to).map_err(|lost| lost.to_string())?;
    }
    for cache in layer_kv_caches.iter_mut().flatten() {
        cache.truncate(kv_offset);
    }
    let mut entry = kv_cache_store.get_or_create_keyed(cache_key, num_layers);
    entry.layers = layer_kv_caches;
    entry.ssm_states = layer_ssm_states;
    Ok(())
}

/// The refusal of a forward whose request's caches a failed step took and
/// could not put back (`KvCacheEntry::holds_every_layer`): the conversation is
/// gone from this computer, and the forward would index its empty lists.
fn conversation_lost(request_id: &str) -> SwarmError {
    SwarmError::Inference(format!(
        "this computer no longer holds request {request_id}'s conversation: an earlier step \
         failed part-way and its caches could not be put back where it began"
    ))
}

#[cfg(test)]
mod put_back_tests {
    use super::{put_back_where_the_step_began, KvCacheStore, LayerKv};
    use crate::inference::layers::append_to_cache;
    use crate::inference::split::kv_cache::KvStorage;
    use candle_core::{DType, Device, Tensor};

    /// A cache fed `positions`, `chunk` at a time — windowed (and sliding) if asked.
    fn cache(positions: usize, chunk: usize, window: Option<usize>) -> LayerKv {
        let mut slot = None;
        let mut pos = 0;
        while pos < positions {
            let len = chunk.min(positions - pos);
            let k = Tensor::zeros((1usize, 1, len, 4), DType::F32, &Device::Cpu).unwrap();
            // A 128-position context, as the cache's own window tests: the
            // slide is sized against it.
            append_to_cache(&mut slot, &k, &k, pos, KvStorage::F32, 128, 0, window).unwrap();
            pos += len;
        }
        slot.unwrap()
    }

    fn store() -> KvCacheStore {
        KvCacheStore::new(std::time::Duration::from_secs(60))
    }

    /// What a forward does before its step: take the request's lists out of
    /// its entry, leaving the entry empty while the step runs.
    fn taken(store: &KvCacheStore, key: &str, num_layers: usize) {
        let mut entry = store.get_or_create_keyed(key, num_layers);
        std::mem::take(&mut entry.layers);
        std::mem::take(&mut entry.ssm_states);
    }

    /// A failed step's caches go back cut to where the step began — what a
    /// refused capture and a forward run again (#367 (d) (3b), (3c)) read.
    #[test]
    fn a_failed_steps_caches_go_back_cut_to_where_it_began() {
        let store = store();
        let key = KvCacheStore::cache_key("m", "r");
        let layers = vec![Some(cache(10, 1, None)), Some(cache(10, 1, None))];
        put_back_where_the_step_began(&store, &key, 2, layers, vec![None, None], 9, 9).unwrap();
        assert_eq!(store.request_positions("m", "r"), 9);
    }

    /// A window the step slid past where it began cannot be cut back there:
    /// nothing goes back, so the request's caches read as not in place and no
    /// rerun reads keys the window has lost. A start it still answers goes back.
    #[test]
    fn a_window_slid_past_the_steps_start_is_not_put_back() {
        let slid = cache(400, 7, Some(4));
        let serves = slid.serves_from();
        assert!(serves > 0, "the window slid");
        let store = store();
        let key = KvCacheStore::cache_key("m", "r");
        taken(&store, &key, 1);
        put_back_where_the_step_began(&store, &key, 1, vec![Some(slid)], vec![None], serves - 1, 0)
            .unwrap();
        assert_eq!(
            store.positions_in_place("m", "r", 1),
            None,
            "nothing put back"
        );

        let slid = cache(400, 7, Some(4));
        let serves = slid.serves_from();
        put_back_where_the_step_began(&store, &key, 1, vec![Some(slid)], vec![None], serves, 0)
            .unwrap();
        assert_eq!(store.positions_in_place("m", "r", 1), Some(serves));
    }

    /// A step from position 0 always goes back: a first chunk far wider than
    /// its window has not slid (a window slides on a LATER append), so its
    /// caches cut back to 0 and the entry is in place — a rerun of a prompt's
    /// first chunk reads the start, never an emptied entry. The put-back's doc
    /// comment rests on this.
    #[test]
    fn a_first_chunk_wider_than_its_window_still_goes_back_to_the_start() {
        let wide = cache(400, 400, Some(4));
        assert!(wide.can_truncate_to(0), "a first chunk does not slide");
        let store = store();
        let key = KvCacheStore::cache_key("m", "r");
        taken(&store, &key, 2);
        put_back_where_the_step_began(
            &store,
            &key,
            2,
            vec![Some(wide), None],
            vec![None, None],
            0,
            0,
        )
        .unwrap();
        assert_eq!(store.positions_in_place("m", "r", 2), Some(0));
    }
}

#[cfg(test)]
mod forward_rerun_tests {
    use super::worth_running_again;
    use crate::error::SwarmError;

    /// The text a card's refusal reaches the executor as (candle wraps
    /// cudarc's `DriverError`; the layer names the op) — read off the
    /// fault-switch rig's log, 2026-11-06.
    fn ran_out() -> SwarmError {
        SwarmError::Internal(
            r#"attn: DriverError(CUDA_ERROR_OUT_OF_MEMORY, "out of memory")"#.into(),
        )
    }

    #[test]
    fn a_card_that_ran_out_with_the_caches_where_they_began_runs_again() {
        assert!(worth_running_again(
            &ran_out(),
            true,
            Some(3_000),
            Some(3_000)
        ));
        assert!(
            worth_running_again(&ran_out(), true, Some(0), Some(0)),
            "a prompt's first chunk"
        );
    }

    #[test]
    fn a_forward_is_never_run_again_on_a_cache_it_moved_or_lost() {
        assert!(
            !worth_running_again(&ran_out(), true, Some(3_000), Some(3_001)),
            "an error after the write-back left the caches advanced"
        );
        assert!(
            !worth_running_again(&ran_out(), true, Some(3_000), None),
            "a recurrent state that could not be rewound was dropped with its caches"
        );
        assert!(
            !worth_running_again(&ran_out(), true, Some(0), None),
            "a first chunk left with its lists taken out: read as 0 positions, the rerun \
             indexed the empty lists"
        );
        assert!(
            !worth_running_again(&ran_out(), true, None, None),
            "an entry already emptied when the forward began is never run again, whatever it \
             reads after"
        );
    }

    #[test]
    fn only_a_card_out_of_memory_is_run_again() {
        assert!(
            !worth_running_again(&ran_out(), false, Some(10), Some(10)),
            "not on a card"
        );
        let other = SwarmError::Internal("attn: shape mismatch".into());
        assert!(!worth_running_again(&other, true, Some(10), Some(10)));
        let no_room = SwarmError::Internal(format!(
            "{}: out of memory for the cache",
            crate::inference::worker_ipc::NO_KV_CACHE_ROOM_MARKER
        ));
        assert!(
            !worth_running_again(&no_room, true, Some(10), Some(10)),
            "the loader's own no-room verdict is not a refusal a rerun can meet"
        );
    }

    /// A flow's step the card ran out of memory for, its caches where they
    /// began, is refused for room — and nothing else is: a check that does not
    /// flow, a processor's step, another error, or caches the step moved or
    /// lost keep the error as it was.
    #[test]
    fn only_a_flows_step_the_card_had_no_room_for_is_refused_for_room() {
        use super::refused_for_room_in_a_flow as refused;
        assert!(refused(&ran_out(), true, true, Some(3_000), Some(3_000)));
        assert!(
            !refused(&ran_out(), false, true, Some(3_000), Some(3_000)),
            "no flow"
        );
        assert!(
            !refused(&ran_out(), true, false, Some(3_000), Some(3_000)),
            "the processor"
        );
        assert!(
            !refused(&ran_out(), true, true, Some(3_000), Some(3_001)),
            "caches moved"
        );
        assert!(
            !refused(&ran_out(), true, true, Some(3_000), None),
            "caches lost"
        );
        assert!(
            !refused(&ran_out(), true, true, None, None),
            "nothing held before"
        );
        let illegal = SwarmError::Internal("cuda error: an illegal memory access".into());
        assert!(
            !refused(&illegal, true, true, Some(3_000), Some(3_000)),
            "another error"
        );
    }

    /// The refusal reads as every reader must read it, with the card's clause
    /// and without: not fatal and pinning nothing at the worker, and — flattened
    /// as `handle_forward` flattens it, then read back as the requester reads a
    /// peer's words (`reclassify_flattened_error`) — a refusal for room to
    /// continue, the one error a flow narrows by (`dsd_flow::note_flow_refused_for_room`).
    #[test]
    fn a_flows_refusal_for_room_narrows_the_flow_and_recycles_no_worker() {
        use crate::inference::worker_ipc::{permanent_gpu_failure, worker_error_is_fatal};
        let card = crate::inference::split::kv_budget::card_when_it_ran_out(
            crate::inference::split::kv_budget::CardThen {
                driver_free: 64 << 20,
                total: 12_288 << 20,
                pool: Some(crate::inference::cuda_pool::PoolUsage {
                    reserved: 11_000 << 20,
                    used: 10_590 << 20,
                }),
                caches: 1_300 << 20,
                saved_prompts: 200 << 20,
                graphs_mb: Some(32),
                refusals: Some(crate::inference::cuda_pool::Refusals {
                    last_bytes: 12 << 20,
                    for_good: 1,
                    asked_again: 1,
                    granted: 0,
                    borrowed: 1,
                    borrowed_granted: 0,
                    mmq_short_of_room: 1,
                }),
                long_lived_idle: Some(300 << 20),
            },
        );
        for clause in ["", card.as_str()] {
            let refusal = super::a_flows_refusal_for_room(clause);
            let words = refusal.to_string();
            assert!(!worker_error_is_fatal(&words), "{words}");
            assert_eq!(permanent_gpu_failure(&words), None, "{words}");
            assert!(crate::error::refused_room_to_continue(&refusal), "{words}");
            let flattened = format!("Forward speculative verify (pre-embedded): {refusal}");
            let read_back = crate::error::reclassify_flattened_error(&flattened)
                .expect("a class read back off the words");
            assert!(
                crate::error::refused_room_to_continue(&read_back),
                "{flattened}"
            );
        }
    }
}

#[cfg(test)]
mod context_window_tests {
    use super::window_overflow_is_a_finished_reply;

    /// A decode step reaching the wall is a reply that finished for length.
    #[test]
    fn one_position_into_an_existing_conversation_is_a_finished_reply() {
        assert!(window_overflow_is_a_finished_reply(1, 255));
    }

    /// A prompt too long to start is the caller's, and keeps its 400.
    #[test]
    fn a_prompt_that_does_not_fit_is_not_a_finished_reply() {
        assert!(
            !window_overflow_is_a_finished_reply(4096, 0),
            "prefill overflow is the caller's to fix"
        );
        assert!(
            !window_overflow_is_a_finished_reply(512, 1024),
            "a CHUNK of a prompt is still a prompt, not a generated reply"
        );
        assert!(
            !window_overflow_is_a_finished_reply(1, 0),
            "a single-token prompt at position 0 has generated nothing"
        );
    }
}

#[cfg(test)]
mod window_mask_tests {
    use super::window_mask;
    use crate::inference::layers::window_start;
    use candle_core::Device;

    /// The windowed mask cell by cell against llama.cpp's rule
    /// (`LLAMA_SWA_TYPE_STANDARD`: a key at `k` is hidden from a query at `p`
    /// when `p - k >= window`), and the keys it leaves out are keys no query
    /// of the forward may see — cutting them off loses nothing, and the first
    /// query sees the first key kept.
    #[test]
    fn the_window_mask_is_llama_cpps_standard_rule() {
        let window = 3;
        for (offset, queries) in [(0, 3), (0, 4), (0, 9), (2, 4), (5, 3), (7, 1), (1, 1)] {
            let last = offset + queries - 1;
            let Some(start) = window_start(window, offset, queries) else {
                assert!(last < window, "({offset}, {queries}): the window binds");
                continue;
            };
            assert!(last >= window);
            assert!(
                offset - start < window && start + window > offset,
                "the first query sees the first key kept"
            );
            assert!(
                start == 0 || offset - (start - 1) >= window,
                "a key cut off is one no query sees"
            );
            let mask: Vec<Vec<f32>> =
                window_mask(queries, offset, window, start, &[], &Device::Cpu)
                    .unwrap()
                    .to_vec2()
                    .unwrap();
            assert_eq!(mask.len(), queries);
            for (i, row) in mask.iter().enumerate() {
                assert_eq!(row.len(), offset + queries - start);
                let query = offset + i;
                for (c, &cell) in row.iter().enumerate() {
                    let key = start + c;
                    let seen = key <= query && query - key < window;
                    assert_eq!(
                        cell == 0.0,
                        seen,
                        "({offset}, {queries}) query {query} key {key}: {cell}"
                    );
                    assert!(cell == 0.0 || cell == f32::NEG_INFINITY);
                }
            }
        }
    }
}

#[cfg(test)]
mod image_span_mask_tests {
    use super::{causal_mask_with_spans, window_mask};
    use crate::inference::layers::window_start;
    use candle_core::Device;

    /// llama.cpp's rule for a picture read both ways (`mtmd_decode_use_non_causal`,
    /// `LLAMA_NON_CAUSAL_TYPE_ALL`): a query inside a picture sees every row of
    /// it and everything before; any other query sees itself and before.
    fn seen(query: usize, key: usize, spans: &[std::ops::Range<usize>]) -> bool {
        match spans.iter().find(|s| s.contains(&query)) {
            Some(s) => key < s.end,
            None => key <= query,
        }
    }

    #[test]
    fn a_pictures_rows_see_each_other_and_the_text_around_it_stays_in_order() {
        // Two pictures, text before, between and after; a forward from 0 and
        // one after a cached prefix.
        let spans = [2..5, 7..10];
        for (offset, queries) in [(0, 12), (2, 10), (7, 5)] {
            let kv = offset + queries;
            let mask: Vec<Vec<f32>> = causal_mask_with_spans(queries, kv, &spans, &Device::Cpu)
                .unwrap()
                .to_vec2()
                .unwrap();
            for (i, row) in mask.iter().enumerate() {
                let query = offset + i;
                for (key, &cell) in row.iter().enumerate() {
                    assert_eq!(
                        cell == 0.0,
                        seen(query, key, &spans),
                        "offset {offset}: query {query} key {key}"
                    );
                }
            }
        }
        // No spans is the causal mask, cell for cell.
        let plain: Vec<Vec<f32>> = causal_mask_with_spans(6, 9, &[], &Device::Cpu)
            .unwrap()
            .to_vec2()
            .unwrap();
        for (i, row) in plain.iter().enumerate() {
            for (key, &cell) in row.iter().enumerate() {
                assert_eq!(cell == 0.0, key <= 3 + i);
            }
        }
    }

    /// A windowed layer keeps its window over the keys BEFORE a query; a
    /// picture's later rows are seen through it, as in llama.cpp, where
    /// `is_masked_swa` hides only keys a window's length behind.
    #[test]
    fn a_windowed_layer_keeps_its_window_and_a_picture_still_sees_its_own_rows() {
        let window = 4;
        let spans = vec![std::ops::Range { start: 5, end: 9 }];
        for (offset, queries) in [(0, 12), (3, 9)] {
            let start = window_start(window, offset, queries).unwrap_or(0);
            let mask: Vec<Vec<f32>> =
                window_mask(queries, offset, window, start, &spans, &Device::Cpu)
                    .unwrap()
                    .to_vec2()
                    .unwrap();
            for (i, row) in mask.iter().enumerate() {
                let query = offset + i;
                for (c, &cell) in row.iter().enumerate() {
                    let key = start + c;
                    let in_window = key > query || query - key < window;
                    assert_eq!(
                        cell == 0.0,
                        seen(query, key, &spans) && in_window,
                        "offset {offset}: query {query} key {key}"
                    );
                }
            }
        }
    }
}
