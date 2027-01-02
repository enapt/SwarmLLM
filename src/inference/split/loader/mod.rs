//! Weight-loading paths for `SplitModel` — GGUF file loading, shard loading,
//! and the per-architecture tensor decode logic. Split out of `model.rs` so
//! the struct definition and the hot-path execution code stay readable.

// ── Split model: loads only a range of layers from a GGUF ──

mod inkling2;
mod lfm2;
mod shards;
pub(crate) use shards::take_last_shard_load;

use std::path::Path;

use crate::inference::residual_norm::RmsNorm;
use crate::inference::residual_streams::LayerInput;
use candle_core::quantized::gguf_file;
use candle_core::quantized::turn::Turn;
use candle_core::quantized::QTensor;
use candle_core::{Device, Result as CandleResult};
use candle_nn::Embedding;

use crate::error::SwarmError;

use super::kv_budget::KvGrowth;
use super::model::SplitModel;
use super::rope::{load_longrope_factors, precompute_freqs_cis};
use super::token_embedding::TokenEmbedding;
use super::{
    Activation, DeepSeekMeta, DeltaNetWeights, FfnVariant, GroupedValueHeads, InputProjections,
    KernelOrder, LayerVariant, LayerWeights, MlaWeights, Mlp, ModelArch, MoeFfn, MoeGatingFunc,
    MoeRoutingConfig, OutputGate, QMatMul, Qwen35AttnWeights, ValueHeadOrder, DEFAULT_MAX_SEQ_LEN,
    UNDECLARED_CONTEXT_LENGTH,
};

/// A model's vocabulary, its tokenizer, and how long the two took to make.
type Words = (
    super::gguf_meta::GgufTokenizerMeta,
    Option<super::SplitTokenizer>,
    std::time::Duration,
);

/// Per-call options for [`SplitModel::load_model_from_content`]. Bundles the
/// layer range + first/last role flags + the optional `parallel_data` mmap
/// slice so the loader signature doesn't need `#[allow(too_many_arguments)]`.
#[derive(Debug, Clone, Copy)]
pub(super) struct SplitLoadOptions<'a> {
    pub layer_start: usize,
    pub layer_end: usize,
    pub is_first: bool,
    pub is_last: bool,
    /// When `Some`, enables parallel dense-layer loading via per-thread cursors
    /// (mmap path). When `None`, loads sequentially (ShardReader path —
    /// `ShardReader` can't be shared across threads).
    pub parallel_data: Option<&'a [u8]>,
    /// How many of this segment's layers to place on the graphics card, from
    /// the start of the range. `None` means the old all-or-nothing behaviour:
    /// whatever `device` is, every layer goes there.
    ///
    /// The count is decided by `ModelProcessPool`, never here — graphics memory
    /// has one owner (`.claude/rules/arch-worker-memory.md`), and a loader that sized
    /// its own placement would be the second accountant that #401/#402 were
    /// about. This obeys a number; it does not choose one.
    pub gpu_layers: Option<usize>,
    /// How many of the card-held layers, from the start, keep their routed
    /// experts in the machine's memory (`split::cpu_expert_layers`, #138 (3)).
    /// Obeyed the same way.
    pub cpu_expert_layers: Option<usize>,
    /// Slots on the card for each of those layers' experts — an expert bank
    /// (#366 (5)). Obeyed the same way; `None` or 0 keeps none.
    pub expert_slots: Option<usize>,
    /// A split's first segment whose load holds, whole, the file's
    /// next-token-prediction block, its output norm and its output head
    /// (`shards::guess_head_parts_held`): the guess head loads beside it
    /// (#425 (a), `mtp::HeadBeside::FirstSegment`). Only the part-file load
    /// reads the output head such a head borrows, so only it sets this.
    pub guess_head_beside_first: bool,
    /// What a block drafter beside this first segment is charged
    /// (`block_drafter::charged_in`), `None` where none sits beside or its
    /// header cannot be read (it would fail to load). That head may load in the machine's
    /// memory where the card has no room for it (`mtp::split_head_home`,
    /// #485) unless this drafter will be attached on the card
    /// (`mtp::drafter_takes_the_card`), reading the same output head there.
    pub block_drafter_charged: Option<u64>,
    /// Where this computer's disk holds the file's table of word groups
    /// (`word_groups::TableOnDisk`), `None` for a file with none: read from
    /// there a row at a time, never through the loader's reader.
    pub word_table: Option<&'a super::word_groups::TableOnDisk>,
}

/// Element type the token-embedding table is dequantized to.
///
/// Also the type an embedding LOOKUP returns, whether or not a dense table
/// exists — `token_embedding::TokenEmbedding` returns this from both of its
/// variants precisely so no call site has to know which it got.
///
/// **The single source of truth for that dtype.** Three places have to agree:
/// this loader (which allocates it), [`segment_weight_bytes`] (which subtracts
/// it from the KV-cache budget), and
/// `model::auto_manage::vram::EMBEDDING_TABLE_BYTES_PER_ELEMENT` (which decides
/// whether the model is admitted to the GPU at all). A disagreement is
/// invisible until a node either refuses a model that would have fitted or
/// OOMs on one it thought would. `embedding_dtype_matches_the_vram_estimate`
/// pins the last of those three.
///
/// f16 rather than f32: `Embedding::new` needs a dense tensor. f16 does round
/// — a quantized value (an f16 block scale times a quant) can need more than
/// its 11 significant bits — but measurably harmlessly: against an exact
/// float64 forward of Qwen2.5-VL-3B the f16 table moved the logits' cosine by
/// 1e-5 at most, and on GLM-4.5 test files it tipped only near-ties of 3e-5
/// (`docs/invariants/inference.md` § "Qwen2.5-VL", § "GLM-4.5"). On a
/// large-vocabulary model the saving is
/// decisive — Gemma 2 2B's 256,000-token table costs 2250 MB at f32 against
/// 1629 MB for the entire rest of the model, which by itself pushed a 6 GB
/// card to a CPU fallback (reported 2026-08-01).
pub const EMBEDDING_DTYPE: candle_core::DType = candle_core::DType::F16;

/// What a load may place in the machine's memory: the daemon's figure where it
/// handed one (`--kv-budget-bytes`), else what the machine has available less
/// the margin — the bound a processor worker is held to as the machine fills
/// (`budget_reconciled_with_device`). A card/processor split's processor-held
/// conversations are charged to it, and a guess head the card has no room for
/// is weighed against it (#485).
fn machine_room_bytes() -> Option<u64> {
    super::cpu_kv_budget_bytes().or_else(|| {
        super::kv_budget::host_free_and_total_bytes().map(|(available, total)| {
            available.saturating_sub(super::kv_budget::device_free_margin_bytes(total))
        })
    })
}

/// The bytes of the tensors that belong to layers `layer_start..layer_end`
/// alone — what moving those layers off the card takes off it
/// ([`segment_weight_bytes`] counts a segment's ends and shared tensors
/// beside them).
fn layers_own_bytes(ct: &gguf_file::Content, layer_start: usize, layer_end: usize) -> u64 {
    ct.tensor_infos
        .iter()
        .filter(|(name, _)| {
            matches!(super::segment_tensor(name),
                super::SegmentTensor::Layer(idx) if (layer_start..layer_end).contains(&idx))
        })
        .map(|(_, info)| super::tensor_byte_size(info))
        .fold(0u64, u64::saturating_add)
}

/// Sum the on-device byte cost of the tensors this segment will load.
///
/// Only the segment's own layers count — a node holding layers 8..16 never
/// allocates the others. `token_embd.weight` is charged at its **dequantized**
/// size ([`EMBEDDING_DTYPE`]) when the loader dequantizes it (`Embedding::new`
/// takes a dense tensor), which on a 128K-vocab model is several times its
/// quantized size and is exactly the term a file-size-based estimate misses —
/// and at its quantized size when `rows_on_demand` says the loader will read
/// rows out of it instead. `rows_on_demand` MUST be the same answer
/// `token_embedding::rows_on_demand_eligible` gives the loader, or this
/// function prices an allocation that never happens.
///
/// Used only to decide how much VRAM is left for the KV cache, so an
/// over-estimate is the safe direction: it shortens context rather than
/// letting the allocation fail.
fn segment_weight_bytes(
    ct: &gguf_file::Content,
    layer_start: usize,
    layer_end: usize,
    is_first: bool,
    is_last: bool,
    rows_on_demand: bool,
) -> u64 {
    let tensor_bytes = |info: &gguf_file::TensorInfo| -> u64 {
        let elems = info.shape.elem_count() as u64;
        let block = info.ggml_dtype.block_size().max(1) as u64;
        elems * info.ggml_dtype.type_size() as u64 / block
    };

    let mut total = 0u64;
    for (name, info) in ct.tensor_infos.iter() {
        use super::SegmentTensor;
        let counted = match super::segment_tensor(name) {
            SegmentTensor::Layer(idx) => (layer_start..layer_end).contains(&idx),
            SegmentTensor::Unplaced => false,
            // Charged below, at the size this path keeps it.
            SegmentTensor::TokenTable => false,
            SegmentTensor::OutputHead => is_last,
            // Gemma 4 E2B/E4B's per-layer table stays in the machine's
            // memory, rows gathered there (`split::per_layer`); Qwen4's
            // stays on the disk (`split::word_groups`).
            SegmentTensor::HostResident => false,
            SegmentTensor::BesideEmbedding => is_first,
            SegmentTensor::Shared => true,
        };
        if counted {
            total = total.saturating_add(tensor_bytes(info));
        }
    }

    // `token_embd.weight`, whose residency depends on which path the loader
    // takes and on whether the model ties its LM head to it. Mirrors the
    // allocation in `load_split_model` exactly; see the truth table there.
    if let Some(info) = ct.tensor_infos.get("token_embd.weight") {
        let model = super::TableFacts::read(ct);
        // Kept in the machine's memory, off the device (#507).
        if is_first && !super::token_table_in_system_memory(is_first, is_last, model) {
            total = total.saturating_add(if rows_on_demand {
                // Held quantized, rows dequantized as looked up.
                tensor_bytes(info)
            } else {
                info.shape.elem_count() as u64 * EMBEDDING_DTYPE.size_in_bytes() as u64
            });
        }
        // A weight-tied model reuses token_embd as its LM head. When this
        // segment holds the embedding in quantized form the head SHARES that
        // tensor and costs nothing extra; otherwise it is a second, quantized
        // copy alongside the dequantized one.
        if is_last && model.tied && !(is_first && rows_on_demand) {
            total = total.saturating_add(tensor_bytes(info));
        }
    }
    total
}

/// One of a GGUF's stacked expert tensors (`ffn_{gate,up,down}_exps`), cut into
/// one QUANTIZED matrix per expert and placed on `device`.
///
/// The stack is `[n_experts, rows, cols]` (candle's order — ggml's `ne`
/// reversed) and stored expert-major, so expert `e` is the contiguous
/// `rows × cols` block at byte `e × per_expert`, made of whole quantization
/// blocks because every row is. It is read on the processor, sliced, and only
/// the slices go to `device`; nothing is dequantized (`layers::ExpertFfn`).
fn split_expert_stack<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    name: &str,
    device: &Device,
) -> Result<Vec<QTensor>, SwarmError> {
    let [whole] = split_expert_stack_rows(ct, reader, name, device)?;
    Ok(whole)
}

/// [`split_expert_stack`] cut into `P` row bands per expert, each expert's
/// `P` matrices of `rows / P` rows: a FUSED stack (`ffn_gate_up_exps`, Gemma
/// 4) holds each expert's gate rows and then its up rows — llama.cpp's
/// `build_moe_ffn` views the product at 0 and at `n_ff`. A band is whole rows,
/// so whole quantization blocks.
fn split_expert_stack_rows<R: std::io::Read + std::io::Seek, const P: usize>(
    ct: &gguf_file::Content,
    reader: &mut R,
    name: &str,
    device: &Device,
) -> Result<[Vec<QTensor>; P], SwarmError> {
    let stack = ExpertStack::read(ct, reader, name, P)?;
    let data = stack.data(name)?;
    let band = stack.per_expert / P;
    let rows = stack.rows / P;
    let mut bands: [Vec<QTensor>; P] = std::array::from_fn(|_| Vec::with_capacity(stack.n));
    for e in 0..stack.n {
        for (p, out) in bands.iter_mut().enumerate() {
            let at = e * stack.per_expert + p * band;
            out.push(
                candle_core::quantized::ggml_file::qtensor_from_ggml(
                    stack.dtype,
                    &data[at..at + band],
                    vec![rows, stack.cols],
                    device,
                )
                .map_err(|err| SwarmError::Internal(format!("{name} expert {e}: {err}")))?,
            );
        }
    }
    Ok(bands)
}

/// A stacked expert tensor read on the processor, with its geometry checked.
struct ExpertStack {
    tensor: QTensor,
    dtype: candle_core::quantized::GgmlDType,
    n: usize,
    rows: usize,
    cols: usize,
    per_expert: usize,
}

impl ExpertStack {
    /// `name` as `[n_experts, rows, cols]` whose expert blocks hold `bands`
    /// equal row bands each.
    fn read<R: std::io::Read + std::io::Seek>(
        ct: &gguf_file::Content,
        reader: &mut R,
        name: &str,
        bands: usize,
    ) -> Result<Self, SwarmError> {
        let tensor = ct
            .tensor(reader, name, &Device::Cpu)
            .map_err(|e| SwarmError::Internal(format!("{name}: {e}")))?;
        let (n, rows, cols) = match *tensor.shape().dims() {
            [n, rows, cols] => (n, rows, cols),
            ref dims => {
                return Err(SwarmError::Internal(format!(
                    "{name}: an expert stack has 3 dimensions, this one {dims:?}"
                )))
            }
        };
        let dtype = tensor.dtype();
        let per_expert = rows * cols / dtype.block_size() * dtype.type_size();
        let stack = Self {
            tensor,
            dtype,
            n,
            rows,
            cols,
            per_expert,
        };
        let len = stack.data(name)?.len();
        if n == 0 || per_expert.checked_mul(n) != Some(len) || rows % bands != 0 {
            return Err(SwarmError::Internal(format!(
                "{name}: {len} bytes is not {n} experts of {rows}x{cols} {dtype:?} in {bands} bands"
            )));
        }
        Ok(stack)
    }

    /// The stack's bytes — borrowed, the tensor being on the processor.
    fn data(&self, name: &str) -> Result<std::borrow::Cow<'_, [u8]>, SwarmError> {
        self.tensor
            .data()
            .map_err(|e| SwarmError::Internal(format!("{name}: {e}")))
    }
}

/// A fused `ffn_gate_up_exps` stack as the two stacks the card kernel reads,
/// `[n_experts, n_ff, hidden]` each: every expert's gate rows into one, its
/// up rows into the other ([`split_expert_stack_rows`]).
fn unfuse_expert_stack<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    name: &str,
    device: &Device,
) -> Result<[QTensor; 2], SwarmError> {
    let stack = ExpertStack::read(ct, reader, name, 2)?;
    let data = stack.data(name)?;
    let band = stack.per_expert / 2;
    let halves = [0, 1].map(|half| {
        let mut bytes = Vec::with_capacity(stack.n * band);
        for e in 0..stack.n {
            let at = e * stack.per_expert + half * band;
            bytes.extend_from_slice(&data[at..at + band]);
        }
        candle_core::quantized::ggml_file::qtensor_from_ggml(
            stack.dtype,
            &bytes,
            vec![stack.n, stack.rows / 2, stack.cols],
            device,
        )
        .map_err(|err| SwarmError::Internal(format!("{name} half {half}: {err}")))
    });
    let [gate, up] = halves;
    Ok([gate?, up?])
}

/// A layer's mixture-of-experts feed-forward, loaded the one way every MoE
/// family here shares: the router dequantized (`[n_experts, hidden]`, small),
/// the routed experts kept QUANTIZED — as the file's three stacks on a card the
/// grouped kernel reads (`load_stacked_experts`), as one matrix per expert
/// everywhere else — and the shared expert, with its sigmoid gate where the
/// model has one, when present.
///
/// One function because the three per-family copies it replaces each
/// dequantized every expert to f32, which made every real-sized MoE model
/// unloadable (`layers::ExpertFfn`); a family added later inherits the right
/// behaviour by calling it.
///
/// Takes the PLACEMENT, not a device: layer `layer_idx` loads on
/// `placement.device_for` and its routed experts on
/// `placement.experts_device_for` — the machine's memory for a card-held layer
/// whose experts stay in RAM (#138 (3)) — so no per-layer loop can put them
/// anywhere else.
///
/// Gemma 4's experts come as a FUSED gate/up stack (`ffn_gate_up_exps`) with a
/// scale per expert on the down projection (`ffn_down_exps.scale`); both are
/// read here for any family whose file carries them. Its dense branch beside
/// the experts is the caller's ([`load_gemma4_beside`]).
#[allow(clippy::too_many_arguments)]
fn load_moe_ffn<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    prefix: &str,
    placement: &super::hybrid::LayerPlacement,
    layer_idx: usize,
    n_experts_used: usize,
    routing: MoeRoutingConfig,
    activation: Activation,
) -> Result<MoeFfn, SwarmError> {
    let device = &placement.device_for(layer_idx);
    let experts_device = &placement.experts_device_for(layer_idx);
    let name = |t: &str| format!("{prefix}.{t}.weight");
    // llama.cpp also reads a scale on a separate gate or up stack, and on the
    // fused one (`up_exps_s`): Inkling 2's files carry the last
    // (`MoeFfn::gate_up_scales`). No file of another family this build has met
    // carries any, and answering without it would be silently wrong.
    let scales_both = activation == Activation::Situ;
    for t in [
        "ffn_gate_exps.scale",
        "ffn_up_exps.scale",
        "ffn_gate_up_exps.scale",
    ] {
        if scales_both && t == "ffn_gate_up_exps.scale" {
            continue;
        }
        if ct.tensor_infos.contains_key(&format!("{prefix}.{t}")) {
            return Err(SwarmError::Internal(format!(
                "{prefix}.{t}: an expert scale on the gate or up projection is not supported"
            )));
        }
    }
    let router = ct
        .tensor(reader, &name("ffn_gate_inp"), device)
        .and_then(|t| t.dequantize(device))
        .map_err(|e| SwarmError::Internal(format!("{prefix}.ffn_gate_inp: {e}")))?;
    let n_router = router.dim(0).map_err(SwarmError::internal)?;
    let per_expert = |name: &str, reader: &mut R| -> Result<Option<Vec<f32>>, SwarmError> {
        let Some(host) = read_f32s(ct, reader, &format!("{prefix}.{name}"))? else {
            return Ok(None);
        };
        if host.len() != n_router {
            return Err(SwarmError::Internal(format!(
                "{prefix}.{name}: {} figures for {n_router} experts",
                host.len()
            )));
        }
        Ok(Some(host))
    };
    // The family's `expert_weights_scale` multiplies every picked weight, as
    // a per-expert output scale does: folded into that one figure, so no
    // routing path can apply one and miss the other.
    let scaled = routing.weights_scale != 1.0;
    let expert_scales = match per_expert("ffn_down_exps.scale", reader)? {
        Some(host) if scaled => Some(host.iter().map(|s| s * routing.weights_scale).collect()),
        None if scaled => Some(vec![routing.weights_scale; n_router]),
        host => host,
    };
    if routing.weight_before_ffn && expert_scales.is_some() {
        return Err(SwarmError::Internal(format!(
            "{prefix}: an output scale on experts weighted at their input"
        )));
    }
    let expert_scales = expert_scales
        .map(|host| super::ExpertScales::new(host, device).map_err(SwarmError::internal))
        .transpose()?;
    let gate_up_scales = per_expert("ffn_gate_up_exps.scale", reader)?
        .map(|host| super::ExpertScales::new(host, experts_device).map(Box::new))
        .transpose()
        .map_err(SwarmError::internal)?;
    // DeepSeek-V3's and GLM-4.5's `exp_probs_b`: added to the gated scores to
    // CHOOSE the experts, never to weigh them (`MoeFfn::selection_bias`).
    let selection_bias = per_expert("exp_probs_b.bias", reader)?
        .map(|host| super::ExpertScales::new(host, device).map_err(SwarmError::internal))
        .transpose()?;
    // gpt-oss's router bias, on its logits: it chooses AND weighs
    // (`MoeFfn::router_bias`).
    let router_bias = per_expert("ffn_gate_inp.bias", reader)?
        .map(|host| {
            candle_core::Tensor::from_vec(host, (n_router,), device).map_err(SwarmError::internal)
        })
        .transpose()?;
    let expert_biases = load_expert_biases(ct, reader, prefix, experts_device, n_router)?;
    // An output scale is folded into the routing weight, which llama.cpp
    // applies AFTER the down bias: folded, it would scale the bias too.
    if expert_biases.is_some() && expert_scales.is_some() {
        return Err(SwarmError::Internal(format!(
            "{prefix}: an output scale on experts that carry biases is not supported"
        )));
    }
    // A card layer keeping its experts in the machine's memory with slots for
    // them on the card (#366 (5)): every expert read straight into pinned
    // memory the card reads in place, the processor's experts viewing it.
    let slots = placement.expert_slots_for(layer_idx);
    let banked = if gate_up_scales.is_some() {
        // The bank's kernels multiply no scale in before the activation.
        None
    } else if slots > 0 && device.is_cuda() && experts_device.is_cpu() {
        // The pool placed a bank by the same answer (`split::bank_shape`):
        // a stack the card's kernel reads.
        if super::bank_shape(ct, layer_idx).is_none() {
            note_no_bank(
                prefix,
                "the card's expert kernel cannot read this layer's experts",
            );
            None
        } else {
            let most_ids = super::moe_bank::BANK_MOST_TOKENS * n_experts_used.max(1);
            match load_experts_into_a_bank(
                ct, reader, prefix, placement, device, n_router, slots, most_ids, routing,
            ) {
                Ok(found) => found,
                Err(e) => {
                    note_no_bank(prefix, &e.to_string());
                    None
                }
            }
        }
    } else {
        None
    };
    // A bank's products read them on the card (`ExpertBiases::with_card_copies`).
    let expert_biases = match expert_biases {
        Some(b) if banked.is_some() => Some(Box::new(
            b.with_card_copies(device).map_err(SwarmError::internal)?,
        )),
        b => b,
    };
    let (experts, stacked, bank) = if let Some((experts, bank)) = banked {
        (experts, None, Some(std::sync::Arc::new(bank)))
    } else if let Some(stacked) =
        load_stacked_experts(ct, reader, prefix, experts_device, n_router, routing)?
    {
        (Vec::new(), Some(stacked), None)
    } else {
        (
            load_experts_one_by_one(ct, reader, prefix, experts_device, n_router)?,
            None,
            None,
        )
    };

    // Present or absent as a whole in every family; a present tensor that
    // fails to read is an error, not an absence.
    let mut optional = |t: &str| -> Result<Option<QTensor>, SwarmError> {
        let n = name(t);
        if !ct.tensor_infos.contains_key(&n) {
            return Ok(None);
        }
        ct.tensor(reader, &n, device)
            .map(Some)
            .map_err(|e| SwarmError::Internal(format!("{n}: {e}")))
    };
    let shared = |t: Option<QTensor>| {
        t.map(QMatMul::from_qtensor)
            .transpose()
            .map_err(SwarmError::internal)
    };
    let shared_gate = shared(optional("ffn_gate_shexp")?)?;
    let shared_up = shared(optional("ffn_up_shexp")?)?;
    let shared_down = shared(optional("ffn_down_shexp")?)?;
    let shared_gate_inp = optional("ffn_gate_inp_shexp")?
        .map(|t| t.dequantize(device))
        .transpose()
        .map_err(SwarmError::internal)?;

    Ok(MoeFfn {
        gate: router,
        experts,
        stacked,
        prompt_card: None,
        bank,
        shared_gate,
        shared_down,
        shared_up,
        shared_gate_inp,
        n_experts_used,
        routing,
        activation,
        expert_scales,
        gate_up_scales,
        selection_bias,
        router_bias,
        expert_biases,
        beside: None,
    })
}

/// A layer's per-expert biases (`ffn_{gate,up,down}_exps.bias`: gpt-oss), on
/// the experts' device — `None` where it has none. Each is `[n_experts, width]`,
/// checked against its stack's output width; a projection the file leaves
/// unbiased adds zeros. A bias on a fused gate/up stack is refused by name: no
/// file this build has met carries one.
fn load_expert_biases<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    prefix: &str,
    device: &Device,
    n_router: usize,
) -> Result<Option<Box<super::ExpertBiases>>, SwarmError> {
    let fused = format!("{prefix}.ffn_gate_up_exps.bias");
    if ct.tensor_infos.contains_key(&fused) {
        return Err(SwarmError::Internal(format!(
            "{fused}: a bias on a fused gate/up expert stack is not supported"
        )));
    }
    let stacks = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"];
    if !stacks
        .iter()
        .any(|t| ct.tensor_infos.contains_key(&format!("{prefix}.{t}.bias")))
    {
        return Ok(None);
    }
    let rows = |t: &str, reader: &mut R| -> Result<super::ExpertRows, SwarmError> {
        // A stack is [n_experts, out, in] in candle's order.
        let weight = format!("{prefix}.{t}.weight");
        let width = match ct.tensor_infos.get(&weight).map(|i| i.shape.dims()) {
            Some(&[e, out, _]) if e == n_router => out,
            other => {
                return Err(SwarmError::Internal(format!(
                    "{weight}: {other:?} is not a stack of {n_router} experts"
                )))
            }
        };
        let name = format!("{prefix}.{t}.bias");
        let host = match read_f32s(ct, reader, &name)? {
            Some(host) if host.len() == n_router * width => host,
            Some(host) => {
                return Err(SwarmError::Internal(format!(
                    "{name}: {} figures for {n_router} experts of width {width}",
                    host.len()
                )))
            }
            None => vec![0.0; n_router * width],
        };
        super::ExpertRows::new(host, n_router, device).map_err(SwarmError::internal)
    };
    Ok(Some(Box::new(super::ExpertBiases {
        gate: rows(stacks[0], reader)?,
        up: rows(stacks[1], reader)?,
        down: rows(stacks[2], reader)?,
    })))
}

/// A layer's attention sinks (`attn_sinks.weight`: gpt-oss, one per query
/// head), where the file has them. A present tensor that fails to read is an
/// error, never an absence.
fn attention_sinks<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    prefix: &str,
    device: &Device,
) -> Result<Option<super::AttentionSinks>, SwarmError> {
    read_f32s(ct, reader, &format!("{prefix}.attn_sinks.weight"))?
        .map(|host| super::AttentionSinks::new(host, device).map_err(SwarmError::internal))
        .transpose()
}

/// The attention output projection's bias (`attn_output.bias`: gpt-oss), where
/// the file has one — llama.cpp reads `wo_b` wherever a file carries it. A
/// present tensor that fails to read is an error, never an absence.
fn attention_output_bias<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    prefix: &str,
    device: &Device,
) -> Result<Option<candle_core::Tensor>, SwarmError> {
    let name = format!("{prefix}.attn_output.bias");
    if !ct.tensor_infos.contains_key(&name) {
        return Ok(None);
    }
    ct.tensor(reader, &name, device)
        .and_then(|t| t.dequantize(device))
        .map(Some)
        .map_err(|e| SwarmError::Internal(format!("{name}: {e}")))
}

/// The gate on the attention's output (`attn_gate.weight`: Muse Glimmer, LFM3), where
/// the file has one. A present tensor that fails to read is an error, never an
/// absence.
fn attention_gate<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    prefix: &str,
    device: &Device,
) -> Result<Option<QMatMul>, SwarmError> {
    let name = format!("{prefix}.attn_gate.weight");
    if !ct.tensor_infos.contains_key(&name) {
        return Ok(None);
    }
    ct.tensor(reader, &name, device)
        .and_then(QMatMul::from_qtensor)
        .map(Some)
        .map_err(|e| SwarmError::Internal(format!("{name}: {e}")))
}

/// What [`load_standard_ffn`] needs of the model, beside the layer.
#[derive(Clone, Copy)]
struct StandardFfn {
    experts_used: usize,
    routing: MoeRoutingConfig,
    activation: Activation,
    gemma4: bool,
    rms_norm_eps: f64,
}

/// Which tensors a standard-layout layer's norms are read from — ONE answer
/// for the parallel and the sequential per-layer loops (gotcha #714).
///
/// GLM-4.5 names its norm BEFORE the feed-forward `post_attention_norm` (HF's
/// `post_attention_layernorm`, kept by the converter; llama.cpp `glm4-moe.cpp`
/// reads it as `attn_post_norm` on `ffn_inp`), the name Gemma 2-4 and GLM-4
/// give a SANDWICH norm on the attention's OUTPUT. Read the generic way, the
/// file has no `ffn_norm` and its pre-norm lands after attention. gpt-oss
/// names it the same way (`openai-moe.cpp`: `attn_post_norm` on `ffn_inp`,
/// then the experts; its files carry no `ffn_norm`).
#[derive(Clone, Copy)]
struct NormNames {
    /// The norm the feed-forward's input is read through.
    ffn: &'static str,
    /// Whether the layer may carry sandwich norms on its attention's and
    /// feed-forward's outputs (`post_attention_norm`, `post_ffw_norm`).
    sandwich: bool,
}

impl NormNames {
    fn of(arch: &ModelArch) -> Self {
        match arch {
            ModelArch::Glm4Moe | ModelArch::GptOss => Self {
                ffn: "post_attention_norm",
                sandwich: false,
            },
            _ => Self {
                ffn: "ffn_norm",
                sandwich: true,
            },
        }
    }
}

/// A standard-layout layer's feed-forward: routed experts where the layer
/// holds them (Qwen2/Qwen3-MoE; Gemma 4 with its dense branch beside them,
/// [`load_gemma4_beside`]), a dense one otherwise ([`load_dense_mlp`]). ONE
/// function for the parallel and the sequential per-layer loops, so neither
/// can load a layer the other would not (gotcha #714).
fn load_standard_ffn<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    prefix: &str,
    placement: &super::hybrid::LayerPlacement,
    layer_idx: usize,
    how: StandardFfn,
) -> Result<FfnVariant, SwarmError> {
    let device = placement.device_for(layer_idx);
    if !holds_routed_experts(ct, prefix) {
        return load_dense_mlp(ct, reader, prefix, &device, how.activation).map(FfnVariant::Dense);
    }
    let mut moe = load_moe_ffn(
        ct,
        reader,
        prefix,
        placement,
        layer_idx,
        how.experts_used,
        how.routing,
        how.activation,
    )?;
    if how.gemma4 {
        let mlp = load_dense_mlp(ct, reader, prefix, &device, how.activation)?;
        moe.beside = Some(Box::new(load_gemma4_beside(
            ct,
            reader,
            prefix,
            &device,
            mlp,
            how.rms_norm_eps,
        )?));
    }
    Ok(FfnVariant::MoE(moe))
}

/// Does layer `prefix` hold routed experts — `ffn_gate_exps`, or Gemma 4's
/// fused `ffn_gate_up_exps`?
fn holds_routed_experts(ct: &gguf_file::Content, prefix: &str) -> bool {
    ct.tensor_infos
        .contains_key(&format!("{prefix}.ffn_gate_exps.weight"))
        || experts_fused(ct, prefix)
}

/// A dense gated feed-forward: separate `ffn_gate` and `ffn_up`, or — Phi-3 —
/// one `ffn_up` holding gate then up, sliced without re-quantizing.
fn load_dense_mlp<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    prefix: &str,
    device: &Device,
    activation: Activation,
) -> Result<Mlp, SwarmError> {
    let mut read = |t: &str| {
        ct.tensor(reader, &format!("{prefix}.{t}.weight"), device)
            .map_err(|e| SwarmError::Internal(format!("Failed to load {prefix}.{t}: {e}")))
    };
    let ffn_down = QMatMul::from_qtensor(read("ffn_down")?).map_err(SwarmError::internal)?;
    let has_ffn_gate = ct
        .tensor_infos
        .contains_key(&format!("{prefix}.ffn_gate.weight"));
    let (ffn_gate, ffn_up) = if has_ffn_gate {
        gate_and_up_required(ct, reader, prefix, device)?
    } else {
        let fused_qt = read("ffn_up")?;
        let half = fused_qt.shape().dims()[0] / 2;
        let fused = QMatMul::make_fused(fused_qt).map_err(SwarmError::internal)?;
        (
            QMatMul::from_fused_slice(fused.clone(), 0, half),
            QMatMul::from_fused_slice(fused, half, half),
        )
    };
    Ok(Mlp {
        ffn_gate: Some(ffn_gate),
        ffn_down,
        ffn_up,
        activation,
    })
}

/// A dense feed-forward's gate and up (`{prefix}.ffn_gate.weight`,
/// `{prefix}.ffn_up.weight`), the gate `None` where the file has none
/// (Starcoder2's two-layer MLP). The ONE read of the pair for every loader
/// path that builds a dense feed-forward, so each reads it as one weight
/// ([`read_as_one`]).
fn gate_and_up<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    prefix: &str,
    device: &Device,
) -> Result<(Option<QMatMul>, QMatMul), SwarmError> {
    let gate = format!("{prefix}.ffn_gate.weight");
    let up = format!("{prefix}.ffn_up.weight");
    let apart = |reader: &mut R, name: &str| {
        let t = ct
            .tensor(reader, name, device)
            .map_err(|e| SwarmError::Internal(format!("Failed to load {name}: {e}")))?;
        QMatMul::from_qtensor(t).map_err(SwarmError::internal)
    };
    if !ct.tensor_infos.contains_key(&gate) {
        return Ok((None, apart(reader, &up)?));
    }
    let on_the_processor = crate::inference::layers::ffn_joins_on_the_processor();
    if let Some(one) = read_as_one(ct, reader, &[&gate, &up], device, on_the_processor)? {
        if let Ok([g, u]) = <[QMatMul; 2]>::try_from(one) {
            return Ok((Some(g), u));
        }
    }
    Ok((Some(apart(reader, &gate)?), apart(reader, &up)?))
}

/// [`gate_and_up`] for a feed-forward that must have a gate.
fn gate_and_up_required<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    prefix: &str,
    device: &Device,
) -> Result<(QMatMul, QMatMul), SwarmError> {
    match gate_and_up(ct, reader, prefix, device)? {
        (Some(gate), up) => Ok((gate, up)),
        (None, _) => Err(SwarmError::Internal(format!(
            "{prefix}.ffn_gate: cannot find tensor info for {prefix}.ffn_gate.weight"
        ))),
    }
}

/// A layer's Q, K and V where the file keeps them apart (`attn_q`, `attn_k`,
/// `attn_v`): K and V `None` on a layer that reads another's cache
/// (`reads_another_cache`: `LayerWeights::kv_source` — never read, and a file
/// may leave them out, #588), V the very K where the file has none
/// (`value_is_key`, Gemma 4). The ONE read of the three for the loops that
/// build a standard layer, so each reads them as one weight ([`read_as_one`])
/// where the loader would join them.
fn q_k_v<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    prefix: &str,
    device: &Device,
    reads_another_cache: bool,
    value_is_key: bool,
) -> Result<(QMatMul, Option<QMatMul>, Option<QMatMul>), SwarmError> {
    let name = |t: &str| format!("{prefix}.{t}.weight");
    let apart = |reader: &mut R, t: &str| {
        let w = ct
            .tensor(reader, &name(t), device)
            .map_err(|e| SwarmError::Internal(format!("Failed to load {prefix}.{t}: {e}")))?;
        QMatMul::from_qtensor(w).map_err(SwarmError::internal)
    };
    if reads_another_cache {
        return Ok((apart(reader, "attn_q")?, None, None));
    }
    if value_is_key {
        let q = apart(reader, "attn_q")?;
        let k = apart(reader, "attn_k")?;
        return Ok((q, Some(k.clone()), Some(k)));
    }
    let names = [name("attn_q"), name("attn_k"), name("attn_v")];
    let parts = [names[0].as_str(), names[1].as_str(), names[2].as_str()];
    if let Some(one) = read_as_one(ct, reader, &parts, device, true)? {
        if let Ok([q, k, v]) = <[QMatMul; 3]>::try_from(one) {
            return Ok((q, Some(k), Some(v)));
        }
    }
    let q = apart(reader, "attn_q")?;
    let k = apart(reader, "attn_k")?;
    let v = apart(reader, "attn_v")?;
    Ok((q, Some(k), Some(v)))
}

/// How a processor keeps an output head (#800 (d)), `SWARMLLM_HEAD_LAYOUT`: in
/// two streams, so that a draw among a few words reads 0.4 of it
/// (`candle_core::quantized::repack::HeadInTwo`); `one`, as every other weight
/// that products read; `file`, the same but for a table that is the head too,
/// which keeps the file's layout as it did before 2026-12-29 — the A/Bs. The
/// head is every written token's widest weight, a third of a step on Gemma 2 2B.
#[derive(Clone, Copy, PartialEq, Eq)]
enum HeadLayout {
    Two,
    One,
    File,
}

fn head_layout() -> HeadLayout {
    static LAYOUT: std::sync::OnceLock<HeadLayout> = std::sync::OnceLock::new();
    *LAYOUT.get_or_init(|| match std::env::var("SWARMLLM_HEAD_LAYOUT").as_deref() {
        Ok("one") => HeadLayout::One,
        Ok("file") => HeadLayout::File,
        _ => HeadLayout::Two,
    })
}

/// `name` read as the model's output head: `output.weight`, or the token table a
/// weight-tied model scores with. A table that is both is read ONCE: a row looked
/// up is read back out of the head's layout (`QTensor::rows_bytes`).
///
/// Prior art: llama.cpp reads such a table a second time as its head
/// (`TENSOR_DUPLICATED`), so that its processor repack may pack that copy.
fn read_the_head<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    name: &str,
    device: &Device,
) -> candle_core::Result<QTensor> {
    ct.output_head(reader, name, device, head_layout() == HeadLayout::Two)
}

/// Whether projections the loader would join are read from the file
/// straight into the one weight ([`read_as_one`]); `SWARMLLM_JOIN_AT_READ=0`
/// reads them apart and joins them after, the A/B.
fn joins_at_read() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SWARMLLM_JOIN_AT_READ").as_deref() != Ok("0")
            // `SWARMLLM_LOAD_READ=fresh` is #424's A/B of the read itself:
            // there every weight goes through candle's own read.
            && std::env::var("SWARMLLM_LOAD_READ").as_deref() != Ok("fresh")
    })
}

/// A file's tensors that become ONE weight
/// (`layers::merge_projections_sharing_an_input`: rows of one type and width
/// side by side), read from the file straight into that weight, each its row
/// slice, in the order named — never read apart and joined on the card. A
/// join on the card leaves about a part's size of the card's pool stuck where
/// no trim gives it back: the 27B's range here with its five feed-forwards
/// joined held 317 MB unused after the load's trim, 29 MB with joining off
/// (2026-12-16, `~/swarmllm-gate/n1216/strand`, #367 (d)). On the processor the
/// join copied every joined weight once more, on one thread, into fresh memory
/// (2026-12-28). `None` where the loader would not join them: either switch off
/// ([`crate::inference::layers::merges_projections`], [`joins_at_read`]), a
/// group the processor keeps apart (`on_the_processor`: the caller's answer for
/// its group, [`crate::inference::layers::ffn_joins_on_the_processor`]), types
/// or widths that differ, a type a product dequantizes.
///
/// Prior art: vLLM's merged linear layers (`MergedColumnParallelLinear`,
/// `QKVParallelLinear`) allocate the one merged parameter and their
/// `weight_loader` copies each checkpoint shard into its slice of it
/// (`param.narrow(...).copy_(loaded_weight)`), so the parts never exist apart
/// on the GPU; llama.cpp joins nothing at load and so has no such strand.
fn read_as_one<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    names: &[&str],
    device: &Device,
    on_the_processor: bool,
) -> Result<Option<Vec<QMatMul>>, SwarmError> {
    use candle_core::quantized::GgmlDType;
    let joins = match device {
        Device::Cuda(_) => true,
        Device::Cpu => on_the_processor && gguf_file::reads_for_products(),
        _ => false,
    };
    if names.len() < 2
        || !joins
        || !crate::inference::layers::merges_projections()
        || !joins_at_read()
    {
        return Ok(None);
    }
    let Some(infos) = names
        .iter()
        .map(|n| ct.tensor_infos.get(*n))
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let dtype = infos[0].ggml_dtype;
    // Kept as plain tensors by every product (candle's `QMatMul::from_arc`),
    // which the join refuses.
    if matches!(dtype, GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16) {
        return Ok(None);
    }
    let Ok((_, cols)) = infos[0].shape.dims2() else {
        return Ok(None);
    };
    let mut rows = Vec::with_capacity(infos.len());
    let mut spans = Vec::with_capacity(infos.len());
    for info in &infos {
        let Ok((r, c)) = info.shape.dims2() else {
            return Ok(None);
        };
        let Some(elems) = r.checked_mul(c) else {
            return Ok(None);
        };
        if info.ggml_dtype != dtype || c != cols || !elems.is_multiple_of(dtype.block_size()) {
            return Ok(None);
        }
        let bytes = elems / dtype.block_size() * dtype.type_size();
        spans.push((ct.tensor_data_offset + info.offset, bytes as u64));
        rows.push(r);
    }
    // Turned alike, or not at all: one product turns one input. Else each is read by itself.
    let turns = infos.iter().map(|i| i.turn());
    let turns = turns.collect::<CandleResult<Vec<_>>>();
    let turns = turns.map_err(|e| SwarmError::Internal(format!("{}: {e}", names.join("|"))))?;
    let alike = |t: &Option<&std::sync::Arc<Turn>>| match (t, &turns[0]) {
        (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b),
        (a, b) => a.is_none() && b.is_none(),
    };
    if !turns.iter().all(alike) {
        return Ok(None);
    }
    let total = rows.iter().try_fold(0usize, |sum, r| sum.checked_add(*r));
    let Some(total) = total.filter(|t| t.checked_mul(cols).is_some()) else {
        return Ok(None);
    };
    let mut joined_bytes = TensorsInTurn {
        reader,
        spans,
        next: 0,
        left: 0,
    };
    let weight = candle_core::quantized::ggml_file::products_weight_read(
        dtype,
        &mut joined_bytes,
        vec![total, cols],
        device,
    )
    .and_then(|weight| weight.turned_by(turns[0]))
    .map_err(|e| SwarmError::Internal(format!("Failed to load {} as one: {e}", names.join("|"))))?;
    let fused = QMatMul::make_fused(weight).map_err(SwarmError::internal)?;
    let mut offset = 0;
    Ok(Some(
        rows.into_iter()
            .map(|r| {
                let slice = QMatMul::from_fused_slice(fused.clone(), offset, r);
                offset += r;
                slice
            })
            .collect(),
    ))
}

/// Several of a file's tensors read as one run of bytes, each from its own
/// offset (`(offset, length)`, in turn) — what [`read_as_one`] hands the read
/// of one weight's rows.
struct TensorsInTurn<'r, R> {
    reader: &'r mut R,
    spans: Vec<(u64, u64)>,
    next: usize,
    left: u64,
}

impl<R: std::io::Read + std::io::Seek> std::io::Read for TensorsInTurn<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        while self.left == 0 {
            let Some(&(at, len)) = self.spans.get(self.next) else {
                return Ok(0);
            };
            self.reader.seek(std::io::SeekFrom::Start(at))?;
            self.next += 1;
            self.left = len;
        }
        let want = buf
            .len()
            .min(usize::try_from(self.left).unwrap_or(usize::MAX));
        let got = self.reader.read(&mut buf[..want])?;
        self.left -= got as u64;
        Ok(got)
    }
}

/// Gemma 4's MoE layer's dense branch and its four norms ([`super::DenseBeside`],
/// llama.cpp `gemma4.cpp`): `post_ffw_norm_1`, `pre_ffw_norm_2`,
/// `post_ffw_norm_2`, and the router's norm, whose weight is
/// `ffn_gate_inp.scale / √n_embd` (`ggml_rms_norm`, then `ggml_scale` by
/// `1/√n_embd`, then `ggml_mul` by the scale).
fn load_gemma4_beside<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    prefix: &str,
    device: &Device,
    mlp: Mlp,
    eps: f64,
) -> Result<super::DenseBeside, SwarmError> {
    let mut norm = |t: &str| {
        let n = format!("{prefix}.{t}.weight");
        ct.tensor(reader, &n, device)
            .and_then(|q| RmsNorm::from_qtensor(q, eps))
            .map_err(|e| SwarmError::Internal(format!("{n}: {e}")))
    };
    let mlp_post_norm = norm("post_ffw_norm_1")?;
    let experts_norm = norm("pre_ffw_norm_2")?;
    let experts_post_norm = norm("post_ffw_norm_2")?;
    let scale_name = format!("{prefix}.ffn_gate_inp.scale");
    let scale = read_f32s(ct, reader, &scale_name)?
        .ok_or_else(|| SwarmError::Internal(format!("{scale_name}: not in the file")))?;
    let n_embd = scale.len();
    let weight = candle_core::Tensor::from_vec(scale, (n_embd,), device)
        .and_then(|w| w * (1.0 / (n_embd as f64).sqrt()))
        .map_err(|e| SwarmError::Internal(format!("{scale_name}: {e}")))?;
    Ok(super::DenseBeside {
        mlp,
        mlp_post_norm,
        experts_norm,
        experts_post_norm,
        router_norm: RmsNorm::new(weight, eps),
    })
}

/// Does layer `prefix` hold its experts' gate and up projections as ONE
/// stack (`ffn_gate_up_exps`, Gemma 4)?
fn experts_fused(ct: &gguf_file::Content, prefix: &str) -> bool {
    ct.tensor_infos
        .contains_key(&format!("{prefix}.ffn_gate_up_exps.weight"))
}

/// A small F32 tensor's numbers (a scale vector), or `None` when the file
/// carries no `name`.
fn read_f32s<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    name: &str,
) -> Result<Option<Vec<f32>>, SwarmError> {
    if !ct.tensor_infos.contains_key(name) {
        return Ok(None);
    }
    ct.tensor(reader, name, &Device::Cpu)
        .and_then(|t| t.dequantize(&Device::Cpu))
        .and_then(|t| t.flatten_all()?.to_vec1::<f32>())
        .map(Some)
        .map_err(|e| SwarmError::Internal(format!("{name}: {e}")))
}

/// A layer's three expert stacks loaded whole onto a card, where
/// `layers::StackedExperts::fit` says the grouped kernel takes them; `None`
/// otherwise (one matrix per expert, `load_experts_one_by_one`). Read from the
/// table before any byte is, so a layer is never loaded twice. A fused
/// gate/up stack is cut into the two the kernel reads ([`unfuse_expert_stack`]).
fn load_stacked_experts<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    prefix: &str,
    device: &Device,
    n_router: usize,
    routing: MoeRoutingConfig,
) -> Result<Option<super::StackedExperts>, SwarmError> {
    let fused = experts_fused(ct, prefix);
    let names = if fused {
        ["ffn_gate_up_exps", "ffn_gate_up_exps", "ffn_down_exps"]
    } else {
        ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"]
    }
    .map(|t| format!("{prefix}.{t}.weight"));
    let infos = names
        .iter()
        .map(|n| {
            ct.tensor_infos
                .get(n)
                .ok_or_else(|| SwarmError::Internal(format!("{n}: not in the file")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    // candle's order: [n_experts, rows, cols]; each product's input is `cols`.
    let dims: Vec<&[usize]> = infos.iter().map(|i| i.shape.dims()).collect();
    if dims.iter().any(|d| d.len() != 3 || d[0] != n_router) {
        return Ok(None);
    }
    let dtypes = [
        infos[0].ggml_dtype,
        infos[1].ggml_dtype,
        infos[2].ggml_dtype,
    ];
    if !super::StackedExperts::fit(device.is_cuda(), dtypes, [dims[0][2], dims[2][2]], routing) {
        return Ok(None);
    }
    let read = |reader: &mut R, n: &str| {
        ct.tensor(reader, n, device)
            .map(std::sync::Arc::new)
            .map_err(|e| SwarmError::Internal(format!("{n}: {e}")))
    };
    let (gate, up) = if fused {
        let [gate, up] = unfuse_expert_stack(ct, reader, &names[0], device)?;
        (std::sync::Arc::new(gate), std::sync::Arc::new(up))
    } else {
        (read(reader, &names[0])?, read(reader, &names[1])?)
    };
    Ok(Some(super::StackedExperts {
        gate,
        up,
        down: read(reader, &names[2])?,
    }))
}

/// Says once a process why a layer that was to keep an expert bank keeps its
/// experts in the machine's memory without one (the processor computes them,
/// as before the bank, #366 (5)).
fn note_no_bank(prefix: &str, why: &str) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            layer = prefix,
            "An expert bank was not made ({why}): the processor computes the experts kept \
             in the machine's memory"
        );
    });
}

/// A card layer's routed experts kept in the machine's memory with `slots` of
/// them in a bank on `card` (#366 (5), `layers::moe_bank`): each projection's
/// stack read from the file straight into pinned memory the card reads in
/// place, and one processor matrix per expert VIEWING it — the processor still
/// answers a forward the bank does not serve, with no second copy. `None`
/// where the card's expert kernel cannot read the stacks
/// ([`super::StackedExperts::fit`]); then the caller keeps them as before.
/// One of a banked layer's expert stacks as the file holds it: its tensor
/// name, row bands per expert (2 for a fused gate|up stack), type, shape
/// `(experts, rows, cols)` and offset in the tensor data.
struct BankStack {
    name: String,
    bands: usize,
    dtype: candle_core::quantized::GgmlDType,
    dims: (usize, usize, usize),
    offset: u64,
}

/// The expert stacks of the layer at `prefix` an expert bank reads, in the
/// order it reads them — `None` where a stack is missing, is not three-way
/// `[n_router, rows, cols]`, or does not split into its bands.
fn bank_stacks(ct: &gguf_file::Content, prefix: &str, n_router: usize) -> Option<Vec<BankStack>> {
    let name = |t: &str| format!("{prefix}.{t}.weight");
    let stacks: Vec<(String, usize)> = if experts_fused(ct, prefix) {
        vec![(name("ffn_gate_up_exps"), 2), (name("ffn_down_exps"), 1)]
    } else {
        vec![
            (name("ffn_gate_exps"), 1),
            (name("ffn_up_exps"), 1),
            (name("ffn_down_exps"), 1),
        ]
    };
    stacks
        .into_iter()
        .map(|(name, bands)| {
            let info = ct.tensor_infos.get(&name)?;
            let [e, rows, cols] = info.shape.dims()[..] else {
                return None;
            };
            if e != n_router || rows % bands != 0 {
                return None;
            }
            Some(BankStack {
                name,
                bands,
                dtype: info.ggml_dtype,
                dims: (e, rows, cols),
                offset: info.offset,
            })
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn load_experts_into_a_bank<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    prefix: &str,
    placement: &super::hybrid::LayerPlacement,
    card: &Device,
    n_router: usize,
    slots: usize,
    most_ids: usize,
    routing: MoeRoutingConfig,
) -> Result<Option<(Vec<super::ExpertFfn>, super::moe_bank::ExpertBank)>, SwarmError> {
    use super::moe_bank::{ExpertBank, PinnedHost, PinnedStack};
    let Some(stacks) = bank_stacks(ct, prefix, n_router) else {
        return Ok(None);
    };
    // gate, up, down: the type and input width each product reads.
    let (first, last) = (&stacks[0], &stacks[stacks.len() - 1]);
    let up_t = if stacks.len() == 2 {
        first.dtype
    } else {
        stacks[1].dtype
    };
    let widths = [first.dims.2, last.dims.2];
    if !super::StackedExperts::fit(true, [first.dtype, up_t, last.dtype], widths, routing) {
        return Ok(None);
    }
    let mut read = Vec::with_capacity(stacks.len());
    for stack in &stacks {
        let at = ct.tensor_data_offset + stack.offset;
        let mut fill = |bytes: &mut [u8]| {
            reader.seek(std::io::SeekFrom::Start(at))?;
            reader.read_exact(bytes)?;
            Ok(())
        };
        let held = PinnedStack::read(stack.dtype, stack.dims, stack.bands, |len| match placement
            .bank_pinning()
        {
            Some(pinning) => pinning.filled(len, &mut fill),
            None => PinnedHost::filled(card, len, &mut fill).map(|(block, _)| block),
        })
        .map_err(|e| SwarmError::Internal(format!("{}: {e}", stack.name)))?;
        read.push(held);
    }
    // gate, up, down as (views, the bank's addresses).
    let mut bands: Vec<(Vec<QTensor>, super::moe_bank::BankedProjection)> = Vec::new();
    let mut hosts: Vec<std::sync::Arc<dyn candle_core::quantized::host_blocks::HostBytes>> =
        Vec::new();
    for stack in read {
        hosts.push(stack.owner.clone());
        for (views, projection) in stack.views.into_iter().zip(stack.projections) {
            bands.push((views, projection));
        }
    }
    let [(gate, gate_p), (up, up_p), (down, down_p)]: [_; 3] = bands.try_into().map_err(|_| {
        SwarmError::Internal(format!("{prefix}: an expert bank needs 3 projections"))
    })?;
    let bank = ExpertBank::new(
        card,
        n_router,
        slots.min(n_router),
        [&gate_p, &up_p, &down_p],
        most_ids,
        hosts,
    )
    .map_err(|e| SwarmError::Internal(format!("{prefix}: {e}")))?;
    let experts = gate
        .into_iter()
        .zip(up)
        .zip(down)
        .map(|((g, u), d)| {
            Ok(super::ExpertFfn {
                gate: QMatMul::from_qtensor(g)?,
                up: QMatMul::from_qtensor(u)?,
                down: QMatMul::from_qtensor(d)?,
            })
        })
        .collect::<Result<Vec<_>, candle_core::Error>>()
        .map_err(SwarmError::internal)?;
    Ok(Some((experts, bank)))
}

/// A layer's routed experts as one QUANTIZED matrix each
/// (`split_expert_stack`), in router order.
fn load_experts_one_by_one<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    prefix: &str,
    device: &Device,
    n_router: usize,
) -> Result<Vec<super::ExpertFfn>, SwarmError> {
    let name = |t: &str| format!("{prefix}.{t}.weight");
    let (gate, up) = if experts_fused(ct, prefix) {
        let [gate, up] = split_expert_stack_rows(ct, reader, &name("ffn_gate_up_exps"), device)?;
        (gate, up)
    } else {
        (
            split_expert_stack(ct, reader, &name("ffn_gate_exps"), device)?,
            split_expert_stack(ct, reader, &name("ffn_up_exps"), device)?,
        )
    };
    let down = split_expert_stack(ct, reader, &name("ffn_down_exps"), device)?;
    if gate.len() != n_router || up.len() != n_router || down.len() != n_router {
        return Err(SwarmError::Internal(format!(
            "{prefix}: the router chooses among {n_router} experts, the stacks hold {}/{}/{}",
            gate.len(),
            up.len(),
            down.len()
        )));
    }
    gate.into_iter()
        .zip(up)
        .zip(down)
        .map(|((g, u), d)| {
            Ok(super::ExpertFfn {
                gate: QMatMul::from_qtensor(g)?,
                up: QMatMul::from_qtensor(u)?,
                down: QMatMul::from_qtensor(d)?,
            })
        })
        .collect::<Result<Vec<_>, candle_core::Error>>()
        .map_err(SwarmError::internal)
}

/// Whether a family's router renormalizes its top-k weights when the GGUF does
/// not say (`{arch}.expert_weights_norm` absent). llama.cpp hardcodes this in
/// each family's graph rather than writing a key, so the answer is per family:
/// `qwen2moe.cpp` passes `norm_w = false` and `qwen3moe.cpp` `true` (read
/// 2026-09-25). Everything else keeps the long-standing default of `true`.
///
/// DeepSeek-2 and GLM-4.5 read the key, and llama.cpp's default when it is
/// absent is `false` (`llama-hparams.h`) — which is what the DeepSeek
/// converter MEANS by leaving it out: it writes the key only when
/// `norm_topk_prob` is true (`conversion/deepseek.py`, read 2026-11-02).
fn moe_renormalizes_by_default(arch: &str) -> bool {
    !matches!(arch, "qwen2moe" | "deepseek2" | "glm4moe")
}

/// The gating a family's router uses when the GGUF does not say
/// (`{arch}.expert_gating_func` absent, or llama.cpp's `NONE`, 0): sigmoid for
/// GLM-4.5 (`glm4-moe.cpp` sets it) and Inkling 2 (`inkling2.cpp` asks for it
/// by name), softmax for every other family here.
fn moe_gating_by_default(arch: &str) -> MoeGatingFunc {
    if matches!(arch, "glm4moe" | "inkling2" | "inkling2_loop") {
        MoeGatingFunc::Sigmoid
    } else {
        MoeGatingFunc::Softmax
    }
}

/// The number a family multiplies its picked experts' weights by
/// (`{arch}.expert_weights_scale`, HF's `routed_scaling_factor`), from the
/// file's figure `read`. Only the families whose llama.cpp loader READS the
/// key take it — DeepSeek-2, GLM-4.5 and Inkling 2 among those here
/// (`deepseek2.cpp`, `glm4-moe.cpp`, master read 2026-11-02; `inkling2.cpp`,
/// 2026-12-31); every other graph is handed
/// llama.cpp's default 0, which `build_moe_ffn` skips, as it skips 1.
fn moe_weights_scale(arch: &str, read: Option<f32>) -> f32 {
    match read {
        Some(s)
            if matches!(arch, "deepseek2" | "glm4moe" | "inkling2" | "inkling2_loop")
                && s != 0.0 =>
        {
            s
        }
        _ => 1.0,
    }
}

/// A layer's output scale — Gemma 4's `layer_output_scale`, one number the
/// layer's whole output is multiplied by (llama.cpp's `out_scale`) — or `None`
/// for a file that carries none.
fn layer_output_scale<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    prefix: &str,
) -> Result<Option<f64>, SwarmError> {
    let name = format!("{prefix}.layer_output_scale.weight");
    if !ct.tensor_infos.contains_key(&name) {
        return Ok(None);
    }
    let value = ct
        .tensor(reader, &name, &Device::Cpu)
        .and_then(|t| t.dequantize(&Device::Cpu))
        .and_then(|t| t.flatten_all()?.to_vec1::<f32>())
        .map_err(|e| SwarmError::Internal(format!("{name}: {e}")))?;
    match value.as_slice() {
        [scale] => Ok(Some(f64::from(*scale))),
        _ => Err(SwarmError::Internal(format!(
            "{name} holds {} numbers, expected one",
            value.len()
        ))),
    }
}

/// A layer's per-layer embedding — Gemma 4 E2B/E4B's `inp_gate`, `proj` and
/// `post_norm` (llama.cpp `per_layer_inp_gate` / `per_layer_proj` /
/// `per_layer_post_norm`) — on `device`, or `None` for a file without one. A
/// layer carrying part of it is refused: run without the rest it would write
/// nonsense.
fn per_layer_embedding<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    prefix: &str,
    device: &Device,
    eps: f64,
) -> Result<Option<Box<super::PerLayerEmbedding>>, SwarmError> {
    let names = ["inp_gate", "proj", "post_norm"].map(|n| format!("{prefix}.{n}.weight"));
    let present = names
        .iter()
        .filter(|n| ct.tensor_infos.contains_key(n.as_str()))
        .count();
    if present == 0 {
        return Ok(None);
    }
    if present < names.len() {
        return Err(SwarmError::Internal(format!(
            "{prefix} carries only part of a per-layer embedding ({present} of inp_gate, proj, \
             post_norm)"
        )));
    }
    let [inp_gate, proj, post_norm] = names.map(|name| {
        ct.tensor(reader, &name, device)
            .map_err(|e| SwarmError::Internal(format!("{name}: {e}")))
    });
    Ok(Some(Box::new(super::PerLayerEmbedding {
        inp_gate: QMatMul::from_qtensor(inp_gate?).map_err(SwarmError::internal)?,
        proj: QMatMul::from_qtensor(proj?).map_err(SwarmError::internal)?,
        post_norm: RmsNorm::from_qtensor(post_norm?, eps).map_err(SwarmError::internal)?,
    })))
}

/// What builds a forward's per-layer inputs (Gemma 4 E2B/E4B,
/// `split::per_layer`), for the first segment of a file carrying
/// `per_layer_token_embd` — the table on the processor
/// (`gguf_meta::host_resident`), its projection and norm on `device` — or
/// `None` for every other file.
fn per_layer_inputs<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    arch: &str,
    block_count: usize,
    device: &Device,
    eps: f64,
) -> Result<Option<super::PerLayerInputs>, SwarmError> {
    // Qwen4's table of word groups has the same name and is no input of every
    // layer: the one layer that reads it holds it (`split::word_groups`).
    let names = || ct.tensor_infos.keys().map(String::as_str);
    if !ct.tensor_infos.contains_key(super::PER_LAYER_TOKEN_TABLE)
        || super::word_groups::reading_layer(names()).is_some()
    {
        return Ok(None);
    }
    let width_key = format!("{arch}.embedding_length_per_layer_input");
    let width = ct
        .metadata
        .get(&width_key)
        .and_then(|v| v.to_u32().ok())
        .ok_or_else(|| SwarmError::Internal(format!("missing GGUF metadata: {width_key}")))?
        as usize;
    let table = ct
        .tensor(reader, super::PER_LAYER_TOKEN_TABLE, &Device::Cpu)
        .map_err(|e| SwarmError::Internal(format!("{}: {e}", super::PER_LAYER_TOKEN_TABLE)))?;
    let model_proj = ct
        .tensor(reader, "per_layer_model_proj.weight", device)
        .map_err(|e| SwarmError::Internal(format!("per_layer_model_proj: {e}")))?;
    let proj_norm = ct
        .tensor(reader, "per_layer_proj_norm.weight", device)
        .map_err(|e| SwarmError::Internal(format!("per_layer_proj_norm: {e}")))?;
    let inputs = super::PerLayerInputs::new(
        table,
        QMatMul::from_qtensor(model_proj).map_err(SwarmError::internal)?,
        RmsNorm::from_qtensor(proj_norm, eps).map_err(SwarmError::internal)?,
        block_count,
        width,
    )
    .map_err(SwarmError::internal)?;
    tracing::info!(
        layers = block_count,
        width,
        table_mb = inputs.table_bytes() >> 20,
        "Loaded per-layer inputs: the table stays in the machine's memory, a row a token"
    );
    Ok(Some(inputs))
}

/// Layer `layer_idx`'s KV source as an index into this segment's layers —
/// Gemma 4's shared-KV layers read an earlier layer's cache
/// (`gguf_meta::kv_sources`), `None` for a layer keeping its own. A source
/// outside the segment, or a shared layer with no earlier layer of its kind,
/// is refused: either would answer from a cache nothing wrote.
fn segment_kv_source(
    sources: &[Option<usize>],
    layer_idx: usize,
    layer_start: usize,
) -> Result<Option<usize>, SwarmError> {
    match sources.get(layer_idx).copied().flatten() {
        None => Ok(None),
        Some(src) if src < layer_idx && src >= layer_start => Ok(Some(src - layer_start)),
        Some(src) => Err(SwarmError::Internal(format!(
            "layer {layer_idx} reads layer {src}'s cache, which this segment (from layer \
             {layer_start}) does not hold before it"
        ))),
    }
}

/// Whether layer `prefix` uses its K projection's output as V: a Gemma 4
/// global layer, which carries no `attn_v` (llama.cpp's
/// `use_alternative_attention`, "if v_proj is not present, use Kcur as Vcur").
/// Every other family's file carries one, and its absence stays an error.
fn value_is_key(ct: &gguf_file::Content, gemma4: bool, prefix: &str) -> bool {
    gemma4
        && !ct
            .tensor_infos
            .contains_key(&format!("{prefix}.attn_v.weight"))
}

/// The token ids a model file says are never to be sampled —
/// `tokenizer.ggml.suppress_tokens`, which llama.cpp merges into every
/// request's logit bias (`common/sampling.cpp`, "model suppress tokens"; Gemma
/// 4's 12B lists `<audio|>` and `<image|>`). Ids past the head's `vocab` are
/// dropped: they name no logit. Empty without the key.
fn suppressed_token_ids(
    metadata: &std::collections::HashMap<String, gguf_file::Value>,
    vocab: usize,
) -> Vec<usize> {
    let Some(Ok(listed)) = metadata
        .get("tokenizer.ggml.suppress_tokens")
        .map(gguf_file::Value::to_vec)
    else {
        return Vec::new();
    };
    listed
        .iter()
        .filter_map(|v| match v {
            gguf_file::Value::I32(id) => usize::try_from(*id).ok(),
            gguf_file::Value::U32(id) => Some(*id as usize),
            _ => None,
        })
        .filter(|&id| id < vocab)
        .collect()
}

/// The row the output head adds to every row of logits so the file's
/// suppressed tokens are never chosen (`SplitModel::suppressed_logits`, #282):
/// [`SUPPRESSED_LOGIT`](super::executor::SUPPRESSED_LOGIT) at each listed id, 0
/// elsewhere, built once on the head's device — so a captured decode step adds
/// it without a copy from the host — and at each of `padded`, the rows a head
/// holds past its vocabulary (`inkling2::padded_tokens`). `None` when the file
/// lists none and pads nothing.
fn suppressed_logits_row(
    metadata: &std::collections::HashMap<String, gguf_file::Value>,
    padded: std::ops::Range<usize>,
    vocab: usize,
    device: &Device,
) -> Result<Option<candle_core::Tensor>, SwarmError> {
    let ids = suppressed_token_ids(metadata, vocab);
    if ids.is_empty() && padded.is_empty() {
        return Ok(None);
    }
    let mut row = vec![0f32; vocab];
    for id in ids.iter().copied().chain(padded.clone()) {
        row[id] = super::executor::SUPPRESSED_LOGIT;
    }
    tracing::debug!(tokens = ?ids, ?padded, "The model file's suppressed tokens are never sampled");
    candle_core::Tensor::from_vec(row, vocab, device)
        .map(Some)
        .map_err(|e| SwarmError::Internal(format!("suppressed_tokens row: {e}")))
}

/// The device a split model loads onto: the card when there is one and the
/// worker was not told to use the processor (`force_cpu`, from
/// `inference.gpu_layers = 0`), the processor otherwise.
///
/// The ONE place a worker picks the card, so it is also where the card's
/// memory pool is told to keep what it frees (`inference::cuda_pool`,
/// `docs/FUTURE_WORK.md` #146) — a model that reached the card any other way
/// would run with a pool that hands memory back to the driver at every
/// synchronize. Guard: `every_split_model_reaches_the_card_through_load_device`.
/// The card is given its second pool here too, the one conversations' caches
/// come from (`cuda_pool::give_caches_their_own_pool`, #367 (d)).
///
/// And where the worker's one allocation probe runs (`cuda_pool::probe_once`),
/// before the model's weights take the memory — so every worker that uses the
/// card measures the host's allocation path once (#762).
///
/// And where a process that holds no card turns on the repacked processor
/// weights (#559, [`repack_processor_weights_here`]): a load on the processor
/// repacks, a load on a card turns it off.
pub(super) fn load_device(force_cpu: bool) -> Device {
    if force_cpu {
        processor_repack(true);
        return Device::Cpu;
    }
    // A load borrowing a card-held head runs where the head lives — the
    // lender's device and stream, already set up by its own load (#458); a
    // sibling drafter's, on its target's (#541 (a)).
    if let Some(device) =
        super::device_of_the_lent_head().or_else(super::sibling_drafter::card_a_sibling_joins)
    {
        processor_repack(device.is_cpu());
        return device;
    }
    let device = Device::cuda_if_available(0).unwrap_or(Device::Cpu);
    processor_repack(device.is_cpu());
    crate::inference::cuda_pool::keep_freed_memory(&device);
    crate::inference::cuda_pool::give_caches_their_own_pool(&device);
    crate::inference::cuda_pool::probe_once(&device);
    device
}

/// Set by a process that may repack its processor weights (#559): the model
/// worker and `examples/prefill_bench`. Never by the test suite — the switch is
/// process-wide, and a test beside it expecting plain weights would see
/// whichever another test left.
static MAY_REPACK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// This process's processor Q4_K, Q5_K, Q6_K, Q2_K, Q3_K and Q8_0 weights may be repacked
/// four rows at a time (FUTURE_WORK #559: a Q4_K_M file's prompt 1.44-1.63× as
/// fast, one decoded row 1-4% slower) — from its next load on the processor.
/// `SWARMLLM_CPU_REPACK=0` is the A/B: the plain layout, as before; `=q4k`
/// repacks Q4_K weights alone (the A/B of the Q6_K kernel); `=no-q2k`,
/// `=no-q3k`, `=no-q80`, `=no-q5k`, `=no-ptq` or several, comma-separated, leave
/// that kind plain (its kernel's A/B). PTQ1_0 is repacked on ARM alone
/// (`repack::Kind::PAYS_HERE`).
///
/// And each is read into large memory pages only while the machine has free
/// ones (`inference::large_pages`).
pub fn repack_processor_weights_here() {
    candle_core::quantized::ggml_file::before_each_weight_read(
        crate::inference::large_pages::before_filling,
    );
    let kinds = RepackKinds::read(&std::env::var("SWARMLLM_CPU_REPACK").unwrap_or_default());
    MAY_REPACK.store(kinds.any, std::sync::atomic::Ordering::Relaxed);
    for &(dtype, on) in &kinds.on {
        candle_core::quantized::repack::set_repacked(dtype, on);
    }
}

/// What `SWARMLLM_CPU_REPACK` asks for, read token by token (comma-separated,
/// spaces ignored): `0` repacks nothing, `q4k` Q4_K alone, `no-<kind>` (`no-q5k`,
/// `no-q80`, … — `repack::kind_token`) leaves that kind plain; anything else, or
/// nothing, repacks every kind.
#[derive(Debug, PartialEq, Eq)]
struct RepackKinds {
    any: bool,
    /// Each kind `repack::KINDS` lists, and whether this process repacks it.
    on: Vec<(candle_core::quantized::GgmlDType, bool)>,
}

impl RepackKinds {
    fn read(set: &str) -> Self {
        use candle_core::quantized::{repack, GgmlDType};
        let said: Vec<&str> = set.split(',').map(str::trim).collect();
        let q4k_alone = said.contains(&"q4k");
        let on = repack::KINDS
            .iter()
            .map(|&dtype| {
                let off = format!("no-{}", repack::kind_token(dtype).unwrap_or_default());
                let on = if q4k_alone {
                    dtype == GgmlDType::Q4K
                } else {
                    !said.contains(&off.as_str())
                };
                (dtype, on)
            })
            .collect();
        Self {
            any: !said.contains(&"0"),
            on,
        }
    }
}

/// On for a load on the processor in a process that opted in, off for a load on
/// a card: a process holding a card copies processor-held weights to it for
/// every prompt (`layers::weight_on`, `QTensor::stack_some`), and each copy of a
/// repacked one would pay an un-interleave (`repack::Repacked::bytes`).
fn processor_repack(no_card: bool) {
    let on = no_card && MAY_REPACK.load(std::sync::atomic::Ordering::Relaxed);
    let was = candle_core::quantized::repack::cpu_repack();
    candle_core::quantized::repack::set_cpu_repack(on);
    if candle_core::quantized::repack::cpu_repack() && !was {
        tracing::info!(
            "Processor Q4_K, Q5_K, Q6_K, Q2_K, Q3_K and Q8_0 weights are repacked four rows at a time on this machine \
             (SWARMLLM_CPU_REPACK=0 keeps the file's layout)"
        );
    }
}

/// The card's free memory as a load on `device` reads it: what `nvidia-smi`
/// reports free, plus what this worker's own pool keeps to hand out again
/// (`cuda_pool::reusable_bytes` — a range loaded into a worker that has
/// already served). The figure the loader's line is drawn on
/// (`kv_budget::kv_headroom_bytes`). Where NVIDIA's library gives no reading, the
/// driver's own word to this process: a load without either knew no room, kept
/// none for a conversation and refused no question (2027-01-02). `None` when
/// neither can be read: unknown, never zero.
fn card_free_bytes(device: &Device) -> Option<u64> {
    let free = crate::model::auto_manage::vram::query_gpu_vram_free_mb()
        .map(|free_mb| free_mb.saturating_mul(1024 * 1024))
        .or_else(|| super::kv_budget::device_free_and_total_bytes(device).map(|(free, _)| free))?;
    Some(free.saturating_add(crate::inference::cuda_pool::reusable_bytes(device)))
}

/// The card's free memory as a load in this worker would read it NOW, before
/// anything is loaded (`DaemonMsg::ReadCardFree`, #365): the card picked the
/// way a load picks it ([`load_device`] — the worker's own context is part of
/// what the load finds taken) and read the way the loader reads it
/// ([`card_free_bytes`]). The daemon sizes a card/processor split by it, so
/// the split it sends fills the share the load will take. `None` without a
/// card.
pub(crate) fn card_free_for_a_load() -> Option<u64> {
    let device = load_device(false);
    if !device.is_cuda() {
        return None;
    }
    card_free_bytes(&device)
}

/// The card's free memory as the driver itself gives it to this process
/// (`kv_budget::device_free_and_total_bytes`): what a running model's
/// conversations are admitted by, and on Windows less than the card's size less
/// what is in use, by what Windows keeps for the desktop. On an 8 GB card with
/// the screen off, 7,114 MB where [`card_free_for_a_load`] read 7,863, and a
/// model placed whole by the second refused every question (2027-01-01).
/// `None` without a card.
pub(crate) fn card_free_by_the_driver() -> Option<u64> {
    let device = load_device(false);
    if !device.is_cuda() {
        return None;
    }
    super::kv_budget::device_free_and_total_bytes(&device).map(|(free, _total)| free)
}

/// Of [`card_free_for_a_load`], what this worker's own memory pool holds
/// freed for its next allocation (`cuda_pool::reusable_bytes`): the room a
/// growth of this worker loads into before the driver gives it any (#481
/// (5)). `None` without a card.
pub(crate) fn card_pool_reusable_for_a_load() -> Option<u64> {
    let device = load_device(false);
    device
        .is_cuda()
        .then(|| crate::inference::cuda_pool::reusable_bytes(&device))
}

/// Qwen4's mix of its residual streams, read from the tensors named `at`_`…`: a
/// layer half's (`blk.N.hc_attn`, `blk.N.hc_ffn`) or the output head's
/// (`output_hc`), which joins nothing and so has no `inject`.
fn read_stream_mixer<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    file: &mut R,
    at: &str,
    streams: usize,
    eps: f64,
    device: &Device,
) -> Result<LayerInput, SwarmError> {
    use crate::inference::residual_streams::{Down, StreamMixer};
    let has = |what: &str| ct.tensor_infos.contains_key(&format!("{at}_{what}.weight"));
    let mut tensor = |what: &str| {
        let name = format!("{at}_{what}.weight");
        ct.tensor(file, &name, device)
            .map_err(|e| SwarmError::Internal(format!("{name}: {e}")))
    };
    let matrix = |t| QMatMul::from_qtensor(t).map_err(SwarmError::internal);
    let weight = tensor("norm")?
        .dequantize(device)
        .map_err(SwarmError::internal)?;
    let down = if has("down_inject") {
        Down::WithInject(matrix(tensor("down_inject")?)?)
    } else {
        Down::Apart {
            down: matrix(tensor("down")?)?,
            inject: if has("inject") {
                Some(matrix(tensor("inject")?)?)
            } else {
                None
            },
        }
    };
    let up = matrix(tensor("up")?)?;
    let width = (ct.tensor_infos.get("token_embd.weight"))
        .and_then(|rows| rows.shape.dims().last().copied())
        .unwrap_or_default();
    StreamMixer::new(&weight, streams, width, eps, down, up)
        .map(|mixer| LayerInput::Streams(Box::new(mixer)))
        .map_err(|e| SwarmError::Internal(format!("{at}: {e}")))
}

/// Qwen4's table of word groups for layer `layer`, whose weights go to
/// `device` — `None` for every layer that reads none.
fn read_word_groups<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    file: &mut R,
    layer: usize,
    streams: Option<usize>,
    eps: f64,
    device: &Device,
    on_disk: Option<&super::word_groups::TableOnDisk>,
) -> Result<Option<Box<super::WordGroups>>, SwarmError> {
    use super::word_groups::{Described, Weights};
    use crate::inference::residual_streams::StreamNorm;
    let described = Described::read(ct)
        .map_err(|part| SwarmError::Internal(format!("{part}: not read by this build")))?;
    let Some(described) = described.filter(|d| d.layer == layer) else {
        return Ok(None);
    };
    let (Some(streams), Some(on_disk), Some(info)) = (
        streams,
        on_disk,
        ct.tensor_infos.get(super::PER_LAYER_TOKEN_TABLE),
    ) else {
        return Err(SwarmError::ServiceUnavailable(
            "This computer does not hold the model's table of word groups, which its first \
             layers read"
                .into(),
        ));
    };
    let mut tensor = |what: &str| {
        let name = format!("blk.{layer}.ple_{what}.weight");
        ct.tensor(file, &name, device)
            .map_err(|e| SwarmError::Internal(format!("{name}: {e}")))
    };
    let mut norm = |what: &str| {
        let weight = tensor(what)?
            .dequantize(device)
            .map_err(SwarmError::internal)?;
        StreamNorm::new(&weight, streams, eps).map_err(SwarmError::internal)
    };
    let (norm_key, norm_query, norm_conv) =
        (norm("norm_key")?, norm("norm_query")?, norm("norm_conv")?);
    let matrix = |t| QMatMul::from_qtensor(t).map_err(SwarmError::internal);
    let weights = Weights {
        key: matrix(tensor("key")?)?,
        value: matrix(tensor("value")?)?,
        norm_key,
        norm_query,
        norm_conv,
        conv: tensor("conv1d")?
            .dequantize(device)
            .map_err(SwarmError::internal)?,
    };
    let words = super::WordGroups::new(described, info, on_disk, weights)
        .map_err(|e| SwarmError::Internal(format!("word groups: {e}")))?;
    tracing::info!(
        layer,
        table_mb = super::tensor_byte_size(info) >> 20,
        table = %on_disk.path.display(),
        "Reading the model's table of word groups from the disk, a few rows a word"
    );
    Ok(Some(Box::new(words)))
}

impl SplitModel {
    /// Load a partial model from a GGUF file, only loading the specified layer range.
    ///
    /// - `layer_start..layer_end`: the transformer block range this node owns
    /// - `is_first`: if true, also loads the embedding table
    /// - `is_last`: if true, also loads the final norm and LM head
    /// - `force_cpu`: mirrors `inference.gpu_layers == 0` — skip CUDA entirely
    pub fn load_from_gguf(
        gguf_path: &Path,
        layer_start: usize,
        layer_end: usize,
        is_first: bool,
        is_last: bool,
        force_cpu: bool,
    ) -> Result<Self, SwarmError> {
        let file = std::fs::File::open(gguf_path).map_err(SwarmError::Io)?;
        // SAFETY: `memmap2::Mmap::map` is unsafe because the OS guarantees the
        // mapping is valid only as long as the underlying file content does
        // not change concurrently. We hold the `File` for the whole call, the
        // GGUF file is read-only and atomically published by HF/our shard
        // download path (no in-place truncation/rewriting), and we drop both
        // the file handle and the mmap before this function returns.
        //
        // The non-obvious safety question is whether returned tensors alias
        // the mmap memory after we drop it. They do not: `gguf_file::Content::
        // tensor` reads each block via `ct.tensor(file, name, device)`, which
        // calls `read_to_end` on the cursor and constructs `QTensor` /
        // `Tensor` from a heap-allocated `Vec<u8>` owned by the candle layer
        // (see candle's `quantized::ggml_file::qtensor_from_ggml`). The
        // `parallel_data: Some(mmap.as_ref())` slice path used inside
        // `load_model_from_content` makes per-thread `Cursor`s over the mmap
        // for *parallel reads* of the same blocks, but the read still
        // copies into a `Vec` before constructing the tensor. No tensor
        // returned from this loader retains a reference to the mmap region.
        let mmap = unsafe { memmap2::Mmap::map(&file) }
            .map_err(|e| SwarmError::Internal(format!("Failed to mmap GGUF: {e}")))?;
        let mut file = std::io::Cursor::new(mmap.as_ref());
        let ct = gguf_file::Content::read(&mut file).map_err(|e| {
            SwarmError::Internal(format!(
                "Failed to read GGUF: {}",
                super::explain_gguf_parse_error(&e)
            ))
        })?;

        let device = load_device(force_cpu);
        if device.is_cuda() {
            tracing::info!(layers = %(layer_start..=layer_end).count(), layer_start, layer_end, "Split model using CUDA GPU");
        } else if force_cpu {
            tracing::info!(layers = %(layer_start..=layer_end).count(), layer_start, layer_end, "Split model using CPU (gpu_layers = 0)");
        } else {
            tracing::info!(layers = %(layer_start..=layer_end).count(), layer_start, layer_end, "Split model using CPU (no CUDA available)");
        }

        // This range's own placement where the daemon sent one
        // (`split::placement_of`, #265), else the spawn's.
        let placement = crate::inference::split::placement_of(layer_start, layer_end);
        let word_table = super::word_groups::TableOnDisk::in_a_whole_file(&ct, gguf_path);
        Self::load_model_from_content(
            ct,
            &mut file,
            device,
            SplitLoadOptions {
                layer_start,
                layer_end,
                is_first,
                is_last,
                parallel_data: Some(mmap.as_ref()),
                gpu_layers: placement.gpu_layers,
                cpu_expert_layers: placement.cpu_expert_layers,
                expert_slots: placement.expert_slots,
                guess_head_beside_first: false,
                block_drafter_charged: None,
                word_table: word_table.as_ref(),
            },
        )
    }

    /// Shared model loading body for both GGUF and shard paths.
    ///
    /// Parses GGUF metadata, loads tensors by architecture, extracts tokenizer/
    /// vocabulary/chat template, and constructs the SplitModel.
    ///
    /// On a card the whole load allocates from the long-lived pool
    /// (`candle_core::long_lived::allocating_long_lived`, #367 (d)): weights
    /// outlive every forward, and the gaps a load leaves among them are filled
    /// by the conversations' caches, which share that pool — loaded into the
    /// forwards' pool, the gaps stayed there for the worker's life (~100 MB a
    /// trim could not give back on a split segment of the 7B, 2026-12-05),
    /// with nothing long-lived to fill them. The forwards' pool keeps only
    /// what a forward frees whole. Prior art: vLLM loads weights inside
    /// `CuMemAllocator`'s `tag="weights"` pool and the KV cache in
    /// `tag="kv_cache"`, both apart from the activations' allocator
    /// (`gpu_worker.py`: `load_model`, `initialize_from_config`); its cache is
    /// made once, ours grows, so here one pool holds both.
    ///
    /// The vocabulary and its tokenizer are made beside the weights, on a thread
    /// of their own (#424): after them, they kept a first reply waiting ~90 ms
    /// for a vocabulary of 128,000.
    fn load_model_from_content<R: std::io::Read + std::io::Seek>(
        ct: gguf_file::Content,
        file: &mut R,
        device: Device,
        opts: SplitLoadOptions<'_>,
    ) -> Result<Self, SwarmError> {
        std::thread::scope(|beside| {
            let words = beside.spawn(|| {
                let began = std::time::Instant::now();
                let words = super::gguf_meta::GgufTokenizerMeta::from_content(&ct);
                let tokenizer = words.build_tokenizer();
                (words, tokenizer, began.elapsed())
            });
            candle_core::long_lived::allocating_long_lived(|| {
                Self::read_model_from_content(&ct, file, device, opts, words)
            })
        })
    }

    fn read_model_from_content<R: std::io::Read + std::io::Seek>(
        ct: &gguf_file::Content,
        mut file: &mut R,
        device: Device,
        opts: SplitLoadOptions<'_>,
        words: std::thread::ScopedJoinHandle<'_, Words>,
    ) -> Result<Self, SwarmError> {
        let SplitLoadOptions {
            layer_start,
            layer_end,
            is_first,
            is_last,
            parallel_data,
            gpu_layers,
            cpu_expert_layers,
            expert_slots,
            guess_head_beside_first,
            block_drafter_charged,
            word_table,
        } = opts;
        // Detect architecture prefix from GGUF metadata
        let arch_str = super::gguf_arch_str(ct);
        let model_arch = ModelArch::from_gguf_arch(&arch_str);

        tracing::info!(arch = %model_arch, "Detected model architecture");

        // Asked before the hyperparameters are read: a family this build has
        // no loader for may lack the keys `from_content` requires.
        if !model_arch.is_supported() {
            return Err(super::ModelRefusal::Architecture(arch_str).into_error());
        }

        // Extract the shared hyperparameters via the unified GgufTensorMeta
        // path so gguf_meta.rs remains the single source of truth for field
        // parsing. Architecture-specific extras (context_length, Gemma
        // softcaps) stay inline since they're not part of the base metadata.
        let meta = super::GgufTensorMeta::from_content(ct)?;
        // Every load of a model's layers passes here — a request served on
        // this node and a segment served for a peer alike — so a model the
        // router let through (no header there to ask) is refused before it
        // repeats one word for half a minute (field report 2026-10-15).
        if let Some(refusal) = meta.refusal() {
            return Err(refusal.into_error());
        }
        // Gemma 4 E2B/E4B: a layer reading an earlier layer's cache, or a
        // per-layer input only the embedding step builds, runs only where one
        // process holds every layer (`GgufTensorMeta::runs_only_whole`). The
        // planner offers no other placement once it has read the header; a
        // range planned before that is refused rather than run without what
        // its layers read — as `Validation`, which every holder would answer
        // alike (no failover, no penalty for the peer).
        if meta.runs_only_whole()
            && !(is_first && is_last && layer_start == 0 && layer_end >= meta.block_count)
        {
            return Err(SwarmError::Validation(format!(
                "This model runs only whole on one computer — its layers share what they \
                 remember and read inputs built from the prompt's words — and this computer \
                 was asked for layers {layer_start}..{layer_end} of {}",
                meta.block_count
            )));
        }
        // Qwen4's table of word groups is read by the prompt's words, which
        // only the segment that embeds them has: the layer that reads it runs
        // there. The planner offers no cut before it
        // (`GgufTensorMeta::first_cut`); a range planned without the header is
        // refused here, as above.
        if let Some(layer) = meta.word_groups_layer() {
            let holds_it = (layer_start..layer_end).contains(&layer);
            if holds_it && !(is_first && layer_start == 0) {
                return Err(SwarmError::Validation(format!(
                    "Layer {layer} of this model reads the prompt's words, so it runs only \
                     together with the layers before it — and this computer was asked for \
                     layers {layer_start}..{layer_end}"
                )));
            }
        }
        let head_count = meta.head_count;
        // The widest layer's — what every model-wide estimate charges each
        // layer. A layer is built with its own (`attention_shapes`).
        let head_count_kv = meta.head_count_kv;
        let attention_shapes = super::gguf_meta::attention_shapes(ct)?;
        let block_count = meta.block_count;
        let embedding_length = meta.embedding_length;
        let head_dim = meta.head_dim;
        let rope_dim = meta.rope_dim;
        let rms_norm_eps = meta.rms_norm_eps;
        let rope_freq_base = meta.rope_freq_base;
        let arch = &arch_str; // keep a reference for the extras below

        // Arch-specific metadata lookups (context length, Gemma softcaps,
        // DeepSeek MoE/MLA params) that aren't part of the shared base.
        let md_get = |suffix: &str| {
            let key = format!("{arch}.{suffix}");
            ct.metadata
                .get(&key)
                .ok_or_else(|| SwarmError::Internal(format!("Missing GGUF metadata: {key}")))
        };

        // R132: per-arch MoE router policy. GGUF metadata
        // `{arch}.expert_gating_func` (uint: 1=softmax / 2=sigmoid;
        // matches llama.cpp's enum) + `{arch}.expert_weights_norm`
        // (bool). Missing keys fall back to (Softmax, renormalize) —
        // matches Mixtral / Qwen3-MoE with `norm_topk_prob=true` /
        // Llama 4 default. Differentiates DeepSeek-V2 strict (no
        // renorm) and DeepSeek-V3 (sigmoid gate).
        let moe_routing = if matches!(model_arch, ModelArch::Llama4) {
            // llama.cpp's Llama 4 graph reads NO routing key: it passes sigmoid
            // gating and `norm_w = false`, and applies each weight to the
            // expert's INPUT (`models/llama4.cpp` + `build_moe_ffn`'s
            // `weight_before_ffn`; the same in master and in 0.3.16, read
            // 2026-09-25). Our generic softmax + renormalize gave every token
            // of the top-1 Scout a weight of 1.0 on the output.
            MoeRoutingConfig {
                gating_func: MoeGatingFunc::Sigmoid,
                renormalize_weights: false,
                weight_before_ffn: true,
                weights_scale: 1.0,
            }
        } else if matches!(model_arch, ModelArch::Gemma4 | ModelArch::GptOss) {
            // Gemma 4's graph reads no routing key either: softmax over every
            // expert, the top k renormalized (`norm_w = true`), weights on the
            // output (`models/gemma4.cpp`, master read 2026-10-16) — what
            // softmax over the k picks computes (`topk_host`). gpt-oss's
            // computes the same weights another way: the top k of the raw
            // logits, softmax over those k (`SOFTMAX_WEIGHT`, `norm_w =
            // false`; `models/openai-moe.cpp`, master read 2026-11-02), and
            // reads no `expert_weights_scale`.
            MoeRoutingConfig {
                gating_func: MoeGatingFunc::Softmax,
                renormalize_weights: true,
                weight_before_ffn: false,
                weights_scale: 1.0,
            }
        } else {
            MoeRoutingConfig {
                gating_func: match md_get("expert_gating_func")
                    .and_then(|v| v.to_u32().map_err(SwarmError::internal))
                {
                    Ok(2) => MoeGatingFunc::Sigmoid,
                    Ok(n) if n != 0 => MoeGatingFunc::Softmax,
                    _ => moe_gating_by_default(&arch_str),
                },
                renormalize_weights: md_get("expert_weights_norm")
                    .and_then(|v| v.to_bool().map_err(SwarmError::internal))
                    .unwrap_or_else(|_| moe_renormalizes_by_default(&arch_str)),
                weight_before_ffn: false,
                weights_scale: moe_weights_scale(
                    &arch_str,
                    md_get("expert_weights_scale")
                        .and_then(|v| v.to_f32().map_err(SwarmError::internal))
                        .ok(),
                ),
            }
        };
        // llama.cpp reads `expert_group_count` for EVERY family and, above 1,
        // first keeps the `expert_group_used_count` groups whose two best
        // selection scores sum highest, then picks the top k inside them
        // (`llama-model.cpp` `load_hparams`, `llama-graph.cpp` `build_moe_ffn`;
        // DeepSeek-V3's 8 groups). This engine picks among every expert, so a
        // file that limits the groups is refused, never answered from experts
        // its model would not have chosen.
        let group_count = |key: &str| {
            md_get(key)
                .and_then(|v| v.to_u32().map_err(SwarmError::internal))
                .ok()
        };
        if let Some(groups) = group_count("expert_group_count").filter(|&g| g > 1) {
            let used = group_count("expert_group_used_count");
            if used != Some(groups) {
                return Err(SwarmError::Internal(format!(
                    "{arch}: experts chosen within {} of {groups} groups is not supported",
                    used.map_or_else(|| "an unstated number".to_string(), |u| u.to_string())
                )));
            }
        }
        tracing::debug!(
            gating_func = ?moe_routing.gating_func,
            renormalize = moe_routing.renormalize_weights,
            weights_scale = moe_routing.weights_scale,
            "Loaded MoE routing config from GGUF"
        );

        let mut context_length = md_get("context_length")
            .and_then(|v| v.to_u32().map_err(SwarmError::internal))
            .unwrap_or(UNDECLARED_CONTEXT_LENGTH as u32) as usize;
        // One rule, in `split::effective_context_length`; the branches below only
        // decide what to SAY about it. Computing it here as well is how the
        // loader, the VRAM estimator and `/v1/models` would come to disagree
        // about the same number.
        let effective = super::effective_context_length(context_length);
        if let Some(cap) = super::max_seq_len_override() {
            if cap < context_length {
                tracing::info!(
                    gguf_context_length = context_length,
                    override_value = cap,
                    "Clamping context_length to MAX_SEQ_LEN_OVERRIDE — KV-cache and RoPE table sized to override"
                );
                context_length = effective;
            }
        } else {
            // No explicit override. Two independent reductions apply, in order.
            //
            // 1. A default ceiling (65,536 since 2026-12-14, #604: an agent's
            //    first turn is 6-40K tokens). This bounds how far a conversation
            //    may grow, and with it how large the KV cache can get: a 128K
            //    declaration lets one conversation grow to a 128K cache. The
            //    cache's GROWTH is budgeted at runtime (2. below), so the
            //    ceiling is a bound, not a reservation.
            //
            //    Until 2026-08-07 it was worse than that — the cache allocated
            //    `max_seq_len` on its first append, so a 128K declaration was a
            //    128K *allocation* for a twenty-token chat. `new_kv_cache` now
            //    grows on demand, so this is a ceiling rather than a
            //    reservation. It still matters: growth is only bounded because
            //    this number is.
            //
            //    Measured on an RTX 3070 with llama-3.2-1b-instruct-q8-0:
            //    serving the full declared context cost 7138 MiB and serving
            //    4096 cost 3110 MiB, at an identical 46-53 tok/s.
            if context_length > DEFAULT_MAX_SEQ_LEN {
                tracing::info!(
                    gguf_context_length = context_length,
                    default_context = DEFAULT_MAX_SEQ_LEN,
                    "Using the default {DEFAULT_MAX_SEQ_LEN}-token context — this model declares \
                     {context_length}; the cache grows only as a conversation does, within this \
                     worker's memory. Raise it with inference.max_seq_len_override",
                );
                context_length = effective;
            }
        }
        debug_assert_eq!(
            context_length, effective,
            "the loader must serve exactly the context the estimator charges for"
        );

        // 2. Record how much GPU memory this segment's KV cache may occupy in
        //    total. This USED to shrink `context_length` so that one
        //    conversation at its full length would fit, because the cache
        //    reserved its whole ceiling on the first append. It no longer
        //    does (`layers::new_kv_cache` grows in quanta), so clamping here
        //    would shorten every user's context to guard a case most never
        //    reach — and it never bounded concurrency anyway, since it sized
        //    for ONE conversation.
        //
        //    What replaces it is a budget checked at runtime, before a forward
        //    claims another quantum, against what the WHOLE store holds. See
        //    `kv_budget::quantum_exceeds_headroom`. The failure mode improves
        //    too: instead of a context silently cut at load and kept for the
        //    daemon's life, a request is refused with 503 at the moment memory
        //    is actually short — which in a swarm routes it to a peer.
        //
        //    **Recorded whatever the context setting** (FUTURE_WORK #194). It
        //    used to be skipped when `inference.max_seq_len_override` was set
        //    — "an explicit setting wins" — a rule inherited from the
        //    load-time shrink above it replaced (2907cb7e), where it meant
        //    "never shorten a context the operator named". The runtime budget
        //    shortens nothing; it refuses one request that does not fit NOW.
        //    Skipped, a card holding a model for an agent (the override is
        //    how the README tells agent users to make room for their prompt)
        //    admitted every prompt and let the cache spill into host memory —
        //    the 1-3 tok/s crawl #440 removed for everyone else — and the
        //    load-time fallback it claimed as a backstop runs before the
        //    cache grows, so it never saw the overflow.
        let mut kv_budget_bytes: Option<u64> = None;
        let mut kv_growth = KvGrowth::default();
        // How many of this segment's layers `device` holds — every one, unless
        // the pool placed part of the segment on the processor (hybrid). The
        // SAME answer the placement below acts on (`hybrid::layers_on_device`):
        // the budget must charge the card for what it holds, not for the whole
        // segment, or a 36-of-40 placement is told it has 15 MB for
        // conversations (#104).
        let hybrid_ok = super::hybrid::arch_supports_hybrid(&model_arch);
        let segment_layer_count = layer_end.min(block_count).saturating_sub(layer_start);
        let device_layers = super::hybrid::layers_on_device(
            gpu_layers,
            hybrid_ok,
            device.is_cuda(),
            segment_layer_count,
        );
        // Which of them the processor holds: one run of offsets into the
        // segment (`hybrid::processor_run`, the pool's own answer for the same
        // count) — where `hybrid::run_place` puts it: the first layers of a
        // segment that does not start the model (#461 (4)), the tail of one
        // that does, or for a whole model whose card could guess a run early
        // in the middle, so its card keeps both ends and can guess without
        // it. Empty where the card holds every layer, or on the processor.
        //
        // How many of those card-held layers, from the start, keep their
        // routed experts in the machine's memory (#138 (3)) — on a card, for
        // an architecture whose split has been checked, never more than the
        // card holds. The SAME count the placement below acts on and the card
        // budget takes those experts' bytes off by. They are counted from the
        // segment's FIRST layers, which a middle or a first run would take,
        // so a load keeping experts in RAM keeps the tail: the pool never asks
        // for both (`CardSplit::ExpertsInRam` holds every layer on the card);
        // only `test-split --gpu-layers N --cpu-moe-layers M` by hand does.
        let experts_in_ram_layers = match cpu_expert_layers {
            Some(n) if hybrid_ok && device.is_cuda() => n.min(device_layers),
            _ => 0,
        };
        let processor_run = super::hybrid::processor_run(
            segment_layer_count,
            device_layers,
            if experts_in_ram_layers == 0 {
                super::hybrid::run_place(
                    ct,
                    layer_start,
                    layer_start + segment_layer_count,
                    is_first,
                    is_last,
                )
            } else {
                super::hybrid::RunPlace::Tail
            },
        );
        let experts_in_ram_bytes = crate::inference::split::routed_expert_bytes(
            ct,
            layer_start,
            layer_start + experts_in_ram_layers,
        );
        // The card bytes those layers' expert banks take (#366 (5)): charged
        // to the card's weights below, so the conversations' budget is what
        // is left beside them.
        let expert_slots = expert_slots.unwrap_or(0);
        let bank_bytes = if experts_in_ram_layers > 0 && expert_slots > 0 {
            crate::inference::split::banked_expert_bytes(
                ct,
                layer_start,
                layer_start + experts_in_ram_layers,
                expert_slots,
            )
        } else {
            0
        };
        // What a conversation's cache costs as it grows over layers `from..to`
        // kept on a card or on the processor (`kv_budget::KvGrowth`), read off
        // the header by the ONE layout every estimate before a load reads too
        // (`kv_budget::KvLayout`): each layer by its own shape, a
        // sliding-window layer charged its window (FUTURE_WORK #281).
        let kv_layout = super::kv_budget::KvLayout::read(ct, &meta, context_length)?;
        let kv_growth_over =
            |from: usize, to: usize, on_card: bool| kv_layout.growth(from, to, on_card);
        // The positions a budget holds, as the logs below state it: the whole
        // context where the cost stops growing inside the budget.
        let affordable = |growth: &KvGrowth, budget: u64| match growth.positions_within(budget) {
            usize::MAX => context_length,
            positions => positions,
        };
        // The cache ON `device`, needed by both devices' guards below — a
        // card's guard must not count the cache of layers it does not hold:
        // those before the processor's run and those after it.
        let growth = kv_growth_over(
            layer_start,
            layer_start + processor_run.start,
            device.is_cuda(),
        )
        .plus(kv_growth_over(
            layer_start + processor_run.end,
            layer_start + segment_layer_count,
            device.is_cuda(),
        ));
        // A card/processor split's OTHER memory (#262): the processor-held
        // layers keep their caches in the machine's, which the card's budget
        // neither covers nor may be charged with. The daemon's figure when it
        // handed one (`--kv-budget-bytes`), else what the machine has
        // available less the margin — the same bound a processor worker is
        // held to as the machine fills (`budget_reconciled_with_device`, every
        // claim). Ollama weighs a split's processor share against the
        // machine's memory the same way (`llm/server.go`).
        let mut host_kv_budget_bytes: Option<u64> = None;
        let mut host_kv_growth = KvGrowth::default();
        if device.is_cuda() && device_layers < segment_layer_count {
            host_kv_growth = kv_growth_over(
                layer_start + processor_run.start,
                layer_start + processor_run.end,
                false,
            );
            host_kv_budget_bytes = machine_room_bytes();
            if let Some(budget) = host_kv_budget_bytes {
                tracing::info!(
                    processor_layers = segment_layer_count - device_layers,
                    budget_mb = budget / (1024 * 1024),
                    kv_bytes_per_position = host_kv_growth.per_position(),
                    affordable_tokens = affordable(&host_kv_growth, budget),
                    "Card/processor split: the processor-held layers' conversation cache is \
                     charged to this machine's memory, the card-held layers' to the card"
                );
            }
        }
        // A range ending the model serves from the output head this model
        // process already holds on its device, where one is lent (#458) — and
        // then the head is neither read again nor weighed again below.
        let lent_head = is_last
            .then(|| ct.tensor_infos.get("output.weight"))
            .flatten()
            .and_then(|info| {
                super::lent_output_head(info, &device)
                    .map(|head| (head, super::tensor_byte_size(info)))
            });
        if device.is_cuda() {
            let rows_on_demand = ct
                .tensor_infos
                .get("token_embd.weight")
                .is_some_and(|info| {
                    super::token_embedding::rows_on_demand_eligible(
                        &device,
                        info.ggml_dtype,
                        info.shape.dims(),
                    )
                });
            // The weights THE CARD holds: its layers — every one outside the
            // processor's run —, less the experts kept in the machine's
            // memory, plus the head this segment carries (on `device` in a
            // hybrid split too) and the token table where it is kept there
            // (`token_table_in_system_memory`).
            let weight_bytes = segment_weight_bytes(
                ct,
                layer_start,
                layer_start + segment_layer_count,
                is_first,
                is_last,
                rows_on_demand,
            )
            .saturating_sub(layers_own_bytes(
                ct,
                layer_start + processor_run.start,
                layer_start + processor_run.end,
            ))
            .saturating_sub(experts_in_ram_bytes)
            .saturating_add(bank_bytes)
            // Already on the card, in the free memory read below as used.
            .saturating_sub(lent_head.as_ref().map_or(0, |(_, bytes)| *bytes));

            // A missing nvidia-smi means "unknown", never "zero" — a budget
            // of zero would refuse every request, which is far worse than the
            // no-budget behaviour that preceded this.
            // The ONE reading a split's spawn sized it by too
            // (`card_free_for_a_load`, #365).
            if let Some(free_bytes) = card_free_bytes(&device) {
                let free_mb = free_bytes / (1024 * 1024);
                // The line a run wholly on the card is held to, or a part's
                // (`kv_budget::CardHolds`): as the pool that placed it read it.
                let holds = if processor_run.is_empty() && experts_in_ram_bytes == 0 {
                    super::kv_budget::CardHolds::EveryLayer
                } else {
                    super::kv_budget::CardHolds::APart
                };
                let budget = super::kv_budget::kv_headroom_bytes(weight_bytes, free_bytes, holds);
                kv_budget_bytes = Some(budget);
                kv_growth = growth;
                // How far the budget stretches, stated in the units a user
                // thinks in. Logged at INFO when the whole declared context
                // fits and WARN when it does not, because the second case is
                // one where a long conversation can be refused mid-way.
                let affordable = affordable(&growth, budget);
                if affordable >= context_length {
                    tracing::info!(
                        context = context_length,
                        affordable_tokens = affordable,
                        free_vram_mb = free_mb,
                        "GPU KV-cache budget comfortably covers this model's context"
                    );
                } else if affordable == 0 {
                    // NOT the same case as the one below, and it must not say
                    // "shorter conversations are unaffected" — at zero, NOTHING
                    // is unaffected. Every request to this worker is refused
                    // whatever its length.
                    //
                    // The comment above guards nvidia-smi being UNREADABLE
                    // ("unknown, never zero"). This is the other way in: it read
                    // fine and reported so little free memory that the budget
                    // came out at zero, which the `Some(budget)` check then
                    // enforces literally. Measured on this node 2026-08-25
                    // 23:22:48 — six refusals followed, including a 42-token
                    // conversation, plus a 4-way concurrent batch that failed
                    // outright and a streamed reply that came back empty.
                    //
                    // Admission charges KV at `ADMISSION_KV_CONTEXT` and so
                    // should have refused this placement; free memory evidently
                    // fell between the admission decision and the load. The
                    // model still comes up here and then serves nothing, which
                    // is worse than running slowly on the processor — see
                    // `docs/FUTURE_WORK.md`.
                    tracing::warn!(
                        context = context_length,
                        free_vram_mb = free_mb,
                        weight_mb = weight_bytes / (1024 * 1024),
                        kv_bytes_per_position = growth.per_position(),
                        "There is no free graphics memory left for this model's conversation \
                         cache, so it cannot serve from the card — moving it to the processor, \
                         which is slower but answers. Close other GPU programs, or unload \
                         another model, and it will use the card again",
                    );
                    // REFUSE the placement rather than completing it.
                    //
                    // Coming up here means coming up broken: the worker is
                    // alive, advertised and accepting requests, and 503s every
                    // one of them — measured 2026-08-25, six refusals in eleven
                    // minutes including a 42-token conversation, a 4-way batch
                    // that failed outright, and a streamed reply that returned
                    // empty. Serving slowly on the processor beats serving
                    // nothing at all, and that is the choice being made here.
                    //
                    // The error carries `NO_KV_CACHE_ROOM_MARKER`, which
                    // `worker_ipc::permanent_gpu_failure` matches to pin the
                    // model to the CPU; the pool lifts that pin as soon as any
                    // GPU memory is freed, so a transient shortage costs one
                    // model load rather than the rest of the run.
                    //
                    // This is deliberately NOT a load-time device switch. The
                    // daemon charged this model against the VRAM budget at
                    // admission, so quietly landing it in RAM instead would
                    // leave both budgets describing something that is not
                    // there — see `ModelProcessPool::charges_ram`. Placement
                    // changes go through the pool.
                    return Err(SwarmError::ServiceUnavailable(format!(
                        "{} — this model needs about {} MB for a {}-token conversation cache, \
                         and the card has none left after its {} MB of weights; running it on \
                         the processor instead, which is slower but answers",
                        crate::inference::worker_ipc::NO_KV_CACHE_ROOM_MARKER,
                        growth.bytes_for(context_length) / (1024 * 1024),
                        context_length,
                        weight_bytes / (1024 * 1024),
                    )));
                } else {
                    tracing::warn!(
                        context = context_length,
                        affordable_tokens = affordable,
                        free_vram_mb = free_mb,
                        weight_mb = weight_bytes / (1024 * 1024),
                        kv_bytes_per_position = growth.per_position(),
                        "Free GPU memory covers about {affordable} tokens of conversation, \
                         short of this model's {context_length}-token context. Shorter \
                         conversations are unaffected; a long one may be refused once memory \
                         runs out. Close other GPU programs or use a smaller model to raise \
                         this",
                    );
                }
            }
        } else if !device.is_cuda() {
            // A CPU worker's budget is handed to it by the daemon at spawn
            // (`--kv-budget-bytes`, computed at admission from the node's RAM
            // budget). With it in place admission charges a typical context
            // instead of the whole ceiling, and a conversation that outgrows
            // the room is refused here — 503, re-routed — instead of swapping
            // the machine or, before 2026-08-21, never loading at all.
            if let Some(budget) = super::cpu_kv_budget_bytes() {
                kv_budget_bytes = Some(budget);
                kv_growth = growth;
                let affordable = affordable(&growth, budget);
                tracing::info!(
                    context = context_length,
                    affordable_tokens = affordable,
                    budget_mb = budget / (1024 * 1024),
                    kv_bytes_per_position = growth.per_position(),
                    "CPU KV-cache budget: conversations up to about {affordable} tokens fit \
                     in this node's memory budget; longer ones are refused and re-routed"
                );
            }
        }

        // Gemma 2 attention logit soft-capping (from GGUF metadata)
        let attn_logit_softcap = ct
            .metadata
            .get(&format!("{arch}.attn_logit_softcapping"))
            .and_then(|v| v.to_f32().ok())
            .filter(|&v| v > 0.0);

        // Sliding-window attention (Gemma 2), per layer — `SlidingWindow` is
        // the one reading.
        let sliding_window = super::SlidingWindow::read(ct);
        if let Some(window) = sliding_window.as_ref() {
            tracing::debug!(
                window = window.size,
                windowed_layers = (layer_start..layer_end)
                    .filter(|&il| window.for_layer(il).is_some())
                    .count(),
                "Sliding-window attention"
            );
        }
        // A query scale other than 1/sqrt(head_dim) (Gemma 2's 27B, Gemma 4) —
        // the one reading is `split::queries_scaled`, per layer since a layer's
        // head width is its own.
        let shape_of = |layer_idx: usize| attention_shapes[layer_idx];
        let query_scale_of =
            |layer_idx: usize| super::queries_scaled(ct, shape_of(layer_idx).head_dim);
        if let Some(scale) = query_scale_of(layer_start) {
            tracing::debug!(?scale, "Queries scaled for the family's attention scale");
        }
        // Gemma 4: V is normalised per head with no weight before it is cached
        // (`ggml_rms_norm(Vcur)`), and a global layer with no V projection uses
        // its K projection's output as V (`use_alternative_attention`).
        let gemma4 = matches!(model_arch, ModelArch::Gemma4);
        let v_rms_norm = gemma4.then_some(rms_norm_eps);
        // Gemma 4 E2B/E4B: the layers that read an earlier layer's cache
        // instead of keeping their own (`gguf_meta::kv_sources`).
        let kv_sources = super::kv_sources(ct);

        // Gemma 2 final logit soft-capping (from GGUF metadata)
        let final_logit_softcap = ct
            .metadata
            .get(&format!("{arch}.final_logit_softcapping"))
            .and_then(|v| v.to_f32().ok())
            .filter(|&v| v > 0.0);

        // The layers that turn nothing by position (Muse Glimmer), off the
        // file's own pattern whatever the window's A/B arm says.
        let turned = model_arch
            .turns_windowed_layers_only()
            .then(|| super::SlidingWindow::from_file(ct))
            .flatten();
        let turns_nothing = |layer_idx: usize| {
            turned
                .as_ref()
                .is_some_and(|w| w.for_layer(layer_idx).is_none())
        };
        let output_norm_eps = model_arch.output_norm_eps().unwrap_or(rms_norm_eps);

        let use_rope_contiguous = model_arch.use_rope_contiguous();
        let qk_rms_norm_after_rope = model_arch
            .norms_heads_after_rope()
            .then_some(crate::inference::layers::AfterRope::Weighted);
        let activation = model_arch.default_activation();

        // Long RoPE (SuRoPE) for Phi-3.5 and similar extended-context models
        let longrope = load_longrope_factors(ct, &mut file, arch, context_length);
        // Per-pair divisors and the attention factor, when the file carries any.
        let rope_factors = if let Some((factors, attn_factor)) = longrope {
            tracing::info!(
                factors_len = factors.len(),
                attn_factor,
                "Using Long RoPE (SuRoPE)"
            );
            Some((factors, attn_factor))
        } else if let Some(factors) = super::rope::rope_freqs_here(ct, &mut file, arch, rope_dim) {
            // Llama 3.1/3.2's scaling, as llama.cpp applies it: each pair's
            // angle divided by its factor, no attention scaling (#124).
            tracing::info!(
                factors_len = factors.len(),
                "Using the model's RoPE frequency factors (rope_freqs)"
            );
            Some((factors, 1.0))
        } else {
            None
        };
        // How each layer turns — `split::rope::LayerRope`, the one reading:
        // a scaling on every position (linear or YaRN), and Gemma 3's windowed
        // layers at a base and scaling of their own.
        let layer_rope = super::rope::LayerRope::read(ct, rope_freq_base);
        let rope_table =
            |dim: usize, base: f32, scaling: &super::rope::RopeScaling, file_factors: bool| {
                let factors = rope_factors
                    .as_ref()
                    .filter(|_| file_factors)
                    .map(|(factors, attn_factor)| (factors.as_slice(), *attn_factor));
                super::rope::tables_for(dim, base, scaling, factors, 0..context_length, &device)
                    .map_err(SwarmError::internal)
            };
        // A family that turns nothing (Inkling 2) names 0: its layers read no
        // table, and the smallest there is stands for it.
        let (cos, sin) = rope_table(rope_dim.max(2), rope_freq_base, &layer_rope.scaling, true)?;
        let windowed_rope = match layer_rope.windowed {
            Some(w) => {
                tracing::info!(
                    windowed_base = w.base,
                    windowed_scaling = ?w.scaling,
                    windowed_dim = ?w.dim,
                    windowed_file_factors = w.file_factors,
                    base = rope_freq_base,
                    scaling = ?layer_rope.scaling,
                    "Sliding-window layers rotate at their own base"
                );
                Some((
                    w.window,
                    rope_table(
                        w.dim.unwrap_or(rope_dim),
                        w.base,
                        &w.scaling,
                        w.file_factors,
                    )?,
                ))
            }
            None => None,
        };
        if layer_rope.scaling != super::rope::RopeScaling::NONE {
            tracing::info!(scaling = ?layer_rope.scaling, "RoPE scaling");
        }
        // Where each layer of this segment goes.
        //
        // `gpu_layers` is a decision made by `ModelProcessPool` and passed in;
        // nothing here inspects free VRAM. When it is `None`, or the device is
        // not a card, every layer goes on `device` exactly as before — so a
        // model that fits, and every processor-only node, takes an unchanged
        // path.
        if (gpu_layers.is_some() || cpu_expert_layers.is_some()) && device.is_cuda() && !hybrid_ok {
            tracing::warn!(
                arch = %model_arch,
                "Hybrid placement was requested but is not verified for this architecture — \
                 loading the whole segment on the graphics card instead. See \
                 hybrid::arch_supports_hybrid"
            );
        }
        let placement = match device_layers < segment_layer_count {
            true => {
                let n = device_layers;
                let run = (
                    layer_start + processor_run.start,
                    layer_start + processor_run.end,
                );
                tracing::info!(
                    gpu_layers = n,
                    segment_layers = segment_layer_count,
                    processor_from = run.0,
                    processor_to = run.1,
                    "Hybrid placement: {n} layers on the graphics card, layers {}..{} on the processor",
                    run.0,
                    run.1
                );
                super::hybrid::LayerPlacement::split(
                    layer_start,
                    device.clone(),
                    processor_run.clone(),
                    cos.clone(),
                    sin.clone(),
                )
                .map_err(SwarmError::internal)?
            }
            false => super::hybrid::LayerPlacement::uniform(
                layer_start,
                device.clone(),
                cos.clone(),
                sin.clone(),
            )
            .map_err(SwarmError::internal)?,
        }
        .with_experts_on_the_processor(experts_in_ram_layers)
        .with_expert_slots(expert_slots);
        let placement = match windowed_rope {
            Some((window, (cos, sin))) => placement
                .with_windowed_rope(window, cos, sin)
                .map_err(SwarmError::internal)?,
            None => placement,
        };
        // The banks' pinning, timed for the load (`moe_bank::BankPinning`).
        let placement = if bank_bytes > 0 {
            placement.with_bank_pinning(super::moe_bank::BankPinning::new(&device))
        } else {
            placement
        };
        if experts_in_ram_layers > 0 {
            tracing::info!(
                layers = experts_in_ram_layers,
                experts_mb = experts_in_ram_bytes >> 20,
                "Experts in the machine's memory: the routed experts of the first \
                 {experts_in_ram_layers} card-held layers stay in RAM, everything else of \
                 theirs on the graphics card"
            );
            if bank_bytes > 0 {
                tracing::info!(
                    slots = expert_slots,
                    bank_mb = bank_bytes >> 20,
                    "Expert banks: each of those layers keeps the {expert_slots} experts it \
                     used lately on the graphics card, copied in as it goes"
                );
            }
        }

        // Helper: create RmsNorm from GGUF weight tensor.
        // Note: GGUF norm weights for Gemma models already include the +1 offset
        // (added by convert_hf_to_gguf.py's modify_tensors), so we use them as-is.
        let make_norm = |qtensor: QTensor, eps: f64| -> Result<RmsNorm, SwarmError> {
            RmsNorm::from_qtensor(qtensor, eps).map_err(SwarmError::internal)
        };

        // Load embedding table only for first segment.
        //
        // Kept as an `Arc` so a weight-tied model can hand the SAME tensor to
        // its LM head below instead of loading `token_embd.weight` a second
        // time. That second load is why the tied models save more than the
        // dequantized-vs-quantized difference alone.
        //
        // A model with an output head of its own keeps it in the machine's
        // memory, but for a small whole one or a whole mixture
        // (`token_table_in_system_memory`,
        // #507): the lookup reads a few rows a forward and
        // `SplitModel::embed_tokens` copies them up.
        let table_device = if super::token_table_in_system_memory(
            is_first,
            is_last,
            super::TableFacts::read(ct),
        ) {
            Device::Cpu
        } else {
            device.clone()
        };
        let tok_embd_q: Option<std::sync::Arc<QTensor>> = if is_first {
            // A table that is this range's output head too is laid out as
            // the head is read, before the two share it.
            let the_head_too = is_last && !ct.tensor_infos.contains_key("output.weight");
            let table = if the_head_too && head_layout() != HeadLayout::File {
                read_the_head(ct, &mut file, "token_embd.weight", &table_device)
            } else {
                ct.tensor(&mut file, "token_embd.weight", &table_device)
            };
            Some(std::sync::Arc::new(table.map_err(|e| {
                SwarmError::Internal(format!("Failed to load embeddings: {e}"))
            })?))
        } else {
            None
        };

        let tok_embeddings = match &tok_embd_q {
            None => None,
            Some(q) => match TokenEmbedding::try_quantized(q, &table_device) {
                // Rows read out of the quantized table as they are looked up —
                // bit-identical to the dense path and several times smaller.
                Some(e) => Some(e),
                // Not eligible (a device with no gather — Metal; the processor
                // and a card both have one —, an unquantized table, or a row
                // that is not block-aligned: `rows_on_demand_eligible`):
                // dequantize the whole table, as before.
                //
                // Resident for the worker's whole life at EMBEDDING_DTYPE — on
                // a large-vocabulary model this is the biggest single
                // allocation the worker makes, so the narrower type is what
                // decides whether a modest GPU can serve the model at all.
                //
                // On CUDA candle has a specialised f16 dequantize kernel for
                // the QUANTIZED block types, so those avoid a transient f32
                // copy of the full table. An UNQUANTIZED GGUF (F16/BF16/F32 —
                // what HuggingFace offers as the "F16" variant) has no such
                // kernel and is converted via the host instead; see the
                // `has_dequantize_kernel` patch in
                // `vendor/candle/candle-core/src/quantized/cuda.rs`. Until that
                // patch this line was the single reason a CUDA node could not
                // serve an unquantized model at all: it loaded, then failed
                // every request.
                None => {
                    let dense = q
                        .dequantize_f16(&table_device)
                        .map_err(SwarmError::internal)?;
                    debug_assert_eq!(dense.dtype(), EMBEDDING_DTYPE);
                    Some(TokenEmbedding::Dense(Embedding::new(
                        dense,
                        embedding_length,
                    )))
                }
            },
        };

        // The embedding table is the largest single allocation on a
        // large-vocabulary model, and which path it took is the difference
        // between fitting on a modest card and not. Say so, rather than
        // leaving it to be inferred from total memory.
        if let Some(emb) = &tok_embeddings {
            tracing::info!(
                rows_read_on_demand = matches!(emb, TokenEmbedding::Quantized(_)),
                resident_mb = emb.resident_bytes() / (1024 * 1024),
                // Kept off the card where it may be (#507).
                in_system_memory = !table_device.same_device(&device),
                "Loaded token embedding table"
            );
        }
        // Gemma 4 E2B/E4B's per-layer inputs, built beside the embedding.
        let per_layer_inputs = if is_first {
            per_layer_inputs(ct, &mut file, arch, block_count, &device, rms_norm_eps)?
        } else {
            None
        };

        // Qwen4's residual streams; every other family has the one.
        let residual_streams = matches!(model_arch, ModelArch::Qwen4)
            .then(|| {
                md_get("hyper_connection.count")
                    .and_then(|v| v.to_u32().map_err(SwarmError::internal))
            })
            .transpose()?
            .map(|streams| streams as usize);
        let figures = super::model::FamilyFigures {
            embedding_norm: if model_arch.norms_its_embeddings() {
                let ones =
                    candle_core::Tensor::ones(embedding_length, candle_core::DType::F32, &device)
                        .map_err(SwarmError::internal)?;
                Some(RmsNorm::new(ones, rms_norm_eps))
            } else if is_first && matches!(model_arch, ModelArch::Inkling2) {
                Some(inkling2::embedding_norm(
                    ct,
                    &mut file,
                    &device,
                    embedding_length,
                    rms_norm_eps,
                )?)
            } else {
                None
            },
            logit_scale: matches!(model_arch, ModelArch::MuseGlimmer)
                .then(|| md_get("logit_scale").ok())
                .flatten()
                .and_then(|v| v.to_f32().ok())
                .map(f64::from),
            streams: residual_streams,
        };

        // Load output norm and LM head only for last segment
        let norm = if let (true, Some(streams)) = (is_last, residual_streams) {
            Some(read_stream_mixer(
                ct,
                &mut file,
                "output_hc",
                streams,
                rms_norm_eps,
                &device,
            )?)
        } else if is_last {
            let name = match model_arch {
                ModelArch::Lfm2 => lfm2::output_norm(ct),
                _ => "output_norm.weight",
            };
            let norm_tensor = ct
                .tensor(&mut file, name, &device)
                .map_err(|e| SwarmError::Internal(format!("Failed to load {name}: {e}")))?;
            Some(make_norm(norm_tensor, rms_norm_eps)?.into())
        } else {
            None
        };

        let output = if let Some((head, bytes)) = lent_head {
            tracing::info!(
                layers = format!("[{layer_start}..{layer_end})"),
                head_mb = bytes >> 20,
                "The output head this model process already holds serves this range too — \
                 not read a second time (#458)"
            );
            Some(head)
        } else if is_last {
            match read_the_head(ct, &mut file, "output.weight", &device) {
                // An untied model ships its own head.
                Ok(t) => Some(QMatMul::from_qtensor(t).map_err(SwarmError::internal)?),
                // Weight-tied: the head IS `token_embd.weight`. When this
                // segment is also the first one we already hold that tensor, so
                // share it rather than loading a second copy — on
                // llama-3.2-3b that copy is 308 MB, and it was resident
                // alongside a 751 MB dequantized one for every single-node run.
                Err(_) => {
                    let tied = match &tok_embd_q {
                        Some(q) => std::sync::Arc::clone(q),
                        None => std::sync::Arc::new(
                            read_the_head(ct, &mut file, "token_embd.weight", &device).map_err(
                                |e| {
                                    SwarmError::Internal(format!("Failed to load output head: {e}"))
                                },
                            )?,
                        ),
                    };
                    Some(QMatMul::from_arc(tied).map_err(SwarmError::internal)?)
                }
            }
        } else {
            None
        };
        let suppressed_logits = match &output {
            Some(head) => {
                let vocab = head.out_features().map_err(SwarmError::internal)?;
                let padded = inkling2::padded_tokens(ct, vocab);
                suppressed_logits_row(&ct.metadata, padded, vocab, &device)?
            }
            None => None,
        };

        // Load only the specified layer range (capped at actual block count)
        let layer_end = layer_end.min(block_count);
        let mut layers: Vec<LayerVariant> = Vec::with_capacity(layer_end - layer_start);
        // The file's next-token-prediction block, a guess head (#425); only
        // the Qwen 3.5 branch loads one.
        let mut mtp: Option<super::mtp::MtpHead> = None;
        // What that block keeps on the card (`SplitModel::guessers_card_bytes`).
        let mut mtp_card_bytes: u64 = 0;
        // A block drafter beside a first segment that will be attached on the
        // card, which then reads the output head there
        // (`SplitModel::block_drafter_takes_the_card`); set where a guess head
        // beside the segment is weighed.
        let mut block_drafter_takes_the_card = false;

        if matches!(model_arch, ModelArch::DeepSeek2) {
            // ── DeepSeek-V2/V3: MLA + MoE loading ──
            let ds_meta = DeepSeekMeta {
                n_experts: md_get("expert_count")
                    .and_then(|v| v.to_u32().map_err(SwarmError::internal))
                    .unwrap_or(0) as usize,
                n_experts_used: md_get("expert_used_count")
                    .and_then(|v| v.to_u32().map_err(SwarmError::internal))
                    .unwrap_or(6) as usize,
                n_shared_experts: md_get("expert_shared_count")
                    .and_then(|v| v.to_u32().map_err(SwarmError::internal))
                    .unwrap_or(0) as usize,
                kv_lora_rank: md_get("attention.kv_lora_rank")
                    .and_then(|v| v.to_u32().map_err(SwarmError::internal))
                    .unwrap_or(512) as usize,
                q_lora_rank: md_get("attention.q_lora_rank")
                    .and_then(|v| v.to_u32().map_err(SwarmError::internal))
                    .unwrap_or(0) as usize,
                key_length: md_get("attention.key_length")
                    .and_then(|v| v.to_u32().map_err(SwarmError::internal))
                    .unwrap_or(head_dim as u32) as usize,
                value_length: md_get("attention.value_length")
                    .and_then(|v| v.to_u32().map_err(SwarmError::internal))
                    .unwrap_or(head_dim as u32) as usize,
                rope_dim,
            };

            // DeepSeek RoPE may use a different dimension for MLA layers
            let mla_rope_dim = ds_meta.rope_dim;
            let (mla_cos, mla_sin) =
                precompute_freqs_cis(mla_rope_dim, rope_freq_base, context_length, &device)
                    .map_err(SwarmError::internal)?;

            tracing::info!(
                n_experts = ds_meta.n_experts,
                n_experts_used = ds_meta.n_experts_used,
                n_shared_experts = ds_meta.n_shared_experts,
                kv_lora_rank = ds_meta.kv_lora_rank,
                q_lora_rank = ds_meta.q_lora_rank,
                key_length = ds_meta.key_length,
                value_length = ds_meta.value_length,
                "Loading DeepSeek-V2/V3 MoE+MLA model"
            );

            for layer_idx in layer_start..layer_end {
                // Per-layer placement, applied by shadowing so that every
                // tensor load below picks up the right device with no
                // per-call-site edit — see `hybrid::LayerPlacement`.
                let device = placement.device_for(layer_idx);
                let (cos, sin) = placement.rope_for(layer_idx);
                let prefix = format!("blk.{layer_idx}");

                // Per-layer detection: MLA vs dense attention
                let has_mla = ct
                    .tensor_infos
                    .contains_key(&format!("{prefix}.attn_q_a.weight"));
                // Per-layer detection: MoE vs dense FFN
                let has_moe = ct
                    .tensor_infos
                    .contains_key(&format!("{prefix}.ffn_gate_exps.weight"));

                let attn_norm = ct
                    .tensor(&mut file, &format!("{prefix}.attn_norm.weight"), &device)
                    .map_err(|e| {
                        SwarmError::Internal(format!("Failed to load {prefix}.attn_norm: {e}"))
                    })?;
                let ffn_norm_t = ct
                    .tensor(&mut file, &format!("{prefix}.ffn_norm.weight"), &device)
                    .map_err(|e| {
                        SwarmError::Internal(format!("Failed to load {prefix}.ffn_norm: {e}"))
                    })?;

                if has_mla {
                    // MLA attention weights
                    let q_a = ct
                        .tensor(&mut file, &format!("{prefix}.attn_q_a.weight"), &device)
                        .map_err(|e| SwarmError::Internal(format!("{prefix}.attn_q_a: {e}")))?;
                    let q_a_norm_t = ct
                        .tensor(
                            &mut file,
                            &format!("{prefix}.attn_q_a_norm.weight"),
                            &device,
                        )
                        .map_err(|e| {
                            SwarmError::Internal(format!("{prefix}.attn_q_a_norm: {e}"))
                        })?;
                    let q_b = ct
                        .tensor(&mut file, &format!("{prefix}.attn_q_b.weight"), &device)
                        .map_err(|e| SwarmError::Internal(format!("{prefix}.attn_q_b: {e}")))?;
                    let kv_a = ct
                        .tensor(&mut file, &format!("{prefix}.attn_kv_a.weight"), &device)
                        .map_err(|e| SwarmError::Internal(format!("{prefix}.attn_kv_a: {e}")))?;
                    let kv_a_norm_t = ct
                        .tensor(
                            &mut file,
                            &format!("{prefix}.attn_kv_a_norm.weight"),
                            &device,
                        )
                        .map_err(|e| {
                            SwarmError::Internal(format!("{prefix}.attn_kv_a_norm: {e}"))
                        })?;
                    let kv_b = ct
                        .tensor(&mut file, &format!("{prefix}.attn_kv_b.weight"), &device)
                        .map_err(|e| SwarmError::Internal(format!("{prefix}.attn_kv_b: {e}")))?;
                    let wo = ct
                        .tensor(&mut file, &format!("{prefix}.attn_output.weight"), &device)
                        .map_err(|e| SwarmError::Internal(format!("{prefix}.attn_output: {e}")))?;

                    let attention = MlaWeights {
                        q_a: QMatMul::from_qtensor(q_a).map_err(SwarmError::internal)?,
                        q_a_norm: RmsNorm::from_qtensor(q_a_norm_t, rms_norm_eps)
                            .map_err(SwarmError::internal)?,
                        q_b: QMatMul::from_qtensor(q_b).map_err(SwarmError::internal)?,
                        kv_a: QMatMul::from_qtensor(kv_a).map_err(SwarmError::internal)?,
                        kv_a_norm: RmsNorm::from_qtensor(kv_a_norm_t, rms_norm_eps)
                            .map_err(SwarmError::internal)?,
                        kv_b: QMatMul::from_qtensor(kv_b).map_err(SwarmError::internal)?,
                        output: QMatMul::from_qtensor(wo).map_err(SwarmError::internal)?,
                        n_head: head_count,
                        key_length: ds_meta.key_length,
                        value_length: ds_meta.value_length,
                        kv_lora_rank: ds_meta.kv_lora_rank,
                        rope_dim: mla_rope_dim,
                        cos: mla_cos.clone(),
                        sin: mla_sin.clone(),
                    };

                    // FFN: MoE or dense
                    let ffn = if has_moe {
                        FfnVariant::MoE(load_moe_ffn(
                            ct,
                            &mut file,
                            &prefix,
                            &placement,
                            layer_idx,
                            ds_meta.n_experts_used,
                            moe_routing,
                            Activation::SiLU,
                        )?)
                    } else {
                        // Dense FFN for early DeepSeek layers
                        let (ffn_gate, ffn_up) =
                            gate_and_up_required(ct, &mut file, &prefix, &device)?;
                        let ffn_down = ct
                            .tensor(&mut file, &format!("{prefix}.ffn_down.weight"), &device)
                            .map_err(|e| SwarmError::Internal(format!("{prefix}.ffn_down: {e}")))?;
                        FfnVariant::Dense(Mlp {
                            ffn_gate: Some(ffn_gate),
                            ffn_down: QMatMul::from_qtensor(ffn_down)
                                .map_err(SwarmError::internal)?,
                            ffn_up,
                            activation: Activation::SiLU,
                        })
                    };

                    layers.push(LayerVariant::DeepSeek {
                        attention,
                        ffn,
                        attention_norm: make_norm(attn_norm, rms_norm_eps)?,
                        ffn_norm: make_norm(ffn_norm_t, rms_norm_eps)?,
                    });
                } else {
                    // Dense attention layer (first few DeepSeek layers use standard attention)
                    let attention_wq = ct
                        .tensor(&mut file, &format!("{prefix}.attn_q.weight"), &device)
                        .map_err(|e| SwarmError::Internal(format!("{prefix}.attn_q: {e}")))?;
                    let attention_wk = ct
                        .tensor(&mut file, &format!("{prefix}.attn_k.weight"), &device)
                        .map_err(|e| SwarmError::Internal(format!("{prefix}.attn_k: {e}")))?;
                    let attention_wv = ct
                        .tensor(&mut file, &format!("{prefix}.attn_v.weight"), &device)
                        .map_err(|e| SwarmError::Internal(format!("{prefix}.attn_v: {e}")))?;
                    let attention_wo = ct
                        .tensor(&mut file, &format!("{prefix}.attn_output.weight"), &device)
                        .map_err(|e| SwarmError::Internal(format!("{prefix}.attn_output: {e}")))?;
                    let attention_bq = ct
                        .tensor(&mut file, &format!("{prefix}.attn_q.bias"), &device)
                        .ok()
                        .map(|t| t.dequantize(&device))
                        .transpose()
                        .map_err(|e| SwarmError::Internal(format!("attn_q.bias: {e}")))?;
                    let attention_bk = ct
                        .tensor(&mut file, &format!("{prefix}.attn_k.bias"), &device)
                        .ok()
                        .map(|t| t.dequantize(&device))
                        .transpose()
                        .map_err(|e| SwarmError::Internal(format!("attn_k.bias: {e}")))?;
                    let attention_bv = ct
                        .tensor(&mut file, &format!("{prefix}.attn_v.bias"), &device)
                        .ok()
                        .map(|t| t.dequantize(&device))
                        .transpose()
                        .map_err(|e| SwarmError::Internal(format!("attn_v.bias: {e}")))?;

                    // Dense FFN for early DeepSeek layers
                    let (ffn_gate, ffn_up) = gate_and_up_required(ct, &mut file, &prefix, &device)?;
                    let ffn_down = ct
                        .tensor(&mut file, &format!("{prefix}.ffn_down.weight"), &device)
                        .map_err(|e| SwarmError::Internal(format!("{prefix}.ffn_down: {e}")))?;

                    // Dense DeepSeek layers use standard attention — wrap as LayerVariant::Dense
                    layers.push(LayerVariant::Dense(LayerWeights {
                        attention_wq: QMatMul::from_qtensor(attention_wq)
                            .map_err(SwarmError::internal)?,
                        attention_wk: Some(
                            QMatMul::from_qtensor(attention_wk).map_err(SwarmError::internal)?,
                        ),
                        attention_wv: Some(
                            QMatMul::from_qtensor(attention_wv).map_err(SwarmError::internal)?,
                        ),
                        attention_wo: QMatMul::from_qtensor(attention_wo)
                            .map_err(SwarmError::internal)?,
                        attention_bq,
                        attention_bk,
                        attention_bv,
                        attention_bo: attention_output_bias(ct, &mut file, &prefix, &device)?,
                        attn_gate: None,
                        attn_sinks: attention_sinks(ct, &mut file, &prefix, &device)?,
                        attention_norm: make_norm(attn_norm, rms_norm_eps)?,
                        attn_q_norm: None,
                        attn_k_norm: None,
                        ffn: FfnVariant::Dense(Mlp {
                            ffn_gate: Some(ffn_gate),
                            ffn_down: QMatMul::from_qtensor(ffn_down)
                                .map_err(SwarmError::internal)?,
                            ffn_up,
                            activation: Activation::SiLU,
                        }),
                        ffn_norm: make_norm(ffn_norm_t, rms_norm_eps)?,
                        post_attention_norm: None,
                        post_ffw_norm: None,
                        n_head: head_count,
                        n_kv_head: head_count_kv,
                        head_dim,
                        cos: cos.clone(),
                        sin: sin.clone(),
                        use_rope_contiguous,
                        attn_logit_softcap,
                        rope_dim,
                        skip_rope: false,
                        qk_rms_norm_after_rope: None,
                        sliding_window: None,
                        query_scale: None,
                        v_rms_norm: None,
                        output_scale: None,
                        per_layer_embedding: None,
                        kv_source: None,
                    }));
                }
            }
        } else if matches!(model_arch, ModelArch::Llama4) {
            // ── Llama 4 Scout/Maverick: iRoPE + MoE loading ──
            // iRoPE pattern: every 4th layer (index % 4 == 3) is NoPE (no positional encoding)
            // MoE: router selects top-k experts from stacked expert tensors

            // Read Llama 4 MoE metadata
            let n_experts = ct
                .metadata
                .get(&format!("{arch}.expert_count"))
                .and_then(|v| v.to_u32().ok())
                .unwrap_or(0) as usize;
            let n_experts_used = ct
                .metadata
                .get(&format!("{arch}.expert_used_count"))
                .and_then(|v| v.to_u32().ok())
                .unwrap_or(1) as usize;

            for layer_idx in layer_start..layer_end {
                // Per-layer placement, applied by shadowing so that every
                // tensor load below picks up the right device with no
                // per-call-site edit — see `hybrid::LayerPlacement`.
                let device = placement.device_for(layer_idx);
                let (cos, sin) = placement.rope_for(layer_idx);
                let prefix = format!("blk.{layer_idx}");
                let is_nope = layer_idx % 4 == 3; // NoPE every 4th layer

                let attention_wq = ct
                    .tensor(&mut file, &format!("{prefix}.attn_q.weight"), &device)
                    .map_err(|e| SwarmError::Internal(format!("{prefix}.attn_q: {e}")))?;
                let attention_wk = ct
                    .tensor(&mut file, &format!("{prefix}.attn_k.weight"), &device)
                    .map_err(|e| SwarmError::Internal(format!("{prefix}.attn_k: {e}")))?;
                let attention_wv = ct
                    .tensor(&mut file, &format!("{prefix}.attn_v.weight"), &device)
                    .map_err(|e| SwarmError::Internal(format!("{prefix}.attn_v: {e}")))?;
                let attention_wo = ct
                    .tensor(&mut file, &format!("{prefix}.attn_output.weight"), &device)
                    .map_err(|e| SwarmError::Internal(format!("{prefix}.attn_output: {e}")))?;
                let attn_norm = ct
                    .tensor(&mut file, &format!("{prefix}.attn_norm.weight"), &device)
                    .map_err(|e| SwarmError::Internal(format!("{prefix}.attn_norm: {e}")))?;
                let ffn_norm = ct
                    .tensor(&mut file, &format!("{prefix}.ffn_norm.weight"), &device)
                    .map_err(|e| SwarmError::Internal(format!("{prefix}.ffn_norm: {e}")))?;

                // QKV biases (optional)
                let attention_bq = ct
                    .tensor(&mut file, &format!("{prefix}.attn_q.bias"), &device)
                    .ok()
                    .map(|t| t.dequantize(&device))
                    .transpose()
                    .map_err(|e| SwarmError::Internal(format!("attn_q.bias: {e}")))?;
                let attention_bk = ct
                    .tensor(&mut file, &format!("{prefix}.attn_k.bias"), &device)
                    .ok()
                    .map(|t| t.dequantize(&device))
                    .transpose()
                    .map_err(|e| SwarmError::Internal(format!("attn_k.bias: {e}")))?;
                let attention_bv = ct
                    .tensor(&mut file, &format!("{prefix}.attn_v.bias"), &device)
                    .ok()
                    .map(|t| t.dequantize(&device))
                    .transpose()
                    .map_err(|e| SwarmError::Internal(format!("attn_v.bias: {e}")))?;

                // Check if this layer has MoE
                let has_moe = ct
                    .tensor_infos
                    .contains_key(&format!("{prefix}.ffn_gate_exps.weight"));

                let ffn = if has_moe && n_experts > 0 {
                    FfnVariant::MoE(load_moe_ffn(
                        ct,
                        &mut file,
                        &prefix,
                        &placement,
                        layer_idx,
                        n_experts_used,
                        moe_routing,
                        Activation::SiLU,
                    )?)
                } else {
                    // Dense FFN — gate is optional (absent in Starcoder2's 2-layer MLP)
                    let (ffn_gate, ffn_up) = gate_and_up(ct, &mut file, &prefix, &device)?;
                    let ffn_down_t = ct
                        .tensor(&mut file, &format!("{prefix}.ffn_down.weight"), &device)
                        .map_err(|e| SwarmError::Internal(format!("{prefix}.ffn_down: {e}")))?;
                    FfnVariant::Dense(Mlp {
                        ffn_gate,
                        ffn_down: QMatMul::from_qtensor(ffn_down_t)
                            .map_err(SwarmError::internal)?,
                        ffn_up,
                        activation,
                    })
                };

                // Both MoE and dense FFN layers use standard attention via LayerVariant::Dense.
                // The FfnVariant enum handles MoE vs dense FFN dispatch in the forward pass.
                layers.push(LayerVariant::Dense(LayerWeights {
                    attention_wq: QMatMul::from_qtensor(attention_wq)
                        .map_err(SwarmError::internal)?,
                    attention_wk: Some(
                        QMatMul::from_qtensor(attention_wk).map_err(SwarmError::internal)?,
                    ),
                    attention_wv: Some(
                        QMatMul::from_qtensor(attention_wv).map_err(SwarmError::internal)?,
                    ),
                    attention_wo: QMatMul::from_qtensor(attention_wo)
                        .map_err(SwarmError::internal)?,
                    attention_bq,
                    attention_bk,
                    attention_bv,
                    attention_bo: attention_output_bias(ct, &mut file, &prefix, &device)?,
                    attn_gate: None,
                    attn_sinks: attention_sinks(ct, &mut file, &prefix, &device)?,
                    attention_norm: make_norm(attn_norm, rms_norm_eps)?,
                    attn_q_norm: None,
                    attn_k_norm: None,
                    ffn,
                    ffn_norm: make_norm(ffn_norm, rms_norm_eps)?,
                    post_attention_norm: None,
                    post_ffw_norm: None,
                    n_head: head_count,
                    n_kv_head: head_count_kv,
                    head_dim,
                    cos: cos.clone(),
                    sin: sin.clone(),
                    use_rope_contiguous,
                    attn_logit_softcap,
                    rope_dim,
                    skip_rope: is_nope,
                    // llama.cpp `use_kq_norm`: on for every Llama 4 but the
                    // 128-expert Maverick, and only where RoPE runs.
                    qk_rms_norm_after_rope: (!is_nope && n_experts != 128)
                        .then_some(crate::inference::layers::AfterRope::Plain(rms_norm_eps)),
                    sliding_window: None,
                    query_scale: None,
                    v_rms_norm: None,
                    output_scale: None,
                    per_layer_embedding: None,
                    kv_source: None,
                }));
            }
        } else if matches!(model_arch, ModelArch::Inkling2) {
            // Every layer, always: such a model is refused in parts above
            // (`runs_only_whole`).
            let used = md_get("expert_used_count")
                .and_then(|v| v.to_u32().map_err(SwarmError::internal))?;
            layers = inkling2::read_runs(ct, &mut file, &placement, (used as usize, moe_routing))?;
        } else if model_arch.is_hybrid_ssm() {
            // ── Qwen 3.5: Gated DeltaNet layers + a full-attention layer every
            // `full_attention_interval`-th — written against llama.cpp's
            // `models/qwen35.cpp` and a real file's tensor list
            // (`docs/plans/qwen35_support.md`, FUTURE_WORK #117). The names
            // below are the GGUF's; llama.cpp's C++ members differ
            // (`attn_post_norm` ← `post_attention_norm`, `ssm_dt` ←
            // `ssm_dt.bias`), and reading the members as names is how the
            // first version of this loader could load no real file.
            let md_usize = |suffix: &str| -> Result<usize, SwarmError> {
                md_get(suffix)
                    .and_then(|v| v.to_u32().map_err(SwarmError::internal))
                    .map(|v| v as usize)
            };
            let conv_kernel = md_usize("ssm.conv_kernel")?;
            let state_size = md_usize("ssm.state_size")?;
            let n_k_heads = md_usize("ssm.group_count")?;
            let n_v_heads = md_usize("ssm.time_step_rank")?;
            let is_moe = matches!(
                model_arch,
                ModelArch::Qwen35Moe | ModelArch::Qwen3Next | ModelArch::Qwen4
            );
            // Qwen3-Next's files group the value heads by key head; the kernels
            // read them tiled, so its rows are put in that order as they load
            // (`layers::ValueHeadOrder`, #390).
            let grouped_heads =
                matches!(model_arch, ModelArch::Qwen3Next).then_some(GroupedValueHeads {
                    n_k_heads,
                    n_v_heads,
                    k_head_dim: state_size,
                    v_head_dim: state_size,
                });
            tracing::info!(
                arch = %model_arch,
                conv_kernel,
                state_size,
                n_k_heads,
                n_v_heads,
                rope_dim,
                is_moe,
                "Loading Qwen 3.5 (Gated DeltaNet + attention)"
            );
            let q35_tensor = |file: &mut R, name: String, device: &Device| {
                ct.tensor(file, &name, device)
                    .map_err(|e| SwarmError::Internal(format!("{name}: {e}")))
            };
            let q35_dense = |file: &mut R, name: String, device: &Device| {
                q35_tensor(file, name, device)?
                    .dequantize(device)
                    .map_err(SwarmError::internal)
            };
            let q35_mm = |file: &mut R, name: String, device: &Device| {
                QMatMul::from_qtensor(q35_tensor(file, name, device)?).map_err(SwarmError::internal)
            };

            // The file's next-token-prediction block (#425): read where this
            // segment is the whole model, by the loop below as one more
            // full-attention layer, placed as the last layer is
            // (`LayerPlacement::for_the_next_token_block`) and kept apart from
            // the trunk. No planner charges it, so what it takes of the device
            // its layer runs on comes off that device's conversation budget —
            // and where that is short (more than a quarter of it), it is not
            // loaded at all.
            let nextn_layers = md_get("nextn_predict_layers")
                .ok()
                .and_then(|v| v.to_u32().ok())
                .unwrap_or(0);
            // The output head's first rows, which a guess reads where the
            // head runs on the processor (#425 (b)) — charged with its block.
            let hot_rows = super::mtp::hot_rows_for(
                output.as_ref(),
                placement.device_for(layer_end.saturating_sub(1)).is_cuda(),
            );
            let beside = if is_first && is_last {
                super::mtp::HeadBeside::WholeModel
            } else if guess_head_beside_first && is_first && layer_start == 0 {
                super::mtp::HeadBeside::FirstSegment
            } else {
                super::mtp::HeadBeside::Nowhere
            };
            let mtp_index = super::mtp::block_to_load(
                ct,
                &model_arch,
                nextn_layers,
                beside,
                layer_end,
                block_count,
            );
            let last = layer_end.saturating_sub(1);
            // A guess head beside a split's first segment on a card: on the
            // card where the block and the output head it reads fit beside one
            // conversation, else in the machine's memory, else nowhere
            // (`mtp::split_head_home`, #485). The output head is read after
            // this load (`shards::drafter_head_info`), so it is weighed here
            // off the tensor table.
            // Only a block drafter beside that will be ATTACHED on the card
            // keeps the head there with it (`mtp::drafter_takes_the_card`):
            // weighed by the drafter's own rule — its charge and the head
            // beside one conversation of the planned context, the figure
            // `SplitModel::planned_seq_len` gives its attach — before this
            // load charges the guess head anything. `shards` reads the output
            // head by this same answer (`SplitModel::block_drafter_takes_the_card`).
            block_drafter_takes_the_card = super::mtp::drafter_takes_the_card(
                block_drafter_charged,
                ct.tensor_infos
                    .get("output.weight")
                    .map_or(0, super::tensor_byte_size),
                (
                    kv_budget_bytes,
                    kv_growth.bytes_for(super::planned_context_length_with(
                        context_length,
                        super::max_seq_len_override(),
                    )),
                ),
            );
            let split_head_home = match (mtp_index, beside) {
                (Some(block), super::mtp::HeadBeside::FirstSegment)
                    if !block_drafter_takes_the_card && placement.device_for(last).is_cuda() =>
                {
                    let head = ct.tensor_infos.get("output.weight");
                    let head_bytes = head.map_or(0, super::tensor_byte_size);
                    let home = super::mtp::split_head_home(
                        super::mtp::block_bytes(ct, block, false).0,
                        head_bytes,
                        head.map_or(0, super::mtp::hot_rows_bytes_of),
                        (kv_budget_bytes, kv_growth.bytes_for(context_length)),
                        host_kv_budget_bytes.or_else(machine_room_bytes),
                    );
                    tracing::info!(
                        block,
                        head_mb = head_bytes >> 20,
                        card_budget_mb = ?kv_budget_bytes.map(|b| b >> 20),
                        home = ?home,
                        "guess head beside the split's first segment: where it loads (#485)"
                    );
                    Some(home)
                }
                _ => None,
            };
            let block_in_system_memory =
                split_head_home == Some(super::mtp::SplitHeadHome::SystemMemory);
            // Its routed experts go to the machine's memory only where this
            // segment has a processor side to charge them to; one wholly on a
            // card keeps them there (`for_the_next_token_block`).
            let mtp_placement = if block_in_system_memory {
                placement
                    .for_the_block_in_system_memory(last)
                    .map_err(SwarmError::internal)?
            } else {
                placement.for_the_next_token_block(host_kv_budget_bytes.is_some())
            };
            let mtp_block = mtp_index.filter(|&block| {
                let on_card = mtp_placement.device_for(last).is_cuda();
                let experts_beside = on_card && !mtp_placement.experts_device_for(last).is_cuda();
                let (mut here, beside) = super::mtp::block_bytes(ct, block, experts_beside);
                here += hot_rows.map_or(0, |(_, bytes)| bytes);
                let fits = super::mtp::guess_block_fits(
                    split_head_home,
                    on_card,
                    (here, beside),
                    kv_budget_bytes,
                    host_kv_budget_bytes,
                );
                if fits {
                    // A block sent to the machine's memory beside a segment
                    // wholly on its card has no budget there to come off: it
                    // was weighed against the machine's live room.
                    let device_budget = if !on_card && host_kv_budget_bytes.is_some() {
                        Some(&mut host_kv_budget_bytes)
                    } else if block_in_system_memory {
                        None
                    } else {
                        Some(&mut kv_budget_bytes)
                    };
                    if let Some(b) = device_budget.and_then(Option::as_mut) {
                        *b = b.saturating_sub(here);
                    }
                    // Past the last layer, no estimate of a range counts it
                    // (`segment_weights` reads layers below the end).
                    if on_card {
                        mtp_card_bytes = here;
                    }
                    if let Some(h) = host_kv_budget_bytes.as_mut().filter(|_| beside > 0) {
                        *h = h.saturating_sub(beside);
                    }
                }
                tracing::info!(
                    block,
                    mb = here >> 20,
                    experts_in_ram_mb = beside >> 20,
                    hot_rows = hot_rows.map_or(0, |(rows, _)| rows),
                    on_card,
                    loaded = fits,
                    "next-token-prediction block (a guess head)"
                );
                fits
            });
            let mut mtp_layer: Option<LayerVariant> = None;
            for layer_idx in (layer_start..layer_end).chain(mtp_block) {
                let is_mtp = layer_idx >= layer_end;
                // The tensors are named by the block's own index; from here
                // on `layer_idx` is the place it loads at, and the
                // next-token block takes the last layer's.
                let prefix = format!("blk.{layer_idx}");
                let is_deltanet = !is_mtp && super::layer_is_recurrent(ct, layer_idx);
                let index_shape = crate::inference::layers::IndexShape::read(ct, layer_idx)
                    .map_err(|what| {
                        SwarmError::Inference(format!("GGUF metadata error: {what}"))
                    })?;
                let layer_idx = if is_mtp { layer_end - 1 } else { layer_idx };
                let placement = if is_mtp { &mtp_placement } else { &placement };
                // Per-layer placement, applied by shadowing — see
                // `hybrid::LayerPlacement`. Every tensor below loads through
                // these names; that is what puts Qwen 3.5 on the hybrid
                // allowlist (`hybrid::arch_supports_hybrid`, FUTURE_WORK #228).
                let device = placement.device_for(layer_idx);
                let (cos, sin) = placement.rope_for(layer_idx);

                // What each half reads: a norm of the one residual stream, or
                // Qwen4's mix of several.
                let half_input = |file: &mut R, norm: &str, mixer: &str| match residual_streams {
                    None => {
                        let t = q35_tensor(file, format!("{prefix}.{norm}.weight"), &device)?;
                        Ok::<_, SwarmError>(LayerInput::from(make_norm(t, rms_norm_eps)?))
                    }
                    Some(streams) => {
                        let at = format!("{prefix}.{mixer}");
                        read_stream_mixer(ct, file, &at, streams, rms_norm_eps, &device)
                    }
                };
                let attention_norm = half_input(&mut *file, "attn_norm", "hc_attn")?;
                let post_attention_norm = half_input(&mut *file, "post_attention_norm", "hc_ffn")?;
                let ffn = if is_moe
                    && ct
                        .tensor_infos
                        .contains_key(&format!("{prefix}.ffn_gate_exps.weight"))
                {
                    let n_experts_used = md_usize("expert_used_count").unwrap_or(2);
                    FfnVariant::MoE(load_moe_ffn(
                        ct,
                        &mut file,
                        &prefix,
                        placement,
                        layer_idx,
                        n_experts_used,
                        moe_routing,
                        Activation::SiLU,
                    )?)
                } else {
                    let (gate, ffn_up) = gate_and_up_required(ct, &mut *file, &prefix, &device)?;
                    FfnVariant::Dense(Mlp {
                        ffn_gate: Some(gate),
                        ffn_down: q35_mm(&mut *file, format!("{prefix}.ffn_down.weight"), &device)?,
                        ffn_up,
                        activation,
                    })
                };

                if is_deltanet {
                    let conv1d =
                        q35_dense(&mut *file, format!("{prefix}.ssm_conv1d.weight"), &device)?;
                    let dt_bias = q35_dense(&mut *file, format!("{prefix}.ssm_dt.bias"), &device)?;
                    let a = q35_dense(&mut *file, format!("{prefix}.ssm_a"), &device)?;
                    let order = match grouped_heads {
                        // Qwen 3.5: in kernel order already, beta and alpha apart.
                        // A file may write either pair as one matrix, the
                        // first's rows then the second's (Qwen4's converter).
                        None => {
                            // `one_product`: kept joined, one product for the two.
                            // Else taken apart, whole rows as they are: the
                            // gates' kernel reads two matrices in place.
                            let mut pair =
                                |both: &str,
                                 first: &str,
                                 second: &str,
                                 rows: usize,
                                 one_product: bool| {
                                    let joined = format!("{prefix}.{both}.weight");
                                    if !ct.tensor_infos.contains_key(&joined) {
                                        let mut one = |name: &str| {
                                            q35_mm(
                                                &mut *file,
                                                format!("{prefix}.{name}.weight"),
                                                &device,
                                            )
                                        };
                                        return Ok((one(first)?, one(second)?));
                                    }
                                    let read_on = if one_product { &device } else { &Device::Cpu };
                                    let t = q35_tensor(&mut *file, joined.clone(), read_on)?;
                                    let all = t.shape().dims().first().copied().unwrap_or(0);
                                    if all <= rows {
                                        return Err(SwarmError::Internal(format!(
                                            "{joined}: {all} rows, more than {rows} expected"
                                        )));
                                    }
                                    if !one_product {
                                        let take = |rows: std::ops::Range<usize>| {
                                            let rows: Vec<usize> = rows.collect();
                                            crate::inference::layers::rows_in_order(
                                                &t, &rows, &device,
                                            )
                                            .and_then(QMatMul::from_qtensor)
                                            .map_err(SwarmError::internal)
                                        };
                                        return Ok((take(0..rows)?, take(rows..all)?));
                                    }
                                    let t = QMatMul::make_fused(t).map_err(SwarmError::internal)?;
                                    Ok((
                                        QMatMul::from_fused_slice(t.clone(), 0, rows),
                                        QMatMul::from_fused_slice(t, rows, all - rows),
                                    ))
                                };
                            let channels = (2 * n_k_heads + n_v_heads) * state_size;
                            let (wqkv, wz) =
                                pair("attn_qkv_gate", "attn_qkv", "attn_gate", channels, true)?;
                            let (w_beta, w_alpha) =
                                pair("ssm_beta_alpha", "ssm_beta", "ssm_alpha", n_v_heads, false)?;
                            KernelOrder {
                                wqkv,
                                wz,
                                w_beta,
                                w_alpha,
                                conv1d,
                                dt_bias,
                                a,
                            }
                        }
                        // Qwen3-Next: read on the processor, rows put in kernel
                        // order, the result placed on this layer's `device`.
                        Some(heads) => {
                            let fused = format!("{prefix}.ssm_in.weight");
                            let input = if ct.tensor_infos.contains_key(&fused) {
                                InputProjections::Fused(q35_tensor(
                                    &mut *file,
                                    fused,
                                    &Device::Cpu,
                                )?)
                            } else {
                                InputProjections::Split {
                                    qkv: q35_tensor(
                                        &mut *file,
                                        format!("{prefix}.attn_qkv.weight"),
                                        &Device::Cpu,
                                    )?,
                                    gate: q35_tensor(
                                        &mut *file,
                                        format!("{prefix}.attn_gate.weight"),
                                        &Device::Cpu,
                                    )?,
                                }
                            };
                            let ba = q35_tensor(
                                &mut *file,
                                format!("{prefix}.ssm_ba.weight"),
                                &Device::Cpu,
                            )?;
                            heads
                                .kernel_order(&input, &ba, &conv1d, &dt_bias, &a, &device)
                                .map_err(|e| SwarmError::Internal(format!("{prefix}: {e}")))?
                        }
                    };
                    let words = read_word_groups(
                        ct,
                        &mut *file,
                        layer_idx,
                        residual_streams,
                        rms_norm_eps,
                        &device,
                        word_table,
                    )?;
                    layers.push(LayerVariant::Qwen35Ssm {
                        words,
                        weights: DeltaNetWeights {
                            wqkv: order.wqkv,
                            wz: order.wz,
                            w_beta: order.w_beta,
                            w_alpha: order.w_alpha,
                            dt_bias: order.dt_bias,
                            a: order.a,
                            conv1d: order.conv1d,
                            ssm_norm: RmsNorm::from_qtensor(
                                q35_tensor(
                                    &mut *file,
                                    format!("{prefix}.ssm_norm.weight"),
                                    &device,
                                )?,
                                rms_norm_eps,
                            )
                            .map_err(SwarmError::internal)?,
                            ssm_out: q35_mm(
                                &mut *file,
                                format!("{prefix}.ssm_out.weight"),
                                &device,
                            )?,
                            n_k_heads,
                            k_head_dim: state_size,
                            n_v_heads,
                            v_head_dim: state_size,
                            conv_kernel,
                            eps: rms_norm_eps,
                            out_heads: if grouped_heads.is_some() {
                                ValueHeadOrder::GroupedByKeyHead
                            } else {
                                ValueHeadOrder::Tiled
                            },
                            out_gate: if matches!(model_arch, ModelArch::Qwen4) {
                                OutputGate::Sigmoid
                            } else {
                                OutputGate::Silu
                            },
                        },
                        ffn,
                        attention_norm,
                        post_attention_norm,
                    });
                } else {
                    let norm = |file: &mut R, name: String| {
                        RmsNorm::from_qtensor(q35_tensor(file, name, &device)?, rms_norm_eps)
                            .map_err(SwarmError::internal)
                    };
                    let index = index_shape
                        .map(|shape| {
                            let at = |what: &str| format!("{prefix}.indexer.{what}.weight");
                            Ok::<_, SwarmError>(crate::inference::layers::KeyIndex {
                                shape,
                                q_proj: q35_mm(&mut *file, at("q_proj"), &device)?,
                                k_proj: q35_mm(&mut *file, at("k_proj"), &device)?,
                                q_norm: norm(&mut *file, at("q_norm"))?,
                                k_norm: norm(&mut *file, at("k_norm"))?,
                            })
                        })
                        .transpose()?;
                    let attention = LayerVariant::Qwen35Attn {
                        weights: Qwen35AttnWeights {
                            wq_gate: q35_mm(
                                &mut *file,
                                format!("{prefix}.attn_q.weight"),
                                &device,
                            )?,
                            wk: q35_mm(&mut *file, format!("{prefix}.attn_k.weight"), &device)?,
                            wv: q35_mm(&mut *file, format!("{prefix}.attn_v.weight"), &device)?,
                            wo: q35_mm(
                                &mut *file,
                                format!("{prefix}.attn_output.weight"),
                                &device,
                            )?,
                            q_norm: norm(&mut *file, format!("{prefix}.attn_q_norm.weight"))?,
                            k_norm: norm(&mut *file, format!("{prefix}.attn_k_norm.weight"))?,
                            n_head: head_count,
                            n_kv_head: head_count_kv,
                            head_dim,
                            cos: cos.clone(),
                            sin: sin.clone(),
                            rope_dim,
                            index,
                        },
                        ffn,
                        attention_norm,
                        post_attention_norm,
                    };
                    if is_mtp {
                        mtp_layer = Some(attention);
                    } else {
                        layers.push(attention);
                    }
                }
            }
            if let Some(LayerVariant::Qwen35Attn {
                weights,
                ffn,
                attention_norm,
                post_attention_norm,
            }) = mtp_layer
            {
                // Where the block's layer loaded (`mtp_placement`): beside the
                // last layer, or in the machine's memory (#485).
                let device = mtp_placement.device_for(layer_end - 1);
                let nextn = |file: &mut R, what: &str| {
                    q35_tensor(
                        file,
                        format!("blk.{block_count}.nextn.{what}.weight"),
                        &device,
                    )
                };
                // llama.cpp: `nextn.shared_head_norm`, else the model's own.
                let shared = format!("blk.{block_count}.nextn.shared_head_norm.weight");
                let head_norm = if ct.tensor_infos.contains_key(&shared) {
                    shared
                } else {
                    "output_norm.weight".to_string()
                };
                // The head runs Qwen 3.5's block alone (`mtp::block_to_load`).
                let head_input = |input: LayerInput| match input {
                    LayerInput::Norm(norm) => Ok(norm),
                    LayerInput::Streams(_) => Err(SwarmError::Internal(
                        "a guess head that mixes residual streams is not read".into(),
                    )),
                };
                mtp = Some(super::mtp::MtpHead {
                    eh_proj: q35_mm(
                        &mut *file,
                        format!("blk.{block_count}.nextn.eh_proj.weight"),
                        &device,
                    )?,
                    enorm: make_norm(nextn(&mut *file, "enorm")?, rms_norm_eps)?,
                    hnorm: make_norm(nextn(&mut *file, "hnorm")?, rms_norm_eps)?,
                    head_norm: make_norm(
                        q35_tensor(&mut *file, head_norm, &device)?,
                        rms_norm_eps,
                    )?,
                    attn: weights,
                    ffn,
                    attention_norm: head_input(attention_norm)?,
                    post_attention_norm: head_input(post_attention_norm)?,
                    hot: match (hot_rows, output.as_ref()) {
                        (Some((rows, _)), Some(output)) => Some(super::mtp::head_rows(
                            output,
                            super::mtp::HeadRows::First(rows),
                        )?),
                        _ => None,
                    },
                    // Beside a split's first segment, which loads no output
                    // norm, the head reads the trunk's rows through its own.
                    trunk_norm: match beside {
                        super::mtp::HeadBeside::FirstSegment => Some(make_norm(
                            q35_tensor(&mut *file, "output_norm.weight".to_string(), &device)?,
                            rms_norm_eps,
                        )?),
                        _ => None,
                    },
                    device,
                });
            }
        } else {
            // ── Standard dense architecture loading (Llama, Qwen2, Gemma, GLM-4, etc.) ──
            //
            // Qwen2-MoE and Qwen3-MoE (`qwen2moe`, `qwen3moe`) are this layout
            // with the feed-forward swapped for routed experts: a layer holding
            // `ffn_gate_exps` loads one through `load_moe_ffn`, every other
            // layer is dense exactly as before. Until 2026-09-25 this branch
            // required `ffn_down` of every layer, so `qwen2moe` — listed as
            // supported — failed to load, and `qwen3moe` was refused outright.
            // Gemma 4's 26B-A4B holds routed experts in every layer with a
            // dense feed-forward beside them (`load_standard_ffn`).
            let experts_used = ct
                .metadata
                .get(&format!("{arch}.expert_used_count"))
                .and_then(|v| v.to_u32().ok())
                .unwrap_or(0) as usize;
            let standard_ffn = StandardFfn {
                experts_used,
                routing: moe_routing,
                activation,
                gemma4,
                rms_norm_eps,
            };
            let norm_names = NormNames::of(&model_arch);
            if let Some(mmap_ref) = parallel_data {
                // Parallel layer loading: each thread gets its own Cursor into mmap'd data.
                // ~N× speedup for N layers on NVMe/SSD.
                let ct_ref = ct;
                let layer_results: Vec<Result<LayerVariant, SwarmError>> =
                    std::thread::scope(|s| {
                        let handles: Vec<_> = (layer_start..layer_end)
                            .map(|layer_idx| {
                                // Each layer on the device its placement names,
                                // with that device's RoPE tables — the SHADOWING
                                // the other per-layer loops do (see the sequential
                                // loop below). This loop took the segment's
                                // `device` for every layer, so a hybrid split
                                // loaded WHOLE on the card on this (mmap) path
                                // while the model recorded (`placement.devices`)
                                // and the KV budget charged
                                // (`hybrid::layers_on_device`) only the first n
                                // there (review of #104, 2026-09-25).
                                let layer_device = placement.device_for(layer_idx);
                                let (cos, sin) = placement.rope_for(layer_idx);
                                let window =
                                    sliding_window.as_ref().and_then(|w| w.for_layer(layer_idx));
                                let shape = shape_of(layer_idx);
                                let query_scale = query_scale_of(layer_idx);
                                let skip_rope = turns_nothing(layer_idx);
                                // Borrowed into the thread: a mixture-of-experts
                                // layer asks it where its experts go.
                                let placement = &placement;
                                let kv_sources = kv_sources.as_slice();
                                s.spawn(move || -> Result<LayerVariant, SwarmError> {
                                    let device_ref = &layer_device;
                                    let mut cursor = std::io::Cursor::new(mmap_ref);
                                    if super::layer_is_recurrent(ct_ref, layer_idx) {
                                        return lfm2::read_layer(
                                            ct_ref,
                                            &mut cursor,
                                            placement,
                                            layer_idx,
                                            standard_ffn,
                                        );
                                    }
                                    let prefix = format!("blk.{layer_idx}");
                                    let kv_source =
                                        segment_kv_source(kv_sources, layer_idx, layer_start)?;

                                    // Try separate Q/K/V first; fall back to fused attn_qkv
                                    // (Phi-3 uses fused attn_qkv.weight instead of separate attn_q/k/v)
                                    let has_fused_qkv = ct_ref
                                        .tensor_infos
                                        .contains_key(&format!("{prefix}.attn_qkv.weight"));
                                    let (qkv_q, qkv_k, qkv_v) = if has_fused_qkv {
                                        // Fused QKV: keep original quantized tensor, split output in forward
                                        let fused_qt = ct_ref
                                            .tensor(
                                                &mut cursor,
                                                &format!("{prefix}.attn_qkv.weight"),
                                                device_ref,
                                            )
                                            .map_err(|e| {
                                                SwarmError::Internal(format!(
                                                    "{prefix}.attn_qkv: {e}"
                                                ))
                                            })?;
                                        let q_dim = head_count * shape.head_dim;
                                        let k_dim = shape.kv_width();
                                        let fused = QMatMul::make_fused(fused_qt)
                                            .map_err(SwarmError::internal)?;
                                        (
                                            QMatMul::from_fused_slice(fused.clone(), 0, q_dim),
                                            Some(QMatMul::from_fused_slice(
                                                fused.clone(),
                                                q_dim,
                                                k_dim,
                                            )),
                                            Some(QMatMul::from_fused_slice(
                                                fused,
                                                q_dim + k_dim,
                                                k_dim,
                                            )),
                                        )
                                    } else {
                                        // Never read where the layer reads another's
                                        // cache (`LayerWeights::kv_source`), and a file
                                        // may leave them out (#588).
                                        q_k_v(
                                            ct_ref,
                                            &mut cursor,
                                            &prefix,
                                            device_ref,
                                            kv_source.is_some(),
                                            value_is_key(ct_ref, gemma4, &prefix),
                                        )?
                                    };
                                    let attention_wo = ct_ref
                                        .tensor(
                                            &mut cursor,
                                            &format!("{prefix}.attn_output.weight"),
                                            device_ref,
                                        )
                                        .map_err(|e| {
                                            SwarmError::Internal(format!(
                                                "Failed to load {prefix}.attn_output: {e}"
                                            ))
                                        })?;

                                    let attention_bq = ct_ref
                                        .tensor(
                                            &mut cursor,
                                            &format!("{prefix}.attn_q.bias"),
                                            device_ref,
                                        )
                                        .ok()
                                        .map(|t| t.dequantize(device_ref))
                                        .transpose()
                                        .map_err(|e| {
                                            SwarmError::Internal(format!(
                                                "attn_q.bias dequant: {e}"
                                            ))
                                        })?;
                                    let attention_bk = ct_ref
                                        .tensor(
                                            &mut cursor,
                                            &format!("{prefix}.attn_k.bias"),
                                            device_ref,
                                        )
                                        .ok()
                                        .map(|t| t.dequantize(device_ref))
                                        .transpose()
                                        .map_err(|e| {
                                            SwarmError::Internal(format!(
                                                "attn_k.bias dequant: {e}"
                                            ))
                                        })?;
                                    let attention_bv = ct_ref
                                        .tensor(
                                            &mut cursor,
                                            &format!("{prefix}.attn_v.bias"),
                                            device_ref,
                                        )
                                        .ok()
                                        .map(|t| t.dequantize(device_ref))
                                        .transpose()
                                        .map_err(|e| {
                                            SwarmError::Internal(format!(
                                                "attn_v.bias dequant: {e}"
                                            ))
                                        })?;

                                    let ffn = load_standard_ffn(
                                        ct_ref,
                                        &mut cursor,
                                        &prefix,
                                        placement,
                                        layer_idx,
                                        standard_ffn,
                                    )?;
                                    let attn_norm = ct_ref
                                        .tensor(
                                            &mut cursor,
                                            &format!("{prefix}.attn_norm.weight"),
                                            device_ref,
                                        )
                                        .map_err(|e| {
                                            SwarmError::Internal(format!(
                                                "Failed to load {prefix}.attn_norm: {e}"
                                            ))
                                        })?;
                                    let ffn_norm = ct_ref
                                        .tensor(
                                            &mut cursor,
                                            &format!("{prefix}.{}.weight", norm_names.ffn),
                                            device_ref,
                                        )
                                        .map_err(|e| {
                                            SwarmError::Internal(format!(
                                                "Failed to load {prefix}.{}: {e}",
                                                norm_names.ffn
                                            ))
                                        })?;

                                    // Qwen3 QK normalization (optional)
                                    let attn_q_norm = ct_ref
                                        .tensor(
                                            &mut cursor,
                                            &format!("{prefix}.attn_q_norm.weight"),
                                            device_ref,
                                        )
                                        .ok()
                                        .map(|t| RmsNorm::from_qtensor(t, rms_norm_eps))
                                        .transpose()
                                        .map_err(|e| {
                                            SwarmError::Internal(format!("attn_q_norm: {e}"))
                                        })?;
                                    let attn_k_norm = ct_ref
                                        .tensor(
                                            &mut cursor,
                                            &format!("{prefix}.attn_k_norm.weight"),
                                            device_ref,
                                        )
                                        .ok()
                                        .map(|t| RmsNorm::from_qtensor(t, rms_norm_eps))
                                        .transpose()
                                        .map_err(|e| {
                                            SwarmError::Internal(format!("attn_k_norm: {e}"))
                                        })?;

                                    // Gemma 2-4 / GLM-4 sandwich norms (optional)
                                    let post_attention_norm = ct_ref
                                        .tensor(
                                            &mut cursor,
                                            &format!("{prefix}.post_attention_norm.weight"),
                                            device_ref,
                                        )
                                        .ok()
                                        .filter(|_| norm_names.sandwich)
                                        .map(|t| make_norm(t, output_norm_eps))
                                        .transpose()?;
                                    let post_ffw_norm = ct_ref
                                        .tensor(
                                            &mut cursor,
                                            &format!("{prefix}.post_ffw_norm.weight"),
                                            device_ref,
                                        )
                                        .ok()
                                        .filter(|_| norm_names.sandwich)
                                        .map(|t| make_norm(t, output_norm_eps))
                                        .transpose()?;

                                    let output_scale =
                                        layer_output_scale(ct_ref, &mut cursor, &prefix)?;
                                    let per_layer_embedding = per_layer_embedding(
                                        ct_ref,
                                        &mut cursor,
                                        &prefix,
                                        device_ref,
                                        rms_norm_eps,
                                    )?;
                                    Ok(LayerVariant::Dense(LayerWeights {
                                        attention_wq: qkv_q,
                                        attention_wk: qkv_k,
                                        attention_wv: qkv_v,
                                        attention_wo: QMatMul::from_qtensor(attention_wo)
                                            .map_err(SwarmError::internal)?,
                                        attention_bq,
                                        attention_bk,
                                        attention_bv,
                                        attention_bo: attention_output_bias(
                                            ct_ref,
                                            &mut cursor,
                                            &prefix,
                                            device_ref,
                                        )?,
                                        attn_gate: attention_gate(
                                            ct_ref,
                                            &mut cursor,
                                            &prefix,
                                            device_ref,
                                        )?,
                                        attn_sinks: attention_sinks(
                                            ct_ref,
                                            &mut cursor,
                                            &prefix,
                                            device_ref,
                                        )?,
                                        attention_norm: make_norm(attn_norm, rms_norm_eps)?,
                                        attn_q_norm,
                                        attn_k_norm,
                                        ffn,
                                        ffn_norm: make_norm(ffn_norm, rms_norm_eps)?,
                                        post_attention_norm,
                                        post_ffw_norm,
                                        n_head: head_count,
                                        n_kv_head: shape.n_kv_head,
                                        head_dim: shape.head_dim,
                                        cos: cos.clone(),
                                        sin: sin.clone(),
                                        use_rope_contiguous,
                                        attn_logit_softcap,
                                        rope_dim: shape.rope_dim,
                                        skip_rope,
                                        qk_rms_norm_after_rope,
                                        sliding_window: window,
                                        query_scale,
                                        v_rms_norm,
                                        output_scale,
                                        per_layer_embedding,
                                        kv_source,
                                    }))
                                })
                            })
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| {
                                h.join().unwrap_or_else(|_| {
                                    Err(SwarmError::Internal("layer load thread panicked".into()))
                                })
                            })
                            .collect()
                    });
                for result in layer_results {
                    layers.push(result?);
                }
            } else {
                // Sequential fallback for ShardReader (gaps between tensors prevent read_to_end).
                // Same per-layer logic as the parallel path, using ct.tensor(file, ...) directly.
                for layer_idx in layer_start..layer_end {
                    // Per-layer placement, applied by shadowing so that every
                    // tensor load below picks up the right device with no
                    // per-call-site edit — see `hybrid::LayerPlacement`.
                    let device = placement.device_for(layer_idx);
                    if super::layer_is_recurrent(ct, layer_idx) {
                        let layer =
                            lfm2::read_layer(ct, file, &placement, layer_idx, standard_ffn)?;
                        layers.push(layer);
                        continue;
                    }
                    let (cos, sin) = placement.rope_for(layer_idx);
                    let shape = shape_of(layer_idx);
                    let prefix = format!("blk.{layer_idx}");
                    let kv_source = segment_kv_source(&kv_sources, layer_idx, layer_start)?;
                    let has_fused_qkv = ct
                        .tensor_infos
                        .contains_key(&format!("{prefix}.attn_qkv.weight"));
                    let (qkv_q, qkv_k, qkv_v) = if has_fused_qkv {
                        let fused_qt = ct
                            .tensor(file, &format!("{prefix}.attn_qkv.weight"), &device)
                            .map_err(|e| SwarmError::Internal(format!("{prefix}.attn_qkv: {e}")))?;
                        let q_dim = head_count * shape.head_dim;
                        let k_dim = shape.kv_width();
                        let fused = QMatMul::make_fused(fused_qt).map_err(SwarmError::internal)?;
                        (
                            QMatMul::from_fused_slice(fused.clone(), 0, q_dim),
                            Some(QMatMul::from_fused_slice(fused.clone(), q_dim, k_dim)),
                            Some(QMatMul::from_fused_slice(fused, q_dim + k_dim, k_dim)),
                        )
                    } else {
                        // A layer reading another's cache never reads its K and V
                        // (`LayerWeights::kv_source`); a file may leave them out
                        // (#588: llama.cpp's TENSOR_NOT_REQUIRED on Gemma 4's
                        // shared layers), and one that keeps them is not charged.
                        q_k_v(
                            ct,
                            file,
                            &prefix,
                            &device,
                            kv_source.is_some(),
                            value_is_key(ct, gemma4, &prefix),
                        )?
                    };
                    let wo = ct
                        .tensor(file, &format!("{prefix}.attn_output.weight"), &device)
                        .map_err(|e| SwarmError::Internal(format!("{prefix}.attn_output: {e}")))?;
                    let attn_norm = ct
                        .tensor(file, &format!("{prefix}.attn_norm.weight"), &device)
                        .map_err(|e| SwarmError::Internal(format!("{prefix}.attn_norm: {e}")))?;
                    let ffn_norm_t = ct
                        .tensor(
                            file,
                            &format!("{prefix}.{}.weight", norm_names.ffn),
                            &device,
                        )
                        .map_err(|e| {
                            SwarmError::Internal(format!("{prefix}.{}: {e}", norm_names.ffn))
                        })?;

                    let bq = ct
                        .tensor(file, &format!("{prefix}.attn_q.bias"), &device)
                        .ok()
                        .map(|t| t.dequantize(&device))
                        .transpose()
                        .map_err(|e| SwarmError::Internal(format!("bq: {e}")))?;
                    let bk = ct
                        .tensor(file, &format!("{prefix}.attn_k.bias"), &device)
                        .ok()
                        .map(|t| t.dequantize(&device))
                        .transpose()
                        .map_err(|e| SwarmError::Internal(format!("bk: {e}")))?;
                    let bv = ct
                        .tensor(file, &format!("{prefix}.attn_v.bias"), &device)
                        .ok()
                        .map(|t| t.dequantize(&device))
                        .transpose()
                        .map_err(|e| SwarmError::Internal(format!("bv: {e}")))?;

                    let post_attn_norm = ct
                        .tensor(
                            file,
                            &format!("{prefix}.post_attention_norm.weight"),
                            &device,
                        )
                        .ok()
                        .filter(|_| norm_names.sandwich);
                    let post_ffw_norm = ct
                        .tensor(file, &format!("{prefix}.post_ffw_norm.weight"), &device)
                        .ok()
                        .filter(|_| norm_names.sandwich);

                    // FFN: routed experts (Qwen2/Qwen3-MoE, Gemma 4), else dense.
                    let ffn =
                        load_standard_ffn(ct, file, &prefix, &placement, layer_idx, standard_ffn)?;

                    let attn_q_norm = ct
                        .tensor(file, &format!("{prefix}.attn_q_norm.weight"), &device)
                        .ok();
                    let attn_k_norm = ct
                        .tensor(file, &format!("{prefix}.attn_k_norm.weight"), &device)
                        .ok();
                    let output_scale = layer_output_scale(ct, file, &prefix)?;
                    let per_layer_embedding =
                        per_layer_embedding(ct, file, &prefix, &device, rms_norm_eps)?;

                    layers.push(LayerVariant::Dense(LayerWeights {
                        attention_wq: qkv_q,
                        attention_wk: qkv_k,
                        attention_wv: qkv_v,
                        attention_wo: QMatMul::from_qtensor(wo).map_err(SwarmError::internal)?,
                        attention_bq: bq,
                        attention_bk: bk,
                        attention_bv: bv,
                        attention_bo: attention_output_bias(ct, file, &prefix, &device)?,
                        attn_gate: attention_gate(ct, file, &prefix, &device)?,
                        attn_sinks: attention_sinks(ct, file, &prefix, &device)?,
                        attention_norm: make_norm(attn_norm, rms_norm_eps)?,
                        attn_q_norm: attn_q_norm
                            .map(|t| make_norm(t, rms_norm_eps))
                            .transpose()?,
                        attn_k_norm: attn_k_norm
                            .map(|t| make_norm(t, rms_norm_eps))
                            .transpose()?,
                        ffn,
                        ffn_norm: make_norm(ffn_norm_t, rms_norm_eps)?,
                        post_attention_norm: post_attn_norm
                            .map(|t| make_norm(t, output_norm_eps))
                            .transpose()?,
                        post_ffw_norm: post_ffw_norm
                            .map(|t| make_norm(t, output_norm_eps))
                            .transpose()?,
                        n_head: head_count,
                        n_kv_head: shape.n_kv_head,
                        head_dim: shape.head_dim,
                        cos: cos.clone(),
                        sin: sin.clone(),
                        use_rope_contiguous,
                        attn_logit_softcap,
                        rope_dim: shape.rope_dim,
                        skip_rope: turns_nothing(layer_idx),
                        qk_rms_norm_after_rope,
                        sliding_window: sliding_window
                            .as_ref()
                            .and_then(|w| w.for_layer(layer_idx)),
                        query_scale: query_scale_of(layer_idx),
                        v_rms_norm,
                        output_scale,
                        per_layer_embedding,
                        kv_source,
                    }));
                }
            }
        }

        // The vocabulary and its tokenizer, made beside the weights.
        let waiting = std::time::Instant::now();
        let (tok_meta, tokenizer, took) = words
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        if !tok_meta.vocab.is_empty() {
            tracing::info!(vocab_size = tok_meta.vocab.len(), "Loaded GGUF vocabulary");
        }
        if tokenizer.is_some() {
            tracing::info!(
                tokenizer_model = %tok_meta.tokenizer_model,
                pre_type = %tok_meta.pre_tokenizer,
                took_ms = took.as_millis() as u64,
                waited_ms = waiting.elapsed().as_millis() as u64,
                "Built tokenizer from GGUF metadata"
            );
        }

        // EOS tokens with architecture-specific fallbacks
        let eos_tokens = tok_meta.eos_tokens_with_arch_fallback(arch);
        tracing::info!(eos_tokens = ?eos_tokens, "Loaded EOS tokens from GGUF");

        // Chat template from GGUF metadata
        let chat_template = tok_meta.chat_template.filter(|s| !s.is_empty());
        let vocabulary = (!tok_meta.vocab.is_empty()).then_some(tok_meta.vocab);

        // Resolve BOS/EOS token strings from their IDs + vocabulary
        let (bos_id, eos_str_id) = (tok_meta.bos_token_id, tok_meta.eos_token_id);
        let vocab_ref = vocabulary.as_deref().unwrap_or(&[]);
        let bos_token = bos_id
            .and_then(|id| vocab_ref.get(id as usize).cloned())
            .unwrap_or_default();
        let eos_token = eos_str_id
            .and_then(|id| vocab_ref.get(id as usize).cloned())
            .unwrap_or_default();

        if let Some(ref tmpl) = chat_template {
            tracing::info!(
                bos = %bos_token,
                eos = %eos_token,
                template_len = tmpl.len(),
                template_preview = &tmpl[..tmpl.len().min(200)],
                "Loaded chat template from GGUF header"
            );
        }

        // Q|K|V and gate|up — projections reading one activation — joined
        // into one weight each, once every layer is built, whatever branch
        // built it: 3 fewer kernels a decoded layer
        // (`layers::merge_projections_sharing_an_input`). Before the marks and
        // the prompt cards below, which then see the slices.
        if crate::inference::layers::merges_projections() {
            let joined = crate::inference::layers::merge_projections_sharing_an_input(
                &mut layers,
                crate::inference::layers::ffn_joins_on_the_processor(),
            );
            tracing::info!(
                arch = %model_arch,
                layers = layers.len(),
                attention = joined.attention,
                feed_forward = joined.feed_forward,
                attention_read_as_one = joined.attention_read_as_one,
                feed_forward_read_as_one = joined.feed_forward_read_as_one,
                refused = joined.refused,
                "DIAG: projections reading one activation joined into one weight"
            );
        }

        // A card's prompt pass accumulates quantized products in f16 (llama.cpp's
        // default), except where an architecture's numbers need f32 — marked
        // here, once every layer is built, whatever branch built it (#147).
        // `SWARMLLM_F32_MARKS=0` leaves them unmarked, for the A/B.
        if model_arch.accumulates_outputs_in_f32()
            && std::env::var("SWARMLLM_F32_MARKS").as_deref() != Ok("0")
        {
            let (marked, missed) =
                crate::inference::layers::accumulate_output_projections_in_f32(&mut layers);
            tracing::info!(
                arch = %model_arch,
                marked,
                missed,
                "projections that keep an f32 accumulator on a card (llama.cpp's rule for this architecture)"
            );
        }

        // A processor-held layer multiplies a prompt on the card its model's
        // other layers use, each weight copied over for the call, as
        // llama.cpp's op offload does — its projections (#138 (1b)) and a
        // mixture-of-experts layer's chosen experts (#138 (1)). Given here,
        // once every layer is built, whatever branch built it. The A/Bs:
        // `SWARMLLM_PROMPT_CARD_PROJECTIONS=0`, `SWARMLLM_MOE_PROMPT_CARD=0`.
        // What each prompt token costs those layers on the card sizes their
        // chunks (#138 (1e), `SplitModel::prompt_reader`); 0 when none copies.
        let (mut prompt_activations, mut prompt_stack_bytes) = (Default::default(), 0);
        let mut stack_alone = false;
        if let Some(card) = placement.card_beside_the_processor(layers.len()) {
            let given = crate::inference::layers::let_processor_layers_read_prompts_on(
                &mut layers,
                card,
                std::env::var("SWARMLLM_PROMPT_CARD_PROJECTIONS").as_deref() != Ok("0"),
                std::env::var("SWARMLLM_MOE_PROMPT_CARD").as_deref() != Ok("0"),
            );
            prompt_activations = crate::inference::layers::prompt_bytes_per_token(&mut layers);
            prompt_stack_bytes = crate::inference::layers::prompt_stack_bytes(&layers);
            stack_alone = crate::inference::layers::prompts_copy_banked_experts_alone(&mut layers);
            tracing::info!(
                projection_layers = given.projection_layers,
                expert_layers = given.expert_layers,
                min_tokens = crate::inference::layers::PROMPT_ON_CARD_MIN_TOKENS,
                activation_kb_per_token = prompt_activations.within_a_block() >> 10,
                past_block_kb_per_token = prompt_activations.per_token >> 10,
                ffn_block_tokens = prompt_activations.block_tokens,
                expert_stacks_mb = prompt_stack_bytes >> 20,
                "DIAG: processor-held layers read a prompt on the card"
            );
        }

        // The processor answers for the experts a bank misses, their copies made
        // beside the step (#366 (5), `bank_answers`): seated once every layer
        // is as it will stay.
        if crate::inference::layers::bank_answers::asked_for() {
            let banked: Vec<_> = layers
                .iter()
                .filter_map(|l| match l.ffn() {
                    super::FfnVariant::MoE(m) => m.bank.clone().map(|b| (b, (*m).clone())),
                    super::FfnVariant::Dense(_) => None,
                })
                .collect();
            if let Err(e) = crate::inference::layers::bank_answers::seat_the_banks(banked) {
                tracing::warn!(error = %e, "expert bank: the processor will not answer for its missing experts — they are copied inside the step");
            }
        }

        let has_biases = layers
            .first()
            .is_some_and(|l| matches!(l, LayerVariant::Dense(lw) if lw.attention_bq.is_some()));
        tracing::info!(
            arch = %model_arch,
            layers = format!("[{layer_start}..{layer_end})"),
            total = block_count,
            is_first,
            is_last,
            has_qkv_biases = has_biases,
            rope = if use_rope_contiguous { "contiguous" } else { "interleaved" },
            activation = ?activation,
            context_length,
            "Loaded split model segment"
        );

        let low_bit_on_the_processor = {
            let on_the_processor = |(at, layer): (usize, &LayerVariant)| {
                let file_layer = layer.file_layer().unwrap_or(layer_start + at);
                let whole = if placement.is_hybrid(segment_layer_count) {
                    placement.device_for(file_layer).is_cpu()
                } else {
                    device.is_cpu()
                };
                let held = whole || layer.experts_on_the_processor();
                held.then_some(file_layer)
            };
            let there: std::collections::HashSet<usize> = layers
                .iter()
                .enumerate()
                .filter_map(on_the_processor)
                .collect();
            super::hybrid::mostly_low_bit(ct, |layer| there.contains(&layer))
        };

        Ok(Self {
            tok_embeddings,
            per_layer_inputs,
            per_layer_inputs_made: None,
            // Where each layer actually went. Empty when the segment is on one
            // device, which is what the forward loop checks before it does any
            // per-layer device work at all — an unsplit model pays nothing.
            layer_devices: if placement.is_hybrid(segment_layer_count) {
                let file_layer = |(at, layer): (usize, &LayerVariant)| {
                    layer.file_layer().unwrap_or(layer_start + at)
                };
                placement.devices(layers.iter().enumerate().map(file_layer))
            } else {
                Vec::new()
            },
            layers,
            norm,
            output,
            masks: None,
            image_spans: Vec::new(),
            spelled: Default::default(),
            draft_tree: None,
            flow_walk: None,
            kv_budget_bytes,
            kv_growth,
            host_kv_budget_bytes,
            host_kv_growth,
            layer_start,
            layer_end,
            total_layers: block_count,
            hidden_dim: embedding_length,
            arch: model_arch,
            device: {
                // Stage timers block on this device when
                // SWARMLLM_PROFILE_SYNC=1, so a GPU profile attributes time to
                // the op that spent it rather than to whichever later op
                // happened to block. No-op otherwise.
                crate::inference::prof::set_sync_device(&device);
                device
            },
            vocabulary: vocabulary.map(std::sync::Arc::new),
            tokenizer: tokenizer.map(std::sync::Arc::new),
            eos_tokens,
            chat_template,
            bos_token,
            eos_token,
            max_seq_len: context_length,
            kv_model_key: format!("{layer_start}-{layer_end}-{block_count}"),
            kv_layout: Some(std::sync::Arc::new(kv_layout)),
            viewed_from: None,
            guess_copy: Default::default(),
            final_logit_softcap,
            figures,
            suppressed_logits,
            reads_best: None,
            low_bit_on_the_processor,
            shared_passes: 0,
            shared_requests: 0,
            shared_rows: 0,
            batch_stats_reported_at: None,
            decode_graph: Default::default(),
            prompt_room: super::model::PromptRoom {
                activations: prompt_activations,
                stack_bytes: prompt_stack_bytes,
                stack_alone,
                last: None,
                copy_ring: 0,
            },
            mtp,
            block_drafter: None,
            end_words: None,
            table_on_disk: None,
            shared_kv_head: None,
            block_drafter_state: swarmllm_types::BlockDrafterState::Unknown,
            sibling_drafter: None,
            sibling_state: Default::default(),
            drafter_head: None,
            drafter_head_bytes: 0,
            mtp_card_bytes,
            block_drafter_takes_the_card,
            guessers_left_out: false,
            drafter_room: Default::default(),
            drafter_hot: None,
            plain_steps: Default::default(),
            stand_in_prior: None,
            grammar_vocab: Default::default(),
        })
    }
}

#[cfg(test)]
mod embedding_dtype_tests {
    use super::EMBEDDING_DTYPE;
    use crate::model::auto_manage::vram::EMBEDDING_TABLE_BYTES_PER_ELEMENT;

    /// The loader allocates the embedding table; the VRAM estimator decides
    /// whether that allocation is allowed to happen. They hold the same fact in
    /// two places, and nothing at runtime would notice them disagreeing — the
    /// node would simply refuse models that fit, or admit ones that OOM.
    ///
    /// Changing `EMBEDDING_DTYPE` without updating the estimator is exactly the
    /// mistake this catches.
    #[test]
    fn embedding_dtype_matches_the_vram_estimate() {
        assert_eq!(
            EMBEDDING_DTYPE.size_in_bytes() as u64,
            EMBEDDING_TABLE_BYTES_PER_ELEMENT,
            "the loader dequantizes token_embd to {:?} ({} bytes/element) but the VRAM \
             estimator charges {} bytes/element",
            EMBEDDING_DTYPE,
            EMBEDDING_DTYPE.size_in_bytes(),
            EMBEDDING_TABLE_BYTES_PER_ELEMENT
        );
    }
}

#[cfg(test)]
mod expert_stack_tests {
    use super::{load_moe_ffn, split_expert_stack, Activation, MoeRoutingConfig};
    use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
    use candle_core::{Device, Tensor};

    /// A GGUF holding one layer's router and three `[n, rows, cols]` Q8_0
    /// expert stacks, written and parsed in memory.
    fn moe_gguf(
        n: usize,
        hidden: usize,
        inter: usize,
    ) -> (gguf_file::Content, std::io::Cursor<Vec<u8>>) {
        let dev = Device::Cpu;
        let q = |shape: (usize, usize, usize), seed: f32| {
            let v: Vec<f32> = (0..shape.0 * shape.1 * shape.2)
                .map(|i| ((i as f32 * seed).sin()) * 0.5)
                .collect();
            QTensor::quantize(&Tensor::from_vec(v, shape, &dev).unwrap(), GgmlDType::Q8_0).unwrap()
        };
        let router = QTensor::quantize(
            &Tensor::from_vec(
                (0..n * hidden)
                    .map(|i| (i as f32 * 0.37).cos())
                    .collect::<Vec<f32>>(),
                (n, hidden),
                &dev,
            )
            .unwrap(),
            GgmlDType::F32,
        )
        .unwrap();
        let gate = q((n, inter, hidden), 0.013);
        let up = q((n, inter, hidden), 0.029);
        let down = q((n, hidden, inter), 0.041);
        written(&[
            ("blk.0.ffn_gate_inp.weight", &router),
            ("blk.0.ffn_gate_exps.weight", &gate),
            ("blk.0.ffn_up_exps.weight", &up),
            ("blk.0.ffn_down_exps.weight", &down),
        ])
    }

    /// `tensors` as a GGUF, written and parsed in memory.
    fn written(tensors: &[(&str, &QTensor)]) -> (gguf_file::Content, std::io::Cursor<Vec<u8>>) {
        let mut buf = std::io::Cursor::new(Vec::new());
        gguf_file::write(&mut buf, &[], tensors).unwrap();
        buf.set_position(0);
        let ct = gguf_file::Content::read(&mut buf).unwrap();
        (ct, buf)
    }

    /// Gemma 4's FUSED gate/up stack (`ffn_gate_up_exps`) holds each expert's
    /// gate rows and then its up rows (llama.cpp's `build_moe_ffn` views the
    /// product at 0 and at `n_ff`). Cut into one matrix per expert, and into
    /// the two stacks the card kernel reads, each half holds exactly what a
    /// file with separate stacks holds; the down projection's per-expert scale
    /// is read beside them.
    #[test]
    fn a_fused_gate_up_stack_is_cut_into_the_gate_and_up_a_separate_file_holds() {
        let (n, hidden, inter) = (4, 64, 96);
        let dev = Device::Cpu;
        let values = |shape: (usize, usize, usize), seed: f32| {
            let v: Vec<f32> = (0..shape.0 * shape.1 * shape.2)
                .map(|i| ((i as f32 * seed).sin()) * 0.5)
                .collect();
            Tensor::from_vec(v, shape, &dev).unwrap()
        };
        let q8 = |t: &Tensor| QTensor::quantize(t, GgmlDType::Q8_0).unwrap();
        let f32s = |t: &Tensor| QTensor::quantize(t, GgmlDType::F32).unwrap();
        let (gate, up) = (
            values((n, inter, hidden), 0.013),
            values((n, inter, hidden), 0.029),
        );
        let fused = q8(&Tensor::cat(&[&gate, &up], 1).unwrap());
        let down = q8(&values((n, hidden, inter), 0.041));
        let router = f32s(&values((1, n, hidden), 0.37).squeeze(0).unwrap());
        let scales = vec![0.5f32, 1.25, 2.0, 0.75];
        let scale = f32s(&Tensor::new(scales.as_slice(), &dev).unwrap());
        let (ct, mut reader) = written(&[
            ("blk.0.ffn_gate_inp.weight", &router),
            ("blk.0.ffn_gate_up_exps.weight", &fused),
            ("blk.0.ffn_down_exps.weight", &down),
            ("blk.0.ffn_down_exps.scale", &scale),
        ]);
        let dq = |q: &QTensor| q.dequantize(&dev).unwrap();
        let same = |a: &Tensor, b: &Tensor| {
            (a - b)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
                == 0.0
        };
        let (want_gate, want_up) = (dq(&q8(&gate)), dq(&q8(&up)));
        let moe = load_moe_ffn(
            &ct,
            &mut reader,
            "blk.0",
            &placed_on(dev.clone(), 0),
            0,
            2,
            MoeRoutingConfig::default(),
            Activation::Gelu,
        )
        .unwrap();
        assert_eq!(moe.experts.len(), n);
        for (e, expert) in moe.experts.iter().enumerate() {
            let held =
                |w: &crate::inference::layers::QMatMul| dq(w.quantized_weight().unwrap().as_ref());
            assert!(
                same(&held(&expert.gate), &want_gate.get(e).unwrap()),
                "expert {e}'s gate"
            );
            assert!(
                same(&held(&expert.up), &want_up.get(e).unwrap()),
                "expert {e}'s up"
            );
        }
        assert_eq!(moe.activation, Activation::Gelu);
        assert_eq!(moe.expert_scales.map(|s| s.host), Some(scales));
        let [g, u] =
            super::unfuse_expert_stack(&ct, &mut reader, "blk.0.ffn_gate_up_exps.weight", &dev)
                .unwrap();
        assert_eq!(g.shape().dims(), &[n, inter, hidden]);
        assert_eq!(g.dtype(), GgmlDType::Q8_0);
        assert!(same(&dq(&g), &want_gate), "the stacked gate");
        assert!(same(&dq(&u), &want_up), "the stacked up");
    }

    /// Layer 0 wholly on `device`, its experts in the machine's memory when
    /// `experts_in_ram` is 1.
    fn placed_on(
        device: Device,
        experts_in_ram: usize,
    ) -> crate::inference::split::hybrid::LayerPlacement {
        let rope = Tensor::zeros((1, 1), candle_core::DType::F32, &device).unwrap();
        crate::inference::split::hybrid::LayerPlacement::uniform(0, device, rope.clone(), rope)
            .unwrap()
            .with_experts_on_the_processor(experts_in_ram)
    }

    /// #138 (3): a card-held layer told to keep its experts in RAM loads its
    /// router on the card and every expert on the processor, one quantized
    /// matrix each (never stacked — the card kernel cannot read RAM), in the
    /// form a prompt's experts can be copied to the card. Fed an activation on
    /// the card, it picks the experts the processor picks, answers a decode
    /// step as the layer held wholly on the processor does, and a prompt as
    /// that layer does when offered the card (#138 (1), the same kernel) —
    /// within float rounding: the card multiplies the router itself. The
    /// card's f16 prompt kernel is not the processor's answer (0.149 off a
    /// largest output of 5.56 here, both paths alike); it was judged against
    /// llama.cpp on a real model, not here.
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn a_card_layer_with_its_experts_in_ram_answers_as_a_processor_layer_does() {
        use super::MoeFfn;
        // The card as a worker opens it (`load_device`, the one place).
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let card = super::load_device(false);
        if !card.is_cuda() {
            return;
        }
        let (n, hidden, inter) = (8, 64, 32);
        let (ct, mut reader) = moe_gguf(n, hidden, inter);
        let load = |placement, reader: &mut std::io::Cursor<Vec<u8>>| {
            load_moe_ffn(
                &ct,
                reader,
                "blk.0",
                &placement,
                0,
                2,
                MoeRoutingConfig::default(),
                Activation::SiLU,
            )
            .unwrap()
        };
        let processor = load(placed_on(Device::Cpu, 0), &mut reader);
        let mut moe = load(placed_on(card.clone(), 1), &mut reader);
        assert!(moe.gate.device().is_cuda(), "the router left the card");
        assert!(moe.stacked.is_none(), "experts in RAM were stacked");
        assert_eq!(moe.experts.len(), n);
        assert!(
            moe.experts_on_the_processor(),
            "the experts went to the card"
        );
        // What the loader's pass gives such a layer
        // (`let_processor_layers_read_prompts_on`): the card, for a prompt.
        assert!(moe.experts_could_stack_on_a_card());
        moe.prompt_card = Some(card.clone());
        let offered = MoeFfn {
            prompt_card: Some(card.clone()),
            bank: None,
            ..processor.clone()
        };
        let largest_gap = |a: &Tensor, b: &Tensor| {
            (a.to_device(&Device::Cpu).unwrap() - b.to_device(&Device::Cpu).unwrap())
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
        };
        for tokens in [1, 40] {
            let x = Tensor::from_vec(
                (0..tokens * hidden)
                    .map(|i| (i as f32 * 0.11).sin())
                    .collect::<Vec<f32>>(),
                (1, tokens, hidden),
                &Device::Cpu,
            )
            .unwrap();
            let flat = x.reshape((tokens, hidden)).unwrap();
            let picks = |routes: Vec<Vec<(usize, f32)>>| -> Vec<Vec<usize>> {
                routes
                    .into_iter()
                    .map(|r| r.into_iter().map(|p| p.0).collect())
                    .collect()
            };
            assert_eq!(
                picks(moe.route(&flat.to_device(&card).unwrap()).unwrap()),
                picks(processor.route(&flat).unwrap()),
                "{tokens} tokens: the card picked other experts"
            );
            let got = moe.forward(&x.to_device(&card).unwrap()).unwrap();
            assert!(
                got.device().is_cuda(),
                "the answer did not come back to the card"
            );
            // A decode step runs the processor's own experts; a prompt runs
            // the card's kernel, as a processor layer offered the card does.
            let want = if tokens < crate::inference::layers::PROMPT_ON_CARD_MIN_TOKENS {
                processor.forward(&x).unwrap()
            } else {
                offered.forward(&x).unwrap()
            };
            let gap = largest_gap(&got, &want);
            assert!(
                gap < 1e-4,
                "{tokens} tokens: {gap} off the processor layer's answer"
            );
        }
    }

    /// The processor answers for the experts a bank misses (`bank_answers`):
    /// the step's rows are the stacked layer's, to rounding, while experts are
    /// missing, while their copies arrive beside the steps, and once they are
    /// read from their slots; and where nobody answers, the card gives up
    /// waiting and reads them itself, to the same rows.
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn a_banks_missing_experts_are_answered_by_the_processor_or_read_in_place() {
        use crate::inference::layers::bank_answers::seat_the_banks;
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let card = super::load_device(false);
        if !card.is_cuda() {
            return;
        }
        let (n, hidden, inter, dev) = (8, 64, 32, Device::Cpu);
        let wave = |count: usize, seed: f32, size: f32| -> Vec<f32> {
            (0..count).map(|i| (i as f32 * seed).sin() * size).collect()
        };
        let q8 = |shape: (usize, usize, usize), seed: f32| {
            let v = wave(shape.0 * shape.1 * shape.2, seed, 0.5);
            QTensor::quantize(&Tensor::from_vec(v, shape, &dev).unwrap(), GgmlDType::Q8_0).unwrap()
        };
        let router = Tensor::from_vec(wave(n * hidden, 0.37, 1.0), (n, hidden), &dev).unwrap();
        let router = QTensor::quantize(&router, GgmlDType::F32).unwrap();
        let (gate, up, down) = (
            q8((n, inter, hidden), 0.013),
            q8((n, inter, hidden), 0.029),
            q8((n, hidden, inter), 0.041),
        );
        let bias = |width: usize, seed: f32| {
            let v = Tensor::from_vec(wave(n * width, seed, 2.0), (n, width), &dev).unwrap();
            QTensor::quantize(&v, GgmlDType::F32).unwrap()
        };
        let (gate_b, up_b, down_b) = (bias(inter, 0.31), bias(inter, 0.37), bias(hidden, 0.41));
        let weights = [
            ("blk.0.ffn_gate_inp.weight", &router),
            ("blk.0.ffn_gate_exps.weight", &gate),
            ("blk.0.ffn_up_exps.weight", &up),
            ("blk.0.ffn_down_exps.weight", &down),
        ];
        // gpt-oss's: each expert's own biases beside its three weights.
        let biases = [
            ("blk.0.ffn_gate_exps.bias", &gate_b),
            ("blk.0.ffn_up_exps.bias", &up_b),
            ("blk.0.ffn_down_exps.bias", &down_b),
        ];
        for activation in [Activation::SiLU, Activation::Gelu, Activation::SwigluOai] {
            let biased = activation == Activation::SwigluOai;
            let (ct, mut reader) = if biased {
                written(&[&weights[..], &biases[..]].concat())
            } else {
                written(&weights)
            };
            let mut load = |placement| {
                load_moe_ffn(
                    &ct,
                    &mut reader,
                    "blk.0",
                    &placement,
                    0,
                    2,
                    MoeRoutingConfig::default(),
                    activation,
                )
                .unwrap()
            };
            let stacked = load(placed_on(card.clone(), 0));
            let banked = load(placed_on(card.clone(), 1).with_expert_slots(3));
            let bank = banked.bank.clone().expect("no bank was made");
            assert_eq!(banked.expert_biases.is_some(), biased);
            assert_eq!(
                seat_the_banks(vec![(bank.clone(), banked.clone())]).unwrap(),
                1
            );
            let compare = |from: usize, steps: usize| {
                for t in from..from + steps {
                    let tokens = [1, 1, 2, 1, 8][t % 5];
                    let x = wave(tokens * hidden + 97 * t, 0.11, 1.0)[97 * t..].to_vec();
                    let x = Tensor::from_vec(x, (1, tokens, hidden), &card).unwrap();
                    let rows = |m: &crate::inference::layers::MoeFfn| -> Vec<f32> {
                        let y = m.forward(&x).unwrap().flatten_all().unwrap();
                        y.to_vec1().unwrap()
                    };
                    let (got, want) = (rows(&banked), rows(&stacked));
                    let gap = got
                        .iter()
                        .zip(&want)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f32::max);
                    let size = want.iter().fold(0f32, |m, v| m.max(v.abs()));
                    assert!(
                        gap <= size * 0.02,
                        "{activation:?}, step {t} ({tokens} tokens): {gap} off rows of {size}"
                    );
                    // Room for the copies to arrive between some of the steps.
                    if t % 3 == 0 {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                }
                bank.counts().unwrap()
            };
            let c = compare(0, 60);
            assert!(c.asked > 0, "the processor was asked nothing: {c:?}");
            assert_eq!(c.late, 0, "{c:?}");
            assert_eq!(c.read_in_place, 0, "{c:?}");
            assert!(c.copied > 3, "nothing was copied beside the steps: {c:?}");
            assert!(c.found > 0, "no copy was ever read from its slot: {c:?}");
            // A model of such layers writes its words on the card: a reply
            // teaches no guesser there (#751).
            let mut model = super::super::tests::drafting::whole_model();
            for layer in &mut model.layers {
                let super::LayerVariant::Dense(w) = layer else {
                    panic!("fixture: dense layers")
                };
                w.ffn = super::super::FfnVariant::MoE(banked.clone());
            }
            model.device = card.clone();
            model.layer_devices.clear();
            assert!(!model.runs_entirely_on_card());
            assert_eq!(model.a_reply_teaches_from(), None);
            // Nobody answers any more: late, held for the asks after, then
            // copied inside the step while the asking rests.
            bank.stop_the_answers_for_test();
            let after = compare(60, 200);
            assert!(after.late > 0, "{after:?}");
            assert!(after.read_in_place > 0, "{after:?}");
            assert!(
                after.asked - c.asked < 200,
                "the asking never rested: {after:?}"
            );
        }
    }

    /// #366 (5): a card layer keeping its experts in the machine's memory with
    /// an expert bank answers EXACTLY as the same layer stacked whole on the
    /// card — the same router, the same kernel, the same bytes, read from a
    /// slot or in place — over a run of steps that fill the bank, evict from
    /// it, and (eight tokens' picks against three slots) read some experts in
    /// place. A separate gate and up, Gemma 4's fused gate|up stack, and
    /// gpt-oss's experts with biases of their own. A
    /// longer forward leaves the bank alone and goes the processor's way; a
    /// prompt takes its stack from the bank, the bytes a host copy makes.
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn a_card_layer_with_an_expert_bank_answers_as_the_layer_stacked_on_the_card() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let card = super::load_device(false);
        if !card.is_cuda() {
            return;
        }
        let (n, hidden, inter) = (8, 64, 32);
        let dev = Device::Cpu;
        let q8 = |shape: (usize, usize, usize), seed: f32| {
            let v: Vec<f32> = (0..shape.0 * shape.1 * shape.2)
                .map(|i| ((i as f32 * seed).sin()) * 0.5)
                .collect();
            QTensor::quantize(&Tensor::from_vec(v, shape, &dev).unwrap(), GgmlDType::Q8_0).unwrap()
        };
        let router = QTensor::quantize(
            &Tensor::from_vec(
                (0..n * hidden)
                    .map(|i| (i as f32 * 0.37).cos())
                    .collect::<Vec<f32>>(),
                (n, hidden),
                &dev,
            )
            .unwrap(),
            GgmlDType::F32,
        )
        .unwrap();
        let (gate, up, down) = (
            q8((n, inter, hidden), 0.013),
            q8((n, inter, hidden), 0.029),
            q8((n, hidden, inter), 0.041),
        );
        let fused = {
            let g = gate.dequantize(&dev).unwrap();
            let u = up.dequantize(&dev).unwrap();
            QTensor::quantize(&Tensor::cat(&[&g, &u], 1).unwrap(), GgmlDType::Q8_0).unwrap()
        };
        let bias = |width: usize, seed: f32| {
            let v: Vec<f32> = (0..n * width)
                .map(|i| (i as f32 * seed).sin() * 2.0)
                .collect();
            QTensor::quantize(
                &Tensor::from_vec(v, (n, width), &dev).unwrap(),
                GgmlDType::F32,
            )
            .unwrap()
        };
        let files = [
            written(&[
                ("blk.0.ffn_gate_inp.weight", &router),
                ("blk.0.ffn_gate_exps.weight", &gate),
                ("blk.0.ffn_up_exps.weight", &up),
                ("blk.0.ffn_down_exps.weight", &down),
            ]),
            written(&[
                ("blk.0.ffn_gate_inp.weight", &router),
                ("blk.0.ffn_gate_up_exps.weight", &fused),
                ("blk.0.ffn_down_exps.weight", &down),
            ]),
            // gpt-oss's: each expert's own biases beside its three weights.
            written(&[
                ("blk.0.ffn_gate_inp.weight", &router),
                ("blk.0.ffn_gate_exps.weight", &gate),
                ("blk.0.ffn_up_exps.weight", &up),
                ("blk.0.ffn_down_exps.weight", &down),
                ("blk.0.ffn_gate_exps.bias", &bias(inter, 0.31)),
                ("blk.0.ffn_up_exps.bias", &bias(inter, 0.37)),
                ("blk.0.ffn_down_exps.bias", &bias(hidden, 0.41)),
            ]),
        ];
        for (file, (ct, mut reader)) in files.into_iter().enumerate() {
            let activation = [Activation::SiLU, Activation::SiLU, Activation::SwigluOai][file];
            let mut load = |placement| {
                load_moe_ffn(
                    &ct,
                    &mut reader,
                    "blk.0",
                    &placement,
                    0,
                    2,
                    MoeRoutingConfig::default(),
                    activation,
                )
                .unwrap()
            };
            let stacked = load(placed_on(card.clone(), 0));
            let banked = load(placed_on(card.clone(), 1).with_expert_slots(3));
            let processor = load(placed_on(Device::Cpu, 0));
            assert!(
                stacked.stacked.is_some(),
                "file {file}: not stacked on the card"
            );
            let bank = banked.bank.clone().expect("no bank was made");
            assert!(banked.experts_on_the_processor() && banked.stacked.is_none());
            assert_eq!(bank.n_slots(), 3);
            let step = |t: usize, tokens: usize| {
                Tensor::from_vec(
                    (0..tokens * hidden)
                        .map(|i| ((i + 97 * t) as f32 * 0.11).sin())
                        .collect::<Vec<f32>>(),
                    (1, tokens, hidden),
                    &card,
                )
                .unwrap()
            };
            let host = |t: Tensor| t.to_device(&Device::Cpu).unwrap().flatten_all().unwrap();
            for t in 0..40 {
                let tokens = [1, 1, 2, 1, 8][t % 5];
                let x = step(t, tokens);
                let (got, want) = (
                    host(banked.forward(&x).unwrap()),
                    host(stacked.forward(&x).unwrap()),
                );
                assert_eq!(
                    got.to_vec1::<f32>().unwrap(),
                    want.to_vec1::<f32>().unwrap(),
                    "file {file}, step {t} ({tokens} tokens): the bank answered otherwise"
                );
            }
            let c = bank.counts().unwrap();
            assert!(c.found > 0, "file {file}: no pick found a slot: {c:?}");
            assert!(c.copied > 3, "file {file}: the bank never evicted: {c:?}");
            assert!(
                c.read_in_place > 0,
                "file {file}: no pick was read in place: {c:?}"
            );
            // A forward past the bank's width goes the processor's way (as the
            // layer held on the processor answers, within the card's rounding
            // of the router) and leaves the bank as it was.
            let wide = step(99, crate::inference::layers::moe_bank::BANK_MOST_TOKENS + 1);
            let got = host(banked.forward(&wide).unwrap());
            let want = host(
                processor
                    .forward(&wide.to_device(&Device::Cpu).unwrap())
                    .unwrap(),
            );
            let gap = (got - want)
                .unwrap()
                .abs()
                .unwrap()
                .max(0)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert!(
                gap < 1e-4,
                "file {file}: a wide forward {gap} off the processor's"
            );
            assert_eq!(
                bank.counts().unwrap(),
                c,
                "file {file}: a wide forward moved the bank"
            );
            // A prompt's stack from the bank — the experts in its slots card
            // to card, the rest from host memory — holds, entry by entry, the
            // bytes `stack_some` copies from host memory alone.
            let used: Vec<usize> = vec![6, 1, 3, 0, 7, 4, 2];
            let from_bank = bank.stack_for_prompt(&used).unwrap();
            // Seven of eight experts, so at least two of the three a slot
            // holds came card to card — and the count says so.
            let tallied = bank.counts().unwrap();
            assert_eq!(
                (tallied.prompt_from_slots - c.prompt_from_slots)
                    + (tallied.prompt_from_host - c.prompt_from_host),
                used.len() as u64,
                "file {file}: {tallied:?}"
            );
            assert!(
                tallied.prompt_from_slots - c.prompt_from_slots >= 2,
                "file {file}: the prompt stack read no slot: {tallied:?}"
            );
            type Projection =
                fn(&crate::inference::layers::ExpertFfn) -> &crate::inference::layers::QMatMul;
            let projection: [Projection; 3] = [|e| &e.gate, |e| &e.up, |e| &e.down];
            for (p, w) in projection.into_iter().enumerate() {
                let parts: Vec<(usize, &QTensor)> = used
                    .iter()
                    .map(|&e| {
                        (
                            e,
                            w(&banked.experts[e]).quantized_weight().unwrap().as_ref(),
                        )
                    })
                    .collect();
                let from_host = QTensor::stack_some(&card, n, &parts).unwrap();
                let (bank_bytes, host_bytes) =
                    (from_bank[p].data().unwrap(), from_host.data().unwrap());
                let entry = host_bytes.len() / n;
                assert_eq!(bank_bytes.len(), used.len() * entry);
                for (j, &e) in used.iter().enumerate() {
                    assert!(
                        bank_bytes[j * entry..(j + 1) * entry]
                            == host_bytes[e * entry..(e + 1) * entry],
                        "file {file}, projection {p}: entry {j} is not expert {e}"
                    );
                }
            }
            // A prompt through the layer reads that stack: its answer is the
            // same layer's without the bank, bit for bit, and the bank stays.
            let mut prompted = banked.clone();
            prompted.prompt_card = Some(card.clone());
            let mut hosted = prompted.clone();
            hosted.bank = None;
            // Offered the card, a forward past the bank's width reads its
            // picks there too (a peer's check of 9-17 rows), as the layer
            // stacked whole answers it.
            let got = host(prompted.forward(&wide).unwrap());
            let want = host(stacked.forward(&wide).unwrap());
            let gap = (got - want)
                .unwrap()
                .abs()
                .unwrap()
                .max(0)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert!(
                gap < 1e-4,
                "file {file}: a wide forward on the card {gap} off the stacked layer's"
            );
            let prompt = step(7, crate::inference::layers::PROMPT_ON_CARD_MIN_TOKENS + 1);
            assert_eq!(
                host(prompted.forward(&prompt).unwrap())
                    .to_vec1::<f32>()
                    .unwrap(),
                host(hosted.forward(&prompt).unwrap())
                    .to_vec1::<f32>()
                    .unwrap(),
                "file {file}: a prompt read from the bank answered otherwise"
            );
            // Few experts picked: the stack holds them alone and its picks are
            // numbered by entry, but an expert's own biases are the expert's.
            // Without a bank nine tokens are the processor's, so those are held
            // against the layer stacked whole.
            for t in [3, 11, 20] {
                for (tokens, other) in [(9, &stacked), (prompt.dim(1).unwrap(), &hosted)] {
                    let x = step(t, 1).repeat((1, tokens, 1)).unwrap();
                    let x = x.contiguous().unwrap();
                    let got = host(prompted.forward(&x).unwrap());
                    let want = host(other.forward(&x).unwrap());
                    let gap = (got - want).unwrap().abs().unwrap().max(0).unwrap();
                    let gap = gap.to_scalar::<f32>().unwrap();
                    assert!(
                        gap < 1e-4,
                        "file {file}: {tokens} tokens of the same picks are {gap} off"
                    );
                }
            }
            let after = bank.counts().unwrap();
            assert_eq!(
                (after.found, after.copied, after.read_in_place),
                (c.found, c.copied, c.read_in_place),
                "file {file}: a prompt moved the bank"
            );
            // What a prompt's last words picked is in the slots when its reply
            // begins, copied from the prompt's stack: the same word's step finds
            // every pick there and answers as the layer stacked whole does.
            for t in 0..12 {
                let word = step(t, 1);
                let prompt = word.repeat((1, prompt.dim(1).unwrap(), 1)).unwrap();
                prompted.forward(&prompt.contiguous().unwrap()).unwrap();
                let before = bank.counts().unwrap();
                assert_eq!(
                    host(banked.forward(&word).unwrap())
                        .to_vec1::<f32>()
                        .unwrap(),
                    host(stacked.forward(&word).unwrap())
                        .to_vec1::<f32>()
                        .unwrap(),
                    "file {file}, word {t}: an expert a prompt left answers otherwise"
                );
                let step = bank.counts().unwrap().since(before);
                assert_eq!(
                    (step.found, step.copied, step.read_in_place),
                    (banked.n_experts_used as u64, 0, 0),
                    "file {file}, word {t}: not in the slots after its prompt"
                );
            }
            assert!(
                bank.counts().unwrap().kept > 3,
                "file {file}: no prompt changed the slots"
            );
        }
    }

    /// #292: the card's grouped kernels read the 32-block types a row too
    /// narrow for a K-quant is stored in — llama.cpp's quantizer puts a Q2_K
    /// file's 704-wide down experts in Q4_0, a Q4_K one's in Q5_0, a Q5_K one's
    /// in Q5_1 — so such a layer stays STACKED on the card. A decode step's
    /// one-row kernel is the arithmetic of candle's own card product (llama.cpp's
    /// MMVQ: the same `vec_dot`, the activation in q8_1), so the layer answers as
    /// it does holding one matrix per expert on the card, within float
    /// rounding (~1e-7 of its largest output). A prompt's experts go to
    /// llama.cpp's MMQ (#138 (1h)), which rounds the activation to 8 bits as
    /// the processor's product does, but keeps each block's scale and sum in
    /// f16. A weight with a per-block min (Q4_1, Q5_1, the K-quants) then lands
    /// 1.6-2.04x the processor's distance from the exact answer (the same
    /// experts in f32); Q4_0 lands on it (6.4e-3). That is llama.cpp's own
    /// arithmetic: replies were judged 159/160 and 160/160 against it. The
    /// counter says which kernel ran. The older f16 tensor-core kernel
    /// (`SWARMLLM_MOE_CARD_PROMPT=wmma`) lands nearer than the processor:
    /// 2.8-7.7e-4 of the largest output against 6.4-9.4e-3. A misread
    /// block (a nibble, a fifth bit, a scale) is off by the answer's own size —
    /// a Q5_0 fifth bit read from the wrong lane was 0.55 off, Q4_0 read as
    /// Q4_1 NaN. The weights are hashed, not smooth: smooth ones cancel in the
    /// sum, and every type was then ~5% off the processor, Q4_K's and Q2_K's
    /// (read since #138) as much as the new ones.
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn a_card_layer_keeps_32_block_experts_stacked_and_reads_them_right() {
        // How much further from the exact answer than the processor's product
        // llama.cpp's MMQ may land: 2.5x, against 1.6-2.04x measured, where a
        // misread block lands ~100x off or NaN.
        const THE_CARD_OVER_THE_PROCESSOR: f32 = 2.5;
        const A_CHECK: usize = 12;
        const A_PROMPT: usize = 40;
        use super::MoeFfn;
        use crate::inference::layers::{ExpertFfn, QMatMul, MOE_CARD_ONE_ROW_MAX_TOKENS};
        use GgmlDType as G;
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let card = super::load_device(false);
        if !card.is_cuda() {
            return;
        }
        // Gate and up 256 wide (a K-quant fits), down 96 (only a 32-block
        // type does), as a 26B-A4B's 2816 and 704.
        let (n, hidden, inter) = (8, 256, 96);
        // splitmix64 into [-0.5, 0.5).
        let hashed = |count: usize, salt: u64| -> Vec<f32> {
            (0..count as u64)
                .map(|i| {
                    let mut z = (i ^ (salt << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32 - 0.5
                })
                .collect()
        };
        let file = |dtypes: [G; 3]| {
            let q = |shape: (usize, usize, usize), salt: u64, dtype: G| {
                let v = hashed(shape.0 * shape.1 * shape.2, salt);
                QTensor::quantize(&Tensor::from_vec(v, shape, &Device::Cpu).unwrap(), dtype)
                    .unwrap()
            };
            let router = Tensor::from_vec(hashed(n * hidden, 1), (n, hidden), &Device::Cpu);
            let router = QTensor::quantize(&router.unwrap(), G::F32).unwrap();
            written(&[
                ("blk.0.ffn_gate_inp.weight", &router),
                (
                    "blk.0.ffn_gate_exps.weight",
                    &q((n, inter, hidden), 2, dtypes[0]),
                ),
                (
                    "blk.0.ffn_up_exps.weight",
                    &q((n, inter, hidden), 3, dtypes[1]),
                ),
                (
                    "blk.0.ffn_down_exps.weight",
                    &q((n, hidden, inter), 4, dtypes[2]),
                ),
            ])
        };
        let load = |dtypes: [G; 3], device: &Device| -> MoeFfn {
            let (ct, mut reader) = file(dtypes);
            load_moe_ffn(
                &ct,
                &mut reader,
                "blk.0",
                &placed_on(device.clone(), 0),
                0,
                2,
                MoeRoutingConfig::default(),
                Activation::Gelu,
            )
            .unwrap()
        };
        // The same layer holding one quantized matrix per expert on the card.
        let per_expert = |dtypes: [G; 3], stacked: &MoeFfn| -> MoeFfn {
            let (ct, mut reader) = file(dtypes);
            let mut stack = |name: &str| {
                split_expert_stack(&ct, &mut reader, &format!("blk.0.{name}.weight"), &card)
                    .unwrap()
                    .into_iter()
                    .map(|q| QMatMul::from_qtensor(q).unwrap())
            };
            let (gate, up, down) = (
                stack("ffn_gate_exps"),
                stack("ffn_up_exps").collect::<Vec<_>>(),
                stack("ffn_down_exps").collect::<Vec<_>>(),
            );
            MoeFfn {
                experts: gate
                    .zip(up)
                    .zip(down)
                    .map(|((gate, up), down)| ExpertFfn { gate, up, down })
                    .collect(),
                stacked: None,
                ..stacked.clone()
            }
        };
        // The largest gap from `want`, over want's largest value.
        let relative_gap = |got: &Tensor, want: &Tensor| {
            let largest = |t: Tensor| {
                t.abs()
                    .unwrap()
                    .max_all()
                    .unwrap()
                    .to_scalar::<f32>()
                    .unwrap()
            };
            let want = want.to_device(&Device::Cpu).unwrap();
            let gap = largest((got.to_device(&Device::Cpu).unwrap() - &want).unwrap());
            gap / largest(want)
        };
        // (tokens, gap, ceiling): 1 and 5 tokens against one matrix per expert
        // on the card; a check's 12 against the same rows inside the prompt's
        // 40 (a row's sum does not depend on the rows beside it, #771); those
        // against the exact answer, no further off than the processor's own
        // product is.
        let gaps = |dtypes: [G; 3]| -> Vec<(usize, f32, f32)> {
            let processor = load(dtypes, &Device::Cpu);
            let on_card = load(dtypes, &card);
            assert!(
                on_card.stacked.is_some(),
                "{dtypes:?}: not stacked on the card"
            );
            let unstacked = per_expert(dtypes, &on_card);
            // The same layer with every expert dequantized to f32.
            let exact = MoeFfn {
                experts: processor
                    .experts
                    .iter()
                    .map(|e| {
                        let f = |w: &QMatMul| {
                            let d = w
                                .quantized_weight()
                                .unwrap()
                                .dequantize(&Device::Cpu)
                                .unwrap();
                            QMatMul::from_qtensor(QTensor::quantize(&d, G::F32).unwrap()).unwrap()
                        };
                        ExpertFfn {
                            gate: f(&e.gate),
                            up: f(&e.up),
                            down: f(&e.down),
                        }
                    })
                    .collect(),
                ..processor.clone()
            };
            [1usize, 5, A_CHECK, A_PROMPT]
                .into_iter()
                .map(|tokens| {
                    let x = Tensor::from_vec(
                        hashed(tokens * hidden, 5),
                        (1, tokens, hidden),
                        &Device::Cpu,
                    )
                    .unwrap();
                    let flat = x.reshape((tokens, hidden)).unwrap();
                    let picks = |routes: Vec<Vec<(usize, f32)>>| -> Vec<Vec<usize>> {
                        routes
                            .into_iter()
                            .map(|r| r.into_iter().map(|p| p.0).collect())
                            .collect()
                    };
                    assert_eq!(
                        picks(on_card.route(&flat.to_device(&card).unwrap()).unwrap()),
                        picks(processor.route(&flat).unwrap()),
                        "{dtypes:?}, {tokens} tokens: the card picked other experts"
                    );
                    let on = x.to_device(&card).unwrap();
                    let products = candle_core::quantized::cuda::expert_mmq_products();
                    let got = on_card.forward(&on).unwrap();
                    let on_mmq = candle_core::quantized::cuda::expert_mmq_products() > products;
                    // #771: past a captured step's rows, a check's as a prompt's.
                    // A layer holding IQ1_M, which has no MMQ kernel, stays with
                    // the older one.
                    assert_eq!(
                        on_mmq,
                        tokens > MOE_CARD_ONE_ROW_MAX_TOKENS && !dtypes.contains(&G::Iq1M),
                        "{dtypes:?}, {tokens} tokens: read by another kernel"
                    );
                    if tokens == A_CHECK {
                        // The first rows of the prompt below, read alone.
                        let prompt = Tensor::from_vec(
                            hashed(A_PROMPT * hidden, 5),
                            (1, A_PROMPT, hidden),
                            &card,
                        );
                        let want = on_card.forward(&prompt.unwrap()).unwrap();
                        let want = want.narrow(1, 0, tokens).unwrap();
                        (tokens, relative_gap(&got, &want), 1e-4)
                    } else if tokens > MOE_CARD_ONE_ROW_MAX_TOKENS {
                        let truth = exact.forward(&x).unwrap();
                        let processor_gap = relative_gap(&processor.forward(&x).unwrap(), &truth);
                        // Q8_1 activations, MMQ's and the older kernel's,
                        // keep each block's scale and sum in f16: a weight
                        // with a per-block min reads it 1.6-2.04x the
                        // processor's gap (2026-12-19), one and a half bits
                        // 1.98x (IQ1_M, whose rows are the one-row kernel's to
                        // 3e-7 above; 2027-01-01).
                        let ceiling = processor_gap * THE_CARD_OVER_THE_PROCESSOR;
                        (tokens, relative_gap(&got, &truth), ceiling)
                    } else {
                        let want = unstacked.forward(&on).unwrap();
                        (tokens, relative_gap(&got, &want), 1e-4)
                    }
                })
                .collect()
        };
        let mut failures = Vec::new();
        for dtypes in [
            [G::Q8_0, G::Q8_0, G::Q4_0],
            [G::Q8_0, G::Q8_0, G::Q4_1],
            [G::Q8_0, G::Q8_0, G::Q5_0],
            [G::Q8_0, G::Q8_0, G::Q5_1],
            [G::Q4_1, G::Q4_0, G::Q5_1],
            [G::Q2K, G::Q2K, G::Q4_0],
            [G::Q4K, G::Q4K, G::Q5_0],
            [G::Q5K, G::Q5K, G::Q5_1],
            // #404: a popular Qwen4 file's gate and up; a down row of 96 is
            // what IQ4_XS and Q3_K files keep as IQ4_NL.
            [G::Iq4Xs, G::Iq4Xs, G::Iq4Nl],
            [G::Iq4Nl, G::Iq4Nl, G::Q5_0],
            // And of three bits and less, as the smallest uploads mix them.
            [G::Iq2Xxs, G::Iq2Xxs, G::Iq4Nl],
            [G::Iq2Xs, G::Iq3Xxs, G::Iq4Nl],
            [G::Iq2S, G::Iq3S, G::Q4_0],
            [G::Iq1S, G::Iq1S, G::Q5_0],
            [G::Iq1S, G::Iq1M, G::Q5_0],
            [G::Q2_0, G::Q2_0, G::Iq4Nl],
        ] {
            for (tokens, gap, ceiling) in gaps(dtypes) {
                eprintln!("{dtypes:?} {tokens} tokens: {gap:.2e} off (ceiling {ceiling:.2e})");
                // A misread scale can be NaN, which no ceiling compares above.
                if gap.is_nan() || gap >= ceiling {
                    failures.push(format!(
                        "{dtypes:?}, {tokens} tokens: {gap} (ceiling {ceiling})"
                    ));
                }
            }
        }
        assert!(failures.is_empty(), "off the reference: {failures:#?}");
    }

    /// #390 step 7: gpt-oss's expert layer — MXFP4 stacks with a bias on each
    /// expert's gate, up and down, a router bias, the clamped SwiGLU — stays
    /// STACKED on a card and answers as the processor's exact arithmetic does.
    /// One and five tokens (the one-row kernel) against the same layer holding
    /// one matrix per expert on the card (candle's MMVQ, the same `vec_dot`,
    /// biases through `expert_ffn`) within float rounding, and against the
    /// exact answer (the experts dequantized to f32) no further off than the
    /// processor's own 8-bit product; 40 (the tensor-core kernel, f16) against
    /// the exact answer the same way. A bias added to the wrong pair's row, or
    /// not at all, is off by the bias's own size — the biases here are a third
    /// of the outputs'.
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn a_card_layer_keeps_biased_mxfp4_experts_stacked_and_reads_them_right() {
        use super::MoeFfn;
        use crate::inference::layers::{ExpertFfn, QMatMul, MOE_CARD_ONE_ROW_MAX_TOKENS};
        use GgmlDType as G;
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let card = super::load_device(false);
        if !card.is_cuda() {
            eprintln!("SKIPPED: no card");
            return;
        }
        let (n, hidden, inter) = (8, 256, 128);
        let hashed = |count: usize, salt: u64| -> Vec<f32> {
            (0..count as u64)
                .map(|i| {
                    let mut z = (i ^ (salt << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32 - 0.5
                })
                .collect()
        };
        let f32s = |shape: (usize, usize), salt: u64, scale: f32| {
            let v: Vec<f32> = hashed(shape.0 * shape.1, salt)
                .iter()
                .map(|v| v * scale)
                .collect();
            QTensor::quantize(&Tensor::from_vec(v, shape, &Device::Cpu).unwrap(), G::F32).unwrap()
        };
        let file = || {
            let q = |shape: (usize, usize, usize), salt: u64| {
                let v = hashed(shape.0 * shape.1 * shape.2, salt);
                QTensor::quantize(&Tensor::from_vec(v, shape, &Device::Cpu).unwrap(), G::Mxfp4)
                    .unwrap()
            };
            let router_bias = {
                let v = hashed(n, 9);
                QTensor::quantize(&Tensor::from_vec(v, (n,), &Device::Cpu).unwrap(), G::F32)
                    .unwrap()
            };
            written(&[
                ("blk.0.ffn_gate_inp.weight", &f32s((n, hidden), 1, 1.0)),
                ("blk.0.ffn_gate_inp.bias", &router_bias),
                ("blk.0.ffn_gate_exps.weight", &q((n, inter, hidden), 2)),
                ("blk.0.ffn_up_exps.weight", &q((n, inter, hidden), 3)),
                ("blk.0.ffn_down_exps.weight", &q((n, hidden, inter), 4)),
                ("blk.0.ffn_gate_exps.bias", &f32s((n, inter), 6, 2.0)),
                ("blk.0.ffn_up_exps.bias", &f32s((n, inter), 7, 2.0)),
                ("blk.0.ffn_down_exps.bias", &f32s((n, hidden), 8, 2.0)),
            ])
        };
        let load = |device: &Device| -> MoeFfn {
            let (ct, mut reader) = file();
            load_moe_ffn(
                &ct,
                &mut reader,
                "blk.0",
                &placed_on(device.clone(), 0),
                0,
                4,
                MoeRoutingConfig::default(),
                Activation::SwigluOai,
            )
            .unwrap()
        };
        let processor = load(&Device::Cpu);
        let on_card = load(&card);
        assert!(on_card.stacked.is_some(), "not stacked on the card");
        assert!(
            on_card.expert_biases.is_some() && on_card.router_bias.is_some(),
            "the biases were not read"
        );
        let unstacked = {
            let (ct, mut reader) = file();
            let mut stack = |name: &str| {
                split_expert_stack(&ct, &mut reader, &format!("blk.0.{name}.weight"), &card)
                    .unwrap()
                    .into_iter()
                    .map(|q| QMatMul::from_qtensor(q).unwrap())
            };
            let (gate, up, down) = (
                stack("ffn_gate_exps"),
                stack("ffn_up_exps").collect::<Vec<_>>(),
                stack("ffn_down_exps").collect::<Vec<_>>(),
            );
            MoeFfn {
                experts: gate
                    .zip(up)
                    .zip(down)
                    .map(|((gate, up), down)| ExpertFfn { gate, up, down })
                    .collect(),
                stacked: None,
                ..on_card.clone()
            }
        };
        let exact = MoeFfn {
            experts: processor
                .experts
                .iter()
                .map(|e| {
                    let f = |w: &QMatMul| {
                        let d = w
                            .quantized_weight()
                            .unwrap()
                            .dequantize(&Device::Cpu)
                            .unwrap();
                        QMatMul::from_qtensor(QTensor::quantize(&d, G::F32).unwrap()).unwrap()
                    };
                    ExpertFfn {
                        gate: f(&e.gate),
                        up: f(&e.up),
                        down: f(&e.down),
                    }
                })
                .collect(),
            ..processor.clone()
        };
        let relative_gap = |got: &Tensor, want: &Tensor| {
            let largest = |t: Tensor| {
                t.abs()
                    .unwrap()
                    .max_all()
                    .unwrap()
                    .to_scalar::<f32>()
                    .unwrap()
            };
            let want = want.to_device(&Device::Cpu).unwrap();
            let gap = largest((got.to_device(&Device::Cpu).unwrap() - &want).unwrap());
            gap / largest(want)
        };
        let mut failures = Vec::new();
        for tokens in [1usize, 5, 12, 40] {
            let x = Tensor::from_vec(
                hashed(tokens * hidden, 5),
                (1, tokens, hidden),
                &Device::Cpu,
            )
            .unwrap();
            let flat = x.reshape((tokens, hidden)).unwrap();
            let picks = |routes: Vec<Vec<(usize, f32)>>| -> Vec<Vec<usize>> {
                routes
                    .into_iter()
                    .map(|r| r.into_iter().map(|p| p.0).collect())
                    .collect()
            };
            assert_eq!(
                picks(on_card.route(&flat.to_device(&card).unwrap()).unwrap()),
                picks(processor.route(&flat).unwrap()),
                "{tokens} tokens: the card picked other experts"
            );
            let on = x.to_device(&card).unwrap();
            let got = on_card.forward(&on).unwrap();
            let truth = exact.forward(&x).unwrap();
            let processor_gap = relative_gap(&processor.forward(&x).unwrap(), &truth);
            let to_truth = relative_gap(&got, &truth);
            eprintln!(
                "{tokens} tokens: {to_truth:.2e} off the exact answer (processor {processor_gap:.2e})"
            );
            if to_truth.is_nan() || to_truth > 1.5 * processor_gap + 1e-6 {
                failures.push(format!(
                    "{tokens} tokens: {to_truth} off the exact answer, the processor {processor_gap}"
                ));
            }
            if tokens <= MOE_CARD_ONE_ROW_MAX_TOKENS {
                let gap = relative_gap(&got, &unstacked.forward(&on).unwrap());
                eprintln!("{tokens} tokens: {gap:.2e} off one matrix per expert on the card");
                if gap.is_nan() || gap >= 1e-4 {
                    failures.push(format!("{tokens} tokens: {gap} off one matrix per expert"));
                }
            }
        }
        assert!(failures.is_empty(), "off the reference: {failures:#?}");
    }

    /// Each expert is its own slice of the stack, still QUANTIZED, and holds
    /// exactly that slice's values. The dtype check is the point: dequantizing
    /// the stacks made a 30B-A3B model need ~116 GB where its file is 11 GB.
    #[test]
    fn an_expert_stack_is_cut_into_quantized_experts_holding_their_own_slice() {
        let (n, hidden, inter) = (4, 64, 96);
        let (ct, mut reader) = moe_gguf(n, hidden, inter);
        let experts =
            split_expert_stack(&ct, &mut reader, "blk.0.ffn_gate_exps.weight", &Device::Cpu)
                .unwrap();
        assert_eq!(experts.len(), n);
        let whole = ct
            .tensor(&mut reader, "blk.0.ffn_gate_exps.weight", &Device::Cpu)
            .unwrap()
            .dequantize(&Device::Cpu)
            .unwrap();
        for (e, q) in experts.iter().enumerate() {
            assert_eq!(q.dtype(), GgmlDType::Q8_0, "expert {e} was dequantized");
            assert_eq!(q.shape().dims(), &[inter, hidden]);
            let got = q.dequantize(&Device::Cpu).unwrap();
            let want = whole.get(e).unwrap();
            let diff = (got - want)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert_eq!(diff, 0.0, "expert {e} holds someone else's rows");
        }
    }

    /// The whole feed-forward: one expert per router row, every one quantized,
    /// and no shared expert invented where the file has none.
    #[test]
    fn a_moe_layer_loads_with_every_expert_quantized() {
        let (n, hidden, inter) = (3, 64, 32);
        let (ct, mut reader) = moe_gguf(n, hidden, inter);
        let moe = load_moe_ffn(
            &ct,
            &mut reader,
            "blk.0",
            &placed_on(Device::Cpu, 0),
            0,
            2,
            MoeRoutingConfig::default(),
            Activation::SiLU,
        )
        .unwrap();
        assert_eq!(moe.experts.len(), n);
        for e in &moe.experts {
            for m in [&e.gate, &e.up, &e.down] {
                assert!(
                    matches!(
                        &m.inner,
                        crate::inference::layers::QMatMulInner::Standard(
                            candle_core::quantized::QMatMul::QTensor(_)
                        )
                    ),
                    "an expert matrix was dequantized"
                );
            }
        }
        assert!(moe.shared_gate.is_none() && moe.shared_gate_inp.is_none());
        let x = Tensor::ones((1, 5, hidden), candle_core::DType::F32, &Device::Cpu).unwrap();
        assert_eq!(moe.forward(&x).unwrap().dims(), &[1, 5, hidden]);
    }

    /// An MXFP4 expert stack (unsloth's `MXFP4_MOE` files, gpt-oss) or an
    /// NVFP4 one loads as experts of that type, never dequantized, and the
    /// processor multiplies them — one token and a prompt's 40, gpt-oss's
    /// activation — to the exact answer within the processor's 8-bit rounding
    /// of the activation (`mxfp4_tests` and `nvfp4_tests` pin the products
    /// themselves to llama.cpp's). A misread block is off by the answer's own
    /// size.
    #[test]
    fn a_4_bit_float_expert_layer_runs_on_the_processor() {
        for stored_as in [GgmlDType::Mxfp4, GgmlDType::Nvfp4] {
            a_4_bit_float_expert_layer_runs(stored_as);
        }
    }

    fn a_4_bit_float_expert_layer_runs(stored_as: GgmlDType) {
        use super::MoeFfn;
        use crate::inference::layers::{ExpertFfn, QMatMul};
        // Widths of whole blocks: NVFP4's are of 64.
        let (n, hidden, inter) = (8, 64, 128);
        // splitmix64 into [-0.5, 0.5): hashed, so a misread lane cannot cancel.
        let hashed = |count: usize, salt: u64| -> Vec<f32> {
            (0..count as u64)
                .map(|i| {
                    let mut z = (i ^ (salt << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32 - 0.5
                })
                .collect()
        };
        let q = |shape: (usize, usize, usize), salt: u64| {
            let v = hashed(shape.0 * shape.1 * shape.2, salt);
            QTensor::quantize(
                &Tensor::from_vec(v, shape, &Device::Cpu).unwrap(),
                stored_as,
            )
            .unwrap()
        };
        let router = Tensor::from_vec(hashed(n * hidden, 1), (n, hidden), &Device::Cpu).unwrap();
        let router = QTensor::quantize(&router, GgmlDType::F32).unwrap();
        let (ct, mut reader) = written(&[
            ("blk.0.ffn_gate_inp.weight", &router),
            ("blk.0.ffn_gate_exps.weight", &q((n, inter, hidden), 2)),
            ("blk.0.ffn_up_exps.weight", &q((n, inter, hidden), 3)),
            ("blk.0.ffn_down_exps.weight", &q((n, hidden, inter), 4)),
        ]);
        let moe = load_moe_ffn(
            &ct,
            &mut reader,
            "blk.0",
            &placed_on(Device::Cpu, 0),
            0,
            4,
            MoeRoutingConfig::default(),
            Activation::SwigluOai,
        )
        .unwrap();
        for e in &moe.experts {
            for m in [&e.gate, &e.up, &e.down] {
                assert_eq!(
                    m.quantized_weight().map(|w| w.dtype()),
                    Some(stored_as),
                    "an expert matrix was dequantized"
                );
            }
        }
        // The same layer with every expert dequantized to f32.
        let exact = MoeFfn {
            experts: moe
                .experts
                .iter()
                .map(|e| {
                    let f = |w: &QMatMul| {
                        let d = w
                            .quantized_weight()
                            .unwrap()
                            .dequantize(&Device::Cpu)
                            .unwrap();
                        QMatMul::from_qtensor(QTensor::quantize(&d, GgmlDType::F32).unwrap())
                            .unwrap()
                    };
                    ExpertFfn {
                        gate: f(&e.gate),
                        up: f(&e.up),
                        down: f(&e.down),
                    }
                })
                .collect(),
            ..moe.clone()
        };
        let largest = |t: &Tensor| {
            t.abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
        };
        for tokens in [1usize, 5, 40] {
            let x = Tensor::from_vec(
                hashed(tokens * hidden, 5),
                (1, tokens, hidden),
                &Device::Cpu,
            )
            .unwrap();
            let got = moe.forward(&x).unwrap();
            let want = exact.forward(&x).unwrap();
            let gap = largest(&(&got - &want).unwrap()) / largest(&want);
            assert!(
                gap < 2e-2,
                "{stored_as:?}, {tokens} tokens: {gap} of the largest output off the exact answer"
            );
        }
    }

    /// gpt-oss's biases (#390 item 2, step 4), as llama.cpp's `build_moe_ffn`
    /// adds them: the router's on its logits — it chooses AND weighs — each
    /// expert's gate and up bias before the activation, its down bias before
    /// the routing weight. Checked against a hand-written sum over the
    /// dequantized weights, and the processor's one-region path against one
    /// expert at a time, bit for bit. Loaded on the processor the layer is not
    /// stacked, but a card would stack it: since step 7 the card adds each bias
    /// after its stacked product (`layers::expert_bias_rows`).
    #[test]
    fn a_biased_expert_layer_is_llama_cpps_sum() {
        use crate::inference::layers::QMatMul;
        let (n, hidden, inter, k) = (8usize, 64usize, 96usize, 4usize);
        // splitmix64 into [-0.5, 0.5).
        let hashed = |count: usize, salt: u64| -> Vec<f32> {
            (0..count as u64)
                .map(|i| {
                    let mut z = (i ^ (salt << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32 - 0.5
                })
                .collect()
        };
        let scaled = |v: Vec<f32>, by: f32| v.into_iter().map(|x| x * by).collect::<Vec<f32>>();
        let f32s = |v: Vec<f32>, shape: &[usize]| {
            QTensor::quantize(
                &Tensor::from_vec(v, shape, &Device::Cpu).unwrap(),
                GgmlDType::F32,
            )
            .unwrap()
        };
        let q8 = |shape: (usize, usize, usize), salt: u64| {
            let v = hashed(shape.0 * shape.1 * shape.2, salt);
            QTensor::quantize(
                &Tensor::from_vec(v, shape, &Device::Cpu).unwrap(),
                GgmlDType::Q8_0,
            )
            .unwrap()
        };
        // Biases as large as the products they join, the router's large
        // enough to change which experts are chosen.
        let router_bias = scaled(hashed(n, 6), 4.0);
        let gate_bias = scaled(hashed(n * inter, 7), 2.0);
        let up_bias = scaled(hashed(n * inter, 8), 2.0);
        let down_bias = scaled(hashed(n * hidden, 9), 2.0);
        let (ct, mut reader) = written(&[
            (
                "blk.0.ffn_gate_inp.weight",
                &f32s(hashed(n * hidden, 1), &[n, hidden]),
            ),
            ("blk.0.ffn_gate_inp.bias", &f32s(router_bias.clone(), &[n])),
            ("blk.0.ffn_gate_exps.weight", &q8((n, inter, hidden), 2)),
            ("blk.0.ffn_up_exps.weight", &q8((n, inter, hidden), 3)),
            ("blk.0.ffn_down_exps.weight", &q8((n, hidden, inter), 4)),
            (
                "blk.0.ffn_gate_exps.bias",
                &f32s(gate_bias.clone(), &[n, inter]),
            ),
            (
                "blk.0.ffn_up_exps.bias",
                &f32s(up_bias.clone(), &[n, inter]),
            ),
            (
                "blk.0.ffn_down_exps.bias",
                &f32s(down_bias.clone(), &[n, hidden]),
            ),
        ]);
        let moe = load_moe_ffn(
            &ct,
            &mut reader,
            "blk.0",
            &placed_on(Device::Cpu, 0),
            0,
            k,
            MoeRoutingConfig::default(),
            Activation::SwigluOai,
        )
        .unwrap();
        assert!(moe.router_bias.is_some() && moe.expert_biases.is_some());
        assert!(moe.stacked.is_none() && moe.experts_could_stack_on_a_card());

        let deq = |w: &QMatMul| -> Vec<Vec<f32>> {
            w.quantized_weight()
                .unwrap()
                .dequantize(&Device::Cpu)
                .unwrap()
                .to_vec2()
                .unwrap()
        };
        let experts: Vec<[Vec<Vec<f32>>; 3]> = moe
            .experts
            .iter()
            .map(|e| [deq(&e.gate), deq(&e.up), deq(&e.down)])
            .collect();
        let router: Vec<Vec<f32>> = moe.gate.to_vec2().unwrap();
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        // llama.cpp's sum for one token: top-k of the biased logits, softmax
        // over those k, each expert's biased products.
        let reference = |x: &[f32]| -> Vec<f32> {
            let logits: Vec<f32> = (0..n)
                .map(|e| dot(&router[e], x) + router_bias[e])
                .collect();
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
            let picks = &order[..k];
            let top = logits[picks[0]];
            let exps: Vec<f32> = picks.iter().map(|&e| (logits[e] - top).exp()).collect();
            let total: f32 = exps.iter().sum();
            let mut out = vec![0f32; hidden];
            for (&e, ex) in picks.iter().zip(&exps) {
                let [wg, wu, wd] = &experts[e];
                let g: Vec<f32> = (0..inter)
                    .map(|j| dot(&wg[j], x) + gate_bias[e * inter + j])
                    .collect();
                let u: Vec<f32> = (0..inter)
                    .map(|j| dot(&wu[j], x) + up_bias[e * inter + j])
                    .collect();
                let mut a = vec![0f32; inter];
                crate::inference::fast_math::swiglu_oai_mul_into(&g, &u, &mut a);
                for (c, o) in out.iter_mut().enumerate() {
                    *o += ex / total * (dot(&wd[c], &a) + down_bias[e * hidden + c]);
                }
            }
            out
        };
        let largest = |v: &[f32]| v.iter().fold(0f32, |m, x| m.max(x.abs()));
        for tokens in [1usize, 5, 40] {
            let xs = hashed(tokens * hidden, 5);
            let x = Tensor::from_vec(xs.clone(), (1, tokens, hidden), &Device::Cpu).unwrap();
            let got: Vec<f32> = moe
                .forward(&x)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            let want: Vec<f32> = xs.chunks(hidden).flat_map(&reference).collect();
            let off: Vec<f32> = got.iter().zip(&want).map(|(g, w)| g - w).collect();
            let gap = largest(&off) / largest(&want);
            assert!(
                gap < 2e-2,
                "{tokens} tokens: {gap} of the largest output off llama.cpp's sum"
            );

            let x_flat = x.reshape((tokens, hidden)).unwrap();
            let batches = moe.route(&x_flat).unwrap();
            let region = moe
                .experts_in_one_region(&x_flat, &batches, tokens, hidden)
                .unwrap();
            let one_by_one = moe
                .experts_one_at_a_time(&x_flat, &batches, tokens, hidden)
                .unwrap();
            assert_eq!(
                region.to_vec2::<f32>().unwrap(),
                one_by_one.to_vec2::<f32>().unwrap(),
                "{tokens} tokens: the one-region path parts from one expert at a time"
            );
        }
    }
}

#[cfg(test)]
mod read_as_one_tests {
    use super::{gate_and_up, q_k_v, read_as_one, TensorsInTurn};
    use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
    use candle_core::{Device, Tensor};
    use std::io::Read;

    /// `tensors` as a GGUF, written and parsed in memory.
    fn written(tensors: &[(&str, &QTensor)]) -> (gguf_file::Content, std::io::Cursor<Vec<u8>>) {
        let mut buf = std::io::Cursor::new(Vec::new());
        gguf_file::write(&mut buf, &[], tensors).unwrap();
        buf.set_position(0);
        let ct = gguf_file::Content::read(&mut buf).unwrap();
        (ct, buf)
    }

    /// A `[rows, 256]` Q4_K weight (a k-quant row is 256 wide).
    fn q4k(rows: usize, seed: f32) -> QTensor {
        let v: Vec<f32> = (0..rows * 256)
            .map(|i| ((i as f32 * seed).sin()) * 0.5)
            .collect();
        let t = Tensor::from_vec(v, (rows, 256), &Device::Cpu).unwrap();
        QTensor::quantize(&t, GgmlDType::Q4K).unwrap()
    }

    /// Each span is read from its own offset, in turn, whatever the size of
    /// the reads that take it — an empty span included — and then nothing.
    #[test]
    fn tensors_in_turn_reads_each_span_from_its_own_offset() {
        let file: Vec<u8> = (0..100u8).collect();
        let spans = vec![(10, 5), (50, 3), (0, 0), (90, 4)];
        let want: Vec<u8> = [10..15, 50..53, 90..94].into_iter().flatten().collect();
        for chunk in [1, 2, 3, 64] {
            let mut cursor = std::io::Cursor::new(file.clone());
            let mut spans_read = TensorsInTurn {
                reader: &mut cursor,
                spans: spans.clone(),
                next: 0,
                left: 0,
            };
            let mut got = Vec::new();
            let mut buf = vec![0u8; chunk];
            loop {
                let n = spans_read.read(&mut buf).unwrap();
                if n == 0 {
                    break;
                }
                got.extend_from_slice(&buf[..n]);
            }
            assert_eq!(got, want, "read {chunk} bytes at a time");
        }
    }

    /// On the processor too the gate and up are read as the ONE weight the join
    /// made of them, and multiply as it does — apart where the processor keeps
    /// them apart; a file without a gate gives its up alone.
    #[test]
    fn on_the_processor_the_pair_is_read_as_the_one_weight_the_join_made() {
        let (gate, up) = (q4k(8, 0.013), q4k(12, 0.029));
        let (ct, mut reader) = written(&[
            ("blk.0.ffn_gate.weight", &gate),
            ("blk.0.ffn_up.weight", &up),
        ]);
        let dev = Device::Cpu;
        let names = ["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"];
        assert!(read_as_one(&ct, &mut reader, &names, &dev, false)
            .unwrap()
            .is_none());
        let (g, u) = gate_and_up(&ct, &mut reader, "blk.0", &dev).unwrap();
        let g = g.expect("the file names a gate");
        assert!(g.one_weight_with(&u));
        assert_eq!(
            (g.out_features().unwrap(), u.out_features().unwrap()),
            (8, 12)
        );
        use crate::inference::layers::QMatMul;
        let mut apart = |name: &str| {
            let t = ct.tensor(&mut reader, name, &dev).unwrap();
            QMatMul::from_qtensor(t).unwrap()
        };
        let (ga, ua) = (apart(names[0]), apart(names[1]));
        let joined = QMatMul::joined(&[&ga, &ua]).unwrap().expect("alike");
        let x: Vec<f32> = (0..3 * 256).map(|i| ((i as f32) * 0.07).cos()).collect();
        let x = Tensor::from_vec(x, (3, 256), &dev).unwrap();
        let out = |w: &QMatMul| w.forward(&x).unwrap().to_vec2::<f32>().unwrap();
        assert_eq!(out(&g), out(&joined[0]));
        assert_eq!(out(&u), out(&joined[1]));

        let (ct, mut reader) = written(&[("blk.0.ffn_up.weight", &up)]);
        let (g, u) = gate_and_up(&ct, &mut reader, "blk.0", &dev).unwrap();
        assert!(g.is_none());
        assert_eq!(u.out_features().unwrap(), 12);
    }

    /// Q, K and V: all three, Q alone where the layer reads another's cache,
    /// and K standing for V where the file has no V.
    #[test]
    fn q_k_v_gives_each_layer_shape_its_projections() {
        let (q, k, v) = (q4k(16, 0.011), q4k(8, 0.023), q4k(8, 0.031));
        let (ct, mut reader) = written(&[
            ("blk.0.attn_q.weight", &q),
            ("blk.0.attn_k.weight", &k),
            ("blk.0.attn_v.weight", &v),
        ]);
        let dev = Device::Cpu;
        let rows = |w: &Option<crate::inference::layers::QMatMul>| {
            w.as_ref().map(|w| w.out_features().unwrap())
        };
        let (wq, wk, wv) = q_k_v(&ct, &mut reader, "blk.0", &dev, false, false).unwrap();
        assert_eq!(
            (wq.out_features().unwrap(), rows(&wk), rows(&wv)),
            (16, Some(8), Some(8))
        );
        assert!(wq.one_weight_with(wk.as_ref().unwrap()));
        let (wq, wk, wv) = q_k_v(&ct, &mut reader, "blk.0", &dev, true, false).unwrap();
        assert_eq!(
            (wq.out_features().unwrap(), rows(&wk), rows(&wv)),
            (16, None, None)
        );
        let (ct, mut reader) = written(&[("blk.0.attn_q.weight", &q), ("blk.0.attn_k.weight", &k)]);
        let (_, wk, wv) = q_k_v(&ct, &mut reader, "blk.0", &dev, false, true).unwrap();
        assert_eq!((rows(&wk), rows(&wv)), (Some(8), Some(8)));
    }

    /// On a card the gate and up, and Q, K and V, are read from the file into
    /// ONE weight each (#367 (d)) and multiply exactly as the parts the loader
    /// used to read apart and join on the card: the same bytes, side by side,
    /// through the same kernel.
    ///
    /// ⚠ Needs a card: `cargo test --features candle-cuda --lib read_as_one
    /// -- --nocapture`, and no SKIPPED line.
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn on_a_card_the_pair_is_read_as_the_one_weight_the_join_made() {
        // The card as a worker opens it (`load_device`, the one place: its pool
        // keeps what it frees, #146), right after taking it to itself.
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let dev = super::load_device(false);
        if !dev.is_cuda() {
            eprintln!("SKIPPED gate|up read as one: no CUDA device");
            return;
        }
        let (gate, up) = (q4k(64, 0.013), q4k(96, 0.029));
        let (ct, mut reader) = written(&[
            ("blk.0.ffn_gate.weight", &gate),
            ("blk.0.ffn_up.weight", &up),
        ]);
        let (g, u) = gate_and_up(&ct, &mut reader, "blk.0", &dev).unwrap();
        let g = g.expect("the file names a gate");
        assert!(g.one_weight_with(&u), "read as one weight on the card");

        use crate::inference::layers::QMatMul;
        let mut apart = |name: &str| {
            let t = ct.tensor(&mut reader, name, &dev).unwrap();
            QMatMul::from_qtensor(t).unwrap()
        };
        let (ga, ua) = (apart("blk.0.ffn_gate.weight"), apart("blk.0.ffn_up.weight"));
        let joined = QMatMul::joined(&[&ga, &ua])
            .unwrap()
            .expect("the card joins them");

        // Q|K|V the same way, the three through one weight.
        let (q, k, v) = (q4k(64, 0.011), q4k(32, 0.023), q4k(32, 0.031));
        let (qct, mut qreader) = written(&[
            ("blk.0.attn_q.weight", &q),
            ("blk.0.attn_k.weight", &k),
            ("blk.0.attn_v.weight", &v),
        ]);
        let (wq, wk, wv) = q_k_v(&qct, &mut qreader, "blk.0", &dev, false, false).unwrap();
        let (wk, wv) = (wk.unwrap(), wv.unwrap());
        assert!(wq.one_weight_with(&wk) && wk.one_weight_with(&wv));
        let mut qapart = |name: &str| {
            let t = qct.tensor(&mut qreader, name, &dev).unwrap();
            QMatMul::from_qtensor(t).unwrap()
        };
        let qa = [
            qapart("blk.0.attn_q.weight"),
            qapart("blk.0.attn_k.weight"),
            qapart("blk.0.attn_v.weight"),
        ];
        let qjoined = QMatMul::joined(&[&qa[0], &qa[1], &qa[2]])
            .unwrap()
            .expect("the card joins them");

        for rows in [1, 4, 16] {
            let x: Vec<f32> = (0..rows * 256).map(|i| ((i as f32) * 0.07).cos()).collect();
            let x = Tensor::from_vec(x, (rows, 256), &dev).unwrap();
            let pairs = [
                (&g, &joined[0]),
                (&u, &joined[1]),
                (&wq, &qjoined[0]),
                (&wk, &qjoined[1]),
                (&wv, &qjoined[2]),
            ];
            for (read, made) in pairs {
                let diff = (read.forward(&x).unwrap() - made.forward(&x).unwrap())
                    .unwrap()
                    .abs()
                    .unwrap()
                    .max_all()
                    .unwrap()
                    .to_scalar::<f32>()
                    .unwrap();
                assert_eq!(diff, 0.0, "{rows} rows");
            }
        }
    }
}

#[cfg(test)]
mod suppressed_token_tests {
    use super::{suppressed_logits_row, suppressed_token_ids};
    use candle_core::quantized::gguf_file::Value;
    use candle_core::Device;
    use std::collections::HashMap;

    /// The ids are read as llama.cpp writes them (an `i32` array; Gemma 4 12B:
    /// 258883 `<audio|>`, 258882 `<image|>`), and an id naming no logit — past
    /// the head, or negative — is dropped rather than indexing out of the row.
    #[test]
    fn a_files_suppressed_tokens_become_one_row_of_the_heads_width() {
        let key = "tokenizer.ggml.suppress_tokens".to_string();
        let mut md = HashMap::new();
        assert!(suppressed_token_ids(&md, 10).is_empty());
        md.insert(
            key,
            Value::Array(vec![
                Value::I32(7),
                Value::I32(2),
                Value::I32(-1),
                Value::I32(10),
                Value::U32(4),
            ]),
        );
        assert_eq!(suppressed_token_ids(&md, 10), vec![7, 2, 4]);

        let row = suppressed_logits_row(&md, 0..0, 10, &Device::Cpu)
            .unwrap()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let low = super::super::executor::SUPPRESSED_LOGIT;
        assert_eq!(row, [0., 0., low, 0., low, 0., 0., low, 0., 0.]);
        let none = HashMap::new();
        assert!(suppressed_logits_row(&none, 0..0, 10, &Device::Cpu)
            .unwrap()
            .is_none());
        // A head padded past its vocabulary: its last rows name no token.
        let row = suppressed_logits_row(&none, 8..10, 10, &Device::Cpu)
            .unwrap()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(row, [0., 0., 0., 0., 0., 0., 0., 0., low, low]);
    }
}

#[cfg(test)]
mod weight_read_tests {
    use candle_core::quantized::{ggml_file, gguf_file, GgmlDType, QTensor};
    use candle_core::{Device, Tensor};
    use std::io::{Read, Seek, SeekFrom};

    /// A weight of `rows × 512` in `dtype`, values in a pattern no two
    /// neighbouring blocks share.
    fn weight(rows: usize, dtype: GgmlDType) -> QTensor {
        let cols = 512;
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 7919) % 1009) as f32 * 0.002 - 1.0)
            .collect();
        let dense = Tensor::from_vec(data, (rows, cols), &Device::Cpu).unwrap();
        QTensor::quantize(&dense, dtype).unwrap()
    }

    /// #424 step 3: a weight is read straight into its storage (the processor) or
    /// through one reused staging buffer a chunk at a time (a card), never a
    /// buffer of its whole size first — and the bytes it holds are the old read's
    /// (`ggml_file::qtensor_from_ggml` handed the whole buffer), for every type
    /// here and a weight larger than one staging chunk (16 MiB).
    fn every_weight_holds_the_bytes_the_old_read_gave(device: &Device) {
        let weights = [
            ("f32", weight(3, GgmlDType::F32)),
            ("f16", weight(5, GgmlDType::F16)),
            ("q4k", weight(64, GgmlDType::Q4K)),
            ("q6k", weight(48, GgmlDType::Q6K)),
            ("q8_0", weight(40, GgmlDType::Q8_0)),
            // 34,000 × 512 Q8_0 = 18.5 MB: two chunks, the second short.
            ("q8_0.large", weight(34_000, GgmlDType::Q8_0)),
        ];
        let named: Vec<(&str, &QTensor)> = weights.iter().map(|(n, t)| (*n, t)).collect();
        let mut file = std::io::Cursor::new(Vec::new());
        gguf_file::write(&mut file, &[], &named).unwrap();
        file.set_position(0);
        let ct = gguf_file::Content::read(&mut file).unwrap();

        for (name, _) in &weights {
            let read = ct.tensor(&mut file, name, device).unwrap();

            let info = &ct.tensor_infos[*name];
            let mut raw = vec![0u8; crate::inference::split::tensor_byte_size(info) as usize];
            file.seek(SeekFrom::Start(ct.tensor_data_offset + info.offset))
                .unwrap();
            file.read_exact(&mut raw).unwrap();
            let old = ggml_file::qtensor_from_ggml(
                info.ggml_dtype,
                &raw,
                info.shape.dims().to_vec(),
                device,
            )
            .unwrap();

            assert_eq!(read.dtype(), old.dtype(), "{name}");
            assert_eq!(read.shape(), old.shape(), "{name}");
            assert_eq!(read.device().is_cuda(), device.is_cuda(), "{name}: device");
            assert!(
                read.data().unwrap() == old.data().unwrap(),
                "{name}: the weight's bytes differ from the old read's"
            );
        }
    }

    #[test]
    fn a_weight_read_into_its_storage_holds_the_old_reads_bytes() {
        every_weight_holds_the_bytes_the_old_read_gave(&Device::Cpu);
    }

    /// The card's read: chunked through the staging buffer, on the card a load
    /// picks (`load_device`, which keeps the pool's freed memory, #146). Returns
    /// without a card.
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn a_weight_read_onto_the_card_holds_the_old_reads_bytes() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let device = super::load_device(false);
        if !device.is_cuda() {
            return;
        }
        every_weight_holds_the_bytes_the_old_read_gave(&device);
    }

    /// #424 (3b): inside a load's pinned scope the card's read alternates two
    /// page-locked chunks, each refilled only once its last copy is done. Twice
    /// over, so each chunk is refilled many times (and the 18.5 MB weight spans
    /// both); the counter proves the pinned path ran, not the pageable one.
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn a_weight_read_through_the_pinned_pair_holds_the_old_reads_bytes() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let device = super::load_device(false);
        if !device.is_cuda() {
            return;
        }
        let before = candle_core::quantized::pinned_load_chunks();
        candle_core::quantized::with_pinned_load_staging(|| {
            every_weight_holds_the_bytes_the_old_read_gave(&device);
            every_weight_holds_the_bytes_the_old_read_gave(&device);
        });
        // 2 × (five one-chunk weights + the two-chunk one) = 14.
        assert!(
            candle_core::quantized::pinned_load_chunks() - before >= 14,
            "the reads went through the pageable staging, not the pinned pair"
        );
    }
}

/// The repacked processor kernels this loader opts into (`repack_processor_weights_here`,
/// FUTURE_WORK #559), run where `cargo test` runs — CI's macOS job on Apple Silicon included,
/// the one place the NEON kernels meet real hardware before a release; the vendored crate's own
/// tests are run on this machine only (x86, and ARM under QEMU). Built from `Repacked::new`,
/// never the process-wide switch (`MAY_REPACK`'s note).
/// Prior art: llama.cpp's `tests/test-backend-ops.cpp` runs each op on a backend and compares
/// it against the CPU backend on the machine running the test; this compares the repacked
/// kernels against the plain ones the same way.
#[cfg(test)]
mod repacked_kernel_tests {
    use candle_core::quantized::grid_quants::BlockPtq1_0;
    use candle_core::quantized::k_quants::{
        matmul, BlockQ2K, BlockQ3K, BlockQ4K, BlockQ5K, BlockQ6K, BlockQ8_0, GgmlType,
    };
    use candle_core::quantized::repack::{
        Kind, KindPtq, KindQ2K, KindQ3K, KindQ4K, KindQ5K, KindQ6K, KindQ80, Repacked,
    };
    use candle_core::quantized::QuantizedType;

    fn xorshift(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    fn uniform(seed: u64) -> impl FnMut() -> f32 {
        let mut r = xorshift(seed);
        move || ((r() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
    }

    fn weight<T: GgmlType>(rows: usize, k: usize, seed: u64) -> Vec<T> {
        let mut r = uniform(seed);
        let f: Vec<f32> = (0..rows * k).map(|_| r() * 0.05).collect();
        let mut q = vec![T::zeros(); rows * k / T::BLCK_SIZE];
        for (o, i) in q.chunks_mut(k / T::BLCK_SIZE).zip(f.chunks(k)) {
            T::from_float(i, o);
        }
        q
    }

    /// Blocks of random bytes — every 6- or 8-bit scale, every quant — with the f16 scales
    /// at `scale_at` overwritten by small positive values, so no product overflows.
    fn random_blocks<T: GgmlType>(n: usize, seed: u64, scale_at: &[usize]) -> Vec<T> {
        let mut r = xorshift(seed);
        let size = std::mem::size_of::<T>();
        (0..n)
            .map(|_| {
                let mut b: Vec<u8> = (0..size).map(|_| (r() >> 32) as u8).collect();
                for &at in scale_at {
                    let jitter = ((r() >> 32) as u8) as f32 / 64.0;
                    let d = half::f16::from_f32(1e-3 * (1.0 + jitter)).to_le_bytes();
                    b[at..at + 2].copy_from_slice(&d);
                }
                // SAFETY: BlockQ4K, BlockQ5K, BlockQ6K, BlockQ2K, BlockQ3K, BlockQ8_0 and BlockPtq1_0 are repr(C) u8 or i8
                // arrays and f16s with no padding, so every bit pattern of `size` bytes is a valid block.
                unsafe { std::ptr::read_unaligned(b.as_ptr() as *const T) }
            })
            .collect()
    }

    /// Close to the plain product at every width, and one row alone gives the same bits
    /// as that row inside any wider product — what a speculative check relies on.
    fn same_bits_at_every_width<K: Kind>(q: &[K::Plain], n: usize, k: usize) {
        let r = Repacked::<K>::new(n, k / K::Plain::BLCK_SIZE, q);
        let mut rnd = uniform(3);
        for m in [1usize, 2, 3, 5, 8, 9, 17] {
            let lhs: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
            let mut plain = vec![0f32; m * n];
            matmul((m, k, n), &lhs, q, &mut plain).unwrap();
            let mut got = vec![0f32; m * n];
            r.matmul_t((m, k, n), &lhs, &mut got).unwrap();
            let scale = plain.iter().fold(0f32, |a, v| a.max(v.abs()));
            for (a, b) in plain.iter().zip(&got) {
                assert!(
                    (a - b).abs() <= 1e-5 * scale,
                    "{:?} m={m}: plain {a}, repacked {b}",
                    K::DTYPE
                );
            }
            for row in 0..m {
                let mut one = vec![0f32; n];
                r.matmul_t((1, k, n), &lhs[row * k..(row + 1) * k], &mut one)
                    .unwrap();
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    bits(&one),
                    bits(&got[row * n..(row + 1) * n]),
                    "{:?} m={m} row {row}",
                    K::DTYPE
                );
            }
        }
    }

    #[test]
    fn a_repacked_product_matches_the_plain_one_and_is_the_same_bits_at_every_width() {
        let k = 1024;
        for n in [24usize, 28] {
            same_bits_at_every_width::<KindQ4K>(&weight::<BlockQ4K>(n, k, 11), n, k);
            same_bits_at_every_width::<KindQ6K>(&weight::<BlockQ6K>(n, k, 11), n, k);
            same_bits_at_every_width::<KindQ2K>(&weight::<BlockQ2K>(n, k, 11), n, k);
            same_bits_at_every_width::<KindQ3K>(&weight::<BlockQ3K>(n, k, 11), n, k);
            same_bits_at_every_width::<KindQ80>(&weight::<BlockQ8_0>(n, k, 11), n, k);
            same_bits_at_every_width::<KindQ5K>(&weight::<BlockQ5K>(n, k, 11), n, k);
            same_bits_at_every_width::<KindPtq>(&weight::<BlockPtq1_0>(n, k, 11), n, k);
        }
        // BlockQ4K: d at byte 0, dmin at 2; BlockQ6K: d at 208; BlockQ2K: d at 80, dmin at 82;
        // BlockQ3K: d at 108; BlockQ8_0: d at 0 (its quants every i8, -128 included); BlockQ5K:
        // d at 0, dmin at 2; BlockPtq1_0: d at 26.
        same_bits_at_every_width::<KindQ4K>(&random_blocks::<BlockQ4K>(24 * 4, 12, &[0, 2]), 24, k);
        same_bits_at_every_width::<KindQ6K>(&random_blocks::<BlockQ6K>(24 * 4, 12, &[208]), 24, k);
        same_bits_at_every_width::<KindQ2K>(
            &random_blocks::<BlockQ2K>(24 * 4, 12, &[80, 82]),
            24,
            k,
        );
        same_bits_at_every_width::<KindQ3K>(&random_blocks::<BlockQ3K>(24 * 4, 12, &[108]), 24, k);
        same_bits_at_every_width::<KindQ80>(&random_blocks::<BlockQ8_0>(24 * 32, 12, &[0]), 24, k);
        same_bits_at_every_width::<KindQ5K>(&random_blocks::<BlockQ5K>(24 * 4, 12, &[0, 2]), 24, k);
        same_bits_at_every_width::<KindPtq>(
            &random_blocks::<BlockPtq1_0>(24 * 8, 12, &[26]),
            24,
            k,
        );
    }

    /// A Q8_0 product, and a PTQ1_0 one, is its scalar arithmetic bit for bit — the integer sums
    /// are exact and the scales are one multiply and one fused multiply-add a block in every
    /// kernel — so the AVX2 and ARM kernels give the same bits as each other.
    #[test]
    fn a_repacked_q8_0_or_ptq1_0_product_is_its_scalar_arithmetic_bit_for_bit() {
        scalar_bit_for_bit::<KindQ80>(0);
        scalar_bit_for_bit::<KindPtq>(26);
    }

    fn scalar_bit_for_bit<K: Kind>(scale_at: usize) {
        use candle_core::quantized::repack::repack_rows;
        let (k, n) = (1024, 24);
        let kb = k / K::Plain::BLCK_SIZE;
        for q in [
            weight::<K::Plain>(n, k, 11),
            random_blocks::<K::Plain>(n * kb, 12, &[scale_at]),
        ] {
            let r = Repacked::<K>::new(n, kb, &q);
            let packed = repack_rows::<K>(n, kb, &q);
            let mut rnd = uniform(4);
            let lhs: Vec<f32> = (0..k).map(|_| rnd()).collect();
            let mut got = vec![0f32; n];
            r.matmul_t((1, k, n), &lhs, &mut got).unwrap();
            let mut ys = vec![K::Act::zeros(); kb];
            K::Act::from_float(&lhs, &mut ys);
            for g in 0..n / 4 {
                let mut out = [[0f32; 4]; 1];
                let no_sums: &[[f32; 8]] = &[];
                K::dot_scalar::<1>(&packed[g * kb..(g + 1) * kb], [&ys], [no_sums], &mut out);
                for (kk, v) in out[0].iter().enumerate() {
                    assert_eq!(v.to_bits(), got[4 * g + kk].to_bits(), "row {}", 4 * g + kk);
                }
            }
        }
    }

    /// `matmul_rows` (a check's few columns of the head) is `matmul_t` read column-major.
    fn rows_column_major<K: Kind>() {
        let (k, n, m) = (512, 16, 11);
        let q = weight::<K::Plain>(n, k, 5);
        let r = Repacked::<K>::new(n, k / K::Plain::BLCK_SIZE, &q);
        let mut rnd = uniform(9);
        let lhs: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
        let mut want = vec![0f32; m * n];
        r.matmul_t((m, k, n), &lhs, &mut want).unwrap();
        let qrows = r.quantize_rows(&lhs, k);
        let (first, width, rows) = (4usize, 8usize, 2..9usize);
        let mut dst = vec![0f32; width * rows.len()];
        r.matmul_rows(k, qrows.as_any(), rows.clone(), first, &mut dst)
            .unwrap();
        for j in 0..width {
            for (i, row) in rows.clone().enumerate() {
                assert_eq!(
                    dst[j * rows.len() + i].to_bits(),
                    want[row * n + first + j].to_bits()
                );
            }
        }
    }

    /// A repacked weight hands back the file's bytes and values exactly, and parts joined group
    /// by group (`QTensor::rows_joined`, the gate|up join) are the plain parts' rows one after
    /// another — the vendored module's own tests are not run by this workspace.
    fn gives_back_and_joins<K: Kind>(scale_at: &[usize]) {
        fn bytes_of<T>(b: &[T]) -> Vec<u8> {
            // SAFETY: a `Kind`'s plain block is repr(C) u8 arrays and f16s with no padding.
            unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u8, std::mem::size_of_val(b)) }
                .to_vec()
        }
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let kb = 512 / K::Plain::BLCK_SIZE;
        let mut plains = vec![weight::<K::Plain>(12, 512, 7)];
        // PTQ1_0 has several bytes for the same five values: its own come back.
        if K::DTYPE != candle_core::quantized::GgmlDType::Ptq1_0 {
            plains.push(random_blocks::<K::Plain>(12 * kb, 8, scale_at));
        }
        for q in plains {
            let r = Repacked::<K>::new(12, kb, &q);
            assert_eq!(
                r.bytes().as_ref(),
                bytes_of(&q).as_slice(),
                "{:?}",
                K::DTYPE
            );
            let candle_core::CpuStorage::F32(d) = r.dequantize(12 * 512).unwrap() else {
                panic!("a repacked weight dequantizes to f32")
            };
            let mut want = vec![0f32; 12 * 512];
            K::Plain::to_float(&q, &mut want);
            assert_eq!(bits(&d), bits(&want), "{:?}", K::DTYPE);
        }
        let (a, b) = (
            weight::<K::Plain>(8, 512, 21),
            weight::<K::Plain>(12, 512, 22),
        );
        let (ra, rb) = (
            Repacked::<K>::new(8, kb, &a),
            Repacked::<K>::new(12, kb, &b),
        );
        let joined = Repacked::joined(&[&ra, &rb]).unwrap();
        let plain: Vec<K::Plain> = a.iter().chain(&b).cloned().collect();
        assert_eq!(
            joined.bytes().as_ref(),
            bytes_of(&plain).as_slice(),
            "{:?}",
            K::DTYPE
        );
    }

    #[test]
    fn a_repacked_q2k_q3k_q5k_q8_0_or_ptq1_0_weight_gives_back_its_bytes_and_joins_as_its_rows_do()
    {
        gives_back_and_joins::<KindQ2K>(&[80, 82]);
        gives_back_and_joins::<KindQ3K>(&[108]);
        gives_back_and_joins::<KindQ80>(&[0]);
        gives_back_and_joins::<KindQ5K>(&[0, 2]);
        gives_back_and_joins::<KindPtq>(&[]);
    }

    /// Two bits a ternary weight take more than the file's base 3, and the one
    /// price of a weight in memory says so, where this build repacks it.
    #[test]
    fn a_weight_that_grows_in_memory_is_priced_as_it_is_held() {
        use candle_core::quantized::{repack::bytes_held, GgmlDType};
        let (rows, kb) = (12usize, 4usize);
        let q = weight::<BlockPtq1_0>(rows, 128 * kb, 7);
        let held = Repacked::<KindPtq>::new(rows, kb, &q).storage_size_in_bytes() as u64;
        let file = std::mem::size_of_val(q.as_slice()) as u64;
        assert!(held > file);
        let priced = if KindPtq::PAYS_HERE { held } else { file };
        assert_eq!(bytes_held(GgmlDType::Ptq1_0, file), priced);
        assert_eq!(bytes_held(GgmlDType::Q4K, 144), 144);
        assert_eq!(bytes_held(GgmlDType::F16, 3), 3);
    }

    #[test]
    fn the_repack_switch_reads_each_kind_it_names() {
        use super::RepackKinds;
        use candle_core::quantized::repack;
        // The kinds a setting leaves on, by token.
        let on = |set: &str| -> Vec<&str> {
            let read = RepackKinds::read(set);
            assert_eq!(
                read.on.len(),
                repack::KINDS.len(),
                "{set:?}: every kind is read"
            );
            read.on
                .iter()
                .filter(|(_, on)| *on)
                .map(|(d, _)| repack::kind_token(*d).unwrap())
                .collect()
        };
        let every = ["q4k", "q6k", "q2k", "q3k", "q5k", "q80", "ptq"];
        for all in ["", "1", "all"] {
            assert_eq!(on(all), every, "{all:?}");
            assert!(RepackKinds::read(all).any, "{all:?}");
        }
        for none in ["0", " 0", "0,no-q2k"] {
            assert!(!RepackKinds::read(none).any, "{none:?}");
        }
        assert_eq!(on("q4k"), ["q4k"]);
        assert_eq!(on("q4k "), ["q4k"]);
        for (i, kind) in every.iter().enumerate() {
            let mut rest = every.to_vec();
            rest.remove(i);
            assert_eq!(on(&format!("no-{kind}")), rest, "no-{kind}");
        }
        assert_eq!(on("no-q2k, no-q3k"), ["q4k", "q6k", "q5k", "q80", "ptq"]);
    }

    /// Every kind in the one list (`repack::KINDS`, what `for_products` and `joined` dispatch
    /// on) is a distinct file type with a name the switch can be given.
    #[test]
    fn each_repacked_kind_is_listed_once_under_its_own_type() {
        use candle_core::quantized::repack;
        for (i, d) in repack::KINDS.iter().enumerate() {
            assert!(!repack::KINDS[..i].contains(d), "{d:?} listed twice");
            assert!(repack::kind_token(*d).is_some(), "{d:?} has no token");
        }
        assert_eq!(
            repack::kind_token(candle_core::quantized::GgmlDType::F32),
            None
        );
    }

    #[test]
    fn repacked_matmul_rows_is_matmul_t_column_major() {
        rows_column_major::<KindQ4K>();
        rows_column_major::<KindQ6K>();
        rows_column_major::<KindQ2K>();
        rows_column_major::<KindQ3K>();
        rows_column_major::<KindQ80>();
        rows_column_major::<KindQ5K>();
        rows_column_major::<KindPtq>();
    }

    /// The Mac download is built for `aarch64-apple-darwin`, whose default target has
    /// `dotprod`: without it the NEON kernels are not compiled and nothing is repacked
    /// (`repack::KERNEL`), and the release's processor speed-up would silently miss the Mac.
    /// Checked as the tests compile (a constant: clippy refuses it as a test's `assert!`).
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    const _: () = assert!(
        candle_core::quantized::repack::KERNEL,
        "this Apple Silicon build has no repacked processor kernels (dotprod off?)"
    );
}
