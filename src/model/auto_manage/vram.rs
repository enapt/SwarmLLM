use crate::daemon::SharedState;

/// Estimate VRAM required to run a model based on size and quantization.
///
/// Rule of thumb for quantized GGUF models:
/// - The model weights need ~model_size_bytes of VRAM (already quantized)
/// - KV cache overhead adds ~10-20% on top depending on context length
/// - We use 1.15x multiplier as a conservative estimate
///
/// **A mixture-of-experts model is charged for EVERY expert.** Every expert is
/// resident: nothing here pages experts in and out, and neither llama.cpp (its
/// `--n-cpu-moe` moves experts to system memory, it does not drop them) nor vLLM
/// does. A discount for "only the active experts" (`estimate_model_vram_mb_arch`,
/// removed 2026-09-25) priced Qwen3-30B-A3B at ~44% of what it takes, so
/// auto-manage chose models the loader's own admission then refused.
///
/// **Priced on what a CARD holds** (#297): the file less what the loader keeps in
/// the machine's memory whatever device runs it ([`card_weight_bytes`]). Gemma 4
/// E2B/E4B's per-layer token table is 1.8 GB of the E2B's 3.3 at Q4_K_M; charged
/// to the card, the wishlist told a 4 GB card the E2B would not fit (~3,780 MB
/// against the loader's 1,859) and the quant pick pointed it at a lower quant.
pub fn estimate_model_vram_mb(manifest: &crate::types::ModelManifest) -> u64 {
    estimate_card_vram_mb(held_in_memory(manifest, card_weight_bytes(manifest)))
}

/// What `bytes` of `manifest`'s weights take once loaded here: as many, but for
/// a format a processor keeps in a larger layout than the file's
/// (`repack::bytes_held`: a ternary model on an ARM processor, a fifth more).
/// The 15% below would not cover it, and a Mac would be offered a model its
/// loader then refuses.
fn held_in_memory(manifest: &crate::types::ModelManifest, bytes: u64) -> u64 {
    use candle_core::quantized::{repack::bytes_held, GgmlDType};
    match super::quant::parse_quant_from_manifest(manifest) {
        crate::types::Quantization::PTQ1_0 => bytes_held(GgmlDType::Ptq1_0, bytes),
        _ => bytes,
    }
}

/// The file-size rule for `card_bytes` a card holds: quantized weights are
/// already compressed, so ~the bytes plus ~15% for the caches. Callers with a
/// manifest go through [`estimate_model_vram_mb`].
pub(crate) fn estimate_card_vram_mb(card_bytes: u64) -> u64 {
    (card_bytes as f64 * 1.15 / (1024.0 * 1024.0)) as u64
}

/// The bytes of `manifest`'s model a card holds: the file less the tensors the
/// loader keeps in the machine's memory on every device (`split::host_resident`,
/// the one list the loader and `GgufTensorMeta::host_resident_bytes` read), read
/// from the manifest's own tensor table — so a model nobody here holds is priced
/// the same way. A manifest without a table (a derived one not yet rebuilt)
/// prices the whole file, as before.
pub fn card_weight_bytes(manifest: &crate::types::ModelManifest) -> u64 {
    let host_resident = manifest
        .shards
        .iter()
        .flat_map(|shard| shard.tensors.iter())
        .filter(|tensor| crate::inference::split::host_resident(&tensor.name))
        .fold(0u64, |sum, tensor| sum.saturating_add(tensor.size));
    manifest.total_size_bytes.saturating_sub(host_resident)
}

/// The pieces a worker's GPU footprint is actually made of.
///
/// [`estimate_model_vram_mb`] is `file_size * 1.15`, a flat 15% for "KV cache
/// overhead" with no term for vocabulary, context length, layer count or
/// KV-head geometry. Measured against real steady-state loads on an RTX 3070 it
/// is **56% low on phi-3.5-mini-q4**, which is fine for the prune scoring it was
/// written for and
/// useless as an admission decision: a gate fed those numbers admits models
/// that cannot fit and the worker dies with `CUDA_ERROR_OUT_OF_MEMORY` anyway.
///
/// The dominant missing term is the **dequantized embedding table**, on any
/// worker that still materialises one. `Embedding::new` takes a dense tensor, so
/// a 128k-vocabulary model carries `128256 * 2048 * 2 = 501 MB` that no
/// file-size multiple can see — a large fraction of the entire quantized
/// checkpoint for a 1B model, and on Gemma 2's 256k vocabulary larger than the
/// checkpoint outright. It is resident at
/// `inference::split::loader::EMBEDDING_DTYPE`; the two MUST agree, and
/// `EMBEDDING_TABLE_BYTES_PER_ELEMENT` below is the copy of that fact used here.
///
/// Since 2026-08-18 neither device materialises it: both keep the quantized
/// table and read rows as they are looked up
/// (`inference::split::token_embedding`), so the term is absent from both
/// estimators whenever `embedding_gatherable` holds. It is still priced here
/// because a table that cannot be gathered — unquantized, or a row that is not
/// block-aligned — is still dequantized in full.
///
/// The KV cache is the other large term, bounded by
/// `inference.max_seq_len_override` and the shipped default — and, for the GPU
/// estimator only, capped again at [`ADMISSION_KV_CONTEXT`] (see
/// `inference::split::kv_budget`).
#[derive(Debug, Clone, Copy)]
pub struct VramFootprintInputs {
    /// Sum of the shard bytes this worker will map. On-disk size.
    pub quantized_weight_bytes: u64,
    /// Of `quantized_weight_bytes`, what the loader keeps in the machine's
    /// memory whatever device the segment runs on (`split::host_resident`:
    /// Gemma 4 E2B/E4B's per-layer token table, 1,837 MiB of the E2B's 3,287
    /// at Q4_K_M; 0 for every other model). A card holds the rest
    /// ([`Self::card_weight_bytes`]); the processor holds all of it. Charged
    /// to the card, the E2B was priced 1.9 GB too heavy there and a 4 GB card
    /// sent it to the processor (FUTURE_WORK #296); a spawn on the card charges
    /// it to the machine instead (`process_pool::ModelProcessPool::machine_charge`).
    pub host_resident_bytes: u64,
    /// Of `quantized_weight_bytes`, the tensors outside the layers that the
    /// segment's ends carry — the token table on the first, the output head
    /// (or, tied, the token table again) on the last — which the loader puts
    /// on the segment's MAIN device whichever of its layers go there
    /// (`split::loader`: both are loaded onto `device`). A card/processor
    /// split pays them to the card before it places a layer
    /// (`process_pool::split_for_card`). Spread evenly over a 70B's 80 layers,
    /// a first segment was charged ~7 MB of its 564 MB table, and its card ran
    /// out of room for the conversation (2026-10-25, FUTURE_WORK #342).
    pub head_bytes: u64,
    /// Bytes per element of the weight tensors when the checkpoint is NOT
    /// quantized (F16/BF16 → 2, F32 → 4); `None` for a quantized checkpoint.
    ///
    /// candle keeps a quantized tensor quantized on the device, but materialises
    /// an unquantized one as dense f32 (`QMatMul::from_arc` dequantizes F16 /
    /// BF16 / F32 eagerly rather than keeping a `QTensor`). So an F16 checkpoint
    /// occupies TWICE its file size in VRAM, and reading the on-disk figure as
    /// the resident one understates the dominant term by 2x for precisely the
    /// models this gate most needs to refuse.
    pub unquantized_bytes_per_element: Option<u64>,
    /// Rows in the embedding table — `{arch}.vocab_size`, or the token count.
    pub vocab_size: u64,
    /// `{arch}.embedding_length` (hidden dim).
    pub embedding_length: u64,
    /// Layers in THIS segment, not the whole model.
    pub segment_layers: u64,
    /// What THIS segment's caches cost a position on either device, read off
    /// the header by the loader's own layout (`kv_budget::KvLayout`): only the
    /// layers that keep one (a recurrent layer holds a fixed state — Qwen 3.5:
    /// one in four keeps a cache, #228), each by its own shape (Gemma 4's
    /// global layers are wider), stored as `layers::kv_storage` says (the
    /// card's half cache, f32 with the flash mirror where it does not apply,
    /// f32 for MLA), and a sliding-window layer charged its window (#281).
    pub(crate) kv: crate::inference::split::kv_budget::KvPrice,
    /// `{arch}.rope.dimension_count`.
    pub rope_dim: u64,
    /// The context length the KV cache will actually be sized to — i.e. AFTER
    /// the `DEFAULT_MAX_SEQ_LEN` cap and any override, not the raw GGUF value.
    pub effective_context: u64,
    /// The positions a card placement reserves a conversation room for
    /// (`split::planned_context_length_with`, #608): at most
    /// `split::PLANNED_CONTEXT` unless the user set a ceiling, never more than
    /// [`Self::effective_context`]. What decides how many layers stay on the
    /// card (`process_pool::card_kv_bytes_of_split`); the ceiling above only
    /// bounds what is accepted, and the RoPE tables.
    pub planned_context: u64,
    /// Does this segment hold the embedding table (layer 0)?
    pub is_first: bool,
    /// Can `token_embd.weight` have its rows read on demand instead of being
    /// dequantized whole to [`EMBEDDING_TABLE_BYTES_PER_ELEMENT`]?
    ///
    /// Shape and dtype only. The DEVICE half of that question lives in
    /// `rows_on_demand_eligible` — CPU and CUDA each have a gather that stays
    /// on their own device, Metal does not — and both estimators here answer
    /// the same way, so this is NOT a device-specific term. Decided by
    /// `inference::split::token_embedding::table_supports_row_gather`; do not
    /// re-derive it here. A disagreement between this figure and what the
    /// loader allocates is invisible until a node either refuses a model that
    /// would have fitted or is admitted and then runs out of memory — the same
    /// trap `EMBEDDING_TABLE_BYTES_PER_ELEMENT` already carries a test for.
    pub embedding_gatherable: bool,
    /// May the loader split this architecture's segment between the card and
    /// the processor? `hybrid::arch_supports_hybrid`, the loader's own
    /// predicate — it loads any other architecture WHOLE on the card, so a
    /// split offered for one puts a model that does not fit onto the card
    /// anyway.
    pub splits_across_devices: bool,
}

impl VramFootprintInputs {
    /// The weights a card holding this segment holds: all of them but what
    /// the loader keeps in the machine's memory ([`Self::host_resident_bytes`]).
    pub fn card_weight_bytes(&self) -> u64 {
        self.quantized_weight_bytes
            .saturating_sub(self.host_resident_bytes)
    }
}

/// Bytes a CUDA worker process costs beyond its tensors: driver context, cuBLAS
/// handles, activation and prefill-chunk buffers.
///
/// **Calibrated against measured steady state, 2026-07-30.** phi-3.5-mini-q4 on
/// an RTX 3070: weights 2282 + f32 embedding 376 + KV 3072 + RoPE 1.5 = 5731 MB
/// of tensors, against 6037 MiB measured once a request had completed — so ~306
/// MB of everything else. 320 MB reproduces the total to **+0.2%**, where the
/// file-size estimator is 56.5% low on the same model.
///
/// It is a fixed constant for a term that is partly fixed (driver context, ~120
/// MB) and partly scaled by hidden size and prefill chunk. On a small model that
/// over-charges by ~190 MB, which is the safe direction for admission.
///
/// **Do not calibrate against the worker's `vram_after_load_mb`.** That is
/// sampled when loading finishes, and candle allocates the KV cache lazily on
/// the *first append* — i.e. during the first forward, after that sample. Load
/// time and steady state differed by 3265 MB on phi-3.5; comparing the estimate
/// to the load figure makes it look ~2x high when it is not.
pub const CUDA_PROCESS_OVERHEAD_BYTES: u64 = 320 * 1024 * 1024;

/// Baseline resident set of a worker subprocess that is NOT using CUDA: the
/// binary, its runtime, the tokenizer and the IPC buffers. The CPU counterpart
/// of [`CUDA_PROCESS_OVERHEAD_BYTES`], and much smaller because there is no
/// device context to establish.
///
/// Errs high for the same reason the VRAM estimate does, but the failure it
/// guards against is worse: under-estimating here means swapping, which
/// degrades every request on the machine rather than just this model's.
pub const CPU_PROCESS_OVERHEAD_BYTES: u64 = 256 * 1024 * 1024;

/// A CPU worker establishes no device context, so it must never be charged
/// more than a CUDA one. Enforced at build time: inverting these would silently
/// make the CPU budget the stricter of the two, refusing loads that fit.
const _: () = assert!(CPU_PROCESS_OVERHEAD_BYTES < CUDA_PROCESS_OVERHEAD_BYTES);

/// Context length the GPU admission check charges KV cache for, however long a
/// conversation the user has configured.
///
/// **Why admission may charge less than the worst case, and only here.** A KV
/// cache no longer reserves its whole `max_seq_len` on first use — since
/// 2026-08-07 it grows in quanta — and since 2026-08-08 every forward checks the
/// positions it is about to claim against real free VRAM and refuses with a 503
/// that re-routes to a peer (`inference::split::kv_budget`). So on a GPU the
/// worst case is *enforced at the moment memory is taken*, and pre-paying for it
/// at load buys nothing.
///
/// It costs a great deal, though. `inference.max_seq_len_override` is the only
/// way to hold an agentic client's system prompt — those run to ~5000 tokens of
/// tool schema before the conversation starts — and raising it used to raise
/// this charge in step, so the model stopped fitting the card and was loaded on
/// the CPU instead. An external report on 2026-08-17 measured that as 396
/// seconds of prompt processing and a thermal warning, for a model that had been
/// asked to support long conversations, not to reserve for them permanently.
///
/// 4096 was the shipped default context until 2026-08-18, so a user who never
/// touched the setting is charged exactly what they were charged before: this
/// changes admission ONLY for people who raised it, which is precisely the
/// population it was breaking.
///
/// **Deliberately not [`crate::inference::split::DEFAULT_MAX_SEQ_LEN`].** That
/// is a product default and moves when the product's audience changes; this is a
/// statement about a typical working conversation. Tying them would mean raising
/// the default silently re-broke the case above.
///
/// **The CPU estimator applies it too** ([`KvCharge::positions`]): a processor
/// worker is handed a runtime budget at spawn — this typical charge plus the RAM
/// nothing else has claimed (`ModelProcessPool::record_cpu_kv_budget`,
/// `--kv-budget-bytes`) — and a cache that would grow past it is refused with a
/// 503 that re-routes, before it would swap. That is why the shipped context
/// ceiling could rise to 65,536 (2026-12-14, #604) without moving any admission.
pub const ADMISSION_KV_CONTEXT: u64 = 4096;

/// How many positions of conversation a worker's load is charged KV cache for.
///
/// A worker loaded for its own model's requests will serve conversations not
/// yet seen, so its load is charged a typical one ([`ADMISSION_KV_CONTEXT`]).
/// A drafter is loaded for ONE reply it guesses for
/// (`process_pool::Tenancy::Guest`), whose prompt is in hand. Charged 4,096
/// positions whatever that reply, its cache was 896 of Qwen3-1.7B's 2,899 MB,
/// and a split left room for a cache a short chat never writes — room taken
/// from the target's own layers (#275). SmartSpec (arXiv 2406.14066) gives the
/// drafter as many cache slots as the target, and the target is admitted per
/// request at its prompt plus one reply quantum (`model_worker::admit_prompt_over`),
/// which is also what the drafter's worker admits at its first call
/// (`model_worker::drafter_cache_positions`). A later, longer reply is admitted
/// by that worker as any reply is, against the budget its load was granted
/// (`ModelProcessPool::record_cpu_kv_budget`); refused, it goes unguessed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCharge {
    /// A conversation not yet seen: [`ADMISSION_KV_CONTEXT`].
    Typical,
    /// The one conversation the load is for, in positions.
    Conversation(u64),
    /// Conversations not yet seen, of which the model was recently asked one
    /// this long, in positions — a prompt its last placement refused for want
    /// of room (`process_pool::LongPrompts`, #454): never charged less than a
    /// typical one.
    LongPrompt(u64),
}

impl KvCharge {
    /// The positions charged for a worker of `i`'s shape — never past the
    /// context its cache is sized to.
    pub fn positions(self, i: &VramFootprintInputs) -> u64 {
        let typical = i.effective_context.min(ADMISSION_KV_CONTEXT);
        match self {
            KvCharge::Conversation(positions) if !conversation_charged_as_typical() => {
                positions.min(i.effective_context)
            }
            KvCharge::LongPrompt(positions) => positions.min(i.effective_context).max(typical),
            KvCharge::Typical | KvCharge::Conversation(_) => typical,
        }
    }
}

/// `SWARMLLM_DRAFTER_KV_CHARGE=typical` charges a drafter a typical
/// conversation's cache, as before #275's second half — for an A/B inside one
/// binary. Read once.
fn conversation_charged_as_typical() -> bool {
    static TYPICAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TYPICAL.get_or_init(|| {
        std::env::var("SWARMLLM_DRAFTER_KV_CHARGE").is_ok_and(|v| v.trim() == "typical")
    })
}

/// Bytes per element of the token-embedding table, when it is held dequantized.
///
/// **This must match what the loader actually allocates.** Where the loader
/// dequantizes `token_embd.weight` it does so via `SplitModel::EMBEDDING_DTYPE`
/// — the two are checked against each other by
/// `embedding_dtype_matches_the_vram_estimate` in `inference::split::loader`,
/// because a disagreement here is invisible until a node either refuses a model
/// that fits or OOMs on one that does not.
///
/// Whether the table is held dequantized *at all* is a separate question,
/// answered by `token_embedding::rows_on_demand_eligible`. This constant prices
/// it; it does not decide it.
///
/// f16 rather than f32 because the values come from a quantized tensor whose
/// own block scales are f16 — the wider type stores no additional information,
/// and on a large-vocabulary model it was costing more memory than the entire
/// rest of the model. Reported 2026-08-01: a 6 GB card refused Gemma 2 2B
/// (1629 MB of weights) at an estimated 5447 MB, of which 2250 MB was this
/// table at f32.
pub const EMBEDDING_TABLE_BYTES_PER_ELEMENT: u64 = 2;

/// The terms a worker's resident memory is made of, kept apart so a refusal
/// can SAY what it is refusing. A user reading "phi-3.5 needs about 27125 MB"
/// for a 2.3 GB file called it a 10x estimate; it was 2.3 GB of weights plus
/// 24.6 GB of f32 KV cache for the 32768-token context they had configured —
/// correct, and invisible (external report, 2026-08-21). `kv_context` is the
/// token count the KV term was priced at, for the same reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidentFootprint {
    pub weights_bytes: u64,
    pub embedding_bytes: u64,
    pub kv_bytes: u64,
    pub rope_bytes: u64,
    pub kv_context: u64,
    /// This checkpoint is NOT quantized, so its weights cost roughly twice
    /// their size on disk once loaded.
    ///
    /// Carried into the refusal because the weights figure is otherwise
    /// unaccountable to the person reading it: a 1.2 GB file reported as
    /// "2404 MB of weights" reads like a bug — measured on this machine, the
    /// worker's real RSS was 2299 MB, so the estimate is right and only the
    /// explanation was missing. It also points at the one thing they can
    /// actually do about it.
    pub weights_expanded: bool,
}

impl ResidentFootprint {
    pub fn total_bytes(&self) -> u64 {
        self.weights_bytes
            .saturating_add(self.embedding_bytes)
            .saturating_add(self.kv_bytes)
            .saturating_add(self.rope_bytes)
    }
}

/// A worker's tensor footprint, term by term: weights, the embedding table,
/// the KV cache and the RoPE tables. A model's shape costs the same in system
/// RAM as it does in VRAM apart from the KV cache, which a card keeps as the
/// half cache where it can (`VramFootprintInputs::kv`) and reads prompts into
/// in wider forwards — so the two public estimators below are this, with the
/// KV term each device's way, plus a different per-process constant.
///
/// `rows_on_demand` is the other term that is NOT shape alone: whether the
/// embedding table is read row by row out of the quantized tensor rather than
/// materialised. Passed in rather than read off the inputs so each estimator
/// states its own device's answer at the point of use.
///
/// This form prices the KV cache as the processor keeps it;
/// [`resident_footprint_on`] for a card's.
fn resident_footprint(
    i: &VramFootprintInputs,
    rows_on_demand: bool,
    kv_admission_context: u64,
) -> ResidentFootprint {
    resident_footprint_on(
        i,
        rows_on_demand,
        kv_admission_context,
        crate::inference::prefill_pacer::PromptReader::off_the_card(),
    )
}

/// The same, with the KV cache kept — and the weights held — as a worker
/// reading prompts as `reader` keeps them: a card holds all but the
/// host-resident weights ([`VramFootprintInputs::card_weight_bytes`]).
fn resident_footprint_on(
    i: &VramFootprintInputs,
    rows_on_demand: bool,
    kv_admission_context: u64,
    reader: crate::inference::prefill_pacer::PromptReader,
) -> ResidentFootprint {
    const F32: u64 = 4;
    // Weights. A quantized checkpoint stays quantized on the device, so its
    // on-disk size is what it costs. An UNQUANTIZED one does not: candle's
    // `QMatMul::from_arc` dequantizes F16 / BF16 / F32 to a dense f32 tensor
    // eagerly, so an F16 file costs twice its bytes. See
    // `unquantized_bytes_per_element`.
    //
    // On a card, only the weights the card holds: the loader keeps the
    // host-resident ones in the machine's memory (#296).
    let held = match reader {
        crate::inference::prefill_pacer::PromptReader::Processor
        | crate::inference::prefill_pacer::PromptReader::MacGraphics => i.quantized_weight_bytes,
        crate::inference::prefill_pacer::PromptReader::Card
        | crate::inference::prefill_pacer::PromptReader::CardCopyingWeights { .. } => {
            i.card_weight_bytes()
        }
    };
    let weights_bytes = match i.unquantized_bytes_per_element {
        Some(bpe) if bpe > 0 && bpe < F32 => held.saturating_mul(F32).saturating_div(bpe),
        _ => held,
    };

    // Embedding table. First segment only.
    //
    // On a modern large-vocabulary model this is the single largest term —
    // larger than the quantized weights themselves. Gemma 2 2B carries a
    // 256,000-token vocabulary at hidden size 2304: 1125 MB at f16, against
    // 1629 MB for the entire rest of the model. Llama 3.1's 128,256-token
    // vocabulary at hidden size 4096 is the same order.
    //
    // Where the loader reads rows on demand it never materialises that table,
    // and the quantized bytes are already counted in `quantized_weight_bytes`
    // (a first segment is counted its token table, `head_bytes`) — so the
    // term is simply absent rather than replaced. Charging it anyway is what
    // refuses a model that would have fitted.
    let embedding_bytes = if i.is_first && !rows_on_demand {
        i.vocab_size
            .saturating_mul(i.embedding_length)
            .saturating_mul(EMBEDDING_TABLE_BYTES_PER_ELEMENT)
    } else {
        0
    };

    // KV cache — [B, H, ctx, D] per layer, for K and V, at
    // `kv_admission_context`, as `reader`'s device keeps it: f32 on a
    // processor; on a card the half cache, or f32 with the flash mirror where
    // that does not apply. A sliding-window layer is charged its window and
    // the widest forward `reader` hands it, never the whole context (#281).
    //
    // That is the full effective context on a CPU worker and CAPPED on a GPU
    // one; see [`ADMISSION_KV_CONTEXT`] for why the two differ. The cap is
    // the only place this estimator deliberately charges less than the worst
    // case, and it is allowed to because a GPU worker has a runtime check that
    // catches the difference.
    // Only the layers that keep one: a recurrent layer carries a fixed state
    // instead, and charging it a cache overstated Qwen 3.5 9B by ~805 MB here
    // — the margin by which it missed an 8 GB card (#228).
    let kv_bytes =
        i.kv.reading(reader, i.effective_context as usize)
            .bytes_for(usize::try_from(kv_admission_context).unwrap_or(usize::MAX));

    // RoPE cos/sin tables. Charged at the FULL context regardless, because
    // unlike the KV cache these really are precomputed in full at load
    // (`rope::precompute_freqs_cis`) — nothing grows them on demand and no
    // runtime check bounds them. They are small (34 MB at 32k) but the reason
    // they are not capped is the reason the KV cache can be.
    let rope_bytes = i
        .effective_context
        .saturating_mul(i.rope_dim.max(2) / 2)
        .saturating_mul(F32)
        .saturating_mul(2);

    ResidentFootprint {
        weights_expanded: i.unquantized_bytes_per_element.is_some(),
        weights_bytes,
        embedding_bytes,
        kv_bytes,
        rope_bytes,
        kv_context: kv_admission_context,
    }
}

/// Estimate a worker's GPU footprint in MB from the model's real geometry.
///
/// Deliberately errs HIGH: for an admission decision, over-estimating costs a
/// model that would have fitted, while under-estimating costs a hard OOM and —
/// until this release — a permanent fall back to the CPU.
pub fn estimate_worker_vram_mb(i: &VramFootprintInputs) -> u64 {
    estimate_worker_vram_mb_for(i, KvCharge::Typical)
}

/// [`estimate_worker_vram_mb`] with the KV cache charged as `kv` says.
pub fn estimate_worker_vram_mb_for(i: &VramFootprintInputs, kv: KvCharge) -> u64 {
    estimate_worker_vram_mb_without(i, None, kv)
}

/// [`estimate_worker_vram_mb_for`] of a segment less a run of its layers the
/// card does not hold (`without`, that run's own inputs): its weights and its
/// caches as the card would keep them. What a card/processor split whose
/// processor holds a run in the MIDDLE of a whole model puts on the card
/// (`hybrid::processor_run`; `process_pool::card_share_of_split_mb`) —
/// taken off the segment's figure in bytes, so the share rounds once.
pub fn estimate_worker_vram_mb_without(
    i: &VramFootprintInputs,
    without: Option<&VramFootprintInputs>,
    kv: KvCharge,
) -> u64 {
    // A CUDA worker reads embedding rows on demand too, through an on-device
    // gather, so it no longer materialises the table either — 720 MB on
    // meta-llama-3.1-8b. See `token_embedding`.
    //
    // The KV cache is charged at a capped context because a GPU worker has a
    // runtime head-room check that refuses gracefully if a conversation
    // outgrows it — see `ADMISSION_KV_CONTEXT` — and kept the way the card
    // will keep it, read in the card's prompt forwards.
    let on_card = |i: &VramFootprintInputs| {
        resident_footprint_on(
            i,
            i.embedding_gatherable,
            kv.positions(i),
            crate::inference::prefill_pacer::PromptReader::Card,
        )
    };
    let taken_off = without.map_or(0, |run| {
        let run = on_card(run);
        run.weights_bytes.saturating_add(run.kv_bytes)
    });
    on_card(i)
        .total_bytes()
        .saturating_sub(taken_off)
        .saturating_add(CUDA_PROCESS_OVERHEAD_BYTES)
        / (1024 * 1024)
}

/// The conversation caches alone of [`estimate_worker_vram_mb_for`]: what a
/// segment shaped `i` keeps for `kv`'s positions on a card, in MB rounded up.
/// What a guest leaves standing beside the model it guesses for
/// (`process_pool::ModelProcessPool::room_a_guest_leaves_mb`).
pub fn card_kv_mb_for(i: &VramFootprintInputs, kv: KvCharge) -> u64 {
    resident_footprint_on(
        i,
        i.embedding_gatherable,
        kv.positions(i),
        crate::inference::prefill_pacer::PromptReader::Card,
    )
    .kv_bytes
    .div_ceil(1024 * 1024)
}

/// Estimate a worker's system-RAM footprint in MB from the same geometry.
///
/// Identical to [`estimate_worker_vram_mb`] but for the per-process overhead —
/// a CPU worker establishes no device context. Used for CPU admission, which
/// exists because the GPU path's own fallback is "load it in system RAM
/// instead": the more often that fires, the more weight lands here. KV is
/// charged at [`ADMISSION_KV_CONTEXT`]; see [`cpu_footprint`].
pub fn estimate_worker_ram_mb(i: &VramFootprintInputs) -> u64 {
    estimate_worker_ram_mb_for(i, KvCharge::Typical)
}

/// [`estimate_worker_ram_mb`] with the KV cache charged as `kv` says.
pub fn estimate_worker_ram_mb_for(i: &VramFootprintInputs, kv: KvCharge) -> u64 {
    cpu_footprint_for(i, kv)
        .total_bytes()
        .saturating_add(CPU_PROCESS_OVERHEAD_BYTES)
        / (1024 * 1024)
}

/// The CPU worker's resident terms, itemised.
pub fn cpu_footprint(i: &VramFootprintInputs) -> ResidentFootprint {
    cpu_footprint_for(i, KvCharge::Typical)
}

/// [`cpu_footprint`] with the KV cache charged as `kv` says.
pub fn cpu_footprint_for(i: &VramFootprintInputs, kv: KvCharge) -> ResidentFootprint {
    // The SAME admission context the GPU uses, for the same reason: since
    // 2026-08-21 a CPU worker is handed a KV budget (`--kv-budget-bytes`) and
    // refuses at run time to grow past it, so admission no longer has to price
    // the whole ceiling. Pricing it was what turned a 2.3 GB phi-3.5 into a
    // 27 GB refusal at a 32k override — the model never loaded, where now it
    // loads and only a conversation that outgrows the room is refused (and
    // re-routed to a peer).
    resident_footprint(i, i.embedding_gatherable, kv.positions(i))
}

/// Where the admission context came from, for the refusal message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextSource {
    /// `inference.max_seq_len_override` is set and won.
    Override,
    /// The model's declared context, capped at the shipped default.
    DeclaredOrDefault,
}

/// The human-readable account of a CPU refusal: what the estimate is made of,
/// and what the budget is limited by. Pure, so the wording is testable and the
/// two numbers in the message can no longer surprise the reader in silence.
pub fn describe_cpu_refusal(
    model: &str,
    f: &ResidentFootprint,
    effective_context: u64,
    ctx_source: ContextSource,
    budget_mb: u64,
    budget_note: &str,
    in_use_mb: u64,
) -> String {
    const MB: u64 = 1024 * 1024;
    let total_mb = f.total_bytes().saturating_add(CPU_PROCESS_OVERHEAD_BYTES) / MB;
    let other_mb = f
        .embedding_bytes
        .saturating_add(f.rope_bytes)
        .saturating_add(CPU_PROCESS_OVERHEAD_BYTES)
        / MB;
    let ctx_why = match ctx_source {
        ContextSource::Override => "set by `inference.max_seq_len_override`",
        ContextSource::DeclaredOrDefault => "its declared context, capped at the default",
    };
    let kv_clause = if f.kv_context < effective_context {
        format!(
            "{} MB of KV cache for the {}-token conversation it is admitted at (its full context \
             is {effective_context} tokens, {ctx_why}; longer conversations are allowed to grow \
             while memory lasts and are refused and re-routed when it runs out)",
            f.kv_bytes / MB,
            f.kv_context,
        )
    } else {
        format!(
            "{} MB of KV cache for a {}-token context ({ctx_why})",
            f.kv_bytes / MB,
            f.kv_context,
        )
    };
    // An unquantized checkpoint is materialised as dense f32, so its weights
    // cost about twice their bytes on disk. Say so where the number appears:
    // without it the figure looks wrong rather than surprising, and the reader
    // has no way to know that a quantized build of the same model would fit.
    let weights_note = if f.weights_expanded {
        " (about twice the file on disk, because this model is not quantised and \
         is expanded in memory — a quantised build of the same model needs far less)"
    } else {
        ""
    };
    let s = format!(
        "{model} needs about {total_mb} MB of memory: {} MB of weights{weights_note}, \
         {kv_clause}, {other_mb} MB of embeddings, tables and overhead. This node's budget \
         allows {budget_mb} MB",
        f.weights_bytes / MB,
    );
    finish_ram_refusal(s, budget_note, in_use_mb)
}

/// The refusal for a model placed on the card with some layers' routed experts
/// kept in system RAM (`process_pool::CardSplit::ExpertsInRam`, #138 (3)):
/// what the RAM is for — those experts alone, the rest of the model and its
/// conversation memory being on the card — then the budget as
/// [`describe_cpu_refusal`] states it.
pub fn describe_experts_refusal(
    model: &str,
    experts_mb: u64,
    expert_layers: usize,
    budget_mb: u64,
    budget_note: &str,
    in_use_mb: u64,
) -> String {
    let s = format!(
        "{model} needs about {experts_mb} MB of memory for the experts of {expert_layers} of its \
         layers, kept in RAM beside the graphics card, which holds the rest of the model. This \
         node's budget allows {budget_mb} MB"
    );
    finish_ram_refusal(s, budget_note, in_use_mb)
}

/// The budget's note, what is in use and what the owner can do — the tail every
/// RAM refusal shares.
fn finish_ram_refusal(mut s: String, budget_note: &str, in_use_mb: u64) -> String {
    if !budget_note.is_empty() {
        s.push_str(" (");
        s.push_str(budget_note);
        s.push(')');
    }
    s.push_str(&format!(
        " and {in_use_mb} MB is already in use. Raise `resources.max_ram_mb`, or free memory by \
         unloading another model."
    ));
    s
}

/// The system-RAM budget a CPU model is judged against, as a snapshot taken
/// AT ADMISSION — never frozen at startup.
///
/// Two limits, both live: the cap the owner (or the auto default) set, read
/// through `cfg()` so a Settings change applies at once, and an anti-swap
/// clamp against what is free on the machine right now. Until 2026-08-21 the
/// clamp was folded into the cap once at startup ("70% of the memory free when
/// the node started"), so a daemon restarted while memory was busy carried the
/// smaller figure for the rest of its life — the same `max_ram_mb = 18000`
/// reported "budget allows 13370 MB" one day and "10500 MB" the next, with
/// 14773 MB actually free at the time of the refusal (external report).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RamBudget {
    /// The configured or auto-sized ceiling, MB.
    pub cap_mb: u64,
    /// `resources.max_ram_mb` as configured (0 = auto).
    pub configured_mb: u64,
    /// Machine total, MB (0 = unreadable).
    pub total_mb: u64,
    /// Memory available right now, MB (0 = unreadable → not judged).
    pub available_mb: u64,
    /// How much a NEW model may take right now without swapping:
    /// `FREE_RAM_HEADROOM_PCT` of what is available, or `u64::MAX` when
    /// unreadable. See [`live_headroom_mb`].
    pub live_headroom_mb: u64,
    /// The cap this computer's OWN requests are weighed against
    /// (`ResourceConfig::owners_ram_budget_mb`; `cap_mb` until one is given).
    /// `cap_mb` is the swarm's, scaled by the contribution level (#266).
    pub owners_cap_mb: u64,
    /// Whether `cap_mb` is the owner's — set by [`Self::judging`], for the
    /// refusal's note.
    pub judges_the_owner: bool,
    /// Of `available_mb`, what the host of this virtual machine holds and has
    /// to return first (`daemon::balloon`): 0 on every other machine. Offers
    /// and plans count it; an admission that charges asks [`Self::standing`].
    pub from_host_mb: u64,
    /// Beside `available_mb`, what a Mac gives by compressing its other
    /// programs' memory (`daemon::mac_memory`): its owner's alone
    /// ([`Self::judging`]), and 0 on every other machine.
    pub by_compressing_mb: u64,
    /// The system says it is short of memory: no new model for the swarm.
    pub short: bool,
    /// What this computer last told the swarm it has for a model
    /// (`NodeCapability::ram_model_budget_mb`), where a peer's work is judged:
    /// 0 for its owner's, and before anything was said ([`Self::kept_word_mb`]).
    pub stated_mb: u64,
}

/// How much a NEW model may take right now without pushing the machine into
/// swap: `FREE_RAM_HEADROOM_PCT` of what is actually available. `u64::MAX` when
/// memory is unreadable, which means "not judged" and never "no limit".
///
/// **`with_floor` is the behaviour removed on 2026-09-06 (gotcha #482).** The
/// term used to be `max(70% of available, total_mb / 4)`, and because that is a
/// floor on a LIVE reading it converted the anti-swap guard into a constant
/// below about a third of the machine: a 16 GB node believed it had at least
/// 4 GB of headroom however little was actually free, so a model was admitted
/// against 2 GB free and the machine swapped. The project's own test for it
/// said so out loud — `a_binding_floor_admits_more_than_is_actually_free`.
///
/// The floor was inherited rather than chosen. In `b52ad7d0` it clamped the
/// CAP, computed once at startup, and its comment is right for that job:
/// already-loaded models depress what is free, so a steady-state ceiling should
/// be allowed to exceed it. When the figure became `live_headroom_mb`, asked at
/// every admission about incremental absorption, that rationale stopped
/// applying — the node's own models are charged against `cap_mb` through
/// `committed_mb`, and their genuine occupancy of RAM is exactly what the live
/// term should see. The constant did not move with the reasoning.
///
/// **Researched rather than assumed, because the worry was platform-specific**
/// (`docs/FUTURE_WORK.md`): if macOS reported a much stingier "available" than
/// Linux, the floor might be compensating for it on the very machines that
/// reported the problem. It does not. In `sysinfo` 0.38.4, Linux reads
/// `MemAvailable` from `/proc/meminfo`, Windows takes `ullAvailPhys` (standby +
/// free + zero lists), and macOS computes `active + inactive + free` from
/// `host_statistics64` — which is Apple's own `AVAILABLE_NON_COMPRESSED_MEMORY`,
/// the figure macOS's memory-pressure state machine itself watches. Purgeable
/// pages are already inside active/inactive; only wired and compressed memory
/// are excluded, the same principled exclusion Linux makes. All three are
/// comparable live-headroom signals and none needs compensating.
///
/// Comparable systems express a reserve by SUBTRACTING it from what they hand
/// out — kubelet's `memory.available` is capacity minus working set, vLLM
/// subtracts a watermark — never by taking a maximum that inflates a live
/// reading. Restore the old shape with `SWARMLLM_RAM_HEADROOM_FLOOR=1` if this
/// turns out to refuse models that would have fitted.
///
/// ⚠ The macOS half of that was wrong, and stood until 2026-12-27: Linux's
/// figure leaves out what programs hold, and macOS's `active + inactive + free`
/// is made of it. A Mac is now read from its own page counts
/// (`daemon::mac_memory`), which mean what `MemAvailable` means.
///
/// **Never more than this node's own worker would let a conversation use**
/// (FUTURE_WORK #219). This figure is what the node ADVERTISES
/// (`node_model_budget_mb` → `NodeCapability::ram_model_budget_mb`), and the
/// worker admits a prompt against the machine's available memory less
/// `kv_budget::device_free_margin_bytes` (`budget_reconciled_with_device`) — 5 %
/// of the machine, at least 256 MB. Below about 3.3 margins of available memory,
/// 70 % of it is MORE than that, so the node offered room its worker refused:
/// `9594e1ff` offered every TinyLlama layer and refused a 43-token prompt with
/// "0 MB available for conversations" (2026-10-04). Petals announces
/// `cache_tokens_left` from the very cache that admits (`server.py`,
/// `memory_cache.bytes_left // bytes_per_token`); this is that rule here — the
/// offer is bounded by the admission's own reserve.
pub fn live_headroom_mb(available_mb: u64, total_mb: u64, with_floor: bool) -> u64 {
    if available_mb == 0 {
        return u64::MAX;
    }
    let live = available_mb / 100 * FREE_RAM_HEADROOM_PCT;
    if with_floor {
        return live.max(total_mb / 4);
    }
    live.min(available_mb.saturating_sub(worker_margin_mb(total_mb)))
}

/// The least that must be free for [`live_headroom_mb`] to give `needed_mb`.
fn free_for_mb(needed_mb: u64, total_mb: u64) -> u64 {
    let by_share = needed_mb.div_ceil(FREE_RAM_HEADROOM_PCT) * 100;
    by_share.max(needed_mb.saturating_add(worker_margin_mb(total_mb)))
}

/// The memory a worker always leaves free on a machine of `total_mb`
/// (`kv_budget::device_free_margin_bytes`: 5 % of it, at least 256 MB), in
/// whole MB rounded UP — truncating it offered 1 MB more than the worker
/// honours (409.6 MB on an 8 GB machine).
fn worker_margin_mb(total_mb: u64) -> u64 {
    crate::inference::split::kv_budget::device_free_margin_bytes(total_mb << 20).div_ceil(1 << 20)
}

/// Is the removed `total/4` headroom floor switched back on?
///
/// `SWARMLLM_RAM_HEADROOM_FLOOR=1` restores the pre-2026-09-06 behaviour. This
/// is the one change in its release that can REFUSE a model a node previously
/// loaded, and the failure mode of getting it wrong is "refuses models that
/// would have fitted" — so the old behaviour stays reachable without a
/// downgrade, the role `SWARMLLM_KV_RECONCILE=0` plays for gotcha #462.
fn headroom_floor_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SWARMLLM_RAM_HEADROOM_FLOOR")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

/// `SWARMLLM_RECLAIM_HEADROOM=whole` counts memory an unload gives back
/// whole on top of the live headroom, as before 2026-10-29 — the control arm
/// of [`RamBudget::after_unloading`] (#372). Read each call, so a test can
/// toggle it.
fn reclaim_counted_whole() -> bool {
    std::env::var("SWARMLLM_RECLAIM_HEADROOM").is_ok_and(|v| v.trim() == "whole")
}

impl RamBudget {
    pub fn from_machine(cap_mb: u64, configured_mb: u64, total_mb: u64, available_mb: u64) -> Self {
        let live_headroom_mb = live_headroom_mb(available_mb, total_mb, headroom_floor_enabled());
        Self {
            cap_mb,
            configured_mb,
            total_mb,
            available_mb,
            live_headroom_mb,
            owners_cap_mb: cap_mb,
            judges_the_owner: false,
            from_host_mb: 0,
            by_compressing_mb: 0,
            short: false,
            stated_mb: 0,
        }
    }

    /// This budget on a machine whose system says what compressing would give,
    /// and whether it is short.
    fn with_the_systems_word(self, memory: crate::daemon::machine_memory::MachineMemory) -> Self {
        let told = Self {
            by_compressing_mb: if memory.short {
                0
            } else {
                memory.by_compressing_bytes >> 20
            },
            short: memory.short,
            ..self
        };
        told.with_available(self.available_mb)
    }

    /// Nothing new is loaded for whoever this judges: the system is short of
    /// memory, and they are not its owner. Offers and plans, which judge nobody
    /// yet, are the swarm's.
    pub(crate) fn takes_nothing_new(&self) -> bool {
        self.short && !self.judges_the_owner
    }

    /// This budget with `available_mb` available, and the live headroom of that:
    /// the one place the two are set together. 0 is a machine that could not be
    /// read and stays unjudged.
    fn with_available(self, available_mb: u64) -> Self {
        if self.available_mb == 0 {
            return self;
        }
        let live = live_headroom_mb(available_mb, self.total_mb, headroom_floor_enabled());
        Self {
            available_mb,
            live_headroom_mb: if self.takes_nothing_new() { 0 } else { live },
            ..self
        }
    }

    /// This budget counting `mb` that the machine's host holds and returns when
    /// asked, as the memory of an idle model is counted
    /// ([`Self::after_unloading`]).
    pub fn with_the_hosts(self, mb: u64) -> Self {
        let with = self.after_unloading(mb);
        Self {
            from_host_mb: with.available_mb - self.available_mb,
            ..with
        }
    }

    /// This budget as the machine stands: without what its host would have to
    /// return first. What an admission that charges memory judges by — a caller
    /// that did not fetch it is refused, never let past what is free.
    pub fn standing(&self) -> Self {
        Self {
            from_host_mb: 0,
            ..self.after_loading(self.from_host_mb)
        }
    }

    /// How much the host must return before `needed_mb` may be loaded: 0 where
    /// it fits as the machine stands, and where all of it would not be enough.
    pub fn host_must_return_mb(&self, committed_mb: u64, needed_mb: u64) -> u64 {
        let standing = self.standing();
        if self.from_host_mb == 0
            || standing.allows(committed_mb, needed_mb)
            || !self.allows(committed_mb, needed_mb)
        {
            return 0;
        }
        // A little more: what is free moves while the host gives.
        const TO_SPARE_MB: u64 = 128;
        (free_for_mb(needed_mb, self.total_mb) + TO_SPARE_MB)
            .saturating_sub(standing.available_mb)
            .min(self.from_host_mb)
    }

    /// A cap with no knowledge of the machine (tests, and the fallback when no
    /// provider is installed): only the ceiling is enforced, for everyone.
    pub fn cap_only(cap_mb: u64) -> Self {
        Self {
            cap_mb,
            configured_mb: cap_mb,
            total_mb: 0,
            available_mb: 0,
            live_headroom_mb: u64::MAX,
            owners_cap_mb: cap_mb,
            judges_the_owner: false,
            from_host_mb: 0,
            by_compressing_mb: 0,
            short: false,
            stated_mb: 0,
        }
    }

    /// The cap the machine owner's own requests are weighed against (#266).
    pub fn with_owners_cap(self, owners_cap_mb: u64) -> Self {
        Self {
            owners_cap_mb,
            ..self
        }
    }

    /// This budget as it judges `requester`'s request — the one way a cap is
    /// chosen (`ModelProcessPool::ram_budget_now` takes the requester as a
    /// REQUIRED argument and asks this). The swarm's work stays under the
    /// contribution level's cap; the owner's goes under theirs, never less. The
    /// live headroom is the machine's, the same for both (#266) but on a Mac:
    /// its owner may have other programs' memory compressed for a model of
    /// theirs while the Mac is not short, and the swarm gets none of that, nor
    /// anything while it is ([`Self::takes_nothing_new`]).
    pub fn judging(self, requester: crate::inference::process_pool::Requester) -> Self {
        match requester {
            crate::inference::process_pool::Requester::Swarm(_) => self,
            // Judged already.
            crate::inference::process_pool::Requester::Owner if self.judges_the_owner => self,
            crate::inference::process_pool::Requester::Owner => {
                let owners = Self {
                    cap_mb: self.owners_cap_mb.max(self.cap_mb),
                    judges_the_owner: true,
                    ..self
                };
                if self.short {
                    owners.with_available(self.available_mb)
                } else {
                    owners.after_unloading(self.by_compressing_mb)
                }
            }
        }
    }

    /// May a model estimated at `estimate_mb` be loaded while `committed_mb`
    /// is already charged? Both limits must agree.
    pub fn allows(&self, committed_mb: u64, estimate_mb: u64) -> bool {
        committed_mb.saturating_add(estimate_mb) <= self.cap_mb
            && estimate_mb <= self.live_headroom_mb.max(self.kept_word_mb())
    }

    /// This budget, `mb` being what the swarm was last told of it.
    pub(crate) fn having_stated(self, mb: u64) -> Self {
        Self {
            stated_mb: mb,
            ..self
        }
    }

    /// What the swarm was told, while what is free has moved by less than would be
    /// told again (`health::monitor::CAPABILITY_MEMORY_DEADBAND_MB`); 0 otherwise.
    ///
    /// Peers plan by the figure last published, and that one stands until the true one
    /// is 256 MB away: a computer that had said 2,450 MB two seconds before refused a
    /// model of 2,444 for having 2,380 (2027-01-02), and the plan made in its place
    /// took 9 s for one word. The live headroom keeps three tenths of what is free, so
    /// the difference is there to give; what a worker always leaves free stays free.
    ///
    /// Prior art: TCP's window, which a receiver should not take back once offered
    /// (RFC 9293 § 3.8.6, "shrinking the window").
    fn kept_word_mb(&self) -> u64 {
        let moved = self.stated_mb.saturating_sub(self.live_headroom_mb);
        if moved >= crate::health::monitor::CAPABILITY_MEMORY_DEADBAND_MB
            || self.takes_nothing_new()
            || self.available_mb == 0
        {
            return 0;
        }
        let leaving_the_margin = self
            .available_mb
            .saturating_sub(worker_margin_mb(self.total_mb));
        self.stated_mb.min(leaving_the_margin)
    }

    /// This budget as it will read once `loading_mb` more has been loaded
    /// first: that much less available, and the live headroom
    /// ([`live_headroom_mb`]) taken of what is left — never the headroom less
    /// the load, which is a fraction of what is available, not all of it. For
    /// a question asked BEFORE a load that will happen first: a split's
    /// drafter loads after the layers it guesses for (#351). An unreadable
    /// machine stays unjudged.
    pub fn after_loading(&self, loading_mb: u64) -> Self {
        if loading_mb == 0 || self.available_mb == 0 {
            return *self;
        }
        // Never 0, which reads as a machine whose memory cannot be read: a
        // load that takes all there is would leave "no limit" behind it.
        self.with_available(self.available_mb.saturating_sub(loading_mb).max(1))
    }

    /// [`Self::allows`] once idle models charged `reclaimable_mb` have been
    /// unloaded — what the spawn's reclaim
    /// (`ModelProcessPool::free_ram_for_admission`) makes of both limits:
    /// their charge leaves `committed_mb`, and the memory they held becomes
    /// available. A planner's ceiling, as the card's reclaimable room is.
    pub fn allows_after_reclaim(
        &self,
        committed_mb: u64,
        estimate_mb: u64,
        reclaimable_mb: u64,
    ) -> bool {
        committed_mb.saturating_sub(reclaimable_mb) <= self.cap_mb
            && estimate_mb <= self.headroom_after_reclaim(committed_mb, reclaimable_mb)
    }

    /// The most a model may be estimated at and still be loaded once idle
    /// models charged `reclaimable_mb` are unloaded — the quantity behind
    /// [`Self::allows_after_reclaim`], for a planner that sizes a share rather
    /// than asking about one (`ModelProcessPool::max_local_hostable_layers` on
    /// the processor, #276). The live term is the one the spawn reads AFTER
    /// the unload ([`Self::after_unloading`]): 70% of what is then free, never
    /// the headroom now plus the whole of what goes.
    pub fn headroom_after_reclaim(&self, committed_mb: u64, reclaimable_mb: u64) -> u64 {
        let live = if self.takes_nothing_new() {
            0
        } else if reclaim_counted_whole() {
            self.live_headroom_mb.saturating_add(reclaimable_mb)
        } else {
            self.after_unloading(reclaimable_mb).live_headroom_mb
        };
        self.cap_mb
            .saturating_sub(committed_mb.saturating_sub(reclaimable_mb))
            .min(live)
    }

    /// This budget as it will read once `unloading_mb` has been unloaded
    /// first: that much more available, and the live headroom
    /// ([`live_headroom_mb`]) taken of the new figure — [`Self::after_loading`]
    /// run backwards. Adding the memory to the HEADROOM counted it whole where
    /// the headroom is 70% of what is free: a head holding a 70B's `[0,70)`
    /// (~27 GB charged, 19.7 GB free) planned the whole model in its worker's
    /// place against 0.7 × 19.7 + 27 = 40.8 GB, retired the worker, and its
    /// spawn found 0.7 × 46.7 = 32.6 GB and refused 36.8 GB (2026-10-29,
    /// FUTURE_WORK #372). An unreadable machine stays unjudged; never more
    /// available than the machine has.
    pub fn after_unloading(&self, unloading_mb: u64) -> Self {
        if unloading_mb == 0 || self.available_mb == 0 {
            return *self;
        }
        let mut available_mb = self.available_mb.saturating_add(unloading_mb);
        if self.total_mb > 0 {
            available_mb = available_mb.min(self.total_mb);
        }
        self.with_available(available_mb)
    }

    /// Is the `total/4` floor the reason `live_headroom_mb` is what it is?
    ///
    /// The live term is `max(70% of available, total/4)`, so whenever the floor
    /// wins, the headroom test is answering a question about the machine's SIZE
    /// rather than about how much memory is free — it cannot refuse anything
    /// smaller than a quarter of the machine however loaded that machine is.
    ///
    /// Reported so the question can be settled with data from a node that
    /// actually fills up: if `70% of available` never falls below `total/4`
    /// while the machine is healthy, the floor is dead weight; if it does, the
    /// floor is load-bearing and the live term needs a platform-aware source.
    /// See `docs/FUTURE_WORK_ARCHIVE.md` § "The RAM headroom clamp has a floor that can
    /// never refuse". Meaningless when memory is unreadable, hence the
    /// `available_mb == 0` arm.
    pub fn floor_is_binding(&self) -> bool {
        self.available_mb > 0 && self.total_mb / 4 > self.available_mb / 100 * FREE_RAM_HEADROOM_PCT
    }

    /// What is left for the admitted model's KV cache to grow into: the
    /// smaller of the uncommitted cap and the live headroom beyond the model's
    /// own charge.
    pub fn headroom_after(&self, committed_mb_after: u64, this_estimate_mb: u64) -> u64 {
        self.cap_mb
            .saturating_sub(committed_mb_after)
            .min(self.live_headroom_mb.saturating_sub(this_estimate_mb))
    }

    /// Where the cap came from, for messages.
    pub fn cap_source(&self) -> String {
        if self.configured_mb > 0 {
            format!("`resources.max_ram_mb` is {} MB", self.configured_mb)
        } else if self.judges_the_owner {
            format!(
                "auto-sized to {} MB from {} MB of RAM for this computer's own requests",
                self.cap_mb, self.total_mb
            )
        } else {
            format!(
                "auto-sized to {} MB from {} MB of RAM",
                self.cap_mb, self.total_mb
            )
        }
    }

    /// The figure a refused model was actually judged against, and why —
    /// the cap when the cap refused it, otherwise the live headroom.
    pub fn limiting_figure(&self, committed_mb: u64, estimate_mb: u64) -> (u64, String) {
        if committed_mb.saturating_add(estimate_mb) > self.cap_mb {
            return (self.cap_mb, self.cap_source());
        }
        // Say which of the live headroom's two limits bound: 70 % of what is
        // free, or what is free less the margin the worker keeps. On a small
        // machine nearly full the margin binds, and the 70 % sentence read
        // "315 MB of memory is free and SwarmLLM uses at most 70% of that
        // (0 MB)" (field report 2026-12-18) — arithmetic the reader could not
        // reproduce.
        let margin_mb = worker_margin_mb(self.total_mb);
        let margin_binds = self.available_mb > 0
            && self.live_headroom_mb < self.available_mb / 100 * FREE_RAM_HEADROOM_PCT
            && self.live_headroom_mb == self.available_mb.saturating_sub(margin_mb);
        let live_note = if self.takes_nothing_new() {
            "right now this computer is short of memory, and until it is not SwarmLLM loads \
             nothing more for other computers"
                .to_string()
        } else if self.judges_the_owner && self.by_compressing_mb > 0 {
            format!(
                "right now {} MB of memory is free or can be without slowing this computer's \
                 other programs much, and SwarmLLM uses {} MB of that at most",
                self.available_mb, self.live_headroom_mb
            )
        } else if margin_binds {
            format!(
                "right now {} MB of memory is free and SwarmLLM always leaves {margin_mb} MB \
                 of this computer's memory for everything else, so {} MB is left for models",
                self.available_mb, self.live_headroom_mb
            )
        } else {
            format!(
                "right now {} MB of memory is free and SwarmLLM uses at most \
                 {FREE_RAM_HEADROOM_PCT}% of that ({} MB) so loading a model cannot push \
                 the machine into swap",
                self.available_mb, self.live_headroom_mb
            )
        };
        (
            self.live_headroom_mb,
            format!("{}; {live_note}", self.cap_source()),
        )
    }
}

/// This node's memory bandwidth in GB/s — the figure every "how fast is this
/// machine" answer is derived from.
///
/// A graphics card is looked up by name; a processor-only node reports what
/// `mem_bandwidth::measured_gbps` actually measured on it, because generating a
/// token is bandwidth-bound.
///
/// `None` means the measurement could not be taken, which is a different fact
/// from "slow" and must not be reported as one. What to do about it is the
/// CALLER's policy and the two callers differ on purpose: the capability gossip
/// falls back to a nominal figure so a memory-starved node still advertises
/// something rather than nothing, while `GET /api/admin/stats` reports unknown
/// rather than state a number it did not derive.
///
/// **Why this is one function.** `health::monitor` measured the CPU case and
/// gossiped it, so every peer on the swarm was told a real speed for a
/// processor-only node — while that node's own `/api/admin/stats` answered
/// `null`, because its `match` on `gpu_info` had no `None` arm that asked. The
/// swarm knew a number about the machine that the machine would not state, and
/// anyone diagnosing a slow CPU node from its own dashboard had nothing to read
/// (observed 2026-08-25 on a node 44 minutes into a run). A new surface that
/// wants this figure calls this rather than re-deriving it.
/// Takes the card's NAME rather than a struct, because there are two `GpuInfo`
/// types in this codebase — `inference::executor::GpuInfo` on `SharedState` and
/// `swarmllm_types::GpuInfo` on the wire — and the name is the only thing this
/// needs from either.
pub fn node_memory_bandwidth_gbps(gpu_name: Option<&str>) -> Option<f32> {
    match gpu_name {
        Some(name) => Some(gpu_memory_bandwidth_gbps(name)),
        None => crate::inference::mem_bandwidth::measured_gbps(),
    }
}

/// Lookup table for GPU memory bandwidth in GB/s.
/// Used for bandwidth-based speed estimation (tokens/s ≈ bandwidth / model_size * efficiency).
///
/// **A laptop card is its own part, not its desktop namesake** (2026-11-22). The
/// driver names it "NVIDIA GeForce RTX 4050 Laptop GPU", and a laptop chip of the
/// same number has a narrower bus: an RTX 4090 Laptop reads 576 GB/s against the
/// desktop's 1008, a 4070 Laptop 256 against 504. Before this the table had no
/// laptop arm at all and no RTX 50 series or 4050, so the swarm's two laptop cards
/// that night both fell to the 300 GB/s default: the RTX 5080 Laptop (896) was
/// priced ~3x slow and the RTX 4050 Laptop (192) ~1.6x FAST, and every peer planned
/// over them from those figures. The card's own row is matched before its desktop
/// row, and the more specific name before the less ("5070 TI" before "5070").
/// Prior art: NVIDIA's laptop pages list each 50-series laptop part's bandwidth
/// (5090/5080 896, 5070 Ti 672, 5070/5060/5050 384); PNY's linecard the desktop
/// 50 series (5090 1792, 5080 960, 5070 Ti 896, 5070 672, 5060 Ti 448); the 40-
/// and 30-series laptop rows are bus width × memory speed (4050: 96-bit × 16 Gbps).
/// llamaperf.com's calculator keeps the same kind of table. The rows added then
/// cover only cards our kernels run (`gpu_support::MIN_COMPUTE_CAP`, Ampere and
/// newer); the older rows below stay for the names they already matched.
pub fn gpu_memory_bandwidth_gbps(name: &str) -> f32 {
    let name_upper = name.to_uppercase();
    let laptop = name_upper.contains("LAPTOP")
        || name_upper.contains("MAX-Q")
        || name_upper.contains("MOBILE");
    // Match most specific first
    match () {
        // NVIDIA laptop parts, before the desktop rows that share their number
        _ if laptop && name_upper.contains("5090") => 896.0,
        _ if laptop && name_upper.contains("5080") => 896.0,
        _ if laptop && name_upper.contains("5070") && name_upper.contains("TI") => 672.0,
        _ if laptop && name_upper.contains("5070") => 384.0,
        _ if laptop && name_upper.contains("5060") => 384.0,
        _ if laptop && name_upper.contains("5050") => 384.0,
        _ if laptop && name_upper.contains("4090") => 576.0,
        _ if laptop && name_upper.contains("4080") => 432.0,
        _ if laptop && name_upper.contains("4070") => 256.0,
        _ if laptop && name_upper.contains("4060") => 256.0,
        _ if laptop && name_upper.contains("4050") => 192.0,
        _ if laptop && name_upper.contains("3080") && name_upper.contains("TI") => 512.0,
        _ if laptop && name_upper.contains("3080") => 384.0,
        _ if laptop && name_upper.contains("3070") => 448.0,
        _ if laptop && name_upper.contains("3060") => 336.0,
        _ if laptop && name_upper.contains("3050") => 192.0,
        // NVIDIA consumer - RTX 50 series
        _ if name_upper.contains("5090") => 1792.0,
        _ if name_upper.contains("5080") => 960.0,
        _ if name_upper.contains("5070") && name_upper.contains("TI") => 896.0,
        _ if name_upper.contains("5070") => 672.0,
        _ if name_upper.contains("5060") => 448.0,
        _ if name_upper.contains("5050") => 320.0,
        // NVIDIA data center
        _ if name_upper.contains("H100") => 3352.0,
        _ if name_upper.contains("H200") => 4800.0,
        _ if name_upper.contains("A100") && name_upper.contains("80") => 2039.0,
        _ if name_upper.contains("A100") => 1555.0,
        _ if name_upper.contains("A6000") => 768.0,
        _ if name_upper.contains("A5000") => 768.0,
        _ if name_upper.contains("A4000") => 448.0,
        _ if name_upper.contains("V100") => 900.0,
        _ if name_upper.contains("L40S") => 864.0,
        _ if name_upper.contains("L40") => 864.0,
        _ if name_upper.contains("L4") => 300.0,
        _ if name_upper.contains("T4") => 300.0,
        // NVIDIA consumer - RTX 40 series
        _ if name_upper.contains("4090") => 1008.0,
        _ if name_upper.contains("4080") && name_upper.contains("SUPER") => 736.0,
        _ if name_upper.contains("4080") => 717.0,
        _ if name_upper.contains("4070")
            && name_upper.contains("TI")
            && name_upper.contains("SUPER") =>
        {
            672.0
        }
        _ if name_upper.contains("4070") => 504.0,
        _ if name_upper.contains("4060") && name_upper.contains("TI") => 288.0,
        _ if name_upper.contains("4060") => 272.0,
        // NVIDIA consumer - RTX 30 series
        _ if name_upper.contains("3090") && name_upper.contains("TI") => 1008.0,
        _ if name_upper.contains("3090") => 936.0,
        _ if name_upper.contains("3080") && name_upper.contains("TI") => 912.0,
        _ if name_upper.contains("3080") => 760.0,
        _ if name_upper.contains("3070") && name_upper.contains("TI") => 608.0,
        _ if name_upper.contains("3070") => 448.0,
        _ if name_upper.contains("3060") && name_upper.contains("TI") => 448.0,
        _ if name_upper.contains("3060") => 360.0,
        _ if name_upper.contains("3050") => 224.0,
        // NVIDIA consumer - RTX 20 series
        _ if name_upper.contains("2080") && name_upper.contains("TI") => 616.0,
        _ if name_upper.contains("2080") => 448.0,
        _ if name_upper.contains("2070") => 448.0,
        _ if name_upper.contains("2060") => 336.0,
        // Apple Silicon
        _ if name_upper.contains("M4 MAX") => 546.0,
        _ if name_upper.contains("M4 PRO") => 273.0,
        _ if name_upper.contains("M4") => 120.0,
        _ if name_upper.contains("M3 MAX") => 400.0,
        _ if name_upper.contains("M3 PRO") => 150.0,
        _ if name_upper.contains("M3") => 100.0,
        _ if name_upper.contains("M2 MAX") => 400.0,
        _ if name_upper.contains("M2 PRO") => 200.0,
        _ if name_upper.contains("M2") => 100.0,
        _ if name_upper.contains("M1 MAX") => 400.0,
        _ if name_upper.contains("M1 PRO") => 200.0,
        _ if name_upper.contains("M1") => 68.0,
        // AMD
        _ if name_upper.contains("7900 XTX") => 960.0,
        _ if name_upper.contains("7900 XT") => 800.0,
        _ if name_upper.contains("MI300") => 5300.0,
        _ if name_upper.contains("MI250") => 3277.0,
        // Default: conservative estimate for unknown GPU
        _ => 300.0,
    }
}

/// Estimate tokens/s for a 7B model based on GPU memory bandwidth.
///
/// Formula: tokens/s = memory_bandwidth_GB_s / model_size_GB * efficiency
/// The efficiencies are **measured**, not assumed, through
/// `examples/prefill_bench` — which drives `SplitModel::forward` directly, so
/// there is no HTTP, no speculation and no prefix cache between the number and
/// the thing being measured. Same model, prompt and KV depth on both sides
/// (`qwen2.5-coder-7b-instruct-q4-k-m`, 896-token prompt, ~912 KV, 2026-09-01):
///
/// | | measured | previously advertised |
/// |---|---|---|
/// | Ryzen 7 5800H, 29.9 GB/s measured | **5.26 tok/s** | 1.02 |
/// | RTX 3070 Laptop, 448 GB/s from the table | **35.32 tok/s** | 30.5 |
///
/// **The processor constant was 0.15 and is 5.2x wrong.** A processor reaches
/// ~82% of its memory roofline on decode — corroborated by the pinned 3B
/// baseline (10.44 tok/s, the same 82%) and by the "69% of roofline" figure
/// recorded for CPU decode elsewhere — while 0.15 asserts 15%. So every
/// processor-only node in the swarm advertised about a fifth of what it does,
/// and an Apple M4 Mac mini (69.8 GB/s measured by its own node) claimed 2.38
/// tok/s where it should claim ~12.
///
/// The graphics constant was 0.30 and is close: 0.347 reproduces the
/// measurement. Note the direction — the card was *understated* too, not
/// overstated. An earlier reading of this taken over HTTP said the opposite and
/// was wrong: that path is not a decode measurement, because the n-gram cascade
/// drafts out of the prompt and the prefix cache removes the prefill, and three
/// attempts on one machine gave 20.75, ~50 and ~27 tok/s.
///
/// **Validated on a second machine** (2026-09-01), because a figure measured on
/// one box is not measured. Same model, prompt and KV depth, cross-built and run
/// on the Proxmox node — a different microarchitecture, core count and memory
/// generation:
///
/// | machine | bandwidth | measured | roofline | fraction |
/// |---|---|---|---|---|
/// | Ryzen 7 5800H, Zen 3, 8 cores | 29.9 GB/s | 10.44 tok/s | 12.76 | **0.818** |
/// | i5-10500T, Comet Lake, 6 cores | 23.5 GB/s | 8.97 tok/s | 10.03 | **0.895** |
///
/// (a 3B Q4_K_M, 2.344 GB/token — the model differs from the 7B above, which is
/// the point: the fraction of roofline is the machine's property, not the
/// model's.) The smaller machine sits *higher*, which is what the mechanism
/// predicts — fewer cores means more thoroughly bandwidth-bound, so closer to
/// the ceiling. **0.75 is therefore conservative on both**, deliberately: this
/// figure attracts work, so erring low costs a little routing and erring high
/// costs a request.
///
/// **Confidence still differs between the two constants.** The processor figure
/// now has two machines and three model/size combinations behind it. The
/// graphics figure is **one card**; treat its third digit as unearned.
///
/// **The processor's figure is now the decode kernel's, at 0.80 (2026-12-07,
/// #493).** The probe stopped summing a buffer and times the machine's own
/// Q4_K × Q8_K dot (`mem_bandwidth`), because the sum ranked a machine whose
/// cores run out first above what it decodes. Both machines again, best of 5,
/// each node stopped, against a 7B Q4_K_M decode:
///
/// | machine | kernel probe | decode | fraction |
/// |---|---|---|---|
/// | Ryzen 7 5800H | 41.5 GB/s | 8.02 tok/s (4 threads), 35.3 GB/s | **0.85** |
/// | i5-10500T | 23.8 GB/s | ~4.4-4.9 tok/s (hop reports), ~19.5-21.4 | **0.82-0.90** |
///
/// (The sum read 37.5 and 31.6 there: 0.94 and 0.62-0.68.) 0.80 sits under
/// both, as 0.75 sat under the sum's fractions before.
///
/// **The graphics constant went stale when card decode got faster (2026-10-06,
/// FUTURE_WORK #225).** Own stream and pipelined CUDA graphs (default on since
/// 2026-09-30) took the same card at the same shape from 35.32 to **59.53
/// tok/s** — re-measured with the harness below on a `--features cuda` release
/// build, live node stopped, two runs of three, identical best (16.8 ms/token
/// at ~912 KV): 0.585 of the roofline. 0.35 had every card advertising ~60% of
/// what it does — a tester's RTX 3060 advertised 28.64 tok/s and decoded an
/// 8B Q4 at ~60. **0.55**, like the processor's 0.80, sits deliberately under
/// the measurement. The tester's figure came over HTTP and is not calibration
/// data; it only agrees the old constant was low.
///
/// **Re-measured 2026-11-24 (FUTURE_WORK #493): 0.55 stands.** The same harness
/// and card, graphs captured: 58.1-58.9 tok/s at ~912 KV (17.0-17.2 ms/token),
/// 55.1 at ~1,864 — 0.54-0.585 of the roofline. A node's own reply reads faster
/// (the release check's summary: 14.0-14.2 ms/token at a 1,811-token prompt)
/// because prompt lookup (`ngram_lookup`) copies the document's phrases, several
/// tokens a forward. That is real for a reply, but it is not the cost of a
/// forward, which is what this figure prices — guessing is priced on its own.
/// Never calibrate this constant from a reply's tok/s (gotcha #1137).
/// Prior art: llamaperf.com's calculator is this formula, calibrated to 0.74-0.79
/// against llama.cpp's scoreboards (token generation from an empty cache);
/// llama.cpp itself writes this shape at ~61 tok/s on this card, 0.60.
///
/// Re-measure with:
/// ```text
/// SWARM_BENCH_MODEL=<7B Q4 dir> SWARM_BENCH_PROMPT=896 SWARM_BENCH_DECODE=32 \
/// SWARM_BENCH_REPS=3 [SWARM_BENCH_DEVICE=cuda] ./target/release/examples/prefill_bench
/// ```
/// A release build is required on both sides — an unoptimised one measures its
/// own loop (gotcha #427) — and the CUDA arm needs `--features flash-attn`,
/// which the harness enforces rather than silently reporting processor timings.
pub fn estimate_tokens_per_sec_7b(bandwidth_gbps: f32, is_gpu: bool) -> f32 {
    // Fraction of the memory roofline decode actually achieves. A card is
    // *less* efficient per byte than a processor at batch 1, because one query
    // row cannot fill it and the per-layer kernel launches dominate — which is
    // the opposite of what the old pair of constants asserted.
    let efficiency = if is_gpu { 0.55 } else { 0.80 };
    bandwidth_gbps / MODEL_SIZE_7B_Q4_GB * efficiency
}

/// The reference model every node's speed is stated for (~4.4 GB, a 7B
/// Q4_K_M), in decimal GB like the bandwidth it divides. The route planner
/// prices another model's layer against this one's
/// (`scheduler::layer_work_from_bytes`, #250), so the two stay one number.
pub const MODEL_SIZE_7B_Q4_GB: f32 = 4.4;

/// What THIS node would manage on a 7B Q4 — the same figure every peer gossips
/// about itself in `NodeCapability.est_tokens_per_sec_7b`, derived the same way.
///
/// `None` means the bandwidth could not be established, which is a different
/// fact from "slow"; what to do about it stays the caller's policy, exactly as
/// it is for [`node_memory_bandwidth_gbps`] (the capability gossip substitutes
/// a nominal figure so a node still advertises something; `/api/admin/stats`
/// reports unknown rather than state a number it did not derive).
///
/// **Why this exists.** Two scheduler sites derived the local node's speed from
/// `gpu_info` alone — `.map(|g| …gpu_memory_bandwidth_gbps…).unwrap_or(0.0)` —
/// so a processor-only node reported its OWN speed as zero. Both consumers read
/// zero as *unknown* and substitute a generic constant (`UNKNOWN_COMPUTE_MS`;
/// the parallax allocator documents 0 as "treats as average"), so the one node
/// whose speed we can actually measure was priced with a guess while every
/// remote peer was priced with a real gossiped figure. That is the same missing
/// `None` arm [`node_memory_bandwidth_gbps`] was written to close for
/// `/api/admin/stats`; these two sites were not updated with it.
pub fn node_tokens_per_sec_7b(gpu_name: Option<&str>) -> Option<f32> {
    node_memory_bandwidth_gbps(gpu_name)
        .map(|bw| estimate_tokens_per_sec_7b(bw, gpu_name.is_some()))
}

/// Compute the optimal shard window for a model given VRAM budget.
///
/// Returns the shard indices that fit within the budget, in order. Always
/// prefers `ends` — the parts a reply starts and finishes on
/// (`split::parts_at_the_ends`: part 0, the last layer's and the head's, which
/// may be two parts, #408) — for "boomerang" local inference, then fills the
/// remaining budget with the parts after the first.
///
/// Returns None if not even one part fits.
pub fn compute_optimal_shard_window(
    shard_count: u32,
    ends: &[u32],
    shard_vram_each_mb: u64,
    vram_budget_mb: u64,
) -> Option<Vec<u32>> {
    if shard_count == 0 || shard_vram_each_mb == 0 {
        return None;
    }

    let shards_that_fit = (vram_budget_mb / shard_vram_each_mb) as u32;
    if shards_that_fit == 0 {
        return None;
    }

    // If all shards fit, load everything
    if shards_that_fit >= shard_count {
        return Some((0..shard_count).collect());
    }

    if shard_count == 1 {
        return Some(vec![0]);
    }

    // The ends first, as far as they fit (part 0 leads them), then the parts
    // after the first.
    let mut selected: Vec<u32> = Vec::new();
    let candidates = ends
        .iter()
        .copied()
        .filter(|&i| i < shard_count)
        .chain(1..shard_count);
    for i in candidates {
        if selected.len() as u32 >= shards_that_fit {
            break;
        }
        if !selected.contains(&i) {
            selected.push(i);
        }
    }

    selected.sort_unstable();
    Some(selected)
}

/// Compute the total VRAM available across the entire network (all peers + local node).
pub fn global_pool_vram_mb(shared: &SharedState) -> u64 {
    let mut total = 0u64;

    // Local GPU -- use gpu_info if available, fallback to nvidia-smi
    total += local_vram_mb(shared);

    // Private mode: only count allowed nodes' VRAM
    let allowed_set = crate::pool::scope::allowed_node_set(shared);

    for peer in shared.peer_registry.iter() {
        // In private mode, skip peers outside the allowed set
        if let Some(ref allowed) = allowed_set {
            if !allowed.contains(peer.key()) {
                continue;
            }
        }
        if let Some(ref cap) = peer.capability {
            if let Some(ref gpu) = cap.gpu {
                total += gpu.vram_total_mb;
            }
        }
    }

    total
}

/// How long a reading of the card must have been stuck before placement
/// treats the driver as not answering ([`graphics_driver_not_answering`]). One slow answer
/// is not a reset: in the v0.3.230 gate (Windows up 151 h, gotcha #802) the
/// node's call outlived its 10 s bound while a 9B model's worker handed back
/// 5.3 GB, the driver answered again within seconds, and the next model — one
/// that fits only on the card — was sent to the processor and refused for lack
/// of memory. Windows detects a hung card after `TdrDelay` (2 s) and gives
/// threads `TdrDdiDelay` (5 s) to leave the driver (Microsoft, "TDR registry
/// keys"); a real reset that morning held `nvidia-smi` 4-8 s, the one this
/// exists for (2026-10-04) 14 minutes. Like a health probe's failure threshold,
/// the condition must persist before it is acted on: a worker that meets a
/// short stall waits it out on the card.
#[cfg(feature = "candle-cuda")]
const DRIVER_NOT_ANSWERING_AFTER: std::time::Duration = std::time::Duration::from_secs(60);

/// A program asked for a reading, with a bound on how long the asker waits and
/// never two copies running at once. Its callers are the metered-connection
/// readings (`daemon::metered`, Linux and Windows); the card is read through
/// NVML since #490, so a macOS build has none.
#[cfg(any(target_os = "linux", windows, test))]
pub(crate) struct BoundedCommand {
    program: &'static str,
    timeout: std::time::Duration,
    /// The copy that outlived `timeout`, and when it started, while it still
    /// runs. While it does, whatever it asks is still not answering;
    /// starting another would only
    /// add one more process waiting on it, so the next reading is `None` at
    /// once. The lock is held for the whole run, so calls never overlap.
    unanswered: std::sync::Mutex<Option<(std::process::Child, std::time::Instant)>>,
}

#[cfg(any(target_os = "linux", windows, test))]
impl BoundedCommand {
    pub(crate) const fn new(program: &'static str, timeout: std::time::Duration) -> Self {
        Self {
            program,
            timeout,
            unanswered: std::sync::Mutex::new(None),
        }
    }

    /// What the program printed — `None` when it is not installed, fails, does
    /// not answer within the bound, or a previous copy still has not. Meant for
    /// queries that print a line or two, so the pipe never fills before it exits.
    ///
    /// **The wait never holds a runtime worker** (FUTURE_WORK #244): it runs
    /// under [`crate::inference::executor::without_starving_the_runtime`], which
    /// hands the worker's queue to another thread for the duration. Run on the
    /// worker itself, a 2-6 s `nvidia-smi` — common on WSL while the card is
    /// busy — parked every task queued behind it, and Tokio's slot for the task
    /// woken last cannot be stolen by another worker (tokio 1.53
    /// `runtime/config.rs`, "this LIFO slot is not currently stealable"). On the
    /// 12h split rig the network task sat there: no swarm event and no command
    /// for 2.4-4.1 s, matched to the millisecond by an `nvidia-smi` child's life
    /// and one worker thread's `clock_nanosleep` (2026-10-12,
    /// `thread_sample2.py`). The lock is inside it too: a second caller waits
    /// for the first's whole run. (The card is read through `nvml` since
    /// #490, under the same rule.)
    pub(crate) fn run(&self, args: &[&str]) -> Option<String> {
        crate::inference::executor::without_starving_the_runtime(|| self.run_here(args))
    }

    fn run_here(&self, args: &[&str]) -> Option<String> {
        use std::io::Read as _;
        let mut unanswered = self.unanswered.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((child, since)) = unanswered.as_mut() {
            if let Ok(None) = child.try_wait() {
                return None;
            }
            tracing::info!(
                program = self.program,
                stalled_secs = since.elapsed().as_secs(),
                "answers again after a stall"
            );
            *unanswered = None;
        }
        let mut child = std::process::Command::new(self.program)
            .args(args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .ok()?;
        let started = std::time::Instant::now();
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    let mut out = String::new();
                    child.stdout.take()?.read_to_string(&mut out).ok()?;
                    return status.success().then_some(out);
                }
                Ok(None) if started.elapsed() < self.timeout => {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Ok(None) => {
                    // A process blocked in the driver dies only once the driver
                    // answers; one stuck anywhere else dies now.
                    let _ = child.kill();
                    tracing::warn!(
                        program = self.program,
                        timeout_secs = self.timeout.as_secs(),
                        "did not answer; its readings count as unknown until it answers again"
                    );
                    *unanswered = Some((child, started));
                    return None;
                }
                Err(_) => return None,
            }
        }
    }
}

/// Is the graphics driver not answering right now — a reading of the card
/// that outlived its bound (`nvml::READING_TIMEOUT`) still waiting on it, and
/// for at least [`DRIVER_NOT_ANSWERING_AFTER`]? While it is, a worker started on the card
/// blocks in its own context creation, for as long as a reset takes (14 minutes
/// on 2026-10-04, FUTURE_WORK #220), so the pool puts new workers on the
/// processor (`CpuReason::DriverNotAnswering`). A shorter stall is waited out
/// on the card. A build that cannot drive a card never places on one, so it
/// never asks.
#[cfg(feature = "candle-cuda")]
pub(crate) fn graphics_driver_not_answering() -> bool {
    fault_driver_not_answering() || super::nvml::still_not_answering(DRIVER_NOT_ANSWERING_AFTER)
}

/// `SWARMLLM_FAULT_DRIVER_NOT_ANSWERING=1`: report the graphics driver as not
/// answering, as it is mid-reset. A reset cannot be caused on demand, nor a
/// reading stuck in the driver. Unset in production; read once.
#[cfg(feature = "candle-cuda")]
fn fault_driver_not_answering() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SWARMLLM_FAULT_DRIVER_NOT_ANSWERING").is_ok_and(|v| v.trim() == "1")
    })
}

/// Local VRAM in MB: the card the daemon described at startup, else the
/// driver's own reading.
pub fn local_vram_mb(shared: &SharedState) -> u64 {
    if let Some(ref gpu) = shared.gpu_info {
        return gpu.vram_total_mb;
    }
    detect_gpu().1.unwrap_or(0)
}

/// The first card's name and total memory, for the callers that only need to
/// know what card is present (a view over [`detect_gpu_with_used`]).
pub(crate) fn detect_gpu() -> (Option<String>, Option<u64>) {
    let (name, total, _used) = detect_gpu_with_used();
    (name, total)
}

/// The first card's name, total and live used memory in MB, from ONE reading
/// through the NVML session (`nvml`, #490).
///
/// One reading rather than two: `/api/admin/stats`'s no-card branch once asked
/// for the name and total with one `nvidia-smi` and the usage with another —
/// two process spawns per dashboard poll, on a path #417 had cut from 273 ms to
/// 6.1 ms — and two readings sample different instants, which is why
/// [`query_gpu_vram_free_mb`] reads its pair together too.
///
/// Only reached on a machine that has a card but runs a build without CUDA,
/// so `gpu_info` is `None` while the driver still answers. Missing usage is not
/// a failure of the whole reading: the name still says which card is present,
/// and the caller treats `None` as unknown.
pub(crate) fn detect_gpu_with_used() -> (Option<String>, Option<u64>, Option<u64>) {
    match super::nvml::first_card_name_and_memory() {
        Some((name, memory)) if !name.is_empty() => (
            Some(name),
            memory.map(|m| m.total_mb),
            memory.map(|m| m.used_mb),
        ),
        _ => (None, None, None),
    }
}

/// The first card's CUDA compute capability.
///
/// Asked exactly once, at startup, and only by CUDA builds: a build with no
/// CUDA kernels has no capability floor to compare against.
///
/// `None` means "could not tell", never "too old": no library, an old driver
/// or a reading that did not answer all land here, and
/// [`crate::daemon::gpu_support`]'s callers must leave the GPU alone in that
/// case. A working card sent to the processor because a reading misbehaved
/// would be a worse bug than the one the probe exists to prevent.
#[cfg(feature = "candle-cuda")]
pub(crate) fn detect_gpu_compute_cap() -> Option<(u32, u32)> {
    super::nvml::first_card_compute_capability()
}

/// The first card's memory in use, in MB: `nvidia-smi`'s `memory.used`
/// (NVML's `_v2` figure). `None` when the driver cannot say.
pub(crate) fn query_gpu_vram_used() -> Option<u64> {
    super::nvml::first_card_memory().map(|m| m.used_mb)
}

/// The first card's free memory in MB: total less used, from one reading, so
/// it accounts for everything already resident — other processes, and any
/// model this daemon already loaded. One reading because two would sample
/// different instants, and subtracting two racing samples can go negative.
/// (The driver's own reserve — 174 MB of 8 GB here — is not taken off, as it
/// was not when `nvidia-smi` gave these figures; FUTURE_WORK #490.)
///
/// Read by the card budget (`compute_vram_budget`), the capability broadcast
/// and the split loader. `None` when the driver cannot say, which every caller
/// must treat as "unknown", never as "zero".
pub(crate) fn query_gpu_vram_free_mb() -> Option<u64> {
    super::nvml::first_card_memory().map(|m| m.total_mb.saturating_sub(m.used_mb))
}

/// [`query_gpu_vram_free_mb`], or what CUDA last said where NVIDIA's library gives
/// no reading (`card_by_cuda`, up to a minute old): what this node's card budget
/// and its word to the swarm are made of. A wait for memory to come back asks the
/// library alone, for it needs this moment's figure.
pub(crate) fn card_free_mb() -> Option<u64> {
    card_memory_now_or_lately().map(|m| m.total_mb.saturating_sub(m.used_mb))
}

/// The memory in use behind [`card_free_mb`].
pub(crate) fn card_used_mb() -> Option<u64> {
    card_memory_now_or_lately().map(|m| m.used_mb)
}

fn card_memory_now_or_lately() -> Option<super::nvml::CardMemory> {
    let read = super::nvml::first_card_memory();
    #[cfg(feature = "candle-cuda")]
    // A driver that does not answer one of them answers neither.
    if read.is_none() && !super::nvml::still_not_answering(std::time::Duration::ZERO) {
        return super::card_by_cuda::memory();
    }
    read
}

/// `swarmllm card-memory`: what the card holds, asked of CUDA by a program that
/// ends (`card_by_cuda`).
pub fn tell_the_cards_memory() -> std::io::Result<()> {
    #[cfg(feature = "candle-cuda")]
    return super::card_by_cuda::tell();
    #[cfg(not(feature = "candle-cuda"))]
    Err(std::io::Error::other("this build drives no card"))
}

/// Estimate the memory a segment (layer range) takes in `scope`'s memory, by
/// scaling the whole model's estimate by the fraction of layers covered.
///
/// **The scope decides which tensors count**, so it is required: the card
/// holds no host-resident table (`split::host_resident` — Gemma 4's per-layer
/// token table, #297), so `GraphicsMemory` prices `card_weight_bytes`; a node
/// with no card keeps every tensor in its own memory, so `AllResident` prices
/// the whole file. Pricing the no-card budget by the card's share let a Gemma 4
/// E2B register at ~1,667 MB under a cap its ~3.6 GB load then overshot.
pub(super) fn estimate_segment_mb(
    manifest: &crate::types::ModelManifest,
    layer_start: usize,
    layer_end: usize,
    scope: crate::daemon::state::MemoryScope,
) -> u64 {
    let weight_bytes = match scope {
        crate::daemon::state::MemoryScope::GraphicsMemory => card_weight_bytes(manifest),
        crate::daemon::state::MemoryScope::AllResident => manifest.total_size_bytes,
    };
    // The same 15% over the weights either way, as the whole-file figure always had.
    let full_mb = estimate_card_vram_mb(held_in_memory(manifest, weight_bytes));
    let total_layers = manifest.num_layers as usize;
    if total_layers == 0 {
        return full_mb;
    }
    let fraction = (layer_end - layer_start) as f64 / total_layers as f64;
    (full_mb as f64 * fraction).ceil() as u64
}

/// Compute the VRAM budget from SharedState for passing to `check_and_load_model`.
/// How large a model this node could host right now, in BYTES, on whichever
/// device would actually run it — the card when there is a usable one, system
/// RAM otherwise.
///
/// **The memory sibling of [`node_tokens_per_sec_7b`], and it exists for the
/// same reason** (gotcha #483). Asking `gpu_info` alone and folding the absent
/// case into zero is not "this node has no room" — it is "this node has no
/// card", which is a different fact and describes every processor-only machine
/// this project supports. Model discovery did exactly that: every
/// `fits_*` flag was gated on `available_vram_bytes > 0`, so on a CPU-only node
/// nothing ever fitted, and the frontend's "only show what fits" filter — on by
/// default — hid **every result of every search**, including the "Set this up"
/// button on the node's own wishlist.
///
/// `None` means unknowable and must never be read as zero. A caller that has to
/// produce a boolean should treat it as "do not exclude", the same contract
/// `max_hostable_layers` carries.
pub fn node_model_budget_bytes(shared: &crate::daemon::SharedState) -> Option<u64> {
    node_model_budget_mb(shared).map(|mb| mb.saturating_mul(1024 * 1024))
}

/// Will this node's models be loaded onto a graphics card?
///
/// "Has a GPU" must mean "the GPU will actually run the models", not merely
/// that one is installed — the same distinction `ram_budget_now` draws, and
/// routed through the canonical placement mapping so it cannot drift from
/// where models are really loaded.
pub fn models_go_to_the_card(shared: &crate::daemon::SharedState) -> bool {
    shared.gpu_info.is_some()
        && !crate::daemon::shard_loader::force_cpu_for(shared.config.inference.gpu_layers)
}

/// The system-memory budget alone, and `None` on a node whose models go to a
/// card — where free VRAM is the figure that answers, and is reported on its
/// own. Consumed by the capability broadcast, which must not advertise a
/// graphics budget in a field named for system memory.
pub fn node_ram_model_budget_mb(shared: &crate::daemon::SharedState) -> Option<u64> {
    if models_go_to_the_card(shared) {
        return None;
    }
    node_model_budget_mb(shared)
}

/// [`node_model_budget_bytes`] in MB, which is the unit most callers hold —
/// the SWARM's figure: the card's budget on a node whose models go to a card,
/// else the machine memory under the contribution level's cap. What the owner
/// may run here is [`owners_model_budget_mb`].
pub fn node_model_budget_mb(shared: &crate::daemon::SharedState) -> Option<u64> {
    if models_go_to_the_card(shared) {
        compute_vram_budget(shared)
    } else {
        ram_room_now_mb(
            shared,
            crate::inference::process_pool::Requester::Swarm(None),
        )
    }
}

/// What this computer may give ONE model of its OWNER's — the figure the model
/// search marks "Runs locally" by, and the "Running now" list's `fits_here`.
/// Two differences from [`node_model_budget_mb`], which is the swarm's: the
/// machine memory is weighed against the owner's cap, never the contribution
/// level's (#266); and on a computer whose models go to a card, the room the
/// loader would give a card/processor split's processor share counts beside
/// the card's, as the spawn charges it (`process_pool::ram_charged_share`).
/// Judged by the card alone, a 6.6 GB model this laptop runs whole read "Host
/// parts" at the Minimal contribution level (FUTURE_WORK #438).
pub fn owners_model_budget_mb(shared: &crate::daemon::SharedState) -> Option<u64> {
    let owner = crate::inference::process_pool::Requester::Owner;
    if !models_go_to_the_card(shared) {
        return ram_room_now_mb(shared, owner);
    }
    let card = compute_vram_budget(shared)?;
    let beside = if hybrid_offload_off() {
        0
    } else {
        ram_room_now_mb(shared, owner).unwrap_or(0)
    };
    Some(card.saturating_add(beside))
}

/// The machine memory a NEW model may take right now, weighed as `requester`'s
/// request: its cap less what is committed, and never more than the machine
/// absorbs without swapping. The one arithmetic behind both node budgets and
/// [`node_machine_room_beside_card_mb`].
fn ram_room_now_mb(
    shared: &crate::daemon::SharedState,
    requester: crate::inference::process_pool::Requester,
) -> Option<u64> {
    let budget = ram_budget_now(shared)?.judging(requester);
    Some(
        budget
            .cap_mb
            .saturating_sub(shared.model_process_pool.ram_committed_mb())
            .min(budget.live_headroom_mb),
    )
}

/// The A/B switch that stops the loader splitting a model across the card and
/// the processor — the one reading of `SWARMLLM_HYBRID_OFFLOAD` (the pool asks it
/// too, through `process_pool::hybrid_offload_on`).
pub(crate) fn hybrid_offload_off() -> bool {
    std::env::var("SWARMLLM_HYBRID_OFFLOAD").as_deref() == Ok("0")
}

/// The most memory this node could EVER give one model — the figure behind
/// `NodeCapability::model_memory_ceiling_mb`, which a coordinator never plans
/// past. An upper bound by construction, because a ceiling set too low would
/// refuse routes this node would accept:
///
/// - models on the processor: the RAM cap admission refuses past
///   (`RamBudget::cap_mb` — `resources.max_ram_mb`, or what it auto-sized to);
/// - models on a card: the whole card plus the SWARM's RAM cap. The loader
///   splits a model the card cannot hold across the card and the processor,
///   and the processor's share is admitted against the RAM cap of whoever
///   asked (`process_pool::ram_charged_share`, #264, #266) — for every reader
///   of this figure, a peer (`Requester::Swarm`, `RamBudget::cap_mb`), or
///   coverage judging what this node carries for the swarm.
///
/// It was the card plus the whole machine's memory, from before #264 charged
/// that share to anything: a 12 GB card on a machine whose owner gives the
/// swarm 24 GB advertised room for all 80 layers of a 70B, where no peer's
/// request could ever be given more than ~66 (2026-10-25, FUTURE_WORK #344).
pub fn node_model_memory_ceiling_mb(shared: &crate::daemon::SharedState) -> Option<u64> {
    let ram = ram_budget_now(shared)?;
    if models_go_to_the_card(shared) {
        let card = shared.gpu_info.as_ref()?.vram_total_mb;
        return Some(card.saturating_add(ram.cap_mb));
    }
    Some(ram.cap_mb)
}

/// The figure behind `NodeCapability::machine_room_beside_card_mb`: on a node
/// whose models go to a card, the system memory a segment's processor share
/// may take now — the swarm's RAM cap (the peer asking is the swarm, #266)
/// less what is committed, and never more than the machine absorbs without
/// swapping — the same arithmetic as [`node_model_budget_mb`]'s processor
/// branch, which is what the spawn's processor admission weighs a split's
/// share against (`process_pool::ram_charged_share`). `None` without a card in
/// use, and where the loader does not split a model across the two
/// (`SWARMLLM_HYBRID_OFFLOAD=0`).
pub fn node_machine_room_beside_card_mb(shared: &crate::daemon::SharedState) -> Option<u64> {
    if !models_go_to_the_card(shared) || hybrid_offload_off() {
        return None;
    }
    ram_room_now_mb(
        shared,
        crate::inference::process_pool::Requester::Swarm(None),
    )
}

/// This machine's processor speed in 7B reference tokens a second — what its
/// memory delivers (generating a token is bandwidth-bound), or a deliberately
/// modest nominal when that cannot be measured
/// (`mem_bandwidth::UNMEASURABLE_FALLBACK_GBPS`). The figure a node without a
/// card advertises, and a card node states beside its card's
/// (`NodeCapability::processor_tokens_per_sec_7b`).
pub fn processor_tokens_per_sec_7b() -> f32 {
    let gbps = node_memory_bandwidth_gbps(None)
        .unwrap_or(crate::inference::mem_bandwidth::UNMEASURABLE_FALLBACK_GBPS);
    estimate_tokens_per_sec_7b(gbps, false)
}

/// The figure behind `NodeCapability::card_room_mb`: on a node whose models
/// go to a card, the card memory a NEW model's load is admitted against now —
/// the card budget the spawn reads ([`compute_vram_budget`], from the free
/// reading `free_mb` the capability already took) less what this node's own
/// workers have committed there, as `ModelProcessPool::split_against` and the
/// card's admission weigh it. `None` without a card in use or a reading.
/// What a peer's planner weighs a range this node must LOAD against, through
/// the spawn's own rungs (`scheduler::cold_load_rooms` →
/// `ModelProcessPool::fresh_load_room`, #483 (b) D1).
pub fn node_card_room_mb(shared: &crate::daemon::SharedState, free_mb: Option<u64>) -> Option<u64> {
    if !models_go_to_the_card(shared) {
        return None;
    }
    let budget = vram_budget_given_free(shared, Some(free_mb?))?;
    Some(budget.saturating_sub(shared.model_process_pool.vram_committed_mb()))
}

/// How long the least other programs held on the card stands for
/// [`node_card_budget_mb`]: an evening's game does not shrink the runs
/// planned for the card, and a program that now holds more for good is
/// believed within this.
const OTHER_PROGRAMS_LOW_FOR: std::time::Duration = std::time::Duration::from_secs(6 * 3600);

/// The least other programs held on the card within `window` of `now`, given
/// the last such reading (`prev`, with when it was taken) and the reading now:
/// a lower or equal reading, or one after the last has stood `window`, replaces it.
fn least_lately(
    prev: Option<(u64, std::time::Instant)>,
    reading: u64,
    now: std::time::Instant,
    window: std::time::Duration,
) -> (u64, std::time::Instant) {
    match prev {
        Some((least, at)) if reading > least && now.saturating_duration_since(at) < window => {
            (least, at)
        }
        _ => (reading, now),
    }
}

/// How long this node's own card charge must stand unchanged before a reading
/// of other programs counts toward [`OTHER_PROGRAMS_LOW_FOR`]'s least. A load
/// is charged its whole estimate at admission (`ModelProcessPool::admit_to_gpu`)
/// before it allocates anything, so `used − committed` reads near 0 for the
/// load's length, and a least held for hours would keep that moment
/// (review 2026-11-30). Prior art: the kubelet's
/// `eviction-pressure-transition-period` (5 min) — a node condition changes
/// only once its signal has held that long, so a moment does not flip it.
const CHARGES_SETTLE_FOR: std::time::Duration = std::time::Duration::from_secs(5 * 60);

/// What [`node_card_budget_mb`] keeps between readings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct OtherProgramsLow {
    /// The least other programs held while the charges were settled, and when
    /// ([`least_lately`]).
    least: Option<(u64, std::time::Instant)>,
    /// This node's own card charge at the last reading, and since when it has
    /// stood.
    charged: Option<(u64, std::time::Instant)>,
}

/// The other programs a card budget is read with, given the last state, the
/// reading now (`used − committed`) and this node's card charge now: the
/// least within [`OTHER_PROGRAMS_LOW_FOR`] of the readings taken once the
/// charge had stood [`CHARGES_SETTLE_FOR`]; the reading now where there is
/// none, as the spawn's budget reads it.
fn other_programs_low(
    last: OtherProgramsLow,
    reading: u64,
    charged_mb: u64,
    now: std::time::Instant,
) -> (u64, OtherProgramsLow) {
    let since = match last.charged {
        Some((mb, at)) if mb == charged_mb => at,
        _ => now,
    };
    let settled = now.saturating_duration_since(since) >= CHARGES_SETTLE_FOR;
    let least = if settled {
        Some(least_lately(
            last.least,
            reading,
            now,
            OTHER_PROGRAMS_LOW_FOR,
        ))
    } else {
        last.least
    }
    .filter(|&(_, at)| now.saturating_duration_since(at) < OTHER_PROGRAMS_LOW_FOR);
    let next = OtherProgramsLow {
        least,
        charged: Some((charged_mb, since)),
    };
    (least.map_or(reading, |(mb, _)| mb), next)
}

/// The figure behind `NodeCapability::card_budget_mb`: on a node whose models
/// go to a card, the most of it they may hold — the spawn's card budget
/// ([`vram_budget_given_free`]'s arithmetic, the contribution reserve kept
/// back) with the least other programs held on the card over the last
/// [`OTHER_PROGRAMS_LOW_FOR`] while its own charges stood settled
/// ([`other_programs_low`]), nothing taken off for this node's own models.
/// What card ranges and chains size this card's run of parts by
/// (`near_chain::Devices::of`); a capacity read at its best, as
/// `GoodputEstimator` reads a link (Kubernetes' node Allocatable is the same
/// split from `card_room_mb`'s "room now"). `None` without a card in use or a
/// reading.
pub fn node_card_budget_mb(
    shared: &crate::daemon::SharedState,
    free_mb: Option<u64>,
) -> Option<u64> {
    static LOW: std::sync::Mutex<OtherProgramsLow> = std::sync::Mutex::new(OtherProgramsLow {
        least: None,
        charged: None,
    });
    if !models_go_to_the_card(shared) {
        return None;
    }
    let gpu_total = shared.gpu_info.as_ref()?.vram_total_mb;
    let charged = shared.model_process_pool.vram_committed_mb();
    let others_now = gpu_total.saturating_sub(free_mb?).saturating_sub(charged);
    let others = {
        let mut low = LOW.lock().unwrap_or_else(|p| p.into_inner());
        let (others, next) =
            other_programs_low(*low, others_now, charged, std::time::Instant::now());
        *low = next;
        others
    };
    shared
        .cfg()
        .resources
        .inference_vram_budget_mb(gpu_total, Some(others), shared.contribution())
}

pub fn compute_vram_budget(shared: &crate::daemon::SharedState) -> Option<u64> {
    vram_budget_given_free(shared, card_free_mb())
}

/// [`compute_vram_budget`] from a free reading already taken (`None`:
/// unreadable, read as nothing else on the card) — the one arithmetic behind
/// the spawn's card budget and the room this node advertises for a new load.
fn vram_budget_given_free(
    shared: &crate::daemon::SharedState,
    free_mb: Option<u64>,
) -> Option<u64> {
    let gpu_total = shared
        .gpu_info
        .as_ref()
        .map(|g| g.vram_total_mb)
        .unwrap_or(0);
    // The LIVE config, not the boot snapshot. `max_gpu_vram_mb` is the escape
    // hatch for exactly the situation where this matters — a model that does
    // not fit the default fraction of the card — and reading the startup value
    // meant raising it in Settings saved, answered "ok", wrote the new number
    // to disk, and changed nothing until the daemon restarted.
    //
    // Measured on this machine 2026-08-24: `max_gpu_vram_mb = 7000` on disk,
    // the running daemon still reporting a 4095 MB budget, an 8B model needing
    // 6033 MB refused, and the card 88% empty (832 MB used of 8192). The model
    // ran on the processor at 1.0 tok/s instead.
    //
    // Same lesson as gotcha #281, and the sibling `ram_budget_now` was given
    // exactly this treatment in August (gotcha #362) while this one was left
    // on the snapshot.
    // What OTHER programs are holding on the card right now: the used total,
    // less what our own workers have already reserved. Passing our own models'
    // memory through here would charge for them twice, since the caller weighs
    // this budget against `committed + estimated`.
    let other_process_mb = free_mb.map(|free| {
        let used_total = gpu_total.saturating_sub(free);
        used_total.saturating_sub(shared.model_process_pool.vram_committed_mb())
    });
    shared.cfg().resources.inference_vram_budget_mb(
        gpu_total,
        other_process_mb,
        shared.contribution(),
    )
}

/// The most [`compute_vram_budget`] could ever answer: the same budget with no
/// other program holding any of the card. Asks the live config and nothing
/// else — no `nvidia-smi` — so the promotion check can dismiss a model larger
/// than the card could ever give before it reads the card
/// (`process_pool::PromotionInputs::ceiling_mb`).
pub fn vram_budget_ceiling(shared: &crate::daemon::SharedState) -> Option<u64> {
    let gpu_total = shared.gpu_info.as_ref()?.vram_total_mb;
    shared
        .cfg()
        .resources
        .inference_vram_budget_mb(gpu_total, Some(0), shared.contribution())
}

/// Percentage of *currently free* system RAM a configured budget may claim.
///
/// The memory twin of the storage budget's free-disk clamp
/// (`auto_manage::FREE_DISK_RESERVE_PCT`): a configured ceiling is a ceiling,
/// not a promise the memory exists. The operating system and every other
/// process on the box need headroom to keep running, and the failure mode when
/// they do not get it is swapping — which degrades the whole machine rather
/// than just this daemon.
pub const FREE_RAM_HEADROOM_PCT: u64 = 70;

/// Effective system-RAM budget for CPU model loading, in MB.
///
/// The cap and its source, for the startup log and the no-provider fallback.
/// Admission itself uses [`ram_budget_now`] every time, so the anti-swap clamp
/// is judged against memory free NOW rather than at startup. `None` means "do
/// not judge": no cap could be derived — a limit must never be invented from a
/// failed measurement.
pub fn compute_ram_budget(shared: &crate::daemon::SharedState) -> Option<(u64, String)> {
    let b = ram_budget_now(shared)?;
    Some((b.cap_mb, b.cap_source()))
}

/// Machine memory right now: `(total_mb, available_mb)`, as this process may
/// use it — a container's limit included (`daemon::machine_memory`). Cheap
/// enough to call at every admission.
pub fn system_memory_mb() -> (u64, u64) {
    crate::daemon::machine_memory::machine_memory_mb()
}

/// The live RAM budget: the cap from the CURRENT config (so a Settings change
/// applies at once) and the anti-swap headroom from what is free right now.
/// `None` means "do not judge": no cap could be derived (unreadable total with
/// no configured value).
pub fn ram_budget_now(shared: &crate::daemon::SharedState) -> Option<RamBudget> {
    let budget = ram_budget_with_the_hosts(shared)?;
    Some(
        shared
            .model_process_pool
            .counting_what_may_be_asked_for(budget),
    )
}

/// [`ram_budget_now`] with what this virtual machine's host would return,
/// whether or not it may be asked for it now.
pub(crate) fn ram_budget_with_the_hosts(shared: &crate::daemon::SharedState) -> Option<RamBudget> {
    let hosts = crate::daemon::balloon::hosts_memory();
    let memory = crate::daemon::machine_memory::machine_memory().unwrap_or_default();
    ram_budget_on(shared, memory, hosts)
}

/// [`ram_budget_with_the_hosts`] for a machine with `(total, available)` MB.
/// What the host holds is part of the machine, whether its total says so or not.
fn ram_budget_on(
    shared: &crate::daemon::SharedState,
    memory: crate::daemon::machine_memory::MachineMemory,
    hosts: crate::daemon::balloon::HostsMemory,
) -> Option<RamBudget> {
    let (total_mb, available_mb) = memory.in_mb();
    let budget = ram_budget_of(shared, total_mb + hosts.outside_total_mb, available_mb)?;
    Some(
        budget
            .with_the_hosts(hosts.returnable_mb)
            .with_the_systems_word(memory),
    )
}

/// The budget of a machine of `total_mb` with `available_mb` free.
pub(crate) fn ram_budget_of(
    shared: &crate::daemon::SharedState,
    total_mb: u64,
    available_mb: u64,
) -> Option<RamBudget> {
    // "Has a GPU" here must mean "the GPU will actually run the models", not
    // merely that one is installed. A node with `inference.gpu_layers = 0` runs
    // everything on the CPU regardless of its hardware, so it is in exactly the
    // CPU-only situation the higher fraction exists for. Routed through the
    // canonical placement mapping so this cannot drift from where models are
    // really loaded.
    let has_gpu = shared.gpu_info.is_some()
        && !crate::daemon::shard_loader::force_cpu_for(shared.config.inference.gpu_layers);

    let configured = shared.cfg().resources.max_ram_mb;
    let by_config =
        shared
            .cfg()
            .resources
            .inference_ram_budget_mb(total_mb, has_gpu, shared.contribution())?;
    let owners = shared
        .cfg()
        .resources
        .owners_ram_budget_mb(total_mb)
        .unwrap_or(by_config);

    Some(
        RamBudget::from_machine(by_config, configured, total_mb, available_mb)
            .with_owners_cap(owners),
    )
}

/// How much this machine's host would have to return for the largest model this
/// node holds parts of, as far as the contribution level lets one grow: what
/// the node asks for to learn what comes back (`daemon::balloon::learn`). 0 on
/// a node whose models go to a card, and where the memory suffices as it is.
pub(crate) fn host_should_return_mb(shared: &crate::daemon::SharedState) -> u64 {
    if models_go_to_the_card(shared) {
        return 0;
    }
    // The cap as if all the host holds were in the machine's total: whether it
    // is shows only once some of it comes back.
    let (total_mb, available_mb) = system_memory_mb();
    let whole_mb = total_mb + crate::daemon::balloon::held_mb();
    let Some(budget) = ram_budget_of(shared, whole_mb, available_mb) else {
        return 0;
    };
    let returnable_mb = crate::daemon::balloon::hosts_memory().returnable_mb;
    let registry = &shared.model_registry;
    let mut held: std::collections::HashMap<crate::types::ModelId, u64> = Default::default();
    for part in registry.shards_for_node(shared.identity.node_id()) {
        let bytes = registry
            .get_manifest(&part.model_id)
            .and_then(|m| {
                m.shards
                    .iter()
                    .find(|s| s.index == part.index)
                    .map(|s| s.size_bytes)
            })
            .unwrap_or(0);
        *held.entry(part.model_id).or_default() += bytes;
    }
    // A quarter more than its parts: the conversation and the worker beside them.
    let largest_mb = held.values().max().map_or(0, |bytes| (bytes / 4 * 5) >> 20);
    let may_take = budget
        .cap_mb
        .saturating_sub(shared.model_process_pool.ram_committed_mb());
    host_short_by_mb(&budget, returnable_mb, largest_mb.min(may_take))
}

/// What the host must return in all for `needed_mb` to fit: 0 where it does
/// with what is free and the `returnable_mb` counted on already.
fn host_short_by_mb(budget: &RamBudget, returnable_mb: u64, needed_mb: u64) -> u64 {
    if needed_mb == 0 || budget.available_mb == 0 {
        return 0;
    }
    let missing = free_for_mb(needed_mb, budget.total_mb).saturating_sub(budget.available_mb);
    if missing <= returnable_mb {
        0
    } else {
        missing
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The report's machine (2026-12-27): 8 GB, 396 MB free, its host holding
    /// 5.5 GB of which it returned 5 when asked. The offer counts that; the
    /// admission does not until it came back; and what must come is what makes
    /// the load fit, no more.
    #[test]
    fn a_host_that_returns_memory_is_offered_and_not_loaded_into() {
        let machine = RamBudget::from_machine(6_400, 0, 7_997, 396);
        assert_eq!(machine.live_headroom_mb, 0, "as it was refused");
        assert_eq!(machine.with_the_hosts(0), machine);

        let offer = machine.with_the_hosts(5_000);
        assert_eq!(offer.live_headroom_mb, 5_396 / 100 * 70);
        assert_eq!(offer.standing().live_headroom_mb, 0);
        assert_eq!(offer.standing().available_mb, 396);
        assert!(offer.allows(0, 3_000) && !offer.standing().allows(0, 3_000));

        let must = offer.host_must_return_mb(0, 3_000);
        let after = RamBudget::from_machine(6_400, 0, 7_997, 396 + must);
        assert!(after.allows(0, 3_000), "{must} MB make it fit");
        // 4,300 MB free give 3,000 at 70%, 396 are, and 128 to spare.
        assert_eq!(must, 4_300 - 396 + 128);
        let less = RamBudget::from_machine(6_400, 0, 7_997, 396 + must - 128 - 100);
        assert!(!less.allows(0, 3_000));
        // Nothing is asked for where it fits already, nor where it never would:
        // the model's 5 GB against 70% of 5.4, or a cap that says no.
        assert_eq!(offer.host_must_return_mb(0, 5_027), 0);
        assert_eq!(offer.host_must_return_mb(6_000, 3_000), 0);
        let free = RamBudget::from_machine(6_400, 0, 7_997, 6_000).with_the_hosts(1_000);
        assert_eq!(free.host_must_return_mb(0, 3_000), 0);

        // To learn, it is asked for all that is missing, and for nothing where
        // what it returned before would do.
        assert_eq!(host_short_by_mb(&machine, 0, 3_000), 3_904);
        assert_eq!(host_short_by_mb(&machine, 3_903, 3_000), 3_904);
        assert_eq!(host_short_by_mb(&machine, 3_904, 3_000), 0);
    }

    /// What this node offers counts what its host would return, on a machine
    /// whose total leaves that out as on one whose total holds it.
    #[test]
    fn the_offer_counts_what_the_host_returned() {
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::config::Config::default();
        config.resources.max_ram_mb = 6_400;
        let (state, _, _) = crate::daemon::SharedState::new(
            config,
            crate::identity::Identity::generate(),
            crate::storage::db::Database::open(temp.path()).unwrap(),
            std::sync::Arc::new(tokio::sync::Mutex::new(
                crate::inference::executor::ModelExecutor::new(),
            )),
            None,
        );
        let offer = |(total_mb, available_mb): (u64, u64), returnable_mb, outside_total_mb| {
            let machine = crate::daemon::machine_memory::MachineMemory {
                total_bytes: total_mb << 20,
                available_bytes: available_mb << 20,
                ..Default::default()
            };
            let hosts = crate::daemon::balloon::HostsMemory {
                returnable_mb,
                outside_total_mb,
                ms_per_gib: 0,
            };
            ram_budget_on(&state, machine, hosts).unwrap()
        };
        let none = offer((7_997, 396), 0, 0);
        assert_eq!((none.live_headroom_mb, none.from_host_mb), (0, 0));
        let with = offer((7_997, 396), 5_000, 0);
        assert_eq!((with.available_mb, with.from_host_mb), (5_396, 5_000));
        assert!(with.allows(0, 3_000));
        let outside = offer((2_997, 396), 5_000, 5_000);
        assert_eq!(outside, with);

        // What a Mac says of itself reaches the budget too (#794).
        let mac = |by_compressing_mb: u64, short| {
            let memory = crate::daemon::machine_memory::MachineMemory {
                total_bytes: 16_384 << 20,
                available_bytes: 4_096 << 20,
                by_compressing_bytes: by_compressing_mb << 20,
                short,
            };
            ram_budget_on(&state, memory, Default::default()).unwrap()
        };
        assert_eq!(mac(4_608, false).by_compressing_mb, 4_608);
        assert!(mac(4_608, true).takes_nothing_new());
    }

    /// The free memory a load wants is the inverse of the headroom.
    #[test]
    fn the_free_memory_a_load_wants_is_just_enough() {
        for total in [4_096, 8_000, 32_000] {
            for needed in [1, 69, 70, 71, 400, 3_000, 9_999] {
                let free = free_for_mb(needed, total);
                assert!(live_headroom_mb(free, total, false) >= needed);
                assert!(live_headroom_mb(free - 100, total, false) < needed);
            }
        }
    }

    /// A load that takes all the free memory leaves none, not "unreadable,
    /// so no limit": a drafter was let past an exhausted machine that way.
    #[test]
    fn a_load_that_takes_everything_leaves_nothing() {
        let b = RamBudget::from_machine(20_000, 0, 16_000, 5_000);
        for loading in [5_000, 6_000] {
            assert_eq!(b.after_loading(loading).live_headroom_mb, 0);
            assert!(!b.after_loading(loading).allows(loading, 500));
        }
    }

    /// The card budget a run is sized by reads the LEAST other programs held
    /// lately: a higher reading inside the window keeps the low, a lower one
    /// replaces it at once, and after the window the reading now stands —
    /// a program that holds more for good is believed within six hours.
    #[test]
    fn the_card_budget_reads_the_least_other_programs_held_lately() {
        let t0 = std::time::Instant::now();
        let hour = std::time::Duration::from_secs(3600);
        let w = OTHER_PROGRAMS_LOW_FOR;
        assert_eq!(least_lately(None, 900, t0, w), (900, t0));
        let low = least_lately(Some((900, t0)), 2_400, t0 + hour, w);
        assert_eq!(low, (900, t0), "a game's hour does not shrink the card");
        let lower = least_lately(Some(low), 700, t0 + 2 * hour, w);
        assert_eq!(lower, (700, t0 + 2 * hour), "a lower reading replaces it");
        let later = least_lately(Some(lower), 1_500, t0 + 9 * hour, w);
        assert_eq!(
            later,
            (1_500, t0 + 9 * hour),
            "after the window, the reading now"
        );
    }

    /// A load is charged before it allocates, so `used − committed` reads near
    /// 0 while it loads; that moment never becomes the least other programs
    /// held for six hours (review 2026-11-30). Only a reading taken once this
    /// node's charge has stood `CHARGES_SETTLE_FOR` counts; before the first,
    /// the reading now stands, as the spawn's budget reads it.
    #[test]
    fn a_loads_moment_is_not_the_least_other_programs_held() {
        let t0 = std::time::Instant::now();
        let min = std::time::Duration::from_secs(60);
        let settle = CHARGES_SETTLE_FOR;
        let (others, s) = other_programs_low(OtherProgramsLow::default(), 1_200, 3_000, t0);
        assert_eq!(others, 1_200, "no settled reading yet: the reading now");
        let (others, s) = other_programs_low(s, 1_200, 3_000, t0 + settle);
        assert_eq!(others, 1_200);
        assert_eq!(s.least.map(|l| l.0), Some(1_200), "settled: it counts");
        // A load is charged 4,000 MB more and has allocated none of it yet.
        let (others, s) = other_programs_low(s, 0, 7_000, t0 + settle + min);
        assert_eq!(others, 1_200, "the load's moment does not count");
        let (others, s) = other_programs_low(s, 0, 7_000, t0 + settle + 2 * min);
        assert_eq!(others, 1_200, "nor while the charge has not settled");
        // Loaded: the card shows it, and the charge has stood.
        let (others, s) = other_programs_low(s, 1_100, 7_000, t0 + 2 * settle + min);
        assert_eq!(others, 1_100, "a settled lower reading replaces it");
        let late = t0 + OTHER_PROGRAMS_LOW_FOR + 3 * settle;
        let (others, _) = other_programs_low(s, 2_000, 9_000, late);
        assert_eq!(
            others, 2_000,
            "past the window with nothing settled: the reading now"
        );
    }

    /// **A card node's ceiling is its card plus the swarm's RAM cap** (#344):
    /// a peer's request is admitted against `RamBudget::cap_mb`, so room past it
    /// is room no reader of the ceiling could ever be given. The machine's whole
    /// memory, counted before, let a relaxed rung plan past the cap.
    #[test]
    fn a_card_nodes_ceiling_is_its_card_and_the_swarms_ram_cap() {
        let mut config = crate::config::Config::default();
        config.resources.max_ram_mb = 4_000;
        let temp = tempfile::tempdir().unwrap();
        let (state, _, _) = crate::daemon::SharedState::new(
            config,
            crate::identity::Identity::generate(),
            crate::storage::db::Database::open(temp.path()).unwrap(),
            std::sync::Arc::new(tokio::sync::Mutex::new(
                crate::inference::executor::ModelExecutor::new(),
            )),
            Some(crate::inference::executor::GpuInfo {
                name: "test card".into(),
                vram_total_mb: 12_288,
                backend: "cuda".into(),
            }),
        );
        assert!(
            models_go_to_the_card(&state),
            "fixture: the card runs models"
        );
        let ram = ram_budget_now(&state).expect("this machine's memory reads");
        assert!(
            ram.total_mb > ram.cap_mb,
            "fixture: the cap ({} MB) binds below the machine's {} MB",
            ram.cap_mb,
            ram.total_mb
        );
        assert_eq!(
            node_model_memory_ceiling_mb(&state),
            Some(12_288 + ram.cap_mb)
        );
    }

    /// **What the owner may run on a card computer counts the processor beside
    /// the card** (#438): the loader splits a model wider than the card's budget
    /// across both, so the model search's "Runs locally" — which asked the
    /// card's budget alone — told this laptop a 6.6 GB model it runs whole was
    /// only "Host parts". The swarm's figure stays the card's.
    #[test]
    fn the_owners_budget_on_a_card_computer_counts_the_processor_beside_the_card() {
        let mut config = crate::config::Config::default();
        // Explicit ceilings, so neither the real card's other programs nor the
        // contribution level moves the figures: both caps are 2,000 MB.
        config.resources.max_gpu_vram_mb = 2_000;
        config.resources.max_ram_mb = 2_000;
        let temp = tempfile::tempdir().unwrap();
        let (state, _, _) = crate::daemon::SharedState::new(
            config,
            crate::identity::Identity::generate(),
            crate::storage::db::Database::open(temp.path()).unwrap(),
            std::sync::Arc::new(tokio::sync::Mutex::new(
                crate::inference::executor::ModelExecutor::new(),
            )),
            Some(crate::inference::executor::GpuInfo {
                name: "test card".into(),
                vram_total_mb: 12_288,
                backend: "cuda".into(),
            }),
        );
        let ram = ram_budget_now(&state).expect("this machine's memory reads");
        if ram.live_headroom_mb < 2_000 {
            eprintln!("skipped: under 2 GB free on this machine, the anti-swap guard binds");
            return;
        }
        // The card's budget still takes off what OTHER programs hold, read off
        // this machine's real card against the test card's total: with a node
        // of the developer's own holding the card (7.5 of 8 GB, 2026-11-25) that
        // term — not the 2,000 MB cap — binds, and the budget read 265. A
        // machine with no card (CI) reads nothing and always runs the checks.
        if query_gpu_vram_free_mb().is_some_and(|free| free < 4_000) {
            eprintln!("skipped: this machine's card is busy, its other programs bind");
            return;
        }
        assert_eq!(
            node_model_budget_mb(&state),
            Some(2_000),
            "the swarm's: the card"
        );
        assert_eq!(
            owners_model_budget_mb(&state),
            Some(4_000),
            "the owner's: the card and the processor's room beside it"
        );
    }

    /// #244: an `nvidia-smi` that took seconds parked the task queued behind it
    /// on the same runtime worker — the network manager, unpolled for 2.4-4.1 s.
    /// One worker, so nothing else could pick the ticker up: it keeps ticking
    /// only if the wait hands the worker over.
    #[cfg(unix)]
    #[test]
    fn a_slow_bounded_command_does_not_hold_the_runtime_worker() {
        use std::sync::{Arc, Mutex};
        use std::time::{Duration, Instant};
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_time()
            .build()
            .unwrap();
        let ticks: Arc<Mutex<Vec<Instant>>> = Arc::default();
        let largest_gap = rt.block_on(async {
            let recorded = ticks.clone();
            let ticker = tokio::spawn(async move {
                loop {
                    recorded.lock().unwrap().push(Instant::now());
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            });
            tokio::time::sleep(Duration::from_millis(50)).await;
            let sleeper = Arc::new(BoundedCommand::new("sleep", Duration::from_secs(5)));
            let asked = Instant::now();
            let answer = tokio::spawn(async move { sleeper.run(&["0.5"]) })
                .await
                .unwrap();
            let done = Instant::now();
            ticker.abort();
            assert_eq!(answer.as_deref(), Some(""), "`sleep 0.5` succeeded");
            let during: Vec<Instant> = ticks
                .lock()
                .unwrap()
                .iter()
                .copied()
                .filter(|t| *t >= asked && *t <= done)
                .collect();
            std::iter::once(asked)
                .chain(during)
                .chain(std::iter::once(done))
                .collect::<Vec<_>>()
                .windows(2)
                .map(|w| w[1] - w[0])
                .max()
                .unwrap()
        });
        // A held worker leaves the ticker no tick for the command's whole 0.5 s;
        // anything under it was handed over. 250 ms failed once on CI's macOS
        // runner at 264.6 ms (run 46814189532, 2026-12-02; every run after it
        // passed): its scheduling, not a hold.
        assert!(
            largest_gap < Duration::from_millis(400),
            "the ticker waited {largest_gap:?} behind a 0.5 s command"
        );
    }

    /// A reading that does not come back within its bound is unknown, and the
    /// asker is not held for longer; while that copy is still running (a
    /// driver mid-reset keeps nvidia-smi blocked even after it is killed) the
    /// next reading is unknown AT ONCE rather than a second process queued on
    /// the same driver; once it has gone, readings resume.
    #[cfg(unix)]
    #[test]
    fn a_reading_that_does_not_answer_is_unknown_and_never_asked_twice_at_once() {
        use std::time::{Duration, Instant};
        let sleeper = BoundedCommand::new("sleep", Duration::from_millis(200));

        let asked = Instant::now();
        assert_eq!(sleeper.run(&["30"]), None);
        assert!(
            asked.elapsed() < Duration::from_secs(5),
            "bounded by the timeout"
        );

        // Stand in for a copy the kill cannot end yet: one still running.
        let still_running = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .unwrap();
        *sleeper.unanswered.lock().unwrap() = Some((still_running, Instant::now()));
        let asked = Instant::now();
        assert_eq!(sleeper.run(&["0"]), None, "a stuck copy means unknown");
        assert!(
            asked.elapsed() < Duration::from_millis(150),
            "answered at once, without starting another copy"
        );

        let (mut stuck, _) = sleeper.unanswered.lock().unwrap().take().unwrap();
        stuck.kill().unwrap();
        stuck.wait().unwrap();
        *sleeper.unanswered.lock().unwrap() = Some((stuck, Instant::now()));
        assert_eq!(
            sleeper.run(&["0"]),
            Some(String::new()),
            "it has gone: asked again"
        );
        assert!(sleeper.unanswered.lock().unwrap().is_none());

        let failing = BoundedCommand::new("false", Duration::from_secs(5));
        assert_eq!(failing.run(&[]), None, "a failed run is no reading");
        let missing = BoundedCommand::new("no-such-program-swarmllm", Duration::from_secs(5));
        assert_eq!(missing.run(&[]), None);
    }

    fn ternary_weights_grow_here() -> bool {
        use candle_core::quantized::repack::{Kind, KindPtq};
        KindPtq::PAYS_HERE
    }

    /// #297: a card is charged what it HOLDS. Gemma 4 E2B at Q4_K_M — 3,287 MiB,
    /// of which the per-layer token table the loader keeps in the machine's
    /// memory is 1,837 — reads ~1,667 MB, beside the loader's own 1,859; charged
    /// the whole file it read ~3,780 and a 4 GB card was told it would not fit.
    /// A manifest without a tensor table prices the whole file, as before.
    #[test]
    fn a_card_is_not_charged_the_tensors_the_machine_keeps() {
        const MIB: u64 = 1024 * 1024;
        let entry = |name: &str, size: u64| crate::types::ShardTensorEntry {
            name: name.into(),
            gguf_offset: 0,
            shard_offset: 0,
            size,
        };
        let shard = |index: u32, size_bytes: u64, tensors| crate::types::ShardInfo {
            index,
            layer_range: (0, 35),
            size_bytes,
            hash: [0u8; 32],
            tensors,
        };
        let manifest = |shards: Vec<crate::types::ShardInfo>| crate::types::ModelManifest {
            id: crate::types::ModelId("gemma-4-e2b-it-q4-k-m".into()),
            name: "Gemma 4 E2B".into(),
            architecture: crate::types::ModelArchitecture::Llama,
            num_layers: 35,
            num_params_billions: 2.0,
            quantization: crate::types::Quantization::Q4KM,
            total_size_bytes: 3_287 * MIB,
            shard_count: shards.len() as u32,
            shards,
            tokenizer_hash: [0u8; 32],
            manifest_hash: [0u8; 32],
            publisher: crate::types::NodeId([0u8; 32]),
            publish_date: chrono::Utc::now(),
            license: "gemma".into(),
            mmproj: None,
            context_length: None,
            header: None,
        };

        let e2b = manifest(vec![
            shard(
                0,
                2_000 * MIB,
                vec![
                    entry("token_embd.weight", 163 * MIB),
                    entry(crate::inference::split::PER_LAYER_TOKEN_TABLE, 1_837 * MIB),
                ],
            ),
            shard(
                1,
                1_287 * MIB,
                vec![entry("blk.0.attn_q.weight", 1_287 * MIB)],
            ),
        ]);
        assert_eq!(card_weight_bytes(&e2b), 1_450 * MIB);
        let priced = estimate_model_vram_mb(&e2b);
        assert!(
            (1_600..=1_900).contains(&priced),
            "the E2B is priced near the loader's 1,859 MB, not the file's ~3,780: {priced}"
        );
        assert!(priced < 4_096, "a 4 GB card is told the E2B fits");

        let no_table = manifest(vec![shard(0, 3_287 * MIB, vec![])]);
        assert_eq!(card_weight_bytes(&no_table), 3_287 * MIB);
        assert_eq!(
            estimate_model_vram_mb(&no_table),
            estimate_card_vram_mb(3_287 * MIB)
        );

        // A ternary model is priced as this build's processor holds it.
        let mut ternary = manifest(vec![shard(0, 3_287 * MIB, vec![])]);
        // By the name of the file taken unasked, which has the model's guess head in it.
        ternary.id = crate::types::ModelId("ternary-bonsai-2-9b-ptq1-0-mtp".into());
        let held = candle_core::quantized::repack::bytes_held(
            candle_core::quantized::GgmlDType::Ptq1_0,
            3_287 * MIB,
        );
        assert_eq!(held > 3_287 * MIB, ternary_weights_grow_here());
        assert_eq!(
            estimate_model_vram_mb(&ternary),
            estimate_card_vram_mb(held)
        );

        // The scan's pre-check weighs a segment against the memory its budget
        // names: the card's share on a card, the whole file on a node with none
        // (where the table sits in the same memory the cap counts).
        use crate::daemon::state::MemoryScope;
        let on_card = estimate_segment_mb(&e2b, 0, 35, MemoryScope::GraphicsMemory);
        let no_card = estimate_segment_mb(&e2b, 0, 35, MemoryScope::AllResident);
        assert_eq!(
            on_card, priced,
            "the card's segment is priced as the card's model"
        );
        assert_eq!(
            no_card,
            estimate_card_vram_mb(3_287 * MIB),
            "a node with no card is charged the whole file, table included: {no_card}"
        );
        assert!(
            no_card > 3_600,
            "the E2B's ~3.6 GB load is not under-charged: {no_card}"
        );
        let fifth = estimate_segment_mb(&e2b, 0, 7, MemoryScope::AllResident);
        assert!(
            (no_card / 5..=no_card / 5 + 1).contains(&fifth),
            "a segment is its share of the layers: {fifth} of {no_card}"
        );
    }

    /// A mixture-of-experts model needs memory for every expert, not the few a
    /// token uses: they are all resident. Pinned against the discount this
    /// replaced, which put Mixtral 8x7B at ~55% of its size.
    #[test]
    fn a_moe_model_is_charged_for_every_expert() {
        let total_bytes = 47u64 * 1024 * 1024 * 1024; // Mixtral 8x7B on disk
        assert!(estimate_card_vram_mb(total_bytes) >= 47 * 1024);
    }

    #[test]
    fn gpu_bandwidth_known_gpus() {
        assert_eq!(gpu_memory_bandwidth_gbps("NVIDIA RTX 4090"), 1008.0);
        assert_eq!(gpu_memory_bandwidth_gbps("NVIDIA GeForce RTX 3070"), 448.0);
        assert_eq!(gpu_memory_bandwidth_gbps("NVIDIA A100 80GB"), 2039.0);
        assert_eq!(gpu_memory_bandwidth_gbps("Apple M3 Max"), 400.0);
    }

    /// The names the driver gives the swarm's cards (2026-11-22): a laptop part
    /// reads its own figure, never its desktop namesake's nor the unknown default
    /// (the RTX 5080 Laptop and RTX 4050 Laptop both read 300 before).
    #[test]
    fn a_laptop_card_reads_its_own_bandwidth() {
        for (name, gbps) in [
            ("NVIDIA GeForce RTX 5080 Laptop GPU", 896.0),
            ("NVIDIA GeForce RTX 4050 Laptop GPU", 192.0),
            ("NVIDIA GeForce RTX 3070 Laptop GPU", 448.0),
            ("NVIDIA GeForce RTX 3060 Laptop GPU", 336.0),
            ("NVIDIA GeForce RTX 4090 Laptop GPU", 576.0),
            ("NVIDIA GeForce RTX 5070 Ti Laptop GPU", 672.0),
            ("NVIDIA GeForce RTX 5070 Laptop GPU", 384.0),
            ("NVIDIA GeForce RTX 3080 Ti Laptop GPU", 512.0),
            // desktop parts of the same numbers keep theirs
            ("NVIDIA GeForce RTX 3060", 360.0),
            ("NVIDIA GeForce RTX 4090", 1008.0),
            ("NVIDIA GeForce RTX 5080", 960.0),
            ("NVIDIA GeForce RTX 5070 Ti", 896.0),
            ("NVIDIA GeForce RTX 5070", 672.0),
            ("NVIDIA GeForce RTX 5060 Ti", 448.0),
            ("NVIDIA GeForce RTX 5090", 1792.0),
            ("NVIDIA GeForce RTX 4070 Ti SUPER", 672.0),
            ("NVIDIA GeForce RTX 4070 SUPER", 504.0),
            ("NVIDIA GeForce RTX 3050", 224.0),
        ] {
            assert_eq!(gpu_memory_bandwidth_gbps(name), gbps, "{name}");
        }
    }

    #[test]
    fn gpu_bandwidth_unknown_returns_default() {
        assert_eq!(gpu_memory_bandwidth_gbps("Unknown GPU XYZ"), 300.0);
    }

    /// A graphics card's figure comes from the table, by name.
    #[test]
    fn a_card_reports_its_table_bandwidth() {
        assert_eq!(
            node_memory_bandwidth_gbps(Some("NVIDIA GeForce RTX 3070")),
            Some(448.0)
        );
    }

    /// A processor-only node reports what its memory actually delivers, not
    /// nothing. This is the case `/api/admin/stats` answered `null` for while
    /// the same measurement was being gossiped to every peer.
    #[test]
    fn a_processor_only_node_still_reports_a_bandwidth() {
        let measured = crate::inference::mem_bandwidth::measured_gbps();
        assert_eq!(node_memory_bandwidth_gbps(None), measured);
        if let Some(bw) = measured {
            assert!(bw > 0.0, "a measurement of zero would be a broken probe");
            assert!(
                estimate_tokens_per_sec_7b(bw, false) > 0.0,
                "a real bandwidth must yield a real speed estimate"
            );
        }
    }

    /// The scheduler asked for the local node's speed and got zero on any
    /// machine without a card, because both sites derived it from `gpu_info`
    /// alone. Zero is read downstream as *unknown* and replaced with a generic
    /// constant, so the one node whose speed we can actually measure was the
    /// only one priced with a guess.
    #[test]
    fn a_processor_only_node_states_a_real_speed_rather_than_zero() {
        let Some(measured) = crate::inference::mem_bandwidth::measured_gbps() else {
            return; // bandwidth unmeasurable here; the None policy is the caller's
        };
        let tps = node_tokens_per_sec_7b(None).expect("measurable bandwidth means a speed");
        assert!(tps > 0.0, "a processor-only node reported {tps} tok/s");
        // It must be priced as a processor, not as a card.
        assert_eq!(tps, estimate_tokens_per_sec_7b(measured, false));
        assert_ne!(
            tps,
            estimate_tokens_per_sec_7b(measured, true),
            "the two efficiencies must not have collapsed into one"
        );
    }

    /// A card is priced from its name, never from host memory bandwidth — the
    /// name determines the hardware, and the two figures differ by an order of
    /// magnitude.
    #[test]
    fn a_card_is_priced_from_its_name() {
        const NAME: &str = "NVIDIA GeForce RTX 3070";
        assert_eq!(
            node_tokens_per_sec_7b(Some(NAME)),
            Some(estimate_tokens_per_sec_7b(
                gpu_memory_bandwidth_gbps(NAME),
                true
            ))
        );
    }

    #[test]
    fn speed_estimation_sanity() {
        // RTX 3070: 448 GB/s, 7B Q4 ≈ 4.4GB
        let tps = estimate_tokens_per_sec_7b(448.0, true);
        assert!(tps > 40.0 && tps < 70.0, "Expected ~56 t/s, got {tps}");
    }

    /// The constants are calibrated against `prefill_bench` on one machine, at
    /// the same model, prompt and KV depth on both sides (2026-09-01). If a
    /// re-measurement moves either of these, change the constant — do not widen
    /// the test, or the estimate stops meaning anything.
    #[test]
    fn the_efficiencies_reproduce_the_measurements_they_were_taken_from() {
        // The kernel probe's figure (2026-12-07, #493): Ryzen 7 5800H, 41.5 GB/s,
        // 8.02 tok/s observed at 4 threads; i5-10500T, 23.8 GB/s, ~4.4-4.9
        // from its hop reports. Just under each.
        let ryzen = estimate_tokens_per_sec_7b(41.5, false);
        assert!(
            (7.2..=8.02).contains(&ryzen),
            "processor estimate {ryzen} no longer sits just under the Ryzen's measured 8.02 tok/s"
        );
        let comet_lake = estimate_tokens_per_sec_7b(23.8, false);
        assert!(
            (4.0..=4.4).contains(&comet_lake),
            "processor estimate {comet_lake} no longer sits just under the i5's ~4.4-4.9 tok/s"
        );
        // RTX 3070 Laptop, 448 GB/s table figure, 59.53 tok/s observed on
        // 2026-10-06 (35.32 before the CUDA-graph decode work — #225). Under the
        // measurement by design, like the processor's.
        let gpu = estimate_tokens_per_sec_7b(448.0, true);
        assert!(
            (53.5..=59.6).contains(&gpu),
            "card estimate {gpu} no longer sits just under the measured 59.53 tok/s"
        );
    }

    /// A node that could not measure its own memory must not be advertised as
    /// capable. The nominal and the efficiency have to move together: raising
    /// the efficiency to the measured 0.75 (0.80 since the kernel probe) while leaving the old 50 GB/s
    /// nominal would have taken this from 1.70 tok/s to 8.52, so the most
    /// memory-starved node on the network would suddenly claim to be one of
    /// the faster ones.
    #[test]
    fn a_node_that_cannot_measure_itself_stays_modest() {
        let fallback = estimate_tokens_per_sec_7b(
            crate::inference::mem_bandwidth::UNMEASURABLE_FALLBACK_GBPS,
            false,
        );
        assert!(
            fallback < 2.5,
            "an unmeasurable node advertises {fallback} tok/s, which is not modest"
        );
        // But it must still advertise something: the whole point of the
        // fallback is that a node with no measurement is not silent.
        assert!(fallback > 0.5, "the fallback has collapsed to nothing");
    }

    /// The defect these constants replaced: a processor was priced at 15% of
    /// its memory roofline while reaching ~82%, so every processor-only node
    /// advertised about a fifth of what it does. An Apple M4 Mac mini measures
    /// 69.8 GB/s and was claiming 2.38 tok/s.
    #[test]
    fn a_processor_is_no_longer_priced_at_a_fifth_of_what_it_does() {
        let m4 = estimate_tokens_per_sec_7b(69.8, false);
        assert!(
            m4 > 8.0,
            "an M4-class machine still advertises only {m4} tok/s"
        );
        // The old pair had the ratio backwards: a card is LESS efficient per
        // byte than a processor at batch 1. Pin the direction, not the values.
        let per_byte_cpu = estimate_tokens_per_sec_7b(100.0, false);
        let per_byte_gpu = estimate_tokens_per_sec_7b(100.0, true);
        assert!(
            per_byte_cpu > per_byte_gpu,
            "at equal bandwidth a processor must not be priced below a card"
        );
    }

    #[test]
    fn shard_window_all_fit() {
        let result = compute_optimal_shard_window(4, &[0, 3], 500, 3000);
        assert_eq!(result, Some(vec![0, 1, 2, 3]));
    }

    #[test]
    fn shard_window_partial_prefers_first_last() {
        // 8 shards, 500MB each, budget for 3
        let result = compute_optimal_shard_window(8, &[0, 7], 500, 1500).unwrap();
        assert!(result.contains(&0), "Must include shard 0");
        assert!(result.contains(&7), "Must include last shard");
        assert_eq!(result.len(), 3);
    }

    /// A head cut apart from the last layer (#408): both parts a reply finishes
    /// on stay with part 0, or the window could start a reply but never end it.
    #[test]
    fn shard_window_keeps_every_part_a_reply_finishes_on() {
        let result = compute_optimal_shard_window(8, &[0, 6, 7], 500, 1500);
        assert_eq!(result, Some(vec![0, 6, 7]));
        let result = compute_optimal_shard_window(8, &[0, 6, 7], 500, 2000);
        assert_eq!(result, Some(vec![0, 1, 6, 7]));
    }

    #[test]
    fn shard_window_too_small() {
        let result = compute_optimal_shard_window(8, &[0, 7], 500, 100);
        assert_eq!(result, None);
    }

    #[test]
    fn shard_window_single_shard() {
        let result = compute_optimal_shard_window(1, &[0], 500, 1000);
        assert_eq!(result, Some(vec![0]));
    }
}

#[cfg(test)]
mod footprint_tests {
    use super::*;

    /// A recurrent layer keeps no KV cache, and admission charges none for it:
    /// only the layers that keep one are charged. Qwen 3.5 9B's 32 layers hold
    /// 8 attention layers; charging all 32 overstated it by ~805 MB at the
    /// admission context, the margin by which it missed an 8 GB card (#228).
    #[test]
    fn admission_charges_a_kv_cache_only_for_the_layers_that_keep_one() {
        let keeping = |kv_layers| {
            crate::inference::split::kv_budget::KvPrice::uniform(
                kv_layers,
                4,
                16,
                256,
                crate::inference::layers::KvAttention::Standard,
            )
        };
        let dense = VramFootprintInputs {
            segment_layers: 32,
            kv: keeping(32),
            effective_context: 8192,
            planned_context: 8192,
            ..tinyllama()
        };
        let qwen35 = VramFootprintInputs {
            kv: keeping(8),
            ..dense
        };
        let kv =
            |i: &VramFootprintInputs| resident_footprint(i, true, ADMISSION_KV_CONTEXT).kv_bytes;
        assert_eq!(kv(&qwen35) * 4, kv(&dense));
        // 24 recurrent layers × K and V × 4 heads × 256 × 4,096 positions at
        // the processor's element: 403 MB no longer charged (805 MB at f32).
        assert_eq!(
            kv(&dense) - kv(&qwen35),
            24 * 2
                * 4
                * 256
                * ADMISSION_KV_CONTEXT
                * crate::inference::layers::processor_kv_element_bytes()
        );
    }

    /// tinyllama-1.1b-q4 as it actually sits on disk: 636 MB of shards, 32k
    /// vocabulary, 22 layers, 4 KV heads, head_dim 64, 2048 context.
    fn tinyllama() -> VramFootprintInputs {
        VramFootprintInputs {
            quantized_weight_bytes: 667_078_656,
            host_resident_bytes: 0,
            head_bytes: 0,
            unquantized_bytes_per_element: None,
            vocab_size: 32_000,
            embedding_length: 2048,
            segment_layers: 22,
            kv: crate::inference::split::kv_budget::KvPrice::uniform(
                22,
                4,
                4,
                64,
                crate::inference::layers::KvAttention::Standard,
            ),
            rope_dim: 64,
            effective_context: 2048,
            planned_context: 2048,
            is_first: true,
            embedding_gatherable: true,
            splits_across_devices: true,
        }
    }

    /// llama-3.2-1b-q8: only 821 MB of weights but a 128k vocabulary, so the
    /// f32 embedding table alone is larger than the checkpoint.
    fn llama32_1b() -> VramFootprintInputs {
        VramFootprintInputs {
            quantized_weight_bytes: 860_807_296,
            host_resident_bytes: 0,
            head_bytes: 0,
            unquantized_bytes_per_element: None,
            vocab_size: 128_256,
            embedding_length: 2048,
            segment_layers: 16,
            kv: crate::inference::split::kv_budget::KvPrice::uniform(
                16,
                8,
                8,
                64,
                crate::inference::layers::KvAttention::Standard,
            ),
            rope_dim: 64,
            effective_context: 4096,
            planned_context: 4096,
            is_first: true,
            embedding_gatherable: true,
            splits_across_devices: true,
        }
    }

    /// phi-3.5-mini-q4: 32 layers, full MHA (32 KV heads), head_dim 96, 32k
    /// vocabulary, 131072 declared context capped to 4096.
    fn phi35() -> VramFootprintInputs {
        VramFootprintInputs {
            quantized_weight_bytes: 2_392_493_952,
            host_resident_bytes: 0,
            head_bytes: 0,
            unquantized_bytes_per_element: None,
            vocab_size: 32_064,
            embedding_length: 3072,
            segment_layers: 32,
            kv: crate::inference::split::kv_budget::KvPrice::uniform(
                32,
                32,
                32,
                96,
                crate::inference::layers::KvAttention::Standard,
            ),
            rope_dim: 96,
            effective_context: 4096,
            planned_context: 4096,
            is_first: true,
            embedding_gatherable: true,
            splits_across_devices: true,
        }
    }

    /// The calibration case, measured on an RTX 3070 once a request had
    /// completed (so the KV cache was actually allocated): **6037 MiB**.
    ///
    /// This is the test that justifies `CUDA_PROCESS_OVERHEAD_BYTES`. The
    /// file-size estimator is 56% low on the same model, which is what made it
    /// useless for admission.
    #[test]
    fn matches_measured_steady_state_on_phi35() {
        // 6037 MiB was measured while the embedding table was resident at f32.
        // The table is now f16, so the REAL steady state falls by exactly the
        // same amount the estimate does — the calibration still holds, but it
        // has to be compared against the adjusted figure or it would be
        // validating the estimate against a measurement of different code.
        //
        // The same holds for the KV cache, measured as f32 (phi-3.5 is MHA, so
        // no flash mirror): where a card now keeps the half cache
        // (`layers::kv_storage`, FUTURE_WORK #194) the real steady state falls
        // by what the cache sheds, and the measurement is adjusted by exactly
        // that — zero on a build without the half cache. The cache it was
        // measured with is priced as f32 here, never as `i.kv.processor`: the
        // processor keeps a half cache too since #174, which made the
        // adjustment zero on a card build and failed this test there.
        const MEASURED_WITH_F32_EMBEDDING: u64 = 6037;
        let i = phi35();
        let embedding_elems = i.vocab_size * i.embedding_length;
        let saved_mb = embedding_elems * (4 - EMBEDDING_TABLE_BYTES_PER_ELEMENT) / (1024 * 1024);
        let at = ADMISSION_KV_CONTEXT as usize;
        // Phi-3.5: 32 layers, 32 KV heads of 96 — `phi35()`'s `KvPrice::uniform`.
        let measured_cache = crate::inference::split::kv_budget::KvGrowth::flat(
            crate::inference::split::kv_budget::kv_bytes_per_token(
                32,
                32 * 96,
                32 * 96,
                crate::inference::split::kv_cache::KvStorage::F32,
            ),
        );
        let kv_saved_mb = measured_cache
            .bytes_for(at)
            .saturating_sub(i.kv.card.bytes_for(at))
            / (1024 * 1024);
        let measured = MEASURED_WITH_F32_EMBEDDING - saved_mb - kv_saved_mb;

        let new = estimate_worker_vram_mb(&phi35());
        let err_pct = 100.0 * (new as f64 - measured as f64) / measured as f64;
        assert!(
            err_pct.abs() < 5.0,
            "estimate {new} vs adjusted measurement {measured} is {err_pct:+.1}% — outside 5%"
        );
        const MEASURED: u64 = 6037;
        let old = estimate_card_vram_mb(phi35().quantized_weight_bytes);
        assert!(
            old < MEASURED * 2 / 3,
            "the file-size estimator should be far low: {old} vs {MEASURED}"
        );
    }

    /// A large vocabulary is where the file-size multiple fails worst, because
    /// the dequantized embedding table is invisible to it — on this model that
    /// table is larger than the whole checkpoint.
    #[test]
    fn beats_the_file_size_multiple_on_a_large_vocabulary_model() {
        let i = llama32_1b();
        let old = estimate_card_vram_mb(i.quantized_weight_bytes);
        let new = estimate_worker_vram_mb(&i);
        assert!(new > old, "new {new} must exceed old {old}");

        // The claim being pinned is about a worker that MATERIALISES the table:
        // the f16 embedding alone (128256 * 2048 * 2 = 501 MB) is a large
        // fraction of the 821 MB checkpoint and entirely invisible to a
        // file-size multiple. Asserted against the dense path, because since
        // 2026-08-18 a gathering worker genuinely does not hold it — the gap
        // narrowing there is the optimisation working, not the estimator
        // regressing.
        let dense = resident_footprint(&i, false, i.effective_context)
            .total_bytes()
            .saturating_add(CUDA_PROCESS_OVERHEAD_BYTES)
            / (1024 * 1024);
        assert!(
            dense - old > 500,
            "the embedding term alone should dominate: {old} -> {dense}"
        );
    }

    /// **A card is not charged what the loader keeps in the machine's memory**
    /// (#296): Gemma 4 E2B's per-layer table (its file's 1,927 of 3,447 MB, as
    /// MiB), comes off
    /// the card's estimate whole, and the processor's — which holds it — is
    /// unchanged.
    #[test]
    fn a_card_is_not_charged_the_weights_the_machine_keeps() {
        const MIB: u64 = 1024 * 1024;
        let e2b = VramFootprintInputs {
            quantized_weight_bytes: 3_447 * MIB,
            host_resident_bytes: 1_927 * MIB,
            ..gemma2_2b(4096)
        };
        let unsplit = VramFootprintInputs {
            host_resident_bytes: 0,
            ..e2b
        };
        assert_eq!(e2b.card_weight_bytes(), 1_520 * MIB);
        assert_eq!(
            estimate_worker_vram_mb(&unsplit) - estimate_worker_vram_mb(&e2b),
            1_927
        );
        assert_eq!(
            estimate_worker_ram_mb(&e2b),
            estimate_worker_ram_mb(&unsplit)
        );
        assert_eq!(
            cpu_footprint(&e2b).weights_bytes,
            3_447 * MIB,
            "the processor holds every weight"
        );
    }

    /// The embedding term dominates on a large vocabulary and must only be
    /// charged to the segment that actually holds it.
    #[test]
    fn the_embedding_table_is_charged_to_the_first_segment_only() {
        // The dense path, where there is a table to charge. 128256*2048*2 = 501 MB.
        let deq = |i: &VramFootprintInputs| {
            resident_footprint(i, false, i.effective_context).total_bytes() / (1024 * 1024)
        };
        let first = deq(&llama32_1b());
        let mut middle = llama32_1b();
        middle.is_first = false;
        let mid = deq(&middle);
        assert!(
            (first - mid) > 450 && (first - mid) < 550,
            "first {first} minus middle {mid} should be ~501 MB"
        );

        // And with rows read on demand there is nothing extra to charge the
        // first segment at all: the quantized bytes are already inside
        // `quantized_weight_bytes`. That the two segments now cost the SAME is
        // the saving, asserted so it cannot silently come back.
        let g = |i: &VramFootprintInputs| {
            resident_footprint(i, true, i.effective_context).total_bytes() / (1024 * 1024)
        };
        assert_eq!(
            g(&llama32_1b()),
            g(&middle),
            "a gathering worker holds no dense table, so holding layer 0 costs no extra"
        );
    }

    /// Context length no longer drives the CPU estimate: since 2026-08-21 a
    /// CPU worker is handed a KV budget and refuses a conversation that would
    /// outgrow it (`CPU_KV_BUDGET_BYTES`), so admission charges the same
    /// typical context the GPU does. Until then the estimator priced the
    /// whole ceiling — correctly, for a worker nothing bounded — which turned
    /// a 2.3 GB model into a "needs 27 GB" refusal at a 32k override.
    ///
    /// **If this test starts failing because the estimate moved with context
    /// again, check that the runtime guard still exists before "fixing" it**:
    /// a typical-context charge with no guard means swapping.
    #[test]
    fn context_length_no_longer_moves_the_cpu_estimate_because_the_worker_is_budgeted() {
        let short = estimate_worker_ram_mb(&llama32_1b());
        let mut long = llama32_1b();
        long.effective_context = 131_072;
        let full = estimate_worker_ram_mb(&long);
        // Only the RoPE table grows with the ceiling — tens of MB, not GB.
        assert!(
            full < short + 200,
            "131k context must not change CPU admission by more than the RoPE table: {short} -> {full}"
        );
        // The ceiling is still computable, for the refusal message to report.
        // 8.6 GB at f32, 4.3 GB in the half cache (#174).
        let ceiling = resident_footprint(&long, true, long.effective_context);
        assert!(
            ceiling.kv_bytes / (1024 * 1024)
                > 7_000 * crate::inference::layers::processor_kv_element_bytes() / 4,
            "the whole-ceiling KV figure must still be available on request"
        );
    }

    /// The GPU estimator caps the KV term at [`ADMISSION_KV_CONTEXT`], so
    /// raising `max_seq_len_override` no longer costs a model its place on the
    /// card. What remains context-dependent there is the RoPE table, which
    /// really is precomputed in full — so the difference must be small and
    /// non-zero, not zero.
    ///
    /// The failure this prevents is specific: an agentic client needs ~5000
    /// tokens of context for its tool schema alone, raising it re-priced the
    /// whole KV ceiling, the model no longer fitted and was loaded on the CPU,
    /// and prompt processing went to 396 seconds (reported 2026-08-17).
    #[test]
    fn raising_the_context_no_longer_costs_a_model_its_place_on_the_gpu() {
        let short = estimate_worker_vram_mb(&llama32_1b());
        let mut long = llama32_1b();
        long.effective_context = 131_072;
        let full = estimate_worker_vram_mb(&long);

        // KV at 131k for this model would be ~8 GB. It must not appear.
        assert!(
            full < short + 200,
            "GPU estimate must not re-price the KV ceiling: {short} -> {full}"
        );
        // But RoPE genuinely does scale, so this is not simply ignoring context.
        assert!(
            full > short,
            "the RoPE table still scales with context: {short} -> {full}"
        );
    }

    /// A user who never touched `max_seq_len_override` must be charged exactly
    /// what they were charged before the cap existed — the cap is only allowed
    /// to change admission for people who raised the setting.
    #[test]
    fn the_cap_is_inert_at_the_context_it_was_derived_from() {
        let mut at_cap = llama32_1b();
        at_cap.effective_context = ADMISSION_KV_CONTEXT;
        let capped = estimate_worker_vram_mb(&at_cap);

        let uncapped_bytes = resident_footprint_on(
            &at_cap,
            at_cap.embedding_gatherable,
            at_cap.effective_context,
            crate::inference::prefill_pacer::PromptReader::Card,
        )
        .total_bytes()
        .saturating_add(CUDA_PROCESS_OVERHEAD_BYTES)
            / (1024 * 1024);
        assert_eq!(
            capped, uncapped_bytes,
            "at or below the cap the estimate must be untouched"
        );
    }

    /// A short-context, small-vocabulary model should not be wildly
    /// over-estimated either — over-estimating costs admissions.
    #[test]
    fn a_small_model_is_not_grossly_over_estimated() {
        const MEASURED: u64 = 1145;
        // Measured 2026-07-30 against a worker holding the DEQUANTIZED table,
        // so the calibration is checked against that same path. A gathering
        // worker really does use ~90 MB less on this model (125 MB f16 table
        // against 35 MB quantized), so holding it to this constant would be
        // holding it to a figure for different behaviour.
        //
        // The worker measured kept an f32 cache; the processor's half cache
        // (#174) keeps the same elements at half the width, so the figure the
        // estimate is held to drops by what that saves.
        let i = tinyllama();
        let f = resident_footprint(&i, false, i.effective_context);
        let saved =
            f.kv_bytes * 4 / crate::inference::layers::processor_kv_element_bytes() - f.kv_bytes;
        let est = f.total_bytes().saturating_add(CUDA_PROCESS_OVERHEAD_BYTES) / (1024 * 1024);
        let measured = MEASURED - saved / (1024 * 1024);
        assert!(
            est >= measured,
            "must not under-estimate ({est} < {measured})"
        );
        assert!(
            est < measured * 2,
            "must not be more than 2x over ({est} vs {measured})"
        );
    }

    /// gemma-2-2b-it-q4_k_m: 1629 MB of shards but a **256,000**-token
    /// vocabulary at hidden size 2304 — the case reported on 2026-08-01.
    fn gemma2_2b(effective_context: u64) -> VramFootprintInputs {
        VramFootprintInputs {
            quantized_weight_bytes: 1629 * 1024 * 1024,
            host_resident_bytes: 0,
            head_bytes: 0,
            unquantized_bytes_per_element: None,
            vocab_size: 256_000,
            embedding_length: 2304,
            segment_layers: 26,
            kv: crate::inference::split::kv_budget::KvPrice::uniform(
                26,
                4,
                4,
                256,
                crate::inference::layers::KvAttention::Standard,
            ),
            rope_dim: 256,
            effective_context,
            planned_context: effective_context,
            is_first: true,
            embedding_gatherable: true,
            splits_across_devices: true,
        }
    }

    /// The reported failure: a 6 GB card (4600 MB budget) refused Gemma 2 2B
    /// with `estimated_mb=5447` and `committed_mb=0` — nothing else was using
    /// the GPU at all.
    ///
    /// The estimate was not wrong; the allocation genuinely was that large,
    /// and 2250 MB of it was one f32 embedding table — more than the 1629 MB
    /// the rest of the model weighs. At f16 the same model fits, which is the
    /// whole point: a modest laptop GPU can serve it again.
    #[test]
    fn gemma2_2b_fits_a_6gb_card_now_that_the_embedding_is_f16() {
        const BUDGET_MB: u64 = 4600;
        for ctx in [2048, 6144] {
            let est = estimate_worker_vram_mb(&gemma2_2b(ctx));
            assert!(
                est <= BUDGET_MB,
                "gemma-2-2b at ctx {ctx} estimates {est} MB, over the {BUDGET_MB} MB budget \
                 that made it fall back to the CPU"
            );
        }
    }

    /// Guards the arithmetic itself against a silent regression: the f32
    /// table was 2250 MB, which alone exceeded half the card.
    #[test]
    fn the_gemma2_embedding_table_is_no_longer_the_largest_single_term() {
        let i = gemma2_2b(6144);
        let embedding_mb =
            i.vocab_size * i.embedding_length * EMBEDDING_TABLE_BYTES_PER_ELEMENT / (1024 * 1024);
        assert_eq!(embedding_mb, 1125, "256000 x 2304 x 2 bytes");
        assert!(
            embedding_mb < i.quantized_weight_bytes / (1024 * 1024),
            "the embedding table must no longer outweigh the model's own weights"
        );
    }

    /// Degenerate geometry must not panic or overflow.
    #[test]
    fn degenerate_inputs_are_safe() {
        let z = VramFootprintInputs {
            quantized_weight_bytes: 0,
            host_resident_bytes: 0,
            head_bytes: 0,
            unquantized_bytes_per_element: None,
            vocab_size: 0,
            embedding_length: 0,
            segment_layers: 0,
            kv: crate::inference::split::kv_budget::KvPrice::uniform(
                0,
                0,
                0,
                0,
                crate::inference::layers::KvAttention::Standard,
            ),
            rope_dim: 0,
            effective_context: 0,
            planned_context: 0,
            embedding_gatherable: false,
            splits_across_devices: true,
            is_first: true,
        };
        // Just the process overhead.
        assert_eq!(
            estimate_worker_vram_mb(&z),
            CUDA_PROCESS_OVERHEAD_BYTES / (1024 * 1024)
        );
        let huge = VramFootprintInputs {
            quantized_weight_bytes: u64::MAX,
            host_resident_bytes: 0,
            head_bytes: 0,
            unquantized_bytes_per_element: None,
            vocab_size: u64::MAX,
            embedding_length: u64::MAX,
            segment_layers: u64::MAX,
            kv: crate::inference::split::kv_budget::KvPrice::uniform(
                u64::MAX,
                u64::MAX,
                u64::MAX,
                u64::MAX,
                crate::inference::layers::KvAttention::Standard,
            ),
            rope_dim: u64::MAX,
            effective_context: u64::MAX,
            planned_context: u64::MAX,
            embedding_gatherable: false,
            splits_across_devices: true,
            is_first: true,
        };
        let _ = estimate_worker_vram_mb(&huge); // must not panic
        let _ = estimate_worker_ram_mb(&huge); // the CPU sibling likewise
    }

    /// The two estimators must agree about the model and differ only by terms
    /// that are genuinely device-specific. If they disagree about anything
    /// else, one of the two budgets is wrong.
    ///
    /// There are exactly TWO such terms:
    ///
    /// 1. Per-process overhead — a CPU worker establishes no device context.
    /// 2. The KV ceiling. A GPU worker charges a capped context because it has
    ///    a runtime head-room check that refuses gracefully when a conversation
    ///    outgrows the card; a CPU worker has none, so it prices the whole
    ///    ceiling. See [`ADMISSION_KV_CONTEXT`].
    ///
    /// 3. The KV cache's width. A card keeps the half cache where it applies
    ///    (`layers::kv_storage`, FUTURE_WORK #194) — or f32 plus the flash mirror
    ///    for a grouped-query model where it does not — while a processor keeps
    ///    f32.
    ///
    /// The embedding table is NOT one of them: both devices now read its rows
    /// on demand. It was briefly device-specific, between the CPU gather
    /// landing and the CUDA one, and that is exactly the kind of asymmetry this
    /// test exists to force someone to declare.
    ///
    /// Stated as an equation rather than a tolerance so that adding a third
    /// device-specific term fails here and has to be declared.
    #[test]
    fn ram_and_vram_estimates_differ_only_by_declared_device_specific_terms() {
        let overhead_mb =
            (CUDA_PROCESS_OVERHEAD_BYTES - CPU_PROCESS_OVERHEAD_BYTES) / (1024 * 1024);
        for i in [tinyllama(), llama32_1b(), phi35(), qwen05b_f16()] {
            let vram = estimate_worker_vram_mb(&i);
            let ram = estimate_worker_ram_mb(&i);
            // KV the CPU estimator prices and the GPU one does not, i.e. the
            // context above the cap. Zero for every fixture at or below it,
            // which is what makes those fixtures a control on the overhead
            // term alone.
            let uncapped = i
                .effective_context
                .saturating_sub(i.effective_context.min(ADMISSION_KV_CONTEXT));
            let kv_gap_mb = i.kv.processor.bytes_for(uncapped as usize) / (1024 * 1024);
            // What the card's cache costs beyond (or, as the half cache, short
            // of) the processor's f32 one over the context both charge.
            let charged = i.effective_context.min(ADMISSION_KV_CONTEXT) as usize;
            let card_kv_extra_mb = (i.kv.card.bytes_for(charged) as i64
                - i.kv.processor.bytes_for(charged) as i64)
                / (1024 * 1024);
            // Each estimator truncates its own total to MB, so the difference
            // of two rounded figures can sit 1 MB off the rounded difference.
            // The terms being pinned are tens to hundreds of MB, so a missing
            // one is never mistaken for this.
            let expected = overhead_mb as i64 - kv_gap_mb as i64 + card_kv_extra_mb;
            let got = vram as i64 - ram as i64;
            assert!(
                got.abs_diff(expected) <= 1,
                "the two may differ only by process overhead, the uncapped KV \
                 ceiling and the card cache's width: vram {vram} - ram {ram} = {got} \
                 vs expected {expected}"
            );
        }
    }

    /// qwen2.5-0.5b as HuggingFace ships its "F16" variant: 948 MB of shards
    /// that are NOT quantized, 151k vocabulary, 24 layers.
    fn qwen05b_f16() -> VramFootprintInputs {
        VramFootprintInputs {
            quantized_weight_bytes: 994_156_864,
            host_resident_bytes: 0,
            head_bytes: 0,
            unquantized_bytes_per_element: Some(2),
            vocab_size: 151_936,
            embedding_length: 896,
            segment_layers: 24,
            kv: crate::inference::split::kv_budget::KvPrice::uniform(
                24,
                2,
                2,
                64,
                crate::inference::layers::KvAttention::Standard,
            ),
            rope_dim: 64,
            effective_context: 4096,
            planned_context: 4096,
            is_first: true,
            embedding_gatherable: false,
            splits_across_devices: true,
        }
    }

    /// An unquantized checkpoint costs TWICE its file size on the device.
    ///
    /// candle's `QMatMul::from_arc` dequantizes an F16 / BF16 / F32 tensor to a
    /// dense f32 one rather than keeping it quantized, so the on-disk figure —
    /// which is the right answer for every Q* checkpoint — understates the
    /// dominant term by 2x here. This is an ADMISSION estimate, so being low is
    /// the direction that ends in `CUDA_ERROR_OUT_OF_MEMORY`.
    ///
    /// Latent until 2026-08-10: an unquantized GGUF could not load on a CUDA
    /// node at all (`unsupported dtype for dequantize F16`), so nothing ever
    /// reached the gate with one.
    #[test]
    fn an_unquantized_checkpoint_is_charged_twice_its_file_size() {
        let f16 = qwen05b_f16();
        let as_if_quantized = VramFootprintInputs {
            host_resident_bytes: 0,
            head_bytes: 0,
            unquantized_bytes_per_element: None,
            ..f16
        };

        let with = estimate_worker_vram_mb(&f16);
        let without = estimate_worker_vram_mb(&as_if_quantized);
        let file_mb = f16.quantized_weight_bytes / (1024 * 1024);

        assert_eq!(
            with - without,
            file_mb,
            "an f16 checkpoint must be charged one extra copy of its file size"
        );
        assert!(
            with > file_mb * 2,
            "estimate {with} MB must exceed twice the {file_mb} MB checkpoint \
             (weights are doubled, and the embedding table is on top)"
        );
    }

    /// F32 on disk is already the dtype candle materialises, so it must NOT be
    /// scaled — only the narrower types expand. Getting this wrong would refuse
    /// models that fit.
    #[test]
    fn an_f32_checkpoint_is_not_charged_twice() {
        let f32_ckpt = VramFootprintInputs {
            host_resident_bytes: 0,
            head_bytes: 0,
            unquantized_bytes_per_element: Some(4),
            ..qwen05b_f16()
        };
        let quantized = VramFootprintInputs {
            host_resident_bytes: 0,
            head_bytes: 0,
            unquantized_bytes_per_element: None,
            ..qwen05b_f16()
        };
        assert_eq!(
            estimate_worker_vram_mb(&f32_ckpt),
            estimate_worker_vram_mb(&quantized),
            "f32 weights are already dense f32 on the device"
        );
    }

    /// A CPU worker establishes no device context, so its baseline is lower —
    /// but still counted, because the process itself is not free.
    #[test]
    fn the_cpu_estimate_still_counts_a_process_baseline() {
        let est = estimate_worker_ram_mb(&tinyllama());
        let weights_only = tinyllama().quantized_weight_bytes / (1024 * 1024);
        assert!(
            est > weights_only,
            "estimate {est} MB must exceed the raw weights {weights_only} MB"
        );
    }

    /// An unquantized model's weights figure must explain itself.
    ///
    /// The estimate is right — a 1.2 GB fp16 file measured 2299 MB resident on
    /// this machine — but "2404 MB of weights" for a 1.2 GB file reads as a bug
    /// to whoever is looking at it, and the only thing they can do about it
    /// (fetch a quantised build) is not something the message previously said.
    #[test]
    fn an_unquantized_model_says_why_its_weights_are_bigger_than_the_file() {
        let mut f = ResidentFootprint {
            weights_bytes: 2404 * 1024 * 1024,
            embedding_bytes: 517 * 1024 * 1024,
            kv_bytes: 96 * 1024 * 1024,
            rope_bytes: 0,
            kv_context: 4096,
            weights_expanded: true,
        };
        let msg = describe_cpu_refusal("m", &f, 8192, ContextSource::DeclaredOrDefault, 600, "", 0);
        assert!(msg.contains("2404 MB of weights"), "{msg}");
        assert!(msg.contains("not quantised"), "must say why: {msg}");
        assert!(
            msg.contains("quantised build"),
            "must say what to do: {msg}"
        );

        // A quantized checkpoint costs its bytes on disk and needs no excuse.
        f.weights_expanded = false;
        let msg = describe_cpu_refusal("m", &f, 8192, ContextSource::DeclaredOrDefault, 600, "", 0);
        assert!(msg.contains("2404 MB of weights"), "{msg}");
        assert!(
            !msg.contains("not quantised"),
            "a quantised model must not be told it is unquantised: {msg}"
        );
    }

    /// The number a user called "10x the model's size": phi-3.5-mini (32
    /// layers, 32 KV heads — MHA, no GQA — head_dim 96) at the 32768-token
    /// context they had configured is 0.75 MB of f32 KV per token, 24 GB in
    /// all, on top of 2.3 GB of weights. Correct, and the refusal must SAY so.
    #[test]
    fn a_cpu_refusal_itemises_weights_kv_and_context() {
        let i = VramFootprintInputs {
            quantized_weight_bytes: 2284 * 1024 * 1024,
            host_resident_bytes: 0,
            head_bytes: 0,
            unquantized_bytes_per_element: None,
            vocab_size: 32064,
            embedding_length: 3072,
            segment_layers: 32,
            kv: crate::inference::split::kv_budget::KvPrice::uniform(
                32,
                32,
                32,
                96,
                crate::inference::layers::KvAttention::Standard,
            ),
            rope_dim: 96,
            effective_context: 32768,
            planned_context: 32768,
            is_first: true,
            embedding_gatherable: true,
            splits_across_devices: true,
        };
        let f = cpu_footprint(&i);
        assert_eq!(f.weights_bytes / (1024 * 1024), 2284);
        // Admission now charges the SAME typical context the GPU does; the
        // 32k ceiling is bounded at run time by the worker's KV budget.
        assert_eq!(f.kv_context, ADMISSION_KV_CONTEXT);
        assert_eq!(
            f.kv_bytes / (1024 * 1024),
            32 * 2
                * 32
                * 96
                * ADMISSION_KV_CONTEXT
                * crate::inference::layers::processor_kv_element_bytes()
                / (1024 * 1024)
        );
        let total_mb = (f.total_bytes() + CPU_PROCESS_OVERHEAD_BYTES) / (1024 * 1024);
        assert!(
            total_mb < 13370,
            "the model that was refused at 27 GB is admitted: {total_mb} MB"
        );
        let msg = describe_cpu_refusal(
            "phi-3.5-mini-instruct.q4-k-m",
            &f,
            32768,
            ContextSource::Override,
            13370,
            "`resources.max_ram_mb` is 18000 MB, limited to 70% of the 19100 MB that was free when the node started, so loading a model cannot push it into swap",
            0,
        );
        assert!(msg.contains("2284 MB of weights"), "{msg}");
        assert!(
            msg.contains(&format!(
                "{}-token conversation it is admitted at (its full context is 32768 tokens, set by `inference.max_seq_len_override`",
                ADMISSION_KV_CONTEXT
            )),
            "{msg}"
        );
        assert!(
            msg.contains(
                "budget allows 13370 MB (`resources.max_ram_mb` is 18000 MB, limited to 70%"
            ),
            "{msg}"
        );
        assert!(
            !msg.contains("Lower `inference.max_seq_len_override`"),
            "the override is no longer what stops the model fitting: {msg}"
        );
        // What the old message priced — the whole ceiling — and why it read as 10x.
        // 24,576 MB at f32, half that in the processor's half cache (#174).
        let ceiling = resident_footprint(&i, true, 32768);
        assert_eq!(
            ceiling.kv_bytes / (1024 * 1024),
            24576 * crate::inference::layers::processor_kv_element_bytes() / 4
        );
    }

    /// Experts kept in RAM beside the card (#138 (3)) are refused saying what
    /// the memory is for and what limited the budget — measured 2026-10-14:
    /// Qwen3-30B-A3B Q2_K's 25 layers' experts, 5213 MB, against a GPU node's
    /// default 4997 MB, refused with neither said.
    #[test]
    fn a_refusal_of_experts_kept_in_ram_says_what_they_are_and_what_limited_the_budget() {
        let msg = describe_experts_refusal(
            "qwen3-30b-a3b-instruct-2507-q2-k",
            5213,
            25,
            4997,
            "auto-sized to 4997 MB from 15991 MB of RAM",
            0,
        );
        assert!(
            msg.contains("5213 MB of memory for the experts of 25 of its layers"),
            "{msg}"
        );
        assert!(
            msg.contains("budget allows 4997 MB (auto-sized to 4997 MB from 15991 MB of RAM)"),
            "{msg}"
        );
        assert!(
            msg.ends_with("free memory by unloading another model."),
            "{msg}"
        );
    }

    #[test]
    fn the_budget_note_names_what_limited_it() {
        // The reporter's machine: max_ram_mb 18000, 14773 MB free at the time.
        let b = RamBudget::from_machine(18000, 18000, 32000, 14773);
        assert_eq!(b.live_headroom_mb, 14773 / 100 * 70);
        // Refused by the LIVE headroom, not the cap — and the note says so.
        let (figure, note) = b.limiting_figure(0, 13149);
        assert_eq!(figure, b.live_headroom_mb);
        // 14773 / 100 * 70 = 10290 (integer arithmetic — which is also why the
        // reporter's second figure was a round 10500: 15000 MB free at boot).
        assert_eq!(b.live_headroom_mb, 10290);
        assert!(
            note.starts_with("`resources.max_ram_mb` is 18000 MB; right now 14773 MB of memory is free and SwarmLLM uses at most 70% of that (10290 MB)"),
            "{note}"
        );
        // Refused by the cap when the cap is what it hit.
        let (figure, note) = b.limiting_figure(12000, 7000);
        assert_eq!(figure, 18000);
        assert_eq!(note, "`resources.max_ram_mb` is 18000 MB");
        // Auto-sized cap names its derivation.
        assert_eq!(
            RamBudget::from_machine(12800, 0, 16000, 15000).cap_source(),
            "auto-sized to 12800 MB from 16000 MB of RAM"
        );
    }

    /// On a small machine nearly full, the worker's margin is what leaves
    /// nothing — and the note says that, not "70% of 315 MB (0 MB)" (field
    /// report 2026-12-18: an 8 GB node with 315 MB free).
    #[test]
    fn the_budget_note_names_the_margin_when_the_margin_binds() {
        if headroom_floor_enabled() {
            return;
        }
        let b = RamBudget::from_machine(5600, 0, 7997, 315);
        assert_eq!(
            b.live_headroom_mb, 0,
            "315 MB free is under the 400 MB margin"
        );
        let (figure, note) = b.limiting_figure(0, 400);
        assert_eq!(figure, 0);
        assert!(
            note.ends_with(
                "right now 315 MB of memory is free and SwarmLLM always leaves 400 MB of this \
                 computer's memory for everything else, so 0 MB is left for models"
            ),
            "{note}"
        );
        assert!(!note.contains("70%"), "{note}");
    }

    /// #266: a budget judges the owner's request against the owner's cap and
    /// the swarm's against the contribution level's; the live anti-swap
    /// headroom is the machine's and binds both, and a refusal names whose cap
    /// it was.
    #[test]
    fn a_budget_judges_the_owner_against_the_owners_cap_and_the_machine_for_both() {
        use crate::inference::process_pool::Requester;
        let machine = RamBudget::from_machine(4997, 0, 15991, 13000).with_owners_cap(12792);
        let swarm = machine.judging(Requester::Swarm(None));
        let owner = machine.judging(Requester::Owner);
        assert!(
            !swarm.allows(0, 5213),
            "31% of RAM refuses the 30B's experts"
        );
        assert!(owner.allows(0, 5213), "the owner's cap admits them");
        assert_eq!(owner.limiting_figure(5213, 9000).0, 12792);
        assert_eq!(
            owner.cap_source(),
            "auto-sized to 12792 MB from 15991 MB of RAM for this computer's own requests"
        );
        assert_eq!(
            swarm.cap_source(),
            "auto-sized to 4997 MB from 15991 MB of RAM"
        );

        // A busy machine refuses the owner too: the headroom is not theirs to waive.
        let busy = RamBudget::from_machine(4997, 0, 15991, 4000)
            .with_owners_cap(12792)
            .judging(Requester::Owner);
        assert!(!busy.allows(0, 3000), "70% of 4000 MB free is 2800");

        // But for a Mac's, which compresses other programs' memory for its owner
        // (#794): 4 GB untouched and 4.5 by compressing are 70% of 8.5 for them,
        // 70% of 4 for the swarm, and nothing for it once the Mac is short.
        let memory = |by_compressing_mb: u64, short| crate::daemon::machine_memory::MachineMemory {
            by_compressing_bytes: by_compressing_mb << 20,
            short,
            ..Default::default()
        };
        let mac = RamBudget::from_machine(12800, 0, 16384, 4096);
        let fine = mac.with_the_systems_word(memory(4608, false));
        assert_eq!(fine.judging(Requester::Swarm(None)), fine);
        assert_eq!(fine.live_headroom_mb, 2800);
        let owners = fine.judging(Requester::Owner);
        assert_eq!((owners.available_mb, owners.live_headroom_mb), (8704, 6090));
        let note = owners.limiting_figure(0, 7000).1;
        assert!(
            note.contains("8704 MB of memory is free or can be"),
            "{note}"
        );
        let short = mac.with_the_systems_word(memory(4608, true));
        let swarm = short.judging(Requester::Swarm(None));
        assert!(!swarm.allows(0, 1), "{swarm:?}");
        assert!(swarm.limiting_figure(0, 1).1.contains("short of memory"));
        // Nor is it planned for once idle models are gone, or offered.
        assert!(!swarm.allows_after_reclaim(3000, 1, 3000), "{swarm:?}");
        assert!(!short.after_unloading(3000).allows(0, 1), "{short:?}");
        // The owner has what is untouched, and no more.
        let owners = short.judging(Requester::Owner);
        assert!(owners.allows(0, 2800) && !owners.allows(0, 2801));
        assert!(owners.allows_after_reclaim(3000, 4900, 3000));
        // Judged twice is judged once.
        let once = fine.judging(Requester::Owner);
        assert_eq!(once.judging(Requester::Owner), once);

        // An explicit `max_ram_mb`, or no machine reading, is one cap for all.
        let fixed = RamBudget::cap_only(6000).judging(Requester::Owner);
        assert_eq!(fixed.cap_mb, 6000);
    }

    /// The budget is a snapshot taken at admission: the same cap judges
    /// differently as free memory changes, which is the point — a restart
    /// while memory was busy must not set the verdict for the rest of the
    /// daemon's life (external report, 2026-08-21: 13370 MB one day, 10500 MB
    /// the next, 14773 MB actually free).
    #[test]
    fn the_live_budget_follows_free_memory_not_the_moment_the_node_started() {
        let busy = RamBudget::from_machine(18000, 18000, 32000, 15000);
        let quiet = RamBudget::from_machine(18000, 18000, 32000, 26000);
        assert!(
            !busy.allows(0, 13149),
            "10500 MB of headroom refuses a 13 GB model"
        );
        assert!(quiet.allows(0, 13149), "18200 MB of headroom admits it");
        // The cap still binds regardless of how much is free.
        assert!(!quiet.allows(6000, 13149));
        // Unreadable free memory judges by the cap alone — never invents a limit.
        let unknown = RamBudget::from_machine(18000, 18000, 0, 0);
        assert!(unknown.allows(0, 17999));
        assert!(!unknown.allows(0, 18001));
        assert_eq!(RamBudget::cap_only(6000).live_headroom_mb, u64::MAX);
        // KV headroom for the admitted model: the tighter of the two limits —
        // here the 18000 cap, just under the 18200 MB live headroom…
        assert_eq!(quiet.headroom_after(13149, 13149), 18000 - 13149);
        // …and the live term when THAT is tighter.
        assert_eq!(busy.headroom_after(5000, 5000), 10500 - 5000);
    }
}

#[cfg(test)]
mod floor_tests {
    use super::*;

    /// Gotcha #482. A nearly-full machine must now actually refuse. The old
    /// floor admitted 4000 MB against 2048 MB free — the project's own test
    /// for it was named `a_binding_floor_admits_more_than_is_actually_free`,
    /// which is the defect stated as an assertion.
    #[test]
    fn a_nearly_full_machine_refuses_a_model_that_would_swap() {
        // 16 GB machine with 2 GB free: 70% of it is 1400 (the divide truncates
        // first), but the worker keeps 819.2 MB (5% of 16 GB) free beside any
        // conversation, so 1228 is all it would honour (#219).
        let loaded = RamBudget::from_machine(13107, 0, 16384, 2048);
        assert_eq!(loaded.live_headroom_mb, 1228);
        assert!(
            !loaded.allows(0, 4000),
            "4000 MB against 2048 MB free is a swap, not an admission"
        );
        assert!(
            loaded.allows(0, 1200),
            "what genuinely fits is still admitted"
        );
        assert!(
            !loaded.allows(0, 1300),
            "1300 MB would leave the worker under its own margin, with no room \
             for a single conversation"
        );
    }

    /// The room a node offers the swarm is never more than its own worker would
    /// let a conversation use (#219). `9594e1ff` offered every TinyLlama layer
    /// and refused a 43-token prompt: "0 MB available for conversations".
    /// Asserted over machine sizes and fill levels, against the worker's own
    /// reconciliation, so a change to either side that breaks the pairing fails.
    #[test]
    fn a_node_never_offers_room_its_own_worker_would_refuse() {
        use crate::inference::split::kv_budget::budget_reconciled_with_device;
        for total in [4096u64, 8192, 16384, 32768, 65536] {
            for available in (64..=total).step_by(64) {
                let offered = live_headroom_mb(available, total, false);
                let honoured =
                    budget_reconciled_with_device(u64::MAX / 2, 0, 0, available << 20, total << 20)
                        >> 20;
                assert!(
                    offered <= honoured,
                    "{total} MB machine with {available} MB free offers {offered} MB, \
                     its worker would honour {honoured} MB"
                );
            }
        }
        // The shape seen live: little free on a 16 GB machine offers nothing.
        assert_eq!(live_headroom_mb(600, 16384, false), 0);
    }

    /// An idle machine is unaffected — the floor never decided there, so
    /// removing it changes nothing for the common case.
    #[test]
    fn an_idle_machine_is_unchanged() {
        let idle = RamBudget::from_machine(13107, 0, 16384, 14336);
        assert_eq!(idle.live_headroom_mb, 10010); // 14336/100*70, divide truncates first
        assert!(idle.allows(0, 9000));
    }

    /// **What an unload gives back is counted as the spawn will read it**
    /// (#372): 70% of what is then free, never the headroom now plus the whole
    /// of it. The field case (2026-10-29): a head with a 70B's `[0,70)` loaded
    /// (27,000 MB charged, 19,663 MB free) planned the whole model in that
    /// worker's place, retired it, and its spawn refused 36,798 MB against
    /// 32,620 — 70% of the 46,663 MB then free.
    #[test]
    fn the_memory_an_unload_gives_back_is_counted_as_the_spawn_reads_it() {
        let now = RamBudget::from_machine(46_000, 46_000, 65_536, 19_663);
        let after = RamBudget::from_machine(46_000, 46_000, 65_536, 19_663 + 27_000);
        assert_eq!(after.live_headroom_mb, 32_620, "the refusal's own figure");
        assert_eq!(
            now.headroom_after_reclaim(27_000, 27_000),
            32_620,
            "the plan's room after the unload is the spawn's"
        );
        assert!(
            !now.allows_after_reclaim(27_000, 36_798, 27_000),
            "the run the spawn refused is not planned"
        );
        assert!(
            after.allows(0, 32_000) && now.allows_after_reclaim(27_000, 32_000, 27_000),
            "what the spawn admits, the plan still offers"
        );
        for total in [8_192u64, 16_384, 65_536] {
            for available in (512..total).step_by(1_024) {
                for reclaim in [512u64, 4_000, total / 2] {
                    let planned = RamBudget::from_machine(total, 0, total, available)
                        .headroom_after_reclaim(reclaim, reclaim);
                    let spawn =
                        RamBudget::from_machine(total, 0, total, (available + reclaim).min(total))
                            .live_headroom_mb;
                    assert!(
                        planned <= spawn,
                        "{total} MB machine, {available} MB free, {reclaim} MB unloaded: \
                         planned {planned} MB, the spawn reads {spawn} MB"
                    );
                }
            }
        }
        assert_eq!(
            RamBudget::cap_only(8_000).headroom_after_reclaim(4_000, 4_000),
            8_000,
            "an unreadable machine stays unjudged"
        );
    }

    /// Both behaviours, through the pure helper, so the change is visible as a
    /// change rather than asserted only in its new form.
    #[test]
    fn the_floor_is_what_made_the_guard_inert() {
        let (available, total) = (2048, 16384);
        // 70% of 2048 is 1400; the worker's own 819.2 MB margin bounds it to 1228 (#219).
        assert_eq!(live_headroom_mb(available, total, false), 1228);
        assert_eq!(
            live_headroom_mb(available, total, true),
            4096,
            "with the floor the guard reports a quarter of the machine as free \
             when 2 GB is"
        );
        assert!(
            live_headroom_mb(available, total, true) > available,
            "the floor claimed more headroom than the machine had free at all"
        );
    }

    /// Unreadable memory is not judged, and must never read as a zero budget.
    #[test]
    fn unreadable_memory_is_not_judged() {
        let unknown = RamBudget::from_machine(13107, 0, 16384, 0);
        assert_eq!(unknown.live_headroom_mb, u64::MAX);
        assert!(!unknown.floor_is_binding());
        assert!(unknown.allows(0, 13000), "the cap alone decides");
    }

    /// The reporting stays: `floor_is_binding` now says how loaded a machine
    /// has to be for the removed floor to have mattered, which is what the
    /// admission DIAG line carries.
    #[test]
    fn the_diagnostic_still_names_the_loaded_case() {
        assert!(RamBudget::from_machine(13107, 0, 16384, 2048).floor_is_binding());
        assert!(!RamBudget::from_machine(13107, 0, 16384, 14336).floor_is_binding());
    }
}
