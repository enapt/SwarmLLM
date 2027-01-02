//! Split inference engine using candle for layer-range execution.
//!
//! This module enables true distributed inference where each node processes
//! only the transformer layers it holds, forwarding hidden-state activations
//! between nodes. Uses candle for direct tensor computation with quantized
//! GGUF weights.

mod block_drafter;
mod draft;
mod end_drafter;
mod entry;
mod executor;
mod gguf_meta;
pub(crate) mod hybrid;
pub(crate) mod kv_budget;
pub(crate) mod kv_cache;
pub(crate) mod kv_write;
#[cfg(feature = "candle-cuda")]
pub(crate) use kv_write::pair_written_in_one_launch;
mod learned;
mod loader;
mod model;
mod mtp;
mod per_layer;
mod prefix_cache;
mod rope;
mod row_tree;
pub(crate) mod saved_prompts;
mod shard_reader;
mod shared_kv_head;
mod sibling_drafter;
mod spelled;
mod stand_in;
#[cfg(test)]
pub(crate) mod tests;
mod token_embedding;
pub(crate) mod view;
mod word_groups;

// Re-export types from extracted modules so external `crate::inference::split::X` paths still work.
pub(crate) use super::layers::moe_bank;
pub(crate) use super::layers::{
    AttentionSinks, DeepSeekMeta, DeltaNetWeights, DenseBeside, ExpertBiases, ExpertFfn,
    ExpertRows, ExpertScales, FfnVariant, GroupedValueHeads, InputProjections, KernelOrder,
    LayerVariant, LayerWeights, MlaWeights, Mlp, MoeFfn, MoeGatingFunc, MoeRoutingConfig,
    OutputGate, PerLayerEmbedding, QMatMul, Qwen35AttnWeights, SsmState, StackedExperts,
    ValueHeadOrder,
};
pub(crate) use super::model_arch::Activation;
pub use super::model_arch::ModelArch;
pub use super::shard_layout::{
    available_layer_ranges_from_manifest, compute_layer_shard_layouts, head_part,
    part_serves_layers, parts_at_the_ends, parts_that_finish, HeldParts, LayerShardLayout,
};
pub use super::tensor_util::{
    bytes_to_tensor, raw_f32_to_tensor_bytes, rows_to_bytes, sample_token,
    sample_token_with_params, sample_token_with_params_history, tensor_bytes_add, tensor_to_bytes,
    tensor_to_bytes_q8_0, tensor_to_raw_f32,
};
pub use super::tokenizer::{BpeTokenizer, SplitTokenizer, SpmTokenizer};

// Re-export from submodules so that `crate::inference::split::SplitModel` etc. continue to work.
#[cfg(all(test, feature = "candle-cuda"))]
pub(crate) use self::block_drafter::card::PTX as BLOCK_CONV_PTX;
pub(crate) use self::block_drafter::{
    block_drafter_on, block_drafter_on_the_processor_anyway,
    charged_beside_a_first_segment as block_drafter_charged_beside_a_first_segment,
    drafter_cache_ends_at, drafts_go_together, plan_in as block_drafter_plan_in, BlockCache,
    BlockDrafter, Drafting, BLOCK_CATCH_UP_CHUNK, BLOCK_DRAFTER_FILE, BLOCK_MOST_POSITIONS,
    BLOCK_PROMPT_ROWS,
};
pub(crate) use self::draft::{guesses_through_far_run, words_with_odds, CoupledGuessing};
pub use self::draft::{FlowGrowth, FlowStep, TreeGrowth};
pub(crate) use self::end_drafter::{
    end_drafter_on, end_drafter_on_processors, END_DRAFTER_FILE, TOKEN_TABLE_FILE,
    TOKEN_TABLE_TENSOR,
};
pub use self::entry::BatchItem;
pub use self::entry::{trim_split_model_cache, SplitModelEntry, SplitModelKey};
pub use self::executor::{Capture, SkipBridge};
#[cfg(any(feature = "candle-cuda", test))]
#[cfg(test)]
pub(crate) use self::gguf_meta::table_home_is_the_machine;
pub(crate) use self::gguf_meta::{
    bank_shape, banked_expert_bytes, host_resident, kv_layers, kv_sources, layer_is_recurrent,
    queries_scaled, routed_expert_bytes, segment_tensor, token_table_in_system_memory, BankShape,
    SegmentTensor, SlidingWindow, TableFacts, PER_LAYER_TOKEN_TABLE,
};
pub use self::gguf_meta::{
    ensure_gguf_header, explain_gguf_parse_error, gguf_arch_str, read_gguf_header,
    save_gguf_header, CachedHeader, GgufTensorMeta, GgufTokenizerMeta, HeaderCache, KeptOffTheCard,
    ModelRefusal, SidecarSpec, TensorLocation, ROPE_FREQS_FILENAME, TIED_OUTPUT_FILENAME,
    UNREADABLE_GGML_TYPES, UNREADABLE_QUANTIZATION,
};
pub(crate) use self::gguf_meta::{tensor_byte_size, tensor_bytes_in_memory};
pub use self::kv_cache::{KvCacheStore, KvHome, KvOccupancy};
pub(crate) use self::learned::{LearnedGuesser, LearnedShape};
pub use self::loader::repack_processor_weights_here;
pub(crate) use self::loader::{
    card_free_by_the_driver, card_free_for_a_load, card_pool_reusable_for_a_load,
    take_last_shard_load,
};
pub use self::model::SplitModel;
pub(crate) use self::mtp::{head_in_shape, mtp_on, split_guess_head_on};
pub(crate) use self::mtp::{
    GuessOver, GuessPick, MtpCache, DRAFT_MOST_OWN_WORDS, MTP_CATCH_UP_CHUNK, MTP_MOST_POSITIONS,
    MTP_PROMPT_ROWS,
};
pub(crate) use self::per_layer::PerLayerInputs;
pub(crate) use self::prefix_cache::FoundPrompt;
pub use self::prefix_cache::{
    compute_block_hashes, deserialize_snapshot, deserialize_snapshot_full,
    serialize_snapshot_with_block_size, snapshot_is_finite, verify_token_hash_chain, KvSnapshot,
    LetGo, PrefixCache, Saved, Segmenting, SnapshotHome, SnapshotRoom, SnapshotSegment,
    KV_SNAPSHOT_MAGIC, KV_SNAPSHOT_VERSION,
};
pub(crate) use self::rope::check_rope_freqs;
pub(crate) use self::row_tree::RowTree;
pub use self::shard_reader::{resolve_sidecars, SidecarTensor};
pub(crate) use self::shared_kv_head::{
    gemma_helper_on, helper_charged_in, helper_reads_a_run, ReplyRows, HELPER_READS_LAYERS,
    SHARED_KV_HEAD_FILE,
};
#[cfg(test)]
pub(crate) use self::sibling_drafter::SIBLING_LEAVES_CONTEXT_OVER;
pub(crate) use self::sibling_drafter::{
    carried_into_a_new_reply, sibling_may_start, ConversationsHold, Decoded, SiblingAttach,
    SiblingDrafter, SiblingJoinsCard, SiblingPace, SIBLING_CONVERSATION, SIBLING_MOST_POSITIONS,
    SIBLING_TIMED_FROM,
};
pub(crate) use self::spelled::SpelledWords;
pub use self::stand_in::{
    PriorFit, RunStandIn, StandInPrior, PRIOR_ROWS, STAND_IN_CARRY, STAND_IN_CARRY_POSITIONS,
    STAND_IN_WINDOW,
};
pub(crate) use self::token_embedding::table_supports_row_gather;
pub(crate) use self::token_embedding::TokenEmbedding;
pub(crate) use self::word_groups::{reading_layer, TableOnDisk, WordGroups};

/// Context length served by default, for a model that declares at least this
/// much. A model declaring less keeps its own figure.
///
/// **8192 since 2026-08-18, up from 4096, because 4096 could not hold an
/// agentic client's opening message.** Those send their whole tool schema as a
/// system prompt before the user has said anything — one measured at ~5000
/// tokens — so the very first request failed with "Sequence length exceeds
/// model context window", advising the caller to shorten a prompt that is not
/// theirs to shorten. This project ships an MCP server, an Anthropic-compatible
/// surface and a Claude Code integration, so that was the flagship path failing
/// out of the box.
///
/// The obvious objection is memory, and it is answered in two places rather
/// than by keeping the default small:
///
/// - A KV cache grows on demand (`layers::new_kv_cache`), so raising the
///   ceiling costs nothing until a conversation actually gets long.
/// - GPU admission is capped independently at
///   `model::auto_manage::vram::ADMISSION_KV_CONTEXT`, so this raise does
///   not re-price what a card must have free to load a model at all. That
///   decoupling is deliberate: tying them would mean raising the default
///   silently pushed models off GPUs, which is the exact failure the cap was
///   added to end.
///
/// **65,536 since 2026-12-14, because 8192 refused every OpenClaw first turn**
/// (FUTURE_WORK #604): OpenClaw 2026.12.10 opens at 6,000-8,000 tokens with its
/// tool schemas deferred and 40,191 with every schema, plus the reply it
/// reserves, so the plugin's README had to tell every new user to edit
/// `config.toml` before the first reply — and a user who raised their own
/// ceiling still found no peer that would serve the conversation, since every
/// computer on the default advertised 8192. The reason that kept it at 8192 had
/// gone: the CPU admission estimate stopped pricing the ceiling (it charges
/// `ADMISSION_KV_CONTEXT`, like the card's — `vram::KvCharge::positions`), and a
/// growing cache is refused at runtime against the worker's budget on EVERY
/// memory home, card included (`SplitExecutor` → `claim_room` →
/// `SwarmError::LocalMemoryUnavailable`, which the router re-plans). What the
/// ceiling still sizes is the RoPE tables (`ctx × rope_dim/2 × 8` bytes a set:
/// ~34 MB at 65,536 for a 128-wide head, ~67 MB a set for Gemma's 256), the
/// figure `/v1/models` reports, and the ceiling peers plan by.
///
/// Prior art: llama.cpp's server defaults `-c` to the model's declared context
/// and shrinks it to fit memory (`--fit`, a 4096 floor); vLLM takes the declared
/// `max_model_len`; Ollama tiers by memory (4K / 32K / 256K) and recommends at
/// least 64K for agents. All of them reserve the cache up front, which is why
/// they shrink; ours grows on demand, so the ceiling only bounds a conversation
/// and stays a fixed figure. Never Ollama's silent truncation: a longer prompt
/// is refused out loud (`error::longer_than_served`). Users wanting more still
/// set `inference.max_seq_len_override`; the guard is
/// `the_default_context_holds_an_agents_first_turn`.
pub(crate) const DEFAULT_MAX_SEQ_LEN: usize = 65_536;

/// The context assumed for a file whose header states none. Kept at the 8192
/// that used to be the default rather than following it up: positions past what
/// a model was trained on degrade it, and a file that does not say cannot be
/// trusted to reach 65,536 (llama.cpp refuses such a file outright).
pub(crate) const UNDECLARED_CONTEXT_LENGTH: usize = 8192;
// A file that states no context is never trusted to the default's length.
const _: () = assert!(UNDECLARED_CONTEXT_LENGTH < DEFAULT_MAX_SEQ_LEN);

/// How many positions of one conversation's cache a node PLANS memory for
/// where its user set no ceiling of their own: the layers a card placement
/// keeps on the card (`process_pool::card_kv_bytes_of_split`) and the room a
/// drafter must leave beside its model ([`SplitModel::planned_seq_len`]). The
/// served ceiling ([`DEFAULT_MAX_SEQ_LEN`]) bounds what a node ACCEPTS; this
/// bounds what it reserves before any conversation exists. A longer one grows
/// past it at runtime and is refused where the memory runs out, which the
/// router re-plans (the mechanism #604 raised the ceiling on). Admission's own
/// charge was decoupled the same way in August (`vram::ADMISSION_KV_CONTEXT`);
/// these two planners were not, and charged the ceiling.
///
/// The 8,192 the ceiling was until #604. Raised to 65,536 with nothing apart,
/// every card placement lost speed (#608, the first cut's release check,
/// 2026-12-15, the same machine and sitting as the previous release): a 7B on
/// an 8 GB card lost its sibling drafter, which must leave half a context
/// beside it (224 MB at 8,192, 1,792 MB at 65,536), 86-89 → 76-77 tok/s; a
/// 14B kept 17 of its 48 layers on the card instead of 26, 14.2-14.6 → 9.4-10.7;
/// the 30B-A3B left 32 of its 48 layers to the processor, 31.6 → 23.1-23.5.
///
/// Prior art: vLLM keeps the ceiling (`max_model_len`) apart from the cache it
/// reserves (`gpu_memory_utilization`), and llama.cpp's fitting brings the
/// context down before any layer leaves the card (`common/fit.cpp`).
pub(crate) const PLANNED_CONTEXT: usize = 8192;
const _: () = assert!(PLANNED_CONTEXT <= DEFAULT_MAX_SEQ_LEN);

/// **The single answer to "how long a conversation is memory planned for"**
/// for a model declaring `declared` tokens. A ceiling the user set is planned
/// for whole — they asked for that room, as before #604 — and otherwise the
/// served context capped at [`PLANNED_CONTEXT`]. Never more than the served
/// context ([`effective_context_length_with`]); the guard is
/// `memory_is_planned_for_the_old_default_not_the_ceiling`.
pub fn planned_context_length_with(declared: usize, override_cap: Option<usize>) -> usize {
    match override_cap {
        Some(cap) if cap > 0 => declared.min(cap),
        _ => declared.min(PLANNED_CONTEXT),
    }
}

/// How long a conversation this node will actually serve for a model that
/// declares `declared` tokens of context.
///
/// **The single answer to "what is this model's context here".** The rule is
/// two lines and was written out three times — the loader (which sizes the KV
/// cache and RoPE tables), the VRAM estimator (which charges for it) and now
/// `/v1/models` (which tells clients). Three copies of a number that has to
/// agree is how a node ends up charging for one context and serving another.
///
/// An explicit `inference.max_seq_len_override` wins; otherwise the shipped
/// default caps it, the way llama.cpp's `-c` defaults to a fixed figure rather
/// than to whatever the model advertises. Neither can raise the figure above what the
/// model itself declares.
///
/// Reported 2026-08-10: a client registered a 32k-capable model at its declared
/// length, the node served 4096, and the mismatch surfaced as "400 tokens of
/// prompt plus 4096 reserved" with no room for a prompt. The number was only
/// ever in the daemon's log, so nothing the client read could have known it —
/// which is why this now also feeds `max_model_len` on `/v1/models`.
pub fn effective_context_length(declared: usize) -> usize {
    effective_context_length_with(declared, max_seq_len_override())
}

/// [`effective_context_length`] against an explicitly supplied override.
///
/// The daemon keeps the override in its own atomic — the process-global above
/// belongs to the worker and is set at spawn — so it needs to apply the same
/// rule to a different source. Pure, so the rule is testable without either.
pub fn effective_context_length_with(declared: usize, override_cap: Option<usize>) -> usize {
    match override_cap {
        Some(cap) if cap > 0 => declared.min(cap),
        _ => declared.min(DEFAULT_MAX_SEQ_LEN),
    }
}

/// Process-global override for the GGUF `context_length` value. When non-zero,
/// the loader clamps `context_length` to this number before allocating the
/// KV cache and RoPE tables. Set at worker startup from `--max-seq-len-override`.
/// 0 = use the GGUF value verbatim.
pub static MAX_SEQ_LEN_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// KV-cache budget handed to a CPU worker by the daemon at spawn
/// (`--kv-budget-bytes`), process-global like the override above. `0` = none
/// (no budget → no runtime guard, the pre-2026-08-21 behaviour). Computed by
/// `ModelProcessPool` at admission as the model's typical-context KV charge
/// plus whatever of the node's RAM budget is still uncommitted, so the cache
/// may grow into free memory and is refused — with a 503 that re-routes —
/// before it would swap.
pub static CPU_KV_BUDGET_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many of a segment's layers this worker should place on the graphics
/// card, when the daemon has decided on a partial split.
///
/// `0` means no partial limit — place the segment wherever the device says,
/// which is the all-or-nothing behaviour that predates hybrid offload. It is
/// not ambiguous with "zero layers on the card", because `gpu_layers = 0` sets
/// `force_cpu` and the loader never reaches a card at all.
///
/// Set once from `--gpu-layers`, the same way [`CPU_KV_BUDGET_BYTES`] is set
/// from `--kv-budget-bytes`: the daemon decides, the worker obeys. Graphics
/// memory has one owner and it is not this process.
pub static GPU_LAYER_LIMIT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The partial-split limit, or `None` when the segment is not being split.
pub(crate) fn gpu_layer_limit() -> Option<usize> {
    match GPU_LAYER_LIMIT.load(std::sync::atomic::Ordering::Relaxed) {
        0 => None,
        n => Some(n),
    }
}

/// How many of a segment's card-held mixture-of-experts layers, from the
/// start, keep their routed experts in the machine's memory while the rest of
/// each layer stays on the card (FUTURE_WORK #138 (3), llama.cpp's
/// `--n-cpu-moe`; `hybrid::LayerPlacement::with_experts_on_the_processor`).
/// `0` = none. Set once from `--cpu-moe-layers`, like [`GPU_LAYER_LIMIT`].
pub static CPU_EXPERT_LAYERS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// `inference.prefill_chunk_tokens` as this worker was started with — the
/// configured ceiling of a prompt forward
/// (`prefill_pacer::prompt_chunk_ceiling`), which a sliding-window layer's
/// cache holds beside its window (`SplitModel::widest_prompt_forward`,
/// FUTURE_WORK #281). Set once in `run_worker`, like [`CPU_EXPERT_LAYERS`];
/// the setting's default until then. 0 reads a prompt in one forward.
pub static PROMPT_CHUNK_TOKENS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(128);

/// The slots each layer keeping its experts in the machine's memory keeps
/// on the card — its expert bank (#366 (5)), sized by the pool
/// (`process_pool::expert_banks_for_card`). `0` = none. Set once from
/// `--expert-slots`, like [`CPU_EXPERT_LAYERS`].
pub static EXPERT_SLOTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// [`EXPERT_SLOTS`], or `None` when the spawn's layers keep no bank.
fn expert_slots() -> Option<usize> {
    match EXPERT_SLOTS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => None,
        n => Some(n),
    }
}

/// The expert-bank slots `SWARMLLM_EXPERT_SLOTS` asks every banked placement
/// for (#366 (5)), or `None`: a test switch the pool takes in place of the
/// slots the card's room holds (`process_pool::expert_banks_for_card`).
pub(crate) fn expert_slots_asked() -> Option<usize> {
    static ASKED: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| {
        std::env::var("SWARMLLM_EXPERT_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
    })
}

/// [`CPU_EXPERT_LAYERS`], or `None` when every card-held layer keeps its experts.
pub(crate) fn cpu_expert_layers() -> Option<usize> {
    match CPU_EXPERT_LAYERS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => None,
        n => Some(n),
    }
}

/// Where ONE range's layers go — the two numbers the loader obeys
/// (`SplitLoadOptions::gpu_layers` / `cpu_expert_layers`), for a range the
/// daemon placed on its own (FUTURE_WORK #265).
///
/// `--gpu-layers` and `--cpu-moe-layers` were sized at spawn for the FIRST
/// range against the room the card had then, and the loader applied them to
/// every range the worker loaded after it, while the daemon charged each later
/// range to the card whole: a range the loader would have put mostly in RAM
/// was refused for card memory it never needed (report #037: "8 layers 40..48
/// … need about 3016 MB more"), and one the card could take whole was split
/// anyway. A later range is now placed by the daemon from the room each device
/// has, and the worker is told before its first forward
/// (`DaemonMsg::PlaceRange`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RangePlacement {
    /// The range's first N layers on the card and the rest on the processor;
    /// `None` puts every one on the card.
    pub gpu_layers: Option<usize>,
    /// Of the card-held layers, the first N keep their routed experts in the
    /// machine's memory; `None` keeps none there.
    pub cpu_expert_layers: Option<usize>,
    /// Each layer keeping its experts in the machine's memory also keeps this
    /// many of them in slots on the card — an expert bank (#366 (5),
    /// `layers::moe_bank`); `None` or 0 keeps none.
    #[serde(default)]
    pub expert_slots: Option<usize>,
}

impl RangePlacement {
    /// Every layer of the range on the card, its experts with it.
    pub const ON_THE_CARD: Self = Self {
        gpu_layers: None,
        cpu_expert_layers: None,
        expert_slots: None,
    };
}

/// The placements the daemon sent for ranges after the spawn's, by
/// `[layer_start, layer_end)`. A range with none is placed as the spawn said.
static RANGE_PLACEMENTS: std::sync::Mutex<Vec<((usize, usize), RangePlacement)>> =
    std::sync::Mutex::new(Vec::new());

/// Record where `[layer_start, layer_end)` goes, or with `None` forget it so
/// the range is placed as the spawn said. Called from the worker's message
/// loop, which handles messages in order, so it lands before the forward that
/// loads the range.
pub fn place_range(layer_start: usize, layer_end: usize, placement: Option<RangePlacement>) {
    let mut placements = RANGE_PLACEMENTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    placements.retain(|(range, _)| *range != (layer_start, layer_end));
    if let Some(placement) = placement {
        placements.push(((layer_start, layer_end), placement));
    }
}

/// Where the loader puts `[layer_start, layer_end)`: the daemon's placement
/// for that range when it sent one, else the spawn's (`--gpu-layers`,
/// `--cpu-moe-layers`). The ONE answer every load path asks.
pub(crate) fn placement_of(layer_start: usize, layer_end: usize) -> RangePlacement {
    RANGE_PLACEMENTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .find(|(range, _)| *range == (layer_start, layer_end))
        .map(|&(_, placement)| placement)
        .unwrap_or(RangePlacement {
            gpu_layers: gpu_layer_limit(),
            cpu_expert_layers: cpu_expert_layers(),
            expert_slots: expert_slots(),
        })
}

/// The output head this model process already holds, LENT for the load of
/// one range (#458). A split's first segment keeps the file's head for the
/// guess head or block drafter beside it (`SplitModel::drafter_head`), and a
/// range ending the model reads the same `output.weight` — on Qwen3.8-27B a
/// second 994 MB copy, which a near-full 8 GB card refused (`[63..64)`: 1,336
/// MB of weights against 1,261 free), ending the worker that had run the
/// prompt and pinning the whole model to the processor for the retry. Set by
/// [`OutputHeadLent::of`] around a worker's load and asked by the loader
/// ([`lent_output_head`]) at both places it reads that tensor: a range that
/// ends the model, and a first segment's borrowed head.
///
/// Prior art: vLLM's EAGLE and MTP drafters load no head of their own and
/// share the target's `lm_head` (`Llama4ForCausalLMEagle` skips its
/// `lm_head` weights, "tied with target model"); llama.cpp's MTP reads the
/// model's own `output`. Here the sharing runs both ways inside one process,
/// as a tied model's head already shares `token_embd` (`QMatMul::from_arc`).
static LENT_OUTPUT_HEAD: std::sync::Mutex<Option<QMatMul>> = std::sync::Mutex::new(None);

/// Does a range share the output head its model process already holds
/// (#458)? A/B `SWARMLLM_SHARE_OUTPUT_HEAD=0`: every range reads its own copy,
/// as before.
pub(crate) fn share_output_head_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_SHARE_OUTPUT_HEAD").as_deref() != Ok("0"))
}

fn lent_output_head_slot() -> std::sync::MutexGuard<'static, Option<QMatMul>> {
    LENT_OUTPUT_HEAD
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// One lend of a held output head ([`LENT_OUTPUT_HEAD`]), for the load that
/// follows it; dropped, the lend ends — so a range dropped later frees its
/// head unless another range still serves from it.
#[must_use = "the lend lasts only while this is held"]
pub(crate) struct OutputHeadLent(());

impl OutputHeadLent {
    /// Lend the output head one of `held` — the single-rank ranges this
    /// model process has loaded — holds, for the next load; `None` where none
    /// holds one or sharing is off. Taken BEFORE the load drops any range it
    /// covers, so a head a dropped range held stays for the new one. A head on
    /// a card is lent before one in the machine's memory: a load on the card
    /// borrows only a head on its own device, and the worker advertises the
    /// card-held one (`output_head_card_bytes`), so lending a first segment's
    /// head read into system memory (#485) in its place would load a second
    /// head the daemon never priced.
    pub(crate) fn of<'a>(held: impl IntoIterator<Item = &'a SplitModel>) -> Option<Self> {
        if !share_output_head_on() {
            return None;
        }
        let heads = held
            .into_iter()
            .filter_map(SplitModel::output_head_held)
            .collect();
        let head = card_held_first(heads, |head: &QMatMul| {
            head.quantized_weight()
                .is_some_and(|w| w.device().is_cuda())
        })?;
        *lent_output_head_slot() = Some(head);
        Some(Self(()))
    }
}

/// The first of `heads` `on_card` says a card holds, else the first.
fn card_held_first<T>(heads: Vec<T>, on_card: impl Fn(&T) -> bool) -> Option<T> {
    let at = heads.iter().position(on_card).unwrap_or(0);
    heads.into_iter().nth(at)
}

impl Drop for OutputHeadLent {
    fn drop(&mut self) {
        *lent_output_head_slot() = None;
    }
}

/// The card a load runs on while a card-held head is lent to it: the
/// LENDER's device, the same `DeviceId` and stream, so the borrowed head is
/// read on the stream that wrote it and freed on the stream that read it last.
/// Each load otherwise builds a device of its own (`loader::load_device`), one
/// per range — and vendored candle gives each its own stream, so a head shared
/// across two would be used on two streams with nothing ordering them (event
/// tracking is off: `cuda_backend/device.rs`), and [`lent_output_head`]'s
/// device check refused every card lend (the real link, 2026-11-16: the fix's
/// first card build still loaded `[63..64)` at 1,336 MB). Two ranges on one
/// stream are ordered by it; the worker runs every range's work on its one
/// loop. `None`: no card lend — the load builds its own, as before.
///
/// Prior art: llama.cpp keeps one CUDA backend (one stream) per device for
/// every layer a model places there; vLLM's EAGLE drafter runs on the
/// target's device and stream and reads its `lm_head` in place.
pub(super) fn device_of_the_lent_head() -> Option<candle_core::Device> {
    let lent = lent_output_head_slot().clone()?;
    let device = lent.quantized_weight()?.device();
    device.is_cuda().then_some(device)
}

/// The held output head a load on `device` uses for the file's
/// `output.weight` (`info`) instead of reading it: the lent one, where it IS
/// that tensor — quantized, of its type and shape, on that device. `None`:
/// read the file's (nothing lent, a processor copy for a card load, or the
/// lend describes another tensor).
pub(super) fn lent_output_head(
    info: &candle_core::quantized::gguf_file::TensorInfo,
    device: &candle_core::Device,
) -> Option<QMatMul> {
    let lent = lent_output_head_slot().clone()?;
    let weight = lent.quantized_weight()?;
    (is_held_as(info.ggml_dtype, weight.dtype())
        && weight.shape().dims() == info.shape.dims()
        && weight.device().same_device(device))
    .then_some(lent)
}

/// Is `held` the type a tensor of the file's type `in_file` is kept in? Its own, or the
/// tightest ternary packing, which the other two are read into where nothing is lost.
fn is_held_as(
    in_file: candle_core::quantized::GgmlDType,
    held: candle_core::quantized::GgmlDType,
) -> bool {
    use candle_core::quantized::GgmlDType::{Pq2_0, Ptq1_0, Q2_0};
    held == in_file || (held == Ptq1_0 && matches!(in_file, Pq2_0 | Q2_0))
}

/// Read the CPU worker's KV-cache budget (None when 0 — unset).
pub fn cpu_kv_budget_bytes() -> Option<u64> {
    match CPU_KV_BUDGET_BYTES.load(std::sync::atomic::Ordering::Relaxed) {
        0 => None,
        v => Some(v),
    }
}

/// Read the current context override (None when 0 — unset).
pub fn max_seq_len_override() -> Option<usize> {
    let v = MAX_SEQ_LEN_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
    if v == 0 {
        None
    } else {
        Some(v)
    }
}

#[cfg(test)]
mod lent_head_tests {
    use super::{card_held_first, is_held_as};

    /// A ternary head read into the tightest packing is still the file's: lent, not read a
    /// second time.
    #[test]
    fn a_ternary_head_read_into_the_tightest_packing_is_lent() {
        use candle_core::quantized::GgmlDType as D;
        for in_file in [D::Q2_0, D::Pq2_0, D::Ptq1_0] {
            assert!(is_held_as(in_file, D::Ptq1_0), "{in_file:?}");
            assert!(is_held_as(in_file, in_file), "{in_file:?}, as it stands");
        }
        assert!(!is_held_as(D::Q4_0, D::Ptq1_0));
        assert!(!is_held_as(D::Ptq1_0, D::Pq2_0));
    }

    /// A card-held head is lent before one in the machine's memory, whatever
    /// order the ranges come in; with none on a card, the first is.
    #[test]
    fn a_card_held_head_is_lent_before_one_in_system_memory() {
        let on_card = |head: &(&str, bool)| head.1;
        assert_eq!(
            card_held_first(vec![("ram", false), ("card", true)], on_card),
            Some(("card", true))
        );
        assert_eq!(
            card_held_first(vec![("card", true), ("ram", false)], on_card),
            Some(("card", true))
        );
        assert_eq!(
            card_held_first(vec![("ram", false)], on_card),
            Some(("ram", false))
        );
        assert_eq!(card_held_first(Vec::<(&str, bool)>::new(), on_card), None);
    }
}

#[cfg(test)]
mod range_placement_tests {
    use super::{
        cpu_expert_layers, expert_slots, gpu_layer_limit, place_range, placement_of, RangePlacement,
    };

    /// A range the daemon placed loads as it was told; any other range — and
    /// one whose placement was withdrawn — loads as the spawn said (#265).
    /// Ranges far past any real model's, so no other test's can collide in
    /// this process-wide table.
    #[test]
    fn a_range_loads_where_the_daemon_placed_it_and_any_other_as_the_spawn_said() {
        let as_spawned = || RangePlacement {
            gpu_layers: gpu_layer_limit(),
            cpu_expert_layers: cpu_expert_layers(),
            expert_slots: expert_slots(),
        };
        let split = RangePlacement {
            gpu_layers: None,
            cpu_expert_layers: Some(7),
            expert_slots: Some(40),
        };
        place_range(9_000, 9_020, Some(split));
        assert_eq!(placement_of(9_000, 9_020), split);
        assert_eq!(
            placement_of(9_000, 9_019),
            as_spawned(),
            "only that exact range"
        );
        place_range(9_000, 9_020, Some(RangePlacement::ON_THE_CARD));
        assert_eq!(
            placement_of(9_000, 9_020),
            RangePlacement::ON_THE_CARD,
            "a later word replaces the first"
        );
        place_range(9_000, 9_020, None);
        assert_eq!(placement_of(9_000, 9_020), as_spawned());
    }
}

#[cfg(test)]
mod effective_context_tests {
    use super::{effective_context_length_with, DEFAULT_MAX_SEQ_LEN};

    /// #608: memory is planned for the 8,192 the ceiling was before #604, not
    /// for the 65,536 a node now accepts; a ceiling the user set is planned for
    /// whole; and the plan never exceeds what is accepted.
    #[test]
    fn memory_is_planned_for_the_old_default_not_the_ceiling() {
        use super::{planned_context_length_with, PLANNED_CONTEXT};
        assert_eq!(PLANNED_CONTEXT, 8192);
        assert_eq!(planned_context_length_with(131_072, None), 8192);
        assert_eq!(planned_context_length_with(131_072, Some(0)), 8192);
        assert_eq!(planned_context_length_with(4096, None), 4096);
        assert_eq!(planned_context_length_with(131_072, Some(65_536)), 65_536);
        assert_eq!(planned_context_length_with(32_768, Some(65_536)), 32_768);
        for declared in [2048, 8192, 32_768, 131_072] {
            for cap in [None, Some(0), Some(4096), Some(65_536)] {
                assert!(
                    planned_context_length_with(declared, cap)
                        <= effective_context_length_with(declared, cap),
                    "{declared} {cap:?}"
                );
            }
        }
    }

    /// The shipped default caps a model that declares more — a 128k-capable
    /// model is served at the default unless asked otherwise. Asserted against
    /// the constant rather than a literal, so changing the default is a one-line
    /// change and not a test hunt.
    #[test]
    fn a_long_context_model_is_capped_by_default() {
        assert_eq!(
            effective_context_length_with(131_072, None),
            DEFAULT_MAX_SEQ_LEN
        );
    }

    /// An agent's first turn fits the shipped default, on a model that declares
    /// enough (#604): OpenClaw 2026.12.10 sends 40,191 tokens with every tool
    /// schema and reserves its reply (8,192 here, the plugin README's figure), so
    /// a node on the default must serve at least ~48K. At 8192 every new
    /// OpenClaw user was refused before the first reply.
    #[test]
    fn the_default_context_holds_an_agents_first_turn() {
        const OPENCLAW_FULL_SCHEMA_TURN: usize = 40_191;
        const REPLY_RESERVED: usize = 8_192;
        assert!(
            effective_context_length_with(131_072, None)
                >= OPENCLAW_FULL_SCHEMA_TURN + REPLY_RESERVED
        );
    }

    /// A model that declares LESS than the default keeps its own figure —
    /// the cap must never invent context the model does not have.
    #[test]
    fn a_short_context_model_keeps_its_own_limit() {
        assert_eq!(effective_context_length_with(2048, None), 2048);
        assert_eq!(
            effective_context_length_with(2048, Some(32768)),
            2048,
            "and an override cannot raise it past what the model declares"
        );
    }

    /// An explicit override wins over the default, which is the documented way
    /// to serve a model's full context. Reported 2026-08-10: setting it to
    /// 32768 was what made a 32k model usable.
    #[test]
    fn an_override_replaces_the_default_cap() {
        assert_eq!(effective_context_length_with(32768, Some(32768)), 32768);
        assert_eq!(effective_context_length_with(32768, Some(8192)), 8192);
    }

    /// Zero means unset, not "no context" — the daemon stores the override in
    /// an atomic where 0 is the sentinel, and reading it as a real cap would
    /// serve every model a zero-length conversation.
    #[test]
    fn zero_means_unset_not_zero_context() {
        assert_eq!(
            effective_context_length_with(131_072, Some(0)),
            DEFAULT_MAX_SEQ_LEN
        );
    }
}
