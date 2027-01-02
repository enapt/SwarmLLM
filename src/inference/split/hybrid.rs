//! Deciding how many of a segment's layers go on the graphics card.
//!
//! **Why this exists.** Placement was all-or-nothing: `force_cpu_for` is
//! `gpu_layers == 0`, so a model needing slightly more graphics memory than is
//! free lost the card *entirely*. Measured on this swarm that is a ~24x cliff,
//! the largest multiplier in the system, and it has now been reported by three
//! different machines — most recently a 14B needing 9347 MB against a 4990 MB
//! budget, which ran on the processor with **5151 MB of the card free and
//! unused**, pinning several cores and pushing the machine past its thermal
//! threshold (gotcha #431, `docs/FUTURE_WORK.md`).
//!
//! **Prior art, and where we deliberately differ** (diagnosis rule 0).
//! llama.cpp's `--n-gpu-layers` is a count, not a switch, and its auto mode
//! (PR #17485) reserves a flat **800 MB** for "KV cache and compute buffers"
//! then divides the remaining VRAM by an estimated per-layer size. Reviewers on
//! that PR pushed toward #16653's approach instead — real trial allocations
//! rather than an a-priori formula — because a formula that disagrees with
//! reality is exactly the trap.
//!
//! We keep the formula but **do not need the flat reserve**, because the thing
//! it stands in for is a number we already compute. KV cache is charged per
//! layer (`kv_budget::KvPrice`), so KV belongs *inside* the
//! per-layer cost rather than in a lump beside it — a layer placed on the card
//! brings its own KV with it, and one placed on the processor does not. That
//! turns a guess into arithmetic, and it is why this takes a context length
//! rather than a magic constant.
//!
//! What survives as a reserve is only what genuinely is not per-layer: the
//! transient activation and attention-score buffers a forward pass allocates,
//! which scale with the prefill chunk and the head count, not with depth.
//!
//! **The processor holds ONE contiguous run of layers** — at most two device
//! transitions per forward, a few KB each while decoding. A segment that
//! starts the model keeps the run at its tail (layers `[0, n)` on the card,
//! with the token table); any other segment puts it at its START, as
//! llama.cpp places a model's layers (it offloads the last `n_gpu_layers`):
//! the processor first, the card the segment's end and the head
//! ([`RunPlace::Start`], #461 (4)) — so a range widened at its start keeps
//! the layers it held on the card.
//!
//! **A whole model's run sits early in the middle** ([`processor_run`],
//! 2026-10-28): the card keeps the model's first tenth AND its last layers,
//! so it can guess the next tokens on its own by skipping the processor's
//! layers while the processor is the bottleneck of every step
//! (`model_worker::LocalSpec`'s card guesses). Card-first, a guess without
//! the processor's layers agreed with the full model's next token 0-14% of
//! the time; with the run starting a tenth of the way in, 77-82% on Qwen2.5
//! 7B and 14B, 67% on GLM-4-9B, 50% on Llama-3.1-8B, 28% on Mistral-7B —
//! teacher-forced, 44% of the layers skipped (`examples/skip_agreement_probe.rs`;
//! `docs/invariants/inference.md` § "A whole model's processor-held layers
//! sit early in the middle"). Where those layers sit does not change a
//! step's work.

use candle_core::{Device, Tensor};

/// Held back for the transient buffers a forward pass allocates.
///
/// Activations and attention scores, which scale with the prefill chunk and the
/// head count rather than with depth — so unlike KV they cannot be folded into
/// a per-layer cost. At a 128-token chunk and a 4k context a score matrix runs
/// to tens of MB and several are live at once.
///
/// Deliberately smaller than llama.cpp's 800 MB, because that figure covers KV
/// as well and ours does not. Erring high here costs a layer or two on the
/// card; erring low costs an out-of-memory failure mid-request, so it is not a
/// symmetric trade and this is set generously.
pub(crate) const FORWARD_BUFFER_RESERVE_BYTES: u64 = 384 * 1024 * 1024;

/// The card a card/processor split is sized against: the pool's ROOM for it
/// (its card budget less every charge) and, where the worker that will load
/// the split has read the card first (`DaemonMsg::ReadCardFree`, #365), the
/// free memory that load reads — the figure the loader's line is drawn on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SplitCard {
    /// The pool's room for the split, in bytes.
    pub(crate) room_bytes: u64,
    /// The card's free memory as the worker's load will read it, in bytes;
    /// `None` where no worker was asked (a plan, a growth).
    pub(crate) load_reads_free_bytes: Option<u64>,
    /// The placement is sized to ONE long prompt a worker refused
    /// (`KvCharge::LongPrompt`, #454): its forward's buffers come off the
    /// load's line too ([`split_room_bytes`]).
    pub(crate) sized_to_one_prompt: bool,
    /// What a guesser beside the layers takes of the card
    /// ([`SplitCard::beside_a_guesser`]); 0 where none is left room.
    pub(crate) a_guesser_takes: u64,
    /// The card's free memory as the DRIVER gives it, which the running worker
    /// admits a prompt by ([`SplitCard::as_the_driver_gives`]); `None` where the
    /// placement goes by the load's reading alone.
    pub(crate) driver_gives_bytes: Option<u64>,
    /// The placement keeps the room its planned conversation needs, whatever
    /// layers that moves ([`SplitCard::keeping_its_conversation`]).
    pub(crate) keeps_its_conversation: bool,
}

impl SplitCard {
    /// A split with no worker to ask: the room stands in for the load's
    /// reading ([`split_room_bytes`] says why that is safe and what it costs).
    pub(crate) fn room(room_bytes: u64) -> Self {
        Self {
            room_bytes,
            load_reads_free_bytes: None,
            sized_to_one_prompt: false,
            a_guesser_takes: 0,
            driver_gives_bytes: None,
            keeps_its_conversation: false,
        }
    }

    /// A spawn whose worker read the card before loading anything.
    pub(crate) fn read_by_the_load(room_bytes: u64, free_bytes: u64) -> Self {
        Self {
            room_bytes,
            load_reads_free_bytes: Some(free_bytes),
            sized_to_one_prompt: false,
            a_guesser_takes: 0,
            driver_gives_bytes: None,
            keeps_its_conversation: false,
        }
    }

    /// The same card, never filled past what the worker will admit a
    /// conversation by: the driver's own free figure, less the margin it keeps
    /// ([`super::kv_budget::device_free_margin_bytes`]) and a prompt's forward.
    /// Windows keeps back up to 750 MB of an 8 GB card that the load's reading
    /// counts as free, more than the 15% its line leaves covers once the worker
    /// has taken its own (2027-01-01: [`split_room_bytes`]).
    pub(crate) fn as_the_driver_gives(self, free_bytes: u64) -> Self {
        Self {
            driver_gives_bytes: Some(free_bytes),
            ..self
        }
    }

    /// The same card, for a model whose worker refused a prompt: the room the
    /// plan names is kept ([`short_of_the_planned_conversation`]), where a split
    /// with few layers on its processor otherwise gives it up rather than move
    /// more there.
    pub(crate) fn keeping_its_conversation(self) -> Self {
        Self {
            keeps_its_conversation: true,
            ..self
        }
    }

    /// The same card with `takes` bytes of it left to the guesser that will
    /// sit beside the layers (`process_pool::card_split`).
    pub(crate) fn beside_a_guesser(self, takes: u64) -> Self {
        Self {
            a_guesser_takes: takes,
            ..self
        }
    }

    /// The same card, for a placement sized to one long prompt (#454).
    pub(crate) fn for_one_long_prompt(self) -> Self {
        Self {
            sized_to_one_prompt: true,
            ..self
        }
    }
}

/// What a card/processor split may fill with weights and conversation caches
/// of `card`: the smaller of the room less [`FORWARD_BUFFER_RESERVE_BYTES`]
/// and the loader's own share (`kv_budget::weights_and_caches_room`) of the
/// free memory the load reads. Read by both of the pool's placements
/// (`process_pool::split_for_card` → [`plan_gpu_layers`], and the
/// experts-in-RAM rung), so neither offers the card more than its load takes.
///
/// **The loader's share is the binding term on any card with more than
/// ~2.5 GB of room**, and the one that refuses: past it the load gives the
/// conversation cache nothing and moves the whole model to the processor. A
/// 70B split on a 12 GB card was given 17 layers — 9,912 MB of weights,
/// inside its 10,890 MB room less the reserve and the 544 MB cache — where the
/// load let weights and caches take 9,676 MB (field report, v0.3.258). It
/// showed once v0.3.257 gave a split the card memory idle models held (#355):
/// a split beside them was smaller, and so was the shortfall.
///
/// **Where the load's reading is not known the share is taken of the room**,
/// which stands in for it and is never more than it: the pool's room is the
/// card's free memory less a reserve of at least 512 MB
/// (`ResourceConfig::inference_vram_budget_mb`), which covers the new worker's
/// own CUDA context. Safe, and short: on this node's 8 GB card the load read
/// 670 MB more than the room (the desktop's 751 MB counted against the budget,
/// the worker's context ~150 MB), so a 14B split put 23-24 of 48 layers on the
/// card where the load took 27 — decode 0.92x, a 30B-A3B's experts-in-RAM
/// 0.89x (#365, 2026-10-28). The reading cannot be predicted to that
/// precision — a 12 GB card read only 494 MB more than its room — so a spawn
/// ASKS its worker before the load (`process_pool` `refit_split_to_the_load`),
/// as Ollama's server asks its runner to fit a layout before it allocates
/// (`llm.LoadOperationFit`, v0.11.5) and llama.cpp's own fitting reads the
/// device it is about to fill (`common/fit.cpp`, `--fit-target`).
///
/// **A placement sized to one long prompt keeps the forward's buffers off the
/// load's line as well** ([`SplitCard::for_one_long_prompt`], #454). Elsewhere
/// the line's 15% stands in for them: the cache is sized to the context, and a
/// prompt rarely fills it. A reload fitted to the prompt it was refused leaves
/// nothing over. Measured 2026-11-15 on this node's 8 GB card, Llama-3.1-8B,
/// context 16,384: the load read 7,730 MB free, and one layer moved to the
/// processor gave a 2,017 MB cache budget for a 15,283-token prompt. Once the
/// prompt's first forward ran, the card had room for 1,760 MB of cache, and it
/// needed 1,860. The prompt was refused again after the reload. llama.cpp's
/// fitting counts the compute buffers it measures and keeps 1 GiB free on top
/// (`common/fit.cpp`, `fit_params_target`).
///
/// **Nor past what the driver gives, where that was asked**
/// ([`SplitCard::as_the_driver_gives`]). Measured 2027-01-01, an 8 GB card under
/// Windows, Qwen3.8-27B at two bits (layers of 96 MB, so the line is filled to
/// the last of them): the load read 7,836 MB, the driver gave 7,102. With 61 of
/// 64 layers there the load counted 497 MB for conversations; at a question of
/// 3,683 tokens 227 were left and it was refused. With 63, none was.
pub(crate) fn split_room_bytes(card: SplitCard) -> u64 {
    let load_reads = card.load_reads_free_bytes.unwrap_or(card.room_bytes);
    let line =
        super::kv_budget::weights_and_caches_room(load_reads, super::kv_budget::CardHolds::APart);
    let line = if card.sized_to_one_prompt {
        line.saturating_sub(FORWARD_BUFFER_RESERVE_BYTES)
    } else {
        line
    };
    let line = card.driver_gives_bytes.map_or(line, |gives| {
        line.min(
            gives
                .saturating_sub(super::kv_budget::device_free_margin_bytes(load_reads))
                .saturating_sub(FORWARD_BUFFER_RESERVE_BYTES),
        )
    });
    card.room_bytes
        .saturating_sub(FORWARD_BUFFER_RESERVE_BYTES)
        .min(line)
        .saturating_sub(card.a_guesser_takes)
}

/// What a split's worker takes of the card beyond the weights and the cache it
/// was placed by: its CUDA context, the kernels' code, the captured steps and
/// the pool's fragments. Read on this node's 8 GB card, Qwen3-30B-A3B placed by
/// use (#829, 2026-12-30): the load read 7,462 MB free, the placement took
/// 6,307, and beside a full conversation 500-553 MB were left.
pub(crate) const WORKER_TAKES_BESIDE_ITS_MODEL_BYTES: u64 = 640 * 1024 * 1024;

/// The ring a split's first long prompt makes to copy its processor-held weights
/// through (`cuda_pool::copy_ring_bytes`, one persistent buffer).
const COPY_RING_BYTES: u64 = 256 * 1024 * 1024;

/// Bytes the line a split is placed by ([`split_room_bytes`]) leaves short of
/// the conversation it was placed for (#831): once the worker has taken its own
/// and its copy ring, a question's budget keeps the card's margin besides
/// (`kv_budget::device_free_margin_bytes`). Qwen2.5-14B on an 8 GB card, 28 of
/// 48 layers: 896 MB of cache planned, 925 at the load, 751 at a question of
/// 7,500 tokens, refused. A card whose line leaves enough gives up nothing
/// (12 GB). 0 where no load read the card: the pool's room, which stands in for
/// its reading, is short of it by more than this on a card with ~5 GB free or
/// more; under that the first plan's layers may stand (the refit only adds) —
/// but of the room itself for a split that keeps its conversation
/// ([`SplitCard::keeping_its_conversation`]), whose first plan has to be the
/// smaller one for that reason.
/// `SWARMLLM_SPLIT_LEAVES_WORKER_ROOM=0`, the A/B.
///
/// Prior art: llama.cpp's fitting counts the compute buffers it measured, and
/// keeps 1 GiB, before it places a layer (`common/fit.cpp`).
pub(crate) fn short_of_the_planned_conversation(card: SplitCard) -> u64 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON
        .get_or_init(|| std::env::var("SWARMLLM_SPLIT_LEAVES_WORKER_ROOM").as_deref() != Ok("0"));
    let of_the_room = card.keeps_its_conversation.then_some(card.room_bytes);
    let Some(load_reads) = card.load_reads_free_bytes.or(of_the_room).filter(|_| on) else {
        return 0;
    };
    // What a guesser takes is its own, no room left over.
    let left = load_reads.saturating_sub(split_room_bytes(card.beside_a_guesser(0)));
    super::kv_budget::device_free_margin_bytes(load_reads)
        .saturating_add(WORKER_TAKES_BESIDE_ITS_MODEL_BYTES + COPY_RING_BYTES)
        .saturating_sub(left)
}

/// Bytes `card` is short of for a prompt forward that `takes` so many beside a
/// full conversation: what [`split_room_bytes`] leaves of the memory the load
/// reads, less what the worker takes and the room such a forward needs
/// (`kv_budget::room_for_a_prompt_forward`). 0 where the line already leaves
/// enough, as a 12 GB card's does.
pub(crate) fn short_of_a_prompt_forward(card: SplitCard, takes: u64) -> u64 {
    let load_reads = card.load_reads_free_bytes.unwrap_or(card.room_bytes);
    let left = load_reads.saturating_sub(split_room_bytes(card));
    super::kv_budget::room_for_a_prompt_forward(takes, load_reads)
        .saturating_add(WORKER_TAKES_BESIDE_ITS_MODEL_BYTES)
        .saturating_sub(left)
}

/// Where the share of a whole model's layers that starts its processor-held
/// run sits: a tenth of the way in. Across five families (2026-10-28,
/// `examples/skip_agreement_probe.rs`, 44-45% of the layers skipped) the best
/// start for a card guessing without that run was 0.075-0.18 of the depth,
/// and a tenth was within a few points of each family's best: Qwen2.5-7B
/// 81.2% first guesses agreed at it (best 82.8), Qwen2.5-14B 77-78% (best
/// 78.1), Llama-3.1-8B 50.0% (best), GLM-4-9B ~61% (best 67.2 at 0.075).
/// Earlier and the card's own early layers are too few (mid@1: 61.7% on the
/// 14B); much later and the run swallows the late layers every family needs
/// (GLM-4 at 0.22: 13%).
pub(crate) const PROCESSOR_RUN_STARTS_AT: f64 = 0.1;

/// The least share of a whole model's layers the card holds for its
/// processor run to move into the middle ([`processor_run`]); below it the
/// run stays the tail. A fifth, so a guess skips at most four fifths of the
/// model. The first version asked for half, and the 14B on this 8 GB card
/// lands at 23-25 of 48 by how much of the card the desktop holds, so the
/// same machine guessed one day and not the next (2026-10-28, 23 layers: the
/// tail, 6.08 tok/s against 7.76 at 25); two fifths followed, guessing at 21
/// of 48 1.17-1.56x against the tail. At 15 of 48 (a third) the middle run
/// decoded level with the tail, 0.99-1.01x: a guess skipping 33 layers agreed
/// 30% of the time, so the count checked one a round and it paid for itself
/// (round 7, `docs/invariants/inference.md`) — nothing lost where it does not
/// win, and the stand-in for the skipped run (`split::RunStandIn`) lifts
/// such a guess 2.4x (`examples/skip_agreement_probe.rs`). At the floor a
/// guess needs the stand-in: Llama 3.1 8B with 25 of 32 skipped agreed 3%
/// with nothing in the gap, 25% through it.
pub(crate) const CARD_GUESS_MIN_SHARE: f64 = 0.2;

/// Where a segment sits in its model, as [`processor_run`] places its
/// processor-held run — read off the header by [`run_place`], so the pool that
/// sizes and charges a split and the loader that places it ask the same
/// thing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum RunPlace {
    /// A segment that starts the model (a whole model whose card could not
    /// guess included): the card takes its first layers, the processor the
    /// tail — card-first, as before 2026-10-28.
    #[default]
    Tail,
    /// A segment that does NOT start the model: the processor takes its first
    /// layers, the card the rest and the output head (#461 (4)).
    ///
    /// Such a segment is a far end of a split, and a split point moves: a
    /// computer holding `[26..48)` whole on its card is asked for `[20..48)`.
    /// Card-first, the wider copy put `[20..42)` on the card and the held
    /// `[42..48)` on the processor — the copy it replaced ran faster, so the
    /// up-front guard (`process_pool::replacement_keeps_the_card`) had to say
    /// no, and a coordinator with no room for the refused layers had no
    /// route. Processor-first, the layers the range GREW by go to the
    /// processor and the held ones stay on the card. Prior art: llama.cpp
    /// gives the card a model's LAST layers and its output layer
    /// (`i_gpu_start = n_layer + 1 - n_gpu_layers`, `llama-model.cpp`) and
    /// keeps its input layer on the processor; Ollama inherits it.
    Start,
    /// A whole model whose card could guess without the run
    /// ([`card_may_guess`]): the run sits early in the middle, so the card
    /// keeps both ends (module docs).
    MiddleForGuessing,
}

impl RunPlace {
    /// The place of a segment from its facts: whether it holds the model's
    /// first layer and its last, and whether every layer in it keeps a cache
    /// of its own ([`card_may_guess`]'s second half). [`run_place`] reads them
    /// off a header; a pool fixture states them.
    pub(crate) fn of(is_first: bool, is_last: bool, every_layer_keeps_its_cache: bool) -> Self {
        if is_first && is_last && every_layer_keeps_its_cache {
            Self::MiddleForGuessing
        } else if is_first {
            Self::Tail
        } else {
            Self::Start
        }
    }
}

/// Are most of the weight bytes of the layers `held` names in a format of three
/// bits and less that is read through a table (IQ1_S to IQ3_S)? The processor's
/// time on those goes to arithmetic, not to the memory
/// (`SplitModel::a_step_may_use_every_core`).
pub(crate) fn mostly_low_bit(
    ct: &candle_core::quantized::gguf_file::Content,
    held: impl Fn(usize) -> bool,
) -> bool {
    use candle_core::quantized::GgmlDType::{Iq1M, Iq1S, Iq2S, Iq2Xs, Iq2Xxs, Iq3S, Iq3Xxs};
    let (mut low, mut all) = (0u64, 0u64);
    for (name, info) in &ct.tensor_infos {
        if !matches!(super::segment_tensor(name), super::SegmentTensor::Layer(at) if held(at)) {
            continue;
        }
        let bytes = super::tensor_byte_size(info);
        all += bytes;
        if matches!(
            info.ggml_dtype,
            Iq1S | Iq1M | Iq2Xxs | Iq2Xs | Iq2S | Iq3Xxs | Iq3S
        ) {
            low += bytes;
        }
    }
    low * 2 > all
}

/// [`RunPlace`] of the segment `[layer_start, layer_end)` off its header —
/// the ONE reading for the pool (`process_pool::LayerBytes::run_place`) and
/// the loader.
pub(crate) fn run_place(
    ct: &candle_core::quantized::gguf_file::Content,
    layer_start: usize,
    layer_end: usize,
    is_first: bool,
    is_last: bool,
) -> RunPlace {
    if card_may_guess(ct, layer_start, layer_end, is_first, is_last) {
        RunPlace::MiddleForGuessing
    } else {
        RunPlace::of(is_first, is_last, false)
    }
}

/// The layers of a segment of `len` the processor holds when `on_card` of
/// them go on the card — offsets into the segment, one contiguous run. The
/// ONE answer for the pool that sizes and charges a split
/// (`process_pool::split_for_card`, `CardSplit::processor_run`) and the loader
/// that places it ([`LayerPlacement::split`]); both pass the same facts, so
/// both agree.
///
/// Where the run sits is `place`'s ([`RunPlace`]):
/// - [`RunPlace::MiddleForGuessing`] puts it early in the middle, from
///   [`PROCESSOR_RUN_STARTS_AT`] of the depth, so the card keeps both ends and
///   can guess without the run — only while the card holds
///   [`CARD_GUESS_MIN_SHARE`] of the layers; below that a guess skips too much
///   to be kept, and the run stays the tail.
/// - [`RunPlace::Start`] puts it first, the card holding the segment's end.
/// - [`RunPlace::Tail`] puts it last, card-first.
///
/// A/B: `SWARMLLM_PROCESSOR_RUN=tail` puts every run at the tail, as before
/// 2026-10-28; `SWARMLLM_PROCESSOR_RUN_FIRST=0` only `Start`'s
/// ([`processor_run_first`]).
pub(crate) fn processor_run(len: usize, on_card: usize, place: RunPlace) -> std::ops::Range<usize> {
    let on_card = on_card.min(len);
    let tail = on_card..len;
    match place {
        RunPlace::Tail => tail,
        RunPlace::Start if processor_run_first() => 0..len - on_card,
        RunPlace::Start => tail,
        RunPlace::MiddleForGuessing => {
            if on_card == len
                || (on_card as f64) < (len as f64) * CARD_GUESS_MIN_SHARE
                || !processor_run_in_the_middle()
            {
                return tail;
            }
            let start = ((len as f64) * PROCESSOR_RUN_STARTS_AT).round() as usize;
            // At least one layer before it on the card, and never past where
            // the tail would start: the run is `len - on_card` long.
            let start = start.clamp(1, on_card);
            start..start + (len - on_card)
        }
    }
}

/// Does this build put a segment's processor run at its START where the
/// segment does not start the model ([`RunPlace::Start`])? On unless
/// `SWARMLLM_PROCESSOR_RUN_FIRST=0` or `SWARMLLM_PROCESSOR_RUN=tail`. Read once
/// per process; a worker inherits the daemon's environment, so the pool, the
/// loader, the planner pricing this node's own ranges
/// (`scheduler::NodeCandidate::layers_by_device`) and the capability's
/// `features::PROCESSOR_RUN_FIRST` all read the same answer.
pub(crate) fn processor_run_first() -> bool {
    static FIRST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FIRST.get_or_init(|| {
        processor_run_in_the_middle()
            && std::env::var("SWARMLLM_PROCESSOR_RUN_FIRST").as_deref() != Ok("0")
    })
}

/// Could a segment's card guess the next tokens without its processor run —
/// what [`processor_run`] moves the run into the middle for? Only for the
/// whole model (`is_first && is_last`: a guess starts at the token table and
/// ends at the output head), and only where every layer keeps a cache of its
/// own ([`super::kv_layers`]): a recurrent layer (Qwen 3.5's DeltaNet) cannot
/// take back a guess, and a layer reading another's cache (Gemma 4 E2B/E4B)
/// would read rows the skipped run never wrote — `SplitModel::card_guess_skips`
/// refuses both at run time, so a middle run would buy them nothing and cost
/// a layer or two of card (the heavier ends of a Q4_K_M file). Read off the
/// header, so the pool (`process_pool::LayerBytes::run_place`, filled by
/// [`run_place`]) and the loader ask the same thing.
pub(crate) fn card_may_guess(
    ct: &candle_core::quantized::gguf_file::Content,
    layer_start: usize,
    layer_end: usize,
    is_first: bool,
    is_last: bool,
) -> bool {
    is_first
        && is_last
        && super::kv_layers(ct, layer_start, layer_end).count()
            == layer_end.saturating_sub(layer_start)
}

/// `SWARMLLM_PROCESSOR_RUN=tail`: every split puts its processor-held layers
/// at the tail, as before 2026-10-28 — the A/B for [`processor_run`]. Read
/// once per process; a worker inherits the daemon's environment, so the pool
/// and the loader read the same answer.
fn processor_run_in_the_middle() -> bool {
    static MIDDLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MIDDLE.get_or_init(|| std::env::var("SWARMLLM_PROCESSOR_RUN").as_deref() != Ok("tail"))
}

/// How many of a segment's layers fit in `room_bytes` of card:
/// `0..=layer_weights.len()`, the card holding every layer outside
/// [`processor_run`] of that count. `room_bytes` is what the layers' own
/// weights and caches may take — [`split_room_bytes`] of the card, less the
/// tables the segment's ends put there first (`process_pool::split_for_card`).
///
/// Zero means the processor takes the whole segment, which is the old
/// behaviour and still correct when nothing fits.
///
/// **The most layers whose set fits**, counted down from all of them: a
/// whole model's card holds both ends, whose layers Q4_K_M gives more bits,
/// so which layers a count puts on the card is part of its price.
///
/// Each layer is charged its OWN weights (`layer_weights[i]`, the header's
/// tensors of that layer) and its share of the segment's caches at the context
/// charged (`kv_budget::KvPrice` — each layer by its own shape, a
/// sliding-window layer by its window; FUTURE_WORK #281). The cache figure has
/// to be the one admission uses, or a model is placed by one number and then
/// runs out of memory against another — the disagreement that made
/// `estimate_gpu_footprint_mb` and `estimate_vram_from_shard_dir` reach
/// different conclusions about the same model (gotcha #388).
///
/// **The weights were averaged over the segment until 2026-10-25** (#343),
/// while the card takes the first layers (a range starting the model's; a
/// far range's card now takes its last, #461 (4)). Q4_K_M gives the first and last
/// eighth of a model, and every third layer between, more bits (llama.cpp's
/// `use_more_bits`), so a 70B's first ten layers weigh 519 MiB each against
/// 502 averaged over its first 17: ~170 MiB the card was not charged.
/// llama.cpp's own fitting (`common/fit.cpp`, `llama_params_fit_impl`) weighs
/// each candidate count by the tensors it would place, never by an average.
pub(crate) fn plan_gpu_layers(
    room_bytes: u64,
    layer_weights: &[u64],
    segment_kv_bytes: u64,
    place: RunPlace,
) -> usize {
    // An unpriced segment is placed nowhere: no weights is "not known", never
    // "free".
    if layer_weights.iter().all(|&bytes| bytes == 0) {
        return 0;
    }
    let len = layer_weights.len();
    // A layer on the card brings its KV with it; one on the processor does not.
    // Folding KV in here is what removes the need for a flat reserve.
    let kv_per_layer = segment_kv_bytes.div_ceil(len as u64);
    // What `on_card` layers cost the card, `None` past `u64::MAX` — checked,
    // not saturated: a sum saturated to `u64::MAX` then "fitted" a room of
    // `u64::MAX` (gotcha #855's class).
    let card_bytes = |on_card: usize| -> Option<u64> {
        let run = processor_run(len, on_card, place);
        layer_weights
            .iter()
            .enumerate()
            .filter(|(i, _)| !run.contains(i))
            .try_fold(0u64, |sum, (_, &weights)| {
                sum.checked_add(weights)?.checked_add(kv_per_layer)
            })
    };
    (1..=len)
        .rev()
        .find(|&on_card| card_bytes(on_card).is_some_and(|bytes| bytes <= room_bytes))
        .unwrap_or(0)
}

/// How many of a segment's `segment_layers` go on the loader's `device` (the card): the pool's
/// `gpu_layers` when a hybrid placement applies, otherwise all of them.
///
/// **The one reading of the placement**, for the two places that must agree:
/// [`LayerPlacement`], which puts the layers there, and the loader's KV budget,
/// which subtracts what the card holds from what it has free. They disagreed
/// until 2026-09-25: the budget charged the WHOLE segment's weights and its
/// whole KV to the card while only `gpu_layers` of them went there, so a model
/// placed 36-of-40 on an 8 GB card was told it had 15 MB for conversations and
/// refused a 20-token prompt, again on the re-plan (#104, GLM-4-9B, card empty).
///
/// Mirrors the placement's own rule exactly: a count below the segment's size,
/// on a card, for an architecture whose layers may be split. Anything else —
/// no count, a count covering the segment, the processor, an unverified
/// architecture — loads every layer on `device`.
pub(crate) fn layers_on_device(
    gpu_layers: Option<usize>,
    arch_splits: bool,
    device_is_cuda: bool,
    segment_layers: usize,
) -> usize {
    match gpu_layers {
        Some(n) if arch_splits && device_is_cuda && n < segment_layers => n,
        _ => segment_layers,
    }
}

/// May this architecture's layers be split across two devices?
///
/// **Deny by default, and a new architecture is denied until someone checks
/// it.** The loader applies placement by shadowing `device`, `cos` and `sin`
/// at the head of each per-layer loop, which is safe exactly when the loop's
/// tensor loads go through those names. Qwen 3.5's first loop did not: it
/// built its own `q35_cos`/`q35_sin` outside the loop, so a split model would
/// have put a card-resident layer's RoPE tables on the processor.
///
/// That failure is invisible until runtime — candle only objects when two
/// tensors from different devices meet inside an op — which is precisely the
/// hazard `docs/FUTURE_WORK.md` flagged as where the real risk lives. A
/// compiler warning about an unused shadow is what surfaced it here, and
/// nothing would have surfaced it on a machine without that architecture.
///
/// So the list is an allowlist of architectures whose loops have been read,
/// not a denylist of known-bad ones. Adding one means checking that every
/// tensor its loop loads comes from the shadowed names — and ideally running
/// it split on a real card.
pub(crate) fn arch_supports_hybrid(arch: &crate::inference::model_arch::ModelArch) -> bool {
    use crate::inference::model_arch::ModelArch as A;
    match arch {
        // Dense-family: the per-layer loop loads everything through the
        // shadowed `device`, and takes its RoPE from `rope_for` — which is
        // also where Gemma 3's and Gemma 4's windowed layers get their own
        // tables.
        A::Llama
        | A::Qwen2
        | A::Gemma
        | A::Gemma2
        | A::Gemma3
        | A::Gemma4
        | A::Phi3
        | A::Mistral
        | A::Starcoder2
        | A::Glm4
        | A::Glm4Moe
        | A::MuseGlimmer
        | A::Hunyuan
        | A::Llama4 => true,
        // Qwen 3.5 (dense), read 2026-10-07 (FUTURE_WORK #228): the rewritten
        // loop loads every tensor through the shadowed `device` and takes its
        // attention layers' RoPE from the shadowed `cos`/`sin` (the separate
        // `q35_cos`/`q35_sin` this entry once excluded it for are gone), and a
        // DeltaNet layer creates its recurrent and convolution state on its
        // INPUT's device (`layers::qwen35`), which the executor moves to the
        // layer's device before any layer kind runs. Checked split on a real
        // card against llama.cpp — the numbers are in FUTURE_WORK #228.
        // The MoE variant runs the same loop; its feed-forward loads through
        // `load_moe_ffn` with that loop's shadowed `device`, and was checked
        // split on the card against llama.cpp on 2026-10-11 (#228 (1)).
        // Qwen3-Next is this loop too; its reordered rows reach the card
        // through the same shadowed `device` (`GroupedValueHeads::kernel_order`).
        // Its split on a card is part of the real-file check its family
        // waits for (`ModelArch::is_supported`, #390).
        A::Qwen35 | A::Qwen35Moe | A::Qwen3Next => true,
        // MLA attention with its own projection set; unverified.
        A::DeepSeek2 => false,
        // Qwen 3.5's loop with four residual streams and, in one layer, a
        // table of word groups read from the disk (#788): the mixers, the
        // table's projections and both joined matrices load through the
        // shadowed `device`, and the rows read off the disk go to the device
        // of the hidden state they join (`WordGroups::join`).
        A::Qwen4 => true,
        // Its own loader (`loader::inkling2`) asks the placement for each of the
        // file's layers and its experts; what the runs hand on beside the hidden
        // state crosses with it (`layers::inkling2::Carried::follow`), and a
        // looped layer's passes all run where it lies (`file_layer`).
        A::Inkling2 => true,
        // The standard loops; its layers without attention load through the
        // placement's device (`loader::lfm2`), and the state each keeps follows
        // its layer (`SsmState::follow`).
        A::Lfm2 => true,
        // gpt-oss, read 2026-11-02 (#390 item 2, step 7): the standard loops
        // (the parallel whole-file one too), its own tensors loaded through
        // the shadowed `device` (attention sinks, the output bias, the router
        // bias) or the experts' placement (`load_expert_biases`), its windowed
        // layers' rotation from `rope_for`; a processor layer's prompt carries
        // the sinks and biases to the card (`LayerOnTheCard::of`,
        // `expert_bias_rows`). gpt-oss-20b is 12 GB, so most cards hold it
        // only this way — llama.cpp's `--n-cpu-moe` placement. Checked split
        // on a card against llama.cpp (docs/invariants/inference.md § "gpt-oss
        // on a card").
        A::GptOss => true,
        // An architecture we do not recognise is one whose loop nobody has
        // read. Deny, for the same reason the list is an allowlist.
        A::Unknown(_) => false,
    }
}

/// Which device each layer of a segment loads onto, and the RoPE tables that
/// go with it.
///
/// **Applied by shadowing, not by threading.** The loader has ~128 `&device`
/// references across four per-architecture loops, and editing each one is how
/// a path gets missed — which for device placement fails at *runtime*, not at
/// compile time, because candle only complains when two tensors from different
/// devices meet in an op. Instead each loop shadows `device`, `cos` and `sin`
/// with this type's answers on its first line, so every load inside the body
/// picks up the right device with no further edit and a new architecture
/// inherits the behaviour by construction.
#[derive(Clone)]
pub(crate) struct LayerPlacement {
    /// Absolute index of this segment's first layer.
    layer_start: usize,
    /// The segment's layers the processor holds, as offsets into it
    /// ([`processor_run`]); empty for a segment wholly on one device.
    processor: std::ops::Range<usize>,
    /// The card, when any layer is going there.
    gpu: Option<Device>,
    /// Where everything else goes.
    cpu: Device,
    /// RoPE tables per device. Built by moving, not recomputing: `to_device`
    /// on a plain tensor is a copy, and these are small next to the weights.
    rope_gpu: Option<(Tensor, Tensor)>,
    rope_cpu: (Tensor, Tensor),
    /// The tables of the sliding-window layers, where those rotate
    /// differently from the rest (Gemma 3, [`super::rope::LayerRope`]);
    /// `None` for every other model, whose layers all take the ones above.
    windowed_rope: Option<WindowedTables>,
    /// How many of the segment's card-held layers, from the start, keep their
    /// routed experts in the machine's memory while everything else of theirs
    /// — attention, its cache, the router, a shared expert — stays on the card
    /// (#138 (3), llama.cpp's `--n-cpu-moe`). 0 for none, and always 0 without
    /// a card. A layer already on the processor holds its experts there anyway.
    experts_on_the_processor: usize,
    /// Slots on the card for each layer that keeps its experts in the
    /// machine's memory: its expert bank (#366 (5)). 0 for none.
    expert_slots: usize,
    /// Pins the banks' expert stacks and times it
    /// ([`super::moe_bank::BankPinning`]); `None` where no layer keeps a bank.
    /// Lives as long as the load's placement.
    bank_pinning: Option<std::sync::Arc<super::moe_bank::BankPinning>>,
}

/// [`LayerPlacement::with_windowed_rope`]'s tables and the layers they are for.
#[derive(Clone)]
struct WindowedTables {
    window: super::SlidingWindow,
    gpu: Option<(Tensor, Tensor)>,
    cpu: (Tensor, Tensor),
}

impl LayerPlacement {
    /// Everything on one device — the behaviour before hybrid placement, and
    /// still what a model that fits (or one with no card) gets.
    pub(crate) fn uniform(
        layer_start: usize,
        device: Device,
        cos: Tensor,
        sin: Tensor,
    ) -> candle_core::Result<Self> {
        let on_gpu = device.is_cuda();
        Ok(Self {
            layer_start,
            processor: 0..0,
            gpu: if on_gpu { Some(device.clone()) } else { None },
            cpu: if on_gpu { Device::Cpu } else { device },
            rope_gpu: if on_gpu {
                Some((cos.clone(), sin.clone()))
            } else {
                None
            },
            rope_cpu: (cos, sin),
            windowed_rope: None,
            experts_on_the_processor: 0,
            expert_slots: 0,
            bank_pinning: None,
        })
    }

    /// Split: the segment's `processor` layers (offsets, [`processor_run`])
    /// on the processor, the rest on the card.
    pub(crate) fn split(
        layer_start: usize,
        gpu: Device,
        processor: std::ops::Range<usize>,
        cos: Tensor,
        sin: Tensor,
    ) -> candle_core::Result<Self> {
        let rope_cpu = (cos.to_device(&Device::Cpu)?, sin.to_device(&Device::Cpu)?);
        Ok(Self {
            layer_start,
            processor,
            gpu: Some(gpu),
            cpu: Device::Cpu,
            rope_gpu: Some((cos, sin)),
            rope_cpu,
            windowed_rope: None,
            experts_on_the_processor: 0,
            expert_slots: 0,
            bank_pinning: None,
        })
    }

    /// The RoPE tables of the layers `window` names, on each device a layer
    /// can go to. [`Self::rope_for`] hands them to those layers — the one
    /// place a layer's tables come from, so no per-architecture loop can
    /// rotate a windowed layer with the global ones.
    pub(crate) fn with_windowed_rope(
        mut self,
        window: super::SlidingWindow,
        cos: Tensor,
        sin: Tensor,
    ) -> candle_core::Result<Self> {
        let gpu = match &self.gpu {
            Some(gpu) => Some((cos.to_device(gpu)?, sin.to_device(gpu)?)),
            None => None,
        };
        let cpu = (cos.to_device(&self.cpu)?, sin.to_device(&self.cpu)?);
        self.windowed_rope = Some(WindowedTables { window, gpu, cpu });
        Ok(self)
    }

    /// The routed experts of the first `n` card-held layers kept in the
    /// machine's memory ([`Self::experts_device_for`]). The first, as
    /// llama.cpp's `--n-cpu-moe` picks them ("the first N layers",
    /// `llm_add_n_cpu_ffn_overrides` over `LLM_FFN_EXPS_REGEX`, `common/arg.cpp`
    /// at `4b1a27f` — routed experts only, the shared expert stays): which
    /// layers does not change the work, since every MoE layer of a model costs
    /// the same. A no-op without a card.
    pub(crate) fn with_experts_on_the_processor(mut self, n: usize) -> Self {
        if self.gpu.is_some() {
            self.experts_on_the_processor = n;
        }
        self
    }

    /// Each layer keeping its experts in the machine's memory
    /// ([`Self::with_experts_on_the_processor`]) also keeps `slots` of them on
    /// the card — the ones it used lately ([`Self::expert_slots_for`],
    /// `layers::moe_bank`, #366 (5)). A no-op without a card.
    pub(crate) fn with_expert_slots(mut self, slots: usize) -> Self {
        if self.gpu.is_some() {
            self.expert_slots = slots;
        }
        self
    }

    /// The load's banks pin their stacks through `pinning`, which says what
    /// it pinned and how long it took when the load ends.
    pub(crate) fn with_bank_pinning(mut self, pinning: super::moe_bank::BankPinning) -> Self {
        self.bank_pinning = Some(std::sync::Arc::new(pinning));
        self
    }

    /// Where a bank's stack takes its pinned block.
    pub(crate) fn bank_pinning(&self) -> Option<&super::moe_bank::BankPinning> {
        self.bank_pinning.as_deref()
    }

    /// The slots layer `abs_layer` keeps on the card for its experts: the
    /// placement's count where the layer keeps its experts in the machine's
    /// memory, 0 everywhere else.
    pub(crate) fn expert_slots_for(&self, abs_layer: usize) -> usize {
        if self.experts_in_ram(abs_layer) {
            self.expert_slots
        } else {
            0
        }
    }

    /// Where a model's next-token-prediction block loads (#425): as the
    /// segment's last layer `last` does — the block is that layer's neighbour
    /// on every path its rows take — with a card-held block's routed experts
    /// in the machine's memory where `experts_in_ram`: a segment with a
    /// processor side, whose budget they are charged to. Ask it with `last`,
    /// never the block's own index, which lies past the segment. No planner
    /// charges the block, so the loader takes its card bytes off the
    /// conversations' budget; a 35B-A3B's routed experts alone are 855 MB. A
    /// segment wholly on a card has no processor side to charge them to, so
    /// they stay with the last layer's (#425 (a): a split's first segment,
    /// [0,1) of the 35B-A3B; llama.cpp counts the block as one more layer,
    /// placed as `-ngl` places the last).
    pub(crate) fn for_the_next_token_block(&self, experts_in_ram: bool) -> Self {
        if experts_in_ram {
            self.clone().with_experts_on_the_processor(usize::MAX)
        } else {
            self.clone()
        }
    }

    /// Where a split's guess head loads when its card has no room for it
    /// (`mtp::split_head_home`, #485): the block, asked with the segment's
    /// last layer `last` as [`Self::for_the_next_token_block`] is, on the
    /// processor — experts and RoPE tables with it — every other layer
    /// placed as before. A whole-card placement keeps its processor tables
    /// on the card ([`Self::uniform`]), so they are moved here.
    pub(crate) fn for_the_block_in_system_memory(&self, last: usize) -> candle_core::Result<Self> {
        let mut placed = self.clone();
        let offset = last.saturating_sub(self.layer_start);
        placed.processor = offset..offset + 1;
        placed.experts_on_the_processor = 0;
        let cpu = placed.cpu.clone();
        let (cos, sin) = &self.rope_cpu;
        placed.rope_cpu = (cos.to_device(&cpu)?, sin.to_device(&cpu)?);
        if let Some(w) = placed.windowed_rope.as_mut() {
            w.cpu = (w.cpu.0.to_device(&cpu)?, w.cpu.1.to_device(&cpu)?);
        }
        Ok(placed)
    }

    fn on_gpu(&self, abs_layer: usize) -> bool {
        // `checked_sub`, not `saturating_sub`: an index below this segment's
        // start is not in the segment at all, and saturating it to 0 reads as
        // "the first layer", i.e. on the card. Caught by
        // `the_split_puts_the_first_layers_on_the_card_and_the_rest_on_the_processor`,
        // which is the difference between a guard and a comment.
        let Some(offset) = abs_layer.checked_sub(self.layer_start) else {
            return false;
        };
        self.gpu.is_some() && !self.processor.contains(&offset)
    }

    /// The device layer `abs_layer` loads onto.
    pub(crate) fn device_for(&self, abs_layer: usize) -> Device {
        match (&self.gpu, self.on_gpu(abs_layer)) {
            (Some(gpu), true) => gpu.clone(),
            _ => self.cpu.clone(),
        }
    }

    /// The device layer `abs_layer`'s routed experts load onto: the
    /// processor for one of the first card-held layers
    /// [`Self::with_experts_on_the_processor`] names, the layer's own device
    /// otherwise. `split::loader::load_moe_ffn` asks it — the one loader of
    /// experts — so no per-layer loop can place them differently.
    pub(crate) fn experts_device_for(&self, abs_layer: usize) -> Device {
        if self.experts_in_ram(abs_layer) {
            self.cpu.clone()
        } else {
            self.device_for(abs_layer)
        }
    }

    /// Does card-held layer `abs_layer` keep its experts in the machine's memory?
    fn experts_in_ram(&self, abs_layer: usize) -> bool {
        self.on_gpu(abs_layer)
            && abs_layer
                .checked_sub(self.layer_start)
                .is_some_and(|offset| offset < self.experts_on_the_processor)
    }

    /// The RoPE tables for that layer, already on its device.
    pub(crate) fn rope_for(&self, abs_layer: usize) -> (Tensor, Tensor) {
        let (gpu, cpu) = match &self.windowed_rope {
            Some(w) if w.window.for_layer(abs_layer).is_some() => (&w.gpu, &w.cpu),
            _ => (&self.rope_gpu, &self.rope_cpu),
        };
        match (gpu, self.on_gpu(abs_layer)) {
            (Some((c, s)), true) => (c.clone(), s.clone()),
            _ => (cpu.0.clone(), cpu.1.clone()),
        }
    }

    /// The device of each of `layers` — the file's numbers, in the order they
    /// run — for the model to keep.
    pub(crate) fn devices(&self, layers: impl Iterator<Item = usize>) -> Vec<Device> {
        layers.map(|layer| self.device_for(layer)).collect()
    }

    /// Is this segment of `layer_count` layers actually split across two
    /// devices — does its processor run hold any of them?
    pub(crate) fn is_hybrid(&self, layer_count: usize) -> bool {
        self.gpu.is_some() && self.processor.start < self.processor.end.min(layer_count)
    }

    /// The card, when some of this segment's weights sit on the processor —
    /// whole layers, or a card-held layer's routed experts.
    pub(crate) fn card_beside_the_processor(&self, layer_count: usize) -> Option<&Device> {
        self.gpu
            .as_ref()
            .filter(|_| self.is_hybrid(layer_count) || self.experts_on_the_processor > 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The owner's step may use every core where most of what the processor
    /// holds is read through a table, by bytes and in the layers it holds alone.
    #[test]
    fn low_bit_weights_are_told_by_the_bytes_the_processor_holds() {
        use candle_core::quantized::gguf_file::{Content, TensorInfo, VersionedMagic};
        use candle_core::quantized::GgmlDType::{self, Iq2Xxs, Iq3S, Q4K, Q6K};
        let tensors = |held: &[(&str, GgmlDType, usize)]| Content {
            magic: VersionedMagic::GgufV3,
            metadata: Default::default(),
            tensor_infos: held
                .iter()
                .map(|&(name, ggml_dtype, rows)| {
                    let shape = (rows, 256).into();
                    let info = TensorInfo {
                        ggml_dtype,
                        shape,
                        offset: 0,
                        stored: Default::default(),
                    };
                    (name.to_string(), info)
                })
                .collect(),
            tensor_data_offset: 0,
        };
        let ct = tensors(&[
            ("token_embd.weight", Q4K, 9000),
            ("blk.0.ffn_down.weight", Q4K, 100),
            ("blk.0.attn_q.weight", Iq2Xxs, 100),
            ("blk.1.ffn_down.weight", Iq2Xxs, 100),
            ("blk.1.attn_q.weight", Iq3S, 100),
            ("blk.1.attn_v.weight", Q6K, 20),
            ("output.weight", Q6K, 9000),
        ]);
        // 144 bytes of Q4_K to 66 of IQ2_XXS a row.
        assert!(!mostly_low_bit(&ct, |layer| layer == 0));
        assert!(mostly_low_bit(&ct, |layer| layer == 1));
        assert!(!mostly_low_bit(&ct, |_| false), "a model whole on the card");
    }
    use crate::inference::split::kv_budget::kv_bytes_per_token;
    use crate::inference::split::kv_cache::KvStorage;

    const MB: u64 = 1024 * 1024;
    const GB: u64 = 1024 * MB;

    /// `weights` spread evenly over `layers` layers, as every layer of a
    /// segment was charged before #343.
    fn even(weights: u64, layers: usize) -> Vec<u64> {
        vec![weights / layers as u64; layers]
    }

    /// `layers` layers' caches of `elems` K and V elements a token each, kept
    /// as `storage`, at `context` positions.
    fn segment_kv(layers: usize, elems: usize, storage: KvStorage, context: u64) -> u64 {
        kv_bytes_per_token(1, elems, elems, storage) * context * layers as u64
    }

    /// The reported case: a 14B segment wanting 9347 MB against a 4990 MB
    /// budget, on a card with 5151 MB free. It used to get **nothing**.
    #[test]
    fn the_reported_case_now_puts_something_on_the_card() {
        let total = 48;
        let weights = 9347 * MB;
        let n = plan_gpu_layers(
            split_room_bytes(SplitCard::room(4990 * MB)),
            &even(weights, total),
            segment_kv(total, 1024, KvStorage::F32, 4096),
            RunPlace::Tail,
        );
        assert!(n > 0, "still placing nothing on a card with room");
        assert!(n < total, "claimed to fit a segment that does not fit");
        // And what it placed must actually fit inside the budget.
        let per_layer = weights / total as u64;
        let kv = kv_bytes_per_token(1, 1024, 1024, KvStorage::F32) * 4096;
        assert!(
            n as u64 * (per_layer + kv) + FORWARD_BUFFER_RESERVE_BYTES <= 4990 * MB,
            "the plan overcommits the card"
        );
    }

    /// What the card holds is the pool's count when a hybrid split applies, and
    /// the whole segment otherwise — one answer for the placement AND the
    /// loader's KV budget (#104: the budget charged all 40 layers of a 36-of-40
    /// placement to the card and left 15 MB for conversations).
    #[test]
    fn the_card_holds_the_split_count_and_only_when_a_split_applies() {
        assert_eq!(layers_on_device(Some(36), true, true, 40), 36, "hybrid");
        assert_eq!(layers_on_device(None, true, true, 40), 40, "fits whole");
        assert_eq!(
            layers_on_device(Some(40), true, true, 40),
            40,
            "a count covering the segment is not a split"
        );
        assert_eq!(
            layers_on_device(Some(36), false, true, 40),
            40,
            "an architecture that may not be split loads whole on the card"
        );
        assert_eq!(
            layers_on_device(Some(36), true, false, 40),
            40,
            "on the processor there is nothing to split off"
        );
    }

    #[test]
    fn a_segment_that_fits_entirely_goes_entirely_to_the_card() {
        // 2 GB of weights, 8 GB budget: everything, and never more than exists.
        let n = plan_gpu_layers(
            split_room_bytes(SplitCard::room(8 * GB)),
            &even(2 * GB, 28),
            segment_kv(28, 512, KvStorage::F32, 4096),
            RunPlace::Tail,
        );
        assert_eq!(n, 28);
    }

    #[test]
    fn a_card_with_no_room_still_gets_nothing() {
        // The whole budget is swallowed by the forward-buffer reserve.
        assert_eq!(
            plan_gpu_layers(
                split_room_bytes(SplitCard::room(256 * MB)),
                &even(8 * GB, 32),
                segment_kv(32, 1024, KvStorage::F32, 4096),
                RunPlace::Tail
            ),
            0
        );
        // And a zero budget cannot go negative or wrap.
        assert_eq!(
            plan_gpu_layers(
                0,
                &even(8 * GB, 32),
                segment_kv(32, 1024, KvStorage::F32, 4096),
                RunPlace::Tail
            ),
            0
        );
    }

    /// **A split fills the share its load reads** (#365): on this node's 8 GB
    /// card a 14B's spawn had 6,621 MB of room and its load read 7,291 MB
    /// free (2026-10-28). Where no worker was asked the room stands in for the
    /// reading; asked, the share is the load's line on what it read — never
    /// past the room less the forward reserve, and smaller where the card was
    /// taken after the room was read.
    #[test]
    fn a_split_fills_the_share_its_load_reads() {
        let room = 6_621 * MB;
        let unasked = split_room_bytes(SplitCard::room(room));
        let read = split_room_bytes(SplitCard::read_by_the_load(room, 7_291 * MB));
        assert_eq!(unasked, room / 100 * 85);
        assert_eq!(read, 7_291 * MB / 100 * 85);
        assert!(
            read > unasked + 500 * MB,
            "the load's reading gave the split {} MB more",
            (read - unasked) / MB
        );
        assert_eq!(
            split_room_bytes(SplitCard::read_by_the_load(room, 20 * GB)),
            room - FORWARD_BUFFER_RESERVE_BYTES,
            "a reading past the room leaves the pool's own line standing"
        );
        assert!(
            split_room_bytes(SplitCard::read_by_the_load(room, 5_000 * MB)) < unasked,
            "a card taken since the room was read shrinks the share"
        );
    }

    /// **A placement sized to one long prompt keeps its forward's buffers
    /// beneath the load's line** (#454). Measured on this node's 8 GB card
    /// (2026-11-15): the load read 7,730 MB free, and a split filled to the
    /// line kept 2,017 MB for a 15,283-token prompt's cache. Its first
    /// forward left room for 1,760 MB of the 1,860 it needed. Every other
    /// split keeps the line as it was, and the room still binds where it is
    /// the smaller.
    #[test]
    fn a_split_sized_to_one_long_prompt_keeps_its_forward_beneath_the_line() {
        let room = 7_060 * MB;
        let read = SplitCard::read_by_the_load(room, 7_730 * MB);
        use super::super::kv_budget::CardHolds::APart;
        let line = super::super::kv_budget::weights_and_caches_room(7_730 * MB, APart);
        assert_eq!(split_room_bytes(read), line, "every other split: the line");
        assert_eq!(
            split_room_bytes(read.for_one_long_prompt()),
            line - FORWARD_BUFFER_RESERVE_BYTES,
            "one long prompt: the line less the forward's buffers"
        );
        let unasked = SplitCard::room(2 * GB);
        assert_eq!(
            split_room_bytes(unasked.for_one_long_prompt()),
            split_room_bytes(unasked).min(
                super::super::kv_budget::weights_and_caches_room(2 * GB, APart)
                    - FORWARD_BUFFER_RESERVE_BYTES
            ),
        );
    }

    /// KV is charged per layer placed, not as a lump — so asking for a longer
    /// conversation must move layers off the card, never leave the plan
    /// unchanged. This is the property that replaces llama.cpp's flat reserve.
    #[test]
    fn a_longer_context_costs_layers_on_the_card() {
        let args = |ctx| {
            plan_gpu_layers(
                split_room_bytes(SplitCard::room(6 * GB)),
                &even(4 * GB, 32),
                segment_kv(32, 1024, KvStorage::F32, ctx),
                RunPlace::Tail,
            )
        };
        let short = args(2048);
        let long = args(32768);
        assert!(
            long < short,
            "context length did not affect placement ({short} at 2k, {long} at 32k) — \
             KV is not being charged per layer"
        );
    }

    #[test]
    fn the_mirror_is_charged_for() {
        // The f16 flash mirror is real graphics memory (see `LayerKv`), so a
        // model maintaining one must not be planned as though it were free.
        let plain = plan_gpu_layers(
            split_room_bytes(SplitCard::room(6 * GB)),
            &even(4 * GB, 32),
            segment_kv(32, 1024, KvStorage::F32, 8192),
            RunPlace::Tail,
        );
        let mirrored = plan_gpu_layers(
            split_room_bytes(SplitCard::room(6 * GB)),
            &even(4 * GB, 32),
            segment_kv(32, 1024, KvStorage::F32Mirrored, 8192),
            RunPlace::Tail,
        );
        assert!(mirrored <= plain, "mirroring must not increase the plan");
        // And the half cache, at a third of the mirrored layout's bytes, leaves
        // room for more of the model on the card (FUTURE_WORK #194).
        let half = plan_gpu_layers(
            split_room_bytes(SplitCard::room(6 * GB)),
            &even(4 * GB, 32),
            segment_kv(32, 1024, KvStorage::F16, 8192),
            RunPlace::Tail,
        );
        assert!(
            half > mirrored,
            "the half cache must place more layers ({half} vs {mirrored})"
        );
    }

    /// The boundary is the whole contract: layers before it on the card,
    /// layers after it on the processor, and the RoPE tables following their
    /// layer so no op ever meets tensors from two devices.
    #[test]
    fn the_split_puts_the_first_layers_on_the_card_and_the_rest_on_the_processor() {
        let cos = Tensor::zeros((4, 2), candle_core::DType::F32, &Device::Cpu).unwrap();
        let sin = cos.clone();
        // `Device::Cpu` stands in for the card here: the placement logic is
        // about indices, and a machine running these tests has no GPU.
        let p = LayerPlacement::split(10, Device::Cpu, 3..usize::MAX, cos, sin).unwrap();
        // Absolute indices 10,11,12 are the segment's first three.
        assert!(p.on_gpu(10) && p.on_gpu(11) && p.on_gpu(12));
        assert!(!p.on_gpu(13), "boundary is off by one");
        // And a layer before this segment's start must never read as on-card.
        assert!(!p.on_gpu(9), "index below layer_start wrapped");
        assert_eq!(p.devices(10..15).len(), 5);
    }

    /// #138 (3): the experts of the first n CARD-held layers go to the
    /// processor and nothing else of theirs does; a layer already on the
    /// processor, a layer past n, and a placement with no card are untouched.
    #[test]
    fn the_first_card_layers_keep_their_experts_in_the_machines_memory() {
        let cos = Tensor::zeros((4, 2), candle_core::DType::F32, &Device::Cpu).unwrap();
        // `Device::Cpu` stands in for the card, as above: `split` records it
        // as the card, and the rule is about indices.
        let p = LayerPlacement::split(10, Device::Cpu, 3..usize::MAX, cos.clone(), cos.clone())
            .unwrap()
            .with_experts_on_the_processor(2);
        // Layers 10, 11: on the card, experts in RAM. 12: on the card, experts
        // there too. 13: on the processor, experts with it.
        for (layer, on_card, experts_in_ram) in [
            (10, true, true),
            (11, true, true),
            (12, true, false),
            (13, false, false),
        ] {
            assert_eq!(p.on_gpu(layer), on_card, "layer {layer}");
            assert_eq!(
                p.experts_in_ram(layer),
                experts_in_ram,
                "layer {layer}'s experts"
            );
        }
        assert!(!p.experts_in_ram(9), "a layer below the segment wrapped");
        assert!(p.card_beside_the_processor(5).is_some());

        let whole = LayerPlacement::split(0, Device::Cpu, 0..0, cos.clone(), cos.clone())
            .unwrap()
            .with_experts_on_the_processor(1);
        assert!(
            !whole.is_hybrid(4),
            "experts in RAM do not make a layer split"
        );
        assert!(
            whole.card_beside_the_processor(4).is_some(),
            "the processor-held experts are given the card for a prompt"
        );
        assert!(
            LayerPlacement::split(0, Device::Cpu, 0..0, cos.clone(), cos.clone())
                .unwrap()
                .card_beside_the_processor(4)
                .is_none(),
            "a card holding everything has nothing beside it"
        );

        // No card: nothing to keep off it.
        let none = LayerPlacement::uniform(0, Device::Cpu, cos.clone(), cos)
            .unwrap()
            .with_experts_on_the_processor(2);
        assert!(!none.experts_in_ram(0));
        assert!(none.card_beside_the_processor(4).is_none());
    }

    /// Gemma 3: the windowed layers take their own tables, on whichever
    /// device each layer went to, and every sixth layer the global ones.
    #[test]
    fn windowed_layers_take_their_own_rope_tables() {
        use crate::inference::split::gguf_meta::sliding_window_tests::header;
        let global = Tensor::zeros((4, 2), candle_core::DType::F32, &Device::Cpu).unwrap();
        let windowed = Tensor::ones((4, 2), candle_core::DType::F32, &Device::Cpu).unwrap();
        let window = super::super::SlidingWindow::from_file(&header(
            "gemma3",
            vec![(
                "gemma3.attention.sliding_window",
                candle_core::quantized::gguf_file::Value::U32(512),
            )],
        ))
        .unwrap();
        // `Device::Cpu` stands in for the card, as above: layers 0-2 "on the card".
        let p = LayerPlacement::split(0, Device::Cpu, 3..usize::MAX, global.clone(), global)
            .unwrap()
            .with_windowed_rope(window, windowed.clone(), windowed)
            .unwrap();
        let first = |layer: usize| {
            p.rope_for(layer)
                .0
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()[0]
        };
        for layer in 0..12 {
            let want = if layer % 6 == 5 { 0.0 } else { 1.0 };
            assert_eq!(first(layer), want, "layer {layer}");
        }
    }

    /// A middle run is for a card that could guess without it: the whole
    /// model, every layer keeping its own cache. Gemma 4 E2B (shared caches)
    /// and Qwen 3.5 (recurrent layers) keep the card-first tail — the card
    /// refuses to guess for them (`SplitModel::card_guess_skips`), so the
    /// middle bought them nothing and cost card layers.
    #[test]
    fn only_a_whole_model_whose_layers_keep_their_own_caches_may_guess() {
        use candle_core::quantized::gguf_file::{Content, TensorInfo, Value, VersionedMagic};
        let header = |arch: &str, metadata: Vec<(&str, Value)>, tensors: &[&str]| Content {
            magic: VersionedMagic::GgufV3,
            metadata: std::iter::once(("general.architecture", Value::String(arch.into())))
                .chain(metadata)
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
            tensor_infos: tensors
                .iter()
                .map(|n| {
                    (
                        n.to_string(),
                        TensorInfo {
                            ggml_dtype: candle_core::quantized::GgmlDType::F32,
                            shape: candle_core::Shape::from(1usize),
                            offset: 0,
                            stored: Default::default(),
                        },
                    )
                })
                .collect(),
            tensor_data_offset: 0,
        };
        let plain = header("qwen2", vec![("qwen2.block_count", Value::U32(4))], &[]);
        assert!(card_may_guess(&plain, 0, 4, true, true));
        assert!(!card_may_guess(&plain, 0, 4, true, false), "no output head");
        assert!(!card_may_guess(&plain, 0, 4, false, true), "no token table");

        let recurrent = header(
            "qwen35",
            vec![("qwen35.block_count", Value::U32(4))],
            &["blk.1.ssm_conv1d.weight"],
        );
        assert!(!card_may_guess(&recurrent, 0, 4, true, true));

        let shared = header(
            "gemma4",
            vec![
                ("gemma4.block_count", Value::U32(4)),
                ("gemma4.attention.shared_kv_layers", Value::U32(2)),
            ],
            &[],
        );
        assert!(!card_may_guess(&shared, 0, 4, true, true));
    }

    #[test]
    fn a_uniform_placement_is_never_hybrid() {
        let cos = Tensor::zeros((4, 2), candle_core::DType::F32, &Device::Cpu).unwrap();
        let p = LayerPlacement::uniform(0, Device::Cpu, cos.clone(), cos).unwrap();
        assert!(
            !p.is_hybrid(32),
            "a single-device model must not take the transition path"
        );
        assert!(p.devices(0..32).iter().all(|d| !d.is_cuda()));
    }

    #[test]
    fn degenerate_inputs_do_not_panic_or_wrap() {
        assert_eq!(
            plan_gpu_layers(u64::MAX, &[0; 8], 0, RunPlace::Tail),
            0,
            "unpriced"
        );
        assert_eq!(plan_gpu_layers(0, &[], 1, RunPlace::Tail), 0, "no layers");
        // Never more layers than the segment has, however large the budget.
        assert_eq!(plan_gpu_layers(u64::MAX, &[1; 8], 0, RunPlace::Tail), 8);
        assert_eq!(
            plan_gpu_layers(u64::MAX, &[u64::MAX; 3], u64::MAX, RunPlace::Tail),
            0
        );
    }

    /// **Each layer is charged its own weights** (#343): the card takes the
    /// FIRST layers, and a quantization mix gives some more bits than others.
    /// Averaged, a heavy opening placed one layer too many and a light one a
    /// layer too few.
    #[test]
    fn the_card_is_charged_its_own_layers_not_their_average() {
        let budget = 450 * MB;
        // 300 + 100 fits 450, a third layer does not; averaged at 150, three did.
        let heavy_first = [300 * MB, 100 * MB, 100 * MB, 100 * MB];
        assert_eq!(plan_gpu_layers(budget, &heavy_first, 0, RunPlace::Tail), 2);
        assert_eq!(
            plan_gpu_layers(budget, &even(600 * MB, 4), 0, RunPlace::Tail),
            3
        );
        // Light first: three fit in 350; averaged at 150, only two did.
        let budget = 350 * MB;
        let heavy_last = [100 * MB, 100 * MB, 100 * MB, 300 * MB];
        assert_eq!(plan_gpu_layers(budget, &heavy_last, 0, RunPlace::Tail), 3);
        assert_eq!(
            plan_gpu_layers(budget, &even(600 * MB, 4), 0, RunPlace::Tail),
            2
        );
        // A layer's cache comes with it: 40 MB of cache a layer moves the
        // heavy opening's line to one.
        assert_eq!(
            plan_gpu_layers(budget + 100 * MB, &heavy_first, 4 * 40 * MB, RunPlace::Tail),
            1
        );
    }

    /// **A whole model's processor run sits a tenth of the way in** (2026-10-28):
    /// the card keeps the model's first layers AND its last, which is what lets
    /// it guess without the run. A segment that is not a whole model, a card
    /// holding under a fifth of the layers (`CARD_GUESS_MIN_SHARE`), and a
    /// count covering everything keep the old answer.
    #[test]
    fn a_whole_models_processor_run_sits_early_in_the_middle() {
        // The 14B on an 8 GB card: 27 of 48 on the card, 21 on the processor.
        assert_eq!(processor_run(48, 27, RunPlace::MiddleForGuessing), 5..26);
        // Qwen2.5-7B with 16 of 28 on the card.
        assert_eq!(processor_run(28, 16, RunPlace::MiddleForGuessing), 3..15);
        // A first segment: the tail, card-first, whatever the count.
        assert_eq!(processor_run(48, 27, RunPlace::Tail), 27..48);
        // Under a fifth on the card: a guess would skip too much, so the tail.
        assert_eq!(processor_run(48, 9, RunPlace::MiddleForGuessing), 9..48);
        // A fifth and up still guess — 12 of 48 is a larger model's share on
        // this 8 GB card, 23 where the 14B lands on a busy desktop.
        assert_eq!(processor_run(48, 10, RunPlace::MiddleForGuessing), 5..43);
        assert_eq!(processor_run(48, 12, RunPlace::MiddleForGuessing), 5..41);
        assert_eq!(processor_run(48, 23, RunPlace::MiddleForGuessing), 5..30);
        // Everything on the card: no run at all, never a run past the end.
        assert!(processor_run(48, 48, RunPlace::MiddleForGuessing).is_empty());
        assert!(processor_run(48, 60, RunPlace::MiddleForGuessing).is_empty());
        // A short model keeps at least one layer before the run.
        assert_eq!(processor_run(4, 3, RunPlace::MiddleForGuessing), 1..2);
        // Every answer is one run of `len - on_card` inside the segment.
        for len in 1..100 {
            for on_card in 0..=len {
                for place in [RunPlace::Tail, RunPlace::Start, RunPlace::MiddleForGuessing] {
                    let run = processor_run(len, on_card, place);
                    assert_eq!(run.len(), len - on_card, "{len} {on_card} {place:?}");
                    assert!(run.end <= len, "{len} {on_card} {place:?}: {run:?}");
                }
            }
        }
    }

    /// **The card is charged the layers it HOLDS** — a whole model's card
    /// holds both ends, which Q4_K_M gives more bits — so a count is priced
    /// by its own set, never the first `n` layers'.
    #[test]
    fn a_whole_models_card_is_charged_both_ends() {
        // Ten layers; the last is heavy. Card-first, six light layers fit 650
        // MB; holding both ends, the card holds the heavy last one too.
        let mut weights = vec![100 * MB; 10];
        weights[9] = 300 * MB;
        assert_eq!(plan_gpu_layers(650 * MB, &weights, 0, RunPlace::Tail), 6);
        // Holding both ends: 6 on the card is layers 0 and 5..10 (800 MB), 5
        // is layers 0 and 6..10 (700 MB), 4 is layers 0 and 7..10 (600 MB) —
        // the most that fit, over a fifth (`CARD_GUESS_MIN_SHARE`).
        assert_eq!(
            plan_gpu_layers(650 * MB, &weights, 0, RunPlace::MiddleForGuessing),
            4
        );
        // 7 on the card is layers 0 and 4..10: 900 MB.
        assert_eq!(
            plan_gpu_layers(900 * MB, &weights, 0, RunPlace::MiddleForGuessing),
            7
        );
        assert_eq!(
            plan_gpu_layers(899 * MB, &weights, 0, RunPlace::MiddleForGuessing),
            6
        );
    }

    /// **A segment that does not start the model runs its first layers on the
    /// processor** (#461 (4), llama.cpp's order): widened at its start, its
    /// held layers stay on the card. A first segment and a whole model keep
    /// their answers.
    #[test]
    fn a_far_segments_processor_run_is_its_first_layers() {
        // `[20..48)` of the 14B with 22 on the card: the processor takes the
        // six it grew by, the card the held `[26..48)` and the head.
        assert_eq!(processor_run(28, 22, RunPlace::Start), 0..6);
        assert_eq!(processor_run(28, 0, RunPlace::Start), 0..28);
        assert!(processor_run(28, 28, RunPlace::Start).is_empty());
        assert!(processor_run(28, 40, RunPlace::Start).is_empty());
        // The same count card-first put the held `[42..48)` on the processor.
        assert_eq!(processor_run(28, 22, RunPlace::Tail), 22..28);
        // Which place a segment has, by its facts.
        assert_eq!(RunPlace::of(true, true, true), RunPlace::MiddleForGuessing);
        assert_eq!(RunPlace::of(true, true, false), RunPlace::Tail);
        assert_eq!(RunPlace::of(true, false, true), RunPlace::Tail);
        assert_eq!(RunPlace::of(false, true, true), RunPlace::Start);
        assert_eq!(RunPlace::of(false, false, false), RunPlace::Start);
    }

    /// The card holding a far segment's END is charged those layers: Q4_K_M
    /// gives a model's last eighth more bits, so the count is priced by the
    /// set the card holds, never the first `n` layers'.
    #[test]
    fn a_far_segments_card_is_charged_its_last_layers() {
        let mut weights = vec![100 * MB; 10];
        weights[9] = 300 * MB;
        // Card-first, six light layers fit 650 MB.
        assert_eq!(plan_gpu_layers(650 * MB, &weights, 0, RunPlace::Tail), 6);
        // Holding the end: 4 is layers 6..10 (600 MB), 5 is 5..10 (700 MB).
        assert_eq!(plan_gpu_layers(650 * MB, &weights, 0, RunPlace::Start), 4);
        assert_eq!(plan_gpu_layers(700 * MB, &weights, 0, RunPlace::Start), 5);
    }

    /// The loader's placement of a whole model: card, processor run, card —
    /// and a layer below the segment never on the card.
    #[test]
    fn a_middle_run_puts_both_ends_on_the_card() {
        let cos = Tensor::zeros((4, 2), candle_core::DType::F32, &Device::Cpu).unwrap();
        // `Device::Cpu` stands in for the card, as above.
        let p = LayerPlacement::split(
            0,
            Device::Cpu,
            processor_run(10, 6, RunPlace::MiddleForGuessing),
            cos.clone(),
            cos,
        )
        .unwrap();
        let on: Vec<bool> = (0..10).map(|l| p.on_gpu(l)).collect();
        assert_eq!(
            on,
            [true, false, false, false, false, true, true, true, true, true],
            "run {:?}",
            processor_run(10, 6, RunPlace::MiddleForGuessing)
        );
        assert!(p.is_hybrid(10));
    }
}
