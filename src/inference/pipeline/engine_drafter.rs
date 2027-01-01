//! The drafter of speculation across computers (`pipeline::dsd`) as an
//! ordinary small model, run in THIS engine from its own shards
//! (`docs/plans/split_speculation.md` Phase 1 item 3).
//!
//! DSD drafted only with llama.cpp from a whole GGUF named in
//! `inference.draft_model_path`: a build without the `llama` feature could not
//! speculate across computers at all, and a node must never assemble a model
//! file from shards (CLAUDE.md), so the drafter had to be a file the operator
//! put there by hand. Here the drafter is a model the node already holds — a
//! same-family sibling, e.g. Qwen2.5-0.5B for any Qwen2.5 — served by its own
//! worker like any other model, and asked for guesses over the worker IPC
//! (`DaemonMsg::Draft`).
//!
//! **The worker keeps the drafting cache between rounds**, keyed by the target
//! request's id, and this side tracks how much of it is still true
//! ([`EngineDrafter::valid`]): after a call the cache holds the sequence so far
//! plus all but the last guess, and the round's check says how many of those
//! guesses were right. The next call cuts the cache back to that and reads only
//! what is new — the token the check sampled, and the last guess when every one
//! was kept. So a round costs the drafter one short prefill and γ steps, never
//! the conversation again. A round whose guesses came from elsewhere (an n-gram
//! match) needs no call at all: the next one reads everything since.

use std::sync::OnceLock;

use dashmap::DashMap;

use crate::daemon::state::SharedState;
use crate::error::SwarmError;
use crate::inference::process_pool::Requester;
use crate::inference::worker_ipc::IpcDraft;
use crate::types::{ModelId, SamplingParams};

/// The local model that drafts for a target, and the layer range its worker
/// holds it under (the whole model).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DrafterSpec {
    pub model_id: ModelId,
    pub layer_range: (u32, u32),
    /// Token ids of the target's below this the drafter can read; see
    /// `compatible_vocabularies`.
    pub reads: u32,
    /// How it reads them: as its own, or by their spelling.
    pub words: Words,
    /// The target it guesses for, whose conversation room on the card its
    /// load leaves standing (`ModelProcessPool::draft`'s `beside`).
    pub guesses_for: ModelId,
    /// It keeps a recurrent state (Qwen 3.5's families), which gives back
    /// nothing a check kept of its guesses: they are read again
    /// ([`EngineDrafter::settle`]).
    pub recurrent: bool,
}

impl DrafterSpec {
    /// The target, where its words are matched with the drafter's by spelling
    /// (`IpcDraft::spelled_for`).
    fn spelled_for(&self) -> Option<ModelId> {
        (self.words == Words::Spelled).then(|| self.guesses_for.clone())
    }
}

/// How a drafter reads its target's words.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Words {
    /// The two number their words the same: a model of the target's family.
    Shared,
    /// Another vocabulary, matched word by word by how each is spelled (#752,
    /// `split::SpelledWords`).
    Spelled,
}

/// `(target, drafter, how) → how many token ids the drafter reads`, or `None`
/// when their vocabularies disagree — decided once per pair: two models' token
/// lists do not change while they are held.
fn vocabulary_matches() -> &'static DashMap<(ModelId, ModelId, Words), Option<u32>> {
    static M: OnceLock<DashMap<(ModelId, ModelId, Words), Option<u32>>> = OnceLock::new();
    M.get_or_init(DashMap::new)
}

/// Records that `drafter` reads `target`'s vocabulary (`reads` rows), as if
/// both headers had been read — for a test elsewhere with no header files.
#[cfg(test)]
pub(crate) fn plant_vocabulary_match(target: &ModelId, drafter: &ModelId, reads: u32) {
    vocabulary_matches().insert(
        (target.clone(), drafter.clone(), Words::Shared),
        Some(reads),
    );
}

/// `tokenizer.ggml.token_type` for an entry the tokenizer never produces
/// (llama.cpp's `LLAMA_TOKEN_TYPE_UNUSED`).
const TOKEN_TYPE_UNUSED: i32 = 5;

/// Do these two models read and write the SAME token ids? The drafter's
/// guesses are ids, checked by the target as ids — a guess in another
/// vocabulary is not a wrong guess but a different word, unless the two are
/// matched by spelling ([`spelled_alike`]). Answers the number of
/// ids the drafter can read, or `None`.
///
/// Compared as token LISTS, not embedding sizes — and one list may run past the
/// other only in entries the tokenizer never produces. Qwen2.5-Coder-7B lists
/// 152,064 tokens where Qwen2.5-0.5B lists 151,936: the extra 128 are
/// `[PAD151936]`… of type unused, padding the list to the embedding's size,
/// and the 151,936 before them are identical (checked 2026-09-28 on the headers
/// this node holds). A reply containing one of them is possible only by
/// sampling a padding row, and ends the drafting with an error rather than
/// feeding the drafter an id it has no row for.
fn compatible_vocabularies(
    target: &crate::inference::split::GgufTokenizerMeta,
    drafter: &crate::inference::split::GgufTokenizerMeta,
) -> Option<u32> {
    let common = target.vocab.len().min(drafter.vocab.len());
    if common == 0 || target.vocab[..common] != drafter.vocab[..common] {
        return None;
    }
    let longer = if target.vocab.len() > common {
        target
    } else {
        drafter
    };
    let extra_unused =
        (common..longer.vocab.len()).all(|i| longer.token_types.get(i) == Some(&TOKEN_TYPE_UNUSED));
    extra_unused.then_some(drafter.vocab.len() as u32)
}

/// How many of `target`'s words a drafter of another vocabulary must spell the
/// same, in hundredths, to guess for it at all: a word it spells otherwise is
/// read as its last piece and guessed as its first.
const LEAST_SPELLED_ALIKE_PERCENT: usize = 20;

/// Can `drafter` read `target`'s words by their spelling (#752)? Answers how
/// many there are, all of them read one way or another.
fn spelled_alike(
    target: &crate::inference::split::GgufTokenizerMeta,
    drafter: &crate::inference::split::GgufTokenizerMeta,
) -> Option<u32> {
    let words = crate::inference::split::SpelledWords::between(target, drafter);
    let enough = words.alike() * 100 >= words.len() * LEAST_SPELLED_ALIKE_PERCENT;
    (enough && words.len() > 0).then_some(words.len() as u32)
}

/// `SWARMLLM_SPELLED_DRAFTER=0`: only a model of the target's own vocabulary
/// guesses for it, as before #752 — the A/B inside one binary. Read once.
fn spelled_drafter_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_SPELLED_DRAFTER").as_deref() != Ok("0"))
}

fn drafter_vocabulary(
    state: &SharedState,
    target: &ModelId,
    drafter: &ModelId,
    words: Words,
) -> Option<u32> {
    let key = (target.clone(), drafter.clone(), words);
    if let Some(known) = vocabulary_matches().get(&key) {
        return *known;
    }
    let meta = |m: &ModelId| {
        let header = state
            .model_dir(&m.0)
            .join(crate::model::shard::HEADER_FILENAME);
        crate::inference::split::GgufTokenizerMeta::from_gguf_file(&header).ok()
    };
    // Unknown is not remembered: a header may still arrive.
    let (t, d) = rayon::join(|| meta(target), || meta(drafter));
    let (t, d) = (t?, d?);
    let answer = match words {
        Words::Shared => compatible_vocabularies(&t, &d),
        Words::Spelled => spelled_alike(&t, &d),
    };
    if answer.is_none() {
        // Said to the owner only for the drafter they named: with none named,
        // every held model is asked here, and a 70B split logged five such
        // lines naming none of them configured (2026-11-04).
        // And only once its words were asked by spelling too, where they are.
        let named = state.cfg().inference.draft_model.as_deref() == Some(drafter.0.as_str());
        if named && (words == Words::Spelled || !spelled_drafter_on()) {
            tracing::info!(
                target_model = %target,
                drafter = %drafter,
                "the configured drafter does not share the target's vocabulary — not drafting with it"
            );
        } else {
            tracing::debug!(
                target_model = %target,
                model = %drafter,
                "a held model does not share the target's vocabulary — not a drafter for it"
            );
        }
    }
    vocabulary_matches().insert(key, answer);
    answer
}

/// What choosing a drafter weighs of a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DrafterSize {
    /// How much it knows: [`size_counting_experts`].
    size: u64,
    /// What one guess costs: the weight bytes a token reads (`u64::MAX` when the
    /// header cannot say), so of two copies of one model — an fp16 and a Q8_0
    /// Qwen2.5-0.5B — the cheaper guesses. Name order chose the fp16 here
    /// (2026-10-14), the copy that reads the most for the same guesses.
    reads: u64,
}

/// A model's size for choosing a drafter: layers × width², the part of its
/// parameter count that differs between siblings (Qwen2.5-0.5B 19 M against
/// Qwen2.5-Coder-7B's 360 M; Llama-3.2-1B 67 M against Llama-3.1-8B's 537 M) —
/// times, for a mixture-of-experts model, how many times more it holds than a
/// token reads ([`size_counting_experts`]). Bytes on disk alone would compare an
/// fp16 small model with a 4-bit large one.
fn size_proxy(state: &SharedState, model: &ModelId) -> Option<DrafterSize> {
    let meta = state.gguf_meta_for(model)?;
    let geometry = meta.block_count as u64 * (meta.embedding_length as u64).pow(2);
    let active = meta.active_bytes_per_layer();
    Some(DrafterSize {
        size: size_counting_experts(geometry, meta.stored_bytes_per_layer(), active),
        reads: active.map_or(u64::MAX, |a| (a * meta.block_count as f64) as u64),
    })
}

/// `geometry` (layers × width²) scaled by what the model holds over what a
/// token reads — 1 for a dense model, so a dense model's size is unchanged.
///
/// Layers × width² leaves the feed-forward out, which is harmless between dense
/// siblings and wrong for a mixture of experts: it sized Qwen3-30B-A3B (48 ×
/// 2048²) at 201 M, below Llama-3.2-3B, so no Qwen3 sibling was ever within a
/// quarter of it and every split of it guessed with n-grams alone (10-13: 9.8%
/// of rounds hit; 468 ms a token over a 222 ms link). Scaled by its experts it
/// is 1.7 G (Q2_K, 8.5× what a token reads) to 1.9 G (Q4_K_M, 9.6×), and
/// Qwen3-1.7B (117 M) drafts for it. What a check of the target
/// COSTS is not this figure, and on one machine drafting a model that reads only
/// ~3B a token can gain nothing (a 0.8B drafter on Qwen3.6-35B-A3B decoded 3-12%
/// slower on one RTX 3090, hackmd.io/@thc1006/SJly6IE6Wx) — but this drafter
/// only ever runs for a SPLIT, whose check pays the trip across machines, and
/// the γ controller measures that and can choose zero guesses
/// (`dsd_controller::best_gamma_for_check`).
fn size_counting_experts(geometry: u64, stored: Option<f64>, active: Option<f64>) -> u64 {
    match (stored, active) {
        (Some(s), Some(a)) if a > 0.0 && s > a => (geometry as f64 * (s / a)) as u64,
        _ => geometry,
    }
}

/// The largest a SMALL drafter may be, as a fraction of its target: half
/// (2026-10-24). Leviathan et al. 2023 used drafters ~1/10-1/20 of the target
/// because on one machine a guess costs a fair part of a check; this drafter
/// only ever guesses for a SPLIT, whose check pays the round trip between
/// machines, so a guess that is right more often is worth more than one that
/// is cheap. On the real TH↔AU link (eight arms alternating, one binary)
/// Qwen2.5-Coder-3B Q4_K_M — 151 M against Qwen2.5-Coder-7B's 360 M, past the
/// quarter this rule was before — flowed a chat reply at 18.1 tok/s against the
/// 1.5B Q8_0's 16.0, missing 3 times a reply against 11; on a code edit, where
/// copied runs leave neither anything to miss, it was 4% slower (63.0 against
/// 65.4). The γ controller and the tree's row pricing still size the guessing
/// from the measured cost of each guess.
const DRAFTER_MAX_FRACTION: u64 = 2;

/// A drafter reading more than this a guess is held to [`LARGE_DRAFTER_MAX_FRACTION`]
/// of its target: the half was measured for a drafter about this size (the 3B
/// above reads under 2 GB), and a drafter is fetched only up to it
/// ([`MOST_DRAFTER_BYTES_TO_FETCH`]). A larger one — only ever one the owner
/// holds, a 7B for a 14B — costs several times as much a guess, which a flow
/// already spends most of its time on (the 3B's calls filled 65% of the reply).
const SMALL_DRAFTER_READS: u64 = MOST_DRAFTER_BYTES_TO_FETCH;

/// The largest a drafter past [`SMALL_DRAFTER_READS`] may be: a quarter, the
/// rule for every drafter before 2026-10-24.
const LARGE_DRAFTER_MAX_FRACTION: u64 = 4;

/// [`DRAFTER_MAX_FRACTION`], or `SWARMLLM_DRAFTER_MAX_FRACTION=<n>` (≥ 1): the
/// A/B of the rule — a small drafter up to 1/n of its target (4 is the rule
/// before).
fn drafter_max_fraction() -> u64 {
    static FRACTION: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FRACTION.get_or_init(|| {
        std::env::var("SWARMLLM_DRAFTER_MAX_FRACTION")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|n: &u64| *n >= 1)
            .unwrap_or(DRAFTER_MAX_FRACTION)
    })
}

/// The fraction of its target a small drafter may be on THIS node:
/// [`drafter_max_fraction`] where a graphics card is in play here
/// (`ModelProcessPool::card_in_play`) — the half was measured with the drafter
/// on the card — else [`LARGE_DRAFTER_MAX_FRACTION`]. On the processor (rig,
/// both halves and the drafter there, 5 ms apart, 2026-10-24) the coder-3B
/// guessed no better than the 1.5B (kept 0.73 against 0.74 of its guesses) at
/// 73 ms a guess against 65, and a chain on a long link spends its round
/// guessing there, so the quarter stays.
fn small_drafter_fraction(state: &SharedState) -> u64 {
    if state.model_process_pool.card_in_play() {
        drafter_max_fraction()
    } else {
        LARGE_DRAFTER_MAX_FRACTION
    }
}

/// May a drafter of `drafter`'s size guess for a target of `target_size`: up
/// to `1 / small_fraction` of it when it reads at most [`SMALL_DRAFTER_READS`]
/// a guess, else up to [`LARGE_DRAFTER_MAX_FRACTION`] (or the small fraction,
/// were that the tighter). A drafter whose header gives no reads (`u64::MAX`)
/// is a large one.
fn within_reach(drafter: &DrafterSize, target_size: u64, small_fraction: u64) -> bool {
    let fraction = if drafter.reads <= SMALL_DRAFTER_READS {
        small_fraction
    } else {
        LARGE_DRAFTER_MAX_FRACTION.max(small_fraction)
    };
    drafter.size.saturating_mul(fraction) <= target_size
}

/// What a drafter will be asked to do — REQUIRED wherever one is chosen
/// ([`engine_drafter_for`]), so no path is handed a drafter it cannot use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DrafterUse {
    /// Guess chains, trees and flows, and take a refused guess back by cutting
    /// its cache: no recurrent state.
    Anywhere,
    /// Guess for a RECURRENT target: in a tree that flows
    /// (`docs/plans/recurrent_flow.md` stage 4), and in rounds of one chain
    /// where none can (`dsd_flow::SmallModelGuesses`), never in tree rounds or
    /// the chain stream. A drafter with recurrent state may serve it — taken
    /// back only to a start in either (`SplitModel::grow_flow`, stage 3 (b);
    /// `SplitModel::draft_chain`) — and any other must read a tree
    /// (`ModelArch::reads_draft_trees`), or it would fail its first flow. The
    /// planner's room and the download pass's fetch ask it too, through
    /// [`DrafterUse::for_target`].
    ForARecurrentTarget,
}

impl DrafterUse {
    /// What a drafter for `target` will be asked to do — the ONE answer the
    /// reply ([`engine_drafter_for`] in `dsd.rs`), the planner's room
    /// ([`drafter_to_leave_room_for`]), the download pass
    /// ([`drafter_to_acquire`]) and the record that a split wanted one
    /// ([`note_split_wanting_a_drafter`]) all read: `None` where no drafter
    /// will guess for it at all — a recurrent target while its flow is off
    /// (`dsd_flow::recurrent_flow_on`). Until stage 5 the three beside the
    /// reply kept [`DrafterUse::Anywhere`], which no drafter of a recurrent
    /// target's family passes, so a Qwen 3.5 split left its 0.8B no room and
    /// no node fetched one: the flow's 1.86x (prose) and 3.4x (code) on the
    /// real link (`docs/plans/recurrent_flow.md` § "Stage 5 as measured")
    /// reached only a node that held the drafter already.
    pub(crate) fn for_target(state: &SharedState, target: &ModelId) -> Option<Self> {
        Self::for_target_given(
            super::dsd_flow::flows_with_the_walk(state, target),
            super::dsd_flow::recurrent_flow_on(),
        )
    }

    /// [`Self::for_target`] given whether the target is recurrent and the
    /// flow is on.
    fn for_target_given(recurrent: bool, flow_on: bool) -> Option<Self> {
        match (recurrent, flow_on) {
            (false, _) => Some(Self::Anywhere),
            (true, true) => Some(Self::ForARecurrentTarget),
            (true, false) => None,
        }
    }
}

/// Can a drafter of `arch` be used as `using` asks ([`DrafterUse`])?
fn usable_for(arch: &crate::inference::model_arch::ModelArch, using: DrafterUse) -> bool {
    match using {
        DrafterUse::Anywhere => !arch.keeps_state_beside_its_caches(),
        DrafterUse::ForARecurrentTarget => arch.is_hybrid_ssm() || arch.reads_draft_trees(),
    }
}

/// `model` as a drafter for `target`, if it can be one for `using`: held
/// WHOLE here and [`could_draft`].
fn spec_for(
    state: &SharedState,
    target: &ModelId,
    drafter: ModelId,
    using: DrafterUse,
    words: Words,
) -> Option<DrafterSpec> {
    if !state.holds_whole_here(&drafter) {
        return None;
    }
    could_draft(state, target, drafter, using, words)
}

/// The release lines ([`release_line`]) a drafter of another vocabulary is
/// taken from (#752): general small models with a large vocabulary, which
/// spell nearly every word another writes. Measured as guessers for eight
/// families' own replies → `docs/invariants/inference.md` § "A small model
/// guesses for one of another vocabulary".
const GUESS_FOR_ANY_FAMILY: &[&str] = &["llama-3.2-instruct", "qwen2.5-instruct"];

/// May `drafter` guess for a target whose words are matched as `words` says:
/// any model of the target's own vocabulary, else only a line known to guess
/// for other families ([`GUESS_FOR_ANY_FAMILY`]).
fn may_guess_as(drafter: &ModelId, words: Words) -> bool {
    words == Words::Shared || GUESS_FOR_ANY_FAMILY.contains(&release_line(drafter).as_str())
}

/// The first `pick` among drafters of the target's own vocabulary, else among
/// those of another (#752): a model of the family agrees with it more often
/// than one its size from outside.
fn own_words_first<T>(pick: impl FnMut(Words) -> Option<T>) -> Option<T> {
    [Words::Shared, Words::Spelled].into_iter().find_map(pick)
}

/// [`spec_for`] without asking that the model be held: what its header says —
/// not the target, the target's vocabulary as `words` asks (the same, or one
/// that spells enough of its words alike), and no recurrent state (a guess
/// that is refused must be taken back) unless it will only grow a flow
/// ([`DrafterUse`]). The download pass asks it of a model it may fetch
/// ([`drafter_to_acquire`]).
fn could_draft(
    state: &SharedState,
    target: &ModelId,
    drafter: ModelId,
    using: DrafterUse,
    words: Words,
) -> Option<DrafterSpec> {
    if drafter == *target || (words == Words::Spelled && !spelled_drafter_on()) {
        return None;
    }
    let (layers, arch) = {
        let meta = state.gguf_meta_for(&drafter)?;
        (
            meta.block_count as u32,
            crate::inference::model_arch::ModelArch::from_gguf_arch(&meta.architecture),
        )
    };
    if !usable_for(&arch, using) {
        return None;
    }
    let reads = drafter_vocabulary(state, target, &drafter, words)?;
    Some(DrafterSpec {
        model_id: drafter,
        layer_range: (0, layers),
        reads,
        words,
        guesses_for: target.clone(),
        recurrent: arch.is_hybrid_ssm(),
    })
}

/// The model this node drafts with for `target`: `inference.draft_model` when
/// set, else the LARGEST model held whole here that can draft for it
/// ([`spec_for`]) and is [`within_reach`] of its size ([`size_proxy`]) — the
/// best guesser that is still cheap, since across a network the round trip,
/// not the guessing, is what a round mostly costs. Either way only one this
/// node's memory would load ([`admitted`]) for a reply of `conversation`
/// positions (`model_worker::drafter_cache_positions`, the charge its load
/// will take) beside the `here` the plan gives this node — and of those, one
/// that would guess on a card before a larger one in system memory
/// ([`largest_that_can_draft`]). `None` when there is
/// none: speculation across computers then drafts with llama.cpp where that is
/// configured, or not at all.
pub(crate) fn engine_drafter_for(
    state: &SharedState,
    target: &ModelId,
    conversation: u64,
    here: &TargetHere<'_>,
    using: DrafterUse,
) -> Option<DrafterSpec> {
    chosen(state, target, using, |s| {
        admitted(state, target, s, conversation, here)
    })
}

/// Would `spec` guess on a card — where [`engine_drafter_for`] weighed it
/// ([`admitted`]): the one place a tree flows (`dsd_tree::trees_wanted`). Asked
/// before a recurrent target's prompt pass (`dsd_flow::recurrent_flow_may_start`),
/// where the drafter is not loaded yet; admission off reads as yes, as the
/// choice took it.
pub(crate) fn guesses_on_a_card(
    state: &SharedState,
    spec: &DrafterSpec,
    conversation: u64,
    here: &TargetHere<'_>,
) -> bool {
    matches!(
        admitted(state, &spec.guesses_for, spec, conversation, here),
        Some(DrafterPlace::Card | DrafterPlace::Unasked)
    )
}

/// The target's layers a plan gives this node — `ranges` — and whose work they
/// are (`pipeline::worker_requester`): what is loaded here before the drafter
/// is, and so what it must fit beside ([`admitted`]).
pub(crate) struct TargetHere<'a> {
    pub ranges: &'a [(u32, u32)],
    pub requester: Requester,
}

/// Load the small model a split of `target` led from here will guess with,
/// while the owner still types the question (#516 warms the split's own layers
/// the same way): asked for by `prompt_admission::warm_the_route_ahead` once
/// this node's layers of `segments`, its plan, were asked for, so their charge
/// stands in the room this one is weighed for. The reply's own choice
/// ([`engine_drafter_for`]) for a question of one word and a whole reply, and
/// its own load as a guest; a longer question chooses again, as always. Until
/// it is loaded a reply goes a token a round trip.
pub(super) async fn load_the_helper_ahead(
    state: &SharedState,
    target: &ModelId,
    segments: &[crate::types::PipelineSegment],
) {
    let inference = state.cfg().inference.clone();
    if !loads_the_helper_ahead()
        || !inference.speculative_decoding
        || !inference.decentralized_spec_decoding
    {
        return;
    }
    let Some(using) = DrafterUse::for_target(state, target) else {
        return;
    };
    let me = state.identity.node_id();
    let ranges: Vec<(u32, u32)> = segments
        .iter()
        .filter(|s| s.node_id == *me)
        .map(|s| s.layer_range)
        .collect();
    let here = TargetHere {
        ranges: &ranges,
        requester: Requester::Owner,
    };
    let conversation = crate::inference::model_worker::drafter_cache_positions(1, None);
    let Some(spec) = engine_drafter_for(state, target, conversation, &here, using) else {
        return;
    };
    if using == DrafterUse::ForARecurrentTarget
        && !super::dsd_flow::recurrent_rounds_on()
        && !super::dsd_flow::flows_from_this_processor(state, segments, inference.pipeline_chaining)
        && !guesses_on_a_card(state, &spec, conversation, &here)
    {
        return;
    }
    state
        .model_process_pool
        .load_a_helper_ahead(&spec.model_id, spec.layer_range, target, conversation)
        .await;
}

/// The drafter [`engine_drafter_for`] would choose for `target` were there room
/// for it — what the planner leaves room for beside this node's layers of
/// `target` (`scheduler`, #275), so the request then finds it admitted.
pub(crate) fn drafter_to_leave_room_for(
    state: &SharedState,
    target: &ModelId,
) -> Option<DrafterSpec> {
    let using = DrafterUse::for_target(state, target)?;
    chosen(state, target, using, |_| Some(place_unweighed(state)))
}

/// Where a drafter whose room nobody weighed would guess: on the processor of
/// a computer with no card in play, which chooses by it
/// ([`largest_that_can_draft`]); else not known.
fn place_unweighed(state: &SharedState) -> DrafterPlace {
    if state.model_process_pool.card_in_play() || !guesses_for_a_processor() {
        DrafterPlace::Unasked
    } else {
        DrafterPlace::SystemMemory
    }
}

/// How long a split wants a drafter after it last ran
/// ([`note_split_wanting_a_drafter`]): the download pass fetches it meanwhile and
/// prune keeps it. A week — a model split now and then still finds it held.
pub(crate) const DRAFTER_WANTED_FOR: std::time::Duration =
    std::time::Duration::from_secs(7 * 24 * 60 * 60);

/// A split of `target` driven from here is about to guess, with the drafter
/// `drafter_found` says it found or with nothing. Either way it is recorded for
/// the download pass (`ModelMgmt::drafters_wanted`), which acts on the answer
/// [`drafter_to_acquire`] gives: with nothing held — no model here can draft
/// for it — the one to fetch, and the pass is woken now (a split with no
/// drafter checks one token a round trip where one with a drafter keeps 3-6,
/// `docs/plans/large_model_splits.md`); with one held — found, or held but with
/// no room this time (memory, not a missing model) — prune keeps it while
/// splits keep using it, and a larger one is fetched beside it where the swarm
/// has one (#331) on the pass's own rounds. Recorded only on a miss before
/// 2026-10-24, so a node holding a small model for any other reason — the
/// owner's, or one it serves — guessed with it for good. Nothing where the
/// owner named the drafter (`inference.draft_model`).
pub(crate) fn note_split_wanting_a_drafter(
    state: &SharedState,
    target: &ModelId,
    drafter_found: bool,
) {
    // Nothing where the owner named the drafter, nor where no drafter would
    // guess for this target (a recurrent one with its flow off,
    // [`DrafterUse::for_target`]): prune would keep, and the pass fetch, a
    // model no reply could use.
    if state.cfg().inference.draft_model.is_some()
        || DrafterUse::for_target(state, target).is_none()
    {
        return;
    }
    let now = std::time::Instant::now();
    let before = state.models.drafters_wanted.insert(target.clone(), now);
    if drafter_found || drafter_to_leave_room_for(state, target).is_some() {
        return;
    }
    if before.is_none_or(|at| now.duration_since(at) > NOTE_AGAIN_AFTER) {
        tracing::info!(
            target_model = %target,
            "DIAG: a split of this model ran with no model here to guess ahead for it — \
             the download pass looks for one"
        );
        state.models.auto_manage_notify.notify_one();
    }
}

/// How often a split without a drafter wakes the download pass again.
const NOTE_AGAIN_AFTER: std::time::Duration = std::time::Duration::from_secs(60 * 60);

/// Candidates whose header the download pass learns for one target in a pass —
/// a few MB each.
pub(crate) const MOST_DRAFTER_HEADERS_A_PASS: usize = 2;

/// The most a drafter fetched on its own may take on disk: a small thing (a
/// 3B at Q4, a 1.5B at Q8). A design for split speed may need a user to hold
/// a 0.5B model, never a large one (`memory/feedback_no_full_model_copies.md`,
/// user 2026-09-28) — and half a 70B target would be a 35B. A drafter
/// the owner holds already is chosen at any size.
pub(crate) const MOST_DRAFTER_BYTES_TO_FETCH: u64 = 2 * 1024 * 1024 * 1024;

/// What the download pass does so a split of `target` can guess
/// ([`drafter_to_acquire`]): keep the drafter held here, if there is one, and
/// take the next step.
///
/// A replacement is fetched BESIDE the drafter it replaces (#331), as a
/// rolling update starts the new copy before it stops the old one
/// (`maxUnavailable: 0`): the held one is kept on EVERY answer — while the
/// better one's headers are learned and while its parts arrive — and is let go
/// only once the better one is held whole and [`chosen`], when it becomes
/// `held` itself. Before 2026-10-24 the answer was one of `Held`, `Fetch`,
/// `LearnHeaders`, so there was no answer that kept one model and fetched
/// another, and a node that had fetched the 1.5B under 0.3.248's quarter rule
/// kept guessing with it after 0.3.249 allowed the 3B (18.1 against 16.0 tok/s
/// on the real link).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DrafterToAcquire {
    /// The drafter [`chosen`] picks among the models held whole here — prune
    /// keeps it whatever `next` is.
    pub held: Option<ModelId>,
    pub next: DrafterStep,
}

/// The download pass's next step towards a drafter for a target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DrafterStep {
    /// Fetch this model's parts: the drafter [`chosen`] would pick were it
    /// held — larger than [`DrafterToAcquire::held`], where one is.
    Fetch(ModelId),
    /// Learn these candidates' headers first — the vocabulary and the size are
    /// read from them.
    LearnHeaders(Vec<ModelId>),
    /// Nothing to fetch: no model the swarm knows could draft for it, or none
    /// better than the one held.
    Nothing,
}

impl DrafterToAcquire {
    /// The model to fetch now, if any.
    pub(crate) fn fetching(&self) -> Option<&ModelId> {
        match &self.next {
            DrafterStep::Fetch(model) => Some(model),
            _ => None,
        }
    }

    /// The headers to learn before the choice can be made.
    pub(crate) fn headers_to_learn(&self) -> &[ModelId] {
        match &self.next {
            DrafterStep::LearnHeaders(models) => models,
            _ => &[],
        }
    }

    /// Does this answer keep `model` here: the drafter held, or the one being
    /// fetched. The one answer prune and the download pass ask.
    pub(crate) fn keeps(&self, model: &ModelId) -> bool {
        self.held.as_ref() == Some(model) || self.fetching() == Some(model)
    }
}

/// The drafter `target` has here, and the model to fetch so it has the best
/// one: of the models the swarm knows that this node does not hold whole, the
/// one [`chosen`] would pick were it held — the largest that can draft for it,
/// [`within_reach`] of its size ([`largest_that_can_draft`]), and LARGER (by
/// [`size_proxy`]) than the one held, where one is — among those `may_fetch`
/// accepts (the download pass's own gates: trust, refusals, the canonical
/// upload, an uncensored model nobody chose). Larger, not merely cheaper: of
/// two copies of one model the cheaper reads fewer bytes a guess, which a flow
/// turned into waiting (Q8_0 against fp16, 2026-10-23), so a copy is never
/// worth a fetch. Only once every likely candidate's header is here, so a later
/// header cannot turn up a better one after the parts were fetched: a likely
/// candidate is a model of the target's family (the manifest's architecture —
/// the vocabulary check on the header is the final word) no larger on disk
/// than the target or [`MOST_DRAFTER_BYTES_TO_FETCH`].
/// Their headers are named for learning first, [`MOST_DRAFTER_HEADERS_A_PASS`]
/// at a time, largest first. Nothing to fetch where the owner named the
/// drafter: [`chosen`] drafts with that one or with none.
pub(crate) fn drafter_to_acquire(
    state: &SharedState,
    target: &ModelId,
    may_fetch: impl Fn(&crate::types::ModelManifest) -> bool,
) -> DrafterToAcquire {
    let held = drafter_to_leave_room_for(state, target);
    let next = match DrafterUse::for_target(state, target) {
        Some(using) if state.cfg().inference.draft_model.is_none() => {
            let place = place_unweighed(state);
            next_step_by_words(held.as_ref().map(|h| h.words), place, |words| {
                let to_beat = held.as_ref().filter(|h| h.words == words);
                let to_beat = to_beat.map(|h| &h.model_id);
                next_drafter_step(state, target, to_beat, using, words, place, &may_fetch)
            })
        }
        _ => DrafterStep::Nothing,
    };
    let held = held.map(|spec| spec.model_id);
    DrafterToAcquire { held, next }
}

/// The step towards a drafter of the target's own vocabulary, else towards one
/// matched by spelling — only while none is held of either kind: a drafter from
/// outside the family is a stand-in, never worth fetching a larger one of. One
/// that guesses on the processor is worth a quicker one
/// ([`HeldDrafter::beaten_by`]).
fn next_step_by_words(
    held: Option<Words>,
    place: DrafterPlace,
    step: impl Fn(Words) -> DrafterStep,
) -> DrafterStep {
    let from_outside = match held {
        None => true,
        Some(words) => words == Words::Spelled && place == DrafterPlace::SystemMemory,
    };
    match step(Words::Shared) {
        DrafterStep::Nothing if from_outside => step(Words::Spelled),
        own => own,
    }
}

/// [`drafter_to_acquire`]'s step: the candidates, then [`acquisition_among`]
/// with the held drafter's size to beat — each asked whether it could draft
/// as `using` says ([`DrafterUse::for_target`]).
fn next_drafter_step(
    state: &SharedState,
    target: &ModelId,
    held: Option<&ModelId>,
    using: DrafterUse,
    words: Words,
    place: DrafterPlace,
    may_fetch: impl Fn(&crate::types::ModelManifest) -> bool,
) -> DrafterStep {
    let target_line = release_line(target);
    let to_beat = match held {
        None => None,
        Some(held) => match size_proxy(state, held) {
            Some(size) => Some(HeldDrafter {
                size: size.size,
                reads: size.reads,
                line: line_rank(held, &target_line),
            }),
            // Chosen, so sized a moment ago: a header gone since cannot be
            // compared with — keep it, fetch nothing.
            None => return DrafterStep::Nothing,
        },
    };
    let Some(likely) = likely_drafters(state, target, words, may_fetch) else {
        return DrafterStep::Nothing;
    };
    acquisition_among(
        place,
        likely,
        |m| state.gguf_meta_for(m).is_some(),
        || size_proxy(state, target).map(|s| s.size),
        &target_line,
        small_drafter_fraction(state),
        to_beat,
        |m| size_proxy(state, m),
        |m| could_draft(state, target, m, using, words),
    )
}

/// The models the swarm knows that might draft for `target` and that this node
/// may fetch: of the target's family (the manifest's architecture — the
/// vocabulary check on the header is the final word) or, matched by spelling,
/// of a line that guesses for any ([`may_guess_as`]), no larger on disk than
/// the target or [`MOST_DRAFTER_BYTES_TO_FETCH`], not held whole here, and
/// accepted by `may_fetch` — largest on disk first. `None` with no manifest
/// for the target.
fn likely_drafters(
    state: &SharedState,
    target: &ModelId,
    words: Words,
    may_fetch: impl Fn(&crate::types::ModelManifest) -> bool,
) -> Option<Vec<ModelId>> {
    let registry = &state.model_registry;
    let target_manifest = registry.get_manifest(target)?;
    let family = std::mem::discriminant(&target_manifest.architecture);
    let mut likely: Vec<crate::types::ModelManifest> = registry
        .models()
        .into_iter()
        .filter(|m| {
            m.id != *target
                && match words {
                    Words::Shared => std::mem::discriminant(&m.architecture) == family,
                    Words::Spelled => spelled_drafter_on() && may_guess_as(&m.id, words),
                }
                && m.total_size_bytes <= target_manifest.total_size_bytes
                && m.total_size_bytes <= MOST_DRAFTER_BYTES_TO_FETCH
                && !state.holds_whole_here(&m.id)
                && may_fetch(m)
        })
        .collect();
    likely.sort_by(|a, b| {
        b.total_size_bytes
            .cmp(&a.total_size_bytes)
            .then_with(|| a.id.0.cmp(&b.id.0))
    });
    Some(likely.into_iter().map(|m| m.id).collect())
}

/// The drafter held here, as a fetch must beat it.
#[derive(Clone, Copy, Debug)]
struct HeldDrafter {
    /// Its [`size_proxy`].
    size: u64,
    /// What it reads a guess ([`DrafterSize::reads`]).
    reads: u64,
    /// How its release line ranks for this target ([`line_rank`]).
    line: LineRank,
}

impl HeldDrafter {
    /// Is a drafter of `size` whose line ranks `line` worth fetching beside
    /// this one: LARGER, or the same size with a line that ranks first
    /// ([`line_rank`]) — a different model, agreeing with the target more often,
    /// never another copy of this one (a copy's line ranks the same). On the
    /// processor: one that reads at most half as much a guess, which the choice
    /// then takes ([`largest_that_can_draft`]); less is not worth a download.
    fn beaten_by(&self, by: DrafterSize, line: LineRank, place: DrafterPlace) -> bool {
        match place {
            DrafterPlace::SystemMemory => by.reads.saturating_mul(2) <= self.reads,
            DrafterPlace::Card | DrafterPlace::Unasked => {
                by.size > self.size || (by.size == self.size && line < self.line)
            }
        }
    }
}

/// [`drafter_to_acquire`]'s decision over the `likely` candidates, largest on
/// disk first: their missing headers first ([`MOST_DRAFTER_HEADERS_A_PASS`] of
/// them), then the largest that can draft ([`largest_that_can_draft`], a
/// small one up to `1 / small_fraction`) against the target's size, which
/// needs only the target's own header — of those that beat `to_beat`, the
/// drafter held here ([`HeldDrafter::beaten_by`]).
/// `place`: where it would guess once held ([`place_unweighed`]).
#[allow(clippy::too_many_arguments)]
fn acquisition_among(
    place: DrafterPlace,
    likely: Vec<ModelId>,
    has_header: impl Fn(&ModelId) -> bool,
    target_size: impl FnOnce() -> Option<u64>,
    target_line: &str,
    small_fraction: u64,
    to_beat: Option<HeldDrafter>,
    size: impl Fn(&ModelId) -> Option<DrafterSize>,
    mut can_draft: impl FnMut(ModelId) -> Option<DrafterSpec>,
) -> DrafterStep {
    let headerless: Vec<ModelId> = likely
        .iter()
        .filter(|m| !has_header(m))
        .take(MOST_DRAFTER_HEADERS_A_PASS)
        .cloned()
        .collect();
    if !headerless.is_empty() {
        return DrafterStep::LearnHeaders(headerless);
    }
    let Some(target_size) = target_size() else {
        return DrafterStep::Nothing;
    };
    let sized: Vec<(DrafterSize, ModelId)> = likely
        .into_iter()
        .filter_map(|m| size(&m).map(|s| (s, m)))
        .filter(|(s, m)| {
            to_beat.is_none_or(|held| held.beaten_by(*s, line_rank(m, target_line), place))
        })
        .collect();
    // A drafter not yet held has no place to be weighed: whether it fits the
    // card is asked once it is here (`chosen`).
    let unplaced = |m| can_draft(m).map(|spec| (spec, place));
    match largest_that_can_draft(target_line, target_size, small_fraction, sized, unplaced) {
        Some(spec) => DrafterStep::Fetch(spec.model_id),
        None => DrafterStep::Nothing,
    }
}

/// The one choice behind both: the named drafter, else the largest that can
/// draft, of those `keep` places — on a card before anywhere else
/// ([`largest_that_can_draft`]).
fn chosen(
    state: &SharedState,
    target: &ModelId,
    using: DrafterUse,
    keep: impl Fn(&DrafterSpec) -> Option<DrafterPlace>,
) -> Option<DrafterSpec> {
    if let Some(named) = state.cfg().inference.draft_model.clone() {
        return own_words_first(|words| {
            spec_for(state, target, ModelId(named.clone()), using, words)
        })
        .filter(|s| keep(s).is_some());
    }
    let target_size = size_proxy(state, target)?.size;
    let sized = held_whole_sized(state);
    own_words_first(|words| {
        largest_that_can_draft(
            &release_line(target),
            target_size,
            small_drafter_fraction(state),
            of_lines_that_may_guess(&sized, words),
            |m| {
                let spec = spec_for(state, target, m, using, words)?;
                keep(&spec).map(|place| (spec, place))
            },
        )
    })
}

/// The models of `sized` that [`may_guess_as`] `words`.
fn of_lines_that_may_guess(
    sized: &[(DrafterSize, ModelId)],
    words: Words,
) -> Vec<(DrafterSize, ModelId)> {
    sized
        .iter()
        .filter(|(_, m)| may_guess_as(m, words))
        .cloned()
        .collect()
}

/// Every model held whole here by the registry's record, with what choosing a
/// drafter weighs of it ([`size_proxy`]), in name order; its files are looked at
/// once it is chosen ([`spec_for`]).
///
/// What is on the DISK, not what is registered to run (`split_models`). A model
/// is registered as its last part lands and only where the graphics budget has
/// room for it then (`auto_manage::scan`), so by that code a drafter fetched
/// while its split's own layers fill the card is never registered; not seen in
/// a log. An unload took one off the list as well, and that was seen: with the
/// 1.7B unloaded, a 30B split of [0..5) here had 4 GB of the card free and ran
/// without a drafter (2026-12-23, `~/swarmllm-gate/n1224/moe30b.out`,
/// FUTURE_WORK #717). Prior art: `ollama list` names what is saved on the
/// machine, `ollama ps` what is loaded; two questions, two answers.
fn held_whole_sized(state: &SharedState) -> Vec<(DrafterSize, ModelId)> {
    state
        .model_registry
        .models_held_whole_by(state.identity.node_id())
        .into_iter()
        .filter_map(|m| size_proxy(state, &m).map(|size| (size, m)))
        .collect()
}

/// The small model a WHOLE model run in this node's worker guesses with, in
/// that worker (#541, `model_worker::SiblingGuesses`) — the one answer, a
/// REQUIRED argument of `ModelProcessPool::generate`: [`sibling_held_for`].
/// `None` for a recurrent target — its family guesses with its own head
/// (#425) and block drafter (#428), and a chain of guesses into recurrent
/// state is taken back only by replay — and where
/// `SWARMLLM_SIBLING_DRAFTER=0`.
///
/// Where the processor serves the reply (`ModelProcessPool::serves_on_cpu`,
/// for `requester`) or a card worker reports room for one
/// (`ModelProcessPool::card_room_for_a_sibling`: on its card, #541 (a), or in
/// the machine's memory beside a card/processor split, #541 (i)) and the
/// owner named no drafter, the target is recorded for the download pass
/// ([`note_whole_wanting_a_sibling`]) — found or not, so prune keeps the one
/// it guesses with and a better one may be fetched ([`sibling_to_acquire`]).
///
/// Prior art: llama.cpp's server loads its `--model-draft` into the target's
/// process; vLLM runs a draft model in the target's worker; Leviathan et al.
/// 2023 drafted with models ~1/10-1/20 of the target.
pub(crate) fn beside_a_whole_model(
    state: &SharedState,
    target: &ModelId,
    requester: Requester,
) -> Option<crate::inference::worker_ipc::SiblingDrafterAsk> {
    if !sibling_drafter_on() || DrafterUse::for_target(state, target)? != DrafterUse::Anywhere {
        return None;
    }
    let spec = sibling_held_for(state, target);
    let pool = &state.model_process_pool;
    if state.cfg().inference.draft_model.is_none()
        && (pool.serves_on_cpu(target, requester) || pool.card_room_for_a_sibling(target).is_some())
    {
        note_whole_wanting_a_sibling(state, target, spec.is_some());
    }
    spec.map(asked_as_a_sibling)
}

fn asked_as_a_sibling(spec: DrafterSpec) -> crate::inference::worker_ipc::SiblingDrafterAsk {
    crate::inference::worker_ipc::SiblingDrafterAsk {
        spelled_for: spec.spelled_for(),
        model_id: spec.model_id,
        reads: spec.reads,
    }
}

/// [`beside_a_whole_model`]'s answer while the owner still types the question
/// (`DaemonMsg::LoadRange`): the same model, and nothing recorded for the
/// download pass, since no reply has wanted one yet.
pub(crate) fn sibling_to_load_ahead(
    state: &SharedState,
    target: &ModelId,
) -> Option<crate::inference::worker_ipc::SiblingDrafterAsk> {
    let wanted = loads_the_helper_ahead()
        && sibling_drafter_on()
        && DrafterUse::for_target(state, target)? == DrafterUse::Anywhere;
    wanted
        .then(|| sibling_held_for(state, target))
        .flatten()
        .map(asked_as_a_sibling)
}

/// `SWARMLLM_HELPER_PRELOAD=0` leaves the small model that guesses to load at
/// the reply, while the owner's typing still loads the model itself — the
/// control arm for the measurement. Read once.
fn loads_the_helper_ahead() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_HELPER_PRELOAD").map_or(true, |v| v.trim() != "0"))
}

/// The sibling a whole `target` guesses with here: the named drafter
/// (`inference.draft_model`), else a model held whole here of the target's
/// vocabulary chosen by what its guess reads against a step of the target
/// ([`sibling_beside`]).
fn sibling_held_for(state: &SharedState, target: &ModelId) -> Option<DrafterSpec> {
    match state.cfg().inference.draft_model.clone() {
        Some(named) => own_words_first(|words| {
            let named = ModelId(named.clone());
            spec_for(state, target, named, DrafterUse::Anywhere, words)
        }),
        None => {
            let fits = sibling_fits_beside(state, target, false);
            let target_reads = size_proxy(state, target)?.reads;
            let sized = held_whole_sized(state);
            own_words_first(|words| {
                sibling_beside(
                    &release_line(target),
                    target_reads,
                    of_lines_that_may_guess(&sized, words),
                    |m| {
                        fits(&m)
                            .then(|| spec_for(state, target, m, DrafterUse::Anywhere, words))
                            .flatten()
                    },
                )
            })
        }
    }
}

/// Would a sibling fit beside `target` where it runs here? Beside a card
/// worker, only one whose weights and cache fit the room that worker reported
/// ([`ModelProcessPool::card_room_for_a_sibling`]) — on the card for a model
/// whole there (#541 (a)), in the machine's memory for one split between the
/// card and the processor, priced as the processor keeps its cache (#541 (i))
/// — else a larger sibling chosen there would shut out a smaller one that
/// fits, and the pass would fetch a copy the worker refuses. Elsewhere any: the
/// processor's worker charges what it holds (#541 (e)). `for_the_fetch`: the download
/// pass's question, which reads a card worker's "none" and a gone worker as no
/// room ([`ModelProcessPool::room_a_fetched_sibling_must_fit`]); the reply's
/// choice reads them as a processor target's "any".
///
/// [`ModelProcessPool::card_room_for_a_sibling`]: crate::inference::process_pool::ModelProcessPool::card_room_for_a_sibling
/// [`ModelProcessPool::room_a_fetched_sibling_must_fit`]: crate::inference::process_pool::ModelProcessPool::room_a_fetched_sibling_must_fit
fn sibling_fits_beside<'a>(
    state: &'a SharedState,
    target: &ModelId,
    for_the_fetch: bool,
) -> impl Fn(&ModelId) -> bool + 'a {
    let pool = &state.model_process_pool;
    let room = if for_the_fetch {
        pool.room_a_fetched_sibling_must_fit(target)
    } else {
        pool.card_room_for_a_sibling(target)
    };
    let on_the_processor = pool.sibling_sits_on_the_processor(target);
    move |m| {
        fits_the_room(room, || {
            state.model_process_pool.sibling_bytes(
                m,
                crate::inference::split::SIBLING_MOST_POSITIONS,
                on_the_processor,
            )
        })
    }
}

/// [`sibling_fits_beside`]'s rule: with no card `room` reported, any sibling;
/// with one, a sibling whose charge (`takes`, unknown without its header) is
/// known and fits it.
fn fits_the_room(room: Option<u64>, takes: impl FnOnce() -> Option<u64>) -> bool {
    room.is_none_or(|room| takes().is_some_and(|takes| takes <= room))
}

/// A whole `target` ran on this node's processor — or on its card with room
/// for a sibling (#541 (a)) — with the sibling [`beside_a_whole_model`] found
/// or with none: recorded for the download pass
/// (`ModelMgmt::siblings_wanted`) as a split's want is
/// ([`note_split_wanting_a_drafter`]) — with none, the pass is woken now, at
/// most every [`NOTE_AGAIN_AFTER`].
fn note_whole_wanting_a_sibling(state: &SharedState, target: &ModelId, found: bool) {
    let now = std::time::Instant::now();
    let before = state.models.siblings_wanted.insert(target.clone(), now);
    if found {
        return;
    }
    if before.is_none_or(|at| now.duration_since(at) > NOTE_AGAIN_AFTER) {
        tracing::info!(
            target_model = %target,
            "DIAG: a whole model ran on this computer with no small model here to guess \
             for it — the download pass looks for one (#541)"
        );
        state.models.auto_manage_notify.notify_one();
    }
}

/// What the download pass does so a whole `target` run on this node's
/// processor, or on a card with room ([`sibling_fits_beside`]), guesses with a
/// small sibling (#541 (b)) — [`drafter_to_acquire`]'s
/// counterpart, read by the same pass and prune: `held` is the sibling
/// [`sibling_held_for`] picks, and the step fetches the model
/// [`sibling_beside`] would pick were every likely one held
/// ([`likely_drafters`]: the family, a small model only), where that is not the
/// held one — headers first. The split's rule (the largest within a quarter
/// of the target) would fetch a 3B for a 14B whose guesses cost a third of a
/// step on one processor; a split hides a guess in its round trip, a whole
/// model on one computer does not. Nothing where the owner named the drafter.
///
/// Prior art: llama.cpp's server fetches the draft model its owner names
/// (`--hf-repo-draft`, `common/arg.cpp`); none picks one on its own — here the
/// swarm's catalogue is the source, as for a split's drafter (#134).
pub(crate) fn sibling_to_acquire(
    state: &SharedState,
    target: &ModelId,
    may_fetch: impl Fn(&crate::types::ModelManifest) -> bool,
) -> DrafterToAcquire {
    let held = sibling_held_for(state, target);
    let next = if state.cfg().inference.draft_model.is_none()
        && sibling_drafter_on()
        && DrafterUse::for_target(state, target) == Some(DrafterUse::Anywhere)
    {
        let fits = sibling_fits_beside(state, target, true);
        // Where a sibling sits is priced by its own choice ([`sibling_beside`]).
        next_step_by_words(
            held.as_ref().map(|h| h.words),
            DrafterPlace::Unasked,
            |words| {
                let Some(likely) = likely_drafters(state, target, words, &may_fetch) else {
                    return DrafterStep::Nothing;
                };
                sibling_acquisition_among(
                    likely,
                    |m| state.gguf_meta_for(m).is_some(),
                    &release_line(target),
                    size_proxy(state, target).map(|s| s.reads),
                    of_lines_that_may_guess(&held_whole_sized(state), words),
                    |m| size_proxy(state, m),
                    |m, fetched| {
                        if !fits(&m) {
                            None
                        } else if fetched {
                            could_draft(state, target, m, DrafterUse::Anywhere, words)
                        } else {
                            spec_for(state, target, m, DrafterUse::Anywhere, words)
                        }
                    },
                )
            },
        )
    } else {
        DrafterStep::Nothing
    };
    let held = held.map(|spec| spec.model_id);
    DrafterToAcquire { held, next }
}

/// [`sibling_to_acquire`]'s decision: `likely`'s missing headers first
/// ([`MOST_DRAFTER_HEADERS_A_PASS`] of them), then [`sibling_beside`] over the
/// models held whole here and `likely` together — a fetch only where it picks
/// one of `likely`, and never one sized and reading as one held (another copy
/// of it, as [`HeldDrafter::beaten_by`] refuses for a split). `can_draft` is
/// told whether the model would be fetched.
fn sibling_acquisition_among(
    likely: Vec<ModelId>,
    has_header: impl Fn(&ModelId) -> bool,
    target_line: &str,
    target_reads: Option<u64>,
    held: Vec<(DrafterSize, ModelId)>,
    size: impl Fn(&ModelId) -> Option<DrafterSize>,
    mut can_draft: impl FnMut(ModelId, bool) -> Option<DrafterSpec>,
) -> DrafterStep {
    let headerless: Vec<ModelId> = likely
        .iter()
        .filter(|m| !has_header(m))
        .take(MOST_DRAFTER_HEADERS_A_PASS)
        .cloned()
        .collect();
    if !headerless.is_empty() {
        return DrafterStep::LearnHeaders(headerless);
    }
    let Some(target_reads) = target_reads else {
        return DrafterStep::Nothing;
    };
    let fetchable: std::collections::HashSet<ModelId> = likely.iter().cloned().collect();
    let held_figures: Vec<(u64, u64)> = held.iter().map(|(d, _)| (d.size, d.reads)).collect();
    let candidates: Vec<(DrafterSize, ModelId)> = held
        .into_iter()
        .chain(
            likely
                .into_iter()
                .filter_map(|m| size(&m).map(|s| (s, m)))
                .filter(|(d, _)| !held_figures.contains(&(d.size, d.reads))),
        )
        .collect();
    match sibling_beside(target_line, target_reads, candidates, |m| {
        let fetched = fetchable.contains(&m);
        can_draft(m, fetched)
    }) {
        Some(spec) if fetchable.contains(&spec.model_id) => DrafterStep::Fetch(spec.model_id),
        _ => DrafterStep::Nothing,
    }
}

/// A guess beside a whole model that reads at most this fraction of what a
/// step of the model reads is cheap: the largest such is taken. On one
/// computer a guess costs its own read of the drafter's weights while the
/// target waits — no round trip to hide it in, as a split's has. Measured on
/// this laptop's processor (Ryzen 7 5800H, release build, greedy, 96 tokens,
/// 2026-12-03, #541): Qwen2.5-14B Q4_K_M with the 0.5B Q8_0, a guess 0.076 of
/// a step, wrote 2.03x one token at a time on code and 1.72x on prose.
const CHEAP_GUESS_FRACTION: u64 = 10;

/// The most a guess beside a whole model may read, as a fraction of a step:
/// where the family has nothing reading under [`CHEAP_GUESS_FRACTION`], the
/// smallest under this is taken. The guess count charges each guess's time
/// (`best_gamma_beside_a_step`) and may choose none, so a dearer drafter loses
/// nothing where it does not pay. Measured with it (as above): Llama-3.1-8B
/// Q4_K_M with Llama-3.2-1B Q8_0, a guess 0.31 of a step and 88-90% kept,
/// wrote 1.62x on code and 1.65x on prose.
const MOST_GUESS_FRACTION: u64 = 3;

/// [`beside_a_whole_model`]'s choice among `candidates` (an unknown figure on
/// either side drafts nothing): of those whose guess reads at most
/// 1/[`CHEAP_GUESS_FRACTION`] of `target_reads`, the largest; where none does,
/// the smallest reading at most 1/[`MOST_GUESS_FRACTION`]. Ties by
/// [`line_rank`], then the fewer bytes a guess reads.
fn sibling_beside(
    target_line: &str,
    target_reads: u64,
    mut candidates: Vec<(DrafterSize, ModelId)>,
    mut can_draft: impl FnMut(ModelId) -> Option<DrafterSpec>,
) -> Option<DrafterSpec> {
    if target_reads == u64::MAX {
        return None;
    }
    let under = |reads: u64, fraction: u64| reads.saturating_mul(fraction) <= target_reads;
    candidates.retain(|(d, _)| d.reads != u64::MAX && under(d.reads, MOST_GUESS_FRACTION));
    let (mut cheap, mut dear): (Vec<_>, Vec<_>) = candidates
        .into_iter()
        .partition(|(d, _)| under(d.reads, CHEAP_GUESS_FRACTION));
    cheap.sort_by_cached_key(|(d, m)| {
        (
            std::cmp::Reverse(d.size),
            line_rank(m, target_line),
            d.reads,
            m.0.clone(),
        )
    });
    dear.sort_by_cached_key(|(d, m)| (d.reads, line_rank(m, target_line), d.size, m.0.clone()));
    cheap
        .into_iter()
        .chain(dear)
        .find_map(|(_, m)| can_draft(m))
}

/// `SWARMLLM_SIBLING_DRAFTER=0`: a whole model run here guesses without a
/// small model beside it (#541), as before — for A/B inside one binary. Read
/// once.
fn sibling_drafter_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_SIBLING_DRAFTER").map_or(true, |v| v.trim() != "0"))
}

/// Where a drafter [`admitted`] would guess — ranked before its size by
/// [`largest_that_can_draft`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DrafterPlace {
    /// On a graphics card: a guess takes milliseconds, and a split's tree may
    /// flow (`dsd_tree::trees_wanted` asks the drafter's worker).
    Card,
    /// In system memory: a guess reads its weights through the processor, and
    /// the reply waits for it. A tree flows only from few rows at a time
    /// (`dsd_flow::flow_size`).
    SystemMemory,
    /// Not asked: the planner's choice of what to leave room for, or admission
    /// off (`SWARMLLM_DRAFTER_ADMISSION=0`) — taken as found, as before.
    Unasked,
}

impl DrafterPlace {
    /// Where a worker that `fit` admits guesses; `None` where it would get none.
    fn of(fit: crate::inference::process_pool::GuestFit) -> Option<Self> {
        use crate::inference::process_pool::GuestFit;
        match fit {
            GuestFit::Refused => None,
            GuestFit::OnCard => Some(Self::Card),
            GuestFit::InSystemMemory => Some(Self::SystemMemory),
        }
    }
}

/// `SWARMLLM_DRAFTER_PLACE=size` takes the largest drafter wherever it would
/// guess ([`largest_that_can_draft`]) — the choice before a card drafter came
/// first, for an A/B inside one binary. Read once.
fn drafter_place_ranked() -> bool {
    static RANKED: OnceLock<bool> = OnceLock::new();
    *RANKED.get_or_init(|| {
        std::env::var("SWARMLLM_DRAFTER_PLACE").map_or(true, |v| v.trim() != "size")
    })
}

/// Would the drafter's worker load once the target's layers `here` are loaded
/// (`ModelProcessPool::guest_fit_beside`)? Asked before the
/// choice, so a drafter the node has no memory for gives way to a smaller one,
/// or to none (#275). Measured on a node without a graphics card holding 28
/// layers of Qwen3-30B-A3B (6,967 of a 7,995 MB budget): Qwen3-1.7B was chosen
/// on every request, refused at its spawn (2,899 MB), and each reply went
/// unguessed after a refusal in the log. Weighed beside the layers the PLAN
/// loads, not those loaded so far: on a cold start those are fewer, or none,
/// and the same refusal came after the choice. A/B
/// `SWARMLLM_DRAFTER_BESIDE=loaded` weighs it beside what is loaded now.
///
/// Where it would load decides too: a drafter in system memory guesses at the
/// processor's pace, and is held to [`may_guess_there`]. `None` where it is not
/// chosen, else WHERE it would guess, which the choice ranks before size.
fn admitted(
    state: &SharedState,
    target: &ModelId,
    spec: &DrafterSpec,
    conversation: u64,
    here: &TargetHere<'_>,
) -> Option<DrafterPlace> {
    if !drafter_admission_asked() {
        return Some(DrafterPlace::Unasked);
    }
    let kv = crate::model::auto_manage::vram::KvCharge::Conversation(conversation);
    let pool = &state.model_process_pool;
    let fit = if beside_the_plan() {
        pool.guest_fit_beside(
            &spec.model_id,
            spec.layer_range,
            kv,
            target,
            here.ranges,
            here.requester,
        )
    } else {
        pool.guest_fit(&spec.model_id, spec.layer_range, kv, here.requester, target)
    };
    if !fit.admitted() {
        tracing::debug!(
            target_model = %target,
            drafter = %spec.model_id,
            beside = if beside_the_plan() { "the plan's layers" } else { "the layers loaded now" },
            "this node's memory has no room for the drafter — not choosing it"
        );
        return None;
    }
    let reads = size_proxy(state, &spec.model_id).map_or(u64::MAX, |s| s.reads);
    if !may_guess_there(fit, reads) {
        tracing::debug!(
            target_model = %target,
            drafter = %spec.model_id,
            reads_a_guess = reads,
            "the drafter would guess on this node's processor, where a guess reading that much is too slow — not choosing it"
        );
        return None;
    }
    DrafterPlace::of(fit)
}

/// The most a drafter may read a guess where it guesses on the PROCESSOR —
/// in system memory, whatever the size of its target (#373): the small
/// drafter's own figure ([`SMALL_DRAFTER_READS`], ~60 ms a guess on this
/// project's test machine).
///
/// The size rule ([`within_reach`]) is a fraction of the target — a quarter of
/// a 70B is a 10 GB drafter — and was measured with the drafter on the CARD,
/// in the flow, where its guesses are not what the reply waits on. On the
/// processor they are: the continuous stream (`dsd_stream`) builds each chunk
/// by drafting it, and a chunk waits for its guesses. Llama-3.3-70B split this
/// machine [0,16) + the Australian RTX 3060 [16,80), the drafter on the
/// processor (2026-10-30, six arms alternating, one binary, route pinned): the
/// 8B Llama-3.1 that size-first chose guessed at 136 ms against the 3B's 60, was
/// kept no more often (0.699-0.792 against 0.730-0.814, the same prompts), and
/// three replies of 96 tokens decoded in 160.2-161.1 s against 133.8-141.6
/// (~1.17x). Offline, over 747 of the 70B's own tokens, the 8B took
/// its first choice 0.855 of the time against the 3B's 0.846. "Decoding
/// Speculative Decoding" (Yan, Agarwal, Venkataraman 2024, arXiv 2402.01528)
/// found the same with a 65B target: the drafter's latency, not its
/// language-modelling accuracy, decides the speed-up.
const PROCESSOR_DRAFTER_MOST_READS: u64 = SMALL_DRAFTER_READS;

/// May a drafter reading `reads` a guess guess where `fit` puts it:
/// anywhere on a card, in system memory only up to
/// [`PROCESSOR_DRAFTER_MOST_READS`]. `SWARMLLM_PROCESSOR_DRAFTER_READS=any`
/// lifts the bound — the choice before #373, for an A/B inside one binary.
fn may_guess_there(fit: crate::inference::process_pool::GuestFit, reads: u64) -> bool {
    static ANY: OnceLock<bool> = OnceLock::new();
    let any = *ANY.get_or_init(|| {
        std::env::var("SWARMLLM_PROCESSOR_DRAFTER_READS").is_ok_and(|v| v.trim() == "any")
    });
    any || fit != crate::inference::process_pool::GuestFit::InSystemMemory
        || reads <= PROCESSOR_DRAFTER_MOST_READS
}

/// `SWARMLLM_DRAFTER_ADMISSION=0` chooses a drafter without asking whether it
/// would load ([`admitted`]) — the behaviour before #275, for an A/B inside one
/// binary. Read once.
fn drafter_admission_asked() -> bool {
    static ASK: OnceLock<bool> = OnceLock::new();
    *ASK.get_or_init(|| {
        std::env::var("SWARMLLM_DRAFTER_ADMISSION").map_or(true, |v| v.trim() != "0")
    })
}

/// `SWARMLLM_DRAFTER_BESIDE=loaded` weighs the drafter beside the target's
/// layers loaded NOW, not those the plan loads here ([`admitted`]) — the
/// behaviour before, for an A/B inside one binary. Read once.
fn beside_the_plan() -> bool {
    static PLAN: OnceLock<bool> = OnceLock::new();
    *PLAN.get_or_init(|| {
        std::env::var("SWARMLLM_DRAFTER_BESIDE").map_or(true, |v| v.trim() != "loaded")
    })
}

/// Of `candidates`, the largest [`within_reach`] of `target_size` — a small
/// one up to `1 / small_fraction` of it ([`small_drafter_fraction`]) — that
/// `can_draft` accepts. Of two the same size, the one whose release line ranks
/// first for the target (`target_line`, [`line_rank`]: a general line before a
/// coder one, then the target's own); then — copies of one model at different
/// precisions — the one reading fewer bytes a guess; then the model id, so the
/// choice does not depend on map order.
///
/// **A drafter that would guess on a card is chosen before a larger one in
/// system memory**: only a drafter whole on a card lets a split's tree flow,
/// and its guesses take milliseconds where the processor's take tens. Qwen2.5-14B
/// split this laptop [0,24) + the Australian RTX 3060 [24,48), 0.5B and 1.5B
/// both held (2026-11-22, `real_link_drafter1122`): size first chose the 1.5B,
/// which had no room on the card beside the 24 layers, and with it in system
/// memory no tree flowed — prose 6.8-7.6 and code 13.9-14.3 tok/s against
/// 18.9-19.2 and 41.1-43.3 with the 0.5B on the card. Where both fit the card
/// the larger still drafts (16 layers here: the 1.5B 19.0 / 43.2 against the
/// 0.5B's 16.8 / 35.5). llama.cpp's guidance for a partly offloaded target is
/// the same: the draft model fully on the GPU (`--gpu-layers-draft`). A/B
/// `SWARMLLM_DRAFTER_PLACE=size` (the order before: the largest wherever).
///
/// **Where every drafter guesses on the processor, the one that reads least a
/// guess is taken** (#756): there the reply waits for every guess. Mistral 7B
/// asked from a computer without a card, the far one 130 ms away (2026-12-25,
/// `learn/cpu1.sh`): Llama 3.2 1B took 35 ms a guess and wrote a story, code
/// and an explanation in 24.3 / 16.5 / 24.9 s — no faster than with no drafter
/// at all — and Qwen2.5 0.5B, right first 71 times in a hundred against 73,
/// took 15 ms and 17.1-18.8 / 8.8-8.9 / 14.3-17.9 s. A/B
/// [`guesses_for_a_processor`].
fn largest_that_can_draft(
    target_line: &str,
    target_size: u64,
    small_fraction: u64,
    mut candidates: Vec<(DrafterSize, ModelId)>,
    mut can_draft: impl FnMut(ModelId) -> Option<(DrafterSpec, DrafterPlace)>,
) -> Option<DrafterSpec> {
    candidates.retain(|(d, _)| within_reach(d, target_size, small_fraction));
    candidates.sort_by_cached_key(|(d, m)| {
        (
            std::cmp::Reverse(d.size),
            line_rank(m, target_line),
            d.reads,
            m.0.clone(),
        )
    });
    let ranked = drafter_place_ranked();
    let least_read = guesses_for_a_processor();
    let mut in_system_memory: Option<(u64, DrafterSpec)> = None;
    for (d, m) in candidates {
        match can_draft(m) {
            Some((spec, DrafterPlace::SystemMemory)) if ranked => {
                let better = in_system_memory
                    .as_ref()
                    .is_none_or(|(reads, _)| least_read && d.reads < *reads);
                if better {
                    in_system_memory = Some((d.reads, spec));
                }
            }
            Some((spec, _)) => return Some(spec),
            None => {}
        }
    }
    in_system_memory.map(|(_, spec)| spec)
}

/// `SWARMLLM_PROCESSOR_GUESSING=0`: a computer whose drafter guesses on the
/// processor takes the largest drafter and checks a chain, as before
/// 2026-12-25 (#756) — for an A/B inside one binary. Read once.
pub(super) fn guesses_for_a_processor() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SWARMLLM_PROCESSOR_GUESSING").map_or(true, |v| v.trim() != "0")
    })
}

/// How a drafter's [`release_line`] ranks beside another drafter the SAME size,
/// best first: a general line before a coder one ([`is_a_coder_line`]),
/// whatever the target's line; then the target's own line before another.
/// Never more than a tie-break: size decides first ([`largest_that_can_draft`]).
///
/// The general small model agreed with the target more in both pairs measured,
/// the target's own greedy replies as the truth. A GENERAL target (#370,
/// 2026-10-29, Qwen2.5-14B-Instruct): the general 0.5B / 1.5B / 3B took its
/// first choice in chat 0.691 / 0.745 / 0.784 of the time against the coder
/// ones' 0.592 / 0.698 / 0.745, code ~1 point ahead. A CODER target (2026-11-26,
/// Qwen2.5-Coder-7B-Instruct Q4_K_M, the 11 rig prompts, 2,200 positions): the
/// general 0.5B Q8_0 0.644 on prose against the coder 0.5B's 0.571 — ahead on
/// all nine prose prompts — and 0.882 against 0.880 on code; an 8-row beam lost
/// the target's word at a level 0.201 of the time against 0.256 on prose, 0.058
/// against 0.055 on code. So "the target's own line" was right for a general
/// target and wrong for a coder one, which drew the coder 0.5B and even fetched
/// it beside a general one already held ([`HeldDrafter::beaten_by`]). Prior
/// art: llama.cpp's `--fim-qwen-7b-spec` / `--fim-qwen-14b-spec` presets draft
/// a coder target with the coder 0.5B — for code completion, where the two tie.
fn line_rank(drafter: &ModelId, target_line: &str) -> LineRank {
    let line = release_line(drafter);
    LineRank {
        coder: is_a_coder_line(&line),
        another_line: line != target_line,
    }
}

/// [`line_rank`]'s answer; ordered best first (`false` before `true`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct LineRank {
    /// A coder line, ranked after a general one.
    coder: bool,
    /// Another line than the target's, ranked after the target's own.
    another_line: bool,
}

/// Is `line` ([`release_line`]) a coder model's — `qwen2.5-coder-instruct`.
/// Measured on Qwen2.5's lines only ([`line_rank`]); another family's
/// specialised line (math, vision) is ranked as a general one, the order
/// before.
fn is_a_coder_line(line: &str) -> bool {
    line.split('-').any(|token| token == "coder")
}

/// The release line a model id names: its base name with the quantisation
/// gone ([`crate::model::auto_manage::quant::inferred_base_name`], the one
/// reading of a quant tag) and its size label too — `qwen2.5-14b-instruct-q4-k-m`
/// and `qwen2.5-3b-instruct-q4-k-m` are both `qwen2.5-instruct`,
/// `qwen2.5-coder-3b-instruct-q4-k-m` is `qwen2.5-coder-instruct`.
///
/// [`line_rank`] weighs it, and only to break a tie in size: the coder 3B still
/// beat the general 1.5B replayed on the long link (2026-10-29, though the
/// general 1.5B equalled it in first choice). The headers cannot say it: the
/// general uploads carry no `general.basename` and name themselves
/// `qwen2.5-3b-instruct` where the coder's say `Qwen2.5 Coder 3B Instruct AWQ`.
/// Read from the id, a line it misreads only loses the tie — the order before.
fn release_line(model: &ModelId) -> String {
    let is_size_label = |token: &str| {
        token
            .strip_suffix(['b', 'm'])
            .is_some_and(|n| !n.is_empty() && n.parse::<f64>().is_ok())
    };
    crate::model::auto_manage::quant::inferred_base_name(&model.0)
        .split('-')
        .filter(|token| !is_size_label(token))
        .collect::<Vec<_>>()
        .join("-")
}

/// Have the drafter's worker read the prompt NOW — spawned beside the target's
/// own prompt pass, which runs over the network, so the drafter's read (and, on
/// a request's first use, its worker's spawn and load: 4.4 s measured for
/// qwen2.5-0.5b on an RTX 3070) happens while the reply could not have started
/// anyway, instead of after it. A guess-free call (`gamma` 0) that leaves the
/// prompt in the worker's cache; on success the caller marks it read with
/// [`EngineDrafter::prompt_read`], on failure the first round reads it itself.
/// `key` is the attempt's own ([`draft_key`]), shared with its [`EngineDrafter`],
/// and `requester` whose request it guesses for (`pipeline::worker_requester`).
pub(super) fn read_ahead(
    state: std::sync::Arc<SharedState>,
    spec: &DrafterSpec,
    key: uuid::Uuid,
    prompt_ids: Vec<u32>,
    sampling: &SamplingParams,
    cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    requester: Requester,
) -> ReadAhead {
    let d = IpcDraft {
        request_id: key,
        model_id: spec.model_id.clone(),
        layer_range: spec.layer_range,
        spelled_for: spec.spelled_for(),
        keep: 0,
        append: prompt_ids,
        gamma: 0,
        sampling: sampling.clone(),
        history: Vec::new(),
        coupling_seed: None,
        for_the_owner: requester == Requester::Owner,
        runner_ups: false,
        stop_below: None,
        tree: None,
        flow: None,
    };
    let release = release_of(state.clone(), key);
    let target = spec.guesses_for.clone();
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let told = stop.clone();
    ReadAhead::new(
        tokio::spawn(async move {
            let read = state
                .model_process_pool
                .draft(d, &target, Some(told.clone()));
            crate::inference::cancel::stopped_by_either(read, cancel.as_ref(), &told)
                .await
                .map(|drafted| drafted.tokens)
        }),
        stop,
        release,
    )
}

/// The key one attempt at speculating a request keeps its drafter's cache
/// under — fresh per attempt, never the request's id.
///
/// The router retries a failed request under the SAME id, so a cache keyed by
/// it was shared by the attempt that failed and the one retrying it: the dead
/// attempt's read-ahead, still running, superseded the retry's call on the
/// drafter's worker (which evicted the worker), and its release of the request
/// id then emptied the retry's caches — the target's own segment included, so
/// the retried reply ended after one token (2026-09-28, the failover rig with
/// speculation on). Keyed per attempt, nothing an attempt does reaches another,
/// and its own release ([`release_of`], run when its [`ReadAhead`] or
/// [`EngineDrafter`] is dropped) touches only the drafter's cache.
pub(super) fn draft_key() -> uuid::Uuid {
    uuid::Uuid::new_v4()
}

/// Release the drafter's cache for `key` on every worker holding it — only the
/// drafter's worker ever does, since the key is the attempt's own.
pub(super) fn release_of(state: std::sync::Arc<SharedState>, key: uuid::Uuid) -> Release {
    Box::new(move || {
        Box::pin(async move { state.model_process_pool.release_request_kv(key).await })
    })
}

/// What a dropped [`ReadAhead`] runs once its call has finished.
///
/// `Sync` too: a reply asks its [`ReadAhead`] whether it is done between rounds
/// it awaits, so the borrow crosses them.
type Release = Box<dyn FnOnce() -> futures::future::BoxFuture<'static, ()> + Send + Sync>;

/// A [`read_ahead`] in flight, owned by the attempt that started it.
///
/// Awaited by [`Self::finish`] on the path that uses it, which hands the cache
/// on to the attempt's [`EngineDrafter`]. On every other path — the prompt pass
/// failing, a fallback to another loop — it is dropped, and a dropped
/// `JoinHandle` detaches its task (gotcha #146): the call runs on and leaves a
/// cache on the drafter's worker that nothing else will release. So dropping
/// this tells the call to stop (`stop`: a reply can end before a drafter on the
/// processor has read a long prompt, #704), lets it end — not an abort, which
/// part-way through the drafter's load would abandon a spawning worker (gotcha
/// #459) — and then releases that cache, under the attempt's own key
/// ([`draft_key`]). A type whose `Drop` runs, not a statement after an `.await`
/// (gotcha #593).
pub(super) struct ReadAhead {
    handle: Option<tokio::task::JoinHandle<Result<Vec<u32>, SwarmError>>>,
    /// Read by the call itself (`ModelProcessPool::draft`): set, it ends
    /// between two chunks of the prompt, or before it starts.
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    release: Option<Release>,
}

impl ReadAhead {
    pub(super) fn new(
        handle: tokio::task::JoinHandle<Result<Vec<u32>, SwarmError>>,
        stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
        release: Release,
    ) -> Self {
        Self {
            handle: Some(handle),
            stop,
            release: Some(release),
        }
    }

    /// Has the call ended, so that [`Self::finish`] would not wait?
    pub(super) fn is_finished(&self) -> bool {
        self.handle.as_ref().is_none_or(|h| h.is_finished())
    }

    /// Wait for the read-ahead: `None` only if it has already been taken.
    /// A reply asks [`Self::is_finished`] first and writes on until it is
    /// (`PipelineExecutor::write_on_while_the_drafter_reads`, #704).
    pub(super) async fn finish(
        mut self,
    ) -> Option<Result<Result<Vec<u32>, SwarmError>, tokio::task::JoinError>> {
        match self.handle.take() {
            Some(h) => Some(h.await),
            None => None,
        }
    }
}

impl Drop for ReadAhead {
    fn drop(&mut self) {
        let (Some(h), Some(release)) = (self.handle.take(), self.release.take()) else {
            return;
        };
        self.stop.store(true, std::sync::atomic::Ordering::Release);
        if let Ok(rt) = tokio::runtime::Handle::try_current() {
            rt.spawn(async move {
                let _ = h.await;
                release().await;
            });
        }
    }
}

/// One attempt's drafting state on this side of the worker IPC. Dropping it
/// releases the drafter's cache (`release`), whichever way the attempt ended.
pub(super) struct EngineDrafter {
    spec: DrafterSpec,
    /// The attempt's own key ([`draft_key`]) — what the drafter's worker keeps
    /// its cache under.
    key: uuid::Uuid,
    release: Option<Release>,
    /// The request's tokens so far — prompt, then every token of the reply —
    /// ending with the one the next guess follows.
    seq: Vec<u32>,
    /// How many leading positions of the drafter's cache are known to hold
    /// `seq`'s tokens.
    valid: usize,
    /// The last call, while its round's check is pending: the sequence length it
    /// read up to, and how many guesses it made.
    open: Option<(usize, usize)>,
    /// While a tree flows: the tree's start as the worker last heard it. A
    /// flow call carries every op queued (a `FlowOp::Rebase` among them), so
    /// once one answers, the worker's cache holds the sequence below the start
    /// the caller had then ([`Self::flow_ended`]). `None`: no call of this
    /// flow has answered.
    flow_heard: Option<usize>,
    calls: u32,
    /// Whose request the guesses are for (`pipeline::worker_requester`): every
    /// call says so (`IpcDraft::for_the_owner`), and its spawn is weighed
    /// against that requester's memory cap (`process_pool::drafter_requester`,
    /// #351). Every call said the owner's before 2026-10-26, and every spawn
    /// was weighed as the swarm's.
    requester: Requester,
}

/// The probability below which a drafter stops guessing for the round
/// (`SplitModel::draft_after`): 0.4, Hugging Face's assisted-generation choice
/// for the same rule. `SWARMLLM_DRAFT_CONFIDENCE=<p>` sets it for an A/B inside
/// one binary; 0 guesses every token the round asks for. Read once.
pub(crate) fn draft_confidence_floor() -> Option<f32> {
    static F: OnceLock<Option<f32>> = OnceLock::new();
    *F.get_or_init(|| confidence_floor_from(std::env::var("SWARMLLM_DRAFT_CONFIDENCE").ok(), 0.4))
}

/// The continuous stream's floor (`dsd_stream`): none — a chunk is guessed
/// whole. A guess the drafter is unsure of ended a round where it costs the
/// far computer work for little, but in the stream a chunk cut short was also
/// HELD, nothing built past it until its answer came back, and that wait cost
/// more than the guesses it saved. On the real Thailand ↔ Australia link
/// (`docs/plans/faster_than_local.md` § 8.6) a floor raised to 0.67 made
/// replies 27% slower. `SWARMLLM_STREAM_DRAFT_CONFIDENCE=<p>` restores one for
/// an A/B (0.4 is the rounds'). Read once.
pub(super) fn stream_confidence_floor() -> Option<f32> {
    static F: OnceLock<Option<f32>> = OnceLock::new();
    *F.get_or_init(|| {
        confidence_floor_from(std::env::var("SWARMLLM_STREAM_DRAFT_CONFIDENCE").ok(), 0.0)
    })
}

/// A floor as a knob gives it: a probability above 0, or none.
fn confidence_floor_from(knob: Option<String>, default: f32) -> Option<f32> {
    let p = knob
        .and_then(|v| v.trim().parse::<f32>().ok())
        .unwrap_or(default);
    (p > 0.0).then_some(p)
}

/// `SWARMLLM_FAULT_DRAFT_FAIL=<n>`: this node's in-engine drafter fails its
/// `n`th call of every reply (counting from 1), as a drafter worker that cannot
/// load or dies would. The test that a reply then finishes without guessing
/// ahead instead of ending where the drafter broke (`pipeline::dsd`,
/// `drafting_off`) — the only way to break a drafter on demand. Unset in
/// production; read once.
fn fault_draft_fail_at() -> Option<u32> {
    static N: OnceLock<Option<u32>> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("SWARMLLM_FAULT_DRAFT_FAIL")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
    })
}

impl EngineDrafter {
    /// `prompt_ids` must be the target's own tokenization of the prompt — the
    /// ids its first segment read — with the first reply token appended by
    /// [`Self::push`] once the prompt pass has sampled it.
    /// `key` and `release` are the attempt's ([`draft_key`], [`release_of`]),
    /// shared with its [`read_ahead`], as is `requester`.
    pub(super) fn new(
        spec: DrafterSpec,
        key: uuid::Uuid,
        prompt_ids: Vec<u32>,
        release: Release,
        requester: Requester,
    ) -> Self {
        Self {
            spec,
            key,
            release: Some(release),
            seq: prompt_ids,
            valid: 0,
            open: None,
            flow_heard: None,
            calls: 0,
            requester,
        }
    }

    pub(super) fn model_id(&self) -> &ModelId {
        &self.spec.model_id
    }

    /// The request's tokens so far: the prompt, then the reply — what a copied
    /// run is looked up in (`dsd_flow`).
    pub(super) fn tokens(&self) -> &[u32] {
        &self.seq
    }

    /// Token ids below this are the drafter's own: a row it is handed must
    /// carry one.
    pub(super) fn reads(&self) -> u32 {
        self.spec.reads
    }

    /// Tokens the reply now contains, in order — what a round emitted.
    pub(super) fn push(&mut self, tokens: &[u32]) {
        self.seq.extend_from_slice(tokens);
    }

    /// [`read_ahead`] for this attempt's drafter, started once its reply has
    /// begun: on a cold start the target's own segments load first. Before any
    /// [`Self::push`], while the sequence is the prompt alone.
    pub(super) fn read_ahead(
        &self,
        state: std::sync::Arc<SharedState>,
        sampling: &SamplingParams,
        cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    ) -> ReadAhead {
        let prompt = self.seq.clone();
        read_ahead(
            state,
            &self.spec,
            self.key,
            prompt,
            sampling,
            cancel,
            self.requester,
        )
    }

    /// The drafter's worker has read the whole prompt ([`read_ahead`]): its
    /// cache holds every token of `seq` so far, and the first round reads only
    /// what follows. Said BEFORE the reply's tokens are pushed: the read held
    /// none of them, however many were written beside it (#704).
    pub(super) fn prompt_read(&mut self) {
        self.valid = self.seq.len();
    }

    /// What a read of every token before the sequence's LAST sends —
    /// `(keep, append)` — or `None` when the worker holds them already. The
    /// last stays unread: a guess follows from ITS logits, so the next call
    /// must read it ([`Self::before_a_call`] refuses one with nothing new).
    fn unread_before_the_last(&self) -> Option<(u32, Vec<u32>)> {
        let end = self.seq.len().checked_sub(1)?;
        (self.valid < end).then(|| (self.valid as u32, self.seq[self.valid..end].to_vec()))
    }

    /// Read NOW, with no guesses, every token before the last that the
    /// drafter's worker does not hold: what the reply wrote while its
    /// [`read_ahead`] ran (#704), and the prompt where that failed. The worker
    /// is then
    /// live, so where it runs is a FACT the reply's shape is chosen from
    /// (`ModelProcessPool::runs_whole_on_the_card` → `drafter_on_card`), and
    /// the first round reads only the last token, as after a read-ahead. The
    /// first round would have read it at the same cost; on failure it still
    /// does. Asked before any read, the first split a node explored ran
    /// `drafter_on_card=false` with its drafter on the card, so no tree flowed
    /// (#3 (j1), 2026-11-13, the real link).
    pub(super) async fn read_up_to_the_last(
        &mut self,
        state: &SharedState,
        sampling: &SamplingParams,
        cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    ) -> Result<(), SwarmError> {
        let Some((keep, append)) = self.unread_before_the_last() else {
            return Ok(());
        };
        self.has_rows_for(&append)?;
        let read_to = keep as usize + append.len();
        let d = IpcDraft {
            request_id: self.key,
            model_id: self.spec.model_id.clone(),
            layer_range: self.spec.layer_range,
            spelled_for: self.spec.spelled_for(),
            keep,
            append,
            gamma: 0,
            sampling: sampling.clone(),
            history: Vec::new(),
            coupling_seed: None,
            for_the_owner: self.requester == Requester::Owner,
            runner_ups: false,
            stop_below: None,
            tree: None,
            flow: None,
        };
        state
            .model_process_pool
            .draft(d, &self.spec.guesses_for, cancel)
            .await?;
        self.valid = read_to;
        Ok(())
    }

    /// Ask the drafter's worker for `gamma` guesses following the sequence so
    /// far. `history` is the reply so far (what the penalties read) and
    /// `coupling_seed` the request's shared noise, `None` for argmax guesses.
    /// `stop_below` ends the guesses after one the drafter gives less than
    /// that, keeping it: a round passes [`draft_confidence_floor`], the
    /// stream [`stream_confidence_floor`] — each caller says which, as they
    /// pay for a short answer differently.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn draft(
        &mut self,
        state: &SharedState,
        gamma: u32,
        sampling: &SamplingParams,
        history: &[u32],
        coupling_seed: Option<u64>,
        stop_below: Option<f32>,
        cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    ) -> Result<Vec<u32>, SwarmError> {
        self.draft_chain(
            state,
            gamma,
            sampling,
            history,
            coupling_seed,
            stop_below,
            cancel,
            false,
        )
        .await
        .map(|d| d.tokens)
    }

    /// [`Self::draft`] with each guess's runner-up (`worker_ipc::RunnerUp`,
    /// #381) — for greedy guesses only: with a `coupling_seed` none come
    /// back, and neither do any from a worker that did not answer them, so
    /// the caller reads `runner_ups` as possibly empty.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn draft_with_runner_ups(
        &mut self,
        state: &SharedState,
        gamma: u32,
        sampling: &SamplingParams,
        history: &[u32],
        coupling_seed: Option<u64>,
        stop_below: Option<f32>,
        cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    ) -> Result<crate::inference::worker_ipc::Drafted, SwarmError> {
        self.draft_chain(
            state,
            gamma,
            sampling,
            history,
            coupling_seed,
            stop_below,
            cancel,
            true,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn draft_chain(
        &mut self,
        state: &SharedState,
        gamma: u32,
        sampling: &SamplingParams,
        history: &[u32],
        coupling_seed: Option<u64>,
        stop_below: Option<f32>,
        cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
        runner_ups: bool,
    ) -> Result<crate::inference::worker_ipc::Drafted, SwarmError> {
        self.before_a_call()?;
        let d = IpcDraft {
            request_id: self.key,
            model_id: self.spec.model_id.clone(),
            layer_range: self.spec.layer_range,
            spelled_for: self.spec.spelled_for(),
            keep: self.valid as u32,
            append: self.seq[self.valid..].to_vec(),
            gamma,
            sampling: sampling.clone(),
            history: history.to_vec(),
            coupling_seed,
            for_the_owner: self.requester == Requester::Owner,
            runner_ups,
            stop_below,
            tree: None,
            flow: None,
        };
        let drafted = state
            .model_process_pool
            .draft(d, &self.spec.guesses_for, cancel)
            .await?;
        self.open = Some((self.seq.len(), drafted.tokens.len()));
        Ok(drafted)
    }

    /// The checks every call makes before asking the worker: the fault switch,
    /// something new to read, and every token inside the drafter's vocabulary.
    fn before_a_call(&mut self) -> Result<(), SwarmError> {
        self.calls += 1;
        if fault_draft_fail_at() == Some(self.calls) {
            return Err(SwarmError::ServiceUnavailable(
                "SWARMLLM_FAULT_DRAFT_FAIL: this drafter call fails on purpose".into(),
            ));
        }
        if self.seq.len() <= self.valid {
            return Err(SwarmError::Internal(
                "drafting with nothing new to read — the sequence was not advanced".into(),
            ));
        }
        self.has_rows_for(&self.seq[self.valid..])
    }

    /// Refuses `tokens` where the drafter's vocabulary lacks one: asked before
    /// every read of what the TARGET wrote, whose table may be longer.
    fn has_rows_for(&self, tokens: &[u32]) -> Result<(), SwarmError> {
        if tokens.iter().any(|&t| t >= self.spec.reads) {
            return Err(SwarmError::Inference(
                "the reply holds a token the drafter's vocabulary has no row for".into(),
            ));
        }
        Ok(())
    }

    /// Ask the drafter's worker for a TREE of guesses following the sequence
    /// so far (#134, `SplitModel::draft_tree_after`): `seed` (a tree already
    /// grown after the sequence's last token; empty for none) and `rows` more,
    /// `per_step` read a forward, fewer once `grow_for_ms` has passed. Answers
    /// each guess's token, its parent among them (`None`: it follows the
    /// sequence's last token) and its path's rating, likeliest path first.
    /// The drafter's cache holds the sequence afterwards and no guess, so the
    /// next call reads exactly what the check kept and the token it chose.
    ///
    /// A tree's guesses are rated from the last token's logits, so a call
    /// with nothing new to read — the second call on one sequence, growing
    /// beside a check the first call's tree went out in — reads that token
    /// again.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn draft_tree(
        &mut self,
        state: &SharedState,
        seed: &crate::inference::draft_tree::GrownTree,
        rows: u32,
        per_step: u32,
        grow_for_ms: Option<u32>,
        sampling: &SamplingParams,
        history: &[u32],
        coupling_seed: Option<u64>,
        cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    ) -> Result<crate::inference::draft_tree::GrownTree, SwarmError> {
        if self.seq.len() <= self.valid {
            self.read_last_again();
        }
        self.before_a_call()?;
        let d = IpcDraft {
            request_id: self.key,
            model_id: self.spec.model_id.clone(),
            layer_range: self.spec.layer_range,
            spelled_for: self.spec.spelled_for(),
            keep: self.valid as u32,
            append: self.seq[self.valid..].to_vec(),
            gamma: 0,
            sampling: sampling.clone(),
            history: history.to_vec(),
            coupling_seed,
            for_the_owner: self.requester == Requester::Owner,
            runner_ups: false,
            stop_below: None,
            tree: Some(crate::inference::worker_ipc::TreeAsk {
                rows,
                per_step,
                grow_for_ms,
                seed: crate::inference::worker_ipc::TreeSeed::of(seed),
            }),
            flow: None,
        };
        let drafted = state
            .model_process_pool
            .draft(d, &self.spec.guesses_for, cancel)
            .await?;
        if drafted.parents.len() != drafted.tokens.len()
            || drafted.scores.len() != drafted.tokens.len()
        {
            return Err(SwarmError::Internal(format!(
                "the drafter grew {} guesses with {} parents and {} ratings",
                drafted.tokens.len(),
                drafted.parents.len(),
                drafted.scores.len()
            )));
        }
        self.valid = self.seq.len();
        self.open = None;
        Ok(crate::inference::draft_tree::GrownTree {
            parents: drafted.parents.iter().map(|&w| w.checked_sub(1)).collect(),
            tokens: drafted.tokens,
            path_logp: drafted.scores,
        })
    }

    /// One call of a tree that FLOWS (#134 (b), `SplitModel::grow_flow`):
    /// `start` begins it from the sequence's last token (the cache cut to what
    /// it holds of the sequence before that token, the rest read), else it
    /// continues this attempt's tree after `ops` — the requester's changes
    /// since the last call, which leave the tree starting at `base`
    /// (`FlowTree::base`). Answers up to `rows` proposals a level, `levels`
    /// deep, as (parent row, token) — each already a row of the drafter's
    /// tree, so the caller pushes every one, in order, and sends no op for
    /// it. While the tree flows the cache holds the sequence only below
    /// the tree's start: [`Self::flow_ended`] says where that is once it ends.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn flow(
        &mut self,
        state: &SharedState,
        start: bool,
        ops: Vec<crate::inference::draft_tree::FlowOp>,
        base: usize,
        rows: u32,
        levels: u32,
        live_most: u32,
        depth_floor: Option<f32>,
        sampling: &SamplingParams,
        coupling_seed: Option<u64>,
        cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    ) -> Result<Vec<(u16, u32)>, SwarmError> {
        use crate::inference::draft_tree::FlowOp;
        self.calls += 1;
        if fault_draft_fail_at() == Some(self.calls) {
            return Err(SwarmError::ServiceUnavailable(
                "SWARMLLM_FAULT_DRAFT_FAIL: this drafter call fails on purpose".into(),
            ));
        }
        let pushed_past_vocab = ops
            .iter()
            .any(|op| matches!(op, FlowOp::Push { token, .. } | FlowOp::Copy { token, .. } if *token >= self.spec.reads));
        let (keep, append, root) = if start {
            let Some((&root, before)) = self.seq.split_last() else {
                return Err(SwarmError::Internal(
                    "a tree that flows started with no token to follow".into(),
                ));
            };
            let keep = self.valid.min(before.len());
            (keep, before[keep..].to_vec(), Some(root))
        } else {
            (0, Vec::new(), None)
        };
        if pushed_past_vocab
            || root.is_some_and(|r| r >= self.spec.reads)
            || append.iter().any(|&t| t >= self.spec.reads)
        {
            return Err(SwarmError::Inference(
                "the reply holds a token the drafter's vocabulary has no row for".into(),
            ));
        }
        let read_to = keep + append.len();
        let d = IpcDraft {
            request_id: self.key,
            model_id: self.spec.model_id.clone(),
            layer_range: self.spec.layer_range,
            spelled_for: self.spec.spelled_for(),
            keep: keep as u32,
            append,
            gamma: 0,
            sampling: sampling.clone(),
            history: Vec::new(),
            coupling_seed,
            for_the_owner: self.requester == Requester::Owner,
            runner_ups: false,
            stop_below: None,
            tree: None,
            flow: Some(crate::inference::worker_ipc::FlowAsk {
                start: root,
                ops,
                rows,
                levels,
                live_most,
                depth_floor,
            }),
        };
        let drafted = state
            .model_process_pool
            .draft(d, &self.spec.guesses_for, cancel)
            .await?;
        if drafted.parents.len() != drafted.tokens.len() || drafted.parents.contains(&0) {
            return Err(SwarmError::Internal(format!(
                "the drafter proposed {} rows with {} parents",
                drafted.tokens.len(),
                drafted.parents.len(),
            )));
        }
        self.flow_answered(start, read_to, base);
        Ok(drafted
            .parents
            .iter()
            .zip(drafted.tokens)
            .map(|(&p, token)| (p - 1, token))
            .collect())
    }

    /// A flow call answered: on the flow's first, the cache holds the sequence
    /// up to the tree's root (`read_to`); after any, the worker has heard every
    /// op up to the tree starting at `base`.
    fn flow_answered(&mut self, start: bool, read_to: usize, base: usize) {
        if start {
            self.valid = read_to;
        }
        self.flow_heard = Some(base);
        self.open = None;
    }

    /// A tree that flowed has ended, the sequence holding every token its walk
    /// committed, the tree starting at `base` (`FlowTree::base` — a rebase read
    /// the path below it as context). The cache is trusted below `base` only as
    /// far as the worker HEARD: a rebase no call carried left the old tree's
    /// rows where the path now is, and a flow none of whose calls answered left
    /// the cache as it was. The next call cuts it there and reads on.
    pub(super) fn flow_ended(&mut self, base: usize) {
        self.valid = match self.flow_heard.take() {
            Some(heard) => base.min(heard),
            None => self.valid.min(base),
        }
        .min(self.seq.len());
        self.open = None;
    }

    /// The last token of the sequence is read again by the next call — after a
    /// tree whose check was refused, so a chain can follow it: the tree's call
    /// left the cache holding the whole sequence, and a call must have
    /// something new to read.
    pub(super) fn read_last_again(&mut self) {
        self.valid = self.valid.min(self.seq.len().saturating_sub(1));
        self.open = None;
    }

    /// The pending call's check kept `kept` of its guesses. The drafter's cache
    /// read every guess but the last, so that many of the kept ones are already
    /// in it and stay; the rest of the call's positions are cut next time.
    /// A round drafted elsewhere has no open call and changes nothing here.
    ///
    /// A recurrent drafter's state goes back only to where the guesses began
    /// (`SplitModel::draft_chain` keeps it there): the kept ones are read again.
    pub(super) fn settle(&mut self, kept: usize) {
        if let Some((read_to, guessed)) = self.open.take() {
            let in_place = if self.spec.recurrent {
                0
            } else {
                kept.min(guessed.saturating_sub(1))
            };
            self.valid = read_to + in_place;
        }
    }

    /// Take the sequence back to its first `len` tokens — everything after a
    /// guess the check refused, which a stream (`dsd_stream`) may already have
    /// drafted several chunks beyond. The cache is trusted no further than
    /// that; the next call cuts it back and reads from there.
    pub(super) fn rewind(&mut self, len: usize) {
        self.seq.truncate(len);
        self.valid = self.valid.min(len);
        self.open = None;
    }

    /// Take the sequence to the prompt's first `prompt_len` tokens followed by
    /// `reply` — the rounds taking a reply over from a stream that ended
    /// (`dsd`), whose sequence may run chunks past it — keeping the cache as
    /// far as it agrees. The reply's last token is always left to be read:
    /// the next call must have something new to read, and that token's row
    /// is the one it guesses from.
    pub(super) fn follow(&mut self, prompt_len: usize, reply: &[u32]) {
        let agree = self
            .seq
            .get(prompt_len..)
            .unwrap_or(&[])
            .iter()
            .zip(reply)
            .take_while(|(held, said)| held == said)
            .count()
            .min(reply.len().saturating_sub(1));
        self.rewind(prompt_len + agree);
        self.push(&reply[agree..]);
    }

    #[cfg(test)]
    pub(super) fn valid(&self) -> usize {
        self.valid
    }
}

impl Drop for EngineDrafter {
    fn drop(&mut self) {
        // No call is in flight: every one is awaited inside the attempt, and a
        // cancelled one has already told the worker to stop (`ResponseGuard`),
        // which it does before reading the release queued behind it.
        if let (Some(release), Ok(rt)) =
            (self.release.take(), tokio::runtime::Handle::try_current())
        {
            rt.spawn(release());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drafter(prompt: &[u32]) -> EngineDrafter {
        EngineDrafter::new(
            DrafterSpec {
                model_id: ModelId("d".into()),
                layer_range: (0, 24),
                reads: 1000,
                words: Words::Shared,
                guesses_for: ModelId("target".into()),
                recurrent: false,
            },
            uuid::Uuid::nil(),
            prompt.to_vec(),
            Box::new(|| Box::pin(async {})),
            Requester::Owner,
        )
    }

    /// The cache bookkeeping over three rounds: what the drafter holds after
    /// each check, and therefore what the next call must re-read.
    #[test]
    fn the_drafters_cache_is_trusted_exactly_as_far_as_the_checks_confirmed() {
        let mut d = drafter(&[1, 2, 3]);
        d.push(&[10]); // the prompt pass sampled 10
                       // Round 1 reads [1,2,3,10] and guesses 4: cache = 4 + 3 positions.
        d.open = Some((4, 4));
        d.settle(2); // two guesses kept: their positions are good
        assert_eq!(d.valid(), 6);
        d.push(&[11, 12, 13]); // kept 11, 12; the check sampled 13
        assert_eq!(
            &d.seq[d.valid..],
            &[13],
            "only the check's own token is new"
        );
        // Round 2: every guess kept — the last was never read into the cache.
        d.open = Some((d.seq.len(), 4));
        d.settle(4);
        assert_eq!(d.valid(), 7 + 3);
        d.push(&[20, 21, 22, 23, 24]);
        assert_eq!(
            &d.seq[d.valid..],
            &[23, 24],
            "the unread last guess, then the sample"
        );
        // Round 3 drafted elsewhere (an n-gram match): nothing changes here, and
        // the next call reads everything since.
        d.settle(3);
        assert_eq!(d.valid(), 10);
        d.push(&[30, 31]);
        assert_eq!(&d.seq[d.valid..], &[23, 24, 30, 31]);
    }

    /// A recurrent drafter keeps nothing it read of its own guesses: its state
    /// went back to where they began, so the next call reads the kept ones too.
    #[test]
    fn a_recurrent_drafter_reads_the_kept_guesses_again() {
        let mut d = drafter(&[1, 2, 3]);
        d.spec.recurrent = true;
        d.push(&[10]);
        d.open = Some((4, 4));
        d.settle(2);
        assert_eq!(d.valid(), 4);
        d.push(&[11, 12, 13]);
        assert_eq!(&d.seq[d.valid..], &[11, 12, 13]);
    }

    /// A stream drafts on as if every guess were kept, then rewinds to the
    /// guess the check refused: the next call reads from the confirmed prefix,
    /// never from a chunk drafted on top of the refused guess.
    /// After a tree that flowed, the drafter's cache is trusted only to the
    /// tree start its worker HEARD — a rebase that went out with no call (the
    /// flow ended first) left the old tree's rows where the reply now is.
    #[test]
    fn a_flow_trusts_the_cache_only_to_the_start_its_worker_heard() {
        let seq: Vec<u32> = (0..20).collect();
        // The first call read to the root at 12; a later one carried a
        // rebase to 16; the walk rebased to 18 and the flow ended before any
        // call carried it.
        let mut d = drafter(&seq);
        d.flow_answered(true, 12, 12);
        d.flow_answered(false, 0, 16);
        d.flow_ended(18);
        assert_eq!(d.valid(), 16);
        // Every rebase carried: trusted to the tree's start.
        let mut d = drafter(&seq);
        d.flow_answered(true, 12, 12);
        d.flow_answered(false, 0, 18);
        d.flow_ended(18);
        assert_eq!(d.valid(), 18);
        // A second flow none of whose calls answered leaves the cache as the
        // first left it.
        d.flow_ended(19);
        assert_eq!(d.valid(), 18);
    }

    #[test]
    fn a_stream_rewinds_the_drafter_to_the_refused_guess() {
        let mut d = drafter(&[1, 2, 3]);
        d.push(&[10]); // position 3
                       // Chunk 1 guessed 11,12,13 (13 the look-ahead), taken as kept.
        d.open = Some((4, 3));
        d.settle(3);
        d.push(&[11, 12, 13]);
        // Chunk 2 read 13 and guessed 14,15 on top of it.
        d.open = Some((7, 2));
        d.settle(2);
        d.push(&[14, 15]);
        assert_eq!(d.valid(), 8);
        // Chunk 1's check kept 11 and sampled 20 where 12 was guessed.
        d.rewind(5);
        d.push(&[20]);
        assert_eq!(d.seq, vec![1, 2, 3, 10, 11, 20]);
        assert_eq!(
            d.valid(),
            5,
            "the cache is trusted only up to the refused guess"
        );
        assert_eq!(&d.seq[d.valid..], &[20]);
    }

    /// Rounds taking over from a stream that failed: the sequence becomes the
    /// prompt and the reply so far, whatever chunks the stream drafted past
    /// it, and the cache is kept only where it agrees.
    #[test]
    fn rounds_taking_over_a_stream_follow_the_reply_not_its_chunks() {
        let mut d = drafter(&[1, 2, 3]);
        d.push(&[10]);
        d.open = Some((4, 3));
        d.settle(3);
        d.push(&[11, 12, 13]);
        d.open = Some((7, 2));
        d.settle(2);
        d.push(&[14, 15]);
        // The reply kept 11 and 12, and its check sampled 30.
        d.follow(3, &[10, 11, 12, 30]);
        assert_eq!(d.seq, vec![1, 2, 3, 10, 11, 12, 30]);
        assert_eq!(d.valid(), 6, "kept as far as it agrees");
        assert_eq!(&d.seq[d.valid..], &[30]);
        // A reply the sequence holds whole still leaves its last token to read.
        let mut d = drafter(&[1, 2, 3]);
        d.push(&[10, 11, 12]);
        d.valid = 6;
        d.follow(3, &[10, 11, 12]);
        assert_eq!(d.seq, vec![1, 2, 3, 10, 11, 12]);
        assert_eq!(&d.seq[d.valid..], &[12]);
    }

    fn spec(name: &str) -> DrafterSpec {
        DrafterSpec {
            model_id: ModelId(name.into()),
            layer_range: (0, 1),
            reads: 1,
            words: Words::Shared,
            guesses_for: ModelId("target".into()),
            recurrent: false,
        }
    }

    /// A drafter whose place was not asked — the planner's choice — taken as found.
    fn found(name: &str) -> (DrafterSpec, DrafterPlace) {
        (spec(name), DrafterPlace::Unasked)
    }

    /// **A drafter on a card is chosen before a larger one in system memory**
    /// (2026-11-22). Qwen2.5-14B (1,258 M) with the 0.5B (19 M), 1.5B (66 M) and
    /// 3B (151 M) held, all within half of it: split [0,24) here + [24,48) in
    /// Australia, only the 0.5B had room on the card beside the layers; size
    /// first chose the 1.5B in system memory, no tree flowed, and prose fell
    /// from 19.0 to 7.2 tok/s.
    #[test]
    fn a_recurrent_drafter_is_chosen_only_for_a_recurrent_target() {
        use crate::inference::model_arch::ModelArch;
        let arch = ModelArch::from_gguf_arch;
        // Qwen 3.5's DeltaNet takes a refused guess back only to a tree's
        // start: a flow, never a chain, a stream or tree rounds.
        for recurrent in ["qwen35", "qwen35moe"] {
            assert!(
                !usable_for(&arch(recurrent), DrafterUse::Anywhere),
                "{recurrent}"
            );
            assert!(
                usable_for(&arch(recurrent), DrafterUse::ForARecurrentTarget),
                "{recurrent}"
            );
        }
        // Any other drafter of a flow must read a tree, or its first fails.
        assert!(usable_for(&arch("qwen2"), DrafterUse::ForARecurrentTarget));
        assert!(usable_for(&arch("llama"), DrafterUse::ForARecurrentTarget));
        assert!(usable_for(&arch("gemma2"), DrafterUse::ForARecurrentTarget));
        assert!(!usable_for(
            &arch("deepseek2"),
            DrafterUse::ForARecurrentTarget
        ));
        assert!(usable_for(&arch("deepseek2"), DrafterUse::Anywhere));
    }

    /// The planner's room, the download pass and the reply ask ONE answer of
    /// what a target's drafter does: a recurrent target's grows its flow while
    /// the flow is on, and none is wanted while it is off — never `Anywhere`,
    /// which no drafter of its family passes (the planner left its 0.8B no
    /// room and no node fetched one before stage 5).
    #[test]
    fn a_recurrent_targets_drafter_is_wanted_only_while_its_flow_is_on() {
        assert_eq!(
            DrafterUse::for_target_given(false, true),
            Some(DrafterUse::Anywhere)
        );
        assert_eq!(
            DrafterUse::for_target_given(false, false),
            Some(DrafterUse::Anywhere)
        );
        assert_eq!(
            DrafterUse::for_target_given(true, true),
            Some(DrafterUse::ForARecurrentTarget)
        );
        assert_eq!(DrafterUse::for_target_given(true, false), None);
    }

    /// #541: beside a whole model a guess is charged its own read of the
    /// drafter, so the choice weighs what a guess reads against a step — not
    /// a split's size fraction, which handed Qwen2.5-14B its 3B.
    #[test]
    fn a_whole_model_guesses_with_its_largest_cheap_sibling_else_the_smallest_within_a_third() {
        const GB: u64 = 1_000_000_000;
        // Qwen2.5 siblings: size is layers × width², reads a guess's bytes.
        let held = || {
            vec![
                (
                    DrafterSize {
                        size: 19,
                        reads: 4 * GB / 10,
                    },
                    ModelId("q-0.5b-q8".into()),
                ),
                (
                    DrafterSize {
                        size: 19,
                        reads: 25 * GB / 100,
                    },
                    ModelId("q-0.5b-q4".into()),
                ),
                (
                    DrafterSize {
                        size: 66,
                        reads: 16 * GB / 10,
                    },
                    ModelId("q-1.5b-q8".into()),
                ),
                (
                    DrafterSize {
                        size: 151,
                        reads: 16 * GB / 10,
                    },
                    ModelId("q-3b-q4".into()),
                ),
            ]
        };
        let chosen = |target_reads: u64| {
            sibling_beside("", target_reads, held(), |m| Some(spec(&m.0))).map(|s| s.model_id.0)
        };
        assert_eq!(
            chosen(8 * GB).as_deref(),
            Some("q-0.5b-q4"),
            "a 14B (~8 GB a step): the 0.5B, the fewer bytes of its two copies; \
             the 1.5B and 3B read a fifth of a step"
        );
        assert_eq!(
            chosen(40 * GB).as_deref(),
            Some("q-3b-q4"),
            "a 70B (~40 GB a step): the largest within a tenth"
        );
        assert_eq!(
            chosen(2 * GB).as_deref(),
            Some("q-0.5b-q4"),
            "a 3B: nothing reads a tenth of it, so the smallest within a third"
        );
        assert_eq!(
            chosen(GB / 2),
            None,
            "a 0.5B target: nothing reads a third of it"
        );
        assert_eq!(chosen(u64::MAX), None, "an unknown step drafts nothing");
        // Llama 3.x: the family's smallest is the 1B, ~a quarter of an 8B's step
        // — measured 1.62-1.65x on the processor (#541).
        let llama = vec![
            (
                DrafterSize {
                    size: 16,
                    reads: GB,
                },
                ModelId("l-1b-q8".into()),
            ),
            (
                DrafterSize {
                    size: 84,
                    reads: 16 * GB / 10,
                },
                ModelId("l-3b-q4".into()),
            ),
        ];
        assert_eq!(
            sibling_beside("", 39 * GB / 10, llama.clone(), |m| Some(spec(&m.0)))
                .map(|s| s.model_id.0)
                .as_deref(),
            Some("l-1b-q8"),
            "an 8B: the 1B, the smallest within a third; the 3B reads 41%"
        );
        assert_eq!(
            sibling_beside("", 2 * GB, llama, |m| Some(spec(&m.0))),
            None,
            "a 3B: the 1B reads half of its step"
        );
        assert_eq!(
            sibling_beside("", 40 * GB, held(), |m| (m.0 != "q-3b-q4")
                .then(|| spec(&m.0)))
            .map(|s| s.model_id.0)
            .as_deref(),
            Some("q-1.5b-q8"),
            "one that cannot draft for the target gives way to the next"
        );
    }

    /// A whole model on the processor fetches the sibling the chooser would
    /// take were it held (#541 (b)): the cheap 0.5B for a 14B, beside a held
    /// 1.5B the chooser ranks below it — never a 3B the split's quarter rule
    /// would fetch; nothing where the held one is the pick; headers first.
    #[test]
    fn a_whole_model_fetches_the_sibling_its_chooser_would_take() {
        const GB: u64 = 1_000_000_000;
        let sized = |size, reads| DrafterSize { size, reads };
        let size_of = |m: &ModelId| match m.0.as_str() {
            "q-0.5b-q4" => Some(sized(19, 25 * GB / 100)),
            "q-3b-q4" => Some(sized(151, 19 * GB / 10)),
            _ => None,
        };
        let held = || vec![(sized(66, 16 * GB / 10), ModelId("q-1.5b-q8".into()))];
        let likely = || vec![ModelId("q-3b-q4".into()), ModelId("q-0.5b-q4".into())];
        let step = |held: Vec<(DrafterSize, ModelId)>, reads: Option<u64>| {
            sibling_acquisition_among(
                likely(),
                |_| true,
                "",
                reads,
                held,
                size_of,
                |m, _| Some(spec(&m.0)),
            )
        };
        // Qwen2.5-14B Q4_K_M reads ~8 GB a step.
        assert_eq!(
            step(held(), Some(8 * GB)),
            DrafterStep::Fetch(ModelId("q-0.5b-q4".into()))
        );
        assert_eq!(
            step(
                vec![(sized(19, 25 * GB / 100), ModelId("q-0.5b-q4-held".into()))],
                Some(8 * GB)
            ),
            DrafterStep::Nothing,
            "another copy of the held one (same size, same reads) is never worth a fetch"
        );
        assert_eq!(
            step(
                vec![(sized(19, 2 * GB / 10), ModelId("q-0.5b-q3".into()))],
                Some(8 * GB)
            ),
            DrafterStep::Nothing,
            "the held one is the pick: nothing to fetch"
        );
        assert_eq!(
            step(held(), None),
            DrafterStep::Nothing,
            "no step size: nothing"
        );
        assert_eq!(
            sibling_acquisition_among(
                likely(),
                |m| m.0 != "q-0.5b-q4",
                "",
                Some(8 * GB),
                held(),
                size_of,
                |m, _| Some(spec(&m.0)),
            ),
            DrafterStep::LearnHeaders(vec![ModelId("q-0.5b-q4".into())]),
            "a likely one's header first"
        );
        assert_eq!(
            sibling_acquisition_among(
                likely(),
                |_| true,
                "",
                Some(8 * GB),
                held(),
                size_of,
                |m, fetched| (!fetched).then(|| spec(&m.0)),
            ),
            DrafterStep::Nothing,
            "a fetch that could not draft gives way to the held one"
        );
    }

    #[test]
    fn a_drafter_on_the_card_is_chosen_before_a_larger_one_in_system_memory() {
        let sized = |size| DrafterSize {
            size,
            reads: 1_600_000_000,
        };
        let held = || {
            vec![
                (sized(19), ModelId("q-0.5b".into())),
                (sized(151), ModelId("q-3b".into())),
                (sized(66), ModelId("q-1.5b".into())),
            ]
        };
        let chosen = |on_card: &'static [&'static str]| {
            largest_that_can_draft("", 1258, DRAFTER_MAX_FRACTION, held(), |m: ModelId| {
                let place = if on_card.contains(&m.0.as_str()) {
                    DrafterPlace::Card
                } else {
                    DrafterPlace::SystemMemory
                };
                Some((spec(&m.0), place))
            })
            .map(|s| s.model_id.0)
        };
        assert_eq!(
            chosen(&["q-0.5b"]).as_deref(),
            Some("q-0.5b"),
            "the field case: only the 0.5B fits on the card beside the layers"
        );
        assert_eq!(
            chosen(&["q-0.5b", "q-1.5b"]).as_deref(),
            Some("q-1.5b"),
            "of those on the card, the largest"
        );
        assert_eq!(
            chosen(&["q-0.5b", "q-1.5b", "q-3b"]).as_deref(),
            Some("q-3b")
        );
        assert_eq!(
            chosen(&[]).as_deref(),
            Some("q-3b"),
            "none on a card: the largest in system memory, as before"
        );
        let only_the_3b = largest_that_can_draft("", 1258, DRAFTER_MAX_FRACTION, held(), |m| {
            (m.0 == "q-3b").then(|| (spec(&m.0), DrafterPlace::SystemMemory))
        });
        assert_eq!(only_the_3b.unwrap().model_id.0, "q-3b");
    }

    /// Where every drafter guesses on the processor the reply waits for each
    /// guess: the one that reads least is taken, whatever knows most (#756).
    #[test]
    fn on_a_processor_the_drafter_that_reads_least_is_chosen_and_fetched() {
        let (small, large) = ("qwen2.5-0.5b", "llama-3.2-1b");
        let of = |m: &ModelId| {
            Some(match m.0.as_str() {
                "qwen2.5-0.5b" => DrafterSize {
                    size: 19,
                    reads: 530,
                },
                _ => DrafterSize {
                    size: 67,
                    reads: 1_320,
                },
            })
        };
        let both = || {
            [large, small]
                .map(|m| ModelId(m.into()))
                .into_iter()
                .filter_map(|m| Some((of(&m)?, m)))
                .collect::<Vec<_>>()
        };
        let chosen = |place| {
            largest_that_can_draft("", 1258, DRAFTER_MAX_FRACTION, both(), |m| {
                Some((spec(&m.0), place))
            })
            .map(|s| s.model_id.0)
        };
        assert_eq!(chosen(DrafterPlace::SystemMemory).as_deref(), Some(small));
        assert_eq!(chosen(DrafterPlace::Card).as_deref(), Some(large));
        assert_eq!(chosen(DrafterPlace::Unasked).as_deref(), Some(large));

        let fetched = |place, candidate: &str, held: Option<&str>| {
            acquisition_among(
                place,
                vec![ModelId(candidate.into())],
                |_| true,
                || Some(1258),
                "",
                DRAFTER_MAX_FRACTION,
                held.map(|m| {
                    let held = of(&ModelId(m.into())).unwrap();
                    HeldDrafter {
                        size: held.size,
                        reads: held.reads,
                        line: line_rank(&ModelId(m.into()), ""),
                    }
                }),
                of,
                |m| Some(spec(&m.0)),
            )
        };
        let fetch = |m: &str| DrafterStep::Fetch(ModelId(m.into()));
        let (processor, card) = (DrafterPlace::SystemMemory, DrafterPlace::Unasked);
        assert_eq!(fetched(processor, small, Some(large)), fetch(small));
        assert_eq!(
            fetched(processor, large, Some(small)),
            DrafterStep::Nothing,
            "a larger one would be fetched and never chosen"
        );
        assert_eq!(fetched(card, large, Some(small)), fetch(large));
        assert_eq!(fetched(card, small, Some(large)), DrafterStep::Nothing);

        // One from outside the family is worth another only there.
        let outside = |words| match words {
            Words::Shared => DrafterStep::Nothing,
            Words::Spelled => fetch(small),
        };
        let step = |place| next_step_by_words(Some(Words::Spelled), place, outside);
        assert_eq!(step(processor), fetch(small));
        assert_eq!(step(card), DrafterStep::Nothing);
    }

    /// For Qwen2.5-Coder-7B (360 M by layers × width²) this node holds the 0.5B
    /// (19 M), 1.5B (66 M) and 3B (151 M), all small: the 3B is within half, so
    /// it drafts (2026-10-24 — a quarter, the rule before, chose the 1.5B, and
    /// the 3B flowed 18.1 tok/s against its 16.0 on the real link); then the
    /// 1.5B where the 3B cannot draft, the 0.5B where neither can.
    #[test]
    fn the_largest_small_drafter_within_half_its_target_is_chosen() {
        let sized = |size| DrafterSize {
            size,
            reads: 1_700_000_000,
        };
        let held = || {
            vec![
                (sized(19), ModelId("q-0.5b".into())),
                (sized(151), ModelId("q-3b".into())),
                (sized(66), ModelId("q-1.5b".into())),
            ]
        };
        let any = |m: ModelId| Some(found(&m.0));
        let chosen = largest_that_can_draft("", 360, DRAFTER_MAX_FRACTION, held(), any);
        assert_eq!(chosen.unwrap().model_id.0, "q-3b");
        let chosen = largest_that_can_draft("", 360, DRAFTER_MAX_FRACTION, held(), |m| {
            (m.0 != "q-3b").then(|| found(&m.0))
        });
        assert_eq!(chosen.unwrap().model_id.0, "q-1.5b");
        let chosen = largest_that_can_draft("", 360, DRAFTER_MAX_FRACTION, held(), |m| {
            (m.0 == "q-0.5b").then(|| found(&m.0))
        });
        assert_eq!(chosen.unwrap().model_id.0, "q-0.5b");
        assert!(largest_that_can_draft("", 360, DRAFTER_MAX_FRACTION, held(), |_| None).is_none());
        assert_eq!(
            largest_that_can_draft("", 360, 4, held(), any)
                .unwrap()
                .model_id
                .0,
            "q-1.5b",
            "SWARMLLM_DRAFTER_MAX_FRACTION=4 is the rule before"
        );
        assert!(
            largest_that_can_draft("", 30, DRAFTER_MAX_FRACTION, held(), any).is_none(),
            "nothing within half a tiny target's size"
        );
    }

    /// **A drafter that would guess on the processor reads no more a guess than
    /// a small one** (#373). The field case: Llama-3.3-70B (80 × 8192²) with
    /// Llama-3.1-8B (32 × 4096² — exactly a tenth, ~4.4 GB a guess) and
    /// Llama-3.2-3B (28 × 3072², ~1.65 GB) held. Both are within a quarter, and
    /// size first chose the 8B; landing in system memory, it guessed at 136 ms
    /// against the 3B's 60 and its replies took ~1.17x as long. On the card
    /// it is still the 8B — the rule there is unchanged.
    #[test]
    fn a_drafter_on_the_processor_reads_no_more_a_guess_than_a_small_one() {
        use crate::inference::process_pool::GuestFit;
        let target = 80 * 8192u64.pow(2);
        let held = || {
            vec![
                (
                    DrafterSize {
                        size: 32 * 4096u64.pow(2),
                        reads: 4_400_000_000,
                    },
                    ModelId("meta-llama-3.1-8b-instruct-q4-k-m".into()),
                ),
                (
                    DrafterSize {
                        size: 28 * 3072u64.pow(2),
                        reads: 1_650_000_000,
                    },
                    ModelId("llama-3.2-3b-instruct-q4-k-m".into()),
                ),
            ]
        };
        let reads_of = |m: &ModelId| {
            held()
                .into_iter()
                .find(|(_, id)| id == m)
                .map_or(u64::MAX, |(d, _)| d.reads)
        };
        let landing = |fit: GuestFit| {
            move |m: ModelId| {
                may_guess_there(fit, reads_of(&m))
                    .then(|| (spec(&m.0), DrafterPlace::of(fit).unwrap()))
            }
        };
        let chosen = |fit| {
            largest_that_can_draft("", target, DRAFTER_MAX_FRACTION, held(), landing(fit))
                .map(|s| s.model_id.0)
        };
        assert_eq!(
            chosen(GuestFit::InSystemMemory).as_deref(),
            Some("llama-3.2-3b-instruct-q4-k-m"),
            "in system memory the 8B's guesses read too much: the 3B drafts"
        );
        assert_eq!(
            chosen(GuestFit::OnCard).as_deref(),
            Some("meta-llama-3.1-8b-instruct-q4-k-m"),
            "on the card the largest within reach still drafts"
        );
        assert!(may_guess_there(
            GuestFit::InSystemMemory,
            PROCESSOR_DRAFTER_MOST_READS
        ));
        assert!(!may_guess_there(
            GuestFit::InSystemMemory,
            PROCESSOR_DRAFTER_MOST_READS + 1
        ));
        assert!(
            !may_guess_there(GuestFit::InSystemMemory, u64::MAX),
            "reads unknown is a large drafter"
        );
        assert!(may_guess_there(GuestFit::OnCard, u64::MAX));
    }

    /// A drafter reading more a guess than one fetched may is held to a
    /// quarter: Qwen2.5-7B (360 M, ~4.4 GB a guess at Q4_K_M) is within half of
    /// Qwen2.5-14B (1,258 M) and not chosen for it — the 3B is; within a quarter
    /// of a target it drafts. Reads unknown (no header) is large.
    #[test]
    fn a_large_drafter_is_held_to_a_quarter_of_its_target() {
        let held = || {
            vec![
                (
                    DrafterSize {
                        size: 360,
                        reads: 4_400_000_000,
                    },
                    ModelId("q-7b".into()),
                ),
                (
                    DrafterSize {
                        size: 151,
                        reads: 1_700_000_000,
                    },
                    ModelId("q-3b".into()),
                ),
            ]
        };
        let any = |m: ModelId| Some(found(&m.0));
        let chosen = largest_that_can_draft("", 1258, DRAFTER_MAX_FRACTION, held(), any);
        assert_eq!(chosen.unwrap().model_id.0, "q-3b");
        let chosen = largest_that_can_draft("", 1500, DRAFTER_MAX_FRACTION, held(), any);
        assert_eq!(chosen.unwrap().model_id.0, "q-7b", "360 × 4 ≤ 1,500");
        let size = |reads| DrafterSize { size: 150, reads };
        assert!(within_reach(
            &size(SMALL_DRAFTER_READS),
            300,
            DRAFTER_MAX_FRACTION
        ));
        assert!(!within_reach(
            &size(SMALL_DRAFTER_READS + 1),
            300,
            DRAFTER_MAX_FRACTION
        ));
        assert!(!within_reach(&size(u64::MAX), 300, DRAFTER_MAX_FRACTION));
        assert!(
            !within_reach(&size(1), 300, 8),
            "a small drafter is held to a tighter A/B fraction"
        );
        assert!(
            !within_reach(&size(u64::MAX), 1199, 8),
            "a tighter A/B fraction holds a large drafter too"
        );
        assert!(within_reach(&size(u64::MAX), 1200, 8));
    }

    /// The half is for a node whose graphics card is in play, where it was
    /// measured; on a node without one every drafter keeps a quarter (on the
    /// processor the 3B guessed no better than the 1.5B, at 73 ms a guess
    /// against 65).
    #[test]
    fn a_node_without_a_card_holds_every_drafter_to_a_quarter() {
        use crate::identity::Identity;
        use crate::inference::executor::ModelExecutor;
        use crate::storage::db::Database;
        let temp = tempfile::tempdir().unwrap();
        let db = Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(tokio::sync::Mutex::new(ModelExecutor::new()));
        let (state, _, _) = SharedState::new(
            crate::config::Config::default(),
            Identity::generate(),
            db,
            executor,
            None,
        );
        assert_eq!(
            small_drafter_fraction(&state),
            LARGE_DRAFTER_MAX_FRACTION,
            "no card in play"
        );
        state
            .model_process_pool
            .test_card_in_play
            .store(true, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(
            small_drafter_fraction(&state),
            drafter_max_fraction(),
            "a card in play"
        );
    }

    /// **A drafter is a model whose every part is on this disk, registered to
    /// run or not** (#717). One that lands while the card is full is registered
    /// nowhere, and an unload takes one off that list; splits then guessed with
    /// nothing. A model short of a part is still none.
    #[tokio::test(flavor = "current_thread")]
    async fn a_drafter_on_the_disk_needs_no_registration() {
        const PART: u64 = 4;
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::config::Config::default();
        config.node.data_dir = temp.path().join("data");
        let (state, _, _) = SharedState::new(
            config,
            crate::identity::Identity::generate(),
            crate::storage::db::Database::open(temp.path()).unwrap(),
            std::sync::Arc::new(tokio::sync::Mutex::new(
                crate::inference::executor::ModelExecutor::new(),
            )),
            None,
        );
        let me = state.identity.node_id().clone();
        let store = state.shard_store();
        for (name, held) in [("whole", 2u32), ("short-a-part", 1)] {
            let model = ModelId(name.into());
            state
                .model_registry
                .register_manifest(crate::types::ModelManifest {
                    id: model.clone(),
                    name: name.into(),
                    architecture: crate::types::ModelArchitecture::Llama,
                    num_layers: 22,
                    num_params_billions: 1.1,
                    quantization: crate::types::Quantization::Q8_0,
                    total_size_bytes: 2 * PART,
                    shard_count: 2,
                    shards: (0..2)
                        .map(|index| crate::types::ShardInfo {
                            index,
                            layer_range: (index * 11, index * 11 + 11),
                            size_bytes: PART,
                            hash: [9u8; 32],
                            tensors: vec![],
                        })
                        .collect(),
                    tokenizer_hash: [0u8; 32],
                    manifest_hash: [0u8; 32],
                    publisher: crate::types::NodeId([0u8; 32]),
                    publish_date: chrono::Utc::now(),
                    license: "MIT".into(),
                    mmproj: None,
                    context_length: None,
                    header: None,
                });
            state.gguf_meta.insert(
                model.clone(),
                crate::inference::split::GgufTensorMeta {
                    tensors: Default::default(),
                    tensor_data_offset: 0,
                    model_name: None,
                    head_count: 32,
                    head_count_kv: 4,
                    block_count: 22,
                    embedding_length: 2048,
                    head_dim: 64,
                    rope_dim: 64,
                    rope_freq_base: 10_000.0,
                    rms_norm_eps: 1e-5,
                    expert_count: 0,
                    expert_used_count: 0,
                    architecture: "llama".into(),
                    context_length: 2048,
                    pooling_type: 0,
                    kv_layout: None,
                    unbuilt_part: None,
                    turned: false,
                    shared_kv_layers: 0,
                },
            );
            for index in 0..held {
                let path = store.shard_path(&model, index);
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(&path, vec![0u8; PART as usize]).unwrap();
                state.model_registry.record_shard_holder(
                    crate::types::ShardId {
                        model_id: model.clone(),
                        index,
                    },
                    me.clone(),
                );
            }
        }
        let whole = ModelId("whole".into());
        assert!(
            !state.has_complete_split_model(&whole),
            "fixture: registered nowhere"
        );
        let listed: Vec<ModelId> = held_whole_sized(&state)
            .into_iter()
            .map(|(_, m)| m)
            .collect();
        assert_eq!(listed, vec![whole.clone()]);
        assert!(state.holds_whole_here(&whole));
        std::fs::remove_file(store.shard_path(&whole, 1)).unwrap();
        assert!(
            !state.holds_whole_here(&whole),
            "a part whose file is gone is not held"
        );
    }

    /// A sibling for a whole model on a card is chosen and fetched only within
    /// the room its worker reported (#541 (a)): one whose header is unknown is
    /// never taken there, and where no card room is reported — the processor —
    /// any sibling is, its worker charging what it holds.
    #[test]
    fn a_sibling_for_a_card_must_fit_the_room_its_worker_reported() {
        const MIB: u64 = 1024 * 1024;
        assert!(fits_the_room(None, || None), "the processor: any");
        assert!(fits_the_room(Some(900 * MIB), || Some(596 * MIB)));
        assert!(fits_the_room(Some(900 * MIB), || Some(900 * MIB)));
        assert!(!fits_the_room(Some(900 * MIB), || Some(900 * MIB + 1)));
        assert!(!fits_the_room(Some(900 * MIB), || None), "no header");
    }

    /// The live node holds Qwen2.5-0.5B as fp16, Q8_0 and Q4_K_M — one model, one
    /// size — and name order gave the fp16 (2026-10-14): the same guesses for the
    /// most bytes read. The copy that reads the fewest drafts.
    #[test]
    fn of_two_copies_of_one_model_the_one_reading_fewer_bytes_drafts() {
        let held = vec![
            (
                DrafterSize {
                    size: 19,
                    reads: 988_000_000,
                },
                ModelId("qwen2.5-0.5b-instruct-fp16".into()),
            ),
            (
                DrafterSize {
                    size: 19,
                    reads: 531_000_000,
                },
                ModelId("qwen2.5-0.5b-instruct-q8-0".into()),
            ),
            (
                DrafterSize {
                    size: 19,
                    reads: u64::MAX,
                },
                ModelId("qwen2.5-0.5b-a-no-header".into()),
            ),
        ];
        let chosen =
            largest_that_can_draft("", 360, DRAFTER_MAX_FRACTION, held, |m| Some(found(&m.0)));
        assert_eq!(chosen.unwrap().model_id.0, "qwen2.5-0.5b-instruct-q8-0");
    }

    /// A model's release line is its id less the quantisation and the size.
    #[test]
    fn a_release_line_is_the_id_less_its_size_and_quantisation() {
        for (id, line) in [
            ("qwen2.5-14b-instruct-q4-k-m", "qwen2.5-instruct"),
            ("qwen2.5-3b-instruct-q4-k-m", "qwen2.5-instruct"),
            ("qwen2.5-0.5b-instruct-fp16", "qwen2.5-instruct"),
            ("qwen2.5-0.5b-instruct-q8-0", "qwen2.5-instruct"),
            ("qwen2.5-coder-1.5b-instruct-q8-0", "qwen2.5-coder-instruct"),
            ("qwen2.5-coder-3b-instruct-q4-k-m", "qwen2.5-coder-instruct"),
            ("qwen2.5-coder-7b-instruct-q4-k-m", "qwen2.5-coder-instruct"),
            (
                "meta-llama-3.1-8b-instruct-q4-k-m",
                "meta-llama-3.1-instruct",
            ),
            ("qwen3-30b-a3b-q4-k-m", "qwen3-a3b"),
        ] {
            assert_eq!(release_line(&ModelId(id.into())), line, "{id}");
        }
    }

    /// Of two drafters the same size, the GENERAL one drafts, for a general
    /// target and a coder one alike ([`line_rank`]) — Qwen2.5-3B-Instruct for
    /// Qwen2.5-14B-Instruct took the target's first choice 0.784 of the time in
    /// chat against Qwen2.5-Coder-3B's 0.745 (2026-10-29); for
    /// Qwen2.5-Coder-7B-Instruct the general 0.5B 0.644 on prose against the
    /// coder 0.5B's 0.571, code level (2026-11-26). The line breaks a tie in
    /// size, never more: a LARGER drafter of another line still drafts. It comes
    /// before the bytes read: those choose between copies of ONE model.
    #[test]
    fn of_two_drafters_the_same_size_the_general_one_drafts() {
        let sized = |size, reads| DrafterSize { size, reads };
        let general_3b = "qwen2.5-3b-instruct-q4-k-m";
        let coder_3b = "qwen2.5-coder-3b-instruct-q4-k-m";
        let general_1_5b = "qwen2.5-1.5b-instruct-q8-0";
        let held = || {
            vec![
                (sized(151, 1_900), ModelId(coder_3b.into())),
                (sized(151, 2_000), ModelId(general_3b.into())),
                (sized(66, 1_600), ModelId(general_1_5b.into())),
            ]
        };
        let any = |m: ModelId| Some(found(&m.0));
        let for_target = |target: &str, held| {
            largest_that_can_draft(
                &release_line(&ModelId(target.into())),
                1258,
                DRAFTER_MAX_FRACTION,
                held,
                any,
            )
            .unwrap()
            .model_id
            .0
        };
        assert_eq!(
            for_target("qwen2.5-14b-instruct-q4-k-m", held()),
            general_3b,
            "the target's line, though it reads more a guess"
        );
        assert_eq!(
            for_target("qwen2.5-coder-14b-instruct-q4-k-m", held()),
            general_3b,
            "a coder target too: the general line agrees with it more on prose"
        );
        let without_the_general_3b = held()
            .into_iter()
            .filter(|(_, m)| m.0 != general_3b)
            .collect();
        assert_eq!(
            for_target("qwen2.5-14b-instruct-q4-k-m", without_the_general_3b),
            coder_3b,
            "a larger drafter of another line still drafts"
        );
        // The 0.5B pair, both Q8_0 — ids that end in a two-token tag, `q8-0`.
        let general_0_5b = "qwen2.5-0.5b-instruct-q8-0";
        let small = || {
            vec![
                (
                    sized(30, 500),
                    ModelId("qwen2.5-coder-0.5b-instruct-q8-0".into()),
                ),
                (sized(30, 520), ModelId(general_0_5b.into())),
            ]
        };
        assert_eq!(
            for_target("qwen2.5-14b-instruct-q4-k-m", small()),
            general_0_5b
        );
        assert_eq!(
            for_target("qwen2.5-coder-7b-instruct-q4-k-m", small()),
            general_0_5b,
            "the pair measured on the coder 7B, though the coder copy reads less a guess"
        );
    }

    /// The rank itself: general before coder whatever the target, then the
    /// target's own line — so a general target keeps its order of before.
    #[test]
    fn a_line_ranks_general_before_coder_then_the_targets_own() {
        let id = |s: &str| ModelId(s.into());
        let general = release_line(&id("qwen2.5-14b-instruct-q4-k-m"));
        let coder = release_line(&id("qwen2.5-coder-7b-instruct-q4-k-m"));
        let g05 = id("qwen2.5-0.5b-instruct-q8-0");
        let c05 = id("qwen2.5-coder-0.5b-instruct-q8-0");
        assert!(line_rank(&g05, &general) < line_rank(&c05, &general));
        assert!(line_rank(&g05, &coder) < line_rank(&c05, &coder));
        let math = id("qwen2.5-math-1.5b-instruct-q8-0");
        assert!(
            line_rank(&g05, &general) < line_rank(&math, &general),
            "another general-ranked line still loses to the target's own"
        );
        // Every small Qwen2.5 id the live node held on 2026-11-26, each quant spelling (gotcha #991).
        for (held, coder) in [
            ("qwen2.5-0.5b-instruct-f16", false),
            ("qwen2.5-0.5b-instruct-fp16", false),
            ("qwen2.5-0.5b-instruct-iq4-xs", false),
            ("qwen2.5-0.5b-instruct-q4-k-m", false),
            ("qwen2.5-0.5b-instruct-q8-0", false),
            ("qwen2.5-1.5b-instruct-q8-0", false),
            ("qwen2.5-3b-instruct-q4-k-m", false),
            ("qwen2.5-coder-0.5b-instruct-q8-0", true),
            ("qwen2.5-coder-1.5b-instruct-q8-0", true),
            ("qwen2.5-coder-3b-instruct-q4-k-m", true),
        ] {
            assert_eq!(is_a_coder_line(&release_line(&id(held))), coder, "{held}");
        }
    }

    /// A node holding a coder drafter fetches the general one the same size,
    /// for a general target and a coder one alike; one holding the general
    /// drafter fetches nothing the same size — and none fetches another copy of
    /// what it holds ([`line_rank`]).
    #[test]
    fn a_general_drafter_is_fetched_beside_a_coder_one_the_same_size() {
        let id = |s: &str| ModelId(s.into());
        let general_3b = "qwen2.5-3b-instruct-q4-k-m";
        let coder_3b_q8 = "qwen2.5-coder-3b-instruct-q8-0";
        let likely = || vec![id(general_3b), id(coder_3b_q8)];
        let size = |m: &ModelId| {
            Some(DrafterSize {
                size: 151,
                reads: if m.0 == general_3b { 1_900 } else { 3_300 },
            })
        };
        let can_draft = |m: ModelId| Some(spec(&m.0));
        let every = |_: &ModelId| true;
        let held = |drafter: &str, target_line: &str| {
            Some(HeldDrafter {
                size: 151,
                reads: 1_000,
                line: line_rank(&id(drafter), target_line),
            })
        };
        let coder_3b = "qwen2.5-coder-3b-instruct-q4-k-m";
        for target in [
            "qwen2.5-14b-instruct-q4-k-m",
            "qwen2.5-coder-14b-instruct-q4-k-m",
        ] {
            let line = release_line(&id(target));
            assert_eq!(
                acquisition_among(
                    DrafterPlace::Unasked,
                    likely(),
                    every,
                    || Some(1258),
                    &line,
                    2,
                    held(coder_3b, &line),
                    size,
                    can_draft
                ),
                DrafterStep::Fetch(id(general_3b)),
                "{target}, the coder 3B held: the general one"
            );
            assert_eq!(
                acquisition_among(
                    DrafterPlace::Unasked,
                    likely(),
                    every,
                    || Some(1258),
                    &line,
                    2,
                    held(general_3b, &line),
                    size,
                    can_draft
                ),
                DrafterStep::Nothing,
                "{target}, the general 3B held: nothing the same size, the coder one least of all"
            );
            assert_eq!(
                acquisition_among(
                    DrafterPlace::Unasked,
                    vec![id(coder_3b_q8)],
                    every,
                    || Some(1258),
                    &line,
                    2,
                    held(coder_3b, &line),
                    size,
                    can_draft
                ),
                DrafterStep::Nothing,
                "{target}, the coder 3B held: its Q8_0 copy is never worth a fetch"
            );
        }
    }

    /// Layers × width² sized Qwen3-30B-A3B at 201 M — under a quarter's reach of
    /// Qwen3-1.7B's 117 M — so no sibling ever drafted for it (2026-10-13). Its
    /// experts are counted now; a dense model's size does not move.
    #[test]
    fn a_mixture_of_experts_is_sized_with_all_its_experts() {
        // 48 × 2048², holding 8.5× what a token reads at Q2_K (the live node's
        // header: 232.3 MB a layer stored, 27.3 MB read).
        let moe = size_counting_experts(201_326_592, Some(232_300_000.0), Some(27_300_000.0));
        assert!(
            117_440_512 * LARGE_DRAFTER_MAX_FRACTION <= moe,
            "Qwen3-1.7B can draft: {moe}"
        );
        assert_eq!(
            size_counting_experts(360, Some(5.0), Some(5.0)),
            360,
            "dense: unchanged"
        );
        assert_eq!(
            size_counting_experts(360, None, None),
            360,
            "unknown: unchanged"
        );
    }

    fn meta(tokens: &[&str], types: &[i32]) -> crate::inference::split::GgufTokenizerMeta {
        crate::inference::split::GgufTokenizerMeta {
            vocab: tokens.iter().map(|t| t.to_string()).collect(),
            token_types: types.to_vec(),
            ..Default::default()
        }
    }

    /// Qwen2.5-Coder-7B and Qwen2.5-0.5B: the same list, the 7B's padded with
    /// unused `[PAD…]` entries.
    /// A model of another vocabulary guesses only where it spells enough of the
    /// target's words the same (#752) — and one of the target's own always
    /// comes first, whatever its size.
    #[test]
    fn a_drafter_from_outside_the_family_comes_second_and_must_spell_the_words() {
        let target = meta(&["the", "cat", "sat", "mat", "dog"], &[1; 5]);
        let speaks = meta(&["dog", "the", "xx"], &[1; 3]);
        assert_eq!(compatible_vocabularies(&target, &speaks), None);
        assert_eq!(
            spelled_alike(&target, &speaks),
            Some(5),
            "every word is read"
        );
        let foreign = meta(&["un", "deux", "trois"], &[1; 3]);
        assert_eq!(spelled_alike(&target, &foreign), None);
        assert_eq!(spelled_alike(&meta(&[], &[]), &speaks), None);

        let id = |s: &str| ModelId(s.into());
        assert!(may_guess_as(&id("anything-7b-q4-k-m"), Words::Shared));
        assert!(may_guess_as(
            &id("llama-3.2-1b-instruct-q8-0"),
            Words::Spelled
        ));
        assert!(may_guess_as(
            &id("qwen2.5-0.5b-instruct-q8-0"),
            Words::Spelled
        ));
        assert!(!may_guess_as(
            &id("qwen2.5-coder-0.5b-instruct-q8-0"),
            Words::Spelled
        ));
        assert!(!may_guess_as(&id("anything-7b-q4-k-m"), Words::Spelled));

        assert_eq!(own_words_first(Some), Some(Words::Shared));
        assert_eq!(
            own_words_first(|w| (w == Words::Spelled).then_some(w)),
            Some(Words::Spelled)
        );
        let mut outside = spec("other");
        assert_eq!(outside.spelled_for(), None);
        outside.words = Words::Spelled;
        assert_eq!(outside.spelled_for(), Some(id("target")));
    }

    /// A model from outside the family is fetched only where the family offers
    /// nothing and nothing is held; one held keeps the family's own coming.
    #[test]
    fn a_drafter_from_outside_the_family_is_fetched_only_where_there_is_no_other() {
        let step = |own: Option<&str>| {
            let own = own.map(|m| DrafterStep::Fetch(ModelId(m.into())));
            move |words| match words {
                Words::Shared => own.clone().unwrap_or(DrafterStep::Nothing),
                Words::Spelled => DrafterStep::Fetch(ModelId("outside".into())),
            }
        };
        let fetch = |m: &str| DrafterStep::Fetch(ModelId(m.into()));
        assert_eq!(
            next_step_by_words(None, DrafterPlace::Unasked, step(Some("own"))),
            fetch("own")
        );
        assert_eq!(
            next_step_by_words(None, DrafterPlace::Unasked, step(None)),
            fetch("outside")
        );
        for held in [Words::Shared, Words::Spelled] {
            assert_eq!(
                next_step_by_words(Some(held), DrafterPlace::Unasked, step(None)),
                DrafterStep::Nothing
            );
            assert_eq!(
                next_step_by_words(Some(held), DrafterPlace::Unasked, step(Some("own"))),
                fetch("own")
            );
        }
    }

    #[test]
    fn a_list_padded_with_unused_entries_is_the_same_vocabulary() {
        let target = meta(&["a", "b", "c", "[PAD3]", "[PAD4]"], &[1, 1, 3, 5, 5]);
        let drafter = meta(&["a", "b", "c"], &[1, 1, 3]);
        assert_eq!(compatible_vocabularies(&target, &drafter), Some(3));
        // And the other way round: the drafter padded, the target not.
        assert_eq!(compatible_vocabularies(&drafter, &target), Some(5));
    }

    #[test]
    fn a_different_or_meaningfully_longer_list_is_not() {
        let target = meta(&["a", "b", "c"], &[1, 1, 1]);
        assert_eq!(
            compatible_vocabularies(&target, &meta(&["a", "x", "c"], &[1, 1, 1])),
            None,
            "a token differs"
        );
        assert_eq!(
            compatible_vocabularies(&meta(&["a", "b", "c", "d"], &[1, 1, 1, 1]), &target),
            None,
            "the extra entry is a real token the drafter cannot guess or read"
        );
        assert_eq!(
            compatible_vocabularies(&meta(&["a", "b", "c", "d"], &[]), &target),
            None,
            "no token types: the extra entry cannot be shown unused"
        );
    }

    /// The rounds keep 0.4 and the stream guesses a chunk whole unless a knob
    /// says otherwise; 0 or a word is "no floor" / the default, as before.
    #[test]
    fn the_stream_guesses_a_chunk_whole_and_the_rounds_keep_their_floor() {
        assert_eq!(confidence_floor_from(None, 0.4), Some(0.4));
        assert_eq!(confidence_floor_from(None, 0.0), None);
        assert_eq!(confidence_floor_from(Some(" 0.4 ".into()), 0.0), Some(0.4));
        assert_eq!(confidence_floor_from(Some("0".into()), 0.4), None);
        assert_eq!(confidence_floor_from(Some("high".into()), 0.4), Some(0.4));
        if std::env::var_os("SWARMLLM_STREAM_DRAFT_CONFIDENCE").is_none() {
            assert_eq!(stream_confidence_floor(), None);
        }
        if std::env::var_os("SWARMLLM_DRAFT_CONFIDENCE").is_none() {
            assert_eq!(draft_confidence_floor(), Some(0.4));
        }
    }

    #[test]
    fn a_round_that_kept_nothing_trusts_only_what_it_read() {
        let mut d = drafter(&[1, 2]);
        d.push(&[5]);
        d.open = Some((3, 4));
        d.settle(0);
        assert_eq!(d.valid(), 3);
    }

    /// A prompt read ahead leaves only the first reply token for round one —
    /// and marking it read BEFORE that token is pushed is what makes it so.
    #[test]
    fn a_prompt_read_ahead_leaves_round_one_only_the_first_reply_token() {
        let mut d = drafter(&[1, 2, 3, 4]);
        d.prompt_read();
        d.push(&[9]);
        assert_eq!(d.valid(), 4);
        assert_eq!(&d.seq[d.valid..], &[9]);
    }

    /// With no read-ahead (a cold start), reading the prompt once the first
    /// reply token is pushed reads exactly the prompt — the state a read-ahead
    /// leaves — and never that token, from whose logits round one guesses: a
    /// read of the whole sequence leaves the first call nothing to read.
    #[test]
    fn a_cold_starts_prompt_read_leaves_round_one_only_the_first_reply_token() {
        let mut d = drafter(&[1, 2, 3, 4]);
        d.push(&[9]);
        assert_eq!(d.unread_before_the_last(), Some((0, vec![1, 2, 3, 4])));
        // What `read_up_to_the_last` records once the worker answered.
        d.valid = 4;
        assert_eq!(&d.seq[d.valid..], &[9]);
        assert_eq!(d.unread_before_the_last(), None, "read twice");
        // After a read-ahead there is nothing left to read either.
        let mut ahead = drafter(&[1, 2, 3, 4]);
        ahead.prompt_read();
        ahead.push(&[9]);
        assert_eq!(ahead.unread_before_the_last(), None);
        assert_eq!(drafter(&[]).unread_before_the_last(), None);
    }

    /// #704: a reply written on beside the read leaves the drafter exactly the
    /// tokens written meanwhile, all but the last — and marking the read AFTER
    /// they were pushed would have called them read, so its next guesses would
    /// follow a reply it never saw.
    #[test]
    fn what_was_written_beside_the_read_is_what_the_drafter_reads_next() {
        let mut d = drafter(&[1, 2, 3, 4]);
        d.prompt_read();
        d.push(&[9, 8, 7]);
        assert_eq!(d.unread_before_the_last(), Some((4, vec![9, 8])));
        // And only what its vocabulary has a row for: the target's may be longer.
        assert!(d.has_rows_for(&[9, 8]).is_ok());
        assert!(d.has_rows_for(&[9, d.spec.reads]).is_err());
    }

    fn flagged_release(flag: std::sync::Arc<std::sync::atomic::AtomicBool>) -> Release {
        Box::new(move || {
            Box::pin(async move { flag.store(true, std::sync::atomic::Ordering::SeqCst) })
        })
    }

    /// A read-ahead nobody waits for — the prompt pass failed, or the request
    /// fell back to another loop — is left to FINISH (aborting it part-way
    /// through a load abandons a spawning worker) and then releases the
    /// request's cache on the drafter's worker, which the request's own
    /// release may have missed.
    #[tokio::test]
    async fn a_read_ahead_nobody_waits_for_finishes_then_releases_the_cache() {
        use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
        use std::sync::Arc;
        let released = Arc::new(AtomicBool::new(false));
        let finished = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let (go, wait) = tokio::sync::oneshot::channel::<()>();
        let done = finished.clone();
        let ra = ReadAhead::new(
            tokio::spawn(async move {
                let _ = wait.await;
                done.store(true, SeqCst);
                Ok(Vec::new())
            }),
            stop.clone(),
            flagged_release(released.clone()),
        );
        assert!(!stop.load(SeqCst));
        drop(ra);
        assert!(
            stop.load(SeqCst),
            "a read nobody waits for is told to stop (#704)"
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        assert!(
            !released.load(SeqCst),
            "not while its call is still running"
        );
        go.send(()).unwrap();
        for _ in 0..100 {
            if released.load(SeqCst) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(
            finished.load(SeqCst),
            "the call ran to its end, not aborted"
        );
        assert!(released.load(SeqCst), "and the cache it left was released");
    }

    /// The path that uses the read-ahead waits for it and releases nothing —
    /// the reply's own cache is the drafter's from then on.
    #[tokio::test]
    async fn a_read_ahead_that_was_waited_for_releases_nothing() {
        use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
        let released = std::sync::Arc::new(AtomicBool::new(false));
        let ra = ReadAhead::new(
            tokio::spawn(async { Ok(vec![7]) }),
            Default::default(),
            flagged_release(released.clone()),
        );
        assert!(matches!(ra.finish().await, Some(Ok(Ok(ref t))) if t == &vec![7]));
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        assert!(!released.load(SeqCst));
    }
    /// An attempt's drafter releases its cache when the attempt ends, however
    /// it ends — the request's own release no longer reaches it, since the
    /// cache is keyed by the attempt ([`draft_key`]).
    #[tokio::test]
    async fn an_attempts_drafter_releases_its_cache_when_dropped() {
        use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
        let released = std::sync::Arc::new(AtomicBool::new(false));
        let d = EngineDrafter::new(
            DrafterSpec {
                model_id: ModelId("d".into()),
                layer_range: (0, 24),
                reads: 1000,
                words: Words::Shared,
                guesses_for: ModelId("target".into()),
                recurrent: false,
            },
            draft_key(),
            vec![1, 2, 3],
            flagged_release(released.clone()),
            Requester::Owner,
        );
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        assert!(!released.load(SeqCst), "not while the attempt is running");
        drop(d);
        for _ in 0..100 {
            if released.load(SeqCst) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert!(released.load(SeqCst));
    }

    /// Two attempts at one request never share a drafter cache.
    #[test]
    fn every_attempt_gets_its_own_drafter_key() {
        assert_ne!(draft_key(), draft_key());
    }

    /// The fetch is decided only once every likely candidate's header is
    /// here — two learned a pass, largest first — and then it is the largest
    /// that can draft, within half the target: a 1.5B before a 0.5B, a
    /// model the vocabulary check refuses passed over, one too big skipped.
    #[test]
    fn a_drafter_is_fetched_only_once_every_likely_header_is_here() {
        let id = |s: &str| ModelId(s.into());
        let likely = || vec![id("3b"), id("1.5b"), id("0.5b"), id("other-vocab")];
        let size = |m: &ModelId| {
            let size = match m.0.as_str() {
                "3b" => 264,
                "1.5b" => 50,
                "0.5b" => 19,
                "other-vocab" => 60,
                _ => return None,
            };
            Some(DrafterSize { size, reads: size })
        };
        let can_draft = |m: ModelId| {
            (m.0 != "other-vocab").then_some(DrafterSpec {
                model_id: m,
                layer_range: (0, 24),
                reads: 151_936,
                words: Words::Shared,
                guesses_for: ModelId("target".into()),
                recurrent: false,
            })
        };
        let only = |have: &'static [&'static str]| move |m: &ModelId| have.contains(&m.0.as_str());
        assert_eq!(
            acquisition_among(
                DrafterPlace::Unasked,
                likely(),
                only(&[]),
                || Some(360),
                "",
                DRAFTER_MAX_FRACTION,
                None,
                size,
                can_draft
            ),
            DrafterStep::LearnHeaders(vec![id("3b"), id("1.5b")]),
            "the largest two first"
        );
        assert_eq!(
            acquisition_among(
                DrafterPlace::Unasked,
                likely(),
                only(&["3b", "1.5b"]),
                || Some(360),
                "",
                DRAFTER_MAX_FRACTION,
                None,
                size,
                can_draft
            ),
            DrafterStep::LearnHeaders(vec![id("0.5b"), id("other-vocab")]),
            "a later header could still name a better one: not yet"
        );
        let every = only(&["3b", "1.5b", "0.5b", "other-vocab"]);
        assert_eq!(
            acquisition_among(
                DrafterPlace::Unasked,
                likely(),
                every,
                || Some(360),
                "",
                DRAFTER_MAX_FRACTION,
                None,
                size,
                can_draft
            ),
            DrafterStep::Fetch(id("1.5b")),
            "the 3B is more than half; the other vocabulary cannot draft"
        );
        assert_eq!(
            acquisition_among(
                DrafterPlace::Unasked,
                likely(),
                every,
                || None,
                "",
                DRAFTER_MAX_FRACTION,
                None,
                size,
                can_draft
            ),
            DrafterStep::Nothing,
            "no header for the target: no size to judge against"
        );
        assert_eq!(
            acquisition_among(
                DrafterPlace::Unasked,
                vec![id("3b")],
                only(&["3b"]),
                || Some(360),
                "",
                DRAFTER_MAX_FRACTION,
                None,
                size,
                can_draft
            ),
            DrafterStep::Nothing
        );
    }

    /// A node holding a drafter fetches a LARGER one that can draft (#331): a
    /// 0.5B held, the 1.5B is fetched; a 1.5B held, nothing — neither another
    /// copy of the same size (a Q4 of the 1.5B reads fewer bytes a guess, which
    /// a flow turns into waiting) nor the 3B, past the size rule. Every likely
    /// header is still learned first.
    #[test]
    fn a_node_holding_a_drafter_fetches_only_a_larger_one() {
        let id = |s: &str| ModelId(s.into());
        let likely = || vec![id("3b"), id("1.5b-q8"), id("1.5b-q4")];
        let size = |m: &ModelId| {
            let (size, reads) = match m.0.as_str() {
                "3b" => (264, 2_000),
                "1.5b-q8" => (66, 1_600),
                "1.5b-q4" => (66, 900),
                _ => return None,
            };
            Some(DrafterSize { size, reads })
        };
        let can_draft = |m: ModelId| {
            Some(DrafterSpec {
                model_id: m,
                layer_range: (0, 28),
                reads: 151_936,
                words: Words::Shared,
                guesses_for: ModelId("target".into()),
                recurrent: false,
            })
        };
        let headers =
            |have: &'static [&'static str]| move |m: &ModelId| have.contains(&m.0.as_str());
        let every = headers(&["3b", "1.5b-q8", "1.5b-q4"]);
        // A copy's line ranks as the model it copies ([`line_rank`]).
        let the_same_line = line_rank(&id("1.5b-q8"), "");
        let held_0_5b = Some(HeldDrafter {
            size: 19,
            reads: 1_000,
            line: the_same_line,
        });
        assert_eq!(
            acquisition_among(
                DrafterPlace::Unasked,
                likely(),
                headers(&["3b"]),
                || Some(360),
                "",
                4,
                held_0_5b,
                size,
                can_draft
            ),
            DrafterStep::LearnHeaders(vec![id("1.5b-q8"), id("1.5b-q4")]),
            "a held drafter does not skip the headers"
        );
        assert_eq!(
            acquisition_among(
                DrafterPlace::Unasked,
                likely(),
                every,
                || Some(360),
                "",
                4,
                held_0_5b,
                size,
                can_draft
            ),
            DrafterStep::Fetch(id("1.5b-q4")),
            "larger than the 0.5B held; of its two copies the one reading less"
        );
        assert_eq!(
            acquisition_among(
                DrafterPlace::Unasked,
                likely(),
                every,
                || Some(360),
                "",
                4,
                Some(HeldDrafter {
                    size: 66,
                    reads: 1_000,
                    line: the_same_line
                }),
                size,
                can_draft
            ),
            DrafterStep::Nothing,
            "a 1.5B held: a copy of the same size is never worth a fetch"
        );
        assert_eq!(
            acquisition_among(
                DrafterPlace::Unasked,
                likely(),
                every,
                || Some(360),
                "",
                4,
                None,
                size,
                can_draft
            ),
            DrafterStep::Fetch(id("1.5b-q4")),
            "control: nothing held, the same choice"
        );
    }

    /// The held drafter is kept on every answer, and so is the one being
    /// fetched — the replacement arrives beside the drafter it replaces.
    #[test]
    fn an_answer_keeps_the_drafter_held_while_a_better_one_comes() {
        let id = |s: &str| ModelId(s.into());
        let answer = |next| DrafterToAcquire {
            held: Some(id("0.5b")),
            next,
        };
        for next in [
            DrafterStep::LearnHeaders(vec![id("1.5b")]),
            DrafterStep::Fetch(id("1.5b")),
            DrafterStep::Nothing,
        ] {
            assert!(answer(next.clone()).keeps(&id("0.5b")), "{next:?}");
        }
        let fetching = answer(DrafterStep::Fetch(id("1.5b")));
        assert!(fetching.keeps(&id("1.5b")));
        assert_eq!(fetching.fetching(), Some(&id("1.5b")));
        assert!(!fetching.keeps(&id("3b")));
        let learning = answer(DrafterStep::LearnHeaders(vec![id("3b")]));
        assert!(
            !learning.keeps(&id("3b")),
            "a header being learned keeps no parts"
        );
        assert_eq!(learning.headers_to_learn(), &[id("3b")]);
        let replaced = DrafterToAcquire {
            held: Some(id("1.5b")),
            next: DrafterStep::Nothing,
        };
        assert!(
            !replaced.keeps(&id("0.5b")),
            "once the 1.5B is held and chosen, the 0.5B is no longer the drafter's"
        );
    }
}
