//! A small model of a whole model's family, held whole beside it in the same
//! worker and guessing for it (#541).
//!
//! A whole model run here guessed with the conversation's n-grams, and with
//! its own guess head (#425) or a block drafter (#428) only for files that
//! carry one: Qwen2.5, Qwen3, Llama 3.x and Gemma wrote one token a step
//! wherever their text was new. A small sibling of the same vocabulary drafts
//! for a SPLIT in a worker of its own (`pipeline::engine_drafter`); here it
//! drafts in the target's worker, as llama.cpp's server loads `--model-draft`
//! into the target's process and vLLM runs a draft model in the target's
//! worker. A second process would not do on the processor: its pool's threads
//! spin before they sleep (the vendored `rayon-core`) and take cores the
//! target's check needs.
//!
//! The drafter is chosen by the daemon (`engine_drafter::beside_a_whole_model`,
//! carried by `IpcGenerate::sibling_drafter`), loaded from its own parts by the
//! worker (`model_worker::attach_sibling_drafter`) and attached here, which
//! charges it to this model's conversation budget: its weights and its cache
//! to [`SIBLING_MOST_POSITIONS`]. Its cache is a store of its own, which the
//! target's admission never reads: what it may hold is already charged.
//! `model_worker::SiblingGuesses` asks it for guesses.
//!
//! **It LENDS room, it does not keep it** (#541 (c)). A block drafter is held
//! to one conversation of the whole context beside it — it is the file's, and
//! reloading it is not cheap. A sibling is a small model read from its own
//! parts in a second, so it takes only room nobody is promised: beside the
//! conversations held now and one of half the context
//! ([`SIBLING_LEAVES_CONTEXT_OVER`]), and a prompt that would not fit beside it
//! gets its room back ([`SplitModel::give_back_the_lent_room`], asked by the
//! worker's admission) — attached again at the next reply it fits beside. Held
//! to the whole context, an 8 GB card's 7B — the commonest consumer pairing —
//! never had one at the default 8,192 positions (176 MB short), and gave up
//! 1.41-1.63x on code. A model serving runs of itself for a split keeps the
//! whole-context rule ([`ConversationsHold::serving_runs`]): a view's
//! admission cannot ask its root's sibling for the room. Prior art: Nightjar
//! (arXiv 2512.22420) takes the draft model off the card under load to give
//! its memory to the cache, where vLLM keeps a draft resident even with
//! speculation off; PyTorch's caching allocator frees what it keeps and asks
//! once more before an out-of-memory; SGLang retracts requests for room.
//!
//! **Beside a card/processor split it sits on the processor** (#541 (i),
//! [`SiblingSeat::OnTheProcessor`]): a whole model too large for its card runs
//! most of a step on the processor — Llama 3.3 70B with 18 of 80 layers on a
//! 3060 wrote 1.1 tokens a second guessing with n-grams alone, ~1.02 a round —
//! where a 1B of its family guesses in a few percent of that step. It is
//! charged to the machine's memory (the split's second budget, #262) and
//! reported as the room there (`WorkerMsg::CardBeside`), and where the card's
//! own guesses (`hybrid::processor_run`, `RunStandIn`) are offered too, each
//! round goes to whichever writes faster (`model_worker::LocalSpec`).
//! Prior art: llama.cpp places its draft model apart from a partly offloaded
//! target (`--device-draft`, `--gpu-layers-draft`), and tries its drafters in a
//! fixed order, the first that drafts taking the round (`common/speculative.cpp`,
//! master `0bc838c7`) — no pace weighed; prima.cpp's home cluster took Llama 3.3
//! 70B from 674 to 442 ms a token with speculation (arXiv 2504.08791); a
//! Qwen3.6-35B-A3B with experts on the processor went from 38.3 to 15.9 tok/s
//! with a 0.8B draft, the drafted check computing every expert — which the
//! measured pace (#541 (h)) refuses, never a fixed bar.

use super::kv_cache::KvHome;
use crate::inference::split::{KvCacheStore, SplitModel};
use crate::types::ModelId;

/// A lending sibling leaves room beside it for a conversation of its target's
/// context over this (#541 (c)): 2, half — 4,096 of the default 8,192, where
/// an 8 GB card's Coder-7B was measured guessing with its 0.5B at 1.41-1.63x
/// on code (12-03). Longer prompts take the sibling's room back.
pub(crate) const SIBLING_LEAVES_CONTEXT_OVER: usize = 2;

/// What a whole model's conversations hold in the memory its caches live in
/// when a sibling is offered (#541 (c)) — read off the worker's stores
/// (`model_worker::conversations_hold`) after the reply's own admission, so its
/// promise is in it. A REQUIRED argument of every room question a sibling is
/// asked ([`SplitModel::sibling_beside`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ConversationsHold {
    /// The caches allocated there.
    pub(crate) live: u64,
    /// What admitted prompts were promised there and have not allocated yet.
    pub(crate) promised: u64,
    /// Saved prompts there, which an admission may evict.
    pub(crate) cached: u64,
    /// Does this model serve runs of itself for a split (views,
    /// `split::view`)? A view's admission cannot ask its root's sibling for
    /// room, so the root's sibling keeps the whole-context rule.
    pub(crate) serving_runs: bool,
}

/// The room a sibling is weighed against beside its target, and what it must
/// leave of it ([`SplitModel::sibling_beside`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SiblingBeside {
    /// The conversation budget; `None` (unknown) refuses nothing.
    budget: Option<u64>,
    /// What the sibling must leave of it for conversations.
    keeps: u64,
}

impl SiblingBeside {
    /// How far `held` is over the budget: what saved prompts give up for it.
    pub(super) fn over_by(self, held: u64) -> u64 {
        self.budget.map_or(0, |b| held.saturating_sub(b))
    }

    pub(super) fn fits(self, takes: u64) -> bool {
        super::block_drafter::fits_beside_one_conversation(self.budget, takes, self.keeps)
    }
}

/// The most positions a sibling drafter's cache is charged for, and so the
/// longest conversation it guesses in (`model_worker::SiblingGuesses` stops
/// past it). 8,192: Qwen2.5-0.5B's cache is ~12 KB a position on the
/// processor, so ~100 MB, beside a 14B's ~200 KB a position.
pub(crate) const SIBLING_MOST_POSITIONS: usize = 8192;

/// A small model guessing for the whole model it is attached to.
pub(crate) struct SiblingDrafter {
    pub(crate) model: SplitModel,
    /// Its own cache store: its rows are charged with it, never to the
    /// target's admission.
    pub(crate) kv: KvCacheStore,
    pub(crate) model_id: ModelId,
    /// Token ids below this it can read (`SiblingDrafterAsk::reads`).
    pub(crate) reads: u32,
    /// Its target's words matched with its own by spelling, where its
    /// vocabulary is another (`SiblingDrafterAsk::spelled_for`, #752).
    pub(crate) words: Option<std::sync::Arc<super::SpelledWords>>,
    /// What it took of the target's conversation budget in [`Self::home`].
    pub(super) takes: u64,
    /// Its weights' bytes, which price its read on the processor before it
    /// has timed one ([`read_price`]).
    weight_bytes: u64,
    /// The memory it sits in, whose budget it was charged to and is given
    /// back to ([`SplitModel::sibling_home`]).
    home: KvHome,
    /// Times its step's graph was tried on the card and not made
    /// (`model_worker::record_sibling_step`): tried again — the card's refusal
    /// is answered by its target shedding graphs before the next try — up to
    /// `model_worker::SIBLING_STEP_TRIES`, never at every idle moment.
    pub(crate) step_tries: u8,
    /// What reading one position cost it, timed on the last reply's first
    /// read where that held [`SIBLING_TIMED_FROM`] positions or more — the
    /// price of the next reply's ([`sibling_may_start`]); `None` until one is.
    pub(crate) read_ms_per_position: Option<f64>,
    /// The token ids its store holds at positions `0..held.len()` under
    /// [`SIBLING_CONVERSATION`]: the last reply's sequence as far as it was
    /// read. Taken out while a read runs (`model_worker::SiblingGuesses::guesses`),
    /// so a read that failed part-way leaves it empty and is never trusted.
    pub(crate) held: Vec<u32>,
    /// What its rounds showed on the last reply it guessed in, for the next
    /// reply to price its first round by BEFORE it reads ([`SiblingPace`]).
    pub(crate) pace: Option<SiblingPace>,
}

/// What a sibling's rounds showed — the share of its guesses kept and a
/// guess's time, its share of the catch-up read included, as a reply prices
/// it (`model_worker::SiblingGuesses::guess_ms`) — carried to the replies
/// after (#541 (i), 2026-12-11). Each reply had started unpriced, so the
/// sibling read the prompt and made a round before the pricing that then
/// declined it every round could run: beside a card/processor split of
/// Llama 3.1 8B (a ~100 ms step, the card guessing at 8-11 ms) it read
/// 384-563 ms and wrote one round a reply, 1-4% slower than with no sibling
/// (`~/swarmllm-gate/e2e541i/run_2600.out`). Carried, its first round is
/// priced as its last reply's were. Kept [`SIBLING_PACE_KEPT_REPLIES`]
/// replies without a round, then dropped so one round measures it again — a
/// pace taken on a busy moment does not bench it for good. Prior art: the
/// speedup of a draft is never above 1 where its guess costs a step
/// (Leviathan et al. 2023, "Fast Inference from Transformers via Speculative
/// Decoding", Thm 3.8); llama.cpp's server keeps its draft statistics per
/// slot across requests (`n_draft_total`, `n_draft_accepted`). A/B
/// `SWARMLLM_SIBLING_PACE_CARRIED=0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SiblingPace {
    pub(crate) alpha: f64,
    pub(crate) guess_ms: f64,
    /// Replies begun since it was taken.
    replies_since: u32,
}

/// Replies a [`SiblingPace`] prices before it is measured again.
pub(crate) const SIBLING_PACE_KEPT_REPLIES: u32 = 8;

/// The `(acceptance, ms a guess)` a reply beginning now prices the sibling's
/// first round by, the carried pace aged one reply — `None` once it has
/// priced [`SIBLING_PACE_KEPT_REPLIES`], or with
/// `SWARMLLM_SIBLING_PACE_CARRIED=0`.
pub(crate) fn carried_into_a_new_reply(pace: &mut Option<SiblingPace>) -> Option<(f64, f64)> {
    if !sibling_carries_its_pace() {
        return None;
    }
    let p = pace.as_mut()?;
    if p.replies_since >= SIBLING_PACE_KEPT_REPLIES {
        *pace = None;
        return None;
    }
    p.replies_since += 1;
    Some((p.alpha, p.guess_ms))
}

/// Whether a [`SiblingPace`] is carried across replies.
fn sibling_carries_its_pace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_SIBLING_PACE_CARRIED").as_deref() != Ok("0"))
}

impl SiblingPace {
    /// What a round just showed, for the replies after.
    pub(crate) fn taken(alpha: f64, guess_ms: f64) -> Self {
        Self {
            alpha,
            guess_ms,
            replies_since: 0,
        }
    }
}

/// The one key the drafter's store keeps its conversation under, across
/// replies ([`SiblingDrafter::start_a_reply`]): the worker runs one guessed
/// reply at a time, and the store is charged for one conversation.
pub(crate) const SIBLING_CONVERSATION: &str = "sibling-conversation";

/// Whether [`SiblingDrafter::start_a_reply`] keeps what the last conversation
/// shares with the next; `SWARMLLM_SIBLING_KEEPS=0` reads every reply afresh.
fn sibling_keeps_its_conversation() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_SIBLING_KEEPS").as_deref() != Ok("0"))
}

/// The least positions a reply's first read must hold to time the drafter's
/// rate (`SiblingDrafter::read_ms_per_position`): the call also makes its
/// guesses, a few single steps — ~12 ms of a 0.5B on the card against 256
/// positions read at ~0.06 ms, so a shorter read is mostly its guesses' cost
/// and leaves the price to the prior ([`SIBLING_PRIOR_READ_SHARE`]).
pub(crate) const SIBLING_TIMED_FROM: usize = 256;

/// What share of a step the sibling is taken to save while it guesses, for
/// pricing its catch-up read ([`sibling_may_start`]): Qwen2.5-3B on the
/// processor wrote code at 52.5 ms a token alone and 35.2 with its 0.5B (0.33),
/// Coder-7B on the card 1.4-1.6× (0.3-0.4) (2026-12-03).
const SIBLING_SAVES: f64 = 1.0 / 3.0;

/// The sibling's read cost a position as a share of its target's, before
/// its own has been timed, where it sits WITH its target: Qwen2.5-0.5B Q8_0
/// read 2.8 ms a position on the processor where Qwen2.5-3B Q4_K_M read 13.3
/// (0.21); Coder-7B's 0.5B on the card ~0.06 against ~0.5 (0.12) — both
/// pairs on one device.
pub(crate) const SIBLING_PRIOR_READ_SHARE: f64 = 0.25;

/// What reading one position costs a sibling on the processor per GiB of its
/// weights, before it has timed its own (#541 (i), 2026-12-13): Qwen2.5-0.5B
/// Q8_0 (~0.49 GiB) read 1,816-1,820 positions in 3.5-4.5 s beside a
/// card/processor split of Qwen2.5 14B (1.9-2.5 ms a position) and 2.8 ms a
/// position beside a 3B on the processor, a Ryzen 7 5800H's 8 cores. A
/// processor's prompt read is bound by its multiplies, which grow with the
/// weights; a slower processor reads slower than this, and its first timed
/// read replaces the figure.
pub(crate) const SIBLING_PROCESSOR_READ_MS_PER_GIB: f64 = 4.5;

/// The price of reading one position for [`sibling_may_start`] — the one
/// answer (#541 (i), 2026-12-13): the drafter's own `timed` rate; before it
/// has one, its weights at [`SIBLING_PROCESSOR_READ_MS_PER_GIB`] where it sits
/// on the processor beside a card/processor split, and elsewhere
/// [`SIBLING_PRIOR_READ_SHARE`] of its target's prompt rate. Beside a split
/// the target's prompt pass is multiplied on the CARD (#138), so a share of it
/// priced the processor's read 5-6 times low — 0.39 ms a position against
/// 1.9-2.5 measured — and the read began 2.1-2.8 s into the first reply of
/// every sitting, cost that reply 3.5-4.5 s and drafted no round
/// (`~/swarmllm-gate/sib1212-prose-ab-split-0547`). Prior art: rent-or-buy
/// (Karlin et al. 1988) keeps its bound of twice the better choice only at the
/// true price of buying; llama.cpp's draft model reads with its target at once
/// and prices nothing. A/B `SWARMLLM_SIBLING_READ_PRIOR=target`.
pub(crate) fn read_price(
    timed: Option<f64>,
    seat: Option<SiblingSeat>,
    weight_bytes: u64,
    target_prompt_ms_per_position: Option<f64>,
) -> Option<f64> {
    timed.or_else(|| match seat {
        Some(SiblingSeat::OnTheProcessor) if sibling_read_priced_by_its_size() => {
            Some(weight_bytes as f64 / (1u64 << 30) as f64 * SIBLING_PROCESSOR_READ_MS_PER_GIB)
                .filter(|p| *p > 0.0)
        }
        _ => target_prompt_ms_per_position.map(|t| t * SIBLING_PRIOR_READ_SHARE),
    })
}

/// Whether [`read_price`] prices a processor seat by the sibling's own size;
/// `SWARMLLM_SIBLING_READ_PRIOR=target` prices it off the target, as before.
fn sibling_read_priced_by_its_size() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_SIBLING_READ_PRIOR").as_deref() != Ok("target"))
}

/// What a reply has decoded so far, the rent side of [`sibling_may_start`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Decoded {
    pub(crate) ms: f64,
    /// Tokens the reply has written in that time.
    pub(crate) tokens: usize,
    /// A plain step's time, once timed.
    pub(crate) step_ms: Option<f64>,
    /// The most tokens it may still write: its limit less `tokens`.
    pub(crate) left: usize,
}

impl Decoded {
    /// The most the sibling can still save this reply: [`SIBLING_SAVES`] off a
    /// step for every token its limit leaves (#764, 2026-12-25). `None` before
    /// a step or a token was timed.
    fn sibling_can_still_save_ms(self) -> Option<f64> {
        let step = self
            .step_ms
            .filter(|s| s.is_finite() && *s > 0.0)
            .or_else(|| (self.tokens > 0).then_some(self.ms / self.tokens as f64))?;
        Some(self.left as f64 * SIBLING_SAVES * step)
    }

    /// What the sibling would have saved so far: the time taken less its
    /// tokens at the sibling's pace — [`SIBLING_SAVES`] off a plain step —
    /// and nothing where the reply ran faster than that already, the
    /// conversation's copies writing it (#541 (f), 2026-12-03: a rewrite
    /// keeping every comment ran at 40 ms a token on a 52 ms step, and a
    /// sibling bought there on a third of the decode never paid back its
    /// 2.3 s read). [`SIBLING_SAVES`] of the time before a step was timed, and
    /// always with `SWARMLLM_SIBLING_RENT=step`.
    fn sibling_would_have_saved_ms(self) -> f64 {
        match self
            .step_ms
            .filter(|s| s.is_finite() && *s > 0.0 && sibling_rent_at_the_pace())
        {
            Some(step) => (self.ms - self.tokens as f64 * (1.0 - SIBLING_SAVES) * step).max(0.0),
            None => self.ms * SIBLING_SAVES,
        }
    }
}

/// Whether [`Decoded::sibling_would_have_saved_ms`] reads the reply's own
/// pace; `SWARMLLM_SIBLING_RENT=step` prices every token as a plain step.
fn sibling_rent_at_the_pace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_SIBLING_RENT").as_deref() != Ok("step"))
}

/// May the sibling make its first guess of a reply — read the `backlog`
/// positions its store lacks, at `ms_per_position` each — after what the
/// reply has `decoded` (#541 (f), 2026-12-03)? Rent or buy (the ski-rental
/// problem, Karlin et al. 1988): go on without it until what it would have
/// saved so far ([`Decoded::sibling_would_have_saved_ms`]) has reached the
/// read's cost, then pay it — never more than about twice the better of the
/// two in hindsight, whatever the reply's length. A store that starts empty
/// reads the whole conversation at its first guess: on the processor a 0.5B
/// read a 5,000-token prompt for ~14 s, and a 62-token reply over it went
/// from 70 to 299 ms a token, a 400-token one over 3,907 from 52 to 70 —
/// slower than no sibling — while a short prompt's read is paid at once.
/// llama.cpp's draft model reads every position its target reads
/// (`common/speculative.cpp`), at once. An unknown cost starts at once, as
/// before. A/B `SWARMLLM_SIBLING_START=at-once`.
///
/// **Never where the reply's own limit leaves too few tokens to repay it**
/// (#764, 2026-12-25): a 128-token reply of Llama 3.2 3B on the processor had
/// paid the rent near its end, read some 1,200 positions and stopped, at 13.2
/// tok/s where the reply before wrote 18.2. Rent-or-buy with the days left
/// known (Purohit, Svitkina and Kumar 2018): days that cannot cover the price
/// never buy. A/B `SWARMLLM_SIBLING_HORIZON=0`.
pub(crate) fn sibling_may_start(
    backlog: usize,
    ms_per_position: Option<f64>,
    decoded: Decoded,
) -> bool {
    let Some(rate) = ms_per_position.filter(|r| r.is_finite() && *r > 0.0) else {
        return true;
    };
    let price = backlog as f64 * rate;
    !sibling_rents_first()
        || (decoded.sibling_would_have_saved_ms() >= price
            && (!sibling_minds_the_limit()
                || decoded
                    .sibling_can_still_save_ms()
                    .is_none_or(|ms| ms >= price)))
}

/// Whether [`sibling_may_start`] asks what the reply's limit leaves;
/// `SWARMLLM_SIBLING_HORIZON=0` reads however near its end, as before.
fn sibling_minds_the_limit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_SIBLING_HORIZON").as_deref() != Ok("0"))
}

/// Whether [`sibling_may_start`] rents first; `SWARMLLM_SIBLING_START=at-once`
/// reads the whole backlog at the first guess, as before.
fn sibling_rents_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_SIBLING_START").as_deref() != Ok("at-once"))
}

impl SiblingDrafter {
    /// Ready the store for a reply over `prompt`, answering how many of its
    /// positions it already holds (#541 (g), 2026-12-03): what the last
    /// conversation shares with this prompt — a chat's earlier turns — is kept,
    /// the rest cut, so the reply reads only past it. A sibling's store had
    /// started empty every reply and read the whole conversation again each
    /// turn while its target read only past its prefix cache. Kept only as far
    /// as the store still holds it, and short of the prompt's last position (a
    /// call reads something). A cut its cache refuses — a sliding window or a
    /// recurrent state rewound past what it keeps (`KvCacheEntry::truncate_to`)
    /// — and anything else start afresh, so the drafter never holds more than
    /// the one conversation it was charged for. Prior art: llama.cpp's server
    /// cuts its draft model's cache with its target's at the prompt's common
    /// prefix (`common_memory::seq_rm` after `get_common_prefix`,
    /// `tools/server/server-context.cpp`). A/B `SWARMLLM_SIBLING_KEEPS=0`.
    pub(crate) fn start_a_reply(&mut self, prompt: &[u32]) -> usize {
        let shared = self
            .held
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count()
            .min(prompt.len().saturating_sub(1));
        let key = self.model.kv_model_key().to_string();
        let keep = if sibling_keeps_its_conversation() {
            shared.min(self.kv.request_positions(&key, SIBLING_CONVERSATION))
        } else {
            0
        };
        if keep > 0
            && self
                .kv
                .truncate_request_to(&key, SIBLING_CONVERSATION, keep)
                .is_ok()
        {
            self.held.truncate(keep);
            return keep;
        }
        self.kv = KvCacheStore::new(std::time::Duration::from_secs(600));
        self.held.clear();
        0
    }
}

/// What came of offering a whole model a sibling drafter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SiblingAttach {
    Attached,
    /// No seat for one beside this model ([`SplitModel::sibling_seat`]), or a
    /// sibling the loader did not place whole on the seat's device.
    NotThisModel,
    /// It would not leave the target the room [`SplitModel::sibling_beside`]
    /// says it must.
    NoRoom,
}

/// Where a sibling drafter sits beside its target ([`SplitModel::sibling_seat`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SiblingSeat {
    /// On the target's own device, which runs every layer of it — the
    /// processor, or a card ([`sibling_on_card_on`]): a card's step is ~10-25
    /// ms, a 0.5B's on the processor ~16 ms.
    WithItsTarget,
    /// On the processor, beside a target split between a card and the
    /// processor (#541 (i)): charged to the machine's memory, never the card's.
    OnTheProcessor,
}

/// Where a whole model that may hold a sibling runs, as [`seat_for`] reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TargetRuns {
    /// Every layer on the processor.
    OnTheProcessor,
    /// Every layer on one card.
    OnACard,
    /// Split between a card and the processor (`hybrid::LayerPlacement`).
    OnACardAndTheProcessor,
    /// Anything else — layers on two cards.
    Elsewhere,
}

/// [`SplitModel::sibling_seat`]'s rule for a whole model that may hold a
/// sibling: by where it runs, and the switches `SWARMLLM_SIBLING_ON_CARD`
/// (`on_card`) and `SWARMLLM_SIBLING_ON_HYBRID` (`beside_a_split`).
fn seat_for(runs: TargetRuns, on_card: bool, beside_a_split: bool) -> Option<SiblingSeat> {
    match runs {
        TargetRuns::OnTheProcessor => Some(SiblingSeat::WithItsTarget),
        TargetRuns::OnACard => on_card.then_some(SiblingSeat::WithItsTarget),
        TargetRuns::OnACardAndTheProcessor => beside_a_split.then_some(SiblingSeat::OnTheProcessor),
        TargetRuns::Elsewhere => None,
    }
}

impl SiblingSeat {
    /// The memory the sibling's weights and cache live in, beside a target
    /// whose caches' first home is `target_home`.
    fn home(self, target_home: KvHome) -> KvHome {
        match self {
            Self::WithItsTarget => target_home,
            Self::OnTheProcessor => KvHome::Host,
        }
    }
}

impl SplitModel {
    /// Where a sibling drafter may sit beside this model (#541), `None` where
    /// none may: a whole model, not a view, no recurrent state (a refused guess
    /// is taken back by cutting the cache), and no guess head or block drafter
    /// of its own, which guess where a sibling would. On its own device where
    /// that runs every layer ([`SiblingSeat::WithItsTarget`]); on the processor
    /// beside a card/processor split ([`SiblingSeat::OnTheProcessor`], #541
    /// (i); `SWARMLLM_SIBLING_ON_HYBRID=0` refuses it, as before). Prior art:
    /// llama.cpp puts its draft model on the target's devices unless told
    /// otherwise (`--spec-draft-device`, `-ngld`).
    pub(crate) fn sibling_seat(&self) -> Option<SiblingSeat> {
        let whole = self.layer_start == 0
            && self.layer_end == self.total_layers
            && self.output.is_some()
            && self.viewed_from().is_none()
            && !self.carries_recurrent_state()
            && self.mtp.is_none()
            && self.block_drafter.is_none();
        if !whole {
            return None;
        }
        let runs = if self.runs_whole_on(&self.device) {
            if self.device.is_cpu() {
                TargetRuns::OnTheProcessor
            } else {
                TargetRuns::OnACard
            }
        } else if self.device.is_cuda()
            && self.layer_devices.iter().any(candle_core::Device::is_cpu)
        {
            TargetRuns::OnACardAndTheProcessor
        } else {
            TargetRuns::Elsewhere
        };
        seat_for(runs, sibling_on_card_on(), sibling_beside_a_split_on())
    }

    /// What the attached sibling's read of one position is priced at
    /// ([`read_price`]), its target's prompt pass having cost
    /// `target_prompt_ms_per_position`.
    pub(crate) fn sibling_read_price(
        &self,
        target_prompt_ms_per_position: Option<f64>,
    ) -> Option<f64> {
        let drafter = self.sibling_drafter.as_deref();
        read_price(
            drafter.and_then(|d| d.read_ms_per_position),
            self.sibling_seat(),
            drafter.map_or(0, |d| d.weight_bytes),
            target_prompt_ms_per_position,
        )
    }

    /// May a sibling drafter sit beside this model ([`Self::sibling_seat`])?
    pub(crate) fn may_hold_a_sibling_drafter(&self) -> bool {
        self.sibling_seat().is_some()
    }

    /// The memory a sibling beside this model lives in, and is charged to:
    /// where its caches live for a model on one device, the machine's beside a
    /// card/processor split. The ONE answer every room question asks
    /// ([`Self::sibling_beside`], `model_worker::conversations_hold`).
    pub(crate) fn sibling_home(&self) -> KvHome {
        self.sibling_seat()
            .unwrap_or(SiblingSeat::WithItsTarget)
            .home(self.kv_home())
    }

    /// The device a sibling beside this model is loaded on
    /// (`model_worker::sibling_attached`): the processor beside a
    /// card/processor split, else this model's own.
    pub(crate) fn sibling_device(&self) -> candle_core::Device {
        match self.sibling_seat() {
            Some(SiblingSeat::OnTheProcessor) => candle_core::Device::Cpu,
            _ => self.device.clone(),
        }
    }

    /// This model's conversation budget in `home` as it stands — the field a
    /// sibling's charge comes off ([`Self::attach_sibling_drafter`]).
    fn budget_slot(&mut self, home: KvHome) -> Option<&mut u64> {
        if home == self.kv_home() {
            self.kv_budget_bytes.as_mut()
        } else if home == KvHome::Host {
            self.host_kv_budget_bytes.as_mut()
        } else {
            None
        }
    }

    /// What a conversation's cache costs a position in `home`, unwidened: the
    /// figure a sibling's keep is priced by.
    fn growth_in(&self, home: KvHome) -> super::kv_budget::KvGrowth {
        if home == self.kv_home() {
            self.kv_growth
        } else if home == KvHome::Host {
            self.host_kv_growth
        } else {
            super::kv_budget::KvGrowth::default()
        }
    }

    /// Does every layer of this model run on `device`?
    pub(super) fn runs_whole_on(&self, device: &candle_core::Device) -> bool {
        self.device.same_device(device) && self.layer_devices.iter().all(|d| d.same_device(device))
    }

    /// What the attached sibling drafter and a drafter at a split's end (#772)
    /// take of the machine's memory — weights and the cache's charge, where
    /// they sit on the processor — reported to the daemon, which folds it into the worker's RAM charge
    /// (`WorkerMsg::CardBeside`).
    pub(crate) fn guessers_machine_bytes(&self) -> u64 {
        self.sibling_drafter
            .as_ref()
            .filter(|s| s.model.device().is_cpu())
            .map_or(0, |s| s.takes)
            .saturating_add(self.end_drafter_machine_bytes())
    }

    /// The same where it sits on a card: part of
    /// [`SplitModel::guessers_card_bytes`], the card charge.
    pub(super) fn sibling_card_bytes(&self) -> u64 {
        self.sibling_drafter
            .as_ref()
            .filter(|s| s.model.device().is_cuda())
            .map_or(0, |s| s.takes)
    }

    /// The room a sibling drafter would have beside this model where it would
    /// sit ([`Self::sibling_home`]) with no conversation held: what the
    /// conversation budget there keeps, any sibling's charge given back, past
    /// what [`Self::sibling_beside`] keeps for conversations. Reported to the
    /// daemon by a card worker (`WorkerMsg::CardBeside`), whose download pass
    /// fetches a sibling only within it (#541 (a)): a copy fetched past it
    /// would never load. The card's room for a model whole on it, the
    /// machine's beside a card/processor split (#541 (i)). 0 for a model on the
    /// processor alone (the daemon reads its worker's placement instead), where
    /// no sibling may sit, and where the budget is unknown.
    ///
    /// Beside a card/processor split the machine's budget is read as the
    /// machine stands NOW, the sibling's own bytes counted back as ours: the
    /// loader takes it before the processor-held weights are read in
    /// (`loader::machine_room_bytes`), and for Llama 3.3 70B with 62 of 80
    /// layers on the processor that figure is ~33 GB over what stays free.
    pub(crate) fn sibling_room(&self) -> u64 {
        let Some(seat) = self.sibling_seat().filter(|_| !self.device.is_cpu()) else {
            return 0;
        };
        let budget = match seat {
            SiblingSeat::WithItsTarget => self.budget_without_the_sibling(),
            SiblingSeat::OnTheProcessor => self.budget_without_the_sibling().map(|without| {
                let ours = self.sibling_drafter.as_ref().map_or(0, |s| s.takes);
                super::kv_budget::device_free_and_total_bytes(&candle_core::Device::Cpu).map_or(
                    without,
                    |(free, total)| {
                        super::kv_budget::budget_reconciled_with_device(
                            without, ours, 0, free, total,
                        )
                    },
                )
            }),
        };
        budget.map_or(0, |b| b.saturating_sub(self.sibling_keeps_at_least(false)))
    }

    /// What a sibling must leave this model's conversations where it sits at
    /// the least: one of half the planned context where it lends
    /// ([`SIBLING_LEAVES_CONTEXT_OVER`]), one of the whole planned context where
    /// it may not — the model serves runs of itself, or `SWARMLLM_SIBLING_LENDS=0`.
    /// Planned, never the ceiling ([`SplitModel::planned_seq_len`], #608): half
    /// of the 65,536 a node accepts is 1,792 MB for a 7B, more than an 8 GB
    /// card's whole budget beside it, and the drafter never loaded.
    fn sibling_keeps_at_least(&self, serving_runs: bool) -> u64 {
        let positions = if sibling_lends(serving_runs) {
            self.planned_seq_len() / SIBLING_LEAVES_CONTEXT_OVER
        } else {
            self.planned_seq_len()
        };
        self.growth_in(self.sibling_home()).bytes_for(positions)
    }

    /// The room a sibling is weighed against beside this model, and what it
    /// must leave of it (#541 (c)) — the ONE answer both room questions
    /// ([`Self::room_for_a_sibling_drafter`] before the load,
    /// [`Self::attach_sibling_drafter`] after) are handed, asked once before
    /// the load, with no sibling attached (`model_worker::sibling_attached`
    /// lets the one before go first): read after the load, the card's free
    /// memory would count the sibling's own weights against it.
    ///
    /// Lending, it is weighed against the budget as the device can honour it
    /// NOW (`kv_budget_now`: a tenant that came after the load is seen) and
    /// leaves what conversations hold — allocated or promised — or one of half
    /// the context, whichever is more. Not lending, it is held to one
    /// conversation of the whole context beside it, as before. Both in the
    /// memory it sits in ([`Self::sibling_home`]): beside a card/processor
    /// split, the machine's, against the conversations the processor-held
    /// layers keep there (#541 (i)); `holds` is read in the same memory.
    pub(crate) fn sibling_beside(&self, holds: ConversationsHold) -> SiblingBeside {
        let at_least = self.sibling_keeps_at_least(holds.serving_runs);
        if !sibling_lends(holds.serving_runs) {
            return SiblingBeside {
                budget: self.budget_without_the_sibling(),
                keeps: at_least,
            };
        }
        // With a sibling still attached this is short by its charge (the card's
        // reading cannot give back what it holds): conservative, never more.
        let (budget, _) = self.kv_budget_now(self.sibling_home(), holds.live, holds.cached);
        SiblingBeside {
            budget,
            keeps: at_least.max(holds.live.saturating_add(holds.promised)),
        }
    }

    /// Does the attached sibling leave one conversation of the whole context
    /// beside it? `true` with none attached. A sibling that lends does not, and
    /// gives its room back before a view of this model is made
    /// (`model_worker::serve_from_a_loaded_copy`): the view's budget is a copy
    /// of this one, taken once, and its admission cannot ask for the room.
    pub(crate) fn guessers_leave_the_whole_context(&self) -> bool {
        self.room_the_drafter_lends_in(self.kv_home()) == 0
            && self.sibling_drafter.as_ref().is_none_or(|s| {
                super::block_drafter::fits_beside_one_conversation(
                    self.budget_without_the_sibling(),
                    s.takes,
                    self.growth_in(s.home).bytes_for(self.planned_seq_len()),
                )
            })
    }

    /// The room an attached guesser, a sibling or a block drafter that lends
    /// ([`Self::attach_the_waiting_drafter`]), holds in `home` and would give back
    /// ([`Self::give_back_the_lent_room`]) — what a peer's question counts as
    /// free (`model_worker::admit_prompt_in`, `Admitting::OnlyWeigh`) and a
    /// refused prompt takes back (`model_worker::admit_this_prompt`, asked in
    /// the memory the refusal was short in). Its own memory only: the machine's
    /// beside a card/processor split, where a card's refusal gets nothing from
    /// it. Nothing under `SWARMLLM_SIBLING_LENDS=0`.
    pub(crate) fn room_a_guesser_lends_in(&self, home: KvHome) -> u64 {
        match &self.sibling_drafter {
            Some(s) if home == s.home && lending_switched_on() => s.takes,
            // Never both: a sibling sits only where no block drafter does.
            _ => self.room_the_drafter_lends_in(home),
        }
    }

    /// Give the room a guesser lends, a sibling's or a block drafter's, back to this model's conversations
    /// (#541 (c)): asked by an admission that refused a prompt
    /// (`model_worker::admit_this_prompt`), which then weighs it again. The
    /// bytes given back, `None` where no sibling was attached. The next reply
    /// it fits beside attaches it again (`model_worker::sibling_attached`).
    ///
    /// Gives back beside a model serving runs of itself too (attached under
    /// the whole-context rule, two conversations can still be refused), but
    /// never under `SWARMLLM_SIBLING_LENDS=0`, whose arm refuses such a
    /// prompt as before #541 (c) — the pre-release review of 0.3.328 found the
    /// switch held only the attach rule. Prior art: none needed beyond the
    /// lending's own (Nightjar, PyTorch's caching allocator); an A/B arm
    /// restores the whole old behaviour, as every switch here does.
    pub(crate) fn give_back_the_lent_room(&mut self) -> Option<u64> {
        if let Some(given_back) = self.give_back_the_block_drafter() {
            return Some(given_back);
        }
        if !lending_switched_on() {
            return None;
        }
        let takes = self.sibling_drafter.as_ref()?.takes;
        self.detach_sibling_drafter();
        self.note_sibling_state(swarmllm_types::SiblingState::NoRoom);
        Some(takes)
    }

    /// The sibling beside this model, or why there is none, as the last
    /// attach found — told only where that attach ran (`LocalSpec::how_guessed`).
    pub(crate) fn sibling_drafter_state(&self) -> swarmllm_types::SiblingState {
        if self.sibling_drafter.is_some() {
            swarmllm_types::SiblingState::Attached
        } else {
            self.sibling_state
        }
    }

    /// Record what the last attach found (`model_worker::attach_sibling_drafter`).
    pub(crate) fn note_sibling_state(&mut self, state: swarmllm_types::SiblingState) {
        self.sibling_state = state;
    }

    /// The model the attached sibling drafter is, if one is.
    pub(crate) fn sibling_drafter_id(&self) -> Option<&ModelId> {
        self.sibling_drafter.as_ref().map(|s| &s.model_id)
    }

    /// The sibling drafter, where one is attached — to read what it measured;
    /// anything that RUNS it goes through [`Self::sibling_drafter_mut`].
    pub(crate) fn sibling_drafter(&self) -> Option<&SiblingDrafter> {
        self.sibling_drafter.as_deref()
    }

    /// The attached sibling, for anything that runs it. Every use of it comes
    /// through here, so this model first sheds its own coldest graphs where the
    /// card has refused a capture memory and the process holds more than it
    /// keeps (`cuda_graph::DecodeGraph::shed_for_the_process`): the sibling holds
    /// one shape, so the room its next guess needs can only come from here.
    /// A sibling on the processor beside a card/processor split (#541 (i))
    /// sheds nothing: its guesses take no card memory.
    pub(crate) fn sibling_drafter_mut(&mut self) -> Option<&mut SiblingDrafter> {
        if self
            .sibling_drafter
            .as_ref()
            .is_some_and(|s| s.model.device().is_cuda())
        {
            if let crate::inference::cuda_graph::DecodeGraphSlot::On(graph) = &mut self.decode_graph
            {
                graph.shed_for_the_process();
            }
        }
        self.sibling_drafter.as_deref_mut()
    }

    /// Would a drafter whose weights are `weight_bytes` leave this model the
    /// room `beside` says — asked before it is loaded, so one that cannot stay
    /// is never read into memory. Its cache is added once it is loaded
    /// ([`Self::attach_sibling_drafter`]).
    pub(crate) fn room_for_a_sibling_drafter(
        &self,
        weight_bytes: u64,
        beside: SiblingBeside,
    ) -> bool {
        beside.fits(weight_bytes)
    }

    /// Attach `drafter`, loaded from `model_id`'s own parts (`weight_bytes` of
    /// them), in place of any sibling attached before: charged its weights and
    /// its cache to [`SIBLING_MOST_POSITIONS`] against this model's conversation
    /// budget, only while it leaves the room `beside` says (asked before the
    /// load, [`Self::sibling_beside`]). Refused, the drafter is dropped and
    /// nothing is charged. The budget is the one where it sits
    /// ([`Self::sibling_home`]): the machine's beside a card/processor split.
    pub(crate) fn attach_sibling_drafter(
        &mut self,
        drafter: SplitModel,
        model_id: ModelId,
        reads: u32,
        words: Option<std::sync::Arc<super::SpelledWords>>,
        weight_bytes: u64,
        beside: SiblingBeside,
    ) -> SiblingAttach {
        // On the device its seat names, whole: a sibling the loader placed
        // elsewhere — a card's limit short of its layers — is not kept.
        if !self.may_hold_a_sibling_drafter() || !drafter.runs_whole_on(&self.sibling_device()) {
            return SiblingAttach::NotThisModel;
        }
        let home = self.sibling_home();
        let takes =
            weight_bytes.saturating_add(drafter.kv_growth.bytes_for(SIBLING_MOST_POSITIONS));
        let fits = beside.fits(takes);
        tracing::info!(
            drafter = %model_id,
            mb = takes >> 20,
            budget_mb = ?beside.budget.map(|b| b >> 20),
            keeps_mb = beside.keeps >> 20,
            one_conversation_mb = self.growth_in(home).bytes_for(self.planned_seq_len()) >> 20,
            home = ?home,
            attached = fits,
            "sibling drafter (#541)"
        );
        if !fits {
            return SiblingAttach::NoRoom;
        }
        self.detach_sibling_drafter();
        if let Some(b) = self.budget_slot(home) {
            *b = b.saturating_sub(takes);
        }
        self.sibling_drafter = Some(Box::new(SiblingDrafter {
            model: drafter,
            kv: KvCacheStore::new(std::time::Duration::from_secs(600)),
            model_id,
            reads,
            words,
            takes,
            weight_bytes,
            home,
            step_tries: 0,
            read_ms_per_position: None,
            held: Vec::new(),
            pace: None,
        }));
        SiblingAttach::Attached
    }

    /// Drop the sibling drafter, giving its charge back.
    pub(crate) fn detach_sibling_drafter(&mut self) {
        if let Some(old) = self.sibling_drafter.take() {
            if let Some(b) = self.budget_slot(old.home) {
                *b = b.saturating_add(old.takes);
            }
        }
    }

    /// The sibling set aside — still charged — for a test's arm guessing
    /// without it; [`Self::sibling_drafter_back`] puts it back.
    #[cfg(test)]
    pub(crate) fn sibling_drafter_aside(&mut self) -> Option<Box<SiblingDrafter>> {
        self.sibling_drafter.take()
    }

    #[cfg(test)]
    pub(crate) fn sibling_drafter_back(&mut self, drafter: Option<Box<SiblingDrafter>>) {
        self.sibling_drafter = drafter;
    }

    /// The conversation budget where a sibling sits ([`Self::sibling_home`])
    /// as it would be with no sibling attached.
    fn budget_without_the_sibling(&self) -> Option<u64> {
        let home = self.sibling_home();
        let given_back = self
            .sibling_drafter
            .as_ref()
            .filter(|s| s.home == home)
            .map_or(0, |s| s.takes);
        self.kv_budget(home).0.map(|b| b.saturating_add(given_back))
    }
}

/// The card a sibling drafter's load joins (#541 (a)): its target's own
/// device — the same `DeviceId`, stream, memory pool and loaded kernels. A
/// load otherwise builds a device of its own (`loader::load_device`), and
/// vendored candle gives each its own stream, pool and cuBLAS handle: a
/// sibling read that way is on another device by `same_device`, which the
/// attach refuses (the first card run, 2026-12-03: `NotThisPlacement` for a
/// 7B beside a 0.5B both on one card), and if kept would hold a second pool
/// and kernel set nobody prices. Prior art: vLLM's EAGLE drafter runs on the
/// target's device and stream; [`super::OutputHeadLent`] joins a load to its
/// lender the same way (#458).
static SIBLING_JOINS: std::sync::Mutex<Option<candle_core::Device>> = std::sync::Mutex::new(None);

fn sibling_joins_slot() -> std::sync::MutexGuard<'static, Option<candle_core::Device>> {
    SIBLING_JOINS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// One sibling load on its target's card ([`SIBLING_JOINS`]); dropped, the
/// next load builds its own device again.
#[must_use = "the load joins the card only while this is held"]
pub(crate) struct SiblingJoinsCard(());

impl SiblingJoinsCard {
    /// Join the next load to `target` — `None` (nothing to join) for a target
    /// on the processor.
    pub(crate) fn of(target: &candle_core::Device) -> Option<Self> {
        if !target.is_cuda() {
            return None;
        }
        *sibling_joins_slot() = Some(target.clone());
        Some(Self(()))
    }
}

impl Drop for SiblingJoinsCard {
    fn drop(&mut self) {
        *sibling_joins_slot() = None;
    }
}

/// The card a sibling's load runs on while [`SiblingJoinsCard`] is held.
pub(super) fn card_a_sibling_joins() -> Option<candle_core::Device> {
    sibling_joins_slot().clone()
}

/// Does a sibling lend its room (#541 (c))? Not beside a model serving runs of
/// itself ([`ConversationsHold::serving_runs`]), nor under
/// `SWARMLLM_SIBLING_LENDS=0` — held to one conversation of the whole context
/// beside it, as before, for A/B inside one binary (read once).
fn sibling_lends(serving_runs: bool) -> bool {
    !serving_runs && lending_switched_on()
}

/// Whether `SWARMLLM_SIBLING_LENDS=0` is unset: the attach rule
/// ([`sibling_lends`]) and both give-backs
/// ([`SplitModel::give_back_the_lent_room`],
/// [`SplitModel::room_a_guesser_lends_in`]) read it. Read once.
pub(crate) fn lending_switched_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_SIBLING_LENDS").map_or(true, |v| v.trim() != "0"))
}

/// `SWARMLLM_SIBLING_ON_CARD=0`: a whole model on a card guesses without a
/// sibling, as before (#541 (a)) — for A/B inside one binary. Read once.
pub(crate) fn sibling_on_card_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_SIBLING_ON_CARD").map_or(true, |v| v.trim() != "0"))
}

/// `SWARMLLM_SIBLING_ON_HYBRID=0`: a whole model split between a card and the
/// processor guesses without a sibling, as before (#541 (i)) — for A/B inside
/// one binary. Read once.
pub(crate) fn sibling_beside_a_split_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SWARMLLM_SIBLING_ON_HYBRID").map_or(true, |v| v.trim() != "0")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pace prices the next [`SIBLING_PACE_KEPT_REPLIES`] replies, then is
    /// dropped so a round measures the sibling again; a new round's pace
    /// starts the count over.
    #[test]
    fn a_siblings_pace_prices_the_replies_after_until_it_is_measured_again() {
        let mut pace = None;
        assert_eq!(carried_into_a_new_reply(&mut pace), None, "none taken yet");
        pace = Some(SiblingPace::taken(0.9, 100.0));
        for reply in 0..SIBLING_PACE_KEPT_REPLIES {
            assert_eq!(
                carried_into_a_new_reply(&mut pace),
                Some((0.9, 100.0)),
                "reply {reply} after"
            );
        }
        assert_eq!(carried_into_a_new_reply(&mut pace), None, "measured again");
        assert_eq!(pace, None);
        pace = Some(SiblingPace::taken(0.6, 40.0));
        assert_eq!(carried_into_a_new_reply(&mut pace), Some((0.6, 40.0)));
    }

    /// **What it is for** (#541 (f)): a long prompt's catch-up read waits for a
    /// reply long enough to pay it back — a short reply never pays it — a short
    /// prompt's is bought within a few steps, and one whose cost is unknown is
    /// read at once.
    #[test]
    fn a_sibling_reads_a_long_backlog_only_once_the_reply_has_run_long_enough() {
        // Before a step is timed: a third of the time decoded.
        let at = |ms: f64| Decoded {
            ms,
            tokens: 0,
            step_ms: None,
            left: 32_768,
        };
        // The processor's 0.5B: 5,027 positions at 2.8 ms, ~14 s to read.
        let rate = Some(2.8);
        assert!(
            !sibling_may_start(5_027, rate, at(4_300.0)),
            "a 62-token reply never pays it"
        );
        assert!(!sibling_may_start(5_027, rate, at(30_000.0)));
        assert!(
            sibling_may_start(5_027, rate, at(43_000.0)),
            "a third of 43 s covers 14 s"
        );
        // A short prompt's read (59 × 2.8 = 165 ms) is bought within half a
        // second of decode.
        assert!(!sibling_may_start(59, rate, at(100.0)));
        assert!(sibling_may_start(59, rate, at(500.0)));
        // Unknown cost: at once, as before.
        assert!(sibling_may_start(5_027, None, at(0.0)));
        assert!(sibling_may_start(5_027, Some(f64::NAN), at(0.0)));
    }

    /// **What it is for** (#541 (i), 2026-12-13): beside a card/processor
    /// split the sibling reads on the processor while its target read its
    /// prompt on the card. Priced at a share of the target's rate, its read of
    /// a 1,816-position conversation began 2.1 s into a reply that never paid
    /// it back; priced by its own size, a 128-token reply leaves it unread and
    /// a long one still buys it. With its target, and once timed, as before.
    #[test]
    fn a_sibling_on_the_processor_beside_a_split_is_priced_by_its_own_size() {
        use SiblingSeat::{OnTheProcessor, WithItsTarget};
        let half_gib = 1u64 << 29;
        // The 14B split read its 1,807-token prompt on the card in 2.83 s.
        let card_prompt = Some(2_830.0 / 1_807.0);
        let price = read_price(None, Some(OnTheProcessor), half_gib, card_prompt).unwrap();
        assert!((2.0..2.6).contains(&price), "{price} ms a position");
        // The split writes at ~16 tok/s, a 62 ms step.
        let decoded = |ms: f64| Decoded {
            ms,
            tokens: (ms / 62.0) as usize,
            step_ms: Some(62.0),
            left: 32_768,
        };
        let off_the_card = card_prompt.map(|t| t * SIBLING_PRIOR_READ_SHARE);
        assert!(
            sibling_may_start(1_816, off_the_card, decoded(2_200.0)),
            "the target's card rate started the read here"
        );
        assert!(!sibling_may_start(1_816, Some(price), decoded(2_200.0)));
        assert!(
            !sibling_may_start(1_816, Some(price), decoded(7_936.0)),
            "a 128-token reply never pays it back"
        );
        assert!(sibling_may_start(1_816, Some(price), decoded(14_000.0)));
        // With its target, a share of the target's rate; a timed rate wins.
        assert_eq!(
            read_price(None, Some(WithItsTarget), half_gib, Some(13.3)),
            Some(13.3 * SIBLING_PRIOR_READ_SHARE)
        );
        assert_eq!(
            read_price(Some(1.1), Some(OnTheProcessor), half_gib, card_prompt),
            Some(1.1)
        );
    }

    /// **What it is for** (#541 (i)): a whole model split between a card and
    /// the processor — Llama 3.3 70B with 18 of 80 layers on a 3060, guessing
    /// with n-grams alone at 1.02 tokens a round — has a seat for a sibling ON
    /// THE PROCESSOR, charged to the machine's memory; its A/B switch takes the
    /// seat away, and a model on one device keeps its own.
    #[test]
    fn a_model_split_between_a_card_and_the_processor_seats_its_sibling_on_the_processor() {
        use SiblingSeat::{OnTheProcessor, WithItsTarget};
        let split = TargetRuns::OnACardAndTheProcessor;
        assert_eq!(seat_for(split, true, true), Some(OnTheProcessor));
        assert_eq!(OnTheProcessor.home(KvHome::Card), KvHome::Host);
        assert_eq!(
            seat_for(split, true, false),
            None,
            "SWARMLLM_SIBLING_ON_HYBRID=0"
        );
        assert_eq!(
            seat_for(split, false, true),
            Some(OnTheProcessor),
            "the card's switch is about a sibling ON the card"
        );
        assert_eq!(
            seat_for(TargetRuns::OnACard, true, true),
            Some(WithItsTarget)
        );
        assert_eq!(WithItsTarget.home(KvHome::Card), KvHome::Card);
        assert_eq!(seat_for(TargetRuns::OnACard, false, true), None);
        assert_eq!(
            seat_for(TargetRuns::OnTheProcessor, false, false),
            Some(WithItsTarget)
        );
        assert_eq!(WithItsTarget.home(KvHome::Host), KvHome::Host);
        assert_eq!(
            seat_for(TargetRuns::Elsewhere, true, true),
            None,
            "two cards"
        );
    }

    /// **The rent is what the sibling would have saved at the reply's own
    /// pace** (#541 (f)): a reply its copies write faster than the sibling
    /// would (40 ms a token on a 52 ms step, the sibling's ~35) earns the read
    /// slowly, one written as plain steps earns it at a third of the time, and
    /// one already faster than the sibling never buys it.
    #[test]
    fn a_reply_its_copies_write_fast_earns_the_siblings_read_slowly() {
        let rate = Some(2.4);
        let backlog = 965; // 2.3 s to read
        let written = |ms_a_token: f64, tokens: usize| Decoded {
            ms: ms_a_token * tokens as f64,
            tokens,
            step_ms: Some(52.0),
            left: 32_768,
        };
        assert!(
            sibling_may_start(backlog, rate, written(52.0, 140)),
            "plain steps: a third of 7.3 s covers 2.3 s"
        );
        assert!(
            !sibling_may_start(backlog, rate, written(40.0, 215)),
            "the copies at 40 ms: 1.1 s saved of 2.3"
        );
        assert!(
            !sibling_may_start(backlog, rate, written(24.0, 5_000)),
            "faster than the sibling already: never"
        );
    }

    /// **A read the reply's limit leaves no time to repay is never bought**
    /// (#764): the rent is paid 119 tokens in, 9 of 128 are left, and the read
    /// costs 2.2 s to save 0.2. With 481 left, or no limit asked for, it is
    /// bought there as before; before a step is timed the reply's own pace
    /// says what the rest can save. Red with `SWARMLLM_SIBLING_HORIZON=0`.
    #[test]
    fn a_reply_near_its_limit_never_buys_the_siblings_read() {
        let rate = Some(1.8);
        let backlog = 1_200; // 2.2 s to read
        let at = |limit: usize, step_ms: Option<f64>| Decoded {
            ms: 119.0 * 55.0,
            tokens: 119,
            step_ms,
            left: limit - 119,
        };
        for step in [Some(55.0), None] {
            assert!(!sibling_may_start(backlog, rate, at(128, step)));
            assert!(sibling_may_start(backlog, rate, at(600, step)));
            assert!(sibling_may_start(backlog, rate, at(32_768, step)));
        }
        // A short prompt's read is still bought where it pays.
        assert!(sibling_may_start(100, rate, at(140, Some(55.0))));
    }
}
