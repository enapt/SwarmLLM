//! How many tokens each round of a split this node drives has been yielding,
//! per model — what the planner divides a split's per-token costs by
//! (FUTURE_WORK #3 (d)).
//!
//! Routing charges a split's per-token costs (every segment's compute, every
//! hop) once per pass of the reply. A split driven from here rarely makes one
//! pass per token: the guess-check paths (`pipeline::dsd`, its continuous
//! stream, the n-gram loop) send several guessed tokens through the segments
//! in ONE round and keep those the model agrees with. On this node's own rigs
//! the splits with a drafter ran in 0.39 of their price (n=25, 2026-10-15) —
//! the gain the price never saw.
//!
//! **What is counted is what happened**, whichever path ran: the rounds a
//! reply's decode sent through the first segment (`RequestTrace::
//! note_decode_round`, at the places a round leaves) and the tokens it
//! produced, recorded once per finished attempt by `PipelineExecutor::execute`.
//! A path whose forwards OVERLAP — the flowing tree (`pipeline::dsd_flow`) and
//! the continuous stream (`pipeline::dsd_stream`) — counts, when it ends, the
//! round trips it waited ([`round_trips_waited`]), not one a forward.
//! The prompt pass is counted as a round too, because it yields the reply's
//! first token and the price counts that token among its passes — so a plain
//! loop reads exactly 1 token per round, never a little more. vLLM reports the
//! same quantity as its "mean acceptance length" (tokens per verification step,
//! the bonus token included); SmartSpec (Liu et al. 2024) and SGLang's adaptive
//! speculation steer by a running average of it.
//!
//! **A ratio of sums, not a mean of ratios**: the price is an expected time, a
//! round costs the same wherever it falls, so the expected rounds of a reply
//! are its tokens over the tokens a round yields across ALL recent tokens — a
//! two-token reply's ratio must not weigh as much as a 300-token one's.
//!
//! What this does not see, each named so it can be checked:
//! - a round that checks several guesses costs more than a plain step where a
//!   segment computes on a processor (SmartSpec's linear batch-time model) —
//!   the γ controller (`dsd_controller::best_gamma_for_check`) holds such a
//!   check short, and stops guessing where it does not pay;
//! - the figure is per model and TAIL (below), every split of that shape
//!   together: a flow whose far card is saturated (a lopsided split) yields
//!   fewer tokens a round than one at an even split, and the price of either
//!   reads both;
//! - the drafter's own time per guess, small beside a hop.
//!
//! Kept across restarts (`recent_by_model`): a restart priced every split at
//! one round a token until four had finished.
//!
//! **Before four have finished, a split with a drafter starts from a prior**
//! (FUTURE_WORK #3 (j), 2026-11-13): one reply's worth of rounds at the γ
//! controller's own opening figures ([`YieldPrior::Drafter`]), blended with
//! whatever splits there are, dropped at [`BEFORE_TRUSTED`]. Priced at one
//! round a token, the 14B's split with a card far away (TH ↔ AU, 34-37 tok/s
//! on code) lost every plan to a whole hand-off (17-18) — and a split that
//! never runs is never measured, so it lost for good. Prior art: a prior
//! counted as pseudo-observations (Bayes-UCBVI's fake data; this crate's
//! `AcceptanceEstimate`, α 0.7 over ten trials); a bandit's untried arm must
//! not be priced as if it had been tried and failed.
//!
//! **And now and then it is priced OPTIMISTICALLY, so it runs** (2026-11-13):
//! the prior is the low end of what drafted splits measured, so where a split
//! would win only at a better yield — a tree flowing to a card far away — it
//! still lost every plan, and still was never measured: three 160-token
//! requests on a fresh node over Thailand ↔ Australia, the prior on, all went
//! to a whole hand-off (15.6-20 tok/s) beside a split measured at 34-37 on code
//! (`real_link.sh` arms `flowall`). [`SplitRounds::prior_for_request`] prices
//! the third request, then the sixth after it, the twelfth, … at most every
//! [`MOST_EXPLORE_AFTER`]th, at the best each shape has measured for that kind
//! of reply ([`YieldPrior::Explore`]) — every candidate, every gate and the
//! logged prediction reading the one figure, so the plan is simply the one
//! that would win were the split that good. Four of a kind that have finished
//! are trusted, and the prior — the optimistic one with it — is gone. What an
//! exploration can cost is bounded twice: it is taken only where the split
//! would then win, and a split that runs is measured, so the next price is its
//! own. Prior art: optimism in the face of uncertainty (UCB — an arm not yet
//! pulled is priced at what it might be, Auer et al. 2002), with forced
//! exploration on a doubling schedule as ParetoBandit starts a new arm and as
//! this crate's `model_worker::Probing` and `SpecBackoff` probe a declined
//! guesser; Envoy's slow start and gRPC's weighted round robin keep an
//! unmeasured endpoint in rotation for the same reason — one never tried is
//! never measured (#178's ratchet, at the scale of a whole split).
//!
//! **Each shape of a split is counted apart: its tail here, or on another
//! computer** ([`SplitTail`], FUTURE_WORK #3 (j5), 2026-11-14). Which machine
//! runs a split's LAST layers decides how its guesses travel: a tail on a card
//! far away draws the flowing tree there (`dsd_tree::FlowDraws::AtTheFarEnd`,
//! the 110 ms line), a tail here keeps the stream (300 ms). On the real
//! Thailand ↔ Australia link the 14B's here-first split (flow) ran 15.8 / 39.0
//! tok/s on prose / code where the same two halves turned round (stream) ran
//! 11.5 / 27.4 — and 7.6 / 17.5 against 6.8 / 13.2 with the far card slowed,
//! here-first faster in four pairs of four (`real_link.sh` `TAG=j7`,
//! 2026-11-13). One figure for both priced them alike, so the hop charges
//! decided — and they lean to the shape that cannot flow: the one split the
//! real link explored ran peer-first. Each tail is now its own arm, measured,
//! trusted and explored on its own (the planner prices each,
//! `parallax::route_shortest_path`), since an estimate pooled over two arms
//! hides the better one. An exploration prices every tail not yet trusted at
//! that shape's own best and the plan takes the one that then wins, as UCB
//! pulls the arm of the highest index: with one figure for both it had to aim
//! at one tail, and a tail no route could form took every other turn.
//!
//! **And each kind of reply is priced by its own splits** ([`ReplyKind`],
//! FUTURE_WORK #469, 2026-11-17). A guess-check split's yield is its drafter's
//! agreement, and that differs by kind far more than a whole run's speed: the
//! 14B over a 308 ms link ran code at 26.9-27.2 tok/s split against 16.0-17.2
//! here alone, prose at 11.7-11.8 against 13.5-13.6 (2026-11-16) — one figure
//! across both priced a prose reply near code after code-heavy use, onto a
//! split slower than local. Every split is recorded under its tail's figure of
//! every kind (what an `Unsure` request reads) AND its predicted kind's
//! (`pipeline::reply_kind`, the one scoring, asked at plan and at record
//! time); a kind's splits are trusted at [`BEFORE_TRUSTED`], and before then
//! stand beside ONE reply's worth of what the kind is believed to yield: the
//! prior, and the other kinds' splits — code's and prose's moved by the ratio
//! the two have measured ([`CODE_OVER_PROSE`], #696). One reply is one draw:
//! counted for a quarter of that, the belief let the 14B's first prose reply
//! alone (2.74 and 3.29 tokens a round) plan the next one onto a split that
//! made 2.08 and 2.25 and lost to the whole hand-off (2026-12-22, #702).
//! **A kind is explored on its own** (#696): one prose split beside the
//! optimism priced a code question at 2.8 a round where code yields 5, and the
//! exploration that would have shown it was spent on prose.
//!
//! **And a split ANOTHER computer leads is counted apart** (FUTURE_WORK #492,
//! 2026-11-29): a delegated split (#143) — a plan none of which is held here,
//! handed to the holder of its first layers to lead — sends no round from here,
//! and its head guesses with what IT holds, so its yield is known only as an
//! outcome: the reply's decode on THIS node's clock (never the head's own
//! report — a peer's timing is a floor, never a discount) against the plan's
//! own price of one pass ([`SplitRounds::record_led`]). Priced at one pass a
//! token while it went unmeasured, a led chain whose head's tree flowed ran
//! 17.96 tok/s where the same chain driven from the asker ran 7.75 (a 3B over
//! 150 ms, `split_rig.sh remote`), and a led alternative lost to plans that ran
//! slower. Measured only, no prior: a head's drafter and where it lands are
//! not known from here, and a wrong credit loses (the 7B rig, the head's
//! drafter on its processor: led 9.4-10.2 tok/s against driven 13.1-20.4). Not
//! explored apart: every asker holding none of a model's parts delegates, so
//! the arm is pulled where it can be. Prior art: vLLM's "mean acceptance
//! length" and SmartSpec steer by a MEASURED tokens a verification step; an
//! arm pulled is priced as it paid (UCB, Auer et al. 2002).
//!
//! **And so is a split driven from here whose FIRST layers run on another
//! computer** ([`SplitHead`], FUTURE_WORK #573, 2026-12-10), per tail: the
//! block drafter guesses only beside this node's first segment from layer 0,
//! so a model it alone guesses for runs such a split plain. Counted into the
//! tails' figures, the 27B's split starting in Australia read one token a
//! pass and pulled the figure of the split starting here (2.5-2.8) down to
//! 1.34-1.45 — the plain split priced as if it guessed, the guessing one as
//! if it barely did. From the same prior until its own are trusted (a
//! drafter's stream guesses for it too); never explored
//! ([`SplitRounds::far_head_tokens_per_round`]).
//!
//! [`BEFORE_TRUSTED`]: super::recent_by_model::BEFORE_TRUSTED

use super::recent_by_model::RecentByModel;
use crate::storage::db::Database;

/// What a stored round means. 1: the prompt pass is a round, and a flow or a
/// stream counts the round trips it waited (`round_trips_waited`, v0.3.261).
/// 2: kept per [`SplitTail`] (#3 (j5)) — a figure of 1 is both shapes'
/// together, which priced the slower like the faster. 3: a split whose
/// first layers ran on another computer is kept apart ([`SplitHead`], #573) —
/// a figure of 2 counted its one token a round into the tail's, beside the
/// splits a guesser here drove.
/// Bump it where a round comes to be counted another way, so a figure
/// counted the old way is never priced.
const ROUNDS_COUNTED_AS: u32 = 3;

/// Where a split's LAST segment runs — the shape its guesses take
/// (`pipeline::dsd`: a tail far away lets the tree flow there, a tail here
/// keeps the stream), so the yield a round is measured and priced per tail.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SplitTail {
    /// This node runs the model's last layers.
    Here,
    /// Another computer does.
    Far,
}

impl SplitTail {
    /// Both.
    pub const BOTH: [SplitTail; 2] = [SplitTail::Far, SplitTail::Here];

    /// The tail of a plan whose last segment runs on `last`.
    pub fn of(last: &crate::types::NodeId, here: &crate::types::NodeId) -> Self {
        if last == here {
            Self::Here
        } else {
            Self::Far
        }
    }

    /// The key its figures are kept under.
    fn key(self, model: &str) -> String {
        match self {
            Self::Here => format!("{model}\u{1f}here"),
            Self::Far => format!("{model}\u{1f}far"),
        }
    }
}

/// The key a split another computer LEADS is kept under (#492): apart from
/// both tails of a split driven from here.
fn led_key(model: &str) -> String {
    format!("{model}\u{1f}led")
}

/// Where the FIRST layers of a split this node drives run — which guessers
/// can guess for it (FUTURE_WORK #573). The block drafter guesses only beside
/// this node's first segment from layer 0 (`block_draft::SplitBlockDrafter::
/// for_plan`); a drafter model's stream guesses either way (the 14B's split
/// turned round ran 27.4 tok/s on code, 2026-11-13), and the n-gram loop
/// where its copies have been paying (`ngram_only_spec::eligible`). So the
/// yield of each shape is its own. Measured (Qwen3.8-27B, a recurrent model
/// with no drafter but the block one, 160-token replies, this node's card on
/// layers 0-21 against Australia's on 0-63, 2026-12-10): the split starting
/// here took 57-63 decode rounds (2.5-2.8 tokens a round), the one starting in
/// Australia 159 (one a pass) — and both were priced at the 1.34-1.45 their
/// mix read.
///
/// Prior art: the pipeline-parallel speculation papers fix where the drafter
/// sits — the first stage (PPSD, SPD arXiv 2605.30852), a card of its own
/// (SpecPipe arXiv 2504.04104), inside the pipeline (PipeDec) — so the yield
/// they report belongs to that one configuration; none plans across shapes
/// with and without a guesser. A shape is an arm, priced by what IT paid (UCB,
/// Auer et al. 2002), never by a mean pooled over arms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SplitHead {
    /// This node runs the model's first layers.
    Here,
    /// Another computer does, and this node drives the split.
    Far,
}

impl SplitHead {
    /// The head of a plan whose first segment runs on `first`.
    pub fn of(first: &crate::types::NodeId, here: &crate::types::NodeId) -> Self {
        if first == here {
            Self::Here
        } else {
            Self::Far
        }
    }

    /// Are splits kept and priced apart by their head at all (#573)? The one
    /// switch both halves read — [`SplitRounds::record_finished`] and the
    /// planner's head passes — so its control arm is the build before it on
    /// both. `SWARMLLM_YIELD_BY_HEAD=0` (read once): one figure per tail, every
    /// head pooled into it, as before.
    pub fn kept_apart() -> bool {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        !*OFF.get_or_init(|| std::env::var("SWARMLLM_YIELD_BY_HEAD").is_ok_and(|v| v == "0"))
    }
}

/// Which guesser a finished split's reply was guessed by — the arm its yield
/// is kept under (gotcha #1323, 2026-12-17). [`Self::WithoutTheDrafter`] is
/// a split of a model the planner leaves a drafter MODEL room for
/// (`scheduler::engine_drafter_room_for`, the room plan's own question)
/// guessed without it — a plain plan that left it no room
/// (`scheduler::the_plan_beside_the_drafter`), or the pace arbiter choosing
/// the n-gram loop (`dsd_flow::the_loop_takes_this_reply`) — kept apart and
/// read only for a plain plan that leaves the drafter no room.
/// [`Self::AsPlanned`] is every other split: the keys every figure was kept
/// under before, read for every candidate, explored as before.
///
/// Why: on 2026-12-17 the 27B's two plans pooled into one far-tail figure —
/// the drafter's flow beside one layer here (0.57 tokens a round trip waited,
/// AU running 21 of its layers on its processor) and the plain split's loop
/// with the block drafter (3.1) — read as 1.0 for the one, and the other
/// priced at a token a round for having no drafter beside it: 37.9 against
/// 36.4 s, where they ran 46 against 28. Multi-drafter speculation keeps its
/// figures per drafter for the same reason (MetaSD, BanditSpec's arms;
/// HedgeSpec scores every drafter apart, arXiv 2510.20064).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SplitGuesser {
    #[default]
    AsPlanned,
    WithoutTheDrafter,
}

impl SplitGuesser {
    /// Whether [`Self::WithoutTheDrafter`] is kept apart. `SWARMLLM_YIELD_BY_GUESSER=0`
    /// (read once): every split under the planned guesser's figure, and a
    /// plain plan leaving the drafter no room priced at a token a round, as
    /// before.
    pub fn kept_apart() -> bool {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        !*OFF.get_or_init(|| std::env::var("SWARMLLM_YIELD_BY_GUESSER").is_ok_and(|v| v == "0"))
    }
}

/// The key a split of `base`'s shape guessed without the drafter is kept
/// under ([`SplitGuesser::WithoutTheDrafter`]).
fn without_the_drafter_key(base: String) -> String {
    format!("{base}\u{1f}nodrafter")
}

impl SplitTail {
    /// The key a split driven from here with its first layers on another
    /// computer and its last at this tail is kept under (#573): apart from
    /// both tails of one whose first layers ran here, and from a split
    /// another computer leads.
    fn far_head_key(self, model: &str) -> String {
        format!("{}\u{1f}farhead", self.key(model))
    }
}

/// The key one KIND of reply's figures are kept under beside `key`'s (#469);
/// `None` for [`ReplyKind::Unsure`], which reads the figure of every kind.
fn kind_key_of(key: &str, kind: ReplyKind) -> Option<String> {
    kind.word().map(|word| format!("{key}\u{1f}{word}"))
}

/// What kind of reply a request is likely to get — the kind its split yields
/// a round by (FUTURE_WORK #469). Scored from the request before planning by
/// ONE function (`pipeline::reply_kind`), at plan time AND where the split is
/// recorded, so a figure describes the requests it prices: the key is the
/// PREDICTED kind, and a misjudged request is learned under the kind it was
/// predicted as, the kind its next sibling will be priced as.
///
/// Why: a guess-check split's yield is mostly its drafter's agreement, and
/// that differs by kind far more than a whole run's speed does — the 14B over
/// a 308 ms link (a US RTX 3080 Ti, the flow, 2026-11-16) ran code at 26.9-27.2
/// tok/s against 16.0-17.2 here alone, and prose at 11.7-11.8 against
/// 13.5-13.6. One figure across kinds priced prose near code after code-heavy
/// use, so a prose reply could be planned onto a split slower than local.
/// Prior art: SmartSpec/TurboSpec (arXiv 2406.14066) steers by one global
/// acceptance average — our weakness; BanditSpec (2505.15141) keeps means per
/// request; acceptance differs by task type (2604.14682: chat high, math low).
/// No published system plans per request from a predicted kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ReplyKind {
    /// Code: the request shows or asks for it.
    Code,
    /// Plain writing.
    Prose,
    /// Held to a shape: tools offered, or a reply held to JSON.
    Structured,
    /// Too little to tell: priced from every kind's splits together, as
    /// before #469.
    #[default]
    Unsure,
}

impl ReplyKind {
    /// How many there are: one exploration schedule each ([`Exploring`]).
    const KINDS: usize = Self::Unsure as usize + 1;

    /// The word its figures are kept under; `None` for [`Self::Unsure`].
    fn word(self) -> Option<&'static str> {
        match self {
            Self::Unsure => None,
            kind => Some(kind.as_str()),
        }
    }

    /// Its name in a log line.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Code => "code",
            Self::Prose => "prose",
            Self::Structured => "structured",
            Self::Unsure => "unsure",
        }
    }
}

/// How many tokens a round a code reply's split yields for each one a prose
/// reply's does, where a drafter guesses beside this computer's first layers:
/// the smaller of the two models measured (Qwen3.8 27B 1.8, Qwen2.5 14B 2.4:
/// 5.1-5.3 a round against 2.1-2.2, 2026-12-22). What prices a kind from the
/// other's splits (#696), so each errs toward the other, and a code reply from
/// the drafter's prior, which is prose's.
///
/// Prior art: a partially pooled estimate — a group with little data of its
/// own leans on the pool's figure moved by the group's known effect (Gelman &
/// Hill 2007, ch. 12) — and is dropped once the kind's own are trusted.
pub const CODE_OVER_PROSE: f64 = 1.8;

/// `SWARMLLM_OTHER_KINDS_YIELD=shared` prices a kind of reply from the other's
/// yield as it is, as before #696 — an A/B inside one binary.
/// Read once.
fn the_other_kinds_yield_is_shared() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SWARMLLM_OTHER_KINDS_YIELD").is_ok_and(|v| v.trim() == "shared")
    })
}

/// The rounds a reply whose forwards overlap waited: its decode time over the
/// least time any of its forwards took to be answered, at most the forwards it
/// sent — `0` until one has been answered (none then waited a round).
///
/// The price charges a split ROUND by round, a round being one crossing of
/// every hop and one pass of each segment (`NodeCandidate::rounds_entered`). A
/// path that waits for each answer before sending again spends one of those a
/// round and counts each as it leaves. One that keeps forwards in flight does
/// not: the 14B's flow over Thailand ↔ Australia sent 252-322 forwards for a
/// 160-token prose reply (2026-10-29), counted one a forward they read 0.5
/// tokens a round — floored to 1, so a split that ran at 7-9 tokens a second
/// was priced at about 2, and, the figure being per model, every other split
/// of the model with it (one such reply among four tree-round replies took
/// their 4 tokens a round to 1.7). Its decode over its least answer is the
/// rounds it waited in the price's own unit: 37-50 for those replies (3.2-4.3
/// tokens a round, 7.7-10.3 on code), and 90-98 (1.6-1.8) where the far card
/// was saturated (36 of 48 layers there, answers queued up to 2.2 s), so a
/// queue is charged, not hidden. The least answer, not a mean: a queued one is
/// the queue's time, which the count must then show as rounds. At most one a
/// forward, so no reply is priced slower than that count priced it.
pub fn round_trips_waited(decode_ms: f64, least_answer_ms: Option<f64>, forwards: u32) -> u32 {
    let Some(least) = least_answer_ms.filter(|ms| ms.is_finite() && *ms > 0.0) else {
        return 0;
    };
    if forwards == 0 || !decode_ms.is_finite() {
        return 0;
    }
    let waited = (decode_ms.max(0.0) / least).ceil();
    // `as` saturates a float past `u32::MAX`; the clamp then holds it.
    (waited as u32).clamp(1, forwards)
}

pub struct SplitRounds {
    /// (tokens, rounds) of each recent split, oldest first.
    recent: RecentByModel<(u32, u32)>,
    /// Each model's exploration schedules ([`Self::prior_for_request`]);
    /// memory only — a restart starts it over.
    exploring: dashmap::DashMap<String, Exploring>,
    /// The same for the arm without the drafter
    /// ([`Self::without_the_drafter_prior_for_request`]); memory only.
    exploring_without: dashmap::DashMap<String, ExploringWithout>,
}

/// When a model's split guessed without its drafter is next priced at
/// [`YieldPrior::Explore`] — [`Exploring`]'s schedule for one arm.
#[derive(Clone, Copy, Debug, Default)]
struct ExploringWithout {
    schedule: Schedule,
    last: Option<(uuid::Uuid, YieldPrior)>,
}

/// What a split of a model is expected to yield a round before this node has
/// measured [`BEFORE_TRUSTED`](super::recent_by_model::BEFORE_TRUSTED) of
/// them — a REQUIRED argument of [`SplitRounds::tokens_per_round`], chosen by
/// `pipeline::split_yield_prior` and carried by the plan
/// (`PromptPlan::with_guessing_ahead`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum YieldPrior {
    /// A drafter held here would guess for it: one reply of
    /// [`PRIOR_REPLY_TOKENS`] at Leviathan's tokens a round for the γ
    /// controller's opening acceptance and its largest step
    /// (`AcceptanceEstimate::new`'s α 0.7, `GAMMA_STEP` 2: 2.19). The low end
    /// of what drafted splits measured here — 1.64 on two processors
    /// (2026-10-19), 2.2 on the 70B, 3.2-4.3 prose and 7.7-10.3 code where a
    /// tree flowed (2026-10-29) — so it lets a split run, never oversells one.
    Drafter,
    /// [`Self::Drafter`] for the request [`SplitRounds::prior_for_request`]
    /// explores with: one reply at the best the split's shape has measured
    /// ([`Shape::explored_tokens_a_round`]), so a split that would win at that
    /// yield is planned, run and measured.
    Explore,
    /// Nothing guesses but the n-gram loop's copies, or the plan has no
    /// request behind it: one round a token until measured, as before.
    #[default]
    None,
}

/// How a split's guesses reach the computer that checks them, which sets how
/// many tokens a round trip can carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    /// The first layers here and the last far away: the drafter's tree goes on
    /// growing there while the answers come back (`pipeline::dsd_flow`).
    Flows,
    /// Any other split the drafter guesses for from here: a stream of a few
    /// guesses a round trip (`pipeline::dsd_stream`).
    Streams,
    /// Led by another computer, or guessed without the drafter: what guesses,
    /// if anything does, is not this node's to know, so nothing of the
    /// drafter's is assumed for it.
    Unknown,
}

impl Shape {
    /// The shape of a split driven from here that starts here, ending at `tail`.
    fn of(tail: SplitTail) -> Self {
        match tail {
            SplitTail::Far => Self::Flows,
            SplitTail::Here => Self::Streams,
        }
    }

    /// The tokens a round an explored split is priced at: the best its shape
    /// has measured for that kind of reply, the 14B's over Thailand ↔
    /// Australia. An arm not yet pulled is priced at what it might be, and one
    /// that cannot win even there is not tried.
    ///
    /// A flow made 7.7-10.3 a round trip waited on code and 3.2-4.3 on prose
    /// (2026-10-29), and at most 7.6 and 3.8 in 64 splits of December. A stream
    /// is three parts, here-there-here, the one shape that starts and ends here:
    /// at most 5.3 on code, 2.4 on prose (10 splits). Without the drafter, the
    /// 27B's loop made 3.1 on prose (2026-12-17).
    fn explored_tokens_a_round(self, kind: ReplyKind) -> f64 {
        match (self, kind) {
            (Self::Flows, ReplyKind::Prose) => 4.3,
            (Self::Flows, _) => 8.0,
            (Self::Streams, ReplyKind::Prose) => 2.4,
            (Self::Unknown, ReplyKind::Prose) => 3.1,
            (Self::Streams | Self::Unknown, _) => 5.3,
        }
    }

    /// The kind whose splits also tell something of `kind`'s, and the rounds
    /// each of its rounds counts for there ([`CODE_OVER_PROSE`]); `None` where
    /// no ratio was measured.
    fn told_by(self, kind: ReplyKind) -> Option<(ReplyKind, f64)> {
        if self == Self::Unknown || the_other_kinds_yield_is_shared() {
            return None;
        }
        match kind {
            ReplyKind::Code => Some((ReplyKind::Prose, 1.0 / CODE_OVER_PROSE)),
            ReplyKind::Prose => Some((ReplyKind::Code, CODE_OVER_PROSE)),
            ReplyKind::Structured | ReplyKind::Unsure => None,
        }
    }
}

/// Requests priced from the prior before the first is explored: the third.
/// The first two are priced honestly — a newcomer's first replies are not an
/// experiment — and give the reply length (`ReplyLengths`) and a whole
/// hand-off's speed their first samples.
pub const FIRST_EXPLORE_AFTER: u32 = 3;

/// The longest wait between two explorations, in requests priced from the
/// prior: each doubles the wait, so a split that keeps losing is tried ever
/// less often, never never.
pub const MOST_EXPLORE_AFTER: u32 = 64;

/// When a model's splits are next priced at [`YieldPrior::Explore`].
#[derive(Clone, Copy, Debug, Default)]
struct Exploring {
    /// One a [`ReplyKind`]: each is measured by its own splits, so one's
    /// exploration tells the other little (LinUCB keeps the bonus per arm and
    /// context, Li et al. 2010). Every request of the model counts in all of
    /// them, so a kind first asked for late is explored at once.
    by_kind: [Schedule; ReplyKind::KINDS],
    /// The last request answered, and its answer: a re-plan of the same
    /// request (`router::another_replan_is_due`) is answered the same and
    /// moves nothing.
    last: Option<(uuid::Uuid, YieldPriors)>,
}

/// The [`FIRST_EXPLORE_AFTER`]th request, then twice as many after each
/// exploration, up to [`MOST_EXPLORE_AFTER`].
#[derive(Clone, Copy, Debug)]
struct Schedule {
    /// Requests since the last exploration.
    since: u32,
    /// How many of them the next one waits for.
    after: u32,
}

impl Default for Schedule {
    fn default() -> Self {
        Self {
            since: 0,
            after: FIRST_EXPLORE_AFTER,
        }
    }
}

impl Schedule {
    /// One more request.
    fn count(&mut self) {
        self.since = self.since.saturating_add(1);
    }

    /// Does the request just counted explore? Taken where it does.
    fn take(&mut self) -> bool {
        let due = self.since >= self.after;
        if due {
            self.since = 0;
            self.after = self.after.saturating_mul(2).min(MOST_EXPLORE_AFTER);
        }
        due
    }
}

/// The tokens the belief a split starts from counts for beside those that have
/// run: one reply of the planner's assumed length
/// (`parallax::ASSUMED_FORWARD_PASSES`), so a first split of a typical length
/// already moves the figure as far as the belief holds it.
pub const PRIOR_REPLY_TOKENS: f64 = 64.0;

impl YieldPrior {
    /// The tokens a round a split is priced at before any has run; `None` for
    /// no prior. The drafter's opening figures are prose's: a code reply's are
    /// those at [`CODE_OVER_PROSE`].
    fn opening(self, shape: Shape, kind: ReplyKind) -> Option<f64> {
        match self {
            Self::Drafter => {
                let alpha = crate::inference::dsd_controller::AcceptanceEstimate::new().alpha();
                let of_prose = crate::inference::dsd_controller::expected_tokens_per_round(
                    alpha,
                    crate::inference::dsd_controller::GAMMA_STEP,
                );
                Some(match shape.told_by(kind) {
                    Some((ReplyKind::Prose, rounds_for_one)) => of_prose / rounds_for_one,
                    _ => of_prose,
                })
            }
            Self::Explore => Some(shape.explored_tokens_a_round(kind)),
            Self::None => None,
        }
    }
}

/// The prior each tail of a split is priced from (#3 (j5)): the same for both,
/// but where [`SplitRounds::prior_for_request`] explores one that is not yet
/// trusted beside one that is — and the prior of a split whose first layers
/// run on another computer (#573).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct YieldPriors {
    pub here: YieldPrior,
    pub far: YieldPrior,
    /// For a split starting on another computer, either tail: the drafter's
    /// where an ENGINE drafter guesses (its stream needs no layer of the
    /// model here), [`YieldPrior::None`] where only the file's guess head
    /// would (`pipeline::split_guess_head_here`: beside a first segment from
    /// layer 0 here). Never [`YieldPrior::Explore`]: not explored.
    pub far_head: YieldPrior,
}

impl YieldPriors {
    /// `prior` for both tails, and for a split starting elsewhere — never
    /// the explored one there.
    pub fn both(prior: YieldPrior) -> Self {
        Self {
            here: prior,
            far: prior,
            far_head: match prior {
                YieldPrior::Explore => YieldPrior::Drafter,
                prior => prior,
            },
        }
    }

    /// The prior a split with `tail` is priced from.
    pub fn of(self, tail: SplitTail) -> YieldPrior {
        match tail {
            SplitTail::Here => self.here,
            SplitTail::Far => self.far,
        }
    }

    /// These priors for a request that explores nothing: each explored tail at
    /// the drafter's, as [`SplitRounds::prior_for_request`] answers every
    /// request between two explorations.
    pub fn unexplored(self) -> Self {
        let ordinary = |prior| match prior {
            YieldPrior::Explore => YieldPrior::Drafter,
            prior => prior,
        };
        Self {
            here: ordinary(self.here),
            far: ordinary(self.far),
            far_head: ordinary(self.far_head),
        }
    }

    /// Does either tail explore?
    pub fn explores(self) -> bool {
        self.here == YieldPrior::Explore || self.far == YieldPrior::Explore
    }
}

impl From<YieldPrior> for YieldPriors {
    fn from(prior: YieldPrior) -> Self {
        Self::both(prior)
    }
}

/// Where a split's tokens a round came from, logged as `split_yield_from`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YieldFrom {
    /// The prior alone: no split of the model has finished here.
    Prior,
    /// The prior beside fewer splits than are trusted alone.
    PriorAndSplits,
    /// This node's own recent splits, nothing else.
    Splits,
    /// This node's own recent splits of the request's KIND of reply (#469).
    KindSplits,
    /// The kind's few splits beside one reply's worth of what the kind is
    /// believed to yield (#469, `SplitRounds::believed_of`).
    KindAndModel,
    /// No split of the kind: the other kind's, at [`CODE_OVER_PROSE`] (#696).
    OtherKind,
}

impl YieldFrom {
    /// Is the figure this node's own splits alone — of the model, or of its
    /// kind of reply?
    pub fn measured(self) -> bool {
        matches!(self, Self::Splits | Self::KindSplits)
    }
}

/// What a round of a model's split is expected to yield, and from what.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SplitYield {
    pub tokens_per_round: f32,
    pub from: YieldFrom,
}

impl Default for SplitRounds {
    fn default() -> Self {
        Self {
            recent: RecentByModel::new("split_rounds", ROUNDS_COUNTED_AS),
            exploring: dashmap::DashMap::new(),
            exploring_without: dashmap::DashMap::new(),
        }
    }
}

impl SplitRounds {
    /// A split of `model` this node drove, its last segment at `tail`, for a
    /// request predicted to get a `kind` of reply, produced `tokens` in
    /// `rounds`, the prompt pass included.
    pub fn record(&self, model: &str, tail: SplitTail, kind: ReplyKind, tokens: u32, rounds: u32) {
        self.note(&tail.key(model), kind, tokens, rounds);
    }

    /// Keep one finished split under `key`: with those of every kind (what an
    /// [`ReplyKind::Unsure`] request reads, so a record from before #469 still
    /// restores) AND its kind's. Either count at zero tells nothing.
    fn note(&self, key: &str, kind: ReplyKind, tokens: u32, rounds: u32) {
        if usable(&(tokens, rounds)) {
            if let Some(of_kind) = kind_key_of(key, kind) {
                self.recent.push(&of_kind, (tokens, rounds));
            }
            self.recent.push(key, (tokens, rounds));
        }
    }

    /// Are `model`'s splits with `tail` for a `kind` of reply trusted alone?
    fn trusted(&self, model: &str, tail: SplitTail, kind: ReplyKind) -> bool {
        let key = tail.key(model);
        let own = kind_key_of(&key, kind).unwrap_or(key);
        self.recent.with_trusted(&own, |_| ()).is_some()
    }

    /// The priors `request` for `model`, predicted to get a `kind` of reply,
    /// is priced with: `prior` for both tails, but [`YieldPrior::Explore`] for
    /// each whose splits of the kind are not yet trusted where `prior` is the
    /// drafter's and the kind's [`Schedule`] has come round. Each is then
    /// priced at its own shape's best, and the plan takes the one that wins.
    /// Asked once a planning attempt (`pipeline::split_yield_prior`); the same
    /// request asked again gets the same answer.
    pub fn prior_for_request(
        &self,
        model: &str,
        request: uuid::Uuid,
        kind: ReplyKind,
        prior: YieldPrior,
    ) -> YieldPriors {
        if prior != YieldPrior::Drafter {
            return YieldPriors::both(prior);
        }
        let tried = |tail| match self.trusted(model, tail, kind) {
            true => prior,
            false => YieldPrior::Explore,
        };
        let explored = YieldPriors {
            here: tried(SplitTail::Here),
            far: tried(SplitTail::Far),
            ..YieldPriors::both(prior)
        };
        let mut e = self.exploring.entry(model.to_string()).or_default();
        if let Some((asked, answer)) = e.last {
            if asked == request {
                return answer;
            }
        }
        e.by_kind.iter_mut().for_each(Schedule::count);
        let answer = if explored.explores() && e.by_kind[kind as usize].take() {
            explored
        } else {
            YieldPriors::both(prior)
        };
        e.last = Some((request, answer));
        answer
    }

    /// The tokens a round of `model`'s recent splits with `tail` yields for a
    /// request predicted to get a `kind` of reply (#469): the kind's own
    /// splits, once [`BEFORE_TRUSTED`](super::recent_by_model::BEFORE_TRUSTED)
    /// have finished — measured, never derived. Before then whatever there are
    /// of them beside one reply at what the kind is believed to yield
    /// (`believed_of`), or `None` where there is no prior and too few splits
    /// of any kind. Never below one: a round that yielded nothing (a stream's
    /// chunk sent on guesses that were then refused) overlapped another, and
    /// must not price a split above the one round a token it was priced at
    /// before.
    pub fn tokens_per_round(
        &self,
        model: &str,
        tail: SplitTail,
        kind: ReplyKind,
        prior: YieldPrior,
    ) -> Option<SplitYield> {
        self.yield_of(&tail.key(model), Shape::of(tail), kind, prior)
    }

    /// A split of `model` ANOTHER computer led (#492) — a delegated split,
    /// this node only asked — for a request predicted to get a `kind` of
    /// reply: `tokens` in what the plan's own price counts as `rounds` passes
    /// (`remote_generate::led_rounds`: its decode on this node's clock over
    /// the price of one pass, the prompt pass included). Kept apart from both
    /// tails of a split driven from here, of every kind and of its kind.
    pub fn record_led(&self, model: &str, kind: ReplyKind, tokens: u32, rounds: u32) {
        self.note(&led_key(model), kind, tokens, rounds);
    }

    /// The tokens a pass of `model`'s chains led by their head yielded, as
    /// [`Self::tokens_per_round`] reads a tail's — but measured only, with no
    /// prior and no exploration (module doc): `None` until
    /// [`BEFORE_TRUSTED`](super::recent_by_model::BEFORE_TRUSTED) have
    /// finished, and a led chain keeps one pass a token.
    pub fn led_tokens_per_round(&self, model: &str, kind: ReplyKind) -> Option<SplitYield> {
        self.yield_of(&led_key(model), Shape::Unknown, kind, YieldPrior::None)
    }

    /// A split of `model` this node drove with its first layers on ANOTHER
    /// computer ([`SplitHead::Far`], #573) and its last at `tail`, for a
    /// request predicted to get a `kind` of reply: `tokens` in `rounds`,
    /// counted as [`Self::record`] counts them. Kept apart from both tails of
    /// a split starting here, and from a led one; it moves no exploration —
    /// those try the tails of a split starting here.
    /// A split driven from here has finished: kept under its head's figures
    /// where heads are `kept_apart` ([`SplitHead::kept_apart`]), its tail's
    /// pooled figure otherwise — the one place
    /// `PipelineExecutor::note_split_rounds` records through, so the switch's
    /// off arm pools every head as the build before #573 did (a pre-release
    /// review, 2026-12-10: switched off, a split starting elsewhere was still
    /// kept out of the pooled figure the planner then read).
    ///
    /// A split of a model with a drafter guessed without it
    /// ([`SplitGuesser::WithoutTheDrafter`]) is kept apart from both, per head
    /// and tail as they are, and explores nothing (the module doc's arms are
    /// the planned guesser's).
    #[allow(clippy::too_many_arguments)]
    pub fn record_finished(
        &self,
        model: &str,
        head: SplitHead,
        tail: SplitTail,
        guesser: SplitGuesser,
        kind: ReplyKind,
        tokens: u32,
        rounds: u32,
        kept_apart: bool,
    ) {
        if guesser == SplitGuesser::WithoutTheDrafter && SplitGuesser::kept_apart() {
            let key = without_the_drafter_key(if kept_apart && head == SplitHead::Far {
                tail.far_head_key(model)
            } else {
                tail.key(model)
            });
            self.note(&key, kind, tokens, rounds);
            return;
        }
        if kept_apart && head == SplitHead::Far {
            self.record_far_head(model, tail, kind, tokens, rounds);
        } else {
            self.record(model, tail, kind, tokens, rounds);
        }
    }

    pub fn record_far_head(
        &self,
        model: &str,
        tail: SplitTail,
        kind: ReplyKind,
        tokens: u32,
        rounds: u32,
    ) {
        self.note(&tail.far_head_key(model), kind, tokens, rounds);
    }

    /// The tokens a round `model`'s splits of this `head` and `tail` yielded
    /// guessed WITHOUT the drafter it has ([`SplitGuesser::WithoutTheDrafter`]),
    /// for a request predicted to get a `kind` of reply — measured only, no
    /// prior: `None` until [`BEFORE_TRUSTED`](super::recent_by_model::BEFORE_TRUSTED)
    /// have finished, and always where [`SplitGuesser::kept_apart`] is off.
    /// What a plain plan leaving the drafter no room is priced at
    /// (`scheduler::the_plan_beside_the_drafter`), where it was one round a
    /// token.
    ///
    /// `prior` is [`Self::without_the_drafter_prior_for_request`]'s answer:
    /// [`YieldPrior::Explore`] now and then while the arm is untried, else
    /// none. A split starting on another computer is never explored.
    pub fn without_the_drafter_tokens_per_round(
        &self,
        model: &str,
        head: SplitHead,
        tail: SplitTail,
        kind: ReplyKind,
        prior: YieldPrior,
    ) -> Option<SplitYield> {
        if !SplitGuesser::kept_apart() {
            return None;
        }
        let far_head = SplitHead::kept_apart() && head == SplitHead::Far;
        let key = without_the_drafter_key(if far_head {
            tail.far_head_key(model)
        } else {
            tail.key(model)
        });
        let prior = match prior {
            YieldPrior::Explore if !far_head => YieldPrior::Explore,
            _ => YieldPrior::None,
        };
        self.yield_of(&key, Shape::Unknown, kind, prior)
    }

    /// The prior a plain plan of `model` leaving its drafter no room is priced
    /// at for `request`: [`YieldPrior::Explore`] on the
    /// [`FIRST_EXPLORE_AFTER`]th request so asked while no tail of the arm
    /// without the drafter is trusted, then twice as many after each, up to
    /// [`MOST_EXPLORE_AFTER`] — [`Self::prior_for_request`]'s schedule for this
    /// arm — else [`YieldPrior::None`] (measured only). The same request asked
    /// again gets the same answer.
    ///
    /// Why: measured only, the arm is empty on a fresh node — every newcomer's
    /// — so its plain plan is priced at a token a round against the room's
    /// drafter prior, may never run, and so is never measured: the 27B's
    /// plain split writes at 1.6× the room's (gotcha #1323). An arm not yet
    /// pulled is priced at what it might be, now and then, as each tail is.
    pub fn without_the_drafter_prior_for_request(
        &self,
        model: &str,
        request: uuid::Uuid,
    ) -> YieldPrior {
        if !SplitGuesser::kept_apart() || self.without_the_drafter_trusted(model) {
            return YieldPrior::None;
        }
        let mut e = self.exploring_without.entry(model.to_string()).or_default();
        if let Some((asked, answer)) = e.last {
            if asked == request {
                return answer;
            }
        }
        e.schedule.count();
        let answer = if e.schedule.take() {
            YieldPrior::Explore
        } else {
            YieldPrior::None
        };
        e.last = Some((request, answer));
        answer
    }

    /// Was `request` the last one of `model` answered
    /// [`Self::without_the_drafter_prior_for_request`], and does it explore?
    /// Reads the answer given; moves nothing. `false` where another request of
    /// the model was answered since.
    pub fn explores_without_the_drafter(&self, model: &str, request: uuid::Uuid) -> bool {
        self.exploring_without
            .get(model)
            .is_some_and(|e| e.last == Some((request, YieldPrior::Explore)))
    }

    /// Is either tail of `model`'s arm without the drafter trusted?
    fn without_the_drafter_trusted(&self, model: &str) -> bool {
        SplitTail::BOTH.into_iter().any(|tail| {
            self.recent
                .with_trusted(&without_the_drafter_key(tail.key(model)), |_| ())
                .is_some()
        })
    }

    /// [`Self::tokens_per_round`] for a split whose first layers run on
    /// another computer (#573): its own splits, from `prior`
    /// ([`YieldPriors::far_head`]) until they are trusted — an engine
    /// drafter's stream guesses for it as for one starting here — but never
    /// explored: an exploration tries the shapes a guesser beside the first
    /// layers can reach, and is counted by them.
    pub fn far_head_tokens_per_round(
        &self,
        model: &str,
        tail: SplitTail,
        kind: ReplyKind,
        prior: YieldPrior,
    ) -> Option<SplitYield> {
        let prior = match prior {
            YieldPrior::Explore => YieldPrior::Drafter,
            prior => prior,
        };
        self.yield_of(&tail.far_head_key(model), Shape::Streams, kind, prior)
    }

    /// [`Self::tokens_per_round`] for the splits of one `shape` kept under
    /// `key`.
    fn yield_of(
        &self,
        key: &str,
        shape: Shape,
        kind: ReplyKind,
        prior: YieldPrior,
    ) -> Option<SplitYield> {
        let of_kind = kind_key_of(key, kind);
        let own_key = of_kind.as_deref().unwrap_or(key);
        if let Some((tokens, rounds)) = self.recent.with_trusted(own_key, sums) {
            return Some(SplitYield {
                tokens_per_round: at_least_one(tokens, rounds),
                from: match kind {
                    ReplyKind::Unsure => YieldFrom::Splits,
                    _ => YieldFrom::KindSplits,
                },
            });
        }
        let own = self.recent.with_any(own_key, sums).unwrap_or((0.0, 0.0));
        // An exploration's optimism is never undone by another kind's splits:
        // one prose reply took it from 8 a round to 2.8 for the code question
        // after it, and the split it was to try lost again (#696).
        let believed_from_others = kind != ReplyKind::Unsure && prior != YieldPrior::Explore;
        let (believed, from) = if believed_from_others {
            self.believed_of(key, shape, kind, own, prior)?
        } else {
            (prior.opening(shape, kind)?, YieldFrom::Prior)
        };
        Some(SplitYield {
            tokens_per_round: at_least_one(
                PRIOR_REPLY_TOKENS + own.0,
                PRIOR_REPLY_TOKENS / believed + own.1,
            ),
            from: match (own.1 > 0.0, believed_from_others) {
                (false, _) => from,
                (true, true) => YieldFrom::KindAndModel,
                (true, false) => YieldFrom::PriorAndSplits,
            },
        })
    }

    /// What a round of a reply of `kind` is believed to yield, its `own` few
    /// splits left out: the splits of every other kind kept under `key` —
    /// code's and prose's moved to this kind by the ratio the two have
    /// measured — beside the `prior`'s one reply until there are enough to
    /// trust. `None` where that needs a prior and there is none.
    ///
    /// Taken as it was, one prose reply priced every code question after it at
    /// 2.08 tokens a round where code yields about 5: 13.7 s against 12.3 for
    /// handing the model over whole, so no code reply was split, and none was
    /// ever measured (Qwen2.5 14B, Thailand to Australia, 2026-12-22, #696).
    fn believed_of(
        &self,
        key: &str,
        shape: Shape,
        kind: ReplyKind,
        own: (f64, f64),
        prior: YieldPrior,
    ) -> Option<(f64, YieldFrom)> {
        let all = self.recent.with_any(key, sums).unwrap_or((0.0, 0.0));
        let mut tokens = (all.0 - own.0).max(0.0);
        let mut rounds = (all.1 - own.1).max(0.0);
        let mut from = YieldFrom::Splits;
        let told_by = shape.told_by(kind).and_then(|(other, rounds_for_one)| {
            let (_, others) = self.recent.with_any(&kind_key_of(key, other)?, sums)?;
            Some((others, rounds_for_one))
        });
        if let Some((others, rounds_for_one)) = told_by {
            // Each kind keeps its own last few, so the other's may reach
            // further back than those of every kind do.
            rounds += others.min(rounds) * (rounds_for_one - 1.0);
            from = YieldFrom::OtherKind;
        }
        let trusted = self.recent.with_trusted(key, |_| ()).is_some();
        if !trusted || rounds <= 0.0 {
            from = match from {
                _ if rounds <= 0.0 => YieldFrom::Prior,
                YieldFrom::OtherKind => YieldFrom::OtherKind,
                _ => YieldFrom::PriorAndSplits,
            };
            tokens += PRIOR_REPLY_TOKENS;
            rounds += PRIOR_REPLY_TOKENS / prior.opening(shape, kind)?;
        }
        Some((f64::from(at_least_one(tokens, rounds)), from))
    }

    /// The splits an earlier run stored (`recent_by_model`).
    pub(super) fn restore(&self, db: &Database) {
        self.recent.restore(db, usable);
    }

    /// Store the recent splits if one finished since the last write.
    pub(super) fn persist(&self, db: &Database) {
        self.recent.persist(db);
    }
}

/// A split with either count at zero tells nothing.
fn usable(&(tokens, rounds): &(u32, u32)) -> bool {
    tokens > 0 && rounds > 0
}

/// The tokens and rounds of `recent` splits, summed: a ratio of sums, never a
/// mean of ratios (module doc).
fn sums(recent: &std::collections::VecDeque<(u32, u32)>) -> (f64, f64) {
    recent.iter().fold((0.0, 0.0), |(t, r), &(tokens, rounds)| {
        (t + f64::from(tokens), r + f64::from(rounds))
    })
}

/// Tokens over rounds, never below one a round (`tokens_per_round`).
fn at_least_one(tokens: f64, rounds: f64) -> f32 {
    (tokens / rounds.max(1.0)).max(1.0) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::daemon::state::recent_by_model::{BEFORE_TRUSTED, RECENT};
    use ReplyKind::Unsure;
    use SplitTail::{Far, Here};

    /// The figure with no prior: measured, or `None`.
    fn measured(rounds: &SplitRounds, model: &str) -> Option<f32> {
        rounds
            .tokens_per_round(model, Here, Unsure, YieldPrior::None)
            .map(|y| y.tokens_per_round)
    }

    /// The figure is the recent splits' tokens over their rounds — a long
    /// reply weighs as its tokens do — once enough have finished.
    #[test]
    fn a_models_splits_yield_their_tokens_over_their_rounds() {
        let rounds = SplitRounds::default();
        for _ in 0..BEFORE_TRUSTED - 1 {
            rounds.record("m", Here, Unsure, 300, 100);
        }
        assert_eq!(measured(&rounds, "m"), None, "too few to trust");
        // A two-token reply in two rounds (the prompt pass and one step).
        rounds.record("m", Here, Unsure, 2, 2);
        let each = measured(&rounds, "m").expect("trusted");
        assert!((each - 902.0 / 302.0).abs() < 1e-4, "{each}");
        assert_eq!(measured(&rounds, "other"), None);
        // Nothing to learn from an empty reply or an uncounted one.
        rounds.record("m", Here, Unsure, 0, 5);
        rounds.record("m", Here, Unsure, 5, 0);
        assert!((measured(&rounds, "m").unwrap() - each).abs() < 1e-6);
    }

    /// A split another computer led is kept apart from both tails of one
    /// driven from here, of every kind and of its own, and priced only once
    /// measured: no prior stands in for a head this node cannot see (#492).
    #[test]
    fn a_led_splits_yield_is_kept_apart_and_priced_only_once_measured() {
        let rounds = SplitRounds::default();
        for _ in 0..BEFORE_TRUSTED - 1 {
            rounds.record_led("m", ReplyKind::Prose, 200, 50);
        }
        assert_eq!(
            rounds.led_tokens_per_round("m", Unsure),
            None,
            "too few, and no prior"
        );
        rounds.record_led("m", ReplyKind::Prose, 200, 50);
        let led = rounds.led_tokens_per_round("m", Unsure).expect("trusted");
        assert!((led.tokens_per_round - 4.0).abs() < 1e-4, "{led:?}");
        assert_eq!(led.from, YieldFrom::Splits);
        let prose = rounds
            .led_tokens_per_round("m", ReplyKind::Prose)
            .expect("its kind");
        assert_eq!(prose.from, YieldFrom::KindSplits);
        for tail in SplitTail::BOTH {
            assert_eq!(
                rounds.tokens_per_round("m", tail, Unsure, YieldPrior::None),
                None,
                "a led split measures neither tail of a driven one"
            );
        }
        let driven = SplitRounds::default();
        for _ in 0..BEFORE_TRUSTED {
            driven.record("m", Far, Unsure, 300, 30);
        }
        assert_eq!(driven.led_tokens_per_round("m", Unsure), None);
        // Nothing to learn from an empty reply or an uncounted one.
        rounds.record_led("m", Unsure, 0, 5);
        rounds.record_led("m", Unsure, 5, 0);
        assert_eq!(rounds.led_tokens_per_round("m", Unsure), Some(led));
    }

    /// FUTURE_WORK #573: a split driven from here whose first layers ran on
    /// another computer is kept apart, per tail — the 27B's one-a-pass split
    /// starting in Australia no longer pulls down the 2.5-2.8 of the one
    /// starting here, nor the reverse. Before its own are trusted it starts
    /// from the same prior, never the optimistic one: it is not explored.
    #[test]
    fn a_split_starting_elsewhere_is_counted_apart_per_tail() {
        let rounds = SplitRounds::default();
        for _ in 0..BEFORE_TRUSTED {
            rounds.record("m", Here, Unsure, 160, 60);
            rounds.record_far_head("m", Here, Unsure, 160, 160);
        }
        let here = measured(&rounds, "m").expect("trusted");
        assert!((here - 160.0 / 60.0).abs() < 1e-4, "{here}");
        let far_head = rounds
            .far_head_tokens_per_round("m", Here, Unsure, YieldPrior::None)
            .expect("trusted");
        assert_eq!(far_head.tokens_per_round, 1.0);
        assert_eq!(far_head.from, YieldFrom::Splits);
        assert_eq!(
            rounds.far_head_tokens_per_round("m", Far, Unsure, YieldPrior::None),
            None,
            "its other tail measured nothing"
        );
        assert_eq!(rounds.led_tokens_per_round("m", Unsure), None);

        // Untrusted: the prior, as for a split starting here — but an
        // exploration's optimism only ever on a split starting here.
        let fresh = SplitRounds::default();
        let drafter = fresh
            .far_head_tokens_per_round("m", Far, Unsure, YieldPrior::Drafter)
            .expect("the prior");
        assert_eq!(drafter.from, YieldFrom::Prior);
        assert_eq!(
            fresh.far_head_tokens_per_round("m", Far, Unsure, YieldPrior::Explore),
            Some(drafter)
        );
        assert!(
            fresh
                .tokens_per_round("m", Far, Unsure, YieldPrior::Explore)
                .unwrap()
                .tokens_per_round
                > drafter.tokens_per_round
        );
        // A split starting elsewhere measures neither tail explored.
        for _ in 0..BEFORE_TRUSTED {
            fresh.record_far_head("m", Far, Unsure, 300, 30);
        }
        assert!(!fresh.trusted("m", Far, Unsure));
    }

    /// `SWARMLLM_YIELD_BY_HEAD=0` is the build before #573 on BOTH halves: a
    /// finished split starting elsewhere is pooled into its tail's figure, as
    /// one starting here is. A pre-release review found the off arm keeping it
    /// apart while the planner, switched off, read only the pooled figure —
    /// neither build.
    #[test]
    fn switched_off_a_split_starting_elsewhere_is_pooled_as_before() {
        use super::SplitGuesser::AsPlanned;
        use super::SplitHead::{Far as FarHead, Here as HereHead};
        let apart = SplitRounds::default();
        let pooled = SplitRounds::default();
        for _ in 0..BEFORE_TRUSTED {
            for (r, kept_apart) in [(&apart, true), (&pooled, false)] {
                r.record_finished("m", HereHead, Here, AsPlanned, Unsure, 160, 60, kept_apart);
                r.record_finished("m", FarHead, Here, AsPlanned, Unsure, 160, 160, kept_apart);
            }
        }
        let here = |r: &SplitRounds| measured(r, "m").expect("trusted");
        assert!(
            (here(&apart) - 160.0 / 60.0).abs() < 1e-4,
            "{}",
            here(&apart)
        );
        assert!(
            (here(&pooled) - 320.0 / 220.0).abs() < 1e-4,
            "{}",
            here(&pooled)
        );
        assert!(apart
            .far_head_tokens_per_round("m", Here, Unsure, YieldPrior::None)
            .is_some());
        assert_eq!(
            pooled.far_head_tokens_per_round("m", Here, Unsure, YieldPrior::None),
            None
        );
    }

    /// **A split guessed without the drafter its model has is kept apart from
    /// the drafter's figure** (gotcha #1323). The 27B on 2026-12-17: the
    /// drafter's flow beside one layer here wrote 160 tokens in 282 round trips
    /// waited, the plain split's loop 160 in 52. Pooled, the far tail read one
    /// token a round for both plans; apart, the drafter's figure keeps its own
    /// (floored to one) and the plain plan is priced at the loop's 3.1. Fails
    /// with `SWARMLLM_YIELD_BY_GUESSER=0`.
    #[test]
    fn a_split_guessed_without_the_drafter_is_kept_apart_from_the_drafters_figure() {
        use super::SplitGuesser::{AsPlanned, WithoutTheDrafter};
        use super::SplitHead::Here as HereHead;
        let r = SplitRounds::default();
        for _ in 0..BEFORE_TRUSTED {
            r.record_finished("m", HereHead, Far, AsPlanned, Unsure, 160, 282, true);
            r.record_finished("m", HereHead, Far, WithoutTheDrafter, Unsure, 160, 52, true);
        }
        let drafters = r
            .tokens_per_round("m", Far, Unsure, YieldPrior::Drafter)
            .expect("trusted");
        assert_eq!(drafters.tokens_per_round, 1.0, "{drafters:?}");
        let without = r
            .without_the_drafter_tokens_per_round("m", HereHead, Far, Unsure, YieldPrior::None)
            .expect("trusted");
        assert!(
            (without.tokens_per_round - 160.0 / 52.0).abs() < 1e-4,
            "{without:?}"
        );
        // Measured only: no prior stands in for a split never run without it.
        let fresh = SplitRounds::default();
        fresh.record_finished("m", HereHead, Far, WithoutTheDrafter, Unsure, 160, 52, true);
        assert_eq!(
            fresh.without_the_drafter_tokens_per_round(
                "m",
                HereHead,
                Far,
                Unsure,
                YieldPrior::None
            ),
            None
        );
        // And it measures no tail: the drafter's figure still has none.
        assert!(!r.trusted("n", Far, Unsure));
        r.record_finished("n", HereHead, Far, WithoutTheDrafter, Unsure, 160, 52, true);
        let drafters = r.tokens_per_round("n", Far, Unsure, YieldPrior::Drafter);
        assert_eq!(drafters.map(|y| y.from), Some(YieldFrom::Prior));
    }

    /// **The arm without the drafter is explored while it is untried**
    /// (gotcha #1323): measured only, a fresh node's plain plan leaving the
    /// drafter no room is priced at a token a round and may never run. On the
    /// tails' schedule — the third request, then the sixth after it — and a
    /// re-plan of one request is answered the same; once a tail of the arm is
    /// trusted, never again. Fails with the schedule taken out.
    #[test]
    fn an_untried_arm_without_the_drafter_is_explored_on_the_tails_schedule() {
        use super::SplitGuesser::WithoutTheDrafter;
        use super::SplitHead::{Far as FarHead, Here as HereHead};
        let r = SplitRounds::default();
        let ask = |r: &SplitRounds| {
            let request = uuid::Uuid::new_v4();
            let answer = r.without_the_drafter_prior_for_request("m", request);
            assert_eq!(
                r.without_the_drafter_prior_for_request("m", request),
                answer,
                "a re-plan moves nothing"
            );
            assert_eq!(
                r.explores_without_the_drafter("m", request),
                answer == YieldPrior::Explore,
                "the answer given is the answer read back"
            );
            assert!(!r.explores_without_the_drafter("m", uuid::Uuid::new_v4()));
            answer
        };
        let answers: Vec<YieldPrior> = (0..9).map(|_| ask(&r)).collect();
        let explored: Vec<usize> = answers
            .iter()
            .enumerate()
            .filter(|(_, a)| **a == YieldPrior::Explore)
            .map(|(i, _)| i + 1)
            .collect();
        assert_eq!(explored, vec![3, 9], "{answers:?}");
        // Explored, the plain plan is priced at what it might be — never a
        // split starting on another computer.
        let explored_yield = r
            .without_the_drafter_tokens_per_round("m", HereHead, Far, Unsure, YieldPrior::Explore)
            .expect("explored");
        assert!(explored_yield.tokens_per_round > 2.0, "{explored_yield:?}");
        assert_eq!(
            r.without_the_drafter_tokens_per_round("m", FarHead, Far, Unsure, YieldPrior::Explore),
            None
        );
        // Trusted, never explored again.
        for _ in 0..BEFORE_TRUSTED {
            r.record_finished("m", HereHead, Far, WithoutTheDrafter, Unsure, 160, 52, true);
        }
        assert!((0..70).all(|_| ask(&r) == YieldPrior::None));
    }

    /// A plain loop reads exactly one token a round, and a stream whose
    /// chunks were refused never reads below it.
    #[test]
    fn a_round_is_never_priced_at_less_than_a_token() {
        let rounds = SplitRounds::default();
        for _ in 0..BEFORE_TRUSTED {
            rounds.record("plain", Here, Unsure, 40, 40);
            rounds.record("wasted", Here, Unsure, 10, 14);
        }
        assert_eq!(measured(&rounds, "plain"), Some(1.0));
        assert_eq!(measured(&rounds, "wasted"), Some(1.0));
    }

    /// A reply whose forwards overlapped is counted the round trips it waited:
    /// the 14B's flows on the real TH ↔ AU link (2026-10-29), at an even split
    /// and with the far card saturated, against their own lines.
    #[test]
    fn overlapping_forwards_are_counted_the_round_trips_they_waited() {
        // flowed 19.8 s, least answer 445 ms, 292 forwards, 160 tokens.
        let even = round_trips_waited(19_800.0, Some(445.0), 292);
        assert_eq!(even, 45);
        assert!((160.0 / even as f64 - 3.56).abs() < 0.01);
        // Saturated (12 of 48 here): 53.7 s, least 548 ms, 409 forwards.
        let saturated = round_trips_waited(53_700.0, Some(548.0), 409);
        assert_eq!(saturated, 98);
        assert!(160.0 / (saturated as f64) < 160.0 / (even as f64) / 2.0);
        // Never more than a round a forward: one sent at a time, each waited on
        // behind this node's own slow work, is one round each.
        assert_eq!(round_trips_waited(10_000.0, Some(100.0), 12), 12);
        // Nothing answered, nothing sent, nothing measurable: no round.
        assert_eq!(round_trips_waited(5_000.0, None, 10), 0);
        assert_eq!(round_trips_waited(5_000.0, Some(400.0), 0), 0);
        assert_eq!(round_trips_waited(5_000.0, Some(0.0), 10), 0);
        assert_eq!(round_trips_waited(f64::NAN, Some(400.0), 10), 0);
        // A decode shorter than a round trip still waited one.
        assert_eq!(round_trips_waited(10.0, Some(400.0), 3), 1);
    }

    /// **A split with a drafter is priced from a prior until its own splits
    /// are trusted** (#3 (j)): one reply of 64 tokens at Leviathan's 2.19 a
    /// round (α 0.7, γ 2) before any has run; that reply beside the splits
    /// that have, in one ratio of sums; then the splits alone, exactly as
    /// without a prior. Without a drafter there is no prior.
    #[test]
    fn a_split_with_a_drafter_starts_from_the_prior_until_its_own_are_trusted() {
        let rounds = SplitRounds::default();
        let cold = rounds
            .tokens_per_round("m", Here, Unsure, YieldPrior::Drafter)
            .expect("a prior");
        assert!((cold.tokens_per_round - 2.19).abs() < 0.005, "{cold:?}");
        assert_eq!(cold.from, YieldFrom::Prior);
        assert_eq!(
            measured(&rounds, "m"),
            None,
            "no drafter: one round a token"
        );

        // A first split that kept 4 a round pulls it up, one that kept ~1 down.
        let prior_rounds = PRIOR_REPLY_TOKENS / f64::from(cold.tokens_per_round);
        rounds.record("good", Here, Unsure, 160, 40);
        let good = rounds
            .tokens_per_round("good", Here, Unsure, YieldPrior::Drafter)
            .unwrap();
        assert_eq!(good.from, YieldFrom::PriorAndSplits);
        let expect = (PRIOR_REPLY_TOKENS + 160.0) / (prior_rounds + 40.0);
        assert!(
            (f64::from(good.tokens_per_round) - expect).abs() < 0.01,
            "{good:?}"
        );
        assert!(good.tokens_per_round > cold.tokens_per_round);
        rounds.record("poor", Here, Unsure, 120, 118);
        let poor = rounds
            .tokens_per_round("poor", Here, Unsure, YieldPrior::Drafter)
            .unwrap();
        assert!(poor.tokens_per_round < cold.tokens_per_round, "{poor:?}");
        assert!(poor.tokens_per_round >= 1.0);
        assert_eq!(
            measured(&rounds, "good"),
            None,
            "still too few to trust alone"
        );

        // Trusted: the splits alone, the prior gone.
        for _ in 1..BEFORE_TRUSTED {
            rounds.record("good", Here, Unsure, 160, 40);
        }
        let trusted = rounds
            .tokens_per_round("good", Here, Unsure, YieldPrior::Drafter)
            .unwrap();
        assert_eq!(trusted.from, YieldFrom::Splits);
        assert_eq!(trusted.tokens_per_round, 4.0);
        assert_eq!(measured(&rounds, "good"), Some(4.0));
    }

    /// The priors each of `n` fresh requests of `kind` is given.
    fn priors(rounds: &SplitRounds, kind: ReplyKind, n: usize) -> Vec<YieldPriors> {
        let ask =
            |_| rounds.prior_for_request("m", uuid::Uuid::new_v4(), kind, YieldPrior::Drafter);
        (0..n).map(ask).collect()
    }

    /// **An untried split is priced optimistically now and then** (#3 (j)):
    /// the third request, then the sixth after it, doubling to the cap; a
    /// re-plan of one request keeps its answer; splits trusted alone end it,
    /// and no other prior is ever explored.
    #[test]
    fn an_untried_split_is_explored_on_a_doubling_schedule() {
        let rounds = SplitRounds::default();
        let explores = |rounds: &SplitRounds, n| -> Vec<usize> {
            let asked = priors(rounds, Unsure, n);
            (1..=n).filter(|&i| asked[i - 1].explores()).collect()
        };
        assert_eq!(explores(&rounds, 400)[..6], [3, 9, 21, 45, 93, 157]);
        assert_eq!(explores(&rounds, 200).len(), 3, "every 64th from then on");

        // A re-plan of the same request is answered the same, and moves nothing.
        let fresh = SplitRounds::default();
        priors(&fresh, Unsure, 2);
        let third = uuid::Uuid::new_v4();
        let ask = || fresh.prior_for_request("m", third, Unsure, YieldPrior::Drafter);
        assert!(ask().explores());
        assert_eq!(ask(), ask(), "the re-plan explores too");
        assert!(ask().explores());

        for tail in SplitTail::BOTH {
            for _ in 0..BEFORE_TRUSTED {
                fresh.record("m", tail, Unsure, 160, 40);
            }
        }
        assert!(explores(&fresh, 200).is_empty(), "both trusted");
        for _ in 0..200 {
            let none =
                rounds.prior_for_request("n", uuid::Uuid::new_v4(), Unsure, YieldPrior::None);
            assert_eq!(none, YieldPriors::both(YieldPrior::None), "no drafter");
        }
    }

    /// **An exploration tries every shape not yet trusted, each at its own
    /// best** (#702): the plan takes the one that then wins. With one figure for
    /// both it aimed at one tail a turn, and a tail no route here can form took
    /// every other turn; the plain stream, priced at the flow's 8 a round, ran
    /// where the flow would have written twice as fast.
    #[test]
    fn an_exploration_tries_every_shape_not_yet_trusted_at_its_own_best() {
        use ReplyKind::{Code, Prose};
        let rounds = SplitRounds::default();
        let explored = priors(&rounds, Code, 3)[2];
        assert_eq!(
            (explored.here, explored.far),
            (YieldPrior::Explore, YieldPrior::Explore)
        );
        assert_eq!(
            explored.far_head,
            YieldPrior::Drafter,
            "never one starting elsewhere"
        );
        let at = |tail, kind| {
            let y = rounds.tokens_per_round("m", tail, kind, YieldPrior::Explore);
            y.unwrap().tokens_per_round
        };
        for kind in [Code, Prose, Unsure] {
            assert!(
                at(Far, kind) > at(Here, kind),
                "a flow carries more a round trip"
            );
        }
        assert!(at(Far, Code) > at(Far, Prose));

        // Trusted, a tail keeps its own figure while the other is explored.
        for _ in 0..BEFORE_TRUSTED {
            rounds.record("m", Far, Code, 160, 32);
        }
        let explored = priors(&rounds, Code, 6)[5];
        assert_eq!(
            (explored.here, explored.far),
            (YieldPrior::Explore, YieldPrior::Drafter)
        );
        // A plan's tail is its last segment's machine.
        let (a, b) = (crate::types::NodeId([1; 32]), crate::types::NodeId([2; 32]));
        assert_eq!(SplitTail::of(&a, &a), Here);
        assert_eq!(SplitTail::of(&b, &a), Far);
    }

    /// **A kind of reply is explored on its own** (#696): prose and code asked in
    /// turn, whichever comes first, both are explored by their second question —
    /// where one schedule for both was spent on whichever came third, and the
    /// other waited six more.
    #[test]
    fn each_kind_of_reply_is_explored_by_its_second_question() {
        use ReplyKind::{Code, Prose};
        for order in [[Prose, Code], [Code, Prose]] {
            let rounds = SplitRounds::default();
            let asked: Vec<bool> = (0..4)
                .map(|i| priors(&rounds, order[i % 2], 1)[0].explores())
                .collect();
            assert_eq!(asked, [false, false, true, true], "{order:?}");
        }
    }

    /// A split measures the tail and the kind it ran, and nothing of another
    /// (#3 (j5)): on the real link the flow (tail far) ran 1.1-1.4x the stream
    /// (tail here), and one figure for both priced them alike.
    #[test]
    fn each_tail_of_a_split_is_measured_apart() {
        let rounds = SplitRounds::default();
        for _ in 0..BEFORE_TRUSTED {
            rounds.record("m", Here, Unsure, 160, 40);
        }
        let at = |tail| {
            let y = rounds.tokens_per_round("m", tail, Unsure, YieldPrior::Drafter);
            y.map(|y| (y.tokens_per_round, y.from)).unwrap()
        };
        assert_eq!(at(Here), (4.0, YieldFrom::Splits));
        assert_eq!(at(Far).1, YieldFrom::Prior, "the other tail has not run");
        assert!((at(Far).0 - 2.19).abs() < 0.005, "{:?}", at(Far));
    }

    #[test]
    fn only_the_most_recent_splits_count() {
        let rounds = SplitRounds::default();
        for _ in 0..RECENT {
            rounds.record("m", Here, Unsure, 400, 100);
        }
        for _ in 0..RECENT {
            rounds.record("m", Here, Unsure, 60, 60);
        }
        assert_eq!(measured(&rounds, "m"), Some(1.0));
    }

    /// #469: after code-heavy use, a prose request is priced at what prose
    /// splits yielded, not at the blend the code replies pulled up — and a
    /// request that cannot be told keeps the blend.
    #[test]
    fn each_kind_of_reply_is_priced_by_its_own_splits() {
        use ReplyKind::{Code, Prose};
        let rounds = SplitRounds::default();
        let read = |kind| {
            rounds
                .tokens_per_round("m", Here, kind, YieldPrior::None)
                .map(|y| (y.tokens_per_round, y.from))
        };
        for _ in 0..8 {
            rounds.record("m", Here, Code, 600, 100);
        }
        for _ in 0..4 {
            rounds.record("m", Here, Prose, 130, 100);
        }
        assert_eq!(read(Code), Some((6.0, YieldFrom::KindSplits)));
        assert_eq!(read(Prose), Some((1.3, YieldFrom::KindSplits)));
        // Every kind together, as before #469: (8×600 + 4×130) / 1200.
        let (blend, from) = read(Unsure).unwrap();
        assert!((blend - 5320.0 / 1200.0).abs() < 1e-4, "{blend}");
        assert_eq!(from, YieldFrom::Splits);
        // A kind with no split of its own reads the blend.
        assert_eq!(
            read(ReplyKind::Structured),
            Some((blend, YieldFrom::Splits))
        );
        // The other tail is its own figure, of every kind and of each.
        assert_eq!(
            rounds.tokens_per_round("m", Far, Prose, YieldPrior::None),
            None
        );
    }

    /// A kind's FIRST split of a usual length already outweighs what the kind
    /// is believed to yield beside it: one prose reply after eight code ones
    /// prices the next prose reply near its own yield, not near code's.
    #[test]
    fn one_split_of_a_kind_outweighs_the_blend_it_starts_beside() {
        use ReplyKind::{Code, Prose};
        let rounds = SplitRounds::default();
        for _ in 0..8 {
            rounds.record("m", Here, Code, 600, 100);
        }
        rounds.record("m", Here, Prose, 160, 123);
        let y = rounds
            .tokens_per_round("m", Here, Prose, YieldPrior::None)
            .unwrap();
        assert_eq!(y.from, YieldFrom::KindAndModel);
        assert!(
            (1.4..1.7).contains(&y.tokens_per_round),
            "one prose split at 1.3 beside code's 6 a round: {}",
            y.tokens_per_round
        );
    }

    /// **One reply is one draw** (#702). Two sessions of 2026-12-22: the 14B's
    /// first prose reply split with its first layers far away made 2.74 and 3.29
    /// tokens a round, the next was priced at that, planned onto the same split
    /// and made 2.08 and 2.25, slower than the whole hand-off. The first counts
    /// beside a reply's worth of the prior, so the next is priced between.
    #[test]
    fn a_first_reply_that_went_well_does_not_price_the_next_alone() {
        use ReplyKind::Prose;
        for (rounds_of_it, came_next) in [(58, 2.08), (48, 2.25)] {
            let rounds = SplitRounds::default();
            rounds.record_far_head("m", Here, Prose, 160, rounds_of_it);
            let y = rounds
                .far_head_tokens_per_round("m", Here, Prose, YieldPrior::Drafter)
                .unwrap();
            let (priced, made) = (y.tokens_per_round, 160.0 / rounds_of_it as f32);
            assert!(
                priced < made - 0.15 && priced > came_next,
                "{priced} of {made}"
            );
        }
    }

    /// The session that asked for this (2026-12-22, #696): one prose reply of
    /// 160 tokens in 77 rounds, then a code question, priced at prose's 2.08
    /// where code yields about 5, so it was never split and never measured.
    /// A kind is priced from the other's splits at their ratio, each way, until
    /// it has enough of its own.
    #[test]
    fn a_kind_is_priced_from_the_others_splits_at_their_ratio() {
        use ReplyKind::{Code, Prose, Structured};
        let rounds = SplitRounds::default();
        let read = |kind, prior| {
            let y = rounds.tokens_per_round("m", Far, kind, prior).unwrap();
            (y.tokens_per_round, y.from)
        };
        let near = |a: f32, b: f64| (f64::from(a) - b).abs() < 0.02;
        let drafter = YieldPrior::Drafter;
        // Before any has run: the drafter's opening figures, which are prose's.
        assert_eq!(read(Code, drafter).1, YieldFrom::Prior);
        assert!(near(read(Prose, drafter).0, 2.19));
        assert!(near(read(Code, drafter).0, 2.19 * 1.8));

        rounds.record("m", Far, Prose, 160, 77);
        let (blend, _) = read(Unsure, drafter);
        assert!(near(blend, 2.11), "{blend}");
        let (code, from) = read(Code, drafter);
        assert_eq!(from, YieldFrom::OtherKind);
        assert!(near(code, 2.11 * 1.8), "{code}");
        assert_eq!(read(Structured, drafter).0, blend, "no ratio measured");

        // Its own first split counts for more than what it was believed to be,
        // and one much shorter than a reply for less (#696: eight tokens in
        // three rounds priced the next code reply at 2.24).
        rounds.record("m", Far, Code, 160, 31);
        let (code, from) = read(Code, drafter);
        assert_eq!(from, YieldFrom::KindAndModel);
        assert!((4.4..5.0).contains(&code), "{code}");
        for _ in 0..4 {
            rounds.record("s", Far, Prose, 160, 77);
        }
        rounds.record("s", Far, Code, 8, 3);
        let y = rounds.tokens_per_round("s", Far, Code, drafter).unwrap();
        assert!((3.4..3.8).contains(&y.tokens_per_round), "{y:?}");

        // The other way round: prose after code alone.
        for _ in 0..4 {
            rounds.record("n", Far, Code, 160, 32);
        }
        let prose = rounds
            .tokens_per_round("n", Far, Prose, YieldPrior::None)
            .unwrap();
        assert!(near(prose.tokens_per_round, 5.0 / 1.8), "{prose:?}");
        assert!(!prose.from.measured());
        assert_eq!(
            rounds.tokens_per_round("n", Here, Prose, YieldPrior::None),
            None
        );
    }

    /// The ratio is the drafter's: a split led by another computer, or guessed
    /// without the drafter, may have nothing guessing at all, and code is then
    /// a token a round as prose is.
    #[test]
    fn a_split_with_no_drafter_of_ours_is_priced_at_no_ratio() {
        use ReplyKind::{Code, Prose};
        let rounds = SplitRounds::default();
        for _ in 0..BEFORE_TRUSTED {
            rounds.record_led("m", Prose, 160, 160);
        }
        let led = rounds.led_tokens_per_round("m", Code).unwrap();
        assert_eq!(led.tokens_per_round, 1.0, "{led:?}");
    }

    /// An exploration's optimism is never undone by another kind's splits
    /// (#696): the code question after one prose reply was tried at 2.8 a round,
    /// lost to the whole hand-off once more and stayed unmeasured. A split of
    /// the kind itself does count beside it.
    #[test]
    fn an_explored_request_is_priced_at_its_shapes_best_whatever_other_kinds_made() {
        use ReplyKind::{Code, Prose};
        let rounds = SplitRounds::default();
        let explored = |kind| {
            let y = rounds.tokens_per_round("m", Far, kind, YieldPrior::Explore);
            y.map(|y| (f64::from(y.tokens_per_round), y.from)).unwrap()
        };
        let fresh = explored(Code);
        assert_eq!(fresh.1, YieldFrom::Prior);
        rounds.record("m", Far, Prose, 158, 72);
        assert_eq!(explored(Code), fresh);
        assert_eq!(explored(Prose).1, YieldFrom::PriorAndSplits);
        rounds.record("m", Far, Code, 160, 40);
        let (code, from) = explored(Code);
        assert_eq!(from, YieldFrom::PriorAndSplits);
        assert!(
            (code - 224.0 / (64.0 / fresh.0 + 40.0)).abs() < 1e-3,
            "{code}"
        );
    }
}
