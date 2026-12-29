//! Guesses for a split's next round made by the segment that ENDS it, taken from that segment's own answers (FUTURE_WORK #745).
//!
//! The asking side of [`crate::inference::far_guesses`]: what every forward asks of the last segment while a reply runs, the guesses its
//! answers brought, and which of them a check carries. They cross the link with the answer the round waits for anyway, so a check prices a
//! guess by its row alone, against how often one rated so is kept (`dsd_tree::TreeRounds::check`). MAKING them is time the round waits too:
//! nothing beside an ocean, a fifth of a round between two computers of one home, so how many are asked for follows what they save
//! ([`AskedFor`]).

use super::dsd_tree::TreeRounds;
use super::PipelineExecutor;
use crate::error::SwarmError;
use crate::inference::draft_tree::GrownTree;
use crate::inference::far_guesses::{far_guesses_on, read_from, FarGuesses};
use crate::types::{BlockRows, BlockRowsWanted, NodeId};

/// Guesses asked of a segment whose layers check a chain, and of one whose layers read a tree. The far end stops a chain earlier, at the
/// first guess unlikely to be reached; the check sends those worth their row.
const CHAIN_MOST: u8 = 8;
const TREE_MOST: u8 = BlockRowsWanted::MOST_GUESSES;
/// Rows a tree of those guesses and a copied run may have before a check prices them: a copied run of the longest kind beside a whole tree.
pub(super) const MOST_JOINED: usize = 80;
/// Guesses a check carries before any has shown what a row costs: few enough that a last segment on a processor, at ~10 ms a row, is not
/// sent a whole tree unpriced; another width than one word, so the check after it is priced.
pub(super) const UNPRICED_MOST: usize = 8;
/// Guesses a tree's far end reads in one forward.
const TREE_PER_STEP: u8 = 15;
/// Words a checked guess is worth to the guesses after it, kept or not: the far end learns from the row it reads there (`reply_learner`).
/// Priced by its chance of being kept alone, a check 130 ms away carried 20 of 63 guesses, and the guesser, taught by a third of the rows,
/// kept 2.29 words a check instead of 3.05: 90 ms a word against 82 (Qwen3 1.7B, 150-word replies, 1 ms a row, 2026-12-24). 43 rows for
/// 0.76 words is 0.018 a row. `SWARMLLM_GUESS_TEACHES` for a measurement (0: by its chance alone).
const TAUGHT_BY_A_GUESS: f64 = 0.018;

pub(super) fn taught_by_a_guess() -> f64 {
    static WORTH: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *WORTH.get_or_init(|| {
        std::env::var("SWARMLLM_GUESS_TEACHES")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|w| (0.0..=1.0).contains(w))
            .unwrap_or(TAUGHT_BY_A_GUESS)
    })
}

/// Answers in a row without guesses after which no more are asked for the reply: the last segment has no guesser beside its layers, or is
/// a version that does not know the ask.
const UNANSWERED_MOST: u32 = 2;

/// Answers after which the guesses asked for are judged by what they cost and what they saved, and how fast older answers are forgotten.
/// A memory this short rests a guesser that pays by a little now and then; that costs a reply under 1%, since the one guess still asked for is
/// the first word of the run it would have kept, and a longer one leaves a home split paying for twice as long (simulated, #783).
const JUDGED_AFTER: u32 = 12;
const REMEMBERED: f64 = 0.9;
/// Judged sooner where they have cost this many rounds' time more than they saved: a draft on a processor takes 100 to 300 ms, and twelve of them on
/// a home network would cost a reply seconds (#772). One that alone costs more than this many rounds is not made twice.
const LOST_ROUNDS: f64 = 3.0;
/// Rounds a reply asks for one word a round before the full number is tried again, and the most that wait grows to: twice as long after each
/// trial that did not pay.
const FIRST_REST: u32 = 32;
const LONGEST_REST: u32 = 256;

/// How many guesses a reply asks of its far end: all a check may carry while the words they save are worth the time making them holds each
/// answer back, else one. One, never none: the guesser there follows a reply answer by answer, and an answer it is not asked at ends what it
/// learned (`reply_learner`).
///
/// Seen 2026-12-26, gpt-oss-20b over this card and a processor 1 ms away: 13-14 ms of every ~70 ms round went into 63 guesses, 35 of 9,324
/// were worth a row and 10 were kept.
///
/// It goes on from one reply to the next on the same plan ([`FarSource`]'s drop): begun afresh, every reply would try a draft that does not pay.
#[derive(Debug, Default, Clone)]
pub(super) struct AskedFor {
    /// Milliseconds spent making guesses and saved by the kept ones, older answers counting less.
    spent_ms: f64,
    saved_ms: f64,
    judged: u32,
    /// What a round takes without the making of guesses. A check's fixed time holds it: the answer waits for the next guesses.
    round_ms: f64,
    /// The same read off rounds that asked for one guess, until the fit has forgotten them.
    plain_ms: Option<f64>,
    /// Rounds left at one guess a round, and how long the last such rest was: 0 once a trial has paid.
    resting: u32,
    last_rest: u32,
    /// When a priced round last tried them. A rest teaches nothing, so replies that only rest leave a verdict its age, and it ends.
    tried_at: Option<std::time::Instant>,
    /// Rounds that asked for one guess, for the reply's log line.
    pub rested: u32,
}

impl AskedFor {
    /// `SWARMLLM_FAR_GUESSES_WEIGHED=0`: every answer is asked for all of them, as before (A/B in one binary).
    fn weighed() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("SWARMLLM_FAR_GUESSES_WEIGHED").as_deref() != Ok("0"))
    }

    /// An answer brought guesses that took `ms` to make. `price`: this reply's own, for a check and for a row more.
    fn made(&mut self, ms: f64, price: Option<(f64, f64)>) {
        if !Self::weighed() {
            return;
        }
        if self.resting > 0 {
            self.resting -= 1;
            self.rested += 1;
            self.plain_ms = price.map(|(fixed_ms, _)| fixed_ms).or(self.plain_ms);
            return;
        }
        // Rounds not priced yet: worth asking on.
        let Some((fixed_ms, _)) = price else {
            return;
        };
        // Counted with the making in it, a draft of 290 ms that saved one round of 200 read as worth 490.
        self.round_ms = self.plain_ms.unwrap_or_else(|| (fixed_ms - ms).max(0.0));
        self.spent_ms = self.spent_ms * REMEMBERED + ms;
        self.saved_ms *= REMEMBERED;
        self.judged += 1;
        self.tried_at = Some(std::time::Instant::now());
        let lost_ms = self.spent_ms - self.saved_ms;
        let much = self.round_ms > 0.0 && lost_ms > LOST_ROUNDS * self.round_ms;
        let judged = self.judged >= JUDGED_AFTER;
        if much || (judged && lost_ms > 0.0) {
            self.last_rest = (self.last_rest * 2).clamp(FIRST_REST, LONGEST_REST);
            *self = Self {
                resting: self.last_rest,
                last_rest: self.last_rest,
                tried_at: self.tried_at,
                rested: self.rested,
                ..Self::default()
            };
        } else if judged {
            self.plain_ms = None;
            // They pay again, so the next time they do not is a first time.
            self.last_rest = 0;
        }
    }

    /// A check of `rows` guesses kept `kept`: each is a round not run, less what the rows took. `price`: as [`Self::made`]'s.
    fn settled(&mut self, kept: u32, rows: u32, price: Option<(f64, f64)>) {
        if let Some((_, per_row_ms)) = price.filter(|_| self.resting == 0) {
            self.saved_ms +=
                f64::from(kept) * self.round_ms - f64::from(rows) * per_row_ms.max(0.0);
        }
    }

    /// Is the next answer asked for one guess only?
    fn one_is_enough(&self) -> bool {
        self.resting > 0
    }
}

/// What this reply asks of its last segment, and what it last answered.
pub(crate) struct FarAsk {
    count: u8,
    per_step: u8,
    /// One guess this round, not `count` ([`AskedFor`]).
    one: bool,
    got: std::sync::Mutex<Option<FarGuesses>>,
}

impl FarAsk {
    #[cfg(test)]
    pub(super) fn for_test(count: u8) -> Self {
        Self {
            count,
            per_step: 1,
            one: false,
            got: Default::default(),
        }
    }

    /// `wanted` with the ask for guesses among its layers.
    pub(super) fn beside(&self, wanted: Option<BlockRowsWanted>) -> Option<BlockRowsWanted> {
        let mut wanted = wanted.unwrap_or(BlockRowsWanted {
            layers: Vec::new(),
            most_rows: 1,
        });
        if wanted.layers.len() < crate::network::protocol::MOST_BLOCK_ROW_LAYERS {
            wanted.layers.push(if self.one {
                BlockRowsWanted::guesses(1, 1)
            } else {
                BlockRowsWanted::guesses(self.count, self.per_step)
            });
        }
        Some(wanted)
    }

    /// Keep the guesses `sent` ends with; what is left of it is a block drafter's rows, if any. An answer that does not read is dropped whole.
    fn keep(&self, sent: &BlockRows) -> Option<BlockRows> {
        match read_from(sent, usize::from(self.count)) {
            Ok((rows, guesses)) => {
                if let Ok(mut got) = self.got.lock() {
                    *got = Some(guesses);
                }
                rows
            }
            Err(why) => {
                tracing::debug!(
                    why,
                    "guesses from the last segment that do not read, dropped"
                );
                None
            }
        }
    }

    fn take(&self) -> Option<FarGuesses> {
        self.got.lock().ok().and_then(|mut got| got.take())
    }
}

/// Keep what an answer carries beside its words: the last segment's guesses, then a block drafter's rows. Every path that asks reads its
/// answers here. `runs`, `most_rows`: as [`super::block_draft::BlockRowsAsk::keep`].
pub(super) fn note_answer(
    rows: Option<&super::block_draft::BlockRowsAsk>,
    far: Option<&FarAsk>,
    result: &crate::types::LayerResult,
    runs: (u32, u32),
    most_rows: u32,
) {
    if let Some(ask) = rows {
        ask.behind.answered(result);
    }
    let Some(sent) = result.block_rows.as_ref() else {
        return;
    };
    let left;
    let sent = if sent.layers.last() == Some(&BlockRowsWanted::GUESSES) {
        let Some(rows) = far.and_then(|far| far.keep(sent)) else {
            return;
        };
        left = rows;
        &left
    } else {
        sent
    };
    // Its rows follow in a message of their own (`rows_behind`).
    if sent.layers == [BlockRowsWanted::BEHIND] {
        return;
    }
    if let Some(ask) = rows {
        ask.keep(sent, runs, most_rows);
    }
}

/// The guesses asked of the far end where the layers read them as a tree: as many as one check of `family` carries beside its last word.
/// `far_guesses::made_for` reads the number back.
fn guesses_asked_of(family: &crate::inference::model_arch::ModelArch) -> u8 {
    u8::try_from(family.most_tree_rows() - 1).map_or(TREE_MOST, |fits| fits.min(TREE_MOST))
}

/// One reply's guesses from its far end.
pub(super) struct FarSource {
    /// Do this split's layers read a tree of guesses?
    in_trees: bool,
    /// Prices the guesses a check carries and learns how far their ratings hold. Its own where the layers check chains; where they read
    /// trees the loop's (`trees`) does both.
    chains: TreeRounds,
    /// The guesses for the round about to run.
    next: Option<GrownTree>,
    unanswered: u32,
    /// Answers that brought guesses, checks that carried some, guesses sent and kept, and what making a round's took at the far end.
    pub answered: u32,
    pub rounds: u32,
    pub guessed: u32,
    pub kept: u32,
    pub far_ms: crate::inference::dsd_controller::RecentMedian,
    /// Which guesser the far end last said it guesses with.
    pub who: crate::inference::far_guesses::Who,
    pub asked_for: AskedFor,
    /// The drafter its last answer named beside the guesser there, which `asked_for` judged.
    judged_beside: Option<swarmllm_types::BlockDrafterState>,
    /// The model and the plan's machines, in order.
    plan: String,
}

/// What the replies of a plan learned of asking its far end, and beside which drafter there.
type Verdicts = std::collections::HashMap<String, (AskedFor, swarmllm_types::BlockDrafterState)>;

fn verdicts() -> std::sync::MutexGuard<'static, Verdicts> {
    static KEPT: std::sync::OnceLock<std::sync::Mutex<Verdicts>> = std::sync::OnceLock::new();
    KEPT.get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Plans remembered; past it the oldest goes.
const VERDICTS_MOST: usize = 64;

impl Drop for FarSource {
    /// However the reply ended, the next on the same plan goes on from what it learned.
    fn drop(&mut self) {
        let Some(beside) = self.judged_beside.filter(|_| self.answered > 0) else {
            return;
        };
        // No round priced yet: nothing learned, and what an earlier reply learned stands.
        if self.asked_for.tried_at.is_none() {
            return;
        }
        let mut kept = verdicts();
        if kept.len() >= VERDICTS_MOST && !kept.contains_key(&self.plan) {
            let oldest = kept
                .iter()
                .min_by_key(|(_, (learned, _))| learned.tried_at)
                .map(|(k, _)| k.clone());
            oldest.map(|k| kept.remove(&k));
        }
        let learned = AskedFor {
            rested: 0,
            ..std::mem::take(&mut self.asked_for)
        };
        kept.insert(std::mem::take(&mut self.plan), (learned, beside));
    }
}

/// What earlier replies on `plan` learned, while links and loads are still what they were.
fn learned_on(
    plan: &str,
    now: std::time::Instant,
) -> Option<(AskedFor, swarmllm_types::BlockDrafterState)> {
    verdicts()
        .get(plan)
        .filter(|(learned, _)| {
            learned.tried_at.is_some_and(|at| {
                now.saturating_duration_since(at) < crate::inference::dsd_controller::REPROBE_AFTER
            })
        })
        .cloned()
}

impl FarSource {
    /// Whether this reply may ask its last segment for guesses: one that walks its checks and reads the ask. Any family's reply teaches a
    /// guesser there (`reply_learner`), Gemma 4's helper sits there too; whether that computer makes guesses only its answers say.
    pub(super) fn for_plan(exec: &PipelineExecutor) -> Option<(Self, FarAsk)> {
        use crate::inference::model_arch::ModelArch;
        let state = &exec.shared_state;
        let last = &exec.assignment.segments.last()?.node_id;
        let family = state
            .gguf_meta_for(&exec.request.model_id)
            .map(|m| ModelArch::from_gguf_arch(&m.architecture))?;
        let may = far_guesses_on()
            && super::checks_can_be_taken_back(exec)
            && (last == state.identity.node_id()
                || (super::peer_walks_at_tail(state, last)
                    && state.peer_advertises_feature(
                        last,
                        swarmllm_types::node::features::SENDS_BLOCK_ROWS,
                    )));
        let trees = family.block_tree_features().is_some_and(|needs| {
            super::tree_check_possible(state, &exec.assignment.segments, needs)
        });
        may.then(|| {
            let plan = super::plan_key(exec);
            let (asked_for, judged_beside) = learned_on(&plan, std::time::Instant::now()).unzip();
            let asked_for: AskedFor = asked_for.unwrap_or_default();
            let one = asked_for.one_is_enough();
            let mut chains = TreeRounds::new(family.most_tree_rows());
            chains.taught = taught_by_a_guess();
            (
                Self {
                    in_trees: trees,
                    chains,
                    next: None,
                    unanswered: 0,
                    answered: 0,
                    rounds: 0,
                    guessed: 0,
                    kept: 0,
                    far_ms: Default::default(),
                    who: Default::default(),
                    asked_for,
                    judged_beside,
                    plan,
                },
                FarAsk {
                    count: if trees {
                        guesses_asked_of(&family)
                    } else {
                        CHAIN_MOST
                    },
                    per_step: if trees { TREE_PER_STEP } else { 1 },
                    one,
                    got: Default::default(),
                },
            )
        })
    }

    pub(super) fn in_trees(&self) -> bool {
        self.in_trees
    }

    /// Take what the round's answer brought, for the word at `current_pos`. Guesses that follow another position, or name a word the model
    /// has not, are no guesses. False once the last segment has shown it makes none. Sets how many the next answer is asked for: one, too,
    /// where the round after this asks the guessers here first (`next_is_near`). A round that does (`near_first`) is no judgement of these.
    /// `price`: this reply's own, for a check and for a row more.
    pub(super) fn take_in(
        &mut self,
        ask: &mut FarAsk,
        current_pos: usize,
        vocab: usize,
        near_first: bool,
        next_is_near: bool,
        price: Option<(f64, f64)>,
    ) -> bool {
        match ask.take() {
            Some(g) => {
                self.unanswered = 0;
                self.answered += 1;
                self.far_ms.record(g.ms);
                self.who = g.who;
                // Another guesser than the one it was judged by, a drafter fetched since: judged afresh.
                if self.judged_beside.is_some_and(|was| was != g.who.drafter) {
                    self.asked_for = AskedFor::default();
                }
                self.judged_beside = Some(g.who.drafter);
                if !near_first {
                    self.asked_for.made(g.ms, price);
                }
                self.next = Some(g.grown).filter(|grown| {
                    g.after as usize == current_pos
                        && !grown.tokens.is_empty()
                        && grown.tokens.iter().all(|&t| (t as usize) < vocab)
                });
            }
            None => {
                self.next = None;
                self.unanswered += 1;
            }
        }
        ask.one = next_is_near || self.asked_for.one_is_enough();
        self.unanswered < UNANSWERED_MOST
    }

    /// A check carried `sent` of the far end's guesses and kept `kept`; `price` is this reply's own, for a check and for a row more.
    pub(super) fn settle(&mut self, kept: u32, sent: u32, price: Option<(f64, f64)>) {
        self.guessed += sent;
        self.kept += kept;
        self.asked_for.settled(kept, sent, price);
    }

    /// The guesses for this round, taken.
    pub(super) fn guesses(&mut self) -> Option<GrownTree> {
        self.next.take()
    }

    /// Of a chain, the guesses worth their row in this round's check, and the check to settle them by.
    pub(super) fn chain_worth_sending(
        &self,
        last: u32,
        grown: &GrownTree,
        price: Option<(f64, f64)>,
        room: usize,
    ) -> Result<super::dsd_tree::TreeCheck, SwarmError> {
        self.chains.check(last, grown, price, room)
    }

    /// A chain's check came back: how far its ratings held.
    pub(super) fn settle_chain(
        &mut self,
        check: &super::dsd_tree::TreeCheck,
        kept: &[u32],
        next: u32,
    ) -> Result<(), SwarmError> {
        let walked: Vec<u32> = kept.iter().copied().chain([next]).collect();
        self.chains.settle(check, &walked).map(|_| ())
    }

    /// How far a chain's ratings have matched what its checks kept.
    pub(super) fn calibration(&self) -> f64 {
        self.chains.calibration()
    }
}

impl PipelineExecutor {
    /// What a forward to `node` asks beside its layers' work: the rows a block drafter reads, for at most `most_rows` of them, and — where
    /// `tail` ends the model, `node` itself or the last hop of a chain it heads — the next round's guesses. Gated at the sender, as every
    /// trailer is: `node` reads the ask off the wire, a chain's tail off the hop before it.
    pub(super) fn beside_the_layers(
        &self,
        node: &NodeId,
        most_rows: u32,
        tail: Option<&NodeId>,
    ) -> Option<BlockRowsWanted> {
        let rows = self.block_rows_wanted_for(node, most_rows);
        match self.far_guesses.as_ref() {
            Some(ask) if asks_at(&self.shared_state, node, tail) => ask.beside(rows),
            _ => rows,
        }
    }
}

/// Whether a forward to `node`, answered by `tail` where it ends the model, may carry the ask for guesses.
pub(super) fn asks_at(
    state: &crate::daemon::state::SharedState,
    node: &NodeId,
    tail: Option<&NodeId>,
) -> bool {
    let reads = |n: &NodeId| {
        n == state.identity.node_id()
            || state.peer_advertises_feature(n, swarmllm_types::node::features::SENDS_BLOCK_ROWS)
    };
    tail.is_some_and(|tail| reads(node) && reads(tail))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `rounds` of `ms` a check and 1 ms a row, `made` of them the making of the next guesses, `kept` of ten sent kept, on `a`: how many asked for
    /// one guess. Such a round is that much shorter, as the reply's own price of a check says after a few of them.
    fn go_on(a: &mut AskedFor, rounds: u32, ms: f64, made: f64, kept: u32) -> u32 {
        let before = a.rested;
        for _ in 0..rounds {
            let (made, ms) = if a.resting > 0 {
                (0.1, ms - made)
            } else {
                (made, ms)
            };
            a.made(made, Some((ms, 1.0)));
            a.settled(kept, 10, Some((ms, 1.0)));
        }
        a.rested - before
    }

    fn rested(ms: f64, made: f64, kept: u32) -> u32 {
        go_on(&mut AskedFor::default(), 400, ms, made, kept)
    }

    /// Guesses that cost 14 ms a round and are never kept are asked for one at a time, tried again ever more rarely; ones that save more than
    /// they cost are always asked for.
    #[test]
    fn guesses_that_cost_more_than_they_save_are_asked_for_one_at_a_time() {
        let mut a = AskedFor::default();
        let one = go_on(&mut a, 400, 55.0, 14.0, 0);
        assert!(one >= 340, "{one} of 400 rounds rested");
        assert!(a.last_rest > FIRST_REST, "each trial waits longer");
        assert_eq!(
            rested(55.0, 14.0, 1),
            0,
            "one kept of every check pays at home too"
        );
        // Kept every `n`th round of `ms`, one row a check.
        let every = |n: u32, ms: f64| {
            let mut a = AskedFor::default();
            for round in 0..400 {
                a.made(14.0, Some((ms, 1.0)));
                a.settled(u32::from(round % n == 0), 1, Some((ms, 1.0)));
            }
            a.rested
        };
        assert_eq!(every(2, 200.0), 0, "100 ms a round saved for 14");
        assert!(every(10, 55.0) >= 300, "5 ms a round saved for 14");
    }

    /// A draft on a processor holds each answer back for hundreds of ms, and every round it is in takes that much longer: it is weighed against a
    /// round WITHOUT it, and one that costs seconds is not waited on for twelve answers.
    #[test]
    fn a_slow_draft_is_weighed_against_a_round_without_it_and_given_up_soon() {
        // Rounds of 200 ms apart, a draft of 290 in each: three words kept save more than it costs, one does not.
        assert_eq!(rested(490.0, 290.0, 3), 0);
        assert!(rested(490.0, 290.0, 1) >= 340);
        let full_before_the_first_rest = |ms: f64, made: f64, kept: u32| {
            let mut a = AskedFor::default();
            let mut asked = 0;
            while !a.one_is_enough() && asked < 100 {
                a.made(made, Some((ms, 1.0)));
                a.settled(kept, 10, Some((ms, 1.0)));
                asked += 1;
            }
            asked
        };
        assert_eq!(
            full_before_the_first_rest(360.0, 290.0, 7),
            1,
            "one draft costs four of these rounds"
        );
        assert_eq!(
            full_before_the_first_rest(490.0, 290.0, 1),
            6,
            "100 ms lost a round, each draft's own words not in yet"
        );
        assert_eq!(
            full_before_the_first_rest(69.0, 14.0, 0),
            JUDGED_AFTER,
            "a cheap one gets its twelve answers"
        );
    }

    /// A reply goes on from what the last one on the same plan learned, however that one ended, unless another drafter sits there now; one that
    /// asked for nothing leaves it as it was.
    #[test]
    fn a_verdict_outlives_its_reply() {
        use swarmllm_types::BlockDrafterState;
        let now = std::time::Instant::now;
        let reply = |plan: &str, answered: u32| {
            let (asked_for, judged_beside) = learned_on(plan, now()).unzip();
            FarSource {
                in_trees: true,
                chains: TreeRounds::new(8),
                next: None,
                unanswered: 0,
                answered,
                rounds: 0,
                guessed: 0,
                kept: 0,
                far_ms: Default::default(),
                who: Default::default(),
                asked_for: asked_for.unwrap_or_default(),
                judged_beside,
                plan: plan.into(),
            }
        };
        let plan = "a_verdict_outlives_its_reply";
        let mut first = reply(plan, 1);
        first.judged_beside = Some(BlockDrafterState::Attached);
        go_on(&mut first.asked_for, 5, 360.0, 290.0, 1);
        let left = first.asked_for.resting;
        assert!(left > 0 && first.asked_for.rested > 0);
        drop(first);
        drop(reply(plan, 0));
        let mut second = reply(plan, 1);
        assert_eq!(
            (second.asked_for.resting, second.asked_for.rested),
            (left, 0),
            "it goes on, its own count begun"
        );
        assert!(second.asked_for.one_is_enough());
        assert!(!reply("another plan", 0).asked_for.one_is_enough());

        // A reply that only rests goes on with the rest and leaves the verdict its age: replies in a row never hold it past its time.
        let tried_at = second.asked_for.tried_at;
        assert!(tried_at.is_some());
        go_on(&mut second.asked_for, 1, 360.0, 290.0, 1);
        drop(second);
        let mut second = reply(plan, 1);
        assert_eq!(
            (second.asked_for.resting, second.asked_for.tried_at),
            (left - 1, tried_at)
        );
        let later = now() + crate::inference::dsd_controller::REPROBE_AFTER;
        assert!(learned_on(plan, later).is_none(), "tried afresh");

        let mut ask = FarAsk {
            count: 31,
            per_step: 15,
            one: true,
            got: Default::default(),
        };
        let answer = |drafter| FarGuesses {
            after: 7,
            grown: Default::default(),
            ms: 290.0,
            who: crate::inference::far_guesses::Who {
                by: Default::default(),
                drafter,
            },
        };
        *ask.got.lock().unwrap() = Some(answer(BlockDrafterState::Attached));
        second.take_in(&mut ask, 7, 100, false, false, None);
        assert!(ask.one, "the same drafter: still resting");
        *ask.got.lock().unwrap() = Some(answer(BlockDrafterState::NoRoom));
        second.take_in(&mut ask, 7, 100, false, false, None);
        assert!(!ask.one, "the drafter it was judged by is gone");
    }

    /// Guesses that pay again end the waits that grew while they did not: the next bad spell starts at the first wait.
    #[test]
    fn a_trial_that_pays_starts_the_waits_over() {
        let mut a = AskedFor::default();
        go_on(&mut a, 400, 55.0, 14.0, 0);
        assert!(a.last_rest > FIRST_REST);
        go_on(&mut a, LONGEST_REST + 2 * JUDGED_AFTER, 55.0, 14.0, 5);
        assert_eq!((a.resting, a.last_rest), (0, 0));
        while a.resting == 0 {
            go_on(&mut a, 1, 55.0, 14.0, 0);
        }
        assert_eq!(a.last_rest, FIRST_REST);
    }

    /// Before a round is priced nothing is judged, and one guess a round is never none: the guesser there follows the reply.
    #[test]
    fn an_unpriced_reply_asks_for_all_of_them() {
        let mut a = AskedFor::default();
        for _ in 0..100 {
            a.made(14.0, None);
            a.settled(0, 4, None);
        }
        assert_eq!(a.rested, 0);
        assert!(!a.one_is_enough());
    }

    /// v0.3.359 asks 63 guesses of every family's last segment and checks all it gets: where a recurrent layer would refuse them it gets
    /// none, while this version asks for what one check carries.
    #[test]
    fn a_recurrent_model_guesses_only_for_an_asker_that_keeps_to_its_rows() {
        use crate::inference::model_arch::ModelArch;
        for (family, most) in [
            (ModelArch::Qwen35, 31),
            (ModelArch::Qwen35Moe, 31),
            (ModelArch::Llama, 63),
            (ModelArch::Gemma4, 63),
        ] {
            let asks = guesses_asked_of(&family);
            assert_eq!(asks, most, "{family:?}");
            assert!(crate::inference::far_guesses::made_for(&family, asks));
            assert_eq!(
                crate::inference::far_guesses::made_for(&family, BlockRowsWanted::MOST_GUESSES),
                most == 63
            );
        }
    }
}
