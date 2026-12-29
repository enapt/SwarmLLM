//! Whose guesses a split's round checks first, where both ends of it guess: the computer that ends it (`far_source`, #745) or the guessers
//! beside its first segment (`block_draft::SplitBlockDrafter`: a block drafter, the model's own guess head).
//!
//! The two were never weighed against each other. A guesser beside the first segment is priced against a one-token round of this reply, and
//! takes none until one was timed; from 0.3.360 the far end's guesses filled every such round, so it waited the whole reply. Harmless where
//! the far end has a drafter; where it only learns from the reply, a pretrained drafter that reads every layer sat idle: Qwen 3.5 4B cut in
//! two 140 ms apart wrote 80 tokens in 3.9 and 2.4 s with the far end asked for nothing, in 6.5 and 6.1 s with it asked (2026-12-26,
//! FUTURE_WORK #786). Which of them is better is not known ahead: an answer that carries rows cannot say who guessed, and an older
//! version never says.
//!
//! So each is judged by what its rounds WROTE, in words a millisecond of the whole round: the draft, the check, the rows it needs.
//!
//! Prior art: MetaSD and BanditSpec keep one figure per drafter and choose among them within a request; HedgeSpec (arXiv 2510.20064) scores
//! each apart. Taken: a figure each, never pooled, over the last rounds only, because a learner gets better as the reply goes on. The one that
//! loses is tried again on a doubling schedule, as the tails are (`split_rounds`).
//!
//! What a reply showed is kept for the next of its kind over the same machines ([`the_guessers_here_sit_out`]): most replies end before the
//! loser is dropped within one, and the rows the guessers here read cross with every answer whoever guesses.

/// Rounds each is given before the first verdict, and in every later trial.
const TURN: u32 = 4;
/// Rounds the winner has before the other is tried again: doubled by each trial that changes nothing.
const FIRST_WAIT: u32 = 16;
const LONGEST_WAIT: u32 = 64;
/// Rounds of its own each is judged by.
const REMEMBERED: usize = 8;
/// Verdicts in a row against the guessers here after which they are dropped for the reply: their rows cross the link every round.
const LOST_FOR_GOOD: u32 = 2;

/// `SWARMLLM_NEAR_SITS_OUT=0`: the guessers here take part in every reply, as before (A/B in one binary).
fn may_sit_out() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_NEAR_SITS_OUT").as_deref() != Ok("0"))
}

/// Replies written without the guessers here before they are tried again: doubled by each trial they do not win.
const OUT_FIRST: u32 = 2;
const OUT_LONGEST: u32 = 16;
/// How long what a run showed stands while no reply is written over it.
const SHOWN_FOR: std::time::Duration = std::time::Duration::from_secs(3600);
/// Runs remembered; past it the one unused longest goes.
const RUNS_MOST: usize = 64;
/// A reply shorter than this says nothing of the end that guessed alone for it.
const TELLS_FROM: usize = 16;

/// The model and its machines in order (`pipeline::plan_key`), and what kind of reply: a drafter guesses code and prose unlike.
pub(super) type Run = (String, crate::daemon::state::split_rounds::ReplyKind);

/// What the last replies over a run showed of its two ends.
#[derive(Clone, Copy, Debug)]
struct Shown {
    faster: Side,
    /// No round of both ends said so: a guesser is made for this model's end, or that one turned out not to guess.
    presumed: bool,
    /// Replies written without the guessers here since they last took part, and how many there are before they do again.
    without: u32,
    until: u32,
    /// Who guessed at the far end in the last reply written without the guessers here: its answers say so only while they carry no rows.
    by: Option<crate::inference::far_guesses::MadeBy>,
    at: std::time::Instant,
}

type Runs = std::collections::HashMap<Run, Shown>;

fn runs() -> std::sync::MutexGuard<'static, Runs> {
    static KEPT: std::sync::OnceLock<std::sync::Mutex<Runs>> = std::sync::OnceLock::new();
    KEPT.get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

fn shown_by(kept: &Runs, run: &Run, now: std::time::Instant) -> Option<Shown> {
    kept.get(run)
        .filter(|s| now.saturating_duration_since(s.at) < SHOWN_FOR)
        .copied()
}

fn keep(kept: &mut Runs, run: &Run, shown: Shown) {
    if kept.len() >= RUNS_MOST && !kept.contains_key(run) {
        let unused = kept
            .iter()
            .min_by_key(|(_, s)| s.at)
            .map(|(k, _)| k.clone());
        unused.map(|k| kept.remove(&k));
    }
    kept.insert(run.clone(), shown);
}

/// Is this reply written without the guessers beside the first segment? What they read comes back over the link: the rows of the prompt's
/// end with the FIRST word, a row a word after it, of every layer they read. Where the far end wrote faster last time, all of it is for nothing.
///
/// Between Asia and Australia (Gemma 4 26B, 2026-12-28) the first word of a 32-word question waited for 902 KB, 1.2 s of link where the
/// line's own is 0.17, and its rounds of six words for 170 KB, 240-270 ms, while the far end guessed 17 of the 22 at 13.7 words a second
/// to 4.9 here. Within a reply they are dropped only after two verdicts, some 32 rounds in: most replies end before.
///
/// `made_for_the_end`: a guesser is made for this model's end (`block_drafter::a_guesser_is_made_for_the_end`), so before any reply showed
/// more the far end is taken to be the better one. Whether it holds that guesser its answers say, once they carry no rows
/// ([`the_far_end_guessed_alone`]).
pub(super) fn the_guessers_here_sit_out(
    run: &Run,
    made_for_the_end: bool,
    now: std::time::Instant,
) -> bool {
    if !may_sit_out() || !WhoseRound::weighed() {
        return false;
    }
    let mut kept = runs();
    let mut shown = match shown_by(&kept, run, now) {
        Some(shown) => shown,
        None if made_for_the_end => Shown {
            faster: Side::Far,
            presumed: true,
            without: 0,
            until: OUT_FIRST,
            by: None,
            at: now,
        },
        None => return false,
    };
    if shown.faster == Side::Near || shown.without >= shown.until {
        return false;
    }
    shown.without += 1;
    shown.at = now;
    keep(&mut kept, run, shown);
    true
}

/// A reply of `words` over `run` was written without the guessers here, `by` guessing for it at the far end in `answered` of its answers. An
/// end that guesses nothing gives the next reply back, and so does one that follows the reply's words where a guesser that reads the model
/// was taken to be, or was the last time (its computer loaded the model again without room for it).
pub(super) fn the_far_end_guessed_alone(
    run: &Run,
    by: crate::inference::far_guesses::MadeBy,
    answered: u32,
    words: usize,
    now: std::time::Instant,
) {
    use crate::inference::far_guesses::MadeBy;
    if words < TELLS_FROM {
        return;
    }
    let mut kept = runs();
    let Some(shown) = shown_by(&kept, run, now) else {
        return;
    };
    let reads_the_model = |by| matches!(by, MadeBy::GemmaHelper | MadeBy::BlockDrafter);
    let one_did = shown.presumed || shown.by.is_some_and(reads_the_model);
    let shown = if answered == 0 || (one_did && !reads_the_model(by)) {
        Shown {
            faster: Side::Near,
            presumed: true,
            by: None,
            ..shown
        }
    } else {
        Shown {
            by: Some(by),
            ..shown
        }
    };
    keep(&mut kept, run, shown);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Side {
    /// The guessers beside the first segment.
    Near,
    /// The computer that ends the split.
    Far,
}

impl Side {
    fn other(self) -> Self {
        match self {
            Side::Near => Side::Far,
            Side::Far => Side::Near,
        }
    }
}

/// What a side's last rounds wrote, and how long they took.
#[derive(Debug, Default)]
struct Pace(std::collections::VecDeque<(usize, f64)>);

impl Pace {
    fn note(&mut self, words: usize, ms: f64) {
        if self.0.len() == REMEMBERED {
            self.0.pop_front();
        }
        self.0.push_back((words, ms));
    }

    /// Words a millisecond. Nothing, where it has had no round.
    fn rate(&self) -> f64 {
        let ms: f64 = self.0.iter().map(|r| r.1).sum();
        let words: usize = self.0.iter().map(|r| r.0).sum();
        if ms > 0.0 {
            words as f64 / ms
        } else {
            0.0
        }
    }
}

/// One reply's choice between its two ends.
#[derive(Debug, Default)]
pub(super) struct WhoseRound {
    near: Pace,
    far: Pace,
    /// Rounds either took so far.
    seen: u32,
    /// Who writes faster, once each has had its turn.
    faster: Option<Side>,
    /// Rounds begun since the last verdict, whoever took them, and how many there are before the other is tried. Counted by who took them, a
    /// winner that then had nothing to say was never tried against (review 2026-12-27).
    since: u32,
    wait: u32,
    /// Rounds left of the other's trial.
    trial: u32,
    near_lost: u32,
    /// The guessers here were asked first in the round under way; in the last one they had nothing.
    near_asked: bool,
    near_silent: bool,
    /// The run it judges, where what it finds is kept ([`Self::over`]), and whether this reply reached a verdict of its own.
    run: Option<Run>,
    judged: bool,
}

impl Drop for WhoseRound {
    /// However the reply ended, the next over the same run starts from what this one showed.
    fn drop(&mut self) {
        let Some(run) = self.run.take() else {
            return;
        };
        let now = std::time::Instant::now();
        match self.faster.filter(|_| self.judged) {
            Some(faster) => note_faster(&run, faster, now),
            None => a_trial_told_nothing(&run, now),
        }
    }
}

/// The guessers here took part again and the reply ended before a verdict: they sit out twice as many as before it, as after a trial they
/// lost. A short reply is where the first word is most of the wait, and one that waits for their rows has it 0.7-0.8 s later (Gemma 4 26B,
/// Thailand to Australia): of 40 replies too short to judge 13 were such trials, for nothing, while the wait stayed at two (#814).
///
/// Where they were the faster ones nothing is written: it lapses [`SHOWN_FOR`] after it was judged. Kept fresh by replies too short to judge
/// it again (a verdict comes some 20 rounds into one), it stood for as long as those came, and the far end never began (review 2026-12-29).
fn a_trial_told_nothing(run: &Run, now: std::time::Instant) {
    let mut kept = runs();
    if let Some(shown) = shown_by(&kept, run, now).filter(|s| s.faster == Side::Far) {
        let shown = Shown {
            without: 0,
            until: (shown.until * 2).min(OUT_LONGEST),
            at: now,
            ..shown
        };
        keep(&mut kept, run, shown);
    }
}

/// The rounds of a reply over `run`, both ends guessing, went faster by `faster`'s.
fn note_faster(run: &Run, faster: Side, now: std::time::Instant) {
    let mut kept = runs();
    let lost_before = shown_by(&kept, run, now).filter(|s| s.faster == Side::Far);
    let shown = Shown {
        faster,
        presumed: false,
        without: 0,
        until: lost_before.map_or(OUT_FIRST, |s| (s.until * 2).min(OUT_LONGEST)),
        by: None,
        at: now,
    };
    keep(&mut kept, run, shown);
}

impl WhoseRound {
    /// The choice for a reply over `run`: where the guessers here wrote faster last time they start with the rounds, and the far end is
    /// tried [`FIRST_WAIT`] rounds on; what this reply finds is kept for the next.
    pub(super) fn over(run: Run, now: std::time::Instant) -> Self {
        let near_was_faster = may_sit_out()
            && shown_by(&runs(), &run, now).is_some_and(|s| s.faster == Side::Near && !s.presumed);
        let mut whose = Self::default();
        if near_was_faster {
            whose.faster = Some(Side::Near);
            whose.wait = FIRST_WAIT;
        }
        whose.run = Some(run);
        whose
    }

    /// Another computer took a part of the run over while the reply was written: what its rounds showed is kept for neither.
    pub(super) fn of_no_one_run(&mut self) {
        self.run = None;
    }

    /// `SWARMLLM_WHOSE_ROUND=0`: the far end's guesses go first whenever they come, as before (A/B in one binary).
    pub(super) fn weighed() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("SWARMLLM_WHOSE_ROUND").as_deref() != Ok("0"))
    }

    /// A round begins: who is asked first for it. The other fills a round this one has nothing for.
    pub(super) fn begins(&mut self) -> Side {
        self.near_silent = self.near_asked;
        if self.faster.is_some() && self.trial == 0 {
            if self.since >= self.wait {
                self.trial = TURN;
            } else {
                self.since += 1;
            }
        }
        let first = self.first();
        self.near_asked = first == Side::Near;
        first
    }

    fn first(&self) -> Side {
        match self.faster {
            // The guessers here were trained and read every layer: they start.
            None if self.near.0.len() < TURN as usize && self.seen < 2 * TURN => Side::Near,
            None => Side::Far,
            Some(faster) if self.trial > 0 => faster.other(),
            Some(faster) => faster,
        }
    }

    /// Will the round AFTER this one surely be guessed for here? Its guesses from the far end are asked for with this round's check: then one
    /// will do. Never while the guessers here have nothing to say: the far end's are then the only ones.
    pub(super) fn stays_near(&self) -> bool {
        self.faster == Some(Side::Near)
            && self.trial == 0
            && self.since < self.wait
            && !self.near_silent
    }

    /// A round checked `side`'s guesses and wrote `words` in `ms`, all it took from the last word to this answer.
    pub(super) fn wrote(&mut self, side: Side, words: usize, ms: f64) {
        match side {
            Side::Near => {
                self.near.note(words, ms);
                self.near_asked = false;
            }
            Side::Far => self.far.note(words, ms),
        }
        self.seen += 1;
        if self.faster.is_none() {
            let had = |pace: &Pace| pace.0.len() >= TURN as usize;
            // One that has nothing for the rounds it is given is judged by the few it took.
            if (had(&self.near) && had(&self.far)) || self.seen >= 3 * TURN {
                self.verdict();
            }
        } else if self.trial > 0 {
            // A round of its trial it had nothing for counts too: the trial ends.
            self.trial -= 1;
            if self.trial == 0 {
                self.verdict();
            }
        }
    }

    fn verdict(&mut self) {
        let faster = if self.far.rate() > self.near.rate() {
            Side::Far
        } else {
            Side::Near
        };
        self.wait = if self.faster == Some(faster) {
            (self.wait * 2).min(LONGEST_WAIT)
        } else {
            FIRST_WAIT
        };
        self.near_lost = match faster {
            Side::Far => self.near_lost + 1,
            Side::Near => 0,
        };
        self.faster = Some(faster);
        self.judged = true;
        self.since = 0;
    }

    /// Have the guessers here lost for good? They are dropped for the reply, and the rows they read stop crossing.
    pub(super) fn near_is_out(&self) -> bool {
        self.near_lost >= LOST_FOR_GOOD
    }

    /// For the log: who is faster, and the words a second each side's last rounds wrote (here, far end).
    pub(super) fn said(&self) -> (Option<Side>, f64, f64) {
        let a_second = |pace: &Pace| (pace.rate() * 10_000.0).round() / 10.0;
        (self.faster, a_second(&self.near), a_second(&self.far))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reply of `rounds` where each side, asked, writes `words(side, round)` in 100 ms; `None`: it has nothing and the other fills in.
    fn reply(rounds: u32, words: impl Fn(Side, u32) -> Option<usize>) -> (Vec<Side>, WhoseRound) {
        let mut whose = WhoseRound::default();
        let mut took = Vec::new();
        for round in 0..rounds {
            if whose.near_is_out() {
                break;
            }
            let first = whose.begins();
            let (side, wrote) = match words(first, round) {
                Some(n) => (first, n),
                None => (first.other(), words(first.other(), round).unwrap_or(1)),
            };
            took.push(side);
            whose.wrote(side, wrote, 100.0);
        }
        (took, whose)
    }

    /// [`reply`] over `run`, its guessers here writing `near` words a round and the far end `far`; who took its rounds.
    fn over(run: &Run, rounds: u32, near: usize, far: usize) -> Vec<Side> {
        let mut whose = WhoseRound::over(run.clone(), std::time::Instant::now());
        let mut took = Vec::new();
        for _ in 0..rounds {
            if whose.near_is_out() {
                break;
            }
            let side = whose.begins();
            took.push(side);
            whose.wrote(side, if side == Side::Near { near } else { far }, 100.0);
        }
        took
    }

    fn run(model: &str) -> Run {
        let kind = crate::daemon::state::split_rounds::ReplyKind::Code;
        (format!("{model}|here,far"), kind)
    }

    /// How many replies in a row are written without the guessers here.
    fn sat_out(run: &Run, made_for_the_end: bool) -> u32 {
        let now = std::time::Instant::now();
        (0..100)
            .take_while(|_| the_guessers_here_sit_out(run, made_for_the_end, now))
            .count() as u32
    }

    #[test]
    fn a_far_end_that_wrote_faster_has_the_next_replies_to_itself_until_the_guessers_here_are_tried_again(
    ) {
        let run = run("far-wins");
        assert_eq!(sat_out(&run, false), 0, "nothing shown yet");
        // A reply too short for a verdict shows nothing either.
        over(&run, TURN, 3, 5);
        assert_eq!(sat_out(&run, false), 0);
        // One of 22 rounds, as Gemma 4 26B's 96 words of code were.
        over(&run, 22, 3, 5);
        assert_eq!(sat_out(&run, false), OUT_FIRST);
        for longer in [4, 8, 16, 16] {
            over(&run, 22, 3, 5);
            assert_eq!(sat_out(&run, false), longer);
        }
        // A trial too short for a verdict is over with that reply.
        over(&run, TURN, 5, 3);
        assert_eq!(sat_out(&run, false), OUT_LONGEST);
        // Tried again and faster now: they are in every reply, and start with the rounds.
        over(&run, 22, 5, 3);
        assert_eq!(sat_out(&run, false), 0);
        let took = over(&run, 22, 5, 3);
        assert_eq!(
            rounds_of(Side::Near, &took[..FIRST_WAIT as usize]),
            FIRST_WAIT as usize
        );
        assert_eq!(
            rounds_of(Side::Far, &took),
            TURN as usize,
            "its trial: {took:?}"
        );
        // Another kind of reply over the same machines was never judged.
        let prose = (
            run.0.clone(),
            crate::daemon::state::split_rounds::ReplyKind::Prose,
        );
        assert_eq!(sat_out(&prose, false), 0);
    }

    /// Replies that all end before a verdict: each trial of the guessers here costs its first word and tells nothing, so they come seldom.
    #[test]
    fn short_replies_are_not_all_spent_on_trials_that_tell_nothing() {
        let run = run("all-short");
        let now = std::time::Instant::now();
        let mut trials = 0;
        for _ in 0..40 {
            if !the_guessers_here_sit_out(&run, true, now) {
                over(&run, TURN, 3, 5);
                trials += 1;
            }
        }
        assert_eq!(trials, 4, "of 40 replies");
        // The first long one among them still judges.
        assert!(sat_out(&run, true) <= OUT_LONGEST);
        over(&run, 22, 5, 3);
        assert_eq!(sat_out(&run, true), 0);
    }

    #[test]
    fn a_guesser_made_for_the_end_is_taken_to_be_there_until_its_answers_say_otherwise() {
        use crate::inference::far_guesses::MadeBy;
        let now = std::time::Instant::now();
        let held = run("held-there");
        assert_eq!(sat_out(&held, true), OUT_FIRST);
        the_far_end_guessed_alone(&held, MadeBy::BlockDrafter, 9, 96, now);
        assert_eq!(sat_out(&held, true), 0, "then both ends are weighed");
        over(&held, 22, 3, 5);
        assert_eq!(sat_out(&held, true), 2 * OUT_FIRST);

        let not_held = run("not-held-there");
        assert!(the_guessers_here_sit_out(&not_held, true, now));
        // A reply of a few words tells nothing.
        the_far_end_guessed_alone(&not_held, MadeBy::Unsaid, 0, 3, now);
        assert!(the_guessers_here_sit_out(&not_held, true, now));
        the_far_end_guessed_alone(&not_held, MadeBy::ReplyLearner, 9, 96, now);
        assert_eq!(sat_out(&not_held, true), 0);
        // Never weighed, so neither end starts ahead.
        assert_eq!(over(&not_held, 8, 3, 5)[4..], [Side::Far; 4]);
    }

    #[test]
    fn an_end_that_stops_guessing_gives_the_next_reply_back() {
        use crate::inference::far_guesses::MadeBy;
        let now = std::time::Instant::now();
        let run = run("fell-silent");
        over(&run, 22, 3, 5);
        assert!(the_guessers_here_sit_out(&run, false, now));
        // Its learner won by rounds, so who guesses does not matter: that it guesses does.
        the_far_end_guessed_alone(&run, MadeBy::ReplyLearner, 9, 96, now);
        assert!(the_guessers_here_sit_out(&run, false, now));
        the_far_end_guessed_alone(&run, MadeBy::ReplyLearner, 0, 96, now);
        assert!(!the_guessers_here_sit_out(&run, false, now));

        // One that won with a drafter and now follows the words has lost it.
        over(&run, 22, 3, 5);
        assert!(the_guessers_here_sit_out(&run, false, now));
        the_far_end_guessed_alone(&run, MadeBy::BlockDrafter, 9, 96, now);
        assert!(the_guessers_here_sit_out(&run, false, now));
        the_far_end_guessed_alone(&run, MadeBy::ReplyLearner, 9, 96, now);
        assert!(!the_guessers_here_sit_out(&run, false, now));

        // What a reply two computers took turns in showed is kept for neither.
        let mut whose = WhoseRound::over(run.clone(), now);
        whose.of_no_one_run();
        for _ in 0..22 {
            let side = whose.begins();
            whose.wrote(side, if side == Side::Near { 3 } else { 5 }, 100.0);
        }
        drop(whose);
        assert!(!the_guessers_here_sit_out(&run, false, now));
        // And what a run showed ends with the hour.
        over(&run, 22, 3, 5);
        assert!(!the_guessers_here_sit_out(&run, false, now + 2 * SHOWN_FOR));
    }

    /// Replies too short to judge again do not keep the guessers here ahead for good: that they were faster lapses an hour after it was judged.
    #[test]
    fn a_verdict_for_the_guessers_here_lapses_whatever_short_replies_follow() {
        let run = run("near-won-once");
        over(&run, 22, 5, 3);
        let at = |run: &Run| runs().get(run).map(|s| (s.at, s.faster));
        let judged = at(&run);
        assert!(judged.is_some_and(|(_, faster)| faster == Side::Near));
        for _ in 0..3 {
            over(&run, TURN, 5, 3);
        }
        assert_eq!(at(&run), judged);
        // The far end's is told again by a trial that came to nothing: those who lost do not come back sooner for it.
        over(&run, 22, 3, 5);
        let judged = at(&run);
        over(&run, TURN, 3, 5);
        assert!(at(&run).map(|s| s.0) > judged.map(|s| s.0));
    }

    fn rounds_of(side: Side, took: &[Side]) -> usize {
        took.iter().filter(|s| **s == side).count()
    }

    #[test]
    fn a_drafter_here_that_writes_faster_keeps_the_rounds() {
        let (took, whose) = reply(60, |side, _| Some(if side == Side::Near { 5 } else { 3 }));
        // The far end's: its first turn, and one trial 16 rounds on.
        assert_eq!(rounds_of(Side::Far, &took), 2 * TURN as usize, "{took:?}");
        assert_eq!(whose.said().0, Some(Side::Near));
        assert!(!whose.near_is_out());
    }

    #[test]
    fn a_far_end_that_writes_faster_takes_them_and_the_guessers_here_stop() {
        let (took, whose) = reply(200, |side, _| Some(if side == Side::Near { 3 } else { 5 }));
        assert!(whose.near_is_out());
        assert_eq!(rounds_of(Side::Near, &took), 2 * TURN as usize, "{took:?}");
        assert_eq!(took.len(), (4 * TURN + FIRST_WAIT - TURN) as usize);
    }

    #[test]
    fn a_far_end_that_learns_the_reply_wins_the_rounds_back() {
        let (took, whose) = reply(120, |side, round| {
            Some(match side {
                Side::Near => 3,
                Side::Far if round < 20 => 1,
                Side::Far => 6,
            })
        });
        assert_eq!(whose.said().0, Some(Side::Far));
        assert!(rounds_of(Side::Far, &took) > 20, "{took:?}");
    }

    #[test]
    fn one_that_has_nothing_to_say_does_not_hold_the_verdict_up() {
        let (_, whose) = reply(3 * TURN, |side, _| (side == Side::Far).then_some(2));
        assert_eq!(whose.said().0, Some(Side::Far));
        let (_, whose) = reply(3 * TURN, |side, _| (side == Side::Near).then_some(2));
        assert_eq!(whose.said().0, Some(Side::Near));
        // The far end silent in its trials too: each still ends.
        let (took, whose) = reply(200, |side, _| (side == Side::Near).then_some(2));
        assert_eq!(rounds_of(Side::Far, &took), 0);
        assert_eq!(whose.wait, LONGEST_WAIT);
    }

    #[test]
    fn one_guess_is_asked_for_only_while_the_next_round_is_surely_decided_here() {
        let mut whose = WhoseRound::default();
        let (mut sure, mut sure_of) = (false, 0);
        for round in 0..200 {
            let side = whose.begins();
            assert!(
                !sure || side == Side::Near,
                "round {round}: the far end was asked for one guess and then given the round"
            );
            sure = whose.stays_near();
            sure_of += usize::from(sure);
            whose.wrote(side, if side == Side::Near { 5 } else { 3 }, 100.0);
        }
        assert!(sure_of > 150, "{sure_of}");
    }

    /// Guessers here that won and then have nothing to say: the far end is asked for all its guesses from the next round on, and is tried.
    #[test]
    fn a_winner_that_falls_silent_does_not_keep_the_far_end_to_one_guess() {
        let mut whose = WhoseRound::default();
        while whose.faster.is_none() {
            let side = whose.begins();
            whose.wrote(side, if side == Side::Near { 5 } else { 3 }, 100.0);
        }
        assert_eq!(whose.faster, Some(Side::Near));
        whose.begins();
        assert!(whose.stays_near());
        // That round was written word by word: nobody took it.
        let mut asked_there = 0;
        for _ in 0..FIRST_WAIT + 1 {
            asked_there += usize::from(whose.begins() == Side::Far);
            assert!(!whose.stays_near());
        }
        assert!(asked_there > 0, "never tried against");
    }
}
