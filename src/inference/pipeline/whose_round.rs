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

/// Rounds each is given before the first verdict, and in every later trial.
const TURN: u32 = 4;
/// Rounds the winner has before the other is tried again: doubled by each trial that changes nothing.
const FIRST_WAIT: u32 = 16;
const LONGEST_WAIT: u32 = 64;
/// Rounds of its own each is judged by.
const REMEMBERED: usize = 8;
/// Verdicts in a row against the guessers here after which they are dropped for the reply: their rows cross the link every round.
const LOST_FOR_GOOD: u32 = 2;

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
}

impl WhoseRound {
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
