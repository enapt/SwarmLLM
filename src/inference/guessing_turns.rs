//! Which of the replies that share a worker guess ahead by themselves, and
//! which share the batch's step (#790).
//!
//! A reply that runs alone guesses: its rounds check several words in one read
//! of the weights. A batch's step reads the weights once for every reply in it,
//! one word each. Until 2026-12-27 a reply stopped guessing the moment another
//! arrived, whatever each way cost, and two chats on one card wrote FEWER words
//! between them than one (a field report's 9B: 86 words a second alone, 68 for
//! two; one alone with its drafter 144).
//!
//! Every reply writes one word a tick, so what a tick takes is what the replies
//! wait for a word: the batch's step for those that share it, plus each
//! guessing reply's own time a word. [`who_guesses`] takes the set with the
//! shortest tick, from what both ways were MEASURED at on this machine, with
//! this model, on this reply's text.
//!
//! **A price nobody measures any more grows stale**, and only the way that runs
//! is measured. So a price loses half its weight over [`HALVES_AFTER`] ticks it
//! was not measured in, and the other way is tried again once that would change
//! the answer: soon where the two are close, seldom where they are not. A step
//! of several costs at least what one of fewer does, so a step never timed at
//! some number of replies is priced at the dearest one below it: it is tried
//! where it could win, and then known. The one that is always known is a step
//! of ONE reply, which every guesser times for its own choices
//! ([`SharedSteps::one_alone`]). Without it nobody ever shared (2026-12-27: a 9B
//! whose rounds took 18-23 ms a word, a lone step 19 and one of two 30, kept two
//! chats guessing at 41 ms a tick).
//!
//! Prior art: SmartSpec (arXiv 2406.14066) chooses by tokens a unit of time,
//! no guesses among the choices, from a linear price fitted beforehand; Nightjar
//! (arXiv 2512.22420) learns the price per batch size while serving; vLLM and
//! SGLang choose one count for the whole batch. llama.cpp's server checks every
//! request's guesses in one batch. Requests taking turns with rounds of their
//! own: none found. It is what fits here first, because a round alone runs as
//! one captured graph on a card and a batch's step does not.

use std::collections::VecDeque;

/// Ticks after which a price that was not measured again counts half.
const HALVES_AFTER: f64 = 256.0;

/// The set that guesses now is left only for one whose tick is this much
/// shorter: rounds are uneven, and a set changed on every wobble pays for it.
const WORTH_A_CHANGE: f64 = 0.95;

/// A price as it counts after `ticks` in which it was not measured.
fn aged(ms: f64, ticks: u64) -> f64 {
    ms * 0.5f64.powf(ticks as f64 / HALVES_AFTER)
}

/// The times of a step of one size, latest last.
///
/// Its price is the quickest quarter of the last [`Self::WINDOW`]: whatever
/// disturbs a step only makes it slower. On a desktop's card five steps in a
/// row took 48 ms in place of 25 every few seconds (2026-12-27, two chats with
/// a 9B); a median of eight took that for the price, the replies went back to
/// guessing, and as only the way that runs is timed they stayed there for two
/// seconds. TCP BBR reads a path's own delay as the least of a window for the
/// same reason. A step that did grow dearer is believed after 25.
#[derive(Debug, Clone, Default)]
struct StepTimes(VecDeque<f64>);

impl StepTimes {
    const WINDOW: usize = 32;

    /// A step this much quicker than the price starts the times over: the ones
    /// before it were something else's (what a card does once, a hot card).
    const FASTER: f64 = 0.75;

    fn record(&mut self, ms: f64) {
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        if self.price().is_some_and(|p| ms < p * Self::FASTER) {
            self.0.clear();
        }
        if self.0.len() == Self::WINDOW {
            self.0.pop_front();
        }
        self.0.push_back(ms);
    }

    /// `None` before [`SharedSteps::TIMED`] steps were timed.
    fn price(&self) -> Option<f64> {
        if self.0.len() < SharedSteps::TIMED {
            return None;
        }
        let mut sorted: Vec<f64> = self.0.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        Some(sorted[(sorted.len() - 1) / 4])
    }
}

/// What one shared step takes, by how many replies are in it, as this worker
/// timed them.
#[derive(Debug, Clone, Default)]
pub(crate) struct SharedSteps {
    /// Index `n - 1`: `n` replies, and the tick it was last timed in.
    by_replies: Vec<(StepTimes, u64)>,
    /// Ticks counted ([`Self::tick`]).
    now: u64,
}

impl SharedSteps {
    /// Times a step must have been run before its time is a price: the first of
    /// its size pay for what the card does once. Of two, both could be slow: a
    /// 9B's step of two read 50 ms where it takes 26, and its first pair of chats
    /// guessed for four seconds against that price.
    const TIMED: usize = 4;

    /// One more tick of the worker's loop: its number.
    pub(crate) fn tick(&mut self) -> u64 {
        self.now = self.now.saturating_add(1);
        self.now
    }

    /// The number of the last tick.
    pub(crate) fn now(&self) -> u64 {
        self.now
    }

    /// A step of `replies` rows took `ms`, its words drawn.
    pub(crate) fn record(&mut self, replies: usize, ms: f64) {
        if replies == 0 {
            return;
        }
        if self.by_replies.len() < replies {
            self.by_replies.resize_with(replies, Default::default);
        }
        let (times, at) = &mut self.by_replies[replies - 1];
        times.record(ms);
        *at = self.now;
    }

    /// What one reply's own plain step takes, as its guesser timed it: a median
    /// already, so a price at once.
    pub(crate) fn one_alone(&mut self, ms: f64) {
        for _ in 0..Self::TIMED {
            self.record(1, ms);
        }
    }

    /// What a step of `replies` rows is taken to cost, `None` where no step was
    /// ever timed: its own time as it counts now ([`Self::TIMED`]), and never
    /// less than a step of fewer replies.
    pub(crate) fn price(&self, replies: usize) -> Option<f64> {
        if replies == 0 {
            return Some(0.0);
        }
        self.by_replies
            .iter()
            .take(replies)
            .filter_map(|(m, at)| Some(aged(m.price()?, self.now.saturating_sub(*at))))
            .max_by(f64::total_cmp)
    }

    /// The figures, for the log: `n:ms` for every number of replies timed.
    pub(crate) fn summary(&self) -> String {
        let timed: Vec<String> = self
            .by_replies
            .iter()
            .enumerate()
            .filter_map(|(i, (m, _))| Some(format!("{}:{:.1}", i + 1, m.price()?)))
            .collect();
        timed.join(" ")
    }
}

/// One reply, as [`who_guesses`] weighs it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Reply {
    /// It cannot guess.
    Shares,
    /// It guesses until it can be priced, whatever the prices say: its first
    /// rounds, or a few after a while in the batch.
    OnTrial,
    /// It can guess, at `ms` a word its own rounds last took, measured `ago`
    /// ticks ago; `now`: it guesses at present.
    MayGuess { ms: f64, ago: u64, now: bool },
}

/// Which of `replies` guess by themselves in this tick; the rest share one
/// step. `step(n)` is what a step of `n` replies costs
/// ([`SharedSteps::price`]).
///
/// For each number of guessing replies the cheapest are the ones to take, so
/// the replies are put in order of their price and only as many sets as there
/// are replies are compared. With no step ever timed everyone who can guess
/// does.
pub(crate) fn who_guesses(replies: &[Reply], step: impl Fn(usize) -> Option<f64>) -> Vec<bool> {
    let mut guesses: Vec<bool> = replies.iter().map(|r| *r == Reply::OnTrial).collect();
    let mut may: Vec<(usize, f64, bool)> = replies
        .iter()
        .enumerate()
        .filter_map(|(i, r)| match *r {
            Reply::MayGuess { ms, ago, now } => Some((i, aged(ms, ago), now)),
            Reply::Shares | Reply::OnTrial => None,
        })
        .collect();
    may.sort_by(|a, b| a.1.total_cmp(&b.1));
    let always_share = replies.iter().filter(|r| **r == Reply::Shares).count();

    // The tick with a set guessing and the rest in the step.
    let tick = |own_ms: f64, own: usize| step(always_share + may.len() - own).map(|s| s + own_ms);
    let as_now = tick(
        may.iter().filter(|m| m.2).map(|m| m.1).sum(),
        may.iter().filter(|m| m.2).count(),
    );
    let mut best: Option<(f64, usize)> = None;
    let mut own_ms = 0.0;
    for own in 0..=may.len() {
        if own > 0 {
            own_ms += may[own - 1].1;
        }
        if let Some(t) = tick(own_ms, own) {
            if best.is_none_or(|(b, _)| t < b) {
                best = Some((t, own));
            }
        }
    }
    let kept = |(ms, _): &(f64, usize)| as_now.is_none_or(|now| *ms < now * WORTH_A_CHANGE);
    match best {
        // Nothing was ever timed but the empty step, which only everyone
        // guessing leaves: `best` is that one.
        Some(best) if kept(&best) => {
            for &(i, ..) in &may[..best.1] {
                guesses[i] = true;
            }
        }
        _ => {
            for &(i, _, now) in &may {
                guesses[i] = now;
            }
        }
    }
    guesses
}

#[cfg(test)]
mod tests {
    use super::*;

    fn may(ms: f64, now: bool) -> Reply {
        Reply::MayGuess { ms, ago: 0, now }
    }

    fn steps(timed: &[(usize, f64)]) -> SharedSteps {
        let mut s = SharedSteps::default();
        for &(n, ms) in timed {
            for _ in 0..SharedSteps::TIMED {
                s.record(n, ms);
            }
        }
        s
    }

    /// The report's shape, measured 2026-12-27 (Qwen 3.5 4B, RTX 3070 Laptop):
    /// a reply's own rounds 6.2 ms a word, a step of two 20 ms, of three 27.
    #[test]
    fn two_and_three_replies_that_guess_well_keep_guessing() {
        let s = steps(&[(1, 11.0), (2, 20.0), (3, 27.0)]);
        for n in [2, 3] {
            let replies = vec![may(6.2, true); n];
            assert_eq!(who_guesses(&replies, |n| s.price(n)), vec![true; n]);
            // And from the batch they come back to it.
            let replies = vec![may(6.2, false); n];
            assert_eq!(who_guesses(&replies, |n| s.price(n)), vec![true; n]);
        }
    }

    /// A 14B's eight: 9.8 ms a word each against 56 ms for all eight in one step.
    #[test]
    fn eight_replies_share_the_step() {
        let s = steps(&[(1, 20.0), (2, 36.0), (4, 43.0), (7, 53.0), (8, 56.0)]);
        let replies = vec![may(9.8, true); 8];
        assert_eq!(who_guesses(&replies, |n| s.price(n)), vec![false; 8]);
    }

    /// One that copies its prompt guesses by itself beside a step of the rest.
    #[test]
    fn the_cheap_reply_guesses_and_the_dear_ones_share() {
        let s = steps(&[(1, 20.0), (2, 22.0), (3, 26.0)]);
        let replies = [may(19.0, false), may(2.0, false), may(18.0, false)];
        assert_eq!(
            who_guesses(&replies, |n| s.price(n)),
            vec![false, true, false]
        );
    }

    #[test]
    fn a_reply_that_cannot_guess_shares_and_one_on_trial_guesses() {
        let s = steps(&[(1, 5.0), (2, 6.0), (3, 7.0)]);
        let replies = [Reply::Shares, Reply::OnTrial, may(50.0, true)];
        assert_eq!(
            who_guesses(&replies, |n| s.price(n)),
            vec![false, true, false]
        );
    }

    /// Before any step was timed there is nothing to weigh a guess against.
    #[test]
    fn with_no_step_timed_everyone_who_can_guesses() {
        let s = SharedSteps::default();
        assert_eq!(
            who_guesses(&[may(9.0, false), may(9.0, true)], |n| s.price(n)),
            vec![true, true]
        );
        // Beside one that cannot guess the step is unpriced: as it was.
        assert_eq!(
            who_guesses(&[may(9.0, false), Reply::Shares], |n| s.price(n)),
            vec![false, false]
        );
    }

    /// A set is not left for one hardly better.
    #[test]
    fn a_wobble_changes_nothing() {
        let s = steps(&[(1, 10.0), (2, 20.0)]);
        // 20.4 guessing against 20 sharing, and 19.6 against 20.
        assert_eq!(
            who_guesses(&[may(10.2, true); 2], |n| s.price(n)),
            vec![true; 2]
        );
        assert_eq!(
            who_guesses(&[may(9.8, false); 2], |n| s.price(n)),
            vec![false; 2]
        );
    }

    /// A number of replies never timed is tried where a cheap step would win,
    /// and once timed it stands.
    #[test]
    fn a_step_never_timed_is_tried_and_then_known() {
        let mut s = steps(&[(1, 11.0)]);
        let replies = [may(6.2, true); 2];
        assert_eq!(s.price(2), Some(11.0));
        assert_eq!(who_guesses(&replies, |n| s.price(n)), vec![false; 2]);
        // The first two pay for what the card does once: tried until four are
        // timed, and neither of the slow ones is the price.
        for ms in [900.0, 50.0, 20.0] {
            s.record(2, ms);
            assert_eq!(who_guesses(&replies, |n| s.price(n)), vec![false; 2]);
        }
        s.record(2, 20.0);
        assert_eq!(s.price(2), Some(20.0));
        assert_eq!(who_guesses(&replies, |n| s.price(n)), vec![true; 2]);
        // One that copies at 3 ms a word is not held up to find out.
        let s = steps(&[(1, 11.0)]);
        assert_eq!(
            who_guesses(&[may(3.0, true); 2], |n| s.price(n)),
            vec![true; 2]
        );
    }

    /// Five slow steps in a row are the desktop's, not the batch's; one that
    /// stays dearer is believed, and a quicker one at once.
    #[test]
    fn a_step_disturbed_for_a_moment_keeps_its_price() {
        // Right after its first steps, and with a window full of them.
        for known in [0, StepTimes::WINDOW] {
            let mut s = steps(&[(2, 25.0)]);
            (0..known).for_each(|_| s.record(2, 25.0));
            (0..5).for_each(|_| s.record(2, 48.0));
            assert_eq!(s.price(2), Some(25.0));
        }
        let mut s = steps(&[(2, 25.0)]);
        (0..StepTimes::WINDOW).for_each(|_| s.record(2, 25.0));
        let believed = (1..)
            .find(|_| {
                s.record(2, 48.0);
                s.price(2) == Some(48.0)
            })
            .unwrap();
        assert_eq!(believed, 25);
        for _ in 0..SharedSteps::TIMED {
            s.record(2, 25.0);
        }
        assert_eq!(s.price(2), Some(25.0));
    }

    /// The way that does not run is tried again, sooner the closer it was.
    #[test]
    fn a_price_not_measured_any_more_is_tried_again() {
        let after = |own: f64, shared: f64| {
            let mut s = steps(&[(1, 11.0), (2, shared)]);
            (0u64..)
                .find(|_| {
                    s.tick();
                    who_guesses(&[may(own, true); 2], |n| s.price(n)) == [false, false]
                })
                .unwrap()
        };
        let (close, far) = (after(9.0, 20.0), after(4.0, 40.0));
        assert!(close < 100, "18 against 20: {close} ticks");
        assert!((400..800).contains(&far), "8 against 40: {far} ticks");

        // And a reply in the batch tries its guesses again.
        let s = steps(&[(1, 11.0), (2, 12.0)]);
        let set = |ago| {
            let r = Reply::MayGuess {
                ms: 11.0,
                ago,
                now: false,
            };
            who_guesses(&[r; 2], |n| s.price(n))
        };
        assert_eq!(set(0), vec![false; 2]);
        assert_eq!(set(400), vec![true; 2]);
    }

    /// Qwen 3.5 9B on a card with no room for its drafter: rounds of 18 and
    /// 23 ms a word, a lone step 19 ms. A step of two was never timed, so it is
    /// priced as the lone one and tried; timed at 30, it stays the choice.
    #[test]
    fn a_step_never_tried_is_tried_where_a_lone_step_says_it_could_win() {
        let mut s = SharedSteps::default();
        let dear = [may(17.8, true), may(23.4, true)];
        assert_eq!(who_guesses(&dear, |n| s.price(n)), vec![true; 2]);
        s.one_alone(19.0);
        assert_eq!(who_guesses(&dear, |n| s.price(n)), vec![false; 2]);
        for _ in 0..SharedSteps::TIMED {
            s.record(2, 30.0);
        }
        let shared = [may(17.8, false), may(23.4, false)];
        assert_eq!(who_guesses(&shared, |n| s.price(n)), vec![false; 2]);
        // Two whose rounds together are cheaper than one lone step: never tried.
        let mut s = SharedSteps::default();
        s.one_alone(11.0);
        let cheap = [may(3.0, true), may(6.0, true)];
        assert_eq!(who_guesses(&cheap, |n| s.price(n)), vec![true; 2]);
    }

    /// However long ago a step of two was timed, it is not taken to cost less
    /// than the lone step timed just now.
    #[test]
    fn a_stale_price_never_falls_below_a_smaller_steps() {
        let mut s = steps(&[(2, 30.0)]);
        for _ in 0..2000 {
            s.tick();
        }
        s.one_alone(19.0);
        assert_eq!(s.price(2), Some(19.0));
        assert_eq!(s.price(3), Some(19.0));
    }
}
