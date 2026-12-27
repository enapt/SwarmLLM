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
//! **And there is a third way: every reply's guesses checked in ONE pass**
//! (`model_worker::checked_together`), the weights read once for all of their
//! rows. What it writes depends on how much each reply's guesses are kept, so
//! it is not priced from parts: it is tried for the replies there are, a few
//! passes, and kept where it wrote more words a millisecond than the tick
//! above ([`SharedSteps::everybody_in_one_pass`]).
//!
//! Prior art: SmartSpec (arXiv 2406.14066) chooses by tokens a unit of time,
//! no guesses among the choices, from a linear price fitted beforehand; Nightjar
//! (arXiv 2512.22420) learns the price per batch size while serving; vLLM and
//! SGLang choose one count for the whole batch. llama.cpp's server checks every
//! request's guesses in one batch. Requests taking turns with rounds of their
//! own: none found. It is weighed against the one pass here because a round
//! alone runs as one captured graph on a card and a batch's step does not.

use std::collections::VecDeque;

use crate::inference::dsd_controller::Delivered;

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
    /// The way in which everybody's guesses are checked in one pass.
    one_pass: OnePass,
}

/// What checking every reply's guesses in one pass wrote, for the replies that
/// share the worker now.
#[derive(Debug, Clone, Default)]
struct OnePass {
    /// The replies it was tried for. Another set guesses with other luck.
    of: Vec<uuid::Uuid>,
    /// Passes run for them.
    ran: u32,
    wrote: Delivered,
    /// The tick it was last timed in.
    at: u64,
    /// Is it the way that runs?
    runs: bool,
    /// Has it been tried enough to be judged ([`Self::is_judged`])?
    judged: bool,
}

impl OnePass {
    /// Passes run before the way is judged, and the first of them not counted:
    /// they pay for what the card does once, and find replies still handing out
    /// a round of their own.
    const TRIED: u32 = 8;
    const NOT_COUNTED: u32 = 2;

    /// Passes after which a way this much dearer is given up without the rest:
    /// on a processor each pass too many is a tenth of a second.
    const GIVEN_UP_AFTER: u32 = 4;
    const FAR_DEARER: f64 = 1.25;

    /// Settles whether it has been tried enough, a word for each reply taking
    /// `ms` in it (`None`: not known yet) and `tick` by the other ways.
    fn is_judged(&mut self, ms: Option<f64>, tick: f64) -> bool {
        self.judged |= self.ran >= Self::TRIED
            || (self.ran >= Self::GIVEN_UP_AFTER
                && ms.is_some_and(|ms| ms > tick * Self::FAR_DEARER));
        self.judged
    }
}

/// A/B switch: `SWARMLLM_CHECKS_IN_ONE_PASS=0` leaves replies to take turns.
fn checks_in_one_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_CHECKS_IN_ONE_PASS").map_or(true, |v| v != "0"))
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

    /// Are the guesses of `replies` (the requests `who`) all checked in one
    /// pass this tick, in place of `guess` ([`who_guesses`])? Tried for a set
    /// of replies once each of them has a price of its own, then by which way
    /// writes more words a millisecond; the way that does not run is tried
    /// again as its figure grows old, like every price here.
    pub(crate) fn everybody_in_one_pass(
        &mut self,
        who: &[uuid::Uuid],
        replies: &[Reply],
        guess: &[bool],
    ) -> bool {
        let guessers = replies.iter().any(|r| matches!(r, Reply::MayGuess { .. }));
        if replies.len() < 2 || !guessers || !checks_in_one_pass() {
            return false;
        }
        if self.one_pass.of != who {
            self.one_pass = OnePass {
                of: who.to_vec(),
                ..Default::default()
            };
        }
        let Some(tick) = self.tick_ms(replies, guess) else {
            return false;
        };
        let now = self.now;
        let pass = &mut self.one_pass;
        // What a word for each of them takes in it.
        let ms = pass
            .wrote
            .per_ms()
            .map(|rate| aged(replies.len() as f64 / rate, now.saturating_sub(pass.at)));
        let margin = if pass.runs {
            1.0 / WORTH_A_CHANGE
        } else {
            WORTH_A_CHANGE
        };
        let runs = !pass.is_judged(ms, tick) || ms.is_some_and(|ms| ms < tick * margin);
        if runs != pass.runs {
            tracing::debug!(
                replies = replies.len(),
                runs,
                tried = pass.ran,
                words_a_ms = pass.wrote.per_ms(),
                apart_words_a_ms = replies.len() as f64 / tick,
                "DIAG: whether the replies' guesses are checked in one pass changed (#790)"
            );
        }
        pass.runs = runs;
        runs
    }

    /// A pass that checked everybody's guesses ran: the words the replies wrote
    /// in it and what it took, their guesses' own time included; `None` where
    /// not every reply was in it.
    pub(crate) fn a_pass_ran(&mut self, timed: Option<(usize, f64)>) {
        let pass = &mut self.one_pass;
        pass.ran = pass.ran.saturating_add(1);
        if let Some((words, ms)) = timed.filter(|_| pass.ran > OnePass::NOT_COUNTED) {
            pass.wrote.record(words, ms);
            pass.at = self.now;
        }
    }

    /// What a tick takes, a word for each of `replies`, with those of `guess`
    /// guessing by themselves and the rest in one step. `None` while a reply
    /// has no price yet, or the step none.
    fn tick_ms(&self, replies: &[Reply], guess: &[bool]) -> Option<f64> {
        let mut own_ms = 0.0;
        for (reply, _) in replies.iter().zip(guess).filter(|(_, guess)| **guess) {
            match *reply {
                Reply::MayGuess { ms, ago, .. } => own_ms += aged(ms, ago),
                Reply::Shares | Reply::OnTrial => return None,
            }
        }
        let sharing = guess.iter().filter(|g| !**g).count();
        Some(own_ms + self.price(sharing)?)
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

    /// Replies that write a word each every `tick` ms by themselves, and `pass`
    /// words a pass of `ms` together: which way runs, after `ticks` more.
    fn ways(s: &mut SharedSteps, who: &[uuid::Uuid], own: f64, pass: (usize, f64)) -> Vec<bool> {
        let replies = vec![may(own, true); who.len()];
        (0..40)
            .map(|_| {
                s.tick();
                let guess = who_guesses(&replies, |n| s.price(n));
                let together = s.everybody_in_one_pass(who, &replies, &guess);
                if together {
                    s.a_pass_ran(Some(pass));
                }
                together
            })
            .collect()
    }

    /// Everybody's guesses in one pass is tried for a few passes, stays where it
    /// writes more words a millisecond, goes where it does not, and is tried
    /// anew for another set of replies.
    #[test]
    fn one_pass_for_everybody_is_tried_and_kept_where_it_writes_more() {
        let ids: Vec<uuid::Uuid> = (0..3).map(|_| uuid::Uuid::new_v4()).collect();
        let tried = OnePass::TRIED as usize;
        // Two replies of 6 ms a word by themselves: 0.167 words a ms.
        let mut s = steps(&[(1, 11.0), (2, 20.0), (3, 27.0)]);
        let ran = ways(&mut s, &ids[..2], 6.0, (8, 32.0));
        assert!(ran.iter().all(|r| *r), "0.25 a ms: {ran:?}");
        let mut s = steps(&[(1, 11.0), (2, 20.0), (3, 27.0)]);
        let ran = ways(&mut s, &ids[..2], 6.0, (8, 64.0));
        let soon = OnePass::GIVEN_UP_AFTER as usize;
        assert!(ran[..soon].iter().all(|r| *r), "tried: {ran:?}");
        assert!(!ran[soon..].iter().any(|r| *r), "0.125 a ms: {ran:?}");
        // The third arrives: another set, tried again. 18 ms a word each apart,
        // 20 in one pass: too close to give up early.
        let ran = ways(&mut s, &ids, 6.0, (12, 80.0));
        assert_eq!(ran.iter().take_while(|r| **r).count(), tried, "{ran:?}");
    }

    /// Not before every reply has a price, not for one reply, not where nobody
    /// guesses; and a step nobody timed leaves nothing to weigh it against.
    #[test]
    fn one_pass_waits_until_there_is_something_to_weigh_it_against() {
        let ids: Vec<uuid::Uuid> = (0..2).map(|_| uuid::Uuid::new_v4()).collect();
        let mut s = steps(&[(1, 11.0), (2, 20.0)]);
        let m = may(6.0, true);
        assert!(!s.everybody_in_one_pass(&ids, &[m, Reply::OnTrial], &[true, true]));
        assert!(!s.everybody_in_one_pass(&ids[..1], &[m], &[true]));
        assert!(!s.everybody_in_one_pass(&ids, &[Reply::Shares; 2], &[false, false]));
        assert!(s.everybody_in_one_pass(&ids, &[m, Reply::Shares], &[true, false]));
        let mut never = SharedSteps::default();
        assert!(!never.everybody_in_one_pass(&ids, &[m, Reply::Shares], &[true, false]));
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
