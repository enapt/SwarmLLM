//! Which of a guess head's guesses a round checks, by how sure the head was of each.
//!
//! A reply's guess head (`split::mtp`) was judged by ONE figure, how often its guesses were
//! kept of late, so a round checked the same count whether the head knew the next word or
//! not. Where a check of four rows costs half a step more than a step of one, that loses on
//! prose: Ternary Bonsai 2.5 27B wrote a story at 30.7 tokens a second with its head and 34.3
//! without (RTX 3070 Laptop, 2027-01-01). The head says with every guess how sure it is, and
//! that was read and thrown away.
//!
//! Here each guess is worth what it will probably write, less what its row costs at the pace
//! the reply is written at: [`Worth::how_many`] is the run of guesses worth checking, zero
//! included, and [`Worth::another`] whether making one more is worth the head's time. How
//! often a guess of a given sureness is kept is learned as the reply goes ([`HowOften`]):
//! every round shows it for the first guess, checked or not, because the word comes anyway.
//!
//! Prior art: llama.cpp's `--spec-draft-p-min` and Hugging Face's
//! `assistant_confidence_threshold` stop a draft at a fixed sureness, SpecDec++ (arXiv
//! 2405.19715) where a trained head says a miss is likely, AdaEDL (arXiv 2410.18351) at a
//! bound from the entropy. None reads what a row costs, which here runs from nothing (a
//! large card) to a whole step (a processor). The count that gives the most words a
//! millisecond over a whole reply is the one that gains most in EACH round at the reply's own
//! pace (Dinkelbach 1967, the ratio of two sums).

/// Of a row of `scores`, the share of the likelihood its `best` has — the head's own
/// probability of its guess. Scores [`FAR_BELOW`] under the best add nothing to the sum: of a
/// quarter of a million nearly all are, and a whole softmax took a millisecond a guess. A row
/// so flat that the best has under a tenth is read no further: no guess pays at that.
pub(crate) fn how_sure(scores: &[f32], best: f32) -> f32 {
    /// e^-12 of the best's share each.
    const FAR_BELOW: f32 = 12.0;
    let floor = best - FAR_BELOW;
    let mut sum = 0.0f32;
    for piece in scores.chunks(64) {
        if piece.iter().fold(false, |near, &s| near | (s > floor)) {
            let near = piece.iter().filter(|&&s| s > floor);
            sum += near.map(|&s| (s - best).exp()).sum::<f32>();
            if sum > 10.0 {
                break;
            }
        }
    }
    if sum >= 1.0 {
        sum.recip()
    } else {
        0.0
    }
}

/// How often a head's guesses were right, by how sure it was of them: a reply's first guess
/// after a known word apart from the later ones, which read the head's own output.
#[derive(Debug, Clone)]
pub(crate) struct HowOften {
    /// Of each place and sureness: guesses right, guesses judged, guesses made.
    seen: [[Seen; EDGES.len() + 1]; 2],
}

#[derive(Debug, Clone, Copy, Default)]
struct Seen {
    right: f64,
    judged: f64,
    made: f64,
}

/// Where one class of sureness ends and the next begins: finer where the head is sure,
/// which is where the runs are.
const EDGES: [f32; 7] = [0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.97];

/// A class's sureness where no guess has been made in it.
const MIDDLES: [f64; 8] = [0.1, 0.28, 0.43, 0.58, 0.73, 0.85, 0.94, 0.99];

impl Default for HowOften {
    /// A head is right as often as it says, and as often sure as not, until seen otherwise.
    fn default() -> Self {
        let made = |_| Seen {
            made: 0.5,
            ..Seen::default()
        };
        Self {
            seen: std::array::from_fn(|_| std::array::from_fn(made)),
        }
    }
}

impl HowOften {
    /// The head's word for itself counts as this many judged guesses.
    const ITS_WORD: f64 = 3.0;
    /// What a guess leaves of those before it: a reply turns from prose to code.
    const KEEP: f64 = 0.985;
    /// What the next reply takes over: a few dozen guesses' weight.
    const CARRIED: f64 = 0.5;

    fn class(sure: f32) -> usize {
        EDGES.iter().filter(|&&edge| sure >= edge).count()
    }

    /// The chance that guess `place` (from 0) of a run is right, where those before it are.
    pub(crate) fn chance(&self, place: usize, sure: f32) -> f64 {
        let seen = self.seen[place.min(1)][Self::class(sure)];
        let word = f64::from(sure).clamp(0.0, 1.0);
        (Self::ITS_WORD * word + seen.right) / (Self::ITS_WORD + seen.judged)
    }

    /// Guess `place` was made this sure.
    fn made(&mut self, place: usize, sure: f32) {
        let classes = &mut self.seen[place.min(1)];
        for seen in classes.iter_mut() {
            seen.made *= Self::KEEP;
        }
        classes[Self::class(sure)].made += 1.0;
    }

    /// The word at guess `place` is known, the ones before it having been right.
    fn judged(&mut self, place: usize, sure: f32, right: bool) {
        let seen = &mut self.seen[place.min(1)][Self::class(sure)];
        seen.right = seen.right * Self::KEEP + f64::from(u8::from(right));
        seen.judged = seen.judged * Self::KEEP + 1.0;
    }

    /// A run ended at its first guess: what was seen of the later ones fades, or a stretch of
    /// misses would keep them from being tried again for the rest of the reply.
    fn no_later_guess(&mut self) {
        for seen in &mut self.seen[1] {
            seen.right *= Self::KEEP;
            seen.judged *= Self::KEEP;
        }
    }

    /// What a guess at `place`, not made yet, is worth on average above `cost` words where it
    /// is checked only if it is worth more, `reach` being the chance that the ones before it
    /// are right: over how sure the head has been of late.
    fn hoped(&self, place: usize, reach: f64, cost: f64) -> f64 {
        let classes = &self.seen[place.min(1)];
        let all: f64 = classes.iter().map(|s| s.made).sum();
        let gain = classes.iter().zip(MIDDLES).map(|(seen, middle)| {
            let chance = (Self::ITS_WORD * middle + seen.right) / (Self::ITS_WORD + seen.judged);
            seen.made * (reach * chance - cost).max(0.0)
        });
        gain.sum::<f64>() / all.max(f64::MIN_POSITIVE)
    }

    /// These, as the next reply starts from them.
    pub(crate) fn for_the_next_reply(&self) -> Self {
        let mut next = Self::default();
        for (to, from) in (next.seen.iter_mut().flatten()).zip(self.seen.iter().flatten()) {
            to.right = from.right * Self::CARRIED;
            to.judged = from.judged * Self::CARRIED;
            to.made += from.made * Self::CARRIED;
        }
        next
    }
}

/// For a reply's closing line: of each class of sureness, right of judged, the first guesses
/// and then the later ones.
impl std::fmt::Display for HowOften {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (place, classes) in ["first", "later"].iter().zip(&self.seen) {
            write!(f, "{place}[")?;
            for seen in classes {
                write!(f, " {:.0}/{:.0}", seen.right, seen.judged)?;
            }
            write!(f, " ]")?;
        }
        Ok(())
    }
}

/// One round's guesses, judged when the words at their places are known.
#[derive(Debug, Default)]
pub(crate) struct Made {
    /// Where the word before the first guess stands, and each guess with how sure it was.
    last: Option<(usize, Vec<(u32, f32)>)>,
}

impl Made {
    /// The guesses made after the word at `at`, whether they are checked or not.
    pub(crate) fn note(&mut self, at: usize, guesses: Vec<(u32, f32)>, learned: &mut HowOften) {
        for (place, &(_, sure)) in guesses.iter().enumerate() {
            learned.made(place, sure);
        }
        if guesses.len() == 1 {
            learned.no_later_guess();
        }
        self.last = Some((at, guesses));
    }

    /// The reply's words from `from` on are `words`: every guess whose place is among them
    /// teaches `learned`, up to the first that was wrong, since those after it read it.
    pub(crate) fn judge(
        &mut self,
        from: usize,
        words: impl Iterator<Item = u32>,
        learned: &mut HowOften,
    ) {
        let Some((at, guesses)) = self.last.take() else {
            return;
        };
        let Some(first) = (at + 1).checked_sub(from) else {
            return;
        };
        for ((place, &(guess, sure)), word) in guesses.iter().enumerate().zip(words.skip(first)) {
            learned.judged(place, sure, guess == word);
            if guess != word {
                break;
            }
        }
    }
}

/// What guesses are worth in the round at hand: the costs as they are now, and how often a
/// guess is right.
#[derive(Debug, Clone)]
pub(crate) struct Worth {
    /// A round that checks `i` guesses, the head's time left out, in milliseconds: `[0]` is a
    /// plain step.
    pub(crate) check_ms: Vec<f64>,
    /// One guess, in milliseconds.
    pub(crate) guess_ms: f64,
    /// The pace the reply is written at, in words a millisecond.
    pub(crate) pace: f64,
    pub(crate) learned: HowOften,
}

impl Worth {
    /// What the row of guess `place` adds to the check, in words at the reply's pace. A wider
    /// check timed faster than a narrower one costs nothing more.
    fn row(&self, place: usize) -> f64 {
        match (self.check_ms.get(place), self.check_ms.get(place + 1)) {
            (Some(without), Some(with)) => (with - without).max(0.0) * self.pace,
            _ => f64::INFINITY,
        }
    }

    /// The chance that every one of `sure`'s guesses is right.
    fn reach(&self, sure: &[f32]) -> f64 {
        let chances = sure.iter().enumerate();
        chances.map(|(i, &s)| self.learned.chance(i, s)).product()
    }

    /// Is one more guess worth the head's time, after guesses this `sure`?
    pub(crate) fn another(&self, sure: &[f32]) -> bool {
        let place = sure.len();
        let hoped = (self.learned).hoped(place, self.reach(sure), self.row(place));
        hoped > self.guess_ms * self.pace
    }

    /// How many of the guesses made, this `sure` each, are worth checking: none, or the run
    /// that gains the most over a plain step.
    pub(crate) fn how_many(&self, sure: &[f32]) -> usize {
        let (mut best, mut most) = (0, 0.0);
        let (mut reach, mut gain) = (1.0, 0.0);
        for (place, &s) in sure.iter().enumerate() {
            reach *= self.learned.chance(place, s);
            gain += reach - self.row(place);
            if gain > most {
                (best, most) = (place + 1, gain);
            }
        }
        best
    }
}

/// How often a block drafter's guesses were right, by the share of the likelihood the drafter
/// gave them: what its tree is grown by. The share keeps its say between two guesses of one
/// class, so a word it put first is still tried before the one it put second.
#[derive(Debug, Clone, Default)]
pub(crate) struct TreeChances {
    /// Of each place in the block and share: guesses right, and how many the shares promised.
    seen: [[Promised; SHARES.len() + 1]; 3],
}

#[derive(Debug, Clone, Copy, Default)]
struct Promised {
    right: f64,
    promised: f64,
}

/// Where one class of shares ends and the next begins.
const SHARES: [f32; 6] = [0.03, 0.1, 0.3, 0.6, 0.85, 0.97];

impl TreeChances {
    /// The drafter's word for itself counts as this many right guesses.
    const ITS_WORD: f64 = 3.0;
    /// What a guess leaves of those before it.
    const KEEP: f64 = 0.99;

    /// The first guess, which follows a known word, the next few, and the far end of a block.
    fn class(depth: usize, share: f32) -> (usize, usize) {
        let place = match depth {
            0 => 0,
            1..=4 => 1,
            _ => 2,
        };
        (place, SHARES.iter().filter(|&&edge| share >= edge).count())
    }

    /// The chance that a guess `depth` words after the first is right, where those before it are.
    pub(crate) fn chance(&self, depth: usize, share: f32) -> f64 {
        let (place, class) = Self::class(depth, share);
        let seen = self.seen[place][class];
        let held = (Self::ITS_WORD + seen.right) / (Self::ITS_WORD + seen.promised);
        (f64::from(share) * held).clamp(0.0, 0.999)
    }

    /// The word at such a guess's place is known, those before it having been right.
    pub(crate) fn judged(&mut self, depth: usize, share: f32, right: bool) {
        let (place, class) = Self::class(depth, share);
        let seen = &mut self.seen[place][class];
        seen.right = seen.right * Self::KEEP + f64::from(u8::from(right));
        seen.promised = seen.promised * Self::KEEP + f64::from(share);
    }

    /// These, as the next reply starts from them: half their weight.
    pub(crate) fn for_the_next_reply(&self) -> Self {
        let mut next = self.clone();
        for seen in next.seen.iter_mut().flatten() {
            seen.right *= 0.5;
            seen.promised *= 0.5;
        }
        next
    }
}

/// For a reply's closing line: of each class of shares, guesses right of those promised.
impl std::fmt::Display for TreeChances {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (place, classes) in ["first", "next", "far"].iter().zip(&self.seen) {
            write!(f, "{place}[")?;
            for seen in classes {
                write!(f, " {:.0}/{:.0}", seen.right, seen.promised)?;
            }
            write!(f, " ]")?;
        }
        Ok(())
    }
}

/// What reading a tree of each size costs beside a plain step, in words at the reply's pace.
#[derive(Debug, Clone, Default)]
pub(crate) struct TreePrice {
    /// Guesses, and the words their rows cost; none while no check has been timed.
    pub(crate) sizes: Vec<(usize, f64)>,
}

impl TreePrice {
    /// How many of a tree's guesses are worth their rows, `chances` being each one's chance of
    /// being kept, the likeliest first. One of the sizes: each is a shape of its own on a card.
    /// The guesses are made by then, so the smallest is checked where none pays.
    pub(crate) fn how_many(&self, chances: &[f64]) -> usize {
        let gain = |&(n, cost): &(usize, f64)| {
            let n = n.min(chances.len());
            (n, chances[..n].iter().sum::<f64>() - cost)
        };
        (self.sizes.iter().map(gain))
            .reduce(|best, size| if size.1 > best.1 { size } else { best })
            .map_or(chances.len(), |(n, _)| n)
    }
}

/// What a reply has written and how long it took, its last few dozen rounds: the pace a row of
/// a check must beat ([`Worth::pace`]). Longer than a guesser's own record
/// (`dsd_controller::Delivered`), which a few lucky rounds lift by a tenth.
#[derive(Debug, Clone, Default)]
pub(crate) struct Pace {
    words: f64,
    ms: f64,
}

impl Pace {
    const KEEP: f64 = 0.97;

    pub(crate) fn round(&mut self, words: usize, ms: f64) {
        if ms.is_finite() && ms > 0.0 {
            self.words = self.words * Self::KEEP + words as f64;
            self.ms = self.ms * Self::KEEP + ms;
        }
    }

    pub(crate) fn per_ms(&self) -> Option<f64> {
        (self.ms > 0.0).then_some(self.words / self.ms)
    }
}

/// `SWARMLLM_HEAD_SURENESS=0`: a guess head's round checks the count its acceptance pays for,
/// whatever it says of each guess — the rule before 2027-01-02, for A/B inside one binary.
pub(crate) fn by_sureness() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_HEAD_SURENESS").as_deref() != Ok("0"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn how_sure_is_the_softmax_share_of_the_best() {
        let scores: Vec<f32> = (0..5000).map(|i| ((i * 37) % 5000) as f32 / 2.0).collect();
        let best = scores.iter().copied().fold(f32::MIN, f32::max);
        let whole: f32 = scores.iter().map(|s| (s - best).exp()).sum();
        assert!((how_sure(&scores, best) - whole.recip()).abs() < 1e-4);
        assert_eq!(how_sure(&[3.0, f32::NEG_INFINITY, -40.0], 3.0), 1.0);
        assert!((how_sure(&[1.0, 1.0], 1.0) - 0.5).abs() < 1e-6);
        let flat = how_sure(&[1.0; 100_000], 1.0);
        assert!(flat > 0.0 && flat < 0.1, "{flat}");
        // Nothing to compare: not sure at all.
        assert_eq!(how_sure(&[f32::NAN], f32::NAN), 0.0);
        assert_eq!(how_sure(&[], f32::NEG_INFINITY), 0.0);
    }

    /// A share the drafter gives too freely is believed less, and its order is kept.
    #[test]
    fn a_trees_chances_follow_what_the_reply_kept() {
        let mut chances = TreeChances::default();
        assert!((chances.chance(0, 0.9) - 0.9).abs() < 1e-6);
        for i in 0..60 {
            chances.judged(0, 0.9, i % 2 == 0);
        }
        let after = chances.chance(0, 0.9);
        assert!((0.48..0.58).contains(&after), "{after}");
        assert!(chances.chance(0, 0.94) > after);
        // Another place in the block, and another share, are their own.
        assert!((chances.chance(2, 0.9) - 0.9).abs() < 1e-6);
        assert!((chances.chance(0, 0.2) - 0.2).abs() < 1e-6);
        // Never more than sure, however many were right.
        for _ in 0..200 {
            chances.judged(0, 0.5, true);
        }
        assert!(chances.chance(0, 0.59) <= 0.999);
    }

    #[test]
    fn a_tree_is_as_large_as_its_rows_pay() {
        let price = TreePrice {
            sizes: vec![(3, 0.2), (7, 0.5), (15, 1.2)],
        };
        // Sure of a long run: all of it. Sure of three words: three.
        assert_eq!(price.how_many(&[0.9; 15]), 15);
        let mut short = vec![0.9, 0.8, 0.7];
        short.extend([0.01; 12]);
        assert_eq!(price.how_many(&short), 3);
        // Fewer guesses than a size: those there are.
        assert_eq!(price.how_many(&[0.9; 5]), 5);
        // Nothing timed yet: every guess, whose check then says what it costs.
        assert_eq!(TreePrice::default().how_many(&[0.1; 15]), 15);
        assert_eq!(price.how_many(&[]), 0);
    }

    /// The 27B's own costs (2027-01-02): a step 26 ms, each row of a check ~5 more.
    fn on_a_card() -> Worth {
        Worth {
            check_ms: vec![26.0, 33.0, 38.0, 43.0, 48.0],
            guess_ms: 1.5,
            pace: 1.0 / 26.0,
            learned: HowOften::default(),
        }
    }

    /// A stretch of prose in which every second guess was wrong: one guess a round for a
    /// while, and a second one again before the reply is over.
    #[test]
    fn the_second_guess_is_tried_again_after_a_stretch_of_misses() {
        let mut worth = on_a_card();
        let mut made = Made::default();
        let round = |worth: &mut Worth, made: &mut Made, at: usize, second_is_right: bool| {
            let mut guesses = vec![(7, 0.95)];
            if worth.another(&[0.95]) {
                guesses.push((8, 0.95));
            }
            let later = guesses.len() > 1;
            made.note(at, guesses, &mut worth.learned);
            let words = [7, if second_is_right { 8 } else { 9 }];
            made.judge(at + 1, words.into_iter(), &mut worth.learned);
            later
        };
        let mut at = 0;
        while round(&mut worth, &mut made, at, false) {
            at += 1;
            assert!(at < 200, "a second guess that is never right is still made");
        }
        let waited = (0..200).position(|i| round(&mut worth, &mut made, at + i, true));
        assert!(waited.is_some(), "never tried again");
        // Now it is right each time, and made more and more.
        let of_late = (200..300).filter(|i| round(&mut worth, &mut made, at + i, true));
        assert!(of_late.count() > 50);
    }

    #[test]
    fn a_guess_is_checked_where_it_will_probably_write_more_than_its_row_costs() {
        let worth = on_a_card();
        assert_eq!(worth.how_many(&[]), 0);
        assert_eq!(worth.how_many(&[0.1, 0.9]), 0, "unsure: a plain step");
        assert_eq!(worth.how_many(&[0.95, 0.95, 0.95, 0.95]), 4);
        assert_eq!(
            worth.how_many(&[0.95, 0.1, 0.99]),
            1,
            "up to the doubtful one"
        );
        // A short loss the run after it makes good.
        assert_eq!(worth.how_many(&[0.26, 0.99, 0.99, 0.99]), 4);
        // A processor's row is nearly a step: only what is as good as certain.
        let on_a_processor = Worth {
            check_ms: vec![100.0, 190.0, 280.0],
            pace: 0.01,
            ..on_a_card()
        };
        assert_eq!(on_a_processor.how_many(&[0.8, 0.8]), 0);
        assert_eq!(on_a_processor.how_many(&[0.97, 0.97]), 2);
        // Never past the widths priced.
        assert_eq!(on_a_processor.how_many(&[1.0; 6]), 2);
        assert!(!on_a_processor.another(&[1.0, 1.0]));
    }

    #[test]
    fn another_guess_is_made_while_it_may_pay_for_the_heads_time() {
        let worth = on_a_card();
        assert!(worth.another(&[]));
        assert!(worth.another(&[0.95]));
        assert!(
            !worth.another(&[0.05]),
            "nothing after a guess that is wrong"
        );
        let slow_head = Worth {
            guess_ms: 20.0,
            ..on_a_card()
        };
        assert!(
            !slow_head.another(&[]),
            "a head slower than what it can win"
        );
    }

    #[test]
    fn a_reply_teaches_how_often_the_head_is_right() {
        let mut learned = HowOften::default();
        let mut made = Made::default();
        let before = learned.chance(0, 0.93);
        // A head that says 0.93 and is always wrong: after the word at 10 it guessed 7, the
        // reply wrote 8 (`words` start at the position before the guess).
        for _ in 0..30 {
            made.note(10, vec![(7, 0.93), (9, 0.93)], &mut learned);
            made.judge(10, [5, 8, 9].into_iter(), &mut learned);
        }
        assert!(learned.chance(0, 0.93) < 0.15 && before > 0.9);
        // The guess after a wrong one is never judged by what came there.
        assert!(learned.chance(1, 0.93) > 0.9);
        // Another class of sureness keeps its own record, and the next reply half of this one's.
        assert!(learned.chance(0, 0.99) > 0.9);
        let next = learned.for_the_next_reply();
        assert!((0.1..0.3).contains(&next.chance(0, 0.93)));
        // Head never sure: nothing to hope for, so it is not asked.
        let mut unsure = on_a_card();
        for _ in 0..200 {
            unsure.learned.made(0, 0.1);
            unsure.learned.judged(0, 0.1, false);
        }
        assert!(!unsure.another(&[]));
        // A round judged from another place than it guessed from teaches nothing.
        made.note(3, vec![(1, 0.5)], &mut learned);
        made.judge(9, [1, 1].into_iter(), &mut learned);
        assert_eq!(learned.seen[0][HowOften::class(0.5)].judged, 0.0);
    }
}
