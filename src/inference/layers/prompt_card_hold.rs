//! How long a prompt's chunks stay narrow after its work for the
//! processor-held layers went from the card back to the processor (#822).
//!
//! A card/processor split sizes each prompt chunk by the card's room
//! (`SplitModel::prompt_reader`, #138 (1e)). A chunk the card then refuses is
//! computed on the processor, ten times as long, so the next ones are read at
//! `CARD_CHUNK_TOKENS`, which fits where a wide one did not. Until 2026-12-30
//! that held for the rest of the worker's life: a card another program filled
//! for a minute read every later question at half the speed until the model
//! was loaded again — for days on a computer that is left running (gotcha
//! #647: a latch one passing shortage must not set for the process's life).
//!
//! Now it holds for a while, longer each time it happens again: a card that is
//! full for good costs one slow chunk every few hours, one that was full for a
//! moment is read at full width again after ten minutes.
//!
//! Prior art: Envoy's outlier ejection (`base_ejection_time` times the number
//! of ejections, capped), as `daemon::state::peer_outliers` does it here for a
//! peer. HuggingFace Accelerate's `find_executable_batch_size` halves the
//! batch on an out-of-memory error and never tries the wider one again, which
//! is what this replaces; llama.cpp and vLLM fix the width and stop.

use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// The first hold, and the least time without a fallback before a wide chunk
/// is tried again.
const FIRST_HOLD: Duration = Duration::from_secs(10 * 60);
/// The longest hold, and how long after one the count starts over.
const LONGEST_HOLD: Duration = Duration::from_secs(4 * 3600);

/// The fallbacks of this process, for [`Holds::narrow`].
#[derive(Debug, Default)]
struct Holds {
    /// Fallbacks counted: a forward one happened in measured nothing.
    fallbacks: usize,
    /// Holds begun since the last quiet spell.
    begun: u32,
    until: Option<Instant>,
}

impl Holds {
    /// The `n`th hold (1-based).
    fn length(n: u32) -> Duration {
        FIRST_HOLD
            .saturating_mul(1u32 << n.saturating_sub(1).min(16))
            .min(LONGEST_HOLD)
    }

    fn narrow(&self, now: Instant) -> bool {
        self.until.is_some_and(|until| now < until)
    }

    /// Count a fallback. Returns the hold it begins; `None` where one is under
    /// way, which then lasts at least [`FIRST_HOLD`] more: every layer of a
    /// chunk falls back one after the other, and a card that refuses even the
    /// narrow chunk has no room for a wide one.
    fn note(&mut self, now: Instant) -> Option<Duration> {
        self.fallbacks += 1;
        if self.narrow(now) {
            self.until = self.until.max(Some(now + FIRST_HOLD));
            return None;
        }
        if self.until.is_some_and(|ended| now >= ended + LONGEST_HOLD) {
            self.begun = 0;
        }
        self.begun = self.begun.saturating_add(1);
        let length = Self::length(self.begun);
        self.until = Some(now + length);
        Some(length)
    }
}

static HOLDS: Mutex<Holds> = Mutex::new(Holds {
    fallbacks: 0,
    begun: 0,
    until: None,
});

fn holds() -> std::sync::MutexGuard<'static, Holds> {
    HOLDS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A processor-held layer's prompt work went from the card to the processor —
/// out of the card's memory, most likely. The hold it begins in whole minutes,
/// which is the moment worth a line in the log; `None` inside one.
pub(crate) fn note_prompt_card_fallback() -> Option<u64> {
    holds().note(Instant::now()).map(|hold| hold.as_secs() / 60)
}

/// Are a prompt's chunks to stay narrow, because one fell back lately?
pub(crate) fn prompt_card_fell_back_lately() -> bool {
    holds().narrow(Instant::now())
}

/// How many fallbacks this process has counted: a forward it moved in ran
/// partly on the processor, and what it took of the card says nothing.
pub(crate) fn prompt_card_fallbacks() -> usize {
    holds().fallbacks
}

/// End the hold under way, as time would.
#[cfg(test)]
pub(crate) fn end_the_hold() {
    holds().until = None;
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIN: Duration = Duration::from_secs(60);

    /// #822: one chunk the card refused kept every later prompt of that worker
    /// at 512 tokens a forward until the model was loaded again.
    #[test]
    fn a_card_that_was_full_for_a_moment_is_read_wide_again() {
        let t = Instant::now();
        let mut holds = Holds::default();
        assert!(!holds.narrow(t));
        assert_eq!(holds.note(t), Some(FIRST_HOLD));
        // The chunk's other layers, one after the other: the same hold.
        for s in 1..=20 {
            assert_eq!(holds.note(t + Duration::from_secs(s)), None);
        }
        assert_eq!(holds.fallbacks, 21);
        assert!(holds.narrow(t + 10 * MIN));
        assert!(
            !holds.narrow(t + 11 * MIN),
            "ten minutes after the last one"
        );
    }

    #[test]
    fn a_card_that_stays_full_is_tried_ever_more_seldom() {
        let mut now = Instant::now();
        let mut holds = Holds::default();
        let mut minutes = Vec::new();
        for _ in 0..7 {
            let hold = holds.note(now).expect("the hold before had ended");
            minutes.push(hold.as_secs() / 60);
            now += hold;
            assert!(!holds.narrow(now));
        }
        assert_eq!(minutes, [10, 20, 40, 80, 160, 240, 240]);
        // Refused at the narrow width too, near the end of a hold: it goes on.
        assert!(holds.note(now).is_some());
        let late = now + 239 * MIN;
        assert_eq!(holds.note(late), None);
        assert!(holds.narrow(late + 9 * MIN));
        assert!(!holds.narrow(late + 10 * MIN));
        // Hours without one: whatever filled the card has gone.
        let later = late + FIRST_HOLD + LONGEST_HOLD;
        assert_eq!(holds.note(later), Some(FIRST_HOLD));
    }
}
