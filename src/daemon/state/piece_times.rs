//! What a prompt piece of each length took one computer (2026-12-30, #820).
//!
//! A prompt read by several computers at once is cut into pieces
//! (`pipeline::prompt_chunks`), and a computer that keeps some of its layers in
//! the machine's memory pays the copy of their weights to its card once a
//! FORWARD, however short. Gemma 4 26B's last 26 layers on a 12 GB card in
//! Australia took 750 ms for 512 positions and 550-575 for 150: ~500 ms of each
//! piece was the copy, and a question of 3,282 tokens paid it seven times. Its
//! worker reads up to 4,096 positions a forward for this very reason
//! (`prefill_pacer::PromptReader::CardCopyingWeights`); pieces of 512 had taken
//! that away.
//!
//! So the coordinator remembers what each length took, on the computer's own
//! clock, and the cut is chosen by it (`prompt_chunks::cut_by`). A figure per
//! LENGTH, not one line through all: a piece longer than one forward of that
//! worker pays the copy twice, which shows once it has been tried. A length not
//! seen for [`KEPT_FOR`] is forgotten, so the usual lengths are tried again: a
//! card that has since found room for its layers is not cut long for ever.

use std::time::{Duration, Instant};

/// How long a length's time counts for.
const KEPT_FOR: Duration = Duration::from_secs(30 * 60);

/// The least ratio between the longest and the shortest length that says
/// anything about what a piece costs beside its positions.
const LEVERAGE: f32 = 1.5;

/// The mean of the pieces of about one length.
#[derive(Debug, Clone, Copy)]
struct Length {
    octave: i32,
    positions: f32,
    ms: f32,
    at: Instant,
}

/// One computer's times for the pieces of one model's layers `layers`.
#[derive(Debug, Clone, Default)]
pub struct PieceTimes {
    layers: (u32, u32),
    /// By length, an octave each, shortest first.
    lengths: Vec<Length>,
}

impl PieceTimes {
    /// A piece of `positions` took `ms`. Other layers than last time are other
    /// work: what was known goes.
    pub fn note(&mut self, layers: (u32, u32), positions: u32, ms: f32, now: Instant) {
        if positions == 0 || !ms.is_finite() || ms <= 0.0 {
            return;
        }
        if self.layers != layers {
            self.layers = layers;
            self.lengths.clear();
        }
        self.forget_old(now);
        let positions = positions as f32;
        let octave = positions.log2().round() as i32;
        match self.lengths.iter_mut().find(|l| l.octave == octave) {
            // Both halves move, so the mean stays on the line between them.
            Some(l) => {
                l.positions = (l.positions + positions) / 2.0;
                l.ms = (l.ms + ms) / 2.0;
                l.at = now;
            }
            None => {
                self.lengths.push(Length {
                    octave,
                    positions,
                    ms,
                    at: now,
                });
                self.lengths.sort_by_key(|l| l.octave);
            }
        }
    }

    fn forget_old(&mut self, now: Instant) {
        self.lengths
            .retain(|l| now.saturating_duration_since(l.at) <= KEPT_FOR);
    }

    /// What still counts for `layers` at `now`, where it says what a piece
    /// costs beside its positions; `None` until two lengths differ enough.
    pub fn telling(&self, layers: (u32, u32), now: Instant) -> Option<Self> {
        let mut current = self.clone();
        current.forget_old(now);
        (current.layers == layers && current.ms_a_position().is_some()).then_some(current)
    }

    /// What a position adds, by least squares over the lengths known; `None`
    /// where they are too alike to say.
    fn ms_a_position(&self) -> Option<f32> {
        let (first, last) = (self.lengths.first()?, self.lengths.last()?);
        if last.positions < LEVERAGE * first.positions {
            return None;
        }
        let n = self.lengths.len() as f32;
        let mean = |of: fn(&Length) -> f32| self.lengths.iter().map(of).sum::<f32>() / n;
        let (x, y) = (mean(|l| l.positions), mean(|l| l.ms));
        let (over, under) = self.lengths.iter().fold((0.0, 0.0), |(o, u), l| {
            let dx = l.positions - x;
            (o + dx * (l.ms - y), u + dx * dx)
        });
        Some((over / under).max(0.0))
    }

    /// What a piece of `positions` is expected to take: between two lengths
    /// known, the line between them; past either end, the nearest one and what
    /// a position adds. `None` where [`Self::telling`] says nothing.
    pub fn ms_for(&self, positions: u32) -> Option<f32> {
        let a_position = self.ms_a_position()?;
        let n = positions as f32;
        let above = self.lengths.iter().position(|l| l.positions >= n);
        let (near, slope) = match above {
            Some(0) => (self.lengths[0], a_position),
            Some(i) => {
                let (a, b) = (self.lengths[i - 1], self.lengths[i]);
                let run = (b.positions - a.positions).max(1.0);
                (a, (b.ms - a.ms) / run)
            }
            None => (*self.lengths.last()?, a_position),
        };
        Some((near.ms + slope * (n - near.positions)).max(0.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAYERS: (u32, u32) = (4, 30);

    fn known(pieces: &[(u32, f32)], now: Instant) -> PieceTimes {
        let mut t = PieceTimes::default();
        for &(positions, ms) in pieces {
            t.note(LAYERS, positions, ms, now);
        }
        t
    }

    /// Australia's 12 GB card, 2026-12-29: ~500 ms a piece whatever its length.
    #[test]
    fn a_copy_paid_once_a_piece_shows_in_the_lengths_measured() {
        let now = Instant::now();
        let t = known(
            &[(512, 750.0), (512, 740.0), (150, 575.0), (365, 755.0)],
            now,
        );
        let half = t.ms_for(1_641).expect("two lengths are known");
        let whole = t.ms_for(3_282).unwrap();
        assert!((1_100.0..1_900.0).contains(&half), "{half}");
        assert!(whole < 2.0 * half, "the copy is paid once: {whole} {half}");
        // Between two lengths, between their times.
        let between = t.ms_for(300).unwrap();
        assert!((575.0..755.0).contains(&between), "{between}");
        // A card that holds its layers: nearly nothing beside the positions.
        let card = known(&[(256, 128.0), (512, 252.0), (100, 52.0)], now);
        let long = card.ms_for(1_024).unwrap();
        assert!((480.0..530.0).contains(&long), "{long}");
    }

    /// One length says nothing of what a piece costs beside its positions, nor
    /// do two nearly alike; other layers are other work, and a time is
    /// forgotten after a while.
    #[test]
    fn nothing_is_said_from_one_length_for_other_layers_or_from_long_ago() {
        let now = Instant::now();
        assert_eq!(known(&[], now).ms_for(512), None);
        assert_eq!(known(&[(512, 750.0)], now).ms_for(1_024), None);
        assert_eq!(known(&[(360, 700.0), (365, 710.0)], now).ms_for(512), None);
        let mut t = known(&[(128, 560.0), (512, 750.0)], now);
        assert!(t.telling(LAYERS, now).is_some());
        assert!(t.telling((0, 30), now).is_none());
        let later = now + KEPT_FOR + Duration::from_secs(1);
        assert!(
            t.telling(LAYERS, later).is_none(),
            "tried again after a while"
        );
        t.note(LAYERS, 2_048, 1_600.0, later);
        assert_eq!(t.lengths.len(), 1);
        let mut t = known(&[(128, 560.0), (512, 750.0)], now);
        t.note((0, 30), 512, 900.0, now);
        assert!(t.telling((0, 30), now).is_none(), "what was known is gone");
        t.note((0, 30), 0, 900.0, now);
        t.note((0, 30), 128, f32::NAN, now);
        assert_eq!(t.lengths.len(), 1);
    }

    /// A length longer than one forward of that computer pays the copy twice:
    /// once tried, its own time answers for it, not the line from below.
    #[test]
    fn a_length_that_was_tried_answers_for_itself() {
        let now = Instant::now();
        let mut t = known(&[(128, 560.0), (512, 750.0)], now);
        assert!(t.ms_for(2_048).unwrap() < 1_600.0);
        t.note(LAYERS, 2_048, 2_100.0, now);
        assert_eq!(t.ms_for(2_048), Some(2_100.0));
        t.note(LAYERS, 2_048, 1_900.0, now);
        assert_eq!(t.ms_for(2_048), Some(2_000.0));
    }
}
