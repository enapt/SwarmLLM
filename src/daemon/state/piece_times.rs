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
//! worker pays the copy twice, which shows once it has been tried. A time not
//! seen for [`KEPT_FOR`] is forgotten, so the usual lengths are tried again: a
//! card that has since found room for its layers is not cut long for ever.
//!
//! **The fastest of the last few counts, not their mean.** That clock also runs
//! while a piece waits behind somebody else's work there, and a wait only ever
//! adds: one short piece that stood 1.5 s behind another chat made short pieces
//! look dearer than long ones, and prompts were read whole for half an hour, a
//! pass read whole timing no piece that could have said otherwise. For the same
//! reason times in which a longer piece was clearly the quicker say nothing
//! ([`QUICKER`]). (BBR's round trip is the smallest seen lately, for this
//! reason.)

use std::time::{Duration, Instant};

/// How long a time counts for.
const KEPT_FOR: Duration = Duration::from_secs(30 * 60);

/// The least ratio between the longest and the shortest length that says
/// anything about what a piece costs beside its positions.
const LEVERAGE: f32 = 1.5;

/// How many times of about one length are kept; the fastest answers for it.
const LAST: usize = 4;

/// How many runs of layers are kept for one model on one computer: a chain that
/// starts and finishes here holds two at once, and plans differ.
const RUNS: usize = 4;

/// A longer piece that took less than this share of a shorter one's time was
/// not the lesser work: the shorter one waited.
const QUICKER: f32 = 0.9;

/// One piece: its positions, what it took, and when.
type Piece = (f32, f32, Instant);

/// The last pieces of about one length, oldest first; never empty.
#[derive(Debug, Clone)]
struct Length {
    octave: i32,
    last: Vec<Piece>,
}

impl Length {
    /// The piece that took least a position, as `(positions, ms)`.
    fn fastest(&self) -> (f32, f32) {
        self.last
            .iter()
            .min_by(|a, b| (a.1 / a.0).total_cmp(&(b.1 / b.0)))
            .map_or((0.0, 0.0), |&(positions, ms, _)| (positions, ms))
    }
}

/// One computer's times for the pieces of one model, by the layers they went
/// through, the run used last first.
#[derive(Debug, Clone, Default)]
pub struct PieceTimes {
    runs: Vec<RunTimes>,
}

/// The times of the pieces through one run of layers.
#[derive(Debug, Clone)]
pub struct RunTimes {
    layers: (u32, u32),
    /// By length, an octave each, shortest first.
    lengths: Vec<Length>,
}

impl PieceTimes {
    /// A piece of `positions` through `layers` took `ms`.
    pub fn note(&mut self, layers: (u32, u32), positions: u32, ms: f32, now: Instant) {
        if positions == 0 || !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let mut run = match self.runs.iter().position(|r| r.layers == layers) {
            Some(i) => self.runs.remove(i),
            None => RunTimes {
                layers,
                lengths: Vec::new(),
            },
        };
        run.note(positions as f32, ms, now);
        self.runs.insert(0, run);
        self.runs.truncate(RUNS);
    }

    /// What still counts for `layers` at `now`, where it says what a piece
    /// costs beside its positions; `None` until two lengths differ enough, and
    /// while the times contradict each other.
    pub fn telling(&self, layers: (u32, u32), now: Instant) -> Option<RunTimes> {
        let mut current = self.runs.iter().find(|r| r.layers == layers)?.clone();
        current.forget_old(now);
        current.ms_a_position().is_some().then_some(current)
    }
}

impl RunTimes {
    fn note(&mut self, positions: f32, ms: f32, now: Instant) {
        self.forget_old(now);
        let octave = positions.log2().round() as i32;
        let piece = (positions, ms, now);
        match self.lengths.iter_mut().find(|l| l.octave == octave) {
            Some(l) => {
                if l.last.len() >= LAST {
                    l.last.remove(0);
                }
                l.last.push(piece);
            }
            None => {
                self.lengths.push(Length {
                    octave,
                    last: vec![piece],
                });
                self.lengths.sort_by_key(|l| l.octave);
            }
        }
    }

    fn forget_old(&mut self, now: Instant) {
        self.lengths.retain_mut(|l| {
            l.last
                .retain(|&(_, _, at)| now.saturating_duration_since(at) <= KEPT_FOR);
            !l.last.is_empty()
        });
    }

    /// Each length's fastest piece, `(positions, ms)`, shortest first.
    fn known(&self) -> Vec<(f32, f32)> {
        self.lengths.iter().map(Length::fastest).collect()
    }

    /// What a position adds, by least squares over the lengths known; `None`
    /// where they are too alike to say, or a longer one was the quicker.
    fn ms_a_position(&self) -> Option<f32> {
        let known = self.known();
        let (first, last) = (known.first()?, known.last()?);
        if last.0 < LEVERAGE * first.0 || known.windows(2).any(|w| w[1].1 < QUICKER * w[0].1) {
            return None;
        }
        let n = known.len() as f32;
        let x = known.iter().map(|k| k.0).sum::<f32>() / n;
        let y = known.iter().map(|k| k.1).sum::<f32>() / n;
        let (over, under) = known.iter().fold((0.0, 0.0), |(o, u), &(positions, ms)| {
            let dx = positions - x;
            (o + dx * (ms - y), u + dx * dx)
        });
        Some((over / under).max(0.0))
    }

    /// What a piece of `positions` is expected to take: between two lengths
    /// known, the line between them; past either end, the nearest one and what
    /// a position adds. `None` where [`PieceTimes::telling`] says nothing.
    pub fn ms_for(&self, positions: u32) -> Option<f32> {
        let a_position = self.ms_a_position()?;
        let known = self.known();
        let n = positions as f32;
        let (near, slope) = match known.iter().position(|k| k.0 >= n) {
            Some(0) => (known[0], a_position),
            Some(i) => {
                let (a, b) = (known[i - 1], known[i]);
                (a, (b.1 - a.1) / (b.0 - a.0).max(1.0))
            }
            None => (*known.last()?, a_position),
        };
        Some((near.1 + slope * (n - near.0)).max(0.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAYERS: (u32, u32) = (4, 30);

    fn noted(pieces: &[(u32, f32)], now: Instant) -> PieceTimes {
        let mut t = PieceTimes::default();
        for &(positions, ms) in pieces {
            t.note(LAYERS, positions, ms, now);
        }
        t
    }

    /// What a piece of `positions` is expected to take after `pieces`.
    fn expected(pieces: &[(u32, f32)], positions: u32, now: Instant) -> Option<f32> {
        noted(pieces, now).telling(LAYERS, now)?.ms_for(positions)
    }

    /// Australia's 12 GB card, 2026-12-29: ~500 ms a piece whatever its length.
    #[test]
    fn a_copy_paid_once_a_piece_shows_in_the_lengths_measured() {
        let now = Instant::now();
        let t = noted(
            &[(512, 750.0), (512, 740.0), (150, 575.0), (365, 755.0)],
            now,
        )
        .telling(LAYERS, now)
        .expect("two lengths are known");
        let half = t.ms_for(1_641).unwrap();
        let whole = t.ms_for(3_282).unwrap();
        assert!((1_100.0..1_900.0).contains(&half), "{half}");
        assert!(whole < 2.0 * half, "the copy is paid once: {whole} {half}");
        // Between two lengths, between their times.
        let between = t.ms_for(300).unwrap();
        assert!((575.0..755.0).contains(&between), "{between}");
        // A card that holds its layers: nearly nothing beside the positions.
        let long = expected(&[(256, 128.0), (512, 252.0), (100, 52.0)], 1_024, now).unwrap();
        assert!((480.0..530.0).contains(&long), "{long}");
    }

    /// One length says nothing of what a piece costs beside its positions, nor
    /// do two nearly alike; a time is forgotten after a while.
    #[test]
    fn nothing_is_said_from_one_length_or_from_long_ago() {
        let now = Instant::now();
        assert_eq!(expected(&[], 512, now), None);
        assert_eq!(expected(&[(512, 750.0)], 1_024, now), None);
        assert_eq!(expected(&[(360, 700.0), (365, 710.0)], 512, now), None);
        let mut t = noted(&[(128, 560.0), (512, 750.0)], now);
        assert!(t.telling(LAYERS, now).is_some());
        let later = now + KEPT_FOR + Duration::from_secs(1);
        assert!(
            t.telling(LAYERS, later).is_none(),
            "tried again after a while"
        );
        t.note(LAYERS, 2_048, 1_600.0, later);
        assert_eq!(t.runs[0].lengths.len(), 1);
        t.note(LAYERS, 0, 900.0, later);
        t.note(LAYERS, 128, f32::NAN, later);
        assert_eq!(t.runs[0].lengths.len(), 1);
    }

    /// Each run of layers keeps its own times: a chain that starts and finishes
    /// on one computer has two there, noted in turn, and neither was ever
    /// known while one record served both.
    #[test]
    fn two_runs_of_layers_on_one_computer_are_both_known() {
        let now = Instant::now();
        let mut t = PieceTimes::default();
        let (first, last) = ((0, 4), (27, 32));
        for (positions, ms) in [(256, 100.0), (512, 180.0), (512, 185.0)] {
            t.note(first, positions, ms, now);
            t.note(last, positions, 3.0 * ms, now);
        }
        let of = |layers| t.telling(layers, now).unwrap().ms_for(512).unwrap();
        assert_eq!((of(first), of(last)), (180.0, 540.0));
        assert!(t.telling((0, 5), now).is_none(), "other layers, other work");
        // A few runs, the latest: plans come and go.
        for end in 40..40 + RUNS as u32 {
            t.note((30, end), 512, 100.0, now);
        }
        assert_eq!(t.runs.len(), RUNS);
        assert!(t.telling(first, now).is_none());
    }

    /// A length longer than one forward of that computer pays the copy twice:
    /// once tried, its own time answers for it, not the line from below.
    #[test]
    fn a_length_that_was_tried_answers_for_itself() {
        let now = Instant::now();
        let mut t = noted(&[(128, 560.0), (512, 750.0)], now);
        let long = |t: &PieceTimes| t.telling(LAYERS, now).unwrap().ms_for(2_048).unwrap();
        assert!(long(&t) < 1_600.0);
        t.note(LAYERS, 2_048, 2_100.0, now);
        assert_eq!(long(&t), 2_100.0);
        t.note(LAYERS, 2_048, 1_900.0, now);
        assert_eq!(long(&t), 1_900.0);
        // Slower for good, say since its card lost room: the last few say so.
        for _ in 0..LAST {
            t.note(LAYERS, 2_048, 3_000.0, now);
        }
        assert_eq!(long(&t), 3_000.0);
    }

    /// A piece that stood behind another chat there is not what its length
    /// costs. Alone of its length it says nothing at all; beside one that did
    /// not wait it is passed over.
    #[test]
    fn a_piece_that_waited_behind_other_work_does_not_make_short_pieces_dear() {
        let now = Instant::now();
        // 1,100 positions as 128, 256, 512 and 204; the 256 waited 1.4 s.
        let waited = [(256, 1_500.0), (512, 250.0)];
        assert_eq!(expected(&waited, 1_100, now), None);
        let whole = expected(&[waited[0], waited[1], (204, 110.0)], 1_100, now).unwrap();
        assert!((480.0..620.0).contains(&whole), "{whole}");
        // Two alike to a tenth do not contradict: a heavy copy hides the rest.
        assert!(expected(&[(256, 760.0), (512, 750.0)], 1_100, now).is_some());
    }
}
