//! The room each computer has STATED for models lately (FUTURE_WORK #550).
//!
//! Coverage's carrying (#231) counts a holder at its advertised CEILING — what
//! it could ever give one model. A computer whose owner's programs hold its
//! memory states far less: `6871fc97` (2026-12-10 →) stated a model budget of
//! 0 MB in 44 of 45 plans this node logged, yet held the only servable copies
//! of Qwen3.8-27B's layers 45-63 and most of Qwen3.6 35B-A3B, and its ceiling
//! counted 12 layers of the 35B — so carrying saw both models carried, elected
//! nobody, and both answered 503 on every ask (#427's tier run, 2026-12-15).
//!
//! What this keeps: per computer, through runs of [`STOOD_FOR`], the LEAST
//! room it stated in each, over the last [`WINDOW`] — so one free minute in a
//! busy day does not re-count a computer for hours, a figure that moves by a
//! few MB every round (a processor's budget is a live reading) still stands,
//! and one that swings within each half hour counts at its low. The room that
//! STOOD is the most of them, the run under way included (its least so far).
//!
//! A computer reckons its OWN this way, every health round, and publishes it
//! (`NodeCapability::ram_room_stood_mb`): carrying elects a carrier from every
//! holder's count, so every computer must read the same one — built by each
//! from what it happened to hear, a computer up for hours and one just started
//! counted a holder differently and elected different carriers, or none
//! (review, 2026-12-15). A peer's notes here answer only for a build that
//! publishes no figure. A computer that states no budget (an older build, or
//! one whose models run on a card) has no record and is counted at its
//! ceiling, as before.
//!
//! Prior art: HDFS counts only the replicas on DataNodes that can serve a block
//! (a decommissioning node's do not count) when it decides a block is
//! under-replicated; Kubernetes' scheduler places by what a node can allocate
//! NOW (`allocatable` less requests), never by its capacity alone.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use dashmap::DashMap;

use crate::types::{NodeCapability, NodeId};

/// How far back a stated room still counts.
pub(crate) const WINDOW: Duration = Duration::from_secs(6 * 3600);

/// How long a run lasts: the least room stated through one counts after it.
pub(crate) const STOOD_FOR: Duration = Duration::from_secs(30 * 60);

/// Computers kept; past it the one heard from longest ago is forgotten.
const MOST_COMPUTERS: usize = 4096;

#[derive(Debug, Clone)]
struct Record {
    /// The run under way: when it began, and the least room stated in it.
    run_since: Instant,
    run_least_mb: u64,
    /// Runs of at least [`STOOD_FOR`] that ended within [`WINDOW`]: the least
    /// room stated through each and when it ended, oldest first — at most one
    /// per [`STOOD_FOR`] of the window.
    past: VecDeque<(u64, Instant)>,
}

/// Per-computer stated room. Written only by [`StatedRoom::note`] (through
/// `SharedState::note_stated_room`), read only by [`StatedRoom::room_stood_mb`]
/// (the health monitor's own capability; coverage's carrying for a build that
/// publishes no figure).
#[derive(Default)]
pub struct StatedRoom {
    records: DashMap<NodeId, Record>,
}

/// The room a capability states for models, MB: its model budget plus what
/// EVERY idle worker would give back — what any one model could have, its own
/// idle worker freed too (`given_way_for` an id no model has). `None` where it
/// states no budget.
pub(crate) fn stated_room_mb(cap: &NodeCapability) -> Option<u64> {
    let budget = cap.ram_model_budget_mb?;
    Some(budget.saturating_add(cap.given_way_for("").machine_mb))
}

impl StatedRoom {
    /// `node` states `room_mb` (or no budget at all) at `now`.
    pub(crate) fn note(&self, node: &NodeId, room_mb: Option<u64>, now: Instant) {
        let Some(room_mb) = room_mb else {
            self.records.remove(node);
            return;
        };
        if let Some(mut record) = self.records.get_mut(node) {
            if now.saturating_duration_since(record.run_since) >= STOOD_FOR {
                let least = record.run_least_mb;
                record.past.push_back((least, now));
                record.run_since = now;
                record.run_least_mb = room_mb;
            } else {
                record.run_least_mb = record.run_least_mb.min(room_mb);
            }
            while record
                .past
                .front()
                .is_some_and(|&(_, until)| now.saturating_duration_since(until) > WINDOW)
            {
                record.past.pop_front();
            }
            return;
        }
        if self.records.len() >= MOST_COMPUTERS {
            let oldest = self
                .records
                .iter()
                .min_by_key(|r| r.value().run_since)
                .map(|r| r.key().clone());
            if let Some(oldest) = oldest {
                self.records.remove(&oldest);
            }
        }
        self.records.insert(
            node.clone(),
            Record {
                run_since: now,
                run_least_mb: room_mb,
                past: VecDeque::new(),
            },
        );
    }

    /// The most room that has STOOD for `node` lately, MB: the most of the
    /// least it stated through each run of [`STOOD_FOR`] that ended within
    /// [`WINDOW`] of `now`; with no such run (a computer just heard of), the
    /// least of the run under way. Never the figure stated last on its own, and
    /// never a run under way beside a finished one: the run that has just begun
    /// starts at whatever was stated at its start, so a figure swinging within
    /// each half hour would read high there for a moment every half hour.
    /// Room that has grown counts once a run of it has ended — at the source,
    /// noted every health round, half an hour after it grew.
    /// `None`: no record — it states no budget, or has not been heard.
    pub(crate) fn room_stood_mb(&self, node: &NodeId, now: Instant) -> Option<u64> {
        let record = self.records.get(node)?;
        let past = record
            .past
            .iter()
            .filter(|&&(_, until)| now.saturating_duration_since(until) <= WINDOW)
            .map(|&(mb, _)| mb)
            .max();
        Some(past.unwrap_or(record.run_least_mb))
    }
}

impl super::SharedState {
    /// `node`'s capability was installed (a peer's, by the dispatcher's
    /// capability arms) or built (this node's own, by the health monitor's
    /// round): note the room it states. The ONE writer of `models.stated_room`.
    pub fn note_stated_room(&self, node: &NodeId, cap: &NodeCapability) {
        self.models
            .stated_room
            .note(node, stated_room_mb(cap), Instant::now());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIN: Duration = Duration::from_secs(60);

    fn node(b: u8) -> NodeId {
        NodeId([b; 32])
    }

    /// A computer that states no budget has no record: counted at its
    /// ceiling, as every computer was before.
    #[test]
    fn a_computer_stating_no_budget_has_no_record() {
        let rooms = StatedRoom::default();
        let t0 = Instant::now();
        assert_eq!(rooms.room_stood_mb(&node(1), t0), None);
        rooms.note(&node(1), Some(4000), t0);
        rooms.note(&node(1), None, t0 + MIN);
        assert_eq!(rooms.room_stood_mb(&node(1), t0 + MIN), None);
    }

    /// Room counts once it has stood: a computer just heard of counts at the
    /// low of its run under way; room that has grown counts once a run of it
    /// has ended, the runs before it counting until then.
    #[test]
    fn room_counts_once_it_has_stood() {
        let rooms = StatedRoom::default();
        let t0 = Instant::now();
        rooms.note(&node(1), Some(0), t0);
        assert_eq!(rooms.room_stood_mb(&node(1), t0), Some(0));
        rooms.note(&node(1), Some(9000), t0 + MIN);
        assert_eq!(rooms.room_stood_mb(&node(1), t0 + MIN), Some(0));
        rooms.note(&node(1), Some(9000), t0 + 31 * MIN);
        assert_eq!(rooms.room_stood_mb(&node(1), t0 + 31 * MIN), Some(0));
        rooms.note(&node(1), Some(9000), t0 + 61 * MIN);
        assert_eq!(rooms.room_stood_mb(&node(1), t0 + 61 * MIN), Some(9000));
    }

    /// A figure that swings within every half hour counts at its low, on every
    /// reading — not at whichever end it was last heard at, which would flip a
    /// model between carried and not on every capability it published
    /// (review, 2026-12-15: a processor peer moved 143-4096 MB in a day).
    #[test]
    fn room_that_swings_within_each_half_hour_counts_at_its_low() {
        let rooms = StatedRoom::default();
        let t0 = Instant::now();
        rooms.note(&node(1), Some(4096), t0);
        // Past the first run's end (note 6) the run under way starts high
        // every other half hour; it is not read beside a finished run.
        for i in 1..=24u32 {
            let mb = if i % 2 == 1 { 143 } else { 4096 };
            let at = t0 + 5 * MIN * i;
            rooms.note(&node(1), Some(mb), at);
            assert_eq!(rooms.room_stood_mb(&node(1), at), Some(143), "note {i}");
        }
    }

    /// Room that stood half an hour still counts for six hours after it went;
    /// then it does not.
    #[test]
    fn room_that_stood_counts_for_the_window_then_goes() {
        let rooms = StatedRoom::default();
        let t0 = Instant::now();
        rooms.note(&node(1), Some(9000), t0);
        let gone = t0 + 40 * MIN;
        rooms.note(&node(1), Some(0), gone);
        assert_eq!(
            rooms.room_stood_mb(&node(1), gone + 5 * 60 * MIN),
            Some(9000)
        );
        let after = gone + WINDOW + MIN;
        assert_eq!(rooms.room_stood_mb(&node(1), after), Some(0));
        // And the next note drops it from the record for good.
        rooms.note(&node(1), Some(0), after);
        let record = rooms.records.get(&node(1)).unwrap();
        assert!(record.past.iter().all(|&(mb, _)| mb == 0));
    }

    /// A blip does not count once it is replaced: twenty free minutes in a
    /// busy day leave the computer at no room — 6871fc97's one nonzero figure
    /// in 45 must not re-count it for six hours.
    #[test]
    fn a_short_blip_of_room_does_not_count_after_it() {
        let rooms = StatedRoom::default();
        let t0 = Instant::now();
        rooms.note(&node(1), Some(0), t0);
        rooms.note(&node(1), Some(9000), t0 + 2 * 60 * MIN);
        let blip_ends = t0 + 2 * 60 * MIN + 20 * MIN;
        rooms.note(&node(1), Some(0), blip_ends);
        assert_eq!(rooms.room_stood_mb(&node(1), blip_ends + MIN), Some(0));
    }

    /// Room that moves by a few MB every round still stands: the run counts
    /// the least of it. Read as "replaced" at each change, a processor's live
    /// budget never stood at all.
    #[test]
    fn room_that_moves_a_little_every_round_still_stands() {
        let rooms = StatedRoom::default();
        let t0 = Instant::now();
        for (i, mb) in [9000, 9100, 8900, 9050, 9000, 8950, 9020, 9010, 8990]
            .into_iter()
            .enumerate()
        {
            rooms.note(&node(1), Some(mb), t0 + 5 * MIN * i as u32);
        }
        let busy = t0 + 45 * MIN;
        rooms.note(&node(1), Some(0), busy);
        assert_eq!(rooms.room_stood_mb(&node(1), busy + MIN), Some(8900));
    }

    /// The same figure stated again is not a change: its time keeps standing.
    #[test]
    fn the_same_room_stated_again_keeps_standing() {
        let rooms = StatedRoom::default();
        let t0 = Instant::now();
        rooms.note(&node(1), Some(9000), t0);
        rooms.note(&node(1), Some(9000), t0 + 20 * MIN);
        rooms.note(&node(1), Some(0), t0 + 35 * MIN);
        assert_eq!(rooms.room_stood_mb(&node(1), t0 + 36 * MIN), Some(9000));
    }
}
