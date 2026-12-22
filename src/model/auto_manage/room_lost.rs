//! The room this computer's disk had for models when it last had to give parts
//! back for want of it, over the last day (field read 2026-12-22, FUTURE_WORK
//! #666).
//!
//! The storage limit of a computer whose disk is nearly full follows the FREE
//! disk (`storage_budget`: a tenth is always left free), and the free disk
//! moves with everything else its owner's programs write. Prune gives copies
//! back the moment the disk is short; the download pass fetched again the
//! moment it was not. This laptop's disk swung by a few GB while other programs
//! ran (2026-12-21 21:05-21:47Z), and parts 36 and 37 of a Qwen3.6 35B were
//! each given back three times and fetched back twice within 45 minutes; over
//! 25 hours it fetched 30 parts of that model and gave 20 back, ~15 GB over
//! other people's home uplinks, whose split replies queue behind uploads
//! (#642). `prune::FETCH_HEADROOM`'s two points of what is HELD (~1.3 GB here)
//! is no measure of what other programs do, and the ceiling's path
//! (`copies_past_the_ceiling`) outranks every keep rule the fetch asks about.
//!
//! So a give-back the disk forced leaves a mark: the room the disk had for
//! models then (what is held plus what is free, less the reserve — a figure
//! this node's own fetches and deletes do not move). For [`HOLD_SECS`] a fetch
//! is planned into the LEAST room so marked; prune acts on the disk as it is.
//!
//! Prior art: Kubernetes' Horizontal Pod Autoscaler acts on the most
//! conservative figure of a window (`stabilizationWindowSeconds`, KEP-853) —
//! `target_hold` is that rule for the replica target, this is its mirror for
//! the room. The kubelet holds a disk-pressure condition after it clears
//! (`eviction-pressure-transition-period`) against "node condition
//! oscillation". A CI fleet's npm cache emptied itself 248 times in ten days
//! around a 100 GiB free-space reserve (vitalyiegorov/tart-runner-fleet#561).
//! Not taken: a hold that doubles with each undone fetch (BGP's route-flap
//! damping, RFC 2439) — what flaps is the whole disk's room, so holding one
//! part back only moves the fetch to the next. A mark is left by a give-back,
//! not by every dip: a dip that cost nothing holds nothing back.
//!
//! The day, not an hour: what an owner does with their disk follows the day,
//! as demand does (`target_hold`). Kept across restarts, since every release
//! restarts the node — and never carried to another disk: an owner whose disk
//! ran short moves the data folder to a larger one, and that one has lost
//! nothing.

use std::collections::VecDeque;
use std::sync::Mutex;

use crate::storage::db::Database;

/// How long a give-back the disk forced holds fetches to the room it had.
pub(crate) const HOLD_SECS: i64 = 24 * 3600;

/// The redb tree and key the record lives under — beside `target_hold`'s.
const TREE: &str = "measured_here";
const KEY: &str = "disk_room_lost";

/// The room a disk had for models at a give-back it forced.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct Mark {
    /// Unix seconds.
    at: i64,
    room: u64,
    /// The size of the disk, which tells it from another ([`same_disk`]).
    disk: u64,
}

/// The room the disk had at each give-back it forced, oldest first. Rooms
/// ascend — a mark at or above a later one can never be the least again, so it
/// is dropped when that one is made.
#[derive(Default)]
pub(crate) struct RoomLost {
    marks: Mutex<VecDeque<Mark>>,
}

impl RoomLost {
    /// Parts were given back at `now` because the disk of `disk` bytes had
    /// room for only `room` bytes of models.
    pub(super) fn note(&self, room: u64, disk: u64, now: i64) {
        let mut marks = self.marks.lock().unwrap_or_else(|e| e.into_inner());
        marks.retain(|mark| mark.holds(disk, now));
        while marks.back().is_some_and(|last| last.room >= room) {
            marks.pop_back();
        }
        marks.push_back(Mark {
            at: now,
            room,
            disk,
        });
    }

    /// The least room the disk of `disk` bytes had at a give-back within
    /// [`HOLD_SECS`] of `now`; `None` where it forced none.
    pub(super) fn least(&self, disk: u64, now: i64) -> Option<u64> {
        self.marks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|mark| mark.holds(disk, now))
            .map(|mark| mark.room)
    }

    /// Take up what an earlier run recorded. A record that cannot be read
    /// holds nothing back, as before this existed.
    pub(super) fn restore(&self, db: &Database) {
        match db.get_json::<VecDeque<Mark>>(TREE, KEY) {
            Ok(Some(record)) => {
                *self.marks.lock().unwrap_or_else(|e| e.into_inner()) = record;
            }
            Ok(None) => {}
            Err(e) => {
                tracing::debug!(error = %e, "Could not read the disk room an earlier run lost — starting afresh")
            }
        }
    }

    /// Write the record — after a [`RoomLost::note`], which is rare.
    pub(super) fn persist(&self, db: &Database) {
        let record = self.marks.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Err(e) = db.put_json(TREE, KEY, &record) {
            tracing::debug!(error = %e, "Could not store the disk room lost — a restart forgets it");
        }
    }
}

impl Mark {
    /// Does it still hold at `now`, on the disk of `disk` bytes? Either way
    /// round in time: a clock set back must not hold a mark past its day.
    fn holds(&self, disk: u64, now: i64) -> bool {
        now.abs_diff(self.at) <= HOLD_SECS.unsigned_abs() && same_disk(self.disk, disk)
    }
}

/// Are two disk sizes, read within a day, one disk's? Within a quarter: a
/// dataset of a pooled filesystem (ZFS) counts what its neighbours leave free
/// as its size, which moves with them. A disk its owner moved to for want of
/// room is larger than that.
fn same_disk(a: u64, b: u64) -> bool {
    a.abs_diff(b) <= a.max(b) / 4
}

/// Whether fetches are held to the room lost. A/B `SWARMLLM_ROOM_LOST_HOLD=0`:
/// into whatever room the disk has now, as before.
pub(super) fn held_to_the_room_lost() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*OFF.get_or_init(|| std::env::var("SWARMLLM_ROOM_LOST_HOLD").is_ok_and(|v| v == "0"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const DISK: u64 = 1_000;

    /// The least room of the day is what holds, and it stops holding a day
    /// after ITS give-back — a later, roomier one still holding then.
    #[test]
    fn the_least_room_of_the_last_day_holds() {
        let lost = RoomLost::default();
        assert_eq!(lost.least(DISK, 0), None, "the disk forced nothing back");
        lost.note(100, DISK, 0);
        lost.note(60, DISK, 3_600);
        lost.note(80, DISK, 7_200);
        assert_eq!(lost.least(DISK, 7_200), Some(60));
        assert_eq!(
            lost.least(DISK, 3_600 + HOLD_SECS),
            Some(60),
            "a day on, still"
        );
        assert_eq!(
            lost.least(DISK, 3_601 + HOLD_SECS),
            Some(80),
            "past its day, the least of what still holds"
        );
        assert_eq!(lost.least(DISK, 7_201 + HOLD_SECS), None);
    }

    /// The record stays as long as its rooms ascend, never a line a give-back.
    #[test]
    fn a_mark_a_later_one_undercuts_is_dropped() {
        let lost = RoomLost::default();
        for (at, room) in [(0, 90), (1, 70), (2, 70), (3, 50), (4, 65)] {
            lost.note(room, DISK, at);
        }
        assert_eq!(
            lost.marks
                .lock()
                .unwrap()
                .iter()
                .map(|mark| (mark.at, mark.room))
                .collect::<Vec<_>>(),
            vec![(3, 50), (4, 65)]
        );
    }

    /// A clock set back a year leaves no mark holding for that year.
    #[test]
    fn a_clock_set_back_does_not_hold_a_mark_for_ever() {
        let lost = RoomLost::default();
        lost.note(60, DISK, 400 * 24 * 3600);
        assert_eq!(lost.least(DISK, 0), None);
    }

    /// Every release restarts the node: the line it learnt survives.
    #[test]
    fn a_restart_keeps_the_room_lost() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(dir.path()).unwrap();
        let first = RoomLost::default();
        first.note(60, DISK, 1_000);
        first.persist(&db);
        let second = RoomLost::default();
        second.restore(&db);
        assert_eq!(second.least(DISK, 2_000), Some(60));
    }

    /// The data folder moved to a larger disk keeps no line of the old one's;
    /// a size that moved a little is still the same disk's.
    #[test]
    fn another_disk_has_lost_nothing() {
        let lost = RoomLost::default();
        lost.note(60, DISK, 0);
        assert_eq!(lost.least(DISK * 2, 1), None);
        assert_eq!(lost.least(DISK / 2, 1), None);
        assert_eq!(lost.least(DISK + DISK / 10, 1), Some(60));
        // One noted there drops the old disk's.
        lost.note(500, DISK * 2, 2);
        assert_eq!(lost.least(DISK * 2, 3), Some(500));
        assert_eq!(lost.least(DISK, 3), None);
    }
}
