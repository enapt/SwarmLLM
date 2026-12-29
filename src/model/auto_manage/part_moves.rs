//! The parts this computer's own rules took and gave back, and why — read
//! before the next fetch, and told to the swarm.
//!
//! **A part given back is not fetched straight back.** Every rule that sheds a
//! copy has a fetch rule written to agree with it (`fetch_passes_over`), and
//! each time the two disagreed the same part went round: a part an hour, five
//! times (#533); ~4 GB an hour from HuggingFace (gotcha #797); parts 36 and 37
//! of a 35B three times in 45 minutes, 30 taken and 20 given back in a day
//! (#666). Each was a different pair of rules, found after it had cost
//! somebody's uplink, and a split's replies queue behind those uploads (#642).
//! So the fetch also asks what this computer DID: a part its own rules gave
//! back within the day is passed over, whichever rule it was.
//!
//! What a hold must not do is keep the swarm from a part it lacks. It never
//! covers a part nobody holds, one this computer needs to use the swarm, or a
//! model its owner chose ([`AutoShardManager::gave_back_lately`]); and a part
//! with a reason to be HERE — too few hold it, or a chain or a card's run was
//! planned over it — waits [`ASKED_HOLD_SECS`], doubled for each time it was
//! given back this week, not the day: a plan that changed its mind once is
//! followed the same evening, one that flaps is not.
//!
//! Prior art: Linux keeps a shadow entry for each evicted page, so a page read
//! straight back is known as a refault and not taken for a new one
//! (`mm/workingset.c`); BGP route-flap damping (RFC 2439) doubles the hold of
//! a route with each flap; Kubernetes' autoscaler acts on the most
//! conservative figure of a window (`stabilizationWindowSeconds`), as
//! `room_lost` does for the disk. `room_lost` holds back a disk whose room
//! swings — there the next part would flap instead; this holds back the one
//! part two rules disagree about.
//!
//! **And a peer's churn is read from here** (`NodeCapability::part_moves`): a
//! parts list says what a computer holds, never why that changed.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use swarmllm_types::{PartMove, PartMoveKind};

use super::manager::{AutoShardManager, PruneCandidate, RoomFor, ShardCandidate};
use crate::storage::db::Database;
use crate::types::{ModelId, ShardId};

/// How long a part given back is not fetched again as one more copy.
const HOLD_SECS: i64 = 24 * 3600;
/// How long one with a reason to be here waits after its first give-back of
/// the week; doubled for each further one, up to [`HOLD_SECS`].
const ASKED_HOLD_SECS: i64 = 3 * 3600;
/// How long a move is remembered.
const KEPT_SECS: i64 = 7 * 24 * 3600;
/// The most moves remembered; past it the oldest goes. A week of a busy
/// computer's: this laptop made ~50 a day at its worst (2026-12-21).
const MOST_KEPT: usize = 512;
/// How long a move stays in this node's capability — a day, as a worker's end
/// (`process_pool::WORKER_END_SHOWN_FOR_SECS`).
const SHOWN_FOR_SECS: i64 = 24 * 3600;

/// How often the log names a part that is held back: every pass asks about
/// every such part, and one line an hour shows the rule at work.
const SAID_EVERY: Duration = Duration::from_secs(3600);

/// The redb tree and key the record lives under — beside `room_lost`'s.
const TREE: &str = "measured_here";
const KEY: &str = "part_moves";

/// What this computer's own rules moved over the last week, oldest first.
#[derive(Default)]
pub(crate) struct PartMoves {
    moves: Mutex<VecDeque<PartMove>>,
    /// When a part held back was last reported ([`SAID_EVERY`]).
    said: Mutex<Option<Instant>>,
}

impl PartMoves {
    /// `part` moved at `now` by the rule `how` names. `false` where it is
    /// already the last word on the part: a fetch that failed and is begun
    /// again is one move, at the time it was first begun.
    pub(super) fn note(&self, part: &ShardId, how: PartMoveKind, now: i64) -> bool {
        let mut moves = self.lock();
        let last = moves.iter().rev().find(|m| is_of(m, part));
        if !how.gave_back() && last.is_some_and(|m| !m.how.gave_back()) {
            return false;
        }
        moves.retain(|m| now.abs_diff(m.at) <= KEPT_SECS.unsigned_abs());
        while moves.len() >= MOST_KEPT {
            moves.pop_front();
        }
        moves.push_back(PartMove {
            model_id: part.model_id.0.clone(),
            part: part.index,
            at: now,
            how,
            kbps: None,
            from_several: false,
        });
        true
    }

    /// `part`, `bytes` long, came from other computers and passed its check at
    /// `now`: how fast, for the swarm to read (`PartMove::kbps`). Nothing where
    /// this computer's own rules did not fetch it.
    pub(crate) fn landed(&self, part: &ShardId, bytes: u64, from_several: bool, now: i64) {
        let mut moves = self.lock();
        let Some(took) = moves
            .iter_mut()
            .rev()
            .find(|m| is_of(m, part))
            .filter(|m| !m.how.gave_back() && m.kbps.is_none())
        else {
            return;
        };
        let secs = now.abs_diff(took.at).max(1);
        took.kbps = Some(u32::try_from(bytes.saturating_mul(8) / 1000 / secs).unwrap_or(u32::MAX));
        took.from_several = from_several;
    }

    /// How long ago, in seconds, this computer gave `part` back, how many
    /// times this week, and by which rule last — `None` where it did not, or
    /// has taken the part again since. A clock set back counts from the
    /// give-back either way.
    fn given_back(&self, part: &ShardId, now: i64) -> Option<(i64, u32, PartMoveKind)> {
        let moves = self.lock();
        let of_it = || moves.iter().filter(|m| is_of(m, part));
        let last = of_it().next_back().filter(|m| m.how.gave_back())?;
        let ago = i64::try_from(now.abs_diff(last.at)).unwrap_or(i64::MAX);
        let times = of_it()
            .filter(|m| m.how.gave_back() && now.abs_diff(m.at) <= KEPT_SECS.unsigned_abs())
            .count();
        Some((ago, u32::try_from(times).unwrap_or(u32::MAX), last.how))
    }

    /// Did this computer's own rules take a part of `model` within `window`
    /// seconds of `now`, and keep it?
    pub(super) fn took_within(&self, model: &ModelId, now: i64, window: i64) -> bool {
        let moves = self.lock();
        moves.iter().enumerate().any(|(i, m)| {
            m.model_id == model.0
                && !m.how.gave_back()
                && now.abs_diff(m.at) < window.unsigned_abs()
                && !moves
                    .iter()
                    .skip(i + 1)
                    .any(|later| later.part == m.part && later.model_id == m.model_id)
        })
    }

    /// The moves this node tells the swarm at `now`, oldest first: the newest
    /// [`swarmllm_types::MOST_PART_MOVES`] of the last [`SHOWN_FOR_SECS`].
    pub(crate) fn published(&self, now: i64) -> Vec<PartMove> {
        let mut shown: Vec<PartMove> = self
            .lock()
            .iter()
            .rev()
            .filter(|m| now.abs_diff(m.at) < SHOWN_FOR_SECS.unsigned_abs())
            .take(swarmllm_types::MOST_PART_MOVES)
            .cloned()
            .collect();
        shown.reverse();
        shown
    }

    /// Every move remembered, newest first — the owner's own view.
    pub(crate) fn newest_first(&self) -> Vec<PartMove> {
        self.lock().iter().rev().cloned().collect()
    }

    /// Take up what an earlier run recorded. A record that cannot be read
    /// holds nothing back, as before this existed.
    pub(super) fn restore(&self, db: &Database) {
        match db.get_json::<VecDeque<PartMove>>(TREE, KEY) {
            Ok(Some(record)) => *self.lock() = record,
            Ok(None) => {}
            Err(e) => {
                tracing::debug!(error = %e, "Could not read which parts an earlier run moved — starting afresh")
            }
        }
    }

    /// Write the record — after a [`PartMoves::note`] that added to it.
    pub(super) fn persist(&self, db: &Database) {
        let record = self.lock().clone();
        if let Err(e) = db.put_json(TREE, KEY, &record) {
            tracing::debug!(error = %e, "Could not store which parts moved — a restart forgets it");
        }
    }

    /// Let `secs` pass: every move was made that much longer ago.
    #[cfg(test)]
    pub(super) fn age(&self, secs: i64) {
        self.lock().iter_mut().for_each(|m| m.at -= secs);
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, VecDeque<PartMove>> {
        self.moves.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn is_of(m: &PartMove, part: &ShardId) -> bool {
    m.part == part.index && m.model_id == part.model_id.0
}

/// How long a part given back `times` this week is not fetched again; `asked`:
/// something wants it on THIS computer (`ShardCandidate::asks_room`).
fn hold_secs(asked: bool, times: u32) -> i64 {
    if !asked {
        return HOLD_SECS;
    }
    let doubled = times.saturating_sub(1).min(8);
    (ASKED_HOLD_SECS << doubled).min(HOLD_SECS)
}

/// The rule a fetch of `candidate` begins by, with this computer
/// `short_of_the_swarm` parts short of using the swarm.
pub(super) fn why_taken(candidate: &ShardCandidate, short_of_the_swarm: usize) -> PartMoveKind {
    match candidate.asks_room {
        Some(RoomFor::Hole) => PartMoveKind::TookAHole,
        Some(RoomFor::Placed | RoomFor::Carried) => PartMoveKind::TookItsPlace,
        _ if short_of_the_swarm > 0 => PartMoveKind::TookToUseTheSwarm,
        Some(RoomFor::Scarce) => PartMoveKind::TookAScarcePart,
        None => PartMoveKind::TookAnotherCopy,
    }
}

/// The rule that gave `candidate` back, in the order its `PruneEvent::reason`
/// is chosen.
pub(super) fn why_given_back(candidate: &PruneCandidate) -> PartMoveKind {
    if candidate.past_the_ceiling.is_some() {
        PartMoveKind::GaveBackOverTheLimit
    } else if candidate.to_make_room {
        PartMoveKind::GaveBackForRoom
    } else if candidate.cooled.is_some() || candidate.nobody_runs {
        PartMoveKind::GaveBackUnused
    } else {
        PartMoveKind::GaveBackASpareCopy
    }
}

/// A/B `SWARMLLM_GAVE_BACK_HOLD=0` (read once): a part given back may be
/// fetched the moment the keep rules allow it, as before.
fn holds_what_it_gave_back() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*OFF.get_or_init(|| std::env::var("SWARMLLM_GAVE_BACK_HOLD").is_ok_and(|v| v == "0"))
}

impl AutoShardManager {
    /// Did this computer's own rules give `candidate` back so lately that
    /// fetching it again is churn? Never of a part nobody holds, nor of a
    /// model the owner chose; the parts a computer needs to use the swarm
    /// are let through before this is asked (`fetch_passes_over`). Nor of a
    /// part of this computer's card run: a run is begun only where all of it
    /// fits and is given up only whole (#703), and one part held back for a day
    /// would hold back the run.
    ///
    /// But a part the storage limit took back waits, in a run too (#817): the
    /// limit outranks the rule that a run goes only whole. A full card in
    /// Australia gave back all five parts of a small model, planned a run of
    /// the last one into the room that left over, fetched it two minutes later
    /// from others' uplinks, gave it back 43 minutes on, and fetched it again
    /// (2026-12-29). It waits as any part wanted here does, and its run with it
    /// (`whole_runs::a_part_waits`).
    pub(super) fn gave_back_lately(&self, candidate: &ShardCandidate) -> bool {
        if candidate.holder_count == 0
            || candidate.asks_room == Some(RoomFor::Hole)
            || !holds_what_it_gave_back()
            || self.shared_state.owner_chose(&candidate.model_id)
        {
            return false;
        }
        let part = ShardId {
            model_id: candidate.model_id.clone(),
            index: candidate.shard_index,
        };
        let now = chrono::Utc::now().timestamp();
        let Some((ago, times, how)) = self.shared_state.models.part_moves.given_back(&part, now)
        else {
            return false;
        };
        if how != PartMoveKind::GaveBackOverTheLimit
            && candidate.asks_room == Some(RoomFor::Placed)
            && self.in_a_run_taken_whole(&part)
        {
            return false;
        }
        let hold = hold_secs(candidate.asks_room.is_some(), times);
        if ago >= hold {
            return false;
        }
        if super::prune::due_every(&self.shared_state.models.part_moves.said, SAID_EVERY) {
            tracing::info!(
                model = %part.model_id,
                shard = part.index,
                gave_back_secs_ago = ago,
                times_this_week = times,
                by = ?how,
                hold_secs = hold,
                asks_room = ?candidate.asks_room,
                "DIAG: not fetching back a part this computer gave back (#682), one of them \
                 named an hour"
            );
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOUR: i64 = 3600;

    fn part(index: u32) -> ShardId {
        ShardId {
            model_id: ModelId("m".into()),
            index,
        }
    }

    /// A model counts as taken within the day by a part still here: not by one
    /// given back since, nor by one taken before.
    #[test]
    fn a_model_was_taken_lately_by_a_part_kept_since() {
        let moves = PartMoves::default();
        let model = part(0).model_id;
        let took = |now| moves.took_within(&model, now, 24 * HOUR);
        assert!(!took(0));
        moves.note(&part(0), PartMoveKind::TookItsPlace, HOUR);
        assert!(took(2 * HOUR));
        assert!(!took(26 * HOUR), "a day ago");
        assert!(!moves.took_within(&ModelId("other".into()), 2 * HOUR, 24 * HOUR));
        moves.note(&part(0), PartMoveKind::GaveBackForRoom, 3 * HOUR);
        assert!(!took(4 * HOUR), "given back since");
        moves.note(&part(1), PartMoveKind::TookAHole, 5 * HOUR);
        assert!(took(6 * HOUR));
    }

    /// What is told of a part's fetch is the last one's: its speed once it
    /// landed, once; nothing of a part no rule here fetched.
    #[test]
    fn a_part_that_landed_says_how_fast_it_came() {
        let moves = PartMoves::default();
        moves.landed(&part(3), 1_000_000, false, 5);
        assert!(moves.published(5).is_empty());
        moves.note(&part(0), PartMoveKind::TookItsPlace, 100);
        assert_eq!(moves.published(101)[0].kbps, None, "on its way");
        // 250 MB in 20 s.
        moves.landed(&part(0), 250_000_000, true, 120);
        moves.landed(&part(0), 1, false, 121);
        let told = &moves.published(130)[0];
        assert_eq!((told.kbps, told.from_several), (Some(100_000), true));
        moves.note(&part(0), PartMoveKind::GaveBackForRoom, 200);
        moves.landed(&part(0), 1_000_000, false, 201);
        assert_eq!(moves.published(202)[1].kbps, None);
    }

    /// A give-back is remembered until the part is taken again; a fetch begun
    /// twice is one move; each part is its own.
    #[test]
    fn a_give_back_stands_until_the_part_is_taken_again() {
        let moves = PartMoves::default();
        assert!(moves.note(&part(3), PartMoveKind::TookAnotherCopy, 100));
        assert!(!moves.note(&part(3), PartMoveKind::TookAScarcePart, 160));
        assert_eq!(moves.given_back(&part(3), 200), None, "it is here");
        assert!(moves.note(&part(3), PartMoveKind::GaveBackForRoom, 200));
        let for_room = PartMoveKind::GaveBackForRoom;
        assert_eq!(moves.given_back(&part(3), 260), Some((60, 1, for_room)));
        assert_eq!(moves.given_back(&part(4), 260), None);
        assert!(moves.note(&part(3), PartMoveKind::TookAHole, 300));
        assert_eq!(moves.given_back(&part(3), 360), None);
        assert!(moves.note(&part(3), PartMoveKind::GaveBackOverTheLimit, 400));
        let over = PartMoveKind::GaveBackOverTheLimit;
        assert_eq!(moves.given_back(&part(3), 400), Some((0, 2, over)));
        assert_eq!(
            moves.given_back(&part(3), 200),
            Some((200, 1 + 1, over)),
            "a clock set back still counts from the give-back"
        );
    }

    /// One more copy waits the day. A part wanted HERE waits three hours after
    /// its first give-back of the week, twice as long after each further one,
    /// never past the day.
    #[test]
    fn a_part_wanted_here_waits_longer_each_time_it_is_given_back() {
        assert_eq!(hold_secs(false, 1), 24 * HOUR);
        let hours: Vec<i64> = [1, 2, 3, 4, 5, u32::MAX]
            .map(|times| hold_secs(true, times) / HOUR)
            .to_vec();
        assert_eq!(hours, [3, 6, 12, 24, 24, 24]);
    }

    /// A week is kept, bounded; the swarm is told the last day's newest.
    #[test]
    fn a_week_is_kept_and_the_last_day_is_told() {
        let moves = PartMoves::default();
        for i in 0..40 {
            moves.note(&part(i), PartMoveKind::GaveBackUnused, i64::from(i) * HOUR);
        }
        let told: Vec<u32> = moves.published(39 * HOUR).iter().map(|m| m.part).collect();
        assert_eq!(told, (24..40).collect::<Vec<_>>());
        let told = moves.published(50 * HOUR);
        assert_eq!(told.len(), 13, "27h..39h: the last day alone");
        assert_eq!(moves.newest_first()[0].part, 39);
        moves.note(&part(99), PartMoveKind::GaveBackUnused, 20 * 24 * HOUR);
        assert_eq!(moves.newest_first().len(), 1, "older than a week: gone");
        for i in 0..2 * MOST_KEPT as u32 {
            moves.note(&part(i), PartMoveKind::GaveBackUnused, 20 * 24 * HOUR);
        }
        assert_eq!(moves.newest_first().len(), MOST_KEPT);
    }

    /// The restart every release brings does not forget.
    #[test]
    fn a_restart_keeps_what_was_given_back() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(dir.path()).unwrap();
        let before = PartMoves::default();
        before.note(&part(7), PartMoveKind::GaveBackASpareCopy, 1_000);
        before.persist(&db);
        let after = PartMoves::default();
        after.restore(&db);
        let spare = PartMoveKind::GaveBackASpareCopy;
        assert_eq!(after.given_back(&part(7), 1_060), Some((60, 1, spare)));
    }
}
