//! How this node's last run ended, kept across restarts and told to the swarm
//! (FUTURE_WORK #815).
//!
//! A computer two of ours watched on 2026-12-29 left and came back 62 times in an
//! hour, its uptime starting over each time. Killed by its kernel, ended by a
//! subsystem that failed, restarted with its whole machine: nothing any node
//! says told those apart, and its own log is on a computer nobody here can open.
//!
//! A run writes that it began, and writes how it ends as soon as it knows: it was
//! asked to stop, it restarts into an update, or a subsystem failed. The next run
//! reads that. Nothing written means it was not asked: the program was killed, or
//! the whole machine went (another boot).
//!
//! Prior art: Chromium keeps a clean-exit flag and a streak of crashes, Firefox's
//! `DriverCrashGuard` a mark flushed before a risky step. Their trap: a user's
//! kill and a power cut look like a crash, so "killed" here says only that no stop
//! was asked, and nothing is refused or switched off for it.

use serde::{Deserialize, Serialize};
use swarmllm_types::LastRun;

use crate::storage::db::Database;

/// Beside the lifetime record (`lifetime.rs`).
const TREE: &str = "lifetime";
const KEY: &str = "run";

/// Runs that ended unasked are told of for this long, in seconds.
const TOLD_FOR: i64 = 24 * 3600;

/// The most of them kept: one that restarts every ten seconds ends 8,640 times a day.
const MOST_KEPT: usize = 200;

/// A run still going says so no more often than this, in seconds, and the longer it
/// has lasted the less often: "how long did it last" is wanted to about a tenth.
const SAY_ALIVE_EVERY: std::ops::RangeInclusive<i64> = 30..=3600;

/// A run that ended unasked within this many seconds may never have updated itself: its
/// look for an update comes half a minute in, and then it has to fetch one.
const TOO_SHORT_TO_UPDATE: u64 = 120;

/// A start looks before anything else at most this often, in seconds: GitHub answers
/// one internet address 60 times an hour, and a loop of ten seconds starts 360 times.
const LOOKS_FIRST_EVERY: i64 = 600;

/// Written on purpose, and no fault: a stop that was asked for, and an update.
pub(crate) const STOPPED: &str = "stopped";
pub(crate) const UPDATED: &str = "updated";
/// A subsystem's task panicked; its name is lost with it.
pub(crate) const PANICKED: &str = "panicked";

/// What is stored. Every field defaults, so another build's record still reads.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
struct Run {
    began_at: i64,
    alive_at: i64,
    /// Which start of the machine it ran in ([`this_boot`]).
    boot: String,
    /// Empty until the run knows how it ends.
    ended: String,
    /// When the runs before it ended that nobody had asked to, newest last.
    unasked: Vec<i64>,
    /// When a start last looked for an update before anything else.
    looked_first_at: i64,
}

impl Run {
    /// The run after `before`, and what is told of the one before.
    fn after(before: Option<Self>, boot: &str, now: i64) -> (Self, Option<LastRun>) {
        let mut run = Self {
            began_at: now,
            alive_at: now,
            boot: boot.into(),
            ..Self::default()
        };
        let Some(before) = before else {
            return (run, None);
        };
        run.unasked = before.unasked;
        run.looked_first_at = before.looked_first_at;
        let ended = match before.ended.as_str() {
            "" if same_boot(&before.boot, boot) => "killed",
            "" => "machine_restarted",
            said => said,
        };
        if ended != STOPPED && ended != UPDATED {
            run.unasked.push(before.alive_at);
        }
        let over = run.unasked.len().saturating_sub(MOST_KEPT);
        run.unasked.drain(..over);
        let told = LastRun {
            ended: ended.into(),
            lived_s: u64::try_from(before.alive_at - before.began_at).unwrap_or(0),
            unasked_a_day: 0,
        };
        (run, Some(told))
    }

    fn unasked_since(&self, since: i64) -> u32 {
        self.unasked.iter().filter(|at| **at > since).count() as u32
    }

    fn is_to_say_it_lives(&self, now: i64) -> bool {
        let every =
            ((now - self.began_at) / 8).clamp(*SAY_ALIVE_EVERY.start(), *SAY_ALIVE_EVERY.end());
        now - self.alive_at >= every
    }
}

/// Which start of this machine it is: Linux and macOS name each one, elsewhere it is
/// when it started, which is read a second or two apart from one time to the next.
pub(crate) fn this_boot() -> String {
    #[cfg(target_os = "macos")]
    if let Some(named) = boot_session() {
        return named;
    }
    std::fs::read_to_string("/proc/sys/kernel/random/boot_id").map_or_else(
        |_| sysinfo::System::boot_time().to_string(),
        |id| id.trim().to_string(),
    )
}

/// macOS's own name of this start (`sysctl kern.bootsessionuuid`): its boot TIME
/// moves with the clock.
#[cfg(target_os = "macos")]
fn boot_session() -> Option<String> {
    let mut name = [0u8; 64];
    let mut len = name.len();
    // SAFETY: at most `len` bytes are written, into `name`; nothing is set.
    let answer = unsafe {
        libc::sysctlbyname(
            c"kern.bootsessionuuid".as_ptr(),
            name.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    let named = std::ffi::CStr::from_bytes_until_nul(&name)
        .ok()?
        .to_str()
        .ok()?;
    (answer == 0 && !named.is_empty()).then(|| named.to_string())
}

pub(crate) fn same_boot(a: &str, b: &str) -> bool {
    let at = |s: &str| s.parse::<i64>().ok();
    a == b || matches!((at(a), at(b)), (Some(a), Some(b)) if (a - b).abs() <= 120)
}

/// This run's record and what the last one left. Empty until the daemon begins its
/// run ([`super::SharedState::begin_run`]), and nothing is written then.
#[derive(Default)]
pub struct RunRecord(parking_lot::Mutex<Option<(Run, Option<LastRun>)>>);

impl RunRecord {
    fn begin(&self, db: &Database, boot: &str, now: i64) -> Option<LastRun> {
        let before = db.get_json::<Run>(TREE, KEY).unwrap_or_else(|e| {
            tracing::warn!(error = %e, "Could not read how the last run ended");
            None
        });
        let (run, last) = Run::after(before, boot, now);
        write(db, &run);
        *self.0.lock() = Some((run, last));
        self.told(now)
    }

    /// Change this run's record and write it, where `change` says it did.
    fn note(&self, db: &Database, change: impl FnOnce(&mut Run) -> bool) {
        if let Some((run, _)) = self.0.lock().as_mut() {
            if change(run) {
                write(db, run);
            }
        }
    }

    /// Whether this start looks for an update before anything else, which it then notes.
    fn looks_first(&self, db: &Database, now: i64) -> bool {
        let mut looks = false;
        if let Some((run, Some(last))) = self.0.lock().as_mut() {
            looks = last.ended != STOPPED
                && last.ended != UPDATED
                && last.lived_s < TOO_SHORT_TO_UPDATE
                && (now - run.looked_first_at).abs() >= LOOKS_FIRST_EVERY;
            if looks {
                run.looked_first_at = now;
                write(db, run);
            }
        }
        looks
    }

    /// The last run, where a run that nobody had asked to stop ended within a day.
    fn told(&self, now: i64) -> Option<LastRun> {
        let held = self.0.lock();
        let (run, last) = held.as_ref()?;
        let unasked_a_day = run.unasked_since(now - TOLD_FOR);
        (unasked_a_day > 0).then(|| LastRun {
            unasked_a_day,
            ..last.clone().unwrap_or_default()
        })
    }
}

fn write(db: &Database, run: &Run) {
    if let Err(e) = db.put_json(TREE, KEY, run) {
        tracing::debug!(error = %e, "Could not write this run's record");
    }
}

impl super::SharedState {
    /// The daemon's run begins: read how the last one ended, and say so where nobody
    /// had asked it to.
    pub(crate) fn begin_run(&self) {
        let now = chrono::Utc::now().timestamp();
        let Some(last) = self.metrics.run_record.begin(&self.db, &this_boot(), now) else {
            return;
        };
        // No warning: a kill by hand reads so too.
        tracing::info!(
            ended = %last.ended,
            lived_s = last.lived_s,
            unasked_a_day = last.unasked_a_day,
            "SwarmLLM ended without being asked to within the last day (`ended`: the last run; \
             killed = the system or somebody ended the program, machine_restarted = the whole \
             computer went)"
        );
    }

    /// Is this start to look for an update before anything else? The last run ended
    /// unasked before it could have updated itself, so this one may too, and a release
    /// that dies as it starts would never be replaced. Asked once a start.
    pub(crate) fn looks_for_an_update_first(&self) -> bool {
        let now = chrono::Utc::now().timestamp();
        self.metrics.run_record.looks_first(&self.db, now)
    }

    /// How this run ends, written before anything else is stopped: what stops it may
    /// lose patience with the rest.
    pub(crate) fn note_run_ends(&self, how: &str) {
        self.metrics.run_record.note(&self.db, |run| {
            run.alive_at = chrono::Utc::now().timestamp();
            run.ended = how.into();
            true
        });
    }

    /// It does not end after all: the restart into an update failed.
    pub(crate) fn note_run_goes_on(&self) {
        self.metrics.run_record.note(&self.db, |run| {
            run.ended.clear();
            true
        });
    }

    /// On each health tick: this run still goes.
    pub(crate) fn note_run_lives(&self) {
        let now = chrono::Utc::now().timestamp();
        self.metrics.run_record.note(&self.db, |run| {
            let due = run.is_to_say_it_lives(now);
            if due {
                run.alive_at = now;
            }
            due
        });
    }

    /// What the swarm is told of it (`NodeCapability::last_run`).
    pub(crate) fn last_run(&self) -> Option<LastRun> {
        self.metrics.run_record.told(chrono::Utc::now().timestamp())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOOT: &str = "4a1c";

    /// One run: begun, alive for `lived` seconds, ended as said, or not at all.
    fn run(db: &Database, boot: &str, at: i64, lived: i64, ends: Option<&str>) -> Option<LastRun> {
        let record = RunRecord::default();
        let told = record.begin(db, boot, at);
        record.note(db, |run| {
            run.alive_at = at + lived;
            run.ended = ends.unwrap_or_default().into();
            true
        });
        told
    }

    fn db() -> (tempfile::TempDir, Database) {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(dir.path()).unwrap();
        (dir, db)
    }

    /// **What it is for**: each way a run can end reads as itself in the next one.
    #[test]
    fn how_a_run_ended_is_told_by_the_next() {
        for (boot, ends, told) in [
            (BOOT, None, Some("killed")),
            ("another", None, Some("machine_restarted")),
            (
                BOOT,
                Some("failed:NetworkManager"),
                Some("failed:NetworkManager"),
            ),
            (BOOT, Some(PANICKED), Some(PANICKED)),
            (BOOT, Some(STOPPED), None),
            ("another", Some(STOPPED), None),
            (BOOT, Some(UPDATED), None),
        ] {
            let (_dir, db) = db();
            assert_eq!(run(&db, boot, 1_000, 97, ends), None, "the first run ever");
            let last = RunRecord::default().begin(&db, BOOT, 1_100);
            assert_eq!(last.as_ref().map(|l| l.ended.as_str()), told, "{ends:?}");
            if let Some(last) = last {
                assert_eq!((last.lived_s, last.unasked_a_day), (97, 1));
            }
        }
    }

    /// A computer that restarts over and over says how often, in a record that does
    /// not grow with it; a day after the last time it says nothing.
    #[test]
    fn a_restart_loop_is_counted_for_a_day() {
        let (_dir, db) = db();
        for i in 0..300 {
            run(&db, BOOT, i * 20, 10, None);
        }
        let now = 300 * 20;
        let record = RunRecord::default();
        let told = record.begin(&db, BOOT, now).unwrap();
        assert_eq!(told.unasked_a_day as usize, MOST_KEPT);
        assert!(record.told(now + TOLD_FOR / 2).is_some());
        assert_eq!(record.told(now + TOLD_FOR), None);
        // An ordinary stop between them takes nothing back.
        record.note(&db, |run| {
            run.ended = STOPPED.into();
            true
        });
        let told = RunRecord::default().begin(&db, BOOT, now + 60).unwrap();
        assert_eq!((told.ended.as_str(), told.unasked_a_day), (STOPPED, 200));
    }

    /// After a run too short to have updated itself the next start looks first, also
    /// where the whole machine went; in a loop of ten seconds that is six looks an hour.
    #[test]
    fn a_program_that_dies_as_it_starts_looks_for_an_update_first() {
        let looks = |boot: &str, lived: i64, ends: Option<&str>| {
            let (_dir, db) = db();
            run(&db, boot, 1_000_000, lived, ends);
            let record = RunRecord::default();
            record.begin(&db, BOOT, 1_000_300);
            record.looks_first(&db, 1_000_300)
        };
        assert!(looks(BOOT, 4, None));
        assert!(looks("another", 4, None));
        assert!(looks(BOOT, 4, Some("failed:ApiServer")));
        assert!(!looks(BOOT, 130, None), "it had its own look");
        assert!(!looks(BOOT, 4, Some(STOPPED)));
        assert!(!looks(BOOT, 4, Some(UPDATED)));

        let (_dir, db) = db();
        let record = RunRecord::default();
        record.begin(&db, BOOT, 1_000_000);
        assert!(!record.looks_first(&db, 1_000_000), "the first run ever");
        let asked = (1..=360).filter(|i| {
            let at = 1_000_000 + i * 10;
            let record = RunRecord::default();
            record.begin(&db, BOOT, at);
            record.looks_first(&db, at)
        });
        assert_eq!(asked.count(), 6);
    }

    /// A long run says it lives less and less often, and never less than hourly.
    #[test]
    fn a_long_run_is_written_seldom() {
        let mut run = Run::after(None, BOOT, 0).0;
        let mut written = 0;
        for now in (0..10 * 24 * 3600).step_by(30) {
            if run.is_to_say_it_lives(now) {
                run.alive_at = now;
                written += 1;
            }
            assert!(now - run.alive_at <= (now / 8).clamp(30, 3600));
        }
        assert!((240..300).contains(&written), "{written} in ten days");
    }

    #[test]
    fn a_start_time_read_twice_is_the_same_start() {
        assert!(same_boot("1766900000", "1766900002"));
        assert!(!same_boot("1766900000", "1766903600"));
        assert!(!same_boot("4a1c", "77de"));
        assert!(same_boot(&this_boot(), &this_boot()));
    }
}
