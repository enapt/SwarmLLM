//! What this Mac's graphics did to earlier model workers, kept on disk: a worker they took down cannot say so itself, nor
//! can one on a Mac that went down with it.
//!
//! While a command is with the graphics the first byte of the worker's own file is 1. It is the system's to keep once
//! written, whatever becomes of the process, and once a second it goes to the disk itself, for the command that takes the
//! whole Mac along. A later worker that finds a 1 left by a process that is gone knows where it ended.
//!
//! **What is enough to leave them alone** ([`verdict`]). An answer that was wrong, or a Mac that started again with a 1
//! still there: one, until these sources, macOS or the chip change. A worker that ended inside, or a command that failed:
//! two in one release, since either may have another cause (memory ran out; somebody ended the program).
//!
//! **A stop on purpose is no trouble**: whoever ends a worker takes its file away first ([`forget`]; the worker itself on a
//! stop signal, [`forget_when_stopped`]).
//!
//! Prior art: Firefox's `DriverCrashGuard`, a mark flushed before a risky step and read by the next start; Chromium's GPU
//! process, which counts its crashes and falls back to software. The trap both name: a user's own kill looks like a crash.

use super::Fault;
use std::fs::{self, File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use swarmllm_types::AppleGraphics;

/// Workers that ended inside, or commands that failed, before the graphics are left alone.
const MOST_IN_A_RELEASE: usize = 2;

/// The mark of a command given up on stays this long. macOS ends one that hangs after some seconds itself
/// (`MTLCommandBufferError.timeout`), so a Mac that still runs then was not taken along, and whatever ends the worker later
/// is not the graphics' doing.
const A_LOST_COMMAND_ENDS: Duration = Duration::from_secs(60);

/// A mark goes to the disk itself at most this often: some milliseconds each.
const TO_THE_DISK_EVERY: Duration = Duration::from_secs(1);

/// What a trouble is counted against.
#[derive(Debug, Clone)]
pub(crate) struct Build {
    /// This release on this Mac.
    pub(crate) release: String,
    /// These sources on this Mac: a release that changes none of them does the same again.
    pub(crate) sources: String,
    /// Which start of the Mac this is.
    pub(crate) boot: String,
}

/// Why the graphics are left alone: a word for the swarm, and the whole of it for the log.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Trouble {
    pub(crate) word: String,
    pub(crate) said: String,
}

/// One worker's file, and the list every worker adds to.
pub(crate) struct Mark {
    /// And when it last went to the disk itself.
    file: Mutex<(File, Option<Instant>)>,
    dir: PathBuf,
    build: Build,
}

/// While it lives, a command is with the graphics.
pub(crate) struct Inside<'a>(&'a Mark);

impl Inside<'_> {
    /// The wait for the command is over. One that was given up on is still with them: the mark stays a while, on the
    /// disk itself, for the Mac it may yet take along ([`A_LOST_COMMAND_ENDS`]).
    pub(crate) fn over(self, fault: Option<&Fault>) {
        if matches!(fault, Some(Fault::TooLong(_))) {
            self.lost_for(A_LOST_COMMAND_ENDS);
        }
    }

    /// They are asked nothing more, so nobody else writes to the file until then.
    fn lost_for(self, while_it_may_run: Duration) {
        self.0.say(b"1");
        let file = super::lock(&self.0.file).0.try_clone();
        if let Ok(mut file) = file {
            let _ = std::thread::Builder::new()
                .name("graphics-mark".into())
                .spawn(move || {
                    std::thread::sleep(while_it_may_run);
                    let _ = file
                        .seek(SeekFrom::Start(0))
                        .and_then(|_| file.write_all(b"0"));
                });
        }
        std::mem::forget(self);
    }
}

impl Mark {
    /// This process's mark in `dir`, once those of processes that are gone were read; `Err` says why the graphics are left
    /// alone. `alive`: is that process still there?
    pub(crate) fn open(
        dir: &Path,
        build: Build,
        me: u32,
        alive: impl Fn(u32) -> bool,
    ) -> Result<Self, Trouble> {
        let unwritable = |e: std::io::Error| Trouble {
            word: "no_folder".into(),
            said: format!("{}: {e}", dir.display()),
        };
        fs::create_dir_all(dir).map_err(unwritable)?;
        for entry in fs::read_dir(dir).map_err(unwritable)?.flatten() {
            let path = entry.path();
            let of = path
                .file_name()
                .and_then(|n| n.to_str()?.strip_suffix(".mark")?.parse::<u32>().ok());
            let Some(pid) = of else { continue };
            let left = fs::read_to_string(&path).unwrap_or_default();
            let mut left = left.lines();
            // A number is given out again: after another start of the Mac, or to this process.
            let boot = left.next().unwrap_or_default();
            let (inside, boot) = (boot.starts_with('1'), boot.get(1..).unwrap_or_default());
            let went_down = !crate::daemon::state::last_run::same_boot(boot, &build.boot);
            if !went_down && pid != me && alive(pid) {
                continue;
            }
            // Whoever takes it away reads it: two workers may start at once.
            if fs::remove_file(&path).is_err() {
                continue;
            }
            if let (true, Some(release), Some(sources)) = (inside, left.next(), left.next()) {
                // Counted against the build that left it, which may not be this one.
                if went_down {
                    let said = "the Mac started again in the middle of a command";
                    add_to(dir, WENT_DOWN, sources, said);
                } else {
                    let said = format!("a model worker ({pid}) ended inside them");
                    add_to(dir, "ended", release, &said);
                }
            }
        }
        if let Some(why) = verdict(&troubles(dir, &build)) {
            return Err(why);
        }
        // Whole or not at all: a worker that starts now reads an empty one as another boot's, and takes it away.
        let aside = dir.join(format!("{me}.new"));
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&aside)
            .map_err(unwritable)?;
        let Build {
            release,
            sources,
            boot,
        } = &build;
        file.write_all(format!("0{boot}\n{release}\n{sources}\n").as_bytes())
            .and_then(|_| fs::rename(&aside, of(dir, me)))
            .map_err(unwritable)?;
        Ok(Self {
            file: Mutex::new((file, None)),
            dir: dir.to_path_buf(),
            build,
        })
    }

    /// To be held around every command, and around making the kernels ready.
    pub(crate) fn inside(&self) -> Inside<'_> {
        self.say(b"1");
        Inside(self)
    }

    /// The graphics failed this process, which asks them no more.
    pub(crate) fn failed(&self, fault: &Fault) {
        let about = match fault {
            Fault::Wrong { .. } => &self.build.sources,
            _ => &self.build.release,
        };
        add_to(&self.dir, fault.word(), about, &fault.to_string());
    }

    /// `now` for the node, which passes it on ([`told`]).
    pub(crate) fn tell(&self, now: AppleGraphics) {
        tell(&self.dir, &self.build, now);
    }

    fn say(&self, what: &[u8]) {
        let mut file = super::lock(&self.file);
        let (file, to_the_disk) = &mut *file;
        // A mark that cannot be written protects nobody, and stops nothing.
        let said = file
            .seek(SeekFrom::Start(0))
            .and_then(|_| file.write_all(what));
        // Never the 0: a Mac that goes down moments after a command had just done one.
        if said.is_ok()
            && what == b"1"
            && to_the_disk.is_none_or(|at| at.elapsed() >= TO_THE_DISK_EVERY)
        {
            let _ = file.sync_all();
            *to_the_disk = Some(Instant::now());
        }
    }
}

impl Drop for Inside<'_> {
    fn drop(&mut self) {
        self.0.say(b"0");
    }
}

fn of(dir: &Path, pid: u32) -> PathBuf {
    dir.join(format!("{pid}.mark"))
}

/// Worker `pid` is stopped on purpose: where it stands says nothing of the graphics. Before it is ended, and only while it
/// still runs.
pub(crate) fn forget(dir: &Path, pid: u32) {
    let _ = fs::remove_file(of(dir, pid));
}

/// This process forgets itself where the system or somebody asks it to stop: a Mac that is switched off asks every program,
/// and a mark left then would read as a Mac that went down.
#[cfg(unix)]
pub(crate) fn forget_when_stopped(dir: &Path, me: u32) {
    use std::os::unix::ffi::OsStrExt;
    let Ok(path) = std::ffi::CString::new(of(dir, me).as_os_str().as_bytes()) else {
        return;
    };
    if MINE.set(path).is_err() {
        return;
    }
    extern "C" fn stopped(signal: libc::c_int) {
        forget_mine();
        // SAFETY: ends the process, and may be called from a signal's handler.
        unsafe { libc::_exit(128 + signal) }
    }
    for signal in [libc::SIGTERM, libc::SIGINT, libc::SIGHUP] {
        // SAFETY: `stopped` does only what a handler may: an atomic load, `unlink` and `_exit` (POSIX.1, 2.4.3).
        unsafe {
            let ours = stopped as extern "C" fn(libc::c_int) as libc::sighandler_t;
            // One that is ignored stays so: a node under `nohup` outlives its window, and so do its workers.
            if libc::signal(signal, ours) == libc::SIG_IGN {
                libc::signal(signal, libc::SIG_IGN);
            }
        }
    }
}

#[cfg(unix)]
static MINE: std::sync::OnceLock<std::ffi::CString> = std::sync::OnceLock::new();

/// [`forget`] for this process, wherever its mark is.
#[cfg(unix)]
pub(crate) fn forget_mine() {
    if let Some(path) = MINE.get() {
        // SAFETY: a path that ends in a nul and lives as long as the process.
        unsafe { libc::unlink(path.as_ptr()) };
    }
}

/// The word for a Mac that started again with a mark left at 1.
const WENT_DOWN: &str = "went_down";

/// One trouble a line: its word, what it counts against, and what was said.
fn add_to(dir: &Path, word: &str, about: &str, said: &str) {
    let line = [word, about, said].map(|s| s.replace(['\n', '\t'], " "));
    let list = OpenOptions::new()
        .append(true)
        .create(true)
        .open(dir.join("troubles.txt"));
    if let Ok(mut list) = list {
        let _ = list.write_all(format!("{}\n", line.join("\t")).as_bytes());
    }
}

/// Those that count against `build`, the earliest first.
fn troubles(dir: &Path, build: &Build) -> Vec<Trouble> {
    let list = fs::read_to_string(dir.join("troubles.txt")).unwrap_or_default();
    list.lines()
        .filter_map(|line| {
            let mut parts = line.splitn(3, '\t');
            let (word, about, said) = (parts.next()?, parts.next()?, parts.next()?);
            let mine = if is_enough(word) {
                &build.sources
            } else {
                &build.release
            };
            (about == mine).then(|| Trouble {
                word: word.into(),
                said: said.into(),
            })
        })
        .collect()
}

/// Is one of these enough?
fn is_enough(word: &str) -> bool {
    word == WENT_DOWN || word == Fault::WRONG
}

/// Why the graphics are left alone, by what they did; `None` while they are not.
fn verdict(troubles: &[Trouble]) -> Option<Trouble> {
    let one = troubles.iter().find(|t| is_enough(&t.word));
    let last = troubles
        .last()
        .filter(|_| troubles.len() >= MOST_IN_A_RELEASE);
    one.or(last).map(|t| Trouble {
        word: t.word.clone(),
        said: format!("earlier, of {} troubles: {}", troubles.len(), t.said),
    })
}

/// Leave `now` for the node, with the troubles `build` has had.
pub(crate) fn tell(dir: &Path, build: &Build, mut now: AppleGraphics) {
    let troubles = troubles(dir, build);
    now.troubles = u32::try_from(troubles.len()).unwrap_or(u32::MAX);
    if now.trouble.is_empty() {
        let worst = troubles.iter().find(|t| is_enough(&t.word));
        if let Some(t) = worst.or(troubles.last()) {
            now.trouble.clone_from(&t.word);
        }
    }
    let Ok(said) = serde_json::to_vec(&(env!("CARGO_PKG_VERSION"), now)) else {
        return;
    };
    // Whole or not at all: the node reads it at any moment.
    let aside = dir.join(format!("told.{}", std::process::id()));
    if fs::create_dir_all(dir).is_ok() && fs::write(&aside, said).is_ok() {
        let _ = fs::rename(&aside, dir.join(TOLD));
    }
}

const TOLD: &str = "told.json";

/// What this release's last model worker said of the graphics.
pub(crate) fn told(dir: &Path) -> Option<AppleGraphics> {
    let said = fs::read(dir.join(TOLD)).ok()?;
    let (version, now): (String, AppleGraphics) = serde_json::from_slice(&said).ok()?;
    (version == env!("CARGO_PKG_VERSION")).then_some(now)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GONE: fn(u32) -> bool = |_| false;

    fn build(release: &str, sources: &str, boot: &str) -> Build {
        Build {
            release: release.into(),
            sources: sources.into(),
            boot: boot.into(),
        }
    }

    fn open(dir: &Path, release: &str, me: u32) -> Result<Mark, Trouble> {
        Mark::open(dir, build(release, "these", "a boot"), me, GONE)
    }

    /// The process is killed inside a command: no destructor runs.
    fn killed_inside(mark: &Mark) {
        std::mem::forget(mark.inside());
    }

    #[test]
    fn two_workers_that_ended_inside_the_graphics_leave_them_alone_until_the_next_release() {
        let dir = tempfile::tempdir().unwrap();
        for pid in [11, 12] {
            killed_inside(&open(dir.path(), "a", pid).expect("one end is not enough"));
        }
        let why = open(dir.path(), "a", 13).err().expect("two are");
        assert_eq!(why.word, "ended");
        assert!(why.said.contains("(12) ended inside"), "{why:?}");
        assert!(open(dir.path(), "a", 14).is_err(), "and they stay so");
        assert!(
            open(dir.path(), "b", 15).is_ok(),
            "another release starts afresh"
        );
    }

    #[test]
    fn a_worker_that_ended_anywhere_else_says_nothing_of_them() {
        let dir = tempfile::tempdir().unwrap();
        for pid in 0..9 {
            drop(open(dir.path(), "a", pid).unwrap().inside());
        }
        // One still at work is not read, inside or not; its number may be anybody's later.
        let busy = open(dir.path(), "a", 77).unwrap();
        let inside = busy.inside();
        for pid in 20..24 {
            let of_a = build("a", "these", "a boot");
            drop(Mark::open(dir.path(), of_a, pid, |p| p == 77).unwrap());
        }
        drop(inside);
        let marks = fs::read_dir(dir.path()).unwrap().count();
        assert_eq!(marks, 2, "the one at work and the last");
    }

    /// The Mac went down with them: one is enough, whoever has the process's number now, and for a later release of the
    /// same sources too.
    #[test]
    fn a_mac_that_went_down_in_a_command_is_remembered_across_releases() {
        let dir = tempfile::tempdir().unwrap();
        killed_inside(&open(dir.path(), "a", 5).unwrap());
        let next = |release, sources| {
            let build = build(release, sources, "the next boot");
            Mark::open(dir.path(), build, 6, |_| true)
        };
        let why = next("a", "these").err().expect("one is enough");
        assert_eq!(why.word, WENT_DOWN);
        assert!(next("b", "these").is_err(), "the same sources");
        assert!(next("c", "others").is_ok(), "and not other ones");
    }

    /// A command nobody waits for any more may still take the Mac along.
    #[test]
    fn a_command_given_up_on_keeps_its_mark() {
        for (fault, stays) in [
            (Some(Fault::TooLong(Duration::from_secs(5))), true),
            (Some(Fault::Failed("no reason given".into())), false),
            (None, false),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let mark = open(dir.path(), "a", 5).unwrap();
            mark.inside().over(fault.as_ref());
            drop(mark);
            let build = build("a", "these", "the next boot");
            let next = Mark::open(dir.path(), build, 6, |_| true);
            assert_eq!(next.is_err(), stays, "{fault:?}");
        }
    }

    /// But not for good: what ends the worker an hour later is not theirs.
    #[test]
    fn the_mark_of_a_command_given_up_on_is_taken_back_once_it_must_have_ended() {
        let dir = tempfile::tempdir().unwrap();
        let mark = open(dir.path(), "a", 5).unwrap();
        mark.inside().lost_for(Duration::from_millis(200));
        let says = || fs::read(of(dir.path(), 5)).unwrap()[0];
        assert_eq!(says(), b'1');
        let began = Instant::now();
        while says() == b'1' && began.elapsed() < Duration::from_secs(20) {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(says(), b'0');
        assert!(began.elapsed() >= Duration::from_millis(150));
    }

    /// The same Mac, switched off between two commands.
    #[test]
    fn a_mac_that_started_again_between_commands_is_no_trouble() {
        let dir = tempfile::tempdir().unwrap();
        drop(open(dir.path(), "a", 5).unwrap().inside());
        let build = build("a", "these", "the next boot");
        assert!(Mark::open(dir.path(), build, 6, |_| true).is_ok());
    }

    #[test]
    fn a_wrong_answer_is_enough_and_a_refusal_is_not() {
        let dir = tempfile::tempdir().unwrap();
        let refused = Fault::Refused("no\tbuffer\n".into());
        open(dir.path(), "a", 1).unwrap().failed(&refused);
        open(dir.path(), "a", 2)
            .unwrap()
            .failed(&Fault::Wrong { row: 3, rows: 512 });
        let why = open(dir.path(), "a", 3).err().expect("a wrong answer");
        assert_eq!(why.word, Fault::WRONG);
        assert!(why.said.contains("row 3 of 512"), "{why:?}");
        assert!(open(dir.path(), "b", 4).is_err(), "the same sources");
    }

    /// Whoever stops a worker takes its mark away, so nothing it was in the middle of counts.
    #[test]
    fn a_worker_stopped_on_purpose_is_no_trouble() {
        let dir = tempfile::tempdir().unwrap();
        for pid in 1..9 {
            let mark = open(dir.path(), "a", pid).expect("a stop was taken for a crash");
            let inside = mark.inside();
            forget(dir.path(), pid);
            // It goes on for a moment, and may still write.
            drop(inside);
            killed_inside(&mark);
        }
    }

    /// The real thing: this test's own program started again as a worker that is inside a command when it is stopped.
    #[cfg(unix)]
    #[test]
    fn a_stop_signal_takes_the_mark_away_and_a_kill_leaves_it() {
        const CHILD: &str = "SWARMLLM_TEST_A_MARKS_CHILD";
        let me = "inference::apple_graphics::mark::tests::a_stop_signal_takes_the_mark_away_and_a_kill_leaves_it";
        if let Some(dir) = std::env::var_os(CHILD) {
            let dir = PathBuf::from(dir);
            let mark = open(&dir, "a", std::process::id()).unwrap();
            forget_when_stopped(&dir, std::process::id());
            let _inside = mark.inside();
            fs::write(dir.join("inside"), "").unwrap();
            std::thread::sleep(Duration::from_secs(60));
            return;
        }
        for (signal, left) in [
            (libc::SIGTERM, false),
            (libc::SIGINT, false),
            (libc::SIGKILL, true),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child
                .args(["--exact", me, "--test-threads=1"])
                .env(CHILD, dir.path())
                .stdout(std::process::Stdio::null());
            // A test run that a shell holds in the background ignores Ctrl-C, its children with
            // it, and one that is ignored is left so (`forget_when_stopped`).
            // SAFETY: `signal` may be called between `fork` and `exec`.
            unsafe {
                std::os::unix::process::CommandExt::pre_exec(&mut child, move || {
                    libc::signal(signal, libc::SIG_DFL);
                    Ok(())
                })
            };
            let mut child = child.spawn().unwrap();
            let began = Instant::now();
            while !dir.path().join("inside").exists() {
                assert!(began.elapsed() < Duration::from_secs(30), "no child");
                std::thread::sleep(Duration::from_millis(5));
            }
            let mark = of(dir.path(), child.id());
            assert!(fs::read(&mark).unwrap().starts_with(b"1"));
            // SAFETY: a signal to the child started above.
            unsafe { libc::kill(child.id() as libc::pid_t, signal) };
            child.wait().unwrap();
            assert_eq!(mark.exists(), left, "after signal {signal}");
        }
    }

    /// What the node passes on: this release's word only, with the troubles that count against it.
    #[test]
    fn the_node_reads_what_a_worker_said() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(told(dir.path()), None);
        let mark = open(dir.path(), "a", 1).unwrap();
        let on = AppleGraphics {
            state: "on".into(),
            opened_ms: 210,
            ..Default::default()
        };
        mark.tell(on.clone());
        assert_eq!(told(dir.path()), Some(on.clone()));
        mark.failed(&Fault::Refused("no buffer".into()));
        mark.tell(on.clone());
        let said = told(dir.path()).unwrap();
        assert_eq!((said.troubles, said.trouble.as_str()), (1, "refused"));
        let older = serde_json::to_vec(&("0.0.1", on)).unwrap();
        fs::write(dir.path().join(TOLD), older).unwrap();
        assert_eq!(told(dir.path()), None, "another release's word");
    }
}
