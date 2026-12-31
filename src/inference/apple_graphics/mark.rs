//! What this Mac's graphics did to earlier model workers, kept on disk: a worker they took down cannot say so itself.
//!
//! While a command is with the graphics the first byte of the worker's own file is 1. It is the system's to keep once
//! written, whatever becomes of the process, so a later worker that finds a 1 left by a process that is gone knows where it
//! ended. Around a process's first command it goes to the disk itself (some milliseconds, twice), for the one that takes the
//! whole Mac down: that is the likeliest to. One such end may be the node stopping a worker in the middle of a prompt; two are taken for the graphics' doing.
//! An answer that was wrong is enough by itself. Either way this build leaves the graphics alone on this Mac from then on;
//! another build, macOS or chip starts afresh.
//!
//! Prior art: Firefox's graphics sanity test and Chromium's GPU process, which count crashes across starts and fall back to
//! software drawing; Android's rescue party, for forgetting them when the build changes.

use super::Fault;
use std::fs::{self, File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

/// Ends inside the graphics, or commands that failed, before they are left alone.
const MOST_ENDS: usize = 2;

/// One worker's file, and the list every worker of this build adds to.
pub(crate) struct Mark {
    file: Mutex<File>,
    path: PathBuf,
    troubles: PathBuf,
    /// Has a command come back yet? Until one has, the mark is put on the disk itself.
    been: AtomicBool,
}

/// While it lives, a command is with the graphics.
pub(crate) struct Inside<'a>(&'a Mark);

impl Mark {
    /// This process's mark in `dir`, once those of processes that are gone were read; `Err` says why the graphics are left
    /// alone. `build` names what a verdict is about: this program's version, the system's, the chip. `alive`: is that
    /// process still there?
    pub(crate) fn open(
        dir: &Path,
        build: &str,
        me: u32,
        alive: impl Fn(u32) -> bool,
    ) -> Result<Self, String> {
        let unwritable = |e: std::io::Error| format!("{}: {e}", dir.display());
        fs::create_dir_all(dir).map_err(unwritable)?;
        let troubles = dir.join("troubles.txt");
        let known = fs::read_to_string(&troubles).unwrap_or_default();
        if known.lines().next() != Some(build) {
            fs::write(&troubles, format!("{build}\n")).map_err(unwritable)?;
        }
        for entry in fs::read_dir(dir).map_err(unwritable)?.flatten() {
            let path = entry.path();
            let of = path
                .file_name()
                .and_then(|n| n.to_str()?.strip_suffix(".mark")?.parse::<u32>().ok());
            // A process that had this one's number is gone.
            let Some(pid) = of.filter(|&pid| pid == me || !alive(pid)) else {
                continue;
            };
            let left = fs::read(&path).unwrap_or_default();
            // The mark names the build it was made by: another's end says nothing of this one.
            if left.first() == Some(&b'1') && left.get(1..) == Some(build.as_bytes()) {
                add_to(
                    &troubles,
                    &format!("a model worker ({pid}) ended inside them"),
                );
            }
            let _ = fs::remove_file(&path);
        }
        if let Some(why) = verdict(&fs::read_to_string(&troubles).unwrap_or_default()) {
            return Err(why);
        }
        let path = dir.join(format!("{me}.mark"));
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .map_err(unwritable)?;
        file.write_all(format!("0{build}").as_bytes())
            .map_err(unwritable)?;
        Ok(Self {
            file: Mutex::new(file),
            path,
            troubles,
            been: AtomicBool::new(false),
        })
    }

    /// To be held around every command.
    pub(crate) fn inside(&self) -> Inside<'_> {
        self.say(b"1");
        Inside(self)
    }

    /// The graphics failed this process, which asks them no more.
    pub(crate) fn failed(&self, fault: &Fault) {
        let kind = match fault {
            Fault::Wrong { .. } => WRONG,
            _ => "",
        };
        add_to(&self.troubles, &format!("{kind}{fault}"));
    }

    fn say(&self, what: &[u8]) {
        let mut file = super::lock(&self.file);
        // A mark that cannot be written protects nobody, and stops nothing.
        let _ = file
            .seek(SeekFrom::Start(0))
            .and_then(|_| file.write_all(what))
            .and_then(|()| match self.been.load(Ordering::Relaxed) {
                true => Ok(()),
                false => file.sync_all(),
            });
    }
}

impl Drop for Inside<'_> {
    fn drop(&mut self) {
        self.0.say(b"0");
        self.0.been.store(true, Ordering::Relaxed);
    }
}

impl Drop for Mark {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// How a line of the list starts that is enough by itself.
const WRONG: &str = "wrong: ";

fn add_to(troubles: &Path, line: &str) {
    if let Ok(mut f) = OpenOptions::new().append(true).open(troubles) {
        let _ = f.write_all(format!("{}\n", line.replace('\n', " ")).as_bytes());
    }
}

/// Why the graphics are left alone, by the list; `None` while they are not.
fn verdict(troubles: &str) -> Option<String> {
    let lines: Vec<&str> = troubles.lines().skip(1).collect();
    let wrong = lines.iter().find(|l| l.starts_with(WRONG));
    match (wrong, lines.last()) {
        (Some(line), _) => Some(format!("an earlier model worker found an answer {line}")),
        (None, Some(last)) if lines.len() >= MOST_ENDS => {
            Some(format!("{} troubles before, the last: {last}", lines.len()))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GONE: fn(u32) -> bool = |_| false;

    fn open(dir: &Path, build: &str, me: u32) -> Result<Mark, String> {
        Mark::open(dir, build, me, GONE)
    }

    /// A worker that is killed runs no destructor.
    fn killed(mark: Mark) {
        std::mem::forget(mark);
    }

    #[test]
    fn two_workers_that_ended_inside_the_graphics_leave_them_alone_until_the_next_build() {
        let dir = tempfile::tempdir().unwrap();
        for pid in [11, 12] {
            let mark = open(dir.path(), "a", pid).expect("one end is not enough");
            std::mem::forget(mark.inside());
            killed(mark);
        }
        let why = open(dir.path(), "a", 13).err().expect("two are");
        assert!(why.contains("(12) ended inside"), "{why}");
        assert!(open(dir.path(), "a", 14).is_err(), "and they stay so");
        assert!(
            open(dir.path(), "b", 15).is_ok(),
            "another build starts afresh"
        );
    }

    #[test]
    fn a_worker_that_ended_anywhere_else_says_nothing_of_them() {
        let dir = tempfile::tempdir().unwrap();
        for pid in 0..9 {
            let mark = open(dir.path(), "a", pid).unwrap();
            drop(mark.inside());
            killed(mark);
        }
        // One still at work is not read, inside or not; its number may be anybody's later.
        let busy = open(dir.path(), "a", 77).unwrap();
        let inside = busy.inside();
        for pid in 20..24 {
            drop(Mark::open(dir.path(), "a", pid, |p| p == 77).unwrap());
        }
        drop(inside);
        drop(busy);
        assert_eq!(
            fs::read_dir(dir.path()).unwrap().count(),
            1,
            "marks left behind"
        );
    }

    #[test]
    fn a_wrong_answer_is_enough_and_a_refusal_is_not() {
        let dir = tempfile::tempdir().unwrap();
        let refused = Fault::Refused("no buffer".into());
        open(dir.path(), "a", 1).unwrap().failed(&refused);
        open(dir.path(), "a", 2)
            .unwrap()
            .failed(&Fault::Wrong { row: 3, rows: 512 });
        let why = open(dir.path(), "a", 3).err().expect("a wrong answer");
        assert!(why.contains("row 3 of 512"), "{why}");
    }

    /// An end left by an older build is not this build's.
    #[test]
    fn another_builds_mark_is_not_this_ones() {
        let dir = tempfile::tempdir().unwrap();
        for pid in [1, 2, 3] {
            let mark = open(dir.path(), "old", pid).unwrap();
            std::mem::forget(mark.inside());
            killed(mark);
            // The new build reads it, and the list is its own.
            drop(open(dir.path(), "new", 100 + pid).unwrap());
        }
    }
}
