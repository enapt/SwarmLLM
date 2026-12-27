//! What a Mac's memory has room for, read from the kernel's own page counts.
//!
//! macOS has no figure like Linux's `MemAvailable`. The one `sysinfo` gives —
//! active + inactive + free pages — is what is not compressed yet: it counts the
//! memory of every running program, and that of a model this node has loaded, as
//! if it were free. A 16 GB Mac holding 9 GB of programs read 13 GB available,
//! and a node offered 9 of them (a field report, 2026-12-27).
//!
//! **What may be taken without touching another program** is free pages, the
//! file cache and what programs marked purgeable: Linux's `MemAvailable` in a
//! Mac's terms. It is what Activity Monitor leaves out of "Memory Used", what
//! Ollama sizes by (`getMemoryHeadroom`) and what XNU calls available on the
//! systems where it ends programs for memory (`osfmk/vm/vm_page.h`). XNU counts
//! read-ahead pages as free AND as file cache (`vm_page_speculate`), so they are
//! taken off once.
//!
//! **Past that, a Mac compresses** what programs hold, in memory, before it uses
//! the disk. That costs those programs something, so it is this computer's
//! owner's to spend on their own request and never the swarm's
//! (`RamBudget::judging`): half of what other programs hold, and only while the
//! kernel does not say it is short. A model already loaded goes on counting it
//! until the kernel says critical: a level that rises in the middle of a reply
//! is no reason to end it. Without it an owner whose browser is open
//! would be refused a model their Mac runs well — Ollama's users reported 5 GB
//! read where 15 were usable (ollama#19907). Which of those pages are "inactive"
//! says nothing: XNU keeps about half of them there, used or not.
//!
//! **A Mac that says it is short** (`kern.memorystatus_vm_pressure_level` past
//! normal: more is compressed than is not) takes no new model for the swarm.

/// The page counts of `host_statistics64(HOST_VM_INFO64)` this is made of.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Pages {
    /// Free, read-ahead pages included.
    pub(super) free: u64,
    /// Read ahead from files and not used yet: also in `free` and `file`.
    pub(super) read_ahead: u64,
    /// Backed by a file (`external_page_count`).
    pub(super) file: u64,
    /// The programs' own (`internal_page_count`), purgeable ones included.
    pub(super) programs: u64,
    pub(super) purgeable: u64,
}

/// What a Mac has room for, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Room {
    /// Without touching what any program holds.
    pub(super) untouched: u64,
    /// What compressing the memory of other programs would give beside it.
    pub(super) by_compressing: u64,
    /// The kernel says this computer is short of memory.
    pub(super) short: bool,
}

/// `pressure` is the kernel's level (1 normal, 2 warning, 4 critical), `ours`
/// what this node's own processes hold: compressing a model of ours frees
/// nothing for the next. A critical or unreadable level lets nothing be
/// compressed.
pub(super) fn room(pages: Pages, page_bytes: u64, ours: u64, pressure: Option<u32>) -> Room {
    let untouched = pages.free.saturating_sub(pages.read_ahead) + pages.file + pages.purgeable;
    let others = (pages.programs.saturating_sub(pages.purgeable) * page_bytes).saturating_sub(ours);
    Room {
        untouched: untouched * page_bytes,
        by_compressing: match pressure {
            Some(1 | 2) => others / 2,
            _ => 0,
        },
        short: pressure.is_some_and(|level| level > 1),
    }
}

/// This Mac's room now, or `None` where the kernel does not say.
#[cfg(target_os = "macos")]
pub(super) fn room_now(ours: u64) -> Option<Room> {
    let (pages, page_bytes) = kernel::pages()?;
    Some(room(pages, page_bytes, ours, kernel::pressure()))
}

/// This node's processes, asked from any of them: the node itself, and those it
/// started, which its models run in.
#[cfg(target_os = "macos")]
pub(super) fn our_processes() -> Vec<u32> {
    // SAFETY: reads a number the process always has.
    let parent = u32::try_from(unsafe { libc::getppid() }).unwrap_or(0);
    let me = std::process::id();
    // A model's process and the node that started it are the same program.
    let node = match (program_of(me), program_of(parent)) {
        (Some(ours), Some(its)) if ours == its => parent,
        _ => me,
    };
    let mut all = started_by(node);
    all.push(node);
    all
}

/// The path of the program `pid` runs, where the kernel says.
#[cfg(target_os = "macos")]
fn program_of(pid: u32) -> Option<Vec<u8>> {
    let mut path = vec![0u8; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
    // SAFETY: a buffer of the size named; the answer is the path's length, 0 or
    // below where there is none.
    let length = unsafe {
        libc::proc_pidpath(
            libc::pid_t::try_from(pid).ok()?,
            path.as_mut_ptr().cast(),
            u32::try_from(path.len()).ok()?,
        )
    };
    let length = usize::try_from(length).ok().filter(|n| *n > 0)?;
    path.truncate(length);
    Some(path)
}

#[cfg(target_os = "macos")]
fn started_by(node: u32) -> Vec<u32> {
    let mut children: [libc::pid_t; 64] = [0; 64];
    // SAFETY: a buffer of the size named; the answer is how many it wrote, or
    // below 0 where it could not.
    let found = unsafe {
        libc::proc_listchildpids(
            node as libc::pid_t,
            children.as_mut_ptr().cast(),
            std::mem::size_of_val(&children) as libc::c_int,
        )
    };
    let found = usize::try_from(found).unwrap_or(0).min(children.len());
    children[..found]
        .iter()
        .filter_map(|pid| u32::try_from(*pid).ok())
        .filter(|pid| *pid > 0)
        .collect()
}

#[cfg(target_os = "macos")]
mod kernel {
    use super::Pages;
    use std::sync::OnceLock;

    extern "C" {
        // The size the kernel counts in. A program built for Intel and run on
        // Apple silicon sees pages of its own (4 KB); the counts are in the
        // kernel's 16 KB ones.
        static vm_kernel_page_size: libc::vm_size_t;
    }

    pub(super) fn pages() -> Option<(Pages, u64)> {
        // Each call hands out another reference to the port: one is enough.
        static HOST: OnceLock<libc::mach_port_t> = OnceLock::new();
        // SAFETY: no arguments, and it cannot fail. Deprecated in `libc` for
        // the `mach2` crate only; `sysinfo` calls the same one.
        #[allow(deprecated)]
        let host = *HOST.get_or_init(|| unsafe { libc::mach_host_self() });
        // SAFETY: the buffer is a zeroed `vm_statistics64`, and `count` says how
        // many 32-bit words the kernel may write to it. The static is set by
        // the system's library before `main`.
        unsafe {
            let mut stat: libc::vm_statistics64 = std::mem::zeroed();
            let mut count = libc::HOST_VM_INFO64_COUNT;
            let answer = libc::host_statistics64(
                host,
                libc::HOST_VM_INFO64,
                (&mut stat as *mut libc::vm_statistics64).cast(),
                &mut count,
            );
            (answer == libc::KERN_SUCCESS).then(|| {
                let pages = Pages {
                    free: stat.free_count.into(),
                    read_ahead: stat.speculative_count.into(),
                    file: stat.external_page_count.into(),
                    programs: stat.internal_page_count.into(),
                    purgeable: stat.purgeable_count.into(),
                };
                (pages, vm_kernel_page_size as u64)
            })
        }
    }

    /// Any program may read this one on a Mac.
    pub(super) fn pressure() -> Option<u32> {
        let mut level: libc::c_int = 0;
        let mut size = std::mem::size_of_val(&level);
        // SAFETY: a name ending in 0, and a buffer of the size `size` says.
        let answer = unsafe {
            libc::sysctlbyname(
                c"kern.memorystatus_vm_pressure_level".as_ptr(),
                (&mut level as *mut libc::c_int).cast(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        (answer == 0).then(|| u32::try_from(level).ok()).flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    const PAGE: u64 = 16_384;

    /// The report's 16 GB Mac: 9 GB held by programs, 4 of file cache and free,
    /// the rest the kernel's and compressed. `sysinfo` called 13 GB available.
    fn reported() -> Pages {
        let gib = |n: f64| (n * GIB as f64 / PAGE as f64) as u64;
        Pages {
            free: gib(1.25),
            read_ahead: gib(0.25),
            file: gib(2.75),
            programs: gib(9.25),
            purgeable: gib(0.25),
        }
    }

    #[test]
    fn a_macs_programs_are_not_free_memory() {
        let got = room(reported(), PAGE, 0, Some(1));
        assert_eq!(got.untouched, 4 * GIB, "read-ahead pages count once");
        assert_eq!(got.by_compressing, 9 * GIB / 2);
        assert!(!got.short);

        // A 5 GB model of ours is not room for another.
        let mut loaded = reported();
        loaded.free = loaded.read_ahead;
        loaded.file = 0;
        loaded.programs += 5 * GIB / PAGE;
        let with = room(loaded, PAGE, 5 * GIB, Some(1));
        assert!(with.untouched <= GIB);
        assert_eq!(with.by_compressing, got.by_compressing);
    }

    #[test]
    fn a_mac_that_is_short_compresses_nothing_for_us() {
        let fine = room(reported(), PAGE, 0, Some(1)).by_compressing;
        // A loaded model's conversations go on at "warning", not at "critical".
        for (level, by_compressing) in [(2, fine), (4, 0)] {
            let got = room(reported(), PAGE, 0, Some(level));
            assert!(got.short);
            assert_eq!(
                (got.untouched, got.by_compressing),
                (4 * GIB, by_compressing)
            );
        }
        // A kernel that does not say is not taken for one that is fine.
        let silent = room(reported(), PAGE, 0, None);
        assert_eq!((silent.short, silent.by_compressing), (false, 0));
        // The counts are read one after another, and may disagree by a little.
        let torn = Pages {
            free: 10,
            read_ahead: 12,
            programs: 3,
            purgeable: 4,
            ..Pages::default()
        };
        assert_eq!(room(torn, PAGE, GIB, Some(1)).by_compressing, 0);
    }

    /// The counts and the level are there on a real Mac, and make sense.
    #[cfg(target_os = "macos")]
    #[test]
    fn this_mac_says_how_much_room_it_has() {
        let (pages, page_bytes) = kernel::pages().expect("the kernel's page counts");
        assert!(page_bytes == 4_096 || page_bytes == 16_384, "{page_bytes}");
        assert!(pages.free > 0 && pages.programs > 0, "{pages:?}");
        assert!(matches!(kernel::pressure(), Some(1 | 2 | 4)));
        assert!(our_processes().contains(&std::process::id()));
        assert!(program_of(std::process::id()).is_some());
        let room = room_now(0).unwrap();
        let all = pages.free + pages.file + pages.programs;
        assert!(room.untouched > 0 && room.untouched <= all * page_bytes);
    }
}
