//! Large memory pages are used while the machine has free ones, never waited for.
//!
//! The allocator (mimalloc) asks for 2 MB pages for everything big. Where the
//! kernel has none free it stops the thread that touched the memory and moves
//! other pages about until it has made one, or gives up and hands out 4 KB
//! after all: "an application requesting THP will stall on allocation failure
//! and directly reclaim pages and compact memory" (Linux
//! `admin-guide/mm/transhuge`, `defrag` = `madvise`, the kernel's default). A
//! computer that has been up for a while, its spare memory full of cached
//! files, has few: an 8B loading on the processor of one (WSL2, 16 GB) had the
//! kernel busy for 33 s over 8 threads against 11, 22,600 of 22,700 tries for
//! nothing, and took 5.4-5.5 s against 2.3 with large pages off.
//!
//! So before a large piece of memory is filled, the kernel's own list of free
//! blocks is read, and large pages are allowed where it covers the piece: there
//! they are the faster to fill (569 MB in 255 ms against 409-461). Replies and
//! prompts read weights on either as fast.
//!
//! A reply asks too, before its forwards ([`before_a_forward`]): a prompt's rows
//! and a card's answer are fresh memory as well. A 30B whose question of 1,780
//! tokens is read in 1.7 s took 4 to 20 s of it for some questions while
//! something else read many files (WSL2, 16 GB, 120 MB free, 3.7 GB of cached
//! files): the worker's thread stood 95% in the kernel, making large pages.
//!
//! Prior art: Redis turns them off for its process at the start
//! (`disable-thp`, the same `prctl`), as mimalloc does when told to
//! (`MIMALLOC_ALLOW_THP=0`); the kernel's `defrag` = `defer` is this rule for
//! the whole machine, and only its administrator's to set. None asks first.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Bytes filled so far with large pages allowed, and without.
static FILLED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// `bytes` of fresh memory are about to be filled: a weight, a layer of a saved
/// prompt. Allows this PROCESS large pages where that much lies free in blocks
/// of their size, and not where it does not, until the next call. Elsewhere
/// than on Linux it does nothing: no other system gives them unasked.
/// `SWARMLLM_LARGE_PAGES=always` leaves them allowed, the A/B.
pub(crate) fn before_filling(bytes: usize) {
    let bytes = bytes as u64;
    if let Some(allowed) = kernel::allow_while_free(bytes) {
        FILLED[usize::from(!allowed)].fetch_add(bytes, Ordering::Relaxed);
    }
}

/// The fresh memory one forward may touch here: a prompt piece's rows, a card's
/// answer on its way out, a cache that grows.
const A_FORWARD_FILLS: u64 = 256 << 20;

/// How long one look at the free list stands for the forwards after it. A look
/// takes 30 µs, and a small model writes a word in 2 ms.
const A_LOOK_STANDS: Duration = Duration::from_millis(100);

/// When a forward last looked.
static LOOKED: Mutex<Option<Instant>> = Mutex::new(None);

/// A forward is about to run: [`before_filling`]'s question for the memory it
/// may touch anew, asked again once the last answer is [`A_LOOK_STANDS`] old.
/// Asked by `pace::Step::begin`, which every forward passes.
pub(crate) fn before_a_forward() {
    let mut looked = LOOKED.lock().unwrap_or_else(|p| p.into_inner());
    if looked.is_some_and(|at| at.elapsed() < A_LOOK_STANDS) {
        return;
    }
    let first_without = {
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        kernel::allow_while_free(A_FORWARD_FILLS) == Some(false)
            && !SAID.swap(true, Ordering::Relaxed)
    };
    *looked = Some(Instant::now());
    if first_without {
        tracing::info!(
            "DIAG: few large memory pages are free — replies use small ones until there are more"
        );
    }
}

/// When a forward last looked, for the test that every one does.
#[cfg(test)]
pub(crate) fn last_look() -> Option<Instant> {
    *LOOKED.lock().unwrap_or_else(|p| p.into_inner())
}

/// The bytes [`before_filling`] allowed large pages, and those it did not.
pub(crate) fn filled() -> (u64, u64) {
    (
        FILLED[0].load(Ordering::Relaxed),
        FILLED[1].load(Ordering::Relaxed),
    )
}

/// Whether `bytes` may ask for large pages where `free` lie in free blocks of
/// their size: with as much again to spare, since other programs take from the
/// same blocks and so do this process's small pages.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn enough_are_free(free: u64, bytes: u64) -> bool {
    free / 2 >= bytes
}

/// Bytes free in blocks of `order` (2^order pages of `page` bytes) and larger,
/// from the text of `/proc/buddyinfo`: a line a zone, its free blocks counted
/// by order from 0. The node with the least, where memory is on several: any of
/// them may be the one a thread touches it from. `None` where it says nothing.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn free_in_blocks_of(buddyinfo: &str, order: usize, page: u64) -> Option<u64> {
    let mut nodes: std::collections::BTreeMap<&str, u64> = std::collections::BTreeMap::new();
    for line in buddyinfo.lines() {
        // "Node 0, zone   Normal  91987  38891 …"
        let mut words = line.split_whitespace();
        let (Some("Node"), Some(node), Some("zone"), Some(_)) =
            (words.next(), words.next(), words.next(), words.next())
        else {
            continue;
        };
        let free = words
            .enumerate()
            .skip(order)
            .filter_map(|(o, count)| Some(count.parse::<u64>().ok()?.saturating_mul(page << o)))
            .fold(0, u64::saturating_add);
        let of_the_node = nodes.entry(node).or_default();
        *of_the_node = of_the_node.saturating_add(free);
    }
    nodes.into_values().min()
}

#[cfg(target_os = "linux")]
mod kernel {
    use super::Mutex;
    use std::sync::OnceLock;

    /// Whether this process's large pages stand allowed: held while the switch
    /// is set, so what it says is what the kernel was told.
    pub(super) static ALLOWED: Mutex<bool> = Mutex::new(true);

    /// The size of a large page here, as the kernel counts blocks.
    pub(super) struct LargePage {
        bytes: u64,
        page: u64,
        order: usize,
    }

    /// `None` where this process leaves the matter alone: its owner switched
    /// them off for it already (`MIMALLOC_ALLOW_THP=0`, a service's settings) or
    /// asked for the old way, or this kernel gives none.
    pub(super) fn large_page() -> Option<&'static LargePage> {
        static HERE: OnceLock<Option<LargePage>> = OnceLock::new();
        HERE.get_or_init(|| {
            if std::env::var("SWARMLLM_LARGE_PAGES").as_deref() == Ok("always") || switched_off() {
                return None;
            }
            let said = |name: &str| {
                std::fs::read_to_string(format!("/sys/kernel/mm/transparent_hugepage/{name}")).ok()
            };
            if said("enabled")?.contains("[never]") {
                return None;
            }
            let bytes: u64 = said("hpage_pmd_size")?.trim().parse().ok()?;
            // SAFETY: reads one of the system's constants.
            let page = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).ok()?;
            let order = bytes.checked_div(page).filter(|n| n.is_power_of_two())?;
            Some(LargePage {
                bytes,
                page,
                order: order.trailing_zeros() as usize,
            })
        })
        .as_ref()
    }

    /// Whether this process's large pages are switched off, wholly or in part
    /// (since Linux 6.18 "except where advised" is an answer too), or the system
    /// will not say.
    pub(super) fn switched_off() -> bool {
        let none: libc::c_ulong = 0;
        // SAFETY: reads one flag of the calling process; takes no pointer.
        (unsafe { libc::prctl(libc::PR_GET_THP_DISABLE, none, none, none, none) }) != 0
    }

    /// Allow this process large pages or not: for memory it touches from now
    /// on, on every thread. What it holds stays as it is.
    pub(super) fn switch(allowed: &mut bool, allow: bool) {
        if *allowed == allow {
            return;
        }
        let (off, none): (libc::c_ulong, libc::c_ulong) = (libc::c_ulong::from(!allow), 0);
        // SAFETY: sets one flag of the calling process; takes no pointer.
        if unsafe { libc::prctl(libc::PR_SET_THP_DISABLE, off, none, none, none) } == 0 {
            *allowed = allow;
        }
    }

    /// Whether large pages are allowed for `bytes` now, having made it so;
    /// `None` where nothing was decided.
    pub(super) fn allow_while_free(bytes: u64) -> Option<bool> {
        let large = large_page()?;
        if bytes < large.bytes {
            return None;
        }
        let list = std::fs::read_to_string("/proc/buddyinfo").ok()?;
        let free = super::free_in_blocks_of(&list, large.order, large.page)?;
        let allow = super::enough_are_free(free, bytes);
        let mut allowed = ALLOWED.lock().unwrap_or_else(|p| p.into_inner());
        switch(&mut allowed, allow);
        Some(*allowed)
    }
}

#[cfg(not(target_os = "linux"))]
mod kernel {
    pub(super) fn allow_while_free(_bytes: u64) -> Option<bool> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIST: &str = "\
Node 0, zone      DMA      0      0      0      0      0      0      0      0      1      1      3 
Node 0, zone    DMA32   6257   3959   2701   1936   1308    971    660    396    408    197     45 
Node 0, zone   Normal  91987  38891  16245   8303   4859   2492   2169   1370    754    228      2 
";

    #[test]
    fn free_large_blocks_are_counted_from_their_order_up() {
        let mb = |n: u64| n << 20;
        let free = |text, order| free_in_blocks_of(text, order, 4096);
        // 2 MB blocks (order 9) and 4 MB ones, every zone: 1 + 197 + 228, 3 + 45 + 2.
        assert_eq!(free(LIST, 9), Some(mb(2 * 426 + 4 * 50)));
        assert_eq!(free(LIST, 10), Some(mb(4 * 50)));
        // Two nodes: the one with less.
        let two = format!("{LIST}Node 1, zone   Normal  9 9 9 9 9 9 9 9 9 7 0\n");
        assert_eq!(free(&two, 9), Some(mb(14)));
        // A kernel whose blocks never reach that size has none free.
        assert_eq!(free(LIST, 13), Some(0));
        assert_eq!(free("", 9), None);
        assert_eq!(free("Page block order: 9\n", 9), None);
    }

    #[test]
    fn large_pages_are_asked_for_only_where_twice_as_many_are_free() {
        assert!(enough_are_free(100, 50));
        assert!(!enough_are_free(100, 51));
        assert!(!enough_are_free(0, 1));
    }

    /// What was decided is what the kernel says of this process, both ways.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_kernel_is_told_what_was_decided() {
        // A machine that gives none, or a run told to leave them, decides nothing.
        if kernel::large_page().is_none() {
            return;
        }
        let mut allowed = kernel::ALLOWED.lock().unwrap_or_else(|p| p.into_inner());
        for allow in [false, true] {
            kernel::switch(&mut allowed, allow);
            assert_eq!((*allowed, kernel::switched_off()), (allow, !allow));
        }
    }
}
