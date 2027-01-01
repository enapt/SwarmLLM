//! Memory the host of a virtual machine took back while nobody used it, and
//! how much of it comes back when this computer asks.
//!
//! A host reclaims an idle guest's memory through a balloon: a driver in the
//! guest takes pages and hands them to the host. The guest's `MemAvailable`
//! then reads a few hundred MB on a machine of 8 GB, so the node offered a
//! model it holds whole room for 0 of its layers, although the pages come back
//! as soon as something needs them (field report, 2026-12-27: 5.5 GB held,
//! 384 MB returned within 4 s of 512 MB being touched).
//!
//! **Nothing in the guest says how much will come back**: the host decides, and
//! a full host gives nothing. So the node asks once in a while ([`learn`]) and
//! remembers how far down THIS host let its balloon go. What came back is free
//! memory then, and counts as that; what the host takes again later is counted
//! on to return ([`Learned::returnable_mb`]), never the balloon's size. The offer and
//! the planner's ceilings count it, as they count the memory of an idle model;
//! the admission that charges a load does not (`RamBudget::standing`): just
//! before it, the memory is asked back for real ([`fetch`]), and what does not
//! come refuses the load, as before.
//!
//! **Asking is taking**: a host returns memory to a guest that uses it. The ask
//! takes and touches [`STEP_MB`] at a time, never past [`LEFT_FREE_MB`] free,
//! waits while the balloon shrinks, and stops when it has stood still for
//! [`STILL_FOR`], or the machine needs the memory itself. What is "available" is
//! partly files that programs are using: where the machine has to read them
//! again, or begins to swap, the ask gives a step back, and another for as long
//! as that goes on, holds the rest and takes only what the host returns. A host
//! looks every ten seconds or so, and an ask that ended at the first pages out was
//! over in 1.1 s, unseen (field report, 2026-12-31).
//! **Never past what is free**: some hosts give only to a guest that has run
//! out, and v0.3.365 to .367 made such a shortage for them, "bounded" by the free
//! swap. A swap on a disk went from 441 MB to 0 within one step of 64, and the
//! kernel ended this program for it. No reading is fast enough to bound that.
//! Then it lets go of everything, and the load that follows takes the room.
//! Nothing else may run or load here meanwhile: it reads the same free memory.
//! An ask that only learns gives way to whatever comes
//! ([`learning_gives_way`]), one for a load to a request a loaded model takes
//! ([`asks_give_way`]); until it has, the memory it took counts as free
//! ([`taken_bytes`]), so nothing is refused for it.
//!
//! Where no host holds memory (every machine that is not such a guest) the
//! figures are 0 and nothing here runs.
//!
//! Prior art: none asks before a load. Ollama trusts `MemAvailable`, llama.cpp
//! reports all memory as free, the kubelet reads its working set. Linux counts
//! the balloon in `/proc/meminfo` since 6.15 (`Balloon:`), before it only as
//! pages in and out in `/proc/vmstat`; a virtio guest shrinks its own balloon
//! only when it is out of memory. The trap is that memory won by asking is not
//! reserved, which is why it is never charged against.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use swarmllm_types::HostAsked;

/// A balloon smaller than this is not asked about.
const WORTH_ASKING_MB: u64 = 512;

/// Taken at a time.
const STEP_MB: u64 = 64;

/// Free memory an ask never goes below: well above where Linux starts to swap
/// on a machine of a few GB (its low watermark, ~1 % of memory).
const LEFT_FREE_MB: u64 = 192;

/// Free memory under which an ask lets go of what it took at once: something
/// else is using the machine's last.
const NEEDED_ELSEWHERE_MB: u64 = 96;

/// The balloon has stopped giving when it has not shrunk for this long while
/// the ask could take no more. Proxmox moves a guest's balloon every 10 s.
const STILL_FOR: Duration = Duration::from_secs(12);

/// This much more of the machine swapped out, or read again after it was dropped
/// for want of memory, and the ask is taking what programs use: it steps back.
/// The second comes first. In a guest of the older page lists the swap then went
/// from 1,016 MB free to 650 in half a second, past any bound on it.
const BEGAN_TO_SWAP_MB: u64 = 8;
const READ_AGAIN_MB: u64 = 32;

/// How long a step back has to show, before the next.
const SETTLES_IN: Duration = Duration::from_secs(1);

/// More of the machine swapped out than this, and the ask ends.
const MOST_SWAPPED_MB: u64 = 64;

/// The longest an ask for a request lasts, and one that only learns.
const FETCH_LIMIT: Duration = Duration::from_secs(60);
const LEARN_LIMIT: Duration = Duration::from_secs(180);

/// The balloon moves by a little on its own: less than this is no answer.
const AN_ANSWER_MB: u64 = 16;

/// How long what the host returned is counted on.
const COUNTED_FOR: Duration = Duration::from_secs(6 * 3600);

/// How soon a host that may give more is asked again, where memory is missing:
/// it gave something, or the last ask was cut short. Twice as long after each
/// ask in a row that brought nothing: every one may push pages out to the swap.
const ASK_FOR_MORE_AFTER: Duration = Duration::from_secs(600);

/// The machine as an ask reads it, in MB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Reading {
    total_mb: u64,
    available_mb: u64,
    /// What the host holds of this machine's memory.
    held_mb: u64,
    swap_free_mb: u64,
    /// Files dropped for want of memory and read again since the machine started
    /// (0 where the kernel does not say).
    read_again_mb: u64,
}

/// The last step back of an ask: the most it holds from then on beside what the
/// host returns, and the machine as it was.
#[derive(Debug, Clone, Copy)]
struct SteppedBack {
    most_mb: u64,
    held_mb: u64,
    swapped_mb: u64,
    read_again_mb: u64,
    at: Duration,
}

/// What an ask works on: the machine, or a test's.
trait Guest {
    fn read(&mut self) -> Option<Reading>;
    /// Take and touch `mb` more; false where that failed.
    fn take(&mut self, mb: u64) -> bool;
    /// Let go of what was taken last.
    fn give_back(&mut self);
    fn wait(&mut self, how_long: Duration);
    fn elapsed(&self) -> Duration;
    /// Something else needs the machine's memory now.
    fn interrupted(&self) -> bool;
}

/// How an ask ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ended {
    /// All that was asked for came back.
    Enough,
    /// The host stopped giving.
    StoodStill,
    /// The same, to an ask that held less than was available: the rest was in use.
    StoodStillInUse,
    /// The machine went on swapping.
    Swapping,
    OutOfTime,
    /// Something else needs the machine's last memory.
    NeededElsewhere,
    /// Work came, and the ask gives way to it; or nobody waits for the load any
    /// more.
    Interrupted,
    /// The machine could not be read any more, or refused the memory.
    Failed,
}

impl Ended {
    /// As the swarm is told (`HostAsked::ended`).
    fn name(self) -> &'static str {
        match self {
            Self::Enough => "enough",
            Self::StoodStill => "stood_still",
            Self::StoodStillInUse => "stood_still_in_use",
            Self::Swapping => "swapping",
            Self::OutOfTime => "out_of_time",
            Self::NeededElsewhere => "needed_elsewhere",
            Self::Interrupted => "interrupted",
            Self::Failed => "failed",
        }
    }
}

/// What came of an ask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Returned {
    mb: u64,
    /// What the host held before.
    held_mb: u64,
    /// What the host still held then.
    left_mb: u64,
    /// How long the ask lasted, and when the last of it came.
    took: Duration,
    came_in: Duration,
    /// How much the machine's total grew by meanwhile.
    total_grew_mb: u64,
    /// What the ask still held as it ended, for the host to see.
    showed_mb: u64,
    ended: Ended,
}

/// Ask for `want_mb` of what the host holds. `None` where the machine cannot be
/// read: nothing was asked, and nothing is known.
fn ask(guest: &mut impl Guest, want_mb: u64, limit: Duration) -> Option<Returned> {
    let first = guest.read()?;
    // Short: what it holds is the machine's last free memory, and another
    // program may want it at any moment.
    const LOOK_EVERY: Duration = Duration::from_millis(50);
    let mut least_held = first.held_mb;
    // What it held when it last gave.
    let mut gave_at = first.held_mb;
    let mut total_mb = first.total_mb;
    let mut came_in = Duration::ZERO;
    let mut still = Duration::ZERO;
    let mut taken_mb = 0;
    let mut stepped_back: Option<SteppedBack> = None;
    let ended = loop {
        let Some(now) = guest.read() else {
            break Ended::Failed;
        };
        if now.held_mb < least_held {
            least_held = now.held_mb;
            total_mb = now.total_mb;
        }
        if gave_at.saturating_sub(now.held_mb) >= AN_ANSWER_MB {
            gave_at = now.held_mb;
            came_in = guest.elapsed();
            still = Duration::ZERO;
        }
        if first.held_mb.saturating_sub(least_held) >= want_mb {
            break Ended::Enough;
        }
        let swapped_mb = first.swap_free_mb.saturating_sub(now.swap_free_mb);
        if swapped_mb > MOST_SWAPPED_MB {
            break Ended::Swapping;
        }
        let read_again_mb = now.read_again_mb.saturating_sub(first.read_again_mb);
        let (swapped_then, read_then, settled) = stepped_back.map_or((0, 0, true), |b| {
            (
                b.swapped_mb,
                b.read_again_mb,
                guest.elapsed() >= b.at + SETTLES_IN,
            )
        });
        let in_use = swapped_mb >= swapped_then + BEGAN_TO_SWAP_MB
            || read_again_mb >= read_then + READ_AGAIN_MB;
        if in_use && settled {
            guest.give_back();
            taken_mb = u64::saturating_sub(taken_mb, STEP_MB);
            stepped_back = Some(SteppedBack {
                most_mb: taken_mb,
                held_mb: now.held_mb,
                swapped_mb,
                read_again_mb,
                at: guest.elapsed(),
            });
        }
        let may_hold_mb = stepped_back.map_or(u64::MAX, |b| {
            b.most_mb + b.held_mb.saturating_sub(now.held_mb)
        });
        if now.available_mb < NEEDED_ELSEWHERE_MB {
            break Ended::NeededElsewhere;
        }
        if guest.elapsed() >= limit {
            break Ended::OutOfTime;
        }
        if guest.interrupted() {
            break Ended::Interrupted;
        }
        if now.available_mb >= LEFT_FREE_MB + STEP_MB && taken_mb + STEP_MB <= may_hold_mb {
            if !guest.take(STEP_MB) {
                break Ended::Failed;
            }
            taken_mb += STEP_MB;
        } else if still >= STILL_FOR {
            break match stepped_back {
                None => Ended::StoodStill,
                Some(_) => Ended::StoodStillInUse,
            };
        } else {
            guest.wait(LOOK_EVERY);
            still += LOOK_EVERY;
        }
    };
    Some(Returned {
        mb: first.held_mb.saturating_sub(least_held),
        held_mb: first.held_mb,
        left_mb: least_held,
        took: guest.elapsed(),
        came_in,
        total_grew_mb: total_mb.saturating_sub(first.total_mb),
        showed_mb: taken_mb,
        ended,
    })
}

/// What this machine's host has shown it returns.
#[derive(Debug, Clone, Copy)]
struct Learned {
    /// It held this much of the machine's memory when asked, and let it come
    /// down to that: what it holds between the two came back once.
    from_mb: u64,
    down_to_mb: u64,
    /// How long after this ask the next one may come, and how many in a row
    /// brought nothing.
    ask_again_after: Duration,
    in_vain: u32,
    /// What a GiB of it took.
    ms_per_gib: u32,
    /// The machine's total leaves out what its host holds: a virtio guest's
    /// does unless it may take memory back when it runs out, and so do
    /// Hyper-V's and Xen's. Seen as the memory came.
    outside_total: bool,
    asked_at: Instant,
}

impl Learned {
    /// What is known after an ask that `got`, and `before` it. Only a host that
    /// was given the time and stopped ([`Ended::StoodStill`], or out of time)
    /// takes back what an earlier ask showed; an ask answered in full, or cut
    /// short by this machine's own doings, does not, nor one whose memory was all
    /// in use: it had given everything back, and its host saw no need. Nor does
    /// one that began where the earlier one ended: what came then has not been
    /// taken again.
    fn after(before: Option<Self>, got: Returned, now: Instant) -> Self {
        let stopped = match got.ended {
            Ended::StoodStill | Ended::OutOfTime => true,
            Ended::StoodStillInUse => got.showed_mb >= STEP_MB,
            _ => false,
        };
        let earlier = before.filter(|b| {
            let goes_on = got.held_mb < b.down_to_mb + STEP_MB && got.mb >= STEP_MB;
            (!stopped || goes_on) && now.saturating_duration_since(b.asked_at) < COUNTED_FOR
        });
        let in_vain = match got.ended {
            // Cut short before it could cost or show anything.
            Ended::Interrupted => before.map_or(0, |b| b.in_vain),
            _ if got.mb >= STEP_MB => 0,
            _ => before.map_or(0, |b| b.in_vain).saturating_add(1),
        };
        let ask_again_after = match got.ended {
            // All that was free was held out to it for its time: it has none.
            Ended::StoodStill | Ended::OutOfTime if got.mb < STEP_MB => COUNTED_FOR,
            _ => ASK_FOR_MORE_AFTER
                .saturating_mul(1 << in_vain.saturating_sub(1).min(8))
                .min(COUNTED_FOR),
        };
        let ms = got.came_in.as_millis() as u64;
        Self {
            from_mb: earlier.map_or(got.held_mb, |b| b.from_mb.max(got.held_mb)),
            down_to_mb: earlier.map_or(got.left_mb, |b| b.down_to_mb.min(got.left_mb)),
            ask_again_after,
            in_vain,
            ms_per_gib: match got.mb {
                0 => before.map_or(0, |b| b.ms_per_gib),
                mb => u32::try_from(ms.saturating_mul(1024) / mb).unwrap_or(u32::MAX),
            },
            outside_total: match got.mb {
                0 => before.is_some_and(|b| b.outside_total),
                mb => got.total_grew_mb * 2 >= mb,
            },
            asked_at: now,
        }
    }

    /// What of the `held_mb` the host holds now it can be counted on to return
    /// for a load: what came back before, as far as it comes in the time a load
    /// waits for it ([`FETCH_LIMIT`]).
    fn returnable_mb(&self, held_mb: u64, now: Instant) -> u64 {
        if now.saturating_duration_since(self.asked_at) >= COUNTED_FOR {
            return 0;
        }
        let in_time = (FETCH_LIMIT.as_millis() as u64 * 1024)
            .checked_div(self.ms_per_gib.into())
            .unwrap_or(u64::MAX);
        let came_back_once = held_mb.min(self.from_mb).saturating_sub(self.down_to_mb);
        match came_back_once.min(in_time) {
            // The host's own small moves are no memory to plan with.
            little if little < STEP_MB => 0,
            mb => mb,
        }
    }

    /// Is the host to be asked again, where memory is missing?
    fn asked_long_ago(&self, now: Instant) -> bool {
        now.saturating_duration_since(self.asked_at) >= self.ask_again_after
    }
}

static LEARNED: Mutex<Option<Learned>> = Mutex::new(None);

static LAST_ASK: Mutex<Option<HostAsked>> = Mutex::new(None);

/// How this node's last ask of its host went, as it tells the swarm
/// (`NodeCapability::host_asked`): the only way to read a far computer's.
/// `None` on every machine that never asked.
pub(crate) fn last_ask() -> Option<HostAsked> {
    LAST_ASK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// One ask at a time: two would count each other's memory.
static ASKING: Mutex<()> = Mutex::new(());

/// Bytes an ask holds now, to be let go of.
static TAKEN: AtomicU64 = AtomicU64::new(0);

/// An ask that only learns is running, and whether it should end now. The
/// second is cleared by the ask as it ends, never as it begins: a request to
/// end is not lost to one that is just starting.
static LEARNING: AtomicBool = AtomicBool::new(false);
static STOP_LEARNING: AtomicBool = AtomicBool::new(false);

/// The same for an ask for a load.
static FETCHING: AtomicBool = AtomicBool::new(false);
static STOP_FETCHING: AtomicBool = AtomicBool::new(false);

/// One of the two pairs, for as long as its ask runs, however that ends.
struct Under(&'static AtomicBool, &'static AtomicBool);

impl Under {
    /// `None` where one runs already.
    fn way(running: &'static AtomicBool, stop: &'static AtomicBool) -> Option<Self> {
        (!running.swap(true, Ordering::SeqCst)).then_some(Self(running, stop))
    }
}

impl Drop for Under {
    fn drop(&mut self) {
        self.1.store(false, Ordering::SeqCst);
        self.0.store(false, Ordering::SeqCst);
    }
}

/// Tell the ask `running` to `stop`, and wait until its memory is free again.
/// It lets go within a step or a look; no request is held for longer.
async fn end(running: &AtomicBool, stop: &AtomicBool) {
    const AT_MOST: Duration = Duration::from_secs(3);
    let began = Instant::now();
    while running.load(Ordering::SeqCst) && began.elapsed() < AT_MOST {
        stop.store(true, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

fn learned() -> Option<Learned> {
    *LEARNED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// What this machine's host holds of its memory and can be counted on to return.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct HostsMemory {
    pub(crate) returnable_mb: u64,
    /// The part of it this machine's total leaves out.
    pub(crate) outside_total_mb: u64,
    /// What fetching a GiB of it adds to a load, ms.
    pub(crate) ms_per_gib: u32,
}

/// All 0 on every machine whose host holds none, without a look at the machine
/// where the host was never asked.
pub(crate) fn hosts_memory() -> HostsMemory {
    let Some(l) = learned() else {
        return HostsMemory::default();
    };
    match l.returnable_mb(held_mb(), Instant::now()) {
        0 => HostsMemory::default(),
        mb => HostsMemory {
            returnable_mb: mb,
            outside_total_mb: if l.outside_total { mb } else { 0 },
            ms_per_gib: l.ms_per_gib,
        },
    }
}

/// `ms_per_gib` of a model's load, with what fetching its memory first takes.
pub(crate) fn with_the_wait(load_ms_per_gib: Option<u32>) -> Option<u32> {
    load_ms_per_gib.map(|ms| ms.saturating_add(hosts_memory().ms_per_gib))
}

/// Memory an ask of this process holds for the moment: free to everybody else,
/// who counts it so (`machine_memory`).
pub(super) fn taken_bytes() -> u64 {
    TAKEN.load(Ordering::Acquire)
}

/// May the host be asked for more, where memory is missing: it holds enough to
/// matter, and it was not asked lately?
pub(crate) fn time_to_learn() -> bool {
    learned().is_none_or(|l| l.asked_long_ago(Instant::now())) && held_mb() >= WORTH_ASKING_MB
}

/// An ask is due and waits for the models in use here: said once, until it begins.
static WAITS: AtomicBool = AtomicBool::new(false);

/// The host is to be asked for `want_mb`, and cannot be yet: a model is in use here.
pub(crate) fn waits_for_the_models(want_mb: u64) {
    if !WAITS.swap(true, Ordering::Relaxed) {
        tracing::info!(
            held_mb = held_mb(),
            want_mb,
            "This computer is a virtual machine whose host holds part of its memory — it will be \
             asked for it once no model has been in use here for a few minutes"
        );
    }
}

/// Ask for `want_mb` to learn what comes, on a thread of its own, and give it
/// up again: at once when `busy` says so or [`learning_gives_way`] is called.
/// One already running is left to finish.
pub(crate) fn learn(want_mb: u64, busy: impl Fn() -> bool + Send + 'static) {
    let Some(under_way) = Under::way(&LEARNING, &STOP_LEARNING) else {
        return;
    };
    let stop = move || STOP_LEARNING.load(Ordering::SeqCst) || busy();
    let started = on_its_own_thread(move || {
        let _until_it_ends = under_way;
        ask_this_machine(want_mb, LEARN_LIMIT, stop, "to know what it returns")
    });
    drop(started);
}

/// End an ask that only learns: what everything that wants a model here does
/// first. Returns at once where none runs.
pub(crate) async fn learning_gives_way() {
    end(&LEARNING, &STOP_LEARNING).await;
}

/// End every ask: what a request does that a LOADED model takes now. Its worker
/// reads the machine's free memory for itself, and would refuse it; the load
/// the ask was for is judged by what has come.
pub(crate) async fn asks_give_way() {
    learning_gives_way().await;
    end(&FETCHING, &STOP_FETCHING).await;
}

/// Ask for `want_mb` for a model about to load. MB that came back. A caller
/// that stops waiting ends the ask, and so does [`asks_give_way`].
pub(crate) async fn fetch(want_mb: u64) -> u64 {
    struct NobodyWaits(Arc<AtomicBool>);
    impl Drop for NobodyWaits {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    // One that learns would hold this load for minutes.
    learning_gives_way().await;
    let Some(under_way) = Under::way(&FETCHING, &STOP_FETCHING) else {
        return 0;
    };
    let over = Arc::new(AtomicBool::new(false));
    let _waits = NobodyWaits(over.clone());
    let stop = move || over.load(Ordering::Acquire) || STOP_FETCHING.load(Ordering::SeqCst);
    on_its_own_thread(move || {
        let _until_it_ends = under_way;
        ask_this_machine(want_mb, FETCH_LIMIT, stop, "for a model about to load")
    })
    .await
    .unwrap_or(0)
}

/// Runs `ask` on a thread the runtime does not wait for: a node that is stopped
/// in the middle of one ends at once.
fn on_its_own_thread(
    ask: impl FnOnce() -> u64 + Send + 'static,
) -> tokio::sync::oneshot::Receiver<u64> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    let spawned = std::thread::Builder::new()
        .name("ask-the-host".into())
        .spawn(move || tx.send(ask()));
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "Could not start asking this computer's host for memory");
    }
    rx
}

fn ask_this_machine(
    want_mb: u64,
    limit: Duration,
    stop: impl Fn() -> bool + Send + 'static,
    why: &str,
) -> u64 {
    // Never waited for: the other would be waited for by whoever ends this one.
    let _one = match ASKING.try_lock() {
        Ok(one) => one,
        Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return 0,
    };
    let held_before_mb = held_mb();
    let want_mb = want_mb.min(held_before_mb);
    if want_mb == 0 {
        return 0;
    }
    // Said as it begins too: an ask may last minutes, and a log read meanwhile
    // looked like that of a machine that never asks (field report 2026-12-31).
    WAITS.store(false, Ordering::Relaxed);
    tracing::info!(
        held_mb = held_before_mb,
        want_mb,
        at_most_s = limit.as_secs(),
        "This computer is a virtual machine whose host holds part of its memory — asking for it \
         back {why}"
    );
    let before = last_ask();
    let say = |now: Option<HostAsked>| {
        *LAST_ASK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = now;
    };
    say(Some(HostAsked {
        held_mb: held_before_mb,
        wanted_mb: want_mb,
        ended: "asking".into(),
        ..HostAsked::default()
    }));
    let mut machine = ThisMachine::new(stop);
    let got = ask(&mut machine, want_mb, limit);
    drop(machine);
    let Some(got) = got else {
        say(before);
        return 0;
    };
    say(Some(HostAsked {
        held_mb: held_before_mb,
        wanted_mb: want_mb,
        returned_mb: got.mb,
        took_s: got.took.as_secs(),
        ended: got.ended.name().into(),
    }));
    let now = Learned::after(learned(), got, Instant::now());
    *LEARNED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(now);
    tracing::info!(
        held_before_mb,
        want_mb,
        returned_mb = got.mb,
        took_ms = got.took.as_millis() as u64,
        ended = ?got.ended,
        "This computer is a virtual machine whose host holds part of its memory — asked for it \
         back {why}"
    );
    got.mb
}

/// The machine this node runs on.
struct ThisMachine {
    began: Instant,
    taken: Vec<memmap2::MmapMut>,
    stop: Box<dyn Fn() -> bool + Send>,
}

impl ThisMachine {
    fn new(stop: impl Fn() -> bool + Send + 'static) -> Self {
        Self {
            began: Instant::now(),
            taken: Vec::new(),
            stop: Box::new(stop),
        }
    }
}

impl Drop for ThisMachine {
    fn drop(&mut self) {
        while !self.taken.is_empty() {
            self.give_back();
        }
    }
}

impl Guest for ThisMachine {
    fn read(&mut self) -> Option<Reading> {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        // What this process may use, a container's limit included, and
        // without what this ask holds.
        let memory = super::machine_memory::machine_memory_beside_an_ask()?;
        Some(Reading {
            total_mb: memory.total_bytes >> 20,
            available_mb: memory.available_bytes >> 20,
            held_mb: held_mb(),
            swap_free_mb: meminfo_mb(&meminfo, "SwapFree")?,
            read_again_mb: read_again_by(
                &std::fs::read_to_string("/proc/vmstat").unwrap_or_default(),
            ),
        })
    }

    /// Mapped on its own, so that letting go returns it at once and leaves
    /// nothing behind in the process's own heap.
    fn take(&mut self, mb: u64) -> bool {
        let Ok(mut map) = memmap2::MmapMut::map_anon((mb << 20) as usize) else {
            return false;
        };
        // A page is the machine's only once something is written to it.
        for some in map.chunks_mut(1 << 20) {
            if self.interrupted() {
                break;
            }
            for page in some.chunks_mut(4096) {
                page[0] = 1;
            }
        }
        TAKEN.fetch_add(map.len() as u64, Ordering::AcqRel);
        self.taken.push(map);
        true
    }

    fn give_back(&mut self) {
        if let Some(map) = self.taken.pop() {
            let bytes = map.len() as u64;
            drop(map);
            TAKEN.fetch_sub(bytes, Ordering::AcqRel);
        }
    }

    fn wait(&mut self, how_long: Duration) {
        let began = Instant::now();
        while began.elapsed() < how_long && !self.interrupted() {
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn elapsed(&self) -> Duration {
        self.began.elapsed()
    }

    fn interrupted(&self) -> bool {
        (self.stop)()
    }
}

/// MB of this machine's memory its host holds through a balloon; 0 where none
/// does, or where it cannot be read (only Linux says).
pub(crate) fn held_mb() -> u64 {
    if !cfg!(target_os = "linux") {
        return 0;
    }
    let read = |path| std::fs::read_to_string(path).unwrap_or_default();
    held_by(&read("/proc/meminfo"), || read("/proc/vmstat"))
}

/// One counter of `/proc/vmstat`; `name` ends in a space.
fn vmstat_count(vmstat: &str, name: &str) -> Option<u64> {
    vmstat
        .lines()
        .find_map(|l| l.strip_prefix(name)?.trim().parse().ok())
}

/// MB of files dropped and read again since the machine started, off
/// `/proc/vmstat` (one figure with anonymous memory's before Linux 5.9).
fn read_again_by(vmstat: &str) -> u64 {
    if !pages_are_4k() {
        return 0;
    }
    vmstat_count(vmstat, "workingset_refault_file ")
        .or_else(|| vmstat_count(vmstat, "workingset_refault "))
        .map_or(0, |pages| pages * 4 / 1024)
}

/// [`held_mb`] off the text of the two files.
fn held_by(meminfo: &str, vmstat: impl FnOnce() -> String) -> u64 {
    if let Some(mb) = meminfo_mb(meminfo, "Balloon") {
        return mb;
    }
    // Before 6.15: pages of 4 KiB that went to the host and came back, since
    // the start. Kernels with other page sizes are left out.
    if meminfo_mb(meminfo, "MemTotal").is_none() || !pages_are_4k() {
        return 0;
    }
    let vmstat = vmstat();
    let pages = |name| vmstat_count(&vmstat, name);
    match (pages("balloon_inflate "), pages("balloon_deflate ")) {
        (Some(took), Some(gave)) => took.saturating_sub(gave) * 4 / 1024,
        _ => 0,
    }
}

fn pages_are_4k() -> bool {
    #[cfg(unix)]
    // SAFETY: `sysconf` reads a constant and touches no memory of ours.
    return unsafe { libc::sysconf(libc::_SC_PAGESIZE) } == 4096;
    #[cfg(not(unix))]
    false
}

/// A figure of `/proc/meminfo`, in MB.
fn meminfo_mb(meminfo: &str, name: &str) -> Option<u64> {
    let rest = meminfo
        .lines()
        .find_map(|l| l.strip_prefix(name)?.strip_prefix(':'))?;
    let kb: u64 = rest.trim().strip_suffix("kB")?.trim().parse().ok()?;
    Some(kb / 1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A guest whose host returns `per_second` MB a second, `willing` in all,
    /// once the guest has less than `presses_at` MB free.
    #[derive(Debug)]
    struct Vm {
        free: u64,
        held: u64,
        willing: u64,
        per_second: u64,
        swap_free: u64,
        /// Swapped out by each step taken past this much.
        swaps: u64,
        swaps_past: u64,
        /// Of what is free, this much is files in use: with less left, 20 MB are
        /// read again at every look.
        files_in_use: u64,
        read_again: u64,
        /// It looks at its guest only every so often.
        looks_every: Duration,
        taken: u64,
        least_free: u64,
        /// The total leaves out what the host holds.
        total_shrinks: bool,
        clock: Duration,
        stop_at: Option<Duration>,
        /// Its balloon shrinks by 1 MB at each look, for this many.
        drifts: u64,
    }

    impl Vm {
        /// The field report's: 8 GB, 388 MB available, 5.5 GB held.
        fn reported(willing: u64) -> Self {
            Self {
                free: 388,
                held: 5538,
                willing,
                per_second: 100,
                swap_free: 1024,
                swaps: 0,
                swaps_past: 0,
                files_in_use: 0,
                read_again: 0,
                looks_every: Duration::ZERO,
                taken: 0,
                least_free: 388,
                total_shrinks: false,
                clock: Duration::ZERO,
                stop_at: None,
                drifts: 0,
            }
        }
    }

    impl Guest for Vm {
        fn read(&mut self) -> Option<Reading> {
            if self.free < self.files_in_use {
                self.read_again += 20;
            }
            Some(Reading {
                total_mb: 7997 - self.held * u64::from(self.total_shrinks),
                available_mb: self.free,
                held_mb: self.held,
                swap_free_mb: self.swap_free,
                read_again_mb: self.read_again,
            })
        }
        fn take(&mut self, mb: u64) -> bool {
            self.free -= mb;
            self.taken += mb;
            if self.taken > self.swaps_past {
                self.swap_free -= self.swaps;
            }
            self.least_free = self.least_free.min(self.free);
            true
        }
        fn give_back(&mut self) {
            let mb = self.taken.min(STEP_MB);
            self.free += mb;
            self.taken -= mb;
        }
        fn wait(&mut self, how_long: Duration) {
            self.clock += how_long;
            if self.clock < self.looks_every {
                return;
            }
            let back = (self.per_second * how_long.as_millis() as u64 / 1000).min(self.willing);
            self.willing -= back;
            let back = back + u64::from(self.drifts > 0);
            self.drifts = self.drifts.saturating_sub(1);
            self.held -= back;
            self.free += back;
        }
        fn elapsed(&self) -> Duration {
            self.clock
        }
        fn interrupted(&self) -> bool {
            self.stop_at.is_some_and(|at| self.clock >= at)
        }
    }

    #[test]
    fn a_host_that_returns_memory_is_asked_until_there_is_enough() {
        let mut vm = Vm::reported(5000);
        let got = ask(&mut vm, 3000, LEARN_LIMIT).unwrap();
        assert_eq!(got.ended, Ended::Enough);
        assert!((3000..3100).contains(&got.mb), "{got:?}");
        assert!((29..=32).contains(&got.took.as_secs()), "{got:?}");
        // Never past the memory the machine needs to go on.
        assert!(vm.least_free >= LEFT_FREE_MB, "{}", vm.least_free);
    }

    /// A full host gives nothing, and the ask gives up after twelve seconds.
    #[test]
    fn a_host_that_keeps_it_is_not_waited_for() {
        let mut vm = Vm::reported(0);
        let got = ask(&mut vm, 3000, FETCH_LIMIT).unwrap();
        assert_eq!((got.mb, got.ended), (0, Ended::StoodStill));
        assert_eq!(got.took, STILL_FOR);
        assert!(vm.taken <= 388 - LEFT_FREE_MB, "{} taken", vm.taken);

        // One that gives a part of it is worth that part.
        let got = ask(&mut Vm::reported(1000), 3000, FETCH_LIMIT).unwrap();
        assert_eq!((got.mb, got.ended), (1000, Ended::StoodStill));
        // The wait for more is no part of what it took to come.
        assert_eq!(
            (got.came_in + STILL_FOR, got.came_in.as_secs()),
            (got.took, 10)
        );
    }

    /// Whatever the host does, an ask leaves the machine memory to go on with.
    /// v0.3.365 to .367 went past it for hosts that give only to a guest that has run
    /// out, and in a real guest with its swap on a disk the kernel ended the node.
    #[test]
    fn no_ask_runs_the_machine_short() {
        for (willing, per_second, free) in [
            (0, 0, 388),
            (0, 0, 3000),
            (320, 150, 388),
            (5000, 20, 1200),
            (5000, 2000, 260),
            (5000, 100, 200),
        ] {
            let mut vm = Vm::reported(willing);
            (vm.free, vm.least_free, vm.per_second) = (free, free, per_second);
            let got = ask(&mut vm, 5000, LEARN_LIMIT).unwrap();
            assert!(
                vm.least_free >= free.min(LEFT_FREE_MB),
                "{willing} MB at {per_second} a second, {free} free: down to {} ({got:?})",
                vm.least_free
            );
            assert_eq!(vm.swap_free, 1024);
        }
    }

    /// A balloon that moves by itself is no host that gives: it does not keep an
    /// ask, and the memory it holds, waiting.
    #[test]
    fn a_balloon_that_drifts_has_not_answered() {
        let mut vm = Vm::reported(0);
        vm.drifts = 12;
        let got = ask(&mut vm, 3000, LEARN_LIMIT).unwrap();
        assert_eq!((got.ended, got.took), (Ended::StoodStill, STILL_FOR));
    }

    /// The field report of 2026-12-31: 1,102 MB available, most of it files, and
    /// the last of it cost pages in the swap. The ask was over in 1.1 s, before a
    /// host that looks every ten seconds had seen it.
    #[test]
    fn a_machine_that_begins_to_swap_holds_on_until_its_host_has_looked() {
        let reported = |willing| {
            let mut vm = Vm::reported(willing);
            (vm.free, vm.least_free, vm.held) = (1102, 1102, 5908);
            (vm.swaps, vm.swaps_past) = (20, 640);
            vm.looks_every = Duration::from_secs(10);
            vm
        };
        let mut vm = reported(700);
        let got = ask(&mut vm, 4000, LEARN_LIMIT).unwrap();
        assert!(got.mb >= 100 && got.took > vm.looks_every, "{got:?}");
        assert!(1024 - vm.swap_free <= MOST_SWAPPED_MB + 20, "{vm:?}");

        // Nothing came: over after the usual wait, a step given back meanwhile.
        let mut vm = reported(0);
        let got = ask(&mut vm, 4000, LEARN_LIMIT).unwrap();
        assert_eq!((got.ended, got.mb), (Ended::StoodStillInUse, 0));
        assert_eq!((got.took, vm.taken), (STILL_FOR, 640));
        assert_eq!(1024 - vm.swap_free, 20, "one step's worth, once");
    }

    /// The sign before the swap: files in use are dropped and read again. The ask
    /// goes back until that ends, and holds there for its host to see.
    #[test]
    fn an_ask_steps_back_until_the_files_in_use_fit_again() {
        let guest = |willing| {
            let mut vm = Vm::reported(willing);
            (vm.free, vm.least_free, vm.files_in_use) = (1102, 1102, 500);
            vm.looks_every = Duration::from_secs(10);
            vm
        };
        let mut vm = guest(0);
        let got = ask(&mut vm, 4000, LEARN_LIMIT).unwrap();
        assert_eq!((got.ended, got.mb), (Ended::StoodStillInUse, 0));
        assert!((500..500 + STEP_MB).contains(&vm.free), "{vm:?}");
        assert!(vm.least_free > 300, "{vm:?}");
        assert_eq!(vm.swap_free, 1024);

        // What comes is taken, and the files keep theirs.
        let mut vm = guest(900);
        let got = ask(&mut vm, 4000, LEARN_LIMIT).unwrap();
        assert_eq!((got.ended, got.mb), (Ended::StoodStillInUse, 900));
        assert!(vm.free >= 500, "{vm:?}");

        let vmstat = "workingset_refault_anon 9
workingset_refault_file 5120
";
        assert_eq!(read_again_by(vmstat), if pages_are_4k() { 20 } else { 0 });
        assert_eq!(read_again_by(""), 0);
    }

    #[test]
    fn an_ask_ends_where_the_machine_goes_on_swapping_or_the_time_is_up() {
        let mut vm = Vm::reported(5000);
        vm.swaps = 40;
        let got = ask(&mut vm, 3000, FETCH_LIMIT).unwrap();
        assert_eq!(got.ended, Ended::Swapping);
        assert!(got.mb >= STEP_MB, "only what came was taken: {got:?}");

        let mut vm = Vm::reported(5000);
        vm.swaps = MOST_SWAPPED_MB + 1;
        let got = ask(&mut vm, 3000, FETCH_LIMIT).unwrap();
        assert_eq!((got.ended, vm.taken), (Ended::Swapping, STEP_MB));

        let mut vm = Vm::reported(5000);
        vm.per_second = 20;
        let got = ask(&mut vm, 3000, FETCH_LIMIT).unwrap();
        assert_eq!((got.ended, got.took), (Ended::OutOfTime, FETCH_LIMIT));
        assert_eq!(got.mb, 1200);

        let mut vm = Vm::reported(5000);
        vm.stop_at = Some(Duration::from_secs(3));
        let got = ask(&mut vm, 3000, LEARN_LIMIT).unwrap();
        assert_eq!((got.ended, got.mb), (Ended::Interrupted, 300));
    }

    /// Something else needs the last of the memory: let go at once.
    #[test]
    fn an_ask_lets_go_where_the_machine_needs_its_last_memory() {
        let mut vm = Vm::reported(0);
        vm.free = NEEDED_ELSEWHERE_MB - 1;
        let got = ask(&mut vm, 3000, FETCH_LIMIT).unwrap();
        assert_eq!((got.ended, vm.taken), (Ended::NeededElsewhere, 0));
    }

    fn returned(mb: u64, left_mb: u64, secs: u64, ended: Ended) -> Returned {
        Returned {
            mb,
            held_mb: left_mb + mb,
            left_mb,
            took: Duration::from_secs(secs),
            came_in: Duration::from_secs(secs),
            total_grew_mb: 0,
            showed_mb: STEP_MB,
            ended,
        }
    }

    /// The report's machine gets 3,000 of 5,538 MB and no more: that is free
    /// memory now, not memory still to come. Only what the host takes again
    /// counts, never what it was asked for in vain.
    #[test]
    fn only_what_came_back_once_and_was_taken_again_is_counted_on() {
        let t0 = Instant::now();
        let got = returned(3000, 2538, 30, Ended::StoodStill);
        let first = Learned::after(None, got, t0);
        assert_eq!(first.ms_per_gib, 10_240);
        assert_eq!(first.returnable_mb(2538, t0), 0, "it is free already");
        assert_eq!(
            first.returnable_mb(2590, t0),
            0,
            "a small move of the host's"
        );
        assert_eq!(first.returnable_mb(5538, t0), 3000, "taken again");
        assert_eq!(first.returnable_mb(7000, t0), 3000, "and more than before");
        assert_eq!(first.returnable_mb(5538, t0 + COUNTED_FOR), 0);

        // Asked for less and given it: nothing against the deeper ask.
        let hour = t0 + Duration::from_secs(3600);
        let got = returned(500, 5038, 5, Ended::Enough);
        let second = Learned::after(Some(first), got, hour);
        assert_eq!(second.returnable_mb(5538, hour), 3000);
        // Coming short is, and nothing at all ends the offer.
        let got = returned(600, 4938, 6, Ended::StoodStill);
        let third = Learned::after(Some(second), got, hour);
        assert_eq!(third.returnable_mb(5538, hour), 600);
        let got = returned(0, 5538, 12, Ended::StoodStill);
        let none = Learned::after(Some(third), got, hour);
        assert_eq!(none.returnable_mb(5538, hour), 0);
        // Nor does it begin again when the host takes more.
        assert_eq!(none.returnable_mb(7000, hour), 0);
    }

    /// 320 MB, then 384 more from where that ended: the host has given 704.
    #[test]
    fn what_comes_ask_by_ask_adds_up() {
        let t0 = Instant::now();
        let later = t0 + ASK_FOR_MORE_AFTER;
        let first = Learned::after(None, returned(320, 5218, 24, Ended::StoodStill), t0);
        assert!(first.asked_long_ago(later), "it gave: asked again soon");
        let got = returned(384, 4834, 26, Ended::StoodStill);
        let second = Learned::after(Some(first), got, later);
        assert_eq!(second.returnable_mb(5538, later), 704);
        // It took it all again, and gives less now: that is the figure.
        let got = returned(100, 5438, 8, Ended::StoodStill);
        let third = Learned::after(Some(second), got, later);
        assert_eq!(third.returnable_mb(5538, later), 100);
    }

    /// Each ask may push pages out: one that brought nothing is not repeated at
    /// the same pace. The reported machine lost 216 of 873 MB of swap in 13 min.
    #[test]
    fn asks_in_vain_come_further_and_further_apart() {
        let mut now = Instant::now();
        let mut known = None;
        let mut waits = Vec::new();
        for _ in 0..7 {
            let l = Learned::after(known, returned(0, 5538, 1, Ended::Swapping), now);
            waits.push(l.ask_again_after.as_secs() / 60);
            now += l.ask_again_after;
            assert!(l.asked_long_ago(now));
            known = Some(l);
        }
        assert_eq!(waits, [10, 20, 40, 80, 160, 320, 360]);
        // Giving way to a request is no failure, and something that came ends it.
        let cut = Learned::after(known, returned(0, 5538, 0, Ended::Interrupted), now);
        assert_eq!(cut.in_vain, 7);
        let got = Learned::after(known, returned(200, 5338, 9, Ended::Swapping), now);
        assert_eq!((got.in_vain, got.ask_again_after), (0, ASK_FOR_MORE_AFTER));
    }

    /// An ask cut short by this machine's own doings says nothing against the
    /// host: what an earlier one showed stands, and it is asked again soon.
    #[test]
    fn an_ask_cut_short_takes_nothing_back() {
        let t0 = Instant::now();
        let shown = Learned::after(None, returned(3000, 2538, 30, Ended::StoodStill), t0);
        for ended in [
            Ended::Swapping,
            Ended::NeededElsewhere,
            Ended::Failed,
            Ended::Interrupted,
        ] {
            let cut = Learned::after(Some(shown), returned(0, 5538, 0, ended), t0);
            assert_eq!(cut.returnable_mb(5538, t0), 3000, "{ended:?}");
            let alone = Learned::after(None, returned(0, 5538, 0, ended), t0);
            assert_eq!(alone.returnable_mb(6500, t0), 0, "{ended:?}");
            assert!(alone.asked_long_ago(t0 + ASK_FOR_MORE_AFTER));
        }
        // One that cannot read the machine asked nothing.
        struct Unreadable;
        impl Guest for Unreadable {
            fn read(&mut self) -> Option<Reading> {
                None
            }
            fn take(&mut self, _: u64) -> bool {
                unreachable!("nothing is taken blindly")
            }
            fn give_back(&mut self) {}
            fn wait(&mut self, _: Duration) {}
            fn elapsed(&self) -> Duration {
                Duration::ZERO
            }
            fn interrupted(&self) -> bool {
                false
            }
        }
        assert_eq!(ask(&mut Unreadable, 3000, FETCH_LIMIT), None);
    }

    /// Files in use all over the machine: the ask gives back all it took, so the
    /// host sees no need and gives nothing. That is no refusal; one that saw a step
    /// held out to it for its time, and gave nothing, did refuse.
    #[test]
    fn an_ask_left_with_nothing_takes_nothing_back() {
        let t0 = Instant::now();
        let shown = Learned::after(None, returned(3000, 2908, 30, Ended::StoodStill), t0);
        let ask_again = |files_in_use| {
            let mut vm = Vm::reported(0);
            (vm.free, vm.least_free, vm.held) = (1102, 1102, 5908);
            vm.files_in_use = files_in_use;
            let got = ask(&mut vm, 4000, LEARN_LIMIT).unwrap();
            assert_eq!((got.ended, got.mb), (Ended::StoodStillInUse, 0));
            assert_eq!(got.showed_mb, vm.taken);
            (got.showed_mb, Learned::after(Some(shown), got, t0))
        };
        let (held, after) = ask_again(1200);
        assert_eq!((held, after.returnable_mb(5908, t0)), (0, 3000));
        assert_eq!(after.ask_again_after, ASK_FOR_MORE_AFTER);
        let (held, after) = ask_again(500);
        assert!(held >= STEP_MB);
        assert_eq!(after.returnable_mb(5908, t0), 0);
    }

    /// A host that moves 100 MB in ten seconds gives a load 600 in the minute it
    /// waits, however much three minutes of asking brought.
    #[test]
    fn a_slow_host_is_counted_on_for_what_comes_while_a_load_waits() {
        let t0 = Instant::now();
        let got = returned(1800, 3738, 180, Ended::OutOfTime);
        let l = Learned::after(None, got, t0);
        assert_eq!(l.returnable_mb(5538, t0), 600);
    }

    /// Asked again after six hours; after ten minutes where it gave something.
    #[test]
    fn a_host_is_asked_again_where_it_may_give_more() {
        let t0 = Instant::now();
        let learned = |ended| Learned::after(None, returned(500, 3000, 5, ended), t0);
        for ended in [Ended::Enough, Ended::Interrupted] {
            assert!(!learned(ended).asked_long_ago(t0));
            assert!(learned(ended).asked_long_ago(t0 + ASK_FOR_MORE_AFTER));
        }
        assert!(learned(Ended::StoodStill).asked_long_ago(t0 + ASK_FOR_MORE_AFTER));
        // One that was held out all there was, and gave nothing, is left alone.
        let none = Learned::after(None, returned(0, 3000, 12, Ended::StoodStill), t0);
        assert!(!none.asked_long_ago(t0 + ASK_FOR_MORE_AFTER));
        assert!(none.asked_long_ago(t0 + COUNTED_FOR));
    }

    /// Whether the machine's total leaves the balloon out is seen as it shrinks.
    #[test]
    fn a_total_that_leaves_the_balloon_out_is_noticed() {
        for shrinks in [false, true] {
            let mut vm = Vm::reported(5000);
            vm.total_shrinks = shrinks;
            let got = ask(&mut vm, 1000, FETCH_LIMIT).unwrap();
            let learned = Learned::after(None, got, Instant::now());
            assert_eq!(learned.outside_total, shrinks, "{got:?}");
        }
    }

    #[test]
    fn the_balloon_is_read_where_each_kernel_says_it() {
        let new = "MemTotal:        8189768 kB\nMemAvailable:     406516 kB\n\
                   Balloon:         5671600 kB\nSwapTotal:       1048572 kB\n";
        assert_eq!(held_by(new, || unreachable!("not needed")), 5538);
        assert_eq!(held_by("MemTotal: 1 kB\nBalloon:  0 kB\n", String::new), 0);
        #[cfg(target_arch = "x86_64")]
        #[cfg(unix)]
        {
            let old = "MemTotal:        8189768 kB\n";
            let vmstat = || "balloon_inflate 1500000\nballoon_deflate 200000\n".to_string();
            assert_eq!(held_by(old, vmstat), 5078);
            assert_eq!(held_by(old, || "pgfault 7\n".into()), 0);
        }
        assert_eq!(held_by("", String::new), 0);
    }

    /// What a real host does when asked, inside a virtual machine with a balloon
    /// (`~/swarmllm-gate-common/balloon_vm/vm.sh`): learn, let the host take the
    /// memory again, fetch it for a load, and give way to work in the middle.
    #[tokio::test]
    #[ignore = "needs a virtual machine whose host holds memory"]
    async fn this_machines_host_is_asked() {
        let env = |name: &str| std::env::var(name).ok()?.parse::<u64>().ok();
        let want = env("SWARMLLM_BALLOON_WANT_MB").unwrap_or(1000);
        let read = || ThisMachine::new(|| false).read().expect("readable");
        let idle = || async {
            while LEARNING.load(Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        };
        let before = read();
        eprintln!("before: {before:?}; time to learn: {}", time_to_learn());
        assert!(time_to_learn());

        // Work comes a second in: the memory is free again before it goes on.
        learn(want, || false);
        tokio::time::sleep(Duration::from_secs(1)).await;
        let (taken, during) = (taken_bytes() >> 20, read());
        let seen = super::super::machine_memory::machine_memory_mb().1;
        let began = Instant::now();
        learning_gives_way().await;
        let took = began.elapsed();
        eprintln!(
            "in the middle: {taken} MB taken, {} free, {seen} counted as free; gave way in \
             {took:?}; now {:?}",
            during.available_mb,
            read()
        );
        assert!(taken > 0 && seen + 150 >= before.available_mb);
        assert!(taken_bytes() == 0 && took < Duration::from_secs(2));

        learn(want, || false);
        idle().await;
        let (l, after) = (learned().unwrap(), read());
        eprintln!(
            "learned: {l:?}; now {after:?}; counted on {:?}",
            hosts_memory()
        );
        // What came back is free now, and nothing was pushed out for it.
        let came = before.held_mb - after.held_mb.min(before.held_mb);
        assert!(after.available_mb + 200 >= before.available_mb + came);
        assert!(before.swap_free_mb - after.swap_free_mb <= 2 * MOST_SWAPPED_MB);
        assert!(
            hosts_memory().returnable_mb <= 200,
            "it is free, not to come"
        );

        // The host takes it again; then it is counted on, and fetched.
        let waited = Instant::now();
        while came > 0 && held_mb() + 200 < before.held_mb {
            assert!(
                waited.elapsed() < Duration::from_secs(90),
                "never taken again"
            );
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        let (counted, idle_again) = (hosts_memory(), read());
        let got = fetch(counted.returnable_mb / 2).await;
        // A request a loaded model takes ends a load's ask in the middle too.
        let began = Instant::now();
        let (rest, ()) = tokio::join!(fetch(counted.returnable_mb), async {
            tokio::time::sleep(Duration::from_millis(500)).await;
            let taken = taken_bytes() >> 20;
            asks_give_way().await;
            eprintln!(
                "a fetch gave way: {taken} MB let go, after {:?}",
                began.elapsed()
            );
        });
        assert!(
            taken_bytes() == 0 && began.elapsed() < Duration::from_secs(2),
            "{rest}"
        );
        eprintln!(
            "taken again: {idle_again:?}; counted on {counted:?}, fetched {got}; now {:?}",
            read()
        );
        assert!(counted.returnable_mb <= came + 200);
        assert!(got >= counted.returnable_mb / 2);
    }

    /// On a machine that is no guest nothing is asked, and nothing is counted.
    #[tokio::test]
    async fn a_machine_without_a_balloon_is_left_alone() {
        if held_mb() > 0 {
            return;
        }
        assert_eq!(fetch(4096).await, 0);
        learning_gives_way().await;
        assert!(learned().is_none());
        assert_eq!(hosts_memory(), HostsMemory::default());
        assert_eq!(with_the_wait(Some(7)), Some(7));
        assert_eq!(taken_bytes(), 0);
        assert!(!time_to_learn());
    }
}
