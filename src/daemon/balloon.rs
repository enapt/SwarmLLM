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
//! [`STILL_FOR`], or the machine starts to swap or needs the memory itself.
//! **Some hosts answer only to a shortage**: the field report's gave nothing
//! while memory was left and 192 MB within a second of 124 more being touched
//! than there was. Where the balloon has not moved at all, an ask therefore goes
//! past what is free, by [`PAST_FREE_MB`] or a little more, and holds that for
//! [`PRESSED_FOR`]: only where swap can take it ([`SWAP_TO_PRESS_MB`]), so
//! nothing is killed for it. Never through a child process left to be killed:
//! systemd's `OOMPolicy=stop` would stop the node with it.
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

/// More of the machine swapped out than this, and the ask ends.
const MOST_SWAPPED_MB: u64 = 64;

/// How far past what is free an ask goes where the host gave nothing while
/// memory was left. The field report's host answered to 124 MB.
const PAST_FREE_MB: u64 = 128;

/// The swap a machine must have for that, and what must be free of it past a
/// fifth ([`Reading::swap_for_a_shortage_mb`]): what does not fit goes there, and
/// nothing is killed. A machine without swap is never pressed.
const SWAP_TO_PRESS_MB: u64 = 512;
const LEAST_SWAP_A_SHORTAGE_MB: u64 = PAST_FREE_MB + STEP_MB;

/// How long such a shortage is held for the host to answer. The report's host
/// took 4 s, and hosts that look at their guests every 10 are common.
const PRESSED_FOR: Duration = Duration::from_secs(12);

/// Taken at a time to hold it, wherever twice this is available: the system
/// answers a shortage by swapping out, and climbs back to 65-110 MB available in
/// some guests. There a host that gives below 60 saw nothing (one real guest of
/// five; none of five with the shortage held).
const HOLD_STEP_MB: u64 = 16;

/// A host that answered to one gives for a while; once it has stood still for
/// this long, the next shortage is due.
const PRESS_AGAIN_AFTER: Duration = Duration::from_secs(2);

/// [`MOST_SWAPPED_MB`] of one such shortage, where the swap has that much room.
const MOST_SWAPPED_PRESSING_MB: u64 = 384;

/// What an ask may leave swapped out behind it, other programs' idle memory (141 MB
/// after the first shortage, in a real guest): past it, no further one is made, and
/// a host that gives by itself is asked no longer.
const MOST_LEFT_SWAPPED_MB: u64 = 384;

/// The longest an ask for a request lasts, and one that only learns.
const FETCH_LIMIT: Duration = Duration::from_secs(60);
const LEARN_LIMIT: Duration = Duration::from_secs(180);

/// The balloon moves by a little on its own: less than this is no answer.
const AN_ANSWER_MB: u64 = 16;

/// How long what the host returned is counted on.
const COUNTED_FOR: Duration = Duration::from_secs(6 * 3600);

/// How soon a host that may give more is asked again, where memory is missing:
/// it gave all it was asked for and a larger model came to be held here, or
/// the last ask was cut short.
const ASK_FOR_MORE_AFTER: Duration = Duration::from_secs(600);

/// The machine as an ask reads it, in MB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Reading {
    total_mb: u64,
    available_mb: u64,
    /// What the host holds of this machine's memory.
    held_mb: u64,
    /// The machine's swap, whoever may fill it: less of it free says that the
    /// machine runs short.
    swap_free_mb: u64,
    swap_total_mb: u64,
    /// How much of it this process may fill: none under a memory limit.
    may_fill_mb: u64,
}

impl Reading {
    /// What one more shortage may swap out and leave a fifth of the swap free:
    /// `systemd-oomd` ends programs from 90 % of the swap used, `earlyoom` from
    /// 90 % of both. `None` where that is too little for one. A shortage of a fixed
    /// 384 MB wanted 22 MB more than the reported machine had free.
    fn swap_for_a_shortage_mb(&self) -> Option<u64> {
        let all = self.swap_to_fill_mb();
        let free = self.swap_free_mb.min(self.may_fill_mb);
        let room = free.saturating_sub(all / 5).min(MOST_SWAPPED_PRESSING_MB);
        (all >= SWAP_TO_PRESS_MB && room >= LEAST_SWAP_A_SHORTAGE_MB).then_some(room)
    }

    /// All the swap there is for this process, filled or not.
    fn swap_to_fill_mb(&self) -> u64 {
        self.swap_total_mb.min(self.may_fill_mb)
    }

    /// The swap of `/proc/meminfo`, beside what was read elsewhere.
    fn with_the_swap_of(self, meminfo: &str) -> Option<Self> {
        Some(Self {
            swap_free_mb: meminfo_mb(meminfo, "SwapFree")?,
            swap_total_mb: meminfo_mb(meminfo, "SwapTotal")?,
            ..self
        })
    }
}

/// What an ask works on: the machine, or a test's.
trait Guest {
    fn read(&mut self) -> Option<Reading>;
    /// Take and touch `mb` more; false where that failed.
    fn take(&mut self, mb: u64) -> bool;
    /// Let go of the `mb` taken first: what the machine has swapped out by
    /// then, so that the swap is free again and next to no memory is.
    fn let_go_of_the_first(&mut self, mb: u64);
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
    /// The machine began to swap.
    Swapping,
    /// A shortage was due, and the swap has no room for one now.
    NoSwapLeft,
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
            Self::Swapping => "swapping",
            Self::NoSwapLeft => "no_swap_left",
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
    /// The ask went past what was free: the host had stopped giving, or never began.
    pressed: bool,
    /// The host gave after that.
    gave_pressed: bool,
    ended: Ended,
}

/// When an ask goes past what is free.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pressing {
    /// `SWARMLLM_PRESS_HOST=0`, as until 2026-12-27.
    Never,
    /// Once the host has given nothing, or nothing more, for [`STILL_FOR`].
    WhereNothingComes,
    /// From the start: this host is known to give only then.
    AtOnce,
}

impl Pressing {
    fn of(learned: Option<Learned>) -> Self {
        if std::env::var("SWARMLLM_PRESS_HOST").is_ok_and(|v| v.trim() == "0") {
            Self::Never
        } else {
            match learned.and_then(|l| l.a_shortage_brings) {
                Some(true) => Self::AtOnce,
                // Known as long as the rest of what was learned, then tried again.
                Some(false) if !learned.is_some_and(|l| l.is_old(Instant::now())) => Self::Never,
                _ => Self::WhereNothingComes,
            }
        }
    }
}

/// Ask for `want_mb` of what the host holds. `None` where the machine cannot be
/// read: nothing was asked, and nothing is known.
fn ask(
    guest: &mut impl Guest,
    want_mb: u64,
    limit: Duration,
    pressing: Pressing,
) -> Option<Returned> {
    let first = guest.read()?;
    const LOOK_EVERY: Duration = Duration::from_millis(250);
    let mut least_held = first.held_mb;
    // What it held when it last gave.
    let mut gave_at = first.held_mb;
    let mut total_mb = first.total_mb;
    let mut came_in = Duration::ZERO;
    let mut still = Duration::ZERO;
    let (mut pressed, mut gave_pressed) = (false, false);
    // What this shortage may swap out, or an ask without one.
    let mut most_swapped_mb = MOST_SWAPPED_MB;
    // Taken where less than an ask leaves free was left, since the host last gave.
    let mut past_mb = 0;
    // Swap free as the shortage began, or the ask.
    let mut swap_before_mb = first.swap_free_mb;
    // From when the host's pace counts: a gentle wait it never answers is no part
    // of what the next ask takes.
    let mut asked_for_real = Duration::ZERO;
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
            came_in = guest.elapsed().saturating_sub(asked_for_real);
            still = Duration::ZERO;
            past_mb = 0;
            if pressed {
                gave_pressed = true;
                guest.let_go_of_the_first(swap_before_mb.saturating_sub(now.swap_free_mb));
            } else if pressing != Pressing::Never && now.swap_for_a_shortage_mb().is_some() {
                // A host that gives is worth other programs' idle memory: the
                // reported one had returned 192 MB in 4 s when 64 were out.
                most_swapped_mb = MOST_LEFT_SWAPPED_MB;
            }
        }
        if first.held_mb.saturating_sub(least_held) >= want_mb {
            break Ended::Enough;
        }
        let swapped_mb = swap_before_mb.saturating_sub(now.swap_free_mb);
        if swapped_mb > most_swapped_mb {
            break Ended::Swapping;
        }
        // Under a shortage of its own making it cannot tell; the swap says it.
        if !pressed && now.available_mb < NEEDED_ELSEWHERE_MB {
            break Ended::NeededElsewhere;
        }
        if guest.elapsed() >= limit {
            break Ended::OutOfTime;
        }
        if guest.interrupted() {
            break Ended::Interrupted;
        }
        // Is more to be taken than is free: a shortage begun, or one due?
        let press = pressing != Pressing::Never
            && past_mb < LEFT_FREE_MB + STEP_MB + PAST_FREE_MB
            && match (past_mb, pressed) {
                (1.., _) => swapped_mb + STEP_MB <= most_swapped_mb,
                (0, true) => still >= PRESS_AGAIN_AFTER,
                // One that gave and stopped may have more for a shortage too: the
                // reported host stood still at 320 and at 730 MB of 5,500.
                (0, false) => pressing == Pressing::AtOnce || still >= STILL_FOR,
            };
        if now.available_mb >= LEFT_FREE_MB + STEP_MB {
            if !guest.take(STEP_MB) {
                break Ended::Failed;
            }
        } else if press {
            if past_mb == 0 {
                let left_out = first.swap_free_mb.saturating_sub(now.swap_free_mb);
                most_swapped_mb = match now.swap_for_a_shortage_mb() {
                    Some(mb) if left_out <= MOST_LEFT_SWAPPED_MB => mb,
                    // Where there never is swap for one, no later ask does better.
                    _ if now.swap_to_fill_mb() < SWAP_TO_PRESS_MB => break Ended::StoodStill,
                    _ => break Ended::NoSwapLeft,
                };
                swap_before_mb = now.swap_free_mb;
            }
            if !pressed {
                asked_for_real = guest.elapsed();
            }
            pressed = true;
            still = Duration::ZERO;
            past_mb += STEP_MB;
            if !guest.take(STEP_MB) {
                break Ended::Failed;
            }
        } else if past_mb > 0
            && still < PRESSED_FOR
            && now.available_mb >= 2 * HOLD_STEP_MB
            && swapped_mb + 2 * HOLD_STEP_MB <= most_swapped_mb
        {
            if !guest.take(HOLD_STEP_MB) {
                break Ended::Failed;
            }
        } else if still >= if pressed { PRESSED_FOR } else { STILL_FOR } {
            break Ended::StoodStill;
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
        pressed,
        gave_pressed,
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
    /// Nothing says that this is all it gives, and another ask costs the
    /// machine nothing.
    may_give_more: bool,
    /// What a GiB of it took.
    ms_per_gib: u32,
    /// The machine's total leaves out what its host holds: a virtio guest's
    /// does unless it may take memory back when it runs out, and so do
    /// Hyper-V's and Xen's. Seen as the memory came.
    outside_total: bool,
    /// Whether it gave under a shortage what it had not given without one. `None`
    /// where none was made.
    a_shortage_brings: Option<bool>,
    asked_at: Instant,
}

impl Learned {
    /// What is known after an ask that `got`, and `before` it. Only a host that
    /// was given the time and stopped ([`Ended::StoodStill`], or out of time)
    /// takes back what an earlier ask showed; an ask answered in full, or cut
    /// short by this machine's own doings, does not.
    fn after(before: Option<Self>, got: Returned, now: Instant) -> Self {
        let its_answer = matches!(got.ended, Ended::StoodStill | Ended::OutOfTime);
        // Not again in ten minutes: each time would swap more programs out.
        let out_of_swap = got.pressed && matches!(got.ended, Ended::Swapping | Ended::NoSwapLeft);
        let earlier = before
            .filter(|b| !its_answer && now.saturating_duration_since(b.asked_at) < COUNTED_FOR);
        let ms = got.came_in.as_millis() as u64;
        Self {
            from_mb: earlier.map_or(got.held_mb, |b| b.from_mb.max(got.held_mb)),
            down_to_mb: earlier.map_or(got.left_mb, |b| b.down_to_mb.min(got.left_mb)),
            may_give_more: !its_answer && !out_of_swap,
            ms_per_gib: match got.mb {
                0 => before.map_or(0, |b| b.ms_per_gib),
                mb => u32::try_from(ms.saturating_mul(1024) / mb).unwrap_or(u32::MAX),
            },
            outside_total: match got.mb {
                0 => before.is_some_and(|b| b.outside_total),
                mb => got.total_grew_mb * 2 >= mb,
            },
            // "Nothing" is the host's word only where it had its time to answer.
            a_shortage_brings: match (got.gave_pressed, got.pressed && its_answer) {
                (true, _) => Some(true),
                (false, true) => Some(false),
                (false, false) => before.and_then(|b| b.a_shortage_brings),
            },
            asked_at: now,
        }
    }

    /// What of the `held_mb` the host holds now it can be counted on to return
    /// for a load: what came back before, as far as it comes in the time a load
    /// waits for it ([`FETCH_LIMIT`]).
    fn returnable_mb(&self, held_mb: u64, now: Instant) -> u64 {
        if self.is_old(now) {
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
        let since = now.saturating_duration_since(self.asked_at);
        self.is_old(now) || (self.may_give_more && since >= ASK_FOR_MORE_AFTER)
    }

    /// Was it learned too long ago to be counted on?
    fn is_old(&self, now: Instant) -> bool {
        now.saturating_duration_since(self.asked_at) >= COUNTED_FOR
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

/// Bytes of the machine's memory an ask holds now, to be let go of.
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
    let mut machine = ThisMachine::new(stop);
    let got = ask(&mut machine, want_mb, limit, Pressing::of(learned()));
    drop(machine);
    let Some(got) = got else {
        return 0;
    };
    *LAST_ASK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(HostAsked {
        held_mb: held_before_mb,
        wanted_mb: want_mb,
        returned_mb: got.mb,
        took_s: got.took.as_secs(),
        pressed: got.pressed,
        ended: got.ended.name().into(),
    });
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
        pressed = got.pressed,
        "This computer is a virtual machine whose host holds part of its memory — asked for it \
         back {why}"
    );
    got.mb
}

/// The machine this node runs on.
struct ThisMachine {
    began: Instant,
    taken: Vec<memmap2::MmapMut>,
    /// Swap free as the ask began, and what has gone there since.
    swap_first_mb: Option<u64>,
    swapped_mb: u64,
    /// Its share of [`TAKEN`].
    counted: u64,
    stop: Box<dyn Fn() -> bool + Send>,
}

impl ThisMachine {
    fn new(stop: impl Fn() -> bool + Send + 'static) -> Self {
        Self {
            began: Instant::now(),
            taken: Vec::new(),
            swap_first_mb: None,
            swapped_mb: 0,
            counted: 0,
            stop: Box::new(stop),
        }
    }

    /// Say what letting go would free: not what is swapped out by now.
    fn count_what_is_taken(&mut self) {
        let mapped: u64 = self.taken.iter().map(|map| map.len() as u64).sum();
        let now = mapped.saturating_sub(self.swapped_mb << 20);
        TAKEN.fetch_add(now, Ordering::AcqRel);
        TAKEN.fetch_sub(std::mem::replace(&mut self.counted, now), Ordering::AcqRel);
    }
}

impl Drop for ThisMachine {
    fn drop(&mut self) {
        self.taken.clear();
        self.count_what_is_taken();
    }
}

impl Guest for ThisMachine {
    fn read(&mut self) -> Option<Reading> {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        // What this process may use, a container's limit included, and
        // without what this ask holds.
        let memory = super::machine_memory::machine_memory_beside_an_ask()?;
        let now = Reading {
            total_mb: memory.total_bytes >> 20,
            available_mb: memory.available_bytes >> 20,
            held_mb: held_mb(),
            swap_free_mb: 0,
            swap_total_mb: 0,
            may_fill_mb: super::machine_memory::swap_an_ask_may_fill() >> 20,
        }
        .with_the_swap_of(&meminfo)?;
        let first = *self.swap_first_mb.get_or_insert(now.swap_free_mb);
        self.swapped_mb = first.saturating_sub(now.swap_free_mb);
        self.count_what_is_taken();
        Some(now)
    }

    /// Mapped on its own, so that letting go returns it at once and leaves
    /// nothing behind in the process's own heap.
    fn take(&mut self, mb: u64) -> bool {
        let Ok(mut map) = memmap2::MmapMut::map_anon((mb << 20) as usize) else {
            return false;
        };
        // A page is the machine's only once something is written to it. Past
        // what is free each waits for the disk: work that came does not.
        for some in map.chunks_mut(1 << 20) {
            if self.interrupted() {
                break;
            }
            for page in some.chunks_mut(4096) {
                page[0] = 1;
            }
        }
        self.taken.push(map);
        self.count_what_is_taken();
        true
    }

    fn let_go_of_the_first(&mut self, mb: u64) {
        let mut left = mb << 20;
        let whole = self.taken.iter().take_while(|map| {
            let fits = map.len() as u64 <= left;
            left = left.saturating_sub(map.len() as u64);
            fits
        });
        let maps = whole.count();
        drop(self.taken.drain(..maps));
        self.count_what_is_taken();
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
    let pages = |name: &str| -> Option<u64> {
        vmstat
            .lines()
            .find_map(|l| l.strip_prefix(name)?.trim().parse().ok())
    };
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
    struct Vm {
        free: u64,
        held: u64,
        willing: u64,
        per_second: u64,
        swap_free: u64,
        swap_total: u64,
        /// What this process may fill of its swap.
        may_fill: u64,
        /// Swapped out by each step taken.
        swaps: u64,
        taken: u64,
        least_free: u64,
        /// The total leaves out what the host holds.
        total_shrinks: bool,
        clock: Duration,
        stop_at: Option<Duration>,
        /// It gives only once more is taken than is free, and then this much.
        a_shortage_gives: Option<u64>,
        /// But this much in all by itself, before.
        gently: u64,
        giving: u64,
        swapped: u64,
        /// Other programs' memory that nobody uses: swapped out first.
        others_idle: u64,
        /// Its balloon shrinks by 1 MB at each look, for this many.
        drifts: u64,
        /// The host looks at the guest this often and gives where it finds less
        /// than 60 MB; at zero it sees every shortage as it is made.
        looks_every: Duration,
        /// What its system frees again when it has run out, by swapping out.
        settles_at: u64,
        /// It does so after every step taken, not only when it ran out.
        settles_always: bool,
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
                swap_total: 1024,
                may_fill: u64::MAX,
                swaps: 0,
                taken: 0,
                least_free: 388,
                total_shrinks: false,
                clock: Duration::ZERO,
                stop_at: None,
                a_shortage_gives: None,
                gently: 0,
                giving: 0,
                swapped: 0,
                others_idle: 0,
                drifts: 0,
                looks_every: Duration::ZERO,
                settles_at: 0,
                settles_always: false,
            }
        }

        /// The field report's host as its own test showed it: nothing at 388 MB
        /// available, 384 MB within 4 s of 512 being touched, and no more.
        fn that_needs_a_shortage(willing: u64) -> Self {
            Self {
                a_shortage_gives: Some(384),
                ..Self::reported(willing)
            }
        }
    }

    impl Guest for Vm {
        fn read(&mut self) -> Option<Reading> {
            Some(Reading {
                total_mb: 7997 - self.held * u64::from(self.total_shrinks),
                available_mb: self.free,
                held_mb: self.held,
                swap_free_mb: self.swap_free,
                swap_total_mb: self.swap_total,
                may_fill_mb: self.may_fill,
            })
        }
        fn take(&mut self, mb: u64) -> bool {
            let short = mb.saturating_sub(self.free);
            self.free -= mb - short;
            self.taken += mb;
            // The kernel puts out what nobody uses before what was just touched.
            let theirs = short.min(self.others_idle);
            self.others_idle -= theirs;
            self.swapped += short - theirs;
            self.swap_free -= self.swaps + short;
            if short > 0 && self.looks_every.is_zero() {
                self.giving = self.a_shortage_gives.unwrap_or(0);
            }
            self.least_free = self.least_free.min(self.free);
            if short > 0 || (self.settles_always && self.free < self.settles_at) {
                let out = self.settles_at.saturating_sub(self.free);
                self.free += out;
                self.swapped += out;
                self.swap_free -= out;
            }
            true
        }
        fn let_go_of_the_first(&mut self, mb: u64) {
            let mb = (mb / HOLD_STEP_MB * HOLD_STEP_MB).min(self.taken);
            let from_swap = mb.min(self.swapped);
            self.swapped -= from_swap;
            self.swap_free += from_swap;
            self.free += mb - from_swap;
            self.taken -= mb;
        }
        fn wait(&mut self, how_long: Duration) {
            let looks = |at: Duration| at.as_millis().checked_div(self.looks_every.as_millis());
            let looked = looks(self.clock) != looks(self.clock + how_long);
            self.clock += how_long;
            if looked && self.free < 60 {
                self.giving = self.a_shortage_gives.unwrap_or(0);
            }
            let mut back = (self.per_second * how_long.as_millis() as u64 / 1000).min(self.willing);
            if self.a_shortage_gives.is_some() {
                let gently = back.min(self.gently);
                self.gently -= gently;
                let pressed = (back - gently).min(self.giving);
                self.giving -= pressed;
                back = gently + pressed;
            }
            self.willing -= back;
            back += u64::from(self.drifts > 0);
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
        let got = ask(&mut vm, 3000, LEARN_LIMIT, Pressing::WhereNothingComes).unwrap();
        assert_eq!(got.ended, Ended::Enough);
        assert!((3000..3100).contains(&got.mb), "{got:?}");
        assert!((29..=32).contains(&got.took.as_secs()), "{got:?}");
        // Never past the memory the machine needs to go on.
        assert!(vm.least_free >= LEFT_FREE_MB, "{}", vm.least_free);
    }

    /// A full host gives nothing, and the ask gives up after sixteen seconds.
    #[test]
    fn a_host_that_keeps_it_is_not_waited_for() {
        let mut vm = Vm::reported(0);
        let got = ask(&mut vm, 3000, FETCH_LIMIT, Pressing::WhereNothingComes).unwrap();
        assert_eq!((got.mb, got.ended), (0, Ended::StoodStill));
        assert_eq!(got.took, STILL_FOR + PRESSED_FOR);

        // One that gives a part of it is worth that part, and is pressed once for
        // the rest.
        let part = || Vm::reported(1000);
        let got = ask(&mut part(), 3000, FETCH_LIMIT, Pressing::WhereNothingComes).unwrap();
        assert_eq!((got.mb, got.ended), (1000, Ended::StoodStill));
        assert_eq!((got.pressed, got.gave_pressed), (true, false));
        // The wait for more is no part of what it took to come.
        assert_eq!(
            (got.came_in + STILL_FOR + PRESSED_FOR, got.came_in.as_secs()),
            (got.took, 10)
        );
        // Known to bring nothing, no load makes another for as long as that counts.
        let mut learned = Learned::after(None, got, Instant::now());
        assert_eq!(learned.a_shortage_brings, Some(false));
        assert_eq!(Pressing::of(Some(learned)), Pressing::Never);
        let again = ask(&mut part(), 3000, FETCH_LIMIT, Pressing::Never).unwrap();
        assert_eq!((again.mb, again.took + PRESSED_FOR), (1000, got.took));
        let after = Learned::after(Some(learned), again, Instant::now());
        assert_eq!(after.a_shortage_brings, Some(false));
        if let Some(long_ago) = Instant::now().checked_sub(COUNTED_FOR) {
            learned.asked_at = long_ago;
            assert_eq!(Pressing::of(Some(learned)), Pressing::WhereNothingComes);
        }
    }

    /// The reported machine: a host that gives nothing while memory is left.
    /// Until 2026-12-27 the ask stopped short of that, and "gives nothing" stood
    /// for six hours.
    #[test]
    fn a_host_that_answers_only_to_a_shortage_is_pressed() {
        let mut vm = Vm::that_needs_a_shortage(5000);
        // Other programs' idle memory stays out: over several shortages more than
        // one may swap, and it does not end the ask.
        vm.others_idle = 380;
        let got = ask(&mut vm, 3000, LEARN_LIMIT, Pressing::WhereNothingComes).unwrap();
        assert_eq!((got.ended, got.pressed), (Ended::Enough, true), "{got:?}");
        assert!(got.came_in + STILL_FOR <= got.took, "its pace: {got:?}");
        assert!(
            vm.swap_free >= 1024 - 380 - MOST_SWAPPED_PRESSING_MB,
            "{got:?}"
        );
        let learned = Learned::after(None, got, Instant::now());
        assert_eq!(learned.a_shortage_brings, Some(true));
        assert_eq!(Pressing::of(Some(learned)), Pressing::AtOnce);
        assert!(learned.returnable_mb(5538, Instant::now()) >= 2900);

        // Known to need it, a load does not first wait for what never comes.
        let mut vm = Vm::that_needs_a_shortage(5000);
        let again = ask(&mut vm, 3000, FETCH_LIMIT, Pressing::AtOnce).unwrap();
        assert_eq!(again.ended, Ended::Enough);
        assert!(again.took + STILL_FOR <= got.took, "{again:?} {got:?}");

        // A machine full of idle programs is not swapped out one shortage at a
        // time: past a bound no further one is made, and what came is kept.
        let mut vm = Vm::that_needs_a_shortage(5000);
        (vm.others_idle, vm.swap_free, vm.swap_total) = (5000, 4096, 4096);
        let got = ask(&mut vm, 3000, LEARN_LIMIT, Pressing::WhereNothingComes).unwrap();
        assert_eq!((got.ended, got.mb), (Ended::NoSwapLeft, 1152), "{got:?}");
        assert!(4096 - vm.swap_free <= MOST_LEFT_SWAPPED_MB + MOST_SWAPPED_PRESSING_MB);
        // That was the swap's word, not the host's: what it returned before is
        // counted on still, and no ask swaps more out ten minutes later.
        let now = Instant::now();
        let before = Learned::after(None, returned(3000, 2538, 30, Ended::Enough), now);
        let after = Learned::after(Some(before), got, now);
        assert_eq!(after.returnable_mb(5538, now), 3000);
        assert!(!after.asked_long_ago(now + ASK_FOR_MORE_AFTER));

        // Nor is a balloon that moves by itself a host that gives.
        let mut vm = Vm::that_needs_a_shortage(5000);
        vm.drifts = 12;
        let got = ask(&mut vm, 1000, LEARN_LIMIT, Pressing::WhereNothingComes).unwrap();
        assert_eq!((got.ended, got.pressed), (Ended::Enough, true), "{got:?}");

        // Less was available when the report's request was refused: an ask that
        // could take nothing gently still finds out.
        let mut vm = Vm::that_needs_a_shortage(5000);
        vm.free = 220;
        let got = ask(&mut vm, 1000, LEARN_LIMIT, Pressing::WhereNothingComes).unwrap();
        assert_eq!(got.ended, Ended::Enough, "{got:?}");
    }

    /// The reported machine on 2026-12-28: its host gave 320 MB by itself and stopped,
    /// and "stood still" was believed; 566 of its 1,024 MB of swap were free, 22 fewer
    /// than a shortage of a fixed size wanted.
    #[test]
    fn a_host_that_gave_a_little_and_stopped_is_pressed_for_the_rest() {
        let reported = || {
            let mut vm = Vm::that_needs_a_shortage(5000);
            (vm.gently, vm.swap_free) = (320, 566);
            vm
        };
        let mut vm = reported();
        let got = ask(&mut vm, 3000, LEARN_LIMIT, Pressing::WhereNothingComes).unwrap();
        assert_eq!(
            (got.ended, got.gave_pressed),
            (Ended::Enough, true),
            "{got:?}"
        );
        assert!(
            vm.swap_free >= 1024 / 5,
            "a fifth stays free: {}",
            vm.swap_free
        );
        // With the swap an ask may leave in use filled by others, it ends there.
        let mut vm = reported();
        vm.others_idle = 5000;
        let got = ask(&mut vm, 3000, LEARN_LIMIT, Pressing::WhereNothingComes).unwrap();
        assert_eq!(
            (got.ended, got.pressed),
            (Ended::NoSwapLeft, true),
            "{got:?}"
        );
        assert!(got.mb >= 320 + 384 && vm.swap_free + STEP_MB >= 1024 / 5);
        // Switched off, it is let be where it stops.
        let got = ask(&mut reported(), 3000, LEARN_LIMIT, Pressing::Never).unwrap();
        assert_eq!((got.mb, got.ended), (320, Ended::StoodStill));
    }

    /// While the balloon shrinks, other programs' idle memory may go out for it: the
    /// reported ask was let go at 64 MB, 4 s in, with 192 MB returned.
    #[test]
    fn an_ask_the_host_answers_goes_on_past_a_little_swap() {
        let gives = |swaps| {
            let mut vm = Vm::reported(5000);
            // Nothing is out before the host has given.
            (vm.free, vm.swaps, vm.swap_free, vm.swap_total) = (300, swaps, 4096, 4096);
            vm
        };
        let mut vm = gives(8);
        let got = ask(&mut vm, 2000, FETCH_LIMIT, Pressing::WhereNothingComes).unwrap();
        assert_eq!((got.ended, got.pressed), (Ended::Enough, false), "{got:?}");
        assert!(4096 - vm.swap_free > MOST_SWAPPED_MB);
        // Not without end, and not where the swap has no room or it is switched off.
        let mut vm = gives(20);
        let got = ask(&mut vm, 2000, FETCH_LIMIT, Pressing::WhereNothingComes).unwrap();
        assert_eq!(got.ended, Ended::Swapping, "{got:?}");
        assert!(4096 - vm.swap_free <= MOST_LEFT_SWAPPED_MB + 20);
        for (swap_free, pressing) in [(900, Pressing::WhereNothingComes), (4096, Pressing::Never)] {
            let mut vm = gives(20);
            vm.swap_free = swap_free;
            let got = ask(&mut vm, 2000, FETCH_LIMIT, pressing).unwrap();
            assert_eq!(got.ended, Ended::Swapping, "{got:?}");
            assert!(swap_free - vm.swap_free <= MOST_SWAPPED_MB + 20);
        }
    }

    /// The guest's system swaps out until it is no longer short, and a host
    /// that looks now and then finds nothing: 0 MB came back in one real guest
    /// of five. The shortage is held until such a host has looked.
    #[test]
    fn a_shortage_lasts_until_the_host_has_looked() {
        for settles_at in [0, 40, 81, 200] {
            let mut vm = Vm::that_needs_a_shortage(5000);
            (vm.looks_every, vm.settles_at) = (Duration::from_secs(10), settles_at);
            let got = ask(&mut vm, 300, LEARN_LIMIT, Pressing::WhereNothingComes).unwrap();
            assert_eq!(got.ended, Ended::Enough, "at {settles_at} MB: {got:?}");
        }
        // Where every step is swapped out at once, it is held no longer than the
        // swap one shortage may take.
        let mut vm = Vm::that_needs_a_shortage(5000);
        (vm.looks_every, vm.settles_at) = (Duration::from_secs(3600), 81);
        vm.settles_always = true;
        let got = ask(&mut vm, 300, LEARN_LIMIT, Pressing::WhereNothingComes).unwrap();
        assert_eq!((got.mb, got.ended), (0, Ended::StoodStill), "{got:?}");
        assert!(vm.swapped <= MOST_SWAPPED_PRESSING_MB, "{}", vm.swapped);
    }

    /// Pressed once, for a few seconds, and never where nothing could give way:
    /// without swap the kernel would kill a program instead.
    #[test]
    fn a_host_is_pressed_only_where_swap_can_take_it() {
        // `(free, in all)`: what it is told when none could be made. A machine
        // with swap is asked again soon, one that never has it is not.
        for (swap_free, swap_total, ended) in [
            (0, 0, Ended::StoodStill),
            (511, 511, Ended::StoodStill),
            (395, 1024, Ended::NoSwapLeft),
            (1010, 4096, Ended::NoSwapLeft),
        ] {
            let mut vm = Vm::that_needs_a_shortage(5000);
            (vm.swap_free, vm.swap_total) = (swap_free, swap_total);
            let got = ask(&mut vm, 3000, LEARN_LIMIT, Pressing::WhereNothingComes).unwrap();
            assert_eq!((got.mb, got.pressed, got.ended), (0, false, ended));
            assert!(vm.least_free >= LEFT_FREE_MB);
            let now = Instant::now();
            assert_eq!(
                Learned::after(None, got, now).asked_long_ago(now + ASK_FOR_MORE_AFTER),
                ended == Ended::NoSwapLeft
            );
        }
        // Switched off, none is made either.
        let mut vm = Vm::that_needs_a_shortage(5000);
        let got = ask(&mut vm, 3000, LEARN_LIMIT, Pressing::Never).unwrap();
        assert_eq!((got.mb, got.pressed), (0, false));

        // One that keeps it whatever happens is let be after one shortage.
        let mut vm = Vm::reported(0);
        let got = ask(&mut vm, 3000, LEARN_LIMIT, Pressing::WhereNothingComes).unwrap();
        assert_eq!((got.mb, got.pressed), (0, true));
        assert_eq!(got.took, STILL_FOR + PRESSED_FOR);
        assert!(
            vm.taken <= 388 + PAST_FREE_MB + STEP_MB,
            "{} taken",
            vm.taken
        );
        // One that gives all it is asked for by itself is never pressed.
        let mut vm = Vm::reported(1000);
        let got = ask(&mut vm, 1000, FETCH_LIMIT, Pressing::WhereNothingComes).unwrap();
        assert_eq!((got.ended, got.pressed), (Ended::Enough, false));
    }

    #[test]
    fn an_ask_ends_where_the_machine_swaps_or_the_time_is_up() {
        let mut vm = Vm::reported(5000);
        vm.swaps = 40;
        let got = ask(&mut vm, 3000, FETCH_LIMIT, Pressing::WhereNothingComes).unwrap();
        assert_eq!(got.ended, Ended::Swapping);
        assert_eq!(vm.taken, 2 * STEP_MB);

        // So it does where a memory limit lets this process fill none of it: the
        // stop reads the machine's swap, only a shortage asks what may be filled.
        let mut vm = Vm::reported(5000);
        (vm.swaps, vm.may_fill) = (40, 0);
        let got = ask(&mut vm, 3000, FETCH_LIMIT, Pressing::WhereNothingComes).unwrap();
        assert_eq!((got.ended, vm.taken), (Ended::Swapping, 2 * STEP_MB));
        let mut vm = Vm::that_needs_a_shortage(5000);
        vm.may_fill = 0;
        let read = vm.read().unwrap();
        let read = read.with_the_swap_of("SwapTotal: 4194304 kB\nSwapFree: 3145728 kB\n");
        let read = read.unwrap();
        assert_eq!((read.swap_free_mb, read.swap_total_mb), (3072, 4096));
        assert_eq!(read.swap_for_a_shortage_mb(), None);
        let got = ask(&mut vm, 3000, LEARN_LIMIT, Pressing::WhereNothingComes).unwrap();
        assert_eq!((got.pressed, got.ended), (false, Ended::StoodStill));

        let mut vm = Vm::reported(5000);
        vm.per_second = 20;
        let got = ask(&mut vm, 3000, FETCH_LIMIT, Pressing::WhereNothingComes).unwrap();
        assert_eq!((got.ended, got.took), (Ended::OutOfTime, FETCH_LIMIT));
        assert_eq!(got.mb, 1200);

        let mut vm = Vm::reported(5000);
        vm.stop_at = Some(Duration::from_secs(3));
        let got = ask(&mut vm, 3000, LEARN_LIMIT, Pressing::WhereNothingComes).unwrap();
        assert_eq!((got.ended, got.mb), (Ended::Interrupted, 300));
    }

    /// Something else needs the last of the memory: let go at once.
    #[test]
    fn an_ask_lets_go_where_the_machine_needs_its_last_memory() {
        let mut vm = Vm::reported(0);
        vm.free = NEEDED_ELSEWHERE_MB - 1;
        let got = ask(&mut vm, 3000, FETCH_LIMIT, Pressing::WhereNothingComes).unwrap();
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
            pressed: false,
            gave_pressed: false,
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
            fn let_go_of_the_first(&mut self, _: u64) {}
            fn wait(&mut self, _: Duration) {}
            fn elapsed(&self) -> Duration {
                Duration::ZERO
            }
            fn interrupted(&self) -> bool {
                false
            }
        }
        assert_eq!(
            ask(
                &mut Unreadable,
                3000,
                FETCH_LIMIT,
                Pressing::WhereNothingComes
            ),
            None
        );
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

    /// Asked again after six hours; after ten minutes where it gave all.
    #[test]
    fn a_host_is_asked_again_where_it_may_give_more() {
        let t0 = Instant::now();
        let learned = |ended| Learned::after(None, returned(500, 3000, 5, ended), t0);
        for ended in [Ended::Enough, Ended::Interrupted] {
            assert!(!learned(ended).asked_long_ago(t0));
            assert!(learned(ended).asked_long_ago(t0 + ASK_FOR_MORE_AFTER));
        }
        assert!(!learned(Ended::StoodStill).asked_long_ago(t0 + ASK_FOR_MORE_AFTER));
        assert!(learned(Ended::StoodStill).asked_long_ago(t0 + COUNTED_FOR));
    }

    /// Whether the machine's total leaves the balloon out is seen as it shrinks.
    #[test]
    fn a_total_that_leaves_the_balloon_out_is_noticed() {
        for shrinks in [false, true] {
            let mut vm = Vm::reported(5000);
            vm.total_shrinks = shrinks;
            let got = ask(&mut vm, 1000, FETCH_LIMIT, Pressing::WhereNothingComes).unwrap();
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
        // What an ask does to the machine, every quarter of a second.
        std::thread::spawn(|| {
            let ours = || {
                let status = std::fs::read_to_string("/proc/self/status").ok()?;
                meminfo_mb(&status, "VmSwap")
            };
            let mut i = 0u32;
            loop {
                i += 1;
                std::thread::sleep(Duration::from_millis(250));
                let taken = taken_bytes() >> 20;
                let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap();
                let mb = |key| meminfo_mb(&meminfo, key).unwrap_or(0);
                if taken > 0 {
                    eprintln!(
                        "look {i}: {taken} taken, {} available, {} swap free, {:?} of ours out, \
                         {} held",
                        mb("MemAvailable"),
                        mb("SwapFree"),
                        ours(),
                        held_mb()
                    );
                }
            }
        });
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
        let left = before.swap_free_mb.saturating_sub(after.swap_free_mb);
        let pressed = last_ask().unwrap().pressed;
        eprintln!("{:?}; {left} MB left swapped out", last_ask());
        assert!(
            left <= if pressed {
                2 * MOST_LEFT_SWAPPED_MB
            } else {
                2 * MOST_SWAPPED_MB
            }
        );
        assert!(
            hosts_memory().returnable_mb <= 200,
            "it is free, not to come"
        );

        // The host takes it again; once it is done, it is counted on, and fetched.
        let (waited, mut held) = (Instant::now(), 0);
        while came > 0 && (held + 200 < before.held_mb || held != held_mb()) {
            assert!(
                waited.elapsed() < Duration::from_secs(90),
                "never taken again"
            );
            held = held_mb();
            tokio::time::sleep(Duration::from_millis(1500)).await;
        }
        let (counted, idle_again) = (hosts_memory(), read());
        let got = fetch(counted.returnable_mb / 2).await;
        eprintln!("the fetch: {:?}", last_ask());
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
