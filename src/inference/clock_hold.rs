//! A card between a split's forwards keeps its clocks up (2026-11-20).
//!
//! A split's segment works for a few tens of milliseconds and then waits for the
//! far end — ~400 ms a round between this computer and a laptop in the US. Over
//! that wait the card's own governor reads it as idle and drops its clocks, so
//! the next forward runs at a fraction of the card's speed. Through a
//! Qwen3.8-27B split's replies (`~/swarmllm-gate/split27_prof`, the first 21
//! layers on an RTX 3070 Laptop) the card's clock read 210-420 MHz against 1755
//! at full boost, and the same five-row forward took 26 ms right after a slow
//! one, then 49, 58, 65, 77, 88 and 180 ms as the clocks fell — median 71 ms.
//!
//! Prior art: NVIDIA's forum ("First batch after idle / between workloads is
//! much slower": 13 → 160 ms) answers with locked clocks (`nvidia-smi -lgc`),
//! which need administrator rights no node has; the user-space answer is filler
//! work while waiting, which costs up to one filler's length of latency
//! ("Reducing GPU idle time") — so a filler is short, one at a time, and on the
//! card's ONE stream (`arch-inference.md`). Measured before building
//! (`~/swarmllm-gate/clock_probe`): a ~27 ms forward every 410 ms on that card
//! slid to 50-56 ms with the gaps idle; 2 ms pieces of one block at half the
//! time held the clock at 1755 MHz and the forward at 27.4 ms, at a quarter the
//! clock slid to 555 MHz. A piece costs a forward that arrives during it at
//! most [`PIECE`].
//!
//! The hold starts at every step of a reply shared with other computers a
//! worker is handed ([`starts_a_hold`]: this computer's segments, those it
//! serves for others, and the guesses beside them) and ends [`HOLD_FOR`] after
//! the last has been HANDLED — timed from its end, so a prompt pass longer
//! than the hold still holds the round after it — pauses at a message's
//! arrival (it waits only between pieces), and ends while the computer is
//! paced for heat (`pace::work_ahead_may_run`), or for good on a launch that
//! fails. A piece starts only on an idle stream (`cuStreamQuery`, as
//! PyTorch's `Stream.query()` asks): work still queued there — a piece of
//! ours held up by another program sharing the card — already keeps the card
//! busy, so at most one piece of ours is ever queued.
//!
//! **On unless `SWARMLLM_CARD_CLOCK_HOLD=0`.** It was off from 2026-11-20 to
//! 11-21 (FUTURE_WORK #489): a piece is bounded by its length only on its OWN
//! stream, and a second process on the card — a split's drafter model beside its target, or the owner's
//! own reply beside a slice served for a peer — is time-sliced against it.
//! The 14B split with its 0.5B drafter on this card
//! (`~/swarmllm-gate/deep/fr/real_link_readme303`, hold on/off in one build)
//! took ~38 ms a forward here held against ~27 ms off, its code replies
//! 32.1-33.6 tok/s against 36.8-37.2.
//!
//! **So a hold pauses while another process of ours works on the card**
//! (2026-11-21, #489): a worker cannot see another process's stream, the
//! daemon sees every worker's replies in flight, and tells each card worker
//! when that changes (`DaemonMsg::CardBusyBeside`,
//! `ModelProcessPool::tell_cards_who_is_busy`); [`ClockHold::start_piece`]
//! starts nothing while it says busy. And a drafter model never holds
//! ([`starts_a_hold`] leaves out `Draft`): its target, waiting on the same
//! round, holds the card for both. Prior art: none found for holding clocks
//! only while no other process uses the card — NVML cannot say "busy now"
//! under WDDM, stream priority acts inside one process, consumer cards have
//! no MPS (FUTURE_WORK #489) — so the signal is ours to send.
//!
//! That work counts for a second past its last step (`CARD_WORK_LINGERS_FOR`
//! in `process_pool`), so no piece slips in between two of a drafter's
//! guesses. Measured with all three (2026-11-21, `2271a6762`): the 27B split
//! 24 ms a forward held against 51 off, replies 8-15% faster; the 14B split's
//! drafting the same a forward held and not (0-29 pieces a reply); the owner's
//! 1B reply on this card beside a held 27B 204 tok/s held against 198 off.
//!
//! **And after an agent's turn (2026-11-30, #522).** A card left idle ~1.9 s
//! drops its clocks in every program — llama.cpp's server pays the same — and
//! an agent's tool result comes back 1-5 s after a reply that calls a tool,
//! so its next prompt was read ~190 ms slower (1,792 tokens, 7B, this card).
//! A local reply whose request offered tools ([`Hold::Turn`], read off the
//! request by `worker_ipc::AfterTheReply::for_tools`) holds the card
//! [`turn_hold_for`] from the moment its worker next goes idle — the reply's
//! end on both paths — and the governor's own grace runs on past it. Never on
//! battery ([`on_mains_power`]); heat and our other work pause it as above.
//! Prior art: Continuum (arXiv 2511.02230, on vLLM) keeps a request's cache
//! for a time-to-live after a reply that calls a tool, because the next turn
//! is predictable; the same signal here keeps the card's clocks. Battery read
//! as systemd's `on_ac_power` (`src/shared/battery-util.c`) reads it.
//!
//! **And before a prompt that is known to be coming (2026-12-23, #699).** A
//! prompt read on a card left idle waits for the climb, once, however short
//! it is: 60 tokens took 40 ms to the first word after a 2 s pause and 227
//! after 8 s, 1,000 tokens 300 and 436 (this card, one model whole here,
//! `~/swarmllm-gate/n1223day/prompt699.out`). Light work ahead of it takes
//! the climb instead, given time: a 14 ms pass took 174 ms from idle, 165
//! with pieces started 25 ms before it, 132 with 80, 78 with 200 and 17 with
//! 400 (`n1223day/wake/wake_probe.cu`) — so a request's own arrival, 10-30 ms
//! ahead of its first forward, is too late to be worth a wake. Two signals
//! come early enough:
//!
//! - **the owner typing** ([`DaemonMsg::PromptExpected`]): a [`Hold::Turn`],
//!   told again every few seconds while they type
//!   (`chat.js::loadAheadWhileTyping`);
//! - **a split's prompt weighed up front** ([`DaemonMsg::AdmitPrompt`]): a
//!   [`Hold::Step`]. The segments before this one read the prompt first, so
//!   the question reached the far computer 0.26 s ahead of its forward at the
//!   median of 100 recorded splits (~35 ms where the asker's own card was
//!   awake, over a second where it had to load).
//!
//! Prior art: none found that wakes a card on a request's way in; the known
//! answers are a keep-alive probe or a dummy request (arXiv 2605.23918,
//! NVIDIA's forum above).

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::inference::worker_ipc::{AfterTheReply, DaemonMsg};

/// How long one piece keeps the card busy.
pub(crate) const PIECE: Duration = Duration::from_millis(2);

/// A piece starts every `PERIOD` while a hold lasts: busy half the time, the
/// share the probe found holds the clock (a quarter let it slide).
pub(crate) const PERIOD: Duration = PIECE.saturating_mul(2);

/// How long a hold lasts after the last forward: past the longest round a split
/// has been measured to wait (~440 ms here ↔ the US), short enough that a reply
/// that has ended stops holding the card within a second.
pub(crate) const HOLD_FOR: Duration = Duration::from_secs(1);

/// How long a card's clocks are held after a local reply whose request offered
/// tools (#522), unless `SWARMLLM_CARD_TURN_HOLD_MS` says otherwise (`0` off).
/// The governor keeps the clocks ~1.9 s past the last piece, so a turn back
/// within ~5 s meets them up.
pub(crate) const TURN_HOLD_FOR: Duration = Duration::from_secs(3);

/// The longest turn hold the switch may ask for.
const TURN_HOLD_MOST: Duration = Duration::from_secs(30);

/// The turn hold's length ([`TURN_HOLD_FOR`]; the switch is an A/B, read once).
pub(crate) fn turn_hold_for() -> Duration {
    static LEN: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *LEN.get_or_init(|| turn_hold_by(std::env::var("SWARMLLM_CARD_TURN_HOLD_MS").ok().as_deref()))
}

/// The switch's rule: milliseconds, at most [`TURN_HOLD_MOST`]; unreadable or
/// unset is the default.
fn turn_hold_by(setting: Option<&str>) -> Duration {
    setting
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(TURN_HOLD_FOR, |ms| {
            Duration::from_millis(ms).min(TURN_HOLD_MOST)
        })
}

/// What a message handed to a worker asks of its card's clocks once it is
/// handled ([`starts_a_hold`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Hold {
    /// Nothing: housekeeping, a drafter model's guess, a local reply nothing
    /// is known to follow soon.
    No,
    /// A step of a reply shared with other computers: held [`HOLD_FOR`] after
    /// it is handled.
    Step,
    /// A prompt is seconds away: a local reply whose request offered tools
    /// (#522), or the owner typing (#699). Held [`turn_hold_for`] from when
    /// the worker next goes idle — the reply's end, whether it ran in the
    /// batched table or `handle_generate`; at once where it is idle.
    Turn,
}

/// `SWARMLLM_CARD_CLOCK_HOLD=0` turns the hold off; it is on otherwise (it
/// pauses while another process of ours works on the card: the module's notes).
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_by(std::env::var("SWARMLLM_CARD_CLOCK_HOLD").ok().as_deref()))
}

/// The switch's rule: on unless it is set to `0`, as `SWARMLLM_HEAT_GUARD` reads.
fn on_by(setting: Option<&str>) -> bool {
    setting.is_none_or(|v| v.trim() != "0")
}

/// Whether the daemon last said another of its model processes has work in
/// flight on the card (`DaemonMsg::CardBusyBeside`). A worker process's one
/// reading, set by its reader task the moment the message arrives.
static BUSY_BESIDE: AtomicBool = AtomicBool::new(false);

/// The daemon's word on the card ([`BUSY_BESIDE`]).
pub(crate) fn set_busy_beside(busy: bool) {
    BUSY_BESIDE.store(busy, Ordering::Release);
}

/// Is another process of this daemon working on the card now, as last told?
pub(crate) fn busy_beside() -> bool {
    BUSY_BESIDE.load(Ordering::Acquire)
}

/// One worker's hold on its card's clocks.
#[derive(Debug, Default)]
pub(crate) struct ClockHold {
    until: Option<Instant>,
    since: Option<Instant>,
    pieces: u64,
    /// Turns a piece was not started because the stream was still working.
    busy: u64,
    /// Turns a piece was not started because another process of ours was
    /// working on the card ([`busy_beside`]).
    beside: u64,
    failed: bool,
    /// A local reply that expects its next turn soon was handed over; its
    /// hold starts when the worker next goes idle ([`Hold::Turn`]).
    turn_pending: bool,
    /// The hold under way includes an agent's turn (reported at its end).
    turn: bool,
}

impl ClockHold {
    /// A message has been HANDLED at `now` (`hold`, [`starts_a_hold`] asked
    /// before it was handed over): a step of a reply shared with other
    /// computers holds the card's clocks until [`HOLD_FOR`] after its end —
    /// never after its arrival, which a long forward would leave behind with
    /// the hold already spent; a local reply that expects its next turn soon
    /// holds them from the worker's next idle turn ([`Hold::Turn`]).
    pub(crate) fn note_handled(&mut self, hold: Hold, now: Instant) {
        if !enabled() {
            return;
        }
        match hold {
            Hold::Step => self.note_forward(now),
            Hold::Turn => self.turn_pending = true,
            Hold::No => {}
        }
    }

    /// The reply that expects its next turn soon has ended at `now`: hold the
    /// card's clocks for `length` past it (never shortening a hold under way),
    /// unless the computer runs on battery (`on_mains`, read only here).
    fn note_turn_end(&mut self, now: Instant, length: Duration, on_mains: impl FnOnce() -> bool) {
        if self.failed || length.is_zero() {
            return;
        }
        if !on_mains() {
            tracing::debug!(
                "DIAG: on battery — the card's clocks are not held for an agent's next turn"
            );
            return;
        }
        let until = now + length;
        self.until = Some(self.until.map_or(until, |held| held.max(until)));
        self.since.get_or_insert(now);
        self.turn = true;
    }

    /// A step of such a reply was handed to this worker: hold the card's
    /// clocks until [`HOLD_FOR`] after it.
    fn note_forward(&mut self, now: Instant) {
        if self.failed {
            return;
        }
        // Never shorter than a hold under way (an agent's turn, #522).
        let until = now + HOLD_FOR;
        self.until = Some(self.until.map_or(until, |held| held.max(until)));
        self.since.get_or_insert(now);
    }

    /// Starts one piece on `card` where a hold lasts, the computer is not
    /// paced for heat and no other process of ours works on the card
    /// (`beside`, [`busy_beside`] — while it does, the hold lasts and nothing
    /// starts), and answers how long to wait for a message before the next;
    /// `None` where no hold lasts (nothing started).
    pub(crate) fn start_piece(
        &mut self,
        now: Instant,
        card: Option<&candle_core::Device>,
        beside: bool,
    ) -> Option<Duration> {
        if self.until.is_none() && !self.turn_pending {
            return None;
        }
        let Some(card) = card else {
            // No model here runs on a card: nothing to hold, nothing to report.
            *self = Self {
                failed: self.failed,
                ..Self::default()
            };
            return None;
        };
        // The worker is idle: a reply that expects its next turn soon is over.
        if std::mem::take(&mut self.turn_pending) {
            self.note_turn_end(now, turn_hold_for(), on_mains_power);
        }
        let until = self.until?;
        let paced = !crate::inference::pace::work_ahead_may_run();
        if now >= until || paced || self.failed {
            self.end(
                now,
                if paced {
                    "paced for heat"
                } else {
                    "no forward since"
                },
            );
            return None;
        }
        if beside {
            self.beside += 1;
            return Some(PERIOD);
        }
        match start_piece_on(card) {
            Ok(Launch::Started) => {
                self.pieces += 1;
                Some(PERIOD)
            }
            Ok(Launch::StreamBusy) => {
                self.busy += 1;
                Some(PERIOD)
            }
            Ok(Launch::NoCard) => {
                self.end(now, "no card");
                None
            }
            Err(e) => {
                tracing::warn!(error = %e,
                    "a piece of work to keep the card's clocks up could not start; the card is no longer held");
                self.failed = true;
                self.end(now, "launch failed");
                None
            }
        }
    }

    fn end(&mut self, now: Instant, why: &str) {
        if let Some(since) = self.since.take() {
            tracing::debug!(
                pieces = self.pieces,
                stream_busy = self.busy,
                busy_beside = self.beside,
                held_ms = now.saturating_duration_since(since).as_millis() as u64,
                after_a_turn = self.turn,
                why,
                "DIAG: the card's clocks were held between a split's forwards or an agent's turns"
            );
        }
        self.until = None;
        self.pieces = 0;
        self.busy = 0;
        self.beside = 0;
        self.turn = false;
    }
}

/// Whether `msg` is a step of a reply whose next step comes after a round
/// trip to another computer — the work a card idles between: a segment's
/// forward (alone or batched), and the guesses made inside its own process
/// (the file's guess head or block drafter, a far run's stand-in). A
/// drafter MODEL's `Draft` does not: it runs in a process of its own beside
/// its target, whose hold keeps the card up for both — two holding processes
/// would time-slice their pieces against each other's work (#489). A local
/// reply (`Generate`) keeps its card busy itself while it runs (a
/// card/processor run held 1440-1755 MHz, 2026-11-20); after it, only one
/// whose request offered tools holds — an agent's next turn is seconds away
/// ([`Hold::Turn`], #522). A prompt on its way holds too: a split's, weighed
/// before its pass, and the one its owner is typing (#699). Housekeeping is no
/// reply's step. A new variant is
/// weighed here: the match names every one.
pub(crate) fn starts_a_hold(msg: &DaemonMsg) -> Hold {
    match msg {
        DaemonMsg::Forward(_)
        | DaemonMsg::BatchForward { .. }
        | DaemonMsg::HeadGuess(_)
        | DaemonMsg::BlockDraft(_)
        | DaemonMsg::AdmitPrompt(_) => Hold::Step,
        DaemonMsg::PromptExpected => Hold::Turn,
        DaemonMsg::Generate(g) => match g.after_the_reply {
            AfterTheReply::NextTurnSoon => Hold::Turn,
            AfterTheReply::Rest => Hold::No,
        },
        DaemonMsg::Draft(_)
        | DaemonMsg::Unload { .. }
        | DaemonMsg::PlaceRange { .. }
        | DaemonMsg::ReadCardFree
        | DaemonMsg::LoadRange { .. }
        | DaemonMsg::PrefixFetchResult { .. }
        | DaemonMsg::ExportPrefixSnapshot { .. }
        | DaemonMsg::CancelRequest { .. }
        | DaemonMsg::RequestGoesOn { .. }
        | DaemonMsg::ReleaseRequestKv { .. }
        | DaemonMsg::KeepReply(_)
        | DaemonMsg::Pace { .. }
        | DaemonMsg::CardBusyBeside { .. }
        | DaemonMsg::SavedPromptsOffDisk
        | DaemonMsg::Shutdown => Hold::No,
    }
}

/// Whether this computer runs on mains power, as systemd's `on_ac_power`
/// reads it: on mains unless a battery is discharging and no other supply is
/// online; a computer with no reading — a desktop, an unknown — is on mains.
#[allow(unreachable_code)]
fn on_mains_power() -> bool {
    #[cfg(target_os = "linux")]
    return on_mains_in(std::path::Path::new("/sys/class/power_supply"));
    #[cfg(windows)]
    return windows_on_mains();
    true
}

/// The Linux reading over `dir` (`/sys/class/power_supply`; WSL2 lists the
/// host's `AC1` and `BAT1` there). A device's own battery (`scope` `Device`,
/// a mouse's) and one not present are left out, as systemd leaves them; so
/// is a USB-C port, which may be a SOURCE — systemd asks its role — and is
/// then wrong only where a battery also reads `Discharging`, the answer.
#[cfg(any(target_os = "linux", test))]
fn on_mains_in(dir: &std::path::Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return true;
    };
    let read = |supply: &std::path::Path, name: &str| {
        std::fs::read_to_string(supply.join(name))
            .ok()
            .map(|v| v.trim().to_owned())
    };
    let mut discharging = false;
    for supply in entries.flatten().map(|e| e.path()) {
        match read(&supply, "type").as_deref() {
            None | Some("USB") => {}
            Some("Battery") => {
                let counted = read(&supply, "scope").as_deref() != Some("Device")
                    && read(&supply, "present").as_deref() != Some("0");
                discharging |= counted && read(&supply, "status").as_deref() == Some("Discharging");
            }
            Some(_) => {
                // "1" and "2" both mean online (systemd's comment).
                if read(&supply, "online")
                    .and_then(|v| v.parse::<u32>().ok())
                    .is_some_and(|v| v > 0)
                {
                    return true;
                }
            }
        }
    }
    !discharging
}

/// The Windows reading: `GetSystemPowerStatus`'s `ACLineStatus` is 0 on
/// battery, 1 on mains, 255 unknown (read as mains).
#[cfg(windows)]
fn windows_on_mains() -> bool {
    windows_power_line().is_none_or(|line| line != 0)
}

/// `ACLineStatus` as Windows reports it; `None` where the call failed.
#[cfg(windows)]
fn windows_power_line() -> Option<u8> {
    use windows_sys::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
    let mut status = SYSTEM_POWER_STATUS::default();
    // SAFETY: ffi; the call fills the struct it is handed and keeps nothing.
    (unsafe { GetSystemPowerStatus(&mut status) } != 0).then_some(status.ACLineStatus)
}

/// PTX for `kernels/clock_hold.cu`, compiled by `build.rs`.
#[cfg(feature = "candle-cuda")]
pub(crate) const CLOCK_HOLD_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/clock_hold.ptx"));

/// What [`start_piece_on`] did. Only a card build starts or finds a stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(feature = "candle-cuda"), allow(dead_code))]
enum Launch {
    /// A piece was queued on the card's stream.
    Started,
    /// The stream was still working (a piece of ours not yet run, or other
    /// work): nothing was queued, the card is busy already.
    StreamBusy,
    /// The device is no card.
    NoCard,
}

/// One [`PIECE`] on `device`'s stream, where that stream is idle.
fn start_piece_on(device: &candle_core::Device) -> candle_core::Result<Launch> {
    #[cfg(feature = "candle-cuda")]
    if let candle_core::Device::Cuda(dev) = device {
        use candle_core::cuda_backend::cudarc::driver::{sys, LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        // Never a second piece behind one not yet run: a stream held up (by
        // another program time-slicing the card) would otherwise gather one
        // piece every PERIOD, and a forward arriving after them would wait
        // for all of them.
        let stream = dev.cuda_stream();
        stream.context().bind_to_thread().w()?;
        // SAFETY: ffi on the device's own live stream; the query waits for nothing.
        let state = unsafe { sys::cuStreamQuery(stream.cu_stream()) };
        if state == sys::CUresult::CUDA_ERROR_NOT_READY {
            return Ok(Launch::StreamBusy);
        }
        state.result().w()?;
        let func =
            dev.get_or_load_custom_func("clock_hold_piece", "swarmllm_clock_hold", CLOCK_HOLD_PTX)?;
        let ns = PIECE.as_nanos() as u64;
        // Three cycles a nanosecond is past any card's clock: this bound ends
        // the piece only where the card's timer stood still.
        let max_cycles = ns.saturating_mul(3);
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = func.builder();
        builder.arg(&ns);
        builder.arg(&max_cycles);
        // SAFETY: ffi. The kernel reads its two arguments and touches no memory.
        unsafe { builder.launch(cfg) }.w()?;
        return Ok(Launch::Started);
    }
    let _ = device;
    Ok(Launch::NoCard)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A hold lasts [`HOLD_FOR`] after the forward that started it, starts no
    /// piece where the model is on no card, and a later forward renews it.
    #[test]
    fn a_hold_ends_a_second_after_the_last_forward_and_never_without_a_card() {
        let t0 = Instant::now();
        let mut hold = ClockHold::default();
        assert_eq!(
            hold.start_piece(t0, Some(&candle_core::Device::Cpu), false),
            None
        );
        hold.note_forward(t0);
        assert!(hold.until.is_some());
        // The processor is no card: the hold ends at once, nothing started.
        assert_eq!(
            hold.start_piece(t0, Some(&candle_core::Device::Cpu), false),
            None
        );
        assert!(hold.until.is_none());
        hold.note_forward(t0);
        assert_eq!(hold.start_piece(t0, None, false), None);
        // A worker with no model on a card drops the hold without a report.
        assert!(hold.until.is_none() && hold.since.is_none());
        hold.note_forward(t0);
        hold.note_forward(t0 + Duration::from_millis(600));
        assert_eq!(hold.until, Some(t0 + Duration::from_millis(600) + HOLD_FOR));
        assert_eq!(
            hold.start_piece(
                t0 + Duration::from_millis(1700),
                Some(&candle_core::Device::Cpu),
                false
            ),
            None
        );
        assert!(hold.until.is_none() && hold.since.is_none());
    }

    /// #489: while another process of ours works on the card, a hold lasts
    /// and starts nothing — it asks again a period later — and once that
    /// work ends the next turn reaches the card (here the processor, which
    /// is no card, so the hold then ends).
    #[test]
    fn a_hold_starts_nothing_while_another_process_works_on_the_card() {
        let t0 = Instant::now();
        let mut hold = ClockHold::default();
        hold.note_forward(t0);
        let cpu = candle_core::Device::Cpu;
        for turn in 1..=3u64 {
            assert_eq!(
                hold.start_piece(t0 + PERIOD * turn as u32, Some(&cpu), true),
                Some(PERIOD),
                "busy beside: wait a period, start nothing"
            );
            assert_eq!((hold.beside, hold.pieces), (turn, 0));
            assert!(hold.until.is_some(), "the hold lasts through it");
        }
        // Past the hold's end it ends, busy beside or not.
        assert_eq!(hold.start_piece(t0 + HOLD_FOR, Some(&cpu), true), None);
        assert!(hold.until.is_none() && hold.beside == 0);
        // The other process done: the turn reaches the device.
        hold.note_forward(t0);
        assert_eq!(hold.start_piece(t0, Some(&cpu), false), None);
        assert!(hold.until.is_none(), "the processor is no card");
    }

    /// The daemon's word is the worker's one reading.
    #[test]
    fn the_daemons_word_on_the_card_is_kept() {
        set_busy_beside(true);
        assert!(busy_beside());
        set_busy_beside(false);
        assert!(!busy_beside());
    }

    /// On unless turned off: a hold pauses beside our other work on the card
    /// (FUTURE_WORK #489).
    #[test]
    fn the_hold_is_on_unless_it_is_turned_off() {
        assert!(on_by(None));
        assert!(on_by(Some("1")));
        assert!(on_by(Some("")));
        assert!(!on_by(Some("0")));
        assert!(!on_by(Some(" 0 ")));
    }

    /// A split's step starts a hold; housekeeping between replies does not.
    #[test]
    fn a_split_step_starts_a_hold_and_housekeeping_does_not() {
        let batch = DaemonMsg::BatchForward {
            requests: Vec::new(),
            activation_lens: Vec::new(),
        };
        assert_eq!(starts_a_hold(&batch), Hold::Step);
        // A split's prompt weighed up front: its pass follows, once the
        // segments before this one have read it (#699).
        let weighed = DaemonMsg::AdmitPrompt(crate::inference::worker_ipc::IpcAdmitPrompt {
            request_id: uuid::Uuid::nil(),
            model_id: crate::types::ModelId("m".into()),
            layer_ranges: vec![(24, 48)],
            prompt_tokens: 60,
            only_weigh: true,
            weighs_for: None,
        });
        assert_eq!(starts_a_hold(&weighed), Hold::Step);
        // A drafter model's guess runs in a process of its own beside its
        // target, which holds the card for both (#489).
        let draft = DaemonMsg::Draft(crate::inference::worker_ipc::IpcDraft {
            request_id: uuid::Uuid::nil(),
            model_id: crate::types::ModelId("drafter".into()),
            layer_range: (0, 24),
            spelled_for: None,
            keep: 0,
            append: vec![1, 2],
            gamma: 4,
            sampling: crate::types::SamplingParams::default(),
            history: Vec::new(),
            coupling_seed: None,
            for_the_owner: false,
            runner_ups: false,
            stop_below: None,
            tree: None,
            flow: None,
        });
        for quiet in [
            draft,
            DaemonMsg::ReadCardFree,
            DaemonMsg::Shutdown,
            DaemonMsg::SavedPromptsOffDisk,
            DaemonMsg::Pace { pause_permille: 0 },
            DaemonMsg::CardBusyBeside { busy: true },
            DaemonMsg::CancelRequest {
                request_id: uuid::Uuid::nil(),
            },
        ] {
            assert_eq!(starts_a_hold(&quiet), Hold::No, "{quiet:?}");
        }
        let mut hold = ClockHold::default();
        hold.note_handled(starts_a_hold(&DaemonMsg::ReadCardFree), Instant::now());
        assert!(hold.until.is_none());
        hold.note_handled(starts_a_hold(&batch), Instant::now());
        assert_eq!(hold.until.is_some(), enabled());
    }

    /// #699: the owner typing holds an idle card at once, as an agent's turn
    /// does — told again while they go on, never cut short by it, and over
    /// [`TURN_HOLD_FOR`] after the last word.
    #[test]
    fn a_prompt_being_typed_holds_an_idle_card() {
        assert_eq!(starts_a_hold(&DaemonMsg::PromptExpected), Hold::Turn);
        let mut hold = ClockHold::default();
        let start = Instant::now();
        hold.note_turn_end(start, TURN_HOLD_FOR, || true);
        let again = start + Duration::from_millis(2_500);
        hold.note_turn_end(again, TURN_HOLD_FOR, || true);
        assert_eq!(hold.until, Some(again + TURN_HOLD_FOR));
        assert_eq!(hold.since, Some(start), "one hold, not two");
    }

    fn generate(after: AfterTheReply) -> DaemonMsg {
        DaemonMsg::Generate(crate::inference::worker_ipc::IpcGenerate::new(
            uuid::Uuid::nil(),
            crate::types::ModelId("m".into()),
            (0, 2),
            "hi".into(),
            crate::types::SamplingParams::default(),
            None,
            true,
            false,
            false,
            after,
            None,
        ))
    }

    /// #522: a local reply holds the card only where its request offered
    /// tools, and the hold starts when the worker next goes idle — not when
    /// the reply was handed over, which a batched reply's table leaves behind.
    #[test]
    fn an_agents_turn_holds_the_card_from_the_replys_end() {
        assert_eq!(starts_a_hold(&generate(AfterTheReply::Rest)), Hold::No);
        assert_eq!(
            starts_a_hold(&generate(AfterTheReply::NextTurnSoon)),
            Hold::Turn
        );
        let t0 = Instant::now();
        let mut hold = ClockHold::default();
        hold.note_handled(Hold::Turn, t0);
        if !enabled() {
            assert!(!hold.turn_pending, "the switch turns every hold off");
            return;
        }
        assert!(
            hold.turn_pending && hold.until.is_none(),
            "nothing held yet"
        );
        // A worker with no model on a card forgets it without reading power.
        assert_eq!(hold.start_piece(t0, None, false), None);
        assert!(!hold.turn_pending && hold.until.is_none());
        // The reply ends 4 s later: held from then.
        let end = t0 + Duration::from_secs(4);
        hold.note_turn_end(end, TURN_HOLD_FOR, || true);
        assert_eq!(hold.until, Some(end + TURN_HOLD_FOR));
        assert!(hold.turn && hold.since == Some(end));
        // A split's step inside it never shortens it, nor a shorter turn…
        hold.note_forward(end);
        assert_eq!(hold.until, Some(end + TURN_HOLD_FOR));
        hold.note_turn_end(end, HOLD_FOR, || true);
        assert_eq!(hold.until, Some(end + TURN_HOLD_FOR), "the longer stands");
        // …and the processor, no card, ends it with its report.
        assert_eq!(
            hold.start_piece(end, Some(&candle_core::Device::Cpu), false),
            None
        );
        assert!(hold.until.is_none() && !hold.turn);
    }

    /// #522: on battery, or with the switch at 0, a turn holds nothing; a
    /// card that failed a piece is never held again.
    #[test]
    fn a_turn_holds_nothing_on_battery_or_when_switched_off() {
        let t0 = Instant::now();
        let mut hold = ClockHold::default();
        hold.note_turn_end(t0, TURN_HOLD_FOR, || false);
        assert!(hold.until.is_none() && hold.since.is_none());
        let mut read = false;
        hold.note_turn_end(t0, Duration::ZERO, || {
            read = true;
            true
        });
        assert!(
            hold.until.is_none() && !read,
            "off: the power is not even read"
        );
        hold.failed = true;
        hold.note_turn_end(t0, TURN_HOLD_FOR, || true);
        assert!(hold.until.is_none());
        assert_eq!(turn_hold_by(None), TURN_HOLD_FOR);
        assert_eq!(turn_hold_by(Some("0")), Duration::ZERO);
        assert_eq!(turn_hold_by(Some(" 4500 ")), Duration::from_millis(4500));
        assert_eq!(turn_hold_by(Some("999999")), TURN_HOLD_MOST);
        assert_eq!(turn_hold_by(Some("soon")), TURN_HOLD_FOR);
    }

    /// The power reading, as systemd's `on_ac_power` reads it.
    #[test]
    fn mains_power_is_read_as_systemd_reads_it() {
        let root = std::env::temp_dir().join(format!("swarm-power-{}", uuid::Uuid::new_v4()));
        let supply = |name: &str, files: &[(&str, &str)]| {
            let dir = root.join(name);
            std::fs::create_dir_all(&dir).unwrap();
            for (file, value) in files {
                std::fs::write(dir.join(file), format!("{value}\n")).unwrap();
            }
        };
        assert!(on_mains_in(&root), "no such folder: a desktop");
        std::fs::create_dir_all(&root).unwrap();
        assert!(on_mains_in(&root), "no supplies: a desktop");
        supply("BAT1", &[("type", "Battery"), ("status", "Discharging")]);
        assert!(!on_mains_in(&root), "a battery discharging, nothing online");
        supply("AC1", &[("type", "Mains"), ("online", "0")]);
        assert!(!on_mains_in(&root));
        supply(
            "ucsi-source-psy-USBC000-001",
            &[("type", "USB"), ("online", "1")],
        );
        assert!(!on_mains_in(&root), "a USB-C port may be a source");
        supply("AC1", &[("type", "Mains"), ("online", "1")]);
        assert!(on_mains_in(&root), "the charger is in");
        supply("AC1", &[("type", "Mains"), ("online", "0")]);
        supply("BAT1", &[("type", "Battery"), ("status", "Not charging")]);
        supply(
            "hidpp_battery_0",
            &[
                ("type", "Battery"),
                ("scope", "Device"),
                ("status", "Discharging"),
            ],
        );
        assert!(
            on_mains_in(&root),
            "a mouse's battery is not the computer's"
        );
        supply(
            "BAT1",
            &[
                ("type", "Battery"),
                ("status", "Discharging"),
                ("present", "0"),
            ],
        );
        assert!(on_mains_in(&root), "a battery not present");
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The reading answers on this computer's own system: Windows' call
    /// succeeds and names one of its three lines.
    #[test]
    fn the_power_reading_answers_here() {
        let _ = on_mains_power();
        #[cfg(windows)]
        {
            let line = windows_power_line();
            assert!(matches!(line, Some(0 | 1 | 255)), "{line:?}");
        }
    }
}
