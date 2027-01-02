//! The card's memory asked of CUDA, where NVIDIA's management library gives no reading.
//!
//! A 12 GB card worked and could not be read: from the start of its node on, that
//! library (`super::nvml`) answered nothing while CUDA ran a 4B model at 91 tok/s
//! (2027-01-02, v0.3.373). The node told the swarm "0 MB free", so its peers
//! planned it processor layers only, and no log said so.
//!
//! CUDA says what is free only inside a context, which the daemon must not hold
//! (`daemon::gpu_support::describe_local_gpu`: 137 MB of the card for as long as
//! the node runs). So a short program of our own asks and ends
//! (`swarmllm card-memory`), once a minute at most and only while the library is
//! silent. A model worker has a context and asks it directly
//! (`split::loader::card_free_bytes`).
//!
//! **Between two readings this node's own models are followed**: what OTHER
//! programs hold is taken from the reading ([`Read::of`]), what its models hold
//! from their charges now. A model unloaded since would otherwise count as another
//! program's for a minute, and the next one be given half the card.
//!
//! Prior art: Ollama 0.9 asks NVML, then CUDA's driver; PyTorch's `device_count`
//! falls back from NVML to CUDA with a warning, and its `mem_get_info`, like
//! llama.cpp's, asks CUDA alone. Ollama keeps its last figure where a reading
//! fails; [`KEPT_FOR`] is that, bounded.

use std::process::{Child, Command, Stdio};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use super::nvml::CardMemory;

/// Between two readings: each starts a program and a context on the card.
const EVERY: Duration = Duration::from_secs(60);

/// How long a reading stands once new ones fail.
const KEPT_FOR: Duration = Duration::from_secs(600);

/// The program is ended past this: CUDA starts in well under a second, and not
/// at all while the driver resets the card.
const ANSWERS_WITHIN: Duration = Duration::from_secs(20);

/// What this node's own models are charged on the card now, in MB. Set where a
/// card was described at the start, so nothing is asked on a computer without one.
static CHARGED: OnceLock<Box<dyn Fn() -> u64 + Send + Sync>> = OnceLock::new();

/// What a reading said of other programs, and what this node's models were
/// charged when it was taken.
#[derive(Debug, Clone, Copy)]
struct Read {
    at: Instant,
    total_mb: u64,
    others_mb: u64,
    charged_mb: u64,
}

impl Read {
    /// A load is charged its whole estimate before it takes any of it
    /// (`vram::CHARGES_SETTLE_FOR`), so a reading inside one finds other programs
    /// holding too little, and as much too much free. Less than at the reading
    /// before is believed only where the charge has stood between the two; more,
    /// at once. The first of all has nothing to be held against.
    fn of(card: CardMemory, charged_mb: u64, before: Option<Self>) -> Self {
        let found = card.used_mb.saturating_sub(charged_mb);
        Self {
            at: Instant::now(),
            total_mb: card.total_mb,
            others_mb: match before {
                Some(before) if before.charged_mb != charged_mb => found.max(before.others_mb),
                _ => found,
            },
            charged_mb,
        }
    }

    /// The card once this node's models are charged `now_mb`.
    fn with_charges(&self, now_mb: u64) -> CardMemory {
        CardMemory {
            total_mb: self.total_mb,
            used_mb: self.others_mb.saturating_add(now_mb).min(self.total_mb),
        }
    }
}

#[derive(Default)]
struct Kept {
    last: Option<Read>,
    asked: Option<Instant>,
    asking: bool,
    /// Said that neither answers, once until one does.
    said_neither: bool,
}

static KEPT: Mutex<Kept> = Mutex::new(Kept {
    last: None,
    asked: None,
    asking: false,
    said_neither: false,
});

fn kept() -> std::sync::MutexGuard<'static, Kept> {
    KEPT.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Called once by a daemon whose models go to a card.
#[cfg(feature = "candle-cuda")]
pub(crate) fn ask_cuda_beside(charged_mb: impl Fn() -> u64 + Send + Sync + 'static) {
    let _ = CHARGED.set(Box::new(charged_mb));
}

/// The card's memory by CUDA's last word, for when `nvml` has none. Never waits:
/// a new reading is started beside it, so the first answer is `None`.
pub(crate) fn memory() -> Option<CardMemory> {
    let charged = CHARGED.get()?;
    let mut kept = kept();
    if !kept.asking && kept.asked.is_none_or(|at| at.elapsed() >= EVERY) {
        kept.asking = true;
        kept.asked = Some(Instant::now());
        let asked = std::thread::Builder::new()
            .name("card-by-cuda".into())
            .spawn(move || {
                let before_mb = charged();
                let card = ask();
                self::kept().take(card, before_mb, charged());
            });
        if asked.is_err() {
            kept.asking = false;
        }
    }
    kept.last
        .filter(|read| read.at.elapsed() < KEPT_FOR)
        .map(|read| read.with_charges(charged()))
}

impl Kept {
    /// CUDA's answer, asked while this node's models were charged `before_mb` and
    /// then `after_mb`.
    fn take(&mut self, card: Option<CardMemory>, before_mb: u64, after_mb: u64) {
        self.asking = false;
        let code = super::nvml::unread();
        let why = code.map(super::nvml::what);
        match card {
            // Whose the memory was cannot be told: asked again when next wanted.
            Some(_) if before_mb != after_mb => self.asked = None,
            Some(card) => {
                if self.last.is_none() || self.said_neither {
                    tracing::warn!(
                        why,
                        code,
                        total_mb = card.total_mb,
                        used_mb = card.used_mb,
                        "NVIDIA's management library gives no reading of this graphics card; \
                         its free memory is asked of CUDA instead, once a minute"
                    );
                }
                self.said_neither = false;
                let read = Read::of(card, after_mb, self.last);
                tracing::debug!(
                    used_mb = card.used_mb,
                    charged_mb = after_mb,
                    others_mb = read.others_mb,
                    "the graphics card's memory, by CUDA"
                );
                self.last = Some(read);
            }
            None if self.said_neither => {}
            None => {
                self.said_neither = true;
                tracing::warn!(
                    why,
                    code,
                    "the graphics card's free memory cannot be read, by NVIDIA's management \
                     library or by CUDA: other computers are told there is none"
                );
            }
        }
    }
}

/// Ended and waited for on every way out.
struct Ends(Child);

impl Drop for Ends {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn ask() -> Option<CardMemory> {
    let program = crate::current_exe_path().ok()?;
    let mut asked = Command::new(program)
        .arg("card-memory")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map(Ends)
        .ok()?;
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        let (process, pid) = (asked.0.as_raw_handle(), asked.0.id());
        crate::inference::process_pool::end_with_this_daemon(Some(process), Some(pid));
    }
    let until = Instant::now() + ANSWERS_WITHIN;
    while Instant::now() < until {
        match asked.0.try_wait().ok()? {
            Some(ended) if ended.success() => {
                let mut said = String::new();
                std::io::Read::read_to_string(&mut asked.0.stdout.take()?, &mut said).ok()?;
                return said_of(&said);
            }
            Some(_) => return None,
            None => std::thread::sleep(Duration::from_millis(20)),
        }
    }
    None
}

/// `<total MB> <used MB>`, as [`tell`] prints them.
fn said_of(line: &str) -> Option<CardMemory> {
    let mut words = line.split_whitespace().map(str::parse::<u64>);
    let (total_mb, used_mb) = (words.next()?.ok()?, words.next()?.ok()?);
    (total_mb > 0 && used_mb <= total_mb && words.next().is_none())
        .then_some(CardMemory { total_mb, used_mb })
}

/// `swarmllm card-memory`: the other end of [`ask`]. Its own context counts as used.
#[cfg(feature = "candle-cuda")]
pub(crate) fn tell() -> std::io::Result<()> {
    use candle_core::cuda_backend::cudarc::driver::{sys, CudaContext};
    const MB: usize = 1 << 20;
    // cudarc's loader panics without the driver's library, so ask first.
    // SAFETY: only tries to open the library.
    if !unsafe { sys::is_culib_present() } {
        return Err(std::io::Error::other("no CUDA driver"));
    }
    let (free, total) = CudaContext::new(0)
        .and_then(|card| card.mem_get_info())
        .map_err(|e| std::io::Error::other(format!("{e:?}")))?;
    println!("{} {}", total / MB, (total - free.min(total)).div_ceil(MB));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(used_mb: u64) -> CardMemory {
        CardMemory {
            total_mb: 12_000,
            used_mb,
        }
    }

    /// Another program holds 1,000 MB throughout. A model of 9,000 unloaded after
    /// the reading leaves that room, and one loaded after it takes its own.
    #[test]
    fn a_reading_follows_this_nodes_own_models_until_the_next() {
        let then_now =
            |used_mb, then_mb, now_mb| Read::of(card(used_mb), then_mb, None).with_charges(now_mb);
        assert_eq!(then_now(10_000, 9_000, 0), card(1_000));
        assert_eq!(then_now(1_000, 0, 9_000), card(10_000));
        assert_eq!(then_now(10_000, 9_000, 9_000), card(10_000));
        // Charged more than it took: nothing of other programs' is invented.
        assert_eq!(then_now(8_000, 9_000, 9_000), card(9_000));
        assert_eq!(
            then_now(8_000, 0, 9_000),
            card(12_000),
            "never past the card"
        );
    }

    /// Other programs hold 3,000 MB. A model is charged 8,000 and has taken none of
    /// it when the card is read: read alone, that is 8,000 free once it has gone.
    #[test]
    fn a_reading_inside_a_load_does_not_forget_other_programs() {
        let before = Read::of(card(3_000), 0, None);
        let inside = Read::of(card(3_000), 8_000, Some(before));
        assert_eq!(inside.with_charges(8_000), card(11_000));
        assert_eq!(inside.with_charges(0), card(3_000));

        let loaded = Read::of(card(11_000), 8_000, Some(inside));
        assert_eq!(loaded.others_mb, 3_000);
        let they_ended = Read::of(card(8_000), 8_000, Some(loaded));
        assert_eq!(they_ended.others_mb, 0, "the charge has stood");
        let more_began = Read::of(card(5_000), 0, Some(loaded));
        assert_eq!(more_began.others_mb, 5_000, "believed at once");
    }

    /// A model loaded or went while CUDA was asked: that answer is not kept, and
    /// the next caller asks again without waiting out the minute.
    #[test]
    fn an_answer_the_charges_moved_across_is_asked_again() {
        let mut kept = Kept {
            asked: Some(Instant::now()),
            asking: true,
            ..Kept::default()
        };
        kept.take(Some(card(3_000)), 0, 8_000);
        assert!(kept.last.is_none() && kept.asked.is_none() && !kept.asking);

        kept.asked = Some(Instant::now());
        kept.take(Some(card(11_000)), 8_000, 8_000);
        assert!(kept.asked.is_some());
        assert_eq!(kept.last.expect("kept").others_mb, 3_000);
    }

    #[test]
    fn only_a_whole_answer_is_a_reading() {
        assert_eq!(said_of("12000 1000\n"), Some(card(1_000)));
        for broken in [
            "",
            "12000",
            "12000 1000 7",
            "0 0",
            "1000 12000",
            "card 12000 1000",
        ] {
            assert_eq!(said_of(broken), None, "{broken:?}");
        }
    }

    /// Where no card was described, nothing is started.
    #[test]
    fn nothing_is_asked_where_no_card_was_described() {
        if CHARGED.get().is_none() {
            assert_eq!(memory(), None);
            assert!(!kept().asking);
        }
    }
}
