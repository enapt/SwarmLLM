//! One upload limit for every part this node serves (#335).
//!
//! `ResourcesConfig::shard_upload_mbps` exists so that seeding cannot fill
//! the owner's connection. It used to be applied per REQUEST: each answer
//! slept `bytes / limit` in its own task, so N parts served at once went up at
//! N times the limit (three at once moved at 3 × 1.25 MB/s between two rig
//! nodes, 2026-10-24). libtorrent and Transmission meter upload with ONE
//! session-wide limiter, and so does this: every answer reserves its share of
//! the limit on one shared timeline, and is released when its share ends.
//!
//! A shared limit queues, and a queue needs a bound. A downloader declares a
//! transfer stalled when no chunk has come for `SHARD_STALL_SECS` (30 s) and
//! starts the part again elsewhere, so:
//! - an answer holds at most [`ANSWER_HOLDS_AT_MOST`] of the limit — fewer
//!   bytes than asked where the limit is low. A downloader walks the part by
//!   the bytes it actually received (`new_offset = offset + chunk_len`), every
//!   build since chunking began, so a shorter answer needs no wire change;
//! - no answer is released later than [`RELEASED_WITHIN`] after its request.
//!   Past that the request is answered BUSY (`ShardResponse::busy`, to a
//!   downloader advertising `features::SHARD_BUSY`; empty to an older one).
//!
//! The reservation is made before the disk read, for the bytes the part HAS
//! from the offset asked ([`bytes_to_book`]). Booked for the bytes asked, a
//! request past a part's end held 4 s of the limit and sent nothing: five of
//! them, from any peer, answered every downloader busy for 20 s (pre-release
//! review of v0.3.252). An answer of no bytes goes at once: it holds no share,
//! so it does not wait in the inbound queue either.
//!
//! One timeline served first come, first served lets one downloader keep it
//! full, asking again the moment it is answered, while every other downloader
//! is answered busy (#340). So no NETWORK holds more than
//! [`NETWORK_HOLDS_AT_MOST`] of it — what a node fetching parts at the default
//! concurrency books, 12 of [`RELEASED_WITHIN`]'s 20 s — and the rest is always
//! there for the others. A network, not a key: a key costs nothing
//! to make, and this project counts every share a peer could multiply that way
//! by network (`network::helpers::NetGroup`, #299, #339). libtorrent shares its
//! one limit among peers too (`bandwidth_manager` hands each queued peer its
//! part of every tick's quota), and serves only a few at a time (unchoke
//! slots). A lone downloader loses nothing by it: at the default it is never
//! bounded, and asking for more it still has three answers queued, so the link
//! never runs dry while it asks again.

//!
//! **A reply crossing this computer comes first (#642).** A part upload fills a
//! home uplink, and a split's decode messages (5-30 KB, a round every 0.2-0.8 s)
//! queue behind it in the router: measured 2026-12-21, the 27B's rounds through
//! a card in Australia that was serving this node parts at ~0.8 MB/s computed in
//! ~40 ms and waited a median 270-330 ms on the link against ~150 ms, 8 of 59
//! rounds 1.3-3.8 s. Both kinds of traffic can share one QUIC connection, so no
//! congestion controller can tell them apart; the uploads must step aside here.
//! [`uploads_yield`] is the one answer, read from when inference last crossed
//! this computer either way (`InferenceTraffic::quiet_for`, both ends of a split
//! and every hop): within [`HELD_AFTER_INFERENCE`] a part or header request is
//! answered BUSY past the floor below (the downloader asks another holder at
//! once, or this one when the wait ends, keeping its bytes), and an answer
//! booked earlier is turned BUSY at its release too; within [`SMALL_ANSWERS_AFTER_INFERENCE`] an answer
//! carries at most [`SMALL_ANSWER_BYTES`], so a reply that starts finds at most
//! a small answer per downloader already in the router's queue — a sent answer
//! cannot be recalled, and a whole 8 MiB chunk is ~10 s of a 7 Mbit/s uplink.
//! A/B `SWARMLLM_PARTS_YIELD=0`.
//! Prior art: libtorrent's uTP (LEDBAT, a 75 ms delay target) stops sending
//! against a competing flow and is back within ~1 s, and requests 16 KiB blocks
//! with ~1-2 s queued; Windows BITS and Delivery Optimization use only idle
//! bandwidth with a small floor for progress; Steam throttles downloads while
//! a game streams; TCP-LP holds for 3x the measured delay after an early
//! congestion signal (libtorrent.org/utp.html, blog.libtorrent.org/?p=54,
//! learn.microsoft.com BITS "network bandwidth", RFC 6817, linux tcp_lp.c).
//! Taken: a fast yield at a small grain, a short resume, and a floor — each
//! downloader still gets a small piece every [`HELD_TRICKLE_PER_NETWORK`], as
//! LEDBAT keeps two packets and BITS a trickle, since a downloader takes a long
//! run of busy answers as a failed holder and a sole holder may serve replies
//! for minutes. Not taken: a delay controller (RFC 6817: it may not yield to a
//! light flow that builds no queue, and quinn's controller gets no peer
//! identity to tell flows apart).

use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use crate::network::helpers::NetGroup;

/// How long after the last inference frame crossed this computer its part and
/// header uploads are held (#642): longer than the gap between two rounds of a
/// reply, short enough that the uploads resume within seconds of its end.
pub(super) const HELD_AFTER_INFERENCE: Duration = Duration::from_secs(3);

/// How long after the last inference frame an answer stays small: a
/// conversation's next turn, or an agent's, usually comes within it.
pub(super) const SMALL_ANSWERS_AFTER_INFERENCE: Duration = Duration::from_secs(120);

/// The most one answer carries within [`SMALL_ANSWERS_AFTER_INFERENCE`]: ~0.3 s
/// of a 7 Mbit/s uplink, so a reply that starts waits that long at most behind
/// what is already sent. libtorrent asks 16 KiB blocks; a part answer is one
/// request a round trip, so a larger answer keeps a far downloader's rate.
pub(super) const SMALL_ANSWER_BYTES: u64 = 256 * 1024;

/// The wait a held answer names: a downloader that has no other holder asks
/// again then, and a reply of a minute costs it about a dozen busy answers.
pub(super) const HELD_RETRY: Duration = Duration::from_secs(5);

/// While the uploads are held, each downloader's network still gets one small
/// answer this often: a bulk flow is slowed, never starved (LEDBAT never
/// takes its window under two packets, RFC 6817 § 2.4.2). A downloader takes
/// a run of `MOST_BUSY_ANSWERS` busy answers with no chunk landing as a
/// failure — ~80 s at [`HELD_RETRY`] — and one chunk from this holder ends
/// that run for every part it fetches here (#340), so a computer that serves
/// replies for minutes on end keeps its downloaders (the rig, 2026-12-21: a
/// hold lasted the whole run).
pub(super) const HELD_TRICKLE_PER_NETWORK: Duration = Duration::from_secs(20);

/// The least time between two of those answers, whoever asked: ten networks
/// kept alive at once, at most one piece in the queue at a time.
pub(super) const HELD_TRICKLE_SPACING: Duration = Duration::from_secs(2);

/// The most one of those answers carries: ~0.13 s of an 8 Mbit/s uplink, the
/// most a decode round waits behind it — about one round in a hundred with
/// one downloader.
pub(super) const HELD_TRICKLE_BYTES: u64 = 128 * 1024;

// A downloader hears from a held holder at least twice before it would count
// that holder as failing.
const _: () = assert!(
    HELD_TRICKLE_PER_NETWORK.as_secs() * 2
        <= super::shard_transfer::MOST_BUSY_ANSWERS as u64 * HELD_RETRY.as_secs()
);

/// What this computer's uploads do for the inference crossing its link.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Yield {
    /// No inference crossed lately: uploads as before.
    None,
    /// Inference crossed within [`SMALL_ANSWERS_AFTER_INFERENCE`]: small answers.
    Small,
    /// Inference crossed within [`HELD_AFTER_INFERENCE`]: no answer goes.
    Held,
}

/// What the uploads do, given how long since an inference frame last crossed
/// this computer's link (`None`: never).
pub(super) fn yield_after(quiet_for: Option<Duration>) -> Yield {
    match quiet_for {
        Some(q) if q < HELD_AFTER_INFERENCE => Yield::Held,
        Some(q) if q < SMALL_ANSWERS_AFTER_INFERENCE => Yield::Small,
        _ => Yield::None,
    }
}

/// The one answer to "do this computer's uploads step aside for a reply now?"
/// (#642): read at a request, and again at a booked answer's release
/// ([`turned_busy_at_release`]).
pub(super) fn uploads_yield(traffic: &crate::network::bandwidth::InferenceTraffic) -> Yield {
    if parts_yield_on() {
        yield_after(traffic.quiet_for())
    } else {
        Yield::None
    }
}

/// Whether an answer granted at `granted_at` for release at `release` goes
/// busy instead of its bytes (#642): only one that WAITED for its share, and
/// only if a reply began crossing this computer meanwhile. One released at
/// once was judged at its request — a held computer's small answer
/// ([`HELD_TRICKLE_PER_NETWORK`]) among them, which a second look would turn
/// busy every time.
pub(super) fn turned_busy_at_release(
    granted_at: Instant,
    release: Instant,
    traffic: &crate::network::bandwidth::InferenceTraffic,
) -> bool {
    release > granted_at && uploads_yield(traffic) == Yield::Held
}

/// How long past the round trip a downloader's next request may follow an
/// answer before its answers are made smaller (#642): the time the answer's
/// bytes, and everything sent ahead of them, waited on the way. Bounding it
/// bounds what a reply that starts finds queued ahead of it on this computer's
/// uplink — a sent answer cannot be recalled, and an 8 MiB one is ~9 s of an
/// 8 Mbit/s uplink: the first reply after a quiet spell waited 18-21 s on the
/// rig (2026-12-21). The rate the uplink really carries is never needed: an
/// answer that waited too long is followed late, whatever the cause.
/// Prior art: libtorrent queues at most `send_buffer_watermark_factor` (50 %)
/// of a peer's last-second rate (`peer_connection::fill_send_buffer`), between
/// a floor and a ceiling; draft-cheshire-sbm bounds a send buffer by TIME, not
/// bytes; LEDBAT (RFC 6817) backs off on queueing delay past a target. A rate
/// measured through a bounded queue bounds itself (libtorrent's floor is there
/// for that), and here every answer costs the downloader a round trip, so the
/// size follows the DELAY, not a measured rate.
pub(super) const ANSWER_DELAY_TARGET: Duration = Duration::from_millis(500);

/// A downloader's first answers, until its requests say how its answers fare.
pub(super) const ANSWER_FIRST_BYTES: u64 = 1024 * 1024;

/// The least an answer is made: three at a time keep a 300 ms-away downloader
/// at ~0.6 MB/s, and a 1 Mbit/s uplink waits ~1.5 s behind them.
pub(super) const ANSWER_LEAST_BYTES: u64 = 64 * 1024;

/// A downloader unheard of this long starts again from [`ANSWER_FIRST_BYTES`].
const ANSWER_SIZE_KEPT_FOR: Duration = Duration::from_secs(600);

/// Downloaders and fetches remembered at once; only a bound.
const MOST_ANSWERS_REMEMBERED: usize = 4096;

/// `SWARMLLM_ANSWER_DELAY=0|off|false`: answers are sized by the upload limit
/// alone (before #642's answer sizes), for an A/B inside one binary. Read once.
fn answer_sizes_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_ANSWER_DELAY").ok().as_deref(),
            Some("0") | Some("off") | Some("false")
        )
    })
}

/// The next answer size for a downloader whose last answer, `bytes` long, was
/// followed by its next request `past` after the round trip, its size `size`:
/// smaller in proportion where it waited past [`ANSWER_DELAY_TARGET`], twice
/// as large where it waited under half of it and used the size, never under
/// [`ANSWER_LEAST_BYTES`] nor over a chunk.
pub(super) fn next_answer_bytes(size: u64, bytes: u64, past: Duration) -> u64 {
    let chunk = crate::network::protocol::SHARD_CHUNK_SIZE;
    if past > ANSWER_DELAY_TARGET {
        let fits = bytes as f64 * ANSWER_DELAY_TARGET.as_secs_f64() / past.as_secs_f64();
        (fits as u64).min(size).clamp(ANSWER_LEAST_BYTES, chunk)
    } else if past < ANSWER_DELAY_TARGET / 2 && bytes.saturating_mul(2) >= size {
        size.saturating_mul(2).clamp(ANSWER_LEAST_BYTES, chunk)
    } else {
        size.clamp(ANSWER_LEAST_BYTES, chunk)
    }
}

/// What an answer carries, so the downloader's next request confirms it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) enum Fetched {
    Part(crate::types::ShardId),
    Header(crate::types::ModelId),
}

/// A request as the answer sizes read it ([`UploadPacer::grant`]).
#[derive(Debug, Clone)]
pub(super) struct Asking {
    pub(super) peer: libp2p::PeerId,
    pub(super) what: Fetched,
    /// Where the asked bytes start.
    pub(super) offset: u64,
    /// The least round trip to the downloader, where known
    /// (`SharedState::pair_min_rtt_ms`); unknown counts as none, so its
    /// answers are judged by their whole wait.
    pub(super) base_rtt: Option<Duration>,
}

/// What changed about a downloader's answer size, for the one line each
/// change logs: made smaller for the first time in a while, or whole again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SizeNews {
    Cut { waited_past: Duration, bytes: u64 },
    Whole,
}

/// Each downloader's answer size, and the last answer of each fetch.
#[derive(Debug, Default)]
struct AnswerSizes {
    /// Each downloader's size now, when it last asked, and whether it is cut.
    per_peer: HashMap<libp2p::PeerId, PeerSize>,
    /// The last answer of each (downloader, fetch): where it ends, its bytes,
    /// its release.
    sent: HashMap<(libp2p::PeerId, Fetched), (u64, u64, Instant)>,
}

#[derive(Debug, Clone, Copy)]
struct PeerSize {
    bytes: u64,
    asked_at: Instant,
    cut: bool,
}

impl AnswerSizes {
    /// A request arrived: the answer it follows says how answers to this
    /// downloader fare; returns the most this answer may carry.
    fn on_request(&mut self, now: Instant, asking: &Asking) -> (u64, Option<SizeNews>) {
        self.forget_old(now);
        let size = self.per_peer.entry(asking.peer).or_insert(PeerSize {
            bytes: ANSWER_FIRST_BYTES,
            asked_at: now,
            cut: false,
        });
        size.asked_at = now;
        let mut news = None;
        let followed = self.sent.remove(&(asking.peer, asking.what.clone()));
        if let Some((_, bytes, released)) = followed.filter(|(end, ..)| *end == asking.offset) {
            let past = now
                .saturating_duration_since(released)
                .saturating_sub(asking.base_rtt.unwrap_or_default());
            let was = size.bytes;
            size.bytes = next_answer_bytes(was, bytes, past);
            if size.bytes < was && !size.cut {
                size.cut = true;
                news = Some(SizeNews::Cut {
                    waited_past: past,
                    bytes: size.bytes,
                });
            } else if size.cut && size.bytes >= crate::network::protocol::SHARD_CHUNK_SIZE {
                size.cut = false;
                news = Some(SizeNews::Whole);
            }
        }
        (size.bytes, news)
    }

    /// A request was answered busy without reaching [`UploadPacer::grant`]:
    /// the answer it followed is confirmed by no request that measures it — the
    /// downloader asks again at the same offset after the busy answer's wait,
    /// which judged as the answer's own would cut its answers to the least.
    fn answered_elsewhere(&mut self, peer: libp2p::PeerId, what: Fetched) {
        self.sent.remove(&(peer, what));
    }

    /// An answer was granted: the request that follows it confirms it.
    fn on_answer(&mut self, asking: Asking, bytes: u64, release: Instant) {
        if bytes == 0 {
            return;
        }
        let end = asking.offset.saturating_add(bytes);
        self.sent
            .insert((asking.peer, asking.what), (end, bytes, release));
    }

    fn forget_old(&mut self, now: Instant) {
        if self.per_peer.len() + self.sent.len() < MOST_ANSWERS_REMEMBERED {
            return;
        }
        let fresh = |at: &Instant| now.saturating_duration_since(*at) < ANSWER_SIZE_KEPT_FOR;
        self.per_peer.retain(|_, s| fresh(&s.asked_at));
        self.sent.retain(|_, (_, _, released)| fresh(released));
        // Still full of fresh ones: an attack's shape, not a swarm's — start over.
        if self.per_peer.len() + self.sent.len() >= MOST_ANSWERS_REMEMBERED {
            self.per_peer.clear();
            self.sent.clear();
        }
    }
}

/// `SWARMLLM_PARTS_YIELD=0|off|false`: uploads never step aside for inference
/// (before #642), for an A/B inside one binary. Read once.
fn parts_yield_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_PARTS_YIELD").ok().as_deref(),
            Some("0") | Some("off") | Some("false")
        )
    })
}

/// The longest stretch of the upload limit one answer holds. At the default
/// 10 Mbps that is 5 MB of an 8 MiB chunk; at 100 Mbps the whole chunk.
pub(super) const ANSWER_HOLDS_AT_MOST: Duration = Duration::from_secs(4);

/// No answer is released later than this after its request: two thirds of the
/// downloader's `SHARD_STALL_SECS`, leaving the rest for the bytes to cross.
pub(super) const RELEASED_WITHIN: Duration = Duration::from_secs(super::SHARD_STALL_SECS * 2 / 3);

/// The most of the timeline one network's answers hold at once (#340): the
/// answers of a node fetching as many parts at once as nodes do by default
/// (`DEFAULT_MAX_CONCURRENT_DOWNLOADS` × [`ANSWER_HOLDS_AT_MOST`], 12 s), so
/// such a node is never answered busy for its share. Half the window (10 s)
/// did: its third part waited every round and raced its siblings for the next
/// free share, and in the rig one part lost 16 times in a minute and left the
/// holder (2026-10-27). The rest of the window is there for everyone else.
pub(super) const NETWORK_HOLDS_AT_MOST: Duration = Duration::from_secs(
    ANSWER_HOLDS_AT_MOST.as_secs() * crate::config::DEFAULT_MAX_CONCURRENT_DOWNLOADS as u64,
);

// One answer always fits a network holding nothing, or a network alone could
// be answered busy for ever; and whoever else asks finds two answers' room.
const _: () = assert!(ANSWER_HOLDS_AT_MOST.as_secs() < NETWORK_HOLDS_AT_MOST.as_secs());
const _: () = assert!(
    NETWORK_HOLDS_AT_MOST.as_secs() + 2 * ANSWER_HOLDS_AT_MOST.as_secs()
        <= RELEASED_WITHIN.as_secs()
);

/// `SWARMLLM_UPLOAD_SHARE=0|off|false`: no network's share is bounded (before
/// #340), for an A/B inside one binary. Read once.
pub(super) fn network_share_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_UPLOAD_SHARE").ok().as_deref(),
            Some("0") | Some("off") | Some("false")
        )
    })
}

/// What an answer to a part request may book for: the bytes asked, at most one
/// chunk (`SHARD_CHUNK_SIZE`), and at most what the part has from `offset` —
/// the same bound the read applies (`shard_transfer::read_shard_chunk_async`),
/// so a share is never booked for bytes that will not be sent.
pub(super) fn bytes_to_book(part_len: u64, offset: u64, asked: u64) -> u64 {
    asked
        .min(crate::network::protocol::SHARD_CHUNK_SIZE)
        .min(part_len.saturating_sub(offset))
}

/// What a part request may be given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Grant {
    /// Serve `bytes` (never more than asked) and send them at `release`.
    Serve { bytes: u64, release: Instant },
    /// Answer busy, for `why`. An answer asked for `retry_after` from now
    /// would be admitted (would be, for [`BusyWhy::Inference`], if the reply has
    /// ended by then).
    Busy { retry_after: Duration, why: BusyWhy },
}

/// Why an answer is busy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BusyWhy {
    /// The limit is spoken for past [`RELEASED_WITHIN`].
    Queue,
    /// This network already holds its share ([`NETWORK_HOLDS_AT_MOST`]).
    NetworkShare,
    /// A reply is crossing this computer ([`Yield::Held`], #642).
    Inference,
}

/// The one timeline every served part's share of the upload limit is booked on.
#[derive(Debug, Default)]
pub(super) struct UploadPacer {
    /// When the last booked share ends; `None` before the first.
    next_free: Option<Instant>,
    /// Every share not yet released, oldest first: the timeline only grows at
    /// its end, so booking order is release order. At most one per answer
    /// waiting to be sent, and those are bounded by the inbound queue.
    booked: VecDeque<Booked>,
    /// The hold for a reply in force (#642), said once when it ends
    /// ([`Self::note_yield`]).
    held: Option<Hold>,
    /// Each downloader's answer size ([`next_answer_bytes`], #642).
    sizes: AnswerSizes,
}

/// A hold for a reply crossing this computer (#642).
#[derive(Debug)]
struct Hold {
    since: Instant,
    /// Answers it turned busy.
    busy_answers: u32,
    /// Small answers it let through ([`HELD_TRICKLE_PER_NETWORK`]).
    small_answers: u32,
    /// When each network last had one; cleared with the hold.
    small_to: HashMap<Option<NetGroup>, Instant>,
    /// When anyone last had one.
    last_small: Option<Instant>,
}

impl Hold {
    fn new(since: Instant) -> Self {
        Self {
            since,
            busy_answers: 0,
            small_answers: 0,
            small_to: HashMap::new(),
            last_small: None,
        }
    }

    /// Whether `from` may have a small answer now, noting it if so.
    fn lets_a_small_answer_through(&mut self, now: Instant, from: Option<NetGroup>) -> bool {
        let spaced = |last: Option<&Instant>, gap: Duration| {
            last.is_none_or(|t| now.saturating_duration_since(*t) >= gap)
        };
        if !spaced(self.last_small.as_ref(), HELD_TRICKLE_SPACING)
            || !spaced(self.small_to.get(&from), HELD_TRICKLE_PER_NETWORK)
        {
            self.busy_answers = self.busy_answers.saturating_add(1);
            return false;
        }
        self.last_small = Some(now);
        self.small_to.insert(from, now);
        self.small_answers = self.small_answers.saturating_add(1);
        true
    }
}

/// What changed about the hold for a reply, for the one line each change logs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HoldNews {
    Began,
    Ended {
        held_for: Duration,
        busy_answers: u32,
        small_answers: u32,
    },
}

/// One answer's share of the timeline.
#[derive(Debug, Clone, Copy)]
struct Booked {
    /// The network its request came from; `None` when shares are not bounded.
    from: Option<NetGroup>,
    release: Instant,
    hold: Duration,
}

impl Booked {
    /// What is left of this share at `now`.
    fn left(&self, now: Instant) -> Duration {
        self.hold.min(self.release.saturating_duration_since(now))
    }
}

/// The shortest wait a busy answer names.
const BUSY_WAIT_LEAST: Duration = Duration::from_secs(1);

impl UploadPacer {
    /// Book a share of the limit for an answer asked to carry `asked` bytes,
    /// at `mbps` (read live by the caller; 0 = no limit, served at once), for a
    /// request from the network `from` (`None`: shares not bounded, the A/B
    /// [`network_share_on`]), while this computer's uploads do `yielding` for
    /// the inference crossing its link ([`uploads_yield`], #642) — required, so
    /// no upload path books a share without saying it was asked. Reached only
    /// through [`Self::grant`].
    fn reserve(
        &mut self,
        now: Instant,
        asked: u64,
        mbps: u64,
        from: Option<NetGroup>,
        yielding: Yield,
    ) -> Grant {
        if asked == 0 {
            return Grant::Serve {
                bytes: 0,
                release: now,
            };
        }
        let asked = match yielding {
            Yield::Held => {
                let hold = self.held.get_or_insert_with(|| Hold::new(now));
                if hold.lets_a_small_answer_through(now, from) {
                    // Nothing else is booked while the uploads are held, so
                    // the piece goes at once, whatever the limit.
                    return Grant::Serve {
                        bytes: asked.min(HELD_TRICKLE_BYTES),
                        release: now,
                    };
                }
                return Grant::Busy {
                    retry_after: HELD_RETRY,
                    why: BusyWhy::Inference,
                };
            }
            Yield::Small => asked.min(SMALL_ANSWER_BYTES),
            Yield::None => asked,
        };
        if mbps == 0 {
            return Grant::Serve {
                bytes: asked,
                release: now,
            };
        }
        while self.booked.front().is_some_and(|b| b.release <= now) {
            self.booked.pop_front();
        }
        let bytes_per_sec = mbps.saturating_mul(125_000);
        // The limit is a whole number of Mbps, so a share is never under
        // 500 KB (4 s at 1 Mbps): no floor is needed.
        let most = bytes_per_sec.saturating_mul(ANSWER_HOLDS_AT_MOST.as_secs());
        let bytes = asked.min(most);
        let hold = Duration::from_secs_f64(bytes as f64 / bytes_per_sec as f64);
        let start = self.next_free.filter(|t| *t > now).unwrap_or(now);
        let release = start + hold;
        let waits = release.duration_since(now);
        let queue_waits = (waits > RELEASED_WITHIN).then(|| waits.saturating_sub(RELEASED_WITHIN));
        let network_waits = from.and_then(|from| self.network_waits(now, from, hold));
        if let Some(wait) = queue_waits.max(network_waits) {
            return Grant::Busy {
                retry_after: wait.max(BUSY_WAIT_LEAST),
                why: if network_waits.is_some_and(|w| Some(w) >= queue_waits) {
                    BusyWhy::NetworkShare
                } else {
                    BusyWhy::Queue
                },
            };
        }
        self.next_free = Some(release);
        self.booked.push_back(Booked {
            from,
            release,
            hold,
        });
        Grant::Serve { bytes, release }
    }

    /// The one way an upload path is given its answer: the request confirms
    /// the answer it follows, whose wait sizes this one ([`next_answer_bytes`],
    /// #642; A/B `SWARMLLM_ANSWER_DELAY=0`), the asked bytes are cut to that
    /// size and booked on the timeline ([`Self::reserve`]), and a served answer
    /// is noted for the request that will follow it.
    pub(super) fn grant(
        &mut self,
        now: Instant,
        asking: Asking,
        asked: u64,
        mbps: u64,
        from: Option<NetGroup>,
        yielding: Yield,
    ) -> (Grant, Option<SizeNews>) {
        let (most, news) = if answer_sizes_on() {
            self.sizes.on_request(now, &asking)
        } else {
            (u64::MAX, None)
        };
        let grant = self.reserve(now, asked.min(most), mbps, from, yielding);
        if let Grant::Serve { bytes, release } = grant {
            self.sizes.on_answer(asking, bytes, release);
        }
        (grant, news)
    }

    /// A part request answered busy BEFORE [`Self::grant`] (the inbound queue
    /// full): the answer it followed is judged by no request — its retry, a
    /// busy wait later, measures the wait (pre-release review, 2026-12-21).
    pub(super) fn answered_busy_before_grant(&mut self, peer: libp2p::PeerId, what: Fetched) {
        self.sizes.answered_elsewhere(peer, what);
    }

    /// Note what the uploads do for inference now, and say whether the hold
    /// for a reply began or ended: once each, for the one line each logs. A
    /// hold that begins frees the timeline — every share booked before it is
    /// answered busy at its release ([`uploads_yield`] again), so it must not
    /// keep the requests after the hold waiting behind bytes never sent.
    ///
    /// Asked only as a request comes in, so a hold's end is NOTED at the first
    /// request after it, however late: `quiet_for`, how long since inference
    /// last crossed, says when it ended (2026-12-22: a hold read as 68 minutes
    /// long, the time until the next downloader asked).
    pub(super) fn note_yield(
        &mut self,
        now: Instant,
        yielding: Yield,
        quiet_for: Option<Duration>,
    ) -> Option<HoldNews> {
        match (yielding, self.held.is_some()) {
            (Yield::Held, true) => None,
            (Yield::Held, false) => {
                self.held = Some(Hold::new(now));
                self.booked.clear();
                self.next_free = None;
                Some(HoldNews::Began)
            }
            (_, true) => self.held.take().map(|hold| HoldNews::Ended {
                held_for: now.saturating_duration_since(hold.since).saturating_sub(
                    quiet_for
                        .unwrap_or_default()
                        .saturating_sub(HELD_AFTER_INFERENCE),
                ),
                busy_answers: hold.busy_answers,
                small_answers: hold.small_answers,
            }),
            (_, false) => None,
        }
    }

    /// An answer booked before a hold and turned busy at its release by it
    /// ([`turned_busy_at_release`]): counted on the hold, as a busy answer at a
    /// request is.
    fn count_turned_busy(&mut self, now: Instant) -> Option<HoldNews> {
        let news = self.note_yield(now, Yield::Held, None);
        if let Some(hold) = self.held.as_mut() {
            hold.busy_answers = hold.busy_answers.saturating_add(1);
        }
        news
    }

    /// How long until `from` may hold `hold` more of the timeline, if it may
    /// not now: what is left of its shares, and `hold`, may not pass
    /// [`NETWORK_HOLDS_AT_MOST`]. Its shares end oldest first, and one that has
    /// not begun waits for the one before it to end, so the wait is to the end
    /// of the first share whose end leaves enough room.
    fn network_waits(&self, now: Instant, from: NetGroup, hold: Duration) -> Option<Duration> {
        let its = || self.booked.iter().filter(move |b| b.from == Some(from));
        let held: Duration = its().map(|b| b.left(now)).sum();
        let mut over = (held + hold).checked_sub(NETWORK_HOLDS_AT_MOST)?;
        if over.is_zero() {
            return None;
        }
        for share in its() {
            let left = share.left(now);
            if left >= over {
                return Some(share.release.saturating_duration_since(now));
            }
            over -= left;
        }
        // `hold` alone is past the bound: never, as an answer holds at most
        // ANSWER_HOLDS_AT_MOST.
        Some(BUSY_WAIT_LEAST)
    }
}

impl super::NetworkManager {
    /// What this computer's uploads do for the inference crossing its link
    /// now ([`uploads_yield`]), for an upload about to be booked — noted on the
    /// timeline, a hold's start and end logged once each.
    pub(super) fn uploads_yield_now(&mut self) -> Yield {
        let traffic = &self.shared_state.metrics.inference;
        let yielding = uploads_yield(traffic);
        let quiet_for = traffic.quiet_for();
        let news = self
            .upload_pacer
            .note_yield(Instant::now(), yielding, quiet_for);
        log_hold_news(news);
        yielding
    }

    /// A request as the answer sizes read it: the downloader, what it fetches,
    /// from where, and the least round trip to it (#642).
    pub(super) fn asking(&self, peer: libp2p::PeerId, what: Fetched, offset: u64) -> Asking {
        let base_rtt = self
            .peer_to_node
            .get(&peer)
            .and_then(|node| {
                self.shared_state
                    .pair_min_rtt_ms(self.shared_state.identity.node_id(), node.value())
            })
            .filter(|ms| ms.is_finite() && *ms >= 0.0)
            .map(|ms| Duration::from_secs_f64(f64::from(ms) / 1000.0));
        Asking {
            peer,
            what,
            offset,
            base_rtt,
        }
    }

    /// An answer booked before a hold, turned busy at its release by the hold
    /// (#642): counted on the hold, as a busy answer at a request is.
    pub(super) fn note_answer_held_at_release(&mut self) {
        let news = self.upload_pacer.count_turned_busy(Instant::now());
        log_hold_news(news);
    }
}

/// The one line each change of a downloader's answer size logs (#642).
pub(super) fn log_size_news(peer: &libp2p::PeerId, news: Option<SizeNews>) {
    match news {
        Some(SizeNews::Cut { waited_past, bytes }) => tracing::info!(
            %peer,
            waited_past_ms = waited_past.as_millis() as u64,
            answer_kb = bytes / 1024,
            "DIAG: answers to this downloader made smaller — they waited on the way (#642)"
        ),
        Some(SizeNews::Whole) => tracing::info!(
            %peer,
            "DIAG: answers to this downloader whole again (#642)"
        ),
        None => {}
    }
}

fn log_hold_news(news: Option<HoldNews>) {
    match news {
        Some(HoldNews::Began) => {
            tracing::info!("DIAG: part uploads held while a reply crosses this computer (#642)")
        }
        Some(HoldNews::Ended {
            held_for,
            busy_answers,
            small_answers,
        }) => tracing::info!(
            held_ms = held_for.as_millis() as u64,
            busy_answers,
            small_answers,
            "DIAG: part uploads resumed after a reply crossed this computer (#642)"
        ),
        None => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHUNK: u64 = crate::network::protocol::SHARD_CHUNK_SIZE;

    fn served(g: Grant) -> (u64, Instant) {
        match g {
            Grant::Serve { bytes, release } => (bytes, release),
            Grant::Busy { .. } => panic!("expected a share, got {g:?}"),
        }
    }

    /// The defect: three parts served at once each slept its own `bytes /
    /// limit` and went up together at three times the limit. Booked on one
    /// timeline, each answer starts where the last one's share ends, so
    /// together they never pass the limit.
    #[test]
    fn parts_served_at_once_share_one_limit() {
        let mut pacer = UploadPacer::default();
        let now = Instant::now();
        let (b1, r1) = served(pacer.reserve(now, CHUNK, 10, None, Yield::None));
        let (b2, r2) = served(pacer.reserve(now, CHUNK, 10, None, Yield::None));
        let (b3, r3) = served(pacer.reserve(now, CHUNK, 10, None, Yield::None));
        // 10 Mbps = 1.25 MB/s: an answer holds 4 s, 5 MB of the 8 MiB asked.
        assert_eq!(b1, 5_000_000);
        assert_eq!((b2, b3), (b1, b1));
        let secs = |r: Instant| r.duration_since(now).as_secs_f64();
        assert!((secs(r1) - 4.0).abs() < 0.01, "{}", secs(r1));
        assert!((secs(r2) - 8.0).abs() < 0.01, "{}", secs(r2));
        assert!((secs(r3) - 12.0).abs() < 0.01, "{}", secs(r3));
        // Bytes out over the time they took: the limit, not three times it.
        let rate = (b1 + b2 + b3) as f64 / secs(r3);
        assert!((rate - 1_250_000.0).abs() < 1_000.0, "{rate}");
    }

    /// Past what can be released within the downloader's patience, the
    /// answer is busy — with a wait after which it would be admitted — and a
    /// busy answer books nothing.
    #[test]
    fn a_queue_past_its_bound_answers_busy_and_books_nothing() {
        let mut pacer = UploadPacer::default();
        let now = Instant::now();
        for _ in 0..5 {
            served(pacer.reserve(now, CHUNK, 10, None, Yield::None)); // releases at 4, 8, … 20 s
        }
        match pacer.reserve(now, CHUNK, 10, None, Yield::None) {
            Grant::Busy { retry_after, why } => {
                assert_eq!(retry_after, Duration::from_secs(4), "24 s − 20 s");
                assert_eq!(why, BusyWhy::Queue);
            }
            g => panic!("expected busy, got {g:?}"),
        }
        // Nothing was booked by the refusal: once the queue has drained by
        // the wait it named, the same request is served.
        let later = now + Duration::from_secs(4);
        let (_, release) = served(pacer.reserve(later, CHUNK, 10, None, Yield::None));
        assert_eq!(release.duration_since(now), Duration::from_secs(24));
        assert!(RELEASED_WITHIN < Duration::from_secs(super::super::SHARD_STALL_SECS));
    }

    fn network(last: u8) -> NetGroup {
        NetGroup::Direct(crate::network::helpers::Network::Host(
            std::net::IpAddr::from([10, 0, 0, last]),
        ))
    }

    /// The defect (#340): one downloader asking again as fast as it is
    /// answered filled the timeline, and everyone else was answered busy. Now
    /// a network holds at most its share of it, and another network is served.
    #[test]
    fn one_network_never_holds_more_than_its_share_of_the_window() {
        let now = Instant::now();
        let (greedy, other) = (network(1), network(2));

        // Unbounded (the A/B arm, and before #340): five answers to one
        // network fill the 20 s window; the other network is turned away.
        let mut pacer = UploadPacer::default();
        for _ in 0..5 {
            served(pacer.reserve(now, CHUNK, 10, None, Yield::None));
        }
        assert!(matches!(
            pacer.reserve(now, CHUNK, 10, Some(other), Yield::None),
            Grant::Busy {
                why: BusyWhy::Queue,
                ..
            }
        ));

        // Bounded: three 4 s answers are 12 s; a fourth would be 16 s.
        let mut pacer = UploadPacer::default();
        for _ in 0..3 {
            served(pacer.reserve(now, CHUNK, 10, Some(greedy), Yield::None));
        }
        match pacer.reserve(now, CHUNK, 10, Some(greedy), Yield::None) {
            Grant::Busy { retry_after, why } => {
                assert_eq!(
                    retry_after,
                    Duration::from_secs(4),
                    "when its first share ends"
                );
                assert_eq!(why, BusyWhy::NetworkShare);
            }
            g => panic!("expected busy, got {g:?}"),
        }
        // The other network is served, after what is already booked.
        let (_, release) = served(pacer.reserve(now, CHUNK, 10, Some(other), Yield::None));
        assert_eq!(release.duration_since(now), Duration::from_secs(16));
        // At the wait it was named, the greedy network is served again.
        let later = now + Duration::from_secs(4);
        let (_, release) = served(pacer.reserve(later, CHUNK, 10, Some(greedy), Yield::None));
        assert_eq!(release.duration_since(now), Duration::from_secs(20));
        assert_eq!(NETWORK_HOLDS_AT_MOST, Duration::from_secs(12));
    }

    /// A node fetching as many parts at once as nodes do by default is never
    /// answered busy for its share: each part asks again when its answer
    /// leaves, and the three always fit. With half the window as the bound
    /// (10 s), the third part was turned away every round, raced the others
    /// for the next free share and, in the rig, lost 16 times in a minute and
    /// left the holder (2026-10-27).
    #[test]
    fn a_node_fetching_at_the_default_concurrency_is_never_answered_busy() {
        let now = Instant::now();
        let alone = network(1);
        let mut pacer = UploadPacer::default();
        let mut asks: Vec<Instant> = vec![now; crate::config::DEFAULT_MAX_CONCURRENT_DOWNLOADS];
        for _ in 0..12 {
            for at in asks.iter_mut() {
                match pacer.reserve(*at, CHUNK, 10, Some(alone), Yield::None) {
                    Grant::Serve { release, .. } => *at = release,
                    g => panic!("a part at the default concurrency was answered {g:?}"),
                }
            }
        }
    }

    /// A downloader alone loses nothing: by the time the bound lets it book
    /// again, the link is still busy with what it booked before, so its shares
    /// run back to back at the full limit.
    #[test]
    fn a_lone_network_keeps_the_link_busy() {
        let now = Instant::now();
        let alone = network(1);
        let mut pacer = UploadPacer::default();
        let mut releases = Vec::new();
        let mut at = now;
        // Three parts at once, each asking again the moment it may.
        while releases.len() < 12 {
            match pacer.reserve(at, CHUNK, 10, Some(alone), Yield::None) {
                Grant::Serve { release, .. } => releases.push(release),
                Grant::Busy { retry_after, .. } => at += retry_after,
            }
        }
        for pair in releases.windows(2) {
            assert_eq!(pair[1] - pair[0], Duration::from_secs(4), "{releases:?}");
        }
        let rate = 12.0 * 5_000_000.0 / releases[11].duration_since(now).as_secs_f64();
        assert!((rate - 1_250_000.0).abs() < 1_000.0, "{rate}");
    }

    /// A request for bytes the part does not have books nothing: a peer asking
    /// past a part's end, over and over, cannot hold the limit other
    /// downloaders share.
    #[test]
    fn a_request_past_a_parts_end_books_nothing() {
        let mut pacer = UploadPacer::default();
        let now = Instant::now();
        let part_len = 100 * 1024 * 1024;
        assert_eq!(bytes_to_book(part_len, u64::MAX, CHUNK), 0);
        assert_eq!(bytes_to_book(part_len, part_len, CHUNK), 0);
        for _ in 0..50 {
            let asked = bytes_to_book(part_len, u64::MAX, CHUNK);
            served(pacer.reserve(now, asked, 10, None, Yield::None));
        }
        let (bytes, release) = served(pacer.reserve(
            now,
            bytes_to_book(part_len, 0, CHUNK),
            10,
            None,
            Yield::None,
        ));
        assert_eq!(bytes, 5_000_000, "a real request still gets its full share");
        assert_eq!(release.duration_since(now), Duration::from_secs(4));
        // An answer of no bytes goes at once, behind no share — so it does not
        // wait in the inbound queue either.
        assert_eq!(
            pacer.reserve(now, 0, 10, None, Yield::None),
            Grant::Serve {
                bytes: 0,
                release: now
            }
        );
        // The last chunk books only what is left; a request is never booked
        // past one chunk.
        assert_eq!(bytes_to_book(part_len, part_len - 10, CHUNK), 10);
        assert_eq!(bytes_to_book(part_len, 0, u64::MAX), CHUNK);
    }

    /// A high limit serves the whole chunk asked for; no limit is no wait; the
    /// lowest limit still sends 500 KB an answer; a share that ended in the
    /// past holds nothing back.
    #[test]
    fn an_answer_is_cut_only_by_a_low_limit() {
        let now = Instant::now();
        let (bytes, release) =
            served(UploadPacer::default().reserve(now, CHUNK, 100, None, Yield::None));
        assert_eq!(bytes, CHUNK, "50 MB a share at 100 Mbps: the chunk whole");
        assert!(release.duration_since(now) < Duration::from_secs(1));
        assert_eq!(
            UploadPacer::default().reserve(now, CHUNK, 0, None, Yield::None),
            Grant::Serve {
                bytes: CHUNK,
                release: now
            }
        );
        let (bytes, release) =
            served(UploadPacer::default().reserve(now, CHUNK, 1, None, Yield::None));
        assert_eq!(bytes, 500_000, "4 s at 1 Mbps");
        assert_eq!(release.duration_since(now), Duration::from_secs(4));
        // A share that ended in the past does not hold the next one back.
        let mut pacer = UploadPacer::default();
        served(pacer.reserve(now, CHUNK, 10, None, Yield::None));
        let (_, release) =
            served(pacer.reserve(now + Duration::from_secs(60), CHUNK, 10, None, Yield::None));
        assert_eq!(
            release.duration_since(now + Duration::from_secs(60)),
            Duration::from_secs(4)
        );
    }

    /// The window a reply holds the uploads for, and the longer one it keeps
    /// their answers small for; nothing before the first inference frame.
    #[test]
    fn a_reply_holds_the_uploads_then_keeps_them_small_then_lets_them_go() {
        let s = Duration::from_secs;
        assert_eq!(yield_after(None), Yield::None, "no inference yet");
        assert_eq!(yield_after(Some(Duration::ZERO)), Yield::Held);
        assert_eq!(yield_after(Some(Duration::from_millis(2_999))), Yield::Held);
        assert_eq!(yield_after(Some(HELD_AFTER_INFERENCE)), Yield::Small);
        assert_eq!(yield_after(Some(s(119))), Yield::Small);
        assert_eq!(
            yield_after(Some(SMALL_ANSWERS_AFTER_INFERENCE)),
            Yield::None
        );
        // A conversation's rounds come every 0.2-0.8 s, so the hold spans them.
        assert!(HELD_AFTER_INFERENCE > s(1));
    }

    /// The defect (#642): a computer serving a split's rounds kept sending
    /// parts at full speed, and the rounds queued behind them in its uplink.
    /// A frame that just crossed holds every answer past a downloader's one
    /// small piece — at no limit too, where nothing else would wait — and an
    /// empty answer still goes.
    #[test]
    fn a_reply_crossing_this_computer_turns_a_part_request_busy() {
        let traffic = crate::network::bandwidth::InferenceTraffic::default();
        assert_eq!(yield_after(traffic.quiet_for()), Yield::None);
        traffic.record_in(5_460);
        let yielding = yield_after(traffic.quiet_for());
        assert_eq!(yielding, Yield::Held, "a result just arrived");
        let now = Instant::now();
        for mbps in [0, 10, 100] {
            let mut pacer = UploadPacer::default();
            assert_eq!(
                pacer.reserve(now, CHUNK, mbps, None, yielding),
                Grant::Serve {
                    bytes: HELD_TRICKLE_BYTES,
                    release: now
                },
                "the floor's piece, at {mbps} Mbps"
            );
            for _ in 0..3 {
                assert_eq!(
                    pacer.reserve(now, CHUNK, mbps, None, yielding),
                    Grant::Busy {
                        retry_after: HELD_RETRY,
                        why: BusyWhy::Inference
                    },
                    "at {mbps} Mbps"
                );
            }
        }
        assert_eq!(
            UploadPacer::default().reserve(now, 0, 10, None, yielding),
            Grant::Serve {
                bytes: 0,
                release: now
            },
            "an answer of no bytes holds nothing"
        );
    }

    /// After a reply, an answer carries a small piece, at any limit: a reply
    /// that starts then waits behind that much at most, not a whole chunk.
    #[test]
    fn after_a_reply_an_answer_carries_a_small_piece() {
        let now = Instant::now();
        assert_eq!(
            UploadPacer::default().reserve(now, CHUNK, 0, None, Yield::Small),
            Grant::Serve {
                bytes: SMALL_ANSWER_BYTES,
                release: now
            }
        );
        let (bytes, release) =
            served(UploadPacer::default().reserve(now, CHUNK, 10, None, Yield::Small));
        assert_eq!(bytes, SMALL_ANSWER_BYTES);
        assert!(
            release.duration_since(now) < Duration::from_millis(250),
            "its share, not 4 s"
        );
        let (bytes, _) = served(UploadPacer::default().reserve(now, 4_096, 10, None, Yield::Small));
        assert_eq!(bytes, 4_096, "never more than asked");
    }

    /// A hold that begins frees the timeline, so the requests after it are not
    /// queued behind answers it turned busy; it ends once, with its count.
    #[test]
    fn a_hold_frees_the_timeline_and_is_said_once_each_way() {
        let now = Instant::now();
        let mut pacer = UploadPacer::default();
        for _ in 0..4 {
            served(pacer.reserve(now, CHUNK, 10, None, Yield::None)); // up to 16 s out
        }
        assert_eq!(
            pacer.note_yield(now, Yield::Held, None),
            Some(HoldNews::Began)
        );
        assert_eq!(pacer.note_yield(now, Yield::Held, None), None, "said once");
        assert_eq!(pacer.note_yield(now, Yield::Held, None), None);
        served(pacer.reserve(now, CHUNK, 10, None, Yield::Held)); // the floor's piece
        for _ in 0..2 {
            assert!(matches!(
                pacer.reserve(now, CHUNK, 10, None, Yield::Held),
                Grant::Busy { .. }
            ));
        }
        assert_eq!(pacer.count_turned_busy(now), None);
        // The next request comes an hour on; inference last crossed 2 s in.
        let later = now + Duration::from_secs(3600);
        let quiet_for = Some(Duration::from_secs(3598));
        assert_eq!(
            pacer.note_yield(later, Yield::None, quiet_for),
            Some(HoldNews::Ended {
                held_for: Duration::from_secs(5),
                busy_answers: 3,
                small_answers: 1
            })
        );
        assert_eq!(
            pacer.note_yield(later, Yield::None, quiet_for),
            None,
            "said once"
        );
        let (_, release) = served(pacer.reserve(later, CHUNK, 10, None, Yield::None));
        assert_eq!(
            release.duration_since(later),
            Duration::from_secs(4),
            "not behind the 16 s booked before the hold"
        );
    }

    /// A hold that lasts minutes — a computer serving replies back to back,
    /// as the rig's did (2026-12-21) — must not starve its downloaders into
    /// failing it: each network gets one small piece every
    /// HELD_TRICKLE_PER_NETWORK, never two pieces within HELD_TRICKLE_SPACING.
    #[test]
    fn a_long_hold_still_sends_each_downloader_a_small_piece() {
        let a = Some(NetGroup::UNADDRESSED);
        let b = None;
        let t0 = Instant::now();
        let at = |secs: u64| t0 + Duration::from_secs(secs);
        let mut pacer = UploadPacer::default();
        assert_eq!(
            pacer.note_yield(t0, Yield::Held, None),
            Some(HoldNews::Began)
        );
        let piece =
            |g: Grant| matches!(g, Grant::Serve { bytes, .. } if bytes == HELD_TRICKLE_BYTES);
        assert!(piece(pacer.reserve(at(0), CHUNK, 10, a, Yield::Held)));
        assert!(
            !piece(pacer.reserve(at(1), CHUNK, 10, b, Yield::Held)),
            "spaced from the last piece"
        );
        assert!(piece(pacer.reserve(at(2), CHUNK, 10, b, Yield::Held)));
        let mut pieces_to_a = 0;
        for secs in (5..=80).step_by(5) {
            if piece(pacer.reserve(at(secs), CHUNK, 10, a, Yield::Held)) {
                pieces_to_a += 1;
            }
        }
        assert_eq!(pieces_to_a, 4, "at 20, 40, 60 and 80 s");
        assert!(
            HELD_TRICKLE_PER_NETWORK.as_secs() * 2
                <= u64::from(super::super::shard_transfer::MOST_BUSY_ANSWERS)
                    * HELD_RETRY.as_secs(),
            "a downloader hears twice before it would count this holder as failing"
        );
        assert!(!turned_busy_at_release(
            at(80),
            at(80),
            &crate::network::bandwidth::InferenceTraffic::default()
        ));
        let traffic = crate::network::bandwidth::InferenceTraffic::default();
        traffic.record_out(5_460);
        let now = Instant::now();
        assert!(
            !turned_busy_at_release(now, now, &traffic),
            "a piece released at once was judged at its request"
        );
        assert!(
            turned_busy_at_release(now, now + Duration::from_secs(1), &traffic),
            "one that waited for its share is judged again"
        );
    }

    fn asking(peer: libp2p::PeerId, offset: u64) -> Asking {
        Asking {
            peer,
            what: Fetched::Part(crate::types::ShardId {
                model_id: crate::types::ModelId("m".into()),
                index: 3,
            }),
            offset,
            base_rtt: Some(Duration::from_millis(200)),
        }
    }

    /// An answer whose next request came 8.4 s past the round trip (an 8 MiB
    /// answer up an 8 Mbit/s uplink) makes the next ~0.5 s of it; one followed
    /// at once lets the size double back, never past a chunk nor under the
    /// least.
    #[test]
    fn an_answer_that_waited_on_the_way_makes_the_next_smaller() {
        let ms = Duration::from_millis;
        let cut = next_answer_bytes(CHUNK, CHUNK, ms(8_400));
        assert!((480_000..=520_000).contains(&cut), "{cut}");
        assert_eq!(
            next_answer_bytes(cut, cut, ms(100)),
            cut * 2,
            "grows when quick"
        );
        assert_eq!(
            next_answer_bytes(cut, 1_000, ms(100)),
            cut,
            "an answer far under the size says nothing of it"
        );
        assert_eq!(next_answer_bytes(cut, cut, ms(400)), cut, "held between");
        assert_eq!(
            next_answer_bytes(CHUNK, CHUNK, ms(10)),
            CHUNK,
            "never past a chunk"
        );
        assert_eq!(
            next_answer_bytes(
                ANSWER_LEAST_BYTES,
                ANSWER_LEAST_BYTES,
                Duration::from_secs(60)
            ),
            ANSWER_LEAST_BYTES
        );
    }

    /// The defect (#642's first reply): a downloader's answers were sized by
    /// the configured limit, so a slower uplink queued seconds of them, and a
    /// reply that started found them all ahead of it. The request that follows
    /// an answer sizes the next by how long it took; another downloader keeps
    /// its own size.
    #[test]
    fn a_downloader_whose_answers_wait_is_given_smaller_ones() {
        let (p, q) = (libp2p::PeerId::random(), libp2p::PeerId::random());
        let t0 = Instant::now();
        let mut pacer = UploadPacer::default();
        let serve = |pacer: &mut UploadPacer, at: Instant, who, offset| {
            let (grant, news) = pacer.grant(at, asking(who, offset), CHUNK, 0, None, Yield::None);
            (served(grant).0, news)
        };
        let (first, _) = serve(&mut pacer, t0, p, 0);
        assert_eq!(first, ANSWER_FIRST_BYTES, "a newcomer's first answer");
        // Followed 0.3 s later (0.1 s past the round trip): it grows.
        let (second, _) = serve(&mut pacer, t0 + Duration::from_millis(300), p, first);
        assert_eq!(second, 2 * ANSWER_FIRST_BYTES);
        // Followed 4.2 s past the round trip: cut to what fits half a second.
        let at = t0 + Duration::from_millis(300 + 4_400);
        let (third, news) = serve(&mut pacer, at, p, first + second);
        assert!((240_000..=260_000).contains(&third), "{third}");
        assert!(matches!(news, Some(SizeNews::Cut { .. })), "{news:?}");
        // A request that does not follow the last answer judges nothing.
        let (again, news) = serve(&mut pacer, at, p, 0);
        assert_eq!((again, news), (third, None));
        // Another downloader starts on its own.
        assert_eq!(serve(&mut pacer, at, q, 0).0, ANSWER_FIRST_BYTES);
        // Quick answers bring the size back to a whole chunk, said once.
        let (mut offset, mut at, mut size, mut whole) = (again, at, again, 0);
        for _ in 0..12 {
            at += Duration::from_millis(250);
            let (bytes, news) = serve(&mut pacer, at, p, offset);
            if news == Some(SizeNews::Whole) {
                whole += 1;
            }
            offset += bytes;
            size = bytes;
        }
        assert_eq!((size, whole), (CHUNK, 1));
    }

    /// Pre-release review (2026-12-21): a request answered busy before the
    /// pacer is asked (the inbound queue full) left its answer unconfirmed, so
    /// the retry a busy wait later was judged as that answer's own wait and
    /// cut the downloader's answers to the least. The busy answer lets the
    /// record go; the retry judges nothing.
    #[test]
    fn a_busy_answer_before_the_pacer_is_asked_cuts_no_answer_size() {
        let p = libp2p::PeerId::random();
        let t0 = Instant::now();
        let mut pacer = UploadPacer::default();
        let (grant, _) = pacer.grant(t0, asking(p, 0), CHUNK, 0, None, Yield::None);
        let first = served(grant).0;
        let what = asking(p, first).what;
        pacer.answered_busy_before_grant(p, what);
        let retry = t0 + Duration::from_secs(5);
        let (grant, news) = pacer.grant(retry, asking(p, first), CHUNK, 0, None, Yield::None);
        assert_eq!((served(grant).0, news), (ANSWER_FIRST_BYTES, None));
    }
}
