//! The graphics card's memory pool: a worker keeps what it frees while it is
//! serving, and hands it back once it has been idle for [`IDLE_TRIM`]
//! (`docs/FUTURE_WORK.md` #146, deep dive).
//!
//! **Why.** cudarc allocates every candle buffer with `cuMemAllocAsync` from
//! the device's current memory pool and frees into it. A pool's release
//! threshold defaults to ZERO — "all unused memory in the pool is released
//! back to the OS during every synchronization operation" (NVIDIA, "Using the
//! CUDA Stream-Ordered Memory Allocator", part 1) — and nothing in cudarc,
//! candle or this repo raised it. This worker synchronizes at every admission
//! (#121's budget reading) and whenever a token's logits come back to the
//! host, so each admission's buffers and each prefix-cache snapshot went back
//! to the driver and were fetched again fresh. On WSL2 a fresh allocation is a
//! trip through the host's GPU channel, and on the dev machine that trip grew
//! ~1000× over two days of Windows uptime (the same first snapshot copy:
//! 0.007 s at 8 h, 8.8 s at 49 h) until a worker admitting several chats
//! stalled 2-60 s per admission and the PC hung (gotchas #754, #755).
//!
//! **What others do.** PyTorch's `cudaMallocAsync` backend sets the threshold
//! to `UINT64_MAX`; RAPIDS RMM holds its pool for the process's life; ggml
//! plans its buffers once. NVIDIA (part 2): "Exclusive to a single process:
//! use the maximum release threshold", but "Shared among cooperating
//! processes: … set each process pool to an appropriate value to avoid any
//! one process monopolizing all device memory." A node's workers DO share the
//! card — one process per model, beside the desktop — and the driver reclaims
//! a pool's unused memory only "to enable an unrelated memory allocation
//! request in the SAME process to succeed" (part 1), never for another one.
//!
//! **So, two halves:**
//! - While a worker serves, its pool keeps everything
//!   ([`keep_freed_memory`], threshold max), and what the pool holds unused is
//!   counted as free FOR THIS PROCESS ([`reusable_bytes`], read by the KV
//!   budget) — otherwise #121's refusal would come straight back, since
//!   `cuMemGetInfo` reports kept memory as used.
//! - Once the worker has had nothing to do for [`IDLE_TRIM`], it hands the
//!   unused part back ([`trim`]), so another worker, or a model the daemon
//!   wants to load, sees the room. The daemon reads the card through
//!   `nvidia-smi`, which cannot tell a worker's kept memory from another
//!   program's.
//!
//! `SWARMLLM_CUDA_POOL_KEEP=0` leaves the pool at the driver's default and
//! never trims — the A/B inside one binary.
//!
//! **And a measurement of the slowdown itself** ([`probe_once`]): the first
//! time a worker picks the card it times `PROBE_ALLOCATIONS` fresh
//! allocations straight from the driver, the shape of the step that slowed.
//! Every worker logs the figure; past [`SLOW_FRESH_ALLOCATIONS`] the daemon
//! tells the owner, once, that restarting Windows restores it
//! ([`SlowCardNotice`]). Nothing here changes what the node does — the pool
//! above and `card_pace` are the defences; this is the diagnosis the owner can
//! act on, which neither of them gives. microsoft/WSL#41701 (open, 2026-10-01)
//! reports the same shape with no fix from Microsoft or NVIDIA; the one remedy
//! reported to work besides a reboot is `pnputil /restart-device` on the card,
//! too risky to suggest for a card that drives the display. The PC here
//! crashed twice at 52-54 h of Windows uptime (gotchas #754, #762).

use candle_core::Device;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// How long a worker with nothing to do keeps its freed card memory.
///
/// A conversation's next turn, an agent's next call and a batch of chats all
/// arrive within seconds of the last; a person reading a long reply may take
/// a minute or two, and pays one fresh allocation — what every admission paid
/// before this module. Well inside the daemon's own idle unload
/// (`inference.idle_unload_secs`, 5 minutes by default), which retires the
/// whole worker and frees everything anyway.
pub(crate) const IDLE_TRIM: Duration = Duration::from_secs(60);

/// A pool's two figures, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PoolUsage {
    /// Card memory the pool holds, in use or not (`RESERVED_MEM_CURRENT`).
    pub(crate) reserved: u64,
    /// Of that, what live buffers occupy (`USED_MEM_CURRENT`).
    pub(crate) used: u64,
}

impl PoolUsage {
    /// What this process can allocate from the pool without asking the driver.
    pub(crate) fn reusable(self) -> u64 {
        self.reserved.saturating_sub(self.used)
    }
}

/// Which of a card's memory pools (FUTURE_WORK #367 (d)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PoolKind {
    /// The device's own pool: the weights and every forward's scratch.
    Forward,
    /// The pool long-lived buffers made inside a forward come from — a
    /// conversation's cache, a decode graph's boundary pair, a cached layout
    /// — where the card was given one ([`give_caches_their_own_pool`]).
    Cache,
}

/// A card's pools, read together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardPools {
    pub(crate) forward: PoolUsage,
    /// `None` where the long-lived buffers share the forward pool.
    pub(crate) cache: Option<PoolUsage>,
}

impl CardPools {
    /// Both pools as one: what this process holds of the card, and what its
    /// live buffers occupy.
    pub(crate) fn total(self) -> PoolUsage {
        let cache = self.cache.unwrap_or(PoolUsage {
            reserved: 0,
            used: 0,
        });
        PoolUsage {
            reserved: self.forward.reserved.saturating_add(cache.reserved),
            used: self.forward.used.saturating_add(cache.used),
        }
    }

    /// What this process can allocate without the driver finding it more
    /// memory — each pool's idle memory counts for the other: a fresh
    /// allocation "can make CUDA free unused memory from any pool on the
    /// device in the same process" (NVIDIA, "Using the CUDA Stream-Ordered
    /// Memory Allocator", part 1).
    pub(crate) fn reusable(self) -> u64 {
        self.total().reusable()
    }

    /// The figures of `kind`'s pool (`None`: the card has no such pool).
    pub(crate) fn of(self, kind: PoolKind) -> Option<PoolUsage> {
        match kind {
            PoolKind::Forward => Some(self.forward),
            PoolKind::Cache => self.cache,
        }
    }
}

/// Whether long-lived card buffers come from a pool of their own (on unless
/// `SWARMLLM_CUDA_CACHE_POOL=0`, the A/B inside one binary).
#[cfg(feature = "candle-cuda")]
fn cache_pool_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| keep_enabled_for(std::env::var("SWARMLLM_CUDA_CACHE_POOL").ok().as_deref()))
}

/// Give `device` the second memory pool that buffers made inside a forward
/// but outliving it are allocated from (FUTURE_WORK #367 (d)), keeping what it
/// frees as the device's own pool does ([`keep_freed_memory`]; all of it
/// unless `SWARMLLM_CUDA_POOL_KEEP=0`). Called beside it by the split loader's
/// device choice, the one place a worker picks the card. A no-op on the
/// processor, on a card without memory pools and under
/// `SWARMLLM_CUDA_CACHE_POOL=0`.
///
/// **Why.** A conversation's cache grows INSIDE a forward, one buffer per
/// layer between the forward's temporaries (`SeqCache::append`); a decode
/// graph's boundary pair and the device's cached layouts are made there too.
/// Out of one pool, each such buffer pins the 32 MB chunk it landed in, and
/// the temporaries freed around it are pieces the pool can neither hand back —
/// `cuMemPoolTrimTo` "cannot release OS allocations that back outstanding
/// asynchronous allocations" — nor fit a forward into: measured, the memory a
/// full trim could not give back grew with the conversation, 63 → 121 MB, and
/// with these buffers in a pool of their own stayed at 47 MB (2026-12-04,
/// `~/swarmllm-gate/deep/cg/stuck367_1204/`). vLLM keeps its cache in a pool of
/// its own the same way (`CuMemAllocator.use_memory_pool`); llama.cpp
/// allocates its cache as a buffer of its own and reserves the graph's
/// scratch once (`ggml_gallocr_reserve`).
pub(crate) fn give_caches_their_own_pool(device: &Device) {
    #[cfg(feature = "candle-cuda")]
    if let Device::Cuda(dev) = device {
        if !cache_pool_enabled() {
            static TOLD: std::sync::Once = std::sync::Once::new();
            TOLD.call_once(|| {
                tracing::info!(
                    "DIAG: card caches share the forwards' memory pool (SWARMLLM_CUDA_CACHE_POOL=0)"
                )
            });
            return;
        }
        let keep = if keep_enabled() { u64::MAX } else { 0 };
        match dev.give_long_lived_pool(keep) {
            Ok(true) => tracing::info!(
                "DIAG: card caches have a memory pool of their own — each forward's scratch \
                 is freed whole into the device's pool (#367 (d))"
            ),
            Ok(false) => {}
            Err(e) => tracing::warn!(
                error = %e,
                "card memory: could not give the caches a pool of their own — they share \
                 the forwards' pool, as before"
            ),
        }
    }
    let _ = device;
}

/// Whether an idle worker packs its card caches back together after it trims
/// (`KvCacheStore::compact_card_caches`): only where they have a pool of their
/// own, on unless `SWARMLLM_CUDA_CACHE_COMPACT=0` (the A/B inside one binary).
pub(crate) fn compacts_caches_at_idle(device: &Device) -> bool {
    caches_have_their_own_pool(device) && compact_setting() != Some(false)
}

/// `SWARMLLM_CUDA_CACHE_COMPACT`, read once: `Some(false)` off, `Some(true)`
/// under `=always` (every idle, whatever [`worth_packing`] says — the arm a
/// rig measures the packing itself with), `None` the default.
fn compact_setting() -> Option<bool> {
    static SETTING: OnceLock<Option<bool>> = OnceLock::new();
    *SETTING.get_or_init(
        || match std::env::var("SWARMLLM_CUDA_CACHE_COMPACT").ok().as_deref() {
            Some("always") => Some(true),
            v if !keep_enabled_for(v) => Some(false),
            _ => None,
        },
    )
}

/// The least memory the cache pool must hold that a full trim could not give
/// back before the idle packing runs: two of the pool's 32 MB chunks, so a
/// packing can always free at least one (#367 (d)).
pub(crate) const PACK_STUCK_MIN_BYTES: u64 = 64 << 20;

/// The least share of what a pass would copy (the card-held caches and the
/// card-kept saved prompts) that must be stuck — below it the packing copies
/// much to free little, and a request arriving waits behind the copy. Redis's
/// active defrag starts at the same 10% (`active-defrag-threshold-lower`),
/// beside a floor in bytes (`active-defrag-ignore-bytes`, here
/// [`PACK_STUCK_MIN_BYTES`]). Measured against what moves, never against the
/// pool: the pool holds the weights too, which never move.
pub(crate) const PACK_STUCK_MIN_PCT: u64 = 10;

/// One of the cache pool's chunks — what a packing must be able to free to
/// be worth running again (`left_by_the_last` in [`worth_packing`]).
pub(crate) const POOL_CHUNK_BYTES: u64 = 32 << 20;

/// Whether the cache pool, read right after a full trim, holds enough memory
/// it could not give back for the idle packing to be worth its time: at least
/// [`PACK_STUCK_MIN_BYTES`] and [`PACK_STUCK_MIN_PCT`] of `moves` (what the
/// pass would copy), and
/// a chunk more than the last packing left (`left_by_the_last`, 0 before the
/// first). Packed, the stuck memory falls under one chunk, so it runs again
/// only once the caches' regrowth has spread them out again; where buffers
/// that never move hold more than that (a decode graph's boundary pairs, the
/// cached layouts), the third condition keeps it from moving everything at
/// every pause for nothing. `SWARMLLM_CUDA_CACHE_COMPACT=always` packs
/// whenever anything is stuck.
pub(crate) fn worth_packing(cache: PoolUsage, left_by_the_last: u64, moves: u64) -> bool {
    worth_packing_with(
        cache,
        left_by_the_last,
        moves,
        compact_setting() == Some(true),
    )
}

fn worth_packing_with(cache: PoolUsage, left_by_the_last: u64, moves: u64, always: bool) -> bool {
    let stuck = cache.reusable();
    stuck > 0 && stuck >= packing_line_with(left_by_the_last, moves, always)
}

/// The stuck memory at and past which [`worth_packing`] says yes — the one
/// statement of its three conditions, which the pass between turns reads to
/// learn whether a trim is worth making at all ([`cache_stuck_past`]). 0 under
/// `SWARMLLM_CUDA_CACHE_COMPACT=always`.
pub(crate) fn packing_line(left_by_the_last: u64, moves: u64) -> u64 {
    packing_line_with(left_by_the_last, moves, compact_setting() == Some(true))
}

fn packing_line_with(left_by_the_last: u64, moves: u64, always: bool) -> u64 {
    if always {
        return 0;
    }
    PACK_STUCK_MIN_BYTES
        .max(moves.saturating_mul(PACK_STUCK_MIN_PCT).div_ceil(100))
        .max(left_by_the_last.saturating_add(POOL_CHUNK_BYTES))
}

/// How long a worker waits after a message before it packs its card caches in
/// the pause between turns (#367 (d), `model_worker::pack_between_turns`).
/// The idle packing waits [`IDLE_TRIM`], and an agent sending its next turn
/// within seconds of each reply never gives it one: saved prompts kept on the
/// card stranded the cache pool 59 → 157 MB over 24 turns with no packing
/// (12-05). Redis's active defrag runs its bounded cycles while it serves for
/// the same reason. Two seconds: past a client's immediate follow-up, inside
/// an agent's tool run.
const PACK_GAP_DEFAULT: Duration = Duration::from_secs(2);

/// `SWARMLLM_CUDA_CACHE_PACK_GAP`, read once: whole seconds, `0` (or an off
/// word) for no packing between turns, unset for [`PACK_GAP_DEFAULT`]. Never
/// [`IDLE_TRIM`] or longer — the idle step packs by then.
pub(crate) fn pack_gap() -> Option<Duration> {
    static GAP: OnceLock<Option<Duration>> = OnceLock::new();
    *GAP.get_or_init(|| {
        pack_gap_for(
            std::env::var("SWARMLLM_CUDA_CACHE_PACK_GAP")
                .ok()
                .as_deref(),
        )
    })
}

fn pack_gap_for(value: Option<&str>) -> Option<Duration> {
    let gap = match value.map(str::trim) {
        None | Some("") => PACK_GAP_DEFAULT,
        Some(v) => match v.parse::<u64>() {
            Ok(secs) => Duration::from_secs(secs),
            Err(_) if keep_enabled_for(Some(v)) => PACK_GAP_DEFAULT,
            Err(_) => return None,
        },
    };
    (!gap.is_zero() && gap < IDLE_TRIM).then_some(gap)
}

/// The cache pool read after a full trim, where at least `line` of it is
/// stuck — memory no trim gives back — and something is (#367 (d), the pass
/// between turns). Learned without emptying the pool when it is not: a first
/// trim keeps `line` idle past what is in use, so the chunks the next turn's
/// caches take again stay with the pool, and only where that leaves `line`
/// idle all the same is the rest trimmed and read. `None` under the line, off
/// a card, without a cache pool, or where the driver would not say.
pub(crate) fn cache_stuck_past(device: &Device, line: u64) -> Option<PoolUsage> {
    #[cfg(feature = "candle-cuda")]
    if let Device::Cuda(dev) = device {
        return match cuda::cache_stuck_past(dev, line) {
            Ok(read) => read,
            Err(e) => {
                tracing::debug!(error = %e, "card cache pool: could not read what it holds stuck");
                None
            }
        };
    }
    let _ = (device, line);
    None
}

/// Hand what the cache pool alone holds idle back to the driver and read it —
/// the pass between turns' trim, which leaves the forwards' pool to the next
/// turn. `None` off a card or without a cache pool.
pub(crate) fn trim_cache_pool(device: &Device) -> Option<PoolUsage> {
    #[cfg(feature = "candle-cuda")]
    if let Device::Cuda(dev) = device {
        return match cuda::trim_cache_pool(dev) {
            Ok(read) => read,
            Err(e) => {
                tracing::debug!(error = %e, "card cache pool: could not hand idle memory back");
                None
            }
        };
    }
    let _ = device;
    None
}

/// Whether `device`'s long-lived buffers come from a pool of their own — a
/// forward's take on the device's pool then holds none of them. No driver
/// call, so it is safe beside a capture.
pub(crate) fn caches_have_their_own_pool(device: &Device) -> bool {
    #[cfg(feature = "candle-cuda")]
    if let Device::Cuda(dev) = device {
        return dev.long_lived_pool().is_some();
    }
    let _ = device;
    false
}

/// Whether the pool keeps what it frees (on unless `SWARMLLM_CUDA_POOL_KEEP=0`).
pub(crate) fn keep_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| keep_enabled_for(std::env::var("SWARMLLM_CUDA_POOL_KEEP").ok().as_deref()))
}

/// The switch's reading of the variable, apart from its `OnceLock` so a test
/// can ask it twice.
fn keep_enabled_for(v: Option<&str>) -> bool {
    !matches!(v, Some("0") | Some("off") | Some("false"))
}

/// Raise the release threshold of `device`'s memory pool to the maximum, once
/// per process. A no-op on the processor, on a card without memory pools
/// (cudarc then allocates synchronously and there is no pool to configure),
/// and under `SWARMLLM_CUDA_POOL_KEEP=0`.
///
/// Called by the split loader's device choice, the one place a worker picks
/// the card, so no model reaches the card without it.
pub(crate) fn keep_freed_memory(device: &Device) {
    #[cfg(feature = "candle-cuda")]
    if let Device::Cuda(dev) = device {
        static DONE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        DONE.get_or_init(|| {
            if !keep_enabled() {
                tracing::info!(
                    "DIAG: card memory pool left at the driver default — freed memory goes \
                     back at every synchronize (SWARMLLM_CUDA_POOL_KEEP=0)"
                );
                return;
            }
            match cuda::set_release_threshold(dev, u64::MAX) {
                Ok(true) => tracing::info!(
                    "DIAG: card memory pool keeps freed memory while serving \
                     (release threshold max; handed back after {} s idle)",
                    IDLE_TRIM.as_secs()
                ),
                Ok(false) => tracing::info!(
                    "DIAG: card has no memory pool — allocations are synchronous, nothing to keep"
                ),
                Err(e) => tracing::warn!(
                    error = %e,
                    "card memory pool: could not raise the release threshold — freed \
                     memory goes back at every synchronize, as before"
                ),
            }
        });
    }
    let _ = device;
}

/// The figures of `device`'s own pool — the forwards', [`PoolKind::Forward`]
/// — or `None` on the processor, on a card without memory pools, or when the
/// driver will not say. Both pools: [`pools`].
pub(crate) fn usage(device: &Device) -> Option<PoolUsage> {
    #[cfg(feature = "candle-cuda")]
    if let Device::Cuda(dev) = device {
        return cuda::usage(dev).ok().flatten();
    }
    let _ = device;
    None
}

/// Every pool of `device`, read together — `None` where [`usage`] is.
pub(crate) fn pools(device: &Device) -> Option<CardPools> {
    #[cfg(feature = "candle-cuda")]
    if let Device::Cuda(dev) = device {
        return cuda::pools(dev).ok().flatten();
    }
    let _ = device;
    None
}

/// The most `device`'s pool has had in use since the last call (since the
/// process started, the first time), the count then started again — what one
/// forward needed at its peak, when called after each (`prof::dump_and_reset`).
/// `None` on the processor or a card without a pool.
pub(crate) fn take_peak_use(device: &Device) -> Option<u64> {
    #[cfg(feature = "candle-cuda")]
    if let Device::Cuda(dev) = device {
        return cuda::take_peak_use(dev).ok().flatten();
    }
    let _ = device;
    None
}

/// [`take_peak_use`] without the reset: the peak since the last reset, for a
/// reader that must not take it from the profile's per-forward report
/// (`SplitModel`'s prompt measurement, #138 (1e)).
pub(crate) fn peak_use(device: &Device) -> Option<u64> {
    #[cfg(feature = "candle-cuda")]
    if let Device::Cuda(dev) = device {
        return cuda::peak_use(dev).ok().flatten();
    }
    let _ = device;
    None
}

/// Bytes `device`'s copy ring holds now (#138 (1d)): forward-pool memory in
/// use while the ring exists — made by the first copy beside the card's work,
/// given back by an idle [`trim`], made again by the next copy. 0 on the
/// processor.
pub(crate) fn copy_ring_bytes(device: &Device) -> u64 {
    #[cfg(feature = "candle-cuda")]
    if let Device::Cuda(dev) = device {
        return dev.copy_ring_bytes();
    }
    let _ = device;
    0
}

/// Bytes this process may allocate on `device` from memory its pool already
/// holds — added to `cuMemGetInfo`'s free figure wherever this process asks
/// "how much room do I have". Zero when unknown: conservative, never larger
/// than the truth. Every pool's ([`CardPools::reusable`]).
pub(crate) fn reusable_bytes(device: &Device) -> u64 {
    pools(device).map_or(0, CardPools::reusable)
}

/// [`reusable_bytes`] of one pool: what an allocation there finds without
/// growing it. 0 for a pool `device` does not have.
pub(crate) fn reusable_in(device: &Device, kind: PoolKind) -> u64 {
    pools(device)
        .and_then(|p| p.of(kind))
        .map_or(0, PoolUsage::reusable)
}

/// Make `kind`'s pool on `device` hold one free block of `bytes` — one growth
/// at most, none when it already holds one — so the forward that follows
/// allocates from memory the pool has. Called before a prompt forward that
/// sends RAM-held weights to the card (`SplitModel::begin_prompt_measure`,
/// FUTURE_WORK #292): the forward pool for its scratch, the cache pool for the
/// cache it adds.
///
/// **Why.** Under WSL2, once a process has sent pageable copies to the card,
/// growing the pool stalls the calling thread for 0.2-9 s at a time, the card
/// idle: a probe whose growths took 0.5-7 ms stalled 0.16-2.2 s at 11 of 30
/// once it had copied 1.2 GB (`growprobe.py`, Windows up 87 h), and a Gemma 4
/// 26B-A4B prompt with its experts in RAM read its first 512-token chunk in
/// 23.6-24.8 s, and in 8.6-8.7 s primed (gotcha #883).
/// A pool that holds the forward's memory first grows nowhere in it (the same
/// probe primed with 1.2 GB: every allocation inside it 0.0 ms, after the
/// copies too). NVIDIA's sample of the stream-ordered allocator raises the
/// release threshold so that "the application is no longer allocating/freeing
/// memory from the OS" at steady state (`streamOrderedAllocation.cu`); RAPIDS
/// RMM's pool takes its initial size up front. The pool keeps the block
/// ([`keep_freed_memory`]) and counts it as this process's room
/// ([`reusable_bytes`]), so no budget reading moves. Returns how long it took,
/// `None` when nothing was done: the processor, no such pool, a capture under
/// way, `SWARMLLM_PROMPT_POOL_PRIME=0` (the A/B), or the driver refused.
pub(crate) fn prime(device: &Device, kind: PoolKind, bytes: u64) -> Option<Duration> {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("SWARMLLM_PROMPT_POOL_PRIME").as_deref() != Ok("0"));
    if !on || bytes == 0 {
        return None;
    }
    #[cfg(feature = "candle-cuda")]
    if let Device::Cuda(dev) = device {
        let started = Instant::now();
        return match cuda::prime(dev, kind, bytes as usize) {
            Ok(true) => Some(started.elapsed()),
            Ok(false) => None,
            Err(e) => {
                tracing::debug!(error = %e, bytes, pool = ?kind, "card pool: could not be primed");
                None
            }
        };
    }
    let _ = (device, kind);
    None
}

/// Before `kind`'s pool is primed with a block of `bytes`: where the driver has
/// not that much and `leave` beside it, hand back everything the pool holds idle
/// and answer the block it now has room for. `None` where the block fits as it
/// is, or the pool could not be trimmed: [`prime`] as ever.
///
/// Idle memory is room to every budget here ([`reusable_bytes`]) but lies in
/// pieces around what stayed, and a block that finds none large enough is new
/// memory: a prompt forward beside a full card held 84-281 MB past its own take,
/// whatever its width, and left a 14B's 8 GB card 0-60 MB free where 200 were
/// promised (2026-12-30, #829). PyTorch's `cudaMallocAsync` allocator trims its
/// pool to nothing and asks again when the driver refuses; under WSL2 it never
/// refuses, it spills, so the pieces go before the forward. The caller has just
/// synchronized. `SWARMLLM_PROMPT_POOL_PIECES=keep`, the A/B.
pub(crate) fn hand_back_pieces(
    device: &Device,
    kind: PoolKind,
    bytes: u64,
    leave: u64,
) -> Option<u64> {
    if !pieces_go_back() {
        return None;
    }
    #[cfg(feature = "candle-cuda")]
    if let Device::Cuda(dev) = device {
        return match cuda::hand_back_pieces(dev, kind, bytes.saturating_add(leave)) {
            Ok(free) => free.map(|free| bytes.min(free.saturating_sub(leave))),
            Err(e) => {
                tracing::debug!(error = %e, pool = ?kind, "card pool: its pieces could not go back");
                None
            }
        };
    }
    let _ = (device, kind, bytes, leave);
    None
}

fn pieces_go_back() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_PROMPT_POOL_PIECES").as_deref() != Ok("keep"))
        && keep_enabled()
}

/// What the cache pool holds idle past the `keep_idle` bytes this forward's
/// caches take goes back to the driver, as far as it is short of the `needs`
/// bytes a prompt forward asks of it. That memory is room to every budget
/// ([`reusable_bytes`]), but a forward's scratch comes from the other pool, and
/// `hold_driver_margin` gives back no more than the margin's worth: a wide
/// forward was promised the rest and grew past the card for it (#829). Prior
/// art: PyTorch's `cudaMallocAsync` allocator trims its one pool to 0 and asks
/// again when the driver refuses (`CUDAMallocAsyncAllocator.cpp`); here two
/// pools share the card, so the other one gives too. Returns the MB released,
/// `None` where nothing was due.
pub(crate) fn cache_pool_lends(device: &Device, keep_idle: u64, needs: u64) -> Option<u64> {
    if !pieces_go_back() {
        return None;
    }
    #[cfg(feature = "candle-cuda")]
    if let Device::Cuda(dev) = device {
        let before = pools(device)?.cache?;
        let free = cuda::driver_free(dev).ok()?;
        let keep = cache_pool_keeps(before, keep_idle, free, needs)?;
        let (after, _) = cuda::trim_keeping(dev, PoolKind::Cache, keep).ok()??;
        return Some(before.reserved.saturating_sub(after.reserved) >> 20).filter(|mb| *mb > 0);
    }
    let _ = (device, keep_idle, needs);
    None
}

/// [`cache_pool_lends`], apart from the driver: the bytes the pool may keep.
#[cfg(any(feature = "candle-cuda", test))]
fn cache_pool_keeps(pool: PoolUsage, keep_idle: u64, driver_free: u64, needs: u64) -> Option<u64> {
    let keep = bytes_to_keep_for_margin(pool, driver_free, needs)?
        .max(pool.used.saturating_add(keep_idle));
    (keep < pool.reserved).then_some(keep)
}

/// Hand what every pool holds unused back to the driver, after synchronizing
/// so buffers freed on the stream count as unused. Returns the figures before
/// and after, or `None` where there is nothing to trim or it could not be read.
pub(crate) fn trim(device: &Device) -> Option<(CardPools, CardPools)> {
    #[cfg(feature = "candle-cuda")]
    if let Device::Cuda(dev) = device {
        return cuda::trim(dev).ok().flatten();
    }
    let _ = device;
    None
}

/// Whether the pool hands memory back when the driver's own free memory falls
/// under the card's margin (on unless `SWARMLLM_CUDA_POOL_MARGIN=0`, the A/B).
#[cfg(any(feature = "candle-cuda", test))]
fn margin_held() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| keep_enabled_for(std::env::var("SWARMLLM_CUDA_POOL_MARGIN").ok().as_deref()))
}

/// How many bytes the pool may keep so that the driver's free memory is
/// `margin` again: what it holds less the shortfall, never less than what
/// live buffers occupy. `None` when nothing need go — the driver already has
/// its margin, or the pool holds nothing idle to give.
#[cfg(any(feature = "candle-cuda", test))]
pub(crate) fn bytes_to_keep_for_margin(
    pool: PoolUsage,
    driver_free: u64,
    margin: u64,
) -> Option<u64> {
    let short = margin.checked_sub(driver_free).filter(|s| *s > 0)?;
    let give = short.min(pool.reusable());
    (give > 0).then(|| pool.reserved - give)
}

/// Keep the DRIVER's free memory at `margin` by handing back the shortfall
/// from what the pool holds idle (FUTURE_WORK #385). Called by the card's one
/// budget reading (`kv_budget::device_free_and_total_bytes`), right after its
/// synchronize, with that reading's figures. Returns the pool's figures and the
/// driver's free memory after a trim that released something; `None` when none
/// was due, none was released, or it could not be done.
///
/// **Why.** With the release threshold at its maximum ([`keep_freed_memory`])
/// the pool never gives memory back while it serves, and its idle bytes count
/// as this process's room ([`reusable_bytes`]). Under one steady chat the pool
/// still took a fresh 32 MB block from the driver every few minutes while
/// holding 450-1,200 MB idle — its peak use flat at ~5.9 GB, its reservation
/// 6,560 → 6,688 MB and the driver's free memory 288 → 137 MB in 15 minutes,
/// far under the 409 MB margin (Llama-3.1-8B on an 8 GB card, ~3,100-token
/// prompts, saved prompts on the card, 2026-10-31). The budget saw none of it:
/// idle plus driver-free stayed above the margin. Nothing then stops the
/// driver running dry — a 14B on a 12 GB card did, in 4-6 minutes, and was
/// moved to the processor (the field report behind #384/#385).
///
/// **What others do.** PyTorch's caching allocator reclaims cached blocks once
/// the card's use passes `garbage_collection_threshold`, "to avoid triggering
/// expensive sync-and-reclaim-all", and its `cudaMallocAsync` backend, which
/// keeps the threshold at `UINT64_MAX` as this module does, synchronizes and
/// calls `cudaMemPoolTrimTo(pool, 0)` before it reports out of memory
/// (`c10/cuda/CUDAMallocAsyncAllocator.cpp`). This keeps only the shortfall's
/// worth, so the memory the pool reuses turn after turn stays with it (#146).
/// `cuMemPoolTrimTo` releases only blocks no live buffer touches; what it
/// cannot release stays counted as before.
///
/// **The cache pool gives first** (#367 (d)): what it holds idle is what a
/// finished conversation's cache let go and the room a growth left behind,
/// where the forward pool's idle memory is the scratch the next forward takes
/// again — trimmed, it is fetched fresh at that forward ([`prime`] grows it
/// back in one block). The forward pool gives only the shortfall left.
#[cfg(any(feature = "candle-cuda", test))]
pub(crate) fn hold_driver_margin(
    device: &Device,
    pools: CardPools,
    driver_free: u64,
    margin: u64,
) -> Option<(CardPools, u64)> {
    if !margin_held() || !keep_enabled() {
        return None;
    }
    #[cfg(feature = "candle-cuda")]
    if let Device::Cuda(dev) = device {
        let given = give_back_for_margin(pools, driver_free, margin, |kind, keep| {
            match cuda::trim_keeping(dev, kind, keep) {
                Ok(read) => read,
                Err(e) => {
                    tracing::debug!(error = %e, pool = ?kind, "card pool: could not hand idle memory back");
                    None
                }
            }
        });
        if let Some((after, free)) = given {
            let (before_total, after_total) = (pools.total(), after.total());
            tracing::debug!(
                released_mb = before_total.reserved.saturating_sub(after_total.reserved) >> 20,
                cache_released_mb = pools
                    .cache
                    .zip(after.cache)
                    .map_or(0, |(b, a)| b.reserved.saturating_sub(a.reserved) >> 20),
                driver_free_mb = driver_free >> 20,
                driver_free_after_mb = free >> 20,
                margin_mb = margin >> 20,
                pool_reserved_mb = after_total.reserved >> 20,
                pool_used_mb = after_total.used >> 20,
                "DIAG: card pool handed idle memory back to keep the driver's margin"
            );
        }
        return given;
    }
    let _ = (device, pools, driver_free, margin);
    None
}

/// [`hold_driver_margin`]'s order, apart from the driver: the cache pool's
/// shortfall first, then — on the driver's free memory as that left it — the
/// forward pool's. `trim(kind, keep)` trims one pool to `keep` bytes and
/// answers its figures and the driver's free memory after, `None` where it
/// could not. `Some` only when something was released.
#[cfg(any(feature = "candle-cuda", test))]
fn give_back_for_margin(
    pools: CardPools,
    driver_free: u64,
    margin: u64,
    mut trim: impl FnMut(PoolKind, u64) -> Option<(PoolUsage, u64)>,
) -> Option<(CardPools, u64)> {
    let mut now = pools;
    let mut free = driver_free;
    let mut released = false;
    for kind in [PoolKind::Cache, PoolKind::Forward] {
        let Some(pool) = now.of(kind) else {
            continue;
        };
        let Some(keep) = bytes_to_keep_for_margin(pool, free, margin) else {
            continue;
        };
        if let Some((after, free_after)) = trim(kind, keep) {
            released |= after.reserved < pool.reserved;
            match kind {
                PoolKind::Cache => now.cache = Some(after),
                PoolKind::Forward => now.forward = after,
            }
            free = free_after;
        }
    }
    released.then_some((now, free))
}

/// Fresh allocations [`probe_once`] times, each [`PROBE_BYTES_EACH`]: 64 MB
/// in 16 calls. The step that slowed (#146's deep dive) was a few hundred MB
/// in ~64 calls, and whether the cost grows per call or per byte is not
/// known — this has some of each, and costs ~ms on a healthy card.
#[cfg(any(feature = "candle-cuda", test))]
pub(crate) const PROBE_ALLOCATIONS: usize = 16;
/// See [`PROBE_ALLOCATIONS`].
#[cfg(any(feature = "candle-cuda", test))]
pub(crate) const PROBE_BYTES_EACH: usize = 4 << 20;

/// A probe at least this slow is worth telling the owner about. ~100× what a
/// healthy card takes; by #146's series (a few hundred MB: 0.007 s at 8 h of
/// Windows uptime, 2.3 s at 24 h, 8.8 s at 49 h) the probe crosses it at
/// roughly a day of uptime, before the 52-54 h where this PC crashed.
pub(crate) const SLOW_FRESH_ALLOCATIONS: Duration = Duration::from_millis(500);

/// [`SLOW_FRESH_ALLOCATIONS`], unless `SWARMLLM_CARD_PROBE_SLOW_MS` says
/// otherwise — for a check that must watch the notice fire end to end on a
/// healthy card (`0` makes every probe slow). Read in both processes: the
/// worker's log line and the daemon's notice agree on what "slow" means.
fn slow_threshold() -> Duration {
    static T: OnceLock<Duration> = OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("SWARMLLM_CARD_PROBE_SLOW_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(SLOW_FRESH_ALLOCATIONS, Duration::from_millis)
    })
}

/// Whether this process reaches its card through WSL2's paravirtual GPU
/// (`/dev/dxg`) — a node under WSL2, or in a Docker Desktop container on it.
/// The one place a fresh card allocation is KNOWN to slow with the host's
/// uptime (microsoft/WSL#41701, gotchas #754/#755), so the one place a
/// prefix-cache snapshot is moved off the card to keep the pool's high-water
/// mark down (`prefix_cache::SnapshotHome::for_device`, #257). A native Linux
/// driver grows its pool fast at any uptime, and a native Windows build's
/// WDDM has not been measured. Read once.
pub(crate) fn card_is_reached_through_wsl() -> bool {
    static WSL: OnceLock<bool> = OnceLock::new();
    *WSL.get_or_init(|| cfg!(target_os = "linux") && std::path::Path::new("/dev/dxg").exists())
}

/// How often the owner is reminded while the probes stay slow: the slowdown
/// lasts until Windows restarts, and a notice per worker start would nag.
pub(crate) const SLOW_CARD_NOTICE_EVERY: Duration = Duration::from_secs(12 * 3600);

/// A short step of a model held wholly on the card whose thread stayed BLOCKED
/// at least this long is a stall (#146 (4)). The allocation probe misses it:
/// at 46-51 h of Windows uptime each model process stalled 0.45-5.0 s once,
/// early in its first reply, its main thread asleep inside Windows' graphics
/// kernel (`dxgvmb_send_sync_msg`) while the probe read 7-8 ms. The worst single
/// forward of a reply — its first included — was 63-178 ms at 2-14 h and 118 ms
/// on a fresh boot (gotcha #1151): far enough apart either way for a fixed floor
/// and no warm-up rule.
pub(crate) const CARD_STEP_STALL: Duration = Duration::from_millis(500);

/// The most rows a step may carry and still be judged (`pace::CardStep`): a
/// decode step, a speculative check, a drafter's block. A prompt pass's own
/// work can take seconds on any card.
pub(crate) const SHORT_STEP_ROWS: usize = 64;

/// [`CARD_STEP_STALL`], unless `SWARMLLM_CARD_STALL_MS` says otherwise — for a
/// check that must watch the notice fire end to end on a healthy card (`0`
/// makes every judged step a stall, and logs each one).
fn stall_threshold() -> Duration {
    static T: OnceLock<Duration> = OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("SWARMLLM_CARD_STALL_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(CARD_STEP_STALL, Duration::from_millis)
    })
}

/// This worker's longest stall not yet handed to the daemon, in ms; 0 = none.
static STALL_MS: AtomicU32 = AtomicU32::new(0);

/// A judged card step ended (`pace::Step::end`, the one caller, only where the
/// platform can say how long its thread worked): `took` is its time, `blocked`
/// the part of it its thread spent OFF the processor. Only blocked time counts:
/// the stall holds the thread asleep in the driver, while a first launch that
/// compiles a kernel the release has no machine code for keeps it working, and
/// an update would otherwise tell the owner to restart Windows. Every stall is
/// logged; the longest waits for [`take_stall_report`].
pub(crate) fn note_card_step(took: Duration, blocked: Duration) {
    if blocked < stall_threshold() {
        return;
    }
    tracing::warn!(
        took_ms = took.as_millis() as u64,
        blocked_ms = blocked.as_millis() as u64,
        "DIAG: card step stalled — one short step on the graphics card waited {:.2} s \
         where it takes hundredths (on WSL2 this grows with Windows uptime; restarting \
         Windows clears it — microsoft/WSL#41701, FUTURE_WORK #146)",
        blocked.as_secs_f64()
    );
    let ms = u32::try_from(blocked.as_millis())
        .unwrap_or(u32::MAX)
        .max(1);
    STALL_MS.fetch_max(ms, Ordering::Relaxed);
}

/// The longest stall since the last report, handed out once — the worker sends
/// it to the daemon (`WorkerMsg::CardStepStalled`) at its side-band drain point.
pub(crate) fn take_stall_report() -> Option<Duration> {
    let ms = STALL_MS.swap(0, Ordering::Relaxed);
    (ms > 0).then(|| Duration::from_millis(u64::from(ms)))
}

/// How many model processes must have stalled within [`STALLS_COUNTED_FOR`]
/// before the owner hears of it. At high uptime EVERY model process here
/// stalled once, early in its first reply (gotcha #1151) — a split and its
/// guesser, two at once — so two is the shape and one is a single sample: no
/// latency alert pages on one (microsoft/WSL#41701's reporters, the prior art
/// in FUTURE_WORK #146).
pub(crate) const STALLED_PROCESSES_TO_TELL: usize = 2;

/// How long a process's stall counts toward [`STALLED_PROCESSES_TO_TELL`]: two
/// unrelated hiccups days apart are not the slowdown.
pub(crate) const STALLS_COUNTED_FOR: Duration = Duration::from_secs(6 * 3600);

/// This worker's probe: `None` inside while it has not run, or could not.
static PROBE: OnceLock<Option<Duration>> = OnceLock::new();
static PROBE_REPORTED: AtomicBool = AtomicBool::new(false);

/// Say so once each time the card has refused more memory: the vendored
/// candle allocator asks a refused allocation once more after the pool gives
/// back what it holds idle (`CudaDevice::ask_again_after_a_refusal`, PyTorch's
/// `cudaMallocAsync` rule, FUTURE_WORK #367 (d)), and this is the only trace
/// of a refusal the second ask saved. Called by the card's budget reading.
#[cfg(feature = "candle-cuda")]
pub(crate) fn report_allocations_asked_again() {
    static TOLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let (asked, granted) = candle_core::cuda_backend::allocations_asked_again();
    if asked > TOLD.swap(asked, Ordering::Relaxed) {
        // A second refusal of a forward's buffer is then asked of the
        // long-lived pool's idle space (vendored `borrow_idle_long_lived`).
        let (borrowed, borrowed_granted) =
            candle_core::cuda_backend::allocations_borrowed_from_idle();
        tracing::info!(
            asked_again = asked,
            granted,
            still_refused = asked - granted,
            borrowed,
            borrowed_granted,
            "The graphics card refused memory; its pool gave back what it held idle and asked again"
        );
    }
}

/// What this worker's card has refused so far, for a refusal's report
/// (`kv_budget::card_when_it_ran_out`, FUTURE_WORK #434): the request it
/// refused last, and the counts beside it. Never a decision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Refusals {
    /// Bytes of the last allocation the card refused for good (after its
    /// pool gave back what it held idle and the second ask was refused too).
    pub(crate) last_bytes: u64,
    /// How many allocations it refused for good.
    pub(crate) for_good: u64,
    /// Refusals asked again after the pool gave back its idle memory, and
    /// how many of those the second ask was granted.
    pub(crate) asked_again: u64,
    pub(crate) granted: u64,
    /// Forward buffers refused again then asked of the long-lived pool's
    /// idle space (vendored `CudaDevice::borrow_idle_long_lived`), and how
    /// many of those it granted.
    pub(crate) borrowed: u64,
    pub(crate) borrowed_granted: u64,
    /// Products whose llama.cpp MMQ buffers found no room, which went to the
    /// older kernels — at 64 rows and more, a copy of the whole weight as
    /// f16 (vendored `quantized/cuda.rs`, `dequantize_matmul`).
    pub(crate) mmq_short_of_room: u64,
}

/// [`Refusals`] in this process so far; `None` in a build without a card.
pub(crate) fn refusals_so_far() -> Option<Refusals> {
    #[cfg(feature = "candle-cuda")]
    {
        let (last_bytes, for_good) = candle_core::cuda_backend::allocations_refused_for_good();
        let (asked_again, granted) = candle_core::cuda_backend::allocations_asked_again();
        let (borrowed, borrowed_granted) =
            candle_core::cuda_backend::allocations_borrowed_from_idle();
        Some(Refusals {
            last_bytes,
            for_good,
            asked_again,
            granted,
            borrowed,
            borrowed_granted,
            mmq_short_of_room: candle_core::quantized::cuda::mmq_mma_no_room() as u64,
        })
    }
    #[cfg(not(feature = "candle-cuda"))]
    None
}

/// Whether the probe runs (on unless `SWARMLLM_CARD_PROBE=0`).
#[cfg(feature = "candle-cuda")]
fn probe_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| keep_enabled_for(std::env::var("SWARMLLM_CARD_PROBE").ok().as_deref()))
}

/// Time `PROBE_ALLOCATIONS` fresh allocations on `device`, once per worker,
/// and log the figure — every worker's start adds a point to the uptime
/// curve in `node.log`. A no-op on the processor. Called by the split
/// loader's device choice beside [`keep_freed_memory`], before the model's
/// weights take the memory.
pub(crate) fn probe_once(device: &Device) {
    #[cfg(feature = "candle-cuda")]
    if let Device::Cuda(dev) = device {
        PROBE.get_or_init(|| {
            if !probe_enabled() {
                return None;
            }
            match cuda::probe(dev) {
                Ok(took) => {
                    let slow = took >= slow_threshold();
                    tracing::info!(
                        took_ms = took.as_millis() as u64,
                        allocations = PROBE_ALLOCATIONS,
                        mb_each = PROBE_BYTES_EACH >> 20,
                        slow,
                        "DIAG: card allocation probe — fresh memory from the driver{}",
                        if slow {
                            " is SLOW (on WSL2 this grows with Windows uptime; restarting \
                             Windows restores it — microsoft/WSL#41701)"
                        } else {
                            ""
                        }
                    );
                    Some(took)
                }
                Err(e) => {
                    // Not enough free memory for the probe is an answer too:
                    // nothing to measure, and nothing the owner should hear.
                    tracing::debug!(error = %e, "card allocation probe did not run");
                    None
                }
            }
        });
    }
    let _ = device;
}

/// The probe's figure, handed out ONCE — the worker sends it to the daemon
/// (`WorkerMsg::CardAllocationProbe`) after the message that loaded a model.
pub(crate) fn take_probe_report() -> Option<Duration> {
    let took = (*PROBE.get()?)?;
    (!PROBE_REPORTED.swap(true, Ordering::Relaxed)).then_some(took)
}

/// The daemon's side: the slowest probe its workers reported, and the stalls of
/// each model process, since the owner was last told — and when that was. Held
/// by `ModelProcessPool`, written by each worker's reader, read by the health
/// monitor's tick.
#[derive(Debug, Default)]
pub(crate) struct SlowCardNotice {
    /// Milliseconds; 0 = nothing slow waiting to be told.
    pending_ms: AtomicU32,
    /// Each model process's longest stall: (process id, when, how long).
    stalls: Mutex<Vec<(u32, Instant, Duration)>>,
    last_told: Mutex<Option<Instant>>,
}

/// What the owner is told — the advice is the same, the cause it names is not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlowCard {
    /// The slowest allocation probe at or over [`SLOW_FRESH_ALLOCATIONS`].
    FreshMemory(Duration),
    /// The longest stall, once [`STALLED_PROCESSES_TO_TELL`] processes stalled.
    Stalled(Duration),
}

impl SlowCardNotice {
    /// A worker's probe arrived.
    pub(crate) fn record(&self, took: Duration) {
        if took >= slow_threshold() {
            let ms = u32::try_from(took.as_millis()).unwrap_or(u32::MAX).max(1);
            self.pending_ms.fetch_max(ms, Ordering::Relaxed);
        }
    }

    /// A worker's stall arrived (`WorkerMsg::CardStepStalled`): `pid` is the
    /// model process, `blocked` its longest stall since its last report.
    pub(crate) fn record_stall(&self, pid: u32, blocked: Duration, now: Instant) {
        let mut stalls = self.stalls.lock().unwrap_or_else(|e| e.into_inner());
        let before = stalls
            .iter()
            .filter(|(p, ..)| *p == pid)
            .map(|(.., d)| *d)
            .max()
            .unwrap_or_default();
        stalls.retain(|(p, at, _)| {
            *p != pid && now.saturating_duration_since(*at) < STALLS_COUNTED_FOR
        });
        stalls.push((pid, now, blocked.max(before)));
    }

    /// What to tell the owner now, if anything: at most once per
    /// [`SLOW_CARD_NOTICE_EVERY`]. Stalls of [`STALLED_PROCESSES_TO_TELL`]
    /// processes within [`STALLS_COUNTED_FOR`] come first — the probe misses
    /// them. Whatever is due inside the window is dropped rather than kept: the
    /// owner has just been told the same thing.
    pub(crate) fn take(&self, now: Instant) -> Option<SlowCard> {
        let probe_ms = self.pending_ms.swap(0, Ordering::Relaxed);
        let stalled = {
            let mut stalls = self.stalls.lock().unwrap_or_else(|e| e.into_inner());
            stalls.retain(|(_, at, _)| now.saturating_duration_since(*at) < STALLS_COUNTED_FOR);
            (stalls.len() >= STALLED_PROCESSES_TO_TELL).then(|| {
                let longest = stalls.iter().map(|(.., d)| *d).max().unwrap_or_default();
                stalls.clear();
                longest
            })
        };
        let due = match stalled {
            Some(longest) => SlowCard::Stalled(longest),
            None if probe_ms > 0 => {
                SlowCard::FreshMemory(Duration::from_millis(u64::from(probe_ms)))
            }
            None => return None,
        };
        let mut last = self.last_told.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_some_and(|t| now.saturating_duration_since(t) < SLOW_CARD_NOTICE_EVERY) {
            return None;
        }
        *last = Some(now);
        Some(due)
    }
}

#[cfg(feature = "candle-cuda")]
mod cuda {
    use super::{CardPools, PoolKind, PoolUsage};
    use candle_core::cuda_backend::cudarc::driver::{result, sys, DriverError};

    /// [`super::PROBE_ALLOCATIONS`] allocations straight from the driver
    /// (`cuMemAlloc`, never the pool, which may already hold memory), timed
    /// with their frees. One untimed allocation first, so a context's
    /// first-allocation setup is not counted. Whatever was taken is freed on
    /// every path.
    pub(super) fn probe(dev: &candle_core::CudaDevice) -> Result<std::time::Duration, DriverError> {
        let stream = dev.cuda_stream();
        stream.context().bind_to_thread()?;
        // SAFETY: a bound context; each pointer is freed exactly once below.
        unsafe {
            let warm = result::malloc_sync(super::PROBE_BYTES_EACH)?;
            result::free_sync(warm)?;
            let started = std::time::Instant::now();
            let mut taken = Vec::with_capacity(super::PROBE_ALLOCATIONS);
            let mut failed = None;
            for _ in 0..super::PROBE_ALLOCATIONS {
                match result::malloc_sync(super::PROBE_BYTES_EACH) {
                    Ok(ptr) => taken.push(ptr),
                    Err(e) => {
                        failed = Some(e);
                        break;
                    }
                }
            }
            for ptr in taken {
                let _ = result::free_sync(ptr);
            }
            match failed {
                Some(e) => Err(e),
                None => Ok(started.elapsed()),
            }
        }
    }

    /// The device's CURRENT pool — the one `cuMemAllocAsync` draws from — or
    /// `None` when cudarc allocates without one, or while the device's stream
    /// is being captured: a pool call from the capturing thread invalidates
    /// the capture. The profile's per-forward report reads the pool at the end
    /// of a forward, which a captured decode step reaches inside its last
    /// group — so with `SWARMLLM_PROFILE=1` every captured step was refused
    /// and ran again uncaptured, two reports a position (gotcha #841).
    fn current_pool(
        dev: &candle_core::CudaDevice,
    ) -> Result<Option<sys::CUmemoryPool>, DriverError> {
        let stream = dev.cuda_stream();
        let ctx = stream.context();
        if !ctx.has_async_alloc() {
            return Ok(None);
        }
        if !matches!(
            stream.capture_status(),
            Ok(sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
        ) {
            return Ok(None);
        }
        ctx.bind_to_thread()?;
        // SAFETY: `cu_device` comes from a live context cudarc created.
        unsafe { result::device::get_mem_pool(ctx.cu_device()) }.map(Some)
    }

    fn attribute(
        pool: sys::CUmemoryPool,
        attr: sys::CUmemPool_attribute,
    ) -> Result<u64, DriverError> {
        let mut value: u64 = 0;
        // SAFETY: both attributes read here are `cuuint64_t`.
        unsafe {
            result::mem_pool::get_attribute(
                pool,
                attr,
                (&mut value as *mut u64).cast::<core::ffi::c_void>(),
            )?;
        }
        Ok(value)
    }

    fn read(pool: sys::CUmemoryPool) -> Result<PoolUsage, DriverError> {
        Ok(PoolUsage {
            reserved: attribute(
                pool,
                sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
            )?,
            used: attribute(
                pool,
                sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
            )?,
        })
    }

    /// The pool's high watermark of memory in use (`USED_MEM_HIGH`), left as
    /// it is.
    pub(super) fn peak_use(dev: &candle_core::CudaDevice) -> Result<Option<u64>, DriverError> {
        let Some(pool) = current_pool(dev)? else {
            return Ok(None);
        };
        attribute(
            pool,
            sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
        )
        .map(Some)
    }

    /// The pool's high watermark of memory in use (`USED_MEM_HIGH`), then
    /// reset — the driver only lets it be set to zero — so the next call
    /// reads the peak since this one.
    pub(super) fn take_peak_use(dev: &candle_core::CudaDevice) -> Result<Option<u64>, DriverError> {
        let Some(pool) = current_pool(dev)? else {
            return Ok(None);
        };
        let peak = attribute(
            pool,
            sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
        )?;
        let mut zero: u64 = 0;
        // SAFETY: the high watermark is a `cuuint64_t`.
        unsafe {
            result::mem_pool::set_attribute(
                pool,
                sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
                (&mut zero as *mut u64).cast::<core::ffi::c_void>(),
            )?;
        }
        Ok(Some(peak))
    }

    /// `kind`'s pool: the device's current one, or the second pool the
    /// long-lived buffers come from (`CudaDevice::give_long_lived_pool`).
    /// `None` where [`current_pool`] answers none — no pools, or a capture
    /// under way — and for the cache pool of a card that was not given one.
    fn pool_of(
        dev: &candle_core::CudaDevice,
        kind: PoolKind,
    ) -> Result<Option<sys::CUmemoryPool>, DriverError> {
        let Some(forward) = current_pool(dev)? else {
            return Ok(None);
        };
        Ok(match kind {
            PoolKind::Forward => Some(forward),
            PoolKind::Cache => dev.long_lived_pool(),
        })
    }

    /// Both pools' figures; `None` where [`current_pool`] is.
    pub(super) fn pools(dev: &candle_core::CudaDevice) -> Result<Option<CardPools>, DriverError> {
        let Some(forward) = current_pool(dev)? else {
            return Ok(None);
        };
        Ok(Some(CardPools {
            forward: read(forward)?,
            cache: dev.long_lived_pool().map(read).transpose()?,
        }))
    }

    /// One block of `bytes` from `kind`'s pool, freed at once on the device's
    /// stream, then synchronized: the pool keeps it. `Ok(false)` without such
    /// a pool, or while the stream is captured ([`current_pool`]).
    pub(super) fn prime(
        dev: &candle_core::CudaDevice,
        kind: PoolKind,
        bytes: usize,
    ) -> Result<bool, DriverError> {
        let Some(pool) = pool_of(dev, kind)? else {
            return Ok(false);
        };
        let stream = dev.cuda_stream();
        // SAFETY: a bound context (`current_pool`); the block is never read or
        // written, and freed exactly once, on the stream it came from.
        unsafe {
            let block = result::mem_pool::alloc_async(pool, bytes, stream.cu_stream())?;
            result::free_async(block, stream.cu_stream())?;
        }
        stream.synchronize()?;
        Ok(true)
    }

    /// `Ok(false)` when the card has no pool to configure.
    pub(super) fn set_release_threshold(
        dev: &candle_core::CudaDevice,
        bytes: u64,
    ) -> Result<bool, DriverError> {
        let Some(pool) = current_pool(dev)? else {
            return Ok(false);
        };
        let mut value = bytes;
        // SAFETY: the release threshold is a `cuuint64_t`.
        unsafe {
            result::mem_pool::set_attribute(
                pool,
                sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                (&mut value as *mut u64).cast::<core::ffi::c_void>(),
            )?;
        }
        Ok(true)
    }

    pub(super) fn usage(dev: &candle_core::CudaDevice) -> Result<Option<PoolUsage>, DriverError> {
        match current_pool(dev)? {
            Some(pool) => read(pool).map(Some),
            None => Ok(None),
        }
    }

    /// Release what `kind`'s pool holds idle until it keeps `keep` bytes,
    /// then read it and the driver's free memory again. The caller has just
    /// synchronized (the budget reading), so freed buffers already count as
    /// idle. `Ok(None)` without such a pool or while the stream is captured.
    pub(super) fn trim_keeping(
        dev: &candle_core::CudaDevice,
        kind: PoolKind,
        keep: u64,
    ) -> Result<Option<(PoolUsage, u64)>, DriverError> {
        let Some(pool) = pool_of(dev, kind)? else {
            return Ok(None);
        };
        let keep = usize::try_from(keep).unwrap_or(usize::MAX);
        // SAFETY: a valid pool; only memory no live buffer holds is released.
        unsafe { result::mem_pool::trim_to(pool, keep)? };
        let (free, _) = dev.cuda_stream().context().mem_get_info()?;
        Ok(Some((read(pool)?, free as u64)))
    }

    pub(super) fn driver_free(dev: &candle_core::CudaDevice) -> Result<u64, DriverError> {
        Ok(dev.cuda_stream().context().mem_get_info()?.0 as u64)
    }

    /// The driver's free memory once `kind`'s pool holds nothing idle, where it
    /// had not `needs` free; `None` where it had, or there is no such pool.
    pub(super) fn hand_back_pieces(
        dev: &candle_core::CudaDevice,
        kind: PoolKind,
        needs: u64,
    ) -> Result<Option<u64>, DriverError> {
        if driver_free(dev)? >= needs {
            return Ok(None);
        }
        Ok(trim_keeping(dev, kind, 0)?.map(|(_, free)| free))
    }

    /// See [`super::cache_stuck_past`].
    pub(super) fn cache_stuck_past(
        dev: &candle_core::CudaDevice,
        line: u64,
    ) -> Result<Option<PoolUsage>, DriverError> {
        let Some(pool) = pool_of(dev, PoolKind::Cache)? else {
            return Ok(None);
        };
        let past = |usage: PoolUsage| usage.reusable() > 0 && usage.reusable() >= line;
        dev.cuda_stream().synchronize()?;
        let idle = read(pool)?;
        if !past(idle) {
            return Ok(None);
        }
        let keep = usize::try_from(idle.used.saturating_add(line)).unwrap_or(usize::MAX);
        // SAFETY: a valid pool; only memory no live buffer holds is released.
        unsafe { result::mem_pool::trim_to(pool, keep)? };
        if !past(read(pool)?) {
            return Ok(None);
        }
        // SAFETY: as above.
        unsafe { result::mem_pool::trim_to(pool, 0)? };
        let stuck = read(pool)?;
        Ok(past(stuck).then_some(stuck))
    }

    /// See [`super::trim_cache_pool`].
    pub(super) fn trim_cache_pool(
        dev: &candle_core::CudaDevice,
    ) -> Result<Option<PoolUsage>, DriverError> {
        let Some(pool) = pool_of(dev, PoolKind::Cache)? else {
            return Ok(None);
        };
        dev.cuda_stream().synchronize()?;
        // SAFETY: a valid pool; only memory no live buffer holds is released.
        unsafe { result::mem_pool::trim_to(pool, 0)? };
        read(pool).map(Some)
    }

    pub(super) fn trim(
        dev: &candle_core::CudaDevice,
    ) -> Result<Option<(CardPools, CardPools)>, DriverError> {
        let Some(forward) = current_pool(dev)? else {
            return Ok(None);
        };
        dev.cuda_stream().synchronize()?;
        let Some(before) = pools(dev)? else {
            return Ok(None);
        };
        // The ring a split's prompt copies land in (#138 (1d)) is this pool's
        // memory in use while it exists; given back first, the trim below
        // releases it with the rest. Failing leaves it where it was.
        if let Err(e) = dev.trim_copies() {
            tracing::debug!(error = %e, "card copy ring: could not give it back");
        }
        // SAFETY: valid pools; only memory no live buffer holds is released.
        unsafe {
            result::mem_pool::trim_to(forward, 0)?;
            if let Some(cache) = dev.long_lived_pool() {
                result::mem_pool::trim_to(cache, 0)?;
            }
        }
        Ok(pools(dev)?.map(|after| (before, after)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #367 (d): the idle packing runs only where the cache pool holds both
    /// enough memory it cannot give back and enough of a share of what the
    /// pass would copy — never on the shape a packing leaves, so it does not
    /// run at every idle.
    #[test]
    fn the_idle_packing_runs_only_past_both_thresholds() {
        const MB: u64 = 1 << 20;
        let pool = |reserved: u64, used: u64| PoolUsage {
            reserved: reserved * MB,
            used: used * MB,
        };
        // What a packing left at turn 24 on 12-04: 15 MB stuck.
        assert!(!worth_packing_with(pool(192, 177), 0, 174 * MB, false));
        // 63 MB stuck: at most one chunk to win.
        assert!(!worth_packing_with(pool(128, 65), 0, 18 * MB, false));
        assert!(worth_packing_with(pool(128, 64), 0, 18 * MB, false));
        // The one-pool turn-24 shape: 189 MB stuck, 174 MB to move.
        assert!(worth_packing_with(pool(352, 163), 0, 174 * MB, false));
        // With the weights in the pool the share is of what MOVES: 100 MB
        // stuck beside 5 GB of weights and 200 MB of caches is worth it, the
        // same 100 MB beside 2 GB of saved prompts is not.
        assert!(worth_packing_with(pool(5400, 5300), 0, 200 * MB, false));
        assert!(!worth_packing_with(pool(5400, 5300), 0, 2048 * MB, false));
        assert!(worth_packing_with(pool(5500, 5300), 0, 2000 * MB, false));
        // The last packing left 70 MB it could not move: not again until a
        // chunk more is stuck.
        assert!(!worth_packing_with(pool(160, 90), 70 * MB, 18 * MB, false));
        assert!(worth_packing_with(pool(192, 90), 70 * MB, 18 * MB, false));
        // `=always`: whatever is stuck, nothing when nothing is.
        assert!(worth_packing_with(pool(192, 177), 70 * MB, 2048 * MB, true));
        assert!(!worth_packing_with(pool(64, 64), 0, 0, true));
    }

    /// The line the pass between turns probes with is the threshold itself:
    /// at it a pass packs, a byte under it does not — whichever condition binds.
    #[test]
    fn the_packing_line_is_where_the_threshold_says_yes() {
        const MB: u64 = 1 << 20;
        for (left, moves, binds) in [
            (0, 18 * MB, PACK_STUCK_MIN_BYTES),
            (0, 2000 * MB, 200 * MB),
            (0, 2048 * MB, (2048 * MB * PACK_STUCK_MIN_PCT).div_ceil(100)),
            (70 * MB, 18 * MB, 102 * MB),
        ] {
            let line = packing_line_with(left, moves, false);
            assert_eq!(line, binds, "left {left} moves {moves}");
            let stuck = |s: u64| PoolUsage {
                reserved: 6000 * MB + s,
                used: 6000 * MB,
            };
            assert!(worth_packing_with(stuck(line), left, moves, false));
            assert!(!worth_packing_with(stuck(line - 1), left, moves, false));
        }
        assert_eq!(packing_line_with(70 * MB, 2048 * MB, true), 0);
    }

    #[test]
    fn the_pause_before_packing_between_turns_is_read_in_seconds_and_switched_off() {
        assert_eq!(pack_gap_for(None), Some(PACK_GAP_DEFAULT));
        assert_eq!(pack_gap_for(Some("")), Some(PACK_GAP_DEFAULT));
        assert_eq!(pack_gap_for(Some("5")), Some(Duration::from_secs(5)));
        assert_eq!(pack_gap_for(Some("0")), None);
        assert_eq!(pack_gap_for(Some("off")), None);
        // Never as long as the idle step, which packs by then.
        assert_eq!(pack_gap_for(Some("60")), None);
        assert!(PACK_GAP_DEFAULT < IDLE_TRIM);
    }

    #[test]
    fn the_pool_keeps_freed_memory_unless_switched_off() {
        assert!(keep_enabled_for(None));
        assert!(keep_enabled_for(Some("1")));
        assert!(!keep_enabled_for(Some("0")));
        assert!(!keep_enabled_for(Some("off")));
        assert!(!keep_enabled_for(Some("false")));
    }

    #[test]
    fn only_memory_no_buffer_holds_is_reusable() {
        let u = PoolUsage {
            reserved: 3 << 30,
            used: 2 << 30,
        };
        assert_eq!(u.reusable(), 1 << 30);
        // The two attributes are read one after the other; a buffer allocated
        // between them must not wrap the figure into an enormous one.
        let racing = PoolUsage {
            reserved: 1 << 30,
            used: 2 << 30,
        };
        assert_eq!(racing.reusable(), 0);
    }

    /// #385: the pool gives back exactly the driver's shortfall under the
    /// margin, from idle memory only — never a byte a buffer holds, nothing
    /// when the driver has its margin, nothing when nothing is idle.
    #[test]
    fn the_pool_gives_back_only_the_drivers_shortfall_and_only_idle_memory() {
        const MB: u64 = 1 << 20;
        let pool = PoolUsage {
            reserved: 6688 * MB,
            used: 5908 * MB,
        };
        // The repro's last reading: 137 MB free at the driver, margin 409.
        assert_eq!(
            bytes_to_keep_for_margin(pool, 137 * MB, 409 * MB),
            Some((6688 - 272) * MB)
        );
        // The driver already has its margin: keep everything.
        assert_eq!(bytes_to_keep_for_margin(pool, 409 * MB, 409 * MB), None);
        assert_eq!(bytes_to_keep_for_margin(pool, 900 * MB, 409 * MB), None);
        // A shortfall larger than what is idle gives back only the idle part.
        let tight = PoolUsage {
            reserved: 6000 * MB,
            used: 5900 * MB,
        };
        assert_eq!(
            bytes_to_keep_for_margin(tight, 0, 409 * MB),
            Some(5900 * MB)
        );
        // Nothing idle: nothing to give.
        let full = PoolUsage {
            reserved: 6000 * MB,
            used: 6000 * MB,
        };
        assert_eq!(bytes_to_keep_for_margin(full, 0, 409 * MB), None);
        // The processor has no pool: nothing is done.
        let one = CardPools {
            forward: pool,
            cache: None,
        };
        assert_eq!(hold_driver_margin(&Device::Cpu, one, 0, 409 * MB), None);
    }

    /// A prompt forward is lent what the cache pool holds idle, as far as the
    /// driver is short of the forward's block, and never what this forward's own
    /// caches are about to take there (#829). By the margin alone, 291 MB of a
    /// finished conversation's 600 stayed where no forward could take them.
    #[test]
    fn the_cache_pool_lends_a_prompt_forward_its_idle_memory_but_its_own_caches() {
        const MB: u64 = 1 << 20;
        let pool = PoolUsage {
            reserved: 1_500 * MB,
            used: 900 * MB,
        };
        let keeps = |own: u64, free: u64, needs: u64| {
            cache_pool_keeps(pool, own * MB, free * MB, needs * MB).map(|b| b / MB)
        };
        assert_eq!(keeps(0, 409, 700), Some(1_209), "the shortfall, no more");
        assert_eq!(keeps(0, 100, 1_100), Some(900), "all that is idle");
        assert_eq!(keeps(450, 100, 1_100), Some(1_350), "less the caches' own");
        assert_eq!(keeps(600, 100, 1_100), None, "nothing past their own");
        assert_eq!(keeps(0, 700, 700), None, "the driver has it");
        assert_eq!(cache_pool_lends(&Device::Cpu, 0, 700 * MB), None);
    }

    /// The vendored candle's scope (#367 (d)): a card buffer allocated inside
    /// it comes from the long-lived buffers' pool. It nests, ends with its
    /// closure — a panic included, or a cache built after one would land in
    /// the wrong pool for the rest of the thread — and marks only its own
    /// thread.
    #[test]
    fn the_cache_pool_scope_nests_and_ends_with_its_closure_even_on_a_panic() {
        use candle_core::long_lived::{allocating_long_lived, in_long_lived_scope};
        assert!(!in_long_lived_scope());
        allocating_long_lived(|| {
            assert!(in_long_lived_scope());
            allocating_long_lived(|| assert!(in_long_lived_scope()));
            assert!(in_long_lived_scope());
            assert!(!std::thread::spawn(in_long_lived_scope).join().unwrap());
        });
        assert!(!in_long_lived_scope());
        let caught = std::panic::catch_unwind(|| allocating_long_lived(|| panic!("inside")));
        assert!(caught.is_err());
        assert!(!in_long_lived_scope());
    }

    /// **The cache pool gives first** (#367 (d)): the forward pool's idle
    /// memory is the next forward's scratch, so it is trimmed only for the
    /// shortfall the cache pool's idle memory did not cover — read off the
    /// driver's free memory as the first trim left it.
    #[test]
    fn the_cache_pool_gives_back_first_and_the_forward_pool_only_what_is_still_short() {
        const MB: u64 = 1 << 20;
        let forward = PoolUsage {
            reserved: 5600 * MB,
            used: 5000 * MB,
        };
        let pools = |cache_idle: u64| CardPools {
            forward,
            cache: Some(PoolUsage {
                reserved: (900 + cache_idle) * MB,
                used: 900 * MB,
            }),
        };
        // A trim releasing exactly what it is asked, the driver gaining it.
        let run = |p: CardPools, free: u64| {
            let mut asked = Vec::new();
            let mut driver = free;
            let out = give_back_for_margin(p, free, 409 * MB, |kind, keep| {
                let before = p.of(kind).unwrap();
                driver += before.reserved - keep;
                asked.push((kind, (before.reserved - keep) / MB));
                Some((
                    PoolUsage {
                        reserved: keep,
                        used: before.used,
                    },
                    driver,
                ))
            });
            (out, asked)
        };
        // Enough idle in the cache pool: the forward pool is left whole.
        let (out, asked) = run(pools(300), 137 * MB);
        assert_eq!(asked, vec![(PoolKind::Cache, 272)]);
        let (after, free) = out.unwrap();
        assert_eq!((after.forward, free), (forward, 409 * MB));
        // Too little: the cache pool gives all it holds idle, the forward pool
        // the rest.
        let (out, asked) = run(pools(100), 137 * MB);
        assert_eq!(
            asked,
            vec![(PoolKind::Cache, 100), (PoolKind::Forward, 172)]
        );
        assert_eq!(out.unwrap().1, 409 * MB);
        // The caches share the forward pool: it gives as before.
        let shared = CardPools {
            forward,
            cache: None,
        };
        let (_, asked) = run(shared, 137 * MB);
        assert_eq!(asked, vec![(PoolKind::Forward, 272)]);
        // The driver has its margin: nothing is asked.
        let (out, asked) = run(pools(300), 500 * MB);
        assert!(out.is_none() && asked.is_empty());
        // Every pool's idle memory is this process's room.
        assert_eq!(pools(300).reusable(), 900 * MB);
    }

    #[test]
    fn the_processor_has_no_pool_and_nothing_kept() {
        let cpu = Device::Cpu;
        keep_freed_memory(&cpu);
        assert_eq!(usage(&cpu), None);
        assert_eq!(reusable_bytes(&cpu), 0);
        assert_eq!(trim(&cpu), None);
    }

    #[test]
    fn a_healthy_probe_tells_the_owner_nothing() {
        let notice = SlowCardNotice::default();
        notice.record(Duration::from_millis(3));
        notice.record(SLOW_FRESH_ALLOCATIONS.saturating_sub(Duration::from_millis(1)));
        assert_eq!(notice.take(Instant::now()), None);
    }

    #[test]
    fn a_slow_probe_is_told_once_per_window_and_the_slowest_is_what_is_told() {
        let notice = SlowCardNotice::default();
        let t0 = Instant::now();
        notice.record(Duration::from_millis(900));
        notice.record(Duration::from_millis(2_400));
        notice.record(Duration::from_millis(700));
        assert_eq!(
            notice.take(t0),
            Some(SlowCard::FreshMemory(Duration::from_millis(2_400)))
        );
        // Told: nothing more until a new slow probe arrives...
        assert_eq!(notice.take(t0 + Duration::from_secs(1)), None);
        // ...and one inside the window is dropped, not saved for later.
        notice.record(Duration::from_secs(3));
        assert_eq!(notice.take(t0 + Duration::from_secs(60)), None);
        assert_eq!(notice.take(t0 + SLOW_CARD_NOTICE_EVERY), None);
        // Past the window, a slow probe is told again.
        notice.record(Duration::from_secs(4));
        assert_eq!(
            notice.take(t0 + SLOW_CARD_NOTICE_EVERY),
            Some(SlowCard::FreshMemory(Duration::from_secs(4)))
        );
    }

    /// #146 (4): one process's stall is a single sample; a second process's
    /// within the window is the slowdown's shape (gotcha #1151: a split and its
    /// guesser each stalled once), and what is told is the longest.
    #[test]
    fn stalls_are_told_once_two_processes_have_stalled() {
        let notice = SlowCardNotice::default();
        let t0 = Instant::now();
        notice.record_stall(101, Duration::from_millis(900), t0);
        notice.record_stall(101, Duration::from_millis(4_800), t0);
        assert_eq!(notice.take(t0), None, "one process, however often");
        notice.record_stall(
            202,
            Duration::from_millis(1_200),
            t0 + Duration::from_secs(30),
        );
        assert_eq!(
            notice.take(t0 + Duration::from_secs(31)),
            Some(SlowCard::Stalled(Duration::from_millis(4_800)))
        );
        // Told: the next pair inside the window is dropped, not saved.
        notice.record_stall(303, Duration::from_secs(1), t0 + Duration::from_secs(60));
        notice.record_stall(404, Duration::from_secs(1), t0 + Duration::from_secs(61));
        assert_eq!(notice.take(t0 + Duration::from_secs(62)), None);
        assert_eq!(notice.take(t0 + SLOW_CARD_NOTICE_EVERY), None);
    }

    #[test]
    fn stalls_hours_apart_are_not_the_slowdown() {
        let notice = SlowCardNotice::default();
        let t0 = Instant::now();
        notice.record_stall(101, Duration::from_secs(2), t0);
        let later = t0 + STALLS_COUNTED_FOR + Duration::from_secs(1);
        notice.record_stall(202, Duration::from_secs(2), later);
        assert_eq!(notice.take(later), None);
        // A stall, then a slow probe: the probe is told — the stall was one.
        notice.record(SLOW_FRESH_ALLOCATIONS);
        assert_eq!(
            notice.take(later),
            Some(SlowCard::FreshMemory(SLOW_FRESH_ALLOCATIONS))
        );
    }

    #[test]
    fn the_stall_floor_sits_between_a_healthy_card_and_a_stalled_one() {
        // gotcha #1151: worst healthy forward 178 ms (2-14 h of uptime, first
        // reply included); stalls 450 ms to 5 s at 46-51 h.
        assert!(CARD_STEP_STALL > Duration::from_millis(178));
        assert!(CARD_STEP_STALL <= Duration::from_millis(500));
        assert_eq!(STALLED_PROCESSES_TO_TELL, 2);
    }

    #[test]
    fn the_slow_threshold_sits_far_above_a_healthy_card_and_below_the_crash_hours() {
        // Healthy: #146's first copy of a few hundred MB took 0.007 s at 8 h of
        // uptime; the probe is a fraction of that work. 24 h: 2.3 s for the copy.
        assert!(SLOW_FRESH_ALLOCATIONS >= Duration::from_millis(100));
        assert!(SLOW_FRESH_ALLOCATIONS <= Duration::from_secs(2));
        assert_eq!(PROBE_ALLOCATIONS * PROBE_BYTES_EACH, 64 << 20);
    }

    #[test]
    fn the_processor_is_never_probed() {
        // Compared with what was there before: under the CUDA feature another
        // test in this process may have probed the card already.
        let before = PROBE.get().copied();
        probe_once(&Device::Cpu);
        assert_eq!(PROBE.get().copied(), before);
    }

    #[test]
    fn an_idle_worker_hands_memory_back_well_inside_the_idle_unload() {
        // The daemon retires an idle worker after `idle_unload_secs` (300 by
        // default); trimming later than that would never happen at all.
        assert!(IDLE_TRIM < Duration::from_secs(300));
        assert!(IDLE_TRIM >= Duration::from_secs(10));
    }
}
