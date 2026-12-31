//! A layer's experts kept in system memory, with the ones it used lately in a
//! fixed bank of slots on its card (FUTURE_WORK #366 (5)).
//!
//! A mixture-of-experts model too big for a card used to keep the experts of
//! whole LAYERS in system memory and compute them on the processor: every
//! decoded token went down to the processor and back once per such layer, and
//! the step could not be one CUDA graph. Experts are used unevenly and
//! repeatedly — Qwen3-30B-A3B reuses 44% of the previous token's experts in a
//! layer, and a bank holding 46% of each layer's experts by recency serves 91%
//! of the experts a token reads, where keeping 46% of the layers serves 46%
//! (`SWARMLLM_TRACE_EXPERTS` + `examples/expert_locality.py`).
//!
//! So each banked layer keeps ALL its experts in pinned, card-mapped system
//! memory ([`PinnedHost`], one block per projection, the file's own layout) and
//! `K` slots per projection on the card. A step's picks go through
//! `moe_bank_place` (vendored `moe_bank.cu`): a decide on the card gives each
//! missing expert the least recently used slot and a fill copies it in, so the
//! products then read every expert from the card. Nothing comes back to the
//! host, so the step stays capturable. The bus is the cost: this laptop's link
//! reads 6.1-6.7 GB/s whichever way (mapped reads, pinned and pageable copies
//! alike, `scratchpad/pcie/zc.cu`, 2026-12-11) against the card's 360 — so a
//! miss is copied ONCE, into the slot the next token will find it in.
//!
//! The processor still multiplies by single experts (a forward of 9-31 tokens,
//! a card that refused), through [`QTensor`]s that are VIEWS of the pinned
//! blocks (`candle_core::quantized::host_blocks`) — never a second copy.
//!
//! Prior art: llama.cpp `src/llama-moe-cache.cpp` (its in-graph mode for at
//! most 8 tokens; the first mode read the ids back each layer and could not be
//! replayed), SGLang Paged Experts (PR #46457: K slot rows a layer, a decide
//! kernel writing the expert kernel's inputs, a copy kernel reading pinned
//! host memory with the count in device memory), SeqMoE (arXiv 2609.12978) and
//! Betelgeuse's `tools/inkling2/ink2_engine.cu` (`k_cache_plan` / `k_fetch`;
//! its cache is frozen during a prompt, which "touches nearly every expert").
//! Ours differs in one place: a `where` table holds every expert's address at
//! every moment, so a miss with no slot to take is read in place and the
//! product kernel is never handed an expert it would skip.

use candle_core::quantized::host_blocks::HostBytes;
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{Device, Result, Tensor};

/// Most tokens one banked step reads through its bank — llama.cpp's in-graph
/// mode stops at the same 8. A longer forward (a prompt, a wide check) reads
/// almost every expert and would churn the bank for nothing: it leaves the
/// bank as it is and goes the processor's way (cache frozen, as Betelgeuse).
pub(crate) const BANK_MOST_TOKENS: usize = super::MOE_CARD_ONE_ROW_MAX_TOKENS;

// Every width a decode step is captured at reads its experts through the bank:
// a captured step may not take the processor's way (a copy to the host).
const _: () = assert!(crate::inference::cuda_graph::MAX_POSITIONS <= BANK_MOST_TOKENS);

/// Thread blocks each copy of the fill gets: 32 × 256 threads × 4 reads of
/// 16 bytes in flight, ~0.5 MB — enough to keep the bus busy.
#[cfg(feature = "candle-cuda")]
const FILL_BLOCKS: i32 = 32;

/// Does a banked layer's prompt take its stack from the bank — each picked
/// expert from its slot, card to card, or host memory over the bus
/// ([`ExpertBank::stack_for_prompt`])? `SWARMLLM_BANK_PROMPT_STACK=0` copies
/// every picked expert from host memory, as a layer without a bank does.
pub(crate) fn prompts_stack_from_the_bank() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_BANK_PROMPT_STACK").as_deref() != Ok("0"))
}

/// Words of `k` picks each that `n_slots` slots of `n_experts` experts serve at
/// once, 1 to [`BANK_MOST_TOKENS`] ([`ExpertBank::widest_check`]): with `large`
/// experts as if no two words shared one, a miss costs too much to count on it;
/// else as many as touch no more experts than there are slots when each word
/// picks by chance (real words share more).
fn words_the_slots_serve(n_slots: usize, n_experts: usize, k: usize, large: bool) -> usize {
    let missed_by_a_word = 1.0 - k as f64 / n_experts.max(1) as f64;
    let fits = |words: usize| {
        let touched = if large {
            (words * k) as f64
        } else {
            n_experts as f64 * (1.0 - missed_by_a_word.max(0.0).powi(words as i32))
        };
        touched <= n_slots as f64
    };
    (2..=BANK_MOST_TOKENS)
        .take_while(|&w| fits(w))
        .last()
        .unwrap_or(1)
}

/// Does a prompt leave the experts its last words used in the bank's slots
/// ([`ExpertBank::keep_from_a_prompt`])? `SWARMLLM_BANK_KEEPS_PROMPT=0` leaves
/// the slots as the reply before it did.
pub(crate) fn a_prompt_leaves_its_experts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_BANK_KEEPS_PROMPT").as_deref() != Ok("0"))
}

/// An expert above this many bytes is large: a copy of it, even inside the
/// card, is no small thing beside a word. Measured on both sides, 1.6 MB
/// (Qwen3 30B-A3B Q2_K) and 13 MB (gpt-oss-20b), not between.
///
/// What a prompt leaves in the slots began the 30B's replies at 12 ms a word for
/// 17 and raised them from 83.7 to 86.4 tokens a second; gpt-oss's, 4 GB over
/// its layers, put the first word off by 0.15 s and were found no more often
/// (2026-12-31, RTX 3070 Laptop).
pub(super) const LARGE_EXPERT_BYTES: usize = 4 << 20;

/// A word this many back counts half of the last one in [`experts_to_keep`].
const KEEP_HALF_LIFE: f64 = 16.0;

/// The experts a prompt's reply will want first: those its words picked most,
/// the late ones counting for more, at most `most`, most wanted first. `ids`
/// is every word's `k` picks, in order. The last word alone would not do: a
/// chat's template ends in marks of its own, the same before every reply.
///
/// Prior art: SliceMoE's "Predictive Cache Warmup" (arXiv 2512.12990) orders
/// its cache by the prefill's accumulated use, against the misses of the first
/// words. Ours fades old words, and copies card to card from the prompt's stack.
#[cfg_attr(not(feature = "candle-cuda"), allow(dead_code))] // called by the card build only
pub(crate) fn experts_to_keep(ids: &[u32], k: usize, n_experts: usize, most: usize) -> Vec<u32> {
    let k = k.max(1);
    let words = ids.len() / k;
    let mut wanted = vec![0f64; n_experts];
    for (back, picks) in ids[..words * k].chunks_exact(k).rev().enumerate().take(256) {
        let counts_for = (-(back as f64) / KEEP_HALF_LIFE).exp2();
        for &e in picks {
            if let Some(w) = wanted.get_mut(e as usize) {
                *w += counts_for;
            }
        }
    }
    let mut kept: Vec<u32> = (0..n_experts as u32)
        .filter(|&e| wanted[e as usize] > 0.0)
        .collect();
    kept.sort_by(|&a, &b| {
        wanted[b as usize]
            .total_cmp(&wanted[a as usize])
            .then(a.cmp(&b))
    });
    kept.truncate(most);
    kept
}

/// System memory the card reads in place, filled by the loader.
///
/// Two ways to it (#824). The driver's own (`cuMemHostAlloc` with
/// `CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP`), which it clears on
/// one thread before the loader writes over it; or ordinary memory, first
/// touched by the threads that read the file into it and REGISTERED with the
/// driver once it is full (`cuMemHostRegister`): one pass over the memory
/// instead of two, and the registering itself takes 50 ms a GB. Under WSL2 the
/// first made 1.2-1.5 GB a second and the second 2.8, filled by four threads; the
/// card copies out of either as fast (5.8-6.0 GB/s).
///
/// On Linux only (`registers_its_own`): Windows' driver makes its own at
/// 6.6-13.7 GB/s, and ordinary memory several threads had touched was copied
/// to the card at 2.3-2.9 GB/s there, against 6.2.
///
/// Prior art: llama.cpp registers host buffers it has already filled
/// (`ggml_backend_cuda_register_host_buffer`).
#[derive(Debug)]
pub(crate) struct PinnedHost {
    ptr: *mut u8,
    len: usize,
    /// The address a kernel reads it at (`cuMemHostGetDevicePointer`).
    device_address: u64,
    /// The ordinary memory it is, where it was registered; `None`: the driver's.
    #[cfg_attr(not(feature = "candle-cuda"), allow(dead_code))]
    ours: Option<memmap2::MmapMut>,
    /// The card it was pinned for: its context is bound and its stream drained
    /// before the free ([`Drop`]).
    #[cfg_attr(not(feature = "candle-cuda"), allow(dead_code))]
    card: Device,
}

// SAFETY: the allocation is plain bytes owned by this value until drop; every
// writer holds `&mut` to a view of it (`HostBlocks`) and the loader fills it
// before any reader exists.
unsafe impl Send for PinnedHost {}
unsafe impl Sync for PinnedHost {}

/// Set once ordinary memory could not be made or registered: the driver's own
/// from then on.
#[cfg(feature = "candle-cuda")]
static REFUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Does this process fill ordinary memory and register it ([`PinnedHost`])?
/// `SWARMLLM_BANK_MEMORY=driver` is the A/B: the driver's own, as before.
#[cfg(feature = "candle-cuda")]
fn registers_its_own() -> bool {
    static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cfg!(target_os = "linux")
        && *ASKED.get_or_init(|| std::env::var("SWARMLLM_BANK_MEMORY").as_deref() != Ok("driver"))
        && !REFUSED.load(std::sync::atomic::Ordering::Relaxed)
}

impl PinnedHost {
    /// `len` bytes of memory `card` reads in place, written by `fill` — and how
    /// long the memory took beside the fill: the driver's share of it.
    #[cfg(feature = "candle-cuda")]
    pub(crate) fn filled(
        card: &Device,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<(Self, std::time::Duration)> {
        if registers_its_own() {
            match memmap2::MmapMut::map_anon(len.max(1)) {
                Ok(map) => return Self::filled_here(card, len, map, fill),
                Err(e) => refused("made", &e),
            }
        }
        let began = std::time::Instant::now();
        let mut block = Self::from_the_driver(card, len)?;
        let took = began.elapsed();
        fill(block.bytes_mut())?;
        Ok((block, took))
    }

    /// [`Self::filled`] in ordinary memory `map`, registered once full. Where
    /// the driver will not take it, the bytes go into memory of its own.
    #[cfg(feature = "candle-cuda")]
    fn filled_here(
        card: &Device,
        len: usize,
        mut map: memmap2::MmapMut,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<(Self, std::time::Duration)> {
        crate::inference::large_pages::before_filling(len);
        #[cfg(target_os = "linux")]
        {
            let _ = map.advise(memmap2::Advice::HugePage); // advice: small ones do too
        }
        fill(&mut map[..len])?;
        let began = std::time::Instant::now();
        let block = match Self::registered(card, len, map) {
            Ok(block) => block,
            Err((map, e)) => {
                refused("registered", &e);
                let mut block = Self::from_the_driver(card, len)?;
                block.bytes_mut().copy_from_slice(&map[..len]);
                block
            }
        };
        Ok((block, began.elapsed()))
    }

    #[cfg(not(feature = "candle-cuda"))]
    pub(crate) fn filled(
        _card: &Device,
        _len: usize,
        _fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<(Self, std::time::Duration)> {
        candle_core::bail!("pinned host memory needs a card build")
    }

    /// `map` as memory `card` reads in place; `map` back, and why, where the
    /// driver refuses it.
    #[cfg(feature = "candle-cuda")]
    fn registered(
        card: &Device,
        len: usize,
        mut map: memmap2::MmapMut,
    ) -> std::result::Result<Self, (memmap2::MmapMut, candle_core::Error)> {
        use candle_core::cuda_backend::cudarc::driver::sys;
        use candle_core::cuda_backend::WrapErr;
        let ptr = map.as_mut_ptr();
        let register = || -> Result<u64> {
            let dev = card.as_cuda_device()?;
            dev.cuda_stream().context().bind_to_thread().w()?;
            let flags = sys::CU_MEMHOSTREGISTER_PORTABLE | sys::CU_MEMHOSTREGISTER_DEVICEMAP;
            // SAFETY: `ptr` is the start of a live mapping of `map.len()` bytes,
            // unregistered before it is unmapped ([`Drop`]).
            unsafe { sys::cuMemHostRegister_v2(ptr as *mut _, map.len(), flags) }
                .result()
                .w()?;
            // SAFETY: registered with DEVICEMAP just above.
            unsafe { mapped_address(ptr) }.inspect_err(|_| {
                // SAFETY: registered above, and nothing reads it yet.
                let _ = unsafe { sys::cuMemHostUnregister(ptr as *mut _) };
            })
        };
        match register() {
            Ok(device_address) => Ok(Self {
                ptr,
                len,
                device_address,
                ours: Some(map),
                card: card.clone(),
            }),
            Err(e) => Err((map, e)),
        }
    }

    /// `len` bytes of the driver's own pinned memory mapped for `card`.
    #[cfg(feature = "candle-cuda")]
    pub(super) fn from_the_driver(card: &Device, len: usize) -> Result<Self> {
        use candle_core::cuda_backend::cudarc::driver::result;
        use candle_core::cuda_backend::WrapErr;
        let dev = card.as_cuda_device()?;
        dev.cuda_stream().context().bind_to_thread().w()?;
        const PORTABLE: u32 = 0x01;
        const DEVICEMAP: u32 = 0x02;
        // SAFETY: a fresh allocation of `len` bytes; nothing reads it before
        // the loader has filled it.
        let ptr = unsafe { result::malloc_host(len.max(1), PORTABLE | DEVICEMAP) }.w()? as *mut u8;
        // SAFETY: `ptr` came from `cuMemHostAlloc` with DEVICEMAP just above.
        let device_address = unsafe { mapped_address(ptr) }.inspect_err(|_| {
            // SAFETY: `ptr` came from `malloc_host` and is not used again.
            let _ = unsafe { result::free_host(ptr as *mut _) };
        })?;
        Ok(Self {
            ptr,
            len,
            device_address,
            ours: None,
            card: card.clone(),
        })
    }

    /// Bytes `0..len` as a slice to fill (the loader reads the file into it).
    #[cfg(feature = "candle-cuda")]
    pub(super) fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: the allocation is `len` bytes and `&mut self` is unique.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    pub(crate) fn device_address(&self) -> u64 {
        self.device_address
    }

    /// Where this process sees it: for the words and rows both sides write
    /// ([`super::bank_answers`]).
    #[cfg(feature = "candle-cuda")]
    pub(super) fn host(&self) -> *mut u8 {
        self.ptr
    }
}

/// Ordinary memory could not be `what` for the card: said once, and the driver's
/// own is used from here on.
#[cfg(feature = "candle-cuda")]
fn refused(what: &str, e: &dyn std::fmt::Display) {
    if !REFUSED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::warn!(
            error = %e,
            "expert bank: ordinary memory could not be {what} for the card — using the driver's own, which takes longer to load"
        );
    }
}

/// The address a kernel reads the pinned memory at `ptr` at.
///
/// # Safety
/// `ptr` is the start of memory the driver allocated or registered with
/// `DEVICEMAP`, and a context of its card is bound to this thread.
#[cfg(feature = "candle-cuda")]
unsafe fn mapped_address(ptr: *mut u8) -> Result<u64> {
    use candle_core::cuda_backend::cudarc::driver::sys;
    use candle_core::cuda_backend::WrapErr;
    let mut address: sys::CUdeviceptr = 0;
    // SAFETY: the caller's.
    unsafe { sys::cuMemHostGetDevicePointer_v2(&mut address, ptr as *mut _, 0) }
        .result()
        .w()?;
    Ok(address)
}

impl Drop for PinnedHost {
    /// Freed on whichever thread drops the model — an unload's or a superseding
    /// range's, not the loader's — so the card's context is bound first, or
    /// the driver's free fails on a thread without one and the memory stays
    /// pinned while the daemon releases its charge (release review of #366
    /// (5), 2026-12-11); and the card's stream is drained first, so a kernel
    /// still queued from a forward that failed mid-way never reads freed
    /// memory (cudarc's own `PinnedHostSlice` synchronizes before its free).
    fn drop(&mut self) {
        #[cfg(feature = "candle-cuda")]
        {
            use candle_core::cuda_backend::cudarc::driver::{result, sys};
            if let Ok(dev) = self.card.as_cuda_device() {
                let stream = dev.cuda_stream();
                if let Err(e) = stream.context().bind_to_thread() {
                    tracing::error!(error = %e, "expert bank: the card's context could not be bound to free its pinned memory");
                }
                if let Err(e) = stream.synchronize() {
                    tracing::error!(error = %e, "expert bank: the card's stream could not be drained before its pinned memory is freed");
                }
            }
            let ours = self.ours.take();
            let freed = if ours.is_some() {
                // SAFETY: registered at this address in `registered`; every view
                // holds an `Arc` to this value, so none is left.
                unsafe { sys::cuMemHostUnregister(self.ptr as *mut _) }.result()
            } else {
                // SAFETY: `ptr` came from `malloc_host`; as above, no view is left.
                unsafe { result::free_host(self.ptr as *mut _) }
            };
            if let Err(e) = freed {
                // Memory the driver still counts as the card's is never unmapped.
                std::mem::forget(ours);
                tracing::error!(
                    mb = self.len >> 20,
                    error = %e,
                    "expert bank: pinned memory could not be freed — it stays pinned until this model process ends"
                );
            }
        }
    }
}

impl HostBytes for PinnedHost {
    fn ptr(&self) -> *mut u8 {
        self.ptr
    }
    fn len(&self) -> usize {
        self.len
    }
}

/// What a load's expert banks pinned, and how long the pinning took — logged
/// when the load's placement lets go of it (#366 (5)). Pinning under WSL2 took
/// 8.5-9 s of the 30B's 15 s banked load (10,008 MB in 144 stacks), against
/// 9.4 s for the whole load placed by layer, with the same ~5 s of shard reads.
///
/// Pinning on a thread of its own ahead of the reads (PyTorch's DataLoader
/// `pin_memory_thread`) was built and measured on the rig and dropped
/// (2026-12-11): the reader never waited for a block, yet the load took 15.6 s
/// against 14.7-15.2 pinning each block where its read reached it — the reads
/// and uploads slowed by what the pinning no longer held up — and one load,
/// its 10 GB pinned before the reads on a machine with 14.7 GB free, took
/// 41.7 s. Memory filled first and pinned after (#824) is what ended it.
#[derive(Debug)]
pub(crate) struct BankPinning {
    card: Device,
    stacks: std::sync::atomic::AtomicU64,
    bytes: std::sync::atomic::AtomicU64,
    /// Of `bytes`, those in ordinary memory registered with the card.
    registered: std::sync::atomic::AtomicU64,
    us: std::sync::atomic::AtomicU64,
}

impl BankPinning {
    pub(crate) fn new(card: &Device) -> Self {
        Self {
            card: card.clone(),
            stacks: std::sync::atomic::AtomicU64::new(0),
            bytes: std::sync::atomic::AtomicU64::new(0),
            registered: std::sync::atomic::AtomicU64::new(0),
            us: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// [`PinnedHost::filled`] for the load's card, the memory's own time counted.
    pub(crate) fn filled(
        &self,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<PinnedHost> {
        use std::sync::atomic::Ordering::Relaxed;
        let (block, took) = PinnedHost::filled(&self.card, len, fill)?;
        self.us.fetch_add(took.as_micros() as u64, Relaxed);
        self.stacks.fetch_add(1, Relaxed);
        self.bytes.fetch_add(len as u64, Relaxed);
        if block.ours.is_some() {
            self.registered.fetch_add(len as u64, Relaxed);
        }
        Ok(block)
    }
}

impl Drop for BankPinning {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        tracing::info!(
            stacks = self.stacks.load(Relaxed),
            mb = self.bytes.load(Relaxed) >> 20,
            registered_mb = self.registered.load(Relaxed) >> 20,
            pinning_ms = self.us.load(Relaxed) / 1000,
            "DIAG: expert banks' pinned memory (#366 (5))"
        );
    }
}

/// One projection of a banked layer as the bank sees it: each expert's
/// address in mapped host memory, and the shape of one expert's matrix.
#[derive(Debug, Clone)]
#[cfg_attr(not(feature = "candle-cuda"), allow(dead_code))] // read by the card build only
pub(crate) struct BankedProjection {
    pub(crate) dtype: GgmlDType,
    /// One expert's matrix, `(rows, cols)`.
    pub(crate) dims: (usize, usize),
    /// Expert `e`'s bytes start at `host_addresses[e]` (card-readable).
    pub(crate) host_addresses: Vec<u64>,
}

#[cfg_attr(not(feature = "candle-cuda"), allow(dead_code))] // read by the card build only
impl BankedProjection {
    /// Bytes of one expert's matrix.
    pub(crate) fn bytes(&self) -> usize {
        self.dims.0 * self.dims.1 / self.dtype.block_size() * self.dtype.type_size()
    }
}

/// A layer's slots on its card and the state `moe_bank.cu` keeps for them.
#[derive(Debug)]
#[cfg_attr(not(feature = "candle-cuda"), allow(dead_code))] // read by the card build only
pub(crate) struct ExpertBank {
    n_experts: usize,
    n_slots: usize,
    /// gate, up, down: dtype and `(rows, cols)` of one expert.
    projections: [(GgmlDType, (usize, usize)); 3],
    /// The card buffers, kept alive; the kernels reach them at `raw`.
    _held: Vec<Tensor>,
    raw: BankAddresses,
    /// Picks a step may carry: the fill's grid has one row each.
    most_ids: usize,
    /// The totals `moe_bank.cu` keeps ([`BankCounts`]), five `i64`s.
    counts: Tensor,
    /// The same totals for what prompts left in the slots
    /// ([`Self::keep_from_a_prompt`]), apart: they are no step's.
    kept: Tensor,
    device: Device,
    /// Where the processor answers for this bank's missing experts, once the
    /// model is loaded ([`super::bank_answers`]); empty: they are copied inside
    /// the step.
    #[cfg(feature = "candle-cuda")]
    seat: std::sync::OnceLock<super::bank_answers::Seat>,
    /// This step's picks the card multiplies, and those a late answer leaves
    /// to it ([`Self::ask`]); -1 elsewhere.
    #[cfg(feature = "candle-cuda")]
    card_ids: Tensor,
    #[cfg(feature = "candle-cuda")]
    late_ids: Tensor,
    /// Keeps the pinned host blocks alive as long as the bank reads them.
    _hosts: Vec<std::sync::Arc<dyn HostBytes>>,
}

/// The copies beside the steps write into every bank of the model: they are
/// stopped before the first of them frees its slots.
#[cfg(feature = "candle-cuda")]
impl Drop for ExpertBank {
    fn drop(&mut self) {
        if let Some(seat) = self.seat.get() {
            seat.answers.shut();
        }
    }
}

/// What the copies beside the steps need of a bank, and its picks and width.
#[cfg(feature = "candle-cuda")]
#[derive(Debug, Clone, Copy)]
pub(super) struct BankForFills {
    pub(super) host: u64,
    pub(super) slot_base: u64,
    pub(super) bytes: u64,
    pub(super) coming: u64,
    pub(super) n_experts: usize,
    pub(super) most_ids: usize,
    pub(super) hidden: usize,
}

/// A step's picks told apart by [`ExpertBank::ask`]: the card's own, and the
/// ones it takes after a late answer.
#[cfg(feature = "candle-cuda")]
pub(crate) struct AskedStep {
    pub(crate) card_ids: Tensor,
    pub(crate) late_ids: Tensor,
    ids_at: u64,
    tokens: usize,
    topk: usize,
}

/// The card addresses of the bank's buffers (fixed for its life).
#[derive(Debug, Clone, Copy)]
#[cfg_attr(not(feature = "candle-cuda"), allow(dead_code))] // read by the card build only
struct BankAddresses {
    slot_expert: u64,
    expert_slot: u64,
    stamp: u64,
    clock: u64,
    where_: u64,
    host: u64,
    slot_base: u64,
    bytes: u64,
    fetch: u64,
    nfetch: u64,
    counts: u64,
    coming: u64,
    card_ids: u64,
    late_ids: u64,
    n_asked: u64,
}

/// What a bank did since it was made: picks it found in a slot, experts it
/// copied in, and picks it read in place (no slot free of this step's picks);
/// and of the experts prompt stacks took from it, those a slot held (copied
/// card to card) and those that crossed the bus.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct BankCounts {
    pub(crate) found: u64,
    pub(crate) copied: u64,
    pub(crate) read_in_place: u64,
    pub(crate) prompt_from_slots: u64,
    pub(crate) prompt_from_host: u64,
    /// Picks the processor was asked to answer, and layers it was late for.
    pub(crate) asked: u64,
    pub(crate) late: u64,
    /// Experts prompts copied into slots for their replies
    /// ([`ExpertBank::keep_from_a_prompt`]).
    pub(crate) kept: u64,
}

impl BankCounts {
    /// What happened between `earlier` and these totals — `self` whole when
    /// `earlier` is from a bank since replaced (its totals were larger).
    pub(crate) fn since(self, earlier: Self) -> Self {
        if self.found < earlier.found || self.prompt_from_host < earlier.prompt_from_host {
            return self;
        }
        Self {
            found: self.found - earlier.found,
            copied: self.copied.saturating_sub(earlier.copied),
            read_in_place: self.read_in_place.saturating_sub(earlier.read_in_place),
            prompt_from_slots: self
                .prompt_from_slots
                .saturating_sub(earlier.prompt_from_slots),
            prompt_from_host: self.prompt_from_host - earlier.prompt_from_host,
            asked: self.asked.saturating_sub(earlier.asked),
            late: self.late.saturating_sub(earlier.late),
            kept: self.kept.saturating_sub(earlier.kept),
        }
    }

    /// Of a step's picks, the share a slot held, in percent (`None` before
    /// any).
    pub(crate) fn found_pct(self) -> Option<f64> {
        // An asked pick is copied beside the step too: counted once, as asked.
        let missed = if self.asked > 0 {
            self.asked + self.read_in_place
        } else {
            self.copied + self.read_in_place
        };
        let picks = self.found + missed;
        (picks > 0).then_some(100.0 * self.found as f64 / picks as f64)
    }
}

impl ExpertBank {
    /// `n_slots` slots on `card` for a layer of `n_experts` experts whose
    /// projections (gate, up, down) live in host memory as `projections` says,
    /// for steps of at most `most_ids` picks. `hosts` are the blocks the
    /// addresses point into, held for the bank's life.
    #[cfg(feature = "candle-cuda")]
    pub(crate) fn new(
        card: &Device,
        n_experts: usize,
        n_slots: usize,
        projections: [&BankedProjection; 3],
        most_ids: usize,
        hosts: Vec<std::sync::Arc<dyn HostBytes>>,
    ) -> Result<Self> {
        use candle_core::DType;
        if n_slots == 0 || n_experts == 0 || n_slots > n_experts {
            candle_core::bail!("an expert bank of {n_slots} slots for {n_experts} experts")
        }
        if projections
            .iter()
            .any(|p| p.host_addresses.len() != n_experts)
        {
            candle_core::bail!("an expert bank's projections must list all {n_experts} experts")
        }
        let bytes: Vec<usize> = projections.iter().map(|p| p.bytes()).collect();
        let slots = bytes
            .iter()
            .map(|&b| Tensor::zeros(n_slots * b, DType::U8, card))
            .collect::<Result<Vec<_>>>()?;
        let slot_base: Vec<i64> = slots
            .iter()
            .map(|t| card_address(t).map(|a| a as i64))
            .collect::<Result<_>>()?;
        let host: Vec<i64> = projections
            .iter()
            .flat_map(|p| p.host_addresses.iter().map(|&a| a as i64))
            .collect();
        let empty = u32::MAX; // -1 as the kernel's int32
        let on_card_u32 = |v: Vec<u32>| {
            let n = v.len();
            Tensor::from_vec(v, n, card)
        };
        let on_card_i64 = |v: Vec<i64>| {
            let n = v.len();
            Tensor::from_vec(v, n, card)
        };
        let most_ids = most_ids.max(1);
        let slot_expert = on_card_u32(vec![empty; n_slots])?;
        let expert_slot = on_card_u32(vec![empty; n_experts])?;
        let stamp = on_card_u32(vec![0; n_slots])?;
        let clock = on_card_u32(vec![0; 1])?;
        let where_ = on_card_i64(host.clone())?;
        let host_t = on_card_i64(host)?;
        let slot_base_t = on_card_i64(slot_base)?;
        let bytes_t = on_card_i64(bytes.iter().map(|&b| b as i64).collect())?;
        let fetch = on_card_u32(vec![0; 2 * most_ids])?;
        let nfetch = on_card_u32(vec![0; 1])?;
        let counts = on_card_i64(vec![0; 7])?;
        let kept = on_card_i64(vec![0; 7])?;
        let coming = on_card_u32(vec![0; n_slots])?;
        let card_ids = on_card_u32(vec![empty; most_ids])?;
        let late_ids = on_card_u32(vec![empty; most_ids])?;
        let n_asked = on_card_u32(vec![0; 1])?;
        let raw = BankAddresses {
            slot_expert: card_address(&slot_expert)?,
            expert_slot: card_address(&expert_slot)?,
            stamp: card_address(&stamp)?,
            clock: card_address(&clock)?,
            where_: card_address(&where_)?,
            host: card_address(&host_t)?,
            slot_base: card_address(&slot_base_t)?,
            bytes: card_address(&bytes_t)?,
            fetch: card_address(&fetch)?,
            nfetch: card_address(&nfetch)?,
            counts: card_address(&counts)?,
            coming: card_address(&coming)?,
            card_ids: card_address(&card_ids)?,
            late_ids: card_address(&late_ids)?,
            n_asked: card_address(&n_asked)?,
        };
        let mut held = slots;
        held.extend([
            slot_expert,
            expert_slot,
            stamp,
            clock,
            where_,
            host_t,
            slot_base_t,
            bytes_t,
            fetch,
            nfetch,
            coming,
            n_asked,
        ]);
        Ok(Self {
            n_experts,
            n_slots,
            projections: [0, 1, 2].map(|p| (projections[p].dtype, projections[p].dims)),
            _held: held,
            raw,
            most_ids,
            counts,
            kept,
            device: card.clone(),
            seat: std::sync::OnceLock::new(),
            card_ids,
            late_ids,
            _hosts: hosts,
        })
    }

    pub(crate) fn n_slots(&self) -> usize {
        self.n_slots
    }

    /// The most words of `k` picks each that one check of guesses may hold
    /// ([`words_the_slots_serve`]). Past it the step's own picks push each other
    /// out of the slots, each one copied or asked while the card waits.
    /// `SWARMLLM_BANK_CHECK_WIDTH=n` asks for another (A/B).
    ///
    /// gpt-oss-20b (14 slots of 32 experts, 4 picks): one word 15 ms, three 45,
    /// eight 196 to 266, so eight guesses all right were still a loss, and two
    /// such checks a tenth of every reply. Three for eight: 61.2 tokens a second
    /// for 58.1, a file written again 52.4 for 44.9; four: level, and 44.7. The
    /// 30B's small experts (55 of 128, 8 picks) lose by the same rule: six words
    /// for eight wrote a file again at 129 for 135 (2026-12-31).
    ///
    /// Prior art: MoE-Spec (arXiv 2602.16052) and SpecFit (2610.15417): a check
    /// costs the UNION of its words' experts. The first leaves experts out, which
    /// changes the words; only the width is held here.
    pub(crate) fn widest_check(&self, k: usize) -> usize {
        static ASKED: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let asked = *ASKED.get_or_init(|| {
            let width = std::env::var("SWARMLLM_BANK_CHECK_WIDTH").ok()?;
            width.parse().ok().filter(|&n| n > 0)
        });
        let large = self.slot_bytes() > LARGE_EXPERT_BYTES;
        asked.unwrap_or_else(|| words_the_slots_serve(self.n_slots, self.n_experts, k, large))
    }

    /// Does a forward of `tokens` tokens of `x` read its experts through the
    /// bank? Only a short one ([`BANK_MOST_TOKENS`]) on the bank's own card.
    pub(crate) fn serves(&self, tokens: usize, x: &Tensor) -> bool {
        tokens <= BANK_MOST_TOKENS && x.device().same_device(&self.device)
    }

    /// Places this step's picks `ids` (u32 on the card, every token's top-k,
    /// contiguous): slots for the experts missing, their copies queued — all
    /// on the card's stream, nothing read back.
    #[cfg(feature = "candle-cuda")]
    pub(crate) fn place(&self, ids: &Tensor) -> Result<()> {
        self.place_from(ids, self.raw.host, self.raw.counts)
    }

    /// [`Self::place`] with the copies read from the addresses the table at
    /// `from` lists (one per projection and expert), counted at `counts`.
    #[cfg(feature = "candle-cuda")]
    fn place_from(&self, ids: &Tensor, from: u64, counts: u64) -> Result<()> {
        use candle_core::cuda_backend::kernels::ffi;
        let n_ids = ids.elem_count();
        let most = self.most_ids;
        if n_ids > most {
            candle_core::bail!("{n_ids} picks for an expert bank made for {most}")
        }
        let ids_at = card_address(ids)?;
        let stream = self.device.as_cuda_device()?.cuda_stream().cu_stream() as i64;
        let r = self.raw;
        // SAFETY: every address is a live card buffer of this bank (or `ids`
        // and `from`, alive for the call) on the device's one stream, sized as
        // `moe_bank.cu` reads it: `n_ids` picks within `most_ids`.
        unsafe {
            ffi::moe_bank_place(
                ids_at as *const i32,
                n_ids as i32,
                self.n_experts as i32,
                self.n_slots as i32,
                r.slot_expert as *mut i32,
                r.expert_slot as *mut i32,
                r.stamp as *mut u32,
                r.clock as *mut u32,
                r.where_ as *mut u64,
                r.host as *const u64,
                r.slot_base as *const u64,
                r.bytes as *const u64,
                r.coming as *const u32,
                r.fetch as *mut i32,
                r.nfetch as *mut i32,
                counts as *mut u64,
                from as *const u64,
                FILL_BLOCKS,
                stream,
            );
        }
        Ok(())
    }

    /// Leaves the experts a prompt's last words used in the slots, for its
    /// reply to begin with: `stacks` is what [`Self::stack_for_prompt`] made of
    /// `used`, so the copies are card to card; `ids` every word's `k` picks, by
    /// expert. A slot that holds one of them keeps it.
    ///
    /// Large experts are left out ([`LARGE_EXPERT_BYTES`]).
    #[cfg(feature = "candle-cuda")]
    pub(crate) fn keep_from_a_prompt(
        &self,
        used: &[usize],
        stacks: [&QTensor; 3],
        ids: &[u32],
        k: usize,
    ) -> Result<()> {
        if self.slot_bytes() > LARGE_EXPERT_BYTES {
            return Ok(());
        }
        let keep = experts_to_keep(ids, k, self.n_experts, self.n_slots.min(self.most_ids));
        if keep.is_empty() {
            return Ok(());
        }
        let mut from = vec![0i64; 3 * self.n_experts];
        for (p, stack) in stacks.into_iter().enumerate() {
            let (dtype, (rows, cols)) = self.projections[p];
            if stack.dtype() != dtype || stack.shape().dims() != [used.len(), rows, cols] {
                candle_core::bail!("not this bank's stack: {:?}", stack.shape())
            }
            let base = stack.device_ptr()? as i64;
            let bytes = (stack.storage_size_in_bytes() / used.len()) as i64;
            for (j, &e) in used.iter().enumerate() {
                from[p * self.n_experts + e] = base + j as i64 * bytes;
            }
        }
        if keep.iter().any(|&e| from[e as usize] == 0) {
            candle_core::bail!("a prompt's pick is not in its stack")
        }
        let n_keep = keep.len();
        let keep = Tensor::from_vec(keep, n_keep, &self.device)?;
        let from = Tensor::from_vec(from, 3 * self.n_experts, &self.device)?;
        self.place_from(&keep, card_address(&from)?, card_address(&self.kept)?)
    }

    #[cfg(not(feature = "candle-cuda"))]
    pub(crate) fn keep_from_a_prompt(
        &self,
        _used: &[usize],
        _stacks: [&QTensor; 3],
        _ids: &[u32],
        _k: usize,
    ) -> Result<()> {
        candle_core::bail!("an expert bank needs a card build")
    }

    /// The card this bank's slots are on.
    #[cfg(feature = "candle-cuda")]
    pub(super) fn card(&self) -> &Device {
        &self.device
    }

    /// May the processor answer for `ffn`'s missing experts? Where a step's
    /// products are the two launches that pass a pick by (`moe_card`): biases of
    /// the experts' own (gpt-oss) are added inside them, so they lie on the card
    /// and gate and up are of one type, as that launch takes them.
    #[cfg(feature = "candle-cuda")]
    pub(super) fn may_be_answered(&self, ffn: &super::MoeFfn) -> bool {
        let (down, dims) = self.projection(2);
        let hidden = self.projections[0].1 .1;
        ffn.expert_biases.as_ref().is_none_or(|b| {
            b.on(&self.device).is_some()
                && self.projections[0] == self.projections[1]
                && super::moe_card::gate_up_fused()
                && matches!(
                    ffn.activation,
                    super::Activation::SiLU | super::Activation::SwigluOai
                )
        }) && ffn.gate_up_scales.is_none()
            && !ffn.routing.weight_before_ffn
            && ffn.experts.len() == self.n_experts
            && dims.1 == hidden
            && super::moe_card::down_sums_for_a_step(down, dims, ffn.n_experts_used)
    }

    /// What one slot's copy moves: an expert's gate, up and down.
    pub(super) fn slot_bytes(&self) -> usize {
        (self.projections.iter())
            .map(|&(t, (rows, cols))| rows * cols / t.block_size() * t.type_size())
            .sum()
    }

    #[cfg(feature = "candle-cuda")]
    pub(super) fn for_fills(&self) -> BankForFills {
        BankForFills {
            host: self.raw.host,
            slot_base: self.raw.slot_base,
            bytes: self.raw.bytes,
            coming: self.raw.coming,
            n_experts: self.n_experts,
            most_ids: self.most_ids,
            hidden: self.projections[0].1 .1,
        }
    }

    #[cfg(feature = "candle-cuda")]
    pub(super) fn take_seat(&self, seat: super::bank_answers::Seat) {
        let _ = self.seat.set(seat);
    }

    #[cfg(all(test, feature = "candle-cuda"))]
    pub(crate) fn stop_the_answers_for_test(&self) {
        if let Some(seat) = self.seat.get() {
            seat.answers.shut();
        }
    }

    /// Milliseconds the processor's answers took since the load, the picks they
    /// were for and the launches of the copies, for the whole model.
    pub(crate) fn answers_took(&self) -> Option<(f64, u64, u64)> {
        #[cfg(feature = "candle-cuda")]
        {
            self.seat.get().map(|s| s.answers.took())
        }
        #[cfg(not(feature = "candle-cuda"))]
        {
            None
        }
    }

    /// [`Self::place`] without a copy in the step's way: the picks a slot holds
    /// are the card's, the missing ones are asked of the processor with their
    /// `weights` and the step's `rows` (`[tokens, hidden]` f32), their copies
    /// queued beside the step. `None`: nobody answers for this bank now, and the
    /// caller places them.
    #[cfg(feature = "candle-cuda")]
    pub(crate) fn ask(
        &self,
        ids: &Tensor,
        weights: &Tensor,
        rows: &Tensor,
        tokens: usize,
        topk: usize,
    ) -> Result<Option<AskedStep>> {
        use candle_core::cuda_backend::kernels::ffi;
        let Some(seat) = self.seat.get() else {
            return Ok(None);
        };
        let n_ids = ids.elem_count();
        let hidden = rows.dim(1)?;
        if !seat.answers.begins(seat.index, tokens)
            || n_ids != tokens * topk
            || n_ids > seat.most_ids
            || tokens > BANK_MOST_TOKENS
            || weights.elem_count() != n_ids
            || rows.elem_count() != tokens * hidden
            || hidden != self.projections[0].1 .1
        {
            return Ok(None);
        }
        let ids_at = card_address(ids)?;
        let stream = self.device.as_cuda_device()?.cuda_stream().cu_stream() as i64;
        let r = self.raw;
        // SAFETY: as `place`; `weights` and `rows` are contiguous f32 of the
        // sizes just checked, alive for the call, and the seat's addresses are
        // this bank's part of the answers' mapped block, laid out for
        // `most_ids` picks and `BANK_MOST_TOKENS` rows of `hidden`.
        unsafe {
            ffi::moe_bank_ask_step(
                ids_at as *const i32,
                card_address(weights)? as *const f32,
                card_address(rows)? as *const f32,
                tokens as i32,
                topk as i32,
                hidden as i32,
                seat.index as i32,
                self.n_experts as i32,
                self.n_slots as i32,
                r.slot_expert as *mut i32,
                r.expert_slot as *mut i32,
                r.stamp as *mut u32,
                r.clock as *mut u32,
                r.where_ as *mut u64,
                r.host as *const u64,
                r.slot_base as *const u64,
                r.bytes as *const u64,
                r.coming as *mut u32,
                seat.queue as *mut _,
                r.card_ids as *mut i32,
                r.late_ids as *mut i32,
                r.n_asked as *mut i32,
                r.counts as *mut u64,
                seat.asked as *mut _,
                seat.most_ids as i32,
                seat.number as *mut u32,
                seat.queued as *mut u32,
                seat.most_queued,
                stream,
            );
        }
        Ok(Some(AskedStep {
            card_ids: self.card_ids.narrow(0, 0, n_ids)?,
            late_ids: self.late_ids.narrow(0, 0, n_ids)?,
            ids_at,
            tokens,
            topk,
        }))
    }

    /// The processor's rows for `step` added to `sums` (`[tokens, hidden]` f32,
    /// the card's own picks summed), waited for on the card for a bounded time.
    /// Where they came late `step.late_ids` names the picks still to be added.
    #[cfg(feature = "candle-cuda")]
    pub(crate) fn answer(&self, step: &AskedStep, sums: &Tensor) -> Result<()> {
        use candle_core::cuda_backend::kernels::ffi;
        let Some(seat) = self.seat.get() else {
            candle_core::bail!("an answer to a bank that asked nobody")
        };
        let hidden = sums.dim(1)?;
        if sums.elem_count() != step.tokens * hidden || hidden != self.projections[0].1 .1 {
            candle_core::bail!("the answer's rows are not the step's")
        }
        let (patience, each, hold) = seat.answers.patience();
        let stream = self.device.as_cuda_device()?.cuda_stream().cu_stream() as i64;
        let r = self.raw;
        // SAFETY: as `ask`, whose picks' buffer the caller still holds; `sums`
        // is `tokens * hidden` contiguous f32 no other operation reads yet.
        unsafe {
            ffi::moe_bank_answer_step(
                card_address(sums)? as *mut f32,
                step.tokens as i32,
                step.topk as i32,
                hidden as i32,
                r.clock as *const u32,
                r.n_asked as *const i32,
                step.ids_at as *const i32,
                r.card_ids as *const i32,
                r.late_ids as *mut i32,
                seat.queue as *mut _,
                r.counts as *mut u64,
                seat.answered as *const u32,
                seat.rows as *const f32,
                seat.lates as *mut u32,
                patience,
                each,
                hold,
                stream,
            );
        }
        Ok(())
    }

    /// A forward's stack of the experts it picks, `used` (each below the
    /// layer's expert count): one `[used.len(), rows, cols]` tensor per
    /// projection on the bank's card, entry `j` expert `used[j]`, copied from
    /// where the bank says it is — its slot, card to card, or host memory over
    /// the bus. Only the picked experts, so the caller numbers its picks by
    /// entry. The bank is left as it is: a prompt's picks are many and once
    /// (what its reply starts with: [`Self::keep_from_a_prompt`]).
    /// Copied from host memory alone, the 30B's 40-token prompt read every
    /// banked layer's picks over the bus, 48 layers where a by-layer placement
    /// reads 27, and its first token came 0.45 s later (2026-12-11).
    #[cfg(feature = "candle-cuda")]
    pub(crate) fn stack_for_prompt(&self, used: &[usize]) -> Result<[std::sync::Arc<QTensor>; 3]> {
        use candle_core::cuda_backend::kernels::ffi;
        use candle_core::quantized::{cuda::QCudaStorage, QStorage};
        if let Some(&e) = used.iter().find(|&&e| e >= self.n_experts) {
            candle_core::bail!("expert {e} of a bank of {} experts", self.n_experts)
        }
        if used.is_empty() {
            candle_core::bail!("a stack of no experts")
        }
        let cuda = self.device.as_cuda_device()?;
        let stack = |p: usize| {
            let (dtype, (rows, cols)) = self.projections[p];
            let storage = QCudaStorage::zeros(cuda, used.len() * rows * cols, dtype)?;
            QTensor::new(QStorage::Cuda(storage), (used.len(), rows, cols))
        };
        let stacks = [stack(0)?, stack(1)?, stack(2)?];
        {
            let dst = stacks
                .iter()
                .map(|q| q.device_ptr().map(|p| p as i64))
                .collect::<Result<Vec<_>>>()?;
            let pairs: Vec<u32> = used
                .iter()
                .enumerate()
                .flat_map(|(j, &e)| [e as u32, j as u32])
                .collect();
            let n_pairs = pairs.len();
            let fetch = Tensor::from_vec(pairs, n_pairs, &self.device)?;
            let nfetch = Tensor::from_vec(vec![used.len() as u32], 1, &self.device)?;
            let dst = Tensor::from_vec(dst, 3, &self.device)?;
            let stream = cuda.cuda_stream().cu_stream() as i64;
            // SAFETY: `where`, `host`, `bytes` and `counts` are this bank's
            // live buffers, the
            // stacks are `used.len()` entries of `bytes[p]` each, every listed
            // expert is below `n_experts` and every entry below `used.len()`; `fetch`, `nfetch` and `dst`
            // are freed in the stream's order, after the copy.
            unsafe {
                ffi::moe_bank_gather(
                    card_address(&fetch)? as *const i32,
                    card_address(&nfetch)? as *const i32,
                    used.len() as i32,
                    self.n_experts as i32,
                    self.raw.where_ as *const u64,
                    self.raw.host as *const u64,
                    card_address(&dst)? as *const u64,
                    self.raw.bytes as *const u64,
                    self.raw.counts as *mut u64,
                    FILL_BLOCKS,
                    stream,
                );
            }
        }
        Ok(stacks.map(std::sync::Arc::new))
    }

    #[cfg(not(feature = "candle-cuda"))]
    pub(crate) fn stack_for_prompt(&self, _used: &[usize]) -> Result<[std::sync::Arc<QTensor>; 3]> {
        candle_core::bail!("an expert bank needs a card build")
    }

    /// Is this bank on `card`?
    pub(crate) fn on(&self, card: &Device) -> bool {
        self.device.same_device(card)
    }

    /// The card a forward of `tokens` tokens the bank does not serve reads its
    /// picks on ([`Self::stack_for_prompt`]): `prompt_card`, when it is the
    /// bank's and the forward is wider than the bank's own — a peer's check
    /// of 9-17 rows and a short prompt too, not only a prompt of
    /// `PROMPT_ON_CARD_MIN_TOKENS`: most of their picks are in a slot already,
    /// so the card takes them for less than the processor (#366 (5)). `None`
    /// with `SWARMLLM_BANK_PROMPT_STACK=0`.
    pub(crate) fn card_for<'a>(
        &self,
        prompt_card: Option<&'a Device>,
        tokens: usize,
        x: &Tensor,
    ) -> Option<&'a Device> {
        prompt_card.filter(|card| {
            tokens > BANK_MOST_TOKENS
                && self.on(card)
                && prompts_stack_from_the_bank()
                && (x.device().is_cpu() || x.device().same_device(card))
        })
    }

    #[cfg(not(feature = "candle-cuda"))]
    pub(crate) fn new(
        _card: &Device,
        _n_experts: usize,
        _n_slots: usize,
        _projections: [&BankedProjection; 3],
        _most_ids: usize,
        _hosts: Vec<std::sync::Arc<dyn HostBytes>>,
    ) -> Result<Self> {
        candle_core::bail!("an expert bank needs a card build")
    }

    #[cfg(not(feature = "candle-cuda"))]
    pub(crate) fn place(&self, _ids: &Tensor) -> Result<()> {
        candle_core::bail!("an expert bank needs a card build")
    }

    /// Projection `p`'s row of the `where` table: each expert's address now.
    pub(crate) fn where_address(&self, p: usize) -> u64 {
        self.raw.where_ + (p * self.n_experts * std::mem::size_of::<u64>()) as u64
    }

    /// Projection `p`'s type and the `[n_experts, rows, cols]` it stands for.
    pub(crate) fn projection(&self, p: usize) -> (GgmlDType, (usize, usize, usize)) {
        let (dtype, (rows, cols)) = self.projections[p];
        (dtype, (self.n_experts, rows, cols))
    }

    /// The bank's totals so far — a copy back from the card, so never inside a
    /// captured step (a reply's end reads it).
    pub(crate) fn counts(&self) -> Result<BankCounts> {
        let counts = self.counts.to_vec1::<i64>()?;
        let kept = self.kept.to_vec1::<i64>()?;
        Ok(BankCounts {
            found: counts[0] as u64,
            copied: counts[1] as u64,
            read_in_place: counts[2] as u64,
            prompt_from_slots: counts[3] as u64,
            prompt_from_host: counts[4] as u64,
            asked: counts[5] as u64,
            late: counts[6] as u64,
            kept: kept[1] as u64,
        })
    }
}

/// The card address of a contiguous tensor's first element.
#[cfg(feature = "candle-cuda")]
pub(super) fn card_address(t: &Tensor) -> Result<u64> {
    use candle_core::cuda_backend::cudarc::driver::DevicePtr;
    use candle_core::Storage;
    let (storage, layout) = t.storage_and_layout();
    if !layout.is_contiguous() {
        candle_core::bail!("an expert bank reads contiguous buffers only")
    }
    let Storage::Cuda(c) = &*storage else {
        candle_core::bail!("an expert bank's buffers live on its card")
    };
    let offset = layout.start_offset() * t.dtype().size_in_bytes();
    let base = match t.dtype() {
        candle_core::DType::U8 => {
            let s = c.as_cuda_slice::<u8>()?;
            s.device_ptr(s.stream()).0
        }
        candle_core::DType::U32 => {
            let s = c.as_cuda_slice::<u32>()?;
            s.device_ptr(s.stream()).0
        }
        candle_core::DType::I64 => {
            let s = c.as_cuda_slice::<i64>()?;
            s.device_ptr(s.stream()).0
        }
        candle_core::DType::F32 => {
            let s = c.as_cuda_slice::<f32>()?;
            s.device_ptr(s.stream()).0
        }
        other => candle_core::bail!("an expert bank holds no {other:?} buffer"),
    };
    Ok(base + offset as u64)
}

/// A layer's expert stack (`[n_experts, rows, cols]` in the file, `bands` row
/// bands per expert — 2 for a fused gate|up stack) as pinned host memory the
/// card can read, with one processor tensor per band per expert viewing it.
#[derive(Debug)]
pub(crate) struct PinnedStack {
    pub(crate) owner: std::sync::Arc<PinnedHost>,
    /// `views[band][expert]`.
    pub(crate) views: Vec<Vec<QTensor>>,
    /// `projections[band]`: the addresses the bank reads.
    pub(crate) projections: Vec<BankedProjection>,
}

impl PinnedStack {
    /// The `n` experts of `rows × cols` `dtype` (in `bands` equal row bands
    /// each) in the block `filled` makes for the stack's size
    /// ([`PinnedHost::filled`]: the loader reads the file straight into it).
    pub(crate) fn read(
        dtype: GgmlDType,
        (n, rows, cols): (usize, usize, usize),
        bands: usize,
        filled: impl FnOnce(usize) -> Result<PinnedHost>,
    ) -> Result<Self> {
        let per_expert = rows * cols / dtype.block_size() * dtype.type_size();
        let Some(total) = per_expert.checked_mul(n) else {
            candle_core::bail!("{n} experts of {per_expert} bytes overflow")
        };
        if bands == 0 || rows % bands != 0 {
            candle_core::bail!("{rows} rows do not split into {bands} bands")
        }
        let owner = filled(total)?;
        if owner.len != total {
            candle_core::bail!("a pinned block of {} bytes for {total}", owner.len)
        }
        let owner = std::sync::Arc::new(owner);
        let band = per_expert / bands;
        let band_rows = rows / bands;
        let mut views: Vec<Vec<QTensor>> = (0..bands).map(|_| Vec::with_capacity(n)).collect();
        let mut projections = vec![
            BankedProjection {
                dtype,
                dims: (band_rows, cols),
                host_addresses: Vec::with_capacity(n),
            };
            bands
        ];
        for e in 0..n {
            for b in 0..bands {
                let at = e * per_expert + b * band;
                let held: std::sync::Arc<dyn HostBytes> = owner.clone();
                views[b].push(candle_core::quantized::host_blocks::qtensor_over(
                    held,
                    at,
                    dtype,
                    vec![band_rows, cols],
                )?);
                projections[b]
                    .host_addresses
                    .push(owner.device_address() + at as u64);
            }
        }
        Ok(Self {
            owner,
            views,
            projections,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::host_blocks::{is_host_view, qtensor_over};
    use candle_core::quantized::QMatMul;
    use candle_core::Module;

    /// Bytes this test owns, lent as `HostBytes` the way pinned memory is.
    #[derive(Debug)]
    struct Lent(std::cell::UnsafeCell<Vec<u8>>);
    // SAFETY: the test reads through the views only after filling the vector.
    unsafe impl Sync for Lent {}
    impl HostBytes for Lent {
        fn ptr(&self) -> *mut u8 {
            // SAFETY: never resized after construction.
            unsafe { (*self.0.get()).as_mut_ptr() }
        }
        fn len(&self) -> usize {
            // SAFETY: as above.
            unsafe { (*self.0.get()).len() }
        }
    }

    /// Both ways to memory the card reads in place give the card the bytes the
    /// loader wrote, and let go of it: the same memory is had again after.
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn the_card_reads_filled_memory_in_place_whichever_way_it_was_made() {
        use candle_core::cuda_backend::cudarc::driver::result;
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let Ok(card) = Device::new_cuda(0) else {
            return;
        };
        let len = (3 << 20) + 4099;
        let wrote: Vec<u8> = (0..len).map(|i| (i * 31 + i / 4096) as u8).collect();
        let fill = |to: &mut [u8]| {
            to.copy_from_slice(&wrote);
            Ok(())
        };
        for round in 0..3 {
            let map = memmap2::MmapMut::map_anon(len).unwrap();
            let (ours, _) = PinnedHost::filled_here(&card, len, map, fill).unwrap();
            // Windows' driver may refuse; on Linux ours is what the loader uses.
            assert!(ours.ours.is_some() || !cfg!(target_os = "linux"), "refused");
            let mut drivers = PinnedHost::from_the_driver(&card, len).unwrap();
            fill(drivers.bytes_mut()).unwrap();
            for block in [ours, drivers] {
                assert_eq!(block.len, len);
                let mut read = vec![0u8; len];
                // SAFETY: the address maps `len` bytes for this card.
                unsafe { result::memcpy_dtoh_sync(&mut read, block.device_address()) }.unwrap();
                assert!(read == wrote, "round {round}");
            }
        }
        // A fill that fails leaves nothing behind and says why.
        let failed = PinnedHost::filled(&card, len, |_| candle_core::bail!("the file ended"));
        assert!(failed.unwrap_err().to_string().contains("the file ended"));
    }

    /// gpt-oss-20b's 13 or 14 slots; the 30B's 55, 47 and 16 of 128; a bank of
    /// every expert; and never none, whatever the file says.
    #[test]
    fn a_check_is_no_wider_than_the_slots_serve() {
        use super::words_the_slots_serve as words;
        assert_eq!([13, 14].map(|s| words(s, 32, 4, true)), [3, 3]);
        assert_eq!([55, 47, 16].map(|s| words(s, 128, 8, false)), [8, 7, 2]);
        assert_eq!(words(128, 128, 8, false), BANK_MOST_TOKENS);
        assert_eq!(words(2, 32, 4, true), 1);
        assert_eq!(words(3, 0, 0, false), BANK_MOST_TOKENS);
        assert_eq!(words(3, 4, 8, false), 1);
    }

    /// What a prompt leaves for its reply: the most picked, late words before
    /// early ones, never more than asked for, and nothing nobody picked.
    #[test]
    fn a_prompt_keeps_the_experts_its_last_words_used_most() {
        use super::experts_to_keep;
        // Forty words of (0, 1), then ten of (2, 3), then one of (4, 5).
        let mut ids = [0u32, 1].repeat(40);
        ids.extend([2, 3].repeat(10));
        ids.extend([4, 5]);
        assert_eq!(experts_to_keep(&ids, 2, 8, 3), [0, 1, 2]);
        assert_eq!(experts_to_keep(&ids, 2, 8, 8), [0, 1, 2, 3, 4, 5]);
        // Fifty words of another subject come first, whatever was before.
        ids.extend([6, 7].repeat(50));
        assert_eq!(experts_to_keep(&ids, 2, 8, 4), [6, 7, 0, 1]);
        assert!(experts_to_keep(&[], 2, 8, 4).is_empty());
        // A pick no expert has is left out, not a panic.
        assert_eq!(experts_to_keep(&[9, 1], 2, 8, 4), [1]);
    }

    /// A processor expert that VIEWS a shared block multiplies exactly as the
    /// same bytes copied into a tensor of its own (the arithmetic is one
    /// macro's for both), each view reads its own expert, and a view past the
    /// block is refused — so a banked layer's processor path is the old one.
    #[test]
    fn an_expert_viewing_a_shared_block_multiplies_as_its_own_copy_does() {
        let (rows, cols) = (8usize, 256usize);
        let dev = Device::Cpu;
        let make = |seed: f32| {
            let w: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32 * 0.37 + seed).sin()) * 0.5)
                .collect();
            QTensor::quantize(
                &Tensor::from_vec(w, (rows, cols), &dev).unwrap(),
                GgmlDType::Q4K,
            )
            .unwrap()
        };
        let (a, b) = (make(0.0), make(1.0));
        let (da, db) = (a.data().unwrap().to_vec(), b.data().unwrap().to_vec());
        let block: std::sync::Arc<dyn HostBytes> =
            std::sync::Arc::new(Lent(std::cell::UnsafeCell::new([da.clone(), db].concat())));
        let va = qtensor_over(block.clone(), 0, GgmlDType::Q4K, vec![rows, cols]).unwrap();
        let vb = qtensor_over(block.clone(), da.len(), GgmlDType::Q4K, vec![rows, cols]).unwrap();
        assert!(is_host_view(&va) && is_host_view(&vb) && !is_host_view(&a));
        let x = Tensor::from_vec(
            (0..3 * cols)
                .map(|i| (i as f32 * 0.11).cos())
                .collect::<Vec<_>>(),
            (3, cols),
            &dev,
        )
        .unwrap();
        for (own, viewed) in [(a, va), (b, vb)] {
            let want = QMatMul::from_qtensor(own).unwrap().forward(&x).unwrap();
            let got = QMatMul::from_qtensor(viewed).unwrap().forward(&x).unwrap();
            assert_eq!(
                want.to_vec2::<f32>().unwrap(),
                got.to_vec2::<f32>().unwrap()
            );
        }
        assert!(qtensor_over(block, da.len() + 1, GgmlDType::Q4K, vec![rows, cols]).is_err());
    }
}
