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

/// System memory the card reads in place: `cuMemHostAlloc` with
/// `CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP`, freed on drop.
#[derive(Debug)]
pub(crate) struct PinnedHost {
    ptr: *mut u8,
    len: usize,
    /// The address a kernel reads it at (`cuMemHostGetDevicePointer`).
    device_address: u64,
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

impl PinnedHost {
    /// `len` bytes of pinned memory mapped for `card`.
    #[cfg(feature = "candle-cuda")]
    pub(crate) fn new(card: &Device, len: usize) -> Result<Self> {
        use candle_core::cuda_backend::cudarc::driver::{result, sys};
        use candle_core::cuda_backend::WrapErr;
        let dev = card.as_cuda_device()?;
        dev.cuda_stream().context().bind_to_thread().w()?;
        const PORTABLE: u32 = 0x01;
        const DEVICEMAP: u32 = 0x02;
        // SAFETY: a fresh allocation of `len` bytes; nothing reads it before
        // the loader has filled it.
        let ptr = unsafe { result::malloc_host(len.max(1), PORTABLE | DEVICEMAP) }.w()? as *mut u8;
        let mut device_address: sys::CUdeviceptr = 0;
        // SAFETY: `ptr` came from `cuMemHostAlloc` with DEVICEMAP just above.
        let mapped = unsafe {
            sys::cuMemHostGetDevicePointer_v2(&mut device_address, ptr as *mut _, 0).result()
        };
        if let Err(e) = mapped {
            // SAFETY: `ptr` came from `malloc_host` and is not used again.
            let _ = unsafe { result::free_host(ptr as *mut _) };
            return Err(e).w();
        }
        Ok(Self {
            ptr,
            len,
            device_address,
            card: card.clone(),
        })
    }

    #[cfg(not(feature = "candle-cuda"))]
    pub(crate) fn new(_card: &Device, _len: usize) -> Result<Self> {
        candle_core::bail!("pinned host memory needs a card build")
    }

    /// Bytes `0..len` as a slice to fill (the loader reads the file into it).
    pub(crate) fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: the allocation is `len` bytes and `&mut self` is unique.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    pub(crate) fn device_address(&self) -> u64 {
        self.device_address
    }
}

impl Drop for PinnedHost {
    /// Freed on whichever thread drops the model — an unload's or a superseding
    /// range's, not the loader's — so the card's context is bound first, or
    /// `cuMemFreeHost` fails on a thread without one and the memory stays
    /// pinned while the daemon releases its charge (release review of #366
    /// (5), 2026-12-11); and the card's stream is drained first, so a kernel
    /// still queued from a forward that failed mid-way never reads freed
    /// memory (cudarc's own `PinnedHostSlice` synchronizes before its free).
    fn drop(&mut self) {
        #[cfg(feature = "candle-cuda")]
        {
            use candle_core::cuda_backend::cudarc::driver::result;
            if let Ok(dev) = self.card.as_cuda_device() {
                let stream = dev.cuda_stream();
                if let Err(e) = stream.context().bind_to_thread() {
                    tracing::error!(error = %e, "expert bank: the card's context could not be bound to free its pinned memory");
                }
                if let Err(e) = stream.synchronize() {
                    tracing::error!(error = %e, "expert bank: the card's stream could not be drained before its pinned memory is freed");
                }
            }
            // SAFETY: `ptr` came from `malloc_host`; every view holds an `Arc`
            // to this value, so none is left.
            if let Err(e) = unsafe { result::free_host(self.ptr as *mut _) } {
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
/// 41.7 s. The next attempt at the load's pinning starts from that.
#[derive(Debug)]
pub(crate) struct BankPinning {
    card: Device,
    stacks: std::sync::atomic::AtomicU64,
    bytes: std::sync::atomic::AtomicU64,
    ms: std::sync::atomic::AtomicU64,
}

impl BankPinning {
    pub(crate) fn new(card: &Device) -> Self {
        Self {
            card: card.clone(),
            stacks: std::sync::atomic::AtomicU64::new(0),
            bytes: std::sync::atomic::AtomicU64::new(0),
            ms: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// `len` bytes pinned for the load's card, timed.
    pub(crate) fn pin(&self, len: usize) -> Result<PinnedHost> {
        use std::sync::atomic::Ordering::Relaxed;
        let began = std::time::Instant::now();
        let block = PinnedHost::new(&self.card, len);
        self.ms
            .fetch_add(began.elapsed().as_millis() as u64, Relaxed);
        self.stacks.fetch_add(1, Relaxed);
        self.bytes.fetch_add(len as u64, Relaxed);
        block
    }
}

impl Drop for BankPinning {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        tracing::info!(
            stacks = self.stacks.load(Relaxed),
            mb = self.bytes.load(Relaxed) >> 20,
            pinning_ms = self.ms.load(Relaxed),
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
    device: Device,
    /// Keeps the pinned host blocks alive as long as the bank reads them.
    _hosts: Vec<std::sync::Arc<dyn HostBytes>>,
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
        }
    }

    /// Of a step's picks, the share a slot held, in percent (`None` before
    /// any).
    pub(crate) fn found_pct(self) -> Option<f64> {
        let picks = self.found + self.copied + self.read_in_place;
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
        let counts = on_card_i64(vec![0; 5])?;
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
        ]);
        Ok(Self {
            n_experts,
            n_slots,
            projections: [0, 1, 2].map(|p| (projections[p].dtype, projections[p].dims)),
            _held: held,
            raw,
            most_ids,
            counts,
            device: card.clone(),
            _hosts: hosts,
        })
    }

    pub(crate) fn n_slots(&self) -> usize {
        self.n_slots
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
        use candle_core::cuda_backend::kernels::ffi;
        let n_ids = ids.elem_count();
        let most = self.most_ids;
        if n_ids > most {
            candle_core::bail!("{n_ids} picks for an expert bank made for {most}")
        }
        let ids_at = card_address(ids)?;
        let stream = self.device.as_cuda_device()?.cuda_stream().cu_stream() as i64;
        let r = self.raw;
        // SAFETY: every address is a live card buffer of this bank (or `ids`,
        // alive for the call) on the device's one stream, sized as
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
                r.fetch as *mut i32,
                r.nfetch as *mut i32,
                r.counts as *mut u64,
                FILL_BLOCKS,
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
    /// entry. The bank is left as it is: a prompt's picks are many and once.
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
        Ok(BankCounts {
            found: counts[0] as u64,
            copied: counts[1] as u64,
            read_in_place: counts[2] as u64,
            prompt_from_slots: counts[3] as u64,
            prompt_from_host: counts[4] as u64,
        })
    }
}

/// The card address of a contiguous tensor's first element.
#[cfg(feature = "candle-cuda")]
fn card_address(t: &Tensor) -> Result<u64> {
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
    /// each) whose bytes `fill` writes into the pinned block `pinned` hands
    /// out for the stack's size — the loader reads the file straight into it.
    pub(crate) fn read(
        dtype: GgmlDType,
        (n, rows, cols): (usize, usize, usize),
        bands: usize,
        pinned: impl FnOnce(usize) -> Result<PinnedHost>,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<Self> {
        let per_expert = rows * cols / dtype.block_size() * dtype.type_size();
        let Some(total) = per_expert.checked_mul(n) else {
            candle_core::bail!("{n} experts of {per_expert} bytes overflow")
        };
        if bands == 0 || rows % bands != 0 {
            candle_core::bail!("{rows} rows do not split into {bands} bands")
        }
        let mut owner = pinned(total)?;
        if owner.len != total {
            candle_core::bail!("a pinned block of {} bytes for {total}", owner.len)
        }
        fill(owner.bytes_mut())?;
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
