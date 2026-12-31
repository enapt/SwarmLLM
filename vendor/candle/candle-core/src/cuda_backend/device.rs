use crate::backend::{BackendDevice, BackendStorage};
use crate::{CpuStorage, CpuStorageRef, DType, Layout, Result, Shape};
pub use candle_kernels as kernels;
pub use cudarc;
use cudarc::driver::CudaFunction;
use float8::F8E4M3;
use half::{bf16, f16};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

use super::{CudaError, CudaStorage, CudaStorageSlice, WrapErr};

/// Unique identifier for cuda devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceId(usize);

impl DeviceId {
    fn new() -> Self {
        // https://users.rust-lang.org/t/idiomatic-rust-way-to-generate-unique-id/33805
        use std::sync::atomic;
        static COUNTER: atomic::AtomicUsize = atomic::AtomicUsize::new(1);
        Self(COUNTER.fetch_add(1, atomic::Ordering::Relaxed))
    }
}

/// SwarmLLM patch: per-kernel-name launch counts, for answering which kernels
/// a decoded token actually spends its submissions on.
///
/// A token was measured at ~625 `cuLaunchKernel` calls on a 22-layer model —
/// 28 per layer, against roughly ten logical operations — and nsys on WSL2
/// gives no GPU-side kernel table, so the composition has to come from the
/// code. Counting in [`CudaDevice::get_or_load_func`] works because that is
/// the only path a candle kernel launch takes.
///
/// ⚠ **Does NOT see cuBLAS's own kernels** (`cudaLaunchKernel_v7000`, ~45 per
/// token), which are launched inside cuBLAS rather than through candle. Read
/// the total from `examples/decode_submissions.sh` and this for the breakdown.
///
/// Off unless `SWARMLLM_COUNT_KERNELS=1`, and then it takes a mutex per launch
/// — fine for a diagnostic run, not for a benchmark. **Never measure
/// throughput with this on.**
fn kernel_counts() -> &'static std::sync::Mutex<HashMap<String, u64>> {
    static C: std::sync::OnceLock<std::sync::Mutex<HashMap<String, u64>>> =
        std::sync::OnceLock::new();
    C.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

/// SwarmLLM patch: the single answer to "is kernel counting on".
///
/// Public because the consumer that PRINTS the counts is in another crate and
/// must gate on the same answer — `inference::split::executor` only reaches its
/// reporting block when something asks for it, and before this was exported
/// that something could only be `SWARMLLM_PROFILE=1`. Setting the counting flag
/// and seeing nothing is the exact trap the comment on `forward_start` already
/// warns about for the profiler; two readers of one env var would be the other
/// way to get it wrong.
pub fn counting_kernels() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_COUNT_KERNELS").as_deref() == Ok("1"))
}

#[inline]
fn count_kernel_launch(fn_name: &str) {
    if !counting_kernels() {
        return;
    }
    if let Ok(mut m) = kernel_counts().lock() {
        *m.entry(fn_name.to_string()).or_insert(0) += 1;
    }
}

/// Drain the per-kernel launch counts, highest first. Empty unless
/// `SWARMLLM_COUNT_KERNELS=1`.
pub fn take_kernel_launch_counts() -> Vec<(String, u64)> {
    let mut v: Vec<(String, u64)> = match kernel_counts().lock() {
        Ok(mut m) => m.drain().collect(),
        Err(_) => return Vec::new(),
    };
    v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    v
}

/// SwarmLLM patch: host→device copies, counted by the SOURCE LINE that asked
/// for them, under the same `SWARMLLM_COUNT_KERNELS=1` switch.
///
/// A decoded token was measured at ~30 `cuMemcpyHtoDAsync_v2` calls, FIXED per
/// token rather than per layer (30.3 on a 22-layer model, 31.8 on a 28-layer
/// one), and nsys on WSL2 cannot say whose they are: CPU sampling is
/// unavailable there, so `--cudabacktrace` has nothing to unwind with, and the
/// release binary is stripped. Each one is also an allocation and a free, so a
/// copy is three submissions on a path that is bound by submission COUNT.
///
/// Every host→device copy in candle goes through [`CudaDevice::clone_htod`] or
/// [`CudaDevice::memcpy_htod`] — nothing in this tree calls the cudarc stream
/// directly — so counting there is complete. Both are `#[track_caller]`, and so
/// is the chain above them that moves host data onto a device
/// (`Tensor::{new, from_vec, from_slice, to_device}` → `Device::storage*` →
/// `storage_from_*`), so the location recorded is the line in OUR code that
/// built the tensor, not a line inside candle. A copy candle makes for its own
/// reasons (a reduction's dims and strides, a strided op's layout) reports the
/// candle line of that op, which names the op.
fn htod_counts() -> &'static std::sync::Mutex<HashMap<String, u64>> {
    static C: std::sync::OnceLock<std::sync::Mutex<HashMap<String, u64>>> =
        std::sync::OnceLock::new();
    C.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

/// SwarmLLM patch: every host→device copy this process has made, counted
/// ALWAYS — one relaxed add, unlike the per-line table above, which runs only
/// under `SWARMLLM_COUNT_KERNELS=1`.
///
/// A CUDA graph capture reads it before and after. CUDA accepts a copy from
/// pageable host memory inside a capture without an error and replays it from
/// that host ADDRESS at every launch — measured: a value changed after the
/// capture is the one that arrives (`examples/cuda_graph_capture_rules.cu`).
/// Candle's copies come from temporaries freed before the launch, so a capture
/// that made one would feed the card freed memory, silently. Complete for the
/// same reason the table is: every copy comes through the two functions below.
static HTOD_COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`HTOD_COPIES`].
pub fn htod_copies_so_far() -> u64 {
    HTOD_COPIES.load(std::sync::atomic::Ordering::Relaxed)
}

#[inline]
fn count_htod_copy(at: &'static std::panic::Location<'static>) {
    HTOD_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if !counting_kernels() {
        return;
    }
    if let Ok(mut m) = htod_counts().lock() {
        *m.entry(format!("{}:{}", at.file(), at.line())).or_insert(0) += 1;
    }
}

/// Drain the host→device copy counts by source line, highest first. Empty
/// unless `SWARMLLM_COUNT_KERNELS=1`.
pub fn take_htod_copy_counts() -> Vec<(String, u64)> {
    let mut v: Vec<(String, u64)> = match htod_counts().lock() {
        Ok(mut m) => m.drain().collect(),
        Err(_) => return Vec::new(),
    };
    v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    v
}

/// SwarmLLM patch: `SWARMLLM_CUDA_EVENT_TRACKING=1` keeps cudarc's
/// per-allocation read/write events on the default-stream device.
///
/// Off by default because that device only ever uses the default stream, so the
/// events synchronise nothing — see the argument in `BackendDevice::new`. Read
/// once and cached; it sits on the device-construction path, but the answer
/// must not change between two devices in one process.
fn cuda_event_tracking_requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_CUDA_EVENT_TRACKING").as_deref() == Ok("1"))
}

/// SwarmLLM patch: every `CudaDevice` gets its own explicitly created stream
/// instead of the legacy null stream — ON by default since 2026-09-30;
/// `SWARMLLM_CUDA_OWN_STREAM=0` goes back to the legacy stream.
///
/// CUDA refuses to capture a graph on the legacy stream, so this is the
/// precondition for CUDA-graph decode (`inference::cuda_graph`, +9-75% decode).
///
/// ⛔ **History: turning it on shipped BROKEN in v0.3.199-alpha** — every model
/// emitted garbage in a full `--features cuda` build (`给给给…` on tinyllama),
/// cleared under `--features candle-cuda`, which has no flash-attn and no llama
/// backend (gotcha #677: that binary is "NOT a drop-in for the release node").
/// **A change whose blast radius is every CUDA kernel in the process cannot be
/// cleared by the cheap gate.** The cause, found 2026-09-23 (#685): the
/// vendored flash-attn kernel launched on stream 0, which a
/// `CU_STREAM_NON_BLOCKING` stream does not synchronise with; it now takes the
/// device's stream. Re-verified on `--features cuda` generations before the
/// flip (2026-09-29/30): byte-identical replies on five models, a 7B split
/// across two card nodes, `failover_mid`, split speculation with its drafter.
///
/// Read once and cached; it sits on the device-construction path, and the
/// answer must not change between two devices in one process.
fn own_cuda_stream_requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_CUDA_OWN_STREAM").as_deref() != Ok("0"))
}

/// SwarmLLM patch: `SWARMLLM_ZERO_QMATMUL_BUFFERS=1` puts the zero-fill back
/// on the buffers [`CudaDevice::alloc_fully_overwritten`] hands out.
///
/// Read once and cached: this sits inside the per-op allocation path, which a
/// decoded token walks ~700 times, so a `getenv` per call would be its own
/// measurable cost.
/// SwarmLLM patch (#367 (d)): allocations the driver refused and the device
/// asked again after its pool gave back idle memory — `[still refused,
/// granted]` (`CudaDevice::ask_again_after_a_refusal`).
static ASKED_AGAIN: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// SwarmLLM patch (#367 (d)): `SWARMLLM_CUDA_ASK_AGAIN=0` lets a refused
/// allocation stand, as before the patch — the A/B of
/// `CudaDevice::ask_again_after_a_refusal`.
fn asks_again_after_a_refusal() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_CUDA_ASK_AGAIN").as_deref() != Ok("0"))
}

/// SwarmLLM patch: how many refused allocations this process asked again,
/// and how many of those the second ask was granted.
pub fn allocations_asked_again() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let refused = ASKED_AGAIN[0].load(Relaxed);
    let granted = ASKED_AGAIN[1].load(Relaxed);
    (refused + granted, granted)
}

/// SwarmLLM patch (#367 (d), 2026-12-16): forward buffers the card refused
/// after the ask again, asked of the long-lived pool's idle space —
/// `[refused there, granted]` ([`CudaDevice::borrow_idle_long_lived`]).
static BORROWED: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// SwarmLLM patch (#367 (d)): `SWARMLLM_CUDA_BORROW_IDLE=0` leaves a forward
/// buffer the second ask refused refused, as before — the A/B of
/// [`CudaDevice::borrow_idle_long_lived`].
fn borrows_idle_long_lived() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_CUDA_BORROW_IDLE").as_deref() != Ok("0"))
}

/// SwarmLLM patch: `SWARMLLM_FAULT_CARD_OOM_AGAIN=1` — an ask
/// `SWARMLLM_FAULT_CARD_OOM` refused is refused again after the pool gives
/// back its idle memory, as the field's were; a test switch, never set by a
/// running node.
fn refuses_a_fault_again() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_FAULT_CARD_OOM_AGAIN").as_deref() == Ok("1"))
}

/// SwarmLLM patch: how many forward buffers this process asked of the
/// long-lived pool's idle space after the card refused them twice, and how
/// many it granted.
pub fn allocations_borrowed_from_idle() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let refused = BORROWED[0].load(Relaxed);
    let granted = BORROWED[1].load(Relaxed);
    (refused + granted, granted)
}

/// SwarmLLM patch (FUTURE_WORK #434): the allocations of the device's own
/// buffers the card refused for good — `[the last one's bytes, how many]` —
/// after the pool gave back its idle memory and the second ask was refused
/// too, or where no second ask could be made
/// (`CudaDevice::ask_again_after_a_refusal`). A refusal's report names the
/// request, as PyTorch's out-of-memory message names the size it "Tried to
/// allocate" beside the allocator's state: a forward's 12 MB product reads
/// apart from a whole weight's 356 MB f16 copy. Never a decision.
static REFUSED_FOR_GOOD: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// SwarmLLM patch (FUTURE_WORK #434): the bytes of the last allocation this
/// process's card refused for good, and how many it has refused so —
/// `(0, 0)` before the first ([`REFUSED_FOR_GOOD`]).
pub fn allocations_refused_for_good() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (REFUSED_FOR_GOOD[0].load(Relaxed), REFUSED_FOR_GOOD[1].load(Relaxed))
}

fn zero_fully_overwritten_buffers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SWARMLLM_ZERO_QMATMUL_BUFFERS").as_deref() == Ok("1")
    })
}

struct CudaRng(cudarc::curand::CudaRng);
unsafe impl Send for CudaRng {}

/// SwarmLLM patch: the kernels loaded so far, by name, each out of a module of
/// its own (`ptx_parts`: the driver compiles every kernel of the module it is
/// given, up to 20 s before a computer's first reply), and where the others
/// lie in the module's text.
#[derive(Default)]
struct LoadedKernels {
    funcs: HashMap<String, CudaFunction>,
    parts: std::sync::OnceLock<Option<super::ptx_parts::Parts>>,
    /// The module as it came, where a kernel could not be had alone.
    whole: Option<Arc<cudarc::driver::CudaModule>>,
}

impl LoadedKernels {
    fn load(
        &mut self,
        context: &Arc<cudarc::driver::CudaContext>,
        fn_name: &str,
        ptx: &str,
    ) -> Result<CudaFunction> {
        // Another thread may have loaded it while this one waited.
        if let Some(func) = self.funcs.get(fn_name) {
            return Ok(func.clone());
        }
        let parts = self.parts.get_or_init(|| {
            (!whole_modules())
                .then(|| super::ptx_parts::Parts::read(ptx))
                .flatten()
        });
        // The whole module once it is here: its compile is paid.
        let alone = parts
            .as_ref()
            .filter(|_| self.whole.is_none())
            .and_then(|p| p.alone(ptx, fn_name));
        let alone = alone.and_then(|alone| match context.load_module(alone.into()) {
            Ok(module) => Some(module),
            Err(e) => {
                eprintln!(
                    "the graphics driver refused the kernel {fn_name} by itself ({e:?}); \
                     compiling its whole module, which takes seconds"
                );
                None
            }
        });
        let func = match alone {
            Some(module) => module.load_function(fn_name).w()?,
            None => {
                let whole = match &self.whole {
                    Some(whole) => whole.clone(),
                    None => context.load_module(ptx.into()).w()?,
                };
                self.whole = Some(whole.clone());
                whole.load_function(fn_name).w()?
            }
        };
        self.funcs.insert(fn_name.to_string(), func.clone());
        Ok(func)
    }
}

/// `SWARMLLM_CARD_KERNELS=whole` loads each module as it came, for comparing.
fn whole_modules() -> bool {
    std::env::var("SWARMLLM_CARD_KERNELS").as_deref() == Ok("whole")
}

#[derive(Default)]
pub struct ModuleStore {
    mdls: [LoadedKernels; kernels::ALL_IDS.len()],
}

#[derive(Clone)]
pub struct CudaDevice {
    id: DeviceId,
    context: Arc<cudarc::driver::CudaContext>,
    modules: Arc<std::sync::RwLock<ModuleStore>>,
    custom_modules: Arc<std::sync::RwLock<HashMap<String, LoadedKernels>>>,
    stream: Arc<cudarc::driver::CudaStream>,
    pub(crate) blas: Arc<cudarc::cublas::CudaBlas>,
    curand: Arc<Mutex<CudaRng>>,
    seed_value: Arc<RwLock<u64>>,
    /// SwarmLLM patch: see [`CudaDevice::layout_params`].
    layout_params: Arc<Mutex<HashMap<Vec<usize>, Arc<cudarc::driver::CudaSlice<usize>>>>>,
    /// SwarmLLM patch: see [`CudaDevice::clone_htod_beside`]. Made on first
    /// use; `None` when it could not be.
    copy_side: Arc<std::sync::OnceLock<Option<CopySide>>>,
    /// SwarmLLM patch (#367 (d)): the second memory pool, see
    /// [`CudaDevice::give_long_lived_pool`] — one per card for the process,
    /// shared with every other device made on it. Empty until given.
    long_lived: Arc<std::sync::OnceLock<Arc<LongLivedPool>>>,
}

/// SwarmLLM patch (#367 (d)): the long-lived pool of each card this process
/// has given one, by ordinal — so every `CudaDevice` made on a card shares
/// one, as they share the card's default pool.
static LONG_LIVED_POOLS: Mutex<Vec<(usize, Arc<LongLivedPool>)>> = Mutex::new(Vec::new());

/// SwarmLLM patch (#367 (d)): the memory pool a device's long-lived buffers
/// come from inside [`crate::long_lived::allocating_long_lived`].
struct LongLivedPool {
    pool: cudarc::driver::sys::CUmemoryPool,
    context: Arc<cudarc::driver::CudaContext>,
}

// SAFETY: a pool handle is a driver object any thread bound to its context may
// use; nothing here is thread-affine.
unsafe impl Send for LongLivedPool {}
unsafe impl Sync for LongLivedPool {}

impl Drop for LongLivedPool {
    fn drop(&mut self) {
        if self.context.bind_to_thread().is_ok() {
            // SAFETY: made by `cuMemPoolCreate`, destroyed once, here.
            let _ = unsafe { cudarc::driver::result::mem_pool::destroy(self.pool) };
        }
    }
}

const _: () = assert!(std::mem::size_of::<cudarc::driver::sys::CUmemLocation>() >= 8);

/// SwarmLLM patch: the stream copies beside the device's run on, and the ring
/// they land in — see [`CudaDevice::clone_htod_beside`].
struct CopySide {
    stream: Arc<cudarc::driver::CudaStream>,
    ring: Mutex<CopyRing>,
}

/// SwarmLLM patch: card memory that copies beside the device's stream land in,
/// each region reused once the device's stream has read what was copied there
/// — see [`CudaDevice::clone_htod_beside`].
#[derive(Default)]
struct CopyRing {
    /// [`COPY_RING_BYTES`] of the device's pool, made at the first copy (and
    /// the first after [`CudaDevice::trim_copies`]).
    buf: Option<cudarc::driver::CudaSlice<u8>>,
    /// Where the next region starts.
    head: usize,
    /// Regions copied into whose read the copy stream has not yet waited for,
    /// oldest first: `(start, end, read)`, `read` recorded on the device's
    /// stream once it has read the region.
    in_flight: std::collections::VecDeque<(usize, usize, cudarc::driver::CudaEvent)>,
}

/// SwarmLLM patch: the copy ring's size — about a layer and a half of a 14B
/// model's processor-held weights (its largest, ~58 MB). A copy of more than
/// half of it goes on the device's own stream instead.
const COPY_RING_BYTES: usize = 256 << 20;
/// SwarmLLM patch: a copy ring region starts on this boundary.
const COPY_RING_ALIGN: usize = 256;

impl CopyRing {
    /// Where a copy of `bytes` goes, `(start, end)`, and the read the copy
    /// stream must wait for before writing there: the newest of the regions it
    /// overwrites (the device's stream reads them in order, so the newest read
    /// done means all are). Regions are laid out in the order they are taken,
    /// wrapping to the start when the rest of the ring is too short, so the
    /// regions a copy overwrites are always the oldest in flight.
    fn place(&mut self, bytes: usize) -> (usize, usize, Option<cudarc::driver::CudaEvent>) {
        let need = bytes.div_ceil(COPY_RING_ALIGN) * COPY_RING_ALIGN;
        let mut start = self.head;
        let mut wait = None;
        if start + need > COPY_RING_BYTES {
            // The tail left behind holds the oldest regions; they go first.
            while self.in_flight.front().is_some_and(|r| r.0 >= start) {
                wait = self.in_flight.pop_front().map(|r| r.2);
            }
            start = 0;
        }
        let end = start + need;
        while self
            .in_flight
            .front()
            .is_some_and(|r| r.0 < end && start < r.1)
        {
            wait = self.in_flight.pop_front().map(|r| r.2);
        }
        self.head = end;
        (start, end, wait)
    }
}

/// SwarmLLM patch: `src` into the front of `buf` on `stream`, the
/// `zeroed_tail` elements after it zeroed — [`CudaDevice::clone_htod_beside`].
fn fill<T: cudarc::driver::DeviceRepr>(
    stream: &Arc<cudarc::driver::CudaStream>,
    buf: &mut cudarc::driver::CudaSlice<T>,
    src: &[T],
    zeroed_tail: usize,
) -> Result<()> {
    use cudarc::driver::{result, DevicePtr};
    if zeroed_tail > 0 {
        let at = std::mem::size_of_val(src);
        let (ptr, _record) = buf.device_ptr(stream);
        // SAFETY: `[at, at + tail bytes)` lies inside `buf`.
        unsafe {
            result::memset_d8_async(
                ptr + at as u64,
                0,
                zeroed_tail * std::mem::size_of::<T>(),
                stream.cu_stream(),
            )
        }
        .w()?;
    }
    stream
        .memcpy_htod(src, &mut buf.slice_mut(..src.len()))
        .w()?;
    Ok(())
}

/// SwarmLLM patch: how many distinct layouts a device keeps — a decode step
/// and a speculative check use a few dozen; the cap only bounds a pathological
/// run of shapes.
const LAYOUT_PARAMS_CAP: usize = 4096;

impl std::fmt::Debug for CudaDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CudaDevice({:?})", self.id)
    }
}

impl CudaDevice {
    /// SwarmLLM patch: the device's copy of a strided layout (dims then
    /// strides) a kernel reads — uploaded once per distinct layout, then the
    /// same read-only buffer every time.
    ///
    /// A strided op uploaded its layout on EVERY call: 155 host→device copies
    /// in one three-position speculative check on a 7B segment (the transposes
    /// the flash path makes, the bias adds a Qwen layer broadcasts). A copy
    /// inside a CUDA graph capture is replayed from a freed host address
    /// (`HTOD_COPIES`), so those checks could never be captured. The layouts
    /// repeat exactly from token to token, so after the first, uncaptured
    /// pass each one is a hit.
    ///
    /// ⚠ **Never cached while the stream is capturing**: a buffer allocated
    /// there is graph memory, gone once the capture is thrown away — a cached
    /// one would be a dangling pointer. Such a miss still uploads (and is
    /// counted, which makes the capture refuse itself); the ordinary rerun
    /// fills the cache.
    #[track_caller]
    pub fn layout_params(&self, values: &[usize]) -> Result<Arc<cudarc::driver::CudaSlice<usize>>> {
        if let Ok(map) = self.layout_params.lock() {
            if let Some(hit) = map.get(values) {
                return Ok(hit.clone());
            }
        }
        let capturing = !matches!(
            self.stream.capture_status(),
            Ok(cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
        );
        // A cached layout lives as long as the device and is uploaded in the
        // middle of a forward: from the second pool (#367 (d)), never in a
        // chunk between the forward's temporaries, which it would pin.
        let uploaded = Arc::new({
            let _long_lived = (!capturing).then(crate::long_lived::enter);
            self.clone_htod(values)?
        });
        if !capturing {
            if let Ok(mut map) = self.layout_params.lock() {
                if map.len() < LAYOUT_PARAMS_CAP {
                    map.insert(values.to_vec(), uploaded.clone());
                }
            }
        }
        Ok(uploaded)
    }

    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn alloc<T: cudarc::driver::DeviceRepr>(
        &self,
        len: usize,
    ) -> Result<cudarc::driver::CudaSlice<T>> {
        if let Some(slice) = self.alloc_long_lived::<T>(len)? {
            return Ok(slice);
        }
        self.ask_again_after_a_refusal(
            len * std::mem::size_of::<T>(),
            || unsafe { self.stream.alloc::<T>(len) },
            || self.borrow_idle_long_lived::<T>(len),
        )
        .w()
    }

    /// SwarmLLM patch (#367 (d)): give this device a SECOND memory pool, which
    /// every buffer allocated inside [`crate::long_lived::allocating_long_lived`]
    /// comes from. `Ok(true)` when this call made the pool.
    ///
    /// **One pool per card for the whole process.** A worker makes a
    /// `CudaDevice` per range it loads and per reading a load takes
    /// (SwarmLLM's `loader::load_device`, gotcha #1118), each with its own
    /// stream; the card's default pool, which their forwards share, is one
    /// for all of them. A pool per device left a worker holding two ranges
    /// with two cache pools — the idle trim, the packing and every room
    /// reading saw only the first — and made and destroyed a pool at every
    /// load-time reading (review, 2026-12-05). A device made on a card that
    /// already has one shares it (`Ok(false)`). Several streams using one
    /// pool is what the default pool already does, and the driver keeps it
    /// correct: memory freed on one stream is reused on another only after a
    /// dependency that already exists, a free that has completed, or one the
    /// driver inserts (the pool's `CU_MEMPOOL_ATTR_REUSE_*`, all on by
    /// default). Prior art: `cuda.h`'s `cuMemPoolSetAttribute` notes on those
    /// three; vLLM's `CuMemAllocator` keeps one pool per tag for the whole
    /// process, never per stream.
    pub fn give_long_lived_pool(&self, release_threshold: u64) -> Result<bool> {
        use cudarc::driver::{result, sys};
        if !self.context.has_async_alloc() || self.long_lived.get().is_some() {
            return Ok(false);
        }
        let mut pools = LONG_LIVED_POOLS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let card = self.context.ordinal();
        if let Some((_, shared)) = pools.iter().find(|(o, _)| *o == card) {
            let _ = self.long_lived.set(shared.clone());
            return Ok(false);
        }
        self.context.bind_to_thread().w()?;
        let ordinal = i32::try_from(self.context.ordinal())
            .map_err(|_| crate::Error::Msg("card ordinal past i32".into()))?;
        // SAFETY: an all-zero `CUmemPoolProps` is the documented starting
        // point; the device's id goes in the second word of its location.
        let props = unsafe {
            let mut props: sys::CUmemPoolProps = std::mem::zeroed();
            props.allocType = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
            props.handleTypes = sys::CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_NONE;
            props.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
            std::ptr::addr_of_mut!(props.location)
                .cast::<i32>()
                .add(1)
                .write(ordinal);
            props
        };
        // SAFETY: `props` is a valid, fully initialised description.
        let pool = unsafe { result::mem_pool::create(&props) }.w()?;
        let made = Arc::new(LongLivedPool {
            pool,
            context: self.context.clone(),
        });
        let mut threshold = release_threshold;
        // SAFETY: the release threshold is a `cuuint64_t`.
        unsafe {
            result::mem_pool::set_attribute(
                pool,
                sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                (&mut threshold as *mut u64).cast::<core::ffi::c_void>(),
            )
        }
        .w()?;
        pools.push((card, made.clone()));
        Ok(self.long_lived.set(made).is_ok())
    }

    /// SwarmLLM patch: the device's second pool, `None` until given one.
    pub fn long_lived_pool(&self) -> Option<cudarc::driver::sys::CUmemoryPool> {
        self.long_lived.get().map(|p| p.pool)
    }

    /// SwarmLLM patch: `len` elements from the second pool when this thread is
    /// inside [`crate::long_lived::allocating_long_lived`], the device has one
    /// and its stream is not being captured. `Ok(None)`: allocate as before.
    unsafe fn alloc_long_lived<T: cudarc::driver::DeviceRepr>(
        &self,
        len: usize,
    ) -> Result<Option<cudarc::driver::CudaSlice<T>>> {
        if len == 0 || !crate::long_lived::in_long_lived_scope() {
            return Ok(None);
        }
        let Some(pool) = self.long_lived_pool() else {
            return Ok(None);
        };
        if !matches!(
            self.stream.capture_status(),
            Ok(cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
        ) {
            return Ok(None);
        }
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| crate::Error::Msg(format!("{len} elements overflow a card buffer")))?;
        self.context.bind_to_thread().w()?;
        // A refusal is asked again after both pools give back what they hold
        // idle, as the device's own buffers are ([`Self::ask_again_after_a_refusal`]).
        let ptr = self
            .ask_again_after_a_refusal(
                bytes,
                || {
                    // SAFETY: a live pool of this device's context, bound above;
                    // the buffer is handed to a `CudaSlice` that frees it on the
                    // same stream.
                    unsafe {
                        cudarc::driver::result::mem_pool::alloc_async(
                            pool,
                            bytes,
                            self.stream.cu_stream(),
                        )
                    }
                },
                // Already the pool a borrow would take from.
                || None,
            )
            .w()?;
        Ok(Some(self.stream.upgrade_device_ptr::<T>(ptr, len)))
    }

    pub fn alloc_zeros<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<cudarc::driver::CudaSlice<T>> {
        // SAFETY: zeroed below before anything can read it.
        if let Some(mut slice) = unsafe { self.alloc_long_lived::<T>(len)? } {
            self.stream.memset_zeros(&mut slice).w()?;
            return Ok(slice);
        }
        self.ask_again_after_a_refusal(
            len * std::mem::size_of::<T>(),
            || self.stream.alloc_zeros::<T>(len),
            || {
                self.borrow_idle_long_lived::<T>(len).map(|got| {
                    got.and_then(|mut slice| {
                        self.stream.memset_zeros(&mut slice)?;
                        Ok(slice)
                    })
                })
            },
        )
        .w()
    }

    /// SwarmLLM patch (#367 (d), 2026-12-16): a FORWARD's buffer the card
    /// refused even after both pools gave back their idle memory, taken from
    /// the idle space the long-lived pool keeps among its live buffers — the
    /// last rung of [`Self::ask_again_after_a_refusal`]. That space is the
    /// gaps a load leaves among the weights: blocks beside live buffers no
    /// trim can hand back, and no forward could reach, for a forward
    /// allocates from the other pool. On a native RTX 3060 serving a 27B's
    /// layers 21-64 a 1.3 MB prompt-pass buffer was refused for good with
    /// 47 MB free on the card and 1,817 MB idle in its pools (2026-12-16), and
    /// the worker ended. A buffer taken here frees back into the pool it came
    /// from (`cuMemFreeAsync` returns memory to its own pool), so it strands
    /// nothing in the forwards' pool. `None` where there is nothing to ask:
    /// inside the long-lived scope (the pool already asked), no second pool, a
    /// capture under way, or switched off (`SWARMLLM_CUDA_BORROW_IDLE=0`).
    /// Prior art: glibc's `malloc` retries what one arena cannot give in
    /// another (`arena_get_retry`).
    fn borrow_idle_long_lived<T: cudarc::driver::DeviceRepr>(
        &self,
        len: usize,
    ) -> Option<std::result::Result<cudarc::driver::CudaSlice<T>, cudarc::driver::DriverError>>
    {
        if len == 0 || !borrows_idle_long_lived() || crate::long_lived::in_long_lived_scope() {
            return None;
        }
        let pool = self.long_lived_pool()?;
        if !matches!(
            self.stream.capture_status(),
            Ok(cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
        ) {
            return None;
        }
        let bytes = len.checked_mul(std::mem::size_of::<T>())?;
        if let Err(e) = self.context.bind_to_thread() {
            return Some(Err(e));
        }
        // SAFETY: a live pool of this device's context, bound above; the
        // buffer is handed to a `CudaSlice` that frees it on the same stream.
        let got = unsafe {
            cudarc::driver::result::mem_pool::alloc_async(pool, bytes, self.stream.cu_stream())
        };
        BORROWED[usize::from(got.is_ok())].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: `ptr` holds `bytes` = `len` elements of `T`, just allocated.
        Some(got.map(|ptr| unsafe { self.stream.upgrade_device_ptr::<T>(ptr, len) }))
    }

    /// SwarmLLM patch (FUTURE_WORK #367 (d)): an allocation the driver refuses
    /// for want of memory is asked once more, after the device's pool gives
    /// back what it holds idle — PyTorch's `cudaMallocAsync` backend
    /// (`c10/cuda/CUDAMallocAsyncAllocator.cpp`, `mallocAsync`): "Before
    /// declaring OOM, reclaim freed-but-cached pool backing and retry once",
    /// synchronizing first because `cuMemPoolTrimTo` releases only blocks
    /// whose frees have completed. The pool keeps freed memory (SwarmLLM sets
    /// its release threshold to the maximum), and pieces of it no request can
    /// use while they stay mapped; given back, the driver can map one block
    /// the request fits. A refusal with nothing idle to give back stands, as
    /// before. Never while the stream is captured (a synchronize would end
    /// the capture) or without the stream-ordered allocator. Every allocation
    /// of the device's own buffers goes through here; the counts are
    /// [`allocations_asked_again`]. `SWARMLLM_FAULT_CARD_OOM=<n>` refuses
    /// every n-th first ask (outside a capture), so the path can be run where
    /// the driver never refuses — under WSL2 an overflow is lent host memory;
    /// `SWARMLLM_FAULT_CARD_OOM_MIN_BYTES=<b>` counts only asks of at least
    /// `b` bytes, the sizes the field's refusals were (a forward's
    /// activations and caches — `attn`, `mlp`, a split's device transfer —
    /// never an 8-byte token upload the pool serves from a chunk it holds).
    /// PyTorch trims the device's DEFAULT pool; this trims its CURRENT one,
    /// the pool `cuMemAllocAsync` takes from (the same pool here: SwarmLLM
    /// sets no other), and the long-lived buffers' pool where the device has
    /// one (#367 (d)): the driver finds memory for either pool only in what
    /// both give back. A/B `SWARMLLM_CUDA_ASK_AGAIN=0`: a refusal stands.
    /// Refused again, a forward's buffer is asked of the long-lived pool's
    /// idle space (`borrow`, [`Self::borrow_idle_long_lived`]) before it is
    /// counted refused for good.
    fn ask_again_after_a_refusal<R>(
        &self,
        bytes: usize,
        mut ask: impl FnMut() -> std::result::Result<R, cudarc::driver::DriverError>,
        borrow: impl FnOnce() -> Option<std::result::Result<R, cudarc::driver::DriverError>>,
    ) -> std::result::Result<R, cudarc::driver::DriverError> {
        use cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY;
        let faulted = self.refused_for_a_fault(bytes);
        let first = if faulted {
            Err(cudarc::driver::DriverError(CUDA_ERROR_OUT_OF_MEMORY))
        } else {
            ask()
        };
        let out = match first {
            Err(e)
                if e.0 == CUDA_ERROR_OUT_OF_MEMORY
                    && asks_again_after_a_refusal()
                    && self.give_back_idle_memory() =>
            {
                // `SWARMLLM_FAULT_CARD_OOM_AGAIN=1`: a faulted ask is refused
                // again too, so the borrow below runs where the driver never
                // refuses.
                let again = if faulted && refuses_a_fault_again() {
                    Err(cudarc::driver::DriverError(CUDA_ERROR_OUT_OF_MEMORY))
                } else {
                    ask()
                };
                ASKED_AGAIN[usize::from(again.is_ok())]
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                again
            }
            other => other,
        };
        // Refused twice: a forward's buffer is asked of the idle space the
        // long-lived pool keeps ([`Self::borrow_idle_long_lived`]).
        let out = match out {
            Err(e) if e.0 == CUDA_ERROR_OUT_OF_MEMORY => match borrow() {
                Some(Ok(got)) => Ok(got),
                _ => Err(e),
            },
            other => other,
        };
        if matches!(&out, Err(e) if e.0 == CUDA_ERROR_OUT_OF_MEMORY) {
            use std::sync::atomic::Ordering::Relaxed;
            REFUSED_FOR_GOOD[0].store(bytes as u64, Relaxed);
            REFUSED_FOR_GOOD[1].fetch_add(1, Relaxed);
        }
        out
    }

    /// Synchronize the device's stream and trim its pool to what live buffers
    /// hold. `false` where it could not: no stream-ordered allocator, a
    /// capture under way, or a driver call failed.
    fn give_back_idle_memory(&self) -> bool {
        use cudarc::driver::{result, sys};
        let ctx = self.stream.context();
        if !ctx.has_async_alloc()
            || !matches!(
                self.stream.capture_status(),
                Ok(sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
            )
            || self.stream.synchronize().is_err()
            || ctx.bind_to_thread().is_err()
        {
            return false;
        }
        // SAFETY: `cu_device` comes from the live context the stream belongs
        // to; a trim releases only memory no live buffer holds.
        let forward = match unsafe { result::device::get_mem_pool(ctx.cu_device()) } {
            Ok(pool) => unsafe { result::mem_pool::trim_to(pool, 0) }.is_ok(),
            Err(_) => false,
        };
        // SwarmLLM patch (#367 (d)): a finished conversation's cache is idle
        // in the long-lived buffers' pool; given back too.
        let long_lived = match self.long_lived_pool() {
            // SAFETY: a live pool of this context; as above.
            Some(pool) => unsafe { result::mem_pool::trim_to(pool, 0) }.is_ok(),
            None => false,
        };
        forward || long_lived
    }

    /// `SWARMLLM_FAULT_CARD_OOM=<n>`: whether this first ask of `bytes` is
    /// refused as the driver would — every n-th outside a capture of at least
    /// `SWARMLLM_FAULT_CARD_OOM_MIN_BYTES` (0 if unset); never when unset.
    /// With `SWARMLLM_FAULT_CARD_OOM_AGAIN=1` (the borrow's switch) only a
    /// forward's ask is refused, never one inside the long-lived scope: a
    /// load's weights refused end the load on the processor before any
    /// forward runs (2026-12-16, the first rig of the borrow).
    fn refused_for_a_fault(&self, bytes: usize) -> bool {
        use std::sync::atomic::{AtomicU64, Ordering};
        static EVERY: std::sync::OnceLock<(u64, usize)> = std::sync::OnceLock::new();
        static ASKS: AtomicU64 = AtomicU64::new(0);
        let (every, min_bytes) = *EVERY.get_or_init(|| {
            let read = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse().ok());
            (
                read("SWARMLLM_FAULT_CARD_OOM").unwrap_or(0),
                read("SWARMLLM_FAULT_CARD_OOM_MIN_BYTES").map_or(0, |b: u64| b as usize),
            )
        });
        every > 0
            && bytes >= min_bytes
            && !(refuses_a_fault_again() && crate::long_lived::in_long_lived_scope())
            && matches!(
                self.stream.capture_status(),
                Ok(cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
            )
            && (ASKS.fetch_add(1, Ordering::Relaxed) + 1) % every == 0
    }

    /// SwarmLLM patch: allocate a buffer whose every element the NEXT kernel
    /// writes, skipping the zero-fill `alloc_zeros` would submit.
    ///
    /// `alloc_zeros` is `alloc` **plus** a `cuMemsetD8Async`, and that memset
    /// is a full GPU submission — on a virtualised driver it costs about as
    /// much as a kernel launch (~10-12 us measured on WSL2) to zero a buffer
    /// that is overwritten in its entirety microseconds later. Measured on a
    /// 22-layer model: **323 memsets per decoded token**, 14.7 per layer, i.e.
    /// two per quantized matmul, for 3.8 ms of a 23 ms token. Decode on this
    /// box is bound by how many submissions a token costs, not by bandwidth,
    /// so a submission removed is time removed.
    ///
    /// ⚠ **Every caller must have READ the kernel that fills the buffer** and
    /// confirmed it ASSIGNS (never accumulates into) every element it owns.
    /// A kernel that leaves gaps, or one changed later to `+=`, turns this
    /// into garbage in a reply rather than a visible failure.
    ///
    /// `SWARMLLM_ZERO_QMATMUL_BUFFERS=1` restores the zero-fill, so the change
    /// can be A/B'd inside ONE binary — which is how its effect was
    /// attributed, per `.claude/rules/diagnosis.md` § 4.
    ///
    /// → `docs/invariants/inference.md` § "A decode token is bound by GPU
    /// submission count, not bandwidth"
    pub fn alloc_fully_overwritten<
        T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits,
    >(
        &self,
        len: usize,
    ) -> Result<cudarc::driver::CudaSlice<T>> {
        if zero_fully_overwritten_buffers() {
            self.alloc_zeros::<T>(len)
        } else {
            unsafe { self.alloc::<T>(len) }
        }
    }

    // SwarmLLM patch: `#[track_caller]` + the count — see `count_htod_copy`.
    #[track_caller]
    pub fn memcpy_htod<
        T: cudarc::driver::DeviceRepr,
        Src: cudarc::driver::HostSlice<T> + ?Sized,
        Dst: cudarc::driver::DevicePtrMut<T>,
    >(
        &self,
        src: &Src,
        dst: &mut Dst,
    ) -> Result<()> {
        count_htod_copy(std::panic::Location::caller());
        self.stream.memcpy_htod(src, dst).w()
    }

    pub fn clone_dtoh<T: cudarc::driver::DeviceRepr, Src: cudarc::driver::DevicePtr<T>>(
        &self,
        src: &Src,
    ) -> Result<Vec<T>> {
        self.stream.clone_dtoh(src).w()
    }

    pub fn memcpy_dtod<
        T,
        Src: cudarc::driver::DevicePtr<T>,
        Dst: cudarc::driver::DevicePtrMut<T>,
    >(
        &self,
        src: &Src,
        dst: &mut Dst,
    ) -> Result<()> {
        self.stream.memcpy_dtod(src, dst).w()
    }

    pub fn memcpy_dtoh<
        T: cudarc::driver::DeviceRepr,
        Src: cudarc::driver::DevicePtr<T>,
        Dst: cudarc::driver::HostSlice<T>,
    >(
        &self,
        src: &Src,
        dst: &mut Dst,
    ) -> Result<()> {
        self.stream.memcpy_dtoh(src, dst).w()
    }

    // SwarmLLM patch: `#[track_caller]` + the count — see `count_htod_copy`.
    // Its buffer is taken through `Self::alloc`, so a refusal is asked again
    // as every other allocation of the device's is (#367 (d)); cudarc's own
    // `clone_htod` is that allocation and then this copy.
    #[track_caller]
    pub fn clone_htod<T: cudarc::driver::DeviceRepr, Src: cudarc::driver::HostSlice<T> + ?Sized>(
        &self,
        src: &Src,
    ) -> Result<cudarc::driver::CudaSlice<T>> {
        count_htod_copy(std::panic::Location::caller());
        let mut dst = unsafe { self.alloc::<T>(src.len()) }?;
        self.stream.memcpy_htod(src, &mut dst).w()?;
        Ok(dst)
    }

    /// SwarmLLM patch: [`Self::clone_htod`] on the device's COPY stream, so the
    /// copy runs while the device's stream computes (SwarmLLM FUTURE_WORK #138
    /// (1d)).
    ///
    /// A copy from pageable host memory on the device's own stream waits for
    /// every kernel queued there before the driver stages it, so a card/
    /// processor split's prompt alternated copying a processor-held weight and
    /// multiplying by it — 0.8-1.3 s of copies beside ~0.65 s of products in a
    /// 14B's 512-token forward, never overlapped. llama.cpp does not overlap
    /// them either (`ggml_backend_sched_compute_splits` copies a host weight
    /// synchronously); this does.
    ///
    /// ⚠ **The one exception to "one stream per device"** (see
    /// `BackendDevice::new`), and why it needs no per-allocation events: the
    /// copy stream touches only the copy ring ([`CopyRing`]), never a buffer
    /// candle holds. The copy lands in a ring region; the device's stream
    /// waits for it, takes a buffer from its own pool and copies the region
    /// into it card-to-card (~25 ms for a 14B forward's 4.6 GB, against ~0.8 s
    /// over the link), then records that it has read the region; the copy
    /// stream waits for that read before it writes the region again. The
    /// buffer handed back is the device stream's like any other, allocated and
    /// freed there.
    ///
    /// **Why a ring and a copy, not a buffer the copy stream allocates.** The
    /// pool reuses a free made on another stream only once a SYNCHRONIZE of
    /// that stream has observed it. Measured on this card under WSL2
    /// (SwarmLLM gotcha #836, `reuse.cu`), 48 copies of 16 MB freed on the
    /// device's stream after their product: from the device's pool, the
    /// device's own next allocations took every freed buffer (stream order)
    /// and the copies took fresh memory — 7.8 GB reserved of an 8 GB card for
    /// a 14B split's 4.6 GB peak, and a forward at 2.6x once the driver backed
    /// the rest with host memory; from a pool of their own, 768 MB, every copy
    /// fresh, whether the copy stream waited (on the card) for the event after
    /// the free, the host did, or the pool was allowed to insert waits. Only a
    /// free on the ALLOCATING stream is reused in order — PyTorch's
    /// `cudaMallocAsync` backend frees there for this reason — and candle frees
    /// a buffer where its tensor drops, on the device's stream. The ring makes
    /// the copy stream's memory its own and fixed: 32 MB instead of 768 in the
    /// same bench, the copies still under the kernels.
    ///
    /// The host memory may be reused as soon as this returns: a copy from
    /// pageable memory returns once the driver has staged it, after the copy
    /// stream's earlier work — which is also what holds the host back when the
    /// ring is full. Falls back to the device's own stream while that stream
    /// captures a graph, on the legacy stream, for a copy of more than half the
    /// ring, and when the copy stream could not be made.
    #[track_caller]
    pub fn clone_htod_beside<T: cudarc::driver::DeviceRepr>(
        &self,
        src: &[T],
    ) -> Result<cudarc::driver::CudaSlice<T>> {
        count_htod_copy(std::panic::Location::caller());
        self.htod_beside(src, 0)
    }

    /// SwarmLLM patch: [`Self::clone_htod_beside`] for a quantized weight's
    /// bytes, followed by `zeroed_tail` zero bytes (its row padding).
    #[track_caller]
    pub fn clone_htod_padded_beside(
        &self,
        src: &[u8],
        zeroed_tail: usize,
    ) -> Result<cudarc::driver::CudaSlice<u8>> {
        count_htod_copy(std::panic::Location::caller());
        self.htod_beside(src, zeroed_tail)
    }

    fn htod_beside<T: cudarc::driver::DeviceRepr>(
        &self,
        src: &[T],
        zeroed_tail: usize,
    ) -> Result<cudarc::driver::CudaSlice<T>> {
        use cudarc::driver::{result, sys, DevicePtr};
        let len = src.len() + zeroed_tail;
        let bytes = std::mem::size_of_val(src);
        let capturing = !matches!(
            self.stream.capture_status(),
            Ok(sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
        );
        let side = match self.copy_side() {
            Some(side) if !capturing && bytes > 0 && bytes <= COPY_RING_BYTES / 2 => side,
            _ => {
                // SAFETY: every element is written by `fill` before anything
                // reads the buffer.
                let mut buf = unsafe { self.alloc::<T>(len) }?;
                fill(&self.stream, &mut buf, src, zeroed_tail)?;
                return Ok(buf);
            }
        };
        let on = &side.stream;
        let mut ring = side.ring.lock().unwrap_or_else(|p| p.into_inner());
        if ring.buf.is_none() {
            // SAFETY: the ring is only ever written by copies into it.
            ring.buf = Some(unsafe { self.alloc::<u8>(COPY_RING_BYTES) }?);
            ring.head = 0;
            ring.in_flight.clear();
            // Allocated on the device's stream: the copy stream follows it.
            let made = self.stream.record_event(None).w()?;
            on.wait(&made).w()?;
        }
        let (start, end, overwrites) = ring.place(bytes);
        if let Some(read) = overwrites {
            on.wait(&read).w()?;
        }
        let region = {
            let (base, _record) = ring.buf.as_ref().expect("made above").device_ptr(&self.stream);
            base + start as u64
        };
        on.context().bind_to_thread().w()?;
        // SAFETY: `[start, start + bytes)` lies inside the ring, and every read
        // of what was copied there before is done: the copy stream waited.
        unsafe { result::memcpy_htod_async(region, src, on.cu_stream()) }.w()?;
        let copied = on.record_event(None).w()?;
        self.stream.wait(&copied).w()?;
        // SAFETY: the first `bytes` are copied from the region below and the
        // tail zeroed, before anything the device's stream queues reads it.
        let buf = unsafe { self.alloc::<T>(len) }?;
        {
            let (dst, _record) = buf.device_ptr(&self.stream);
            // SAFETY: both ranges lie inside their buffers; the device's
            // stream waited for the copy into the region.
            unsafe { result::memcpy_dtod_async(dst, region, bytes, self.stream.cu_stream()) }
                .w()?;
            if zeroed_tail > 0 {
                // SAFETY: `[bytes, bytes + tail)` lies inside `buf`.
                unsafe {
                    result::memset_d8_async(
                        dst + bytes as u64,
                        0,
                        zeroed_tail * std::mem::size_of::<T>(),
                        self.stream.cu_stream(),
                    )
                }
                .w()?;
            }
        }
        let read = self.stream.record_event(None).w()?;
        ring.in_flight.push_back((start, end, read));
        Ok(buf)
    }

    /// SwarmLLM patch: an event at the current end of the device's stream —
    /// what [`Self::htod_parts_beside`] waits for: the point its buffer was
    /// made (and zeroed), never a later one, or the copy waits for the work
    /// queued since (#138 (1i)'s first build serialized exactly that way).
    pub fn mark(&self) -> Result<cudarc::driver::CudaEvent> {
        self.stream.record_event(None).w()
    }

    /// SwarmLLM patch: each `(offset, bytes)` of `parts` copied into `dst`
    /// at its offset on the copy stream, once the device's stream has reached
    /// `made` ([`Self::mark`], taken where `dst` was made and zeroed) — so the
    /// host stages them while the card runs the work queued since (a
    /// processor-held layer's experts for a prompt, SwarmLLM FUTURE_WORK #138
    /// (1i)). Returns
    /// the event the device's stream must wait for before it reads `dst`, and
    /// before `dst` is freed (stream-ordered: a free ahead of the copy would
    /// hand the memory on while it is still written) — `quantized::cuda::Arrival`
    /// does both. `None`: copied on the device's stream, as `memcpy_htod`
    /// does — no copy stream, or the device's stream is capturing.
    ///
    /// Unlike [`Self::clone_htod_beside`] no ring: `dst` is the device
    /// stream's own allocation, freed there after the device's stream waited
    /// for the copy, so its pool reuses it in order (gotcha #836 is a copy
    /// stream ALLOCATING).
    #[track_caller]
    pub fn htod_parts_beside(
        &self,
        dst: &cudarc::driver::CudaSlice<u8>,
        parts: &[(usize, &[u8])],
        made: &cudarc::driver::CudaEvent,
    ) -> Result<Option<cudarc::driver::CudaEvent>> {
        use cudarc::driver::{result, sys, DevicePtr};
        for &(at, bytes) in parts {
            if at.checked_add(bytes.len()).map_or(true, |end| end > dst.len()) {
                crate::bail!(
                    "htod_parts_beside: {} bytes at {at} past a buffer of {}",
                    bytes.len(),
                    dst.len()
                )
            }
        }
        let capturing = !matches!(
            self.stream.capture_status(),
            Ok(sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
        );
        let base = {
            let (base, _record) = dst.device_ptr(&self.stream);
            base
        };
        let side = match self.copy_side() {
            Some(side) if !capturing => side,
            _ => {
                self.stream.context().bind_to_thread().w()?;
                for &(at, bytes) in parts {
                    count_htod_copy(std::panic::Location::caller());
                    // SAFETY: `[at, at + len)` lies inside `dst` (checked
                    // above); the device's stream orders the copy.
                    unsafe {
                        result::memcpy_htod_async(base + at as u64, bytes, self.stream.cu_stream())
                    }
                    .w()?;
                }
                return Ok(None);
            }
        };
        let on = &side.stream;
        on.wait(made).w()?;
        on.context().bind_to_thread().w()?;
        for &(at, bytes) in parts {
            count_htod_copy(std::panic::Location::caller());
            // SAFETY: `[at, at + len)` lies inside `dst` (checked above), made
            // before `made`, which the copy stream waited for; nothing reads
            // it until the device's stream waits for the event returned.
            unsafe { result::memcpy_htod_async(base + at as u64, bytes, on.cu_stream()) }.w()?;
        }
        Ok(Some(on.record_event(None).w()?))
    }

    /// SwarmLLM patch: the device's copy stream, made on first use — `None` on
    /// the legacy stream (which a non-blocking stream does not order with) or
    /// when it could not be made. Its ring is made at the first copy. See
    /// [`Self::clone_htod_beside`].
    fn copy_side(&self) -> Option<&CopySide> {
        self.copy_side
            .get_or_init(|| {
                if !own_cuda_stream_requested() {
                    return None;
                }
                let stream = self.context.new_stream().ok()?;
                Some(CopySide {
                    stream,
                    ring: Mutex::new(CopyRing::default()),
                })
            })
            .as_ref()
    }

    /// SwarmLLM patch: does this device copy beside its stream? See
    /// [`Self::clone_htod_beside`]. Makes the copy stream if it is not made yet.
    pub fn copies_beside(&self) -> bool {
        self.copy_side().is_some()
    }

    /// SwarmLLM patch: bytes the copy ring holds on the card — 0 before the
    /// first copy beside and after [`Self::trim_copies`]. Part of the device
    /// pool's in-use memory.
    pub fn copy_ring_bytes(&self) -> u64 {
        self.copy_side
            .get()
            .and_then(Option::as_ref)
            .map_or(0, |side| {
                let ring = side.ring.lock().unwrap_or_else(|p| p.into_inner());
                if ring.buf.is_some() {
                    COPY_RING_BYTES as u64
                } else {
                    0
                }
            })
    }

    /// SwarmLLM patch: give the copy ring back to the device's pool once both
    /// streams have finished with it — the copy side's half of an idle card's
    /// trim (`cuda_pool::trim`, which trims the pool after). The next copy
    /// beside makes it again. A no-op when there is no ring.
    pub fn trim_copies(&self) -> Result<()> {
        let Some(side) = self.copy_side.get().and_then(Option::as_ref) else {
            return Ok(());
        };
        let mut ring = side.ring.lock().unwrap_or_else(|p| p.into_inner());
        if ring.buf.is_none() {
            return Ok(());
        }
        side.stream.synchronize().w()?;
        self.stream.synchronize().w()?;
        ring.in_flight.clear();
        ring.head = 0;
        ring.buf = None;
        Ok(())
    }

    /// SwarmLLM patch: `storage_from_cpu_storage` through
    /// [`Self::clone_htod_beside`].
    #[track_caller]
    pub fn storage_from_cpu_storage_beside(&self, storage: &CpuStorage) -> Result<CudaStorage> {
        let slice = match storage {
            CpuStorage::U8(s) => CudaStorageSlice::U8(self.clone_htod_beside(s)?),
            CpuStorage::U32(s) => CudaStorageSlice::U32(self.clone_htod_beside(s)?),
            CpuStorage::I16(s) => CudaStorageSlice::I16(self.clone_htod_beside(s)?),
            CpuStorage::I32(s) => CudaStorageSlice::I32(self.clone_htod_beside(s)?),
            CpuStorage::I64(s) => CudaStorageSlice::I64(self.clone_htod_beside(s)?),
            CpuStorage::BF16(s) => CudaStorageSlice::BF16(self.clone_htod_beside(s)?),
            CpuStorage::F16(s) => CudaStorageSlice::F16(self.clone_htod_beside(s)?),
            CpuStorage::F32(s) => CudaStorageSlice::F32(self.clone_htod_beside(s)?),
            CpuStorage::F64(s) => CudaStorageSlice::F64(self.clone_htod_beside(s)?),
            CpuStorage::F8E4M3(s) => CudaStorageSlice::F8E4M3(self.clone_htod_beside(s)?),
            CpuStorage::F4(_)
            | CpuStorage::F6E2M3(_)
            | CpuStorage::F6E3M2(_)
            | CpuStorage::F8E8M0(_) => {
                return Err(CudaError::UnsupportedDtype {
                    dtype: storage.dtype(),
                    op: "storage_from_cpu_storage_beside",
                }
                .into());
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }
}

pub struct CudaFunc {
    func: CudaFunction,
    stream: Arc<cudarc::driver::CudaStream>,
}

impl std::ops::Deref for CudaFunc {
    type Target = CudaFunction;

    fn deref(&self) -> &Self::Target {
        &self.func
    }
}

impl CudaFunc {
    pub fn into_cuda_function(self) -> CudaFunction {
        self.func
    }
}

#[macro_export]
macro_rules! builder_arg {
    ($b:ident, $($arg:expr),*) => {
        $(
            let __arg = $arg;
            $b.arg(&__arg);
        )*
    };
}

impl CudaFunc {
    pub fn builder(&self) -> cudarc::driver::LaunchArgs<'_> {
        self.stream.launch_builder(&self.func)
    }
}

impl CudaDevice {
    pub fn cuda_stream(&self) -> Arc<cudarc::driver::CudaStream> {
        self.stream.clone()
    }

    /// When turned on, all cuda tensors **created after calling this function** will
    /// not track uses via cuda events.
    ///
    /// # Safety
    ///
    /// It is up to the user to ensure proper synchronization between multiple streams:
    /// - Ensure that no tensor is freed before a use on another stream is finished.
    /// - Ensure that a tensor is not used on another stream before allocation on the
    ///   allocating stream finishes.
    /// - Ensure that a tensor is not written two concurrently by multiple streams.
    pub unsafe fn disable_event_tracking(&self) {
        self.context.disable_event_tracking()
    }

    pub fn is_event_tracking(&self) -> bool {
        self.context.is_event_tracking()
    }

    #[cfg(all(feature = "ug", not(target_arch = "wasm32")))]
    pub fn compile(
        &self,
        func_name: &'static str,
        kernel: candle_ug::lang::ssa::Kernel,
    ) -> Result<CudaFunc> {
        let mut buf = vec![];
        candle_ug::cuda::code_gen::gen(&mut buf, func_name, &kernel)?;
        let cuda_code = String::from_utf8(buf)?;
        let opts = cudarc::nvrtc::CompileOptions {
            use_fast_math: Some(true),
            ..Default::default()
        };
        let ptx = cudarc::nvrtc::safe::compile_ptx_with_opts(cuda_code, opts).w()?;
        let module = self.context.load_module(ptx).w()?;
        let func = module.load_function(func_name).w()?;
        Ok(CudaFunc {
            func,
            stream: self.stream.clone(),
        })
    }

    pub fn id(&self) -> DeviceId {
        self.id
    }

    pub fn get_or_load_custom_func(
        &self,
        fn_name: &str,
        module_name: &str,
        ptx: &str,
    ) -> Result<CudaFunc> {
        // SwarmLLM patch: count here TOO, not only in `get_or_load_func`.
        //
        // This is the path SwarmLLM's own fused kernels take
        // (`kernels/fused_decode.cu`, loaded as PTX). Counting only candle's
        // built-in kernels would make every fusion look better than it is: a
        // fused kernel replacing two candle ones would show as -2 launches per
        // layer when the truth is -1, and the instrument would be wrong in
        // exactly the direction that flatters the change it exists to judge.
        count_kernel_launch(fn_name);
        let ms = self.custom_modules.read().unwrap();
        if let Some(func) = ms.get(module_name).and_then(|m| m.funcs.get(fn_name)) {
            return Ok(CudaFunc {
                func: func.clone(),
                stream: self.stream.clone(),
            });
        }
        drop(ms);
        let mut ms = self.custom_modules.write().unwrap();
        let kernels = ms.entry(module_name.to_string()).or_default();
        let func = kernels.load(&self.context, fn_name, ptx)?;
        Ok(CudaFunc {
            func,
            stream: self.stream.clone(),
        })
    }

    pub fn get_or_load_func(&self, fn_name: &str, mdl: &kernels::Module) -> Result<CudaFunc> {
        // SwarmLLM patch: the path every BUILT-IN candle kernel launch takes
        // (SwarmLLM's own PTX kernels go through `get_or_load_custom_func`,
        // which counts as well), so counting here answers
        // "which kernels does a token actually launch" — the question that
        // decides which fusion is worth doing. Off unless
        // `SWARMLLM_COUNT_KERNELS=1`; see `count_kernel_launch`.
        count_kernel_launch(fn_name);
        let ms = self.modules.read().unwrap();
        if let Some(func) = ms.mdls[mdl.index()].funcs.get(fn_name) {
            return Ok(CudaFunc {
                func: func.clone(),
                stream: self.stream.clone(),
            });
        }
        drop(ms);
        let mut ms = self.modules.write().unwrap();
        let func = ms.mdls[mdl.index()].load(&self.context, fn_name, mdl.ptx())?;
        Ok(CudaFunc {
            func,
            stream: self.stream.clone(),
        })
    }

    /// SwarmLLM patch: how many modules had to be loaded whole because one of
    /// their kernels could not be had alone — what a test asks.
    pub fn modules_loaded_whole(&self) -> usize {
        let whole = |m: &LoadedKernels| m.whole.is_some();
        let ours = self.custom_modules.read().unwrap();
        let candles = self.modules.read().unwrap();
        ours.values().filter(|m| whole(m)).count()
            + candles.mdls.iter().filter(|m| whole(m)).count()
    }

    pub fn cublas_handle(&self) -> Arc<cudarc::cublas::CudaBlas> {
        self.blas.clone()
    }
}

impl CudaDevice {
    pub fn new_with_stream(ordinal: usize) -> Result<Self> {
        let context = cudarc::driver::CudaContext::new(ordinal).w()?;
        let stream = context.new_stream().w()?;
        let blas = cudarc::cublas::CudaBlas::new(stream.clone()).w()?;
        let curand = cudarc::curand::CudaRng::new(299792458, stream.clone()).w()?;
        let module_store = ModuleStore::default();
        Ok(Self {
            id: DeviceId::new(),
            context,
            stream,
            blas: Arc::new(blas),
            curand: Arc::new(Mutex::new(CudaRng(curand))),
            modules: Arc::new(std::sync::RwLock::new(module_store)),
            custom_modules: Arc::new(std::sync::RwLock::new(HashMap::new())),
            seed_value: Arc::new(RwLock::new(299792458)),
            layout_params: Arc::new(Mutex::new(HashMap::new())),
            copy_side: Arc::new(std::sync::OnceLock::new()),
            long_lived: Arc::new(std::sync::OnceLock::new()),
        })
    }
}

impl BackendDevice for CudaDevice {
    type Storage = CudaStorage;

    fn new(ordinal: usize) -> Result<Self> {
        let context = cudarc::driver::CudaContext::new(ordinal).w()?;
        // SwarmLLM patch: this constructor gives each device exactly ONE
        // stream, so cudarc's per-allocation events cannot be doing anything.
        //
        // cudarc creates a read event AND a write event for every `CudaSlice`
        // while `is_event_tracking()` is on (the default), and destroys both on
        // drop. Measured: **2,625 event API calls per decoded token** — four per
        // allocation, ~700 allocations a token — for ~1.5 ms of a 23 ms token.
        //
        // They exist to synchronise a buffer used across MULTIPLE streams.
        //
        // ⚠ **The invariant is ONE STREAM PER DEVICE, and buffers never
        // crossing devices.** It said "there is only ever one stream, process
        // wide" until 2026-09-22, which was true while every device took
        // `default_stream()` — cudarc hands back `cu_stream: null_mut()` for
        // that, the same legacy stream for all of them. Moving off it (below)
        // gives each device its OWN stream, so the old sentence would now be
        // false while the conclusion still holds. What it actually rests on:
        //   * This constructor is every production path into CUDA
        //     (`Device::new_cuda` / `cuda_if_available`), and it takes exactly
        //     one stream per device, whichever kind.
        //   * Same-stream ordering needs no events: `cuMemFreeAsync` on the
        //     allocating stream is ordered after work queued before it, which
        //     is the whole point of stream-ordered allocation.
        //   * Several devices ARE built — the daemon's capability probe and the
        //     shard loader, and one per segment when a process holds two — and
        //     candle gives them different `DeviceId`s and refuses to mix tensors
        //     across devices in one op. **`to_device` DOES move a buffer to
        //     another device's stream** (`CudaStorage::transfer_to_device`), and
        //     until 2026-10-11 nothing ordered it: two segments of one model in
        //     the logits probe raced there. That copy now joins both streams.
        //     **This bullet used to be a hypothetical about a constructor nobody
        //     called; since the migration it is the load-bearing one.**
        //   * `is_in_multi_stream_mode()` is TRUE since the own stream became
        //     the default (2026-09-30) — `new_stream()` sets it — so cudarc's
        //     `is_managing_stream_synchronization()` —
        //     `is_in_multi_stream_mode() && is_event_tracking()` — rests on
        //     event tracking alone, which is off unless asked for.
        //
        // ⚠ So `SWARMLLM_CUDA_EVENT_TRACKING=1` is not a pure revert: it also
        // hands cudarc back stream-sync management. It can only ADD
        // synchronisation, so it stays a valid A/B — but say which arm you are
        // in when quoting it (`SWARMLLM_CUDA_OWN_STREAM=0` is the legacy arm).
        //
        // ⚠⚠ **ANYONE GIVING ONE DEVICE A SECOND STREAM MUST RE-ENABLE THIS.**
        // That device's buffers would have nothing tracking their use, i.e. used
        // across streams unsynchronised, and the failure is a silently wrong
        // reply rather than an error. The ONE exception is the copy stream of
        // `CudaDevice::clone_htod_beside` (2026-10-13): only buffers made there
        // ever touch it, each ordered by its own event and handed to this
        // stream before anything reads it — read its doc before widening it.
        // `docs/plans/local_decode_submissions.md`
        // § "Do NOT copy their concurrent streams" records why llama.cpp's
        // Q/K/V stream parallelisation is not wanted here regardless: our
        // bottleneck is the CPU issuing work, not the GPU idling between
        // dependent launches.
        //
        // → `docs/invariants/inference.md` § "A decode token is bound by GPU
        //   submission COUNT, not bandwidth"
        if !cuda_event_tracking_requested() {
            // SAFETY: one stream on this device, per the argument above. The
            // contract is that the caller orders cross-stream use; this device
            // has no second stream to order against.
            unsafe { context.disable_event_tracking() };
        }
        // SwarmLLM patch: an explicitly created (non-blocking) stream, NOT the
        // legacy null stream.
        //
        // **CUDA refuses to capture a graph on the legacy stream**, and a graph
        // is the one change that would collapse a decoded token's ~513 kernel
        // launches and ~1,300 allocation/free calls into a single submission.
        // Measured rather than assumed: `examples/cuda_graph_probe.cu` arm A
        // gets `cudaError 900` from `cudaStreamBeginCapture(cudaStreamLegacy)`
        // on this driver, and that arm is written so a SUCCESS would report the
        // claim wrong.
        //
        // Nothing else has to move with it, which is why this is one line:
        // `CudaBlas::new` and `CudaRng::new` are handed this stream (cublas via
        // `cublasSetStream_v2`), `candle-flash-attn` takes `dev.cuda_stream()`,
        // every launch goes through `self.stream.launch_builder`, and
        // `synchronize()` syncs `self.stream`. `default_stream()` had exactly
        // one use in this backend and this was it.
        //
        // ⚠ The stream is NON-BLOCKING, so it does NOT implicitly synchronise
        // with the legacy stream. Safe only because nothing in this process
        // uses the legacy stream any more — **a partial migration is worse than
        // either end state.** (A `llama`-feature build runs llama.cpp on its own
        // context and shares no buffers with candle.)
        //
        // ON by default since 2026-09-30 (`SWARMLLM_CUDA_OWN_STREAM=0` = the
        // legacy stream). ⛔ It shipped ON once before, in v0.3.199-alpha, and
        // made every model emit garbage in a `--features cuda` build while every
        // test and the whole `candle-cuda` A/B stayed green: flash-attn launched
        // on stream 0 (#685, fixed) — see the note on `own_cuda_stream_requested`
        // for what was re-verified before this default.
        let stream = if own_cuda_stream_requested() {
            context.new_stream().w()?
        } else {
            context.default_stream()
        };
        let blas = cudarc::cublas::CudaBlas::new(stream.clone()).w()?;
        let curand = cudarc::curand::CudaRng::new(299792458, stream.clone()).w()?;
        let module_store = ModuleStore::default();
        Ok(Self {
            id: DeviceId::new(),
            context,
            stream,
            blas: Arc::new(blas),
            curand: Arc::new(Mutex::new(CudaRng(curand))),
            modules: Arc::new(std::sync::RwLock::new(module_store)),
            custom_modules: Arc::new(std::sync::RwLock::new(HashMap::new())),
            seed_value: Arc::new(RwLock::new(299792458)),
            layout_params: Arc::new(Mutex::new(HashMap::new())),
            copy_side: Arc::new(std::sync::OnceLock::new()),
            long_lived: Arc::new(std::sync::OnceLock::new()),
        })
    }

    fn set_seed(&self, seed: u64) -> Result<()> {
        // We do not call set_seed but instead create a new curand object. This ensures that the
        // state will be identical and the same random numbers will be generated.
        let mut curand = self.curand.lock().unwrap();
        curand.0 = cudarc::curand::CudaRng::new(seed, self.stream.clone()).w()?;
        *self.seed_value.write().unwrap() = seed;
        Ok(())
    }

    fn get_current_seed(&self) -> Result<u64> {
        Ok(*self.seed_value.read().unwrap())
    }

    fn location(&self) -> crate::DeviceLocation {
        crate::DeviceLocation::Cuda {
            gpu_id: self.context.ordinal(),
        }
    }

    fn same_device(&self, rhs: &Self) -> bool {
        self.id == rhs.id
    }

    fn zeros_impl(&self, shape: &Shape, dtype: DType) -> Result<CudaStorage> {
        let elem_count = shape.elem_count();
        let slice = match dtype {
            DType::U8 => {
                let data = self.alloc_zeros::<u8>(elem_count)?;
                CudaStorageSlice::U8(data)
            }
            DType::U32 => {
                let data = self.alloc_zeros::<u32>(elem_count)?;
                CudaStorageSlice::U32(data)
            }
            DType::I16 => {
                let data = self.alloc_zeros::<i16>(elem_count)?;
                CudaStorageSlice::I16(data)
            }
            DType::I32 => {
                let data = self.alloc_zeros::<i32>(elem_count)?;
                CudaStorageSlice::I32(data)
            }
            DType::I64 => {
                let data = self.alloc_zeros::<i64>(elem_count)?;
                CudaStorageSlice::I64(data)
            }
            DType::BF16 => {
                let data = self.alloc_zeros::<bf16>(elem_count)?;
                CudaStorageSlice::BF16(data)
            }
            DType::F16 => {
                let data = self.alloc_zeros::<f16>(elem_count)?;
                CudaStorageSlice::F16(data)
            }
            DType::F32 => {
                let data = self.alloc_zeros::<f32>(elem_count)?;
                CudaStorageSlice::F32(data)
            }
            DType::F64 => {
                let data = self.alloc_zeros::<f64>(elem_count)?;
                CudaStorageSlice::F64(data)
            }
            DType::F8E4M3 => {
                let data = self.alloc_zeros::<F8E4M3>(elem_count)?;
                CudaStorageSlice::F8E4M3(data)
            }
            DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                return Err(
                    CudaError::InternalError("Dummy types not supported in CUDA backend").into(),
                )
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn rand_uniform(&self, shape: &Shape, dtype: DType, lo: f64, up: f64) -> Result<CudaStorage> {
        let elem_count = shape.elem_count();
        let curand = self.curand.lock().unwrap();
        let slice = match dtype {
            // TODO: Add support for F16 and BF16 though this is likely to require some upstream
            // cudarc changes.
            DType::U8
            | DType::U32
            | DType::I16
            | DType::I32
            | DType::I64
            | DType::F16
            | DType::BF16 => Err(CudaError::UnsupportedDtype {
                dtype,
                op: "rand_uniform",
            })
            .w()?,
            DType::F32 => {
                let mut data = unsafe { self.alloc::<f32>(elem_count)? };
                curand.0.fill_with_uniform(&mut data).w()?;
                CudaStorageSlice::F32(data)
            }
            DType::F64 => {
                let mut data = unsafe { self.alloc::<f64>(elem_count)? };
                curand.0.fill_with_uniform(&mut data).w()?;
                CudaStorageSlice::F64(data)
            }
            DType::F8E4M3 | DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                Err(CudaError::UnsupportedDtype {
                    dtype,
                    op: "rand_uniform",
                })
                .w()?
            }
        };
        let slice = if lo == 0. && up == 1.0 {
            slice
        } else {
            use super::utils::Map1;
            let layout = Layout::contiguous(shape);
            super::Affine(up - lo, lo).map(&slice, self, &layout)?
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn rand_normal(&self, shape: &Shape, dtype: DType, mean: f64, std: f64) -> Result<CudaStorage> {
        // TODO: Add support for F16 and BF16 though this is likely to require some upstream
        // cudarc changes.
        let elem_count = shape.elem_count();
        let curand = self.curand.lock().unwrap();
        // curand can only generate an odd number of values.
        // https://github.com/huggingface/candle/issues/734
        let elem_count_round = if elem_count % 2 == 1 {
            elem_count + 1
        } else {
            elem_count
        };
        let slice = match dtype {
            DType::U8
            | DType::U32
            | DType::I16
            | DType::I32
            | DType::I64
            | DType::F16
            | DType::BF16 => Err(CudaError::UnsupportedDtype {
                dtype,
                op: "rand_normal",
            })
            .w()?,
            DType::F32 => {
                let mut data = unsafe { self.alloc::<f32>(elem_count_round)? };
                curand
                    .0
                    .fill_with_normal(&mut data, mean as f32, std as f32)
                    .w()?;
                CudaStorageSlice::F32(data)
            }
            DType::F64 => {
                let mut data = unsafe { self.alloc::<f64>(elem_count_round)? };
                curand.0.fill_with_normal(&mut data, mean, std).w()?;
                CudaStorageSlice::F64(data)
            }
            DType::F8E4M3 | DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                Err(CudaError::UnsupportedDtype {
                    dtype,
                    op: "rand_normal",
                })
                .w()?
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    unsafe fn alloc_uninit(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        let elem_count = shape.elem_count();
        let slice = match dtype {
            DType::U8 => {
                let data = self.alloc::<u8>(elem_count)?;
                CudaStorageSlice::U8(data)
            }
            DType::U32 => {
                let data = self.alloc::<u32>(elem_count)?;
                CudaStorageSlice::U32(data)
            }
            DType::I16 => {
                let data = self.alloc::<i16>(elem_count)?;
                CudaStorageSlice::I16(data)
            }
            DType::I32 => {
                let data = self.alloc::<i32>(elem_count)?;
                CudaStorageSlice::I32(data)
            }
            DType::I64 => {
                let data = self.alloc::<i64>(elem_count)?;
                CudaStorageSlice::I64(data)
            }
            DType::BF16 => {
                let data = self.alloc::<bf16>(elem_count)?;
                CudaStorageSlice::BF16(data)
            }
            DType::F16 => {
                let data = self.alloc::<f16>(elem_count)?;
                CudaStorageSlice::F16(data)
            }
            DType::F32 => {
                let data = self.alloc::<f32>(elem_count)?;
                CudaStorageSlice::F32(data)
            }
            DType::F64 => {
                let data = self.alloc::<f64>(elem_count)?;
                CudaStorageSlice::F64(data)
            }
            DType::F8E4M3 => {
                let data = self.alloc::<F8E4M3>(elem_count)?;
                CudaStorageSlice::F8E4M3(data)
            }
            DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                return Err(
                    CudaError::InternalError("Dummy types not supported in CUDA backend").into(),
                )
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    // SwarmLLM patch: `#[track_caller]` on this and the two below carries the
    // tensor-creating caller's line down to `count_htod_copy`.
    #[track_caller]
    fn storage_from_slice<T: crate::WithDType>(&self, s: &[T]) -> Result<Self::Storage> {
        let slice = match T::cpu_storage_ref(s) {
            CpuStorageRef::U8(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::U8(data)
            }
            CpuStorageRef::U32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::U32(data)
            }
            CpuStorageRef::I16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I16(data)
            }
            CpuStorageRef::I32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I32(data)
            }
            CpuStorageRef::I64(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I64(data)
            }
            CpuStorageRef::BF16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::BF16(data)
            }
            CpuStorageRef::F16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F16(data)
            }
            CpuStorageRef::F32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F32(data)
            }
            CpuStorageRef::F64(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F64(data)
            }
            CpuStorageRef::F8E4M3(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F8E4M3(data)
            }
            CpuStorageRef::F4(_)
            | CpuStorageRef::F6E2M3(_)
            | CpuStorageRef::F6E3M2(_)
            | CpuStorageRef::F8E8M0(_) => {
                return Err(CudaError::UnsupportedDtype {
                    dtype: T::DTYPE,
                    op: "storage_from_slice",
                }
                .into());
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    #[track_caller]
    fn storage_from_cpu_storage(&self, storage: &CpuStorage) -> Result<CudaStorage> {
        let slice = match storage {
            CpuStorage::U8(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::U8(data)
            }
            CpuStorage::U32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::U32(data)
            }
            CpuStorage::I16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I16(data)
            }
            CpuStorage::I32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I32(data)
            }
            CpuStorage::I64(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I64(data)
            }
            CpuStorage::BF16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::BF16(data)
            }
            CpuStorage::F16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F16(data)
            }
            CpuStorage::F32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F32(data)
            }
            CpuStorage::F64(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F64(data)
            }
            CpuStorage::F8E4M3(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F8E4M3(data)
            }
            CpuStorage::F4(_)
            | CpuStorage::F6E2M3(_)
            | CpuStorage::F6E3M2(_)
            | CpuStorage::F8E8M0(_) => {
                return Err(CudaError::UnsupportedDtype {
                    dtype: storage.dtype(),
                    op: "storage_from_cpu_storage",
                }
                .into());
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    #[track_caller]
    fn storage_from_cpu_storage_owned(&self, storage: CpuStorage) -> Result<CudaStorage> {
        let slice = match storage {
            CpuStorage::U8(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::U8(data)
            }
            CpuStorage::U32(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::U32(data)
            }
            CpuStorage::I16(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::I16(data)
            }
            CpuStorage::I32(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::I32(data)
            }
            CpuStorage::I64(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::I64(data)
            }
            CpuStorage::BF16(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::BF16(data)
            }
            CpuStorage::F16(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::F16(data)
            }
            CpuStorage::F32(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::F32(data)
            }
            CpuStorage::F64(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::F64(data)
            }
            CpuStorage::F8E4M3(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::F8E4M3(data)
            }
            CpuStorage::F4(_)
            | CpuStorage::F6E2M3(_)
            | CpuStorage::F6E3M2(_)
            | CpuStorage::F8E8M0(_) => {
                return Err(CudaError::UnsupportedDtype {
                    dtype: storage.dtype(),
                    op: "storage_from_cpu_storage_owned",
                }
                .into());
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn synchronize(&self) -> Result<()> {
        self.stream.synchronize().map_err(crate::Error::wrap)?;
        Ok(())
    }
}
