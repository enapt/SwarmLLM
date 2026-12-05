//! SwarmLLM patch (FUTURE_WORK #367 (d)): a scope in which the buffers this
//! thread allocates on a card come from the device's SECOND memory pool — the
//! one a conversation's cache lives in — instead of the pool every forward's
//! scratch comes from.
//!
//! **Why.** A card's KV cache is allocated INSIDE a prompt forward, one buffer
//! per layer between that forward's temporaries. Out of one pool, the
//! temporaries freed around each live cache buffer leave pieces the pool can
//! neither hand back (`cuMemPoolTrimTo` "cannot release OS allocations that
//! back outstanding asynchronous allocations") nor give the next forward, so
//! every forward grew the pool again until the card ran out — a 14B on a 12 GB
//! card in 5-7 minutes of one chat (field reports 2026-10-31, 11-03, 11-04).
//! vLLM's `CuMemAllocator.use_memory_pool(tag)` is the same shape: a scope whose
//! allocations land in a pool of their own (`vllm/device_allocator/cumem.py`).
//!
//! The scope only marks the thread; the CUDA device decides
//! (`CudaDevice::alloc`, `alloc_zeros`, `clone_htod`): a device given a second
//! pool (`CudaDevice::give_long_lived_pool`) allocates from it while the scope
//! is open, outside a stream capture. Everywhere else — the processor, a card
//! without one — nothing changes. Freeing needs nothing: `cuMemFreeAsync`
//! returns a block to the pool that owns it.

use std::cell::Cell;

thread_local! {
    static DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// Run `f` with this thread's card allocations taken from the device's
/// second pool. Nests; the scope ends with `f`, a panic included.
pub fn allocating_long_lived<R>(f: impl FnOnce() -> R) -> R {
    let _scope = enter();
    f()
}

/// The scope as a guard, for a caller that must make its allocation itself —
/// a `#[track_caller]` chain does not pass through a closure. It ends when the
/// guard drops.
pub fn enter() -> Scope {
    DEPTH.with(|d| d.set(d.get() + 1));
    Scope { _not_send: std::marker::PhantomData }
}

/// See [`enter`]. Ends the scope on drop; stays on the thread it marks.
pub struct Scope {
    _not_send: std::marker::PhantomData<*const ()>,
}

impl Drop for Scope {
    fn drop(&mut self) {
        DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// Whether this thread is inside [`allocating_long_lived`].
pub fn in_long_lived_scope() -> bool {
    DEPTH.with(|d| d.get() > 0)
}

