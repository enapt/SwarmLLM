//! Per-stage wall-clock accounting for one transformer block.
//!
//! Exists because a 3-9x faster quantized matmul moved prompt processing only
//! 1.15-1.24x, which puts the matmul at roughly a quarter of the time and left
//! the rest unaccounted for. There is no `perf` on the CPU test box, so the
//! breakdown has to come from the code.
//!
//! Accumulation is unconditional — `Instant::now` is ~25 ns against stages that
//! run for milliseconds, so the cost is far below the noise floor of the thing
//! being measured. Only the *dump* is gated, on `SWARMLLM_PROFILE=1`, and it
//! prints once per forward pass and resets.
//!
//! Stages are wall-clock and NON-overlapping, so they sum to roughly the block
//! time. A stage that internally uses rayon (every matmul does) still measures
//! correctly: the caller blocks for the whole parallel region.
use std::sync::atomic::{AtomicU64, Ordering};

macro_rules! stages {
    ($($variant:ident => $label:literal),+ $(,)?) => {
        #[derive(Copy, Clone)]
        pub(crate) enum Stage { $($variant),+ }
        pub(crate) const LABELS: &[&str] = &[$($label),+];
    };
}

stages! {
    QkvProj    => "qkv projections      (quantized matmul)",
    AttnShape  => "rope / transpose / q-k norm",
    KvCache    => "kv cache append",
    AttnCore   => "attention scores + softmax + AV",
    AttnOut    => "output projection    (quantized matmul)",
    FfnUpGate  => "ffn up + gate        (quantized matmul)",
    FfnAct     => "activation * gate    (elementwise)",
    FfnDown    => "ffn down             (quantized matmul)",
    // Inside the projection stages above, so left out of their sum: a
    // processor-held weight copied to the card for a prompt (FUTURE_WORK #138
    // (1b)). Timed apart from its product only under `SWARMLLM_PROFILE_SYNC=1`;
    // without it the copy also waits out the card's queued work.
    WeightsToCard => "  of which: processor-held weights copied to the card (prompt)",
    // A mixture-of-experts feed-forward, routing to combine, by the device its
    // EXPERTS sit on: a card/processor split runs both kinds in one token, and
    // the two cost an order of magnitude apart (FUTURE_WORK #138). A card-held
    // layer keeping its experts in RAM (#138 (3)) is the processor's.
    MoeCard    => "moe ffn on the card  (route + experts + combine)",
    MoeCpu     => "moe ffn on the processor (route + experts + combine)",
    // Inside `MoeCpu`, so left out of the sum: the processor's expert
    // products alone, without the routing and the activation's trips between
    // the card and the machine that a card layer keeping its experts in RAM
    // makes around them (#138 (3)).
    MoeCpuProducts => "  of which: the processor's expert products",
    // A prompt's RAM-held experts — a processor layer's, or a card layer's kept
    // in RAM — sent to the card and run there (FUTURE_WORK #138 (1)): routing,
    // the copies and the products.
    MoeSentToCard => "moe ffn of a processor layer, run on the card (prompt)",
    // Inside `MoeSentToCard`, so left out of the sum: stacking the chosen
    // experts on the card (`QTensor::stack_some`). Apart from the products
    // only under `SWARMLLM_PROFILE_SYNC=1`, as `WeightsToCard` (#292).
    ExpertsToCard => "  of which: the chosen experts copied to the card (prompt)",
    // Qwen 3.5's gated delta rule — the recurrence of three layers in four,
    // token by token until 2026-10-11 (FUTURE_WORK #228 (3)).
    DeltaRule  => "delta rule           (qwen 3.5 recurrent state)",
    DeltaIn    => "delta-net in: qkv|z + gates (quantized matmul)",
    DeltaConv  => "delta-net conv + silu + l2 norm",
    DeltaOut   => "delta-net gated norm + out projection",
    // The residual add that precedes each norm is timed here too: on CUDA it is
    // one fused kernel with the norm (`inference::residual_norm`), so there is
    // no separate add left to time. It was its own stage until 2026-09-23.
    Norms      => "residual add + rms norm",
    // Outside every layer's stages above: what a forward does before the first
    // layer and after the last, Gemma 4's per-layer embedding (E2B/E4B), and
    // what a captured decode step pays at each group boundary. Without them a
    // captured E2B step read 10.6 of its 14 ms "unattributed" (#295).
    Embedding  => "token embedding + per-layer inputs",
    LayerOutput => "per-layer embedding + output scale (gemma 4)",
    OutputHead => "final norm + output head",
    // `cuda_graph::Cutter::cut`: end the capture, update (or instantiate) the
    // group's graph, launch it, begin the next — host time; the card runs the
    // group while the next is recorded. Every group but the step's last, which
    // closes after this report is printed (the report runs inside it, gotcha #841).
    GraphGroups => "cuda graph groups but the last: end, update, launch (host)",
    // Inside `GraphGroups`, so left out of the sum: the driver calls one at a
    // time. A model whose groups cost far more than another's at the same
    // node count is told apart here (#295).
    GraphEnd    => "  of which: end the capture",
    GraphUpdate => "  of which: update (or instantiate) the group's graph",
    GraphLaunch => "  of which: launch it",
}

pub(crate) const N: usize = LABELS.len();

#[allow(clippy::declare_interior_mutable_const)]
const ZERO: AtomicU64 = AtomicU64::new(0);
static ACC: [AtomicU64; N] = [ZERO; N];

/// Adds an elapsed span to a stage. Prefer [`timed`] over calling this directly.
#[inline]
pub(crate) fn add(stage: Stage, nanos: u64) {
    ACC[stage as usize].fetch_add(nanos, Ordering::Relaxed);
}

/// Times an expression into a stage and returns its value.
///
/// On CUDA the timing is only meaningful with [`sync_point`] enabled — see
/// its docs. Off by default, because synchronising per stage distorts the
/// total it is measuring.
macro_rules! timed {
    ($stage:expr, $e:expr) => {{
        let __t = std::time::Instant::now();
        let __r = $e;
        $crate::inference::prof::sync_point();
        $crate::inference::prof::add($stage, __t.elapsed().as_nanos() as u64);
        __r
    }};
}
pub(crate) use timed;

/// Device to block on at each stage boundary, when stage attribution is being
/// measured on a GPU. `None` on CPU and whenever `SWARMLLM_PROFILE_SYNC` is off.
static SYNC_DEVICE: std::sync::OnceLock<Option<candle_core::Device>> = std::sync::OnceLock::new();

/// Record the device whose work the stage timers should wait for.
///
/// Called once per model load. A no-op unless `SWARMLLM_PROFILE_SYNC=1`, and
/// on a CPU device, where every op has already run by the time it returns.
pub(crate) fn set_sync_device(device: &candle_core::Device) {
    let want = std::env::var("SWARMLLM_PROFILE_SYNC").as_deref() == Ok("1");
    let _ = SYNC_DEVICE.set(if want && device.is_cuda() {
        Some(device.clone())
    } else {
        None
    });
}

/// Block until the device has finished, so the enclosing stage timer measures
/// the work rather than the submission.
///
/// **Why this exists.** CUDA is asynchronous: an op returns as soon as it is
/// queued. Without this, every stage timer measures enqueue cost, and the real
/// execution time lands on whichever later op happens to block — so the stages
/// sum to roughly the right total while attributing it to the wrong places.
/// That is not a subtle error: a first reading of a decode step charged the
/// qkv projections 6.0 ms for 9 MB of weights (4.5 GB/s) while the same token
/// moved 2.0 GB at 70 GB/s. Both cannot be true, and the per-stage figure was
/// the wrong one.
///
/// **It is off by default and must stay that way.** Synchronising 11 times per
/// layer serialises the pipeline and inflates the total, so it answers "where
/// does the time go" at the cost of "how long does it take". Run it alongside
/// an unsynchronised run and trust each for its own question.
#[inline]
pub(crate) fn sync_point() {
    if let Some(Some(dev)) = SYNC_DEVICE.get() {
        let _ = dev.synchronize();
    }
}

pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_PROFILE").as_deref() == Ok("1"))
}

/// Is `SWARMLLM_COUNT_KERNELS=1` set? Asked by the forward pass so that the
/// flag is enough on its own — see [`dump_kernel_launches`].
///
/// Delegates to candle, which owns the counter, rather than reading the
/// variable a second time here.
pub(crate) fn counting_kernels() -> bool {
    #[cfg(feature = "candle-cuda")]
    {
        candle_core::cuda::counting_kernels()
    }
    #[cfg(not(feature = "candle-cuda"))]
    {
        false
    }
}

/// Print which CUDA kernels this forward pass launched, and how many times.
///
/// **Why this is separate from the stage profile above.** The stages say where
/// the *time* goes; this says where the *submissions* go, and on this hardware
/// those are nearly the same question — a decoded token was measured at ~625
/// `cuLaunchKernel` calls, 28 per layer against roughly ten logical operations
/// per layer, with 17.6 of 23.0 ms/token inside the driver API. Knowing which
/// kernels make up the 28 is what decides which fusion is worth doing, and nsys
/// on WSL2 exposes no GPU-side kernel table, so the count has to come from the
/// code.
///
/// Counted in candle's `CudaDevice::get_or_load_func`, the single path a candle
/// kernel launch takes. ⚠ **cuBLAS's internal kernels are invisible to it**
/// (~45 per token); take the total from `examples/decode_submissions.sh`.
///
/// Off unless `SWARMLLM_COUNT_KERNELS=1`, which makes every launch take a
/// mutex. **Never measure throughput with it on.**
pub(crate) fn dump_kernel_launches(seq_len: usize, index_pos: usize, num_layers: usize) {
    #[cfg(feature = "candle-cuda")]
    {
        let counts = candle_core::cuda::take_kernel_launch_counts();
        if counts.is_empty() {
            return;
        }
        let total: u64 = counts.iter().map(|(_, n)| *n).sum();
        eprintln!(
            "KERNELS seq_len={seq_len} index_pos={index_pos} layers={num_layers} — \
             {total} launches, {:.1} per layer",
            total as f64 / num_layers.max(1) as f64
        );
        for (name, n) in counts {
            eprintln!(
                "  {n:>6}  {:>6.2}/layer  {name}",
                n as f64 / num_layers.max(1) as f64
            );
        }
        // Host→device copies since the previous report, by the source line
        // that asked for them. "Since the previous report", not "in this
        // forward": the next token's input is built BETWEEN two forwards, so
        // it lands in the next one's table — which is still per token.
        // Same `  <count>  ...` shape as the kernel rows, so a reader that
        // takes the block's numbered lines (`examples/kernel_count_ab.sh`)
        // keeps these with it.
        let copies = candle_core::cuda::take_htod_copy_counts();
        let copied: u64 = copies.iter().map(|(_, n)| *n).sum();
        eprintln!("  {copied:>6}  htod  TOTAL host->device copies");
        for (at, n) in copies {
            eprintln!("  {n:>6}  htod  {at}");
        }
    }
    #[cfg(not(feature = "candle-cuda"))]
    {
        let _ = (seq_len, index_pos, num_layers);
    }
}

/// Prints the breakdown and zeroes the counters. `total_ms` is the measured
/// wall time of the whole forward, so the report can show what the stages do
/// NOT account for — the gap is as informative as the stages themselves.
///
/// `card` (the forward's card, `None` on the processor) adds what the card's
/// memory pool holds. The pool keeps what it frees while serving
/// (`cuda_pool::keep_freed_memory`), so `reserved` rising between two forwards
/// is memory the later one needed and the earlier did not — the reading that
/// tells a split's prompt copies held in check from ones outrunning their
/// frees (#138 (1d)), and the one gotcha #834 says to judge a card change by.
/// `peak` is the most the pool had in use since the previous report: the
/// weights plus this forward's working set at its largest — what sizes a
/// prompt chunk against the card.
pub(crate) fn dump_and_reset(tag: &str, total_ms: f64, card: Option<&candle_core::Device>) {
    let vals: Vec<u64> = ACC.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
    // A nested stage is already inside another one's time.
    let nested = [
        Stage::WeightsToCard as usize,
        Stage::MoeCpuProducts as usize,
        Stage::ExpertsToCard as usize,
        Stage::GraphEnd as usize,
        Stage::GraphUpdate as usize,
        Stage::GraphLaunch as usize,
    ];
    let summed: u64 = vals
        .iter()
        .enumerate()
        .filter(|&(i, _)| !nested.contains(&i))
        .map(|(_, v)| v)
        .sum();
    let total_ns = total_ms * 1e6;
    eprintln!("PROF {tag} — total {total_ms:.0} ms");
    let mut order: Vec<usize> = (0..N).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(vals[i]));
    for i in order {
        if vals[i] == 0 {
            continue;
        }
        eprintln!(
            "  {:>7.1} ms  {:>5.1}%  {}",
            vals[i] as f64 / 1e6,
            vals[i] as f64 / total_ns * 100.0,
            LABELS[i]
        );
    }
    let unattributed = total_ns - summed as f64;
    eprintln!(
        "  {:>7.1} ms  {:>5.1}%  unattributed (allocation, copies, dispatch)",
        unattributed / 1e6,
        unattributed / total_ns * 100.0
    );
    if let Some(card) = card {
        if let Some(p) = crate::inference::cuda_pool::pools(card) {
            let peak = crate::inference::cuda_pool::take_peak_use(card).unwrap_or(0);
            eprintln!(
                "  card pool: {} MB reserved, {} MB in use, peak {} MB",
                p.forward.reserved >> 20,
                p.forward.used >> 20,
                peak >> 20
            );
            // The long-lived buffers' own pool (#367 (d)): it grows with the
            // conversation, where the pool above holds what one forward frees
            // whole.
            if let Some(c) = p.cache {
                eprintln!(
                    "  card cache pool: {} MB reserved, {} MB in use",
                    c.reserved >> 20,
                    c.used >> 20
                );
            }
        }
    }
    // That a prompt's experts went to llama.cpp's MMQ (`moe_card::MmqPairs`).
    #[cfg(feature = "candle-cuda")]
    {
        let products = candle_core::quantized::cuda::expert_mmq_products();
        if products > 0 {
            eprintln!("  experts' MMQ products in this process: {products}");
        }
    }
}
