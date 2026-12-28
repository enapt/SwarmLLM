//! What this machine's memory actually delivers, measured rather than assumed.
//!
//! Generating a token is memory-bandwidth-bound: every layer's weights are read
//! once per token and almost nothing is reused, so throughput tracks how fast
//! the machine can stream memory far more closely than it tracks core count or
//! clock speed. That is why `estimate_tokens_per_sec_7b` takes a bandwidth
//! figure at all.
//!
//! For a GPU that figure is looked up from the card's name, which is accurate
//! because the name determines the hardware. For a CPU there is no such lookup,
//! and the code assumed **50 GB/s for every machine in the swarm** — so a
//! 16-core server with eight memory channels and a fanless mini-PC advertised
//! themselves as exactly equally fast, at 1.70 tokens/s. Every CPU node has been
//! quoting that same number, which meant nothing could distinguish them and
//! nothing could route on the difference.
//!
//! This measures it instead: stream a buffer larger than any last-level cache
//! and see how long it takes.
//!
//! **A debug build measures its own loop, not the machine.** The read is a
//! scalar `wrapping_add` with bounds checks until the optimiser gets to it, so
//! an unoptimised build is nowhere near memory-bound: the identical loop
//! measured **5.3 GB/s at `-O0` against 30.3 GB/s at `-O`** on the same
//! machine, in the same conditions (2026-09-01). Releases are optimised, so no
//! user sees this — but a `cargo run` test node advertises about a sixth of its
//! real speed for its whole life, and that figure is what every peer's
//! scheduler ranks it on. Read `advertised speed` in `swarmllm diagnostics`
//! before concluding a development node is being ignored unfairly.
//!
//! **Deliberately not a peak number.** It reads with the same thread count the
//! decode pool uses, because a single-threaded figure understates a multi-channel
//! machine badly and a thread-per-core figure overstates what a decode actually
//! achieves. What is wanted is a number that ranks machines the way running a
//! model would.
//!
//! **It times the decode kernel, not a sum** (#493, #560 K3, 2026-12-07). A
//! scalar read of a buffer ranks machines by a loop no decode runs, and a
//! machine whose cores run out before its memory does reads fast and decodes
//! slow. Measured best of 5 with each node stopped, beside each machine's
//! decode of a 7B Q4_K_M:
//!
//! | machine | this probe | the scalar sum | decode streams |
//! |---|---|---|---|
//! | Ryzen 7 5800H laptop | 41.5 GB/s | 37.5 | 35.3 (8.02 tok/s, 4 threads) |
//! | i5-10500T (Proxmox) | 23.8 GB/s | 31.6 | ~19.5-21.4 (hop reports) |
//!
//! The decode is 0.85 and 0.82-0.90 of this probe, 0.94 and 0.62-0.68 of the
//! sum: the sum priced the i5's processor at 84% of the Ryzen's, where it
//! decodes at ~59%; this probe says 57%. So the figure is what the machine's
//! own Q4_K × Q8_K `vec_dot` (the one-row decode's dot, AVX2 / NEON as this
//! build has it) streams over the same 256 MB, at each decode width the
//! calibrator tries ([`crate::inference::cpu_pools::decode_candidates`]), the
//! best kept; `vram::estimate_tokens_per_sec_7b` prices it at 0.80, under both.
//! Prior art: Petals times its real block (`petals/server/throughput.py`);
//! prima.cpp profiles each device's computation and memory before Halda splits
//! the layers (arXiv 2504.08791). A/B `SWARMLLM_BANDWIDTH_PROBE=stream` (read
//! once): the scalar sum at every physical core, as before. Compare the two on
//! a machine with `examples/decode_probe.rs`.

use std::sync::Mutex;
use std::time::Instant;

/// Buffer streamed per pass, in bytes.
///
/// Must exceed the largest last-level cache in circulation or the measurement
/// reports cache bandwidth, which can be an order of magnitude higher and would
/// make a machine advertise a speed it cannot sustain for a single token.
/// Server parts reach 32-64 MB of L3 and a few (X3D, some Xeons) exceed 100 MB,
/// so 256 MB leaves clear room while staying small enough to allocate on a
/// modest node.
const BUFFER_BYTES: usize = 256 * 1024 * 1024;

/// The free memory a measurement is worth taking in: under it the buffer
/// pushes other programs' memory out, and what is timed is that.
pub const ROOM_TO_MEASURE_MB: u64 = 4 * (BUFFER_BYTES as u64 >> 20);

/// Passes taken; the FASTEST is kept.
///
/// Every source of error here is additive — a scheduler preemption, another
/// process, a page fault — so the minimum is the least contaminated estimate.
/// The same reasoning as `bench_one` in `inference::layers`' decode bench.
const PASSES: usize = 3;

/// What to assume when the measurement could not be taken at all.
///
/// **Deliberately modest, and not a typical machine's bandwidth.**
/// [`measured_gbps`] returns `None` when the 256 MB buffer cannot be allocated
/// (the node is memory-starved) or the reading fell outside 1-2000 GB/s (the
/// measurement was disturbed) — either way not a node to advertise as capable.
/// A caller that wants "something rather than nothing" wants something *small*.
///
/// It was 50.0, chosen when a processor was priced at 15% of its roofline and
/// so produced 1.70 tok/s. Correcting that efficiency to the measured 0.75
/// (gotcha #428) would have turned the same 50.0 into **8.52 tok/s**, i.e. the
/// most constrained node on the network suddenly advertising itself as one of
/// the faster ones and attracting work it cannot do. The nominal moves with the
/// efficiency so the fallback keeps meaning what it meant.
pub const UNMEASURABLE_FALLBACK_GBPS: f32 = 10.0;

/// The best measurement so far. Outer `None`: never measured.
///
/// A `Mutex` rather than a `OnceLock` because the figure is allowed to IMPROVE:
/// see [`remeasure_keeping_the_best`].
static BEST: Mutex<Option<Option<f32>>> = Mutex::new(None);

/// Sustained read bandwidth in GB/s — the best measurement taken so far,
/// measuring on the first call.
///
/// `None` when the buffer could not be allocated — a machine short enough of
/// memory for that is not one to be handing extra work to — or when the reading
/// was disturbed out of any real range; the caller falls back to the previous
/// assumption rather than advertising a wrong figure.
pub fn measured_gbps() -> Option<f32> {
    let mut best = BEST.lock().unwrap_or_else(|e| e.into_inner());
    match *best {
        Some(v) => v,
        None => {
            let v = measure();
            *best = Some(v);
            #[cfg(test)]
            COLD_MEASUREMENTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            v
        }
    }
}

/// How many times [`measured_gbps`] has actually measured, rather than
/// answering from the cache.
///
/// Deliberately counts ONLY this function's cold path, not
/// [`remeasure_keeping_the_best`]: the cold path runs at most once in a
/// process, so a test can warm the cache and then assert the count never moves
/// again — which no amount of parallel test traffic can perturb. Counting every
/// measurement would make that assertion depend on what other tests happened to
/// be doing.
#[cfg(test)]
pub(crate) static COLD_MEASUREMENTS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Measure again and keep whichever figure is HIGHER.
///
/// Bandwidth is a property of the hardware, so the best observation is the
/// least contaminated one — the same argument [`PASSES`] already makes within a
/// single measurement, applied across time. The first measurement is taken on
/// the health monitor's first tick, whatever else the machine is doing at that
/// moment; a node that booted while a build or a browser was streaming memory
/// read low, and since gotcha #428 that figure is what every peer's scheduler
/// ranks it on for its whole run. Measured on the Proxmox node: 23.5 GB/s one
/// boot, 25.9 the next, ~10% apart for the same silicon.
///
/// The caller decides WHEN — the health monitor asks only while no inference
/// is in flight, since a measurement taken under a decode is a measurement of
/// the decode. Returns the figure now on record.
pub fn remeasure_keeping_the_best() -> Option<f32> {
    let fresh = measure();
    let mut best = BEST.lock().unwrap_or_else(|e| e.into_inner());
    let kept = best_of(best.flatten(), fresh);
    *best = Some(kept);
    kept
}

/// The higher of two measurements, treating "could not measure" as no
/// information rather than as zero.
fn best_of(previous: Option<f32>, fresh: Option<f32>) -> Option<f32> {
    match (previous, fresh) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, b) => b,
    }
}

/// Columns of the kernel probe's weight rows: a 4,096-wide hidden state, a
/// 7B-8B model's (Q4_K: 16 blocks, 2,304 bytes a row).
const PROBE_COLUMNS: usize = 4096;

/// `SWARMLLM_BANDWIDTH_PROBE=stream`: the scalar sum ([`measure_by_streaming`]),
/// read once.
fn streaming_probe_asked() -> bool {
    static STREAM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *STREAM.get_or_init(|| {
        std::env::var("SWARMLLM_BANDWIDTH_PROBE").is_ok_and(|v| v.trim() == "stream")
    })
}

fn measure() -> Option<f32> {
    if streaming_probe_asked() {
        return measure_by_streaming();
    }
    measure_by_decoding()
}

/// What this machine's decode kernel streams, GB/s: [`BUFFER_BYTES`] of Q4_K
/// rows, each dotted with one quantized activation as a one-row decode does,
/// at every width the decode calibrator would try, the fastest of [`PASSES`]
/// at the fastest width kept. One real row is quantized and copied down the
/// buffer — memory holds no less for repeating, and quantizing 256 MB would
/// cost seconds. `None` where the buffer cannot be had.
pub fn measure_by_decoding() -> Option<f32> {
    use candle_core::quantized::k_quants::{BlockQ4K, BlockQ8K, GgmlType};
    let physical = num_cpus::get_physical().max(1);
    let widths = crate::inference::cpu_pools::decode_candidates(physical, physical);
    let widest = widths.iter().copied().max().unwrap_or(1).max(1);
    let blocks_per_row = PROBE_COLUMNS / BlockQ4K::BLCK_SIZE;
    let row_bytes = blocks_per_row * std::mem::size_of::<BlockQ4K>();
    let signal: Vec<f32> = (0..PROBE_COLUMNS)
        .map(|i| (i as f32 * 0.37).sin())
        .collect();
    let mut one_row = vec![BlockQ4K::zeros(); blocks_per_row];
    BlockQ4K::from_float(&signal, &mut one_row);
    let mut activation = vec![BlockQ8K::zeros(); PROBE_COLUMNS / BlockQ8K::BLCK_SIZE];
    BlockQ8K::from_float(&signal, &mut activation);
    // One allocation per thread of the widest width, as the streaming probe:
    // a narrower width's threads each take every `width`-th of them.
    let rows_each = (BUFFER_BYTES / row_bytes / widest).max(1);
    let mut buffers: Vec<Vec<BlockQ4K>> = Vec::with_capacity(widest);
    for _ in 0..widest {
        let mut v: Vec<BlockQ4K> = Vec::new();
        // Refuse rather than abort, as the streaming probe does.
        if v.try_reserve_exact(rows_each * blocks_per_row).is_err() {
            return None;
        }
        for _ in 0..rows_each {
            v.extend_from_slice(&one_row);
        }
        buffers.push(v);
    }
    let total_bytes = (widest * rows_each * row_bytes) as f64;
    let mut best = f64::INFINITY;
    for &width in &widths {
        let width = width.max(1);
        for _ in 0..PASSES {
            let start = Instant::now();
            std::thread::scope(|s| {
                for first in 0..width {
                    let (buffers, activation) = (&buffers, &activation);
                    s.spawn(move || {
                        let mut acc = 0f32;
                        for buf in buffers.iter().skip(first).step_by(width) {
                            for row in buf.chunks_exact(blocks_per_row) {
                                acc += BlockQ4K::vec_dot(PROBE_COLUMNS, row, activation);
                            }
                        }
                        std::hint::black_box(acc);
                    });
                }
            });
            let secs = start.elapsed().as_secs_f64();
            if secs > 0.0 && secs < best {
                best = secs;
            }
        }
    }
    plausible_gbps(total_bytes, best)
}

/// GB/s from `bytes` read in `secs`, or `None` where that is outside anything
/// real: a disturbed measurement, not an extraordinary machine — report
/// nothing rather than something the swarm would route on.
fn plausible_gbps(bytes: f64, secs: f64) -> Option<f32> {
    if !secs.is_finite() || secs <= 0.0 {
        return None;
    }
    let gbps = bytes / secs / 1e9;
    (gbps.is_finite() && (1.0..=2000.0).contains(&gbps)).then_some(gbps as f32)
}

/// The scalar sum this module measured before the kernel probe (A/B
/// `SWARMLLM_BANDWIDTH_PROBE=stream`).
pub fn measure_by_streaming() -> Option<f32> {
    // The same width a decode runs at, so the figure ranks machines the way
    // running a model would rather than reporting a peak nothing achieves.
    let physical = num_cpus::get_physical().max(1);
    let threads = crate::inference::cpu_pools::decode_threads(physical, physical);
    let per_thread = BUFFER_BYTES / threads.max(1);
    // One allocation per thread, so the reads are spread across memory
    // controllers the way a real workload's are rather than contending on one
    // region.
    let mut buffers: Vec<Vec<u64>> = Vec::with_capacity(threads);
    for _ in 0..threads {
        let mut v: Vec<u64> = Vec::new();
        // Refuse rather than abort: a node too small for this is exactly the
        // node that must not be killed by a benchmark it did not ask for.
        if v.try_reserve_exact(per_thread / 8).is_err() {
            return None;
        }
        v.resize(per_thread / 8, 1);
        buffers.push(v);
    }
    let total_bytes = buffers.iter().map(|b| b.len() * 8).sum::<usize>() as f64;
    if total_bytes == 0.0 {
        return None;
    }

    let mut best = f64::INFINITY;
    for _ in 0..PASSES {
        let start = Instant::now();
        std::thread::scope(|s| {
            for buf in &buffers {
                s.spawn(move || {
                    // Sum rather than copy: a read-only stream is what a decode
                    // does to the weights, and it cannot be turned into a
                    // `memcpy` by the optimiser.
                    let mut acc = 0u64;
                    for chunk in buf.chunks(8) {
                        for &v in chunk {
                            acc = acc.wrapping_add(v);
                        }
                    }
                    std::hint::black_box(acc);
                });
            }
        });
        let secs = start.elapsed().as_secs_f64();
        if secs > 0.0 && secs < best {
            best = secs;
        }
    }
    plausible_gbps(total_bytes, best)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The measurement must produce a figure in a range a real machine can
    /// occupy. Anything outside it is a disturbed run, and the caller is better
    /// served by the old assumption than by a number the swarm would route on.
    #[test]
    fn reports_a_plausible_figure_for_this_machine() {
        let Some(gbps) = measured_gbps() else {
            return; // allocation refused; nothing to assert
        };
        assert!(
            (1.0..=2000.0).contains(&gbps),
            "implausible bandwidth {gbps} GB/s"
        );
    }

    /// Both probes read this machine within a range a real one occupies: the
    /// decode kernel's (the figure a node states) and the sum it replaced (the
    /// A/B, `SWARMLLM_BANDWIDTH_PROBE=stream`). A kernel optimised away would
    /// read past the range and be refused.
    #[test]
    fn the_kernel_probe_and_the_sum_both_read_this_machine() {
        for (name, probe) in [
            ("decode kernel", measure_by_decoding as fn() -> Option<f32>),
            ("scalar sum", measure_by_streaming),
        ] {
            let Some(gbps) = probe() else {
                continue; // allocation refused; nothing to assert
            };
            assert!(
                (1.0..=2000.0).contains(&gbps),
                "the {name} probe read an implausible {gbps} GB/s"
            );
        }
    }

    /// Cached: the second call must not re-run a 256 MB benchmark, which would
    /// otherwise be paid on every capability broadcast.
    #[test]
    fn the_measurement_is_taken_once() {
        // Assert the MECHANISM, not the clock. This used to allow the second
        // call 50 ms, standing in for "it did not re-measure" — but a real
        // measurement takes ~250 ms and a descheduled thread on a loaded
        // machine can lose 50 ms doing nothing at all, so the test failed
        // during a parallel run while the code was perfectly correct.
        let _warm = measured_gbps();
        let before = COLD_MEASUREMENTS.load(std::sync::atomic::Ordering::Relaxed);

        let first = measured_gbps();
        let second = measured_gbps();
        assert_eq!(first, second, "the figure must be stable");
        assert_eq!(
            COLD_MEASUREMENTS.load(std::sync::atomic::Ordering::Relaxed),
            before,
            "a warm call re-measured; it must come from the cache"
        );
    }

    /// A later, higher reading replaces a lower one; a later, lower reading
    /// does not — a node that booted busy recovers, a node that is busy NOW
    /// does not lose the figure it earned when idle.
    #[test]
    fn a_re_measurement_only_ever_raises_the_figure() {
        assert_eq!(best_of(Some(23.5), Some(25.9)), Some(25.9));
        assert_eq!(best_of(Some(25.9), Some(23.5)), Some(25.9));
    }

    /// "Could not measure" is no information, never zero: it neither replaces a
    /// real figure nor is invented in place of one.
    #[test]
    fn an_unmeasurable_pass_leaves_the_record_alone() {
        assert_eq!(best_of(Some(25.9), None), Some(25.9));
        assert_eq!(best_of(None, Some(25.9)), Some(25.9));
        assert_eq!(best_of(None, None), None);
    }

    /// The re-measure and the cached read agree afterwards: whatever the
    /// re-measure kept is what the next `measured_gbps` returns.
    #[test]
    fn a_re_measurement_is_what_later_reads_return() {
        let kept = remeasure_keeping_the_best();
        assert_eq!(measured_gbps(), kept);
        if let Some(v) = kept {
            assert!(
                (1.0..=2000.0).contains(&v),
                "implausible bandwidth {v} GB/s"
            );
        }
    }
}
