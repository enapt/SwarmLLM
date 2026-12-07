//! The processor speed probe, both ways, in one binary (#493, #560 K3): what this
//! machine's decode kernel streams (`mem_bandwidth::measure_by_decoding`, the
//! figure a node now states its processor by) beside the scalar sum it replaced
//! (`measure_by_streaming`), each the best of `ROUNDS` runs, and the 7B speed each
//! implies at the processor efficiency in `vram::estimate_tokens_per_sec_7b`.
//! Compare with a measured decode (`prefill_bench`'s 7B at the decode width) on an
//! IDLE machine — a live node beside it measures the node.
//!
//! ```bash
//! cargo build --release --no-default-features --features dev --example decode_probe
//! ROUNDS=5 ./target/release/examples/decode_probe
//! ```
use swarmllm::inference::mem_bandwidth::{measure_by_decoding, measure_by_streaming};
use swarmllm::model::auto_manage::vram::{estimate_tokens_per_sec_7b, MODEL_SIZE_7B_Q4_GB};

/// One way of reading the machine's memory.
type Probe = fn() -> Option<f32>;

/// The highest of `rounds` readings: every error in a reading is additive.
fn best_of(rounds: usize, probe: Probe) -> Option<f32> {
    (0..rounds)
        .filter_map(|_| probe())
        .fold(None, |best, v| Some(best.map_or(v, |b: f32| b.max(v))))
}

fn main() {
    let rounds = std::env::var("ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5usize);
    println!(
        "physical cores {}, logical {}",
        num_cpus::get_physical(),
        num_cpus::get()
    );
    let probes: [(&str, Probe); 2] = [
        ("decode kernel", measure_by_decoding),
        ("scalar stream", measure_by_streaming),
    ];
    for (name, probe) in probes {
        match best_of(rounds, probe) {
            Some(gbps) => println!(
                "{name}: {gbps:.1} GB/s; a 7B Q4 ({MODEL_SIZE_7B_Q4_GB} GB) streamed at it: {:.2} tok/s; \
                 stated at the processor efficiency: {:.2} tok/s",
                gbps / MODEL_SIZE_7B_Q4_GB,
                estimate_tokens_per_sec_7b(gbps, false)
            ),
            None => println!("{name}: could not measure"),
        }
    }
}
