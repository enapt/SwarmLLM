//! Times prompt processing and decode on a REAL model loaded from its shard
//! directory, with no daemon, no network and no scheduler in the way.
//!
//! Attention changes are easy to measure wrongly: a microbenchmark of one op
//! says nothing about a forward pass that is dominated by allocation and
//! memory traffic, and a full daemon run buries the signal under chunking
//! policy, batching and the API. This sits in between — the same
//! `SplitModel::forward` production uses, driven directly.
//!
//! ```bash
//! SWARM_BENCH_MODEL=~/.local/share/swarmllm-test-models/llama-3.2-3b-instruct-q4-k-m \
//!   RAYON_NUM_THREADS=4 \
//!   cargo run --release --no-default-features --features dev --example prefill_bench
//! ```
//!
//! Set `SWARMLLM_PROFILE=1` for the per-stage breakdown, `SWARM_BENCH_PROMPT`
//! for the prompt length in tokens (default 896), `SWARM_BENCH_DECODE` for
//! how many tokens to generate afterwards (default 32) and
//! `SWARM_BENCH_CONTEXT` for the context the model serves (a node's
//! `inference.max_seq_len_override`; default the shipped 8192),
//! `SWARM_BENCH_GPU_LAYERS=N` for a card/processor split (the range's first N
//! layers on the card, as `--gpu-layers N` gives a worker). The prompt's
//! cache is reserved whole, as a worker reserves an admitted prompt;
//! `SWARM_BENCH_RESERVE=0` grows it a quantum at a time instead.
//! `SWARM_BENCH_SPEC_WIDTHS=1,2,4,8` prices a K-row forward against a 1-row
//! one at the same cache depth; `SWARM_BENCH_SPEC_ALL_ROWS=1` makes it a
//! check's forward (logits at every row, as a draft tree's growth reads), and
//! `SWARM_BENCH_SPEC_IDS=mixed` gives every row a token of its own: a model of
//! experts reads other experts for each row, and rows all of one token hide it.
//! `SWARM_BENCH_SPEC_ROUND=1` times a check ROUND's parts apart — the forward,
//! the kept rows' logits read back and picked on the host, the cache taken
//! back to `SWARM_BENCH_SPEC_KEEP` rows (default 1; a recurrent model replays
//! them) — beside a plain step's.
//! `SWARM_BENCH_CHUNK=128` reads the prompt in chunks the way a node's prefill
//! pacer does — compare a node against the bench with it set, since one
//! forward over the whole prompt is a different attention shape.
//! `SWARM_BENCH_SPEC_TREE=1` adds the same K rows as a tree of guesses (#134),
//! `SWARM_BENCH_LAYERS=0-14` loads one segment of a split (a split's head,
//! whose tree check is a forward like this), and `SWARM_BENCH_GROW=64,8` times
//! a drafter growing a tree of 64 rows 8 at a time, its rows ranked on the
//! host against where its logits are (`SWARMLLM_TREE_RANK`);
//! `SWARM_BENCH_GROW_TEMP=0.7` grows it as a SAMPLED reply does — that
//! temperature, the API's default top-k and top-p, the request's shared noise.
//!
//! **Min of N, not mean** — see the note on `bench` in
//! `src/inference/layers/mod.rs`. Every source of error here is additive, so
//! the minimum is the least contaminated estimate.

use std::path::{Path, PathBuf};
use std::time::Instant;

use candle_core::{Device, Tensor};
use swarmllm::inference::split::{KvCacheStore, SplitModel};
use swarmllm_types::{ModelManifest, ShardTensorEntry};

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Load every layer of a model from its shard directory, exactly as a node
/// holding the whole model does.
fn load(model_dir: &Path) -> anyhow::Result<SplitModel> {
    swarmllm::inference::split::ensure_gguf_header(model_dir)
        .map_err(|e| anyhow::anyhow!("gguf header: {e}"))?;
    let manifest: ModelManifest =
        serde_json::from_slice(&std::fs::read(model_dir.join("manifest.json"))?)?;

    // `SWARM_BENCH_LAYERS=0-14` loads one segment of a split, as a node holding
    // that part does: the first returns hidden states, not logits. It needs only
    // the parts holding those layers (a node holding 8 of a 30B-A3B's 34 can
    // time its own segment); the whole model needs every part.
    let layers = manifest.num_layers as usize;
    let (start, end) = match std::env::var("SWARM_BENCH_LAYERS") {
        Ok(range) => {
            let (a, b) = range
                .split_once('-')
                .ok_or_else(|| anyhow::anyhow!("SWARM_BENCH_LAYERS is start-end"))?;
            (
                a.trim().parse::<usize>()?,
                b.trim().parse::<usize>()?.min(layers),
            )
        }
        Err(_) => (0, layers),
    };
    anyhow::ensure!(start < end, "SWARM_BENCH_LAYERS names no layers");
    let needed = |s: &swarmllm_types::ShardInfo| {
        let (a, b) = (s.layer_range.0 as usize, s.layer_range.1 as usize);
        (a < end && b > start) || (end == layers && a >= layers)
    };

    let mut shard_files: Vec<(u32, PathBuf)> = Vec::new();
    let mut missing = Vec::new();
    for shard in manifest.shards.iter().filter(|s| needed(s)) {
        let path = model_dir.join(format!("shard_{:03}.bin", shard.index));
        if path.exists() {
            shard_files.push((shard.index, path));
        } else {
            missing.push(shard.index);
        }
    }
    shard_files.sort_by_key(|(i, _)| *i);
    anyhow::ensure!(
        missing.is_empty(),
        "layers {start}-{end} need parts {missing:?}, not in {}",
        model_dir.display()
    );

    let tensor_entries: Vec<Vec<ShardTensorEntry>> = shard_files
        .iter()
        .map(|(idx, _)| {
            manifest
                .shards
                .iter()
                .find(|s| s.index == *idx)
                .map(|s| s.tensors.clone())
                .unwrap_or_default()
        })
        .collect();

    // `SWARM_BENCH_DEVICE=cuda` picks the auto-detecting loader, which is what
    // a GPU node uses; anything else pins the CPU one. Explicit rather than
    // auto-detected: a benchmark that silently changes device between runs is
    // worse than one that refuses.
    let want_gpu = std::env::var("SWARM_BENCH_DEVICE").as_deref() == Ok("cuda");
    let load = if want_gpu {
        SplitModel::load_from_shards
    } else {
        SplitModel::load_from_shards_cpu
    };
    load(
        model_dir,
        shard_files,
        &tensor_entries,
        manifest.total_size_bytes,
        start,
        end,
        start == 0,
        end == layers,
    )
    .map_err(|e| anyhow::anyhow!("load: {e}"))
}

fn main() -> anyhow::Result<()> {
    // A node's forward runs INSIDE a pool (`cpu_pools::in_phase_pool`'s
    // `install`), so each kernel's parallel pass is started by one of the
    // pool's own threads, which then works on it too. Called from this main
    // thread instead, every pass is handed to the pool and the caller sleeps
    // until it is done — a cost per pass a node never pays, and a decode step
    // makes several a layer. `SWARM_BENCH_CALLER=outside` keeps that old shape.
    // At 4 threads it made no difference (2026-12-09, ABBA, min of 3: Qwen3-30B-A3B
    // Q2_K 40.6-41.2 inside vs 40.9-41.1 ms a token outside, Qwen2.5-Coder-7B
    // 109.8-110.2 vs 110.1-111.6) — the vendored pool spins before it sleeps —
    // so figures measured before stand; a wider pool may differ (`attn_bench`).
    if std::env::var("SWARM_BENCH_CALLER").as_deref() == Ok("outside") {
        return run_bench();
    }
    // The forward itself runs on the node's own decode pool
    // (`cpu_pools::in_phase_pool`), so whatever that pool's threads are set up
    // with — the weight prefetch, #559 — comes from the node's switches
    // (`SWARMLLM_REPACK_PREFETCH=0` is its off arm), never from this pool
    // (gotcha #1298: a knob here measured two identical builds).
    rayon::ThreadPoolBuilder::new()
        .num_threads(rayon::current_num_threads())
        .build()?
        .install(run_bench)
}

fn run_bench() -> anyhow::Result<()> {
    // `RUST_LOG=info` shows what the library reports (the graph module's captures).
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .try_init();
    // As a model worker does: a load on the processor repacks its k-quant weights
    // four rows at a time (#559) — `SWARMLLM_CPU_REPACK=0` is the A/B.
    swarmllm::inference::split::repack_processor_weights_here();
    // And as it does on a Mac: its graphics read the prompt, unless `SWARMLLM_APPLE_GRAPHICS=0`.
    #[cfg(target_os = "macos")]
    swarmllm::inference::apple_graphics::open_for_this_process(None);
    let dir = std::env::var("SWARM_BENCH_MODEL").map_err(|_| {
        anyhow::anyhow!("set SWARM_BENCH_MODEL to a model directory holding every shard")
    })?;
    let model_dir = PathBuf::from(shellexpand(&dir));
    let prompt_tokens = env_usize("SWARM_BENCH_PROMPT", 896);
    let decode_tokens = env_usize("SWARM_BENCH_DECODE", 32);
    // `SWARM_BENCH_BEST=40`: how many of a decoded row's highest scores are
    // read, as a node's draw with that `top_k` says (1: greedy; 0: the row).
    let best = Some(env_usize("SWARM_BENCH_BEST", 40)).filter(|&k| k > 0);
    let reps = env_usize("SWARM_BENCH_REPS", 3);
    // `SWARM_BENCH_CONTEXT=N` serves an N-token context, as
    // `inference.max_seq_len_override` does on a node — what an agent user sets
    // to make room for a long prompt. Without it the model gets the shipped
    // default (8192), and a longer prompt is refused for length, not memory.
    if let Some(cap) = std::env::var("SWARM_BENCH_CONTEXT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        swarmllm::inference::split::MAX_SEQ_LEN_OVERRIDE
            .store(cap, std::sync::atomic::Ordering::Relaxed);
        println!("context override: {cap} tokens");
    }
    // `SWARM_BENCH_GPU_LAYERS=N` puts the range's first N layers on the card and
    // the rest on the processor, as a worker spawned with `--gpu-layers N` does —
    // the card/processor split a node makes for a range its card cannot hold.
    if let Some(n) = std::env::var("SWARM_BENCH_GPU_LAYERS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        swarmllm::inference::split::GPU_LAYER_LIMIT.store(n, std::sync::atomic::Ordering::Relaxed);
        println!("card layers: {n}, the rest on the processor");
    }

    // `SWARM_BENCH_LOADS=N` times N loads and stops (#424 step 3); with
    // `RUST_LOG=info` each prints its `DIAG: split load timed` line (reads
    // against the rest). `SWARM_BENCH_COLD=1` first asks the kernel to drop the
    // model's files from its page cache, so each load reads the disk — under
    // WSL2 the host may still hold the disk image's pages, so say which.
    if let Some(loads) = std::env::var("SWARM_BENCH_LOADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        let cold = std::env::var("SWARM_BENCH_COLD").as_deref() == Ok("1");
        let mut times = Vec::with_capacity(loads);
        for i in 0..loads {
            if cold {
                drop_from_page_cache(&model_dir)?;
            }
            let t = Instant::now();
            let mut model = load(&model_dir)?;
            let secs = t.elapsed().as_secs_f64();
            println!(
                "load {i}: {secs:.3} s (device={}, cold={cold}, pinned chunks so far={})",
                if model.device().is_cuda() {
                    "cuda"
                } else {
                    "cpu"
                },
                candle_core::quantized::pinned_load_chunks()
            );
            // `SWARM_BENCH_FINGERPRINT=1`: one forward of 16 fixed tokens after
            // the load — the last row's pick and its logits' sum as bits, so two
            // ways of loading the same weights can be compared in one binary.
            if std::env::var("SWARM_BENCH_FINGERPRINT").as_deref() == Ok("1") {
                let ids: Vec<i64> = (0..16).map(|i| 100 + 37 * i).collect();
                let input = Tensor::from_vec(ids, &[1, 16], &Device::Cpu)?;
                let store = KvCacheStore::new(std::time::Duration::from_secs(60));
                let logits = model
                    .forward(&input, 0, &store, "fingerprint")
                    .map_err(|e| anyhow::anyhow!("fingerprint: {e}"))?;
                let vocab = *logits.dims().last().unwrap_or(&1);
                let logits = logits
                    .to_device(&Device::Cpu)?
                    .to_dtype(candle_core::DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let row = &logits[logits.len() - vocab..];
                let pick = row
                    .iter()
                    .enumerate()
                    .fold((0, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b })
                    .0;
                let sum: f64 = row.iter().map(|&v| v as f64).sum();
                println!("fingerprint: pick {pick}, sum bits {:016x}", sum.to_bits());
            }
            drop(model);
            times.push(secs);
        }
        times.sort_by(f64::total_cmp);
        println!(
            "loads: min {:.3} s, median {:.3} s of {loads}",
            times[0],
            times[times.len() / 2]
        );
        return Ok(());
    }

    println!("loading {}", model_dir.display());
    let t = Instant::now();
    let mut model = load(&model_dir)?;
    // Report the device the model ACTUALLY loaded onto, never the one that was
    // asked for. A binary built without the CUDA features answers a `cuda`
    // request by silently loading on the CPU, and a benchmark that echoes the
    // request back reads as a GPU result while measuring a processor — which
    // is exactly what happened here once, producing numbers 50x off before the
    // mismatch with an earlier run gave it away.
    let on_gpu = model.device().is_cuda();
    println!(
        "device={} (requested {})",
        if on_gpu { "CUDA" } else { "CPU" },
        std::env::var("SWARM_BENCH_DEVICE").unwrap_or_else(|_| "cpu".into())
    );
    if std::env::var("SWARM_BENCH_DEVICE").as_deref() == Ok("cuda") && !on_gpu {
        anyhow::bail!(
            "asked for CUDA and got CPU — this binary has no GPU support compiled in \
             (build with `--features flash-attn`) or no device was available. Refusing to \
             report processor timings as GPU ones."
        );
    }
    println!(
        "loaded {} layers in {:.1}s, threads={} ({}), repacked weights={}\n",
        model.total_layers,
        t.elapsed().as_secs_f64(),
        rayon::current_num_threads(),
        if rayon::current_thread_index().is_some() {
            "forward inside a pool, as a node runs it"
        } else {
            "forward from outside the pool"
        },
        candle_core::quantized::repack::repacked_summary()
    );
    // A node's idle worker records every step shape on the card before a reply
    // needs it, and a reply leaves a shape's first graph to that recording
    // (#357 (d)) — so a bench that never records times every step UNCAPTURED,
    // which no node runs (Gemma 2 2B at 4,096: 96-98 tok/s against the node's
    // 109-110, 2026-11-25). `SWARM_BENCH_RECORD_AHEAD=0` times the uncaptured
    // steps, e.g. to count what a fusion saves without graphs.
    if std::env::var("SWARM_BENCH_RECORD_AHEAD").as_deref() != Ok("0") {
        let t = Instant::now();
        let store = KvCacheStore::new(std::time::Duration::from_secs(60));
        let recorded =
            swarmllm::inference::model_worker::record_step_shapes_ahead(&mut model, &store)
                .map_err(|e| anyhow::anyhow!("recording the step shapes ahead: {e}"))?;
        println!(
            "recorded {recorded} step shape(s) ahead, as an idle worker does, in {:.1}s\n",
            t.elapsed().as_secs_f64()
        );
    }

    // Token ids are arbitrary — the arithmetic per position does not depend on
    // which token it is, only on how many there are. Keep them well inside any
    // vocabulary and away from 0 so no path treats them as padding.
    let ids: Vec<i64> = (0..prompt_tokens)
        .map(|i| (i % 20_000 + 100) as i64)
        .collect();
    let input = Tensor::from_vec(ids.clone(), &[1, prompt_tokens], &Device::Cpu)?;

    let device = model.device().clone();
    let mut best_prefill = f64::INFINITY;
    let mut best_decode = f64::INFINITY;
    for rep in 0..reps {
        // A fresh store per rep: reusing one would let the prefix cache serve
        // the second run and measure a lookup instead of a prefill.
        let store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let req = format!("bench-{rep}");
        // A worker reserves an admitted prompt's whole cache — prompt plus
        // reply — before the prompt pass, so it is one allocation per layer
        // (`KvCacheStore::set_reserved_positions`, FUTURE_WORK #32). Without it
        // the cache grows a quantum at a time, a fresh card allocation per
        // step, and on a host whose fresh allocations have slowed with uptime
        // (#146) that growth, not the forward, is what a long prompt measures.
        // `SWARM_BENCH_RESERVE=0` measures the growth on purpose.
        if std::env::var("SWARM_BENCH_RESERVE").as_deref() != Ok("0") {
            store.set_reserved_positions(&req, prompt_tokens + decode_tokens);
        }

        let t = Instant::now();
        // `SWARM_BENCH_CHUNK=N` reads the prompt N tokens at a time, the way a
        // node's prefill pacer serves it (up to 128). One forward over the
        // whole prompt is a different attention shape — every query against a
        // growing cache is what a node pays — so compare a node to this with
        // the chunk set.
        let chunk = env_usize("SWARM_BENCH_CHUNK", prompt_tokens).max(1);
        let mut logits = None;
        for start in (0..prompt_tokens).step_by(chunk) {
            let n = chunk.min(prompt_tokens - start);
            let part = input.narrow(1, start, n)?;
            logits = Some(
                model
                    .forward(&part, start, &store, &req)
                    .map_err(|e| anyhow::anyhow!("prefill: {e}"))?,
            );
        }
        // CUDA work is enqueued, not executed, by the time `forward` returns.
        // Without this the timer measures how long it takes to SUBMIT the
        // forward pass — which on a first attempt reported 3977 tok/s of
        // prompt processing, about 23 TFLOPS on a laptop 3070, i.e. obvious
        // nonsense that would have gone straight into a README. CPU timings
        // never needed it because CPU ops are synchronous.
        sync(&device);
        let prefill = t.elapsed().as_secs_f64();
        best_prefill = best_prefill.min(prefill);
        drop(logits);
        // The most f16 elements one dequantization made during the prompt —
        // proof of which route an f16 A/B took: the WHOLE largest weight on the
        // cuBLAS route at `SWARMLLM_F16_WEIGHT_BLOCK_MB=0`, one block of its
        // rows otherwise, 0 where MMQ ran every product. Counted per thread, so
        // it reads only a forward on this thread: a model held whole on the
        // card (`cpu_pools::in_phase_pool` runs one with no processor layers
        // in place).
        #[cfg(feature = "candle-cuda")]
        println!(
            "          largest f16 dequantization: {} elements",
            candle_core::quantized::cuda::take_most_f16_dequantized_on_this_thread()
        );

        // `SWARM_BENCH_BATCH=N` decodes N independent slots per step through
        // `forward_batch`, which is what a node serving N users does. Reported
        // as AGGREGATE tokens per second, so perfect batching would keep it
        // rising with N and no batching at all would leave it flat.
        //
        // Isolated from the daemon on purpose: a flat aggregate curve was
        // recorded in FUTURE_WORK with no cause established, and the scheduler,
        // admission and IPC all sit between a real request and this call.
        let batch = env_usize("SWARM_BENCH_BATCH", 1).max(1);
        let reqs: Vec<String> = (0..batch).map(|b| format!("{req}-slot{b}")).collect();
        // Each slot gets a DIFFERENT prompt length, because that is what
        // concurrent users have: four people mid-chat are at four different
        // positions with four different histories, and they drift further apart
        // with every word. An equal-length batch is the one shape real traffic
        // never takes, and benchmarking it is how a batched path that never
        // engaged in production still looked fine here — measured on a live
        // node as 0 batched forwards against 156 sequential.
        //
        // `SWARM_BENCH_EQUAL_LEN=1` restores the old equal-length batch, which
        // is the control: it is the shape that fused before as well as after,
        // so a change that only helps the ragged case must leave it alone.
        let ragged = std::env::var("SWARM_BENCH_EQUAL_LEN").as_deref() != Ok("1");
        // Stagger by a decent fraction of the prompt so the histories are
        // genuinely unequal rather than differing by a token or two.
        let slot_len = |b: usize| -> usize {
            if ragged && batch > 1 {
                prompt_tokens - (b * prompt_tokens) / (2 * batch)
            } else {
                prompt_tokens
            }
        };
        if batch > 1 {
            for (b, r) in reqs.iter().enumerate() {
                let n = slot_len(b);
                let slot_input = Tensor::from_vec(ids[..n].to_vec(), &[1, n], &Device::Cpu)?;
                model
                    .forward(&slot_input, 0, &store, r)
                    .map_err(|e| anyhow::anyhow!("batch prefill: {e}"))?;
            }
            sync(&device);
            println!(
                "  batch={batch} slot prompt lengths {:?}{}",
                (0..batch).map(slot_len).collect::<Vec<_>>(),
                if ragged {
                    " (ragged — as real traffic is)"
                } else {
                    " (equal — control)"
                }
            );
        }
        let t = Instant::now();
        for step_i in 0..decode_tokens {
            let step = Tensor::from_vec(vec![7i64], &[1, 1], &Device::Cpu)?;
            if batch == 1 {
                let logits = model
                    .reading_the_best(best, |model| {
                        model.forward(&step, prompt_tokens + step_i, &store, &req)
                    })
                    .map_err(|e| anyhow::anyhow!("decode: {e}"))?;
                drop(logits);
            } else {
                // Every slot advances from its OWN prompt length, so positions
                // and cache lengths both differ across the batch.
                let items: Vec<swarmllm::inference::split::BatchItem<'_>> = reqs
                    .iter()
                    .enumerate()
                    .map(|(b, r)| swarmllm::inference::split::BatchItem {
                        input: &step,
                        index_pos: slot_len(b) + step_i,
                        request_id: r,
                    })
                    .collect();
                let outs = model
                    .forward_batch(&items, &store)
                    .map_err(|e| anyhow::anyhow!("batched decode: {e}"))?;
                drop(outs);
            }
        }
        sync(&device);
        // Per-step wall time divided by the tokens produced in that step.
        let decode = t.elapsed().as_secs_f64() / (decode_tokens * batch) as f64;
        best_decode = best_decode.min(decode);

        let occ = store.occupancy();
        println!(
            "  rep {rep}: prefill {:.2}s ({:.1} tok/s)   decode {:.1} ms/token",
            prefill,
            prompt_tokens as f64 / prefill,
            decode * 1000.0
        );
        // ONE request's KV cache. The interesting number is how far
        // `allocated` sits above `used`: candle reserves the whole context
        // window on the first append, so a short conversation costs the same
        // as a full-length one.
        println!(
            "          KV cache: {} entries, {:.0} MB allocated, {:.0} MB used ({:.0}% utilisation), {} positions",
            occ.entries,
            occ.allocated_bytes as f64 / 1e6,
            occ.used_bytes as f64 / 1e6,
            occ.utilisation() * 100.0,
            occ.tokens,
        );
    }

    println!(
        "\nBEST prompt processing  {:>8.2} tok/s   ({prompt_tokens} tokens in {:.2}s)",
        prompt_tokens as f64 / best_prefill,
        best_prefill
    );
    println!(
        "BEST decode             {:>8.2} tok/s   ({:.1} ms/token at ~{} KV)",
        1.0 / best_decode,
        best_decode * 1000.0,
        prompt_tokens + decode_tokens / 2
    );

    if let Ok(widths) = std::env::var("SWARM_BENCH_SPEC_WIDTHS") {
        spec_width_sweep(&mut model, &device, &widths, prompt_tokens, decode_tokens)?;
    }
    if let Ok(shapes) = std::env::var("SWARM_BENCH_JOINT") {
        joint_checks(&mut model, &device, &shapes, prompt_tokens)?;
    }
    if let Ok(grow) = std::env::var("SWARM_BENCH_GROW") {
        tree_growth(&mut model, &device, &grow, prompt_tokens)?;
    }
    if let Ok(spec) = std::env::var("SWARM_BENCH_LATE_SHAPE") {
        late_shape(&mut model, &device, &spec, prompt_tokens)?;
    }
    Ok(())
}

/// `SWARM_BENCH_JOINT=2x3,2x5,4x3`: what a check of `rows` rows for each of `replies`
/// replies takes in ONE pass (`forward_batch`, every reply at one position: the one
/// shape of several rows it takes), beside one reply's check of as many rows and a
/// plain step of all of them (FUTURE_WORK #790). Each forward is taken back, so every
/// arm reads the same history. The score of the last row alone, in every arm.
fn joint_checks(
    model: &mut SplitModel,
    device: &Device,
    shapes: &str,
    prompt_tokens: usize,
) -> anyhow::Result<()> {
    let shapes: Vec<(usize, usize)> = shapes
        .split(',')
        .filter_map(|s| s.trim().split_once('x'))
        .map(|(b, w)| Ok((b.parse()?, w.parse()?)))
        .collect::<anyhow::Result<_>>()?;
    let most = shapes.iter().map(|s| s.0).max().unwrap_or(0);
    let store = KvCacheStore::new(std::time::Duration::from_secs(600));
    let reqs: Vec<String> = (0..most).map(|b| format!("joint-{b}")).collect();
    let ids: Vec<i64> = (0..prompt_tokens).map(|i| (i % 20000) as i64 + 1).collect();
    let input = Tensor::from_vec(ids, &[1, prompt_tokens], &Device::Cpu)?;
    for r in &reqs {
        store.set_reserved_positions(r, prompt_tokens + 64);
        model
            .forward(&input, 0, &store, r)
            .map_err(|e| anyhow::anyhow!("joint prompt: {e}"))?;
    }
    sync(device);
    let key = model.kv_model_key().to_string();
    let mut timed = |replies: usize, rows: usize| -> anyhow::Result<f64> {
        let step = Tensor::from_vec(spec_row_ids(prompt_tokens, rows), &[1, rows], &Device::Cpu)?;
        let items: Vec<swarmllm::inference::split::BatchItem<'_>> = reqs[..replies]
            .iter()
            .map(|r| swarmllm::inference::split::BatchItem {
                input: &step,
                index_pos: prompt_tokens,
                request_id: r,
            })
            .collect();
        let t = Instant::now();
        let out = model
            .forward_batch(&items, &store)
            .map_err(|e| anyhow::anyhow!("joint check: {e}"))?;
        sync(device);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        drop(out);
        for r in &reqs[..replies] {
            store
                .truncate_request_to(&key, r, prompt_tokens)
                .map_err(|e| anyhow::anyhow!("joint take-back: {e}"))?;
        }
        sync(device);
        Ok(ms)
    };
    println!("\nJOINT CHECKS at {prompt_tokens} positions, best ms of each");
    for (replies, rows) in shapes {
        let (mut joint, mut alone, mut step) = (f64::MAX, f64::MAX, f64::MAX);
        for _ in 0..env_usize("SWARM_BENCH_SPEC_REPS", 24) {
            joint = joint.min(timed(replies, rows)?);
            alone = alone.min(timed(1, rows)?);
            step = step.min(timed(replies, 1)?);
        }
        println!(
            "  {replies} replies x {rows} rows: in one pass {joint:.1}   one after another {:.1} \
             ({alone:.1} each)   a plain step of {replies} {step:.1}",
            alone * replies as f64
        );
    }
    Ok(())
}

/// `SWARM_BENCH_LATE_SHAPE=4x520,2,2`: a split head's life as the stream lived it on
/// 2026-10-26 (FUTURE_WORK #357) — `N` forwards of `W` rows, each taken back by a
/// varying number of rows as a stream's restarts take it back, then forwards of the
/// later widths, the first of each a shape this worker has never run. Every forward is
/// timed to the card's finish; the slow ones are printed. Four rig workers each stalled
/// 10-59 s on their first 2-row forward after ~520 of 4-5 rows. `RUST_LOG=info` shows
/// the graph module's report, which the closing forward (after `REPORT_EVERY`) prompts.
fn late_shape(
    model: &mut SplitModel,
    device: &Device,
    spec: &str,
    prompt_tokens: usize,
) -> anyhow::Result<()> {
    let bad = || anyhow::anyhow!("SWARM_BENCH_LATE_SHAPE is WxN,L[,L…] (e.g. 4x520,2)");
    let (head, tail) = spec.split_once(',').ok_or_else(bad)?;
    let (w, n) = head.split_once('x').ok_or_else(bad)?;
    let (w, n): (usize, usize) = (w.parse()?, n.parse()?);
    let late: Vec<usize> = tail
        .split(',')
        .map(|l| l.trim().parse())
        .collect::<Result<_, _>>()?;
    let store = KvCacheStore::new(std::time::Duration::from_secs(600));
    let req = "late-shape".to_string();
    let ids: Vec<i64> = (0..prompt_tokens).map(|i| (i % 20000) as i64 + 1).collect();
    let input = Tensor::from_vec(ids, &[1, prompt_tokens], &Device::Cpu)?;
    model
        .forward(&input, 0, &store, &req)
        .map_err(|e| anyhow::anyhow!("late shape prompt: {e}"))?;
    sync(device);
    let key = model.kv_model_key().to_string();
    let mut pos = prompt_tokens;
    let forward = |model: &mut SplitModel, pos: &mut usize, k: usize| -> anyhow::Result<f64> {
        let step = Tensor::from_vec(vec![7i64; k], &[1, k], &Device::Cpu)?;
        let t = Instant::now();
        let out = model
            .forward(&step, *pos, &store, &req)
            .map_err(|e| anyhow::anyhow!("late shape forward: {e}"))?;
        sync(device);
        drop(out);
        *pos += k;
        Ok(t.elapsed().as_secs_f64() * 1e3)
    };
    let started = Instant::now();
    let mut times = Vec::with_capacity(n);
    for i in 0..n {
        times.push(forward(model, &mut pos, w)?);
        // A refused guess takes the cache back to what was kept (0..=W-1 of the W
        // rows); a reply past 400 tokens starts over, as the rig's next reply did.
        let kept = i % w;
        let keep_to = if pos - prompt_tokens > 400 {
            prompt_tokens
        } else {
            pos - w + kept + 1
        };
        store
            .truncate_request_to(&key, &req, keep_to)
            .map_err(|e| anyhow::anyhow!("late shape rewind: {e}"))?;
        pos = keep_to;
    }
    let mut sorted = times.clone();
    sorted.sort_by(f64::total_cmp);
    println!(
        "\nLATE SHAPE: {n} forwards of {w} rows in {:.1} s — median {:.2} ms, max {:.2} ms, \
         over 100 ms: {}",
        started.elapsed().as_secs_f64(),
        sorted[n / 2],
        sorted[n - 1],
        times.iter().filter(|&&t| t > 100.0).count()
    );
    for (i, t) in times.iter().enumerate().filter(|(_, t)| **t > 100.0) {
        println!("  forward {i} of {w} rows: {t:.1} ms");
    }
    for &l in &late {
        let t = forward(model, &mut pos, l)?;
        println!("  then {l} rows at position {}: {t:.1} ms", pos - l);
    }
    // One more after the graph module's report period, so its report line prints.
    std::thread::sleep(std::time::Duration::from_secs(61));
    let t = forward(model, &mut pos, w)?;
    println!("  {w} rows again after 61 s idle: {t:.1} ms");
    Ok(())
}

/// `SWARM_BENCH_GROW=rows,per_step`: what a drafter's tree costs to grow
/// (`SplitModel::draft_tree_after`, the call a split's round waits for after
/// a missed seed, #134) — from nothing, and from a seed of that size (the call
/// grown beside a check starts by reading one). Each is timed with the rows
/// ranked on the host (`SWARMLLM_TREE_RANK=host`) and where they are,
/// interleaved, min of `SWARM_BENCH_SPEC_REPS`. Needs a whole model (a
/// drafter): the growth reads logits.
fn tree_growth(
    model: &mut SplitModel,
    device: &Device,
    grow: &str,
    prompt_tokens: usize,
) -> anyhow::Result<()> {
    use swarmllm::inference::draft_tree::GrownTree;
    use swarmllm::inference::split::TreeGrowth;
    let mut parts = grow.split(',').map(|p| p.trim().parse::<usize>());
    let (Some(Ok(rows)), Some(Ok(per_step))) = (parts.next(), parts.next()) else {
        anyhow::bail!("SWARM_BENCH_GROW is rows,per_step");
    };
    let store = KvCacheStore::new(std::time::Duration::from_secs(600));
    let req = "grow".to_string();
    let ids: Vec<i64> = (0..prompt_tokens).map(|i| (i % 20000) as i64 + 1).collect();
    let input = Tensor::from_vec(ids, &[1, prompt_tokens], &Device::Cpu)?;
    model
        .forward(&input, 0, &store, &req)
        .map_err(|e| anyhow::anyhow!("growth prefill: {e}"))?;
    sync(device);
    // Greedy by default, as the 10-21 real-link runs; `SWARM_BENCH_GROW_TEMP`
    // grows a sampled reply's tree, each row drawn with the shared noise —
    // ranked on the card for its top k, or read back whole on the host.
    let temperature: f32 = std::env::var("SWARM_BENCH_GROW_TEMP")
        .ok()
        .and_then(|t| t.parse().ok())
        .unwrap_or(0.0);
    let sampling = swarmllm::types::SamplingParams {
        temperature,
        ..Default::default()
    };
    let noise =
        (temperature > 0.0).then(|| swarmllm::inference::coupled_noise::CoupledNoise::new(0x5A3F));
    let mut grow_once = |seed: &GrownTree, rows: usize| -> anyhow::Result<(f64, GrownTree)> {
        let t = Instant::now();
        let grown = model
            .draft_tree_after(
                &store,
                &req,
                prompt_tokens,
                &[7],
                TreeGrowth {
                    seed,
                    rows,
                    per_step,
                    grow_for: None,
                },
                &sampling,
                &[],
                noise.as_ref(),
                512,
            )
            .map_err(|e| anyhow::anyhow!("grow: {e}"))?;
        sync(device);
        Ok((t.elapsed().as_secs_f64(), grown))
    };
    let reps = env_usize("SWARM_BENCH_SPEC_REPS", 5);
    println!(
        "\nTREE GROWTH: {rows} rows, {per_step} a step, after {prompt_tokens} positions, temperature {temperature}"
    );
    for (label, seeded) in [("from nothing", false), ("on a seed", true)] {
        let mut best = [f64::MAX; 2];
        for _ in 0..reps {
            for (arm, rank) in ["host", "card"].iter().enumerate() {
                std::env::set_var("SWARMLLM_TREE_RANK", rank);
                let seed = if seeded {
                    grow_once(&GrownTree::default(), rows)?.1
                } else {
                    GrownTree::default()
                };
                // On a seed, one step more: the read of the seed is the cost.
                let (dt, _) = grow_once(&seed, if seeded { per_step } else { rows })?;
                best[arm] = best[arm].min(dt);
            }
        }
        std::env::remove_var("SWARMLLM_TREE_RANK");
        println!(
            "  {label:<14} ranked on the host {:>7.1} ms   where the logits are {:>7.1} ms",
            best[0] * 1000.0,
            best[1] * 1000.0
        );
    }
    Ok(())
}

/// Price a K-token forward against a 1-token forward at the same KV depth.
///
/// This is the number that decides whether speculative decoding pays: a
/// speculative round spends one width-K forward to win up to K tokens, so it
/// beats plain decode only when `cost(K) / accepted < cost(1)`. Modelling it
/// from FLOPs and bandwidth gives answers a factor of two apart depending on
/// whether the two overlap, so it has to be measured.
///
/// The arms are INTERLEAVED (1, K, 1, K, …) rather than run in blocks. Each
/// forward appends to the same cache, so the KV depth creeps during the sweep
/// and a blocked layout would hand the later arm a deeper cache — measuring
/// the drift instead of the width. Alternating splits that drift evenly
/// between the arms, and min-of-N over the pairs takes the least contaminated
/// sample of each.
fn spec_width_sweep(
    model: &mut SplitModel,
    device: &Device,
    widths: &str,
    prompt_tokens: usize,
    decode_tokens: usize,
) -> anyhow::Result<()> {
    let store = KvCacheStore::new(std::time::Duration::from_secs(600));
    let req = "spec-sweep".to_string();
    let ids: Vec<i64> = (0..prompt_tokens).map(|i| (i % 20000) as i64 + 1).collect();
    let input = Tensor::from_vec(ids, &[1, prompt_tokens], &Device::Cpu)?;
    model
        .forward(&input, 0, &store, &req)
        .map_err(|e| anyhow::anyhow!("spec sweep prefill: {e}"))?;
    sync(device);
    let mut pos = prompt_tokens;

    // `SWARM_BENCH_SPEC_ALL_ROWS=1` makes the K-wide forward a CHECK's: logits
    // for every row (`forward_verify_all_positions`), as a speculative check
    // and each step of a draft tree's growth read them — the output head then
    // runs K times, not once.
    let all_rows = std::env::var("SWARM_BENCH_SPEC_ALL_ROWS").as_deref() == Ok("1");
    // `SWARM_BENCH_SPEC_TREE=1` adds a third arm: the same K rows as a TREE of
    // guesses (#134), each row at its depth and reading only its ancestors
    // (`SplitModel::with_draft_tree`), as a split's tree check and the
    // drafter's growth read them. A heap-shaped tree: row i follows row (i-1)/2.
    let tree_arm = std::env::var("SWARM_BENCH_SPEC_TREE").as_deref() == Ok("1");
    let one_forward =
        |model: &mut SplitModel, pos: &mut usize, k: usize, as_tree: bool| -> anyhow::Result<f64> {
            let step = Tensor::from_vec(spec_row_ids(*pos, k), &[1, k], &Device::Cpu)?;
            let tree = as_tree
                .then(|| {
                    let parents = (0..k)
                        .map(|i| (i > 0).then(|| ((i - 1) / 2) as u16))
                        .collect();
                    swarmllm::inference::draft_tree::DraftTree::new(*pos, parents)
                })
                .transpose()
                .map_err(|e| anyhow::anyhow!("tree: {e}"))?;
            let t = Instant::now();
            let run = |m: &mut SplitModel| {
                if all_rows && k > 1 {
                    m.forward_verify_all_positions(&step, *pos, &store, &req)
                } else {
                    m.forward(&step, *pos, &store, &req)
                }
            };
            let out = match tree {
                Some(tree) => model
                    .with_draft_tree(tree, None, run)
                    .map_err(|e| anyhow::anyhow!("tree forward: {e}"))?,
                None => run(model),
            }
            .map_err(|e| anyhow::anyhow!("spec sweep forward: {e}"))?;
            sync(device);
            let dt = t.elapsed().as_secs_f64();
            drop(out);
            *pos += k;
            Ok(dt)
        };

    // `SWARM_BENCH_SPEC_ROUND=1` times a check ROUND as the worker runs one
    // (`model_worker::ngram_spec_round`): the K-row forward, each kept row's
    // logits read back to the host and picked there, then the cache taken
    // back to the kept rows (`SWARM_BENCH_SPEC_KEEP`, default 1 — every guess
    // refused), which on a recurrent model replays the rows it kept. Each
    // part is synced and timed alone, against a plain step's forward and
    // read-back.
    if std::env::var("SWARM_BENCH_SPEC_ROUND").as_deref() == Ok("1") {
        return spec_round_sweep(model, device, widths, &store, &req, pos);
    }
    println!(
        "\nSPEC WIDTH SWEEP at ~{} KV (interleaved 1-vs-K, min of pairs{})",
        prompt_tokens + decode_tokens,
        if all_rows {
            ", logits at every row"
        } else {
            ""
        }
    );
    println!(
        "  width   ms/forward   vs width 1   ms/token if all K accepted   break-even acceptance{}",
        if tree_arm { "   as a tree, ms" } else { "" }
    );
    let reps = env_usize("SWARM_BENCH_SPEC_REPS", 5);
    for w in widths
        .split(',')
        .filter_map(|w| w.trim().parse::<usize>().ok())
    {
        if w == 0 {
            continue;
        }
        let (mut best_one, mut best_k, mut best_tree) = (f64::MAX, f64::MAX, f64::MAX);
        for _ in 0..reps {
            best_one = best_one.min(one_forward(model, &mut pos, 1, false)?);
            best_k = best_k.min(one_forward(model, &mut pos, w, false)?);
            if tree_arm && w > 1 {
                best_tree = best_tree.min(one_forward(model, &mut pos, w, true)?);
            }
        }
        // Tokens a round must land for the width to beat plain decode.
        let breakeven = best_k / best_one;
        println!(
            "  {:>5}   {:>10.1}   {:>10.2}x   {:>26.1}   {:>21.2} of {}{}",
            w,
            best_k * 1000.0,
            best_k / best_one,
            best_k * 1000.0 / w as f64,
            breakeven,
            w,
            if best_tree < f64::MAX {
                format!("   {:>14.1}", best_tree * 1000.0)
            } else {
                String::new()
            }
        );
    }
    Ok(())
}

/// The `k` tokens a sweep's forward reads at `pos`: all one token, or with
/// `SWARM_BENCH_SPEC_IDS=mixed` one of its own for each row and position.
fn spec_row_ids(pos: usize, k: usize) -> Vec<i64> {
    if std::env::var("SWARM_BENCH_SPEC_IDS").as_deref() != Ok("mixed") {
        return vec![7; k];
    }
    (pos..pos + k)
        .map(|at| ((at * 7919) % 20_000) as i64 + 100)
        .collect()
}

/// `SWARM_BENCH_SPEC_ROUND=1`: a check round's three parts — forward, the
/// kept rows read back and picked on the host, the cache taken back — each
/// synced and timed alone, min of N, a plain step interleaved beside it.
fn spec_round_sweep(
    model: &mut SplitModel,
    device: &Device,
    widths: &str,
    store: &KvCacheStore,
    req: &str,
    mut pos: usize,
) -> anyhow::Result<()> {
    use candle_core::IndexOp;
    let keep = env_usize("SWARM_BENCH_SPEC_KEEP", 1).max(1);
    let reps = env_usize("SWARM_BENCH_SPEC_REPS", 5);
    let model_key = model.kv_model_key().to_string();
    // A row read back whole and picked on the host, as
    // `tensor_util::sample_token_with_logprob_history` reads one.
    let pick = |row: &Tensor| -> anyhow::Result<u32> {
        let v = row.to_dtype(candle_core::DType::F32)?.to_vec1::<f32>()?;
        let mut best = 0usize;
        for (i, x) in v.iter().enumerate() {
            if *x > v[best] {
                best = i;
            }
        }
        Ok(best as u32)
    };
    // (forward, read-back, take-back) seconds of one round of `k` rows.
    let mut round = |model: &mut SplitModel, k: usize| -> anyhow::Result<(f64, f64, f64)> {
        let step = Tensor::from_vec(spec_row_ids(pos, k), &[1, k], &Device::Cpu)?;
        let t = Instant::now();
        let out = if k > 1 {
            model.forward_verify_all_positions(&step, pos, store, req)
        } else {
            model.forward(&step, pos, store, req)
        }
        .map_err(|e| anyhow::anyhow!("round forward: {e}"))?;
        sync(device);
        let fwd = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let kept = if k > 1 { keep.min(k) } else { 1 };
        for i in 0..kept {
            let row = if k > 1 {
                out.i((0, i))?
            } else {
                out.flatten_all()?
            };
            pick(&row)?;
        }
        let read = t.elapsed().as_secs_f64();
        let t = Instant::now();
        if k > 1 {
            store
                .truncate_request_to(&model_key, req, pos + kept)
                .map_err(|e| anyhow::anyhow!("take back: {e}"))?;
            sync(device);
        }
        let back = t.elapsed().as_secs_f64();
        pos += kept;
        Ok((fwd, read, back))
    };
    println!(
        "\nSPEC ROUND SWEEP ({keep} row(s) kept a check; min of {reps}, a plain step beside each)"
    );
    println!("  width   forward ms   read-back ms   take-back ms   round ms   vs a plain step");
    for w in widths
        .split(',')
        .filter_map(|w| w.trim().parse::<usize>().ok())
        .filter(|&w| w > 0)
    {
        let min3 =
            |a: (f64, f64, f64), b: (f64, f64, f64)| (a.0.min(b.0), a.1.min(b.1), a.2.min(b.2));
        let (mut one, mut wide) = (
            (f64::MAX, f64::MAX, f64::MAX),
            (f64::MAX, f64::MAX, f64::MAX),
        );
        let (mut one_total, mut wide_total) = (f64::MAX, f64::MAX);
        for _ in 0..reps {
            let a = round(model, 1)?;
            one = min3(one, a);
            one_total = one_total.min(a.0 + a.1 + a.2);
            let b = round(model, w)?;
            wide = min3(wide, b);
            wide_total = wide_total.min(b.0 + b.1 + b.2);
        }
        for (label, parts, total) in [("1", one, one_total), (&*w.to_string(), wide, wide_total)] {
            println!(
                "  {:>5}   {:>10.2}   {:>12.2}   {:>12.2}   {:>8.2}   {:>8.2}x",
                label,
                parts.0 * 1000.0,
                parts.1 * 1000.0,
                parts.2 * 1000.0,
                total * 1000.0,
                total / one_total
            );
        }
    }
    Ok(())
}

/// Block until the device has finished the work queued on it.
///
/// A no-op on CPU, where every op has already run. On CUDA it is the
/// difference between timing the work and timing the submission of the work.
fn sync(device: &Device) {
    if let Err(e) = device.synchronize() {
        eprintln!("WARNING: device synchronize failed ({e}) — timings are not trustworthy");
    }
}

/// Expand a leading `~` so the documented invocation works from a shell that
/// did not expand it (e.g. when the value came from a file or a CI variable).
/// Ask the kernel to drop every file of a model directory from its page cache
/// (`POSIX_FADV_DONTNEED` — clean pages only, no privilege needed). Linux only:
/// macOS has no `posix_fadvise` (the macOS clippy job failed on it, 2026-11-07).
#[cfg(target_os = "linux")]
fn drop_from_page_cache(model_dir: &Path) -> anyhow::Result<()> {
    use std::os::fd::AsRawFd;
    for entry in std::fs::read_dir(model_dir)? {
        let path = entry?.path();
        if path.is_file() {
            let file = std::fs::File::open(&path)?;
            // SAFETY: a valid descriptor for the whole call; offset 0, length 0 = the whole file.
            let rc =
                unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
            anyhow::ensure!(rc == 0, "posix_fadvise {}: {rc}", path.display());
        }
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn drop_from_page_cache(_model_dir: &Path) -> anyhow::Result<()> {
    anyhow::bail!("SWARM_BENCH_COLD needs Linux's page cache (posix_fadvise)")
}

fn shellexpand(p: &str) -> String {
    match p.strip_prefix("~/") {
        Some(rest) => match std::env::var("HOME") {
            Ok(home) => format!("{home}/{rest}"),
            Err(_) => p.to_string(),
        },
        None => p.to_string(),
    }
}
