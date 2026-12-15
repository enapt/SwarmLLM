//! Prices the f32 tensor ops behind attention, which the stage profiler shows
//! at ~30% of prompt processing and ~8x less efficient per MAC than the
//! quantized matmul beside it.
//!
//! ```bash
//! cargo run --release --no-default-features --features dev --example attn_bench
//! ```
//!
//! `SWARM_ATTN_KV=2048,5000` instead times a grouped prompt chunk at long context:
//! each op, the whole matmul path against `prefill_attn`'s key-tiled kernel, and
//! what filling a score-sized buffer costs (#119).
use candle_core::{DType, Device, Tensor};

fn bench<F: Fn() -> candle_core::Result<Tensor>>(label: &str, macs: f64, f: F) {
    f().unwrap();
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let t = std::time::Instant::now();
        for _ in 0..3 {
            f().unwrap();
        }
        best = best.min(t.elapsed().as_secs_f64() / 3.0);
    }
    println!(
        "  {label:<44} {:>8.1} ms   {:>7.1} GMAC/s",
        best * 1000.0,
        macs / 1e9 / best
    );
}

/// A prompt chunk as `grouped_gqa_attention` runs it at LONG context (#119):
/// llama-3.2-3b's 8 KV groups of 3 query heads x 128 positions = 384 rows per
/// group, against K/V that are a `narrow` of a larger reserved buffer, the way
/// the KV cache hands them out. `SWARM_ATTN_KV=2048,5000` picks the cache
/// lengths (both stay under the 16 Mi score budget, so one pass, no blocking).
fn grouped_long_context(kv_lens: &str) {
    let (groups, rows, d) = (8usize, 3 * 128usize, 128usize);
    let dev = Device::Cpu;
    println!(
        "grouped prompt chunk: {groups} groups x {rows} rows, d={d}, threads={}\n",
        rayon::current_num_threads()
    );
    for kv in kv_lens
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
    {
        let q = Tensor::randn(0f32, 1., (1, groups, rows, d), &dev).unwrap();
        let kbuf = Tensor::randn(0f32, 1., (1, groups, kv + 512, d), &dev).unwrap();
        let vbuf = Tensor::randn(0f32, 1., (1, groups, kv + 512, d), &dev).unwrap();
        let k = kbuf.narrow(2, 0, kv).unwrap();
        let v = vbuf.narrow(2, 0, kv).unwrap();
        let macs = (groups * rows * kv * d) as f64;
        println!("kv = {kv}  ({:.2} GMAC per matmul)", macs / 1e9);
        let kt = k.t().unwrap();
        bench("q @ k^T   (cache view, transposed)", macs, || q.matmul(&kt));
        let kt_c = k.t().unwrap().contiguous().unwrap();
        bench("q @ k^T   (contiguous k^T)", macs, || q.matmul(&kt_c));
        let qt = q.t().unwrap().contiguous().unwrap();
        let kc = k.contiguous().unwrap();
        bench("k @ q^T   (scores transposed: M=kv, N=rows)", macs, || {
            kc.matmul(&qt)
        });
        let scores = q.matmul(&kt).unwrap();
        bench("softmax_last_dim(scores)", 0.0, || {
            candle_nn::ops::softmax_last_dim(&scores)
        });
        let p = candle_nn::ops::softmax_last_dim(&scores).unwrap();
        bench("p @ v     (cache view)", macs, || p.matmul(&v));
        let vc = v.contiguous().unwrap();
        bench("p @ v     (contiguous v)", macs, || p.matmul(&vc));
        let a = Tensor::randn(0f32, 1., (groups * rows, d), &dev).unwrap();
        let b = Tensor::randn(0f32, 1., (d, kv), &dev).unwrap();
        bench("reference 2D gemm (same MACs as q @ k^T)", macs, || {
            a.matmul(&b)
        });
        // The whole attention for this chunk, both ways: the matmul composition
        // (scores → softmax → · V, the score matrix written out) against the
        // key-tiled kernel that never writes it (#119). Causal mask as served:
        // the chunk's own positions are the cache's last 128.
        let q_len = rows / 3;
        let past = kv - q_len;
        let causal: Vec<f32> = (0..q_len)
            .flat_map(|i| {
                (0..kv).map(move |j| {
                    if j <= past + i {
                        0.0
                    } else {
                        f32::NEG_INFINITY
                    }
                })
            })
            .collect();
        let mask = Tensor::from_vec(causal, (q_len, kv), &dev).unwrap();
        let mask_g = mask
            .broadcast_as((3, q_len, kv))
            .unwrap()
            .reshape((rows, kv))
            .unwrap()
            .contiguous()
            .unwrap();
        let scale = 1.0 / (d as f64).sqrt();
        bench(
            "WHOLE: matmul path (scores written out)",
            2.0 * macs,
            || {
                let att = (q.matmul(&kt)? * scale)?.broadcast_add(&mask_g)?;
                candle_nn::ops::softmax_last_dim(&att)?.matmul(&v)
            },
        );
        let q_heads = q.reshape((1, groups * 3, q_len, d)).unwrap();
        bench("WHOLE: key-tiled kernel (prefill_attn)", 2.0 * macs, || {
            Ok(
                swarmllm::inference::prefill_attn::gqa_prefill_attention_cpu(
                    &q_heads,
                    &k,
                    &v,
                    Some(&mask),
                    scale as f32,
                    None,
                    0,
                    None,
                )?
                .expect("in scope"),
            )
        });
        // The same chunk over the half cache a node keeps (#174): its chunks
        // read in registers or widened into scratch first, as
        // `SWARMLLM_HALF_ATTN` says (`registers` / `widen`; unset, a prompt
        // task's many rows widen) — the A/B runs this binary once per arm.
        let (k16, v16) = (
            k.to_dtype(DType::F16).unwrap(),
            v.to_dtype(DType::F16).unwrap(),
        );
        bench("WHOLE: key-tiled kernel, half cache", 2.0 * macs, || {
            Ok(
                swarmllm::inference::prefill_attn::gqa_prefill_attention_cpu(
                    &q_heads,
                    &k16,
                    &v16,
                    Some(&mask),
                    scale as f32,
                    None,
                    0,
                    None,
                )?
                .expect("in scope"),
            )
        });
        // One decode step against the same cache: the single-position kernel
        // (`decode_attn`), which shares the prompt kernel's per-row arithmetic
        // (`attn_rows`, #179). Run it at the decode width a node uses
        // (`RAYON_NUM_THREADS=4` on the Ryzen), not the prompt's.
        let q_one = Tensor::randn(0f32, 1., (1, groups * 3, 1, d), &dev).unwrap();
        bench(
            "decode step (decode_attn)",
            2.0 * (groups * 3 * kv * d) as f64,
            || {
                Ok(swarmllm::inference::decode_attn::gqa_decode_attention_cpu(
                    &q_one,
                    &k,
                    &v,
                    None,
                    scale as f32,
                    None,
                    0,
                    None,
                )?
                .expect("in scope"))
            },
        );
        // What a fresh score-sized buffer costs before any arithmetic: every
        // op above allocates its output anew, and first touch of freshly mapped
        // pages faults once per page.
        let elems = groups * rows * kv;
        let fill = |buf: &mut Vec<f32>| {
            use rayon::prelude::*;
            buf.par_chunks_mut(64 * 1024).for_each(|c| c.fill(1.0));
        };
        let t = std::time::Instant::now();
        let mut fresh = vec![0f32; elems];
        fill(&mut fresh);
        let fresh_ms = t.elapsed().as_secs_f64() * 1e3;
        let mut warm_best = f64::INFINITY;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            fill(&mut fresh);
            warm_best = warm_best.min(t.elapsed().as_secs_f64() * 1e3);
        }
        let mut fresh_best = fresh_ms;
        for _ in 0..4 {
            drop(std::mem::take(&mut fresh));
            let t = std::time::Instant::now();
            fresh = vec![0f32; elems];
            fill(&mut fresh);
            fresh_best = fresh_best.min(t.elapsed().as_secs_f64() * 1e3);
        }
        println!(
            "  fill a FRESH {:.0} MB buffer                    {fresh_best:>8.1} ms\n  fill the SAME buffer again                      {warm_best:>8.1} ms",
            (elems * 4) as f64 / 1e6
        );
        println!();
    }
}

/// A speculative CHECK at long context (#174): k = 4/8/16 query positions of a
/// chain, each seeing the cache plus the check's rows before it, for the head
/// layouts of the models a processor node checks on. `prefill_attn` runs one
/// task per KV group here, so a check has 4-8 tasks however many threads there
/// are; beside it, the decode kernel (one task per group AND key chunk) for one
/// row, and the bytes of K and V a check must read at least once.
/// `SWARM_ATTN_CHECK=1024,4096`.
fn check_long_context(kv_lens: &str) {
    let dev = Device::Cpu;
    println!(
        "speculative check at long context, threads={}\n",
        rayon::current_num_threads()
    );
    for kv in kv_lens
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
    {
        for (name, n_head, n_kv, d) in [
            ("qwen2.5-0.5b 14/2 d64", 14usize, 2usize, 64usize),
            ("llama-3.2-3b 24/8", 24, 8, 128),
            ("qwen2.5-7b 28/4", 28, 4, 128),
            ("llama-3.1-8b 32/8", 32, 8, 128),
            ("llama-3.x-70b 64/8", 64, 8, 128),
        ] {
            let kbuf = Tensor::randn(0f32, 1., (1, n_kv, kv + 512, d), &dev).unwrap();
            let vbuf = Tensor::randn(0f32, 1., (1, n_kv, kv + 512, d), &dev).unwrap();
            let k = kbuf.narrow(2, 0, kv).unwrap();
            let v = vbuf.narrow(2, 0, kv).unwrap();
            let kv_mb = (2 * n_kv * kv * d * 4) as f64 / 1e6;
            println!("{name}, kv = {kv} (K+V {kv_mb:.1} MB a layer)");
            let scale = 1.0 / (d as f32).sqrt();
            let q_one = Tensor::randn(0f32, 1., (1, n_head, 1, d), &dev).unwrap();
            let one = time_ms(|| {
                swarmllm::inference::decode_attn::gqa_decode_attention_cpu(
                    &q_one, &k, &v, None, scale, None, 0, None,
                )
                .unwrap()
                .expect("in scope")
            });
            println!(
                "  one row (decode_attn)                          {one:>8.3} ms  {:>6.1} GB/s",
                kv_mb / one
            );
            for q_len in [4usize, 8, 16] {
                let q = Tensor::randn(0f32, 1., (1, n_head, q_len, d), &dev).unwrap();
                let past = kv - q_len;
                let m: Vec<f32> = (0..q_len)
                    .flat_map(|i| {
                        (0..kv).map(move |j| {
                            if j <= past + i {
                                0.0
                            } else {
                                f32::NEG_INFINITY
                            }
                        })
                    })
                    .collect();
                let mask = Tensor::from_vec(m, (q_len, kv), &dev).unwrap();
                let t = time_ms(|| {
                    swarmllm::inference::prefill_attn::gqa_prefill_attention_cpu(
                        &q,
                        &k,
                        &v,
                        Some(&mask),
                        scale,
                        None,
                        0,
                        None,
                    )
                    .unwrap()
                    .expect("in scope")
                });
                println!(
                    "  check of {q_len:>2} rows (prefill_attn)               {t:>8.3} ms  {:>6.1} GB/s  ({:.2}x one row)",
                    kv_mb / t,
                    t / one
                );
            }
        }
        println!();
    }
}

/// Best of 7 rounds of 5 calls, in ms per call.
fn time_ms<T>(f: impl Fn() -> T) -> f64 {
    std::hint::black_box(f());
    let mut best = f64::INFINITY;
    for _ in 0..7 {
        let t = std::time::Instant::now();
        for _ in 0..5 {
            std::hint::black_box(f());
        }
        best = best.min(t.elapsed().as_secs_f64() * 1e3 / 5.0);
    }
    best
}

/// One decode step's attention over an f32 cache and over the half cache
/// (#174), at a model's KV geometry, for each cache length in `kv_lens`, a
/// layer at a time `layers` times — what a processor decode step spends on
/// attention. Then the half cache's widening alone: the `half` crate's slice
/// conversion against a plain F16C loop, over one chunk of keys and values.
/// `SWARM_ATTN_DECODE=4096,8192` (Qwen2.5-3B: 16 heads, 2 KV heads, d 128,
/// 36 layers; `SWARM_ATTN_GEOM=32,8,128,32` for Llama-3.1-8B). The 8-bit
/// cache's falsifier (#606): `SWARM_ATTN_DECODE=8192,32768
/// SWARM_ATTN_GEOM=24,8,128,28 SWARM_ATTN_ARMS=half,q8 SWARM_ATTN_ABBA=4`.
/// `SWARM_ATTN_ROWS=512` times a prompt chunk of that many rows instead,
/// through the prompt kernel over the same caches, every row seeing every key
/// — the shape a long prompt's later chunks have (#606 step 1b: the 8-bit
/// cache's integer scores must not cost a prompt what they save a step).
fn decode_half_cache(kv_lens: &str) {
    use swarmllm::inference::decode_attn::gqa_decode_attention_cpu;
    use swarmllm::inference::prefill_attn::gqa_prefill_attention_cpu;
    let rows: usize = std::env::var("SWARM_ATTN_ROWS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1)
        .max(1);
    let geom: Vec<usize> = std::env::var("SWARM_ATTN_GEOM")
        .unwrap_or_else(|_| "16,2,128,36".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let (n_head, n_kv, d, layers) = (geom[0], geom[1], geom[2], geom[3]);
    let dev = Device::Cpu;
    println!(
        "decode step attention: {n_head} heads, {n_kv} KV heads, d={d}, {layers} layers, {rows} rows, threads={}\n",
        rayon::current_num_threads()
    );
    for kv in kv_lens
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
    {
        // One cache per layer, as a step reads them: a layer's planes are
        // not in the core's cache when its turn comes. `SWARM_ATTN_ARMS`
        // picks the caches built (default `f32,half`; `half,q8` for the 8-bit
        // cache, #606): at 32,768 positions a 3B's f32 cache alone is 7.6 GB.
        let arms = std::env::var("SWARM_ATTN_ARMS").unwrap_or_else(|_| "f32,half".into());
        let want = |a: &str| arms.split(',').any(|x| x.trim() == a);
        let (mut caches, mut half, mut q8) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..layers {
            let k = Tensor::randn(0f32, 1., (1, n_kv, kv + 256, d), &dev).unwrap();
            let v = Tensor::randn(0f32, 1., (1, n_kv, kv + 256, d), &dev).unwrap();
            if want("half") {
                half.push((
                    k.to_dtype(DType::F16).unwrap(),
                    v.to_dtype(DType::F16).unwrap(),
                ));
            }
            if want("q8") {
                let rows = |t: &Tensor| {
                    swarmllm::inference::decode_attn::q8_cache_of(t)
                        .unwrap()
                        .expect("an 8-bit cache needs d in whole blocks of 32")
                };
                q8.push((rows(&k), rows(&v)));
            }
            if want("f32") {
                caches.push((k, v));
            }
        }
        let q = Tensor::randn(0f32, 1., (1, n_head, rows, d), &dev).unwrap();
        let step = |cs: &[(Tensor, Tensor)]| -> candle_core::Result<Tensor> {
            let mut last = None;
            for (k, v) in cs {
                let (k, v) = (k.narrow(2, 0, kv)?, v.narrow(2, 0, kv)?);
                last = if rows == 1 {
                    gqa_decode_attention_cpu(&q, &k, &v, None, 0.088, None, 0, None)?
                } else {
                    gqa_prefill_attention_cpu(&q, &k, &v, None, 0.088, None, 0, None)?
                };
            }
            Ok(last.expect("the kernel reads the cache"))
        };
        let macs = (layers * n_head * rows * kv * d * 2) as f64;
        println!("  {kv} positions:");
        // `SWARM_ATTN_ABBA=4`: half, 8-bit, 8-bit, half, four times over —
        // the falsifier's order (`docs/plans/q8_kv_cache.md`), so a drift in
        // the machine's speed lands on both arms alike.
        let abba: usize = std::env::var("SWARM_ATTN_ABBA")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        if abba > 0 && !half.is_empty() && !q8.is_empty() {
            for _ in 0..abba {
                bench("half cache", macs, || step(&half));
                bench("8-bit cache", macs, || step(&q8));
                bench("8-bit cache", macs, || step(&q8));
                bench("half cache", macs, || step(&half));
            }
        } else {
            for (label, cs) in [
                ("f32 cache", &caches),
                ("half cache", &half),
                ("8-bit cache", &q8),
            ] {
                if !cs.is_empty() {
                    bench(label, macs, || step(cs));
                }
            }
        }
    }
    // The widening alone: one chunk of keys (256 x d).
    let n = 256 * d;
    let src: Vec<half::f16> = (0..n)
        .map(|i| half::f16::from_f32((i % 97) as f32 * 0.01))
        .collect();
    let mut dst = vec![0f32; n];
    let reps = 20_000usize;
    let t = std::time::Instant::now();
    for _ in 0..reps {
        use half::slice::HalfFloatSliceExt;
        src.convert_to_f32_slice(&mut dst);
        std::hint::black_box(&mut dst);
    }
    let crate_ns = t.elapsed().as_secs_f64() * 1e9 / (reps * n) as f64;
    let t = std::time::Instant::now();
    for _ in 0..reps {
        widen_f16c(&src, &mut dst);
        std::hint::black_box(&mut dst);
    }
    let loop_ns = t.elapsed().as_secs_f64() * 1e9 / (reps * n) as f64;
    println!(
        "\n  widening {n} elements: half crate {:.3} ns/element, F16C loop {:.3} ns/element",
        crate_ns, loop_ns
    );
}

#[cfg(target_arch = "x86_64")]
fn widen_f16c(src: &[half::f16], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    assert!(is_x86_feature_detected!("f16c") && is_x86_feature_detected!("avx"));
    let n8 = src.len() / 8 * 8;
    // SAFETY: f16c and avx detected above; every load and store is in bounds.
    unsafe {
        let (s, d) = (src.as_ptr() as *const u16, dst.as_mut_ptr());
        let mut i = 0;
        while i < n8 {
            let h = _mm_loadu_si128(s.add(i) as *const __m128i);
            _mm256_storeu_ps(d.add(i), _mm256_cvtph_ps(h));
            i += 8;
        }
    }
    for i in n8..src.len() {
        dst[i] = src[i].to_f32();
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn widen_f16c(src: &[half::f16], dst: &mut [f32]) {
    use half::slice::HalfFloatSliceExt;
    src.convert_to_f32_slice(dst);
}

fn main() {
    if let Ok(kv) = std::env::var("SWARM_ATTN_DECODE") {
        // A node's forward runs inside a pool (`cpu_pools::in_phase_pool`'s
        // `install`), so each kernel's parallel pass is dispatched from one of
        // the pool's own threads: ~2-5 us on 8 threads. Called from this main
        // thread, every pass waits ~30 us for the pool to pick it up — two a
        // layer, ~2.2 ms of an 11 ms Qwen2.5-3B step at 8,192 positions that a
        // node never pays (2026-12-04). `SWARM_ATTN_CALLER=outside` keeps the
        // old shape, to compare with figures measured before.
        if std::env::var("SWARM_ATTN_CALLER").as_deref() == Ok("outside") {
            decode_half_cache(&kv);
        } else {
            rayon::ThreadPoolBuilder::new()
                .num_threads(rayon::current_num_threads())
                .build()
                .expect("a pool for the step")
                .install(|| decode_half_cache(&kv));
        }
        return;
    }
    if let Ok(kv) = std::env::var("SWARM_ATTN_CHECK") {
        check_long_context(&kv);
        return;
    }
    if let Ok(kv) = std::env::var("SWARM_ATTN_KV") {
        grouped_long_context(&kv);
        return;
    }
    // llama-3.2-3b prefill chunk: 24 heads, 128 queries, 896 KV, head_dim 128.
    let (h, q_len, kv, d) = (24usize, 128usize, 896usize, 128usize);
    let dev = Device::Cpu;
    let q = Tensor::randn(0f32, 1., (1, h, q_len, d), &dev).unwrap();
    let k = Tensor::randn(0f32, 1., (1, h, kv, d), &dev).unwrap();
    let v = Tensor::randn(0f32, 1., (1, h, kv, d), &dev).unwrap();
    let macs_qk = (h * q_len * kv * d) as f64;

    println!("attention f32 ops, h={h} q={q_len} kv={kv} d={d}\n");
    let kt_view = k.t().unwrap();
    bench("q @ k^T   (transposed VIEW, as shipped)", macs_qk, || {
        q.matmul(&kt_view)
    });
    let kt_contig = k.t().unwrap().contiguous().unwrap();
    bench("q @ k^T   (contiguous copy)", macs_qk, || {
        q.matmul(&kt_contig)
    });

    let scores = q.matmul(&kt_view).unwrap();
    bench("softmax(scores)", 0.0, || {
        candle_nn::ops::softmax_last_dim(&scores)
    });
    let vc = v.contiguous().unwrap();
    bench("scores @ v", macs_qk, || scores.matmul(&vc));

    // The rest of the attention body: GQA expansion, transpose, mask, softcap.
    let kv_heads = 8usize;
    let k_gqa = Tensor::randn(0f32, 1., (1, kv_heads, kv, d), &dev).unwrap();
    let rep = h / kv_heads;
    bench("repeat_kv  (expand 8 kv heads -> 24)", 0.0, || {
        candle_transformers::utils::repeat_kv(k_gqa.clone(), rep)
    });
    let k_rep = candle_transformers::utils::repeat_kv(k_gqa.clone(), rep).unwrap();
    bench("repeat_kv then .contiguous()", 0.0, || {
        candle_transformers::utils::repeat_kv(k_gqa.clone(), rep)?.contiguous()
    });
    bench("k.t()  (transpose view)", 0.0, || k_rep.t());
    let mask = Tensor::randn(0f32, 1., (q_len, kv), &dev).unwrap();
    bench("broadcast_add mask over scores", 0.0, || {
        scores.broadcast_add(&mask)
    });

    // The two ops attention_scores_block adds around the matmuls.
    bench("scores / sqrt(head_dim)", 0.0, || &scores / 11.3137f64);
    let u8mask = Tensor::zeros((q_len, kv), DType::U8, &dev).unwrap();
    let neg_inf = Tensor::new(f32::NEG_INFINITY, &dev).unwrap();
    bench("masked_fill (broadcast u8 mask)", 0.0, || {
        let m = u8mask.broadcast_as(scores.shape())?;
        let on_true = neg_inf.broadcast_as(scores.shape())?;
        m.where_cond(&on_true, &scores)
    });

    // Is where_cond slow, or is the stride-0 broadcast slow? Materialize the
    // mask to a contiguous 4D tensor first and re-measure.
    let mask4 = u8mask
        .broadcast_as(scores.shape())
        .unwrap()
        .contiguous()
        .unwrap();
    bench("masked_fill (contiguous 4D mask)", 0.0, || {
        let on_true = neg_inf.broadcast_as(scores.shape())?;
        mask4.where_cond(&on_true, &scores)
    });
    let neg4 = neg_inf
        .broadcast_as(scores.shape())
        .unwrap()
        .contiguous()
        .unwrap();
    bench("masked_fill (contiguous mask AND fill)", 0.0, || {
        mask4.where_cond(&neg4, &scores)
    });
    let fmask = Tensor::zeros((q_len, kv), DType::F32, &dev).unwrap();
    bench("additive float mask (broadcast_add)", 0.0, || {
        scores.broadcast_add(&fmask)
    });

    // Does the mask have to be CONTIGUOUS to get that price? The shipped cache
    // holds one big [N, N] mask and hands out `narrow()` views of it, which are
    // strided (row pitch N, only q_len/kv columns live). If the strided view
    // costs materially more, the cache must return contiguous slices instead —
    // and if it does not, the ceiling-and-narrow scheme can stay.
    let big = Tensor::zeros((q_len * 2, kv * 2), DType::F32, &dev).unwrap();
    let fmask_strided = big.narrow(0, 0, q_len).unwrap().narrow(1, 0, kv).unwrap();
    bench("additive float mask (STRIDED narrow view)", 0.0, || {
        scores.broadcast_add(&fmask_strided)
    });

    // Is the broadcast itself the cost, or the add? Expand the mask to the full
    // score shape once and add it contiguously.
    let fmask4 = fmask
        .broadcast_as(scores.shape())
        .unwrap()
        .contiguous()
        .unwrap();
    bench(
        "additive float mask (contiguous 4D, plain add)",
        0.0,
        || scores.add(&fmask4),
    );
    bench("expand mask [q,kv] -> contiguous [1,h,q,kv]", 0.0, || {
        fmask.broadcast_as(scores.shape())?.contiguous()
    });

    // The whole masked-softmax body, as the caller experiences it: fresh
    // allocations every call, not a warm preallocated `scores`. The gap between
    // this and the sum of the individual ops above IS the allocation traffic.
    bench("BLOCK: scale + masked_fill + softmax", 0.0, || {
        let att = (q.matmul(&kt_view)? / 11.3137f64)?;
        let m = u8mask.broadcast_as(att.shape())?;
        let att = m.where_cond(&neg_inf.broadcast_as(att.shape())?, &att)?;
        candle_nn::ops::softmax_last_dim(&att)
    });
    bench("BLOCK: scale + broadcast_add + softmax", 0.0, || {
        let att = (q.matmul(&kt_view)? / 11.3137f64)?;
        let att = att.broadcast_add(&fmask)?;
        candle_nn::ops::softmax_last_dim(&att)
    });
    // Same arithmetic with the scale folded into `q` before the matmul: `q` is
    // head_dim wide where the scores are kv_len wide, so it is 7x fewer
    // elements to touch and removes one whole score-sized temporary.
    let q_scaled = (&q / 11.3137f64).unwrap();
    bench("BLOCK: prescaled q + broadcast_add + softmax", 0.0, || {
        let att = q_scaled.matmul(&kt_view)?;
        let att = att.broadcast_add(&fmask)?;
        candle_nn::ops::softmax_last_dim(&att)
    });
    bench("BLOCK floor: matmul + softmax, no scale/mask", 0.0, || {
        let att = q.matmul(&kt_view)?;
        candle_nn::ops::softmax_last_dim(&att)
    });

    // Reference: a plain 2D f32 gemm of similar total work, to see whether the
    // batched-3D path is the problem or f32 gemm is simply this fast here.
    let a = Tensor::randn(0f32, 1., (q_len * h, d), &dev).unwrap();
    let b = Tensor::randn(0f32, 1., (d, kv), &dev).unwrap();
    bench(
        "reference 2D gemm (same MACs, one big matmul)",
        (q_len * h * d * kv) as f64,
        || a.matmul(&b),
    );
    let _ = DType::F32;
}

#[cfg(test)]
mod tests {
    use candle_core::{Device, IndexOp, Tensor};

    /// The batch-parallel gemm path must agree with the folded single-gemm path
    /// it replaces. Uses a broadcast shape that folds to `b == 1` (and so takes
    /// the untouched code path) as the reference for the same arithmetic.
    #[test]
    fn batched_matmul_matches_per_head_reference() {
        let dev = Device::Cpu;
        let (h, m, k, n) = (8usize, 7usize, 33usize, 11usize);
        let a = Tensor::randn(0f32, 1., (1, h, m, k), &dev).unwrap();
        let b = Tensor::randn(0f32, 1., (1, h, k, n), &dev).unwrap();
        let batched = a
            .matmul(&b)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        // Reference: each head on its own, which is b == 1 per call.
        let mut reference = Vec::with_capacity(h * m * n);
        for head in 0..h {
            let ah = a.i((0, head)).unwrap();
            let bh = b.i((0, head)).unwrap();
            reference.extend(
                ah.matmul(&bh)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap(),
            );
        }
        assert_eq!(batched.len(), reference.len());
        for (x, y) in batched.iter().zip(&reference) {
            assert!((x - y).abs() < 1e-4, "batched {x} vs per-head {y}");
        }
    }
}
