//! A repacked weight against a prompt's rows on this x86 processor, `SWARMLLM_REPACK_AVX512` 0 or 1:
//! best of several passes, in billions of multiply-adds a second. `x86-avx512 <threads>`.
use candle_core::quantized::k_quants::GgmlType;
use candle_core::quantized::repack::{Kind, KindQ2K, KindQ3K, KindQ4K, KindQ5K, KindQ6K, KindQ80, Repacked};
use candle_core::quantized::QuantizedType;
use std::time::{Duration, Instant};

fn price<K: Kind>(name: &str) {
    // `x86-avx512 <threads> Q4_K,Q5_K`: those kinds only, at 8 and 512 rows.
    let only = std::env::args().nth(2);
    if only.as_deref().is_some_and(|o| !o.split(',').any(|k| k == name)) {
        return;
    }
    // As wide as a 7B's feed-forward.
    let env = |n: &str, or: usize| std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(or);
    let (k, n) = (env("K", 3584), env("N", 4096));
    let mut s = 0x9e3779b97f4a7c15u64;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let kb = k / K::Plain::BLCK_SIZE;
    let mut plain = vec![K::Plain::zeros(); n * kb];
    // Sixteen different rows, repeated: the time does not depend on the values.
    let some: Vec<f32> = (0..16 * k).map(|_| rnd() * 0.1).collect();
    for (r, row) in plain.chunks_mut(kb).enumerate() {
        K::Plain::from_float(&some[(r % 16) * k..(r % 16 + 1) * k], row);
    }
    let w = Repacked::<K>::new(n, kb, &plain);
    for m in [1usize, 2, 4, 8, 64, 512] {
        if env("M", m) != m {
            continue;
        }
        if only.is_some() && m != 8 && m != 512 {
            continue;
        }
        let lhs: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
        let mut dst = vec![0f32; m * n];
        let (mut best, start) = (Duration::MAX, Instant::now());
        while start.elapsed() < Duration::from_millis(500) {
            let t = Instant::now();
            w.matmul_t((m, k, n), &lhs, &mut dst).unwrap();
            best = best.min(t.elapsed());
        }
        let bits = dst.iter().fold(0u64, |a, v| a.wrapping_mul(31).wrapping_add(v.to_bits() as u64));
        println!(
            "{name} rows {m:>3}: {:7.1} G/s   {:8.3} ms   bits {bits:016x}",
            (m * k * n) as f64 / best.as_nanos() as f64,
            best.as_secs_f64() * 1e3
        );
    }
}

/// `x86-avx512 <threads> cold`: a guess check as a reply makes it, 1 to 8 rows against weights read
/// from memory, one after another, more of them than any cache holds; `AHEAD=1408` as the threads of
/// a narrow decode pool fetch them.
fn cold<K: Kind>(name: &str) {
    let (k, n) = (3584usize, 1024usize);
    let mut s = 0x9e3779b97f4a7c15u64;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let kb = k / K::Plain::BLCK_SIZE;
    let mut plain = vec![K::Plain::zeros(); n * kb];
    let some: Vec<f32> = (0..16 * k).map(|_| rnd() * 0.1).collect();
    for (r, row) in plain.chunks_mut(kb).enumerate() {
        K::Plain::from_float(&some[(r % 16) * k..(r % 16 + 1) * k], row);
    }
    let bytes = std::mem::size_of_val(&plain[..]);
    let weights: Vec<_> = (0..(400 << 20) / bytes).map(|_| Repacked::<K>::new(n, kb, &plain)).collect();
    for m in [1usize, 2, 4, 8] {
        let lhs: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
        let mut dst = vec![0f32; m * n];
        let mut best = Duration::MAX;
        for _ in 0..6 {
            let t = Instant::now();
            for w in &weights {
                w.matmul_t((m, k, n), &lhs, &mut dst).unwrap();
            }
            best = best.min(t.elapsed());
        }
        let work = (weights.len() * m * k * n) as f64;
        println!("cold {name} rows {m}: {:.2} G/s", work / best.as_secs_f64() / 1e9);
    }
}

fn main() {
    let threads: usize = std::env::args().nth(1).and_then(|v| v.parse().ok()).unwrap_or(4);
    let ahead: usize = std::env::var("AHEAD").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .start_handler(move |_| candle_core::quantized::repack::set_weight_prefetch(ahead))
        .build_global()
        .unwrap();
    if std::env::args().nth(2).as_deref() == Some("cold") {
        println!("-- cold, threads {threads}, ahead {ahead}, SWARMLLM_REPACK_AVX512={:?}", std::env::var("SWARMLLM_REPACK_AVX512").ok());
        cold::<KindQ2K>("Q2_K");
        cold::<KindQ3K>("Q3_K");
        cold::<KindQ4K>("Q4_K");
        cold::<KindQ5K>("Q5_K");
        cold::<KindQ6K>("Q6_K");
        cold::<KindQ80>("Q8_0");
        return;
    }
    println!("-- threads {threads}, SWARMLLM_REPACK_AVX512={:?}", std::env::var("SWARMLLM_REPACK_AVX512").ok());
    price::<KindQ2K>("Q2_K");
    price::<KindQ3K>("Q3_K");
    price::<KindQ4K>("Q4_K");
    price::<KindQ5K>("Q5_K");
    price::<KindQ6K>("Q6_K");
    price::<KindQ80>("Q8_0");
}
