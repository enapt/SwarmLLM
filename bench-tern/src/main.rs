//! Ternary weights on a processor: the file's base 3 against two bits, four rows interleaved (`repack::KindPtq`).
//! First the same bits as the scalar arithmetic and the plain product's values; then the time, arms in turn, the best of each.
use candle_core::quantized::grid_quants::BlockPtq1_0;
use candle_core::quantized::k_quants::{matmul, GgmlType};
use candle_core::quantized::repack::{repack_rows, Kind, KindPtq, Repacked};
use candle_core::quantized::QuantizedType;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
    fn unit(&mut self) -> f32 { ((self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 }
}

fn weight(rows: usize, k: usize, seed: u64) -> Vec<BlockPtq1_0> {
    let mut r = Rng(seed);
    let mut out = vec![BlockPtq1_0::zeros(); rows * k / 128];
    for out in out.chunks_mut(k / 128) {
        let xs: Vec<f32> = (0..k).map(|_| [-0.02, 0.0, 0.02][(r.next() >> 33) as usize % 3]).collect();
        BlockPtq1_0::from_float(&xs, out);
    }
    out
}

fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() }

fn right() {
    let (n, k) = (28, 1024);
    let (kb, q) = (k / 128, weight(28, 1024, 11));
    let (r, packed) = (Repacked::<KindPtq>::new(n, kb, &q), repack_rows::<KindPtq>(n, kb, &q));
    let mut rnd = Rng(3);
    for m in [1usize, 2, 3, 5, 8, 9, 17] {
        let lhs: Vec<f32> = (0..m * k).map(|_| rnd.unit()).collect();
        let (mut plain, mut got) = (vec![0f32; m * n], vec![0f32; m * n]);
        matmul((m, k, n), &lhs, &q, &mut plain).unwrap();
        r.matmul_t((m, k, n), &lhs, &mut got).unwrap();
        let most = plain.iter().fold(0f32, |a, v| a.max(v.abs()));
        for (a, b) in plain.iter().zip(&got) { assert!((a - b).abs() <= 1e-5 * most, "m={m}: plain {a}, repacked {b}"); }
        for row in 0..m {
            let mut ys = vec![<KindPtq as Kind>::Act::zeros(); kb];
            <KindPtq as Kind>::Act::from_float(&lhs[row * k..][..k], &mut ys);
            for g in 0..n / 4 {
                let mut out = [[0f32; 4]; 1];
                let none: &[[f32; 8]] = &[];
                KindPtq::dot_scalar::<1>(&packed[g * kb..][..kb], [&ys], [none], &mut out);
                assert_eq!(bits(&out[0]), bits(&got[row * n + 4 * g..][..4]), "m={m} row {row} group {g}");
            }
        }
    }
    println!("the same bits as the scalar arithmetic at 1 to 17 rows; repacked here by itself: {}", KindPtq::PAYS_HERE);
}

fn main() {
    right();
    let secs: f64 = std::env::args().nth(1).map_or(0.0, |s| s.parse().unwrap());
    if secs == 0.0 { return; }
    let (n, k, many) = (4096usize, 4096usize, 32usize);
    let one = weight(n, k, 5);
    let plain: Vec<_> = (0..many).map(|_| one.clone()).collect();
    let t = Instant::now();
    let two: Vec<_> = plain.iter().map(|q| Repacked::<KindPtq>::new(n, k / 128, q)).collect();
    println!("{many} weights of {n} x {k}: repacked in {:.0} ms, {} -> {} MB", t.elapsed().as_secs_f64() * 1e3,
        many * std::mem::size_of_val(one.as_slice()) >> 20, two.iter().map(|r| r.storage_size_in_bytes()).sum::<usize>() >> 20);
    let all = std::thread::available_parallelism().unwrap().get();
    for threads in [1, all] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| for m in [1usize, 4, 16, 64] {
            let mut rnd = Rng(9);
            let lhs: Vec<f32> = (0..m * k).map(|_| rnd.unit()).collect();
            let mut out = vec![0f32; m * n];
            let take = if threads == 1 || m >= 16 { (many / m).max(2) } else { many };
            let (mut best, mut times) = ([f64::MAX; 2], [0u32; 2]);
            let began = Instant::now();
            while began.elapsed().as_secs_f64() < secs || times[1] < 5 {
                for arm in [0usize, 1, 1, 0] {
                    let t = Instant::now();
                    for i in 0..take {
                        if arm == 0 { matmul((m, k, n), &lhs, &plain[i], &mut out).unwrap() } else { two[i].matmul_t((m, k, n), &lhs, &mut out).unwrap() }
                    }
                    best[arm] = best[arm].min(t.elapsed().as_secs_f64());
                    times[arm] += 1;
                }
            }
            let g = best.map(|s| (take * m * n * k) as f64 / s / 1e9);
            println!("threads {threads:2} rows {m:2}: base 3 {:6.1} G weights/s, two bits {:6.1}: {:.2}x  ({} passes each)", g[0], g[1], g[1] / g[0], times[0]);
        });
    }
}
