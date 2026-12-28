//! A prompt task's attention over the 8-bit cache, as `prefill_attn` runs it: `attn512 <rows> <keys> <threads>`.
//! Prints billions of multiply-adds a second, the best and the median of several passes, and a sum of the output's bits.
//! One arm a process: `SWARMLLM_ATTN_AVX512=0` keeps the 256-bit tiles.
#![allow(dead_code)]
mod exp;
mod inference {
    pub mod fast_math {
        pub fn exp_inplace(x: &mut [f32]) {
            unsafe { crate::exp::avx2::exp_inplace_avx2(x) }
        }
    }
}
#[path = "../../../src/inference/attn_rows.rs"]
mod attn_rows;
use attn_rows::*;
use std::time::Instant;

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).map(|x| x.parse().unwrap()).collect();
    let (rows, keys, threads) = (a[0], a[1], a[2]);
    let (d, groups) = (128usize, 8usize);
    let per_thread = groups.div_ceil(threads);
    let gate = std::sync::Barrier::new(threads);
    let out: Vec<(Vec<f64>, u64)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let gate = &gate;
                s.spawn(move || {
                    let mut x = 0x9e37_79b9_7f4a_7c15u64 + t as u64;
                    let mut noise = |n: usize| -> Vec<f32> {
                        (0..n)
                            .map(|_| {
                                x ^= x << 13;
                                x ^= x >> 7;
                                x ^= x << 17;
                                (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5
                            })
                            .collect()
                    };
                    let rs = q8_row_len(d);
                    let mut plane = |n: usize| -> Vec<u8> {
                        let mut p = vec![0u8; n * rs];
                        let some = noise(64 * d);
                        for (r, o) in p.chunks_exact_mut(rs).enumerate() {
                            quantize_q8_row(&some[(r % 64) * d..(r % 64 + 1) * d], o);
                        }
                        p
                    };
                    let kv: Vec<_> = (0..per_thread).map(|_| (plane(keys), plane(keys))).collect();
                    let q = noise(rows * d);
                    let seen = vec![0..keys; rows];
                    let w = partial_len(d);
                    let (mut scores, mut part) = (vec![0f32; rows * CHUNK], vec![0f32; rows * w]);
                    let mut acc = vec![0f32; rows * w];
                    let (mut times, mut bits) = (vec![], 0u64);
                    for _ in 0..9 {
                        gate.wait();
                        let t0 = Instant::now();
                        for (k, v) in &kv {
                            acc.chunks_exact_mut(w).for_each(empty_partial);
                            for c in chunks_spanned(0, keys) {
                                chunk_partials_of(
                                    &q, &seen, Plane::Q8(k), Plane::Q8(v), d, 0, c, &|_| None, 0.088, None, &mut scores, &mut part,
                                );
                                for r in 0..rows {
                                    merge_into(&mut acc[r * w..(r + 1) * w], &part[r * w..(r + 1) * w]);
                                }
                            }
                        }
                        times.push(t0.elapsed().as_secs_f64());
                        bits = acc.iter().fold(bits, |b, f| b.rotate_left(5) ^ u64::from(f.to_bits()));
                    }
                    (times, bits)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let macs = (threads * per_thread * rows * keys * d * 2) as f64 / 1e9;
    let mut each: Vec<f64> = (1..9).map(|i| out.iter().map(|(t, _)| t[i]).fold(0.0, f64::max)).collect();
    each.sort_by(f64::total_cmp);
    let bits = out.iter().fold(0u64, |b, (_, x)| b.rotate_left(7) ^ x);
    println!("rows {rows} keys {keys} threads {threads}: best {:.1} median {:.1} GMAC/s bits {bits:016x}", macs / each[0], macs / each[4]);
}
