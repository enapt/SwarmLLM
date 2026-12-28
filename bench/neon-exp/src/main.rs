//! The exponential of an attention score and of a feed-forward gate, libm
//! against `neon_exp`, on the chip this runs on.
#![allow(dead_code)]
#[path = "../../../src/inference/neon_exp.rs"]
mod neon_exp;
use std::hint::black_box;
use std::time::Instant;

fn best_us(mut once: impl FnMut()) -> f64 {
    (0..2000)
        .map(|_| {
            let t = Instant::now();
            once();
            t.elapsed().as_secs_f64() * 1e6
        })
        .fold(f64::MAX, f64::min)
}

fn main() {
    let n = 8192;
    let xs: Vec<f32> = (0..n).map(|i| -(i as f32 * 0.37 % 20.0)).collect();
    let up = vec![0.7f32; n];
    let mut out = vec![0f32; n];
    let mut row = xs.clone();
    let libm = best_us(|| {
        row.copy_from_slice(&xs);
        black_box(&mut row).iter_mut().for_each(|x| *x = x.exp());
    });
    let ours = best_us(|| {
        row.copy_from_slice(&xs);
        neon_exp::exp_inplace(black_box(&mut row));
    });
    println!(
        "exp, {n} floats: libm {libm:.2} us, neon {ours:.2} us, {:.1}x",
        libm / ours
    );
    let libm = best_us(|| {
        for ((o, g), u) in out.iter_mut().zip(black_box(&xs)).zip(&up) {
            *o = g / (1.0 + (-g).exp()) * u;
        }
        black_box(&mut out);
    });
    let ours = best_us(|| neon_exp::silu_mul(black_box(&xs), &up, black_box(&mut out)));
    println!(
        "silu gate, {n} floats: libm {libm:.2} us, neon {ours:.2} us, {:.1}x",
        libm / ours
    );
}
