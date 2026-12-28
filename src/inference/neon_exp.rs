//! `expf` four at a time on ARM, and the gated activations built on it — what
//! [`fast_math`](super::fast_math) runs with AVX2 on x86.
//!
//! Until 2026-12-28 every ARM processor, Apple's included, ran libm's `expf`
//! once per attention score and once per feed-forward gate, the cost
//! `fast_math`'s module doc counts. The exponential is llama.cpp's NEON
//! `ggml_v_expf` (`ggml-cpu/vec.h`, from Arm's optimized routines: at most
//! 1.95 ulp from the exact value), term for term.
//!
//! **A short tail goes through the same vector, padded**, so an element's bits
//! never depend on where a slice is cut.
//!
//! `SWARMLLM_NEON_EXP=libm` puts libm back, for an A/B in one binary.

use std::arch::aarch64::*;

/// Whether the kernels here are used at all; read once.
pub(super) fn wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_NEON_EXP").as_deref() != Ok("libm"))
}

/// 1.5 · 2²³: adding it rounds a float to a whole number, left in its low bits.
const ROUND: f32 = f32::from_bits(0x4b40_0000);
const LOG2_E: f32 = f32::from_bits(0x3fb8_aa3b);
/// ln 2 in two pieces, so `x − n·ln 2` loses nothing.
const LN2_HIGH: f32 = f32::from_bits(0x3f31_7200);
const LN2_LOW: f32 = f32::from_bits(0x35bf_be8e);
/// The polynomial for `e^b − 1`, `|b| ≤ ln 2 / 2`, lowest power first.
const POLY: [f32; 5] = [
    f32::from_bits(0x3f7f_fff6),
    f32::from_bits(0x3eff_fedb),
    f32::from_bits(0x3e2a_af33),
    f32::from_bits(0x3d2b_9f17),
    f32::from_bits(0x3c07_2010),
];

/// Four `expf` at once. Above 88.38 infinity, below −103.97 zero, NaN stays NaN.
#[inline(always)]
unsafe fn exp4(x: float32x4_t) -> float32x4_t {
    let r = vdupq_n_f32(ROUND);
    let z = vfmaq_f32(r, x, vdupq_n_f32(LOG2_E));
    let n = vsubq_f32(z, r);
    let b = vfmsq_f32(
        vfmsq_f32(x, n, vdupq_n_f32(LN2_HIGH)),
        n,
        vdupq_n_f32(LN2_LOW),
    );
    let e = vshlq_n_u32::<23>(vreinterpretq_u32_f32(z));
    let one = vreinterpretq_u32_f32(vdupq_n_f32(1.0));
    let k = vreinterpretq_f32_u32(vaddq_u32(e, one));
    let u = vmulq_f32(b, b);
    let c = POLY.map(|c| vdupq_n_f32(c));
    let j = vfmaq_f32(
        vmulq_f32(c[0], b),
        vfmaq_f32(vfmaq_f32(c[1], c[2], b), vfmaq_f32(c[3], c[4], b), u),
        u,
    );
    let ordinary = vfmaq_f32(k, j, k);
    // Where 2^n leaves the normal range it is multiplied in two steps.
    let far = vcagtq_f32(n, vdupq_n_f32(126.0));
    if vmaxvq_u32(far) == 0 {
        return ordinary;
    }
    let d = vandq_u32(vclezq_f32(n), vdupq_n_u32(0x8200_0000));
    let s1 = vreinterpretq_f32_u32(vaddq_u32(d, vdupq_n_u32(0x7f00_0000)));
    let s2 = vreinterpretq_f32_u32(vsubq_u32(e, d));
    vbslq_f32(
        vcagtq_f32(n, vdupq_n_f32(192.0)),
        vmulq_f32(s1, s1),
        vbslq_f32(far, vmulq_f32(vfmaq_f32(s2, s2, j), s1), ordinary),
    )
}

/// `xs[i] = exp(xs[i])`.
pub(super) fn exp_inplace(xs: &mut [f32]) {
    let (fours, rest) = xs.as_chunks_mut::<4>();
    for four in fours {
        // SAFETY: NEON is part of every aarch64 target; four floats read and written.
        unsafe { vst1q_f32(four.as_mut_ptr(), exp4(vld1q_f32(four.as_ptr()))) };
    }
    if !rest.is_empty() {
        let mut four = [0f32; 4];
        four[..rest.len()].copy_from_slice(rest);
        // SAFETY: as above.
        unsafe { vst1q_f32(four.as_mut_ptr(), exp4(vld1q_f32(four.as_ptr()))) };
        rest.copy_from_slice(&four[..rest.len()]);
    }
}

/// `out[i] = f(gate[i], up[i])`, four at a time, over the shortest of the three.
#[inline(always)]
fn by_fours(
    gate: &[f32],
    up: &[f32],
    out: &mut [f32],
    f: impl Fn(float32x4_t, float32x4_t) -> float32x4_t,
) {
    let n = gate.len().min(up.len()).min(out.len());
    let (gates, gate_rest) = gate[..n].as_chunks::<4>();
    let (ups, up_rest) = up[..n].as_chunks::<4>();
    let (outs, out_rest) = out[..n].as_chunks_mut::<4>();
    for ((g, u), o) in gates.iter().zip(ups).zip(outs) {
        // SAFETY: NEON is part of every aarch64 target; four floats each.
        unsafe {
            vst1q_f32(
                o.as_mut_ptr(),
                f(vld1q_f32(g.as_ptr()), vld1q_f32(u.as_ptr())),
            )
        };
    }
    if !out_rest.is_empty() {
        let (mut g, mut u, mut o) = ([0f32; 4], [0f32; 4], [0f32; 4]);
        g[..gate_rest.len()].copy_from_slice(gate_rest);
        u[..up_rest.len()].copy_from_slice(up_rest);
        // SAFETY: as above.
        unsafe {
            vst1q_f32(
                o.as_mut_ptr(),
                f(vld1q_f32(g.as_ptr()), vld1q_f32(u.as_ptr())),
            )
        };
        out_rest.copy_from_slice(&o[..out_rest.len()]);
    }
}

/// [`super::fast_math::silu_mul_into`].
pub(super) fn silu_mul(gate: &[f32], up: &[f32], out: &mut [f32]) {
    // SAFETY: NEON is part of every aarch64 target.
    by_fours(gate, up, out, |g, u| unsafe {
        let e = exp4(vnegq_f32(g));
        vmulq_f32(vdivq_f32(g, vaddq_f32(vdupq_n_f32(1.0), e)), u)
    });
}

/// [`super::fast_math::gelu_mul_into`], with its two constants.
pub(super) fn gelu_mul(gate: &[f32], up: &[f32], out: &mut [f32], scale: f32, cubic: f32) {
    // SAFETY: NEON is part of every aarch64 target.
    by_fours(gate, up, out, |g, u| unsafe {
        let one = vdupq_n_f32(1.0);
        let bend = vfmaq_f32(one, vmulq_f32(vdupq_n_f32(cubic), g), g);
        let x = vmulq_f32(vmulq_f32(vdupq_n_f32(scale), g), bend);
        let e = exp4(vmulq_f32(vdupq_n_f32(-2.0), x));
        vmulq_f32(vdivq_f32(g, vaddq_f32(one, e)), u)
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every value a softmax or a gate meets, against the f64 exponential,
    /// and the ends: overflow, the denormals, zero, infinity and NaN.
    #[test]
    fn four_at_once_track_the_exact_exponential() {
        let mut xs: Vec<f32> = (-87_000..=88_300).map(|i| i as f32 / 1000.0).collect();
        let asked = xs.clone();
        exp_inplace(&mut xs);
        let worst = asked
            .iter()
            .zip(&xs)
            .map(|(&x, &got)| ((f64::from(got) - f64::from(x).exp()) / f64::from(x).exp()).abs())
            .fold(0.0, f64::max);
        assert!(worst < 2.4e-7, "worst relative error {worst}");

        let mut ends = [
            f32::NEG_INFINITY,
            -200.0,
            -104.0,
            0.0,
            -0.0,
            89.0,
            f32::INFINITY,
            f32::NAN,
        ];
        exp_inplace(&mut ends);
        assert_eq!(
            ends[..7],
            [0.0, 0.0, 0.0, 1.0, 1.0, f32::INFINITY, f32::INFINITY]
        );
        assert!(ends[7].is_nan());
        let mut small = [-90.0f32, -95.0, -100.0, -103.0];
        let want = small.map(|x| f64::from(x).exp());
        exp_inplace(&mut small);
        for (got, want) in small.iter().zip(want) {
            // One step of a denormal is 1.4e-45.
            assert!(
                (f64::from(*got) - want).abs() < 3e-45,
                "{got:e} for {want:e}"
            );
        }
    }

    /// An element's bits are the same wherever its slice is cut, in all three.
    #[test]
    fn an_elements_bits_do_not_depend_on_where_its_slice_is_cut() {
        let gate: Vec<f32> = (0..64).map(|i| (i as f32 - 31.0) * 0.37).collect();
        let up: Vec<f32> = (0..64).map(|i| 1.5 - i as f32 * 0.11).collect();
        let all = |g: &[f32], u: &[f32]| {
            let (mut e, mut s, mut l) = (g.to_vec(), vec![0f32; g.len()], vec![0f32; g.len()]);
            exp_inplace(&mut e);
            silu_mul(g, u, &mut s);
            gelu_mul(g, u, &mut l, 0.797_884_6, 0.044_715);
            [e, s, l].map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
        };
        let whole = all(&gate, &up);
        for cut in 1..gate.len() {
            let (a, b) = (all(&gate[..cut], &up[..cut]), all(&gate[cut..], &up[cut..]));
            for i in 0..3 {
                assert_eq!(
                    [a[i].clone(), b[i].clone()].concat(),
                    whole[i],
                    "kernel {i} cut at {cut}"
                );
            }
        }
    }

    /// The two gates against their formulas in f64.
    #[test]
    fn the_gates_track_their_formulas() {
        let gate: Vec<f32> = (-4000..=4000).map(|i| i as f32 / 200.0).collect();
        let up = vec![1.25f32; gate.len()];
        let (mut silu, mut gelu) = (vec![0f32; gate.len()], vec![0f32; gate.len()]);
        silu_mul(&gate, &up, &mut silu);
        gelu_mul(&gate, &up, &mut gelu, 0.797_884_6, 0.044_715);
        for (i, &v) in gate.iter().enumerate() {
            let v = f64::from(v);
            let want = v / (1.0 + (-v).exp()) * 1.25;
            assert!(
                (f64::from(silu[i]) - want).abs() <= want.abs() * 5e-7,
                "silu({v})"
            );
            let x = f64::from(0.797_884_6f32) * v * (1.0 + f64::from(0.044_715f32) * v * v);
            let want = v / (1.0 + (-2.0 * x).exp()) * 1.25;
            // The exponential multiplies its argument's own rounding by the argument.
            let bound = 5e-7 + 2.0 * x.abs() * 3e-7;
            assert!(
                (f64::from(gelu[i]) - want).abs() <= want.abs() * bound + 1e-37,
                "gelu({v})"
            );
        }
    }
}
