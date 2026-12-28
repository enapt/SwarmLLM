// Copied word for word from src/inference/fast_math.rs, which needs candle: the vector exp and its kin.
const GELU_SQRT_TWO_OVER_PI: f32 = 0.797_884_6;
const GELU_COEF: f32 = 0.044_715;
pub(crate) fn wide_registers() -> bool {
    static HERE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HERE.get_or_init(|| {
        std::env::var("SWARMLLM_FLOAT_AVX512").map_or(true, |v| v != "0")
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("avx512vbmi")
    })
}
mod avx2 {
    use std::arch::x86_64::*;

    /// Eight `expf` at once. Cephes coefficients; see the module doc.
    #[inline(always)]
    pub(super) unsafe fn exp256_ps(x: __m256) -> __m256 {
        let x = _mm256_min_ps(x, _mm256_set1_ps(88.376_26));
        let x = _mm256_max_ps(x, _mm256_set1_ps(-88.376_26));
        // n = floor(x * log2(e) + 0.5)
        let fx = _mm256_fmadd_ps(
            x,
            _mm256_set1_ps(std::f32::consts::LOG2_E),
            _mm256_set1_ps(0.5),
        );
        let fx = _mm256_floor_ps(fx);
        // r = x - n*ln2, with ln2 split so the product is exact
        let r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693_359_4), x);
        let r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.121_944_4e-4), r);
        let mut y = _mm256_set1_ps(1.987_569_2e-4);
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.398_2e-3));
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(8.333_452e-3));
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(4.166_579_6e-2));
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.666_666_5e-1));
        // Cephes p5 = 5.0000001201e-1, which is 0.5 exactly in f32.
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(0.5));
        let r2 = _mm256_mul_ps(r, r);
        y = _mm256_fmadd_ps(y, r2, r);
        y = _mm256_add_ps(y, _mm256_set1_ps(1.0));
        // 2^n via the exponent field
        let n = _mm256_cvttps_epi32(fx);
        let n = _mm256_add_epi32(n, _mm256_set1_epi32(0x7f));
        let n = _mm256_slli_epi32(n, 23);
        _mm256_mul_ps(y, _mm256_castsi256_ps(n))
    }

    #[inline(always)]
    pub(super) unsafe fn exp_inplace_avx2(xs: &mut [f32]) {
        let (chunks, rest) = xs.as_chunks_mut::<8>();
        for c in chunks.iter_mut() {
            let v = _mm256_loadu_ps(c.as_ptr());
            _mm256_storeu_ps(c.as_mut_ptr(), exp256_ps(v));
        }
        for x in rest {
            *x = x.exp();
        }
    }

    /// [`super::gelu_mul_into`] eight at a time; a tail of fewer than eight
    /// goes through the same vector, padded, so every element's bits are the
    /// same wherever a slice is cut.
    #[inline(always)]
    pub(super) unsafe fn gelu_mul_avx2(gate: &[f32], up: &[f32], out: &mut [f32]) {
        let eight = |g: __m256, u: __m256| {
            let k = _mm256_set1_ps(super::GELU_SQRT_TWO_OVER_PI);
            let one = _mm256_set1_ps(1.0);
            let cubic = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(super::GELU_COEF), g), g, one);
            let x = _mm256_mul_ps(_mm256_mul_ps(k, g), cubic);
            let e = exp256_ps(_mm256_mul_ps(_mm256_set1_ps(-2.0), x));
            _mm256_mul_ps(_mm256_div_ps(g, _mm256_add_ps(one, e)), u)
        };
        // A safe caller handing unequal slices gets the shortest, never a read past one.
        let n = gate.len().min(up.len()).min(out.len());
        let mut i = 0;
        while i + 8 <= n {
            let g = _mm256_loadu_ps(gate.as_ptr().add(i));
            let u = _mm256_loadu_ps(up.as_ptr().add(i));
            _mm256_storeu_ps(out.as_mut_ptr().add(i), eight(g, u));
            i += 8;
        }
        if i < n {
            let (mut g, mut u, mut o) = ([0f32; 8], [0f32; 8], [0f32; 8]);
            g[..n - i].copy_from_slice(&gate[i..n]);
            u[..n - i].copy_from_slice(&up[i..n]);
            _mm256_storeu_ps(
                o.as_mut_ptr(),
                eight(_mm256_loadu_ps(g.as_ptr()), _mm256_loadu_ps(u.as_ptr())),
            );
            out[i..n].copy_from_slice(&o[..n - i]);
        }
    }

    #[inline(always)]
    pub(super) unsafe fn silu_mul_avx2(gate: &[f32], up: &[f32], out: &mut [f32]) {
        // A safe caller handing unequal slices gets the shortest, never a read past one.
        let n = gate.len().min(up.len()).min(out.len());
        let one = _mm256_set1_ps(1.0);
        let zero = _mm256_setzero_ps();
        let mut i = 0;
        while i + 8 <= n {
            let g = _mm256_loadu_ps(gate.as_ptr().add(i));
            let u = _mm256_loadu_ps(up.as_ptr().add(i));
            let e = exp256_ps(_mm256_sub_ps(zero, g));
            let s = _mm256_div_ps(g, _mm256_add_ps(one, e));
            _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_mul_ps(s, u));
            i += 8;
        }
        while i < n {
            out[i] = gate[i] / (1.0 + (-gate[i]).exp()) * up[i];
            i += 1;
        }
    }
}
use avx2::{exp_inplace_avx2, silu_mul_avx2};
mod avx512 {
    use std::arch::x86_64::*;

    /// [`super::avx2::exp256_ps`]'s operations, one for one.
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn exp512_ps(x: __m512) -> __m512 {
        let x = _mm512_min_ps(x, _mm512_set1_ps(88.376_26));
        let x = _mm512_max_ps(x, _mm512_set1_ps(-88.376_26));
        let fx = _mm512_fmadd_ps(
            x,
            _mm512_set1_ps(std::f32::consts::LOG2_E),
            _mm512_set1_ps(0.5),
        );
        let fx = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(fx);
        let r = _mm512_fnmadd_ps(fx, _mm512_set1_ps(0.693_359_4), x);
        let r = _mm512_fnmadd_ps(fx, _mm512_set1_ps(-2.121_944_4e-4), r);
        let mut y = _mm512_set1_ps(1.987_569_2e-4);
        y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.398_2e-3));
        y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(8.333_452e-3));
        y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(4.166_579_6e-2));
        y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.666_666_5e-1));
        y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(0.5));
        let r2 = _mm512_mul_ps(r, r);
        y = _mm512_fmadd_ps(y, r2, r);
        y = _mm512_add_ps(y, _mm512_set1_ps(1.0));
        let n = _mm512_cvttps_epi32(fx);
        let n = _mm512_add_epi32(n, _mm512_set1_epi32(0x7f));
        let n = _mm512_slli_epi32(n, 23);
        _mm512_mul_ps(y, _mm512_castsi512_ps(n))
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn exp_inplace(xs: &mut [f32]) {
        let (chunks, rest) = xs.as_chunks_mut::<16>();
        for c in chunks.iter_mut() {
            _mm512_storeu_ps(c.as_mut_ptr(), exp512_ps(_mm512_loadu_ps(c.as_ptr())));
        }
        super::exp_inplace_avx2(rest);
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn silu_mul(gate: &[f32], up: &[f32], out: &mut [f32]) {
        // A safe caller handing unequal slices gets the shortest, never a read past one.
        let n = gate.len().min(up.len()).min(out.len());
        let wide = n - n % 16;
        for i in (0..wide).step_by(16) {
            let g = _mm512_loadu_ps(gate.as_ptr().add(i));
            let u = _mm512_loadu_ps(up.as_ptr().add(i));
            let e = exp512_ps(_mm512_sub_ps(_mm512_setzero_ps(), g));
            let s = _mm512_div_ps(g, _mm512_add_ps(_mm512_set1_ps(1.0), e));
            _mm512_storeu_ps(out.as_mut_ptr().add(i), _mm512_mul_ps(s, u));
        }
        super::silu_mul_avx2(&gate[wide..n], &up[wide..n], &mut out[wide..n]);
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn gelu_mul(gate: &[f32], up: &[f32], out: &mut [f32]) {
        // A safe caller handing unequal slices gets the shortest, never a read past one.
        let n = gate.len().min(up.len()).min(out.len());
        let wide = n - n % 16;
        let k = _mm512_set1_ps(super::GELU_SQRT_TWO_OVER_PI);
        let one = _mm512_set1_ps(1.0);
        for i in (0..wide).step_by(16) {
            let g = _mm512_loadu_ps(gate.as_ptr().add(i));
            let u = _mm512_loadu_ps(up.as_ptr().add(i));
            let cubic = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(super::GELU_COEF), g), g, one);
            let x = _mm512_mul_ps(_mm512_mul_ps(k, g), cubic);
            let e = exp512_ps(_mm512_mul_ps(_mm512_set1_ps(-2.0), x));
            let o = _mm512_mul_ps(_mm512_div_ps(g, _mm512_add_ps(one, e)), u);
            _mm512_storeu_ps(out.as_mut_ptr().add(i), o);
        }
        super::avx2::gelu_mul_avx2(&gate[wide..n], &up[wide..n], &mut out[wide..n]);
    }
}
pub fn exp_inplace(xs: &mut [f32]) {
    if wide_registers() {
        return unsafe { avx512::exp_inplace(xs) };
    }
    unsafe { exp_inplace_avx2(xs) }
}
#[cfg(test)]
mod tests {
    #[test]
    fn the_512_bit_float_kernels_are_the_256_bit_ones_bit_for_bit() {
        #[cfg(target_feature = "avx2")]
        if super::wide_registers() {
            let bits = |x: &[f32]| x.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            // Every length past a whole sixteen, over what softmax and SiLU hand it, the ends included.
            for n in 0..=67usize {
                let mut g: Vec<f32> = (0..n)
                    .map(|i| (i as f32 - 33.0) * 3.1 + 0.017 * n as f32)
                    .collect();
                if n > 20 {
                    (g[3], g[17], g[n - 1]) = (f32::NEG_INFINITY, 95.0, -0.0);
                }
                let u: Vec<f32> = (0..n).map(|i| 0.7 - i as f32 * 0.31).collect();
                let (mut a, mut b) = (g.clone(), g.clone());
                // SAFETY: the processor has AVX-512F, and the build AVX2 + FMA.
                unsafe {
                    super::avx512::exp_inplace(&mut a);
                    super::exp_inplace_avx2(&mut b);
                    assert_eq!(bits(&a), bits(&b), "exp of {n}");
                    super::avx512::silu_mul(&g, &u, &mut a);
                    super::silu_mul_avx2(&g, &u, &mut b);
                    assert_eq!(bits(&a), bits(&b), "silu of {n}");
                    super::avx512::gelu_mul(&g, &u, &mut a);
                    super::avx2::gelu_mul_avx2(&g, &u, &mut b);
                    assert_eq!(bits(&a), bits(&b), "gelu of {n}");
                }
            }
        }
    }
}
