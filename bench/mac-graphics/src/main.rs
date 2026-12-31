//! Steps 2-4 of `docs/plans/apple_gpu.md` on GitHub's Macs: our own interleaved weight read in place by the graphics,
//! unpacked bit for bit, multiplied right, and how long it takes beside the processor's kernels.
#[cfg(target_os = "macos")]
mod graphics;

#[cfg(not(target_os = "macos"))]
fn main() {}

#[cfg(target_os = "macos")]
fn main() {
    use candle_core::quantized::k_quants::{BlockQ4K, BlockQ6K};
    use candle_core::quantized::repack::{KindQ4K, KindQ6K};
    let g = match graphics::Graphics::new(true) {
        Ok(g) => g,
        Err(e) => {
            println!("no graphics: {e:?}");
            std::process::exit(1);
        }
    };
    println!("device {}", g.name());
    let mut wrong = 0;
    for (n, k) in [(8192usize, 3072usize), (3072, 8192), (1540, 2048)] {
        wrong += mac::one::<KindQ4K, BlockQ4K>(&g, "Q4_K", n, k, ["unpack_q4k", "product_q4k_half", "product_q4k_float"]);
        wrong += mac::one::<KindQ6K, BlockQ6K>(&g, "Q6_K", n, k, ["unpack_q6k", "product_q6k_half", "product_q6k_float"]);
    }
    println!("{wrong} wrong");
    std::process::exit((wrong > 0) as i32);
}

#[cfg(target_os = "macos")]
mod mac {
    use super::graphics::{Graphics, Shape, PAGE};
    use candle_core::quantized::k_quants::GgmlType;
    use candle_core::quantized::repack::{repack_rows, Kind, Repacked};
    use candle_core::quantized::QuantizedType;
    use std::time::{Duration, Instant};

    fn numbers(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
        }
    }

    /// `blocks` in memory the graphics can read in place: whole pages of its own.
    struct Pages(*mut u8, usize);
    impl Pages {
        fn of<T: Copy>(blocks: &[T]) -> Self {
            let bytes = std::mem::size_of_val(blocks);
            let whole = bytes.div_ceil(PAGE) * PAGE;
            // SAFETY: a non-zero size at a power-of-two alignment; `bytes` fit in it.
            unsafe {
                let at = std::alloc::alloc_zeroed(std::alloc::Layout::from_size_align(whole, PAGE).unwrap());
                assert!(!at.is_null());
                std::ptr::copy_nonoverlapping(blocks.as_ptr() as *const u8, at, bytes);
                Self(at, whole)
            }
        }
        fn bytes(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.0, self.1) }
        }
    }

    fn best(mut once: impl FnMut() -> Duration) -> f64 {
        let (mut least, began) = (f64::MAX, Instant::now());
        for i in 0..100 {
            least = least.min(once().as_secs_f64() * 1e3);
            if i >= 4 && began.elapsed() > Duration::from_millis(700) {
                break;
            }
        }
        least
    }

    /// How far `got` is from exact arithmetic over the unpacked weight at sampled places, against the answers' size.
    fn off(got: &[f32], x: &[f32], w: &[f32], n: usize, k: usize, m: usize) -> f64 {
        let (mut worst, mut size) = (0f64, 0f64);
        for s in 0..400usize {
            // The first and last rows and outputs among them.
            let r = if s % 5 == 0 { m - 1 } else { s * 7919 % m };
            let c = match s % 7 { 0 => n - 1, 1 => 0, _ => s * 104_729 % n };
            let want: f64 = (0..k).map(|i| x[r * k + i] as f64 * w[c * k + i] as f64).sum();
            worst = worst.max((want - got[r * n + c] as f64).abs());
            size += want * want;
        }
        worst / (size / 400.0).sqrt()
    }

    pub fn one<K: Kind<Plain = P>, P: GgmlType>(g: &Graphics, what: &str, n: usize, k: usize, names: [&'static str; 3]) -> usize {
        let kb = k / P::BLCK_SIZE;
        let mut r = numbers((n * k) as u64);
        let floats: Vec<f32> = (0..n * k).map(|_| r() * 0.05).collect();
        let mut plain = vec![P::zeros(); n * kb];
        P::from_float(&floats, &mut plain);
        let mut exact = vec![0f32; n * k];
        P::to_float(&plain, &mut exact);
        let pages = Pages::of(&repack_rows::<K>(n, kb, &plain));
        let here = Repacked::<K>::new(n, kb, &plain);
        let weight = g.weight(pages.bytes()).expect("the weight in place");
        let shape = |rows: usize| Shape { outputs: n as u32, inputs: k as u32, rows: rows as u32, pad: 0 };
        let mut wrong = 0;
        let mut there = vec![9f32; n * k];
        g.unpack(names[0], &weight, shape(0), &mut there).expect("unpack");
        let bits = exact.iter().zip(&there).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let most = exact.iter().zip(&there).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("== {what} {n} x {k}: {bits} of {} weights differ from the processor's, by {most:e} at most", n * k);
        wrong += (most > 1e-7) as usize;
        for m in [1usize, 8, 33, 67, 256, 512] {
            let x: Vec<f32> = (0..m * k).map(|_| r() * 3.0).collect();
            let mut out = vec![0f32; m * n];
            here.matmul_t((m, k, n), &x, &mut out).unwrap();
            let cpu_off = off(&out, &x, &exact, n, k, m);
            let cpu = best(|| { let t = Instant::now(); here.matmul_t((m, k, n), &x, &mut out).unwrap(); t.elapsed() });
            print!("  {m:>3} rows: processor {cpu:8.3} ms, off {cpu_off:.1e}");
            for name in &names[1..] {
                out.fill(9.0);
                g.product(name, &weight, shape(m), &x, &mut out, Duration::from_secs(5)).expect("product");
                let far = off(&out, &x, &exact, n, k, m);
                let mut waited = f64::MAX;
                let whole = best(|| {
                    let took = g.product(name, &weight, shape(m), &x, &mut out, Duration::from_secs(5)).expect("product");
                    waited = waited.min(took.waited.as_secs_f64() * 1e3);
                    took.whole
                });
                print!(" | {} {whole:7.3} ms (waited {waited:7.3}), off {far:.1e}", name.rsplit('_').next().unwrap());
                wrong += (far > 1e-2) as usize;
            }
            println!();
        }
        wrong
    }
}
