//! The formats below three bits a weight (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
//! IQ1_S, IQ1_M and Q2_0; FUTURE_WORK #404) in the vendored candle's
//! `quantized::grid_quants`, checked against llama.cpp's own code:
//! `examples/grid_reference.c` runs its `to_float` and its processor's `vec_dot`
//! on the blocks made here (the same xorshift32, step for step) and printed the
//! figures asserted (llama.cpp master of 2026-12-10, AVX2 build). The Ternary Bonsai
//! uploads' PQ2_0 and PTQ1_0 (#837) are in no llama.cpp: their layout is checked against
//! the makers' own reading of it, written out below.

use candle_core::quantized::grid_quants::{
    BlockIq1M, BlockIq1S, BlockIq2S, BlockIq2Xs, BlockIq2Xxs, BlockIq3S, BlockIq3Xxs, BlockPq2_0,
    BlockPtq1_0, BlockQ2_0,
};
use candle_core::quantized::k_quants::{matmul, BlockQ8K, BlockQ8_0, GgmlType};
use candle_core::quantized::{gguf_file, GgmlDType, QMatMul, QTensor};
use candle_core::{Device, Module, Tensor};

struct XorShift(u32);
impl XorShift {
    fn next(&mut self) -> u32 {
        let mut s = self.0;
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        self.0 = s;
        s
    }

    /// Never -128, which no quantizer writes.
    fn activation(&mut self) -> i8 {
        ((self.next() % 255) as i32 - 127) as i8
    }

    fn scale(&mut self) -> u16 {
        (0x2000 + self.next() % 0x1000) as u16
    }
}

fn blocks<T: GgmlType>(bytes: &[u8]) -> Vec<T> {
    let size = std::mem::size_of::<T>();
    assert_eq!(bytes.len() % size, 0);
    let mut out = vec![T::zeros(); bytes.len() / size];
    // SAFETY: both types are `repr(C)` plain data, and `out` holds exactly
    // `bytes.len()` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr() as *mut u8, bytes.len())
    };
    out
}

fn fnv1a(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

const SUPER: usize = 256;
const BLOCKS: usize = 8;

/// Blocks of random bytes, each with a small positive scale of its own.
fn weights<T: GgmlType>(r: &mut XorShift) -> Vec<T> {
    let size = std::mem::size_of::<T>();
    let mut out = Vec::new();
    for _ in 0..BLOCKS * SUPER / T::BLCK_SIZE {
        let mut block: Vec<u8> = (0..size).map(|_| (r.next() & 0xFF) as u8).collect();
        let d = r.scale();
        if T::DTYPE == GgmlDType::Iq1M {
            // A nibble in the high bits of each of the last four u16.
            for n in 0..4 {
                let high = &mut block[48 + 2 * n + 1];
                *high = (*high & 0x0F) | ((d >> (4 * n) & 15) as u8) << 4;
            }
        } else {
            block[..2].copy_from_slice(&d.to_le_bytes());
        }
        out.extend(block);
    }
    blocks(&out)
}

/// As many activations, in the blocks the format is multiplied with.
fn activations<T: GgmlType>(r: &mut XorShift) -> Vec<T::VecDotType> {
    let mut out = Vec::new();
    if T::VecDotType::DTYPE == GgmlDType::Q8_0 {
        for _ in 0..BLOCKS * SUPER / 32 {
            out.extend(r.scale().to_le_bytes());
            out.extend((0..32).map(|_| r.activation() as u8));
        }
    } else {
        for _ in 0..BLOCKS {
            out.extend(((1 + r.next() % 1000) as f32 / 4096.0).to_le_bytes());
            let values: Vec<i8> = (0..SUPER).map(|_| r.activation()).collect();
            out.extend(values.iter().map(|&v| v as u8));
            let (runs, _) = values.as_chunks::<16>();
            out.extend(runs.iter().flat_map(|run| {
                let sum: i16 = run.iter().map(|&v| i16::from(v)).sum();
                sum.to_le_bytes()
            }));
        }
    }
    blocks(&out)
}

/// `same_bits`: this build's AVX2 kernel sums in llama.cpp's order; an IQ1
/// format adds the row's shift to its whole numbers first, where llama.cpp
/// sums the shifts apart. Every other product is held to the rounding, against
/// the size of the terms.
fn as_llama_cpp<T: GgmlType>(dequantized: u64, products: [u32; 2], same_bits: bool) {
    let name = format!("{:?}", T::DTYPE);
    let mut r = XorShift(0x1234_5678);
    let x = weights::<T>(&mut r);
    let y = activations::<T>(&mut r);
    let mut values = vec![0f32; BLOCKS * SUPER];
    T::to_float(&x, &mut values);
    assert_eq!(
        fnv1a(values.iter().flat_map(|f| f.to_bits().to_le_bytes())),
        dequantized,
        "{name}: dequantized values"
    );
    let mut acts = vec![0f32; BLOCKS * SUPER];
    T::VecDotType::to_float(&y, &mut acts);
    for (n, want) in [SUPER, BLOCKS * SUPER].into_iter().zip(products) {
        let want = f32::from_bits(want);
        let got = T::vec_dot(
            n,
            &x[..n / T::BLCK_SIZE],
            &y[..n / T::VecDotType::BLCK_SIZE],
        );
        if same_bits && cfg!(target_feature = "avx2") {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{name}: {got} against {want}"
            );
        }
        let terms = values[..n].iter().zip(&acts);
        let size: f32 = terms.map(|(a, b)| (a * b).abs()).sum();
        let plain = T::vec_dot_unopt(n, &x[..n / T::BLCK_SIZE], &y);
        for got in [got, plain] {
            assert!(
                (got - want).abs() <= 1e-6 * size,
                "{name}, {n} weights: {got} against llama.cpp's {want}"
            );
        }
    }
}

#[test]
fn the_low_bit_formats_read_and_multiply_as_llama_cpp_does() {
    as_llama_cpp::<BlockIq2Xxs>(0x4f32_96fe_ea6b_ff37, [0x428b_5455, 0x4416_0768], true);
    as_llama_cpp::<BlockIq2Xs>(0x3e50_0397_fb88_0169, [0x430b_8bf2, 0xc421_3485], true);
    as_llama_cpp::<BlockIq2S>(0x4fe0_a0f9_0640_b3d3, [0x4158_13f7, 0xc3ef_316d], true);
    as_llama_cpp::<BlockIq3Xxs>(0x628f_72cf_53e8_678f, [0xc189_d11f, 0xc517_f7d8], true);
    as_llama_cpp::<BlockIq3S>(0x13ed_0369_3ffd_1bfd, [0x449a_3aa0, 0x4591_3f28], true);
    as_llama_cpp::<BlockIq1S>(0x18e9_e3e9_2d7c_1ed0, [0x40bc_7348, 0x4283_0098], false);
    as_llama_cpp::<BlockIq1M>(0x306b_c0b9_7170_fd3c, [0xc0a1_e41e, 0xc374_f18e], false);
    as_llama_cpp::<BlockQ2_0>(0x80f6_b6f1_ac1b_c864, [0x3f5b_9ae6, 0x4056_e354], false);
}

/// Any bytes read as the makers' own loops read them (PrismML's llama.cpp,
/// `dequantize_row_pq2_0` and `dequantize_row_ptq1_0`, 2027-01-01), and the vector
/// kernels multiply what the plain one does.
#[test]
fn the_ternary_formats_read_as_their_makers_do() {
    fn check<T: GgmlType>(read: impl Fn(&[u8], &mut Vec<f32>)) {
        const COUNT: usize = 64;
        let mut r = XorShift(0x1234_5678);
        let bytes: Vec<u8> = (0..COUNT * std::mem::size_of::<T>())
            .map(|i| match (T::DTYPE, i % std::mem::size_of::<T>()) {
                // The scale: a small positive f16, first in one and last in the other.
                (GgmlDType::Pq2_0, 1) | (GgmlDType::Ptq1_0, 27) => 0x20 | (r.next() & 0x0F) as u8,
                _ => (r.next() & 0xFF) as u8,
            })
            .collect();
        let x = blocks::<T>(&bytes);
        let mut want = Vec::new();
        bytes
            .chunks_exact(std::mem::size_of::<T>())
            .for_each(|b| read(b, &mut want));
        let mut values = vec![0f32; COUNT * 128];
        T::to_float(&x, &mut values);
        assert_eq!(values, want, "{:?}", T::DTYPE);

        let given: Vec<f32> = (0..BLOCKS * SUPER)
            .map(|_| f32::from(r.activation()) / 50.0)
            .collect();
        let holds = T::VecDotType::BLCK_SIZE;
        let mut y = vec![T::VecDotType::zeros(); given.len() / holds];
        T::VecDotType::from_float(&given, &mut y);
        for n in [128, 3 * 128, BLOCKS * SUPER] {
            let (x, y) = (&x[..n / 128], &y[..n / holds]);
            let (got, plain) = (T::vec_dot(n, x, y), T::vec_dot_unopt(n, x, y));
            let mut acts = vec![0f32; n];
            T::VecDotType::to_float(y, &mut acts);
            for (act, given) in acts.iter().zip(&given) {
                // Half a step of 127 under the largest there can be, 2.54, and what a
                // scale kept as an f16 loses.
                assert!(
                    (act - given).abs() <= 0.0101 + given.abs() / 2048.0,
                    "{:?}: {act} of {given}",
                    T::DTYPE
                );
            }
            let terms = values[..n].iter().zip(&acts).map(|(a, b)| a * b);
            let (sum, size) = terms.fold((0f64, 0f32), |(s, m), t| (s + f64::from(t), m + t.abs()));
            for got in [got, plain] {
                let off = (f64::from(got) - sum).abs();
                assert!(
                    off <= f64::from(1e-6 * size),
                    "{:?}, {n}: {got} against {sum}",
                    T::DTYPE
                );
            }
        }
    }
    let half = |b: &[u8]| half::f16::from_le_bytes([b[0], b[1]]).to_f32();
    check::<BlockPq2_0>(|b, out| {
        let d = half(b);
        for byte in &b[2..] {
            out.extend((0..4).map(|n| f32::from((byte >> (2 * n) & 3) as i8 - 1) * d));
        }
    });
    check::<BlockPtq1_0>(|b, out| {
        let d = half(&b[26..]);
        for (from, bytes, values) in [(0, 16, 5), (16, 8, 5), (24, 2, 4)] {
            for n in 0..values {
                out.extend(b[from..from + bytes].iter().map(|&q| {
                    let q = q.wrapping_mul([1, 3, 9, 27, 81][n]);
                    f32::from(((u16::from(q) * 3) >> 8) as i8 - 1) * d
                }));
            }
        }
    });
}

/// The makers' two-bit packings hold three states, so a product reads the same numbers in PTQ1_0's
/// fewer bytes; a weight that uses the fourth, or two scales in 128 values, stays as it is.
#[test]
fn two_bits_that_hold_three_states_are_read_as_ptq1_0() {
    use candle_core::quantized::ggml_file::{products_weight_read, qtensor_read};
    let dims = vec![3usize, 512];
    for (dtype, size) in [(GgmlDType::Pq2_0, 34usize), (GgmlDType::Q2_0, 18)] {
        let mut r = XorShift(0x0bad_cafe);
        let mut file = Vec::new();
        let mut scale = 0;
        for block in 0..3 * 512 / dtype.block_size() {
            // A scale every 128 values: two blocks of Q2_0.
            if dtype == GgmlDType::Pq2_0 || block % 2 == 0 {
                scale = r.scale();
            }
            file.extend(scale.to_le_bytes());
            file.extend((2..size).map(|_| {
                let states = [0; 4].map(|_: u8| (r.next() % 3) as u8);
                states[0] | states[1] << 2 | states[2] << 4 | states[3] << 6
            }));
        }
        let read = |file: &[u8]| {
            let (mut a, mut b) = (file, file);
            let stored = qtensor_read(dtype, &mut a, dims.clone(), &Device::Cpu).unwrap();
            let held = products_weight_read(dtype, &mut b, dims.clone(), &Device::Cpu).unwrap();
            assert!(a.is_empty() && b.is_empty(), "{dtype:?}: read to its end");
            let values = |q: &QTensor| {
                let values = q.dequantize(&Device::Cpu).unwrap().flatten_all().unwrap();
                values.to_vec1::<f32>().unwrap()
            };
            assert_eq!(values(&held), values(&stored), "{dtype:?}");
            held
        };
        let held = read(&file);
        assert_eq!(held.dtype(), GgmlDType::Ptq1_0);
        assert_eq!(held.storage_size_in_bytes(), 3 * 512 / 128 * 28);

        let mut fourth = file.clone();
        fourth[size + 9] = 0b0111_0100;
        assert_eq!(read(&fourth).dtype(), dtype);
        if dtype == GgmlDType::Q2_0 {
            let mut two_scales = file.clone();
            two_scales[size] ^= 1;
            assert_eq!(read(&two_scales).dtype(), dtype);
        }
        let mut short = &file[..file.len() - 1];
        assert!(products_weight_read(dtype, &mut short, dims.clone(), &Device::Cpu).is_err());
    }
}

/// A call of several rows is each row's own product, to the bit, however many
/// there are: a row of a prompt must not depend on the rows beside it (#179).
fn rows_alone_and_together<T: GgmlType>() {
    let (k, n) = (2 * SUPER, 5usize);
    let mut r = XorShift(0x0bad_cafe);
    let mut noise = |count: usize| -> Vec<f32> {
        (0..count)
            .map(|_| (r.next() % 2001) as f32 / 1000.0 - 1.0)
            .collect()
    };
    let mut w = vec![T::zeros(); n * k / T::BLCK_SIZE];
    T::from_float(&noise(n * k), &mut w);
    for rows in [1usize, 2, 3, 4, 5, 7, 8, 9, 13, 22] {
        let x = noise(rows * k);
        let mut together = vec![0f32; rows * n];
        matmul((rows, k, n), &x, &w, &mut together).unwrap();
        for (x, together) in x.chunks_exact(k).zip(together.chunks_exact(n)) {
            let mut alone = vec![0f32; n];
            matmul((1, k, n), x, &w, &mut alone).unwrap();
            assert_eq!(alone, together, "{:?}, {rows} rows", T::DTYPE);
        }
    }
}

#[test]
fn several_rows_of_a_low_bit_format_are_each_the_row_alone() {
    rows_alone_and_together::<BlockIq2Xxs>();
    rows_alone_and_together::<BlockIq2Xs>();
    rows_alone_and_together::<BlockIq2S>();
    rows_alone_and_together::<BlockIq3Xxs>();
    rows_alone_and_together::<BlockIq3S>();
    rows_alone_and_together::<BlockIq1S>();
    rows_alone_and_together::<BlockIq1M>();
    rows_alone_and_together::<BlockQ2_0>();
    rows_alone_and_together::<BlockPq2_0>();
    rows_alone_and_together::<BlockPtq1_0>();
}

/// A GGUF names each by ggml's own number, and a weight stored in one
/// multiplies as its dequantized values do. `least`: how closely the simple
/// search this build quantizes with follows random weights, as a cosine.
#[test]
fn a_low_bit_weight_survives_a_gguf_and_multiplies_like_its_values() {
    let dev = Device::Cpu;
    let (n, k) = (24usize, 2 * SUPER);
    for (dtype, id, bytes_of_256, least) in [
        (GgmlDType::Iq2Xxs, 16u32, 66, 0.8f32),
        (GgmlDType::Iq2Xs, 17, 74, 0.8),
        (GgmlDType::Iq2S, 22, 82, 0.85),
        (GgmlDType::Iq3Xxs, 18, 98, 0.9),
        (GgmlDType::Iq3S, 21, 110, 0.95),
        (GgmlDType::Iq1S, 19, 50, 0.6),
        (GgmlDType::Iq1M, 29, 56, 0.6),
        (GgmlDType::Q2_0, 42, 72, 0.6),
        (GgmlDType::Pq2_0, 142, 68, 0.6),
        (GgmlDType::Ptq1_0, 143, 56, 0.6),
    ] {
        let mut r = XorShift(0x0bad_cafe);
        let mut noise = |rows: usize, k: usize| {
            let x: Vec<f32> = (0..rows * k)
                .map(|_| (r.next() % 2001) as f32 / 1000.0 - 1.0)
                .collect();
            Tensor::from_vec(x, (rows, k), &dev).unwrap()
        };
        let w = noise(n, k);
        let q = QTensor::quantize(&w, dtype).unwrap();
        assert_eq!(q.storage_size_in_bytes(), n * k / SUPER * bytes_of_256);

        let mut file = std::io::Cursor::new(Vec::new());
        gguf_file::write(&mut file, &[], &[("w", &q)]).unwrap();
        // ggml's tensor-info entry: name, dims, then the type as a u32.
        let raw = file.get_ref();
        let type_at = raw.iter().position(|&b| b == b'w').unwrap() + 1 + 4 + 2 * 8;
        let named = u32::from_le_bytes(raw[type_at..type_at + 4].try_into().unwrap());
        assert_eq!(named, id, "{dtype:?}");
        file.set_position(0);
        let content = gguf_file::Content::read(&mut file).unwrap();
        assert_eq!(content.tensor_infos["w"].ggml_dtype, dtype);
        let read = content.tensor(&mut file, "w", &dev).unwrap();
        let values = read.dequantize(&dev).unwrap();

        let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
        let (a, b) = (flat(&values), flat(&w));
        assert_eq!(a, flat(&q.dequantize(&dev).unwrap()), "{dtype:?}");
        let cosine = dot(&a, &b) / (dot(&a, &a) * dot(&b, &b)).sqrt();
        assert!(cosine > least, "{dtype:?}: {cosine}");

        let product = QMatMul::from_arc(std::sync::Arc::new(read)).unwrap();
        for rows in [1usize, 4, 9] {
            let x = noise(rows, k);
            let got = flat(&product.forward(&x).unwrap());
            let want = flat(&x.matmul(&values.t().unwrap()).unwrap());
            let largest = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (got, want) in got.iter().zip(&want) {
                assert!(
                    (got - want).abs() < 0.02 * largest,
                    "{dtype:?}, {rows} rows: {got} against {want}"
                );
            }
        }
    }
}

/// `BlockQ8K` and `BlockQ8_0` are what the inputs above are laid out as.
#[test]
fn the_activation_blocks_are_as_large_as_llama_cpps() {
    assert_eq!(std::mem::size_of::<BlockQ8K>(), 292);
    assert_eq!(std::mem::size_of::<BlockQ8_0>(), 34);
}
