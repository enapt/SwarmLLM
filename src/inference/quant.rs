//! Q8_0 group-wise activation quantization for inter-node hidden state transfer.
//!
//! Layout matches llama.cpp Q8_0 precedent:
//!   For every group of [`GROUP_SIZE`] (=32) f32 values:
//!     [f16 scale (2 bytes)][i8 q[0..32] (32 bytes)] = 34 bytes
//!
//! `scale = max(|x|) / 127`, `q[i] = round(x[i] / scale)` clamped to i8.
//! Dequant: `x[i] = q[i] * scale`.
//!
//! Compression ratio: 32 * 4 = 128 bytes f32  →  34 bytes Q8_0  =  ~3.76× reduction.
//!
//! When `num_elements % 32 != 0`, the trailing partial group is still emitted
//! as a full 34-byte block; only the first `num_elements % 32` lanes carry
//! valid values. Trailing lanes are zero-quantized and ignored on decode.

use half::f16;

pub const GROUP_SIZE: usize = 32;
pub const BLOCK_BYTES: usize = 2 + GROUP_SIZE; // f16 scale + 32 i8 values

/// Quantize a slice of f32 values to Q8_0 wire bytes.
///
/// Returns `ceil(values.len() / 32) * 34` bytes.
pub fn quantize_q8_0(values: &[f32]) -> Vec<u8> {
    let n = values.len();
    let num_blocks = n.div_ceil(GROUP_SIZE);
    let mut out = Vec::with_capacity(num_blocks * BLOCK_BYTES);
    for blk in 0..num_blocks {
        let start = blk * GROUP_SIZE;
        let end = (start + GROUP_SIZE).min(n);
        let chunk = &values[start..end];

        // Per-block absolute max (skip non-finite values defensively)
        let mut amax = 0.0f32;
        for &v in chunk {
            if v.is_finite() {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
        }
        let scale = if amax == 0.0 { 0.0 } else { amax / 127.0 };
        let inv_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };

        // Encode scale as f16
        out.extend_from_slice(&f16::from_f32(scale).to_le_bytes());

        // Quantize lanes; pad partial trailing group with zeros
        for lane in 0..GROUP_SIZE {
            let q = if lane < chunk.len() {
                let v = chunk[lane];
                let qf = (v * inv_scale).round();
                qf.clamp(-127.0, 127.0) as i8
            } else {
                0i8
            };
            out.push(q as u8);
        }
    }
    out
}

/// Dequantize Q8_0 bytes back to a `Vec<f32>` of length `num_elements`.
///
/// `bytes.len()` must equal `ceil(num_elements / 32) * 34`.
pub fn dequantize_q8_0(bytes: &[u8], num_elements: usize) -> Result<Vec<f32>, String> {
    let num_blocks = num_elements.div_ceil(GROUP_SIZE);
    let expected = num_blocks * BLOCK_BYTES;
    if bytes.len() != expected {
        return Err(format!(
            "Q8_0 byte length mismatch: got {}, expected {} ({} elements)",
            bytes.len(),
            expected,
            num_elements
        ));
    }
    let mut out = Vec::with_capacity(num_elements);
    let mut written = 0usize;
    for blk in 0..num_blocks {
        let off = blk * BLOCK_BYTES;
        let scale = f16::from_le_bytes([bytes[off], bytes[off + 1]]).to_f32();
        let qs = &bytes[off + 2..off + BLOCK_BYTES];
        let take = (num_elements - written).min(GROUP_SIZE);
        for &qb in &qs[..take] {
            let q = qb as i8;
            out.push(q as f32 * scale);
        }
        written += take;
    }
    Ok(out)
}

/// Number of bytes needed to encode `n` f32 values as Q8_0 — `None` rather
/// than a wrapped product when the multiply overflows, since `n` may come off
/// the wire. A wrapped length would be
/// SMALLER than the truth, so a caller sizing a payload check with it would
/// accept a buffer far too short and then read past what it validated.
pub fn q8_0_byte_len_checked(n: usize) -> Option<usize> {
    n.div_ceil(GROUP_SIZE).checked_mul(BLOCK_BYTES)
}

/// Hidden-state rows as 8-bit FLOATS over each block's scale (FUTURE_WORK
/// #757): Q8_0's blocks and bytes, with an error in proportion to each value
/// instead of to its block's largest.
///
/// Gemma 3 and 4 hold a hundredth of their channels near silence beside others
/// of a hundred thousand, and the norm in front of the next layer multiplies
/// exactly the silent ones back up (`docs/invariants/network.md` § "Gemma's rows
/// cross as 8-bit floats"). Q8_0 rounds a block of 32 to steps of its largest
/// value / 127, which erases them; here a value keeps 3 bits of its own.
///
/// A lane is `sign | 4 bits of exponent | 3 bits of mantissa`: magnitudes of 1,
/// 1.125 … 1.875 times a power of two, from 15·2³ units down to 8·2⁻¹¹, and even
/// steps of 2⁻¹¹ units below that. The f16 scale is one unit, the block's largest
/// over 120.
///
/// Prior art: "FP8 Formats for Deep Learning" (Micikevicius et al., arXiv
/// 2209.05433) — E4M3 with a scale a tensor, chosen for activations for this
/// reason; ours is one scale a block of 32, Q8_0's, so neither a row's length on
/// the wire nor anything priced by it moves.
pub mod float8 {
    use super::{f16, BLOCK_BYTES, GROUP_SIZE};

    /// The largest magnitude a lane says, in units: 1.875 · 2⁶.
    const MOST: f32 = 120.0;
    /// The least magnitude with an exponent of its own, in units: 2⁻⁸.
    const LEAST_NORMAL: f32 = 1.0 / 256.0;
    /// Steps a unit below it: 2¹¹.
    const EVEN_STEPS: f32 = 2048.0;
    /// `LEAST_NORMAL`'s f32 bits over the 20 mantissa bits a lane drops, less
    /// the 8 even steps under it.
    const BELOW: u32 = ((127 - 8) << 3) - 8;

    /// `ceil(values.len() / 32) * 34` bytes. A block holding a value that is not
    /// finite says so (its scale is not a number), so whoever reads it refuses
    /// the rows, as f32 rows are refused.
    pub fn encode(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len().div_ceil(GROUP_SIZE) * BLOCK_BYTES);
        for block in values.chunks(GROUP_SIZE) {
            let finite = block.iter().all(|v| v.is_finite());
            let largest = block.iter().fold(0f32, |most, v| most.max(v.abs()));
            let unit = if finite {
                f16::from_f32(largest / MOST)
            } else {
                f16::NAN
            };
            out.extend_from_slice(&unit.to_le_bytes());
            let unit = unit.to_f32();
            let per_unit = if unit > 0.0 && unit.is_finite() {
                1.0 / unit
            } else {
                0.0
            };
            out.extend(block.iter().map(|v| lane(v * per_unit)));
            out.extend(std::iter::repeat_n(0u8, GROUP_SIZE - block.len()));
        }
        out
    }

    /// The nearest lane to `v`, in units.
    fn lane(v: f32) -> u8 {
        let size = v.abs().min(MOST);
        let code = if size < LEAST_NORMAL {
            (size * EVEN_STEPS).round() as u32
        } else {
            // The mantissa rounded to 3 bits; a carry moves the exponent.
            ((size.to_bits() + (1 << 19)) >> 20) - BELOW
        };
        let sign = if v.is_sign_negative() { 0x80 } else { 0 };
        sign | code.min(0x7F) as u8
    }

    fn units_of(lane: u8) -> f32 {
        let code = u32::from(lane & 0x7F);
        let size = if code < 8 {
            code as f32 / EVEN_STEPS
        } else {
            f32::from_bits((code + BELOW) << 20)
        };
        if lane & 0x80 != 0 {
            -size
        } else {
            size
        }
    }

    /// The `count` values of [`encode`]'s bytes.
    pub fn decode(bytes: &[u8], count: usize) -> Result<Vec<f32>, String> {
        static UNITS: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
        let units = UNITS.get_or_init(|| std::array::from_fn(|lane| units_of(lane as u8)));
        if super::q8_0_byte_len_checked(count) != Some(bytes.len()) {
            return Err(format!(
                "8-bit float rows: {} bytes for {count} values",
                bytes.len()
            ));
        }
        let mut out = Vec::with_capacity(count);
        for block in bytes.as_chunks::<BLOCK_BYTES>().0 {
            let unit = f16::from_le_bytes([block[0], block[1]]).to_f32();
            let take = (count - out.len()).min(GROUP_SIZE);
            out.extend(
                block[2..2 + take]
                    .iter()
                    .map(|&lane| units[usize::from(lane)] * unit),
            );
        }
        Ok(out)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Every lane is read back as itself, and any value within a sixteenth
        /// of its own size, down to a 30,000th of its block's largest.
        #[test]
        fn a_quiet_value_beside_a_loud_one_keeps_its_own_digits() {
            for code in 0..=255u8 {
                let back = lane(units_of(code));
                assert!(back == code || code == 0x80 && back & 0x7F == 0, "{code}");
            }
            assert_eq!(units_of(0x7F), MOST);
            assert_eq!(units_of(8), LEAST_NORMAL);
            for loud in [1.6f32, 130.0, 60_000.0, 1_500_000.0] {
                let mut block: Vec<f32> = (0..GROUP_SIZE)
                    .map(|i| loud * 0.71f32.powi(i as i32) * if i % 3 == 0 { -1.0 } else { 1.0 })
                    .collect();
                block.swap(0, 17);
                let (floats, even) = (
                    decode(&encode(&block), block.len()).unwrap(),
                    super::super::dequantize_q8_0(
                        &super::super::quantize_q8_0(&block),
                        block.len(),
                    )
                    .unwrap(),
                );
                let mut erased = 0;
                for ((v, f), e) in block.iter().zip(&floats).zip(&even) {
                    assert!((v - f).abs() <= v.abs() / 15.0, "{v} read as {f}");
                    erased += usize::from(*e == 0.0);
                }
                assert!(erased > 8, "Q8_0 loses the quiet ones: {erased}");
            }
        }

        /// Q8_0's length for every count, a short last block and silence read
        /// back, and a value that is not finite never read back as one.
        #[test]
        fn its_blocks_are_q8_0s_and_a_broken_value_stays_broken() {
            for count in [1usize, 31, 32, 33, 96] {
                let values: Vec<f32> = (0..count).map(|i| i as f32 - 7.0).collect();
                let bytes = encode(&values);
                assert_eq!(bytes.len(), super::super::quantize_q8_0(&values).len());
                let back = decode(&bytes, count).unwrap();
                assert_eq!(back.len(), count);
                assert!(values
                    .iter()
                    .zip(&back)
                    .all(|(a, b)| (a - b).abs() <= a.abs() / 15.0));
                assert!(decode(&bytes[1..], count).is_err());
                assert!(decode(&bytes, count + 32).is_err());
            }
            assert_eq!(decode(&encode(&[0.0; 32]), 32).unwrap(), vec![0.0; 32]);
            for broken in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut values = vec![1.0; 64];
                values[40] = broken;
                let back = decode(&encode(&values), 64).unwrap();
                assert!(back[..32].iter().all(|v| v.is_finite()));
                assert!(back[32..].iter().any(|v| !v.is_finite()));
            }
        }

        /// No family is on both lists: rows sent as floats are never rotated.
        #[test]
        fn a_family_sent_as_floats_is_never_rotated() {
            use crate::inference::model_arch::ModelArch;
            for family in super::super::rotated::MEASURED_ON {
                assert!(!ModelArch::from_gguf_arch(family).rows_cross_as_floats());
            }
            assert!(ModelArch::Gemma3.rows_cross_as_floats());
            assert!(ModelArch::Gemma4.rows_cross_as_floats());
        }
    }
}

/// A prompt pass's hidden-state rows in fewer bits than Q8_0 (FUTURE_WORK #647).
///
/// A far split's prompt pass is bound by the bytes a row: the 27B's 2,072-token
/// prompt crossed ~11 MB each way as Q8_0 and spent ~8 of its ~10 s on the link.
/// Each row is rotated by an orthonormal 32-wide Walsh-Hadamard transform a
/// block at a time, which spreads a block's largest value over all 32 lanes, then
/// quantized to `bits` (4-8) a value, symmetric, one f16 scale a block — 0.69
/// bytes a value at 5 bits against Q8_0's 1.06. A row carrying a massive
/// activation (the first row always; any row whose largest value stands
/// [`rotated::OUTLIER_FACTOR`] × above the median row's) stays Q8_0, unrotated.
///
/// Measured before it was built (`examples/activation_width_probe.rs`, a
/// ~2,000-token prompt, the logits' KL against an f32 reference along a
/// teacher-forced reply): at 5 bits Llama-3.1-8B 1.3e-3 against Q8_0's 1.0e-3
/// and Qwen3.5-4B 5.7e-4 against 2.7e-4, the reference's top token kept at 49
/// of 49 positions in both; 4 bits rotated with no outlier rows lost 4 of 49.
///
/// Prior art: Petals/SWARM send 8-bit blockwise; Dong et al. (2411.07942) keep
/// the outlier features exact at 4 bits; 2509.23202 rotates 32-wide blocks
/// before INT4; Sun et al. (2402.17762) locate the massive activations.
///
/// Payload: `[bits: u8][a bit a row, set = Q8_0: ceil(rows / 8) bytes]`, then
/// each row in order — Q8_0 blocks ([`BLOCK_BYTES`]) or `bits` blocks
/// (`2 + 4 * bits` bytes: an f16 scale, 32 values of `bits` packed low bit
/// first). A row's length must be a whole number of 32-value blocks.
pub mod rotated {
    use super::{dequantize_q8_0, quantize_q8_0, BLOCK_BYTES, GROUP_SIZE};
    use half::f16;

    /// A row stays Q8_0 when its largest value stands this many times above
    /// the median row's (the probe's Llama-3.1-8B: 322 against 1.4).
    pub const OUTLIER_FACTOR: f32 = 8.0;
    /// The architectures (`general.architecture`) whose hidden rows this
    /// encoding was MEASURED on; every other family's cross as Q8_0
    /// (FUTURE_WORK #672).
    ///
    /// Rotating a block spreads its rounding error evenly over its 32
    /// channels, the quiet ones too. A layer reads its input over the row's
    /// RMS TIMES a learned weight a channel, and Gemma 4 holds ~1% of its
    /// channels near silence (0.001 where the median one is 1.6) under weights
    /// up to 480 against a median 0.21: at 5 bits the error after the next
    /// norm was 4.2 times the signal and every split reply was garbage, on
    /// v0.3.356 and .357. The other nine architectures weigh their channels
    /// within ~5x of each other and read the same rows within 1-9%.
    ///
    /// A family joins only with `examples/activation_width_probe.rs` run on it
    /// (`SWARM_AW_ROWS=1` for the rows, the KL for the reply): that the codec
    /// held on another family says nothing of it.
    pub(super) const MEASURED_ON: [&str; 10] = [
        "gemma2",
        "glm4",
        "gpt-oss",
        "llama",
        "phi3",
        "qwen2",
        "qwen3",
        "qwen35",
        "qwen35moe",
        "qwen3moe",
    ];

    /// May rows of a model of `architecture` cross in this encoding
    /// ([`MEASURED_ON`])?
    pub fn measured_on(architecture: &str) -> bool {
        MEASURED_ON.contains(&architecture)
    }

    /// The widths this encoding carries; 8 is the rotated 8-bit form.
    pub const BITS: std::ops::RangeInclusive<u8> = 4..=8;

    /// The orthonormal 32-point Walsh-Hadamard transform, its own inverse.
    fn rotate(block: &mut [f32; GROUP_SIZE]) {
        let mut h = 1;
        while h < GROUP_SIZE {
            for i in (0..GROUP_SIZE).step_by(h * 2) {
                for j in i..i + h {
                    let (a, b) = (block[j], block[j + h]);
                    block[j] = a + b;
                    block[j + h] = a - b;
                }
            }
            h *= 2;
        }
        let norm = 1.0 / (GROUP_SIZE as f32).sqrt();
        block.iter_mut().for_each(|x| *x *= norm);
    }

    fn block_bytes(bits: u8) -> usize {
        2 + 4 * bits as usize
    }

    /// What a value weighs in a `bits` block, in bytes — 0.6875 at 5 bits
    /// against Q8_0's 34/32: the figure a planner prices rows that cross
    /// rotated by (`scheduler::PromptRowWidth`). A row kept at Q8_0 as an
    /// outlier and the payload's few header bytes are left out: a handful of
    /// rows in thousands.
    pub fn bytes_per_value(bits: u8) -> f32 {
        block_bytes(bits) as f32 / GROUP_SIZE as f32
    }

    fn largest(row: &[f32]) -> f32 {
        row.iter().fold(0f32, |m, v| m.max(v.abs()))
    }

    /// `values` as rows of `row_len`, encoded — `None` where the shape does
    /// not fit the encoding (a row not whole blocks, no rows, a width outside
    /// [`BITS`]) and the caller sends Q8_0, and where a value is not finite:
    /// rows that arrived from a peer then go on as they came, and the next
    /// segment's reader refuses them as before, rather than meeting
    /// well-formed zeros (security review 2026-12-20; gotcha #98).
    pub fn encode(values: &[f32], row_len: usize, bits: u8) -> Option<Vec<u8>> {
        if row_len == 0
            || !row_len.is_multiple_of(GROUP_SIZE)
            || values.is_empty()
            || !values.len().is_multiple_of(row_len)
            || !BITS.contains(&bits)
            || !values.iter().all(|v| v.is_finite())
        {
            return None;
        }
        let rows = values.len() / row_len;
        let peaks: Vec<f32> = values.chunks(row_len).map(largest).collect();
        let mut sorted = peaks.clone();
        sorted.sort_by(f32::total_cmp);
        let median = sorted[rows / 2];
        let kept_whole = |r: usize| r == 0 || (median > 0.0 && peaks[r] > OUTLIER_FACTOR * median);
        let blocks = row_len / GROUP_SIZE;
        let mut out = Vec::with_capacity(1 + rows.div_ceil(8) + rows * blocks * block_bytes(bits));
        out.push(bits);
        let mut map = vec![0u8; rows.div_ceil(8)];
        for r in (0..rows).filter(|&r| kept_whole(r)) {
            map[r / 8] |= 1 << (r % 8);
        }
        out.extend_from_slice(&map);
        let levels = ((1u32 << (bits - 1)) - 1) as f32;
        for (r, row) in values.chunks(row_len).enumerate() {
            if kept_whole(r) {
                out.extend_from_slice(&quantize_q8_0(row));
                continue;
            }
            for chunk in row.as_chunks::<GROUP_SIZE>().0 {
                let mut block = [0f32; GROUP_SIZE];
                block.copy_from_slice(chunk);
                rotate(&mut block);
                let amax = block.iter().fold(0f32, |m, v| m.max(v.abs()));
                let scale = f16::from_f32(amax / levels);
                if !scale.is_finite() {
                    // A block past f16's range would decode as NaN: Q8_0's
                    // own wider scale carries it, or refuses it the same way.
                    return None;
                }
                out.extend_from_slice(&scale.to_le_bytes());
                let step = scale.to_f32();
                let inv = if step > 0.0 { 1.0 / step } else { 0.0 };
                let (mut acc, mut held) = (0u64, 0u32);
                for v in block {
                    let q = ((v * inv).round().clamp(-levels, levels) + levels) as u64;
                    acc |= q << held;
                    held += bits as u32;
                    while held >= 8 {
                        out.push(acc as u8);
                        acc >>= 8;
                        held -= 8;
                    }
                }
            }
        }
        Some(out)
    }

    /// How many bytes an encoded payload of `rows` × `row_len` values takes,
    /// read off its own first bytes — `None` for a width outside [`BITS`], a
    /// row not whole blocks, a payload too short to say, or an overflow. The
    /// shape comes off the wire: every product is checked.
    pub fn payload_len(payload: &[u8], rows: usize, row_len: usize) -> Option<usize> {
        let bits = *payload.first()?;
        if !BITS.contains(&bits) || row_len == 0 || !row_len.is_multiple_of(GROUP_SIZE) {
            return None;
        }
        let blocks = row_len / GROUP_SIZE;
        let map_len = rows.div_ceil(8);
        let map = payload.get(1..1usize.checked_add(map_len)?)?;
        // A bit past the last row names no row: refused, so the count below
        // is the rows the decoder reads whole.
        if !rows.is_multiple_of(8) && map.last()? >> (rows % 8) != 0 {
            return None;
        }
        let whole: usize = map.iter().map(|b| b.count_ones() as usize).sum();
        let whole_bytes = whole.checked_mul(blocks)?.checked_mul(BLOCK_BYTES)?;
        let low_bytes = (rows - whole)
            .checked_mul(blocks)?
            .checked_mul(block_bytes(bits))?;
        1usize
            .checked_add(map_len)?
            .checked_add(whole_bytes)?
            .checked_add(low_bytes)
    }

    /// The values of a payload [`payload_len`] measured.
    pub fn decode(payload: &[u8], rows: usize, row_len: usize) -> Result<Vec<f32>, String> {
        let need = payload_len(payload, rows, row_len).ok_or_else(|| {
            format!("rotated rows: a payload of {rows} × {row_len} does not parse")
        })?;
        if payload.len() < need {
            return Err(format!(
                "rotated rows: {} bytes, {need} needed for {rows} × {row_len}",
                payload.len()
            ));
        }
        let bits = payload[0];
        let levels = ((1u32 << (bits - 1)) - 1) as f32;
        let mask = (1u64 << bits) - 1;
        let blocks = row_len / GROUP_SIZE;
        let map = &payload[1..1 + rows.div_ceil(8)];
        let mut at = 1 + map.len();
        let mut out = Vec::with_capacity(rows * row_len);
        for r in 0..rows {
            if map[r / 8] & (1 << (r % 8)) != 0 {
                let len = blocks * BLOCK_BYTES;
                out.extend(dequantize_q8_0(&payload[at..at + len], row_len)?);
                at += len;
                continue;
            }
            for _ in 0..blocks {
                let step = f16::from_le_bytes([payload[at], payload[at + 1]]).to_f32();
                let packed = &payload[at + 2..at + block_bytes(bits)];
                at += block_bytes(bits);
                let mut block = [0f32; GROUP_SIZE];
                let (mut acc, mut held, mut next) = (0u64, 0u32, 0usize);
                for v in block.iter_mut() {
                    while held < bits as u32 {
                        acc |= (packed[next] as u64) << held;
                        next += 1;
                        held += 8;
                    }
                    *v = ((acc & mask) as f32 - levels) * step;
                    acc >>= bits;
                    held -= bits as u32;
                }
                rotate(&mut block);
                out.extend_from_slice(&block);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn exact_block_size_roundtrip() {
        let vals: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.1).collect();
        let bytes = quantize_q8_0(&vals);
        assert_eq!(bytes.len(), 34);
        let recovered = dequantize_q8_0(&bytes, 32).unwrap();
        assert_eq!(recovered.len(), 32);
        // Per-block scale = 1.6/127 ≈ 0.0126 → max quant error ≈ 0.0063
        let err = max_abs_err(&vals, &recovered);
        assert!(err < 0.01, "max err {err} too high");
    }

    #[test]
    fn partial_trailing_block() {
        // 50 elements → 2 blocks (one full, one with 18 valid lanes)
        let vals: Vec<f32> = (0..50).map(|i| (i as f32) * 0.05 - 1.0).collect();
        let bytes = quantize_q8_0(&vals);
        assert_eq!(bytes.len(), 2 * 34);
        let recovered = dequantize_q8_0(&bytes, 50).unwrap();
        assert_eq!(recovered.len(), 50);
        let err = max_abs_err(&vals, &recovered);
        assert!(err < 0.02, "max err {err} too high");
    }

    #[test]
    fn all_zeros_roundtrip() {
        let vals = vec![0.0f32; 64];
        let bytes = quantize_q8_0(&vals);
        let recovered = dequantize_q8_0(&bytes, 64).unwrap();
        assert!(recovered.iter().all(|&v| v == 0.0));
    }

    /// SWARM-SPEC Layer 0 quality gate: simulate representative
    /// post-LayerNorm hidden-state distributions and verify that Q8_0
    /// round-trip error stays under the published quality threshold.
    /// Hidden states after LayerNorm are approximately N(0, 1) with
    /// occasional outliers (3-5σ on GLU activations).
    #[test]
    fn quality_gate_typical_hidden_state_distribution() {
        // Pseudo-Gaussian via Box-Muller from a deterministic LCG so the
        // test is reproducible without pulling in `rand`.
        let mut seed: u64 = 0x00c0_ffee_1234_5678;
        let mut next_u01 = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as f32 / (1u64 << 31) as f32
        };
        let mut next_normal = || {
            // Box-Muller. Guard against u1==0 to avoid log(0).
            let mut u1 = next_u01();
            if u1 < 1e-9 {
                u1 = 1e-9;
            }
            let u2 = next_u01();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
        };

        let n_total = 4096; // typical hidden_dim
        let mut vals: Vec<f32> = (0..n_total).map(|_| next_normal()).collect();
        // Inject occasional outliers (3-5σ) every ~100 lanes to simulate
        // GLU activations / attention-output spikes.
        for i in (0..n_total).step_by(100) {
            vals[i] = if i % 200 == 0 { 4.5 } else { -3.5 };
        }

        let bytes = quantize_q8_0(&vals);
        let recovered = dequantize_q8_0(&bytes, n_total).unwrap();
        let l_inf = max_abs_err(&vals, &recovered);
        // Per-block max(|x|)/127 → typical block scale ~3/127 ≈ 0.024;
        // outlier blocks get scale ~5/127 ≈ 0.04 (max half-step error).
        // L∞ across all lanes should be < 0.05.
        assert!(
            l_inf < 0.05,
            "Q8_0 L∞ error {l_inf} exceeds 0.05 — quality gate failure for hidden-state distribution"
        );
        // Mean absolute error should be much smaller — the bulk of
        // values quantize cleanly.
        let mae: f32 = vals
            .iter()
            .zip(recovered.iter())
            .map(|(x, y)| (x - y).abs())
            .sum::<f32>()
            / n_total as f32;
        assert!(
            mae < 0.01,
            "Q8_0 mean-abs-error {mae} exceeds 0.01 — quality gate marginal for hidden-state distribution"
        );
    }

    #[test]
    fn outlier_block_isolated() {
        // Outlier in one block must not degrade the next block's precision.
        let mut vals = vec![0.01f32; 32]; // small values
        vals.extend(std::iter::repeat_n(100.0f32, 32)); // outlier-only block
        vals.extend(std::iter::repeat_n(0.01f32, 32)); // small values
        let bytes = quantize_q8_0(&vals);
        let recovered = dequantize_q8_0(&bytes, 96).unwrap();
        // First and third blocks should round-trip nearly exactly because
        // their local scale is tiny.
        let err_block_0 = max_abs_err(&vals[..32], &recovered[..32]);
        let err_block_2 = max_abs_err(&vals[64..], &recovered[64..]);
        assert!(
            err_block_0 < 1e-4,
            "block 0 contaminated by outliers: err={err_block_0}"
        );
        assert!(
            err_block_2 < 1e-4,
            "block 2 contaminated by outliers: err={err_block_2}"
        );
    }

    /// Rows of a hidden state as a prompt pass carries them: most values near
    /// one, a few channels larger, and the first row carrying a massive
    /// activation in one channel (Llama-3.1-8B's: 322 against a median of 1.4).
    fn prompt_rows(rows: usize, width: usize) -> Vec<f32> {
        let mut seed: u64 = 0x5eed_0647;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let mut v: Vec<f32> = (0..rows * width).map(|_| next()).collect();
        for r in 0..rows {
            v[r * width + 7] *= 4.0;
        }
        v[788 % width] = 322.0;
        v
    }

    fn rms(a: &[f32], b: &[f32]) -> f32 {
        (a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f32>() / a.len() as f32).sqrt()
    }

    #[test]
    fn rotated_rows_come_back_within_their_widths_step_and_smaller() {
        let (rows, width) = (24, 256);
        let v = prompt_rows(rows, width);
        let q8 = quantize_q8_0(&v);
        let mut last = 0.0;
        for bits in [8u8, 6, 5, 4] {
            let bytes = rotated::encode(&v, width, bits).unwrap();
            assert_eq!(
                rotated::payload_len(&bytes, rows, width),
                Some(bytes.len()),
                "{bits} bits: the length read off the payload is the payload's"
            );
            let back = rotated::decode(&bytes, rows, width).unwrap();
            assert_eq!(back.len(), v.len());
            // Rows after the first are values in [-4, 4]: an RMS error under
            // one step of the width's grid at that scale.
            let err = rms(&v[width..], &back[width..]);
            let step = 4.0 / ((1u32 << (bits - 1)) - 1) as f32;
            assert!(
                err < step,
                "{bits} bits: RMS {err} against a step of {step}"
            );
            assert!(err >= last, "{bits} bits erred less than a wider width");
            last = err;
            if bits <= 6 {
                assert!(
                    bytes.len() < q8.len(),
                    "{bits} bits: {} bytes against Q8_0's {}",
                    bytes.len(),
                    q8.len()
                );
            }
        }
    }

    #[test]
    fn a_row_carrying_a_massive_activation_stays_q8_0() {
        let (rows, width) = (16, 128);
        let mut v = prompt_rows(rows, width);
        // A delimiter token's row far above the median, past the first row.
        v[9 * width + 3] = 60.0;
        let bytes = rotated::encode(&v, width, 5).unwrap();
        let map = bytes[1] as u16 | (bytes[2] as u16) << 8;
        assert_eq!(
            map,
            1 | 1 << 9,
            "the first row and the outlier row are kept whole"
        );
        let back = rotated::decode(&bytes, rows, width).unwrap();
        let whole = dequantize_q8_0(&quantize_q8_0(&v[9 * width..10 * width]), width).unwrap();
        assert_eq!(&back[9 * width..10 * width], whole.as_slice());
        let first = dequantize_q8_0(&quantize_q8_0(&v[..width]), width).unwrap();
        assert_eq!(&back[..width], first.as_slice());
    }

    #[test]
    fn a_rotated_payload_off_the_wire_is_measured_before_it_is_read() {
        let (rows, width) = (5, 64);
        let bytes = rotated::encode(&prompt_rows(rows, width), width, 5).unwrap();
        // One byte short, a width the encoding does not carry, a map claiming
        // more rows whole than are there, a row not whole blocks.
        assert!(rotated::decode(&bytes[..bytes.len() - 1], rows, width).is_err());
        let mut odd = bytes.clone();
        odd[0] = 3;
        assert!(rotated::decode(&odd, rows, width).is_err());
        let mut all = bytes.clone();
        all[1] = 0x1f;
        assert!(
            rotated::decode(&all, rows, width).is_err(),
            "longer than the bytes present"
        );
        let mut past = bytes.clone();
        past[1] |= 0x20;
        assert!(
            rotated::payload_len(&past, rows, width).is_none(),
            "a bit past the last row"
        );
        assert!(rotated::payload_len(&bytes, rows, 48).is_none());
        assert!(rotated::payload_len(&[5], usize::MAX, 32).is_none());
        assert!(
            rotated::encode(&[1.0; 48], 48, 5).is_none(),
            "a row not whole blocks is Q8_0's"
        );
        assert!(rotated::encode(&[1.0; 64], 32, 9).is_none());
        // Every row that large, so none stands out to be kept Q8_0.
        let mut huge = prompt_rows(rows, width);
        for r in 0..rows {
            // Rotated, its block's peak is ~1/√32 of it: past 65,504 × 15.
            huge[r * width + 1] = 2.0e7;
        }
        assert!(
            rotated::encode(&huge, width, 5).is_none(),
            "a scale past f16 is Q8_0's"
        );
        // A peer's NaN is never laundered into well-formed zeros: the rows go
        // on as they came, for the next reader to refuse.
        for bad in [f32::NAN, f32::INFINITY] {
            let mut rows_with_it = prompt_rows(rows, width);
            rows_with_it[3 * width + 7] = bad;
            assert!(rotated::encode(&rows_with_it, width, 5).is_none(), "{bad}");
        }
    }

    #[test]
    fn wrong_byte_length_rejected() {
        let bad = vec![0u8; 33];
        assert!(dequantize_q8_0(&bad, 32).is_err());
    }

    #[test]
    fn typical_hidden_state_quality() {
        // Simulate a typical post-LayerNorm hidden state slice (zero-mean unit-var).
        let n = 4096; // hidden_dim
        let vals: Vec<f32> = (0..n)
            .map(|i| {
                let phase = i as f32 * 0.07;
                phase.sin() + 0.3 * (phase * 3.1).cos()
            })
            .collect();
        let bytes = quantize_q8_0(&vals);
        assert_eq!(Some(bytes.len()), q8_0_byte_len_checked(n));
        let recovered = dequantize_q8_0(&bytes, n).unwrap();

        // Compression ratio
        let ratio = (n * 4) as f32 / bytes.len() as f32;
        assert!(
            ratio > 3.5,
            "Q8_0 should give >3.5× compression, got {ratio}"
        );

        // RMS error must be far below the activation magnitude (~1.0)
        let rms: f32 = (vals
            .iter()
            .zip(recovered.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / n as f32)
            .sqrt();
        assert!(rms < 0.005, "RMS error {rms} above tolerance");
    }
}
