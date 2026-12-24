//! How few bits can a split's hidden states cross in, before the reply moves?
//! (FUTURE_WORK #647 — the kill criterion, run before anything is built.)
//!
//! A far split's prompt pass is bound by the bytes a row: the 27B's 2,072-token
//! prompt sent ~11 MB each way as Q8_0 (32 int8 and an f16 scale a block) and
//! spent ~10 of its ~11 s on the link. This drives two real segments of a real
//! model in one process — `[0, k)` and `[k, n)`, as two computers hold them —
//! and round-trips the PROMPT's boundary rows through each codec, the decode
//! steps' rows through Q8_0 as production sends them (f32 in the reference).
//!
//! The continuation is teacher-forced on the reference's greedy tokens, so each
//! arm is read at the same positions: the logits' KL against the reference,
//! whether its top token is the reference's, and the probability it gives the
//! reference's token. A codec that moves the reply shows here first.
//!
//! Arms: `ref` (f32 everywhere), `q8` (today), then `bN` / `bNr` — N bits a
//! value, uniform signed, one f16 absmax scale a block of 32, `r` = a 32-wide
//! Hadamard inside each block before quantizing (2509.23202) — with rows whose
//! absmax stands `SWARM_AW_OUTLIER` (8) × above the median row's kept at Q8_0
//! (the massive activations of Sun et al. 2402.17762), and `*x` arms without
//! that exemption, to see the trap; `f8` — the product's 8-bit floats (#757);
//! `eE/B` — 8-bit floats with E exponent bits over a block of B; `bf16`. `SWARM_AW_ARMS` names the arms to run.
//!
//! ```bash
//! SWARM_AW_MODEL=~/.local/share/swarmllm-test-models/qwen-qwen3.5-4b-q4-k-m \
//!   cargo run --release --example activation_width_probe
//! ```
//!
//! `SWARM_AW_SPLIT` (0.33) is the share of layers before the boundary,
//! `SWARM_AW_DECODE` (48) the continuation's length, `SWARM_AW_TEXT` a file to
//! read the prompt from (default: the lease the 27B field runs ask about).
//!
//! `SWARM_AW_CHECK=2,4,8,16,32` asks another question: does a check of several
//! rows read them as steps of one do ([`checks_against_steps`])?
//!
//! `SWARM_AW_THREE=1` runs FUTURE_WORK #651's kill criterion instead: three
//! segments shaped as the 27B field split (`[0, k1)` here, `[k1, k2)` far,
//! `[k2, n)` here again; `SWARM_AW_SPLIT2`, 0.98, places the second cut), the
//! far run returning its rows or what it ADDED to them ([`three_segments`]).

use std::path::{Path, PathBuf};

use candle_core::{Device, Tensor};
use swarmllm::inference::split::{bytes_to_tensor, tensor_to_bytes_q8_0, KvCacheStore, SplitModel};
use swarmllm_types::{ModelManifest, ShardTensorEntry};

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn shellexpand(p: &str) -> String {
    match (p.strip_prefix("~/"), std::env::var("HOME")) {
        (Some(rest), Ok(home)) => format!("{home}/{rest}"),
        _ => p.to_string(),
    }
}

/// One contiguous layer range as its own segment, as a node holding part of a
/// model loads it (`failover_kv_probe`'s loader).
fn load_segment(
    model_dir: &Path,
    layer_start: usize,
    layer_end: usize,
    is_first: bool,
    is_last: bool,
) -> anyhow::Result<SplitModel> {
    swarmllm::inference::split::ensure_gguf_header(model_dir)
        .map_err(|e| anyhow::anyhow!("gguf header: {e}"))?;
    let manifest: ModelManifest =
        serde_json::from_slice(&std::fs::read(model_dir.join("manifest.json"))?)?;
    let mut shard_files: Vec<(u32, PathBuf)> = manifest
        .shards
        .iter()
        .map(|s| (s.index, model_dir.join(format!("shard_{:03}.bin", s.index))))
        .filter(|(_, p)| p.exists())
        .collect();
    shard_files.sort_by_key(|(i, _)| *i);
    anyhow::ensure!(
        shard_files.len() == manifest.shards.len()
            || std::env::var("SWARM_AW_ROWS_ONLY").as_deref() == Ok("1"),
        "need every shard of {}: have {} of {}",
        model_dir.display(),
        shard_files.len(),
        manifest.shards.len()
    );
    let tensor_entries: Vec<Vec<ShardTensorEntry>> = shard_files
        .iter()
        .map(|(idx, _)| {
            manifest
                .shards
                .iter()
                .find(|s| s.index == *idx)
                .map(|s| s.tensors.clone())
                .unwrap_or_default()
        })
        .collect();
    // `SWARM_AW_CARD=1`: on the graphics card, whose products read a row as it
    // is. A processor's round it to 8 bits themselves, an error of the size
    // measured here.
    let load = if std::env::var("SWARM_AW_CARD").as_deref() == Ok("1") {
        SplitModel::load_from_shards
    } else {
        SplitModel::load_from_shards_cpu
    };
    load(
        model_dir,
        shard_files,
        &tensor_entries,
        manifest.total_size_bytes,
        layer_start,
        layer_end,
        is_first,
        is_last,
    )
    .map_err(|e| anyhow::anyhow!("load {layer_start}..{layer_end}: {e}"))
}

/// A codec for the prompt's boundary rows.
#[derive(Clone, Copy)]
enum Codec {
    F32,
    /// Production's encoder and decoder.
    Q8,
    Bits {
        bits: u32,
        rotate: bool,
        exempt_outliers: bool,
    },
    /// Production's narrowing as it runs on a node: the worker's Q8_0 rows,
    /// decoded and re-encoded by `quant::rotated` at `bits` (`wN`).
    Wire(u8),
    /// `Wire` for the prompt AND every decode step's row (`wNd`, #650's
    /// follow-up), each step's row narrowed as the SECOND row of a payload:
    /// the codec keeps a payload's first row at Q8_0 (`rotated::encode`), so a
    /// step's one row sent alone never narrows — the first run of this arm
    /// matched `wN` to every digit for that reason (2026-12-20). Paired with a
    /// copy of itself, it is never kept whole as an outlier either — harsher
    /// than production, which keeps a massive row of a check whole.
    WireDecode(u8),
    /// The product's own 8-bit floats (`quant::float8`, FUTURE_WORK #757), the
    /// prompt's rows and every step's.
    Float8,
    /// 8-bit floats with this many exponent bits and the rest mantissa, over
    /// the absmax of a block of this many values: how many bits of each.
    Minifloat(i32, usize),
    /// A 16-bit float with an f32's range (bf16), the prompt's rows and every
    /// step's.
    Bf16,
}

impl Codec {
    fn name(self) -> String {
        match self {
            Codec::F32 => "ref".into(),
            Codec::Q8 => "q8".into(),
            Codec::Wire(bits) => format!("w{bits}"),
            Codec::WireDecode(bits) => format!("w{bits}d"),
            Codec::Float8 => "f8".into(),
            Codec::Minifloat(exponent, block) => format!("e{exponent}/{block}"),
            Codec::Bf16 => "bf16".into(),
            Codec::Bits {
                bits,
                rotate,
                exempt_outliers,
            } => format!(
                "b{bits}{}{}",
                if rotate { "r" } else { "" },
                if exempt_outliers { "" } else { "x" }
            ),
        }
    }
}

/// The orthonormal 32-point Walsh-Hadamard transform, its own inverse.
fn fwht32(v: &mut [f32]) {
    let mut h = 1;
    while h < 32 {
        for i in (0..32).step_by(h * 2) {
            for j in i..i + h {
                let (a, b) = (v[j], v[j + h]);
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
        h *= 2;
    }
    let norm = 1.0 / (32f32).sqrt();
    v.iter_mut().for_each(|x| *x *= norm);
}

/// Quantize a block in place to a signed uniform grid of `bits`, one f16
/// absmax scale (Q8_0's shape at 8 bits).
fn quantize_block(v: &mut [f32], bits: u32) {
    let levels = ((1u32 << (bits - 1)) - 1) as f32;
    let amax = v.iter().fold(0f32, |m, x| m.max(x.abs()));
    if amax == 0.0 {
        return;
    }
    let scale = half::f16::from_f32(amax / levels).to_f32();
    if scale == 0.0 {
        v.iter_mut().for_each(|x| *x = 0.0);
        return;
    }
    v.iter_mut()
        .for_each(|x| *x = (*x / scale).round().clamp(-levels, levels) * scale);
}

/// A block in place as 8-bit floats of `exponent` bits of exponent, the rest
/// mantissa: the block's largest is the format's, even steps below its least
/// normal one.
fn minifloat_block(v: &mut [f32], exponent: i32) {
    let mantissa = 7 - exponent;
    let top = (1 << (exponent - 1)) - 2;
    let least = top - (1 << exponent) + 2;
    let most = (2.0 - 2f32.powi(-mantissa)) * 2f32.powi(top);
    let amax = v.iter().fold(0f32, |m, x| m.max(x.abs()));
    let unit = half::f16::from_f32(amax / most).to_f32();
    if unit == 0.0 {
        v.iter_mut().for_each(|x| *x = 0.0);
        return;
    }
    v.iter_mut().for_each(|x| {
        let a = (*x / unit).abs().min(most);
        let e = (a.max(f32::MIN_POSITIVE).log2().floor() as i32).max(least);
        let step = 2f32.powi(e - mantissa);
        *x = ((a / step).round() * step).min(most).copysign(*x) * unit;
    });
}

/// The rows `[1, rows, hidden]` round-tripped through `codec`, and how many
/// rows were kept at Q8_0 as outliers.
fn round_trip(h: &Tensor, codec: Codec, outlier_factor: f32) -> anyhow::Result<(Tensor, usize)> {
    match codec {
        Codec::F32 => Ok((h.clone(), 0)),
        Codec::WireDecode(bits) => round_trip(h, Codec::Wire(bits), outlier_factor),
        Codec::Float8 => {
            use swarmllm::inference::quant::float8;
            let v: Vec<f32> = h.flatten_all()?.to_vec1()?;
            let back = float8::decode(&float8::encode(&v), v.len()).map_err(anyhow::Error::msg)?;
            Ok((Tensor::from_vec(back, h.dims(), &Device::Cpu)?, 0))
        }
        Codec::Minifloat(exponent, block) => {
            let mut v: Vec<f32> = h.flatten_all()?.to_vec1()?;
            let hidden = *h.dims().last().unwrap();
            for row in v.chunks_mut(hidden) {
                row.chunks_mut(block)
                    .for_each(|b| minifloat_block(b, exponent));
            }
            Ok((Tensor::from_vec(v, h.dims(), &Device::Cpu)?, 0))
        }
        Codec::Bf16 => {
            let mut v: Vec<f32> = h.flatten_all()?.to_vec1()?;
            v.iter_mut()
                .for_each(|x| *x = half::bf16::from_f32(*x).to_f32());
            Ok((Tensor::from_vec(v, h.dims(), &Device::Cpu)?, 0))
        }
        Codec::Q8 => {
            let bytes = tensor_to_bytes_q8_0(h).map_err(|e| anyhow::anyhow!("{e}"))?;
            Ok((
                bytes_to_tensor(&bytes).map_err(|e| anyhow::anyhow!("{e}"))?,
                0,
            ))
        }
        Codec::Wire(bits) => {
            let dims = h.dims().to_vec();
            let width = *dims.last().unwrap();
            let v: Vec<f32> = h.flatten_all()?.to_vec1()?;
            let q8 = swarmllm::inference::quant::dequantize_q8_0(
                &swarmllm::inference::quant::quantize_q8_0(&v),
                v.len(),
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            let rows = v.len() / width;
            let (mut enc, mut dec) = (f64::MAX, f64::MAX);
            let mut bytes = Vec::new();
            for _ in 0..5 {
                let t = std::time::Instant::now();
                bytes = swarmllm::inference::quant::rotated::encode(&q8, width, bits)
                    .ok_or_else(|| anyhow::anyhow!("rotated encode refused"))?;
                enc = enc.min(t.elapsed().as_secs_f64() * 1e3);
            }
            let mut back = Vec::new();
            for _ in 0..5 {
                let t = std::time::Instant::now();
                back = swarmllm::inference::quant::rotated::decode(&bytes, rows, width)
                    .map_err(|e| anyhow::anyhow!(e))?;
                dec = dec.min(t.elapsed().as_secs_f64() * 1e3);
            }
            let kept = (0..rows)
                .filter(|r| bytes[1 + r / 8] & (1 << (r % 8)) != 0)
                .count();
            println!(
                "  w{bits}: {rows} rows x {width}: {} bytes against Q8_0's {} ({:.3}x); encode {enc:.1} ms, decode {dec:.1} ms (min of 5)",
                bytes.len(),
                swarmllm::inference::quant::quantize_q8_0(&v).len(),
                bytes.len() as f64 / swarmllm::inference::quant::quantize_q8_0(&v).len() as f64
            );
            Ok((Tensor::from_vec(back, dims, &Device::Cpu)?, kept))
        }
        Codec::Bits {
            bits,
            rotate,
            exempt_outliers,
        } => {
            let dims = h.dims().to_vec();
            let hidden = *dims.last().unwrap();
            anyhow::ensure!(
                hidden.is_multiple_of(32),
                "hidden {hidden} is not a multiple of 32"
            );
            let mut v: Vec<f32> = h.flatten_all()?.to_vec1()?;
            let rows = v.len() / hidden;
            let amax: Vec<f32> = v
                .chunks(hidden)
                .map(|r| r.iter().fold(0f32, |m, x| m.max(x.abs())))
                .collect();
            let mut sorted = amax.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let median = sorted[rows / 2];
            let mut exempt = 0;
            for (r, row) in v.chunks_mut(hidden).enumerate() {
                let outlier = exempt_outliers && (r == 0 || amax[r] > outlier_factor * median);
                exempt += usize::from(outlier);
                for block in row.chunks_mut(32) {
                    if outlier {
                        quantize_block(block, 8);
                        continue;
                    }
                    if rotate {
                        fwht32(block);
                    }
                    quantize_block(block, bits);
                    if rotate {
                        fwht32(block);
                    }
                }
            }
            Ok((Tensor::from_vec(v, dims, &Device::Cpu)?, exempt))
        }
    }
}

/// `SWARM_AW_ROWS=1`: each prompt row's shape and what a codec does to it. A
/// family norms its rows before every layer, so what a layer reads is a row
/// over its own RMS: `rest` is that RMS with the largest channels left out,
/// and the errors are over IT — a codec that is exact to a hundredth of the
/// row can still drown everything but the row's few largest channels
/// (FUTURE_WORK #672).
fn describe_rows(h: &Tensor, outlier_factor: f32) -> anyhow::Result<()> {
    const LEFT_OUT: usize = 8;
    let width = *h.dims().last().unwrap();
    let v: Vec<f32> = h.flatten_all()?.to_vec1()?;
    let arms = [Codec::Q8, Codec::Float8, Codec::Wire(8), Codec::Wire(5)];
    let mut read = Vec::new();
    for codec in arms {
        let (t, _) = round_trip(h, codec, outlier_factor)?;
        read.push(t.flatten_all()?.to_vec1::<f32>()?);
    }
    if let Ok(path) = std::env::var("SWARM_AW_DUMP") {
        let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(shellexpand(&path), raw)?;
    }
    println!("row  largest (channel: value) x4                          rms     rest   err/rest q8  f8  w8r  w5r");
    for (r, row) in v.chunks(width).enumerate().take(40) {
        let mut by: Vec<usize> = (0..width).collect();
        by.sort_by(|&a, &b| row[b].abs().total_cmp(&row[a].abs()));
        let rms = |of: &mut dyn Iterator<Item = f32>| {
            let (n, s) = of.fold((0usize, 0f64), |(n, s), x| (n + 1, s + (x as f64).powi(2)));
            (s / n.max(1) as f64).sqrt()
        };
        let whole = rms(&mut row.iter().copied());
        let rest = rms(&mut by[LEFT_OUT..].iter().map(|&c| row[c]));
        let errs: Vec<String> = read
            .iter()
            .map(|got| {
                let got = &got[r * width..(r + 1) * width];
                let e = rms(&mut by[LEFT_OUT..].iter().map(|&c| got[c] - row[c]));
                format!("{:.4}", e / rest.max(1e-12))
            })
            .collect();
        let top: Vec<String> = by[..4]
            .iter()
            .map(|&c| format!("{c}: {:.1}", row[c]))
            .collect();
        println!(
            "{r:>3}  {:<52} {whole:>7.2} {rest:>7.3}   {}",
            top.join("  "),
            errs.join("  ")
        );
    }
    Ok(())
}

/// The decode step's rows as production sends them: Q8_0, f32 in the
/// reference, and narrowed as on the wire in a `wNd` arm.
fn decode_rows(h: &Tensor, codec: Codec) -> anyhow::Result<Tensor> {
    match codec {
        Codec::F32 => Ok(h.clone()),
        Codec::Float8 | Codec::Minifloat(..) | Codec::Bf16 => {
            round_trip(h, codec, 0.0).map(|(t, _)| t)
        }
        Codec::WireDecode(bits) => {
            let dims = h.dims().to_vec();
            let width = *dims.last().unwrap();
            let v: Vec<f32> = h.flatten_all()?.to_vec1()?;
            let q8 = swarmllm::inference::quant::dequantize_q8_0(
                &swarmllm::inference::quant::quantize_q8_0(&v),
                v.len(),
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            let paired: Vec<f32> = q8.iter().chain(&q8).copied().collect();
            let bytes = swarmllm::inference::quant::rotated::encode(&paired, width, bits)
                .ok_or_else(|| anyhow::anyhow!("rotated encode refused"))?;
            if bytes[1] & 0b10 != 0 {
                anyhow::bail!("a step's row was kept at Q8_0: the arm would measure nothing");
            }
            let back =
                swarmllm::inference::quant::rotated::decode(&bytes, paired.len() / width, width)
                    .map_err(|e| anyhow::anyhow!(e))?;
            Ok(Tensor::from_vec(
                back[q8.len()..].to_vec(),
                dims,
                &Device::Cpu,
            )?)
        }
        _ => round_trip(h, Codec::Q8, 0.0).map(|(t, _)| t),
    }
}

fn log_softmax(logits: &Tensor) -> anyhow::Result<Vec<f64>> {
    let v: Vec<f32> = logits.flatten_all()?.to_vec1()?;
    let max = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = v.iter().map(|x| (*x as f64 - max).exp()).sum::<f64>().ln() + max;
    Ok(v.iter().map(|x| *x as f64 - lse).collect())
}

fn argmax(lp: &[f64]) -> u32 {
    lp.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i as u32)
}

/// KL(p || q) of two log-distributions.
fn kl(p: &[f64], q: &[f64]) -> f64 {
    p.iter().zip(q).map(|(a, b)| a.exp() * (a - b)).sum()
}

fn lease() -> String {
    let clauses: String = (1..46)
        .map(|i| {
            format!(
                "Clause {i}: the tenant shall keep the premises at unit {i} clean, report damage within {} days, \
                 and pay a late fee of {} dollars if rent arrives after the {}th. ",
                i % 7 + 1,
                i * 3,
                i % 28 + 1
            )
        })
        .collect();
    format!(
        "You are a careful assistant reviewing a lease. {clauses}\n\nQuestion: explain in plain words, as one \
         friendly paragraph for a first-time renter, what this lease asks of the tenant and why each duty \
         matters.\n\nAnswer:"
    )
}

/// What the far run sends back for a decode step.
#[derive(Clone, Copy)]
enum Back {
    /// Its rows, through this codec (production).
    Rows(Codec),
    /// Δ = its rows − the rows it READ, through this codec; this side adds it
    /// to the row it kept (#651).
    Added(Codec),
}

/// #651's kill criterion, run before anything is built: a far run whose answer
/// goes back to the computer that sent its input returns Δ (what its layers
/// added), and the sender adds it to the row it KEPT. Three segments of a real
/// model in one process, as the 27B field split runs them. The prompt crosses
/// as production sends it since #647 (rotated 5-bit both ways) in every arm but
/// the reference. Each decode step's row goes to the far run through the arm's
/// forward codec and comes back as rows or as Δ through the return codec.
/// Read along the reference's greedy tokens: the logits' KL, top-1 agreement,
/// P(ref), and Δ's own error as a learner here would read it — ‖Δ_seen −
/// Δ_ref‖ / ‖Δ_ref‖, where Δ_seen is what reached the last segment less the
/// row kept here (`split::RunStandIn` fits Δ from what crossed, #650).
fn three_segments(
    model_dir: &Path,
    text: &str,
    decode: usize,
    outlier_factor: f32,
) -> anyhow::Result<()> {
    let manifest: ModelManifest =
        serde_json::from_slice(&std::fs::read(model_dir.join("manifest.json"))?)?;
    let n = manifest.num_layers as usize;
    let cut = |key: &str, default: f64| {
        std::env::var(key)
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(default)
    };
    let k1 = ((n as f64 * cut("SWARM_AW_SPLIT", 0.33)) as usize).clamp(1, n - 2);
    let k2 = ((n as f64 * cut("SWARM_AW_SPLIT2", 0.98)) as usize).clamp(k1 + 1, n - 1);
    let mut a = load_segment(model_dir, 0, k1, true, false)?;
    let mut b = load_segment(model_dir, k1, k2, false, false)?;
    let mut c = load_segment(model_dir, k2, n, false, true)?;
    let tokens: Vec<i64> = a
        .tokenizer()
        .ok_or_else(|| anyhow::anyhow!("no tokenizer in the header"))?
        .encode(text);
    let t = tokens.len();
    println!(
        "model {}  layers {n}, here [0,{k1}) far [{k1},{k2}) here [{k2},{n})  prompt {t} tokens  continuation {decode}",
        model_dir.display()
    );
    let store = KvCacheStore::new(std::time::Duration::from_secs(3600));
    let started = std::time::Instant::now();
    let prompt = Tensor::from_vec(tokens, &[1, t], &Device::Cpu)?;
    let h_prompt = a
        .forward(&prompt, 0, &store, "a")
        .map_err(|e| anyhow::anyhow!("A prompt: {e}"))?;

    // The reference, interleaved with A: its greedy tokens are the
    // continuation every arm reads along; A's rows and the far run's Δ for
    // them are kept.
    let mut ref_lp: Vec<Vec<f64>> = Vec::new();
    let mut a_rows: Vec<Tensor> = Vec::new();
    let mut ref_added: Vec<Tensor> = Vec::new();
    let h2 = b
        .forward_pre_embedded(&h_prompt, 0, &store, "ref")
        .map_err(|e| anyhow::anyhow!("B ref prompt: {e}"))?;
    ref_lp.push(log_softmax(
        &c.forward_pre_embedded(&h2, 0, &store, "ref")
            .map_err(|e| anyhow::anyhow!("C ref prompt: {e}"))?,
    )?);
    for i in 0..decode {
        let next = argmax(ref_lp.last().unwrap());
        let step = Tensor::from_vec(vec![next as i64], &[1, 1], &Device::Cpu)?;
        let h1 = a
            .forward(&step, t + i, &store, "a")
            .map_err(|e| anyhow::anyhow!("A step: {e}"))?;
        let h2 = b
            .forward_pre_embedded(&h1, t + i, &store, "ref")
            .map_err(|e| anyhow::anyhow!("B ref step: {e}"))?;
        ref_added.push((&h2 - &h1)?);
        a_rows.push(h1);
        ref_lp.push(log_softmax(
            &c.forward_pre_embedded(&h2, t + i, &store, "ref")
                .map_err(|e| anyhow::anyhow!("C ref step: {e}"))?,
        )?);
    }
    let norm = |x: &Tensor| -> anyhow::Result<f64> {
        let v: Vec<f32> = x.flatten_all()?.to_vec1()?;
        Ok(v.iter()
            .map(|e| (*e as f64) * (*e as f64))
            .sum::<f64>()
            .sqrt())
    };
    // How large what the far run ADDS is next to the rows it returns: the
    // Δ return's whole premise (#651) is that it is small.
    let mut share = 0.0;
    for (h1, added) in a_rows.iter().zip(&ref_added) {
        share += norm(added)? / norm(&(h1 + added)?)?.max(1e-12);
    }
    println!(
        "reference done in {:.1} s; ‖Δ‖ / ‖rows returned‖ = {:.3} (mean of {} steps)\n",
        started.elapsed().as_secs_f64(),
        share / a_rows.len().max(1) as f64,
        a_rows.len()
    );
    println!(
        "{:<12} {:>10} {:>10} {:>9} {:>9} {:>10} {:>10}",
        "arm", "mean KL", "max KL", "top1 =", "P(ref)", "Δ err mean", "Δ err max"
    );
    // `f32/…` arms send the prompt whole: the floor every other arm stands on.
    let arms: Vec<(&str, Codec, Back)> = vec![
        ("f32/rows-f32", Codec::F32, Back::Rows(Codec::F32)),
        ("f32/rows-q8", Codec::Q8, Back::Rows(Codec::Q8)),
        ("f32/add-w5", Codec::Q8, Back::Added(Codec::WireDecode(5))),
        ("f32/rows-w5", Codec::Q8, Back::Rows(Codec::WireDecode(5))),
        ("q8/rows-q8", Codec::Q8, Back::Rows(Codec::Q8)),
        (
            "w5/rows-w5",
            Codec::WireDecode(5),
            Back::Rows(Codec::WireDecode(5)),
        ),
        ("q8/rows-w5", Codec::Q8, Back::Rows(Codec::WireDecode(5))),
        ("q8/add-q8", Codec::Q8, Back::Added(Codec::Q8)),
        ("q8/add-w5", Codec::Q8, Back::Added(Codec::WireDecode(5))),
        (
            "w5/add-w5",
            Codec::WireDecode(5),
            Back::Added(Codec::WireDecode(5)),
        ),
        ("q8/add-w4", Codec::Q8, Back::Added(Codec::WireDecode(4))),
        (
            "w5/add-w4",
            Codec::WireDecode(5),
            Back::Added(Codec::WireDecode(4)),
        ),
    ];
    for (id, forward, back) in arms {
        // The prompt as production sends it since #647, both ways; whole in
        // an `f32/` arm.
        let prompt_codec = if id.starts_with("f32/") {
            Codec::F32
        } else {
            Codec::Wire(5)
        };
        let (h1, _) = round_trip(&h_prompt, prompt_codec, outlier_factor)?;
        let h2 = b
            .forward_pre_embedded(&h1, 0, &store, id)
            .map_err(|e| anyhow::anyhow!("B {id} prompt: {e}"))?;
        let (h2, _) = round_trip(&h2, prompt_codec, outlier_factor)?;
        let mut lps = vec![log_softmax(
            &c.forward_pre_embedded(&h2, 0, &store, id)
                .map_err(|e| anyhow::anyhow!("C {id} prompt: {e}"))?,
        )?];
        let mut errs = Vec::new();
        for (i, row) in a_rows.iter().enumerate() {
            // What this side holds of its own row: the worker's Q8_0 row
            // (the row itself in the all-f32 floor).
            let kept = match forward {
                Codec::F32 => row.clone(),
                _ => decode_rows(row, Codec::Q8)?,
            };
            let read = decode_rows(row, forward)?;
            let out = b
                .forward_pre_embedded(&read, t + i, &store, id)
                .map_err(|e| anyhow::anyhow!("B {id} step: {e}"))?;
            let last_in = match back {
                Back::Rows(codec) => decode_rows(&out, codec)?,
                Back::Added(codec) => (&kept + decode_rows(&(&out - &read)?, codec)?)?,
            };
            let seen = (&last_in - &kept)?;
            errs.push(norm(&(&seen - &ref_added[i])?)? / norm(&ref_added[i])?.max(1e-12));
            lps.push(log_softmax(
                &c.forward_pre_embedded(&last_in, t + i, &store, id)
                    .map_err(|e| anyhow::anyhow!("C {id} step: {e}"))?,
            )?);
        }
        let kls: Vec<f64> = ref_lp.iter().zip(&lps).map(|(p, q)| kl(p, q)).collect();
        let same = ref_lp
            .iter()
            .zip(&lps)
            .filter(|(p, q)| argmax(p) == argmax(q))
            .count();
        let p_ref = ref_lp
            .iter()
            .zip(&lps)
            .map(|(p, q)| q[argmax(p) as usize].exp())
            .sum::<f64>()
            / lps.len() as f64;
        println!(
            "{:<12} {:>10.2e} {:>10.2e} {:>6}/{:<3} {:>8.4} {:>10.4} {:>10.4}",
            id,
            kls.iter().sum::<f64>() / kls.len() as f64,
            kls.iter().cloned().fold(0.0, f64::max),
            same,
            kls.len(),
            p_ref,
            errs.iter().sum::<f64>() / errs.len().max(1) as f64,
            errs.iter().cloned().fold(0.0, f64::max),
        );
    }
    println!("\nmean P(ref) of the reference itself: {:.4}", {
        ref_lp
            .iter()
            .map(|p| p[argmax(p) as usize].exp())
            .sum::<f64>()
            / ref_lp.len() as f64
    });
    Ok(())
}

/// `SWARM_AW_CHECK=2,4,8,16,32`: does a check of several rows read them as
/// steps of one do? One model whole; its greedy reply word by word is the
/// reference, then the same words again in forwards of this many rows, each
/// row's logits against the step's. A card multiplies several rows by another
/// kernel than one, which rounds each row to 8 bits a block of 32
/// (`SWARMLLM_QMATMUL_MMQ_MAX_ROWS=0` and its neighbours pick another).
fn checks_against_steps(
    model_dir: &Path,
    layers: usize,
    text: &str,
    decode: usize,
    widths: &str,
) -> anyhow::Result<()> {
    let mut m = load_segment(model_dir, 0, layers, true, true)?;
    let tokens: Vec<i64> = m
        .tokenizer()
        .ok_or_else(|| anyhow::anyhow!("no tokenizer in the header"))?
        .encode(text);
    let t = tokens.len();
    let store = KvCacheStore::new(std::time::Duration::from_secs(3600));
    let prompt = Tensor::from_vec(tokens, &[1, t], &Device::Cpu)?;
    let mut reply: Vec<i64> = Vec::new();
    let mut steps: Vec<Vec<f64>> = Vec::new();
    let mut lp = log_softmax(
        &m.forward(&prompt, 0, &store, "steps")
            .map_err(|e| anyhow::anyhow!("prompt: {e}"))?,
    )?;
    for i in 0..decode {
        let next = i64::from(argmax(&lp));
        reply.push(next);
        let step = Tensor::from_vec(vec![next], &[1, 1], &Device::Cpu)?;
        lp = log_softmax(
            &m.forward(&step, t + i, &store, "steps")
                .map_err(|e| anyhow::anyhow!("step {i}: {e}"))?,
        )?;
        steps.push(lp.clone());
    }
    println!("{} prompt words, {decode} steps", t);
    println!("rows  KL mean     KL max      same word");
    for rows in widths
        .split(',')
        .filter_map(|w| w.trim().parse::<usize>().ok())
    {
        let id = format!("r{rows}");
        m.forward(&prompt, 0, &store, &id)
            .map_err(|e| anyhow::anyhow!("prompt: {e}"))?;
        let (mut kls, mut same) = (Vec::new(), 0);
        for (c, words) in reply.chunks(rows).enumerate() {
            let at = c * rows;
            let check = Tensor::from_vec(words.to_vec(), &[1, words.len()], &Device::Cpu)?;
            let logits = m
                .forward_verify_all_positions(&check, t + at, &store, &id)
                .map_err(|e| anyhow::anyhow!("check at {at}: {e}"))?;
            let logits = logits.flatten_to(logits.dims().len() - 2)?;
            for r in 0..words.len() {
                let got = log_softmax(&logits.narrow(0, r, 1)?)?;
                kls.push(kl(&steps[at + r], &got));
                same += usize::from(argmax(&steps[at + r]) == argmax(&got));
            }
        }
        println!(
            "{rows:>4}  {:.3e}  {:.3e}  {same}/{}",
            kls.iter().sum::<f64>() / kls.len() as f64,
            kls.iter().cloned().fold(0.0, f64::max),
            kls.len()
        );
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let dir = std::env::var("SWARM_AW_MODEL")
        .map_err(|_| anyhow::anyhow!("set SWARM_AW_MODEL to a model dir holding every shard"))?;
    let model_dir = PathBuf::from(shellexpand(&dir));
    let decode = env_usize("SWARM_AW_DECODE", 48);
    let outlier_factor: f32 = std::env::var("SWARM_AW_OUTLIER")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8.0);
    let text = match std::env::var("SWARM_AW_TEXT") {
        Ok(path) => std::fs::read_to_string(shellexpand(&path))?,
        Err(_) => lease(),
    };
    if std::env::var("SWARM_AW_THREE").as_deref() == Ok("1") {
        return three_segments(&model_dir, &text, decode, outlier_factor);
    }
    let manifest: ModelManifest =
        serde_json::from_slice(&std::fs::read(model_dir.join("manifest.json"))?)?;
    let n = manifest.num_layers as usize;
    if let Ok(widths) = std::env::var("SWARM_AW_CHECK") {
        return checks_against_steps(&model_dir, n, &text, decode, &widths);
    }
    let split: f64 = std::env::var("SWARM_AW_SPLIT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.33);
    let k = ((n as f64 * split) as usize).clamp(1, n - 1);

    let mut a = load_segment(&model_dir, 0, k, true, false)?;
    let tokens: Vec<i64> = a
        .tokenizer()
        .ok_or_else(|| anyhow::anyhow!("no tokenizer in the header"))?
        .encode(&text);
    let t = tokens.len();
    println!(
        "model {}  layers {n}, boundary at {k}  prompt {t} tokens  continuation {decode}",
        model_dir.display()
    );

    let store = KvCacheStore::new(std::time::Duration::from_secs(3600));
    let started = std::time::Instant::now();
    let prompt = Tensor::from_vec(tokens.clone(), &[1, t], &Device::Cpu)?;
    let h_prompt = a
        .forward(&prompt, 0, &store, "a")
        .map_err(|e| anyhow::anyhow!("A prompt: {e}"))?;
    {
        let v: Vec<f32> = h_prompt.flatten_all()?.to_vec1()?;
        let hidden = *h_prompt.dims().last().unwrap();
        let mut amax: Vec<(usize, f32, usize)> = v
            .chunks(hidden)
            .enumerate()
            .map(|(r, row)| {
                let (c, m) = row.iter().enumerate().fold((0, 0f32), |(bc, bm), (c, x)| {
                    if x.abs() > bm {
                        (c, x.abs())
                    } else {
                        (bc, bm)
                    }
                });
                (r, m, c)
            })
            .collect();
        let mut by = amax.iter().map(|x| x.1).collect::<Vec<_>>();
        by.sort_by(|a, b| a.total_cmp(b));
        amax.sort_by(|a, b| b.1.total_cmp(&a.1));
        println!(
            "boundary rows: median absmax {:.2}; largest (row, absmax, channel): {:?}",
            by[by.len() / 2],
            &amax[..6.min(amax.len())]
        );
    }

    if std::env::var("SWARM_AW_ROWS").as_deref() == Ok("1") {
        describe_rows(&h_prompt, outlier_factor)?;
    }
    if std::env::var("SWARM_AW_ROWS_ONLY").as_deref() == Ok("1") {
        return Ok(());
    }
    let mut b = load_segment(&model_dir, k, n, false, true)?;

    // The reference arm, interleaved with segment A: its greedy tokens are the
    // continuation every arm is read along, and A's rows for them are kept.
    let mut ref_lp: Vec<Vec<f64>> = Vec::new();
    let mut a_rows: Vec<Tensor> = Vec::new();
    let (h_ref, _) = round_trip(&h_prompt, Codec::F32, outlier_factor)?;
    let logits = b
        .forward_pre_embedded(&h_ref, 0, &store, "ref")
        .map_err(|e| anyhow::anyhow!("B ref prompt: {e}"))?;
    ref_lp.push(log_softmax(&logits)?);
    for i in 0..decode {
        let next = argmax(ref_lp.last().unwrap());
        let step = Tensor::from_vec(vec![next as i64], &[1, 1], &Device::Cpu)?;
        let h = a
            .forward(&step, t + i, &store, "a")
            .map_err(|e| anyhow::anyhow!("A step: {e}"))?;
        a_rows.push(h.clone());
        let logits = b
            .forward_pre_embedded(&decode_rows(&h, Codec::F32)?, t + i, &store, "ref")
            .map_err(|e| anyhow::anyhow!("B ref step: {e}"))?;
        ref_lp.push(log_softmax(&logits)?);
    }
    println!(
        "reference done in {:.1} s\n",
        started.elapsed().as_secs_f64()
    );
    println!(
        "{:<6} {:>9} {:>6} {:>10} {:>10} {:>9} {:>9}",
        "arm", "bytes/val", "exempt", "mean KL", "max KL", "top1 =", "P(ref)"
    );

    let mut arms = vec![
        Codec::Q8,
        Codec::Float8,
        Codec::Minifloat(3, 32),
        Codec::Minifloat(4, 8),
        Codec::Bf16,
        Codec::Wire(5),
        Codec::WireDecode(5),
        Codec::Wire(4),
        Codec::WireDecode(4),
        Codec::Wire(6),
    ];
    for (bits, rotate, exempt_outliers) in [
        (6, false, true),
        (6, true, true),
        (5, true, true),
        (4, true, true),
        (4, false, true),
        (6, true, false),
        (4, true, false),
    ] {
        arms.push(Codec::Bits {
            bits,
            rotate,
            exempt_outliers,
        });
    }
    // `SWARM_AW_ARMS="q8 f8/32"`: those alone.
    if let Ok(only) = std::env::var("SWARM_AW_ARMS") {
        arms.retain(|a| only.split_whitespace().any(|o| o == a.name()));
    }
    for codec in arms {
        let id = codec.name();
        let (h, exempt) = round_trip(&h_prompt, codec, outlier_factor)?;
        let mut lps = vec![log_softmax(
            &b.forward_pre_embedded(&h, 0, &store, &id)
                .map_err(|e| anyhow::anyhow!("B {id} prompt: {e}"))?,
        )?];
        for (i, row) in a_rows.iter().enumerate() {
            let h = decode_rows(row, codec)?;
            lps.push(log_softmax(
                &b.forward_pre_embedded(&h, t + i, &store, &id)
                    .map_err(|e| anyhow::anyhow!("B {id} step: {e}"))?,
            )?);
        }
        let kls: Vec<f64> = ref_lp.iter().zip(&lps).map(|(p, q)| kl(p, q)).collect();
        let same = ref_lp
            .iter()
            .zip(&lps)
            .filter(|(p, q)| argmax(p) == argmax(q))
            .count();
        let p_ref: f64 = ref_lp
            .iter()
            .zip(&lps)
            .map(|(p, q)| q[argmax(p) as usize].exp())
            .sum::<f64>()
            / lps.len() as f64;
        let bytes_per_value = match codec {
            Codec::F32 => 4.0,
            Codec::Q8 => 34.0 / 32.0,
            Codec::Float8 => 34.0 / 32.0,
            Codec::Minifloat(_, block) => 1.0 + 2.0 / block as f64,
            Codec::Bf16 => 2.0,
            Codec::Wire(bits) | Codec::WireDecode(bits) => {
                let rows = t as f64;
                let low = (bits as f64 / 8.0) + 2.0 / 32.0;
                ((rows - exempt as f64) * low + exempt as f64 * 34.0 / 32.0) / rows
            }
            Codec::Bits { bits, .. } => {
                let rows = t as f64;
                let low = (bits as f64 / 8.0) + 2.0 / 32.0;
                ((rows - exempt as f64) * low + exempt as f64 * 34.0 / 32.0) / rows
            }
        };
        println!(
            "{:<6} {:>9.3} {:>6} {:>10.2e} {:>10.2e} {:>6}/{:<3} {:>8.4}",
            id,
            bytes_per_value,
            exempt,
            kls.iter().sum::<f64>() / kls.len() as f64,
            kls.iter().cloned().fold(0.0, f64::max),
            same,
            kls.len(),
            p_ref
        );
    }
    println!("\nmean P(ref) of the reference itself: {:.4}", {
        ref_lp
            .iter()
            .map(|p| p[argmax(p) as usize].exp())
            .sum::<f64>()
            / ref_lp.len() as f64
    });
    Ok(())
}
