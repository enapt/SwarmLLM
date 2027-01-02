use candle_core::quantized::gguf_file;
use candle_core::{DType, Device, Result as CandleResult, Tensor};

pub(super) fn precompute_freqs_cis(
    head_dim: usize,
    freq_base: f32,
    max_seq_len: usize,
    device: &Device,
) -> CandleResult<(Tensor, Tensor)> {
    precompute_freqs_cis_scaled(head_dim, freq_base, 1.0, 0..max_seq_len, device)
}

/// Each of `positions` times each pair's angle: `[positions, pairs]`.
fn angles(
    theta: &[f32],
    positions: std::ops::Range<usize>,
    device: &Device,
) -> CandleResult<Tensor> {
    let theta = Tensor::new(theta, device)?;
    Tensor::arange(positions.start as u32, positions.end as u32, device)?
        .to_dtype(DType::F32)?
        .reshape((positions.len(), 1))?
        .matmul(&theta.reshape((1, theta.elem_count()))?)
}

/// [`precompute_freqs_cis`] with every position multiplied by `freq_scale`
/// ([`RopeScaling::Linear`]) — llama.cpp's `freq_scale` with no YaRN ramp. A scale
/// of 1 is plain RoPE, bit for bit.
pub(super) fn precompute_freqs_cis_scaled(
    head_dim: usize,
    freq_base: f32,
    freq_scale: f32,
    positions: std::ops::Range<usize>,
    device: &Device,
) -> CandleResult<(Tensor, Tensor)> {
    let theta: Vec<_> = (0..head_dim)
        .step_by(2)
        .map(|i| freq_scale / freq_base.powf(i as f32 / head_dim as f32))
        .collect();
    let idx_theta = angles(&theta, positions, device)?;
    Ok((idx_theta.cos()?, idx_theta.sin()?))
}

/// Precompute RoPE frequencies for Long RoPE (SuRoPE) models like Phi-3.5.
/// Per-dimension frequency scaling factors from `rope_factors_long/short.weight` in GGUF.
pub(super) fn precompute_freqs_cis_longrope(
    head_dim: usize,
    freq_base: f32,
    positions: std::ops::Range<usize>,
    rope_factors: &[f32],
    attn_factor: f32,
    device: &Device,
) -> CandleResult<(Tensor, Tensor)> {
    let half_dim = head_dim / 2;
    if rope_factors.len() != half_dim {
        return Err(candle_core::Error::Msg(format!(
            "LongRoPE factors length {} != expected half_dim {}",
            rope_factors.len(),
            half_dim
        )));
    }
    let theta: Vec<_> = (0..half_dim)
        .map(|i| 1f32 / (rope_factors[i] * freq_base.powf(2.0 * i as f32 / head_dim as f32)))
        .collect();
    let idx_theta = angles(&theta, positions, device)?;
    let cos = (idx_theta.cos()? * attn_factor as f64)?;
    let sin = (idx_theta.sin()? * attn_factor as f64)?;
    Ok((cos, sin))
}

/// The cos/sin tables of `positions` over `dim` rotated dimensions
/// at `base`, turned as `scaling` says ([`RopeScaling::per_pair`]) and each
/// pair's angle also divided by the file's `factors` (`rope_freqs` or LongRoPE,
/// with their attention factor) where given — the ONE builder of a layer's
/// tables, for a model's layers and a block drafter's alike (gpt-oss's DFlash
/// drafter turns by the same YaRN as its target, #428 stage 4).
///
/// Plain or linearly scaled RoPE with no factors keeps its own builder: at a
/// scale of 1, the tables every release before built, bit for bit. Otherwise
/// a pair's angle times its multiplier is the same angle as its divisor over
/// the multiplier, and the lifts on cos/sin multiply; with no scaling every
/// multiplier and lift is 1 and the file's divisors are untouched.
pub(super) fn tables_for(
    dim: usize,
    base: f32,
    scaling: &RopeScaling,
    factors: Option<(&[f32], f32)>,
    positions: std::ops::Range<usize>,
    device: &Device,
) -> CandleResult<(Tensor, Tensor)> {
    match (factors, scaling) {
        (None, RopeScaling::Linear(scale)) => {
            precompute_freqs_cis_scaled(dim, base, *scale, positions, device)
        }
        _ => {
            let (multipliers, lift) = scaling.per_pair(base, dim);
            let (divisors, attn_factor) = match factors {
                Some((factors, attn_factor)) => (factors.to_vec(), attn_factor),
                None => (vec![1.0; dim / 2], 1.0),
            };
            let factors: Vec<f32> = divisors
                .iter()
                .zip(&multipliers)
                .map(|(divisor, multiplier)| divisor / multiplier)
                .collect();
            precompute_freqs_cis_longrope(
                dim,
                base,
                positions,
                &factors,
                attn_factor * lift,
                device,
            )
        }
    }
}

/// The per-dimension frequency divisors a GGUF carries as `rope_freqs.weight` —
/// how llama.cpp's converter bakes Llama 3.1/3.2's "llama3" RoPE scaling into the
/// file (llama.cpp PR #8676: `1 / ((1 - smooth) / factor + smooth)` per pair,
/// 1.0 for fast dimensions up to the scaling factor — 32 on Llama 3.2 — for slow
/// ones). llama.cpp divides each pair's angle by its factor (`ggml_rope_ext`'s
/// `freq_factors`), so the slow dimensions turn up to 32x slower than plain RoPE,
/// which is what the model was trained with (#124).
///
/// `Ok(None)`: the file has no such tensor (most models). `Err`: it has one this
/// reader cannot read — a node holding only later layers, since the tensor sits
/// in the prefix shard — and the caller must look elsewhere rather than silently
/// use plain RoPE.
pub(super) fn load_rope_freqs<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    rope_dim: usize,
) -> Result<Option<Vec<f32>>, String> {
    if !ct.tensor_infos.contains_key(ROPE_FREQS_TENSOR) {
        return Ok(None);
    }
    let cpu = &Device::Cpu;
    let factors: Vec<f32> = ct
        .tensor(reader, ROPE_FREQS_TENSOR, cpu)
        .and_then(|t| t.dequantize(cpu))
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1())
        .map_err(|e| format!("{ROPE_FREQS_TENSOR}: {e}"))?;
    check_rope_freqs(&factors, rope_dim)?;
    Ok(Some(factors))
}

/// [`load_rope_freqs`] on a node that may hold neither part 0 nor
/// `rope_freqs.bin` — a part that comes from another computer brings no side
/// file. `None` is plain RoPE.
///
/// **Gemma 4's are the family's** ([`gemma4_rope_freqs`]) and made here. Served
/// with plain RoPE, as every model was until 2026-12-22, its global layers
/// turned the three quarters of each head that must stay still: not a drift
/// but another model (FUTURE_WORK #672).
///
/// Any other family's cannot be told from its header (Llama 3.1's slow pairs
/// turn 8x slower, 3.2's 32x). Those are served with plain RoPE and said so,
/// rather than refuse layers a request may need: that drift is gradual (98 ->
/// 93 of 100 top-1 by 1,000 positions on llama-3.2-3b), a refusal is total.
pub(super) fn rope_freqs_here<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    arch: &str,
    rope_dim: usize,
) -> Option<Vec<f32>> {
    match load_rope_freqs(ct, reader, rope_dim) {
        Ok(factors) => factors,
        Err(e) if arch == "gemma4" => {
            tracing::info!(
                reason = %e,
                "This model's RoPE frequency factors are not in the parts here (no shard 0, no \
                 rope_freqs.bin) — made from its family, which ships one set (#672)"
            );
            Some(gemma4_rope_freqs(rope_dim))
        }
        Err(e) => {
            tracing::warn!(
                error = %e,
                "This model's RoPE frequency factors are not readable here (no shard 0, no \
                 rope_freqs.bin) — serving with plain RoPE, which drifts from the model on \
                 long conversations, until this computer has fetched them from HuggingFace"
            );
            None
        }
    }
}

/// The factors every Gemma 4 file carries: the first quarter of a global
/// head's pairs turn, the rest are held still. llama.cpp's converter writes
/// them from `partial_rotary_factor` 0.25 (`conversion/gemma.py`,
/// `Gemma4Model.generate_extra_tensors`: `[1.0] * n_rot + [1e30] * n_unrot`).
fn gemma4_rope_freqs(rope_dim: usize) -> Vec<f32> {
    let pairs = rope_dim / 2;
    (0..pairs)
        .map(|pair| if pair < pairs / 4 { 1.0 } else { 1e30 })
        .collect()
}

use super::gguf_meta::ROPE_FREQS_TENSOR;
use super::SlidingWindow;

/// How each layer of a model rotates, read as llama.cpp reads it — the ONE
/// reading the loader builds its RoPE tables from (FUTURE_WORK #115 (1)).
///
/// - **Scaling** ([`RopeScaling`], `llama-model.cpp`'s shared hparams):
///   `{arch}.rope.scaling.type` defaults to `linear`, and every position is
///   multiplied by `1 / rope.scaling.factor` (or the older key
///   `rope.scale_linear`). Gemma 3 4B-27B declare a factor of 8. Read without
///   it, their global layers turned 8x too fast at every position past the
///   first. `yarn` scales by the same factor but ramps it per dimension and
///   lifts cos/sin (FUTURE_WORK #280); any other type is served unscaled and
///   says so at load.
/// - **Windowed layers' own rotation** (`llama_model::get_rope_freq_base` /
///   `get_rope_freq_scale`, chosen by `is_swa(il)`): Gemma 3's local layers
///   turn at base 10,000 (`rope.freq_base_swa` when the file names one) and
///   are never scaled, while its global layers use the file's base — 1,000,000
///   on every size — and the factor (`llama_model_gemma3::load_arch_hparams`).
///   Gemma 2's follow the global ones unless the file names a base
///   (`llama_model_gemma2`). Which layers are windowed is read from the file
///   whatever `SWARMLLM_SLIDING_WINDOW` says, so that A/B arm changes the
///   window alone.
/// - **Gemma 4's windowed layers also turn a width of their own**
///   (`rope.dimension_count_swa`, `llama_hparams::n_rot(il)`: 256 against the
///   global layers' 512) **and never read the file's `rope_freqs`**, which the
///   converter writes for the global layers alone — "proportional" RoPE, the
///   first quarter of each global head turning and the rest held still by a
///   factor of 1e30 (`models/gemma4.cpp` passes the factors for `!is_swa(il)`
///   only).
///
/// A/B arms: `SWARMLLM_ROPE_SCALING=0` reads no scaling,
/// `SWARMLLM_LAYER_ROPE=0` gives windowed layers the global base and scaling
/// (Gemma 4's still keep their own width, which their heads are shaped by).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LayerRope {
    /// How every non-windowed layer's angles are scaled.
    pub(crate) scaling: RopeScaling,
    /// The windowed layers' rotation, where it differs from the rest.
    pub(crate) windowed: Option<WindowedRope>,
}

/// [`LayerRope::windowed`]: the layers, and the base and scaling they turn at.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WindowedRope {
    pub(crate) window: SlidingWindow,
    pub(crate) base: f32,
    pub(crate) scaling: RopeScaling,
    /// The rotated width, where it is not the global layers' (Gemma 4).
    pub(crate) dim: Option<usize>,
    /// Whether the file's per-pair factors (`rope_freqs`, LongRoPE) apply here
    /// as on the global layers — every family but Gemma 4.
    pub(crate) file_factors: bool,
}

/// How a layer's angles are scaled — llama.cpp's `freq_scale`, alone or with
/// YaRN's ramp ([`Self::per_pair`] is what the table builder applies).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum RopeScaling {
    /// Every angle multiplied by this; 1 is plain RoPE.
    Linear(f32),
    Yarn(Yarn),
}

/// YaRN as llama.cpp applies it (`rope_yarn` in `ggml-cpu/ops.cpp`, the
/// factors in `llama_context`'s constructor at master `4b1a27f`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Yarn {
    /// `1 / rope.scaling.factor`.
    pub(crate) freq_scale: f32,
    /// `rope.scaling.original_context_length`, else the file's context
    /// length (`n_ctx_orig_yarn`).
    pub(crate) original_context: f32,
    /// `rope.scaling.attn_factor` (`hparams.rope_attn_factor`), default 1.
    pub(crate) attn_factor: f32,
}

impl RopeScaling {
    /// No scaling: the table builder's bit-identical plain path.
    pub(crate) const NONE: Self = Self::Linear(1.0);

    /// What each rotated pair's angle is multiplied by, at `base` over
    /// `rope_dim` rotated dimensions, and what cos and sin are multiplied by.
    ///
    /// YaRN, per `ggml_rope_yarn_corr_dims` and `rope_yarn` with llama.cpp's
    /// defaults for the families here (`beta_fast` 32, `beta_slow` 1,
    /// `ext_factor` 1 — the keys that change them are read only by families
    /// this build does not run, or refuses where they say otherwise): the pairs that turn fast enough to complete
    /// many turns inside the original context keep their angle, the slow ones
    /// take `freq_scale`, a linear ramp between. cos/sin are lifted by
    /// `1 + 0.1 ln(factor)`: master's context sets `yarn_attn_factor` to
    /// `get_mscale(factor) / (1 + 0.1 ln(factor))` = 1 for a factor above 1 and
    /// `rope_yarn` multiplies by `1 + 0.1 ln(1 / freq_scale)`; 0.3.16 reaches
    /// the same product with an attention factor of 1. DeepSeek-2's
    /// `yarn_log_multiplier`, the one case where the two differ, is not read
    /// (the family is refused, #116).
    pub(crate) fn per_pair(&self, base: f32, rope_dim: usize) -> (Vec<f32>, f32) {
        let pairs = rope_dim / 2;
        match self {
            Self::Linear(scale) => (vec![*scale; pairs], 1.0),
            Self::Yarn(y) => {
                let dims = rope_dim as f32;
                let corr_dim = |rotations: f32| {
                    dims * (y.original_context / (rotations * 2.0 * std::f32::consts::PI)).ln()
                        / (2.0 * base.ln())
                };
                let low = corr_dim(32.0).floor().max(0.0);
                let high = corr_dim(1.0).ceil().min(dims - 1.0);
                let multipliers = (0..pairs)
                    .map(|pair| {
                        // `rope_yarn_ramp(low, high, i0)` with `i0 / 2` = the pair.
                        let ramp =
                            1.0 - ((pair as f32 - low) / (high - low).max(0.001)).clamp(0.0, 1.0);
                        y.freq_scale * (1.0 - ramp) + ramp
                    })
                    .collect();
                let factor = 1.0 / y.freq_scale;
                let lift = if factor > 1.0 {
                    1.0 + 0.1 * factor.ln()
                } else {
                    1.0
                };
                (multipliers, y.attn_factor * lift)
            }
        }
    }
}

impl LayerRope {
    /// `global_base` is the file's `rope.freq_base`, as the loader already
    /// read it.
    pub(crate) fn read(ct: &gguf_file::Content, global_base: f32) -> Self {
        let arch = super::gguf_meta::gguf_arch_str(ct);
        let number = |key: &str| {
            ct.metadata
                .get(&format!("{arch}.{key}"))
                .and_then(|v| v.to_f32().ok())
        };
        let scaling = if std::env::var("SWARMLLM_ROPE_SCALING").as_deref() == Ok("0") {
            RopeScaling::NONE
        } else {
            let kind = ct
                .metadata
                .get(&format!("{arch}.rope.scaling.type"))
                .and_then(|v| v.to_string().ok())
                .map_or("linear", |s| s.as_str());
            let factor = number("rope.scaling.factor")
                .or_else(|| number("rope.scale_linear"))
                .filter(|f| f.is_finite() && *f > 0.0);
            match (kind, factor) {
                (_, None) | ("none", _) => RopeScaling::NONE,
                ("linear", Some(factor)) => RopeScaling::Linear(1.0 / factor),
                ("yarn", Some(factor)) => RopeScaling::Yarn(Yarn {
                    freq_scale: 1.0 / factor,
                    attn_factor: number("rope.scaling.attn_factor").unwrap_or(1.0)
                        / lift_taken_back(&arch, factor, &number),
                    original_context: ct
                        .metadata
                        .get(&format!("{arch}.rope.scaling.original_context_length"))
                        .or_else(|| ct.metadata.get(&format!("{arch}.context_length")))
                        .and_then(|v| v.to_u32().ok())
                        .map_or(4096.0, |n| n as f32),
                }),
                (kind, Some(factor)) => {
                    tracing::warn!(
                        scaling = kind,
                        factor,
                        "This model declares a RoPE scaling this build does not implement — \
                         serving it unscaled, which drifts from the model on long conversations"
                    );
                    RopeScaling::NONE
                }
            }
        };
        let own_rotation = std::env::var("SWARMLLM_LAYER_ROPE").as_deref() != Ok("0");
        let windowed = SlidingWindow::from_file(ct).and_then(|window| {
            let named = number("rope.freq_base_swa");
            // Gemma 3's windowed layers are never scaled (llama.cpp's
            // `rope_freq_scale_train_swa` = 1, and `rope_yarn` at a scale of
            // 1 changes no angle and lifts nothing).
            let (base, windowed_scaling) = match arch.as_str() {
                _ if !own_rotation => (global_base, scaling.clone()),
                "gemma3" => (named.unwrap_or(10_000.0), RopeScaling::NONE),
                _ => (named.unwrap_or(global_base), scaling.clone()),
            };
            let dim = ct
                .metadata
                .get(&format!("{arch}.rope.dimension_count_swa"))
                .and_then(|v| v.to_u32().ok())
                .map(|n| n as usize);
            // The file's factor list is the unwindowed layers' alone in these two.
            let file_factors = !matches!(arch.as_str(), "gemma4" | "lfm3");
            (base != global_base || windowed_scaling != scaling || dim.is_some() || !file_factors)
                .then_some(WindowedRope {
                    window,
                    base,
                    scaling: windowed_scaling,
                    dim,
                    file_factors,
                })
        });
        Self { scaling, windowed }
    }
}

/// What the lift of YaRN's cos and sin ([`RopeScaling::per_pair`]) is divided by: the same
/// lift with `yarn_log_multiplier` as its weight (llama.cpp's `get_yarn_attn_factor`,
/// `mscale` over `mscale_all_dim`). Mistral 3's is 1, so nothing of the lift is left; read
/// without it, its attention scores were 1.6 times the model's own. Of the families that run
/// here llama.cpp reads the key for that one alone.
fn lift_taken_back(arch: &str, factor: f32, number: &dyn Fn(&str) -> Option<f32>) -> f32 {
    let weight = (arch == "mistral3")
        .then(|| number("rope.scaling.yarn_log_multiplier"))
        .flatten();
    1.0 + 0.1 * weight.unwrap_or(0.0) * factor.max(1.0).ln()
}

/// A factor list the rotation can use: one per rotated pair, every one finite
/// and positive (it is a divisor).
pub(crate) fn check_rope_freqs(factors: &[f32], rope_dim: usize) -> Result<(), String> {
    if factors.len() != rope_dim / 2 {
        return Err(format!(
            "{ROPE_FREQS_TENSOR} has {} factors, expected {} (half the rotated dimensions)",
            factors.len(),
            rope_dim / 2
        ));
    }
    if factors.iter().any(|f| !f.is_finite() || *f <= 0.0) {
        return Err(format!(
            "{ROPE_FREQS_TENSOR} holds a factor that is not a positive number"
        ));
    }
    Ok(())
}

/// Load Long RoPE (SuRoPE) frequency scaling factors from GGUF tensors.
pub(super) fn load_longrope_factors<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    arch: &str,
    context_length: usize,
) -> Option<(Vec<f32>, f32)> {
    let has_long = ct.tensor_infos.contains_key("rope_factors_long.weight");
    let has_short = ct.tensor_infos.contains_key("rope_factors_short.weight");
    if !has_long || !has_short {
        return None;
    }
    let original_ctx = ct
        .metadata
        .get(&format!("{arch}.rope.scaling.original_context_length"))
        .and_then(|v| v.to_u32().ok())
        .unwrap_or(4096) as usize;
    let tensor_name = if context_length > original_ctx {
        "rope_factors_long.weight"
    } else {
        "rope_factors_short.weight"
    };
    let cpu = &Device::Cpu;
    let factors_qt = ct.tensor(reader, tensor_name, cpu).ok()?;
    let factors_t = factors_qt.dequantize(cpu).ok()?;
    let factors: Vec<f32> = factors_t.flatten_all().ok()?.to_vec1().ok()?;
    let scale = context_length as f64 / original_ctx as f64;
    let attn_factor = if scale <= 1.0 {
        1.0f32
    } else {
        ct.metadata
            .get(&format!("{arch}.rope.scaling.attn_factor"))
            .and_then(|v| v.to_f32().ok())
            .unwrap_or_else(|| (1.0 + scale.ln() / (original_ctx as f64).ln()).sqrt() as f32)
    };
    tracing::info!(
        original_ctx,
        context_length,
        tensor = tensor_name,
        attn_factor,
        factors_len = factors.len(),
        "Loaded Long RoPE factors"
    );
    Some((factors, attn_factor))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Factors of 1.0 divide nothing: the scaled rotation must equal plain RoPE
    /// exactly, so a model whose factors are all 1 is unchanged by #124's fix.
    #[test]
    fn unit_factors_are_plain_rope() {
        let dev = Device::Cpu;
        let (c0, s0) = precompute_freqs_cis(64, 500_000.0, 300, &dev).unwrap();
        let (c1, s1) =
            precompute_freqs_cis_longrope(64, 500_000.0, 0..300, &[1.0; 32], 1.0, &dev).unwrap();
        let diff = |a: &Tensor, b: &Tensor| {
            (a - b)
                .unwrap()
                .abs()
                .unwrap()
                .flatten_all()
                .unwrap()
                .max(0)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
        };
        assert_eq!(diff(&c0, &c1), 0.0);
        assert_eq!(diff(&s0, &s1), 0.0);
    }

    /// A factor of 32 turns its pair 32x slower — llama.cpp's
    /// `theta_base / freq_factor` — and leaves the other pairs alone.
    #[test]
    fn a_factor_divides_its_pairs_angle() {
        let dev = Device::Cpu;
        let mut factors = vec![1.0f32; 4];
        factors[3] = 32.0;
        let (c, s) =
            precompute_freqs_cis_longrope(8, 10_000.0, 0..100, &factors, 1.0, &dev).unwrap();
        let (cp, sp) = precompute_freqs_cis(8, 10_000.0, 100, &dev).unwrap();
        let at = |t: &Tensor, p: usize, i: usize| {
            t.get(p)
                .unwrap()
                .get(i)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
        };
        let pos = 99;
        let theta_plain = 1.0f32 / 10_000f32.powf(6.0 / 8.0);
        let want = (pos as f32 * theta_plain / 32.0).cos();
        assert!(
            (at(&c, pos, 3) - want).abs() < 1e-5,
            "{} vs {want}",
            at(&c, pos, 3)
        );
        assert_eq!(
            at(&c, pos, 0),
            at(&cp, pos, 0),
            "an unscaled pair is untouched"
        );
        assert_eq!(at(&s, pos, 1), at(&sp, pos, 1));
    }

    use crate::inference::split::gguf_meta::sliding_window_tests::header;
    use gguf_file::Value;

    /// A scale of 1 is plain RoPE bit for bit — every model that declares no
    /// scaling is unchanged — and a scale of 1/8 turns position 8p to where
    /// plain RoPE turns p.
    #[test]
    fn a_scale_multiplies_every_position() {
        let dev = Device::Cpu;
        let (c0, s0) = precompute_freqs_cis(16, 1_000_000.0, 64, &dev).unwrap();
        let (c1, s1) = precompute_freqs_cis_scaled(16, 1_000_000.0, 1.0, 0..64, &dev).unwrap();
        assert_eq!(c0.to_vec2::<f32>().unwrap(), c1.to_vec2::<f32>().unwrap());
        assert_eq!(s0.to_vec2::<f32>().unwrap(), s1.to_vec2::<f32>().unwrap());

        let (c8, s8) = precompute_freqs_cis_scaled(16, 1_000_000.0, 0.125, 0..64, &dev).unwrap();
        let (plain_c, plain_s) = (c0.to_vec2::<f32>().unwrap(), s0.to_vec2::<f32>().unwrap());
        let (scaled_c, scaled_s) = (c8.to_vec2::<f32>().unwrap(), s8.to_vec2::<f32>().unwrap());
        for p in 0..8 {
            for i in 0..8 {
                assert!(
                    (scaled_c[8 * p][i] - plain_c[p][i]).abs() < 1e-5,
                    "cos {p} {i}"
                );
                assert!(
                    (scaled_s[8 * p][i] - plain_s[p][i]).abs() < 1e-5,
                    "sin {p} {i}"
                );
            }
        }
    }

    fn gemma3(extra: Vec<(&str, Value)>) -> gguf_file::Content {
        let mut keys = vec![("gemma3.rope.freq_base", Value::F32(1_000_000.0))];
        keys.extend(extra);
        header("gemma3", keys)
    }

    /// The real 4B's keys (`sliding_window` 1024, linear, factor 8): its
    /// global layers turn at 1/8 speed, its windowed ones at base 10,000 and
    /// never scaled — `llama_model::get_rope_freq_base/scale` by `is_swa(il)`.
    #[test]
    fn gemma3_global_layers_scale_and_windowed_layers_turn_at_their_own_base() {
        let r = LayerRope::read(
            &gemma3(vec![
                ("gemma3.attention.sliding_window", Value::U32(1024)),
                ("gemma3.rope.scaling.type", Value::String("linear".into())),
                ("gemma3.rope.scaling.factor", Value::F32(8.0)),
            ]),
            1_000_000.0,
        );
        assert_eq!(r.scaling, RopeScaling::Linear(0.125));
        let w = r.windowed.expect("the windowed layers turn differently");
        assert_eq!((w.base, w.scaling), (10_000.0, RopeScaling::NONE));
        assert!(w.window.for_layer(4).is_some() && w.window.for_layer(5).is_none());

        // The 1B: no factor, and still a base of its own on windowed layers.
        let r = LayerRope::read(
            &gemma3(vec![("gemma3.attention.sliding_window", Value::U32(512))]),
            1_000_000.0,
        );
        assert_eq!(r.scaling, RopeScaling::NONE);
        assert_eq!(r.windowed.map(|w| w.base), Some(10_000.0));

        // A base the file names wins.
        let r = LayerRope::read(
            &gemma3(vec![
                ("gemma3.attention.sliding_window", Value::U32(512)),
                ("gemma3.rope.freq_base_swa", Value::F32(20_000.0)),
            ]),
            1_000_000.0,
        );
        assert_eq!(r.windowed.map(|w| w.base), Some(20_000.0));

        // No window named: no windowed layers, every layer the global rotation.
        let r = LayerRope::read(
            &gemma3(vec![("gemma3.rope.scaling.factor", Value::F32(8.0))]),
            1_000_000.0,
        );
        assert_eq!((r.scaling, r.windowed), (RopeScaling::Linear(0.125), None));
    }

    /// Gemma 4's windowed layers turn their own width (256 on the 12B, against
    /// the global layers' 512) at their own base, and never read the file's
    /// `rope_freqs`, which belong to the global layers; `SWARMLLM_LAYER_ROPE=0`
    /// takes their base and nothing else, since their heads are that width.
    #[test]
    fn gemma4_windowed_layers_turn_their_own_width_without_the_files_factors() {
        let ct = crate::inference::split::gguf_meta::sliding_window_tests::gemma4_12b();
        let r = LayerRope::read(&ct, 1_000_000.0);
        assert_eq!(r.scaling, RopeScaling::NONE);
        let w = r.windowed.expect("the windowed layers turn differently");
        assert_eq!(
            (w.base, w.dim, w.file_factors),
            (10_000.0, Some(256), false)
        );
        assert!(w.window.for_layer(4).is_some() && w.window.for_layer(5).is_none());
    }

    /// Gemma 2's windowed layers rotate as the rest (`llama_model_gemma2`
    /// copies the global base and scale) unless the file names a base, so the
    /// model it has always run builds no second table.
    #[test]
    fn gemma2_windowed_layers_rotate_as_the_rest_unless_the_file_names_a_base() {
        let r = LayerRope::read(&header("gemma2", vec![]), 10_000.0);
        assert_eq!((r.scaling, r.windowed), (RopeScaling::NONE, None));
        let r = LayerRope::read(
            &header(
                "gemma2",
                vec![("gemma2.rope.freq_base_swa", Value::F32(5_000.0))],
            ),
            10_000.0,
        );
        assert_eq!(
            r.windowed.map(|w| (w.base, w.scaling)),
            Some((5_000.0, RopeScaling::NONE))
        );
    }

    /// llama.cpp's reading for any family: no type means linear, the older
    /// `rope.scale_linear` key counts, `none` scales nothing, `yarn` carries
    /// its original context (the file's context when it names none), and a
    /// type this build does not implement is served unscaled.
    #[test]
    fn linear_and_yarn_scaling_are_read_and_nothing_else() {
        let scaling =
            |keys: Vec<(&str, Value)>| LayerRope::read(&header("llama", keys), 10_000.0).scaling;
        assert_eq!(scaling(vec![]), RopeScaling::NONE);
        assert_eq!(
            scaling(vec![("llama.rope.scaling.factor", Value::F32(4.0))]),
            RopeScaling::Linear(0.25)
        );
        assert_eq!(
            scaling(vec![("llama.rope.scale_linear", Value::F32(2.0))]),
            RopeScaling::Linear(0.5)
        );
        let typed = |kind: &str, extra: Vec<(&str, Value)>| {
            let mut keys = vec![
                ("llama.rope.scaling.type", Value::String(kind.into())),
                ("llama.rope.scaling.factor", Value::F32(4.0)),
                ("llama.context_length", Value::U32(131_072)),
            ];
            keys.extend(extra);
            scaling(keys)
        };
        assert_eq!(typed("linear", vec![]), RopeScaling::Linear(0.25));
        assert_eq!(typed("none", vec![]), RopeScaling::NONE);
        assert_eq!(typed("longrope", vec![]), RopeScaling::NONE);
        let yarn = |original: f32| {
            RopeScaling::Yarn(Yarn {
                freq_scale: 0.25,
                original_context: original,
                attn_factor: 1.0,
            })
        };
        assert_eq!(typed("yarn", vec![]), yarn(131_072.0), "the file's context");
        assert_eq!(
            typed(
                "yarn",
                vec![(
                    "llama.rope.scaling.original_context_length",
                    Value::U32(32_768)
                )]
            ),
            yarn(32_768.0)
        );
    }

    /// Ministral 3's own keys (the 3B's header, 2027-01-02): its lift is taken back whole, and
    /// a family llama.cpp does not read the key for keeps its own.
    #[test]
    fn mistral_3s_yarn_lifts_nothing() {
        let of = |arch: &str| {
            let keys = [
                ("rope.scaling.type", Value::String("yarn".into())),
                ("rope.scaling.factor", Value::F32(16.0)),
                ("rope.scaling.original_context_length", Value::U32(16_384)),
                ("rope.scaling.yarn_log_multiplier", Value::F32(1.0)),
            ];
            let keys: Vec<(String, Value)> = keys
                .into_iter()
                .map(|(key, value)| (format!("{arch}.{key}"), value))
                .collect();
            let keys = keys.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
            let scaling = LayerRope::read(&header(arch, keys), 1_000_000.0).scaling;
            scaling.per_pair(1_000_000.0, 128)
        };
        let (pairs, lift) = of("mistral3");
        assert!((lift - 1.0).abs() < 1e-6, "{lift}");
        assert_eq!((pairs[0], pairs[63]), (1.0, 1.0 / 16.0));
        let (same, llamas) = of("llama");
        assert_eq!(pairs, same);
        assert!((llamas - (1.0 + 0.1 * 16f32.ln())).abs() < 1e-6, "{llamas}");
    }

    /// YaRN on Qwen3's documented 128K setting (factor 4, original context
    /// 32,768, base 1,000,000, 128 rotated dimensions), worked by hand from
    /// `ggml_rope_yarn_corr_dims`: the ramp runs from pair
    /// floor(128 ln(32768 / 64π) / 2 ln 1e6) = 23 to
    /// ceil(128 ln(32768 / 2π) / 2 ln 1e6) = 40. Pairs up to 23 keep their
    /// angle, pairs from 40 take the factor, pair 31 is 9/17 of the way
    /// back from it, and cos/sin are lifted by 1 + 0.1 ln 4.
    #[test]
    fn yarn_ramps_the_slow_pairs_to_the_factor() {
        let qwen = RopeScaling::Yarn(Yarn {
            freq_scale: 0.25,
            original_context: 32_768.0,
            attn_factor: 1.0,
        });
        let (m, lift) = qwen.per_pair(1_000_000.0, 128);
        assert_eq!(m.len(), 64);
        assert!(m[..=23].iter().all(|&x| x == 1.0), "{:?}", &m[..=23]);
        assert!(m[40..].iter().all(|&x| x == 0.25), "{:?}", &m[40..]);
        let ramp = 9.0 / 17.0;
        assert!(
            (m[31] - (0.25 * (1.0 - ramp) + ramp)).abs() < 1e-6,
            "{}",
            m[31]
        );
        assert!(m.windows(2).all(|w| w[1] <= w[0]), "monotone");
        assert!((lift - (1.0 + 0.1 * 4f32.ln())).abs() < 1e-6, "{lift}");
        // No scaling: every multiplier and the lift are 1.
        let (m, lift) = RopeScaling::NONE.per_pair(1_000_000.0, 128);
        assert!(m.iter().all(|&x| x == 1.0) && lift == 1.0);
    }

    /// [`tables_for`] is the one table builder. Unscaled and unfactored it is
    /// the plain builder bit for bit (every drafter before gpt-oss's, every
    /// model naming no scaling). With gpt-oss's YaRN — a factor of 32 over
    /// 4,096 positions, base 150,000, 64 rotated dimensions, which its DFlash
    /// drafter names too — the ramp runs from pair
    /// floor(64 ln(4096 / 64π) / 2 ln 150000) = 8 to
    /// ceil(64 ln(4096 / 2π) / 2 ln 150000) = 18, each pair turns at its
    /// multiplier and cos/sin are lifted by 1 + 0.1 ln 32.
    #[test]
    fn one_table_builder_plain_bit_for_bit_and_yarn_by_its_pairs() {
        let dev = Device::Cpu;
        let rows = |t: Tensor| t.to_vec2::<f32>().unwrap();
        let (c0, s0) = precompute_freqs_cis(64, 150_000.0, 300, &dev).unwrap();
        let (c1, s1) = tables_for(64, 150_000.0, &RopeScaling::NONE, None, 0..300, &dev).unwrap();
        assert_eq!(rows(c0), rows(c1));
        assert_eq!(rows(s0), rows(s1));

        let yarn = RopeScaling::Yarn(Yarn {
            freq_scale: 1.0 / 32.0,
            original_context: 4_096.0,
            attn_factor: 1.0,
        });
        let (m, lift) = yarn.per_pair(150_000.0, 64);
        assert!(m[..=8].iter().all(|&x| x == 1.0), "{:?}", &m[..=8]);
        assert!(m[18..].iter().all(|&x| x == 1.0 / 32.0), "{:?}", &m[18..]);
        assert!((lift - (1.0 + 0.1 * 32f32.ln())).abs() < 1e-6, "{lift}");
        // A run of positions is the same rows of a longer table.
        for scaling in [&RopeScaling::NONE, &yarn] {
            let whole = tables_for(64, 150_000.0, scaling, None, 0..9_000, &dev).unwrap();
            let run = tables_for(64, 150_000.0, scaling, None, 8_190..8_210, &dev).unwrap();
            assert_eq!(rows(whole.0.narrow(0, 8_190, 20).unwrap()), rows(run.0));
            assert_eq!(rows(whole.1.narrow(0, 8_190, 20).unwrap()), rows(run.1));
        }
        let (c, s) = tables_for(64, 150_000.0, &yarn, None, 0..1_000, &dev).unwrap();
        let (c, s) = (rows(c), rows(s));
        for (p, pair) in [(1usize, 0usize), (37, 5), (999, 12), (999, 31)] {
            let angle = p as f32 * m[pair] / 150_000f32.powf(2.0 * pair as f32 / 64.0);
            assert!(
                (c[p][pair] - lift * angle.cos()).abs() < 1e-3,
                "cos at {p}, pair {pair}: {} against {}",
                c[p][pair],
                lift * angle.cos()
            );
            assert!(
                (s[p][pair] - lift * angle.sin()).abs() < 1e-3,
                "sin at {p}, pair {pair}"
            );
        }
    }

    /// FUTURE_WORK #672: a part that came from another computer brings no
    /// `rope_freqs.bin`, and a Gemma 4 segment without it turned the three
    /// quarters of each global head that must stay still. The family's factors
    /// are made here, equal to what every file carries; a family whose factors
    /// its header cannot tell keeps plain RoPE; a file that has no such tensor
    /// is no such case.
    #[test]
    fn a_gemma_4_segment_without_the_factors_file_turns_as_the_model_does() {
        use candle_core::quantized::{gguf_file, GgmlDType};
        let names_the_factors = |listed: bool| gguf_file::Content {
            magic: gguf_file::VersionedMagic::GgufV3,
            metadata: Default::default(),
            tensor_infos: listed
                .then(|| {
                    (
                        ROPE_FREQS_TENSOR.to_string(),
                        gguf_file::TensorInfo {
                            ggml_dtype: GgmlDType::F32,
                            shape: candle_core::Shape::from(256),
                            offset: 0,
                            stored: Default::default(),
                        },
                    )
                })
                .into_iter()
                .collect(),
            tensor_data_offset: 64,
        };
        // The bytes of a node without part 0: nothing where the tensor lies.
        let read = |listed: bool, arch: &str| {
            let mut nothing_there = std::io::Cursor::new(vec![0u8; 64]);
            rope_freqs_here(&names_the_factors(listed), &mut nothing_there, arch, 512)
        };
        let made = read(true, "gemma4").expect("the family's own");
        assert!(check_rope_freqs(&made, 512).is_ok());
        assert_eq!(made[..64], [1.0f32; 64], "the first quarter turns");
        assert_eq!(made[64..], [1e30f32; 192], "the rest is held still");
        assert_eq!(read(true, "llama"), None);
        assert_eq!(read(false, "gemma4"), None);

        // Read from the file where it can be, whatever the family.
        let mut file = vec![0u8; 64];
        file.extend([2.0f32; 256].iter().flat_map(|x| x.to_le_bytes()));
        let mut reader = std::io::Cursor::new(file);
        assert_eq!(
            rope_freqs_here(&names_the_factors(true), &mut reader, "gemma4", 512),
            Some(vec![2.0; 256])
        );
    }

    #[test]
    fn factors_of_the_wrong_length_or_sign_are_refused() {
        assert!(check_rope_freqs(&[1.0; 32], 64).is_ok());
        assert!(check_rope_freqs(&[1.0; 31], 64).is_err());
        let mut bad = vec![1.0f32; 32];
        bad[5] = 0.0;
        assert!(check_rope_freqs(&bad, 64).is_err());
        bad[5] = f32::NAN;
        assert!(check_rope_freqs(&bad, 64).is_err());
    }
}
