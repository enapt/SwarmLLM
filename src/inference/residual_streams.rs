//! What a layer's half reads, and what its output joins: a norm of the one
//! residual stream every family but Qwen4 keeps, or Qwen4's mix of several.
//!
//! Qwen4 (`qwen4exp`, FUTURE_WORK #788) has no layer norms. Its hidden state is
//! `S` parallel residual streams, `[batch, positions, S × width]`, and before
//! each half of a layer (and before the output head, whose mix stands in for
//! the output norm) they are mixed into one row of `width`:
//!
//! ```text
//! n      = rms_norm(each stream) × weight[stream]
//! lo|inj = (down|inject)(n) ÷ S
//! x      = mean over the streams of n × sigmoid(up(silu(lo)))
//! ```
//!
//! and the half's output `y` joins every stream by its own weight:
//! `stream[s] += y × 2·sigmoid(inj[s])`.
//!
//! Prior art: llama.cpp master `src/models/qwen4exp.cpp`, `build_hc_mix` and
//! `build_hc_combine` (hyper-connections). Taken as they are; `down` and
//! `inject` are one matrix in the converter's files and two in older ones, and
//! both are read.
//!
//! **Why a type and not a branch at each site**: the executor runs a hybrid
//! layer at four sites (attention and recurrent, one request and a batch), and
//! the output head at two. [`LayerInput::read`] and [`Joins::with`] are the one
//! place the two shapes of a layer differ.

use candle_core::{Module, Result, Tensor, D};

use crate::inference::layers::QMatMul;
use crate::inference::residual_norm::{Residual, RmsNorm};

/// What stands before a layer's half, and before the output head.
#[derive(Debug, Clone)]
pub(crate) enum LayerInput {
    Norm(RmsNorm),
    Streams(Box<StreamMixer>),
}

impl From<RmsNorm> for LayerInput {
    fn from(norm: RmsNorm) -> Self {
        Self::Norm(norm)
    }
}

/// What a half's output joins: the residual its input was normed from, or the
/// streams with the weight each takes the output at.
pub(crate) enum Joins {
    Residual(Tensor),
    Streams { streams: Tensor, weights: Tensor },
}

impl Joins {
    /// The hidden state once `out` has joined. One stream's sum is left
    /// untaken, for the next norm to fuse ([`Residual::add_norm`]).
    pub(crate) fn with(self, out: Tensor) -> Result<Residual> {
        match self {
            Self::Residual(base) => Ok(Residual::pending(out, base)),
            Self::Streams { streams, weights } => {
                let (batch, positions, width) = out.dims3()?;
                let count = weights.dim(D::Minus1)?;
                let each = out
                    .unsqueeze(2)?
                    .broadcast_mul(&weights.unsqueeze(3)?)?
                    .reshape((batch, positions, count * width))?;
                Ok(Residual::Ready((streams + each)?))
            }
        }
    }

    /// The hidden state the half read, before its output joins.
    pub(crate) fn before(&self) -> &Tensor {
        match self {
            Self::Residual(base) => base,
            Self::Streams { streams, .. } => streams,
        }
    }
}

impl LayerInput {
    /// Resolve `hidden` and read this half's input from it.
    pub(crate) fn read(&self, hidden: Residual) -> Result<(Joins, Tensor)> {
        match self {
            Self::Norm(norm) => {
                let (base, x) = hidden.add_norm(norm)?;
                Ok((Joins::Residual(base), x))
            }
            Self::Streams(mixer) => {
                let streams = hidden.into_tensor()?;
                let (x, weights) = mixer.mix(&streams)?;
                let weights = match weights {
                    Some(weights) => weights,
                    None => candle_core::bail!("a layer's stream mixer has no inject weights"),
                };
                Ok((Joins::Streams { streams, weights }, x))
            }
        }
    }

    /// The row the output head multiplies: `hidden` through the output norm,
    /// or through the head's own mix.
    pub(crate) fn read_for_the_head(&self, hidden: Residual) -> Result<Tensor> {
        match self {
            Self::Norm(norm) => Ok(hidden.add_norm(norm)?.1),
            Self::Streams(mixer) => Ok(mixer.mix(&hidden.into_tensor()?)?.0),
        }
    }

    /// [`Self::read_for_the_head`] of a hidden state that is one tensor.
    pub(crate) fn forward(&self, hidden: &Tensor) -> Result<Tensor> {
        match self {
            Self::Norm(norm) => norm.forward(hidden),
            Self::Streams(mixer) => Ok(mixer.mix(hidden)?.0),
        }
    }

    /// The plain norm, where this is one.
    pub(crate) fn as_norm(&self) -> Option<&RmsNorm> {
        match self {
            Self::Norm(norm) => Some(norm),
            Self::Streams(_) => None,
        }
    }

    /// The weights that go through [`QMatMul`], for `projections_mut`.
    pub(crate) fn projections_mut(&mut self) -> Vec<&mut QMatMul> {
        match self {
            Self::Norm(_) => Vec::new(),
            Self::Streams(mixer) => {
                let StreamMixer { down, up, .. } = mixer.as_mut();
                let mut held = match down {
                    Down::WithInject(both) => vec![both],
                    Down::Apart { down, inject } => {
                        let mut held = vec![down];
                        held.extend(inject.as_mut());
                        held
                    }
                };
                held.push(up);
                held
            }
        }
    }
}

/// The low-rank half of a mixer's gate and the streams' weights: one matrix
/// whose last `S` rows are the weights, or two.
#[derive(Debug, Clone)]
pub(crate) enum Down {
    WithInject(QMatMul),
    /// The output head's mix joins nothing: its `inject` is `None`.
    Apart {
        down: QMatMul,
        inject: Option<QMatMul>,
    },
}

/// An RMS norm over each residual stream by itself, times that stream's weight.
#[derive(Debug, Clone)]
pub(crate) struct StreamNorm {
    /// `[streams, width]`: the converter folded `1 + w` into it.
    weight: Tensor,
    /// Ones, `[width]`: the norm of a stream before its own weight.
    unit: Tensor,
    eps: f64,
}

impl StreamNorm {
    /// `weight` is the file's norm, `streams × width` values in any shape.
    pub(crate) fn new(weight: &Tensor, streams: usize, eps: f64) -> Result<Self> {
        let values = weight.elem_count();
        if streams < 2 || !values.is_multiple_of(streams) {
            candle_core::bail!("{values} norm weights for {streams} residual streams");
        }
        let width = values / streams;
        Ok(Self {
            weight: weight.reshape((streams, width))?,
            unit: Tensor::ones(width, weight.dtype(), weight.device())?,
            eps,
        })
    }

    /// `(streams, width)`.
    pub(crate) fn dims(&self) -> Result<(usize, usize)> {
        self.weight.dims2()
    }

    /// `[batch, positions, streams × width]` → `[batch, positions, streams,
    /// width]`.
    pub(crate) fn forward(&self, hidden: &Tensor) -> Result<Tensor> {
        let (streams, width) = self.dims()?;
        let (batch, positions, all) = hidden.dims3()?;
        if all != streams * width {
            candle_core::bail!("{all} values a position for {streams} streams of {width}");
        }
        candle_nn::ops::rms_norm(
            &hidden.reshape((batch, positions, streams, width))?,
            &self.unit,
            self.eps as f32,
        )?
        .broadcast_mul(&self.weight)
    }
}

/// One mix of the residual streams (module doc).
#[derive(Debug, Clone)]
pub(crate) struct StreamMixer {
    norm: StreamNorm,
    down: Down,
    up: QMatMul,
}

impl StreamMixer {
    /// `weight` is the file's norm, `streams × width` values in any shape;
    /// `width` is the embedding's own. The count of streams is a word in the
    /// file's header, and the first layer copies each row that many times
    /// ([`every_stream_starts_as`]): held to the values that are there, a file
    /// that claims thousands is refused here and not by the memory it takes.
    pub(crate) fn new(
        weight: &Tensor,
        streams: usize,
        width: usize,
        eps: f64,
        down: Down,
        up: QMatMul,
    ) -> Result<Self> {
        let values = weight.elem_count();
        if streams.checked_mul(width) != Some(values) {
            candle_core::bail!("{values} norm weights for {streams} residual streams of {width}");
        }
        Ok(Self {
            norm: StreamNorm::new(weight, streams, eps)?,
            down,
            up,
        })
    }

    /// `[batch, positions, streams × width]` → the mixed row
    /// `[batch, positions, width]`, and the weight each stream takes the
    /// half's output at, `[batch, positions, streams]`.
    fn mix(&self, hidden: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
        let (streams, width) = self.norm.dims()?;
        let (batch, positions, all) = hidden.dims3()?;
        let flat = self
            .norm
            .forward(hidden)?
            .reshape((batch, positions, all))?;

        let share = 1.0 / streams as f64;
        let (low, inject) = match &self.down {
            Down::WithInject(both) => {
                let rows = both.forward(&flat)?.affine(share, 0.0)?;
                let rank = rows.dim(D::Minus1)?.checked_sub(streams);
                let Some(rank) = rank.filter(|r| *r > 0) else {
                    candle_core::bail!("a stream mixer's joined matrix has no low-rank rows");
                };
                let low = rows.narrow(D::Minus1, 0, rank)?.contiguous()?;
                (low, Some(rows.narrow(D::Minus1, rank, streams)?))
            }
            Down::Apart { down, inject } => {
                let low = down.forward(&flat)?.affine(share, 0.0)?;
                let inject = match inject {
                    Some(inject) => Some(inject.forward(&flat)?.affine(share, 0.0)?),
                    None => None,
                };
                (low, inject)
            }
        };
        let gate = candle_nn::ops::sigmoid(&self.up.forward(&candle_nn::ops::silu(&low)?)?)?;
        let mixed = (flat * gate)?
            .reshape((batch, positions, streams, width))?
            .sum(2)?
            .affine(share, 0.0)?;
        // 2·sigmoid is 1 at zero: a weight the file leaves at 0 is a plain
        // residual add.
        let weights = inject
            .map(|i| candle_nn::ops::sigmoid(&i)?.affine(2.0, 0.0))
            .transpose()?;
        Ok((mixed, weights))
    }
}

/// The embedding as the first layer of a model with `streams` residual streams
/// reads it: every stream starts as the same row.
pub(crate) fn every_stream_starts_as(rows: &Tensor, streams: usize) -> Result<Tensor> {
    let copies: Vec<&Tensor> = std::iter::repeat_n(rows, streams).collect();
    Tensor::cat(&copies, D::Minus1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::{GgmlDType, QTensor};
    use candle_core::Device;

    const STREAMS: usize = 4;
    const WIDTH: usize = 32;
    const RANK: usize = 8;
    const EPS: f64 = 1e-6;

    /// Values that differ everywhere, with no random source to seed.
    fn values(n: usize, seed: f32, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 + 1.0) * (0.7331 + seed)).sin() * scale)
            .collect()
    }

    fn matrix(v: &[f32], rows: usize, cols: usize) -> QMatMul {
        let t = Tensor::from_slice(v, (rows, cols), &Device::Cpu).unwrap();
        QMatMul::from_qtensor(QTensor::quantize(&t, GgmlDType::F32).unwrap()).unwrap()
    }

    fn times(m: &[f32], rows: usize, x: &[f32]) -> Vec<f32> {
        (0..rows)
            .map(|r| {
                let row = &m[r * x.len()..(r + 1) * x.len()];
                row.iter().zip(x).map(|(a, b)| a * b).sum()
            })
            .collect()
    }

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    struct Weights {
        norm: Vec<f32>,
        down: Vec<f32>,
        inject: Vec<f32>,
        up: Vec<f32>,
    }

    fn weights() -> Weights {
        let all = STREAMS * WIDTH;
        Weights {
            norm: values(all, 0.1, 0.2).iter().map(|v| v + 1.0).collect(),
            down: values(RANK * all, 0.2, 0.3),
            inject: values(STREAMS * all, 0.3, 0.3),
            up: values(all * RANK, 0.4, 0.5),
        }
    }

    impl Weights {
        fn mixer(&self, joined: bool) -> StreamMixer {
            let all = STREAMS * WIDTH;
            let down = if joined {
                let both = [self.down.clone(), self.inject.clone()].concat();
                Down::WithInject(matrix(&both, RANK + STREAMS, all))
            } else {
                Down::Apart {
                    down: matrix(&self.down, RANK, all),
                    inject: Some(matrix(&self.inject, STREAMS, all)),
                }
            };
            let norm = Tensor::from_slice(&self.norm, all, &Device::Cpu).unwrap();
            StreamMixer::new(
                &norm,
                STREAMS,
                WIDTH,
                EPS,
                down,
                matrix(&self.up, all, RANK),
            )
            .unwrap()
        }

        /// One position by plain loops, off the formulas in the module doc:
        /// the half's input, then the streams once `y` has joined them.
        fn by_hand(&self, hidden: &[f32], y: &[f32]) -> (Vec<f32>, Vec<f32>) {
            let mut normed = vec![0f32; hidden.len()];
            for s in 0..STREAMS {
                let row = &hidden[s * WIDTH..(s + 1) * WIDTH];
                let mean = row.iter().map(|v| v * v).sum::<f32>() / WIDTH as f32;
                for (c, v) in row.iter().enumerate() {
                    let at = s * WIDTH + c;
                    normed[at] = v / (mean + EPS as f32).sqrt() * self.norm[at];
                }
            }
            let share = 1.0 / STREAMS as f32;
            let low: Vec<f32> = times(&self.down, RANK, &normed)
                .iter()
                .map(|v| v * share)
                .map(|v| v * sigmoid(v))
                .collect();
            let gate = times(&self.up, STREAMS * WIDTH, &low);
            let x = (0..WIDTH)
                .map(|c| {
                    (0..STREAMS)
                        .map(|s| normed[s * WIDTH + c] * sigmoid(gate[s * WIDTH + c]))
                        .sum::<f32>()
                        * share
                })
                .collect();
            let inject = times(&self.inject, STREAMS, &normed);
            let joined = (0..STREAMS * WIDTH)
                .map(|at| {
                    let w = 2.0 * sigmoid(inject[at / WIDTH] * share);
                    hidden[at] + y[at % WIDTH] * w
                })
                .collect();
            (x, joined)
        }
    }

    fn assert_near(what: &str, got: &Tensor, want: &[f32]) {
        let got = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(got.len(), want.len(), "{what}");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() < 2e-5, "{what} [{i}]: {g} for {w}");
        }
    }

    /// Two requests of three positions, each its own values: a mix that took
    /// the wrong axis for the streams, the positions or the batch differs.
    #[test]
    fn a_mix_and_its_join_are_the_formulas_whichever_way_the_file_writes_them() {
        let (batch, positions, all) = (2, 3, STREAMS * WIDTH);
        let hidden = values(batch * positions * all, 0.5, 1.5);
        let y = values(batch * positions * WIDTH, 0.6, 0.8);
        let w = weights();
        let (mut want_x, mut want_joined) = (Vec::new(), Vec::new());
        for (h, y) in hidden.chunks(all).zip(y.chunks(WIDTH)) {
            let (x, joined) = w.by_hand(h, y);
            want_x.extend(x);
            want_joined.extend(joined);
        }
        let hidden = Tensor::from_vec(hidden, (batch, positions, all), &Device::Cpu).unwrap();
        let y = Tensor::from_vec(y, (batch, positions, WIDTH), &Device::Cpu).unwrap();
        for joined in [true, false] {
            let input = LayerInput::Streams(Box::new(w.mixer(joined)));
            let (joins, x) = input.read(Residual::Ready(hidden.clone())).unwrap();
            assert_near("the half's input", &x, &want_x);
            let after = joins.with(y.clone()).unwrap().into_tensor().unwrap();
            assert_near("the streams after it", &after, &want_joined);
        }
    }

    /// The output head's mix has no `inject`: it is read for the head, and is
    /// refused where an output would have to join the streams.
    #[test]
    fn the_heads_mix_reads_a_row_and_joins_nothing() {
        let w = weights();
        let all = STREAMS * WIDTH;
        let hidden = values(all, 0.5, 1.5);
        let (want, _) = w.by_hand(&hidden, &[0.0; WIDTH]);
        let norm = Tensor::from_slice(&w.norm, all, &Device::Cpu).unwrap();
        let down = Down::Apart {
            down: matrix(&w.down, RANK, all),
            inject: None,
        };
        let up = matrix(&w.up, all, RANK);
        let head = LayerInput::Streams(Box::new(
            StreamMixer::new(&norm, STREAMS, WIDTH, EPS, down, up).unwrap(),
        ));
        let hidden = Tensor::from_vec(hidden, (1, 1, all), &Device::Cpu).unwrap();
        let x = head
            .read_for_the_head(Residual::Ready(hidden.clone()))
            .unwrap();
        assert_near("the head's row", &x, &want);
        assert!(head.read(Residual::Ready(hidden)).is_err());
    }

    /// A header's count of streams is held to the weights that are there: the
    /// same norm read as 32 times as many streams of one value each would have
    /// the first layer copy every row that often.
    #[test]
    fn a_count_of_streams_the_weights_do_not_carry_is_refused() {
        let norm = Tensor::ones(STREAMS * WIDTH, candle_core::DType::F32, &Device::Cpu).unwrap();
        let mixer = |streams: usize, width: usize| {
            let (down, up) = (
                Down::WithInject(matrix(&values(RANK, 0.2, 1.0), 1, RANK)),
                matrix(&values(RANK, 0.3, 1.0), 1, RANK),
            );
            StreamMixer::new(&norm, streams, width, EPS, down, up)
        };
        mixer(STREAMS, WIDTH).unwrap();
        for (streams, width) in [
            (STREAMS * WIDTH, WIDTH),
            (STREAMS, 1),
            (STREAMS, 0),
            (usize::MAX, WIDTH),
        ] {
            assert!(mixer(streams, width).is_err(), "{streams} of {width}");
        }
    }

    #[test]
    fn every_stream_starts_as_the_embedding() {
        let rows = Tensor::from_vec(values(6, 0.1, 1.0), (1, 2, 3), &Device::Cpu).unwrap();
        let hidden = every_stream_starts_as(&rows, STREAMS).unwrap();
        assert_eq!(hidden.dims(), [1, 2, 3 * STREAMS]);
        let hidden = hidden.reshape((1, 2, STREAMS, 3)).unwrap();
        for s in 0..STREAMS {
            let stream = hidden.narrow(2, s, 1).unwrap().squeeze(2).unwrap();
            assert_eq!(
                stream.to_vec3::<f32>().unwrap(),
                rows.to_vec3::<f32>().unwrap()
            );
        }
    }
}
