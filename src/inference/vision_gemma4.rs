//! Gemma 4's picture readers (FUTURE_WORK #115 (4)).
//!
//! Two kinds, which share how a picture is cut and where its patches say they are:
//!
//! - **`gemma4v`** (E2B, E4B, 26B-A4B, 31B): a vision transformer over 16-pixel patches, each 3 × 3 of them averaged into
//!   one row of the prompt.
//! - **`gemma4uv`** (the 12B): no transformer. Each 48-pixel patch goes through one matrix and three norms, and the
//!   language model does the looking.
//!
//! Neither makes a picture a square: it keeps its shape, at a size whose rows number 70 to 280, so two pictures of one
//! prompt take different numbers of rows ([`super::vision::RowsOfEach`]).
//!
//! Prior art: llama.cpp `tools/mtmd/models/gemma4v.cpp`, `gemma4uv.cpp`, `mtmd-graph.cpp::build_vit` and
//! `mtmd-image.cpp::calc_size_preserved_ratio`, followed step by step; `examples/image_rows_reference.cpp` runs them.

use candle_core::{DType, Device, Result, Tensor, D};

use super::vision::{attend, LayersRead};
use super::vision_rows;

/// Rows a picture takes at least and at most: llama.cpp's `set_limit_image_tokens(70, …)` under
/// `set_default_max_tokens(280)`, the `max_soft_tokens` of Google's own processor.
const FEWEST_ROWS: u32 = 70;
const MOST_ROWS: u32 = 280;

/// The base of the rotary positions of a patch's column and row.
const ROPE_BASE: f32 = 100.0;

/// What a layer's input and output are held between (`Gemma4ClippableLinear`): the E2B's and E4B's files state it per
/// layer, the others not at all.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Held {
    pub input: (f32, f32),
    pub output: (f32, f32),
}

/// A matrix without a bias, with what its values are held between.
pub(crate) struct HeldLinear {
    /// `[out, in]`, in the dtype the products run in.
    pub weight: Tensor,
    pub held: Option<Held>,
}

impl HeldLinear {
    /// `[rows, in]` → `[rows, out]`, f32 in and out whatever the product runs in.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = match self.held {
            Some(held) => x.clamp(held.input.0, held.input.1)?,
            None => x.clone(),
        };
        let y = vision_rows::product(&x.to_dtype(self.weight.dtype())?, &self.weight)?
            .to_dtype(DType::F32)?;
        match self.held {
            Some(held) => y.clamp(held.output.0, held.output.1),
            None => Ok(y),
        }
    }
}

/// One block of the transformer. Every norm is an RMS norm with a weight.
pub(crate) struct Block {
    pub before_attention: Tensor,
    pub q: HeldLinear,
    pub k: HeldLinear,
    pub v: HeldLinear,
    pub out: HeldLinear,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub after_attention: Tensor,
    pub before_ff: Tensor,
    pub up: HeldLinear,
    pub gate: HeldLinear,
    pub down: HeldLinear,
    pub after_ff: Tensor,
}

/// The patches of one picture and where each is.
struct Grid {
    columns: usize,
    rows: usize,
}

impl Grid {
    /// Each patch's column, then each patch's row, in reading order.
    fn places(&self) -> (Vec<u32>, Vec<u32>) {
        (0..self.rows as u32)
            .flat_map(|y| (0..self.columns as u32).map(move |x| (x, y)))
            .unzip()
    }
}

/// The transformer of `gemma4v`, and what follows it.
pub(crate) struct Transformer {
    pub blocks: Vec<Block>,
    pub heads: usize,
    /// Patches along each side of the square averaged into one row.
    pub pool: usize,
    /// `v.std_bias` and `v.std_scale`, where the file has them.
    pub standard: Option<(Tensor, Tensor)>,
}

/// The three norms (weight, bias) around the one matrix of `gemma4uv`, and that matrix's bias.
pub(crate) struct Embedder {
    pub patch_norm: (Tensor, Tensor),
    pub bias: Tensor,
    pub embedded_norm: (Tensor, Tensor),
    pub placed_norm: (Tensor, Tensor),
}

pub(crate) enum Looks {
    Transformer(Transformer),
    Embedder(Embedder),
}

/// A Gemma 4 picture reader, of either kind.
pub struct Gemma4Reader {
    /// Pixels along a patch's side.
    pub(crate) patch: usize,
    /// `[hidden, 3 · patch²]`.
    pub(crate) patch_embed: Tensor,
    /// `[2, places, hidden]`: by column, then by row.
    pub(crate) places: Tensor,
    pub(crate) looks: Looks,
    /// `mm.input_projection`, into the language model's width.
    pub(crate) projection: HeldLinear,
    pub(crate) eps: f64,
}

/// The size a picture is read at: its own, to the nearest whole row either way, unless that is more rows than a picture
/// may take, or fewer. llama.cpp's `calc_size_preserved_ratio`, in its f32. A strip so long that one row of it is over
/// the most is shortened, as Google's processor does and llama.cpp does not.
pub(crate) fn size_read_at(width: u32, height: u32, side: u32) -> (u32, u32) {
    let (most, fewest) = (MOST_ROWS * side * side, FEWEST_ROWS * side * side);
    let (w, h, by) = (width as f32, height as f32, side as f32);
    let up = |x: f32| (x / by).ceil() as u32 * side;
    let down = |x: f32| side.max((x / by).floor() as u32 * side);
    let nearest = |x: f32| side.max((x / by).round() as u32 * side);
    let (mut across, mut along) = (nearest(w), nearest(h));
    let pixels = u64::from(across) * u64::from(along);
    if pixels > u64::from(most) {
        let shrink = (h * w / most as f32).sqrt();
        (across, along) = (down(w / shrink), down(h / shrink));
    } else if pixels < u64::from(fewest) {
        let grow = (fewest as f32 / (h * w)).sqrt();
        (across, along) = (up(w * grow), up(h * grow));
    }
    let longest = |other: u32| (MOST_ROWS / (other / side)).max(1) * side;
    if across >= along {
        (across.min(longest(along)), along)
    } else {
        (across, along.min(longest(across)))
    }
}

/// `x` over its root mean square, times `weight` where there is one. f32 in and out.
fn rms(x: &Tensor, weight: Option<&Tensor>, eps: f64) -> Result<Tensor> {
    let weight = match weight {
        Some(w) => w.clone(),
        None => Tensor::ones(x.dim(D::Minus1)?, DType::F32, x.device())?,
    };
    candle_nn::ops::rms_norm(&x.contiguous()?, &weight, eps as f32)
}

fn layer_norm((weight, bias): &(Tensor, Tensor), x: &Tensor) -> Result<Tensor> {
    use candle_core::Module;
    // PyTorch's default, which the 12B's reader was trained with; the file does not say it.
    candle_nn::LayerNorm::new(weight.clone(), bias.clone(), 1e-5).forward(x)
}

/// The tanh form of GELU, on every core where this is the processor.
fn gelu(x: &Tensor) -> Result<Tensor> {
    if vision_rows::reads(x) {
        vision_rows::biased_and_activated(x, None, vision_rows::gelu_tanh)
    } else {
        x.gelu()
    }
}

/// The turns of a head's halves: the first by a patch's column, the second by its row, each half in the order
/// (first quarter, second quarter) that ggml calls NEOX. `[patches, width / 2]`, cosines and sines.
struct Turns {
    cos: Tensor,
    sin: Tensor,
}

impl Turns {
    fn of(grid: &Grid, head: usize, device: &Device) -> Result<Self> {
        let (half, quarter) = (head / 2, head / 4);
        let speed: Vec<f32> = (0..quarter)
            .map(|i| ROPE_BASE.powf(-2.0 * i as f32 / half as f32))
            .collect();
        let (columns, rows) = grid.places();
        let angles: Vec<f32> = columns
            .iter()
            .zip(&rows)
            .flat_map(|(x, y)| [*x as f32, *y as f32])
            .flat_map(|at| speed.iter().map(move |s| at * s))
            .collect();
        let angles = Tensor::from_vec(angles, (columns.len(), 2, quarter), device)?;
        Ok(Self {
            cos: angles.cos()?,
            sin: angles.sin()?,
        })
    }

    /// `x`: `[patches, heads, head]`.
    fn turned(&self, x: &Tensor) -> Result<Tensor> {
        let (patches, heads, head) = x.dims3()?;
        // [patches, heads, column or row, first or second quarter, quarter]
        let x = x.reshape((patches, heads, 2, 2, head / 4))?;
        let (a, b) = (
            x.narrow(3, 0, 1)?.squeeze(3)?,
            x.narrow(3, 1, 1)?.squeeze(3)?,
        );
        let (cos, sin) = (self.cos.unsqueeze(1)?, self.sin.unsqueeze(1)?);
        let first = (a.broadcast_mul(&cos)? - b.broadcast_mul(&sin)?)?;
        let second = (a.broadcast_mul(&sin)? + b.broadcast_mul(&cos)?)?;
        Tensor::stack(&[first, second], 3)?.reshape((patches, heads, head))
    }
}

impl Block {
    /// `x`: `[patches, hidden]`.
    fn forward(&self, x: &Tensor, turns: &Turns, heads: usize, eps: f64) -> Result<Tensor> {
        let (patches, hidden) = x.dims2()?;
        let head = hidden / heads;
        let split = |t: Tensor| t.reshape((patches, heads, head));
        // [patches, heads, head] → [1, heads, patches, head]
        let by_head = |t: Tensor| t.transpose(0, 1)?.contiguous()?.unsqueeze(0);

        let h = rms(x, Some(&self.before_attention), eps)?;
        let q = turns.turned(&rms(&split(self.q.forward(&h)?)?, Some(&self.q_norm), eps)?)?;
        let k = turns.turned(&rms(&split(self.k.forward(&h)?)?, Some(&self.k_norm), eps)?)?;
        let v = rms(&split(self.v.forward(&h)?)?, None, eps)?;
        // The norms took the place of the usual 1/√head.
        let attended = attend(&by_head(q)?, &by_head(k)?, &by_head(v)?, 1.0)?
            .squeeze(0)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((patches, hidden))?;
        let x = (x + rms(
            &self.out.forward(&attended)?,
            Some(&self.after_attention),
            eps,
        )?)?;

        let h = rms(&x, Some(&self.before_ff), eps)?;
        let h = (gelu(&self.gate.forward(&h)?)? * self.up.forward(&h)?)?;
        x + rms(&self.down.forward(&h)?, Some(&self.after_ff), eps)?
    }
}

impl Transformer {
    /// The patches' rows → the picture's rows, before the projection.
    fn forward(
        &self,
        mut x: Tensor,
        grid: &Grid,
        eps: f64,
        moved: LayersRead<'_>,
    ) -> Result<Tensor> {
        let hidden = x.dim(1)?;
        let turns = Turns::of(grid, hidden / self.heads, x.device())?;
        for (i, block) in self.blocks.iter().enumerate() {
            x = block.forward(&x, &turns, self.heads, eps)?;
            if !moved(i as u32 + 1, self.blocks.len() as u32) {
                candle_core::bail!("{}", super::vision::NOT_WANTED)
            }
        }
        let (down, across) = (grid.rows / self.pool, grid.columns / self.pool);
        let x = x
            .reshape((down, self.pool, across, self.pool, hidden))?
            .mean(3)?
            .mean(1)?
            .reshape((down * across, hidden))?;
        let x = (x * (hidden as f64).sqrt())?;
        match &self.standard {
            Some((bias, scale)) => x.broadcast_sub(bias)?.broadcast_mul(scale),
            None => Ok(x),
        }
    }
}

impl Gemma4Reader {
    /// Pixels one row of the prompt stands for, along a side.
    fn side(&self) -> u32 {
        let pool = match &self.looks {
            Looks::Transformer(t) => t.pool,
            Looks::Embedder(_) => 1,
        };
        (self.patch * pool) as u32
    }

    /// The language model's width.
    pub fn width(&self) -> usize {
        self.projection.weight.dims()[0]
    }

    /// Blocks a picture goes through.
    pub fn depth(&self) -> usize {
        match &self.looks {
            Looks::Transformer(t) => t.blocks.len(),
            Looks::Embedder(_) => 0,
        }
    }

    /// One picture's rows, `[rows, width]`, in f32 on the reader's device.
    pub(crate) fn read(&self, picture: &image::RgbImage, moved: LayersRead<'_>) -> Result<Tensor> {
        let (across, down) = size_read_at(picture.width(), picture.height(), self.side());
        // Pillow's bicubic, as for LLaVA (`vision::Resample::Bicubic`).
        let picture = image::imageops::resize(
            picture,
            across,
            down,
            image::imageops::FilterType::CatmullRom,
        );
        let grid = Grid {
            columns: across as usize / self.patch,
            rows: down as usize / self.patch,
        };
        let device = self.patch_embed.device();
        let patches = self.patches(&picture, &grid);
        let patches = Tensor::from_vec(patches, ((), 3 * self.patch * self.patch), device)?;
        let embed = |x: &Tensor| {
            vision_rows::product(&x.to_dtype(self.patch_embed.dtype())?, &self.patch_embed)?
                .to_dtype(DType::F32)
        };
        let looked = match &self.looks {
            Looks::Transformer(t) => {
                let x = self.placed(embed(&patches)?, &grid)?;
                t.forward(x, &grid, self.eps, moved)?
            }
            Looks::Embedder(e) => {
                let x = embed(&layer_norm(&e.patch_norm, &patches)?)?.broadcast_add(&e.bias)?;
                let x = self.placed(layer_norm(&e.embedded_norm, &x)?, &grid)?;
                layer_norm(&e.placed_norm, &x)?
            }
        };
        self.projection.forward(&rms(&looked, None, self.eps)?)
    }

    /// Each patch's values, by colour, then line, then pixel: `[patches, 3 · patch²]`. The transformer reads colours
    /// from -1 to 1, the embedder from 0 to 1.
    fn patches(&self, picture: &image::RgbImage, grid: &Grid) -> Vec<f32> {
        let p = self.patch;
        let (by, less) = match self.looks {
            Looks::Transformer(_) => (2.0 / 255.0, 1.0),
            Looks::Embedder(_) => (1.0 / 255.0, 0.0),
        };
        let line = grid.columns * p * 3;
        let pixels = picture.as_raw();
        let mut out = Vec::with_capacity(grid.rows * grid.columns * 3 * p * p);
        for row in 0..grid.rows {
            for column in 0..grid.columns {
                for colour in 0..3 {
                    for y in 0..p {
                        let from = (row * p + y) * line + column * p * 3 + colour;
                        let pixels = pixels[from..].iter().step_by(3).take(p);
                        out.extend(pixels.map(|v| f32::from(*v) * by - less));
                    }
                }
            }
        }
        out
    }

    /// Each patch's row with its column's and its row's learned place added.
    fn placed(&self, x: Tensor, grid: &Grid) -> Result<Tensor> {
        let (columns, rows) = grid.places();
        let of = |which: usize, at: Vec<u32>| {
            let at = Tensor::new(at, x.device())?;
            self.places.get(which)?.index_select(&at, 0)
        };
        (&x + of(0, columns)?)? + of(1, rows)?
    }
}

/// What a reader is built from: the file's tensors and its settings.
pub(crate) struct Parts<'a> {
    pub hidden: usize,
    pub heads: usize,
    pub blocks: usize,
    pub patch: usize,
    /// `clip.vision.projector.scale_factor`; 3 in every Gemma 4 met so far, which name none.
    pub pool: Option<usize>,
    pub eps: f64,
    /// A tensor of the file at f32 (`true`) or in the dtype the products run in.
    pub tensor:
        &'a mut dyn FnMut(&str, bool) -> std::result::Result<Tensor, crate::error::SwarmError>,
    pub has: &'a dyn Fn(&str) -> bool,
}

impl Parts<'_> {
    fn norm(&mut self, name: &str) -> std::result::Result<Tensor, crate::error::SwarmError> {
        (self.tensor)(name, true)
    }

    fn with_bias(
        &mut self,
        name: &str,
    ) -> std::result::Result<(Tensor, Tensor), crate::error::SwarmError> {
        Ok((
            (self.tensor)(&format!("{name}.weight"), true)?,
            (self.tensor)(&format!("{name}.bias"), true)?,
        ))
    }

    fn linear(&mut self, name: &str) -> std::result::Result<HeldLinear, crate::error::SwarmError> {
        let weight = (self.tensor)(&format!("{name}.weight"), false)?;
        let mut limit = |end: &str| -> std::result::Result<Option<f32>, crate::error::SwarmError> {
            let name = format!("{name}.{end}");
            if !(self.has)(&name) {
                return Ok(None);
            }
            (self.tensor)(&name, true)?
                .flatten_all()
                .and_then(|t| t.get(0)?.to_scalar())
                .map(Some)
                .map_err(|e| crate::error::SwarmError::Inference(format!("{name}: {e}")))
        };
        let limits = [
            limit("input_min")?,
            limit("input_max")?,
            limit("output_min")?,
            limit("output_max")?,
        ];
        let held = limits.iter().any(Option::is_some).then(|| Held {
            input: (limits[0].unwrap_or(f32::MIN), limits[1].unwrap_or(f32::MAX)),
            output: (limits[2].unwrap_or(f32::MIN), limits[3].unwrap_or(f32::MAX)),
        });
        Ok(HeldLinear { weight, held })
    }
}

impl Gemma4Reader {
    /// The reader a file holds; `unified`: the 12B's kind.
    pub(crate) fn load(
        mut parts: Parts<'_>,
        unified: bool,
    ) -> std::result::Result<Self, crate::error::SwarmError> {
        let unusable = |why: String| {
            crate::error::SwarmError::Validation(format!(
                "This Gemma 4 model's image reader cannot be used: {why}"
            ))
        };
        let as_error = |e: candle_core::Error| {
            crate::error::SwarmError::Inference(format!("image reader: {e}"))
        };
        let pool = parts.pool.unwrap_or(3);
        // The 12B's reader takes a whole row's square as its patch.
        let patch = parts.patch * if unified { pool } else { 1 };
        if patch == 0 || pool == 0 {
            return Err(unusable(format!("patches of {} by {pool}", parts.patch)));
        }
        let patch_embed = (parts.tensor)("v.patch_embd.weight", false)?;
        let hidden = parts.hidden;
        if patch_embed.elem_count() != hidden * 3 * patch * patch {
            return Err(unusable(format!(
                "its patches are {:?}, not {hidden} values of {patch} x {patch} pixels",
                patch_embed.dims()
            )));
        }
        let patch_embed = patch_embed
            .reshape((hidden, 3 * patch * patch))
            .map_err(as_error)?;
        let places = parts.norm("v.position_embd.weight")?;
        // One picture side by side may take every row it is allowed, in one line.
        let longest = MOST_ROWS as usize * if unified { 1 } else { pool };
        match places.dims() {
            [2, places, width] if *width == hidden && *places >= longest => {}
            other => return Err(unusable(format!("it has places for {other:?}"))),
        }
        let looks = if unified {
            Looks::Embedder(Embedder {
                patch_norm: parts.with_bias("v.patch_norm.1")?,
                bias: parts.norm("v.patch_embd.bias")?,
                embedded_norm: parts.with_bias("v.patch_norm.2")?,
                placed_norm: parts.with_bias("v.patch_norm.3")?,
            })
        } else {
            let heads = parts.heads;
            // Each head turns by column and by row, two halves of pairs.
            if heads == 0 || !hidden.is_multiple_of(heads) || !(hidden / heads).is_multiple_of(4) {
                return Err(unusable(format!("{heads} heads over {hidden} values")));
            }
            let blocks = (0..parts.blocks)
                .map(|i| {
                    let name = |part: &str| format!("v.blk.{i}.{part}");
                    let norm = |part: &str| format!("v.blk.{i}.{part}.weight");
                    Ok(Block {
                        before_attention: parts.norm(&norm("ln1"))?,
                        q: parts.linear(&name("attn_q"))?,
                        k: parts.linear(&name("attn_k"))?,
                        v: parts.linear(&name("attn_v"))?,
                        out: parts.linear(&name("attn_out"))?,
                        q_norm: parts.norm(&norm("attn_q_norm"))?,
                        k_norm: parts.norm(&norm("attn_k_norm"))?,
                        after_attention: parts.norm(&norm("attn_post_norm"))?,
                        before_ff: parts.norm(&norm("ln2"))?,
                        up: parts.linear(&name("ffn_up"))?,
                        gate: parts.linear(&name("ffn_gate"))?,
                        down: parts.linear(&name("ffn_down"))?,
                        after_ff: parts.norm(&norm("ffn_post_norm"))?,
                    })
                })
                .collect::<std::result::Result<Vec<_>, crate::error::SwarmError>>()?;
            let standard = if (parts.has)("v.std_bias") && (parts.has)("v.std_scale") {
                Some((parts.norm("v.std_bias")?, parts.norm("v.std_scale")?))
            } else {
                None
            };
            Looks::Transformer(Transformer {
                blocks,
                heads,
                pool,
                standard,
            })
        };
        let projection = parts.linear("mm.input_projection")?;
        if projection.weight.dims().get(1) != Some(&hidden) {
            return Err(unusable(format!(
                "its projection is {:?} from {hidden} values",
                projection.weight.dims()
            )));
        }
        Ok(Self {
            patch,
            patch_embed,
            places,
            looks,
            projection,
            eps: parts.eps,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sizes llama.cpp's `calc_size_preserved_ratio` gives at 48 pixels a row's side, worked by hand from its source.
    #[test]
    fn a_picture_keeps_its_shape_within_its_rows() {
        for ((w, h), read_at) in [
            // Between the two limits: the nearest whole row either way.
            ((640, 480), (624, 480)),
            ((480, 480), (480, 480)),
            // Too few rows (9 x 7): grown to at least 70.
            ((448, 336), (480, 384)),
            ((16, 16), (432, 432)),
            // Too many: shrunk to at most 280.
            ((4000, 3000), (912, 672)),
            ((1920, 1080), (1056, 576)),
        ] {
            assert_eq!(size_read_at(w, h, 48), read_at, "{w}x{h}");
        }
        // Strips: one row of them is still no more than a picture's most.
        for (w, h) in [
            (100_000, 10),
            (10, 100_000),
            (13_000, 60),
            (1, 1),
            (1, 9_000),
        ] {
            let (across, down) = size_read_at(w, h, 48);
            assert!(across % 48 == 0 && down % 48 == 0 && across > 0 && down > 0);
            assert!(
                (across / 48) * (down / 48) <= MOST_ROWS,
                "{w}x{h}: {across}x{down}"
            );
        }
    }

    /// A head's first half turns with the column and its second with the row, each in pairs a quarter of a head apart.
    #[test]
    fn a_patch_turns_by_its_column_and_its_row() {
        let grid = Grid {
            columns: 3,
            rows: 2,
        };
        assert_eq!(
            grid.places(),
            (vec![0, 1, 2, 0, 1, 2], vec![0, 0, 0, 1, 1, 1])
        );
        let turns = Turns::of(&grid, 8, &Device::Cpu).unwrap();
        // Patch 5: column 2, row 1; one head of 8 values.
        let x: Vec<f32> = (0..6 * 8).map(|v| (v % 8) as f32 + 1.0).collect();
        let x = Tensor::from_vec(x, (6, 1, 8), &Device::Cpu).unwrap();
        let turned: Vec<f32> = turns
            .turned(&x)
            .unwrap()
            .get(5)
            .unwrap()
            .get(0)
            .unwrap()
            .to_vec1()
            .unwrap();
        let by_hand = |a: f32, b: f32, angle: f32| {
            (
                a * angle.cos() - b * angle.sin(),
                a * angle.sin() + b * angle.cos(),
            )
        };
        // Speeds 1 and 100^(-1/2) = 0.1.
        let (a0, a2) = by_hand(1.0, 3.0, 2.0);
        let (a1, a3) = by_hand(2.0, 4.0, 0.2);
        let (b0, b2) = by_hand(5.0, 7.0, 1.0);
        let (b1, b3) = by_hand(6.0, 8.0, 0.1);
        for (i, want) in [a0, a1, a2, a3, b0, b1, b2, b3].into_iter().enumerate() {
            assert!(
                (turned[i] - want).abs() < 1e-5,
                "{i}: {} not {want}",
                turned[i]
            );
        }
    }
}
