//! SwarmLLM patch: weights stored turned (`prism.hadamard.*` in a GGUF header).
//!
//! A ternary upload of a dense model multiplies each weight by a rotation before it
//! rounds it to -1, 0 and 1: `W_f = W · D · H`, `D` a column's sign and `H` the
//! normalized Walsh-Hadamard matrix over runs of `block` columns. A product with the
//! weight turns its input the same way first, `W · x = W_f · (H · (D · x))`, and a row
//! read back as plain numbers (a token's) is turned back, `w = D · (H · w_f)`.
//!
//! The turn is the WEIGHT's, kept in its [`super::QTensor`]: every product and every
//! read of plain numbers goes through there, so no caller has to know of it. Only
//! [`super::QTensor::data`] hands out the stored bytes, and a tensor made of them
//! needs [`super::QTensor::turned_by`].
//!
//! Prior art: llama.cpp b11556, `llm_graph_context::build_hadamard_input`
//! (`src/llama-graph.cpp`) and `load_hparams_hadamard` (`src/llama-model.cpp`):
//! the same metadata and checks; it multiplies by the whole `block × block` matrix,
//! a fast transform here.
use super::gguf_file::Value;
#[cfg(feature = "cuda")]
use crate::Storage;
use crate::{DType, Device, Result, Tensor};
use std::collections::HashMap;
use std::sync::Arc;

/// Widest run of columns turned together. The uploads use 512, 1024 and 4096; a
/// card turns one in the shared memory of one block.
pub const WIDEST_BLOCK: usize = 8192;

/// How the value heads of an input are put in the order the weight was turned in:
/// `repeats` runs of `groups` heads `each` wide arrive, `groups` runs of `repeats` are
/// read (`prism.hadamard.gdn_v_grouped`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Heads {
    pub each: usize,
    pub groups: usize,
    pub repeats: usize,
}

impl Heads {
    /// Where value `i` of the order the weight reads stands in the input.
    #[inline(always)]
    fn of(&self, i: usize) -> usize {
        let (head, at) = (i / self.each, i % self.each);
        let (group, repeat) = (head / self.repeats, head % self.repeats);
        (repeat * self.groups + group) * self.each + at
    }
}

/// A weight's turn. Two are the same where they are one `Arc`, as a file's weights of
/// one width hold it ([`Turns`]).
pub struct Turn {
    /// A column's sign over the root of `block`: both multiplications at once.
    scaled: Vec<f32>,
    block: usize,
    heads: Option<Heads>,
    /// `scaled` on a card, for as long as a weight there holds it.
    #[cfg(feature = "cuda")]
    cards: std::sync::Mutex<Vec<std::sync::Weak<super::cuda::CardTurn>>>,
}

impl std::fmt::Debug for Turn {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "Turn[{} by {}, {:?}]", self.scaled.len(), self.block, self.heads)
    }
}

impl Turn {
    /// The turn of weights `signs.len()` wide, `block` columns at a time.
    pub fn new(signs: &[i8], block: usize, heads: Option<Heads>) -> Result<Self> {
        let width = signs.len();
        if !block.is_power_of_two() || !(2..=WIDEST_BLOCK).contains(&block) {
            crate::bail!("a weight turned {block} columns at a time is not read")
        }
        if width == 0 || !width.is_multiple_of(block) {
            crate::bail!("{width} columns are not whole runs of {block}")
        }
        if let Some(s) = signs.iter().find(|s| s.abs() != 1) {
            crate::bail!("a column's sign is {s}")
        }
        if let Some(Heads { each, groups, repeats }) = heads {
            let heads = groups.checked_mul(repeats).and_then(|n| n.checked_mul(each));
            if heads != Some(width) || width == 0 {
                crate::bail!("{groups} groups of {repeats} heads {each} wide are not {width} columns")
            }
        }
        let scale = 1.0 / (block as f32).sqrt();
        Ok(Self {
            scaled: signs.iter().map(|&s| f32::from(s) * scale).collect(),
            block,
            heads,
            #[cfg(feature = "cuda")]
            cards: Default::default(),
        })
    }

    pub fn width(&self) -> usize {
        self.scaled.len()
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn block(&self) -> usize {
        self.block
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn heads(&self) -> Option<Heads> {
        self.heads
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn scaled(&self) -> &[f32] {
        &self.scaled
    }

    /// One input row as the weight reads it.
    fn input(&self, x: &[f32], out: &mut [f32]) {
        match &self.heads {
            None => {
                for ((o, x), s) in out.iter_mut().zip(x).zip(&self.scaled) {
                    *o = x * s;
                }
            }
            Some(heads) => {
                for (i, (o, s)) in out.iter_mut().zip(&self.scaled).enumerate() {
                    *o = x[heads.of(i)] * s;
                }
            }
        }
        out.chunks_exact_mut(self.block).for_each(hadamard);
    }

    /// Input rows, each [`Self::width`] long, as the weight reads them.
    pub fn inputs(&self, xs: &[f32]) -> Result<Vec<f32>> {
        use rayon::prelude::*;
        let width = self.width();
        if !xs.len().is_multiple_of(width) {
            crate::bail!("{} input values for a turned weight {width} wide", xs.len())
        }
        let mut out = vec![0f32; xs.len()];
        // A decoded token's row costs less than handing it to another thread.
        if xs.len() <= 4 * width {
            out.chunks_exact_mut(width).zip(xs.chunks_exact(width)).for_each(|(o, x)| self.input(x, o));
        } else {
            out.par_chunks_exact_mut(width).zip(xs.par_chunks_exact(width)).for_each(|(o, x)| self.input(x, o));
        }
        Ok(out)
    }

    /// Rows of the stored weight turned back into the model's own, in place.
    pub fn back(&self, rows: &mut [f32]) -> Result<()> {
        use rayon::prelude::*;
        let width = self.width();
        if !rows.len().is_multiple_of(width) {
            crate::bail!("{} values of a turned weight {width} wide", rows.len())
        }
        rows.par_chunks_exact_mut(width).for_each(|row| {
            row.chunks_exact_mut(self.block).for_each(hadamard);
            for (w, s) in row.iter_mut().zip(&self.scaled) {
                *w *= s;
            }
            if let Some(heads) = &self.heads {
                let read = row.to_vec();
                for (i, w) in read.into_iter().enumerate() {
                    row[heads.of(i)] = w;
                }
            }
        });
        Ok(())
    }

    /// `xs` (`[.., width]`, f32 or f16) as this weight reads it, where it is.
    pub fn of(&self, xs: &Tensor) -> Result<Tensor> {
        self.apply(xs, false)
    }

    /// A weight read back as plain numbers (`[.., width]`) turned into the model's own.
    pub fn back_of(&self, rows: &Tensor) -> Result<Tensor> {
        self.apply(rows, true)
    }

    fn apply(&self, xs: &Tensor, back: bool) -> Result<Tensor> {
        if xs.dims().last() != Some(&self.width()) {
            crate::bail!("{:?} for a turned weight {} wide", xs.shape(), self.width())
        }
        let dtype = xs.dtype();
        let wide = xs.to_dtype(DType::F32)?.contiguous()?;
        let turned = match xs.device() {
            Device::Cpu => {
                let mut values = wide.flatten_all()?.to_vec1::<f32>()?;
                if back {
                    self.back(&mut values)?;
                } else {
                    values = self.inputs(&values)?;
                }
                Tensor::from_vec(values, xs.shape(), &Device::Cpu)?
            }
            #[cfg(feature = "cuda")]
            Device::Cuda(dev) => {
                let (storage, layout) = wide.storage_and_layout();
                let Storage::Cuda(storage) = &*storage else {
                    crate::bail!("a turned weight's input is off its card")
                };
                let card = self.on_card(dev)?;
                let turned = card.turn(storage, layout, back)?;
                let none = crate::op::BackpropOp::none();
                crate::tensor::from_storage(Storage::Cuda(turned), xs.shape().clone(), none, false)
            }
            other => crate::bail!("a turned weight is not read on {other:?}"),
        };
        turned.to_dtype(dtype)
    }

    /// The signs on `dev`, copied there once for all the weights that hold them. A
    /// weight keeps its own (`QTensor::turned_by`), so none is copied inside a
    /// recorded step, where a copy is played back from a freed address.
    #[cfg(feature = "cuda")]
    pub(crate) fn on_card(&self, dev: &crate::CudaDevice) -> Result<Arc<super::cuda::CardTurn>> {
        let mut cards = self.cards.lock().unwrap_or_else(|held| held.into_inner());
        cards.retain(|c| c.strong_count() > 0);
        if let Some(held) = cards.iter().filter_map(|c| c.upgrade()).find(|c| c.is_on(dev)) {
            return Ok(held);
        }
        let card = Arc::new(super::cuda::CardTurn::new(self, dev)?);
        cards.push(Arc::downgrade(&card));
        Ok(card)
    }
}

/// The Walsh-Hadamard transform of `xs` (a power of two of them) in place, in
/// Sylvester's order, not normalized: the bits of the card's `swarm_turn_rows`
/// (`candle-kernels/src/turn.cuh`). What a card's product reads (`swarm_turn_planar`) takes
/// the stages in another order and may differ in the last place.
fn hadamard(xs: &mut [f32]) {
    let n = xs.len();
    // The three stages inside eight values, which a loop over pairs does not vectorize.
    let mut half = 1;
    if n >= 8 {
        for x in xs.chunks_exact_mut(8) {
            let x: &mut [f32; 8] = x.try_into().unwrap();
            let a = [x[0] + x[1], x[0] - x[1], x[2] + x[3], x[2] - x[3], x[4] + x[5], x[4] - x[5], x[6] + x[7], x[6] - x[7]];
            let b = [a[0] + a[2], a[1] + a[3], a[0] - a[2], a[1] - a[3], a[4] + a[6], a[5] + a[7], a[4] - a[6], a[5] - a[7]];
            *x = [b[0] + b[4], b[1] + b[5], b[2] + b[6], b[3] + b[7], b[0] - b[4], b[1] - b[5], b[2] - b[6], b[3] - b[7]];
        }
        half = 8;
    }
    while half < n {
        for pair in xs.chunks_exact_mut(2 * half) {
            let (a, b) = pair.split_at_mut(half);
            for (a, b) in a.iter_mut().zip(b) {
                let (sum, less) = (*a + *b, *a - *b);
                (*a, *b) = (sum, less);
            }
        }
        half *= 2;
    }
}

/// How a tensor of a GGUF is stored.
#[derive(Debug, Clone, Default)]
pub enum Stored {
    /// As it is, what every tensor of most files is.
    #[default]
    Plain,
    /// Turned: a [`super::QTensor`] read from it holds the turn.
    Turned(Arc<Turn>),
    /// Turned in a way this build does not read: reading it is an error that says so.
    Unreadable(Arc<str>),
}

/// The metadata's keys, all under this.
const KEYS: &str = "prism.hadamard.";

/// The turned tensors a header names, and the turn of each width.
#[derive(Debug)]
pub struct Turns {
    signs: HashMap<usize, Vec<i8>>,
    block: usize,
    names: std::collections::HashSet<String>,
    /// The heads of a linear-attention layer's output weight, where they were put in
    /// another order.
    groups: Option<(usize, usize)>,
    /// By the weights' width, and whether their heads are in another order.
    made: HashMap<(usize, bool), Arc<Turn>>,
    /// The widths of all of them together ([`MOST_COLUMNS`]).
    columns: usize,
}

/// The weights every reader of which multiplies by it through a [`super::QMatMul`],
/// as llama.cpp's `is_foldable_weight` lists them; a family's experts are not among
/// them here.
const TURNED_WEIGHTS: [&str; 9] =
    ["attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down"];
const LINEAR_ATTENTION_OUTPUT: &str = "ssm_out";

/// Does a header speak of turned weights at all, whether or not this build reads them
/// ([`Turns::read`])?
pub fn is_said_in(metadata: &HashMap<String, Value>) -> bool {
    metadata.keys().any(|k| k.starts_with(KEYS))
}

impl Turns {
    /// What `metadata` says of turned weights: `None` where it says nothing, an error
    /// that names what this build does not read.
    pub fn read(metadata: &HashMap<String, Value>) -> Result<Option<Self>> {
        let of = |key: &str| metadata.get(&format!("{KEYS}{key}"));
        let Some(version) = of("version") else {
            // Any other key of it without a version would be read as plain weights.
            return match metadata.keys().find(|k| k.starts_with(KEYS)) {
                Some(key) => crate::bail!("turned weights without a version ({key})"),
                None => Ok(None),
            };
        };
        let number = |key: &str, v: &Value| match v {
            Value::U32(v) => Ok(*v as usize),
            Value::I32(v) if *v >= 0 => Ok(*v as usize),
            Value::U64(v) => Ok(*v as usize),
            _ => crate::bail!("{KEYS}{key} is {v:?}"),
        };
        let flag = |key: &str| match of(key) {
            None => Ok(false),
            Some(Value::Bool(v)) => Ok(*v),
            Some(v) => crate::bail!("{KEYS}{key} is {v:?}"),
        };
        let text = |key: &str, wanted: &[&str]| match of(key) {
            Some(Value::String(v)) if wanted.contains(&v.as_str()) => Ok(v.clone()),
            v => crate::bail!("{KEYS}{key} is {v:?}, not {wanted:?}"),
        };
        let names = |key: &str| match of(key) {
            None => Ok(Vec::new()),
            Some(Value::Array(vs)) => vs.iter().map(|v| v.to_string().cloned()).collect::<Result<Vec<_>>>(),
            Some(v) => crate::bail!("{KEYS}{key} is {:?}", v.value_type()),
        };
        let version = number("version", version)?;
        let tied = flag("tied_output")?;
        if !matches!((version, tied), (1, false) | (2, true)) {
            crate::bail!("turned weights of version {version} (tied output: {tied})")
        }
        text("transform", &["normalized-sylvester-walsh-hadamard"])?;
        text("axis", &["input-last-dimension"])?;
        let signed = text("sign_mode", &["explicit", "identity"])? == "explicit";
        let Some(block) = of("block_size") else { crate::bail!("{KEYS}block_size is missing") };
        let block = number("block_size", block)?;
        if !block.is_power_of_two() || !(2..=WIDEST_BLOCK).contains(&block) {
            crate::bail!("a weight turned {block} columns at a time is not read")
        }

        let mut signs = HashMap::new();
        if signed {
            let whole = |v: &Value| match v {
                Value::I32(v) => Ok(*v as i64),
                Value::U32(v) => Ok(*v as i64),
                Value::I8(v) => Ok(*v as i64),
                v => crate::bail!("a sign or a width is {v:?}"),
            };
            let (Some(Value::Array(widths)), Some(Value::Array(values))) = (of("sign_widths"), of("sign_values")) else {
                crate::bail!("the signs of turned weights are missing")
            };
            let mut left = &values[..];
            for width in widths {
                let width = whole(width)?;
                if width <= 0 || width as usize % block != 0 || width as usize > left.len() {
                    crate::bail!("signs for weights {width} wide, {} left", left.len())
                }
                let (these, rest) = left.split_at(width as usize);
                left = rest;
                let these = these
                    .iter()
                    .map(|v| match whole(v)? {
                        v @ (1 | -1) => Ok(v as i8),
                        v => crate::bail!("a column's sign is {v}"),
                    })
                    .collect::<Result<Vec<i8>>>()?;
                if signs.insert(width as usize, these).is_some() {
                    crate::bail!("two sets of signs for weights {width} wide")
                }
            }
            if signs.is_empty() || !left.is_empty() {
                crate::bail!("{} sets of signs, {} signs of none", signs.len(), left.len())
            }
        }

        let arch = match metadata.get("general.architecture") {
            Some(Value::String(a)) => a.as_str(),
            _ => "",
        };
        let groups = if flag("gdn_v_grouped")? {
            let of = |key: &str| match metadata.get(&format!("{arch}.{key}")) {
                Some(v) => number(key, v),
                None => crate::bail!("{arch}.{key} is missing"),
            };
            let (values, keys) = (of("ssm.time_step_rank")?, of("ssm.group_count")?);
            if keys == 0 || values == 0 || values % keys != 0 {
                crate::bail!("{values} value heads in {keys} groups")
            }
            Some((values, keys))
        } else {
            None
        };

        let turned = names("weight_names")?;
        if turned.is_empty() {
            crate::bail!("no turned weight is named")
        }
        for name in &turned {
            let mut parts = name.split('.');
            let layer = parts.next() == Some("blk")
                && parts.next().is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
                && parts.next().is_some_and(|w| TURNED_WEIGHTS.contains(&w) || w == LINEAR_ATTENTION_OUTPUT)
                && parts.next() == Some("weight")
                && parts.next().is_none();
            if !layer && name != "output.weight" {
                crate::bail!("{name} is turned")
            }
        }
        let back = names("inverse_weight_names")?;
        if let Some(name) = back.iter().find(|n| *n != TOKEN_TABLE) {
            crate::bail!("{name} is turned and read by its rows")
        }
        if tied && back.is_empty() {
            crate::bail!("an output tied to a token table that is not turned")
        }
        let names = turned.into_iter().chain(back).collect();
        Ok(Some(Self { signs, block, names, groups, made: Default::default(), columns: 0 }))
    }

    /// How tensor `name`, of `shape`, is stored.
    pub fn stored(&mut self, name: &str, shape: &crate::Shape) -> Result<Stored> {
        if !self.names.contains(name) {
            return Ok(Stored::Plain);
        }
        let &[_, width] = shape.dims() else { crate::bail!("{name} is turned and {shape:?}") };
        let groups = self.groups.filter(|_| name.split('.').nth(2) == Some(LINEAR_ATTENTION_OUTPUT));
        if let Some(turn) = self.made.get(&(width, groups.is_some())) {
            return Ok(Stored::Turned(turn.clone()));
        }
        let columns = self.columns.saturating_add(width);
        if columns > MOST_COLUMNS {
            crate::bail!("{name} is turned and {width} wide, more columns than are read of one file")
        }
        let heads = groups.map(|(values, keys)| Heads { each: width / values, groups: keys, repeats: values / keys });
        let plain;
        let signs = match self.signs.get(&width) {
            Some(signs) => signs,
            None if self.signs.is_empty() => {
                plain = vec![1i8; width];
                &plain
            }
            None => crate::bail!("{name} is turned and {width} wide, which has no signs"),
        };
        let turn = Arc::new(Turn::new(signs, self.block, heads)?);
        self.made.insert((width, groups.is_some()), turn.clone());
        self.columns = columns;
        Ok(Stored::Turned(turn))
    }
}

const TOKEN_TABLE: &str = "token_embd.weight";

/// The most columns one file's turns have together, a float each and kept as long as the
/// header is. A model's are some tens of thousands, its layers sharing a few widths; a header
/// that named a width of its own for each of thousands of tensors had gigabytes made for it.
const MOST_COLUMNS: usize = 1 << 20;
