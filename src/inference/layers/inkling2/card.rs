//! Inkling 2's glue on a card, a launch each (`kernels/inkling.cu`, which says
//! why and holds the arithmetic): the streams' mix, a message folded in, the
//! short convolutions with the window they leave, the heads brought to size,
//! and the attention of a step of few rows.
//!
//! A prompt's attention keeps its matrix products, where its work is, and has
//! what lies between them in one launch. What candle's ops compose stays as the
//! other arm of an A/B (`SWARMLLM_INKLING_KERNELS=0`).

use candle_core::cuda_backend::cudarc::driver::{
    DevicePtr, DeviceRepr, LaunchConfig, PushKernelArg,
};
use candle_core::cuda_backend::WrapErr;
use candle_core::{DType, Device, Result, Storage, Tensor};

use super::Taps;

pub(crate) const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/inkling.ptx"));

/// The kernels' `MOST_STREAMS`, `MOST_ASKS`, `MOST_WIDE`.
const MOST_STREAMS: usize = 16;
const MOST_ASKS: usize = 4;
const MOST_WIDE: usize = 256;

/// The rows a step's attention may have for the kernel that makes all of it, a
/// block a row and head: a written word and a check of guesses.
const FEW_ROWS: usize = 8;

/// The most bytes a prompt's table of scores takes, a float a row, head and key:
/// 512 rows of 24 heads over 8,192 keys would be 400 MB of a card that has none
/// to spare. Cut by rows past it, as a test's longer prompts are.
const MOST_SCORES: usize = if cfg!(test) { 64 << 10 } else { 64 << 20 };

/// Is the glue behind `t` these kernels' work?
pub(super) fn takes(t: &Tensor) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    t.device().is_cuda()
        && !super::composed_only()
        && *ON.get_or_init(|| std::env::var("SWARMLLM_INKLING_KERNELS").as_deref() != Ok("0"))
}

/// The kernels' `Streams`: an address a residual stream.
#[repr(C)]
#[derive(Clone, Copy)]
struct Streams([u64; MOST_STREAMS]);

// SAFETY: plain addresses, laid out as the kernel's struct of the same length.
unsafe impl DeviceRepr for Streams {}

/// Where `t`'s values start on its card. The address outlives the call because
/// `t` does: every launch below borrows its operands until it is queued, and a
/// buffer freed after that is freed on the same stream, behind the launch.
fn start(t: &Tensor, dtype: DType) -> Result<u64> {
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(on_card) = &*storage else {
        candle_core::bail!("an Inkling kernel's operand is not on the card")
    };
    let stream = on_card.device.cuda_stream();
    let first = match dtype {
        DType::F32 => on_card.as_cuda_slice::<f32>()?.device_ptr(&stream).0,
        DType::F16 => on_card.as_cuda_slice::<half::f16>()?.device_ptr(&stream).0,
        other => candle_core::bail!("an Inkling kernel reads no {other:?}"),
    };
    Ok(first + (layout.start_offset() * dtype.size_in_bytes()) as u64)
}

/// [`start`] of `count` f32 values in a row.
fn values(t: &Tensor, count: usize) -> Result<u64> {
    if !t.is_contiguous() || t.elem_count() != count {
        candle_core::bail!(
            "an Inkling kernel's operand {:?} is not {count} values in a row",
            t.dims()
        )
    }
    start(t, DType::F32)
}

/// A tensor some launch writes whole.
fn made<S: Into<candle_core::Shape>>(shape: S, beside: &Tensor) -> Result<Tensor> {
    // SAFETY: every caller hands it to a kernel that assigns each value before
    // anything reads one.
    unsafe { Tensor::empty(shape, DType::F32, beside.device()) }
}

/// Launches kernel `$name` over `$grid` blocks of `$block` threads. Its
/// operands are addresses, whose lengths the caller has checked, and `i32` and
/// `f32` figures in the kernel's own order.
macro_rules! launch {
    (@arg $builder:ident, $($arg:expr),+) => {
        $( let arg = $arg; $builder.arg(&arg); )+
    };
    ($on:expr, $name:literal, $grid:expr, $block:literal, $($arg:expr),+ $(,)?) => {{
        let Device::Cuda(device) = $on.device() else {
            candle_core::bail!("an Inkling kernel off the card")
        };
        let kernel = device.get_or_load_custom_func($name, "swarmllm_inkling", PTX)?;
        let (across, down): (usize, usize) = $grid;
        let shape = LaunchConfig {
            grid_dim: (across as u32, down as u32, 1),
            block_dim: ($block, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = kernel.builder();
        launch!(@arg builder, $($arg),+);
        // SAFETY: ffi. Every operand's length is checked against the figures
        // the kernel is handed (`values`, and `attend` for the cache), each is
        // on the device's one stream, and what a kernel writes is a buffer of
        // its own, no operand's.
        unsafe { builder.launch(shape) }.w()?;
    }};
}

/// [`super::mix`].
pub(super) fn mix(ended: &[Tensor], now: &Tensor, asks: &Tensor) -> Result<Option<Vec<Tensor>>> {
    let (questions, width) = asks.dims2()?;
    let (_, rows, _) = now.dims3()?;
    let count = ended.len() + 1;
    if count > MOST_STREAMS || questions > MOST_ASKS {
        return Ok(None);
    }
    let mut streams = Streams([0; MOST_STREAMS]);
    for (at, stream) in streams.0.iter_mut().zip(ended.iter().chain([now])) {
        *at = values(stream, rows * width)?;
    }
    let out = made((questions, rows, width), now)?;
    launch!(
        now,
        "ink_mix_f32",
        (rows, 1),
        256,
        streams,
        values(asks, questions * width)?,
        values(&out, questions * rows * width)?,
        count as i32,
        questions as i32,
        rows as i32,
        width as i32,
        super::STREAM_EPS,
    );
    (0..questions)
        .map(|q| out.narrow(0, q, 1))
        .collect::<Result<_>>()
        .map(Some)
}

/// `now` and `message` `[1, rows, width]` side by side, each row of each
/// brought to one size.
pub(super) fn pair(now: &Tensor, message: &Tensor) -> Result<Tensor> {
    let (_, rows, width) = now.dims3()?;
    let out = made((1, rows, 2 * width), now)?;
    launch!(
        now,
        "ink_pair_f32",
        (2, rows),
        256,
        values(now, rows * width)?,
        values(message, rows * width)?,
        values(&out, 2 * rows * width)?,
        width as i32,
        super::STREAM_EPS,
    );
    Ok(out)
}

/// `now − tanh(forget) · now + tanh(gain) · message`.
pub(super) fn fold(
    now: &Tensor,
    message: &Tensor,
    forget: &Tensor,
    gain: &Tensor,
) -> Result<Tensor> {
    let all = now.elem_count();
    let out = made(now.shape(), now)?;
    launch!(
        now,
        "ink_fold_f32",
        (all.div_ceil(256), 1),
        256,
        values(now, all)?,
        values(message, all)?,
        values(forget, all)?,
        values(gain, all)?,
        values(&out, all)?,
        all as i32,
    );
    Ok(out)
}

/// What a run's convolutions leave behind, each its own channels of it.
pub(super) struct Left {
    /// `[1, channels, taps − 1]`: the window after the step.
    pub(super) window: Tensor,
    /// `[1, rows, channels]`: what they read, for a step a rewind may go into.
    pub(super) inputs: Option<Tensor>,
}

impl Left {
    pub(super) fn after(window: &Tensor, rows: usize, keeps_rows: bool) -> Result<Self> {
        let channels = window.dim(1)?;
        Ok(Self {
            window: made(window.shape(), window)?,
            inputs: keeps_rows
                .then(|| made((1, rows, channels), window))
                .transpose()?,
        })
    }
}

/// [`super::convolve`] over the channels of `window` from `first` on, with what
/// it leaves for the step after.
pub(super) fn convolve(
    x: &Tensor,
    (window, first): (&Tensor, usize),
    taps: &Taps,
    by_row: Option<&Tensor>,
    left: &Left,
) -> Result<Tensor> {
    let (_, rows, channels) = x.dims3()?;
    let (_, all, kept) = window.dims3()?;
    let lags = kept + 1;
    if first + channels > all {
        candle_core::bail!("a convolution past the window's {all} channels")
    }
    let heads = by_row.map(|t| t.dim(2)).transpose()?.map(|own| own / lags);
    let sources = if by_row.is_some() { 2 * lags } else { lags };
    let out = made(x.shape(), x)?;
    launch!(
        x,
        "ink_convolve_f32",
        (channels.div_ceil(128), rows),
        128,
        values(x, rows * channels)?,
        values(window, all * kept)?,
        values(&taps.device, lags * channels)?,
        match (by_row, heads) {
            (Some(own), Some(heads)) => values(own, rows * heads * lags)?,
            _ => 0u64,
        },
        values(&out, rows * channels)?,
        values(&left.window, all * kept)?,
        match &left.inputs {
            Some(inputs) => values(inputs, rows * all)?,
            None => 0u64,
        },
        rows as i32,
        channels as i32,
        first as i32,
        all as i32,
        kept as i32,
        heads.map_or(channels, |heads| channels / heads) as i32,
        1.0 / ((sources + 1) as f32).sqrt(),
    );
    Ok(out)
}

/// What a row's place in the conversation multiplies its heads by: position,
/// floor and strength (`Figures::log_floor`).
pub(super) type Sharper = (usize, f32, f32);

/// How [`heads`] brings one to size.
pub(super) enum Size<'a> {
    /// [`super::clip`]: `most` long, after the weight, then sharpened.
    Clipped(f32, Option<&'a Tensor>, Option<Sharper>),
    /// [`super::unit_rms`], with this epsilon.
    Unit(f32),
}

/// Every head of `x` `[1, rows, heads · width]` brought to size: in that order,
/// or `[1, heads, rows, width]` as a cache keeps them.
pub(super) fn heads(x: &Tensor, width: usize, size: Size<'_>, heads_first: bool) -> Result<Tensor> {
    let (_, rows, all) = x.dims3()?;
    let heads = all / width;
    let out = if heads_first {
        made((1, heads, rows, width), x)?
    } else {
        made((1, rows, all), x)?
    };
    let (most, eps, weight, sharper) = match size {
        Size::Clipped(most, weight, sharper) => (most, 0f32, weight, sharper),
        Size::Unit(eps) => (0f32, eps, None, None),
    };
    let (position, floor, strength) = sharper.unwrap_or((0, 1.0, 0.0));
    launch!(
        x,
        "ink_heads_f32",
        (heads, rows),
        128,
        values(x, rows * all)?,
        match weight {
            Some(weight) => values(weight, all)?,
            None => 0u64,
        },
        values(&out, rows * all)?,
        rows as i32,
        heads as i32,
        width as i32,
        i32::from(heads_first),
        most,
        eps,
        position as i32,
        floor,
        strength,
    );
    Ok(out)
}

/// What [`attend`] reads beside the cache.
pub(super) struct Asked<'a> {
    /// `[1, rows, heads · head_dim]`, sized and sharpened.
    pub(super) q: &'a Tensor,
    /// `[1, rows, heads · relative]`, as `q`.
    pub(super) relative: &'a Tensor,
    /// `[1, rows, heads]`.
    pub(super) sinks: &'a Tensor,
    /// `[1, rows, heads · head_dim]`, before its sigmoid.
    pub(super) gate: &'a Tensor,
    /// `[reach + 1, relative]`, nearest first.
    pub(super) distances: &'a Tensor,
    pub(super) window: Option<usize>,
    pub(super) index_pos: usize,
}

/// `Weights::attend` and the gate behind it, over a half cache `[1, kv heads,
/// held, head_dim]`. `None` for a cache kept another way.
pub(super) fn attend(
    asked: &Asked<'_>,
    (k, v): (&Tensor, &Tensor),
    n_head: usize,
) -> Result<Option<Tensor>> {
    let half = |t: &Tensor| t.dtype() == DType::F16 && t.dims() == k.dims();
    let (_, rows, all) = asked.q.dims3()?;
    let (batch, kv_heads, held, d) = k.dims4()?;
    if batch != 1 || n_head * d != all || !n_head.is_multiple_of(kv_heads) || !half(k) || !half(v) {
        return Ok(None);
    }
    let Some(held_from) = (asked.index_pos + rows).checked_sub(held) else {
        candle_core::bail!("{held} keys held at position {}", asked.index_pos)
    };
    if let Some(y) = attend_few(asked, (k, v), n_head, held_from)? {
        return Ok(Some(y));
    }
    let a_row = n_head * held * std::mem::size_of::<f32>();
    let at_once = (MOST_SCORES / a_row).max(1);
    if rows <= at_once {
        return attend_many(asked, (k, v), n_head, held_from).map(Some);
    }
    let mut parts = Vec::with_capacity(rows.div_ceil(at_once));
    for from in (0..rows).step_by(at_once) {
        let part = |x: &Tensor| x.narrow(1, from, at_once.min(rows - from));
        let asked = Asked {
            q: &part(asked.q)?,
            relative: &part(asked.relative)?,
            sinks: &part(asked.sinks)?,
            gate: &part(asked.gate)?,
            index_pos: asked.index_pos + from,
            ..*asked
        };
        parts.push(attend_many(&asked, (k, v), n_head, held_from)?);
    }
    Tensor::cat(&parts, 1).map(Some)
}

/// Rows of a prompt: a kv head's queries, one of its heads after the other, in
/// one product with its keys and one with its values.
fn attend_many(
    asked: &Asked<'_>,
    (k, v): (&Tensor, &Tensor),
    n_head: usize,
    held_from: usize,
) -> Result<Tensor> {
    let (_, rows, all) = asked.q.dims3()?;
    let (_, kv_heads, held, d) = k.dims4()?;
    let (reach, relative) = asked.distances.dims2()?;
    let of_a_group = n_head / kv_heads * rows;
    let by_head = |x: &Tensor, width: usize| {
        x.reshape((rows, n_head, width))?
            .transpose(0, 1)?
            .contiguous()
    };
    let wide = |x: &Tensor| x.to_dtype(DType::F32)?.reshape((kv_heads, held, d));
    let q = by_head(asked.q, d)?.reshape((kv_heads, of_a_group, d))?;
    let scores = q.matmul(&wide(k)?.t()?)?;
    let near = by_head(asked.relative, relative)?
        .reshape((n_head * rows, relative))?
        .matmul(&asked.distances.t()?)?;
    // In place: this function's own, and read by nobody before.
    launch!(
        asked.q,
        "ink_share_f32",
        (n_head, rows),
        256,
        values(&scores, n_head * rows * held)?,
        values(&near, n_head * rows * reach)?,
        values(asked.sinks, rows * n_head)?,
        rows as i32,
        n_head as i32,
        held as i32,
        held_from as i32,
        asked.index_pos as i32,
        asked.window.map_or(0, |w| w as i32),
        (reach - 1) as i32,
        (1.0 / (d as f64).sqrt()) as f32,
    );
    let y = scores
        .matmul(&wide(v)?)?
        .reshape((n_head, rows, d))?
        .transpose(0, 1)?
        .contiguous()?
        .reshape((1, rows, all))?;
    super::gated(&y, asked.gate)
}

/// A step of few rows, a launch for all of it.
fn attend_few(
    asked: &Asked<'_>,
    (k, v): (&Tensor, &Tensor),
    n_head: usize,
    held_from: usize,
) -> Result<Option<Tensor>> {
    let (_, rows, all) = asked.q.dims3()?;
    let (_, kv_heads, held, d) = k.dims4()?;
    let laid = |t: &Tensor| {
        let strides = t.layout().stride();
        (strides[3] == 1 && strides[2] == d).then_some(strides[1] as i64)
    };
    let (Some(k_head), Some(v_head)) = (laid(k), laid(v)) else {
        return Ok(None);
    };
    if rows > FEW_ROWS || d > MOST_WIDE {
        return Ok(None);
    }
    let (reach, relative) = asked.distances.dims2()?;
    let scores = made((rows, n_head, held), asked.q)?;
    let out = made((1, rows, all), asked.q)?;
    launch!(
        asked.q,
        "ink_attend_f16",
        (n_head, rows),
        256,
        values(asked.q, rows * all)?,
        start(k, DType::F16)?,
        start(v, DType::F16)?,
        values(asked.relative, rows * n_head * relative)?,
        values(asked.distances, reach * relative)?,
        values(asked.sinks, rows * n_head)?,
        values(asked.gate, rows * all)?,
        values(&scores, rows * n_head * held)?,
        values(&out, rows * all)?,
        k_head,
        v_head,
        n_head as i32,
        (n_head / kv_heads) as i32,
        d as i32,
        relative as i32,
        held as i32,
        held_from as i32,
        asked.index_pos as i32,
        asked.window.map_or(0, |w| w as i32),
        // Its last row is the zero every farther key reads.
        (reach - 1) as i32,
        (1.0 / (d as f64).sqrt()) as f32,
    );
    Ok(Some(out))
}
