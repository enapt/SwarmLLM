//! A projection's output to the heads-first layout attention reads — bias
//! added and RoPE applied on the way — as ONE kernel on a card
//! (`kernels/fused_decode.cu`, `heads_first_f32`).
//!
//! `layers::LayerWeights::heads_first` is the one implementation; on a card it
//! asks [`on_the_card`] first and composes only when that declines. The
//! composition is `badd` (the bias), `ucopy` (`transpose(1, 2).contiguous()`)
//! and `rope` — three launches for Q, three for K and two for V, eight a layer
//! where this makes three (a V with no bias is only the copy, left to the
//! composition — see `fusable`), and a card's decode step and a drafter's level are
//! bound by their launch count (`docs/invariants/inference.md` § "A decode
//! token is bound by GPU submission COUNT, not bandwidth"). TensorRT-LLM's
//! `addFusedQKVBiasTranspose` is the same fusion; llama.cpp fuses the bias
//! into its vector kernel (decode only).
//!
//! Bit-identical to the composition, so the A/B switch
//! (`SWARMLLM_HEADS_FIRST=compose`) moves the launch count and nothing else.

use crate::inference::fast_math::RowView;
use candle_core::{DType, Device, Result, Tensor};

/// `SWARMLLM_HEADS_FIRST=compose` puts the composition back on the card, so
/// the fusion can be A/B'd inside ONE binary. Read once: this sits on every
/// attention layer's Q, K and V.
fn fused() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_HEADS_FIRST").as_deref() != Ok("compose"))
}

/// `SWARMLLM_HEADS_FIRST=divided` launches the first `heads_first_f32` back, the one that found
/// each element's row by dividing its index, so the grid-indexed one can be A/B'd inside one
/// binary. Bit-identical (the same expressions over the same elements); read once.
fn divided() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_HEADS_FIRST").as_deref() == Ok("divided"))
}

/// `SWARMLLM_HEADS_FIRST_NORM=compose` leaves a head norm (Qwen 3's and
/// Gemma 3's `attn_q_norm` / `attn_k_norm`) to the composition — candle's
/// `rmsnorm`, then this kernel or `rope` — so folding it in can be A/B'd inside
/// one binary. Read once.
fn norm_fused() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_HEADS_FIRST_NORM").as_deref() != Ok("compose"))
}

/// A per-head RMS norm an [`on_the_card`] call applies after the bias and
/// before the rotation: `weight` `[head_dim]` and the norm's epsilon, as
/// `residual_norm::RmsNorm` holds them.
pub(crate) struct HeadRmsNorm<'a> {
    pub(crate) weight: &'a Tensor,
    pub(crate) eps: f32,
}

/// The rotation an [`on_the_card`] call applies: `cos` / `sin` `[seq,
/// rope_dim / 2]` over the leading `rope_dim` channels of every head, the rest
/// copied. `contiguous_halves` is `ModelArch::use_rope_contiguous` (NEOX) —
/// false is interleaved pairs (NORM).
pub(crate) struct Rotation<'a> {
    pub(crate) cos: &'a Tensor,
    pub(crate) sin: &'a Tensor,
    pub(crate) rope_dim: usize,
    pub(crate) contiguous_halves: bool,
}

/// `lin` (`[b, seq, heads * head_dim]`, a projection's output — contiguous, or
/// its share of one product of projections joined at load, read in place as a
/// [`RowView`]) plus `bias` (`[heads * head_dim]`), each head normalised by
/// `norm`, rotated by `rotation`, as `[b, heads, seq, head_dim]` — in ONE
/// launch, contiguous, when `lin` is on a card and every precondition of the
/// kernel holds; `None` otherwise, and the caller composes.
pub(crate) fn on_the_card(
    lin: &Tensor,
    bias: Option<&Tensor>,
    norm: Option<HeadRmsNorm<'_>>,
    rotation: Option<Rotation<'_>>,
    heads: usize,
    head_dim: usize,
) -> Result<Option<Tensor>> {
    if !fusable(lin, bias, norm.as_ref(), rotation.as_ref(), heads, head_dim) {
        return Ok(None);
    }
    let op = HeadsFirst {
        heads,
        head_dim,
        rope_dim: rotation.as_ref().map_or(0, |r| r.rope_dim),
        interleaved: rotation.as_ref().is_some_and(|r| !r.contiguous_halves),
        bias: bias.cloned(),
        norm: norm.map(|n| (n.weight.clone(), n.eps)),
    };
    match rotation {
        Some(r) => lin.apply_op3_no_bwd(r.cos, r.sin, &op),
        None => lin.apply_op1_no_bwd(&op),
    }
    .map(Some)
}

/// Every precondition the kernel relies on, checked rather than assumed: an
/// f32 projection of whole heads in rows ([`RowView`]), a contiguous bias of one row of
/// heads, a norm weight of one head that the composition norms with ONE warp
/// (`residual_norm::norm_block`, the kernel's geometry for it), one cos/sin
/// row per position, an even rotary width no wider than the head, and indices
/// that fit the kernel's 32-bit counts.
fn fusable(
    lin: &Tensor,
    bias: Option<&Tensor>,
    norm: Option<&HeadRmsNorm<'_>>,
    rotation: Option<&Rotation<'_>>,
    heads: usize,
    head_dim: usize,
) -> bool {
    kernel_takes(lin, bias, norm, rotation, heads, head_dim, true)
}

/// [`fusable`]'s checks, `decline_a_copy` saying whether a contiguous
/// projection with nothing to add, norm or rotate is left to the composition
/// — as it is for attention, not for K written into the cache, where the
/// kernel's copy IS the cache write.
fn kernel_takes(
    lin: &Tensor,
    bias: Option<&Tensor>,
    norm: Option<&HeadRmsNorm<'_>>,
    rotation: Option<&Rotation<'_>>,
    heads: usize,
    head_dim: usize,
    decline_a_copy: bool,
) -> bool {
    if !matches!(lin.device(), Device::Cuda(_)) || !fused() {
        return false;
    }
    let Ok((b, seq, width)) = lin.dims3() else {
        return false;
    };
    let on_this_card = |t: &Tensor| {
        t.dtype() == DType::F32 && t.is_contiguous() && t.device().same_device(lin.device())
    };
    // With neither a bias nor a rotation there is nothing to fuse: the kernel
    // would be the copy alone, which the composition makes only where one is
    // needed — none for a decoded token, whose `transpose(1, 2)` of one
    // position is already contiguous. Fusing it ADDED a launch a layer to every
    // bias-free family's decode (TinyLlama: +3 heads-first −2 rope, 2026-10-23).
    // A view of a joined product is the exception: the composition copies it
    // twice (the reshape, then the transpose), the kernel once.
    if decline_a_copy
        && bias.is_none()
        && norm.is_none()
        && rotation.is_none()
        && lin.is_contiguous()
    {
        return false;
    }
    // The first kernel (`divided`) takes no norm: its A/B composes one.
    let norm_fits = norm.is_none_or(|n| {
        norm_fused()
            && !divided()
            && on_this_card(n.weight)
            && n.weight.dims() == [head_dim]
            && crate::inference::residual_norm::norm_block(head_dim) == 32
    });
    let lin_reads = lin.dtype() == DType::F32
        && RowView::of(lin.layout()).is_some_and(|v| v.width == width && v.rows == b * seq);
    let bias_fits = bias.is_none_or(|t| on_this_card(t) && t.dims() == [width]);
    let rotation_fits = rotation.is_none_or(|r| {
        let half = r.rope_dim / 2;
        r.rope_dim > 0
            && r.rope_dim.is_multiple_of(2)
            && r.rope_dim <= head_dim
            && on_this_card(r.cos)
            && on_this_card(r.sin)
            && r.cos.dims() == [seq, half]
            && r.sin.dims() == [seq, half]
    });
    seq > 0
        && width == heads * head_dim
        && lin_reads
        && bias_fits
        && norm_fits
        && rotation_fits
        && (b * seq)
            .checked_mul(width)
            .is_some_and(|n| n < u32::MAX as usize)
}

/// `SWARMLLM_KV_HEADS_FIRST=apart` makes K's heads-first and the cache write
/// separate launches again (and V's heads-first, where V has a bias), so
/// writing K and V straight into the half cache can be A/B'd inside one
/// binary. Read once.
fn into_the_cache() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_KV_HEADS_FIRST").as_deref() != Ok("apart"))
}

/// `SWARMLLM_Q_WITH_KV=apart` makes Q's heads-first its own launch again while
/// K and V still go into the cache in one, so making Q in that launch can be
/// A/B'd inside one binary. Read once.
fn queries_with_them() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_Q_WITH_KV").as_deref() != Ok("apart"))
}

/// One attention layer's Q as its projection made it, and how it is prepared —
/// what [`write_into_the_cache`] makes in the same launch as K and V (#366
/// (5)), as [`on_the_card`] would make it alone: `q` `[b, seq, heads * dim]`
/// rows, its bias and head norm; the rotation is K's (one position).
pub(crate) struct Queries<'a> {
    pub(crate) q: &'a Tensor,
    pub(crate) bias: Option<&'a Tensor>,
    pub(crate) norm: Option<HeadRmsNorm<'a>>,
    pub(crate) heads: usize,
}

impl Queries<'_> {
    /// Whether the launch writing `kv` into the cache makes these too: the
    /// kernel takes Q as [`on_the_card`] takes it, with K's rotation and head
    /// width, of K's batch and length, and the switch on. The caller has
    /// already asked [`KeysAndValues::go_into_the_cache_in_one_launch`].
    pub(crate) fn go_with(&self, kv: &KeysAndValues<'_>) -> bool {
        let (Ok((b, seq, _)), Ok((qb, qseq, _))) = (kv.k.dims3(), self.q.dims3()) else {
            return false;
        };
        queries_with_them()
            && (qb, qseq) == (b, seq)
            && self.q.device().same_device(kv.k.device())
            && kernel_takes(
                self.q,
                self.bias,
                self.norm.as_ref(),
                kv.rotation.as_ref(),
                self.heads,
                kv.k_dim,
                false,
            )
    }
}

/// One attention layer's K and V as its projections made them, and how K is
/// prepared — what [`write_into_the_cache`] puts straight into a half cache
/// (#366 (5)). `k` / `v` are `[b, seq, heads * k_dim | v_dim]` rows, as
/// [`on_the_card`] takes a projection.
pub(crate) struct KeysAndValues<'a> {
    pub(crate) k: &'a Tensor,
    pub(crate) k_bias: Option<&'a Tensor>,
    pub(crate) k_norm: Option<HeadRmsNorm<'a>>,
    pub(crate) rotation: Option<Rotation<'a>>,
    pub(crate) v: &'a Tensor,
    pub(crate) v_bias: Option<&'a Tensor>,
    pub(crate) heads: usize,
    pub(crate) k_dim: usize,
    pub(crate) v_dim: usize,
}

impl KeysAndValues<'_> {
    /// Whether ONE launch writes these into a half cache on the card: K as
    /// [`on_the_card`] takes it, V as rows of whole heads with a `[width]` bias
    /// or none, both of one batch and length, and the switch on.
    pub(crate) fn go_into_the_cache_in_one_launch(&self) -> bool {
        if !into_the_cache() || divided() || !crate::inference::split::pair_written_in_one_launch()
        {
            return false;
        }
        let (Ok((b, seq, _)), Ok((vb, vseq, v_width))) = (self.k.dims3(), self.v.dims3()) else {
            return false;
        };
        let on_this_card = |t: &Tensor| {
            t.dtype() == DType::F32 && t.is_contiguous() && t.device().same_device(self.k.device())
        };
        kernel_takes(
            self.k,
            self.k_bias,
            self.k_norm.as_ref(),
            self.rotation.as_ref(),
            self.heads,
            self.k_dim,
            false,
        ) && (vb, vseq) == (b, seq)
            && self.v.dtype() == DType::F32
            && self.v.device().same_device(self.k.device())
            && self.v_dim > 0
            && v_width == self.heads * self.v_dim
            && RowView::of(self.v.layout())
                .is_some_and(|view| view.width == v_width && view.rows == b * seq)
            && self
                .v_bias
                .is_none_or(|t| on_this_card(t) && t.dims() == [v_width])
            && (b * seq)
                .checked_mul(v_width)
                .is_some_and(|n| n < u32::MAX as usize)
    }

    /// The shapes K and V take in the cache, `[b, heads, seq, dim]`.
    pub(crate) fn as_the_cache_keeps_them(&self) -> Result<([usize; 4], [usize; 4])> {
        let (b, seq, _) = self.k.dims3()?;
        Ok((
            [b, self.heads, seq, self.k_dim],
            [b, self.heads, seq, self.v_dim],
        ))
    }
}

/// K and V written straight into their half caches — `k_cache` / `v_cache`
/// f16 `[b, heads, cap, dim]`, this forward's first position at `k_at` /
/// `v_at` — in ONE `heads_first_kv_f16` launch, bit-identical to
/// [`on_the_card`] for each and `kv_write::write_pair_into` after: where it
/// applies ([`KeysAndValues::go_into_the_cache_in_one_launch`]) it replaces K's
/// heads-first launch, V's where V has a bias, and the pair write — one or two
/// launches a layer on every decoded token (#366 (5)). Prior art: vLLM's
/// `reshape_and_cache` and TensorRT-LLM's `applyBiasRopeUpdateKVCache` write
/// K (rotated, biased) and V into the cache in one kernel; llama.cpp copies
/// the rotated K into the cache in a separate `cpy`.
///
/// With `queries` (asked [`Queries::go_with`]) the same launch makes Q too,
/// bit-identical to [`on_the_card`] for it, and answers it `[b, heads, seq,
/// dim]` — one launch a layer fewer (A/B `SWARMLLM_Q_WITH_KV=apart`).
pub(crate) fn write_into_the_cache(
    kv: &KeysAndValues<'_>,
    queries: Option<&Queries<'_>>,
    (k_cache, k_at): (&Tensor, usize),
    (v_cache, v_at): (&Tensor, usize),
) -> Result<Option<Tensor>> {
    let (b, seq, _) = kv.k.dims3()?;
    let q = queries.map(|q| QueriesOp {
        // A view of the product K (or V) is cut from is read under the lock
        // the pair op already holds: a second read lock on one storage from
        // one thread may deadlock behind a waiting writer.
        reads: if q.q.same_storage(kv.k) {
            QReads::K
        } else if q.q.same_storage(kv.v) {
            QReads::V
        } else {
            QReads::Own(q.q.clone())
        },
        layout: q.q.layout().clone(),
        bias: q.bias.cloned(),
        norm: q.norm.as_ref().map(|n| (n.weight.clone(), n.eps)),
        heads: q.heads,
        made: std::cell::RefCell::new(None),
    });
    let op = IntoTheCache {
        heads: kv.heads,
        k_dim: kv.k_dim,
        v_dim: kv.v_dim,
        rope_dim: kv.rotation.as_ref().map_or(0, |r| r.rope_dim),
        interleaved: kv.rotation.as_ref().is_some_and(|r| !r.contiguous_halves),
        k_bias: kv.k_bias.cloned(),
        v_bias: kv.v_bias.cloned(),
        norm: kv.k_norm.as_ref().map(|n| (n.weight.clone(), n.eps)),
        tables: kv.rotation.as_ref().map(|r| (r.cos.clone(), r.sin.clone())),
        k_at,
        v_at,
        q,
    };
    k_cache.inplace_pair(kv.k, v_cache, kv.v, &op)?;
    let Some(q) = op.q else {
        return Ok(None);
    };
    let Some(made) = q.made.into_inner() else {
        candle_core::bail!("into the cache: Q was asked for and not made");
    };
    Ok(Some(Tensor::from_storage(
        candle_core::Storage::Cuda(made),
        (b, q.heads, seq, kv.k_dim),
        candle_core::op::BackpropOp::none(),
        false,
    )))
}

/// Which storage Q is read from in [`write_into_the_cache`]'s launch.
enum QReads {
    /// K's — Q is a view of the joined product K is cut from.
    K,
    /// V's.
    V,
    /// Its own, read-locked for the launch.
    Own(Tensor),
}

/// Q as [`IntoTheCache`] makes it: where it is read and how, and the output
/// the launch made, handed back after the pair op returns.
struct QueriesOp {
    reads: QReads,
    layout: candle_core::Layout,
    bias: Option<Tensor>,
    norm: Option<(Tensor, f32)>,
    heads: usize,
    made: std::cell::RefCell<Option<candle_core::CudaStorage>>,
}

/// [`write_into_the_cache`]'s launch.
struct IntoTheCache {
    heads: usize,
    k_dim: usize,
    v_dim: usize,
    /// 0 = no rotation.
    rope_dim: usize,
    interleaved: bool,
    k_bias: Option<Tensor>,
    v_bias: Option<Tensor>,
    norm: Option<(Tensor, f32)>,
    tables: Option<(Tensor, Tensor)>,
    k_at: usize,
    v_at: usize,
    /// Q, where the launch makes it too.
    q: Option<QueriesOp>,
}

/// A tensor of exactly `len` contiguous f32 on the card, as a launch reads it.
fn card_f32<'a>(
    held: &'a (
        std::sync::RwLockReadGuard<'a, candle_core::Storage>,
        &'a candle_core::Layout,
    ),
    len: usize,
    what: &str,
) -> Result<candle_core::cuda_backend::cudarc::driver::CudaView<'a, f32>> {
    let candle_core::Storage::Cuda(c) = &*held.0 else {
        candle_core::bail!("into the cache: {what} is off the card");
    };
    let Some((o, e)) = held.1.contiguous_offsets() else {
        candle_core::bail!("into the cache: {what} must be contiguous");
    };
    if e - o != len {
        candle_core::bail!("into the cache: {what} holds {} values, not {len}", e - o);
    }
    Ok(c.as_cuda_slice::<f32>()?.slice(o..e))
}

/// Where a cache's buffer starts, and how many positions it has room for,
/// checked against the `[b, heads, ·, dim]` written into it from `at` for
/// `seq` positions.
fn cache_geometry(
    layout: &candle_core::Layout,
    (b, heads, dim): (usize, usize, usize),
    at: usize,
    seq: usize,
    what: &str,
) -> Result<(usize, usize)> {
    let Some((start, _)) = layout.contiguous_offsets() else {
        candle_core::bail!("into the cache: the {what} cache must be contiguous");
    };
    let &[cb, ch, cap, cd] = layout.dims() else {
        candle_core::bail!("into the cache: the {what} cache is not [b, heads, positions, dim]");
    };
    if (cb, ch, cd) != (b, heads, dim) || at.checked_add(seq).is_none_or(|end| end > cap) {
        candle_core::bail!(
            "into the cache: {seq} positions at {at} of a {what} cache {:?} for {b}x{heads}x{dim}",
            layout.dims()
        );
    }
    Ok((start, cap))
}

impl candle_core::InplacePair for IntoTheCache {
    fn name(&self) -> &'static str {
        "heads-first-into-the-cache"
    }

    /// Never reached: the layer asks [`KeysAndValues::go_into_the_cache_in_one_launch`],
    /// which is false off the card, and composes there.
    fn cpu_fwd(
        &self,
        _: &mut candle_core::CpuStorage,
        _: &candle_core::Layout,
        _: &candle_core::CpuStorage,
        _: &candle_core::Layout,
        _: &mut candle_core::CpuStorage,
        _: &candle_core::Layout,
        _: &candle_core::CpuStorage,
        _: &candle_core::Layout,
    ) -> Result<()> {
        candle_core::bail!("K and V go into the cache in one launch only on a card")
    }

    fn cuda_fwd(
        &self,
        k_dst: &mut candle_core::CudaStorage,
        k_dl: &candle_core::Layout,
        k_src: &candle_core::CudaStorage,
        k_sl: &candle_core::Layout,
        v_dst: &mut candle_core::CudaStorage,
        v_dl: &candle_core::Layout,
        v_src: &candle_core::CudaStorage,
        v_sl: &candle_core::Layout,
    ) -> Result<()> {
        use candle_core::cuda_backend::cudarc::driver::PushKernelArg;
        use candle_core::cuda_backend::WrapErr;

        let (heads, k_dim, v_dim) = (self.heads, self.k_dim, self.v_dim);
        let &[b, seq, k_width] = k_sl.shape().dims() else {
            candle_core::bail!("into the cache: K must be [b, seq, heads * dim]");
        };
        let (Some(k_view), Some(v_view)) = (RowView::of(k_sl), RowView::of(v_sl)) else {
            candle_core::bail!("into the cache: K and V must be rows of heads");
        };
        if k_width != heads * k_dim
            || k_view.width != k_width
            || k_view.rows != b * seq
            || v_view.width != heads * v_dim
            || v_view.rows != b * seq
            || self.rope_dim > k_dim
        {
            candle_core::bail!(
                "into the cache: K {:?} / V {:?} are not {heads} heads of {k_dim} / {v_dim}",
                k_sl.dims(),
                v_sl.dims()
            );
        }
        let (k_start, k_cap) = cache_geometry(k_dl, (b, heads, k_dim), self.k_at, seq, "K")?;
        let (v_start, v_cap) = cache_geometry(v_dl, (b, heads, v_dim), self.v_at, seq, "V")?;
        let half = self.rope_dim / 2;

        let dev = k_src.device.clone();
        let k_in = k_src
            .as_cuda_slice::<f32>()?
            .slice(k_view.start..k_view.start + k_view.extent());
        let v_in = v_src
            .as_cuda_slice::<f32>()?
            .slice(v_view.start..v_view.start + v_view.extent());
        // Each input the launch reads, held for it.
        let k_bias_held = self.k_bias.as_ref().map(Tensor::storage_and_layout);
        let v_bias_held = self.v_bias.as_ref().map(Tensor::storage_and_layout);
        let norm_held = self.norm.as_ref().map(|(w, _)| w.storage_and_layout());
        let tables_held = self
            .tables
            .as_ref()
            .map(|(c, s)| (c.storage_and_layout(), s.storage_and_layout()));
        if tables_held.is_none() != (self.rope_dim == 0) {
            candle_core::bail!("into the cache: a rotation without its tables");
        }
        let k_bias = k_bias_held
            .as_ref()
            .map(|h| card_f32(h, heads * k_dim, "K's bias"))
            .transpose()?;
        let v_bias = v_bias_held
            .as_ref()
            .map(|h| card_f32(h, heads * v_dim, "V's bias"))
            .transpose()?;
        let norm = norm_held
            .as_ref()
            .map(|h| card_f32(h, k_dim, "K's head norm"))
            .transpose()?;
        let tables = tables_held
            .as_ref()
            .map(|(c, s)| {
                Ok::<_, candle_core::Error>((
                    card_f32(c, seq * half, "cos")?,
                    card_f32(s, seq * half, "sin")?,
                ))
            })
            .transpose()?;
        // Q's input, bias, norm and output, where the launch makes Q too.
        let q_heads = self.q.as_ref().map_or(0, |q| q.heads);
        let q_own_held = match &self.q {
            Some(QueriesOp {
                reads: QReads::Own(t),
                ..
            }) => Some(t.storage_and_layout()),
            _ => None,
        };
        let q_in = match &self.q {
            None => None,
            Some(q) => {
                let Some(view) = RowView::of(&q.layout) else {
                    candle_core::bail!("into the cache: Q must be rows of heads");
                };
                if q.layout.dims() != [b, seq, q_heads * k_dim]
                    || view.width != q_heads * k_dim
                    || view.rows != b * seq
                {
                    candle_core::bail!(
                        "into the cache: Q {:?} is not {q_heads} heads of {k_dim}",
                        q.layout.dims()
                    );
                }
                let storage = match (&q.reads, &q_own_held) {
                    (QReads::K, _) => k_src,
                    (QReads::V, _) => v_src,
                    (QReads::Own(_), Some((held, _))) => match &**held {
                        candle_core::Storage::Cuda(c) => c,
                        _ => candle_core::bail!("into the cache: Q is off the card"),
                    },
                    (QReads::Own(_), None) => candle_core::bail!("into the cache: Q not held"),
                };
                Some((
                    storage
                        .as_cuda_slice::<f32>()?
                        .slice(view.start..view.start + view.extent()),
                    view.row_stride,
                ))
            }
        };
        let q_bias_held = self
            .q
            .as_ref()
            .and_then(|q| q.bias.as_ref())
            .map(Tensor::storage_and_layout);
        let q_norm_held = self
            .q
            .as_ref()
            .and_then(|q| q.norm.as_ref())
            .map(|(w, _)| w.storage_and_layout());
        let q_bias = q_bias_held
            .as_ref()
            .map(|h| card_f32(h, q_heads * k_dim, "Q's bias"))
            .transpose()?;
        let q_norm = q_norm_held
            .as_ref()
            .map(|h| card_f32(h, k_dim, "Q's head norm"))
            .transpose()?;
        let q_out = match &self.q {
            Some(_) => Some(dev.alloc_fully_overwritten::<f32>(b * q_heads * seq * k_dim)?),
            None => None,
        };

        let k_out = k_dst.as_cuda_slice_mut::<half::f16>()?;
        let mut k_out = k_out.slice_mut(k_start..);
        let v_out = v_dst.as_cuda_slice_mut::<half::f16>()?;
        let mut v_out = v_out.slice_mut(v_start..);

        let func = dev.get_or_load_custom_func(
            "heads_first_kv_f16",
            "swarmllm_fused_decode",
            crate::inference::fast_math::FUSED_DECODE_PTX,
        )?;
        let k_per_row = half + (k_dim - self.rope_dim);
        let mut cfg = crate::inference::fast_math::row_blocks(
            b,
            seq,
            q_heads + 2 * heads,
            k_per_row.max(v_dim),
        );
        // A head norm (K's or Q's) sums a head's squares with one warp, as the
        // f32 kernel does (`heads_first_row`); the rows without one assign
        // each element alone, at any block width.
        if norm.is_some() || q_norm.is_some() {
            cfg.block_dim = (32, 1, 1);
        }
        let null: u64 = 0;
        let eps = self.norm.as_ref().map_or(0f32, |(_, eps)| *eps);
        let (b_u, seq_u, heads_u, k_dim_u, v_dim_u, rope_u) = (
            b as u32,
            seq as u32,
            heads as u32,
            k_dim as u32,
            v_dim as u32,
            self.rope_dim as u32,
        );
        let interleaved = i32::from(self.interleaved);
        let (k_row_stride, v_row_stride) = (k_view.row_stride, v_view.row_stride);
        let mut builder = func.builder();
        builder.arg(&k_in);
        match &k_bias {
            Some(t) => builder.arg(t),
            None => builder.arg(&null),
        };
        match &tables {
            Some((c, s)) => {
                builder.arg(c);
                builder.arg(s);
            }
            None => {
                builder.arg(&null);
                builder.arg(&null);
            }
        }
        match &norm {
            Some(w) => builder.arg(w),
            None => builder.arg(&null),
        };
        builder.arg(&eps);
        builder.arg(&v_in);
        match &v_bias {
            Some(t) => builder.arg(t),
            None => builder.arg(&null),
        };
        builder.arg(&mut k_out);
        builder.arg(&mut v_out);
        builder.arg(&b_u);
        builder.arg(&seq_u);
        builder.arg(&heads_u);
        builder.arg(&k_dim_u);
        builder.arg(&v_dim_u);
        builder.arg(&rope_u);
        builder.arg(&interleaved);
        builder.arg(&k_row_stride);
        builder.arg(&v_row_stride);
        builder.arg(&k_cap);
        builder.arg(&self.k_at);
        builder.arg(&v_cap);
        builder.arg(&self.v_at);
        let q_eps = self
            .q
            .as_ref()
            .and_then(|q| q.norm.as_ref())
            .map_or(0f32, |(_, eps)| *eps);
        let q_heads_u = q_heads as u32;
        let no_stride = 0usize;
        match &q_in {
            Some((view, _)) => builder.arg(view),
            None => builder.arg(&null),
        };
        match &q_bias {
            Some(t) => builder.arg(t),
            None => builder.arg(&null),
        };
        match &q_norm {
            Some(w) => builder.arg(w),
            None => builder.arg(&null),
        };
        builder.arg(&q_eps);
        match &q_out {
            Some(out) => builder.arg(out),
            None => builder.arg(&null),
        };
        builder.arg(&q_heads_u);
        match &q_in {
            Some((_, stride)) => builder.arg(stride),
            None => builder.arg(&no_stride),
        };
        // SAFETY: ffi. Every length is checked above: the kernel reads each
        // view's `extent` of K and V (row `b * seq - 1` ends there at its
        // stride), `heads * dim` of each bias, `seq * rope_dim / 2` of cos and
        // sin, `k_dim` of the norm's weight (with a one-warp block), and writes
        // positions `at .. at + seq` of each `[b, heads, cap, dim]` cache from
        // its start — inside the buffer (`cache_geometry`). The two caches are
        // distinct storages (`Tensor::inplace_pair` refuses a shared one).
        // Q, where asked: its view's `extent` read (checked against
        // `[b, seq, q_heads * k_dim]` above), `q_heads * k_dim` of its bias,
        // `k_dim` of its norm, and all `b * q_heads * seq * k_dim` of its
        // fresh output written.
        unsafe { builder.launch(cfg) }.w()?;
        if let (Some(q), Some(out)) = (&self.q, q_out) {
            *q.made.borrow_mut() = Some(candle_core::CudaStorage::wrap_cuda_slice(out, dev));
        }
        Ok(())
    }
}

struct HeadsFirst {
    heads: usize,
    head_dim: usize,
    /// 0 = no rotation.
    rope_dim: usize,
    interleaved: bool,
    bias: Option<Tensor>,
    /// The head norm's weight `[head_dim]` and epsilon; the kernel then runs
    /// a warp a row (candle's `rmsnorm` geometry under 512 columns).
    norm: Option<(Tensor, f32)>,
}

/// A rotation's cos and sin tables as the launch receives them.
type Tables<'a> = (
    &'a candle_core::CudaStorage,
    &'a candle_core::Layout,
    &'a candle_core::CudaStorage,
    &'a candle_core::Layout,
);

impl HeadsFirst {
    /// One `heads_first_f32` launch. The output comes from
    /// `alloc_fully_overwritten`: the kernel assigns every element of every
    /// head (the rotated pairs and the copied rest).
    fn launch(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &candle_core::Layout,
        tables: Option<Tables<'_>>,
    ) -> Result<(candle_core::CudaStorage, candle_core::Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;

        let dev = s1.device.clone();
        let Some(view) = RowView::of(l1) else {
            candle_core::bail!("heads-first: the projection must be rows of heads");
        };
        let &[b, seq, width] = l1.shape().dims() else {
            candle_core::bail!("heads-first: the projection must be [b, seq, heads * head_dim]");
        };
        let (heads, head_dim) = (self.heads, self.head_dim);
        let half = self.rope_dim / 2;
        if width != heads * head_dim || view.width != width || view.rows != b * seq {
            candle_core::bail!(
                "heads-first: {:?} is not {heads} heads of {head_dim}",
                l1.shape().dims()
            );
        }
        let x = s1
            .as_cuda_slice::<f32>()?
            .slice(view.start..view.start + view.extent());
        // The bias's view, held for the launch.
        let bias_storage = self.bias.as_ref().map(|t| t.storage_and_layout());
        let bias = match &bias_storage {
            None => None,
            Some((storage, layout)) => {
                let candle_core::Storage::Cuda(c) = &**storage else {
                    candle_core::bail!("heads-first: the bias is off the card");
                };
                let Some((o, e)) = layout.contiguous_offsets() else {
                    candle_core::bail!("heads-first: the bias must be contiguous");
                };
                if e - o != width {
                    candle_core::bail!("heads-first: a bias of {} for {width} channels", e - o);
                }
                Some(c.as_cuda_slice::<f32>()?.slice(o..e))
            }
        };
        let tables = match tables {
            None => None,
            Some((s2, l2, s3, l3)) => {
                let (Some((co, ce)), Some((so, se))) =
                    (l2.contiguous_offsets(), l3.contiguous_offsets())
                else {
                    candle_core::bail!("heads-first: cos and sin must be contiguous");
                };
                if ce - co != seq * half || se - so != seq * half || self.rope_dim > head_dim {
                    candle_core::bail!(
                        "heads-first: cos {} / sin {} for {seq} positions of a {}-wide rotation",
                        ce - co,
                        se - so,
                        self.rope_dim
                    );
                }
                Some((
                    s2.as_cuda_slice::<f32>()?.slice(co..ce),
                    s3.as_cuda_slice::<f32>()?.slice(so..se),
                ))
            }
        };
        if tables.is_none() != (self.rope_dim == 0) {
            candle_core::bail!("heads-first: a rotation without its tables");
        }
        // The head norm's weight, held for the launch.
        let norm_storage = self
            .norm
            .as_ref()
            .map(|(t, eps)| (t.storage_and_layout(), *eps));
        let norm = match &norm_storage {
            None => None,
            Some(((storage, layout), eps)) => {
                let candle_core::Storage::Cuda(c) = &**storage else {
                    candle_core::bail!("heads-first: the head norm is off the card");
                };
                let Some((o, e)) = layout.contiguous_offsets() else {
                    candle_core::bail!("heads-first: the head norm must be contiguous");
                };
                if e - o != head_dim || divided() {
                    candle_core::bail!("heads-first: a head norm of {} for {head_dim}", e - o);
                }
                Some((c.as_cuda_slice::<f32>()?.slice(o..e), *eps))
            }
        };

        let numel = b * seq * width;
        let out = dev.alloc_fully_overwritten::<f32>(numel)?;
        let divided = divided();
        let func = dev.get_or_load_custom_func(
            if divided {
                "heads_first_divided_f32"
            } else {
                "heads_first_f32"
            },
            "swarmllm_fused_decode",
            crate::inference::fast_math::FUSED_DECODE_PTX,
        )?;
        let per_row = half + (head_dim - self.rope_dim);
        let mut cfg = if divided {
            LaunchConfig::for_num_elems((b * heads * seq * per_row) as u32)
        } else {
            crate::inference::fast_math::row_blocks(b, seq, heads, per_row)
        };
        // A head norm sums its squares as candle's `rmsnorm` does at 32
        // threads: one warp a row, lane l over columns l, l + 32, …
        if norm.is_some() {
            cfg.block_dim = (32, 1, 1);
        }
        let (b_u, seq_u, heads_u, head_u, rope_u) = (
            b as u32,
            seq as u32,
            heads as u32,
            head_dim as u32,
            self.rope_dim as u32,
        );
        let interleaved = i32::from(self.interleaved);
        let null: u64 = 0;
        let mut builder = func.builder();
        builder.arg(&x);
        match &bias {
            Some(t) => builder.arg(t),
            None => builder.arg(&null),
        };
        match &tables {
            Some((c, s)) => {
                builder.arg(c);
                builder.arg(s);
            }
            None => {
                builder.arg(&null);
                builder.arg(&null);
            }
        }
        builder.arg(&out);
        builder.arg(&b_u);
        builder.arg(&seq_u);
        builder.arg(&heads_u);
        builder.arg(&head_u);
        builder.arg(&rope_u);
        builder.arg(&interleaved);
        let row_stride = view.row_stride;
        builder.arg(&row_stride);
        // The first kernel has no norm parameters (`fusable` sends it none).
        let no_eps = 0f32;
        if !divided {
            match &norm {
                Some((w, eps)) => {
                    builder.arg(w);
                    builder.arg(eps);
                }
                None => {
                    builder.arg(&null);
                    builder.arg(&no_eps);
                }
            }
        }
        // SAFETY: ffi. The layout and every length are checked above and in
        // `fusable` (the element count fits u32); the kernel reads the view's
        // `extent` of `x` (row `b * seq - 1` ends there at its stride),
        // `heads * head_dim` of the bias, `seq * rope_dim / 2` of `cos`
        // and `sin` (none when `rope_dim` is 0), `head_dim` of the norm's
        // weight (with a one-warp block), and writes `numel` of `out`,
        // allocated at that length.
        unsafe { builder.launch(cfg) }.w()?;

        Ok((
            candle_core::CudaStorage::wrap_cuda_slice(out, dev),
            candle_core::Shape::from_dims(&[b, heads, seq, head_dim]),
        ))
    }
}

impl candle_core::CustomOp1 for HeadsFirst {
    fn name(&self) -> &'static str {
        "heads-first"
    }

    /// Never reached: [`on_the_card`] hands only card tensors to this op, and
    /// every other device composes — which IS the processor implementation.
    fn cpu_fwd(
        &self,
        _: &candle_core::CpuStorage,
        _: &candle_core::Layout,
    ) -> Result<(candle_core::CpuStorage, candle_core::Shape)> {
        candle_core::bail!("heads-first is card-only; the layer composes elsewhere")
    }

    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &candle_core::Layout,
    ) -> Result<(candle_core::CudaStorage, candle_core::Shape)> {
        self.launch(s1, l1, None)
    }
}

impl candle_core::CustomOp3 for HeadsFirst {
    fn name(&self) -> &'static str {
        "heads-first"
    }

    /// Never reached, as for the one-input op above.
    fn cpu_fwd(
        &self,
        _: &candle_core::CpuStorage,
        _: &candle_core::Layout,
        _: &candle_core::CpuStorage,
        _: &candle_core::Layout,
        _: &candle_core::CpuStorage,
        _: &candle_core::Layout,
    ) -> Result<(candle_core::CpuStorage, candle_core::Shape)> {
        candle_core::bail!("heads-first is card-only; the layer composes elsewhere")
    }

    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &candle_core::Layout,
        s2: &candle_core::CudaStorage,
        l2: &candle_core::Layout,
        s3: &candle_core::CudaStorage,
        l3: &candle_core::Layout,
    ) -> Result<(candle_core::CudaStorage, candle_core::Shape)> {
        self.launch(s1, l1, Some((s2, l2, s3, l3)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The card's one launch must agree with the composition EXACTLY, not to
    /// a tolerance — the bar `cuda_partial_rope_is_bit_identical_to_the_composed_path`
    /// sets: an A/B of `SWARMLLM_HEADS_FIRST` must move the launch count and
    /// nothing else. The composition is the layer's own, step for step
    /// (`badd`, the reshape, `transpose(1, 2).contiguous()`,
    /// `layers::rope_over_heads`): Q and K of a 7B and the 0.5B drafter
    /// decoding, a tree's rows and a prompt chunk; a partial rotation; both
    /// layouts; no bias; no rotation (V); two batches; cos/sin rows narrowed at
    /// an offset as the layer hands them.
    ///
    /// ⚠ Needs a card: run `cargo test --features candle-cuda --lib
    /// heads_first -- --nocapture` and look for no SKIPPED line.
    #[test]
    fn cuda_heads_first_is_bit_identical_to_the_composed_path() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let dev = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("SKIPPED heads-first bit-identity: no CUDA device ({e})");
                return;
            }
        };
        // (batch, seq, heads, head_dim, rope_dim (0 = none), bias, at position)
        let shapes = [
            (1usize, 1usize, 28usize, 128usize, 128usize, true, 17usize),
            (1, 1, 4, 128, 128, true, 300),
            (1, 24, 28, 128, 128, true, 600),
            (1, 8, 14, 64, 64, true, 37),
            (1, 37, 2, 64, 64, false, 0),
            (1, 3, 16, 256, 64, true, 41),
            (2, 5, 8, 128, 96, true, 9),
            (1, 24, 4, 128, 0, true, 0),
            (1, 1, 2, 64, 0, false, 0),
            (1, 6, 2, 64, 0, false, 0),
        ];
        let mut fused_ran = 0;
        let mut fused_wanted = 0;
        // `as_view`: the projection is a share of one wider product (Q, K and
        // V joined at load), handed over as a view of rows — read in place.
        for (interleaved, as_view) in [(false, false), (true, false), (false, true), (true, true)] {
            for &(b, s, h, d, rope_dim, with_bias, at) in &shapes {
                let lin = if as_view {
                    Tensor::randn(0f32, 1.0, (b, s, h * d + 96), &dev)
                        .unwrap()
                        .narrow(2, 32, h * d)
                        .unwrap()
                } else {
                    Tensor::randn(0f32, 1.0, (b, s, h * d), &dev).unwrap()
                };
                let bias = with_bias.then(|| Tensor::randn(0f32, 1.0, h * d, &dev).unwrap());
                let table = 64 + at + s;
                let half = rope_dim.max(2) / 2;
                let cos_all = Tensor::randn(0f32, 1.0, (table, half), &dev).unwrap();
                let sin_all = Tensor::randn(0f32, 1.0, (table, half), &dev).unwrap();
                let cos = cos_all.narrow(0, at, s).unwrap();
                let sin = sin_all.narrow(0, at, s).unwrap();

                let biased = match &bias {
                    Some(bias) => lin.broadcast_add(bias).unwrap(),
                    None => lin.clone(),
                };
                let heads = biased
                    .reshape((b, s, h, d))
                    .unwrap()
                    .transpose(1, 2)
                    .unwrap()
                    .contiguous()
                    .unwrap();
                let want = if rope_dim == 0 {
                    heads
                } else {
                    crate::inference::layers::rope_over_heads(
                        &heads,
                        &cos,
                        &sin,
                        rope_dim,
                        !interleaved,
                    )
                    .unwrap()
                };
                let rotation = (rope_dim > 0).then_some(Rotation {
                    cos: &cos,
                    sin: &sin,
                    rope_dim,
                    contiguous_halves: !interleaved,
                });
                let got = on_the_card(&lin, bias.as_ref(), None, rotation, h, d).unwrap();
                if bias.is_none() && rope_dim == 0 && lin.is_contiguous() {
                    // A copy alone is left to the composition (`fusable`) —
                    // unless it is a view the composition would copy twice.
                    assert!(got.is_none(), "a plain copy must not be fused");
                    continue;
                }
                fused_wanted += 1;
                let got = got.expect("every other shape here is one the kernel takes");
                fused_ran += 1;
                assert!(got.is_contiguous(), "the KV cache writes K with slice_set");
                assert_eq!(got.dims(), want.dims());
                let got = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                let want = want.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                let differ = got
                    .iter()
                    .zip(&want)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(
                    differ,
                    0,
                    "{b}x{s}x{h}x{d} rope {rope_dim} bias {with_bias} at {at}, \
                     interleaved {interleaved}: {differ} of {} elements differ",
                    got.len()
                );
            }
        }
        assert_eq!(fused_ran, fused_wanted);
        // Two shapes are a plain copy: contiguous, both are composed; as views,
        // only the one-position one is (a single row's view is contiguous).
        assert_eq!(
            fused_wanted,
            2 * (shapes.len() - 2) + 2 * (shapes.len() - 1)
        );
    }

    /// A head norm folded in (Qwen 3's and Gemma 3's `attn_q_norm` /
    /// `attn_k_norm`) agrees with the layer's composition EXACTLY: the bias,
    /// the reshape, `residual_norm::RmsNorm::forward` (candle's `rmsnorm` at
    /// one warp a head), `transpose(1, 2).contiguous()`, the rotation — Q and K
    /// of a Qwen 3 decoding and a prompt chunk, Gemma 3's 256-wide heads, a
    /// partial and an interleaved rotation, no rotation, a bias, a view of a
    /// joined product. A head of 512 is normed by 1024 threads there, so it is
    /// left to the composition. Red under `SWARMLLM_HEADS_FIRST_NORM=compose`:
    /// every fused shape is asserted to have run.
    #[test]
    fn cuda_heads_first_with_a_head_norm_is_bit_identical_to_the_composed_path() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let dev = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("SKIPPED heads-first head-norm bit-identity: no CUDA device ({e})");
                return;
            }
        };
        use candle_core::Module;
        // (batch, seq, heads, head_dim, rope_dim (0 = none), bias, at, view)
        let shapes = [
            (
                1usize, 1usize, 32usize, 128usize, 128usize, false, 17usize, false,
            ),
            (1, 1, 4, 128, 128, false, 300, false),
            (1, 1, 32, 128, 128, false, 5, true),
            (1, 24, 16, 128, 128, false, 600, false),
            (1, 1, 8, 256, 256, false, 41, false),
            (1, 3, 16, 256, 64, true, 9, true),
            (2, 5, 8, 128, 96, true, 9, false),
            (1, 4, 4, 64, 0, false, 0, false),
            (1, 1, 2, 512, 512, false, 3, false),
        ];
        let mut fused = 0;
        for interleaved in [false, true] {
            for &(b, s, h, d, rope_dim, with_bias, at, as_view) in &shapes {
                let lin = if as_view {
                    Tensor::randn(0f32, 1.0, (b, s, h * d + 96), &dev)
                        .unwrap()
                        .narrow(2, 32, h * d)
                        .unwrap()
                } else {
                    Tensor::randn(0f32, 1.0, (b, s, h * d), &dev).unwrap()
                };
                let bias = with_bias.then(|| Tensor::randn(0f32, 1.0, h * d, &dev).unwrap());
                let norm = crate::inference::residual_norm::RmsNorm::new(
                    Tensor::randn(1f32, 0.3, d, &dev).unwrap(),
                    1e-6,
                );
                let table = 64 + at + s;
                let half = rope_dim.max(2) / 2;
                let cos_all = Tensor::randn(0f32, 1.0, (table, half), &dev).unwrap();
                let sin_all = Tensor::randn(0f32, 1.0, (table, half), &dev).unwrap();
                let cos = cos_all.narrow(0, at, s).unwrap();
                let sin = sin_all.narrow(0, at, s).unwrap();

                let biased = match &bias {
                    Some(bias) => lin.broadcast_add(bias).unwrap(),
                    None => lin.clone(),
                };
                let heads = norm
                    .forward(&biased.reshape((b, s, h, d)).unwrap())
                    .unwrap()
                    .transpose(1, 2)
                    .unwrap()
                    .contiguous()
                    .unwrap();
                let want = if rope_dim == 0 {
                    heads
                } else {
                    crate::inference::layers::rope_over_heads(
                        &heads,
                        &cos,
                        &sin,
                        rope_dim,
                        !interleaved,
                    )
                    .unwrap()
                };
                let rotation = (rope_dim > 0).then_some(Rotation {
                    cos: &cos,
                    sin: &sin,
                    rope_dim,
                    contiguous_halves: !interleaved,
                });
                let got = on_the_card(
                    &lin,
                    bias.as_ref(),
                    Some(norm.as_head_norm()),
                    rotation,
                    h,
                    d,
                )
                .unwrap();
                if d >= 512 {
                    assert!(got.is_none(), "a head of {d} is normed by 1024 threads");
                    continue;
                }
                let got = got.unwrap_or_else(|| {
                    panic!("{b}x{s}x{h}x{d} rope {rope_dim}: the head norm was not folded in")
                });
                fused += 1;
                assert!(got.is_contiguous());
                assert_eq!(got.dims(), want.dims());
                let got = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                let want = want.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                let differ = got
                    .iter()
                    .zip(&want)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(
                    differ,
                    0,
                    "{b}x{s}x{h}x{d} rope {rope_dim} bias {with_bias} at {at}, view {as_view}, \
                     interleaved {interleaved}: {differ} of {} elements differ",
                    got.len()
                );
            }
        }
        assert_eq!(fused, 2 * (shapes.len() - 1));
    }

    /// K and V written straight into a half cache in one launch land exactly
    /// what the two-step path lands — each prepared by [`on_the_card`] (pinned
    /// to the composition above), then the cache's pair write — bit for bit,
    /// with the same history before them: a 7B's grouped heads with a bias on
    /// both (Qwen 2.5) at position 0 and deep in a cache, none (Llama), a head
    /// norm (Qwen 3), a prompt chunk, an interleaved, a partial and no
    /// rotation, K and V as views of one joined product. Q, made in the same
    /// launch (with twice K's heads, its own bias and head norm, K's
    /// rotation), is what [`on_the_card`] makes of it alone, bit for bit. Red
    /// under `SWARMLLM_KV_HEADS_FIRST=apart` and `SWARMLLM_Q_WITH_KV=apart`:
    /// every case asserts the one launch is taken.
    #[test]
    fn cuda_keys_and_values_go_into_the_cache_as_the_composition_puts_them() {
        use crate::inference::layers::{append_to_cache, write_into_cache};
        use crate::inference::split::kv_cache::{KvStorage, LayerKv};
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let dev = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("SKIPPED K and V into the cache: no CUDA device ({e})");
                return;
            }
        };
        let randn = |dims: &[usize], mean: f32| Tensor::randn(mean, 1.0f32, dims, &dev).unwrap();
        // (heads, head_dim, rope_dim, interleaved, bias, norm, joined, seq, prefix)
        let cases = [
            (4, 128, 128, false, true, false, false, 1, 0),
            (4, 128, 128, false, true, false, false, 1, 37),
            (8, 128, 128, false, false, false, false, 1, 21),
            (8, 128, 128, false, false, true, false, 1, 9),
            (8, 128, 128, false, false, false, false, 7, 3),
            (4, 64, 64, true, false, false, false, 1, 5),
            (2, 256, 64, false, true, false, false, 2, 4),
            (4, 64, 0, false, true, false, false, 1, 2),
            (4, 128, 128, false, true, false, true, 1, 6),
        ];
        for (h, d, rope_dim, interleaved, with_bias, with_norm, joined, s, at) in cases {
            let b = 1usize;
            let what = format!(
                "{h} heads of {d}, rope {rope_dim} interleaved {interleaved}, bias {with_bias}, \
                 norm {with_norm}, joined {joined}, {s} positions at {at}"
            );
            let q_heads = 2 * h;
            let q_width = q_heads * d;
            let (lin_q, lin_k, lin_v) = if joined {
                let all = randn(&[b, s, q_width + 2 * h * d], 0.0);
                (
                    all.narrow(2, 0, q_width).unwrap(),
                    all.narrow(2, q_width, h * d).unwrap(),
                    all.narrow(2, q_width + h * d, h * d).unwrap(),
                )
            } else {
                (
                    randn(&[b, s, q_width], 0.0),
                    randn(&[b, s, h * d], 0.0),
                    randn(&[b, s, h * d], 0.0),
                )
            };
            let q_bias = with_bias.then(|| randn(&[q_width], 0.0));
            let q_norm = with_norm.then(|| {
                crate::inference::residual_norm::RmsNorm::new(
                    Tensor::randn(1f32, 0.3, d, &dev).unwrap(),
                    1e-5,
                )
            });
            let k_bias = with_bias.then(|| randn(&[h * d], 0.0));
            let v_bias = with_bias.then(|| randn(&[h * d], 0.0));
            let norm = with_norm.then(|| {
                crate::inference::residual_norm::RmsNorm::new(
                    Tensor::randn(1f32, 0.3, d, &dev).unwrap(),
                    1e-6,
                )
            });
            let half = rope_dim.max(2) / 2;
            let cos_all = randn(&[64 + at + s, half], 0.0);
            let sin_all = randn(&[64 + at + s, half], 0.0);
            let cos = cos_all.narrow(0, at, s).unwrap();
            let sin = sin_all.narrow(0, at, s).unwrap();
            let rotation = || {
                (rope_dim > 0).then_some(Rotation {
                    cos: &cos,
                    sin: &sin,
                    rope_dim,
                    contiguous_halves: !interleaved,
                })
            };
            let kv = KeysAndValues {
                k: &lin_k,
                k_bias: k_bias.as_ref(),
                k_norm: norm.as_ref().map(|n| n.as_head_norm()),
                rotation: rotation(),
                v: &lin_v,
                v_bias: v_bias.as_ref(),
                heads: h,
                k_dim: d,
                v_dim: d,
            };
            assert!(kv.go_into_the_cache_in_one_launch(), "{what}: not taken");
            let queries = Queries {
                q: &lin_q,
                bias: q_bias.as_ref(),
                norm: q_norm.as_ref().map(|n| n.as_head_norm()),
                heads: q_heads,
            };
            assert!(queries.go_with(&kv), "{what}: Q not taken");
            let q_alone = on_the_card(
                &lin_q,
                q_bias.as_ref(),
                q_norm.as_ref().map(|n| n.as_head_norm()),
                rotation(),
                q_heads,
                d,
            )
            .unwrap()
            .expect("Q alone on the card");

            // The two-step path: each prepared, then copied in.
            let composed = |lin: &Tensor| {
                lin.reshape((b, s, h, d))
                    .unwrap()
                    .transpose(1, 2)
                    .unwrap()
                    .contiguous()
                    .unwrap()
            };
            let k_two = on_the_card(
                &lin_k,
                k_bias.as_ref(),
                norm.as_ref().map(|n| n.as_head_norm()),
                rotation(),
                h,
                d,
            )
            .unwrap()
            .unwrap_or_else(|| composed(&lin_k));
            let v_two = on_the_card(&lin_v, v_bias.as_ref(), None, None, h, d)
                .unwrap()
                .unwrap_or_else(|| composed(&lin_v));

            let mut two_steps: Option<LayerKv> = None;
            let mut one_launch: Option<LayerKv> = None;
            if at > 0 {
                let (pk, pv) = (randn(&[b, h, at, d], 0.0), randn(&[b, h, at, d], 0.0));
                for slot in [&mut two_steps, &mut one_launch] {
                    append_to_cache(slot, &pk, &pv, 0, KvStorage::F16, 512, 16, None).unwrap();
                }
            }
            append_to_cache(
                &mut two_steps,
                &k_two,
                &v_two,
                at,
                KvStorage::F16,
                512,
                16,
                None,
            )
            .unwrap();
            let (_, q_made) = write_into_cache(
                &mut one_launch,
                &kv,
                Some(&queries),
                at,
                KvStorage::F16,
                (512, 16, None),
            )
            .unwrap();
            let q_made = q_made.expect("Q made in the launch");
            assert_eq!(q_made.dims(), q_alone.dims(), "{what}: Q's shape");
            let f32_bits = |t: &Tensor| {
                t.flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<u32>>()
            };
            let (q_got, q_want) = (f32_bits(&q_made), f32_bits(&q_alone));
            let q_differ = q_got.iter().zip(&q_want).filter(|(a, b)| a != b).count();
            assert_eq!(q_differ, 0, "{what}: Q differs");

            let bits = |slot: &Option<LayerKv>| {
                let cache = slot.as_ref().unwrap();
                assert_eq!(cache.current_seq_len(), at + s, "{what}");
                [cache.k().unwrap().unwrap(), cache.v().unwrap().unwrap()].map(|t| {
                    t.flatten_all()
                        .unwrap()
                        .to_vec1::<half::f16>()
                        .unwrap()
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<u16>>()
                })
            };
            let ([k_want, v_want], [k_got, v_got]) = (bits(&two_steps), bits(&one_launch));
            let differ =
                |got: &[u16], want: &[u16]| got.iter().zip(want).filter(|(a, b)| a != b).count();
            assert_eq!(differ(&k_got, &k_want), 0, "{what}: K differs");
            assert_eq!(differ(&v_got, &v_want), 0, "{what}: V differs");
        }
    }
}
