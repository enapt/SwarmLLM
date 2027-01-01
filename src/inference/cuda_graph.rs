//! A decoded token's forward pass sent to the graphics card as ONE CUDA graph
//! (`docs/plans/local_decode_submissions.md` Stage 4).
//!
//! **Why.** Local decode is bound by submission COUNT, not arithmetic: several
//! hundred driver calls a token — kernel launches, plus candle's per-op
//! allocations and frees — each a trip through WSL2's GPU channel on the one
//! thread that drives the card. `examples/cuda_graph_cost_probe.cu` put 1,000
//! such operations at 10.4 ms submitted one at a time, against 4.9 ms captured
//! into a graph, updated in place and launched once — measured on the dev
//! machine, where the open question was whether RECORDING a launch costs as
//! much as making one. It does not.
//!
//! **How: llama.cpp's way.** Re-capture the forward every token, update the
//! instantiated graph with `cuGraphExecUpdate`, launch it. Every token changes
//! kernel arguments (the KV length, the RoPE row, the append offset) and the
//! attention scores' sizes; the update accepts both — 199/199 updates with
//! every tenth allocation growing each token and its launch grid with it (the
//! same probe, extended 2026-09-29). So no length classes (HuggingFace's
//! grout) and no stable-buffer arena: candle's per-op allocations become the
//! graph's own memory nodes.
//!
//! **What makes a capture safe, and where each condition is held:**
//! 1. The device has its own stream — CUDA refuses to capture the legacy one
//!    (`SWARMLLM_CUDA_OWN_STREAM=1`), and with event tracking off, so no
//!    allocation records an event mid-capture. [`DecodeGraphSlot::decide`].
//! 2. No host→device copy inside. CUDA ACCEPTS a copy from pageable host
//!    memory in a capture and replays it from that host ADDRESS at every
//!    launch — measured: a value changed between capture and launch is the one
//!    that arrives (`examples/cuda_graph_capture_rules.cu`). Candle copies
//!    from temporaries freed long before the launch, so that is silent garbage,
//!    not an error. The count of copies is read either side of every capture,
//!    and a capture that made one is thrown away (`capture`).
//! 3. Nothing allocated outside is freed inside, and nothing allocated inside
//!    outlives it. The caller (`SplitModel::forward_decode_as_graph`) captures
//!    only a step AFTER an ordinary step of the same conversation (at any
//!    position since 2026-09-30), whose KV buffers already hold the new position
//!    (`KvCacheStore::every_cache_holds`), and copies the result into a tensor
//!    made BEFORE the capture.
//! 4. No synchronisation inside — CUDA refuses that loudly, which ends the
//!    capture and falls to the next rule.
//!
//! **A refused capture never fails the request.** The caller puts the KV cache
//! back where it was and runs the step the ordinary way — the same kernels in
//! the same order, so the same answer.
//!
//! **A graph pays only when it is UPDATED.** A shape the driver keeps refusing
//! to update is rebuilt every launch at 10-100 ms, against the ~3 ms a graph
//! saves; after [`REBUILDS_BEFORE_RESTING`] among its last [`CHURN_WINDOW`]
//! launches it rests — runs the ordinary way — for [`REST_STEPS`], then is
//! tried again. **A rest is a trade, and it is weighed**: every step is timed
//! on the card's own timeline ([`DecodeGraph::begin_step`]), and a shape whose
//! graph is still faster with its rebuilds counted keeps capturing — a 0.5B
//! drafter rebuilds in ~6 ms and its graph saves ~9 ms every step, where a 7B
//! check's rebuild costs 65-108 ms against ~3 ms (#233). The first refusal of
//! each kind is logged with the driver's reason, and every refusal at debug
//! with the group's nodes before and after (a TOPOLOGY change names none). **A memset on memory the step allocates makes a graph impossible
//! to update** — a re-capture moves the allocation and a memset node cannot
//! follow it (a kernel node can) — so nothing inside a captured step may
//! zero-fill a fresh buffer (flash-attn's `softmax_lse`, FUTURE_WORK #221).
//!
//! ON by default since 2026-09-30, after the gate ran on a `--features cuda`
//! build (v0.3.199 shipped a stream change that every test and a cheaper build
//! passed while every reply was garbage, gotcha #683): byte-identical replies on
//! five models, a 7B split across two card nodes, `failover_mid`, 700-token
//! replies across a KV growth step, split speculation with its drafter.
//! `SWARMLLM_CUDA_GRAPH=0` turns it off; `SWARMLLM_CUDA_OWN_STREAM=0` does too,
//! since the legacy stream cannot be captured.

use crate::error::SwarmError;
use crate::inference::dsd_controller::RecentMedian;
use candle_core::{DType, Device, Tensor};
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// On unless `SWARMLLM_CUDA_GRAPH=0`. Read once: the answer must not change
/// between two models in one worker.
pub(crate) fn requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_CUDA_GRAPH").as_deref() != Ok("0"))
}

/// The most positions one captured forward may carry: a decode step (1), a
/// speculative check (the token plus its guesses) or a level of a drafter's
/// tree (#134). Up to 8 rows the quantized matmuls stay on the vector kernel;
/// past it they switch to the prompt path.
pub(crate) const MAX_POSITIONS: usize = 8;

/// The most rows a captured forward of a FLOWING tree may carry
/// (`SplitModel::wide_tree_may_be_captured`), and since #523 any check or tree
/// of a model without experts (`SplitModel::wide_check_may_be_captured`, 16 rows
/// 7.4-8.0 → 4.3 ms on Qwen2.5-0.5B Q8_0; Qwen 3.5's layers since 2027-01-02): a flowing forward carries every
/// row its drafter call grew — two levels of 8 on a Qwen 3.5 split — and past
/// [`MAX_POSITIONS`] it ran op by op, ~20.6 ms a forward of 16 rows on the
/// 9B's near half against ~15 of card work (TH↔AU, 2026-11-23). Past 8 rows
/// every attention layer is the tiled tree kernel's over the half cache, the
/// one it reads at 1-8 rows too, and the quantized products are MMQ's, whose
/// tile width's shared-memory limit a shape's first forward raises outside
/// any capture (a shape's first forward always runs uncaptured). Held to one
/// whole call of 16 rows, not the 32 a recurrent layer keeps
/// (`SsmState::MOST_ROWS_KEPT`): each width is a graph a reply may have to
/// MAKE, which under WSL2 cost 0.1-9.8 s (#357 (d)). Prior art: llama.cpp
/// (master, `ggml-cuda.cu` `ggml_cuda_graph_check_compability`) captures a
/// graph of any batch size, refusing only a node that synchronizes, keys its
/// graphs by shape and runs a shape's first call directly, as ours does; vLLM
/// captures every batch size it serves in steps of 8
/// (`cudagraph_capture_sizes`) and pads a batch up to one.
pub(crate) const MAX_TREE_POSITIONS: usize = 16;

/// On unless `SWARMLLM_TREE_GRAPH_WIDE=0`: a flowing tree's forward of up to
/// [`MAX_TREE_POSITIONS`] rows may be captured; off, a tree's forward is
/// captured up to [`MAX_POSITIONS`] only, as before — the A/B in one binary.
pub(crate) fn wide_trees_requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_TREE_GRAPH_WIDE").as_deref(),
            Ok("0") | Ok("off") | Ok("false")
        )
    })
}

/// On unless `SWARMLLM_CHECK_GRAPH_WIDE=0`: a check or tree of a model without experts of
/// up to [`MAX_TREE_POSITIONS`] rows may be captured
/// (`SplitModel::wide_check_may_be_captured`), its widths recorded while the
/// worker is idle, a chain of them read on the card's tree kernel
/// (`layers::chain_visibility_on`) and the worker's own guesses checked that
/// wide (`model_worker::LocalSpec`); off, all four keep 8 rows, as before
/// 2026-11-30 (#523) — the A/B in one binary.
pub(crate) fn wide_checks_requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_CHECK_GRAPH_WIDE").as_deref(),
            Ok("0") | Ok("off") | Ok("false")
        )
    })
}

/// On unless `SWARMLLM_TREE_GRAPH=0`: a forward of a tree's rows may be
/// captured where the card's tree attention takes every layer
/// (`SplitModel::tree_steps_may_be_captured`). Off, a tree's forward runs op
/// by op, as before.
pub(crate) fn tree_steps_requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_TREE_GRAPH").as_deref() != Ok("0"))
}

/// What a forward's graph state is kept under: its number of positions, and
/// whether it reads a tree of guesses (#134). A tree's step runs the card's
/// tree attention where a check of as many positions runs flash, so one graph
/// for both would be refused an update at every switch between them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct StepShape {
    pub(crate) positions: usize,
    pub(crate) tree: bool,
}

impl StepShape {
    /// A decode step, or a check of consecutive positions.
    pub(crate) fn chain(positions: usize) -> Self {
        Self {
            positions,
            tree: false,
        }
    }

    /// A forward of a tree's rows (`SplitModel::with_draft_tree`).
    pub(crate) fn tree(positions: usize) -> Self {
        Self {
            positions,
            tree: true,
        }
    }
}

impl std::fmt::Display for StepShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.tree {
            write!(f, "{} (a tree's rows)", self.positions)
        } else {
            write!(f, "{}", self.positions)
        }
    }
}

/// The step shapes an idle worker records before a reply needs them
/// (`model_worker::warm_check_widths`), widest first: a chain of every width
/// up to `widest_chain` (1 where the model reads a mask), then a tree of every
/// row count up to `widest_tree` (0 where a tree's rows are not captured),
/// leaving out each one `recorded` already. A tree's level and a flowing
/// tree's new rows come in any count from 1 to 8 (16 without experts, #523),
/// each first met inside a reply: on the 14B split between Thailand and
/// Australia (v0.3.286, the card 2.8 GB fuller) each such first graph took
/// 289-958 ms against 10-14 ms at v0.3.284, ~0.8 s of a 5 s reply
/// (FUTURE_WORK #357 (b)). More widths are not more card memory in proportion:
/// a graph's pages may be reused by another that never runs beside it (CUDA
/// Programming Guide § 4.2.5, graph memory nodes), and one stream runs one.
/// Prior art: vLLM records a graph for every capture size at start-up;
/// SGLang records its draft model's tree steps there too.
pub(crate) fn shapes_to_record(
    widest_chain: usize,
    widest_tree: usize,
    recorded: impl Fn(StepShape) -> bool,
) -> Vec<StepShape> {
    let tree_rows = widest_tree;
    (1..=widest_chain)
        .rev()
        .map(StepShape::chain)
        .chain((1..=tree_rows).rev().map(StepShape::tree))
        .filter(|&shape| !recorded(shape))
        .collect()
}

/// How many conversations' last decode step a model remembers. A worker
/// serves a handful at once; past this the map is simply cleared, which costs
/// each live conversation one uncaptured step.
const LAST_STEP_CAPACITY: usize = 64;

/// How often a model that is capturing says how it is going.
const REPORT_EVERY: Duration = Duration::from_secs(60);

/// Refusals that point at the PROGRAM — a copy, a failed call, a broken
/// capture — after which a model stops capturing. They recur on every token
/// once they happen at all, and one of them costs more than a refusal: a free
/// of memory made before the capture fails inside it and that buffer is never
/// freed (`docs/plans/local_decode_submissions.md` § Stage 4b item 1), so a
/// systematic one would leak a buffer a token. A forward that fails on its own
/// (a cancelled request, the end of the context) is not counted.
const DEFECTS_BEFORE_GIVING_UP: u32 = 3;

/// Launches, among the last [`CHURN_WINDOW`] of one number of positions, whose
/// graph the driver would not update in place and had to be built again. At
/// this many, forwards of that many positions REST — run the ordinary way — for
/// [`REST_STEPS`]. A window rather than a run in a row: a shape rebuilt on half
/// its launches loses as much as one rebuilt on all of them, and clean launches
/// in between would keep breaking a run.
///
/// A graph pays only when it is updated: an update is ~1 ms of recording on a
/// 7B step that saves ~3 ms of submissions, while a rebuild
/// (`cuGraphInstantiate`) costs 10-100 ms. Measured 2026-10-04/05: the 7B's
/// speculative checks on the .225 gate's split rig rebuilt 105 of 135 launches
/// at 65-108 ms of recording each (the drafter beside it: 1 of 404, ~6 ms), and
/// a Qwen2.5-14B segment served for peers rebuilt 177 of 183 at 12.7 ms. A shape
/// that keeps changing is never worth capturing — llama.cpp's own rule
/// (`ggml_backend_cuda_graph_compute`, llama-cpp-sys-2 0.1.156) runs a graph
/// whose node properties changed UNcaptured until two calls in a row agree.
const REBUILDS_BEFORE_RESTING: u32 = 3;

/// How many recent launches of one number of positions [`REBUILDS_BEFORE_RESTING`]
/// counts over. A rebuild now and then — one in 64 when a step grows its KV
/// chunk count — never reaches it.
const CHURN_WINDOW: u32 = 8;

/// Clean launches in a row after which a number of positions' rests start
/// again from [`REST_STEPS`]: a shape that has settled is not punished for
/// churn it showed hours ago.
const CLEAN_LAUNCHES_TO_FORGET: u32 = 64;

/// Steps of one number of positions run the ordinary way once it rests, before
/// capture is tried again — doubled each time it comes back to rest, up to
/// 16× (forgotten after [`CLEAN_LAUNCHES_TO_FORGET`]). Bounds what a shape that
/// always churns costs (three rebuilds per rest)
/// while a shape that churned for a moment — a burst of 50 rebuilds in one
/// minute among 980 updates, live node 2026-10-01 — gets its graphs back.
const REST_STEPS: u32 = 256;

/// Steps a rest must have timed the ordinary way before their figure may end
/// it ([`Churn::weighed`]): enough for the median to step over an odd slow one.
const SAMPLES_TO_JUDGE: usize = 5;

/// Launches the share of rebuilds a graph is weighed at is taken over — wider
/// than [`CHURN_WINDOW`], which only says when to weigh.
const SHARE_WINDOW: u32 = 64;

/// The share of the graphs alive at the card's last memory refusal the
/// process keeps from then on ([`DecodeGraph::shed_cold_shapes`]): a quarter
/// left for the captures every step makes, each of which holds the address
/// room of its group's allocations until its graph is destroyed.
const KEEP_AFTER_REFUSAL: (usize, usize) = (3, 4);

/// Memory refusals among a shape's last [`CHURN_WINDOW`] captures that rest it
/// whatever the counts say ([`rests_after_a_memory_refusal`]): one leaves
/// room for its own model to shed, a second for the model it guesses for.
const MEMORY_REFUSALS_TO_REST: u32 = 3;

/// A shape launched within this many of the process's last graph launches is
/// never shed: a sibling's guessing round launches ~5 (four guesses and the
/// check), so this keeps every shape of the last six rounds.
const HOT_LAUNCHES: u64 = 32;

/// Graph launches in this process so far — the clock a shape's last launch is
/// stamped on ([`DecodeGraph::launched_at`]): one per process, because the
/// card's room is the PROCESS's, shared by a model and the sibling guessing for it.
static LAUNCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Graph execs alive when the card last refused a capture memory, 0 if it
/// never has: every model of the process keeps its graphs under
/// [`KEEP_AFTER_REFUSAL`] of it from then on.
static ALIVE_AT_REFUSAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Graph execs alive in this process (`cuda::LIVE`); 0 without CUDA.
fn graphs_alive() -> usize {
    #[cfg(feature = "candle-cuda")]
    {
        cuda::LIVE[0].load(std::sync::atomic::Ordering::Relaxed)
    }
    #[cfg(not(feature = "candle-cuda"))]
    {
        0
    }
}

/// How many graphs the process keeps once the card has refused a capture
/// memory, or `None` while it never has.
fn graphs_to_keep() -> Option<usize> {
    let at = ALIVE_AT_REFUSAL.load(std::sync::atomic::Ordering::Relaxed);
    (at > 0).then(|| at * KEEP_AFTER_REFUSAL.0 / KEEP_AFTER_REFUSAL.1)
}

/// Whether a captured step's token ids are made u32 BEFORE the capture (the
/// default) or left to the embedding's own cast inside it, as v0.3.230 did —
/// `SWARMLLM_CUDA_GRAPH_ID_CAST=inside`, the A/B inside one binary. Ids arrive
/// as i64 from the host and as u32 from the card's own argmax; a cast inside
/// the capture is one more kernel and allocation in the first group, so a
/// conversation fed both (the drafter) changed its graph's shape at every
/// switch and the driver rebuilt it (#233). Read once.
pub(crate) fn cast_ids_before_capture() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_CUDA_GRAPH_ID_CAST").as_deref() != Ok("inside"))
}

/// Whether a rest is weighed against what the shape's steps measurably cost
/// (the default), or begins on the rebuild count alone, as v0.3.226-.230 did:
/// `SWARMLLM_CUDA_GRAPH_REST=count`, the A/B inside one binary. Read once.
fn rest_weighs_cost() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_CUDA_GRAPH_REST").as_deref() != Ok("count"))
}

/// Whether a capture the card refused memory sheds the least recently launched
/// shapes' graphs (the default, [`DecodeGraph::after_running_out`]), or rests
/// the refused shape at once with every graph kept:
/// `SWARMLLM_CUDA_GRAPH_SHED=0`, the A/B inside one binary. Read once.
fn shed_after_running_out() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_CUDA_GRAPH_SHED").as_deref() != Ok("0"))
}

/// Whether an idle worker records every check width before a reply needs it
/// (the default, `model_worker::warm_check_widths`), or leaves each to the
/// reply that first asks for it, as v0.3.278 did: `SWARMLLM_CUDA_GRAPH_WARM=0`,
/// the A/B inside one binary. Read once.
pub(crate) fn record_widths_ahead() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_CUDA_GRAPH_WARM").as_deref() != Ok("0"))
}

/// How many graphs of different topologies one layer group of one
/// [`StepShape`] keeps (`cuda::GroupGraphs`, #524): 2, a check's context read
/// by the tiled kernel and one read on flash past `decode_attn`'s depth line.
/// `SWARMLLM_GRAPH_TOPOLOGIES=1` keeps one, rebuilt at every switch, as before
/// — the A/B inside one binary; at most 4. Read once.
#[cfg(feature = "candle-cuda")]
pub(crate) fn topologies_a_group() -> usize {
    static KEPT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *KEPT.get_or_init(|| {
        let (kept, most) = if execs_across_shapes() {
            (8, 16)
        } else {
            (2, 4)
        };
        std::env::var("SWARMLLM_GRAPH_TOPOLOGIES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(kept, |n| n.clamp(1, most))
    })
}

/// A layer group keeps ONE list of graphs, matched by topology whatever
/// shape captured them, up to `topologies_a_group` (8), not a list per
/// shape (2026-12-03). Every step is captured afresh and updated into a kept
/// graph anyway, and an update may change a kernel's function, grid and
/// arguments, and the sizes of what the capture allocates
/// (`docs/invariants/inference.md`, the 2026-10-05 growth probe) — only the
/// graph's structure must match. Kept per shape, a 7B held ~460 graphs and
/// their ~18,000 allocation nodes, the room the card ran out of (gotcha
/// #1235); across shapes it holds ~50, instantiated 4 times instead of 33.
/// Prior art: llama.cpp keys a graph by its split's first node
/// (`ggml_cuda_graph_get_key` → `cgraph->nodes[0]`, `common.cuh`'s
/// `cuda_graphs`), one exec per split across every batch shape, updated in
/// place and instantiated again only when the topology changes. A/B
/// `SWARMLLM_GRAPH_EXECS=per-shape`.
pub(crate) fn execs_across_shapes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_GRAPH_EXECS").as_deref() != Ok("per-shape"))
}

/// The A/B of [`DecodeGraph::may_make_graph`]: `SWARMLLM_CUDA_GRAPH_MADE=in-replies`
/// lets a reply make a shape's graph before the idle recording has, as before
/// FUTURE_WORK #357 (d).
fn graphs_made_in_replies() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_CUDA_GRAPH_MADE").as_deref() == Ok("in-replies"))
}

/// The refusal that is the forward's own failure, not the capture's.
pub(crate) const FORWARD_FAILED: &str = "the forward failed inside the capture";

/// The error a forward returns from [`Cutter::cut`] when a group was refused —
/// it unwinds the forward; [`DecodeGraph::capture`] reports the refusal itself.
#[cfg(feature = "candle-cuda")]
pub(crate) const GROUP_REFUSED: &str = "a CUDA graph group was refused";

/// Layers per graph group: the card waits only for the FIRST group to be
/// recorded, then runs each group while the next is recorded. Recording a 7B
/// step whole took 4.5 ms of a 20.8 ms token, all of it with the card idle.
/// Two was best or tied on every model measured (RTX 3070 Laptop, 2026-09-30,
/// tok/s by layers per group 1 / 2 / 4 / whole step): TinyLlama 226 / 228 /
/// 220, Llama 3.2 3B 105 / 106 / 103, Qwen2.5-Coder-7B 56.6 / 56.7 / 56.1 /
/// 47.3, Llama 3.1 8B 55.0 / 54.9 / 54.7. `SWARMLLM_CUDA_GRAPH_GROUP=N` sets
/// it; `0` records the step as one graph.
pub(crate) fn group_layers() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        match std::env::var("SWARMLLM_CUDA_GRAPH_GROUP")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
        {
            Some(0) => usize::MAX,
            Some(n) => n,
            None => 2,
        }
    })
}

/// Handed to a forward being captured: [`Cutter::cut`] closes the group
/// recorded so far, launches it, and begins the next.
pub(crate) struct Cutter<'a> {
    #[cfg(feature = "candle-cuda")]
    session: cuda::Session<'a>,
    #[cfg(not(feature = "candle-cuda"))]
    _never: std::marker::PhantomData<&'a ()>,
}

impl Cutter<'_> {
    /// Launch what has been recorded and begin recording the rest. Everything
    /// the rest reads that the launched part made must already have been
    /// copied into memory made OUTSIDE the capture ([`DecodeGraph::boundaries`]).
    /// An `Err` (`GROUP_REFUSED`) means stop the forward.
    pub(crate) fn cut(&mut self) -> Result<(), SwarmError> {
        // Rows a norm of this group quantized for its products are this
        // group's memory: never read, nor freed, by the next.
        crate::inference::residual_norm::q8_rows::forget();
        let began = std::time::Instant::now();
        #[cfg(feature = "candle-cuda")]
        let cut = self.session.cut();
        #[cfg(not(feature = "candle-cuda"))]
        let cut = Ok(());
        crate::inference::prof::add(
            crate::inference::prof::Stage::GraphGroups,
            began.elapsed().as_nanos() as u64,
        );
        cut
    }
}

/// Whether a model's decode steps are captured — decided at its first decode
/// step, once, because nothing it depends on changes while a model is loaded.
#[derive(Default)]
pub(crate) enum DecodeGraphSlot {
    #[default]
    Unchecked,
    Off,
    On(Box<DecodeGraph>),
}

impl DecodeGraphSlot {
    /// `model_says_no` is the model's own reason, if it has one (a layer type
    /// the capture has not been checked on, a card/processor split).
    pub(crate) fn decide(device: &Device, model_says_no: Option<&'static str>) -> Self {
        if !requested() {
            return Self::Off;
        }
        match model_says_no.or_else(|| device_says_no(device)) {
            Some(reason) => {
                tracing::info!(reason, "DIAG: decode steps on this model stay uncaptured");
                Self::Off
            }
            None => {
                tracing::info!(
                    off_switch = "SWARMLLM_CUDA_GRAPH=0",
                    "DIAG: decode steps on this model go to the card as one CUDA graph"
                );
                Self::On(Box::default())
            }
        }
    }
}

/// Hand the card memory graphs hold between steps back to the driver, once a
/// worker has been idle (`model_worker::hand_back_idle_card_memory`, beside the
/// memory pool's own trim). Graph allocations come from a pool of their own that
/// `cuda_pool::trim` never touches; each group's graph keeps its step's
/// temporaries mapped so the next launch need not map them again. Returns the
/// megabytes held before and after, or `None` off a card / when the driver
/// will not say. The caller has synchronised, so no graph is running.
pub(crate) fn trim_idle_graph_memory(device: &Device) -> Option<(u64, u64)> {
    #[cfg(feature = "candle-cuda")]
    if let Device::Cuda(dev) = device {
        return cuda::trim_graph_memory(dev);
    }
    let _ = device;
    None
}

/// The card memory CUDA graphs hold reserved right now, in megabytes — what a
/// refusal for memory says beside the caches' figures, since the budget is
/// read from the card's free memory and graph allocations come from a pool of
/// their own. `None` off a card or where the driver will not say.
pub(crate) fn graph_memory_reserved_mb(device: &Device) -> Option<u64> {
    #[cfg(feature = "candle-cuda")]
    if let Device::Cuda(dev) = device {
        return cuda::graph_reserved(dev.cuda_stream().context().cu_device()).map(|b| b >> 20);
    }
    let _ = device;
    None
}

/// The graphics card to one test at a time (FUTURE_WORK #500): every test
/// that opens the card takes this first, for its whole run. At two test
/// threads six card tests failed together that each pass alone — the graph
/// recording tests and one reading what the card's memory pool holds
/// (`~/swarmllm-gate/deep/suite1127/`, 2026-11-27). Each test's `CudaDevice`
/// has a stream of its own (gotcha #1118) and a capture is thread-local, so
/// what they share is process-wide: this module's statics, and the card's
/// memory pool — one a process, so the memory test read another card test's
/// allocations as its own (512-544 MB beside one unlocked test, 3 runs of 3).
/// The rest of the suite still runs in parallel. A test that panicked holding it hands it on
/// (the poisoned lock is taken anyway): its failure is its own. Guard:
/// `tests::every_card_test_has_the_card_to_itself`.
/// Prior art: the `serial_test` crate serialises the tests sharing one
/// resource; Bazel's test sandbox keeps tests off the machine's hardware.
#[cfg(test)]
pub(crate) fn card_to_itself() -> std::sync::MutexGuard<'static, ()> {
    static CARD: std::sync::Mutex<()> = std::sync::Mutex::new(());
    CARD.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn device_says_no(device: &Device) -> Option<&'static str> {
    #[cfg(feature = "candle-cuda")]
    if let Device::Cuda(dev) = device {
        return cuda::device_says_no(dev);
    }
    let _ = device;
    Some("not on a graphics card")
}

/// Why a capture was thrown away. `kind` is fixed so the first of each is
/// logged once at info; `detail` goes to debug every time.
#[derive(Debug)]
pub(crate) struct Refusal {
    pub(crate) kind: &'static str,
    pub(crate) detail: String,
}

/// What a launched capture did: whether every group's graph was updated in
/// place, and — for each existing graph the driver would NOT update — why: its
/// result code and the type of the node it named (`cuGraphExecUpdate`'s
/// `resultInfo`), as one line. A group with no graph yet is built without a
/// refusal. Logged once per kind, so the next churn names its cause.
type Launched = (bool, Vec<String>);

/// One number of positions' run of rebuilds, and its rest.
#[derive(Default)]
struct Churn {
    /// The last [`CHURN_WINDOW`] launches, newest in the lowest bit: 1 where at
    /// least one group's update was refused.
    recent: u8,
    /// Launches in a row with no refused update.
    clean_in_a_row: u32,
    /// Steps still to run the ordinary way before capture is tried again.
    rest_left: u32,
    /// How many rests it has taken — doubles the next.
    rests: u32,
    /// The last [`SHARE_WINDOW`] launches, newest in the lowest bit: 1 where a
    /// group was rebuilt — the share a graph's cost is weighed at.
    share_bits: u64,
    /// Launches counted into `share_bits`, up to the window.
    share_seen: u32,
    /// Steps of this many positions on the card's timeline (`cuda::StepClock`):
    /// run the ordinary way while resting, launched with every group updated,
    /// launched with a group rebuilt.
    ordinary_ms: RecentMedian,
    updated_ms: RecentMedian,
    rebuilt_ms: RecentMedian,
    /// Said once: rebuilt often, and still faster as a graph.
    told_still_pays: bool,
    /// The rest is the card refusing a capture memory
    /// ([`DecodeGraph::rest_after_running_out`]): its timings cannot end it,
    /// since a graph's speed says nothing of whether the card has the room.
    out_of_memory: bool,
    /// The last [`CHURN_WINDOW`] captures tried, newest in the lowest bit: 1
    /// where the card refused it memory ([`rests_after_a_memory_refusal`]).
    refused_memory: u8,
}

/// What a graph of one number of positions measurably costs a step, rebuilds
/// counted, against the same step run the ordinary way.
#[derive(Clone, Copy, Debug)]
struct Weighed {
    rebuilt_share: f64,
    graph_ms: f64,
    ordinary_ms: f64,
}

impl Weighed {
    fn graph_pays(&self) -> bool {
        self.graph_ms < self.ordinary_ms
    }
}

impl Churn {
    /// `None` until a step of each kind has been timed — then the count alone
    /// decides, as before any of this was measured.
    fn weighed(&self) -> Option<Weighed> {
        let ordinary_ms = self.ordinary_ms.median()?;
        let rebuilt = self.rebuilt_ms.median()?;
        let updated = self.updated_ms.median()?;
        let rebuilt_share = f64::from(self.share_bits.count_ones())
            / f64::from(self.share_seen.clamp(1, SHARE_WINDOW));
        Some(Weighed {
            rebuilt_share,
            graph_ms: rebuilt_share * rebuilt + (1.0 - rebuilt_share) * updated,
            ordinary_ms,
        })
    }

    /// The weighing as one phrase for a log line, or the figures it still lacks.
    fn figures(&self) -> String {
        match self.weighed() {
            Some(w) => format!(
                "a graph {:.1} ms a step with {:.2} of launches rebuilt, the ordinary way {:.1}",
                w.graph_ms, w.rebuilt_share, w.ordinary_ms
            ),
            None => {
                let missing: Vec<&str> = [
                    ("ordinary", &self.ordinary_ms),
                    ("updated", &self.updated_ms),
                    ("rebuilt", &self.rebuilt_ms),
                ]
                .into_iter()
                .filter(|(_, m)| m.is_empty())
                .map(|(name, _)| name)
                .collect();
                format!("not weighed: no {} step timed yet", missing.join(" / "))
            }
        }
    }
}

/// How a timed step ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StepRan {
    /// The ordinary way, held back by its rest alone.
    Ordinary,
    /// Launched, every group's graph updated in place.
    Updated,
    /// Launched, at least one group's graph built afresh after the driver
    /// refused to update it.
    Rebuilt,
}

/// Where a step began on the card's timeline ([`DecodeGraph::begin_step`]),
/// handed to whichever of [`DecodeGraph::capture`] and
/// [`DecodeGraph::note_uncaptured`] the step ends in.
#[must_use]
pub(crate) struct StepBegun {
    timed: bool,
}

#[derive(Default)]
struct Stats {
    launched: u64,
    updated: u64,
    instantiated: u64,
    uncaptured: u64,
    /// Ordinary steps that were the first of their shape: they ran to learn
    /// the output a capture records into, and the next of the shape captures.
    first_of_shape: u64,
    /// Ordinary steps of a shape that has its graph, run so because the step
    /// could not be captured YET ([`DecodeGraph::note_not_ready`]).
    not_ready: u64,
    refused: u64,
    /// Launches where the driver refused to update an existing graph.
    rebuilt: u64,
    /// Rests begun ([`REBUILDS_BEFORE_RESTING`]).
    rested: u64,
    /// Rests the shape's measured costs declined, or ended early.
    rests_declined: u64,
    /// Shapes whose graphs were destroyed to keep the process under what the
    /// card refused a capture at ([`DecodeGraph::shed_cold_shapes`]).
    shed: u64,
    /// Ordinary steps of a shape with no graph yet, which a reply left to the
    /// idle recording ([`DecodeGraph::may_make_graph`]).
    left_to_the_recording: u64,
    update_refusals_seen: Vec<String>,
    /// Host time from the start of a capture to its launch, summed over the
    /// launched ones. The card waits for all of it — a graph starts nothing
    /// until the step is recorded — so it is the cost to set against the
    /// submissions the graph saves.
    recording: Duration,
    reasons_seen: Vec<&'static str>,
    reported_at: Option<Instant>,
}

/// One model's decode graph: the instantiated graph every capture updates,
/// and what the caller needs to decide whether a step may be captured.
#[derive(Default)]
pub(crate) struct DecodeGraph {
    /// The instantiated graphs of each layer GROUP ([`group_layers`]), per
    /// [`StepShape`]: the same group covers the same layers every token, so
    /// each updates in place. Keyed by the shape because a speculative check
    /// of 3 runs other kernels than a step of 1, and a tree level of 8 other
    /// kernels than a chain check of 8 — one shared graph would be rebuilt
    /// every time a round alternated between them. A group keeps up to
    /// [`topologies_a_group`] graphs, one a TOPOLOGY its captures have had
    /// (`cuda::GroupGraphs`, #524).
    #[cfg(feature = "candle-cuda")]
    execs: HashMap<StepShape, Vec<cuda::GroupGraphs>>,
    /// Every shape's graphs in ONE list a group, where [`execs_across_shapes`]
    /// (then `execs` stays empty).
    #[cfg(feature = "candle-cuda")]
    across_shapes: Vec<cuda::GroupGraphs>,
    /// The shapes captured into `across_shapes` at least once.
    made_across: std::collections::HashSet<StepShape>,
    /// Where the residual stream crosses from one group's graph to the next,
    /// per number of positions: made OUTSIDE every capture and reused every
    /// token (two, alternating, so a group never writes the buffer its own
    /// first layer read). Only clones are handed out, so no drop inside a
    /// capture frees them.
    boundaries: HashMap<usize, [Tensor; 2]>,
    /// Each conversation's last decode position. A capture needs the step
    /// before it to have run the ordinary way: that step allocated whatever a
    /// conversation's first decode step allocates, loaded every kernel module
    /// the step uses, and left the output shape in `templates`.
    last_step: HashMap<String, usize>,
    /// The output's shape and type, by (`all_positions`, shape) — the
    /// tensor a capture copies its result into has to exist before the capture
    /// starts.
    templates: HashMap<(bool, StepShape), (Vec<usize>, DType)>,
    /// Refusals that were the capture's fault, per [`StepShape`] — see
    /// [`DEFECTS_BEFORE_GIVING_UP`]. Per shape because a defect of the
    /// several-position check (22 host copies, 2026-09-30) said nothing about
    /// the one-position step, and giving the whole model up threw away the
    /// decode graphs with it.
    defects: HashMap<StepShape, u32>,
    /// Rebuilds and rests, per [`StepShape`] — see
    /// [`REBUILDS_BEFORE_RESTING`]. Per shape for the same reason as
    /// `defects`: the checks churned while the one-position step updated.
    churn: HashMap<StepShape, Churn>,
    stats: Stats,
    /// Set once every check width a reply may ask for has been recorded while
    /// the worker had nothing to do, or tried and could not be
    /// (`model_worker::warm_check_widths`): none is tried again for this load.
    widths_recorded: bool,
    /// True while that recording runs ([`Self::set_recording`]): its forwards
    /// are the only ones that make a graph before it is done.
    recording: bool,
    /// Shapes a reply has left to the recording, each said once.
    left_shapes: std::collections::HashSet<StepShape>,
    /// Each shape's last launch on the process's clock ([`LAUNCHES`]): the
    /// shapes [`Self::shed_cold_shapes`] gives up first are those launched
    /// longest ago, and one recorded ahead and never launched before those.
    launched_at: HashMap<StepShape, u64>,
    /// Times steps on the card (`cuda::StepClock`); made at the first step, never
    /// again once the driver would not make its events.
    #[cfg(feature = "candle-cuda")]
    clock: Option<cuda::StepClock>,
    #[cfg(feature = "candle-cuda")]
    clock_unavailable: bool,
}

impl DecodeGraph {
    /// Record a decode step at `index_pos`; true when this conversation has
    /// already taken a decode step here. That step is the one that allocated
    /// what a conversation's first step allocates, shed a hydrated snapshot's
    /// mirror, and loaded every kernel module a step uses; a later step at ANY
    /// position — after a rejected guess cut the cache back, or after a
    /// several-position pass moved it on — has none of that left to do, and
    /// the caller still checks every KV buffer holds the new position. Requiring
    /// the very next position turned every speculation round's first step into
    /// an uncaptured one (2026-09-30).
    pub(crate) fn follows_previous_step(&mut self, request_id: &str, index_pos: usize) -> bool {
        if let Some(last) = self.last_step.get_mut(request_id) {
            *last = index_pos;
            return true;
        }
        if self.last_step.len() >= LAST_STEP_CAPACITY {
            self.last_step.clear();
        }
        self.last_step.insert(request_id.to_string(), index_pos);
        false
    }

    /// Captures launched and refused so far — what a test reads to know a
    /// step it ran was captured (a card test's).
    #[cfg(all(test, feature = "candle-cuda"))]
    pub(crate) fn launches(&self) -> (u64, u64) {
        (self.stats.launched, self.stats.refused)
    }

    /// Captures that made their graph (instantiated it, or rebuilt one the
    /// driver would not update) and captures updated in place — what a card
    /// test reads to know a step's graph stays the same graph.
    #[cfg(all(test, feature = "candle-cuda"))]
    pub(crate) fn made_and_updated(&self) -> (u64, u64) {
        (self.stats.instantiated, self.stats.updated)
    }

    /// Test only (`docs/plans/level_replay.md` Stage 0 (b)): launch the graphs
    /// `shape`'s last capture made `times` more times, unchanged, in their
    /// recorded order — a replayed step's floor. Answers the milliseconds one
    /// launch of them all took on the card (synchronized either side) and the
    /// host's share of it (the launch calls alone). The caller holds every
    /// buffer the step read: called from the capture's own call site.
    #[cfg(all(test, feature = "candle-cuda"))]
    pub(crate) fn relaunch(
        &self,
        device: &Device,
        shape: StepShape,
        times: usize,
    ) -> Result<(f64, f64), String> {
        let Device::Cuda(dev) = device else {
            return Err("not on a card".into());
        };
        // Across shapes each group's first graph is the one the last capture
        // updated — this shape's, right after its capture.
        let execs = if execs_across_shapes() {
            self.made_across
                .contains(&shape)
                .then_some(&self.across_shapes)
        } else {
            self.execs.get(&shape)
        }
        .ok_or("no graph of this shape")?;
        cuda::relaunch(dev, execs, times)
    }

    /// Forwards that cost more than their shape will from now on: the first
    /// of a shape (run the ordinary way so a capture knows its output), one
    /// that made a graph — instantiated it, or rebuilt one the driver would
    /// not update — a refused capture, and one not ready to be captured
    /// ([`Self::note_not_ready`]). A Qwen3.5-4B check that made its graph took
    /// 259-277 ms against 16-30 replayed (2026-10-25), so a caller pricing its
    /// next forward leaves these out (`model_worker::LocalSpec`).
    pub(crate) fn one_off_forwards(&self) -> u64 {
        self.stats.first_of_shape
            + self.stats.not_ready
            + self.stats.instantiated
            + self.stats.refused
    }

    /// Whether forwards of `shape` have their graph: every group of it
    /// instantiated, so the next is only updated in place.
    pub(crate) fn has_graph(&self, shape: StepShape) -> bool {
        #[cfg(feature = "candle-cuda")]
        {
            let made = |groups: &Vec<cuda::GroupGraphs>| {
                !groups.is_empty() && groups.iter().all(|kept| !kept.is_empty())
            };
            if execs_across_shapes() {
                return self.made_across.contains(&shape) && made(&self.across_shapes);
            }
            self.execs.get(&shape).is_some_and(made)
        }
        #[cfg(not(feature = "candle-cuda"))]
        {
            let _ = shape;
            false
        }
    }

    /// Whether the widths a reply may ask for were recorded ahead (or tried).
    pub(crate) fn widths_recorded(&self) -> bool {
        self.widths_recorded
    }

    pub(crate) fn note_widths_recorded(&mut self) {
        self.widths_recorded = true;
    }

    /// Whether a forward of `shape` may capture now — for a shape with no
    /// graph, MAKE one (FUTURE_WORK #357 (d)). A graph it has is updated in
    /// place. A new one is made only by the idle recording
    /// (`model_worker::record_check_widths`, while [`Self::set_recording`]),
    /// after it, or where none will come (`recorded_ahead` false: off a card,
    /// a split's later segment, `SWARMLLM_CUDA_GRAPH_WARM=0`). Before it a
    /// reply runs such a shape the ordinary way: a worker asked back to back,
    /// or for its first reply after a load, is never idle, so its replies made
    /// every graph, and under WSL2 making one cost 0.1-9.8 s (the 7B on the
    /// RTX 3070, v0.3.299: every reply that made a chain width's graph decoded
    /// at 10-24 tok/s against 67-70, #357 (d)), where an ordinary step is only
    /// ~8% slower than its graph (60-64 tok/s). Prior art: vLLM captures every size before it
    /// serves and pads a batch up to a captured size rather than capture
    /// mid-serving; SGLang records target and draft graphs at start-up.
    /// A/B `SWARMLLM_CUDA_GRAPH_MADE=in-replies`.
    pub(crate) fn may_make_graph(&self, shape: StepShape, recorded_ahead: bool) -> bool {
        self.has_graph(shape)
            || self.recording
            || self.widths_recorded
            || !recorded_ahead
            || graphs_made_in_replies()
    }

    /// The idle recording begins (`true`) or ends.
    pub(crate) fn set_recording(&mut self, on: bool) {
        self.recording = on;
    }

    /// A reply's forward of `shape`, run the ordinary way to leave its graph to
    /// the idle recording ([`Self::may_make_graph`]). Not a one-off: it costs
    /// what an ordinary forward does, and a price may learn from it.
    pub(crate) fn note_left_to_the_recording(&mut self, shape: StepShape) {
        self.stats.left_to_the_recording += 1;
        if self.left_shapes.insert(shape) {
            one_off(
                shape,
                None,
                "a reply makes no graph: the idle recording will",
            );
        }
    }

    /// A step of a shape that has its graph, run the ordinary way because it
    /// could not be captured yet: a conversation's first decode step, or one
    /// whose caches must grow first — a KV buffer, or the buffers a check of
    /// a model with recurrent state keeps its rows in for a rewind
    /// (`SsmState::holds_a_step_to`), made by a conversation's first check.
    /// That first check of Qwen3.5-0.8B took 28.8 ms against 12.3 for the
    /// next of its width (2026-10-25); priced as a check, it told the local
    /// guess count that checking never pays.
    pub(crate) fn note_not_ready(&mut self, shape: StepShape, all_positions: bool) {
        self.stats.not_ready += 1;
        one_off(
            shape,
            Some(all_positions),
            "not ready: a cache must grow first",
        );
    }

    /// True when forwards of `positions` are not to be captured now: they were
    /// refused often enough, for reasons of the program's making, to be given
    /// up for good — or their graphs kept having to be rebuilt and they are
    /// resting ([`REBUILDS_BEFORE_RESTING`]).
    pub(crate) fn declines(&self, shape: StepShape) -> bool {
        self.defects.get(&shape).copied().unwrap_or(0) >= DEFECTS_BEFORE_GIVING_UP
            || self.resting(shape)
    }

    fn resting(&self, shape: StepShape) -> bool {
        self.churn.get(&shape).is_some_and(|c| c.rest_left > 0)
    }

    /// Begin a step of `shape`: first read the previous step's time if the
    /// card has finished it — never waiting for it — then mark where this one
    /// begins on the card's timeline. Only a shape with something to weigh is
    /// timed — rebuilt within [`SHARE_WINDOW`] launches, or resting — since
    /// every event is a driver call, the thing a graph exists to save. The
    /// answer goes to whichever of [`Self::capture`] and
    /// [`Self::note_uncaptured`] the step ends in.
    pub(crate) fn begin_step(&mut self, device: &Device, shape: StepShape) -> StepBegun {
        for (timed_positions, ran, ms) in self.finished_steps() {
            self.record_step_ms(timed_positions, ran, ms);
        }
        let weighing = self
            .churn
            .get(&shape)
            .is_some_and(|c| c.share_bits != 0 || c.rest_left > 0);
        StepBegun {
            timed: weighing && self.start_clock(device),
        }
    }

    /// Every timed step the card has finished since the last look.
    fn finished_steps(&mut self) -> Vec<(StepShape, StepRan, f64)> {
        #[cfg(feature = "candle-cuda")]
        {
            self.clock
                .as_mut()
                .map(cuda::StepClock::take_finished)
                .unwrap_or_default()
        }
        #[cfg(not(feature = "candle-cuda"))]
        {
            Vec::new()
        }
    }

    /// Mark where a step begins: false off a card, or when the driver will not.
    fn start_clock(&mut self, device: &Device) -> bool {
        #[cfg(feature = "candle-cuda")]
        if let Device::Cuda(dev) = device {
            if self.clock.is_none() && !self.clock_unavailable {
                self.clock = cuda::StepClock::new(dev);
                self.clock_unavailable = self.clock.is_none();
            }
            return self.clock.as_mut().is_some_and(cuda::StepClock::start);
        }
        let _ = device;
        false
    }

    /// Mark where a step ended, when it is one the weighing reads (`ran`).
    fn end_step(&mut self, began: StepBegun, shape: StepShape, ran: Option<StepRan>) {
        let Some(ran) = ran.filter(|_| began.timed) else {
            return;
        };
        #[cfg(feature = "candle-cuda")]
        if let Some(clock) = self.clock.as_mut() {
            clock.stop(shape, ran);
        }
        let _ = (shape, ran);
    }

    fn record_step_ms(&mut self, shape: StepShape, ran: StepRan, ms: f64) {
        let churn = self.churn.entry(shape).or_default();
        match ran {
            StepRan::Ordinary => churn.ordinary_ms.record(ms),
            StepRan::Updated => churn.updated_ms.record(ms),
            StepRan::Rebuilt => churn.rebuilt_ms.record(ms),
        }
    }

    /// The two boundary buffers for a `[1, positions, hidden]` residual
    /// stream, made on first use — which must be OUTSIDE a capture, so the
    /// caller asks before it begins one.
    pub(crate) fn boundaries(
        &mut self,
        device: &Device,
        positions: usize,
        hidden: usize,
    ) -> Result<[Tensor; 2], SwarmError> {
        // Kept for the model's life and first made inside a forward: from the
        // caches' own pool on a card (#367 (d)), so they pin no chunk of the
        // forward's freed scratch.
        let make = || {
            candle_core::long_lived::allocating_long_lived(|| {
                Tensor::zeros((1, positions, hidden), DType::F32, device)
            })
            .map_err(SwarmError::internal)
        };
        match self.boundaries.entry(positions) {
            std::collections::hash_map::Entry::Occupied(e) => Ok(e.get().clone()),
            std::collections::hash_map::Entry::Vacant(e) => {
                Ok(e.insert([make()?, make()?]).clone())
            }
        }
    }

    pub(crate) fn template(
        &self,
        all_positions: bool,
        shape: StepShape,
    ) -> Option<&(Vec<usize>, DType)> {
        self.templates.get(&(all_positions, shape))
    }

    /// A step that ran the ordinary way: remember its output's shape, and count
    /// it off a rest. `could_capture` says every other condition for a capture
    /// held; such a step during a rest is timed — the figure a graph is weighed
    /// against (a conversation's first step, or one that grows a KV buffer, does
    /// more than a step). Once [`SAMPLES_TO_JUDGE`] have been, a rest the
    /// figures show is a loss ends, and does not count towards the next one's
    /// length.
    pub(crate) fn note_uncaptured(
        &mut self,
        all_positions: bool,
        shape: StepShape,
        out: &Tensor,
        began: StepBegun,
        could_capture: bool,
    ) {
        let timed = could_capture && self.resting(shape);
        self.end_step(began, shape, timed.then_some(StepRan::Ordinary));
        let first = self
            .templates
            .insert((all_positions, shape), (out.dims().to_vec(), out.dtype()))
            .is_none();
        self.stats.first_of_shape += u64::from(first);
        if first {
            one_off(shape, Some(all_positions), "first of its shape");
        }
        if let Some(churn) = self.churn.get_mut(&shape) {
            if churn.rest_left > 0 {
                churn.rest_left -= 1;
                let weighed = (rest_weighs_cost()
                    && !churn.out_of_memory
                    && churn.ordinary_ms.len() >= SAMPLES_TO_JUDGE)
                    .then(|| churn.weighed())
                    .flatten()
                    .filter(Weighed::graph_pays);
                if let Some(w) = weighed {
                    churn.rest_left = 0;
                    churn.rests = churn.rests.saturating_sub(1);
                    self.stats.rests_declined += 1;
                    tracing::info!(
                        positions = %shape,
                        rebuilt_share = format!("{:.2}", w.rebuilt_share),
                        graph_ms = format!("{:.1}", w.graph_ms),
                        ordinary_ms = format!("{:.1}", w.ordinary_ms),
                        "DIAG: decode graph: faster as a graph even with its rebuilds — \
                         capturing again"
                    );
                }
            }
        }
        self.stats.uncaptured += 1;
        self.report();
    }

    /// A launched capture: count its rebuilds, and put its shape
    /// to rest once the driver has refused to update it
    /// [`REBUILDS_BEFORE_RESTING`] times among its last [`CHURN_WINDOW`] launches.
    fn note_launched(&mut self, shape: StepShape, refused_updates: &[String]) {
        let churn = self.churn.entry(shape).or_default();
        let rebuilt = !refused_updates.is_empty();
        let window = (1u16 << CHURN_WINDOW) - 1;
        churn.recent = (((u16::from(churn.recent) << 1) | u16::from(rebuilt)) & window) as u8;
        churn.share_bits = (churn.share_bits << 1) | u64::from(rebuilt);
        churn.share_seen = churn.share_seen.saturating_add(1).min(SHARE_WINDOW);
        churn.out_of_memory = false;
        churn.refused_memory = ((u16::from(churn.refused_memory) << 1) & window) as u8;
        if !rebuilt {
            churn.clean_in_a_row += 1;
            if churn.clean_in_a_row >= CLEAN_LAUNCHES_TO_FORGET {
                churn.rests = 0;
            }
            return;
        }
        churn.clean_in_a_row = 0;
        self.stats.rebuilt += 1;
        for refused in refused_updates {
            if !self.stats.update_refusals_seen.contains(refused) {
                tracing::info!(
                    positions = %shape,
                    why = %refused,
                    "DIAG: decode graph could not be updated in place — rebuilt (first of this kind)"
                );
                self.stats.update_refusals_seen.push(refused.clone());
            }
        }
        if churn.recent.count_ones() < REBUILDS_BEFORE_RESTING {
            return;
        }
        // Rebuilt often — but a rest only pays where a step the ordinary way is
        // cheaper than a graph with its rebuilds counted.
        if let Some(w) = rest_weighs_cost()
            .then(|| churn.weighed())
            .flatten()
            .filter(Weighed::graph_pays)
        {
            self.stats.rests_declined += 1;
            if !churn.told_still_pays {
                churn.told_still_pays = true;
                tracing::info!(
                    positions = %shape,
                    rebuilt_share = format!("{:.2}", w.rebuilt_share),
                    graph_ms = format!("{:.1}", w.graph_ms),
                    ordinary_ms = format!("{:.1}", w.ordinary_ms),
                    "DIAG: decode graph: rebuilt often, and still faster as a graph — \
                     no rest"
                );
            }
            return;
        }
        churn.recent = 0;
        churn.rest_left = REST_STEPS << churn.rests.min(4);
        churn.rests += 1;
        self.stats.rested += 1;
        if churn.rests == 1 {
            tracing::info!(
                positions = %shape,
                rest_steps = churn.rest_left,
                figures = %churn.figures(),
                "DIAG: decode graph: forwards of this shape keep being rebuilt — they \
                 run the ordinary way for a while, then capture is tried again"
            );
        } else {
            tracing::debug!(
                positions = %shape,
                rest_steps = churn.rest_left,
                rests = churn.rests,
                figures = %churn.figures(),
                "DIAG: decode graph: still rebuilt every launch — resting again"
            );
        }
    }

    /// Capture `forward` on `device`'s stream and launch it — in GROUPS: each
    /// [`Cutter::cut`] the forward makes ends the group recorded so far,
    /// updates (or builds) that group's graph and launches it, and begins the
    /// next, so the card runs one group while the next is recorded. A forward
    /// that never cuts is one graph. On `Ok` the step's work is queued on the
    /// stream exactly as if issued op by op. On `Err`, groups launched before
    /// the refusal HAVE run (their layers wrote this position's KV), nothing
    /// after it will, and the caller must undo what `forward` did on the host
    /// and run the step the ordinary way — which rewrites the same positions.
    pub(crate) fn capture(
        &mut self,
        device: &Device,
        shape: StepShape,
        began: StepBegun,
        forward: impl FnOnce(&mut Cutter<'_>) -> Result<(), SwarmError>,
    ) -> Result<(), Refusal> {
        let started = Instant::now();
        self.shed_before_capture(shape);
        #[cfg(feature = "candle-cuda")]
        let outcome = match device {
            Device::Cuda(dev) => {
                let groups = if execs_across_shapes() {
                    &mut self.across_shapes
                } else {
                    self.execs.entry(shape).or_default()
                };
                cuda::capture_in_groups(dev, groups, forward)
            }
            _ => Err(Refusal {
                kind: "not on a graphics card",
                detail: String::new(),
            }),
        };
        #[cfg(not(feature = "candle-cuda"))]
        let outcome: Result<Launched, Refusal> = {
            let _ = (
                device,
                shape,
                forward,
                Cutter {
                    _never: std::marker::PhantomData,
                },
            );
            Err(Refusal {
                kind: "built without CUDA",
                detail: String::new(),
            })
        };
        // A first build and a refusal are no step of either kind.
        let ran = match &outcome {
            Ok((true, _)) => Some(StepRan::Updated),
            Ok((false, refused)) if !refused.is_empty() => Some(StepRan::Rebuilt),
            _ => None,
        };
        self.end_step(began, shape, ran);
        match &outcome {
            Ok((all_updated, refused_updates)) => {
                if execs_across_shapes() {
                    self.made_across.insert(shape);
                }
                self.stats.launched += 1;
                self.stats.recording += started.elapsed();
                // The idle recording's launches stamp nothing: a shape only it
                // launched is one no reply has asked for yet, shed first.
                if !self.recording {
                    self.launched_at.insert(
                        shape,
                        LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1,
                    );
                }
                if *all_updated {
                    self.stats.updated += 1;
                } else {
                    self.stats.instantiated += 1;
                    one_off(
                        shape,
                        None,
                        if refused_updates.is_empty() {
                            "graph made"
                        } else {
                            "graph rebuilt: the driver refused to update it"
                        },
                    );
                }
                self.note_launched(shape, refused_updates);
            }
            Err(refusal) => self.note_refused(shape, refusal),
        }
        self.report();
        outcome.map(|_| ())
    }

    /// A capture refused (`capture`'s error): counted a one-off, a refusal the
    /// card made for memory sheds graphs ([`Self::after_running_out`]), one of
    /// the program's making counts towards giving the shape up
    /// ([`DEFECTS_BEFORE_GIVING_UP`]), and each kind is said once at info.
    fn note_refused(&mut self, shape: StepShape, refusal: &Refusal) {
        self.stats.refused += 1;
        one_off(shape, None, refusal.kind);
        if refusal.kind == FORWARD_FAILED && refusal.detail.contains("OUT_OF_MEMORY") {
            self.after_running_out(shape);
        } else if refusal.kind != FORWARD_FAILED {
            let defects = self.defects.entry(shape).or_insert(0);
            *defects += 1;
            if *defects == DEFECTS_BEFORE_GIVING_UP {
                tracing::warn!(
                    positions = %shape,
                    refused = self.stats.refused,
                    kinds = ?self.stats.reasons_seen,
                    last = refusal.kind,
                    "decode graph: this model's forwards of this shape kept \
                     being refused — they run the ordinary way from now on"
                );
            }
        }
        if self.stats.reasons_seen.contains(&refusal.kind) {
            tracing::debug!(kind = refusal.kind, detail = %refusal.detail,
                "DIAG: decode graph capture refused — step ran uncaptured");
        } else {
            self.stats.reasons_seen.push(refusal.kind);
            tracing::info!(kind = refusal.kind, detail = %refusal.detail,
                "DIAG: decode graph capture refused — step ran uncaptured (first of this kind)");
        }
    }

    /// A capture the card refused memory for (`CUDA_ERROR_OUT_OF_MEMORY` inside
    /// it). What runs out is the room the process's GRAPHS hold, not the
    /// card's memory: CUDA gives each graph its own addresses for the
    /// allocations captured into it, held while the graph lives ("CUDA assigns
    /// virtual addresses for the graph allocation at node creation time"; "different
    /// graphs can map the same physical memory to their unique virtual
    /// addresses", CUDA Programming Guide § Graph Memory Nodes). On the RTX 3070
    /// under WSL2 a Qwen2.5-7B's recording left 460 graphs alive holding 18,173
    /// allocation nodes, and the next capture was refused with 1,323 MB free and
    /// 32 MB of graph memory mapped; one graph a step (33 alive) was never
    /// refused (2026-12-03). And every step captures afresh, so once one is
    /// refused they all are — every shape, the sibling's guesses too: 10-13 a
    /// reply set on the release check's document prompt.
    ///
    /// So the process keeps fewer graphs: [`ALIVE_AT_REFUSAL`] takes the count
    /// alive now, this model sheds its coldest shapes below
    /// [`KEEP_AFTER_REFUSAL`] of it ([`Self::shed_cold_shapes`]) and every model
    /// of the process does the same before its next capture
    /// ([`Self::shed_before_capture`]) — a sibling's refusal is answered by
    /// the shapes of the model it guesses for, before its next guess
    /// ([`Self::shed_for_the_process`]). The refused shape captures again at
    /// its next step; it rests ([`Self::rest_after_running_out`]) only as
    /// [`rests_after_a_memory_refusal`] says — refused while the process
    /// already held no more than it keeps, or a third time in its last
    /// [`CHURN_WINDOW`] tries. llama.cpp likewise drops graphs unused for 10 s
    /// (`ggml_backend_cuda_context::cuda_graph`). Prior art: PyTorch's caching allocator
    /// answers a refusal by freeing what it caches and asking once more
    /// (`CUDACachingAllocator.cpp`); llama.cpp and PyTorch capture over memory
    /// allocated before the capture, so their graphs hold no allocation of
    /// their own. A/B `SWARMLLM_CUDA_GRAPH_SHED=0`: rest at once, keep every graph.
    fn after_running_out(&mut self, shape: StepShape) {
        if !shed_after_running_out() {
            self.rest_after_running_out(shape);
            return;
        }
        let alive = graphs_alive();
        let keep = graphs_to_keep();
        let window = (1u16 << CHURN_WINDOW) - 1;
        let churn = self.churn.entry(shape).or_default();
        churn.refused_memory = (((u16::from(churn.refused_memory) << 1) | 1) & window) as u8;
        let rests = rests_after_a_memory_refusal(churn.refused_memory, alive, keep);
        // Refused above what the process keeps: the graphs' room is what ran
        // out, so the count alive now is the one to keep under.
        let over = keep.map_or(alive > 0, |keep| alive > keep);
        let shed = if over {
            ALIVE_AT_REFUSAL.store(alive, std::sync::atomic::Ordering::Relaxed);
            graphs_to_keep().map_or(0, |keep| self.shed_cold_shapes(keep, Some(shape)))
        } else {
            0
        };
        if rests {
            self.rest_after_running_out(shape);
        }
        tracing::debug!(
            positions = %shape,
            graphs_alive_at_refusal = alive,
            shapes_shed = shed,
            graphs_alive_now = graphs_alive(),
            rests,
            "DIAG: decode graph: the card refused a capture memory — the coldest shapes' \
             graphs shed"
        );
    }

    /// Once the card has refused a capture memory, shed this model's coldest
    /// shapes until the process holds no more than [`graphs_to_keep`] — asked
    /// for a model by the one that captures inside it: the sibling guessing
    /// for it holds one shape, so its refusals are answered by its target's
    /// (`SplitModel::sibling_drafter_mut`, which every use of the sibling goes
    /// through).
    pub(crate) fn shed_for_the_process(&mut self) {
        let Some(keep) = graphs_to_keep().filter(|_| shed_after_running_out()) else {
            return;
        };
        if graphs_alive() > keep {
            let shed = self.shed_cold_shapes(keep, None);
            if shed > 0 {
                tracing::debug!(
                    shapes_shed = shed,
                    graphs_alive_now = graphs_alive(),
                    keep,
                    "DIAG: decode graph: the coldest shapes' graphs shed for a model inside this one"
                );
            }
        }
    }

    /// Before a capture, once the card has refused one memory: shed this
    /// model's coldest shapes until the process holds no more than
    /// [`graphs_to_keep`], counting the groups a shape with no graph yet is
    /// about to make. Without it, only the model that met the refusal would
    /// shed — and the sibling guessing for a model holds one shape.
    fn shed_before_capture(&mut self, shape: StepShape) {
        let Some(keep) = graphs_to_keep().filter(|_| shed_after_running_out()) else {
            return;
        };
        let making = if self.has_graph(shape) {
            0
        } else {
            self.groups_a_shape()
        };
        if graphs_alive() + making > keep {
            let shed = self.shed_cold_shapes(keep.saturating_sub(making), Some(shape));
            if shed > 0 {
                tracing::debug!(
                    positions = %shape,
                    shapes_shed = shed,
                    graphs_alive_now = graphs_alive(),
                    keep,
                    "DIAG: decode graph: the coldest shapes' graphs shed before a capture"
                );
            }
        }
    }

    /// Graphs one shape of this model holds: one a layer group.
    fn groups_a_shape(&self) -> usize {
        #[cfg(feature = "candle-cuda")]
        {
            if execs_across_shapes() {
                return self.across_shapes.len();
            }
            self.execs.values().map(Vec::len).max().unwrap_or(0)
        }
        #[cfg(not(feature = "candle-cuda"))]
        {
            0
        }
    }

    /// Destroy the graphs of this model's coldest shapes ([`shed_order`]) until
    /// the process holds `keep` or fewer; answers how many shapes were shed.
    /// A shed shape is made again by the next capture that needs it — a
    /// capture's cost once, against a refusal at every step.
    fn shed_cold_shapes(&mut self, keep: usize, spare: Option<StepShape>) -> usize {
        #[cfg(feature = "candle-cuda")]
        if execs_across_shapes() {
            let shed = self.shed_across_shapes(keep);
            self.stats.shed += shed as u64;
            return shed;
        }
        let now = LAUNCHES.load(std::sync::atomic::Ordering::Relaxed);
        let order = shed_order(self.shapes_held(), &self.launched_at, spare, now);
        let mut shed = 0;
        for shape in order {
            if graphs_alive() <= keep {
                break;
            }
            shed += usize::from(self.drop_graphs(shape));
        }
        self.stats.shed += shed as u64;
        shed
    }

    /// [`Self::shed_cold_shapes`] where a group's graphs serve every shape
    /// ([`execs_across_shapes`]): no shape owns a graph, so forgetting shapes
    /// would free nothing until the last went — and the shape about to be
    /// captured is spared. Each group keeps only the graph its last capture
    /// updated; if the process still holds more than `keep`, every graph goes
    /// and the next capture makes one a group again. Answers the shapes
    /// forgotten where every graph went, else 1 where the trim destroyed a
    /// graph and 0 where it destroyed none (the callers log a nonzero answer).
    #[cfg(feature = "candle-cuda")]
    fn shed_across_shapes(&mut self, keep: usize) -> usize {
        let held = |groups: &[cuda::GroupGraphs]| groups.iter().map(Vec::len).sum::<usize>();
        let before = held(&self.across_shapes);
        for kept in &mut self.across_shapes {
            kept.truncate(1);
        }
        if graphs_alive() > keep {
            let forgotten = self.made_across.len();
            self.across_shapes.clear();
            self.made_across.clear();
            return forgotten;
        }
        usize::from(held(&self.across_shapes) < before)
    }

    /// The shapes this model holds at least one graph of.
    fn shapes_held(&self) -> Vec<StepShape> {
        #[cfg(feature = "candle-cuda")]
        {
            if execs_across_shapes() {
                return self.made_across.iter().copied().collect();
            }
            self.execs
                .iter()
                .filter(|(_, groups)| groups.iter().any(|kept| !kept.is_empty()))
                .map(|(shape, _)| *shape)
                .collect()
        }
        #[cfg(not(feature = "candle-cuda"))]
        {
            Vec::new()
        }
    }

    /// Destroy every graph of `shape`; one still running is freed by the
    /// driver when it finishes (`cuGraphExecDestroy`).
    fn drop_graphs(&mut self, shape: StepShape) -> bool {
        #[cfg(feature = "candle-cuda")]
        {
            // Across shapes a graph serves every shape of its topology: the
            // shape is forgotten, and the graphs go with the last of them.
            if execs_across_shapes() {
                let had = self.made_across.remove(&shape);
                if self.made_across.is_empty() {
                    self.across_shapes.clear();
                }
                return had;
            }
            self.execs.remove(&shape).is_some()
        }
        #[cfg(not(feature = "candle-cuda"))]
        {
            let _ = shape;
            false
        }
    }

    /// A capture the card refused memory for that shedding does not answer
    /// ([`rests_after_a_memory_refusal`]; at once under
    /// `SWARMLLM_CUDA_GRAPH_SHED=0`): forwards of `shape` rest as a churning
    /// shape's do — the ordinary way for [`REST_STEPS`], doubled at each rest,
    /// then capture is tried again — and the rest runs its length
    /// ([`Churn::out_of_memory`]). Tried every step instead, each refusal cost
    /// a capture and counted the step a one-off, so a reply's guessing never
    /// learned what a check costs and declined nothing: 94 of 94 rounds
    /// one-offs, the sibling's guesses kept where they lost (Qwen2.5-7B + 0.5B,
    /// RTX 3070 under WSL2, 2026-12-03). llama.cpp's CUDA backend likewise
    /// turns graphs off after repeated failures to update one
    /// (`ggml_backend_cuda_graph_compute`).
    fn rest_after_running_out(&mut self, shape: StepShape) {
        let churn = self.churn.entry(shape).or_default();
        churn.out_of_memory = true;
        churn.recent = 0;
        churn.clean_in_a_row = 0;
        churn.rest_left = REST_STEPS << churn.rests.min(4);
        churn.rests += 1;
        self.stats.rested += 1;
        tracing::debug!(
            positions = %shape,
            rest_steps = churn.rest_left,
            rests = churn.rests,
            "DIAG: decode graph: the card refused a capture memory again — forwards of \
             this shape run the ordinary way for a while, then capture is tried again"
        );
    }

    fn report(&mut self) {
        let now = Instant::now();
        match self.stats.reported_at {
            Some(at) if now.duration_since(at) < REPORT_EVERY => return,
            Some(_) => {}
            // The first report waits a full period, so a short chat says nothing.
            None => {
                self.stats.reported_at = Some(now);
                return;
            }
        }
        self.stats.reported_at = Some(now);
        let s = &self.stats;
        tracing::info!(
            launched = s.launched,
            recording_ms_per_launch = format!(
                "{:.2}",
                s.recording.as_secs_f64() * 1e3 / s.launched.max(1) as f64
            ),
            updated_in_place = s.updated,
            instantiated = s.instantiated,
            rebuilt = s.rebuilt,
            rested = s.rested,
            rests_declined = s.rests_declined,
            shed = s.shed,
            uncaptured = s.uncaptured,
            left_to_the_recording = s.left_to_the_recording,
            not_ready = s.not_ready,
            refused = s.refused,
            graph_execs_alive = graphs_alive(),
            "DIAG: decode graph"
        );
    }
}

/// The order a model's shapes are shed in ([`DecodeGraph::shed_cold_shapes`]):
/// those no reply has launched first, widest first (the recording makes every
/// check width a reply MAY ask for), then by the oldest last launch. Never
/// `spare` — the shape about to be captured — and never one launched within
/// [`HOT_LAUNCHES`] of `now`.
fn shed_order(
    held: Vec<StepShape>,
    launched_at: &HashMap<StepShape, u64>,
    spare: Option<StepShape>,
    now: u64,
) -> Vec<StepShape> {
    let mut cold: Vec<(u64, std::cmp::Reverse<usize>, bool, StepShape)> = held
        .into_iter()
        .filter(|shape| Some(*shape) != spare)
        .filter_map(|shape| {
            let at = launched_at.get(&shape).copied().unwrap_or(0);
            (at == 0 || now.saturating_sub(at) >= HOT_LAUNCHES).then_some((
                at,
                std::cmp::Reverse(shape.positions),
                shape.tree,
                shape,
            ))
        })
        .collect();
    cold.sort_by_key(|&(at, widest, tree, _)| (at, widest, tree));
    cold.into_iter().map(|(.., shape)| shape).collect()
}

/// Whether a shape the card has just refused a capture memory rests
/// ([`DecodeGraph::after_running_out`]): at once where the process already
/// held no more than it keeps (`alive` ≤ `keep`) — shedding had its turn, so
/// the card is short of memory itself, or of room for this shape — and
/// otherwise at the [`MEMORY_REFUSALS_TO_REST`]th refusal among the shape's
/// last [`CHURN_WINDOW`] captures (`refused_memory`), launched ones between
/// them or not: retried at every step, refusals had made 94 of 94 rounds
/// one-offs. Before that, shedding — this model's, or its target's before a
/// sibling's next guess — gets the room back.
fn rests_after_a_memory_refusal(refused_memory: u8, alive: usize, keep: Option<usize>) -> bool {
    keep.is_some_and(|keep| alive <= keep) || refused_memory.count_ones() >= MEMORY_REFUSALS_TO_REST
}

/// One forward that cost more than its shape will from now on
/// ([`DecodeGraph::one_off_forwards`]), said at debug with its shape and why:
/// a reply's count alone could not tell a story's 5-7 one-offs with a block
/// drafter beside the model (against 1 without, #428) apart. Prior art:
/// llama.cpp's CUDA backend says each graph's warm-up, reset and failed update
/// at debug (`ggml_backend_cuda_graph_compute`); its graphs are keyed by the
/// graph, so one per batch size, run directly once and captured the next time,
/// as here.
fn one_off(shape: StepShape, all_positions: Option<bool>, why: &str) {
    tracing::debug!(
        positions = %shape,
        all_positions = ?all_positions,
        why,
        "DIAG: decode graph one-off forward"
    );
}

#[cfg(feature = "candle-cuda")]
mod cuda {
    use super::{Refusal, StepRan};
    use crate::error::SwarmError;
    use candle_core::cuda::htod_copies_so_far;
    use candle_core::cuda_backend::cudarc::driver::{result, sys, CudaEvent, CudaStream};
    use std::sync::Arc;

    /// An instantiated graph, destroyed once, and the census of the graph it
    /// was built from ([`node_census`]) — and, under
    /// `SWARMLLM_GRAPH_PARAM_DIFF=1`, its kernels' launches ([`Launches`]).
    pub(super) struct Exec {
        raw: sys::CUgraphExec,
        census: String,
        /// Its graph's allocation nodes, counted into [`LIVE`] while it lives.
        alloc_nodes: usize,
        /// The captured graph's [`topology_of`]: which kept graph a later
        /// capture of the group is an update of.
        topology: Topology,
        launches: Option<Launches>,
    }

    /// One layer group's graphs, the last launched first: one per TOPOLOGY
    /// the group's captures have had, at most [`super::topologies_a_group`]
    /// (#524). A check's attention reads its context on flash once rows ×
    /// context × head width passes `decode_attn::PAST_FLASH_FROM`, so the same
    /// width captures 1 kernel a layer below that depth and 3 (and two
    /// buffers) past it — a graph the driver will not update across the line
    /// (`CU_GRAPH_EXEC_UPDATE_ERROR_TOPOLOGY_CHANGED`). With one graph a group,
    /// every switch between a short conversation and a long one rebuilt each
    /// width it checked at (a 7B check 65-108 ms, #233): 70-84 rebuilds in 5
    /// replies at the release gate's prompt. A capture is matched to the kept
    /// graph of its own topology and updated in place; only a topology no kept
    /// graph has is instantiated, and past the cap the oldest goes.
    ///
    /// Prior art: llama.cpp (`ggml-cuda/common.cuh`, llama-cpp-sys-2 0.1.158)
    /// keeps a MAP of CUDA graphs a context, keyed by the computation (its
    /// first node), evicting one unused for 10 s; vLLM instead keeps one
    /// topology by fixing FlashAttention's split count under graphs
    /// (`max_num_splits`). Ours keys by what the capture recorded, so no caller
    /// has to predict the depth at which each layer's reader changes.
    pub(super) type GroupGraphs = Vec<Exec>;

    /// A captured graph's node count — what tells two captures of a group
    /// apart cheaply: one call, no node walk (the depth line adds 2 kernels and
    /// 2 allocations a layer, 40 → 44 kernels a group on the 7B). Two
    /// topologies of one count are told apart by the update's own refusal,
    /// which rebuilds as before. (The edge count's call is not bound for every
    /// CUDA version cudarc builds against.)
    type Topology = usize;

    fn topology_of(graph: sys::CUgraph) -> Topology {
        let mut nodes = 0usize;
        // SAFETY: a live graph; a null array asks for the count alone.
        let _ = unsafe { sys::cuGraphGetNodes(graph, std::ptr::null_mut(), &mut nodes) };
        nodes
    }

    // SAFETY: a graph exec may be used from any thread with the context bound,
    // but not from two at once. It lives inside a `SplitModel`, which is only
    // ever driven through `&mut self`, one forward at a time.
    unsafe impl Send for Exec {}

    /// Graph execs alive in this process, and the allocation nodes their
    /// graphs hold — said beside a capture the card refused memory for: the
    /// RTX 3070 under WSL2 refused one with 1,157 MB free and 32 MB of graph
    /// memory, once a 7B's ~460 execs were made (one graph per shape: none).
    pub(super) static LIVE: [std::sync::atomic::AtomicUsize; 2] = [
        std::sync::atomic::AtomicUsize::new(0),
        std::sync::atomic::AtomicUsize::new(0),
    ];

    impl Drop for Exec {
        fn drop(&mut self) {
            // SAFETY: made by `cuGraphInstantiateWithFlags`, destroyed only here.
            // One the driver would not destroy keeps what it holds, so it stays
            // counted.
            if unsafe { result::graph::exec_destroy(self.raw) }.is_ok() {
                LIVE[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                LIVE[1].fetch_sub(self.alloc_nodes, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    /// A captured graph, destroyed once it has been instantiated or refused.
    struct Graph(sys::CUgraph);

    impl Drop for Graph {
        fn drop(&mut self) {
            // SAFETY: returned non-null by `cuStreamEndCapture`, destroyed only here.
            let _ = unsafe { result::graph::destroy(self.0) };
        }
    }

    /// Steps timed at once: a drafter queues its guesses without reading any
    /// back, so several are on the card together, each holding its pair of
    /// events until the card has passed it.
    const CLOCK_PAIRS: usize = 8;

    /// Times steps on the card's own timeline: from where the card reached a
    /// step (at once, if it was idle) to where the step's last kernel finished —
    /// what a step costs whichever way it ran, the waits a graph spares and an
    /// instantiation adds included. A pair of events per step in flight, read
    /// once the card has passed its end: nothing ever waits for the card.
    pub(super) struct StepClock {
        stream: Arc<CudaStream>,
        pairs: Vec<EventPair>,
        /// The pair this step's start was recorded on.
        armed: Option<usize>,
    }

    struct EventPair {
        start: CudaEvent,
        end: CudaEvent,
        /// The step the two events bracket, until its time is read.
        pending: Option<(super::StepShape, StepRan)>,
    }

    impl EventPair {
        fn new(stream: &CudaStream) -> Option<Self> {
            let ctx = stream.context();
            let timing = Some(sys::CUevent_flags::CU_EVENT_DEFAULT);
            Some(Self {
                start: ctx.new_event(timing).ok()?,
                end: ctx.new_event(timing).ok()?,
                pending: None,
            })
        }
    }

    impl StepClock {
        /// `None` when the driver will not make timing events at all.
        pub(super) fn new(dev: &candle_core::CudaDevice) -> Option<Self> {
            let stream = dev.cuda_stream();
            let first = EventPair::new(&stream)?;
            Some(Self {
                stream,
                pairs: vec![first],
                armed: None,
            })
        }

        /// False when every pair is still on the card and no more may be
        /// made, or the driver would not record: the step is not timed.
        pub(super) fn start(&mut self) -> bool {
            self.armed = None;
            let free = match self.pairs.iter().position(|p| p.pending.is_none()) {
                Some(i) => i,
                None if self.pairs.len() < CLOCK_PAIRS => {
                    let Some(pair) = EventPair::new(&self.stream) else {
                        return false;
                    };
                    self.pairs.push(pair);
                    self.pairs.len() - 1
                }
                None => return false,
            };
            if self.pairs[free].start.record(&self.stream).is_err() {
                return false;
            }
            self.armed = Some(free);
            true
        }

        pub(super) fn stop(&mut self, shape: super::StepShape, ran: StepRan) {
            let Some(i) = self.armed.take() else {
                return;
            };
            let pair = &mut self.pairs[i];
            if pair.end.record(&self.stream).is_ok() {
                pair.pending = Some((shape, ran));
            }
        }

        /// Every bracketed step the card has passed the end of; one still
        /// running keeps its pair for a later look.
        pub(super) fn take_finished(&mut self) -> Vec<(super::StepShape, StepRan, f64)> {
            let mut done = Vec::new();
            for pair in &mut self.pairs {
                let Some((shape, ran)) = pair.pending else {
                    continue;
                };
                match pair.end.try_is_complete() {
                    Ok(false) => {}
                    Ok(true) => {
                        pair.pending = None;
                        if let Ok(ms) = pair.start.elapsed_ms(&pair.end) {
                            done.push((shape, ran, f64::from(ms)));
                        }
                    }
                    Err(_) => pair.pending = None,
                }
            }
            done
        }
    }

    /// How many nodes of each type a captured graph holds — `KERNEL 38,
    /// MEM_ALLOC 12, MEM_FREE 12`. A TOPOLOGY refusal names no node, so the old
    /// graph's census against the new one's is the clue to what changed.
    fn node_census(graph: sys::CUgraph) -> String {
        let mut count = 0usize;
        // SAFETY: a live graph; a null array asks for the count alone.
        if unsafe { sys::cuGraphGetNodes(graph, std::ptr::null_mut(), &mut count) }
            .result()
            .is_err()
        {
            return "unknown".to_string();
        }
        let mut nodes: Vec<sys::CUgraphNode> = vec![std::ptr::null_mut(); count];
        // SAFETY: room for `count` nodes; the driver writes at most that many.
        if unsafe { sys::cuGraphGetNodes(graph, nodes.as_mut_ptr(), &mut count) }
            .result()
            .is_err()
        {
            return "unknown".to_string();
        }
        let mut by_type = std::collections::BTreeMap::<String, usize>::new();
        for node in nodes.into_iter().take(count) {
            let mut kind = std::mem::MaybeUninit::<sys::CUgraphNodeType>::uninit();
            // SAFETY: a node of the live graph.
            let name = match unsafe { sys::cuGraphNodeGetType(node, kind.as_mut_ptr()) }.result() {
                // SAFETY: the driver wrote it.
                Ok(()) => format!("{:?}", unsafe { kind.assume_init() }),
                Err(_) => "UNKNOWN".to_string(),
            };
            let name = name.trim_start_matches("CU_GRAPH_NODE_TYPE_").to_string();
            *by_type.entry(name).or_default() += 1;
        }
        by_type
            .iter()
            .map(|(name, n)| format!("{name} {n}"))
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// `SWARMLLM_GRAPH_PARAM_DIFF=1`: compare every captured group's kernel
    /// launches, copies and sets with the same group's last capture and say,
    /// by kernel and parameter, what moved — the list a step must hold still to be
    /// REPLAYED rather than recorded again (FUTURE_WORK #228 (1): a flowing
    /// level's card idles ~60% of it while the host records). A diagnostic:
    /// it reads the driver between a capture's end and its launch, so never in
    /// a timed run.
    ///
    /// Prior art: llama.cpp relaunches a graph with no capture where no node's
    /// op, source addresses, shape or strides moved
    /// (`ggml_cuda_graph_update_required`); this asks the same question one
    /// level lower, of the captured kernel nodes themselves.
    fn param_diff_on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("SWARMLLM_GRAPH_PARAM_DIFF").as_deref() == Ok("1"))
    }

    /// A captured graph's kernel launches, copies and sets in node order (a
    /// copy or set as a launch named `memcpy` / `memset`, [`copy_of`],
    /// [`set_of`]), and the memory its own allocation nodes hold — an address
    /// inside one is the graph's, the same on every launch of one exec.
    pub(super) struct Launches {
        kernels: Vec<Launch>,
        allocations: Vec<(u64, u64)>,
    }

    struct Launch {
        name: String,
        shape: [u32; 7],
        /// Each parameter's bytes; `None` where the driver would not say.
        params: Option<Vec<Vec<u8>>>,
    }

    impl Launches {
        /// Where `value` falls in this graph's own allocations: (which, offset).
        fn inside(&self, value: u64) -> Option<(usize, u64)> {
            self.allocations
                .iter()
                .position(|&(at, len)| value >= at && value < at + len)
                .map(|i| (i, value - self.allocations[i].0))
        }
    }

    fn launches_of(graph: sys::CUgraph) -> Option<Launches> {
        let mut count = 0usize;
        // SAFETY: a live graph; a null array asks for the count alone.
        unsafe { sys::cuGraphGetNodes(graph, std::ptr::null_mut(), &mut count) }
            .result()
            .ok()?;
        let mut nodes: Vec<sys::CUgraphNode> = vec![std::ptr::null_mut(); count];
        // SAFETY: room for `count` nodes; the driver writes at most that many.
        unsafe { sys::cuGraphGetNodes(graph, nodes.as_mut_ptr(), &mut count) }
            .result()
            .ok()?;
        let mut found = Launches {
            kernels: Vec::new(),
            allocations: Vec::new(),
        };
        for node in nodes.into_iter().take(count) {
            let mut kind = std::mem::MaybeUninit::<sys::CUgraphNodeType>::uninit();
            // SAFETY: a node of the live graph.
            unsafe { sys::cuGraphNodeGetType(node, kind.as_mut_ptr()) }
                .result()
                .ok()?;
            // SAFETY: the driver wrote it.
            match unsafe { kind.assume_init() } {
                sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_MEM_ALLOC => {
                    // SAFETY: zeroed is valid for this plain C struct; the
                    // driver fills it for an allocation node.
                    let mut p: sys::CUDA_MEM_ALLOC_NODE_PARAMS = unsafe { std::mem::zeroed() };
                    // SAFETY: an allocation node of the live graph.
                    if unsafe { sys::cuGraphMemAllocNodeGetParams(node, &mut p) }
                        .result()
                        .is_ok()
                    {
                        found.allocations.push((p.dptr, p.bytesize as u64));
                    }
                }
                sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL => {
                    found.kernels.push(launch_of(node));
                }
                sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_MEMCPY => {
                    found.kernels.push(copy_of(node));
                }
                sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_MEMSET => {
                    found.kernels.push(set_of(node));
                }
                _ => {}
            }
        }
        Some(found)
    }

    fn launch_of(node: sys::CUgraphNode) -> Launch {
        // SAFETY: zeroed is valid for this plain C struct; the driver fills it.
        let mut p: sys::CUDA_KERNEL_NODE_PARAMS = unsafe { std::mem::zeroed() };
        // SAFETY: a kernel node of the live graph; its parameter array lives
        // as long as the graph, which outlives this call.
        if unsafe { sys::cuGraphKernelNodeGetParams_v2(node, &mut p) }
            .result()
            .is_err()
        {
            return Launch {
                name: "unknown".into(),
                shape: [0; 7],
                params: None,
            };
        }
        let mut name_ptr: *const core::ffi::c_char = std::ptr::null();
        // SAFETY: a function or kernel handle the driver returned just above.
        let named = if !p.func.is_null() {
            unsafe { sys::cuFuncGetName(&mut name_ptr, p.func) }.result()
        } else {
            unsafe { sys::cuKernelGetName(&mut name_ptr, p.kern) }.result()
        };
        let name = if named.is_ok() && !name_ptr.is_null() {
            // SAFETY: a NUL-terminated name the driver owns.
            unsafe { std::ffi::CStr::from_ptr(name_ptr) }
                .to_string_lossy()
                .into_owned()
        } else {
            "unnamed".into()
        };
        let params = (!p.kernelParams.is_null()).then(|| {
            let mut out = Vec::new();
            for i in 0.. {
                let (mut offset, mut size) = (0usize, 0usize);
                // SAFETY: the handle the node launches; an index past its last
                // parameter is answered with an error, which ends the walk.
                let info = if !p.func.is_null() {
                    unsafe { sys::cuFuncGetParamInfo(p.func, i, &mut offset, &mut size) }
                } else {
                    unsafe { sys::cuKernelGetParamInfo(p.kern, i, &mut offset, &mut size) }
                };
                if info.result().is_err() || size == 0 {
                    break;
                }
                // SAFETY: `kernelParams[i]` points at parameter i's `size` bytes.
                let bytes = unsafe {
                    let at = *p.kernelParams.add(i) as *const u8;
                    std::slice::from_raw_parts(at, size).to_vec()
                };
                out.push(bytes);
            }
            out
        });
        Launch {
            name,
            shape: [
                p.gridDimX,
                p.gridDimY,
                p.gridDimZ,
                p.blockDimX,
                p.blockDimY,
                p.blockDimZ,
                p.sharedMemBytes,
            ],
            params,
        }
    }

    /// A copy node as a launch named `memcpy`: its extents as the shape, its
    /// source and destination — address, byte offset, pitch — as 8-byte
    /// parameters, so a copy whose source or destination moved is reported as
    /// a kernel's would be. A candle contiguous copy is one of these
    /// (`memcpy_dtod`); read as kernels only, one that read a buffer that moved
    /// was never seen (`docs/plans/level_replay.md` Stage 0).
    fn copy_of(node: sys::CUgraphNode) -> Launch {
        // Every field valid BEFORE the driver writes: zeroed integers and
        // pointers, and the two memory-type fields — enums with no zero value
        // (`CUmemorytype` is 1-4) — given a value they have. The driver need not
        // write a field the copy does not use (a host side's device address),
        // and an `assume_init` over one it left was a read of memory never
        // initialised (the .308 review). Prior art: the standard library's
        // `MaybeUninit` "initializing a struct field-by-field" (`&raw mut`),
        // and cudarc 0.17's bindgen layout of `CUDA_MEMCPY3D_st`.
        let mut p = std::mem::MaybeUninit::<sys::CUDA_MEMCPY3D>::zeroed();
        let at = p.as_mut_ptr();
        // SAFETY: `at` points at `p`'s storage; each write is to one of its
        // fields, in place.
        unsafe {
            (&raw mut (*at).srcMemoryType).write(sys::CUmemorytype::CU_MEMORYTYPE_DEVICE);
            (&raw mut (*at).dstMemoryType).write(sys::CUmemorytype::CU_MEMORYTYPE_DEVICE);
        }
        // SAFETY: a copy node of the live graph, written into a valid struct.
        if unsafe { sys::cuGraphMemcpyNodeGetParams(node, at) }
            .result()
            .is_err()
        {
            return Launch {
                name: "memcpy".into(),
                shape: [0; 7],
                params: None,
            };
        }
        // SAFETY: every field was valid before the call, and the driver writes
        // only valid values.
        let p = unsafe { p.assume_init() };
        let words = [
            p.srcDevice,
            p.srcXInBytes as u64,
            p.srcPitch as u64,
            p.dstDevice,
            p.dstXInBytes as u64,
            p.dstPitch as u64,
        ];
        Launch {
            name: "memcpy".into(),
            shape: [
                extent(p.WidthInBytes),
                extent(p.Height),
                extent(p.Depth),
                0,
                0,
                0,
                0,
            ],
            params: Some(words.iter().map(|w| w.to_le_bytes().to_vec()).collect()),
        }
    }

    /// A set node as a launch named `memset`: its extents as the shape, its
    /// destination, pitch, value and element size as 8-byte parameters.
    fn set_of(node: sys::CUgraphNode) -> Launch {
        // SAFETY: zeroed is valid for this plain C struct; the driver fills it.
        let mut p: sys::CUDA_MEMSET_NODE_PARAMS = unsafe { std::mem::zeroed() };
        // SAFETY: a set node of the live graph.
        if unsafe { sys::cuGraphMemsetNodeGetParams(node, &mut p) }
            .result()
            .is_err()
        {
            return Launch {
                name: "memset".into(),
                shape: [0; 7],
                params: None,
            };
        }
        let words = [
            p.dst,
            p.pitch as u64,
            u64::from(p.value),
            u64::from(p.elementSize),
        ];
        Launch {
            name: "memset".into(),
            shape: [extent(p.width), extent(p.height), 0, 0, 0, 0, 0],
            params: Some(words.iter().map(|w| w.to_le_bytes().to_vec()).collect()),
        }
    }

    /// A copy's or set's extent in a launch shape's word.
    fn extent(n: usize) -> u32 {
        u32::try_from(n).unwrap_or(u32::MAX)
    }

    /// What moved between a group's two captures, summed over the process.
    #[derive(Default)]
    struct Moved {
        groups: u64,
        kernels: u64,
        other_topology: u64,
        unreadable: u64,
        /// (kernel, what) → (times, one example)
        by_kernel: std::collections::BTreeMap<(String, String), (u64, String)>,
    }

    static MOVED: std::sync::Mutex<Option<Moved>> = std::sync::Mutex::new(None);

    /// Groups compared between one summary line and the next.
    const MOVED_REPORT_EVERY: u64 = 240;

    fn note_moved(before: &Launches, now: &Launches) {
        let Ok(mut held) = MOVED.lock() else {
            return;
        };
        let Moved {
            groups,
            kernels,
            other_topology,
            unreadable,
            by_kernel,
        } = held.get_or_insert_with(Moved::default);
        *groups += 1;
        let mut note = |name: &str, what: String, example: String| {
            by_kernel
                .entry((name.to_string(), what))
                .or_insert((0, example))
                .0 += 1;
        };
        if before.kernels.len() != now.kernels.len()
            || before
                .kernels
                .iter()
                .zip(&now.kernels)
                .any(|(a, b)| a.name != b.name)
        {
            *other_topology += 1;
        } else {
            for (a, b) in before.kernels.iter().zip(&now.kernels) {
                *kernels += 1;
                if a.shape != b.shape {
                    note(
                        &b.name,
                        "launch shape".into(),
                        format!("{:?} -> {:?}", a.shape, b.shape),
                    );
                }
                let (Some(pa), Some(pb)) = (&a.params, &b.params) else {
                    *unreadable += 1;
                    continue;
                };
                for (i, (x, y)) in pa.iter().zip(pb).enumerate() {
                    if x == y {
                        continue;
                    }
                    if x.len() == 8 && y.len() == 8 {
                        let vx = u64::from_le_bytes(x.as_slice().try_into().unwrap_or([0; 8]));
                        let vy = u64::from_le_bytes(y.as_slice().try_into().unwrap_or([0; 8]));
                        match (before.inside(vx), now.inside(vy)) {
                            // The graph's own memory, at the same place in it:
                            // one exec keeps its addresses, so a replay is unmoved.
                            (Some(ia), Some(ib)) if ia == ib => continue,
                            (Some(_), Some(_)) => note(
                                &b.name,
                                format!("param {i}: another place in the graph's memory"),
                                format!("{vx:#x} -> {vy:#x}"),
                            ),
                            (None, None)
                                if vx > u64::from(u32::MAX) || vy > u64::from(u32::MAX) =>
                            {
                                note(
                                    &b.name,
                                    format!("param {i}: an address outside the graph"),
                                    format!("{vx:#x} -> {vy:#x}"),
                                )
                            }
                            (None, None) => note(
                                &b.name,
                                format!("param {i}: a value (8 bytes)"),
                                format!("{vx} -> {vy}"),
                            ),
                            _ => note(
                                &b.name,
                                format!("param {i}: in and out of the graph's memory"),
                                format!("{vx:#x} -> {vy:#x}"),
                            ),
                        }
                    } else {
                        note(
                            &b.name,
                            format!("param {i}: a value ({} bytes)", y.len()),
                            format!("{x:?} -> {y:?}"),
                        );
                    }
                }
            }
        }
        if *groups % MOVED_REPORT_EVERY == 0 {
            let mut rows: Vec<_> = by_kernel.iter().collect();
            rows.sort_by_key(|row| std::cmp::Reverse(row.1 .0));
            let table = rows
                .iter()
                .take(40)
                .map(|((name, what), (n, example))| format!("{n} × {name} {what} (e.g. {example})"))
                .collect::<Vec<_>>()
                .join("; ");
            tracing::info!(
                groups = *groups,
                kernels = *kernels,
                other_topology = *other_topology,
                unreadable = *unreadable,
                moved = %table,
                "DIAG: graph params that moved between a group's captures"
            );
        }
    }

    pub(super) fn graph_reserved(device: sys::CUdevice) -> Option<u64> {
        graph_attribute(
            device,
            sys::CUgraphMem_attribute::CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT,
        )
    }

    /// One of the device's graph-memory figures, in bytes.
    fn graph_attribute(device: sys::CUdevice, attr: sys::CUgraphMem_attribute) -> Option<u64> {
        let mut value: u64 = 0;
        // SAFETY: every `CU_GRAPH_MEM_ATTR_*` is a `cuuint64_t`.
        unsafe {
            sys::cuDeviceGetGraphMemAttribute(
                device,
                attr,
                (&mut value as *mut u64).cast::<core::ffi::c_void>(),
            )
        }
        .result()
        .ok()
        .map(|()| value)
    }

    /// The card's memory as a refused capture met it: the driver's free
    /// memory, and what graph allocations hold reserved and mapped (now and at
    /// their highest).
    pub(super) fn memory_at_refusal(dev: &candle_core::CudaDevice) -> String {
        use sys::CUgraphMem_attribute as A;
        let stream = dev.cuda_stream();
        let ctx = stream.context();
        let device = ctx.cu_device();
        let mb = |v: Option<u64>| v.map_or_else(|| "?".to_string(), |b| (b >> 20).to_string());
        let free = ctx.mem_get_info().ok().map(|(free, _)| free as u64);
        format!(
            "driver free {} MB; graphs reserved {} MB (high {}), mapped {} MB (high {}); \
             {} graph execs alive, holding {} allocation nodes",
            mb(free),
            mb(graph_attribute(
                device,
                A::CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT
            )),
            mb(graph_attribute(
                device,
                A::CU_GRAPH_MEM_ATTR_RESERVED_MEM_HIGH
            )),
            mb(graph_attribute(
                device,
                A::CU_GRAPH_MEM_ATTR_USED_MEM_CURRENT
            )),
            mb(graph_attribute(device, A::CU_GRAPH_MEM_ATTR_USED_MEM_HIGH)),
            LIVE[0].load(std::sync::atomic::Ordering::Relaxed),
            LIVE[1].load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    pub(super) fn trim_graph_memory(dev: &candle_core::CudaDevice) -> Option<(u64, u64)> {
        let stream = dev.cuda_stream();
        let ctx = stream.context();
        ctx.bind_to_thread().ok()?;
        let device = ctx.cu_device();
        let before = graph_reserved(device)?;
        // SAFETY: a live device; the caller has synchronised the stream.
        unsafe { sys::cuDeviceGraphMemTrim(device) }.result().ok()?;
        let after = graph_reserved(device)?;
        Some((before >> 20, after >> 20))
    }

    pub(super) fn device_says_no(dev: &candle_core::CudaDevice) -> Option<&'static str> {
        if dev.cuda_stream().cu_stream().is_null() {
            return Some(
                "the card is driven on CUDA's legacy stream, which cannot be captured \
                 (SWARMLLM_CUDA_OWN_STREAM=0 is set)",
            );
        }
        if dev.is_event_tracking() {
            return Some("per-allocation event tracking is on");
        }
        None
    }

    fn refused(kind: &'static str, detail: impl std::fmt::Display) -> Refusal {
        Refusal {
            kind,
            detail: detail.to_string(),
        }
    }

    /// The driver's reason for refusing an update: the call's own error, its
    /// update result, and the type of the node it names (a node of the NEW
    /// graph, still alive here). The call's error leads because a call that
    /// failed before judging the graph leaves the zeroed result reading
    /// SUCCESS. `cuGraphNodeGetType` needs no context and exists since CUDA 10.
    fn why_not_updated(
        error: &impl std::fmt::Display,
        info: &sys::CUgraphExecUpdateResultInfo,
    ) -> String {
        let node = if info.errorNode.is_null() {
            "none named".to_string()
        } else {
            let mut kind = std::mem::MaybeUninit::<sys::CUgraphNodeType>::uninit();
            // SAFETY: a node of the graph the update was asked about.
            match unsafe { sys::cuGraphNodeGetType(info.errorNode, kind.as_mut_ptr()) }.result() {
                // SAFETY: the driver wrote it.
                Ok(()) => format!("{:?}", unsafe { kind.assume_init() }),
                Err(e) => format!("unknown ({e})"),
            }
        };
        format!("{error}: {:?} at a node of type {node}", info.result)
    }

    /// One step's capture, group by group. Dropping it mid-capture (an error
    /// or a panic in the forward) ends the capture and discards it: a stream
    /// left capturing refuses everything after.
    pub(crate) struct Session<'a> {
        dev: &'a candle_core::CudaDevice,
        execs: &'a mut Vec<GroupGraphs>,
        group: usize,
        copies_before: u64,
        capturing: bool,
        refusal: Option<Refusal>,
        all_updated: bool,
        refused_updates: Vec<String>,
    }

    impl Session<'_> {
        fn begin(&mut self) -> Result<(), Refusal> {
            let stream = self.dev.cuda_stream();
            let ctx = stream.context();
            ctx.bind_to_thread()
                .map_err(|e| refused("could not bind the context", e))?;
            // An error some earlier drop recorded is not this capture's: take
            // it now, so the check at the end sees only what happened inside.
            if let Err(e) = ctx.check_err() {
                tracing::debug!(error = %e, "a CUDA error recorded before the capture began");
            }
            self.copies_before = htod_copies_so_far();
            // THREAD_LOCAL: only this thread's unsafe calls break the capture,
            // so another thread reading the card's free memory does not.
            // SAFETY: a live stream cudarc created for this device.
            unsafe {
                result::stream::begin_capture(
                    stream.cu_stream(),
                    sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )
            }
            .map_err(|e| refused("could not begin a capture", e))?;
            self.capturing = true;
            Ok(())
        }

        /// End the current group's capture, update (or build) its graph, launch
        /// it. `report`: time each call into the profile's nested stages — the
        /// groups a forward cuts, not the step's last, which closes after the
        /// forward's report (gotcha #841).
        fn end_and_launch(&mut self, report: bool) -> Result<(), Refusal> {
            use crate::inference::prof::{add, Stage};
            let timed = |stage: Stage, since: std::time::Instant| {
                if report {
                    add(stage, since.elapsed().as_nanos() as u64);
                }
            };
            let stream = self.dev.cuda_stream();
            let ctx = stream.context();
            self.capturing = false;
            let began = std::time::Instant::now();
            // SAFETY: the stream this thread began capturing.
            let ended = unsafe { result::stream::end_capture(stream.cu_stream()) };
            timed(Stage::GraphEnd, began);
            let copies = htod_copies_so_far().wrapping_sub(self.copies_before);
            // A buffer dropped inside a broken capture records its failed free
            // on the context, where it would surface as the error of some
            // later, unrelated call. Take it here, where it belongs.
            let recorded = ctx.check_err();
            let graph = match ended {
                Ok(g) if !g.is_null() => Graph(g),
                Ok(_) => return Err(refused("the capture was invalidated", "")),
                Err(e) => return Err(refused("the capture ended with an error", e)),
            };
            if copies != 0 {
                return Err(refused(
                    "a host-to-device copy inside the capture",
                    format!("{copies} copies"),
                ));
            }
            if let Err(e) = recorded {
                return Err(refused("a CUDA call failed inside the capture", e));
            }
            if self.execs.len() <= self.group {
                self.execs.resize_with(self.group + 1, Vec::new);
            }
            let kept = &mut self.execs[self.group];
            // The kept graph of this capture's topology to the front: it is
            // the one updated and launched (#524).
            let topology = topology_of(graph.0);
            if let Some(i) = kept.iter().position(|x| x.topology == topology) {
                kept[..=i].rotate_right(1);
            }
            let matched = kept.first().is_some_and(|x| x.topology == topology);
            let launches = param_diff_on().then(|| launches_of(graph.0)).flatten();
            if let (Some(now), Some(before)) = (
                &launches,
                kept.first()
                    .filter(|_| matched)
                    .and_then(|x| x.launches.as_ref()),
            ) {
                note_moved(before, now);
            }
            let began = std::time::Instant::now();
            let updated = kept.first().filter(|_| matched).is_some_and(|x| {
                // SAFETY: zeroed is a valid bit pattern for this plain C
                // struct, and the driver writes it before returning.
                let mut info: sys::CUgraphExecUpdateResultInfo = unsafe { std::mem::zeroed() };
                // SAFETY: both handles are live.
                match unsafe { sys::cuGraphExecUpdate_v2(x.raw, graph.0, &mut info) }.result() {
                    Ok(()) => true,
                    Err(e) => {
                        let why = why_not_updated(&e, &info);
                        tracing::debug!(
                            group = self.group,
                            before = %x.census,
                            now = %node_census(graph.0),
                            why = %why,
                            "DIAG: decode graph: a group's update was refused — its nodes before and now"
                        );
                        self.refused_updates.push(why);
                        false
                    }
                }
            });
            if !updated {
                if matched {
                    // A refused update leaves the old graph in an unspecified
                    // state: replace it, as llama.cpp does.
                    kept.remove(0);
                } else if !kept.is_empty() && kept.len() >= super::topologies_a_group() {
                    // A topology none of the kept graphs has, and no room for
                    // one more: the least recently launched goes, and the
                    // capture counts as a rebuild (`DecodeGraph::note_launched`).
                    let census = node_census(graph.0);
                    tracing::debug!(
                        group = self.group,
                        kept = kept.len(),
                        now = %census,
                        "DIAG: decode graph: no kept graph of this group has the capture's topology — the oldest is replaced"
                    );
                    self.refused_updates.push(
                        "CU_GRAPH_EXEC_UPDATE_ERROR_TOPOLOGY_CHANGED: none of the group's kept graphs has the capture's topology"
                            .to_string(),
                    );
                    kept.pop();
                }
                let mut raw: sys::CUgraphExec = std::ptr::null_mut();
                // SAFETY: `graph` is a complete captured graph; flags 0.
                unsafe { sys::cuGraphInstantiateWithFlags(&mut raw, graph.0, 0) }
                    .result()
                    .map_err(|e| refused("could not instantiate the graph", e))?;
                let census = node_census(graph.0);
                let alloc_nodes = census
                    .split(", ")
                    .find_map(|kind| kind.strip_prefix("MEM_ALLOC "))
                    .and_then(|n| n.parse::<usize>().ok())
                    .unwrap_or(0);
                LIVE[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                LIVE[1].fetch_add(alloc_nodes, std::sync::atomic::Ordering::Relaxed);
                kept.insert(
                    0,
                    Exec {
                        raw,
                        census,
                        alloc_nodes,
                        topology,
                        launches: None,
                    },
                );
                self.all_updated = false;
            }
            if let (Some(x), Some(now)) = (kept.first_mut(), launches) {
                x.launches = Some(now);
            }
            timed(Stage::GraphUpdate, began);
            let x = kept.first().expect("set just above");
            let began = std::time::Instant::now();
            // SAFETY: a live exec, launched on the stream it was captured from.
            let launched = unsafe { result::graph::launch(x.raw, stream.cu_stream()) };
            timed(Stage::GraphLaunch, began);
            if let Err(e) = launched {
                kept.remove(0);
                return Err(refused("the graph would not launch", e));
            }
            Ok(())
        }

        /// End a capture without launching it.
        fn abandon(&mut self) {
            if !self.capturing {
                return;
            }
            self.capturing = false;
            let stream = self.dev.cuda_stream();
            // SAFETY: the stream this thread began capturing.
            if let Ok(g) = unsafe { result::stream::end_capture(stream.cu_stream()) } {
                if !g.is_null() {
                    drop(Graph(g));
                }
            }
            let _ = stream.context().check_err();
        }

        pub(super) fn cut(&mut self) -> Result<(), SwarmError> {
            if self.refusal.is_none() {
                let next = self.end_and_launch(true).and_then(|()| {
                    self.group += 1;
                    self.begin()
                });
                match next {
                    Ok(()) => return Ok(()),
                    Err(r) => {
                        self.abandon();
                        self.refusal = Some(r);
                    }
                }
            }
            Err(SwarmError::Internal(super::GROUP_REFUSED.to_string()))
        }
    }

    impl Drop for Session<'_> {
        fn drop(&mut self) {
            self.abandon();
        }
    }

    /// On `Ok`, whether every group's graph was updated in place, and why any
    /// existing one could not be.
    pub(super) fn capture_in_groups(
        dev: &candle_core::CudaDevice,
        execs: &mut Vec<GroupGraphs>,
        forward: impl FnOnce(&mut super::Cutter<'_>) -> Result<(), SwarmError>,
    ) -> Result<super::Launched, Refusal> {
        let mut session = Session {
            dev,
            execs,
            group: 0,
            copies_before: 0,
            capturing: false,
            refusal: None,
            all_updated: true,
            refused_updates: Vec::new(),
        };
        // Nothing a step before made is held into the capture, nor anything
        // the capture made out of it (`residual_norm::q8_rows`).
        crate::inference::residual_norm::q8_rows::forget();
        session.begin()?;
        let mut cutter = super::Cutter { session };
        let ran = forward(&mut cutter);
        crate::inference::residual_norm::q8_rows::forget();
        let mut session = cutter.session;
        if let Some(r) = session.refusal.take() {
            return Err(r);
        }
        if let Err(e) = ran {
            session.abandon();
            // What ran out, said beside it: the driver's free memory alone did
            // not answer it — 1,413 MB free at a sibling's refused capture
            // (#541 (a), the RTX 3070 under WSL2, 2026-12-03).
            let e = e.to_string();
            if e.contains("OUT_OF_MEMORY") {
                return Err(refused(
                    super::FORWARD_FAILED,
                    format!("{e} [{}]", memory_at_refusal(dev)),
                ));
            }
            return Err(refused(super::FORWARD_FAILED, e));
        }
        session.end_and_launch(false)?;
        Ok((
            session.all_updated,
            std::mem::take(&mut session.refused_updates),
        ))
    }

    /// [`super::DecodeGraph::relaunch`]'s card half.
    #[cfg(test)]
    pub(super) fn relaunch(
        dev: &candle_core::CudaDevice,
        execs: &[GroupGraphs],
        times: usize,
    ) -> Result<(f64, f64), String> {
        if execs.is_empty() || execs.iter().any(Vec::is_empty) {
            return Err(format!("{} groups, not every one made", execs.len()));
        }
        let stream = dev.cuda_stream();
        stream
            .context()
            .bind_to_thread()
            .map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())?;
        let times = times.max(1);
        let began = std::time::Instant::now();
        for _ in 0..times {
            // Each group's last launched graph: the topology the last capture had.
            for x in execs.iter().filter_map(|kept| kept.first()) {
                // SAFETY: live execs, launched in their recorded order on the
                // stream they were captured from.
                unsafe { result::graph::launch(x.raw, stream.cu_stream()) }
                    .map_err(|e| e.to_string())?;
            }
        }
        let host = began.elapsed();
        stream.synchronize().map_err(|e| e.to_string())?;
        let each = |d: std::time::Duration| d.as_secs_f64() * 1e3 / times as f64;
        Ok((each(began.elapsed()), each(host)))
    }

    /// Every kernel of every module this build launches is a module of its own
    /// (`candle_core::cuda_backend::ptx_parts`): one that is not makes the
    /// driver compile its whole module, 9 s of `quantized.ptx` before a
    /// computer's first word.
    #[test]
    fn every_card_kernel_loads_alone() {
        use crate::inference::{clock_hold, decode_attn, fast_math, tree_rank};
        use candle_core::cuda_backend::kernels as k;
        let _card_to_itself = super::card_to_itself();
        let Ok(device) = candle_core::Device::new_cuda(0) else {
            eprintln!("SKIPPED: no card");
            return;
        };
        let candle_core::Device::Cuda(dev) = &device else {
            unreachable!("a card device");
        };
        if std::env::var_os("SWARMLLM_CARD_KERNELS").is_some() {
            eprintln!("SKIPPED: SWARMLLM_CARD_KERNELS is set");
            return;
        }
        let kernels = |ptx: &'static str| -> Vec<&'static str> {
            let named = ptx.lines().filter_map(|line| line.split_once(".entry "));
            named
                .map(|(_, rest)| rest.trim_end_matches(['(', ')', ' ']))
                .collect()
        };
        let mut loaded = 0;
        for module in [
            &k::AFFINE,
            &k::BINARY,
            &k::CAST,
            &k::CONV,
            &k::FILL,
            &k::INDEXING,
            &k::QUANTIZED,
            &k::REDUCE,
            &k::SORT,
            &k::TERNARY,
            &k::UNARY,
        ] {
            for kernel in kernels(module.ptx()) {
                let func = dev.get_or_load_func(kernel, module);
                assert!(func.is_ok(), "{kernel}: {:?}", func.err());
                loaded += 1;
            }
        }
        for (module, ptx) in [
            ("a test's clock hold", clock_hold::CLOCK_HOLD_PTX),
            ("a test's decode", decode_attn::DECODE_ATTN_PTX),
            ("a test's fused", fast_math::FUSED_DECODE_PTX),
            ("a test's ranks", tree_rank::TREE_RANK_PTX),
            (
                "a test's delta rule",
                crate::inference::layers::DELTA_RULE_PTX,
            ),
            (
                "a test's glue",
                crate::inference::layers::inkling2::card::PTX,
            ),
            (
                "a test's convolution",
                crate::inference::split::BLOCK_CONV_PTX,
            ),
            (
                "a test's cache",
                crate::inference::split::kv_write::KV_APPEND_PTX,
            ),
        ] {
            for kernel in kernels(ptx) {
                let func = dev.get_or_load_custom_func(kernel, module, ptx);
                assert!(func.is_ok(), "{kernel}: {:?}", func.err());
                loaded += 1;
            }
        }
        assert!(loaded > 700, "{loaded} kernels");
        assert_eq!(dev.modules_loaded_whole(), 0);
    }

    /// The parameter diff reads a captured copy as a launch named `memcpy`
    /// whose parameters name its source and destination ([`copy_of`]) — read
    /// as kernel nodes only before 2026-11-23, a copy whose source moved went
    /// unreported (`docs/plans/level_replay.md` Stage 0). The source here was
    /// made before the capture, so it lies outside the graph's own memory.
    #[test]
    #[ignore = "a card, run alone (--test-threads=1): a capture takes all the stream's work"]
    fn a_captured_copy_is_read_as_a_launch_naming_its_source_and_destination() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let Ok(device) = candle_core::Device::new_cuda(0) else {
            eprintln!("SKIPPED: no card");
            return;
        };
        let candle_core::Device::Cuda(dev) = &device else {
            unreachable!("a card device");
        };
        let src = candle_core::Tensor::arange(0f32, 256.0, &device).unwrap();
        let stream = dev.cuda_stream();
        stream.context().bind_to_thread().unwrap();
        // SAFETY: a live stream of this device, captured on this thread only.
        unsafe {
            result::stream::begin_capture(
                stream.cu_stream(),
                sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
        }
        .unwrap();
        let copied = src.copy();
        // Made inside the capture, so freed inside it too: a free node beside
        // its allocation, as a captured step frees what it made (gotcha #1165's
        // other half). Dropped after the capture, it freed an address that
        // only this graph — never launched — had planned (the .308 review).
        let captured = copied.is_ok();
        drop(copied);
        // SAFETY: the stream this thread began capturing.
        let graph = Graph(unsafe { result::stream::end_capture(stream.cu_stream()) }.unwrap());
        assert!(captured, "the copy was made inside the capture");
        assert!(!graph.0.is_null(), "the capture held");
        let launches = launches_of(graph.0).expect("the graph's nodes");
        let copy = launches
            .kernels
            .iter()
            .find(|l| l.name == "memcpy")
            .expect("the copy is read as a launch");
        assert_eq!(copy.shape[0], 256 * 4, "its width in bytes");
        let words: Vec<u64> = copy
            .params
            .as_ref()
            .expect("its parameters")
            .iter()
            .map(|b| u64::from_le_bytes(b.as_slice().try_into().unwrap()))
            .collect();
        let (from, to) = (words[0], words[3]);
        assert!(
            from != 0 && to != 0 && from != to,
            "source and destination named: {words:?}"
        );
        assert!(
            launches.inside(from).is_none(),
            "the source was made before the capture"
        );
    }
}

/// Test only (`docs/plans/level_replay.md` Stage 0 (b)(c)): where a card
/// probe sets [`relaunch_probe::TIMES`], every captured step is launched that
/// many times more, unchanged, from the capture's call site (which still holds
/// every buffer the step read), and its output is read before and after:
/// the floor a replay could reach, and whether a replayed step writes the
/// recorded one's bits.
#[cfg(all(test, feature = "candle-cuda"))]
pub(crate) mod relaunch_probe {
    use candle_core::{DType, Device, Tensor};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    /// Relaunches a captured step; 0 = none (every test but the probe).
    pub(crate) static TIMES: AtomicUsize = AtomicUsize::new(0);
    /// One entry a captured step, in order.
    pub(crate) static SEEN: Mutex<Vec<Relaunched>> = Mutex::new(Vec::new());

    #[derive(Debug, Clone)]
    pub(crate) struct Relaunched {
        /// Milliseconds one relaunch of every group took, synchronized.
        pub(crate) ms: f64,
        /// Of which the host's launch calls.
        pub(crate) host_ms: f64,
        /// The output after the relaunches is the recorded one, bit for bit.
        pub(crate) identical: bool,
        /// The largest difference where it is not.
        pub(crate) worst: f32,
    }

    pub(crate) fn after_capture(
        graph: &super::DecodeGraph,
        device: &Device,
        shape: super::StepShape,
        out: &Tensor,
    ) {
        let times = TIMES.load(Ordering::Relaxed);
        if times == 0 {
            return;
        }
        let read = |t: &Tensor| {
            t.flatten_all()
                .and_then(|t| t.to_dtype(DType::F32))
                .and_then(|t| t.to_vec1::<f32>())
                .expect("read the step's output")
        };
        let before = read(out);
        let (ms, host_ms) = graph
            .relaunch(device, shape, times)
            .expect("relaunch the step's graphs");
        let after = read(out);
        let identical = before.len() == after.len()
            && before
                .iter()
                .zip(&after)
                .all(|(a, b)| a.to_bits() == b.to_bits());
        let worst = before
            .iter()
            .zip(&after)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        SEEN.lock().expect("not poisoned").push(Relaunched {
            ms,
            host_ms,
            identical,
            worst,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every test that opens the card — itself (`Device::new_cuda…`), or as a
    /// worker's load picks it (`super::load_device(false)`) — takes
    /// [`card_to_itself`] on the line
    /// before (#500): one that does not is the next to break another's
    /// recording or memory figures. Production code opens a card through
    /// `daemon::gpu_support` and the loader, never `Device::new_cuda(0)`.
    #[test]
    fn every_card_test_has_the_card_to_itself() {
        fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for entry in std::fs::read_dir(dir).expect("src is readable") {
                let path = entry.expect("an entry").path();
                if path.is_dir() {
                    walk(&path, out);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    out.push(path);
                }
            }
        }
        let mut files = Vec::new();
        walk(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
            &mut files,
        );
        // A test opens the card itself, or as a worker's load picks it.
        // `new_cuda(n)` and `new_cuda_with_stream(n)` alike: the one test
        // built the second way was the one the memory test failed beside.
        let opens = ["Device::new_cuda", "card_to_itself()"];
        let as_a_load = "super::load_device(false)";
        let mut checked = 0;
        let mut missing = Vec::new();
        for file in files {
            let text = std::fs::read_to_string(&file).expect("a source file");
            let lines: Vec<&str> = text.lines().collect();
            for (i, line) in lines.iter().enumerate() {
                let code = line.trim_start();
                // Its own literal names the call in quotes; a call does not.
                let quoted = code.contains(&format!("\"{}", opens[0]));
                let opens_the_card = code.contains(opens[0]) || code.contains(as_a_load);
                if !opens_the_card || code.starts_with("//") || quoted {
                    continue;
                }
                checked += 1;
                let before = lines[..i].iter().rev().find(|l| !l.trim().is_empty());
                if !before.is_some_and(|l| l.contains(opens[1])) {
                    missing.push(format!("{}:{}", file.display(), i + 1));
                }
            }
        }
        assert!(checked > 0, "the guard found no card test to check");
        assert!(
            missing.is_empty(),
            "a card test opens the card without `card_to_itself()` on the line before: {missing:?}"
        );
    }

    /// The idle recording names every chain width, widest first, then — where
    /// a tree's rows are captured — every tree row count up to the widest
    /// captured, and nothing already recorded. Before #357 (b) it named
    /// chains only, so each tree level's first graph was made inside a reply;
    /// before #523 a dense model's 9-16 rows were not named at all.
    #[test]
    fn the_idle_recording_names_every_tree_row_count_after_the_chains() {
        let none = |_: StepShape| false;
        let shapes = shapes_to_record(3, MAX_POSITIONS, none);
        let mut want = vec![
            StepShape::chain(3),
            StepShape::chain(2),
            StepShape::chain(1),
        ];
        want.extend((1..=MAX_POSITIONS).rev().map(StepShape::tree));
        assert_eq!(shapes, want);
        assert_eq!(
            shapes_to_record(MAX_POSITIONS, 0, none),
            (1..=MAX_POSITIONS)
                .rev()
                .map(StepShape::chain)
                .collect::<Vec<_>>(),
            "a model whose trees are not captured records chains only"
        );
        // A model that reads a mask records its step and its trees.
        let recorded = |s: StepShape| s == StepShape::tree(5) || s == StepShape::chain(1);
        let left = shapes_to_record(1, MAX_POSITIONS, recorded);
        assert!(!left.contains(&StepShape::tree(5)) && !left.contains(&StepShape::chain(1)));
        assert_eq!(left.len(), MAX_POSITIONS - 1, "{left:?}");
        assert_eq!(left.first(), Some(&StepShape::tree(MAX_POSITIONS)));
        // A dense model whose checks are captured to 16 rows names all 16 of
        // each, widest first.
        let wide = shapes_to_record(MAX_TREE_POSITIONS, MAX_TREE_POSITIONS, none);
        assert_eq!(wide.len(), 2 * MAX_TREE_POSITIONS, "{wide:?}");
        assert_eq!(wide.first(), Some(&StepShape::chain(MAX_TREE_POSITIONS)));
        assert_eq!(
            wide[MAX_TREE_POSITIONS],
            StepShape::tree(MAX_TREE_POSITIONS)
        );
    }

    /// A capture needs a decode step of the SAME conversation to have run the
    /// ordinary way first: that step did whatever a first decode step
    /// allocates and left the output's shape behind. After that, any position
    /// follows — a rolled-back guess or a jump past a several-position pass.
    #[test]
    fn a_conversations_steps_follow_once_it_has_taken_one() {
        let mut graph = DecodeGraph::default();
        assert!(
            !graph.follows_previous_step("a", 10),
            "a conversation's first decode step"
        );
        assert!(graph.follows_previous_step("a", 11));
        assert!(
            !graph.follows_previous_step("b", 12),
            "another conversation's first step"
        );
        assert!(
            graph.follows_previous_step("a", 12),
            "interleaving with another conversation does not break a run"
        );
        assert!(
            graph.follows_previous_step("a", 9),
            "a rolled-back cache (a rejected guess) still follows"
        );
        assert!(
            graph.follows_previous_step("a", 15),
            "so does a step after a several-position pass"
        );
    }

    /// A shape the driver keeps refusing to update rests — runs the ordinary
    /// way — once REBUILDS_BEFORE_RESTING of its last CHURN_WINDOW launches
    /// were rebuilds, for REST_STEPS of its own steps, then is tried again; a
    /// second rest is twice as long, and a long clean stretch forgets that.
    /// Rebuilds spread wider than the window never rest it; clean launches in
    /// between do not hide a shape rebuilt on half its launches; another
    /// shape is untouched.
    #[test]
    fn a_shape_rebuilt_every_launch_rests_then_is_tried_again() {
        let mut graph = DecodeGraph::default();
        let refused = vec!["CU_GRAPH_EXEC_UPDATE_ERROR_TOPOLOGY_CHANGED".to_string()];
        let step = Tensor::zeros((1, 3, 4), DType::F32, &Device::Cpu).unwrap();
        let clean = |graph: &mut DecodeGraph, n: u32| {
            for _ in 0..n {
                graph.note_launched(StepShape::chain(3), &[]);
            }
        };
        let ordinary = |graph: &mut DecodeGraph| {
            let began = graph.begin_step(&Device::Cpu, StepShape::chain(3));
            graph.note_uncaptured(false, StepShape::chain(3), &step, began, true);
        };

        // Two rebuilds, then one more after the window has moved past them.
        graph.note_launched(StepShape::chain(3), &refused);
        graph.note_launched(StepShape::chain(3), &refused);
        clean(&mut graph, CHURN_WINDOW - 2);
        graph.note_launched(StepShape::chain(3), &refused);
        assert!(
            !graph.declines(StepShape::chain(3)),
            "rebuilds spread wider than the window"
        );
        clean(&mut graph, CHURN_WINDOW);

        // Every other launch rebuilt: rests on the third.
        for _ in 0..REBUILDS_BEFORE_RESTING {
            assert!(!graph.declines(StepShape::chain(3)));
            graph.note_launched(StepShape::chain(3), &refused);
            clean(&mut graph, 1);
        }
        assert!(
            graph.declines(StepShape::chain(3)),
            "rebuilt on half its launches: resting"
        );
        assert!(
            !graph.declines(StepShape::chain(1)),
            "another number of positions is untouched"
        );
        assert!(
            !graph.declines(StepShape::tree(3)),
            "a tree of as many rows is another shape, untouched"
        );

        for _ in 0..REST_STEPS {
            assert!(graph.declines(StepShape::chain(3)));
            ordinary(&mut graph);
        }
        assert!(
            !graph.declines(StepShape::chain(3)),
            "the rest is over: capture is tried again"
        );

        for _ in 0..REBUILDS_BEFORE_RESTING {
            graph.note_launched(StepShape::chain(3), &refused);
        }
        for _ in 0..2 * REST_STEPS - 1 {
            ordinary(&mut graph);
        }
        assert!(
            graph.declines(StepShape::chain(3)),
            "the second rest is twice as long"
        );
        ordinary(&mut graph);
        assert!(!graph.declines(StepShape::chain(3)));
        assert_eq!(graph.stats.rested, 2);

        // A long clean stretch: the next rest is the first length again.
        clean(&mut graph, CLEAN_LAUNCHES_TO_FORGET);
        for _ in 0..REBUILDS_BEFORE_RESTING {
            graph.note_launched(StepShape::chain(3), &refused);
        }
        for _ in 0..REST_STEPS {
            ordinary(&mut graph);
        }
        assert!(
            !graph.declines(StepShape::chain(3)),
            "a settled shape's rests start over"
        );
    }

    /// A rest is a trade: steps the ordinary way instead of a graph whose
    /// rebuilds cost more than it saves. Where the card's timeline says the
    /// graph is still faster with its rebuilds counted — a 0.5B drafter rebuilt
    /// in ~6 ms whose graph saves ~9 ms a step (#233) — the shape keeps
    /// capturing: a rest begun before any ordinary step was timed ends once
    /// enough have been, and the same churn again is not rested. Where the
    /// rebuilds cost more — a 7B check, 80 ms against 20 — it rests in full.
    #[test]
    fn a_shape_whose_graph_still_pays_is_not_rested() {
        let mut graph = DecodeGraph::default();
        let refused = vec!["CU_GRAPH_EXEC_UPDATE_ERROR_TOPOLOGY_CHANGED".to_string()];
        let churn = |graph: &mut DecodeGraph, positions: usize, rebuilt: f64, updated: f64| {
            for _ in 0..REBUILDS_BEFORE_RESTING {
                graph.record_step_ms(StepShape::chain(positions), StepRan::Rebuilt, rebuilt);
                graph.note_launched(StepShape::chain(positions), &refused);
                graph.record_step_ms(StepShape::chain(positions), StepRan::Updated, updated);
                graph.note_launched(StepShape::chain(positions), &[]);
            }
        };
        let ordinary = |graph: &mut DecodeGraph, positions: usize, ms: f64| {
            let step = Tensor::zeros((1, positions, 4), DType::F32, &Device::Cpu).unwrap();
            graph.record_step_ms(StepShape::chain(positions), StepRan::Ordinary, ms);
            let began = graph.begin_step(&Device::Cpu, StepShape::chain(positions));
            graph.note_uncaptured(false, StepShape::chain(positions), &step, began, true);
        };

        // The drafter: rebuilt on every other launch. Nothing the ordinary way
        // has been timed, so the count decides, and it rests.
        churn(&mut graph, 1, 6.0, 3.0);
        assert!(
            graph.declines(StepShape::chain(1)),
            "nothing to weigh yet: the count rests it"
        );
        for _ in 0..SAMPLES_TO_JUDGE {
            assert!(
                graph.declines(StepShape::chain(1)),
                "too few ordinary steps timed to judge"
            );
            ordinary(&mut graph, 1, 12.0);
        }
        assert!(
            !graph.declines(StepShape::chain(1)),
            "a graph at 4.5 ms a step beats 12 ms the ordinary way: capturing again"
        );
        churn(&mut graph, 1, 6.0, 3.0);
        assert!(
            !graph.declines(StepShape::chain(1)),
            "the same churn again is not rested"
        );
        assert_eq!(graph.stats.rested, 1);
        assert_eq!(
            graph.churn[&StepShape::chain(1)].rests,
            0,
            "a rest that was a loss does not lengthen the next"
        );

        // A 7B check whose rebuilds cost more than the ordinary way: rests in full.
        churn(&mut graph, 5, 80.0, 18.0);
        assert!(graph.declines(StepShape::chain(5)));
        for _ in 0..REST_STEPS - 1 {
            ordinary(&mut graph, 5, 20.0);
        }
        assert!(
            graph.declines(StepShape::chain(5)),
            "a graph at 49 ms against 20: the rest holds"
        );
        ordinary(&mut graph, 5, 20.0);
        assert!(!graph.declines(StepShape::chain(5)));
    }

    /// A capture the card refused memory for sheds graphs, and the shape
    /// captures again at its next step — a second time too, a launch between
    /// or not. The third refusal in its last [`CHURN_WINDOW`] tries rests it
    /// [`REST_STEPS`], and a faster graph does not end that rest (the card's
    /// room is not a graph's speed); refused at the try after a rest, twice as
    /// long; once its last tries were all launched, a refusal is a first again;
    /// a forward that failed for another reason is no rest.
    #[test]
    fn a_shape_the_card_refused_memory_rests_at_its_third_refusal() {
        let mut graph = DecodeGraph::default();
        let step = StepShape::chain(1);
        let out_of_memory = || Refusal {
            kind: FORWARD_FAILED,
            detail: "Internal error: attn_norm: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \
                     \"out of memory\") [driver free 1323 MB; graphs reserved 32 MB; \
                     460 graph execs alive, holding 18173 allocation nodes]"
                .into(),
        };
        let ordinary = |graph: &mut DecodeGraph, ms: f64| {
            let out = Tensor::zeros((1, 1, 4), DType::F32, &Device::Cpu).unwrap();
            graph.record_step_ms(step, StepRan::Ordinary, ms);
            let began = graph.begin_step(&Device::Cpu, step);
            graph.note_uncaptured(false, step, &out, began, true);
        };
        // A graph at 3 ms a step (rebuilt once, at 6), the ordinary way at 12: a
        // churn rest would end after SAMPLES_TO_JUDGE ordinary steps.
        graph.record_step_ms(step, StepRan::Rebuilt, 6.0);
        for _ in 0..4 {
            graph.record_step_ms(step, StepRan::Updated, 3.0);
            graph.note_launched(step, &[]);
        }
        graph.note_refused(step, &out_of_memory());
        assert!(
            !graph.declines(step),
            "refused memory once: graphs are shed and the shape captures again"
        );
        assert_eq!(graph.one_off_forwards(), 1, "the refused step is a one-off");
        ordinary(&mut graph, 12.0);
        graph.note_refused(step, &out_of_memory());
        assert!(
            !graph.declines(step),
            "a second refusal leaves room for the model it guesses for to shed"
        );
        graph.note_launched(step, &[]);
        graph.note_refused(step, &out_of_memory());
        assert!(
            graph.declines(step),
            "a third in its last tries rests it, a launch between or not"
        );
        for _ in 0..REST_STEPS - 1 {
            ordinary(&mut graph, 12.0);
        }
        assert!(
            graph.declines(step),
            "a faster graph does not end a rest the card's room began"
        );
        assert_eq!(
            graph.one_off_forwards(),
            4,
            "the rest's steps are priced, not one-offs (three refusals and the first of its shape)"
        );
        ordinary(&mut graph, 12.0);
        assert!(!graph.declines(step), "then capture is tried again");
        graph.note_refused(step, &out_of_memory());
        for _ in 0..2 * REST_STEPS - 1 {
            ordinary(&mut graph, 12.0);
        }
        assert!(
            graph.declines(step),
            "refused at the try after a rest: twice as long"
        );
        ordinary(&mut graph, 12.0);
        assert!(!graph.declines(step));
        for _ in 0..CHURN_WINDOW {
            graph.note_launched(step, &[]);
        }
        graph.note_refused(step, &out_of_memory());
        assert!(
            !graph.declines(step),
            "its last tries all launched: the next refusal is a first again"
        );
        // A forward that failed on its own is neither a rest nor a defect.
        let other = StepShape::chain(4);
        graph.note_refused(
            other,
            &Refusal {
                kind: FORWARD_FAILED,
                detail: "request cancelled".into(),
            },
        );
        assert!(!graph.declines(other));
    }

    /// A refusal while the process already held no more than it keeps rests
    /// at once — shedding had its turn — and otherwise the third among the
    /// last tries does.
    #[test]
    fn a_memory_refusal_under_the_keep_rests_at_once() {
        assert!(rests_after_a_memory_refusal(0b1, 300, Some(345)));
        assert!(rests_after_a_memory_refusal(0b1, 345, Some(345)));
        assert!(!rests_after_a_memory_refusal(0b1, 400, Some(345)));
        assert!(!rests_after_a_memory_refusal(0b101, 400, Some(345)));
        assert!(rests_after_a_memory_refusal(0b1_0101, 400, Some(345)));
        assert!(!rests_after_a_memory_refusal(0b11, 0, None));
        assert!(rests_after_a_memory_refusal(0b111, 0, None));
    }

    /// Shapes no reply has launched are shed first, widest first (a chain
    /// before a tree of as many rows), then the longest since a launch; never
    /// the shape about to be captured, never one launched within
    /// [`HOT_LAUNCHES`].
    #[test]
    fn the_coldest_shapes_are_shed_first_and_hot_ones_never() {
        let (chain, tree) = (StepShape::chain, StepShape::tree);
        let held = vec![
            chain(1),
            chain(2),
            chain(3),
            chain(4),
            chain(5),
            chain(16),
            tree(8),
            tree(16),
        ];
        let now = 100;
        let launched_at: HashMap<StepShape, u64> = [
            (chain(1), now),
            (chain(4), now - 10),
            (chain(5), now - (HOT_LAUNCHES - 1)),
            (chain(3), now - HOT_LAUNCHES),
            (chain(2), 50),
            (tree(8), 60),
        ]
        .into_iter()
        .collect();
        assert_eq!(
            shed_order(held.clone(), &launched_at, Some(tree(8)), now),
            vec![chain(16), tree(16), chain(2), chain(3)],
        );
        assert_eq!(
            shed_order(held, &launched_at, None, now),
            vec![chain(16), tree(16), chain(2), tree(8), chain(3)],
            "shed for a model inside this one: nothing is about to be captured"
        );
    }

    /// The switch is off unless asked for, and a model that is not on a card
    /// never captures.
    #[test]
    fn a_model_off_the_card_never_captures() {
        assert!(matches!(
            DecodeGraphSlot::decide(&Device::Cpu, None),
            DecodeGraphSlot::Off
        ));
    }
}
