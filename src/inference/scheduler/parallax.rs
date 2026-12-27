//! Parallax-inspired shortest-path routing over (node, layer_range) vertices.
//!
//! Adapted from Parallax Phase 2 (arxiv 2509.26182 / GradientHQ/parallax MIT).
//! Parallax was designed for peer-to-peer pipeline data flow where transition
//! edge cost is `rtt(peer_A, peer_B)`. A chain this node drives is priced as
//! coordinator-relayed: every hop is charged as a round trip from the local
//! node, so edge weight collapses into a per-vertex cost:
//! `2 * rtt_local_to_peer + compute_time + load_compensator` (local node: just
//! compute_time).
//!
//! **A chain holding no part of this node is the exception** (FUTURE_WORK #3
//! (a)): the delegated split hands it to its head, which drives every token
//! from there, and each peer forwards to the next. That chain is priced by its
//! hops — the one-way delay between consecutive peers and from the tail back
//! to the head, from their network coordinates — in a search pass of its own
//! per head ([`chain_is_led_by_its_head`]).
//!
//! Two departures from the paper, both because it targets GPU clusters where
//! compute dominates rather than heterogeneous nodes on home connections:
//! communication is charged **per token** for a segment entered mid-chain (the
//! paper sums it once per layer transition), and an unmeasured candidate gets a
//! non-zero compute prior (the paper does not discuss cold start at all).
//!
//! DAG: vertex = (candidate_idx, range_idx). Edge v → w iff
//! `ranges[v].end == ranges[w].start`. Sources have `start == 0` (and may have
//! first-segment constraints). Sinks have `end == num_layers` (and may have
//! last-segment constraints). DP finds the minimum-cost chain.
//!
//! Falls back to `greedy_assign` on any configuration the DP can't cover
//! (e.g., no valid source, no valid sink, disconnected layers).
//!
//! Gated by `InferenceConfig::parallax_routing` (default on). Set to `false`
//! to revert to pure greedy assembly — falls back automatically anyway when
//! the DP has no valid source→sink path.

use crate::error::SwarmError;
use crate::types::{NodeId, PipelineSegment};
use swarmllm_types::netcoord::NetworkCoord;

use super::NodeCandidate;
use crate::daemon::state::split_rounds::{SplitHead, SplitTail};

/// Per-vertex cost components. All in milliseconds.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct VertexCost {
    /// One round trip (`latency_ms`) for remote peers, 0 for local — multiplied by the
    /// request's passes (`NodeCandidate::forward_passes`: `ASSUMED_FORWARD_PASSES`
    /// or a smaller `max_tokens`) when the segment is entered mid-chain, since
    /// the coordinator round-trips into it per token.
    pub(super) network_ms: f32,
    /// Per-layer cost × layers × the request's passes.
    pub(super) compute_ms: f32,
    /// active_request_count * LOAD_COMPENSATOR_MS.
    pub(super) load_ms: f32,
    /// Reading the prompt: one pass over `prompt_tokens`, linear in them.
    /// Zero when the caller did not say how long the prompt is.
    pub(super) prefill_ms: f32,
    /// Moving the prompt pass's activations to this peer, at the throughput we
    /// have actually measured to it. Zero when unmeasured, and zero for a
    /// segment that receives the prompt rather than hidden states.
    ///
    /// **Charged ONCE, not per forward pass.** The big payload crosses on the
    /// prompt pass; every decode step after it carries one position. That is
    /// why this is its own term instead of joining `network_ms`, which is
    /// multiplied by the request's passes.
    pub(super) transfer_ms: f32,
    /// Reading the model's weights into memory before the first pass, where
    /// this candidate cannot run the range off what it holds (FUTURE_WORK
    /// #129): [`NodeCandidate::cold_load_ms`].
    ///
    /// **Charged ONCE and never scaled by `expected_attempts`**: a retry finds
    /// the model already loaded. Not to be confused with `load_ms`, which is
    /// the candidate's queue of other requests.
    pub(super) cold_load_ms: f32,
}

impl VertexCost {
    pub(super) fn total(self) -> f32 {
        self.network_ms
            + self.compute_ms
            + self.load_ms
            + self.prefill_ms
            + self.transfer_ms
            + self.cold_load_ms
    }
}

/// Penalty (ms) per active concurrent request on a candidate.
/// Parallax uses `load_compensator=0.05` as a fraction of baseline latency;
/// we use a fixed ms penalty so it's tunable independently of a baseline estimate.
const LOAD_COMPENSATOR_MS: f32 = 25.0;

/// Per-layer compute cost assumed for a candidate we have neither observed nor
/// received a throughput estimate for.
///
/// **This used to be 0, and zero is the one value guaranteed to be wrong.** It
/// made every unmeasured candidate free, so on a freshly started node — where
/// nothing has been observed yet — competing chains tied at their network term
/// alone and the winner was decided by vertex iteration order rather than by
/// merit. Routing quality silently depended on how long the node had been up.
///
/// A single shared constant does not discriminate between candidates, which is
/// the honest position when we know nothing about them: it makes cost scale
/// with the number of layers a candidate would take on, so wide segments on
/// unknown nodes are no longer free, while measured candidates still win or
/// lose on their real numbers. Roughly a mid-range CPU node's per-layer decode
/// cost, deliberately nearer the pessimistic end so an unmeasured node does not
/// outrank a measured good one.
pub(super) const UNKNOWN_COMPUTE_MS: f32 = 25.0;

/// Forward passes assumed per request when charging per-token costs.
///
/// A pipeline split across nodes exchanges activations **once per token**,
/// whereas a single remote segment covering the whole model is delegated in one
/// message and decodes remotely with no per-token network at all. Charging a
/// remote hop once per *segment* — as this model did — cannot see that
/// difference, and measured it wrong: on a LAN pair the split was chosen and
/// ran 11.2s → 17.8s (16-token replies), because the per-token round trips cost
/// more than the faster node saved.
///
/// A fixed estimate rather than the request's `max_tokens`, which is a loose
/// upper bound (commonly 2048 for a reply of 50) and would over-penalise
/// splitting. Order of magnitude is what matters: the term must be large enough
/// that a boundary is not free, and it scales with the same units as the rest of
/// the model.
///
/// **The PRIOR, until this model's replies have been measured** — read
/// through `NodeCandidate::forward_passes`, never directly. A reply allowed
/// 16 tokens cannot take 64 passes (its `max_tokens` caps them, FUTURE_WORK
/// #3, 2026-10-18), and once a model has written a few replies their mean
/// length replaces this figure (`ReplyLengths::expected`, #3 (b)): the same
/// data priced a 160-token reply 2.49x and 2.62x under its time on two
/// peers' whole-model hand-offs — exactly its length ÷ 64.
pub(super) const ASSUMED_FORWARD_PASSES: f32 = 64.0;

/// How much faster a machine reads a prompt than it writes a reply, before we
/// have measured that machine doing it.
///
/// Prefill and decode are bounded by different things — prefill by arithmetic,
/// decode by memory bandwidth — so the ratio is a property of the DEVICE CLASS
/// and is the entire reason routing needs to know how long a prompt is. Both
/// figures are measured on the hardware this was written against,
/// llama-3.2-3b Q4_K:
///
/// | machine | prefill | decode | ratio |
/// |---|---|---|---|
/// | i5-10500T, no GPU | 36 tok/s | 8 tok/s | 4.5x |
/// | Ryzen 5800H, no GPU | 37 | 6.6 | 5.6x |
/// | RTX 3070 laptop | ~2000 | 47 | 42x |
///
/// They are a PRIOR and nothing more: the moment this node has actually
/// prefilled through a peer, `observed_prompt_rate` holds them to what it saw
/// (`peer_speed` has tracked prefill separately since 2026-08-01). They exist so
/// that a peer we have never measured is not priced as though reading a prompt
/// were free, which is what the model did before — and the error that produces
/// is much larger on prefill than the 6x decode spread the model already knew
/// about.
pub(super) const PREFILL_SPEEDUP_GPU: f32 = 40.0;
/// See [`PREFILL_SPEEDUP_GPU`]. Deliberately the low end of the two CPU
/// measurements: under-crediting a processor's prefill errs toward keeping a
/// long prompt off it, which is the safe direction.
pub(super) const PREFILL_SPEEDUP_CPU: f32 = 4.5;
/// How much faster a layer held in the machine's memory BESIDE a card reads a
/// full piece of a prompt than it writes a token, its copy to the card alone.
///
/// Such a layer does not read on the processor: a prompt piece of
/// `layers::PROMPT_ON_CARD_MIN_TOKENS` tokens or more copies its weights to the
/// card once and multiplies there (#138; llama.cpp's
/// `GGML_OP_OFFLOAD_MIN_BATCH`). Writing a token reads the same weights once
/// from the machine's memory, so the ratio is a piece's tokens × the card
/// link's speed over the memory's, whatever the model.
///
/// Measured on an RTX 3060 (2026-12, #707), beyond what the card's own layers
/// take: Qwen3-14B's 34-44 ms a layer and 512-token piece against 6.6 ms a
/// token written, Qwen3.8-27B's ~37 against 8.0 (12 of 42 layers beside the
/// card; ~100 with 31 beside a card another model fills, priced at 0.6 of its
/// time). Priced at [`PREFILL_SPEEDUP_CPU`], a ratio of machines with no card,
/// a 2,025-token prompt read in ~4 s was charged 90.
pub(super) const PREFILL_SPEEDUP_BESIDE_A_CARD: f32 = 100.0;
/// The piece [`PREFILL_SPEEDUP_BESIDE_A_CARD`] is stated for: a shorter one
/// pays the same copy over fewer tokens.
const COPIED_PIECE_TOKENS: f32 = crate::inference::prefill_pacer::CARD_CHUNK_TOKENS as f32;

/// `SWARMLLM_PROMPT_BESIDE_CARD=processor` prices a prompt as before #707: a
/// layer beside a card at the processor's own ratio, and a split's round trip
/// once a prompt token — the A/B arm. Read once.
fn prices_a_prompt_as_it_is_read() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_PROMPT_BESIDE_CARD").as_deref() != Ok("processor"))
}

/// Bytes of activation one token of prompt carries at a nominal hidden width
/// (4,096) in f32: the transfer term's stand-in where the model's own width is
/// unknown (`scheduler::PromptRowWidth`, which prices the model's width in the
/// encoding each peer reads). The measured prompt PRICE is per token and never
/// reads it.
pub(super) const ACTIVATION_BYTES_PER_TOKEN: usize =
    crate::daemon::state::peer_speed::NOMINAL_DECODE_ACTIVATION_BYTES;

/// Cap on how many partial-range vertices the DP will consider, summed across
/// candidates. Keeps vertex generation bounded when a popular model has many
/// holders; past it, only whole ranges are emitted.
pub(super) const MAX_SUBRANGE_VERTICES: usize = 4096;

/// Whose advertised memory the search is held to.
///
/// The bound exists because "holds these layers" and "can run these layers"
/// are different claims, and routing a segment to a node that cannot load it
/// costs a round trip and a refusal. But the *reliability* of the claim
/// differs by who is making it, and that is what this distinguishes:
///
/// - A PEER's figure is a self-report, and stale by up to a health tick. What
///   it is NOT is absent or zero: `max_hostable_layers` already answers `None`
///   for a peer that gossiped no capability, gossiped a zero (every node before
///   v0.3.103, gotcha #330), or whose per-layer size we cannot compute — and
///   `None` is unbounded in every variant here, before this enum is consulted.
///   So the only thing a relaxation can act on is a figure that is PRESENT and
///   NON-ZERO, which is to say a peer that has told us a real number.
/// - THIS NODE's figure is not a self-report at all. It comes from our own
///   loader, computed inside the very scheduling call that consumes it, from
///   live memory. It is the same estimator `admit_to_cpu` will use to refuse
///   the load minutes later, so dropping it does not rescue a request — it
///   only moves the refusal from the planner, where the plan can still change,
///   to the loader, where it cannot (report #025).
///
/// **So the relaxation spends the MARGIN before it spends the peer's own
/// number** (report #028). The routine bound already discounts what a peer
/// advertised by `scheduler::DELEGATE_VRAM_MARGIN`, precisely because the figure is a
/// moment out of date; that discount is the whole of what a stale figure can
/// justify reclaiming, and `max_hostable_layers_at_face_value` is the peer
/// taken at its word with the discount spent. A route that fits what peers
/// actually claimed is preferred over one that does not — on 2026-09-09 a peer
/// advertising 4096 MB was handed a 29-layer segment needing 5526 MB, twice in
/// eleven minutes, and refused it both times with exactly the figure it had
/// been advertising all along.
///
/// It is a PREFERENCE and not a wall, because report #025 is the other side of
/// the same coin: there the only route ran across a peer whose figure refused
/// it, and relaxing that figure was what kept the request alive. A self-report
/// we cannot re-ask must not fail a request outright. Hence four rungs rather
/// than a bound: [`PeersAtCeiling`](Self::PeersAtCeiling) still rescues #025, it
/// is simply no longer reached while a route that respects the peers' own
/// numbers is available.
///
/// **But not past what a peer could EVER hold** (a tester's report,
/// 2026-10-07). The rung was "peers held to nothing", and #025's rescue never
/// needed that: a current figure can be low because it is stale or because an
/// idle model holds memory admission will reclaim — never by more than the
/// peer's whole ceiling (`NodeCapability::model_memory_ceiling_mb`). Past
/// that, a plan is a refusal booked in advance: a whole Qwen 3.5 9B (6688 MB)
/// sent to a processor-only peer capped at 5200 MB, refused 8.8 s later from
/// another continent; 46 of a 30B's 48 layers sent to a 16 GB machine. A peer
/// advertising no ceiling (older than v0.3.230) stays unbounded, as before.
///
/// This is the shape every cluster scheduler settled on. Kubernetes filters
/// nodes on fit and never relaxes the memory predicate to place a pod — an
/// infeasible pod stays Pending with the shortfall itemised ("0/2 nodes are
/// available: 2 Insufficient memory"). Where overcommit IS allowed it is a
/// bounded, declared ratio between request and limit (OpenShift), not the
/// constraint being dropped. Omega's answer to a stale view is to resolve the
/// conflict at commit time and re-plan — which is what
/// `note_local_memory_refusal` already does here for the local node — never to
/// place beyond what the machine reported.
///
/// [`LocalUnbounded`](Self::LocalUnbounded) remains as a LAST resort, for when
/// not even our own bound leaves a route: there the local loader's itemised
/// refusal is a better answer than "no route", and the caller says so in its
/// log. It relaxes THIS node only, for the same reason — our loader is present
/// to be asked, and a peer's is not.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum CapacityBound {
    /// Every candidate is held to its figure, peers with our margin on top.
    Everyone,
    /// Peers are held to what they actually advertised, the margin spent;
    /// this node is still held to its loader's answer.
    PeersAtFaceValue,
    /// Peers are held only to what they could EVER hold
    /// (`NodeCandidate::max_hostable_layers_at_ceiling`). This is the rung
    /// that rescues report #025's machine, where the only route runs across a
    /// peer whose CURRENT figure refuses it — and a self-report we cannot
    /// re-ask is not allowed to fail a request outright. It sits BELOW
    /// `PeersAtFaceValue` so a route that fits what peers actually claimed is
    /// always preferred to one that does not.
    PeersAtCeiling,
    /// ...and this node's bound is released too. The loader decides, and its
    /// refusal names the shortfall. Peers stay at their ceiling: no loader of
    /// theirs is here to name anything.
    LocalUnbounded,
}

impl CapacityBound {
    /// Is THIS node held to the layer count its own loader says it can take?
    fn binds_local(self) -> bool {
        !matches!(self, Self::LocalUnbounded)
    }

    /// How many layers may this PEER be given under this bound? `None` means
    /// we cannot tell and so must not exclude it — never "no room".
    ///
    /// A peer that published its resident ranges is held to its room for NEW
    /// layers and charged `NodeCandidate::capacity_charge`; one that did not is
    /// held to its total and charged the width, as before (FUTURE_WORK #99).
    /// The ceiling is a total either way — resident layers occupy it too — so a
    /// peer charged its new layers is held to it LENIENTLY, never wrongly.
    /// Unrounded where the room is (`PublishedRoom`): what a held range costs
    /// a peer is a fraction of one layer.
    pub(super) fn peer_cap(self, c: &NodeCandidate) -> Option<f64> {
        let figure = match (self, c.published_room) {
            (Self::Everyone, Some(room)) => room.new_layers,
            (Self::PeersAtFaceValue, Some(room)) => room.new_layers_at_face_value,
            (Self::Everyone, None) => c.max_hostable_layers.map(f64::from),
            (Self::PeersAtFaceValue, None) => c.max_hostable_layers_at_face_value.map(f64::from),
            (Self::PeersAtCeiling | Self::LocalUnbounded, _) => None,
        };
        // Every rung, not only the last two: a peer whose CURRENT figure is
        // unknown is still never handed more than it could ever hold.
        super::clamp_room_to_ceiling(figure, c.max_hostable_layers_at_ceiling)
    }
}

/// Baseline transformer layer count used to scale a whole-model throughput
/// estimate down to a per-segment contribution. 32 matches Llama-7B and most
/// 7B Q4 models we benchmark against; arch-aware scaling would replace this
/// with the actual layer count from the GGUF metadata. Shared with
/// `parallax_allocator.rs` so the cost model stays consistent across the
/// scheduler and the offline allocator.
pub(super) const BASELINE_LAYER_COUNT: f32 = 32.0;

/// Should the capacity-derived split points be kept, given what they cost?
///
/// The sub-range emission is O(k²) per range in the points falling inside it,
/// so two extra points per candidate is cheap for a handful of holders and
/// quadratic at swarm scale. Measured with 42 candidates: keeping them took the
/// routing call from microseconds to **4.6 seconds**, which is on the request's
/// own scheduling path.
///
/// They are an enhancement — they let a capacity-respecting route be expressed
/// where no declared boundary falls at the right layer (report #029) — so when
/// they do not fit the budget the declared boundaries simply stand. Being
/// unable to express one good route is a worse outcome than a slow one only if
/// the search still finishes, and at swarm scale it does not.
///
/// Pure so it can be tested without driving the DP: the interesting property is
/// "dropped when they cost too much", and asserting that through wall-clock
/// time would be exactly the load-sensitive test this repo keeps paying for.
fn capacity_points_fit_budget(
    with_capacity: &[u32],
    clamped: &[(usize, (u32, u32))],
    cap: usize,
) -> bool {
    subrange_cost(with_capacity, clamped) <= cap
}

/// What emitting every sub-range implied by `points` would cost, in vertices.
///
/// The ONE definition, used by the budget decision above and by the
/// `split_enabled` check that governs the same emission. They were briefly two
/// copies of the same arithmetic — the defect this codebase names "one
/// invariant, N paths" — and two copies of a cost model drift into disagreeing
/// about what is affordable, which is the one thing they must agree on.
fn subrange_cost(points: &[u32], clamped: &[(usize, (u32, u32))]) -> usize {
    clamped
        .iter()
        .map(|(_, (lo, hi))| {
            let k = points.iter().filter(|&&p| p >= *lo && p <= *hi).count();
            k.saturating_mul(k.saturating_sub(1)) / 2
        })
        .sum()
}

/// What pricing a chain its HEAD leads needs to know of a candidate
/// (FUTURE_WORK #3 (a)). The default — nothing known — prices every chain as
/// driven from here, exactly as before, which is also what a peer without a
/// usable coordinate or either feature gets.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct RingFacts {
    /// The request may be handed to a split's head
    /// (`PromptPlan::head_may_lead` ← `remote_generate::request_may_be_led_by_its_head`),
    /// the same on every peer candidate of a plan.
    pub(super) request_may_be_led: bool,
    /// The peer's published network coordinate, kept only where usable
    /// (`NetworkCoord::is_usable`).
    pub(super) coord: Option<NetworkCoord>,
    /// It may be handed this model's split to lead: it advertises
    /// `features::DELEGATED_SPLIT` and has not declined the model lately
    /// (`SharedState::peer_may_lead`, the question
    /// `remote_generate::delegation_eligible` asks too).
    pub(super) leads_splits: bool,
    /// It advertises `features::PIPELINE_CHAIN`: it hands its activations to
    /// the next segment itself (`pipeline::plan_chain`), so a token crosses
    /// from peer to peer instead of back through whoever leads.
    pub(super) chains_forwards: bool,
}

/// How a segment is reached, which decides what its network costs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChainRole {
    /// This node coordinates: a remote segment short of the whole model is
    /// entered from here once per token.
    DrivenFromHere,
    /// The head of a chain it leads: handed the request ONCE, like a
    /// whole-model hand-off, and runs its own layers where it leads.
    LeadsTheChain,
    /// A later segment of a chain its head leads: entered once per token from
    /// the segment before it ([`led_hop_ms`]), never from here.
    InLedChain,
}

/// May `c` head a chain priced as led by it ([`chain_is_led_by_its_head`])?
fn may_lead_a_chain(c: &NodeCandidate, local: &NodeId) -> bool {
    &c.node_id != local
        && c.ring.request_may_be_led
        && c.ring.leads_splits
        && c.ring.chains_forwards
        && c.ring.coord.is_some()
}

/// May `c` be a later segment of a chain priced as led by its head?
fn may_join_a_led_chain(c: &NodeCandidate, local: &NodeId) -> bool {
    &c.node_id != local && c.ring.chains_forwards && c.ring.coord.is_some()
}

/// Is `segments` a chain the delegated split hands to its head, AND one this
/// cost model can price that way? The single answer, for the search's led
/// passes (via [`may_lead_a_chain`] / [`may_join_a_led_chain`]) and for
/// [`chain_cost_terms`], which every gate and the logged prediction read — so
/// the price a chain was chosen at is the price it is reported at.
///
/// The shape is `remote_generate::delegation_eligible`'s: two or more
/// segments, none of them this node's, the head holding layer 0 and
/// advertising `DELEGATED_SPLIT`, for a request the hand-off would take. Two
/// more conditions are this model's own: every peer forwards to the next
/// (`PIPELINE_CHAIN`; one that does not is round-tripped into by the head) and
/// has a usable coordinate, the only figure for a distance between two peers.
/// Where either is missing the chain is priced as driven from here, as before.
pub(super) fn chain_is_led_by_its_head(
    segments: &[PipelineSegment],
    candidates: &[NodeCandidate],
    local: &NodeId,
) -> bool {
    let find = |id: &NodeId| candidates.iter().find(|c| &c.node_id == id);
    let [head, rest @ ..] = segments else {
        return false;
    };
    !rest.is_empty()
        && head.layer_range.0 == 0
        && find(&head.node_id).is_some_and(|c| may_lead_a_chain(c, local))
        && rest
            .iter()
            .all(|s| find(&s.node_id).is_some_and(|c| may_join_a_led_chain(c, local)))
}

/// The tokens a round the price of this chain assumed
/// (`NodeCandidate::rounds_entered`), for the completion line: `None` for a
/// whole model, a split priced at one round a token (FUTURE_WORK #3 (d)), or a
/// chain its head leads that such chains' measured yield did not price
/// (`NodeCandidate::led_passes`, #492).
pub(super) fn chain_tokens_per_round(
    segments: &[PipelineSegment],
    candidates: &[NodeCandidate],
    local: &NodeId,
    num_layers: u32,
) -> Option<f32> {
    let [first, _, ..] = segments else {
        return None;
    };
    if chain_is_led_by_its_head(segments, candidates, local) {
        let c = candidates.iter().find(|c| c.node_id == first.node_id)?;
        let (passes, led) = (c.forward_passes(), c.led_passes());
        return (led < passes).then_some(passes / led);
    }
    // The figure the plan's own head and tail were priced with (#573, #3 (j5)).
    let priced = priced_for_split(candidates, segments, local);
    let c = priced.iter().find(|c| c.node_id == first.node_id)?;
    let passes = c.forward_passes();
    let rounds = c.rounds_entered(first.layer_range, 0, num_layers);
    (rounds < passes).then_some(passes / rounds)
}

/// How many attempts one intact answer from `c` takes — see `vertex_cost`.
fn attempts(c: &NodeCandidate) -> f32 {
    if c.expected_attempts.is_finite() && c.expected_attempts >= 1.0 {
        c.expected_attempts
    } else {
        1.0
    }
}

/// The one-way delay of a hop between two machines, ms: half the round trip
/// their coordinates predict. The ONE price of a hop between two other
/// machines — a chain its head leads here ([`led_hop_ms`]) and the far chain
/// auto-manage places parts for (`coverage::near_chain`, #318), so placement
/// plans the chains the router will choose.
pub(crate) fn hop_one_way_ms(from: &NetworkCoord, to: &NetworkCoord) -> f32 {
    from.distance_ms(to) / 2.0
}

/// What the hop from `from` into `to` costs a chain its head leads, over the
/// whole reply: the one-way delay between them, once per pass, scaled by
/// `to`'s attempts as the rest of its vertex is. Also the hop from the tail
/// back to the head, with `to` the head. `None` where either has no usable
/// coordinate.
///
/// The one-way delay is half the round trip the two coordinates predict —
/// Petals prices the same edge the same way (`_rtt_to_delay`: `rtt / 2`, from
/// the pings each server publishes to the next; `sequence_manager.py`, read
/// 2026-10-18). Checked against three peers here (2026-10-18): a warm
/// three-segment chain IT → BE → AU took ~400 ms a token, the hops so priced
/// plus its compute ~357; a round trip per hop would read ~670.
///
/// ⚠ Coordinates predict a NEAR pair poorly (60 ms for a 1 ms LAN link, the
/// same day): a led chain between close machines is priced high, never low,
/// so the error is on the side of the price as it stood.
pub(super) fn led_hop_ms(from: &NodeCandidate, to: &NodeCandidate) -> Option<f32> {
    let one_way = if from.node_id == to.node_id {
        0.0
    } else {
        hop_one_way_ms(&from.ring.coord?, &to.ring.coord?)
    };
    Some(one_way * to.led_passes() * attempts(to))
}

/// What entering the peer `c` a SECOND time in one chain adds to its price
/// there: a round trip a round, where the figure it is priced by holds one
/// already. A figure timed on a split's steps spreads ONE visit's trip over its
/// layers ([`vertex_cost_as`]), so a second run read as a few layers more, and
/// the cheapest chain cut a far peer's four layers into two visits (the 35B's
/// candidates of 2026-12-22: 238 ms a token unseen). Zero where the visit is
/// priced already: an unmeasured peer, a fixed cost a visit, the peer's own
/// word. Where a figure is priced as a visit and its layers
/// ([`NodeCandidate::visit_and_layer_ms`]) each run pays that visit, which is
/// less than the trip where the layers' own floor kept some of it: the rest is
/// added here. Asked by the search and by a plan's price alike.
fn second_visit_ms(c: &NodeCandidate, range: (u32, u32), ahead: u32, num_layers: u32) -> f32 {
    let holds_one_trip = c.observed_latency_ms_per_layer.is_some()
        && c.observed_fixed_ms_per_visit.is_none()
        && c.observed_latency_timed_on
            .is_none_or(|t| t.carries_the_round_trip());
    // An end that was timed is priced at its round and the whole trip to it.
    if !holds_one_trip || (is_a_splits_end(range, num_layers) && c.observed_tail_round.is_some()) {
        return 0.0;
    }
    let paid = c
        .visit_and_layer_ms(range, ahead)
        .map_or(0.0, |(visit, _)| visit);
    let unpaid = (c.latency_ms as f32 - paid).max(0.0);
    unpaid * c.rounds_entered(range, ahead, num_layers) * attempts(c)
}

/// Compute per-vertex cost for a (candidate, range) pair, as a chain this
/// node drives — every caller but the led chain's pricing — and as the start
/// of that machine's run (nothing of it ahead, [`layers_ahead_in_run`]).
pub(super) fn vertex_cost(
    c: &NodeCandidate,
    range: (u32, u32),
    local: &NodeId,
    num_layers: u32,
    prompt_tokens: Option<u32>,
) -> VertexCost {
    vertex_cost_as(
        c,
        range,
        local,
        num_layers,
        prompt_tokens,
        ChainRole::DrivenFromHere,
        0,
    )
}

/// Does `range` end the model in a split, where that is priced at what it takes
/// ([`tail_beyond_its_layers_ms`])?
fn is_a_splits_end(range: (u32, u32), num_layers: u32) -> bool {
    range.1 == num_layers && range.0 != 0 && super::tail_work_is_priced()
}

/// What a round takes `c` beyond `per_layer_ms` a layer where `range` ENDS the
/// model in a split (FUTURE_WORK #777): the output head, and the next guesses
/// where a small model draws them there. 0 for any other range — a whole run is
/// timed whole.
///
/// Timed ([`SharedState::observed_tail_round`](crate::daemon::state::SharedState::observed_tail_round)):
/// the round, and the trip to it (`round_trip_ms`), less what this vertex is
/// charged already: its layers at the figure it is priced with, and its visit
/// (`visit_ms`). So a figure or a fitted cost a visit that holds some of it (a
/// one-row step this computer ended a split with) is not charged twice, and
/// the width it was timed at is priced at what it took.
///
/// Until then, the output head as its weight in average layers — but not beside
/// a figure timed on decode steps, which may hold it. The guesses have no
/// prior: an end never timed reads cheaper than it may be, is taken once, and
/// is then known; read dearer, it would never be timed.
///
/// Prior art: Parallax adds the `lm_head` once beside `layers × decoder`
/// (`scheduling/node.py`), prima.cpp charges the output layer to the head
/// device alone (Eq. 12), and speculative decoding charges the drafting a round
/// (Leviathan § 3.8, Sequoia's `t(n) + d·c`). None spreads either over layers:
/// that is wrong at every other width.
fn tail_beyond_its_layers_ms(
    c: &NodeCandidate,
    range: (u32, u32),
    num_layers: u32,
    per_layer_ms: f32,
    visit_ms: f32,
    round_trip_ms: f32,
) -> f32 {
    if !is_a_splits_end(range, num_layers) {
        return 0.0;
    }
    if let Some(timed) = c.observed_tail_round {
        let charged = visit_ms + timed.layers as f32 * per_layer_ms;
        return (timed.ms + round_trip_ms - charged).max(0.0);
    }
    if c.observed_latency_timed_on
        .is_some_and(|t| t.carries_the_round_trip())
    {
        return 0.0;
    }
    let head_in_layers = c.range_weights.as_ref().map_or(0.0, |w| {
        w.excess_layers((num_layers.saturating_sub(1), num_layers), &[])
    });
    head_in_layers.max(0.0) as f32 * per_layer_ms
}

/// Compute per-vertex cost for a (candidate, range) pair in `role`.
///
/// Cost priority for `compute_ms`:
/// 1. Observed per-layer latency EMA if the candidate has any samples (Phase B).
///    This folds the remote peer's per-segment wall-clock (already includes both
///    compute and any peer-side queuing/load) into the DP objective, so the
///    `network_ms` term doesn't double-count load here.
/// 2. Static `est_tokens_per_sec` capability estimate when no observations exist.
/// 3. `UNKNOWN_COMPUTE_MS` when neither is available — deliberately non-zero,
///    because a free unmeasured candidate outranks every measured one.
fn vertex_cost_as(
    c: &NodeCandidate,
    range: (u32, u32),
    local: &NodeId,
    num_layers: u32,
    // How long the prompt is, when the caller knows. `None` leaves the prefill
    // term at zero, which is exactly the cost model as it stood before prompt
    // length was threaded through — so an offline allocation or a test that
    // does not have a prompt prices requests exactly as it always did.
    prompt_tokens: Option<u32>,
    role: ChainRole,
    // Layers of the same machine's run before `range` in the chain
    // ([`layers_ahead_in_run`]): they take the card first.
    ahead: u32,
) -> VertexCost {
    let is_local = &c.node_id == local;
    let layers = (range.1 - range.0) as f32;
    // The one shape that escapes per-token network: a remote peer covering the
    // WHOLE model. That is delegated in a single message and decodes remotely,
    // streaming tokens back, so the coordinator round-trips into it once for the
    // entire request.
    //
    // Every other remote segment is entered once per token, including one that
    // starts at layer 0. The coordinator drives each hop, so after sampling
    // token t it must hand the new token back to the first segment — a remote
    // 0..k of a split pays the round trip exactly as a mid-chain segment does.
    // This used to be keyed on `range.0 != 0`, which charged a remote first
    // segment its network ONCE and so quietly subsidised splitting: the routing
    // model could not see most of the cost of the boundary it was choosing.
    let covers_whole_model = range.0 == 0 && range.1 == num_layers;
    // A chain its head leads (FUTURE_WORK #3 (a)): the head is handed the
    // request once, as a whole model is; a later segment is entered per token
    // from the segment before it, which `led_hop_ms` prices beside this.
    let (delegated_whole_model, entered_per_token) = match role {
        ChainRole::DrivenFromHere => (
            !is_local && covers_whole_model,
            !is_local && !covers_whole_model,
        ),
        ChainRole::LeadsTheChain => (true, false),
        ChainRole::InLedChain => (false, false),
    };
    let in_led_chain = role == ChainRole::InLedChain;

    // Pick the observation measured on the shape being priced, and never
    // substitute one for the other.
    //
    // A mid-chain decode sample carries the coordinator's round trip amortised
    // over whatever layers that segment owned; a delegated sample carries none.
    // Reusing the mid-chain figure for a delegated vertex therefore charges a
    // round trip several times over for a trip that vertex never makes —
    // measured at ~2.7x for a 16-layer delegation priced from a 6-layer
    // observation, and the reason the router kept choosing a split that ran
    // 11.2s where delegating ran 11.2s → 17.8s the other way.
    //
    // Where the delegated figure is missing, the mid-chain one is still used —
    // as an UPPER BOUND, which is what it honestly is. It contains everything
    // the delegated cost contains plus a round trip, so a peer it says is slow
    // really is slow, and the error is in the safe direction.
    //
    // Discarding it and falling through to the static estimate was tried and is
    // worse: a peer measured at 107 ms/layer would be re-priced at the
    // `UNKNOWN_COMPUTE_MS` prior of 25, so a candidate we have measured and
    // found slow would outrank one we know nothing about. That is the exact
    // failure that constant was raised from 0 to prevent, reintroduced through
    // a different door — four existing tests caught it.
    //
    // The overcharge is therefore bounded and self-correcting: it applies only
    // until this peer serves one delegated request, after which the
    // right-shaped figure takes over. `partial_ranges` is off by default, so a
    // single holder is routed the whole model and earns that sample on its
    // first request.
    // A later segment of a led chain is not round-tripped into from here
    // either, so the figure that carries no round trip of ours is the right one
    // there too, and the mid-chain one its upper bound.
    //
    // This node's own whole run is priced the same way (FUTURE_WORK #3 (j3)):
    // from what its whole replies DELIVERED, each token after the first over
    // the model's layers, its drafter's guesses included
    // (`SharedState::note_own_whole_run`). One pass a token at the priors read
    // a 14B's run here at ~4.2 tok/s where it ran 11-15, and twelve of twelve
    // requests went to a 3060 abroad delivering 5.4 (2026-11-13).
    let own_whole_run = is_local && covers_whole_model && role == ChainRole::DrivenFromHere;
    // ...and the bound is not left as the price where our own figures can
    // take the link out of it: a split's decode steps crossed our round trip
    // each step, a hand-off crosses it once a reply
    // (`NodeCandidate::decode_figure_off_our_link`; without it the bound kept
    // Qwen3.6-35B-A3B off a 3060 that runs it whole 8x faster than the split,
    // and nothing ever timed the hand-off that would have corrected it).
    let off_our_link =
        if (delegated_whole_model || in_led_chain) && c.observed_delegated_ms_per_layer.is_none() {
            c.observed_latency_ms_per_layer.and_then(|figure| {
                c.decode_figure_off_our_link(
                    figure,
                    DecodePrice::Prior { range, ahead }.ms_per_layer(c),
                )
            })
        } else {
            None
        };
    // A segment entered from here each pass crosses our link each pass, once
    // whatever its width: the trip its figure spreads over the layers it was
    // timed at is charged as the visit it is, and to a run's first part only.
    let entered = entered_per_token
        .then(|| c.visit_and_layer_ms(range, ahead))
        .flatten();
    let observation = if delegated_whole_model || in_led_chain || own_whole_run {
        c.observed_delegated_ms_per_layer
            .or(off_our_link)
            .or(c.observed_latency_ms_per_layer)
    } else {
        entered
            .map(|(_, layer)| layer)
            .or(c.observed_latency_ms_per_layer)
    };

    // ONE round trip a pass: `latency_ms` is already a round trip
    // (`PeerInfo::round_trip_ms`, what one exchange with the peer costs),
    // and a pass driven from here crosses it once — the forward out, the
    // result back — as Petals charges `rtt / 2` an edge
    // (`sequence_manager.py`, `_rtt_to_delay`) and `led_hop_ms` half the
    // coordinates' round trip a hop. It was `2 * latency_ms`, written as
    // though the figure were one way: the 70B's checks to a 3060 in
    // Australia answered in 1,145 ms at the least, its ~400 ms round trip
    // inside that once, and were priced 800 ms of network a pass on top of
    // the compute (FUTURE_WORK #3 (h), 2026-10-29). Charged by both branches
    // below where the figure does not already hold it.
    let round_trip_a_pass = if is_local || in_led_chain {
        0.0
    } else {
        c.latency_ms as f32
    };

    // When we have an observed per-layer latency timed on DECODE steps, it
    // already includes the peer's segment wall-clock round-trip (compute +
    // peer-side load). Fold the whole `segment_ms` into `compute_ms` and skip
    // the static round-trip network term to avoid double-counting. When we
    // don't have an observation yet, use the traditional two-part cost
    // (network + static compute estimate).
    let (base_network_ms, per_layer_ms) = if let Some(obs_per_layer) = observation {
        // A measured peer's segment time is `fixed + per_layer × layers`, and
        // the fixed half is what a visit costs before any layer is computed —
        // scheduling, worker IPC, cache handling, that peer's own load. Where
        // the samples could tell the two apart, charge it as the per-visit term
        // so it scales with VISITS rather than with layers.
        //
        // ⚠ The measurement that makes this necessary: a peer given 2 of 32
        // layers took a chain from 152 ms/token to 3768 (gotcha #659). Priced
        // proportionally those 2 layers cost a sixteenth of the peer, which is
        // exactly why the router put them there. And the fixed cost is NOT the
        // round trip — on this fleet a peer 1043 ms away is five times faster
        // than one at 643 — so it cannot be derived from `latency_ms` and is
        // measured instead.
        //
        // With no fit the observation is the proportional EMA, which carries
        // the round trip inside it: taken out and charged here where the width
        // it was timed at is known (`visit_and_layer_ms`), else left in it, and
        // adding a network term beside that would double-count.
        //
        // In a led chain the visit is the predecessor's, not ours: what is
        // left of the fixed cost once OUR round trip to the peer is taken out
        // of it is that peer's own per-visit work, and the hop into it is
        // priced by `led_hop_ms` (#3 (a)).
        let fixed = c
            .observed_fixed_ms_per_visit
            .or(entered.map(|(visit, _)| if ahead == 0 { visit } else { 0.0 }))
            .unwrap_or(0.0);
        let per_visit = if in_led_chain {
            (fixed - c.latency_ms as f32).max(0.0)
        } else {
            fixed
        };
        // ⚠ A figure timed only on PROMPT passes carries almost none of our
        // round trip: a pass crosses it once for every position it carries,
        // and the figure is scaled to one (`peer_speed::TimedOn::PromptPasses`).
        // A peer that only ever runs CHAINED has nothing else — no chained
        // check is timed — so a 5090 217 ms away read 3.0 ms a layer and a
        // Gemma 4 31B split across two far computers was priced ~358 ms a
        // token against ~580 measured (gotcha #1073, FUTURE_WORK #427). Such a
        // vertex is entered per token like any other and pays the round trip
        // an unmeasured peer pays. Only where it is entered from here: a
        // whole-model hand-off pays its trip once, a led chain's hops are
        // `led_hop_ms`'s.
        let round_trip_not_in_the_figure = if entered_per_token
            && c.observed_latency_timed_on
                .is_some_and(|t| !t.carries_the_round_trip())
        {
            round_trip_a_pass
        } else {
            0.0
        };
        // The hand-off's one trip, where the figure it is priced by was taken
        // off our link above: it is still crossed, once a reply.
        let hand_off_trip = if delegated_whole_model && off_our_link.is_some() {
            round_trip_a_pass
        } else {
            0.0
        };
        (
            per_visit + round_trip_not_in_the_figure + hand_off_trip,
            obs_per_layer,
        )
    } else {
        let network = round_trip_a_pass;
        // The static prior, priced as one of THIS model's layers (#250), on
        // the device each layer of the range runs on.
        (network, DecodePrice::Prior { range, ahead }.ms_per_layer(c))
    };
    let decode_price = if observation.is_some() {
        DecodePrice::Measured {
            ms: per_layer_ms,
            range,
            ahead,
        }
    } else {
        DecodePrice::Prior { range, ahead }
    };
    // ⚠ Never the PROMPT of this node's own whole run: its delivered figure is
    // a token's time with the drafter's guesses folded in, a third of one
    // pass or less, and a prompt read from it would be priced a third of what
    // it takes. That prompt is priced as it was before the figure existed.
    let prompt_decode_price = match c.observed_latency_ms_per_layer {
        _ if !(own_whole_run && c.observed_delegated_ms_per_layer.is_some()) => decode_price,
        Some(ms) => DecodePrice::Measured { ms, range, ahead },
        None => DecodePrice::Prior { range, ahead },
    };

    // Compute is per forward pass, and a request is many passes. Scaling every
    // candidate by the same factor leaves their relative order untouched, but it
    // puts compute in the same units as the per-token network term below, so the
    // two can be compared at all. How many: `ASSUMED_FORWARD_PASSES`, or fewer
    // where the reply may not use that many tokens — which is what weighs the
    // once-per-request terms below (the prompt, a load, a hand-off's one trip)
    // against the per-token ones for a short reply.
    // A chain driven from here is entered once a ROUND, which may carry
    // several guessed tokens (`NodeCandidate::rounds_entered`, #3 (d)); a led
    // chain's head guesses with what it holds, credited only where such
    // chains were timed here (`NodeCandidate::led_passes`, #492).
    let passes = match role {
        ChainRole::DrivenFromHere => c.rounds_entered(range, ahead, num_layers),
        ChainRole::LeadsTheChain | ChainRole::InLedChain => c.led_passes(),
    };
    // A chain its head leads keeps its own: what such chains yielded was timed
    // against the led pass as it is priced (`led_pass_ms`, #492).
    let beyond_its_layers = if role == ChainRole::DrivenFromHere {
        // A run's second part is entered with its first, which paid the visit:
        // that much of it, not the whole trip where the layers kept the rest.
        let visit_ms = match entered {
            Some((visit, _)) if ahead > 0 && c.observed_fixed_ms_per_visit.is_none() => visit,
            _ => base_network_ms,
        };
        tail_beyond_its_layers_ms(
            c,
            range,
            num_layers,
            per_layer_ms,
            visit_ms,
            round_trip_a_pass,
        )
    } else {
        0.0
    };
    let compute_ms = (per_layer_ms * layers + beyond_its_layers) * passes;

    // The asymmetry the model was missing. Every remote segment short of the
    // whole model is round-tripped into for every token; only a delegated whole
    // model pays its network once, because it decodes remotely on its own.
    let network_ms = if entered_per_token || in_led_chain {
        base_network_ms * passes
    } else {
        base_network_ms
    };

    let load_ms = c.load * LOAD_COMPENSATOR_MS;

    // Reading the prompt. Nothing in this cost model used to price it at all:
    // every candidate was charged a fixed `ASSUMED_FORWARD_PASSES` of DECODE
    // and a ten-token request was routed identically to a ten-thousand-token
    // one. That is not a rounding error — prefill is linear in prompt length,
    // and the hardware spread on prefill (~55x between a graphics card and a
    // processor here) is an order of magnitude wider than the ~6x on decode
    // that the model did price. A 5000-token agentic system prompt is ~140s of
    // prefill on a CPU node against ~2.5s on a GPU one.
    //
    // Kept as a separate term rather than folded into `compute_ms` so the two
    // can be reported and reasoned about apart — they scale with different
    // things and a future measurement will want to check them separately.
    // A vertex reads only what is not already held where it runs
    // (`NodeCandidate::prompt_tokens_held`). A whole-model run: what its
    // worker's prefix cache holds — the one shape that goes through
    // `Generate`, the path that looks the cache up; without it a warm
    // processor node was priced as a cold one, and an agent's second turn left
    // a 9,200-token cache hit for an 847 s chain (field report 2026-09-26,
    // `cached_prefix`). Only the local candidate carries that credit, so a
    // delegated whole model is unaffected. A segment of a split: the opening
    // this node believes it holds for exactly this range, which the split's
    // prompt pass resumes past (#10); without it two WARM peers were told
    // apart by speed alone, and the conversation's next turn could go to the
    // one holding another conversation and read its whole prompt again. The
    // same figure shortens the transfer below: the held positions are never
    // sent.
    let prompt_tokens =
        prompt_tokens.map(|tokens| tokens.saturating_sub(c.prompt_tokens_held(range, num_layers)));
    let prefill_ms = match prompt_tokens {
        None => 0.0,
        Some(0) => 0.0,
        Some(tokens) => {
            prefill_ms_per_layer(c, tokens, prompt_decode_price, range == (0, num_layers)) * layers
        }
    };

    // Scale the whole vertex by how many attempts it takes to get one intact
    // answer out of this peer.
    //
    // Not a tuning knob: if a fraction `p` of replies from a peer arrive whole,
    // then one whole reply costs `1/p` of everything — network, compute and
    // queueing alike, since a lost reply wastes all three. A reliable or
    // unmeasured path multiplies by 1 and nothing changes.
    //
    // This exists because the previous thing steering traffic away from a lossy
    // link was an accident: a truncated stream poisoned the peer's SPEED, which
    // was wrong about why (a network fault read as slow hardware) and right
    // about where not to send work. Removing the mis-attribution removed the
    // avoidance with it, so the avoidance is now stated deliberately, in the
    // one term that can express it honestly.
    // Moving the prompt pass's activations, at the throughput we have MEASURED
    // to this peer rather than at a ping.
    //
    // The gap this closes is the one a contributor's netem lab found from
    // outside (issue #21): a peer at 60 ms with 3% loss sorted ahead of one at
    // 81 ms with none, while being 2.9x slower on a 513 KB round trip. Loss is
    // absorbed by TCP retransmission, so it never appears as a failed forward —
    // only as a slower one — which is why the delivery-ratio term cannot see
    // it and why nothing here could until throughput was measured at all.
    //
    // Three things this deliberately does NOT do.
    //
    // - **It does not apply to a segment that starts at layer 0.** That one
    //   receives the PROMPT (`ActivationUnits::PromptBytes`, a few bytes per
    //   token); hidden states are what the segments after it receive, and they
    //   are three orders of magnitude larger. Charging a transfer that does not
    //   happen would penalise exactly the split the search should be free to
    //   choose.
    // - **It charges the inbound direction only.** The return payload varies by
    //   shape (a mid-chain segment returns hidden states, the last returns
    //   tokens) and the network term already carries the round trip. A
    //   conservative, clearly-stated term beats a speculative one on a cost
    //   model whose calibration is itself an open question
    //   (`ASSUMED_FORWARD_PASSES`, see docs/FUTURE_WORK.md).
    // - **Unknown throughput charges nothing**, so a peer we have never sent a
    //   large forward to is priced exactly as it was before this term existed.
    //   The standing contract of every routing input here, and what keeps a
    //   mixed-version swarm routable.
    let transfer_ms = match (prompt_tokens, c.goodput_bytes_per_sec) {
        (Some(tokens), Some(bps))
            if tokens > 0 && bps > 0 && (entered_per_token || in_led_chain) && range.0 != 0 =>
        {
            let bytes = tokens as f64 * c.activation_bytes_per_token as f64;
            (bytes / bps as f64 * 1000.0) as f32
        }
        _ => 0.0,
    };

    let attempts = attempts(c);
    // What the candidate must read in before it can start: the layers of this
    // range it does not hold, at its own load speed. This node is charged its
    // own figure too — leaving it out would make a cold peer look cheaper than
    // a cold local route, the direction #129 already erred in.
    let cold_load_ms = c.cold_load_ms(range);
    VertexCost {
        network_ms: network_ms * attempts,
        compute_ms: compute_ms * attempts,
        load_ms: load_ms * attempts,
        prefill_ms: prefill_ms * attempts,
        // Scaled like the rest: a lost reply wastes the bytes already moved.
        transfer_ms: transfer_ms * attempts,
        cold_load_ms,
    }
}

/// What prices a candidate's decode in a router's model: a figure measured
/// on it, or the static prior for a range, which knows the device each of the
/// range's layers runs on (`NodeCandidate::layers_by_device`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum DecodePrice {
    /// `ms` per layer, measured (or a neutral stand-in) over `range`: one
    /// figure for every layer, whatever device it ran on. The range is kept
    /// for the PROMPT, which reads at each device's own rate
    /// ([`prompt_speedup_over`]).
    Measured {
        ms: f32,
        range: (u32, u32),
        ahead: u32,
    },
    /// The static prior over `range`, `ahead` layers of the same machine's
    /// run before it ([`layers_ahead_in_run`]).
    Prior { range: (u32, u32), ahead: u32 },
}

impl DecodePrice {
    /// ms per layer of one decode pass.
    pub(super) fn ms_per_layer(self, c: &NodeCandidate) -> f32 {
        match self {
            Self::Measured { ms, .. } => ms,
            Self::Prior { range, ahead } => c.prior_ms_per_layer_over(range, ahead),
        }
    }

    /// The range this decode figure prices, and how many layers of the same
    /// machine's run come before it.
    fn range_ahead(self) -> ((u32, u32), u32) {
        match self {
            Self::Measured { range, ahead, .. } | Self::Prior { range, ahead } => (range, ahead),
        }
    }
}

/// How many times faster `c` reads `tokens` of a prompt over `range` than it
/// writes one token there, from the device-class priors: each device's share of
/// the decode time at its own ratio. One device's ratio where every layer runs
/// on one ([`PREFILL_SPEEDUP_GPU`], [`PREFILL_SPEEDUP_CPU`]); a layer beside a
/// card computes on that card too, once its weights are copied there
/// ([`PREFILL_SPEEDUP_BESIDE_A_CARD`]) — never priced over the processor
/// reading it, which is what a computer out of card memory falls back to.
///
/// A mixture-of-experts layer keeps the processor's ratio: its share here is
/// the experts ONE token reads, and a piece copies every expert any of its
/// tokens chose — nearly all of them, 16 times that share for 8 of 128.
///
/// ⚠ **A measured decode figure is a blend of both devices, and so is the
/// ratio it is divided by** (#430, 2026-11-11). It was divided by the CARD's
/// 40 whenever the machine had one, then by the processor's 4.5 for the layers
/// beside it, which no machine with a card reads at (#707). Where one does
/// fall back, its own measured rate (`observed_prompt_rate`) and a hand-off's
/// floor overrule this. Prior art: Petals measures a server's prompt rate on
/// its own (`throughput.py`, `forward_rps` from a 1,024-token pass, apart from
/// `inference_rps`).
fn prompt_speedup_over(c: &NodeCandidate, range: (u32, u32), ahead: u32, tokens: u32) -> f32 {
    let first_speedup = if c.has_gpu {
        PREFILL_SPEEDUP_GPU
    } else {
        PREFILL_SPEEDUP_CPU
    };
    let (first, beside) = c.layers_by_device(range, ahead);
    if beside == 0 {
        return first_speedup;
    }
    // Each device's share of the decode (a mixture-of-experts layer beside
    // the card is mostly the card's, #481 (1)) at its own ratio.
    let (card, processor) = c.decode_ms_by_device(range, ahead);
    let on_the_processor = card / first_speedup + processor / PREFILL_SPEEDUP_CPU;
    let has_a_card_to_read_on = c.has_gpu
        && c.card_layers.is_some_and(|on_card| on_card > 0)
        && c.experts_share <= 0.0
        && tokens as usize >= crate::inference::layers::PROMPT_ON_CARD_MIN_TOKENS;
    let read = if has_a_card_to_read_on && prices_a_prompt_as_it_is_read() {
        let piece = (tokens as f32).min(COPIED_PIECE_TOKENS) / COPIED_PIECE_TOKENS;
        let computed = (first + beside) as f32 * c.prior_ms_per_layer() / first_speedup;
        let copied = processor / (PREFILL_SPEEDUP_BESIDE_A_CARD * piece);
        (computed + copied).min(on_the_processor)
    } else {
        on_the_processor
    };
    if !read.is_finite() || read <= 0.0 {
        return first_speedup;
    }
    (card + processor) / read
}

/// How many layers of the same machine's run come before a segment of a
/// chain: the width of the segments on that machine immediately before it,
/// back to back — `run_before` when the previous segment is the same
/// machine's, else none. The search and [`chain_cost_terms`] both ask it, so a
/// chain is chosen at the price it is reported at.
///
/// Back-to-back segments on one machine are ONE range to its loader
/// (`PipelineScheduler::merge_contiguous`), which fills its card from that
/// range's first layer; the search already holds such a run to its memory
/// bound as the merged range. Priced each as if it began the run, three
/// segments of this node's 14B — its card holds 23 of 48 layers — were priced
/// as 48 on the card, 17.5 s against 29.5 s for the same run priced whole, and
/// that all-local chain undercut every split (2026-10-29). A peer's run that
/// starts after another machine's segment begins afresh, as the loader prices
/// it. THIS node's later run does not: one worker holds every run the chain
/// gives it, so the card it finds is what its earlier runs left
/// (`earlier_runs_here`, their widths; 0 for a peer's segment). Begun afresh,
/// a second run here was priced on a card the first had filled, and with the
/// model's two ends on one worker ([`ends_here_together`]) the search moved a
/// peer's card layers onto this node's processor
/// (`a_card_short_of_the_whole_model_shares_the_rest_with_a_peers_card`).
/// `SWARMLLM_ENDS_HERE_TOGETHER=0` prices it afresh, as before.
pub(super) fn layers_ahead_in_run(
    same_machine_as_previous: bool,
    run_before: u32,
    earlier_runs_here: u32,
) -> u32 {
    if same_machine_as_previous {
        run_before
    } else if ends_here_together() {
        earlier_runs_here
    } else {
        0
    }
}

/// What reading `tokens` of a prompt costs `c`, in ms per layer — the ONE
/// prefill rate, which the search's [`vertex_cost`] and the greedy fallback
/// both charge. `decode` is whatever prices the candidate's decode in the
/// caller's model, the stand-in until a prefill is measured. `whole_model`:
/// the vertex is every layer of the model on `c` — a hand-off, whose prompt
/// the peer's own hand-offs have timed at no less than
/// `observed_whole_prompt_floor_ms_per_layer_token` (#430). That figure is a
/// FLOOR, never a discount: a 27B priced 170 s on a peer that took 430-590 s
/// ran out of its 600 s wait, and only a price that can rise corrects it.
pub(super) fn prefill_ms_per_layer(
    c: &NodeCandidate,
    tokens: u32,
    decode: DecodePrice,
    whole_model: bool,
) -> f32 {
    let floor = c
        .observed_whole_prompt_floor_ms_per_layer_token
        .filter(|_| whole_model)
        .map_or(0.0, |floor| floor * tokens as f32);
    // Derived from whatever prices its decode, using the device-class prior. A
    // decode figure is a per-TOKEN cost, so a prompt of N tokens costs N of
    // them, divided by how much faster this machine reads than writes over the
    // range — per device where it runs on two (`prompt_speedup_over`), whether
    // the decode figure is the prior or measured: a measured one is the same
    // blend of both.
    let (range, ahead) = decode.range_ahead();
    // A split's decode steps crossed our link once each, and a prompt crosses
    // it in a few pieces: the round trip is not the peer's reading, and N
    // tokens do not pay it N times (#707). Only out of the figure that holds
    // it — a hand-off's own never did.
    let written = match decode {
        DecodePrice::Measured { ms, .. }
            if c.observed_latency_ms_per_layer == Some(ms) && prices_a_prompt_as_it_is_read() =>
        {
            c.decode_figure_off_our_link(ms, c.prior_ms_per_layer_over(range, ahead))
                .unwrap_or(ms)
        }
        _ => decode.ms_per_layer(c),
    };
    let prior = written / prompt_speedup_over(c, range, ahead, tokens);
    // Held inside what this peer's own prompts have shown, for exactly this
    // work (`PromptRate`, #699): ms per layer per token, never per activation
    // byte — hidden states cross as Q8_0 at the model's own width, so a byte
    // figure priced at a nominal width read a 70B's own prompt at 1.88× its
    // time (2026-11-12).
    let rate = c
        .observed_prompt_rate
        .map_or(prior, |seen| seen.held(prior));
    let priced = rate * tokens as f32;
    priced.max(floor)
}

/// What a whole chain is priced at: the sum of its segments' vertex costs, in
/// the same milliseconds `vertex_cost` speaks. A segment whose node is not
/// among `candidates` contributes nothing, which cannot happen for a chain the
/// DP produced from those candidates.
///
/// Exists so the caller can put the number it is about to act on in the log
/// beside the alternative it is giving up — the search itself returns only the
/// winning segments, and "the pipeline was cheaper" is unverifiable without
/// both figures.
pub(super) fn chain_cost_ms(
    segments: &[PipelineSegment],
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
    num_layers: u32,
    prompt_tokens: Option<u32>,
) -> f32 {
    chain_cost_terms(
        segments,
        candidates,
        local_node_id,
        num_layers,
        prompt_tokens,
    )
    .total()
}

/// [`chain_cost_ms`] term by term: each [`VertexCost`] field summed over the
/// chain's segments. The total is its `total()`, so the two cannot disagree.
///
/// A chain its head leads ([`chain_is_led_by_its_head`]) is priced as the
/// search's led pass prices it: the head handed the request once, each later
/// segment entered from the one before it, and the hop from the tail back to
/// the head — those hops in `network_ms`.
pub(super) fn chain_cost_terms(
    segments: &[PipelineSegment],
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
    num_layers: u32,
    prompt_tokens: Option<u32>,
) -> VertexCost {
    // A split is priced for its own head and tail (#573, #3 (j5),
    // [`route_each_tail`]).
    let priced = priced_for_split(candidates, segments, local_node_id);
    let candidates: &[NodeCandidate] = &priced;
    let find = |id: &NodeId| candidates.iter().find(|c| &c.node_id == id);
    let led = chain_is_led_by_its_head(segments, candidates, local_node_id);
    let role = |i: usize| match (led, i) {
        (false, _) => ChainRole::DrivenFromHere,
        (true, 0) => ChainRole::LeadsTheChain,
        (true, _) => ChainRole::InLedChain,
    };
    // Every hop a token makes in a led chain, the closing one included; none
    // for a chain driven from here, whose round trips are in its vertices.
    let hops_ms: f32 = if led {
        let ring: Vec<&NodeCandidate> = segments.iter().filter_map(|s| find(&s.node_id)).collect();
        ring.iter()
            .zip(ring.iter().cycle().skip(1))
            .filter_map(|(from, to)| led_hop_ms(from, to))
            .sum()
    } else {
        0.0
    };
    // Each segment priced as the search priced it: what the same machine's
    // run had before it, back to back, takes the card first.
    let mut run_before = 0u32;
    let mut here_before = 0u32;
    let mut terms = segments
        .iter()
        .enumerate()
        .filter_map(|(i, seg)| {
            let same = i > 0 && segments[i - 1].node_id == seg.node_id;
            let here = &seg.node_id == local_node_id;
            let width = seg.layer_range.1.saturating_sub(seg.layer_range.0);
            let ahead = layers_ahead_in_run(same, run_before, if here { here_before } else { 0 });
            run_before = ahead + width;
            if here {
                here_before += width;
            }
            // Entered before, with another machine between: only a peer whose
            // visits the search counts ([`capped_peer_takes`]).
            let again =
                !led && !here && !same && segments[..i].iter().any(|s| s.node_id == seg.node_id);
            find(&seg.node_id).map(|c| {
                let mut cost = vertex_cost_as(
                    c,
                    seg.layer_range,
                    local_node_id,
                    num_layers,
                    prompt_tokens,
                    role(i),
                    ahead,
                );
                if again && c.max_hostable_layers.is_some() {
                    cost.network_ms += second_visit_ms(c, seg.layer_range, ahead, num_layers);
                }
                cost
            })
        })
        .fold(VertexCost::default(), |sum, v| VertexCost {
            network_ms: sum.network_ms + v.network_ms,
            compute_ms: sum.compute_ms + v.compute_ms,
            load_ms: sum.load_ms + v.load_ms,
            prefill_ms: sum.prefill_ms + v.prefill_ms,
            transfer_ms: sum.transfer_ms + v.transfer_ms,
            cold_load_ms: sum.cold_load_ms + v.cold_load_ms,
        });
    terms.network_ms += hops_ms;
    terms
}

/// What ONE more pass of a chain its head leads costs, by the price it was
/// chosen at ([`chain_cost_terms`]), before any yield of such chains is
/// credited — the figure its decode, timed on this node's clock, is measured
/// against (`SplitRounds::record_led`, #492). The price at two passes less the
/// price at one: what is paid once a request (the hand-off, the prompt, a
/// load) cancels, every per-pass term (hops, compute, a later segment's
/// network) stays. `None` for a chain this node drives or one not led.
pub(super) fn led_pass_ms(
    segments: &[PipelineSegment],
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
    num_layers: u32,
) -> Option<f32> {
    if !chain_is_led_by_its_head(segments, candidates, local_node_id) {
        return None;
    }
    let at = |passes: u32| {
        let held: Vec<NodeCandidate> = candidates
            .iter()
            .cloned()
            .map(|mut c| {
                c.reply_tokens_at_most = Some(passes);
                c.reply_tokens_expected = None;
                c.split_tokens_per_round_led = None;
                c
            })
            .collect();
        chain_cost_terms(segments, &held, local_node_id, num_layers, None).total()
    };
    let pass_ms = at(2) - at(1);
    (pass_ms.is_finite() && pass_ms > 0.0).then_some(pass_ms)
}

/// Route layers [0, num_layers) across candidates using shortest-path DP.
///
/// Returns segments covering [0, num_layers) in order, or the SwarmError from
/// an empty search space if the DAG has no source/sink path. Callers should
/// fall back to the greedy assigner on error.
/// How often the prompt-trust stand-down may be logged, per process.
///
/// The condition is persistent — a docked peer is the only layer-0 holder
/// until someone's trust score or holdings change — and `assemble_pipeline_for`
/// runs the search up to three times per assembly as it relaxes
/// [`CapacityBound`], with the dashboard's route preview calling it too. So the
/// unrate-limited form emitted three WARN lines per request, for ever, with no
/// state change that could ever silence it. That is the shape
/// `manifest::note_manifest_rejection` exists for: **anything that repeats on a
/// timer will be repeated at you for ever, so the first question about such a
/// line is what silences it.**
const PROMPT_TRUST_WARN_EVERY: std::time::Duration = std::time::Duration::from_secs(300);

/// Say — at most occasionally, and with enough detail to act on — that the
/// prompt-trust bar had to be stood down because no trusted node could reach a
/// sink.
///
/// The old line carried no structured fields at all: no peer, no trust score,
/// no model. An operator reading "no sufficiently trusted node holds layer 0"
/// has nothing to look up and no way to tell which machine to raise trust for.
fn note_prompt_trust_stood_down(untrusted_layer0_holders: &[(String, f32)], num_layers: u32) {
    use std::sync::Mutex;
    use std::time::Instant;
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    {
        let mut last = match LAST.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if last.is_some_and(|t| t.elapsed() < PROMPT_TRUST_WARN_EVERY) {
            return;
        }
        *last = Some(Instant::now());
    }

    tracing::warn!(
        num_layers,
        min_trust = super::DELEGATE_MIN_TRUST,
        untrusted_layer0_holders = ?untrusted_layer0_holders,
        "no sufficiently trusted node can route from layer 0, so the prompt-trust \
         bar is stood down for this route rather than failing a request that can \
         otherwise be served — the peers listed will see the prompt in the clear"
    );
}

pub(super) fn route_shortest_path(
    num_layers: u32,
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
    encrypted_pipeline: bool,
    // Allow a candidate's range to be used in part. Off by default: see
    // `config.inference.parallax_partial_ranges` for the measured reason.
    partial_ranges: bool,
    // Whose memory bound (`NodeCandidate::max_hostable_layers`) this pass
    // honours. The caller starts at `Everyone` and relaxes in steps — see
    // [`CapacityBound`] and `assemble_pipeline_for`.
    capacity: CapacityBound,
    // Prompt length, when known. See `vertex_cost`; `None` reproduces the cost
    // model exactly as it stood before prefill was priced.
    prompt_tokens: Option<u32>,
) -> Result<Vec<PipelineSegment>, SwarmError> {
    route_shortest_path_as(
        num_layers,
        candidates,
        local_node_id,
        encrypted_pipeline,
        partial_ranges,
        capacity,
        prompt_tokens,
        PeerVisits::OnceEach,
    )
}

/// [`route_shortest_path`] with each capped peer's visits stated: every
/// pass of it — both tails, both trust settings, the held-range retry — in
/// the one mode, so a chain entering a peer again can never displace a chain
/// any pass of the old search found (#614's review). The router passes
/// [`PeerVisits::AgainWhereItFits`] in its last tries before greedy, and once
/// beside a chain found, to leave a computer out ([`leaves_a_computer_out`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn route_shortest_path_as(
    num_layers: u32,
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
    encrypted_pipeline: bool,
    partial_ranges: bool,
    capacity: CapacityBound,
    prompt_tokens: Option<u32>,
    visits: PeerVisits,
) -> Result<Vec<PipelineSegment>, SwarmError> {
    let routed = route_each_slice_mode(
        num_layers,
        candidates,
        local_node_id,
        prompt_tokens,
        |arm: &[NodeCandidate]| {
            route_each_tail(num_layers, arm, local_node_id, prompt_tokens, |c, ends| {
                route_over(
                    num_layers,
                    c,
                    local_node_id,
                    encrypted_pipeline,
                    partial_ranges,
                    capacity,
                    prompt_tokens,
                    false,
                    false,
                    ends,
                    visits,
                )
            })
        },
    );
    // **A range a machine already holds must be reachable by its neighbours,
    // not only by the machine itself.** Held-range endpoints are split points
    // (below), but with partial ranges off a candidate is cut at them only when
    // it cannot take its whole range — so a neighbour with room never gets the
    // prefix that MEETS a peer's held range. Measured (#275, 2026-10-14): this
    // node holding layers 0-28 with room for 39, a peer holding [14..48) loaded,
    // and the peer's worker keys ranges exactly, so [28..48) would be 20 NEW
    // layers it had no room for. The plan 0..14 here + the peer's own [14..48)
    // costs it nothing new and was inexpressible: every request was refused for
    // eleven minutes until the peer let the range go.
    //
    // Only where the search found NO route, so no route that exists is cut at
    // another machine's held range: partial ranges stay off for the hop-pricing
    // reason `config.inference.parallax_partial_ranges` gives, and these
    // vertices are offered only when the alternative is no plan. (A machine's
    // OWN held range cuts nobody else's and is offered on every pass, #3 (e).)
    if routed.is_err() && !partial_ranges && candidates.iter().any(|c| !c.held_ranges.is_empty()) {
        if let Ok(segments) = route_each_tail(
            num_layers,
            candidates,
            local_node_id,
            prompt_tokens,
            |c, ends| {
                route_over(
                    num_layers,
                    c,
                    local_node_id,
                    encrypted_pipeline,
                    partial_ranges,
                    capacity,
                    prompt_tokens,
                    true,
                    false,
                    ends,
                    visits,
                )
            },
        ) {
            tracing::info!(
                rung = ?capacity,
                segments = ?segments.iter().map(|s| s.layer_range).collect::<Vec<_>>(),
                "DIAG: parallax routed by meeting the ranges a machine already holds"
            );
            return Ok(segments);
        }
    }
    routed
}

/// The most peers [`route_each_slice_mode`] prices asked for a slice loaded on
/// its own, one search each — a bound on the planning time, not a policy: a
/// swarm has seldom more than one or two peers holding an idle copy wider than
/// their card.
const MOST_FRESH_ARMS: usize = 2;

/// How much better a fresh arm must be before it is taken over the views
/// ([`route_each_slice_mode`]): it must save more than
/// `1 / FRESH_ARM_QUALITY - 1` of the asked peer's own compute. Petals moves a
/// server's blocks only
/// where the swarm's throughput would rise past `balance_quality` 0.75
/// (`block_selection.py::should_choose_other_blocks`); the margin is put on the
/// asked peer's compute — the term the fresh load changes — not on the whole
/// plan, whose link time would dilute it (design debate 2026-12-18).
const FRESH_ARM_QUALITY: f32 = 0.75;

/// The search with every peer serving a slice of a copy it holds as a VIEW of
/// it, and once more for each peer that may be asked for its slice loaded ON
/// ITS OWN ([`NodeCandidate::fresh_arm`], FUTURE_WORK #574), at most
/// [`MOST_FRESH_ARMS`] — the cheaper plan kept, the asked segment marked
/// (`PipelineSegment::fresh_slice`).
///
/// **One mode per peer per search, never per piece.** The search prices a
/// machine's run piece by piece (`ahead`), and a piece does not know where its
/// run ends; but the ask is one forward, the whole run's. A piece priced at
/// the cheaper of view and fresh would price a run half one, half the other —
/// a run the peer can never be given. In its own search the peer is ONE mode
/// throughout, so every run is priced as it will be served, and the bound of
/// its arm (its card) moves the cut until the slice fits its card.
///
/// An arm counts only where it gives the peer exactly one run strictly inside
/// a copy it holds (else it asks nothing, and was priced only as a peer bound
/// to its card), in a chain not led by its head (whose forwards this node does
/// not build, so it could not ask), and only past the margin
/// ([`FRESH_ARM_QUALITY`]). Priced over each arm's own candidates. Prior art:
/// none found that prices "reuse a loaded copy's placement" against "reload a
/// slice" per request; Petals reloads a span when the swarm's throughput
/// rises past a margin (`block_selection.py`).
fn route_each_slice_mode(
    num_layers: u32,
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
    prompt_tokens: Option<u32>,
    route: impl Fn(&[NodeCandidate]) -> Result<Vec<PipelineSegment>, SwarmError>,
) -> Result<Vec<PipelineSegment>, SwarmError> {
    let view = route(candidates)?;
    let view_ms = chain_cost_ms(&view, candidates, local_node_id, num_layers, prompt_tokens);
    let mut best: Option<(f32, Vec<PipelineSegment>)> = None;
    let offered = candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| c.fresh_slice_offered)
        .take(MOST_FRESH_ARMS);
    for (at, peer) in offered {
        let Some(fresh) = peer.fresh_arm() else {
            continue;
        };
        let mut arm = candidates.to_vec();
        arm[at] = fresh;
        let Ok(mut plan) = route(&arm) else {
            continue;
        };
        let Some(asked) = the_one_slice_asked(&plan, peer) else {
            continue;
        };
        if chain_is_led_by_its_head(&plan, &arm, local_node_id) {
            continue;
        }
        let range = plan[asked].layer_range;
        let fresh_ms = chain_cost_ms(&plan, &arm, local_node_id, num_layers, prompt_tokens);
        let compute_ms = arm[at].forward_passes()
            * DecodePrice::Prior { range, ahead: 0 }.ms_per_layer(&arm[at])
            * range.1.saturating_sub(range.0) as f32;
        let margin_ms = (1.0 / FRESH_ARM_QUALITY - 1.0) * compute_ms;
        let taken =
            view_ms - fresh_ms > margin_ms && best.as_ref().is_none_or(|(ms, _)| fresh_ms < *ms);
        tracing::debug!(
            node = %peer.node_id,
            layers = format!("[{}..{})", range.0, range.1),
            view_ms,
            fresh_ms,
            margin_ms,
            taken,
            "DIAG: a peer's slice priced loaded on its own against the views"
        );
        if taken {
            plan[asked].fresh_slice = true;
            best = Some((fresh_ms, plan));
        }
    }
    Ok(match best {
        Some((fresh_ms, plan)) => {
            tracing::info!(
                segments = ?plan
                    .iter()
                    .map(|s| (s.layer_range, s.fresh_slice))
                    .collect::<Vec<_>>(),
                view_ms,
                fresh_ms,
                "DIAG: planned a peer's slice loaded on its own over the view of its copy"
            );
            plan
        }
        None => view,
    })
}

/// The index of the one segment `plan` gives `peer` where that segment is a
/// run strictly inside a copy the peer holds and serves slices of — the
/// segment a fresh arm would ask for. `None` where the plan gives the peer no
/// such run, or more than one run.
fn the_one_slice_asked(plan: &[PipelineSegment], peer: &NodeCandidate) -> Option<usize> {
    let mut runs = plan
        .iter()
        .enumerate()
        .filter(|(_, s)| s.node_id == peer.node_id);
    let (at, segment) = runs.next()?;
    if runs.next().is_some() {
        return None;
    }
    let run = segment.layer_range;
    peer.held_ranges
        .iter()
        .any(|h| {
            h.serves_slices
                && crate::inference::split::view::serves_inside(
                    (h.range.0 as usize, h.range.1 as usize),
                    (run.0 as usize, run.1 as usize),
                )
        })
        .then_some(at)
}

/// The cheapest route of two or more segments on two or more machines — the
/// split a plan that chose ONE machine for the whole model passed over
/// (FUTURE_WORK #3 (j4)); one machine's ranges back to back are its whole run,
/// never a split (`route_over`'s `split_only`). Logged beside
/// that choice with the same pricing (`chain_cost_ms`), so a split that lost can
/// be read off the plan: on 2026-11-13 the real link's lost splits showed only
/// the winner's price, and why this node's part was priced at its processor's
/// speed (#3 (j7)) was found only from the candidate lines. Diagnosis only: it
/// decides nothing.
pub(super) fn cheapest_split(
    num_layers: u32,
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
    encrypted_pipeline: bool,
    partial_ranges: bool,
    capacity: CapacityBound,
    prompt_tokens: Option<u32>,
) -> Result<Vec<PipelineSegment>, SwarmError> {
    route_each_tail(
        num_layers,
        candidates,
        local_node_id,
        prompt_tokens,
        |c, ends| {
            route_over(
                num_layers,
                c,
                local_node_id,
                encrypted_pipeline,
                partial_ranges,
                capacity,
                prompt_tokens,
                false,
                true,
                ends,
                PeerVisits::OnceEach,
            )
        },
    )
}

/// The search once for each TAIL a split can have — its last layers here, or
/// on another computer — where the two are priced apart, keeping the cheaper
/// plan (FUTURE_WORK #3 (j5)); one search, every tail, where they are not.
///
/// A split's yield a round depends on its tail: a tail on a card far away lets
/// the drafter's tree FLOW there (`dsd_tree::FlowDraws::AtTheFarEnd`, the
/// 110 ms line), a tail here keeps the stream (300 ms). The yield divides
/// every segment's per-token costs, so no vertex can be priced for it alone —
/// the head of a split does not know its tail. Each pass restricts a split's
/// tail to one side and prices every vertex for that side
/// ([`priced_for_tail`]); every whole-model vertex is in both. Together the
/// two passes offer every route the one search did. Priced with one figure
/// for both, the hop charges decided, and they lean to the tail here — the
/// prompt pass's hidden states are charged only where a PEER receives them
/// (`transfer_ms`) — while on the real link the 14B's here-first split (the
/// flow) ran 1.1-1.4x the same halves turned round (`real_link.sh`
/// `TAG=j7`, 2026-11-13; `split_rounds` § "Each shape of a split").
///
/// **And once for each HEAD** where a split whose first layers run on
/// another computer is priced apart ([`cheaper_head`], FUTURE_WORK #573): no
/// guesser here sits beside such a split's first layers, so its yield is its
/// own — and like the tail's it divides every segment's costs, which a vertex
/// in the middle cannot price without knowing the head.
fn route_each_tail(
    num_layers: u32,
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
    prompt_tokens: Option<u32>,
    search: impl Fn(&[NodeCandidate], SplitEnds) -> Result<Vec<PipelineSegment>, SwarmError>,
) -> Result<Vec<PipelineSegment>, SwarmError> {
    let plan = if heads_priced_apart(candidates) {
        cheaper_head(
            num_layers,
            candidates,
            local_node_id,
            prompt_tokens,
            &search,
        )
    } else {
        each_tail(
            num_layers,
            candidates,
            local_node_id,
            prompt_tokens,
            None,
            &search,
        )
    }?;
    Ok(cut_for_the_flow(plan, candidates, local_node_id, &search))
}

/// Which ends of a split one pass of the search is held to
/// ([`route_each_tail`]): its first layers here or on another computer
/// (`head`, #573), its last layers here or on another computer (`tail`,
/// #3 (j5)); `None` = either. A whole-model vertex is in every pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SplitEnds {
    pub(super) head: Option<SplitHead>,
    pub(super) tail: Option<SplitTail>,
}

/// The search once for each tail where the tails are priced apart, else once
/// — every split held to `head` ([`route_each_tail`]).
fn each_tail(
    num_layers: u32,
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
    prompt_tokens: Option<u32>,
    head: Option<SplitHead>,
    search: &impl Fn(&[NodeCandidate], SplitEnds) -> Result<Vec<PipelineSegment>, SwarmError>,
) -> Result<Vec<PipelineSegment>, SwarmError> {
    if tails_priced_apart(candidates) {
        cheaper_tail(
            num_layers,
            candidates,
            local_node_id,
            prompt_tokens,
            head,
            search,
        )
    } else {
        search(candidates, SplitEnds { head, tail: None })
    }
}

/// [`route_each_tail`]'s passes by head (#573), the cheaper plan kept: every
/// split starting here, and every split starting on another computer at that
/// shape's own yields ([`priced_for_head`]) — each by tail as before. A pass
/// that found no first vertex found only its own restriction — a model whose
/// first layers this node does not hold has no split starting here — and the
/// other pass's answer stands.
fn cheaper_head(
    num_layers: u32,
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
    prompt_tokens: Option<u32>,
    search: &impl Fn(&[NodeCandidate], SplitEnds) -> Result<Vec<PipelineSegment>, SwarmError>,
) -> Result<Vec<PipelineSegment>, SwarmError> {
    let here = each_tail(
        num_layers,
        candidates,
        local_node_id,
        prompt_tokens,
        Some(SplitHead::Here),
        search,
    );
    let far = each_tail(
        num_layers,
        &priced_for_head(candidates, SplitHead::Far),
        local_node_id,
        prompt_tokens,
        Some(SplitHead::Far),
        search,
    );
    match (here, far) {
        (Ok(here), Ok(far)) => {
            let price = |plan: &[PipelineSegment]| {
                chain_cost_ms(plan, candidates, local_node_id, num_layers, prompt_tokens)
            };
            Ok(if price(&far) < price(&here) {
                far
            } else {
                here
            })
        }
        (Ok(plan), Err(_)) | (Err(_), Ok(plan)) => Ok(plan),
        (Err(here), Err(far)) => Err(if found_no_head(&here) || found_no_tail(&here) {
            far
        } else {
            here
        }),
    }
}

/// [`route_each_tail`]'s two passes, the cheaper kept — the far pass as the
/// sum prices it, without this node's flow cap ([`cut_for_the_flow`] applies
/// that after the choice, so a cap never decides the tail).
fn cheaper_tail(
    num_layers: u32,
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
    prompt_tokens: Option<u32>,
    head: Option<SplitHead>,
    search: &impl Fn(&[NodeCandidate], SplitEnds) -> Result<Vec<PipelineSegment>, SwarmError>,
) -> Result<Vec<PipelineSegment>, SwarmError> {
    let here = search(
        candidates,
        SplitEnds {
            head,
            tail: Some(SplitTail::Here),
        },
    );
    let far = search(
        &priced_for_tail(&without_flow_cap(candidates), SplitTail::Far),
        SplitEnds {
            head,
            tail: Some(SplitTail::Far),
        },
    );
    match (here, far) {
        (Ok(here), Ok(far)) => {
            let price = |plan: &[PipelineSegment]| {
                chain_cost_ms(plan, candidates, local_node_id, num_layers, prompt_tokens)
            };
            Ok(if price(&far) < price(&here) {
                far
            } else {
                here
            })
        }
        (Ok(plan), Err(_)) | (Err(_), Ok(plan)) => Ok(plan),
        // A pass that found no tail found only its own restriction: the
        // "here" pass of a model whose last layers this node does not hold
        // has no sink by construction, and its "no valid sink vertex" stood in
        // the log for the far pass's real answer (#483 (b) E).
        (Err(here), Err(far)) => Err(if found_no_tail(&here) { far } else { here }),
    }
}

/// `plan`, re-cut to the leading layers its flows' balance holds this node to
/// (FUTURE_WORK #504, `daemon::state::flow_balance`) — fewer where this node's
/// stage was the slower, more where the far end queued: a split whose guesses
/// flow runs at its slowest stage's pace, and the drafting node's stage
/// carries the drafter's time, which the sum never sees. Only the shape the
/// balance was measured on — this node's one run first, then the far node it
/// was measured with, the tail away from here — and only to exactly the cap:
/// the far pass is searched again with this node's leading run held to it
/// (`route_over`), and the answer is taken only where it is the SAME machines
/// in the same order. Anything else keeps the plan the sum chose.
fn cut_for_the_flow(
    plan: Vec<PipelineSegment>,
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
    search: &impl Fn(&[NodeCandidate], SplitEnds) -> Result<Vec<PipelineSegment>, SwarmError>,
) -> Vec<PipelineSegment> {
    let Some(cap) = candidates
        .iter()
        .find(|c| &c.node_id == local_node_id)
        .and_then(|c| c.flow_cap.clone())
    else {
        return plan;
    };
    let measured_shape = match plan.as_slice() {
        [head, next, rest @ ..] => {
            &head.node_id == local_node_id
                && head.layer_range.0 == 0
                && head.layer_range.1 != cap.layers
                && next.node_id == cap.far
                && rest.iter().all(|s| &s.node_id != local_node_id)
        }
        _ => false,
    };
    if !measured_shape {
        return plan;
    }
    // The cap first, then each cut after it toward the sum's: a far node
    // holding none of the cap's layers still takes what it holds — and this
    // node, growing, only what its candidate has room for, so in the plan that
    // leaves the drafter room (#275) never past that room — so the balance
    // rests at the nearest cut instead of falling back to the sum's and
    // stepping into the same wall again.
    let head = plan[0].layer_range.1;
    let cuts: Vec<u32> = if cap.layers < head {
        (cap.layers..head).collect()
    } else {
        (head + 1..=cap.layers).rev().collect()
    };
    for layers in cuts.into_iter().take(MOST_FLOW_CUTS_TRIED) {
        let held_to = with_flow_cap_at(candidates, local_node_id, layers);
        let Ok(cut) = search(
            &priced_for_tail(&held_to, SplitTail::Far),
            SplitEnds {
                head: Some(SplitHead::Here),
                tail: Some(SplitTail::Far),
            },
        ) else {
            continue;
        };
        let same_machines =
            cut.len() == plan.len() && cut.iter().zip(&plan).all(|(a, b)| a.node_id == b.node_id);
        if same_machines && cut[0].layer_range == (0, layers) {
            tracing::info!(
                layers_here_summed = head,
                layers_here = layers,
                cap = cap.layers,
                far = %cap.far,
                "DIAG: a split whose guesses flow is cut for the balance its flows measured (#504)"
            );
            return cut;
        }
    }
    plan
}

/// The cuts [`cut_for_the_flow`] searches at most: the cap and the ones after
/// it toward the sum's. Never fewer than one shed moves
/// (`flow_balance::MOST_LAYERS_A_SHED`): a balance whose cut the plans did not
/// take reads every cut between as refused (`flow_balance::refused_on_the_way`).
const MOST_FLOW_CUTS_TRIED: usize = 4;
const _: () = assert!(
    crate::daemon::state::flow_balance::MOST_LAYERS_A_SHED as usize <= MOST_FLOW_CUTS_TRIED,
    "a shed the plans did not take must have had every cut between it and the sum's tried"
);

/// `candidates` with this node's flow cap at `layers`.
fn with_flow_cap_at(
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
    layers: u32,
) -> Vec<NodeCandidate> {
    candidates
        .iter()
        .map(|c| {
            let mut c = c.clone();
            if &c.node_id == local_node_id {
                if let Some(cap) = c.flow_cap.as_mut() {
                    cap.layers = layers;
                }
            }
            c
        })
        .collect()
}

/// `candidates` with no flow cap — the plan the sum chooses
/// ([`cut_for_the_flow`]).
fn without_flow_cap(candidates: &[NodeCandidate]) -> std::borrow::Cow<'_, [NodeCandidate]> {
    if candidates.iter().all(|c| c.flow_cap.is_none()) {
        return std::borrow::Cow::Borrowed(candidates);
    }
    std::borrow::Cow::Owned(
        candidates
            .iter()
            .map(|c| NodeCandidate {
                first_cut: 1,
                flow_cap: None,
                ..c.clone()
            })
            .collect(),
    )
}

/// The search's answer where no vertex ends the model on a computer
/// allowed to — the one error a tail restriction alone produces.
const NO_SINK: &str = "parallax: no valid sink vertex (ends at num_layers, can_be_last)";

/// Is `err` [`NO_SINK`]?
fn found_no_tail(err: &SwarmError) -> bool {
    matches!(err, SwarmError::PipelineError(message) if message == NO_SINK)
}

/// The search's answer where no vertex starts the model on a computer
/// allowed to — the one error a head restriction alone produces.
const NO_SOURCE: &str = "parallax: no valid source vertex (starts at layer 0, can_be_first)";

/// Is `err` [`NO_SOURCE`]?
fn found_no_head(err: &SwarmError) -> bool {
    matches!(err, SwarmError::PipelineError(message) if message == NO_SOURCE)
}

/// Is a split with its tail on another computer priced from another yield
/// than one with its tail here (#3 (j5))?
fn tails_priced_apart(candidates: &[NodeCandidate]) -> bool {
    candidates
        .iter()
        .any(|c| c.split_tokens_per_round != c.split_tokens_per_round_far_tail)
}

/// `candidates` as a split whose last layers run at `tail` is priced: the
/// far tail's yield a round in place of the near one's
/// (`NodeCandidate::split_tokens_per_round_far_tail`, #3 (j5)) — the one
/// place the far figure is read, by the search ([`route_each_tail`]) and by
/// the price of a plan ([`chain_cost_terms`], [`chain_tokens_per_round`]).
fn priced_for_tail(
    candidates: &[NodeCandidate],
    tail: SplitTail,
) -> std::borrow::Cow<'_, [NodeCandidate]> {
    if tail == SplitTail::Here || !tails_priced_apart(candidates) {
        return std::borrow::Cow::Borrowed(candidates);
    }
    std::borrow::Cow::Owned(
        candidates
            .iter()
            .map(|c| NodeCandidate {
                split_tokens_per_round: c.split_tokens_per_round_far_tail,
                ..c.clone()
            })
            .collect(),
    )
}

/// The tail a plan of two or more segments has; `None` for one segment,
/// whose price no yield moves.
fn tail_of_split(segments: &[PipelineSegment], local_node_id: &NodeId) -> Option<SplitTail> {
    match segments {
        [_, .., last] => Some(SplitTail::of(&last.node_id, local_node_id)),
        _ => None,
    }
}

/// Where another machine's range short of the whole model may be entered on
/// every pass, not only on one that found no route (`route_over`, FUTURE_WORK
/// #573 (2)): where one of this node's own ranges ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CutHere {
    /// Nowhere (`SWARMLLM_CUT_AT_HELD_HERE=0`): only on a pass with no route.
    Off,
    /// Where a range this node has LOADED ends (`=resident`, the rule until
    /// #617 (a)).
    Loaded,
    /// Where a range it has loaded OR holds on disk ends (the default).
    Held,
}

/// Read once from `SWARMLLM_CUT_AT_HELD_HERE`.
///
/// Why a range held on disk cuts too (#617 (a), 2026-12-17): four minutes
/// after a restart this node had loaded nothing, so its [0,21) of the 27B on
/// disk offered no cut, and every chain starting on its card was no route at
/// all. The search was left one complete chain — a processor in Switzerland
/// leading [0,30), all 30 layers to load first — priced 330,928 ms and taken
/// for lack of another; here → that peer from 21 → Australia priced well under
/// half that. What this node must load first is charged by
/// `NodeCandidate::cold_load_ms` like anyone's, so the search can weigh the
/// cut instead of never seeing it.
fn cut_at_what_this_node_holds() -> CutHere {
    static MODE: std::sync::OnceLock<CutHere> = std::sync::OnceLock::new();
    *MODE.get_or_init(
        || match std::env::var("SWARMLLM_CUT_AT_HELD_HERE").as_deref() {
            Ok("0") => CutHere::Off,
            Ok("resident") => CutHere::Loaded,
            _ => CutHere::Held,
        },
    )
}

/// May a chain enter one of THIS node's ranges where a peer's range stops,
/// loaded or on disk, on every pass? On unless
/// `SWARMLLM_ENTER_HERE_AT_PEER_END=0` (FUTURE_WORK #641).
///
/// The mirror of [`cut_at_what_this_node_holds`], at a split's far end. With
/// partial ranges off, this node's ranges were offered whole, so they met a
/// peer only where the two happened to share a boundary. Field, Qwen3.8-27B
/// (2026-12-20): this node holds [0,21) and [62,64), and the Australian card
/// that had [21,62) loaded grew it to [21,63). Then this node's [62,64) met
/// nobody, and the model's last layer went to a far processor, the kind of
/// machine cut anywhere because its whole copy is over its room. Every round
/// crossed three long links. Entered at 63, this node runs the remainder of
/// what it holds, and the peer runs exactly what it has loaded, or the range
/// it would load whole. One binary, ABBA, the same replies: 5.5 tok/s on the
/// second turn against 2.2-2.3 with the far tail. A peer's range on DISK cuts
/// too: in the first arm Australia had let its worker go, the loaded-only cut
/// had nothing to meet, and the tail went far again (gotcha #1319, the same
/// lesson as #617 (a)'s for the head cut). The price still decides between
/// this tail and any other. Only this node's ranges: a cut costs this node
/// layers it would not load, while a peer's worker may key its range exactly
/// (its `serves_slices` false) and load a slice again.
/// Prior art: Petals' router enters a server's span part-way and runs it to
/// the span's end before switching (`sequence_manager.py`), the remainder
/// only, which is the shape taken here.
fn enter_here_where_a_peer_stops() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_ENTER_HERE_AT_PEER_END").as_deref() != Ok("0"))
}

/// How often a chain may enter a peer held to its memory figure (#614).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PeerVisits {
    /// Once: the shape of every plan before #614, and of every pass but the
    /// router's last tries before greedy.
    OnceEach,
    /// Again while every range the chain hands it fits its figure together
    /// ([`capped_peer_takes`]). Its price sees the second hop but not the
    /// second worker the peer runs beside the first, so it may rescue a
    /// request, and displace a chain that keeps peers whole only where that
    /// leaves a computer out ([`leaves_a_computer_out`]): ranked freely, a
    /// 70B's fast tail peer took 7 middle layers and the slow peer came
    /// back for the last 3 (`a_range_ending_the_model_is_weighed_with_its_output_head`).
    AgainWhereItFits,
}

/// How much less a chain entering a peer again must cost to be taken for the
/// computer it leaves out ([`leaves_a_computer_out`]): a tenth, for the second
/// worker its price does not see.
const LEFT_OUT_COSTS_AT_MOST: f32 = 0.9;

/// Is `again`, a chain that enters a peer a second time, taken over `once`,
/// which keeps every peer to one run of layers? Only where it crosses a
/// computer FEWER and is priced a tenth cheaper: every token then crosses one
/// long link less, and one computer less can end the reply. A chain over as
/// many computers is only `once` cut otherwise, which the price cannot rank
/// ([`PeerVisits::AgainWhereItFits`]).
///
/// And only where `once` has this computer's layers between two peers': the
/// checks of a chain whose peers stand together may stream or flow, those of
/// one that enters a peer again never do (`dsd_stream::stream_shape`), and no
/// price here sees that.
///
/// Qwen3.6-35B-A3B, 2026-12-22: a peer on this network 1 ms away ran layers
/// [24, 28) and held the last one too, with room for it — and one run a peer
/// sent that one layer to a third continent, 391 ms of each token's 891.
pub(super) fn leaves_a_computer_out(
    once: &[PipelineSegment],
    again: &[PipelineSegment],
    local_node_id: &NodeId,
    once_ms: f32,
    again_ms: f32,
) -> bool {
    !peers_stand_together(once, local_node_id)
        && peers_crossed(again, local_node_id) < peers_crossed(once, local_node_id)
        && again_ms <= once_ms * LEFT_OUT_COSTS_AT_MOST
}

/// Do a chain's peers follow one another, with none of this computer's layers
/// between two of them?
fn peers_stand_together(segments: &[PipelineSegment], local_node_id: &NodeId) -> bool {
    let here = |s: &PipelineSegment| s.node_id == *local_node_id;
    let mut rest = segments.iter().skip_while(|s| here(s));
    rest.by_ref().find(|s| here(s));
    rest.all(here)
}

/// Computers other than this one that a chain runs on.
pub(super) fn peers_crossed(segments: &[PipelineSegment], local_node_id: &NodeId) -> usize {
    segments
        .iter()
        .map(|s| &s.node_id)
        .filter(|n| *n != local_node_id)
        .collect::<std::collections::HashSet<_>>()
        .len()
}

/// May a chain ever enter a capped peer again? `SWARMLLM_CAPPED_PEER_ONCE=1`
/// (read once): never, as before #614 — [`PeerVisits::AgainWhereItFits`]
/// then searches as [`PeerVisits::OnceEach`] does.
pub(super) fn revisits_allowed() -> bool {
    !capped_peer_once()
}

fn capped_peer_once() -> bool {
    static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| std::env::var("SWARMLLM_CAPPED_PEER_ONCE").is_ok_and(|v| v == "1"))
}

/// May a chain give this node the model's two ENDS — one run starting the
/// model, one ending it — within the width a fresh worker would split across
/// card and processor (`NodeCandidate::fresh_run_layers`), where no worker of
/// the model lives here? `SWARMLLM_ENDS_HERE_TOGETHER=0` (read once) holds
/// every chain of two runs to the card's room, as before.
///
/// Since #481 (5) a spawn leaves the card the room the plan's other ranges here
/// will be grown into (`room_for_the_plans_other_ranges`, noted by
/// `admit_prompt`), so a fresh worker loads both ends: the 27B planned `[0,21)`
/// here, `[21,62)` in Australia and `[62,64)` + its head here (the other holders
/// excluded) spawned `[0,21)` with 17 layers on the 8 GB card and 4 on the
/// processor, left 1,620 MB, grew the tail onto the card, and wrote code at
/// 7.12 tok/s and prose at 4.53 — where the search, holding a chain of two runs
/// to the card's 3 layers of room, sent the tail to an Italian processor and
/// every round crossed three long links: 2.69-2.79 and 1.53-3.38 (2026-12-19,
/// `field354/r27b4`). Only the ends: two stretches inside the model on one
/// worker are what failed every request on 2026-10-08
/// (`the_split_a_fresh_worker_would_make_covers_one_local_run`), and a worker
/// already resident is grown on its card alone (`a_second_local_run_ending_the_model_is_weighed_with_its_output_head`).
/// Prior art: a Petals server holds one contiguous span of blocks
/// (`block_selection.py`); none found for one machine holding a chain's two
/// ends.
fn ends_here_together() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_ENDS_HERE_TOGETHER").as_deref() != Ok("0"))
}

/// What a chain has charged a peer held to `cap` once it is handed one more
/// range charged `charge` (`NodeCandidate::capacity_charge`), or `None` where
/// it may not be: past its figure counted over EVERY range the chain gives it,
/// straight after a range of its own (that run is one vertex already, and
/// pieces of it would be merged back into one segment), or at all a second
/// time where `once` (the A/B switch). `so_far`: `None` where the chain has
/// not entered it yet. The memory bound is the peer's, not each segment's
/// (#614): its figure is room for that many layers in total.
///
/// Prior art: Petals keeps each server to ONE span of blocks
/// (`sequence_manager.py`), so its route never meets a server twice — the
/// rule this replaced. With a server met twice the search is a
/// resource-constrained shortest path, solved by carrying the resource each
/// label has used and refusing an edge past the bound (label-setting RCSP,
/// Irnich & Desaulniers 2005); one label per vertex here, as the old
/// once-mask and the local total already were.
fn capped_peer_takes(
    so_far: Option<f64>,
    charge: f64,
    cap: f64,
    after_itself: bool,
    once: bool,
) -> Option<f64> {
    if so_far.is_some() && (after_itself || once) {
        return None;
    }
    let total = so_far.unwrap_or(0.0) + charge;
    // Each charge was held to the same figure alone (`fits_here`); a sum of
    // fractional shares may round a hair past it.
    (total <= cap + 1e-6).then_some(total)
}

/// Is a split whose first layers run on another computer priced from another
/// yield than one starting here (#573)?
fn heads_priced_apart(candidates: &[NodeCandidate]) -> bool {
    SplitHead::kept_apart()
        && candidates.iter().any(|c| {
            c.split_tokens_per_round_far_head != c.split_tokens_per_round
                || c.split_tokens_per_round_far_head_far_tail != c.split_tokens_per_round_far_tail
        })
}

/// `candidates` as a split whose first layers run at `head` is priced: on
/// another computer, that shape's own yields
/// (`NodeCandidate::split_tokens_per_round_far_head`, `…_far_head_far_tail`,
/// #573) in the places of the near and far tails' — which [`priced_for_tail`]
/// then picks between as for a split starting here. The one place the figures
/// are read, by the search ([`cheaper_head`]) and by the price of a plan
/// ([`priced_for_split`]).
fn priced_for_head(
    candidates: &[NodeCandidate],
    head: SplitHead,
) -> std::borrow::Cow<'_, [NodeCandidate]> {
    if head == SplitHead::Here || !heads_priced_apart(candidates) {
        return std::borrow::Cow::Borrowed(candidates);
    }
    std::borrow::Cow::Owned(
        candidates
            .iter()
            .map(|c| NodeCandidate {
                split_tokens_per_round: c.split_tokens_per_round_far_head,
                split_tokens_per_round_far_tail: c.split_tokens_per_round_far_head_far_tail,
                ..c.clone()
            })
            .collect(),
    )
}

/// May a split of a model that guesses only in a flow be credited the flow's
/// yield — does EVERY segment of it run all on its card
/// (`NodeCandidate::runs_all_on_card`), the line the flow itself starts by
/// (`pipeline::every_segment_runs_on_a_card`)? The search credits vertex by
/// vertex (`NodeCandidate::rounds_entered`); this holds the plan as a whole to
/// it, so a card segment of a plan with a processor share is not credited a
/// yield no flow over that plan can have (gotcha #1321). A segment with no
/// candidate is not known to run on a card. Each segment is asked with what
/// its machine's run held before it ([`layers_ahead_in_run`], as
/// [`chain_cost_terms`] prices it): a second back-to-back segment on one
/// machine loads after the first and takes only the card left beside it —
/// asked from nothing (pre-release review 2026-12-17), each of two 20-layer
/// segments read as all on a 30-layer card. Always true for another model, or
/// with `SWARMLLM_YIELD_BY_PLACEMENT=0`.
fn flow_yield_holds_for(
    candidates: &[NodeCandidate],
    segments: &[PipelineSegment],
    local_node_id: &NodeId,
) -> bool {
    if !super::yield_by_placement() || !candidates.iter().any(|c| c.guesses_only_in_a_flow) {
        return true;
    }
    let mut run_before = 0u32;
    let mut here_before = 0u32;
    segments.iter().enumerate().all(|(i, s)| {
        let same = i > 0 && segments[i - 1].node_id == s.node_id;
        let here = &s.node_id == local_node_id;
        let width = s.layer_range.1.saturating_sub(s.layer_range.0);
        let ahead = layers_ahead_in_run(same, run_before, if here { here_before } else { 0 });
        run_before = ahead + width;
        if here {
            here_before += width;
        }
        candidates
            .iter()
            .find(|c| c.node_id == s.node_id)
            .is_some_and(|c| c.runs_all_on_card(s.layer_range, ahead))
    })
}

/// `candidates` as the split `segments` is priced: by its head (#573) and its
/// tail (#3 (j5)) — the shape the search priced it as ([`route_each_tail`]).
/// Unchanged for one segment, whose price no yield moves. A flow-only model's
/// split with a segment not all on its card at one token a round
/// ([`flow_yield_holds_for`]).
fn priced_for_split<'a>(
    candidates: &'a [NodeCandidate],
    segments: &[PipelineSegment],
    local_node_id: &NodeId,
) -> std::borrow::Cow<'a, [NodeCandidate]> {
    let (Some(first), Some(tail)) = (segments.first(), tail_of_split(segments, local_node_id))
    else {
        return std::borrow::Cow::Borrowed(candidates);
    };
    if !flow_yield_holds_for(candidates, segments, local_node_id) {
        return std::borrow::Cow::Owned(
            candidates
                .iter()
                .map(|c| NodeCandidate {
                    split_tokens_per_round: None,
                    split_tokens_per_round_far_tail: None,
                    split_tokens_per_round_far_head: None,
                    split_tokens_per_round_far_head_far_tail: None,
                    ..c.clone()
                })
                .collect(),
        );
    }
    match priced_for_head(candidates, SplitHead::of(&first.node_id, local_node_id)) {
        std::borrow::Cow::Borrowed(c) => priced_for_tail(c, tail),
        std::borrow::Cow::Owned(at_head) => {
            std::borrow::Cow::Owned(priced_for_tail(&at_head, tail).into_owned())
        }
    }
}

/// [`route_shortest_path`]'s search. `meet_held`: also offer each candidate
/// the parts of its range that end or begin where some machine's held range
/// does, with partial ranges off. (Its OWN held ranges are offered on every
/// pass — FUTURE_WORK #3 (e).) `split_only`: no whole-model vertex
/// ([`cheapest_split`]). `tail`: a split's last layers only on this node, or
/// only on another ([`route_each_tail`]); `None`, either.
#[allow(clippy::too_many_arguments)]
fn route_over(
    num_layers: u32,
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
    encrypted_pipeline: bool,
    partial_ranges: bool,
    capacity: CapacityBound,
    prompt_tokens: Option<u32>,
    meet_held: bool,
    split_only: bool,
    ends: SplitEnds,
    visits: PeerVisits,
) -> Result<Vec<PipelineSegment>, SwarmError> {
    let tail = ends.tail;
    if num_layers == 0 {
        return Err(SwarmError::PipelineError("num_layers=0".into()));
    }

    // Build the vertex list: one vertex per (candidate, range).
    // Also precompute each vertex's cost.
    #[derive(Clone)]
    struct Vertex {
        cand_idx: usize,
        range: (u32, u32),
        cost_ms: f32,
        /// Its cost in a chain its head leads — as that head where the range
        /// starts at 0, else as a later segment, the hop into it apart
        /// (`led_hop_ms`). `None` where it can be neither.
        led_cost_ms: Option<f32>,
    }
    // Split points at which a segment boundary can usefully fall: the ends of
    // every candidate's ranges, plus the model's own ends. A sub-range is only
    // worth emitting if some other candidate could begin or end there.
    let mut split_points: Vec<u32> = vec![0, num_layers];
    for c in candidates {
        for &(a, b) in &c.available_ranges {
            if a < num_layers {
                split_points.push(a);
            }
            let b = b.min(num_layers);
            if b > 0 {
                split_points.push(b);
            }
        }
    }
    // This node's flow cap (#504, `cut_for_the_flow`): on the far pass only,
    // its leading run ends at it, so the cut needs it as a boundary.
    let flow_cap_layers = (tail == Some(SplitTail::Far))
        .then(|| {
            candidates
                .iter()
                .find(|c| &c.node_id == local_node_id)
                .and_then(|c| c.flow_cap.as_ref())
                .map(|cap| cap.layers)
        })
        .flatten()
        .filter(|&k| 0 < k && k < num_layers);
    split_points.extend(flow_cap_layers);
    // A local candidate holding the WHOLE model offers the search no boundary
    // to cut at: its one range starts at 0 and ends at `num_layers`, and under
    // encryption it is the only legal source and sink, so every other chain
    // must begin and end on it — at a layer the points above do not contain.
    // Add the boomerang's own ends, one layer each: exactly the shape
    // `boomerang_assignment` builds by hand for a single peer, now available
    // to the priced search across several. Without them a node holding every
    // shard of a model it would run on its processor could never be routed as
    // a boomerang over its peers' cards, however much faster they were priced
    // (gotcha #444). Only when such a candidate exists, so every other
    // topology's split set — and route — is exactly what it was.
    if encrypted_pipeline && num_layers >= 3 {
        let local_holds_whole = candidates.iter().any(|c| {
            &c.node_id == local_node_id
                && c.available_ranges
                    .iter()
                    .any(|&(a, b)| a == 0 && b >= num_layers)
        });
        if local_holds_whole {
            split_points.push(1);
            split_points.push(num_layers - 1);
        }
    }
    // Where a live worker already cuts the model — this node's, or a peer's
    // that published its ranges. Those ranges cost it no new memory
    // (`NodeCandidate::layers_it_would_add`), so they are the one shape a
    // machine with no room left can still run — and they must be
    // EXPRESSIBLE. They were cut at boundaries some earlier plan had on offer,
    // often a capacity point that has since moved (a peer that is now warm
    // reaches further), so nothing above guarantees them. Without these a
    // split that answered one request could not be planned for the next
    // (FUTURE_WORK #95 here, #99 on a peer). Empty for any peer that
    // published nothing.
    let mut held_points: Vec<u32> = candidates
        .iter()
        .flat_map(|c| c.held_ranges.iter())
        .flat_map(|h| [h.range.0, h.range.1])
        .filter(|&p| p > 0 && p < num_layers)
        .collect();
    held_points.sort_unstable();
    held_points.dedup();
    split_points.extend_from_slice(&held_points);
    split_points.sort_unstable();
    split_points.dedup();
    // Where THIS node's own ranges stop — loaded, or held on disk: where every
    // pass lets a chain enter another machine's range short of the whole model
    // (`cut_at_what_this_node_holds`, FUTURE_WORK #573 (2), #617 (a)).
    let cut_here = cut_at_what_this_node_holds();
    let mut held_here_ends: Vec<u32> = candidates
        .iter()
        .filter(|c| &c.node_id == local_node_id && cut_here != CutHere::Off)
        .flat_map(|c| {
            let on_disk = (cut_here == CutHere::Held).then_some(&c.available_ranges);
            c.held_ranges
                .iter()
                .map(|h| h.range.1)
                .chain(on_disk.into_iter().flatten().map(|r| r.1))
        })
        .filter(|&p| p > 0 && p < num_layers)
        .collect();
    held_here_ends.sort_unstable();
    held_here_ends.dedup();
    // And the mirror: where a PEER's range stops, loaded or on disk — where
    // every pass lets a chain enter one of THIS node's ranges
    // (`enter_here_where_a_peer_stops`).
    let mut held_there_ends: Vec<u32> = if enter_here_where_a_peer_stops() {
        candidates
            .iter()
            .filter(|c| &c.node_id != local_node_id)
            .flat_map(|c| {
                c.held_ranges
                    .iter()
                    .map(|h| h.range.1)
                    .chain(c.available_ranges.iter().map(|r| r.1))
            })
            .filter(|&p| p > 0 && p < num_layers)
            .collect()
    } else {
        Vec::new()
    };
    held_there_ends.sort_unstable();
    held_there_ends.dedup();

    // Usable (clamped, non-empty) ranges, paired with the split points falling
    // inside each.
    let clamped: Vec<(usize, (u32, u32))> = candidates
        .iter()
        .enumerate()
        .flat_map(|(i, c)| {
            c.available_ranges
                .iter()
                .map(move |&(a, b)| (i, (a, b.min(num_layers))))
        })
        .filter(|(_, (a, b))| a < b)
        .collect();

    // Cost of the sub-ranges a given split set implies: O(k^2) per range in
    // the number of interior points. Used twice — once for the declared
    // boundaries alone, once with the capacity boundaries added — so the
    // second set can be dropped rather than allowed to break the first.
    // A candidate's CAPACITY is a boundary too, and until 2026-09-09 it was not
    // one (report #029).
    //
    // The points above are all facts about DISK — where a candidate's shards
    // begin and end. `max_hostable_layers` is the other half of the same
    // question, a fact about live memory, and it is already consulted to CAP
    // what a candidate is handed. But a cap can only reject a range the search
    // proposes; it cannot propose the range that would fit. So when no declared
    // boundary happens to fall where memory runs out, a capacity-respecting
    // route is not merely passed over — it is not expressible, and every pass
    // of `CapacityBound` refuses in turn until the one that binds nobody.
    //
    // Measured on the live swarm: a 48-layer model whose four candidates could
    // hold 17, 9, 14 and 19 layers — 59 between them, comfortably enough — was
    // cut at layers 1 and 29 because those were the only boundaries on offer,
    // handing 28 layers to a peer that could take 9. It refused, the retry
    // produced the same two boundaries with a different peer, and the request
    // failed. The node with 17 layers spare was meanwhile fragmented into
    // three slivers of 1, 3 and 13.
    //
    // Both ends of the reach, because a candidate can take a PREFIX of what it
    // holds or a SUFFIX of it, and which one is useful depends on who its
    // neighbours are.
    //
    // **Added only if they fit the same budget the sub-ranges are already held
    // to.** The cost is quadratic in the points inside each range, so at swarm
    // scale two more points per candidate can push the total past
    // `MAX_SUBRANGE_VERTICES` — at which point splitting is abandoned
    // ALTOGETHER and the search falls back to whole ranges, which is worse than
    // what it had before these points existed. An enhancement that can cost you
    // the thing it enhances is not one, so when they do not fit they are simply
    // dropped and the declared boundaries stand.
    //
    // **And at the bound THIS pass holds it to** (FUTURE_WORK #350). The
    // points above are cut at `max_hostable_layers`, the first pass's figure,
    // on every pass — so the pass that allows a peer up to its ceiling could
    // not propose the range that fills it: on 2026-10-25 a re-plan holding an
    // AU peer to 44 layers was offered it 13-53 (its current 40), not 13-57,
    // found no route that existed (13 held here, 44, 6 and 17 elsewhere), and
    // the request failed "short of memory". The same for this node, whose
    // bound is room for NEW layers: cut by what a range adds, a range reaching
    // past what its worker holds. Asked with the vertex filter's own cap and
    // charge (`vertex_cap`, `capacity_charge`), so a point is exactly where a
    // vertex stops fitting. Kept beside the first-pass points, which still fit
    // and which a narrower neighbour may need; where the two together are past
    // the budget, this pass's alone are tried before the declared ones.
    let vertex_cap = |c: &NodeCandidate| -> Option<f64> {
        if &c.node_id == local_node_id {
            // Our own loader's answer, or nothing at all under the last resort.
            capacity
                .binds_local()
                .then_some(c.max_hostable_layers)
                .flatten()
                .map(f64::from)
        } else {
            // A peer is ALWAYS held to a figure it gave us; which of the two it
            // is held to is the only thing a relaxation changes.
            capacity.peer_cap(c)
        }
    };
    // This node's other allowance: ONE run a fresh worker would split across
    // card and processor (`fresh_run_layers`), weighed by its width — read by
    // the vertex filter below AND cut as split points here, or a vertex that
    // wide existed only where another holder's boundary happened to fall
    // (FUTURE_WORK #354 (b)).
    let fresh_run_of = |c: &NodeCandidate| -> Option<u32> {
        (&c.node_id == local_node_id && capacity.binds_local())
            .then_some(c.fresh_run_layers)
            .flatten()
    };
    let declared_cost = subrange_cost(&split_points, &clamped);
    let mut with_capacity = split_points.clone();
    let mut at_this_pass = split_points.clone();
    for c in candidates {
        let figure = c.max_hostable_layers.filter(|&k| k > 0);
        let cap = vertex_cap(c);
        let fresh_run = fresh_run_of(c).filter(|&w| w > 0);
        // The widest prefix and suffix of each range it could take, each
        // weighed as what it loads (`width_in_bound`): a suffix ending the
        // model is shorter by its output head, a prefix starting it by its
        // token table (field report #039) — `k` layers from either end where
        // the header is not here, as before.
        let fits = |range: (u32, u32)| figure.is_some_and(|k| c.width_in_bound(range) <= k);
        let fits_here = |range: (u32, u32)| cap.is_some_and(|k| c.capacity_charge(range) <= k);
        for &(a, b) in &c.available_ranges {
            let b = b.min(num_layers);
            if b <= a {
                continue;
            }
            // Where everything it holds fits, the scans stop at the range's
            // own ends and no boundary is added.
            let mut points = Vec::with_capacity(4);
            if let Some(k) = figure {
                points.push(c.furthest_end_in_bound(a, b, k));
                points.push((a..b).find(|&s| fits((s, b))).unwrap_or(b));
            }
            let first_pass = points.len();
            if cap.is_some() {
                points.push((a + 1..=b).rev().find(|&e| fits_here((a, e))).unwrap_or(a));
                points.push((a..b).find(|&s| fits_here((s, b))).unwrap_or(b));
            }
            if let Some(w) = fresh_run {
                points.push(a.saturating_add(w).min(b));
                points.push(b.saturating_sub(w).max(a));
            }
            for (i, p) in points.into_iter().enumerate() {
                if p > a && p < b && p > 0 && p < num_layers {
                    with_capacity.push(p);
                    if i >= first_pass {
                        at_this_pass.push(p);
                    }
                }
            }
        }
    }
    for points in [&mut with_capacity, &mut at_this_pass] {
        points.sort_unstable();
        points.dedup();
    }
    if with_capacity.len() > split_points.len() {
        if capacity_points_fit_budget(&with_capacity, &clamped, MAX_SUBRANGE_VERTICES) {
            split_points = with_capacity;
        } else if at_this_pass.len() > split_points.len()
            && capacity_points_fit_budget(&at_this_pass, &clamped, MAX_SUBRANGE_VERTICES)
        {
            split_points = at_this_pass;
        } else {
            tracing::debug!(
                declared_cost,
                cap = MAX_SUBRANGE_VERTICES,
                candidates = candidates.len(),
                "parallax: capacity split points would exceed the sub-range budget — \
                 keeping the declared boundaries only"
            );
        }
    }
    // **Where a machine's CARD stops, too** (FUTURE_WORK #3 (j1), 2026-11-13).
    // A candidate that runs part of a range on its processor beside its card
    // (`card_layers`) is priced the first that many layers of a run at the
    // card's speed and the rest at the processor's (`layers_by_device`), so
    // the split that serves it best often gives it exactly its card's layers —
    // a cut no shard or memory bound has reason to offer. This node's 14B: its
    // card runs 22 of 48 layers and the only cuts were 17 and 31, so its
    // cheapest share carried 9 processor layers at ~8.5 ms each against a
    // peer's card at ~0.9. Prefix and suffix, as the bounds above. Tried last
    // and only within the budget, so it never costs a cut that keeps a route
    // possible.
    if partial_ranges {
        let mut with_cards = split_points.clone();
        for c in candidates {
            let Some(k) = c.card_layers.filter(|&k| k > 0) else {
                continue;
            };
            for &(a, b) in &c.available_ranges {
                let b = b.min(num_layers);
                for p in [a.saturating_add(k), b.saturating_sub(k)] {
                    if p > a && p < b && p > 0 && p < num_layers {
                        with_cards.push(p);
                    }
                }
            }
        }
        with_cards.sort_unstable();
        with_cards.dedup();
        if with_cards.len() > split_points.len()
            && capacity_points_fit_budget(&with_cards, &clamped, MAX_SUBRANGE_VERTICES)
        {
            split_points = with_cards;
        }
    }

    // Emitting every sub-range is O(k^2) per range in the number of interior
    // split points. That is trivial for a handful of holders and unbounded at
    // swarm scale, so it is budgeted: past the cap we emit whole ranges only,
    // which is exactly the pre-split behaviour rather than a degraded one.
    let subrange_cost: usize = subrange_cost(&split_points, &clamped);
    let split_enabled = partial_ranges && subrange_cost <= MAX_SUBRANGE_VERTICES;
    if partial_ranges && !split_enabled {
        tracing::debug!(
            subrange_cost,
            cap = MAX_SUBRANGE_VERTICES,
            candidates = candidates.len(),
            "parallax: too many candidates to consider partial ranges — whole ranges only"
        );
    }

    let mut vertices: Vec<Vertex> = Vec::new();
    for (cand_idx, (lo, hi)) in clamped {
        let c = &candidates[cand_idx];
        // `None` = we cannot tell what this peer can hold, which must never be
        // read as "nothing" (gotcha #330: every node before v0.3.103 gossiped
        // zero free VRAM).
        let cap = vertex_cap(c);
        // What a range costs against that cap — `NodeCandidate::capacity_charge`,
        // the one definition: for the local node the layers it would ADD (its
        // bound is room for layers not yet loaded, #95); for a peer that
        // published its ranges the same plus the reused layers' KV (#99); for
        // any other peer the width, since its figure already folds in what it
        // has resident (`PeerResidency`).
        let charged = |range: (u32, u32)| -> f64 { c.capacity_charge(range) };
        // This node's other allowance (`fresh_run_of`, above). A range inside
        // it is a vertex; whether the chain keeps it to one run is the DP's to
        // enforce, below.
        let fresh_run = fresh_run_of(c);
        let fits = |range: (u32, u32)| -> bool {
            cap.is_none_or(|k| charged(range) <= k)
                || fresh_run.is_some_and(|w| range.1 - range.0 <= w)
        };
        let over_capacity = !fits((lo, hi));
        let mut push = |range: (u32, u32)| {
            // A cut the model cannot be run at is no vertex, whichever of the
            // boundaries above or below asked for it.
            if !fits(range) || super::cuts_before(range, c.first_cut) {
                return;
            }
            let led_role = if range.0 == 0 {
                may_lead_a_chain(c, local_node_id).then_some(ChainRole::LeadsTheChain)
            } else {
                may_join_a_led_chain(c, local_node_id).then_some(ChainRole::InLedChain)
            };
            vertices.push(Vertex {
                cand_idx,
                range,
                cost_ms: vertex_cost(c, range, local_node_id, num_layers, prompt_tokens).total(),
                led_cost_ms: led_role.map(|role| {
                    vertex_cost_as(c, range, local_node_id, num_layers, prompt_tokens, role, 0)
                        .total()
                }),
            });
        };
        // The whole range is always available, so a chain that was routable
        // before stays routable — unless this peer has told us it cannot hold
        // that many layers, in which case `push` drops it and the sub-ranges
        // below are its only way to contribute.
        push((lo, hi));
        // A peer that cannot take its whole range is split even when partial
        // ranges are off: this is a correctness bound, not the throughput
        // optimisation that flag governs. Holding all 32 layers and being able
        // to load 32 layers are different claims, and routing the whole model
        // to a node that can only take 20 of them costs a round trip and a
        // refusal.
        if !split_enabled && !over_capacity {
            // The range its own worker already holds, on every pass: the one
            // shape it runs with nothing to load, and no cut in anyone else's
            // range — it joins a chain only where its neighbours' vertices
            // already meet its ends (a split that answered the last request).
            // Behind `meet_held` alone, a pass that found ANY route never saw
            // it (FUTURE_WORK #3 (e), 2026-10-18): a peer holding [0..19) on
            // disk and [0..18) loaded was offered only its whole [0..19), so
            // the next peer, holding [18..48) loaded, was planned [19..48) —
            // 29 layers its exact-key worker reads again — and a warm 30B
            // chain was priced 84.9 s for the ~20 s it took. Petals routes the
            // same way: over the blocks each server has LOADED
            // (`sequence_manager.py`), never a span it would load.
            for h in &c.held_ranges {
                let range = (h.range.0, h.range.1.min(num_layers));
                if lo <= range.0 && range.1 <= hi && range.0 < range.1 && range != (lo, hi) {
                    push(range);
                }
            }
            // Its range cut at this node's flow cap, on the far pass (#504,
            // `cut_for_the_flow`): the one cut a balance asks for.
            if let Some(k) = flow_cap_layers.filter(|&k| lo < k && k < hi) {
                push((lo, k));
                push((k, hi));
            }
            // A range short of the whole model entered where one of THIS
            // node's own held ranges ends, on every pass (#573 (2)): what this
            // node runs with nothing to load joins a chain only where a
            // neighbour's vertex meets its end, and with partial ranges off
            // none did — a peer holding [0..63) loaded beside this node's
            // [0..21) and [63..64) offered only its whole range, so the split
            // starting here (the one its block drafter guesses for:
            // Qwen3.8-27B 5.2 tok/s against 2.8, 2026-12-10) was no route at
            // all. Prior art: Petals' router enters a server's span part-way
            // and runs it to the span's end before switching
            // (`sequence_manager.py`: "we force to go to the end of it before
            // switching to a new one") — so the remainder only, never a
            // prefix. Never a WHOLE model's range: a slice of a peer's whole
            // copy keeps that copy's processor share, and lost to handing the
            // peer the request (#3 (j15): 2.5-3.1 tok/s against 5.2-5.7; 4.26
            // against 4.39 here, 2026-12-10) — #180's A/B, not this.
            if &c.node_id != local_node_id && (lo > 0 || hi < num_layers) {
                for &p in held_here_ends.iter().filter(|&&p| lo < p && p < hi) {
                    push((p, hi));
                }
            }
            // One of THIS node's ranges entered where a peer's range stops,
            // on every pass — the mirror of the cut above, at a split's far
            // end (`enter_here_where_a_peer_stops`).
            if &c.node_id == local_node_id {
                for &p in held_there_ends.iter().filter(|&&p| lo < p && p < hi) {
                    push((p, hi));
                }
            }
            // Its range cut where some machine's held range begins or ends:
            // a cut in a route that exists, so only on a pass that found none
            // (#275's rule — see `route_shortest_path`).
            if meet_held {
                for &p in held_points.iter().filter(|&&p| lo < p && p < hi) {
                    push((lo, p));
                    push((p, hi));
                }
            }
            continue;
        }
        // Partial use of a range. Without these a candidate could only ever
        // serve its range in full, so a node holding the entire model was the
        // only representable route and no other node's shards could contribute
        // — regardless of how much slower that node was.
        for (i, &p) in split_points.iter().enumerate() {
            if p < lo || p >= hi {
                continue;
            }
            for &q in &split_points[i + 1..] {
                if q > hi {
                    break;
                }
                if (p, q) != (lo, hi) {
                    push((p, q));
                }
            }
        }
    }

    // The runner-up a whole-model plan is logged beside ([`cheapest_split`]):
    // every vertex but the whole model's.
    if split_only {
        vertices.retain(|v| !(v.range.0 == 0 && v.range.1 >= num_layers));
    }
    // One tail of a split ([`route_each_tail`]): a vertex ending the model
    // part-way in is kept only on that side; a whole-model vertex on both.
    if let Some(tail) = tail {
        vertices.retain(|v| {
            v.range.1 < num_layers
                || v.range.0 == 0
                || SplitTail::of(&candidates[v.cand_idx].node_id, local_node_id) == tail
        });
    }
    // And one head (#573): a vertex starting the model and ending part-way
    // in is kept only on that side; a whole-model vertex on both.
    if let Some(head) = ends.head {
        vertices.retain(|v| {
            v.range.0 > 0
                || v.range.1 >= num_layers
                || SplitHead::of(&candidates[v.cand_idx].node_id, local_node_id) == head
        });
    }
    // And this node's leading run ends AT its flow cap: no layer past it here,
    // in pieces either (a run cut back to back, [0,12) + [12,16), is the same
    // run past the cap), and no shorter first piece. Its whole-model vertex
    // stays, and is not the flow's shape.
    if let Some(k) = flow_cap_layers {
        vertices.retain(|v| {
            &candidates[v.cand_idx].node_id != local_node_id
                || (v.range.0 == 0 && v.range.1 >= num_layers)
                || (v.range.1 <= k && (v.range.0 != 0 || v.range.1 == k))
        });
    }
    if vertices.is_empty() {
        return Err(SwarmError::PipelineError(
            "parallax: no candidate ranges".into(),
        ));
    }
    // Which machines this pass offers the whole model as one vertex — their
    // whole run is priced there, never as pieces (the forward DP, below).
    let mut runs_whole_as_one_vertex = vec![false; candidates.len()];
    for v in vertices
        .iter()
        .filter(|v| v.range.0 == 0 && v.range.1 >= num_layers)
    {
        runs_whole_as_one_vertex[v.cand_idx] = true;
    }

    // The source segment starts at layer 0, so it is the one handed the prompt
    // itself. Under `encrypted_pipeline` that is this node by construction and
    // the question does not arise; otherwise a peer taking it reads the prompt
    // in the clear, and `super::trusted_with_the_plaintext_prompt` is the same
    // bar the whole-model hand-off has always applied before showing a peer
    // one. The search applied none, so a chain it built could put a docked
    // peer on layer 0 — invisible, because the only trust check in the
    // scheduler sat in the gate this search runs INSTEAD of.
    //
    // ONE predicate, parameterised. It was written out three times — the
    // enforceability test, the warning's guard, and the filter itself — with
    // subtle differences between them, so a clause added to one would silently
    // desynchronise the others and the bar would stand down believing in an
    // alternative the filter rejects.
    let source_ok = |v: &Vertex, apply_trust: bool| -> bool {
        if v.range.0 != 0 {
            return false;
        }
        let c = &candidates[v.cand_idx];
        if !c.can_be_first {
            return false;
        }
        if encrypted_pipeline && &c.node_id != local_node_id {
            return false;
        }
        if apply_trust && !super::trusted_with_the_plaintext_prompt(c, local_node_id) {
            return false;
        }
        true
    };

    // Sink filter: end==num_layers. Must have can_be_last. Encrypted: must be local.
    let is_sink = |v: &Vertex| -> bool {
        if v.range.1 != num_layers {
            return false;
        }
        let c = &candidates[v.cand_idx];
        if !c.can_be_last {
            return false;
        }
        if encrypted_pipeline && &c.node_id != local_node_id {
            return false;
        }
        true
    };

    // Asked WITHOUT trust: this error is about the shape of the graph, and
    // blaming trust for a model no one holds layer 0 of would send a reader
    // looking for a docked peer that does not exist. Whether the bar can be
    // honoured is decided below, on the route rather than on a vertex.
    if !vertices.iter().any(|v| source_ok(v, false)) {
        return Err(SwarmError::PipelineError(NO_SOURCE.into()));
    }
    if !vertices.iter().any(is_sink) {
        return Err(SwarmError::PipelineError(NO_SINK.into()));
    }

    // Topological order: sort by (range.0 asc, range.1 asc). DAG edges always go
    // from smaller end to larger start, and within the same start we want smaller
    // spans processed first so later vertices can relax against them.
    let mut order: Vec<usize> = (0..vertices.len()).collect();
    order.sort_by(|&a, &b| {
        vertices[a]
            .range
            .0
            .cmp(&vertices[b].range.0)
            .then(vertices[a].range.1.cmp(&vertices[b].range.1))
    });

    // DP: best_cost[v] = min total cost reaching vertex v as a sink of some source.
    // parent[v] = predecessor vertex for path reconstruction.
    let n = vertices.len();

    // A memory bound is per NODE, not per segment. Capping each vertex alone is
    // not enough: the DP will happily give a capped peer two sub-ranges that
    // each fit and together do not, and `merge_contiguous` then hands it back
    // the whole model. (Caught by
    // `a_peer_is_not_handed_more_layers_than_it_says_it_can_hold` — the first
    // cut of this bound shipped that hole.)
    //
    // So what a chain charges a capped peer is SUMMED along it (#614): the
    // peer may come back for a second range only while both fit its figure
    // together ([`capped_peer_takes`]). Until 2026-12-16 it could appear at
    // most ONCE, which also kept the activations from leaving it and coming
    // back — but that hop is priced by the vertex it enters, at every visit,
    // so the price can make that call. Where holdings are scattered the old
    // rule left no chain at all: Qwen3.6-35B-A3B over four peers fit every
    // figure only by going back to one of them for three layers, and each
    // request failed "not in pieces one chain of them can run in turn".
    // Carried along the best path, so — like the local total below — a sound
    // bound and not a complete search; the caller's relaxed pass is the
    // backstop either way. A/B `SWARMLLM_CAPPED_PEER_ONCE=1`: at most once.
    let mut cap_slot: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let mut slot_cap: Vec<f64> = Vec::new();
    {
        for v in &vertices {
            let c = &candidates[v.cand_idx];
            // **The local node is exempt, and prompt privacy is why**
            // (gotcha #481). Both halves of the argument above are about a
            // REMOTE node: it pays its network hop twice, and its memory is
            // known only from what it advertises. This node pays no hop, and
            // an encrypted route REQUIRES it at both ends — so once #452 gave
            // the local node a bound it became a capped candidate, and the
            // default privacy shape stopped being routable. The DP then
            // returned the all-local chain instead, which is `Ok`, so the
            // caller's relaxed pass never ran and the request silently took a
            // route priced 11.8x worse with nothing logged.
            //
            // The memory half still applies and is enforced after
            // reconstruction, where the summed span can actually be measured.
            if &c.node_id == local_node_id {
                continue;
            }
            if let Some(cap) = capacity.peer_cap(c) {
                cap_slot.entry(v.cand_idx).or_insert_with(|| {
                    slot_cap.push(cap);
                    slot_cap.len() - 1
                });
            }
        }
    }
    // A path's charges to each capped peer (by slot), `None` where it has not
    // entered that peer: what the path ending at `v` becomes when `w` follows
    // it (`v` is `None` for a source), or `None` where `w` is a capped peer it
    // may not enter again — at all, on a pass held to `once`.
    let charged_after = |so_far: Option<&[Option<f64>]>, v: Option<usize>, w: usize, once: bool| {
        let mut next = so_far.map_or_else(|| vec![None; slot_cap.len()], <[_]>::to_vec);
        if let Some(&slot) = cap_slot.get(&vertices[w].cand_idx) {
            let after_itself = v.is_some_and(|v| vertices[v].cand_idx == vertices[w].cand_idx);
            let charge = candidates[vertices[w].cand_idx].capacity_charge(vertices[w].range);
            next[slot] = Some(capped_peer_takes(
                next[slot],
                charge,
                slot_cap[slot],
                after_itself,
                once,
            )?);
        }
        Some(next)
    };

    // The LOCAL node's memory bound, carried along the best path the same way
    // the capped-peer mask is.
    //
    // This node is the one candidate exempt from "appears at most once" above
    // (prompt privacy needs it at both ends), so the per-vertex cap cannot
    // bound what it takes IN TOTAL — three local sub-ranges each inside the cap
    // can sum to the whole model, and `merge_contiguous` then hands it exactly
    // that. The total was checked only after reconstruction, where failing
    // abandons the WHOLE search rather than the one chain that broke the rule;
    // the caller's relaxed pass then dropped every bound including this one and
    // returned the very chain just refused, which the loader refused again 50 ms
    // later with no re-plan behind it (report #025, on a 48-layer model against
    // a bound of 40).
    //
    // Checked here, an over-budget chain is simply never built and the search
    // returns the cheapest one that fits — which on that machine is the
    // boomerang across the peer that holds every layer.
    //
    // Carried along the single best path, so — exactly like `charged` — it
    // is a sound bound and not a complete search: a cheaper predecessor that
    // exhausts the budget can hide a costlier one that would have fitted. Both
    // backstops behind it are unchanged: the exact summed check after
    // reconstruction, and the caller's next relaxation.
    let local_cap: Option<u32> = if capacity.binds_local() {
        candidates
            .iter()
            .find(|c| &c.node_id == local_node_id)
            .and_then(|c| c.max_hostable_layers)
            // `Some(0)` still moves one layer, so a privacy end can always be
            // served and the DP terminates — the same floor the summed check
            // below applies.
            .map(|k| k.max(1))
    } else {
        None
    };
    let is_local_vertex =
        |vi: usize| -> bool { &candidates[vertices[vi].cand_idx].node_id == local_node_id };
    // What a local range costs against `local_cap`: the layers it would ADD
    // to what this node's worker already holds (#95), which for a node
    // holding nothing is its width, exactly as before — and its width again
    // once this node's conversation memory has refused the prompt (#263) —
    // weighed as it LOADS (#376): a range ending the model adds its output
    // head, one starting it its token table. The one definition,
    // `NodeCandidate::charge_in_bound`, the weighing the vertex filter above
    // asks through `capacity_charge`. Counted in bare layers, a second run
    // the fresh-run allowance let past that filter was never weighed with its
    // head: Qwen3.8-27B's `[63,64)` beside a held `[0,21)` counted 1 of the
    // card's 3 where it loads 5.1, and the loader refused it mid-request
    // (2026-12-18, the #574 field A/B).
    let local_added = |range: (u32, u32)| -> u32 {
        candidates
            .iter()
            .find(|c| &c.node_id == local_node_id)
            .map_or(range.1 - range.0, |c| {
                c.charge_in_bound(range, local_node_id)
            })
    };
    // A path's local total is carried as (what earlier local runs added, where
    // the CURRENT local run began). Two adjacent local vertices are merged into
    // ONE range by `merge_contiguous` before the loader sees them, and a merged
    // range is priced differently from its parts — [0..2) and [2..14) are two
    // ranges, [0..14) is one that may subsume a resident one or not — so the
    // run is priced as the range the loader will actually be handed.
    let local_total = |base: u32, run_start: Option<u32>, end: u32| -> u32 {
        run_start.map_or(base, |s| base.saturating_add(local_added((s, end))))
    };
    // This node's other allowance (`NodeCandidate::fresh_run_layers`): a chain
    // giving it exactly ONE run may take that run's WIDTH up to this, whatever
    // the run adds — a fresh worker loads all of it, part on the card and part
    // on the processor. A second run grows that worker on the card, so a chain
    // with two or more is held to `local_cap` in layers added, the split
    // included — except the model's two ends on a fresh worker, whose spawn
    // leaves the card room for the second (#481 (5), [`ends_here_together`]).
    // Offering the split to every chain is what had a 12 GB card handed two
    // more ranges of a 30B it could not grow into (2026-10-07).
    let local_fresh_run: Option<u32> = if capacity.binds_local() {
        candidates
            .iter()
            .find(|c| &c.node_id == local_node_id)
            .and_then(|c| c.fresh_run_layers)
    } else {
        None
    };
    // And the one shape of TWO runs a fresh worker loads: the model's two ENDS
    // ([`ends_here_together`]) — the first run starting it, the second ending
    // it, weighed as they load, together within that width.
    let local_ends_together: Option<u32> = local_fresh_run.filter(|_| {
        ends_here_together()
            && candidates
                .iter()
                .find(|c| &c.node_id == local_node_id)
                .is_some_and(|c| c.held_ranges.is_empty())
    });
    // Does a chain's share for this node fit? `runs` counts its local runs (2
    // meaning two or more), `closed_width` is the width of its one run once
    // that run has closed, `starts_here` whether the chain's first run is this
    // node's from layer 0.
    let local_fits = |base: u32,
                      run: Option<u32>,
                      end: u32,
                      runs: u8,
                      closed_width: u32,
                      starts_here: bool|
     -> bool {
        if local_cap.is_none_or(|cap| local_total(base, run, end) <= cap) {
            return true;
        }
        let Some(width) = local_fresh_run else {
            return false;
        };
        match (runs, run) {
            (1, Some(start)) => end - start <= width,
            (1, None) => closed_width <= width,
            // The second run is still open — it may yet end the model, which
            // only the sink can tell; one closed by a peer after it is not
            // the ends' shape.
            (_, Some(_)) => {
                starts_here && local_ends_together.is_some_and(|w| local_total(base, run, end) <= w)
            }
            _ => false,
        }
    };
    // A vertex's cost with `ahead` layers of its machine's run before it in
    // the chain ([`layers_ahead_in_run`]) — driven from here, or in a led
    // chain (`None` where it cannot be in one). The precomputed cost is the
    // run's start; only a machine whose card takes part of a range prices a
    // continuation differently.
    let cost_in_run = |w: usize, ahead: u32, led: bool| -> Option<f32> {
        let v = &vertices[w];
        let precomputed = if led { v.led_cost_ms } else { Some(v.cost_ms) };
        let c = &candidates[v.cand_idx];
        if ahead == 0 || c.card_layers.is_none() {
            return precomputed;
        }
        let role = match (led, v.range.0) {
            (false, _) => ChainRole::DrivenFromHere,
            (true, 0) => ChainRole::LeadsTheChain,
            (true, _) => ChainRole::InLedChain,
        };
        precomputed.map(|_| {
            vertex_cost_as(
                c,
                v.range,
                local_node_id,
                num_layers,
                prompt_tokens,
                role,
                ahead,
            )
            .total()
        })
    };
    // One pass of the search, seeded from the sources `apply_trust` allows.
    // Everything else — the forward relaxation, both memory bounds, the sink
    // choice — is identical, because trust is a statement about who may take
    // layer 0 and nothing else.
    //
    // Returns the winning sink and the parent chain that reaches it, or `None`
    // when no source it was allowed to start from can reach any sink.
    //
    // `led_by`: a pass over chains the vertex `h` LEADS (FUTURE_WORK #3 (a)) —
    // seeded from `h` alone, through peers' vertices only, each entered from
    // its predecessor (`led_hop_ms`), and closed by the hop from the sink back
    // to `h`. Exact for a fixed head, because every cost on such a path is a
    // vertex's or an edge's and the closing hop depends only on its two ends.
    //
    // The driven pass still starts from a head that may lead, so a chain
    // through a peer the led pass cannot price (no coordinate, no chaining) is
    // still routable, priced as before. A chain the led pass CAN price is
    // never cheaper driven: its hops are one-way legs between consecutive
    // machines, and by the triangle inequality on the coordinates
    // (`distance_ms` is planar distance plus both heights) the legs round a
    // ring cost no more than a round trip from here to each of them — so the
    // cheaper of the two prices, the one the search keeps, is the led one, the
    // price `chain_cost_terms` reports.
    let run_pass = |apply_trust: bool,
                    led_by: Option<usize>,
                    once: bool|
     -> Option<(Vec<Option<usize>>, usize, f32)> {
        let mut best_cost = vec![f32::INFINITY; n];
        let mut parent: Vec<Option<usize>> = vec![None; n];
        let mut charged: Vec<Vec<Option<f64>>> = vec![Vec::new(); n];
        // What local runs BEFORE the current one added, and where the current
        // local run began (`None` when the path's last vertex is a peer's).
        let mut local_base = vec![0u32; n];
        let mut local_run: Vec<Option<u32>> = vec![None; n];
        // How many local runs the path has (two meaning two or more), and the
        // width of its one run once closed — see `local_fits`.
        let mut local_runs = vec![0u8; n];
        let mut closed_width = vec![0u32; n];
        // Whether the path's first vertex is this node's (its run starts the
        // model) — the first half of the ends' shape (`local_ends_together`).
        let mut starts_here = vec![false; n];
        // How many of this node's layers the path holds so far, in every run:
        // what a later run here finds ahead of it on the card
        // ([`layers_ahead_in_run`]).
        let mut here_width = vec![0u32; n];
        // The width of the run of one machine's vertices the path ends in —
        // what a next vertex of the same machine has ahead of it.
        let mut run_width = vec![0u32; n];

        // Initialize sources.
        for i in 0..n {
            if source_ok(&vertices[i], apply_trust) {
                let seed = match led_by {
                    None => Some(vertices[i].cost_ms),
                    Some(h) => vertices[i].led_cost_ms.filter(|_| i == h),
                };
                let Some(seed) = seed else {
                    continue;
                };
                let run = is_local_vertex(i).then_some(vertices[i].range.0);
                let runs = u8::from(run.is_some());
                if !local_fits(0, run, vertices[i].range.1, runs, 0, run == Some(0)) {
                    continue;
                }
                let Some(at_source) = charged_after(None, None, i, once) else {
                    continue;
                };
                best_cost[i] = seed;
                charged[i] = at_source;
                local_base[i] = 0;
                local_run[i] = run;
                local_runs[i] = runs;
                closed_width[i] = 0;
                starts_here[i] = run == Some(0);
                run_width[i] = vertices[i].range.1 - vertices[i].range.0;
                here_width[i] = if run.is_some() { run_width[i] } else { 0 };
            }
        }

        // Forward DP.
        for &v_idx in &order {
            if !best_cost[v_idx].is_finite() {
                continue;
            }
            let v_end = vertices[v_idx].range.1;
            if v_end >= num_layers {
                continue; // nothing to extend
            }
            // Find successors: vertices whose start equals v_end.
            // Scan is O(n); with many candidates we could bucket by start_layer but
            // vertex counts stay small (bounded by peer_count * ranges_per_peer).
            for &w_idx in &order {
                if vertices[w_idx].range.0 != v_end {
                    continue;
                }
                // The split a whole-model plan passed over ([`cheapest_split`])
                // never steps from one of a machine's ranges onto its next:
                // that chain is the machine's whole run, priced as one
                // ([`layers_ahead_in_run`]) — the vertex this pass leaves out
                // — and reported as a split it read `[(0,24), (24,48)]` on one
                // computer (#3 (j4), real link 2026-11-13). Coming back to a
                // machine after another is a split.
                //
                // On every pass, a chain that is ONE machine from layer 0 to
                // the last — its run so far starts the model (`run_width`) and
                // this step ends it — is that machine's whole run, and its
                // whole-model vertex prices it (a hand-off, or this node's own
                // run). Taken as pieces, each piece was a split's segment,
                // charged a split's rounds (`NodeCandidate::rounds_entered`,
                // the yield a round dividing its passes) where the vertex is
                // charged every pass: this node's 14B as [0..24) + [24..48)
                // priced 17.5 s against 22.4 s for the same run whole, won,
                // ran here whole at 5.3 tok/s, and the "Start and finish"
                // route through Australia was never weighed against an honest
                // price (real link `TAG=readme286c`, 2026-11-14). Petals'
                // route search keeps a server's back-to-back blocks ONE span
                // (`sequence_manager.py`). Only where that vertex is on offer:
                // a machine with no whole-model vertex keeps the pieces as its
                // only way to run the model.
                let same_machine = vertices[w_idx].cand_idx == vertices[v_idx].cand_idx;
                let whole_run_in_pieces = run_width[v_idx] == v_end
                    && vertices[w_idx].range.1 >= num_layers
                    && runs_whole_as_one_vertex[vertices[v_idx].cand_idx];
                if same_machine && (split_only || whole_run_in_pieces) {
                    continue;
                }
                // A capped peer the chain cannot hand this range as well.
                let Some(w_charged) =
                    charged_after(Some(&charged[v_idx]), Some(v_idx), w_idx, once)
                else {
                    continue;
                };
                // Extending a local run keeps its start; stepping onto a
                // local vertex from a peer's starts a new run, and stepping
                // onto a peer's closes the run into the base.
                let (runs_before, width_before) = (local_runs[v_idx], closed_width[v_idx]);
                let (base, run, runs, width) = match (is_local_vertex(w_idx), local_run[v_idx]) {
                    (true, Some(s)) => (local_base[v_idx], Some(s), runs_before, width_before),
                    (true, None) => (
                        local_base[v_idx],
                        Some(vertices[w_idx].range.0),
                        runs_before.saturating_add(1).min(2),
                        width_before,
                    ),
                    (false, Some(s)) => (
                        local_total(local_base[v_idx], Some(s), v_end),
                        None,
                        runs_before,
                        if runs_before == 1 {
                            v_end - s
                        } else {
                            width_before
                        },
                    ),
                    (false, None) => (local_base[v_idx], None, runs_before, width_before),
                };
                if !local_fits(
                    base,
                    run,
                    vertices[w_idx].range.1,
                    runs,
                    width,
                    starts_here[v_idx],
                ) {
                    // Extending here would give this node more layers, across all
                    // its segments, than its own loader will take.
                    continue;
                }
                // Entering `w`: its own cost, or in a led chain its cost there
                // plus the hop into it from `v`'s machine — as part of the
                // run it continues where `v` is the same machine's.
                let w_width = vertices[w_idx].range.1 - vertices[w_idx].range.0;
                let ahead = layers_ahead_in_run(
                    vertices[w_idx].cand_idx == vertices[v_idx].cand_idx,
                    run_width[v_idx],
                    if is_local_vertex(w_idx) {
                        here_width[v_idx]
                    } else {
                        0
                    },
                );
                let step = match led_by {
                    None => cost_in_run(w_idx, ahead, false),
                    Some(_) => cost_in_run(w_idx, ahead, true)
                        .zip(led_hop_ms(
                            &candidates[vertices[v_idx].cand_idx],
                            &candidates[vertices[w_idx].cand_idx],
                        ))
                        .map(|(own, hop)| own + hop),
                };
                let Some(mut step) = step else {
                    continue;
                };
                let w_cand = vertices[w_idx].cand_idx;
                let entered_before = cap_slot
                    .get(&w_cand)
                    .is_some_and(|&slot| charged[v_idx][slot].is_some());
                if entered_before && led_by.is_none() {
                    let range = vertices[w_idx].range;
                    step += second_visit_ms(&candidates[w_cand], range, ahead, num_layers);
                }
                let new_cost = best_cost[v_idx] + step;
                if new_cost < best_cost[w_idx] {
                    best_cost[w_idx] = new_cost;
                    parent[w_idx] = Some(v_idx);
                    charged[w_idx] = w_charged;
                    local_base[w_idx] = base;
                    local_run[w_idx] = run;
                    local_runs[w_idx] = runs;
                    closed_width[w_idx] = width;
                    starts_here[w_idx] = starts_here[v_idx];
                    here_width[w_idx] =
                        here_width[v_idx] + if is_local_vertex(w_idx) { w_width } else { 0 };
                    run_width[w_idx] = ahead + (vertices[w_idx].range.1 - vertices[w_idx].range.0);
                }
            }
        }

        // Pick the best sink. A led chain is two segments or more (one is a
        // whole-model hand-off, priced as one), and is closed by the hop from
        // its tail back to its head.
        let sink_cost = |i: usize| -> Option<f32> {
            match led_by {
                None => Some(best_cost[i]),
                Some(h) if i == h => None,
                Some(h) => led_hop_ms(
                    &candidates[vertices[i].cand_idx],
                    &candidates[vertices[h].cand_idx],
                )
                .map(|closing| best_cost[i] + closing),
            }
        };
        // At an equal price, the chain giving this node fewer runs: a second
        // run here is grown into the room its spawn left (#481 (5)), a
        // refusal the one run cannot meet.
        let best_sink = (0..n)
            .filter(|&i| is_sink(&vertices[i]))
            .filter_map(|i| sink_cost(i).map(|cost| (i, cost)))
            .min_by(|a, b| {
                a.1.partial_cmp(&b.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(local_runs[a.0].cmp(&local_runs[b.0]))
            });

        match best_sink {
            Some((i, cost)) if cost.is_finite() => Some((parent, i, cost)),
            _ => None,
        }
    };

    // The bar is enforced when a TRUSTED source can actually reach a sink, and
    // stood down only when none can.
    //
    // It used to ask whether a trusted source VERTEX existed, which is a
    // different question and answers it wrongly in the shape that matters: a
    // trusted peer holding only (0, 4) makes the bar "enforceable", the docked
    // peer holding the model whole is then dropped from the sources, and if
    // nothing covers the rest the search fails a request it previously served.
    // The comment promised the opposite — that it would stand down rather than
    // fail a routable request — and for that shape it did not.
    //
    // Standing down on the ROUTE costs a second pass only when the first found
    // nothing, which is exactly when the request was about to fail anyway.
    // Every pass for one trust setting: the driven one, then one per head that
    // may lead a chain, the cheapest winning. A led chain found is a route
    // found — the trust bar below stands down only when neither kind exists.
    //
    // Every pass in ONE mode of `visits`: a capped peer kept to one range of
    // the chain (the shape every plan had before #614, and Petals' only one),
    // or entering one again where its ranges fit together. The router asks
    // for the second only after every pass of the first failed
    // ([`route_shortest_path_as`]).
    let search_kept = |apply_trust: bool, once: bool| -> Option<(Vec<Option<usize>>, usize, f32)> {
        let mut best = run_pass(apply_trust, None, once);
        for h in (0..n).filter(|&h| vertices[h].range.0 == 0 && vertices[h].led_cost_ms.is_some()) {
            if let Some(led) = run_pass(apply_trust, Some(h), once) {
                if best.as_ref().is_none_or(|b| led.2 < b.2) {
                    tracing::debug!(
                        head = %candidates[vertices[h].cand_idx].node_id,
                        cost_ms = led.2,
                        driven_ms = ?best.as_ref().map(|b| b.2),
                        "parallax: a chain its head leads prices cheapest so far"
                    );
                    best = Some(led);
                }
            }
        }
        best
    };
    let once = visits == PeerVisits::OnceEach || capped_peer_once();
    let search = |apply_trust: bool| search_kept(apply_trust, once);
    let (parent, sink_idx, _cost) = match search(true) {
        Some(found) => found,
        None => match search(false) {
            Some(found) => {
                // Named at the call site because `Vertex` is local to this
                // function — and the peers about to be shown the prompt are the
                // whole point of the message.
                let mut untrusted: Vec<(String, f32)> = vertices
                    .iter()
                    .filter(|v| v.range.0 == 0)
                    .map(|v| &candidates[v.cand_idx])
                    .filter(|c| c.can_be_first && &c.node_id != local_node_id)
                    .filter(|c| !super::trusted_with_the_plaintext_prompt(c, local_node_id))
                    .map(|c| (c.node_id.to_string(), c.trust_score))
                    .collect();
                untrusted.sort_by(|a, b| b.1.total_cmp(&a.1));
                untrusted.dedup_by(|a, b| a.0 == b.0);
                untrusted.truncate(4);
                note_prompt_trust_stood_down(&untrusted, num_layers);
                found
            }
            // Neither pass routed, so trust was never the obstacle and must not
            // be named as one.
            None => {
                return Err(SwarmError::PipelineError(
                    "parallax: no reachable source→sink path".into(),
                ));
            }
        },
    };

    // Reconstruct path.
    let mut chain: Vec<usize> = Vec::new();
    let mut cur = Some(sink_idx);
    while let Some(i) = cur {
        chain.push(i);
        cur = parent[i];
    }
    chain.reverse();

    // Convert to PipelineSegments.
    let segments: Vec<PipelineSegment> = chain
        .into_iter()
        .map(|i| {
            let v = &vertices[i];
            let c = &candidates[v.cand_idx];
            PipelineSegment {
                node_id: c.node_id.clone(),
                shard_id: c.shard_id.clone(),
                layer_range: v.range,
                fresh_slice: false,
            }
        })
        .collect();

    // The memory half of the rule the local node was exempted from above.
    // Exempting it from "appears at most once" must not exempt it from "does
    // not take on more layers than it can hold" — and here, unlike inside the
    // relaxation, the summed span can simply be measured. Failing means the
    // caller's relaxed pass runs, which is the same backstop every other
    // capacity refusal in this function uses.
    if capacity.binds_local() {
        if let Some(cap) = candidates
            .iter()
            .find(|c| &c.node_id == local_node_id)
            .and_then(|c| c.max_hostable_layers)
        {
            // Over the ranges the loader will be HANDED: adjacent local
            // segments merged first, as `merge_contiguous` will merge them,
            // then each priced at the layers it would add (#95).
            let mut local_runs: Vec<(u32, u32)> = Vec::new();
            for s in segments.iter().filter(|s| &s.node_id == local_node_id) {
                match local_runs.last_mut() {
                    Some(last) if last.1 == s.layer_range.0 => last.1 = s.layer_range.1,
                    _ => local_runs.push(s.layer_range),
                }
            }
            // One run a fresh worker would split is the other way to fit — or
            // the model's two ends on one, weighed as they load.
            let ours: u32 = local_runs.iter().copied().map(local_added).sum();
            let one_fresh_run = match local_runs.as_slice() {
                [(start, end)] => local_fresh_run.is_some_and(|width| end - start <= width),
                [(0, _), (_, end)] if *end >= num_layers => {
                    local_ends_together.is_some_and(|width| ours <= width)
                }
                _ => false,
            };
            if ours > cap.max(1) && !one_fresh_run {
                return Err(SwarmError::PipelineError(format!(
                    "parallax: this node would take {ours} layers across its segments, \
                     more than the {cap} it can hold"
                )));
            }
        }
    }

    // Sanity: segments must contiguously cover [0, num_layers).
    let mut expect = 0u32;
    for s in &segments {
        if s.layer_range.0 != expect {
            return Err(SwarmError::PipelineError(format!(
                "parallax: non-contiguous chain at layer {expect}"
            )));
        }
        expect = s.layer_range.1;
    }
    if expect != num_layers {
        return Err(SwarmError::PipelineError(format!(
            "parallax: chain ends at {expect}, want {num_layers}"
        )));
    }

    Ok(segments)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ModelId, ShardId};

    fn cand(
        byte: u8,
        ranges: Vec<(u32, u32)>,
        latency_ms: u32,
        load: f32,
        can_be_first: bool,
        can_be_last: bool,
        est_tokens_per_sec: f32,
    ) -> NodeCandidate {
        NodeCandidate {
            node_id: NodeId([byte; 32]),
            shard_id: ShardId {
                model_id: ModelId("m".into()),
                index: 0,
            },
            available_ranges: ranges,
            reach: crate::inference::scheduler::ReachTier::DirectMeasured,
            latency_ms,
            load,
            trust_score: 1.0,
            can_be_first,
            can_be_last,
            region_score: 1.0,
            est_tokens_per_sec,
            layer_work: 1.0,
            experts_share: 0.0,
            guesses_only_in_a_flow: false,
            yields_without_the_drafter: Default::default(),
            activation_bytes_per_token: ACTIVATION_BYTES_PER_TOKEN as f32,
            observed_latency_ms_per_layer: None,
            observed_latency_timed_on: None,
            observed_fixed_ms_per_visit: None,
            observed_delegated_ms_per_layer: None,
            expected_attempts: 1.0,
            is_pool_member: false,
            gpu_vram_available_mb: None,
            max_hostable_layers: None,
            max_hostable_layers_at_face_value: None,
            max_hostable_layers_at_ceiling: None,
            observed_prompt_rate: None,
            observed_whole_prompt_floor_ms_per_layer_token: None,
            observed_tail_round: None,
            has_gpu: false,
            held_ranges: Vec::new(),
            ran_for_us: Vec::new(),
            published_room: None,
            cached_prefix_tokens: 0,
            split_openings: Vec::new(),
            cold_load_ms_per_layer: 0.0,
            load_waived_ms: 0.0,
            reply_tokens_at_most: None,
            reply_tokens_expected: None,
            split_tokens_per_round: None,
            split_tokens_per_round_far_tail: None,
            split_tokens_per_round_far_head: None,
            split_tokens_per_round_far_head_far_tail: None,
            split_tokens_per_round_led: None,
            ring: Default::default(),
            stated_ms_per_layer: None,
            fresh_run_layers: None,
            first_cut: 1,
            flow_cap: None,
            card_layers: None,
            processor_run_first: false,
            fresh_slice_offered: false,
            room_held_by_other_models: false,
            processor_tokens_per_sec: 0.0,
            range_weights: None,
            prompt_memory_refused: false,
            prompt_fit_counts_caches: false,
            memory_refused_this_request: false,
            goodput_bytes_per_sec: None,
        }
    }

    /// FUTURE_WORK #3, 2026-10-18: the per-token terms are charged for the
    /// passes the reply can take — `ASSUMED_FORWARD_PASSES`, or fewer where its
    /// `max_tokens` allows fewer — and the once-per-request ones are not.
    /// A peer at `x` ms along a line, no height: two such peers are predicted
    /// `|x1 - x2|` ms apart, round trip.
    fn on_the_line(c: &mut NodeCandidate, x: f32) {
        c.ring = RingFacts {
            request_may_be_led: true,
            coord: Some(NetworkCoord {
                x,
                y: 0.0,
                height: 0.0,
                error: 0.1,
            }),
            leads_splits: true,
            chains_forwards: true,
        };
    }

    /// FUTURE_WORK #777, 2026-12-26, Gemma 4 12B from the live node: a home
    /// server without a card starts the model `[0,9)`, this laptop runs
    /// `[9,44)`, and the last four layers are held by the home server and by a
    /// card in Australia. Ended abroad a round took 299-310 ms, ended at home
    /// 385-459, and the planner took the home in the last three asks.
    fn the_12b_of_1226(
        home_ends_in: Option<f32>,
        abroad_ends_in: Option<f32>,
    ) -> [NodeCandidate; 3] {
        let timed = |ms: f32| crate::daemon::state::TailRound { ms, layers: 4 };
        let on_prompts = |mut c: NodeCandidate, ms_per_layer: f32| {
            c.observed_latency_ms_per_layer = Some(ms_per_layer);
            c.observed_latency_timed_on = Some(crate::daemon::state::TimedOn::PromptPasses);
            c.split_tokens_per_round_far_head_far_tail = Some(4.295);
            c
        };
        let mut home = on_prompts(
            cand(2, vec![(0, 9), (44, 48)], 1, 0.0, true, true, 0.0),
            8.617,
        );
        let laptop = on_prompts(cand(1, vec![(9, 44)], 0, 0.0, false, false, 0.0), 0.646);
        let mut abroad = on_prompts(cand(3, vec![(44, 48)], 143, 0.0, false, true, 0.0), 0.804);
        home.observed_tail_round = home_ends_in.map(timed);
        abroad.observed_tail_round = abroad_ends_in.map(timed);
        [home, laptop, abroad]
    }

    fn ends_at(candidates: &[NodeCandidate]) -> u8 {
        let chain = route_shortest_path(
            48,
            candidates,
            &NodeId([1; 32]),
            false,
            false,
            CapacityBound::Everyone,
            Some(37),
        )
        .expect("a route");
        assert_eq!(chain.len(), 3, "{chain:?}");
        chain[2].node_id.0[0]
    }

    #[test]
    fn a_split_ends_where_the_end_of_the_model_is_really_cheap() {
        let (home, abroad) = (2, 3);
        // As it was: by layers alone the home server's four cost 34 ms.
        assert_eq!(ends_at(&the_12b_of_1226(None, None)), home);
        assert_eq!(ends_at(&the_12b_of_1226(Some(296.0), Some(26.0))), abroad);
        // Abroad was never timed: what is known of the home is enough.
        assert_eq!(ends_at(&the_12b_of_1226(Some(296.0), None)), abroad);
        // A home computer that ends it quickly (a card, say) keeps it.
        assert_eq!(ends_at(&the_12b_of_1226(Some(60.0), Some(26.0))), home);
    }

    /// The round a computer was timed at is what that width is priced at, a
    /// wider run adds its layers, and what the figure per layer holds already
    /// is not charged again. Only a split's last range pays it.
    #[test]
    fn the_end_of_a_model_is_priced_at_the_round_it_was_timed_at() {
        let beyond = |c: &NodeCandidate, range, per_layer| {
            super::tail_beyond_its_layers_ms(c, range, 48, per_layer, 1.0, 1.0)
        };
        let [home, ..] = the_12b_of_1226(Some(296.0), None);
        let near = |a: f32, b: f32| (a - b).abs() < 0.01;
        assert!(near(beyond(&home, (44, 48), 8.0) + 4.0 * 8.0, 296.0));
        assert!(near(beyond(&home, (41, 48), 8.0) + 7.0 * 8.0, 320.0));
        assert_eq!(beyond(&home, (44, 48), 80.0), 0.0);
        for elsewhere in [(0, 9), (9, 44), (0, 48)] {
            assert_eq!(beyond(&home, elsewhere, 8.0), 0.0, "{elsewhere:?}");
        }
        let cost = |c: &NodeCandidate, range| {
            super::vertex_cost(c, range, &NodeId([1; 32]), 48, None).compute_ms
        };
        let [untimed, ..] = the_12b_of_1226(None, None);
        assert!(cost(&home, (44, 48)) > 8.0 * cost(&untimed, (44, 48)));
        assert!(near(cost(&home, (0, 9)), cost(&untimed, (0, 9))));
    }

    /// However a computer's steps were timed, a round that ends the model
    /// there is charged what it took and the trip to it, once: beside a fitted
    /// cost a visit, and beside a figure whose layers carry the trip.
    #[test]
    fn a_timed_end_is_charged_once_beside_every_kind_of_figure() {
        let a_round = |c: &NodeCandidate| {
            let cost = super::vertex_cost(c, (44, 48), &NodeId([1; 32]), 48, None);
            (cost.compute_ms + cost.network_ms) / c.forward_passes()
        };
        let [mut prompts, ..] = the_12b_of_1226(Some(296.0), None);
        prompts.split_tokens_per_round_far_head_far_tail = None;
        let mut fitted = prompts.clone();
        fitted.observed_fixed_ms_per_visit = Some(100.0);
        let steps = |layers| crate::daemon::state::TimedOn::DecodeSteps { samples: 9, layers };
        fitted.observed_latency_timed_on = Some(steps(4));
        let mut spread = prompts.clone();
        spread.observed_latency_ms_per_layer = Some(40.0);
        spread.observed_latency_timed_on = Some(steps(4));
        for (figure, c) in [("prompts", prompts), ("fitted", fitted), ("spread", spread)] {
            let ms = a_round(&c);
            assert!((ms - 297.0).abs() < 0.1, "{figure}: {ms} for 296 + 1");
        }
    }

    /// A far computer that ends the model pays the way there once a visit,
    /// whether its run is one piece or was cut in two, and no more of it where
    /// the chain was there before (pre-release review, 2026-12-26: 128 ms a
    /// round too little for the cut run, 128 too much for the second visit).
    #[test]
    fn a_timed_end_pays_the_way_there_once_a_visit() {
        let [_, _, mut abroad] = the_12b_of_1226(None, Some(26.0));
        abroad.split_tokens_per_round_far_head_far_tail = None;
        abroad.latency_ms = 142;
        // Four layers' steps, whose own floor keeps most of the trip in them.
        abroad.observed_latency_ms_per_layer = Some(40.0);
        abroad.observed_latency_timed_on = Some(crate::daemon::state::TimedOn::DecodeSteps {
            samples: 9,
            layers: 4,
        });
        let a_round = |range, ahead| {
            let cost = super::vertex_cost_as(
                &abroad,
                range,
                &NodeId([1; 32]),
                48,
                None,
                super::ChainRole::DrivenFromHere,
                ahead,
            );
            (cost.compute_ms + cost.network_ms) / abroad.forward_passes()
        };
        let whole = a_round((44, 48), 0);
        assert!((whole - 168.0).abs() < 0.1, "{whole} for 26 + 142");
        assert_eq!(super::second_visit_ms(&abroad, (44, 48), 0, 48), 0.0);
        let (visit, layer) = abroad.visit_and_layer_ms((44, 48), 0).expect("a visit");
        assert!(
            visit < 142.0,
            "the case: {visit} of the trip is the visit's"
        );
        // Four more layers before the same end: what they add, and no more.
        let cut = a_round((40, 44), 0) + a_round((44, 48), 4);
        assert!(
            (cut - whole - 4.0 * layer).abs() < 0.5,
            "{cut} cut, {whole} whole, {layer} a layer"
        );
    }

    /// A flow-only model's plan is held to every segment running all on its
    /// card counting what the same machine's run loaded BEFORE it, back to
    /// back (`layers_ahead_in_run`): two 20-layer segments of one machine
    /// whose card takes 30 load as one 40-layer run, 10 of it on the
    /// processor (pre-release review 2026-12-17: each was asked from nothing
    /// and both read as all on the card). The control: the same two segments
    /// with another machine between them each begin afresh, as the loader
    /// loads them.
    #[test]
    fn a_second_segment_of_one_machines_run_is_asked_with_the_first_on_its_card() {
        let seg = |byte: u8, range: (u32, u32)| PipelineSegment {
            node_id: NodeId([byte; 32]),
            shard_id: ShardId {
                model_id: ModelId("m".into()),
                index: 0,
            },
            layer_range: range,
            fresh_slice: false,
        };
        let on_a_card = |byte: u8, card: u32| {
            let mut c = cand(byte, vec![(0, 64)], 50, 0.0, true, true, 40.0);
            c.has_gpu = true;
            c.card_layers = Some(card);
            c.guesses_only_in_a_flow = true;
            c
        };
        let candidates = vec![on_a_card(2, 30), on_a_card(3, 64)];
        let local = NodeId([1u8; 32]);
        assert!(
            flow_yield_holds_for(&candidates, &[seg(2, (0, 20)), seg(3, (20, 64))], &local),
            "fixture: one 20-layer segment fits a 30-layer card"
        );
        assert!(
            !flow_yield_holds_for(
                &candidates,
                &[seg(2, (0, 20)), seg(2, (20, 40)), seg(3, (40, 64))],
                &local
            ),
            "back to back, the second segment has 10 card layers left for 20"
        );
        assert!(
            flow_yield_holds_for(
                &candidates,
                &[seg(2, (0, 20)), seg(3, (20, 40)), seg(2, (40, 60))],
                &local
            ),
            "control: a peer's run after another machine's segment begins afresh"
        );
        // This node's does not: one worker holds both its runs, and the
        // second finds the card the first left.
        assert!(
            !ends_here_together()
                || !flow_yield_holds_for(
                    &candidates,
                    &[seg(2, (0, 20)), seg(3, (20, 40)), seg(2, (40, 60))],
                    &NodeId([2u8; 32])
                ),
            "this node's second run has 10 card layers left for 20"
        );
    }

    /// Two unmeasured peers, each 400 ms from here and 40 ms from each other,
    /// holding the halves of a 32-layer model (FUTURE_WORK #3 (a)).
    fn two_close_peers_far_from_here() -> (NodeId, Vec<NodeCandidate>) {
        let mut a = cand(2, vec![(0, 16)], 400, 0.0, true, false, 0.0);
        let mut b = cand(3, vec![(16, 32)], 400, 0.0, false, true, 0.0);
        on_the_line(&mut a, 0.0);
        on_the_line(&mut b, 40.0);
        (NodeId([1; 32]), vec![a, b])
    }

    fn halves(a: u8, b: u8) -> Vec<PipelineSegment> {
        let seg = |byte: u8, range: (u32, u32)| PipelineSegment {
            node_id: NodeId([byte; 32]),
            shard_id: ShardId {
                model_id: ModelId("m".into()),
                index: 0,
            },
            layer_range: range,
            fresh_slice: false,
        };
        vec![seg(a, (0, 16)), seg(b, (16, 32))]
    }

    /// FUTURE_WORK #617 (a): the six candidates of the 27B's plan of
    /// 2026-12-16 21:18:35Z (node.log request `364a93f8`, rung `Everyone`, four
    /// minutes after a restart — nothing resident anywhere, `held_ranges=[]` on
    /// every line; `~/swarmllm-gate/n1216b/restart616/out/plan_1.txt`), as the
    /// DIAG lines give them. Bytes: 1 here, 2 AU, 3 CH, 4 TH, 5 IT, 6 US.
    fn the_27b_of_617() -> (NodeId, Vec<NodeCandidate>) {
        let rate = |whole_model_cold_ms: f32| whole_model_cold_ms / 64.0;
        let mut here = cand(1, vec![(0, 21), (63, 64)], 0, 1.0, true, true, 56.0);
        here.has_gpu = true;
        here.card_layers = Some(14);
        here.processor_tokens_per_sec = 6.520_515;
        here.max_hostable_layers = Some(23);
        here.fresh_run_layers = Some(59);
        here.cold_load_ms_per_layer = rate(19_558.379);
        let mut au = cand(2, vec![(21, 24), (30, 64)], 136, 0.0, false, true, 45.0);
        au.has_gpu = true;
        au.card_layers = Some(31);
        au.processor_tokens_per_sec = 7.695_895;
        au.max_hostable_layers = Some(64);
        au.max_hostable_layers_at_ceiling = Some(64);
        au.cold_load_ms_per_layer = rate(8_788.275);
        au.region_score = 0.2;
        let mut ch = cand(
            3,
            vec![(0, 30), (35, 37), (39, 41), (63, 64)],
            249,
            0.0,
            true,
            true,
            5.351_162,
        );
        ch.max_hostable_layers = Some(44);
        ch.max_hostable_layers_at_ceiling = Some(64);
        ch.cold_load_ms_per_layer = rate(550_656.06);
        ch.region_score = 0.2;
        let mut th = cand(
            4,
            vec![(24, 35), (43, 47), (61, 62)],
            2,
            0.0,
            false,
            false,
            4.362_027,
        );
        th.max_hostable_layers = Some(12);
        th.max_hostable_layers_at_ceiling = Some(14);
        th.cold_load_ms_per_layer = rate(28_785.256);
        let mut it = cand(5, vec![(0, 24), (47, 49)], 355, 0.0, true, false, 19.244_05);
        it.max_hostable_layers = Some(26);
        it.max_hostable_layers_at_ceiling = Some(35);
        it.cold_load_ms_per_layer = rate(141_505.84);
        it.region_score = 0.2;
        let mut us = cand(
            6,
            vec![(35, 39), (41, 43), (45, 63)],
            207,
            0.0,
            false,
            false,
            3.887_998,
        );
        us.max_hostable_layers = Some(0);
        us.max_hostable_layers_at_ceiling = Some(0);
        us.cold_load_ms_per_layer = rate(140_644.89);
        us.region_score = 0.2;
        let mut cands = vec![here, au, ch, th, it, us];
        for c in cands.iter_mut() {
            c.layer_work = 1.899_573;
            c.reply_tokens_at_most = Some(160);
            // The DIAG's `forward_passes=88.0`: a measured reply length under
            // the request's 160.
            c.reply_tokens_expected = Some(88);
            c.split_tokens_per_round = Some(3.093_487);
            c.split_tokens_per_round_far_tail = Some(1.305_638);
            c.split_tokens_per_round_far_head = Some(1.144_492);
        }
        (NodeId([1; 32]), cands)
    }

    /// FUTURE_WORK #617 (a): with nothing loaded here, the one complete chain
    /// the search could build for the 27B was a processor in Switzerland
    /// leading [0,30) — all 30 layers to load first — into Australia, and it
    /// was taken for want of another (no token in 15 minutes). With this
    /// node's range on disk cutting a peer's, a chain starting on this node's
    /// card is a route, and the price chooses it. The fixture is the log's:
    /// each candidate's whole-model price as its DIAG line gave it.
    #[test]
    fn a_27b_is_not_handed_to_a_processor_that_must_load_30_layers_for_want_of_a_route() {
        let (local, mut cands) = the_27b_of_617();
        for (byte, logged) in [
            (1u8, 63_687.348f32),
            (2, 36_477.54),
            (3, 617_641.94),
            (4, 110_657.38),
            (5, 160_418.25),
            (6, 232_703.72),
        ] {
            let c = cands
                .iter()
                .find(|c| c.node_id == NodeId([byte; 32]))
                .unwrap();
            let priced = vertex_cost(c, (0, 64), &local, 64, Some(27)).total();
            assert!(
                (priced - logged).abs() / logged < 0.005,
                "fixture: candidate {byte} priced {priced:.0}, the log {logged:.0}"
            );
        }
        on_the_line(&mut cands[2], 0.0); // CH
        on_the_line(&mut cands[1], 280.0); // AU
        let seg = |byte: u8, range: (u32, u32)| PipelineSegment {
            node_id: NodeId([byte; 32]),
            shard_id: ShardId {
                model_id: ModelId("m".into()),
                index: 0,
            },
            layer_range: range,
            fresh_slice: false,
        };
        let ch_led = vec![seg(3, (0, 30)), seg(2, (30, 64))];
        let chosen = route_shortest_path(
            64,
            &cands,
            &local,
            false,
            false,
            CapacityBound::Everyone,
            Some(27),
        )
        .expect("routable");
        let price = |plan: &[PipelineSegment]| chain_cost_ms(plan, &cands, &local, 64, Some(27));
        let shape: Vec<(u8, (u32, u32))> = chosen
            .iter()
            .map(|s| (s.node_id.0[0], s.layer_range))
            .collect();
        assert_eq!(
            chosen[0].node_id, local,
            "the chain starts on this node's card: {shape:?} at {:.0} ms, the processor-led chain {:.0} ms",
            price(&chosen),
            price(&ch_led)
        );
        assert!(
            price(&chosen) * 2.0 < price(&ch_led),
            "{shape:?} at {:.0} ms against the processor-led chain's {:.0} ms",
            price(&chosen),
            price(&ch_led)
        );
    }

    #[test]
    fn a_chain_its_head_leads_is_priced_by_the_hops_between_its_peers() {
        let (local, cands) = two_close_peers_far_from_here();
        let chain = halves(2, 3);
        assert!(chain_is_led_by_its_head(&chain, &cands, &local));
        let led = chain_cost_terms(&chain, &cands, &local, 32, None);
        // The head is handed the request once (one 400 ms round trip, as a
        // whole-model hand-off is), and each of 64 passes crosses A → B and
        // B → A at half their 40 ms round trip.
        assert_eq!(led.network_ms, 400.0 + 64.0 * (20.0 + 20.0));
        // Compute is the same work wherever it is driven from.
        assert_eq!(led.compute_ms, UNKNOWN_COMPUTE_MS * 32.0 * 64.0);

        // Driven from here, each half was a round trip from here per pass —
        // what this morning's chains were priced at, 4-10x their time.
        let driven = 64.0 * 2.0 * 400.0;
        let priced_as_before = |cands: &[NodeCandidate]| {
            assert!(!chain_is_led_by_its_head(&chain, cands, &local));
            assert_eq!(
                chain_cost_terms(&chain, cands, &local, 32, None).network_ms,
                driven
            );
        };
        // A request the hand-off would not take (privacy, a scope, a
        // continuation...) is driven from here, and priced so.
        let mut not_led = cands.clone();
        not_led[0].ring.request_may_be_led = false;
        priced_as_before(&not_led);
        // No distance between two peers without both coordinates.
        let mut no_coord = cands.clone();
        no_coord[1].ring.coord = None;
        priced_as_before(&no_coord);
        // A peer that answers whoever leads instead of forwarding.
        let mut no_chain = cands.clone();
        no_chain[1].ring.chains_forwards = false;
        priced_as_before(&no_chain);
        // A head that cannot be handed a split.
        let mut cannot_lead = cands.clone();
        cannot_lead[0].ring.leads_splits = false;
        priced_as_before(&cannot_lead);
        // A chain with a part here is driven from here.
        let mut with_local = cands;
        with_local[1].node_id = local.clone();
        let mut ours = chain.clone();
        ours[1].node_id = local.clone();
        assert!(!chain_is_led_by_its_head(&ours, &with_local, &local));
    }

    /// A chain its head leads is priced at one pass a token until such
    /// chains of the model were TIMED here, then at the passes that yield
    /// leaves (#492): its hops and compute both, never a chain driven from
    /// here, and the price of one pass its decode is timed against stays the
    /// uncredited one.
    #[test]
    fn a_led_chain_is_credited_only_the_yield_such_chains_were_measured_at() {
        let (local, cands) = two_close_peers_far_from_here();
        let chain = halves(2, 3);
        let with_yield = |cands: &[NodeCandidate], per_pass: Option<f32>| {
            cands
                .iter()
                .cloned()
                .map(|mut c| {
                    c.split_tokens_per_round_led = per_pass;
                    c
                })
                .collect::<Vec<_>>()
        };
        let unmeasured = chain_cost_terms(&chain, &cands, &local, 32, None);
        assert_eq!(unmeasured.network_ms, 400.0 + 64.0 * 40.0);
        assert_eq!(unmeasured.compute_ms, UNKNOWN_COMPUTE_MS * 32.0 * 64.0);
        assert_eq!(chain_tokens_per_round(&chain, &cands, &local, 32), None);

        let measured = with_yield(&cands, Some(4.0));
        let credited = chain_cost_terms(&chain, &measured, &local, 32, None);
        // The hand-off is paid once either way; every pass is a quarter.
        assert_eq!(credited.network_ms, 400.0 + 16.0 * 40.0);
        assert_eq!(credited.compute_ms, UNKNOWN_COMPUTE_MS * 32.0 * 16.0);
        assert_eq!(
            chain_tokens_per_round(&chain, &measured, &local, 32),
            Some(4.0)
        );
        // A pass is priced the same whatever was credited: the hops there and
        // back and both halves' compute, not the hand-off.
        let pass = 40.0 + UNKNOWN_COMPUTE_MS * 32.0;
        assert_eq!(led_pass_ms(&chain, &cands, &local, 32), Some(pass));
        assert_eq!(led_pass_ms(&chain, &measured, &local, 32), Some(pass));

        // A yield of one or less credits nothing.
        for none in [Some(1.0), Some(0.5)] {
            let flat = with_yield(&cands, none);
            assert_eq!(
                chain_cost_terms(&chain, &flat, &local, 32, None).total(),
                unmeasured.total()
            );
        }
        // A chain driven from here is neither credited nor timed as led.
        let mut driven = measured.clone();
        driven[0].ring.request_may_be_led = false;
        assert_eq!(
            chain_cost_terms(&chain, &driven, &local, 32, None).network_ms,
            64.0 * 2.0 * 400.0
        );
        assert_eq!(led_pass_ms(&chain, &driven, &local, 32), None);
        assert_eq!(chain_tokens_per_round(&chain, &driven, &local, 32), None);
    }

    /// The route the credit changes: a whole copy handed off beats the led
    /// halves at one pass a token, and loses to them once such chains were
    /// timed at four tokens a pass (#492).
    #[test]
    fn a_led_chain_wins_over_a_whole_copy_only_once_its_yield_was_measured() {
        let (local, mut cands) = two_close_peers_far_from_here();
        // 15 ms a layer whole: 30,720 over 64 passes, plus its hand-off. The
        // led halves: 51,200 + 400 + 2,560 unmeasured, 12,800 + 400 + 640 at
        // four a pass.
        let mut whole = cand(4, vec![(0, 32)], 400, 0.0, true, true, 0.0);
        whole.observed_delegated_ms_per_layer = Some(15.0);
        cands.push(whole);
        let route = |cands: &[NodeCandidate]| {
            route_shortest_path(
                32,
                cands,
                &local,
                false,
                false,
                CapacityBound::Everyone,
                None,
            )
            .unwrap()
            .into_iter()
            .map(|s| (s.node_id.0[0], s.layer_range))
            .collect::<Vec<_>>()
        };
        assert_eq!(route(&cands), vec![(4, (0, 32))]);
        for c in &mut cands {
            c.split_tokens_per_round_led = Some(4.0);
        }
        assert_eq!(route(&cands), vec![(2, (0, 16)), (3, (16, 32))]);
    }

    #[test]
    fn a_far_requester_takes_the_chain_its_peers_lead_over_a_slower_whole_copy() {
        let (local, mut cands) = two_close_peers_far_from_here();
        // A third peer holds the whole model and runs it at 40 ms a layer:
        // 81,920 ms over 64 passes. The halves cost 25 ms a layer, 51,200, plus
        // their hops: 2,960 led by A, 51,200 driven from here.
        let mut whole = cand(4, vec![(0, 32)], 400, 0.0, true, true, 0.0);
        whole.observed_delegated_ms_per_layer = Some(40.0);
        cands.push(whole);
        let route = |cands: &[NodeCandidate]| {
            route_shortest_path(
                32,
                cands,
                &local,
                false,
                false,
                CapacityBound::Everyone,
                None,
            )
            .unwrap()
            .into_iter()
            .map(|s| (s.node_id.0[0], s.layer_range))
            .collect::<Vec<_>>()
        };
        assert_eq!(route(&cands), vec![(2, (0, 16)), (3, (16, 32))]);
        // The price it was chosen at is the price every gate reads.
        assert_eq!(
            chain_cost_ms(&halves(2, 3), &cands, &local, 32, None),
            UNKNOWN_COMPUTE_MS * 32.0 * 64.0 + 400.0 + 64.0 * 40.0
        );

        // Not a request the hand-off takes: driven from here, the halves cost
        // more than the whole copy.
        for c in &mut cands {
            c.ring.request_may_be_led = false;
        }
        assert_eq!(route(&cands), vec![(4, (0, 32))]);
    }

    /// FUTURE_WORK #3 (j4): the split a whole-model plan passed over is the
    /// cheapest route of two or more segments on two or more machines, never
    /// the whole model's vertex nor one machine's ranges back to back — and
    /// where every holder holds the whole model and none may be cut, there is
    /// none to log.
    #[test]
    fn the_split_a_whole_model_plan_passed_over_is_the_cheapest_of_two_or_more_segments() {
        let local = NodeId([1; 32]);
        let whole = cand(2, vec![(0, 32)], 20, 0.0, true, true, 40.0);
        let head = cand(3, vec![(0, 16)], 20, 0.0, true, false, 30.0);
        let tail = cand(4, vec![(16, 32)], 20, 0.0, false, true, 30.0);
        let slow_whole = cand(5, vec![(0, 32)], 20, 0.0, true, true, 10.0);
        let search = |split_only: bool, cands: &[NodeCandidate]| {
            let f = if split_only {
                cheapest_split
            } else {
                route_shortest_path
            };
            f(
                32,
                cands,
                &local,
                false,
                false,
                CapacityBound::Everyone,
                Some(16),
            )
            .map(|segs| {
                segs.iter()
                    .map(|s| (s.node_id.0[0], s.layer_range))
                    .collect::<Vec<_>>()
            })
        };
        let split_on_offer = [whole.clone(), head, tail];
        assert_eq!(search(false, &split_on_offer).unwrap(), vec![(2, (0, 32))]);
        assert_eq!(
            search(true, &split_on_offer).unwrap(),
            vec![(3, (0, 16)), (4, (16, 32))]
        );
        assert!(search(true, &[whole, slow_whole]).is_err());
        // A machine holding the model as two ranges back to back is ONE run
        // there, never a split — the real link's runner-up read so.
        let two_ranges = cand(6, vec![(0, 16), (16, 32)], 20, 0.0, true, true, 40.0);
        assert!(search(true, std::slice::from_ref(&two_ranges)).is_err());
        let slower_tail = cand(7, vec![(16, 32)], 20, 0.0, false, true, 10.0);
        assert_eq!(
            search(true, &[two_ranges, slower_tail]).unwrap(),
            vec![(6, (0, 16)), (7, (16, 32))]
        );
    }

    /// A chain that is this node from layer 0 to the last is its whole run,
    /// priced by its whole-model vertex — never as pieces, each of which is
    /// charged a split's rounds (the yield a round dividing its passes). The
    /// real link's "Start and finish" request (2026-11-14) planned the 14B as
    /// [0..24) + [24..48) here at 0.78 of the same run's whole price, ran it
    /// here whole, and never weighed the route through the peer honestly.
    /// Here the pieces undercut the route through the peer, which undercuts
    /// the run whole; the route through the peer is the plan.
    /// **Both tails failing reports the pass that was not failing only for
    /// its own restriction** (#483 (b) E). The "here" pass of a model whose
    /// last layers this node does not hold has no tail by construction; its
    /// "no valid sink vertex" stood in the log where the far pass had the
    /// reason. The control: where the here pass failed some other way, its
    /// answer stands.
    #[test]
    fn a_tail_restriction_never_hides_the_other_passes_answer() {
        let local = NodeId([1; 32]);
        let mut peer = cand(2, vec![(0, 32)], 100, 0.0, true, true, 40.0);
        peer.split_tokens_per_round = Some(2.0);
        peer.split_tokens_per_round_far_tail = Some(3.0);
        peer.split_tokens_per_round_far_head = peer.split_tokens_per_round;
        peer.split_tokens_per_round_far_head_far_tail = peer.split_tokens_per_round_far_tail;
        let cands = [peer];
        let far_answer = || SwarmError::PipelineError("parallax: no route under the cap".into());
        let routed = route_each_tail(32, &cands, &local, None, |_, ends| match ends.tail {
            Some(SplitTail::Here) => Err(SwarmError::PipelineError(NO_SINK.into())),
            _ => Err(far_answer()),
        });
        assert_eq!(
            routed.unwrap_err().to_string(),
            far_answer().to_string(),
            "the far pass's answer"
        );
        let here_answer = || SwarmError::PipelineError("parallax: no valid source vertex".into());
        let routed = route_each_tail(32, &cands, &local, None, |_, ends| match ends.tail {
            Some(SplitTail::Here) => Err(here_answer()),
            _ => Err(far_answer()),
        });
        assert_eq!(routed.unwrap_err().to_string(), here_answer().to_string());
    }

    #[test]
    fn one_machines_whole_run_is_never_priced_as_pieces_of_a_split() {
        let local = NodeId([1; 32]);
        let mut me = cand(1, vec![(0, 32)], 0, 0.0, true, true, 10.0);
        let mut peer = cand(2, vec![(0, 32)], 100, 0.0, true, true, 40.0);
        for c in [&mut me, &mut peer] {
            c.split_tokens_per_round = Some(2.0);
            c.split_tokens_per_round_far_tail = Some(2.0);
            c.split_tokens_per_round_far_head = c.split_tokens_per_round;
            c.split_tokens_per_round_far_head_far_tail = c.split_tokens_per_round_far_tail;
        }
        let cands = [me, peer];
        let ids = |segs: &[PipelineSegment]| {
            segs.iter()
                .map(|s| (s.node_id.0[0], s.layer_range))
                .collect::<Vec<_>>()
        };
        let seg = |byte: u8, range: (u32, u32)| PipelineSegment {
            node_id: NodeId([byte; 32]),
            shard_id: ShardId {
                model_id: ModelId("m".into()),
                index: 0,
            },
            layer_range: range,
            fresh_slice: false,
        };
        let price = |plan: &[PipelineSegment]| chain_cost_ms(plan, &cands, &local, 32, None);
        let whole = [seg(1, (0, 32))];
        let pieces = [seg(1, (0, 1)), seg(1, (1, 32))];
        let through_the_peer = [seg(1, (0, 1)), seg(2, (1, 31)), seg(1, (31, 32))];
        // The trap the search fell into, priced as it was.
        assert!(price(&pieces) < price(&through_the_peer));
        assert!(price(&through_the_peer) < price(&whole));

        // "Start and finish on this computer": the ends here, the middle
        // wherever it is cheapest.
        let plan = route_shortest_path(
            32,
            &cands,
            &local,
            true,
            true,
            CapacityBound::Everyone,
            None,
        )
        .expect("routable");
        assert_eq!(ids(&plan), ids(&through_the_peer));

        // With the peer far slower, the plan is this node's run as ONE
        // segment — its whole-model vertex — never its pieces.
        let mut slow = cands.clone();
        slow[1].est_tokens_per_sec = 1.0;
        for encrypted in [false, true] {
            let plan = route_shortest_path(
                32,
                &slow,
                &local,
                encrypted,
                true,
                CapacityBound::Everyone,
                None,
            )
            .expect("routable");
            assert_eq!(ids(&plan), vec![(1, (0, 32))], "encrypted={encrypted}");
        }
    }

    /// FUTURE_WORK #3 (j5): a split is searched once per TAIL where the two
    /// are priced apart, and the plan kept is the cheaper — with the far
    /// tail's yield (the flow) above the near one's, the split ends on the
    /// peer; turned round, it ends here. A plan is priced by its own tail.
    /// Both computers hold the whole model with room for half, so either
    /// orientation can be planned.
    #[test]
    fn a_split_is_planned_and_priced_for_the_tail_it_ends_on() {
        let local = NodeId([1; 32]);
        let peer = NodeId([2; 32]);
        let with = |here: f32, far: f32| {
            let mut me = cand(1, vec![(0, 32)], 0, 0.0, true, true, 30.0);
            me.max_hostable_layers = Some(16);
            let mut p = cand(2, vec![(0, 32)], 60, 0.0, true, true, 30.0);
            p.max_hostable_layers = Some(16);
            for c in [&mut me, &mut p] {
                c.split_tokens_per_round = Some(here);
                c.split_tokens_per_round_far_tail = Some(far);
                c.split_tokens_per_round_far_head = c.split_tokens_per_round;
                c.split_tokens_per_round_far_head_far_tail = c.split_tokens_per_round_far_tail;
            }
            vec![me, p]
        };
        let plan = |cands: &[NodeCandidate]| {
            route_shortest_path(
                32,
                cands,
                &local,
                false,
                false,
                CapacityBound::Everyone,
                None,
            )
            .expect("routable")
        };
        let tail = |segs: &[PipelineSegment]| segs.last().map(|s| s.node_id.clone());

        let flows = with(1.0, 8.0);
        let segs = plan(&flows);
        assert!(segs.len() >= 2, "{segs:?}");
        assert_eq!(
            tail(&segs),
            Some(peer.clone()),
            "the far tail flows: {segs:?}"
        );

        let streams = with(8.0, 1.0);
        let segs = plan(&streams);
        assert!(segs.len() >= 2, "{segs:?}");
        assert_eq!(
            tail(&segs),
            Some(local.clone()),
            "the near tail yields more: {segs:?}"
        );

        // The price of a plan reads its own tail's figure.
        let ends_far = plan(&flows);
        let price = |cands: &[NodeCandidate]| chain_cost_ms(&ends_far, cands, &local, 32, None);
        assert!(
            price(&flows) < price(&with(1.0, 1.0)),
            "a far-tailed plan is priced at the far tail's yield"
        );
        assert_eq!(
            price(&with(1.0, 8.0)),
            price(&with(4.0, 8.0)),
            "and never at the near one's"
        );
        assert_eq!(
            chain_tokens_per_round(&ends_far, &flows, &local, 32),
            Some(8.0),
            "the completion line reports the figure the plan was priced at"
        );
    }

    /// FUTURE_WORK #573, the live shape: two splits end on the same far
    /// computer, one starting on this node's slower card — where the block
    /// drafter guesses beside its first layers — the other on a faster peer,
    /// where nothing here can. Measured (Qwen3.8-27B, 2026-12-10): the split
    /// starting here yielded 2.5-2.8 tokens a round, the one starting on the
    /// peer one a pass; their figures pooled, both were priced at the mix.
    /// Priced apart, the split starting here is chosen and each plan is
    /// priced, and reported, at its own head's figure. THE CONTROL: the same
    /// machines with one figure for both heads choose the peer's faster card.
    #[test]
    fn a_split_is_priced_by_the_guessers_its_first_layers_reach() {
        let local = NodeId([1; 32]);
        let peer_first = NodeId([2; 32]);
        let with = |here: f32, far_head: f32| {
            let mut me = cand(1, vec![(0, 32)], 0, 0.0, true, false, 4.0);
            let mut first = cand(2, vec![(0, 32)], 50, 0.0, true, false, 60.0);
            let mut last = cand(3, vec![(32, 64)], 50, 0.0, false, true, 60.0);
            for c in [&mut me, &mut first, &mut last] {
                c.split_tokens_per_round = Some(here);
                c.split_tokens_per_round_far_tail = Some(here);
                c.split_tokens_per_round_far_head = Some(far_head);
                c.split_tokens_per_round_far_head_far_tail = Some(far_head);
            }
            vec![me, first, last]
        };
        let plan = |cands: &[NodeCandidate]| {
            route_shortest_path(
                64,
                cands,
                &local,
                false,
                false,
                CapacityBound::Everyone,
                None,
            )
            .expect("routable")
        };
        let head = |segs: &[PipelineSegment]| segs.first().map(|s| s.node_id.clone());

        // THE CONTROL: one figure for both heads — the faster card first.
        let pooled = with(1.4, 1.4);
        assert_eq!(
            head(&plan(&pooled)),
            Some(peer_first.clone()),
            "{:?}",
            plan(&pooled)
        );

        // Apart: the split starting here guesses, the other does not.
        let apart = with(2.7, 1.0);
        let chosen = plan(&apart);
        assert_eq!(head(&chosen), Some(local.clone()), "{chosen:?}");

        // Each plan is priced, and reported, at its own head's figure.
        let peer_led = plan(&pooled);
        assert_eq!(
            chain_tokens_per_round(&peer_led, &apart, &local, 64),
            None,
            "a split starting on the peer is priced at one round a token"
        );
        assert_eq!(
            chain_tokens_per_round(&chosen, &apart, &local, 64),
            Some(2.7)
        );
        let price = |segs: &[PipelineSegment], cands: &[NodeCandidate]| {
            chain_cost_ms(segs, cands, &local, 64, None)
        };
        assert_eq!(
            price(&peer_led, &apart),
            price(&peer_led, &with(2.7, 1.0)),
            "never at the figure of a split starting here"
        );
        assert!(price(&peer_led, &apart) > price(&peer_led, &with(1.0, 2.7)));
        assert!(price(&chosen, &apart) < price(&chosen, &with(1.0, 1.0)));
    }

    /// FUTURE_WORK #573 (2), the live shape (Qwen3.8-27B, 2026-12-10): this
    /// node holds layers 0-21 on its card and the last layer; a peer holds 0-63
    /// loaded and serves slices of it. With partial ranges off the peer offered
    /// only its whole range, so the split starting here — 5.2 tok/s against
    /// 2.8 — was no route. Entered where this node's range ends, it is one, and
    /// the guessing it reaches prices it first. #617 (a): the same where this
    /// node has loaded nothing and holds the range on DISK — 4 min after a
    /// restart the cut was missing and a 27B was handed to a processor that
    /// had to load 30 layers — and there its load's price decides, both ways.
    /// Never a whole model's range: a peer holding all 64 is not entered
    /// part-way.
    #[test]
    fn a_peers_range_is_entered_where_a_range_this_node_holds_ends() {
        let local = NodeId([1; 32]);
        let with = |loaded_here: bool, peer_hi: u32, here_load_ms_per_layer: f32| {
            let mut me = cand(1, vec![(0, 21), (63, 64)], 0, 0.0, true, true, 30.0);
            me.max_hostable_layers = Some(22);
            me.max_hostable_layers_at_face_value = Some(22);
            if loaded_here {
                me.held_ranges = vec![held((0, 21), 0), held((63, 64), 0)];
            }
            me.cold_load_ms_per_layer = here_load_ms_per_layer;
            let mut peer = cand(2, vec![(0, peer_hi)], 150, 0.0, true, peer_hi == 64, 45.0);
            peer.held_ranges = vec![crate::inference::process_pool::HeldRange {
                range: (0, peer_hi),
                releasable_layers: 0,
                serves_slices: true,
                card_layers: None,
            }];
            for c in [&mut me, &mut peer] {
                c.split_tokens_per_round = Some(2.7);
                c.split_tokens_per_round_far_tail = Some(2.7);
                c.split_tokens_per_round_far_head = Some(1.0);
                c.split_tokens_per_round_far_head_far_tail = Some(1.0);
            }
            vec![me, peer]
        };
        let shape = |cands: &[NodeCandidate]| -> Vec<(u8, (u32, u32))> {
            route_shortest_path(
                64,
                cands,
                &local,
                false,
                false,
                CapacityBound::Everyone,
                Some(85),
            )
            .expect("routable")
            .iter()
            .map(|s| (s.node_id.0[0], s.layer_range))
            .collect()
        };
        let starts_here = vec![(1, (0, 21)), (2, (21, 63)), (1, (63, 64))];
        let peer_first = vec![(2, (0, 63)), (1, (63, 64))];
        // Loaded here: the cut, as since #573 (2).
        assert_eq!(shape(&with(true, 63, 0.0)), starts_here);
        // On disk only, its load cheap: the same cut (#617 (a); red under
        // `SWARMLLM_CUT_AT_HELD_HERE=resident`, the rule before it).
        assert_eq!(shape(&with(false, 63, 10.0)), starts_here);
        // On disk only, its load dearer than the split saves: the peer first,
        // because the price says so — not for want of a route.
        assert_eq!(shape(&with(false, 63, 100_000.0)), peer_first);
        // A whole copy is never entered part-way (#3 (j15)), loaded or not.
        for loaded_here in [true, false] {
            let whole = shape(&with(loaded_here, 64, 10.0));
            assert!(!whole.contains(&(2, (21, 64))), "{whole:?}");
        }
    }

    /// The mirror of the cut above, at the far end (2026-12-20, the field
    /// Qwen3.8-27B): this node holds [0,21) and [62,64) on disk, a peer's card
    /// has [21,63) loaded and keys it exactly, and a processor far away holds
    /// the whole model but has room for only 22 layers of it. This node's
    /// [62,64) offered whole met nobody, so the last layer went to that
    /// processor and every round crossed three long links. Entered where the
    /// peer's range stops, the split ends here, and the peer runs what it has
    /// loaded. The same where the peer has let its worker go and holds the
    /// range on disk only (the A/B's first arm, gotcha #1319's shape). Red
    /// under `SWARMLLM_ENTER_HERE_AT_PEER_END=0`.
    #[test]
    fn a_range_this_node_holds_is_entered_where_a_peers_range_stops() {
        let local = NodeId([1; 32]);
        let plan_with = |peer_loaded: bool| -> Vec<(u8, (u32, u32))> {
            let mut me = cand(1, vec![(0, 21), (62, 64)], 0, 0.0, true, true, 56.0);
            me.max_hostable_layers = Some(23);
            me.max_hostable_layers_at_face_value = Some(23);
            me.fresh_run_layers = Some(37);
            me.cold_load_ms_per_layer = 10.0;
            let mut card = cand(2, vec![(21, 63)], 126, 0.0, false, false, 45.0);
            if peer_loaded {
                card.held_ranges = vec![crate::inference::process_pool::HeldRange {
                    range: (21, 63),
                    releasable_layers: 0,
                    serves_slices: false,
                    card_layers: None,
                }];
            }
            card.cold_load_ms_per_layer = 10.0;
            let mut far = cand(3, vec![(0, 64)], 307, 0.0, false, true, 19.0);
            far.max_hostable_layers = Some(22);
            far.max_hostable_layers_at_face_value = Some(22);
            let mut cands = vec![me, card, far];
            for c in &mut cands {
                c.split_tokens_per_round = Some(2.1);
                c.split_tokens_per_round_far_tail = Some(1.4);
                c.split_tokens_per_round_far_head = Some(1.14);
            }
            route_shortest_path(
                64,
                &cands,
                &local,
                false,
                false,
                CapacityBound::Everyone,
                Some(59),
            )
            .expect("routable")
            .iter()
            .map(|s| (s.node_id.0[0], s.layer_range))
            .collect()
        };
        let ends_here = vec![(1, (0, 21)), (2, (21, 63)), (1, (63, 64))];
        assert_eq!(plan_with(true), ends_here, "past what the peer has loaded");
        assert_eq!(plan_with(false), ends_here, "past what it holds on disk");
    }

    /// FUTURE_WORK #504: a flowing split is re-cut to the leading layers its
    /// flows' balance holds this node to — the same machines, the cap exact —
    /// and only the shape it was measured on: the far node it names, a plan
    /// the far peer can take the layers in. The cap never decides the tail.
    /// This node is the faster per layer, so the sum keeps all it may here.
    #[test]
    fn a_flowing_split_is_cut_where_its_flows_balanced_and_only_there() {
        use crate::daemon::state::flow_balance::FlowCap;
        let local = NodeId([1; 32]);
        let peer = NodeId([2; 32]);
        let at_speed = |cap: Option<FlowCap>, peer_room: u32, here: f32, far: f32, mine: f32| {
            let mut me = cand(1, vec![(0, 32)], 0, 0.0, true, true, mine);
            me.max_hostable_layers = Some(16);
            me.flow_cap = cap;
            let mut p = cand(2, vec![(0, 32)], 60, 0.0, true, true, 30.0);
            p.max_hostable_layers = Some(peer_room);
            for c in [&mut me, &mut p] {
                c.split_tokens_per_round = Some(here);
                c.split_tokens_per_round_far_tail = Some(far);
                c.split_tokens_per_round_far_head = c.split_tokens_per_round;
                c.split_tokens_per_round_far_head_far_tail = c.split_tokens_per_round_far_tail;
            }
            vec![me, p]
        };
        let with = |cap, peer_room, here, far| at_speed(cap, peer_room, here, far, 60.0);
        let plan = |cands: &[NodeCandidate]| {
            route_shortest_path(
                32,
                cands,
                &local,
                false,
                false,
                CapacityBound::Everyone,
                None,
            )
            .expect("routable")
        };
        let shape = |segs: &[PipelineSegment]| {
            segs.iter()
                .map(|s| (s.node_id.0[0], s.layer_range))
                .collect::<Vec<_>>()
        };
        let cap = |layers, far: &NodeId| {
            Some(FlowCap {
                layers,
                far: far.clone(),
            })
        };
        let summed = shape(&plan(&with(None, 20, 1.0, 8.0)));
        assert_eq!(
            summed,
            vec![(1, (0, 16)), (2, (16, 32))],
            "the sum's flowing plan"
        );
        assert_eq!(
            shape(&plan(&with(cap(13, &peer), 20, 1.0, 8.0))),
            vec![(1, (0, 13)), (2, (13, 32))],
            "re-cut to the balance's cap, the same two machines"
        );
        assert_eq!(
            shape(&plan(&with(cap(13, &NodeId([9; 32])), 20, 1.0, 8.0))),
            summed,
            "a cap measured with another far node is not this plan's"
        );
        assert_eq!(
            shape(&plan(&with(cap(13, &peer), 16, 1.0, 8.0))),
            summed,
            "a peer with no room for the layers keeps the sum's plan"
        );
        // A plan whose tail is here is not a flowing one: the cap changes
        // nothing, and decides nothing about the tail.
        let streams = shape(&plan(&with(None, 20, 8.0, 1.0)));
        assert_eq!(streams.last().map(|s| s.0), Some(1), "{streams:?}");
        assert_eq!(shape(&plan(&with(cap(13, &peer), 20, 8.0, 1.0))), streams);
        // Grown back where the far end queued: this node the slower per layer,
        // the sum gives the peer all it has room for, and a cap above that is
        // taken — but only as far as this node has room for (16).
        let slow = |cap, peer_room| at_speed(cap, peer_room, 1.0, 8.0, 15.0);
        let summed = shape(&plan(&slow(None, 20)));
        assert_eq!(
            summed,
            vec![(1, (0, 12)), (2, (12, 32))],
            "the sum's flowing plan"
        );
        assert_eq!(
            shape(&plan(&slow(cap(14, &peer), 20))),
            vec![(1, (0, 14)), (2, (14, 32))],
            "grown to the cap"
        );
        assert_eq!(
            shape(&plan(&slow(cap(18, &peer), 20))),
            vec![(1, (0, 16)), (2, (16, 32))],
            "grown only to the room this node has"
        );
    }

    /// FUTURE_WORK #3 (j3): this node's whole run is priced from what its
    /// whole replies DELIVERED here, its drafter's guesses included — its
    /// prompt as it was before that figure existed, since the guesses are in
    /// it — and a segment here from its own timings, as before. Routed, what
    /// it delivered beats a peer's hand-off its one-pass-a-token prior lost to.
    #[test]
    fn this_nodes_whole_run_is_priced_from_what_it_delivered_and_its_prompt_as_before() {
        let local = NodeId([1; 32]);
        let cost = |c: &NodeCandidate, range| vertex_cost(c, range, &local, 32, Some(1_000));
        let mut here = cand(1, vec![(0, 32)], 0, 0.0, true, true, 4.0);
        for timed in [None, Some(6.0)] {
            here.observed_latency_ms_per_layer = timed;
            here.observed_delegated_ms_per_layer = None;
            let (whole, part) = (cost(&here, (0, 32)), cost(&here, (0, 16)));
            here.observed_delegated_ms_per_layer = Some(2.0);
            let delivered = cost(&here, (0, 32));
            assert_eq!(
                delivered.compute_ms,
                2.0 * 32.0 * here.forward_passes(),
                "{timed:?}"
            );
            assert!(delivered.compute_ms < whole.compute_ms, "{timed:?}");
            assert!(delivered.prefill_ms > 0.0, "{timed:?}");
            assert_eq!(delivered.prefill_ms, whole.prefill_ms, "{timed:?}");
            let part_now = cost(&here, (0, 16));
            assert_eq!(
                (part_now.compute_ms, part_now.prefill_ms),
                (part.compute_ms, part.prefill_ms),
                "{timed:?}"
            );
        }

        let mut peer = cand(2, vec![(0, 32)], 140, 0.0, true, true, 0.0);
        peer.observed_delegated_ms_per_layer = Some(4.0);
        let route = |here: &NodeCandidate| {
            route_shortest_path(
                32,
                &[here.clone(), peer.clone()],
                &local,
                false,
                false,
                CapacityBound::Everyone,
                None,
            )
            .unwrap()
            .into_iter()
            .map(|s| (s.node_id.0[0], s.layer_range))
            .collect::<Vec<_>>()
        };
        here.observed_latency_ms_per_layer = None;
        here.observed_delegated_ms_per_layer = None;
        assert_eq!(route(&here), vec![(2, (0, 32))], "the prior loses");
        here.observed_delegated_ms_per_layer = Some(2.0);
        assert_eq!(route(&here), vec![(1, (0, 32))], "what it delivered wins");
    }

    /// FUTURE_WORK #3 (f): two peers leading their own chain state a fast card's
    /// speed and time themselves at 8x slower — the shape of a warm two-peer
    /// chain priced 2.3 s of compute that took 19.4 s. A chain its head leads
    /// is never timed from here, so their own figure is the only one there is.
    #[test]
    fn a_led_chain_is_priced_by_its_peers_own_timing_where_nothing_was_measured_here() {
        let (local, mut cands) = two_close_peers_far_from_here();
        for c in &mut cands {
            c.est_tokens_per_sec = 56.0;
        }
        // A third peer holds the whole model, measured here at 3 ms a layer:
        // 6,144 ms over 64 passes.
        let mut whole = cand(4, vec![(0, 32)], 400, 0.0, true, true, 0.0);
        whole.observed_delegated_ms_per_layer = Some(3.0);
        cands.push(whole);
        let route = |cands: &[NodeCandidate]| {
            route_shortest_path(
                32,
                cands,
                &local,
                false,
                false,
                CapacityBound::Everyone,
                None,
            )
            .unwrap()
            .into_iter()
            .map(|s| (s.node_id.0[0], s.layer_range))
            .collect::<Vec<_>>()
        };
        // At their stated speed (1000 / 56 / 32 ms a layer) the led halves cost
        // 1,143 ms of compute and 2,960 of hops: cheaper than the whole copy.
        let stated = 1000.0 / 56.0 / BASELINE_LAYER_COUNT * 32.0 * 64.0;
        assert!(
            (chain_cost_ms(&halves(2, 3), &cands, &local, 32, None) - (stated + 2_960.0)).abs()
                < 0.5
        );
        assert_eq!(route(&cands), vec![(2, (0, 16)), (3, (16, 32))]);

        // Their own timing, 8x their stated speed, prices them as they run.
        for c in &mut cands[..2] {
            c.stated_ms_per_layer = Some(1000.0 / 56.0 / BASELINE_LAYER_COUNT * 8.0);
        }
        let timed = chain_cost_ms(&halves(2, 3), &cands, &local, 32, None);
        assert!((timed - (8.0 * stated + 2_960.0)).abs() < 0.5, "{timed}");
        assert_eq!(route(&cands), vec![(4, (0, 32))]);

        // A figure FASTER than the stated speed is no discount.
        for c in &mut cands[..2] {
            c.stated_ms_per_layer = Some(0.01);
        }
        assert_eq!(route(&cands), vec![(2, (0, 16)), (3, (16, 32))]);
        assert!(
            (chain_cost_ms(&halves(2, 3), &cands, &local, 32, None) - (stated + 2_960.0)).abs()
                < 0.5
        );

        // And a figure THIS node measured outranks the peer's own.
        for c in &mut cands[..2] {
            c.stated_ms_per_layer = Some(1000.0);
            c.observed_delegated_ms_per_layer = Some(0.5);
        }
        assert_eq!(route(&cands), vec![(2, (0, 16)), (3, (16, 32))]);
    }

    #[test]
    fn a_chain_the_led_pass_cannot_price_is_still_routed_driven_from_here() {
        // The head may lead, but the peer after it published no coordinate:
        // the chain cannot be priced by its hops, and must still be a route —
        // at the price it always had.
        let (local, mut cands) = two_close_peers_far_from_here();
        cands[1].ring.coord = None;
        let segs = route_shortest_path(
            32,
            &cands,
            &local,
            false,
            false,
            CapacityBound::Everyone,
            None,
        )
        .unwrap();
        let shape = |s: &[PipelineSegment]| {
            s.iter()
                .map(|s| (s.node_id.0[0], s.layer_range))
                .collect::<Vec<_>>()
        };
        assert_eq!(shape(&segs), shape(&halves(2, 3)));
        // Two peers driven from here, each a round trip a pass.
        assert_eq!(
            chain_cost_terms(&segs, &cands, &local, 32, None).network_ms,
            64.0 * 2.0 * 400.0
        );
    }

    /// **#3 (h)**: `latency_ms` is a ROUND trip (`PeerInfo::round_trip_ms`),
    /// and a pass driven from here crosses it once — so an unmeasured peer is
    /// charged one round trip a pass, the unit its measured figure is charged
    /// in. The 70B's shape on 2026-10-29: [0,16) here, [16,80) on a 3060 in
    /// Australia ~400 ms away, never measured (its checks are many tokens and
    /// record no sample); its checks answered in 1,145 ms at the least, the
    /// round trip inside that once, and were priced 800 ms of network a pass.
    #[test]
    fn an_unmeasured_peer_driven_from_here_is_charged_one_round_trip_a_pass() {
        let local = NodeId([1; 32]);
        let au = cand(3, vec![(16, 80)], 400, 0.0, false, true, 0.0);
        let priced = vertex_cost(&au, (16, 80), &local, 80, None);
        assert_eq!(priced.network_ms, 400.0 * au.forward_passes());

        // The same peer once measured, its visit costing exactly the round
        // trip beside its layers: the network term is the same figure — the
        // prior and the measurement speak one unit.
        let mut measured = au.clone();
        measured.observed_latency_ms_per_layer = Some(4.0);
        measured.observed_fixed_ms_per_visit = Some(400.0);
        assert_eq!(
            vertex_cost(&measured, (16, 80), &local, 80, None).network_ms,
            priced.network_ms
        );
    }

    #[test]
    fn a_led_peer_is_charged_its_own_visit_not_our_round_trip_to_it() {
        // Measured from here, a visit costs 500 ms beside 4 ms a layer — 400 of
        // it our round trip to the peer. Led by another peer, that round trip
        // is replaced by the hop from its predecessor (`led_hop_ms`).
        let local = NodeId([1; 32]);
        let mut b = cand(3, vec![(16, 32)], 400, 0.0, false, true, 0.0);
        b.observed_latency_ms_per_layer = Some(4.0);
        b.observed_fixed_ms_per_visit = Some(500.0);
        let driven = vertex_cost(&b, (16, 32), &local, 32, None);
        let led = vertex_cost_as(&b, (16, 32), &local, 32, None, ChainRole::InLedChain, 0);
        assert_eq!(driven.network_ms, 500.0 * 64.0);
        assert_eq!(led.network_ms, 100.0 * 64.0);
        assert_eq!(led.compute_ms, driven.compute_ms);
    }

    #[test]
    fn per_token_costs_are_charged_for_no_more_passes_than_the_reply_may_take() {
        let local = NodeId([1; 32]);
        let mut mid = cand(2, vec![(0, 32)], 0, 0.0, true, true, 0.0);
        mid.observed_latency_ms_per_layer = Some(4.0);
        mid.observed_fixed_ms_per_visit = Some(100.0);
        mid.cold_load_ms_per_layer = 50.0;
        let priced = |most: Option<u32>| {
            let mut c = mid.clone();
            c.reply_tokens_at_most = most;
            vertex_cost(&c, (8, 24), &local, 32, None)
        };
        for (most, passes) in [
            (None, 64.0),
            (Some(2_048), 64.0),
            (Some(16), 16.0),
            (Some(0), 1.0),
        ] {
            let v = priced(most);
            assert_eq!(
                v.compute_ms,
                4.0 * 16.0 * passes,
                "compute, budget {most:?}"
            );
            assert_eq!(
                v.network_ms,
                100.0 * passes,
                "per-visit network, budget {most:?}"
            );
            assert_eq!(
                v.cold_load_ms,
                50.0 * 16.0,
                "a load is once per request, budget {most:?}"
            );
        }
    }

    /// **A run wider than the one a peer holds is charged every layer it
    /// reads** (FUTURE_WORK #693). A 14B's split, this laptop's `[0..17)` and a
    /// 3060 139 ms away with `[17..48)`, both loaded: handed the whole model
    /// the peer drops its copy and reads all 48 layers, where the 17 it lacks
    /// were charged — so the eighth question of a conversation left the split
    /// (2026-12-22; the run's own figures).
    #[test]
    fn a_split_already_loaded_is_not_left_for_a_wider_copy_priced_by_what_it_lacks() {
        use crate::inference::process_pool::HeldRange;
        let held = |range: (u32, u32)| HeldRange {
            range,
            releasable_layers: range.1 - range.0,
            serves_slices: true,
            card_layers: Some(range.1 - range.0),
        };
        let local = NodeId([1; 32]);
        let mut here = cand(1, vec![(0, 17)], 0, 0.0, true, false, 56.0);
        here.held_ranges = vec![held((0, 17))];
        let mut peer = cand(2, vec![(0, 48)], 139, 0.0, true, true, 45.0);
        peer.held_ranges = vec![held((17, 48))];
        for c in [&mut here, &mut peer] {
            c.has_gpu = true;
            c.layer_work = 1.294_575_6;
            c.cold_load_ms_per_layer = 119.3;
            c.reply_tokens_expected = Some(160);
            c.split_tokens_per_round = Some(2.19);
            c.split_tokens_per_round_far_tail = Some(2.77);
        }
        assert_eq!(peer.layers_it_would_add((0, 48)), 17, "the memory it needs");
        assert!((peer.cold_load_ms((0, 48)) - 48.0 * 119.3).abs() < 0.5);
        assert_eq!(peer.cold_load_ms((17, 48)), 0.0);
        let route = |peer: &NodeCandidate| {
            route_shortest_path(
                48,
                &[here.clone(), peer.clone()],
                &local,
                false,
                true,
                CapacityBound::Everyone,
                Some(36),
            )
            .expect("a route exists")
            .iter()
            .map(|s| s.layer_range)
            .collect::<Vec<_>>()
        };
        assert_eq!(route(&peer), vec![(0, 17), (17, 48)]);
        // Holding it whole, the peer has nothing to read and wins.
        peer.held_ranges = vec![held((0, 48))];
        assert_eq!(route(&peer), vec![(0, 48)], "control: loaded, it is faster");
    }

    /// The decision the bound changes: a slow machine here holding the whole
    /// model, against a peer four times faster that must first read the model
    /// in. A reply of 64 tokens or more repays the load (16,896 ms against
    /// 20,480 here); one allowed 16 tokens does not (13,824 against 5,120), and
    /// was routed to wait for the load while priced for 64 passes it could
    /// never take (FUTURE_WORK #3).
    #[test]
    fn a_short_reply_is_not_sent_to_wait_for_a_faster_peer_to_load() {
        let local = NodeId([1; 32]);
        let route = |most: Option<u32>| {
            let mut here = cand(1, vec![(0, 32)], 0, 0.0, true, true, 0.0);
            here.observed_latency_ms_per_layer = Some(10.0);
            let mut peer = cand(2, vec![(0, 32)], 10, 0.0, true, true, 0.0);
            peer.observed_delegated_ms_per_layer = Some(2.0);
            peer.cold_load_ms_per_layer = 400.0;
            here.reply_tokens_at_most = most;
            peer.reply_tokens_at_most = most;
            route_shortest_path(
                32,
                &[here, peer],
                &local,
                false,
                false,
                CapacityBound::Everyone,
                None,
            )
            .expect("a route exists")
        };
        let stays_here = |segs: &[PipelineSegment]| segs.iter().all(|s| s.node_id == local);
        assert!(
            !stays_here(&route(None)),
            "control: priced for 64 passes the faster peer repays its load, got {:?}",
            route(None)
        );
        assert!(
            !stays_here(&route(Some(2_048))),
            "a loose budget prices as before, got {:?}",
            route(Some(2_048))
        );
        assert!(
            stays_here(&route(Some(16))),
            "a 16-token reply must not wait for the peer's load, got {:?}",
            route(Some(16))
        );
    }

    /// FUTURE_WORK #250 (report #035): a layer is priced as the model it
    /// belongs to. This node holds a 48-layer model on its processor (5 tok/s
    /// for the 7B reference); a peer 50 ms away holds the second half on a card
    /// (40). Priced as reference layers, the card's half is cheaper — 1,200 ms
    /// of compute plus 6,400 ms of round trips against 9,600 ms here — so the
    /// half goes abroad. A 30B-A3B layer reads ~0.28 of a reference layer, and
    /// its compute shrinks while the round trips do not: 336 + 6,400 against
    /// 2,688, so it stays here.
    #[test]
    fn a_light_layer_is_not_sent_a_round_trip_away_for_a_faster_card() {
        let local = NodeId([1; 32]);
        let route = |layer_work: f32| {
            let mut here = cand(1, vec![(0, 24), (24, 48)], 0, 0.0, true, true, 5.0);
            let mut card = cand(2, vec![(24, 48)], 50, 0.0, false, true, 40.0);
            here.layer_work = layer_work;
            card.layer_work = layer_work;
            route_shortest_path(
                48,
                &[here, card],
                &local,
                false,
                false,
                CapacityBound::Everyone,
                None,
            )
            .expect("a route exists")
        };
        let goes_abroad = |segs: &[PipelineSegment]| segs.iter().any(|s| s.node_id != local);
        assert!(
            goes_abroad(&route(1.0)),
            "control: priced as reference layers the card's half must win, got {:?}",
            route(1.0)
        );
        assert!(
            !goes_abroad(&route(0.28)),
            "a 30B-A3B layer must stay on this processor, got {:?}",
            route(0.28)
        );
    }

    /// The price follows the bytes: a 30B-A3B Q4_K_M layer (~35 MB read per
    /// token) weighs less than the 7B reference's (~137 MB), a dense 32B
    /// Q4_K_M's (~310 MB) more, and the prior scales with it.
    #[test]
    fn a_layer_weighs_what_it_reads() {
        use crate::inference::scheduler::layer_work_from_bytes;
        let moe = layer_work_from_bytes(35e6);
        let reference = layer_work_from_bytes(4.4e9 / 32.0);
        let dense_32b = layer_work_from_bytes(310e6);
        assert!(
            (reference - 1.0).abs() < 1e-3,
            "the reference is one layer: {reference}"
        );
        assert!(
            moe < 0.3 && dense_32b > 2.0,
            "moe {moe}, dense 32B {dense_32b}"
        );
        let mut c = cand(2, vec![(0, 32)], 0, 0.0, true, true, 10.0);
        let one = c.prior_ms_per_layer();
        c.layer_work = dense_32b;
        assert!((c.prior_ms_per_layer() - one * dense_32b).abs() < 1e-3);
        c.est_tokens_per_sec = 0.0;
        assert!((c.prior_ms_per_layer() - UNKNOWN_COMPUTE_MS * dense_32b).abs() < 1e-3);
    }

    /// The whole point of pricing prefill: a loaded GPU node against an idle
    /// CPU one is the right call for a short prompt and the wrong one for a
    /// long prompt, and before this the scheduler could not tell those two
    /// requests apart.
    ///
    /// The CPU peer here is idle and the GPU peer is carrying load, so on
    /// decode alone the CPU peer wins. Prefill is where the ~55x hardware gap
    /// lives, so a long prompt has to reverse that.
    #[test]
    fn a_long_prompt_moves_the_choice_to_the_machine_that_can_read_it() {
        let local = NodeId([9u8; 32]);
        let gpu_id = NodeId([2u8; 32]);
        let cpu_id = NodeId([3u8; 32]);

        // Both hold the whole model and both ADVERTISE THE SAME DECODE SPEED,
        // so the only thing separating them is the card — which is exactly the
        // variable under test. The GPU peer is carrying load and is further
        // away, so on decode alone it loses.
        let mut gpu = cand(2, vec![(0, 32)], 40, 12.0, true, true, 8.0);
        gpu.has_gpu = true;
        let cpu = cand(3, vec![(0, 32)], 5, 0.0, true, true, 8.0);

        let pick = |tokens: Option<u32>| -> NodeId {
            route_shortest_path(
                32,
                &[gpu.clone(), cpu.clone()],
                &local,
                false,
                false,
                CapacityBound::LocalUnbounded,
                tokens,
            )
            .expect("a route must exist")[0]
                .node_id
                .clone()
        };

        assert_eq!(
            pick(Some(8)),
            cpu_id,
            "a short prompt should still go to the idle, closer node — its \
             prefill disadvantage is a few tokens' worth and does not outweigh \
             the busy node's queue"
        );
        assert_eq!(
            pick(Some(6000)),
            gpu_id,
            "a 6000-token prompt is minutes of prefill on a processor — it must \
             go to the graphics card even though that node is busier"
        );
    }

    /// `None` must reproduce the cost model exactly as it stood before prefill
    /// was priced, so a caller with no prompt in hand loses nothing. Without
    /// this the change would silently alter the offline allocator and every
    /// non-request routing path.
    #[test]
    fn an_unknown_prompt_length_prices_exactly_as_before() {
        let local = NodeId([9u8; 32]);
        let mut gpu = cand(2, vec![(0, 32)], 20, 0.0, true, true, 20.0);
        gpu.has_gpu = true;
        let cpu = cand(3, vec![(0, 32)], 15, 0.0, true, true, 8.0);
        for c in [&gpu, &cpu] {
            let none = vertex_cost(c, (0, 32), &local, 32, None);
            let zero = vertex_cost(c, (0, 32), &local, 32, Some(0));
            assert_eq!(none.prefill_ms, 0.0, "unknown prompt must cost no prefill");
            assert_eq!(
                none.total(),
                zero.total(),
                "an empty prompt and an unknown one must price identically"
            );
        }
    }

    /// A measured coefficient must override the device-class prior — the prior
    /// exists only until this node has actually prefilled through a peer.
    #[test]
    fn a_measured_prefill_coefficient_outranks_the_prior() {
        let local = NodeId([9u8; 32]);
        // A peer with no GPU, so the prior would price it at the slow CPU
        // ratio; but we have measured it prefilling very fast.
        let mut measured = cand(2, vec![(0, 32)], 20, 0.0, true, true, 8.0);
        measured.observed_prompt_rate = Some(crate::daemon::state::PromptRate::exactly(1.0e-9));
        let prior_only = cand(3, vec![(0, 32)], 20, 0.0, true, true, 8.0);

        let with_measurement = vertex_cost(&measured, (0, 32), &local, 32, Some(4000)).prefill_ms;
        let with_prior = vertex_cost(&prior_only, (0, 32), &local, 32, Some(4000)).prefill_ms;
        assert!(
            with_measurement < with_prior,
            "the measured peer should be priced cheaper than the prior: \
             {with_measurement} vs {with_prior}"
        );
    }

    /// The live case from 2026-08-21: a node holding 4 of 9 shards asked for
    /// llama-3.1-8b, and every request went whole to the fastest advertised
    /// holder — a 6 GB card that cannot take an 8 GB model. It refused in 3 s.
    ///
    /// The peer's own gossip said it could not hold that many layers, and
    /// nothing consulted it. With the bound on, the peer takes only what it
    /// can and the local node covers the rest.
    #[test]
    fn a_peer_is_not_handed_more_layers_than_it_says_it_can_hold() {
        let local = NodeId([1u8; 32]);
        let peer_id = NodeId([2u8; 32]);
        // As observed: we hold a prefix only (4 of 9 shards), the peer holds
        // every layer and is by far the faster machine.
        let peer = cand(2, vec![(0, 32)], 20, 0.0, true, true, 20.0);
        let mut local_prefix = cand(1, vec![(0, 12)], 0, 0.0, true, false, 0.8);
        local_prefix.node_id = local.clone();

        let peer_layers = |segs: &[PipelineSegment]| -> u32 {
            segs.iter()
                .filter(|s| s.node_id == peer_id)
                .map(|s| s.layer_range.1 - s.layer_range.0)
                .sum()
        };

        // CONTROL: with no capacity figure gossiped, the fast peer is handed
        // more than it could hold. This is the behaviour that was observed, and
        // it remains the behaviour for any peer that tells us nothing.
        let unbounded = route_shortest_path(
            32,
            &[peer.clone(), local_prefix.clone()],
            &local,
            false,
            true,
            CapacityBound::Everyone,
            None,
        )
        .expect("a route must exist");
        assert!(
            peer_layers(&unbounded) > 20,
            "control: without the bound the peer should be over-committed, got {unbounded:?}"
        );

        // Now the peer advertises room for 20 of the 32 layers.
        let mut bounded_peer = peer;
        bounded_peer.max_hostable_layers = Some(20);
        let segs = route_shortest_path(
            32,
            &[bounded_peer, local_prefix],
            &local,
            false,
            true,
            CapacityBound::Everyone,
            None,
        )
        .expect("a route must still exist");
        assert!(
            peer_layers(&segs) <= 20,
            "peer was handed {} layers but advertised room for 20: {segs:?}",
            peer_layers(&segs)
        );
        assert_eq!(
            segs.iter()
                .map(|s| s.layer_range.1 - s.layer_range.0)
                .sum::<u32>(),
            32,
            "the whole model must still be covered: {segs:?}"
        );
    }

    /// #614, the live node 2026-12-16 14:19Z: Qwen3.6-35B-A3B (40 layers)
    /// over four peers and this node, each candidate's ranges, speed, link
    /// and figure as that request's plan logged them. Layer 39 is held by one
    /// peer alone, whose figure (6) is short of its whole range `[33, 40)`;
    /// layers 33-35 are otherwise held only by a peer already needed for the
    /// opening. So the one chain that fits every figure goes back to that peer
    /// for three layers — and with a capped peer kept to one range every
    /// request failed "not in pieces one chain of them can run in turn".
    #[test]
    fn a_capped_peer_may_be_entered_again_while_its_ranges_fit_its_figure_together() {
        let local = NodeId([1u8; 32]);
        let mut here = cand(1, vec![(0, 2)], 0, 0.0, true, false, 56.0);
        here.max_hostable_layers = Some(11);
        let mut italy = cand(
            2,
            vec![(0, 14), (15, 22), (32, 36)],
            346,
            0.0,
            true,
            false,
            19.1,
        );
        italy.max_hostable_layers = Some(14);
        let mut australia = cand(3, vec![(13, 33)], 122, 0.0, false, false, 45.0);
        australia.max_hostable_layers = Some(40);
        let mut lan = cand(4, vec![(12, 13), (33, 40)], 2, 0.0, false, true, 4.3);
        lan.max_hostable_layers = Some(6);
        let mut full = cand(
            5,
            vec![(0, 15), (21, 32), (33, 39)],
            666,
            0.0,
            true,
            false,
            6.9,
        );
        full.max_hostable_layers = Some(0);
        let figures = [(2u8, 14u32), (3, 40), (4, 6)];
        let all = [here, italy, australia, lan, full];
        let route = |partial: bool, visits: PeerVisits| {
            route_shortest_path_as(
                40,
                &all,
                &local,
                false,
                partial,
                CapacityBound::Everyone,
                Some(29),
                visits,
            )
        };

        // Whole ranges meet nowhere one ends and the next begins (Italy's
        // [0, 14) and Australia's [13, 33)): no chain, at any figure — which
        // is why the router tries partial ranges before greedy cuts it
        // (`partial_ranges_before_greedy`). And no chain keeps every peer to one
        // range, cut or not: the default search — every pass the router made
        // before #614 — finds none.
        for partial in [false, true] {
            for visits in [PeerVisits::OnceEach, PeerVisits::AgainWhereItFits] {
                if partial && visits == PeerVisits::AgainWhereItFits {
                    continue;
                }
                assert!(
                    route(partial, visits).is_err(),
                    "{partial} {visits:?}: {:?}",
                    route(partial, visits)
                );
            }
        }
        let segs = route(true, PeerVisits::AgainWhereItFits)
            .expect("a chain fits every figure — by entering one peer twice");

        for (byte, figure) in figures {
            let given: u32 = segs
                .iter()
                .filter(|s| s.node_id == NodeId([byte; 32]))
                .map(|s| s.layer_range.1 - s.layer_range.0)
                .sum();
            assert!(
                given <= figure,
                "peer {byte} handed {given} layers over a figure of {figure}: {segs:?}"
            );
        }
        assert!(
            segs.iter().all(|s| s.node_id != NodeId([5u8; 32])),
            "a peer with no room is never handed a range: {segs:?}"
        );
        let machines: std::collections::HashSet<&NodeId> =
            segs.iter().map(|s| &s.node_id).collect();
        assert!(
            machines.len() < segs.len(),
            "the only chain that fits enters a machine twice: {segs:?}"
        );
    }

    /// The live node's Qwen3.6-35B-A3B on 2026-12-22 (its own candidate lines):
    /// the peer on this network runs [24, 28) and holds layer 39 as well, with
    /// room for both, so the chain needs no third continent for one layer.
    #[test]
    fn a_peer_takes_a_second_run_where_that_leaves_a_computer_out() {
        let local = NodeId([1u8; 32]);
        let mut here = cand(
            1,
            vec![(28, 32), (34, 35), (36, 39)],
            0,
            0.0,
            false,
            false,
            56.0,
        );
        // The figures count the layers this node's worker would ADD: four more.
        here.max_hostable_layers = Some(9);
        let held = Some(crate::daemon::state::TimedOn::HeldSteps { reports: 1 });
        let steps =
            |layers| Some(crate::daemon::state::TimedOn::DecodeSteps { samples: 7, layers });
        let mut lan = cand(
            2,
            vec![(0, 1), (15, 16), (21, 28), (32, 33), (39, 40)],
            1,
            0.0,
            true,
            true,
            4.4,
        );
        lan.max_hostable_layers = Some(7);
        lan.observed_latency_ms_per_layer = Some(3.25);
        lan.observed_latency_timed_on = held;
        let mut card = cand(3, vec![(0, 24)], 138, 0.0, true, false, 45.0);
        card.max_hostable_layers = Some(40);
        card.observed_latency_ms_per_layer = Some(0.83);
        card.observed_latency_timed_on = held;
        // Both timed on a split's steps, so each figure holds its round trip.
        let mut far = cand(4, vec![(0, 40)], 396, 0.0, true, true, 19.1);
        far.max_hostable_layers = Some(13);
        far.observed_latency_ms_per_layer = Some(716.8);
        far.observed_latency_timed_on = steps(1);
        let mut nearer = cand(5, vec![(0, 40)], 238, 0.0, true, true, 2.0);
        nearer.max_hostable_layers = Some(8);
        nearer.observed_latency_ms_per_layer = Some(55.5);
        nearer.observed_latency_timed_on = steps(5);
        let mut all = [here, lan, card, far, nearer];
        // The output head, 0.73 of a layer there, which a range ending the
        // model loads beside itself.
        for c in &mut all {
            c.range_weights = Some(range_weights_of(40, 1, 382));
        }
        let route = |visits: PeerVisits| {
            route_shortest_path_as(
                40,
                &all,
                &local,
                false,
                true,
                CapacityBound::Everyone,
                Some(49),
                visits,
            )
            .expect("a chain")
        };
        let price = |s: &[PipelineSegment]| chain_cost_ms(s, &all, &local, 40, Some(49));
        let once = route(PeerVisits::OnceEach);
        let ran = |s: &[PipelineSegment]| {
            s.iter()
                .map(|s| (s.node_id.0[0], s.layer_range))
                .collect::<Vec<_>>()
        };
        // What ran that day.
        assert_eq!(
            ran(&once),
            [
                (3, (0, 24)),
                (2, (24, 28)),
                (1, (28, 32)),
                (5, (32, 36)),
                (1, (36, 39)),
                (4, (39, 40))
            ]
        );
        let again = route(PeerVisits::AgainWhereItFits);
        // Never the far peer twice: its second visit is a trip of its own.
        let visits = ran(&again).iter().filter(|(n, _)| *n == 5).count();
        assert_eq!(visits, 1, "{:?}", ran(&again));
        assert_eq!(
            again.last().unwrap().node_id,
            NodeId([2u8; 32]),
            "{again:?}"
        );
        assert!(
            leaves_a_computer_out(&once, &again, &local, price(&once), price(&again)),
            "once {:?} at {} ms, again {:?} at {} ms",
            once,
            price(&once),
            again,
            price(&again)
        );
    }

    /// [`leaves_a_computer_out`]: never the same computers cut otherwise,
    /// however cheap it is priced, never for a price about the same, and never
    /// for a chain whose peers stand together, which may flow.
    #[test]
    fn a_second_run_displaces_a_chain_only_for_a_computer_fewer() {
        let local = NodeId([1u8; 32]);
        let seg = |byte: u8, from: u32, to: u32| PipelineSegment {
            shard_id: crate::types::ShardId {
                model_id: crate::types::ModelId("m".into()),
                index: 0,
            },
            node_id: NodeId([byte; 32]),
            layer_range: (from, to),
            fresh_slice: false,
        };
        let once = [seg(2, 0, 4), seg(1, 4, 8), seg(3, 8, 12)];
        let same = [seg(3, 0, 2), seg(2, 2, 4), seg(1, 4, 8), seg(3, 8, 12)];
        let fewer = [seg(2, 0, 2), seg(1, 2, 8), seg(2, 8, 12)];
        assert_eq!(peers_crossed(&once, &local), 2);
        assert!(!leaves_a_computer_out(&once, &same, &local, 100.0, 10.0));
        assert!(leaves_a_computer_out(&once, &fewer, &local, 100.0, 90.0));
        assert!(!leaves_a_computer_out(&once, &fewer, &local, 100.0, 95.0));
        for together in [
            [seg(1, 0, 4), seg(2, 4, 8), seg(3, 8, 12)],
            [seg(2, 0, 4), seg(3, 4, 8), seg(1, 8, 12)],
        ] {
            assert!(peers_stand_together(&together, &local));
            assert!(!leaves_a_computer_out(
                &together, &fewer, &local, 100.0, 50.0
            ));
        }
        assert!(!peers_stand_together(&once, &local));
    }

    /// [`capped_peer_takes`]: a peer's ranges are summed against its figure,
    /// never two back to back, and the A/B switch keeps the rule before #614.
    #[test]
    fn a_capped_peers_ranges_are_summed_against_its_figure() {
        // First entry: its own charge against the figure.
        assert_eq!(
            capped_peer_takes(None, 11.0, 14.0, false, false),
            Some(11.0)
        );
        assert_eq!(capped_peer_takes(None, 15.0, 14.0, false, false), None);
        // Back again: the two together, exactly at the line and one over.
        assert_eq!(
            capped_peer_takes(Some(11.0), 3.0, 14.0, false, false),
            Some(14.0)
        );
        assert_eq!(capped_peer_takes(Some(12.0), 3.0, 14.0, false, false), None);
        // Fractional shares that sum a hair past the figure still fit.
        assert!(capped_peer_takes(Some(0.1 + 0.2), 13.7, 14.0, false, false).is_some());
        // Never straight after its own range, and never twice under the switch.
        assert_eq!(capped_peer_takes(Some(2.0), 3.0, 14.0, true, false), None);
        assert_eq!(capped_peer_takes(Some(2.0), 3.0, 14.0, false, true), None);
        assert_eq!(capped_peer_takes(None, 3.0, 14.0, false, true), Some(3.0));
    }

    /// A peer that cannot take its whole range must still be split even when
    /// `parallax_partial_ranges` is OFF — the bound is a correctness
    /// constraint, not the throughput optimisation that flag governs.
    #[test]
    fn the_capacity_bound_splits_a_range_even_with_partial_ranges_off() {
        let local = NodeId([1u8; 32]);
        let mut peer = cand(2, vec![(0, 32)], 20, 0.0, true, true, 20.0);
        peer.max_hostable_layers = Some(16);
        let mut local_head = cand(1, vec![(0, 32)], 0, 0.0, true, true, 0.8);
        local_head.node_id = local.clone();

        // partial_ranges = false, respect_capacity = true
        let segs = route_shortest_path(
            32,
            &[peer, local_head],
            &local,
            false,
            false,
            CapacityBound::Everyone,
            None,
        )
        .expect("a route must exist");
        for seg in &segs {
            if seg.node_id == NodeId([2u8; 32]) {
                assert!(
                    seg.layer_range.1 - seg.layer_range.0 <= 16,
                    "over-capacity segment survived with partial ranges off: {segs:?}"
                );
            }
        }
    }

    /// The bound must never turn a routable request into a failure. When the
    /// ONLY holder cannot take the whole model and nothing else can cover the
    /// remainder, the constrained pass fails and the caller's relaxed pass is
    /// what keeps the request alive.
    #[test]
    fn an_impossible_bound_fails_closed_so_the_caller_can_relax_it() {
        let local = NodeId([9u8; 32]);
        let mut only_holder = cand(2, vec![(0, 32)], 20, 0.0, true, true, 20.0);
        only_holder.max_hostable_layers = Some(4);

        // Constrained: no route (no split points to cut against, nothing else
        // holds these layers).
        assert!(
            route_shortest_path(
                32,
                &[only_holder.clone()],
                &local,
                false,
                false,
                CapacityBound::Everyone,
                None
            )
            .is_err(),
            "the constrained pass should refuse rather than over-commit the peer"
        );
        // Relaxed: the same call that `assemble_pipeline_for` makes second.
        assert!(
            route_shortest_path(
                32,
                &[only_holder],
                &local,
                false,
                false,
                CapacityBound::LocalUnbounded,
                None
            )
            .is_ok(),
            "the relaxed pass must still route — a self-reported figure may not \
             make a request unservable"
        );
    }

    /// The live v0.3.34 configuration that could not be routed: a fast local
    /// node holding layers 0-10 and a slow remote holding the whole model. The
    /// split needs a vertex starting at layer 10, which the remote's single
    /// (0,16) range did not provide, so all 16 layers went to the slow node.
    #[test]
    fn partial_range_lets_a_local_prefix_pair_with_a_whole_model_holder() {
        let local = NodeId([1u8; 32]);
        let remote_slow = cand_with_obs(cand(2, vec![(0, 16)], 5, 0.0, true, true, 0.0), 107.0);
        let mut local_fast = cand(1, vec![(0, 10)], 0, 0.0, true, false, 0.0);
        local_fast.node_id = local.clone();

        let segs = route_shortest_path(
            16,
            &[remote_slow, local_fast],
            &local,
            false,
            true,
            CapacityBound::Everyone,
            None,
        )
        .expect("a route must exist");

        assert_eq!(segs.len(), 2, "expected a split, got {segs:?}");
        assert_eq!(segs[0].node_id, local, "local prefix must run locally");
        assert_eq!(segs[0].layer_range, (0, 10));
        assert_eq!(
            segs[1].layer_range,
            (10, 16),
            "remote must serve the suffix"
        );
        assert_ne!(segs[1].node_id, local);
    }

    /// An unmeasured candidate used to cost nothing, so on a freshly started
    /// node every chain tied on its network term and the winner was decided by
    /// vertex iteration order. A wider unmeasured segment must now cost more
    /// than a narrower one.
    #[test]
    fn unmeasured_candidates_are_not_free() {
        let local = NodeId([9u8; 32]);
        let wide = cand(1, vec![(0, 16)], 0, 0.0, true, true, 0.0);
        let narrow = cand(2, vec![(0, 4)], 0, 0.0, true, true, 0.0);
        let cw = vertex_cost(&wide, (0, 16), &local, 16, None).total();
        let cn = vertex_cost(&narrow, (0, 4), &local, 16, None).total();
        assert!(cw > 0.0, "an unmeasured candidate must not be free");
        assert!(
            cw > cn,
            "cost must scale with layers taken on: {cw} vs {cn}"
        );
    }

    /// A measured-fast candidate must beat an unmeasured one. Previously the
    /// unmeasured node looked free and won every time, so the router preferred
    /// nodes it knew nothing about over nodes it had measured and liked.
    #[test]
    fn a_measured_fast_node_beats_an_unmeasured_one() {
        let local = NodeId([9u8; 32]);
        let measured_fast = cand_with_obs(cand(1, vec![(0, 16)], 0, 0.0, true, true, 0.0), 1.0);
        let unmeasured = cand(2, vec![(0, 16)], 0, 0.0, true, true, 0.0);
        let cm = vertex_cost(&measured_fast, (0, 16), &local, 16, None).total();
        let cu = vertex_cost(&unmeasured, (0, 16), &local, 16, None).total();
        assert!(cm < cu, "measured-fast {cm} should beat unmeasured {cu}");
    }

    /// A remote segment is round-tripped into once per token, while a remote
    /// peer running the WHOLE model is delegated in one message and pays its
    /// network once. Charging both the same is what made the router pick a split
    /// that measured 11.2s -> 17.8s on a real LAN pair.
    #[test]
    fn a_mid_chain_segment_pays_network_per_token() {
        let local = NodeId([9u8; 32]);
        let remote = cand(2, vec![(0, 16)], 20, 0.0, true, true, 0.0);
        // Same candidate, differing only in whether it runs the whole model.
        let delegated = vertex_cost(&remote, (0, 16), &local, 16, None);
        let as_mid_chain = vertex_cost(&remote, (8, 16), &local, 16, None);
        assert!(
            as_mid_chain.network_ms > delegated.network_ms,
            "mid-chain network {} must exceed delegated {}",
            as_mid_chain.network_ms,
            delegated.network_ms
        );
        assert_eq!(
            as_mid_chain.network_ms,
            delegated.network_ms * ASSUMED_FORWARD_PASSES,
            "mid-chain network should scale by the assumed pass count"
        );
    }

    /// **A measured peer's per-visit cost must scale with VISITS, not layers.**
    ///
    /// The defect this closes (gotcha #659): a peer given 2 of 32 layers took a
    /// chain from 152 ms/token to 3768. Priced only per layer, those 2 layers
    /// cost a sixteenth of the peer — which is why the router chose them. With
    /// the fixed term measured, a narrow segment on that peer is priced at
    /// nearly its full cost, because that is what it costs.
    #[test]
    fn a_narrow_segment_on_an_expensive_peer_is_priced_near_its_full_cost() {
        let local = NodeId([9u8; 32]);
        // 1000 ms to visit, 5 ms a layer: almost all of it is the visit.
        let mut measured = cand(2, vec![(0, 32)], 20, 0.0, true, true, 0.0);
        measured.observed_latency_ms_per_layer = Some(5.0);
        measured.observed_fixed_ms_per_visit = Some(1000.0);

        // The same peer as the proportional model saw it: one coefficient
        // covering both, taken over a 32-layer segment.
        let mut proportional = measured.clone();
        proportional.observed_fixed_ms_per_visit = None;
        proportional.observed_latency_ms_per_layer = Some((1000.0 + 5.0 * 32.0) / 32.0);

        let narrow_measured = vertex_cost(&measured, (8, 10), &local, 32, None);
        let narrow_proportional = vertex_cost(&proportional, (8, 10), &local, 32, None);
        assert!(
            narrow_measured.total() > narrow_proportional.total() * 4.0,
            "two layers on this peer cost ~1010 ms, and the proportional model \
             prices them at ~73; measured {} vs proportional {}",
            narrow_measured.total(),
            narrow_proportional.total()
        );
    }

    /// The fixed term is charged once per VISIT, so a segment twice as wide on
    /// the same peer does not cost twice as much — which is the whole reason a
    /// single per-layer coefficient could not express this peer.
    #[test]
    fn widening_a_segment_on_a_fixed_cost_peer_adds_only_its_layers() {
        let local = NodeId([9u8; 32]);
        let mut c = cand(2, vec![(0, 32)], 20, 0.0, true, true, 0.0);
        c.observed_latency_ms_per_layer = Some(5.0);
        c.observed_fixed_ms_per_visit = Some(1000.0);

        let narrow = vertex_cost(&c, (8, 10), &local, 32, None).total();
        let wide = vertex_cost(&c, (8, 14), &local, 32, None).total();
        let extra = wide - narrow;
        // Four more layers at 5 ms, times the assumed pass count.
        let expected = 4.0 * 5.0 * ASSUMED_FORWARD_PASSES;
        assert!(
            (extra - expected).abs() < expected * 0.2,
            "four extra layers should add ~{expected} ms, added {extra}"
        );
    }

    /// **The fallback must change nothing.** A peer whose samples cannot
    /// identify a fixed term — every peer holding one shard of one model — is
    /// priced exactly as it was before this term existed.
    #[test]
    fn a_peer_without_a_fitted_fixed_term_is_priced_exactly_as_before() {
        let local = NodeId([9u8; 32]);
        let mut c = cand(2, vec![(0, 32)], 20, 0.0, true, true, 0.0);
        c.observed_latency_ms_per_layer = Some(31.4);
        c.observed_fixed_ms_per_visit = None;

        let v = vertex_cost(&c, (8, 16), &local, 32, None);
        assert_eq!(
            v.network_ms, 0.0,
            "with no fitted fixed term the observation carries the round trip \
             itself, and charging a network term beside it double-counts"
        );
        assert_eq!(v.compute_ms, 31.4 * 8.0 * ASSUMED_FORWARD_PASSES);
    }

    /// A chain hop's own report of its held time (#427) never prices it
    /// faster than its stated speed, may price it slower, and carries none of
    /// our round trip, which its vertex therefore pays.
    #[test]
    fn a_hops_own_report_is_floored_at_its_stated_speed() {
        use crate::daemon::state::TimedOn;
        let local = NodeId([9u8; 32]);
        let mut c = cand(2, vec![(0, 48)], 120, 0.0, false, false, 20.0);
        let prior = c.prior_ms_per_layer();
        assert!(prior > 1.0, "{prior}");
        c.observed_latency_timed_on = Some(TimedOn::HeldSteps { reports: 3 });

        c.observed_latency_ms_per_layer = Some(0.01);
        let floored = c.clone().floor_a_peers_own_word();
        assert_eq!(
            floored.observed_latency_ms_per_layer,
            Some(prior),
            "never faster"
        );

        c.observed_latency_ms_per_layer = Some(prior * 3.0);
        let slower = c.clone().floor_a_peers_own_word();
        assert_eq!(
            slower.observed_latency_ms_per_layer,
            Some(prior * 3.0),
            "slower stands"
        );
        let v = vertex_cost(&slower, (0, 48), &local, 60, None);
        assert_eq!(
            v.network_ms,
            120.0 * ASSUMED_FORWARD_PASSES,
            "the trip is not in it"
        );

        // Only the peer's own word is floored: what this node timed stands.
        c.observed_latency_ms_per_layer = Some(0.01);
        c.observed_latency_timed_on = Some(TimedOn::PromptPasses);
        assert_eq!(
            c.floor_a_peers_own_word().observed_latency_ms_per_layer,
            Some(0.01)
        );
    }

    /// A figure timed only on PROMPT passes carries almost none of our round
    /// trip — the pass crossed it once for every position — so its vertex pays
    /// the trip a pass as an unmeasured peer does; the same figure timed on
    /// decode steps still pays none (gotcha #1073: Gemma 4 31B's computer in
    /// Denmark, 217 ms away, read 3.0 ms a layer and was priced near free).
    #[test]
    fn a_figure_timed_on_prompt_passes_still_pays_the_round_trip() {
        use crate::daemon::state::TimedOn;
        let local = NodeId([9u8; 32]);
        let mut c = cand(2, vec![(1, 49)], 217, 0.0, false, false, 0.0);
        c.observed_latency_ms_per_layer = Some(3.0);
        c.observed_latency_timed_on = Some(TimedOn::PromptPasses);

        let v = vertex_cost(&c, (1, 49), &local, 60, None);
        assert_eq!(
            v.network_ms,
            217.0 * ASSUMED_FORWARD_PASSES,
            "a prompt-pass figure leaves the round trip out, so the vertex pays it"
        );
        assert_eq!(v.compute_ms, 3.0 * 48.0 * ASSUMED_FORWARD_PASSES);

        c.observed_latency_timed_on = Some(TimedOn::DecodeSteps {
            samples: 4,
            layers: 48,
        });
        let d = vertex_cost(&c, (1, 49), &local, 60, None);
        assert_eq!(
            d.network_ms, 0.0,
            "a decode-timed figure already carries it"
        );
        assert_eq!(d.compute_ms, v.compute_ms);
    }

    /// The live node's gpt-oss-20b on 2026-12-26, its own candidate lines: this
    /// computer's card runs `[0, 16)` and holds layer 18, Australia runs
    /// `[16, 24)` 142 ms away, timed at 19.8 ms a layer over steps of 8, and a
    /// processor on this network could take 16 and 17.
    fn gpt_oss_over_two_cards() -> [NodeCandidate; 3] {
        let held = |range| {
            vec![crate::inference::process_pool::HeldRange {
                range,
                releasable_layers: 0,
                serves_slices: true,
                card_layers: None,
            }]
        };
        let mut here = cand(9, vec![(0, 16), (18, 19)], 0, 0.0, true, false, 56.0);
        here.max_hostable_layers = Some(24);
        here.card_layers = Some(13);
        here.processor_tokens_per_sec = 7.84;
        here.held_ranges = held((0, 16));
        let mut far = cand(2, vec![(14, 24)], 142, 0.0, false, true, 45.0);
        far.max_hostable_layers = Some(24);
        far.card_layers = Some(22);
        far.processor_tokens_per_sec = 6.94;
        far.held_ranges = held((16, 24));
        far.observed_latency_ms_per_layer = Some(19.818);
        far.observed_latency_timed_on = Some(crate::daemon::state::TimedOn::DecodeSteps {
            samples: 10,
            layers: 8,
        });
        let mut lan = cand(3, vec![(16, 24)], 1, 0.0, false, true, 4.36);
        lan.max_hostable_layers = Some(7);
        let mut all = [here, far, lan];
        for c in &mut all {
            c.layer_work = 0.699;
            c.experts_share = 0.55;
        }
        all
    }

    /// **Fewer layers on a far computer do not shorten the way there.** Read
    /// spread over its layers, the trip made five of them cost 99 ms a pass
    /// against 158 for eight, and the plan sent three layers round by a
    /// processor and back here to save 59 ms that were never spent. Red with
    /// `SWARMLLM_VISIT_TRIP=spread`.
    #[test]
    fn a_narrower_segment_far_away_still_pays_the_whole_trip() {
        let local = NodeId([9u8; 32]);
        let all = gpt_oss_over_two_cards();
        let far = &all[1];
        let a_pass =
            |range| vertex_cost(far, range, &local, 24, None).total() / ASSUMED_FORWARD_PASSES;
        // At the width it was timed at, what it was timed at.
        assert!((a_pass((16, 24)) - 19.818 * 8.0).abs() < 0.5);
        // Five layers: the trip whole and 2.07 ms for each. Its fit, once a
        // second width was timed, read 155.6 + 1.24 a layer: 161.8.
        assert!(
            (a_pass((19, 24)) - (142.0 + 2.07 * 5.0)).abs() < 1.0,
            "{}",
            a_pass((19, 24))
        );

        let segments = route_shortest_path(
            24,
            &all,
            &local,
            false,
            true,
            CapacityBound::Everyone,
            Some(49),
        )
        .expect("a chain");
        let ran: Vec<_> = segments
            .iter()
            .map(|s| (s.node_id.0[0], s.layer_range))
            .collect();
        assert_eq!(
            ran,
            [(9, (0, 16)), (2, (16, 24))],
            "straight over the two cards"
        );
    }

    /// A run this search cut in two on one far computer is one visit, and a
    /// computer entered again after another is two.
    #[test]
    fn a_trip_is_charged_once_a_visit_however_its_run_is_cut() {
        let local = NodeId([9u8; 32]);
        let all = gpt_oss_over_two_cards();
        let seg = |byte: u8, range: (u32, u32)| PipelineSegment {
            node_id: NodeId([byte; 32]),
            shard_id: ShardId {
                model_id: ModelId("m".into()),
                index: 0,
            },
            layer_range: range,
            fresh_slice: false,
        };
        let price = |s: &[PipelineSegment]| chain_cost_ms(s, &all, &local, 24, None);
        let trip = 142.0 * ASSUMED_FORWARD_PASSES;
        let whole = price(&[seg(9, (0, 16)), seg(2, (16, 24))]);
        let cut = price(&[seg(9, (0, 16)), seg(2, (16, 20)), seg(2, (20, 24))]);
        assert!((whole - cut).abs() < 0.01 * trip, "{whole} against {cut}");
        let again = [
            seg(9, (0, 14)),
            seg(2, (14, 16)),
            seg(3, (16, 18)),
            seg(2, (18, 24)),
        ];
        let visits = chain_cost_terms(&again, &all, &local, 24, None).network_ms;
        let on_this_network = 1.0 * ASSUMED_FORWARD_PASSES;
        assert!(
            (visits - 2.0 * trip - on_this_network).abs() < 0.01 * trip,
            "two trips, no third: {visits}"
        );
    }

    /// Where the layers' own floor keeps part of the trip in their price, the
    /// visit taken out is less than the trip — and a second visit still costs
    /// a whole one. Charged the visit again it was 14 ms for 142, and cutting a
    /// far computer's layers into two visits looked nearly free.
    #[test]
    fn a_second_visit_costs_the_whole_trip_where_the_layers_kept_part_of_it() {
        let local = NodeId([9u8; 32]);
        let mut all = gpt_oss_over_two_cards();
        all[1].stated_ms_per_layer = Some(18.0);
        let (visit, layer) = all[1].visit_and_layer_ms((14, 16), 0).expect("a visit");
        assert!(
            (layer - 18.0).abs() < 0.01 && visit < 20.0,
            "{visit} {layer}"
        );
        let seg = |byte: u8, range: (u32, u32)| PipelineSegment {
            node_id: NodeId([byte; 32]),
            shard_id: ShardId {
                model_id: ModelId("m".into()),
                index: 0,
            },
            layer_range: range,
            fresh_slice: false,
        };
        let again = [
            seg(9, (0, 14)),
            seg(2, (14, 16)),
            seg(3, (16, 18)),
            seg(2, (18, 24)),
        ];
        let a_pass =
            chain_cost_terms(&again, &all, &local, 24, None).network_ms / ASSUMED_FORWARD_PASSES;
        let on_this_network = 1.0;
        assert!(
            (a_pass - (visit + 142.0 + on_this_network)).abs() < 1.0,
            "the first visit's {visit}, then a trip: {a_pass}"
        );
    }

    /// A peer timed only as a split's segment is handed the WHOLE model at
    /// what it costs without our link a step: the split's steps crossed the
    /// round trip each time, a hand-off crosses it once a reply. The live
    /// case (2026-11-19): Qwen3.6-35B-A3B, a 3060 132 ms away, 5.86 ms a layer
    /// off 26-layer steps — priced 234 ms a token whole where it delivers ~28,
    /// so every request took the 8x slower split and the hand-off was never
    /// timed to correct it. Red with `decode_figure_off_our_link` answering
    /// `None`: the whole run's compute is 5.86 a layer again.
    #[test]
    fn a_whole_hand_off_is_not_priced_by_the_round_trips_of_a_split() {
        use crate::daemon::state::TimedOn;
        let local = NodeId([9u8; 32]);
        let mut c = cand(2, vec![(0, 40)], 132, 0.0, true, true, 45.0);
        c.layer_work = 0.41;
        c.stated_ms_per_layer = Some(0.639);
        c.observed_latency_ms_per_layer = Some(5.86);
        c.observed_latency_timed_on = Some(TimedOn::DecodeSteps {
            samples: 26,
            layers: 26,
        });

        let whole = vertex_cost(&c, (0, 40), &local, 40, None);
        let per_layer = 5.86 - 132.0 / 26.0;
        assert!(
            (whole.compute_ms - per_layer * 40.0 * ASSUMED_FORWARD_PASSES).abs() < 1.0,
            "the whole run pays its layers without our link: {}",
            whole.compute_ms
        );
        assert_eq!(whole.network_ms, 132.0, "and the hand-off's one trip");

        // A segment is still entered every step: what the figure says at the
        // width it was timed at, the trip apart from the layers.
        let segment = vertex_cost(&c, (14, 40), &local, 40, None);
        assert!((segment.total() - 5.86 * 26.0 * ASSUMED_FORWARD_PASSES).abs() < 1.0);
        assert!((segment.network_ms - 132.0 * ASSUMED_FORWARD_PASSES).abs() < 1.0);

        // Never under the per-device prior of what the whole run would load:
        // a link figure as large as the step leaves nothing to price it by.
        c.observed_latency_ms_per_layer = Some(132.0 / 26.0 + 0.01);
        let floored = vertex_cost(&c, (0, 40), &local, 40, None);
        let prior = DecodePrice::Prior {
            range: (0, 40),
            ahead: 0,
        }
        .ms_per_layer(&c);
        assert!(
            (floored.compute_ms - prior * 40.0 * ASSUMED_FORWARD_PASSES).abs() < 1.0,
            "{} vs prior {prior}",
            floored.compute_ms
        );

        // A timed hand-off is still the hand-off's own figure, and a fit that
        // holds the visit apart is read as before.
        c.observed_delegated_ms_per_layer = Some(1.5);
        let timed = vertex_cost(&c, (0, 40), &local, 40, None);
        assert!((timed.compute_ms - 1.5 * 40.0 * ASSUMED_FORWARD_PASSES).abs() < 1.0);
        assert_eq!(timed.network_ms, 0.0);
        c.observed_delegated_ms_per_layer = None;
        c.observed_latency_ms_per_layer = Some(5.86);
        c.observed_fixed_ms_per_visit = Some(140.0);
        let fitted = vertex_cost(&c, (0, 40), &local, 40, None);
        assert!((fitted.compute_ms - 5.86 * 40.0 * ASSUMED_FORWARD_PASSES).abs() < 1.0);
        assert_eq!(fitted.network_ms, 140.0);
    }

    /// A remote segment starting at layer 0 but NOT covering the whole model is
    /// still entered once per token: the coordinator samples each token and
    /// hands it back to the first segment. Charging that segment its network
    /// once — which keying on `range.0 != 0` did — subsidised splitting by
    /// hiding most of the cost of the boundary being chosen.
    #[test]
    fn a_remote_first_segment_of_a_split_still_pays_per_token() {
        let local = NodeId([9u8; 32]);
        let remote = cand(2, vec![(0, 16)], 20, 0.0, true, true, 0.0);
        let first_of_split = vertex_cost(&remote, (0, 8), &local, 16, None);
        let whole_model = vertex_cost(&remote, (0, 16), &local, 16, None);
        assert_eq!(
            first_of_split.network_ms,
            whole_model.network_ms * ASSUMED_FORWARD_PASSES,
            "a remote 0..8 of a 16-layer model is not a delegation and must pay \
             the round trip per token"
        );
    }

    /// The delegated shape is priced by the delegated observation, and a
    /// mid-chain shape by the mid-chain one. Substituting either for the other
    /// is a measured mis-pricing: a mid-chain figure carries a round trip
    /// amortised over that segment's layers, and reusing it for a whole-model
    /// delegation charges that trip several times over for a trip the
    /// delegation never makes.
    #[test]
    fn each_shape_is_priced_by_the_observation_measured_on_it() {
        let local = NodeId([9u8; 32]);
        let mut c = cand(2, vec![(0, 16)], 20, 0.0, true, true, 0.0);
        // Expensive mid-chain (carries a per-token round trip), cheap delegated.
        c.observed_latency_ms_per_layer = Some(100.0);
        c.observed_delegated_ms_per_layer = Some(10.0);

        let delegated = vertex_cost(&c, (0, 16), &local, 16, None);
        let mid_chain = vertex_cost(&c, (8, 16), &local, 16, None);

        assert_eq!(
            delegated.compute_ms,
            10.0 * 16.0 * ASSUMED_FORWARD_PASSES,
            "the whole-model vertex must use the delegated coefficient"
        );
        assert_eq!(
            mid_chain.compute_ms,
            100.0 * 8.0 * ASSUMED_FORWARD_PASSES,
            "the mid-chain vertex must use the mid-chain coefficient"
        );
    }

    /// Earning a delegated sample must actually change the price. Until one
    /// exists the mid-chain figure stands in as an upper bound — deliberately,
    /// since dropping it would re-price a known-slow peer at the unknown prior
    /// — and the first delegated request replaces it with the right-shaped
    /// number. Without this the coefficient would be collected and ignored,
    /// which is the state this fix ends.
    #[test]
    fn a_delegated_sample_corrects_the_mid_chain_upper_bound() {
        let local = NodeId([9u8; 32]);
        // The live RTX 4050 shape: a mid-chain observation an order of
        // magnitude worse than what the card actually delivers delegated.
        let mut c = cand(2, vec![(0, 16)], 500, 0.0, true, true, 20.0);
        c.observed_latency_ms_per_layer = Some(1063.0);

        c.observed_delegated_ms_per_layer = None;
        let bounded = vertex_cost(&c, (0, 16), &local, 16, None);
        assert_eq!(
            bounded.compute_ms,
            1063.0 * 16.0 * ASSUMED_FORWARD_PASSES,
            "with no delegated sample the mid-chain figure stands in"
        );

        c.observed_delegated_ms_per_layer = Some(60.0);
        let corrected = vertex_cost(&c, (0, 16), &local, 16, None);
        assert_eq!(
            corrected.compute_ms,
            60.0 * 16.0 * ASSUMED_FORWARD_PASSES,
            "a delegated sample must take over from the upper bound"
        );
        assert!(
            corrected.total() < bounded.total(),
            "correcting the overcharge must make delegation cheaper: {} vs {}",
            corrected.total(),
            bounded.total()
        );
    }

    /// A path that loses replies must cost more, in proportion to how often it
    /// loses them — and a reliable or unmeasured path must cost exactly what it
    /// did before.
    ///
    /// This is the deliberate replacement for an accident. A truncated stream
    /// used to poison the peer's SPEED figure, which was wrong about why (a
    /// network fault recorded as slow hardware) but right about where not to
    /// send work. Removing the mis-attribution removed the avoidance with it.
    #[test]
    fn a_lossy_path_costs_more_in_proportion_to_its_losses() {
        let local = NodeId([9u8; 32]);
        let mut reliable = cand(2, vec![(0, 16)], 20, 0.0, true, true, 5.0);
        reliable.expected_attempts = 1.0;
        let baseline = vertex_cost(&reliable, (0, 16), &local, 16, None).total();

        // Half the replies arrive whole: two attempts per usable answer.
        let mut lossy = reliable.clone();
        lossy.expected_attempts = 2.0;
        let doubled = vertex_cost(&lossy, (0, 16), &local, 16, None).total();
        assert_eq!(
            doubled,
            baseline * 2.0,
            "a path delivering half the replies must cost twice as much"
        );

        // The measured case: 3 tokens of 60 arriving, clamped at 20x.
        let mut terrible = reliable.clone();
        terrible.expected_attempts = 20.0;
        assert_eq!(
            vertex_cost(&terrible, (0, 16), &local, 16, None).total(),
            baseline * 20.0
        );
    }

    /// A nonsensical multiplier must not corrupt the route. Below 1.0 would
    /// make a lossy peer CHEAPER than a perfect one, which is the opposite of
    /// the point, and a non-finite value would poison the whole DP.
    #[test]
    fn an_impossible_reliability_figure_is_ignored() {
        let local = NodeId([9u8; 32]);
        let mut c = cand(2, vec![(0, 16)], 20, 0.0, true, true, 5.0);
        c.expected_attempts = 1.0;
        let baseline = vertex_cost(&c, (0, 16), &local, 16, None).total();

        for bad in [0.0f32, 0.5, -3.0, f32::NAN, f32::INFINITY] {
            c.expected_attempts = bad;
            let got = vertex_cost(&c, (0, 16), &local, 16, None).total();
            assert_eq!(got, baseline, "multiplier {bad} must be ignored, got {got}");
        }
    }

    /// End to end: a fast peer on a path that eats most of its replies must
    /// lose to a slower peer that actually delivers. This is the live case —
    /// an RTX 4050 returning 3 tokens of 60 while a LAN CPU returned all of
    /// them.
    #[test]
    fn a_reliable_slow_peer_beats_a_fast_one_that_loses_replies() {
        let local = NodeId([1u8; 32]);
        // Fast, distant, and losing 95% of replies.
        let mut fast_lossy = cand(2, vec![(0, 16)], 500, 0.0, true, true, 20.0);
        fast_lossy.expected_attempts = 20.0;
        // A quarter the throughput, on the LAN, delivering everything.
        let mut slow_reliable = cand(3, vec![(0, 16)], 1, 0.0, true, true, 5.0);
        slow_reliable.expected_attempts = 1.0;

        let segs = route_shortest_path(
            16,
            &[fast_lossy, slow_reliable],
            &local,
            false,
            false,
            CapacityBound::Everyone,
            None,
        )
        .expect("a route must exist");
        assert_eq!(segs.len(), 1);
        assert_eq!(
            segs[0].node_id,
            NodeId([3u8; 32]),
            "a peer that delivers must beat a faster one that does not"
        );
    }

    /// The local node carries no network term wherever it sits in the chain.
    #[test]
    fn the_local_node_never_pays_network() {
        let local = NodeId([1u8; 32]);
        let mut c = cand(1, vec![(0, 16)], 50, 0.0, true, true, 0.0);
        c.node_id = local.clone();
        assert_eq!(vertex_cost(&c, (0, 8), &local, 16, None).network_ms, 0.0);
        assert_eq!(vertex_cost(&c, (8, 16), &local, 16, None).network_ms, 0.0);
    }

    /// With the per-token term in place, a split onto a peer that is only
    /// slightly faster must NOT be chosen — the round trips outweigh it. This is
    /// the regression the live measurement exposed.
    #[test]
    fn a_marginal_speedup_does_not_justify_per_token_round_trips() {
        let local = NodeId([1u8; 32]);
        // Remote is somewhat faster per layer but sits behind a real RTT.
        let remote = cand_with_obs(cand(2, vec![(0, 16)], 20, 0.0, true, true, 0.0), 8.0);
        let mut local_node = cand_with_obs(cand(1, vec![(0, 10)], 0, 0.0, true, false, 0.0), 10.0);
        local_node.node_id = local.clone();

        let segs = route_shortest_path(
            16,
            &[remote, local_node],
            &local,
            false,
            true,
            CapacityBound::Everyone,
            None,
        )
        .expect("route");
        assert_eq!(
            segs.len(),
            1,
            "a marginal per-layer gain must not buy a per-token boundary: {segs:?}"
        );
    }

    /// External report 2026-07-27, Finding 4: `encrypted_pipeline = true` could
    /// not assemble a pipeline in EITHER tested topology, including the nominal
    /// boomerang (local holds first and last, peer holds the middle).
    ///
    /// It is the same root cause as the whole-model monopolisation above.
    /// Encryption forces source and sink to be local, so the middle must come
    /// from a peer — but a peer holding the ENTIRE model has only the vertex
    /// (0, N), which can be neither a middle segment nor (being remote) a source
    /// or sink. With ranges indivisible there is no chain at all.
    #[test]
    fn encrypted_boomerang_is_unroutable_without_partial_ranges() {
        let local = NodeId([1u8; 32]);
        // Local holds the head and the tail, not the middle.
        let mut head = cand(1, vec![(0, 3)], 0, 0.0, true, false, 0.0);
        head.node_id = local.clone();
        let mut tail = cand(1, vec![(21, 28)], 0, 0.0, false, true, 0.0);
        tail.node_id = local.clone();
        // A peer holds the whole model.
        let peer = cand(2, vec![(0, 28)], 5, 0.0, true, true, 0.0);

        let cands = vec![head, tail, peer];
        assert!(
            route_shortest_path(
                28,
                &cands,
                &local,
                true,
                false,
                CapacityBound::Everyone,
                None
            )
            .is_err(),
            "reproduces the reported failure: no route with ranges indivisible"
        );

        // And the fix: let the peer serve part of its range.
        let segs = route_shortest_path(
            28,
            &cands,
            &local,
            true,
            true,
            CapacityBound::Everyone,
            None,
        )
        .expect("partial ranges must make the boomerang routable");
        assert_eq!(
            segs.len(),
            3,
            "expected local head, peer middle, local tail: {segs:?}"
        );
        assert_eq!(segs[0].node_id, local);
        assert_eq!(segs[0].layer_range, (0, 3));
        assert_ne!(segs[1].node_id, local, "the middle must be the peer");
        assert_eq!(segs[1].layer_range, (3, 21));
        assert_eq!(segs[2].node_id, local);
        assert_eq!(segs[2].layer_range, (21, 28));
    }

    /// Does encrypted_pipeline work when a peer holds EXACTLY the middle range?
    #[test]
    fn encrypted_boomerang_routes_when_a_peer_holds_exactly_the_middle() {
        let local = NodeId([1u8; 32]);
        let mut head = cand(1, vec![(0, 3)], 0, 0.0, true, false, 0.0);
        head.node_id = local.clone();
        let mut tail = cand(1, vec![(21, 28)], 0, 0.0, false, true, 0.0);
        tail.node_id = local.clone();
        // Peer holds ONLY the middle — the aligned case.
        let peer = cand(2, vec![(3, 21)], 5, 0.0, false, false, 0.0);

        let segs = route_shortest_path(
            28,
            &[head, tail, peer],
            &local,
            true,
            false,
            CapacityBound::Everyone,
            None,
        )
        .expect("aligned middle must route with partial ranges OFF");
        assert_eq!(segs.len(), 3, "{segs:?}");
        assert_eq!(segs[0].layer_range, (0, 3));
        assert_eq!(segs[1].layer_range, (3, 21));
        assert_ne!(segs[1].node_id, local);
        assert_eq!(segs[2].layer_range, (21, 28));
    }

    /// The tester's Topology B, which is what the scheduler now enables partial
    /// ranges for automatically: a valid boomerang where the only peer holds a
    /// SUPERSET of the middle. Encrypted pipelines are multi-segment by
    /// construction, so allowing a partial range costs nothing they were not
    /// already paying.
    #[test]
    fn encrypted_boomerang_routes_against_a_whole_model_peer() {
        let local = NodeId([1u8; 32]);
        let mut head = cand(1, vec![(0, 3)], 0, 0.0, true, false, 0.0);
        head.node_id = local.clone();
        let mut tail = cand(1, vec![(21, 28)], 0, 0.0, false, true, 0.0);
        tail.node_id = local.clone();
        let whole_model_peer = cand(2, vec![(0, 28)], 5, 0.0, true, true, 0.0);

        let segs = route_shortest_path(
            28,
            &[head, tail, whole_model_peer],
            &local,
            true,
            true,
            CapacityBound::Everyone,
            None,
        )
        .expect("must route: this is the topology encryption is designed for");
        assert_eq!(segs.len(), 3, "{segs:?}");
        assert_eq!(segs[0].node_id, local, "first segment must stay local");
        assert_ne!(segs[1].node_id, local, "middle must be the peer");
        assert_eq!(segs[2].node_id, local, "last segment must stay local");
        // The privacy guarantee: the peer never sees layer 0 or the final layer.
        assert!(segs[1].layer_range.0 > 0 && segs[1].layer_range.1 < 28);
    }

    /// Gotcha #481. The boomerang as PRODUCTION builds it: `gather_candidates`
    /// emits ONE candidate per node with its ranges merged, so the local node
    /// is a single entry that has to supply both ends. The sibling test above
    /// splits it into two entries, which gives them two `cand_idx` values and
    /// so two different bits — sidestepping the "a capped candidate appears at
    /// most once" rule entirely.
    ///
    /// That rule is right about a REMOTE node (appearing twice means the
    /// activations leave and come back, paying its hop twice) and wrong about
    /// this one: the local node pays no hop, and prompt privacy REQUIRES it at
    /// both ends. Since #452 gave the local node a capacity bound, it became a
    /// capped candidate — so the constrained pass could no longer route the
    /// default privacy shape at all, and every such request fell through to the
    /// relaxed pass, which drops the memory bound for EVERY peer.
    #[test]
    fn the_local_node_may_hold_both_ends_of_a_boomerang_while_capped() {
        let local = NodeId([1u8; 32]);
        // A slow processor beside a fast card: the shape the boomerang exists
        // for, and the only one where an all-local chain is NOT the answer.
        let mut me = cand(1, vec![(0, 28)], 0, 0.0, true, true, 0.5);
        me.node_id = local.clone();
        // The bound #452 introduced. Comfortably more than the two layers the
        // two ends actually need.
        me.max_hostable_layers = Some(28);
        let peer = cand(2, vec![(0, 28)], 5, 0.0, true, true, 60.0);

        // THE CONTROL, and it is the whole point: the identical fixture with
        // the cap removed routes as a boomerang. So the cap — not the cost
        // model — is what decides, which is exactly the mechanism claim.
        let mut uncapped = me.clone();
        uncapped.max_hostable_layers = None;
        let control = route_shortest_path(
            28,
            &[uncapped, peer.clone()],
            &local,
            true,
            true,
            CapacityBound::Everyone,
            None,
        )
        .expect("uncapped, this topology routes as a boomerang");
        assert_eq!(
            control.len(),
            3,
            "control: an uncapped local node uses the fast peer: {control:?}"
        );

        let segs = route_shortest_path(
            28,
            &[me, peer],
            &local,
            true,
            true,
            CapacityBound::Everyone,
            None,
        )
        .expect("the constrained pass must route the shape privacy asks for");
        assert_eq!(segs.len(), 3, "{segs:?}");
        assert_eq!(segs[0].node_id, local);
        assert_ne!(segs[1].node_id, local);
        assert_eq!(segs[2].node_id, local);
    }

    /// Exempting the local node from "appears at most once" must not exempt it
    /// from its memory bound — the summed span is checked after
    /// reconstruction, where it can actually be measured.
    #[test]
    fn the_local_nodes_segments_are_still_summed_against_its_bound() {
        let local = NodeId([1u8; 32]);
        let mut me = cand(1, vec![(0, 28)], 0, 0.0, true, true, 0.5);
        me.node_id = local.clone();
        let peer = cand(2, vec![(0, 28)], 5, 0.0, true, true, 60.0);

        // Room for both ends: routes.
        let mut fits = me.clone();
        fits.max_hostable_layers = Some(2);
        assert_eq!(
            route_shortest_path(
                28,
                &[fits, peer.clone()],
                &local,
                true,
                true,
                CapacityBound::Everyone,
                None
            )
            .expect("two one-layer ends fit a bound of two")
            .len(),
            3
        );

        // Room for one end only: the constrained pass must refuse rather than
        // hand this node more than it can hold, leaving the relaxed pass to
        // decide — the same backstop every other capacity refusal here uses.
        let mut too_small = me;
        too_small.max_hostable_layers = Some(1);
        let routed = route_shortest_path(
            28,
            &[too_small, peer],
            &local,
            true,
            true,
            CapacityBound::Everyone,
            None,
        );
        match routed {
            Err(_) => {}
            Ok(segs) => {
                let ours: u32 = segs
                    .iter()
                    .filter(|s| s.node_id == local)
                    .map(|s| s.layer_range.1 - s.layer_range.0)
                    .sum();
                assert!(
                    ours <= 1,
                    "this node took {ours} layers against a bound of 1"
                );
            }
        }
    }

    /// Report #028: a peer is not handed a segment its OWN advertised figure
    /// refuses while a route that respects every peer's figure exists.
    ///
    /// The live shape, 2026-09-09: a coordinator planning `qwen2.5-14b` put
    /// layers 0-29 — about 5526 MB of weights — on a peer advertising a
    /// 4096 MB budget, twice in eleven minutes, and that peer refused both
    /// times quoting the very number it had been advertising all along.
    ///
    /// The rung under test is [`CapacityBound::PeersAtFaceValue`]. Without it
    /// the ladder steps straight from the margined bound to no bound at all,
    /// and the search then picks the CHEAPEST placement — which is the peer
    /// that cannot hold it. Deleting that rung from `assemble_pipeline_for`
    /// turns this test red.
    #[test]
    fn a_peer_is_not_handed_more_than_it_says_it_can_hold_while_a_route_exists() {
        let local = NodeId([1u8; 32]);
        // Holds nothing: this request has to leave the node.
        let mut me = cand(1, vec![], 0, 0.0, false, false, 4.0);
        me.node_id = local.clone();

        // Cheap and close, but its own figure covers 9 of the 48 layers. This
        // is the peer an unbounded search picks, and the one that refuses.
        let mut cheap = cand(2, vec![(0, 48)], 5, 0.0, true, true, 50.0);
        cheap.max_hostable_layers = Some(8);
        cheap.max_hostable_layers_at_face_value = Some(9);

        // Slower and further away, but it can genuinely hold the model once the
        // safety margin is spent. The route we want.
        let mut roomy = cand(3, vec![(0, 48)], 60, 0.0, true, true, 5.0);
        roomy.max_hostable_layers = Some(20);
        roomy.max_hostable_layers_at_face_value = Some(48);

        let cands = [me, cheap.clone(), roomy.clone()];

        // Nobody fits with our margin on top, so the routine rung cannot answer.
        assert!(
            route_shortest_path(
                48,
                &cands,
                &local,
                false,
                true,
                CapacityBound::Everyone,
                None
            )
            .is_err(),
            "the margined bound should not find a route here"
        );

        // The rung under test: every peer taken at its word, and the answer is
        // the peer that can actually hold it.
        let segs = route_shortest_path(
            48,
            &cands,
            &local,
            false,
            true,
            CapacityBound::PeersAtFaceValue,
            None,
        )
        .expect("a route that respects every peer's own figure exists");

        for s in &segs {
            let span = s.layer_range.1 - s.layer_range.0;
            let face_value = cands
                .iter()
                .find(|c| c.node_id == s.node_id)
                .and_then(|c| c.max_hostable_layers_at_face_value);
            if let Some(k) = face_value {
                assert!(
                    span <= k,
                    "node {:?} was given {span} layers against its own figure of {k}: {segs:?}",
                    s.node_id
                );
            }
        }
        assert!(
            segs.iter().any(|s| s.node_id == roomy.node_id),
            "the peer that can hold the model must be the one used: {segs:?}"
        );

        // And the rung below still exists, because report #025 needs it: with
        // no route even at face value, a peer's self-report may not be the
        // thing that fails the request.
        let unbounded = route_shortest_path(
            48,
            &cands,
            &local,
            false,
            true,
            CapacityBound::PeersAtCeiling,
            None,
        )
        .expect("the unbounded rung still routes");
        assert!(
            !unbounded.is_empty(),
            "the last-resort rung must still produce a plan: {unbounded:?}"
        );
    }

    /// A tester's report, 2026-10-07 (v0.3.229): the one holder of a whole
    /// Qwen 3.5 9B — 6688 MB at its own admission — was a processor-only peer
    /// capped at 5200 MB, and it was handed the model anyway and refused it
    /// 8.8 s later from another continent. The last peer rung held peers to
    /// NOTHING. It now holds them to what they could EVER hold
    /// (`max_hostable_layers_at_ceiling`), on every rung, so a range past that
    /// is not planned at all — and #025's rescue, a CURRENT figure below what
    /// admission will grant, still routes.
    #[test]
    fn a_peer_is_never_handed_more_than_it_could_ever_hold() {
        let local = NodeId([1u8; 32]);
        let mut me = cand(1, vec![], 0, 0.0, false, false, 4.0);
        me.node_id = local.clone();
        let rungs = [
            CapacityBound::Everyone,
            CapacityBound::PeersAtFaceValue,
            CapacityBound::PeersAtCeiling,
            CapacityBound::LocalUnbounded,
        ];
        let route = |cands: &[NodeCandidate], rung| {
            route_shortest_path(32, cands, &local, false, true, rung, None)
        };

        // The report's shape: the only holder, short now AND for ever.
        let mut capped = cand(2, vec![(0, 32)], 5, 0.0, true, true, 50.0);
        capped.max_hostable_layers = Some(20);
        capped.max_hostable_layers_at_face_value = Some(24);
        capped.max_hostable_layers_at_ceiling = Some(25);
        for rung in rungs {
            assert!(
                route(&[me.clone(), capped.clone()], rung).is_err(),
                "{rung:?} planned 32 layers onto a peer that could only ever hold 25"
            );
        }

        // Its current figure unknown — never "no room" — but its ceiling known:
        // the ceiling still holds on the routine rungs too.
        let mut unknown_now = capped.clone();
        unknown_now.max_hostable_layers = None;
        unknown_now.max_hostable_layers_at_face_value = None;
        for rung in rungs {
            assert!(
                route(&[me.clone(), unknown_now.clone()], rung).is_err(),
                "{rung:?} planned past the ceiling of a peer whose current room is unknown"
            );
        }

        // #025's rescue: short NOW (an idle model admission will reclaim, a
        // stale reading), but able to hold the whole model. Still routed.
        let mut short_now = capped.clone();
        short_now.max_hostable_layers_at_ceiling = Some(32);
        let rescued = route(
            &[me.clone(), short_now.clone()],
            CapacityBound::PeersAtCeiling,
        )
        .expect("a peer short only of what it can reclaim is still the route");
        assert!(
            rescued.iter().all(|s| s.node_id == short_now.node_id),
            "{rescued:?}"
        );

        // Null control: a peer that advertises no ceiling (older than
        // v0.3.230) is unbounded on the last rungs, exactly as before.
        let mut older = capped.clone();
        older.max_hostable_layers_at_ceiling = None;
        assert!(route(&[me, older], CapacityBound::PeersAtCeiling).is_ok());
    }

    /// A 70B-shaped model's weights: 80 layers of 500 MB, a 564 MB token table
    /// and an 822 MB output head — as a peer's bounds see it, every layer at
    /// the file's average (517 MB).
    fn seventy_b_range_weights() -> crate::inference::process_pool::RangeWeights {
        range_weights_of(80, 564, 822)
    }

    /// A model of `layers` layers of 500 MB, its token table and output head
    /// `table_mb` and `head_mb`, weighed for a processor.
    fn range_weights_of(
        layers: u32,
        table_mb: u64,
        head_mb: u64,
    ) -> crate::inference::process_pool::RangeWeights {
        const MB: u64 = 1_048_576;
        let names: Vec<String> = (0..layers)
            .map(|i| format!("blk.{i}.ffn_down.weight"))
            .collect();
        let mut tensors: Vec<(&str, u64)> = names.iter().map(|n| (n.as_str(), 500 * MB)).collect();
        tensors.push(("token_embd.weight", table_mb * MB));
        tensors.push(("output.weight", head_mb * MB));
        let total: u64 = tensors.iter().map(|(_, b)| b).sum();
        crate::inference::process_pool::RangeWeights {
            weights: std::sync::Arc::new(
                crate::inference::process_pool::ModelWeights::of(&tensors).expect("layers named"),
            ),
            num_layers: layers,
            average_bytes: total / u64::from(layers),
            layer_price_bytes: total / u64::from(layers),
            on_card: false,
        }
    }

    /// Field report #039 (2026-10-26, v0.3.254): a 70B was planned layers
    /// 73-80 onto a peer whose budget held 7 of its AVERAGE layers, and the
    /// peer refused up front — "needs about 4387 MB but this node's budget
    /// allows 4096 MB". The average spreads the 822 MB output head over all 80
    /// layers; the tail loads it whole. Weighed as what it loads, the tail
    /// that fits is 75-80, and the plan gives the peer that.
    #[test]
    fn a_range_ending_the_model_is_weighed_with_its_output_head() {
        let local = NodeId([1u8; 32]);
        let mut me = cand(1, vec![], 0, 0.0, false, false, 4.0);
        me.node_id = local.clone();
        // Holds the whole model, room for 76 average layers.
        let mut most = cand(2, vec![(0, 80)], 5, 0.0, true, true, 10.0);
        most.max_hostable_layers = Some(76);
        most.max_hostable_layers_at_face_value = Some(76);
        // Holds the last ten, faster, room for 7 average layers.
        let mut tail = cand(3, vec![(70, 80)], 5, 0.0, false, true, 100.0);
        tail.max_hostable_layers = Some(7);
        tail.max_hostable_layers_at_face_value = Some(7);
        tail.max_hostable_layers_at_ceiling = Some(7);
        let plan = |tail: &NodeCandidate, weighed: bool| {
            let (mut most, mut tail) = (most.clone(), tail.clone());
            if weighed {
                most.range_weights = Some(seventy_b_range_weights());
                tail.range_weights = Some(seventy_b_range_weights());
            }
            route_shortest_path(
                80,
                &[me.clone(), most, tail.clone()],
                &local,
                false,
                true,
                CapacityBound::Everyone,
                None,
            )
            .expect("a route fits")
            .into_iter()
            .find(|s| s.node_id == tail.node_id)
            .expect("the faster peer takes the tail")
            .layer_range
        };

        // Null control: at the average, the tail it is given is 7 layers, the
        // output head on top — the refused shape.
        assert_eq!(plan(&tail, false), (73, 80));
        // Weighed: 5 layers and the head, 3,322 MB, inside its 7 × 517 MB.
        assert_eq!(plan(&tail, true), (75, 80));
        // Where it holds exactly 73-80, a declared boundary, the range itself
        // is refused by its charge, not only left without a split point.
        tail.available_ranges = vec![(73, 80)];
        assert_eq!(plan(&tail, true), (75, 80));

        // And the charge itself: a tail costs it about a layer and a half more
        // than its width, the whole model nothing more.
        let w = seventy_b_range_weights();
        assert!((1.3..1.6).contains(&w.excess_layers((75, 80), &[])));
        assert!(w.excess_layers((0, 80), &[]).abs() < 0.01);
        assert!(w.excess_layers((20, 40), &[]) < 0.0);
    }

    /// **A range a peer has LOADED costs its width in its total** (pre-release
    /// sweep of v0.3.256). A warm peer's total counts each layer it has loaded
    /// as one, its output head already paid (`PeerResidency::Layers`, resident
    /// plus extra), so every reader of a total weighs a range beside what the
    /// peer holds, as the search's own charge does. Priced as if it held
    /// nothing, a peer holding 73-80 with no room to spare was charged 9 of
    /// its 7 for the tail it had loaded: no standby from it, its plan read as
    /// past its offer (a later refusal then said retrying could not help), and
    /// greedy cut its own range short.
    #[test]
    fn a_range_a_peer_has_loaded_costs_its_width_in_its_total() {
        let local = NodeId([1u8; 32]);
        let mut tail = cand(3, vec![(70, 80)], 5, 0.0, false, true, 100.0);
        tail.max_hostable_layers = Some(7);
        tail.max_hostable_layers_at_face_value = Some(7);
        tail.range_weights = Some(seventy_b_range_weights());
        tail.held_ranges = vec![held((73, 80), 7)];
        let on = |c: &NodeCandidate, range| PipelineSegment {
            node_id: c.node_id.clone(),
            shard_id: ShardId {
                model_id: ModelId("test".into()),
                index: 0,
            },
            layer_range: range,
            fresh_slice: false,
        };
        let readers = |c: &NodeCandidate| {
            (
                c.width_in_bound((73, 80)),
                crate::inference::scheduler::standby_has_room(
                    c.max_hostable_layers,
                    0,
                    c.width_in_bound((73, 80)),
                ),
                crate::inference::scheduler::plan_exceeds_offered_memory(
                    &[on(c, (73, 80))],
                    std::slice::from_ref(c),
                    &local,
                ),
                c.furthest_end_in_bound(73, 80, 7),
            )
        };
        // Loaded: its width, a standby for it, inside its offer, greedy's
        // whole run.
        assert_eq!(readers(&tail), (7, true, false, 80));
        // Null control: the same peer with nothing loaded pays the head — the
        // price every reader of a total gave the range it held.
        let mut cold = tail.clone();
        cold.held_ranges.clear();
        assert_eq!(readers(&cold), (9, false, true, 79));
        // Past what it holds, the new layers still pay their own weights:
        // 70-80 in place of 73-80 adds three middle layers, no second head.
        assert_eq!(tail.width_in_bound((70, 80)), 10);
        assert_eq!(cold.width_in_bound((70, 80)), 12);
    }

    /// **This node's range ending the model is weighed with its output head
    /// too** (#376, 2026-12-16 06:22Z: a re-plan gave this node a 27B's last
    /// layer on room for 2 beside the 21 it held, and its loader refused the
    /// 1,405 MB that layer and the head needed, after a peer had loaded its own
    /// part for 57 s). The 70B's shape: this node has 0-20 loaded and room for
    /// 2 more of the average layers; a peer holds 20-78 with room for them all;
    /// only this node holds 78-80.
    #[test]
    fn this_nodes_range_ending_the_model_is_weighed_with_its_output_head() {
        let local = NodeId([1u8; 32]);
        let mut me = cand(1, vec![(0, 80)], 0, 0.0, true, true, 50.0);
        me.node_id = local.clone();
        me.held_ranges = vec![held((0, 20), 0)];
        me.max_hostable_layers = Some(2);
        me.max_hostable_layers_at_face_value = Some(2);
        let mut mid = cand(2, vec![(20, 78)], 5, 0.0, false, false, 50.0);
        mid.max_hostable_layers = Some(58);
        mid.max_hostable_layers_at_face_value = Some(58);
        mid.max_hostable_layers_at_ceiling = Some(58);
        let mut weighed = me.clone();
        weighed.range_weights = Some(seventy_b_range_weights());
        let plan = |me: &NodeCandidate| {
            route_shortest_path(
                80,
                &[me.clone(), mid.clone()],
                &local,
                false,
                true,
                CapacityBound::Everyone,
                None,
            )
        };
        // Null control: at the average the tail is this node's — two layers
        // and the 822 MB head on room for two.
        let at_average = plan(&me).expect("at the average a route fits");
        assert!(
            at_average
                .iter()
                .any(|s| s.node_id == local && s.layer_range == (78, 80)),
            "{at_average:?}"
        );
        // Weighed, the tail costs this node about 3.5 of its 2: no route on
        // this rung, and its loader is not handed a range it would refuse.
        assert!(plan(&weighed).is_err());
        assert_eq!(weighed.charge_in_bound((78, 80), &local), 4);
        assert_eq!(weighed.charge_in_bound((20, 22), &local), 2);
        assert_eq!(weighed.charge_in_bound((0, 20), &local), 0, "held: nothing");
        assert_eq!(me.charge_in_bound((78, 80), &local), 2);
    }

    /// **A SECOND local run is weighed as it loads too** (2026-12-18, the #574
    /// field A/B). The fresh-run allowance lets a vertex past the filter that
    /// weighs the output head, and a chain giving this node two runs is then
    /// held to its card's room in layers ADDED — which counted the tail in
    /// bare layers. Qwen3.8-27B was planned `[0,21)` (held) plus `[63,64)` on
    /// an 8 GB card with room for 3 more layers; the tail loads 1 layer and a
    /// 994 MB head, the loader refused it mid-request ("1405 MB more than
    /// this node has left"), and the re-plan collided with the first
    /// attempt's caches on the far computer: 503 after 11 s.
    #[test]
    fn a_second_local_run_ending_the_model_is_weighed_with_its_output_head() {
        let local = NodeId([1u8; 32]);
        let mut me = cand(1, vec![(0, 80)], 0, 0.0, true, true, 50.0);
        me.node_id = local.clone();
        me.held_ranges = vec![held((0, 20), 0)];
        me.max_hostable_layers = Some(2);
        me.max_hostable_layers_at_face_value = Some(2);
        // A fresh worker could take one wide run: the allowance that let the
        // tail's vertex past the filter.
        me.fresh_run_layers = Some(60);
        let mut mid = cand(2, vec![(20, 78)], 5, 0.0, false, false, 50.0);
        mid.max_hostable_layers = Some(58);
        mid.max_hostable_layers_at_face_value = Some(58);
        mid.max_hostable_layers_at_ceiling = Some(58);
        let mut weighed = me.clone();
        weighed.range_weights = Some(seventy_b_range_weights());
        let plan = |me: &NodeCandidate| {
            route_shortest_path(
                80,
                &[me.clone(), mid.clone()],
                &local,
                false,
                true,
                CapacityBound::Everyone,
                None,
            )
        };
        // Null control: at the average the tail is this node's second run.
        let at_average = plan(&me).expect("at the average a route fits");
        assert!(
            at_average
                .iter()
                .any(|s| s.node_id == local && s.layer_range == (78, 80)),
            "{at_average:?}"
        );
        // Weighed, the second run costs about 3.5 of the card's 2: no route on
        // this rung, as with one run, and the loader is not handed it.
        let weighed_plan = plan(&weighed);
        assert!(
            weighed_plan.is_err(),
            "a second run ending the model is weighed with its head: {weighed_plan:?}"
        );
    }

    /// **A peer's primary uses up its total as it loads** (FUTURE_WORK #354
    /// (a)). `find_standbys` checked each standby at what it loads but seeded
    /// its tally with the primaries' bare widths, so a peer whose cold tail
    /// 73-80 weighs 9 of its total of 10 — the output head — was counted 7,
    /// and named the standby for two more layers it had no room for.
    #[test]
    fn a_peers_primary_is_committed_as_it_loads() {
        let local = NodeId([1u8; 32]);
        let mut tail = cand(3, vec![(60, 80)], 5, 0.0, false, true, 100.0);
        tail.max_hostable_layers = Some(10);
        tail.max_hostable_layers_at_face_value = Some(10);
        tail.range_weights = Some(seventy_b_range_weights());
        let primary = PipelineSegment {
            node_id: tail.node_id.clone(),
            shard_id: ShardId {
                model_id: ModelId("test".into()),
                index: 0,
            },
            layer_range: (73, 80),
            fresh_slice: false,
        };
        let committed = crate::inference::scheduler::primary_layer_commitments(
            &[primary],
            std::slice::from_ref(&tail),
            &local,
        );
        assert_eq!(committed[&tail.node_id], 9, "the tail and its head");
        assert_eq!(tail.charge_in_bound((60, 62), &local), 2);
        assert!(!crate::inference::scheduler::standby_has_room(
            tail.max_hostable_layers,
            committed[&tail.node_id],
            tail.charge_in_bound((60, 62), &local),
        ));
    }

    /// **A pass that holds a peer to its ceiling can cut its range there**
    /// (FUTURE_WORK #350, request `c2cde5c3`, 2026-10-25). The re-plan after
    /// two up-front refusals, with the live node's card full: this node's
    /// worker held 0-13 (room for nothing new), the AU peer at most 44 layers
    /// (its refusal), Proxmox 6, the Mac 23 with holes in what it holds. A
    /// route existed — 0-13 here, AU 13-57, Proxmox 57-63, Mac 63-80 — but
    /// the capacity points were cut at each peer's CURRENT figure (AU's 40,
    /// so 53) on every pass, so the one pass allowed AU 44 layers could not
    /// propose them, found no route, and the request failed "short of memory".
    #[test]
    fn a_pass_holding_a_peer_to_its_ceiling_can_cut_its_range_there() {
        let local = NodeId([1u8; 32]);
        let mut me = cand(1, vec![(0, 28)], 0, 1.0, true, false, 56.0);
        me.node_id = local.clone();
        me.has_gpu = true;
        me.max_hostable_layers = Some(0);
        me.max_hostable_layers_at_face_value = Some(0);
        me.held_ranges = vec![held((0, 13), 13)];
        let mut au = cand(2, vec![(13, 73)], 417, 0.0, false, false, 45.0);
        au.max_hostable_layers = Some(40);
        au.max_hostable_layers_at_face_value = Some(40);
        au.max_hostable_layers_at_ceiling = Some(44);
        let mut proxmox = cand(3, vec![(28, 80)], 3, 1.0, false, true, 3.9);
        proxmox.max_hostable_layers = Some(6);
        proxmox.max_hostable_layers_at_face_value = Some(6);
        proxmox.max_hostable_layers_at_ceiling = Some(6);
        let mut mac = cand(
            4,
            vec![(0, 24), (27, 59), (61, 62), (63, 80)],
            323,
            0.0,
            true,
            true,
            13.1,
        );
        mac.max_hostable_layers = Some(10);
        mac.max_hostable_layers_at_face_value = Some(10);
        mac.max_hostable_layers_at_ceiling = Some(23);
        let candidates = [me, au.clone(), proxmox.clone(), mac.clone()];
        let route = |capacity: CapacityBound| {
            route_shortest_path(80, &candidates, &local, false, false, capacity, Some(20))
        };

        // The peers' own figures leave no route: 13 held + 40 + 6 + 10 = 69.
        assert!(route(CapacityBound::PeersAtFaceValue).is_err());
        let segs = route(CapacityBound::PeersAtCeiling)
            .expect("the held 0-13 and the peers' ceilings make a route");
        let mut covered = 0;
        for s in &segs {
            assert_eq!(s.layer_range.0, covered, "contiguous: {segs:?}");
            covered = s.layer_range.1;
        }
        assert_eq!(covered, 80);
        // This node reuses what it holds and loads nothing new.
        let mine: Vec<_> = segs.iter().filter(|s| s.node_id == local).collect();
        assert_eq!(mine.len(), 1, "{segs:?}");
        assert_eq!(mine[0].layer_range, (0, 13));
        // And no peer is handed past its ceiling.
        for (peer, ceiling) in [(&au, 44), (&proxmox, 6), (&mac, 23)] {
            let given: u32 = segs
                .iter()
                .filter(|s| s.node_id == peer.node_id)
                .map(|s| s.layer_range.1 - s.layer_range.0)
                .sum();
            assert!(given <= ceiling, "{given} > {ceiling}: {segs:?}");
        }
    }

    /// How many separate runs of layers `segs` hands `node` — adjacent segments
    /// merged, as `merge_contiguous` merges them — and how many layers in all.
    fn runs_and_layers(segs: &[PipelineSegment], node: &NodeId) -> (usize, u32) {
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for s in segs.iter().filter(|s| &s.node_id == node) {
            match runs.last_mut() {
                Some(last) if last.1 == s.layer_range.0 => last.1 = s.layer_range.1,
                _ => runs.push(s.layer_range),
            }
        }
        (runs.len(), runs.iter().map(|r| r.1 - r.0).sum())
    }

    /// **The split a fresh worker would make is ONE run's** (2026-10-08). A
    /// tester's 12 GB card held 28 of a 30B's 34 parts in two stretches. Its
    /// bound was the split's width — the whole model — so the search handed it
    /// both stretches; the second had to GROW the worker the first had spawned,
    /// on a card that split had filled, and every request was refused.
    ///
    /// Here this node holds [0..20) and [25..35) and is ten times cheaper per
    /// layer than the peer holding everything; its card can add 4 layers to a
    /// running worker, a fresh one would split all 40. (The second stretch
    /// stops short of the model's end: the two ENDS on a fresh worker are the
    /// one two-run shape a spawn leaves room for, #481 (5) —
    /// `a_fresh_worker_takes_the_models_two_ends`.)
    #[test]
    fn the_split_a_fresh_worker_would_make_covers_one_local_run() {
        let local = NodeId([1u8; 32]);
        let mut me = cand(1, vec![(0, 20), (25, 35)], 0, 0.0, true, true, 40.0);
        me.node_id = local.clone();
        let peer = cand(2, vec![(0, 40)], 30, 0.0, true, true, 4.0);
        let route = |me: &NodeCandidate| {
            route_shortest_path(
                40,
                &[me.clone(), peer.clone()],
                &local,
                false,
                true,
                CapacityBound::Everyone,
                None,
            )
            .expect("the peer covers everything")
        };

        // THE CONTROL — the bound as it was: the split's width as room for
        // any number of runs. Both stretches go here, 30 layers in two runs.
        let mut was = me.clone();
        was.max_hostable_layers = Some(40);
        assert_eq!(
            runs_and_layers(&route(&was), &local),
            (2, 30),
            "fixture: the old figure hands this node both stretches"
        );

        // Now: one run may use the split; a second would have to grow on the
        // card, which takes 4 layers in all.
        let mut now = me.clone();
        now.max_hostable_layers = Some(4);
        now.fresh_run_layers = Some(40);
        let segs = route(&now);
        let (runs, layers) = runs_and_layers(&segs, &local);
        assert_eq!(
            runs, 1,
            "one stretch, on the fresh worker's split: {segs:?}"
        );
        assert_eq!(layers, 20, "{segs:?}");

        // Without the split on offer it is the card's 4 layers and no more.
        let mut card_only = me;
        card_only.max_hostable_layers = Some(4);
        let (_, layers) = runs_and_layers(&route(&card_only), &local);
        assert!(layers <= 4, "{layers} layers against a card that adds 4");
    }

    /// **A fresh worker takes the model's two ENDS** (2026-12-19). Qwen3.8-27B:
    /// this node held `[0,21)` and the tail, Australia `[21,62)`, and only an
    /// Italian processor the tail beside us. Held to the card's 3 layers of
    /// room for a second run, the tail went to Italy and each round crossed
    /// three long links (code 2.69-2.79 tok/s); planned here, the spawn left
    /// the card room for it (#481 (5)) and the same split wrote 7.12.
    #[test]
    fn a_fresh_worker_takes_the_models_two_ends() {
        let local = NodeId([1u8; 32]);
        let mut me = cand(1, vec![(0, 20), (78, 80)], 0, 0.0, true, true, 50.0);
        me.node_id = local.clone();
        me.max_hostable_layers = Some(2);
        me.max_hostable_layers_at_face_value = Some(2);
        me.fresh_run_layers = Some(60);
        me.range_weights = Some(seventy_b_range_weights());
        let mut mid = cand(2, vec![(20, 78)], 130, 0.0, false, false, 50.0);
        mid.max_hostable_layers = Some(58);
        mid.max_hostable_layers_at_face_value = Some(58);
        mid.max_hostable_layers_at_ceiling = Some(58);
        let mut far = cand(3, vec![(60, 80)], 300, 0.0, false, true, 3.0);
        far.max_hostable_layers = Some(20);
        far.max_hostable_layers_at_face_value = Some(20);
        far.max_hostable_layers_at_ceiling = Some(20);
        let plan = |me: &NodeCandidate| {
            route_shortest_path(
                80,
                &[me.clone(), mid.clone(), far.clone()],
                &local,
                false,
                true,
                CapacityBound::Everyone,
                None,
            )
            .expect("the far processor covers the tail")
        };
        let tail_here = |segs: &[PipelineSegment]| {
            segs.iter()
                .any(|s| s.node_id == local && s.layer_range.1 == 80)
        };

        let segs = plan(&me);
        assert_eq!(runs_and_layers(&segs, &local), (2, 22), "{segs:?}");
        assert!(tail_here(&segs), "{segs:?}");
        assert!(segs.iter().all(|s| s.node_id != far.node_id), "{segs:?}");

        // A worker already resident grows on its card alone: the tail stays
        // off this node.
        let mut resident = me.clone();
        resident.held_ranges = vec![held((0, 20), 0)];
        let segs = plan(&resident);
        assert!(!tail_here(&segs), "{segs:?}");

        // Weighed as they load — the tail with its output head — both ends
        // must fit the fresh worker's width together.
        let mut narrow = me.clone();
        narrow.fresh_run_layers = Some(21);
        let segs = plan(&narrow);
        assert!(!tail_here(&segs), "{segs:?}");
    }

    /// The other half of the same allowance: a model too big for the card that
    /// this node holds WHOLE is still one run, so the split keeps it here rather
    /// than sending most of it through a slower peer (#129's case).
    #[test]
    fn a_whole_model_the_card_would_split_stays_one_local_run() {
        let local = NodeId([1u8; 32]);
        let mut me = cand(1, vec![(0, 32)], 0, 0.0, true, true, 40.0);
        me.node_id = local.clone();
        me.max_hostable_layers = Some(4);
        me.fresh_run_layers = Some(32);
        let peer = cand(2, vec![(0, 32)], 30, 0.0, true, true, 4.0);
        let segs = route_shortest_path(
            32,
            &[me, peer],
            &local,
            false,
            true,
            CapacityBound::Everyone,
            None,
        )
        .expect("routable");
        assert_eq!(runs_and_layers(&segs, &local), (1, 32), "{segs:?}");
    }

    /// **A fresh worker's run is a split point** (FUTURE_WORK #354 (b)). The
    /// vertex filter admits this node for any range up to `fresh_run_layers`,
    /// but split points were cut only at its room, so a vertex that wide
    /// existed only where another holder's boundary happened to fall. Here
    /// this node is ten times the peer's speed, its card adds 10 layers and a
    /// fresh worker's run takes 25; the peer holds 15-40 — so the plan stopped
    /// this node at the peer's 15 and gave the slow peer 25 layers, not 15.
    #[test]
    fn a_fresh_workers_run_is_a_split_point() {
        let local = NodeId([1u8; 32]);
        let mut me = cand(1, vec![(0, 40)], 0, 0.0, true, true, 40.0);
        me.node_id = local.clone();
        me.max_hostable_layers = Some(10);
        me.fresh_run_layers = Some(25);
        let peer = cand(2, vec![(15, 40)], 30, 0.0, true, true, 4.0);
        let segs = route_shortest_path(
            40,
            &[me, peer],
            &local,
            false,
            true,
            CapacityBound::Everyone,
            None,
        )
        .expect("routable");
        assert_eq!(runs_and_layers(&segs, &local), (1, 25), "{segs:?}");
    }

    /// **Once this node's conversation memory has refused a prompt, the re-plan
    /// counts the layers it already holds** (#263). A tester's node held 30 of
    /// a 48-layer model's layers; the prompt's cache did not fit beside them,
    /// and the re-plan — charging held layers nothing, since their weights cost
    /// nothing new — handed it the same 30 and failed the same way, twice.
    ///
    /// Here this node's worker holds [0..20) and [30..40), ten times cheaper a
    /// layer than the peer holding everything, with no room for a new layer.
    #[test]
    fn a_prompt_this_nodes_memory_refused_is_replanned_with_its_held_layers_counted() {
        let local = NodeId([1u8; 32]);
        let mut me = cand(1, vec![(0, 20), (30, 40)], 0, 0.0, true, true, 40.0);
        me.node_id = local.clone();
        me.held_ranges = vec![
            crate::inference::process_pool::HeldRange {
                range: (0, 20),
                releasable_layers: 0,
                serves_slices: false,
                card_layers: None,
            },
            crate::inference::process_pool::HeldRange {
                range: (30, 40),
                releasable_layers: 0,
                serves_slices: false,
                card_layers: None,
            },
        ];
        me.max_hostable_layers = Some(0);
        let peer = cand(2, vec![(0, 40)], 30, 0.0, true, true, 4.0);
        let route = |me: &NodeCandidate| {
            route_shortest_path(
                40,
                &[me.clone(), peer.clone()],
                &local,
                false,
                true,
                CapacityBound::Everyone,
                None,
            )
            .expect("the peer covers everything")
        };

        // THE CONTROL: held layers cost no new room, so every one of them is
        // planned here — the plan the refusal was of.
        assert_eq!(
            runs_and_layers(&route(&me), &local).1,
            30,
            "fixture: the held layers are planned here"
        );

        // After the refusal: room for 10 layers' caches, held or not.
        let mut refused = me.clone();
        refused.prompt_memory_refused = true;
        refused.max_hostable_layers = Some(10);
        let segs = route(&refused);
        let (_, layers) = runs_and_layers(&segs, &local);
        assert!(
            (1..=10).contains(&layers),
            "{layers} layers against a cache that holds 10: {segs:?}"
        );
    }

    /// Report #029: a route everyone can afford must be EXPRESSIBLE, not merely
    /// preferred once proposed.
    ///
    /// The live shape, 2026-09-09: a 48-layer model, four candidates that could
    /// hold 17, 9, 14 and 19 layers — 59 between them — and every one of them
    /// holding the whole model on disk, so the only declared boundaries were 0
    /// and 48. The search cut at the boomerang's own ends and handed 28 layers
    /// to a peer that could take 9; it refused, the retry produced the same two
    /// boundaries with a different peer, and the request failed. The node with
    /// 17 layers spare was fragmented into slivers of 1, 3 and 13.
    ///
    /// Capacity was consulted to CAP what each candidate was handed, which can
    /// only reject a range the search proposes — it cannot propose the one that
    /// would fit. So `CapacityBound::Everyone` had no route to find, and every
    /// rung refused in turn down to the one that binds nobody.
    #[test]
    fn a_route_everyone_can_afford_is_expressible_even_with_no_declared_boundary() {
        let local = NodeId([1u8; 32]);
        // Every candidate holds the whole model on disk, so `available_ranges`
        // offers no interior boundary at all — only capacity can.
        let mut me = cand(1, vec![(0, 48)], 0, 0.0, true, true, 4.0);
        me.node_id = local.clone();
        me.max_hostable_layers = Some(17);
        me.max_hostable_layers_at_face_value = Some(17);

        let mut small = cand(2, vec![(0, 48)], 10, 0.0, true, true, 6.0);
        small.max_hostable_layers = Some(9);
        small.max_hostable_layers_at_face_value = Some(9);

        let mut mid = cand(3, vec![(0, 48)], 12, 0.0, true, true, 6.0);
        mid.max_hostable_layers = Some(14);
        mid.max_hostable_layers_at_face_value = Some(14);

        let mut big = cand(4, vec![(0, 48)], 14, 0.0, true, true, 6.0);
        big.max_hostable_layers = Some(19);
        big.max_hostable_layers_at_face_value = Some(19);

        let cands = [me, small, mid, big];
        let segs = route_shortest_path(
            48,
            &cands,
            &local,
            false,
            true,
            CapacityBound::Everyone,
            None,
        )
        .expect("17 + 9 + 14 + 19 = 59 layers of capacity must cover a 48-layer model");

        // Every segment inside the holder's own ceiling — the property the
        // whole bound exists for, and the one the live plan violated by 19
        // layers.
        for s in &segs {
            let span = s.layer_range.1 - s.layer_range.0;
            let cap = cands
                .iter()
                .find(|c| c.node_id == s.node_id)
                .and_then(|c| c.max_hostable_layers)
                .expect("every candidate here declares a ceiling");
            assert!(
                span <= cap,
                "node {:?} was given {span} layers against a ceiling of {cap}: {segs:?}",
                s.node_id
            );
        }
        // And the whole model is covered exactly once.
        let mut at = 0u32;
        for s in &segs {
            assert_eq!(s.layer_range.0, at, "gap or overlap in {segs:?}");
            at = s.layer_range.1;
        }
        assert_eq!(at, 48, "the route must cover every layer: {segs:?}");
    }

    /// Capacity split points are dropped when they cost too much, and kept
    /// when they do not.
    ///
    /// The decision is tested directly rather than through the DP, because the
    /// symptom of getting it wrong is TIME — 42 candidates took the routing
    /// call from microseconds to 4.6 seconds — and a test that asserts on
    /// wall-clock is the load-sensitive kind this repo keeps paying for.
    ///
    /// Note what the budget does NOT govern: a candidate that cannot hold its
    /// whole range is split regardless (`!split_enabled && !over_capacity`),
    /// because that is a correctness bound rather than the throughput
    /// optimisation. So dropping these points costs expressiveness for
    /// candidates that FIT, never correctness for those that do not.
    #[test]
    fn capacity_split_points_are_dropped_only_when_they_exceed_the_budget() {
        // A handful of holders: cheap, so they are kept.
        let small: Vec<(usize, (u32, u32))> = (0..4).map(|i| (i, (0u32, 48u32))).collect();
        let modest: Vec<u32> = vec![0, 9, 14, 17, 19, 29, 31, 34, 39, 48];
        assert!(
            super::capacity_points_fit_budget(&modest, &small, super::MAX_SUBRANGE_VERTICES),
            "four holders and ten points must fit the budget"
        );

        // Swarm scale: forty holders of the whole model, each contributing two
        // points, is quadratic and does not fit.
        let many: Vec<(usize, (u32, u32))> = (0..40).map(|i| (i, (0u32, 48u32))).collect();
        let crowded: Vec<u32> = (0..48).collect();
        assert!(
            !super::capacity_points_fit_budget(&crowded, &many, super::MAX_SUBRANGE_VERTICES),
            "forty holders with a point at every layer must NOT fit — that is the case \
             the budget exists for"
        );

        // And the boundary is the budget itself, not an arbitrary count: the
        // same points against fewer ranges do fit.
        let few: Vec<(usize, (u32, u32))> = vec![(0, (0, 48))];
        assert!(
            super::capacity_points_fit_budget(&crowded, &few, super::MAX_SUBRANGE_VERTICES),
            "one range of the same points is well inside the budget"
        );
    }

    /// Report #025's machine: a 48-layer model, every shard held here, and a
    /// bound of 40 from our own loader — with one peer that holds every layer
    /// and is priced slower.
    ///
    /// The relaxation must not drop OUR figure with the peers'. Before this,
    /// `Nobody` was the second and last pass, so the search answered with the
    /// all-local chain the pass above it had just refused; the loader then
    /// refused it again 50 ms later and nothing re-planned. Every request to
    /// that model failed for as long as the memory picture held.
    #[test]
    fn relaxing_the_peers_bound_does_not_relax_this_nodes_own() {
        let local = NodeId([1u8; 32]);
        let mut me = cand(1, vec![(0, 48)], 0, 0.0, true, true, 4.0);
        me.node_id = local.clone();
        me.max_hostable_layers = Some(40);
        // Holds everything and is slower, so the search prefers staying home
        // whenever it is allowed to.
        let mut peer = cand(2, vec![(0, 48)], 20, 0.0, true, true, 2.0);
        // The face-value figure the margin buys back: 8 layers with
        // `DELEGATE_VRAM_MARGIN` spent is 9, still far short of the 47 the
        // boomerang's middle needs. So this machine reaches the unbounded rung,
        // which is the one report #025 is about.
        peer.max_hostable_layers = Some(8);
        peer.max_hostable_layers_at_face_value = Some(9);

        let cands = [me.clone(), peer.clone()];
        let local_layers = |segs: &[PipelineSegment]| -> u32 {
            segs.iter()
                .filter(|s| s.node_id == local)
                .map(|s| s.layer_range.1 - s.layer_range.0)
                .sum()
        };

        // The peers' bound is what makes the first pass fail here: 8 layers is
        // not enough for the 47 the boomerang's middle needs.
        let constrained = route_shortest_path(
            48,
            &cands,
            &local,
            true,
            true,
            CapacityBound::Everyone,
            None,
        );
        assert!(
            constrained.is_err(),
            "the peer's own figure should refuse this middle: {constrained:?}"
        );

        // Relaxing the PEER's figure is what the second pass is for — and ours
        // must survive it.
        let segs = route_shortest_path(
            48,
            &cands,
            &local,
            true,
            true,
            CapacityBound::PeersAtCeiling,
            None,
        )
        .expect("a boomerang across the peer that holds every layer still routes");
        assert!(
            local_layers(&segs) <= 40,
            "this node took {} of 48 layers against a bound of 40: {segs:?}",
            local_layers(&segs)
        );
        assert!(
            segs.iter().any(|s| s.node_id != local),
            "the route must actually leave this node: {segs:?}"
        );

        // The last resort is unchanged, and it is what keeps a single-node
        // install answering with the loader's itemised refusal rather than
        // "no route".
        let unbounded = route_shortest_path(
            48,
            &cands,
            &local,
            true,
            true,
            CapacityBound::LocalUnbounded,
            None,
        )
        .expect("the unbounded pass still routes");
        assert_eq!(
            local_layers(&unbounded),
            48,
            "the unbounded pass is the one that may still plan the whole model here: {unbounded:?}"
        );
    }

    /// The mechanism behind that fix, on its own: a chain that would give this
    /// node more layers than it can hold is now excluded from the search
    /// instead of aborting it after reconstruction.
    ///
    /// Report #025's topology, which is what makes the bad chain representable
    /// at all: peers whose ranges meet in the middle supply a split point this
    /// node can cut against, so it can cover the whole model in two slices that
    /// are each inside its cap and together are not. That is the chain the DP
    /// picks when it is cheapest, and the summed check after reconstruction
    /// then failed the WHOLE search — discarding the perfectly good route
    /// through the peer that holds the tail.
    #[test]
    fn an_over_budget_chain_is_excluded_rather_than_failing_the_search() {
        let local = NodeId([1u8; 32]);
        let mut me = cand(1, vec![(0, 48)], 0, 0.0, true, true, 60.0);
        me.node_id = local.clone();
        me.max_hostable_layers = Some(40);
        // Two peers meeting at layer 24, so 24 becomes a split point this node
        // can cut its own coverage against. Slower than us, so an all-local
        // chain is what the DP reaches for.
        let head = cand(2, vec![(0, 24)], 30, 0.0, true, true, 6.0);
        let tail = cand(3, vec![(24, 48)], 30, 0.0, true, true, 6.0);

        let segs = route_shortest_path(
            48,
            &[me, head, tail],
            &local,
            true,
            true,
            CapacityBound::Everyone,
            None,
        )
        .expect("the search must return the cheapest chain that FITS, not give up");
        let ours: u32 = segs
            .iter()
            .filter(|s| s.node_id == local)
            .map(|s| s.layer_range.1 - s.layer_range.0)
            .sum();
        assert!(
            ours <= 40,
            "this node took {ours} of 48 layers against a bound of 40: {segs:?}"
        );
        assert!(
            segs.iter().any(|s| s.node_id != local),
            "a chain that fits must use a peer: {segs:?}"
        );
    }

    /// The half of the rule that must survive: a capped REMOTE peer still may
    /// not be handed two slices of one chain, which is what
    /// `a_peer_is_not_handed_more_layers_than_it_says_it_can_hold` was written
    /// for. Exempting the local node must not exempt anyone else.
    #[test]
    fn a_capped_peer_still_may_not_take_two_slices_of_one_chain() {
        let local = NodeId([1u8; 32]);
        let mut me = cand(1, vec![(0, 4)], 0, 0.0, true, false, 8.0);
        me.node_id = local.clone();
        // Holds everything, but only has room for a few layers at a time, and
        // is the ONLY other candidate — so a chain covering 0..28 would have to
        // use it twice.
        let mut small = cand(2, vec![(0, 28)], 5, 0.0, true, true, 20.0);
        small.max_hostable_layers = Some(6);

        let routed = route_shortest_path(
            28,
            &[me, small],
            &local,
            false,
            true,
            CapacityBound::Everyone,
            None,
        );
        if let Ok(segs) = routed {
            let slices = segs
                .iter()
                .filter(|s| s.node_id == NodeId([2u8; 32]))
                .count();
            assert!(
                slices <= 1,
                "a capped peer must not carry two slices of one chain: {segs:?}"
            );
        }
    }

    /// Encryption must still refuse a topology it cannot make private — local
    /// not holding the tail means the sink would have to be remote, which would
    /// expose the sampled tokens. The tester's Topology A.
    #[test]
    fn encrypted_refuses_when_this_node_cannot_hold_the_tail() {
        let local = NodeId([1u8; 32]);
        let mut head = cand(1, vec![(0, 12)], 0, 0.0, true, false, 0.0);
        head.node_id = local.clone();
        let peer = cand(2, vec![(0, 28)], 5, 0.0, true, true, 0.0);
        assert!(
            route_shortest_path(
                28,
                &[head, peer],
                &local,
                true,
                true,
                CapacityBound::Everyone,
                None
            )
            .is_err(),
            "must refuse rather than leak the tail to a peer"
        );
    }

    /// With partial ranges OFF — the shipped default — routing must be exactly
    /// what it was before they existed: the whole-model holder takes everything.
    /// This is the behaviour the default protects, because a multi-segment chain
    /// exchanges activations per token and measured slower on a LAN pair.
    #[test]
    fn partial_ranges_off_keeps_the_single_segment_route() {
        let local = NodeId([1u8; 32]);
        let remote = cand_with_obs(cand(2, vec![(0, 16)], 5, 0.0, true, true, 0.0), 107.0);
        let mut local_fast = cand(1, vec![(0, 10)], 0, 0.0, true, false, 0.0);
        local_fast.node_id = local.clone();

        let segs = route_shortest_path(
            16,
            &[remote, local_fast],
            &local,
            false,
            false,
            CapacityBound::Everyone,
            None,
        )
        .expect("a route must exist");
        assert_eq!(segs.len(), 1, "default must not split: {segs:?}");
        assert_eq!(segs[0].layer_range, (0, 16));
    }

    /// The cost model must still be what decides. With the remote fast and the
    /// local expensive, splitting is not worth it — so a partial range being
    /// *available* must not make it *mandatory*.
    #[test]
    fn partial_ranges_do_not_force_a_split_when_whole_is_cheaper() {
        let local = NodeId([1u8; 32]);
        // A remote with an observed per-layer cost of ~0 is essentially free.
        let remote_fast = cand_with_obs(cand(2, vec![(0, 16)], 0, 0.0, true, true, 0.0), 0.01);
        // Local looks free too (local always does), but splitting adds a second
        // segment whose cost cannot beat one nearly-free whole-model segment.
        let mut local_node = cand(1, vec![(0, 10)], 0, 0.0, true, false, 0.0);
        local_node.node_id = local.clone();

        let segs = route_shortest_path(
            16,
            &[remote_fast, local_node],
            &local,
            false,
            true,
            CapacityBound::Everyone,
            None,
        )
        .expect("route");
        let total: u32 = segs.iter().map(|s| s.layer_range.1 - s.layer_range.0).sum();
        assert_eq!(total, 16, "coverage must be complete either way");
    }

    #[test]
    fn partial_ranges_still_cover_every_layer_contiguously() {
        let local = NodeId([9u8; 32]);
        let a = cand(1, vec![(0, 12)], 10, 0.0, true, false, 0.0);
        let b = cand(2, vec![(4, 20)], 10, 0.0, false, true, 0.0);
        let segs = route_shortest_path(
            20,
            &[a, b],
            &local,
            false,
            true,
            CapacityBound::Everyone,
            None,
        )
        .expect("route");
        let mut expect = 0;
        for s in &segs {
            assert_eq!(s.layer_range.0, expect, "gap or overlap in {segs:?}");
            expect = s.layer_range.1;
        }
        assert_eq!(expect, 20);
    }

    /// A sink must still hold the final shard: partial ranges must not let a
    /// `can_be_last = false` candidate end the chain.
    #[test]
    fn partial_ranges_respect_can_be_last() {
        let local = NodeId([9u8; 32]);
        // Covers everything but is not allowed to be last.
        let not_last = cand(1, vec![(0, 16)], 1, 0.0, true, false, 0.0);
        assert!(route_shortest_path(
            16,
            &[not_last],
            &local,
            false,
            true,
            CapacityBound::Everyone,
            None
        )
        .is_err());
    }

    /// And a source must still be able to be first.
    #[test]
    fn partial_ranges_respect_can_be_first() {
        let local = NodeId([9u8; 32]);
        let not_first = cand(1, vec![(0, 16)], 1, 0.0, false, true, 0.0);
        assert!(route_shortest_path(
            16,
            &[not_first],
            &local,
            false,
            true,
            CapacityBound::Everyone,
            None
        )
        .is_err());
    }

    /// Encrypted pipelines require the local node at both ends; partial ranges
    /// must not open a path around that.
    #[test]
    fn partial_ranges_do_not_bypass_encrypted_pipeline_ends() {
        let local = NodeId([9u8; 32]);
        let remote = cand(2, vec![(0, 16)], 1, 0.0, true, true, 0.0);
        assert!(
            route_shortest_path(
                16,
                &[remote],
                &local,
                true,
                true,
                CapacityBound::Everyone,
                None
            )
            .is_err(),
            "a remote-only chain must be refused when encrypted_pipeline is on"
        );
    }

    /// Above the budget the DP falls back to whole ranges — which must still
    /// route, not fail.
    #[test]
    fn many_candidates_fall_back_to_whole_ranges_and_still_route() {
        let local = NodeId([200u8; 32]);
        let mut cands = Vec::new();
        for i in 0..90u8 {
            // Overlapping ranges across many holders: enough split points to
            // blow the sub-range budget.
            let lo = (i as u32) % 40;
            cands.push(cand(i, vec![(lo, 80)], 5, 0.0, true, true, 0.0));
        }
        let segs = route_shortest_path(
            80,
            &cands,
            &local,
            false,
            true,
            CapacityBound::Everyone,
            None,
        )
        .expect("must still route");
        let mut expect = 0;
        for s in &segs {
            assert_eq!(s.layer_range.0, expect);
            expect = s.layer_range.1;
        }
        assert_eq!(expect, 80);
    }

    fn cand_with_obs(mut c: NodeCandidate, observed_ms_per_layer: f32) -> NodeCandidate {
        c.observed_latency_ms_per_layer = Some(observed_ms_per_layer);
        c
    }

    #[test]
    fn single_node_covers_all() {
        let local = NodeId([1u8; 32]);
        let cands = vec![cand(1, vec![(0, 32)], 0, 0.0, true, true, 0.0)];
        let segs = route_shortest_path(
            32,
            &cands,
            &local,
            false,
            false,
            CapacityBound::Everyone,
            None,
        )
        .unwrap();
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].layer_range, (0, 32));
        assert_eq!(segs[0].node_id, local);
    }

    #[test]
    fn picks_low_latency_chain() {
        let local = NodeId([1u8; 32]);
        // Local holds only [0,8); two remotes cover [8,32): slow (latency 200) vs fast (latency 10).
        let cands = vec![
            cand(1, vec![(0, 8)], 0, 0.0, true, false, 0.0),
            cand(2, vec![(8, 32)], 200, 0.0, false, true, 0.0),
            cand(3, vec![(8, 32)], 10, 0.0, false, true, 0.0),
        ];
        let segs = route_shortest_path(
            32,
            &cands,
            &local,
            false,
            false,
            CapacityBound::Everyone,
            None,
        )
        .unwrap();
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].node_id, local);
        assert_eq!(segs[1].node_id, NodeId([3u8; 32]));
    }

    #[test]
    fn load_penalty_shifts_choice() {
        let local = NodeId([99u8; 32]);
        // Two remotes, both [0,32), same latency. One is heavily loaded.
        let cands = vec![
            cand(1, vec![(0, 32)], 50, 10.0, true, true, 0.0),
            cand(2, vec![(0, 32)], 50, 0.0, true, true, 0.0),
        ];
        let segs = route_shortest_path(
            32,
            &cands,
            &local,
            false,
            false,
            CapacityBound::Everyone,
            None,
        )
        .unwrap();
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].node_id, NodeId([2u8; 32]));
    }

    #[test]
    fn encrypted_requires_local_first_and_last() {
        let local = NodeId([1u8; 32]);
        // Local holds [0,4) and [28,32); one remote covers middle.
        let cands = vec![
            cand(1, vec![(0, 4), (28, 32)], 0, 0.0, true, true, 0.0),
            cand(2, vec![(4, 28)], 5, 0.0, false, false, 0.0),
        ];
        let segs = route_shortest_path(
            32,
            &cands,
            &local,
            true,
            false,
            CapacityBound::Everyone,
            None,
        )
        .unwrap();
        assert_eq!(segs.len(), 3);
        assert_eq!(segs[0].node_id, local);
        assert_eq!(segs[0].layer_range, (0, 4));
        assert_eq!(segs[2].node_id, local);
        assert_eq!(segs[2].layer_range, (28, 32));
    }

    #[test]
    fn no_first_capable_errors() {
        let local = NodeId([1u8; 32]);
        let cands = vec![cand(2, vec![(0, 32)], 50, 0.0, false, true, 0.0)];
        let err = route_shortest_path(
            32,
            &cands,
            &local,
            false,
            false,
            CapacityBound::Everyone,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, SwarmError::PipelineError(_)));
    }

    #[test]
    fn no_sink_errors() {
        let local = NodeId([1u8; 32]);
        let cands = vec![cand(1, vec![(0, 16)], 0, 0.0, true, false, 0.0)];
        let err = route_shortest_path(
            32,
            &cands,
            &local,
            false,
            false,
            CapacityBound::Everyone,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, SwarmError::PipelineError(_)));
    }

    #[test]
    fn disjoint_ranges_fail_cleanly() {
        let local = NodeId([1u8; 32]);
        // Gap between [0,8) and [16,32) — layers 8-15 missing.
        let cands = vec![
            cand(1, vec![(0, 8)], 0, 0.0, true, false, 0.0),
            cand(2, vec![(16, 32)], 10, 0.0, false, true, 0.0),
        ];
        let err = route_shortest_path(
            32,
            &cands,
            &local,
            false,
            false,
            CapacityBound::Everyone,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, SwarmError::PipelineError(_)));
    }

    #[test]
    fn observed_latency_overrides_static_estimate() {
        // Two remotes, identical static latency (50 ms) and est_tokens_per_sec (0).
        // Without observations they tie. Add an observed-latency EMA showing one
        // is actually slow (20 ms/layer) and the other fast (2 ms/layer); DP picks
        // the fast one.
        let local = NodeId([99u8; 32]);
        let slow = cand_with_obs(cand(1, vec![(0, 32)], 50, 0.0, true, true, 0.0), 20.0);
        let fast = cand_with_obs(cand(2, vec![(0, 32)], 50, 0.0, true, true, 0.0), 2.0);
        let cands = vec![slow, fast];
        let segs = route_shortest_path(
            32,
            &cands,
            &local,
            false,
            false,
            CapacityBound::Everyone,
            None,
        )
        .unwrap();
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].node_id, NodeId([2u8; 32]));
    }

    #[test]
    fn multi_hop_chain_minimizes_total_latency() {
        let local = NodeId([1u8; 32]);
        // Two paths possible: 1→2→3 (latencies 0+50+50) vs 1→4 (local alone can't finish)
        // Simpler: ensure 3-hop chain with lower total beats 2-hop chain.
        // Local [0,8), A[8,16)@10ms, B[16,32)@10ms  vs  Local[0,8), C[8,32)@100ms
        let cands = vec![
            cand(1, vec![(0, 8)], 0, 0.0, true, false, 0.0),
            cand(2, vec![(8, 16)], 10, 0.0, false, false, 0.0),
            cand(3, vec![(16, 32)], 10, 0.0, false, true, 0.0),
            cand(4, vec![(8, 32)], 100, 0.0, false, true, 0.0),
        ];
        let segs = route_shortest_path(
            32,
            &cands,
            &local,
            false,
            false,
            CapacityBound::Everyone,
            None,
        )
        .unwrap();
        assert_eq!(segs.len(), 3);
        assert_eq!(segs[1].node_id, NodeId([2u8; 32]));
        assert_eq!(segs[2].node_id, NodeId([3u8; 32]));
    }

    /// Replay of the three real candidates from the live swarm, 2026-08-19.
    ///
    /// Measured: the scheduler chose the node that is LAST on both latency and
    /// throughput, five times out of five, and the request came back at 0.23
    /// tok/s against a 36 tok/s local baseline. This pins which term decides it.
    /// A much faster remote must win over closer but slower ones.
    ///
    /// The three real candidates from the live swarm on 2026-08-19, the first
    /// day this swarm had a second GPU: a 20.45 tok/s RTX 4050 at 455 ms
    /// against an 0.82 tok/s node at 75 ms and a 1.26 tok/s node at 637 ms, all
    /// three holding the whole 16-layer model.
    ///
    /// The DP gets this right, which is what makes it worth pinning: the live
    /// router chose the 1.26 tok/s node five times out of five and the request
    /// came back at 0.23 tok/s against a 36 tok/s local baseline. Since the cost
    /// model prefers the GPU on these numbers, the divergence is in the inputs
    /// it was given, not in this function — see `docs/FUTURE_WORK.md`.
    #[test]
    fn a_much_faster_remote_beats_closer_slower_ones() {
        let local = crate::types::NodeId([9u8; 32]);
        let near_slow = cand(1, vec![(0, 16)], 75, 0.0, true, true, 0.82);
        let far_fast = cand(2, vec![(0, 16)], 455, 0.0, true, true, 20.45);
        let far_slow = cand(3, vec![(0, 16)], 637, 0.0, true, true, 1.26);
        let segs = route_shortest_path(
            16,
            &[near_slow, far_fast, far_slow],
            &local,
            false,
            true,
            CapacityBound::Everyone,
            None,
        )
        .expect("must route");
        assert_eq!(segs.len(), 1, "one holder can serve the whole model");
        assert_eq!(
            segs[0].node_id.0[0], 2,
            "a 25x faster peer must win despite being 6x further away"
        );
    }
    /// A chain is priced as the sum of its segments, in the same milliseconds
    /// `vertex_cost` speaks — so the log can put the pipeline's figure beside
    /// the local route it displaced.
    #[test]
    fn a_chain_costs_the_sum_of_its_segments() {
        let local = NodeId([0xAA; 32]);
        let a = cand(1, vec![(0, 16)], 20, 0.0, true, false, 10.0);
        let b = cand(2, vec![(16, 32)], 30, 0.0, false, true, 10.0);
        let cands = vec![a.clone(), b.clone()];
        let segs = vec![
            PipelineSegment {
                node_id: a.node_id.clone(),
                shard_id: a.shard_id.clone(),
                layer_range: (0, 16),
                fresh_slice: false,
            },
            PipelineSegment {
                node_id: b.node_id.clone(),
                shard_id: b.shard_id.clone(),
                layer_range: (16, 32),
                fresh_slice: false,
            },
        ];
        let expected = vertex_cost(&a, (0, 16), &local, 32, Some(1000)).total()
            + vertex_cost(&b, (16, 32), &local, 32, Some(1000)).total();
        let got = chain_cost_ms(&segs, &cands, &local, 32, Some(1000));
        assert!((got - expected).abs() < 1e-3, "{got} vs {expected}");
        assert!(got > 0.0);
    }
    /// A node holding EVERY layer of a model it would run on its processor,
    /// with prompt privacy on: the only private route is a boomerang, and until
    /// the boomerang's ends were split points the search could not build one
    /// across two peers each holding half — its ranges had no boundary at layer
    /// 1 or 31 — so the whole model stayed on the processor however cheap the
    /// cards were priced (gotcha #444). Control: privacy off routes straight to
    /// the two cards.
    #[test]
    fn an_encrypted_whole_model_holder_is_routed_as_a_boomerang_across_two_cards() {
        let local = NodeId([1u8; 32]);
        let mut slow_local = cand(1, vec![(0, 32)], 0, 0.0, true, true, 1.0);
        slow_local.node_id = local.clone();
        let mut a = cand(2, vec![(0, 16)], 5, 0.0, true, false, 20.0);
        a.has_gpu = true;
        let mut b = cand(3, vec![(16, 32)], 5, 0.0, false, true, 20.0);
        b.has_gpu = true;
        let cands = vec![slow_local, a, b];

        let segs = route_shortest_path(
            32,
            &cands,
            &local,
            true,
            true,
            CapacityBound::Everyone,
            Some(14_000),
        )
        .expect("the boomerang across two cards must be routable");
        let shape: Vec<(bool, (u32, u32))> = segs
            .iter()
            .map(|s| (s.node_id == local, s.layer_range))
            .collect();
        assert_eq!(
            shape,
            vec![
                (true, (0, 1)),
                (false, (1, 16)),
                (false, (16, 31)),
                (true, (31, 32))
            ],
            "{segs:?}"
        );

        // Control: with privacy off nothing forces the ends home, and the two
        // cards take a half each.
        let segs = route_shortest_path(
            32,
            &cands,
            &local,
            false,
            false,
            CapacityBound::Everyone,
            Some(14_000),
        )
        .unwrap();
        let nodes: Vec<u8> = segs.iter().map(|s| s.node_id.0[0]).collect();
        assert_eq!(nodes, vec![2, 3], "{segs:?}");
    }

    /// The source segment reads the prompt in the clear, and a peer this node
    /// has docked below the default must not be the one to read it.
    ///
    /// The bar has existed since the whole-model hand-off was written, and was
    /// applied ONLY there — so any chain the search built could put a docked
    /// peer on layer 0 with nothing consulted. That was invisible while the
    /// hand-off returned before the search; it is the search that decides now.
    ///
    /// The docked peer here is deliberately the CHEAPER of the two — nearer,
    /// and faster — so a route that still picks it is picking it on price, and
    /// this test can only pass because of the trust bar.
    #[test]
    fn a_docked_peer_is_not_handed_the_segment_that_reads_the_prompt() {
        let local = NodeId([1u8; 32]);
        let mut tail = cand(1, vec![(10, 28)], 0, 0.0, false, true, 20.0);
        tail.node_id = local.clone();
        // Near, fast — and docked.
        let mut docked = cand(2, vec![(0, 10)], 1, 0.0, true, false, 40.0);
        docked.trust_score = 0.4;
        // Far, slower, trusted.
        let mut trusted = cand(3, vec![(0, 10)], 90, 0.0, true, false, 8.0);
        trusted.trust_score = crate::credit::trust::DEFAULT_TRUST;

        let segs = route_shortest_path(
            28,
            &[tail.clone(), docked.clone(), trusted.clone()],
            &local,
            false,
            false,
            CapacityBound::Everyone,
            Some(4096),
        )
        .expect("a trusted holder of layer 0 exists, so this must route");
        assert_eq!(
            segs[0].node_id.0[0], 3,
            "the prompt must go to the trusted holder, not the cheaper docked one: {segs:?}"
        );

        // The control, on the identical fixture: restore the docked peer to the
        // default and the cheaper route is taken again. Without this the test
        // above would also pass if the near peer were unroutable for some
        // reason that has nothing to do with trust.
        docked.trust_score = crate::credit::trust::DEFAULT_TRUST;
        let segs = route_shortest_path(
            28,
            &[tail, docked, trusted],
            &local,
            false,
            false,
            CapacityBound::Everyone,
            Some(4096),
        )
        .expect("must still route");
        assert_eq!(
            segs[0].node_id.0[0], 2,
            "at default trust the cheaper peer wins on price: {segs:?}"
        );
    }

    /// A bar that makes a servable request fail outright is worse than the
    /// exposure it prevents, so it stands down when it would leave no source at
    /// all — the same shape `CapacityBound` uses for the memory figures.
    #[test]
    fn the_prompt_trust_bar_stands_down_rather_than_failing_a_routable_request() {
        let local = NodeId([1u8; 32]);
        let mut tail = cand(1, vec![(10, 28)], 0, 0.0, false, true, 20.0);
        tail.node_id = local.clone();
        // The ONLY holder of layer 0, and docked.
        let mut docked = cand(2, vec![(0, 10)], 5, 0.0, true, false, 40.0);
        docked.trust_score = 0.1;

        let segs = route_shortest_path(
            28,
            &[tail, docked],
            &local,
            false,
            false,
            CapacityBound::Everyone,
            Some(4096),
        )
        .expect("with no trusted alternative the request must still be served");
        assert_eq!(segs[0].node_id.0[0], 2, "{segs:?}");
    }

    /// Under prompt privacy the source is this node by construction, so the
    /// trust bar has nothing to say and must not narrow the peers that can take
    /// the MIDDLE — they see encrypted activations, never the prompt.
    #[test]
    fn the_prompt_trust_bar_does_not_apply_to_a_middle_segment() {
        let local = NodeId([1u8; 32]);
        let mut head = cand(1, vec![(0, 3)], 0, 0.0, true, false, 20.0);
        head.node_id = local.clone();
        let mut tail = cand(1, vec![(21, 28)], 0, 0.0, false, true, 20.0);
        tail.node_id = local.clone();
        let mut middle = cand(2, vec![(3, 21)], 5, 0.0, false, false, 40.0);
        middle.trust_score = 0.1;

        let segs = route_shortest_path(
            28,
            &[head, tail, middle],
            &local,
            true,
            false,
            CapacityBound::Everyone,
            None,
        )
        .expect("a docked peer may still run encrypted middle layers");
        assert_eq!(segs.len(), 3, "{segs:?}");
        assert_eq!(segs[1].node_id.0[0], 2, "{segs:?}");
    }

    fn held(
        range: (u32, u32),
        releasable_layers: u32,
    ) -> crate::inference::process_pool::HeldRange {
        crate::inference::process_pool::HeldRange {
            range,
            releasable_layers,
            serves_slices: false,
            card_layers: None,
        }
    }

    /// **FUTURE_WORK #95: the split that answered one request could not be
    /// planned for the next.** The node's first request split three ways —
    /// [0..2) here on the processor, [2..14) on a peer's card, [14..40) here —
    /// and left its worker holding those two ranges. The second request found
    /// its bound at `Some(0)`: room for no MORE layers, because the resident
    /// worker's own memory is counted as used. Charged at their width, both
    /// held ranges exceeded that, no local vertex could be built, every rung
    /// but the unbounded one failed "no valid source vertex", and the loader
    /// refused the whole model: a 503 on the second question.
    ///
    /// Charged at what they ADD, the held ranges cost nothing and the same
    /// split is found again. The peer can take 20 layers here, so a cheaper-
    /// looking [2..20) exists — but the [20..40) it leaves this node is
    /// CONTAINED in the held [14..40), which the worker would load a second
    /// time (report #021), so it is correctly unaffordable.
    #[test]
    fn a_split_this_node_is_already_holding_is_planned_again() {
        let local = NodeId([1u8; 32]);
        let mut me = cand(1, vec![(0, 40)], 0, 0.0, true, true, 0.5);
        me.node_id = local.clone();
        me.max_hostable_layers = Some(0);
        me.max_hostable_layers_at_face_value = Some(0);
        // The spawn's own segment is recorded at zero, the growth at its width.
        me.held_ranges = vec![held((0, 2), 0), held((14, 40), 26)];
        let mut peer = cand(2, vec![(0, 40)], 5, 0.0, true, true, 60.0);
        peer.max_hostable_layers = Some(20);
        peer.max_hostable_layers_at_face_value = Some(20);

        let route = |me: NodeCandidate| {
            route_shortest_path(
                40,
                &[me, peer.clone()],
                &local,
                true,
                true,
                CapacityBound::Everyone,
                Some(17),
            )
        };

        // THE CONTROL — the node as #95 saw it, holding the same ranges but
        // with nobody telling the planner so.
        let mut blind = me.clone();
        blind.held_ranges.clear();
        let err = route(blind).expect_err("with no room and nothing credited, no local vertex");
        assert!(err.to_string().contains("no valid source vertex"), "{err}");

        let segs = route(me).expect("the held split is a route this node can run");
        let shape: Vec<(u8, (u32, u32))> = segs
            .iter()
            .map(|s| (s.node_id.0[0], s.layer_range))
            .collect();
        assert_eq!(shape, vec![(1, (0, 2)), (2, (2, 14)), (1, (14, 40))]);
    }

    /// Two adjacent local vertices reach the loader as ONE range —
    /// `merge_contiguous` runs after routing — and a merged range is priced
    /// differently from its parts. Here [0..2) is held (recorded at zero, as a
    /// spawn is) and the bound is 12: [0..2) + [2..14) price as 0 + 12 and look
    /// affordable, but the loader is handed [0..14), which subsumes the spawn
    /// range and releases nothing for it, so it needs 14. The search must see
    /// the 14 and send [2..14) to the peer that can take it, slower as it is;
    /// pricing the parts, it chose the local pair (plus the tail peer) and the
    /// backstop then failed the whole route.
    ///
    /// Partial ranges OFF, so each peer offers only its whole range and the
    /// one detour around the merged run is unambiguous.
    #[test]
    fn adjacent_local_segments_are_priced_as_the_range_the_loader_is_handed() {
        let local = NodeId([1u8; 32]);
        let mut me = cand(1, vec![(0, 20)], 0, 0.0, true, true, 20.0);
        me.node_id = local.clone();
        me.max_hostable_layers = Some(12);
        me.max_hostable_layers_at_face_value = Some(12);
        me.held_ranges = vec![held((0, 2), 0)];
        // Slower than this node, so the search prefers the local pair whenever
        // it believes the pair fits.
        let slow = cand(2, vec![(2, 14)], 5, 0.0, false, false, 1.0);
        let tail = cand(3, vec![(14, 20)], 5, 0.0, false, true, 20.0);

        let segs = route_shortest_path(
            20,
            &[me, slow, tail],
            &local,
            false,
            false,
            CapacityBound::Everyone,
            None,
        )
        .expect("a route within this node's bound exists, through the slow peer");
        let shape: Vec<(u8, (u32, u32))> = segs
            .iter()
            .map(|s| (s.node_id.0[0], s.layer_range))
            .collect();
        // [0..2) held (0) + [14..20) (6): within 12, and the tail's six layers
        // are cheaper here than a hop to the tail peer.
        assert_eq!(shape, vec![(1, (0, 2)), (2, (2, 14)), (1, (14, 20))]);
    }

    /// **FUTURE_WORK #99: a peer credited with a COUNT is planned a range its
    /// loader must load afresh.** Measured on 2026-09-24: a live node holding
    /// [2..14) of GLM-4 reported "12 resident layers", was planned [10..22) —
    /// the same credit, a different range — needed 12 new layers, refused, and
    /// the request failed over to a public peer.
    ///
    /// Here the peer holds [2..14) and has room for 8 NEW layers (a total of
    /// 20). It is 120x faster than this node, so the search gives it as much as
    /// its bound allows. Held to its total and charged the width, it is handed
    /// 20 layers of which every one is new — a load it refuses. Holding the
    /// ranges it published, the only shape it can take in full is the one it
    /// already holds.
    /// **A neighbour with room is offered the part of its range that MEETS a
    /// peer's held range** (#275's rig, 2026-10-14). This node holds layers
    /// 0-28 with room for 39; a peer holds [14..48) loaded with room for 5 new
    /// layers, so [28..48) — 20 new, its worker keys ranges exactly — is
    /// refused. With partial ranges off this node was only ever its whole
    /// (0, 28), the held [14..48) was unreachable, and every request was
    /// refused until the peer let the range go.
    #[test]
    fn a_held_range_is_reachable_from_a_neighbour_with_room() {
        let local = NodeId([1u8; 32]);
        let mut me = cand(1, vec![(0, 28)], 0, 0.0, true, false, 6.0);
        me.node_id = local.clone();
        me.max_hostable_layers = Some(39);
        me.max_hostable_layers_at_face_value = Some(39);
        let mut peer = cand(2, vec![(14, 48)], 300, 0.0, false, true, 45.0);
        peer.max_hostable_layers = Some(39);
        peer.max_hostable_layers_at_face_value = Some(39);
        peer.held_ranges = vec![held((14, 48), 0)];
        peer.published_room = Some(crate::inference::scheduler::PublishedRoom {
            new_layers: Some(5.0),
            new_layers_at_face_value: Some(5.0),
            reused_share: 0.0,
        });
        let both = [me, peer];
        let search = |meet_held: bool| {
            route_over(
                48,
                &both,
                &local,
                false,
                false,
                CapacityBound::Everyone,
                None,
                meet_held,
                false,
                SplitEnds::default(),
                PeerVisits::OnceEach,
            )
        };

        // THE CONTROL: the declared vertices alone have no route.
        assert!(search(false).is_err(), "{:?}", search(false));

        let segs = route_shortest_path(
            48,
            &both,
            &local,
            false,
            false,
            CapacityBound::Everyone,
            None,
        )
        .expect("the held range is reachable");
        let ranges: Vec<_> = segs
            .iter()
            .map(|s| (s.node_id.0[0], s.layer_range))
            .collect();
        assert_eq!(ranges, vec![(1, (0, 14)), (2, (14, 48))]);
    }

    /// The held-range vertices are offered only where there is otherwise no
    /// route: a whole route that exists is never re-cut at a peer's held range,
    /// even where the cut would price cheaper (a slow node, a fast near peer) —
    /// partial ranges stay off for a hop-pricing reason this does not revisit.
    #[test]
    fn a_route_that_exists_is_not_recut_at_a_held_range() {
        let local = NodeId([1u8; 32]);
        let mut me = cand(1, vec![(0, 48)], 0, 0.0, true, true, 0.5);
        me.node_id = local.clone();
        let mut peer = cand(2, vec![(14, 48)], 5, 0.0, false, true, 60.0);
        peer.held_ranges = vec![held((14, 48), 0)];
        let both = [me, peer];
        let segs = route_shortest_path(
            48,
            &both,
            &local,
            false,
            false,
            CapacityBound::Everyone,
            None,
        )
        .expect("routable whole");
        assert_eq!(segs.len(), 1, "{segs:?}");
        assert_eq!(segs[0].layer_range, (0, 48));

        // THE CONTROL: offered unconditionally, the same vertices re-cut it.
        let recut = route_over(
            48,
            &both,
            &local,
            false,
            false,
            CapacityBound::Everyone,
            None,
            true,
            false,
            SplitEnds::default(),
            PeerVisits::OnceEach,
        )
        .expect("routable");
        assert!(recut.len() > 1, "the control must split: {recut:?}");
    }

    /// **FUTURE_WORK #3 (e), the live shape (2026-10-18).** Qwen3-30B-A3B, 48
    /// layers: an Italian peer holds shards [0..19) with a worker on [0..18);
    /// a Belgian one holds every shard with a worker on [18..48), and could
    /// ever hold 30. The two workers ARE a chain, costing nothing to load.
    ///
    /// 1. On the rung where the plan was made (`PeersAtCeiling`), the search
    ///    offered Italy only its whole [0..19) — it fits, so it is not cut, and
    ///    the held-range vertices came only on a pass with no route — so
    ///    Belgium was planned [19..48), 29 layers its exact-key worker reads
    ///    again: priced 84.9 s, taken in 19.4.
    /// 2. Belgium read `new_layer_room=Some(0)`: under one new layer free, and
    ///    its own range was refused on the first two rungs for a cache of a
    ///    fraction of a layer, which is why the plan was made on the third.
    #[test]
    fn two_peers_whose_workers_already_chain_are_planned_that_chain() {
        let local = NodeId([9u8; 32]);
        let mut italy = cand(1, vec![(0, 19)], 300, 0.0, true, true, 20.0);
        italy.held_ranges = vec![held((0, 18), 0)];
        italy.max_hostable_layers = Some(30);
        italy.max_hostable_layers_at_face_value = Some(30);
        italy.max_hostable_layers_at_ceiling = Some(33);
        italy.cold_load_ms_per_layer = 2_800.0;
        // ~1.5 MB of a 25-token prompt's KV against ~360 MB of weights a layer.
        let share = 1.4e-4;
        italy.published_room = Some(crate::inference::scheduler::PublishedRoom {
            new_layers: Some(12.4),
            new_layers_at_face_value: Some(15.5),
            reused_share: share,
        });
        let mut belgium = cand(2, vec![(0, 48)], 300, 0.0, true, true, 20.0);
        belgium.held_ranges = vec![held((18, 48), 0)];
        belgium.max_hostable_layers = Some(30);
        belgium.max_hostable_layers_at_face_value = Some(30);
        belgium.max_hostable_layers_at_ceiling = Some(30);
        belgium.cold_load_ms_per_layer = 1_600.0;
        belgium.published_room = Some(crate::inference::scheduler::PublishedRoom {
            new_layers: Some(0.6),
            new_layers_at_face_value: Some(0.75),
            reused_share: share,
        });
        let both = [italy, belgium];
        let shape = |capacity: CapacityBound| -> Vec<(u8, (u32, u32))> {
            route_shortest_path(48, &both, &local, false, false, capacity, Some(25))
                .unwrap_or_else(|e| panic!("{capacity:?}: {e}"))
                .iter()
                .map(|s| (s.node_id.0[0], s.layer_range))
                .collect()
        };
        let held_chain = vec![(1, (0, 18)), (2, (18, 48))];

        // (2): the first rung already has the chain.
        assert_eq!(shape(CapacityBound::Everyone), held_chain);
        // (1): and the rung the live plan was made on picks it over the re-cut.
        assert_eq!(shape(CapacityBound::PeersAtCeiling), held_chain);
    }

    /// #767: a request that explores is not charged a SHORT load, so an untried
    /// split may win; one that would keep its reader waiting for minutes is
    /// charged past the bound, and the chain already loaded is the one tried.
    /// Waived whole, as before, the long load is planned.
    #[test]
    fn a_trial_is_never_sent_to_a_computer_with_minutes_to_read() {
        use crate::daemon::state::split_rounds::{YieldPrior, YieldPriors};
        let trial = super::super::load_a_trial_waives(
            YieldPriors::both(YieldPrior::Explore),
            YieldPrior::None,
        );
        let ordinary = super::super::load_a_trial_waives(YieldPriors::default(), YieldPrior::None);
        assert_eq!(ordinary, 0.0);
        let local = NodeId([1u8; 32]);
        // The computer planned the far half: 2 has it loaded, 3 is faster and
        // must read its 29 layers first.
        let far_half = |load_ms_per_layer: f32, waived: f32| {
            let mut me = cand(1, vec![(0, 19)], 0, 0.0, true, false, 20.0);
            me.node_id = local.clone();
            me.held_ranges = vec![held((0, 19), 0)];
            let mut loaded = cand(2, vec![(19, 48)], 140, 0.0, false, true, 10.0);
            loaded.held_ranges = vec![held((19, 48), 0)];
            let mut faster = cand(3, vec![(19, 48)], 140, 0.0, false, true, 40.0);
            faster.cold_load_ms_per_layer = load_ms_per_layer;
            let mut all = [me, loaded, faster];
            for c in &mut all {
                c.load_waived_ms = waived;
            }
            route_shortest_path(
                48,
                &all,
                &local,
                false,
                false,
                CapacityBound::Everyone,
                Some(25),
            )
            .expect("routable")
            .last()
            .expect("a chain")
            .node_id
            .0[0]
        };
        let (short, long) = (300.0, 2_800.0);
        assert_eq!(far_half(0.0, ordinary), 3, "control: the faster one wins");
        assert_eq!(far_half(short, ordinary), 2, "charged, it is not tried");
        assert_eq!(far_half(short, trial), 3, "8.7 s of load: tried");
        assert_eq!(
            far_half(long, trial),
            2,
            "81 s of load: not a trial's price"
        );
        assert_eq!(far_half(long, f32::INFINITY), 3, "control: waived whole");
    }

    /// What a trial waives of this computer's own load is one amount however
    /// the search cuts its run (review of #767). Taken off each piece, 24
    /// layers of 1 s cost nothing once cut at 8, 14 and 19.
    #[test]
    fn a_trials_waiver_here_does_not_grow_with_the_cuts() {
        use super::super::{a_trials_load_rate_here, TRIAL_LOAD_MS};
        let priced = |ms_per_layer: f32, waived: f32, cuts: &[(u32, u32)]| -> f32 {
            let mut me = cand(1, vec![(0, 24)], 0, 0.0, true, false, 20.0);
            me.cold_load_ms_per_layer = ms_per_layer;
            me.load_waived_ms = waived;
            cuts.iter().map(|&cut| me.cold_load_ms(cut)).sum()
        };
        let (whole, cut) = ([(0, 24)], [(0, 8), (8, 14), (14, 19), (19, 24)]);
        let rate = a_trials_load_rate_here(1_000.0, TRIAL_LOAD_MS, 24);
        for pieces in [&whole[..], &cut[..]] {
            let ms = priced(rate, 0.0, pieces);
            assert!((ms - 14_000.0).abs() < 1.0, "{pieces:?}: {ms}");
        }
        assert_eq!(
            priced(1_000.0, TRIAL_LOAD_MS, &cut),
            0.0,
            "control: a waiver a piece"
        );
        // A share that loads within the waiver is free, as a peer's is.
        assert_eq!(a_trials_load_rate_here(400.0, TRIAL_LOAD_MS, 24), 0.0);
        assert_eq!(a_trials_load_rate_here(400.0, 0.0, 24), 400.0);
        assert_eq!(a_trials_load_rate_here(400.0, f32::INFINITY, 24), 0.0);
    }

    #[test]
    fn a_peer_is_planned_the_range_it_holds_not_one_of_the_same_length() {
        let local = NodeId([1u8; 32]);
        let mut me = cand(1, vec![(0, 40)], 0, 0.0, true, true, 0.5);
        me.node_id = local.clone();
        me.max_hostable_layers = Some(30);
        me.max_hostable_layers_at_face_value = Some(30);
        let mut peer = cand(2, vec![(0, 40)], 5, 0.0, true, true, 60.0);
        // The total, as `PeerResidency::Layers(12)` prices it: 12 held + 8.
        peer.max_hostable_layers = Some(20);
        peer.max_hostable_layers_at_face_value = Some(20);
        let peer_holds = [held((2, 14), 0)];

        let route = |peer: NodeCandidate| {
            route_shortest_path(
                40,
                &[me.clone(), peer],
                &local,
                true,
                true,
                CapacityBound::Everyone,
                Some(17),
            )
            .expect("routable")
        };
        let peer_range = |segs: &[PipelineSegment]| {
            segs.iter()
                .find(|s| s.node_id.0[0] == 2)
                .map(|s| s.layer_range)
                .expect("the fast peer is used")
        };

        // THE CONTROL — the count-only pricing every earlier build gets.
        let blind = route(peer.clone());
        let handed = peer_range(&blind);
        assert!(
            crate::inference::process_pool::layers_added_by(handed, &peer_holds) > 8,
            "the control must reproduce #99: {handed:?} needs more than the 8 new \
             layers the peer has room for"
        );

        peer.held_ranges = peer_holds.to_vec();
        peer.published_room = Some(crate::inference::scheduler::PublishedRoom {
            new_layers: Some(8.0),
            new_layers_at_face_value: Some(8.0),
            reused_share: 0.0,
        });
        let segs = route(peer);
        assert_eq!(
            peer_range(&segs),
            (2, 14),
            "the peer is planned the range it holds, which costs it nothing new"
        );
    }

    /// **A range a candidate splits across its card and processor is priced
    /// per device** (2026-10-25). This node held 17 of a 70B's 80 layers, 12 of
    /// which its card holds, and was priced at the WHOLE model's blend — 7 of
    /// its 80 layers on the card — so a slower computer farther away took the
    /// first layers. Priced per device, the 17 cost 12 at the card's speed and
    /// 5 at the processor's, and the route starts here. The control is the old
    /// price: the blend, every layer at one speed, and the farther peer wins.
    #[test]
    fn a_range_split_across_card_and_processor_is_priced_per_device() {
        const WORK: f32 = 3.81;
        let here = NodeId([1; 32]);
        let local = |per_device: bool| {
            let mut c = cand(1, vec![(0, 17)], 0, 0.0, true, false, 56.0);
            c.layer_work = WORK;
            c.max_hostable_layers = Some(12);
            c.fresh_run_layers = Some(23);
            if per_device {
                c.card_layers = Some(12);
                c.processor_tokens_per_sec = 6.3;
                c.has_gpu = true;
            } else {
                c.est_tokens_per_sec = crate::inference::scheduler::split_tokens_per_sec(
                    6.3,
                    Some(56.0),
                    Some((12, 80)),
                );
            }
            c
        };
        let mut near = cand(2, vec![(0, 17)], 30, 0.0, true, false, 20.0);
        near.layer_work = WORK;
        let mut tail = cand(3, vec![(17, 80)], 386, 0.0, false, true, 45.0);
        tail.layer_work = WORK;
        tail.has_gpu = true;

        let first = |per_device: bool| {
            let cands = vec![local(per_device), near.clone(), tail.clone()];
            route_shortest_path(
                80,
                &cands,
                &here,
                false,
                false,
                CapacityBound::Everyone,
                Some(17),
            )
            .expect("a route")[0]
                .node_id
                .clone()
        };
        assert_eq!(
            first(true),
            here,
            "priced per device, the route starts here"
        );
        assert_eq!(
            first(false),
            NodeId([2; 32]),
            "the control: at the whole model's blend the farther peer looked cheaper"
        );

        // The price itself: 12 layers at the card's speed, 5 at the processor's.
        let c = local(true);
        let at = |tps: f32| 1000.0 / tps / BASELINE_LAYER_COUNT * WORK;
        let per_layer = c.prior_ms_per_layer_over((0, 17), 0);
        let expected = (12.0 * at(56.0) + 5.0 * at(6.3)) / 17.0;
        assert!(
            (per_layer - expected).abs() / expected < 1e-4,
            "{per_layer} vs {expected}"
        );
        assert_eq!(
            c.prior_ms_per_layer_over((0, 12), 0),
            c.prior_ms_per_layer()
        );
        // A prompt reads at each device's own rate.
        let prompt = prefill_ms_per_layer(
            &c,
            1000,
            DecodePrice::Prior {
                range: (0, 17),
                ahead: 0,
            },
            false,
        ) * 17.0;
        let expected_prompt = 1000.0
            * (17.0 * at(56.0) / PREFILL_SPEEDUP_GPU
                + 5.0 * at(6.3) / PREFILL_SPEEDUP_BESIDE_A_CARD);
        assert!((prompt - expected_prompt).abs() / expected_prompt < 1e-4);
    }

    /// **A MEASURED decode figure on a card-and-processor machine prices its
    /// prompt per device too** (#430, 2026-11-11). The field's figures, from
    /// the plan line of the request that failed (2026-11-08 01:01Z):
    /// Qwen3.8-27B handed whole to a computer whose card runs 25 of its 64
    /// layers, processor 5.74 tok/s, measured 3.125 ms a layer (200 ms a
    /// token). Its 4,110-token prompt was priced 20.8 s — the measured figure
    /// over the CARD's 40, no copy counted — and took more than the ten minutes
    /// it was given; what holds such a computer's price up is its own timing
    /// (the floor below). The control: the same machine with every layer on its
    /// card keeps the card's ratio.
    #[test]
    fn a_measured_figure_prices_a_prompt_per_device() {
        const LAYERS: u32 = 64;
        const TOKENS: u32 = 4_110;
        let here = NodeId([1; 32]);
        let machine = |card_layers: Option<u32>| {
            let mut c = cand(2, vec![(0, LAYERS)], 134, 0.0, true, true, 45.0);
            c.layer_work = 1.9;
            c.has_gpu = true;
            c.card_layers = card_layers;
            c.processor_tokens_per_sec = 5.74;
            c.observed_delegated_ms_per_layer = Some(3.125);
            c
        };
        let prompt_ms =
            |c: &NodeCandidate| vertex_cost(c, (0, LAYERS), &here, LAYERS, Some(TOKENS)).prefill_ms;

        let measured_ms_a_token = 3.125 * LAYERS as f32;
        let on_the_card = prompt_ms(&machine(None));
        let card_only = measured_ms_a_token * TOKENS as f32 / PREFILL_SPEEDUP_GPU;
        assert!(
            (on_the_card - card_only).abs() / card_only < 1e-3,
            "every layer on the card reads at the card's ratio: {on_the_card} vs {card_only}"
        );

        // All 64 layers' arithmetic at the card's ratio, and the 39 beside it
        // copied there a piece at a time (#707) — not read by the processor.
        let split = prompt_ms(&machine(Some(25)));
        let (card, processor) = (25.0 / 45.0, 39.0 / 5.74);
        let read = (64.0 / 45.0) / PREFILL_SPEEDUP_GPU + processor / PREFILL_SPEEDUP_BESIDE_A_CARD;
        let expected = measured_ms_a_token * TOKENS as f32 * read / (card + processor);
        assert!(
            (split - expected).abs() / expected < 1e-3,
            "{split} vs {expected}"
        );

        // The control: the same machine with no card reads it at its
        // processor's ratio, 30 times what the card's copies would take.
        let mut no_card = machine(None);
        no_card.has_gpu = false;
        let processor_only = prompt_ms(&no_card);
        let expected = measured_ms_a_token * TOKENS as f32 / PREFILL_SPEEDUP_CPU;
        assert!((processor_only - expected).abs() / expected < 1e-3);
        assert!(processor_only > 10.0 * split);
    }

    /// The plan of 2026-12-23 10:39:58Z (#707): Qwen3-14B's `[13..40)` in
    /// Australia, 18 of its 27 layers on the card, timed on six decode steps
    /// 162 ms away. Its 2,025-token prompt was read in four pieces of ~0.62 s
    /// and priced about ninety seconds with this node's part; the same split
    /// with every layer on that card read in ~0.3 s a piece.
    #[test]
    fn a_prompt_beside_a_card_is_priced_as_the_card_reads_it() {
        use crate::daemon::state::{PromptRate, TimedOn};
        const TOKENS: u32 = 2_025;
        let here = NodeId([1; 32]);
        let australia = |card_layers: u32, ms: f32, from: u32| {
            let mut c = cand(2, vec![(from, 40)], 162, 0.0, true, true, 45.0);
            c.layer_work = 1.556;
            c.has_gpu = true;
            c.card_layers = Some(card_layers);
            c.processor_tokens_per_sec = 7.38;
            c.observed_latency_ms_per_layer = Some(ms);
            c.observed_latency_timed_on = Some(TimedOn::DecodeSteps {
                samples: 6,
                layers: 40 - from,
            });
            c
        };
        let prompt_ms = |c: &NodeCandidate, from: u32, tokens: u32| {
            vertex_cost(c, (from, 40), &here, 40, Some(tokens)).prefill_ms
        };

        let shared_card = australia(18, 9.152_809, 13);
        let priced = prompt_ms(&shared_card, 13, TOKENS);
        assert!(
            (1_250.0..5_000.0).contains(&priced),
            "read in ~2.5 s, priced {priced}"
        );

        // Every layer on the card: the link is not paid once a prompt token.
        let all_on_card = prompt_ms(&australia(40, 10.586_654, 25), 25, TOKENS);
        assert!(
            (360.0..1_440.0).contains(&all_on_card),
            "read in ~0.7 s, priced {all_on_card}"
        );

        // A question too short to be copied for is read by the processor.
        let a_token = |c: &NodeCandidate, tokens: u32| prompt_ms(c, 13, tokens) / tokens as f32;
        assert!(a_token(&shared_card, 31) > 5.0 * a_token(&shared_card, TOKENS));

        // Beside a slow card a fast processor reads a short piece sooner than
        // the card would: never priced over that.
        let mut slow_card = shared_card.clone();
        slow_card.est_tokens_per_sec = 10.0;
        slow_card.processor_tokens_per_sec = 40.0;
        let (read_there, copied) = (a_token(&slow_card, 31), a_token(&slow_card, 32));
        assert!(
            (copied - read_there).abs() / read_there < 1e-3,
            "{copied} vs {read_there}"
        );

        // A piece copies nearly every expert, not the few one token reads:
        // such a model keeps the processor's ratio at every length.
        let mut experts = shared_card.clone();
        experts.experts_share = 0.6;
        let (short, long) = (a_token(&experts, 31), a_token(&experts, TOKENS));
        assert!((short - long).abs() / long < 1e-3, "{short} vs {long}");

        // What the computer's own prompts showed still overrules the prior.
        let mut timed = shared_card.clone();
        timed.observed_prompt_rate = Some(PromptRate {
            least: 1.0,
            most: 1.2,
        });
        let slow = prompt_ms(&timed, 13, TOKENS);
        assert!((slow - 27.0 * TOKENS as f32).abs() / slow < 1e-3, "{slow}");
    }

    /// #430's machine once its own hand-offs have been timed: a 4,110-token
    /// prompt that ran past the 600 s wait floors the price of handing it the
    /// whole 27B again at 600 s, where the per-device ratio priced ~170 s. A
    /// floor under the price changes nothing, and a SEGMENT on the same machine
    /// is priced as before — a split segment there may run on its card.
    #[test]
    fn a_whole_hand_off_is_priced_no_lower_than_its_prompts_were_timed() {
        const LAYERS: u32 = 64;
        const TOKENS: u32 = 4_110;
        let here = NodeId([1; 32]);
        let mut c = cand(2, vec![(0, LAYERS)], 134, 0.0, true, true, 45.0);
        c.layer_work = 1.9;
        c.has_gpu = true;
        c.card_layers = Some(25);
        c.processor_tokens_per_sec = 5.74;
        c.observed_delegated_ms_per_layer = Some(3.125);
        let prompt_ms = |c: &NodeCandidate, range: (u32, u32)| {
            vertex_cost(c, range, &here, LAYERS, Some(TOKENS)).prefill_ms
        };
        let priced = prompt_ms(&c, (0, LAYERS));
        let segment = prompt_ms(&c, (0, 32));
        assert!(priced < 300_000.0, "priced before: {priced}");

        let ran_out = 600_000.0 / (LAYERS as f32 * TOKENS as f32);
        c.observed_whole_prompt_floor_ms_per_layer_token = Some(ran_out);
        let floored = prompt_ms(&c, (0, LAYERS));
        assert!(
            (floored - 600_000.0).abs() / 600_000.0 < 1e-3,
            "the wait that ran out: {floored}"
        );
        assert_eq!(
            prompt_ms(&c, (0, 32)),
            segment,
            "a segment is not a hand-off"
        );

        c.observed_whole_prompt_floor_ms_per_layer_token = Some(ran_out / 100.0);
        assert_eq!(prompt_ms(&c, (0, LAYERS)), priced, "never a discount");
    }

    /// **A machine's run cut into back-to-back segments is priced as the one
    /// range its loader is handed** (2026-10-29). This node held a 14B's 48
    /// layers, 23 of which its card holds; cut where a peer's range began,
    /// each piece was priced as if it began the run — 45 layers on the card —
    /// so an all-local chain read 17.5 s against 29.5 s for the same run
    /// priced whole, and it undercut every split. Priced as one run, the
    /// pieces cost what the whole does, and the split across a peer's card
    /// that IS cheaper than the whole local run is taken.
    #[test]
    fn back_to_back_segments_on_one_machine_share_its_card() {
        let here = NodeId([1; 32]);
        let mut local = cand(1, vec![(0, 48)], 0, 0.0, true, true, 56.0);
        local.has_gpu = true;
        local.card_layers = Some(23);
        local.processor_tokens_per_sec = 5.26;
        let mut peer = cand(2, vec![(26, 48)], 50, 0.0, false, true, 45.0);
        peer.has_gpu = true;
        let cands = vec![local.clone(), peer.clone()];

        let seg = |byte: u8, range: (u32, u32)| PipelineSegment {
            node_id: NodeId([byte; 32]),
            shard_id: ShardId {
                model_id: ModelId("m".into()),
                index: 0,
            },
            layer_range: range,
            fresh_slice: false,
        };
        let price = |segments: &[PipelineSegment]| chain_cost_ms(segments, &cands, &here, 48, None);
        let whole = vertex_cost(&local, (0, 48), &here, 48, None).total();
        let cut = price(&[seg(1, (0, 26)), seg(1, (26, 48))]);
        assert!(
            (cut - whole).abs() / whole < 1e-4,
            "this node's run cut at 26 is the run priced whole: {cut} vs {whole}"
        );
        // The split this node should take: cheaper than the whole local run,
        // dearer than the run priced as if the card held 45 of its layers.
        let split = price(&[seg(1, (0, 26)), seg(2, (26, 48))]);
        let as_if_45_on_the_card = vertex_cost(&local, (0, 26), &here, 48, None).total()
            + vertex_cost(&local, (26, 48), &here, 48, None).total();
        assert!(
            as_if_45_on_the_card < split && split < whole,
            "{as_if_45_on_the_card} < {split} < {whole}"
        );

        let route = route_shortest_path(
            48,
            &cands,
            &here,
            false,
            true,
            CapacityBound::Everyone,
            None,
        )
        .expect("a route");
        assert!(
            route.iter().any(|s| s.node_id == NodeId([2; 32])),
            "the split across the peer's card is cheaper than this node's whole run: {:?}",
            route
                .iter()
                .map(|s| (s.node_id.clone(), s.layer_range))
                .collect::<Vec<_>>()
        );
    }
    /// FUTURE_WORK #574: this node, its card holding 33 of a 64-layer model,
    /// and a peer holding an idle copy of `[16,64)` whose card holds 31 of its
    /// 48 layers — a view of that copy runs its last 17 layers on the peer's
    /// processor, whatever run it is given. `offered` says whether the peer
    /// may be asked for its slice loaded on its own.
    fn a_copy_wider_than_its_card(peer_card: u32, offered: bool) -> (NodeId, Vec<NodeCandidate>) {
        let mut here = cand(1, vec![(0, 40)], 0, 0.0, true, false, 45.0);
        here.has_gpu = true;
        here.card_layers = Some(33);
        here.max_hostable_layers = Some(40);
        let mut peer = cand(2, vec![(16, 64)], 50, 0.0, false, true, 45.0);
        peer.has_gpu = true;
        peer.card_layers = Some(peer_card);
        peer.processor_tokens_per_sec = 5.0;
        peer.held_ranges = vec![crate::inference::process_pool::HeldRange {
            range: (16, 64),
            releasable_layers: 48,
            serves_slices: true,
            card_layers: None,
        }];
        peer.fresh_slice_offered = offered;
        (NodeId([1; 32]), vec![here, peer])
    }

    fn route_27(cands: &[NodeCandidate], local: &NodeId) -> Vec<PipelineSegment> {
        route_shortest_path(
            64,
            cands,
            local,
            false,
            false,
            CapacityBound::Everyone,
            Some(27),
        )
        .expect("routable")
    }

    /// FUTURE_WORK #574: the peer asked fresh is the same peer priced as a
    /// fresh load on every count at once — where a run's layers run, what it
    /// adds, what loading it costs, the room it is held to — so no piece of a
    /// run is priced as a view while another is priced fresh.
    #[test]
    fn a_peer_asked_fresh_is_priced_fresh_on_every_count() {
        let (_, cands) = a_copy_wider_than_its_card(31, true);
        let mut view = cands[1].clone();
        view.cold_load_ms_per_layer = 100.0;
        let fresh = view.fresh_arm().expect("offered");
        // A view of the copy keeps the copy's placement: [16,47) on the card.
        assert_eq!(view.layers_by_device((40, 64), 0), (7, 17));
        assert_eq!(fresh.layers_by_device((40, 64), 0), (24, 0));
        assert_eq!(view.layers_it_would_add((40, 64)), 0);
        assert_eq!(fresh.layers_it_would_add((40, 64)), 24);
        assert_eq!(view.cold_load_ms((40, 64)), 0.0);
        assert_eq!(fresh.cold_load_ms((40, 64)), 2_400.0);
        assert_eq!(fresh.max_hostable_layers, Some(31));
        assert_eq!(fresh.max_hostable_layers_at_ceiling, Some(31));
        // A prompt the copy kept for this conversation goes with the copy.
        view.split_openings = vec![((40, 64), 900)];
        assert_eq!(view.prompt_tokens_held((40, 64), 64), 900);
        assert_eq!(
            view.fresh_arm().unwrap().prompt_tokens_held((40, 64), 64),
            0
        );
        // Not offered: no arm.
        let (_, not_offered) = a_copy_wider_than_its_card(31, false);
        assert!(not_offered[1].fresh_arm().is_none());
    }

    /// FUTURE_WORK #574: a view of the copy leaves 17 layers on the peer's
    /// processor in every plan; asked fresh, the peer loads a slice its card
    /// holds whole, and the cut moves until it does — `[33,64)`, 31 layers.
    /// The asked segment carries the ask; nothing else does.
    #[test]
    fn a_slice_past_a_copys_card_share_is_asked_fresh() {
        let (local, cands) = a_copy_wider_than_its_card(31, true);
        let plan = route_27(&cands, &local);
        let asked: Vec<_> = plan.iter().filter(|s| s.fresh_slice).collect();
        assert_eq!(asked.len(), 1, "{plan:?}");
        assert_eq!(asked[0].node_id, NodeId([2; 32]), "{plan:?}");
        let (start, end) = asked[0].layer_range;
        assert!(
            end - start <= 31,
            "the slice fits the peer's card: {plan:?}"
        );
        assert!(
            start > 16,
            "a slice inside the copy, not the copy: {plan:?}"
        );

        let (_, without) = a_copy_wider_than_its_card(31, false);
        let viewed = route_27(&without, &local);
        assert!(viewed.iter().all(|s| !s.fresh_slice), "{viewed:?}");
        let mut arm = cands.clone();
        arm[1] = cands[1].fresh_arm().unwrap();
        let price = |plan: &[PipelineSegment], c: &[NodeCandidate]| {
            chain_cost_ms(plan, c, &local, 64, Some(27))
        };
        assert!(
            price(&plan, &arm) < price(&viewed, &without),
            "fresh {:.0} ms, view {:.0} ms",
            price(&plan, &arm),
            price(&viewed, &without)
        );
    }

    /// FUTURE_WORK #574: a copy one layer wider than its card, beside a
    /// processor not much slower than the card. Asked fresh the peer would
    /// save one processor layer a token, and the load is free here — less than
    /// a third of the peer's own compute ([`FRESH_ARM_QUALITY`]), so the view
    /// stands and nothing is asked.
    #[test]
    fn a_copy_one_layer_off_the_card_stays_a_view() {
        let (local, mut cands) = a_copy_wider_than_its_card(47, true);
        cands[1].processor_tokens_per_sec = 20.0;
        let plan = route_27(&cands, &local);
        assert!(plan.iter().all(|s| !s.fresh_slice), "{plan:?}");
        // The margin is what decided: the fresh arm alone is cheaper.
        let mut arm = cands.clone();
        arm[1] = cands[1].fresh_arm().unwrap();
        let fresh_alone = route_27(&arm, &local);
        let price = |plan: &[PipelineSegment], c: &[NodeCandidate]| {
            chain_cost_ms(plan, c, &local, 64, Some(27))
        };
        assert!(
            price(&fresh_alone, &arm) < price(&plan, &cands),
            "fresh {:.0} ms, view {:.0} ms",
            price(&fresh_alone, &arm),
            price(&plan, &cands)
        );
    }
}

#[cfg(test)]
mod transfer_cost_tests {
    use super::*;
    use crate::types::{ModelId, NodeId, ShardId};

    const LOCAL: [u8; 32] = [0xAA; 32];
    const LAYERS: u32 = 32;
    const PROMPT: u32 = 8000;

    fn peer(goodput: Option<u64>) -> NodeCandidate {
        NodeCandidate {
            node_id: NodeId([0xBB; 32]),
            shard_id: ShardId {
                model_id: ModelId("m".into()),
                index: 0,
            },
            available_ranges: vec![(0, LAYERS)],
            reach: crate::inference::scheduler::ReachTier::DirectMeasured,
            latency_ms: 60,
            load: 0.0,
            trust_score: 1.0,
            can_be_first: true,
            can_be_last: true,
            region_score: 1.0,
            est_tokens_per_sec: 20.0,
            layer_work: 1.0,
            experts_share: 0.0,
            guesses_only_in_a_flow: false,
            yields_without_the_drafter: Default::default(),
            activation_bytes_per_token: ACTIVATION_BYTES_PER_TOKEN as f32,
            observed_latency_ms_per_layer: None,
            observed_latency_timed_on: None,
            observed_fixed_ms_per_visit: None,
            observed_delegated_ms_per_layer: None,
            observed_prompt_rate: None,
            observed_whole_prompt_floor_ms_per_layer_token: None,
            observed_tail_round: None,
            expected_attempts: 1.0,
            goodput_bytes_per_sec: goodput,
            is_pool_member: false,
            gpu_vram_available_mb: None,
            max_hostable_layers: None,
            max_hostable_layers_at_face_value: None,
            max_hostable_layers_at_ceiling: None,
            has_gpu: true,
            held_ranges: Vec::new(),
            ran_for_us: Vec::new(),
            published_room: None,
            cached_prefix_tokens: 0,
            split_openings: Vec::new(),
            cold_load_ms_per_layer: 0.0,
            load_waived_ms: 0.0,
            reply_tokens_at_most: None,
            reply_tokens_expected: None,
            split_tokens_per_round: None,
            split_tokens_per_round_far_tail: None,
            split_tokens_per_round_far_head: None,
            split_tokens_per_round_far_head_far_tail: None,
            split_tokens_per_round_led: None,
            ring: Default::default(),
            stated_ms_per_layer: None,
            fresh_run_layers: None,
            first_cut: 1,
            flow_cap: None,
            card_layers: None,
            processor_run_first: false,
            fresh_slice_offered: false,
            room_held_by_other_models: false,
            processor_tokens_per_sec: 0.0,
            range_weights: None,
            prompt_memory_refused: false,
            prompt_fit_counts_caches: false,
            memory_refused_this_request: false,
        }
    }

    /// A mid-chain segment: it receives HIDDEN STATES, which is the payload
    /// worth pricing.
    fn mid(c: &NodeCandidate, prompt: Option<u32>) -> VertexCost {
        vertex_cost(c, (8, 24), &NodeId(LOCAL), LAYERS, prompt)
    }

    /// **The gap issue #21 measured.** Two peers identical on every term the
    /// model already had — same ping, same load, same hardware class — and one
    /// of them delivers a third of the throughput. Before this, nothing in the
    /// cost model could tell them apart.
    #[test]
    fn a_slower_path_is_priced_higher_at_the_same_ping() {
        let fast = mid(&peer(Some(30 * 1024 * 1024)), Some(PROMPT));
        let slow = mid(&peer(Some(10 * 1024 * 1024)), Some(PROMPT));
        assert!(
            slow.transfer_ms > fast.transfer_ms * 2.5,
            "a third of the throughput must cost about three times the transfer: \
             fast={} slow={}",
            fast.transfer_ms,
            slow.transfer_ms
        );
        assert!(slow.total() > fast.total());
    }

    /// **Unknown charges nothing.** A peer we have never sent a large forward
    /// to is priced exactly as it was before this term existed — the standing
    /// contract of every routing input here, and what keeps a mixed-version
    /// swarm routable during a rollout.
    #[test]
    fn an_unmeasured_path_is_priced_exactly_as_before() {
        let unknown = mid(&peer(None), Some(PROMPT));
        assert_eq!(unknown.transfer_ms, 0.0);
    }

    /// A segment starting at layer 0 receives the PROMPT, not hidden states —
    /// a few bytes per token against thousands. Charging it a transfer that
    /// does not happen would penalise exactly the split the search should be
    /// free to choose.
    #[test]
    fn the_first_segment_is_not_charged_for_hidden_states_it_never_receives() {
        let c = peer(Some(10 * 1024 * 1024));
        let first = vertex_cost(&c, (0, 16), &NodeId(LOCAL), LAYERS, Some(PROMPT));
        assert_eq!(first.transfer_ms, 0.0);
    }

    /// Nor is a whole-model delegation: the coordinator sends it the prompt
    /// once and it decodes remotely. `entered_per_token` is the same predicate
    /// the per-token network term uses, so the two cannot disagree about which
    /// shape is being priced.
    #[test]
    fn a_delegated_whole_model_is_not_charged_a_hidden_state_transfer() {
        let c = peer(Some(10 * 1024 * 1024));
        let whole = vertex_cost(&c, (0, LAYERS), &NodeId(LOCAL), LAYERS, Some(PROMPT));
        assert_eq!(whole.transfer_ms, 0.0);
    }

    /// No prompt length means no prompt pass to price — the same `None`
    /// behaviour `prefill_ms` already has, so an offline allocation or a test
    /// without a prompt prices requests exactly as it always did.
    #[test]
    fn an_unknown_prompt_length_charges_no_transfer() {
        let c = peer(Some(10 * 1024 * 1024));
        assert_eq!(mid(&c, None).transfer_ms, 0.0);
    }

    /// It scales with the prompt, because that is what decides the payload.
    #[test]
    fn the_transfer_grows_with_the_prompt() {
        let c = peer(Some(10 * 1024 * 1024));
        let short = mid(&c, Some(100)).transfer_ms;
        let long = mid(&c, Some(10_000)).transfer_ms;
        assert!(long > short * 50.0, "short={short} long={long}");
    }
}
