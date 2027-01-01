use std::collections::HashMap;
use std::sync::Arc;

use crate::daemon::SharedState;
use crate::error::SwarmError;
use crate::inference::split::KeptOffTheCard;
use crate::types::{
    ModelId, ModelManifest, NodeId, PipelineAssignment, PipelineSegment, ShardId,
    TensorParallelGroup,
};

/// Why a pipeline plan is being assembled: to serve a request, or to answer a
/// question about what WOULD happen.
///
/// **Routing diagnostics are for a request somebody made.** One route preview
/// is 6 INFO lines, and the dashboard fires one per visible model card whenever
/// any peer's hosted-shard total changes — every 30-45 s on a live swarm. On
/// this project's own node that came to **61% of the log**: 13,680
/// `DIAG: pipeline candidate` lines out of 36,885 in 12.5 h, describing routes
/// for models nobody had asked for. A new user running `swarmllm run` in a
/// terminal watches it scroll past at the DEFAULT level.
///
/// **Dropping the level outright is the wrong fix**, which is why this type
/// exists instead. The diagnostics guide answers a real user question — "why
/// did my machine run this itself instead of using the swarm?" — from exactly
/// these lines at default level, a v0.3.152 decision, and `-v` drowns them in
/// every other debug line in the daemon. That question is always about a
/// request the user made, so it keeps every line; a preview logs the same
/// lines at `debug!`.
///
/// **It is a required parameter, not something inferred.** Deriving it from
/// `active_traces` — which `note_predicted_route_cost` legitimately does,
/// because there the consequence is a no-op — would make a real request whose
/// trace failed to register lose its routing diagnostics at exactly the moment
/// they are wanted. `.claude/rules/architecture.md` § "One invariant, N paths
/// — the recurring bug of this codebase" (its second way: make the wrong call
/// unrepresentable).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Purpose {
    /// A request is being served. Every routing line is wanted.
    Route,
    /// Something is asking what would happen — the dashboard's route preview.
    /// The plan is identical; only its loudness differs.
    Preview,
    /// Somebody is about to be TOLD there is room
    /// ([`PipelineScheduler::another_build_with_a_route`]). A preview too, but
    /// never past what the computers offer: a request is worth trying there,
    /// and a promise is not.
    WithinOffers,
}

impl Purpose {
    /// Whether this plan's routing diagnostics describe a real request.
    fn explains_a_real_request(self) -> bool {
        matches!(self, Purpose::Route)
    }

    /// May the plan go past the memory the computers offer, for want of one
    /// inside it?
    fn may_pass_the_offers(self) -> bool {
        !matches!(self, Purpose::WithinOffers)
    }
}

/// A routing diagnostic: `info!` when it explains a request somebody made,
/// `debug!` when it explains a preview. See [`Purpose`] for why the two are
/// not the same line at the same level.
macro_rules! route_info {
    ($purpose:expr, $($arg:tt)*) => {
        if $purpose.explains_a_real_request() {
            tracing::info!($($arg)*);
        } else {
            tracing::debug!($($arg)*);
        }
    };
}

/// The holders of a model a plan left out before it was made, and why — one
/// line a plan (`gather_candidates`). A 16 GB card holding Llama 3.3 70B was
/// no candidate on 2026-11-20 (it was cooling) and no line said so; reading it
/// took the peer list from the same minute. Prior art: Kubernetes' scheduler
/// reports a pod no node takes as a census of what each node failed ("0/3
/// nodes are available: 1 node(s) had untolerated taint, 2 Insufficient
/// memory", `FitError`).
#[derive(Default)]
struct LeftOut(std::collections::HashMap<NodeId, String>);

impl LeftOut {
    /// Ids named per reason; the rest are counted.
    const IDS_PER_REASON: usize = 4;

    /// `node` was left out of a part for `why` — the first reason a node is
    /// given stands.
    fn note(&mut self, node: &NodeId, why: impl FnOnce() -> String) {
        self.0.entry(node.clone()).or_insert_with(why);
    }

    /// The census, by reason, of the nodes left out of EVERY part they hold —
    /// a node `admitted` to one part is a candidate — or `None` where none was.
    fn census(self, admitted: impl Fn(&NodeId) -> bool) -> Option<String> {
        let mut by_why: std::collections::BTreeMap<String, Vec<String>> = Default::default();
        for (node, why) in self.0 {
            if !admitted(&node) {
                by_why.entry(why).or_default().push(node.to_string());
            }
        }
        let parts: Vec<String> = by_why
            .into_iter()
            .map(|(why, mut nodes)| {
                nodes.sort();
                let more = nodes.len().saturating_sub(Self::IDS_PER_REASON);
                nodes.truncate(Self::IDS_PER_REASON);
                let more = if more > 0 {
                    format!(" +{more}")
                } else {
                    String::new()
                };
                format!("{why}: {}{more}", nodes.join(" "))
            })
            .collect();
        (!parts.is_empty()).then(|| parts.join("; "))
    }
}

/// PipelineScheduler assembles a distributed inference pipeline
/// by selecting the best nodes for each layer range.
#[derive(Clone)]
pub struct PipelineScheduler {
    shared_state: Arc<SharedState>,
    /// [`Self::expected_whole_pace`] of the last plan this scheduler priced.
    whole_pace: Arc<std::sync::Mutex<Option<f32>>>,
    /// What THIS node's processor would manage on a 7B, pinned by a test.
    ///
    /// The real figure is measured on the machine the code runs on — which in
    /// a test is whatever CI runner happens to be executing, under whatever
    /// load. A loaded runner measured itself slow enough that a control arm
    /// that must stay local (short prompt, cards 900 ms away) went to the
    /// cards on paper, while the same test passed on a workstation
    /// (2026-09-03). A routing test that depends on the tester's memory
    /// bandwidth is not a test of routing.
    #[cfg(test)]
    local_processor_tokens_per_sec: Option<f32>,
    /// A model footprint in MB, so a test can make the whole-model hand-off
    /// gate run at all — see [`Self::with_delegation_footprint`].
    #[cfg(test)]
    delegation_footprint_mb: Option<u64>,
    /// Asks peers for fresh slices as `SWARMLLM_FRESH_ASK=1` would — see
    /// [`Self::asking_for_fresh_slices`]. The switch is read once a process,
    /// so a test cannot set it without setting it for every other test.
    #[cfg(test)]
    fresh_ask: bool,
}

/// A candidate node for layer ranges, with scoring metadata.
/// Whether the planner may ask a peer for a slice of a copy it holds loaded on
/// its own (FUTURE_WORK #574, [`NodeCandidate::fresh_arm`]). OFF until its field
/// A/B (a peer retiring its copy for the ask reloads from disk, and the 27B's
/// fresh loads on 12-16 were followed by a worker dying at the first prompt
/// pass): `SWARMLLM_FRESH_ASK=1` asks; without it every such slice is priced
/// as a view of the copy, as before. A peer honours an ask whatever this says
/// (`split::view::fresh_slice_on`), so the A/B needs only the asker's switch.
/// Read once a process.
pub(super) fn fresh_ask_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_FRESH_ASK").as_deref() == Ok("1"))
}

/// Whether a peer may be asked for a slice of its copy loaded on its own
/// ([`NodeCandidate::fresh_slice_offered`], #574), by its own word on every
/// count: it reads the ask (`features::FRESH_SLICE`), its worker for the model
/// is idle (`ResidentModelLayers::gives_way` is offered), and it holds a copy
/// serving slices that is WIDER than its card — a copy its card holds whole
/// already gives every slice of it the card, and a fresh load would only
/// spend a load to change nothing. Nor a peer that served the view when
/// asked lately (`SharedState::fresh_slice_declined_lately`).
fn offers_a_fresh_slice(
    reads_the_ask: bool,
    idle: bool,
    declined_lately: bool,
    card_layers: Option<u32>,
    held_ranges: &[crate::inference::process_pool::HeldRange],
) -> bool {
    reads_the_ask
        && idle
        && !declined_lately
        && card_layers.is_some_and(|card| {
            card > 0
                && held_ranges
                    .iter()
                    .any(|h| h.serves_slices && h.range.1.saturating_sub(h.range.0) > card)
        })
}

/// A single node may advertise multiple non-contiguous layer ranges (e.g.,
/// layers [0,2) and [10,14)) when the GGUF's alphabetical tensor ordering
/// scatters layers across byte-range shards.
#[derive(Debug, Clone)]
struct NodeCandidate {
    node_id: NodeId,
    shard_id: ShardId,
    /// All contiguous layer ranges this node can serve for the model.
    available_ranges: Vec<(u32, u32)>,
    /// How this node is reachable. Ranked before latency so the
    /// direct-beats-relayed guarantee holds for any latency values.
    reach: ReachTier,
    latency_ms: u32,
    load: f32,
    trust_score: f32,
    /// True if this node has shard 0 (token_embd.weight, needed for is_first).
    can_be_first: bool,
    /// True if this node has the final shard (output head, needed for is_last).
    can_be_last: bool,
    /// Region proximity score: 1.0 same region, 0.5 adjacent, 0.2 distant, 0.7 unknown.
    region_score: f32,
    /// Estimated tokens/s for a 7B Q4 model (from NodeCapability). 0 = unknown.
    /// Stays in those units — ratios and sorts compare it as it is; only a
    /// per-layer PRICE turns it into this model's milliseconds, through
    /// [`NodeCandidate::prior_ms_per_layer`].
    est_tokens_per_sec: f32,
    /// What one of THIS model's layers costs a token, in reference layers (a
    /// 7B Q4's): the model's active bytes per layer over the reference's
    /// ([`layer_work_for`]). The same for every candidate of one model; 1.0 when
    /// unknown, which prices as before #250.
    layer_work: f32,
    /// What one token of a prompt weighs crossing to this candidate's
    /// segment, in bytes ([`PromptRowWidth::bytes_per_token_to`]): the model's
    /// width in the encoding THIS peer reads, the transfer term's unit.
    activation_bytes_per_token: f32,
    /// What one decode step of THIS model costs the peer's own worker, per
    /// layer, in ms — the figure it publishes from timing the steps it ran
    /// (`ResidentModelLayers::decode_us_per_layer`, FUTURE_WORK #3 (f)), read
    /// through [`stated_decode_ms_per_layer`]. `None` for this node and for a
    /// peer that published none.
    ///
    /// A self-report, so it is a PRIOR, read only by
    /// [`Self::prior_ms_per_layer`]: anything THIS node measured of the peer
    /// still outranks it, and it can price the peer slower than its stated
    /// speed says, never faster.
    stated_ms_per_layer: Option<f32>,
    /// Observed per-layer latency EMA (ms/layer) for remote segments this peer
    /// served for us. None = no samples yet, use `est_tokens_per_sec` as proxy.
    /// Populated by `state.record_peer_segment_latency` after successful
    /// `forward_through_segments` hops. Used by the Parallax routing DP to
    /// replace the static capability estimate with live signal when available.
    observed_latency_ms_per_layer: Option<f32>,
    /// What `observed_latency_ms_per_layer` was timed on, read beside it
    /// (`SharedState::observed_ranking`); `None` (no figure, or its source
    /// unknown) prices as before. A figure from `TimedOn::PromptPasses`
    /// does NOT carry this node's round trip, so `parallax::vertex_cost_as`
    /// charges it as for an unmeasured peer (gotcha #1073: a 5090 217 ms
    /// away, only ever chained, read 3.0 ms a layer and priced near free).
    observed_latency_timed_on: Option<crate::daemon::state::TimedOn>,
    /// Observed per-layer latency EMA (ms/layer) for whole models this peer has
    /// run for us end to end — the *delegated* shape, carrying no per-token
    /// round trip. For the local node, what its own whole runs delivered
    /// (`SharedState::note_own_whole_run`, #3 (j3)), read only for its
    /// whole-model vertex. `None` for any peer we have never delegated to.
    /// Populated from `state.observed_delegated_ms_per_layer`.
    ///
    /// Kept apart from `observed_latency_ms_per_layer` because substituting one
    /// for the other is a measured mis-pricing, not a rounding error; see
    /// `parallax::vertex_cost`.
    observed_delegated_ms_per_layer: Option<f32>,
    /// What one VISIT to this peer costs before a single layer is computed, in
    /// ms, when the samples can tell that apart from the per-layer term.
    ///
    /// `None` — which is every peer until it has served segments of differing
    /// widths — prices exactly as before. Where it is present,
    /// `observed_latency_ms_per_layer` beside it is the fitted SLOPE rather than
    /// the proportional EMA, and the two are read together or not at all.
    ///
    /// **Why this term exists at all**: a peer given 2 of 32 layers took a
    /// chain from 152 ms/token to 3768 (gotcha #659). A purely proportional
    /// model prices those 2 layers at a sixteenth of the peer's cost, which is
    /// the mistake that put them there. → `PeerSpeed::decode_terms`.
    observed_fixed_ms_per_visit: Option<f32>,
    /// Expected attempts to get ONE intact reply out of this peer, from the
    /// measured fraction that arrive whole. 1.0 for the local node and for any
    /// peer whose path has been reliable or is unmeasured.
    ///
    /// A property of the path, not the hardware — see
    /// `PeerSpeed::delivery_intact_ratio`.
    expected_attempts: f32,
    /// Throughput this node has actually achieved to that peer, bytes/sec, or
    /// `None` when no forward large enough to measure it has completed.
    ///
    /// A property of OUR path to the peer, like `ack_srtt_ms` and for the same
    /// reason — never gossiped. Read by `parallax::vertex_cost`'s `transfer_ms`
    /// term; unknown charges nothing.
    goodput_bytes_per_sec: Option<u64>,
    /// True if this node is in our device pool (preferred for routing — free, trusted, low latency).
    is_pool_member: bool,
    /// Free GPU memory this node last advertised, in MB. `None` when it has no
    /// GPU, or has told us nothing.
    ///
    /// Self-reported, so it is only ever used to answer "could this peer
    /// plausibly run the whole model on its GPU" — never to rank peers against
    /// each other. See [`delegation_target`].
    gpu_vram_available_mb: Option<u64>,
    /// How many of this model's layers this peer could plausibly hold at once,
    /// from the free memory it last advertised. `None` means WE CANNOT TELL —
    /// the peer gossiped no capability, or gossiped zero (which is what every
    /// node before v0.3.103 sent, gotcha #330). See
    /// [`max_hostable_layers`] for why unknown must never exclude.
    max_hostable_layers: Option<u32>,
    /// The same figure with [`DELEGATE_VRAM_MARGIN`] spent — the peer taken at
    /// its word rather than held to a safety margin on top of it. `None` on
    /// exactly the same "we cannot tell" inputs as the field above.
    ///
    /// The first loosening a routing pass applies to a peer, because the margin
    /// above is what a relaxation is mostly trying to reclaim: a figure a
    /// moment out of date, where the peer may have freed memory since. Only
    /// the ceiling below lies past it — see [`parallax::CapacityBound`].
    max_hostable_layers_at_face_value: Option<u32>,
    /// The most layers of this model the peer could EVER hold: its admission
    /// estimator (`ModelProcessPool::segment_cost_curve`) applied to
    /// `NodeCapability::model_memory_ceiling_mb`. What the last two rungs of
    /// [`parallax::CapacityBound`] hold a peer to — they may plan past what it
    /// says is free NOW (an idle model it can unload, a stale reading), never
    /// past what no amount of freeing can give (a tester's report,
    /// 2026-10-07). `None` for this node, whose loader decides, and for a peer
    /// that advertises no ceiling: unknown, never "no room".
    ///
    /// Held to the room the peer has HAD lately where it publishes that, unless
    /// its word now gives it more (`ceiling_held_to_room_lately`, #550's
    /// figure): no amount of freeing gives a computer whose owner's programs
    /// hold its memory hour after hour more than it has had.
    max_hostable_layers_at_ceiling: Option<u32>,
    /// What this candidate's own prompts say of its rate, ms per (layer x
    /// token) — `SharedState::observed_prompt_rate`. `None` until one has been
    /// timed; `parallax::prefill_ms_per_layer` holds the prior to it.
    observed_prompt_rate: Option<crate::daemon::state::PromptRate>,
    /// The least a WHOLE-model run on this peer has been seen to pay per layer
    /// and prompt token — its hand-offs' first-token waits, a wait that ran
    /// out included (`SharedState::observed_whole_prompt_floor_ms_per_layer_token`,
    /// #430). A floor under a whole-model vertex's prompt price only
    /// (`parallax::prefill_ms_per_layer`); `None` for this node, which is never
    /// handed off to.
    observed_whole_prompt_floor_ms_per_layer_token: Option<f32>,
    /// What a round took this candidate as the LAST segment of a split
    /// (`SharedState::observed_tail_round`, #777): charged to a range that ends
    /// the model beyond its layers (`parallax::tail_beyond_its_layers_ms`).
    observed_tail_round: Option<crate::daemon::state::TailRound>,
    /// Whether this candidate's first device is a graphics card
    /// (`NodeCapability::models_run_on_card` for a peer). Used ONLY to pick
    /// which prefill-to-decode prior applies before a real measurement exists,
    /// and by [`Self::runs_all_on_card`]; never to rank peers against each
    /// other, which is what the peer's own speed figures are for.
    has_gpu: bool,
    /// The layer ranges this candidate's live worker for the model ALREADY
    /// holds: for the local node, on the device the request would use; for a
    /// peer, what it published (`ResidentModelLayers::ranges`, FUTURE_WORK #99)
    /// — empty for a peer that published none, which is then priced by
    /// [`PeerResidency`] alone, exactly as before.
    ///
    /// `max_hostable_layers` is room for layers NOT yet loaded on the local
    /// node; these are the layers that need none. The DP charges a segment
    /// [`Self::capacity_charge`] rather than its width, so a split a machine
    /// served a moment ago is still a plan it can make (#95), and a peer is not
    /// planned a range its loader must load afresh because it holds a
    /// DIFFERENT one of the same length (#99).
    held_ranges: Vec<crate::inference::process_pool::HeldRange>,
    /// What a peer that has not yet SAID what it holds of the model ran of it
    /// in this node's last reply (`SharedState::ranges_peer_ran`, #695). Read
    /// only by [`Self::cold_load_ms`]: the memory bounds stay as generous as
    /// `PeerResidency::WarmAmountUnknown` makes them. Empty everywhere else.
    ran_for_us: Vec<crate::inference::process_pool::HeldRange>,
    /// A peer's room for NEW layers, and what a layer it already holds still
    /// costs this prompt. `Some` only for a peer that published its ranges;
    /// see [`PublishedRoom`].
    published_room: Option<PublishedRoom>,
    /// Leading tokens of THIS request's prompt that this candidate's worker
    /// already holds in its prefix cache: this node's, as its worker reported
    /// (`cached_prefix::plan_prompt`), or a peer's, as this node handed it the
    /// prompt's opening within the last few minutes and the peer still holds
    /// the whole model (`PromptPlan::handed_off`, FUTURE_WORK #3 (c)).
    ///
    /// `parallax::vertex_cost` takes it off the prompt a WHOLE-MODEL run
    /// reads, and off nothing else: a whole-model run goes through `Generate`
    /// — here, or on the peer the hand-off sends it to — the one path that
    /// looks the cache up, and a segment of a split never does. **Never set it
    /// for a peer from its announcement** — `cached_prefix`'s module doc says
    /// why.
    cached_prefix_tokens: u32,
    /// Leading tokens of THIS request's prompt this candidate is believed to
    /// hold as one SEGMENT of a split, by the exact layer range it held them
    /// for — this node's own belief table, filled by the segments' answers
    /// after earlier prompt passes (`pipeline::split_prompt_cache`, #10).
    /// Read only through [`Self::prompt_tokens_held`].
    split_openings: Vec<((u32, u32), u32)>,
    /// What reading ONE layer of this model into memory costs this candidate
    /// before it can run it, in ms — [`cold_load_ms_per_layer`] of its own
    /// rate. `parallax::vertex_cost` charges it, once per request, on the
    /// layers the candidate would READ ([`Self::cold_load_ms`]), so a run it
    /// can serve off what it holds is free. 0 where [`PeerResidency`] says warm but cannot say which
    /// layers: that reading prices weights as resident, and so does this.
    ///
    /// A peer that must first load was predicted like a warm one — 4.5 s
    /// predicted, 46 s taken (FUTURE_WORK #129).
    cold_load_ms_per_layer: f32,
    /// How much of a load this request is not charged, in ms: 0, or
    /// [`load_a_trial_waives`] where it explores. Read only through
    /// [`Self::cold_load_ms`].
    load_waived_ms: f32,
    /// The most tokens THIS request's reply may use
    /// (`PromptPlan::reply_tokens_at_most`), the same on every candidate of a
    /// plan. Read only through [`Self::forward_passes`].
    reply_tokens_at_most: Option<u32>,
    /// How long this model's recent replies ran (`ReplyLengths::expected`),
    /// the same on every candidate of a plan; `None` until enough have been
    /// written. Read only through [`Self::forward_passes`].
    reply_tokens_expected: Option<u32>,
    /// The tokens a round of this model's recent splits driven from here
    /// yielded (`SplitRounds::tokens_per_round`), for a request that may guess
    /// ahead (`PromptPlan::may_guess_ahead`); the same on every candidate of a
    /// plan. `None` = one round a token. Read only through
    /// [`Self::rounds_entered`] — for a split whose LAST layers run here
    /// (`SplitTail::Here`); the search prices a split whose tail is another
    /// computer with [`Self::split_tokens_per_round_far_tail`] in its place
    /// (`parallax::priced_for_tail`, #3 (j5)). The greedy fallback, which
    /// cannot know a plan's tail while it builds it, reads this one.
    split_tokens_per_round: Option<f32>,
    /// The same for a split whose last layers run on ANOTHER computer
    /// (`SplitTail::Far`) — the shape whose guesses can flow to a card far
    /// away (`dsd_tree::FlowDraws::AtTheFarEnd`), measured apart (#3 (j5)).
    /// Read only by `parallax::priced_for_tail`.
    split_tokens_per_round_far_tail: Option<f32>,
    /// [`Self::split_tokens_per_round`] for a split whose FIRST layers run
    /// on another computer (`SplitRounds::far_head_tokens_per_round`,
    /// FUTURE_WORK #573): the block drafter guesses only beside this node's
    /// first segment, so such a split's yield is its own. Read only by
    /// `parallax::priced_for_head`, which puts it in the near tail's place.
    split_tokens_per_round_far_head: Option<f32>,
    /// The same for a split whose first AND last layers run on other
    /// computers; `parallax::priced_for_head` puts it in the far tail's place.
    split_tokens_per_round_far_head_far_tail: Option<f32>,
    /// The tokens a pass of this model's chains led by their HEAD yielded,
    /// timed on this node's clock against the plan's own price of a pass
    /// (`SplitRounds::led_tokens_per_round`, FUTURE_WORK #492), for a request
    /// a head may lead; the same on every candidate of a plan. `None` =
    /// one pass a token, as a led chain was always priced: measured only,
    /// never a prior. Read only through [`Self::led_passes`].
    split_tokens_per_round_led: Option<f32>,
    /// This model's replies guess ahead in a tree that flows wherever one can
    /// (`pipeline::DrafterUse::ForARecurrentTarget`: a recurrent target with the flow
    /// on); the same on every candidate of a plan. Such a split's yield is a
    /// flow's, which counts the round trips it waited, so it holds only for a
    /// plan whose every segment runs all on its card — the flow's own line
    /// (`dsd_tree::trees_wanted`). Read only through [`Self::rounds_entered`]
    /// and `parallax::priced_for_split` (gotcha #1321).
    guesses_only_in_a_flow: bool,
    /// The four split yields above as this model's splits measured them
    /// guessed WITHOUT the drafter it has (`SplitRounds::
    /// without_the_drafter_tokens_per_round`: the n-gram loop, the block
    /// drafter, the file's guess head) — measured only; the same on every
    /// candidate of a plan. Read only by [`the_plan_beside_the_drafter`], for a
    /// plain plan that leaves the drafter no room (gotcha #1323).
    yields_without_the_drafter: YieldsWithoutTheDrafter,
    /// For THIS node only: how wide one run of layers a fresh worker would take,
    /// card and processor together, for a model the loader would split across
    /// them (`ModelProcessPool::fresh_run_layers_for_planning`). `None` for every
    /// peer and wherever no such split is on offer.
    ///
    /// An allowance beside `max_hostable_layers`, not a larger value of it: the
    /// split is a spawn's and covers the one range a spawn loads, while every
    /// further range grows the worker on the card alone, which is what
    /// `max_hostable_layers` measures. So a plan giving this node a single run
    /// may use the run's WIDTH up to this; a plan giving it two or more is held
    /// to `max_hostable_layers` in layers added, as before (2026-10-08).
    fresh_run_layers: Option<u32>,
    /// The first layer the MODEL may be cut at
    /// (`split::GgufTensorMeta::first_cut`): 1, but for a model one of whose
    /// early layers reads the prompt's words. The same for every candidate, and
    /// here because each range is judged against its candidate.
    first_cut: u32,
    /// For THIS node only: the leading layers a split whose guesses flow to
    /// [`FlowCap::far`](crate::daemon::state::flow_balance::FlowCap::far) runs
    /// here at most, stepped from the flows' own stage times
    /// (`daemon::state::flow_balance`, FUTURE_WORK #504). Read only by the
    /// search's far-tail pass (`parallax::route_over`) as
    /// `parallax::route_each_tail` re-cuts the plan it chose. `None` for every
    /// peer, before a balance has stepped, and with `SWARMLLM_FLOW_BALANCE=0`.
    flow_cap: Option<crate::daemon::state::flow_balance::FlowCap>,
    /// How many layers of a range this candidate runs on its graphics card
    /// before the rest go to its processor — the loader's card/processor split
    /// (`process_pool::CardSplit`): a peer stating the processor's room beside
    /// its card (`NodeCapability::processor_beside_card`; its card's own bound),
    /// or this node where its loader would split the model
    /// (`ModelProcessPool::card_share_for_planning`). `None` runs every layer on
    /// one device, priced at `est_tokens_per_sec`. Read only through
    /// [`Self::layers_by_device`].
    ///
    /// A token's time is the sum of its layers' times, each on its own device
    /// (llama.cpp's partial offload behaves the same), so a range is priced
    /// per device. Priced at the WHOLE model's share instead, this node
    /// holding 17 of a 70B's 80 layers — 12 of which its card holds — was
    /// priced at 7.1 tokens a second against a computer in another country's
    /// 15.4, and was left out of the chain (2026-10-25).
    card_layers: Option<u32>,
    /// Its loader gives the processor the FIRST layers of a run that does not
    /// start the model, the card the run's end (#461 (4),
    /// `hybrid::RunPlace::Start`): this node by its own switch
    /// (`hybrid::processor_run_first`), a peer by its word
    /// (`features::PROCESSOR_RUN_FIRST`). `false` fills the card from the
    /// run's first layer, as every build before it. Read only through
    /// [`Self::layers_by_device`].
    processor_run_first: bool,
    /// This peer may be asked to load a slice of a copy it holds ON ITS OWN,
    /// not serve it as a view of that copy (FUTURE_WORK #574): a view runs on
    /// the devices the copy was loaded to, so a slice past the copy's card
    /// share runs on the processor. True only for a peer that advertises
    /// `features::FRESH_SLICE`, whose worker for the model is idle by its own
    /// word (`ResidentModelLayers::gives_way`), holding a copy wider than its
    /// card holds — and only with `SWARMLLM_FRESH_ASK=1` ([`fresh_ask_on`]). The search prices
    /// such a peer once more as [`Self::fresh_arm`]
    /// (`parallax::route_each_slice_mode`).
    fresh_slice_offered: bool,
    /// The share of a layer's decode a token spends reading routed experts
    /// ([`experts_share_for`]) — what a layer of a mixture-of-experts model
    /// beside the card reads on the processor while the card runs the rest:
    /// its loader keeps such a layer ON the card with its experts in the
    /// machine's memory (`process_pool::card_split`, #138 (3)). 0 for a dense
    /// model, whose layer beside the card is all processor work. The same for
    /// every candidate of one model. Read only through
    /// [`Self::decode_ms_by_device`].
    experts_share: f32,
    /// A worker of ANOTHER model holds memory on this peer that it does not
    /// give way yet (`NodeCapability::room_held_by_other_models`): room it may
    /// have again shortly, so a refusal short of this peer's room is reported
    /// as the holders' moment, not their size (#479, `OfferedMemory`). `false`
    /// for this node, whose room is its own loader's answer (#125).
    room_held_by_other_models: bool,
    /// The processor's speed for the layers past [`Self::card_layers`], in the
    /// units of `est_tokens_per_sec` (which is then the card's). 0 = unknown.
    processor_tokens_per_sec: f32,
    /// This node's conversation memory refused this request's prompt
    /// (`ModelProcessPool::admit_prompt`, #263), or a PEER's did when asked
    /// before the pass (`peer_prompt_fits_for_request`, #252 (b)) — its
    /// bounds then already hold the layers it said fit. Every layer a segment
    /// runs needs the prompt's cache, held weights or not, so while set
    /// [`Self::capacity_charge`] charges every layer a range runs — its WIDTH,
    /// plus, for a peer, its own weights' excess (#353; never below the width
    /// where the count was of caches, [`Self::prompt_fit_counts_caches`]) —
    /// and `max_hostable_layers` is the most layers this node may run in all — never only the new ones,
    /// or the re-plan rebuilds the plan whose layers it already held.
    prompt_memory_refused: bool,
    /// A PEER that refused this prompt said how many layers' CACHES fit, or
    /// did not say which count it gave (`swarmllm_types::LayersCounted`): a
    /// limit on how MANY layers it runs, wherever they are, every layer
    /// costing the prompt the same. Its range is then never charged below
    /// its width — a lighter range's weights buy its caches no room — while
    /// a heavier one still pays its weights ([`Self::capacity_charge`],
    /// [`Self::width_in_bound`]). Weighed by weight alone, 45 of a 70B's
    /// lightest layers charge 42.4 (2026-10-26).
    prompt_fit_counts_caches: bool,
    /// This node's loader or conversation memory has refused this request
    /// (`SharedState::local_memory_refused_for_request`), or a peer's
    /// conversation memory did when asked before the pass (#252 (b)). Every
    /// planner then holds it to `max_hostable_layers`, the relaxed passes
    /// included — the search's last rung already declines to plan past it, and
    /// the greedy fallback beneath it rebuilt the refused plan on its relaxed
    /// pass, three attempts in under a second on the #263 rig.
    memory_refused_this_request: bool,
    /// What pricing a chain its HEAD leads needs to know of this candidate
    /// (`parallax::chain_is_led_by_its_head`, FUTURE_WORK #3 (a)). Default
    /// (nothing known) prices every chain as driven from here.
    ring: parallax::RingFacts,
    /// What a range of this model really weighs on this node against the
    /// average its bounds count in — its end tables (field report #039; this
    /// node's own since #376, in its cost curve's layer). Read only through
    /// [`Self::capacity_charge`], [`Self::width_in_bound`] and
    /// [`Self::charge_in_bound`]; `None` charges the width, as before.
    range_weights: Option<crate::inference::process_pool::RangeWeights>,
}

/// Assumed load speed for a node that has not reported its own
/// (`NodeCapability::model_load_ms_per_gib` is `None` — a build before it, or
/// a node that has not yet timed a load), and for this node until its first
/// load is timed.
///
/// On the pessimistic side of a measured spread, as `UNKNOWN_COMPUTE_MS` is
/// for compute: this node's own 335 timed loads (2026-10-07) ran ~1.3 s/GiB
/// onto the card and ~4 s/GiB onto the processor; the slow end of the field is
/// ~26 s/GiB (an 8B on a processor peer, 2026-08-01) and over 25 s/GiB on a busy
/// Mac that had just restarted (2026-10-07). An unknown node is charged worse
/// than a typical measured one, so it never outranks a measured fast loader,
/// but not the worst ever seen, which would rule out every cold peer still on
/// an older build.
pub(super) const UNMEASURED_LOAD_MS_PER_GIB: u32 = 10_000;

/// What loading one layer costs a node, in ms: its rate (`ms_per_gib`, or
/// [`UNMEASURED_LOAD_MS_PER_GIB`] when it has none) × the model's bytes per
/// layer.
fn cold_load_ms_per_layer(ms_per_gib: Option<u32>, bytes_per_layer: u64) -> f32 {
    let rate = ms_per_gib.unwrap_or(UNMEASURED_LOAD_MS_PER_GIB) as f64;
    (rate * bytes_per_layer as f64 / (1u64 << 30) as f64) as f32
}

/// How much a peer that PUBLISHED its resident ranges can take on, in the
/// units the pipeline search charges.
///
/// **`max_hostable_layers` keeps its meaning for peers — TOTAL layers,
/// resident ones included** — because `delegation_target`, `standby_has_room`,
/// the greedy fallback and `cheapest_whole_model_peer` all read it that way.
/// The search alone needs the finer question, "what would THIS range cost that
/// peer", and a total cannot answer it: 12 resident layers credit any 12-layer
/// range, while the peer's loader keys ranges exactly and loads a different one
/// in full (FUTURE_WORK #99).
///
/// In bytes the question is `added × weights + width × kv <= usable`: new
/// layers need their weights and this prompt's KV, layers already held need
/// the KV alone (they have not paid for THIS prompt — gotcha #447). Divided
/// through by one new layer's full price (`weights + kv`), that is
/// `added + (width − added) × reused_share <= new_layers` — so the room is a
/// Cold-shaped bound and the charge is [`NodeCandidate::capacity_charge`].
///
/// **Neither side is rounded.** The reused layers' KV is a FRACTION of one new
/// layer, so a room rounded down to whole layers against a charge rounded up
/// refused a peer the range it holds whenever it had less than one new layer
/// free — however small this prompt's cache: 30 held layers of a 30B, 25
/// prompt tokens, ~1.5 MB of KV, refused at a room of 0 on the first two
/// rungs (FUTURE_WORK #3 (e), 2026-10-18).
#[derive(Debug, Clone, Copy, PartialEq)]
struct PublishedRoom {
    /// New layers (weights + this prompt's KV) its advertised free memory
    /// buys, with our safety margin, unrounded ([`room_for_new_layers`]).
    /// `None` = cannot tell, never "no room".
    new_layers: Option<f64>,
    /// The same, taken at its word — what `CapacityBound::PeersAtFaceValue`
    /// holds it to.
    new_layers_at_face_value: Option<f64>,
    /// What a layer it already holds costs this prompt, as a share of a new
    /// layer: `kv / (weights + kv)`. 0 when either is unknown.
    reused_share: f64,
}

/// What one of `model_id`'s layers costs a token, in reference layers — the
/// `layer_work` of every candidate for it (#250). Before this, every model's
/// layer was priced as a 7B Q4's: a 30B-A3B's ~4× too dear and a dense 32B's
/// ~2.3× too cheap against the network term, which is in real milliseconds.
/// 1.0, the old price, when this node holds no header for the model, when the
/// header does not say how many experts a token uses, or under
/// `SWARMLLM_LAYER_PRICE=reference` (the A/B switch, read once).
pub(crate) fn layer_work_for(state: &SharedState, model_id: &ModelId) -> f32 {
    static REFERENCE_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *REFERENCE_ONLY
        .get_or_init(|| std::env::var("SWARMLLM_LAYER_PRICE").is_ok_and(|v| v == "reference"))
    {
        return 1.0;
    }
    let active = state
        .gguf_meta_for(model_id)
        .and_then(|meta| meta.active_bytes_per_layer());
    active.map_or(1.0, layer_work_from_bytes)
}

/// The share of a layer's decode a token spends reading routed experts —
/// [`NodeCandidate::experts_share`] of every candidate for `model_id`, off its
/// header (`GgufTensorMeta::active_expert_share`). A layer of a
/// mixture-of-experts model beside a card keeps its attention, router and
/// shared expert on the card and only its routed experts in the machine's
/// memory (`process_pool::card_split` chooses it whenever the rest fits),
/// so the processor reads only the experts a token is routed to — priced as
/// a whole processor layer, Qwen3.6-35B-A3B on a 3060 holding it whole read
/// 1.39 ms a layer where it delivers ~0.7, and the hand-off that ran 35 tok/s
/// lost to a 4.5 tok/s split (FUTURE_WORK #481 (1), 2026-11-19). Prior art:
/// Fiddler (Kamahori et al. 2024, arXiv 2402.07033) keeps the non-expert
/// weights on the card and prices an expert in system memory as the
/// processor reading its weights once a token; llama.cpp's `--n-cpu-moe` is
/// the same layout. 0 (every layer beside a card priced as the processor's,
/// as before) for a dense model, a header this node does not hold, or under
/// `SWARMLLM_MOE_BESIDE_PRICE=processor` (the A/B switch, read once).
pub(crate) fn experts_share_for(state: &SharedState, model_id: &ModelId) -> f32 {
    static AS_PROCESSOR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *AS_PROCESSOR
        .get_or_init(|| std::env::var("SWARMLLM_MOE_BESIDE_PRICE").is_ok_and(|v| v == "processor"))
    {
        return 0.0;
    }
    state
        .gguf_meta_for(model_id)
        .and_then(|meta| meta.active_expert_share())
        .map_or(0.0, |share| share as f32)
}

/// What one token of a prompt weighs crossing to a segment: the model's own
/// width, read once a plan ([`Self::of`]), in the encoding the rows cross to
/// THAT peer in ([`Self::bytes_per_token_to`]). The unit of the transfer term
/// (`parallax::vertex_cost`), which divides it by a goodput measured in the
/// bytes that CROSSED.
///
/// Each value crosses as: f32 (4 bytes) with `inference.activation_compression`
/// off, read LIVE, or a prompt was charged a quarter of the bytes that cross
/// (v0.3.282 review); rotated at 5 bits (0.6875 bytes, `quant::rotated`) to a
/// peer that reads them — `pipeline_stream::prompt_rows_bits_to`, the same
/// answer the sender narrows by (#647); Q8_0 (34 bytes a 32 values) to any
/// other. Priced at Q8_0, a prompt's crossing to a reader was charged 1.55×
/// its bytes (2026-12-20). A peer's own setting is not known here; its default
/// is assumed — and so is a CHAINED hop's sender narrowing as this node does.
///
/// The nominal 4,096 wide in f32 (`parallax::ACTIVATION_BYTES_PER_TOKEN`)
/// where this node holds no header, a width no model has, or under
/// `SWARMLLM_TRANSFER_BYTES=nominal` (the A/B switch, read once), whatever the
/// peer. Priced at the nominal width, a 70B's prompt (8,192 wide, 8,704 bytes a
/// token) was charged 1.88× the bytes that cross, a 4,096-wide model's 3.8×
/// (2026-11-12). Prior art: Petals' `measure_network_rps` — bandwidth over the
/// model's `hidden_size` × the bits a value crosses as, per model; one
/// encoding for every server there, so the per-PEER encoding is ours.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PromptRowWidth {
    /// Values a token's row carries; `None` prices the nominal figure.
    values: Option<usize>,
    /// Whether the model's rows may cross rotated
    /// (`pipeline_stream::rows_may_rotate`, #672).
    rotates: bool,
}

impl PromptRowWidth {
    pub(crate) fn of(state: &SharedState, model_id: &ModelId) -> Self {
        static NOMINAL_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *NOMINAL_ONLY
            .get_or_init(|| std::env::var("SWARMLLM_TRANSFER_BYTES").is_ok_and(|v| v == "nominal"))
        {
            return Self {
                values: None,
                rotates: false,
            };
        }
        // The header first: whether the rows rotate is answered from memory.
        let values = state
            .gguf_meta_for(model_id)
            .map(|meta| meta.row_width())
            .filter(|&width| (64..=65_536).contains(&width));
        Self {
            values,
            rotates: crate::network::pipeline_stream::rows_may_rotate(model_id, state),
        }
    }

    /// The bytes one token's row crosses to `peer`'s segment in; `None` for
    /// this node's own, which crosses nothing and is priced as Q8_0.
    pub(crate) fn bytes_per_token_to(&self, state: &SharedState, peer: Option<&NodeId>) -> f32 {
        let Some(values) = self.values else {
            return parallax::ACTIVATION_BYTES_PER_TOKEN as f32;
        };
        let bytes_a_value = if !state.cfg().inference.activation_compression {
            4.0
        } else {
            crate::network::pipeline_stream::prompt_rows_bits_to(peer, self.rotates, state).map_or(
                34.0 / 32.0,
                crate::inference::quant::rotated::bytes_per_value,
            )
        };
        values as f32 * bytes_a_value
    }
}

/// A layer that reads `active_bytes_per_layer` per token, in reference layers:
/// over the 7B Q4 reference's bytes per layer
/// (`vram::MODEL_SIZE_7B_Q4_GB / parallax::BASELINE_LAYER_COUNT`, ~137 MB).
/// Decode is bound by the bytes it reads, which is what every node's stated
/// speed measures, so the price scales with them. Clamped to a range no real
/// model leaves (a 0.5B's layer is ~0.1, a 405B's ~13), so a garbled header
/// cannot price a model as free or as unrunnable.
pub(super) fn layer_work_from_bytes(active_bytes_per_layer: f64) -> f32 {
    let reference = f64::from(crate::model::auto_manage::vram::MODEL_SIZE_7B_Q4_GB) * 1e9
        / f64::from(parallax::BASELINE_LAYER_COUNT);
    ((active_bytes_per_layer / reference) as f32)
        .clamp(*LAYER_WORK_RANGE.start(), *LAYER_WORK_RANGE.end())
}

/// What a layer's weight is held to.
const LAYER_WORK_RANGE: std::ops::RangeInclusive<f32> = 0.02..=50.0;

/// The most a peer's published decode figure is read as, in µs per layer: 60 s.
/// A 405B at Q4 on a processor reading 5 GB/s spends ~0.4 s a layer, so nothing
/// real comes near it; past it a figure is held here rather than dropped, since
/// dropping it would price the peer FASTER than it says it is.
const STATED_DECODE_US_PER_LAYER_MAX: u32 = 60_000_000;

/// A peer's published decode figure (`ResidentModelLayers::decode_us_per_layer`)
/// as ms per layer, or `None` for none or for 0, which no timing produces
/// (FUTURE_WORK #3 (f)). [`NodeCandidate::prior_ms_per_layer`] only ever takes
/// it as a FLOOR under the stated speed, so a figure too small to be true
/// changes nothing; this bounds the other end, where a garbled one could
/// otherwise push a cost out of all proportion.
fn stated_decode_ms_per_layer(us_per_layer: Option<u32>) -> Option<f32> {
    us_per_layer
        .filter(|&us| us > 0)
        .map(|us| us.min(STATED_DECODE_US_PER_LAYER_MAX) as f32 / 1000.0)
}

/// One of a model's layers on a device stating `tokens_per_sec_7b`, in ms a
/// token: the 7B reference's token time over its `BASELINE_LAYER_COUNT`
/// layers, times what one of this model's layers weighs in reference layers
/// (`layer_work`) — `UNKNOWN_COMPUTE_MS` scaled the same way for a device
/// stating none. The one conversion from a stated speed: the routers' priors
/// ([`NodeCandidate::prior_ms_per_layer`]) and placement's price of a chain
/// (`auto_manage::coverage::near_chain`, #356) both read it.
pub(crate) fn stated_layer_ms(tokens_per_sec_7b: f32, layer_work: f32) -> f32 {
    let reference_layer_ms = if tokens_per_sec_7b > 0.0 {
        1000.0 / tokens_per_sec_7b / parallax::BASELINE_LAYER_COUNT
    } else {
        parallax::UNKNOWN_COMPUTE_MS
    };
    reference_layer_ms * layer_work
}

impl NodeCandidate {
    /// The static price of one of THIS model's layers on this candidate, in ms
    /// per token: its 7B-reference token time spread over the reference's
    /// `BASELINE_LAYER_COUNT` layers, times what one of this model's layers
    /// weighs in reference layers (`layer_work`). `UNKNOWN_COMPUTE_MS` — itself a
    /// reference-layer figure — scaled the same way when the candidate states no
    /// speed. The ONE prior from a stated speed: `parallax::vertex_cost` and the
    /// greedy fallback's [`PipelineScheduler::estimated_cost_per_layer`] both ask
    /// it, so a model's size reaches both routers or neither (#250). (Greedy keeps
    /// its own unknown-speed figure, `DEFAULT_COMPUTE_MS_PER_LAYER`, weighed by
    /// `layer_work` too.)
    ///
    /// **A peer's own timing of this model raises it, never lowers it**
    /// (`stated_ms_per_layer`, FUTURE_WORK #3 (f)). The stated speed is a
    /// memory-bandwidth figure for a 7B, and for the work a chain asks of a
    /// peer it was the optimistic side: a warm two-peer chain priced 2.3 s of
    /// compute took 19.4 s, and a chain its head leads is never timed from
    /// here, so nothing ever corrected it. Taking the larger keeps that fix
    /// whole while the new field adds no way to look FASTER than the stated
    /// speed already allows — a peer that wants work can only state a speed
    /// it was always able to state.
    /// A figure that is the peer's own word (`TimedOn::HeldSteps`: a chain
    /// hop's report of how long it held our steps, #427) never prices it
    /// FASTER than its stated speed — the rule its own published timing keeps
    /// (#3 (f)). Applied as the candidate is built, so the search, greedy and
    /// delegation all read the floored figure.
    fn floor_a_peers_own_word(mut self) -> Self {
        if self
            .observed_latency_timed_on
            .is_some_and(crate::daemon::state::TimedOn::is_the_peers_own_word)
        {
            let prior = self.prior_ms_per_layer();
            self.observed_latency_ms_per_layer = self
                .observed_latency_ms_per_layer
                .map(|held| held.max(prior));
        }
        self
    }

    fn prior_ms_per_layer(&self) -> f32 {
        let stated_speed = stated_layer_ms(self.est_tokens_per_sec, self.layer_work);
        self.stated_ms_per_layer
            .map_or(stated_speed, |timed| timed.max(stated_speed))
    }

    /// This peer's decode figure for a run that does NOT cross this node's
    /// link a step — a whole-model hand-off, a later segment of a led chain —
    /// where the only figure is a split's decode steps, which crossed it every
    /// step: the round trip (`latency_ms`) taken back out over the width those
    /// steps were timed at (`TimedOn::DecodeSteps`'s `layers`), never under
    /// `floor` (the per-device prior of the range priced: a split's figure
    /// describes ITS layers' devices, and a whole run may put more of them on
    /// the processor), never over the figure itself. `None` where the figure
    /// is not that shape: a fit with a visit term already holds the trip apart
    /// (`observed_fixed_ms_per_visit`), and a prompt-pass or a hop's own
    /// figure never carried it.
    ///
    /// Without it the split's figure was the hand-off's price "as an upper
    /// bound" until a hand-off was timed — and the bound kept the hand-off from
    /// ever being chosen to be timed: Qwen3.6-35B-A3B on a 3060 132 ms away
    /// read 5.86 ms a layer off a 26-layer split (152 ms a step, 132 of it the
    /// link), so its whole run was priced 234 ms a token where it delivers ~28
    /// (35 tok/s, 2026-11-19), and every request went to the 4.5 tok/s split.
    /// Prior art: Petals keeps a server's compute throughput and the client's
    /// ping as separate terms (`sequence_manager.py`), never one end-to-end
    /// figure.
    pub(super) fn decode_figure_off_our_link(&self, figure: f32, floor: f32) -> Option<f32> {
        if self.observed_fixed_ms_per_visit.is_some() || self.latency_ms == 0 {
            return None;
        }
        let Some(crate::daemon::state::TimedOn::DecodeSteps { layers, .. }) =
            self.observed_latency_timed_on
        else {
            return None;
        };
        if layers == 0 || !figure.is_finite() {
            return None;
        }
        let off_the_link = figure - self.latency_ms as f32 / layers as f32;
        Some(off_the_link.max(floor).min(figure))
    }

    /// This peer's decode figure for a segment entered from here every pass, as
    /// (ms a VISIT, ms a LAYER), where the figure holds both in one: decode
    /// steps timed at a single width, our round trip spread over it
    /// ([`Self::decode_figure_off_our_link`] says what the layers cost without
    /// it, the visit is what that took out). At the width it was timed at the
    /// two add up to the figure as it stands. `None` where nothing is spread: a
    /// fit already holds the visit apart, or the figure never carried the trip.
    ///
    /// Read as it stood, a narrower segment there paid for less of a trip that
    /// is crossed whole: gpt-oss-20b on 2026-12-26, Australia 142 ms away timed
    /// at 19.8 ms a layer over steps of 8, was given 5 layers for "99 ms a pass"
    /// instead of 8 for 158, and a processor and a second visit here took the 3
    /// between — for a computer that answers 5 layers in 21 ms and 8 in 22. Two
    /// widths later its own fit read 156 ms a visit and 1.2 a layer.
    ///
    /// ⚠ The trip is PART of what a visit costs, never the whole of it: what
    /// else the peer spends on one stays in the layers until a fit finds it
    /// (`observed_fixed_ms_per_visit`, gotcha #659).
    ///
    /// Prior art: Petals prices a server's blocks and the ping into its span as
    /// separate terms, the ping once an entry whatever the width
    /// (`sequence_manager.py`). A/B `SWARMLLM_VISIT_TRIP=spread`.
    pub(super) fn visit_and_layer_ms(&self, range: (u32, u32), ahead: u32) -> Option<(f32, f32)> {
        static SPREAD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *SPREAD.get_or_init(|| std::env::var("SWARMLLM_VISIT_TRIP").as_deref() == Ok("spread")) {
            return None;
        }
        let figure = self.observed_latency_ms_per_layer?;
        let layer =
            self.decode_figure_off_our_link(figure, self.prior_ms_per_layer_over(range, ahead))?;
        let Some(crate::daemon::state::TimedOn::DecodeSteps { layers, .. }) =
            self.observed_latency_timed_on
        else {
            return None;
        };
        Some(((figure - layer) * layers as f32, layer))
    }

    /// The same prior for a layer this candidate runs on its PROCESSOR beside a
    /// card ([`Self::card_layers`]), from `processor_tokens_per_sec`; its own
    /// timing is a floor here too.
    fn processor_prior_ms_per_layer(&self) -> f32 {
        let stated_speed = stated_layer_ms(self.processor_tokens_per_sec, self.layer_work);
        self.stated_ms_per_layer
            .map_or(stated_speed, |timed| timed.max(stated_speed))
    }

    /// The layers of `range` this candidate runs on its card and on its
    /// processor beside it: [`Self::card_layers`] of the run on the card — its
    /// first, or its last where the candidate places a run that does not start
    /// the model processor-first ([`Self::processor_run_first`]). Every layer
    /// on the one device it has where it splits nothing.
    ///
    /// `ahead`: layers of the SAME run this candidate is handed before `range`
    /// — a chain's segments on one machine back to back are one range to its
    /// loader (`PipelineScheduler::merge_contiguous`), which fills the card
    /// from the run's first layer, so they leave `range` only the card's rest.
    /// Priced each as if it began the run, three local segments of a 14B
    /// whose card holds 23 of its 48 layers read as all 48 on the card:
    /// 17.5 s against the 29.5 s of the same run priced whole (2026-10-29).
    ///
    /// A run served from a copy already loaded (`HeldRange`, a slice of it
    /// where its holder serves slices, #449) keeps that COPY's placement —
    /// a slice is a view of its weights on the devices they were loaded to
    /// (`split::view`), and the loader filled the card from the copy's first
    /// layer — so only the part of `range` inside the copy's first
    /// `card_layers` is on the card. Counted from `range`'s own start, the
    /// slice `[15..63)` of a 27B loaded `[0..64)` with 26 on the card read as
    /// 26 card layers where 11 are, and that split ran 2.5-3.1 tok/s against
    /// the same computer's 5.2-5.7 handed the whole model (2026-11-15). A
    /// fresh load keeps the loader's order from the run's start. Prior art:
    /// llama.cpp fixes each layer's device at load (`dev_layer[il]`) and
    /// every later use reads it. A/B `SWARMLLM_SLICE_PLACEMENT=start` (read
    /// once): every run counted from its own start, as before.
    ///
    /// **Counted by the COPY's own card layers** ([`HeldRange::card_layers`](
    /// crate::inference::process_pool::HeldRange::card_layers)), never by
    /// [`Self::card_layers`], which for a peer is what its card holds PLUS
    /// what its free room would take: loaded layers do not move onto a card
    /// that has room again. A 12 GB card running 35 of the 43 layers it had
    /// loaded of a 27B, 3 GB free beside them, was read as holding 45, so the
    /// range was priced all on the card while eight layers ran on its
    /// processor and each check took 71-101 ms where an all-card range takes
    /// 39 (2026-12-22). A copy with NONE of its layers on the card keeps the
    /// room's count: its next request may move it there
    /// (`worker_should_return_to_gpu`). A/B `SWARMLLM_COPY_CARD_COUNT=room`
    /// (read once).
    fn layers_by_device(&self, range: (u32, u32), ahead: u32) -> (u32, u32) {
        static FROM_THE_START: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static WITH_THE_ROOM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let width = range.1.saturating_sub(range.0);
        let Some(card) = self.card_layers else {
            return (width, 0);
        };
        let with_the_room = *WITH_THE_ROOM
            .get_or_init(|| std::env::var("SWARMLLM_COPY_CARD_COUNT").is_ok_and(|v| v == "room"));
        let run = (range.0.saturating_sub(ahead), range.1);
        let from_the_start = *FROM_THE_START
            .get_or_init(|| std::env::var("SWARMLLM_SLICE_PLACEMENT").is_ok_and(|v| v == "start"));
        // The layers a load of `loaded` puts on the card: its first `card`,
        // or its last where the processor takes a far run's first layers.
        let card_part = |loaded: (u32, u32), card: u32| {
            if self.processor_run_first && loaded.0 > 0 {
                (loaded.1.saturating_sub(card).max(loaded.0), loaded.1)
            } else {
                (loaded.0, loaded.0.saturating_add(card).min(loaded.1))
            }
        };
        if let Some(copy) = self
            .held_ranges
            .iter()
            .find(|held| !from_the_start && held.covers_without_a_load(run))
        {
            let its_own = copy.card_layers.filter(|&k| k > 0 && !with_the_room);
            let held = card_part(copy.range, its_own.unwrap_or(card));
            let on_card = held.1.min(range.1).saturating_sub(held.0.max(range.0));
            let on_card = on_card.min(width);
            return (on_card, width - on_card);
        }
        // A fresh load: counted from the run's first layer whichever end its
        // card takes. A run is priced piece by piece (`ahead`) and a piece does
        // not know where the run ends, so it cannot say which of its layers a
        // processor-first load leaves on the processor — but a run holds
        // `min(width, card)` on its card in either order, and a token's time
        // only sums its layers (`split_tokens_per_sec`), so the counts price
        // it exactly. Only a copy already loaded, whose end is known, is
        // placed by its order (above).
        let on_card = width.min(card.saturating_sub(ahead));
        (on_card, width - on_card)
    }

    /// The static prior for one of `range`'s layers, averaged over the devices
    /// they run on ([`Self::layers_by_device`], `ahead` as there) — the ONE
    /// prior a router prices an unmeasured range by (`parallax::vertex_cost`,
    /// greedy's `estimated_cost_per_layer`). [`Self::prior_ms_per_layer`]
    /// where every layer runs on one device.
    fn prior_ms_per_layer_over(&self, range: (u32, u32), ahead: u32) -> f32 {
        let (first, beside) = self.layers_by_device(range, ahead);
        if beside == 0 {
            return self.prior_ms_per_layer();
        }
        let (card, processor) = self.decode_ms_by_device(range, ahead);
        (card + processor) / (first + beside) as f32
    }

    /// A token's decode time over `range` at the priors, in ms, as (on the
    /// card, on the processor) — `ahead` as [`Self::layers_by_device`]. A
    /// layer beside the card is the processor's, except a mixture-of-experts
    /// layer's: its card reads all but the routed experts' share
    /// ([`Self::experts_share`]), its processor that share (#481 (1)). The ONE
    /// split of a range's decode by device: [`Self::prior_ms_per_layer_over`]
    /// sums it, `parallax::prompt_speedup_over` turns it into what a prompt
    /// token takes.
    pub(super) fn decode_ms_by_device(&self, range: (u32, u32), ahead: u32) -> (f32, f32) {
        let (first, beside) = self.layers_by_device(range, ahead);
        let card_layer = self.prior_ms_per_layer();
        let processor_layer = self.processor_prior_ms_per_layer();
        let on_card = first as f32 * card_layer;
        let share = self.experts_share.clamp(0.0, 1.0);
        if share > 0.0 {
            // On the card with its routed experts in the machine's memory.
            (
                on_card + beside as f32 * card_layer * (1.0 - share),
                beside as f32 * processor_layer * share,
            )
        } else {
            // A dense layer beside the card is the processor's whole.
            (on_card, beside as f32 * processor_layer)
        }
    }

    /// Layers of NEW memory this candidate needs to run `range` — its width,
    /// less what its live worker already holds, by the worker's own rules
    /// (`process_pool::layers_added_by`). The width for any candidate holding
    /// nothing.
    fn layers_it_would_add(&self, range: (u32, u32)) -> u32 {
        crate::inference::process_pool::layers_added_by(range, &self.held_ranges)
    }

    /// What loading `range` costs this candidate before it can start, in ms:
    /// its own per-layer load figure × the layers it would READ
    /// (`process_pool::layers_read_by`). The ONE formula for the charge —
    /// `parallax::vertex_cost` and the greedy fallback's
    /// [`PipelineScheduler::estimated_cost_per_layer`] both ask it, so a cold
    /// peer costs the same to both routers.
    ///
    /// Not the layers it would ADD: a range wider than the one a worker holds
    /// is loaded whole, the held one dropped first. A far card running
    /// `[17..48)` of a 14B for a split was priced 1.3 s for `[0..48)` — its 17
    /// missing layers — so the eighth question of a conversation left a split
    /// writing 20-42 tokens a second for the whole model there, 20 of its 48
    /// layers on the card, at 9-11 (FUTURE_WORK #693, 2026-12-22). A/B
    /// `SWARMLLM_WIDER_LOAD_PRICE=added` (read once).
    fn cold_load_ms(&self, range: (u32, u32)) -> f32 {
        static BY_THE_LAYERS_ADDED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let layers = if *BY_THE_LAYERS_ADDED
            .get_or_init(|| std::env::var("SWARMLLM_WIDER_LOAD_PRICE").is_ok_and(|v| v == "added"))
        {
            self.layers_it_would_add(range)
        } else {
            let held = if self.held_ranges.is_empty() {
                &self.ran_for_us
            } else {
                &self.held_ranges
            };
            crate::inference::process_pool::layers_read_by(range, held)
        };
        (self.cold_load_ms_per_layer * layers as f32 - self.load_waived_ms).max(0.0)
    }

    /// This peer as the search prices it ASKED to load its slice on its own
    /// (FUTURE_WORK #574) — `None` unless [`Self::fresh_slice_offered`]. The
    /// same peer, with the three things a fresh load changes, so every price
    /// that reads them agrees ([`Self::layers_by_device`],
    /// [`Self::layers_it_would_add`], [`Self::cold_load_ms`], the bound):
    /// - its copies serve no slices (`HeldRange::serves_slices` false): a run
    ///   inside one is a load, placed from its own first layer, charged its
    ///   width — a range it holds exactly still loads nothing;
    /// - its bound is its card ([`Self::card_layers`]), at every rung of the
    ///   relaxation: the peer gives way only where the slice loads WHOLLY on
    ///   its card (`process_pool::give_way_to_a_fresh_slice`), so the search
    ///   cuts the slice until it fits rather than price one the peer refuses;
    /// - its decode is priced at the priors: every figure measured on it was
    ///   measured on the copy's placement (`peer_speed` is kept per peer and
    ///   model, not per placement), and a figure blending the copy's processor
    ///   layers would price the fresh arm as the view it replaces;
    /// - it keeps none of this conversation's prompt (`split_openings`): a kept
    ///   prompt lives in the worker the fresh load retires (#10), so the fresh
    ///   arm reads the prompt whole.
    fn fresh_arm(&self) -> Option<NodeCandidate> {
        if !self.fresh_slice_offered {
            return None;
        }
        let card = self.card_layers.filter(|card| *card > 0)?;
        let mut fresh = self.clone();
        for held in &mut fresh.held_ranges {
            held.serves_slices = false;
        }
        fresh.published_room = None;
        fresh.max_hostable_layers = Some(card);
        fresh.max_hostable_layers_at_face_value = Some(card);
        fresh.max_hostable_layers_at_ceiling = Some(card);
        fresh.observed_latency_ms_per_layer = None;
        fresh.observed_latency_timed_on = None;
        fresh.observed_fixed_ms_per_visit = None;
        fresh.observed_delegated_ms_per_layer = None;
        fresh.observed_prompt_rate = None;
        fresh.observed_whole_prompt_floor_ms_per_layer_token = None;
        fresh.observed_tail_round = None;
        fresh.split_openings.clear();
        Some(fresh)
    }

    /// How many forward passes this request's per-token costs are charged
    /// for — by `parallax::vertex_cost`, and by greedy where it spreads the
    /// once-per-request terms over them: `ASSUMED_FORWARD_PASSES`, never more
    /// than the reply's own `max_tokens` allows.
    ///
    /// **A bound the request states, never a guess at its length.** A reply
    /// of `n` tokens takes at most `n` passes (one per token, fewer where a
    /// drafter guesses ahead), so capping the assumption can only remove
    /// passes that cannot happen; a larger budget leaves the assumption
    /// alone, because `max_tokens` is a loose ceiling (2048 by default).
    /// Measured (FUTURE_WORK #3, 2026-10-18, live node, three peers): six
    /// replies capped at 16 tokens ran at a median 0.49 of their price
    /// (0.10-1.08); priced at 16 passes the same rows read 0.97
    /// (0.25-1.41). A field report (2026-10-06) had `max_tokens=24` replies
    /// priced 16-19x their time. At least one pass, because the prompt pass
    /// itself crosses every hop.
    ///
    /// **And the expectation is how long this model's replies have run**, where
    /// enough have (`ReplyLengths::expected`, FUTURE_WORK #3 (b)) — in both
    /// directions: the same data priced 160-token replies at 2.49x and 2.62x
    /// under their time on two peers' hand-offs, by exactly their length ÷ 64.
    /// The request's own budget still caps it.
    fn forward_passes(&self) -> f32 {
        let expected = self
            .reply_tokens_expected
            .map_or(parallax::ASSUMED_FORWARD_PASSES, |n| n.max(1) as f32);
        self.reply_tokens_at_most
            .map_or(expected, |most| (most.max(1) as f32).min(expected))
    }

    /// How many passes the per-token costs of a chain its HEAD leads are
    /// charged for (`parallax::ChainRole::{LeadsTheChain, InLedChain}`,
    /// `led_hop_ms`): [`Self::forward_passes`], divided by the yield such
    /// chains of this model were MEASURED at here
    /// ([`Self::split_tokens_per_round_led`], #492) — at least one pass, the
    /// prompt's. Unmeasured, one pass a token: the head guesses with what IT
    /// holds, and a credit this node cannot check is the regression the 7B
    /// rig ran into (its head's drafter on the processor, led 9.4-10.2 tok/s
    /// against driven 13.1-20.4).
    fn led_passes(&self) -> f32 {
        let passes = self.forward_passes();
        match self.split_tokens_per_round_led {
            Some(per_pass) if per_pass > 1.0 => (passes / per_pass).max(1.0),
            _ => passes,
        }
    }

    /// How many ROUNDS the per-token costs of running `range` are charged
    /// for in a chain this node drives: [`Self::forward_passes`], divided —
    /// for a SEGMENT of a split — by the tokens a round of this model's recent
    /// splits yielded (`state.metrics.split_rounds`, FUTURE_WORK #3 (d)).
    ///
    /// A split driven from here guesses ahead on every guess-check path (the
    /// drafter's rounds and stream, the n-gram loop), so a reply crosses each
    /// hop and runs each segment once a round, not once a token — Leviathan et
    /// al.'s E[tokens per round] = (1−α^(γ+1))/(1−α), here MEASURED, as vLLM
    /// reports it ("mean acceptance length"). Unpriced, the splits with a
    /// drafter ran in 0.39 of their price on this node's rigs (n=25,
    /// 2026-10-15).
    ///
    /// Not for a whole model: a hand-off or a local generation runs in one
    /// worker, which guesses on its own and is timed doing so. Not for a chain
    /// its head leads: the head guesses with what IT holds, which this node
    /// has not measured — `led_hop_ms` and the led roles keep the passes.
    /// At least one round: the prompt pass crosses every hop.
    ///
    /// Nor for a range this candidate does not run all on its card
    /// ([`Self::runs_all_on_card`], `ahead` as [`Self::layers_by_device`])
    /// where the model guesses only in a flow
    /// ([`Self::guesses_only_in_a_flow`]): a flow's yield is counted in the
    /// round trips it waited, and a far end that runs layers on its processor
    /// queues the flow's forwards — 0.66 tokens a round on 12-17's 27B where
    /// the yield credited was 1.31, measured over an all-card far end (gotcha
    /// #1321). The plan as a whole is held to the same line by
    /// `parallax::priced_for_split`. A/B `SWARMLLM_YIELD_BY_PLACEMENT=0`.
    fn rounds_entered(&self, range: (u32, u32), ahead: u32, num_layers: u32) -> f32 {
        let passes = self.forward_passes();
        let whole_model = range.0 == 0 && range.1 == num_layers;
        if self.guesses_only_in_a_flow
            && yield_by_placement()
            && !self.runs_all_on_card(range, ahead)
        {
            return passes;
        }
        match self.split_tokens_per_round {
            Some(per_round) if !whole_model && per_round > 1.0 => (passes / per_round).max(1.0),
            _ => passes,
        }
    }

    /// Does this candidate run every layer of `range` on its card — `ahead` as
    /// [`Self::layers_by_device`]? The ONE planner answer to the flow's own
    /// question (`pipeline::every_segment_runs_on_a_card`): its first device
    /// is a card ([`Self::has_gpu`], `NodeCapability::models_run_on_card` for
    /// a peer) and nothing of the range goes beside it. Built from the same
    /// two answers that price the range per device, so the credit and the
    /// price cannot disagree about where the layers run.
    pub(super) fn runs_all_on_card(&self, range: (u32, u32), ahead: u32) -> bool {
        self.has_gpu && self.layers_by_device(range, ahead).1 == 0
    }

    /// Leading tokens of this request's prompt that running `range` here would
    /// not read again — the ONE answer both routers credit, as they share
    /// [`Self::cold_load_ms`]. A whole model: what this node's own worker holds
    /// ([`Self::cached_prefix_tokens`]). A segment of a split: what this
    /// candidate is believed to hold for exactly that range
    /// ([`Self::split_openings`]) — a worker keys its stored prompts by its
    /// layer range, so any other range holds none of them.
    ///
    /// Per vertex, while a split resumes only as far as EVERY segment holds
    /// (`split_prompt_cache::resume_at`): a plan pairing a credited segment
    /// with one that holds nothing is priced as if it resumed. That errs only
    /// where the holder is not the faster machine, by at most its credit, and
    /// the pass it then runs stores the prompt on every segment of the plan.
    fn prompt_tokens_held(&self, range: (u32, u32), num_layers: u32) -> u32 {
        if range.0 == 0 && range.1 == num_layers {
            self.cached_prefix_tokens
        } else {
            self.split_openings
                .iter()
                .find(|(held, _)| *held == range)
                .map_or(0, |(_, tokens)| *tokens)
        }
    }

    /// `figure` — whatever bound a pass holds this candidate to — never past
    /// what it could EVER hold ([`Self::max_hostable_layers_at_ceiling`]).
    /// The routine figures are already clamped where candidates are built;
    /// this is for a figure a rung computes itself (`None` on the last two).
    fn within_ceiling(&self, figure: Option<u32>) -> Option<u32> {
        clamp_to_ceiling(figure, self.max_hostable_layers_at_ceiling)
    }

    /// Whole layers `range` costs this candidate's layer bound: the layers it
    /// would add ([`Self::layers_it_would_add`]) — for the local node, room for
    /// new layers is exactly what its cap measures (#95); for a peer that
    /// published nothing, holding nothing we know of, it is the width, and its
    /// figure already folds in residency (`PeerResidency`) — or the width once
    /// this node's conversation memory refused the prompt
    /// ([`Self::prompt_memory_refused`]). What the search's running total of
    /// this node's layers adds up.
    fn layers_charged(&self, range: (u32, u32)) -> u32 {
        if self.prompt_memory_refused {
            return range.1.saturating_sub(range.0);
        }
        self.layers_it_would_add(range)
    }

    /// What `range` costs this candidate against the cap the pipeline search
    /// holds it to ([`parallax::CapacityBound`]), in new layers:
    /// [`Self::layers_charged`], plus — for a peer that published its ranges
    /// — the reused layers' share of this prompt's KV, a fraction of one new
    /// layer each, compared unrounded with an unrounded room (see
    /// [`PublishedRoom`]).
    ///
    /// Plus what the range's own weights cost beyond the average
    /// layers its bounds count in ([`process_pool::RangeWeights::excess_layers`](crate::inference::process_pool::RangeWeights::excess_layers)): the
    /// output head on a range that ends the model, the token table on one
    /// that starts it (field report #039).
    fn capacity_charge(&self, range: (u32, u32)) -> f64 {
        let charged = self.layers_charged(range);
        let base = match self.published_room {
            Some(room) => {
                let reused = range.1.saturating_sub(range.0).saturating_sub(charged);
                f64::from(charged) + f64::from(reused) * room.reused_share
            }
            None => f64::from(charged),
        };
        let excess = self
            .range_weights
            .as_ref()
            .map_or(0.0, |w| w.excess_layers(range, &self.held_ranges));
        if self.charged_at_least_its_width() {
            base + excess.max(0.0)
        } else {
            base + excess
        }
    }

    /// `range`'s width in layers of this peer's TOTAL bounds (the ones a
    /// count of every layer it is given is held to: `standby_has_room`,
    /// `plan_exceeds_offered_memory`): the width plus what its own weights
    /// cost beyond the average ([`process_pool::RangeWeights::excess_layers`](crate::inference::process_pool::RangeWeights::excess_layers),
    /// beside the ranges it holds — its total counts each of their layers as
    /// one, tables paid), rounded up. The width where nothing is known.
    fn width_in_bound(&self, range: (u32, u32)) -> u32 {
        let width = range.1.saturating_sub(range.0);
        self.range_weights.as_ref().map_or(width, |w| {
            let weighed = w.width_in_bound(range, &self.held_ranges);
            if self.charged_at_least_its_width() {
                weighed.max(width)
            } else {
                weighed
            }
        })
    }

    /// What `range` takes from [`Self::max_hostable_layers`], the bound
    /// `standby_has_room` holds a plan's every duty to — primaries and
    /// standbys alike. THIS node's bound is room to ADD beside what its worker
    /// holds (#95), so a range costs the layers it would add
    /// ([`Self::layers_charged`]: none for a range it holds loaded); once its
    /// conversation memory refused the prompt its bound is a total
    /// (`min(held + room, fit)`, #263), as a peer's always is, and a range
    /// costs its [`Self::width_in_bound`]. Charged its width, this node — card
    /// full, layers 0-13 loaded — was never a standby for a peer's 0-13, which
    /// would have added nothing (FUTURE_WORK #354 (a); `rooms_offered_at`
    /// reads the same figure the same way).
    fn charge_in_bound(&self, range: (u32, u32), local_node_id: &NodeId) -> u32 {
        if &self.node_id == local_node_id && !self.prompt_memory_refused {
            // Weighed as it loads, the ends' tables beside what it holds
            // (#376): a range ending the model costs its output head here too.
            let excess = self
                .range_weights
                .as_ref()
                .map_or(0.0, |w| w.excess_layers(range, &self.held_ranges));
            let charged = self.layers_charged(range);
            (f64::from(charged) + excess).ceil().max(0.0) as u32
        } else {
            self.width_in_bound(range)
        }
    }

    /// Whether a range is never charged below its width: this request's
    /// prompt was refused for its CACHES ([`Self::prompt_fit_counts_caches`]).
    fn charged_at_least_its_width(&self) -> bool {
        self.prompt_memory_refused && self.prompt_fit_counts_caches
    }

    /// Where a run from `start` may end, at most `end`, for its
    /// [`Self::width_in_bound`] to stay within `cap` — `start` when not even
    /// one layer does.
    fn furthest_end_in_bound(&self, start: u32, end: u32, cap: u32) -> u32 {
        (start + 1..=end)
            .rev()
            .find(|&e| self.width_in_bound((start, e)) <= cap)
            .unwrap_or(start)
    }
}

/// What a peer has told us about holding a model in memory.
///
/// Three states, and collapsing any two of them has a cost:
///
/// - [`Self::Layers`] — the peer published a resident-layer count for this
///   model (`NodeCapability::resident_layers`). The weights of those layers are
///   already paid for; anything beyond them is not.
/// - [`Self::WarmAmountUnknown`] — we have seen it serve this model recently but
///   it has published no count, which is every node on a build older than
///   2026-09-11. Priced exactly as before: every layer exempt. Reading this as
///   cold would charge full weights to every older peer and route around the
///   machines best placed to answer, which is the regression the additive
///   protocol rule exists to prevent.
/// - [`Self::Cold`] — nothing resident, so weights are charged in full.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PeerResidency {
    Layers(u32),
    WarmAmountUnknown,
    Cold,
}

/// Whether a peer's own last capability says it has NOTHING of `model_id`
/// loaded — it names no resident layers of it (#549 (b)). The chat line's
/// reading ("Loading the model…" while a hand-off waits on such a peer), and
/// the planner's only from a capability BUILT after the peer last served the
/// model (`SharedState::peer_model_is_warm`): a model the peer loaded since
/// its last capability (up to ~30 s ago) is missing from it, and pricing that
/// as cold would route around the best-placed machine. On the chat line the
/// same lag costs a moment's "Loading" before
/// the peer's read report or first token replaces it. Not silence: every
/// computer this node still talks to publishes the list (it dates from
/// 2026-09-11, and a build two releases behind is cut off,
/// `SharedState::cut_off_for`); no capability at all answers `false`.
pub(crate) fn peer_says_none_of_it_is_loaded(
    capability: Option<&swarmllm_types::NodeCapability>,
    model_id: &str,
) -> bool {
    capability.is_some_and(|cap| {
        !cap.resident_layers
            .iter()
            .any(|r| r.model_id == model_id && r.layers > 0)
    })
}

/// How many layers of a model a peer could plausibly hold, from the free
/// memory it last advertised — GPU first, else RAM.
///
/// **`None` means unknown and must never be read as zero.** A peer that
/// gossips no capability, or gossips a zero (every node before v0.3.103 sent
/// `vram_available_mb: 0`, gotcha #330), tells us nothing; refusing to route to
/// it would empty the candidate set during any rollout, and the swarm is always
/// mixed-version while one is in progress.
///
/// `margin` is the headroom demanded on top of the peer's own figure.
/// [`DELEGATE_VRAM_MARGIN`] is the routine value, for the same reason the
/// delegation path uses it: the advertised figure is free memory at the last
/// health tick, not a reservation, and the worker needs room for activations
/// and KV cache beyond the weights. `1.0` spends that headroom and takes the
/// peer at its word — which is as far as any relaxation may ever go, because
/// beyond it the number is no longer the peer's. See
/// [`parallax::CapacityBound`].
///
/// Why it exists: observed on the live swarm 2026-08-21, a request for
/// llama-3.1-8b was routed whole to a node that holds all 32 layers and is the
/// fastest advertised — and which refused it in 3 s, because its 6 GB card
/// cannot take an 8 GB model and its processor budget was already full. The
/// information to route around it was on the wire and nothing consulted it.
#[allow(clippy::too_many_arguments)]
fn max_hostable_layers(
    // The model's own layer count, and a ceiling on the answer. Nothing can
    // host more layers of a model than the model has, and without this the
    // warm branch below reports figures that are not about hosting at all.
    model_layers: u32,
    capability: Option<&swarmllm_types::NodeCapability>,
    // The model being planned: its own workers are held layers, other models'
    // idle ones room (`NodeCapability::memory_for_model_layers_mb`, #447).
    model_id: &str,
    bytes_per_layer: u64,
    residency: PeerResidency,
    // Headroom on top of the advertised figure: `DELEGATE_VRAM_MARGIN` for the
    // routine bound, `1.0` to take the peer at its word.
    margin: f64,
    // What THIS prompt's KV cache costs per layer on that peer — positions ×
    // bytes per position per layer, including the f16 mirror where its card
    // keeps one. 0 when the prompt length or the model's geometry is unknown.
    prompt_kv_bytes_per_layer: u64,
    // What THIS node has already committed to that peer and not yet seen
    // reported back — see `SharedState::peer_vram_commitments`. The advertised
    // figure is a snapshot up to 30 s old, so without this every request
    // scheduled inside one gossip window sees the same room and books it.
    committed_mb: u64,
) -> Option<u32> {
    // A peer that is already serving this model has already paid for its
    // WEIGHTS. The advertised figure is free memory RIGHT NOW (`health/monitor`
    // queries the card on every broadcast), so it EXCLUDES the weights of
    // anything resident — meaning the one node that certainly can hold the
    // model reports the least room for it, and charging it for the weights
    // would route around the best-placed machine in the swarm.
    //
    // This is gotcha #329 from the other side: "is it loaded?" and "would it
    // fit?" are different questions, and free memory only answers the second.
    //
    // It has NOT paid for this prompt's KV cache, which is why the prompt term
    // applies to a warm peer too. The capacity bound used to be weights-only:
    // a warm 6 GB card 500 ms away was handed 24 layers of an 8,111-token
    // prompt — ~2.4 GB of KV it did not have — and its worker died in
    // attention with `CUDA_ERROR_OUT_OF_MEMORY` 22 s in, with no standby
    // (gotcha #447).
    // What one more layer costs a peer that has not already paid for it.
    let full_price = bytes_per_layer.saturating_add(prompt_kv_bytes_per_layer);
    // Nothing known to charge: unknown never excludes (see the doc comment).
    // Each residency divides by a different thing, so each has its own "nothing
    // to divide by" case — a warm peer of unknown extent is charged KV alone,
    // while one that named a resident count still needs a per-layer weight in
    // order to price the layers beyond it.
    match residency {
        PeerResidency::WarmAmountUnknown if prompt_kv_bytes_per_layer == 0 => return None,
        PeerResidency::Cold | PeerResidency::Layers(_) if bytes_per_layer == 0 => return None,
        _ => {}
    }
    let usable_bytes = usable_bytes_for_layers(capability, model_id, margin, committed_mb)?;
    // Clamped by the model, because the warm branch above answers a narrower
    // question than its name. A warm peer is charged KV only, so with a short
    // prompt the divisor is a few hundred KB and the quotient is thousands —
    // `max_hostable_layers=14008` for a 32-layer model, reported from the field
    // on 2026-09-11 beside the same peer's cold reading of 97.
    //
    // The exemption itself is right as far as it goes: the advertised free
    // figure already excludes the weights of whatever is resident, so charging
    // for them again double-counts. What it cannot know is HOW MUCH is
    // resident — `peer_model_is_warm` answers about the MODEL, not its layers —
    // so it exempts every layer under consideration, including ones whose
    // weights the peer has not paid for. The ceiling does not fix that; it
    // bounds the damage and stops the number being nonsense. A peer that is
    // warm for part of a model and holds the rest only on disk can still be
    // credited with more than it can hold — see `docs/FUTURE_WORK.md`.
    // The exemption applies to the layers the peer ACTUALLY holds, and only
    // those. Beyond them it pays full weight plus KV like anyone else.
    //
    // `None` — a peer that has told us nothing — keeps the old shape: every
    // layer exempt, clamped by the model. That is generous, and deliberately
    // so; see the parameter's comment.
    let answer = match residency {
        // Priced as before: every layer exempt. Generous on purpose — see
        // `PeerResidency::WarmAmountUnknown`.
        PeerResidency::WarmAmountUnknown => {
            (usable_bytes / prompt_kv_bytes_per_layer.max(1)) as u32
        }
        PeerResidency::Cold => (usable_bytes / full_price.max(1)) as u32,
        PeerResidency::Layers(resident) => {
            // Resident layers still need THIS prompt's KV, which the peer has
            // not paid for. What they cost comes off the top; what is left buys
            // further layers at the full price.
            let kv_for_resident = prompt_kv_bytes_per_layer.saturating_mul(u64::from(resident));
            if kv_for_resident >= usable_bytes {
                // Not even the resident layers' KV fits, so this prompt cannot
                // use all of them however many weights are already in memory.
                (usable_bytes / prompt_kv_bytes_per_layer.max(1)) as u32
            } else {
                let spare = usable_bytes - kv_for_resident;
                let extra = (spare / full_price.max(1)) as u32;
                resident.saturating_add(extra)
            }
        }
    };
    Some(answer.min(model_layers))
}

/// The bytes a peer's advertised free memory leaves a model's layers, after
/// what this node has booked onto it since (`committed_mb`) and with `margin`
/// on top. `None` when it told us nothing — no capability, or a zero — which
/// is never "no room" ([`max_hostable_layers`]'s doc says why).
fn usable_bytes_for_layers(
    capability: Option<&swarmllm_types::NodeCapability>,
    model_id: &str,
    margin: f64,
    committed_mb: u64,
) -> Option<u64> {
    // A GPU node is judged on its card; a node with no card, on its RAM. This
    // mirrors `allocate_offline`, which asks the same question for capacity
    // planning — the worker subprocess can host layers in either.
    let free_mb = capability?.memory_for_model_layers_mb(model_id);
    if free_mb == 0 {
        // Not "no room": no information.
        return None;
    }
    // Subtract AFTER the zero test, because zero means "told us nothing" and
    // our own commitments cannot turn no information into a refusal. Saturating,
    // so an over-commitment reads as no room rather than wrapping to all of it.
    let free_mb = free_mb.saturating_sub(committed_mb);
    Some((free_mb as f64 * 1_048_576.0 / margin) as u64)
}

/// A peer's room for NEW layers of a model — each at its weights plus this
/// prompt's KV — UNROUNDED, for [`PublishedRoom`]: the Cold reading of
/// [`max_hostable_layers`] (which is this, rounded down) kept to the fraction,
/// because what a range it already holds costs is a fraction of one layer.
/// `None` where that function's Cold reading is.
fn room_for_new_layers(
    model_layers: u32,
    capability: Option<&swarmllm_types::NodeCapability>,
    model_id: &str,
    bytes_per_layer: u64,
    margin: f64,
    prompt_kv_bytes_per_layer: u64,
    committed_mb: u64,
) -> Option<f64> {
    if bytes_per_layer == 0 {
        return None;
    }
    let usable_bytes = usable_bytes_for_layers(capability, model_id, margin, committed_mb)?;
    let full_price = bytes_per_layer.saturating_add(prompt_kv_bytes_per_layer);
    Some((usable_bytes as f64 / full_price as f64).min(f64::from(model_layers)))
}

/// New layers a peer's PROCESSOR takes beside its card — each at its whole
/// weights plus this prompt's KV as a processor keeps it — from the room it
/// states (`NodeCapability::processor_beside_card`), with `margin` on top,
/// UNROUNDED. 0 for a peer that states none, which is then held to its card
/// alone, as before. Added to every bound a peer's card gives
/// ([`max_hostable_layers`] at both margins, [`room_for_new_layers`]), so a
/// card node is offered card layers plus these, the latter priced at its
/// processor's speed ([`NodeCandidate::card_layers`]).
fn layers_beside_card(
    capability: Option<&swarmllm_types::NodeCapability>,
    model_id: &str,
    bytes_per_layer: u64,
    prompt_kv_bytes_per_layer: u64,
    margin: f64,
) -> f64 {
    let Some((room_mb, _)) = capability.and_then(|c| c.processor_beside_card(model_id)) else {
        return 0.0;
    };
    let full_price = bytes_per_layer.saturating_add(prompt_kv_bytes_per_layer);
    if full_price == 0 {
        return 0.0;
    }
    room_mb as f64 * 1_048_576.0 / margin / full_price as f64
}

/// The rooms a peer that must LOAD `model_id` weighs that load against, as
/// `(card, machine)` in MB with `margin` on top and this node's bookings onto
/// it since its last report (`committed_mb`) taken off: on a card node the card
/// budget it states for a new load (`NodeCapability::card_room_for`) and the
/// system memory beside it (`processor_beside_card`, 0 where it states none);
/// on a processor node `None` and the budget it states
/// (`memory_for_model_layers_mb`). What `ModelProcessPool::fresh_load_room`
/// weighs a fresh load by (#483 (b) D1).
///
/// `None` where the peer says nothing a load is admitted against — no
/// capability, a zero, a card node predating `card_room_mb` (whose driver
/// figure keeps the reserve in), or a processor node stating no budget — so
/// the bound is read as before
/// ([`max_hostable_layers`]); never "no room".
/// `SWARMLLM_COLD_LOAD_PRICE=driver` prices a peer that must load the model
/// at the driver's free figure, each layer at its weights and the prompt's
/// cache, as before #483 (b) D1 — the control arm, inside one binary. Read at
/// each plan, so a test run can flip it.
/// What a peer's idle worker of another model would give back, counted from
/// that model's header where its node has not said so yet (#484): its card
/// layers' weights on the card, and 70% of the rest's in the machine — the
/// share of freed memory the node's own budget counts where its headroom binds
/// (`vram::RamBudget::headroom_after_reclaim`). Less than the node's own
/// figure, which adds the worker's caches and its process. `None` from a node
/// that does not say which of its layers its card runs.
fn gives_way_by_its_header(
    manifest: &ModelManifest,
    off_card: KeptOffTheCard,
    resident: &swarmllm_types::ResidentModelLayers,
) -> Option<swarmllm_types::GivesWay> {
    const MIB: u64 = 1024 * 1024;
    let on_card = resident.card_layers?.min(resident.layers);
    let card = u64::from(on_card).saturating_mul(weight_bytes_per_layer(manifest, off_card, true));
    let beside = u64::from(resident.layers - on_card)
        .saturating_mul(weight_bytes_per_layer(manifest, off_card, false));
    Some(swarmllm_types::GivesWay {
        card_mb: card / MIB,
        machine_mb: beside / 10 * 7 / MIB,
    })
}

fn cold_load_priced_as_before() -> bool {
    std::env::var("SWARMLLM_COLD_LOAD_PRICE").is_ok_and(|v| v.trim() == "driver")
}

fn cold_load_rooms(
    capability: Option<&swarmllm_types::NodeCapability>,
    model_id: &str,
    margin: f64,
    committed_mb: u64,
) -> Option<(Option<u64>, u64)> {
    let cap = capability?;
    let scaled = |mb: u64| (mb as f64 / margin) as u64;
    if cap.models_run_on_card() {
        let card = cap.card_room_for(model_id)?;
        let machine = cap.processor_beside_card(model_id).map_or(0, |(mb, _)| mb);
        return Some((
            Some(scaled(card.saturating_sub(committed_mb))),
            scaled(machine),
        ));
    }
    // Only a STATED budget is what its admission weighs; a node stating none
    // answers with the system's free reading, which it never promised.
    cap.ram_model_budget_mb?;
    let room = cap.memory_for_model_layers_mb(model_id);
    if room == 0 {
        return None;
    }
    Some((None, scaled(room.saturating_sub(committed_mb))))
}

/// KV-cache bytes ONE prompt position costs across ONE layer of `meta`'s model
/// on a node with (`device.on_card`) or without a graphics card, kept the way
/// that node says it keeps it (`device.keeps_half`).
///
/// The same arithmetic the worker charges at admission
/// (`kv_budget::kv_bytes_per_token` over `standard_kv_elems`), so the
/// coordinator's bound and the peer's refusal agree about the shape. A card
/// keeps the half cache (FUTURE_WORK #194) where its build says so
/// (`features::KV_HALF_ON_CARD`), a processor where it says so
/// (`features::KV_HALF_ON_PROCESSOR`, #174); a card that does not keeps f32
/// plus an f16 mirror of a GQA model's cache for the flash kernel, the same
/// elements again at half the width — 295 KB per position over Gemma-2's 24 middle layers,
/// mirror included, which is the figure the #447 worker ran out of memory
/// against. `layers::kv_storage_as_advertised` is the rule.
/// DeepSeek-style MLA caches wider decompressed heads and is priced LOW here;
/// the peer's own admission remains the backstop.
fn kv_bytes_per_position_per_layer(
    meta: &crate::inference::split::GgufTensorMeta,
    device: KvDevice,
) -> u64 {
    let (k, v) =
        crate::inference::split::kv_budget::standard_kv_elems(meta.head_count_kv, meta.head_dim);
    let storage = crate::inference::layers::kv_storage_as_advertised(
        device.on_card,
        device.keeps_half,
        device.keeps_8bit,
        crate::inference::layers::KvAttention::of(
            &crate::inference::model_arch::ModelArch::from_gguf_arch(&meta.architecture),
        ),
        meta.head_count,
        meta.head_count_kv,
        meta.head_dim,
    );
    let attention_layer = crate::inference::split::kv_budget::kv_bytes_per_token(1, k, v, storage);
    // An AVERAGE over the model's layers, because the bound it feeds counts
    // layers: only `layers_keeping_kv` of them keep a cache — one in four for
    // Qwen 3.5, whose others carry a fixed state (#228; the same layers
    // admission and the loader charge, `split::kv_layers`).
    let layers = meta.block_count.max(1) as u64;
    let keeping = meta.layers_keeping_kv(0, meta.block_count) as u64;
    attention_layer.saturating_mul(keeping).div_ceil(layers)
}

/// KV-cache bytes a prompt of `positions` costs ONE layer of `meta`'s model,
/// on average over its layers, on a node keeping its cache as `device` says —
/// what the bound on that node's room for this prompt charges per layer.
///
/// Each layer priced by its own shape off the header (`GgufTensorMeta::kv_layout`
/// → `KvLayout::growth_on_peer`), a sliding-window layer at most its window
/// where the node says its caches slide (`features::KV_WINDOW_SLIDES`) —
/// Gemma 4 12B on a processor at 32,768 positions is 4.2 GiB that way and was
/// 24 GiB charged flat, enough to bar a peer that would have admitted it
/// (#281 (4)). Without the layout (a serialized copy of the geometry), every
/// layer at every position, as [`kv_bytes_per_position_per_layer`] prices it.
fn prompt_kv_bytes_per_layer(
    meta: &crate::inference::split::GgufTensorMeta,
    device: KvDevice,
    positions: u32,
) -> u64 {
    let Some(layout) = meta.kv_layout.as_ref() else {
        return kv_bytes_per_position_per_layer(meta, device).saturating_mul(u64::from(positions));
    };
    layout
        .growth_on_peer(
            meta.block_count,
            device.on_card,
            device.keeps_half,
            device.keeps_8bit,
            device.slides_windows,
        )
        .bytes_for(positions as usize)
        .div_ceil(meta.block_count.max(1) as u64)
}

/// Where a node keeps a model's KV cache, as far as pricing it goes: on its
/// card or not, whether it keeps the half cache THERE, whether its processor
/// keeps 8-bit rows (#606), and whether its sliding-window layers keep only
/// their window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct KvDevice {
    on_card: bool,
    keeps_half: bool,
    keeps_8bit: bool,
    slides_windows: bool,
}

impl KvDevice {
    /// A node that says nothing: every layer keeps every position, the
    /// widest it could be charged.
    const PROCESSOR: Self = Self {
        on_card: false,
        keeps_half: false,
        keeps_8bit: false,
        slides_windows: false,
    };

    /// What `capability` says — the processor when it says nothing.
    fn advertised(capability: Option<&swarmllm_types::NodeCapability>) -> Self {
        use swarmllm_types::features::{
            supports, KV_HALF_ON_CARD, KV_HALF_ON_PROCESSOR, KV_Q8_ON_PROCESSOR, KV_WINDOW_SLIDES,
        };
        capability.map_or(Self::PROCESSOR, |c| {
            let on_card = c.models_run_on_card();
            Self {
                on_card,
                keeps_half: supports(
                    c.features,
                    if on_card {
                        KV_HALF_ON_CARD
                    } else {
                        KV_HALF_ON_PROCESSOR
                    },
                ),
                keeps_8bit: !on_card && supports(c.features, KV_Q8_ON_PROCESSOR),
                slides_windows: supports(c.features, KV_WINDOW_SLIDES),
            }
        })
    }
}

/// What one layer of `manifest`'s model costs a node's memory in weights, on
/// average — the file over its layers, less what its loader leaves on the disk
/// and, where the node's layers run on its card (`KvDevice::on_card`,
/// `NodeCapability::models_run_on_card`), what it keeps in the machine's memory
/// whatever the device (`GgufTensorMeta::kept_off_the_card`). What
/// [`max_hostable_layers`] divides a node's room by, and what a commitment to it
/// books: charged Gemma 4 E2B's 1.9 GB per-layer table, a 4 GB card could not
/// hold the 3.4 GB model whole (FUTURE_WORK #296). A load reads both devices'
/// share, so a load's price is the figure off the card.
fn weight_bytes_per_layer(
    manifest: &ModelManifest,
    off_card: KeptOffTheCard,
    on_card: bool,
) -> u64 {
    let elsewhere = off_card
        .on_disk
        .saturating_add(if on_card { off_card.in_memory } else { 0 });
    manifest.total_size_bytes.saturating_sub(elsewhere) / u64::from(manifest.num_layers.max(1))
}

/// How long the computer behind `capability` takes to read `layers` of a model
/// into memory, at the speed it timed itself — the planner's bytes a layer.
/// `None` where it never timed a load: what is charged for that
/// ([`UNMEASURED_LOAD_MS_PER_GIB`]) ranks computers, it tells nobody a time.
pub(crate) fn time_to_load_there(
    state: &SharedState,
    capability: &swarmllm_types::NodeCapability,
    model_id: &ModelId,
    layers: (u32, u32),
) -> Option<std::time::Duration> {
    let ms_per_gib = capability.model_load_ms_per_gib?;
    let manifest = state.model_registry.get_manifest(model_id)?;
    let off_card = state
        .gguf_meta_for(model_id)
        .map_or(KeptOffTheCard::default(), |m| m.kept_off_the_card());
    let bytes = weight_bytes_per_layer(&manifest, off_card, false)
        .saturating_mul(u64::from(layers.1.saturating_sub(layers.0)));
    Some(crate::inference::process_pool::time_to_read(
        bytes, ms_per_gib,
    ))
}

/// The bytes of `layers` that a prompt forward copies to the card of the
/// computer whose loaded copy is `resident`: what that copy keeps in the
/// machine's memory beside a card (`PromptReader::CardCopyingWeights`) — the
/// experts of its banked layers, or the layers its card does not run. 0 for a
/// copy wholly on its card, for one its processor reads, and where its computer
/// does not say. What a prompt pass is cut by before anything there was timed
/// (`pipeline::prompt_chunks`, #820).
pub(crate) fn bytes_a_prompt_copies(
    state: &SharedState,
    resident: &swarmllm_types::ResidentModelLayers,
    model_id: &ModelId,
    layers: (u32, u32),
) -> u64 {
    let beside = layers_a_prompt_copies(resident);
    if beside == 0 {
        return 0;
    }
    let Some(manifest) = state.model_registry.get_manifest(model_id) else {
        return 0;
    };
    let off_card = state
        .gguf_meta_for(model_id)
        .map_or(KeptOffTheCard::default(), |m| m.kept_off_the_card());
    let width = layers.1.saturating_sub(layers.0).min(resident.layers);
    weight_bytes_per_layer(&manifest, off_card, true)
        .saturating_mul(u64::from(width))
        .saturating_mul(u64::from(beside))
        / u64::from(resident.layers.max(1))
}

/// How many of a loaded copy's layers keep weights in the machine's memory that
/// a prompt reads on the card.
fn layers_a_prompt_copies(resident: &swarmllm_types::ResidentModelLayers) -> u32 {
    match (resident.expert_banks, resident.card_layers) {
        (Some(banks), _) => banks.banked_layers.min(resident.layers),
        (None, Some(on_card)) if on_card > 0 => resident.layers.saturating_sub(on_card),
        _ => 0,
    }
}

/// `(fixed_mb, per_layer_mb)` for a model whose header is not here: the
/// lightest layer its parts list names, and nothing else — no cache, no
/// process, no output head. Never more than the real curve
/// (`ModelProcessPool::segment_cost_curve`) charges, so it only says no where
/// that one would too. `None` where the list gives no size.
///
/// Without it a ceiling could not be read as layers and stood for "unknown",
/// which excludes nobody: on 2026-12-23 the route preview gave a 244 GB model
/// whole to a computer with 5 GB for models, and the model picker offered it
/// as ready beside the ones that run (#711).
fn curve_of_the_parts_alone(manifest: &ModelManifest) -> Option<(u64, u64)> {
    let lightest = manifest
        .shards
        .iter()
        .filter(|part| part.layer_range.1 > part.layer_range.0)
        .map(|part| part.size_bytes / u64::from(part.layer_range.1 - part.layer_range.0))
        .min()?;
    let per_layer_mb = lightest / (1024 * 1024);
    (per_layer_mb > 0).then_some((0, per_layer_mb))
}

/// How far away a peer may be and still be handed a whole model, in ms.
///
/// The number that matters most here. A previous attempt at this (2026-08-03,
/// reverted in `cbbed678`) sent a request to a machine in another country while
/// one five milliseconds away was available: five minutes, then failure. This
/// bounds the damage a wrong decision can do — a peer inside this budget is on
/// the same LAN or metro, so being wrong about it costs a little latency rather
/// than the request.
///
/// **Calibrated against measured values, 2026-08-18, not from network
/// intuition.** This is `peer_registry.latency_ms`, an application-level health
/// round trip, so it carries queueing and processing time and is far larger and
/// noisier than a raw ping. Sampled on a live node:
///
/// | peers | observed |
/// |---|---|
/// | same machine / LAN | 2-134 ms (2-3 ms once idle) |
/// | other continent | 447-484 ms |
///
/// 200 ms sat 1.5x above the worst local reading and 2.2x below the best
/// remote one. The first attempt at this constant was 50 ms, which read as
/// obviously generous for a LAN and in fact **excluded a peer on the same
/// machine** whenever either node was busy — the feature would have shipped
/// inert on exactly the loaded nodes that need it.
///
/// **Raised to 1000 ms on 2026-08-31, because the premise behind 200 changed.**
/// That value was chosen to admit LAN and metro peers and exclude another
/// continent, on the reasoning that a nearby peer bounds the damage of a wrong
/// decision. In a swarm this size the nearest GPU frequently IS a continent
/// away, and the measurement says delegating to it is not the damage — it is
/// the win:
///
/// | route | measured |
/// |---|---|
/// | GPU peer at 585-611 ms, whole model (the delegation shape) | **21-25 tok/s** |
/// | this node's own processor fallback, same class of model | 9-10 tok/s |
///
/// So a peer 3x outside the old bound served **~2.3x faster than not
/// delegating at all**, and 200 ms made the feature unreachable for every peer
/// in the fleet — the only one inside it had no GPU. That is the same failure
/// the 50 ms value had, one order of magnitude out.
///
/// **Raising the ceiling cannot make a near peer lose to a far one.**
/// `candidates` arrives sorted pool-first, then reachability, then latency, so
/// the first survivor is still the nearest qualifying peer; a wider bound only
/// adds fallbacks where there were none. The compute advantage is gated
/// separately and unchanged ([`DELEGATE_MIN_CPU_SPEEDUP`]), so this bounds the
/// network cost only.
///
/// 1000 ms covers the observed fleet (worst peer 665 ms) with room for the
/// queueing this figure carries — that headroom is #331's lesson, not padding.
/// **This is still a threshold on a proxy.** The honest version compares
/// predicted delegated time against local processor time and needs no constant
/// at all; see `docs/FUTURE_WORK.md`.
const DELEGATE_MAX_LATENCY_MS: u32 = 1000;

/// How recently a peer must have served a model for us to treat it as still
/// holding it — the same figure a forward's budget is sized by, so the two
/// can never disagree about whether a peer is warm.
use crate::inference::pipeline::PEER_MODEL_WARM_TTL_SECS;

/// Minimum trust before this node will hand a peer a whole prompt.
///
/// **Deliberately equal to `credit::trust::DEFAULT_TRUST`, and compared with
/// `>=`.** A peer we have merely met sits exactly at the default, so a fresh
/// pair of machines on one LAN — the case this whole path exists for — is
/// eligible immediately. Anything stricter would make the feature inert on the
/// setups that need it, which is a failure mode this codebase has shipped
/// before. What it does exclude is a peer whose record has actually gone bad:
/// a failed spot check costs 0.1, a signature violation 0.2.
///
/// A peer with no `peer_registry` entry at all scores 0.3 (`get_peer_metrics`)
/// and is correctly refused — we would be sending a plaintext prompt to
/// something we know nothing about.
///
/// **Equal to `DEFAULT_TRUST` today, but no longer DEFINED as it.** Written as
/// `= DEFAULT_TRUST`, the two numbers could never be moved apart, and raising
/// the score a fresh peer starts on — for any unrelated reason, in a different
/// module — would silently move the bar that decides who may read a user's
/// prompt in cleartext. They are two separate decisions that currently agree,
/// and `the_privacy_bar_and_the_starting_score_agree_by_choice` fails the build
/// if they stop agreeing, so the coincidence has to be re-affirmed rather than
/// inherited. Suggested by the contributor who reported the trust ratchet
/// (issue #21) as the part of `docs/FUTURE_WORK.md` § "The plaintext-prompt
/// trust bar…" worth doing on its own, precisely because it changes no
/// behaviour.
const DELEGATE_MIN_TRUST: f32 = 0.5;

/// How much faster a peer must look before it is handed a model it will run on
/// its PROCESSOR, as a multiple of what this node would manage.
///
/// A peer with a graphics card that fits the model is a clear improvement over
/// our own processor fallback and needs no speed comparison. A peer that will
/// also use its processor is not obviously better at all, so it has to prove a
/// wide margin — wide enough that being wrong about it still leaves the request
/// no worse off than staying here.
///
/// **This became possible to check honestly only on 2026-08-18.** Until then
/// every processor-only node advertised `estimate_tokens_per_sec_7b(50.0,
/// false)` — a hardcoded bandwidth assumption, so an eight-channel server and a
/// fanless mini-PC both claimed exactly 1.70 tokens/s. Comparing those numbers
/// would have been comparing a constant with itself.
/// `inference::mem_bandwidth` measures the machine instead.
const DELEGATE_MIN_CPU_SPEEDUP: f32 = 2.0;

/// Headroom required on top of the model's estimated size before believing a
/// peer can host it, as a multiplier.
///
/// The peer's free VRAM is self-reported and a moment out of date, and our size
/// estimate is for OUR placement of the model. Requiring a clear margin rather
/// than a bare fit keeps a borderline case on the local node, where the outcome
/// is merely slow instead of a failed hand-off.
const DELEGATE_VRAM_MARGIN: f64 = 1.2;
/// Does this standby cover the whole of `range`, and so stand a chance of
/// taking that segment over?
///
/// The one predicate behind both the plan's coverage report and the failover
/// search in `pipeline::distributed::failover_segment`. A standby is chosen per
/// segment, so its range is normally an exact match — but the failover search
/// scans the whole list, and a standby for a DIFFERENT segment covers nothing
/// it needs.
pub(crate) fn standby_covers(standby: &PipelineSegment, range: (u32, u32)) -> bool {
    standby.layer_range.0 <= range.0 && standby.layer_range.1 >= range.1
}

/// **The single answer to "what could take this layer range over?"** — one
/// standby that covers it outright, or several that tile it between them.
///
/// A standby used to have to hold the whole of a failed segment by itself. On a
/// swarm of many small holders that is often nobody, so a segment the swarm
/// could collectively have replaced had no stand-in at all and the reply ended
/// (`docs/FUTURE_WORK.md` #17). Several nodes covering a range between them can
/// stand in for it, in order, exactly as the primary chain does.
///
/// **A whole-range standby is always preferred** and is returned as a
/// single-element cover, so the common case keeps its existing behaviour down
/// to the node chosen. A tiling is only assembled when no single standby
/// qualifies.
///
/// The tiling is greedy from `range.0`: at each step take the untried standby
/// that starts at or before the frontier and reaches FURTHEST past it, which
/// minimises the number of hops — each hop is a network round trip on the token
/// path. It answers `None` unless the frontier reaches `range.1`, so a partial
/// tiling is never returned: handing back a cover with a hole in it would
/// produce a reply assembled from layers that were never run, which is the
/// silent-wrongness this whole path exists to prevent.
///
/// `tried` bars machines this request has already failed on, so a retry cannot
/// re-pick one and wait for it twice.
pub(crate) fn standby_cover_for<'a>(
    standbys: &'a [PipelineSegment],
    range: (u32, u32),
    tried: &[NodeId],
) -> Option<Vec<&'a PipelineSegment>> {
    let usable = |s: &&PipelineSegment| !tried.contains(&s.node_id);

    if let Some(whole) = standbys
        .iter()
        .find(|s| usable(s) && standby_covers(s, range))
    {
        return Some(vec![whole]);
    }

    let mut cover: Vec<&PipelineSegment> = Vec::new();
    let mut frontier = range.0;
    while frontier < range.1 {
        let next = standbys
            .iter()
            .filter(usable)
            // Not already in this cover — one node may legitimately appear
            // twice in `standbys` for different segments, but using the same
            // entry twice in one cover would loop.
            .filter(|s| !cover.iter().any(|c| std::ptr::eq(*c, *s)))
            .filter(|s| s.layer_range.0 <= frontier && s.layer_range.1 > frontier)
            .max_by_key(|s| s.layer_range.1)?;
        frontier = next.layer_range.1;
        cover.push(next);
    }
    (!cover.is_empty()).then_some(cover)
}

/// Could this candidate actually STAND IN for `segment_layers` more layers, on
/// top of the `already_committed` layers this same plan has already given it?
///
/// [`standby_covers`] asks whether a node HOLDS the range. This asks whether it
/// could RUN it — the two questions that #452 (the planner) and #454
/// (delegation) each had to learn to separate, on the third and last path that
/// assigns layers to a machine.
///
/// **Why the running total, and not the bound alone.** A standby is chosen per
/// segment, and one node can be picked for several — the local node especially,
/// since `find_standbys` sorts it first on the sound reasoning that a node
/// holding everything is the most reliable fallback there is. Each choice was
/// weighed against nothing at all, so a 16 GB processor-only Mac mini holding
/// 12 of a 48-layer 14B became the standby for all four remote segments. Three
/// of them failed over to it in turn during one request, it was charged +9 and
/// +8 layers on top of its own 12, and at 29 of 48 the worker process was
/// killed — losing a reply that had already streamed 238 tokens over ~10
/// minutes (gotcha #462).
///
/// The plan said `standbys=4`. It had capacity to be one. HA practice has a
/// name for that: a cluster at high utilisation is "HA capable on paper" and
/// cannot actually fail over, because nothing ever checked that the spare
/// capacity was really spare.
///
/// The accounting is the one Kubernetes' scheduler uses for the same hazard —
/// a node's resources are decremented as each assignment is *decided*, not when
/// it is bound, so later decisions in the same pass see the reduced capacity
/// ("assumed pods"). Ours is simpler because a plan is built synchronously in
/// one pass, so a running tally is all it takes.
///
/// **Primary duty counts.** A node that is primary for one segment and standby
/// for another must be able to run both at once, which is exactly what happens
/// when the second segment's holder dies.
///
/// **Standbys are charged at FULL weight, not discounted by the chance of
/// being used.** Two reasons. `charge_additional_segment` never gives a range
/// back — a worker charged for a failed-over segment holds it for its life —
/// so the memory genuinely accumulates. And this cannot lose a standby that
/// would have worked: one that does not fit is refused by that same charge with
/// a 503, and `find_standbys` picks only one candidate per segment, so before
/// this the request simply died. Choosing a candidate that fits instead is a
/// strict improvement; where none fits there was never a standby, and
/// `segments_without_standby` now says so honestly rather than counting a
/// fiction (gotcha #451's lesson, on the other side).
///
/// `None` still means unknowable and never excludes — the contract
/// [`max_hostable_layers`] sets, and the reason a mixed-version swarm keeps
/// working during a rollout.
pub(crate) fn standby_has_room(
    max_hostable_layers: Option<u32>,
    already_committed: u32,
    segment_layers: u32,
) -> bool {
    match max_hostable_layers {
        None => true,
        Some(cap) => already_committed.saturating_add(segment_layers) <= cap,
    }
}

/// Could anything take over the segment(s) `node_id` is serving in this plan?
///
/// **The question the ACK fast-fail actually needs**, as opposed to "does this
/// request have any standby at all". Standbys are chosen PER SEGMENT, so a
/// five-segment plan with one standby reports `standbys=1` while four segments
/// have no backup whatsoever — and abandoning a silent peer is only justified
/// by the failover it enables (Dean & Barroso, *The Tail at Scale*: the point
/// of a second copy is that it goes to a DIFFERENT replica). Without one,
/// giving up converts a slow success into a hard 503; measured on the live
/// swarm, a peer's result arrived 1.6 s after it had been abandoned and was
/// discarded (gotcha #386).
///
/// This became more exposed, not less, once standbys stopped being assigned to
/// machines that could not run them (`standby_has_room`, gotcha #464): segments
/// that used to carry a fictional standby now honestly carry none, and the
/// per-request count would have gone on fast-failing every one of them.
///
/// **Unknown keeps the OLD behaviour, which is to fast-fail.** A peer we cannot
/// place in the plan is a path this check cannot see — a chain hop, a
/// tensor-parallel member — and those behaved this way before the standby gate
/// existed. Same reasoning as the caller treating a missing pipeline entry as
/// "yes".
pub(crate) fn peer_segment_has_standby(
    segments: &[PipelineSegment],
    standbys: &[PipelineSegment],
    node_id: &NodeId,
) -> bool {
    let mut serves_something = false;
    for seg in segments.iter().filter(|s| s.node_id == *node_id) {
        serves_something = true;
        if standbys.iter().any(|s| standby_covers(s, seg.layer_range)) {
            return true;
        }
    }
    // Not a segment holder we can see: keep the pre-gate behaviour.
    !serves_something
}

/// Layers of its bound each node is already on the hook for as a PRIMARY in
/// this plan, each segment charged as a standby is
/// ([`NodeCandidate::charge_in_bound`]: what it adds for this node, what it
/// loads for a peer — a tail's output head included) — the bare width only for
/// a node with no candidate.
///
/// Seeds the running tally in `find_standbys`. A node can appear more than
/// once: under prompt privacy the local node holds both ends of a boomerang,
/// so it is primary twice before any standby is considered. Seeded with bare
/// widths, this node's loaded primaries used up room they never took, and a
/// peer's tail was counted short of what it loads (#354 (a)).
fn primary_layer_commitments(
    segments: &[PipelineSegment],
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
) -> HashMap<NodeId, u32> {
    let mut m: HashMap<NodeId, u32> = HashMap::new();
    for seg in segments {
        let layers = candidates
            .iter()
            .find(|c| c.node_id == seg.node_id)
            .map_or(seg.layer_range.1.saturating_sub(seg.layer_range.0), |c| {
                c.charge_in_bound(seg.layer_range, local_node_id)
            });
        *m.entry(seg.node_id.clone()).or_insert(0) += layers;
    }
    m
}

/// Does this plan hand some PEER more layers than it offered to take?
///
/// The single reading of "planned past the swarm's memory" (#218), asked of the
/// FINISHED plan so it holds whichever rung of the search, or the greedy
/// fallback's unbounded pass, produced it. The offer is the peer's own figure
/// with our margin spent (`max_hostable_layers_at_face_value`) — the line
/// `parallax::CapacityBound` says no bounded pass may cross. A peer that did not
/// say is never exceeded: unknown is not "no room".
///
/// This node is left out. Its figure is room to ADD beside what it already
/// holds (`layers_it_would_add`), not a total, and its own loader's refusal
/// already reaches the caller as `LocalMemoryUnavailable`.
///
/// Each segment is weighed as what it loads (`NodeCandidate::width_in_bound`:
/// a range ending the model carries its output head, field report #039), as
/// the search that made the plan weighed it.
fn plan_exceeds_offered_memory(
    segments: &[PipelineSegment],
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
) -> bool {
    primary_layer_commitments(segments, candidates, local_node_id)
        .keys()
        .filter(|node| *node != local_node_id)
        .any(|node| {
            let theirs: Vec<&NodeCandidate> =
                candidates.iter().filter(|c| &c.node_id == node).collect();
            let Some(weigher) = theirs.first() else {
                return false;
            };
            let given: u32 = segments
                .iter()
                .filter(|s| &s.node_id == node)
                .map(|s| weigher.width_in_bound(s.layer_range))
                .sum();
            theirs
                .iter()
                .filter_map(|c| c.max_hostable_layers_at_face_value)
                .max()
                .is_some_and(|offered| given > offered)
        })
}

/// Layers the holders of a model offered to take between them: each computer
/// counted once, at the smaller of the layers it holds and what it offered.
/// `None` when any of them did not say — no total can be stated then.
///
/// What the caller is told when a plan past these offers is refused ("room for
/// about 17 of its 48 layers"), so it reads the same figure the plan was
/// checked against — with each holder's own room beside it.
fn rooms_offered(
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
) -> (Option<u32>, Vec<crate::error::HolderRoom>) {
    rooms_offered_at(candidates, local_node_id, |c| {
        c.max_hostable_layers_at_face_value
    })
}

/// [`rooms_offered`] at any figure — what a plan that cannot be made at the
/// holders' CEILINGS reports (`short_of_memory`), with the same arithmetic —
/// and each holder's own room beside the total (`error::HolderRoom`), so the
/// refusal names who is short and by how much (field report 2026-10-31).
///
/// This node's `max_hostable_layers` is room to ADD beside what its worker
/// already holds (`NodeCandidate::layers_it_would_add`), not a total, so what
/// it carries is that room AND the layers it holds — the reading
/// `plan_exceeds_offered_memory` leaves it out for. Counted as its room alone,
/// a re-plan's refusal told the caller the 70B's holders had "room for about 67
/// of its 80 layers" while this node held the other 13 (FUTURE_WORK #350,
/// 2026-10-25). The figure asked can already be a total — a fresh worker's run
/// (`fresh_run_layers`, which its offer is the larger of), or every layer here
/// once its conversation memory refused the prompt (`prompt_memory_refused`,
/// #263: `min(held + room, fit)`) — so it is the larger of the two readings,
/// and after a refusal the figure alone (the pre-release review of v0.3.255).
fn rooms_offered_at(
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
    figure: impl Fn(&NodeCandidate) -> Option<u32>,
) -> (Option<u32>, Vec<crate::error::HolderRoom>) {
    let mut order: Vec<&NodeId> = Vec::new();
    let mut held: HashMap<&NodeId, Vec<(u32, u32)>> = HashMap::new();
    // `None` once any of the node's candidates did not say.
    let mut offered: HashMap<&NodeId, Option<u32>> = HashMap::new();
    let mut busy: std::collections::HashSet<&NodeId> = std::collections::HashSet::new();
    for c in candidates {
        let is_local = &c.node_id == local_node_id;
        let o = figure(c).map(|o| {
            if is_local && !c.prompt_memory_refused {
                let holds: u32 = c
                    .held_ranges
                    .iter()
                    .map(|h| h.range.1.saturating_sub(h.range.0))
                    .sum();
                o.max(c.max_hostable_layers.unwrap_or(0).saturating_add(holds))
            } else {
                o
            }
        });
        if !held.contains_key(&c.node_id) {
            order.push(&c.node_id);
        }
        held.entry(&c.node_id)
            .or_default()
            .extend(c.available_ranges.iter().copied());
        let best = offered.entry(&c.node_id).or_insert(Some(0));
        *best = best.zip(o).map(|(b, o)| b.max(o));
        if c.room_held_by_other_models {
            busy.insert(&c.node_id);
        }
    }
    let holders = order
        .iter()
        .map(|node| {
            let holds = layers_in(&held[node]);
            crate::error::HolderRoom {
                holder: if *node == local_node_id {
                    "this computer".to_string()
                } else {
                    node.to_string()
                },
                holds,
                room: offered[node].map(|room| room.min(holds)),
                room_held_by_other_models: busy.contains(node),
                paused: None,
            }
        })
        .collect();
    let total = offered.values().all(Option::is_some).then(|| {
        layers_carried(
            held.into_iter()
                .map(|(node, ranges)| (ranges, offered[node].unwrap_or(0))),
        )
    });
    (total, holders)
}

/// How many layers `ranges` cover, each counted once.
fn layers_in(ranges: &[(u32, u32)]) -> u32 {
    let mut sorted = ranges.to_vec();
    sorted.sort_unstable();
    let (mut count, mut reached) = (0u32, 0u32);
    for (from, to) in sorted {
        let from = from.max(reached);
        if to > from {
            count += to - from;
            reached = to;
        }
    }
    count
}

/// A peer's `figure` never past its `ceiling` — what it could EVER hold: the
/// smaller of the two when both are known, the one that is known otherwise,
/// `None` (unknown, never "no room") when neither is.
fn clamp_to_ceiling(figure: Option<u32>, ceiling: Option<u32>) -> Option<u32> {
    match (figure, ceiling) {
        (Some(figure), Some(ceiling)) => Some(figure.min(ceiling)),
        (figure, ceiling) => figure.or(ceiling),
    }
}

/// A peer's [`NodeCandidate::max_hostable_layers_at_ceiling`] held to the room
/// it has had lately or the room it states now, whichever holds more:
/// `ceiling`, its whole ceiling as layers; `now`, the most its own figure gives
/// it on any rung (the peer at its word; `None` read as none, since a peer
/// publishing `lately` states its budget, and a stated 0 is what reads as
/// `None` there — `usable_bytes_for_layers`); `lately`, the layers the room it
/// published as having stood holds (`process_pool::layers_room_stood_runs`,
/// #550's figure). `lately` of `None` — a card node, a build before v0.3.347,
/// the A/B — leaves the ceiling as it was.
///
/// The ceiling is the bound the last two rungs plan a peer at
/// ([`parallax::CapacityBound::peer_cap`]), every rung is clamped to it, and it
/// is the room [`short_of_memory`] reports. 2026-12-16, on the live swarm: a US
/// processor machine stating a 0 MB model budget in 44 of 45 plans (its
/// owner's programs hold the rest; 72 MB the most it kept through any half
/// hour of six) was planned at its ceiling, 18 of Qwen3.8-27B's layers on the
/// FIRST rung, refused in 0.4 s, and planned around only on the retry —
/// every request, from every computer. Never below `now`, so a peer with room
/// now is planned exactly as before; the stood figure takes the ceiling's place
/// only where the peer's word today is no better. A/B `SWARMLLM_PLAN_BY_ROOM=0`.
fn ceiling_held_to_room_lately(
    ceiling: Option<u32>,
    now: Option<u32>,
    lately: Option<u32>,
) -> Option<u32> {
    match (ceiling, lately) {
        (Some(ceiling), Some(lately)) => Some(ceiling.min(lately.max(now.unwrap_or(0)))),
        (ceiling, _) => ceiling,
    }
}

/// The A/B switch for [`ceiling_held_to_room_lately`]: `SWARMLLM_PLAN_BY_ROOM=0`
/// plans a peer at its whole ceiling past its current figure, as before.
fn plan_by_room_lately() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_PLAN_BY_ROOM").as_deref() != Ok("0"))
}

/// [`clamp_to_ceiling`] for an unrounded room ([`PublishedRoom`]).
fn clamp_room_to_ceiling(room: Option<f64>, ceiling: Option<u32>) -> Option<f64> {
    let ceiling = ceiling.map(f64::from);
    match (room, ceiling) {
        (Some(room), Some(ceiling)) => Some(room.min(ceiling)),
        (room, ceiling) => room.or(ceiling),
    }
}

/// Layers a set of computers could carry between them: the most layers that
/// can each be given to ONE computer holding it, none given more than it
/// could take — a maximum flow from the layers to the computers. The one
/// arithmetic behind "room for about N of its L layers" (`rooms_offered_at`)
/// and auto-manage's "do its holders carry this model"
/// (`auto_manage::coverage`, #231).
///
/// It summed each computer's own figure (the smaller of the layers it holds
/// and what it could take) until #346, which counted a layer once for every
/// computer holding it: four holding the same 10 layers "carried" 40. A 70B's
/// four holders summed to all 80 of its layers while 67 could be placed
/// (2026-10-25) — so nothing fetched what they lacked, and a holder shedding
/// parts was never stopped. Layers held by the same computers are one node of
/// the network (a stretch between two neighbouring ends of anybody's range),
/// so its size follows the ranges, not the layers.
pub(crate) fn layers_carried(holdings: impl IntoIterator<Item = (Vec<(u32, u32)>, u32)>) -> u32 {
    let holders: Vec<(Vec<(u32, u32)>, u32)> = holdings
        .into_iter()
        .map(|(ranges, could_take)| (merged_ranges(ranges), could_take))
        .filter(|(ranges, could_take)| *could_take > 0 && !ranges.is_empty())
        .collect();
    let mut ends: Vec<u32> = holders
        .iter()
        .flat_map(|(ranges, _)| ranges.iter().flat_map(|&(a, b)| [a, b]))
        .collect();
    ends.sort_unstable();
    ends.dedup();
    // Node 0 is the source, 1 the sink, then one per computer, then one per
    // stretch of layers somebody holds.
    let mut network = FlowNetwork::new(2 + holders.len());
    for (h, (ranges, could_take)) in holders.iter().enumerate() {
        let held: u32 = ranges.iter().map(|(a, b)| b - a).sum();
        network.add_edge(2 + h, 1, held.min(*could_take));
    }
    for pair in ends.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let holding: Vec<usize> = holders
            .iter()
            .enumerate()
            .filter(|(_, (ranges, _))| ranges.iter().any(|&(s, e)| s <= a && b <= e))
            .map(|(h, _)| h)
            .collect();
        if holding.is_empty() {
            continue;
        }
        let stretch = network.add_node();
        network.add_edge(0, stretch, b - a);
        for h in holding {
            network.add_edge(stretch, 2 + h, b - a);
        }
    }
    network.max_flow(0, 1)
}

/// `ranges` sorted, empty ones dropped, overlapping or touching ones joined.
fn merged_ranges(mut ranges: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    ranges.retain(|(a, b)| b > a);
    ranges.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    merged
}

/// A flow network with whole-number capacities, solved by shortest augmenting
/// paths (Edmonds–Karp). Edges are stored in pairs: `e ^ 1` is `e`'s reverse.
struct FlowNetwork {
    adjacent: Vec<Vec<usize>>,
    to: Vec<usize>,
    room: Vec<u32>,
}

impl FlowNetwork {
    fn new(nodes: usize) -> Self {
        Self {
            adjacent: vec![Vec::new(); nodes],
            to: Vec::new(),
            room: Vec::new(),
        }
    }

    fn add_node(&mut self) -> usize {
        self.adjacent.push(Vec::new());
        self.adjacent.len() - 1
    }

    fn add_edge(&mut self, from: usize, to: usize, capacity: u32) {
        for (a, b, c) in [(from, to, capacity), (to, from, 0)] {
            self.adjacent[a].push(self.to.len());
            self.to.push(b);
            self.room.push(c);
        }
    }

    fn max_flow(&mut self, source: usize, sink: usize) -> u32 {
        let mut total = 0u32;
        loop {
            // The edge each node was first reached by; the source has none.
            let mut via: Vec<Option<usize>> = vec![None; self.adjacent.len()];
            let mut queue = std::collections::VecDeque::from([source]);
            while let Some(node) = queue.pop_front() {
                if node == sink {
                    break;
                }
                for &e in &self.adjacent[node] {
                    let next = self.to[e];
                    if self.room[e] > 0 && next != source && via[next].is_none() {
                        via[next] = Some(e);
                        queue.push_back(next);
                    }
                }
            }
            if via[sink].is_none() {
                return total;
            }
            let mut push = u32::MAX;
            let mut node = sink;
            while let Some(e) = via[node] {
                push = push.min(self.room[e]);
                node = self.to[e ^ 1];
            }
            let mut node = sink;
            while let Some(e) = via[node] {
                self.room[e] -= push;
                self.room[e ^ 1] += push;
                node = self.to[e ^ 1];
            }
            total = total.saturating_add(push);
        }
    }
}

/// The answer when no plan fits what the holders could EVER hold: not enough
/// memory among them, and retrying cannot help (#218's variant, raised before
/// any peer is asked rather than after one refuses).
///
/// Only where every layer HAS a holder. Where some layer has none, the holders
/// are not all known — a node minutes after its start, the swarm's holdings
/// still arriving — and that is the gap, which the router waits on and plans
/// again (`assembly_failed_for_lack_of_holders`). Greedy walks the layers in
/// order and met a full holder before the gap: on 2026-10-26, 3 min after a
/// restart, a 70B was refused "not enough memory, trying again won't help"
/// with two holders of layers 0-54 known (one capped at 23) and nobody yet
/// known for layers 54-80; the peer holding all 80 was a candidate 20 s later.
/// Petals answers a block no server is known to hold the same way
/// (`MissingBlocksError`, retried by the request path as its table fills).
fn short_of_memory(
    candidates: &[NodeCandidate],
    num_layers: u32,
    local_node_id: &NodeId,
) -> SwarmError {
    let model_id = candidates
        .first()
        .map(|c| c.shard_id.model_id.0.clone())
        .unwrap_or_else(|| "this model".to_string());
    if let Some((from, to)) = first_layers_held_by_nobody(candidates, num_layers) {
        return SwarmError::ModelIncompleteInSwarm {
            model_id,
            layer: from,
            span: crate::error::describe_missing_layers(from, to),
        };
    }
    // **This node has no ceiling** — its loader decides — and the ceiling rungs
    // hold it to none unless its memory refused this request, when every
    // planner holds it to `max_hostable_layers` (`memory_refused_this_request`).
    // Unbounded, it can take every layer it holds. Read as "did not say", it
    // made the whole total unknown: a 70B refused for over an hour with this
    // node among its holders said only "do not have room for all 80 of its
    // layers", while a peer offered 9 of the 17 it held (field report 2026-10-31).
    let (layers, holders) = rooms_offered_at(candidates, local_node_id, |c| {
        room_at_ceiling(c, local_node_id)
    });
    SwarmError::SwarmShortOfMemory {
        model_id,
        room: crate::error::describe_room_by_holder(layers, num_layers, &holders),
        other_build: String::new(),
    }
}

/// The figure [`short_of_memory`] weighs each candidate at: its advertised
/// ceiling, this node's own reading where it has none (see there).
fn room_at_ceiling(c: &NodeCandidate, local_node_id: &NodeId) -> Option<u32> {
    if c.max_hostable_layers_at_ceiling.is_some() || &c.node_id != local_node_id {
        c.max_hostable_layers_at_ceiling
    } else if c.memory_refused_this_request {
        c.max_hostable_layers
    } else {
        Some(layers_in(&c.available_ranges))
    }
}

/// [`short_of_memory`]'s verdict weighed again beside the holders that are
/// PAUSED (`Scheduler::holders_paused_for_a_moment`, #483 (b)), which are no
/// candidates and so not in it: where their layers would close the gap
/// (`error::paused_holders_would_close_the_gap`) the holders' moment —
/// `HoldersDeclined`, try again shortly — else the shortfall with them named.
/// Any other error, or no paused holder, passes unchanged. The planners raise
/// the verdict deep inside greedy, so it is weighed here, where every plan's
/// error passes on its way out.
fn short_of_memory_beside_paused(
    error: SwarmError,
    candidates: &[NodeCandidate],
    num_layers: u32,
    local_node_id: &NodeId,
    paused: &[crate::error::HolderRoom],
) -> SwarmError {
    let SwarmError::SwarmShortOfMemory { model_id, .. } = &error else {
        return error;
    };
    if paused.is_empty() {
        return error;
    }
    let (layers, mut holders) = rooms_offered_at(candidates, local_node_id, |c| {
        room_at_ceiling(c, local_node_id)
    });
    holders.extend(paused.iter().cloned());
    if crate::error::paused_holders_would_close_the_gap(layers, num_layers, &holders) {
        if let Some(reason) = crate::error::describe_paused_holders(num_layers, &holders) {
            return SwarmError::HoldersDeclined {
                model_id: model_id.clone(),
                reason,
                other_build: String::new(),
            };
        }
    }
    SwarmError::SwarmShortOfMemory {
        model_id: model_id.clone(),
        room: crate::error::describe_room_by_holder(layers, num_layers, &holders),
        other_build: String::new(),
    }
}

/// The first run of layers `[from, to)` no candidate holds, or `None` where
/// every layer of the model has a holder.
fn first_layers_held_by_nobody(
    candidates: &[NodeCandidate],
    num_layers: u32,
) -> Option<(u32, u32)> {
    let mut ranges: Vec<(u32, u32)> = candidates
        .iter()
        .flat_map(|c| c.available_ranges.iter().copied())
        .filter(|(a, b)| a < b)
        .collect();
    ranges.sort_unstable();
    let mut covered = 0u32;
    for (a, b) in ranges {
        if covered >= num_layers {
            return None;
        }
        if a > covered {
            return Some((covered, a.min(num_layers)));
        }
        covered = covered.max(b);
    }
    (covered < num_layers).then_some((covered, num_layers))
}

/// Indices of the segments no standby covers — the ones whose holder failing
/// takes the whole request down.
///
/// Reported alongside the plan because a plain count could not answer the
/// question anyone asks of it. A three-segment boomerang whose middle is held
/// by the only peer that has those layers logs `standbys=1`, and that one
/// standby covers an end segment: the count says "there is a backup", the
/// request then fails with "NO standby available", and both lines are true.
/// A tester read the pair as a contradiction and was right to (gotcha #451).
pub(crate) fn segments_without_standby(
    segments: &[PipelineSegment],
    standbys: &[PipelineSegment],
) -> Vec<usize> {
    segments
        .iter()
        .enumerate()
        // Asked through `standby_cover_for`, not `standby_covers`, because a
        // segment backed by several nodes that tile it between them HAS a
        // stand-in — reporting it as bare would be gotcha #451's shape again:
        // a count that contradicts what failover then does with the same plan.
        .filter(|(_, seg)| standby_cover_for(standbys, seg.layer_range, &[]).is_none())
        .map(|(idx, _)| idx)
        .collect()
}

/// Pick a peer to hand this whole model to, or `None` to run it here.
///
/// **This exists because holding every layer is not the same as being able to
/// run them well.** The local fast path below takes any node with full coverage
/// and runs the request there, whatever that costs — so a laptop whose GPU is
/// too small for a model runs it on the CPU even with an idle GPU machine
/// beside it on the same LAN. Measured by an external report on 2026-08-17: six
/// and a half minutes of prompt processing, and the machine reaching its
/// thermal warning, for a request a peer could have answered in seconds.
///
/// **How this differs from the attempt that was reverted**, which matters more
/// than the conditions themselves. That version priced a full local node at
/// `OUT_OF_ROOM_COST_PENALTY = 10_000` per layer and fell through to the
/// general routing search. The penalty did not merely discourage running
/// locally — it made local layers unusable, so the *split* that would have been
/// best (some layers here, the rest on a peer 5 ms away) was priced out too, and
/// the search picked a distant node holding everything. The failure was the
/// consequence, not the trigger.
///
/// So this returns a peer or nothing. It never falls through to the search, and
/// it never changes any cost the search sees. Both outcomes are a single
/// segment: run the whole model here, or hand the whole model to one named peer.
/// If nothing qualifies, the local fast path runs exactly as before.
///
/// Conditions, all required:
///
/// - **The local route is genuinely degraded** — we have a working GPU and
///   this model does not fit it, OR no usable card at all — either way the
///   request would run on this node's processor. An unreadable estimate or no
///   configured budget on a node WITH a card is NOT degraded; see
///   `ModelProcessPool::serves_on_cpu`, which owns that distinction (a
///   processor-only node was excluded until 2026-09-02, gotcha #442, and ran
///   a freshly completed model itself with GPU peers idle). Declining to serve
///   over a file we could not read would be worse than the problem being
///   solved.
/// - **The peer covers every layer.** This is a delegation, not a split. A
///   split pays a network round trip per token and measured slower than a
///   single remote segment every time it was tried (see `docs/FUTURE_WORK.md`).
/// - **The peer has room for the layers it is about to be given**, judged by
///   the same [`max_hostable_layers`] bound the routing search uses — which
///   charges this prompt's KV cache per layer, not a nominal context. This is
///   the capacity authority for the whole function; the two reasons below only
///   decide WHICH KIND of improvement a surviving peer offers. Unknown never
///   excludes, per that bound's own contract.
/// - **The peer can plausibly do better**, one of two ways: it advertises a GPU
///   with room for the model plus [`DELEGATE_VRAM_MARGIN`], or it is at least
///   [`DELEGATE_MIN_CPU_SPEEDUP`] times faster than this node's own processor.
///   Both figures are self-reported, which is why each is only ever a yes/no
///   gate paired with the locality and trust bounds below, never a ranking
///   signal — and why the processor comparison demands a wide margin rather
///   than a nose ahead.
/// - **The peer is close and directly reachable** — see
///   [`DELEGATE_MAX_LATENCY_MS`]. A relayed peer is excluded outright: relaying
///   a whole generation is not what the relay path is sized for.
/// - **The peer is trusted enough to be shown the prompt**
///   ([`DELEGATE_MIN_TRUST`]).
///
/// **Prompt privacy does not disqualify a peer here — it changes what is sent.**
/// This function answers "is there a peer worth involving"; the caller decides
/// the shape. With privacy off that is a whole-model hand-off. With privacy on
/// it is the boomerang: embedding and sampling stay local, the peer runs the
/// middle layers on encrypted activations and never sees the prompt or the
/// sampled tokens. Refusing to involve a peer at all under privacy would leave
/// the node on its CPU for no privacy gain, since the boomerang is exactly the
/// mode `encrypted_pipeline` exists to provide.
/// What [`delegation_target`] needs to know about this request.
///
/// A struct rather than a parameter list because there are enough of these
/// that a new one has to be DECIDED about rather than defaulted by position —
/// the same reason `FailoverInput` exists.
pub(crate) struct DelegationInput<'a> {
    pub local_node_id: &'a NodeId,
    pub num_layers: u32,
    /// How many of those layers the peer would ACTUALLY be given — every layer
    /// for a whole-model hand-off, the middle for a boomerang. The peer must
    /// still HOLD all `num_layers`; this is what it must have room to RUN. See
    /// [`delegated_layer_span`], which both this and the boomerang builder read
    /// so the bound and the assignment cannot disagree.
    pub layers_to_assign: u32,
    pub local_serves_on_cpu: bool,
    pub model_vram_mb: u64,
    /// This node's speed when the request runs here off the card — the
    /// processor's, with the card's share of a card/processor split
    /// (`PipelineScheduler::local_speed_off_the_card`).
    pub local_cpu_tokens_per_sec: f32,
    /// How long the prompt is, so the peer can be priced on the work it would
    /// actually be given. `None` means unknown and the price gate stands aside.
    pub prompt_tokens: Option<u32>,
}

/// May this candidate be handed a segment that reads the plaintext prompt?
///
/// The one bar, shared by the hand-off gate and by the routing search's source
/// filter, because they are asking the same question about the same peer. It
/// lived only in [`delegation_target`] until 2026-09-08, so a chain the search
/// built could put a docked peer on layer 0 — the segment the prompt arrives
/// at in the clear — with nothing consulted at all. The gate that DID check was
/// the one the search bypasses whenever it runs, so making the search the
/// decision-maker (below) would have retired the only trust check there was.
///
/// The local node always passes: there is no such thing as showing ourselves
/// the prompt.
///
/// Note this is about CONFIDENTIALITY, not speed or reachability.
/// `DELEGATE_MAX_LATENCY_MS` and the reach tier are performance terms and stay
/// where they are — the search prices those itself.
/// May this candidate stand by for that segment — as a matter of who is allowed
/// to see what, not of capacity or coverage?
///
/// Two guarantees, both of which a standby inherits from the primary because
/// failover hands it the same input.
///
/// **Under `encrypted_pipeline`, the ends stay here.** The first segment is
/// handed the plaintext prompt and the last one samples the tokens, which is
/// the entire content of that guarantee — it is structural (the ends never
/// leave) rather than cryptographic. `find_standbys` had no idea whether
/// privacy was on: it took no such parameter, so a remote node could be named
/// standby for either end, and one failover of the local segment would have
/// sent the prompt or the sampled output to it. The guarantee held only until
/// the first failure.
///
/// Refusing here means such a segment may have NO standby, and that is the
/// correct trade rather than a regression: the request failing is what the user
/// asked for when they turned prompt privacy on, and
/// `segments_without_standby` reports the gap honestly.
///
/// **Otherwise, a layer-0 standby clears the prompt-trust bar**, for exactly
/// the reason the primary does — it is the segment the prompt arrives at in the
/// clear. Being second in line is not a reason to be shown it.
fn standby_may_take(
    c: &NodeCandidate,
    segment: &PipelineSegment,
    local_node_id: &NodeId,
    num_layers: u32,
    encrypted_pipeline: bool,
) -> bool {
    let is_first = segment.layer_range.0 == 0;
    let is_last = segment.layer_range.1 >= num_layers;
    if encrypted_pipeline && (is_first || is_last) {
        return &c.node_id == local_node_id;
    }
    if is_first {
        // `can_be_first` is cleared on every peer of a request delegated to us
        // (`lead_here`): its first segment stays ours, and a stand-in would be
        // handed the prompt the requester trusted only us with.
        return (&c.node_id == local_node_id || c.can_be_first)
            && trusted_with_the_plaintext_prompt(c, local_node_id);
    }
    true
}

/// May `node` be handed what the user wrote or attached, in the clear? The bar a
/// plan holds the computer of its first layers to
/// ([`trusted_with_the_plaintext_prompt`]), for what is sent outside a plan: a
/// picture, on its way to be read.
pub(crate) fn peer_may_see_the_prompt(
    state: &crate::daemon::state::SharedState,
    node: &NodeId,
) -> bool {
    node == state.identity.node_id()
        || state
            .peer_registry
            .get(node)
            .is_some_and(|p| p.trust_score >= DELEGATE_MIN_TRUST)
}

fn trusted_with_the_plaintext_prompt(c: &NodeCandidate, local_node_id: &NodeId) -> bool {
    &c.node_id == local_node_id || c.trust_score >= DELEGATE_MIN_TRUST
}

/// Prompt privacy is on, and this node does not hold the model's last part.
///
/// One helper for both sites that can reach this conclusion, so the two cannot
/// drift into describing the same refusal differently. It derives the model
/// name exactly as the shard-0 sibling does, a few hundred lines above.
///
/// **It was `SwarmError::PipelineError` until 2026-09-19**, which answers 500 —
/// reporting a deliberate setting as a crash in the node the user is talking
/// to, the fault five other variants were split out of that one to fix — and
/// which picks its hint by substring-matching our own prose, so this refusal
/// inherited the default: a peer went offline, try again. Retrying cannot help
/// a policy refusal, and following that advice loops (gotcha #295).
/// `docs/FUTURE_WORK.md` #86.
fn prompt_privacy_needs_final_shard(candidates: &[NodeCandidate]) -> SwarmError {
    let model = candidates
        .first()
        .map(|c| c.shard_id.model_id.0.as_str())
        .unwrap_or("this model");
    SwarmError::PromptPrivacyNeedsFinalShard {
        model_id: model.to_string(),
    }
}

fn delegation_target<'a>(
    candidates: &'a [NodeCandidate],
    input: &DelegationInput<'_>,
    purpose: Purpose,
) -> Option<&'a NodeCandidate> {
    let DelegationInput {
        local_node_id,
        num_layers,
        layers_to_assign,
        local_serves_on_cpu,
        model_vram_mb,
        local_cpu_tokens_per_sec,
        prompt_tokens,
    } = *input;
    // Only a request that would run on this node's PROCESSOR is worth handing
    // away: a card the model does not fit, or no usable card at all.
    // `ModelProcessPool::serves_on_cpu` owns that distinction (gotcha #442).
    if !local_serves_on_cpu {
        return None;
    }
    // Without a size for the model we cannot judge whether a peer has room,
    // and guessing is how the previous attempt went wrong.
    if model_vram_mb == 0 {
        return None;
    }
    let needed = (model_vram_mb as f64 * DELEGATE_VRAM_MARGIN) as u64;

    // `candidates` is already sorted pool-first, then reachability, then
    // latency, so the first survivor is the nearest trusted one.
    //
    // Every rejection is logged. This decision has a lot of conditions, all of
    // them invisible from outside, and "my fast machine is sitting idle" is
    // exactly the question an operator will need answered — as will the next
    // person to change this.
    for c in candidates.iter().filter(|c| c.node_id != *local_node_id) {
        let reason = if !c
            .available_ranges
            .iter()
            .any(|r| r.0 == 0 && r.1 >= num_layers)
        {
            "does not hold every layer"
        } else if layers_to_assign >= num_layers && !c.can_be_first {
            // Only a request a peer DELEGATED to us clears a peer's
            // `can_be_first` while it holds layer 0 (`RoutePlanOverride::
            // lead_here`). Handing the whole of it on would delegate it twice,
            // to a node the requester never chose to read its prompt.
            "this request was handed to us to lead, so it is not handed on"
        } else if !matches!(c.reach, ReachTier::DirectMeasured) {
            "not directly reachable with a measured latency"
        } else if c.latency_ms > DELEGATE_MAX_LATENCY_MS {
            "too far away"
        } else if !trusted_with_the_plaintext_prompt(c, local_node_id) {
            "not trusted enough to be shown the prompt"
        } else if c
            .max_hostable_layers
            .is_some_and(|cap| cap < layers_to_assign)
        {
            // The capacity authority, and the only term here that knows how
            // long THIS prompt is. Applied before either accept branch so both
            // inherit it: the branches below decide what kind of improvement a
            // peer offers, not whether it has the memory to deliver one.
            //
            // The two failures this closes were the same omission seen from
            // opposite ends (gotchas #454, #455). The boomerang branch had no
            // memory check whatsoever, so a peer whose own bound read 2-15
            // layers was handed 34 and answered with
            // `CUDA_ERROR_OUT_OF_MEMORY`. And the whole-model branch's
            // `needed` is priced at `ADMISSION_KV_CONTEXT` (4096 tokens)
            // however long the prompt really is, so an 18,000-token request
            // was accepted by a card that could not hold its KV cache and
            // returned nothing at all for the full 600 s deadline.
            //
            // `needed` stays below because it still answers a different
            // question — "is there a card here worth preferring to our
            // processor" — and it can no longer admit anything this bound
            // refuses.
            "not enough free memory for the layers this request needs"
        } else if costs_more_than_staying_here(
            c,
            candidates,
            local_node_id,
            num_layers,
            layers_to_assign,
            prompt_tokens,
        ) {
            // Priced on THIS prompt, by the same cost model the routing search
            // uses — the only term here that knows how long reading it takes.
            //
            // Everything above compares decode: `est_tokens_per_sec` is
            // `bandwidth / 4.4 * efficiency`, a memory-bandwidth estimate of
            // how fast a machine WRITES tokens. Prefill is compute-bound, and
            // the hardware spread on it is ~55x against the ~6x on decode
            // (see `parallax::vertex_cost`) — so on a long prompt the gate was
            // comparing machines on the wrong axis entirely.
            //
            // Measured live on v0.3.156: an Apple M4 advertising 14.82 tok/s
            // against a local 6.46 cleared the processor branch twice in a row
            // and took 5-6 MINUTES to the first token on ~11-12k-token
            // prompts, while the routing search had priced that same peer at
            // ~234 minutes of prefill — an order of magnitude above every
            // other candidate — and correctly avoided it. Two paths, one cost
            // model between them, and only one was consulting it.
            "priced slower for this prompt than running it here"
        } else if c.gpu_vram_available_mb.is_some_and(|free| free >= needed) {
            // A graphics card with room beats our processor fallback outright.
            return Some(c);
        } else if local_cpu_tokens_per_sec > 0.0
            && c.est_tokens_per_sec >= local_cpu_tokens_per_sec * DELEGATE_MIN_CPU_SPEEDUP
        {
            // No card, but a machine measurably faster than ours at the thing
            // that limits generation — reading memory. Both figures come from
            // `mem_bandwidth`, so this compares like with like.
            return Some(c);
        } else {
            "no graphics card with room, and not clearly faster than our own processor"
        };
        // `info`, not `debug`: this only runs when the request would run on
        // this node's processor, once per candidate per assembly, and "why is
        // my fast machine idle" is the question an operator at the default log
        // level needs answered — a tester grepping for it found nothing.
        route_info!(purpose,
            peer = %c.node_id,
            reach = ?c.reach,
            latency_ms = c.latency_ms,
            trust = c.trust_score,
            free_vram_mb = ?c.gpu_vram_available_mb,
            needed_vram_mb = needed,
            max_hostable_layers = ?c.max_hostable_layers,
            layers_to_assign,
            peer_tokens_per_sec = c.est_tokens_per_sec,
            local_cpu_tokens_per_sec,
            // The two figures the price gate compared, so a reader can check
            // the verdict instead of inferring a mechanism from its absence.
            // The shape this peer would actually be given, not the whole
            // model — or the line contradicts the verdict above it.
            peer_cost_ms = prompt_tokens.and_then(|_| {
                delegated_shape_cost_ms(
                    c,
                    candidates,
                    local_node_id,
                    num_layers,
                    layers_to_assign,
                    prompt_tokens,
                )
            }),
            local_cost_ms = prompt_tokens.and_then(|_| {
                candidates
                    .iter()
                    .find(|x| x.node_id == *local_node_id)
                    .map(|l| parallax::vertex_cost(l, (0, num_layers), local_node_id, num_layers, prompt_tokens).total())
            }),
            prompt_tokens = ?prompt_tokens,
            "Not handing this model to peer: {reason}"
        );
    }
    None
}

/// Would handing the whole model to `c` cost MORE than running it here?
///
/// Priced with `parallax::vertex_cost`, the same function the routing search
/// uses, so the delegation gate and the search cannot come to different
/// conclusions about the same peer — which is exactly what was observed
/// (report of 2026-09-05: the search priced a peer at ~234 minutes of prefill
/// and avoided it; this gate, which never looked at a price, chose it twice).
///
/// **Answers `false` whenever it cannot say.** No prompt length, no local
/// candidate to compare against, or a peer standing at the shared unknown
/// prior — none of those is evidence the peer is bad, and refusing on missing
/// information would strand a node on its processor beside a genuinely faster
/// machine, which is the failure `delegation_target` exists to fix. A peer
/// never measured is still tried; the measurement that first request produces
/// is what stops the second one, and the live report showed the same bad peer
/// being picked twice precisely because nothing learned.
fn costs_more_than_staying_here(
    c: &NodeCandidate,
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
    num_layers: u32,
    layers_to_assign: u32,
    prompt_tokens: Option<u32>,
) -> bool {
    if !price_gate_enabled()
        || prompt_tokens.is_none_or(|t| t == 0)
        || !priced_from_a_measurement(c)
    {
        return false;
    }
    let Some(local) = candidates.iter().find(|x| x.node_id == *local_node_id) else {
        return false;
    };
    let Some(peer_ms) = delegated_shape_cost_ms(
        c,
        candidates,
        local_node_id,
        num_layers,
        layers_to_assign,
        prompt_tokens,
    ) else {
        return false;
    };
    let local_ms = parallax::vertex_cost(
        local,
        (0, num_layers),
        local_node_id,
        num_layers,
        prompt_tokens,
    )
    .total();
    peer_ms > local_ms
}

/// What this request costs if `peer` is given `layers_to_assign` of a
/// `num_layers` model — priced as the SHAPE that will actually be assigned.
///
/// **The whole point is that those are two different prices.**
/// `parallax::vertex_cost` exempts exactly one shape from per-token network —
/// a remote candidate covering the WHOLE model, which is entered once for the
/// entire request and streams its tokens back. Every other remote range is
/// entered once per token. So a boomerang's middle on a peer `d` away pays
/// `2 * d` per token where the same peer given the whole model pays it once,
/// and pricing the second while assigning the first is not a small error: it
/// is the difference between a round trip and a round trip per token.
///
/// Measured on the release pair 2026-09-06 (gotcha #478): a processor-only
/// node holding llama-3.2-1b whole handed the middle to a card 496 ms away and
/// took **9.1 s to return a single token**, against a local processor that
/// decodes at 4.28 tok/s. The gate had priced that peer at `(0, num_layers)`.
///
/// Same class as gotcha #434 — the work being budgeted was not the work being
/// done — and the reason this is one helper rather than an expression at each
/// site is that the gate, the line that logs its verdict, and
/// [`privacy_cost_ms`] must not be able to disagree about the same peer.
///
/// `None` when the shape cannot be priced: a boomerang needs a local candidate
/// to hold its two ends.
fn delegated_shape_cost_ms(
    peer: &NodeCandidate,
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
    num_layers: u32,
    layers_to_assign: u32,
    prompt_tokens: Option<u32>,
) -> Option<f32> {
    let price = |c: &NodeCandidate, range: (u32, u32)| {
        parallax::vertex_cost(c, range, local_node_id, num_layers, prompt_tokens).total()
    };
    // The whole model, in one message, decoded there. Note this is also the
    // right answer for a model too short to cut a middle from: then
    // `delegated_layer_span` hands over everything.
    if layers_to_assign >= num_layers || num_layers < BOOMERANG_MIN_LAYERS || !shape_price_enabled()
    {
        return Some(price(peer, (0, num_layers)));
    }
    // The boomerang: embedding here, the middle there, sampling back here —
    // the shape `boomerang_assignment` builds.
    let local = candidates.iter().find(|c| c.node_id == *local_node_id)?;
    Some(
        price(local, (0, 1))
            + price(peer, (1, num_layers - 1))
            + price(local, (num_layers - 1, num_layers)),
    )
}

/// Privacy must add at least this long, and at least this multiple of the
/// alternative, before it is worth interrupting anyone about. Below either, the
/// guarantee is essentially free and saying so is noise.
const PRIVACY_COST_REPORT_MS: f32 = 5_000.0;
const PRIVACY_COST_REPORT_RATIO: f32 = 1.0;
/// How often the same model may say it, at most.
const PRIVACY_COST_REPORT_INTERVAL: std::time::Duration = std::time::Duration::from_secs(600);

/// What prompt privacy is expected to ADD to this request, in milliseconds, by
/// keeping the first and last layers on this machine instead of handing the
/// whole model to `peer`.
///
/// Priced with `parallax::vertex_cost`, the same function everything else in
/// this module uses. `None` when it cannot be priced, which is not a claim that
/// privacy is free.
///
/// **This figure is REPORTED, never acted on.** See
/// `docs/FUTURE_WORK_ARCHIVE.md` § "Auto-enabled prompt privacy" (and
/// `docs/invariants/scheduling.md` § "What prompt privacy costs is said for the
/// route actually taken") for why the option to
/// drop the guarantee automatically was researched and rejected: an automatic
/// downgrade triggered by slowness is one an adversary can trigger by being
/// slow, which is the failure RFC 7507 exists to prevent for TLS. The user is
/// told what it costs and left to decide.
fn privacy_cost_ms(
    peer: &NodeCandidate,
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
    num_layers: u32,
    prompt_tokens: Option<u32>,
) -> Option<f32> {
    if num_layers < 3 || prompt_tokens.is_none_or(|t| t == 0) {
        return None;
    }
    // Both shapes through the one helper, so the figure reported to the user
    // and the figure the gate decides on cannot drift apart.
    let shape = |assigned: u32| {
        delegated_shape_cost_ms(
            peer,
            candidates,
            local_node_id,
            num_layers,
            assigned,
            prompt_tokens,
        )
    };
    let boomerang = shape(delegated_layer_span(num_layers, true))?;
    let whole_on_peer = shape(num_layers)?;
    Some(boomerang - whole_on_peer)
}

/// Is a privacy cost big enough to tell the user about? Both bars must clear: a
/// wait a person notices, and privacy at least doubling it.
fn privacy_cost_is_worth_saying(extra_ms: f32, without_ms: f32) -> bool {
    extra_ms >= PRIVACY_COST_REPORT_MS
        && without_ms > 0.0
        && extra_ms / without_ms >= PRIVACY_COST_REPORT_RATIO
}

/// What prompt privacy adds to a plan, and what the plan without it costs.
#[derive(Debug, Clone, Copy, PartialEq)]
struct PrivacyCost {
    extra_ms: f32,
    without_ms: f32,
}

/// What keeping the ends here adds to the plan being taken (#165): `segments`
/// priced against the cheapest route the search finds with privacy OFF, both
/// through `parallax::chain_cost_ms` so the two figures are the same cost
/// model's. `None` when the plan is not one privacy shaped — it must start and
/// end here with someone else in the middle — when there is no prompt to price,
/// or when no route exists without privacy inside what the peers offer.
///
/// REPORTED, never acted on, like [`privacy_cost_ms`]: the reasons a downgrade
/// must not be automatic are written there.
fn privacy_cost_of_plan(
    segments: &[PipelineSegment],
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
    num_layers: u32,
    prompt_tokens: Option<u32>,
    partial_ranges: bool,
) -> Option<PrivacyCost> {
    let starts_here = segments
        .first()
        .is_some_and(|s| s.node_id == *local_node_id);
    let ends_here = segments.last().is_some_and(|s| s.node_id == *local_node_id);
    let leaves = segments.iter().any(|s| s.node_id != *local_node_id);
    if !(starts_here && ends_here && leaves) || prompt_tokens.is_none_or(|t| t == 0) {
        return None;
    }
    let price = |plan: &[PipelineSegment]| {
        parallax::chain_cost_ms(plan, candidates, local_node_id, num_layers, prompt_tokens)
    };
    // The bounded rungs only: a route past what the peers offered is one they
    // would refuse, and is no fair price for "without privacy".
    let without = [
        parallax::CapacityBound::Everyone,
        parallax::CapacityBound::PeersAtFaceValue,
    ]
    .into_iter()
    .find_map(|bound| {
        parallax::route_shortest_path(
            num_layers,
            candidates,
            local_node_id,
            false,
            partial_ranges,
            bound,
            prompt_tokens,
        )
        .ok()
    })?;
    let without_ms = price(&without);
    Some(PrivacyCost {
        extra_ms: (price(segments) - without_ms).max(0.0),
        without_ms,
    })
}

/// Is the delegation price gate switched on?
///
/// `SWARMLLM_DELEGATE_PRICE_GATE=0` restores the pre-2026-09-05 behaviour of
/// deciding without a price. This is the one change in its release that can
/// DECLINE work a node previously handed away, and the cost model it consults
/// falls back to device-class priors for a peer whose prefill has never been
/// measured — so if it turns out to be over-cautious in the field, the symptom
/// is a node grinding on its own processor beside an idle peer, which is
/// exactly what `delegation_target` exists to prevent. The hatch is for
/// diagnosing that without a downgrade, the role `SWARMLLM_KV_RECONCILE=0`
/// plays for gotcha #462 and `SWARMLLM_BUILD_FILTER=0` for #406.
fn price_gate_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("SWARMLLM_DELEGATE_PRICE_GATE")
            .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
            .unwrap_or(false)
    })
}

/// Is a hand-off priced as the shape it will actually be given?
///
/// `SWARMLLM_DELEGATE_SHAPE_PRICE=0` restores the pre-2026-09-06 behaviour of
/// pricing every hand-off as a whole-model delegation, whatever shape is about
/// to be assigned. That is the defect gotcha #478 records, and the hatch exists
/// for the same reason `SWARMLLM_DELEGATE_PRICE_GATE=0` does: this change can
/// DECLINE work a node previously handed away, so if it turns out to be
/// over-cautious in the field the symptom is a node on its processor beside an
/// idle peer — and the two behaviours need to be comparable inside one binary
/// to tell that from the bug it fixes.
fn shape_price_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("SWARMLLM_DELEGATE_SHAPE_PRICE")
            .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
            .unwrap_or(false)
    })
}

/// Is this candidate's speed KNOWN — measured by us, or advertised by it — as
/// opposed to standing at the shared `UNKNOWN_COMPUTE_MS` prior?
fn priced_from_a_measurement(c: &NodeCandidate) -> bool {
    c.observed_latency_ms_per_layer.is_some()
        || c.observed_delegated_ms_per_layer.is_some()
        || c.est_tokens_per_sec > 0.0
}

/// The cheapest remote candidate for the whole model, and what it was priced
/// at — the option a reader looking at a slow local decision will ask about.
///
/// The candidate list is logged with a cost per node, so when this node keeps a
/// request that a peer was priced far cheaper for, the numbers sit in the log
/// side by side and the DECISION does not mention either of them. Three reports
/// in one day reduced to "a cheaper option was right there and nothing says why
/// it was not used" — twice with the reporter reasonably inferring a penalty
/// that does not exist. The reason was always logged; the thing it was a reason
/// ABOUT was not.
/// The cheaper option a local decision passed over, and — if the search could
/// never have taken it — why not.
struct PassedOverPeer<'a> {
    candidate: &'a NodeCandidate,
    cost_ms: f32,
    /// `None` means it really was usable and really was cheaper. Anything else
    /// is the fact that disqualifies it, which is the half that was missing.
    unusable_because: Option<&'static str>,
}

/// Why the search could not have handed this peer the WHOLE model, if it could
/// not.
///
/// Checked in the order a reader will care about: a property of the request
/// first, then of the peer's memory, then of its standing.
fn whole_model_disqualifier(
    c: &NodeCandidate,
    local_node_id: &NodeId,
    num_layers: u32,
    encrypted_pipeline: bool,
) -> Option<&'static str> {
    if encrypted_pipeline {
        // Not about this peer at all: prompt privacy keeps layer 0 and the
        // final layer here, so the whole-model shape does not exist for this
        // request whoever the peer is.
        return Some("prompt privacy keeps the first and last layers on this node");
    }
    if c.max_hostable_layers.is_some_and(|cap| cap < num_layers) {
        return Some("cannot hold every layer at once");
    }
    if !trusted_with_the_plaintext_prompt(c, local_node_id) {
        return Some("not trusted to be shown the plaintext prompt");
    }
    None
}

/// The cheapest peer holding every layer, priced by the same function the
/// search uses — reported beside any local decision so a reader is not left
/// inventing a mechanism to explain it (gotcha #460).
///
/// **It reports the disqualifier rather than hiding the peer.** The first cut
/// of this filtered on coverage alone and applied no capacity or shape check,
/// so it named a candidate the search could not possibly have used: observed
/// live on an 8B decision, `cheapest_peer_cost_ms=3801.9` against a local
/// 12929.0, where that peer advertised `max_hostable_layers=Some(30)` for a
/// 32-layer model AND the request had prompt privacy on. Two independent
/// disqualifications, neither visible in the line — and reading it, I spent
/// real time believing the router had left 3.4x on the table.
///
/// That is #460's own failure one level down: the field exists to stop a
/// competent reader inventing a mechanism, and naming a cheaper option without
/// the fact that rules it out invites exactly that. "There was a cheaper peer
/// and here is why it was unusable" is the sentence worth printing; silently
/// dropping it would just move the mystery.
fn cheapest_whole_model_peer<'a>(
    candidates: &'a [NodeCandidate],
    local_node_id: &NodeId,
    num_layers: u32,
    prompt_tokens: Option<u32>,
    encrypted_pipeline: bool,
) -> Option<PassedOverPeer<'a>> {
    candidates
        .iter()
        .filter(|c| {
            c.node_id != *local_node_id
                && c.available_ranges
                    .iter()
                    .any(|r| r.0 == 0 && r.1 >= num_layers)
        })
        .map(|c| PassedOverPeer {
            candidate: c,
            cost_ms: parallax::vertex_cost(
                c,
                (0, num_layers),
                local_node_id,
                num_layers,
                prompt_tokens,
            )
            .total(),
            unusable_because: whole_model_disqualifier(
                c,
                local_node_id,
                num_layers,
                encrypted_pipeline,
            ),
        })
        // A usable peer outranks an unusable one however they are priced: the
        // point of the line is the option that was really there.
        .min_by(|a, b| {
            a.unusable_because
                .is_some()
                .cmp(&b.unusable_because.is_some())
                .then(
                    a.cost_ms
                        .partial_cmp(&b.cost_ms)
                        .unwrap_or(std::cmp::Ordering::Equal),
                )
        })
}

/// May the chain the search produced replace this node's own processor route?
/// `Err` names why not.
///
/// Asked only when the local node holds every layer, would run the model on its
/// processor (`ModelProcessPool::serves_on_cpu`), no single peer qualified for a
/// whole-model hand-off, and the priced search has come back cheaper than
/// running here. Two grounds to run here regardless:
///
/// - **The chain is all local.** The search agrees with the fast path, and the
///   fast path's shape — no standby, no tensor-parallel group — is the right
///   one for a request nobody else is involved in.
/// - **This node's own speed is not yet measured.** The question is whether to
///   give up running the model here, so "here" must have a price for the
///   comparison to mean anything. Home also has no network term and no peer to
///   be wrong about, so it is the safe answer under no information.
///
/// **What used to be here, and why it went** (2026-09-06, gotcha #479). The
/// second ground was the reverse: a chain containing any peer priced at
/// `UNKNOWN_COMPUTE_MS` was refused, on the rule "a route this node can price
/// is never given up for one it cannot". Three things were wrong with it.
///
/// It asserted a symmetry with `delegation_target` that does not exist. Both
/// consult `priced_from_a_measurement`, and they read it oppositely: there an
/// unmeasured peer makes the price gate STAND ASIDE, so the peer may still be
/// handed the whole model, on the stated grounds that "a peer never measured is
/// still tried; the measurement that first request produces is what stops the
/// second". Here the same fact disqualified. The multi-hop path was strictly
/// stricter than the single-hop one, and nothing said why.
///
/// It also duplicated a conservatism the cost model already applies.
/// `UNKNOWN_COMPUTE_MS` exists precisely so an unknown candidate can compete on
/// a pessimistic footing — its own doc says it is "deliberately nearer the
/// pessimistic end so an unmeasured node does not outrank a measured good one",
/// and it was raised from 0 for exactly that purpose. Refusing the outcome
/// afterwards means the prior can never do the job it was raised to do.
///
/// And the arithmetic shows what the veto actually blocked. An unpriced peer
/// taking `L` layers is charged `UNKNOWN_COMPUTE_MS * L * ASSUMED_FORWARD_PASSES`
/// = 1600·L ms, plus one round trip × `ASSUMED_FORWARD_PASSES` of network; a local
/// processor at `e` tokens/sec is charged `2000·L/e`. Ignoring network the peer
/// wins only below **e = 1.25 tok/s**, and a peer 500 ms away taking 32 layers
/// needs the local node under ~0.8 tok/s before it wins at all (~0.55 while the
/// round trip was charged twice, #3 (h)). So the search reaches for an
/// unmeasured peer only when running here would take many minutes — which is
/// the one case where trying the unknown is warranted, and the only case the
/// veto had any effect on. The threshold is derived from the cost model rather
/// than invented, which is why none is written down here.
///
/// The exploration is bounded by machinery that already exists rather than by
/// the veto: the ACK fast-fail abandons a silent peer in 10-90 s,
/// `find_standbys` sorts the local node FIRST so home is the fallback, and
/// `is_transient_remote_failure` re-routes. That is the abandonability half of
/// hedged requests (Dean & Barroso, *The Tail at Scale*) without the cost of
/// running both — an LLM decode is expensive and stateful, so a genuine
/// duplicate is not affordable here. The framing is Weitzman's Pandora's Box
/// (1979): inspecting a box is worth it when the known alternative is bad
/// enough, and it is safe because you are never forced to keep what you find.
fn pipeline_may_replace_processor_route(
    chain: &[PipelineSegment],
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
    prices: RoutePrices,
) -> ProcessorRouteVerdict {
    let remote: Vec<&PipelineSegment> = chain
        .iter()
        .filter(|s| s.node_id != *local_node_id)
        .collect();
    if remote.is_empty() {
        // No comparison was made, and the line must not read as though one was
        // lost: the search's own cheapest answer is this node, so there is no
        // pipeline on the other side of the scales. Report #025 quoted the old
        // wording — "no pipeline across peers is priced faster than the
        // processor" — beside two identical costs, which is what it looks like
        // when the "pipeline" being priced IS the local segment.
        return ProcessorRouteVerdict::StayHere(
            "the cheapest route the search found is entirely local, so there is no \
                    pipeline to compare",
        );
    }
    // Nothing to give up. Running the whole model here is not a route this
    // node can offer, so the chain is not competing with the processor — it is
    // the only way the request gets answered at all, whatever it costs.
    if !prices.local_route_is_available {
        return ProcessorRouteVerdict::TakeThePipeline(
            "this node cannot hold every layer by itself, so a pipeline is the only route",
        );
    }
    // The BASELINE must be known, because that is the whole comparison: this
    // function is asked whether to give up running the model here, and "here"
    // has to have a price for that to mean anything. A local candidate still
    // standing at the prior tells us nothing, and staying home is then the
    // safe answer — home has no network term and no peer to be wrong about.
    if !candidates
        .iter()
        .find(|c| c.node_id == *local_node_id)
        .is_some_and(priced_from_a_measurement)
    {
        return ProcessorRouteVerdict::NoComparison(
            "this node's own speed is not yet measured, so there is nothing to compare",
        );
    }
    // And the comparison the whole function is named for. Both figures come
    // from the same cost model — `chain_cost_ms` sums `vertex_cost` over the
    // chain the search actually produced, and the local figure prices the one
    // segment the fast path would build — so they are commensurable, and both
    // are priced as the SHAPE that would run (gotcha #478).
    if prices.chain_ms >= prices.local_ms {
        return ProcessorRouteVerdict::StayHere(
            "the pipeline is priced no cheaper than running it here",
        );
    }
    ProcessorRouteVerdict::TakeThePipeline(
        "a pipeline across peers' cards is priced faster, so the request goes there",
    )
}

/// What the processor-versus-pipeline comparison concluded.
///
/// Three outcomes, not two, and the third is the point. `StayHere` means a real
/// comparison was made and this node won it; `NoComparison` means none could be
/// made, because there is no priced baseline to give up. They used to be the
/// same `Err`, which was fine while the only thing the caller did with either
/// was keep the request local.
///
/// It stopped being fine when the whole-model hand-off became a fallback rather
/// than an early return (2026-09-08). A gate that has found a peer must defer to
/// a search that actually priced one against the other — but must NOT be
/// discarded by a search that declined to price anything at all, or a node whose
/// own speed is not yet measured would sit on its processor beside the peer the
/// gate had already accepted. That is a regression the old two-way answer could
/// not express.
#[derive(Clone, Copy, Debug)]
enum ProcessorRouteVerdict {
    /// The chain wins on price, or is the only route this node can offer.
    TakeThePipeline(&'static str),
    /// The comparison was made and running it here won.
    StayHere(&'static str),
    /// No comparison was possible. A plan made WITHOUT the search — the
    /// whole-model hand-off — is still admissible here, because nothing has
    /// been weighed against it.
    NoComparison(&'static str),
}

impl ProcessorRouteVerdict {
    fn takes_the_pipeline(self) -> bool {
        matches!(self, Self::TakeThePipeline(_))
    }

    /// Only when nothing was actually compared. A verdict of `StayHere` is the
    /// search's own answer and must not be second-guessed by the gate it
    /// replaced — that would be the two decision-makers all over again.
    fn leaves_room_for_a_hand_off(self) -> bool {
        matches!(self, Self::NoComparison(_))
    }

    fn reason(self) -> &'static str {
        match self {
            Self::TakeThePipeline(r) | Self::StayHere(r) | Self::NoComparison(r) => r,
        }
    }
}

/// The two prices this node is choosing between, and whether the local one
/// describes a route that could actually run.
///
/// `local_route_is_available` is not a formality. `local_ms` prices the whole
/// model as ONE local segment, which is what the fast path would build — but a
/// node whose loader will refuse that many layers cannot run it at any price,
/// and the capacity-respecting pass of `route_shortest_path` drops the
/// "stay fully local" vertex from the graph entirely when that is so. Without
/// this flag the comparison would keep sending a request home to a route that
/// only exists on paper, and the refusal arrives at load time as a 503 with no
/// re-plan behind it (report #018). Same class as gotcha #478: price the shape
/// that will actually be run.
#[derive(Clone, Copy, Debug)]
struct RoutePrices {
    local_ms: f32,
    chain_ms: f32,
    local_route_is_available: bool,
}

/// Where no rung of the capacity ladder finds a chain of whole ranges, is the
/// ladder run again with partial ranges before greedy plans the request
/// (#614)? `SWARMLLM_PARTIAL_BEFORE_GREEDY=0` (read once): greedy, as before.
///
/// Prior art: Petals' `sequence_manager` routes over servers' spans with cut
/// points wherever a span starts or ends — it never needs a whole span — and
/// llama.cpp's `--split-mode layer` cuts a model at any layer. A greedy cut
/// that ignores what a holder can take was only this system's last resort.
fn partial_ranges_before_greedy() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*OFF.get_or_init(|| std::env::var("SWARMLLM_PARTIAL_BEFORE_GREEDY").is_ok_and(|v| v == "0"))
}

/// May the search offer parts of ranges because this node's CARD holds only
/// part of a model it holds every layer of? `search_decides`: the priced
/// search competes with this node's own run, which it does only where the run
/// would be short of the card (`pipeline_may_beat_local`). `local`: this
/// node's candidate, whose `card_layers` says how many of the model's layers
/// its card runs — some, not all.
///
/// The one place a computer short of its card lets a peer's card take the
/// rest of its layers rather than its own processor — as llama.cpp spreads
/// layers over every card it can reach (`--split-mode layer`, RPC servers
/// included) before it offloads any to the processor. Partial ranges stay off
/// everywhere else (`InferenceConfig::parallax_partial_ranges`, FUTURE_WORK
/// #180): a node with no card, or one whose card holds the whole model, plans
/// exactly as before. Measured (2026-11-13, Qwen2.5-14B held whole here and on
/// an RTX 3060 ~140 ms away): split with half here, code ran 34-37 tok/s
/// against 17-18 handed over and 13-15 run here, and with partial ranges off
/// that split could not be planned at all. A/B `SWARMLLM_SPLIT_BESIDE_CARD=0`
/// (read once): never.
fn shares_what_its_card_cannot_hold(
    search_decides: bool,
    local: Option<&NodeCandidate>,
    num_layers: u32,
) -> bool {
    static NEVER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *NEVER.get_or_init(|| std::env::var("SWARMLLM_SPLIT_BESIDE_CARD").is_ok_and(|v| v == "0")) {
        return false;
    }
    search_decides
        && local
            .and_then(|c| c.card_layers)
            .is_some_and(|on_card| on_card > 0 && on_card < num_layers)
}

/// Can this node hold every layer of the model at once?
///
/// Two ways to answer yes, and the first is the one that stops this check
/// becoming a regression. A worker ALREADY holding the whole model has
/// demonstrably got the memory — it is holding those weights right now — while
/// `max_hostable_layers` is a prediction about a fresh spawn, weighed against
/// everything already committed INCLUDING that same resident model. Asked
/// about a model this node is currently running, the bound answers with the
/// room left beside it, which is close to none. Gotcha #329's distinction on
/// the local node: "is it loaded?" and "would it fit?" are different
/// questions, and the peer side has drawn it since #447 via `already_warm`.
///
/// Otherwise the bound decides, and `None` — an unreadable footprint or an
/// unset budget — is not evidence: unknown never excludes, the long-standing
/// contract of that field, so the request is planned exactly as it was before
/// this check existed.
/// `already_refused` outranks both answers, and is the only fact here that is
/// not a prediction. The other two are estimates made before the load; this is
/// the loader's own verdict, after it. A retry exists precisely because the
/// first plan was wrong about this node, so a second plan that consults only
/// the same estimates reproduces it — and re-attempts the load that just
/// failed, which is the retry-on-overload pattern rather than a failover.
///
/// The bound is weighed against the layers the whole model would ADD, not its
/// width: a worker already holding part of it pays for the rest only, by the
/// same rule the loader applies when the range arrives (FUTURE_WORK #95). The
/// whole model is ONE run, so the split a fresh worker would make of a model
/// too big for the card answers yes too (`NodeCandidate::fresh_run_layers`).
fn local_can_hold_every_layer(
    pool: &crate::inference::process_pool::ModelProcessPool,
    model_id: &ModelId,
    local_cand: &NodeCandidate,
    num_layers: u32,
    already_refused: bool,
) -> bool {
    !already_refused
        && (pool.hosts_whole_model(model_id, num_layers)
            || local_cand
                .fresh_run_layers
                .is_some_and(|width| width >= num_layers)
            || local_cand
                .max_hostable_layers
                .is_none_or(|k| k >= local_cand.layers_it_would_add((0, num_layers))))
}

/// `candidates` with the one at `local` (this node) allowed at most `room` new
/// layers — the cut [`PipelineScheduler::candidates_leaving_room_for_the_drafter`]
/// makes, decided and built in one place so its tests plan with the cut it
/// ships. `None` when no cut is called for: nothing fits beside the drafter
/// (`room` 0), or this node's room already leaves enough and no fresh
/// card/processor split is on offer.
///
/// The cut withdraws that split (`NodeCandidate::fresh_run_layers`) too, and
/// its offer alone calls for the cut: the fresh worker fills the card to its
/// budget whatever the room, so a plan using it left the drafter none there
/// (#275 (4)). A node with no card is offered no such split.
///
/// Beside a drafter already LIVE ([`GuestIs::Live`],
/// `ModelProcessPool::max_hostable_layers_beside_live_guest`) a `room` of 0 is
/// a cut too — "keep the layers held, add none" — where beside one still to
/// load it means the drafter does not fit at all and nothing is cut.
fn leaving_room_here(
    candidates: &[NodeCandidate],
    local: usize,
    room: u32,
    guest: GuestIs,
) -> Option<Vec<NodeCandidate>> {
    let now = candidates[local].max_hostable_layers;
    let fresh_run = candidates[local].fresh_run_layers;
    if (room == 0 && guest == GuestIs::ToLoad)
        || (now.is_some_and(|k| k <= room) && fresh_run.is_none())
    {
        return None;
    }
    let mut cut = candidates.to_vec();
    cut[local].max_hostable_layers = Some(now.map_or(room, |k| k.min(room)));
    cut[local].fresh_run_layers = None;
    Some(cut)
}

/// Whether the drafter a cut leaves room for is still to load or already live
/// beside this node's layers ([`leaving_room_here`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GuestIs {
    /// Loads after this plan's layers: its room is what it will find free.
    ToLoad,
    /// Already serving in the memory the layers are planned in: its room is
    /// the memory it holds, and the target adds only what fits beside it.
    Live,
}

/// `SWARMLLM_LIVE_DRAFTER_ROOM=0` makes no cut beside a drafter already live
/// (`ModelProcessPool::max_hostable_layers_beside_live_guest`) — the rule
/// before 2026-12-19, where a live drafter's memory counted as the target's
/// room — for an A/B inside one binary. Read once.
fn live_drafter_room() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SWARMLLM_LIVE_DRAFTER_ROOM").map_or(true, |v| v.trim() != "0")
    })
}

/// Does the planner first try a plan that leaves this node's drafter room
/// beside its layers (`PipelineScheduler::candidates_leaving_room_for_the_drafter`)?
/// Wherever the plan may be a split this node takes part in: it cannot run
/// every layer (#275), or it can only with its processor beside a card short
/// of the model, where the search offers parts of ranges
/// (`shares_what_its_card_cannot_hold`, FUTURE_WORK #3 (j1)). Not where it
/// runs the whole model and offers no part of it — there the only plans are
/// its own run and a peer's.
fn plans_room_for_the_drafter(local_runs_whole_model: bool, card_short_split: bool) -> bool {
    !local_runs_whole_model || card_short_split
}

/// `SWARMLLM_DRAFTER_ROOM=0` plans without leaving room for the drafter
/// (`PipelineScheduler::candidates_leaving_room_for_the_drafter`) — the plan
/// before #275, for an A/B inside one binary. Read once.
fn drafter_room_planned() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_DRAFTER_ROOM").map_or(true, |v| v.trim() != "0"))
}

/// The engine drafter this node's split plans of `model_id` leave room for
/// beside its layers here (#275): the room planned (`SWARMLLM_DRAFTER_ROOM`),
/// guessing across computers on, and one held
/// (`pipeline::drafter_to_leave_room_for`) — `None` otherwise. The one answer
/// for [`PipelineScheduler::candidates_leaving_room_for_the_drafter`] and for
/// the arm a finished split is kept under (`PipelineExecutor::note_split_rounds`:
/// a reply of such a model its drafter did not guess is
/// `split_rounds::SplitGuesser::WithoutTheDrafter`, gotcha #1323) — an arm is
/// the guesser the PLAN made room for, as a bandit's arm is the action taken.
///
/// The arm's first cut asked instead whether a drafter may GUESS
/// (`split_yield_prior`'s question, which needs a model that takes a refused
/// guess back) — no for a recurrent target, whose drafter guesses only in a
/// flow — so the 27B's plain splits were kept with its drafter's, the figure
/// the room's plan is priced at (2026-12-17 05:24-05:41Z: its far tail 1.05 →
/// 1.20 over five plain replies, the arm without the drafter empty).
pub(crate) fn engine_drafter_room_for(
    state: &SharedState,
    model_id: &ModelId,
) -> Option<crate::inference::pipeline::DrafterSpec> {
    if !drafter_room_planned() || !state.cfg().inference.decentralized_spec_decoding {
        return None;
    }
    crate::inference::pipeline::drafter_to_leave_room_for(state, model_id)
}

/// Are the yields a split of this model records a FLOW's
/// (`NodeCandidate::guesses_only_in_a_flow`)? Only where the model guesses
/// only in a flow AND the planner leaves a drafter room for its splits
/// (`drafter_room`, [`engine_drafter_room_for`] — the record's own arm
/// question, gotcha #1323's lesson): a node with no drafter for it records
/// what the n-gram loop wrote in the same arm (`SplitGuesser::AsPlanned`), and
/// no far end queues the loop. Asked of the target alone, every plan with a
/// processor share was priced at a token a round on such a node (pre-release
/// review 2026-12-17).
pub(super) fn yields_are_a_flows(
    using: Option<crate::inference::pipeline::DrafterUse>,
    drafter_room: bool,
) -> bool {
    drafter_room
        && matches!(
            using,
            Some(crate::inference::pipeline::DrafterUse::ForARecurrentTarget)
        )
}

/// The prior a plain plan leaving the drafter no room is priced at for this
/// plan: `ask` (`SplitRounds::without_the_drafter_prior_for_request`, the
/// exploration schedule) only for a request somebody made ([`Purpose::Route`])
/// whose model guesses and leaves its drafter room (`asked`); measured only
/// otherwise. A route preview or the warm-up while the owner types
/// (`prompt_admission::warm_the_route_ahead`, a `Preview` too) plans without
/// moving the schedule: each counted as a request, the dashboard's previews
/// spent the explorations a real request would have run and measured
/// (pre-release review 2026-12-17). The split's own tails are explored only
/// from the router (`pipeline::split_yield_prior`), never from a preview.
///
/// And only for a drafter that guesses ONLY in a flow (`using`, REQUIRED —
/// [`plain_plan_is_tried`]): the arm is explored where its trial measures what
/// it is named for and the room plan can be had back.
pub(super) fn without_the_drafter_prior(
    purpose: Purpose,
    asked: bool,
    using: Option<crate::inference::pipeline::DrafterUse>,
    ask: impl FnOnce() -> crate::daemon::state::split_rounds::YieldPrior,
) -> crate::daemon::state::split_rounds::YieldPrior {
    if asked && purpose == Purpose::Route && plain_plan_is_tried(using, plain_trial_every_drafter())
    {
        ask()
    } else {
        crate::daemon::state::split_rounds::YieldPrior::None
    }
}

/// Is the plain plan leaving `using`'s drafter no room ever priced
/// OPTIMISTICALLY so it runs once and is measured
/// (`SplitRounds::without_the_drafter_prior_for_request`)? Only for a drafter
/// that guesses only in a flow ([`DrafterUse::ForARecurrentTarget`](crate::inference::pipeline::DrafterUse::ForARecurrentTarget), a recurrent
/// target's) — the 27B the trial was built for (gotcha #1323), where a plain
/// plan runs the n-gram loop and the block drafter, truly without the drafter.
/// Measured only for any other (`every_drafter`: `SWARMLLM_PLAIN_TRIAL=all`,
/// the rule of 2026-12-17, for an A/B inside one binary).
///
/// Why: a drafter that also checks streams (`DrafterUse::Anywhere`) still
/// guesses in a plain plan — from the processor, where the trial's growth left
/// it — so the trial measured a processor drafter, not the arm, and it could
/// not be undone. The plain plan's load is waived while explored
/// ([`exploring_waives_the_load`]), so the trial grew this node's share of
/// Qwen2.5 14B from `[0,8)` to `[0,26)` and took the idle 1.5B drafter's card
/// memory (`Freeing graphics memory from an idle model`); the drafter came back
/// on the processor (46 ms a guess against 1), and a drafter LIVE there answers
/// the room question with `None` (`max_hostable_layers_beside_guest`), so the
/// plan leaving it room was never priced again and no tree could flow for the
/// rest of the worker's life: on the real link (300 ms, 2026-12-19
/// `real_link_readme353f`, v0.3.353) the first two replies flowed at 11.9 and
/// 13.1 tok/s, the third and every later one streamed at 4.1-5.5 prose and
/// 9.1-11.0 code, both arms alike. The v0.3.343 run on the same rig (12-13,
/// before the trial) kept `[0,8)`-`[0,10)` and the drafter on the card for
/// every reply. A held range is never given back for a drafter's room
/// (FUTURE_WORK #633), so a trial that grows one is a switch, not a pull.
///
/// Prior art: bandits with switching costs (Dekel et al., "Bandits with
/// Switching Costs: T^{2/3} Regret", STOC 2014) and conservative bandits (Wu
/// et al., ICML 2016) — a pull that changes the state the other arm needs is
/// not a free sample, and exploration is held to where the baseline is kept;
/// vLLM loads its drafter beside the target once and never trades it for the
/// target's layers mid-run (`GPUModelRunner.load_model`).
fn plain_plan_is_tried(
    using: Option<crate::inference::pipeline::DrafterUse>,
    every_drafter: bool,
) -> bool {
    match using {
        Some(crate::inference::pipeline::DrafterUse::ForARecurrentTarget) => true,
        Some(crate::inference::pipeline::DrafterUse::Anywhere) => every_drafter,
        None => false,
    }
}

/// `SWARMLLM_PLAIN_TRIAL=all` explores the plain plan for every drafter
/// ([`plain_plan_is_tried`]) — the rule of 2026-12-17, for an A/B inside one
/// binary. Read once.
fn plain_trial_every_drafter() -> bool {
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ALL.get_or_init(|| {
        std::env::var("SWARMLLM_PLAIN_TRIAL").is_ok_and(|v| v.trim().eq_ignore_ascii_case("all"))
    })
}

/// Is a candidate's cold load waived, up to a bound ([`load_a_trial_waives`]),
/// for this request — it explores a yield:
/// a split's ([`crate::daemon::state::split_rounds::YieldPriors::explores`])
/// or the arm without the drafter (`without_the_drafter_prior_for_request`),
/// and the one request that would make the measurement is priced as the
/// routes run once loaded (`NodeCandidate::cold_load_ms`). Before, the second
/// arm's exploration still charged a fresh node the plain plan's whole load,
/// ~21 layers on the 27B against the room plan's one, and it could lose
/// every time (pre-release review 2026-12-17).
///
/// Only so that a SPLIT may win: a request whose waived loads chose one
/// computer for the whole model is planned again, exploring nothing
/// ([`PipelineScheduler::assemble_pipeline_for`], #692).
pub(super) fn exploring_waives_the_load(
    yields: crate::daemon::state::split_rounds::YieldPriors,
    without_the_drafter: crate::daemon::state::split_rounds::YieldPrior,
) -> bool {
    yields.explores()
        || without_the_drafter == crate::daemon::state::split_rounds::YieldPrior::Explore
}

/// The most of one load a request that explores is not charged for.
/// The loads the waiver was built for are this node's share of a split read
/// from its own disk, 4 s for the 14B's on Thailand's card (2026-11-13).
const TRIAL_LOAD_MS: f32 = 10_000.0;

/// How much of each load this request is not charged, in ms
/// (`NodeCandidate::load_waived_ms`): [`TRIAL_LOAD_MS`] where it explores
/// ([`exploring_waives_the_load`]), nothing else. A load is a computer's run
/// of layers: a peer with two runs in a chain is waived twice. This computer's
/// run may be cut into pieces, so its waiver is spread
/// ([`a_trials_load_rate_here`]).
///
/// Waived WHOLE, a trial chose among plans as if no computer had anything to
/// read, and every model's third split is a trial (#767). On 2026-12-25, one
/// question at a time: Qwen3-30B-A3B left the four computers that had just
/// answered with a first word in 2.4 s for three that had all 48 layers to
/// read, 78 and 64 s of it on two of them by their own figures, and its first
/// word took 71.5 s; Qwen3.6 35B-A3B was given to two computers that had 27
/// and 13 layers to read, waited 48 s for a refusal and ended without a reply.
/// A split that needs such a load is priced with it, so a chain already loaded
/// is the one tried and measured.
///
/// Prior art: conservative bandits (Wu et al., ICML 2016) explore an untried
/// arm only while the loss against the known default stays within a budget.
/// A/B `SWARMLLM_EXPLORED_LOAD=free` waives it whole again (read once).
fn load_a_trial_waives(
    yields: crate::daemon::state::split_rounds::YieldPriors,
    without_the_drafter: crate::daemon::state::split_rounds::YieldPrior,
) -> f32 {
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !exploring_waives_the_load(yields, without_the_drafter) {
        0.0
    } else if *WHOLE
        .get_or_init(|| std::env::var("SWARMLLM_EXPLORED_LOAD").is_ok_and(|v| v.trim() == "free"))
    {
        f32::INFINITY
    } else {
        TRIAL_LOAD_MS
    }
}

/// What a layer read on THIS computer is charged a trial: its own figure less
/// its share of what the trial waives, over the `layers` it could run.
///
/// The search joins pieces of this computer's run back to back, at no price
/// for the join, so a waiver taken off each piece ([`NodeCandidate::cold_load_ms`])
/// grew with the cuts: 24 layers of 1 s each, cut at 8, 14 and 19, cost
/// nothing, and a trial could still read them all past a chain already loaded
/// (review of #767, 2026-12-26). By the layer, no cut changes the sum. A peer
/// held to a bound never follows itself (`parallax::capped_peer_takes`).
fn a_trials_load_rate_here(ms_per_layer: f32, waived_ms: f32, layers: u32) -> f32 {
    (ms_per_layer - waived_ms / layers.max(1) as f32).max(0.0)
}

/// `SWARMLLM_WARM_LOAD_PRICE=free` (read once): a peer that served the model and
/// has not yet said what it holds loads nothing for ANY range, as before #695.
fn a_warm_load_is_free() -> bool {
    static FREE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FREE.get_or_init(|| std::env::var("SWARMLLM_WARM_LOAD_PRICE").is_ok_and(|v| v == "free"))
}

/// `SWARMLLM_EXPLORED_WHOLE=kept` keeps the plan of a request that explored and
/// chose one computer for the whole model, its loads waived — the rule before
/// #692, for an A/B inside one binary. Read once.
fn an_explored_whole_plan_is_kept() -> bool {
    static KEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KEPT.get_or_init(|| {
        std::env::var("SWARMLLM_EXPLORED_WHOLE")
            .is_ok_and(|v| v.trim().eq_ignore_ascii_case("kept"))
    })
}

/// Does a computer's part of the model start or end before `first_cut`
/// (`split::GgufTensorMeta::first_cut`), at neither end of the model?
fn cuts_before((start, end): (u32, u32), first_cut: u32) -> bool {
    [start, end].iter().any(|cut| (1..first_cut).contains(cut))
}

/// Does `plan` run all of the model's `num_layers` on ONE computer?
fn runs_whole_on_one(plan: &PipelineAssignment, num_layers: u32) -> bool {
    plan.tp_groups.is_empty()
        && matches!(plan.segments.as_slice(),
            [only] if only.layer_range.0 == 0 && only.layer_range.1 >= num_layers)
}

/// `SWARMLLM_DRAFTER_ROOM_PRICED=0` keeps the plan leaving the drafter room
/// whenever one routes, never priced against the plan without the cut
/// ([`the_plan_beside_the_drafter`]) — the plan before #463, for an A/B inside
/// one binary. Read once.
fn drafter_room_priced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SWARMLLM_DRAFTER_ROOM_PRICED").map_or(true, |v| v.trim() != "0")
    })
}

/// `SWARMLLM_YIELD_BY_PLACEMENT=0` credits a flow-only model's split yield to
/// every plan, wherever its layers run — the rule before gotcha #1321, for an
/// A/B inside one binary (`NodeCandidate::rounds_entered`,
/// `parallax::priced_for_split`). Read once.
pub(super) fn yield_by_placement() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SWARMLLM_YIELD_BY_PLACEMENT").map_or(true, |v| v.trim() != "0")
    })
}

/// `SWARMLLM_TAIL_PRICE=0` prices a split's last segment by its layers alone —
/// the rule before #777, for an A/B inside one binary
/// (`parallax::tail_beyond_its_layers_ms`). Read once.
pub(super) fn tail_work_is_priced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_TAIL_PRICE").map_or(true, |v| v.trim() != "0"))
}

/// `SWARMLLM_FLOW_BALANCE=0` plans every flowing split as the sum prices it,
/// never re-cut for the balance its flows measured (`NodeCandidate::flow_cap`,
/// #504) — for an A/B inside one binary; the balance still records. Read once.
fn flow_balance_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_FLOW_BALANCE").map_or(true, |v| v.trim() != "0"))
}

/// What [`the_plan_beside_the_drafter`] chose, and the prices it chose by.
#[derive(Debug)]
enum BesideTheDrafter {
    /// The plan leaving this node's drafter room: the cheaper — priced at
    /// `room_ms` against the plain plan's `plain_ms` — or there was no plan
    /// without the cut to weigh it against (every price `None`). Logged with
    /// the choice, as the plain plan's are: without them a field read could
    /// not tell why a first plan after a restart took the room (FUTURE_WORK
    /// #616).
    Room {
        segments: Vec<PipelineSegment>,
        room_ms: Option<f32>,
        plain_ms: Option<f32>,
        plain_leaves_room: Option<bool>,
    },
    /// The plan without the cut, priced below the one leaving the room.
    Plain {
        segments: Vec<PipelineSegment>,
        room_ms: f32,
        plain_ms: f32,
        /// Whether the plan without the cut leaves the drafter room anyway —
        /// else it was priced with no guesses.
        leaves_room: bool,
    },
}

impl BesideTheDrafter {
    /// The candidates the chosen plan was priced on when it was chosen: the
    /// cut's for the room plan, and for a plain plan leaving the drafter no
    /// room the yields without it. The completion line's prediction is made
    /// from these, so it states the price that decided, not the plan priced
    /// again at the drafter's yield it cannot get (gotcha #1323's residual).
    fn priced_on(&self, cut: &[NodeCandidate], candidates: &[NodeCandidate]) -> Vec<NodeCandidate> {
        match self {
            Self::Room { .. } => cut.to_vec(),
            Self::Plain {
                leaves_room: true, ..
            } => candidates.to_vec(),
            Self::Plain {
                leaves_room: false, ..
            } => priced_without_the_drafter(candidates),
        }
    }
}

/// `candidates` with each split yield replaced by what this model's splits
/// yielded guessed WITHOUT the drafter ([`NodeCandidate::yields_without_the_drafter`],
/// measured only), or none (a token a round) under
/// `SWARMLLM_YIELD_BY_GUESSER=0` — the price of a plan that leaves the
/// drafter no room ([`the_plan_beside_the_drafter`]).
fn priced_without_the_drafter(candidates: &[NodeCandidate]) -> Vec<NodeCandidate> {
    candidates
        .iter()
        .cloned()
        .map(|mut c| {
            let without = if crate::daemon::state::split_rounds::SplitGuesser::kept_apart() {
                c.yields_without_the_drafter
            } else {
                YieldsWithoutTheDrafter::default()
            };
            c.split_tokens_per_round = without.here_tail;
            c.split_tokens_per_round_far_tail = without.far_tail;
            c.split_tokens_per_round_far_head = without.far_head;
            c.split_tokens_per_round_far_head_far_tail = without.far_head_far_tail;
            c.guesses_only_in_a_flow = false;
            c
        })
        .collect()
}

/// [`NodeCandidate::yields_without_the_drafter`]: a split's yield per head
/// and tail, as `NodeCandidate`'s four `split_tokens_per_round*` fields are.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct YieldsWithoutTheDrafter {
    pub(crate) here_tail: Option<f32>,
    pub(crate) far_tail: Option<f32>,
    pub(crate) far_head: Option<f32>,
    pub(crate) far_head_far_tail: Option<f32>,
}

/// Which plan runs where the planner found one leaving this node's drafter
/// room ([`leaving_room_here`]'s cut, `room_plan`) and one without that cut
/// (`plain_plan`), on the same rung: the cheaper by [`parallax::chain_cost_ms`],
/// each priced as it would run (#463). Equal prices keep the room.
///
/// The candidates carry the drafter's yield for every split
/// (`pipeline::split_yield_prior` asks only that a drafter is HELD, never that
/// it fits), and the drafter loads only beside the layers a plan loads here
/// (`guest_fit_beside`). So a plain plan charging this node more than the
/// cut's room leaves its drafter none, and is priced at what this model's
/// splits yielded guessed WITHOUT it — the n-gram loop, the block drafter
/// ([`NodeCandidate::yields_without_the_drafter`], measured only) — or a token
/// a round where none has been measured, never at the drafter's yield it
/// cannot get. Such a yield is no flow's, so the flow's all-on-card line
/// (`guesses_only_in_a_flow`, gotcha #1321) does not hold it. One inside the
/// room is priced as it is.
///
/// Priced at a token a round, the 27B's plain split (`[0..21)` here, AU the
/// rest) was 36.4 s against the room's 37.9 where it ran 28 s against 46: its
/// loop wrote 3.1 tokens a round (gotcha #1323, 2026-12-17). A/B
/// `SWARMLLM_YIELD_BY_GUESSER=0`: a token a round, as before.
///
/// Before this the cut's plan ran whenever it routed: a first request after a
/// start, the cut at 25 layers of the 26 held here, was planned `[0..24)` here,
/// ONE layer on a computer 263 ms away, `[25..26)` here again, then Australia
/// — two more 263 ms crossings a round — and ran 2.1 tok/s where the plain
/// `[0..26)` + Australia ran 42.7 with the drafter beside it after all
/// (`real_link_f460end`, 2026-11-15).
///
/// Prior art: none found that PRICES a drafter's memory reservation against
/// the plan without it — llama.cpp's `--fit` fits the draft model and its
/// context together with the target, room first (`common_fit_extra_model`,
/// read 2026-11-16), its layers and device otherwise set by flag (`-ngld`,
/// `--device-draft`); vLLM, SGLang, TensorRT-LLM and MAX hold a static memory
/// fraction tuned by hand (FUTURE_WORK #463).
fn the_plan_beside_the_drafter(
    room_plan: Vec<PipelineSegment>,
    plain_plan: Option<Vec<PipelineSegment>>,
    cut: &[NodeCandidate],
    candidates: &[NodeCandidate],
    local_node_id: &NodeId,
    num_layers: u32,
    prompt_tokens: Option<u32>,
) -> BesideTheDrafter {
    let Some(plain) = plain_plan.filter(|_| drafter_room_priced()) else {
        return BesideTheDrafter::Room {
            segments: room_plan,
            room_ms: None,
            plain_ms: None,
            plain_leaves_room: None,
        };
    };
    let room = cut
        .iter()
        .find(|c| &c.node_id == local_node_id)
        .and_then(|c| c.max_hostable_layers);
    let here = candidates.iter().find(|c| &c.node_id == local_node_id);
    let charged_here: u32 = plain
        .iter()
        .filter(|s| &s.node_id == local_node_id)
        .map(|s| {
            // Weighed as it loads (#376), as the search held it.
            here.map_or(s.layer_range.1.saturating_sub(s.layer_range.0), |c| {
                c.charge_in_bound(s.layer_range, local_node_id)
            })
        })
        .sum();
    let leaves_room = room.is_none_or(|k| charged_here <= k);
    let unguessed: Vec<NodeCandidate>;
    let plain_priced_on = if leaves_room {
        candidates
    } else {
        unguessed = priced_without_the_drafter(candidates);
        &unguessed
    };
    let room_ms =
        parallax::chain_cost_ms(&room_plan, cut, local_node_id, num_layers, prompt_tokens);
    let plain_ms = parallax::chain_cost_ms(
        &plain,
        plain_priced_on,
        local_node_id,
        num_layers,
        prompt_tokens,
    );
    if plain_ms < room_ms {
        BesideTheDrafter::Plain {
            segments: plain,
            room_ms,
            plain_ms,
            leaves_room,
        }
    } else {
        BesideTheDrafter::Room {
            segments: room_plan,
            room_ms: Some(room_ms),
            plain_ms: Some(plain_ms),
            plain_leaves_room: Some(leaves_room),
        }
    }
}

/// How many layers a delegated peer actually RUNS, given the shape the caller
/// will build.
///
/// The whole model when privacy is off; the middle when it is on, because
/// [`boomerang_assignment`] keeps one layer at each end here. Both that builder
/// and [`delegation_target`]'s capacity gate read this, so the number the peer
/// is checked against is by construction the number it is handed — the
/// arithmetic being written out twice is precisely how the boomerang came to be
/// sized by a check that had never been given its span.
fn delegated_layer_span(num_layers: u32, encrypted: bool) -> u32 {
    if encrypted && num_layers >= BOOMERANG_MIN_LAYERS {
        num_layers - 2
    } else {
        num_layers
    }
}

/// Fewest layers a boomerang can be cut from: one at each end and at least one
/// in the middle.
const BOOMERANG_MIN_LAYERS: u32 = 3;

/// What a card/processor split delivers, in 7B-reference tokens a second. A
/// token's time is the sum of its layers' times, each on the device holding it
/// (llama.cpp's partial offload, `-ngl`, behaves the same way), so the two
/// speeds combine harmonically by the card's share of the layers — `share` is
/// `(on the card, in the run)`. A processor figure of 0.0 (unmeasured) stays
/// unknown; with no card figure or no share it is the processor's alone.
/// FUTURE_WORK #129: the local route of a model too big for the card was
/// priced as if none of it ran on the card.
pub(crate) fn split_tokens_per_sec(
    processor: f32,
    card: Option<f32>,
    share: Option<(usize, usize)>,
) -> f32 {
    let (Some(card), Some((on_card, total))) = (card, share) else {
        return processor;
    };
    if processor <= 0.0 || card <= 0.0 || total == 0 || on_card == 0 {
        return processor;
    }
    let on_card = on_card.min(total) as f32 / total as f32;
    1.0 / (on_card / card + (1.0 - on_card) / processor)
}

/// Build the boomerang: embedding here, the middle layers on `peer`, sampling
/// back here.
///
/// **The search can build this shape too, and normally does.** This builder is
/// now the FALLBACK — used when the priced search is unavailable, or when it
/// declined to price anything at all — not the primary path.
///
/// It used to be the only way to get a boomerang, and the reasoning was sound
/// at the time: asked to route one, the general search answered "run all of it
/// locally", because that satisfies the encrypted constraint at zero network
/// cost and nothing in its cost model knew this node was about to fall back to
/// its processor. Verified on two nodes on 2026-08-18. Both halves of that have
/// since changed — `gather_candidates` prices the local candidate at PROCESSOR
/// speed when the request would run there (#444, 2026-09-03), and
/// `route_shortest_path` adds split points at 1 and n-1 when this node holds
/// every layer (v0.3.163) — so the answer it gives today is the boomerang, at a
/// price, against every other shape.
///
/// Note what has NOT changed: teaching the search that local compute is
/// expensive with a CONSTANT is what the reverted `cbbed678` did, and it
/// distorted every other route. The local figure is measured, which is the
/// whole difference.
///
/// The split is deliberately lopsided: one layer at each end, everything else on
/// the peer. The local segments exist to satisfy privacy — the first does the
/// token embedding, the last the norm and output head — and every layer kept
/// here is a layer running on the CPU we are trying to get off.
///
/// `None` when the model is too short to split three ways, or either side does
/// not cover what it needs; the caller then keeps the request local.
fn boomerang_assignment(
    local: &NodeCandidate,
    peer: &NodeCandidate,
    num_layers: u32,
) -> Option<Vec<PipelineSegment>> {
    // Need a layer at each end and at least one in the middle.
    if num_layers < BOOMERANG_MIN_LAYERS {
        return None;
    }
    let covers = |c: &NodeCandidate, from: u32, to: u32| {
        c.available_ranges.iter().any(|r| r.0 <= from && r.1 >= to)
    };
    // The local node must own both ends — that IS prompt privacy — and the peer
    // must cover the middle it is being given.
    if !local.can_be_first || !local.can_be_last {
        return None;
    }
    if !covers(local, 0, 1) || !covers(local, num_layers - 1, num_layers) {
        return None;
    }
    if !covers(peer, 1, num_layers - 1) {
        return None;
    }
    Some(vec![
        PipelineSegment {
            node_id: local.node_id.clone(),
            shard_id: local.shard_id.clone(),
            layer_range: (0, 1),
            fresh_slice: false,
        },
        PipelineSegment {
            node_id: peer.node_id.clone(),
            shard_id: peer.shard_id.clone(),
            layer_range: (1, num_layers - 1),
            fresh_slice: false,
        },
        PipelineSegment {
            node_id: local.node_id.clone(),
            shard_id: local.shard_id.clone(),
            layer_range: (num_layers - 1, num_layers),
            fresh_slice: false,
        },
    ])
}

/// Maximum number of GPUs in a tensor-parallel group. AllReduce communication
/// between layers requires low latency, so groups are bounded to LAN-class
/// peers; 4 keeps the all-reduce ring small enough for sub-millisecond
/// per-token sync on a single switch.
const MAX_TP_GROUP_SIZE: usize = 4;

/// Latency charged to a holder reachable only through an application-level
/// relay (NETWORKING_PLAN §4 "reachable-via-relay" tier).
///
/// A relayed forward is us → relay → target instead of us → target, so it costs
/// roughly one extra RTT each way. This is a *cost* adjustment used for ranking
/// within a reachability tier; it is NOT what keeps direct ahead of relayed —
/// see [`ReachTier`] for that. An additive penalty cannot enforce an ordering,
/// which is exactly how the old arrangement failed.
const RELAY_HOP_LATENCY_PENALTY_MS: u32 = 150;

/// Latency assumed for a peer we have never successfully timed.
///
/// Deliberately pessimistic. The previous default was 100 ms, which is *better
/// than most real peers* — so a peer we knew nothing about outranked one we had
/// measured and found merely mediocre. Unknown is not the same as good.
/// [`ReachTier`] already sorts unmeasured peers behind measured ones in the
/// same tier; this value only affects cost arithmetic.
const UNMEASURED_PEER_LATENCY_MS: u32 = 300;

/// Latency assumed for a peer that is not in the registry at all.
const UNKNOWN_PEER_LATENCY_MS: u32 = 400;

/// Per-layer compute cost assumed for a peer with neither a measurement nor an
/// advertised throughput. Chosen to sit in the middle of the range real peers
/// occupy, so an unrated peer is neither favoured nor disqualified — the cost
/// is then decided by the terms we *do* know, principally network latency.
const DEFAULT_COMPUTE_MS_PER_LAYER: f32 = 20.0;

/// How a candidate is reachable, and whether its latency is a measurement or a
/// guess. **Ordered best-first, and compared before any cost.**
///
/// This exists because the documented guarantee — "a directly-connected holder
/// always outranks a relayed one" — was implemented as an additive 150 ms
/// penalty, and an additive penalty cannot guarantee an ordering. A relay-only
/// peer that had never been timed scored `100 (default) + 150 = 250` and so
/// beat a *measured* direct peer at 570 ms. Both halves of that were wrong: the
/// unknown peer was flattered by the optimistic default, and the penalty was
/// too small to dominate a real-world latency spread. Observed live on
/// 2026-08-01, where the relay-only peer was also the one whose forward timed
/// out with no standby.
///
/// Making the tier a separate, higher-priority sort key means the guarantee
/// holds for any latency values whatsoever. Relayed holders remain *usable* —
/// they simply rank behind direct ones, which is what the tier was always
/// meant to express.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ReachTier {
    /// This node. No network at all.
    Local,
    /// Directly connected, and we have a real latency sample.
    DirectMeasured,
    /// Directly connected, never successfully timed.
    DirectUnmeasured,
    /// Reachable only through a relay, with a latency sample.
    RelayedMeasured,
    /// Reachable only through a relay, never timed. The weakest evidence there
    /// is: we know neither that we can reach it directly nor how far it is.
    RelayedUnmeasured,
}

/// Static adjacency table for adjacent regions (0.5 score).
/// These pairs represent geographically close countries where cross-region
/// latency is typically acceptable for inference.
const ADJACENT_REGIONS: &[(&str, &str)] = &[
    ("US", "CA"),
    ("US", "MX"),
    ("DE", "FR"),
    ("DE", "NL"),
    ("DE", "AT"),
    ("DE", "CH"),
    ("DE", "PL"),
    ("FR", "ES"),
    ("FR", "IT"),
    ("FR", "BE"),
    ("GB", "IE"),
    ("GB", "FR"),
    ("GB", "NL"),
    ("JP", "KR"),
    ("JP", "TW"),
    ("AU", "NZ"),
    ("SE", "NO"),
    ("SE", "FI"),
    ("SE", "DK"),
    ("BR", "AR"),
    ("SG", "MY"),
    ("IN", "BD"),
];

/// Check if two regions are adjacent.
fn regions_adjacent(a: &str, b: &str) -> bool {
    ADJACENT_REGIONS.iter().any(|(x, y)| {
        (x.eq_ignore_ascii_case(a) && y.eq_ignore_ascii_case(b))
            || (x.eq_ignore_ascii_case(b) && y.eq_ignore_ascii_case(a))
    })
}

impl PipelineScheduler {
    /// Learn this model's geometry before a plan prices anyone's memory.
    ///
    /// Delegates to `SharedState::ensure_model_geometry`, which carries the
    /// reasoning and the bound. It lives here because `shared_state` is
    /// private and should stay so: the router asks the scheduler to prepare
    /// itself, rather than reaching through it.
    ///
    /// **Not called by `assemble_pipeline_for`, which is synchronous** — this
    /// is a fetch, and making the planner async to hold it would be a large
    /// refactor for a step the one real caller can take first.
    pub(crate) async fn ensure_model_geometry(&self, model_id: &ModelId) {
        self.shared_state.ensure_model_geometry(model_id).await;
        // This node's own segment loads by them, where it holds one (#672).
        self.shared_state.side_files_for_a_load(model_id).await;
    }

    /// Say what prompt privacy is costing this request, when it is material.
    ///
    /// Rate-limited per model: a boomerang is chosen on EVERY request to that
    /// model, and anything repeated per request is repeated at the user for
    /// ever — the lesson the manifest-rejection limiter already carries.
    fn report_privacy_cost(
        &self,
        model_id: &ModelId,
        peer: &NodeCandidate,
        candidates: &[NodeCandidate],
        local_node_id: &NodeId,
        num_layers: u32,
        prompt_tokens: Option<u32>,
    ) {
        let Some(extra_ms) =
            privacy_cost_ms(peer, candidates, local_node_id, num_layers, prompt_tokens)
        else {
            return;
        };
        let whole_on_peer = parallax::vertex_cost(
            peer,
            (0, num_layers),
            local_node_id,
            num_layers,
            prompt_tokens,
        )
        .total();
        self.announce_privacy_cost(
            model_id,
            extra_ms,
            whole_on_peer,
            Some(&peer.node_id),
            prompt_tokens,
        );
    }

    /// Say what prompt privacy is costing the plan being TAKEN, priced against
    /// the cheapest route the search finds with privacy off (#165).
    ///
    /// [`Self::report_privacy_cost`] prices the gate's one-peer boomerang and is
    /// reached only where the gate's plan is the answer. With the priced search
    /// on — the default, whenever there is more than one candidate — the search
    /// chooses, and the notice never fired: GLM-4-9B went through a five-segment
    /// boomerang at 95 s for 48 tokens (2026-10-04) and nothing said why. Asked
    /// here, at the planner's exit, of whatever plan every rung produced.
    ///
    /// Only a plan that starts and ends here with someone else in the middle is
    /// one privacy shaped; a plan that never leaves this node costs nothing by
    /// it, and saying otherwise would put a number on a route nobody took.
    #[allow(clippy::too_many_arguments)]
    fn report_privacy_cost_of_plan(
        &self,
        purpose: Purpose,
        model_id: &ModelId,
        segments: &[PipelineSegment],
        candidates: &[NodeCandidate],
        local_node_id: &NodeId,
        num_layers: u32,
        prompt_tokens: Option<u32>,
    ) {
        if !purpose.explains_a_real_request() {
            return;
        }
        let Some(extra) = privacy_cost_of_plan(
            segments,
            candidates,
            local_node_id,
            num_layers,
            prompt_tokens,
            self.shared_state.cfg().inference.parallax_partial_ranges,
        ) else {
            return;
        };
        // Once per assembly, like the route lines beside it: "why is this model
        // slow?" is answered by these two figures, and the notice below speaks
        // only past its bars and once per model per ten minutes.
        route_info!(purpose,
            model = %model_id,
            privacy_extra_ms = extra.extra_ms,
            without_privacy_ms = extra.without_ms,
            worth_saying = privacy_cost_is_worth_saying(extra.extra_ms, extra.without_ms),
            prompt_tokens = ?prompt_tokens,
            "DIAG: what keeping the first and last layers here adds to the route taken"
        );
        self.announce_privacy_cost(
            model_id,
            extra.extra_ms,
            extra.without_ms,
            None,
            prompt_tokens,
        );
    }

    /// The one place the privacy notice is decided and said: the size bars, the
    /// once-per-model rate limit and the wording, for both pricings above.
    fn announce_privacy_cost(
        &self,
        model_id: &ModelId,
        extra_ms: f32,
        without_ms: f32,
        peer: Option<&NodeId>,
        prompt_tokens: Option<u32>,
    ) {
        if !privacy_cost_is_worth_saying(extra_ms, without_ms) {
            return;
        }
        if !self
            .shared_state
            .note_privacy_cost_reported(model_id, PRIVACY_COST_REPORT_INTERVAL)
        {
            return;
        }
        let seconds = (extra_ms / 1000.0).round() as i64;
        tracing::info!(
            model = %model_id.0,
            peer = ?peer,
            privacy_extra_ms = extra_ms,
            without_privacy_ms = without_ms,
            prompt_tokens = ?prompt_tokens,
            "Prompt privacy is keeping the first and last layers on this node, \
             which is what most of this request's wait will be"
        );
        self.shared_state.emit_activity(
            crate::daemon::state::ActivityEvent::new(
                "inference",
                "privacy_cost",
                format!(
                    "Starting and finishing replies on this computer is adding about \
                     {seconds}s to replies from {}, and this computer is the slow part. You \
                     can turn it off for this model on its card in the Dashboard if you \
                     would rather have speed.",
                    model_id.0
                ),
            )
            .with_model(model_id.0.clone())
            .with_detail_num(seconds),
        );
    }

    /// How fast the last plan's reply should be written, in tokens a second,
    /// where that plan gave the whole model to ONE computer; `None` for a split
    /// and before a plan. For telling a reader what to expect of a model nobody
    /// has asked here (`api::admin_models::models_outlook`): over the 1,438
    /// replies in this node's log on 2026-12-23 such a hand-off wrote at 0.84 to
    /// 1.24 times this figure (the middle reply of each of ten models), a split
    /// at 0.33 to 1.55, which is no figure to give anybody.
    pub(crate) fn expected_whole_pace(&self) -> Option<f32> {
        *self.whole_pace.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn note_whole_pace(
        &self,
        segments: &[PipelineSegment],
        terms: &parallax::VertexCost,
        passes: f32,
    ) {
        let writing_ms = terms.network_ms + terms.compute_ms;
        *self.whole_pace.lock().unwrap_or_else(|e| e.into_inner()) =
            (segments.len() == 1 && writing_ms > 0.0).then_some(passes * 1000.0 / writing_ms);
    }

    pub fn new(shared_state: Arc<SharedState>) -> Self {
        Self {
            shared_state,
            whole_pace: Arc::default(),
            #[cfg(test)]
            local_processor_tokens_per_sec: None,
            #[cfg(test)]
            delegation_footprint_mb: None,
            #[cfg(test)]
            fresh_ask: false,
        }
    }

    /// This scheduler asking peers for fresh slices (#574), as the node does
    /// under `SWARMLLM_FRESH_ASK=1` ([`fresh_ask_on`]).
    #[cfg(test)]
    pub(super) fn asking_for_fresh_slices(mut self) -> Self {
        self.fresh_ask = true;
        self
    }

    /// Whether this scheduler asks peers for fresh slices: [`fresh_ask_on`],
    /// or a test's [`Self::asking_for_fresh_slices`].
    fn asks_for_fresh_slices(&self) -> bool {
        #[cfg(test)]
        {
            self.fresh_ask || fresh_ask_on()
        }
        #[cfg(not(test))]
        {
            fresh_ask_on()
        }
    }

    /// A scheduler whose local node's PROCESSOR speed is `tokens_per_sec`
    /// rather than whatever this machine measures — see the field.
    #[cfg(test)]
    pub(super) fn with_local_processor_speed(
        shared_state: Arc<SharedState>,
        tokens_per_sec: f32,
    ) -> Self {
        Self {
            shared_state,
            whole_pace: Arc::default(),
            local_processor_tokens_per_sec: Some(tokens_per_sec),
            delegation_footprint_mb: None,
            fresh_ask: false,
        }
    }

    /// As above, plus a model footprint, so the whole-model hand-off gate can
    /// actually run.
    ///
    /// `estimated_gpu_mb` reads `gguf_header.bin` off disk and no synthetic
    /// GGUF is committed, so in a unit test it answers `None` — and
    /// `delegation_target` returns on a zero footprint before it looks at a
    /// single candidate. Every assembly test written before this one therefore
    /// exercised the path with the gate switched off, which is fine when the
    /// fixture has no whole-model peer and useless for asserting what happens
    /// when it does.
    #[cfg(test)]
    pub(super) fn with_delegation_footprint(
        shared_state: Arc<SharedState>,
        tokens_per_sec: f32,
        model_vram_mb: u64,
    ) -> Self {
        Self {
            shared_state,
            whole_pace: Arc::default(),
            local_processor_tokens_per_sec: Some(tokens_per_sec),
            delegation_footprint_mb: Some(model_vram_mb),
            fresh_ask: false,
        }
    }

    /// The pinned model footprint, when a test set one; `None` in production.
    fn pinned_delegation_footprint_mb(&self) -> Option<u64> {
        #[cfg(test)]
        {
            self.delegation_footprint_mb
        }
        #[cfg(not(test))]
        {
            None
        }
    }

    /// This node's speed for a model its card cannot hold whole: the
    /// processor's, blended with the card's for the layers the loader puts on
    /// the card (`ModelProcessPool::card_share_for_planning`,
    /// [`split_tokens_per_sec`]). The ONE answer for every route that would run
    /// such a model here — the search's local candidate and the whole-model
    /// hand-off gate's baseline (#129).
    fn local_speed_off_the_card(
        &self,
        model_id: &ModelId,
        requester: crate::inference::process_pool::Requester,
    ) -> f32 {
        let processor = self.local_processor_speed();
        let card =
            self.shared_state.gpu_info.as_ref().and_then(|g| {
                crate::model::auto_manage::vram::node_tokens_per_sec_7b(Some(&g.name))
            });
        split_tokens_per_sec(
            processor,
            card,
            self.shared_state
                .model_process_pool
                .card_share_for_planning(model_id, requester),
        )
    }

    /// This node's processor speed in 7B reference tokens a second (a test may
    /// pin it).
    fn local_processor_speed(&self) -> f32 {
        self.pinned_local_processor_speed().unwrap_or_else(|| {
            crate::model::auto_manage::vram::node_tokens_per_sec_7b(None).unwrap_or(0.0)
        })
    }

    /// The pinned processor speed, when a test set one; `None` in production.
    fn pinned_local_processor_speed(&self) -> Option<f32> {
        #[cfg(test)]
        {
            self.local_processor_tokens_per_sec
        }
        #[cfg(not(test))]
        {
            None
        }
    }

    /// Assemble a pipeline for the given model.
    ///
    /// Algorithm (from spec):
    /// 1. Fetch model manifest from registry
    /// 2. Determine required layer ranges (0..num_layers)
    /// 3. Query model_registry.shard_holders for all nodes hosting shards of this model
    /// 4. For each node, fetch current load and latency from peer_registry
    /// 5. Greedy assignment: sort candidates by (latency ASC, load ASC, trust DESC),
    ///    assign the best available node covering the widest contiguous layer range
    /// 6. If any layer range has no available node -> fail
    /// 7. Identify standby nodes for each segment
    /// 8. Return PipelineAssignment
    #[cfg(test)]
    pub(crate) fn assemble_pipeline(
        &self,
        model_id: &ModelId,
        local_node_id: &NodeId,
    ) -> Result<PipelineAssignment, SwarmError> {
        self.assemble_pipeline_for(
            model_id,
            local_node_id,
            uuid::Uuid::new_v4(),
            Purpose::Route,
            None,
            crate::types::KeepAsked::Unasked,
        )
    }

    /// Assemble a pipeline for the given model with a specific request ID.
    /// Record what the cost model expected of the plan being returned, so the
    /// completion line can print it beside what the request actually cost.
    ///
    /// **Every route the caller can be handed goes through here**, not just the
    /// one the priced search builds. When this instrumentation shipped it was
    /// wired at the single point the DP path passes through — and
    /// `assemble_pipeline_for` returns a plan from six places. The four hand-off
    /// returns are all ahead of it, so a whole-model delegation and a privacy
    /// boomerang recorded nothing at all.
    ///
    /// That is precisely backwards for the question being asked. The
    /// calibration doubt is about `ASSUMED_FORWARD_PASSES`, and the measurement
    /// that raised it (#447(iii)) was a BOOMERANG priced ~5x apart from a dead
    /// heat — a hand-off shape. Measured on the live node 2026-09-09: five
    /// peers, ten hours of uptime, three deliberately-distributed requests
    /// across three models, and **not one `predicted_ms` in the log**, because
    /// every one of them was a `segments=1` hand-off.
    ///
    /// Local-only routes are still excluded, deliberately: there is no route
    /// choice to explain, and the comparison would be noise against a
    /// single-segment local run.
    fn note_route_prediction(
        &self,
        request_id: uuid::Uuid,
        segments: &[PipelineSegment],
        candidates: &[NodeCandidate],
        local_node_id: &NodeId,
        num_layers: u32,
        prompt_tokens: Option<u32>,
    ) {
        let terms = parallax::chain_cost_terms(
            segments,
            candidates,
            local_node_id,
            num_layers,
            prompt_tokens,
        );
        // The passes this request was priced for — the same on every
        // candidate — so the completion line says what the prediction assumed.
        let passes = candidates.first().map_or(
            parallax::ASSUMED_FORWARD_PASSES,
            NodeCandidate::forward_passes,
        );
        self.note_whole_pace(segments, &terms, passes);
        self.shared_state.note_predicted_route_cost(
            request_id,
            terms.total() as u32,
            passes as u32,
            parallax::chain_tokens_per_round(segments, candidates, local_node_id, num_layers),
            crate::inference::trace::PredictedTerms {
                network_ms: terms.network_ms as u32,
                compute_ms: terms.compute_ms as u32,
                prefill_ms: terms.prefill_ms as u32,
                queue_ms: terms.load_ms as u32,
                transfer_ms: terms.transfer_ms as u32,
                cold_load_ms: terms.cold_load_ms as u32,
            },
        );
        self.shared_state.note_led_pass_price(
            request_id,
            parallax::led_pass_ms(segments, candidates, local_node_id, num_layers),
        );
    }

    /// Another build of `model_id` there is room for now, by what the computers
    /// offer (`Purpose::WithinOffers`) and without those that turned
    /// `request_id` down — named to the caller whose own build has none (#791): a model
    /// people run stands as several uploads, and the one asked for may sit whole
    /// on one computer too small for it while another upload's holders have the
    /// room between them. Named, never switched to: the caller asked for this
    /// file. Plans each build once and may read a header, so off the runtime.
    pub(crate) fn another_build_with_a_route(
        &self,
        model_id: &ModelId,
        request_id: uuid::Uuid,
        keep: crate::types::KeepAsked,
    ) -> Option<ModelId> {
        // Asked as a request of its own: the refused one's trace is still open,
        // and a plan writes its prediction there.
        let asked = uuid::Uuid::new_v4();
        self.shared_state.carry_refusals(request_id, asked);
        let builds = self.shared_state.complete_builds_in_reach(model_id);
        let found = builds.into_iter().find(|build| {
            self.assemble_pipeline_for(
                build,
                self.shared_state.identity.node_id(),
                asked,
                Purpose::WithinOffers,
                None,
                keep,
            )
            .is_ok()
        });
        self.shared_state.release_request_state(&asked);
        found
    }

    /// [`Self::assemble_any_pipeline_for`], held to what the model can run as.
    /// A model whose layers read an earlier layer's cache or a per-layer input
    /// built from the prompt's tokens (Gemma 4 E2B/E4B,
    /// `GgufTensorMeta::runs_only_whole`) runs only on ONE computer holding
    /// every layer — this node, or a peer it is handed to whole. The search is
    /// kept to such plans where it is built (`runs_only_whole`); this is the
    /// one check every return passes, so a plan shape added later cannot hand
    /// such a model a split.
    ///
    /// **A request that explores and chooses no split is planned again as one
    /// that explores nothing** (FUTURE_WORK #692): every load charged, no yield
    /// optimistic. Its loads are waived so that an untried split may win ([`exploring_waives_the_load`]); a plan that puts
    /// the whole model on one computer tried none, and was chosen as if the load
    /// it makes were free. 2026-12-22, Qwen2.5 14B: the fourth question of a
    /// fresh node, three splits with a 3060 in Australia behind it at 18-21
    /// (prose) and 35 (code) tok/s, went there whole, 5.8 s of loading waived,
    /// and took 21.4 s. The peer dropped its `[21, 48)`, all on its card, for `[0, 48)`
    /// with 20 of 48 layers there, and every later reply, split or whole, wrote
    /// 10-19 tok/s. A pull that changes the state the other arm needs is not a
    /// free sample (`plain_plan_is_tried`'s prior art; ServerlessLLM, OSDI '24,
    /// prices every server with its load time, and Bao, SIGMOD '21, falls back
    /// on the plan it would have made without exploring).
    pub fn assemble_pipeline_for(
        &self,
        model_id: &ModelId,
        local_node_id: &NodeId,
        request_id: uuid::Uuid,
        purpose: Purpose,
        prompt: impl Into<cached_prefix::PromptPlan>,
        // The caller's instruction to keep the request on this computer (#251
        // (2b)) — required, so no plan is made without its scope.
        keep: crate::types::KeepAsked,
    ) -> Result<PipelineAssignment, SwarmError> {
        // Every routing line of a real request's plan names the request: the
        // log prints a span's fields before each line inside it. Without it a
        // `DIAG: pipeline candidate` line — already at tracing's 32-field cap —
        // could not be tied to the `Pipeline segment` lines that say which
        // candidates the request went to, so "was that peer passed over?" had
        // no answer once two requests planned at once (field report 11-12).
        // Synchronous to its return, so the guard never crosses an `.await`.
        let _plan = purpose
            .explains_a_real_request()
            .then(|| tracing::info_span!("plan", request_id = %request_id).entered());
        let prompt: cached_prefix::PromptPlan = prompt.into();
        let num_layers = self
            .shared_state
            .model_registry
            .get_manifest(model_id)
            .map_or(0, |m| m.num_layers);
        let plan_with = |prompt: cached_prefix::PromptPlan| {
            // A plan that keeps the request here records no prediction, so an
            // earlier plan's is dropped before each.
            self.shared_state.forget_predicted_route_cost(request_id);
            self.assemble_any_pipeline_for(
                model_id,
                local_node_id,
                request_id,
                purpose,
                prompt,
                keep,
            )
        };
        let offers_noted_before = self
            .shared_state
            .planned_past_offered_memory(request_id)
            .is_some();
        let mut plan = plan_with(prompt.clone())?;
        let explored = || {
            prompt.yield_prior.explores()
                || self
                    .shared_state
                    .metrics
                    .split_rounds
                    .explores_without_the_drafter(&model_id.0, request_id)
        };
        if runs_whole_on_one(&plan, num_layers) && explored() && !an_explored_whole_plan_is_kept() {
            // Prices change which plan is made, never whether one can be: an
            // error here is the swarm's since, and fails the request as it
            // would have failed the first plan.
            // What the dropped plan noted about its holders' memory goes with
            // it; an earlier attempt's note stands.
            if !offers_noted_before {
                self.shared_state
                    .forget_planned_past_offered_memory(request_id);
            }
            plan = plan_with(prompt.exploring_nothing())?;
            route_info!(purpose,
                model = %model_id,
                segments = plan.segments.len(),
                still_whole = runs_whole_on_one(&plan, num_layers),
                "DIAG: this request was to try a split at its best and its plan ran the whole \
                 model on one computer, so it was planned again as an ordinary request"
            );
        }
        if self.runs_only_whole(model_id) && !runs_whole_on_one(&plan, num_layers) {
            route_info!(purpose,
                model = %model_id,
                segments = plan.segments.len(),
                tp_groups = plan.tp_groups.len(),
                "This model runs only whole on one computer, and no computer holding all \
                 of it has the room"
            );
            return Err(SwarmError::InsufficientCapacity(model_id.clone()));
        }
        let first_cut = self.first_cut(model_id);
        if (plan.segments.iter()).any(|s| cuts_before(s.layer_range, first_cut)) {
            route_info!(purpose,
                model = %model_id,
                first_cut,
                segments = ?plan.segments.iter().map(|s| s.layer_range).collect::<Vec<_>>(),
                "One of this model's first layers reads the prompt's words, and no computer \
                 holding them all has the room"
            );
            return Err(SwarmError::InsufficientCapacity(model_id.clone()));
        }
        Ok(plan)
    }

    /// The first layer this model may be cut at (`GgufTensorMeta::first_cut`);
    /// 1 while its header is unknown — the loader refuses a part that starts
    /// before it regardless.
    fn first_cut(&self, model_id: &ModelId) -> u32 {
        self.shared_state
            .gguf_meta_for(model_id)
            .map_or(1, |m| m.first_cut())
    }

    /// Does this model run only whole on one computer
    /// (`GgufTensorMeta::runs_only_whole`)? `false` while its header is
    /// unknown — the loader refuses a partial range of one regardless.
    fn runs_only_whole(&self, model_id: &ModelId) -> bool {
        self.shared_state
            .gguf_meta_for(model_id)
            .is_some_and(|m| m.runs_only_whole())
    }

    fn assemble_any_pipeline_for(
        &self,
        model_id: &ModelId,
        local_node_id: &NodeId,
        request_id: uuid::Uuid,
        // Whether this plan is for a request or for a preview of one. It
        // changes nothing about the plan — only how loudly the routing is
        // explained. See `Purpose`.
        purpose: Purpose,
        // Roughly how many tokens of prompt this request carries, when the
        // caller knows, and how much of it this node's worker already holds
        // (`cached_prefix::PromptPlan`). A bare `Option<u32>` converts with no
        // cache credit, and `None` prices the request exactly as this scheduler
        // did before prompt length was threaded through, so a caller with no
        // prompt in hand loses nothing.
        prompt: impl Into<cached_prefix::PromptPlan>,
        keep: crate::types::KeepAsked,
    ) -> Result<PipelineAssignment, SwarmError> {
        let prompt = prompt.into();
        let prompt_tokens = prompt.tokens;
        let manifest = self
            .shared_state
            .model_registry
            .get_manifest(model_id)
            .ok_or_else(|| SwarmError::ModelNotAvailable(model_id.clone()))?;

        let num_layers = manifest.num_layers;
        if num_layers == 0 {
            return Err(SwarmError::PipelineError(
                "Model has zero layers".to_string(),
            ));
        }

        let start = std::time::Instant::now();

        // A model the owner keeps on this computer, or a request its caller
        // asked to keep here (#251 (2b)), runs here whole or not at all
        // (#251). Refused up front when this computer does not hold all of
        // it: every plan for it would need a peer for the rest. Asked of the
        // parts held, never of a registration — a model bigger than the card
        // is not registered, and was refused while it ran here with the
        // setting off (`SharedState::parts_missing_here`).
        let kept = crate::pool::scope::kept_here(&self.shared_state, model_id, keep);
        if let Some(kept) = kept {
            let missing_shards = self.shared_state.parts_missing_here(model_id);
            if !missing_shards.is_empty() {
                return Err(kept.refusal(manifest.name.clone(), missing_shards));
            }
        } else if let Some(refusal) = self
            .shared_state
            .swarm_use_here()
            .refusal(manifest.name.clone())
            // Its OWNER's request only: a split led here for a peer is planned
            // in the same scope, but this refusal speaks of this computer, and
            // the peer would read it as the head's failure (security review,
            // 2026-11-04). Such a plan fails as any narrow scope's does.
            .filter(|_| {
                !self
                    .shared_state
                    .route_plan_override(request_id)
                    .is_some_and(|o| o.lead_here)
            })
        {
            // A computer that may not use the swarm (`swarm_use`) reaches only
            // itself and its pool (`request_scope`). Told so up front when
            // they do not hold all of the model — every plan would need a
            // computer that refuses it — instead of a "no reachable node" for
            // a swarm that is there.
            if !crate::pool::scope::parts_outside_scope(&self.shared_state, &manifest, keep)
                .is_empty()
            {
                // Unless private mode or "Local network only" refuses it
                // anyway: that is said first, as no wait for this computer's
                // own parts would lift it (`home_refusal_no_wait_lifts`).
                return Err(crate::pool::scope::home_refusal_no_wait_lifts(
                    &self.shared_state,
                    &manifest,
                )
                .unwrap_or(refusal));
            }
        }

        // Per-model choice, then explicit global, then on automatically when this
        // node holds both ends — see `encrypted_pipeline_for`. Asked per REQUEST
        // because a `swarm_route` override can release the very ends the
        // automatic default rests on.
        let encrypted = self
            .shared_state
            .encrypted_pipeline_for_request(model_id, request_id);
        if encrypted {
            route_info!(purpose,
                model = %model_id,
                "Encrypted pipeline active — forcing first+last segments to local node"
            );
        }

        // Where would THIS request run on this node — the card, or the
        // processor? Asked at most once per assembly, and only if the local
        // node turns out to hold any of the model: `serves_on_cpu` prices the
        // model against the graphics budget, which reads its header off disk
        // for a model with no resident worker, and that cost belongs on the
        // path that needs the answer rather than on every assembly.
        //
        // The answer feeds two things. The local candidate's own speed
        // (`gather_candidates`), so the search prices this node by the device
        // the request would actually get — a node whose card is too small for
        // this model was priced at its card's speed, which is a speed it was
        // not going to deliver. And the whole-model hand-off below.
        // Whose request this is: the owner's spawn takes the card from a
        // model only the swarm has used lately (#483 (a)), so the device is
        // read as THEIR spawn would read it.
        let requester = crate::inference::pipeline::requester_for_override(
            self.shared_state.route_plan_override(request_id).as_ref(),
        );
        let local_runs_on_processor = std::cell::OnceCell::new();
        let local_on_processor = || {
            *local_runs_on_processor.get_or_init(|| {
                self.shared_state
                    .model_process_pool
                    .serves_on_cpu(model_id, requester)
            })
        };

        // Gather all candidates: nodes that have shards for this model
        let candidates = self.gather_candidates(
            &manifest,
            local_node_id,
            request_id,
            prompt,
            purpose,
            &local_on_processor,
            keep,
        );
        // A model that runs only whole (Gemma 4 E2B/E4B) is a candidate only
        // where one computer holds every layer: a part of it is no use alone.
        let whole_only = self.runs_only_whole(model_id);
        let candidates: Vec<NodeCandidate> = if whole_only {
            candidates
                .into_iter()
                .filter(|c| {
                    c.available_ranges
                        .iter()
                        .any(|r| r.0 == 0 && r.1 >= num_layers)
                })
                .collect()
        } else {
            candidates
        };
        if candidates.is_empty() {
            if let Some(kept) = kept {
                return Err(kept.refusal(
                    manifest.name.clone(),
                    self.shared_state.parts_missing_here(model_id),
                ));
            }
            // Private mode or "Local network only" (#564): a specific error
            // showing which shards are missing, in the words of the switch.
            if let Some(home) = crate::pool::scope::home_scope(&self.shared_state) {
                // Which shards no allowed node holds — the same scope
                // gather_candidates considered eligible, cross-pool extras
                // included (R134.7).
                return Err(home.refusal(
                    manifest.name.clone(),
                    crate::pool::scope::parts_outside_scope(&self.shared_state, &manifest, keep),
                ));
            }
            return Err(SwarmError::InsufficientCapacity(model_id.clone()));
        }

        // Holding every layer is not the same as being able to run them well.
        // Before taking the local fast path, check whether this node is about
        // to serve the model from its CPU because the model does not fit its
        // GPU — and whether a nearby peer could do better.
        //
        // Two ways it can, and prompt privacy decides which:
        //
        // - Privacy OFF: hand the peer the whole model. One segment, no
        //   per-token network, the `remote_generate` fast path.
        // - Privacy ON: the boomerang this node already knows how to build —
        //   embedding and sampling stay here, the middle layers go to the peer
        //   as encrypted activations. The peer never sees the prompt or the
        //   sampled tokens, so the guarantee is kept in full.
        //
        // The second is what `encrypted_pipeline` is FOR, and the routing for
        // it is already wired: `route_shortest_path` is passed
        // `parallax_partial_ranges || encrypted`, which lets a peer holding the
        // whole model be cut down to a middle segment. All that was missing is
        // getting there — the local fast path below returns first, so a
        // privacy-on node ran everything on its own CPU with an idle GPU peer
        // beside it and no way to use it.
        let local_covers_everything = candidates.iter().any(|c| {
            c.node_id == *local_node_id
                && c.available_ranges
                    .iter()
                    .any(|r| r.0 == 0 && r.1 >= num_layers)
        });
        // "Start and finish on this computer" for a model that runs only whole
        // is the whole model here: there is no boomerang to cut from it.
        if whole_only && encrypted {
            let Some(local_cand) = candidates.iter().find(|c| c.node_id == *local_node_id) else {
                return Err(SwarmError::PromptPrivacyUnavailable {
                    model_id: manifest.name.clone(),
                });
            };
            route_info!(purpose,
                model = %model_id,
                "Runs only whole, and starts and finishes on this computer — single local segment"
            );
            return Ok(self.local_only_assignment(
                request_id,
                local_node_id,
                local_cand,
                num_layers,
            ));
        }
        // Set below when this node holds every layer but would run the model on
        // its processor: then the routing search is allowed to compete with the
        // local fast path, on the strength of the local candidate now being
        // priced at processor speed.
        let mut pipeline_may_beat_local = false;
        // The whole-model hand-off, held rather than returned.
        //
        // Until 2026-09-08 a gate that found a peer RETURNED, so the priced
        // search never ran — which meant the one case where the gate is
        // confidently wrong was the one case nothing checked it. Every routing
        // defect of the last three releases was an instance: #447 chose a card
        // 500 ms away over a LAN card the gate could not see, #478 priced a
        // shape it was not assigning, #479 vetoed on a term the search does not
        // use. Each was fixed by teaching the gate one more thing the search
        // already knew.
        //
        // The search subsumes it now, and only recently: `gather_candidates`
        // has priced the local candidate at PROCESSOR speed since #444
        // (2026-09-03), and `route_shortest_path` has been able to cut a
        // boomerang out of a whole-model peer since the split points at 1 and
        // n-1 landed in v0.3.163. Both are preconditions, and both postdate the
        // "constructed rather than searched" note on `boomerang_assignment`,
        // which was verified on 2026-08-18 against a cost model that genuinely
        // could not see this node's fallback to its processor.
        //
        // So the gate keeps the one judgement the search does not make — trust,
        // now shared as `trusted_with_the_plaintext_prompt` — and its plan
        // survives as the fallback for when the search declines to price
        // anything at all. It is NOT consulted when the search made a real
        // comparison and this node won it: that would be two decision-makers
        // again, which is the whole thing being retired.
        let mut hand_off: Option<PipelineAssignment> = None;
        if local_covers_everything {
            let pool = &self.shared_state.model_process_pool;
            // Ask the cheap question first and only price the model if the
            // answer was yes. `delegation_target` returns `None` on a node that
            // is not degraded WITHOUT reading `model_vram_mb`, but Rust
            // evaluates every argument before the call — and
            // `estimated_gpu_mb` re-reads `gguf_header.bin` and scans the model
            // directory. On a healthy node that whole reading was performed and
            // thrown away, once per assembly, on the pipeline path — which is
            // the COLD-START path a first reply waits on.
            //
            // This is exactly equivalent, because the flag being false is the
            // first thing `delegation_target` tests.
            //
            // "Would this request run on our processor" — a node with no card
            // at all included, since 2026-09-02 (gotcha #442). It used to ask
            // only whether a card we HAVE was too small, so a processor-only
            // node holding every shard ran the model itself with GPU peers
            // idle beside it.
            let local_is_degraded = local_on_processor();
            // Decided BEFORE the gate runs, because it decides what the gate's
            // answer is FOR: a plan to take, or a fallback to hold. Same three
            // terms as before — only the priced search may make this call, so
            // with parallax routing off, or nothing else to compare against,
            // the gate is still the whole decision.
            let search_will_decide = local_is_degraded
                && self.shared_state.cfg().inference.parallax_routing
                && candidates.len() > 1;
            pipeline_may_beat_local = search_will_decide;
            let delegate_to = if local_is_degraded {
                delegation_target(
                    &candidates,
                    &DelegationInput {
                        local_node_id,
                        num_layers,
                        // Privacy decides the shape, and the shape decides how
                        // many layers the peer must have room for — the middle
                        // only, when the two ends stay here.
                        layers_to_assign: delegated_layer_span(num_layers, encrypted),
                        local_serves_on_cpu: true,
                        model_vram_mb: self
                            .pinned_delegation_footprint_mb()
                            .unwrap_or_else(|| pool.estimated_gpu_mb(model_id).unwrap_or(0)),
                        // OUR speed off the card, not the card's: this only
                        // runs when the model does not fit the card whole, so
                        // the request would get the processor here — with the
                        // card's share of a card/processor split.
                        local_cpu_tokens_per_sec: self
                            .local_speed_off_the_card(model_id, requester),
                        prompt_tokens,
                    },
                    purpose,
                )
            } else {
                None
            };
            if let Some(peer) = delegate_to {
                if encrypted {
                    // Tell the user what privacy is costing, when it is
                    // material — and do nothing else about it.
                    //
                    // Researched and decided 2026-09-05 (report: 73.8s with the
                    // boomerang against 12.4s without, on a ~10k-token prompt;
                    // the two layers kept here were 55.3s of the 73.8). The
                    // option of dropping the guarantee automatically past some
                    // ratio was rejected: a downgrade triggered by slowness is
                    // one a hostile peer can trigger BY BEING SLOW, and what it
                    // would win is the plaintext prompt — precisely the thing
                    // the boomerang exists to withhold. That is the failure
                    // RFC 7507 exists to prevent for TLS, where a transient
                    // network fault was enough to induce a permanent-feeling
                    // downgrade. Chrome's HTTPS-First warns before falling
                    // back; Apple's Private Relay tells you when a network has
                    // turned it off; the one system that does downgrade
                    // silently, Firefox's DoH fallback, is criticised for
                    // exactly that silence.
                    // Only when this plan is the one being TAKEN. The figure it
                    // reports is the cost of keeping the ends here rather than
                    // giving THIS peer the whole model, so announcing it beside
                    // a plan the search is about to price against several other
                    // routes would put a number on a route the user never gets.
                    // When the search decides, the figure for the route it
                    // chose is priced at the planner's exit instead
                    // (`report_privacy_cost_of_plan`, #165).
                    if !search_will_decide {
                        self.report_privacy_cost(
                            model_id,
                            peer,
                            &candidates,
                            local_node_id,
                            num_layers,
                            prompt_tokens,
                        );
                    }
                    // Boomerang. Skipping the local fast path is the whole
                    // change: the distributed assembly below already forces the
                    // first and last segments onto this node and already
                    // enables partial ranges when `encrypted`, so it can cut
                    // this peer's whole-model range down to the middle. The
                    // peer sees encrypted hidden states and nothing else.
                    //
                    // Privacy is not traded away for speed here, and it must
                    // never be: handing over the WHOLE model would let the peer
                    // read the prompt, which is the one thing this setting
                    // promises will not happen.
                    let local_cand = candidates
                        .iter()
                        .find(|c| c.node_id == *local_node_id)
                        .and_then(|l| boomerang_assignment(l, peer, num_layers));
                    if let Some(segments) = local_cand {
                        route_info!(purpose,
                            model = %model_id,
                            peer = %peer.node_id,
                            peer_latency_ms = peer.latency_ms,
                            middle = ?(1, num_layers - 1),
                            // The two numbers that decide whether this peer can
                            // hold what it is being given. The sibling
                            // whole-model line has always carried its memory
                            // figure and this one carried none, so the one log
                            // written to explain "why this peer" omitted the
                            // only field that would have shown the mismatch
                            // (gotcha #454).
                            peer_free_vram_mb = ?peer.gpu_vram_available_mb,
                            peer_max_hostable_layers = ?peer.max_hostable_layers,
                            search_will_decide,
                            "This model does not fit our GPU. Start and finish on this \
                             computer is on, so the first and last layers stay here and a \
                             nearby peer runs the middle — it never sees the prompt's text, \
                             but its hidden states are partly invertible back to it"
                        );
                        let assignment = PipelineAssignment {
                            request_id,
                            segments,
                            standbys: vec![],
                            tp_groups: vec![],
                            supports_speculative: true,
                        };
                        if !search_will_decide {
                            self.note_route_prediction(
                                request_id,
                                &assignment.segments,
                                &candidates,
                                local_node_id,
                                num_layers,
                                prompt_tokens,
                            );
                            return Ok(assignment);
                        }
                        // The search can build this same shape now, and prices
                        // it against every other. Held in case it declines to
                        // price anything at all.
                        hand_off = Some(assignment);
                    }
                } else {
                    route_info!(purpose,
                        model = %model_id,
                        peer = %peer.node_id,
                        peer_latency_ms = peer.latency_ms,
                        peer_free_vram_mb = ?peer.gpu_vram_available_mb,
                        peer_max_hostable_layers = ?peer.max_hostable_layers,
                        search_will_decide,
                        "This model does not fit our GPU, so a nearby peer runs the whole \
                         of it instead of falling back to our CPU"
                    );
                    let assignment = PipelineAssignment {
                        request_id,
                        segments: vec![PipelineSegment {
                            node_id: peer.node_id.clone(),
                            shard_id: peer.shard_id.clone(),
                            layer_range: (0, num_layers),
                            fresh_slice: false,
                        }],
                        // No standby. If this peer fails, the retry in
                        // `dispatch_single` re-routes — and this node still holds
                        // every layer, so the request can always come home.
                        //
                        // That retry is `segment_ran_out_of_machines`, added
                        // 2026-09-04. Until then this comment described an
                        // intention rather than a behaviour: the error a lost
                        // peer produces here is `SegmentFailoverExhausted`,
                        // which was on neither of the retry gate's two lists,
                        // so a delegated request whose peer disconnected simply
                        // failed with the local node idle beside it holding
                        // every layer (gotcha #456).
                        standbys: vec![],
                        tp_groups: vec![],
                        supports_speculative: true,
                    };
                    if !search_will_decide {
                        self.note_route_prediction(
                            request_id,
                            &assignment.segments,
                            &candidates,
                            local_node_id,
                            num_layers,
                            prompt_tokens,
                        );
                        return Ok(assignment);
                    }
                    hand_off = Some(assignment);
                }
            }
            // Whether or not a single peer could take the whole model, the
            // request would run on this node's processor — and a PIPELINE over
            // several peers' cards may be faster than either (gotcha #444; the
            // tester's case in #442: a 14B no one card holds, on a
            // processor-only node that had just finished acquiring it, where
            // the day before a three-segment pipeline across two GPU nodes
            // answered in seconds). The search below competes with the fast
            // path AND with the hand-off above. It can, now, because the local
            // candidate is priced at the processor's measured speed rather than
            // the card's — the honest input the reverted `cbbed678` lacked when
            // it priced local layers at a constant 10,000 and sent a request
            // abroad past a peer 5 ms away. The search still charges every
            // remote hop per token, so a short prompt with only distant cards on
            // offer stays here; a long prompt on a processor does not.
        }

        // Fast path: if the local node has full layer coverage (0..num_layers),
        // run entirely locally without involving remote peers.  This prevents
        // "Segment N failed with no standby" errors caused by remote peers that
        // hold overlapping shards being pulled into the pipeline unnecessarily.
        let local_cand = candidates.iter().find(|c| {
            c.node_id == *local_node_id
                && c.available_ranges
                    .iter()
                    .any(|r| r.0 == 0 && r.1 >= num_layers)
        });
        // Holding every shard is a fact about STORAGE. Whether the model fits
        // in memory right now is a different question, and this is the last
        // point at which the answer can still change the plan: past here the
        // node is committed to the whole model, and the loader's own refusal
        // (`admit_to_cpu`) has no re-plan behind it — it fails the spawn and
        // the caller surfaces a 503, with peers that had offered to serve the
        // model sitting unused (report #018). Measured on a 16 GB machine: a
        // 14B priced at 10374 MB against 9240 MB of live headroom, refused
        // outright. So a node that cannot hold every layer falls through to
        // the priced search below, which knows how to give it the layers it
        // CAN hold and route the rest — the same bound every peer has been
        // held to since gotcha #452, finally asked of the local node on the
        // path that skips the search.
        //
        // Kept separate from `local_cand` rather than filtered into it: the
        // decision below still needs to know this node holds the model in
        // order to explain itself, and a candidate silently withdrawn cannot
        // say why it went.
        // The loader's own verdict on an earlier attempt at THIS request, which
        // is what makes a re-plan re-decide rather than repeat itself.
        let local_memory_already_refused = self
            .shared_state
            .local_memory_refused_for_request(request_id);
        let local_runs_whole_model = local_cand
            .map(|c| {
                local_can_hold_every_layer(
                    &self.shared_state.model_process_pool,
                    model_id,
                    c,
                    num_layers,
                    local_memory_already_refused,
                )
            })
            .unwrap_or(false);
        if local_cand.is_some() && !local_runs_whole_model {
            route_info!(purpose,
                model = %model_id,
                num_layers,
                max_hostable_layers = ?local_cand.and_then(|c| c.max_hostable_layers),
                candidates = candidates.len(),
                "This node holds every shard but has not the memory to run them all at \
                 once — planning a route that gives it only what it can hold"
            );
        }
        if let Some(local_cand) =
            local_cand.filter(|_| !pipeline_may_beat_local && local_runs_whole_model)
        {
            // Why this node kept the request, in the same line that says it
            // did. Reaching here with peers in the list means the priced search
            // was not allowed to compete — this node is not on its processor,
            // or parallax routing is off, or nothing else was a candidate — and
            // that is the question a slow local answer provokes.
            let passed_over = cheapest_whole_model_peer(
                &candidates,
                local_node_id,
                num_layers,
                prompt_tokens,
                encrypted,
            );
            route_info!(purpose,
                model = %model_id,
                num_layers,
                candidates = candidates.len(),
                cheapest_peer = ?passed_over.as_ref().map(|p| p.candidate.node_id.to_string()),
                cheapest_peer_cost_ms = ?passed_over.as_ref().map(|p| p.cost_ms),
                cheapest_peer_unusable_because = ?passed_over.as_ref().and_then(|p| p.unusable_because),
                local_runs_on_processor = pipeline_may_beat_local,
                parallax_routing = self.shared_state.cfg().inference.parallax_routing,
                "Local node has full layer coverage — single local segment"
            );
            return Ok(self.local_only_assignment(
                request_id,
                local_node_id,
                local_cand,
                num_layers,
            ));
        }

        // Distributed layer assignment: prefer Parallax shortest-path DP when
        // enabled; fall back to greedy on any failure (disjoint ranges, no
        // valid source/sink, etc.) so routing never regresses below greedy.
        // A request a peer delegated to us is led here or not at all — the
        // greedy fallback must not hand layer 0 on (`RoutePlanOverride::lead_here`).
        let lead_here = self
            .shared_state
            .route_plan_override(request_id)
            .is_some_and(|o| o.lead_here);
        // Where this node holds every layer but its card holds only part of
        // them, the search may offer parts of ranges
        // (`shares_what_its_card_cannot_hold`), so the plan it finds is a
        // split this node takes part in — or no part here at all.
        let card_short_split = !whole_only
            && shares_what_its_card_cannot_hold(pipeline_may_beat_local, local_cand, num_layers);
        // A plan this node takes part in is a split from here on, so each
        // planner first holds this node to room that leaves its drafter room
        // to load (#275); with no route that way it plans as it always has.
        //
        // That holds where its card is short of the whole model too: the
        // search then plans parts of ranges, and a part here is a split from
        // here. Skipped there because this node CAN run every layer (its card
        // and processor together), the cut left the drafter no room, it went
        // to the processor beside the split's layers, and no tree could flow
        // (FUTURE_WORK #3 (j1): `drafter_on_card=false` on both explored
        // splits, 2026-11-13, this node's room 30 layers with none left for
        // it). Prior art: SpecExec (arXiv 2406.02532) and llama.cpp's
        // speculative server (`-ngld` before `-ngl`) give the drafter the card
        // first and move the target's layers.
        let beside_drafter =
            if !plans_room_for_the_drafter(local_runs_whole_model, card_short_split) {
                None
            } else {
                self.candidates_leaving_room_for_the_drafter(
                    model_id,
                    local_node_id,
                    request_id,
                    &candidates,
                    prompt_tokens,
                )
            };
        // The candidates the plan `route_with` returned was priced on where
        // the drafter's room decided it (`BesideTheDrafter::priced_on`), for
        // the completion line's prediction; `None` = as gathered.
        let chosen_priced_on: std::cell::RefCell<Option<Vec<NodeCandidate>>> =
            std::cell::RefCell::new(None);
        let raw_segments = if self.shared_state.cfg().inference.parallax_routing {
            // Encryption forces the first and last segments onto this node,
            // so an encrypted distributed pipeline is multi-segment by
            // construction — there is no single-delegation alternative to
            // lose. The per-token cost that keeps partial ranges off by
            // default therefore does not apply, and without them a peer
            // holding a SUPERSET of the middle (very commonly the whole
            // model) offers only one indivisible range, which can be neither
            // a middle segment nor a remote encrypted end. That produced a
            // hard "No node available" for a perfectly valid boomerang.
            //
            // And where this node holds every layer but its card holds only
            // part of them (`shares_what_its_card_cannot_hold`): the request
            // would run the rest on its processor, and a peer's card can take
            // that rest only as part of a range. Without it two computers
            // holding the whole model offered one indivisible range each, so
            // the choice was this node's card/processor run or the whole
            // hand-off — never the split between them that ran 34-37 tok/s on
            // code where the hand-off ran 17-18 (FUTURE_WORK #3 (j1)).
            let partial = (self.shared_state.cfg().inference.parallax_partial_ranges
                || encrypted
                || card_short_split)
                && !whole_only;
            // Route up to three times, relaxing one bound at a time, because
            // the two kinds of memory figure in the graph are not equally
            // trustworthy — see `parallax::CapacityBound`.
            //
            // 1. Everyone is held to their figure, peers with our safety
            //    margin on top of what they advertised.
            // 2. Peers are held to that figure with the margin SPENT — taken at
            //    their word. A self-report is stale by up to a health tick, and
            //    the margin is exactly what that staleness can justify
            //    reclaiming. It stops there: a peer is never handed more than
            //    it said it has, because a plan built past its own number is
            //    one we already know it will refuse (report #028).
            // 3. Our own bound is released too. Last resort: with no route even
            //    inside our own memory there is nothing to protect, and the
            //    loader's itemised refusal is a better answer to the user than
            //    "no route". Peers stay at face value — there is no remote
            //    loader here whose refusal would tell the user anything this
            //    node could not already have worked out.
            //
            // Step 2 is what stopped the relaxation throwing away OUR bound
            // along with the peers'. Ours is not a self-report: it was computed
            // by this same call, from live memory, by the estimator the loader
            // will use — so dropping it never rescued a request, it only moved
            // the refusal from here, where the plan can still change, to
            // `admit_to_cpu`, where it cannot (report #025).
            //
            // On the first rung, #275's cut is tried first: every node held to
            // what it offers, this one to the room that leaves its drafter
            // beside its layers. No route that way, and the rung runs exactly
            // as before. Never on a later rung: the cut moves layers onto
            // peers, and a rung that relaxes their bound is a gamble taken
            // because there is no other plan — tried at `PeersAtCeiling` on the
            // live swarm, a peer handed 34 layers where it offered fewer than
            // 20 refused, and the reply was lost.
            let route_with = |capacity: parallax::CapacityBound,
                              partial: bool,
                              visits: parallax::PeerVisits| {
                // Cleared at every try: only the try whose plan is returned
                // leaves what priced it.
                *chosen_priced_on.borrow_mut() = None;
                let route = |c: &[NodeCandidate]| {
                    parallax::route_shortest_path_as(
                        num_layers,
                        c,
                        local_node_id,
                        encrypted,
                        partial,
                        capacity,
                        prompt_tokens,
                        visits,
                    )
                };
                if let Some((cut, Ok(room_plan))) = beside_drafter
                    .as_deref()
                    .filter(|_| matches!(capacity, parallax::CapacityBound::Everyone))
                    .map(|cut| (cut, route(cut)))
                {
                    // Priced against the plan without the cut on the same
                    // rung, never taken because it routed (#463).
                    let chosen = the_plan_beside_the_drafter(
                        room_plan,
                        route(&candidates).ok(),
                        cut,
                        &candidates,
                        local_node_id,
                        num_layers,
                        prompt_tokens,
                    );
                    *chosen_priced_on.borrow_mut() = Some(chosen.priced_on(cut, &candidates));
                    match chosen {
                        BesideTheDrafter::Room {
                            segments: segs,
                            room_ms,
                            plain_ms,
                            plain_leaves_room,
                        } => {
                            route_info!(purpose,
                                model = %model_id,
                                rung = ?capacity,
                                room_plan_ms = ?room_ms,
                                plain_plan_ms = ?plain_ms,
                                plain_leaves_room = ?plain_leaves_room,
                                room_plan_runs_here =
                                    segs.iter().any(|s| &s.node_id == local_node_id),
                                "Planned with room left beside this node's layers for the model \
                                 that guesses ahead for them"
                            );
                            return Ok(segs);
                        }
                        BesideTheDrafter::Plain {
                            segments,
                            room_ms,
                            plain_ms,
                            leaves_room,
                        } => {
                            route_info!(purpose,
                                model = %model_id,
                                rung = ?capacity,
                                room_plan_ms = room_ms,
                                plain_plan_ms = plain_ms,
                                plain_leaves_room = leaves_room,
                                "DIAG: the plan leaving room beside this node's layers for the \
                                 model that guesses ahead for them costs more than the plan \
                                 without that room — running the plan without it (#463)"
                            );
                            return Ok(segments);
                        }
                    }
                }
                route(&candidates)
            };
            // The two rungs past what the peers offered, entered with the error
            // the rungs within their figures ended on (`face_value_err`).
            let past_figures = |partial: bool,
                                visits: parallax::PeerVisits,
                                face_value_err: SwarmError| {
                if !purpose.may_pass_the_offers() {
                    return Err(face_value_err);
                }
                match route_with(parallax::CapacityBound::PeersAtCeiling, partial, visits) {
                    Ok(segs) => {
                        // The rung report #025 needs, and the one that can
                        // produce a placement a peer's own figure has already
                        // refused (report #028) — though never past what that
                        // peer could ever hold. Both are true, which is why it
                        // is reached only here.
                        route_info!(purpose,
                            model = %model_id,
                            constrained_err = %face_value_err,
                            "DIAG: no route fits even what the peers themselves \
                             advertised — routing up to what each could ever hold; \
                             a peer may refuse and the request will re-plan"
                        );
                        Ok(segs)
                    }
                    Err(local_err) if local_memory_already_refused => {
                        // This rung exists so the LOADER decides and its refusal
                        // names the shortfall — and on this request it already
                        // has. Planning past our own bound again re-attempts the
                        // very load it just refused (#95's second half): the
                        // re-plan a recorded refusal was meant to redirect, not
                        // repeat. The router reports the ORIGINAL itemised
                        // refusal when this re-plan fails.
                        route_info!(purpose,
                            model = %model_id,
                            constrained_err = %face_value_err,
                            local_err = %local_err,
                            "DIAG: no route fits this node's own memory, and its \
                             loader already refused this request — not planning \
                             past that bound a second time"
                        );
                        Err(local_err)
                    }
                    Err(local_err) => {
                        let unbounded =
                            route_with(parallax::CapacityBound::LocalUnbounded, partial, visits);
                        if unbounded.is_ok() {
                            route_info!(purpose,
                                model = %model_id,
                                constrained_err = %face_value_err,
                                local_err = %local_err,
                                "DIAG: no route fits this node's own memory either \
                                 — planning as if nothing were bounded, so the \
                                 loader decides and its refusal can name the \
                                 shortfall"
                            );
                        }
                        unbounded
                    }
                }
            };
            // The rungs that hold every peer to its own figure; `Err` is the
            // last one's error, for [`past_figures`] to go on from.
            let within_figures = |partial: bool, visits: parallax::PeerVisits| match route_with(
                parallax::CapacityBound::Everyone,
                partial,
                visits,
            ) {
                Ok(segs) => Ok(segs),
                Err(margin_err) => {
                    let segs =
                        route_with(parallax::CapacityBound::PeersAtFaceValue, partial, visits)?;
                    route_info!(purpose,
                        model = %model_id,
                        constrained_err = %margin_err,
                        "DIAG: no route fits the peers' advertised memory with our \
                         margin on top — routing again with the margin spent, taking \
                         each peer at its word"
                    );
                    Ok(segs)
                }
            };
            let ladder = |partial: bool, visits: parallax::PeerVisits| {
                within_figures(partial, visits).or_else(|e| past_figures(partial, visits, e))
            };
            // Where no rung finds a chain, the search is widened before greedy
            // plans it (#614), each widening only where every narrower one
            // found nothing — so every plan the search made before stays
            // exactly as it is. Holdings spread over several machines often
            // meet nowhere a whole range ends: Qwen3.6-35B-A3B held as [0, 2)
            // here, [0, 14) on one peer and [13, 33) on the next had no chain,
            // so greedy cut it, past a peer's figure, and every request failed
            // after that peer's refusal; a 70B's greedy plan crossed 11
            // segments. In order, on the rungs that hold every peer to its own
            // figure first, then on the two past it:
            // 1. partial ranges, each capped peer in one range (partial ranges
            //    stay off by default, #180; A/B `SWARMLLM_PARTIAL_BEFORE_GREEDY=0`);
            // 2. a capped peer entered again while its ranges fit its figure
            //    together (`parallax::PeerVisits::AgainWhereItFits`; A/B
            //    `SWARMLLM_CAPPED_PEER_ONCE=1`) — after 1 on the same rungs,
            //    before any rung that may hand a peer more than it offered.
            // Greedy, as before, where none finds a chain.
            use parallax::PeerVisits::{AgainWhereItFits, OnceEach};
            let widen = !partial && !whole_only && partial_ranges_before_greedy();
            let wide = partial || widen;
            let again = parallax::revisits_allowed();
            let routed = match ladder(partial, OnceEach) {
                Err(narrow_err) if widen || again => {
                    let tries = [(widen, OnceEach), (again, AgainWhereItFits)];
                    let mut tries = tries.into_iter().filter(|(tried, _)| *tried);
                    // Within every figure first, each try's last error kept so
                    // the rungs past them go on from it, never search the
                    // within-figure rungs again.
                    let mut ended_on = Vec::new();
                    let within = tries.find_map(|(_, visits)| match within_figures(wide, visits) {
                        Ok(segs) => Some((segs, visits, true)),
                        Err(e) => {
                            ended_on.push((visits, e));
                            None
                        }
                    });
                    match within.or_else(|| {
                        ended_on.into_iter().find_map(|(visits, e)| {
                            past_figures(wide, visits, e)
                                .ok()
                                .map(|s| (s, visits, false))
                        })
                    }) {
                        Some((segs, visits, kept_to_figures)) => {
                            route_info!(purpose,
                                model = %model_id,
                                narrow_err = %narrow_err,
                                partial = wide,
                                visits = ?visits,
                                within_figures = kept_to_figures,
                                segments = segs.len(),
                                "DIAG: the first search found no chain — routed with a wider one \
                                 before greedy (#614)"
                            );
                            Ok(segs)
                        }
                        None => Err(narrow_err),
                    }
                }
                routed => routed,
            };
            // A chain over two peers or more is asked for once more with a peer
            // allowed a second run of layers, and that one taken where it leaves
            // a whole computer out and gives up no flow
            // (`parallax::leaves_a_computer_out`; A/B
            // `SWARMLLM_CAPPED_PEER_ONCE=1`).
            let routed = match routed {
                Ok(once) if again && parallax::peers_crossed(&once, local_node_id) > 1 => {
                    let price = |s: &[PipelineSegment]| {
                        parallax::chain_cost_ms(
                            s,
                            &candidates,
                            local_node_id,
                            num_layers,
                            prompt_tokens,
                        )
                    };
                    let once_priced_on = chosen_priced_on.borrow_mut().take();
                    match route_with(parallax::CapacityBound::Everyone, partial, AgainWhereItFits) {
                        Ok(fewer)
                            if parallax::leaves_a_computer_out(
                                &once,
                                &fewer,
                                local_node_id,
                                price(&once),
                                price(&fewer),
                            ) =>
                        {
                            route_info!(purpose,
                                model = %model_id,
                                once_ms = price(&once),
                                again_ms = price(&fewer),
                                once = ?once
                                    .iter()
                                    .map(|s| (s.node_id.to_string(), s.layer_range))
                                    .collect::<Vec<_>>(),
                                "DIAG: a peer takes a second run of layers — the chain needs a \
                                 computer fewer"
                            );
                            Ok(fewer)
                        }
                        _ => {
                            *chosen_priced_on.borrow_mut() = once_priced_on;
                            Ok(once)
                        }
                    }
                }
                routed => routed,
            };
            match routed {
                // Both arms log at `info`, deliberately. Nodes run at `info`, so
                // at `debug` which router actually chose a route was invisible in
                // every real log — and reading that absence as "parallax never
                // runs" produced a wrong diagnosis on 2026-08-03. This is once
                // per pipeline assembly, not per token, so it is affordable.
                Ok(segs) => {
                    route_info!(purpose,
                        model = %model_id,
                        segments = segs.len(),
                        "DIAG: parallax routing selected chain"
                    );
                    // What a whole-model choice passed over, priced alike
                    // (#3 (j4)): a lost split is then read off the plan.
                    if segs.len() == 1 {
                        if let Ok(split) = parallax::cheapest_split(
                            num_layers,
                            beside_drafter.as_deref().unwrap_or(candidates.as_slice()),
                            local_node_id,
                            encrypted,
                            partial,
                            parallax::CapacityBound::Everyone,
                            prompt_tokens,
                        ) {
                            let price = |s: &[PipelineSegment]| {
                                parallax::chain_cost_ms(
                                    s,
                                    &candidates,
                                    local_node_id,
                                    num_layers,
                                    prompt_tokens,
                                )
                            };
                            route_info!(purpose,
                                model = %model_id,
                                chosen_ms = price(&segs),
                                split_ms = price(&split),
                                split = ?split
                                    .iter()
                                    .map(|s| (s.node_id.to_string(), s.layer_range))
                                    .collect::<Vec<_>>(),
                                "DIAG: the cheapest split this plan passed over — one \
                                 computer runs the whole model"
                            );
                        }
                    }
                    // The search ran against a local node that holds every
                    // layer and would run the model on its processor. Its
                    // answer displaces the fast path only on a chain that is
                    // genuinely remote, priced from real figures, and priced
                    // CHEAPER than staying here — or when staying here is not
                    // a route this node's memory can offer at all. Both costs
                    // go in the log beside the decision they produced.
                    if let (true, Some(local_cand)) = (pipeline_may_beat_local, local_cand) {
                        let local_ms = parallax::vertex_cost(
                            local_cand,
                            (0, num_layers),
                            local_node_id,
                            num_layers,
                            prompt_tokens,
                        )
                        .total();
                        let chain_ms = parallax::chain_cost_ms(
                            &segs,
                            &candidates,
                            local_node_id,
                            num_layers,
                            prompt_tokens,
                        );
                        let prices = RoutePrices {
                            local_ms,
                            chain_ms,
                            local_route_is_available: local_runs_whole_model,
                        };
                        let verdict = pipeline_may_replace_processor_route(
                            &segs,
                            &candidates,
                            local_node_id,
                            prices,
                        );
                        let reason = verdict.reason();
                        if verdict.takes_the_pipeline() {
                            route_info!(purpose,
                                model = %model_id,
                                segments = segs.len(),
                                local_processor_cost_ms = local_ms,
                                pipeline_cost_ms = chain_ms,
                                local_route_available = prices.local_route_is_available,
                                prompt_tokens = ?prompt_tokens,
                                "This node holds the whole model but would run it on its \
                                 processor; {reason}"
                            );
                        } else {
                            // Name the option a reader will ask about. The
                            // candidate list already carries a cost per
                            // node, so without this the log shows a peer
                            // priced 55x cheaper and a decision that never
                            // mentions it.
                            let passed_over = cheapest_whole_model_peer(
                                &candidates,
                                local_node_id,
                                num_layers,
                                prompt_tokens,
                                encrypted,
                            );
                            // The search declined to price anything — it had no
                            // baseline for this node — so it has not overruled
                            // the hand-off gate, and the peer the gate accepted
                            // is still the best answer anyone has. Taking the
                            // processor here would strand a node whose own
                            // speed is merely not yet measured.
                            //
                            // A verdict of `StayHere` deliberately does NOT
                            // reach this: there the search DID compare the two
                            // and this node won, and re-running the gate over
                            // its answer is the second decision-maker all over
                            // again.
                            // The search declined to price this NODE, but the
                            // chain it built and the gate's hand-off are both
                            // priced by the same cost model and are directly
                            // comparable to each other — neither needs a local
                            // baseline. Taking the hand-off unconditionally
                            // discarded a chain already known to be cheaper,
                            // which is #447's shape (the gate deciding where
                            // nothing checks it) surviving in the one branch
                            // that fix left it.
                            //
                            // Reachability, corrected: this is NOT a fresh-boot
                            // window. `measured_gbps` measures on its first
                            // call rather than on a health tick, and a card's
                            // figure is a table lookup, so the local candidate
                            // is priced from the first request. The verdict
                            // needs `est_tokens_per_sec == 0.0`, which means the
                            // bandwidth measurement itself FAILED — a machine
                            // too short of memory to allocate its buffer.
                            // Rare, and exactly the population that most needs
                            // the work handed to a peer.
                            let hand_off_ms = hand_off.as_ref().map(|a| {
                                parallax::chain_cost_ms(
                                    &a.segments,
                                    &candidates,
                                    local_node_id,
                                    num_layers,
                                    prompt_tokens,
                                )
                            });
                            if let Some(assignment) = hand_off.filter(|_| {
                                verdict.leaves_room_for_a_hand_off()
                                    // Unknown never excludes: with nothing to
                                    // compare, the gate's plan stands as before.
                                    && hand_off_ms.is_none_or(|h| h < chain_ms)
                            }) {
                                route_info!(purpose,
                                    model = %model_id,
                                    local_processor_cost_ms = local_ms,
                                    pipeline_cost_ms = chain_ms,
                                    hand_off_cost_ms = ?hand_off_ms,
                                    prompt_tokens = ?prompt_tokens,
                                    "This node holds the whole model and would run it on \
                                     its processor: {reason} — handing it to the peer the \
                                     gate accepted, which prices cheaper than the chain"
                                );
                                // `hand_off_ms` is this same figure, already
                                // computed to make the comparison above.
                                self.note_route_prediction(
                                    request_id,
                                    &assignment.segments,
                                    &candidates,
                                    local_node_id,
                                    num_layers,
                                    prompt_tokens,
                                );
                                return Ok(assignment);
                            }
                            route_info!(purpose,
                                model = %model_id,
                                local_processor_cost_ms = local_ms,
                                pipeline_cost_ms = chain_ms,
                                cheapest_peer = ?passed_over.as_ref().map(|p| p.candidate.node_id.to_string()),
                                cheapest_peer_cost_ms = ?passed_over.as_ref().map(|p| p.cost_ms),
                                cheapest_peer_unusable_because = ?passed_over.as_ref().and_then(|p| p.unusable_because),
                                prompt_tokens = ?prompt_tokens,
                                "This node holds the whole model and runs it on its \
                                 processor: {reason}"
                            );
                            return Ok(self.local_only_assignment(
                                request_id,
                                local_node_id,
                                local_cand,
                                num_layers,
                            ));
                        }
                    }
                    segs
                }
                Err(e) => {
                    // A local node holding every layer needs no fallback route:
                    // greedy has no cost to compare against the processor, so
                    // the fast path it would have taken is the answer — unless
                    // the hand-off gate found a peer, in which case the search
                    // failing to route is precisely the case that plan was held
                    // for. Nothing has been priced against it.
                    if let (true, Some(local_cand)) = (pipeline_may_beat_local, local_cand) {
                        let passed_over = cheapest_whole_model_peer(
                            &candidates,
                            local_node_id,
                            num_layers,
                            prompt_tokens,
                            encrypted,
                        );
                        if let Some(assignment) = hand_off {
                            route_info!(purpose,
                                model = %model_id,
                                err = %e,
                                "DIAG: parallax routing unavailable — handing the model to \
                                 the peer the gate accepted rather than running it on this \
                                 node's processor"
                            );
                            self.note_route_prediction(
                                request_id,
                                &assignment.segments,
                                &candidates,
                                local_node_id,
                                num_layers,
                                prompt_tokens,
                            );
                            return Ok(assignment);
                        }
                        // The whole model here is the one route this request's
                        // loader has already refused — `local_can_hold_every_layer`
                        // answers false after a refusal by construction. Handing
                        // it back is the retry-on-overload the recorded refusal
                        // exists to prevent; failing the re-plan lets the router
                        // report the ORIGINAL itemised shortfall instead.
                        if local_memory_already_refused {
                            route_info!(purpose,
                                model = %model_id,
                                err = %e,
                                "DIAG: parallax routing unavailable, and this node's loader \
                                 already refused this request — not planning the whole model \
                                 here a second time"
                            );
                            return Err(e);
                        }
                        if !local_runs_whole_model && !purpose.may_pass_the_offers() {
                            return Err(e);
                        }
                        route_info!(purpose,
                            model = %model_id,
                            err = %e,
                            cheapest_peer = ?passed_over.as_ref().map(|p| p.candidate.node_id.to_string()),
                            cheapest_peer_cost_ms = ?passed_over.as_ref().map(|p| p.cost_ms),
                            cheapest_peer_unusable_because = ?passed_over.as_ref().and_then(|p| p.unusable_because),
                            "DIAG: parallax routing unavailable — this node holds the whole \
                             model, so it runs here"
                        );
                        return Ok(self.local_only_assignment(
                            request_id,
                            local_node_id,
                            local_cand,
                            num_layers,
                        ));
                    }
                    route_info!(purpose,
                        model = %model_id,
                        err = %e,
                        "DIAG: parallax routing unavailable — falling back to greedy"
                    );
                    self.greedy_assign_beside(
                        beside_drafter.as_deref(),
                        num_layers,
                        &candidates,
                        prompt_tokens,
                        encrypted,
                        lead_here,
                        purpose,
                    )
                    .map_err(|e| {
                        self.beside_paused_holders(
                            e,
                            &manifest,
                            local_node_id,
                            keep,
                            &candidates,
                            num_layers,
                        )
                    })?
                }
            }
        } else {
            self.greedy_assign_beside(
                beside_drafter.as_deref(),
                num_layers,
                &candidates,
                prompt_tokens,
                encrypted,
                lead_here,
                purpose,
            )
            .map_err(|e| {
                self.beside_paused_holders(
                    e,
                    &manifest,
                    local_node_id,
                    keep,
                    &candidates,
                    num_layers,
                )
            })?
        };

        // Merge contiguous segments on the same node into a single segment.
        // This avoids sending multiple LayerForward messages to the same node
        // when it handles its full layer range in one forward pass.
        let mut segments = Self::merge_contiguous(raw_segments);

        // Whichever rung produced it, a plan that hands some computer more
        // layers than it offered is the swarm planning past its own memory. If
        // that plan is refused, the router must say there is no room for this
        // model — not that a holder has gone (#218). A preview plans nothing
        // for anyone and records nothing.
        if purpose.explains_a_real_request()
            && plan_exceeds_offered_memory(&segments, &candidates, local_node_id)
        {
            let (layers, mut holders) = rooms_offered(&candidates, local_node_id);
            // Beside them, the holders paused for heat or an update, which may
            // be back before the caller gives up (#483 (b)).
            holders.extend(self.holders_paused_for_a_moment(&manifest, local_node_id, keep));
            self.shared_state.note_planned_past_offered_memory(
                request_id,
                crate::daemon::state::OfferedMemory {
                    layers,
                    num_layers,
                    holders,
                },
            );
        }
        // What privacy is costing the plan actually taken — the figure the
        // search's own choice carries, which the gate-side notice never saw
        // (#165).
        if encrypted {
            self.report_privacy_cost_of_plan(
                purpose,
                model_id,
                &segments,
                &candidates,
                local_node_id,
                num_layers,
                prompt_tokens,
            );
        }

        // Re-point each segment's `shard_id` at the first shard its layer range
        // actually covers. Candidates carry only their FIRST shard id, so a
        // segment serving a later part of a range would otherwise be labelled
        // with shard 0 — which it may not even hold. Applied here, after both
        // the parallax and greedy paths have converged, so neither can skip it.
        // Consumers needing the full span still go through
        // `ModelRegistry::shards_spanned_by_segment`.
        for seg in &mut segments {
            if let Some(first) = self
                .shared_state
                .model_registry
                .shards_overlapping_layers(&seg.shard_id.model_id, seg.layer_range)
                .into_iter()
                .min_by_key(|s| s.index)
            {
                seg.shard_id = first;
            }
        }

        // What the cost model expects this route to cost, recorded on the
        // request's trace so the completion line can print it beside what it
        // actually cost.
        //
        // **The routing model has never been checked against an outcome.** It is
        // a stack of estimates — `ASSUMED_FORWARD_PASSES`, `UNKNOWN_COMPUTE_MS`,
        // the prefill speedups — and the field A/B for #447(iii) measured a
        // topology it said should be ~5x apart running at a dead heat, with no
        // way to tell which term was wrong. One number per request, over real
        // traffic, is what makes that answerable.
        //
        // Priced for whatever chain was chosen, including a greedy one: the
        // question is whether the model describes what happens, not whether the
        // model chose it. A no-op when the request has no live trace, which is
        // how the dashboard's route preview is excluded — it assembles a route
        // for a request that will never run. A plan the drafter's room
        // decided is priced as it was decided (`chosen_priced_on`).
        let priced_on = chosen_priced_on.into_inner();
        self.note_route_prediction(
            request_id,
            &segments,
            priced_on.as_deref().unwrap_or(&candidates),
            local_node_id,
            num_layers,
            prompt_tokens,
        );

        // Identify standby nodes for each segment
        let standbys =
            self.find_standbys(&segments, &candidates, prompt_tokens, num_layers, encrypted);

        // Detect tensor-parallel opportunities: LAN peers sharing the same layer range.
        // Opt-in only (`inference.tensor_parallel`, default false) — per-layer
        // AllReduce over Ethernet costs more than the compute it splits for
        // anything but a large model on a very fast LAN.
        // Skip TP when encrypted pipeline is active — no remote node should process
        // tensor data in encrypted mode (defeats the purpose of local-only embedding/sampling).
        // Nor for a model that keeps a state beside its attention caches: its
        // layers are not cut (`SplitModel::pre_split_for_tp`).
        let cut_in_width = self.shared_state.cfg().inference.tensor_parallel
            && !self.shared_state.gguf_meta_for(model_id).is_some_and(|m| {
                crate::inference::split::ModelArch::from_gguf_arch(&m.architecture)
                    .keeps_state_beside_its_caches()
            });
        let tp_groups = if encrypted || whole_only || !cut_in_width {
            vec![]
        } else {
            self.detect_tp_groups(&segments, &candidates)
        };

        let uncovered = segments_without_standby(&segments, &standbys);
        route_info!(purpose,
            request_id = %request_id,
            model = %model_id,
            candidates_count = candidates.len(),
            segments = segments.len(),
            standbys = standbys.len(),
            // Which segments a failure would be FATAL for. The bare standby
            // count says nothing about that — see `segments_without_standby`.
            segments_without_standby = ?uncovered,
            tp_groups = tp_groups.len(),
            elapsed_ms = start.elapsed().as_millis() as u64,
            "DIAG: assemble_pipeline_for completed"
        );

        Ok(PipelineAssignment {
            request_id,
            segments,
            standbys,
            tp_groups,
            // All current nodes advertise speculative verify-batch support. Will
            // flip to a per-peer capability check once we gate on version.
            supports_speculative: true,
        })
    }

    /// Book what `assignment` is about to ask of each peer's graphics memory,
    /// so a request scheduled moments later can see it.
    ///
    /// Called by the ROUTER, on the path a request actually executes — not from
    /// `assemble_pipeline_for`, which the dashboard also calls to preview a
    /// route. A preview that booked memory would never release it, because
    /// nothing ever calls `release_request_state` for a request that does not
    /// exist.
    ///
    /// The charge is what the search weighed, so the reservation and the bound
    /// cannot describe different quantities: a cold peer pays the weights its
    /// range loads — its ends' tables included, by the header where this node
    /// holds it (`process_pool::bytes_added_by`, field report #039), else
    /// [`max_hostable_layers`]' average — plus this prompt's KV, a warm one
    /// the KV alone. Segments on this node are skipped — our own loader tracks
    /// that.
    pub fn record_peer_commitments(
        &self,
        assignment: &PipelineAssignment,
        local_node_id: &NodeId,
        prompt_tokens: Option<u32>,
    ) {
        let Some(first) = assignment.segments.first() else {
            return;
        };
        let model_id = &first.shard_id.model_id;
        let Some(manifest) = self.shared_state.model_registry.get_manifest(model_id) else {
            return;
        };
        let meta = self.shared_state.gguf_meta_for(model_id);
        let off_card = meta
            .as_ref()
            .map_or(KeptOffTheCard::default(), |m| m.kept_off_the_card());
        // What each range really loads, its ends' tables included — what the
        // search weighed it as (`RangeWeights`, field report #039).
        let model_weights = meta
            .as_ref()
            .and_then(|m| crate::inference::process_pool::ModelWeights::for_planning(m));
        let mut charges: Vec<(NodeId, u64)> = Vec::new();
        for seg in &assignment.segments {
            if seg.node_id == *local_node_id {
                continue;
            }
            let layers = u64::from(seg.layer_range.1.saturating_sub(seg.layer_range.0));
            if layers == 0 {
                continue;
            }
            let kv_device = self
                .shared_state
                .peer_registry
                .get(&seg.node_id)
                .map_or(KvDevice::PROCESSOR, |p| {
                    KvDevice::advertised(p.capability.as_ref())
                });
            let kv_per_layer = match (prompt_tokens, meta.as_ref()) {
                (Some(tokens), Some(m)) => prompt_kv_bytes_per_layer(m, kv_device, tokens),
                _ => 0,
            };
            let warm = self.shared_state.peer_model_is_warm(
                &seg.node_id,
                model_id,
                std::time::Duration::from_secs(PEER_MODEL_WARM_TTL_SECS),
            );
            let weights = if warm {
                0
            } else {
                model_weights.as_ref().map_or_else(
                    || {
                        layers.saturating_mul(weight_bytes_per_layer(
                            &manifest,
                            off_card,
                            kv_device.on_card,
                        ))
                    },
                    |w| {
                        crate::inference::process_pool::bytes_added_by(
                            seg.layer_range,
                            &[],
                            w,
                            manifest.num_layers,
                            kv_device.on_card,
                        )
                    },
                )
            };
            let mb = layers.saturating_mul(kv_per_layer).saturating_add(weights) / 1_048_576;
            if mb > 0 {
                // Several segments can land on one peer; charge each.
                if let Some(entry) = charges.iter_mut().find(|(n, _)| *n == seg.node_id) {
                    entry.1 = entry.1.saturating_add(mb);
                } else {
                    charges.push((seg.node_id.clone(), mb));
                }
            }
        }
        self.shared_state
            .record_peer_vram_commitments(assignment.request_id, charges);
    }

    /// Gather all candidate nodes for the given model's shards.
    ///
    /// Groups shards by node and computes combined layer ranges using actual GGUF
    /// tensor metadata when available, falling back to manifest layer_range otherwise.
    /// `request_id` is used only to honour the per-request holder blacklist —
    /// holders that already told us, during THIS request, that they do not have
    /// the data they advertise. Without it, retracting a stale claim is futile:
    /// the DHT still lists the holder, so the retry re-learns it and picks the
    /// same dead peer (observed live 2026-07-26).
    /// Has this peer told us it cannot run inference work at the moment?
    ///
    /// Reads `NodeCapability::can_serve_inference`, which a node sets false
    /// when its graphics stack has died or its message dispatcher has stopped
    /// consuming — two outages that leave it answering its own health checks
    /// normally, so nothing else here can detect them.
    ///
    /// **A peer we know nothing about can serve.** No capability gossiped yet,
    /// or a peer on a build predating the field, both answer `true`: the field
    /// defaults to `true` on the wire for the reason
    /// `PeerResidency::WarmAmountUnknown` exists — treating silence as a
    /// refusal would route around every peer that has not upgraded.
    fn peer_can_serve_inference(&self, node_id: &NodeId) -> bool {
        self.shared_state
            .peer_registry
            .get(node_id)
            .and_then(|p| p.capability.as_ref().map(|c| c.can_serve_inference))
            .unwrap_or(true)
    }

    /// The peer's own key for why it cannot serve
    /// (`NodeCapability::inference_held_because`: `cooling`, `updating`, …),
    /// bounded and with control characters blanked — it is the peer's text.
    fn why_a_peer_cannot_serve(&self, node_id: &NodeId) -> String {
        let said = self
            .shared_state
            .peer_registry
            .get(node_id)
            .and_then(|p| p.capability.as_ref()?.inference_held_because.clone());
        match said {
            Some(key) => key
                .chars()
                .take(32)
                .map(|c| if c.is_control() { ' ' } else { c })
                .collect(),
            None => "cannot serve".into(),
        }
    }

    /// A planner's error weighed beside the holders paused for a moment
    /// ([`short_of_memory_beside_paused`]); asks for them only when the error
    /// is a shortfall.
    fn beside_paused_holders(
        &self,
        error: SwarmError,
        manifest: &ModelManifest,
        local_node_id: &NodeId,
        keep: crate::types::KeepAsked,
        candidates: &[NodeCandidate],
        num_layers: u32,
    ) -> SwarmError {
        if !matches!(error, SwarmError::SwarmShortOfMemory { .. }) {
            return error;
        }
        let paused = self.holders_paused_for_a_moment(manifest, local_node_id, keep);
        short_of_memory_beside_paused(error, candidates, num_layers, local_node_id, &paused)
    }

    /// The holders of `manifest` [`Self::gather_candidates`] passed over only
    /// because they paused for heat or an update (`error::HolderPause`), as
    /// rooms of 0 beside what they hold — so a verdict of "not enough memory"
    /// can weigh the room that comes back in minutes (#483 (b): the 16 GB
    /// laptop holding a 70B was cooling, and the caller was told retrying
    /// would not help). The same holders, scope and reachability the gather
    /// asks; a peer paused for any other reason, or serving, is not one.
    fn holders_paused_for_a_moment(
        &self,
        manifest: &ModelManifest,
        local_node_id: &NodeId,
        keep: crate::types::KeepAsked,
    ) -> Vec<crate::error::HolderRoom> {
        let allowed_set = crate::pool::scope::request_scope(&self.shared_state, &manifest.id, keep);
        let mut order: Vec<NodeId> = Vec::new();
        let mut held: HashMap<NodeId, (crate::error::HolderPause, Vec<(u32, u32)>)> =
            HashMap::new();
        for shard in &manifest.shards {
            let shard_id = ShardId {
                model_id: manifest.id.clone(),
                index: shard.index,
            };
            for node_id in self.shared_state.model_registry.shard_holders(&shard_id) {
                if &node_id == local_node_id
                    || allowed_set.as_ref().is_some_and(|a| !a.contains(&node_id))
                    || (!self.shared_state.connected_node_ids.contains(&node_id)
                        && !self.shared_state.peer_reachable_via_relay(&node_id))
                {
                    continue;
                }
                let pause = self.shared_state.peer_registry.get(&node_id).and_then(|p| {
                    p.capability
                        .as_ref()
                        .filter(|c| !c.can_serve_inference)
                        .and_then(|c| {
                            crate::error::HolderPause::of(c.inference_held_because.as_deref())
                        })
                });
                let Some(pause) = pause else {
                    continue;
                };
                if !held.contains_key(&node_id) {
                    order.push(node_id.clone());
                }
                held.entry(node_id)
                    .or_insert_with(|| (pause, Vec::new()))
                    .1
                    .push(shard.layer_range);
            }
        }
        order
            .into_iter()
            .map(|node| {
                let (pause, ranges) = &held[&node];
                crate::error::HolderRoom {
                    holder: node.to_string(),
                    holds: layers_in(ranges),
                    room: Some(0),
                    room_held_by_other_models: false,
                    paused: Some(*pause),
                }
            })
            .collect()
    }

    /// `node_id`'s capability as THIS node knows it (#484), with each model
    /// whose `gives_way` this node's own use read past
    /// (`SharedState::own_use_of_peer_worker`): a worker it uses now, or
    /// stopped using inside the peer's reclaim floor, gives no way whatever the
    /// capability says; one idle past the floor since this node's own use,
    /// which the capability predates, gives back what its header weighs
    /// ([`gives_way_by_its_header`]) where the peer has not said. The ONE copy
    /// a candidate's room is read from (`gather_candidates`).
    fn capability_as_this_node_knows_it(
        &self,
        node_id: &NodeId,
    ) -> Option<(
        swarmllm_types::NodeCapability,
        Vec<(String, crate::daemon::state::peer_worker_use::OwnUse)>,
    )> {
        use crate::daemon::state::peer_worker_use::OwnUse;
        // Cloned out first: no registry guard is held while a header is read.
        let mut cap = self
            .shared_state
            .peer_registry
            .get(node_id)?
            .capability
            .clone()?;
        let mut read_past = Vec::new();
        for resident in &mut cap.resident_layers {
            if resident.layers == 0 {
                continue;
            }
            let model = ModelId(resident.model_id.clone());
            let verdict = self.shared_state.own_use_of_peer_worker(node_id, &model);
            match verdict {
                OwnUse::PeerWord => continue,
                OwnUse::Held => {
                    if resident.gives_way.take().is_none() {
                        continue;
                    }
                }
                OwnUse::GivesWay => {
                    if resident.gives_way.is_some() {
                        continue;
                    }
                    let Some(manifest) = self.shared_state.model_registry.get_manifest(&model)
                    else {
                        continue;
                    };
                    let off_card = self
                        .shared_state
                        .gguf_meta_for(&model)
                        .map_or(KeptOffTheCard::default(), |m| m.kept_off_the_card());
                    let Some(given) = gives_way_by_its_header(&manifest, off_card, resident) else {
                        continue;
                    };
                    resident.gives_way = Some(given);
                }
            }
            read_past.push((resident.model_id.clone(), verdict));
        }
        Some((cap, read_past))
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_candidates(
        &self,
        manifest: &ModelManifest,
        local_node_id: &NodeId,
        request_id: uuid::Uuid,
        prompt: cached_prefix::PromptPlan,
        purpose: Purpose,
        // Would a request for this model run on the local node's PROCESSOR?
        // Consulted only if the local node holds any of the model, hence a
        // closure: the answer prices the model against the graphics budget,
        // which reads its header off disk for a model with no worker resident.
        local_runs_on_processor: &dyn Fn() -> bool,
        // The caller's instruction to keep the request here (#251 (2b)).
        keep: crate::types::KeepAsked,
    ) -> Vec<NodeCandidate> {
        let prompt_tokens = prompt.tokens;
        // Bounded by the memory cap of whoever asked — the owner's, or the
        // swarm's for a split a peer delegated here — as the spawn will weigh
        // this request (#266), and its card read as their spawn reclaims it
        // (#483 (a)).
        let requester = crate::inference::pipeline::requester_for_override(
            self.shared_state.route_plan_override(request_id).as_ref(),
        );
        // Which computers this request may reach (None = any): this node
        // alone for a model kept on this computer or a request kept here
        // (#251), else private mode's set with any cross-pool extras the owner
        // opted into (R134.7).
        let allowed_set = crate::pool::scope::request_scope(&self.shared_state, &manifest.id, keep);
        // Read once for the plan, so every candidate is priced for one length.
        let reply_tokens_expected = self
            .shared_state
            .metrics
            .reply_lengths
            .expected(&manifest.id.0);
        // And for the yield of a split's round, where this request may guess
        // ahead (FUTURE_WORK #3 (d)) — from the drafter's prior until the
        // model's own splits are trusted (#3 (j)), per tail of the split: here
        // or on another computer, which decides whether its guesses can flow
        // (#3 (j5)) — and per kind of reply the request is likely to get
        // (#469): a prose reply is priced by prose splits, not a blend that
        // code replies pulled up.
        let split_yield = |tail: crate::daemon::state::split_rounds::SplitTail| {
            let prior = prompt.yield_prior.of(tail);
            let split_yield = if prompt.may_guess_ahead {
                self.shared_state.metrics.split_rounds.tokens_per_round(
                    &manifest.id.0,
                    tail,
                    prompt.reply_kind,
                    prior,
                )
            } else {
                None
            };
            if let Some(y) = split_yield
                .filter(|y| y.from == crate::daemon::state::split_rounds::YieldFrom::KindAndModel)
            {
                route_info!(purpose,
                    model = %manifest.id,
                    tail = ?tail,
                    reply_kind = ?prompt.reply_kind,
                    split_tokens_per_round = y.tokens_per_round,
                    split_yield_from = ?y.from,
                    "DIAG: a split of this model is priced from the few splits of this kind of \
                     reply beside one reply of what the kind is believed to yield \
                     (split_rounds::ReplyKind)"
                );
            } else if let Some(y) = split_yield
                .filter(|y| y.from == crate::daemon::state::split_rounds::YieldFrom::OtherKind)
            {
                route_info!(purpose,
                    model = %manifest.id,
                    tail = ?tail,
                    reply_kind = ?prompt.reply_kind,
                    split_tokens_per_round = y.tokens_per_round,
                    split_yield_from = ?y.from,
                    "DIAG: no split of this kind of reply has run here — priced from the other \
                     kind's splits (split_rounds::CODE_OVER_PROSE)"
                );
            } else if let Some(y) = split_yield.filter(|y| !y.from.measured()) {
                if prior == crate::daemon::state::split_rounds::YieldPrior::Explore {
                    route_info!(purpose,
                        model = %manifest.id,
                        tail = ?tail,
                        split_tokens_per_round = y.tokens_per_round,
                        split_yield_from = ?y.from,
                        "DIAG: a split of this model is priced OPTIMISTICALLY for this request, so \
                         a split that would win at a better yield runs and is measured \
                         (split_rounds::prior_for_request)"
                    );
                } else {
                    route_info!(purpose,
                        model = %manifest.id,
                        tail = ?tail,
                        split_tokens_per_round = y.tokens_per_round,
                        split_yield_from = ?y.from,
                        "DIAG: a split of this model is priced from the drafter's prior — too few \
                         of its splits have run here to price it alone"
                    );
                }
            }
            split_yield.map(|y| y.tokens_per_round)
        };
        let split_tokens_per_round =
            split_yield(crate::daemon::state::split_rounds::SplitTail::Here);
        let split_tokens_per_round_far_tail =
            split_yield(crate::daemon::state::split_rounds::SplitTail::Far);
        // And for a split driven from here whose first layers run on another
        // computer (#573), per tail: its own splits, from the same prior,
        // never explored.
        let far_head_yield = |tail: crate::daemon::state::split_rounds::SplitTail| {
            prompt
                .may_guess_ahead
                .then(|| {
                    self.shared_state
                        .metrics
                        .split_rounds
                        .far_head_tokens_per_round(
                            &manifest.id.0,
                            tail,
                            prompt.reply_kind,
                            prompt.yield_prior.far_head,
                        )
                })
                .flatten()
                .map(|y| y.tokens_per_round)
        };
        let split_tokens_per_round_far_head =
            far_head_yield(crate::daemon::state::split_rounds::SplitTail::Here);
        let split_tokens_per_round_far_head_far_tail =
            far_head_yield(crate::daemon::state::split_rounds::SplitTail::Far);
        // And the same four guessed without the drafter this model has
        // (gotcha #1323): what a plain plan leaving it no room is priced at —
        // measured, or now and then explored while the arm is untried — only
        // for a model the planner leaves a drafter room for (the arm's own
        // question, `engine_drafter_room_for`) whose drafter guesses only in a
        // flow (`plain_plan_is_tried`).
        let drafter_room = engine_drafter_room_for(&self.shared_state, &manifest.id).is_some();
        let drafter_use =
            crate::inference::pipeline::DrafterUse::for_target(&self.shared_state, &manifest.id);
        let without_prior = without_the_drafter_prior(
            purpose,
            prompt.may_guess_ahead && drafter_room && !prompt.explores_nothing,
            drafter_use,
            || {
                self.shared_state
                    .metrics
                    .split_rounds
                    .without_the_drafter_prior_for_request(&manifest.id.0, request_id)
            },
        );
        if without_prior == crate::daemon::state::split_rounds::YieldPrior::Explore {
            route_info!(purpose,
                model = %manifest.id,
                "DIAG: a plain plan leaving this model's drafter no room is priced OPTIMISTICALLY \
                 for this request, so a plan its other guessers would win is run and measured \
                 (split_rounds::without_the_drafter_prior_for_request)"
            );
        }
        let without_the_drafter = |head, tail| {
            prompt
                .may_guess_ahead
                .then(|| {
                    self.shared_state
                        .metrics
                        .split_rounds
                        .without_the_drafter_tokens_per_round(
                            &manifest.id.0,
                            head,
                            tail,
                            prompt.reply_kind,
                            without_prior,
                        )
                })
                .flatten()
                .map(|y| y.tokens_per_round)
        };
        let yields_without_the_drafter = {
            use crate::daemon::state::split_rounds::{SplitHead, SplitTail};
            YieldsWithoutTheDrafter {
                here_tail: without_the_drafter(SplitHead::Here, SplitTail::Here),
                far_tail: without_the_drafter(SplitHead::Here, SplitTail::Far),
                far_head: without_the_drafter(SplitHead::Far, SplitTail::Here),
                far_head_far_tail: without_the_drafter(SplitHead::Far, SplitTail::Far),
            }
        };
        // Whether those yields are a flow's (`NodeCandidate::guesses_only_in_a_flow`).
        let guesses_only_in_a_flow = yields_are_a_flows(drafter_use, drafter_room);
        // And for a chain its head leads (#492): measured only, timed on this
        // node's clock — no prior, no exploration. For any request a head may
        // lead (`PromptPlan::head_may_lead`), not only one THIS node could
        // guess for: the head guesses with its own drafter, and an asker
        // holding nothing of the model has none (`engine_drafter::chosen`).
        let split_tokens_per_round_led = prompt
            .head_may_lead
            .then(|| {
                self.shared_state
                    .metrics
                    .split_rounds
                    .led_tokens_per_round(&manifest.id.0, prompt.reply_kind)
            })
            .flatten()
            .map(|y| y.tokens_per_round);
        if let Some(per_pass) = split_tokens_per_round_led {
            route_info!(purpose,
                model = %manifest.id,
                reply_kind = ?prompt.reply_kind,
                split_tokens_per_round_led = per_pass,
                "DIAG: a chain its head leads is priced at the tokens a pass such chains of this \
                 model delivered, timed here (split_rounds::led_tokens_per_round)"
            );
        }
        // How many leading layers a flowing split runs here (#504).
        let flow_cap = flow_balance_on()
            .then(|| {
                self.shared_state
                    .metrics
                    .flow_balances
                    .cap(&manifest.id.0, std::time::Instant::now())
            })
            .flatten();

        // Average bytes a layer occupies, for a load's price below. The
        // manifest is the only size the coordinator has; it is the on-disk
        // quantized figure. The per-peer capacity bound charges what the
        // peer's loader keeps where its layers run (`weight_bytes_per_layer`):
        // the same, less what a card leaves in the machine's memory (#296).
        let off_card = self
            .shared_state
            .gguf_meta_for(&manifest.id)
            .map_or(KeptOffTheCard::default(), |m| m.kept_off_the_card());
        let first_cut = self.first_cut(&manifest.id);
        let bytes_per_layer = weight_bytes_per_layer(manifest, off_card, false);
        // The model's tensors by where the loader loads them: what a range
        // weighs on a peer beyond the average its bounds count in — its ends'
        // tables (`RangeWeights`, field report #039). A/B
        // `SWARMLLM_PEER_RANGE_WEIGHTS=average` prices every range at the
        // average, as before.
        let model_weights = self
            .shared_state
            .gguf_meta_for(&manifest.id)
            .and_then(|meta| crate::inference::process_pool::ModelWeights::for_planning(&meta))
            .map(Arc::new);
        // What THIS prompt's KV cache costs per layer, on a card and on a
        // processor, from the model's geometry when this node holds its header.
        // `gguf_meta_for` is the only way to ask — it reads the header on a
        // miss, because nothing filled the map when a model's shards arrived
        // from the swarm mid-run and this bound was therefore inert on exactly
        // the fresh-distribution case it was written for (gotcha #451).
        // Unknown → 0 → the bound charges weights only, as it always did.
        // Priced per candidate below, by where that node keeps its cache.
        let prompt_meta = prompt_tokens.zip(self.shared_state.gguf_meta_for(&manifest.id));
        let prompt_kv_per_layer_on = |device: KvDevice| -> u64 {
            prompt_meta.as_ref().map_or(0, |(tokens, meta)| {
                prompt_kv_bytes_per_layer(meta, device, *tokens)
            })
        };

        // Build set of pool member NodeIds for preferred routing.
        // Pool devices are trusted, free (no credit cost), and usually low latency.
        let pool_member_ids: std::collections::HashSet<NodeId> = {
            if let Ok(ps) = self.shared_state.credits.pool_state.try_read() {
                ps.as_ref()
                    .map(|s| s.members.iter().map(|m| m.node_id.clone()).collect())
                    .unwrap_or_default()
            } else {
                std::collections::HashSet::new()
            }
        };

        // A `swarm_route` block on the request, asking us to plan as though the
        // holdings were different. Absent on every ordinary request, so the
        // lookup is one miss and the filters below are skipped entirely.
        //
        // Applied HERE, beside the per-request holder blacklist, because this is
        // the one place a candidate is admitted — filtering anywhere downstream
        // would leave the DP, the capacity rungs and the standby search each
        // working from a different idea of who was available.
        let route_override = self.shared_state.route_plan_override(request_id);
        if let Some(ref o) = route_override {
            route_info!(purpose,
                model = %manifest.id,
                %request_id,
                pretend_local_holds = ?o.pretend_local_holds,
                excluded_peers = o.exclude_node_prefixes.len(),
                "DIAG: planning this request under a swarm_route override"
            );
        }

        // First, collect which shard indices each node holds
        let mut node_shards: std::collections::HashMap<NodeId, Vec<u32>> =
            std::collections::HashMap::new();
        let mut left_out = LeftOut::default();

        for shard in &manifest.shards {
            let shard_id = ShardId {
                model_id: manifest.id.clone(),
                index: shard.index,
            };
            let holders = self.shared_state.model_registry.shard_holders(&shard_id);
            let mut admitted: Vec<NodeId> = Vec::new();
            for node_id in holders {
                // Private mode: skip nodes outside the allowed set
                if let Some(ref allowed) = allowed_set {
                    if !allowed.contains(&node_id) {
                        left_out.note(&node_id, || {
                            crate::pool::scope::why_outside(
                                &self.shared_state,
                                &manifest.id,
                                &node_id,
                            )
                            .into()
                        });
                        continue;
                    }
                }
                // Skip peers we can't currently reach. Two stale-source paths:
                // (1) The DHT periodically re-injects stale providers (peers
                //     that recently disconnected but whose Kademlia provider
                //     records haven't expired yet) into shard_holders.
                // (2) When a peer disconnects mid-pipeline, peer_registry is
                //     intentionally preserved for reconnect attempts (see
                //     handle_connection_closed `in_active_pipeline` branch),
                //     but the libp2p `connected_node_ids` set is cleared
                //     unconditionally — making it the right liveness oracle.
                // Without this filter, the scheduler picks a dead peer,
                // remote-generate sends to it, and the request hangs until
                // the 120s first-token timeout.
                // NETWORKING_PLAN §4 Phase 1 "reachable-via-relay" tier: a peer
                // we hold no libp2p connection to is still usable if a relay we
                // share can carry the inference to it. Without this the
                // app-level relay could only substitute the data path for an
                // already-connected peer — the both-NAT'd case it exists for
                // never reached the scheduler at all. Ranked below direct peers
                // via a latency penalty in `get_peer_metrics`, so direct is
                // always preferred when both are available.
                let is_local = node_id == *local_node_id;
                // A `swarm_route` override, if the caller sent one. Local and
                // remote are separate questions on purpose: releasing our own
                // shards changes what this node would RUN, excluding a peer
                // changes who we would ASK.
                if let Some(ref o) = route_override {
                    if is_local {
                        if !o.local_holds(shard.index) {
                            left_out.note(&node_id, || "swarm_route override".into());
                            continue;
                        }
                    } else if o.excludes_peer(&node_id)
                        || !o.peer_holds_shard(&node_id, shard.index)
                    {
                        left_out.note(&node_id, || "swarm_route override".into());
                        continue;
                    }
                }
                // Already failed us on this request with "I don't have that
                // data" — skip regardless of what the registry or DHT says.
                if !is_local
                    && self
                        .shared_state
                        .holder_blacklisted_for_request(request_id, &node_id)
                {
                    left_out.note(&node_id, || "failed this request".into());
                    continue;
                }
                if !is_local
                    && !self.shared_state.connected_node_ids.contains(&node_id)
                    && !self.shared_state.peer_reachable_via_relay(&node_id)
                {
                    left_out.note(&node_id, || "not connected".into());
                    continue;
                }
                // The peer says it cannot run a request at the moment — its
                // graphics stack died, or it has stopped receiving from the
                // swarm. Both make it a candidate that can only fail, and it
                // reports itself healthy throughout, so this claim is the only
                // way to know (`NodeCapability::can_serve_inference`).
                //
                // It keeps every one of its shards in the registry and stays a
                // source for DOWNLOADS, which is a different gatherer
                // (`auto_manage::scoring::gather_candidates`) and needs no
                // worker on the far side.
                //
                // Absent capability is NOT a refusal: an older peer advertises
                // nothing here and the field defaults to true, per the same
                // rule `PeerResidency::WarmAmountUnknown` exists for — reading
                // silence as incapacity routes around every peer that has not
                // upgraded yet.
                if !is_local && !self.peer_can_serve_inference(&node_id) {
                    left_out.note(&node_id, || self.why_a_peer_cannot_serve(&node_id));
                    continue;
                }
                admitted.push(node_id);
            }
            // A peer that has said it serves less than this prompt — its length
            // COUNTED — would refuse it: planned only where no other holder of
            // this part could take it, as an ejected peer below (#590). It was
            // picked by speed and its limit learned from its refusal, one
            // holder at a time.
            let admitted = match prompt_tokens.filter(|_| prompt.counted) {
                Some(tokens) => {
                    let (serves, short): (Vec<NodeId>, Vec<NodeId>) =
                        admitted.into_iter().partition(|n| {
                            served_context::Holder::of(&self.shared_state, n, &manifest.id)
                                .serves(tokens as usize)
                        });
                    if serves.is_empty() {
                        short
                    } else {
                        for n in &short {
                            left_out.note(n, || {
                                format!(
                                    "serves a shorter conversation than this {tokens}-token prompt"
                                )
                            });
                        }
                        serves
                    }
                }
                None => admitted,
            };
            // A peer that failed this model on consecutive requests is left
            // out of its plans for a while (`daemon::state::peer_outliers`) —
            // but never where it is the only way to this part: Envoy's panic
            // threshold. Ejection may make a plan slower; it must never make a
            // model unroutable. Field report 2026-10-01: a peer silent at the
            // first decode step of every request kept being picked, each pick
            // costing a 30 s deadline, while another holder of its layers sat
            // idle.
            let local_node = local_node_id.clone();
            let (healthy, ejected): (Vec<NodeId>, Vec<NodeId>) =
                admitted.into_iter().partition(|n| {
                    *n == local_node || !self.shared_state.peer_ejected_from_model(n, &manifest.id)
                });
            let use_ejected = healthy.is_empty();
            if !ejected.is_empty() {
                route_info!(purpose,
                    model = %manifest.id,
                    shard = shard.index,
                    ejected = ejected.len(),
                    used_anyway = use_ejected,
                    "DIAG: holders ejected from this model after consecutive failures"
                );
            }
            for node_id in healthy
                .into_iter()
                .chain(ejected.into_iter().filter(|_| use_ejected))
            {
                node_shards.entry(node_id).or_default().push(shard.index);
            }
        }

        if let Some(census) = left_out.census(|n| node_shards.contains_key(n)) {
            route_info!(purpose,
                model = %manifest.id,
                %request_id,
                left_out = %census,
                "DIAG: holders of this model left out before planning"
            );
        }

        let mut candidates = Vec::new();
        // What a PEER's processor admission charges for N layers of this model
        // — the curve its advertised ceiling is weighed with. Ours computes the
        // same one: weights come from the model's header, never from what a
        // node holds, so every node prices a model alike. The processor's, not
        // a card's: it carries no f16 KV mirror, so a card peer is never
        // weighed more strictly than its own admission weighs it. Read once
        // per plan, and only if a peer advertises a ceiling (it parses the
        // header, which a coordinator holding none of the model fetched before
        // planning — `ensure_model_geometry`). Where it has no header — the
        // dashboard's preview fetches none, and a fetch can fail — the parts
        // list still says what the layers weigh (`curve_of_the_parts_alone`).
        let ceiling_curve = std::cell::OnceCell::new();
        let curve_for_a_peer = || {
            *ceiling_curve.get_or_init(|| {
                self.shared_state
                    .model_process_pool
                    .segment_cost_curve(&manifest.id, false)
                    .or_else(|| curve_of_the_parts_alone(manifest))
            })
        };
        // One model, one weight per layer, for every candidate (#250).
        let layer_work = layer_work_for(&self.shared_state, &manifest.id);
        let experts_share = experts_share_for(&self.shared_state, &manifest.id);
        let prompt_row_width = PromptRowWidth::of(&self.shared_state, &manifest.id);

        for (node_id, mut shard_indices) in node_shards {
            shard_indices.sort();

            // Compute ALL contiguous layer ranges for this node's shards
            // from manifest layer_range data.
            let ranges = {
                let manifest_ranges = crate::inference::split::available_layer_ranges_from_manifest(
                    manifest,
                    &shard_indices,
                );
                if !manifest_ranges.is_empty() {
                    manifest_ranges
                        .into_iter()
                        .map(|(s, e)| (s as u32, e as u32))
                        .collect::<Vec<_>>()
                } else {
                    // Fallback: use manifest layer ranges (approximate, single range)
                    let mut ls = manifest.num_layers as usize;
                    let mut le = 0usize;
                    for &idx in &shard_indices {
                        if let Some(shard) = manifest.shards.iter().find(|s| s.index == idx) {
                            ls = ls.min(shard.layer_range.0 as usize);
                            le = le.max(shard.layer_range.1 as usize);
                        }
                    }
                    if ls < le {
                        vec![(ls as u32, le as u32)]
                    } else {
                        vec![]
                    }
                }
            };

            if ranges.is_empty() {
                continue; // No complete layers on this node
            }

            let first_shard_id = ShardId {
                model_id: manifest.id.clone(),
                index: shard_indices[0],
            };
            let (reach, latency_ms, trust_score) = self.get_peer_metrics(&node_id, local_node_id);

            // Determine if this node can serve as first/last segment. A request
            // a peer delegated to us is led HERE (`RoutePlanOverride::lead_here`):
            // the requester trusted this node, not its peers, with the plaintext
            // prompt layer 0 reads, and a peer leading it would be a second
            // hand-off. Cleared on the candidate, the one place the DP's source
            // filter, the greedy first-segment narrowing and the whole-model
            // hand-off all read it from.
            let can_be_first = shard_indices.contains(&0)
                && (node_id == *local_node_id
                    || route_override.as_ref().is_none_or(|o| o.lets_peer_lead()));
            // Every part a reply finishes on: the last layer's AND the head's,
            // which may be two (#408 — the 27B's last part holds only the head
            // and a next-token block; layer 63 is in the part before it).
            let can_be_last = crate::inference::split::parts_that_finish(manifest)
                .iter()
                .all(|index| shard_indices.contains(index));

            // Use the most up-to-date load info: for local node, use active_pipelines
            // directly. For remote nodes, take the max of health-ping report and local
            // pipeline tracking (health pings can be stale by up to ~5s).
            let active_load = if &node_id == local_node_id {
                // Everything this node is doing, not just what the router
                // assembled — a local split fast-path reply and a segment
                // served for a peer both occupy the same GPU. See
                // `SharedState::active_inference_load`.
                self.shared_state.active_inference_load() as f32
            } else {
                let health_ping_load = self
                    .shared_state
                    .peer_registry
                    .get(&node_id)
                    .map(|p| p.active_request_count as f32)
                    .unwrap_or(0.0);
                let local_pipeline_load = self
                    .shared_state
                    .active_pipelines
                    .iter()
                    .filter(|entry| entry.value().segments.iter().any(|s| s.node_id == node_id))
                    .count() as f32;
                health_ping_load.max(local_pipeline_load)
            };

            // Compute region_score: 1.0 same, 0.5 adjacent, 0.2 distant, 0.7 unknown.
            let region_score = if &node_id == local_node_id {
                1.0 // Local node is always "same region"
            } else {
                self.compute_region_score(&node_id, local_node_id)
            };

            // The device THIS request would run on here. A node with a card
            // that this model does not fit runs it on the processor (or a
            // hybrid split, which is nearer the processor than the card), so
            // pricing the local candidate at the card's speed described a speed
            // it was not going to deliver — and made the local route look
            // unbeatable to the search (gotcha #444). Asked once, lazily, and
            // only for the local node.
            let is_local = &node_id == local_node_id;
            // A card/processor split is priced as one whichever way the speed
            // answer reads: a RESIDENT split worker holds card memory, so
            // `serves_on_cpu` reads "card" and the model was priced at the
            // card's whole speed (#129, seen 2026-10-08: 56 tok/s for a 14B
            // running 22 of its 48 layers on the card).
            let local_card_share = if is_local {
                self.shared_state
                    .model_process_pool
                    .card_share_for_planning(&manifest.id, requester)
            } else {
                None
            };
            let local_on_processor =
                is_local && (local_runs_on_processor() || local_card_share.is_some());
            // A peer's capability as THIS node knows it (#484): the ONE copy
            // every room reading below takes — what its workers give way read
            // past by this node's own use of them
            // (`SharedState::own_use_of_peer_worker`).
            let known = if is_local {
                None
            } else {
                self.capability_as_this_node_knows_it(&node_id)
            };
            let known_cap = known.as_ref().map(|(cap, _)| cap);
            let local_device_name = if local_on_processor {
                None
            } else {
                self.shared_state.gpu_info.as_ref().map(|g| g.name.as_str())
            };
            // Where this node's loader would split the model, a range is priced
            // per device — its first `on_card` layers at the card's speed, the
            // rest at the processor's (`NodeCandidate::card_layers`). Over the
            // whole model that is `local_speed_off_the_card`'s blend, which the
            // hand-off gate's baseline still reads; over a segment of a split
            // it is what that segment runs at, which the blend was not.
            let local_split_speeds = local_card_share.and_then(|(on_card, _)| {
                let card = self.shared_state.gpu_info.as_ref().and_then(|g| {
                    crate::model::auto_manage::vram::node_tokens_per_sec_7b(Some(&g.name))
                })?;
                Some((
                    u32::try_from(on_card).unwrap_or(u32::MAX),
                    card,
                    self.local_processor_speed(),
                ))
            });
            // Look up speed estimation from capability gossip
            let est_tokens_per_sec = if is_local {
                // Derived the same way every peer derives its own, so this
                // compares like with like — and so a processor-only node states
                // a real figure instead of the zero its consumers read as
                // "unknown". 0.0 is still the answer when the machine's
                // bandwidth genuinely could not be measured.
                if let Some((_, card, _)) = local_split_speeds {
                    card
                } else if local_on_processor {
                    self.local_speed_off_the_card(&manifest.id, requester)
                } else {
                    crate::model::auto_manage::vram::node_tokens_per_sec_7b(local_device_name)
                        .unwrap_or(0.0)
                }
            } else {
                self.shared_state
                    .peer_registry
                    .get(&node_id)
                    .map(|p| {
                        p.capability
                            .as_ref()
                            .map(|c| c.est_tokens_per_sec_7b)
                            .unwrap_or(0.0)
                    })
                    .unwrap_or(0.0)
            };

            let is_pool = pool_member_ids.contains(&node_id);
            // Includes the local node. It used to be excluded, which combined
            // with `UNKNOWN_COMPUTE_MS = 0` meant local compute was free at any
            // width — so the router would happily pile every layer onto a slow
            // local CPU rather than hand work to a faster peer. A local sample
            // carries no network component, which is correct: there isn't one.
            //
            // EXCEPT when this node has a card and this request would not use
            // it: the figure is per node, not per device, so it was measured on
            // whatever the card served for someone else and says nothing about
            // the processor about to do this work. A node with no card at all
            // keeps its samples — all its work is processor work.
            // The fitted pair when the samples support one, else the
            // proportional EMA with no fixed term — read together, because a
            // slope from the fit beside a fixed cost of zero would price the
            // peer lower than either model does alone.
            // What the figure was timed on comes from the SAME reading
            // (`observed_ranking`), so the two cannot describe different
            // samples (gotcha #1073).
            let (
                observed_latency_ms_per_layer,
                observed_fixed_ms_per_visit,
                observed_latency_timed_on,
            ) = if local_on_processor && self.shared_state.gpu_info.is_some() {
                (None, None, None)
            } else {
                let ranking = self.shared_state.observed_ranking(&node_id, &manifest.id);
                let timed_on = ranking.map(|r| r.timed_on);
                match self
                    .shared_state
                    .observed_decode_terms(&node_id, &manifest.id)
                {
                    Some((fixed, per_layer)) => (Some(per_layer), Some(fixed), timed_on),
                    None => (ranking.map(|r| r.ms_per_layer), None, timed_on),
                }
            };
            // For this node, what its own WHOLE runs of the model delivered,
            // kept in the same slot (`SharedState::note_own_whole_run`,
            // FUTURE_WORK #3 (j3)) and read only for its whole-model vertex
            // (`parallax::vertex_cost_as`); a segment here is priced from its
            // own timings as before.
            let observed_delegated_ms_per_layer = self
                .shared_state
                .observed_delegated_ms_per_layer(&node_id, &manifest.id);
            // No path to ourselves, so nothing can be lost on the way.
            let expected_attempts = if &node_id == local_node_id {
                1.0
            } else {
                self.shared_state.peer_expected_attempts(&node_id)
            };
            // This node too: a split's local segments are timed and recorded
            // under our own id (`forward_through_segments_inner`), yet the
            // device-class prior went on pricing them — one ratio for a card,
            // one for a processor, whichever a card/processor split whose
            // prompt is read on the card resembles. A whole-model run here is
            // not timed this way, so a model only ever run whole keeps the prior.
            let observed_prompt_rate = self
                .shared_state
                .observed_prompt_rate(&node_id, &manifest.id);
            let observed_whole_prompt_floor_ms_per_layer_token = if &node_id == local_node_id {
                None
            } else {
                self.shared_state
                    .observed_whole_prompt_floor_ms_per_layer_token(&node_id, &manifest.id)
            };
            let observed_tail_round = self
                .shared_state
                .observed_tail_round(&node_id, &manifest.id);
            // Which prefill prior applies — a card reads a prompt ~40x faster
            // than it writes a reply, a processor ~4.5x. It follows the device
            // the request would use, not the device the node owns: for a split
            // here, the card's for its card layers (the processor's are priced
            // per device, `parallax::prefill_ms_per_layer`).
            let has_gpu = if is_local {
                local_device_name.is_some() || local_split_speeds.is_some()
            } else {
                self.shared_state
                    .peer_registry
                    .get(&node_id)
                    .is_some_and(|p| {
                        p.capability
                            .as_ref()
                            .is_some_and(|c| c.models_run_on_card())
                    })
            };
            // The local node is bounded by asking OUR OWN loader, which is the
            // authority on what we can fit and knows what is already committed
            // to live workers — information no gossiped figure carries. It used
            // to be left unconstrained on that same reasoning, which is right
            // about who decides and wrong about when: admission runs at load
            // time, after the plan is committed and too late to reshape it. So
            // the one candidate with the best information was the only one the
            // search priced as having no memory ceiling at all, and a
            // processor-only node holding every shard was handed 36 of a 14B's
            // 48 layers, refused them, retried and produced the same plan
            // (gotcha #452).
            // What other in-flight requests have already booked on this peer
            // since its last capability broadcast. Zero for the local node,
            // whose loader knows exactly what it has committed.
            let committed_mb = if node_id == *local_node_id {
                0
            } else {
                self.shared_state
                    .committed_peer_vram_mb(&node_id, request_id)
            };
            // Two figures for a peer, from ONE call each so they cannot drift:
            // what it can hold with our safety margin on top (the routine
            // bound) and what it can hold taken at its word (the most any
            // relaxed pass may credit it with). The local node has neither —
            // its own loader answers, and that answer needs no margin because
            // it is not a self-report.
            // What of this model our own worker already holds, on the device
            // the request would use. Asked of the local node only; a peer's
            // residency is what it gossips (`PeerResidency`).
            // A peer's, if it published them (FUTURE_WORK #99); see
            // `NodeCandidate::held_ranges`. Read from the copy this node
            // KNOWS (`known_cap`, #484), whose `gives_way` this node's own use
            // read past: the copy as it arrived says "in use" of a worker only
            // our previous request used, and no peer was ever offered a fresh
            // slice in the 12-18 field A/B (#574) — every ask there followed
            // another of ours within the peer's capability round.
            let reported = known_cap.and_then(|c| {
                c.resident_layers
                    .iter()
                    .find(|r| r.model_id == manifest.id.0)
                    .cloned()
            });
            // Room is weighed on the device the LOADER would use, which is not
            // the device `has_gpu` prices the speed of: a model too big for the
            // card is priced near the processor (#444) yet placed partly on the
            // card (#129).
            let peer_serves_slices = !is_local
                && self
                    .shared_state
                    .peer_registry
                    .get(&node_id)
                    .is_some_and(|p| {
                        p.capability.as_ref().is_some_and(|c| {
                            swarmllm_types::features::supports(
                                c.features,
                                swarmllm_types::features::SERVES_SLICES,
                            )
                        })
                    });
            let held_ranges = if is_local {
                self.shared_state
                    .model_process_pool
                    .held_layer_ranges_for_planning(&manifest.id, requester)
            } else {
                reported
                    .as_ref()
                    .map(|r| {
                        r.ranges
                            .iter()
                            .map(|h| crate::inference::process_pool::HeldRange {
                                range: (h.start, h.end),
                                releasable_layers: h.releasable_layers,
                                // Its own word that a run inside a loaded
                                // range loads nothing (#449); an older peer
                                // loads it again, and is charged for it.
                                serves_slices: peer_serves_slices,
                                card_layers: r.card_layers_of(h),
                            })
                            .collect()
                    })
                    .unwrap_or_default()
            };
            // What this peer was handed of the prompt, while it still holds
            // the whole model: the worker keys its layers by exact range, and
            // a hand-off runs the whole model, so only a range that IS the
            // whole model holds the cache a hand-off left (#3 (c)).
            let handed_off_tokens = if !is_local
                && held_ranges
                    .iter()
                    .any(|h: &crate::inference::process_pool::HeldRange| {
                        h.range == (0, manifest.num_layers)
                    }) {
                prompt.handed_off_to(&node_id)
            } else {
                0
            };
            let mut published_room = None;
            let mut range_weights = None;
            let mut ran_for_us = Vec::new();
            // Room, and what loading the model would cost, from ONE residency
            // reading per candidate, so the memory bound and the load price
            // cannot disagree about what is already held.
            // The split a fresh worker would make of a model too big for the
            // card — ONE run of layers, card and processor together, its
            // processor share weighed against `requester`'s cap (#250). Not on
            // offer once this request's loader has refused: what it refused may
            // have been exactly that spawn.
            let fresh_run_layers = if is_local
                && !self
                    .shared_state
                    .local_memory_refused_for_request(request_id)
            {
                self.shared_state
                    .model_process_pool
                    .fresh_run_layers_for_planning(&manifest.id, requester)
            } else {
                None
            };
            let (
                max_hostable_layers,
                max_hostable_layers_at_face_value,
                cold_load_per_layer,
                card_layers,
            ) = if node_id == *local_node_id {
                let mut ours = self
                    .shared_state
                    .model_process_pool
                    .max_hostable_layers_for_planning(&manifest.id, requester);
                // The loader's verdict on an earlier attempt at THIS request
                // outranks the estimate it contradicted: a re-plan may give
                // this node fewer new layers than it refused to add, never as
                // many — or a node holding part of the model is planned the
                // ranges it just refused (2026-10-07).
                if let Some(refused) = self
                    .shared_state
                    .local_layers_refused_for_request(request_id)
                {
                    let below = refused.saturating_sub(1);
                    ours = Some(ours.map_or(below, |k| k.min(below)));
                }
                // Its conversation memory's verdict on this prompt bounds
                // every layer here, held ones included: the held layers'
                // weights were never the shortfall, their caches were
                // (#263). Room for new layers still counts, in the same
                // total.
                if let Some(fit) = self
                    .shared_state
                    .local_layers_fitting_for_request(request_id)
                {
                    let held: u32 = held_ranges
                        .iter()
                        .map(|h| h.range.1.saturating_sub(h.range.0))
                        .sum();
                    ours = Some(ours.map_or(fit, |add| held.saturating_add(add).min(fit)));
                }
                // Its room counts layers at the model's AVERAGE, as a peer's
                // does (the cost curve spreads the tables over every layer):
                // a range ending the model loads the output head whole. Weighed
                // as it loads, beside the ranges held here (#376; the re-plan
                // of 2026-12-16 06:22Z gave this node a 27B's last layer on
                // room for 2, and its loader refused the 1,405 MB it needed).
                // A/B `SWARMLLM_LOCAL_RANGE_WEIGHTS=average`.
                if std::env::var("SWARMLLM_LOCAL_RANGE_WEIGHTS").as_deref() != Ok("average") {
                    range_weights = model_weights.as_ref().and_then(|weights| {
                        let (on_card, layer_price_bytes) = self
                            .shared_state
                            .model_process_pool
                            .layer_price_for_planning(&manifest.id, requester)?;
                        Some(crate::inference::process_pool::RangeWeights {
                            weights: Arc::clone(weights),
                            num_layers: manifest.num_layers,
                            average_bytes: weight_bytes_per_layer(manifest, off_card, on_card),
                            layer_price_bytes,
                            on_card,
                        })
                    });
                }
                // Our own held ranges say what is resident here exactly;
                // our own loads say how fast the rest would arrive.
                let load = cold_load_ms_per_layer(
                    crate::daemon::balloon::with_the_wait(
                        self.shared_state.model_process_pool.load_ms_per_gib(),
                    ),
                    bytes_per_layer,
                );
                // What this node OFFERS, read by "room for about N of its L
                // layers": the most any plan may give it, the split's width
                // included.
                let offered = match (ours, fresh_run_layers) {
                    (Some(add), Some(run)) => Some(add.max(run)),
                    (ours, _) => ours,
                };
                (
                    ours,
                    offered,
                    load,
                    local_split_speeds.map(|(on_card, _, _)| on_card),
                )
            } else {
                // What the peer SAYS it has resident beats what we can
                // infer from having seen it serve the model recently. A peer
                // that reports residency but does not name this model tells
                // us nothing about it — gossip is up to 30 s old, so a model
                // it has just loaded would be missing — and falls back to
                // the recency signal, which is what this did before; unless
                // that capability was built after the serve the signal rests
                // on (`peer_model_is_warm`, #577's field reading).
                let reported_resident = reported.as_ref().map(|r| r.layers);
                let residency = match reported_resident {
                    Some(layers) => PeerResidency::Layers(layers),
                    None if self.shared_state.peer_model_is_warm(
                        &node_id,
                        &manifest.id,
                        std::time::Duration::from_secs(PEER_MODEL_WARM_TTL_SECS),
                    ) =>
                    {
                        PeerResidency::WarmAmountUnknown
                    }
                    None => PeerResidency::Cold,
                };
                let device = self
                    .shared_state
                    .peer_registry
                    .get(&node_id)
                    .map_or(KvDevice::PROCESSOR, |p| {
                        KvDevice::advertised(p.capability.as_ref())
                    });
                let prompt_kv_per_layer = prompt_kv_per_layer_on(device);
                let held_bytes_per_layer =
                    weight_bytes_per_layer(manifest, off_card, device.on_card);
                // Where its bounds charge weights it has not paid for: holding
                // nothing, or naming the ranges it holds. A warm peer that
                // names none is charged the cache alone, as before.
                if residency == PeerResidency::Cold || !held_ranges.is_empty() {
                    range_weights = model_weights.as_ref().map(|weights| {
                        crate::inference::process_pool::RangeWeights {
                            weights: Arc::clone(weights),
                            num_layers: manifest.num_layers,
                            average_bytes: held_bytes_per_layer,
                            layer_price_bytes: held_bytes_per_layer
                                .saturating_add(prompt_kv_per_layer),
                            on_card: device.on_card,
                        }
                    });
                }
                let bound = |residency: PeerResidency, margin: f64| {
                    max_hostable_layers(
                        manifest.num_layers,
                        known_cap,
                        &manifest.id.0,
                        held_bytes_per_layer,
                        residency,
                        margin,
                        prompt_kv_per_layer,
                        committed_mb,
                    )
                };
                // The processor's room beside a card, where the peer states
                // it: new layers at their whole weights and a processor's
                // KV, added to every bound its card gives and priced at the
                // processor's speed (`NodeCandidate::card_layers`). A node
                // stating it is new enough that a card reading of 0 means a
                // full card, not "told us nothing".
                let beside_bytes_per_layer = weight_bytes_per_layer(manifest, off_card, false);
                let beside_kv_per_layer = prompt_kv_per_layer_on(KvDevice::PROCESSOR);
                let beside = |margin: f64| {
                    layers_beside_card(
                        known_cap,
                        &manifest.id.0,
                        beside_bytes_per_layer,
                        beside_kv_per_layer,
                        margin,
                    )
                };
                let card_and_beside = |card: Option<u32>, margin: f64| {
                    let extra = beside(margin);
                    if extra <= 0.0 {
                        return card;
                    }
                    Some(
                        card.unwrap_or(0)
                            .saturating_add(extra as u32)
                            .min(manifest.num_layers),
                    )
                };
                // The card's part (#361): a warm peer's layers count as the
                // card's only as far as its card runs them — it says how many
                // (`ResidentModelLayers::card_layers`); the rest, and their
                // caches, are in its system memory — and no card is credited
                // more layers than its whole memory holds, which is all an
                // older peer's word allows. Read as the total, a 12 GB card
                // holding 57 of a 70B's layers, ~20 on the card, priced 59 at
                // the card's speed.
                let card_residency =
                    match (residency, reported.as_ref().and_then(|r| r.card_layers)) {
                        (PeerResidency::Layers(held), Some(on_card)) => {
                            PeerResidency::Layers(on_card.min(held))
                        }
                        (residency, _) => residency,
                    };
                let card_could_hold = self.shared_state.peer_registry.get(&node_id).and_then(|p| {
                    let total_mb = p.capability.as_ref()?.gpu.as_ref()?.vram_total_mb;
                    let layers = total_mb
                        .saturating_mul(1024 * 1024)
                        .checked_div(held_bytes_per_layer)?;
                    Some(u32::try_from(layers).unwrap_or(u32::MAX))
                });
                // A split already loaded there keeps its processor layers
                // whether or not the machine has room for more beside them.
                let splits_a_loaded_copy = held_ranges.iter().any(|h| {
                    h.card_layers.is_some_and(|on_card| {
                        on_card > 0 && on_card < h.range.1.saturating_sub(h.range.0)
                    })
                });
                let splits = splits_a_loaded_copy || beside(DELEGATE_VRAM_MARGIN) > 0.0;
                let card_layers = splits.then(|| {
                    let card = bound(card_residency, DELEGATE_VRAM_MARGIN).unwrap_or(0);
                    card_could_hold.map_or(card, |most| card.min(most))
                });
                // Room for NEW layers is the Cold-shaped bound over the
                // same free memory — the advertised figure already
                // excludes what is resident — from the same function and
                // inputs as the totals below, so the two cannot drift.
                if !held_ranges.is_empty() {
                    let full_price = held_bytes_per_layer.saturating_add(prompt_kv_per_layer);
                    let room = |margin: f64| {
                        let card = room_for_new_layers(
                            manifest.num_layers,
                            known_cap,
                            &manifest.id.0,
                            held_bytes_per_layer,
                            margin,
                            prompt_kv_per_layer,
                            committed_mb,
                        );
                        let extra = beside(margin);
                        if extra <= 0.0 {
                            return card;
                        }
                        Some((card.unwrap_or(0.0) + extra).min(f64::from(manifest.num_layers)))
                    };
                    published_room = Some(PublishedRoom {
                        new_layers: room(DELEGATE_VRAM_MARGIN),
                        new_layers_at_face_value: room(1.0),
                        reused_share: if full_price == 0 {
                            0.0
                        } else {
                            prompt_kv_per_layer as f64 / full_price as f64
                        },
                    });
                }
                // Its own measured load speed, where it reports one.
                let advertised_rate = self
                    .shared_state
                    .peer_registry
                    .get(&node_id)
                    .and_then(|p| p.capability.as_ref().and_then(|c| c.model_load_ms_per_gib));
                if residency == PeerResidency::WarmAmountUnknown && !a_warm_load_is_free() {
                    ran_for_us = self
                        .shared_state
                        .ranges_peer_ran(
                            &node_id,
                            &manifest.id,
                            std::time::Duration::from_secs(PEER_MODEL_WARM_TTL_SECS),
                        )
                        .into_iter()
                        .map(|range| crate::inference::process_pool::HeldRange {
                            range,
                            releasable_layers: range.1.saturating_sub(range.0),
                            serves_slices: peer_serves_slices,
                            card_layers: None,
                        })
                        .collect();
                }
                let load = match residency {
                    // Warm by the only signal there is, amount unknown:
                    // priced as resident, as the memory bound prices it —
                    // unless this node knows which layers it ran there
                    // ([`NodeCandidate::ran_for_us`]).
                    PeerResidency::WarmAmountUnknown if ran_for_us.is_empty() => 0.0,
                    // A count with no ranges (a build before #99) covering
                    // the whole model is the whole model.
                    PeerResidency::Layers(n)
                        if held_ranges.is_empty() && n >= manifest.num_layers =>
                    {
                        0.0
                    }
                    _ => cold_load_ms_per_layer(advertised_rate, bytes_per_layer),
                };
                // A peer that must LOAD the model is weighed as its own spawn
                // weighs the load (#483 (b) D1): the rooms it states a load is
                // admitted against, through this node's copy of the spawn's
                // rungs — the reserve, the split's line on the card, a typical
                // conversation's cache (this prompt's where longer), the
                // process — where the bound above prices each layer at its
                // weights and this prompt's cache in the driver's free figure.
                // Both margins, so each rung still spends ours before the
                // peer's own word. `None` (a card node predating the room, or
                // a header not held) reads the bound as before, as does the
                // A/B `SWARMLLM_COLD_LOAD_PRICE=driver`.
                let fresh_load = |margin: f64| {
                    if residency != PeerResidency::Cold || cold_load_priced_as_before() {
                        return None;
                    }
                    let (card_mb, machine_mb) =
                        cold_load_rooms(known_cap, &manifest.id.0, margin, committed_mb)?;
                    let kv = prompt_tokens.map_or(
                        crate::model::auto_manage::vram::KvCharge::Typical,
                        |tokens| {
                            crate::model::auto_manage::vram::KvCharge::LongPrompt(u64::from(tokens))
                        },
                    );
                    self.shared_state.model_process_pool.fresh_load_room(
                        &manifest.id,
                        card_mb,
                        machine_mb,
                        kv,
                    )
                };
                match (fresh_load(DELEGATE_VRAM_MARGIN), fresh_load(1.0)) {
                    (Some(routine), Some(at_its_word)) => {
                        let layers = |room: crate::inference::process_pool::FreshLoadRoom| {
                            Some(room.layers.min(manifest.num_layers))
                        };
                        // Its card's share of what it would load, where the
                        // rest would run on its processor.
                        let card_layers = (beside(DELEGATE_VRAM_MARGIN) > 0.0).then(|| {
                            card_could_hold
                                .map_or(routine.on_card, |most| routine.on_card.min(most))
                        });
                        (layers(routine), layers(at_its_word), load, card_layers)
                    }
                    _ => (
                        card_and_beside(
                            bound(residency, DELEGATE_VRAM_MARGIN),
                            DELEGATE_VRAM_MARGIN,
                        ),
                        card_and_beside(bound(residency, 1.0), 1.0),
                        load,
                        card_layers,
                    ),
                }
            };
            // Copied out first: no registry guard is held while the header is read.
            let advertised_ceiling_mb = if is_local {
                None
            } else {
                self.shared_state.peer_registry.get(&node_id).and_then(|p| {
                    p.capability
                        .as_ref()
                        .and_then(|c| c.model_memory_ceiling_mb)
                })
            };
            let max_hostable_layers_at_ceiling = advertised_ceiling_mb.and_then(|ceiling_mb| {
                let (fixed_mb, per_layer_mb) = curve_for_a_peer()?;
                crate::inference::process_pool::layers_that_fit(ceiling_mb, fixed_mb, per_layer_mb)
                    .map(|layers| layers.min(manifest.num_layers))
            });
            // ...and no further past its word today than the room it has HAD
            // lately, where it publishes that (#550's figure; see the rule).
            let room_lately = if is_local || !plan_by_room_lately() {
                None
            } else {
                known_cap.and_then(|c| {
                    let stood_mb = c.ram_room_stood_mb?;
                    let curve = curve_for_a_peer()?;
                    crate::inference::process_pool::layers_room_stood_runs(
                        stood_mb,
                        curve,
                        c.layers_loaded_of(&manifest.id.0),
                    )
                })
            };
            let max_hostable_layers_at_ceiling = ceiling_held_to_room_lately(
                max_hostable_layers_at_ceiling,
                max_hostable_layers.max(max_hostable_layers_at_face_value),
                room_lately,
            );
            // A peer that refused this prompt when asked before the pass holds
            // at most the layers it said fit, held or not, on every rung — the
            // relaxed ones read the ceiling, so the verdict goes there (#252
            // (b); this node's own is `local_layers_fitting_for_request`,
            // above). Each count is weighed in its own unit, and the tightest
            // holds (`PeerPromptFit`): layers that LOAD are real layers from
            // the start asked for, held to the charge of that run
            // (`ceiling_of_a_fit`); layers whose CACHES fit are any layers,
            // held to the count with no range charged below its width
            // (`prompt_fit_counts_caches`); a count from an older peer, both.
            let peer_prompt_fits = if is_local {
                Vec::new()
            } else {
                self.shared_state
                    .peer_prompt_fits_for_request(request_id, &node_id)
            };
            let prompt_fit_counts_caches = peer_prompt_fits
                .iter()
                .any(|fit| fit.counted != swarmllm_types::LayersCounted::Loading);
            let peer_prompt_fit = peer_prompt_fits
                .iter()
                .map(|fit| {
                    let weighed = range_weights.as_ref().map_or(fit.layers, |w| {
                        w.ceiling_of_a_fit(fit.from, fit.layers, &held_ranges)
                    });
                    match fit.counted {
                        swarmllm_types::LayersCounted::Loading => weighed,
                        swarmllm_types::LayersCounted::Caches => fit.layers,
                        swarmllm_types::LayersCounted::Unsaid => weighed.min(fit.layers),
                    }
                })
                .min();
            let max_hostable_layers_at_ceiling = match peer_prompt_fit {
                Some(fit) => Some(max_hostable_layers_at_ceiling.map_or(fit, |c| c.min(fit))),
                None => max_hostable_layers_at_ceiling,
            };
            // Every figure a reader bounds a peer by is held to its ceiling
            // HERE, once — the search and greedy, but also delegation, the
            // whole-model disqualifier and the standbys, which read
            // `max_hostable_layers` directly. A peer whose current room is
            // unknown but whose ceiling is known was still handed a whole model
            // on those paths (review of the ceiling change, 2026-10-07).
            let max_hostable_layers =
                clamp_to_ceiling(max_hostable_layers, max_hostable_layers_at_ceiling);
            let max_hostable_layers_at_face_value = clamp_to_ceiling(
                max_hostable_layers_at_face_value,
                max_hostable_layers_at_ceiling,
            );
            if let Some(room) = published_room.as_mut() {
                room.new_layers =
                    clamp_room_to_ceiling(room.new_layers, max_hostable_layers_at_ceiling);
                room.new_layers_at_face_value = clamp_room_to_ceiling(
                    room.new_layers_at_face_value,
                    max_hostable_layers_at_ceiling,
                );
            }
            let gpu_vram_available_mb = if node_id == *local_node_id {
                // Never used for the local node — the loader's own admission
                // check is the authority on whether WE can fit a model, and it
                // knows what is already committed to live workers.
                None
            } else {
                // A card the peer's models do not run on is no room for
                // this model — `NodeCapability::models_run_on_card`.
                known_cap.filter(|c| c.models_run_on_card()).and_then(|c| {
                    // With what its idle workers of other models give
                    // back (#447), as every other room reading.
                    c.card_free_for_mb(&manifest.id.0).map(|free| {
                        // Same deduction as the bound above, for the same
                        // reason: this figure is a snapshot the peer sends
                        // every 30 s, and it cannot know what this node
                        // booked onto it since.
                        free.saturating_sub(committed_mb)
                    })
                })
            };
            // This node or a peer, as a SEGMENT of a split: the openings of
            // this prompt it is believed to hold, by layer range (#10).
            let split_openings = prompt
                .split_openings
                .iter()
                .filter(|held| held.node == node_id)
                .map(|held| (held.range, held.tokens))
                .collect();
            // What the layers past `card_layers` run at.
            let processor_tokens_per_sec = if card_layers.is_none() {
                0.0
            } else if is_local {
                local_split_speeds.map_or(0.0, |(_, _, processor)| processor)
            } else {
                known_cap
                    .and_then(|c| c.processor_beside_card(&manifest.id.0))
                    .map_or(0.0, |(_, processor)| processor)
            };
            let ring = if is_local {
                // This node is never inside a chain its head leads.
                parallax::RingFacts::default()
            } else {
                parallax::RingFacts {
                    request_may_be_led: prompt.head_may_lead,
                    coord: self
                        .shared_state
                        .peer_registry
                        .get(&node_id)
                        .and_then(|p| p.capability.as_ref().and_then(|c| c.coord))
                        .filter(swarmllm_types::netcoord::NetworkCoord::is_usable),
                    // The hand-off's own question (`delegation_eligible`):
                    // advertising it AND not having declined this model lately.
                    leads_splits: self.shared_state.peer_may_lead(
                        &node_id,
                        &manifest.id,
                        crate::types::features::DELEGATED_SPLIT | prompt.head_features,
                    ),
                    chains_forwards: self.shared_state.peer_supports_pipeline_chain(&node_id),
                }
            };
            // Which of a run's layers its card holds (#461 (4)): ours by our
            // own switch, a peer's by its word.
            let processor_run_first = if is_local {
                crate::inference::split::hybrid::processor_run_first()
            } else {
                self.shared_state
                    .peer_registry
                    .get(&node_id)
                    .is_some_and(|p| {
                        p.capability.as_ref().is_some_and(|c| {
                            swarmllm_types::features::supports(
                                c.features,
                                swarmllm_types::features::PROCESSOR_RUN_FIRST,
                            )
                        })
                    })
            };
            // Room a peer may have again (#479): read off its capability by
            // the one reading, beside `gives_way`'s — by its own word, or as
            // this node knows it (#484: a worker this node uses now holds it,
            // and one it credits may have been taken by another asker since).
            let room_held_by_other_models = !is_local
                && (known_cap.is_some_and(|c| c.room_held_by_other_models(&manifest.id.0))
                    || self
                        .shared_state
                        .peer_registry
                        .get(&node_id)
                        .is_some_and(|p| {
                            p.capability
                                .as_ref()
                                .is_some_and(|c| c.room_held_by_other_models(&manifest.id.0))
                        }));
            // What this node's own use read past the peer's word (#484), each
            // model with the verdict that changed its `gives_way`.
            if let Some((_, read_past)) = known.as_ref().filter(|(_, r)| !r.is_empty()) {
                route_info!(purpose,
                    node = %node_id,
                    model = %manifest.id.0,
                    // (model, verdict)
                    read_past = ?read_past,
                    "DIAG: this node's own use of a peer's worker read past its capability"
                );
            }
            // Which models hold it, and what each says it would give back
            // (`None`: not offered yet) — the reading FUTURE_WORK #484 needs:
            // a 27B planned 19 s after a 35B's reply on the same peer priced
            // that peer at 42 of 64 layers, and nothing said why. Its own line:
            // the candidate line is at tracing's 32-field cap.
            if room_held_by_other_models {
                let held_by: Vec<_> = self
                    .shared_state
                    .peer_registry
                    .get(&node_id)
                    .and_then(|p| {
                        p.capability.as_ref().map(|c| {
                            c.resident_layers
                                .iter()
                                .filter(|r| r.model_id != manifest.id.0 && r.layers > 0)
                                .map(|r| (r.model_id.clone(), r.layers, r.card_layers, r.gives_way))
                                .collect()
                        })
                    })
                    .unwrap_or_default();
                route_info!(purpose,
                    node = %node_id,
                    model = %manifest.id.0,
                    // (model, layers, card layers, gives way)
                    held_by = ?held_by,
                    "DIAG: another model's worker holds room on this candidate and gives no way yet"
                );
            }
            // May this peer be asked for a slice of its copy loaded on its own
            // (#574)? Its own word on every count: the bit, an idle worker, a
            // copy wider than its card — a copy its card holds whole already
            // gives any slice of it the card.
            let fresh_slice_offered = !is_local
                && self.asks_for_fresh_slices()
                && offers_a_fresh_slice(
                    self.shared_state
                        .peer_advertises_feature(&node_id, swarmllm_types::features::FRESH_SLICE),
                    reported.as_ref().is_some_and(|r| r.gives_way.is_some()),
                    self.shared_state
                        .fresh_slice_declined_lately(&node_id, &manifest.id),
                    card_layers,
                    &held_ranges,
                );
            let activation_bytes_per_token = prompt_row_width
                .bytes_per_token_to(&self.shared_state, (!is_local).then_some(&node_id));
            let load_waived_ms = load_a_trial_waives(prompt.yield_prior, without_prior);
            candidates.push(
                NodeCandidate {
                    // Measured on real forwards to this peer, like `ack_srtt_ms`
                    // one line below — and `None` for the local node, which sends
                    // nothing over a network to itself.
                    goodput_bytes_per_sec: if is_local {
                        None
                    } else {
                        self.shared_state
                            .peer_registry
                            .get(&node_id)
                            .and_then(|p| p.goodput_bytes_per_sec)
                    },
                    node_id,
                    shard_id: first_shard_id,
                    available_ranges: ranges,
                    reach,
                    latency_ms,
                    load: active_load,
                    trust_score,
                    can_be_first,
                    can_be_last,
                    region_score,
                    est_tokens_per_sec,
                    layer_work,
                    experts_share,
                    guesses_only_in_a_flow,
                    yields_without_the_drafter,
                    activation_bytes_per_token,
                    stated_ms_per_layer: stated_decode_ms_per_layer(
                        reported.as_ref().and_then(|r| r.decode_us_per_layer),
                    ),
                    observed_latency_ms_per_layer,
                    observed_latency_timed_on,
                    observed_fixed_ms_per_visit,
                    observed_delegated_ms_per_layer,
                    expected_attempts,
                    is_pool_member: is_pool,
                    gpu_vram_available_mb,
                    max_hostable_layers,
                    max_hostable_layers_at_face_value,
                    max_hostable_layers_at_ceiling,
                    observed_prompt_rate,
                    observed_whole_prompt_floor_ms_per_layer_token,
                    observed_tail_round,
                    has_gpu,
                    held_ranges,
                    ran_for_us,
                    published_room,
                    // Ours, or what a peer was handed — see the field.
                    cached_prefix_tokens: if is_local {
                        prompt.cached_locally
                    } else {
                        handed_off_tokens
                    },
                    split_openings,
                    // A request that explores (`YieldPrior::Explore`) compares
                    // the routes as they run once LOADED: a load is paid once
                    // and kept for the requests after it, and charged whole to
                    // the one request that would make it, a split needing this
                    // node's own layers loaded lost to a hand-off already warm
                    // however fast it ran warm (the `flowall` arms, 2026-11-13:
                    // a load here priced ~4 s against the 3060's warm 14B). Bounded
                    // as the exploration is (`SplitRounds::prior_for_request`), and
                    // in what its reader may wait for it (`load_a_trial_waives`).
                    cold_load_ms_per_layer: if is_local {
                        a_trials_load_rate_here(
                            cold_load_per_layer,
                            load_waived_ms,
                            max_hostable_layers
                                .map_or(manifest.num_layers, |most| most.min(manifest.num_layers)),
                        )
                    } else {
                        cold_load_per_layer
                    },
                    load_waived_ms: if is_local { 0.0 } else { load_waived_ms },
                    reply_tokens_at_most: prompt.reply_tokens_at_most,
                    reply_tokens_expected,
                    split_tokens_per_round,
                    split_tokens_per_round_far_tail,
                    split_tokens_per_round_far_head,
                    split_tokens_per_round_far_head_far_tail,
                    split_tokens_per_round_led,
                    fresh_run_layers,
                    first_cut,
                    flow_cap: if is_local { flow_cap.clone() } else { None },
                    fresh_slice_offered,
                    card_layers,
                    processor_run_first,
                    room_held_by_other_models,
                    processor_tokens_per_sec,
                    prompt_fit_counts_caches,
                    prompt_memory_refused: peer_prompt_fit.is_some()
                        || is_local
                            && self
                                .shared_state
                                .local_layers_fitting_for_request(request_id)
                                .is_some(),
                    memory_refused_this_request: peer_prompt_fit.is_some()
                        || is_local
                            && self
                                .shared_state
                                .local_memory_refused_for_request(request_id),
                    ring,
                    range_weights,
                }
                .floor_a_peers_own_word(),
            );
        }

        // At `info`, and for the same reason the parallax/greedy choice above is
        // logged at `info`: nodes run at `info`, so anything at `debug` is
        // invisible in every real log, and reasoning from its absence has
        // already produced one wrong diagnosis (2026-08-03).
        //
        // This is the line that decides a routing question nothing else can
        // answer. Measured 2026-08-19: with three holders of one model — 0.82
        // tok/s at 75 ms, 20.45 tok/s at 455 ms, 1.26 tok/s at 637 ms — the
        // router picked the last of those five times running, and the request
        // came back at 0.23 tok/s against a 36 tok/s local baseline. Replaying
        // those numbers through `route_shortest_path` picks the GPU, so the
        // divergence is in these inputs; without them being visible there is no
        // way to tell which one, and no admin endpoint exposes them either.
        //
        // Once per pipeline assembly, not per token, so it is affordable — the
        // same cost argument the router-choice line already makes.
        //
        // The cost is DECOMPOSED, not just totalled. Prefill and decode are
        // priced separately and scale with different things, so a single number
        // cannot say why one candidate beat another — and "the winner flipped"
        // is the only assertion that proves prompt-length routing fired at all.
        for c in &candidates {
            let whole = parallax::vertex_cost(
                c,
                (0, manifest.num_layers),
                local_node_id,
                manifest.num_layers,
                prompt_tokens,
            );
            route_info!(purpose,
                node = %c.node_id,
                ranges = ?c.available_ranges,
                can_be_first = c.can_be_first,
                can_be_last = c.can_be_last,
                region_score = c.region_score,
                latency_ms = c.latency_ms,
                est_tokens_per_sec = c.est_tokens_per_sec,
                // What one of this model's layers weighs in 7B-reference
                // layers (#250); 1.0 = priced as before, or unknown.
                layer_work = c.layer_work,
                // A mixture-of-experts layer beside the card: the share its
                // processor reads (#481 (1)); 0 = all processor work.
                experts_share = c.experts_share,
                // The peer's own timing of this model, per layer (#3 (f)):
                // `None` = priced from the stated speed alone, as before.
                stated_ms_per_layer = ?c.stated_ms_per_layer,
                observed_ms_per_layer = ?c.observed_latency_ms_per_layer,
                // What that figure was timed on, and so whether our round
                // trip is inside it: `DecodeSteps { samples }` carries it,
                // `PromptPasses` does not and is charged it (gotcha #1073).
                observed_timed_on = ?c.observed_latency_timed_on,
                // Present only where the samples could separate a per-visit
                // cost from a per-layer one. Its absence is the ordinary case
                // and means this peer is priced exactly as it always was —
                // which is what makes the two distinguishable in a live log.
                observed_fixed_ms_per_visit = ?c.observed_fixed_ms_per_visit,
                observed_delegated_ms_per_layer = ?c.observed_delegated_ms_per_layer,
                observed_prompt_rate = ?c.observed_prompt_rate.map(|r| (r.least, r.most)),
                observed_whole_prompt_floor_ms_per_layer_token =
                    ?c.observed_whole_prompt_floor_ms_per_layer_token,
                // A round of its as a split's last segment (#777): the layers it
                // ran and the ms, our round trip taken out.
                observed_tail_round = ?c.observed_tail_round.map(|t| (t.layers, t.ms)),
                // The passes the per-token costs below are charged for: 64, or
                // fewer where the reply may not use that many tokens (#3).
                forward_passes = c.forward_passes(),
                // What a round of this model's splits has yielded, for a
                // request that may guess ahead (#3 (d)); `None` = one a token.
                split_tokens_per_round = ?c.split_tokens_per_round,
                split_tokens_per_round_far_tail = ?c.split_tokens_per_round_far_tail,
                split_tokens_per_round_far_head = ?c.split_tokens_per_round_far_head,
                split_tokens_per_round_far_head_far_tail =
                    ?c.split_tokens_per_round_far_head_far_tail,
                has_gpu = c.has_gpu,
                max_hostable_layers = ?c.max_hostable_layers,
                max_hostable_layers_at_ceiling = ?c.max_hostable_layers_at_ceiling,
                // What ending the model costs this peer's bounds beyond the
                // average layers they count — its output head (field report
                // #039); `None` = every range at the average, as before.
                end_excess_layers = ?c.range_weights.as_ref().map(|w| {
                    (w.excess_layers((w.num_layers.saturating_sub(1), w.num_layers), &[]) * 100.0)
                        .round()
                        / 100.0
                }),
                // This node only: the one run a fresh worker would split across
                // card and processor; any further run is held to the bound above.
                fresh_run_layers = ?c.fresh_run_layers,
                // Layers of a range on its card before the rest go to its
                // processor, and that processor's speed (`card_layers`).
                card_layers = ?c.card_layers,
                processor_tokens_per_sec = c.processor_tokens_per_sec,
                // The bound above is then ALL its layers (#263, #252 (b)).
                prompt_memory_refused = c.prompt_memory_refused,
                // A peer's refusal counted its caches, or did not say: no range
                // is then charged below its width.
                prompt_fit_counts_caches = c.prompt_fit_counts_caches,
                // Beside the bound, because the bound is room for NEW layers:
                // `Some(0)` next to held ranges is a node that can still run
                // the split it is already holding (#95), not one with no room.
                held_ranges = ?c
                    .held_ranges
                    .iter()
                    .map(|h| h.range)
                    .collect::<Vec<_>>(),
                // A peer that published its ranges is held by the search to
                // THIS, not `max_hostable_layers` (#99). Absent for everyone
                // else, which is how the two pricings tell apart in a log.
                new_layer_room = ?c.published_room.map(|r| r.new_layers),
                // What reading the whole model in would cost it now (#129):
                // 0 for a candidate holding every layer.
                cold_load_ms = whole.cold_load_ms,
                expected_attempts = c.expected_attempts,
                // The COUNT beside the multiplier, because the multiplier
                // alone cannot distinguish "this peer is reliable" from
                // "nothing is recording for this peer" — both read 1.0. That
                // ambiguity is what hid the segment path recording nothing at
                // all until a contributor measured it from outside (#495), and
                // an accessor that exists to resolve it is no use while it is
                // reachable only from unit tests.
                delivery_samples = self.shared_state.peer_delivery_samples(&c.node_id),
                // What we have measured this path to actually deliver, and how
                // many forwards said so. Both, for the same reason the delivery
                // count is here: an unmeasured path and a fast one are
                // indistinguishable from the estimate alone. One field, as
                // `(bytes_per_sec, samples)`: an event holds 32 values and this
                // one is full.
                goodput = ?(
                    c.goodput_bytes_per_sec,
                    self.shared_state
                        .peer_registry
                        .get(&c.node_id)
                        .map(|p| p.goodput_samples)
                        .unwrap_or(0)
                ),
                load = c.load,
                prompt_tokens = ?prompt_tokens,
                // Priced over the WHOLE model, so candidates are comparable to
                // each other even when they offer different ranges.
                cost_prefill_ms = whole.prefill_ms,
                cost_compute_ms = whole.compute_ms,
                cost_network_ms = whole.network_ms,
                cost_total_ms = whole.total(),
                "DIAG: pipeline candidate"
            );
            // A peer's own word beside it, in a line of its own (the one above
            // holds tracing's 32 values): the room it advertised and how old
            // that word is, and when it last served this model. Without them
            // a room that dropped between the plan and the load could not be
            // told from a plan that read a stale capability (FUTURE_WORK #577
            // part 1), nor a peer read warm from a serve from one whose word
            // since says otherwise (`SharedState::peer_model_is_warm`).
            if &c.node_id != local_node_id {
                let (ram_available_mb, ram_model_budget_mb, names_this_model) = self
                    .shared_state
                    .peer_registry
                    .get(&c.node_id)
                    .and_then(|p| {
                        p.capability.as_ref().map(|cap| {
                            (
                                Some(cap.ram_available_mb),
                                cap.ram_model_budget_mb,
                                Some(!peer_says_none_of_it_is_loaded(Some(cap), &manifest.id.0)),
                            )
                        })
                    })
                    .unwrap_or((None, None, None));
                let served_s_ago = self
                    .shared_state
                    .metrics
                    .peer_model_warm_at
                    .get(&(c.node_id.clone(), manifest.id.clone()))
                    .map(|at| at.elapsed().as_secs());
                route_info!(purpose,
                    node = %c.node_id,
                    ram_available_mb = ?ram_available_mb,
                    ram_model_budget_mb = ?ram_model_budget_mb,
                    capability_heard_s_ago = ?self
                        .shared_state
                        .capability_heard_ago(&c.node_id)
                        .map(|d| d.as_secs()),
                    names_this_model_loaded = ?names_this_model,
                    served_this_model_s_ago = ?served_s_ago,
                    "DIAG: pipeline candidate's own word"
                );
            }
        }

        // Sort: pool members first (free + trusted), then reachability tier,
        // then latency ASC, region DESC, load ASC, trust DESC, speed DESC.
        //
        // The reachability tier sits above latency so a directly-connected
        // holder always outranks a relayed one, and a measured peer always
        // outranks one we have merely assumed a latency for. Latency alone
        // could not express either guarantee.
        candidates.sort_by(|a, b| {
            b.is_pool_member
                .cmp(&a.is_pool_member) // true (1) > false (0) → pool members first
                .then_with(|| a.reach.cmp(&b.reach))
                .then_with(|| a.latency_ms.cmp(&b.latency_ms))
                .then_with(|| {
                    b.region_score
                        .partial_cmp(&a.region_score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| {
                    a.load
                        .partial_cmp(&b.load)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| {
                    b.trust_score
                        .partial_cmp(&a.trust_score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| {
                    // Speed tie-breaker: faster nodes (higher tokens/s) preferred
                    b.est_tokens_per_sec
                        .partial_cmp(&a.est_tokens_per_sec)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        });

        tracing::debug!(
            candidates_count = candidates.len(),
            model = %manifest.id,
            latency_range = ?candidates.first().map(|c| c.latency_ms)
                ..=candidates.last().map(|c| c.latency_ms),
            "DIAG: gather_candidates complete"
        );

        candidates
    }

    /// Compute region proximity score for a remote node relative to us.
    /// Returns 1.0 same, 0.5 adjacent, 0.2 distant, 0.7 unknown.
    fn compute_region_score(&self, node_id: &NodeId, _local_node_id: &NodeId) -> f32 {
        // Get our region — canonical resolver (configured wins, else detected),
        // shared with auto-manage so the two never disagree on a node's region.
        let our_region = self
            .shared_state
            .effective_region_sync()
            .map(|r| r.to_uppercase());
        let our_region = match our_region {
            Some(r) => r,
            None => return 0.7, // Our region unknown
        };

        // Get the candidate node's region
        let peer_region = self.shared_state.peer_registry.get(node_id).and_then(|p| {
            p.capability
                .as_ref()
                .and_then(|c| c.region.as_ref().map(|r| r.to_uppercase()))
        });

        match peer_region {
            Some(ref r) if *r == our_region => 1.0,
            Some(ref r) if regions_adjacent(&our_region, r) => 0.5,
            Some(_) => 0.2,
            None => 0.7, // Unknown region — treat as neutral
        }
    }

    /// Get reachability tier, latency and trust for a peer.
    ///
    /// The tier is the primary ranking key and encodes both how we reach the
    /// peer and whether its latency is measured — see [`ReachTier`]. The
    /// latency is a cost input only; it never has to carry the direct-beats-
    /// relayed guarantee on its own, which is what used to break.
    fn get_peer_metrics(&self, node_id: &NodeId, local_node_id: &NodeId) -> (ReachTier, u32, f32) {
        if node_id == local_node_id {
            return (ReachTier::Local, 0, 1.0);
        }

        let entry = self.shared_state.peer_registry.get(node_id);
        // What forwarding to this peer has actually cost, when we have sent
        // it any; its recent exchanges are the fallback for a peer we have
        // not — the least of the last four, never the last one alone, which
        // after a restart read 3-7x the link (#616). Those are taken when the
        // peer is idle — they cannot see the queueing a loaded event loop adds
        // to every forward (gotcha #386), which is the figure routing prices.
        let measured = entry
            .as_ref()
            .and_then(|p| self.shared_state.priced_round_trip_ms(p));
        let trust = entry.as_ref().map(|p| p.trust_score).unwrap_or(0.3);
        let direct = self.shared_state.connected_node_ids.contains(node_id);

        let tier = match (direct, measured.is_some()) {
            (true, true) => ReachTier::DirectMeasured,
            (true, false) => ReachTier::DirectUnmeasured,
            (false, true) => ReachTier::RelayedMeasured,
            (false, false) => ReachTier::RelayedUnmeasured,
        };

        let base = match (measured, entry.is_some()) {
            (Some(ms), _) => ms,
            (None, true) => UNMEASURED_PEER_LATENCY_MS,
            (None, false) => UNKNOWN_PEER_LATENCY_MS,
        };
        // A relayed forward is us → relay → target, so it really does cost an
        // extra hop. Charging it keeps the cost arithmetic honest within the
        // relayed tier; the tier itself is what orders relayed against direct.
        let latency = if direct {
            base
        } else {
            base.saturating_add(RELAY_HOP_LATENCY_PENALTY_MS)
        };
        (tier, latency, trust)
    }

    /// Estimated milliseconds *per layer covered* of handing `range` to
    /// `candidate`, starting at `current_layer`. Lower is better.
    ///
    /// Three quantities have to be traded off, and ranking them one after
    /// another gets it wrong:
    ///
    /// - **Network.** One round trip is paid per segment per token, no matter
    ///   how many layers the segment covers. Dividing it by the coverage is
    ///   what lets a wide segment amortise a distant peer — and stops a narrow
    ///   one from pretending it is cheap.
    /// - **Compute.** The peer's measured per-layer cost where we have one,
    ///   otherwise its advertised throughput, otherwise a neutral default.
    /// - **Load.** Scales the compute term rather than being a separate,
    ///   higher-priority key. `load` counts requests in flight, so a peer
    ///   already serving one is treated as roughly twice as expensive — a real
    ///   penalty, but one a 100x latency difference can still outweigh.
    fn estimated_cost_per_layer(
        candidate: &NodeCandidate,
        range: (u32, u32),
        current_layer: u32,
        num_layers: u32,
        prompt_tokens: Option<u32>,
    ) -> f32 {
        let covered = range.1.saturating_sub(current_layer).max(1) as f32;

        // Without our round trip where the figure holds one: this price adds it
        // over the coverage below, and a measured far peer paid it twice.
        let measured = candidate
            .visit_and_layer_ms((current_layer, range.1), 0)
            .map(|(_, layer)| layer)
            .or(candidate.observed_latency_ms_per_layer)
            .filter(|v| v.is_finite() && *v > 0.0);
        // No measurement. Fall back to the advertised capability, priced as one
        // of THIS model's layers (#250) on the device each runs on, then to a
        // neutral figure so an unrated peer is neither favoured nor
        // disqualified — weighed by the model the same way.
        let decode_price = match measured {
            Some(ms) => parallax::DecodePrice::Measured {
                ms,
                range: (current_layer, range.1),
                ahead: 0,
            },
            // Nothing of the same run ahead: greedy hands a node one segment
            // per step, as far as its bound or its range goes, so the next
            // segment is never that node's again.
            None if candidate.est_tokens_per_sec > 0.0 => parallax::DecodePrice::Prior {
                range: (current_layer, range.1),
                ahead: 0,
            },
            None => parallax::DecodePrice::Measured {
                ms: DEFAULT_COMPUTE_MS_PER_LAYER * candidate.layer_work,
                range: (current_layer, range.1),
                ahead: 0,
            },
        };
        let compute_per_layer = decode_price.ms_per_layer(candidate);

        let load_multiplier = 1.0 + candidate.load.max(0.0);
        // A peer that must first read the layers in is charged for it, as the
        // priced search charges it (`NodeCandidate::cold_load_ms`) — once per
        // request, so in this per-token figure it is spread over the passes
        // the search multiplies compute by (`NodeCandidate::forward_passes`),
        // which keeps the two terms in the proportion `vertex_cost` gives them.
        // Without it this fallback, which plans every split whose holders
        // OVERLAP (the search sees whole ranges only), sent a conversation's
        // second turn to a cold spare that advertised 6.35 ms a layer over the
        // warm peer measured at 7.08 that had served the first: a load (priced
        // ~5.3 s for its 7 layers) and the stored prompt left behind, so turn 2
        // took 58.5 s against ~7 (FUTURE_WORK #10, `split_rig.sh splitcache`
        // with SPARE=1, 2026-10-10).
        // Spread over the ROUNDS the per-token terms beside it are paid for —
        // fewer than the passes where this model's splits guess ahead
        // (`NodeCandidate::rounds_entered`, FUTURE_WORK #3 (d)).
        let rounds = candidate.rounds_entered((current_layer, range.1), 0, num_layers);
        let cold_load_per_layer =
            candidate.cold_load_ms((current_layer, range.1)) / covered / rounds;
        // Reading the prompt, at the search's rate (`parallax::prefill_ms_per_layer`)
        // and once per request, spread like the load: what this candidate does
        // NOT already hold of it (`NodeCandidate::prompt_tokens_held`). This
        // fallback priced no prompt at all, so a split's next turn could not
        // tell the warm peer holding the conversation's opening from a warm one
        // holding another's (#10) — and a credit alone, against a model that
        // charges nobody for the prompt, would hand a slow holder a turn a card
        // reads whole in a fraction of the time.
        let prompt_per_layer = match prompt_tokens.map(|tokens| {
            tokens
                .saturating_sub(candidate.prompt_tokens_held((current_layer, range.1), num_layers))
        }) {
            None | Some(0) => 0.0,
            Some(tokens) => {
                let whole_model = (current_layer, range.1) == (0, num_layers);
                parallax::prefill_ms_per_layer(candidate, tokens, decode_price, whole_model)
                    / rounds
            }
        };
        candidate.latency_ms as f32 / covered
            + compute_per_layer * load_multiplier
            + cold_load_per_layer
            + prompt_per_layer
    }

    /// `candidates` with this node's room for new layers cut to what leaves
    /// room beside them for the drafter that will guess for them
    /// (`ModelProcessPool::max_hostable_layers_beside_guest`), for a plan that
    /// is a split from here on (#275) — on the card where the layers are
    /// planned there (#275 (4)), else in system memory. `None` when no cut is
    /// called for: speculation across computers is off, no held model can draft
    /// for this one, this node is not a candidate, its room already leaves
    /// enough and no fresh card/processor split is on offer, or nothing of the
    /// model fits beside the drafter — or with `SWARMLLM_DRAFTER_ROOM=0`, an
    /// A/B inside one binary.
    ///
    /// A cut, never a bound every rung keeps, and tried only where every peer
    /// is held to what it OFFERS: parallax's `CapacityBound::Everyone` rung and
    /// greedy's strict pass (`greedy_assign_beside`). Finding no route there,
    /// the planner runs as before — a drafter is worth layers, not a request.
    /// A relaxed rung holds a peer to what it could ever hold; the cut tried
    /// there handed a peer 34 layers it had not offered and lost the reply.
    /// Measured with a node holding no card, a
    /// Qwen3-30B-A3B split ran 2.68-2.99 tok/s with 28 layers here and no room
    /// for Qwen3-1.7B, 3.98-6.32 with fewer layers and the drafter beside them,
    /// and 2.45-2.78 with fewer layers alone (2026-10-14). The planner prices
    /// the target only, so the cut is not weighed against what the layers it
    /// moves cost elsewhere; the γ controller stops guessing where guesses do
    /// not pay (`dsd_controller::best_gamma_for_check`).
    fn candidates_leaving_room_for_the_drafter(
        &self,
        model_id: &ModelId,
        local_node_id: &NodeId,
        request_id: uuid::Uuid,
        candidates: &[NodeCandidate],
        prompt_tokens: Option<u32>,
    ) -> Option<Vec<NodeCandidate>> {
        use crate::model::auto_manage::vram::KvCharge;
        if !drafter_room_planned()
            || !self
                .shared_state
                .cfg()
                .inference
                .decentralized_spec_decoding
        {
            return None;
        }
        let local = candidates
            .iter()
            .position(|c| c.node_id == *local_node_id)?;
        let requester = crate::inference::pipeline::requester_for_override(
            self.shared_state.route_plan_override(request_id).as_ref(),
        );
        let Some(drafter) = engine_drafter_room_for(&self.shared_state, model_id) else {
            // No engine drafter for it — Qwen 3.5's families take none — so the
            // split's guesser is the BLOCK drafter beside its first segment,
            // loaded into that segment's worker (#481 (3)): the same cut, its
            // charge in bytes, priced against the plan without it as an engine
            // drafter's is (`the_plan_beside_the_drafter`), which prices a
            // plan leaving it no room at a token a round.
            let mb =
                crate::inference::pipeline::block_drafter_room_mb(&self.shared_state, model_id)?;
            let room = self
                .shared_state
                .model_process_pool
                .max_hostable_layers_beside_bytes(model_id, requester, mb)?;
            let cut = leaving_room_here(candidates, local, room, GuestIs::ToLoad)?;
            tracing::debug!(
                model = %model_id,
                block_drafter_mb = mb,
                room_for = ?cut[local].max_hostable_layers,
                room_without_it = ?candidates[local].max_hostable_layers,
                "Leaving room beside this node's first layers for the model's block drafter"
            );
            return Some(cut);
        };
        // A drafter already live where this node's layers are planned keeps
        // its memory: the room beside it, no reclaim, and a zero is a cut
        // (`max_hostable_layers_beside_live_guest`). Without it no cut was made
        // ("its memory is charged") while the target's own bound counted the
        // idle drafter as room, so a plain plan took the drafter's card at the
        // drafter's yield (gotcha #1340).
        if live_drafter_room() {
            if let Some(room) = self
                .shared_state
                .model_process_pool
                .max_hostable_layers_beside_live_guest(
                    model_id,
                    requester,
                    &drafter.model_id,
                    drafter.layer_range,
                )
            {
                let cut = leaving_room_here(candidates, local, room, GuestIs::Live)?;
                tracing::debug!(
                    model = %model_id,
                    drafter = %drafter.model_id,
                    room_for = ?cut[local].max_hostable_layers,
                    room_without_it = ?candidates[local].max_hostable_layers,
                    "Leaving the live drafter its memory beside this node's layers"
                );
                return Some(cut);
            }
        }
        // Room for THIS request's drafter cache, as its spawn will be charged
        // (#275): the prompt and a whole reply quantum — the reply's budget is
        // not known here, so never less than the spawn takes. A plan with no
        // prompt in hand leaves a typical conversation's.
        let kv = prompt_tokens.map_or(KvCharge::Typical, |p| {
            KvCharge::Conversation(crate::inference::model_worker::drafter_cache_positions(
                p as usize, None,
            ))
        });
        let room = self
            .shared_state
            .model_process_pool
            .max_hostable_layers_beside_guest(
                model_id,
                requester,
                &drafter.model_id,
                drafter.layer_range,
                kv,
            )?;
        // A recurrent target's engine drafter grows only its flow
        // (`DrafterUse::for_target`); where its plan cannot flow the n-gram
        // loop guesses with the BLOCK drafter beside the first segment. Room
        // is left for whichever needs more, so neither guesser is planned out
        // by the other's choice.
        let room =
            match crate::inference::pipeline::block_drafter_room_mb(&self.shared_state, model_id)
                .and_then(|mb| {
                    self.shared_state
                        .model_process_pool
                        .max_hostable_layers_beside_bytes(model_id, requester, mb)
                }) {
                Some(block_room) => room.min(block_room),
                None => room,
            };
        let cut = leaving_room_here(candidates, local, room, GuestIs::ToLoad)?;
        tracing::debug!(
            model = %model_id,
            drafter = %drafter.model_id,
            room_for = ?cut[local].max_hostable_layers,
            room_without_it = ?candidates[local].max_hostable_layers,
            fresh_run_withdrawn = ?candidates[local].fresh_run_layers,
            drafter_cache = ?kv,
            "Leaving room beside this node's layers for the drafter"
        );
        Some(cut)
    }

    /// Greedy layer assignment: cover all layers 0..num_layers using sorted candidates.
    ///
    /// Starting from layer 0, find the best candidate that covers at least
    /// the current layer, preferring those that cover the widest contiguous range.
    /// A single node may appear multiple times in the pipeline if it has
    /// non-contiguous layer ranges (e.g., layers [0,2) and [10,14)).
    ///
    /// Constraints:
    /// - The first segment (layer 0) must be assigned to a node with `can_be_first`
    ///   (has shard 0 for token_embd.weight)
    /// - The last segment (ending at num_layers) must be assigned to a node with
    ///   `can_be_last` (holds every part the model finishes on —
    ///   `split::parts_that_finish`: the last layer's and the output head's)
    /// - When `encrypted_pipeline` is true, both first AND last segments must be
    ///   the local (requesting) node — ensures no remote node sees plaintext.
    ///
    /// Each node's memory bound shapes the assignment where it can, and is
    /// dropped rather than refusing the request when it cannot.
    ///
    /// **Trying beats refusing here, and that is `parallax_assign`'s judgement
    /// too** — it logs "no route fits the peers' advertised memory — routing
    /// without that bound" and proceeds. A model whose holders' advertised
    /// memory admits no complete route is exactly the case a swarm exists for;
    /// answering slowly, or even failing on one segment, beats declining to
    /// try. So the bound shapes the assignment when it can and is dropped when
    /// it cannot, which is the difference between a preference and a gate.
    fn greedy_assign(
        &self,
        num_layers: u32,
        candidates: &[NodeCandidate],
        prompt_tokens: Option<u32>,
        encrypted_pipeline: bool,
        lead_here: bool,
        purpose: Purpose,
    ) -> Result<Vec<PipelineSegment>, SwarmError> {
        match self.greedy_assign_inner(
            num_layers,
            candidates,
            prompt_tokens,
            encrypted_pipeline,
            lead_here,
            true,
        ) {
            Ok(segments) => Ok(segments),
            Err(capped_err) => {
                // Only worth a second pass if a cap could have been what
                // stopped it; with no caps in play the two runs are identical.
                // A ceiling is a cap too: the second pass is the one that says
                // `SwarmShortOfMemory` when no holder could ever take a layer.
                if !candidates.iter().any(|c| {
                    c.max_hostable_layers.is_some() || c.max_hostable_layers_at_ceiling.is_some()
                }) || !purpose.may_pass_the_offers()
                {
                    return Err(capped_err);
                }
                route_info!(
                    purpose,
                    num_layers,
                    "DIAG: no greedy route fits the peers' advertised memory — \
                     routing without that bound, a holder may be overcommitted"
                );
                self.greedy_assign_inner(
                    num_layers,
                    candidates,
                    prompt_tokens,
                    encrypted_pipeline,
                    lead_here,
                    false,
                )
            }
        }
    }

    /// [`Self::greedy_assign`], first with every node held to its bound under
    /// [`Self::candidates_leaving_room_for_the_drafter`]'s cut (`beside_drafter`).
    /// That strict pass only: the cut moves layers onto peers, so it may spend
    /// only what they OFFER. The relaxed pass holds a peer to what it could
    /// ever hold — a gamble taken because there is no other plan, and the cut
    /// always has one. Tried there on the live swarm (#275), it handed a peer
    /// 34 layers where it offered fewer than 20; the peer refused for its
    /// conversation memory and the re-plan, that peer barred, lost the reply.
    #[allow(clippy::too_many_arguments)]
    fn greedy_assign_beside(
        &self,
        beside_drafter: Option<&[NodeCandidate]>,
        num_layers: u32,
        candidates: &[NodeCandidate],
        prompt_tokens: Option<u32>,
        encrypted_pipeline: bool,
        lead_here: bool,
        purpose: Purpose,
    ) -> Result<Vec<PipelineSegment>, SwarmError> {
        let strict = |c: &[NodeCandidate]| {
            self.greedy_assign_inner(
                num_layers,
                c,
                prompt_tokens,
                encrypted_pipeline,
                lead_here,
                true,
            )
        };
        if let Some((cut, Ok(room_plan))) = beside_drafter.map(|cut| (cut, strict(cut))) {
            // Priced against the strict pass without the cut, as the search
            // prices its own (#463) — never against the relaxed pass.
            let local_node_id = self.shared_state.identity.node_id();
            match the_plan_beside_the_drafter(
                room_plan,
                strict(candidates).ok(),
                cut,
                candidates,
                local_node_id,
                num_layers,
                prompt_tokens,
            ) {
                BesideTheDrafter::Room {
                    segments,
                    room_ms,
                    plain_ms,
                    plain_leaves_room,
                } => {
                    route_info!(
                        purpose,
                        num_layers,
                        room_plan_ms = ?room_ms,
                        plain_plan_ms = ?plain_ms,
                        plain_leaves_room = ?plain_leaves_room,
                        room_plan_runs_here =
                            segments.iter().any(|s| &s.node_id == local_node_id),
                        "Planned with room left beside this node's layers for the model that \
                         guesses ahead for them (greedy)"
                    );
                    return Ok(segments);
                }
                BesideTheDrafter::Plain {
                    segments,
                    room_ms,
                    plain_ms,
                    leaves_room,
                } => {
                    route_info!(
                        purpose,
                        num_layers,
                        room_plan_ms = room_ms,
                        plain_plan_ms = plain_ms,
                        plain_leaves_room = leaves_room,
                        "DIAG: the plan leaving room beside this node's layers for the model \
                         that guesses ahead for them costs more than the plan without that \
                         room — running the plan without it (greedy, #463)"
                    );
                    return Ok(segments);
                }
            }
        }
        self.greedy_assign(
            num_layers,
            candidates,
            prompt_tokens,
            encrypted_pipeline,
            lead_here,
            purpose,
        )
    }

    fn greedy_assign_inner(
        &self,
        num_layers: u32,
        candidates: &[NodeCandidate],
        prompt_tokens: Option<u32>,
        encrypted_pipeline: bool,
        lead_here: bool,
        respect_capacity: bool,
    ) -> Result<Vec<PipelineSegment>, SwarmError> {
        let mut segments = Vec::new();
        let mut current_layer = 0u32;
        let local_node_id = self.shared_state.identity.node_id();
        // **A memory bound is per NODE, not per segment**, and this loop can
        // return to a candidate it has already used — node A for 0..10, B for
        // 10..15, A again for 15..20. The cap below was applied fresh each
        // time, so a node capped at 36 could be handed 35 + 1 (gotcha #485).
        //
        // That is exactly the shape the #452 field report showed, and the DP
        // has guarded the same invariant since it was written ("a capped
        // candidate may appear at most ONCE"). This is the fallback beneath it,
        // which runs precisely when the model is awkward enough for the DP to
        // give up — so the guard was missing exactly where it was needed, the
        // same way the per-segment cap itself was until 2026-08-31.
        //
        // Decide-time accounting, the shape `find_standbys` and
        // `peer_vram_commitments` already use: what a plan has COMMITTED counts
        // against what the next segment may ask for.
        let mut assigned: std::collections::HashMap<NodeId, u32> = std::collections::HashMap::new();
        // What a node may be given in this pass: its advertised room, or once
        // that bound is relaxed, what a peer could ever hold — the same
        // ceiling `parallax::CapacityBound::PeersAtCeiling` holds the search
        // to. This node has no ceiling here: its loader decides, as before —
        // until it HAS decided, for this request, and then its bound stands on
        // every pass (`memory_refused_this_request`, #263).
        let cap_of = |c: &NodeCandidate| {
            c.within_ceiling(if respect_capacity || c.memory_refused_this_request {
                c.max_hostable_layers
            } else {
                None
            })
        };

        while current_layer < num_layers {
            let is_first_segment = current_layer == 0;

            // Find all (candidate, range) pairs that cover current_layer
            let mut options: Vec<(&NodeCandidate, (u32, u32))> = candidates
                .iter()
                .flat_map(|c| {
                    c.available_ranges
                        .iter()
                        .filter(|r| r.0 <= current_layer && r.1 > current_layer)
                        .map(move |r| (c, *r))
                })
                .collect();

            // Encrypted pipeline: first segment MUST be the local (requesting) node
            // so that token embedding happens locally (no remote sees raw tokens).
            if is_first_segment && encrypted_pipeline {
                let local_only: Vec<_> = options
                    .iter()
                    .filter(|(c, _)| c.node_id == *local_node_id && c.can_be_first)
                    .cloned()
                    .collect();
                if local_only.is_empty() {
                    // Fires when prompt privacy is on for a model whose first
                    // shard this node does not have — commonly because the
                    // setting was enabled while the shards were present and
                    // outlived them.
                    //
                    // This is its OWN error rather than a `PipelineError` for a
                    // reason: as the latter it was answered 500 "server_error"
                    // with the generic pipeline hint, which told the user a peer
                    // had gone offline and to try again. Nothing about retrying
                    // can help here — the setting and the shards on disk
                    // disagree until one of them changes.
                    let model = candidates
                        .first()
                        .map(|c| c.shard_id.model_id.0.as_str())
                        .unwrap_or("this model");
                    return Err(SwarmError::PromptPrivacyUnavailable {
                        model_id: model.to_string(),
                    });
                }
                options = local_only;
            }
            // First segment must be assigned to a node that can serve as first
            else if is_first_segment {
                let first_capable: Vec<_> = options
                    .iter()
                    .filter(|(c, _)| c.can_be_first)
                    .cloned()
                    .collect();
                if !first_capable.is_empty() {
                    options = first_capable;
                } else if lead_here {
                    // A request a peer delegated to us is led HERE or not at
                    // all: every peer's `can_be_first` is cleared for it, so an
                    // empty list means this node cannot take layer 0 itself.
                    // Falling through would read the requester's prompt to a
                    // peer it never chose; refusing costs nothing, because the
                    // requester then runs the same plan itself.
                    options.clear();
                }
                // If no can_be_first candidates, fall through (best-effort)

                // The prompt-trust bar. Layer 0 is where the prompt arrives in
                // the clear, and `trusted_with_the_plaintext_prompt` is the
                // same bar `route_shortest_path` puts on its source vertex and
                // `delegation_target` puts on a hand-off.
                //
                // It was applied on neither of the paths that reach here — a
                // node with `parallax_routing` off, or one whose search
                // returned `Err`. That second case is the sharp one: the bar
                // itself can CAUSE that `Err` by removing the only layer-0
                // source, so tightening the search increased how often the
                // unguarded path was taken and the docked peer got layer 0
                // anyway, by a longer road.
                //
                // Narrow-if-non-empty, the same shape as `with_room` below and
                // as the search's own stand-down: a confidentiality bar that
                // makes a routable request fail outright is worse than the
                // exposure it prevents, and greedy is the best-effort fallback
                // beneath a search that has already given up.
                let trusted: Vec<_> = options
                    .iter()
                    .filter(|(c, _)| trusted_with_the_plaintext_prompt(c, local_node_id))
                    .cloned()
                    .collect();
                if !trusted.is_empty() {
                    options = trusted;
                }
            }

            // Prefer a node that still has room, before any other preference:
            // one already given everything it can hold should not be picked
            // again while another candidate could take this layer. In the
            // bounded pass only a preference — if NOTHING has room left, the
            // options stand and the layer cap below fails the pass, which the
            // relaxed pass answers. That pass holds a peer to what it could
            // EVER hold, and there it is a wall: a layer no holder could ever
            // take is not handed to one of them to refuse (a tester's report,
            // 2026-10-07 — 46 of a 30B's 48 layers to a 16 GB machine).
            let with_room: Vec<_> = options
                .iter()
                .filter(|(c, _)| match cap_of(c) {
                    Some(cap) => {
                        cap.saturating_sub(assigned.get(&c.node_id).copied().unwrap_or(0)) > 0
                    }
                    // Unknown capacity never excludes — the standing
                    // contract of `max_hostable_layers`.
                    None => true,
                })
                .cloned()
                .collect();
            if !with_room.is_empty() {
                options = with_room;
            } else if !respect_capacity && !options.is_empty() {
                return Err(short_of_memory(candidates, num_layers, local_node_id));
            }

            // If this range could reach the end, prefer nodes that can be last.
            // But ALWAYS keep the local node as an option — distributed inference
            // should use locally-hosted shards first, forwarding the remainder.
            let any_reaches_end = options.iter().any(|(_, r)| r.1 >= num_layers);
            if any_reaches_end {
                // Encrypted pipeline: last segment MUST be the local node
                // so that token sampling happens locally (no remote sees output).
                if encrypted_pipeline {
                    let local_last: Vec<_> = options
                        .iter()
                        .filter(|(c, r)| {
                            c.node_id == *local_node_id && r.1 >= num_layers && c.can_be_last
                        })
                        .cloned()
                        .collect();
                    if !local_last.is_empty() {
                        options = local_last;
                    } else {
                        // Local node can't finish from this layer, but may have a later
                        // range that reaches the end (A→B→A bounce-back).
                        // Check if the local node has ANY range that finishes the model.
                        let local_can_finish_later = candidates.iter().any(|c| {
                            c.node_id == *local_node_id
                                && c.can_be_last
                                && c.available_ranges.iter().any(|r| r.1 >= num_layers)
                        });
                        if local_can_finish_later {
                            // Find where the local node's finishing range starts, and cap
                            // remote nodes to stop before that so A can take over.
                            let local_finish_start = candidates
                                .iter()
                                .filter(|c| c.node_id == *local_node_id)
                                .flat_map(|c| c.available_ranges.iter())
                                .filter(|r| r.1 >= num_layers)
                                .map(|r| r.0)
                                .min()
                                .unwrap_or(num_layers);
                            // Cap all remote options to end before the local finishing range
                            let capped: Vec<_> = options
                                .iter()
                                .map(|(c, r)| {
                                    if c.node_id != *local_node_id && r.1 > local_finish_start {
                                        (*c, (r.0, local_finish_start))
                                    } else {
                                        (*c, *r)
                                    }
                                })
                                .filter(|(_, r)| r.1 > r.0) // drop zero-width ranges
                                .collect();
                            if !capped.is_empty() {
                                options = capped;
                            } else {
                                return Err(prompt_privacy_needs_final_shard(candidates));
                            }
                        } else {
                            // Local node truly can't finish — no range reaches the end
                            let not_reaching_end: Vec<_> = options
                                .iter()
                                .filter(|(_, r)| r.1 < num_layers)
                                .cloned()
                                .collect();
                            if !not_reaching_end.is_empty() {
                                options = not_reaching_end;
                            } else {
                                return Err(prompt_privacy_needs_final_shard(candidates));
                            }
                        }
                    }
                } else {
                    let last_capable: Vec<_> = options
                        .iter()
                        .filter(|(c, r)| {
                            (r.1 >= num_layers && c.can_be_last) || c.node_id == *local_node_id
                        })
                        .cloned()
                        .collect();
                    if !last_capable.is_empty() {
                        options = last_capable;
                    }
                    // If no can_be_last candidates reach the end, let others that DON'T
                    // reach the end take over so a can_be_last node can finish later
                    else {
                        let not_reaching_end: Vec<_> = options
                            .iter()
                            .filter(|(c, r)| r.1 < num_layers || c.node_id == *local_node_id)
                            .cloned()
                            .collect();
                        if !not_reaching_end.is_empty() {
                            options = not_reaching_end;
                        }
                    }
                }
            }

            // Pick the best candidate: local first, then reachability tier,
            // then lowest estimated cost per layer covered.
            //
            // This replaced a lexicographic chain of local → coverage → load →
            // latency. Because `load` is a whole-request integer, it changed
            // more often than it tied, so latency was effectively never
            // reached: ONE in-flight request on a 4 ms LAN peer was enough to
            // hand the segment to a peer 100x further away. Coverage and
            // latency are not comparable quantities and cannot be ranked one
            // after the other — they have to be priced against each other,
            // which is what `estimated_cost_per_layer` does.
            let best = options
                .into_iter()
                .map(|(c, r)| {
                    let key = (
                        // Local always wins: its shards are already here and
                        // there is no network hop to price.
                        c.node_id != *local_node_id,
                        c.reach,
                        Self::estimated_cost_per_layer(
                            c,
                            r,
                            current_layer,
                            num_layers,
                            prompt_tokens,
                        ),
                        // Only reached on a genuine tie (e.g. two local ranges,
                        // which have identical zero-network cost). Wider is
                        // better, so negate for a min-comparison.
                        -((r.1 - current_layer) as i64),
                    );
                    (key, c, r)
                })
                .min_by(|(ka, _, _), (kb, _, _)| {
                    ka.0.cmp(&kb.0)
                        .then_with(|| ka.1.cmp(&kb.1))
                        .then_with(|| ka.2.partial_cmp(&kb.2).unwrap_or(std::cmp::Ordering::Equal))
                        .then_with(|| ka.3.cmp(&kb.3))
                })
                .map(|(_, c, r)| (c, r));

            match best {
                Some((candidate, range)) => {
                    // **Cap the span at what this node can actually hold.**
                    // Taking `range.1` outright asks a node for every layer it
                    // HAS, which is a different question from how many it can
                    // fit in memory at once — and for a model that fits nobody,
                    // one node declaring the whole range means one node being
                    // handed the whole model.
                    //
                    // Measured 2026-08-31 on the live swarm: a 6 GB card was
                    // assigned all 48 layers of an 8,571 MB model as a single
                    // segment and failed at segment 0, roughly one request in
                    // four. `parallax_assign` has honoured this cap since it
                    // was introduced; the greedy fallback beneath it never did,
                    // and the fallback runs precisely when the model is awkward
                    // enough for parallax to give up — so the guard was absent
                    // exactly where it was needed. Same shape as the prefill
                    // budget in `docs/invariants/scheduling.md` § "The units
                    // decide whether a forward is a prefill": enforced on the
                    // sophisticated path, missing from the crude one beneath it.
                    //
                    // `None` means UNKNOWN and must never exclude — an
                    // unreadable capability is not evidence a node is small
                    // (see [`max_hostable_layers`]). At least one layer always
                    // moves, or the loop cannot terminate.
                    let layer_end = match cap_of(candidate) {
                        Some(cap) => {
                            // What this node may still take, after everything
                            // this plan has already given it.
                            let already = assigned.get(&candidate.node_id).copied().unwrap_or(0);
                            let remaining = cap.saturating_sub(already);
                            if remaining == 0 {
                                // Nothing left, and the filter above already
                                // preferred anyone who had room — so no node
                                // can take this layer within its bound.
                                //
                                // FAIL rather than hand it over anyway. Giving
                                // it a layer regardless would not enforce the
                                // bound, it would only FRAGMENT the overage
                                // into one-layer segments and still exceed it,
                                // which is worse than both alternatives. The
                                // caller answers this by re-running at the
                                // holders' ceilings (`greedy_assign`), the same
                                // constrained-then-relaxed shape the DP uses,
                                // and the holder's own admission check is the
                                // backstop after that. At the ceilings there is
                                // nothing further to relax.
                                if !respect_capacity {
                                    return Err(short_of_memory(
                                        candidates,
                                        num_layers,
                                        local_node_id,
                                    ));
                                }
                                return Err(SwarmError::PipelineError(format!(
                                    "greedy: no node can take layer {current_layer} \
                                     within the memory it advertises"
                                )));
                            }
                            // Weighed as what the run loads: one ending the
                            // model is shorter by its output head (field report
                            // #039). At least one layer moves, as before.
                            let end = range.1.min(current_layer.saturating_add(remaining));
                            candidate
                                .furthest_end_in_bound(current_layer, end, remaining)
                                .max(current_layer + 1)
                        }
                        _ => range.1,
                    };
                    segments.push(PipelineSegment {
                        node_id: candidate.node_id.clone(),
                        shard_id: candidate.shard_id.clone(),
                        layer_range: (current_layer, layer_end),
                        fresh_slice: false,
                    });
                    *assigned.entry(candidate.node_id.clone()).or_insert(0) +=
                        layer_end.saturating_sub(current_layer);
                    current_layer = layer_end;
                }
                None => {
                    // Name the model and say what is missing. "No node available
                    // for layer 0" was reported (2026-08-10) against a model the
                    // node's own status called "loaded", which reads as a
                    // contradiction: loaded describes what was started, this
                    // describes who can serve the piece containing that layer
                    // right now, and nobody currently can.
                    let model = candidates
                        .first()
                        .map(|c| c.shard_id.model_id.0.as_str())
                        .unwrap_or("this model");
                    // How far the gap runs: the next layer any reachable
                    // candidate covers, or the end of the model if none does.
                    // Cheap — we are already holding the candidate list — and
                    // it turns "layer 35" into "layers 35-40", which is the
                    // difference between knowing something is missing and
                    // knowing what to go and fetch.
                    let resumes_at = candidates
                        .iter()
                        .flat_map(|c| c.available_ranges.iter())
                        .filter(|(a, b)| *b > current_layer && *a > current_layer)
                        .map(|(a, _)| *a)
                        .min()
                        .unwrap_or(num_layers);
                    return Err(SwarmError::ModelIncompleteInSwarm {
                        model_id: model.to_string(),
                        layer: current_layer,
                        span: crate::error::describe_missing_layers(current_layer, resumes_at),
                    });
                }
            }
        }

        Ok(segments)
    }

    /// Merge contiguous segments assigned to the same node into one segment.
    /// The assignment for a node that runs the whole model itself: one local
    /// segment and nobody else involved.
    ///
    /// No TP groups here — deliberately. When the local node already holds
    /// every layer, pulling a LAN peer into a tensor-parallel group can only
    /// make the request slower (2 × num_layers AllReduce round trips replacing
    /// compute we were about to do anyway) and adds a hard dependency on a peer
    /// we did not need. A peer that stalls then fails the whole request with an
    /// AllReduce timeout, even though this node could have answered alone. No
    /// standby for the same reason: there is no remote segment to fail over.
    fn local_only_assignment(
        &self,
        request_id: uuid::Uuid,
        local_node_id: &NodeId,
        local_cand: &NodeCandidate,
        num_layers: u32,
    ) -> PipelineAssignment {
        let segments = vec![PipelineSegment {
            node_id: local_node_id.clone(),
            shard_id: local_cand.shard_id.clone(),
            layer_range: (0, num_layers),
            fresh_slice: false,
        }];
        let terms = parallax::chain_cost_terms(
            &segments,
            std::slice::from_ref(local_cand),
            local_node_id,
            num_layers,
            None,
        );
        self.note_whole_pace(&segments, &terms, local_cand.forward_passes());
        PipelineAssignment {
            request_id,
            segments,
            standbys: vec![],
            tp_groups: vec![],
            supports_speculative: true,
        }
    }

    fn merge_contiguous(segments: Vec<PipelineSegment>) -> Vec<PipelineSegment> {
        let mut merged: Vec<PipelineSegment> = Vec::new();
        for seg in segments {
            if let Some(last) = merged.last_mut() {
                if last.node_id == seg.node_id && last.layer_range.1 == seg.layer_range.0 {
                    // Extend the previous segment
                    last.layer_range.1 = seg.layer_range.1;
                    continue;
                }
            }
            merged.push(seg);
        }
        merged
    }

    /// Detect tensor-parallel opportunities among LAN peers.
    ///
    /// For each pipeline segment, check if there are additional LAN peers that
    /// could serve the same layer range. If so, form a TensorParallelGroup
    /// containing the primary node plus LAN peers (up to 4 nodes per group).
    ///
    /// Tensor parallelism is only beneficial on LAN (<5ms latency) because the
    /// AllReduce communication between layers requires low latency.
    fn detect_tp_groups(
        &self,
        segments: &[PipelineSegment],
        candidates: &[NodeCandidate],
    ) -> Vec<TensorParallelGroup> {
        let local_id = self.shared_state.identity.node_id().clone();

        let mut groups = Vec::new();

        for segment in segments {
            // Only form TP groups for segments assigned to us (local node)
            if segment.node_id != local_id {
                continue;
            }

            // Find LAN peers that can serve the same layer range
            let mut tp_nodes = vec![local_id.clone()];

            for candidate in candidates {
                if candidate.node_id == local_id {
                    continue;
                }
                if tp_nodes.len() >= MAX_TP_GROUP_SIZE {
                    break;
                }

                // A group for the segment that reads the prompt takes only a
                // peer that may lead it: `can_be_first` is cleared for a
                // request a peer delegated to us (`lead_here`), whose prompt
                // the requester trusted to this node alone.
                if segment.layer_range.0 == 0 && !candidate.can_be_first {
                    continue;
                }

                // Must cover the same layer range
                let covers = candidate
                    .available_ranges
                    .iter()
                    .any(|r| r.0 <= segment.layer_range.0 && r.1 >= segment.layer_range.1);
                if !covers {
                    continue;
                }

                // Must be a LAN peer with low latency for AllReduce.
                // Accept peers that are either mDNS-discovered (is_lan_peer) or
                // whose PHYSICAL round trip is within `tp_max_latency_ms`.
                // `latency_ms` times a whole request-response exchange — two
                // round trips under V1 negotiation, one under V1Lazy — so it is
                // converted, never compared raw: a raw comparison let a peer
                // twice as far through the day V1Lazy halved the sample
                // (gotcha #742).
                let (is_lan, measured_latency) = self
                    .shared_state
                    .peer_registry
                    .get(&candidate.node_id)
                    .map(|p| (p.is_lan_peer, p.latency_ms))
                    .unwrap_or((false, None));
                let tp_max_ms = self.shared_state.cfg().inference.tp_max_latency_ms;
                let low_latency = measured_latency.is_some_and(|ms| {
                    crate::network::manager::physical_rtt_ms(ms as f32) <= tp_max_ms as f32
                });
                if !is_lan && !low_latency {
                    continue;
                }

                tp_nodes.push(candidate.node_id.clone());
            }

            // Need at least 2 nodes for tensor parallelism
            if tp_nodes.len() >= 2 {
                let shard_ids: Vec<_> = candidates
                    .iter()
                    .filter(|c| tp_nodes.contains(&c.node_id))
                    .map(|c| c.shard_id.clone())
                    .collect();

                tracing::info!(
                    layers = ?(segment.layer_range.0..segment.layer_range.1),
                    tp_size = tp_nodes.len(),
                    nodes = ?tp_nodes.iter().map(|n| n.to_string()).collect::<Vec<_>>(),
                    "Formed tensor-parallel group"
                );

                groups.push(TensorParallelGroup {
                    nodes: tp_nodes,
                    layer_range: segment.layer_range,
                    shard_ids,
                });
            }
        }

        groups
    }

    /// Produce a Parallax-style offline allocation recommendation for the
    /// given model. Snapshots the current peer registry + local node, derives
    /// per-peer layer capacity from known VRAM or capability signals, and
    /// runs the greedy multi-pipeline packer.
    ///
    /// Returns `None` when the manifest is missing or the cluster can't cover
    /// the model's layer count even once. Callers should treat the result as
    /// advisory — in v1 this is not auto-applied to `ShardRebalancer`.
    pub fn allocate_offline(
        &self,
        model_id: &crate::types::ModelId,
        max_pipelines: u32,
    ) -> Option<parallax_allocator::AllocationPlan> {
        let manifest = self.shared_state.model_registry.get_manifest(model_id)?;
        let num_layers = manifest.num_layers;
        if num_layers == 0 {
            return None;
        }
        let local_node_id = self.shared_state.identity.node_id();
        let off_card = self
            .shared_state
            .gguf_meta_for(model_id)
            .map_or(KeptOffTheCard::default(), |m| m.kept_off_the_card());

        let mut peers: Vec<parallax_allocator::PeerCapacity> = Vec::new();
        // Local node. If we have on-disk shards for this model, treat our
        // capacity as the union of their layer ranges; otherwise assume no
        // local capacity (Phase C won't recommend putting layers here).
        // Same derivation every peer uses for itself; without it a
        // processor-only node offered the allocator a zero, which it documents
        // as "unknown" and replaces with an average.
        let local_tps = crate::model::auto_manage::vram::node_tokens_per_sec_7b(
            self.shared_state.gpu_info.as_ref().map(|g| g.name.as_str()),
        )
        .unwrap_or(0.0);
        let local_layer_capacity = manifest_layer_capacity_for_local(&manifest, &self.shared_state);
        peers.push(parallax_allocator::PeerCapacity {
            node_id: local_node_id.clone(),
            layer_capacity: local_layer_capacity,
            tokens_per_sec: local_tps,
            latency_ms: 0,
        });

        for entry in self.shared_state.peer_registry.iter() {
            let peer = entry.value();
            let node_id = peer.node_id.clone();
            if &node_id == local_node_id {
                continue;
            }
            // Scheduler Liveness Oracle: peer_registry retains disconnected
            // peers (for reconnect attempts); allocate against currently
            // connected nodes only.
            //
            // Deliberately STRICTER than `gather_candidates`, which also admits
            // relay-reachable holders (NETWORKING_PLAN §4 Phase 1 tier). The two
            // answer different questions: this plans a capacity allocation we
            // intend to hold, and a plan built around an extra relay hop per
            // layer is a bad plan — whereas routing a single request through a
            // relay to the only holder of a shard is strictly better than
            // failing. So a relay-only peer is usable on demand but is not
            // allocated pipeline capacity.
            if !self.shared_state.connected_node_ids.contains(&node_id) {
                continue;
            }
            // Prefer VRAM when the peer has a GPU, else fall back to RAM —
            // the worker subprocess can host layers in either.
            let available_mb = peer
                .capability
                .as_ref()
                .map(|c| c.memory_for_model_layers_mb(&manifest.id.0))
                .unwrap_or(0);
            let available_bytes = available_mb.saturating_mul(1_048_576);
            let bytes_per_layer = weight_bytes_per_layer(
                &manifest,
                off_card,
                KvDevice::advertised(peer.capability.as_ref()).on_card,
            );
            // Plus what its processor takes beside its card, where it says.
            let beside = layers_beside_card(
                peer.capability.as_ref(),
                &manifest.id.0,
                weight_bytes_per_layer(&manifest, off_card, false),
                0,
                1.0,
            );
            let layer_capacity = (available_bytes.checked_div(bytes_per_layer).unwrap_or(0) as u32)
                .saturating_add(beside as u32);
            let tps = peer
                .capability
                .as_ref()
                .map(|c| c.est_tokens_per_sec_7b)
                .unwrap_or(0.0);
            // Priced as routing prices it (#616), never the last raw sample.
            let latency_ms = self.shared_state.priced_round_trip_ms(peer).unwrap_or(200);
            peers.push(parallax_allocator::PeerCapacity {
                node_id,
                layer_capacity,
                tokens_per_sec: tps,
                latency_ms,
            });
        }

        parallax_allocator::recommend_allocation(&peers, num_layers, max_pipelines)
    }

    /// Find standby (backup) nodes for each pipeline segment.
    fn find_standbys(
        &self,
        segments: &[PipelineSegment],
        candidates: &[NodeCandidate],
        prompt_tokens: Option<u32>,
        num_layers: u32,
        // The privacy shape of the plan these standbys back up. A standby is a
        // node that will be handed the segment's input on failover, so it needs
        // every check the primary needed — this parameter was simply absent,
        // and with it the two guarantees below.
        encrypted_pipeline: bool,
    ) -> Vec<PipelineSegment> {
        let mut standbys = Vec::new();

        let local_node_id = self.shared_state.identity.node_id();

        // What this plan has already asked of each node. Seeded with primary
        // duty, then grown as standbys are chosen, so the fourth segment's
        // standby search sees what the first three already committed. See
        // `standby_has_room`.
        let mut committed = primary_layer_commitments(segments, candidates, local_node_id);

        for segment in segments {
            // Collect all eligible standbys, then pick the local node first.
            // Preferring local prevents "no standby available" when a remote
            // primary returns an inference error — the local node can always
            // execute the segment if it has full coverage.
            let mut eligible: Vec<&NodeCandidate> = candidates
                .iter()
                .filter(|c| {
                    c.node_id != segment.node_id
                        && c.available_ranges
                            .iter()
                            .any(|r| r.0 <= segment.layer_range.0 && r.1 >= segment.layer_range.1)
                        // Holding the range is not being able to run it — and
                        // running it is what it loads, its ends' tables
                        // included (`width_in_bound`, field report #039), or
                        // for this node what it ADDS (`charge_in_bound`, #354).
                        && standby_has_room(
                            c.max_hostable_layers,
                            committed.get(&c.node_id).copied().unwrap_or(0),
                            c.charge_in_bound(segment.layer_range, local_node_id),
                        )
                        && standby_may_take(
                            c,
                            segment,
                            local_node_id,
                            num_layers,
                            encrypted_pipeline,
                        )
                })
                .collect();
            // For standby anti-affinity: prefer DIFFERENT regions from primary
            // so a regional outage doesn't kill both primary and standby.
            // Local node first (most reliable), then different-region, then by latency.
            let primary_region_score = candidates
                .iter()
                .find(|c| c.node_id == segment.node_id)
                .map(|c| c.region_score)
                .unwrap_or(0.7);
            eligible.sort_by(|a, b| {
                let la = u32::from(a.node_id != *local_node_id);
                let lb = u32::from(b.node_id != *local_node_id);
                // Anti-affinity: if primary is same-region (1.0), prefer standbys
                // with lower region_score (different region). If primary is distant,
                // prefer same-region standbys for faster failover.
                let region_cmp = if primary_region_score > 0.8 {
                    // Primary is same-region — prefer different-region standbys
                    a.region_score
                        .partial_cmp(&b.region_score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                } else {
                    // Primary is distant — prefer same-region standbys
                    b.region_score
                        .partial_cmp(&a.region_score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                };
                // Last tiebreak used to be raw `latency_ms`, i.e. whichever
                // node answered a health ping fastest. That is the wrong
                // question once the primary was chosen by a cost model: the
                // request that failed over is the SAME request, so the standby
                // has to be priced the same way, prompt length included.
                //
                // Ranking on ping alone routinely picked the slowest machine in
                // the swarm — nearness and speed are unrelated here, and the
                // measured spread is 0.37 to 20.45 tok/s. A long prompt
                // correctly steered to a graphics card would fail over to a
                // processor-only box and take minutes instead of seconds.
                //
                // Local-first and region anti-affinity still come first: a
                // standby is about surviving a failure, and those two answer
                // that. This only replaces the tiebreak among equals.
                let cost = |c: &NodeCandidate| {
                    parallax::vertex_cost(
                        c,
                        segment.layer_range,
                        local_node_id,
                        num_layers,
                        prompt_tokens,
                    )
                    .total()
                };
                la.cmp(&lb).then(region_cmp).then_with(|| {
                    cost(a)
                        .partial_cmp(&cost(b))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
            });
            if let Some(backup) = eligible.first() {
                // Decide-time accounting: this node is now on the hook for
                // these layers as far as the rest of this plan is concerned —
                // the charge it was admitted at.
                *committed.entry(backup.node_id.clone()).or_insert(0) +=
                    backup.charge_in_bound(segment.layer_range, local_node_id);
                standbys.push(PipelineSegment {
                    node_id: backup.node_id.clone(),
                    shard_id: backup.shard_id.clone(),
                    layer_range: segment.layer_range,
                    fresh_slice: false,
                });
                continue;
            }

            // Nobody holds the whole segment. Several nodes may still cover it
            // between them, and on a swarm of many small holders that is the
            // common shape — which is why a segment with no stand-in used to
            // end the reply where the swarm collectively could have replaced it
            // (`docs/FUTURE_WORK.md` #17).
            //
            // Each part is pushed as an ordinary standby entry, so nothing about
            // the assignment's shape changes and nothing crosses the wire
            // differently; `standby_cover_for` is what recognises them as a set.
            // Each part is filtered and charged exactly as a whole-range standby
            // is, so a node cannot be committed past its own bound by being used
            // for a piece of a segment rather than all of it.
            //
            // Greedy from the segment's start, taking the candidate that reaches
            // FURTHEST past the frontier: fewest hops, and each hop is a network
            // round trip on the token path. Assembled into a scratch list and
            // only committed if it reaches the end — a partial tiling is worse
            // than none, because a cover with a hole runs a reply through layers
            // that were never executed.
            let mut cover: Vec<PipelineSegment> = Vec::new();
            let mut charge: Vec<(NodeId, u32)> = Vec::new();
            let mut frontier = segment.layer_range.0;
            while frontier < segment.layer_range.1 {
                let best = candidates
                    .iter()
                    .filter(|c| c.node_id != segment.node_id)
                    .filter(|c| !cover.iter().any(|p| p.node_id == c.node_id))
                    .filter(|c| {
                        standby_may_take(c, segment, local_node_id, num_layers, encrypted_pipeline)
                    })
                    .filter_map(|c| {
                        // The furthest this candidate reaches past the frontier,
                        // from whichever of its ranges contains it.
                        let reach = c
                            .available_ranges
                            .iter()
                            .filter(|r| r.0 <= frontier && r.1 > frontier)
                            .map(|r| r.1)
                            .max()?
                            .min(segment.layer_range.1);
                        let part_charge = c.charge_in_bound((frontier, reach), local_node_id);
                        let already = committed.get(&c.node_id).copied().unwrap_or(0)
                            + charge
                                .iter()
                                .filter(|(n, _)| *n == c.node_id)
                                .map(|(_, l)| *l)
                                .sum::<u32>();
                        standby_has_room(c.max_hostable_layers, already, part_charge).then_some((
                            c,
                            reach,
                            part_charge,
                        ))
                    })
                    .max_by_key(|(_, reach, _)| *reach);
                let Some((c, reach, part_charge)) = best else {
                    cover.clear();
                    break;
                };
                cover.push(PipelineSegment {
                    node_id: c.node_id.clone(),
                    shard_id: c.shard_id.clone(),
                    layer_range: (frontier, reach),
                    fresh_slice: false,
                });
                charge.push((c.node_id.clone(), part_charge));
                frontier = reach;
            }
            if !cover.is_empty() {
                tracing::debug!(
                    segment = ?segment.layer_range,
                    parts = cover.len(),
                    nodes = ?cover.iter().map(|p| format!("{}[{}-{}]", p.node_id, p.layer_range.0, p.layer_range.1)).collect::<Vec<_>>(),
                    "DIAG: no single standby covers this segment — assembled one from several"
                );
                for (node, layers) in charge {
                    *committed.entry(node).or_insert(0) += layers;
                }
                standbys.extend(cover);
            }
        }

        tracing::debug!(
            segment_count = segments.len(),
            standby_count = standbys.len(),
            segments = ?segments.iter().map(|s| format!("{}:{}-{}", s.node_id, s.layer_range.0, s.layer_range.1)).collect::<Vec<_>>(),
            "DIAG: find_standbys complete"
        );

        standbys
    }
}

pub(crate) mod cached_prefix;
mod parallax;
pub mod parallax_allocator;
pub(crate) mod served_context;
pub(crate) use parallax::hop_one_way_ms;

/// Estimate how many layers the local node can reasonably host for `manifest`.
/// Uses the shards already on disk for this model as the primary signal — the
/// union of their GGUF tensor layer ranges — falling back to 0 when the node
/// holds none. This keeps Phase C's recommendations aligned with what the
/// local node is ACTUALLY ready to serve, rather than an aspirational VRAM
/// estimate.
fn manifest_layer_capacity_for_local(manifest: &ModelManifest, shared_state: &SharedState) -> u32 {
    let local_node = shared_state.identity.node_id();
    let mut shard_indices: Vec<u32> = Vec::new();
    for shard in &manifest.shards {
        let shard_id = ShardId {
            model_id: manifest.id.clone(),
            index: shard.index,
        };
        if shared_state
            .model_registry
            .shard_holders(&shard_id)
            .iter()
            .any(|n| n == local_node)
        {
            shard_indices.push(shard.index);
        }
    }
    let ranges =
        crate::inference::split::available_layer_ranges_from_manifest(manifest, &shard_indices);
    ranges
        .iter()
        .map(|(s, e)| (e - s) as u32)
        .sum::<u32>()
        .min(manifest.num_layers)
}

#[cfg(test)]
mod tests;
