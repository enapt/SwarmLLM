---
paths:
  - "src/inference/scheduler/**"
  - "src/inference/router/**"
  - "src/inference/pipeline/**"
  - "src/inference/segment_latency.rs"
  - "src/inference/prefetch.rs"
  - "src/inference/dsd_controller.rs"
  - "src/inference/draft_tree.rs"
  - "src/inference/trace.rs"
  - "src/inference/ngram_lookup.rs"
  - "src/inference/cancel.rs"
  - "src/inference/prefill_pacer.rs"
  - "src/inference/thermal.rs"
  - "src/inference/route_override.rs"
---

# Scheduling, routing and failover

Each heading is the rule; the evidence is in `docs/invariants/scheduling.md`. Read the pointed section before changing code a rule names.

## The component that will refuse must be asked while the plan can still change

Plan with **`ModelProcessPool::max_hostable_layers_for_planning`** (+ `held_layer_ranges_for_planning`), never `serves_on_cpu`; `None` means unknowable, not "no room".

→ `docs/invariants/scheduling.md` § "The component that will refuse must be asked while the plan can still change"

## A split leaves room for the model that guesses for it (2026-10-14, #275)

Plan with the bound cut to leave the drafter room (**`PipelineScheduler::candidates_leaving_room_for_the_drafter`**), only where every peer is held to what it offers; choose the drafter through the one `engine_drafter::chosen`.

→ `docs/invariants/scheduling.md` § "A split leaves room for the model that guesses for it"

## A layer is priced as the model it belongs to (2026-10-12, #250)

**`NodeCandidate::prior_ms_per_layer`** is the one prior from a stated speed; a measured figure is kept per (peer, model) (`peer_speed::ModelSpeed`); a peer's own timing is a floor, never a discount.

→ `docs/invariants/scheduling.md` § "A layer is priced as the model it belongs to"

## A whole model on one peer is handed over, never driven token by token (2026-09-27)

**`remote_generate::eligible` is the single answer to "does the hand-off take this plan"**; the n-gram loop stands aside for every plan it accepts.

→ `docs/invariants/scheduling.md` § "A whole model on one peer is handed over, never driven token by token (2026-09-27)"

## A node is ranked on warm work only — including this node (2026-09-27)

Rank on the warm coefficient only (`PeerSpeed::ranking_ms_per_layer`), ours too; price a prompt by **`ModelSpeed::prompt_ms_per_layer_token`**, per token never per byte; a hop's own report (`SharedState::note_hop_report`) never enters the ranking.

→ `docs/invariants/scheduling.md` § "A node is ranked on warm work only — including this node (2026-09-27)", § "A prompt is priced from warm forwards that carried enough to measure a rate", § "This node's whole run is priced from what it delivered"

## Room for more layers is not room for the layers already held

**`NodeCandidate::held_ranges` + `layers_it_would_add`** charge a local segment only the layers it would add, never its width.

→ `docs/invariants/scheduling.md` § "Room for more layers is not room for the layers already held (2026-09-24, #95)"

## A peer's range is weighed as what it loads (2026-10-26, #353)

Never count a peer's layers at the file's average: **`process_pool::RangeWeights::excess_layers`** weighs the output head and token table in every capacity check. A/B `SWARMLLM_PEER_RANGE_WEIGHTS=average`.

→ `docs/invariants/scheduling.md` § "A peer's range is weighed as what it loads"

## A plan that names this node for the whole model is a local generation

**`pipeline::local_generate::try_local_generate_fastpath`** runs a single-segment plan assigned here through `ModelProcessPool::generate`, never a `LayerForward` per token.

→ `docs/invariants/scheduling.md` § "A plan that names this node for the whole model is a local generation"

## A warm prompt is priced warm (2026-09-26)

**`scheduler::cached_prefix::plan_prompt`** prices a prompt warm; both routers read `NodeCandidate::prompt_tokens_held`. Use `NodeCapability::models_run_on_card`, never `gpu.is_some()`.

→ `docs/invariants/scheduling.md` § "A warm prompt is priced warm (2026-09-26)"

## The hand-off gate proposes; the priced search decides

The whole-model hand-off is taken only on `ProcessorRouteVerdict::NoComparison` or a failed route, never where the priced search compared and this node won.

→ `docs/invariants/scheduling.md` § "The hand-off gate proposes; the priced search decides"

## A peer that will read the plaintext prompt clears a trust bar, on every path that can assign it

`scheduler::trusted_with_the_plaintext_prompt` is the one bar, read by `delegation_target`, `route_shortest_path`, `greedy_assign_inner` and `standby_may_take`.

→ `docs/invariants/scheduling.md` § "A peer that will read the plaintext prompt clears a trust bar, on every path that can assign it"

## Prompt privacy embeds with the first segment's own loader, or refuses (2026-10-20, #316)

Under `SharedState::local_embedding_privacy`, **`PipelineExecutor::prompt_embedder`** embeds only where `segment_zero_may_leave_this_node`, else refuses with `EmbeddingPrivacyUnavailable`.

→ `docs/invariants/scheduling.md` § "Prompt privacy embeds the prompt with the first segment's own loader, or refuses"

## Trust is paid for work that was checked, and the check runs whenever the payment would

`router::spot_check::check_distributed_result` and `settle_participant_trust` run on every distributed result; never sample a check that gates a reward.

→ `docs/invariants/scheduling.md` § "Trust is paid for work that was checked, and the check runs whenever the payment would"

## An unmeasured candidate is priced pessimistically, never excluded

`priced_from_a_measurement` is one predicate: an unmeasured peer competes on the pessimistic `UNKNOWN_COMPUTE_MS` prior, never vetoed.

→ `docs/invariants/scheduling.md` § "An unmeasured candidate is priced pessimistically, never excluded"

## A gate named for a comparison must make it, and against a route that exists

**`pipeline_may_replace_processor_route` takes `RoutePrices`** and refuses a chain priced at or above the local processor.

→ `docs/invariants/scheduling.md` § "A gate named for a comparison must make it, and against a route that exists"

## A re-plan is warranted by a changed fact, never by a failed attempt

`SwarmError::LocalMemoryUnavailable` is the one local failure `should_retry_after` re-plans (after `SharedState::note_local_memory_refusal`); **`router::another_replan_is_due`** answers "may this request be planned again".

→ `docs/invariants/scheduling.md` § "A re-plan is warranted by a changed fact, never by a failed attempt"

## A holder's refusal is reported as what it was (2026-10-04, #218)

**`router::report_after_a_replan`** reports `SwarmShortOfMemory` or `HoldersDeclined`; ask `a_refusal_the_caller_should_hear`, never re-derive. A peer's refusal reaches the caller in our words (`PeerRefusal::in_our_words`).

→ `docs/invariants/scheduling.md` § "A holder's refusal is reported as what it was"

## The relaxation is scoped to the figures that are actually unreliable

**`parallax::CapacityBound`** is walked `Everyone` → `PeersAtFaceValue` → `PeersAtCeiling` → `LocalUnbounded`; no rung goes past `NodeCapability::model_memory_ceiling_mb` (clamped in `gather_candidates`).

→ `docs/invariants/scheduling.md` § "The relaxation is scoped to the figures that are actually unreliable"

## A result the peer sent and a result we made up are not the same delivery

`LayerResult::locally_constructed` (`#[serde(skip)]`) is false for anything that arrived over the network; `pipeline::local::wait_for_result` picks `SegmentOutcome::Returned` or `AbandonedLocally` by it.

→ `docs/invariants/scheduling.md` § "A result the peer sent and a result we made up are not the same delivery"

## Latency wants an average; capacity wants a maximum

`AckRttEstimator` (average) and `GoodputEstimator` (max) are opposite by design; **`ACK_OBSERVE_MAX_BYTES` and `GOODPUT_SAMPLE_MIN_BYTES` are the same number**.

→ `docs/invariants/scheduling.md` § "Latency wants an average; capacity wants a maximum"

## What a peer costs per VISIT is not what it costs per layer

`PeerSpeed::decode_terms` fits `fixed + slope × layers`; `NodeCandidate::observed_fixed_ms_per_visit` feeds `vertex_cost` with `observed_latency_ms_per_layer`. The fixed cost is not the round trip.

→ `docs/invariants/scheduling.md` § "What a peer costs per VISIT is not what it costs per layer"

## A whole hand-off is priced off our link, not by a split's round trips (2026-11-19)

Price a peer's whole-model vertex with no delegated figure by **`NodeCandidate::decode_figure_off_our_link`**, never by its split figure.

→ `docs/invariants/scheduling.md` § "A whole hand-off is priced off our link, not by a split's round trips"

## A reply is priced for no more passes than it may take (2026-10-18, #3)

**`NodeCandidate::forward_passes` is the single answer to "how many passes are the per-token costs charged for"**; never the bare `ASSUMED_FORWARD_PASSES`.

→ `docs/invariants/scheduling.md` § "A reply is priced for no more passes than it may take"

## A split is priced for the rounds it takes (2026-10-19, #3 (d))

**`NodeCandidate::rounds_entered` is the single answer to "how many rounds are a split segment's per-token costs charged for"**; only `PipelineExecutor::execute` counts rounds. A peer's `latency_ms` is a round trip charged once per pass → `docs/invariants/scheduling.md` § "An unmeasured peer is charged one round trip a pass". Bump `counted_as` where what a round counts changes. Figures are kept per tail AND head (#573): priced only via `parallax::priced_for_head`, recorded only via `SplitRounds::record_finished`, one switch `SplitHead::kept_apart` (A/B `SWARMLLM_YIELD_BY_HEAD=0`). A peer's range short of the whole model is entered where this node's held range ends (`held_here_ends`; A/B `SWARMLLM_CUT_AT_HELD_HERE=0`).

→ `docs/invariants/scheduling.md` § "A split is priced for the rounds it takes, not the tokens it writes"

## A forward the peer could not OPEN goes to it again, once the link is re-keyed

**`pipeline::local::wait_for_result` takes a REQUIRED `ResendOnRefusal`**; a chained forward passes `Never`, no second resend.

→ `docs/invariants/scheduling.md` § "A forward the peer could not open goes to it again, once the link is re-keyed"

## A reply whose machine failed mid-stream is CONTINUED from what its reader received (2026-10-08)

**`router::continuation_after` is the single answer** to "may a reply that already reached its reader go on after a failure"; the continued prompt is built only in `PipelineExecutor::build_prompt_with_header`.

→ `docs/invariants/scheduling.md` § "A reply whose machine failed mid-stream is continued"

## A reply under way is never moved to a machine that cannot continue it

`distributed::failover_can_restore_state(sequence_num)` is asked by `failover_segment` before looking for a stand-in; never a partial replay.

→ `docs/invariants/scheduling.md` § "A reply under way is never moved to a machine that cannot continue it"

## State that belongs to an ATTEMPT is keyed by the attempt, never by the request id (2026-09-28)

State scoped to one attempt (e.g. `engine_drafter::draft_key`) is keyed by the attempt, not the request id (#749).

→ `docs/invariants/scheduling.md` § "State that belongs to an attempt is keyed by the attempt, never by the request id (2026-09-28)"

## Speculation that does not pay steps aside — γ = 0 is an answer (2026-09-29)

**`dsd_controller::best_gamma_for_check` may choose zero guesses**; a new speculating path needs a way to stop guessing, and every check cost goes through `CheckCost::record`. A/B `SWARMLLM_LOCAL_GUESS_GAMMA=fixed`.

→ `docs/invariants/scheduling.md` § "Speculation that does not pay steps aside — γ = 0 is an answer (2026-09-29)"

## A failed request hands back the work it had already done

`SharedState::salvaged_replies` is handed back only by **`router::salvaged_reply_if_lost`**.

→ `docs/invariants/scheduling.md` § "A failed request hands back the work it had already done"

## What a peer HOLDS on disk and what it has LOADED are different facts

A peer's parts lists (`ShardAnnounce`) are disk, `resident_layers` memory; **`inference::scheduler::PeerResidency`** is the single reading, and silence is never "holding nothing".

→ `docs/invariants/scheduling.md` § "What a peer HOLDS on disk and what it has LOADED are different facts"

## A peer advertises the memory it will HONOUR, not the memory it has

**`NodeCapability::memory_for_model_layers_mb` is the single answer to "how much memory can this peer give a model's layers"**, asked for a model, of ONE copy: `capability_as_this_node_knows_it` (#484; A/B `SWARMLLM_OWN_USE_ROOM=0`). Price a range per device (`NodeCandidate::layers_by_device`), never one blended speed.

→ `docs/invariants/scheduling.md` § "A peer advertises the memory it will HONOUR" (#484), § "A range that runs partly on a card is priced per device", § "A peer that must load the model is weighed as its spawn weighs it", § "A node holding every layer that would run the model on its processor lets the priced search compete with its fast path" (the back-to-back pieces)

## A hand-off is priced as the shape it will be given, not as the whole model

**`inference::scheduler::delegated_shape_cost_ms`** is the one answer to "what does this request cost if that peer is given `layers_to_assign` of it".

→ `docs/invariants/scheduling.md`

## Delegation asks the same capacity bound routing does, and the retry it promises must exist

**`scheduler::delegation_target` gates on `max_hostable_layers`**, the bound `route_shortest_path` uses, and prices through `costs_more_than_staying_here`.

→ `docs/invariants/scheduling.md` § "Delegation asks the same capacity bound routing does, and the retry it promises must exist"

## A cap sized in units of the WORK is a ceiling on the product

**`inference::tensor_util::bytes_to_tensor` bounds its allocation by the PAYLOAD** and deliberately has no element-count ceiling.

→ `docs/invariants/scheduling.md` § "A cap sized in units of the WORK is a ceiling on the product"

## A model's geometry is learned in one place, and unknown must not be silent

**`SharedState::gguf_meta_for` is the only read of `gguf_meta`** (`the_model_geometry_is_read_through_one_accessor`); the admin `pipeline_plan` preview must not warm it.

→ `docs/invariants/scheduling.md` § "A model's geometry is learned in one place, and unknown must not be silent"

## Three consumers have now read `standbys.len()` as an answer it cannot give

Never read `standbys.len()` as an answer: ask `scheduler::standby_covers` (the one predicate behind `segments_without_standby` and `failover_segment`'s search), `standby_has_room` or `peer_segment_has_standby`.

→ `docs/invariants/scheduling.md` § "Three consumers have now read `standbys.len()` as an answer it cannot give", § "A count and an outcome that disagree are two different questions"

## A standby is a capacity commitment, not just a coverage claim

`scheduler::standby_has_room` asks whether a standby could run a range, beside `standby_covers`; every range is charged by **`NodeCandidate::charge_in_bound`**.

→ `docs/invariants/scheduling.md` § "A standby is a capacity commitment, not just a coverage claim"

## A stand-in may be SEVERAL nodes, and the segment count is then read live

**`scheduler::standby_cover_for` is the single answer to "what could take this range over"**; the segment count is read live (`the_pipelines_segment_count_is_never_cached_across_the_forward_loop`).

→ `docs/invariants/scheduling.md` § "A stand-in may be SEVERAL nodes, and the segment count is then read live"

## A wait on a peer's first answer allows for its load, on every path (2026-10-07)

**`pipeline::LoadAllowance` is the single answer to "may this peer first have to load the model"**, required in `remote_generate::first_token_timeout`.

→ `docs/invariants/scheduling.md` § "A wait on a peer's first answer allows for its load, on every path"

## A candidate that must first load the model is CHARGED for it (2026-10-07)

**`NodeCandidate::cold_load_ms(range)`** is the one formula, 0 on a request that explores (`YieldPrior::Explore`).

→ `docs/invariants/scheduling.md` § "A candidate that must first load the model is charged for it"

## A question's route is warmed while its owner types (2026-11-29, #516)

**`pipeline::prompt_admission::warm_the_route_ahead`** is the one warm-up beyond a model run whole here: the route preview's plan, this node's segments as the owner's, every planned peer through the existing 1-token `PromptAdmissionAsk`. A/B `SWARMLLM_ROUTE_PRELOAD=0`.

→ `docs/invariants/memory.md` § "A split's peers are asked about room before the pass too" (**The same question warms a route**)

## The units decide whether a forward is a prefill, not the byte count

**`inference::pipeline::local::PipelineExecutor::forward_is_prefill(activation_bytes, units)`** is the single answer to "is this forward doing a prefill?"; `SegmentBudget::is_prefill()` carries it.

→ `docs/invariants/scheduling.md`

## Inference Router Queue

**Every `active_count.fetch_sub(1)` on completion MUST also `queue_notify.notify_one()`** (four sites in `router/`); a path that skips it stalls the queue (gotcha #85).

→ `docs/invariants/scheduling.md` § "Inference Router Queue"

## Scheduler Liveness Oracle

`gather_candidates` filters on `connected_node_ids`, not `peer_registry`; tests inserting into `peer_registry` MUST also insert into `connected_node_ids` (gotcha #86).

→ `docs/invariants/scheduling.md` § "Scheduler Liveness Oracle"

## A peer's stated reason is the answer; do not substitute one of your own

**`pipeline::peer_error_from_result`** recovers a refusing peer's stated reason from its `LayerResult` (`finish_reason`, not `token_ids.is_empty()`); `every_holder_would_refuse` is asked before failing over.

→ `docs/invariants/scheduling.md` § "A peer's stated reason is the answer; do not substitute one of your own"

## A reply a PEER generated is finalised here, not taken as it arrives

**`inference::finalize_reply_text` is the single place reply text is finalised**; `PipelineExecutor::reply_stops` decides what stops end it.

→ `docs/invariants/scheduling.md` § "A reply a PEER generated is finalised here, not taken as it arrives"

## Every generator ends at a stop as it writes it, where the stop begins (2026-12-04, #544, #545)

**`inference::stop_reached`** is the one answer, asked as each piece is appended, by every generator; the completing token gives out its text before the stop. The guessing coordinators ask it in **`pipeline::PartialReply::take_tokens`** (both emit helpers, `stops` REQUIRED), which cuts the round after that token; `emit_streaming_batch` extends `generated` itself; a coordinator finishes through `emit_finish`, which names the stop; a spent budget never overwrites it (`pipeline::note_budget_spent`).

→ `docs/invariants/scheduling.md` § "A guessing coordinator ends at a stop as it writes it", § "Every generator ends at a stop where the stop begins"

## A prompt longer than ONE peer serves is that peer's limit, not the request's (2026-09-25)

**`error::longer_than_served` writes the refusal and `error::served_context_refusal` reads it**; the coordinator bars that peer and fails over (`SwarmError::LongerThanPeerServes`). Served: **`SharedState::peer_served_context`** (less once refused, 10 min, #598) via `scheduler::served_context` only (`/v1/models`; a COUNTED prompt is refused at once where no holder of a part serves it, planned off a short one, #590).

→ `docs/invariants/scheduling.md` § "A prompt longer than ONE peer serves"

## Single-source-of-truth helpers — Scheduling, routing and failover

One place per decision (`.claude/rules/architecture.md` § "One invariant, N paths"): `PipelineScheduler::local_speed_off_the_card`, `ModelProcessPool::serves_on_cpu` (→ § "A computer short of its card shares the rest"), `scheduler::weight_bytes_per_layer`, `inference::scheduler::delegation_target`, `inference::router::distributed_exec::failure_is_penalty_worthy`, `RequestTrace::finish_from` and `router::failure_worth_listing` (a reader who left is `Cancelled`; → § "A request its reader stopped is cancelled, not failed"). A node holding every layer lets the priced search compete with its fast path; a peer that went silent is barred from THIS request's retry, and the retry happens.

→ `docs/invariants/scheduling.md` § "Single-source-of-truth helpers — Scheduling, routing and failover"

## A peer that fails a model on every request is ejected from its plans (2026-10-02)

**`daemon::state::peer_outliers`**: two failures in a row (fed only by `record_peer_delivery`) eject a peer per model for a while; refusals are not failures.

→ `docs/invariants/scheduling.md` § "A peer that fails a model on every request is left out of its plans for a while (2026-10-02)"

## A split none of which is ours is LED by its head (2026-10-02)

**`remote_generate::delegation_eligible` is the single answer**; local work uses `pipeline::worker_requester`, never a hardcoded `Requester::Owner`. A head's decline is a fact about the head (`SharedState::peer_may_lead`).

→ `docs/invariants/scheduling.md` § "A split none of which is ours is LED by its head, never driven from here (2026-10-02)"

A requester guesses only where **`SharedState::head_takes_requester_guesses`** says so — the head advertises `features::REQUESTER_GUESSES` (bit 28, not in `ALL`) and its last reply of this model did not begin without ids (`declined_guesses`, A/B `SWARMLLM_GUESS_DECLINES=0`); a carried `swarm_route` needs `features::CARRIED_ROUTE` (bit 30); `remote_generate::features_a_head_needs` is the one answer.

→ `docs/invariants/scheduling.md` § "A requester guesses for the split its head leads"

## A split can check a TREE of guesses, and each row is checked only while it pays (2026-10-20, #134)

**`pipeline::tree_check_possible` is the one answer to "may this check carry a tree"**: every peer segment advertises `features::DRAFT_TREES` (bit 29, in `ALL`) and the tail walks; rows are chosen by cost (`draft_tree::worth_checking`), never a fixed size.

→ `docs/invariants/scheduling.md` § "A split checks a tree of guesses"

A block drafter's tree needs `features::BLOCK_TREES` (bit 46) of every peer.

→ `docs/invariants/inference.md` § "A recurrent layer reads a tree from each row's parent's state" (**The coordinator half**)

## A tree flows where trees are checked from the start (2026-10-22, #134 (b))

**`pipeline::dsd_flow::flow_possible`** is the one answer to "may this reply's tree flow" (every peer advertises `features::DRAFT_TREE_FLOW`, bit 31). Read a far computer's own time only through `dsd_flow::believed_served_ms`. A recurrent target guesses only in a flow (`dsd_flow::flows_with_the_walk`); a flow of one that FAILED holds its run (`dsd_flow::run_key`) off the flow for 10 min (`note_recurrent_flow_failed`, read only by `why_a_recurrent_flow_may_not_start`; A/B `SWARMLLM_FAILED_FLOW_HOLD=0`, #529). A refusal for ROOM halves the run's live rows first (`dsd_flow::note_flow_refused_for_room`, read off `error::refused_room_to_continue`; the hold only at `LIVE_LEAST`); a stale answer refused for room still fails the flow. A/B `SWARMLLM_FLOW_ROOM_CUT=0`, #530. A recurrent run keeps whichever of the flow and the n-gram loop WROTE faster on it (`dsd_flow::note_recurrent_pace` from both paths, `the_loop_takes_this_reply` asked LAST), never fixed by family; a losing flow is re-tried after `flow_retried_after` (doubling per loss); A/B `SWARMLLM_FLOW_BY_PACE=0`.

→ `docs/invariants/scheduling.md` § "A tree that flows" (On the REAL link: the knob sweep and the drafter table)

## A flowing split is cut where its flows balanced (2026-11-27, #504)

**`parallax::cut_for_the_flow`** applies `daemon::state::flow_balance::FlowBalances` after `route_each_tail` chose; the cap never decides the tail. A/B `SWARMLLM_FLOW_BALANCE=0`.

→ `docs/invariants/scheduling.md` § "A flowing split is cut where its flows balanced"

## A stream's chunk is as wide as it pays (2026-10-30, #374, #375)

**`dsd_stream::StreamWidth` chooses each chunk's width**, at most two (a new shape costs a card a capture). A/B `SWARMLLM_STREAM_WIDTH=fixed`.

→ `docs/invariants/scheduling.md` § "A chunk is as wide as it pays"

## A chain its head will lead is priced as its head leading it (2026-10-18, #3 (a))

**`parallax::chain_is_led_by_its_head` is the single answer to "is this chain priced as led by its head"**; `chain_cost_terms` prices the same way.

**A led chain is credited only the yield such chains were TIMED at here** (2026-11-29, #492): `NodeCandidate::led_passes` (← `SplitRounds::led_tokens_per_round`, measured only, no prior) for its compute and `led_hop_ms`; the asker times each delegated split's decode on ITS clock against `parallax::led_pass_ms` (`remote_generate::note_a_led_split`), never the head's report.

→ `docs/invariants/scheduling.md` § "A chain its head will lead is priced as its head leading it"
