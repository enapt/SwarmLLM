//! NETWORKING_PLAN Phase 1 — learned relay-route table + relay-side rate
//! limiting on the root `SharedState`.
//!
//! These back the application-level inference relay: a NAT'd node routes an
//! inference message through a mutually-reachable relay peer, and the two
//! endpoints learn a reverse route so replies and later turns flow back the
//! same way. The routing decision lives entirely in the NetworkManager's
//! directed-send path (`network/manager/commands.rs`) — daemon send code is
//! unchanged.

use std::time::{Duration, Instant};

use crate::types::NodeId;

/// How long a learned reverse route stays usable without being refreshed. A
/// route is refreshed every time another envelope arrives from that origin, so
/// an active session keeps it warm; this bounds staleness for an idle peer.
pub const RELAY_ROUTE_TTL_SECS: u64 = 300;

/// A model's writing speed ([`crate::daemon::SharedState::writing_speeds`]) is read off this
/// many of its last replies, each at least this many tokens long.
const SPEED_FROM_REPLIES: usize = 5;
const SPEED_TOKENS_AT_LEAST: u32 = 24;
/// Under this a reply was not seen being written: it arrived in one piece.
const LEAST_MS_A_TOKEN: f64 = 2.0;

/// Relay-side forward rate limit window.
pub const RELAY_FORWARD_WINDOW_SECS: u64 = 10;

/// Max messages one origin may push through us as a relay per window. Generous
/// enough for fast token streaming (~200 msg/s sustained), low enough to blunt
/// a flood. Phase 3 replaces this coarse cap with credit-metered relaying.
pub const RELAY_FORWARD_MAX_PER_WINDOW: u32 = 2000;

/// A learned route to a target that we cannot reach directly: send to
/// `relay_peer_bytes`, which forwards to the target. `target_node` is kept so
/// the send path can seal the inner message for the target's X25519 key.
#[derive(Clone, Debug)]
pub struct RelayRoute {
    pub relay_peer_bytes: Vec<u8>,
    pub target_node: NodeId,
    pub learned_at: Instant,
}

/// Sliding-window forward counter for one origin (relay side).
#[derive(Debug)]
pub struct RelayForwardCounter {
    pub count: u32,
    pub window_start: Instant,
}

/// Relay features a peer has *demonstrably* used by sending us a relayed message
/// addressed to us: a `RelayedTensor` proves `features::TENSOR_RELAY`, a
/// `RelayedEnvelope` proves `features::RELAY`. This is direct, first-hand proof
/// the peer speaks the protocol — stronger and fresher than the gossiped
/// `NodeCapability.features`, which has a cold-start window where our entry for
/// a relay-only peer is still `capability: None` (the capability-gossip handler
/// is update-only, so it can't populate an entry that didn't exist yet). Without
/// this proof the return path would refuse to relay a computed result back to a
/// coordinator that JUST relayed a forward to us, dropping the first result and
/// timing the request out until a capability-gossip round lands.
#[derive(Debug, Clone)]
pub struct RelayProvenFeatures {
    pub features: u64,
    pub proven_at: Instant,
}

/// What this node's memory refusals of one request measured — the fact a
/// re-plan needs to be a different plan (`SharedState::note_local_memory_refusal`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LocalMemoryRefusal {
    /// The fewest layers a LOAD refused to add (`take_layers_refused`).
    pub layers_refused: Option<u32>,
    /// The fewest of the plan's local layers the conversation memory held at
    /// the prompt's length (`take_layers_fitting`, #263).
    pub layers_fitting: Option<u32>,
}

impl LocalMemoryRefusal {
    /// A second refusal of the same request can only tighten the record: each
    /// figure keeps its fewest, and one a refusal did not measure is kept.
    pub fn tightened_by(self, later: Self) -> Self {
        let fewest = |a: Option<u32>, b: Option<u32>| match (a, b) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        Self {
            layers_refused: fewest(self.layers_refused, later.layers_refused),
            layers_fitting: fewest(self.layers_fitting, later.layers_fitting),
        }
    }
}

impl super::SharedState {
    /// Record that `origin` is reachable via the relay peer a `RelayedEnvelope`
    /// just arrived from. Keyed by `origin`'s peer-id bytes so the send path can
    /// look it up by the target peer bytes it already carries.
    pub fn learn_relay_route(&self, origin: &NodeId, relay_peer_bytes: Vec<u8>) {
        let Some(target_peer_id) = crate::network::transport::node_id_to_peer_id(origin) else {
            return;
        };
        let target_bytes = target_peer_id.to_bytes();
        // A route through the target itself is degenerate (and a self-route is
        // meaningless) — ignore both.
        if relay_peer_bytes == target_bytes {
            return;
        }
        self.relay_routes.insert(
            target_bytes,
            RelayRoute {
                relay_peer_bytes,
                target_node: origin.clone(),
                learned_at: Instant::now(),
            },
        );
    }

    /// Release every per-request entry a completed request leaves behind.
    ///
    /// `active_pipelines`, `active_traces` and `request_holder_blacklist` are
    /// keyed by request id and share one lifetime, so they are cleared together
    /// — five call sites removed all three by hand, and the invariant was held
    /// only by three adjacent lines and a comment saying so. Missing one is
    /// silent and unbounded: `active_traces` is the oracle behind
    /// `model_is_in_use`, so a stranded entry would refuse to delete that model
    /// for the daemon's lifetime, and the blacklist would keep barring a peer
    /// that was only ever meant to be skipped for one request.
    ///
    /// Does NOT touch the concurrency counter or the queue notify: those belong
    /// to the dispatch path that owns the slot, and the router requires the two
    /// to happen together (see `.claude/rules/architecture.md` § Inference
    /// Router Queue).
    pub fn release_request_state(&self, request_id: &uuid::Uuid) {
        self.active_pipelines.remove(request_id);
        self.active_traces.remove(request_id);
        self.request_holder_blacklist.remove(request_id);
        self.peer_vram_commitments.remove(request_id);
        self.local_memory_refusals.remove(request_id);
        self.peer_prompt_refusals.remove(request_id);
        self.request_peers.remove(request_id);
        // A refusal the router never took into its record (no re-plan followed).
        let _ = self.model_process_pool.take_layers_refused(*request_id);
        let _ = self.model_process_pool.take_layers_fitting(*request_id);
        self.planned_past_offered_memory.remove(request_id);
        self.route_plan_overrides.remove(request_id);
        self.salvaged_replies.remove(request_id);
        self.retained_activations.release(*request_id);
    }

    /// Keep what this attempt managed to generate before it failed.
    ///
    /// Called by the distributed pipeline at the moment it gives up, and only
    /// when tokens have actually been produced — an empty salvage is not a
    /// salvage, it is a failure wearing a 200, and the error it would replace
    /// carries the class, the hint and the peer attribution that a caller needs.
    ///
    /// A request can be executed twice (the router retries once), so the LONGER
    /// reply wins: both attempts describe the same prompt, and the one that got
    /// further is strictly the more useful answer. Nothing here decides whether
    /// the salvage is used — [`Self::take_salvaged_reply`] is asked that once
    /// the retry is over.
    pub fn note_salvaged_reply(
        &self,
        request_id: uuid::Uuid,
        output: crate::inference::router::InferenceOutput,
    ) {
        if output.content.is_empty() {
            return;
        }
        match self.salvaged_replies.entry(request_id) {
            dashmap::mapref::entry::Entry::Occupied(mut e) => {
                if output.content.len() > e.get().content.len() {
                    e.insert(output);
                }
            }
            dashmap::mapref::entry::Entry::Vacant(e) => {
                e.insert(output);
            }
        }
    }

    /// Take the partial reply a failed request left behind, if it left one.
    pub fn take_salvaged_reply(
        &self,
        request_id: uuid::Uuid,
    ) -> Option<crate::inference::router::InferenceOutput> {
        self.salvaged_replies.remove(&request_id).map(|(_, v)| v)
    }

    /// This node's own loader has refused to hold this model for this request.
    ///
    /// Recorded by the router before it re-plans, and consulted by the
    /// scheduler when it asks whether this node can hold every layer. It is the
    /// one thing that makes the re-plan produce a DIFFERENT answer: the live
    /// memory figures have not moved (admission refused before allocating
    /// anything), so without it the second plan is the first plan and the
    /// retry simply re-attempts the load that just failed.
    ///
    /// When the refusal came from a LOAD, the record also says how many layers
    /// the loader would not add (`ModelProcessPool::take_layers_refused`), and
    /// the re-plan holds this node below that in a split as well — "cannot run
    /// the whole model" alone barred nothing from a node holding PART of one,
    /// which was re-planned the very ranges it had refused (2026-10-07). The
    /// fewest across refusals is kept, so a second refusal can only tighten it.
    ///
    /// When the refusal came from the up-front admission of the prompt's
    /// conversation memory (`ModelProcessPool::admit_prompt`), the record says
    /// how many of the plan's local layers that memory held at this length
    /// (`take_layers_fitting`), and the re-plan holds this node's TOTAL layers
    /// to it — the weights were never the problem, so a cap on new ones would
    /// rebuild the plan that just failed (#263).
    pub fn note_local_memory_refusal(&self, request_id: uuid::Uuid) {
        let refused = LocalMemoryRefusal {
            layers_refused: self.model_process_pool.take_layers_refused(request_id),
            layers_fitting: self.model_process_pool.take_layers_fitting(request_id),
        };
        self.local_memory_refusals
            .entry(request_id)
            .and_modify(|kept| *kept = kept.tightened_by(refused))
            .or_insert(refused);
    }

    /// Has this node's loader already refused this request for memory?
    pub fn local_memory_refused_for_request(&self, request_id: uuid::Uuid) -> bool {
        self.local_memory_refusals.contains_key(&request_id)
    }

    /// The fewest layers this node's loader refused to ADD for this request, if
    /// a load refused it. `None` both when nothing was refused and when the
    /// refusal named no layer count (a conversation's memory, say) — ask
    /// [`Self::local_memory_refused_for_request`] for the first.
    pub fn local_layers_refused_for_request(&self, request_id: uuid::Uuid) -> Option<u32> {
        self.local_memory_refusals
            .get(&request_id)
            .and_then(|kept| kept.layers_refused)
    }

    /// The most layers of this request this node's conversation memory holds
    /// at its prompt's length, if the up-front admission refused it — a bound
    /// on ALL the layers a re-plan gives this node, held or not.
    pub fn local_layers_fitting_for_request(&self, request_id: uuid::Uuid) -> Option<u32> {
        self.local_memory_refusals
            .get(&request_id)
            .and_then(|kept| kept.layers_fitting)
    }

    /// Remember the peers an attempt at this request ran segments on.
    ///
    /// Accumulated across attempts — a retry may plan other peers, and the
    /// first attempt's still hold its cache — and read once, when the request
    /// is over (`take_request_peers`). Never this node.
    pub fn note_request_peers(
        &self,
        request_id: uuid::Uuid,
        peers: impl IntoIterator<Item = crate::types::NodeId>,
    ) {
        let me = self.identity.node_id();
        let mut entry = self.request_peers.entry(request_id).or_default();
        entry.extend(peers.into_iter().filter(|p| p != me));
    }

    /// Every peer this request ran segments on, taken: asked once, when the
    /// request is over.
    pub fn take_request_peers(&self, request_id: uuid::Uuid) -> Vec<crate::types::NodeId> {
        self.request_peers
            .remove(&request_id)
            .map(|(_, peers)| peers.into_iter().collect())
            .unwrap_or_default()
    }

    /// This request was planned past the memory its holders offer.
    ///
    /// The FIRST plan's figures are kept: a re-plan runs with a refusing holder
    /// barred, so its total describes fewer computers than hold the model.
    pub fn note_planned_past_offered_memory(
        &self,
        request_id: uuid::Uuid,
        offered: super::OfferedMemory,
    ) {
        self.planned_past_offered_memory
            .entry(request_id)
            .or_insert(offered);
    }

    /// Forget it: the plan it describes was dropped for another of the same
    /// request (`scheduler`'s second planning, #692), which writes its own.
    pub fn forget_planned_past_offered_memory(&self, request_id: uuid::Uuid) {
        self.planned_past_offered_memory.remove(&request_id);
    }

    /// What the holders offered, if this request was planned past it.
    pub fn planned_past_offered_memory(
        &self,
        request_id: uuid::Uuid,
    ) -> Option<super::OfferedMemory> {
        self.planned_past_offered_memory
            .get(&request_id)
            .map(|o| o.clone())
    }

    /// Record what this request has committed to each peer's graphics memory,
    /// replacing any earlier record for the same request.
    ///
    /// Replacement rather than accumulation is the point: a request can be
    /// assembled several times — the DHT grace loop retries, and so does the
    /// router — and only the latest plan is outstanding. Released by
    /// [`Self::release_request_state`] like every other per-request map.
    pub fn record_peer_vram_commitments(
        &self,
        request_id: uuid::Uuid,
        charges: Vec<(NodeId, u64)>,
    ) {
        if charges.is_empty() {
            self.peer_vram_commitments.remove(&request_id);
        } else {
            self.peer_vram_commitments.insert(request_id, charges);
        }
    }

    /// Graphics memory already committed to `peer` by OTHER in-flight requests,
    /// in MB.
    ///
    /// `excluding` is the request being scheduled right now. Without it a
    /// re-assembly of the same request would charge itself a second time and
    /// route around a peer over memory it had reserved for nobody but itself.
    pub fn committed_peer_vram_mb(&self, peer: &NodeId, excluding: uuid::Uuid) -> u64 {
        self.peer_vram_commitments
            .iter()
            .filter(|e| *e.key() != excluding)
            .flat_map(|e| e.value().clone())
            .filter(|(node, _)| node == peer)
            .map(|(_, mb)| mb)
            .sum()
    }

    /// Record a failed inference for the diagnostics ring buffer.
    ///
    /// Oldest-first eviction at [`super::MAX_RECENT_FAILURES`]. Best-effort: a
    /// poisoned lock is skipped rather than propagated, because losing a
    /// diagnostic record must never affect the request path.
    pub fn record_request_failure(&self, failure: super::RequestFailure) {
        if let Ok(mut buf) = self.recent_failures.lock() {
            if buf.len() >= super::MAX_RECENT_FAILURES {
                buf.pop_front();
            }
            buf.push_back(failure);
        }
    }

    /// Snapshot of recent failures, oldest first.
    pub fn recent_failures_snapshot(&self) -> Vec<super::RequestFailure> {
        self.recent_failures
            .lock()
            .map(|b| b.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// Close and publish the trace of a reply streamed HERE whose reader left
    /// after `shown` tokens. The local streams returned without either, so a
    /// reply its reader stopped was in no count and no log line (#724).
    pub fn publish_left_by_its_reader(
        &self,
        trace: &crate::inference::trace::RequestTrace,
        shown: u32,
    ) {
        trace.mark_finished(crate::inference::trace::Outcome::Cancelled, 0, shown);
        self.publish_request_trace(trace);
    }

    /// Emit a completed request's trace to every observability surface.
    ///
    /// Called once, from the router's completion arm. Writes the single
    /// greppable `DIAG: request complete` line and pushes the snapshot into the
    /// ring that `GET /api/admin/diagnostics` renders — the successful sibling
    /// of [`Self::record_request_failure`], which is what made "why did that
    /// break" answerable but left "why was that slow" unanswerable.
    pub fn publish_request_trace(&self, trace: &crate::inference::trace::RequestTrace) {
        // One request, one record: a fast-path request re-planned through the
        // router carries its trace there, and the router and the stream that
        // began it both reach this line for it. Asked here rather than of
        // either caller, so no path can count a request twice.
        if !trace.first_publication() {
            tracing::debug!(
                request_id = %trace.request_id,
                "request already published — not counted again"
            );
            return;
        }
        let snap = trace.snapshot();
        tracing::info!("DIAG: request complete {}", snap.log_line());

        // How long this model's replies run, for the price of the next one
        // (FUTURE_WORK #3 (b)). Here because every finished request passes
        // here, whatever route served it.
        if matches!(snap.outcome, crate::inference::trace::Outcome::Ok) {
            self.metrics
                .reply_lengths
                .record(&snap.model, snap.completion_tokens);
            self.note_own_whole_run(&snap);
        }

        // Prometheus. Fed from the same snapshot as the log line so a metric
        // can never disagree with what the logs say happened.
        *self
            .metrics
            .requests_by_route
            .entry((snap.route.as_str(), outcome_label(&snap.outcome)))
            .or_insert(0) += 1;

        // The grand total and the latency histogram live HERE, beside the
        // per-route counter, not in the callers.
        //
        // There are three call sites (the router's completion arm, the
        // distributed executor, and the OpenAI local-complete fast path).
        // `requests_by_route` was inside this function so every path fed it,
        // while the total and the latency samples were recorded *outside* at
        // one site only — so a scrape could show
        // `requests_by_route{local,ok} 1` next to `inference_requests_total 0`
        // and an empty histogram, for the same request. Reported 2026-07-30
        // as two separate findings ("a dead counter", "the histogram is never
        // populated"); they are one placement mistake.
        self.metrics
            .inference_requests_total
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if matches!(snap.outcome, crate::inference::trace::Outcome::Ok) {
            record_duration_sample(
                &self.metrics.inference_latency_samples,
                &self.metrics.inference_latency_total_count,
                &self.metrics.inference_latency_total_micros,
                snap.total_ms as f64 / 1000.0,
            );
        }
        if let Some(ms) = snap.ttft_ms {
            record_duration_sample(
                &self.metrics.ttft_samples,
                &self.metrics.ttft_total_count,
                &self.metrics.ttft_total_micros,
                ms as f64 / 1000.0,
            );
        }
        if let Some(ms) = snap.tpot_ms {
            record_duration_sample(
                &self.metrics.tpot_samples,
                &self.metrics.tpot_total_count,
                &self.metrics.tpot_total_micros,
                ms / 1000.0,
            );
        }

        // Hourly rollup. Persisted only when the hour rolls over — a redb
        // transaction per request would put disk I/O on the completion path.
        let now_ms = chrono::Utc::now().timestamp_millis().max(0) as u64;
        if self.perf_history.record(&snap, now_ms) {
            self.perf_history.persist(&self.db);
        }

        if let Ok(mut buf) = self.recent_traces.lock() {
            if buf.len() >= super::MAX_RECENT_TRACES {
                buf.pop_front();
            }
            buf.push_back(snap);
        }
    }

    /// What a reply this node generated WHOLE tells the planner of its own run
    /// (FUTURE_WORK #3 (j3)): its steady time a token over the model's layers,
    /// after the first token, its own guessing included — the unit a whole
    /// hand-off's reply is recorded in (`remote_generate::note_a_whole_reply`,
    /// `WorkKind::Delegated`), kept under this node's own id. Read back only
    /// for this node's whole-model vertex (`NodeCandidate::
    /// observed_delegated_ms_per_layer`), where the hand-off's figure prices a
    /// peer's.
    ///
    /// Without it a whole run here was priced from the static priors at one
    /// pass a token — the 14B's 22 card and 26 processor layers at ~4.2 tok/s —
    /// while it ran 11-15 with its drafter; no local sample priced it (a card
    /// node's are dropped where the request runs on its processor). On
    /// 2026-11-13 the 3060 in Australia slowed to 5.4 tok/s and all twelve
    /// requests of two arms still went to it, its measured 26-33 s beside this
    /// node's priced 28.8-30.0 s, where a run here took ~11-15 s. Here because
    /// every finished request passes here, whatever path served it; a first
    /// sample is the load's and is dropped as a cold one
    /// (`ModelSpeed::observe`). A/B `SWARMLLM_OWN_WHOLE_RUN_PRICE=0`: nothing
    /// recorded, so the run is priced from the priors as before.
    ///
    /// Prior art: Petals prices a server's own blocks from a synthetic
    /// benchmark run at startup and cached on disk per model, device and dtype
    /// (`server/throughput.py`, `get_server_throughput`, `throughput_v5.json`),
    /// never from real requests. Taken: a node's own figure feeds its routing.
    /// Not taken: a synthetic pass a token is the very figure this corrects,
    /// since the drafter's guesses are what a real reply here runs at; and the
    /// figure is not yet kept on disk, so it lasts 10 minutes past the last
    /// whole run (`RANKING_STALE_AFTER`).
    fn note_own_whole_run(&self, snap: &crate::inference::trace::TraceSnapshot) {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *OFF
            .get_or_init(|| std::env::var("SWARMLLM_OWN_WHOLE_RUN_PRICE").is_ok_and(|v| v == "0"))
        {
            return;
        }
        let [segment] = snap.segments.as_slice() else {
            return;
        };
        let model = crate::types::ModelId(snap.model.clone());
        let whole_here = snap.route == crate::inference::trace::Route::Local
            && segment.is_local
            && segment.layer_start == 0
            && segment.layer_end > 0
            && self
                .model_registry
                .get_manifest(&model)
                .is_some_and(|m| m.num_layers == segment.layer_end);
        let Some(per_token_ms) = snap
            .tpot_ms
            .filter(|ms| ms.is_finite() && *ms > 0.0 && snap.completion_tokens > 1)
        else {
            return;
        };
        if !whole_here {
            return;
        }
        self.record_peer_segment_latency(
            self.identity.node_id(),
            &model,
            super::peer_speed::WorkKind::Delegated,
            per_token_ms.round().max(1.0) as u64,
            segment.layer_end,
            0,
            None,
            true,
        );
    }

    /// Bar a holder from serving THIS request again.
    ///
    /// Pairs with [`Self::retract_shard_holder_claims_for_range`]: the retraction
    /// corrects our registry, this makes the correction stick for the retry even
    /// if the DHT re-advertises the holder in the meantime.
    pub fn blacklist_holder_for_request(&self, request_id: uuid::Uuid, holder: &NodeId) {
        self.request_holder_blacklist
            .entry(request_id)
            .or_default()
            .insert(holder.clone());
    }

    /// Give the request `to` what `from` learnt about who can serve it: the
    /// computers that turned it down, this node's own refusals and the caller's
    /// `swarm_route`. For a question asked on `from`'s behalf under an id of its
    /// own, which its asker then releases ([`Self::release_request_state`]).
    pub fn carry_refusals(&self, from: uuid::Uuid, to: uuid::Uuid) {
        fn carry<V: Clone>(
            map: &dashmap::DashMap<uuid::Uuid, V>,
            from: uuid::Uuid,
            to: uuid::Uuid,
        ) {
            // Copied out first: both ids may lie in one shard of the map.
            let known = map.get(&from).map(|v| v.clone());
            if let Some(known) = known {
                map.insert(to, known);
            }
        }
        carry(&self.request_holder_blacklist, from, to);
        carry(&self.local_memory_refusals, from, to);
        carry(&self.peer_prompt_refusals, from, to);
        carry(&self.route_plan_overrides, from, to);
    }

    /// Is this holder barred from serving `request_id`?
    pub fn holder_blacklisted_for_request(&self, request_id: uuid::Uuid, holder: &NodeId) -> bool {
        self.request_holder_blacklist
            .get(&request_id)
            .is_some_and(|s| s.contains(holder))
    }

    /// Record a caller's `swarm_route` instruction for this request.
    ///
    /// An override that asks for nothing is not stored, so the scheduler's
    /// lookup stays a miss on every ordinary request and the mechanism costs
    /// nothing when unused.
    pub fn note_route_plan_override(
        &self,
        request_id: uuid::Uuid,
        override_: crate::inference::route_override::RoutePlanOverride,
    ) {
        if override_.is_noop() {
            return;
        }
        self.route_plan_overrides.insert(request_id, override_);
    }

    /// The `swarm_route` instruction this request carried, if any.
    ///
    /// **The only read.** The scheduler asks once per candidate gather; a second
    /// reader deriving its own answer from the map is the shape
    /// `.claude/rules/architecture.md` § "One invariant, N paths" is about.
    pub fn route_plan_override(
        &self,
        request_id: uuid::Uuid,
    ) -> Option<crate::inference::route_override::RoutePlanOverride> {
        self.route_plan_overrides
            .get(&request_id)
            .map(|v| v.value().clone())
    }

    /// Retract a holder's claims over the layer span it was asked to serve.
    ///
    /// A segment can cover SEVERAL shards, and `PipelineSegment::shard_id` names
    /// only the first of them — so retracting that one id is wrong whenever the
    /// failure was in a later shard. Observed live 2026-07-26: a whole-model
    /// segment (layers 0..16) failed on `blk.10`, i.e. shard 2, and the
    /// single-id version retracted shard 0, which the holder genuinely had. That
    /// is the "pushes work off a healthy peer" failure this whole mechanism has
    /// to avoid.
    ///
    /// The honest scope is "you were asked for this span and reported missing
    /// data", so every shard of the model overlapping `layer_range` loses its
    /// claim. That is broader than strictly necessary — the holder may well have
    /// some of them — but it is safe in the direction that matters: the holder's
    /// own next `ShardAnnounce` re-asserts whatever it really has, so an
    /// over-broad retraction costs at most one announce interval of not routing
    /// there, whereas retracting the wrong shard leaves the bad claim in place
    /// and keeps failing.
    pub fn retract_shard_holder_claims_for_range(
        &self,
        model_id: &crate::types::ModelId,
        holder: &NodeId,
        layer_range: (u32, u32),
        reason: &str,
    ) {
        for shard_id in self
            .model_registry
            .shards_overlapping_layers(model_id, layer_range)
        {
            self.retract_shard_holder_claim(&shard_id, holder, reason);
        }
    }

    /// Drop ONE holder's claim on ONE shard.
    ///
    /// Prefer [`Self::retract_shard_holder_claims_for_range`] from a failure
    /// path: a segment usually covers several shards and the failing one is not
    /// necessarily the segment's first.
    ///
    /// Holder claims arrive by gossip, so our registry can outlive the truth. The
    /// claim is re-established the moment that peer announces the shard again, so
    /// an over-eager retraction is self-correcting, while a missed one keeps
    /// failing every request routed there until the next announcement.
    pub fn retract_shard_holder_claim(
        &self,
        shard_id: &crate::types::ShardId,
        holder: &NodeId,
        reason: &str,
    ) {
        // Never retract our own claim from a remote error: our local shard
        // inventory is ground truth, not something a peer's message can revise.
        if holder == self.identity.node_id() {
            return;
        }
        // Durable, not just for this request: the DHT keeps advertising this
        // holder for hours, and the merge that reads it cannot remove anyone —
        // so a retraction that is not remembered is undone within seconds and
        // every later request is routed here again (gotcha #364).
        self.model_registry.retract_shard_holder(shard_id, holder);
        let remaining = self.model_registry.shard_holders(shard_id).len();
        tracing::info!(
            model = %shard_id.model_id,
            shard = shard_id.index,
            holder = %holder,
            remaining_holders = remaining,
            reason,
            "Retracted stale shard-holder claim after a missing-shard error"
        );
        self.emit_activity(
            crate::daemon::state::ActivityEvent::new(
                "network",
                "shard_holder_retracted",
                format!(
                    "{} no longer has part {} of {} — re-routing",
                    &holder.to_string()[..8.min(holder.to_string().len())],
                    shard_id.index,
                    self.model_registry.display_name(&shard_id.model_id),
                ),
            )
            .with_model(shard_id.model_id.0.clone())
            .with_node(holder.to_string()),
        );
    }

    /// Attribute a segment's wall time and activation size to the in-flight
    /// trace, if one is registered. A no-op when the request has already
    /// finished or was never traced, so pipeline code can call it
    /// unconditionally without knowing whether tracing is active.
    pub fn record_segment_timing(
        &self,
        request_id: uuid::Uuid,
        segment_index: u16,
        forward: crate::inference::trace::SegmentForward,
    ) {
        if let Some(t) = self.active_traces.get(&request_id) {
            t.record_segment_timing(segment_index, forward);
        }
    }

    /// A plan's segments as a request's trace records them — the one builder,
    /// for a new plan (`distributed_exec`) and a stand-in's takeover alike.
    ///
    /// Region comes from the peer's voluntarily-declared
    /// `NodeCapability.region`. Transport is decided by whether we hold a
    /// DIRECT connection, not by whether the peer is relay-*capable*:
    /// `peer_reachable_via_relay` is an eligibility check that is true for any
    /// relay-capable peer, so using it labelled directly-connected LAN peers as
    /// `relayed` (observed live 2026-07-26 — a forward that demonstrably went
    /// straight out over LAN QUIC was reported as a relay hop).
    /// `connected_node_ids` is the authoritative direct-connection oracle and
    /// is what the scheduler itself filters on; a holder that got a segment
    /// without being in it is only reachable through the relay tier.
    pub fn trace_segments(
        &self,
        segments: &[crate::types::PipelineSegment],
    ) -> Vec<crate::inference::trace::SegmentTrace> {
        crate::inference::trace::segments_from_assignment(
            segments.iter(),
            self.identity.node_id(),
            |seg| {
                (
                    seg.node_id.clone(),
                    seg.layer_range.0,
                    seg.layer_range.1,
                    self.model_registry
                        .shards_spanned_by_segment(seg)
                        .into_iter()
                        .map(|s| s.index)
                        .collect(),
                    !self.connected_node_ids.contains(&seg.node_id),
                )
            },
            |node| {
                self.peer_registry
                    .get(node)
                    .and_then(|p| p.capability.as_ref().and_then(|c| c.region.clone()))
            },
        )
    }

    /// A stand-in took a segment of `request_id` over: the reply now finishes
    /// on `segments` (`RequestTrace::retake`, #302). A no-op without a live
    /// trace, as `record_segment_timing` is.
    pub fn note_route_retaken(
        &self,
        request_id: uuid::Uuid,
        segments: &[crate::types::PipelineSegment],
    ) {
        if let Some(t) = self.active_traces.get(&request_id) {
            t.retake(self.trace_segments(segments));
        }
    }

    /// A failover sent `request_id` to `node` (`RequestTrace::note_reached`,
    /// #302), before knowing whether it would answer.
    pub fn note_request_reached(&self, request_id: uuid::Uuid, node: &crate::types::NodeId) {
        if let Some(t) = self.active_traces.get(&request_id) {
            t.note_reached(node, node == self.identity.node_id());
        }
    }

    /// Record what the scheduler's cost model expected this route to cost, so
    /// the completion line can print it beside what it actually cost.
    ///
    /// Same shape as `record_segment_timing` above: a no-op when the request
    /// has no live trace, which is the case for the dashboard's route preview —
    /// it calls `assemble_pipeline_for` for a request that will never run, and
    /// must not leave a prediction behind for one that does.
    pub fn note_predicted_route_cost(
        &self,
        request_id: uuid::Uuid,
        predicted_ms: u32,
        assumed_forward_passes: u32,
        assumed_tokens_per_round: Option<f32>,
        terms: crate::inference::trace::PredictedTerms,
    ) {
        if let Some(t) = self.active_traces.get(&request_id) {
            t.note_predicted_cost(
                predicted_ms,
                assumed_forward_passes,
                assumed_tokens_per_round,
                terms,
            );
        }
    }

    /// Drop what an earlier plan of `request_id` predicted
    /// ([`Self::note_predicted_route_cost`]): a plan that keeps the request
    /// here records nothing, and its completion line would print the route it
    /// did not take. A no-op without a live trace.
    pub fn forget_predicted_route_cost(&self, request_id: uuid::Uuid) {
        if let Some(t) = self.active_traces.get(&request_id) {
            t.forget_predicted_cost();
        }
    }

    /// One round of the decode of a split `request_id` drives left for its
    /// first segment (`RequestTrace::note_decode_round`, FUTURE_WORK #3 (d)).
    /// A no-op without a live trace, as `record_segment_timing` is.
    pub fn note_decode_round(&self, request_id: uuid::Uuid) {
        self.note_decode_rounds(request_id, 1);
    }

    /// `rounds` rounds at once — the round trips a path whose forwards
    /// overlap waited, counted when it ends (`RequestTrace::
    /// note_decode_rounds`, `split_rounds::round_trips_waited`).
    pub fn note_decode_rounds(&self, request_id: uuid::Uuid, rounds: u32) {
        if rounds == 0 {
            return;
        }
        if let Some(t) = self.active_traces.get(&request_id) {
            t.note_decode_rounds(rounds);
        }
    }

    /// The decode rounds counted for `request_id` so far, every attempt;
    /// `None` without a live trace.
    /// The price of one more pass of `request_id`'s plan, where a chain its
    /// head leads (`RequestTrace::note_led_pass_price`, #492). A no-op without
    /// a live trace.
    pub fn note_led_pass_price(&self, request_id: uuid::Uuid, ms: Option<f32>) {
        if let Some(t) = self.active_traces.get(&request_id) {
            t.note_led_pass_price(ms);
        }
    }

    /// [`Self::note_led_pass_price`]'s figure, `None` without a live trace.
    pub fn led_pass_price_of(&self, request_id: uuid::Uuid) -> Option<f32> {
        self.active_traces
            .get(&request_id)
            .and_then(|t| t.led_pass_price())
    }

    pub fn decode_rounds_of(&self, request_id: uuid::Uuid) -> Option<u32> {
        self.active_traces
            .get(&request_id)
            .map(|t| t.decode_rounds())
    }

    /// Snapshot of recent request traces, oldest first.
    pub fn recent_traces_snapshot(&self) -> Vec<crate::inference::trace::TraceSnapshot> {
        self.recent_traces
            .lock()
            .map(|b| b.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// How fast each model lately WROTE for this computer's requests, tokens a
    /// second: the middle of its last [`SPEED_FROM_REPLIES`] replies long enough
    /// to time, the wait for the first token left out. What a reader picks a
    /// model by (#711); measured, so a model not asked since the start has none.
    pub fn writing_speeds(&self) -> std::collections::HashMap<String, f64> {
        writing_speeds_of(&self.recent_traces_snapshot())
    }

    /// Per-peer serving performance, worst first.
    ///
    /// Joins the three places peer speed is already known — the health-ping
    /// round trip, the per-layer EMA the Parallax router uses, and the
    /// segment-latency EWMA — into the single table an operator actually wants. Each
    /// existed before this; none was readable from outside the scheduler.
    ///
    /// Only peers that have actually served something appear: a row of dashes
    /// for every peer in the registry would bury the handful that matter.
    /// In-flight requests that have not produced a token yet, with what they
    /// are doing and how long is left.
    ///
    /// Only requests carrying a progress snapshot appear: one that is already
    /// streaming has TTFT and a token count, which say more than a phase label
    /// would. Sorted longest-running first — if a user is looking here at all,
    /// it is because something feels stuck, and that is the row they want.
    pub fn active_request_rows(&self) -> Vec<serde_json::Value> {
        let mut rows: Vec<(u64, serde_json::Value)> = self
            .active_traces
            .iter()
            .filter_map(|e| {
                let trace = e.value();
                let p = trace.progress()?;
                Some((
                    p.elapsed_ms,
                    serde_json::json!({
                        "request_id": trace.request_id.to_string(),
                        "model": trace.model,
                        "operation": trace.operation,
                        "phase": p.phase,
                        "done": p.done,
                        "total": p.total,
                        "percent": p.percent,
                        "eta_ms": p.eta_ms,
                        "elapsed_ms": p.elapsed_ms,
                    }),
                ))
            })
            .collect();
        rows.sort_by_key(|r| std::cmp::Reverse(r.0));
        rows.into_iter().map(|(_, v)| v).collect()
    }

    pub fn peer_performance_rows(&self) -> Vec<super::PeerPerformanceRow> {
        let latency: std::collections::HashMap<crate::types::NodeId, (f32, u32)> = self
            .metrics
            .segment_latency
            .latency_by_holder()
            .into_iter()
            .map(|(n, ewma, samples)| (n, (ewma, samples)))
            .collect();

        let mut ids: std::collections::HashSet<crate::types::NodeId> =
            latency.keys().cloned().collect();
        ids.extend(self.metrics.peer_speed.iter().map(|e| e.key().clone()));

        let mut rows: Vec<super::PeerPerformanceRow> = ids
            .into_iter()
            .map(|node| {
                let peer = self.peer_registry.get(&node);
                let (ewma_ms, samples) = latency
                    .get(&node)
                    .map(|(e, s)| (Some(*e), *s))
                    .unwrap_or((None, 0));
                let entry = self.metrics.peer_speed.get(&node);
                // The model this peer was measured on most recently: a row has
                // no model to ask about, and figures are kept per model (#250).
                let speed = entry.as_ref().and_then(|s| s.latest());
                super::PeerPerformanceRow {
                    node_id: node.to_string(),
                    rtt_ms: peer.as_ref().and_then(|p| p.latency_ms),
                    ms_per_layer: speed.as_ref().and_then(|s| s.ranking_ms_per_layer()),
                    // Reported per KB rather than per byte so the number is
                    // legible in a table instead of being all leading zeros.
                    prefill_ms_per_layer_kb: speed
                        .as_ref()
                        .and_then(|s| s.predict_ms(super::WorkKind::Prefill, 1, 1024)),
                    prefill_samples: speed.as_ref().map(|s| s.prefill_samples()).unwrap_or(0),
                    decode_samples: speed.as_ref().map(|s| s.decode_samples()).unwrap_or(0),
                    ewma_ms,
                    samples,
                    region: peer
                        .as_ref()
                        .and_then(|p| p.capability.as_ref().and_then(|c| c.region.clone())),
                }
            })
            .collect();

        // Slowest first: the reason to open this table is to find the drag.
        rows.sort_by(|a, b| {
            b.ewma_ms
                .unwrap_or(0.0)
                .total_cmp(&a.ewma_ms.unwrap_or(0.0))
        });
        rows
    }

    /// Whether this node should act as an application-level inference relay.
    ///
    /// The single source of truth for the relay-forwarder decision — the DHT
    /// relay-service registration, the `relay_capable` capability advertisement,
    /// the inbound forward gates and the circuit relay server must all agree,
    /// or peers route through a node that then refuses to forward. The circuit
    /// relay server also carries circuits for a computer that reached this
    /// node over its own network when this answers no ([`Self::relay_for_now`],
    /// #586); nothing else follows it there.
    ///
    /// Three ways to qualify:
    ///  - `--anchor` mode (a dedicated bootstrap/relay node),
    ///  - explicit `network.relay_forwarding = true` opt-in, or
    ///  - NETWORKING_PLAN Phase 3 auto-donation: the node is confirmed reachable
    ///    from the open internet AND has not opted out via
    ///    `network.relay_forwarding_auto = false` AND does not hold back on a
    ///    metered connection (`metered_hold_now`, #277) — donated, not asked
    ///    for, like a download nobody asked for.
    ///
    /// None of them while `network.enable_relay` is off: the owner's word that
    /// this node relays for nobody, whose relay server is then not built — so
    /// it advertises no relay, registers none and forwards no messages either
    /// (security review 2, 2026-12-12: before, it still advertised one whose
    /// every reservation it refused).
    ///
    /// The settings are read LIVE: Settings writes `relay_forwarding_auto`
    /// into the live config, and until 2026-10-15 this read the boot snapshot,
    /// so turning donation off in Settings showed "off" and changed nothing
    /// until a restart (#281's shape).
    ///
    /// The auto path exists because Phase 3's "any public node can opt in as a
    /// relay" was previously only a config flag that nothing ever set, so the
    /// swarm's entire relay capacity was whichever nodes ran `--anchor` — a
    /// single point of failure and a hard throughput ceiling for every NAT'd
    /// pair.
    pub fn relay_forwarding_enabled(&self) -> bool {
        let cfg = self.cfg();
        if !cfg.network.enable_relay {
            return false;
        }
        if self.config.node.anchor_mode || cfg.network.relay_forwarding {
            return true;
        }
        cfg.network.relay_forwarding_auto
            && self
                .publicly_reachable
                .load(std::sync::atomic::Ordering::Relaxed)
            && !self.metered_hold_now()
    }

    /// Who the circuit relay server carries circuits for NOW (#586) — the one
    /// answer its limiters and the liveness tick read
    /// (`network::relay::RelayAdmission`). Everyone while
    /// [`Self::relay_forwarding_enabled`]; otherwise, while the owner lets
    /// this node relay automatically and its connection is not metered, a
    /// computer that reached it over its own network
    /// (`network::relay::reached_over_its_own_network`) — the one place a
    /// computer behind NAT is any use as a relay. Nothing else changes with
    /// it: the node advertises no relay, registers none and forwards no
    /// messages for others (`relay_forwarding_enabled` still answers those).
    /// Nobody while `network.enable_relay` is off — the setting that names the
    /// circuit relay server, which libp2p builds whatever it says
    /// (`behaviour::build_behaviour`), so its limiters are what turn it off
    /// (security review, 2026-12-12); `relay_forwarding_enabled` reads it too.
    pub fn relay_for_now(&self) -> crate::network::relay::RelayFor {
        use crate::network::relay::RelayFor;
        if !self.cfg().network.enable_relay {
            RelayFor::Nobody
        } else if self.relay_forwarding_enabled() {
            RelayFor::Everyone
        } else if self.cfg().network.relay_forwarding_auto && !self.metered_hold_now() {
            RelayFor::ItsOwnNetwork
        } else {
            RelayFor::Nobody
        }
    }

    /// Whether some of this node's traffic is other computers' passing
    /// through, as every status surface shows it (`relaying_for_others`):
    /// relaying for everyone ([`Self::relay_forwarding_enabled`], messages
    /// included), or carrying a circuit while it relays for its own network
    /// (#586). The owner sees it whenever it uses their upload.
    pub fn relaying_for_others_now(&self) -> bool {
        self.relay_forwarding_enabled()
            || (self.relay_for_now() == crate::network::relay::RelayFor::ItsOwnNetwork
                && !self.active_relay_circuits.is_empty())
    }

    /// Whether other computers can connect to this one directly and, if not,
    /// what UPnP found in the way — the dashboard's advice
    /// (`frontend/js/components/ui.js`, `netstatus.reach_fix_*`), on every
    /// stats surface (`GET /api/admin/stats`, the WebSocket tick,
    /// `GET /v1/status`). `direct` is `publicly_reachable`'s answer; `upnp` is
    /// only the cause (`network::manager::UpnpVerdict`). The ports are the
    /// boot snapshot's: the listeners are bound once, at start.
    pub fn reachability_json(&self) -> serde_json::Value {
        let udp_port = self.config.node.listen_port;
        serde_json::json!({
            "direct": self
                .publicly_reachable
                .load(std::sync::atomic::Ordering::Relaxed),
            "upnp": self.metrics.upnp_verdict.lock().key(),
            "udp_port": udp_port,
            "tcp_port": crate::network::manager::p2p_tcp_port(udp_port),
        })
    }

    /// Whether inference for `node` can be routed through an application-level
    /// relay, even though we hold no libp2p connection to it.
    ///
    /// NETWORKING_PLAN §4 Phase 1 calls for the router to prefer
    /// `direct → relayed-through-a-relay → fail`, via a "reachable-via-relay"
    /// tier in the scheduler "so a NAT'd holder is still usable". Without it the
    /// scheduler filtered purely on `connected_node_ids` (populated only by a
    /// libp2p Identify), so the app-relay could only ever *substitute* the data
    /// path for a peer we were already connected to — it could never make an
    /// unconnectable peer usable, which is the case it exists for.
    ///
    /// A peer qualifies when it speaks the relay protocol AND we can name a
    /// relay that reaches it:
    ///  - a **fresh learned route** (it has already relayed to us — definitive,
    ///    since the route was observed working), or
    ///  - a relay it advertises a reservation with (`relay_reservations`) that
    ///    we are also connected to — the forward is then guaranteed to land.
    ///
    /// Conservative by construction: an unknown peer, a peer with no relay
    /// feature, or one sharing no relay with us returns false, so this only ever
    /// *adds* candidates that have a concrete path.
    pub fn peer_reachable_via_relay(&self, node: &NodeId) -> bool {
        use crate::types::features;

        let Some(info) = self.peer_registry.get(node) else {
            return false;
        };

        // Must be able to decode a relayed envelope. Gossiped capability first,
        // then the proof recorded when it actually relayed something to us
        // (covers the cold-start window before capability gossip lands).
        let advertises = info
            .capability
            .as_ref()
            .is_some_and(|c| features::supports(c.features, features::RELAY));
        if !advertises && !self.relay_feature_proven(node, features::RELAY) {
            return false;
        }

        // A route we have already seen work.
        if let Some(bytes) = info.peer_id_bytes.as_deref() {
            if self.relay_route_for_peer(bytes).is_some() {
                return true;
            }
        }

        // Otherwise: does the target share a relay with us? Its advertised
        // reservations, intersected with the relays we are connected to.
        let Some(reservations) = info
            .capability
            .as_ref()
            .map(|c| c.relay_reservations.clone())
        else {
            return false;
        };
        drop(info);

        reservations.iter().any(|relay| {
            self.connected_node_ids.contains(relay)
                && self
                    .peer_registry
                    .get(relay)
                    .and_then(|p| p.capability.as_ref().map(|c| c.relay_capable))
                    .unwrap_or(false)
        })
    }

    /// Fresh learned relay route for a target peer (by peer-id bytes), or None
    /// if unknown or expired.
    pub fn relay_route_for_peer(&self, target_peer_bytes: &[u8]) -> Option<RelayRoute> {
        let entry = self.relay_routes.get(target_peer_bytes)?;
        if entry.learned_at.elapsed() > Duration::from_secs(RELAY_ROUTE_TTL_SECS) {
            return None;
        }
        Some(entry.clone())
    }

    /// Relay-side rate check: is `origin` under its forward budget for the
    /// current window? Increments the counter when it returns true.
    pub fn relay_forward_allowed(&self, origin_peer_bytes: &[u8]) -> bool {
        let now = Instant::now();
        let window = Duration::from_secs(RELAY_FORWARD_WINDOW_SECS);
        let mut entry = self
            .relay_forward_counters
            .entry(origin_peer_bytes.to_vec())
            .or_insert(RelayForwardCounter {
                count: 0,
                window_start: now,
            });
        if now.duration_since(entry.window_start) > window {
            entry.count = 0;
            entry.window_start = now;
        }
        if entry.count >= RELAY_FORWARD_MAX_PER_WINDOW {
            return false;
        }
        entry.count += 1;
        true
    }

    /// Record that `peer` has demonstrably used relay `features` (it sent us a
    /// relayed message addressed to us). ORs the newly-proven bits into any
    /// existing proof and refreshes the timestamp, so an active relay session
    /// keeps the proof warm. Cheap direct proof that sidesteps the capability-
    /// gossip cold-start window on the relay send path's feature gates.
    pub fn record_relay_proven_features(&self, peer: &NodeId, features: u64) {
        let now = Instant::now();
        self.relay_proven_features
            .entry(peer.clone())
            .and_modify(|e| {
                e.features |= features;
                e.proven_at = now;
            })
            .or_insert(RelayProvenFeatures {
                features,
                proven_at: now,
            });
    }

    /// Whether `peer` has proven support for ALL of `needed` within the freshness
    /// window (same TTL as a learned route — an active relay session re-proves it
    /// on every inbound message, so it never goes stale mid-session). Lets the
    /// relay send path trust a peer that just relayed to us even before its
    /// capability gossip arrives.
    pub fn relay_feature_proven(&self, peer: &NodeId, needed: u64) -> bool {
        self.relay_proven_features
            .get(peer)
            .filter(|e| e.proven_at.elapsed() <= Duration::from_secs(RELAY_ROUTE_TTL_SECS))
            .is_some_and(|e| crate::types::features::supports(e.features, needed))
    }

    /// Sweep expired relay routes + idle forward counters + stale proven-feature
    /// proofs. Wired to the HealthMonitor tick so all three maps stay bounded
    /// under peer churn.
    pub fn sweep_stale_relay_state(&self) {
        let route_ttl = Duration::from_secs(RELAY_ROUTE_TTL_SECS);
        self.relay_routes
            .retain(|_, r| r.learned_at.elapsed() <= route_ttl);
        let counter_ttl = Duration::from_secs(RELAY_FORWARD_WINDOW_SECS * 2);
        self.relay_forward_counters
            .retain(|_, c| c.window_start.elapsed() <= counter_ttl);
        self.relay_proven_features
            .retain(|_, e| e.proven_at.elapsed() <= route_ttl);
    }
}

/// Static label for an outcome. Keeps the Prometheus label set closed —
/// `Outcome::Error` carries a variant name that is bounded, but the label
/// itself collapses to "error" so the series count stays at routes × 4.
/// [`crate::daemon::SharedState::writing_speeds`] over `traces`, oldest first.
fn writing_speeds_of(
    traces: &[crate::inference::trace::TraceSnapshot],
) -> std::collections::HashMap<String, f64> {
    let mut by_model = std::collections::HashMap::<String, Vec<f64>>::new();
    for t in traces.iter().rev() {
        let ms = t.tpot_ms.filter(|ms| *ms >= LEAST_MS_A_TOKEN);
        let (Some(ms), true) = (ms, t.completion_tokens >= SPEED_TOKENS_AT_LEAST) else {
            continue;
        };
        let timed = by_model.entry(t.model.clone()).or_default();
        if timed.len() < SPEED_FROM_REPLIES {
            timed.push(1000.0 / ms);
        }
    }
    by_model
        .into_iter()
        .map(|(model, mut speeds)| {
            speeds.sort_by(f64::total_cmp);
            let middle = speeds[speeds.len() / 2];
            (model, middle)
        })
        .collect()
}

fn outcome_label(outcome: &crate::inference::trace::Outcome) -> &'static str {
    use crate::inference::trace::Outcome as O;
    match outcome {
        O::Pending => "pending",
        O::Ok => "ok",
        O::Error(_) => "error",
        O::Cancelled => "cancelled",
    }
}

/// Push a duration into a bounded ring plus its monotonic counters.
///
/// The ring is age- and size-bounded and supplies the bucket distribution; the
/// atomics supply `_count`/`_sum`, which MUST never fall or Prometheus'
/// `rate()`/`increase()` break when the ring wraps (R105).
fn record_duration_sample(
    ring: &std::sync::RwLock<std::collections::VecDeque<(Instant, f64)>>,
    count: &std::sync::atomic::AtomicU64,
    micros: &std::sync::atomic::AtomicU64,
    secs: f64,
) {
    use std::sync::atomic::Ordering;
    count.fetch_add(1, Ordering::Relaxed);
    micros.fetch_add((secs * 1_000_000.0).round() as u64, Ordering::Relaxed);
    if let Ok(mut ring) = ring.write() {
        // Compared by AGE: `now - MAX_AGE` panics on Windows for the first ten
        // minutes after the machine starts (an `Instant` there is time since
        // boot), and this runs on every request that succeeds.
        let now = Instant::now();
        while ring.front().is_some_and(|(t, _)| {
            now.duration_since(*t) > crate::api::metrics::LATENCY_SAMPLE_MAX_AGE
        }) {
            ring.pop_front();
        }
        if ring.len() >= 1000 {
            ring.pop_front();
        }
        ring.push_back((Instant::now(), secs));
    }
}

/// How much of a request this node served for a peer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServeKind {
    /// One segment of a multi-segment pipeline — we computed a layer range and
    /// handed the activations on. Counts as a forward, not as a request.
    Segment,
    /// The whole decode, start to finish, via the remote-generate fast path.
    /// This is what serving a peer looks like when one machine holds the model,
    /// so it counts as BOTH a request served and a forward.
    WholeRequest,
}

/// One unit of inference work performed for a peer.
///
/// A struct rather than positional arguments so a call site reads as a
/// description of the work, and so adding a dimension later does not silently
/// reorder anything at the two sites that build it.
#[derive(Clone, Debug)]
pub struct PeerServe {
    pub kind: ServeKind,
    /// Which request, model and layers it was, and for whom: what the owner is
    /// shown of it (`state::work_for_others`, #748). Required, so no path can
    /// be counted and stay invisible.
    pub job: super::WorkAsked,
    /// How far this took the request.
    pub moved: super::Moved,
    pub elapsed_ms: u64,
    /// Activation bytes sent back. The fast path streams tokens instead, so it
    /// passes 0.
    pub activation_bytes: u64,
    /// Tokens to bill for. Clamped here — see `MAX_CREDITABLE_TOKENS`.
    pub tokens: u32,
}

/// Ceiling on the tokens a single serve can bill for.
///
/// SEC: the requester chooses the token count on the `LayerForward` path, so
/// without a cap `token_count = u32::MAX` mints ~43B credits on the serving
/// node at the next flush. 8192 covers any realistic single forward — model
/// context lengths reach 32K-128K but those arrive as several forwards.
const MAX_CREDITABLE_TOKENS: u32 = 8192;

impl super::SharedState {
    /// Record inference work this node performed **for a peer** — the single
    /// place serving is counted and paid.
    ///
    /// Every path that does work for someone else funnels through here:
    /// `dispatch::layer_forward` (a pipeline segment) and
    /// `dispatch::remote_generate` (the whole decode). That is deliberate.
    /// These counters and the credit earn used to live in
    /// `track_forward_participation`, which only the segment path called, so a
    /// node serving through the fast path — the common case, since it is how a
    /// machine holding a whole model answers a peer — reported serving nothing
    /// and was paid nothing, while the requester was still debited. Measured
    /// 2026-08-09: a cross-node request cost the requester 430 credits and
    /// moved neither counter nor the balance on the node that did the work.
    ///
    /// So: do NOT count or bill serving at a call site. A new serving path that
    /// forgets to call this is invisible and unpaid, which is exactly the
    /// failure this consolidation exists to make impossible.
    ///
    /// Conversely, work this node does for *itself* — its own chat, its own
    /// segment inside a pipeline it coordinates — must NOT come through here.
    /// The dashboard promises "requests your computer handled for others" and
    /// "earns credits"; counting local work there told a user who only ever
    /// talks to themselves that they were serving the swarm.
    ///
    /// Relaxed atomics: these are counters read by a scrape, and this sits on
    /// the per-decode-step hot path of a serving node.
    pub fn record_peer_serve(&self, work: PeerServe) {
        use std::sync::atomic::Ordering::Relaxed;
        let m = &self.metrics;
        self.peer_work_moves(
            &work.job,
            work.moved,
            std::time::Duration::from_millis(work.elapsed_ms),
        );
        let layers = work.job.layers.1.saturating_sub(work.job.layers.0);
        m.segments_served.fetch_add(1, Relaxed);
        m.layers_served.fetch_add(u64::from(layers), Relaxed);
        m.segment_serve_micros
            .fetch_add(work.elapsed_ms * 1000, Relaxed);
        m.segment_bytes_out
            .fetch_add(work.activation_bytes, Relaxed);

        // Both kinds are a forward computed for someone else; only the fast
        // path completed a whole request.
        m.forwards_served_atomic.fetch_add(1, Relaxed);
        if work.kind == ServeKind::WholeRequest {
            m.requests_served_atomic.fetch_add(1, Relaxed);
        }

        // What the machine actually produced for other people. Counted before
        // the billing clamp, because this is a description of the work, not a
        // price for it.
        m.tokens_served.fetch_add(u64::from(work.tokens), Relaxed);

        let tokens = work.tokens.clamp(1, MAX_CREDITABLE_TOKENS) as i64;
        let earned = crate::credit::ledger::RATE_INFERENCE_SERVE.saturating_mul(tokens);
        self.credits.pending_credit_earn.fetch_add(earned, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A peer's request for the first `layers` layers of a model.
    fn work_of(layers: u32) -> crate::daemon::state::WorkAsked {
        crate::daemon::state::WorkAsked {
            request_id: uuid::Uuid::from_u128(u128::from(layers)),
            model_id: crate::types::ModelId("m".into()),
            layers: (0, layers),
            of_layers: 28,
            part: crate::daemon::state::PartServed::Layers,
            asked_by: None,
        }
    }

    /// Build a SharedState for relay-tier tests.
    #[cfg(test)]
    fn test_state(config: crate::config::Config) -> std::sync::Arc<crate::daemon::SharedState> {
        use crate::identity::Identity;
        use crate::inference::executor::ModelExecutor;
        use crate::storage::db::Database;
        use tokio::sync::Mutex;

        let identity = Identity::generate();
        let temp = tempfile::tempdir().unwrap();
        let db = Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(Mutex::new(ModelExecutor::new()));
        let (state, _, _) = crate::daemon::SharedState::new(config, identity, db, executor, None);
        state
    }

    /// A retraction must scope to the shards the holder was actually asked to
    /// serve. Retracting `segment.shard_id` alone dropped shard 0 for a failure
    /// in shard 2 (observed live 2026-07-26) — the wrong claim, leaving the bad
    /// one in place while penalising a shard the holder really had.
    #[test]
    fn retraction_scopes_to_the_shards_overlapping_the_failed_span() {
        let state = test_state(crate::config::Config::default());
        let model_id = crate::types::ModelId("m".to_string());
        let holder = crate::types::NodeId([9u8; 32]);

        // Three shards: 0..10, 10..16, 16..24.
        let shards: Vec<crate::types::ShardInfo> = [(0u32, 0u32, 10u32), (1, 10, 16), (2, 16, 24)]
            .iter()
            .map(|&(index, a, b)| crate::types::ShardInfo {
                index,
                layer_range: (a, b),
                size_bytes: 1u64,
                hash: [0u8; 32],
                tensors: vec![],
            })
            .collect();
        let manifest = crate::types::ModelManifest {
            id: model_id.clone(),
            name: "m".into(),
            architecture: crate::types::ModelArchitecture::Llama,
            num_layers: 24,
            num_params_billions: 1.0,
            quantization: crate::types::Quantization::Q4KM,
            total_size_bytes: 3,
            shard_count: 3,
            shards: shards.clone(),
            tokenizer_hash: [0u8; 32],
            manifest_hash: [0u8; 32],
            publisher: holder.clone(),
            publish_date: chrono::Utc::now(),
            license: String::new(),
            mmproj: None,
            context_length: None,
            header: None,
        };
        state.model_registry.register_manifest(manifest);
        for s in &shards {
            state.model_registry.record_shard_holder(
                crate::types::ShardId {
                    model_id: model_id.clone(),
                    index: s.index,
                },
                holder.clone(),
            );
        }

        // Failure serving layers 10..16 → only shard 1 overlaps.
        state.retract_shard_holder_claims_for_range(&model_id, &holder, (10, 16), "test");

        let held = |idx: u32| {
            state
                .model_registry
                .shard_holders(&crate::types::ShardId {
                    model_id: model_id.clone(),
                    index: idx,
                })
                .contains(&holder)
        };
        assert!(held(0), "shard 0 does not overlap 10..16 — must be kept");
        assert!(!held(1), "shard 1 overlaps 10..16 — must be retracted");
        assert!(held(2), "shard 2 does not overlap 10..16 — must be kept");
    }

    /// Retraction alone is futile — the DHT re-advertises the holder and the
    /// retry picks it again. The blacklist is what makes a retry change the
    /// outcome, and it is scoped per request so one bad data point cannot ban a
    /// peer globally.
    #[test]
    fn blacklist_is_scoped_to_one_request() {
        let state = test_state(crate::config::Config::default());
        let holder = crate::types::NodeId([7u8; 32]);
        let a = uuid::Uuid::new_v4();
        let b = uuid::Uuid::new_v4();

        state.blacklist_holder_for_request(a, &holder);

        assert!(state.holder_blacklisted_for_request(a, &holder));
        assert!(
            !state.holder_blacklisted_for_request(b, &holder),
            "a different request must not inherit the ban"
        );
        let other = crate::types::NodeId([8u8; 32]);
        assert!(
            !state.holder_blacklisted_for_request(a, &other),
            "only the failing holder is barred"
        );

        // Cleanup mirrors active_traces; after removal the peer is usable again.
        state.request_holder_blacklist.remove(&a);
        assert!(!state.holder_blacklisted_for_request(a, &holder));
    }

    /// A peer's advertised free memory is up to 30 s old, so the scheduler has
    /// to remember what it has already booked onto that peer — and must not
    /// count the request it is scheduling right now against itself.
    #[test]
    fn a_peers_booked_memory_is_counted_once_and_released_with_the_request() {
        let state = test_state(crate::config::Config::default());
        let peer = crate::types::NodeId([3u8; 32]);
        let other_peer = crate::types::NodeId([4u8; 32]);
        let a = uuid::Uuid::new_v4();
        let b = uuid::Uuid::new_v4();

        state.record_peer_vram_commitments(a, vec![(peer.clone(), 2_000)]);
        state.record_peer_vram_commitments(b, vec![(peer.clone(), 1_500)]);

        // Scheduling B sees A's booking and not its own — charging itself twice
        // would route around memory it had reserved for nobody but itself.
        assert_eq!(state.committed_peer_vram_mb(&peer, b), 2_000);
        assert_eq!(state.committed_peer_vram_mb(&peer, a), 1_500);
        // A third request sees both.
        assert_eq!(
            state.committed_peer_vram_mb(&peer, uuid::Uuid::new_v4()),
            3_500
        );
        // Bookings are per peer.
        assert_eq!(state.committed_peer_vram_mb(&other_peer, a), 0);

        // Re-assembling a request REPLACES its booking rather than adding to
        // it: only the latest plan is outstanding.
        state.record_peer_vram_commitments(a, vec![(peer.clone(), 500)]);
        assert_eq!(state.committed_peer_vram_mb(&peer, b), 500);

        // And the booking has the same lifetime as every other per-request map.
        state.release_request_state(&a);
        assert_eq!(state.committed_peer_vram_mb(&peer, b), 0);
    }

    /// Our own inventory is ground truth; a peer's error must never revise it.
    #[test]
    fn retraction_never_drops_our_own_claim() {
        let state = test_state(crate::config::Config::default());
        let model_id = crate::types::ModelId("m".to_string());
        let me = state.identity.node_id().clone();
        let shard_id = crate::types::ShardId {
            model_id: model_id.clone(),
            index: 0,
        };
        state
            .model_registry
            .record_shard_holder(shard_id.clone(), me.clone());

        state.retract_shard_holder_claim(&shard_id, &me, "test");

        assert!(
            state.model_registry.shard_holders(&shard_id).contains(&me),
            "a remote error must not retract our own local shard claim"
        );
    }

    /// Insert a peer with the given capability into the registry.
    #[cfg(test)]
    fn insert_peer(
        state: &crate::daemon::SharedState,
        node: &crate::types::NodeId,
        capability: Option<crate::types::NodeCapability>,
    ) {
        use crate::types::PeerInfo;
        state.peer_registry.insert(
            node.clone(),
            PeerInfo {
                node_id: node.clone(),
                addresses: vec![],
                capability,
                last_seen: chrono::Utc::now(),
                latency_ms: Some(50),
                trust_score: 0.5,
                peer_id_bytes: None,
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: false,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );
    }

    #[cfg(test)]
    fn capability_with(
        features: u64,
        relay_capable: bool,
        reservations: Vec<crate::types::NodeId>,
    ) -> crate::types::NodeCapability {
        crate::types::NodeCapability {
            issued_at_ms: 0,
            inference_held_because: None,
            coord: None,
            node_id: crate::types::NodeId([0u8; 32]),
            gpu: None,
            cpu: None,
            ram_total_mb: 0,
            ram_available_mb: 0,
            ram_model_budget_mb: None,
            ram_room_stood_mb: None,
            host_asked: None,
            apple_graphics: None,
            disk_available_mb: 0,
            bandwidth_mbps: 0.0,
            hosted_shards: Default::default(),
            max_contribution: crate::types::ContributionLevel::Moderate,
            part_upload_mbps: None,
            home_parts_unlimited: false,
            uptime_seconds: 0,
            version: String::new(),
            region: None,
            est_tokens_per_sec_7b: 0.0,
            os: None,
            observed_latencies: vec![],
            relay_capable,
            protocol_version: 0,
            features,
            features_more: Default::default(),
            relay_reservations: reservations,
            anchor_mode: false,
            can_serve_inference: true,
            auto_manage: None,
            updates_itself: None,
            update_trouble: None,
            card_unread: None,
            last_run: None,
            storage: None,
            models_served: None,
            resident_layers: Vec::new(),
            worker_ends: Vec::new(),
            part_moves: Vec::new(),
            planned_runs: Vec::new(),
            rtt_minima: Vec::new(),
            context_ceiling_tokens: None,
            model_load_ms_per_gib: None,
            model_memory_ceiling_mb: None,
            machine_room_beside_card_mb: None,
            card_room_mb: None,
            card_budget_mb: None,
            processor_tokens_per_sec_7b: None,
        }
    }

    /// The relay-donation decision must come out the same everywhere it is
    /// consulted, so all three qualifying paths are pinned here.
    #[test]
    fn relay_forwarding_enabled_covers_anchor_explicit_and_auto() {
        use std::sync::atomic::Ordering;

        // Plain NAT'd node: not an anchor, no opt-in, not publicly reachable.
        let mut config = crate::config::Config::default();
        config.node.anchor_mode = false;
        config.network.relay_forwarding = false;
        let state = test_state(config);
        assert!(
            !state.relay_forwarding_enabled(),
            "a NAT'd node must never advertise itself as a relay"
        );

        // Becoming publicly reachable auto-enables donation (Phase 3).
        state.publicly_reachable.store(true, Ordering::Relaxed);
        assert!(state.relay_forwarding_enabled());

        // ...unless the operator opted out of auto-donation.
        let mut config = crate::config::Config::default();
        config.network.relay_forwarding_auto = false;
        let state = test_state(config);
        state.publicly_reachable.store(true, Ordering::Relaxed);
        assert!(
            !state.relay_forwarding_enabled(),
            "relay_forwarding_auto = false must stop a public node donating"
        );

        // Explicit opt-in wins even without confirmed reachability.
        let mut config = crate::config::Config::default();
        config.network.relay_forwarding = true;
        config.network.relay_forwarding_auto = false;
        let state = test_state(config);
        assert!(state.relay_forwarding_enabled());

        // Anchor mode always forwards.
        let mut config = crate::config::Config::default();
        config.node.anchor_mode = true;
        config.network.relay_forwarding_auto = false;
        let state = test_state(config);
        assert!(state.relay_forwarding_enabled());
    }

    /// The donation setting is read live — Settings writes the live config —
    /// and donated relaying stops on a metered connection (#277); an explicit
    /// opt-in is the owner asking, and stays.
    #[test]
    fn relay_donation_follows_the_live_setting_and_the_metered_hold() {
        use std::sync::atomic::Ordering;
        let state = test_state(crate::config::Config::default());
        state.publicly_reachable.store(true, Ordering::Relaxed);
        assert!(state.relay_forwarding_enabled());

        let mut live = (**state.cfg()).clone();
        live.network.relay_forwarding_auto = false;
        state.apply_live_config(live.clone());
        assert!(
            !state.relay_forwarding_enabled(),
            "turning donation off in Settings must stop it without a restart"
        );

        live.network.relay_forwarding_auto = true;
        live.auto_manage.on_metered_connection = crate::config::MeteredConnection::Pause;
        state.apply_live_config(live.clone());
        assert!(
            !state.relay_forwarding_enabled(),
            "donated relaying is held back on a metered connection"
        );

        live.network.relay_forwarding = true;
        state.apply_live_config(live);
        assert!(
            state.relay_forwarding_enabled(),
            "an explicit opt-in is the owner asking"
        );
    }

    /// A computer behind NAT relays for its own network while it may relay
    /// automatically (#586), and for nobody once the owner turns that off or
    /// the connection is metered; reachable, it relays for everyone.
    #[test]
    fn a_node_behind_nat_relays_for_its_own_network_while_it_may_relay_automatically() {
        use crate::network::relay::RelayFor;
        use std::sync::atomic::Ordering;
        let state = test_state(crate::config::Config::default());
        assert_eq!(state.relay_for_now(), RelayFor::ItsOwnNetwork);
        assert!(
            !state.relay_forwarding_enabled(),
            "relaying for its own network is not relaying for the swarm"
        );
        assert!(
            !state.relaying_for_others_now(),
            "nothing to show while it carries no circuit"
        );
        let (src, dst) = (libp2p::PeerId::random(), libp2p::PeerId::random());
        state
            .active_relay_circuits
            .insert((src, dst), std::time::Instant::now());
        assert!(
            state.relaying_for_others_now(),
            "a circuit it carries uses the owner's upload, and says so"
        );
        state.active_relay_circuits.clear();
        state.publicly_reachable.store(true, Ordering::Relaxed);
        assert_eq!(state.relay_for_now(), RelayFor::Everyone);
        state.publicly_reachable.store(false, Ordering::Relaxed);

        let mut live = (**state.cfg()).clone();
        live.auto_manage.on_metered_connection = crate::config::MeteredConnection::Pause;
        state.apply_live_config(live.clone());
        assert_eq!(
            state.relay_for_now(),
            RelayFor::Nobody,
            "held back on a metered connection"
        );

        live.auto_manage.on_metered_connection = crate::config::Config::default()
            .auto_manage
            .on_metered_connection;
        live.network.relay_forwarding_auto = false;
        state.apply_live_config(live.clone());
        assert_eq!(
            state.relay_for_now(),
            RelayFor::Nobody,
            "the owner turned automatic relaying off"
        );

        // The relay setting off: no circuits for anyone, even told to relay,
        // and no relay advertised or messages forwarded either — a node must
        // not offer what it refuses (security review 2, 2026-12-12).
        live.network.relay_forwarding_auto = true;
        live.network.relay_forwarding = true;
        live.network.enable_relay = false;
        state.apply_live_config(live);
        assert_eq!(state.relay_for_now(), RelayFor::Nobody);
        assert!(!state.relay_forwarding_enabled());
        assert!(!state.relaying_for_others_now());
    }

    /// The scheduler's relay tier must only admit peers with a concrete path,
    /// or it re-introduces the dead-peer hang the liveness filter prevents.
    #[test]
    fn peer_reachable_via_relay_requires_a_real_path() {
        use crate::types::{features, NodeId};

        let state = test_state(crate::config::Config::default());
        let target = NodeId([7u8; 32]);
        let relay = NodeId([8u8; 32]);

        // Completely unknown peer.
        assert!(!state.peer_reachable_via_relay(&target));

        // Known, but advertises no relay support → cannot decode an envelope.
        insert_peer(
            &state,
            &target,
            Some(capability_with(0, false, vec![relay.clone()])),
        );
        assert!(
            !state.peer_reachable_via_relay(&target),
            "a peer without the RELAY feature must not be offered a relayed request"
        );

        // Speaks relay, names a relay — but we aren't connected to that relay,
        // so there is no path and it must stay unschedulable.
        insert_peer(
            &state,
            &target,
            Some(capability_with(features::RELAY, false, vec![relay.clone()])),
        );
        assert!(!state.peer_reachable_via_relay(&target));

        // Connecting to the shared relay completes the path.
        insert_peer(
            &state,
            &relay,
            Some(capability_with(features::RELAY, true, vec![])),
        );
        state.connected_node_ids.insert(relay.clone());
        assert!(
            state.peer_reachable_via_relay(&target),
            "a shared, connected, relay-capable node makes the target reachable"
        );

        // A connected node that is NOT relay-capable does not count.
        let bystander = NodeId([9u8; 32]);
        insert_peer(
            &state,
            &target,
            Some(capability_with(
                features::RELAY,
                false,
                vec![bystander.clone()],
            )),
        );
        insert_peer(
            &state,
            &bystander,
            Some(capability_with(features::RELAY, false, vec![])),
        );
        state.connected_node_ids.insert(bystander);
        assert!(!state.peer_reachable_via_relay(&target));
    }

    /// Cold start: a peer that has actually relayed to us is reachable even
    /// before its capability gossip lands (which is when `capability` is None).
    #[test]
    fn peer_reachable_via_relay_accepts_a_proven_route() {
        use crate::types::{features, NodeId};

        let state = test_state(crate::config::Config::default());
        let target = NodeId([4u8; 32]);
        let peer_bytes = vec![1u8, 2, 3, 4];

        // Registry entry with no capability at all — the cold-start shape
        // created by `ensure_relayed_origin_known`.
        use crate::types::PeerInfo;
        state.peer_registry.insert(
            target.clone(),
            PeerInfo {
                node_id: target.clone(),
                addresses: vec![],
                capability: None,
                last_seen: chrono::Utc::now(),
                latency_ms: None,
                trust_score: 0.5,
                peer_id_bytes: Some(peer_bytes.clone()),
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: false,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );
        assert!(!state.peer_reachable_via_relay(&target));

        // It relayed to us (proving RELAY) and we learned the route back.
        state.record_relay_proven_features(&target, features::RELAY);
        state.relay_routes.insert(
            peer_bytes,
            RelayRoute {
                relay_peer_bytes: vec![9u8; 8],
                target_node: target.clone(),
                learned_at: Instant::now(),
            },
        );
        assert!(
            state.peer_reachable_via_relay(&target),
            "a proven, freshly-learned route is the strongest reachability signal"
        );
    }

    #[test]
    fn relay_proven_features_record_check_and_isolate() {
        use crate::config::Config;
        use crate::identity::Identity;
        use crate::inference::executor::ModelExecutor;
        use crate::storage::db::Database;
        use crate::types::{features, NodeId};
        use std::sync::Arc;
        use tokio::sync::Mutex;

        let config = Config::default();
        let identity = Identity::generate();
        let temp = tempfile::tempdir().unwrap();
        let db = Database::open(temp.path()).unwrap();
        let executor = Arc::new(Mutex::new(ModelExecutor::new()));
        let (state, _, _) = crate::daemon::SharedState::new(config, identity, db, executor, None);

        let peer = NodeId([9u8; 32]);
        // Unknown peer → nothing proven.
        assert!(!state.relay_feature_proven(&peer, features::TENSOR_RELAY));

        // Receiving a relayed tensor proves TENSOR_RELAY...
        state.record_relay_proven_features(&peer, features::TENSOR_RELAY);
        assert!(state.relay_feature_proven(&peer, features::TENSOR_RELAY));
        // ...but a TENSOR_RELAY proof does NOT imply RELAY (distinct bits).
        assert!(!state.relay_feature_proven(&peer, features::RELAY));

        // Recording RELAY too ORs the bits — both now proven for that peer.
        state.record_relay_proven_features(&peer, features::RELAY);
        assert!(state.relay_feature_proven(&peer, features::RELAY));
        assert!(state.relay_feature_proven(&peer, features::TENSOR_RELAY));

        // A different peer is unaffected by another's proof.
        assert!(!state.relay_feature_proven(&NodeId([1u8; 32]), features::TENSOR_RELAY));

        // A stale proof (older than the route TTL) no longer counts, and the
        // sweep drops it. Guarded because a just-booted host's monotonic clock
        // may not be able to represent an instant that far in the past.
        if let Some(old) =
            Instant::now().checked_sub(Duration::from_secs(RELAY_ROUTE_TTL_SECS + 30))
        {
            state.relay_proven_features.insert(
                peer.clone(),
                RelayProvenFeatures {
                    features: features::TENSOR_RELAY,
                    proven_at: old,
                },
            );
            assert!(!state.relay_feature_proven(&peer, features::TENSOR_RELAY));
            state.sweep_stale_relay_state();
            assert!(!state.relay_proven_features.contains_key(&peer));
        }
    }

    /// #806: gossip has no recipient to ask, so it goes packed only while every
    /// computer connected here says it reads that — and one that has said nothing
    /// yet, as each has for its first seconds, is written to plainly.
    #[test]
    fn gossip_is_packed_only_while_every_connected_computer_reads_it() {
        use swarmllm_types::features::More;
        let state = test_state(crate::config::Config::default());
        let reads = |more: More| {
            let mut c = capability_with(0, false, Vec::new());
            c.features_more = more;
            Some(c)
        };
        let (new, old) = (NodeId([1u8; 32]), NodeId([2u8; 32]));
        let none_heard_for_long =
            || *state.metrics.plain_readers_until.lock() = std::time::Instant::now();
        assert!(!state.all_peers_read_packed(), "nobody to say so");
        insert_peer(&state, &new, reads(More::ALL));
        // One connected to others only could not have been heard yet.
        assert!(!state.all_peers_read_packed(), "just started");
        none_heard_for_long();
        assert!(state.all_peers_read_packed());
        insert_peer(&state, &old, None);
        assert!(!state.all_peers_read_packed(), "it has not said yet");
        insert_peer(&state, &old, reads(More::default()));
        assert!(!state.all_peers_read_packed());
        assert!(state.peer_reads_packed(&new) && !state.peer_reads_packed(&old));
        state.peer_registry.remove(&old);
        assert!(state.all_peers_read_packed());

        // One connected to others only is heard as gossip, and would be left with
        // announcements it cannot read (v0.3.366 and before).
        let far = |more| {
            let mut c = capability_with(0, false, Vec::new());
            c.features_more = more;
            c
        };
        state.note_what_it_reads(&far(More::ALL));
        assert!(state.all_peers_read_packed());
        state.note_what_it_reads(&far(More::default()));
        assert!(!state.all_peers_read_packed());
        none_heard_for_long();
        assert!(state.all_peers_read_packed(), "it is gone, or updated");
    }

    #[test]
    fn forward_rate_limit_trips_and_resets() {
        // Pure window-counter logic, exercised without a full SharedState.
        let mut counter = RelayForwardCounter {
            count: RELAY_FORWARD_MAX_PER_WINDOW,
            window_start: Instant::now(),
        };
        // At cap → blocked.
        assert!(counter.count >= RELAY_FORWARD_MAX_PER_WINDOW);
        // After the window elapses the caller resets; emulate that.
        counter.count = 0;
        counter.window_start = Instant::now();
        assert!(counter.count < RELAY_FORWARD_MAX_PER_WINDOW);
    }

    /// The fast path — one machine holding a whole model answering a peer — is
    /// how most serving actually happens, and it recorded nothing at all.
    /// Measured live 2026-08-09: a cross-node request debited the requester 430
    /// credits while the node that did all 28 layers of work showed
    /// `requests_served = 0`, `forwards_served = 0` and an unchanged balance.
    #[test]
    fn serving_a_whole_request_for_a_peer_is_counted_and_paid() {
        let state = test_state(crate::config::Config::default());
        let m = &state.metrics;
        let relaxed = std::sync::atomic::Ordering::Relaxed;

        state.record_peer_serve(PeerServe {
            kind: ServeKind::WholeRequest,
            job: work_of(28),
            moved: crate::daemon::state::Moved::Reply { at: 7 },
            elapsed_ms: 5540,
            activation_bytes: 0,
            tokens: 43,
        });

        assert_eq!(
            m.requests_served_atomic.load(relaxed),
            1,
            "a whole request served for a peer must count as a request served"
        );
        assert_eq!(
            m.forwards_served_atomic.load(relaxed),
            1,
            "it is also a forward computed for someone else"
        );
        assert_eq!(
            state.credits.pending_credit_earn.load(relaxed),
            crate::credit::ledger::RATE_INFERENCE_SERVE * 43,
            "the node that did the work must be paid for it"
        );
        // The segment telemetry that already worked must keep working.
        assert_eq!(m.segments_served.load(relaxed), 1);
        assert_eq!(m.layers_served.load(relaxed), 28);
        assert_eq!(
            m.tokens_served.load(relaxed),
            43,
            "the words produced for someone else are what the panel reports as \
             a rate — segments and layers cannot be turned into one"
        );
    }

    /// Tokens are counted as WORK DONE, before the billing clamp.
    ///
    /// The clamp exists to bound what one serve can be paid for; applying it to
    /// the description of the work would understate a long reply on the panel
    /// that reports it, which is a different question from what it is worth.
    #[test]
    fn the_words_produced_are_counted_before_the_billing_clamp() {
        let state = test_state(crate::config::Config::default());
        let m = &state.metrics;
        let relaxed = std::sync::atomic::Ordering::Relaxed;
        let over = MAX_CREDITABLE_TOKENS + 500;

        state.record_peer_serve(PeerServe {
            kind: ServeKind::WholeRequest,
            job: work_of(8),
            moved: crate::daemon::state::Moved::Reply { at: 7 },
            elapsed_ms: 1000,
            activation_bytes: 0,
            tokens: over,
        });

        assert_eq!(
            m.tokens_served.load(relaxed),
            u64::from(over),
            "the panel reports what was produced"
        );
        assert_eq!(
            state.credits.pending_credit_earn.load(relaxed),
            crate::credit::ledger::RATE_INFERENCE_SERVE * i64::from(MAX_CREDITABLE_TOKENS),
            "while billing stays clamped"
        );
    }

    /// A segment is a forward, not a request — the requester assembles the
    /// request from several of them, and counting each as a whole request would
    /// inflate a multi-segment serve by the number of hops.
    #[test]
    fn serving_a_segment_counts_as_a_forward_but_not_a_request() {
        let state = test_state(crate::config::Config::default());
        let m = &state.metrics;
        let relaxed = std::sync::atomic::Ordering::Relaxed;

        state.record_peer_serve(PeerServe {
            kind: ServeKind::Segment,
            job: work_of(12),
            moved: crate::daemon::state::Moved::Reply { at: 7 },
            elapsed_ms: 40,
            activation_bytes: 8192,
            tokens: 1,
        });

        assert_eq!(m.forwards_served_atomic.load(relaxed), 1);
        assert_eq!(
            m.requests_served_atomic.load(relaxed),
            0,
            "a segment is one hop of a request, not a request"
        );
        assert_eq!(
            state.credits.pending_credit_earn.load(relaxed),
            crate::credit::ledger::RATE_INFERENCE_SERVE,
        );
        assert_eq!(m.segment_bytes_out.load(relaxed), 8192);
    }

    /// SEC: the requester picks `token_count` on the `LayerForward` path, so an
    /// unclamped bill lets a peer mint credits on every node it can reach.
    #[test]
    fn billing_is_clamped_against_a_forged_token_count() {
        let state = test_state(crate::config::Config::default());
        let relaxed = std::sync::atomic::Ordering::Relaxed;

        state.record_peer_serve(PeerServe {
            kind: ServeKind::Segment,
            job: work_of(1),
            moved: crate::daemon::state::Moved::Reply { at: 7 },
            elapsed_ms: 1,
            activation_bytes: 0,
            tokens: u32::MAX,
        });

        assert_eq!(
            state.credits.pending_credit_earn.load(relaxed),
            crate::credit::ledger::RATE_INFERENCE_SERVE * MAX_CREDITABLE_TOKENS as i64,
            "a forged token count must bill at the cap, not at face value"
        );
    }

    /// Zero tokens still represents real work — the floor keeps a serve from
    /// being free, which is what an `elapsed_ms` of real compute deserves.
    #[test]
    fn a_zero_token_serve_still_bills_the_one_token_floor() {
        let state = test_state(crate::config::Config::default());
        let relaxed = std::sync::atomic::Ordering::Relaxed;

        state.record_peer_serve(PeerServe {
            kind: ServeKind::WholeRequest,
            job: work_of(4),
            moved: crate::daemon::state::Moved::Reply { at: 7 },
            elapsed_ms: 12,
            activation_bytes: 0,
            tokens: 0,
        });

        assert_eq!(
            state.credits.pending_credit_earn.load(relaxed),
            crate::credit::ledger::RATE_INFERENCE_SERVE,
        );
    }

    /// FUTURE_WORK #3 (j3): a reply this node generated WHOLE prices its own
    /// whole run, in the slot a hand-off's reply prices a peer's — and nothing
    /// else does: a part of the model, a peer's part, a one-word answer, a
    /// failure. The first sample is the load's and is dropped, as a peer's.
    #[test]
    fn a_whole_reply_generated_here_prices_this_nodes_own_whole_run() {
        use crate::inference::trace::{local_segment, Outcome, RequestTrace, Route};
        let state = test_state(crate::config::Config::default());
        let model_id = crate::types::ModelId("m".to_string());
        let me = state.identity.node_id().clone();
        state
            .model_registry
            .register_manifest(crate::types::ModelManifest {
                id: model_id.clone(),
                name: "m".into(),
                architecture: crate::types::ModelArchitecture::Llama,
                num_layers: 24,
                num_params_billions: 1.0,
                quantization: crate::types::Quantization::Q4KM,
                total_size_bytes: 1,
                shard_count: 1,
                shards: vec![crate::types::ShardInfo {
                    index: 0,
                    layer_range: (0, 24),
                    size_bytes: 1,
                    hash: [0u8; 32],
                    tensors: vec![],
                }],
                tokenizer_hash: [0u8; 32],
                manifest_hash: [0u8; 32],
                publisher: me.clone(),
                publish_date: chrono::Utc::now(),
                license: String::new(),
                mmproj: None,
                context_length: None,
                header: None,
            });
        let reply = |route: Route, segments, tokens: u32, outcome: Outcome| {
            let trace = RequestTrace::new(uuid::Uuid::new_v4(), "m", "chat");
            trace.mark_assembled(route, segments, 0);
            trace.mark_first_token();
            std::thread::sleep(std::time::Duration::from_millis(20));
            trace.mark_finished(outcome, 10, tokens);
            state.publish_request_trace(&trace);
        };
        let whole = || local_segment(&me, (0, 24));
        let priced = || state.observed_delegated_ms_per_layer(&me, &model_id);

        reply(Route::Local, whole(), 5, Outcome::Ok);
        assert_eq!(priced(), None, "the first sample is the load's");
        reply(Route::Local, local_segment(&me, (0, 12)), 5, Outcome::Ok);
        reply(Route::Local, whole(), 1, Outcome::Ok);
        reply(Route::Local, whole(), 5, Outcome::Error("Inference".into()));
        let mut far = local_segment(&crate::types::NodeId([7u8; 32]), (0, 24));
        far[0].is_local = false;
        reply(Route::Distributed, far, 5, Outcome::Ok);
        assert_eq!(
            priced(),
            None,
            "a part, a one-word answer, a failure, a peer's run"
        );

        reply(Route::Local, whole(), 5, Outcome::Ok);
        // At least 20 ms over 4 tokens after the first, over 24 layers.
        let ms = priced().expect("a whole reply generated here prices the run");
        assert!(ms >= 5.0 / 24.0, "{ms}");
    }

    /// The picker's speed is the middle of a model's last five timed replies:
    /// never a reply too short to time, one that arrived in one piece, or an
    /// older one.
    #[test]
    fn a_models_writing_speed_is_the_middle_of_its_last_timed_replies() {
        let reply = |model: &str, tokens: u32, ms_a_token: Option<f64>| {
            let mut s =
                crate::inference::trace::RequestTrace::new(uuid::Uuid::nil(), model, "chat")
                    .snapshot();
            (s.completion_tokens, s.tpot_ms) = (tokens, ms_a_token);
            s
        };
        let speeds = super::writing_speeds_of(&[
            reply("a", 200, Some(1000.0)), // the sixth from last
            reply("a", 200, Some(100.0)),
            reply("a", 200, Some(50.0)),
            reply("a", 5, Some(400.0)),
            reply("a", 200, Some(0.1)),
            reply("a", 200, Some(20.0)),
            reply("a", 200, None),
            reply("a", 200, Some(40.0)),
            reply("a", 200, Some(25.0)),
            reply("b", 5, Some(40.0)),
        ]);
        assert_eq!(speeds.get("a"), Some(&25.0), "10, 20, 50, 25, 40");
        assert_eq!(speeds.get("b"), None, "nothing long enough to time");
    }
}
