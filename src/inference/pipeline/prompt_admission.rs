//! Asking a split's PEERS whether they hold its prompt before the pass (FUTURE_WORK #252 (b)).
//!
//! #263 admits the prompt on this node's own segments before any segment runs.
//! A peer's segment was still admitted only when its forward arrived — after
//! every machine before it had read the prompt — and a refusal then barred the
//! peer from the re-plan altogether, though most of its layers might fit (the
//! peerkv rig's tight case: a 503 after up to 712 s). Each peer whose segment
//! runs after other work is now asked first (`types::PromptAdmissionAsk`), at
//! the same moment this node's worker is — one round trip, bounded — and the
//! pass begins beside it: this node computes its own segment while the
//! question is out, and only a SEND to a peer waits for the answers
//! ([`PeersRoomAnswer`], #649).
//!
//! Precedent: vLLM's scheduler asks its block manager `can_allocate` for a whole
//! sequence group before the prefill, never per layer during it — and the
//! question allocates nothing; `allocate` follows only once the group is
//! scheduled. So here: a peer WEIGHS the prompt and holds no room for it
//! (`dispatch::prompt_admission`), and its forward is admitted when it arrives,
//! as before. Petals asks no server up front — its client keeps the outputs it
//! already has and re-routes only the span that failed — which a split here
//! cannot yet do mid-pass, so the question moves to the front.

use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::mpsc;

use crate::daemon::state::SharedState;
use crate::types::{
    ModelId, NetworkCommand, NodeId, PipelineSegment, PromptAdmissionAsk, PromptAdmissionVerdict,
    SwarmMessage,
};

/// A round trip counted for a peer this node has not timed.
const UNTIMED_ROUND_TRIP: Duration = Duration::from_millis(500);
/// The most one round trip is counted at. Past it the wait has ended, the pass
/// has gone ahead and each segment admits itself — exactly the behaviour before
/// the ask — so this bounds what a peer that never answers costs a request,
/// never what a slow link may do.
const ROUND_TRIP_COUNTED_AT_MOST: Duration = Duration::from_secs(2);

/// The peers to ask, each with every range the plan gives it: every peer with
/// a segment that runs after other work. A peer whose ONLY segment is the
/// pass's first is not asked — nothing runs before it, so its own forward's
/// admission answers just as early and wastes no one's read of the prompt.
pub(super) fn peers_to_ask(
    segments: &[PipelineSegment],
    local: &NodeId,
) -> Vec<(NodeId, Vec<(u32, u32)>)> {
    let mut asks = each_peer_with_its_ranges(segments, local);
    if let Some(first) = segments.first() {
        asks.retain(|(node, ranges)| !(node == &first.node_id && ranges.len() == 1));
    }
    asks
}

/// How many peers a plan has, asked or not ([`PeersRoomAnswer::ask`]).
pub(super) fn count_peers(segments: &[PipelineSegment], local: &NodeId) -> usize {
    each_peer_with_its_ranges(segments, local).len()
}

/// Every peer the plan names, in plan order, each with every range it runs.
/// A whole hand-off is one peer with the whole model's range — the range its
/// `RemoteGenerateRequest` names, so a warm-up loads what the hand-off finds.
fn each_peer_with_its_ranges(
    segments: &[PipelineSegment],
    local: &NodeId,
) -> Vec<(NodeId, Vec<(u32, u32)>)> {
    let mut asks: Vec<(NodeId, Vec<(u32, u32)>)> = Vec::new();
    for segment in segments.iter().filter(|s| &s.node_id != local) {
        match asks.iter_mut().find(|(node, _)| node == &segment.node_id) {
            Some((_, ranges)) => ranges.push(segment.layer_range),
            None => asks.push((segment.node_id.clone(), vec![segment.layer_range])),
        }
    }
    asks
}

/// The prompt a warm-up's question weighs: the least an ask may carry (a peer
/// drops 0 as malformed). A peer's verdict only grows stricter with the count
/// (`kv_cache_reservation` rounds up from `prompt_tokens + 512`), so a "no" at
/// 1 is a "no" for any question — and its "go ahead" loads the layers.
const WARM_UP_PROMPT_TOKENS: u32 = 1;

/// What warming a question's route started (#516).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct RouteWarmed {
    /// Peers sent a question whose "go ahead" loads their ranges.
    pub peers_asked: usize,
    /// This node's own segments of the plan, set loading as the owner's.
    pub ranges_here: usize,
}

impl RouteWarmed {
    pub(crate) fn started_anything(self) -> bool {
        self.peers_asked > 0 || self.ranges_here > 0
    }
}

/// Warm the computers a question for `model_id` would run on, while its owner
/// types it (#516) — the route that #424's owner load does not cover, because
/// the model does not run whole here.
///
/// The plan is the dashboard's route preview (`Purpose::Preview`, no prompt,
/// `KeepAsked::Unasked`): the scope and the swarm-use rule a question meets,
/// no commitment booked on any peer, and none where the model's geometry is
/// unknown. The header every prompt is rendered from is fetched beside it where
/// it is not here (#721): the question waited 1.7-3 s for that, and finds it
/// here or the fetch under way. This node's own
/// segments load as the owner's, through the question's spawn rules
/// (`ModelProcessPool::load_ahead_for_the_owner`). Each peer, the pass's FIRST
/// and a whole hand-off's included, is sent the question #263 asks before a
/// pass (`PromptAdmissionAsk`, [`WARM_UP_PROMPT_TOKENS`]): a peer that would
/// take the layers answers "go ahead" and loads them
/// (`dispatch::prompt_admission::on_ask`), a peer without room refuses and
/// loads nothing, and the answer, awaited by nobody, is dropped on arrival.
/// Nothing new crosses the wire, and a peer's own limits hold (`AskBudget`,
/// its work hold, two ranges at most).
/// The small model this node will guess with loads after its own segments
/// (`engine_drafter::load_the_helper_ahead`), into room that stands free; one
/// for a model run whole here, with it (`engine_drafter::sibling_to_load_ahead`).
///
/// What a wrong guess costs: one load on a peer that the next question does
/// not use, given back after its five idle minutes — the same a question
/// that was planned and then cancelled costs. At most once a model a minute
/// (`RouteWarmups`, under the chat page's own minute).
///
/// Prior art: none found for loading on a person's intent to ask — searched
/// 2026-11-29 for LLM serving that preloads on typing; the nearest are WarmServe
/// (multi-model serving that prewarms instances from a PREDICTED workload) and Petals
/// (servers keep their blocks resident, so it has no cold path to hide); on the
/// web, Chrome's Speculation Rules and instant.page start a navigation on hover,
/// capped — the shape taken here. Ollama's empty-request preload is #424's.
/// A/B `SWARMLLM_ROUTE_PRELOAD=0` (a peer's own switch: `SWARMLLM_LOAD_AHEAD=0`).
pub(crate) fn warm_the_route_ahead(
    shared_state: &Arc<SharedState>,
    network_tx: &mpsc::Sender<NetworkCommand>,
    model_id: &ModelId,
) -> RouteWarmed {
    if !warms_the_route() {
        return RouteWarmed::default();
    }
    if !shared_state
        .route_warmups
        .try_start(model_id, std::time::Instant::now())
    {
        return RouteWarmed::default();
    }
    let (shared, model) = (shared_state.clone(), model_id.clone());
    tokio::spawn(async move { shared.model_header_here(&model).await });
    let local = shared_state.identity.node_id().clone();
    // There is no request yet to read an instruction from.
    let keep = crate::types::KeepAsked::Unasked;
    let plan = crate::inference::scheduler::PipelineScheduler::new(shared_state.clone())
        .assemble_pipeline_for(
            model_id,
            &local,
            uuid::Uuid::new_v4(),
            crate::inference::scheduler::Purpose::Preview,
            None,
            keep,
        );
    let (segments, may_guess) = match plan {
        Ok(plan) => (plan.segments, plan.supports_speculative),
        Err(e) => {
            tracing::debug!(model_id = %model_id, reason = %e, "No route to warm while the owner types");
            return RouteWarmed::default();
        }
    };
    let here: Vec<(u32, u32)> = segments
        .iter()
        .filter(|s| s.node_id == local)
        .map(|s| s.layer_range)
        .collect();
    let whole_here = run_whole_here(&segments, &local);
    // A split's guesses are made by a model of this node's own
    // (`dsd::eligible`), a whole model's by one in its own worker.
    let guesses = may_guess && segments.len() >= 2;
    if !here.is_empty() || guesses {
        let shared = shared_state.clone();
        let model_id = model_id.clone();
        let ranges = here.clone();
        let plan = guesses.then(|| segments.clone());
        tokio::spawn(async move {
            if !ranges.is_empty() {
                // As a request's own load would (#672).
                shared.side_files_for_a_load(&model_id).await;
                let pool = &shared.model_process_pool;
                if let Some(whole) = whole_here {
                    let sibling = super::sibling_to_load_ahead(&shared, &model_id);
                    pool.load_whole_ahead_for_the_owner(&model_id, whole, sibling)
                        .await;
                } else {
                    pool.load_ahead_for_the_owner(&model_id, &ranges).await;
                }
            }
            if let Some(plan) = plan {
                super::engine_drafter::load_the_helper_ahead(&shared, &model_id, &plan).await;
            }
        });
    }
    let led_by = segments
        .first()
        .filter(|_| {
            super::remote_generate::a_question_would_be_led_there(
                shared_state,
                model_id,
                &segments,
                keep,
            )
        })
        .map(|head| head.node_id.clone());
    let peers_asked = ask_peers_to_warm(
        shared_state,
        network_tx,
        model_id,
        each_peer_with_its_ranges(&segments, &local),
        led_by.as_ref(),
    );
    tracing::info!(
        model_id = %model_id,
        segments = segments.len(),
        ranges_here = here.len(),
        peers_asked,
        "DIAG: warming the route a question would take, while its owner types"
    );
    RouteWarmed {
        peers_asked,
        ranges_here: here.len(),
    }
}

/// The layers of a plan that runs the model whole on this computer: what a
/// computer without a card and with peers around is planned
/// (`SharedState::local_fast_path_for` stands aside there), so its load is a
/// warmed route's and not the fast path's.
fn run_whole_here(segments: &[PipelineSegment], local: &NodeId) -> Option<(u32, u32)> {
    match segments {
        [only] if only.node_id == *local => Some(only.layer_range),
        _ => None,
    }
}

/// Send each peer that understands it a warm-up question for its ranges, over
/// a live connection only, without waiting: a full network queue drops the
/// question, as a dropped answer would. Returns how many were sent. `led_by`:
/// the peer that would lead the reply, if one would.
fn ask_peers_to_warm(
    shared_state: &SharedState,
    network_tx: &mpsc::Sender<NetworkCommand>,
    model_id: &ModelId,
    peers: Vec<(NodeId, Vec<(u32, u32)>)>,
    led_by: Option<&NodeId>,
) -> usize {
    // One id for the warm-up; each question its own (`ask_id`), as `ask_peers`
    // keys them. Nothing here or there is kept under either.
    let request_id = uuid::Uuid::new_v4();
    let mut sent = 0;
    for (node_id, layer_ranges) in peers {
        if !shared_state
            .peer_advertises_feature(&node_id, swarmllm_types::node::features::PROMPT_ADMISSION)
        {
            continue;
        }
        let Some(target_peer_bytes) = shared_state.resolve_connected_peer_id_bytes(&node_id) else {
            continue;
        };
        let message = SwarmMessage::PromptAdmissionAsk(PromptAdmissionAsk {
            request_id,
            ask_id: uuid::Uuid::new_v4(),
            model_id: model_id.clone(),
            layer_ranges,
            prompt_tokens: WARM_UP_PROMPT_TOKENS,
            asker_leads: led_by != Some(&node_id),
        });
        let queued = network_tx.try_send(NetworkCommand::SendDirectMessage {
            target_peer_bytes,
            message,
            delivery_request_id: None,
        });
        if queued.is_ok() {
            sent += 1;
        }
    }
    sent
}

/// `SWARMLLM_ROUTE_PRELOAD=0` warms nothing beyond a model run whole here, as
/// before 2026-11-29 — the control arm for the measurement.
fn warms_the_route() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_ROUTE_PRELOAD").map_or(true, |v| v != "0"))
}

/// How long to wait for the answers: the asked peer's own bound on its worker
/// (`process_pool::UP_FRONT_ADMISSION_WAIT` — a worker answers one message at a
/// time, so one busy with another request's forward answers late) plus two
/// round trips to the slowest peer asked, as its forwards have measured it.
pub(super) fn answer_wait(round_trips_ms: impl IntoIterator<Item = Option<u32>>) -> Duration {
    let slowest = round_trips_ms
        .into_iter()
        .map(|ms| {
            ms.map_or(UNTIMED_ROUND_TRIP, |ms| {
                Duration::from_millis(u64::from(ms))
            })
            .min(ROUND_TRIP_COUNTED_AT_MOST)
        })
        .max()
        .unwrap_or(UNTIMED_ROUND_TRIP);
    crate::inference::process_pool::UP_FRONT_ADMISSION_WAIT + slowest * 2
}

/// A peer that said its conversation memory does not hold the prompt.
pub(crate) struct PeerRefusal {
    pub node_id: NodeId,
    /// The refusal in the peer's words — what its forward would have said —
    /// bounded and with its control characters blanked ([`peer_words`]).
    pub message: String,
    pub layers_that_fit: u32,
    /// The first layer it was asked for, which the asked node counts
    /// `layers_that_fit` from (`daemon::state::PeerPromptFit`).
    pub from: u32,
    /// How many layers it was asked for, every range together.
    pub asked_layers: u32,
    /// What it counted.
    pub counted: swarmllm_types::LayersCounted,
}

impl PeerRefusal {
    /// The refusal as THIS node tells it — to the request's error and the
    /// caller — from the figures the peer answered with, never its words.
    ///
    /// A peer words its refusal for its own owner: "this node's budget allows
    /// 22120 MB … Raise `resources.max_ram_mb`" names ITS memory and ITS
    /// setting. Repeated, the caller read the Australian computer's setting as
    /// theirs to raise (Llama 3.3 70B, 2026-11-20, FUTURE_WORK #483 (b) E).
    /// Kubernetes' scheduler does the same: a pod no node takes is told what
    /// each node lacked, in the scheduler's words ("0/3 nodes are available:
    /// 2 Insufficient memory"), never a kubelet's advice to its operator. The
    /// peer's own words go to the log ([`Self::message`]).
    pub fn in_our_words(&self) -> String {
        let (node, fit, asked, from) = (
            &self.node_id,
            self.layers_that_fit,
            self.asked_layers,
            self.from,
        );
        match self.counted {
            swarmllm_types::LayersCounted::Loading if fit == 0 => format!(
                "computer {node} has no room to load the {asked} layers of the model it was \
                 asked for, from layer {from}"
            ),
            swarmllm_types::LayersCounted::Loading => format!(
                "computer {node} has room to load {fit} of the {asked} layers of the model it \
                 was asked for, from layer {from}"
            ),
            swarmllm_types::LayersCounted::Caches if fit == 0 => format!(
                "computer {node} has no room for this conversation in the {asked} layers of \
                 the model it was asked for"
            ),
            swarmllm_types::LayersCounted::Caches => format!(
                "computer {node} has room for this conversation in {fit} of the {asked} layers \
                 of the model it was asked for"
            ),
            swarmllm_types::LayersCounted::Unsaid => format!(
                "computer {node} has room for {fit} of the {asked} layers of the model it was \
                 asked for"
            ),
        }
    }
}

/// The most of a peer's refusal kept: an honest one is the itemised memory
/// refusal, under `sanitize_peer_facing_error`'s 1,024 characters (a card's
/// out-of-memory report with what the card held is the longest).
const PEER_WORDS_BYTES: usize = 1024;

/// A peer's refusal as this node repeats it — to its log and to the caller.
/// The text is the peer's, so it is cut to [`PEER_WORDS_BYTES`] and a control
/// character (a newline forging a log line, an escape sequence) becomes a
/// space; the "Service unavailable: " its error type printed is dropped, as
/// this node's own error adds it back.
pub(super) fn peer_words(message: &str) -> String {
    let message = message
        .strip_prefix("Service unavailable: ")
        .unwrap_or(message);
    crate::api::prefix_within_bytes(message, PEER_WORDS_BYTES)
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

/// The waits registered for one request's asks, removed on every exit.
struct Waiters<'a> {
    state: &'a SharedState,
    keys: Vec<(uuid::Uuid, NodeId)>,
}

impl Drop for Waiters<'_> {
    fn drop(&mut self) {
        for key in &self.keys {
            self.state.pending_prompt_admissions.remove(key);
        }
    }
}

/// Ask every peer in `asks` that understands the question, and wait (bounded)
/// for their answers. Returns the refusals; a peer that said yes, that was not
/// asked (an older build), or that did not answer in time leaves its segments
/// to admit themselves as their forwards arrive, as before. A request
/// cancelled while it waits stops waiting and hears no refusal — the pass it
/// would have run is abandoned anyway.
pub(super) async fn ask_peers(
    shared_state: &SharedState,
    network_tx: &mpsc::Sender<NetworkCommand>,
    request_id: uuid::Uuid,
    model_id: &ModelId,
    asks: Vec<(NodeId, Vec<(u32, u32)>)>,
    prompt_tokens: u32,
    cancel: Option<&Arc<AtomicBool>>,
) -> Vec<PeerRefusal> {
    let mut waiters = Waiters {
        state: shared_state,
        keys: Vec::new(),
    };
    let mut pending = Vec::new();
    let mut round_trips = Vec::new();
    for (node_id, layer_ranges) in asks {
        if !shared_state
            .peer_advertises_feature(&node_id, swarmllm_types::node::features::PROMPT_ADMISSION)
        {
            continue;
        }
        // Asked only over a live connection: the forwards that follow need one
        // too, and a dial to a stale address would spend the whole wait.
        let Some(target_peer_bytes) = shared_state.resolve_connected_peer_id_bytes(&node_id) else {
            continue;
        };
        let (tx, rx) = tokio::sync::oneshot::channel();
        // Keyed by THIS question, not the request: a re-plan keeps the request
        // id, and a late answer to the last attempt's question must not settle
        // this one's.
        let ask_id = uuid::Uuid::new_v4();
        let key = (ask_id, node_id.clone());
        match shared_state.pending_prompt_admissions.entry(key.clone()) {
            dashmap::mapref::entry::Entry::Vacant(slot) => {
                slot.insert(tx);
            }
            dashmap::mapref::entry::Entry::Occupied(_) => continue,
        }
        waiters.keys.push(key);
        let Some(&(from, _)) = layer_ranges.first() else {
            continue;
        };
        let asked_layers: u32 = layer_ranges
            .iter()
            .map(|&(start, end)| end.saturating_sub(start))
            .sum();
        let message = SwarmMessage::PromptAdmissionAsk(PromptAdmissionAsk {
            request_id,
            ask_id,
            model_id: model_id.clone(),
            layer_ranges,
            prompt_tokens,
            asker_leads: true,
        });
        let sent = network_tx
            .send(NetworkCommand::SendDirectMessage {
                target_peer_bytes,
                message,
                delivery_request_id: None,
            })
            .await;
        if sent.is_err() {
            continue;
        }
        round_trips.push(
            shared_state
                .peer_registry
                .get(&node_id)
                .and_then(|p| p.round_trip_ms()),
        );
        pending.push((node_id, from, asked_layers, rx));
    }
    if pending.is_empty() {
        return Vec::new();
    }
    let asked = pending.len();
    let wait = answer_wait(round_trips);
    let asked_at = tokio::time::Instant::now();
    let deadline = asked_at + wait;
    let all_answers = futures::future::join_all(pending.into_iter().map(
        |(node_id, from, asked_layers, rx)| async move {
            (
                node_id,
                from,
                asked_layers,
                tokio::time::timeout_at(deadline, rx).await,
            )
        },
    ));
    let answers =
        match crate::inference::cancel::unless_cancelled(async { Ok(all_answers.await) }, cancel)
            .await
        {
            Ok(answers) => answers,
            Err(_) => return Vec::new(),
        };
    let answered = answers
        .iter()
        .filter(|(_, _, _, a)| matches!(a, Ok(Ok(_))))
        .count();
    let refusals: Vec<PeerRefusal> = answers
        .into_iter()
        .filter_map(|(node_id, from, asked_layers, answer)| match answer {
            Ok(Ok(PromptAdmissionVerdict::Refused {
                message,
                layers_that_fit,
                counted,
            })) => Some(PeerRefusal {
                node_id,
                message: peer_words(&message),
                layers_that_fit,
                from,
                asked_layers,
                counted,
            }),
            _ => None,
        })
        .collect();
    tracing::info!(
        %request_id,
        model_id = %model_id,
        prompt_tokens,
        asked,
        answered,
        refused = refusals.len(),
        took_ms = asked_at.elapsed().as_millis() as u64,
        wait_ms = wait.as_millis() as u64,
        "DIAG: KV admission up front — asked this split's peers"
    );
    refusals
}

/// The answer to a prompt pass's up-front question to its peers, asked BESIDE
/// this node's own first segment rather than before it (#649).
///
/// The question cost every first turn of a split one round trip before any
/// segment ran (~241 ms mean over 1,190 field asks, 2026-12-20), though only a
/// SEND to a peer needs its answer: nothing of the pass reaches another
/// computer before it, so a refusal still costs no peer any prefill. This
/// node's first segment computes while the question is out. Every send of a
/// prompt pass to a peer awaits [`Self::before_a_send`]: the piece path
/// (`send_piece`) and the whole one (`forward_through_segments_inner`'s remote
/// branch, which a chained run goes through too).
///
/// Prior art: HTTP's `Expect: 100-continue` (RFC 9110 § 10.1.1) waits a round
/// trip for the server's word before the body, and clients make the body during
/// that wait; TLS 1.3 0-RTT and TCP Fast Open start work beside the handshake.
/// A/B `SWARMLLM_ROOM_ASK_BESIDE=0`: the pass waits for the answers first.
///
/// **A short prompt goes ahead of the answer to peers that hold the layers**
/// (#812, [`Self::goes_ahead`]): where this node's own segment is a few layers
/// the round trip was still out when it was done, 0-130 ms of a first word of
/// 650-900 (Gemma 4 26B, Thailand to Australia, 2026-12-28).
///
/// **So does a longer one's first piece** (#819): what a refusal can waste is
/// what was SENT ahead of it, not the prompt's length, so the line is drawn at
/// the positions sent, as TLS 1.3 bounds the bytes of its early data
/// (`max_early_data_size`, RFC 8446 § 4.2.10) and not the request. Cut to 128
/// positions (#818), a first piece waited 123-132 ms for the answer in 16 of 16
/// passes (`split_rig.sh`, 140 ms between the two, 2026-12-29).
#[derive(Clone, Default)]
pub(crate) struct PeersRoomAnswer {
    answer: Option<futures::future::Shared<futures::future::BoxFuture<'static, Option<String>>>>,
    /// The prompt the question names, in tokens.
    prompt_tokens: u32,
    /// The first positions of the pass do not wait for it
    /// ([`goes_ahead_of_the_answer`]).
    goes_ahead: bool,
    /// The plan has one peer: no other holds anything of this request by the
    /// time a refusal comes ([`Self::holds_back`]).
    one_peer: bool,
}

/// The most positions of a prompt pass sent before the peers' room answer
/// (#812, #819): their rows are a few hundred KB at most, so a refusal wastes
/// little, and more keep this node's own layers busy past the round trip.
/// HTTP clients draw the same line: curl leaves `Expect: 100-continue` out for
/// a body under 1 MB.
const GOES_AHEAD_UP_TO_TOKENS: u32 = 256;

/// May a prompt pass send its first positions ([`GOES_AHEAD_UP_TO_TOKENS`]) to
/// the asked peers before they answered? Only where every one of them ran these
/// very layers for this node minutes ago (`SharedState::layers_were_loaded`):
/// such a peer has nothing to load, and its room for the conversation is what
/// the forward weighs by itself, a first piece for the whole prompt. A forward
/// refused all the same ends the pass as the question's verdict says
/// ([`PeersRoomAnswer::answered`], awaited by `failover_segment` and by the
/// pass in pieces), so the re-plan holds that peer to the layers it counted.
/// A/B `SWARMLLM_SHORT_PROMPT_AHEAD=0`.
fn goes_ahead_of_the_answer(
    shared_state: &SharedState,
    model_id: &ModelId,
    asks: &[(NodeId, Vec<(u32, u32)>)],
) -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let off =
        *OFF.get_or_init(|| std::env::var("SWARMLLM_SHORT_PROMPT_AHEAD").is_ok_and(|v| v == "0"));
    !off && asks.iter().all(|(node, ranges)| {
        ranges
            .iter()
            .all(|&range| shared_state.layers_were_loaded(node, model_id, range))
    })
}

impl PeersRoomAnswer {
    /// Ask `asks` in a task of its own, noting each refusal for the re-plan
    /// (`SharedState::note_peer_prompt_refusal`) as the answers arrive. The
    /// answer is the first refusal in our words, or `None`. `peers_in_the_plan`
    /// counts those not asked as well ([`count_peers`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ask(
        shared_state: Arc<SharedState>,
        network_tx: mpsc::Sender<NetworkCommand>,
        request_id: uuid::Uuid,
        model_id: ModelId,
        asks: Vec<(NodeId, Vec<(u32, u32)>)>,
        peers_in_the_plan: usize,
        prompt_tokens: u32,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Self {
        use futures::FutureExt;
        let goes_ahead = goes_ahead_of_the_answer(&shared_state, &model_id, &asks);
        let one_peer = peers_in_the_plan < 2;
        let task = tokio::spawn(async move {
            let refusals = ask_peers(
                &shared_state,
                &network_tx,
                request_id,
                &model_id,
                asks,
                prompt_tokens,
                cancel.as_ref(),
            )
            .await;
            // Every peer's verdict is kept for the re-plan, whichever refusal
            // is reported — while the request lasts.
            note_refusals_while_live(&shared_state, request_id, &refusals);
            let refusal = refusals.into_iter().next()?;
            tracing::info!(
                %request_id,
                peer = %refusal.node_id,
                layers_that_fit = refusal.layers_that_fit,
                counted_from = refusal.from,
                counted = ?refusal.counted,
                asked_layers = refusal.asked_layers,
                peer_said = %refusal.message,
                "DIAG: KV admission up front — a peer refused the prompt before the pass; re-planning"
            );
            // One class whatever the peer wrote, chosen by the waiter: "this
            // holder cannot serve", which the router re-plans holding the peer
            // to what it said fits. The peer's text never picks the class — a
            // forged "Validation error:" would otherwise end the request with
            // a 400 and no re-plan — nor reaches the caller: its figures, in
            // our words, do (#483 (b) E).
            Some(refusal.in_our_words())
        });
        // A task that panicked answered nothing: the forward's own admission
        // at the peer still decides, as for a peer that did not answer.
        Self {
            answer: Some(async move { task.await.ok().flatten() }.boxed().shared()),
            prompt_tokens,
            goes_ahead,
            one_peer,
        }
    }

    /// What a prompt pass asks before it sends to a peer: a refusal is
    /// `ServiceUnavailable`, the class the router re-plans. At once where
    /// nothing was asked, the answer is in, or what is sent goes ahead of it.
    /// `sent_with_this`: the pass's positions that have left once this piece
    /// has; `None` for a pass sent whole.
    pub(super) async fn before_a_send(
        &self,
        sent_with_this: Option<u32>,
    ) -> Result<(), crate::error::SwarmError> {
        let positions = sent_with_this.unwrap_or(self.prompt_tokens);
        if self.is_out() && !self.holds_back(positions) {
            tracing::info!(
                positions,
                of = self.prompt_tokens,
                "DIAG: a prompt pass's first positions go ahead of its peers' room answer"
            );
            return Ok(());
        }
        self.answered().await
    }

    fn is_out(&self) -> bool {
        self.answer.as_ref().is_some_and(|a| a.peek().is_none())
    }

    /// Would a send that brings the pass to `positions` sent wait for the
    /// answer now? Asked by a driver with pieces out, which waits for it beside
    /// their answers: awaited inside [`Self::before_a_send`], an answer that
    /// came meanwhile was stamped when the wait ended, and priced its peer by it.
    ///
    /// The first pieces of a LONGER prompt go ahead only where the plan has one
    /// peer. A piece has its peer reserve the whole prompt's cache, kept until
    /// the request ends; where another peer then refuses, the re-plan gives the
    /// first one other layers, and it counts its own abandoned cache as room
    /// taken. The peers of the PLAN, not those asked: the one that opens the
    /// pass is sent the first piece and asked nothing ([`peers_to_ask`]).
    pub(super) fn holds_back(&self, positions: u32) -> bool {
        let short = self.prompt_tokens <= GOES_AHEAD_UP_TO_TOKENS;
        let ahead =
            self.goes_ahead && positions <= GOES_AHEAD_UP_TO_TOKENS && (self.one_peer || short);
        self.is_out() && !ahead
    }

    /// Wait for the answer, whatever the prompt's length.
    pub(super) async fn answered(&self) -> Result<(), crate::error::SwarmError> {
        let Some(answer) = &self.answer else {
            return Ok(());
        };
        let outcome = match answer.peek() {
            Some(outcome) => outcome.clone(),
            None => {
                // The question outlived this node's own work: what the pass
                // still waits is the part of the round trip nothing hid.
                let waiting = std::time::Instant::now();
                let outcome = answer.clone().await;
                tracing::info!(
                    waited_ms = waiting.elapsed().as_millis() as u64,
                    refused = outcome.is_some(),
                    "DIAG: a prompt pass's first send waited for its peers' room answer"
                );
                outcome
            }
        };
        match outcome {
            None => Ok(()),
            Some(refusal) => Err(crate::error::SwarmError::ServiceUnavailable(refusal)),
        }
    }

    /// Has a peer refused this pass? Then nothing of it may be read again: a
    /// whole pass would meet the same refusal after this node's own segment
    /// had run again for nothing.
    pub(super) fn refused(&self) -> bool {
        self.answer
            .as_ref()
            .and_then(|answer| answer.peek())
            .is_some_and(Option::is_some)
    }
}

/// Note each refusal for the re-plan (`SharedState::note_peer_prompt_refusal`)
/// only while the request is live; returns whether it was. The answer is
/// awaited only before the pass's first send to a peer, so a request that ended
/// first (its own first segment failed) left a refusal arriving after
/// `release_request_state` in a map nothing cleared again (#655). That release
/// removes `active_pipelines` first, and the entry is held while noting, so a
/// note lands before the release or not at all. Every executor that asks is
/// made by the router's distributed path after it inserts the entry
/// (`router::distributed_exec`), a split led for a peer included.
fn note_refusals_while_live(
    shared_state: &SharedState,
    request_id: uuid::Uuid,
    refusals: &[PeerRefusal],
) -> bool {
    let Some(_live) = shared_state.active_pipelines.get(&request_id) else {
        return false;
    };
    for refusal in refusals {
        shared_state.note_peer_prompt_refusal(
            request_id,
            &refusal.node_id,
            crate::daemon::state::PeerPromptFit {
                from: refusal.from,
                layers: refusal.layers_that_fit,
                counted: refusal.counted,
            },
        );
    }
    true
}

/// `SWARMLLM_ROOM_ASK_BESIDE=0` waits for the peers' answers before the pass,
/// as before #649 — the A/B arm. Read once.
pub(super) fn asked_beside_the_pass() -> bool {
    static BESIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BESIDE.get_or_init(|| std::env::var("SWARMLLM_ROOM_ASK_BESIDE").as_deref() != Ok("0"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment(node: u8, range: (u32, u32)) -> PipelineSegment {
        PipelineSegment {
            node_id: NodeId([node; 32]),
            shard_id: crate::types::ShardId {
                model_id: ModelId("m".into()),
                index: 0,
            },
            layer_range: range,
            fresh_slice: false,
        }
    }

    /// #721: the header a question's prompt is rendered from is asked for while
    /// its owner types, also where no route can be planned yet (nobody holds
    /// this model here), and once a minute as the rest of the warm-up is.
    #[tokio::test]
    async fn typing_a_question_fetches_the_header_it_will_need() {
        let temp = tempfile::tempdir().unwrap();
        let db = crate::storage::db::Database::open(temp.path()).unwrap();
        let executor = Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let mut config = crate::config::Config::default();
        config.node.data_dir = temp.path().to_path_buf();
        let identity = crate::identity::Identity::generate();
        let (state, _, _) = SharedState::new(config, identity, db, executor, None);
        let (network_tx, _network_rx) = mpsc::channel(4);
        let model = ModelId("held-by-others".into());
        let asked = |state: &SharedState| state.models.header_fetches.contains_key(&model);
        assert!(!asked(&state), "precondition: nobody has asked for it");

        let warmed = warm_the_route_ahead(&state, &network_tx, &model);
        assert!(!warmed.started_anything(), "no route to warm");
        tokio::task::yield_now().await;
        assert!(asked(&state), "the header is not being fetched");

        state.models.header_fetches.remove(&model);
        warm_the_route_ahead(&state, &network_tx, &model);
        tokio::task::yield_now().await;
        assert!(!asked(&state), "asked again within the minute");
    }

    /// A plan of one computer, this one, loads as a whole model does, with the
    /// small model its worker guesses with (#755): a peer's, or a split with a
    /// part here, does not.
    #[test]
    fn only_a_plan_of_this_computer_alone_runs_whole_here() {
        let me = NodeId([1; 32]);
        assert_eq!(run_whole_here(&[segment(1, (0, 32))], &me), Some((0, 32)));
        assert_eq!(run_whole_here(&[segment(2, (0, 32))], &me), None);
        assert_eq!(
            run_whole_here(&[segment(1, (0, 4)), segment(2, (4, 32))], &me),
            None
        );
        assert_eq!(run_whole_here(&[], &me), None);
    }

    /// A refusal is noted for the re-plan while its request is live, and not
    /// after the request was released: nothing would remove it (#655).
    #[test]
    fn a_refusal_is_noted_only_while_its_request_is_live() {
        let temp = tempfile::tempdir().unwrap();
        let db = crate::storage::db::Database::open(temp.path()).unwrap();
        let executor = Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = SharedState::new(
            crate::config::Config::default(),
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        let refusal = PeerRefusal {
            node_id: NodeId([3; 32]),
            message: "no room".into(),
            layers_that_fit: 7,
            from: 10,
            asked_layers: 20,
            counted: swarmllm_types::LayersCounted::Loading,
        };
        let live = uuid::Uuid::new_v4();
        state.active_pipelines.insert(
            live,
            crate::types::PipelineAssignment {
                request_id: live,
                segments: vec![segment(3, (10, 30))],
                standbys: vec![],
                tp_groups: vec![],
                supports_speculative: false,
            },
        );
        assert!(note_refusals_while_live(
            &state,
            live,
            std::slice::from_ref(&refusal)
        ));
        assert_eq!(
            state
                .peer_prompt_fits_for_request(live, &refusal.node_id)
                .len(),
            1
        );

        state.release_request_state(&live);
        assert!(!note_refusals_while_live(
            &state,
            live,
            std::slice::from_ref(&refusal)
        ));
        assert!(
            !state.peer_prompt_refusals.contains_key(&live),
            "a refusal arriving after the release leaves nothing behind"
        );
    }

    /// Every peer whose segment runs after other work is asked, for every
    /// range it runs; a peer whose only segment opens the pass is not (its
    /// forward answers as early), and this node never is (#263 asks it).
    #[test]
    fn a_peer_is_asked_for_every_range_it_runs_after_other_work() {
        let local = NodeId([9; 32]);
        let names = |asks: Vec<(NodeId, Vec<(u32, u32)>)>| -> Vec<(u8, Vec<(u32, u32)>)> {
            asks.into_iter().map(|(n, r)| (n.0[0], r)).collect()
        };

        // This node first: every peer after it is asked.
        let ours_first = [
            segment(9, (0, 10)),
            segment(1, (10, 20)),
            segment(2, (20, 32)),
        ];
        assert_eq!(
            names(peers_to_ask(&ours_first, &local)),
            vec![(1, vec![(10, 20)]), (2, vec![(20, 32)])]
        );

        // A peer opens the pass: it is not asked, the rest are.
        let peer_first = [
            segment(1, (0, 10)),
            segment(9, (10, 20)),
            segment(2, (20, 32)),
        ];
        assert_eq!(
            names(peers_to_ask(&peer_first, &local)),
            vec![(2, vec![(20, 32)])]
        );

        // A peer that opens the pass AND runs a later range is asked for both.
        let twice = [
            segment(1, (0, 10)),
            segment(2, (10, 20)),
            segment(1, (20, 32)),
        ];
        assert_eq!(
            names(peers_to_ask(&twice, &local)),
            vec![(1, vec![(0, 10), (20, 32)]), (2, vec![(10, 20)])]
        );

        // Ours alone: nobody.
        assert!(peers_to_ask(&[segment(9, (0, 32))], &local).is_empty());
    }

    /// A warm-up reaches every peer the plan names — the one opening the pass,
    /// which #263's question skips, and a whole hand-off's peer with the whole
    /// range its request will name — never this node.
    #[test]
    fn a_warm_up_reaches_the_first_peer_and_a_whole_hand_off() {
        let local = NodeId([9; 32]);
        let names = |asks: Vec<(NodeId, Vec<(u32, u32)>)>| -> Vec<(u8, Vec<(u32, u32)>)> {
            asks.into_iter().map(|(n, r)| (n.0[0], r)).collect()
        };
        let peer_first = [
            segment(1, (0, 10)),
            segment(9, (10, 20)),
            segment(2, (20, 32)),
        ];
        assert_eq!(
            names(each_peer_with_its_ranges(&peer_first, &local)),
            vec![(1, vec![(0, 10)]), (2, vec![(20, 32)])]
        );
        assert_eq!(
            names(each_peer_with_its_ranges(&[segment(1, (0, 32))], &local)),
            vec![(1, vec![(0, 32)])],
            "a whole hand-off"
        );
        assert!(each_peer_with_its_ranges(&[segment(9, (0, 32))], &local).is_empty());
        // The one that opens the pass is not asked, and counts all the same.
        assert_eq!(count_peers(&peer_first, &local), 2);
        assert_eq!(peers_to_ask(&peer_first, &local).len(), 1);
    }

    /// What a first piece had its peer reserve stays there until the request
    /// ends, in the way of a re-plan after ANOTHER peer's refusal: a long
    /// prompt's goes ahead only where the plan has nobody else.
    #[tokio::test(start_paused = true)]
    async fn a_long_prompts_first_piece_waits_where_the_plan_has_several_peers() {
        use crate::inference::pipeline::tests::{make_test_state, peer_advertising};
        use swarmllm_types::node::features::PROMPT_ADMISSION;
        let state = make_test_state();
        let model = ModelId("held-there".into());
        let peers = [NodeId([0x0b; 32]), NodeId([0x0c; 32])];
        for peer in &peers {
            state
                .peer_registry
                .insert(peer.clone(), peer_advertising(peer, PROMPT_ADMISSION));
            state.peer_id_map.insert(peer.clone(), vec![peer.0[0]]);
            state.connected_node_ids.insert(peer.clone());
            state.note_peer_model_resident(peer, &model);
            state.note_peer_ran(peer, &model, vec![(10, 20)]);
        }
        let (tx, _rx) = mpsc::channel::<NetworkCommand>(16);
        for (asked, planned, tokens, waits) in [
            (1, 1, 4_000, false),
            (2, 2, 4_000, true),
            // The other opens the pass: not asked, and sent the first piece.
            (1, 2, 4_000, true),
            (2, 2, 33, false),
        ] {
            let room = PeersRoomAnswer::ask(
                state.clone(),
                tx.clone(),
                uuid::Uuid::new_v4(),
                model.clone(),
                peers[..asked]
                    .iter()
                    .map(|p| (p.clone(), vec![(10, 20)]))
                    .collect(),
                planned,
                tokens,
                None,
            );
            assert_eq!(
                room.holds_back(tokens.min(128)),
                waits,
                "{asked} of {planned} asked, {tokens} tokens"
            );
        }
    }

    /// A short prompt's rows (#812) and a longer one's first (#819) go to a peer
    /// that ran these layers minutes ago without waiting for its word; the rest
    /// of a longer one, and any peer that may have to load, is waited for.
    /// Nobody answers here, so a wait is the whole bound, and whoever needs the
    /// verdict still waits for it.
    #[tokio::test(start_paused = true)]
    async fn a_prompts_first_positions_go_ahead_only_to_peers_that_hold_the_layers() {
        use crate::inference::pipeline::tests::{make_test_state, peer_advertising};
        use swarmllm_types::node::features::PROMPT_ADMISSION;
        let state = make_test_state();
        let (b, held, other) = (
            NodeId([0x0b; 32]),
            ModelId("held-there".into()),
            ModelId("not-loaded-there".into()),
        );
        state
            .peer_registry
            .insert(b.clone(), peer_advertising(&b, PROMPT_ADMISSION));
        state.peer_id_map.insert(b.clone(), vec![0x0b]);
        state.connected_node_ids.insert(b.clone());
        state.note_peer_model_resident(&b, &held);
        state.note_peer_ran(&b, &held, vec![(10, 20)]);
        let (tx, _rx) = mpsc::channel::<NetworkCommand>(16);
        let most = GOES_AHEAD_UP_TO_TOKENS;
        for (model, range, tokens, piece, ahead) in [
            (&held, (10, 20), 33, None, true),
            (&held, (10, 20), most + 1, None, false),
            (&held, (10, 20), 4_000, Some(128), true),
            (&held, (10, 20), 4_000, Some(most + 1), false),
            (&held, (10, 24), 33, None, false),
            (&held, (10, 24), 4_000, Some(128), false),
            (&other, (10, 20), 33, None, false),
        ] {
            let room = PeersRoomAnswer::ask(
                state.clone(),
                tx.clone(),
                uuid::Uuid::new_v4(),
                model.clone(),
                vec![(b.clone(), vec![range])],
                1,
                tokens,
                None,
            );
            let asked = tokio::time::Instant::now();
            assert!(room.before_a_send(piece).await.is_ok());
            assert_eq!(
                asked.elapsed().is_zero(),
                ahead,
                "{model:?} {range:?}, {piece:?} of {tokens} tokens: sent after {:?}",
                asked.elapsed()
            );
            assert!(room.answered().await.is_ok());
            assert!(
                !asked.elapsed().is_zero(),
                "the verdict itself is waited for"
            );
        }
    }

    /// The warm-up's question goes, without waiting, to each peer that
    /// understands it over a live connection — every range it runs, the least
    /// prompt an ask may carry — and to no peer that would not understand it
    /// or is not connected.
    #[tokio::test]
    async fn a_warm_up_asks_each_connected_peer_that_understands_the_question() {
        use crate::inference::pipeline::tests::{make_test_state, peer_advertising};
        use swarmllm_types::node::features::PROMPT_ADMISSION;
        let state = make_test_state();
        let (b, c, d) = (NodeId([0x0b; 32]), NodeId([0x0c; 32]), NodeId([0x0d; 32]));
        for (node, features, connected) in [
            (&b, PROMPT_ADMISSION, true),
            (&c, 0, true),
            (&d, PROMPT_ADMISSION, false),
        ] {
            state
                .peer_registry
                .insert(node.clone(), peer_advertising(node, features));
            state.peer_id_map.insert(node.clone(), vec![node.0[0]]);
            if connected {
                state.connected_node_ids.insert(node.clone());
            }
        }
        let (tx, mut rx) = mpsc::channel::<NetworkCommand>(8);
        let model = ModelId("m".into());
        let sent = ask_peers_to_warm(
            &state,
            &tx,
            &model,
            vec![
                (b.clone(), vec![(0, 10), (20, 32)]),
                (c.clone(), vec![(10, 20)]),
                (d.clone(), vec![(10, 20)]),
            ],
            None,
        );
        assert_eq!(sent, 1);
        let Ok(NetworkCommand::SendDirectMessage {
            target_peer_bytes,
            message: SwarmMessage::PromptAdmissionAsk(ask),
            delivery_request_id: None,
        }) = rx.try_recv()
        else {
            panic!("the warm-up question was not queued for the peer that understands it");
        };
        assert_eq!(target_peer_bytes, vec![0x0b]);
        assert_eq!(ask.model_id, model);
        assert_eq!(ask.layer_ranges, vec![(0, 10), (20, 32)]);
        assert_eq!(ask.prompt_tokens, WARM_UP_PROMPT_TOKENS);
        assert!(ask.asker_leads, "this node leads: nothing guesses there");
        assert!(rx.try_recv().is_err(), "nobody else was asked");

        ask_peers_to_warm(
            &state,
            &tx,
            &model,
            vec![(b.clone(), vec![(0, 10)])],
            Some(&b),
        );
        let Ok(NetworkCommand::SendDirectMessage {
            message: SwarmMessage::PromptAdmissionAsk(ask),
            ..
        }) = rx.try_recv()
        else {
            panic!("the peer that would lead was not asked");
        };
        assert!(
            !ask.asker_leads,
            "the peer that leads reads its guessers too"
        );
        // A version before the word leaves it out, and its peer may lead.
        let mut older = serde_json::to_value(&ask).unwrap();
        older.as_object_mut().unwrap().remove("asker_leads");
        let read: PromptAdmissionAsk = serde_json::from_value(older).unwrap();
        assert!(!read.asker_leads);
    }

    /// A peer's refusal is repeated without the prefix its error type printed,
    /// cut short, and with no control character left to forge a log line.
    #[test]
    fn a_peers_refusal_is_repeated_bounded_and_on_one_line() {
        assert_eq!(
            peer_words("Service unavailable: not enough memory for 40 layers"),
            "not enough memory for 40 layers"
        );
        assert_eq!(
            peer_words("no room\n2026-10-18T00:00:00Z  INFO forged\u{1b}[31m"),
            "no room 2026-10-18T00:00:00Z  INFO forged [31m"
        );
        let long = "é".repeat(PEER_WORDS_BYTES);
        let kept = peer_words(&long);
        assert!(kept.len() <= PEER_WORDS_BYTES && kept.chars().all(|c| c == 'é'));
    }

    /// The wait is the peer's own bound on its worker plus two round trips to
    /// the slowest peer asked; an untimed peer counts half a second, and no
    /// round trip counts more than two.
    #[test]
    fn the_wait_for_answers_follows_the_slowest_link_asked() {
        let ms = Duration::from_millis;
        assert_eq!(answer_wait([Some(20), Some(150)]), ms(1000 + 300));
        assert_eq!(answer_wait([Some(20), None]), ms(1000 + 1000));
        assert_eq!(answer_wait([Some(9_000)]), ms(1000 + 4000));
        assert_eq!(answer_wait(Vec::new()), ms(1000 + 1000));
    }
}
