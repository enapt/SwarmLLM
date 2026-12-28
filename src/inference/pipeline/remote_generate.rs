//! Coordinator-side "remote-generate" fast path.
//!
//! When a distributed inference request has a single-segment pipeline (one
//! remote peer holds the entire layer range), we can bypass the per-token
//! coordinator/remote round trip entirely. The coordinator sends ONE
//! `RemoteGenerateRequest` to the holder, the holder runs the whole decode
//! loop in its local worker subprocess, and streams tokens back as
//! `StreamingToken` messages.
//!
//! This eliminates the ~140ms/token overhead (libp2p substream + JSON IPC)
//! that dominates the per-token path on loopback, leaving just compute +
//! single-frame network transit (~20-30ms/token). ~5-7x single-user speedup
//! for the common single-segment case.
//!
//! The same request also carries the DELEGATED SPLIT (`docs/FUTURE_WORK.md`
//! #143): a plan of several segments, none of them ours, is handed to the
//! holder of its first layers, which leads it among its own peers and streams
//! the reply back the same way. Only the request's contents and the
//! requester's reading of a failure differ — [`HandOff`].

use std::time::Duration;

use crate::error::SwarmError;
use crate::inference::router::{InferenceOutput, StreamingTokenEvent, StreamingTokenTx};
use crate::types::{NetworkCommand, NetworkFinishReason, RemoteGenerateRequest};

use super::PipelineExecutor;

/// May this completed request be used as a measurement of the peer's speed?
///
/// Extracted so the rule is testable without a network: the decision is made
/// deep inside a streaming loop, and every input that decides it is already
/// known by the time the reply is assembled.
///
/// A truncated stream is disqualified, and taking such a sample is worse than
/// taking none. Both halves of the arithmetic are corrupted in the same
/// direction — the elapsed time includes the deadline spent waiting for tokens
/// that never came, while the token count is the truncated one — so the
/// division yields the give-up timeout over the handful that survived rather
/// than a decode rate.
///
/// Measured live 2026-08-20: three requests to an RTX 4050 lost tokens in
/// transit and returned 3, 3 and 18 of 60. Those recorded the card at 345
/// ms/layer against the 3.1 it had measured minutes earlier on the same model,
/// and since a delegated observation outranks a peer's advertised speed, it
/// demoted the swarm's only GPU behind a laptop CPU for the ten minutes such a
/// figure takes to expire. A transport failure was being recorded as a fact
/// about the hardware.
///
/// The single-token case is excluded for the older reason: with one token
/// `total - ttft` is zero and says nothing about decode speed at all.
fn delegated_sample_is_usable(truncated: bool, completion_tokens: u32, layers: u32) -> bool {
    !truncated && completion_tokens > 1 && layers > 0
}

/// Burst budget for one full generation before backpressure applies to the
/// remote-generate token stream. Sized to comfortably hold a long completion's
/// worth of tokens without blocking the inbound dispatch task.
const REMOTE_GENERATE_TOKEN_CHANNEL_CAP: usize = 256;

/// Reassembles the reply stream of a remote generation.
///
/// Each `StreamingToken` is an independent request_response send — one
/// substream apiece — so the network gives no ordering guarantee between them
/// and the terminal "done" token can arrive before content tokens still in
/// flight. The coordinator used to stop at the first token carrying a
/// `finish_reason` and discard the rest, which truncated replies from distant
/// peers: measured 2026-08-09 against a peer at ~6s RTT, the same two-token
/// answer came back as "", "ch" and "Cherry" on successive attempts, while
/// `usage.completion_tokens` correctly said 2 every time (it rides on the done
/// token, which always arrives).
///
/// `token_id` numbers the content tokens and the done token carries the total,
/// so "the stream ended" and "the end overtook the middle" become
/// distinguishable. A server too old to fill it in sends zeros throughout;
/// `sequenced` stays false and delivery degrades to arrival order, which is
/// exactly the previous behaviour.
pub(super) struct StreamReassembler {
    /// True once any token has carried a non-zero id — i.e. the peer sequences.
    sequenced: bool,
    /// Next sequence number that may be emitted.
    next_seq: u32,
    /// Tokens that arrived ahead of their turn.
    pending: std::collections::BTreeMap<u32, swarmllm_types::StreamingToken>,
    /// Content-token count from the done token, once it has arrived.
    expected_total: Option<u32>,
    /// More content tokens than any honest server sends for this request
    /// (`overruns`).
    limit: u32,
}

/// Content tokens past the request's `max_tokens` that an honest server may
/// still send (a final flush, a stop sequence's tail). Generous: it only has to
/// stop a peer streaming without end.
const OVERRUN_SLACK: u32 = 64;

/// The tokens a hand-off's stream may carry: what the peer is asked for, plus,
/// on a continued reply, what was streamed before. A continuation can go back
/// to the same peer under the same id on the wire (the request id, which the
/// router's end-of-request release of the peer's memory is keyed by), so a late
/// token from the attempt before can still arrive. It is numbered past this
/// attempt's budget but never past the whole reply's, and must not read as an
/// overrun.
fn reply_stream_bound(
    asked_max_tokens: u32,
    continuation: Option<&crate::types::ReplyContinuation>,
) -> u32 {
    asked_max_tokens.saturating_add(continuation.map_or(0, |c| c.tokens))
}

impl StreamReassembler {
    /// `max_tokens` is the request's: a peer is asked for at most that many, and
    /// each content token is one message.
    pub(super) fn new(max_tokens: u32) -> Self {
        Self {
            sequenced: false,
            next_seq: 0,
            pending: std::collections::BTreeMap::new(),
            expected_total: None,
            limit: max_tokens.saturating_add(OVERRUN_SLACK),
        }
    }

    /// Would accepting `tok` take the reply past what the request allows? A
    /// sequence number that far ahead, or that many tokens held, is a peer
    /// streaming without end — the buffer is keyed by the PEER's number, so
    /// without this a skipped 0 followed by 1, 2, 3, … grew it for ever
    /// (sweep 2026-10-24).
    pub(super) fn overruns(&self, tok: &swarmllm_types::StreamingToken) -> bool {
        tok.token_id >= self.limit
            || (self.next_seq as usize).saturating_add(self.pending.len()) >= self.limit as usize
    }

    /// Accept a content token; returns whatever is now emittable, in order.
    ///
    /// Only the consecutive run from `next_seq` is released. Emitting past a
    /// gap would silently reorder the reply, which is worse than delaying it.
    pub(super) fn push_content(
        &mut self,
        tok: swarmllm_types::StreamingToken,
    ) -> Vec<swarmllm_types::StreamingToken> {
        if tok.token_id > 0 {
            self.sequenced = true;
        }
        // A token already emitted arriving again — a resend that raced the
        // original, or the original arriving after a resend filled its slot.
        // Without this guard it would sit in `pending` for ever, counted as
        // buffered and never drained.
        if self.sequenced && tok.token_id < self.next_seq {
            return Vec::new();
        }
        let slot = if self.sequenced {
            tok.token_id
        } else {
            self.next_seq
        };
        self.pending.insert(slot, tok);

        let mut ready = Vec::new();
        while let Some(t) = self.pending.remove(&self.next_seq) {
            self.next_seq = self.next_seq.saturating_add(1);
            ready.push(t);
        }
        ready
    }

    /// Take in a done token: record its content-token total and return the
    /// logprob to keep from it — only the FIRST done token's. A done token
    /// that arrives while stragglers are awaited is read again by the next
    /// one, and each repeat used to push one more entry: a list a peer could
    /// grow without end by repeating its done, where content tokens stop at
    /// `overruns` (sweep 2026-11-02). An honest server's done carries none.
    ///
    /// A repeat is a duplicate, never an error: a continued reply can go back
    /// to the same peer under the same wire id, so the attempt before's late
    /// done can arrive (`reply_stream_bound`). Prior art: QUIC fixes a
    /// stream's final size once known and reads a repeated FIN as a duplicate
    /// (RFC 9000 § 4.5).
    pub(super) fn note_done(
        &mut self,
        tok: &swarmllm_types::StreamingToken,
    ) -> Option<swarmllm_types::TokenLogProbEntry> {
        let first = !self.done_seen();
        self.mark_done(tok.token_id);
        tok.logprob.clone().filter(|_| first)
    }

    /// Record the done token's content-token total.
    pub(super) fn mark_done(&mut self, total: u32) {
        if total > 0 {
            self.sequenced = true;
        }
        self.expected_total = Some(total);
    }

    /// Has the done token arrived?
    pub(super) fn done_seen(&self) -> bool {
        self.expected_total.is_some()
    }

    /// Every token accounted for — safe to finish.
    ///
    /// An unsequenced peer cannot tell us what to wait for, so its done token
    /// completes the stream immediately, as it always did.
    pub(super) fn is_complete(&self) -> bool {
        match self.expected_total {
            None => false,
            Some(total) => !self.sequenced || self.next_seq >= total,
        }
    }

    /// No more of this stream will come: may what arrived stand as the reply?
    ///
    /// Only where the peer said it had finished AND there is something to
    /// show. A channel closed before the peer's last message used to hand the
    /// half it had carried over as a finished reply (#724); as a failure, the
    /// router continues it from what its reader saw (`continuation_after`).
    pub(super) fn may_stand_as_it_is(&self) -> bool {
        self.done_seen() && self.emitted() > 0
    }

    /// How many tokens the reply is, given the count on the peer's last
    /// message: that count rides on the done token, so a reply stopped before
    /// it — by its reader — is counted by what arrived, never as none.
    pub(super) fn tokens_written(&self, counted_by_peer: u32) -> u32 {
        if self.done_seen() {
            counted_by_peer
        } else {
            self.emitted()
        }
    }

    /// Tokens the peer says it sent that have not been emitted.
    pub(super) fn missing(&self) -> u32 {
        self.expected_total
            .map(|t| t.saturating_sub(self.next_seq))
            .unwrap_or(0)
    }

    /// Did tokens the peer actually SENT fail to arrive?
    ///
    /// The only honest truncation oracle, and deliberately NOT
    /// `usage.completion_tokens > emitted()`. That figure counts tokens the
    /// model GENERATED, while the serving node skips forwarding any whose text
    /// is empty (`dispatch/remote_generate.rs`: `if evt.text.is_empty()
    /// { continue; }`) — so the two differ BY CONSTRUCTION on any reply
    /// containing tokens that decode to nothing. The done token carries
    /// `streamed_count`, which is what this compares against.
    ///
    /// The tokens that decode to nothing are MULTI-BYTE CHARACTERS.
    /// `decode_token` accumulates bytes in a `carry` buffer and returns empty
    /// until the codepoint completes, so one CJK character or emoji is several
    /// generated tokens and ONE sent token. Pure ASCII has almost none, which
    /// is why the counts agreed in testing and the fault stayed hidden.
    ///
    /// Measured against the released v0.3.135, same data dir, only the binary
    /// changed (gotcha #416): "one sentence in Chinese" answered
    /// `503 Reply truncated in transit: 1 of 3 tokens arrived`, and five emoji
    /// answered `9 of 12`. Both replies had arrived COMPLETE. The hint told the
    /// user their answer was lost and to try a different machine — advice that
    /// could never help, for a reply that was already correct. The product
    /// ships 21 locales and most are multi-byte, so this refused a large share
    /// of non-English replies from peer-held models.
    ///
    /// An unsequenced peer cannot say what to expect, so it can never be judged
    /// truncated — the same degradation `is_complete` makes.
    pub(super) fn truncated(&self) -> bool {
        self.sequenced && self.missing() > 0
    }

    /// How many content tokens the peer says it sent. Falls back to what
    /// arrived, so an error message can never read "3 of 0".
    pub(super) fn sent_by_peer(&self) -> u32 {
        self.expected_total.unwrap_or_else(|| self.emitted())
    }

    pub(super) fn emitted(&self) -> u32 {
        self.next_seq
    }

    pub(super) fn buffered(&self) -> usize {
        self.pending.len()
    }

    /// Is the next token to emit one the peer has (or says it has) sent, but
    /// that has not arrived? True when later tokens are buffered behind it,
    /// or when the done token promised more than has been emitted. Only ever
    /// true for a sequenced peer — an unsequenced one has no holes, only
    /// arrival order.
    pub(super) fn has_hole(&self) -> bool {
        self.sequenced && (!self.pending.is_empty() || self.missing() > 0)
    }

    /// The range `[from, to)` to ask the peer to resend: from the next token
    /// to emit up to the first token already buffered, or to the total the
    /// done token announced. `None` when there is nothing to ask for.
    pub(super) fn resend_range(&self) -> Option<(u32, u32)> {
        if !self.has_hole() {
            return None;
        }
        let from = self.next_seq;
        let to = self
            .pending
            .keys()
            .next()
            .copied()
            .or(self.expected_total)?;
        (to > from).then_some((from, to))
    }
}

/// Asks for a resend per reply before the requester falls back to waiting the
/// old deadlines out. Each ask costs one round trip; four cover a hole that
/// is itself lossy without letting a dead peer hold the request for long.
const MAX_RESEND_ASKS: u32 = 4;

/// Whether, and how often, to ask the serving peer to fill a hole.
///
/// Pure so the policy can be pinned without a network: it decides only
/// "may I ask again", given what the peer advertised. `SWARMLLM_RESEND_TOKENS=0`
/// answers no unconditionally — the A/B switch that shows the truncation
/// coming back inside one binary.
pub(super) struct ResendPolicy {
    supported: bool,
    asks: u32,
}

impl ResendPolicy {
    pub(super) fn new(peer_supports_resend: bool) -> Self {
        Self {
            supported: peer_supports_resend && !resend_disabled_by_env(),
            asks: 0,
        }
    }

    /// May an ask be made now? True while the peer supports it and the
    /// budget is not spent.
    pub(super) fn can_ask(&self) -> bool {
        self.supported && self.asks < MAX_RESEND_ASKS
    }

    /// Spend one ask. Returns false, spending nothing, when none is allowed.
    pub(super) fn ask(&mut self) -> bool {
        if !self.can_ask() {
            return false;
        }
        self.asks += 1;
        true
    }

    pub(super) fn asks(&self) -> u32 {
        self.asks
    }
}

/// `SWARMLLM_RESEND_TOKENS=0` disables asking for resends on this node, so a
/// lost token truncates the reply the way it did before — the control arm
/// for `examples/dropped_token_test.sh`. Read once.
fn resend_disabled_by_env() -> bool {
    use std::sync::OnceLock;
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        std::env::var("SWARMLLM_RESEND_TOKENS")
            .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
            .unwrap_or(false)
    })
}

/// How long to wait on a hole before asking for a resend: a few round trips
/// to the peer, so ordinary reordering settles on its own, bounded so a lost
/// token costs seconds rather than the 15 s straggler wait.
const HOLE_WAIT_MIN: Duration = Duration::from_secs(1);
const HOLE_WAIT_MAX: Duration = Duration::from_secs(5);

pub(super) fn hole_wait(peer_latency_ms: Option<u32>) -> Duration {
    Duration::from_millis(u64::from(peer_latency_ms.unwrap_or(0)) * 4)
        .clamp(HOLE_WAIT_MIN, HOLE_WAIT_MAX)
}

/// Which hand-off a `RemoteGenerateRequest` makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HandOff {
    /// The whole model, to the one peer holding it ([`eligible`]).
    WholeModel,
    /// A split none of which is ours, to the holder of its first layers, which
    /// LEADS it among its own peers ([`delegation_eligible`]).
    ///
    /// The requester reads a failure differently from a whole-model one: the
    /// error may be about a peer the delegate chose, so it retracts no claim
    /// and bars nobody, and the reply's speed is the delegate's PLAN's, not
    /// the delegate's — so it is not recorded as the delegate's.
    DelegatedSplit,
}

/// A peer handed the WHOLE model answered that it cannot serve it (#378). It
/// holds every layer, so the re-plan holds it to fewer layers than the model
/// has — never bars it. Barred, the re-plan lost the model's only holder past
/// this node's layers: Llama 3.3 70B handed to an Australian peer that holds
/// all 80 layers was refused for memory (37,841 MB against 31,780), and the
/// re-plan answered "no reachable node holds layers 16-79" — the same peer had
/// run [16..80) minutes before (2026-10-30).
///
/// The answer arrives as text, and a memory refusal and a worker that cannot
/// start share `Service unavailable`, so the hold is the one fact both give: not
/// ALL of it. Counted as `Unsaid` — no unit was stated — so the bound is the
/// tighter of the count and the weighed charge, below the whole model whatever
/// a range's tables weigh. The re-plan then asks the peer before its pass
/// (`prompt_admission`, #252 (b)), which answers what DOES load; a peer whose
/// worker cannot start fails that segment and is barred there, one attempt
/// later than before. `SWARMLLM_WHOLE_REFUSAL=bar` bars it, as before — the A/B.
pub(crate) fn after_the_whole_model_was_refused(
    state: &crate::daemon::SharedState,
    request_id: uuid::Uuid,
    segment: &crate::types::PipelineSegment,
) {
    let (start, end) = segment.layer_range;
    let bar = std::env::var("SWARMLLM_WHOLE_REFUSAL").is_ok_and(|v| v.trim() == "bar");
    if bar || end <= start.saturating_add(1) {
        state.blacklist_holder_for_request(request_id, &segment.node_id);
        return;
    }
    state.note_peer_prompt_refusal(
        request_id,
        &segment.node_id,
        crate::daemon::state::PeerPromptFit {
            from: start,
            layers: end - start - 1,
            counted: swarmllm_types::LayersCounted::Unsaid,
        },
    );
    tracing::info!(
        %request_id,
        peer = %segment.node_id,
        layers = format!("[{start}..{end})"),
        "DIAG: the peer handed the whole model cannot serve it — re-planning with that peer held \
         to fewer layers, not barred"
    );
}

/// A peer refused, for memory, to load the part of a split it was sent. Is it
/// held to the layers it does have room for on the re-plan, rather than barred
/// (`true`), as one that refuses up front is (#252 (b)) and one handed the
/// whole model is ([`after_the_whole_model_was_refused`])?
///
/// Barred, the re-plan lost a computer that had said "12 layers need 6,076 MB,
/// my budget is 5,460": Qwen3.6 35B on 2026-12-26 took a Mac's room for ten
/// layers with it, the others held 36 of the 40 between them, and the request
/// failed with a chain through that Mac still open.
///
/// - The refusal's own figures say how many of the asked layers would load
///   (`router::layers_a_refused_load_has_room_for`).
/// - A worker that could not GROW still runs what it has loaded, any of it: the
///   layers the peer last said it holds.
/// - Anything else — a dead worker, a card out of memory, silence — states no
///   count, and the caller bars the peer as before.
///
/// **Once a request.** A peer that had already counted for this request and
/// refuses again is barred: its count did not hold, and a third plan around a
/// fourth count is a slow way to the same end. Never this computer, whose own
/// loader's verdict has its own path (`note_local_memory_refusal`).
///
/// Prior art: a kubelet that turns a pod away states what was asked for, used
/// and allowed, and the node stays schedulable; a scheduler reading a stale
/// cache then picks it again (Red Hat bug 2022507) — so the figures go into the
/// next plan here. Petals bans the whole server for 15 s, which is the shape
/// this replaces. A/B `SWARMLLM_FORWARD_REFUSAL=bar`.
pub(crate) fn a_refused_part_is_held_to_what_fits(
    state: &crate::daemon::SharedState,
    request_id: uuid::Uuid,
    node: &crate::types::NodeId,
    model: &crate::types::ModelId,
    asked: (u32, u32),
    refusal: &str,
) -> bool {
    use crate::daemon::state::PeerPromptFit;
    use swarmllm_types::LayersCounted;
    if node == state.identity.node_id()
        || std::env::var("SWARMLLM_FORWARD_REFUSAL").is_ok_and(|v| v.trim() == "bar")
        || state
            .peer_prompt_fits_for_request(request_id, node)
            .iter()
            .any(|fit| fit.counted != LayersCounted::Unsaid)
    {
        return false;
    }
    let (layers, counted) = if let Some(fit) =
        crate::inference::router::layers_a_refused_load_has_room_for(refusal, asked)
    {
        (fit, LayersCounted::Loading)
    } else if crate::inference::router::a_worker_had_no_room_to_grow(refusal) {
        let loaded = state
            .peer_registry
            .get(node)
            .and_then(|p| p.capability.as_ref().map(|c| c.layers_loaded_of(&model.0)))
            .unwrap_or(0);
        // As many as were asked, or more, rules nothing out: the same part
        // would be sent again.
        if loaded >= asked.1.saturating_sub(asked.0) {
            return false;
        }
        (loaded, LayersCounted::Caches)
    } else {
        return false;
    };
    if layers == 0 {
        return false;
    }
    state.note_peer_prompt_refusal(
        request_id,
        node,
        PeerPromptFit {
            from: asked.0,
            layers,
            counted,
        },
    );
    tracing::info!(
        %request_id,
        peer = %node,
        asked = format!("[{}..{})", asked.0, asked.1),
        layers_that_fit = layers,
        ?counted,
        "DIAG: a peer had no room for the part it was sent — a re-plan holds it to the layers it \
         has room for, not barred"
    );
    true
}

/// `SWARMLLM_DELEGATE_SPLIT=0` keeps every split coordinated here — the
/// control arm for measuring the delegated split in one binary. Read once.
fn delegation_switched_off() -> bool {
    use std::sync::OnceLock;
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        std::env::var("SWARMLLM_DELEGATE_SPLIT")
            .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
            .unwrap_or(false)
    })
}

/// Will the delegated split take this plan? The single answer
/// (`docs/FUTURE_WORK.md` #143).
///
/// The shape: several segments, NONE of them this node's — or, for a
/// conversation with a picture, even one (#741): the whole-model hand-off
/// carries the prompt as text, which no picture is in. Here the
/// coordinator sits inside every token's round trip while holding no layer —
/// the tail answers it and it starts the next token at the head — so a
/// requester far from machines that are close to EACH OTHER paid its own
/// distance per token (measured 0.35 tok/s Thailand↔Italy against 6.76 at
/// 18 ms). Handed to the head, the loop runs at the holders' distance and
/// only the finished tokens cross the requester's.
///
/// What must hold for it to be the SAME request, served as safely:
/// - the head advertises `features::DELEGATED_SPLIT` (an older node would
///   refuse it as a whole model it does not hold);
/// - prompt privacy is off — the raw prompt reaches the head either way, but
///   privacy keeps layer 0 HERE, which a node holding nothing cannot honour
///   anyway, and the boomerang is never this shape;
/// - this node's private mode is off: its scope is "who may serve MY
///   request", and a delegate plans among peers this node never checked;
/// - no `swarm_route` override: it is an instruction to THIS node's planner,
///   and the delegate could not follow it;
/// - the request is not itself one a peer delegated to us (never handed on).
pub(crate) fn delegation_eligible(exec: &PipelineExecutor) -> bool {
    if !exec.assignment.tp_groups.is_empty() {
        return false;
    }
    if !nothing_keeps_it_from_its_head(&exec.shared_state, &exec.request) {
        return false;
    }
    let segments = &exec.assignment.segments;
    // One computer that holds it all is handed the prompt as text ([`eligible`]),
    // which carries no picture: a conversation with one is led there instead.
    let has_pictures = crate::inference::vision::has_images(&exec.request.messages);
    if segments.is_empty() || (segments.len() < 2 && !has_pictures) {
        return false;
    }
    let me = exec.shared_state.identity.node_id();
    if segments.iter().any(|s| &s.node_id == me) {
        return false;
    }
    let head = &segments[0];
    if head.layer_range.0 != 0 {
        return false;
    }
    // Pictures go in the message itself, which a relay carries sealed and written
    // as numbers, past the size a message may be.
    if has_pictures
        && !(exec.may_hand_a_picture_to(&head.node_id)
            && exec.shared_state.reached_without_a_relay(&head.node_id))
    {
        return false;
    }
    // Advertising what it needs AND not having declined this model lately —
    // the planner prices a chain as led through the same question.
    exec.shared_state.peer_may_lead(
        &head.node_id,
        &exec.request.model_id,
        features_a_head_needs(&exec.request),
    )
}

/// What a head must advertise to lead this request: `DELEGATED_SPLIT`;
/// `CARRIED_ROUTE` where the request carries a `swarm_route` instruction —
/// an older head would plan without it (#318 (b)); `TEMPLATE_VARS` where it
/// carries template variables — an older head would render without them, and
/// a caller who turned thinking off would be sent a reply that thinks (#391).
/// The one answer, asked by the hand-off ([`delegation_eligible`]) and by the
/// planner pricing a chain as led (`PromptPlan::head_features` →
/// `RingFacts::leads_splits`), both through `SharedState::peer_may_lead` — so a
/// chain is never priced as led by a head the hand-off then passes over.
pub(crate) fn features_a_head_needs(request: &crate::types::InferenceRequest) -> u64 {
    use crate::types::features::{CARRIED_ROUTE, DELEGATED_SPLIT, TEMPLATE_VARS};
    let mut needed = DELEGATED_SPLIT;
    if request
        .route_override
        .as_ref()
        .is_some_and(|o| !o.is_noop())
    {
        needed |= CARRIED_ROUTE;
    }
    if request.template_vars.is_some() {
        needed |= TEMPLATE_VARS;
    }
    // A head that coordinates the split draws with the caller's `min_p`,
    // `repetition_penalty` and `seed` only where it reads them; an older head
    // would drop them without a word (field report 2026-12-11).
    if request.sampling_params.carries_extras() {
        needed |= crate::types::features::SAMPLING_EXTRAS;
    }
    needed
}

/// [`delegation_eligible`]'s conditions on the REQUEST — everything but the
/// plan's shape. The planner asks it before any plan exists, so a chain the
/// hand-off will take is PRICED as its head leading it
/// (`PromptPlan::head_may_lead` → `parallax::chain_is_led_by_its_head`,
/// FUTURE_WORK #3 (a)); the hand-off asks it again, so the two cannot
/// disagree about a request.
///
/// A conversation with pictures is priced as this node running it: whether its
/// head takes them is asked of the head's release, not of a feature the planner
/// can price by, so such a chain may be led and was priced slower than that.
pub(crate) fn request_may_be_led_by_its_head(
    state: &crate::daemon::SharedState,
    request: &crate::types::InferenceRequest,
) -> bool {
    !crate::inference::vision::has_images(&request.messages)
        && nothing_keeps_it_from_its_head(state, request)
}

/// [`request_may_be_led_by_its_head`], pictures or not.
fn nothing_keeps_it_from_its_head(
    state: &crate::daemon::SharedState,
    request: &crate::types::InferenceRequest,
) -> bool {
    if delegation_switched_off() {
        return false;
    }
    if request.lora_adapter.is_some() {
        return false;
    }
    // A peer delegated to us carries `lead_here`, so it is never handed on.
    // Any other instruction goes to the head with the request, for a head
    // that plans under it (`features_a_head_needs`, #318 (b)) — before that,
    // any instruction kept the request here, so a led split could not be
    // tested on chosen peers.
    if request.route_override.as_ref().is_some_and(|o| o.lead_here) {
        return false;
    }
    // The delegate renders the conversation itself from `messages`, so a
    // continuation — the reply so far appended to the prompt HERE — would be
    // lost; this node coordinates it instead (FUTURE_WORK #236).
    if request.continuation.is_some() {
        return false;
    }
    let encrypted = state.encrypted_pipeline_for_request(&request.model_id, request.id);
    if state
        .privacy_refuses_a_whole_hand_off(&request.model_id, encrypted)
        .is_some()
    {
        return false;
    }
    // Any restriction on where this request may go (private mode, a model kept
    // on this computer, a request kept here) keeps it off the hand-off, which
    // plans nothing more.
    crate::pool::scope::request_scope(state, &request.model_id, request.keep).is_none()
}

/// Would a plain question planned as `segments` be led by the computer with the
/// first layers — a split handed to it ([`delegation_eligible`]) or the model
/// whole there? Asked before there is a request, of what stands whatever it
/// says, so that computer reads what guesses beside those layers with them
/// (#782); one that says otherwise costs a read there or the room of a guesser
/// nobody asks.
pub(super) fn a_question_would_be_led_there(
    state: &crate::daemon::SharedState,
    model_id: &crate::types::ModelId,
    segments: &[crate::types::PipelineSegment],
    keep: crate::types::KeepAsked,
) -> bool {
    let me = state.identity.node_id();
    let [head, rest @ ..] = segments else {
        return false;
    };
    if head.layer_range.0 != 0 || segments.iter().any(|s| &s.node_id == me) {
        return false;
    }
    if rest.is_empty() {
        return true;
    }
    !delegation_switched_off()
        && state
            .privacy_refuses_a_whole_hand_off(model_id, state.encrypted_pipeline_for(model_id))
            .is_none()
        && crate::pool::scope::request_scope(state, model_id, keep).is_none()
        && state.peer_may_lead(
            &head.node_id,
            model_id,
            crate::types::features::DELEGATED_SPLIT,
        )
}

/// The first release that holds a reply to its JSON AFTER the thinking its
/// prompt opened (#712). An earlier one holds the thinking itself to it, and
/// the JSON or the tool call goes with the scratchpad no reader is shown, so it
/// is only asked for the format, in the prompt.
const HOLDS_JSON_AFTER_THINKING: &str = "0.3.359";

/// What a hand-off carries of the draw its reply is held to (#336, #587): the
/// JSON grammar and the scratchpad budget, both or neither — to a peer
/// advertising `features::HELD_DRAW` only. An older peer would ignore both and
/// write the reply unheld, as every hand-off did before; the receiver settles
/// both again before a draw is held to them (`dispatch::remote_generate`).
fn held_draw_for(
    sampling: &crate::types::SamplingParams,
    peer_holds: bool,
) -> (Option<crate::types::ReplyGrammar>, Option<u32>) {
    if !peer_holds {
        return (None, None);
    }
    (
        sampling.reply_grammar.as_deref().cloned(),
        sampling.scratchpad_budget,
    )
}

/// Will the whole-model hand-off take this plan? The single answer — the n-gram
/// loop, which runs earlier in `execute_distributed`, asks it too and stands
/// aside for every plan this says yes to.
pub(super) fn eligible(exec: &PipelineExecutor) -> bool {
    if !exec.assignment.tp_groups.is_empty() {
        return false;
    }
    // Single segment.
    if exec.assignment.segments.len() != 1 {
        return false;
    }
    // The sole segment must be remote. Local inference is handled by
    // `execute_local` which has its own faster path.
    if exec.assignment.segments[0].node_id == *exec.shared_state.identity.node_id() {
        return false;
    }
    request_may_be_handed_off(&exec.shared_state, &exec.request)
}

/// [`eligible`]'s conditions on the REQUEST — everything but the plan's shape.
/// The planner asks it before any plan exists, so a peer believed to hold
/// this prompt from an earlier hand-off is credited it only for a request the
/// hand-off will take (`cached_prefix::plan_prompt`, FUTURE_WORK #3 (c)) —
/// any other path to a whole model on a peer sends forwards, which never look
/// the cache up. The hand-off asks it again, so the two cannot disagree.
pub(crate) fn request_may_be_handed_off(
    state: &crate::daemon::SharedState,
    request: &crate::types::InferenceRequest,
) -> bool {
    // LoRA adapter, vision images.
    if super::request_disqualifies_fast_paths(request) {
        return false;
    }
    let model_id = &request.model_id;
    // Ask the one accessor. Re-deriving it from the per-model map missed the
    // automatic case (`encrypted_pipeline_auto`), so a model with
    // privacy in force did not disqualify the fast path here — the path that
    // puts the RAW PROMPT on the wire to a peer.
    //
    // The REQUEST form, which is the one the scheduler planned with: under a
    // `swarm_route` override that releases this node's shards, the automatic
    // default steps aside (an explicit per-model or global setting still
    // applies — `encrypted_pipeline_for_request`). Asking the model-only form
    // here disagreed with the plan: the scheduler handed the whole model to one
    // peer, and this refused the hand-off, so the request ran one round trip
    // per token instead (2026-09-27, the spread benchmark's peer arm).
    let encrypted_for_model = state.encrypted_pipeline_for_request(model_id, request.id);
    // The peer would render the prompt from its text, which either privacy
    // setting rules out — the one question every whole hand-off asks.
    state
        .privacy_refuses_a_whole_hand_off(model_id, encrypted_for_model)
        .is_none()
}

/// Base budget for the first token: connection, queueing and the decode of a
/// short prompt on a peer believed WARM. A peer that may first have to load the
/// model is given `LoadAllowance` on top — this base used to claim the load as
/// well, and 120 s did not cover one on a busy machine (FUTURE_WORK #129).
const FIRST_TOKEN_TIMEOUT: Duration = Duration::from_secs(120);
/// Extra first-token budget per estimated prompt token.
///
/// This budget was originally flat, sized against how long *generation* takes.
/// It ignored prefill, which is linear in prompt length: a ~600-token prompt
/// measured 285s on a 6-core CPU node that was working perfectly normally, so
/// the flat 120s budget expired mid-prefill, the request retried, and failed
/// again — a long prompt could not succeed on a modest node at all.
const PREFILL_ALLOWANCE_PER_TOKEN: Duration = Duration::from_millis(500);
/// Ceiling on the first-token budget, so a genuinely dead peer is still
/// detected in bounded time no matter how long the prompt is.
const FIRST_TOKEN_TIMEOUT_MAX: Duration = Duration::from_secs(600);
/// What a peer's own measured read of a prompt is multiplied by before the wait
/// is sized from it (#430): the measurement is a FLOOR (the lesser of two
/// samples, or a wait that ran out), so the read itself can take longer.
const MEASURED_READ_MARGIN: u32 = 2;
/// Ceiling on a wait sized from a measured read. Past it the reply is not worth
/// waiting for; a caller who stops reading is still noticed at once (the wait
/// is watched for a cancel). A worker holds a cache whose prompt pass ran for
/// this long too (`split::kv_cache::PROMPT_PASS_HOLD`, #448), so the wait is
/// never longer than what it waits for is kept.
pub(crate) const MEASURED_FIRST_TOKEN_MAX: Duration = Duration::from_secs(3600);

/// How long a first-token wait lasts, at least, past the peer's last report
/// that its prompt read MOVED (#430, `SwarmMessage::PromptProgress`). A report
/// comes at most every `prompt_progress::EVERY` (2 s), and the worker's read
/// moves layer by layer, so this is a layer of a long prompt on a slow
/// processor with room to spare — a read that stops moving for it has
/// stalled. Where the reports showed a longer layer, twice the longest gap
/// between two of them (`PROGRESS_GAPS_ALLOWED`).
const PROMPT_PROGRESS_SILENCE: Duration = Duration::from_secs(120);

/// The silence allowed past the last report, in the longest gaps seen
/// between two that moved: TCP's retransmission timer is sized from the round
/// trips it measured, never one constant (RFC 6298 § 2). One layer's read on
/// the rig took ~40 s; a model of few layers reading a long prompt on a slow
/// processor can take longer than [`PROMPT_PROGRESS_SILENCE`] for one.
const PROGRESS_GAPS_ALLOWED: u32 = 2;

/// The first-token deadline as the peer's reports leave it: the budget's
/// own (`base`), or later — the silence past the last report that advanced
/// ([`PROMPT_PROGRESS_SILENCE`], or [`PROGRESS_GAPS_ALLOWED`] of its longest
/// gap), never past [`MEASURED_FIRST_TOKEN_MAX`] from the send. A report only
/// ever lengthens the wait (a peer that says nothing is waited for exactly as
/// before), and the ceiling holds a peer that reports for ever or slowly.
pub(super) fn first_token_deadline_after(
    base: std::time::Instant,
    sent_at: std::time::Instant,
    last_advance: Option<crate::daemon::state::prompt_progress::LastAdvance>,
) -> std::time::Instant {
    match last_advance {
        Some(last) => {
            let silence =
                PROMPT_PROGRESS_SILENCE.max(last.longest_gap.saturating_mul(PROGRESS_GAPS_ALLOWED));
            base.max((last.at + silence).min(sent_at + MEASURED_FIRST_TOKEN_MAX))
        }
        None => base,
    }
}

/// `SWARMLLM_PROMPT_PROGRESS=0` asks no peer for prompt progress (#430), so a
/// first-token wait is the fixed budget it was — the control arm. Read once.
fn prompt_progress_disabled_by_env() -> bool {
    use std::sync::OnceLock;
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        std::env::var("SWARMLLM_PROMPT_PROGRESS")
            .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
            .unwrap_or(false)
    })
}

/// What this node has measured of a peer reading a prompt of this length.
///
/// A REQUIRED argument of [`first_token_timeout`]: the 600 s ceiling alone was a
/// minimum prompt speed nobody chose — a sole holder that reads a 27B's
/// 4,110-token prompt at 7-9 tok/s failed every such request, knowably in
/// advance (#430, `architecture.md` § Timeouts).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum MeasuredRead {
    /// Nothing measured for this shape: a split led by its head, an HTTP
    /// forward, a peer never timed reading a long prompt of this model.
    Unknown,
    /// The least time the peer has been seen to take for a prompt this long.
    AtLeast(Duration),
}

impl MeasuredRead {
    /// The peer's believed floor for reading `prompt_tokens` through `layers`
    /// layers of `model_id` whole (`SharedState::observed_whole_prompt_floor_ms_per_layer_token`,
    /// first-hand: a wait it ran out of counts as at least itself).
    pub(crate) fn of_whole_model(
        state: &crate::daemon::state::SharedState,
        node: &crate::types::NodeId,
        model_id: &crate::types::ModelId,
        layers: u32,
        prompt_tokens: usize,
    ) -> Self {
        match state.observed_whole_prompt_floor_ms_per_layer_token(node, model_id) {
            Some(ms) if ms.is_finite() && ms > 0.0 => {
                let read_ms = f64::from(ms) * f64::from(layers) * prompt_tokens as f64;
                // Saturates at the ceiling: anything past it is capped there.
                Self::AtLeast(Duration::from_millis(
                    read_ms.min(MEASURED_FIRST_TOKEN_MAX.as_millis() as f64) as u64,
                ))
            }
            _ => Self::Unknown,
        }
    }
}
/// Fallback characters-per-token divisor, used only when the model's tokenizer
/// isn't available locally (the coordinator of a remote generate often holds no
/// shard of the model, so it has no header to load one from).
///
/// Deliberately pessimistic. Latin prose runs about 4 characters per token, but
/// this must not under-budget the scripts this project ships locales for —
/// Chinese and Japanese are close to 1 character per token, so a divisor tuned
/// for English would silently reintroduce the premature timeout for exactly
/// those users. Overestimating only lengthens the wait, and the ceiling bounds
/// the damage.
const PROMPT_CHARS_PER_TOKEN: usize = 2;

/// First-token budget for a prompt of `prompt_tokens` tokens.
///
/// Only ever extends the base budget, never shortens it, so short prompts keep
/// exactly the previous behaviour.
///
/// `load` is what the answer may wait behind before any of that starts: a
/// machine that must first read the model into memory. Added ON TOP of the
/// ceiling, as the segment path does — a cold load is not prompt work and must
/// not be clipped away by the prompt's cap. Required, so no caller can wait on
/// a peer's first answer without having asked whether that peer is cold.
///
/// `read` is what the peer has been MEASURED to take for a prompt this long
/// (#430). Where it is known the wait is at least twice it, past the 600 s
/// ceiling up to an hour — never shorter than the prompt-scaled allowance, so a
/// fast measurement takes nothing away. A wait that still runs out is itself a
/// sample (a right-censored read: `note_whole_prompt_floor`'s `ran_out`), which
/// raises the floor (averaged in, α 0.3), so the next wait is longer — as TCP's
/// retransmission timer is sized from the measured round trip and backed off on
/// each expiry (RFC 6298 § 5.5), where a fixed wait would fail a slow but
/// working peer for ever.
pub(crate) fn first_token_timeout(
    prompt_tokens: usize,
    load: super::LoadAllowance,
    read: MeasuredRead,
) -> Duration {
    let tokens = u32::try_from(prompt_tokens).unwrap_or(u32::MAX);
    let allowance = FIRST_TOKEN_TIMEOUT
        .saturating_add(PREFILL_ALLOWANCE_PER_TOKEN.saturating_mul(tokens))
        .min(FIRST_TOKEN_TIMEOUT_MAX);
    let measured = match read {
        MeasuredRead::Unknown => Duration::ZERO,
        MeasuredRead::AtLeast(floor) => FIRST_TOKEN_TIMEOUT
            .saturating_add(floor.saturating_mul(MEASURED_READ_MARGIN))
            .min(MEASURED_FIRST_TOKEN_MAX),
    };
    allowance.max(measured).saturating_add(load.duration())
}

/// The shortest prompt whose whole hand-off times the peer's prompt rate
/// ([`whole_prompt_floor`]): two of a split's prompt pieces. Below it the wait
/// is mostly the round trip and the first step, and what the floor exists for —
/// a long prompt a peer reads slowly (#430) — is not what it measures.
const WHOLE_PROMPT_FLOOR_MIN_TOKENS: usize = 1024;

/// What a whole hand-off's first-token wait says of the peer's prompt rate, in
/// ms per layer and token (#430): the wait less the round trip and one step of
/// the reply, over the model's layers and the prompt's tokens. A LOWER bound —
/// the peer may have held part of the prompt, and a wait that ran out
/// (`one_step_ms` 0) stopped before the read did — so it is kept only as a
/// floor under the peer's whole-model price (`ModelSpeed::note_whole_prompt_read`).
/// Prior art: Petals times a prompt pass apart from a decode step and routes
/// by each (`forward_rps`, `server/throughput.py`); a wait that ran out is a
/// right-censored duration.
fn whole_prompt_floor(
    waited_ms: u64,
    round_trip_ms: Option<u32>,
    one_step_ms: u64,
    layers: u32,
    prompt_tokens: usize,
) -> Option<f32> {
    if layers == 0 || prompt_tokens < WHOLE_PROMPT_FLOOR_MIN_TOKENS {
        return None;
    }
    let read_ms = waited_ms
        .saturating_sub(u64::from(round_trip_ms.unwrap_or(0)))
        .saturating_sub(one_step_ms);
    (read_ms > 0).then_some(read_ms as f32 / (layers as f32 * prompt_tokens as f32))
}

/// Record [`whole_prompt_floor`] for `segment`'s peer, the whole of `model_id`;
/// `ran_out`: no first token came within the wait.
fn note_whole_prompt_floor(
    state: &crate::daemon::state::SharedState,
    segment: &crate::types::PipelineSegment,
    model_id: &crate::types::ModelId,
    waited_ms: u64,
    one_step_ms: u64,
    prompt_tokens: usize,
    ran_out: bool,
) {
    let layers = segment.layer_range.1.saturating_sub(segment.layer_range.0);
    let round_trip_ms = state
        .peer_registry
        .get(&segment.node_id)
        .and_then(|p| p.round_trip_ms());
    if let Some(floor) =
        whole_prompt_floor(waited_ms, round_trip_ms, one_step_ms, layers, prompt_tokens)
    {
        tracing::debug!(
            peer = %segment.node_id,
            model = %model_id,
            waited_ms,
            prompt_tokens,
            one_step_ms,
            ran_out,
            floor_ms_per_layer_token = floor,
            "remote-generate: a whole hand-off's prompt read timed"
        );
        state.note_whole_prompt_read(&segment.node_id, model_id, floor, ran_out);
    }
}

/// What a whole hand-off's reply, delivered intact, tells this node of
/// `segment`'s peer: its steady decode rate (tokens after the first, at least
/// two), its prompt floor where the wait may time it (`prompt_floor_tokens`,
/// #430), and — whatever the reply's length — that the model is resident
/// there. A one-token answer takes no sample, and marked only through one it
/// left its peer cold for every later wait (`SharedState::note_peer_model_resident`).
/// The mark comes after the sample, so the first sample is judged as before.
fn note_a_whole_reply(
    state: &crate::daemon::state::SharedState,
    segment: &crate::types::PipelineSegment,
    model_id: &crate::types::ModelId,
    first_token_after: Duration,
    reply_took: Duration,
    completion_tokens: u32,
    prompt_floor_tokens: Option<usize>,
) {
    let steady = reply_took.saturating_sub(first_token_after);
    let layers = segment.layer_range.1.saturating_sub(segment.layer_range.0);
    let mut one_step_ms = 0;
    if delegated_sample_is_usable(false, completion_tokens, layers) {
        let per_token_ms = steady.as_millis() as u64 / u64::from(completion_tokens - 1);
        one_step_ms = per_token_ms;
        state.record_peer_segment_latency(
            &segment.node_id,
            model_id,
            crate::daemon::state::WorkKind::Delegated,
            per_token_ms,
            layers,
            0,
            None,
            true,
        );
    }
    if let Some(tokens) = prompt_floor_tokens {
        note_whole_prompt_floor(
            state,
            segment,
            model_id,
            first_token_after.as_millis() as u64,
            one_step_ms,
            tokens,
            false,
        );
    }
    state.note_peer_model_resident(&segment.node_id, model_id);
}

/// What a split another computer LED — a delegated split, delivered intact —
/// yielded a pass, for the price of the next chain its head leads
/// (`SplitRounds::record_led`, FUTURE_WORK #492): its decode after the first
/// token on this node's clock — what the reader waited, never the head's own
/// report, since a peer's timing is a floor, never a discount — over the price
/// of one pass the plan was chosen at (`parallax::led_pass_ms`, kept on the
/// request's trace). Nothing where the plan was not priced as led, or the
/// reply was a single token.
fn note_a_led_split(
    state: &crate::daemon::state::SharedState,
    request: &crate::types::InferenceRequest,
    decode: Duration,
    completion_tokens: u32,
) {
    let Some(pass_ms) = state.led_pass_price_of(request.id) else {
        return;
    };
    let Some(rounds) = led_rounds(completion_tokens, decode, pass_ms) else {
        return;
    };
    let kind = super::reply_kind(request);
    tracing::info!(
        request_id = %request.id,
        model = %request.model_id,
        completion_tokens,
        decode_ms = decode.as_millis() as u64,
        pass_ms,
        rounds,
        reply_kind = ?kind,
        tokens_per_pass = completion_tokens as f32 / rounds as f32,
        "DIAG: a split another computer led, timed here against the price of a pass \
         (split_rounds::record_led)"
    );
    state
        .metrics
        .split_rounds
        .record_led(&request.model_id.0, kind, completion_tokens, rounds);
}

/// The passes a led split's reply took at `pass_ms` each: the prompt pass,
/// which yields the first token, and the decode after it over the price of a
/// pass, at least one. A head that guesses nothing at the priced pace reads
/// one pass a token. `None` for a reply of one token (no decode was timed) or
/// a price that is not a price.
pub(super) fn led_rounds(tokens: u32, decode: Duration, pass_ms: f32) -> Option<u32> {
    if tokens < 2 || !(pass_ms.is_finite() && pass_ms > 0.0) {
        return None;
    }
    let passes = (decode.as_secs_f64() * 1000.0 / f64::from(pass_ms))
        .round()
        .clamp(1.0, f64::from(u32::MAX - 1));
    Some(1 + passes as u32)
}

/// How often a wait for a peer's first token looks up whether the peer is
/// still connected.
///
/// A serving node aborts a hand-off the moment its last connection to the
/// requester closes — there is no route left to send tokens back on
/// (`connections::handle_connection_closed`). The requester kept waiting out
/// the whole first-token budget all the same, and that budget now includes a
/// cold-load allowance of minutes. Waking this often turns "the peer left" into
/// a retry within seconds, without touching the budget a working peer gets.
const PEER_PRESENCE_CHECK: Duration = Duration::from_secs(5);

/// What a wait for a peer's first token does when one of its slices runs out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FirstTokenWait {
    /// Still inside the budget and the peer is still connected: wait again,
    /// at most this long.
    Again(Duration),
    /// The peer's last connection has closed — it has dropped the request.
    PeerLeft,
    /// The budget is spent.
    Expired,
}

/// Decide [`FirstTokenWait`] at `now`. Pure, so the rule is tested without a
/// network.
fn first_token_wait(
    now: std::time::Instant,
    deadline: std::time::Instant,
    peer_connected: bool,
) -> FirstTokenWait {
    if now >= deadline {
        FirstTokenWait::Expired
    } else if !peer_connected {
        FirstTokenWait::PeerLeft
    } else {
        FirstTokenWait::Again((deadline - now).min(PEER_PRESENCE_CHECK))
    }
}

/// Estimate the prompt's token count from characters, for when the tokenizer
/// isn't loadable. Counts `chars()`, not bytes — a byte-length divisor would
/// under-count multi-byte scripts by the very factor that makes them expensive.
pub(crate) fn estimate_prompt_tokens(prompt: &str) -> usize {
    prompt.chars().count().div_ceil(PROMPT_CHARS_PER_TOKEN)
}
/// Between-token timeout once generation has started. Generous to accommodate
/// slow prefill-then-decode transitions on big models.
const INTER_TOKEN_TIMEOUT: Duration = Duration::from_secs(60);

/// How long to keep waiting for content tokens that the server has already
/// sent but that have not arrived yet.
///
/// Every token is an independent request_response send, so the "done" token can
/// overtake tokens still in flight. Once done arrives the server has finished,
/// the stragglers are already on the wire, and this only has to cover transit —
/// generous at any real RTT (the worst peer observed was ~6s), while bounding
/// the wait when a send was genuinely dropped.
const STRAGGLER_TIMEOUT: Duration = Duration::from_secs(15);

/// The first of `runs` — a computer and the layers it is to run — with a part its computer is not among the `holders` of any more.
///
/// A plan is made from what computers say they hold, and a wait can outlive it: on 2026-12-26 a question for a 35B waited 109 s for the head's
/// answer, a later computer of the plan had given a part back 19 s in and said so, and the plan was driven all the same.
fn lost_a_part(
    manifest: &crate::types::ModelManifest,
    runs: impl Iterator<Item = (crate::types::NodeId, (u32, u32))>,
    holders: impl Fn(u32) -> Vec<crate::types::NodeId>,
) -> Option<(crate::types::NodeId, (u32, u32))> {
    let runs: Vec<_> = runs.collect();
    manifest
        .shards
        .iter()
        .filter(|part| part.index != crate::types::MMPROJ_SHARD_INDEX)
        .find_map(|part| {
            let mut reads = runs
                .iter()
                .filter(|(_, (start, end))| {
                    crate::inference::shard_layout::part_serves_layers(
                        part.layer_range,
                        *start,
                        *end,
                        manifest.num_layers,
                    )
                })
                .peekable();
            reads.peek()?;
            let held_by = holders(part.index);
            reads.find(|(node, _)| !held_by.contains(node)).cloned()
        })
}

impl PipelineExecutor {
    /// Try the remote-generate fast path. Returns `Ok(None)` if preconditions
    /// aren't met (caller falls back to `execute_distributed`'s standard
    /// loop). Returns `Ok(Some(_))` on success.
    /// The peer running the whole model refused `err_msg` as longer than the
    /// context it serves — and that is below the model's own, so another
    /// machine, this one included, may serve it: bar the peer from this
    /// request and answer the variant the router re-plans. `None` for any other
    /// error, and for a refusal at the model's declared limit, which every
    /// holder would give (`every_holder_would_refuse` decides both, for
    /// segments and here).
    ///
    /// The whole-model half of #111. A delegate on the shipped 8192 default
    /// answered a 9000-token prompt with its own ceiling, the coordinator
    /// returned it as the request's 400, and a model that declares 32768 was
    /// never tried anywhere else.
    fn longer_than_this_peer_serves(
        &self,
        err_msg: &str,
        segment: &crate::types::PipelineSegment,
    ) -> Option<SwarmError> {
        let refusal = crate::error::served_context_refusal(err_msg)?;
        let declared = self
            .shared_state
            .model_declared_context(&segment.shard_id.model_id);
        if super::every_holder_would_refuse(err_msg, declared).is_some() {
            return None;
        }
        // Kept past this request (#598): the next one is not handed to it.
        self.shared_state.note_peer_refused_past(
            &segment.node_id,
            &segment.shard_id.model_id,
            refusal.limit,
        );
        self.shared_state
            .blacklist_holder_for_request(self.request.id, &segment.node_id);
        tracing::info!(
            request_id = %self.request.id,
            peer = %segment.node_id,
            tokens = refusal.tokens,
            peer_limit = refusal.limit,
            declared = ?declared,
            "remote-generate: the peer serves a shorter conversation than this one \
             — re-planning without it"
        );
        Some(SwarmError::LongerThanPeerServes(
            super::distributed::longer_than_the_swarm_serves_text(
                refusal.tokens,
                refusal.limit,
                segment.layer_range,
            ),
        ))
    }

    pub(super) async fn try_remote_generate_fastpath(
        &mut self,
        token_tx: Option<StreamingTokenTx>,
    ) -> Result<Option<InferenceOutput>, SwarmError> {
        if !eligible(self) {
            return Ok(None);
        }
        let wire_id = self.request.id;
        let result = self
            .run_hand_off(token_tx, HandOff::WholeModel, wire_id, Vec::new())
            .await;
        if result.is_err() {
            // What that peer's cache holds is no longer known (#3 (c)).
            super::handoff_prompt_cache::forget(
                &self.assignment.segments[0].node_id,
                &self.request.model_id,
            );
        }
        result
    }

    /// Hand a split none of which is ours to the holder of its first layers,
    /// which leads it and streams the reply back (`delegation_eligible`).
    ///
    /// `Ok(None)` — run this same plan here instead — when the plan is not
    /// that shape, and when the delegate SAID no before a single token of the
    /// reply arrived: it declined (it no longer holds the first layers, its
    /// router could not plan, its queue was full) or sent another error. Each
    /// leaves this node able to coordinate the plan it already has, and
    /// nothing has been shown to the caller twice. A delegate that went SILENT
    /// before its first token is different (#617 (b)): it is barred from this
    /// request where the silence is read, and the plan names it as segment 0,
    /// so driving that plan would wait on it a second time — the error goes
    /// back to the router, which re-plans without it. A failure after tokens
    /// arrived is the request's, exactly as for a whole-model hand-off.
    /// A decline is remembered per (head, model) (`declined_leads`): later
    /// requests neither hand that head the model nor price a chain as led by
    /// it until the wait ends, and a split it leads forgets it.
    pub(super) async fn try_delegated_split(
        &mut self,
        token_tx: Option<StreamingTokenTx>,
    ) -> Result<Option<InferenceOutput>, SwarmError> {
        if !delegation_eligible(self) {
            return Ok(None);
        }
        let Some(pictures) = self.pictures_for_the_head().await? else {
            return Ok(None);
        };
        let head = self.assignment.segments[0].node_id.clone();
        tracing::info!(
            request_id = %self.request.id,
            delegate = %head,
            segments = self.assignment.segments.len(),
            pictures = pictures.len(),
            "delegated split: this node holds none of the plan — handing it to the \
             holder of its first layers to lead"
        );
        self.hand_off_emitted = 0;
        // Its own id on the wire, per ATTEMPT. After a fallback this node sends
        // its OWN forwards to the delegate under the request id, so a cancel
        // of the abandoned hand-off — or a late token from it — must not be
        // able to name them; and a router retry that delegates again must not
        // collect the first attempt's stragglers (`arch-scheduling.md` § "State
        // that belongs to an ATTEMPT").
        let wire_id = uuid::Uuid::new_v4();
        let outcome = self
            .run_hand_off(token_tx, HandOff::DelegatedSplit, wire_id, pictures)
            .await;
        if outcome.is_err() {
            // Whatever the delegate is still doing is for nobody now: a reply
            // this node has failed, or a plan it is about to run itself.
            self.shared_state.streaming_token_txs.remove(&wire_id);
            if let Some(target) = self.shared_state.resolve_peer_id_bytes(&head) {
                let _ = self
                    .network_tx
                    .send(NetworkCommand::SendDirectMessage {
                        target_peer_bytes: target,
                        message: crate::types::SwarmMessage::CancelInference(
                            swarmllm_types::CancelInference {
                                request_id: wire_id,
                            },
                        ),
                        delivery_request_id: None,
                    })
                    .await;
            }
        }
        if outcome.is_ok() || self.hand_off_emitted > 0 {
            // It led: whatever it declined before is forgotten, and the plan's
            // peers are its to release (`PipelineExecutor::led_elsewhere`).
            self.shared_state
                .note_head_led(&head, &self.request.model_id);
            self.led_elsewhere = true;
        }
        match outcome {
            Err(e) if self.hand_off_emitted == 0 && self.plan_names_a_barred_peer() => {
                // The delegate went silent before its first token and was
                // barred from this request where that was read (#617 (b)). The
                // plan this node holds starts on it, so running it here would
                // send segment 0 to the same silent computer and wait a second
                // budget: 2026-12-16, a 27B's head was a processor still
                // loading 30 layers, timed out at 637 s, and the same plan was
                // then driven from here for another 600 s — no token in 15
                // minutes. The router re-plans without it instead
                // (`router::peer_went_silent`, the first re-plan free).
                // Prior art: Petals' `sequence_manager` bans a server that
                // timed out and re-plans the route around it; Envoy's
                // `previous_hosts` retries on a different host — neither
                // resends to the one that just went quiet.
                tracing::warn!(
                    request_id = %self.request.id,
                    delegate = %head,
                    error = %e,
                    "delegated split: the delegate went silent before its first token — barred \
                     from this request, so the request is planned again without it rather than \
                     driving the plan that starts on it"
                );
                Err(e)
            }
            Err(e) if self.hand_off_emitted == 0 => {
                // A decline is a fact about the head: until the wait ends it is
                // neither asked to lead this model nor priced as leading it
                // (`SharedState::peer_may_lead`, `declined_leads`). Without it,
                // every request priced the chain as led, waited for the same
                // decline, and drove a plan chosen only for being led
                // (2026-10-29, the 70B at 0.95-1.42 tok/s). A reader who left
                // is not the head's decline, nor is an error about this
                // request, this node or the link (`is_a_decline_to_lead`).
                let passed_over_secs = (!self.request.is_cancelled())
                    .then(|| {
                        self.shared_state.note_head_declined_to_lead(
                            &head,
                            &self.request.model_id,
                            &e,
                        )
                    })
                    .flatten()
                    .map(|wait| wait.as_secs());
                // The wait for the head outlived the plan (#784): one of its computers has said since that a part of its run is gone. Driven
                // from here, it fails where that part would have been read. The router plans again from what is held now.
                let lost = (!self.request.is_cancelled())
                    .then(|| self.plan_lost_a_part())
                    .flatten();
                if let Some((node, layers)) = lost {
                    tracing::warn!(
                        request_id = %self.request.id,
                        delegate = %head,
                        error = %e,
                        passed_over_secs,
                        gave_back = %node,
                        layers = format!("[{}..{})", layers.0, layers.1),
                        "delegated split: a computer of the plan gave back a part of its \
                         layers while the delegate was asked — planned again rather than \
                         driving a plan that cannot finish"
                    );
                    return Err(SwarmError::SegmentFailoverExhausted(format!(
                        "computer {node} gave back a part of layers {} to {} while this \
                         request waited",
                        layers.0, layers.1
                    )));
                }
                if passed_over_secs.is_some() {
                    tracing::warn!(
                        request_id = %self.request.id,
                        delegate = %head,
                        error = %e,
                        passed_over_secs,
                        "delegated split: the delegate declined to lead it — coordinating the \
                         same plan from here instead; not asked to lead this model again, nor \
                         priced as leading it, until the wait ends"
                    );
                } else {
                    tracing::warn!(
                        request_id = %self.request.id,
                        delegate = %head,
                        error = %e,
                        "delegated split: the delegate did not serve it — coordinating the \
                         same plan from here instead; its error is not a decline to lead, so \
                         it is still asked to lead this model"
                    );
                }
                Ok(None)
            }
            other => other,
        }
    }

    /// Does this attempt's plan name a computer barred from this request
    /// (`SharedState::blacklist_holder_for_request`, set where a peer's
    /// silence is read)? Such a plan is never driven: it would wait on that
    /// computer again, and the router's re-plan leaves it out (#617 (b)). The
    /// bar is the signal, not the error's type — a delegate's SENT error can
    /// read back as `PeerUnresponsive` too (its own chain member went quiet,
    /// `reclassify_flattened_error`), and that bars nobody here.
    fn plan_names_a_barred_peer(&self) -> bool {
        self.assignment.segments.iter().any(|s| {
            self.shared_state
                .holder_blacklisted_for_request(self.request.id, &s.node_id)
        })
    }

    /// The first other computer of this attempt's plan that holds less than the run it was given, as the registry stands now ([`lost_a_part`]).
    fn plan_lost_a_part(&self) -> Option<(crate::types::NodeId, (u32, u32))> {
        let model = &self.request.model_id;
        let manifest = self.shared_state.model_registry.get_manifest(model)?;
        let here = self.shared_state.identity.node_id();
        let runs = self
            .assignment
            .segments
            .iter()
            .filter(|s| s.node_id != *here)
            .map(|s| (s.node_id.clone(), s.layer_range));
        lost_a_part(&manifest, runs, |index| {
            self.shared_state
                .model_registry
                .shard_holders(&crate::types::ShardId {
                    model_id: model.clone(),
                    index,
                })
        })
    }

    /// Send a `RemoteGenerateRequest` to the head of the plan and turn the
    /// tokens it streams back into this request's reply. One protocol for
    /// both hand-offs; `hand_off` says which, and so how the request is built
    /// and how a failure is read.
    async fn run_hand_off(
        &mut self,
        token_tx: Option<StreamingTokenTx>,
        hand_off: HandOff,
        // The id the request, its tokens, resend asks and cancels travel
        // under. A whole model's is the request's own, as it always was.
        wire_id: uuid::Uuid,
        // The conversation's, for a head that leads it ([`Self::pictures_for_the_head`]).
        pictures: Vec<crate::types::PictureRows>,
    ) -> Result<Option<InferenceOutput>, SwarmError> {
        let whole_model = hand_off == HandOff::WholeModel;
        let request_id = self.request.id;
        // Between two tokens a delegate may be waiting out ITS segment's
        // deadline and failing over — the recovery that delegation moves with
        // the loop. A gap shorter than that turns its recovery into this
        // node's failure, so it is the usual gap plus one decode deadline for
        // the whole model (`compute_segment_timeout`'s rule), sized by the
        // model and capped with it.
        let inter_token_timeout = match hand_off {
            HandOff::WholeModel => INTER_TOKEN_TIMEOUT,
            HandOff::DelegatedSplit => {
                let layers = self
                    .assignment
                    .segments
                    .last()
                    .map(|s| s.layer_range.1)
                    .unwrap_or(0);
                INTER_TOKEN_TIMEOUT
                    + Duration::from_secs((u64::from(layers) * super::DECODE_SECS_PER_LAYER).clamp(
                        super::SEGMENT_TIMEOUT_MIN_SECS,
                        super::SEGMENT_TIMEOUT_MAX_SECS,
                    ))
            }
        };
        let segment = self.assignment.segments[0].clone();
        let target_peer_bytes = self
            .shared_state
            .resolve_peer_id_bytes(&segment.node_id)
            .ok_or_else(|| {
                SwarmError::Network(format!("No peer_id_bytes for node {}", segment.node_id))
            })?;

        // Build the chat-templated prompt AND the stop strings that template
        // implies. Taking the prompt without the stops is the bug this pairing
        // exists to prevent: the serving node only truncates the stop list it
        // is handed, so a marker we do not send is one nothing will ever match.
        let (prompt, sampling) = self.build_prompt_and_stops().await;
        // The most the peer is asked for, and what its stream is held to.
        let asked_max_tokens = sampling.max_tokens;
        let stream_bound = reply_stream_bound(asked_max_tokens, self.request.continuation.as_ref());
        // Sized from the prompt we are about to send, before it is moved.
        // Prefer the model's own tokenizer: a character heuristic mis-sizes the
        // budget by several-fold across scripts. It is often unavailable here —
        // this path exists precisely because the model runs elsewhere — so fall
        // back to the estimate.
        let prompt_ids: Option<Vec<u32>> = self
            .shared_state
            .standalone_tokenizer(&self.request.model_id)
            .map(|tk| tk.encode(&prompt).into_iter().map(|t| t as u32).collect());
        let prompt_tokens_est = prompt_ids
            .as_ref()
            .map(Vec::len)
            .unwrap_or_else(|| estimate_prompt_tokens(&prompt));
        // Whom the first token waits behind: the one peer for a whole model,
        // every segment of the plan for a delegate that will lead it.
        let waited_on = match hand_off {
            HandOff::WholeModel => &self.assignment.segments[..1],
            HandOff::DelegatedSplit => &self.assignment.segments[..],
        };
        let load = super::LoadAllowance::for_segments(&self.shared_state, waited_on);
        // What the peer has been measured to take for a prompt this long — a
        // whole model only: a delegate reads its prompt in pieces across the
        // split it leads, which no whole-model figure describes (#430).
        let measured_read = match hand_off {
            HandOff::WholeModel => MeasuredRead::of_whole_model(
                &self.shared_state,
                &segment.node_id,
                &self.request.model_id,
                segment.layer_range.1.saturating_sub(segment.layer_range.0),
                prompt_tokens_est,
            ),
            HandOff::DelegatedSplit => MeasuredRead::Unknown,
        };
        let first_token_budget = first_token_timeout(prompt_tokens_est, load, measured_read);
        if let Some(ids) = prompt_ids.as_deref() {
            // For the usage of a reply handed back part-way.
            self.partial_reply.note_prompt_tokens(ids.len() as u32);
        }
        // May this wait time the peer's prompt (#430, `whole_prompt_floor`)? A
        // whole model, a prompt counted by the model's own tokenizer, a peer
        // that need not load first, and none of the prompt believed held there
        // — asked before this hand-off is noted at the end.
        let prompt_floor_tokens = prompt_ids
            .as_deref()
            .filter(|ids| {
                whole_model
                    && ids.len() >= WHOLE_PROMPT_FLOOR_MIN_TOKENS
                    && load.cold_loads() == 0
                    && !super::handoff_prompt_cache::handed_off_openings(
                        &self.request.model_id,
                        ids,
                        std::time::Instant::now(),
                    )
                    .iter()
                    .any(|(peer, _)| peer == &segment.node_id)
            })
            .map(<[u32]>::len);

        // A head leading a split for us guesses with what IT holds; this node
        // may hold a small model of the family whole. Where the head takes
        // them, it is sent guesses drafted from the reply as it streams in
        // (#318). Dropped with this function, on every way it ends.
        let (guesses_asked, mut guessing) = match hand_off {
            // The small model here cannot be shown the pictures the reply is about.
            HandOff::DelegatedSplit if !pictures.is_empty() => None,
            HandOff::DelegatedSplit => super::requester_guesses::start(
                &self.shared_state,
                &self.network_tx,
                &segment.node_id,
                &target_peer_bytes,
                wire_id,
                &self.request.model_id,
                prompt_ids.as_deref(),
                &sampling,
                super::worker_requester(&self.request),
            ),
            HandOff::WholeModel => None,
        }
        .map_or((None, None), |(asked, guessing)| {
            (Some(asked), Some(guessing))
        });

        // A whole model's prompt is read on the peer in one go, and a
        // delegate's in pieces through its chain, before any token: ask how
        // far it has got while it reads (#430), so the wait below lasts as
        // long as the read keeps moving. Only of a peer that advertises the
        // reports. A delegate reports the pieces its chain's last segment has
        // answered (`ProgressTargets::start_led`); one that predates that, or
        // a pass not read in pieces, says nothing, and the wait is the fixed
        // budget it was — a report only ever lengthens it.
        let prompt_progress = (!prompt_progress_disabled_by_env()
            && self.shared_state.peer_advertises_feature(
                &segment.node_id,
                crate::types::features::PROMPT_PROGRESS,
            ))
        .then(|| {
            std::sync::Arc::new(crate::daemon::state::prompt_progress::ProgressSeen::default())
        });

        // Register an inbound StreamingToken channel before sending the
        // request so we never miss an early token.
        let (stream_tx, mut stream_rx) = tokio::sync::mpsc::channel::<crate::types::StreamingToken>(
            REMOTE_GENERATE_TOKEN_CHANNEL_CAP,
        );
        self.shared_state.streaming_token_txs.insert(
            wire_id,
            crate::daemon::state::StreamingTokenSink {
                tx: stream_tx,
                // A retry keeps the request id, so the peer is what
                // distinguishes this attempt from the one it replaced.
                expected_peer: segment.node_id.clone(),
                // The request's trace takes the reports too (#549), keyed by
                // the request id, never the attempt's `wire_id`.
                trace: prompt_progress.as_ref().and_then(|_| {
                    self.shared_state
                        .active_traces
                        .get(&self.request.id)
                        .map(|t| std::sync::Arc::clone(t.value()))
                }),
                prompt_progress: prompt_progress.clone(),
            },
        );

        // A peer the first token waits behind that says it has none of the
        // model loaded loads it before it reads: the chat line says so until
        // its read reports or a token comes, never "Contacting" for minutes
        // (#549 (b)) — its own word (`peer_says_none_of_it_is_loaded`), never
        // the 15-min warm guess `LoadAllowance` sizes the wait by. Taken down
        // on every way this attempt ends.
        let peers_load_first = PeersLoad::before_the_reply(&self.shared_state, waited_on);
        if let Some(load) = peers_load_first {
            tracing::debug!(
                request_id = %self.request.id,
                model_id = %self.request.model_id,
                hand_off = ?hand_off,
                takes = ?load.takes,
                "DIAG: a peer this hand-off waits on says it has none of the model loaded — the line reads Loading the model"
            );
        }
        let _loading_shown = LoadingShown::start(
            self.shared_state
                .active_traces
                .get(&self.request.id)
                .map(|t| std::sync::Arc::clone(t.value())),
            peers_load_first,
        );

        // Send the RemoteGenerateRequest. A delegated split names the WHOLE
        // model and carries the conversation itself: the delegate renders it
        // through its own router, so every path it can choose builds the
        // prompt the one way it always does. `prompt` rides along as sent
        // today, informational for a delegate.
        let (layer_range, delegation) = match hand_off {
            HandOff::WholeModel => (segment.layer_range, None),
            HandOff::DelegatedSplit => (
                (
                    0,
                    self.assignment
                        .segments
                        .last()
                        .map(|s| s.layer_range.1)
                        .unwrap_or(segment.layer_range.1),
                ),
                Some(crate::types::DelegatedSplit {
                    messages: self.request.messages.clone(),
                    tools: self.request.tools.clone(),
                    guesses: guesses_asked,
                    // Only to a head advertising `CARRIED_ROUTE`
                    // (`delegation_eligible` asked `features_a_head_needs`).
                    route: self
                        .request
                        .route_override
                        .as_ref()
                        .filter(|o| !o.is_noop())
                        .map(crate::inference::route_override::carried),
                    // Only to a head advertising `TEMPLATE_VARS`, likewise.
                    template_vars: self.request.template_vars.clone(),
                    // Only to a head that takes them, likewise.
                    pictures,
                }),
            ),
        };
        // What holds the reply's draws (#336, #587), only to a peer that reads it.
        let peer_holds = self
            .shared_state
            .peer_advertises_feature(&segment.node_id, crate::types::features::HELD_DRAW)
            && (sampling.reply_grammar.is_none()
                || !matches!(
                    self.prompt_opened().await,
                    crate::inference::PromptOpened::Inside(_)
                )
                || self
                    .shared_state
                    .peer_runs_at_least(&segment.node_id, HOLDS_JSON_AFTER_THINKING));
        let (reply_grammar, scratchpad_budget) = held_draw_for(&sampling, peer_holds);
        if sampling.holds_the_draw() && !peer_holds {
            tracing::info!(
                request_id = %self.request.id,
                peer = %segment.node_id,
                "This reply's format or thinking budget is not held: the computer it is handed to \
                 runs a version that cannot hold them"
            );
        }
        let msg = crate::types::SwarmMessage::RemoteGenerateRequest(RemoteGenerateRequest {
            request_id: wire_id,
            model_id: segment.shard_id.model_id.clone(),
            layer_range,
            prompt,
            sampling,
            session_id: self.request.session_id.clone(),
            delegation,
            wants_prompt_progress: prompt_progress.is_some(),
            reply_grammar,
            scratchpad_budget,
            sender_peer_bytes: None,
        });
        if self
            .network_tx
            .send(NetworkCommand::SendDirectMessage {
                target_peer_bytes: target_peer_bytes.clone(),
                message: msg,
                // Opt into ACK-timeout tracking. If libp2p rr silently drops
                // the request (observed under load), the daemon closes
                // streaming_token_txs[request_id] within RR_ACK_TIMEOUT_SECS
                // (10s) so we fail fast instead of waiting 120s.
                delivery_request_id: Some(wire_id),
            })
            .await
            .is_err()
        {
            self.shared_state.streaming_token_txs.remove(&wire_id);
            return Err(SwarmError::Network(
                "RemoteGenerateRequest send dropped".into(),
            ));
        }

        tracing::info!(
            %request_id,
            %wire_id,
            target = %segment.node_id,
            ?hand_off,
            first_token_budget_s = first_token_budget.as_secs(),
            cold_loads = load.cold_loads(),
            // The peer's measured read of this prompt, when known (#430).
            ?measured_read,
            "remote-generate fast path: request sent"
        );

        // Collect streamed tokens. First token gets a longer timeout
        // (prefill time); subsequent tokens get the inter-token timeout.
        let mut content = String::new();
        let mut finish_reason = String::new();
        let mut prompt_tokens = 0u32;
        let mut cached_prompt_tokens = None;
        let mut completion_tokens = 0u32;
        let mut matched_stop_seq: Option<String> = None;
        // How the peer says it guessed ahead (`GenerateUsage::how_guessed`).
        let mut how_guessed: Option<swarmllm_types::HowGuessed> = None;
        let mut token_logprobs: Vec<swarmllm_types::TokenLogProbEntry> = Vec::new();
        let mut first = true;
        // Timing for the delegated-speed observation recorded at the end.
        //
        // This path measured NOTHING until 2026-08-18, and it is the path most
        // single-model requests take — so a node whose traffic all went this
        // way never learned a thing about its peers and only ever had figures
        // gossiped to it second-hand. That blindness is what made the routing
        // decision this feeds a guess rather than a measurement.
        let sent_at = std::time::Instant::now();
        // Absolute, so the slices the wait is taken in cannot restart it.
        let first_token_deadline = sent_at + first_token_budget;
        // The deadline as the peer's prompt reports leave it (#430), read at
        // every slice of the wait; said once when it carries the wait past
        // the budget.
        let mut said_reading_past_budget = false;
        let deadline_now = |said: &mut bool| {
            let last = prompt_progress.as_ref().and_then(|p| p.last_advance());
            let deadline = first_token_deadline_after(first_token_deadline, sent_at, last);
            if let (
                Some(crate::daemon::state::prompt_progress::LastAdvance {
                    processed,
                    total,
                    longest_gap,
                    ..
                }),
                false,
            ) = (last, *said)
            {
                if deadline > first_token_deadline
                    && std::time::Instant::now() > first_token_deadline
                {
                    *said = true;
                    tracing::info!(
                        %request_id,
                        peer = %segment.node_id,
                        processed,
                        total,
                        longest_gap_s = longest_gap.as_secs(),
                        budget_s = first_token_budget.as_secs(),
                        "remote-generate: the peer is still reading the prompt — waiting on past \
                         the first-token budget while its read keeps moving"
                    );
                }
            }
            deadline
        };
        let mut first_token_at: Option<std::time::Instant> = None;

        // Reassembly of an unordered stream — see `StreamReassembler`.
        let mut stream = StreamReassembler::new(stream_bound);
        // A hole in that stream can be FILLED if the peer keeps what it sent
        // (`features::RESEND_TOKENS`); before that existed one lost token
        // cost the whole tail of the reply (gotcha #438).
        let mut resend = ResendPolicy::new(
            self.shared_state
                .peer_advertises_feature(&segment.node_id, crate::types::features::RESEND_TOKENS),
        );
        let hole_wait = hole_wait(
            self.shared_state
                .peer_registry
                .get(&segment.node_id)
                .and_then(|p| p.latency_ms),
        );
        // When the current hole opened. An ask is made once it has stood for
        // `hole_wait`, whether or not later tokens keep arriving behind it —
        // measured with a token dropped on purpose, waiting for silence meant
        // the ask came only after the whole rest of the reply had streamed
        // in, ten seconds after the loss.
        let mut hole_since: Option<std::time::Instant> = None;

        loop {
            // Honor external cancel — same pattern as execute_distributed's
            // per-token check. Without this, a cancelled request keeps draining
            // tokens until INTER_TOKEN_TIMEOUT (60s) per gap.
            if self.request.is_cancelled() {
                tracing::info!(
                    %request_id,
                    "DIAG: remote-generate cancelled externally"
                );
                // Tell the remote to stop streaming wasted tokens too. Best
                // effort — if the send drops, the remote will hit its own
                // timeout/EOS naturally.
                let _ = self
                    .network_tx
                    .send(NetworkCommand::SendDirectMessage {
                        target_peer_bytes: target_peer_bytes.clone(),
                        message: crate::types::SwarmMessage::CancelInference(
                            swarmllm_types::CancelInference {
                                request_id: wire_id,
                            },
                        ),
                        delivery_request_id: None,
                    })
                    .await;
                self.shared_state.streaming_token_txs.remove(&wire_id);
                finish_reason = "stop".to_string();
                break;
            }
            if stream.has_hole() {
                let since = *hole_since.get_or_insert_with(std::time::Instant::now);
                if since.elapsed() >= hole_wait && resend.can_ask() {
                    if let Some((from, to)) = stream.resend_range() {
                        resend.ask();
                        hole_since = Some(std::time::Instant::now());
                        tracing::info!(
                            %request_id,
                            peer = %segment.node_id,
                            from,
                            to,
                            ask = resend.asks(),
                            emitted = stream.emitted(),
                            buffered = stream.buffered(),
                            "DIAG: remote-generate: tokens missing — asking the peer to resend"
                        );
                        let _ = self
                            .network_tx
                            .send(NetworkCommand::SendDirectMessage {
                                target_peer_bytes: target_peer_bytes.clone(),
                                message: crate::types::SwarmMessage::ResendTokens(
                                    swarmllm_types::ResendTokens {
                                        request_id: wire_id,
                                        from_token_id: from,
                                        to_token_id: to,
                                    },
                                ),
                                delivery_request_id: None,
                            })
                            .await;
                    }
                }
            } else {
                hole_since = None;
            }
            let timeout_dur = if stream.has_hole() && resend.can_ask() {
                hole_wait
            } else if stream.done_seen() {
                STRAGGLER_TIMEOUT
            } else if first {
                // In slices, so a peer that has left is noticed in seconds
                // rather than at the end of a budget that may hold a cold load.
                match first_token_wait(
                    std::time::Instant::now(),
                    deadline_now(&mut said_reading_past_budget),
                    true,
                ) {
                    FirstTokenWait::Again(slice) => slice,
                    FirstTokenWait::PeerLeft | FirstTokenWait::Expired => Duration::ZERO,
                }
            } else {
                inter_token_timeout
            };
            // Watched, not merely checked beforehand. The first-token budget
            // is prompt-scaled and reaches ten minutes, so a client that gave
            // up during it went unnoticed for that whole time while the peer
            // generated a reply nobody would read — the same shape as gotchas
            // #445 and #459, on the path a peer-served whole model takes. A
            // cancel here goes round the loop and the check above does the
            // real work: tell the peer, drop the channel, stop.
            let maybe = match crate::inference::cancel::unless_cancelled(
                async { Ok(tokio::time::timeout(timeout_dur, stream_rx.recv()).await) },
                self.request.cancel.as_ref(),
            )
            .await
            {
                Ok(m) => m,
                Err(_) => continue,
            };
            // A wait on a hole ran out in silence: go round and ask (the check
            // at the top of the loop does it, since the hole has now stood
            // for at least `hole_wait`), rather than treating a lost send as
            // the end of the reply. Bounded by the policy; a peer that never
            // answers still reaches the deadlines below.
            if maybe.is_err() && resend.can_ask() && stream.resend_range().is_some() {
                continue;
            }
            // A slice of the first-token wait ran out: wait again while the
            // budget lasts and the peer is still connected to us.
            let mut peer_left = false;
            if maybe.is_err() && first {
                match first_token_wait(
                    std::time::Instant::now(),
                    deadline_now(&mut said_reading_past_budget),
                    self.shared_state
                        .connected_node_ids
                        .contains(&segment.node_id),
                ) {
                    FirstTokenWait::Again(_) => continue,
                    FirstTokenWait::PeerLeft => peer_left = true,
                    FirstTokenWait::Expired => {}
                }
            }
            let tok = match maybe {
                Ok(Some(t)) => t,
                Ok(None) => {
                    // Channel closed by the daemon's ACK-timeout sweep
                    // (libp2p rr silent-drop) or by an OutboundFailure event.
                    // Unless what arrived is the whole reply
                    // (`may_stand_as_it_is`), surface as an explicit error so
                    // the caller can retry, or the router continue it.
                    //
                    // **Emitted, not "a token arrived".** Since tokens are
                    // reassembled by `token_id`, one can arrive and be BUFFERED
                    // rather than released — a reply whose first token is lost
                    // but whose later tokens land has `first == false` and
                    // nothing to show. Keying off arrival therefore returned an
                    // empty reply as a SUCCESS: billed, no error, no retry.
                    // Reported 2026-08-11 as intermittent empty answers on a
                    // node that routes remotely, ~50% of calls, 35-39s each —
                    // the delay being this loop waiting for a token that never
                    // came. Regression from the reassembly fix (#282), which
                    // made arrival and emission different events.
                    if !stream.may_stand_as_it_is() {
                        tracing::warn!(%request_id, emitted = stream.emitted(), "remote-generate: token channel closed before the reply was finished (likely send failure)");
                        // `PeerUnresponsive`, not `PipelineError`: the peer
                        // went quiet, so the caller gets a 503 that invites
                        // the retry that helps, and the peer is eligible for
                        // the serve-failure penalty (`PipelineError` is
                        // exempt as a local scheduling problem).
                        self.shared_state.record_peer_delivery(
                            &segment.node_id,
                            Some(&segment.shard_id.model_id),
                            false,
                        );
                        // The retry this invites re-plans; without this it
                        // can re-pick the peer that just went quiet and wait
                        // the same silence out again (Envoy's `previous_hosts`
                        // rule). Scoped to this request only. A delegate too:
                        // the bar is what stops `try_delegated_split` driving
                        // the plan that starts on it (#617 (b)).
                        self.shared_state
                            .blacklist_holder_for_request(request_id, &segment.node_id);
                        return Err(SwarmError::PeerUnresponsive(match stream.emitted() {
                            0 => format!(
                                "remote-generate: peer never acknowledged request_id={request_id} \
                                 (silent drop or disconnect)"
                            ),
                            written => format!(
                                "remote-generate: the link to the peer writing this reply closed \
                                 after {written} tokens"
                            ),
                        }));
                    }
                    tracing::warn!(%request_id, "remote-generate: token channel closed mid-stream");
                    break;
                }
                Err(_) => {
                    // Waiting on stragglers after a done token is not a failed
                    // request — the answer is complete up to the gap, and the
                    // caller is better served by the prefix than by an error.
                    // Only the consecutive run is kept: emitting past a hole
                    // would silently reorder the reply, which is worse than a
                    // short one.
                    // ...but "the prefix" has to BE something. When the hole is
                    // at the very start there is no prefix, only an empty reply
                    // that would be returned as a success and charged for. That
                    // is a failed request and must say so.
                    if stream.may_stand_as_it_is() {
                        tracing::warn!(
                            %request_id,
                            peer = %segment.node_id,
                            emitted = stream.emitted(),
                            missing = stream.missing(),
                            buffered = stream.buffered(),
                            resend_asks = resend.asks(),
                            "remote-generate: gave up on tokens that never arrived — returning what did"
                        );
                        break;
                    }
                    self.shared_state.streaming_token_txs.remove(&wire_id);
                    // A delivery that yielded nothing usable. Recorded so the
                    // router learns to prefer a peer whose answers arrive —
                    // this is also how the peer's own terminal ERROR frame
                    // going missing shows up, since that frame is a single
                    // unacknowledged send like any other token. A tester saw
                    // exactly that: a precise "needs more memory than my
                    // budget allows" refusal, produced immediately and twice,
                    // reaching the caller as a 143-second silence.
                    self.shared_state.record_peer_delivery(
                        &segment.node_id,
                        Some(&segment.shard_id.model_id),
                        false,
                    );
                    // Same reclassification as the never-acknowledged arm
                    // above: the peer went quiet past its deadline — and the
                    // same bar from this request's retry, a delegate's too.
                    self.shared_state
                        .blacklist_holder_for_request(request_id, &segment.node_id);
                    // No first token within the wait: the read took at least
                    // the wait — a right-censored duration, and the case #430
                    // hit (a 27B's prompt past its 600 s).
                    if let Some(tokens) = prompt_floor_tokens.filter(|_| first && !peer_left) {
                        note_whole_prompt_floor(
                            &self.shared_state,
                            &segment,
                            &self.request.model_id,
                            sent_at.elapsed().as_millis() as u64,
                            0,
                            tokens,
                            true,
                        );
                    }
                    if peer_left {
                        tracing::warn!(
                            %request_id,
                            peer = %segment.node_id,
                            waited_ms = sent_at.elapsed().as_millis() as u64,
                            "remote-generate: the peer disconnected before its first token — \
                             it has dropped the request, so retrying now"
                        );
                        return Err(SwarmError::PeerUnresponsive(
                            "remote-generate: the peer disconnected before its first token".into(),
                        ));
                    }
                    return Err(SwarmError::PeerUnresponsive(format!(
                        "remote-generate timed out waiting for token (first={first})"
                    )));
                }
            };
            if first {
                first_token_at = Some(std::time::Instant::now());
            }
            first = false;

            if let Some(ref reason) = tok.finish_reason {
                finish_reason = match reason {
                    NetworkFinishReason::Stop => "stop".to_string(),
                    NetworkFinishReason::MaxTokens => "length".to_string(),
                    NetworkFinishReason::Error(e) if !whole_model => {
                        // A delegate's error may name a peer IT chose — a
                        // missing shard, a refusal, a context limit — so
                        // nothing here is evidence about the delegate's own
                        // holdings or limits: retract nothing, bar nobody.
                        // Before any token, `try_delegated_split` runs the plan
                        // here; after, it is the request's failure.
                        self.shared_state.streaming_token_txs.remove(&wire_id);
                        return Err(crate::error::reclassify_flattened_error(e)
                            .unwrap_or_else(|| SwarmError::Inference(e.clone())));
                    }
                    NetworkFinishReason::Error(e) => {
                        // Same stale-claim retraction as the multi-segment path.
                        // This fast path has no failover, so without it a peer
                        // whose shard set shrank keeps being chosen and every
                        // request fails until its retraction gossip arrives —
                        // which is exactly the case reported on 2026-07-26.
                        if super::remote_error_means_missing_shard(e) {
                            self.shared_state.retract_shard_holder_claims_for_range(
                                &segment.shard_id.model_id,
                                &segment.node_id,
                                segment.layer_range,
                                "remote reported the shard data as missing",
                            );
                            // Make the retraction stick for the retry: the DHT still
                            // advertises this holder, so the next assembly would
                            // otherwise re-learn the claim and pick it again.
                            self.shared_state
                                .blacklist_holder_for_request(request_id, &segment.node_id);
                        } else if crate::inference::router::message_means_peer_cannot_serve(e) {
                            // The peer holds the shards but cannot run them all —
                            // its memory refused, or its worker failed to start,
                            // died, or dropped the connection. Retracting its
                            // claims would be wrong, the data really is there; but
                            // the retry must not hand it the whole model again
                            // (2026-07-27: `assemblies=2` with the same node id on
                            // both attempts). Held short of the whole model, not
                            // barred (#378): a peer that cannot hold all of it may
                            // still be the only holder of the part it can.
                            after_the_whole_model_was_refused(
                                &self.shared_state,
                                request_id,
                                &segment,
                            );
                        }
                        self.shared_state.streaming_token_txs.remove(&wire_id);
                        // A conversation longer than THIS peer serves is its
                        // limit, not the request's, unless it is the model's own
                        // (#111): bar it and let the router re-plan, as a
                        // segment would fail over.
                        if let Some(err) = self.longer_than_this_peer_serves(e, &segment) {
                            return Err(err);
                        }
                        // A peer's error arrives as text, so its class is
                        // gone unless we recover it. Without this a prompt too
                        // long for a peer-held model answered 500
                        // `server_error` while the identical request on a local
                        // model answered 400 — and, because the peer is blamed
                        // for anything that is not a local-only variant, it was
                        // also docked for a mistake that was the caller's.
                        return Err(crate::error::reclassify_flattened_error(e)
                            .unwrap_or_else(|| SwarmError::Inference(e.clone())));
                    }
                };
                // The done token says how many content tokens were sent. If any
                // are still in flight, keep waiting rather than discarding
                // them — stopping here is exactly the truncation this solves.
                if let Some(lp) = stream.note_done(&tok) {
                    token_logprobs.push(lp);
                }
                if let Some(usage) = tok.usage {
                    prompt_tokens = usage.prompt_tokens;
                    cached_prompt_tokens = usage.cached_prompt_tokens;
                    completion_tokens = usage.completion_tokens;
                    how_guessed = usage.how_guessed.or(how_guessed);
                }
                if let Some(ms) = tok.matched_stop_sequence.clone() {
                    matched_stop_seq = Some(ms);
                }
                if !stream.is_complete() {
                    tracing::debug!(
                        %request_id,
                        emitted = stream.emitted(),
                        missing = stream.missing(),
                        "remote-generate: done arrived before all tokens — waiting for stragglers"
                    );
                    continue;
                }
                if let Some(ref tx) = token_tx {
                    let _ = tx
                        .send(StreamingTokenEvent {
                            text: String::new(),
                            finish_reason: Some(finish_reason.clone()),
                            matched_stop_sequence: matched_stop_seq.clone(),
                        })
                        .await;
                }
                break;
            }

            // Content token. Buffer by sequence and emit only the consecutive
            // run starting at `next_seq`, so the text the user sees is in
            // generation order even when the network delivers out of order.
            // An unsequenced server has arrival order as its only order, so its
            // tokens slot in at `next_seq` and emit immediately — unchanged
            // behaviour.
            if stream.overruns(&tok) {
                tracing::warn!(
                    %request_id,
                    peer = %segment.node_id,
                    token_id = tok.token_id,
                    max_tokens = asked_max_tokens,
                    bound = stream_bound,
                    "remote-generate: the peer sent more of the reply than was asked for — stopping"
                );
                self.shared_state.streaming_token_txs.remove(&wire_id);
                self.shared_state
                    .blacklist_holder_for_request(request_id, &segment.node_id);
                return Err(SwarmError::Inference(format!(
                    "the peer serving this request sent more than the {stream_bound} tokens \
                     this reply was given"
                )));
            }
            let mut client_gone = false;
            for t in stream.push_content(tok) {
                if let Some(lp) = t.logprob.clone() {
                    token_logprobs.push(lp);
                }
                if let Some(g) = guessing.as_mut() {
                    let had_ids = g.heard_ids();
                    if !g.hear(t.reply_ids.as_ref()) {
                        // Remembered for this head and model, so the next
                        // hand-off loads no drafter for it
                        // (`SharedState::head_takes_requester_guesses`).
                        let wait = self
                            .shared_state
                            .note_head_took_no_guesses(&segment.node_id, &self.request.model_id);
                        tracing::info!(
                            %request_id,
                            head = %segment.node_id,
                            asked_again_in_s = wait.as_secs(),
                            "requester guesses: the head's first token came without ids — it takes no guesses for this model, stopping"
                        );
                        guessing = None;
                    } else if !had_ids && g.heard_ids() {
                        self.shared_state
                            .note_head_took_guesses(&segment.node_id, &self.request.model_id);
                    }
                }
                if t.text.is_empty() {
                    continue;
                }
                self.hand_off_emitted += 1;
                content.push_str(&t.text);
                self.partial_reply
                    .note_written_elsewhere(t.token_id, &t.text);
                if let Some(ref tx) = token_tx {
                    if tx
                        .send(StreamingTokenEvent {
                            text: t.text,
                            finish_reason: None,
                            matched_stop_sequence: None,
                        })
                        .await
                        .is_err()
                    {
                        client_gone = true;
                        break;
                    }
                }
            }

            if client_gone {
                tracing::info!(
                    %request_id,
                    "remote-generate: client disconnected — sending CancelInference"
                );
                // Tell the remote to stop its decode immediately so it
                // doesn't keep streaming tokens we'll discard.
                let _ = self
                    .network_tx
                    .send(NetworkCommand::SendDirectMessage {
                        target_peer_bytes: target_peer_bytes.clone(),
                        message: crate::types::SwarmMessage::CancelInference(
                            swarmllm_types::CancelInference {
                                request_id: wire_id,
                            },
                        ),
                        delivery_request_id: None,
                    })
                    .await;
                finish_reason = "stop".to_string();
                break;
            }

            // A done token that arrived early completes the request once the
            // tokens it was waiting on have landed.
            if stream.is_complete() {
                if let Some(ref tx) = token_tx {
                    let _ = tx
                        .send(StreamingTokenEvent {
                            text: String::new(),
                            finish_reason: Some(finish_reason.clone()),
                            matched_stop_sequence: matched_stop_seq.clone(),
                        })
                        .await;
                }
                break;
            }
        }

        self.shared_state.streaming_token_txs.remove(&wire_id);

        if finish_reason.is_empty() {
            finish_reason = "stop".to_string();
        }

        // Report the tokens the caller actually RECEIVED, not the count the peer
        // says it generated.
        //
        // `usage` rides on the done token, which always arrives, while content
        // tokens can be lost — so a truncated reply reported the full count
        // beside a short answer. That mismatch is precisely the signal used to
        // diagnose the truncation bug in the first place (#282): a token count
        // disagreeing with the text means tokens went missing. Passing it on as
        // truth hands clients the same misleading figure, and it is also what
        // the request is BILLED on — settlement multiplies this number — so a
        // reply that lost half its tokens was charged in full for them.
        //
        // Clamping down only. A peer under-reporting is its own problem and not
        // one to paper over by inventing usage the caller cannot see.
        let delivered = stream.emitted();
        // Stopped by its reader: the peer was told to stop writing, so nothing
        // below may read what came back as the peer's failure or as its pace
        // (#724). A Stop that landed while a token was being asked for again
        // was recorded as a failed delivery. The loop ends before the peer's
        // last message only for a reader who left: the flag, or a caller that
        // reads no further.
        let reader_left =
            crate::inference::cancel::reader_left(&self.request, None) || !stream.done_seen();
        completion_tokens = stream.tokens_written(completion_tokens);
        if !stream.done_seen() {
            prompt_tokens = prompt_ids.as_ref().map_or(0, |ids| ids.len() as u32);
        }
        // Tokens went missing in transit. Remembered because it also disqualifies
        // this request as a speed measurement — see the sample below.
        let stream_was_truncated = !reader_left && stream.truncated();
        // What the peer says it PUT ON THE WIRE, which is what `delivered` is
        // comparable to. Not `completion_tokens` — see `truncated()`.
        let claimed_by_peer = stream.sent_by_peer();
        if stream_was_truncated {
            tracing::warn!(
                %request_id,
                peer = %segment.node_id,
                claimed = claimed_by_peer,
                delivered,
                generated = completion_tokens,
                "remote-generate: tokens the peer sent did not all arrive — \
                 reporting and billing the delivered count"
            );
            completion_tokens = delivered;
        }

        // What this peer is actually worth when handed a whole model.
        //
        // Deliberately EXCLUDES the time to the first token: that is prefill
        // plus any model load and queueing on the peer, and folding it in would
        // make a peer look slow for being cold. What is left is the steady
        // decode rate, divided by the tokens it produced and the layers it ran
        // — the same shape as every other sample, so it composes with them.
        //
        // Needs at least two tokens: with one, `total - ttft` is zero and says
        // nothing about decode speed at all.
        // A truncated stream is not a speed measurement, and taking one is worse
        // than taking none.
        //
        // Both halves of the arithmetic are corrupted, in the same direction.
        // The elapsed time includes the deadline we spent waiting for tokens
        // that never came, and the token count is the truncated one we clamped
        // to just above — so a division meant to yield "ms per token of steady
        // decoding" instead yields the give-up timeout divided by the handful
        // that survived.
        //
        // Measured live 2026-08-20: three requests to an RTX 4050 lost their
        // tokens in transit and returned 3, 3 and 18 of 60. That recorded the
        // card at **345 ms/layer** — against the 3.1 ms/layer the same peer had
        // measured minutes earlier on the same model — and since a delegated
        // observation outranks a peer's advertised speed, it demoted the only
        // GPU in the swarm behind a laptop CPU for the ten minutes the figure
        // takes to expire. A transport failure was being recorded as a fact
        // about the hardware.
        //
        // Same family as the cold-sample rule above it: a cold sample is a load
        // time wearing a compute figure's clothes, and this is a timeout wearing
        // the same disguise.
        // Reliability of the PATH to this peer, recorded whether or not the
        // reply survived — a figure built only from intact replies measures
        // nothing. This is what steers traffic away from a lossy link now that
        // truncation no longer (wrongly) does so through the speed EMA.
        if !reader_left {
            self.shared_state.record_peer_delivery(
                &segment.node_id,
                Some(&segment.shard_id.model_id),
                !stream_was_truncated,
            );
        }
        if !stream_was_truncated && !reader_left {
            // The peer saw this request through: whatever it failed before is
            // forgiven (`peer_outliers`).
            self.shared_state.note_peer_completed_request(
                request_id,
                &segment.node_id,
                &segment.shard_id.model_id,
            );
        }

        // What arrived is not the reply that was generated, so it must not be
        // handed over as one.
        //
        // This used to return the surviving prefix with `finish_reason: "stop"`
        // — the model chose to stop after three tokens — which a client cannot
        // distinguish from a real answer. Measured 2026-08-20: 3, 3 and 18
        // tokens of 60, each reported as a clean completion.
        //
        // Safe to raise here in both modes, and the placement is the reason.
        // The give-up arm breaks WITHOUT sending a terminal event to the
        // caller's token channel, so nothing has been finished yet: a
        // non-streaming caller gets an error instead of a short answer, and a
        // streaming one gets the partial content it already received followed
        // by an explicit error frame rather than a false ending. The variant is
        // deliberately absent from `is_transient_remote_failure`, because that
        // retry reuses this same token channel and would emit the reply twice.
        if stream_was_truncated {
            // Tokens arrived, so the model is resident there all the same.
            if whole_model && first_token_at.is_some() {
                self.shared_state
                    .note_peer_model_resident(&segment.node_id, &self.request.model_id);
            }
            return Err(SwarmError::ReplyTruncated(format!(
                "{} of {} tokens arrived from {}",
                delivered, claimed_by_peer, segment.node_id
            )));
        }

        // How the far computer guessed ahead — its word, logged only, and it
        // comes with the peer's last message.
        if whole_model && !reader_left {
            log_how_the_writer_guessed(
                request_id,
                &segment.node_id,
                &self.request.model_id,
                completion_tokens,
                first_token_at.map(|at| (at.duration_since(sent_at), at.elapsed())),
                how_guessed.as_ref(),
            );
        }

        // A delegated split's pace is its PLAN's — the delegate and every peer
        // it chose — and recorded as the delegate's it would misprice it.
        if let Some(ttft) = first_token_at.filter(|_| whole_model) {
            note_a_whole_reply(
                &self.shared_state,
                &segment,
                &self.request.model_id,
                ttft.duration_since(sent_at),
                sent_at.elapsed(),
                // A stopped reply times its prompt, never its pace: the wait
                // that noticed the Stop is in the elapsed time.
                if reader_left { 0 } else { completion_tokens },
                prompt_floor_tokens,
            );
        }

        // ...and kept as what a chain its head leads yields a pass, timed on
        // THIS clock against the price of a pass it was chosen at (#492).
        if let Some(first) = first_token_at.filter(|_| !whole_model && !reader_left) {
            note_a_led_split(
                &self.shared_state,
                &self.request,
                first.elapsed(),
                completion_tokens,
            );
        }

        // The peer's worker read this prompt through `Generate`, which keeps
        // it in its prefix cache: its next turn there is priced for what is
        // new (#3 (c)). A delegate leads a split, whose segments keep their
        // own (`split_prompt_cache`).
        // One stopped before its first token may not have been read at all.
        let prompt_was_read = !reader_left || first_token_at.is_some();
        if let Some(ids) = prompt_ids
            .as_deref()
            .filter(|_| whole_model && prompt_was_read)
        {
            super::handoff_prompt_cache::note_handed_off(
                &segment.node_id,
                &self.request.model_id,
                ids,
                std::time::Instant::now(),
            );
        }

        // Reply text is finalised in exactly one place — see
        // `finalize_reply_text` — and this path reached the user without ever
        // calling it. A whole model served by ONE peer is the commonest
        // distributed shape there is, so a reasoning model asked over the swarm
        // answered with its raw `<think>` scratchpad while the identical request
        // answered locally came back clean. Verified 2026-09-17 against this
        // node's OWN peer on the same build, which rules out an older peer:
        // asked directly it stripped the block, asked as a peer it did not.
        //
        // Finalising HERE rather than on the serving side is deliberate: the
        // coordinator is the only place that covers every peer, including ones
        // running a build that never learned to strip anything. The helper is
        // documented idempotent, so a peer that already finalised loses nothing.
        //
        // Empty stops, and that is the whole point of passing them: the peer
        // generated the text and already applied both the caller's stop
        // sequences and its own template's, reporting the result in
        // `matched_stop_seq`. Re-running that decision against a stop set this
        // node derived for a model it may not even hold could truncate a reply
        // the peer correctly kept. What is left — the control-token scrub, the
        // leading reasoning block, the stranded newlines — is the part no peer
        // can have done on our behalf.
        let finished = crate::inference::finalize_reply_text(
            &mut content,
            &[],
            self.prompt_opened().await,
            crate::inference::ReplyEnded::Otherwise,
        );

        // One its reader stopped is short for that reason, not the prompt's.
        if !reader_left {
            crate::inference::report_short_reply(
                &request_id,
                completion_tokens,
                self.request.sampling_params.max_tokens,
                matched_stop_seq.as_deref(),
            );
        }
        Ok(Some(InferenceOutput {
            request_id,
            content,
            reasoning: finished.reasoning,
            prompt_tokens,
            cached_prompt_tokens,
            completion_tokens,
            finish_reason,
            session_id: self.request.session_id.clone(),
            token_logprobs,
            // Captured from the terminal StreamingToken above; the remote
            // worker carries the user-provided matched sequence on the
            // final token so the API layer can surface it to Anthropic
            // clients.
            matched_stop_sequence: matched_stop_seq,
            trace: None,
        }))
    }
}

/// Log how the computer that wrote a whole reply says it guessed ahead
/// (`HowGuessed`, 2026-11-14): whether its block drafter was attached, and if
/// not why, and what each guesser's checks kept. A hand-off's speed is mostly
/// that, and it was known only in the far computer's own log. Its word, so
/// logged and never priced; one line a reply.
///
/// `first_token` is (the wait from the send to the first token, the time
/// since it): the wait is the far computer's load, when it was cold, plus its
/// read of the prompt — 34 of a 27B hand-off's 56 s on 2026-11-30, known only
/// by subtracting the decode from the total. Prior art: vLLM and TGI report
/// time-to-first-token apart from the time per output token in every
/// request's metrics, for the same reason.
fn log_how_the_writer_guessed(
    request_id: uuid::Uuid,
    peer: &crate::types::NodeId,
    model_id: &crate::types::ModelId,
    tokens: u32,
    first_token: Option<(std::time::Duration, std::time::Duration)>,
    how: Option<&swarmllm_types::HowGuessed>,
) {
    let first_token_ms = first_token.map(|(wait, _)| wait.as_millis());
    let decode_tok_s = first_token
        .map(|(_, since)| since.as_secs_f64())
        .filter(|s| *s > 0.0 && tokens > 1)
        .map(|s| format!("{:.1}", f64::from(tokens - 1) / s));
    tracing::info!(
        %request_id,
        %peer,
        model = %model_id,
        tokens,
        first_token_ms = ?first_token_ms,
        decode_tok_s = decode_tok_s.as_deref().unwrap_or("-"),
        guessed = %how_guessed_words(how),
        "DIAG: how the computer that wrote this reply guessed ahead"
    );
}

/// [`log_how_the_writer_guessed`]'s words for one record.
fn how_guessed_words(how: Option<&swarmllm_types::HowGuessed>) -> String {
    use swarmllm_types::{BlockDrafterState as B, GuessPath as P, SiblingState as S};
    let Some(how) = how else {
        return "not told (an older computer)".to_string();
    };
    let path = match how.path {
        P::Speculated => "guesses checked",
        P::Plain => "no guesses checked on this reply",
        P::Unknown => "a loop this build does not know",
    };
    let drafter = match how.block_drafter {
        B::Attached => "attached",
        B::AttachedInSystemMemory => "attached (in system memory: no room on its card)",
        B::NotHeld => "none (no drafter file there)",
        B::Off => "switched off there",
        B::NotThisSegment => "none (these layers cannot carry one)",
        B::HeadWritesFaster => "none (its own guess head writes faster there)",
        B::NoRoom => "none (no room beside one conversation)",
        B::FailedToLoad => "failed to load",
        B::Unknown => "unknown",
    };
    let sibling = match how.sibling_drafter {
        S::Attached => Some("attached"),
        S::NoneHeld => Some("none (no small model of its family held there)"),
        S::NoRoom => Some("none (no room beside one conversation)"),
        S::FailedToLoad => Some("failed to load"),
        // Said only where it could have guessed.
        S::NotThisPlacement | S::Unknown => None,
    };
    let mut words = String::new();
    if let Some(load) = how.loaded {
        words.push_str(&format!(
            "its model loaded first in {} ms, {} of them reading; ",
            load.ms, load.read_ms
        ));
    }
    words.push_str(&format!("{path}; block drafter {drafter}"));
    if let Some(sibling) = sibling {
        words.push_str(&format!("; small sibling {sibling}"));
    }
    if how.rounds > 0 {
        words.push_str(&format!(
            "; {} rounds wrote {} ({:.2} a round, {} guesses kept)",
            how.rounds,
            how.produced,
            f64::from(how.produced) / f64::from(how.rounds),
            how.accepted
        ));
    }
    for (name, guesser) in [
        ("block", how.block),
        ("head", how.head),
        ("card", how.card),
        ("sibling", how.sibling),
    ] {
        if let Some(g) = guesser.filter(|g| g.rounds > 0) {
            words.push_str(&format!(
                "; {name} {} rounds kept {} of {}",
                g.rounds, g.accepted, g.proposed
            ));
        }
    }
    words
}

use crate::inference::trace::LOADING_PHASE;

/// What the peers a hand-off's first token waits behind have to load first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PeersLoad {
    /// How long, where each of them has timed a load of its own (#792).
    takes: Option<std::time::Duration>,
}

impl PeersLoad {
    /// `None` where none of them says it has nothing of the model loaded. One
    /// load after the other, as `LoadAllowance::for_segments` sums them.
    fn before_the_reply(
        state: &crate::daemon::SharedState,
        waited_on: &[crate::types::PipelineSegment],
    ) -> Option<Self> {
        let local = state.identity.node_id();
        let mut loads = waited_on
            .iter()
            .filter(|s| s.node_id != *local)
            .filter_map(|s| {
                let model = &s.shard_id.model_id;
                let there = state.peer_registry.get(&s.node_id)?.capability.clone()?;
                crate::inference::scheduler::peer_says_none_of_it_is_loaded(Some(&there), &model.0)
                    .then(|| {
                        crate::inference::scheduler::time_to_load_there(
                            state,
                            &there,
                            model,
                            s.layer_range,
                        )
                    })
            })
            .peekable();
        loads.peek()?;
        Some(Self { takes: loads.sum() })
    }
}

/// "Loading the model…" on the asking request's line while a peer its first
/// token waits behind says it has none of the model loaded (#549 (b)). The
/// peer's first read report (`prompt_progress::note_report`) or first token
/// replaces it; the attempt's end takes it down if nothing did, on every way
/// it ends — a failover to a warm peer must not inherit it.
pub(super) struct LoadingShown(Option<std::sync::Arc<crate::inference::trace::RequestTrace>>);

impl LoadingShown {
    /// Puts nothing up: the line `ModelProcessPool::say_it_loads` puts up for
    /// this computer's own part of a split, and nothing took down, goes with
    /// the forward that waited for the load. What the reply waits for after it
    /// is the other computers.
    pub(super) fn until_this_part_answers(
        trace: Option<std::sync::Arc<crate::inference::trace::RequestTrace>>,
    ) -> Self {
        Self(trace)
    }

    fn start(
        trace: Option<std::sync::Arc<crate::inference::trace::RequestTrace>>,
        peers_load_first: Option<PeersLoad>,
    ) -> Self {
        let Some((trace, load)) = trace.zip(peers_load_first) else {
            return Self(None);
        };
        trace.note_loading(load.takes);
        Self(Some(trace))
    }
}

impl Drop for LoadingShown {
    fn drop(&mut self) {
        if let Some(trace) = self.0.as_ref() {
            trace.clear_progress_in(LOADING_PHASE);
        }
    }
}

#[cfg(test)]
mod loading_line_tests {
    use super::*;
    use crate::inference::trace::{LivePhase, RequestTrace};
    use std::sync::Arc;

    fn waiting_on_a_peer() -> Arc<RequestTrace> {
        let trace = Arc::new(RequestTrace::new(uuid::Uuid::new_v4(), "m", "chat"));
        let mut far =
            crate::inference::trace::local_segment(&crate::types::NodeId([7; 32]), (0, 32));
        far[0].is_local = false;
        trace.mark_assembled(crate::inference::trace::Route::Distributed, far, 0);
        trace
    }

    fn capability(resident: serde_json::Value) -> crate::types::NodeCapability {
        serde_json::from_value(serde_json::json!({
            "node_id": vec![7u8; 32],
            "ram_total_mb": 0,
            "ram_available_mb": 0,
            "disk_available_mb": 0,
            "bandwidth_mbps": 0.0,
            "hosted_shards": [],
            "max_contribution": "Moderate",
            "uptime_seconds": 0,
            "version": "0.3.332-alpha",
            "resident_layers": resident,
        }))
        .expect("a capability as a peer sends it")
    }

    /// #549 (b): a peer's own capability is read for the line — loaded is a
    /// model it names with layers; another model's layers, none at all, or a
    /// named model with none is nothing loaded; no capability is unknown and
    /// never shown as a load.
    #[test]
    fn a_peer_is_said_to_load_only_on_its_own_word() {
        use crate::inference::scheduler::peer_says_none_of_it_is_loaded as says;
        let holds = |m: &str, layers: u32| serde_json::json!([{"model_id": m, "layers": layers}]);
        assert!(!says(Some(&capability(holds("m", 48))), "m"));
        assert!(says(Some(&capability(holds("other", 48))), "m"));
        assert!(says(Some(&capability(serde_json::json!([]))), "m"));
        assert!(says(Some(&capability(holds("m", 0))), "m"));
        assert!(!says(None, "m"), "no capability: unknown, not a load");
    }

    /// #549 (b): while a peer loads, the line reads "Loading the model…"; the
    /// peer's read report replaces it and is kept past the attempt's end; an
    /// attempt that ends with the load still showing takes it down; a peer
    /// with the model loaded leaves the line as it was.
    #[test]
    fn a_hand_off_to_a_peer_loading_the_model_reads_loading_until_its_read_reports() {
        let nothing_timed = Some(PeersLoad { takes: None });
        let trace = waiting_on_a_peer();
        {
            let _shown = LoadingShown::start(Some(Arc::clone(&trace)), nothing_timed);
            assert_eq!(trace.live_status().phase, LivePhase::LoadingModel);
        }
        assert_eq!(
            trace.live_status().phase,
            LivePhase::ContactingNodes,
            "the attempt's end takes it down"
        );
        {
            let _shown = LoadingShown::start(Some(Arc::clone(&trace)), nothing_timed);
            trace.set_progress("prefill", 2, 8);
            assert_eq!(trace.live_status().phase, LivePhase::ReadingPrompt);
        }
        assert_eq!(
            trace.live_status().phase,
            LivePhase::ReadingPrompt,
            "the read that replaced it is kept"
        );
        let warm = waiting_on_a_peer();
        let _shown = LoadingShown::start(Some(Arc::clone(&warm)), None);
        assert_eq!(warm.live_status().phase, LivePhase::ContactingNodes);
    }
}

#[cfg(test)]
mod how_guessed_words_tests {
    use super::how_guessed_words;
    use swarmllm_types::{BlockDrafterState, GuessPath, Guesser, HowGuessed, SiblingState};

    #[test]
    fn a_reply_guessed_far_away_is_described_in_the_requesters_log() {
        assert_eq!(how_guessed_words(None), "not told (an older computer)");
        let how = HowGuessed {
            path: GuessPath::Speculated,
            rounds: 10,
            produced: 31,
            accepted: 21,
            block: Some(Guesser {
                rounds: 6,
                proposed: 90,
                accepted: 18,
            }),
            head: Some(Guesser::default()),
            card: None,
            block_drafter: BlockDrafterState::Attached,
            ..Default::default()
        };
        assert_eq!(
            how_guessed_words(Some(&how)),
            "guesses checked; block drafter attached; 10 rounds wrote 31 \
             (3.10 a round, 21 guesses kept); block 6 rounds kept 18 of 90"
        );
        // A whole model on a processor peer, guessing with a small sibling (#541).
        let sibling = HowGuessed {
            path: GuessPath::Speculated,
            rounds: 40,
            produced: 120,
            accepted: 80,
            block_drafter: BlockDrafterState::NotHeld,
            sibling: Some(Guesser {
                rounds: 30,
                proposed: 110,
                accepted: 70,
            }),
            sibling_drafter: SiblingState::Attached,
            ..Default::default()
        };
        assert_eq!(
            how_guessed_words(Some(&sibling)),
            "guesses checked; block drafter none (no drafter file there); small sibling attached; \
             40 rounds wrote 120 (3.00 a round, 80 guesses kept); sibling 30 rounds kept 70 of 110"
        );
        // Only a frame that checked guesses carries it (#389 (a)).
        let squeezed = HowGuessed {
            path: GuessPath::Speculated,
            rounds: 10,
            produced: 14,
            accepted: 4,
            block_drafter: BlockDrafterState::NotHeld,
            sibling_drafter: SiblingState::NoRoom,
            ..Default::default()
        };
        assert_eq!(
            how_guessed_words(Some(&squeezed)),
            "guesses checked; block drafter none (no drafter file there); small sibling none \
             (no room beside one conversation); 10 rounds wrote 14 (1.40 a round, 4 guesses kept)"
        );
        let refused = HowGuessed {
            path: GuessPath::Plain,
            block_drafter: BlockDrafterState::NoRoom,
            ..Default::default()
        };
        assert_eq!(
            how_guessed_words(Some(&refused)),
            "no guesses checked on this reply; block drafter none (no room beside one conversation)"
        );
        // One whose model that computer read from its disk first (#424).
        let cold = HowGuessed {
            loaded: Some(swarmllm_types::LoadTook {
                ms: 13_900,
                read_ms: 12_800,
            }),
            ..refused
        };
        assert_eq!(
            how_guessed_words(Some(&cold)),
            "its model loaded first in 13900 ms, 12800 of them reading; no guesses checked on this \
             reply; block drafter none (no room beside one conversation)"
        );
    }
}

#[cfg(test)]
mod first_token_budget_tests {
    use super::*;

    /// A led split's reply is counted the passes its decode took at the
    /// price of one, the prompt's included (#492): a head that guessed
    /// nothing at the priced pace reads one pass a token, one that went four
    /// times as fast a quarter of them, and a one-token reply or a price
    /// that is none tells nothing.
    #[test]
    fn a_led_splits_passes_are_its_decode_over_the_price_of_one() {
        let ms = Duration::from_millis;
        assert_eq!(
            led_rounds(65, ms(64 * 200), 200.0),
            Some(65),
            "the priced pace"
        );
        assert_eq!(led_rounds(65, ms(16 * 200), 200.0), Some(17), "four a pass");
        assert_eq!(
            led_rounds(65, ms(64 * 400), 200.0),
            Some(129),
            "slower than priced"
        );
        assert_eq!(
            led_rounds(2, ms(1), 200.0),
            Some(2),
            "at least one pass of decode"
        );
        assert_eq!(led_rounds(1, ms(5_000), 200.0), None, "nothing decoded");
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(led_rounds(65, ms(1_000), bad), None, "{bad}");
        }
        assert_eq!(
            led_rounds(65, Duration::from_secs(u64::MAX / 4), 0.001),
            Some(u32::MAX),
            "saturates"
        );
    }

    /// A peer's reports of its prompt read (#430) only ever lengthen the
    /// first-token wait: past the budget to the silence after the last one
    /// that moved, never past the ceiling from the send, and never shorter
    /// than the budget a peer that says nothing gets.
    #[test]
    fn a_moving_prompt_read_holds_the_first_token_wait_open_to_a_ceiling() {
        let sent = std::time::Instant::now();
        let base = sent + Duration::from_secs(600);
        let at = |at, longest_gap| {
            Some(crate::daemon::state::prompt_progress::LastAdvance {
                at,
                processed: 1,
                total: 1_000,
                longest_gap,
            })
        };
        let layer = Duration::from_secs(40);
        assert_eq!(first_token_deadline_after(base, sent, None), base);
        let early = sent + Duration::from_secs(10);
        assert_eq!(
            first_token_deadline_after(base, sent, at(early, layer)),
            base,
            "a report inside the budget leaves it"
        );
        let late = sent + Duration::from_secs(590);
        assert_eq!(
            first_token_deadline_after(base, sent, at(late, layer)),
            late + PROMPT_PROGRESS_SILENCE
        );
        let slow_layer = Duration::from_secs(200);
        assert_eq!(
            first_token_deadline_after(base, sent, at(late, slow_layer)),
            late + slow_layer * PROGRESS_GAPS_ALLOWED,
            "a layer slower than the silence is waited for twice over"
        );
        let very_late = sent + MEASURED_FIRST_TOKEN_MAX;
        assert_eq!(
            first_token_deadline_after(base, sent, at(very_late, layer)),
            sent + MEASURED_FIRST_TOKEN_MAX,
            "the ceiling holds a peer that reports for ever"
        );
        assert_eq!(
            first_token_deadline_after(base, sent, at(late, MEASURED_FIRST_TOKEN_MAX)),
            sent + MEASURED_FIRST_TOKEN_MAX,
            "and one that reports slowly"
        );
        let long_base = sent + MEASURED_FIRST_TOKEN_MAX + Duration::from_secs(240);
        assert_eq!(
            first_token_deadline_after(long_base, sent, at(very_late, layer)),
            long_base,
            "a measured budget with a load allowance past the ceiling stands"
        );
    }

    /// What a whole hand-off's wait says of the peer's prompt (#430): the wait
    /// less the round trip and a step, over layers × tokens; a wait that ran
    /// out (no step) says at least as much; a short prompt or a wait inside
    /// the round trip says nothing.
    #[test]
    fn a_whole_hand_offs_wait_times_its_prompt_less_the_trip_and_a_step() {
        let read = whole_prompt_floor(600_000, Some(300), 200, 64, 4_110).expect("timed");
        assert!((read - 599_500.0 / (64.0 * 4_110.0)).abs() < 1e-6, "{read}");
        let ran_out = whole_prompt_floor(600_000, Some(300), 0, 64, 4_110).expect("censored");
        assert!(ran_out > read);
        assert_eq!(
            whole_prompt_floor(600_000, None, 0, 64, WHOLE_PROMPT_FLOOR_MIN_TOKENS - 1),
            None
        );
        assert_eq!(whole_prompt_floor(250, Some(300), 0, 64, 4_110), None);
        assert_eq!(whole_prompt_floor(600_000, None, 0, 0, 4_110), None);
    }

    fn warm() -> super::super::LoadAllowance {
        super::super::LoadAllowance::none()
    }

    /// The cold load is added ON TOP of the prompt's cap, as on the segment
    /// path: a load is not prompt work.
    #[test]
    fn a_cold_load_is_added_beyond_the_prompt_ceiling() {
        use crate::inference::pipeline::LoadAllowance;
        // Two machines to load, via the only constructor a caller can reach.
        let state = test_state();
        let cold = LoadAllowance::for_segments(&state, &[segment([1u8; 32]), segment([2u8; 32])]);
        assert_eq!(cold.cold_loads(), 2);
        assert_eq!(
            first_token_timeout(usize::MAX, cold, MeasuredRead::Unknown),
            FIRST_TOKEN_TIMEOUT_MAX + cold.duration()
        );
        assert_eq!(
            first_token_timeout(0, cold, MeasuredRead::Unknown),
            FIRST_TOKEN_TIMEOUT + cold.duration()
        );
    }

    /// #430's rig, 2026-11-12: a peer that answered a whole hand-off with ONE
    /// token ("Ready") took no timing sample, and only a sample marked the
    /// model resident — so the next long prompt's wait carried a load
    /// allowance and could not time the peer's read (`measured_read=Unknown`
    /// on the ask after a wait that ran out). A reply of any length marks it.
    #[test]
    fn a_one_token_reply_marks_the_model_resident_on_its_peer() {
        use crate::inference::pipeline::LoadAllowance;
        let state = test_state();
        let seg = segment([4u8; 32]);
        let model = seg.shard_id.model_id.clone();
        let cold_loads = || LoadAllowance::for_peer(&state, &seg.node_id, &model).cold_loads();
        assert_eq!(cold_loads(), 1, "never served here: cold");
        let first_token = Duration::from_millis(900);
        note_a_whole_reply(&state, &seg, &model, first_token, first_token, 1, None);
        assert!(
            state.metrics.peer_speed.get(&seg.node_id).is_none(),
            "one token times no decode step"
        );
        assert_eq!(cold_loads(), 0, "but it proves the model is loaded there");
    }

    #[test]
    fn a_first_token_wait_is_taken_in_slices_that_never_pass_the_deadline() {
        let now = std::time::Instant::now();
        let far = now + Duration::from_secs(300);
        assert_eq!(
            first_token_wait(now, far, true),
            FirstTokenWait::Again(PEER_PRESENCE_CHECK)
        );
        let near = now + Duration::from_secs(2);
        assert_eq!(
            first_token_wait(now, near, true),
            FirstTokenWait::Again(Duration::from_secs(2))
        );
        assert_eq!(first_token_wait(near, near, true), FirstTokenWait::Expired);
    }

    /// The serving node drops the request when its last connection to us
    /// closes, so waiting out a budget that holds a cold load would be minutes
    /// spent on an answer that cannot come.
    #[test]
    fn a_peer_that_left_ends_the_wait_before_its_budget_does() {
        let now = std::time::Instant::now();
        let far = now + Duration::from_secs(372);
        assert_eq!(first_token_wait(now, far, false), FirstTokenWait::PeerLeft);
        // At the deadline the budget is what ran out, whatever the link.
        assert_eq!(first_token_wait(far, far, false), FirstTokenWait::Expired);
    }

    fn segment(node: [u8; 32]) -> crate::types::PipelineSegment {
        crate::types::PipelineSegment {
            node_id: crate::types::NodeId(node),
            shard_id: crate::types::ShardId {
                model_id: crate::types::ModelId("m".into()),
                index: 0,
            },
            layer_range: (0, 32),
            fresh_slice: false,
        }
    }

    fn test_state() -> std::sync::Arc<crate::daemon::SharedState> {
        use crate::inference::executor::ModelExecutor;
        let temp = tempfile::tempdir().unwrap();
        let db = crate::storage::db::Database::open(temp.path()).unwrap();
        let (state, _, _) = crate::daemon::SharedState::new(
            crate::config::Config::default(),
            crate::identity::Identity::generate(),
            db,
            std::sync::Arc::new(tokio::sync::Mutex::new(ModelExecutor::new())),
            None,
        );
        state
    }

    /// The line's time is the peers' own (#792): the size of what each has to
    /// read at the speed it timed itself, one after the other. One that never
    /// timed a load, or whose model this node knows no size of, leaves the line
    /// without a time; one that has it loaded is not waited for.
    #[test]
    fn a_peers_load_is_told_at_the_speed_it_timed_itself() {
        const GIB: u64 = 1 << 30;
        let state = test_state();
        let peer = |id: u8, resident: u32, ms_per_gib: Option<u32>| {
            let node = crate::types::NodeId([id; 32]);
            let mut info = crate::inference::pipeline::tests::peer_advertising(&node, 0);
            let there = info.capability.as_mut().expect("a peer that advertises");
            there.resident_layers =
                serde_json::from_value(serde_json::json!([{"model_id": "m", "layers": resident}]))
                    .expect("as a peer sends it");
            there.model_load_ms_per_gib = ms_per_gib;
            state.peer_registry.insert(node, info);
            segment([id; 32])
        };
        let (slow, quick, warm, untimed) = (
            peer(1, 0, Some(14_000)),
            peer(2, 0, Some(1_000)),
            peer(3, 32, Some(14_000)),
            peer(4, 0, None),
        );
        let told = |segments: &[&crate::types::PipelineSegment]| {
            let segments: Vec<_> = segments.iter().map(|s| (*s).clone()).collect();
            PeersLoad::before_the_reply(&state, &segments).map(|l| l.takes)
        };
        assert_eq!(told(&[&slow]), Some(None), "the model's size is not known");
        state
            .model_registry
            .register_manifest(crate::types::ModelManifest {
                id: crate::types::ModelId("m".into()),
                name: "M".into(),
                architecture: crate::types::ModelArchitecture::Llama,
                num_layers: 32,
                num_params_billions: 12.0,
                quantization: crate::types::Quantization::Q4KM,
                total_size_bytes: 7 * GIB,
                shard_count: 1,
                shards: vec![crate::types::ShardInfo {
                    index: 0,
                    layer_range: (0, 32),
                    size_bytes: 7 * GIB,
                    hash: [0u8; 32],
                    tensors: vec![],
                }],
                tokenizer_hash: [0u8; 32],
                manifest_hash: [0u8; 32],
                publisher: crate::types::NodeId([0u8; 32]),
                publish_date: chrono::Utc::now(),
                license: "MIT".into(),
                mmproj: None,
                context_length: None,
                header: None,
            });
        let secs = |s| Some(Some(std::time::Duration::from_secs(s)));
        assert_eq!(told(&[&slow]), secs(98));
        assert_eq!(told(&[&slow, &warm, &quick]), secs(105));
        assert_eq!(told(&[&slow, &untimed]), Some(None));
        assert_eq!(told(&[&warm]), None);
        assert_eq!(
            told(&[&segment([9; 32])]),
            None,
            "a peer nothing is known of"
        );
        // A number no disk has is no countdown.
        assert_eq!(told(&[&peer(5, 0, Some(u32::MAX))]), secs(420));
    }

    #[test]
    fn short_prompt_keeps_the_original_budget() {
        // A handful of tokens must not shift the long-standing default.
        assert_eq!(
            first_token_timeout(0, warm(), MeasuredRead::Unknown),
            FIRST_TOKEN_TIMEOUT
        );
        assert!(
            first_token_timeout(10, warm(), MeasuredRead::Unknown)
                < FIRST_TOKEN_TIMEOUT + Duration::from_secs(6)
        );
    }

    /// CJK sits near one token per character, so a divisor tuned for Latin
    /// prose would under-budget it — the case this fallback must not get wrong.
    #[test]
    fn fallback_estimate_does_not_undercount_multibyte_scripts() {
        let cjk = "\u{4f60}\u{597d}\u{4e16}\u{754c}".repeat(50); // 200 chars, ~200 tokens
        assert_eq!(cjk.chars().count(), 200);
        assert!(
            estimate_prompt_tokens(&cjk) >= 100,
            "multi-byte prompt under-counted: {}",
            estimate_prompt_tokens(&cjk)
        );
        // Byte length would have inflated this to ~600; chars keeps it honest.
        assert!(estimate_prompt_tokens(&cjk) <= 200);
    }

    #[test]
    fn fallback_estimate_never_returns_zero_for_a_nonempty_prompt() {
        assert_eq!(estimate_prompt_tokens(""), 0);
        assert!(
            estimate_prompt_tokens("a") >= 1,
            "a prompt must cost >= 1 token"
        );
    }

    #[test]
    fn budget_never_shrinks_below_the_base() {
        for tokens in [0, 1, 10, 100, 1_000, 100_000] {
            assert!(
                first_token_timeout(tokens, warm(), MeasuredRead::Unknown) >= FIRST_TOKEN_TIMEOUT,
                "prompt of {tokens} tokens shortened the budget"
            );
        }
    }

    /// The measured live failure: a 613-token prompt needed 285s of prefill on
    /// a 6-core CPU node and was cut off by the flat 120s budget.
    #[test]
    fn covers_the_prompt_that_timed_out_live() {
        let budget = first_token_timeout(613, warm(), MeasuredRead::Unknown);
        assert!(
            budget > Duration::from_secs(285),
            "budget {budget:?} still cuts off the prompt that measured 285s"
        );
    }

    /// A second live measurement, on a longer prompt: 1322 tokens took 319s.
    #[test]
    fn covers_the_longer_measured_prompt() {
        let budget = first_token_timeout(1322, warm(), MeasuredRead::Unknown);
        assert!(
            budget > Duration::from_secs(319),
            "budget {budget:?} cuts off a prompt measured at 319s"
        );
    }

    #[test]
    fn budget_is_monotonic_in_prompt_length() {
        let mut prev = Duration::ZERO;
        for tokens in [0, 100, 500, 1_000, 5_000, 50_000] {
            let b = first_token_timeout(tokens, warm(), MeasuredRead::Unknown);
            assert!(b >= prev, "budget went backwards at {tokens} tokens");
            prev = b;
        }
    }

    #[test]
    fn absurd_prompt_is_capped_not_overflowed() {
        // A dead peer must still be detected in bounded time.
        assert_eq!(
            first_token_timeout(usize::MAX, warm(), MeasuredRead::Unknown),
            FIRST_TOKEN_TIMEOUT_MAX
        );
        assert_eq!(
            first_token_timeout(10_000_000, warm(), MeasuredRead::Unknown),
            FIRST_TOKEN_TIMEOUT_MAX
        );
    }

    /// #430's rig: a peer on one logical CPU ran out of the 600 s wait on a
    /// 1,702-token prompt and was recorded at 16.02 ms a layer and token over
    /// TinyLlama's 22 layers — ~600 s, a floor. The next such prompt is waited
    /// for twice that, past the old ceiling; with nothing measured it is not.
    #[test]
    fn a_peer_measured_to_read_slowly_is_waited_for_past_the_old_ceiling() {
        let state = test_state();
        let node = crate::types::NodeId([9u8; 32]);
        let model = crate::types::ModelId("tinyllama".into());
        assert_eq!(
            MeasuredRead::of_whole_model(&state, &node, &model, 22, 1702),
            MeasuredRead::Unknown,
            "never timed: nothing measured"
        );
        // A wait that ran out binds alone (`ModelSpeed::note_whole_prompt_read`).
        state.note_whole_prompt_read(&node, &model, 16.02, true);
        let read = MeasuredRead::of_whole_model(&state, &node, &model, 22, 1702);
        let MeasuredRead::AtLeast(floor) = read else {
            panic!("a floor was recorded: {read:?}");
        };
        assert!(
            floor > Duration::from_secs(595) && floor < Duration::from_secs(605),
            "16.02 ms × 22 layers × 1,702 tokens is ~600 s, read {floor:?}"
        );
        let budget = first_token_timeout(1702, warm(), read);
        assert_eq!(budget, FIRST_TOKEN_TIMEOUT + floor * MEASURED_READ_MARGIN);
        assert!(budget > Duration::from_secs(1300));
        assert_eq!(
            first_token_timeout(1702, warm(), MeasuredRead::Unknown),
            FIRST_TOKEN_TIMEOUT_MAX,
            "unmeasured, the old ceiling still holds"
        );
    }

    /// A measurement can only lengthen the wait: a fast peer keeps the
    /// prompt-scaled allowance, and a cold load still goes on top.
    #[test]
    fn a_fast_measurement_never_shortens_the_wait() {
        let fast = MeasuredRead::AtLeast(Duration::from_secs(1));
        for tokens in [0, 24, 613, 1702, 100_000] {
            let unmeasured = first_token_timeout(tokens, warm(), MeasuredRead::Unknown);
            assert!(
                first_token_timeout(tokens, warm(), fast) >= unmeasured,
                "{tokens} tokens"
            );
            // Past a handful of tokens the allowance is the larger: unchanged.
            if tokens >= 24 {
                assert_eq!(first_token_timeout(tokens, warm(), fast), unmeasured);
            }
        }
        let state = test_state();
        let cold = super::super::LoadAllowance::for_segments(&state, &[segment([3u8; 32])]);
        let slow = MeasuredRead::AtLeast(Duration::from_secs(900));
        assert_eq!(
            first_token_timeout(1702, cold, slow),
            first_token_timeout(1702, warm(), slow) + cold.duration()
        );
    }

    /// A measured wait is still bounded, however slow the measurement.
    #[test]
    fn a_measured_wait_is_capped_at_an_hour() {
        let glacial = MeasuredRead::AtLeast(Duration::from_secs(36_000));
        assert_eq!(
            first_token_timeout(1702, warm(), glacial),
            MEASURED_FIRST_TOKEN_MAX
        );
        let state = test_state();
        let node = crate::types::NodeId([4u8; 32]);
        let model = crate::types::ModelId("m".into());
        state.note_whole_prompt_read(&node, &model, f32::MAX, true);
        assert_eq!(
            MeasuredRead::of_whole_model(&state, &node, &model, 80, usize::MAX),
            MeasuredRead::AtLeast(MEASURED_FIRST_TOKEN_MAX),
            "an absurd product saturates instead of overflowing"
        );
    }
}

#[cfg(test)]
mod stream_reassembly_tests {
    use super::{
        hole_wait, reply_stream_bound, ResendPolicy, StreamReassembler, HOLE_WAIT_MAX,
        HOLE_WAIT_MIN, MAX_RESEND_ASKS, OVERRUN_SLACK,
    };
    use std::time::Duration;
    use swarmllm_types::StreamingToken;

    fn content(id: u32, text: &str) -> StreamingToken {
        StreamingToken {
            request_id: uuid::Uuid::nil(),
            token_id: id,
            finish_reason: None,
            text: text.to_string(),
            usage: None,
            matched_stop_sequence: None,
            logprob: None,
            reply_ids: None,
        }
    }

    fn joined(toks: Vec<StreamingToken>) -> String {
        toks.into_iter().map(|t| t.text).collect()
    }

    /// The measured failure this oracle exists for. One emoji is several
    /// generated tokens and ONE sent token, because `decode_token` returns
    /// empty until the multi-byte codepoint completes and the serving node
    /// skips forwarding an empty-text event. Judging arrivals against
    /// `usage.completion_tokens` therefore called a perfectly delivered reply
    /// truncated: on the released v0.3.135, five emoji came back as
    /// `503 Reply truncated in transit: 9 of 12 tokens arrived` (gotcha #416).
    #[test]
    fn a_multi_byte_reply_is_not_truncated_just_because_it_generated_more_tokens() {
        let mut s = StreamReassembler::new(u32::MAX);
        // What actually goes on the wire for "🚀 ⭐ 🔥 ❤️ 🌕": one send per
        // completed codepoint, densely numbered.
        for (i, t) in ["🚀", " ⭐", " 🔥", " ❤️", " 🌕"].iter().enumerate() {
            s.push_content(content(i as u32, t));
        }
        // The peer sent 5 content tokens and says so, though it GENERATED 12.
        s.mark_done(5);
        assert_eq!(s.emitted(), 5);
        // The control: the predicate this replaced DOES fire here, so the test
        // is not passing merely because the situation is benign.
        let generated_by_the_model = 12u32;
        assert!(
            generated_by_the_model > s.emitted(),
            "the old `completion_tokens > delivered` check fires on this input"
        );
        assert!(
            !s.truncated(),
            "every token the peer sent arrived — the model generating more that \
             decoded to nothing is not a delivery failure"
        );
        assert_eq!(
            s.sent_by_peer(),
            5,
            "must report what was SENT, not generated"
        );
    }

    /// A reply stopped before the peer's last message is counted by what
    /// arrived, and what a closed channel had carried is not a finished reply
    /// (#724): five Stops in three days came back as "text with zero tokens",
    /// each charged to the volunteer who was writing.
    #[test]
    fn a_stream_cut_before_its_last_message_is_counted_and_never_finished() {
        let mut s = StreamReassembler::new(u32::MAX);
        assert!(!s.may_stand_as_it_is(), "nothing arrived");
        for (i, t) in ["The", " tide", " comes"].iter().enumerate() {
            s.push_content(content(i as u32, t));
        }
        assert_eq!(s.tokens_written(0), 3, "no count came: what arrived is it");
        assert!(
            !s.may_stand_as_it_is(),
            "three words of a reply the peer was still writing"
        );
        // Its last message counts what it GENERATED, which may be more.
        s.mark_done(3);
        assert_eq!(s.tokens_written(7), 7);
        assert!(s.may_stand_as_it_is());

        let mut nothing_to_show = StreamReassembler::new(u32::MAX);
        nothing_to_show.mark_done(3);
        assert!(!nothing_to_show.may_stand_as_it_is());
    }

    /// The control, and the reason the oracle cannot simply be deleted: a real
    /// loss must still be caught. Without this the fix above would read as
    /// "never report truncation", which is the failure mode #282 exists for.
    #[test]
    fn a_genuinely_lost_token_is_still_truncated() {
        let mut s = StreamReassembler::new(u32::MAX);
        s.push_content(content(0, "a"));
        s.push_content(content(1, "b"));
        // Token 2 never arrives.
        s.mark_done(4);
        assert!(s.truncated(), "two of four tokens arrived — that is a loss");
        assert_eq!(s.missing(), 2);
        assert_eq!(s.sent_by_peer(), 4);
    }

    // ── Filling a hole (gotcha #438) ──

    /// The shape of the measured failure: a token early in the reply is lost,
    /// later ones arrive and wait behind it. The reassembler must say so and
    /// name exactly the range to ask for.
    #[test]
    fn a_hole_names_the_range_to_ask_for() {
        let mut s = StreamReassembler::new(u32::MAX);
        s.push_content(content(0, "a"));
        s.push_content(content(1, "b"));
        assert!(!s.has_hole(), "nothing missing yet");
        assert_eq!(s.resend_range(), None);
        // 2 is lost; 3 and 4 land.
        s.push_content(content(3, "d"));
        s.push_content(content(4, "e"));
        assert!(s.has_hole());
        assert_eq!(s.resend_range(), Some((2, 3)));
        // The done token widens what is known to be missing.
        s.mark_done(7);
        assert_eq!(
            s.resend_range(),
            Some((2, 3)),
            "ask for the hole, not the tail"
        );
        // The resend arrives: the run drains through the buffered tokens.
        let released = s.push_content(content(2, "c"));
        assert_eq!(released.len(), 3);
        assert_eq!(s.emitted(), 5);
        // 5 and 6 were promised and are still missing — a hole with nothing
        // buffered behind it is bounded by the total instead.
        assert!(s.has_hole());
        assert_eq!(s.resend_range(), Some((5, 7)));
    }

    /// A resend that races the original — or an original arriving after its
    /// resend — must not be buffered for ever as a phantom hole.
    #[test]
    fn a_duplicate_of_an_emitted_token_is_ignored() {
        let mut s = StreamReassembler::new(u32::MAX);
        s.push_content(content(0, "a"));
        s.push_content(content(1, "b"));
        assert!(s.push_content(content(1, "b")).is_empty());
        assert!(s.push_content(content(0, "a")).is_empty());
        assert_eq!(s.buffered(), 0);
        assert!(!s.has_hole());
        assert_eq!(s.emitted(), 2);
    }

    /// A done token repeated while stragglers are awaited adds nothing: each
    /// repeat used to push its logprob, a list a peer could grow without end.
    #[test]
    fn a_repeated_done_token_keeps_no_more_logprobs() {
        let done = |total: u32| StreamingToken {
            finish_reason: Some(swarmllm_types::NetworkFinishReason::Stop),
            logprob: Some(swarmllm_types::TokenLogProbEntry {
                token: "x".into(),
                logprob: -0.5,
                top_logprobs: Vec::new(),
            }),
            ..content(total, "")
        };
        let mut s = StreamReassembler::new(16);
        s.push_content(content(1, "b")); // 0 still in flight: the stream waits
        assert!(s.note_done(&done(2)).is_some(), "the first done's is kept");
        assert!(!s.is_complete());
        for _ in 0..1_000 {
            assert!(s.note_done(&done(2)).is_none(), "a repeat's never is");
        }
        assert!(!s.is_complete(), "a repeat changes nothing else either");
        s.push_content(content(0, "a"));
        assert!(s.is_complete());
    }

    #[test]
    fn a_peer_streaming_past_the_requests_max_tokens_is_stopped() {
        // Sweep 2026-10-24: the buffer is keyed by the peer's own number, so a
        // peer that skipped 0 and sent 1, 2, 3, … grew it without end.
        let limit = 4 + OVERRUN_SLACK;
        let mut s = StreamReassembler::new(4);
        for id in 1..limit {
            assert!(!s.overruns(&content(id, "x")), "{id}");
            assert!(s.push_content(content(id, "x")).is_empty(), "0 never came");
        }
        assert!(s.overruns(&content(limit, "x")));
        assert!(s.overruns(&content(u32::MAX, "x")));
        // An unsequenced peer (every id 0) is held to the count.
        let mut s = StreamReassembler::new(4);
        for _ in 0..limit {
            assert!(!s.overruns(&content(0, "x")));
            s.push_content(content(0, "x"));
        }
        assert!(s.overruns(&content(0, "x")));
    }

    #[test]
    fn a_late_token_from_the_attempt_before_a_continuation_is_not_an_overrun() {
        // 500 of a 512-token reply reached the reader, then the stream was cut;
        // the continuation asks the same peer for the last 12 under the same
        // wire id, and a straggler numbered 505 from the first attempt lands.
        let before = crate::types::ReplyContinuation {
            text: "…".into(),
            tokens: 500,
        };
        let continued = StreamReassembler::new(reply_stream_bound(12, Some(&before)));
        assert!(!continued.overruns(&content(505, "x")));
        // The whole reply's budget is still a bound.
        assert!(continued.overruns(&content(512 + OVERRUN_SLACK, "x")));
        // A first attempt is held to what it asked for.
        let first = StreamReassembler::new(reply_stream_bound(12, None));
        assert!(first.overruns(&content(505, "x")));
    }

    /// An unsequenced peer has arrival order and nothing else: no holes, no
    /// asks, exactly the behaviour it always had.
    #[test]
    fn an_unsequenced_peer_never_has_a_hole() {
        let mut s = StreamReassembler::new(u32::MAX);
        s.push_content(content(0, "a"));
        s.push_content(content(0, "b"));
        s.mark_done(0);
        assert!(!s.has_hole());
        assert_eq!(s.resend_range(), None);
    }

    /// The policy is what bounds the wait: a peer that never answers an ask
    /// runs the budget out and the old deadlines take over.
    #[test]
    fn asks_are_budgeted_and_need_the_peers_support() {
        let mut p = ResendPolicy::new(true);
        for _ in 0..MAX_RESEND_ASKS {
            assert!(p.can_ask());
            assert!(p.ask());
        }
        assert!(!p.can_ask());
        assert!(!p.ask(), "an exhausted budget spends nothing");
        assert_eq!(p.asks(), MAX_RESEND_ASKS);

        let mut old_peer = ResendPolicy::new(false);
        assert!(!old_peer.can_ask());
        assert!(!old_peer.ask());
        assert_eq!(old_peer.asks(), 0);
    }

    /// A few round trips, never less than a second, never more than five.
    #[test]
    fn the_hole_wait_scales_with_the_peer_and_stays_bounded() {
        assert_eq!(hole_wait(None), HOLE_WAIT_MIN);
        assert_eq!(hole_wait(Some(0)), HOLE_WAIT_MIN);
        assert_eq!(hole_wait(Some(300)), Duration::from_millis(1200));
        assert_eq!(hole_wait(Some(10_000)), HOLE_WAIT_MAX);
    }

    /// A peer too old to sequence sends zeros throughout and cannot tell us
    /// what to expect, so it must never be judged truncated — the same
    /// degradation `is_complete` makes for mixed-version swarms.
    #[test]
    fn an_unsequenced_peer_is_never_called_truncated() {
        let mut s = StreamReassembler::new(u32::MAX);
        s.push_content(content(0, "a"));
        s.push_content(content(0, "b"));
        s.mark_done(0);
        assert!(!s.truncated());
    }

    /// The measured failure. A peer at ~6s RTT answered "Cherry" as two tokens,
    /// and the done token — a separate request_response send with no ordering
    /// relative to them — overtook both. The coordinator stopped there and
    /// returned "", while `usage` correctly reported 2 completion tokens.
    #[test]
    fn a_done_token_that_overtakes_the_content_does_not_end_the_stream() {
        let mut s = StreamReassembler::new(u32::MAX);
        s.mark_done(2);
        assert!(
            !s.is_complete(),
            "the peer said it sent 2 tokens and none have arrived — finishing here \
             is what truncated the reply"
        );
        assert_eq!(s.missing(), 2);

        assert_eq!(joined(s.push_content(content(0, "Ch"))), "Ch");
        assert!(!s.is_complete(), "still one token outstanding");

        assert_eq!(joined(s.push_content(content(1, "erry"))), "erry");
        assert!(s.is_complete(), "both tokens in — now the stream is done");
    }

    /// Content tokens race each other too, so arrival order is not text order.
    #[test]
    fn out_of_order_content_is_emitted_in_generation_order() {
        let mut s = StreamReassembler::new(u32::MAX);

        // Token 1 wins the race; nothing may be emitted yet or the reply reads
        // "erryCh".
        assert!(s.push_content(content(1, "erry")).is_empty());
        // Token 0 lands and releases both, in order.
        assert_eq!(joined(s.push_content(content(0, "Ch"))), "Cherry");
    }

    /// A token arriving is NOT the same as a token being shown, and the
    /// difference decides whether a request is a success or a failure.
    ///
    /// This is the state the caller has to distinguish: the peer's later tokens
    /// landed, the FIRST one never did, so the reassembler is holding content it
    /// cannot release. `emitted()` is 0 while tokens have definitely arrived.
    ///
    /// The loop in `stream_remote_tokens` used to decide "did we get anything?"
    /// from whether a token had arrived (`first`), which is true here — so a
    /// closed channel or a straggler timeout took the graceful end-of-stream
    /// path and returned an EMPTY reply as a success. Reported 2026-08-11 as
    /// intermittent empty answers, ~50% of remote calls, each taking 35-39s,
    /// charged for and never refunded. It has to key off `emitted()`.
    #[test]
    fn tokens_can_arrive_while_nothing_can_be_shown() {
        let mut s = StreamReassembler::new(u32::MAX);
        s.mark_done(3);

        // Tokens 1 and 2 arrive; token 0 is lost.
        assert!(s.push_content(content(1, "ell")).is_empty());
        assert!(s.push_content(content(2, "o")).is_empty());

        assert_eq!(
            s.emitted(),
            0,
            "nothing can be released while the first token is missing"
        );
        assert_eq!(s.buffered(), 2, "but tokens HAVE arrived");
        assert!(!s.is_complete());
        // `missing()` counts what has not been EMITTED, not what is absent from
        // the wire: 3, even though only token 0 is actually lost and the other
        // two are sitting in the buffer. Worth stating, because reading it as
        // "tokens the peer still owes us" is wrong and this test asserted that
        // first.
        assert_eq!(s.missing(), 3);

        // Emitting only the consecutive run stays correct once the hole fills.
        assert_eq!(joined(s.push_content(content(0, "H"))), "Hello");
        assert_eq!(s.emitted(), 3);
    }

    /// The converse, so the guard cannot be "always error on a gap": a reply
    /// that lost a token in the MIDDLE has a real prefix, and the caller is
    /// better served by it than by an error.
    #[test]
    fn a_hole_after_the_start_still_leaves_something_to_return() {
        let mut s = StreamReassembler::new(u32::MAX);
        s.mark_done(3);
        assert_eq!(joined(s.push_content(content(0, "Hi"))), "Hi");
        assert!(s.push_content(content(2, "!")).is_empty());
        assert_eq!(s.emitted(), 1, "the prefix is real and worth returning");
        assert!(!s.is_complete());
    }

    /// The count reported to the caller must describe what they RECEIVED.
    ///
    /// `usage` rides on the done token, which always arrives; content tokens
    /// can be lost. So a reply that lost tokens carried the peer's full count
    /// next to a short answer — the exact disagreement that identifies a
    /// delivery failure (#282), handed to clients as fact and, worse, used as
    /// the quantity the request is billed on.
    ///
    /// `emitted()` is the honest number and is what the caller now sees.
    #[test]
    fn delivered_token_count_is_what_the_caller_received() {
        let mut s = StreamReassembler::new(u32::MAX);
        s.mark_done(4);
        assert_eq!(joined(s.push_content(content(0, "a"))), "a");
        assert_eq!(joined(s.push_content(content(1, "b"))), "b");
        // Tokens 2 and 3 never arrive.
        assert_eq!(
            s.emitted(),
            2,
            "two tokens reached the caller; the peer claims four"
        );
        assert!(!s.is_complete(), "the reply is short and known to be short");
    }

    /// ...and a complete reply must not be clamped: emitted equals claimed, so
    /// the guard is invisible on the normal path.
    #[test]
    fn a_complete_reply_reports_every_token_it_generated() {
        let mut s = StreamReassembler::new(u32::MAX);
        s.mark_done(3);
        for (i, t) in [(0, "x"), (1, "y"), (2, "z")] {
            assert!(!s.push_content(content(i, t)).is_empty());
        }
        assert!(s.is_complete());
        assert_eq!(s.emitted(), 3, "nothing to clamp on a complete reply");
    }

    /// A late token releases everything buffered behind it in one go.
    #[test]
    fn a_single_late_token_releases_the_whole_run_behind_it() {
        let mut s = StreamReassembler::new(u32::MAX);
        assert!(s.push_content(content(3, "d")).is_empty());
        assert!(s.push_content(content(1, "b")).is_empty());
        assert!(s.push_content(content(2, "c")).is_empty());
        assert_eq!(joined(s.push_content(content(0, "a"))), "abcd");
    }

    /// A peer on an older build sends `token_id: 0` for every token. It cannot
    /// say what to wait for, so arrival order is the only order available and
    /// its done token must finish the stream immediately — the behaviour that
    /// shipped before sequencing existed.
    #[test]
    fn an_unsequenced_peer_still_streams_in_arrival_order_and_completes() {
        let mut s = StreamReassembler::new(u32::MAX);
        assert_eq!(joined(s.push_content(content(0, "Ch"))), "Ch");
        assert_eq!(joined(s.push_content(content(0, "erry"))), "erry");

        s.mark_done(0);
        assert!(
            s.is_complete(),
            "an old peer reports 0; waiting for tokens it will never number \
             would hang every request it serves"
        );
    }

    /// The first token legitimately carries id 0, so a stream is only known to
    /// be sequenced once something non-zero shows up — including the done
    /// token, which is what identifies a modern peer that sent exactly one.
    #[test]
    fn a_single_token_reply_is_recognised_as_sequenced_by_its_done_token() {
        let mut s = StreamReassembler::new(u32::MAX);
        assert_eq!(joined(s.push_content(content(0, "Cherry"))), "Cherry");
        s.mark_done(1);
        assert!(s.is_complete());
        assert_eq!(s.missing(), 0);
    }

    /// A modern peer that generated nothing at all still terminates.
    #[test]
    fn an_empty_reply_completes() {
        let mut s = StreamReassembler::new(u32::MAX);
        s.mark_done(0);
        assert!(s.is_complete());
    }

    /// A duplicate or already-emitted id must not stall the stream. It lands in
    /// the buffer at a slot the drain has passed and stays there until the
    /// request ends — bounded by one reply's token count — while completion
    /// still turns on `next_seq`, so nothing waits on it.
    #[test]
    fn a_late_duplicate_does_not_stall_completion() {
        let mut s = StreamReassembler::new(u32::MAX);
        assert_eq!(joined(s.push_content(content(0, "a"))), "a");
        assert_eq!(joined(s.push_content(content(1, "b"))), "b");
        // Token 0 again, after both have been emitted.
        assert!(s.push_content(content(0, "a")).is_empty());
        s.mark_done(2);
        assert!(
            s.is_complete(),
            "a re-delivered token must not hold the stream open"
        );
    }

    /// Losing a token must not reorder what survives: the consecutive prefix is
    /// returned and the tokens stranded behind the gap are reported, not
    /// spliced in.
    #[test]
    fn a_permanent_gap_leaves_a_prefix_rather_than_a_scrambled_reply() {
        let mut s = StreamReassembler::new(u32::MAX);
        assert_eq!(joined(s.push_content(content(0, "a"))), "a");
        assert!(s.push_content(content(2, "c")).is_empty());
        s.mark_done(3);

        assert!(!s.is_complete());
        assert_eq!(s.emitted(), 1);
        assert_eq!(s.missing(), 2);
        assert_eq!(
            s.buffered(),
            1,
            "token 2 is held, never emitted out of order"
        );
    }

    /// A reply that lost tokens in transit must not set the peer's speed. This
    /// is the fix for a live incident: a transport failure recorded an RTX 4050
    /// at 345 ms/layer against its real 3.1, which demoted the swarm's only GPU
    /// behind a laptop CPU until the figure expired.
    #[test]
    fn a_truncated_stream_is_not_a_speed_measurement() {
        assert!(
            !super::delegated_sample_is_usable(true, 60, 16),
            "a stream that lost tokens must not be measured, however many arrived"
        );
        assert!(
            !super::delegated_sample_is_usable(true, 3, 16),
            "the badly truncated case is the one that poisoned the EMA"
        );
        assert!(
            super::delegated_sample_is_usable(false, 60, 16),
            "an intact reply is exactly what we want to measure"
        );
    }

    /// The pre-existing guards still hold: one token cannot describe a decode
    /// rate, and a zero-layer segment cannot be normalised.
    #[test]
    fn a_sample_still_needs_more_than_one_token_and_some_layers() {
        assert!(!super::delegated_sample_is_usable(false, 1, 16));
        assert!(!super::delegated_sample_is_usable(false, 0, 16));
        assert!(!super::delegated_sample_is_usable(false, 60, 0));
    }
}

#[cfg(test)]
mod head_feature_tests {
    use crate::types::features::{supports, ALL, DELEGATED_SPLIT, TEMPLATE_VARS};
    use crate::types::{InferenceRequest, KeepAsked, ModelId, RequestedBy, TemplateVars};

    /// A request carrying template variables (#391) is led only by a head that
    /// renders with them: an older one would drop the caller's
    /// `enable_thinking` without a word. One without them asks nothing new.
    #[test]
    fn template_variables_are_handed_only_to_a_head_that_renders_them() {
        let request = |vars: Option<TemplateVars>| {
            InferenceRequest::local(
                ModelId("m".into()),
                Vec::new(),
                Default::default(),
                true,
                None,
                None,
                None,
                vars,
                KeepAsked::Unasked,
                RequestedBy::Owner,
            )
        };
        let mut map = serde_json::Map::new();
        map.insert("enable_thinking".into(), serde_json::json!(false));

        let plain = super::features_a_head_needs(&request(None));
        assert_eq!(plain, DELEGATED_SPLIT);
        let asked = super::features_a_head_needs(&request(Some(TemplateVars(map))));
        assert_eq!(asked, DELEGATED_SPLIT | TEMPLATE_VARS);

        let older_head = ALL & !TEMPLATE_VARS;
        assert!(supports(older_head, plain));
        assert!(!supports(older_head, asked));
        assert!(supports(ALL, asked));
    }

    /// A request naming `min_p`, `repetition_penalty` or `seed` is led only by
    /// a head that draws with them (field report 2026-12-11); one naming none
    /// asks nothing new of a head.
    #[test]
    fn sampling_extras_are_handed_only_to_a_head_that_draws_with_them() {
        use crate::types::features::SAMPLING_EXTRAS;
        let request = |sampling: crate::types::SamplingParams| {
            let mut r = InferenceRequest::local(
                ModelId("m".into()),
                Vec::new(),
                Default::default(),
                true,
                None,
                None,
                None,
                None,
                KeepAsked::Unasked,
                RequestedBy::Owner,
            );
            r.sampling_params = sampling;
            r
        };
        let plain = super::features_a_head_needs(&request(Default::default()));
        assert_eq!(plain, DELEGATED_SPLIT);
        let seeded = super::features_a_head_needs(&request(crate::types::SamplingParams {
            seed: Some(3),
            ..Default::default()
        }));
        assert_eq!(seeded, DELEGATED_SPLIT | SAMPLING_EXTRAS);
        assert!(!supports(ALL & !SAMPLING_EXTRAS, seeded));
        assert!(supports(ALL, seeded));
    }
}

#[cfg(test)]
mod held_draw_tests {
    use super::held_draw_for;
    use crate::types::{ReplyGrammar, SamplingParams};

    /// #587: a hand-off carries the grammar and the budget only to a peer
    /// advertising `features::HELD_DRAW`, both or neither.
    #[test]
    fn a_held_draw_is_handed_only_to_a_peer_that_reads_it() {
        let grammar = ReplyGrammar {
            schema: serde_json::json!({"type": "object"}),
            written: String::new(),
        };
        let sampling = SamplingParams {
            reply_grammar: Some(std::sync::Arc::new(grammar.clone())),
            scratchpad_budget: Some(64),
            ..Default::default()
        };
        assert_eq!(held_draw_for(&sampling, true), (Some(grammar), Some(64)));
        assert_eq!(held_draw_for(&sampling, false), (None, None));
        assert_eq!(
            held_draw_for(&SamplingParams::default(), true),
            (None, None)
        );
    }
}

#[cfg(test)]
mod refused_length_tests {
    use crate::types::{
        InferenceRequest, KeepAsked, ModelId, NodeId, PipelineAssignment, PipelineSegment,
        RequestedBy, ShardId,
    };

    /// #598: a peer's refusal of a whole-model hand-off for length outlives the
    /// request — every later plan reads it through `peer_served_context` — while
    /// the peer is still barred from this request's retry.
    #[test]
    fn a_hand_off_refused_for_length_is_remembered_for_that_peer_and_model() {
        let state = crate::inference::pipeline::tests::make_test_state();
        let request = InferenceRequest::local(
            ModelId("m".into()),
            Vec::new(),
            Default::default(),
            true,
            None,
            None,
            None,
            None,
            KeepAsked::Unasked,
            RequestedBy::Owner,
        );
        let request_id = request.id;
        let (tx, _rx) = tokio::sync::mpsc::channel(8);
        let peer = NodeId([9; 32]);
        let model = ModelId("m".into());
        let segment = PipelineSegment {
            node_id: peer.clone(),
            shard_id: ShardId {
                model_id: model.clone(),
                index: 0,
            },
            layer_range: (0, 32),
            fresh_slice: false,
        };
        let assignment = PipelineAssignment {
            request_id,
            segments: vec![segment.clone()],
            standbys: vec![],
            tp_groups: vec![],
            supports_speculative: false,
        };
        let exec = super::PipelineExecutor::new(state.clone(), tx, request, assignment);
        assert_eq!(state.peer_served_context(&peer, &model), None);

        let refusal = crate::error::longer_than_served(40_191, 8192).to_string();
        assert!(exec
            .longer_than_this_peer_serves(&refusal, &segment)
            .is_some());
        assert_eq!(state.peer_served_context(&peer, &model), Some(8192));
        assert!(state.holder_blacklisted_for_request(request_id, &peer));
        assert_eq!(
            state.peer_served_context(&peer, &ModelId("other".into())),
            None,
            "a fact about this model only"
        );
    }
}

#[cfg(test)]
mod silent_delegate_tests {
    //! #617 (b): a delegate SILENT before its first token is barred from the
    //! request and the plan that starts on it is not driven from here — the
    //! router plans again without it. A delegate that SAID no keeps the
    //! same-plan fallback and bars nobody, even where what it said reads back
    //! as `PeerUnresponsive`.
    use crate::error::SwarmError;
    use crate::inference::pipeline::tests::{make_test_state, peer_advertising};
    use crate::types::*;
    use std::sync::Arc;
    use swarmllm_types::node::features::DELEGATED_SPLIT;

    struct Fixture {
        state: Arc<crate::daemon::SharedState>,
        exec: super::PipelineExecutor,
        net_rx: tokio::sync::mpsc::Receiver<NetworkCommand>,
        request_id: uuid::Uuid,
        head: NodeId,
        tail: NodeId,
    }

    /// A split of `m` none of which is ours: `head` holds [0,16) and leads
    /// splits, `tail` [16,32); both connected and addressable.
    fn fixture() -> Fixture {
        let state = make_test_state();
        let (head, tail) = (NodeId([0x0b; 32]), NodeId([0x0c; 32]));
        state
            .peer_registry
            .insert(head.clone(), peer_advertising(&head, DELEGATED_SPLIT));
        state
            .peer_registry
            .insert(tail.clone(), peer_advertising(&tail, 0));
        for node in [&head, &tail] {
            state.connected_node_ids.insert(node.clone());
            state.peer_id_map.insert(node.clone(), node.0.to_vec());
        }
        let model = ModelId("m".into());
        let request = InferenceRequest::local(
            model.clone(),
            vec![ChatMessage {
                role: Role::User,
                content: "hello".into(),
                images: vec![],
                tool: Default::default(),
            }],
            Default::default(),
            false,
            None,
            None,
            None,
            None,
            KeepAsked::Unasked,
            RequestedBy::Owner,
        );
        let request_id = request.id;
        let segment = |node: &NodeId, layer_range| PipelineSegment {
            node_id: node.clone(),
            shard_id: ShardId {
                model_id: model.clone(),
                index: 0,
            },
            layer_range,
            fresh_slice: false,
        };
        let assignment = PipelineAssignment {
            request_id,
            segments: vec![segment(&head, (0, 16)), segment(&tail, (16, 32))],
            standbys: vec![],
            tp_groups: vec![],
            supports_speculative: false,
        };
        let (tx, net_rx) = tokio::sync::mpsc::channel(8);
        let exec = super::PipelineExecutor::new(state.clone(), tx, request, assignment);
        assert!(
            super::delegation_eligible(&exec),
            "fixture: the split is handed to its head"
        );
        Fixture {
            state,
            exec,
            net_rx,
            request_id,
            head,
            tail,
        }
    }

    /// The hand-off's id on the wire, read off the request it sent.
    async fn handed_off(net_rx: &mut tokio::sync::mpsc::Receiver<NetworkCommand>) -> uuid::Uuid {
        loop {
            if let NetworkCommand::SendDirectMessage {
                message: SwarmMessage::RemoteGenerateRequest(sent),
                ..
            } = net_rx.recv().await.expect("the hand-off is sent")
            {
                return sent.request_id;
            }
        }
    }

    #[tokio::test]
    async fn a_delegate_silent_before_its_first_token_is_barred_and_the_request_planned_again() {
        let Fixture {
            state,
            mut exec,
            mut net_rx,
            request_id,
            head,
            tail,
        } = fixture();
        let (outcome, ()) = tokio::join!(exec.try_delegated_split(None), async {
            let wire_id = handed_off(&mut net_rx).await;
            // What the daemon's ACK sweep does to a request the peer never
            // acknowledged: it closes the reply's channel.
            state.streaming_token_txs.remove(&wire_id);
        });
        assert!(
            matches!(outcome, Err(SwarmError::PeerUnresponsive(_))),
            "the silence goes to the router, which re-plans by this type — never the same \
             plan driven from here: {:?}",
            outcome.as_ref().map(Option::is_some)
        );
        assert!(
            state.holder_blacklisted_for_request(request_id, &head),
            "the re-plan must leave the silent head out"
        );
        assert!(
            !state.holder_blacklisted_for_request(request_id, &tail),
            "the rest of the chain did nothing wrong"
        );
        assert!(
            !state.holder_blacklisted_for_request(uuid::Uuid::new_v4(), &head),
            "barred from this request only"
        );
    }

    #[tokio::test]
    async fn a_delegate_that_says_no_before_its_first_token_hands_the_plan_back_and_bars_nobody() {
        let Fixture {
            state,
            mut exec,
            mut net_rx,
            request_id,
            head,
            tail,
        } = fixture();
        let (outcome, ()) = tokio::join!(exec.try_delegated_split(None), async {
            let wire_id = handed_off(&mut net_rx).await;
            let sink = state
                .streaming_token_txs
                .get(&wire_id)
                .map(|s| s.tx.clone())
                .expect("the reply's channel is open");
            // The head's OWN report that a computer of its chain went quiet:
            // it reads back as `PeerUnresponsive`, and is still the head
            // answering, not the head silent.
            let said = SwarmError::PeerUnresponsive("its own segment timed out".into());
            sink.send(swarmllm_types::StreamingToken {
                request_id: wire_id,
                token_id: 0,
                finish_reason: Some(NetworkFinishReason::Error(said.to_string())),
                text: String::new(),
                usage: None,
                matched_stop_sequence: None,
                logprob: None,
                reply_ids: None,
            })
            .await
            .expect("the hand-off is listening");
        });
        assert!(
            matches!(outcome, Ok(None)),
            "a delegate that answered keeps the same-plan fallback: {:?}",
            outcome.as_ref().err()
        );
        assert!(!state.holder_blacklisted_for_request(request_id, &head));
        assert!(!state.holder_blacklisted_for_request(request_id, &tail));
    }
}

#[cfg(test)]
mod a_plan_outlived_by_a_wait {
    use super::lost_a_part;
    use crate::types::NodeId;

    /// A computer that gave back a part of its run is named, one that gave back a part of another run is not, and a plan every computer still
    /// holds is driven (#784).
    #[test]
    fn a_plan_is_not_driven_once_a_part_of_it_was_given_back() {
        let mut manifest = crate::model::registry::servability_tests::manifest("m", 3, 12);
        for (part, at) in manifest.shards.iter_mut().zip([0, 4, 8]) {
            part.layer_range = (at, at + 4);
        }
        let [a, b] = [1u8, 2].map(|n| NodeId([n; 32]));
        let runs = || [(a.clone(), (0, 6)), (b.clone(), (6, 12))].into_iter();
        let held = |by: [Vec<&NodeId>; 3]| {
            let by = by.map(|v| v.into_iter().cloned().collect::<Vec<_>>());
            move |part: u32| by[part as usize].clone()
        };
        let all = held([vec![&a], vec![&a, &b], vec![&b]]);
        assert_eq!(lost_a_part(&manifest, runs(), all), None);
        let b_lost_its_last = held([vec![&a], vec![&a, &b], vec![&a]]);
        assert_eq!(
            lost_a_part(&manifest, runs(), b_lost_its_last),
            Some((b.clone(), (6, 12)))
        );
        // The part two runs read, held by one of the two.
        let a_lost_the_shared = held([vec![&a], vec![&b], vec![&b]]);
        assert_eq!(
            lost_a_part(&manifest, runs(), a_lost_the_shared),
            Some((a.clone(), (0, 6)))
        );
        // `b` holds none of the first part, and runs none of it.
        let unread = held([vec![&a], vec![&a, &b], vec![&b]]);
        assert_eq!(lost_a_part(&manifest, runs(), unread), None);
    }
}
