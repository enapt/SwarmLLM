use std::sync::Arc;

use tokio::sync::{mpsc, watch};

use crate::identity::nickname::NicknameRecordExt;
use crate::inference::router::RouterCommand;
use crate::model::manifest::ModelManifestExt;
use crate::types::{AuthenticatedMessage, EphemeralKeyExchange, NetworkCommand, SwarmMessage};

use super::state::{SharedState, TpAllReduceCollector};

/// Maximum concurrent LayerForward tasks, at the highest contribution level.
///
/// This is work done FOR OTHER PEOPLE, so how much of it a node accepts has to
/// follow what its owner agreed to give — see [`max_concurrent_forwards`].
const MAX_CONCURRENT_FORWARDS_MAX: usize = 64;

/// Concurrent peer forwards this node will run at once, by contribution level.
///
/// This was a flat 64 on every node whatever its owner had chosen, and
/// `Minimal` is the DEFAULT — so a stock home machine would accept 64
/// simultaneous inference forwards from the swarm. On the hardware this is
/// actually aimed at (gaming PCs, home desktops) that is precisely how a node
/// gets swamped: each forward is a real model step, and 64 of them at once
/// makes the machine unusable for the person sitting in front of it.
///
/// A contribution setting has to mean something everywhere resources are spent,
/// not only where it was convenient to plumb it. This is the concurrency half
/// of that; `contribution_share_for` (system RAM) and `vram_reserve_fraction_for`
/// (the graphics card) in `config/node.rs` are the memory half.
///
/// The floor is deliberately not 1: a single-permit node cannot participate in
/// tensor-parallel work at all, and refusing everything is its own kind of
/// broken. `Minimal` still accepts real work — just not an unbounded amount of
/// it.
///
/// **This is also the only bound on inference upload bandwidth, deliberately.**
/// Shard serving is rate-limited by `ResourceConfig::shard_upload_mbps`, and the
/// obvious symmetry would be to throttle tensor forwards the same way. That
/// would make things worse, not better. A forward is latency-critical: the
/// coordinator is holding a segment timeout open waiting for it, so slowing the
/// bytes down does not produce a slower answer, it produces a *timeout* — and
/// the peer has then burned the compute for nothing and taken a serve-failure
/// penalty for it. Throttling converts a degraded success into a failure.
///
/// Bounding concurrency instead limits how many forwards can be in flight, and
/// therefore the peak, without stretching any single one past its deadline. The
/// complementary half is admission: `state.metrics.peer_speed` measures each
/// peer's real prefill/decode rate and both sizes the segment timeouts and ranks
/// candidates, so a node on a thin uplink is chosen less often rather than
/// being handed work it will fail to deliver. Refusing work you cannot serve is
/// the correct control here; serving it slowly is not.
fn max_concurrent_forwards(contribution: &swarmllm_types::ContributionMode) -> usize {
    match contribution {
        swarmllm_types::ContributionMode::Minimal => 8,
        swarmllm_types::ContributionMode::Moderate => 24,
        swarmllm_types::ContributionMode::Maximum => MAX_CONCURRENT_FORWARDS_MAX,
    }
}

/// Concurrent forwards from ONE peer, so a single peer cannot take the whole
/// semaphore. Half the total, floored at 4 — below that a tensor-parallel group
/// (24 per-layer forwards per token step at full size) cannot make progress at
/// all, and the cap stops being a limit and starts being a failure.
fn max_forwards_per_peer(contribution: &swarmllm_types::ContributionMode) -> usize {
    (max_concurrent_forwards(contribution) / 2).max(4)
}

/// May a request that has not started here — a forward that STARTS one (a
/// prompt pass, `sequence_num == 0`), a whole-model generation, an image
/// encode — take a slot, with `available` of `total` node-wide slots free?
///
/// Not while this node holds back new work for other computers (`hold`, from
/// `SharedState::peer_work_hold_now`): on a metered connection (#277), while
/// this computer is too hot or its graphics driver is not answering (#440,
/// `daemon::host_heat`), or while an update drains it before its restart
/// (#444, `update_restart::drain`). Its capability already tells peers it takes no
/// inference work, so a request arriving anyway comes from a peer still
/// holding the last one, and is refused out loud like any other. Work already
/// running here goes on, as a download already under way does — until a heat
/// hold stops it too (`PeerWorkHold::stops_running_work`, read by
/// [`admit_own_forward`] and [`admit_stream_chunk`] for every forward).
/// REQUIRED, so every path that admits a new request answers it.
///
/// And only while a quarter of the slots (at least one) stays free: that
/// reserve is for the next steps of requests already running here, which the
/// node-wide cap used to refuse like any newcomer — so under load a reply that
/// had been running for minutes could lose its next token to a request that
/// had not started (#123). vLLM draws the same line: a running sequence is not
/// evicted to admit a waiting one. A forward that claims to continue a request
/// is sender-chosen, so claiming it only reaches the reserve; the per-peer cap
/// and the node-wide cap still bound it.
///
/// And only for a requester that may use the swarm — shares at least two
/// parts and runs a recent release (`requester`, from
/// `SharedState::swarm_use_of_peer`; `daemon::state::swarm_use`). REQUIRED for
/// the metered answer's reason: no path that starts a peer's request here can
/// be added without answering it.
fn admits_a_new_request(
    available: usize,
    total: usize,
    hold: Option<PeerWorkHold>,
    requester: &SwarmUse,
) -> Result<(), ForwardRefused> {
    may_use_the_swarm(requester)?;
    refuse_for_the_hold(hold)?;
    if available > (total / 4).max(1) {
        Ok(())
    } else {
        Err(ForwardRefused::KeptForRunning)
    }
}

/// The swarm-use half of [`admits_a_new_request`], on its own for the one
/// start that skips the rest: a tensor-parallel layer's prompt pass, whose
/// slot rules are deliberately not applied (`admit_own_forward`) but whose
/// requester is judged like any other.
fn may_use_the_swarm(requester: &SwarmUse) -> Result<(), ForwardRefused> {
    if requester.is_allowed() {
        Ok(())
    } else {
        Err(ForwardRefused::RequesterMayNotUseTheSwarm(
            requester.clone(),
        ))
    }
}

/// The hold's half of [`admits_a_new_request`]: no request starts here while
/// this node holds back new work for other computers.
fn refuse_for_the_hold(hold: Option<PeerWorkHold>) -> Result<(), ForwardRefused> {
    match hold {
        Some(PeerWorkHold::Metered) => Err(ForwardRefused::ConnectionMetered),
        Some(PeerWorkHold::Heat { .. }) => Err(ForwardRefused::Cooling),
        Some(PeerWorkHold::Updating) => Err(ForwardRefused::Updating),
        None => Ok(()),
    }
}

/// May one chunk of a STREAM of forwards (`LayerForward::stream_seq`) run
/// here? Asked before its stream's slot is taken ([`StreamWorkSlot`]).
///
/// A piece of a prompt pass (`sequence_num == 0` — #171 sends a long prompt
/// in pieces, each a chunk of one stream) starts a request exactly as a whole
/// prompt pass does, so it answers the same two rules: this node's hold
/// (`hold`, from `SharedState::peer_work_hold_now`) and whether its requester
/// may use the swarm (`requester`, asked only for such a piece). Until
/// 2026-11-11 a stream asked neither: a prompt long enough to go in pieces
/// was served on a metered connection, on a computer cooling down, and for a
/// computer sharing nothing. Every piece is judged, as every whole prompt
/// pass is — a stream with nothing in flight here cannot tell its first piece
/// from a later one, and a request that has written nothing yet is still new.
/// The slot reserve is not applied: a stream's pieces share one slot, and
/// refusing a later piece under load would fail a prompt pass half read.
///
/// Any chunk — a streamed check of a reply under way too — stops while a
/// heat hold stops running work (#440).
fn admit_stream_chunk(
    forward: &crate::types::LayerForward,
    hold: Option<PeerWorkHold>,
    requester: impl FnOnce() -> SwarmUse,
) -> Result<(), ForwardRefused> {
    if hold.is_some_and(PeerWorkHold::stops_running_work) {
        return Err(ForwardRefused::CoolingStopsRunning);
    }
    if forward.sequence_num == 0 {
        may_use_the_swarm(&requester())?;
        if forward.tp_meta.is_none() {
            refuse_for_the_hold(hold)?;
        }
    }
    Ok(())
}

use crate::daemon::host_heat::PeerWorkHold;
use crate::daemon::state::swarm_use::SwarmUse;

/// Per-peer counts of work in flight here, keyed by the authenticated sender.
type PeerWorkCounts = Arc<dashmap::DashMap<crate::types::NodeId, std::sync::atomic::AtomicUsize>>;

/// One piece of work a peer has running on this node — a tensor forward, a
/// whole-model generation or an image encode — counted against
/// [`max_forwards_per_peer`]. Every kind of peer work takes one, so a single
/// peer cannot hold the whole node-wide semaphore through whichever kind was
/// left uncounted (until 2026-09-26 only `LayerForward` was, and one peer could
/// take every permit with whole-model requests, each held for a full reply).
///
/// Given back by `Drop`, so an abort or a panic returns it as a normal finish does.
struct PeerWorkSlot {
    counts: PeerWorkCounts,
    peer: crate::types::NodeId,
}

impl PeerWorkSlot {
    /// A slot for `peer`, or `None` when it already holds `limit`.
    ///
    /// Add, then check, then undo on overshoot: load-then-check-then-add would
    /// let two dispatch iterations both pass at `limit - 1` and admit one more
    /// than the limit.
    fn try_take(
        counts: &PeerWorkCounts,
        peer: &crate::types::NodeId,
        limit: usize,
    ) -> Option<Self> {
        use std::sync::atomic::Ordering;
        let count = counts
            .entry(peer.clone())
            .or_insert_with(|| std::sync::atomic::AtomicUsize::new(0));
        if count.fetch_add(1, Ordering::Relaxed) >= limit {
            count.fetch_sub(1, Ordering::Relaxed);
            return None;
        }
        drop(count);
        Some(Self {
            counts: counts.clone(),
            peer: peer.clone(),
        })
    }
}

impl Drop for PeerWorkSlot {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering;
        if let Some(c) = self.counts.get(&self.peer) {
            c.fetch_sub(1, Ordering::Relaxed);
        }
        // Remove the entry only while it still reads zero, decided under the
        // map's write lock: a slot taken between the decrement and here keeps
        // it. An unconditional remove would drop that slot's count.
        self.counts
            .remove_if(&self.peer, |_, c| c.load(Ordering::Relaxed) == 0);
    }
}

/// A streamed verify's chunks here, by (sender, request, layer range,
/// attempt) — the sender first, so no peer can ride another's stream.
type StreamWorkKey = (crate::types::NodeId, uuid::Uuid, (u32, u32), u32);

/// One stream's chunks in flight here, and the ONE per-peer slot and ONE
/// node-wide permit they share.
struct StreamHold {
    in_flight: std::sync::atomic::AtomicUsize,
    _peer_slot: PeerWorkSlot,
    _permit: tokio::sync::OwnedSemaphorePermit,
}

/// Why the dispatcher turned a peer's work away — each cap logs its own line.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ForwardRefused {
    /// A new request while this node holds back on a metered connection (#277).
    ConnectionMetered,
    /// A new request while this computer cools down, or its graphics driver
    /// is not answering (#440).
    Cooling,
    /// A step of a request already running here, once this computer has
    /// stayed hot long enough — or its driver stopped answering — that the
    /// work it runs for others stops too (#440).
    CoolingStopsRunning,
    /// A new request while an update drains this node before it restarts
    /// (#444).
    Updating,
    /// A new request from a computer that may not use the swarm: too few parts
    /// shared, or too far behind (`swarm_use`).
    RequesterMayNotUseTheSwarm(SwarmUse),
    /// The sender already holds `max_forwards_per_peer` pieces of work here.
    PeerLimit,
    /// A request not yet started would take the slots kept for running ones.
    KeptForRunning,
    /// Every node-wide slot is taken.
    NodeFull,
    /// The stream already holds its window of chunks here.
    StreamWindow,
}

impl ForwardRefused {
    /// What the peer is told.
    fn refusal(&self) -> String {
        match self {
            Self::ConnectionMetered => metered_refusal(),
            Self::Cooling => heat_refusal(),
            Self::CoolingStopsRunning => heat_stop_refusal(),
            Self::Updating => update_refusal(),
            Self::RequesterMayNotUseTheSwarm(why) => why.peer_refusal(),
            _ => peer_work_refusal(),
        }
    }

    /// Logs the refusal of a peer's `kind` of work ("LayerForward",
    /// "RemoteGenerateRequest", "VisionEncodeRequest").
    fn log_for(&self, kind: &str, sender: &crate::types::NodeId, per_peer_limit: usize) {
        if let Self::RequesterMayNotUseTheSwarm(why) = self {
            // INFO, not WARN: a policy doing its job, at most once per request.
            tracing::info!(
                sender = %sender,
                kind,
                why = why.key(),
                detail = ?why,
                "DIAG: a peer's request refused — it may not use the swarm (too few parts shared, too far behind, or not heard from)"
            );
            return;
        }
        if kind == "LayerForward" {
            return self.log(sender, per_peer_limit);
        }
        if *self == Self::ConnectionMetered {
            tracing::info!(
                sender = %sender,
                kind,
                "request refused — this connection is metered, so no new work is taken for other machines"
            );
        } else if matches!(self, Self::Cooling | Self::CoolingStopsRunning) {
            tracing::info!(
                sender = %sender,
                kind,
                "request refused — this computer is cooling down, so no new work is taken for other machines"
            );
        } else if *self == Self::Updating {
            tracing::info!(
                sender = %sender,
                kind,
                "request refused — this computer is about to restart into an update, so no new work is taken for other machines"
            );
        } else {
            tracing::warn!(
                sender = %sender,
                kind,
                "request rejected — the rest is kept for requests already running here"
            );
        }
    }

    fn log(&self, sender: &crate::types::NodeId, per_peer_limit: usize) {
        match self {
            Self::ConnectionMetered => tracing::info!(
                sender = %sender,
                "LayerForward refused — this connection is metered, so no new work is taken for other machines"
            ),
            Self::Cooling => tracing::info!(
                sender = %sender,
                "LayerForward refused — this computer is cooling down, so no new work is taken for other machines"
            ),
            // At debug: a stopped split sends its next step or two before its
            // coordinator moves it; the stop itself is said once, at WARN, by
            // the heat guard (`refresh_host_heat`).
            Self::CoolingStopsRunning => tracing::debug!(
                sender = %sender,
                "LayerForward refused — this computer is cooling down, so the work it was running for other machines has stopped"
            ),
            Self::Updating => tracing::info!(
                sender = %sender,
                "LayerForward refused — this computer is about to restart into an update, so no new work is taken for other machines"
            ),
            Self::RequesterMayNotUseTheSwarm(_) => {
                self.log_for("LayerForward", sender, per_peer_limit)
            }
            Self::PeerLimit => tracing::warn!(
                sender = %sender,
                max = per_peer_limit,
                "LayerForward rejected — per-peer limit reached"
            ),
            Self::KeptForRunning => tracing::warn!(
                sender = %sender,
                "LayerForward rejected — the rest is kept for requests already running here"
            ),
            Self::NodeFull => {
                tracing::warn!(sender = %sender, "LayerForward rejected — forward semaphore full")
            }
            Self::StreamWindow => tracing::warn!(
                sender = %sender,
                max = crate::daemon::state::forward_streams::MAX_STREAM_CHUNKS_HERE,
                "LayerForward rejected — its stream already has as many checks here as a stream may"
            ),
        }
    }
}

/// Admit a forward that is not part of a stream: its own per-peer slot
/// (`slot`, already taken or refused), the rules for a request that has not
/// started ([`admits_a_new_request`]), and its own node-wide permit — in that
/// order, each refusal giving back what was taken.
fn admit_own_forward(
    forward: &crate::types::LayerForward,
    slot: Option<PeerWorkSlot>,
    semaphore: &Arc<tokio::sync::Semaphore>,
    forward_limit: usize,
    hold: Option<PeerWorkHold>,
    // Asked only for a forward that starts a request: a decode step does not
    // pay for the verdict on every token.
    requester: impl FnOnce() -> SwarmUse,
) -> Result<(PeerWork, Option<tokio::sync::OwnedSemaphorePermit>), ForwardRefused> {
    let slot = slot.ok_or(ForwardRefused::PeerLimit)?;
    // A tensor-parallel prompt pass keeps `sequence_num == 0` for EVERY layer,
    // and its coordinator waits on the AllReduce, not on a LayerResult — a
    // refusal here would be unread and cost a 10 s AllReduce timeout per layer.
    // It is one request's layers, not new ones: never held back by the slot
    // rules. Its requester is still judged: a computer that may not use the
    // swarm pays that timeout, nobody else does.
    if forward.sequence_num == 0 {
        let requester = requester();
        if forward.tp_meta.is_none() {
            admits_a_new_request(
                semaphore.available_permits(),
                forward_limit,
                hold,
                &requester,
            )?;
        } else {
            may_use_the_swarm(&requester)?;
        }
    }
    // A step of a request already running here — and a tensor-parallel
    // layer's, whose coordinator then waits out one AllReduce (10 s) — stops
    // while a heat hold stops running work (#440): the coordinator reads the
    // refusal as "cannot serve", fails the segment over or continues the
    // reply elsewhere, and charges nobody.
    if hold.is_some_and(PeerWorkHold::stops_running_work) {
        return Err(ForwardRefused::CoolingStopsRunning);
    }
    let permit = semaphore
        .clone()
        .try_acquire_owned()
        .map_err(|_| ForwardRefused::NodeFull)?;
    Ok((PeerWork::Own { _slot: slot }, Some(permit)))
}

type StreamWork = Arc<dashmap::DashMap<StreamWorkKey, StreamHold>>;

/// One chunk of a streamed verify (`LayerForward::stream_seq`), counted as part
/// of its stream: the stream's first chunk in flight takes a per-peer slot and
/// a node-wide permit, the chunks that arrive while it is out share them, and
/// the last one out gives them back.
///
/// A stream runs here one chunk at a time, in its order
/// (`daemon::state::forward_streams`), so its compute is one forward's however
/// many chunks are queued — and with each counted as its own work, a stream
/// with a few chunks a restart had superseded still queued was refused its
/// next live one at the per-peer cap of 4 (the .215 release gate, 2026-10-01);
/// two such streams would have filled a small node's 8 permits the same way.
/// HTTP/2 counts the same way: `SETTINGS_MAX_CONCURRENT_STREAMS` limits
/// streams, and a stream's frames are bounded by that stream's own window
/// (RFC 9113 §5.1.2, §6.9). The window here is
/// `forward_streams::MAX_STREAM_CHUNKS_HERE`; past it a chunk is refused, so a
/// sender cannot queue without bound behind one permit.
struct StreamWorkSlot {
    streams: StreamWork,
    key: StreamWorkKey,
}

impl StreamWorkSlot {
    /// A place for chunk `seq` of `peer`'s stream. Refused when the stream
    /// already holds its window here, or when it has nothing out yet and
    /// `peer` already holds `per_peer_limit` slots or `permit` finds no
    /// node-wide one.
    ///
    /// Decided under the stream's map entry: a last chunk giving the hold back
    /// at the same moment either sees this one's count and keeps the entry, or
    /// removes it first and this one takes a hold of its own.
    fn try_take(
        streams: &StreamWork,
        counts: &PeerWorkCounts,
        peer: &crate::types::NodeId,
        stream: (uuid::Uuid, (u32, u32), u32),
        per_peer_limit: usize,
        permit: impl FnOnce() -> Option<tokio::sync::OwnedSemaphorePermit>,
    ) -> Result<Self, ForwardRefused> {
        use crate::daemon::state::forward_streams::MAX_STREAM_CHUNKS_HERE;
        use std::sync::atomic::Ordering;
        let (request_id, layer_range, seq) = stream;
        let key = (
            peer.clone(),
            request_id,
            layer_range,
            crate::types::inference::stream_seq::attempt(seq),
        );
        match streams.entry(key.clone()) {
            dashmap::mapref::entry::Entry::Occupied(held) => {
                if held.get().in_flight.fetch_add(1, Ordering::Relaxed) >= MAX_STREAM_CHUNKS_HERE {
                    held.get().in_flight.fetch_sub(1, Ordering::Relaxed);
                    return Err(ForwardRefused::StreamWindow);
                }
            }
            dashmap::mapref::entry::Entry::Vacant(free) => {
                let slot = PeerWorkSlot::try_take(counts, peer, per_peer_limit)
                    .ok_or(ForwardRefused::PeerLimit)?;
                let permit = permit().ok_or(ForwardRefused::NodeFull)?;
                free.insert(StreamHold {
                    in_flight: std::sync::atomic::AtomicUsize::new(1),
                    _peer_slot: slot,
                    _permit: permit,
                });
            }
        }
        Ok(Self {
            streams: streams.clone(),
            key,
        })
    }
}

impl Drop for StreamWorkSlot {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering;
        if let Some(held) = self.streams.get(&self.key) {
            held.in_flight.fetch_sub(1, Ordering::Relaxed);
        }
        // The same rule as `PeerWorkSlot`: removed only while it still reads
        // zero, under the map's write lock. Removing it drops the stream's
        // per-peer slot.
        self.streams
            .remove_if(&self.key, |_, h| h.in_flight.load(Ordering::Relaxed) == 0);
    }
}

/// What one inbound forward counts against its sender: a slot of its own, or
/// its share of its stream's (`StreamWorkSlot`). Held only to be dropped.
enum PeerWork {
    Own { _slot: PeerWorkSlot },
    Stream { _share: StreamWorkSlot },
}

/// What a peer is told when this node is already doing as much work for other
/// machines as its owner allows.
///
/// **Said, never dropped.** The network layer acknowledges a `LayerForward` the
/// moment it arrives (`SwarmResponse::Ack`), so a forward refused here and not
/// answered left the coordinator sitting out its whole segment deadline — and a
/// whole-model request its first-token wait — for a decision made in
/// microseconds. Google's SRE book gives the same rule for an overloaded
/// backend: reject cheaply and explicitly, so the request is retried on another
/// one ("Handling Overload"). Its "overloaded; don't retry" variant is not
/// needed here: the coordinator re-plans once, with this node barred.
///
/// Worded through `ServiceUnavailable`'s Display on purpose: the coordinator
/// reads that prefix as "this peer cannot serve"
/// (`router::message_means_peer_cannot_serve`) — bar it from the request's
/// retry, re-plan elsewhere — and NOT as a missing shard, so the peer's holder
/// claims stay.
pub(super) fn peer_work_refusal() -> String {
    crate::error::SwarmError::ServiceUnavailable(
        "this machine is already doing as much work for other machines as its owner \
         allows — try another"
            .into(),
    )
    .to_string()
}

/// What a peer is told when this node takes no new work because its
/// connection is metered (#277). `ServiceUnavailable`'s shape for the reason
/// [`peer_work_refusal`] gives: the coordinator bars this node from the
/// request's retry and re-plans elsewhere, without a penalty and without
/// retracting what this node holds.
fn metered_refusal() -> String {
    crate::error::SwarmError::ServiceUnavailable(
        "this machine's internet connection is metered, so it is not taking new work \
         for other machines — try another"
            .into(),
    )
    .to_string()
}

/// What a peer is told when this node takes no new work because its computer
/// is too hot, or its graphics driver is not answering (#440). The metered
/// answer's shape, for its reason: bar this node from the request's retry,
/// re-plan elsewhere, no penalty, nothing retracted.
fn heat_refusal() -> String {
    crate::error::SwarmError::ServiceUnavailable(
        "this machine is cooling down, so it is not taking new work for other \
         machines — try another"
            .into(),
    )
    .to_string()
}

/// What a peer is told when work it ALREADY had running here stops because
/// this computer stayed hot, or its graphics driver stopped answering (#440):
/// a split's next step, or a whole reply ended part-way
/// (`remote_generate::ended_reply_words`). The cooling answer's shape: the
/// coordinator reads "cannot serve" — fails the segment over, or continues
/// the reply from what it received (`router::continuation_after`) — with no
/// penalty and nothing retracted.
pub(super) fn heat_stop_refusal() -> String {
    crate::error::SwarmError::ServiceUnavailable(
        "this machine is cooling down, so it has stopped the work it was running \
         for other machines — continue on another"
            .into(),
    )
    .to_string()
}

/// What a peer is told when an update drains this node before it restarts
/// (#444). The metered answer's shape, for its reason: bar this node from the
/// request's retry, re-plan elsewhere, no penalty, nothing retracted.
fn update_refusal() -> String {
    crate::error::SwarmError::ServiceUnavailable(
        "this machine is about to restart into an update, so it is not taking new \
         work for other machines — try another"
            .into(),
    )
    .to_string()
}

/// What a peer is told when this node holds back new work for other computers,
/// for `hold`'s reason — the one wording for the dispatcher and prompt admission.
fn hold_refusal(hold: PeerWorkHold) -> String {
    match hold {
        PeerWorkHold::Metered => metered_refusal(),
        PeerWorkHold::Heat { .. } => heat_refusal(),
        PeerWorkHold::Updating => update_refusal(),
    }
}

/// What one inbound `LayerForward` has taken and must give back: its slot in
/// the per-peer concurrency count, and its entry in the abort registry.
///
/// Released by `Drop`, and that is the whole point. Both used to be plain
/// statements after `handle_layer_forward(..).await` inside the spawned task,
/// so both were skipped whenever that task did not return normally — and it has
/// two ordinary ways not to: `SwarmMessage::CancelInference` calls
/// `abort_handle().abort()` on it (the standard "the coordinator gave up"
/// signal, sent on every failover, standby takeover and timeout), and
/// `handle_layer_forward` processes untrusted network input, so it can panic.
///
/// A skipped decrement is permanent. The periodic sweep is
/// `peer_forward_counts.retain(|_, v| v.load(..) > 0)` — it removes entries
/// that have reached ZERO and cannot repair one stuck above it — and
/// `max_forwards_per_peer` floors at 4. So four aborted forwards from one peer
/// wedge that peer's `NodeId`, which is cryptographically stable, for the rest
/// of the daemon's uptime: every later forward from it is refused with
/// "per-peer limit reached" while nothing at all is in flight. Reconnecting
/// does not clear it; only a restart does.
struct InboundForwardSlot {
    /// Given back when this struct's fields drop, after `Drop::drop` below.
    _peer_work: PeerWork,
    state: Arc<crate::daemon::SharedState>,
    request_id: uuid::Uuid,
    finished: Arc<std::sync::atomic::AtomicBool>,
}

impl Drop for InboundForwardSlot {
    fn drop(&mut self) {
        self.state
            .clear_inbound_forward_abort(&self.request_id, &self.finished);
    }
}

const MAX_NICKNAME_REGISTRY: usize = 10_000;
/// Interval for sweeping stale zero-count entries from peer_forward_counts.
const FORWARD_COUNTS_CLEANUP_SECS: u64 = 60;
/// Zstd compression level for tensor wire payloads.
pub(super) const ZSTD_COMPRESS_LEVEL: i32 = 3;
/// Maximum age (ms) for regional gossip messages before they're considered stale.
const GOSSIP_STALENESS_MS: u64 = 15 * 60 * 1000;
/// Clock-skew tolerance for gossip timestamp checks. Per gotcha #44, the
/// future-side check MUST be one-sided — `now_ms.saturating_sub(ts) > MAX`
/// silently accepts future-dated messages because saturating_sub returns 0
/// when ts > now. Future-dated messages then ride the entire 15-minute
/// staleness window AND beat any honest contemporaneous update on the
/// "most recent wins" comparison.
const GOSSIP_SKEW_MS: u64 = 30_000;
/// Maximum AllReduce partials in flight before dropping new TpAllReduceRequests (DoS guard).
const MAX_PENDING_TP_PARTIALS: usize = 512;
/// R130: Cap entries per WishlistAnnouncement. Caps the wire size AND the
/// per-publisher slice of `state.models.foreign_wishlist`. 64 keeps the
/// headline (a swarm normally has dozens of models, not hundreds). The one
/// sender (`HealthMonitor`'s wishlist round) takes its top entries by it.
pub(crate) const MAX_WISHLIST_ANNOUNCE_ENTRIES: usize = 64;
/// R134: Cap entries per PoolModelAvailability gossip. Senders rank by
/// recent local-host activity; receivers reject announcements over this
/// cap. 128 is comfortable headroom over typical pool catalog sizes.
pub(crate) const MAX_POOL_MODEL_ANNOUNCE_ENTRIES: usize = 128;
/// R134: maximum cached `foreign_pool_catalog` entries across all pools.
/// On insertion, evicts the oldest entry by `received_at_ms` to stay
/// under the cap. Keeps memory bounded even under a hostile-publisher
/// flood.
pub const MAX_FOREIGN_POOL_CATALOG_ENTRIES: usize = 5_000;
/// R134: drop foreign_pool_catalog entries older than this. Two hours
/// matches `FOREIGN_WISHLIST_MAX_AGE_MS` — both signals expire on the
/// same cadence so a pool that goes dark stops appearing in discovery.
pub const FOREIGN_POOL_CATALOG_MAX_AGE_MS: u64 = 2 * 60 * 60 * 1000;
/// SEC: Cap shards per ShardAnnounce to prevent shard_holders memory exhaustion.
/// The same bound every sender keeps (`ShardAnnounce::into_pieces`): one figure,
/// on both sides of the wire.
use swarmllm_types::MAX_SHARDS_PER_ANNOUNCE;
/// SEC: Cap blocks per PrefixCacheAnnounce. A 7B model at 64-token blocks
/// tops out at ~120 blocks per 8K prompt; 1024 leaves headroom for larger
/// contexts without unbounded growth. A longer announce is refused WHOLE, so
/// the one sender holds to it ([`blocks_for_the_announce`]).
pub(crate) const MAX_BLOCKS_PER_ANNOUNCE: usize = 1024;

/// The saved-prompt blocks an announce carries, held to
/// [`MAX_BLOCKS_PER_ANNOUNCE`]. Nothing cut it before (2026-11-17): the
/// announce is every saved prompt's blocks for the model (up to 16 prompts),
/// so one 70k-token agent prompt at 64-token blocks — or sixteen of 4k — and
/// every peer refused each announce whole, keeping the last set it took.
/// Blocks are a chained prefix (`PrefixBlockEntry`) matched longest-first,
/// so the SHALLOWEST are kept: every saved prompt's opening stays findable,
/// and a cut only shortens how far a match reaches. Within the bound the list
/// is returned as it is.
pub(crate) fn blocks_for_the_announce(
    mut blocks: Vec<crate::types::PrefixBlockEntry>,
) -> Vec<crate::types::PrefixBlockEntry> {
    if blocks.len() <= MAX_BLOCKS_PER_ANNOUNCE {
        return blocks;
    }
    blocks.sort_by(|a, b| {
        a.token_count
            .cmp(&b.token_count)
            .then_with(|| a.block_hash.cmp(&b.block_hash))
    });
    blocks.truncate(MAX_BLOCKS_PER_ANNOUNCE);
    blocks
}
/// Take a peer's nickname record if it may be taken, and say whether it was:
/// sent by the computer it names (`authenticated_sender`), passing its own
/// [`NicknameRecordExt::verify`] — the ONE check of its stamp (at most 24 h old,
/// at most 5 min ahead, one-sided per gotcha #44) and of its signature — with
/// room in the registry, and newer than the record held for that computer.
///
/// #416: this arm used to check the stamp a second time in front of `verify`,
/// at 30 s ahead, so a computer whose clock ran half a minute fast — an ordinary
/// home computer between its weekly time syncs — had its name shown to nobody.
/// A record stamped ahead outlasts only its OWN computer's later records: the
/// newest wins per computer, and a name two computers share is told apart by
/// `identity::nickname::display_name`'s suffix, so 5 min ahead squats nothing.
fn take_nickname_gossip(
    shared_state: &Arc<SharedState>,
    authenticated_sender: Option<&crate::types::NodeId>,
    record: &crate::types::NicknameRecord,
) -> bool {
    // SEC: Verify gossip sender matches the record's node_id.
    // Prevents peers from injecting nicknames for other nodes.
    match authenticated_sender {
        Some(sender) if sender != &record.node_id => {
            tracing::warn!(
                sender = %sender,
                claimed = %record.node_id,
                "Nickname gossip rejected: sender mismatch"
            );
            return false;
        }
        Some(_) => {}
        None => {
            tracing::debug!("Dropping unauthenticated NicknameGossip");
            return false;
        }
    }
    if let Err(e) = record.verify() {
        if matches!(e, crate::error::SwarmError::InvalidSignature) {
            tracing::warn!(
                node_id = %record.node_id,
                "Rejecting nickname gossip with invalid signature"
            );
        } else {
            tracing::debug!(
                node_id = %record.node_id,
                stamp = %record.timestamp,
                error = %e,
                "Rejecting nickname gossip"
            );
        }
        return false;
    }
    // SEC: Only accept nicknames from peers we've seen to prevent
    // Sybil memory exhaustion via pre-generated Ed25519 keypairs.
    // Hard cap as secondary defense.
    if !shared_state.peer_registry.contains_key(&record.node_id)
        && !shared_state.nickname_registry.contains_key(&record.node_id)
        && shared_state.nickname_registry.len() >= MAX_NICKNAME_REGISTRY
    {
        tracing::debug!(
            node_id = %record.node_id,
            "Rejecting nickname from unknown peer (registry cap)"
        );
        return false;
    }
    // Timestamp-wins: only update if newer
    let should_insert = match shared_state.nickname_registry.get(&record.node_id) {
        Some(existing) => record.timestamp > existing.timestamp,
        None => true,
    };
    if !should_insert {
        return false;
    }
    tracing::info!(
        node_id = %record.node_id,
        nickname = %record.nickname,
        "Accepted nickname from peer"
    );
    shared_state
        .nickname_registry
        .insert(record.node_id.clone(), record.clone());
    // Persist OFF the loop (#90), the registry's current record — the insert
    // above is what readers consult.
    crate::identity::nickname::persist_off_the_loop(shared_state, record.node_id.clone());
    true
}

/// Generic one-sided staleness check (gotcha #44). Returns `true` when
/// the timestamp is within `[now - max_age, now + skew]`; `false` (with a
/// log tagged by `kind`) when future-dated past `skew` or older than
/// `max_age`. Time units must be consistent across `ts`/`now`/`max_age`
/// /`skew` — typically all-ms or all-secs. Pre-existing call sites with
/// `.abs()` symmetric windows silently double the effective replay
/// window (see gotcha #44 / #32) — never re-introduce that pattern.
pub(crate) fn timestamp_fresh_one_sided(
    ts: u64,
    now: u64,
    max_age: u64,
    skew: u64,
    kind: &'static str,
) -> bool {
    if ts > now.saturating_add(skew) {
        tracing::warn!(kind, ts, now, "Dropping future-dated gossip");
        return false;
    }
    let age = now.saturating_sub(ts);
    if age > max_age {
        tracing::debug!(kind, age, "Dropping stale gossip");
        return false;
    }
    true
}

/// One-sided staleness check for regional gossip messages (gotcha #44),
/// in milliseconds with the dispatch defaults (15 min staleness, 30s
/// skew). Centralised here so every gossip handler enforces the
/// invariant identically.
fn gossip_timestamp_fresh(ts_ms: u64, now_ms: u64, kind: &'static str) -> bool {
    timestamp_fresh_one_sided(ts_ms, now_ms, GOSSIP_STALENESS_MS, GOSSIP_SKEW_MS, kind)
}

/// Does this progress message say the peer HOLDS the shard, or only that its
/// bytes arrived?
///
/// The two are not the same and conflating them advertises shards nobody has.
/// `acquisition::maybe_broadcast_shard_progress` deliberately broadcasts at
/// `pct == 100` regardless of its own threshold, and it sends
/// `DownloadState::Downloading` when it does — the bytes are transferred, the
/// BLAKE3 check has not run yet. Only `auto_manage::download`'s post-verify
/// broadcast carries `Complete`. So a download whose hash check FAILS emits the
/// 100% message and never the `Complete` one, and a receiver reading
/// `pct >= 100` as completion records a holder for a shard the peer just threw
/// away. Its own next `ShardAnnounce` retracts the claim, the retry re-sends
/// 100%, and the claim is reinstated — the retraction/reinstatement loop
/// measured at 3039 events over 9 days, which feeds the scheduler peers that go
/// silent when asked for that shard.
///
/// BitTorrent draws the same line and for the same reason: BEP 3's `have`
/// announces "a piece that has just been successfully downloaded **and
/// verified**", never one that merely finished transferring. This repo has
/// written the rule down twice already — gotcha #78 (compute BLAKE3 *before*
/// registering as holder) and gotcha #184 ("when a validity check exists in
/// several places, find the one that writes the claim others read").
///
/// `Verifying` and `Failed` exist in the enum but are never broadcast, so
/// `Complete` is the only wire value that asserts holding.
fn progress_claims_the_peer_holds_it(progress: &crate::types::ShardDownloadProgress) -> bool {
    progress.state == crate::types::DownloadState::Complete
}

/// Pipeline sealing: encrypt the token IDs in a LayerResult for the requester's X25519 key.
/// If `requester_node_id` is present, seals `token_ids` into `sealed_token_ids` and clears
/// the plaintext `token_ids`. Falls back silently on crypto errors (result sent unsealed).
pub(super) fn seal_layer_result(
    result: &mut crate::types::LayerResult,
    requester_node_id: Option<&[u8; 32]>,
) {
    let requester_bytes = match requester_node_id {
        Some(b) => b,
        None => return,
    };
    if result.token_ids.is_empty() {
        return; // Only seal final-segment results that have token IDs
    }
    let requester_x25519 = match crate::crypto::session::ed25519_pubkey_to_x25519(requester_bytes) {
        Some(pk) => pk,
        None => {
            tracing::warn!(request_id = %result.request_id, "Pipeline seal: invalid requester pubkey");
            return;
        }
    };
    // Serialize token IDs to JSON bytes, then seal
    let token_json = serde_json::to_vec(&result.token_ids).unwrap_or_default();
    match crate::crypto::pipeline_seal::seal_prompt(
        result.request_id,
        &token_json,
        &requester_x25519,
    ) {
        Ok(sealed) => {
            match serde_json::to_vec(&sealed) {
                Ok(sealed_bytes) => {
                    tracing::debug!(
                        request_id = %result.request_id,
                        num_tokens = result.token_ids.len(),
                        "Pipeline seal: sealed token IDs for requester"
                    );
                    result.sealed_token_ids = Some(sealed_bytes);
                    result.token_ids.clear(); // Don't send plaintext
                }
                Err(e) => {
                    tracing::warn!(
                        request_id = %result.request_id,
                        error = %e,
                        "Pipeline seal: failed to serialize SealedPrompt — clearing plaintext"
                    );
                    // SEC: Never send plaintext tokens when sealing was intended
                    result.token_ids.clear();
                }
            }
        }
        Err(e) => {
            tracing::warn!(
                request_id = %result.request_id,
                error = %e,
                "Pipeline seal: encryption failed — clearing plaintext"
            );
            // SEC: Never send plaintext tokens when sealing was intended
            result.token_ids.clear();
        }
    }
}

/// Estimate VRAM usage (in MiB) from shard files on disk (no model
/// loading). Sums every `shard_*.bin` byte length in `model_dir` and
/// scales by the requested layer-range fraction; if `total_layers == 0`
/// the full sum is returned unscaled.
pub fn estimate_vram_from_shard_dir(
    model_dir: &std::path::Path,
    layer_start: usize,
    layer_end: usize,
    total_layers: usize,
) -> u64 {
    let total_bytes: u64 = std::fs::read_dir(model_dir)
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let name = entry.file_name();
            let name = name.to_str()?;
            if !name.starts_with("shard_") || !name.ends_with(".bin") {
                return None;
            }
            match entry.metadata() {
                Ok(m) => Some(m.len()),
                // Pruned between the listing and the stat — genuinely absent.
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                Err(e) => {
                    // Contributing nothing UNDERSTATES the model, and this
                    // figure describes memory. It cannot answer "unknown"
                    // without changing its type, so at least say so rather
                    // than returning a quietly wrong number.
                    tracing::warn!(
                        path = %entry.path().display(),
                        error = %e,
                        "Cannot read a shard's size — this model's memory estimate is \
                         lower than the truth"
                    );
                    None
                }
            }
        })
        .sum();
    if total_layers == 0 {
        return total_bytes / (1024 * 1024);
    }
    let layer_fraction = (layer_end - layer_start) as f64 / total_layers as f64;
    ((total_bytes as f64 * layer_fraction) / (1024.0 * 1024.0)) as u64
}

/// Dispatch inbound network messages to the appropriate subsystem.
///
/// Inference-related messages (InferenceRequest, LayerForward, LayerResult,
/// InferenceError, PipelineAssignment) are routed to the InferenceRouter.
/// CreditGossip messages are used to update the peer balance distribution.
/// Other messages (health, discovery) are handled by their respective
/// subsystems directly via SharedState or are already handled by NetworkManager.
/// Validate and record an inbound credit transaction, OFF the dispatch loop.
///
/// Everything here was inline in the `CreditTransaction` arm, and two steps of
/// it block: the replay-check `get_json` and the recording `put_json`. redb
/// permits one write transaction at a time, and a *blocking* call does not even
/// yield to the runtime — so the single consumer of `network_out` waited here
/// for whatever else held the write lock, with every inbound `LayerForward`,
/// `LayerResult` and `StreamingToken` queued behind it. Gotcha #74 states the
/// contract ("blocking it kills the node's responsiveness") and
/// `docs/FUTURE_WORK.md` #90 is what it looks like when it happens.
///
/// **The caller must serialise these.** The replay check and the write that
/// satisfies it are not atomic, so two concurrent copies of one transaction
/// can both pass `get_json` before either calls `put_json` — and the balance is
/// then applied twice. That is gotcha #76's silent double-credit arriving by a
/// new route. One permit keeps the exact serial behaviour the inline code had.
///
/// Signature and freshness checks run in here too. They gate only this
/// function's own writes, so moving them costs nothing — no state is touched
/// before they pass.
async fn record_peer_credit_transaction(
    shared_state: Arc<SharedState>,
    tx: crate::types::CreditTransaction,
) {
    // SEC-C3: Reject duplicate transactions (UUID replay check)
    if let Ok(Some(_)) = shared_state.db.get_json::<crate::types::CreditTransaction>(
        crate::credit::ledger::TREE_TRANSACTIONS,
        &tx.id.to_string(),
    ) {
        tracing::warn!(tx_id = %tx.id, "Rejecting replayed credit transaction");
        return;
    }
    // SEC: Freshness window — gotcha #32 / #44 one-sided staleness.
    // Shared invariant with the balance report (same skew + max age).
    if let Err(e) = crate::credit::ledger::check_signed_freshness(
        tx.timestamp,
        crate::credit::ledger::CLOCK_SKEW_TOLERANCE_SECS,
        crate::credit::ledger::BALANCE_REPORT_MAX_AGE_SECS,
        "credit tx",
    ) {
        tracing::warn!(tx_id = %tx.id, error = %e, "Rejecting credit tx");
        return;
    }
    // SEC: Verify dual Ed25519 signatures before accepting.
    // Without this check, any peer can forge arbitrary credit transactions.
    {
        use ed25519_dalek::VerifyingKey;
        let from_key = match VerifyingKey::from_bytes(&tx.from.0) {
            Ok(k) => k,
            Err(_) => {
                tracing::warn!(tx_id = %tx.id, "Credit tx rejected: invalid from key");
                return;
            }
        };
        let to_key = match VerifyingKey::from_bytes(&tx.to.0) {
            Ok(k) => k,
            Err(_) => {
                tracing::warn!(tx_id = %tx.id, "Credit tx rejected: invalid to key");
                return;
            }
        };
        // verify_single_signatures checks both signatures; replay already checked above
        if let Err(e) =
            crate::credit::transaction::verify_single_signatures(&tx, &from_key, &to_key)
        {
            tracing::warn!(
                tx_id = %tx.id,
                error = %e,
                "Credit tx rejected: signature verification failed"
            );
            return;
        }
    }
    // Anti-gaming validation for network transactions.
    //
    // Still `try_lock`, and now for a second reason as well as the original:
    // the periodic AG sweep in `health/monitor.rs` holds the same mutex, and
    // skipping a check on contention is acceptable because signatures and
    // replay are already verified — AG only adds rate-window and subnet
    // heuristics. Same pattern as `health/monitor.rs:128`.
    match shared_state.credits.anti_gaming.try_lock() {
        Ok(mut ag) => match ag.check_and_record_transaction(&tx.from, &tx.to, tx.amount) {
            Ok(decision) => {
                if decision == crate::credit::anti_gaming::SpotCheckDecision::RequiresVerification {
                    tracing::info!(
                        tx_id = %tx.id,
                        from = %tx.from,
                        to = %tx.to,
                        amount = tx.amount,
                        "Anti-gaming: spot check recommended for transaction"
                    );
                }
            }
            Err(violation) => {
                tracing::warn!(
                    tx_id = %tx.id,
                    violation = %violation,
                    "Anti-gaming rejected credit transaction"
                );
                return;
            }
        },
        Err(_) => {
            tracing::debug!(
                tx_id = %tx.id,
                "anti_gaming contended, skipping rate-window check"
            );
        }
    }
    // Record the transaction and apply balance change if we are the recipient
    let local_id = shared_state.identity.node_id().clone();
    if tx.to == local_id {
        if let Err(e) = crate::credit::ledger::apply_credit_direct_noted(
            &shared_state.credits.credit_balance,
            &shared_state.db,
            tx.amount,
            crate::credit::ledger::CreditDelta::Earning,
            "peer_credit_tx_in",
        )
        .await
        {
            tracing::warn!(error = %e, "Failed to apply credit transaction");
        }
        let bal = shared_state.credits.credit_balance.read().await;
        tracing::info!(
            amount = tx.amount,
            balance = bal.balance,
            "Applied incoming credit transaction"
        );
    }
    let key = tx.id.to_string();
    if let Err(e) = shared_state
        .db
        .put_json(crate::credit::ledger::TREE_TRANSACTIONS, &key, &tx)
    {
        tracing::warn!(error = %e, "Failed to store credit transaction");
    }
}

pub(crate) async fn dispatch_network_messages(
    network_out_rx: &mut mpsc::Receiver<AuthenticatedMessage>,
    router_tx: &mpsc::Sender<RouterCommand>,
    credit_peer_balances: Arc<arc_swap::ArcSwap<Vec<i64>>>,
    shared_state: &Arc<SharedState>,
    network_tx: mpsc::Sender<NetworkCommand>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let contribution = shared_state.config.node.contribution.clone();
    let forward_limit = max_concurrent_forwards(&contribution);
    let per_peer_limit = max_forwards_per_peer(&contribution);
    tracing::info!(
        ?contribution,
        forward_limit,
        per_peer_limit,
        "Peer-work concurrency set from the contribution level"
    );
    let forward_semaphore = Arc::new(tokio::sync::Semaphore::new(forward_limit));
    // Exactly ONE permit, and that is the point rather than a tuning choice:
    // `record_peer_credit_transaction` reads the replay table and later writes
    // it, non-atomically, so two concurrent copies of one transaction would
    // both pass the check and the balance would be applied twice (gotcha #76's
    // double-credit, by a new route). One permit reproduces the serial
    // behaviour the work had while it ran inline in this loop — the only thing
    // that changes is that the loop no longer waits for it.
    let credit_tx_permits = Arc::new(tokio::sync::Semaphore::new(1));
    // SEC: Per-peer concurrent forward counter to prevent single-peer semaphore exhaustion
    let peer_forward_counts: Arc<
        dashmap::DashMap<crate::types::NodeId, std::sync::atomic::AtomicUsize>,
    > = Arc::new(dashmap::DashMap::new());
    // The hand-offs running here, so the same message arriving again — a
    // relay that let its hop go after the target took it — is not run twice.
    let hand_offs_running: hand_offs_running::HandOffsRunning = Arc::new(dashmap::DashMap::new());
    // A streamed verify's chunks, counted against their sender as ONE piece of
    // work (`StreamWorkSlot`). Entries leave with their stream's last chunk.
    let stream_work: StreamWork = Arc::new(dashmap::DashMap::new());
    let mut cleanup_interval =
        tokio::time::interval(std::time::Duration::from_secs(FORWARD_COUNTS_CLEANUP_SECS));
    cleanup_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    // Capabilities gossiped by computers with no entry here yet (#405).
    let mut heard_before_known = crate::daemon::state::swarm_use::HeardBeforeKnown::default();
    loop {
        tokio::select! {
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    _ = cleanup_interval.tick() => {
                        // Sweep stale zero-count entries from transient peers
                        peer_forward_counts.retain(|_, v| v.load(std::sync::atomic::Ordering::Relaxed) > 0);
                    }
                    authed_msg = network_out_rx.recv() => {
                        match authed_msg {
                            Some(AuthenticatedMessage { sender: authenticated_sender, message: msg, transport }) => {
                                // Liveness marker, written BEFORE the match and
                                // so on every path through it, including the
                                // `continue`s. `HealthMonitor` — a different
                                // task, on its own timer — is what notices when
                                // this stops moving. It cannot be a heartbeat
                                // emitted from inside this loop: a loop parked
                                // in one of the arms below never gets back here
                                // to emit one, which is exactly the 45 minutes
                                // in `docs/FUTURE_WORK.md` #90.
                                shared_state.metrics.note_dispatch(msg.kind_name());
                                if let Some(sender) = authenticated_sender.as_ref() {
                                    install_capability_heard_before_known(
                                        shared_state,
                                        &mut heard_before_known,
                                        sender,
                                    );
                                }
                                match msg {
                                    // LayerResult: route to pending pipeline executor via oneshot channel
                                    SwarmMessage::LayerResult(ref result) => {
                                        let sender = match authenticated_sender {
                                            Some(ref s) => s,
                                            None => {
                                                tracing::warn!(msg_type = "LayerResult", "message from unauthenticated peer — dropping");
                                                continue;
                                            }
                                        };
                                        if !shared_state.peer_registry.contains_key(sender) {
                                            tracing::warn!(sender = %sender, "LayerResult from unknown peer — dropping");
                                            continue;
                                        }
                                        tracing::info!(
                                            request_id = %result.request_id,
                                            tokens = result.token_ids.len(),
                                            activations_bytes = result.activations.len(),
                                            finish = ?result.finish_reason,
                                            pending_count = shared_state.pending_layer_results.len(),
                                            "DIAG: dispatcher received LayerResult"
                                        );
                                        // Resolve via the choke point so a result
                                        // is only accepted from the node this
                                        // request is actually waiting on — a
                                        // failed-over request still has the
                                        // abandoned forward outstanding.
                                        if shared_state.resolve_pending_layer_result(
                                            Some(sender),
                                            result.clone(),
                                        ) {
                                            tracing::info!(
                                                request_id = %result.request_id,
                                                tokens = result.token_ids.len(),
                                                activations_bytes = result.activations.len(),
                                                finish = ?result.finish_reason,
                                                pending_remaining = shared_state.pending_layer_results.len(),
                                                "DIAG: LayerResult delivered to pipeline"
                                            );
                                        } else {
                                            // A result that outlived its waiter — a timeout,
                                            // or a duplicate after a retry. Debug-level: it is
                                            // expected under retries, and operators can still
                                            // see it via -v.
                                            tracing::debug!(
                                                request_id = %result.request_id,
                                                tokens = result.token_ids.len(),
                                                finish = ?result.finish_reason,
                                                pending_count = shared_state.pending_layer_results.len(),
                                                "DIAG: No pending channel for LayerResult — timed out or duplicate"
                                            );
                                        }
                                    }
                                    // LayerForward: process locally using split inference engine,
                                    // then send back a LayerResult to the requesting node.
                                    SwarmMessage::LayerForward(forward) => {
                                        if let Some(ref sender) = authenticated_sender {
                                            if !shared_state.peer_registry.contains_key(sender) {
                                                tracing::warn!(sender = %sender, "LayerForward from unknown peer — dropping");
                                                continue;
                                            }
                                        } else {
                                            tracing::warn!(msg_type = "LayerForward", "message without authenticated sender — dropping");
                                            continue;
                                        }
                                        tracing::info!(
                                            request_id = %forward.request_id,
                                            seq = forward.sequence_num,
                                            layer_range = ?forward.layer_range,
                                            activation_bytes = forward.activations.len(),
                                            has_sender = forward.sender_peer_bytes.is_some(),
                                            "DIAG: dispatcher received LayerForward, spawning handler"
                                        );
                                        // SEC: Per-peer concurrent forward limit to prevent single-peer exhaustion,
                                        // inside the node-wide semaphore. A refusal is ANSWERED
                                        // (`peer_work_refusal`): the forward was acknowledged on arrival.
                                        // A streamed verify's chunks share ONE of each, their
                                        // stream's (`StreamWorkSlot`).
                                        let peer_sender = authenticated_sender.clone().expect("guarded by Some check above");
                                        let admitted = match forward.stream_seq {
                                            Some(seq) => admit_stream_chunk(
                                                &forward,
                                                shared_state.peer_work_hold_now(),
                                                || {
                                                    layer_forward::swarm_use_of_forward(
                                                        shared_state,
                                                        forward.requester_node_id,
                                                        &peer_sender,
                                                    )
                                                },
                                            )
                                            .and_then(|()| {
                                                StreamWorkSlot::try_take(
                                                    &stream_work,
                                                    &peer_forward_counts,
                                                    &peer_sender,
                                                    (forward.request_id, forward.layer_range, seq),
                                                    per_peer_limit,
                                                    || forward_semaphore.clone().try_acquire_owned().ok(),
                                                )
                                            })
                                            .map(|share| (PeerWork::Stream { _share: share }, None)),
                                            None => admit_own_forward(
                                                &forward,
                                                PeerWorkSlot::try_take(&peer_forward_counts, &peer_sender, per_peer_limit),
                                                &forward_semaphore,
                                                forward_limit,
                                                shared_state.peer_work_hold_now(),
                                                || {
                                                    layer_forward::swarm_use_of_forward(
                                                        shared_state,
                                                        forward.requester_node_id,
                                                        &peer_sender,
                                                    )
                                                },
                                            ),
                                        };
                                        let (peer_slot, permit) = match admitted {
                                            Ok(admitted) => admitted,
                                            Err(why) => {
                                                why.log(&peer_sender, per_peer_limit);
                                                tokio::spawn(layer_forward::refuse_forward(
                                                    shared_state.clone(),
                                                    network_tx.clone(),
                                                    layer_forward::RefusalAddress::of(&forward),
                                                    why.refusal(),
                                                ));
                                                continue;
                                            }
                                        };
                                        // The coordinator this conversation's first forward
                                        // named is the one computer whose cancel ends it
                                        // here (#512).
                                        shared_state.request_owners.note_forward(
                                            forward.request_id,
                                            layer_forward::judged_as(forward.requester_node_id, &peer_sender),
                                            &peer_sender,
                                            std::time::Instant::now(),
                                        );
                                        let ss = shared_state.clone();
                                        let ntx = network_tx.clone();
                                        let forward_request_id = forward.request_id;
                                        let abort_registry = shared_state.clone();
                                        // The forward carries the authenticated sender's peer bytes
                                        // (set on the decrypt path), which is what the
                                        // disconnect sweep matches on.
                                        let coordinator_bytes =
                                            forward.sender_peer_bytes.clone().unwrap_or_default();
                                        // Shared with the task so a forward that finishes before the
                                        // abort handle is registered does not strand its entry.
                                        let forward_finished =
                                            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                                        let finished_in_task = forward_finished.clone();
                                        let handle = tokio::spawn(async move {
                                            let _permit = permit;
                                            // Both of these are given back by dropping the slot, so an
                                            // abort or a panic returns them exactly as a normal finish
                                            // does. As plain statements after the await they were
                                            // skipped by both, and a skipped decrement is permanent.
                                            let _slot = InboundForwardSlot {
                                                _peer_work: peer_slot,
                                                state: ss.clone(),
                                                request_id: forward_request_id,
                                                finished: finished_in_task,
                                            };
                                            layer_forward::handle_layer_forward(ss.clone(), ntx, forward).await;
                                        });
                                        // Registered after the spawn because the abort handle does not
                                        // exist until then; the helper withdraws the entry again if the
                                        // task has already finished. A `CancelInference` naming this
                                        // request can now actually stop it — aborting drops the future,
                                        // which drops the worker's ResponseGuard and cancels the
                                        // compute (R147).
                                        abort_registry.register_inbound_forward_abort(
                                            forward_request_id,
                                            handle.abort_handle(),
                                            coordinator_bytes,
                                            &forward_finished,
                                        );
                                    }
                                    // StreamingToken: route to registered streaming channel
                                    SwarmMessage::StreamingToken(ref token) => {
                                        let sender = match authenticated_sender {
                                            Some(ref s) => s,
                                            None => {
                                                tracing::warn!(msg_type = "StreamingToken", "message from unauthenticated peer — dropping");
                                                continue;
                                            }
                                        };
                                        if !shared_state.peer_registry.contains_key(sender) {
                                            tracing::warn!(sender = %sender, "StreamingToken from unknown peer — dropping");
                                            continue;
                                        }
                                        // Clone the sender to drop the DashMap Ref (read lock) before
                                        // awaiting send() or calling remove() — avoids deadlock.
                                        // Take the channel ONLY if this token
                                        // belongs to the attempt currently in
                                        // flight. A failed request keeps its id
                                        // when it is retried, so a late token
                                        // from the abandoned attempt looks
                                        // identical to a live one if routing
                                        // goes by id alone — and if that token
                                        // is the abandoned attempt's terminal
                                        // failure, it kills a healthy retry and
                                        // blames whichever peer had just taken
                                        // it over. Same lesson as
                                        // `PendingLayerResult::awaiting`.
                                        let maybe_tx = shared_state
                                            .streaming_token_txs
                                            .get(&token.request_id)
                                            .and_then(|r| {
                                                if authenticated_sender
                                                    .as_ref()
                                                    .is_some_and(|s| s == &r.expected_peer)
                                                {
                                                    Some(r.tx.clone())
                                                } else {
                                                    tracing::debug!(
                                                        request_id = %token.request_id,
                                                        "streaming token from a peer this request is no longer being served by — dropping"
                                                    );
                                                    None
                                                }
                                            });
                                        tracing::debug!(
                                            request_id = %token.request_id,
                                            token_id = token.token_id,
                                            terminal = token.finish_reason.is_some(),
                                            routed = maybe_tx.is_some(),
                                            "DIAG: streaming token arrived"
                                        );
                                        if let Some(tx) = maybe_tx {
                                            // `try_send`, so a client that is not reading cannot
                                            // block the dispatch loop for every other request.
                                            //
                                            // **Full and closed are opposite situations and used to
                                            // be handled identically.** A closed channel means the
                                            // request is over and the entry should go. A full one
                                            // means the consumer is momentarily behind — and
                                            // removing the channel for that discarded not one
                                            // token but EVERY REMAINING TOKEN of the reply, since
                                            // each later one then finds no sender and is dropped
                                            // silently. A moment of backpressure truncated the
                                            // whole answer.
                                            //
                                            // Order does not matter here: `StreamReassembler`
                                            // sequences by `token_id`, so handing a delayed token
                                            // to a task to deliver cannot reorder the reply. That
                                            // is what makes recovering it safe rather than merely
                                            // less bad.
                                            match tx.try_send(token.clone()) {
                                                Ok(()) => {}
                                                Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => {
                                                    shared_state.streaming_token_txs.remove(&token.request_id);
                                                }
                                                Err(tokio::sync::mpsc::error::TrySendError::Full(tok)) => {
                                                    // At `warn`: nodes run at `info`, so the
                                                    // `debug!` this replaces was invisible in
                                                    // every real log — and it was the one line
                                                    // that could have said whether a truncated
                                                    // reply was the network losing packets or
                                                    // this node dropping them.
                                                    tracing::warn!(
                                                        request_id = %token.request_id,
                                                        token_id = tok.token_id,
                                                        "streaming token channel full — consumer is behind, delivering out of band"
                                                    );
                                                    tokio::spawn(async move {
                                                        // Bounded, so a vanished consumer cannot
                                                        // strand this task forever.
                                                        let _ = tx
                                                            .send_timeout(
                                                                tok,
                                                                std::time::Duration::from_secs(10),
                                                            )
                                                            .await;
                                                    });
                                                }
                                            }
                                        }
                                    }
                                    // Remote-generate fast path: single-segment coordinator
                                    // asks us to run the full decode locally and stream tokens.
                                    SwarmMessage::RemoteGenerateRequest(mut req) => {
                                        if let Some(ref sender) = authenticated_sender {
                                            if !shared_state.peer_registry.contains_key(sender) {
                                                tracing::warn!(sender = %sender, "RemoteGenerateRequest from unknown peer — dropping");
                                                continue;
                                            }
                                        } else {
                                            tracing::warn!(msg_type = "RemoteGenerateRequest", "message without authenticated sender — dropping");
                                            continue;
                                        }
                                        // The same message from the same computer, already
                                        // running here, is left to that run — before any gate,
                                        // since a refusal under its id would fail the reply the
                                        // first copy is writing (hand_offs_running).
                                        let hand_off = match hand_offs_running::claim(
                                            &hand_offs_running,
                                            req.request_id,
                                            authenticated_sender.as_ref().expect("guarded by Some check above"),
                                            hand_offs_running::digest_of(&req),
                                        ) {
                                            hand_offs_running::HandOff::Run(run) => run,
                                            hand_offs_running::HandOff::AlreadyRunning => {
                                                tracing::info!(
                                                    request_id = %req.request_id,
                                                    "RemoteGenerateRequest arrived again while its reply runs here — the running reply answers it"
                                                );
                                                continue;
                                            }
                                        };
                                        // Stamp the authenticated sender's peer bytes so the
                                        // handler knows where to send StreamingTokens back.
                                        if req.sender_peer_bytes.is_none() {
                                            if let Some(ref sender) = authenticated_sender {
                                                req.sender_peer_bytes = shared_state
                                                    .peer_id_map
                                                    .get(sender)
                                                    .map(|r| r.value().clone());
                                            }
                                        }
                                        // The same two caps as a tensor forward, and one slot is held
                                        // for the whole reply — which is exactly why this path needs the
                                        // per-peer one: uncounted, one peer's generations could hold every
                                        // permit for minutes. Refused out loud, like a forward.
                                        let peer_sender = authenticated_sender.clone().expect("guarded by Some check above");
                                        let Some(peer_slot) =
                                            PeerWorkSlot::try_take(&peer_forward_counts, &peer_sender, per_peer_limit)
                                        else {
                                            tracing::warn!(
                                                sender = %peer_sender,
                                                max = per_peer_limit,
                                                "RemoteGenerateRequest rejected — per-peer limit reached"
                                            );
                                            remote_generate::refuse_request(network_tx.clone(), &req, peer_work_refusal());
                                            continue;
                                        };
                                        // A request id this node already serves for ANOTHER
                                        // computer's conversation is not opened again by this
                                        // one (#512, the security review of #433 (4)): its
                                        // reply would share that conversation's worker state.
                                        if shared_state.request_owners.cancel_from(
                                            &req.request_id,
                                            &peer_sender,
                                            std::time::Instant::now(),
                                        ) == crate::daemon::state::request_owners::CancelFrom::NotTheOwner
                                        {
                                            drop(peer_slot);
                                            tracing::warn!(
                                                request_id = %req.request_id,
                                                sender = %peer_sender,
                                                "RemoteGenerateRequest under a request id another computer owns here — refused"
                                            );
                                            remote_generate::refuse_request(network_tx.clone(), &req, peer_work_refusal());
                                            continue;
                                        }
                                        // A whole-model generation always starts a request — a
                                        // led split's too, which arrives here.
                                        if let Err(why) = admits_a_new_request(
                                            forward_semaphore.available_permits(),
                                            forward_limit,
                                            shared_state.peer_work_hold_now(),
                                            &shared_state.swarm_use_of_peer(&peer_sender),
                                        ) {
                                            drop(peer_slot);
                                            why.log_for("RemoteGenerateRequest", &peer_sender, per_peer_limit);
                                            remote_generate::refuse_request(network_tx.clone(), &req, why.refusal());
                                            continue;
                                        }
                                        let permit = match forward_semaphore.clone().try_acquire_owned() {
                                            Ok(p) => p,
                                            Err(_) => {
                                                drop(peer_slot);
                                                tracing::warn!(sender = %peer_sender, "RemoteGenerateRequest rejected — forward semaphore full");
                                                remote_generate::refuse_request(network_tx.clone(), &req, peer_work_refusal());
                                                continue;
                                            }
                                        };
                                        let ss = shared_state.clone();
                                        let ntx = network_tx.clone();
                                        let rtx = router_tx.clone();
                                        tokio::spawn(async move {
                                            let _permit = permit;
                                            let _peer_slot = peer_slot;
                                            let _hand_off = hand_off;
                                            // A split led here holds the same one slot and
                                            // permit for the whole reply as a whole model run
                                            // here: to this node it is one piece of the
                                            // requester's work either way.
                                            if req.delegation.is_some() {
                                                remote_generate::handle_delegated_split(ss, ntx, rtx, req).await;
                                            } else {
                                                remote_generate::handle_remote_generate_request(ss, ntx, req).await;
                                            }
                                        });
                                    }
                                    // T13: VisionEncodeRequest — encode image using local mmproj
                                    SwarmMessage::VisionEncodeRequest(req) => {
                                        // SEC: Only accept from known, authenticated peers
                                        if let Some(ref sender) = authenticated_sender {
                                            if !shared_state.peer_registry.contains_key(sender) {
                                                tracing::warn!(
                                                    sender = %sender,
                                                    "VisionEncodeRequest from unknown peer — dropping"
                                                );
                                                continue;
                                            }
                                        } else {
                                            tracing::warn!(msg_type = "VisionEncodeRequest", "message without authenticated sender — dropping");
                                            continue;
                                        }
                                        // Counted per peer like every other kind of peer work. A refusal
                                        // here is still SILENT: `VisionEncodeResponse` has no error
                                        // field and the requester reads any response as embeddings, so
                                        // saying no needs an additive field gated at the sender
                                        // (`docs/FUTURE_WORK.md` #123). The requester times out.
                                        let peer_sender = authenticated_sender.clone().expect("guarded by Some check above");
                                        let Some(peer_slot) =
                                            PeerWorkSlot::try_take(&peer_forward_counts, &peer_sender, per_peer_limit)
                                        else {
                                            tracing::warn!(
                                                sender = %peer_sender,
                                                max = per_peer_limit,
                                                "VisionEncodeRequest rejected — per-peer limit reached"
                                            );
                                            continue;
                                        };
                                        if let Err(why) = admits_a_new_request(
                                            forward_semaphore.available_permits(),
                                            forward_limit,
                                            shared_state.peer_work_hold_now(),
                                            &shared_state.swarm_use_of_peer(&peer_sender),
                                        ) {
                                            drop(peer_slot);
                                            why.log_for("VisionEncodeRequest", &peer_sender, per_peer_limit);
                                            continue;
                                        }
                                        let permit = match forward_semaphore.clone().try_acquire_owned() {
                                            Ok(p) => p,
                                            Err(_) => {
                                                drop(peer_slot);
                                                tracing::warn!(sender = %peer_sender, "VisionEncodeRequest rejected — forward semaphore full");
                                                continue;
                                            }
                                        };
                                        let ss = shared_state.clone();
                                        let ntx = network_tx.clone();
                                        tokio::spawn(async move {
                                            let _permit = permit;
                                            let _peer_slot = peer_slot;
                                            vision::handle_vision_encode_request(ss, ntx, req).await;
                                        });
                                    }
                                    // T13: VisionEncodeResponse — fire pending oneshot
                                    SwarmMessage::VisionEncodeResponse(resp) => {
                                        // Atomically remove the entry, then validate the sender against
                                        // the stored expected_node. A peek+remove dance had a TOCTOU with
                                        // the health-monitor stale-entry sweep (health/monitor.rs:622)
                                        // that could remove the entry between the peek and the remove,
                                        // silently dropping a valid response.
                                        // On sender mismatch we re-insert so a later valid response can
                                        // still land — entries are bounded by request timeouts upstream.
                                        if let Some((_, (expected_node, tx))) = shared_state
                                            .pending_vision_results
                                            .remove(&resp.request_id)
                                        {
                                            match &authenticated_sender {
                                                Some(sender) if sender == &expected_node => {
                                                    let _ = tx.send(resp);
                                                }
                                                Some(sender) => {
                                                    tracing::warn!(
                                                        request_id = %resp.request_id,
                                                        expected = %expected_node,
                                                        actual = %sender,
                                                        "VisionEncodeResponse sender mismatch — dropping"
                                                    );
                                                    shared_state.pending_vision_results.insert(
                                                        resp.request_id,
                                                        (expected_node, tx),
                                                    );
                                                }
                                                None => {
                                                    tracing::warn!(
                                                        request_id = %resp.request_id,
                                                        "VisionEncodeResponse without authenticated sender — dropping"
                                                    );
                                                    shared_state.pending_vision_results.insert(
                                                        resp.request_id,
                                                        (expected_node, tx),
                                                    );
                                                }
                                            }
                                        }
                                    }
                                    msg @ SwarmMessage::InferenceRequest(_)
                                    | msg @ SwarmMessage::PipelineAssignment(_)
                                    | msg @ SwarmMessage::InferenceError(_) => {
                                        // SEC: Require authenticated sender for all inference control messages
                                        if let Some(ref sender) = authenticated_sender {
                                            if !shared_state.peer_registry.contains_key(sender) {
                                                tracing::warn!(sender = %sender, "Inference message from unknown peer — dropping");
                                                continue;
                                            }
                                        } else {
                                            tracing::warn!(msg_type = "Inference", "message without authenticated sender — dropping");
                                            continue;
                                        }
                                        // try_send to avoid blocking the dispatch loop on a backlogged
                                        // router channel. A full router queue is the expected backpressure
                                        // signal — drop the inbound inference message and log; the peer
                                        // will retry. Same policy as the StreamingToken path above.
                                        if let Err(e) = router_tx
                                            .try_send(RouterCommand::NetworkMessage(msg))
                                        {
                                            tracing::warn!(
                                                error = %e,
                                                "Failed to route inference message to router (channel full or closed)"
                                            );
                                        }
                                    }
                                    SwarmMessage::CreditGossip(gossip) => {
                                        // SEC: Verify sender matches the gossip's node_id
                                        if let Some(ref sender) = authenticated_sender {
                                            if sender != &gossip.node_id {
                                                tracing::warn!(
                                                    sender = %sender,
                                                    claimed = %gossip.node_id,
                                                    "Credit gossip rejected: sender mismatch"
                                                );
                                                continue;
                                            }
                                        } else {
                                            tracing::debug!("Dropping unauthenticated CreditGossip");
                                            continue;
                                        }
                                        // Use peer_credit_balances DashMap for deduplication:
                                        // each peer gets exactly one entry, preventing Sybil stuffing.
                                        crate::credit::ledger::process_balance_gossip(
                                            &credit_peer_balances,
                                            &gossip,
                                            Some(&shared_state.credits.peer_credit_balances),
                                        ).await;
                                    }
                                    SwarmMessage::CreditTransaction(tx) => {
                                        tracing::debug!(
                                            tx_id = %tx.id,
                                            from = %tx.from,
                                            to = %tx.to,
                                            amount = tx.amount,
                                            "Received credit transaction"
                                        );
                                        // SEC: Verify the transport-authenticated sender is a party to this tx.
                                        // Prevents relaying forged transactions under someone else's identity.
                                        if let Some(ref sender) = authenticated_sender {
                                            if sender != &tx.from && sender != &tx.to {
                                                tracing::warn!(
                                                    tx_id = %tx.id,
                                                    sender = %sender,
                                                    from = %tx.from,
                                                    to = %tx.to,
                                                    "Credit tx rejected: sender is not a party to this transaction"
                                                );
                                                continue;
                                            }
                                        } else {
                                            tracing::debug!("Dropping unauthenticated CreditTransaction");
                                            continue;
                                        }
                                        // Hand the rest off. Everything that remains — replay check,
                                        // freshness, signatures, anti-gaming, the balance apply and the
                                        // record — is bookkeeping for credits that currently gate nothing,
                                        // and two steps of it BLOCK on redb. Doing it here made the only
                                        // consumer of `network_out` wait on a database write transaction
                                        // (gotcha #74; `docs/FUTURE_WORK.md` #90).
                                        //
                                        // `try_acquire_owned` rather than a queue: one permit is already
                                        // held only while a transaction is being recorded, so a refusal
                                        // means another is in flight. Dropping is safe today — credits are
                                        // DORMANT, a dropped record changes no routing or serving decision,
                                        // and the sender retries. It is deliberately NOT charged to a
                                        // channel counter: the message left `network_out` successfully, and
                                        // charging a drop to the channel it already cleared is gotcha
                                        // #648's third trap.
                                        match credit_tx_permits.clone().try_acquire_owned() {
                                            Ok(permit) => {
                                                let st = Arc::clone(shared_state);
                                                tokio::spawn(async move {
                                                    let _permit = permit;
                                                    record_peer_credit_transaction(st, tx).await;
                                                });
                                            }
                                            Err(_) => {
                                                tracing::warn!(
                                                    tx_id = %tx.id,
                                                    "Dropping credit transaction: another is still being recorded"
                                                );
                                            }
                                        }
                                    }
                                    // Process shard announcements from peers
                                    SwarmMessage::ShardAnnounce(announce) => {
                                        // SEC: Verify the authenticated sender matches the announce's node_id.
                                        // Prevents peers from announcing shards under another node's identity.
                                        if let Some(ref sender) = authenticated_sender {
                                            if sender != &announce.node_id {
                                                tracing::warn!(
                                                    sender = %sender,
                                                    claimed = %announce.node_id,
                                                    shards = announce.shards.len(),
                                                    "Shard announce rejected: sender mismatch"
                                                );
                                                continue;
                                            }
                                        } else {
                                            tracing::debug!("Dropping unauthenticated ShardAnnounce");
                                            continue;
                                        }
                                        // Every list here is one the other computer sized,
                                        // so each is bounded before anything reads it — the
                                        // models named complete too (2026-11-04): each costs a
                                        // pass over the parts and a registry write below.
                                        if !announce.fits_one_message() {
                                            tracing::warn!(
                                                node_id = %announce.node_id,
                                                shards = announce.shards.len(),
                                                complete_for = announce.complete_for_models.len(),
                                                checked = announce.origin_checked_models.len(),
                                                max = MAX_SHARDS_PER_ANNOUNCE,
                                                "ShardAnnounce exceeds shard limit — dropping"
                                            );
                                            continue;
                                        }
                                        // Reject oversized model_id strings (memory DoS prevention)
                                        if announce.shards.iter().any(|s| s.model_id.0.len() > 256)
                                            || announce
                                                .origin_checked_models
                                                .iter()
                                                .chain(&announce.complete_for_models)
                                                .any(|m| m.0.len() > 256)
                                        {
                                            tracing::warn!(
                                                node_id = %announce.node_id,
                                                "ShardAnnounce contains oversized model_id — dropping"
                                            );
                                            continue;
                                        }
                                        tracing::info!(
                                            node_id = %announce.node_id,
                                            shards = announce.shards.len(),
                                            "Received shard announce from peer"
                                        );
                                        // Refresh last_seen so health monitor doesn't remove active peers
                                        if let Some(mut peer) = shared_state.peer_registry.get_mut(&announce.node_id) {
                                            peer.last_seen = chrono::Utc::now();
                                        }
                                        // Build tags are positionally parallel to `shards`. A
                                        // length that does not match is not partially usable —
                                        // an off-by-one would attribute one shard's build to
                                        // another, which is worse than knowing nothing — so a
                                        // desynced vector is discarded wholesale. An older peer
                                        // sends none and lands here too.
                                        let build_tags: &[u64] =
                                            if announce.shard_builds.len() == announce.shards.len() {
                                                &announce.shard_builds
                                            } else {
                                                &[]
                                            };
                                        // Group shards by model for activity logging
                                        // model id -> (shards in this announce, shards NEWLY recorded).
                                        // The second is what the user is told about: peers
                                        // re-announce on a timer, so reporting the first reports
                                        // the timer.
                                        let mut models_announced: std::collections::HashMap<
                                            String,
                                            (usize, usize),
                                        > = std::collections::HashMap::new();
                                        for (i, shard_id) in announce.shards.iter().enumerate() {
                                            // Don't record holders for a backup-copy model name —
                                            // it would inflate replica counts for a model that
                                            // isn't real. Mirrors the manifest-ingress guard.
                                            if crate::model::manifest::is_backup_artifact_id(&shard_id.model_id.0) {
                                                continue;
                                            }
                                            let build = build_tags
                                                .get(i)
                                                .copied()
                                                .unwrap_or(swarmllm_types::BUILD_TAG_UNKNOWN);
                                            // First-hand: the holder says whether it checked
                                            // this part against the model's origin. An older
                                            // peer lists nothing, so its parts read unchecked.
                                            let checked = announce
                                                .origin_checked_models
                                                .contains(&shard_id.model_id);
                                            let newly = shared_state.model_registry
                                                .record_shard_holder_with_build(shard_id.clone(), announce.node_id.clone(), build, Some(checked));
                                            let e = models_announced
                                                .entry(shard_id.model_id.0.clone())
                                                .or_insert((0usize, 0usize));
                                            e.0 += 1;
                                            if newly {
                                                e.1 += 1;
                                            }
                                        }
                                        // Retract whatever this node no longer holds, for the
                                        // models it declared complete. Additive-only handling
                                        // left a peer claiming shards it had deleted, and the
                                        // scheduler kept assigning it layers it could not serve.
                                        // Runs AFTER the inserts above so an announce that both
                                        // adds and drops shards of one model lands atomically
                                        // from the scheduler's point of view.
                                        for model_id in &announce.complete_for_models {
                                            let keep: std::collections::HashSet<u32> = announce
                                                .shards
                                                .iter()
                                                .filter(|s| s.model_id == *model_id)
                                                .map(|s| s.index)
                                                .collect();
                                            let dropped = shared_state.model_registry
                                                .retain_node_shards_for_model(model_id, &announce.node_id, &keep);
                                            if dropped > 0 {
                                                tracing::info!(
                                                    node_id = %announce.node_id,
                                                    model = %model_id,
                                                    dropped,
                                                    retained = keep.len(),
                                                    "Peer retracted shards it no longer hosts"
                                                );
                                            }
                                        }
                                        // Structured record of what was actually ingested.
                                        // The activity events below are a bounded ring buffer, so
                                        // a busy peer's entries displace a quiet one's — which made
                                        // "this peer never announced model X" indistinguishable
                                        // from "its entry scrolled off" while investigating a peer
                                        // that held the shards but never became a routing
                                        // candidate. This line is per-announce and does not scroll.
                                        tracing::debug!(
                                            node_id = %announce.node_id,
                                            shards_in_announce = announce.shards.len(),
                                            models = ?models_announced,
                                            complete_for = ?announce.complete_for_models.len(),
                                            "DIAG: shard announce ingested"
                                        );
                                        // Emit activity for each model announced
                                        let peer_label = crate::identity::nickname::short_display_name(
                                            &announce.node_id,
                                            &shared_state.nickname_registry,
                                        );
                                        // ONE entry per announcement, and only where it
                                        // changed what we knew.
                                        //
                                        // `activity_history` is a 100-entry ring, and it is not
                                        // only the Activity panel: it is the replay a dashboard
                                        // receives when it opens, and the "recent activity"
                                        // section of the pasteable diagnostics report. Measured
                                        // on the deployed .181 binary, that ring held 102
                                        // announcements out of 114 entries — 89% — so both
                                        // surfaces showed almost nothing the user had done.
                                        //
                                        // The cause is a BURST, not a rate: an idle node emitted
                                        // zero of these in 87 seconds, but a disconnect calls
                                        // `remove_peer_from_all_shards`, so every reconnect
                                        // re-records every shard and fired one event PER MODEL —
                                        // 8-16 for the peers here, times ~15 reconnects in 90
                                        // minutes. Collapsing the burst is what bounds it; the
                                        // change gate below only catches the sender's every-10th
                                        // full re-announce, which is already delta-compressed at
                                        // `health::monitor`.
                                        //
                                        // The per-announce DIAG above is deliberately
                                        // unaffected — its own comment says it exists because
                                        // the ring cannot be the durable record.
                                        let changed: Vec<(&String, usize)> = models_announced
                                            .iter()
                                            .filter(|(_, (_seen, newly))| *newly > 0)
                                            .map(|(mid, (_seen, newly))| (mid, *newly))
                                            .collect();
                                        if changed.len() == 1 {
                                            // One model: name it, and keep `with_model` so the
                                            // per-model activity filter still finds it.
                                            let (mid, newly) = changed[0];
                                            let mname = shared_state.model_registry
                                                .get_manifest(&crate::types::ModelId(mid.clone()))
                                                .map(|m| m.name.clone());
                                            shared_state.emit_activity(crate::daemon::state::ActivityEvent::new(
                                                "model",
                                                "shard_announced",
                                                format!("{} announced {} part{} of {}", peer_label, newly, if newly != 1 { "s" } else { "" }, mname.as_deref().unwrap_or(mid)),
                                            )
                                            .with_model(mid.clone())
                                            .with_node(format!("{}", announce.node_id))
                                            .with_detail_num(newly as i64));
                                        } else if changed.len() > 1 {
                                            // A reconnect, almost always. One line saying so
                                            // beats sixteen naming models the reader did not ask
                                            // about; the model card carries the per-model detail.
                                            let parts: usize = changed.iter().map(|(_, n)| n).sum();
                                            shared_state.emit_activity(crate::daemon::state::ActivityEvent::new(
                                                "model",
                                                "shard_announced",
                                                format!("{} announced {} parts across {} models", peer_label, parts, changed.len()),
                                            )
                                            .with_node(format!("{}", announce.node_id))
                                            .with_detail_num(parts as i64));
                                        }
                                        // Wake auto-manage so it re-evaluates rarity scores —
                                        // new shard holders change which shards are most needed.
                                        shared_state.models.auto_manage_notify.notify_one();
                                    }
                                    // Announce-then-pull for manifests (FUTURE_WORK #91 (2)).
                                    SwarmMessage::ManifestDigest(digest) => {
                                        manifest_sync::on_digest(
                                            shared_state,
                                            &network_tx,
                                            authenticated_sender.as_ref(),
                                            transport,
                                            &digest,
                                        );
                                    }
                                    SwarmMessage::ManifestPull(pull) => {
                                        manifest_sync::on_pull(
                                            shared_state,
                                            &network_tx,
                                            authenticated_sender.as_ref(),
                                            transport,
                                            &pull,
                                        );
                                    }
                                    // A split's coordinator asking, before its prompt pass,
                                    // whether this node holds the prompt (#252 (b)).
                                    SwarmMessage::PromptAdmissionAsk(ask) => {
                                        let Some(sender) = authenticated_sender.clone() else {
                                            tracing::debug!("Dropping unauthenticated PromptAdmissionAsk");
                                            continue;
                                        };
                                        if !shared_state.peer_registry.contains_key(&sender) {
                                            tracing::warn!(sender = %sender, "PromptAdmissionAsk from unknown peer — dropping");
                                            continue;
                                        }
                                        prompt_admission::on_ask(
                                            shared_state.clone(),
                                            network_tx.clone(),
                                            sender,
                                            ask,
                                        );
                                    }
                                    // Only the peer that was asked completes its wait: the
                                    // waiter is keyed by the question AND that peer.
                                    SwarmMessage::PromptAdmissionAnswer(answer) => {
                                        if let Some(sender) = authenticated_sender.clone() {
                                            if let Some((_, tx)) = shared_state
                                                .pending_prompt_admissions
                                                .remove(&(answer.ask_id, sender))
                                            {
                                                let _ = tx.send(answer.verdict);
                                            }
                                        }
                                    }
                                    // A pool owner reading or changing this computer's
                                    // settings from its dashboard, and a device's answer
                                    // to this node's own ask (#565). Only straight from
                                    // the sender the connection proved — never gossip;
                                    // who may ask is the device module's to judge.
                                    SwarmMessage::DeviceSettingsAsk(ask) => {
                                        match (transport, authenticated_sender.clone()) {
                                            (crate::types::MessageTransport::Direct, Some(sender)) => {
                                                crate::pool::device_settings::on_ask(
                                                    shared_state.clone(),
                                                    network_tx.clone(),
                                                    sender,
                                                    ask,
                                                );
                                            }
                                            _ => tracing::debug!(
                                                "Dropping a settings ask that did not come straight from its sender"
                                            ),
                                        }
                                    }
                                    SwarmMessage::DeviceSettingsAnswer(answer) => {
                                        if transport == crate::types::MessageTransport::Direct {
                                            if let Some(sender) = authenticated_sender.clone() {
                                                crate::pool::device_settings::on_answer(
                                                    shared_state,
                                                    sender,
                                                    answer,
                                                );
                                            }
                                        }
                                    }
                                    // A chain hop's own report of how long it held
                                    // a reply's steps (#427): point to point, from
                                    // the hop itself — believed only as an answer
                                    // to a chain this node drove through it.
                                    SwarmMessage::HopTimings(report) => {
                                        if transport == crate::types::MessageTransport::Direct {
                                            if let Some(from) = authenticated_sender.as_ref() {
                                                shared_state.note_hop_report(from, &report);
                                            }
                                        }
                                    }
                                    // How far a peer serving our whole-model hand-off, or
                                    // leading our split, has read its prompt (#430): kept
                                    // only from the peer serving that attempt, only where
                                    // the attempt asked — it can only lengthen that
                                    // attempt's first-token wait, and shows in the asking
                                    // request's chat line (#549).
                                    SwarmMessage::PromptProgress(progress) => {
                                        if transport == crate::types::MessageTransport::Direct {
                                            if let Some(from) = authenticated_sender.as_ref() {
                                                if let Some(sink) = shared_state
                                                    .streaming_token_txs
                                                    .get(&progress.request_id)
                                                    .filter(|sink| &sink.expected_peer == from)
                                                {
                                                    let moved = crate::daemon::state::prompt_progress::note_report(
                                                        &sink,
                                                        progress.processed,
                                                        progress.total,
                                                        std::time::Instant::now(),
                                                    );
                                                    tracing::debug!(
                                                        request_id = %progress.request_id,
                                                        peer = %from,
                                                        processed = progress.processed,
                                                        total = progress.total,
                                                        moved,
                                                        "DIAG: a peer reported its read of our prompt"
                                                    );
                                                }
                                            }
                                        }
                                    }
                                    // Process model manifests from peers — register in model_registry
                                    SwarmMessage::ModelManifest(manifest) => {
                                        // SEC: Require transport-authenticated sender (prevents anonymous injection).
                                        // We do NOT require sender == publisher because any node that holds shards
                                        // should be able to re-gossip a manifest they received from the publisher.
                                        // Content integrity is guaranteed by verify_hash_strict() below.
                                        if authenticated_sender.is_none() {
                                            tracing::debug!("Dropping unauthenticated ModelManifest");
                                            continue;
                                        }
                                        // A model id is a key in every map that names a model,
                                        // and a peer chose this one: no longer than a digest or
                                        // an announcement may name (#333).
                                        if manifest.id.0.len() > crate::daemon::state::manifest_sync::MAX_MODEL_ID_BYTES {
                                            tracing::warn!(
                                                id_bytes = manifest.id.0.len(),
                                                cap = crate::daemon::state::manifest_sync::MAX_MODEL_ID_BYTES,
                                                "Rejecting peer manifest: model id too long"
                                            );
                                            continue;
                                        }
                                        // Refuse copied-folder model names (`<model>.FULLBACKUP`,
                                        // `<model>.old`) at the network boundary. A peer on an
                                        // older build still re-gossips these; accepting one lets
                                        // a stale local-copy name spread swarm-wide under an id no
                                        // node can ever resolve to a real download. register_manifest
                                        // also nets these, but rejecting here skips the auto-manage
                                        // wake and surfaces *why* to the operator.
                                        if crate::model::manifest::is_backup_artifact_id(&manifest.id.0) {
                                            tracing::warn!(
                                                model = %manifest.id,
                                                publisher = %manifest.publisher,
                                                "Rejecting peer manifest: backup-copy name"
                                            );
                                            if let Some(ref sender) = authenticated_sender {
                                                shared_state.emit_activity(
                                                    crate::daemon::state::ActivityEvent::new(
                                                        "security",
                                                        "manifest_rejected_backup",
                                                        format!(
                                                            "Rejected \"{}\" from {}: looks like a local backup copy, not a real model",
                                                            manifest.id.0, sender
                                                        ),
                                                    )
                                                    .with_model(manifest.id.0.clone())
                                                    .with_node(format!("{}", sender))
                                                    .with_toast("warning", 6000),
                                                );
                                            }
                                            continue;
                                        }
                                        // DEBUG, not INFO: `register_manifest` below is the
                                        // choke point every adoption path funnels through, and
                                        // it announces at INFO when the manifest is genuinely
                                        // new or changed. Announcing here too meant a settled
                                        // swarm logged both lines on every re-gossip of every
                                        // unchanged manifest — together roughly half the volume
                                        // of a real node's log. Keep this one for tracing the
                                        // network path specifically.
                                        tracing::debug!(
                                            model = %manifest.id,
                                            name = %manifest.name,
                                            shards = manifest.shard_count,
                                            publisher = %manifest.publisher,
                                            "Received model manifest from network"
                                        );
                                        // SEC (R105): cap peer-gossiped manifest size BEFORE
                                        // accepting. The manifest_hash check is self-
                                        // referential — a peer can compute a valid hash over
                                        // ANY payload they construct, including one with
                                        // 100k tensor entries × 100 shards inflating registry
                                        // memory by hundreds of MB per gossiped manifest.
                                        // Real-world manifests have ≤ 256 shards × ≤ 16k
                                        // tensor entries each (the 70B-class Llama upper
                                        // bound). Anything beyond is hostile/malformed.
                                        use crate::model::manifest::{
                                            MAX_NAME_BYTES, MAX_SHARDS_PER_MANIFEST, MAX_TENSORS_PER_SHARD,
                                        };
                                        // A part number keys this node's heard hashes,
                                        // and forgetting a model clears only the numbers
                                        // a manifest can have; the name reaches the
                                        // activity feed and the log (#333).
                                        // Its layer count sizes allocations on every plan.
                                        if manifest
                                            .shards
                                            .iter()
                                            .any(|s| s.index as usize >= MAX_SHARDS_PER_MANIFEST)
                                            || manifest.name.len() > MAX_NAME_BYTES
                                            || crate::model::manifest::declares_more_layers_than_any_model(
                                                &manifest,
                                            )
                                        {
                                            tracing::warn!(
                                                model = %manifest.id,
                                                name_bytes = manifest.name.len(),
                                                num_layers = manifest.num_layers,
                                                "Rejecting peer manifest: a part number, the name or the layer count is out of range"
                                            );
                                            continue;
                                        }
                                        if manifest.shards.len() > MAX_SHARDS_PER_MANIFEST {
                                            tracing::warn!(
                                                model = %manifest.id,
                                                shards = manifest.shards.len(),
                                                cap = MAX_SHARDS_PER_MANIFEST,
                                                "Rejecting peer manifest: too many shards"
                                            );
                                            if let Some(ref sender) = authenticated_sender {
                                                shared_state.emit_activity(
                                                    crate::daemon::state::ActivityEvent::new(
                                                        "security",
                                                        "manifest_rejected",
                                                        format!(
                                                            "Rejected manifest from {}: {} parts exceeds cap of {}",
                                                            sender, manifest.shards.len(), MAX_SHARDS_PER_MANIFEST
                                                        ),
                                                    )
                                                    .with_model(manifest.id.0.clone())
                                                    .with_node(format!("{}", sender))
                                                    .with_detail_num(manifest.shards.len() as i64)
                                                    .with_toast("warning", 6000),
                                                );
                                            }
                                            continue;
                                        }
                                        let oversize_tensor_count = manifest
                                            .shards
                                            .iter()
                                            .map(|s| s.tensors.len())
                                            .filter(|n| *n > MAX_TENSORS_PER_SHARD)
                                            .max();
                                        if let Some(n) = oversize_tensor_count {
                                            tracing::warn!(
                                                model = %manifest.id,
                                                cap = MAX_TENSORS_PER_SHARD,
                                                "Rejecting peer manifest: a shard has too many tensor entries"
                                            );
                                            if let Some(ref sender) = authenticated_sender {
                                                shared_state.emit_activity(
                                                    crate::daemon::state::ActivityEvent::new(
                                                        "security",
                                                        "manifest_rejected",
                                                        format!(
                                                            "Rejected manifest from {}: {} tensors in a part exceeds cap of {}",
                                                            sender, n, MAX_TENSORS_PER_SHARD
                                                        ),
                                                    )
                                                    .with_model(manifest.id.0.clone())
                                                    .with_node(format!("{}", sender))
                                                    .with_detail_num(n as i64)
                                                    .with_toast("warning", 6000),
                                                );
                                            }
                                            continue;
                                        }
                                        // Strict verification for network-received manifests:
                                        // reject zero-hash to prevent gossip poisoning.
                                        match manifest.verify_hash_strict() {
                                            Ok(()) => {
                                                // Which copy of which model, from whom. Trickle
                                                // suppresses only an EXACT hash, and the hash
                                                // covers `publisher` and `publish_date`, so
                                                // counting distinct hashes per model here is how
                                                // to see whether holders' copies can ever agree
                                                // (FUTURE_WORK #91, 2026-09-25 re-measure).
                                                tracing::debug!(
                                                    model = %manifest.id,
                                                    manifest_hash = %hex::encode(&manifest.manifest_hash[..8]),
                                                    // Per part, the first 2 bytes of its hash;
                                                    // `0000` is a placeholder for a part the
                                                    // publisher's copy does not know.
                                                    shard_hashes = %manifest
                                                        .shards
                                                        .iter()
                                                        .map(|s| hex::encode(&s.hash[..2]))
                                                        .collect::<Vec<_>>()
                                                        .join(","),
                                                    publisher = %manifest.publisher,
                                                    sender = ?authenticated_sender.as_ref().map(|s| s.to_string()),
                                                    ?transport,
                                                    "DIAG: manifest received"
                                                );
                                                // Recorded only once verified, so a forged copy
                                                // carrying a real hash cannot silence the holders
                                                // who would otherwise re-announce it. And only for
                                                // gossip: `note_manifest_heard` ignores a
                                                // point-to-point catch-up, which reached us alone.
                                                // `HealthMonitor::broadcast_manifests` is the reader.
                                                shared_state.models.note_manifest_heard(
                                                    &manifest.id,
                                                    manifest.manifest_hash,
                                                    transport,
                                                );
                                                // Seen by ANY transport, and whether
                                                // ingestion adopts it or not: a digest
                                                // naming this version again is not pulled
                                                // (FUTURE_WORK #91 (2)).
                                                shared_state.models.manifest_sync.note_seen(
                                                    &manifest.id,
                                                    manifest.manifest_hash,
                                                    manifest.context_length,
                                                );
                                                // A manifest of an upload the swarm does not
                                                // use describes parts this node must never
                                                // fetch: registered, it becomes the reference
                                                // every download of this model is checked
                                                // against and fetched by, and the node holds a
                                                // different file from everyone it should split
                                                // with (`model::canonical`). Its holder is
                                                // switching to the canonical upload too. Nor
                                                // may another build replace the manifest a
                                                // download here is fetching against (#158).
                                                let verdict = shared_state.judge_peer_manifest(&manifest);
                                                if verdict != crate::daemon::state::PeerManifest::Adopt {
                                                    if crate::model::manifest::note_manifest_rejection(
                                                        crate::model::manifest::RejectionKey::Manifest {
                                                            model: manifest.id.clone(),
                                                            manifest_hash: manifest.manifest_hash,
                                                        },
                                                    )
                                                    .is_some()
                                                    {
                                                        if verdict == crate::daemon::state::PeerManifest::AnotherUpload {
                                                            tracing::info!(
                                                                model = %manifest.id,
                                                                publisher = %manifest.publisher,
                                                                their_bytes = manifest.total_size_bytes,
                                                                "Ignoring a manifest of another upload of this \
                                                                 model — the swarm uses one upload per model"
                                                            );
                                                        } else if verdict == crate::daemon::state::PeerManifest::NoRoom {
                                                            if let Some(suppressed) = crate::model::manifest::note_manifest_rejection(
                                                                crate::model::manifest::RejectionKey::NoRoom,
                                                            ) {
                                                            tracing::warn!(
                                                                model = %manifest.id,
                                                                publisher = %manifest.publisher,
                                                                sender = %authenticated_sender.as_ref().map(ToString::to_string).unwrap_or_default(),
                                                                learned = shared_state.models.peer_models.len(),
                                                                suppressed,
                                                                "Ignoring a model a peer named — this node already \
                                                                 knows as many models from peers as it keeps, every \
                                                                 one held by someone, or the manifest is heavier \
                                                                 than any real model's"
                                                            );
                                                            }
                                                        } else {
                                                            tracing::info!(
                                                                model = %manifest.id,
                                                                publisher = %manifest.publisher,
                                                                their_bytes = manifest.total_size_bytes,
                                                                "Ignoring a manifest of another build of this \
                                                                 model while this node downloads it — its parts \
                                                                 are fetched against the one it has"
                                                            );
                                                        }
                                                    }
                                                    continue;
                                                }
                                                let is_new = shared_state
                                                    .model_registry
                                                    .get_manifest(&manifest.id)
                                                    .is_none();
                                                // A version this node took whole from the
                                                // sender is the sender's to announce: the
                                                // manifest round does not broadcast it as a
                                                // change of ours (#91 (2n)).
                                                if shared_state
                                                    .model_registry
                                                    .register_peer_manifest(manifest.clone())
                                                {
                                                    shared_state.models.manifest_sync.note_taken(
                                                        &manifest.id,
                                                        manifest.manifest_hash,
                                                    );
                                                }
                                                // Wake auto-manage when a genuinely new model appears
                                                if is_new {
                                                    shared_state.models.auto_manage_notify.notify_one();
                                                    shared_state.emit_activity(crate::daemon::state::ActivityEvent::new(
                                                        "model",
                                                        "model_discovered",
                                                        format!(
        "Discovered new model on network: {} — {:?} arch, {} layers, {} part{}",
        manifest.name,
        manifest.architecture,
        manifest.num_layers,
        manifest.shard_count,
        if manifest.shard_count == 1 { "" } else { "s" }
        ),
                                                    )
                                                    .with_model(manifest.id.0.clone())
                                                    .with_model_name(manifest.name.clone())
                                                    .with_detail_num(manifest.shard_count as i64)
                                                    .with_detail_str(format!("{:?}", manifest.architecture)));
                                                }
                                            }
                                            Err(e) => {
                                                // Name the model AND the sender.
                                                // Without them this line is
                                                // unattributable: it fired 3189
                                                // times in 90 minutes on this
                                                // node carrying nothing but two
                                                // hex strings, so neither an
                                                // operator nor a maintainer
                                                // could tell which model was
                                                // being rejected, whether it was
                                                // one peer or thirteen, or
                                                // whether it mattered. The
                                                // sibling arm above already
                                                // reports both.
                                                // Two peers re-gossiping ONE
                                                // contradicted manifest every
                                                // 30 s produced 4709 of these
                                                // lines on this node — 14% of
                                                // a month's warnings — all
                                                // reporting the same condition,
                                                // already handled correctly the
                                                // first time. Keyed on the
                                                // hash, so a publisher that
                                                // fixes its copy is verified
                                                // afresh rather than staying
                                                // rejected.
                                                if let Some(suppressed) = crate::model::manifest::note_manifest_rejection(
                                                    crate::model::manifest::RejectionKey::Manifest {
                                                        model: manifest.id.clone(),
                                                        manifest_hash: manifest.manifest_hash,
                                                    },
                                                ) {
                                                tracing::warn!(
                                                    error = %e,
                                                    model = %manifest.id,
                                                    model_name = %manifest.name,
                                                    from_peer = ?authenticated_sender,
                                                    shard_count = manifest.shard_count,
                                                    suppressed_since_last = suppressed,
                                                    "Manifest hash verification failed — rejecting"
                                                );
                                                }
                                            }
                                        }
                                    }
                                    // Process capability updates from peers
                                    SwarmMessage::NodeCapabilityUpdate(cap) => {
                                        // SEC: Verify sender matches claimed node_id
                                        if let Some(ref sender) = authenticated_sender {
                                            if sender != &cap.node_id {
                                                tracing::warn!(
                                                    claimed = %cap.node_id,
                                                    actual = %sender,
                                                    "NodeCapabilityUpdate sender mismatch — dropping"
                                                );
                                                continue;
                                            }
                                        } else {
                                            tracing::debug!("Dropping unauthenticated NodeCapabilityUpdate");
                                            continue;
                                        }
                                        if !capability_fits(&cap) {
                                            tracing::warn!(
                                                node_id = %cap.node_id,
                                                obs = cap.observed_latencies.len(),
                                                hosted = cap.hosted_shards.arrived(),
                                                resident = cap.resident_layers.len(),
                                                "NodeCapabilityUpdate: payload exceeds caps — dropping"
                                            );
                                            continue;
                                        }
                                        tracing::debug!(
                                            node_id = %cap.node_id,
                                            observed_latencies = cap.observed_latencies.len(),
                                            "Received capability update from peer"
                                        );
                                        // A frame older than the capability held —
                                        // an older version, or this version built
                                        // earlier — is a recording played back,
                                        // not news (`swarm_use`, #402): nothing in
                                        // it is used, its latency readings either.
                                        let played_back = shared_state
                                            .peer_registry
                                            .get(&cap.node_id)
                                            .is_some_and(|p| {
                                                !crate::daemon::state::swarm_use::capability_may_replace(
                                                    p.capability.as_ref(),
                                                    &cap,
                                                    transport,
                                                )
                                            });
                                        if played_back {
                                            tracing::debug!(
                                                peer = %cap.node_id,
                                                replayed = %cap.version,
                                                issued_at_ms = cap.issued_at_ms,
                                                "A capability older than the one held was not installed"
                                            );
                                        } else {
                                            // Merge the sender's observed-latency snapshot into
                                            // our local EMA before installing the capability (so
                                            // the snapshot doesn't have to survive the clone).
                                            // Trust-weighted: weight = sender's trust score; a
                                            // zero-trust sender is a no-op. Own-node observations
                                            // are skipped — we already have direct samples.
                                            let sender_trust = shared_state
                                                .peer_registry
                                                .get(&cap.node_id)
                                                .map(|p| p.trust_score)
                                                .unwrap_or(0.5);
                                            let own_id = shared_state.identity.node_id();
                                            for obs in &cap.observed_latencies {
                                                if &obs.peer == own_id || obs.peer == cap.node_id {
                                                    continue;
                                                }
                                                shared_state.merge_peer_segment_latency(
                                                    &obs.peer,
                                                    obs.ms_per_layer,
                                                    obs.layer_work,
                                                    sender_trust,
                                                );
                                            }
                                            if let Some(mut peer) =
                                                shared_state.peer_registry.get_mut(&cap.node_id)
                                            {
                                                shared_state.note_stated_room(&cap.node_id, &cap);
                                                peer.capability = Some(
                                                    crate::api::admin::capability_as_kept(cap.clone()),
                                                );
                                                peer.last_seen = chrono::Utc::now();
                                                shared_state.note_capability_installed(&cap.node_id);
                                                heard_before_known.forget(&cap.node_id);
                                            } else {
                                                // No entry yet: held until the
                                                // computer is filed (#405).
                                                heard_before_known
                                                    .hold(cap.clone(), std::time::Instant::now());
                                            }
                                        }
                                        // A newer version on enough peers brings
                                        // our next update check forward; it never
                                        // chooses what to install.
                                        shared_state.events.note_peer_version(&cap.node_id, &cap.version);
                                        // Sent by the node itself (the sender
                                        // check above): direct, it is its own
                                        // word on the release it runs, which the
                                        // network loop judges.
                                        shared_state.note_capability_heard(&cap.node_id, &cap.version, transport);
                                    }
                                    // Nickname gossip from peers
                                    SwarmMessage::NicknameGossip(gossip) => {
                                        take_nickname_gossip(
                                            shared_state,
                                            authenticated_sender.as_ref(),
                                            &gossip.record,
                                        );
                                    }
                                    // Route pool messages to the PoolManager
                                    SwarmMessage::PoolMessage(pool_msg) => {
                                        let sender = match authenticated_sender {
                                            Some(ref s) => s,
                                            None => {
                                                tracing::warn!(msg_type = "PoolMessage", "message without authenticated sender — dropping");
                                                continue;
                                            }
                                        };
                                        // SEC: Verify inner identity matches authenticated sender
                                        // to prevent spoofing pool messages from other nodes
                                        let inner_ok = match &pool_msg {
                                            crate::types::PoolMessage::CreditForward(fwd) => fwd.from_node_id == *sender,
                                            crate::types::PoolMessage::MemberLeft { node_id, .. } => node_id == sender,
                                            crate::types::PoolMessage::JoinRequest { requester, .. } => requester == sender,
                                            crate::types::PoolMessage::DeviceStatsReport { node_id, .. } => node_id == sender,
                                            // Invitation/Acceptance/Removal are verified by crypto sigs in pool manager
                                            _ => true,
                                        };
                                        if !inner_ok {
                                            tracing::warn!(
                                                sender = %sender,
                                                "PoolMessage inner identity mismatch — dropping"
                                            );
                                            continue;
                                        }
                                        // Clone the sender out of the RwLock to drop the read guard
                                        // BEFORE awaiting send(). Holding the guard across send().await
                                        // would block the dispatch loop AND block any writer trying to
                                        // install/replace pool_tx (gotcha: tokio RwLock starves writers
                                        // while readers are parked).
                                        let pool_tx_clone = shared_state
                                            .credits
                                            .pool_tx
                                            .read()
                                            .await
                                            .as_ref()
                                            .cloned();
                                        if let Some(tx) = pool_tx_clone {
                                            let cmd = match pool_msg {
                                                crate::types::PoolMessage::BlindedInvitation(blinded) => {
                                                    Some(crate::pool::types::PoolCommand::InboundBlindedInvitation {
                                                        blinded,
                                                    })
                                                }
                                                crate::types::PoolMessage::Acceptance(acc) => {
                                                    Some(crate::pool::types::PoolCommand::InboundAcceptance {
                                                        acceptance: acc,
                                                    })
                                                }
                                                crate::types::PoolMessage::StateGossip(state) => {
                                                    Some(crate::pool::types::PoolCommand::PoolStateGossip {
                                                        state,
                                                    })
                                                }
                                                crate::types::PoolMessage::StateDiff(diff) => {
                                                    Some(crate::pool::types::PoolCommand::PoolStateDiffGossip {
                                                        diff,
                                                    })
                                                }
                                                crate::types::PoolMessage::CreditForward(fwd) => {
                                                    Some(crate::pool::types::PoolCommand::ProcessCreditForward {
                                                        forward: fwd,
                                                    })
                                                }
                                                crate::types::PoolMessage::Removal(rem) => {
                                                    Some(crate::pool::types::PoolCommand::InboundRemoval {
                                                        removal: rem,
                                                    })
                                                }
                                                crate::types::PoolMessage::MemberLeft { pool_id, node_id, left_at, nonce, signature } => {
                                                    Some(crate::pool::types::PoolCommand::InboundMemberLeft {
                                                        pool_id,
                                                        node_id,
                                                        left_at,
                                                        nonce,
                                                        signature,
                                                    })
                                                }
                                                crate::types::PoolMessage::JoinRequest { code_hash, requester, signature: _ } => {
                                                    // SEC: Transport layer already verified the sender's identity.
                                                    // The signature field provides an additional binding but is
                                                    // validated by the pool manager if needed.
                                                    Some(crate::pool::types::PoolCommand::InboundJoinRequest {
                                                        code_hash,
                                                        requester,
                                                    })
                                                }
                                                crate::types::PoolMessage::DeviceStatsReport { pool_id, node_id, device_name, stats } => {
                                                    Some(crate::pool::types::PoolCommand::InboundDeviceStatsReport {
                                                        pool_id,
                                                        node_id,
                                                        device_name,
                                                        stats,
                                                    })
                                                }
                                            };
                                            if let Some(cmd) = cmd {
                                                // Use try_send so a slow PoolManager (large
                                                // StateGossip merge, slow DB write) doesn't
                                                // block the dispatch loop and starve every
                                                // other inbound message (LayerResult,
                                                // CreditTransaction, …). Consistent with the
                                                // InferenceRequest / StreamingToken paths.
                                                // Counted against `pool_cmd`, which is the
                                                // channel that refused it. It was charged to
                                                // `network_out` until 2026-09-18 — the channel
                                                // this message had already successfully LEFT —
                                                // which both overstated that channel's losses
                                                // and hid the pool channel's entirely.
                                                if let Err(e) = tx.try_send(cmd) {
                                                    if let Some(burst) = shared_state
                                                        .metrics
                                                        .channel_metrics
                                                        .pool_cmd
                                                        .note_dropped()
                                                    {
                                                        tracing::warn!(
                                                            error = %e,
                                                            dropped_since_last = burst.suppressed,
                                                            nothing_accepted_for_secs = burst.stalled_secs(),
                                                            total_dropped = burst.total,
                                                            "Failed to route pool message (channel full or closed)"
                                                        );
                                                    }
                                                } else {
                                                    shared_state
                                                        .metrics
                                                        .channel_metrics
                                                        .pool_cmd
                                                        .record_sent();
                                                }
                                            }
                                        }
                                    }
                                    // HuggingFace source gossip — store so auto-manage can download shards
                                    SwarmMessage::HfSourceGossip(gossip) => {
                                        // SEC: Verify sender matches claimed publisher
                                        if let Some(ref sender) = authenticated_sender {
                                            if sender != &gossip.publisher {
                                                tracing::warn!(
                                                    claimed = %gossip.publisher,
                                                    actual = %sender,
                                                    "HfSourceGossip sender mismatch — dropping"
                                                );
                                                continue;
                                            }
                                        } else {
                                            tracing::debug!("Dropping unauthenticated HfSourceGossip");
                                            continue;
                                        }
                                        // SEC: Length limits on untrusted strings
                                        if gossip.repo_id.len() > 256 || gossip.filename.len() > 256 {
                                            tracing::warn!(
                                                repo_id_len = gossip.repo_id.len(),
                                                filename_len = gossip.filename.len(),
                                                "HfSourceGossip strings too long — dropping"
                                            );
                                            continue;
                                        }
                                        // SEC: Validate repo_id format (owner/repo) and filename to prevent
                                        // URL injection when constructing HuggingFace download URLs
                                        let repo_valid = {
                                            let parts: Vec<&str> = gossip.repo_id.splitn(2, '/').collect();
                                            parts.len() == 2
                                                && parts.iter().all(|p| {
                                                    !p.is_empty()
                                                        && p.chars().all(|c| {
                                                            c.is_alphanumeric()
                                                                || c == '-'
                                                                || c == '_'
                                                                || c == '.'
                                                        })
                                                })
                                        };
                                        let filename_valid = !gossip.filename.is_empty()
                                            && !gossip.filename.contains('/')
                                            && !gossip.filename.contains('\\')
                                            && !gossip.filename.contains('\0')
                                            && gossip.filename.chars().all(|c| {
                                                c.is_alphanumeric()
                                                    || c == '-'
                                                    || c == '_'
                                                    || c == '.'
                                            });
                                        if !repo_valid || !filename_valid {
                                            tracing::warn!(
                                                repo = %gossip.repo_id,
                                                filename = %gossip.filename,
                                                "HfSourceGossip invalid repo_id/filename format — dropping"
                                            );
                                            continue;
                                        }
                                        let mid = gossip.model_id.clone();
                                        // SEC: cap distinct hf_sources entries. Without this, a
                                        // peer can gossip thousands of unique model_ids to inflate
                                        // the in-memory map and the persisted "hf_sources" tree.
                                        const MAX_HF_SOURCES: usize = 1024;
                                        if !shared_state.models.hf_sources.contains_key(&mid)
                                            && shared_state.models.hf_sources.len() >= MAX_HF_SOURCES
                                        {
                                            tracing::warn!(
                                                model = %mid,
                                                cap = MAX_HF_SOURCES,
                                                "HfSourceGossip dropped — hf_sources at capacity"
                                            );
                                            // R141: throttled activity event so the dashboard
                                            // surfaces "we're missing models" instead of silently
                                            // dropping. fetch_add is per-process; first drop +
                                            // every 50th after fires an event — caps log/UI noise
                                            // when a malicious peer floods unique model_ids.
                                            use std::sync::atomic::{AtomicU64, Ordering};
                                            static DROP_COUNTER: AtomicU64 = AtomicU64::new(0);
                                            let prev = DROP_COUNTER.fetch_add(1, Ordering::Relaxed);
                                            if prev == 0 || prev.is_multiple_of(50) {
                                                shared_state.emit_activity(
                                                    crate::daemon::state::ActivityEvent::new(
                                                        "capacity",
                                                        "hf_sources_cap_reached",
                                                        format!(
                                                            "Discovered model catalogue is full ({MAX_HF_SOURCES} entries). New models from computers are being dropped — remove unused models in Settings to free slots."
                                                        ),
                                                    )
                                                    .with_detail_num(MAX_HF_SOURCES as i64)
                                                    .with_toast("warning", 6000),
                                                );
                                            }
                                            continue;
                                        }
                                        // Every upload a peer names is a CLAIM about this
                                        // model, kept beside the others it competes with —
                                        // not a first-come answer. Which upload this node
                                        // fetches is chosen from all of them by one rule
                                        // (`model::canonical`), so every node picks the
                                        // same file. Storing the first one heard is how
                                        // nine of twenty models came to be held as two or
                                        // three different uploads (FUTURE_WORK #151).
                                        let source = crate::daemon::HfSource {
                                            repo_id: gossip.repo_id.clone(),
                                            filename: gossip.filename.clone(),
                                        };
                                        if !crate::model::canonical::origin_names_model(&source, &mid) {
                                            tracing::debug!(
                                                model = %mid,
                                                filename = %gossip.filename,
                                                publisher = %gossip.publisher,
                                                "HfSourceGossip names a file that is not this model — dropping"
                                            );
                                            continue;
                                        }
                                        if shared_state.note_origin_claim(&mid, source) {
                                            tracing::info!(
                                                model = %mid,
                                                repo = %gossip.repo_id,
                                                filename = %gossip.filename,
                                                publisher = %gossip.publisher,
                                                "Heard of an upload of this model"
                                            );
                                            // Wake the AutoShardManager so it evaluates promptly
                                            shared_state.models.auto_manage_notify.notify_one();
                                        }
                                    }
                                    SwarmMessage::ShardDownloadProgress(progress) => {
                                        // SEC: Verify sender matches claimed node_id
                                        if let Some(ref sender) = authenticated_sender {
                                            if sender != &progress.node_id {
                                                tracing::warn!(
                                                    claimed = %progress.node_id,
                                                    actual = %sender,
                                                    "ShardDownloadProgress sender mismatch — dropping"
                                                );
                                                continue;
                                            }
                                        } else {
                                            tracing::debug!("Dropping unauthenticated ShardDownloadProgress");
                                            continue;
                                        }
                                        // Update peer download state in shared state
                                        let local_nid = shared_state.identity.node_id();
                                        if progress.node_id != *local_nid {
                                            if progress_claims_the_peer_holds_it(&progress) {
                                                // Download finished — remove from download tracking.
                                                // A peer sitting at 100% has NOT finished: it is
                                                // verifying, and stays visible as a download until
                                                // it says `Complete`. `cleanup_stale_peer_shard_downloads`
                                                // in health/monitor.rs sweeps one whose pct stops moving,
                                                // so a failed verify cannot leave the entry pinned.
                                                if let Some(mut entry) = shared_state.models.peer_shard_downloads.get_mut(&progress.shard_id) {
                                                    entry.retain(|(nid, _)| *nid != progress.node_id);
                                                }
                                                // Register the peer as a shard holder now
                                                // (the ShardAnnounce gossip will also arrive,
                                                //  but this gives immediate consistency)
                                                shared_state.model_registry
                                                    .record_shard_holder(progress.shard_id.clone(), progress.node_id.clone());
                                                // Wake auto-manage — peer completed a download, rarity changed
                                                shared_state.models.auto_manage_notify.notify_one();
                                            } else {
                                                // Update or insert download progress.
                                                // Cap the per-shard list to avoid unbounded growth when
                                                // many peers race to download a popular shard — each access
                                                // of this Vec is linear, so uncapped growth creates an
                                                // O(n) scan on every gossip message. When full, evict the
                                                // highest-progress entry: near-complete peers self-remove
                                                // via the completion path above as soon as their hash check
                                                // passes, so preemptively evicting them costs little. The
                                                // in-progress peers with lower pct carry the more useful
                                                // operational signal and stay visible.
                                                const MAX_PEER_DOWNLOADS_PER_SHARD: usize = 64;
                                                let mut entry = shared_state.models.peer_shard_downloads.entry(progress.shard_id.clone()).or_default();
                                                if let Some(pos) = entry.iter().position(|(nid, _)| *nid == progress.node_id) {
                                                    entry[pos].1 = progress.progress_pct;
                                                } else {
                                                    if entry.len() >= MAX_PEER_DOWNLOADS_PER_SHARD {
                                                        if let Some((max_pos, _)) = entry
                                                            .iter()
                                                            .enumerate()
                                                            .max_by_key(|(_, (_, pct))| *pct)
                                                        {
                                                            entry.swap_remove(max_pos);
                                                        }
                                                    }
                                                    entry.push((progress.node_id.clone(), progress.progress_pct));
                                                }
                                            }
                                            tracing::debug!(
                                                node = %progress.node_id,
                                                model = %progress.shard_id.model_id,
                                                shard = progress.shard_id.index,
                                                pct = progress.progress_pct,
                                                state = %progress.state,
                                                "Peer shard download progress"
                                            );
                                        }
                                    }
                                    // Health pings: update sender's load and respond with pong
                                    SwarmMessage::HealthPing { nonce, node_id: Some(sender_id), active_request_count, .. } => {
                                        // SEC: Verify sender matches the health ping's node_id
                                        if let Some(ref sender) = authenticated_sender {
                                            if sender != &sender_id {
                                                tracing::warn!(
                                                    sender = %sender,
                                                    claimed = %sender_id,
                                                    "Health ping rejected: sender mismatch"
                                                );
                                                continue;
                                            }
                                        } else {
                                            tracing::debug!("Dropping unauthenticated HealthPing");
                                            continue;
                                        }
                                        // Update the sender's active request count in peer_registry
                                        if let Some(mut peer) = shared_state.peer_registry.get_mut(&sender_id) {
                                            peer.active_request_count = active_request_count;
                                            peer.last_seen = chrono::Utc::now();
                                        }

                                        // Respond with a pong containing our own load
                                        let ts = crate::types::unix_now_secs();
                                        let our_load = shared_state.active_inference_load();
                                        let our_id = Some(shared_state.identity.node_id().clone());
                                        let pong = SwarmMessage::HealthPong {
                                            nonce,
                                            timestamp: ts,
                                            node_id: our_id,
                                            active_request_count: our_load,
                                        };
                                        // Unicast pong to the pinger instead of broadcasting O(N²)
                                        // try_send so a saturated network_tx
                                        // (large tensor transfer in flight) can't
                                        // block the dispatch loop. A missed pong
                                        // recovers next health-monitor tick.
                                        //
                                        // The ping reached us over the gossipsub mesh, which
                                        // relays it from peers we hold no direct connection to.
                                        // The pong goes back over request_response, which does
                                        // not relay HealthPong (`is_relay_eligible` refuses it),
                                        // so a departed-but-still-gossiping peer would otherwise
                                        // get an undeliverable send every 30s forever. Resolve
                                        // through the liveness oracle, not `peer_id_map`, which
                                        // survives disconnects by design.
                                        match shared_state.resolve_connected_peer_id_bytes(&sender_id) {
                                            Some(peer_bytes) => {
                                                if let Err(e) = network_tx.try_send(NetworkCommand::SendDirectMessage {
                                                    target_peer_bytes: peer_bytes,
                                                    message: pong,
                                                    delivery_request_id: None,
                                                }) {
                                                    tracing::debug!(error = %e, "Dropping HealthPong: network_tx busy");
                                                }
                                            }
                                            // Connected, but no PeerId mapping yet — broadcast so
                                            // the pinger still learns our load. Requires an active
                                            // connection, so this cannot become the 30s loop above.
                                            None if shared_state.connected_node_ids.contains(&sender_id) => {
                                                if let Err(e) = network_tx.try_send(NetworkCommand::Broadcast(pong)) {
                                                    tracing::debug!(error = %e, "Dropping HealthPong broadcast: network_tx busy");
                                                }
                                            }
                                            None => {
                                                tracing::trace!(
                                                    peer = %sender_id,
                                                    "Skipping HealthPong — ping arrived via gossip mesh but peer is not connected"
                                                );
                                            }
                                        }
                                    }
                                    // Health pongs: update the sender's load in peer_registry
                                    SwarmMessage::HealthPong { node_id: Some(sender_id), active_request_count, nonce, .. } => {
                                        // SEC: Verify sender matches the health pong's node_id
                                        if let Some(ref sender) = authenticated_sender {
                                            if sender != &sender_id {
                                                continue;
                                            }
                                        } else {
                                            tracing::debug!("Dropping unauthenticated HealthPong");
                                            continue;
                                        }
                                        // The round trip we just completed IS a
                                        // latency measurement, and it was being
                                        // thrown away. `latency_ms` was written from
                                        // exactly one other place — an occasional
                                        // rr_ping/PEX exchange — so what the dashboard
                                        // and `/api/admin/peers` present as a peer's
                                        // latency was an artefact of whenever that last
                                        // happened, `None` for peers it never happened
                                        // to, and never refreshed. Observed 2026-08-05:
                                        // two of three connected peers read `lat=None`
                                        // after 47 minutes of healthy two-way traffic.
                                        //
                                        // Not merely cosmetic: `tp_max_latency_ms`
                                        // admits peers to a tensor-parallel group on
                                        // this number.
                                        //
                                        // Only the CURRENT nonce counts. A pong echoing
                                        // an older one arrived after the next ping went
                                        // out, so measuring it against the newer send
                                        // time would report a far-too-small RTT.
                                        let rtt_ms = {
                                            let guard = shared_state.last_health_ping.lock();
                                            match *guard {
                                                Some((sent_nonce, sent_at)) if sent_nonce == nonce => {
                                                    Some(sent_at.elapsed().as_millis().min(u32::MAX as u128) as u32)
                                                }
                                                _ => None,
                                            }
                                        };
                                        let known = if let Some(mut peer) = shared_state.peer_registry.get_mut(&sender_id) {
                                            peer.active_request_count = active_request_count;
                                            peer.last_seen = chrono::Utc::now();
                                            if let Some(rtt) = rtt_ms {
                                                peer.latency_ms = Some(rtt);
                                            }
                                            true
                                        } else {
                                            false
                                        };
                                        // After the guard drops (gotcha #10): the
                                        // sample also prices the peer until a
                                        // forward to it is timed (#616).
                                        if let (true, Some(rtt)) = (known, rtt_ms) {
                                            shared_state.note_exchange_round_trip(&sender_id, rtt);
                                        }
                                    }
                                    // Ephemeral key exchange for forward secrecy
                                    SwarmMessage::EphemeralKeyExchange(exchange) => {
                                        // SEC: Verify transport-authenticated sender matches exchange.node_id.
                                        // The Noise protocol authenticates the transport, so we trust the PeerId→NodeId
                                        // mapping. This prevents a peer from injecting ephemeral keys for another node.
                                        if let Some(ref sender) = authenticated_sender {
                                            if sender != &exchange.node_id {
                                                tracing::warn!(
                                                    sender = %sender,
                                                    claimed = %exchange.node_id,
                                                    "Ephemeral key exchange rejected: sender mismatch"
                                                );
                                                continue;
                                            }
                                        } else {
                                            tracing::debug!("Dropping unauthenticated EphemeralKeyExchange");
                                            continue;
                                        }
                                        let sm = shared_state.session_manager.clone();
                                        let our_id = shared_state.identity.node_id().clone();
                                        if exchange.node_id == our_id {
                                            // Ignore our own broadcast
                                        } else if exchange.is_initiator {
                                            // Peer wants to re-key: accept and reply.
                                            //
                                            // The new key takes effect here only
                                            // for a peer that will never confirm
                                            // it. One that will is answered with
                                            // the key parked: our reply can be
                                            // lost, and a key only this end holds
                                            // breaks every forward that peer sends
                                            // us until a repair handshake runs.
                                            let adopt = if shared_state.peer_advertises_feature(
                                                &exchange.node_id,
                                                swarmllm_types::node::features::SESSION_KEY_CONFIRM,
                                            ) {
                                                crate::crypto::session::KeyAdoption::OnConfirmation
                                            } else {
                                                crate::crypto::session::KeyAdoption::Immediately
                                            };
                                            let response_pub = sm.accept_ephemeral_exchange(
                                                &exchange.node_id,
                                                &exchange.ephemeral_pubkey,
                                                adopt,
                                            );
                                            let reply = SwarmMessage::EphemeralKeyExchange(EphemeralKeyExchange {
                                                session_id: exchange.session_id,
                                                node_id: our_id,
                                                ephemeral_pubkey: response_pub,
                                                is_initiator: false,
                                            });
                                            // Send reply directly to the initiator (not broadcast)
                                            // to prevent other peers from intercepting the ephemeral key.
                                            // Direct-only: EphemeralKeyExchange is not relay-eligible,
                                            // so a target we no longer hold a connection to can only
                                            // be dropped by the send path.
                                            let target = shared_state
                                                .resolve_connected_peer_id_bytes(&exchange.node_id);
                                            if let Some(target_bytes) = target {
                                                // try_send to keep the dispatch
                                                // loop from blocking on a saturated
                                                // network_tx. A dropped key reply
                                                // re-runs on the next exchange.
                                                if let Err(e) = network_tx.try_send(NetworkCommand::SendDirectMessage {
                                                    target_peer_bytes: target_bytes,
                                                    message: reply,
                                                    delivery_request_id: None,
                                                }) {
                                                    tracing::warn!(error = %e, "Dropping ephemeral key reply: network_tx busy");
                                                }
                                            } else {
                                                tracing::debug!(
                                                    node_id = %exchange.node_id,
                                                    "Cannot reply to ephemeral key exchange — peer not connected or no PeerId mapping"
                                                );
                                            }
                                        } else {
                                            // Response to our initiation: complete
                                            // the exchange, then tell the peer we
                                            // have the key. It derived the same key
                                            // before answering and — if it is a
                                            // build that waits — will not seal with
                                            // it until this opens, so skipping the
                                            // confirmation leaves it on the old key
                                            // until the grace window closes.
                                            let sealed = sm.complete_ephemeral_session(
                                                &exchange.node_id,
                                                &exchange.ephemeral_pubkey,
                                            );
                                            if let Some(sealed) = sealed {
                                                let target = shared_state
                                                    .resolve_connected_peer_id_bytes(
                                                        &exchange.node_id,
                                                    );
                                                if let Some(target_bytes) = target {
                                                    let confirm = SwarmMessage::SessionKeyConfirm(
                                                        crate::types::SessionKeyConfirm {
                                                            session_id: exchange.session_id,
                                                            node_id: our_id,
                                                            sealed,
                                                        },
                                                    );
                                                    if let Err(e) = network_tx.try_send(
                                                        NetworkCommand::SendDirectMessage {
                                                            target_peer_bytes: target_bytes,
                                                            message: confirm,
                                                            delivery_request_id: None,
                                                        },
                                                    ) {
                                                        tracing::warn!(
                                                            error = %e,
                                                            peer = %exchange.node_id,
                                                            "Dropping session key confirmation: network_tx busy"
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    // The other end of an exchange we initiated
                                    // proving it installed the new key. Opening it
                                    // is the whole message — `open` adopts the key
                                    // it was sealed with.
                                    SwarmMessage::SessionKeyConfirm(confirm) => {
                                        let Some(ref sender) = authenticated_sender else {
                                            tracing::debug!(
                                                "Dropping unauthenticated SessionKeyConfirm"
                                            );
                                            continue;
                                        };
                                        if sender != &confirm.node_id {
                                            tracing::warn!(
                                                sender = %sender,
                                                claimed = %confirm.node_id,
                                                "Session key confirmation rejected: sender mismatch"
                                            );
                                            continue;
                                        }
                                        let marker = crate::crypto::session::SESSION_CONFIRM_MARKER;
                                        match shared_state.session_manager.open(
                                            &confirm.node_id,
                                            &confirm.sealed,
                                            marker,
                                        ) {
                                            Ok(plaintext) if plaintext == marker => {
                                                tracing::debug!(
                                                    peer = %confirm.node_id,
                                                    session_id = %confirm.session_id,
                                                    "Session key confirmed by the peer"
                                                );
                                            }
                                            Ok(_) => {
                                                tracing::warn!(
                                                    peer = %confirm.node_id,
                                                    "Session key confirmation opened but did not carry the marker"
                                                );
                                            }
                                            Err(e) => {
                                                // `open` has already armed a repair
                                                // handshake; nothing more to do but
                                                // say which message failed.
                                                tracing::debug!(
                                                    peer = %confirm.node_id,
                                                    error = %e,
                                                    "Session key confirmation did not open"
                                                );
                                            }
                                        }
                                    }
                                    // Tensor-parallel AllReduce: collect partial from a TP rank
                                    SwarmMessage::TpAllReduceRequest(req) => {
                                        if let Some(ref sender) = authenticated_sender {
                                            if !shared_state.peer_registry.contains_key(sender) {
                                                tracing::warn!(sender = %sender, "TpAllReduceRequest from unknown peer — dropping");
                                                continue;
                                            }
                                        } else {
                                            continue;
                                        }
                                        if req.tp_size < 2 || req.tp_size as usize > 32 {
                                            tracing::warn!(tp_size = req.tp_size, "TpAllReduceRequest tp_size out of range [2,32] — dropping");
                                            continue;
                                        }
                                        let key = (req.request_id, req.layer_idx);
                                        let tp_size = req.tp_size;
                                        let ss = shared_state.clone();
                                        let ntx = network_tx.clone();

                                        // Extract sender peer bytes from the request context
                                        // (embedded by NetworkManager when receiving the rr request)
                                        let sender_peer = req.sender_peer_bytes.clone();

                                        // Cap check: reject when key is new AND we're at the
                                        // limit. The contains_key + len check + entry().or_insert
                                        // sequence below is NOT atomic across multiple
                                        // dispatch_network_messages tasks, but only this single
                                        // task touches pending_tp_partials inserts on the
                                        // dispatch side, so the visible window is one iteration.
                                        // If this loop is ever parallelised, restructure with
                                        // entry-first to keep the cap exact.
                                        if !ss.pending_tp_partials.contains_key(&key)
                                            && ss.pending_tp_partials.len() >= MAX_PENDING_TP_PARTIALS
                                        {
                                            tracing::warn!(capacity = MAX_PENDING_TP_PARTIALS, "pending_tp_partials full — dropping TpAllReduceRequest");
                                            continue;
                                        }

                                        let all_arrived = {
                                            let mut entry = ss.pending_tp_partials
                                                .entry(key)
                                                .or_insert_with(|| TpAllReduceCollector::new(tp_size));
                                            entry.insert(req, sender_peer)
                                        };

                                        if all_arrived {
                                            // All partials collected — reduce and respond
                                            tokio::spawn(async move {
                                                let collector = ss.pending_tp_partials.remove(&key);
                                                if let Some((_, collector)) = collector {
                                                    match collector.reduce_sum() {
                                                        Ok((reduced_data, shape)) => {
                                                            let resp = crate::types::TpAllReduceResponse {
                                                                request_id: key.0,
                                                                layer_idx: key.1,
                                                                reduced_data,
                                                                shape,
                                                            };
                                                            // Deliver to local registry (coordinator is also a TP rank)
                                                            ss.allreduce_registry.deliver(resp.clone());
                                                            // Unicast response to each remote TP participant (not broadcast)
                                                            for peer_bytes in collector.sender_peers.iter().flatten() {
                                                                let _ = ntx.send(NetworkCommand::SendAllReduceResponse {
                                                                    target_peer_bytes: peer_bytes.clone(),
                                                                    response: resp.clone(),
                                                                }).await;
                                                            }
                                                        }
                                                        Err(e) => {
                                                            tracing::warn!(
                                                                error = %e,
                                                                request_id = %key.0,
                                                                layer_idx = key.1,
                                                                "AllReduce sum failed"
                                                            );
                                                        }
                                                    }
                                                }
                                            });
                                        }
                                    }
                                    // Tensor-parallel AllReduce response: deliver to waiting pipeline
                                    SwarmMessage::TpAllReduceResponse(resp) => {
                                        match authenticated_sender {
                                            Some(ref sender) => {
                                                if !shared_state.peer_registry.contains_key(sender) {
                                                    tracing::warn!(sender = %sender, "TpAllReduceResponse from unknown peer — dropping");
                                                    continue;
                                                }
                                            }
                                            None => {
                                                tracing::warn!(msg_type = "TpAllReduceResponse", "message from unauthenticated peer — dropping");
                                                continue;
                                            }
                                        }
                                        let delivered = shared_state.allreduce_registry.deliver(resp.clone());
                                        tracing::debug!(
                                            request_id = %resp.request_id,
                                            layer_idx = resp.layer_idx,
                                            reduced_bytes = resp.reduced_data.len(),
                                            delivered,
                                            "AllReduce response received"
                                        );
                                    }
                                    SwarmMessage::TpRingChunk(chunk) => {
                                        // Ring AllReduce chunk: route to the allreduce registry
                                        match authenticated_sender {
                                            Some(ref sender) => {
                                                if !shared_state.peer_registry.contains_key(sender) {
                                                    tracing::warn!(sender = %sender, "TpRingChunk from unknown peer — dropping");
                                                    continue;
                                                }
                                            }
                                            None => {
                                                tracing::warn!(msg_type = "TpRingChunk", "message from unauthenticated peer — dropping");
                                                continue;
                                            }
                                        }
                                        let delivered = shared_state.ring_chunk_registry.deliver(
                                            chunk.request_id,
                                            chunk.layer_idx,
                                            chunk.step,
                                            chunk.chunk_data.clone(),
                                        );
                                        tracing::debug!(
                                            request_id = %chunk.request_id,
                                            layer_idx = chunk.layer_idx,
                                            step = chunk.step,
                                            chunk_idx = chunk.chunk_idx,
                                            is_allgather = chunk.is_allgather,
                                            delivered,
                                            "Ring AllReduce chunk received"
                                        );
                                    }
                                    // Regional shard summaries: no longer sent (2026-10-15,
                                    // #91) and read by nothing — a node counts its region's
                                    // holders from the holder records it has. Older nodes
                                    // still send them, so the variant still decodes.
                                    SwarmMessage::RegionShardSummary(_) => {}

                                    // Model demand gossip (Phase 18)
                                    SwarmMessage::ModelDemandGossip(demand) => {
                                        // Authenticate sender
                                        match &authenticated_sender {
                                            Some(sender) if *sender != demand.publisher => {
                                                tracing::warn!(sender = %sender, claimed = %demand.publisher, "ModelDemandGossip sender mismatch — dropping");
                                                continue;
                                            }
                                            None => {
                                                tracing::debug!("Dropping unauthenticated ModelDemandGossip");
                                                continue;
                                            }
                                            Some(_) => {} // Sender matches publisher — proceed
                                        }
                                        if demand.region.len() > 8 || demand.model_id.0.len() > 256 {
                                            continue;
                                        }
                                        let now_ms = crate::types::unix_now_ms();
                                        if !gossip_timestamp_fresh(demand.timestamp_ms, now_ms, "ModelDemandGossip") {
                                            continue;
                                        }
                                        // SEC: reject NaN/Inf from peer-supplied f64. Without this,
                                        // a single gossiped `decayed_rate: NaN` poisons the EMA
                                        // blend permanently for that (model, region) pair —
                                        // every subsequent `*existing * 0.8 + NaN * 0.2` stays NaN
                                        // until restart, corrupting auto-manage replication scoring.
                                        if !demand.decayed_rate.is_finite() {
                                            tracing::warn!(
                                                model = %demand.model_id,
                                                region = %demand.region,
                                                rate = demand.decayed_rate,
                                                "ModelDemandGossip non-finite decayed_rate — dropping"
                                            );
                                            continue;
                                        }
                                        // The publisher's latest rate is kept and the mean
                                        // of the fresh ones blended in by elapsed time, so
                                        // the region's figure does not depend on how often
                                        // publishers repeat themselves (#91 (2m)).
                                        let Some(new_rate) = shared_state.note_region_demand_heard(
                                            &demand.model_id,
                                            &demand.region,
                                            &demand.publisher,
                                            demand.decayed_rate,
                                            now_ms,
                                        ) else {
                                            continue;
                                        };
                                        tracing::debug!(
                                            model = %demand.model_id,
                                            region = %demand.region,
                                            decayed_rate = demand.decayed_rate,
                                            blended_rate = new_rate,
                                            "ModelDemandGossip processed"
                                        );
                                    }

                                    // R130: cross-pool wishlist gossip. Publisher's top-K
                                    // wishlist entries; receivers blend the foreign interest
                                    // into their own wishlist score as a soft boost.
                                    SwarmMessage::WishlistAnnouncement(announce) => {
                                        match &authenticated_sender {
                                            Some(sender) if *sender != announce.publisher => {
                                                tracing::warn!(
                                                    sender = %sender,
                                                    claimed = %announce.publisher,
                                                    "WishlistAnnouncement sender mismatch — dropping"
                                                );
                                                continue;
                                            }
                                            None => {
                                                tracing::debug!("Dropping unauthenticated WishlistAnnouncement");
                                                continue;
                                            }
                                            Some(_) => {}
                                        }
                                        // Skip self-announces — own wishlist already in `state.models.wishlist`.
                                        if announce.publisher == *shared_state.identity.node_id() {
                                            continue;
                                        }
                                        if announce.entries.len() > MAX_WISHLIST_ANNOUNCE_ENTRIES {
                                            tracing::warn!(
                                                publisher = %announce.publisher,
                                                entries = announce.entries.len(),
                                                max = MAX_WISHLIST_ANNOUNCE_ENTRIES,
                                                "WishlistAnnouncement exceeds entry cap — dropping"
                                            );
                                            continue;
                                        }
                                        let now_ms = crate::types::unix_now_ms();
                                        if !gossip_timestamp_fresh(announce.timestamp_ms, now_ms, "WishlistAnnouncement") {
                                            continue;
                                        }
                                        let foreign = &shared_state.models.foreign_wishlist;
                                        let pre_existing = announce.entries.iter().any(|e| {
                                            foreign.contains_key(&(announce.publisher.clone(), e.model_id.clone()))
                                        });
                                        if !pre_existing && foreign.len() >= crate::daemon::state::MAX_FOREIGN_WISHLIST_ENTRIES {
                                            tracing::debug!("foreign_wishlist at cap, dropping new WishlistAnnouncement");
                                            continue;
                                        }
                                        let entries_pairs: Vec<(crate::types::ModelId, u32)> = announce
                                            .entries
                                            .iter()
                                            .map(|e| (e.model_id.clone(), e.score))
                                            .collect();
                                        let (added, removed) = shared_state.models.apply_wishlist_announcement(
                                            announce.publisher.clone(),
                                            &entries_pairs,
                                            announce.timestamp_ms,
                                        );
                                        tracing::debug!(
                                            publisher = %announce.publisher,
                                            entries = announce.entries.len(),
                                            added,
                                            removed,
                                            "WishlistAnnouncement processed"
                                        );
                                    }

                                    // R134: inter-pool model availability. Pool owners opt in to
                                    // advertise which model_ids their pool can serve. Receivers
                                    // cache as a discovery signal — surfaces in the admin REST
                                    // surface as "Pool X also serves Y". Does NOT change routing.
                                    SwarmMessage::PoolModelAvailability(announce) => {
                                        use ed25519_dalek::Verifier;
                                        match &authenticated_sender {
                                            Some(sender) if *sender != announce.pool_id => {
                                                tracing::warn!(
                                                    sender = %sender,
                                                    claimed = %announce.pool_id,
                                                    "PoolModelAvailability sender mismatch — dropping"
                                                );
                                                continue;
                                            }
                                            None => {
                                                tracing::debug!("Dropping unauthenticated PoolModelAvailability");
                                                continue;
                                            }
                                            Some(_) => {}
                                        }
                                        if announce.pool_id == *shared_state.identity.node_id() {
                                            // Self-announce; nothing to learn.
                                            continue;
                                        }
                                        if announce.model_ids.len() > MAX_POOL_MODEL_ANNOUNCE_ENTRIES {
                                            tracing::warn!(
                                                pool = %announce.pool_id,
                                                count = announce.model_ids.len(),
                                                "PoolModelAvailability exceeds cap — dropping"
                                            );
                                            continue;
                                        }
                                        let now_ms = crate::types::unix_now_ms();
                                        if !gossip_timestamp_fresh(announce.timestamp_ms, now_ms, "PoolModelAvailability") {
                                            continue;
                                        }
                                        let owner_key = match ed25519_dalek::VerifyingKey::from_bytes(&announce.pool_id.0) {
                                            Ok(k) => k,
                                            Err(_) => {
                                                tracing::warn!(pool = %announce.pool_id, "Invalid pool owner key in PoolModelAvailability");
                                                continue;
                                            }
                                        };
                                        let payload = crate::pool::crypto::pool_model_availability_payload(
                                            &announce.pool_id,
                                            &announce.model_ids,
                                            announce.timestamp_ms,
                                        );
                                        let sig_bytes: &[u8; 64] = match announce.owner_signature.as_slice().try_into() {
                                            Ok(b) => b,
                                            Err(_) => {
                                                tracing::warn!(pool = %announce.pool_id, "Invalid signature length in PoolModelAvailability");
                                                continue;
                                            }
                                        };
                                        let sig = ed25519_dalek::Signature::from_bytes(sig_bytes);
                                        if owner_key.verify(&payload, &sig).is_err() {
                                            tracing::warn!(pool = %announce.pool_id, "Invalid owner signature in PoolModelAvailability");
                                            continue;
                                        }

                                        // R135 sec follow-up: enforce the k-anonymity floor on RECEIVE,
                                        // not just on PUBLISH. A malicious operator can disable the
                                        // floor on their own publisher; the receive-side check makes
                                        // ingestion conservative regardless. We can only check when
                                        // we've already received the foreign pool's PoolState via the
                                        // separate StateGossip channel — if we haven't, accept the
                                        // announcement (the next state gossip will confirm or refute
                                        // membership before any routing decisions actually fire).
                                        let local_min_members =
                                            shared_state.cfg().pool.share_model_catalog_min_members;
                                        if local_min_members > 1 {
                                            if let Some(ps_entry) =
                                                shared_state.credits.pool_registry.get(&announce.pool_id)
                                            {
                                                let cached_count = ps_entry.value().members.len();
                                                if (cached_count as u32) < local_min_members {
                                                    tracing::warn!(
                                                        pool = %announce.pool_id,
                                                        members = cached_count,
                                                        floor = local_min_members,
                                                        "PoolModelAvailability rejected: cached pool size below local k-anonymity floor"
                                                    );
                                                    continue;
                                                }
                                            }
                                        }

                                        shared_state.credits.apply_pool_model_availability(
                                            &announce.pool_id,
                                            &announce.model_ids,
                                            announce.timestamp_ms,
                                            now_ms,
                                            FOREIGN_POOL_CATALOG_MAX_AGE_MS,
                                            MAX_FOREIGN_POOL_CATALOG_ENTRIES,
                                        );
                                        tracing::debug!(
                                            pool = %announce.pool_id,
                                            entries = announce.model_ids.len(),
                                            "PoolModelAvailability processed"
                                        );
                                    }

                                    // Item 8 Phase 1: cross-node prefix-cache announcement.
                                    // Each peer broadcasts the BLAKE3 chained-hash list of
                                    // its locally-cached prompt-prefix blocks for `model_id`.
                                    // We update the local index so Phase 2's KV-fetch path
                                    // can ask "who has this block hash?" and pick a peer.
                                    SwarmMessage::PrefixCacheAnnounce(announce) => {
                                        match &authenticated_sender {
                                            Some(sender) if *sender != announce.node_id => {
                                                tracing::warn!(
                                                    sender = %sender,
                                                    claimed = %announce.node_id,
                                                    "PrefixCacheAnnounce sender mismatch — dropping"
                                                );
                                                continue;
                                            }
                                            None => {
                                                tracing::debug!("Dropping unauthenticated PrefixCacheAnnounce");
                                                continue;
                                            }
                                            Some(_) => {}
                                        }
                                        // Drop self-announces — local cache hits are served
                                        // from the in-process PrefixCache directly.
                                        if announce.node_id == *shared_state.identity.node_id() {
                                            continue;
                                        }
                                        if announce.blocks.len() > MAX_BLOCKS_PER_ANNOUNCE {
                                            tracing::warn!(
                                                node_id = %announce.node_id,
                                                blocks = announce.blocks.len(),
                                                max = MAX_BLOCKS_PER_ANNOUNCE,
                                                "PrefixCacheAnnounce exceeds block limit — dropping"
                                            );
                                            continue;
                                        }
                                        if announce.model_id.0.len() > 256 {
                                            tracing::warn!(
                                                node_id = %announce.node_id,
                                                "PrefixCacheAnnounce oversized model_id — dropping"
                                            );
                                            continue;
                                        }
                                        let block_hashes: Vec<[u8; 32]> = announce
                                            .blocks
                                            .iter()
                                            .map(|b| b.block_hash)
                                            .collect();
                                        let blocks_count = block_hashes.len();
                                        let (added, removed) = shared_state.models.replace_peer_prefix_blocks(
                                            announce.node_id.clone(),
                                            announce.model_id.clone(),
                                            block_hashes,
                                        );
                                        tracing::debug!(
                                            node_id = %announce.node_id,
                                            model = %announce.model_id,
                                            blocks = blocks_count,
                                            added,
                                            removed,
                                            "DIAG: PrefixCacheAnnounce indexed"
                                        );
                                    }

                                    // SEC (R105): explicitly reject HealthPing/Pong with
                                    // missing node_id rather than silently swallowing
                                    // them via the generic catch-all. The Some(node_id)
                                    // arms above carry the authenticated-sender check;
                                    // a peer sending node_id: None bypasses both the
                                    // pong path and any log signal. Surface so it's
                                    // observable.
                                    SwarmMessage::HealthPing { node_id: None, .. }
                                    | SwarmMessage::HealthPong { node_id: None, .. } => {
                                        tracing::debug!(
                                            "Dropping HealthPing/Pong with missing node_id"
                                        );
                                    }
                                    // A coordinator asking for tokens of a reply this node
                                    // streamed that never reached it (gotcha #438). Answered
                                    // only to the peer the reply was for, from what was
                                    // retained; see `state::retained_replies`.
                                    SwarmMessage::ResendTokens(ask) => {
                                        let Some(ref sender) = authenticated_sender else {
                                            tracing::debug!("Dropping unauthenticated ResendTokens");
                                            continue;
                                        };
                                        let Some(asker_bytes) = shared_state
                                            .peer_id_map
                                            .get(sender)
                                            .map(|r| r.value().clone())
                                        else {
                                            tracing::debug!(sender = %sender, "ResendTokens from a peer with no known peer id — dropping");
                                            continue;
                                        };
                                        use crate::daemon::state::retained_replies::ResendOutcome;
                                        match shared_state.retained_replies.resend(
                                            ask.request_id,
                                            ask.from_token_id,
                                            ask.to_token_id,
                                            &asker_bytes,
                                        ) {
                                            ResendOutcome::Send { tokens, terminal } => {
                                                tracing::info!(
                                                    request_id = %ask.request_id,
                                                    sender = %sender,
                                                    from = ask.from_token_id,
                                                    to = ask.to_token_id,
                                                    resending = tokens.len(),
                                                    with_terminal = terminal.is_some(),
                                                    "DIAG: resending tokens the coordinator never received"
                                                );
                                                let ntx = network_tx.clone();
                                                tokio::spawn(async move {
                                                    for token in tokens.into_iter().chain(terminal.map(|t| *t)) {
                                                        if ntx
                                                            .send(NetworkCommand::SendStreamingToken {
                                                                target_peer_bytes: asker_bytes.clone(),
                                                                token,
                                                            })
                                                            .await
                                                            .is_err()
                                                        {
                                                            break;
                                                        }
                                                    }
                                                });
                                            }
                                            refused => {
                                                tracing::info!(
                                                    request_id = %ask.request_id,
                                                    sender = %sender,
                                                    ?refused,
                                                    "ResendTokens refused"
                                                );
                                            }
                                        }
                                    }
                                    // A requester's guesses for a split this node leads for it
                                    // (#318). Taken only from the peer that handed the reply
                                    // over, only while it runs; see `state::requester_guesses`.
                                    SwarmMessage::RequesterGuesses(window) => {
                                        let Some(ref sender) = authenticated_sender else {
                                            tracing::debug!("Dropping unauthenticated RequesterGuesses");
                                            continue;
                                        };
                                        let Some(sender_bytes) = shared_state
                                            .peer_id_map
                                            .get(sender)
                                            .map(|r| r.value().clone())
                                        else {
                                            tracing::debug!(sender = %sender, "RequesterGuesses from a peer with no known peer id — dropping");
                                            continue;
                                        };
                                        let request_id = window.request_id;
                                        use crate::daemon::state::requester_guesses::Offer;
                                        match shared_state
                                            .requester_guesses
                                            .offer_from(&sender_bytes, window)
                                        {
                                            Offer::Taken | Offer::Stale => {}
                                            Offer::Refused(why) => {
                                                tracing::debug!(
                                                    request_id = %request_id,
                                                    sender = %sender,
                                                    why,
                                                    "RequesterGuesses refused"
                                                );
                                            }
                                        }
                                    }
                                    // Cross-node inference cancellation. Originator broadcasts
                                    // this when the local request flips its cancel flag (or the
                                    // SSE client hangs up); receiver aborts the matching
                                    // remote-generate decode so the worker stops streaming
                                    // wasted tokens back.
                                    SwarmMessage::CancelInference(cancel) => {
                                        let Some(canceller) = authenticated_sender.as_ref() else {
                                            tracing::debug!("Dropping unauthenticated CancelInference");
                                            continue;
                                        };
                                        end_request_here(
                                            shared_state,
                                            &network_tx,
                                            canceller,
                                            transport,
                                            cancel.request_id,
                                            None,
                                        )
                                        .await;
                                    }
                                    // A split's reply is over (#433 (3)): its owner asks
                                    // this node to keep the conversation, then end the
                                    // request as a cancel does — the same checks, the
                                    // same release, with the store first.
                                    SwarmMessage::KeepReply(keep) => {
                                        let Some(canceller) = authenticated_sender.as_ref() else {
                                            tracing::debug!("Dropping unauthenticated KeepReply");
                                            continue;
                                        };
                                        let request_id = keep.request_id;
                                        end_request_here(
                                            shared_state,
                                            &network_tx,
                                            canceller,
                                            transport,
                                            request_id,
                                            Some(keep),
                                        )
                                        .await;
                                    }
                                    // A segment's answer to a keep this node sent at a
                                    // reply's end (#433 (3)): point to point, believed
                                    // only of this node's own plan, for a keep it is
                                    // still waiting on.
                                    SwarmMessage::ReplyKept(answer)
                                        if transport == crate::types::MessageTransport::Direct =>
                                    {
                                        if let Some(from) = authenticated_sender.as_ref() {
                                            crate::inference::pipeline::note_reply_kept(
                                                from,
                                                answer.request_id,
                                                answer.layer_range,
                                                answer.blocks,
                                            );
                                        }
                                    }
                                    // Other messages handled by NetworkManager
                                    _ => {}
                                }
                            }
                            None => break,
                        }
                    }
                }
    }
}

/// Install the capability `heard_before_known` holds for `sender` (#405) when
/// its registry entry has none and it is NOT connected here — a relayed
/// origin's blank entry, filed since the capability was gossiped. A connected
/// computer sends its own at Identify, and a held recording installed first
/// would have that refused as older (security review 2026-11-17), so its held
/// copy is dropped; an entry that already has one drops it too.
fn install_capability_heard_before_known(
    shared_state: &SharedState,
    heard_before_known: &mut crate::daemon::state::swarm_use::HeardBeforeKnown,
    sender: &crate::types::NodeId,
) {
    if !heard_before_known.holds(sender) {
        return;
    }
    if shared_state.connected_node_ids.contains(sender) {
        heard_before_known.forget(sender);
        return;
    }
    let Some(mut entry) = shared_state.peer_registry.get_mut(sender) else {
        return;
    };
    let held = heard_before_known.take(sender, std::time::Instant::now());
    if entry.capability.is_none() {
        if let Some(cap) = held {
            tracing::debug!(
                peer = %sender,
                version = %cap.version,
                "Installed the capability a computer gossiped before this node knew it (#405)"
            );
            shared_state.note_stated_room(sender, &cap);
            entry.capability = Some(crate::api::admin::capability_as_kept(cap));
            // Installed now, so heard no earlier than now (#484) — later than
            // it arrived, which only ever withholds a credit.
            shared_state.note_capability_installed(sender);
        }
    }
}

/// The most parts a capability may list. A node of this release sends none
/// (`types::PartsNotListed`, #91 (2j)); a v0.3.297 or v0.3.298 node held its
/// copy to this bound, and past it [`capability_fits`] drops the WHOLE
/// capability.
pub(crate) const MAX_HOSTED_SHARDS_IN_CAP: usize = 1024;

/// Is a peer's capability within what this node takes? Its lists are capped
/// before anything iterates them: each `observed_latencies` entry is merged
/// into a shared map (`merge_peer_segment_latency`), so an uncapped list is
/// memory growth from one message — the ShardAnnounce / PrefixCacheAnnounce
/// pattern (512 / 1024). `hosted_shards` is only counted as it is decoded,
/// never kept, but a 100k-entry list would still cost the decode. Asked by
/// the dispatcher's `NodeCapabilityUpdate` arm, and by the network manager
/// before it holds one that arrived ahead of its sender's Identify
/// (`network::manager::before_identify`).
///
/// `resident_layers` and its ranges too (security review 2026-11-13): each
/// entry is iterated by the planner and re-serialized into every dashboard's
/// peer list (`serialize_peer_to_json`, the WebSocket's `peer_list` on each
/// connect and change), so a 100k-range list was megabytes a frame per viewer.
/// A node lists one entry per loaded model and a few ranges each.
///
/// `models_served` too (#452): every entry is looked up by every prune and
/// download pass (`auto_manage::unused`), so it is held to
/// `ModelServed::MOST_ENTRIES` and each id to `MAX_MODEL_ID_BYTES`.
pub(crate) fn capability_fits(cap: &crate::types::NodeCapability) -> bool {
    const MAX_OBSERVED_LATENCIES: usize = 256;
    const MAX_RESIDENT_MODELS_IN_CAP: usize = 256;
    const MAX_RESIDENT_RANGES_IN_CAP: usize = 1024;
    // A reader keeps 32 (`keep_rtt_minima_bounded`, #540); a list past this
    // is no build's and costs its decode.
    const MAX_RTT_MINIMA_IN_CAP: usize = 256;
    cap.observed_latencies.len() <= MAX_OBSERVED_LATENCIES
        && cap.rtt_minima.len() <= MAX_RTT_MINIMA_IN_CAP
        && cap.hosted_shards.arrived() <= MAX_HOSTED_SHARDS_IN_CAP
        && cap.resident_layers.len() <= MAX_RESIDENT_MODELS_IN_CAP
        && cap
            .resident_layers
            .iter()
            .map(|r| r.ranges.len())
            .try_fold(0usize, |sum, n| {
                sum.checked_add(n)
                    .filter(|total| *total <= MAX_RESIDENT_RANGES_IN_CAP)
            })
            .is_some()
        && cap.models_served.as_ref().is_none_or(|served| {
            served.len() <= crate::types::ModelServed::MOST_ENTRIES
                && served.iter().all(|m| {
                    m.model_id.len() <= crate::daemon::state::manifest_sync::MAX_MODEL_ID_BYTES
                })
        })
}

mod hand_offs_running;
pub(crate) mod layer_forward;
mod manifest_sync;
mod prompt_admission;
pub(crate) mod remote_generate;
mod vision;

/// End a request served here, at the word of the computer that owns it
/// (#512): abort what runs of it here, release its caches, and — the reply
/// being over — tell its coordinator how long this hop held its steps (#427).
/// `keep`, a finished split reply's keep (#433 (3)), stores the conversation
/// before the release; the two arms share this so a keep ends a request
/// exactly as a cancel does.
async fn end_request_here(
    shared_state: &Arc<SharedState>,
    network_tx: &mpsc::Sender<NetworkCommand>,
    canceller: &crate::types::NodeId,
    transport: crate::types::MessageTransport,
    request_id: uuid::Uuid,
    keep: Option<swarmllm_types::KeepReply>,
) {
    // Which message ended it, in every line below: a refused keep reads as one.
    let what = if keep.is_some() {
        "KeepReply"
    } else {
        "CancelInference"
    };
    // Only the computer that owns the conversation may end it
    // here (#512): a hand-off's originator, a split's
    // coordinator. Another computer of the same chain sees the
    // request id on the wire and must not be able to stop the
    // reply or drop its cache.
    let originator_asked = shared_state
        .inbound_generate_aborts
        .get(&request_id)
        .map(|entry| {
            crate::network::transport::node_id_of_peer_bytes(&entry.1)
                .is_some_and(|originator| originator == *canceller)
        });
    let coordinator =
        shared_state
            .request_owners
            .cancel_from(&request_id, canceller, std::time::Instant::now());
    // Nothing of this request is served here: no hand-off, no forward on
    // record. A coordinator releases every computer it PLANNED, so one that
    // only answered its up-front admission question — which keys nothing by
    // the request id — hears the end too (the Proxmox node logged ten such
    // warnings on 2026-12-17, each after one admission answer). There is
    // nothing to end and nothing at stake; only a cancel naming a conversation
    // that IS served here, from the wrong computer, is worth a warning.
    if originator_asked.is_none()
        && coordinator == crate::daemon::state::request_owners::CancelFrom::Unknown
    {
        tracing::debug!(
            %request_id,
            sender = %canceller,
            what,
            "a request's end for a conversation not served here — nothing to end"
        );
        return;
    }
    if !cancel_is_the_owners(originator_asked, coordinator) {
        tracing::warn!(
            %request_id,
            sender = %canceller,
            ?coordinator,
            what,
            "a request's end from a computer that does not own it — ignored"
        );
        return;
    }
    shared_state.request_owners.forget(&request_id);
    let mut aborted_something = false;
    if let Some((_, (abort, _))) = shared_state.inbound_generate_aborts.remove(&request_id) {
        tracing::info!(
            %request_id,
            sender = %canceller,
            what,
            "a request's end: aborting inbound remote-generate"
        );
        abort.abort();
        aborted_something = true;
    }
    // The segment-forward sibling. Until this existed, a
    // coordinator that had given up on a segment told us so and
    // we ignored it: the handler found no remote-generate,
    // logged "no in-flight decode", and we computed the whole
    // abandoned prefill anyway while every other request queued
    // behind it.
    let forwards = shared_state.abort_inbound_forwards(&request_id);
    if forwards > 0 {
        tracing::info!(
            %request_id,
            sender = %canceller,
            forwards,
            what,
            "a request's end: abandoning inbound segment forward"
        );
        aborted_something = true;
    }
    if !aborted_something {
        tracing::debug!(
            %request_id,
            what,
            "a request's end: nothing in flight for request"
        );
    }
    // Also reach the worker directly. Two
    // cases need this beyond the abort
    // handle above:
    //   - a LayerForward already dispatched
    //     to the worker has no abort handle — the
    //     coordinator simply stopped
    //     waiting, and without this the
    //     worker computes a reply nobody
    //     will read;
    //   - the abort fires between the
    //     worker receiving the request and
    //     the daemon-side future being
    //     dropped.
    // Idempotent on the worker side.
    // A keep is honoured only from the split's recorded coordinator — the
    // computer whose forwards' keys this node bound (#433 (4)); a hand-off's
    // originator ends the request as a cancel. Else a peer that opened a
    // hand-off under a live split's request id could have that conversation
    // stored under keys bound to ITSELF (the security review, 2026-12-15).
    match keep.filter(|_| coordinator == crate::daemon::state::request_owners::CancelFrom::Owner) {
        Some(keep) => keep_reply_for_its_owner(shared_state, network_tx, canceller, keep).await,
        None => {
            shared_state
                .model_process_pool
                .cancel_request(request_id)
                .await;
        }
    }
    // The reply is over: a chain hop tells its
    // coordinator how long it held the request's
    // steps (#427). Asked by its own cancel, never gossip;
    // the network manager answers only the
    // coordinator the steps were held for.
    if transport == crate::types::MessageTransport::Direct {
        let _ = network_tx.try_send(NetworkCommand::ReportHopTimings {
            request_id,
            by: canceller.clone(),
        });
    }
}

/// Keep a finished split reply for the computer that owns it (#433 (3)): sent
/// to the workers now — bounded, inline as a cancel's fan-out is (#74) — and
/// each range's answer sent back to the owner from a task of its own, so the
/// dispatch loop never waits for a copy. A keep naming more keys than a keep
/// carries, or blocks of no tokens, is a cancel.
async fn keep_reply_for_its_owner(
    shared_state: &Arc<SharedState>,
    network_tx: &mpsc::Sender<NetworkCommand>,
    owner: &crate::types::NodeId,
    keep: swarmllm_types::KeepReply,
) {
    let request_id = keep.request_id;
    if keep.block_tokens == 0 || keep.keys.len() > swarmllm_types::KeepReply::MOST_KEYS {
        tracing::warn!(
            %request_id,
            owner = %owner,
            keys = keep.keys.len(),
            "a reply's keep this node cannot take — released as a cancel"
        );
        shared_state
            .model_process_pool
            .cancel_request(request_id)
            .await;
        return;
    }
    // Bound to the owner, the sender its forwards' keys were bound to (#433 (4)).
    let mut keys = keep.keys;
    crate::inference::pipeline::bind_keys_to_sender(owner, &mut keys);
    let answers = shared_state
        .model_process_pool
        .keep_reply(request_id, keep.block_tokens, keys)
        .await;
    let state = shared_state.clone();
    let network_tx = network_tx.clone();
    let owner = owner.clone();
    tokio::spawn(async move {
        let kept = answers.await;
        let Some(target_peer_bytes) = state.resolve_peer_id_bytes(&owner) else {
            return;
        };
        for (layer_range, blocks) in kept {
            let _ = network_tx.try_send(NetworkCommand::SendDirectMessage {
                target_peer_bytes: target_peer_bytes.clone(),
                message: SwarmMessage::ReplyKept(swarmllm_types::ReplyKept {
                    request_id,
                    layer_range,
                    blocks,
                }),
                delivery_request_id: None,
            });
        }
    });
}

/// Whether a `CancelInference` comes from the computer that owns the
/// conversation it names (#512) — the one answer the cancel arm asks before it
/// stops anything. `originator_asked`: a hand-off decoding here for that id,
/// and whether its originator sent the cancel; `coordinator`: what the
/// sender is to the conversation's first admitted forward (a hand-off is
/// recorded there too, so its end-of-request release still drops the cache
/// after the decode ends, #238). A conversation this node holds no record of
/// is not ended on anyone's say-so: nothing of it was admitted here.
fn cancel_is_the_owners(
    originator_asked: Option<bool>,
    coordinator: crate::daemon::state::request_owners::CancelFrom,
) -> bool {
    use crate::daemon::state::request_owners::CancelFrom;
    coordinator == CancelFrom::Owner
        || (originator_asked == Some(true) && coordinator != CancelFrom::NotTheOwner)
}

#[cfg(test)]
mod cancel_owner_tests {
    use super::cancel_is_the_owners;
    use crate::daemon::state::request_owners::CancelFrom;

    #[test]
    fn only_the_conversations_owner_may_cancel_it_here() {
        // A split's coordinator, and a hand-off's originator, end it.
        assert!(cancel_is_the_owners(None, CancelFrom::Owner));
        assert!(cancel_is_the_owners(Some(true), CancelFrom::Owner));
        assert!(cancel_is_the_owners(Some(true), CancelFrom::Unknown));
        // A hand-off opened under a live split's request id by another
        // computer does not make its originator that conversation's owner
        // (the security review of #433 (4), 2026-12-15).
        assert!(!cancel_is_the_owners(Some(true), CancelFrom::NotTheOwner));
        // Another computer of the chain that learned the request id does not.
        assert!(!cancel_is_the_owners(None, CancelFrom::NotTheOwner));
        assert!(!cancel_is_the_owners(Some(false), CancelFrom::NotTheOwner));
        // Nor does anyone for a conversation never admitted here.
        assert!(!cancel_is_the_owners(None, CancelFrom::Unknown));
        assert!(!cancel_is_the_owners(Some(false), CancelFrom::Unknown));
    }
}

#[cfg(test)]
mod capability_fits_tests {
    use super::{
        blocks_for_the_announce, capability_fits, MAX_BLOCKS_PER_ANNOUNCE, MAX_HOSTED_SHARDS_IN_CAP,
    };

    fn resident(ranges: usize) -> swarmllm_types::ResidentModelLayers {
        swarmllm_types::ResidentModelLayers {
            model_id: "m".to_string(),
            layers: 1,
            ranges: (0..ranges)
                .map(|i| swarmllm_types::ResidentLayerRange {
                    start: i as u32,
                    end: i as u32 + 1,
                    releasable_layers: 0,
                    card_layers: None,
                })
                .collect(),
            decode_us_per_layer: None,
            card_layers: None,
            gives_way: None,
            card_free_at_load_mb: None,
            on_processor_because: None,
            expert_banks: None,
        }
    }

    /// A peer's loaded-layer list is held to what a node could list — one
    /// entry a loaded model, a few ranges each — before the planner iterates
    /// it or a dashboard is sent it (security review 2026-11-13).
    #[test]
    fn a_capability_listing_more_loaded_ranges_than_a_node_could_is_refused() {
        let mut cap: crate::types::NodeCapability = serde_json::from_value(serde_json::json!({
            "node_id": vec![0u8; 32],
            "gpu": null,
            "ram_total_mb": 8192u64,
            "ram_available_mb": 4096u64,
            "disk_available_mb": 100000u64,
            "bandwidth_mbps": 100.0f32,
            "hosted_shards": [],
            "max_contribution": "Moderate",
            "uptime_seconds": 100u64,
            "version": "0.3.284-alpha"
        }))
        .expect("a bare capability");
        cap.resident_layers = vec![resident(8); 12];
        assert!(capability_fits(&cap), "an ordinary node's list");
        cap.resident_layers = vec![resident(1025)];
        assert!(!capability_fits(&cap), "too many ranges in one entry");
        cap.resident_layers = vec![resident(600), resident(600)];
        assert!(!capability_fits(&cap), "too many ranges across entries");
        cap.resident_layers = vec![resident(0); 257];
        assert!(!capability_fits(&cap), "too many entries");
    }

    /// A node whose saved prompts hold more blocks than an announce may carry
    /// sends one every receiver takes, keeping each prompt's OPENING (its
    /// shallowest blocks, matched longest-prefix first); within the bound the
    /// list goes as it is. Red with `blocks_for_the_announce` returning its
    /// input: 1,500 blocks, over the receiver's 1,024.
    #[test]
    fn saved_prompts_past_an_announces_bound_are_announced_by_their_openings() {
        let block = |prompt: u8, depth: u32| crate::types::PrefixBlockEntry {
            block_hash: *blake3::hash(&[&[prompt][..], &depth.to_le_bytes()].concat()).as_bytes(),
            token_count: (depth + 1) * 64,
        };
        // Three saved prompts of 500 blocks each (32,000 tokens), distinct chains.
        let blocks: Vec<_> = (0..3u8)
            .flat_map(|p| (0..500).map(move |d| block(p, d)))
            .collect();
        assert!(blocks.len() > MAX_BLOCKS_PER_ANNOUNCE);
        let announced = blocks_for_the_announce(blocks.clone());
        assert_eq!(
            announced.len(),
            MAX_BLOCKS_PER_ANNOUNCE,
            "every receiver takes it"
        );
        for p in 0..3u8 {
            let mut kept: Vec<u32> = (0..500)
                .map(|d| block(p, d))
                .filter(|b| announced.contains(b))
                .map(|b| b.token_count)
                .collect();
            kept.sort_unstable();
            let unbroken: Vec<u32> = (1..=kept.len() as u32).map(|d| d * 64).collect();
            assert_eq!(
                kept, unbroken,
                "prompt {p} keeps an unbroken run from its start"
            );
            assert!(
                kept.len() >= 340,
                "prompt {p} keeps its share: {} blocks",
                kept.len()
            );
        }
        let few: Vec<_> = (0..100).map(|d| block(7, 99 - d)).collect();
        assert_eq!(
            blocks_for_the_announce(few.clone()),
            few,
            "within the bound: as it is"
        );
    }

    /// #91 (2j): the parts list a v0.3.298 peer still puts in its capability
    /// is counted against the bound it held itself to — 1,024 taken, one more
    /// refused — and kept by nobody: what this node passes on (the capability
    /// it holds, re-serialized) lists none.
    #[test]
    fn a_peers_capability_parts_list_is_only_counted() {
        let with_parts = |n: u32| -> crate::types::NodeCapability {
            serde_json::from_value(serde_json::json!({
                "node_id": vec![0u8; 32],
                "gpu": null,
                "ram_total_mb": 8192u64,
                "ram_available_mb": 4096u64,
                "disk_available_mb": 100000u64,
                "bandwidth_mbps": 100.0f32,
                "hosted_shards": (0..n)
                    .map(|i| serde_json::json!({"model_id": "big", "index": i}))
                    .collect::<Vec<_>>(),
                "max_contribution": "Moderate",
                "uptime_seconds": 100u64,
                "version": "0.3.298-alpha"
            }))
            .expect("a v0.3.298 capability")
        };
        let at_bound = with_parts(MAX_HOSTED_SHARDS_IN_CAP as u32);
        assert_eq!(at_bound.hosted_shards.arrived(), MAX_HOSTED_SHARDS_IN_CAP);
        assert!(capability_fits(&at_bound), "what a v0.3.298 node sends");
        assert!(
            !capability_fits(&with_parts(MAX_HOSTED_SHARDS_IN_CAP as u32 + 1)),
            "past the bound the whole capability is refused"
        );
        let passed_on = serde_json::to_value(&at_bound).expect("serializes");
        assert_eq!(passed_on["hosted_shards"], serde_json::json!([]));
    }

    /// The models a peer says it holds and serves (#452) are looked up by
    /// every prune pass: held to what a node could list, each id bounded.
    #[test]
    fn a_capability_listing_more_served_models_than_a_node_could_is_refused() {
        let mut cap: crate::types::NodeCapability = serde_json::from_value(serde_json::json!({
            "node_id": vec![0u8; 32],
            "gpu": null,
            "ram_total_mb": 8192u64,
            "ram_available_mb": 4096u64,
            "disk_available_mb": 100000u64,
            "bandwidth_mbps": 100.0f32,
            "hosted_shards": [],
            "max_contribution": "Moderate",
            "uptime_seconds": 100u64,
            "version": "0.3.288-alpha"
        }))
        .expect("a bare capability");
        assert!(cap.models_served.is_none(), "an older build's capability");
        assert!(capability_fits(&cap));
        let served = |id: String| swarmllm_types::ModelServed {
            model_id: id,
            held_since: 86_400,
            served: 0,
            gave_back_unused: 0,
            served_since: 0,
        };
        cap.models_served = Some(vec![served("m".into()); 40]);
        assert!(capability_fits(&cap), "an ordinary node's list");
        cap.models_served = Some(vec![
            served("m".into());
            swarmllm_types::ModelServed::MOST_ENTRIES + 1
        ]);
        assert!(!capability_fits(&cap), "too many entries");
        cap.models_served = Some(vec![served("m".repeat(257))]);
        assert!(!capability_fits(&cap), "an id longer than any model's");
    }
}

#[cfg(test)]
mod shard_download_progress_tests {
    use super::progress_claims_the_peer_holds_it;
    use crate::types::{DownloadState, ModelId, NodeId, ShardDownloadProgress, ShardId};

    fn progress(state: DownloadState, pct: u32) -> ShardDownloadProgress {
        ShardDownloadProgress {
            node_id: NodeId([7u8; 32]),
            shard_id: ShardId {
                model_id: ModelId("tinyllama-1.1b-chat-v1.0.q4-k-m".to_string()),
                index: 1,
            },
            progress_pct: pct,
            state,
        }
    }

    /// **The regression this exists for.** A shard whose bytes have all arrived
    /// is not a shard the peer holds — the BLAKE3 check has not run. The sender
    /// broadcasts `Downloading` at `pct == 100` unconditionally, so reading
    /// 100% as completion records a holder for every download that then fails
    /// verification, and the peer's own next announce retracts it. That
    /// reinstatement loop was measured at 3039 events over 9 days on the live
    /// node and is what hands the scheduler peers that go silent.
    #[test]
    fn a_download_at_one_hundred_percent_is_not_yet_a_holder_claim() {
        assert!(
            !progress_claims_the_peer_holds_it(&progress(DownloadState::Downloading, 100)),
            "bytes transferred is not the same as hash verified — BEP 3 sends `have` only after the check"
        );
    }

    /// The other half: a genuine post-verify completion MUST still register,
    /// or nothing this node learns from gossip ever becomes routable promptly.
    #[test]
    fn a_verified_completion_is_a_holder_claim() {
        assert!(progress_claims_the_peer_holds_it(&progress(
            DownloadState::Complete,
            100
        )));
    }

    /// `Complete` is the assertion, not the percentage. A peer that reports
    /// completion with a stale counter still holds the shard.
    #[test]
    fn completion_is_decided_by_state_not_percentage() {
        assert!(progress_claims_the_peer_holds_it(&progress(
            DownloadState::Complete,
            0
        )));
        for pct in [0, 50, 99] {
            assert!(
                !progress_claims_the_peer_holds_it(&progress(DownloadState::Downloading, pct)),
                "an in-flight download at {pct}% must never claim holding"
            );
        }
    }
}

#[cfg(test)]
mod contribution_limits_tests {
    use super::{max_concurrent_forwards, max_forwards_per_peer, MAX_CONCURRENT_FORWARDS_MAX};
    use swarmllm_types::ContributionMode;

    /// **A node must not be swamped with other people's work beyond what its
    /// owner agreed to give.** This was a flat 64 concurrent forwards on every
    /// node — and `Minimal` is the DEFAULT — so a stock home machine accepted 64
    /// simultaneous model steps from the swarm.
    #[test]
    fn peer_work_is_bounded_by_the_contribution_level() {
        let min = max_concurrent_forwards(&ContributionMode::Minimal);
        let mod_ = max_concurrent_forwards(&ContributionMode::Moderate);
        let max = max_concurrent_forwards(&ContributionMode::Maximum);

        assert!(
            min < mod_ && mod_ < max,
            "more contribution must mean more accepted work, got {min}/{mod_}/{max}"
        );
        assert_eq!(
            max, MAX_CONCURRENT_FORWARDS_MAX,
            "an explicit offer keeps the old ceiling"
        );
        assert!(
            min <= 8,
            "the DEFAULT must not let a home machine be swamped, got {min}"
        );
    }

    /// The point of the per-peer cap is that ONE peer cannot take everything.
    /// It has to stay strictly below the total at every level, or it stops
    /// being a cap at all.
    #[test]
    fn one_peer_can_never_take_the_whole_budget() {
        for c in [
            ContributionMode::Minimal,
            ContributionMode::Moderate,
            ContributionMode::Maximum,
        ] {
            let total = max_concurrent_forwards(&c);
            let per_peer = max_forwards_per_peer(&c);
            assert!(
                per_peer < total,
                "{c:?}: one peer ({per_peer}) must not be able to take the whole \
                 budget ({total})"
            );
            assert!(
                per_peer >= 4,
                "{c:?}: below 4 a tensor-parallel group cannot progress, got {per_peer}"
            );
        }
    }
}

#[cfg(test)]
mod rejected_manifest_tests {
    use crate::model::manifest::{note_manifest_rejection, RejectionKey, REJECTED_MANIFESTS};
    use crate::types::ModelId;

    fn fresh(name: &str) -> ModelId {
        // Each test uses its own model id: the suppression map is a process-wide
        // static, so sharing an id across tests would make them order-dependent.
        REJECTED_MANIFESTS.retain(|k, _| match k {
            RejectionKey::Manifest { model, .. } | RejectionKey::ShardHash { model, .. } => {
                model.0 != name
            }
            RejectionKey::NoRoom => true,
        });
        ModelId(name.to_string())
    }

    /// Terser than spelling the variant out at every assertion.
    fn manifest(m: &ModelId, h: u8) -> RejectionKey {
        RejectionKey::Manifest {
            model: m.clone(),
            manifest_hash: [h; 32],
        }
    }

    /// A contradicted SHARD hash is rate-limited too, and that arm matters
    /// more than the manifest one: it fires once per shard, so an 8-shard model
    /// re-gossiped every 30 s produced 16-28 WARN lines a minute, indefinitely,
    /// about a disagreement handled correctly the first time (measured live
    /// 2026-08-29, ~10% of the whole log).
    #[test]
    fn a_repeated_shard_hash_rejection_is_suppressed() {
        let m = fresh("shard-hash-repeats");
        let k = |shard| RejectionKey::ShardHash {
            model: m.clone(),
            shard,
            claimed: [3u8; 32],
        };
        assert_eq!(note_manifest_rejection(k(0)), Some(0));
        assert_eq!(
            note_manifest_rejection(k(0)),
            None,
            "the repeat is the flood"
        );

        // Each shard is its own key: eight shards of one model are eight
        // distinct disagreements and each deserves one line, which is why the
        // key is not just the model.
        assert_eq!(note_manifest_rejection(k(1)), Some(0));
    }

    /// A manifest rejection and a shard rejection must not silence each other.
    /// They share one map, so a key collision would make the manifest arm go
    /// quiet because a shard happened to be reported first.
    #[test]
    fn manifest_and_shard_rejections_do_not_collide() {
        let m = fresh("no-collision");
        assert_eq!(note_manifest_rejection(manifest(&m, 5)), Some(0));
        assert_eq!(
            note_manifest_rejection(RejectionKey::ShardHash {
                model: m.clone(),
                shard: 0,
                claimed: [5u8; 32],
            }),
            Some(0),
            "same model and same bytes, but a different KIND of rejection"
        );
    }

    /// The first rejection is always reported — silence on a genuinely new
    /// contradiction would hide the thing this line exists to surface.
    #[test]
    fn the_first_rejection_is_logged() {
        let m = fresh("first-is-logged");
        assert_eq!(note_manifest_rejection(manifest(&m, 7)), Some(0));
    }

    /// The repeats are what produced 4709 lines. Same model, same hash, same
    /// condition — report it once, then stay quiet inside the window.
    #[test]
    fn identical_repeats_are_suppressed() {
        let m = fresh("repeats-suppressed");
        assert_eq!(note_manifest_rejection(manifest(&m, 1)), Some(0));
        for _ in 0..200 {
            assert_eq!(
                note_manifest_rejection(manifest(&m, 1)),
                None,
                "an identical rejection inside the window must not log again"
            );
        }
    }

    /// The self-correcting property, and the reason the key includes the hash:
    /// a publisher that fixes its copy sends a DIFFERENT manifest, which must
    /// be reported (and verified) rather than inheriting the old verdict.
    #[test]
    fn a_different_manifest_from_the_same_model_is_reported() {
        let m = fresh("different-hash-reported");
        assert_eq!(note_manifest_rejection(manifest(&m, 1)), Some(0));
        assert_eq!(note_manifest_rejection(manifest(&m, 1)), None);
        assert_eq!(
            note_manifest_rejection(manifest(&m, 2)),
            Some(0),
            "a changed manifest hash must never inherit the previous verdict"
        );
    }

    /// Two models contradicting at once are two separate conditions; one must
    /// not silence the other.
    #[test]
    fn one_model_does_not_silence_another() {
        let a = fresh("model-a-independent");
        let b = fresh("model-b-independent");
        assert_eq!(note_manifest_rejection(manifest(&a, 9)), Some(0));
        assert_eq!(note_manifest_rejection(manifest(&a, 9)), None);
        assert_eq!(note_manifest_rejection(manifest(&b, 9)), Some(0));
    }
}

#[cfg(test)]
mod inbound_forward_slot_tests {
    use super::{InboundForwardSlot, PeerWork, PeerWorkSlot, StreamWorkSlot, SwarmUse};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;

    fn test_state() -> Arc<crate::daemon::SharedState> {
        use crate::identity::Identity;
        use crate::inference::executor::ModelExecutor;
        use crate::storage::db::Database;
        use tokio::sync::Mutex;

        let temp = tempfile::tempdir().unwrap();
        let db = Database::open(temp.path()).unwrap();
        let (state, _, _) = crate::daemon::SharedState::new(
            crate::config::Config::default(),
            Identity::generate(),
            db,
            Arc::new(Mutex::new(ModelExecutor::new())),
            None,
        );
        state
    }

    fn peer() -> crate::types::NodeId {
        crate::types::NodeId([7u8; 32])
    }

    /// `CancelInference` aborts the task serving an inbound segment — the
    /// ordinary "the coordinator gave up" signal, sent on every failover,
    /// standby takeover and timeout. The decrement used to be a plain statement
    /// after the await, so an abort skipped it, and the sweep
    /// (`retain(|_, v| v.load() > 0)`) removes entries that reach ZERO and
    /// cannot repair one stuck above it. `max_forwards_per_peer` floors at 4,
    /// so four aborts from one peer refused everything it sent afterwards for
    /// the rest of the daemon's uptime — and a NodeId is stable, so
    /// reconnecting did not clear it.
    #[tokio::test]
    async fn an_aborted_forward_gives_back_its_per_peer_slot() {
        let state = test_state();
        let counts: Arc<dashmap::DashMap<crate::types::NodeId, AtomicUsize>> =
            Arc::new(dashmap::DashMap::new());
        counts.insert(peer(), AtomicUsize::new(1));

        let slot_counts = counts.clone();
        let slot_state = state.clone();
        let handle = tokio::spawn(async move {
            let _slot = InboundForwardSlot {
                _peer_work: PeerWork::Own {
                    _slot: PeerWorkSlot {
                        counts: slot_counts,
                        peer: peer(),
                    },
                },
                state: slot_state,
                request_id: uuid::Uuid::new_v4(),
                finished: Arc::new(AtomicBool::new(false)),
            };
            // Stands in for a forward that never finishes on its own.
            std::future::pending::<()>().await;
        });

        tokio::task::yield_now().await;
        handle.abort();
        let _ = handle.await;
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }

        assert!(
            counts.get(&peer()).is_none(),
            "an aborted forward must release its slot — four that do not \
             permanently wedge every later forward from that peer"
        );
    }

    /// The ordinary finish must behave the same way, and must not decrement
    /// somebody else's peer.
    #[tokio::test]
    async fn a_finished_forward_releases_only_its_own_peer() {
        let state = test_state();
        let counts: Arc<dashmap::DashMap<crate::types::NodeId, AtomicUsize>> =
            Arc::new(dashmap::DashMap::new());
        counts.insert(peer(), AtomicUsize::new(2));
        let other = crate::types::NodeId([9u8; 32]);
        counts.insert(other.clone(), AtomicUsize::new(1));

        {
            let _slot = InboundForwardSlot {
                _peer_work: PeerWork::Own {
                    _slot: PeerWorkSlot {
                        counts: counts.clone(),
                        peer: peer(),
                    },
                },
                state,
                request_id: uuid::Uuid::new_v4(),
                finished: Arc::new(AtomicBool::new(false)),
            };
        }

        assert_eq!(
            counts.get(&peer()).map(|c| c.load(Ordering::Relaxed)),
            Some(1),
            "one of this peer's two in-flight forwards finished"
        );
        assert_eq!(
            counts.get(&other).map(|c| c.load(Ordering::Relaxed)),
            Some(1),
            "another peer's count must be untouched"
        );
    }

    /// A request that has not started yet may not take the slots that running
    /// requests' next steps need (#123): a quarter of the node's slots, at least
    /// one, stays free for them, at every contribution level.
    #[test]
    fn a_new_request_leaves_a_reserve_for_running_ones() {
        let admits = |available, total| {
            super::admits_a_new_request(available, total, None, &SwarmUse::Allowed).is_ok()
        };
        // Minimal: 8 slots, 2 kept.
        assert!(admits(8, 8));
        assert!(admits(3, 8));
        assert!(
            !admits(2, 8),
            "the last two slots are for requests already running"
        );
        assert!(!admits(0, 8));
        // Moderate: 24, 6 kept. Maximum: 64, 16 kept.
        assert!(admits(7, 24));
        assert!(!admits(6, 24));
        assert!(admits(17, 64));
        assert!(!admits(16, 64));
        // A tiny node still keeps one.
        assert!(admits(2, 2));
        assert!(!admits(1, 2));
    }

    fn a_forward(sequence_num: u32) -> crate::types::LayerForward {
        crate::types::LayerForward {
            request_id: uuid::Uuid::new_v4(),
            sequence_num,
            index_pos: 0,
            activations: vec![4, 2, 4, 2],
            format: crate::types::TensorFormat::FP32,
            model_id: crate::types::ModelId("m".into()),
            layer_range: (0, 8),
            tp_meta: None,
            vision_embeddings: None,
            chain: Vec::new(),
            sender_peer_bytes: None,
            requester_node_id: None,
            pre_embedded: false,
            generated_ids: Vec::new(),
            adapter_id: None,
            draft_tokens: Vec::new(),
            spec_logits_requested: false,
            spec_walk_at_tail: false,
            rows_may_skip: false,
            coupling_seed: None,
            stream_seq: None,
            truncate_kv_to: None,
            prompt_cache: None,
            chunk_meta: None,
            sampling: None,
            prompt_span: None,
            image_spans: Vec::new(),
            draft_parents: Vec::new(),
            draft_tree_from: None,
            stream_lookahead: None,
            block_rows_wanted: None,
            stream_branch: None,
            flow_walk: None,
            fresh_slice: false,
        }
    }

    /// #277, #440 and #444: on a metered connection, while this computer cools
    /// down, or while an update drains it, a peer's NEW request is refused
    /// however free the node is — told
    /// why, in the words the coordinator reads as "this peer cannot serve,
    /// re-plan elsewhere" — while the next step of a request already running
    /// here is still served.
    #[test]
    fn a_held_back_node_refuses_new_work_and_lets_running_work_finish() {
        use super::{admit_own_forward, admits_a_new_request, ForwardRefused, PeerWorkHold};
        for (hold, refused, says) in [
            (
                PeerWorkHold::Metered,
                ForwardRefused::ConnectionMetered,
                "metered",
            ),
            (
                PeerWorkHold::Heat {
                    stops_running: false,
                },
                ForwardRefused::Cooling,
                "cooling down",
            ),
            (
                PeerWorkHold::Updating,
                ForwardRefused::Updating,
                "restart into an update",
            ),
        ] {
            assert_eq!(
                admits_a_new_request(8, 8, Some(hold), &SwarmUse::Allowed),
                Err(refused.clone()),
                "every slot free, and still no new request"
            );
            let counts: super::PeerWorkCounts = Arc::new(dashmap::DashMap::new());
            let permits = Arc::new(tokio::sync::Semaphore::new(8));
            let admit = |forward: &crate::types::LayerForward, hold: Option<PeerWorkHold>| {
                admit_own_forward(
                    forward,
                    PeerWorkSlot::try_take(&counts, &peer(), 4),
                    &permits,
                    8,
                    hold,
                    || SwarmUse::Allowed,
                )
                .map(|_| ())
            };
            assert_eq!(
                admit(&a_forward(0), Some(hold)),
                Err(refused.clone()),
                "a prompt pass starts a request"
            );
            assert_eq!(
                admit(&a_forward(0), None),
                Ok(()),
                "not held back, it is served"
            );
            assert_eq!(
                admit(&a_forward(7), Some(hold)),
                Ok(()),
                "a request already running here goes on"
            );
            assert!(counts.get(&peer()).is_none(), "a refusal holds no slot");
            let told = refused.refusal();
            assert!(told.contains(says), "{told}");
            assert_eq!(told, super::hold_refusal(hold), "one wording per reason");
            assert!(
                crate::inference::router::message_means_peer_cannot_serve(&told),
                "the coordinator must bar this node and re-plan, not retract its parts: {told}"
            );
        }
    }

    /// #440 step 3: once a heat hold stops running work, a request already
    /// running here is refused its next step — a decode step, a tensor-
    /// parallel layer's — in the words its coordinator reads as "cannot serve,
    /// continue elsewhere", holding no slot; a new request keeps the hold's
    /// own refusal.
    #[test]
    fn a_hot_node_that_stops_running_work_refuses_a_running_requests_next_step() {
        use super::{admit_own_forward, ForwardRefused, PeerWorkHold};
        let stops = PeerWorkHold::Heat {
            stops_running: true,
        };
        let counts: super::PeerWorkCounts = Arc::new(dashmap::DashMap::new());
        let permits = Arc::new(tokio::sync::Semaphore::new(8));
        let admit = |forward: &crate::types::LayerForward, hold: Option<PeerWorkHold>| {
            admit_own_forward(
                forward,
                PeerWorkSlot::try_take(&counts, &peer(), 4),
                &permits,
                8,
                hold,
                || SwarmUse::Allowed,
            )
            .map(|_| ())
        };
        assert_eq!(
            admit(&a_forward(7), Some(stops)),
            Err(ForwardRefused::CoolingStopsRunning),
            "a running request's next step stops"
        );
        assert_eq!(
            admit(&a_forward(0), Some(stops)),
            Err(ForwardRefused::Cooling),
            "a new request is refused as before"
        );
        let mut tensor_parallel = a_forward(3);
        tensor_parallel.tp_meta = Some(crate::types::TensorParallelMeta {
            tp_rank: 1,
            tp_size: 2,
            single_layer: 0,
            phase: Default::default(),
        });
        assert_eq!(
            admit(&tensor_parallel, Some(stops)),
            Err(ForwardRefused::CoolingStopsRunning)
        );
        assert!(counts.get(&peer()).is_none(), "a refusal holds no slot");
        assert_eq!(permits.available_permits(), 8, "nor a node-wide permit");
        // The control: the same step under a hold that does not stop running
        // work, and under none, is served.
        for hold in [
            None,
            Some(PeerWorkHold::Metered),
            Some(PeerWorkHold::Heat {
                stops_running: false,
            }),
        ] {
            assert_eq!(admit(&a_forward(7), hold), Ok(()), "{hold:?}");
        }
        let told = ForwardRefused::CoolingStopsRunning.refusal();
        assert!(told.contains("cooling down"), "{told}");
        assert_ne!(told, super::heat_refusal(), "it does not say 'new work'");
        assert!(
            crate::inference::router::message_means_peer_cannot_serve(&told),
            "the coordinator must move the work, not retract this node's parts: {told}"
        );
    }

    fn a_stream_chunk(sequence_num: u32) -> crate::types::LayerForward {
        let mut forward = a_forward(sequence_num);
        forward.stream_seq = Some(0);
        forward
    }

    /// A long prompt goes in pieces, each a chunk of one stream (#171). A
    /// piece starts a request like a whole prompt pass does, so it answers the
    /// hold and the swarm-use rule; a streamed check of a reply under way does
    /// not — until a heat hold stops running work. Before 2026-11-11 the stream
    /// path asked neither: every piece was admitted here whatever the hold or
    /// the requester.
    #[test]
    fn a_prompt_piece_starts_a_request_and_a_streamed_check_continues_one() {
        use super::{admit_stream_chunk, ForwardRefused, PeerWorkHold};
        let piece = a_stream_chunk(0);
        let check = a_stream_chunk(5);
        let cool = PeerWorkHold::Heat {
            stops_running: false,
        };
        let stops = PeerWorkHold::Heat {
            stops_running: true,
        };
        let allowed = || SwarmUse::Allowed;
        assert_eq!(
            admit_stream_chunk(&piece, Some(PeerWorkHold::Metered), allowed),
            Err(ForwardRefused::ConnectionMetered)
        );
        assert_eq!(
            admit_stream_chunk(&piece, Some(cool), allowed),
            Err(ForwardRefused::Cooling)
        );
        assert_eq!(
            admit_stream_chunk(&piece, Some(PeerWorkHold::Updating), allowed),
            Err(ForwardRefused::Updating)
        );
        let shares_nothing = SwarmUse::TooFewParts { held: 0 };
        assert_eq!(
            admit_stream_chunk(&piece, None, || shares_nothing.clone()),
            Err(ForwardRefused::RequesterMayNotUseTheSwarm(
                shares_nothing.clone()
            ))
        );
        assert_eq!(admit_stream_chunk(&piece, None, allowed), Ok(()));

        let asked = std::cell::Cell::new(0);
        for hold in [
            None,
            Some(PeerWorkHold::Metered),
            Some(cool),
            Some(PeerWorkHold::Updating),
        ] {
            assert_eq!(
                admit_stream_chunk(&check, hold, || {
                    asked.set(asked.get() + 1);
                    shares_nothing.clone()
                }),
                Ok(()),
                "a check of a reply under way goes on: {hold:?}"
            );
        }
        assert_eq!(asked.get(), 0, "and its requester is not judged again");
        for chunk in [&piece, &check] {
            assert_eq!(
                admit_stream_chunk(chunk, Some(stops), allowed),
                Err(ForwardRefused::CoolingStopsRunning)
            );
        }
    }

    /// A computer that may not use the swarm (`swarm_use`) is refused every
    /// request it STARTS here — a prompt pass, a tensor-parallel layer's prompt
    /// pass, a whole-model generation — however free this node is, in the
    /// words its coordinator reads as "re-plan elsewhere"; a step of a request
    /// already running goes on, and the verdict is not even asked for it.
    #[test]
    fn a_computer_that_may_not_use_the_swarm_is_refused_the_requests_it_starts() {
        use super::{admit_own_forward, admits_a_new_request, ForwardRefused};
        let shares_nothing = SwarmUse::TooFewParts { held: 0 };
        assert_eq!(
            admits_a_new_request(8, 8, None, &shares_nothing),
            Err(ForwardRefused::RequesterMayNotUseTheSwarm(
                shares_nothing.clone()
            )),
            "every slot free, and still no request it starts"
        );
        let counts: super::PeerWorkCounts = Arc::new(dashmap::DashMap::new());
        let permits = Arc::new(tokio::sync::Semaphore::new(8));
        let asked = std::cell::Cell::new(0);
        let admit = |forward: &crate::types::LayerForward| {
            admit_own_forward(
                forward,
                PeerWorkSlot::try_take(&counts, &peer(), 4),
                &permits,
                8,
                None,
                || {
                    asked.set(asked.get() + 1);
                    shares_nothing.clone()
                },
            )
            .map(|_| ())
        };
        assert!(
            admit(&a_forward(0)).is_err(),
            "a prompt pass starts a request"
        );
        let mut tensor_parallel = a_forward(0);
        tensor_parallel.tp_meta = Some(crate::types::TensorParallelMeta {
            tp_rank: 1,
            tp_size: 2,
            single_layer: 0,
            phase: Default::default(),
        });
        assert!(
            admit(&tensor_parallel).is_err(),
            "a tensor-parallel prompt pass skips the slot rules, not the requester's standing"
        );
        assert_eq!(asked.get(), 2);
        assert_eq!(admit(&a_forward(7)), Ok(()), "a running request goes on");
        assert_eq!(asked.get(), 2, "a decode step does not ask for the verdict");
        assert!(counts.get(&peer()).is_none(), "a refusal holds no slot");
        let told = ForwardRefused::RequesterMayNotUseTheSwarm(shares_nothing).refusal();
        assert!(told.contains("Auto-Download Models"), "{told}");
        assert!(
            crate::inference::router::message_means_peer_cannot_serve(&told),
            "the coordinator must bar this node and re-plan, not retract its parts: {told}"
        );
    }

    /// One peer holds at most its limit of work, whatever kind; the limit is its
    /// own and not another peer's; and finished work gives its slot back, down
    /// to removing the entry so the map does not grow with every peer ever seen.
    #[test]
    fn a_peer_holds_at_most_its_limit_and_gets_slots_back() {
        let counts: super::PeerWorkCounts = Arc::new(dashmap::DashMap::new());
        let limit = 4;
        let mut held: Vec<PeerWorkSlot> = (0..limit)
            .map(|i| {
                PeerWorkSlot::try_take(&counts, &peer(), limit)
                    .unwrap_or_else(|| panic!("slot {i} of {limit} refused"))
            })
            .collect();
        assert!(
            PeerWorkSlot::try_take(&counts, &peer(), limit).is_none(),
            "a fifth piece of work from one peer must be refused"
        );
        assert_eq!(
            counts.get(&peer()).map(|c| c.load(Ordering::Relaxed)),
            Some(limit),
            "a refusal must not leave its increment behind"
        );
        let other = crate::types::NodeId([9u8; 32]);
        assert!(
            PeerWorkSlot::try_take(&counts, &other, limit).is_some(),
            "one peer at its limit must not refuse another"
        );

        held.pop();
        assert!(
            PeerWorkSlot::try_take(&counts, &peer(), limit).is_some(),
            "finished work gives its slot back"
        );
        held.clear();
        assert!(
            counts.get(&peer()).is_none(),
            "a peer with nothing in flight leaves no entry"
        );
    }

    fn stream_share(
        streams: &super::StreamWork,
        counts: &super::PeerWorkCounts,
        who: &crate::types::NodeId,
        request: uuid::Uuid,
        seq: u32,
        limit: usize,
    ) -> Option<StreamWorkSlot> {
        let permits = Arc::new(tokio::sync::Semaphore::new(64));
        StreamWorkSlot::try_take(
            streams,
            counts,
            who,
            (request, (14, 28), seq),
            limit,
            || permits.try_acquire_owned().ok(),
        )
        .ok()
    }

    /// The .215 gate's refusal: a stream's chunks — live ones and the ones a
    /// restart superseded, still queued — are ONE piece of the sender's work.
    /// Counted one each, the fifth chunk out from one stream was refused at
    /// the per-peer cap of 4.
    #[test]
    fn a_streams_chunks_share_one_per_peer_slot() {
        let streams: super::StreamWork = Arc::new(dashmap::DashMap::new());
        let counts: super::PeerWorkCounts = Arc::new(dashmap::DashMap::new());
        let limit = 4;
        let request = uuid::Uuid::new_v4();
        let mut chunks: Vec<StreamWorkSlot> = (0..6)
            .map(|seq| {
                stream_share(&streams, &counts, &peer(), request, seq, limit)
                    .unwrap_or_else(|| panic!("chunk {seq} of one stream refused"))
            })
            .collect();
        assert_eq!(
            counts.get(&peer()).map(|c| c.load(Ordering::Relaxed)),
            Some(1),
            "six chunks of one stream hold one slot"
        );
        // The peer's other work still has the rest of its limit.
        let others: Vec<PeerWorkSlot> = (0..limit - 1)
            .map(|_| PeerWorkSlot::try_take(&counts, &peer(), limit).unwrap())
            .collect();
        assert!(
            stream_share(&streams, &counts, &peer(), uuid::Uuid::new_v4(), 0, limit).is_none(),
            "a NEW stream past the peer's limit is refused like any work"
        );
        assert!(
            stream_share(&streams, &counts, &peer(), request, 6, limit).is_some(),
            "a stream already here keeps its place"
        );
        drop(others);
        chunks.clear();
        // The chunk taken just above was dropped at once; nothing is left.
        assert!(streams.is_empty(), "the stream's last chunk out removes it");
        assert!(counts.get(&peer()).is_none(), "and gives its slot back");
    }

    /// A stream's chunks share ONE node-wide permit too: queued chunks wait
    /// their turn and compute nothing, and one each, two busy streams filled a
    /// small node's 8 permits. A new stream finding none is refused, and the
    /// permit comes back with the stream's last chunk.
    #[test]
    fn a_streams_chunks_share_one_node_wide_permit() {
        use super::ForwardRefused;
        let streams: super::StreamWork = Arc::new(dashmap::DashMap::new());
        let counts: super::PeerWorkCounts = Arc::new(dashmap::DashMap::new());
        let permits = Arc::new(tokio::sync::Semaphore::new(1));
        let take = |request: uuid::Uuid, seq: u32| {
            StreamWorkSlot::try_take(
                &streams,
                &counts,
                &peer(),
                (request, (14, 28), seq),
                4,
                || permits.clone().try_acquire_owned().ok(),
            )
        };
        let request = uuid::Uuid::new_v4();
        let chunks: Vec<StreamWorkSlot> = (0..6).map(|seq| take(request, seq).unwrap()).collect();
        assert_eq!(permits.available_permits(), 0, "six chunks, one permit");
        assert_eq!(
            take(uuid::Uuid::new_v4(), 0).err(),
            Some(ForwardRefused::NodeFull),
            "another stream finds the node full"
        );
        assert_eq!(
            counts.get(&peer()).map(|c| c.load(Ordering::Relaxed)),
            Some(1),
            "and its refusal gave back the per-peer slot it had taken"
        );
        drop(chunks);
        assert_eq!(
            permits.available_permits(),
            1,
            "the last chunk out returns it"
        );
    }

    /// One stream holds at most its window of chunks here, so it cannot take
    /// every node-wide slot; and no peer rides another's stream.
    #[test]
    fn a_stream_is_bounded_and_belongs_to_its_sender() {
        use crate::daemon::state::forward_streams::MAX_STREAM_CHUNKS_HERE;
        let streams: super::StreamWork = Arc::new(dashmap::DashMap::new());
        let counts: super::PeerWorkCounts = Arc::new(dashmap::DashMap::new());
        let request = uuid::Uuid::new_v4();
        let held: Vec<StreamWorkSlot> = (0..MAX_STREAM_CHUNKS_HERE as u32)
            .map(|seq| stream_share(&streams, &counts, &peer(), request, seq, 4).unwrap())
            .collect();
        assert!(
            stream_share(&streams, &counts, &peer(), request, 99, 4).is_none(),
            "one past the window is refused"
        );
        let stranger = crate::types::NodeId([9u8; 32]);
        let theirs = stream_share(&streams, &counts, &stranger, request, 0, 1);
        assert!(
            theirs.is_some(),
            "the same request id from another peer is that peer's own stream"
        );
        assert_eq!(
            counts.get(&stranger).map(|c| c.load(Ordering::Relaxed)),
            Some(1),
            "and takes a slot of its own"
        );
        drop((held, theirs));
        assert!(streams.is_empty() && counts.is_empty());
    }
}

#[cfg(test)]
mod nickname_clock_tests {
    use super::*;
    use crate::identity::Identity;
    use crate::types::NicknameRecord;

    fn test_state() -> Arc<SharedState> {
        let (state, _, _) = SharedState::new(
            crate::config::Config::default(),
            Identity::generate(),
            crate::storage::db::Database::open_temp().unwrap(),
            Arc::new(tokio::sync::Mutex::new(
                crate::inference::executor::ModelExecutor::new(),
            )),
            None,
        );
        state
    }

    /// A record `id` signed, stamped `ahead_secs` from now.
    fn record_at(id: &Identity, ahead_secs: i64) -> NicknameRecord {
        let timestamp = chrono::Utc::now() + chrono::Duration::seconds(ahead_secs);
        let nickname = "fastclock".to_string();
        let payload = NicknameRecord::signing_payload(id.node_id(), &nickname, &timestamp);
        NicknameRecord {
            node_id: id.node_id().clone(),
            nickname,
            timestamp,
            signature: id.sign(&payload),
        }
    }

    /// #416: a computer whose clock is a minute fast has its name taken — it was
    /// refused at 30 s ahead — while one ten minutes ahead, one sent by another
    /// computer, and one with a broken signature are still refused.
    #[tokio::test]
    async fn a_nickname_from_a_clock_a_minute_fast_is_taken_and_one_far_ahead_is_not() {
        let state = test_state();

        let fast = Identity::generate();
        assert!(take_nickname_gossip(
            &state,
            Some(fast.node_id()),
            &record_at(&fast, 60)
        ));
        assert!(state.nickname_registry.contains_key(fast.node_id()));

        let far = Identity::generate();
        assert!(!take_nickname_gossip(
            &state,
            Some(far.node_id()),
            &record_at(&far, 600)
        ));

        let named = Identity::generate();
        let other = Identity::generate();
        assert!(!take_nickname_gossip(
            &state,
            Some(other.node_id()),
            &record_at(&named, 0)
        ));

        let mut forged = record_at(&named, 0);
        forged.nickname = "forged".into();
        assert!(!take_nickname_gossip(
            &state,
            Some(named.node_id()),
            &forged
        ));
        assert!(!state.nickname_registry.contains_key(named.node_id()));
    }
}

#[cfg(test)]
mod heard_before_known_tests {
    use super::*;
    use crate::identity::Identity;

    fn test_state() -> Arc<SharedState> {
        let (state, _, _) = SharedState::new(
            crate::config::Config::default(),
            Identity::generate(),
            crate::storage::db::Database::open_temp().unwrap(),
            Arc::new(tokio::sync::Mutex::new(
                crate::inference::executor::ModelExecutor::new(),
            )),
            None,
        );
        state
    }

    fn blank_entry(node: &crate::types::NodeId) -> crate::types::PeerInfo {
        crate::types::PeerInfo {
            node_id: node.clone(),
            addresses: vec![],
            capability: None,
            last_seen: chrono::Utc::now(),
            latency_ms: None,
            trust_score: 0.5,
            peer_id_bytes: None,
            ack_srtt_ms: None,
            active_request_count: 0,
            first_seen: 0,
            verified_transaction_count: 0,
            is_lan_peer: false,
            goodput_bytes_per_sec: None,
            goodput_samples: 0,
        }
    }

    fn gossiped(node: &crate::types::NodeId) -> crate::types::NodeCapability {
        serde_json::from_value(serde_json::json!({
            "node_id": node.0.to_vec(),
            "ram_total_mb": 0,
            "ram_available_mb": 0,
            "disk_available_mb": 0,
            "bandwidth_mbps": 0.0,
            "hosted_shards": [],
            "max_contribution": "Moderate",
            "uptime_seconds": 0,
            "version": "0.3.295-alpha",
            "issued_at_ms": 5,
        }))
        .expect("a capability as a peer sends it")
    }

    /// #405: a computer reached only through a relay gossiped its capability
    /// before its first relayed body filed it with a BLANK entry; the next
    /// message it sends finds that capability installed — before, the
    /// dispatcher had dropped it and refused the computer's requests as "not
    /// heard from" until its next quiet repeat, up to 40 min. An entry that
    /// already has a capability keeps its own.
    /// A capability installed notes the room it states (#550): carrying reads
    /// it from `models.stated_room`, written only as a capability is
    /// installed — here, the catch-up of one heard before its computer.
    #[test]
    fn an_installed_capability_notes_the_room_it_states() {
        let state = test_state();
        let mut held = crate::daemon::state::swarm_use::HeardBeforeKnown::default();
        let origin = crate::types::NodeId([7u8; 32]);
        let mut cap = gossiped(&origin);
        cap.ram_model_budget_mb = Some(1234);
        held.hold(cap, std::time::Instant::now());
        state
            .peer_registry
            .insert(origin.clone(), blank_entry(&origin));
        install_capability_heard_before_known(&state, &mut held, &origin);
        assert_eq!(
            state
                .models
                .stated_room
                .room_stood_mb(&origin, std::time::Instant::now()),
            Some(1234)
        );
    }

    #[test]
    fn a_capability_gossiped_before_its_computer_was_filed_is_installed_with_it() {
        let state = test_state();
        let mut held = crate::daemon::state::swarm_use::HeardBeforeKnown::default();
        let origin = crate::types::NodeId([9u8; 32]);
        held.hold(gossiped(&origin), std::time::Instant::now());
        install_capability_heard_before_known(&state, &mut held, &origin);
        assert!(
            state.peer_registry.get(&origin).is_none(),
            "nothing is filed by it"
        );
        state
            .peer_registry
            .insert(origin.clone(), blank_entry(&origin));
        install_capability_heard_before_known(&state, &mut held, &origin);
        let installed = state
            .peer_registry
            .get(&origin)
            .and_then(|p| p.capability.as_ref().map(|c| c.version.clone()));
        assert_eq!(installed.as_deref(), Some("0.3.295-alpha"));
        assert!(!held.holds(&origin));

        let other = crate::types::NodeId([8u8; 32]);
        let mut own = blank_entry(&other);
        let mut newer = gossiped(&other);
        newer.version = "0.3.296-alpha".into();
        own.capability = Some(newer);
        state.peer_registry.insert(other.clone(), own);
        held.hold(gossiped(&other), std::time::Instant::now());
        install_capability_heard_before_known(&state, &mut held, &other);
        let kept = state
            .peer_registry
            .get(&other)
            .and_then(|p| p.capability.as_ref().map(|c| c.version.clone()));
        assert_eq!(
            kept.as_deref(),
            Some("0.3.296-alpha"),
            "its own capability stays"
        );
        assert!(!held.holds(&other), "and the held copy is dropped");

        // A CONNECTED computer's blank entry is left to its own Identify
        // catch-up: a held recording installed first would get that refused.
        let connected = crate::types::NodeId([6u8; 32]);
        state
            .peer_registry
            .insert(connected.clone(), blank_entry(&connected));
        state.connected_node_ids.insert(connected.clone());
        held.hold(gossiped(&connected), std::time::Instant::now());
        install_capability_heard_before_known(&state, &mut held, &connected);
        assert!(state
            .peer_registry
            .get(&connected)
            .is_some_and(|p| p.capability.is_none()));
        assert!(!held.holds(&connected));
    }
}
