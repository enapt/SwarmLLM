//! Persistent bidirectional stream per pipeline session.
//!
//! The distributed inference hot path (`forward_through_segments`) historically
//! used libp2p `request_response` — which opens a fresh substream per token and
//! routes each forward through the behaviour's handler poll loop. On loopback,
//! that framing + correlation overhead dominated (~100 ms of the ~148 ms
//! per-token decode latency).
//!
//! This module exposes a `/swarmllm/pipeline/1.0.0` protocol built on
//! `libp2p-stream`. One long-lived stream per `(peer, request_id)` carries all
//! forward + result frames for the lifetime of a pipeline session. Frames use
//! the same `[len:4 LE][payload]` framing as the existing wire codec so the
//! already-encoded tensor payloads pass through unchanged (including ChaCha
//! sealing and the `TENSOR_TAG_*` byte at `payload[0]`).
//!
//! Coordinator side:
//!   - `PipelineStreamClient::send_forward` opens or reuses a stream to the
//!     target peer, queues the encoded forward for the writer task, and returns
//!     immediately. The decoded `LayerResult` arrives via the existing
//!     `SharedState.pending_layer_results` oneshot (same as the RR path).
//!
//! Remote side:
//!   - `spawn_accept_loop` accepts inbound streams and spawns a per-stream
//!     handler task. Each handler reads forwards sequentially, dispatches them
//!     via the normal dispatch path, awaits the result via
//!     `SharedState.pending_stream_result_routes`, and writes the result frame
//!     back on the same stream.
//!
//! Failover: on any stream I/O error, the client handle is evicted from the map
//! and the existing `NetworkCommand::SendTensor` path remains available as a
//! drop-in fallback. Callers can retry through the RR path unchanged.
//!
//! Feature-flagged behind `config.inference.persistent_pipeline_stream`.

use std::sync::Arc;

use dashmap::DashMap;
use futures::{AsyncReadExt, AsyncWriteExt, StreamExt};
use libp2p::{PeerId, StreamProtocol};
use libp2p_stream::{Control, IncomingStreams};
use tokio::sync::{mpsc, oneshot, Mutex};
use tokio::task::JoinHandle;
use uuid::Uuid;

use crate::daemon::SharedState;
use crate::error::SwarmError;
use crate::network::protocol::{self, TENSOR_TAG_ENCRYPTED, TENSOR_TAG_FORWARD, TENSOR_TAG_RESULT};
use crate::types::{LayerForward, LayerResult, SwarmMessage};

/// Stream-protocol identifier for per-pipeline bidirectional streams.
pub const PROTOCOL_PIPELINE: &str = "/swarmllm/pipeline/1.0.0";

/// Maximum frame payload size (16 MiB) — matches `MAX_JSON_MSG_SIZE` in the
/// existing codec plus headroom for larger activation payloads.
const MAX_FRAME_LEN: usize = 16 * 1024 * 1024;

/// Per-stream outbound queue capacity. One in-flight forward + headroom for
/// speculative batching in Item 2 of the speedup plan.
const OUTBOUND_QUEUE: usize = 8;

/// Handle to an open outbound pipeline stream. Dropping this handle aborts the
/// reader/writer tasks and closes the stream.
struct OutboundStreamHandle {
    tx: mpsc::Sender<Vec<u8>>,
    _reader: JoinHandle<()>,
    _writer: JoinHandle<()>,
}

impl Drop for OutboundStreamHandle {
    fn drop(&mut self) {
        self._reader.abort();
        self._writer.abort();
    }
}

/// One outbound stream per request AND peer — the key [`PipelineStreamClient`]
/// holds streams by.
///
/// **The peer is part of the key, not a detail of the stream.** Keyed by request
/// alone, a plan the coordinator drives across TWO remote peers sent the second
/// peer's forward down the first peer's stream: sealed for the second peer, so
/// the first could not open it (2026-09-27, found reading the client before
/// turning the stream on by default; the module doc had always said
/// "per (peer, request_id)").
type StreamKey = (Uuid, PeerId);

/// Coordinator-side handle for opening outbound pipeline streams.
pub struct PipelineStreamClient {
    control: Mutex<Control>,
    streams: DashMap<StreamKey, Arc<OutboundStreamHandle>>,
}

impl PipelineStreamClient {
    pub fn new(control: Control) -> Self {
        Self {
            control: Mutex::new(control),
            streams: DashMap::new(),
        }
    }

    /// Send an already-encoded forward frame to `peer_id` under `request_id`.
    /// Opens a new stream if none exists for this request. Returns immediately
    /// after queueing — the result comes back asynchronously via
    /// `SharedState.pending_layer_results` dispatched by the reader task.
    pub async fn send_forward(
        &self,
        request_id: Uuid,
        peer_id: PeerId,
        payload: Vec<u8>,
        shared_state: Arc<SharedState>,
    ) -> Result<(), SwarmError> {
        // Fast path: stream already open. The handle is cloned out so no shard
        // guard is alive at the send's `.await` (clippy.toml).
        let key: StreamKey = (request_id, peer_id);
        let open = self.streams.get(&key).map(|e| e.value().clone());
        if let Some(handle) = open {
            return handle
                .tx
                .send(payload)
                .await
                .map_err(|_| SwarmError::Network("pipeline stream writer closed".into()));
        }

        // Slow path: open a new stream. Guarded by a single control so only one
        // open is in flight at a time (per the libp2p-stream backpressure note).
        let stream = {
            let mut control = self.control.lock().await;
            control
                .open_stream(peer_id, StreamProtocol::new(PROTOCOL_PIPELINE))
                .await
                .map_err(|e| SwarmError::Network(format!("open_stream failed: {e}")))?
        };

        let (read_half, write_half) = stream.split();
        let (tx, rx) = mpsc::channel::<Vec<u8>>(OUTBOUND_QUEUE);

        let writer_request_id = request_id;
        let writer = tokio::spawn(writer_task(write_half, rx, writer_request_id));
        let reader_state = shared_state.clone();
        let reader_request_id = request_id;
        let reader = tokio::spawn(async move {
            reader_task_outbound(read_half, reader_request_id, peer_id, reader_state).await
        });

        let handle = Arc::new(OutboundStreamHandle {
            tx: tx.clone(),
            _reader: reader,
            _writer: writer,
        });
        self.streams.insert(key, handle);

        // RAII guard: if the caller's future is cancelled between the
        // `streams.insert` above and the `tx.send().await` below — e.g.,
        // the parent dropped this future via tokio::select! — the entry
        // would otherwise sit in the DashMap with both background tasks
        // running until pipeline completion. Disarmed only on successful
        // first send; the explicit `close()` call at pipeline completion
        // remains the steady-state cleanup path.
        struct InsertGuard<'a> {
            streams: &'a DashMap<StreamKey, Arc<OutboundStreamHandle>>,
            key: StreamKey,
            armed: bool,
        }
        impl Drop for InsertGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    self.streams.remove(&self.key);
                }
            }
        }
        let mut guard = InsertGuard {
            streams: &self.streams,
            key,
            armed: true,
        };

        let result = tx
            .send(payload)
            .await
            .map_err(|_| SwarmError::Network("pipeline stream writer closed".into()));
        if result.is_ok() {
            guard.armed = false;
        }
        result
    }

    /// Drop every stream `request_id` opened — one per peer it sent to.
    /// Writer/reader tasks terminate on drop.
    pub fn close(&self, request_id: Uuid) {
        self.streams.retain(|(rid, _), _| *rid != request_id);
    }

    /// Drop the ONE stream a send to `peer_id` failed on. Closing the whole
    /// request here tore down every other peer's healthy stream too, and each
    /// then paid a fresh open on its next token (pre-release review 2026-09-27).
    pub fn evict(&self, request_id: Uuid, peer_id: PeerId) {
        self.streams.remove(&(request_id, peer_id));
    }

    /// Streams open for `request_id`, one per peer. For tests and diagnostics.
    #[cfg(test)]
    fn open_for(&self, request_id: Uuid) -> usize {
        self.streams
            .iter()
            .filter(|e| e.key().0 == request_id)
            .count()
    }
}

/// Coordinator-side writer task: pulls encoded payloads from the outbound
/// queue and writes them to the stream as length-prefixed frames.
async fn writer_task<W>(mut write: W, mut rx: mpsc::Receiver<Vec<u8>>, request_id: Uuid)
where
    W: futures::AsyncWrite + Unpin,
{
    while let Some(payload) = rx.recv().await {
        if let Err(e) = write_frame(&mut write, &payload).await {
            tracing::warn!(
                %request_id,
                error = %e,
                "pipeline stream writer terminated"
            );
            break;
        }
    }
    // Best-effort close — ignore errors, the peer may have already closed.
    let _ = write.close().await;
}

/// Coordinator-side reader task: reads result frames off the stream, decodes
/// them, and dispatches via the existing `pending_layer_results` oneshot map.
async fn reader_task_outbound<R>(
    mut read: R,
    request_id: Uuid,
    peer_id: PeerId,
    shared_state: Arc<SharedState>,
) where
    R: futures::AsyncRead + Unpin,
{
    // Results on this stream can only come from the peer it was opened to, so
    // every resolve below is attributed to that peer — a waiter that has failed
    // over to a standby is not satisfied by this stream's traffic.
    let sender = shared_state.peer_to_node_id_from_registry(&peer_id);
    loop {
        let frame = match read_frame(&mut read).await {
            Ok(f) => f,
            Err(e) => {
                tracing::debug!(
                    %request_id,
                    error = %e,
                    "pipeline stream reader terminated"
                );
                // Evict stale result channel so the pipeline fails fast instead
                // of waiting for the adaptive stale-tensor cleanup.
                shared_state.resolve_pending_layer_result(
                    sender.as_ref(),
                    LayerResult::error(request_id, format!("pipeline stream closed: {e}")),
                );
                return;
            }
        };

        let tag = frame.first().copied().unwrap_or(0);
        if tag != TENSOR_TAG_RESULT {
            tracing::warn!(
                %request_id,
                tag,
                "pipeline stream reader: unexpected frame tag (expected RESULT)"
            );
            continue;
        }

        match protocol::decode_layer_result(&frame) {
            Ok(result) => {
                let rid = result.request_id;
                if !shared_state.resolve_pending_layer_result(sender.as_ref(), result) {
                    // A late result — its waiter timed out or a retry
                    // replaced it, and the guard drop already evicted the
                    // map entry. Trace-level so it doesn't pollute -v / -vv
                    // logs with what is normal operation.
                    tracing::trace!(
                        %rid,
                        "pipeline stream reader: no pending oneshot (late result)"
                    );
                }
            }
            Err(e) => {
                tracing::warn!(
                    %request_id,
                    error = %e,
                    "pipeline stream reader: decode_layer_result failed"
                );
            }
        }
    }
}

/// Spawn the remote-side accept loop. Each inbound stream gets its own
/// handler task. Returns immediately; the accept task runs in the background
/// until the `IncomingStreams` handle is dropped or shutdown is signaled.
///
/// R107: the body is wrapped in `FutureExt::catch_unwind` so that a panic
/// inside `incoming.next()` (e.g. a libp2p_stream invariant violation) is
/// logged at `error!` instead of silently terminating the entire inbound
/// pipeline path for the rest of the daemon's lifetime. The handle the
/// caller drops cannot signal a panic upward; without this wrapper a
/// healthy-looking daemon would silently refuse new inbound pipeline
/// streams.
pub fn spawn_accept_loop(
    mut incoming: IncomingStreams,
    shared_state: Arc<SharedState>,
    outbound_tx: mpsc::Sender<crate::types::AuthenticatedMessage>,
    mut shutdown_rx: tokio::sync::watch::Receiver<bool>,
) -> JoinHandle<()> {
    use futures::FutureExt;
    tokio::spawn(async move {
        tracing::info!(
            protocol = PROTOCOL_PIPELINE,
            "pipeline stream accept loop started"
        );
        let result = std::panic::AssertUnwindSafe(async {
            loop {
                tokio::select! {
                    biased;
                    _ = shutdown_rx.changed() => {
                        tracing::debug!("pipeline accept loop: shutdown observed");
                        break;
                    }
                    next = incoming.next() => match next {
                        Some((peer_id, stream)) => {
                            let state = shared_state.clone();
                            let out_tx = outbound_tx.clone();
                            let stream_shutdown = shutdown_rx.clone();
                            tokio::spawn(async move {
                                handle_inbound_stream(peer_id, stream, state, out_tx, stream_shutdown).await;
                            });
                        }
                        None => break,
                    },
                }
            }
        })
        .catch_unwind()
        .await;
        if result.is_err() {
            tracing::error!(
                protocol = PROTOCOL_PIPELINE,
                "pipeline stream accept loop panicked — inbound pipeline acceptance has stopped"
            );
        }
        tracing::info!("pipeline stream accept loop terminated");
    })
}

/// Remote-side per-stream handler. Reads forward frames sequentially,
/// dispatches each via the existing authenticated dispatch path, awaits the
/// result through `pending_stream_result_routes`, and writes the result frame
/// back on the same stream.
async fn handle_inbound_stream(
    peer_id: PeerId,
    stream: libp2p::Stream,
    shared_state: Arc<SharedState>,
    outbound_tx: mpsc::Sender<crate::types::AuthenticatedMessage>,
    mut shutdown_rx: tokio::sync::watch::Receiver<bool>,
) {
    let (mut read, mut write) = stream.split();

    // SEC: refuse streams from peers that haven't completed Identify yet.
    // The libp2p connection is established as soon as Noise+Yamux handshake
    // finishes — *before* `peer_registry` is populated by the Identify
    // event. Accepting frames at that point lets an unauthenticated peer
    // (a) leak `pending_stream_result_routes` entries (each frame inserts a
    // new oneshot keyed by attacker-chosen UUID), and (b) hold a Tokio task
    // forever per UUID waiting on `rx.await` because the dispatch path
    // drops messages with `sender = None`. Wait for the registry entry
    // before serving anything; if it never arrives, the stream times out
    // on the connection-idle path naturally.
    if shared_state
        .peer_to_node_id_from_registry(&peer_id)
        .is_none()
    {
        tracing::debug!(%peer_id, "pipeline stream from unregistered peer — closing");
        let _ = write.close().await;
        return;
    }
    tracing::info!(%peer_id, "pipeline stream handler started");

    loop {
        let frame = tokio::select! {
            biased;
            _ = shutdown_rx.changed() => {
                tracing::debug!(%peer_id, "pipeline stream handler: shutdown observed");
                let _ = write.close().await;
                return;
            }
            res = read_frame(&mut read) => match res {
                Ok(f) => f,
                Err(e) => {
                    tracing::debug!(%peer_id, error = %e, "pipeline stream handler terminated");
                    let _ = write.close().await;
                    return;
                }
            },
        };

        // Decode + decrypt (mirrors the handle_tensor_payload logic for
        // TENSOR_TAG_FORWARD / TENSOR_TAG_ENCRYPTED).
        let tag = frame.first().copied().unwrap_or(0);
        let (forward, request_id) = match decode_inbound_forward(
            &frame,
            tag,
            &peer_id,
            &shared_state,
        ) {
            InboundForward::Decoded(forward, request_id) => (forward, request_id),
            // Answer it, as the request-response path has since 2026-08-02:
            // dropping it cost the coordinator the whole segment deadline
            // (30-600 s) before it failed over, while `open` had already
            // armed the repair that makes the same forward work a round
            // trip later (FUTURE_WORK #105).
            InboundForward::Undecryptable { forward, node_id } => {
                let reads_reason = shared_state.peer_advertises_feature(
                    &node_id,
                    swarmllm_types::node::features::FORWARD_REFUSAL_REASON,
                );
                if let Some(refusal) = refusal_for_undecryptable(&forward, reads_reason) {
                    // The resend repeats EVERY chunk, so no partial
                    // assembly may survive to collide with it.
                    shared_state
                        .pending_activation_chunks
                        .remove(&forward.request_id);
                    match protocol::encode_layer_result(&refusal) {
                        Ok(bytes) => {
                            if let Err(e) = write_frame(&mut write, &bytes).await {
                                tracing::debug!(%peer_id, error = %e, "pipeline stream write failed");
                                let _ = write.close().await;
                                return;
                            }
                        }
                        Err(e) => {
                            tracing::warn!(error = %e, "encode_layer_result failed for a refusal");
                        }
                    }
                }
                continue;
            }
            InboundForward::Dropped => continue,
        };

        // R139 Tier 4K — if this is a chunked transfer, route the chunk
        // through the assembly state. Only the final-chunk completion
        // dispatches to the worker; intermediate chunks accumulate.
        let forward = if forward.chunk_meta.is_some() {
            let peer_bytes = peer_id.to_bytes();
            match shared_state.try_assemble_chunked_forward(forward, peer_bytes) {
                Ok(Some(complete)) => complete,
                Ok(None) => continue,
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        %request_id,
                        "Chunk assembly rejected on stream — dropping forward"
                    );
                    continue;
                }
            }
        } else {
            forward
        };

        // Register the result route BEFORE dispatching so we never race the
        // dispatcher's SendTensorResult against our own insertion.
        //
        // SEC: an RAII guard removes the entry on ALL exit paths — including
        // when the future is dropped mid-`outbound_tx.send().await` (task
        // abort during shutdown, supervisor `abort_all`). Without this guard
        // the explicit `remove` calls only ran on `is_err` / `Err(_)` arms;
        // a cancellation between insert and send completion leaked the
        // oneshot Sender into the map indefinitely.
        let (tx, rx) = oneshot::channel();
        shared_state
            .pending_stream_result_routes
            .insert(request_id, tx);
        struct StreamRouteGuard<'a> {
            state: &'a Arc<SharedState>,
            request_id: uuid::Uuid,
            armed: bool,
        }
        impl Drop for StreamRouteGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    self.state
                        .pending_stream_result_routes
                        .remove(&self.request_id);
                }
            }
        }
        let mut route_guard = StreamRouteGuard {
            state: &shared_state,
            request_id,
            armed: true,
        };

        // Stamp the authenticated sender and dispatch via the normal path.
        let auth = crate::types::AuthenticatedMessage {
            sender: shared_state.peer_to_node_id_from_registry(&peer_id),
            message: SwarmMessage::LayerForward(forward),
            transport: crate::types::MessageTransport::Direct,
        };
        if outbound_tx.send(auth).await.is_err() {
            // Guard drop will remove the entry.
            tracing::warn!(%peer_id, %request_id, "dispatch channel closed");
            let _ = write.close().await;
            return;
        }

        // Await the result produced by the dispatcher (delivered by
        // `try_deliver_stream_result` from the network manager).
        let result = match rx.await {
            Ok(r) => {
                // Successful delivery — disarm guard, dispatcher already
                // consumed the entry.
                route_guard.armed = false;
                r
            }
            Err(_) => {
                tracing::warn!(%peer_id, %request_id, "result oneshot dropped");
                // Guard drop will clean up.
                continue;
            }
        };

        // The frame goes back to the peer that wrote the forward on this
        // stream, and is told only what that peer reads, to the millisecond —
        // the one rule both ways an answer leaves ask. A stream keeps no held
        // time of its own (`served_us` rides the request-response answer only).
        let mut result = result;
        let reads = |feature| {
            shared_state
                .peer_to_node_id_from_registry(&peer_id)
                .is_some_and(|node| shared_state.peer_advertises_feature(&node, feature))
        };
        crate::network::manager::served_time::tell_the_recipient(&mut result, true, None, reads);

        // Encode result and write frame back.
        let encoded = match protocol::encode_layer_result(&result) {
            Ok(bytes) => bytes,
            Err(e) => {
                tracing::warn!(error = %e, %request_id, "encode_layer_result failed");
                continue;
            }
        };
        if let Err(e) = write_frame(&mut write, &encoded).await {
            tracing::debug!(%peer_id, %request_id, error = %e, "pipeline stream write failed");
            let _ = write.close().await;
            return;
        }
    }
}

/// What an inbound forward frame turned out to be.
enum InboundForward {
    /// Decoded (and opened, if sealed): ready to dispatch.
    Decoded(LayerForward, Uuid),
    /// Sealed, from a known peer, and the seal did not open. `open` has already
    /// armed the repair, so the sender is owed an answer, not silence.
    Undecryptable {
        forward: LayerForward,
        node_id: crate::types::NodeId,
    },
    /// Malformed, or from nobody we can name: nothing to answer. Logged.
    Dropped,
}

/// Decode an inbound forward frame (plaintext TENSOR_TAG_FORWARD or sealed
/// TENSOR_TAG_ENCRYPTED).
fn decode_inbound_forward(
    frame: &[u8],
    tag: u8,
    peer_id: &PeerId,
    shared_state: &SharedState,
) -> InboundForward {
    match tag {
        TENSOR_TAG_FORWARD => match protocol::decode_layer_forward(frame) {
            Ok(mut forward) => {
                let rid = forward.request_id;
                forward.sender_peer_bytes = Some(peer_id.to_bytes());
                InboundForward::Decoded(forward, rid)
            }
            Err(e) => {
                tracing::warn!(%peer_id, error = %e, "decode_layer_forward failed");
                InboundForward::Dropped
            }
        },
        TENSOR_TAG_ENCRYPTED => {
            let (mut forward, sealed, aad) = match protocol::decode_layer_forward_encrypted(frame) {
                Ok(v) => v,
                Err(e) => {
                    tracing::warn!(%peer_id, error = %e, "decode_layer_forward_encrypted failed");
                    return InboundForward::Dropped;
                }
            };
            let Some(node_id) = shared_state.peer_to_node_id_from_registry(peer_id) else {
                return InboundForward::Dropped;
            };
            match shared_state.session_manager.open(&node_id, &sealed, &aad) {
                Ok(plaintext) => {
                    let rid = forward.request_id;
                    forward.activations = plaintext;
                    forward.sender_peer_bytes = Some(peer_id.to_bytes());
                    InboundForward::Decoded(forward, rid)
                }
                Err(e) => {
                    tracing::warn!(%peer_id, %node_id, error = %e, "session open() failed on pipeline stream");
                    InboundForward::Undecryptable { forward, node_id }
                }
            }
        }
        other => {
            tracing::warn!(%peer_id, tag = other, "unexpected forward frame tag");
            InboundForward::Dropped
        }
    }
}

/// The answer to a forward whose seal did not open — the one construction both
/// transports use (`network::manager::tensors` for request-response, this
/// module's stream handler) — or `None` when this frame must not be answered.
///
/// The reason is deliberately generic: a rotation race and a forged
/// ciphertext look the same, and saying which would tell a forger whether it
/// had the right key. It is TYPED as `Undecryptable` only for a sender that
/// advertises `features::FORWARD_REFUSAL_REASON`, which is what tells it that
/// nothing ran and the same forward can be sent again once the link re-keys.
///
/// **One answer per forward, not per chunk.** A key that does not open one
/// chunk opens none of them, so answering each would send K refusals, and the
/// ones arriving after the coordinator's resend would be taken as that
/// resend's result. The first chunk answers for the forward.
///
/// **It names the forward it answers** (`LayerForward::step`), as every other
/// answer a serving node sends does. The coordinator's wait for a STREAMED
/// forward — a prompt piece (#171), a streamed verify — is keyed by its
/// number (`WaiterKey::of_result`), so a refusal without one reached no
/// waiter: the piece sat out its whole segment deadline (403.8 s on the
/// 2026-10-18 `split_rig.sh refusepiece` run) for a refusal sent in
/// milliseconds, and the resend it asks for never happened. The step is read
/// from the frame's cleartext, chosen by the peer it goes back to — the one
/// connection both callers answer on — so it can only echo that peer's own
/// claim back to it, and the waiter stays pinned to that peer.
pub(crate) fn refusal_for_undecryptable(
    forward: &LayerForward,
    sender_reads_reason: bool,
) -> Option<LayerResult> {
    if forward.chunk_meta.is_some_and(|m| m.chunk_idx != 0) {
        return None;
    }
    let refusal = LayerResult::error(forward.request_id, "Could not decrypt forward")
        .answering_step(forward.step());
    Some(if sender_reads_reason {
        refusal.with_refusal(crate::types::ForwardRefusal::Undecryptable)
    } else {
        refusal
    })
}

/// R139 Tier 4K — split a `LayerForward` carrying a large activation tensor
/// into K chunks of at most `chunk_size_bytes` for STREAM-style chunked
/// transport. The activation byte buffer is split at byte-offset boundaries;
/// each emitted `LayerForward` carries a `ChunkMeta { chunk_idx, total_chunks }`
/// that the AAD helper binds into the Poly1305 tag (single source of truth via
/// `build_layer_forward_aad`). Cleartext metadata (request_id, layer_range,
/// model_id, etc.) is duplicated across all K frames — receivers assemble by
/// `request_id`.
///
/// Returns the input verbatim wrapped in a single-element vec when the
/// activation is at or below `chunk_size_bytes` (single-chunk implicit
/// fallback — caller can ship as today's monolithic frame without the
/// chunk-meta trailer).
///
/// Chunk-size policy and rationale: 256 KiB default (matches age STREAM
/// construction + TokenWeave MLSys 2026 K=2-4 sweet spot); 64 KiB floor;
/// SwarmLLM's `inference.streaming_chunk_size_bytes` /
/// `streaming_min_activation_bytes` knobs override these. See
/// `docs/FUTURE_WORK.md` #206 (survey Tier 4K).
pub fn chunk_layer_forward(forward: &LayerForward, chunk_size_bytes: usize) -> Vec<LayerForward> {
    let total = forward.activations.len();
    let chunk_size = chunk_size_bytes.max(1);
    if total <= chunk_size {
        return vec![forward.clone()];
    }
    let total_chunks = total.div_ceil(chunk_size);
    // u32 wire-format cap: chunk_idx and total_chunks are encoded as u32 LE.
    let total_chunks = total_chunks.min(u32::MAX as usize) as u32;
    let mut out = Vec::with_capacity(total_chunks as usize);
    for idx in 0..total_chunks {
        let start = (idx as usize) * chunk_size;
        let end = ((idx as usize + 1) * chunk_size).min(total);
        let mut chunk = forward.clone();
        chunk.activations = forward.activations[start..end].to_vec();
        chunk.chunk_meta = Some(crate::types::ChunkMeta {
            chunk_idx: idx,
            total_chunks,
        });
        out.push(chunk);
    }
    out
}

/// Which node a tensor forward to `peer_id` is sealed for — the one answer for
/// every forward send (`NetworkManager::handle_send_tensor`, the pipeline
/// stream, through [`encode_forward_for_wire`]). FUTURE_WORK #285.
///
/// `Ok(None)`: encryption is off, the forward goes plain. `Ok(Some(node))`:
/// seal it with `node`'s session key — and if there is no session yet (a
/// reconnect before the key exchange), the seal fails and so does the forward
/// (the router re-plans); it never goes plain. `Err`: the peer's id carries no
/// Ed25519 key, so no session can exist for it — not a SwarmLLM node.
///
/// The node is DERIVED from the peer's id (`transport::peer_id_to_node_id`:
/// both come from the same Ed25519 key, and Identify records exactly that
/// pair), never looked up. Both senders used to look it up in a map that a
/// reconnect or a pruned entry could leave empty, and then sent the forward
/// unsealed; nothing on the receiving side asks whether a plain forward was
/// expected. The transport (Noise, QUIC/TLS, relay circuits too) still kept it
/// from third parties; what went was the session seal and its AAD binding.
///
/// `enable_encryption` is read from the boot config: it is a startup setting,
/// not one the Settings panel changes.
pub fn seal_for(
    peer_id: &PeerId,
    shared_state: &SharedState,
) -> Result<Option<crate::types::NodeId>, SwarmError> {
    if !shared_state.config.network.enable_encryption {
        return Ok(None);
    }
    crate::network::transport::peer_id_to_node_id(peer_id)
        .map(Some)
        .ok_or_else(|| {
            SwarmError::Network(
                "the peer's id carries no key a session can be made with, so the forward \
                 cannot be sealed for it"
                    .into(),
            )
        })
}

/// Encode a `LayerForward` into wire bytes suitable for a pipeline-stream
/// frame. Sealed with the peer's session key whenever encryption is on
/// ([`seal_for`] decides, and refuses rather than send it plain). Both the RR
/// and stream paths encode through here, so their frames are byte-identical.
pub fn encode_forward_for_wire(
    forward: &LayerForward,
    peer_id: &PeerId,
    shared_state: &SharedState,
) -> Result<Vec<u8>, SwarmError> {
    let neutral;
    let forward = match as_this_peer_reads_it(forward, peer_id, shared_state) {
        Some(stripped) => {
            neutral = stripped;
            &neutral
        }
        None => forward,
    };
    if let Some(node_id) = seal_for(peer_id, shared_state)? {
        // Single source of truth — `protocol::build_layer_forward_aad` is
        // shared with the RR encrypt path (`network/manager/tensors.rs`)
        // and the decrypt path (`decode_layer_forward_encrypted`). Inline
        // construction here would drift the moment a new authenticated
        // field is added to LayerForward.
        let aad = protocol::build_layer_forward_aad(forward);
        let sealed = shared_state
            .session_manager
            .seal(&node_id, &forward.activations, &aad)
            .map_err(|e| SwarmError::Network(format!("seal failed: {e}")))?;
        protocol::encode_layer_forward_encrypted(forward, sealed)
            .map_err(|e| SwarmError::Network(format!("encrypted encode: {e}")))
    } else {
        protocol::encode_layer_forward(forward)
            .map_err(|e| SwarmError::Network(format!("forward encode: {e}")))
    }
}

/// [`encode_forward_for_wire`] for a send that is not session-sealed: the
/// relay, which seals the bytes for the target its own way, and the plaintext
/// send with encryption off. The same sender-side gate
/// ([`as_this_peer_reads_it`]), no session seal. Guard
/// `a_forward_reaches_the_wire_only_through_the_sender_gate`.
pub(crate) fn encode_plaintext_forward_for(
    forward: &LayerForward,
    peer_id: &PeerId,
    shared_state: &SharedState,
) -> Result<Vec<u8>, SwarmError> {
    let neutral = as_this_peer_reads_it(forward, peer_id, shared_state);
    protocol::encode_layer_forward(neutral.as_ref().unwrap_or(forward))
        .map_err(|e| SwarmError::Network(format!("forward encode: {e}")))
}

/// The forward a peer is sent where it differs from the one built — or `None`
/// to send it as it is:
/// - a prompt pass's hidden-state rows go ROTATED and narrowed to a peer that
///   reads them ([`rotated_rows_for`], `features::ROTATED_ROWS`, #647);
/// - a prompt with pictures goes with their rows in its payload (#740), only
///   ever to a computer that reads them there
///   (`PipelineExecutor::may_hand_a_picture_to`);
/// - the ask for a range loaded on its own (`LayerForward::fresh_slice`, the
///   `0x17` trailer, #574) is SET here, and only here, on the forward that
///   starts a pass of a segment this node's attempt asks that peer for
///   (`SharedState::fresh_slice_asked`) — no path that builds a forward
///   writes it;
/// - sampling extras (`SamplingParams::carries_extras`: `min_p`,
///   `repetition_penalty`, `seed`, the `0x16` trailer) to a peer without
///   `features::SAMPLING_EXTRAS` go neutral;
/// - the fresh-slice ask to a peer without `features::FRESH_SLICE` is
///   dropped — it serves the forward as it always has.
///
/// **The one sender-side gate for those trailers**: every forward to a peer is
/// encoded through [`encode_forward_for_wire`] (or, unsealed,
/// [`encode_plaintext_forward_for`]), so no path building a forward has to
/// remember it (an older peer rebuilds the seal's AAD from the trailers it
/// parsed, and an unknown one fails every encrypted forward). The copy is made
/// only for such a peer, during a release's roll-out.
fn as_this_peer_reads_it(
    forward: &LayerForward,
    peer_id: &PeerId,
    shared_state: &SharedState,
) -> Option<LayerForward> {
    let node = crate::network::transport::peer_id_to_node_id(peer_id);
    let rows =
        rows_as_read_by(forward, node.as_ref(), shared_state).map(|activations| LayerForward {
            activations,
            vision_embeddings: None,
            ..forward.clone()
        });
    match &rows {
        // A check's every round would fill the log (#652): at debug, and
        // counted for one line when its reply's mark goes.
        Some(rows) if forward.sequence_num > 0 => {
            shared_state.note_check_narrowed(
                &forward.request_id,
                forward.activations.len(),
                rows.activations.len(),
            );
            tracing::debug!(
                request_id = %forward.request_id,
                %peer_id,
                layers = format!("[{}..{})", forward.layer_range.0, forward.layer_range.1),
                bytes = rows.activations.len(),
                built = forward.activations.len(),
                "DIAG: a check's hidden rows go to a peer in the encoding it reads"
            )
        }
        Some(rows) => tracing::info!(
            request_id = %forward.request_id,
            %peer_id,
            layers = format!("[{}..{})", forward.layer_range.0, forward.layer_range.1),
            bytes = rows.activations.len(),
            built = forward.activations.len(),
            "DIAG: a forward's hidden rows go to a peer in the encoding it reads"
        ),
        None => {}
    }
    trailers_as_this_peer_reads_them(rows.as_ref().unwrap_or(forward), node, shared_state).or(rows)
}

/// What a payload of hidden-state rows is, for the narrowing of
/// [`rotated_rows_for`]: never a first segment's token ids nor a last
/// segment's answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HiddenRows {
    /// Not hidden-state rows, or rows that keep Q8_0: a decode step's or a
    /// check's where nothing narrows them.
    No,
    /// A prompt pass's (#647).
    OfAPromptPass,
    /// A check's — a decode step carrying guesses, a tree, a flow — where its
    /// coordinator narrows them (#652): rows the coordinator sends for a
    /// reply it marked ([`SharedState::checks_narrowed`]), or a serving
    /// node's answer and onward hop to a check that ARRIVED narrowed.
    OfACheck,
}

impl HiddenRows {
    /// What `forward`'s rows are as THIS node sends them: a prompt pass's
    /// past the first segment's ids; a check's only for a reply an attempt
    /// here narrows (a serving node's own sends are judged where the check
    /// arrived, `dispatch::layer_forward`).
    fn of_a_forward(forward: &LayerForward, shared_state: &SharedState) -> Self {
        let hidden = forward.pre_embedded || forward.layer_range.0 > 0;
        if !hidden {
            Self::No
        } else if forward.sequence_num == 0 {
            Self::OfAPromptPass
        } else if shared_state.checks_narrowed(&forward.request_id) {
            Self::OfACheck
        } else {
            Self::No
        }
    }

    /// What a serving node's answer, or its onward hop, carries: the rows of
    /// a prompt pass (`sequence_num` 0), or of a check whose rows ARRIVED
    /// narrowed — the coordinator's choice, handed on with no wire bit — and
    /// nothing for a last segment's answer.
    pub(crate) fn served(sequence_num: u32, arrived_narrowed: bool, is_last: bool) -> Self {
        if is_last {
            Self::No
        } else if sequence_num == 0 {
            Self::OfAPromptPass
        } else if arrived_narrowed {
            Self::OfACheck
        } else {
            Self::No
        }
    }
}

/// A forward's hidden rows as `peer` reads them, where that differs from how
/// they were built — `None` to send them as they are: a prompt pass's rows, or
/// a narrowed reply's checks, narrowed for a peer that reads them rotated
/// ([`rotated_rows_for`]), or rows that arrived here rotated (a peer's answer
/// this node hands on, a failover's replay) widened back to Q8_0 for a peer
/// that does not, as a Gemma's 8-bit floats are ([`rows_in_an_encoding_it_reads`]).
/// A first segment's prompt that has pictures goes with their rows
/// in front of it (`protocol::prompt_with_its_rows`, #740). The ONE answer for
/// [`as_this_peer_reads_it`] and for a persistent stream's send, which cuts the
/// bytes into frames before the gate could read them whole; either then sends
/// the forward with no `vision_embeddings` of its own.
pub(crate) fn rows_as_read_by(
    forward: &LayerForward,
    peer: Option<&crate::types::NodeId>,
    shared_state: &SharedState,
) -> Option<Vec<u8>> {
    if let Some(rows) = &forward.vision_embeddings {
        return Some(protocol::prompt_with_its_rows(&forward.activations, rows));
    }
    // Rows whole, or nothing here to re-encode: a first segment is sent text or
    // token ids, and a persistent stream's frame is a cut of rows that passed
    // here before the cut. Either could begin as a row header does.
    let hidden = forward.pre_embedded || forward.layer_range.0 > 0;
    if !hidden || forward.chunk_meta.is_some() {
        return None;
    }
    activations_as_read_by(
        &forward.activations,
        HiddenRows::of_a_forward(forward, shared_state),
        &forward.model_id,
        peer,
        shared_state,
    )
}

/// [`rows_as_read_by`] over the rows alone; `rows` as in
/// [`rotated_rows_for`].
fn activations_as_read_by(
    activations: &[u8],
    rows: HiddenRows,
    model: &crate::types::ModelId,
    peer: Option<&crate::types::NodeId>,
    shared_state: &SharedState,
) -> Option<Vec<u8>> {
    rotated_rows_for(activations, rows, model, peer, shared_state)
        .or_else(|| rows_in_an_encoding_it_reads(activations, peer, shared_state))
}

/// Rows re-encoded as Q8_0 where `peer` does not read the encoding they are in:
/// rotated rows (#647) and a Gemma's 8-bit floats (#757), each behind its own
/// feature bit. `None` to send them as they are. Asked for every forward of
/// rows ([`activations_as_read_by`]); a serving node's answer passes no gate
/// and asks [`answer_in_an_encoding_it_reads`].
fn rows_in_an_encoding_it_reads(
    activations: &[u8],
    peer: Option<&crate::types::NodeId>,
    shared_state: &SharedState,
) -> Option<Vec<u8>> {
    (!reads_these_rows(activations, peer, shared_state))
        .then(|| crate::inference::tensor_util::as_q8_0(activations))
        .flatten()
}

fn reads_these_rows(
    activations: &[u8],
    peer: Option<&crate::types::NodeId>,
    shared_state: &SharedState,
) -> bool {
    use swarmllm_types::node::features::{FLOAT8_ROWS, ROTATED_ROWS};
    let reads = |bit| peer.is_some_and(|n| shared_state.peer_advertises_feature(n, bit));
    crate::inference::tensor_util::rows_read_as_they_are(
        activations,
        reads(ROTATED_ROWS),
        reads(FLOAT8_ROWS),
    )
}

/// The hidden-state rows a serving node answers `peer` with, in an encoding it
/// reads ([`rows_in_an_encoding_it_reads`]) — re-encoded on a blocking thread, as
/// a long prompt's are millions of values ([`rows_as_read_by_off_thread`]).
pub(crate) async fn answer_in_an_encoding_it_reads(
    rows: Vec<u8>,
    peer: Option<&crate::types::NodeId>,
    shared_state: &SharedState,
) -> Result<Vec<u8>, SwarmError> {
    if reads_these_rows(&rows, peer, shared_state) {
        return Ok(rows);
    }
    tokio::task::spawn_blocking(move || {
        crate::inference::tensor_util::as_q8_0(&rows).unwrap_or(rows)
    })
    .await
    .map_err(|e| SwarmError::Internal(format!("re-encoding an answer's rows failed: {e}")))
}

/// A prompt pass's rows the coordinator sends to `peer`, as it reads them
/// ([`rows_as_read_by`]), made on a blocking thread. Narrowing a piece is
/// ~12-36 ms of arithmetic on a few MB, which neither the network loop (the
/// relay and plaintext paths of `handle_send_tensor` run the gate inline) nor
/// a request's task may spend (security review 2026-12-20, #647): the loop's
/// own call then finds the rows already as `peer` reads them. Rows that are
/// not a prompt pass's come back untouched, at once.
pub(crate) async fn rows_as_read_by_off_thread(
    activations: Vec<u8>,
    prompt_rows: bool,
    model: &crate::types::ModelId,
    peer: &crate::types::NodeId,
    shared_state: &Arc<SharedState>,
) -> Result<Vec<u8>, SwarmError> {
    if !prompt_rows {
        return Ok(activations);
    }
    let (state, model, peer) = (shared_state.clone(), model.clone(), peer.clone());
    tokio::task::spawn_blocking(move || {
        // Read in here if it is not known yet: the decision itself asks no
        // disk ([`rows_may_rotate`]).
        let _ = state.gguf_meta_for(&model);
        let rows = HiddenRows::OfAPromptPass;
        activations_as_read_by(&activations, rows, &model, Some(&peer), &state)
            .unwrap_or(activations)
    })
    .await
    .map_err(|e| SwarmError::Internal(format!("narrowing a prompt pass's rows failed: {e}")))
}

/// A prompt pass's hidden-state rows, or a narrowed reply's checks', ROTATED
/// and narrowed for `peer` (`tensor_util::rotated_for_the_wire`, FUTURE_WORK
/// #647, #652) — `None` to send them as built. The ONE answer for a forward
/// ([`as_this_peer_reads_it`]), a serving node's result and its onward hop
/// (`dispatch::layer_forward`); `rows` says what the bytes ARE
/// ([`HiddenRows`]). A payload of one row never narrows: the encoding keeps
/// its first row at Q8_0, so a plain decode step goes as before.
///
/// Only for a peer advertising `features::ROTATED_ROWS`, only a `model` of a
/// family the encoding was measured on ([`rows_may_rotate`], #672), only while
/// `inference.activation_compression` is on (off asks for exact rows), at
/// [`rotated_rows_bits`]. A prompt pass on a far split is bound by its bytes
/// (the 27B's crossed ~11 MB each way and spent ~8 of ~10 s on the link).
pub(crate) fn rotated_rows_for(
    activations: &[u8],
    rows: HiddenRows,
    model: &crate::types::ModelId,
    peer: Option<&crate::types::NodeId>,
    shared_state: &SharedState,
) -> Option<Vec<u8>> {
    let bits = rotated_rows_width_for(activations, rows, model, peer, shared_state)?;
    crate::inference::tensor_util::rotated_for_the_wire(activations, bits)
}

/// [`rotated_rows_for`]'s decision alone, the bits it would narrow to — for a
/// caller that does the arithmetic off its async thread.
pub(crate) fn rotated_rows_width_for(
    activations: &[u8],
    rows: HiddenRows,
    model: &crate::types::ModelId,
    peer: Option<&crate::types::NodeId>,
    shared_state: &SharedState,
) -> Option<u8> {
    let narrows = match rows {
        HiddenRows::No => false,
        HiddenRows::OfAPromptPass => true,
        HiddenRows::OfACheck => check_rows_narrow(),
    };
    if !narrows
        || crate::inference::tensor_util::activation_positions(activations).is_none_or(|n| n < 2)
    {
        return None;
    }
    prompt_rows_bits_to(peer, rows_may_rotate(model, shared_state), shared_state)
}

/// Is `model` of a family whose rows were measured in the rotated encoding
/// (`quant::rotated::measured_on`, FUTURE_WORK #672)? Not where this node knows
/// no header to say: Q8_0 costs bytes, a family it breaks costs the reply.
///
/// Answered from MEMORY alone, as the network loop's gate asks it and that loop
/// never waits for a disk (#314). Whoever decides first off the loop has the
/// header read in (`SharedState::gguf_meta_for`): the planner's price, the
/// coordinator's narrowing thread, a serving node before its result leaves.
pub(crate) fn rows_may_rotate(model: &crate::types::ModelId, shared_state: &SharedState) -> bool {
    shared_state.architecture_known_to_be(model, crate::inference::quant::rotated::measured_on)
}

/// A check's rows narrow like a prompt pass's (#652) unless
/// `SWARMLLM_ROTATED_CHECK_ROWS=0` (A/B in one binary): then every check
/// keeps Q8_0, as before.
pub(crate) fn check_rows_narrow() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_ROTATED_CHECK_ROWS").as_deref() != Ok("0"))
}

/// The bits a value a prompt pass's rows cross to `peer` in, rotated — `None`
/// where they cross as Q8_0: a peer that does not advertise
/// `features::ROTATED_ROWS`, a model whose rows may not (`rotates`,
/// [`rows_may_rotate`]), `inference.activation_compression` off, or the A/B
/// switch ([`rotated_rows_bits`]). The one answer for what is SENT
/// ([`rotated_rows_width_for`]) and for what the planner CHARGES the crossing
/// (`scheduler::PromptRowWidth`), so a price never describes bytes that do not
/// cross.
pub(crate) fn prompt_rows_bits_to(
    peer: Option<&crate::types::NodeId>,
    rotates: bool,
    shared_state: &SharedState,
) -> Option<u8> {
    let bits = rotated_rows_bits().filter(|_| rotates)?;
    let reads = peer.is_some_and(|n| {
        shared_state.peer_advertises_feature(n, swarmllm_types::node::features::ROTATED_ROWS)
    });
    (reads && shared_state.cfg().inference.activation_compression).then_some(bits)
}

/// How many bits a value a prompt pass's rows cross in, rotated — 5 unless
/// `SWARMLLM_ROTATED_ROWS` names another width (4-8), `None` (Q8_0 as before)
/// for `0` or anything else: the A/B switch. At 5 bits the probe's divergence
/// from exact rows stayed within ~2× of Q8_0's on Llama-3.1-8B and Qwen3.5-4B,
/// every top token kept (`examples/activation_width_probe.rs`).
pub(crate) fn rotated_rows_bits() -> Option<u8> {
    static BITS: std::sync::OnceLock<Option<u8>> = std::sync::OnceLock::new();
    *BITS.get_or_init(|| match std::env::var("SWARMLLM_ROTATED_ROWS") {
        Ok(v) => v
            .trim()
            .parse::<u8>()
            .ok()
            .filter(|b| crate::inference::quant::rotated::BITS.contains(b)),
        Err(_) => Some(5),
    })
}

/// [`as_this_peer_reads_it`]'s trailers: the fresh-slice ask set or dropped,
/// sampling extras made neutral and a first conversation's opening (#639)
/// dropped for a peer that cannot read them.
fn trailers_as_this_peer_reads_them(
    forward: &LayerForward,
    node: Option<crate::types::NodeId>,
    shared_state: &SharedState,
) -> Option<LayerForward> {
    let asked = !forward.fresh_slice
        && node
            .as_ref()
            .is_some_and(|n| shared_state.fresh_slice_asked(forward, n));
    let with_the_ask;
    let (forward, set) = if asked {
        let mut copy = forward.clone();
        copy.fresh_slice = true;
        with_the_ask = copy;
        (&with_the_ask, true)
    } else {
        (forward, false)
    };
    let carries_extras = forward
        .sampling
        .as_ref()
        .is_some_and(|s| s.carries_extras());
    let carries_opening = forward
        .prompt_cache
        .as_ref()
        .is_some_and(|h| h.opening_blocks > 0);
    if !carries_extras && !forward.fresh_slice && !carries_opening {
        return None;
    }
    let reads = |bit| {
        node.as_ref()
            .is_some_and(|n| shared_state.peer_advertises_feature(n, bit))
    };
    use swarmllm_types::node::features;
    let peer_reads = PeerReads {
        sampling_extras: reads(features::SAMPLING_EXTRAS),
        fresh_slice: reads(features::FRESH_SLICE),
        split_opening: reads(features::SPLIT_OPENING_SAVE),
    };
    if set && peer_reads.fresh_slice {
        if let Some(node) = node.as_ref() {
            shared_state.note_fresh_slice_sent(forward.request_id, node);
        }
        tracing::info!(
            request_id = %forward.request_id,
            peer = %node.as_ref().map(|n| n.to_string()).unwrap_or_default(),
            layers = format!("[{}..{})", forward.layer_range.0, forward.layer_range.1),
            "DIAG: asked a peer for its slice loaded on its own"
        );
    }
    let Some(stripped) = stripped_unless_read(forward, peer_reads) else {
        return set.then(|| forward.clone());
    };
    tracing::debug!(
        request_id = %forward.request_id,
        peer = %node.as_ref().map(|n| n.to_string()).unwrap_or_default(),
        extras_dropped = carries_extras && !peer_reads.sampling_extras,
        fresh_slice_dropped = forward.fresh_slice && !peer_reads.fresh_slice,
        opening_dropped = carries_opening && !peer_reads.split_opening,
        "this peer cannot read part of a forward — it is sent without it"
    );
    Some(stripped)
}

/// What a peer advertises reading, of the trailers [`as_this_peer_reads_it`] gates.
#[derive(Clone, Copy)]
struct PeerReads {
    sampling_extras: bool,
    fresh_slice: bool,
    split_opening: bool,
}

/// [`as_this_peer_reads_it`]'s answer once the peer's bits are known.
fn stripped_unless_read(forward: &LayerForward, reads: PeerReads) -> Option<LayerForward> {
    let extras = forward
        .sampling
        .as_ref()
        .filter(|s| s.carries_extras() && !reads.sampling_extras);
    let fresh_slice = forward.fresh_slice && !reads.fresh_slice;
    let opening = !reads.split_opening
        && forward
            .prompt_cache
            .as_ref()
            .is_some_and(|h| h.opening_blocks > 0);
    if extras.is_none() && !fresh_slice && !opening {
        return None;
    }
    let mut stripped = forward.clone();
    if opening {
        if let Some(hint) = stripped.prompt_cache.as_mut() {
            hint.opening_blocks = 0;
        }
    }
    if let Some(sampling) = extras {
        stripped.sampling = Some(sampling.without_extras());
    }
    if fresh_slice {
        stripped.fresh_slice = false;
    }
    Some(stripped)
}

/// Write a length-prefixed frame: `[len:4 LE][payload]`.
async fn write_frame<W: futures::AsyncWrite + Unpin>(
    w: &mut W,
    payload: &[u8],
) -> std::io::Result<()> {
    if payload.len() > MAX_FRAME_LEN {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("frame too large: {}", payload.len()),
        ));
    }
    let len = (payload.len() as u32).to_le_bytes();
    w.write_all(&len).await?;
    w.write_all(payload).await?;
    w.flush().await
}

/// Read one length-prefixed frame. Returns the payload bytes (first byte is
/// the TENSOR_TAG_* type tag handled by the existing codec).
async fn read_frame<R: futures::AsyncRead + Unpin>(r: &mut R) -> std::io::Result<Vec<u8>> {
    let mut len_buf = [0u8; 4];
    r.read_exact(&mut len_buf).await?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len == 0 || len > MAX_FRAME_LEN {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("invalid frame length: {len}"),
        ));
    }
    let mut payload = vec![0u8; len];
    r.read_exact(&mut payload).await?;
    Ok(payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_state() -> Arc<SharedState> {
        let temp = tempfile::tempdir().unwrap();
        let db = crate::storage::db::Database::open(temp.path()).unwrap();
        let executor = Arc::new(Mutex::new(crate::inference::executor::ModelExecutor::new()));
        let (state, _, _) = SharedState::new(
            crate::config::Config::default(),
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        state
    }

    /// **A request driving two peers holds two streams, and closing it drops
    /// both.** Keyed by request alone, the second peer's forward went down the
    /// first peer's stream — sealed for someone else (2026-09-27). A `Control`
    /// needs no running swarm, so the map is exercised as `send_forward` and
    /// `close` use it.
    #[tokio::test]
    async fn a_request_keeps_one_stream_per_peer_and_closes_them_all() {
        let client = PipelineStreamClient::new(libp2p_stream::Behaviour::new().new_control());
        let handle = || {
            let (tx, _rx) = mpsc::channel(1);
            Arc::new(OutboundStreamHandle {
                tx,
                _reader: tokio::spawn(async {}),
                _writer: tokio::spawn(async {}),
            })
        };
        let (request, other_request) = (Uuid::new_v4(), Uuid::new_v4());
        let (a, b) = (PeerId::random(), PeerId::random());
        client.streams.insert((request, a), handle());
        client.streams.insert((request, b), handle());
        client.streams.insert((other_request, a), handle());

        assert_eq!(
            client.open_for(request),
            2,
            "two peers, two streams — a forward for b must never find a's"
        );
        client.evict(request, b);
        assert_eq!(
            client.open_for(request),
            1,
            "a failed send to b drops b's stream only — a's is healthy and stays"
        );
        assert!(client.streams.contains_key(&(request, a)));
        client.close(request);
        assert_eq!(
            client.open_for(request),
            0,
            "closing a request drops every stream it opened"
        );
        assert_eq!(client.open_for(other_request), 1, "and no other request's");
    }

    /// A sealed forward from a known peer whose seal does not open is
    /// UNDECRYPTABLE — answered — not dropped. Dropping it was FUTURE_WORK
    /// #105: the coordinator heard nothing and waited out the whole segment
    /// deadline, while the request-response path answered at once.
    #[test]
    fn a_forward_whose_seal_does_not_open_is_answered_not_dropped() {
        let state = test_state();
        let peer = PeerId::random();
        let node = crate::types::NodeId([0x7A; 32]);
        state.peer_id_map.insert(node.clone(), peer.to_bytes());
        // No session exists for `node`, so nothing this node holds opens it.
        let forward = base_layer_forward(vec![1u8; 64]);
        let frame = protocol::encode_layer_forward_encrypted(&forward, vec![0xEE; 96]).unwrap();
        match decode_inbound_forward(&frame, TENSOR_TAG_ENCRYPTED, &peer, &state) {
            InboundForward::Undecryptable {
                forward: got,
                node_id,
            } => {
                assert_eq!(got.request_id, forward.request_id);
                assert_eq!(node_id, node);
            }
            InboundForward::Decoded(..) => panic!("a seal with no session opened"),
            InboundForward::Dropped => panic!("an undecryptable forward was dropped unanswered"),
        }
        // From a peer nobody can name there is no one to answer.
        let stranger = PeerId::random();
        assert!(matches!(
            decode_inbound_forward(&frame, TENSOR_TAG_ENCRYPTED, &stranger, &state),
            InboundForward::Dropped
        ));
    }

    /// **A forward is never sent unsealed while encryption is on** (#285). To
    /// a peer this node could not find in its map — a reconnect before
    /// Identify, a pruned entry — both senders sent it plain, and no receiver
    /// asks whether a plain forward was expected. Now the node is derived from
    /// the peer's id, so a peer never identified is still sealed for; with no
    /// session yet the seal fails and so does the forward. Only with
    /// encryption off does a forward go plain.
    #[test]
    fn a_forward_is_never_sent_unsealed_while_encryption_is_on() {
        let state = test_state();
        assert!(state.config.network.enable_encryption, "the default");
        let forward = base_layer_forward(vec![3u8; 64]);
        let plain = protocol::encode_layer_forward(&forward).unwrap();

        // A real node this one has never identified: no map entry at all.
        let peer = crate::identity::Identity::generate();
        let peer_node = peer.node_id().clone();
        let peer_id = crate::network::transport::node_id_to_peer_id(&peer_node).unwrap();
        assert!(state.peer_to_node_id_from_registry(&peer_id).is_none());
        assert_eq!(
            seal_for(&peer_id, &state).unwrap(),
            Some(peer_node.clone()),
            "the node is read off the peer's id, not out of a map"
        );
        assert!(
            encode_forward_for_wire(&forward, &peer_id, &state).is_err(),
            "no session with it yet: the seal fails, and nothing goes out plain"
        );

        // Once the two hold a session, the forward is sealed for that peer.
        let peer_sessions =
            crate::crypto::SessionManager::from_ed25519_key(&peer.signing_key_bytes());
        let local_node = state.identity.node_id().clone();
        state
            .session_manager
            .establish_session(&peer_node, *peer_sessions.local_public_key());
        peer_sessions.establish_session(&local_node, *state.session_manager.local_public_key());
        let frame = encode_forward_for_wire(&forward, &peer_id, &state).unwrap();
        assert_ne!(frame, plain);
        let (_, sealed, aad) = protocol::decode_layer_forward_encrypted(&frame).unwrap();
        assert_eq!(
            peer_sessions.open(&local_node, &sealed, &aad).unwrap(),
            forward.activations,
            "the peer opens it with its own session key"
        );

        // An id with no key in it cannot be a SwarmLLM node: refused outright.
        let stranger = PeerId::random();
        assert!(seal_for(&stranger, &state).is_err());
        assert!(encode_forward_for_wire(&forward, &stranger, &state).is_err());

        let mut config = crate::config::Config::default();
        config.network.enable_encryption = false;
        let (plain_state, _, _) = SharedState::new(
            config,
            crate::identity::Identity::generate(),
            crate::storage::db::Database::open(tempfile::tempdir().unwrap().path()).unwrap(),
            Arc::new(Mutex::new(crate::inference::executor::ModelExecutor::new())),
            None,
        );
        assert_eq!(seal_for(&peer_id, &plain_state).unwrap(), None);
        assert_eq!(
            encode_forward_for_wire(&forward, &peer_id, &plain_state).unwrap(),
            plain,
            "with encryption off a forward goes plain"
        );
    }

    /// One answer per forward: a key that does not open one chunk opens none,
    /// and a refusal for every chunk would reach the coordinator after its
    /// resend and be taken as the resend's result. Typed only for a sender
    /// that can read the reason.
    #[test]
    fn an_undecryptable_forward_is_refused_once_and_typed_only_for_a_reader() {
        let whole = base_layer_forward(vec![0u8; 16]);
        let plain = refusal_for_undecryptable(&whole, false).expect("unchunked is answered");
        assert_eq!(plain.request_id, whole.request_id);
        assert_eq!(plain.refusal, None, "an older sender is not sent the type");
        let typed = refusal_for_undecryptable(&whole, true).expect("answered");
        assert_eq!(
            typed.refusal,
            Some(crate::types::ForwardRefusal::Undecryptable)
        );

        let chunks = chunk_layer_forward(&base_layer_forward(vec![0u8; 8 * 1024]), 2048);
        let answered: Vec<bool> = chunks
            .iter()
            .map(|c| refusal_for_undecryptable(c, true).is_some())
            .collect();
        assert_eq!(answered, vec![true, false, false, false]);
    }

    /// **A refused prompt piece reaches the wait for that piece.** A piece of
    /// a prompt read in pieces (#171) is a streamed forward, and its wait is
    /// keyed by its number. The refusal named no step, so it was keyed by the
    /// request alone, reached no waiter and was dropped: the coordinator sat
    /// out the piece's whole deadline (403.8 s, `split_rig.sh refusepiece`,
    /// 2026-10-18) and never made the resend the refusal asks for. Over the
    /// wire codec and through the one delivery point, as it travels.
    #[test]
    fn a_refused_prompt_piece_reaches_the_wait_for_that_piece() {
        let state = test_state();
        let peer = crate::types::NodeId([7u8; 32]);
        let seq = swarmllm_types::inference::stream_seq::compose(2, 3).unwrap();
        let mut piece = base_layer_forward(vec![0u8; 16]);
        piece.sequence_num = 0;
        piece.index_pos = 512;
        piece.layer_range = (14, 28);
        piece.stream_seq = Some(seq);
        piece.prompt_span = Some(crate::types::PromptSpan {
            start: 0,
            end: 2048,
        });
        let (tx, mut rx) = oneshot::channel();
        state.pending_layer_results.insert(
            crate::daemon::state::WaiterKey::streamed(piece.request_id, seq),
            crate::daemon::state::PendingLayerResult {
                tx,
                awaiting: Some(peer.clone()),
                chain_members: Vec::new(),
                expects_step: Some(crate::daemon::state::ExpectedStep::one(512, (14, 28))),
            },
        );

        let refusal = refusal_for_undecryptable(&piece, true).expect("a piece is answered");
        let wire = protocol::encode_layer_result(&refusal).unwrap();
        let arrived = protocol::decode_layer_result(&wire).unwrap();
        assert!(
            !arrived.locally_constructed,
            "it arrives as the peer's answer"
        );
        assert!(
            state.resolve_pending_layer_result(Some(&peer), arrived),
            "the refusal must reach the wait for the piece it refuses"
        );
        let taken = rx.try_recv().expect("delivered");
        assert_eq!(
            taken.refusal,
            Some(crate::types::ForwardRefusal::Undecryptable),
            "and still say why, so the wait resends it once the link is re-keyed"
        );
        assert_eq!(taken.answers_step, Some(piece.step()));
    }

    #[tokio::test]
    async fn frame_roundtrip() {
        let payload = b"hello pipeline world".to_vec();
        let mut buf: Vec<u8> = Vec::new();
        {
            let mut cursor = futures::io::Cursor::new(&mut buf);
            write_frame(&mut cursor, &payload).await.unwrap();
        }
        let mut cursor = futures::io::Cursor::new(&buf[..]);
        let out = read_frame(&mut cursor).await.unwrap();
        assert_eq!(out, payload);
    }

    #[tokio::test]
    async fn frame_rejects_oversized_length() {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(&(MAX_FRAME_LEN as u32 + 1).to_le_bytes());
        let mut cursor = futures::io::Cursor::new(&buf[..]);
        let err = read_frame(&mut cursor).await.expect_err("should reject");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    }

    // --- R139 A-rev: chunk_layer_forward splitter ------------------------

    fn base_layer_forward(activations: Vec<u8>) -> LayerForward {
        LayerForward {
            request_id: uuid::Uuid::from_u128(0xABCD_1234_5678_9ABC_DEF0_1122_3344_5566),
            sequence_num: 1,
            index_pos: 0,
            activations,
            format: crate::types::TensorFormat::FP32,
            model_id: crate::types::ModelId("test-model".into()),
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

    /// The `0x16` trailer's one sender-side gate: a forward carrying a
    /// caller's `min_p`, `repetition_penalty` or `seed` goes to a peer that does
    /// not advertise `SAMPLING_EXTRAS` — here one this node knows nothing
    /// about — with the extras neutral, so the trailer an older peer would fail
    /// the seal on is never written; the rest of the sampling still goes.
    #[test]
    fn a_peer_that_reads_no_sampling_extras_is_never_sent_them() {
        let mut config = crate::config::Config::default();
        config.network.enable_encryption = false;
        let (state, _, _) = SharedState::new(
            config,
            crate::identity::Identity::generate(),
            crate::storage::db::Database::open(tempfile::tempdir().unwrap().path()).unwrap(),
            Arc::new(Mutex::new(crate::inference::executor::ModelExecutor::new())),
            None,
        );
        let peer = crate::identity::Identity::generate();
        let peer_id = crate::network::transport::node_id_to_peer_id(peer.node_id()).unwrap();
        let mut forward = base_layer_forward(vec![5u8; 32]);
        forward.sampling = Some(crate::types::SamplingParams {
            temperature: 0.8,
            min_p: 0.1,
            seed: Some(9),
            ..Default::default()
        });
        let with_extras = protocol::encode_layer_forward(&forward).unwrap();
        let sent = encode_forward_for_wire(&forward, &peer_id, &state).unwrap();
        assert_ne!(sent, with_extras);
        let got = protocol::decode_layer_forward(&sent)
            .unwrap()
            .sampling
            .unwrap();
        assert!(!got.carries_extras(), "no 0x16 for a peer without the bit");
        assert_eq!(got.temperature, 0.8, "the 0x0A trailer still goes");

        // A peer that reads them is sent the forward as it is, extras and all.
        let reads_all = PeerReads {
            sampling_extras: true,
            fresh_slice: true,
            split_opening: true,
        };
        let reads_none = PeerReads {
            sampling_extras: false,
            fresh_slice: false,
            split_opening: false,
        };
        assert!(stripped_unless_read(&forward, reads_all).is_none());
        // And a forward with nothing extra is never copied at all.
        forward.sampling = Some(crate::types::SamplingParams::default());
        assert!(stripped_unless_read(&forward, reads_none).is_none());
        assert_eq!(
            encode_forward_for_wire(&forward, &peer_id, &state).unwrap(),
            protocol::encode_layer_forward(&forward).unwrap()
        );
    }

    /// A peer that does not advertise `features::FRESH_SLICE` is never sent the
    /// ask (#574): it would not read the `0x17` trailer, and an older peer that
    /// rebuilds the seal's AAD from the trailers it parsed would refuse every
    /// such forward. One that advertises it is sent the forward as it is; the
    /// extras and the ask are judged apart.
    #[test]
    fn a_peer_that_honours_no_fresh_slice_is_never_asked_for_one() {
        let mut config = crate::config::Config::default();
        config.network.enable_encryption = false;
        let (state, _, _) = SharedState::new(
            config,
            crate::identity::Identity::generate(),
            crate::storage::db::Database::open(tempfile::tempdir().unwrap().path()).unwrap(),
            Arc::new(Mutex::new(crate::inference::executor::ModelExecutor::new())),
            None,
        );
        let peer = crate::identity::Identity::generate();
        let peer_id = crate::network::transport::node_id_to_peer_id(peer.node_id()).unwrap();
        let mut forward = base_layer_forward(vec![5u8; 32]);
        forward.fresh_slice = true;
        let sent = encode_forward_for_wire(&forward, &peer_id, &state).unwrap();
        assert_ne!(sent.last(), Some(&0x17));
        assert!(!protocol::decode_layer_forward(&sent).unwrap().fresh_slice);

        let reads = |sampling_extras, fresh_slice| PeerReads {
            sampling_extras,
            fresh_slice,
            split_opening: false,
        };
        assert!(stripped_unless_read(&forward, reads(false, true)).is_none());
        let stripped = stripped_unless_read(&forward, reads(true, false)).unwrap();
        assert!(!stripped.fresh_slice);
        // With extras too, a peer reading only the extras keeps them.
        forward.sampling = Some(crate::types::SamplingParams {
            min_p: 0.1,
            ..Default::default()
        });
        let stripped = stripped_unless_read(&forward, reads(true, false)).unwrap();
        assert!(!stripped.fresh_slice);
        assert!(stripped.sampling.unwrap().carries_extras());
    }

    /// **A prompt's pictures reach a first segment on another computer** (#740),
    /// sealed or not, whole or in frames: neither encoder wrote them, and the
    /// model was asked about a picture it was never shown.
    #[test]
    fn a_prompt_reaches_another_computer_with_its_pictures_rows() {
        let (state, _, _) = SharedState::new(
            {
                let mut config = crate::config::Config::default();
                config.network.enable_encryption = false;
                config
            },
            crate::identity::Identity::generate(),
            crate::storage::db::Database::open(tempfile::tempdir().unwrap().path()).unwrap(),
            Arc::new(Mutex::new(crate::inference::executor::ModelExecutor::new())),
            None,
        );
        let peer = crate::identity::Identity::generate();
        let peer_id = crate::network::transport::node_id_to_peer_id(peer.node_id()).unwrap();
        let prompt = b"What is in <__media__> this picture?".to_vec();
        let rows = crate::inference::vision::wire_payload(256, 2560, &[7u8; 9000]);
        let mut forward = base_layer_forward(prompt.clone());
        forward.sequence_num = 0;
        forward.vision_embeddings = Some(rows.clone());

        let whole = encode_forward_for_wire(&forward, &peer_id, &state).unwrap();
        let mut got = protocol::decode_layer_forward(&whole).unwrap();
        protocol::take_the_rows_off_the_prompt(&mut got).unwrap();
        assert_eq!(got.activations, prompt);
        assert_eq!(got.vision_embeddings.as_ref(), Some(&rows));

        let cut = LayerForward {
            activations: rows_as_read_by(&forward, Some(peer.node_id()), &state).unwrap(),
            vision_embeddings: None,
            ..forward.clone()
        };
        let mut joined = got.clone();
        joined.vision_embeddings = None;
        joined.activations = chunk_layer_forward(&cut, 2048)
            .iter()
            .flat_map(|frame| {
                let frame = encode_forward_for_wire(frame, &peer_id, &state).unwrap();
                protocol::decode_layer_forward(&frame).unwrap().activations
            })
            .collect();
        protocol::take_the_rows_off_the_prompt(&mut joined).unwrap();
        assert_eq!(joined.activations, prompt);
        assert_eq!(joined.vision_embeddings, Some(rows));

        // A prompt without one, and a later pass whose bytes only look so.
        forward.vision_embeddings = None;
        let mut plain = forward.clone();
        protocol::take_the_rows_off_the_prompt(&mut plain).unwrap();
        assert_eq!(plain.activations, prompt);
        assert!(plain.vision_embeddings.is_none());
        let mut later = cut.clone();
        later.sequence_num = 1;
        protocol::take_the_rows_off_the_prompt(&mut later).unwrap();
        assert_eq!(later.activations, cut.activations);
        // A length past what came.
        let mut short = cut.clone();
        short.activations.truncate(100);
        assert!(protocol::take_the_rows_off_the_prompt(&mut short).is_err());
        let mut nothing_after = cut.clone();
        nothing_after.activations.truncate(6);
        assert!(protocol::take_the_rows_off_the_prompt(&mut nothing_after).is_err());
    }

    /// A peer that does not advertise `features::SPLIT_OPENING_SAVE` is sent a
    /// split's prompt-cache hint with no opening (#639): an older peer would
    /// not read the `0x18` trailer and, rebuilding the seal's AAD from what it
    /// parsed, would refuse the pass. One that reads it is sent the hint whole.
    #[test]
    fn a_peer_that_saves_no_opening_is_never_sent_one() {
        let mut config = crate::config::Config::default();
        config.network.enable_encryption = false;
        let (state, _, _) = SharedState::new(
            config,
            crate::identity::Identity::generate(),
            crate::storage::db::Database::open(tempfile::tempdir().unwrap().path()).unwrap(),
            Arc::new(Mutex::new(crate::inference::executor::ModelExecutor::new())),
            None,
        );
        let peer = crate::identity::Identity::generate();
        let peer_id = crate::network::transport::node_id_to_peer_id(peer.node_id()).unwrap();
        let mut forward = base_layer_forward(vec![5u8; 32]);
        forward.prompt_cache = Some(crate::types::PromptCacheHint {
            block_tokens: 64,
            keys: vec![[1u8; 32], [2u8; 32], [3u8; 32]],
            resume_at: 0,
            opening_blocks: 2,
        });
        let sent = encode_forward_for_wire(&forward, &peer_id, &state).unwrap();
        let got = protocol::decode_layer_forward(&sent)
            .unwrap()
            .prompt_cache
            .unwrap();
        assert_eq!(got.opening_blocks, 0, "no 0x18 for a peer without the bit");
        assert_eq!(got.keys.len(), 3, "the hint itself still goes");
        let reads = |split_opening| PeerReads {
            sampling_extras: true,
            fresh_slice: true,
            split_opening,
        };
        assert!(stripped_unless_read(&forward, reads(true)).is_none());
        let stripped = stripped_unless_read(&forward, reads(false)).unwrap();
        assert_eq!(stripped.prompt_cache.unwrap().opening_blocks, 0);
    }

    /// A serving node's answer and onward hop carry a check's rows narrowed
    /// only where the check ARRIVED narrowed (#652) — its coordinator's
    /// choice, handed on with no wire bit; a prompt pass's always (#647); a
    /// last segment's answer never.
    #[test]
    fn a_served_check_narrows_only_where_it_arrived_narrowed() {
        use HiddenRows::*;
        assert_eq!(HiddenRows::served(0, false, false), OfAPromptPass);
        assert_eq!(HiddenRows::served(0, true, false), OfAPromptPass);
        assert_eq!(HiddenRows::served(5, true, false), OfACheck);
        assert_eq!(HiddenRows::served(5, false, false), No);
        for (seq, narrowed) in [(0, false), (0, true), (5, true), (5, false)] {
            assert_eq!(
                HiddenRows::served(seq, narrowed, true),
                No,
                "a last segment's answer is no rows"
            );
        }
    }

    /// FUTURE_WORK #647: a prompt pass's hidden rows cross ROTATED and
    /// narrowed to a peer advertising `ROTATED_ROWS`, and only there — never to
    /// an older peer, never a decode step's rows, never a first segment's token
    /// ids — and what arrives decodes to the rows within the width's error.
    #[test]
    fn a_prompt_pass_s_rows_cross_narrowed_only_to_a_peer_that_reads_them() {
        let data = tempfile::tempdir().unwrap();
        let mut config = crate::config::Config::default();
        config.node.data_dir = data.path().to_path_buf();
        config.network.enable_encryption = false;
        let (state, _, _) = SharedState::new(
            config,
            crate::identity::Identity::generate(),
            crate::storage::db::Database::open(tempfile::tempdir().unwrap().path()).unwrap(),
            Arc::new(Mutex::new(crate::inference::executor::ModelExecutor::new())),
            None,
        );
        let insert = |features: u64| {
            let peer = crate::identity::Identity::generate();
            let node = peer.node_id().clone();
            let peer_id = crate::network::transport::node_id_to_peer_id(&node).unwrap();
            let mut cap = crate::health::monitor::tests::capability_for_test();
            cap.node_id = node.clone();
            cap.features = features;
            state.peer_registry.insert(
                node.clone(),
                crate::types::PeerInfo {
                    node_id: node.clone(),
                    addresses: vec![],
                    capability: Some(cap),
                    last_seen: chrono::Utc::now(),
                    latency_ms: Some(10),
                    trust_score: 0.5,
                    peer_id_bytes: Some(peer_id.to_bytes()),
                    ack_srtt_ms: None,
                    active_request_count: 0,
                    first_seen: 0,
                    verified_transaction_count: 0,
                    is_lan_peer: false,
                    goodput_bytes_per_sec: None,
                    goodput_samples: 0,
                },
            );
            (peer_id, node)
        };
        let (reads, reads_node) = insert(swarmllm_types::node::features::ROTATED_ROWS);
        let (older, _) = insert(
            swarmllm_types::node::features::ALL & !swarmllm_types::node::features::ROTATED_ROWS,
        );
        let model_of = |architecture: &str| {
            let model = crate::types::ModelId(format!("rows-of-{architecture}"));
            let meta = serde_json::from_value(serde_json::json!({
                "tensors": {}, "tensor_data_offset": 0, "model_name": null,
                "head_count": 8, "head_count_kv": 8, "block_count": 32,
                "embedding_length": 128, "rope_dim": 16, "rope_freq_base": 10000.0,
                "rms_norm_eps": 1e-5, "architecture": architecture,
            }))
            .unwrap();
            state.gguf_meta.insert(model.clone(), meta);
            model
        };
        let measured = model_of("llama");
        let values: Vec<f32> = (0..24 * 128)
            .map(|i| ((i * 37 % 101) as f32 / 50.0 - 1.0) * if i == 5 { 300.0 } else { 1.0 })
            .collect();
        let rows =
            candle_core::Tensor::from_vec(values.clone(), (1, 24, 128), &candle_core::Device::Cpu)
                .unwrap();
        let q8 = crate::inference::tensor_util::tensor_to_bytes_q8_0(&rows).unwrap();
        let mut forward = base_layer_forward(q8.clone());
        forward.model_id = measured.clone();
        forward.sequence_num = 0;
        forward.layer_range = (10, 20);
        let sent = |f: &LayerForward, peer: &PeerId| {
            protocol::decode_layer_forward(&encode_forward_for_wire(f, peer, &state).unwrap())
                .unwrap()
                .activations
        };
        let narrow = sent(&forward, &reads);
        assert!(
            narrow.len() * 10 < q8.len() * 7,
            "{} bytes against Q8_0's {}",
            narrow.len(),
            q8.len()
        );
        let back: Vec<f32> = crate::inference::tensor_util::bytes_to_tensor(&narrow)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let rms = (values
            .iter()
            .zip(&back)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / values.len() as f32)
            .sqrt();
        assert!(rms < 0.1, "RMS {rms}");
        assert!(crate::inference::tensor_util::activation_shape_matches(
            &q8, &narrow
        ));

        assert_eq!(sent(&forward, &older), q8, "an older peer is sent Q8_0");
        // #672: only a family the encoding was measured on. Gemma 4's rows,
        // rotated, came out of the next layer's norm as noise.
        for unmeasured in [model_of("gemma4"), crate::types::ModelId("unknown".into())] {
            let gemma = LayerForward {
                model_id: unmeasured.clone(),
                ..forward.clone()
            };
            assert_eq!(sent(&gemma, &reads), q8, "{unmeasured:?} keeps Q8_0");
            if check_rows_narrow() {
                let check = LayerForward {
                    sequence_num: 4,
                    ..gemma
                };
                let _marked = state.narrowing_checks(check.request_id);
                assert_eq!(sent(&check, &reads), q8, "and so do its checks");
            }
        }
        let mut step = forward.clone();
        step.sequence_num = 4;
        assert_eq!(
            sent(&step, &reads),
            q8,
            "a check's rows of a reply no attempt here narrows"
        );
        // A reply an attempt here marks (#652): its checks narrow to a reader
        // as a prompt pass's do, never to an older peer, never a one-row step
        // (the encoding keeps a payload's first row at Q8_0), never a first
        // segment's token ids — and only while the mark is held.
        if check_rows_narrow() {
            let marked = state.narrowing_checks(step.request_id);
            assert_eq!(sent(&step, &reads), narrow, "a marked reply's check");
            assert_eq!(sent(&step, &older), q8, "an older peer reads Q8_0");
            let one_row =
                crate::inference::tensor_util::tensor_to_bytes_q8_0(&rows.narrow(1, 0, 1).unwrap())
                    .unwrap();
            let lone = LayerForward {
                activations: one_row.clone(),
                ..step.clone()
            };
            assert_eq!(sent(&lone, &reads), one_row, "a one-row step");
            let mut ids = step.clone();
            ids.layer_range = (0, 10);
            assert_eq!(sent(&ids, &reads), q8, "a first segment's token ids");
            drop(marked);
            assert_eq!(sent(&step, &reads), q8, "the attempt ended");
        }
        let mut first = forward.clone();
        first.layer_range = (0, 10);
        assert_eq!(
            sent(&first, &reads),
            q8,
            "a first segment's input is token ids"
        );
        first.pre_embedded = true;
        assert_ne!(
            sent(&first, &reads),
            q8,
            "pre-embedded rows are hidden rows"
        );

        // Rows that arrived here rotated — a peer's answer handed on to the
        // next segment — reach an older peer as Q8_0, whatever the step.
        let handed_on = LayerForward {
            activations: narrow.clone(),
            sequence_num: 7,
            ..forward.clone()
        };
        let widened = sent(&handed_on, &older);
        assert_eq!(widened.len(), q8.len(), "Q8_0 again");
        assert!(!crate::inference::tensor_util::rows_are_rotated(&widened));
        assert!(crate::inference::tensor_util::bytes_to_tensor(&widened).is_ok());
        assert_eq!(
            sent(&handed_on, &reads),
            narrow,
            "a peer that reads them takes them as they are"
        );

        // The coordinator narrows a prompt pass's rows off its async thread
        // (security review 2026-12-20) to the same bytes the gate makes, and
        // the gate then finds nothing left to do.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let off_thread = runtime
            .block_on(rows_as_read_by_off_thread(
                q8.clone(),
                true,
                &measured,
                &reads_node,
                &state,
            ))
            .unwrap();
        assert_eq!(off_thread, narrow);

        // A computer that has not read the model's header yet reads it here,
        // or the first reply after a start would cross as Q8_0 for good
        // (#672): the gate itself asks memory alone.
        use candle_core::quantized::gguf_file::{self, Value};
        let on_disk = crate::types::ModelId("header-only-on-disk".into());
        let says: Vec<(&str, Value)> = vec![
            ("general.architecture", Value::String("llama".into())),
            ("llama.attention.head_count", Value::U32(8)),
            ("llama.attention.head_count_kv", Value::U32(8)),
            ("llama.block_count", Value::U32(32)),
            ("llama.embedding_length", Value::U32(128)),
            ("llama.attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ];
        let says: Vec<(&str, &Value)> = says.iter().map(|(k, v)| (*k, v)).collect();
        let dir = state.model_dir(&on_disk.0);
        std::fs::create_dir_all(&dir).unwrap();
        let mut header =
            std::fs::File::create(dir.join(crate::model::shard::HEADER_FILENAME)).unwrap();
        gguf_file::write(&mut header, &says, &[]).unwrap();
        drop(header);
        assert!(!rows_may_rotate(&on_disk, &state), "control: not read yet");
        let first_reply = runtime
            .block_on(rows_as_read_by_off_thread(
                q8.clone(),
                true,
                &on_disk,
                &reads_node,
                &state,
            ))
            .unwrap();
        assert_eq!(first_reply, narrow);
        let ready = LayerForward {
            activations: off_thread,
            ..forward.clone()
        };
        assert_eq!(sent(&ready, &reads), narrow);
        let not_rows = runtime
            .block_on(rows_as_read_by_off_thread(
                q8.clone(),
                false,
                &measured,
                &reads_node,
                &state,
            ))
            .unwrap();
        assert_eq!(
            not_rows, q8,
            "rows that are not a prompt pass's go as they came"
        );

        // #757: a Gemma's worker writes 8-bit floats, whatever the step. They
        // go as they are to a peer that reads them and as Q8_0 to any other.
        use crate::inference::{model_arch::ModelArch, tensor_util::rows_to_bytes};
        assert_eq!(rows_to_bytes(&rows, &ModelArch::Llama).unwrap(), q8);
        let floats = rows_to_bytes(&rows, &ModelArch::Gemma3).unwrap();
        assert_eq!(floats.len(), q8.len(), "no more bytes than Q8_0");
        assert_ne!(floats, q8);
        let (reads_floats, floats_node) = insert(swarmllm_types::node::features::FLOAT8_ROWS);
        let model_id = model_of("gemma3");
        for sequence_num in [0, 4] {
            let gemma = LayerForward {
                activations: floats.clone(),
                model_id: model_id.clone(),
                sequence_num,
                ..forward.clone()
            };
            assert_eq!(sent(&gemma, &reads_floats), floats);
            let widened = sent(&gemma, &reads);
            assert_eq!(widened.len(), q8.len());
            assert_eq!(widened[..12], q8[..12], "the same shape");
            assert_eq!(widened[12..16], q8[12..16], "Q8_0");
        }
        // A serving node's answer asks the same question itself.
        let answer = |peer| {
            runtime
                .block_on(answer_in_an_encoding_it_reads(floats.clone(), peer, &state))
                .unwrap()
        };
        assert_eq!(answer(Some(&floats_node)), floats);
        for older in [Some(&reads_node), None] {
            assert_eq!(answer(older)[12..16], q8[12..16], "{older:?} reads Q8_0");
        }
        // Only rows are re-encoded, and only whole: a prompt's text and a
        // frame cut from a longer payload go as they are, whatever they begin
        // with (security review, 2026-12-25).
        let text = LayerForward {
            activations: floats.clone(),
            layer_range: (0, 10),
            ..forward.clone()
        };
        assert_eq!(sent(&text, &reads), floats);
        let frame = LayerForward {
            activations: floats.clone(),
            chunk_meta: Some(crate::types::ChunkMeta {
                chunk_idx: 1,
                total_chunks: 3,
            }),
            ..forward.clone()
        };
        assert!(rows_as_read_by(&frame, Some(&reads_node), &state).is_none());
    }

    /// FUTURE_WORK #574: the gate is the one place the ask is SET — on the
    /// forward starting a pass of a segment this node's attempt asks that peer
    /// for, to a peer that reads it; the decode steps after it carry nothing.
    #[test]
    fn the_gate_asks_a_peer_for_the_slice_its_attempt_asks_for() {
        let mut config = crate::config::Config::default();
        config.network.enable_encryption = false;
        let (state, _, _) = SharedState::new(
            config,
            crate::identity::Identity::generate(),
            crate::storage::db::Database::open(tempfile::tempdir().unwrap().path()).unwrap(),
            Arc::new(Mutex::new(crate::inference::executor::ModelExecutor::new())),
            None,
        );
        let peer = crate::identity::Identity::generate();
        let node = peer.node_id().clone();
        let peer_id = crate::network::transport::node_id_to_peer_id(&node).unwrap();
        let mut cap = crate::health::monitor::tests::capability_for_test();
        cap.node_id = node.clone();
        cap.features = swarmllm_types::node::features::FRESH_SLICE;
        state.peer_registry.insert(
            node.clone(),
            crate::types::PeerInfo {
                node_id: node.clone(),
                addresses: vec![],
                capability: Some(cap),
                last_seen: chrono::Utc::now(),
                latency_ms: Some(10),
                trust_score: 0.5,
                peer_id_bytes: Some(peer_id.to_bytes()),
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: false,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );
        let mut forward = base_layer_forward(vec![5u8; 32]);
        forward.index_pos = 0;
        forward.truncate_kv_to = None;
        forward.prompt_span = None;
        let segment = crate::types::PipelineSegment {
            node_id: node.clone(),
            shard_id: crate::types::ShardId {
                model_id: forward.model_id.clone(),
                index: 0,
            },
            layer_range: forward.layer_range,
            fresh_slice: true,
        };
        let sent = |f: &LayerForward| {
            protocol::decode_layer_forward(&encode_forward_for_wire(f, &peer_id, &state).unwrap())
                .unwrap()
                .fresh_slice
        };
        assert!(!sent(&forward), "no attempt asks yet");
        let asking = state.asking_fresh(forward.request_id, &forward.model_id, &[segment]);
        assert!(sent(&forward), "the pass that starts the segment");
        // Sent, so a view in answer is the peer declining it.
        state.note_fresh_slice_answer(
            forward.request_id,
            &node,
            Some(crate::types::HowServed {
                layers: crate::types::LayersFrom::Copy,
                load_us: 0,
                worker_us: 0,
            }),
        );
        assert!(state.fresh_slice_declined_lately(&node, &forward.model_id));
        let mut step = forward.clone();
        step.index_pos = 9;
        assert!(!sent(&step), "a decode step");
        // Without the bit the ask is dropped at the same gate.
        state
            .peer_registry
            .get_mut(&node)
            .unwrap()
            .capability
            .as_mut()
            .unwrap()
            .features = 0;
        assert!(!sent(&forward), "a peer that cannot read it");
        drop(asking);
    }

    #[test]
    fn chunk_layer_forward_passthrough_when_under_threshold() {
        let forward = base_layer_forward(vec![0u8; 1024]);
        let chunks = chunk_layer_forward(&forward, 2048);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].activations, forward.activations);
        assert!(chunks[0].chunk_meta.is_none());
    }

    #[test]
    fn chunk_layer_forward_passthrough_at_exact_size() {
        let forward = base_layer_forward(vec![0u8; 2048]);
        let chunks = chunk_layer_forward(&forward, 2048);
        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].chunk_meta.is_none());
    }

    #[test]
    fn chunk_layer_forward_splits_into_k_equal_chunks() {
        let mut activations = Vec::with_capacity(8 * 1024);
        for i in 0..(8 * 1024) {
            activations.push((i & 0xFF) as u8);
        }
        let forward = base_layer_forward(activations.clone());
        let chunks = chunk_layer_forward(&forward, 2048);
        assert_eq!(chunks.len(), 4);
        for (idx, c) in chunks.iter().enumerate() {
            let cm = c.chunk_meta.expect("chunk should have chunk_meta");
            assert_eq!(cm.chunk_idx as usize, idx);
            assert_eq!(cm.total_chunks, 4);
            assert_eq!(c.activations.len(), 2048);
            assert_eq!(c.request_id, forward.request_id);
        }
        // Reassembling must equal the original.
        let reassembled: Vec<u8> = chunks
            .iter()
            .flat_map(|c| c.activations.iter().copied())
            .collect();
        assert_eq!(reassembled, activations);
    }

    #[test]
    fn chunk_layer_forward_handles_uneven_final_chunk() {
        let activations = vec![0xCDu8; 5000];
        let forward = base_layer_forward(activations.clone());
        let chunks = chunk_layer_forward(&forward, 2048);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].activations.len(), 2048);
        assert_eq!(chunks[1].activations.len(), 2048);
        assert_eq!(chunks[2].activations.len(), 904);
        assert!(chunks[2].chunk_meta.unwrap().is_final());
    }
}
