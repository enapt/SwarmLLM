use std::io;

use async_trait::async_trait;
use futures::prelude::*;
use libp2p::request_response;
use libp2p::StreamProtocol;

#[cfg(test)]
use crate::types::{LayerForward, LayerResult, ModelId, NetworkFinishReason, TensorFormat};
use crate::types::{ShardRequest, ShardResponse, SwarmMessage};

/// Protocol ID for SwarmLLM unified request/response (JSON control + binary tensor).
pub const PROTOCOL_ID: &str = "/swarmllm/1.0.0";

/// GossipSub topic for model coordination (shard announcements, capacity updates).
pub const TOPIC_MODELS: &str = "swarm/models";

/// GossipSub topic for credit balance gossip.
pub const TOPIC_CREDITS: &str = "swarm/credits";

/// GossipSub topic for network health.
pub const TOPIC_HEALTH: &str = "swarm/health";

/// GossipSub topic for identity/nickname announcements.
pub const TOPIC_IDENTITY: &str = "swarm/identity";

/// GossipSub topic for device pool management.
pub const TOPIC_POOLS: &str = "swarm/pools";

/// GossipSub topic for regional shard summaries and demand gossip.
pub const TOPIC_REGIONS: &str = "swarm/regions";

/// The GossipSub topic to use for `base` on this node's network.
///
/// **A private network must not share topics with the public one.** Only the
/// gossip *encryption key* was derived from `network.gossip_network_id`, while
/// the topic names were fixed — so a node on a private network subscribed to
/// exactly the same topics, its messages reached every public node, and each of
/// them rejected the lot with "Rejecting unsigned/invalid gossip message —
/// Decryption failed". Measured 2026-08-09: 97 such warnings in 40 minutes on a
/// node that simply had private-network neighbours on its LAN. Bandwidth,
/// decrypt attempts and a stream of alarming warnings, all for a configuration
/// difference that is not an error.
///
/// `None` — the default, the public swarm — returns the base name unchanged, so
/// the topics every existing node is subscribed to are byte-identical and this
/// is not a wire break. A configured id scopes the topic, which is what makes
/// the separation real rather than key-deep.
pub fn topic_for_network(base: &str, network_id: Option<&str>) -> String {
    match network_id {
        None => base.to_string(),
        Some(id) => format!("{base}/{id}"),
    }
}

#[cfg(test)]
mod topic_scoping_tests {
    use super::*;

    /// The public swarm's topic names must not move: every node already running
    /// is subscribed to these exact strings.
    #[test]
    fn the_public_network_keeps_the_bare_topic_names() {
        assert_eq!(topic_for_network(TOPIC_MODELS, None), "swarm/models");
        assert_eq!(topic_for_network(TOPIC_CREDITS, None), "swarm/credits");
        assert_eq!(topic_for_network(TOPIC_REGIONS, None), "swarm/regions");
    }

    /// A private network gets its own topics, so its traffic never reaches a
    /// public node to be rejected.
    #[test]
    fn a_private_network_gets_its_own_topics() {
        assert_eq!(
            topic_for_network(TOPIC_MODELS, Some("my-lab")),
            "swarm/models/my-lab"
        );
        assert_ne!(
            topic_for_network(TOPIC_MODELS, Some("my-lab")),
            topic_for_network(TOPIC_MODELS, None)
        );
    }

    /// Two different private networks must not collide with each other either.
    #[test]
    fn two_private_networks_do_not_share_topics() {
        assert_ne!(
            topic_for_network(TOPIC_HEALTH, Some("a")),
            topic_for_network(TOPIC_HEALTH, Some("b"))
        );
    }
}

/// Maximum message size for request_response protocol (256 MB).
const MAX_MESSAGE_SIZE: usize = 256 * 1024 * 1024;
/// Maximum JSON control message size (4 MB).
const MAX_JSON_MSG_SIZE: usize = 4 * 1024 * 1024;
/// Shard transfer chunk size — used by acquisition, download, and serve paths.
///
/// **8 MiB, reduced from 32 MiB (2026-09-06).** Peers were killing connections
/// with quinn's `too many gaps in stream buffer`, and 14 of the 16 relevant
/// kills in a three-day log followed a shard request from that same peer
/// 6.6–26.2 s earlier, clustered tightly at 24–26 s — the signature of a
/// fixed-size transfer dying at a reproducible point rather than a flaky link.
/// Six peers, one of them on the LAN.
///
/// **The cause was never the link, and this constant is not the fix.** It was
/// a regression in quinn-proto 0.11.17 (quinn-rs/quinn#2809, fixed by #2814 in
/// 0.11.18): the receive assembler's defragment left contiguous buffers as
/// separate entries and its 1024-entry guard counted THOSE, so a stream with no
/// gap at all was refused once its reader fell ~2048 packets behind — and the
/// refusal closes the whole CONNECTION, with every request on it. That is why
/// the kills clustered at a fixed point in a transfer and why a LAN peer hit
/// it. It also dropped a computed 28.8 MB prompt-pass result on its way back to
/// a coordinator (2026-09-25), which then waited out the client. 0.11.18 is
/// pinned in `Cargo.lock` and `the_quic_library_is_past_the_stream_buffer_regression`
/// keeps it there. A smaller chunk only meant fewer draws.
///
/// It is independently worth having: 32 MiB was held in memory on both sides,
/// gave no progress within a chunk, and a peer retry restarts at offset 0
/// (`handle_shard_transfer_retry`), so a late failure discarded a whole chunk's
/// transfer.
///
/// **Safe to change in a mixed-version swarm, in both directions.** The
/// requester's continuation loop advances by the bytes it ACTUALLY received
/// (`new_offset = offset + chunk_len` in `network::manager::requests`), and the
/// serve side clamps with `chunk_size.min(SHARD_CHUNK_SIZE)` — so an older peer
/// asking for 32 MiB is simply served 8, and a newer peer asking an older one
/// for 8 gets 8. Neither side needs a feature bit.
pub const SHARD_CHUNK_SIZE: u64 = 8 * 1024 * 1024;

/// Maximum activation payload size in layer results (128 MB).
pub(super) const MAX_ACTIVATION_SIZE: usize = 128 * 1024 * 1024;

/// Maximum token count in a single layer result (OOM guard).
pub(super) const MAX_RESULT_TOKENS: usize = 65536;

/// Maximum number of speculative draft tokens accepted in a `LayerForward`
/// 0x03 trailer: the rows of the largest tree of guesses
/// (`draft_tree::MAX_TREE_ROWS`, #134), 2 KB of ids. Defended in both the
/// plaintext (`layer_forward.rs`) and encrypted (`encrypted.rs`) decoders so
/// `Vec::with_capacity(num_drafts)` stays bounded against malicious peers
/// (R107). A CHAIN still carries at most
/// `config::inference::MAX_GUESSES_PER_CHECK` (16) — what a release before
/// trees accepts (32) — and only a peer advertising `features::DRAFT_TREES`
/// is sent more. A tree's tail walks it, so the logits reply stays under
/// [`MAX_SPEC_LOGITS_POSITIONS`].
pub(super) const MAX_DRAFT_TOKENS: usize = crate::inference::draft_tree::MAX_TREE_ROWS;

/// The most positions a check answered with logits may carry: what a
/// coordinator decodes (`layer_result.rs`) and what a tail runs before it
/// computes them (`model_worker::spec_rows_fit_the_answer`) — one figure, so a
/// holder never builds a reply no coordinator reads. An honest chain is at most
/// `config::MAX_GUESSES_PER_CHECK` (16) guesses + 1 row.
pub(crate) const MAX_SPEC_LOGITS_POSITIONS: usize = 32;

/// Codec for SwarmLLM request/response protocol using serde_json.
///
/// Compression knobs (all opt-in on the *send* side; the *receive* side
/// always handles both compressed and raw frames so a node with the flag
/// off can still decode payloads from a peer that has it on):
///
/// - `compress_tensors`: zstd-compress activation tensor payloads above
///   `compress_threshold` bytes (wire tag 0x02). Default on.
/// - `compress_prefix_kv`: zstd-compress cross-node prefix-KV snapshots
///   above `compress_threshold` bytes (wire tag 0x04, flag=2). Default
///   off — only worth flipping when the WAN bench shows wire size is the
///   binding constraint (localhost's RTT-vs-wire trade is roughly neutral).
///
/// Decompression of incoming compressed payloads always works regardless
/// of the send-side flag.
#[derive(Debug, Clone)]
pub struct SwarmCodec {
    /// Whether to compress outgoing tensor payloads.
    pub compress_tensors: bool,
    /// Whether to compress outgoing prefix-KV snapshot payloads
    /// (`SwarmResponse::PrefixKvData`). Off by default — see
    /// `docs/plans/archive/distributed_inference_speedup.md` § Deferred for the
    /// localhost-vs-WAN trade.
    pub compress_prefix_kv: bool,
    /// Zstd compression level (1-22). Shared between tensor and prefix-KV.
    pub compress_level: i32,
    /// Minimum payload size in bytes to trigger compression. Shared
    /// between tensor and prefix-KV (the call site only attempts compression
    /// when the relevant flag is on, so a single threshold is fine).
    pub compress_threshold: usize,
    /// Where distributed-inference bytes are counted, when this codec belongs
    /// to a running node.
    ///
    /// The codec is the only place that sees what actually goes on the wire:
    /// tensor payloads are zstd-compressed here when `compress_tensors` is on,
    /// which it is by default, so a counter at the send site would report bytes
    /// the interface never carried. `None` in `Default` and in tests, so the
    /// codec stays constructible with no node behind it.
    pub inference_traffic: Option<std::sync::Arc<crate::network::bandwidth::InferenceTraffic>>,
    /// Where every frame is counted by kind, both ways — what the direct part
    /// of this node's traffic is made of (`network::bandwidth::DirectKindMeter`).
    /// `None` in `Default` and in tests, like `inference_traffic`.
    pub direct_traffic: Option<std::sync::Arc<crate::network::bandwidth::DirectKindMeter>>,
}

/// The kind a request is counted under in `DirectKindMeter`: a message's own
/// variant name, else the frame's.
pub(crate) fn request_kind(req: &SwarmRequest) -> &'static str {
    match req {
        SwarmRequest::Message(m) | SwarmRequest::Packed(m) => m.kind_name(),
        SwarmRequest::ShardTransfer(_) => "ShardTransfer",
        SwarmRequest::TensorPayload(_) => "TensorPayload",
        SwarmRequest::RelayedTensor(_) => "RelayedTensor",
        SwarmRequest::PrefixKvFetch(_) => "PrefixKvFetch",
        SwarmRequest::ModelHeaderFetch(_) => "ModelHeaderFetch",
    }
}

/// The kind a response is counted under — see [`request_kind`].
pub(crate) fn response_kind(resp: &SwarmResponse) -> &'static str {
    match resp {
        SwarmResponse::Message(m) => m.kind_name(),
        SwarmResponse::ShardData(_) => "ShardData",
        SwarmResponse::Ack => "Ack",
        SwarmResponse::Dropped => "Dropped",
        SwarmResponse::TensorPayload(_) => "TensorPayload",
        SwarmResponse::PrefixKvData(_) => "PrefixKvData",
        SwarmResponse::ModelHeaderData(_) => "ModelHeaderData",
    }
}

/// This protocol's own frame header: one tag byte and a four-byte big-endian
/// length. Counted as part of a message's cost, and counted the same way in
/// both directions — `read_wire_frame` has already consumed it by the time the
/// body is in hand, so the read side adds it back rather than reporting a
/// slightly smaller message than the write side did.
const WIRE_FRAME_HEADER_LEN: usize = 5;

/// Is this request distributed-inference traffic, for the traffic split?
///
/// **Shard transfers are deliberately excluded** — they have their own counters
/// at the choke point that applies `resources.max_bandwidth_mbps`, and counting
/// them twice would make the categories exceed the transport total and push the
/// remainder to absent.
///
/// **`RelayedTensor` is excluded too**: it is somebody else's inference passing
/// through this node, already reported as `relay_bytes_forwarded`. Folding it in
/// here would tell a user their own work was using a line that relaying was.
fn counts_as_inference(req: &SwarmRequest) -> bool {
    match req {
        SwarmRequest::TensorPayload(_) => true,
        // The fast path a node holding a whole model serves on: the reply comes
        // back a token at a time as ordinary messages, and on such a node it is
        // most of what inference costs. Leaving it out reported a busy server as
        // nearly idle.
        SwarmRequest::Message(m) => matches!(
            **m,
            crate::types::SwarmMessage::StreamingToken(_)
                | crate::types::SwarmMessage::RemoteGenerateRequest(_)
                | crate::types::SwarmMessage::ResendTokens(_)
                | crate::types::SwarmMessage::RequesterGuesses(_)
                | crate::types::SwarmMessage::CancelInference(_)
                | crate::types::SwarmMessage::KeepReply(_)
                | crate::types::SwarmMessage::ReplyKept(_)
                | crate::types::SwarmMessage::HopTimings(_)
                | crate::types::SwarmMessage::PromptProgress(_)
        ),
        SwarmRequest::ShardTransfer(_)
        | SwarmRequest::Packed(_)
        | SwarmRequest::RelayedTensor(_)
        | SwarmRequest::PrefixKvFetch(_)
        | SwarmRequest::ModelHeaderFetch(_) => false,
    }
}

impl Default for SwarmCodec {
    fn default() -> Self {
        Self {
            compress_tensors: true,
            compress_prefix_kv: false,
            compress_level: 1,
            compress_threshold: 1024,
            inference_traffic: None,
            direct_traffic: None,
        }
    }
}

/// Request type for the request_response protocol.
#[derive(Debug, Clone)]
pub enum SwarmRequest {
    Message(Box<SwarmMessage>),
    /// The same, to be written packed (`packed`, #806): only for a computer that says
    /// it reads it (`features::More::READS_PACKED`). It arrives as a [`Self::Message`].
    Packed(Box<SwarmMessage>),
    ShardTransfer(ShardRequest),
    /// Binary tensor data (LayerForward or LayerResult, already encoded).
    /// Sent as raw bytes to avoid JSON overhead on large activation tensors.
    TensorPayload(Vec<u8>),
    /// NETWORKING_PLAN tensor relay — a tensor forward/result routed through a
    /// relay because the sender can't reach the target directly. The relay
    /// forwards `sealed` blindly to `relay_to`; only `relay_to` can open it
    /// (ephemeral-sealed for its static key). Never JSON-encoded — see the
    /// `WIRE_TAG_RELAYED_TENSOR` codec path.
    RelayedTensor(RelayedTensor),
    /// Item 8 Phase 2: cross-node KV-block fetch request. JSON-encoded
    /// because the payload is small (model_id + 32-byte hash). The matching
    /// response is `SwarmResponse::PrefixKvData`, carrying the serialized
    /// `KvSnapshot` as a binary frame so the large reply avoids JSON
    /// inflation.
    PrefixKvFetch(PrefixKvFetchReq),
    /// #589: a piece of a model's header (`gguf_header.bin`). JSON-encoded (a
    /// model id and an offset); the answer is `SwarmResponse::ModelHeaderData`,
    /// a binary frame. Sent only to a holder of a part of the model advertising
    /// `features::SERVES_MODEL_HEADER`.
    ModelHeaderFetch(ModelHeaderFetchReq),
}

/// NETWORKING_PLAN tensor relay envelope (`SwarmRequest::RelayedTensor`). Carries
/// a cleartext routing header the relay forwards on, plus the target-sealed
/// tensor bytes the relay can't read. `sealed` is an ephemeral-sealed, already-
/// encoded `LayerForward` (`is_result=false`) or `LayerResult` (`is_result=true`)
/// — see `crypto::relay_seal::{seal,open}_relayed_tensor`.
#[derive(Debug, Clone)]
pub struct RelayedTensor {
    pub relay_to: crate::types::NodeId,
    pub origin: crate::types::NodeId,
    pub request_id: uuid::Uuid,
    /// false = LayerForward (coordinator→server), true = LayerResult (return).
    pub is_result: bool,
    pub ephemeral_pub: [u8; 32],
    pub sealed: Vec<u8>,
}

/// Encode a `RelayedTensor` frame BODY (no tag/length header — the codec adds
/// those). Layout: `[relay_to:32][origin:32][request_id:16][is_result:1][ephemeral_pub:32][sealed…]`.
pub fn encode_relayed_tensor(rt: &RelayedTensor) -> Vec<u8> {
    let mut buf = Vec::with_capacity(RELAYED_TENSOR_HEADER_LEN + rt.sealed.len());
    buf.extend_from_slice(&rt.relay_to.0);
    buf.extend_from_slice(&rt.origin.0);
    buf.extend_from_slice(rt.request_id.as_bytes());
    buf.push(rt.is_result as u8);
    buf.extend_from_slice(&rt.ephemeral_pub);
    buf.extend_from_slice(&rt.sealed);
    buf
}

/// Decode a `RelayedTensor` frame body. Errors if too short to hold the header.
pub fn decode_relayed_tensor(buf: &[u8]) -> io::Result<RelayedTensor> {
    if buf.len() < RELAYED_TENSOR_HEADER_LEN {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "RelayedTensor frame too short",
        ));
    }
    let mut relay_to = [0u8; 32];
    relay_to.copy_from_slice(&buf[0..32]);
    let mut origin = [0u8; 32];
    origin.copy_from_slice(&buf[32..64]);
    let mut rid = [0u8; 16];
    rid.copy_from_slice(&buf[64..80]);
    let is_result = buf[80] != 0;
    let mut ephemeral_pub = [0u8; 32];
    ephemeral_pub.copy_from_slice(&buf[81..113]);
    let sealed = buf[RELAYED_TENSOR_HEADER_LEN..].to_vec();
    Ok(RelayedTensor {
        relay_to: crate::types::NodeId(relay_to),
        origin: crate::types::NodeId(origin),
        request_id: uuid::Uuid::from_bytes(rid),
        is_result,
        ephemeral_pub,
        sealed,
    })
}

/// Response type for the request_response protocol.
#[derive(Debug, Clone)]
pub enum SwarmResponse {
    Message(Box<SwarmMessage>),
    ShardData(ShardResponse),
    Ack,
    /// The message reached this node and was NOT accepted: the dispatcher
    /// could not take it (backpressure). Sent instead of `Ack` for a
    /// `StreamingToken` from a peer advertising `features::RESEND_TOKENS`,
    /// which re-sends the token from its retained reply. Before this existed
    /// a dropped token was acknowledged as delivered (gotcha #438) — an
    /// acknowledgement must come from the code that actually accepted the
    /// message. Never sent to an older peer, which could not decode it.
    Dropped,
    /// Binary tensor response data (already encoded).
    TensorPayload(Vec<u8>),
    /// Item 8 Phase 2: cross-node KV-block fetch response. `None` means
    /// the serving peer doesn't hold the requested block (negative cache).
    /// `Some(bytes)` is a serialized `KvSnapshot` (see `KV_SNAPSHOT_MAGIC`).
    PrefixKvData(PrefixKvDataResp),
    /// #589: the answer to `SwarmRequest::ModelHeaderFetch` — `None` where the
    /// peer does not serve it (no part 0, the model kept on that computer, a
    /// metered connection, too many asks at once).
    ModelHeaderData(ModelHeaderDataResp),
}

/// #589: ask a holder of a model's parts for the piece of its header starting
/// at `offset` (0 first: that answer says how long the header is).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ModelHeaderFetchReq {
    pub request_id: uuid::Uuid,
    pub model_id: crate::types::ModelId,
    pub offset: u64,
}

/// #589: the answer to a [`ModelHeaderFetchReq`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelHeaderDataResp {
    pub request_id: uuid::Uuid,
    pub answer: crate::types::HeaderAnswer,
}

/// #589: the most bytes one [`crate::types::HeaderPiece`] carries — a shard
/// chunk's.
pub const MODEL_HEADER_PIECE_BYTES: u64 = SHARD_CHUNK_SIZE;

/// Phase 2: wire request for a cross-node prefix KV fetch.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PrefixKvFetchReq {
    pub request_id: uuid::Uuid,
    pub model_id: crate::types::ModelId,
    pub block_hash: [u8; 32],
}

/// Phase 2: wire response carrying a serialized `KvSnapshot`, or `None`
/// if the serving peer doesn't have the requested block anymore (eviction
/// race). `request_id` echoes the fetcher's ID for correlation on the
/// off-chance the caller is multiplexing multiple requests on one
/// substream (not today, but the field is cheap and future-proof).
#[derive(Debug, Clone)]
pub struct PrefixKvDataResp {
    pub request_id: uuid::Uuid,
    pub payload: Option<Vec<u8>>,
}

/// Wire format type tags for the unified codec.
/// First byte of each message distinguishes JSON from binary tensor payloads.
const WIRE_TAG_JSON: u8 = 0x00;
const WIRE_TAG_TENSOR: u8 = 0x01;
/// Zstd-compressed tensor payload. Peers that don't recognize this tag will
/// reject the message, but all nodes running this version or later support it.
const WIRE_TAG_TENSOR_COMPRESSED: u8 = 0x02;
/// Binary shard data frame: [tag][4B total_size_le][data...]
/// Avoids JSON serialization overhead for large shard chunks (32MB+).
const WIRE_TAG_SHARD: u8 = 0x03;
/// Item 8 Phase 2: cross-node prefix KV snapshot binary frame:
///   [tag][4B payload_len_be][16B request_id UUID][1B flag][data...]
/// Flag=0: no payload (miss).
/// Flag=1: `data` is a raw serialized `KvSnapshot`.
/// Flag=2: `data` is a zstd-compressed serialized `KvSnapshot`
///         (gated on `SwarmCodec::compress_prefix_kv`; the receive side
///         always decompresses regardless).
/// Avoids JSON inflation on multi-MB KV payloads.
const WIRE_TAG_PREFIX_KV: u8 = 0x04;

/// NETWORKING_PLAN tensor relay — a distributed-pipeline tensor forward/result
/// routed through a relay. Binary frame (tensors are large + already sealed):
/// `[relay_to:32][origin:32][request_id:16][is_result:1][ephemeral_pub:32][sealed…]`.
/// Feature-gated (`features::TENSOR_RELAY`) — only sent to peers that advertise
/// support, so an older node never receives an unknown tag.
const WIRE_TAG_RELAYED_TENSOR: u8 = 0x06;

/// #589: a [`ModelHeaderDataResp`] frame:
/// `[16B request_id][1B flag: 0 declined, 1 a piece, 2 busy]` then, flag 1 only,
/// `[8B header_len LE][8B offset LE][bytes…]`.
/// Response-only, and an answer to a request only a node advertising
/// `features::SERVES_MODEL_HEADER` is sent, so no older node reads it.
const WIRE_TAG_MODEL_HEADER: u8 = 0x07;

/// A [`SwarmRequest::Packed`]: the JSON of a [`WIRE_TAG_JSON`] frame through
/// `packed::pack`. Request-only; written only to a node advertising
/// `features::More::READS_PACKED`.
const WIRE_TAG_PACKED: u8 = 0x08;

/// The fixed part of a [`WIRE_TAG_MODEL_HEADER`] piece's body before its bytes.
const MODEL_HEADER_FIXED_LEN: usize = 16 + 1 + 8 + 8;

/// Fixed header length of a `WIRE_TAG_RELAYED_TENSOR` frame body (everything
/// before `sealed`): 32 + 32 + 16 + 1 + 32.
const RELAYED_TENSOR_HEADER_LEN: usize = 32 + 32 + 16 + 1 + 32;

/// Request-codec wire tags whose bodies are large binary payloads and therefore
/// get the `MAX_MESSAGE_SIZE` frame limit in `read_wire_frame` (everything else
/// is capped at the small `MAX_JSON_MSG_SIZE`). `WIRE_TAG_RELAYED_TENSOR` MUST
/// stay here or every large relayed prefill forward would be rejected as
/// oversized on the receiver. RelayedTensor is request-only.
const REQUEST_LARGE_TAGS: &[u8] = &[
    WIRE_TAG_TENSOR,
    WIRE_TAG_TENSOR_COMPRESSED,
    WIRE_TAG_RELAYED_TENSOR,
];

/// Response-codec counterpart of `REQUEST_LARGE_TAGS`. Shard + prefix-KV frames
/// are response-only, so they belong here rather than in the request set.
const RESPONSE_LARGE_TAGS: &[u8] = &[
    WIRE_TAG_TENSOR,
    WIRE_TAG_TENSOR_COMPRESSED,
    WIRE_TAG_SHARD,
    WIRE_TAG_PREFIX_KV,
    WIRE_TAG_MODEL_HEADER,
];

/// Read a wire frame header (tag byte + 4-byte BE length) and body from a stream.
/// `large_tags` lists tag values that get the larger `MAX_MESSAGE_SIZE` limit;
/// all other tags are capped at `MAX_JSON_MSG_SIZE`.
async fn read_wire_frame<T: AsyncRead + Unpin + Send>(
    io: &mut T,
    label: &str,
    large_tags: &[u8],
) -> io::Result<(u8, Vec<u8>)> {
    tracing::trace!("DIAG: codec {label} waiting for tag");
    let mut tag_buf = [0u8; 1];
    io.read_exact(&mut tag_buf).await?;

    let mut len_buf = [0u8; 4];
    io.read_exact(&mut len_buf).await?;
    let len = u32::from_be_bytes(len_buf) as usize;
    tracing::trace!(tag = tag_buf[0], len, "DIAG: codec {label} header");

    // A header piece is never past its own cap, so it is not read past it
    // either (#589, security review 2026-12-13).
    let max_for_tag = if tag_buf[0] == WIRE_TAG_MODEL_HEADER && large_tags.contains(&tag_buf[0]) {
        MODEL_HEADER_FIXED_LEN + MODEL_HEADER_PIECE_BYTES as usize
    } else if large_tags.contains(&tag_buf[0]) {
        MAX_MESSAGE_SIZE
    } else {
        MAX_JSON_MSG_SIZE
    };
    if len > max_for_tag {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{label} too large"),
        ));
    }

    // Grow as bytes actually arrive rather than trusting the declared length.
    //
    // `vec![0u8; len]` allocated the full declared size before a single byte of
    // payload had been read, so any peer that completed a Noise handshake could
    // send a 5-byte header claiming 256 MiB and cost us that much memory per
    // stream, at essentially zero cost to itself (external security review,
    // 2026-07-28). The size cap was already enforced above, which bounds a
    // single frame — but not the asymmetry.
    //
    // Reading in bounded steps makes our allocation track the data the peer has
    // actually delivered: a liar who declares 256 MiB and then stalls costs us
    // one step, not 256 MiB. An honest sender is unaffected — the Vec's
    // amortised growth means the same number of bytes end up in the same buffer.
    const READ_STEP: usize = 1024 * 1024;
    let mut buf: Vec<u8> = Vec::new();
    while buf.len() < len {
        let step = READ_STEP.min(len - buf.len());
        let start = buf.len();
        buf.resize(start + step, 0);
        io.read_exact(&mut buf[start..]).await?;
    }
    Ok((tag_buf[0], buf))
}

/// Decompress a zstd-compressed tensor payload with diagnostic tracing.
pub(super) fn decompress_tensor_payload(buf: Vec<u8>, label: &str) -> io::Result<Vec<u8>> {
    let decompressed = compression::decompress_tensor(&buf).map_err(|e| {
        tracing::error!(
            compressed_len = buf.len(),
            "DIAG: {label} tensor decompression failed: {e}"
        );
        io::Error::new(io::ErrorKind::InvalidData, e)
    })?;
    tracing::debug!(
        compressed_len = buf.len(),
        decompressed_len = decompressed.len(),
        ratio = format_args!(
            "{:.1}x",
            decompressed.len() as f64 / buf.len().max(1) as f64
        ),
        "DIAG: {label} tensor decompressed"
    );
    Ok(decompressed)
}

/// The picture's rows in `msg`: only a computer that reads them as bytes is sent
/// any (`VisionEncodeRequest::takes_binary_rows`). An answer without rows, "not
/// read here", is the message every release reads.
fn picture_rows_to_send(msg: &SwarmMessage) -> Option<&crate::types::VisionEncodeResponse> {
    match msg {
        SwarmMessage::VisionEncodeResponse(answer) if answer.num_tokens > 0 => Some(answer),
        _ => None,
    }
}

/// Build a JSON wire frame: [WIRE_TAG_JSON][4B BE length][JSON bytes].
fn build_json_frame<T: serde::Serialize>(msg: &T, label: &str) -> io::Result<Vec<u8>> {
    json_frame(WIRE_TAG_JSON, msg, label)
}

/// [`build_json_frame`] under `tag`: [`WIRE_TAG_PACKED`] packs the JSON.
fn json_frame<T: serde::Serialize>(tag: u8, msg: &T, label: &str) -> io::Result<Vec<u8>> {
    let data =
        serde_json::to_vec(msg).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    if data.len() > MAX_JSON_MSG_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "JSON {label} too large: {} bytes (max {})",
                data.len(),
                MAX_JSON_MSG_SIZE
            ),
        ));
    }
    let data = match tag {
        WIRE_TAG_PACKED => packed::pack(&data).unwrap_or(data),
        _ => data,
    };
    let len = (data.len() as u32).to_be_bytes();
    let mut frame = Vec::with_capacity(1 + 4 + data.len());
    frame.push(tag);
    frame.extend_from_slice(&len);
    frame.extend_from_slice(&data);
    Ok(frame)
}

/// Build a relayed-tensor wire frame: `[WIRE_TAG_RELAYED_TENSOR][4B BE length][body]`.
/// Bounded by `MAX_MESSAGE_SIZE` (the large-tensor limit) since the sealed
/// activation body can be multi-MB.
fn build_relayed_tensor_frame(rt: &RelayedTensor) -> io::Result<Vec<u8>> {
    let body = encode_relayed_tensor(rt);
    if body.len() > MAX_MESSAGE_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "relayed tensor too large: {} bytes (max {MAX_MESSAGE_SIZE})",
                body.len()
            ),
        ));
    }
    let len = (body.len() as u32).to_be_bytes();
    let mut frame = Vec::with_capacity(1 + 4 + body.len());
    frame.push(WIRE_TAG_RELAYED_TENSOR);
    frame.extend_from_slice(&len);
    frame.extend_from_slice(&body);
    Ok(frame)
}

#[async_trait]
impl request_response::Codec for SwarmCodec {
    type Protocol = StreamProtocol;
    type Request = SwarmRequest;
    type Response = SwarmResponse;

    async fn read_request<T>(
        &mut self,
        _protocol: &Self::Protocol,
        io: &mut T,
    ) -> io::Result<Self::Request>
    where
        T: AsyncRead + Unpin + Send,
    {
        let (tag, buf) = read_wire_frame(io, "read_request", REQUEST_LARGE_TAGS).await?;
        // The bytes this frame cost, before `buf` is moved or decompressed.
        // `read_wire_frame` has already consumed the header, so add it back —
        // the write side counted it and the two must describe the same message.
        let wire_len = (buf.len() + WIRE_FRAME_HEADER_LEN) as u64;

        let req = match tag {
            WIRE_TAG_JSON => serde_json::from_slice(&buf)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)),
            WIRE_TAG_PACKED => packed::unpack(&buf)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
                .and_then(|json| {
                    serde_json::from_slice(&json)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
                }),
            WIRE_TAG_TENSOR => Ok(SwarmRequest::TensorPayload(buf)),
            WIRE_TAG_TENSOR_COMPRESSED => Ok(SwarmRequest::TensorPayload(
                decompress_tensor_payload(buf, "request")?,
            )),
            WIRE_TAG_RELAYED_TENSOR => {
                Ok(SwarmRequest::RelayedTensor(decode_relayed_tensor(&buf)?))
            }
            unknown => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unknown wire tag: 0x{:02x}", unknown),
            )),
        }?;
        if let Some(traffic) = &self.inference_traffic {
            if counts_as_inference(&req) {
                traffic.record_in(wire_len);
            }
        }
        if let Some(direct) = &self.direct_traffic {
            direct.note_recv(
                crate::network::bandwidth::DirectFrame::Request,
                request_kind(&req),
                wire_len as usize,
            );
        }
        Ok(req)
    }

    async fn read_response<T>(
        &mut self,
        _protocol: &Self::Protocol,
        io: &mut T,
    ) -> io::Result<Self::Response>
    where
        T: AsyncRead + Unpin + Send,
    {
        let (tag, buf) = read_wire_frame(io, "read_response", RESPONSE_LARGE_TAGS).await?;
        tracing::trace!(tag, len = buf.len(), "DIAG: codec read_response done");
        // Header added back, as `read_request` does.
        let wire_len = buf.len() + WIRE_FRAME_HEADER_LEN;

        let resp = match tag {
            WIRE_TAG_JSON => serde_json::from_slice(&buf)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)),
            WIRE_TAG_SHARD => {
                // Binary shard frame: first 8 bytes = total_size (little-endian u64), rest = data
                if buf.len() < 8 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Shard frame too short",
                    ));
                }
                let total_size = u64::from_le_bytes([
                    buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
                ]);
                let data = buf[8..].to_vec();
                Ok(SwarmResponse::ShardData(crate::types::ShardResponse {
                    data,
                    total_size,
                }))
            }
            WIRE_TAG_TENSOR => Ok(SwarmResponse::TensorPayload(buf)),
            WIRE_TAG_TENSOR_COMPRESSED => Ok(SwarmResponse::TensorPayload(
                decompress_tensor_payload(buf, "response")?,
            )),
            WIRE_TAG_PREFIX_KV => {
                // Layout: [16B request_id][1B flag][optional data...]
                if buf.len() < 17 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "PrefixKv frame too short",
                    ));
                }
                let mut uuid_bytes = [0u8; 16];
                uuid_bytes.copy_from_slice(&buf[..16]);
                let request_id = uuid::Uuid::from_bytes(uuid_bytes);
                let flag = buf[16];
                let payload = match flag {
                    0 => None,
                    1 => Some(buf[17..].to_vec()),
                    2 => Some(compression::decompress_tensor(&buf[17..]).map_err(|e| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("PrefixKv zstd decompress: {e}"),
                        )
                    })?),
                    other => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("Unknown PrefixKv flag: {other}"),
                        ))
                    }
                };
                Ok(SwarmResponse::PrefixKvData(PrefixKvDataResp {
                    request_id,
                    payload,
                }))
            }
            WIRE_TAG_MODEL_HEADER => {
                decode_model_header_frame(&buf).map(SwarmResponse::ModelHeaderData)
            }
            unknown => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unknown wire tag: 0x{:02x}", unknown),
            )),
        }?;
        if let Some(direct) = &self.direct_traffic {
            direct.note_recv(
                crate::network::bandwidth::DirectFrame::Response,
                response_kind(&resp),
                wire_len,
            );
        }
        Ok(resp)
    }

    async fn write_request<T>(
        &mut self,
        _protocol: &Self::Protocol,
        io: &mut T,
        req: Self::Request,
    ) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        // Classified before the match consumes it. The frame length is what
        // goes on the wire — after compression, which is the whole reason this
        // counting lives here rather than at the send site.
        let is_inference = self.inference_traffic.is_some() && counts_as_inference(&req);
        let kind = request_kind(&req);
        // Build the complete frame in a single buffer before writing.
        // Quinn's QUIC stream has no BufWriter and flush() is a no-op,
        // so a single write_all() is more reliable than multiple small writes.
        let frame = match req {
            SwarmRequest::TensorPayload(payload) => compression::build_tensor_frame(
                &payload,
                self.compress_tensors,
                self.compress_level,
                self.compress_threshold,
            ),
            SwarmRequest::RelayedTensor(rt) => build_relayed_tensor_frame(&rt)?,
            // Compressed already, and too large as JSON (`picture_rows`).
            SwarmRequest::Message(ref msg) if picture_rows_to_send(msg).is_some() => {
                let rows = picture_rows_to_send(msg).map(encode_picture_rows);
                compression::build_tensor_frame(&rows.unwrap_or_default(), false, 0, usize::MAX)
            }
            SwarmRequest::Packed(_) => json_frame(WIRE_TAG_PACKED, &req, "message")?,
            other => build_json_frame(&other, "message")?,
        };
        let frame_len = frame.len();
        if is_inference {
            if let Some(traffic) = &self.inference_traffic {
                traffic.record_out(frame_len as u64);
            }
        }
        if let Some(direct) = &self.direct_traffic {
            direct.note_sent(
                crate::network::bandwidth::DirectFrame::Request,
                kind,
                frame_len,
            );
        }
        tracing::trace!(frame_len, "DIAG: codec write_request start");
        io.write_all(&frame).await?;
        tracing::trace!(frame_len, "DIAG: codec write_request done");
        // Do NOT call io.close() here — the request_response handler manages stream
        // lifecycle (close + read_response). Closing in the codec corrupts the QUIC
        // stream state and silently prevents message delivery.
        Ok(())
    }

    async fn write_response<T>(
        &mut self,
        _protocol: &Self::Protocol,
        io: &mut T,
        resp: Self::Response,
    ) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        let kind = response_kind(&resp);
        // Single write_all — see write_request comment.
        let frame = match resp {
            SwarmResponse::TensorPayload(payload) => compression::build_tensor_frame(
                &payload,
                self.compress_tensors,
                self.compress_level,
                self.compress_threshold,
            ),
            SwarmResponse::ShardData(ref shard) => {
                // Binary shard frame: [tag][4B payload_len_be][8B total_size_le][data...]
                let payload_len = 8 + shard.data.len();
                let len_bytes = (payload_len as u32).to_be_bytes();
                let mut frame = Vec::with_capacity(1 + 4 + payload_len);
                frame.push(WIRE_TAG_SHARD);
                frame.extend_from_slice(&len_bytes);
                frame.extend_from_slice(&shard.total_size.to_le_bytes());
                frame.extend_from_slice(&shard.data);
                frame
            }
            SwarmResponse::PrefixKvData(ref resp) => {
                // Binary prefix-KV frame: [tag][4B payload_len_be][16B uuid][1B flag][data...]
                // Compress when configured AND payload is above threshold AND
                // the compressed form is actually smaller; otherwise fall
                // through to the raw flag=1 frame.
                let (flag, body): (u8, std::borrow::Cow<'_, [u8]>) = match resp.payload.as_deref() {
                    None => (0, std::borrow::Cow::Borrowed(&[][..])),
                    Some(raw) => {
                        if self.compress_prefix_kv && raw.len() >= self.compress_threshold {
                            match compression::compress_tensor(raw, self.compress_level) {
                                Ok(c) if c.len() < raw.len() => {
                                    tracing::debug!(
                                        raw_len = raw.len(),
                                        compressed_len = c.len(),
                                        ratio = format_args!(
                                            "{:.2}x",
                                            raw.len() as f64 / c.len().max(1) as f64
                                        ),
                                        "DIAG: PrefixKv frame compressed"
                                    );
                                    (2, std::borrow::Cow::Owned(c))
                                }
                                _ => (1, std::borrow::Cow::Borrowed(raw)),
                            }
                        } else {
                            (1, std::borrow::Cow::Borrowed(raw))
                        }
                    }
                };
                let payload_len = 16 + 1 + body.len();
                let len_bytes = (payload_len as u32).to_be_bytes();
                let mut frame = Vec::with_capacity(1 + 4 + payload_len);
                frame.push(WIRE_TAG_PREFIX_KV);
                frame.extend_from_slice(&len_bytes);
                frame.extend_from_slice(resp.request_id.as_bytes());
                frame.push(flag);
                frame.extend_from_slice(&body);
                frame
            }
            SwarmResponse::ModelHeaderData(ref resp) => encode_model_header_frame(resp)?,
            other => build_json_frame(&other, "response")?,
        };
        let frame_len = frame.len();
        if let Some(direct) = &self.direct_traffic {
            direct.note_sent(
                crate::network::bandwidth::DirectFrame::Response,
                kind,
                frame_len,
            );
        }
        tracing::trace!(frame_len, "DIAG: codec write_response start");
        io.write_all(&frame).await?;
        tracing::trace!(frame_len, "DIAG: codec write_response done");
        // Do NOT call io.close() here — the request_response handler manages stream
        // lifecycle. Closing in the codec corrupts QUIC stream state.
        Ok(())
    }
}

/// Encode a SwarmMessage to JSON bytes.
pub fn encode_message(msg: &SwarmMessage) -> Result<Vec<u8>, serde_json::Error> {
    serde_json::to_vec(msg)
}

/// Decode a SwarmMessage from JSON bytes.
pub fn decode_message(data: &[u8]) -> Result<SwarmMessage, serde_json::Error> {
    serde_json::from_slice(data)
}

// ---- Tensor Encoding (binary wire format) ----

// Binary layout for LayerForward envelope:
//   [0..16]  request_id (UUID bytes)
//   [16..20] sequence_num (u32 LE)
//   [20..24] index_pos (u32 LE)
//   [24]     format tag: 0=FP16, 1=FP32, 2=INT8
//   [25..29] data_len (u32 LE)
//   [29..]   activation data

/// Tensor message type tag — first byte of every tensor protocol message.
pub const TENSOR_TAG_FORWARD: u8 = 0x01;
pub const TENSOR_TAG_RESULT: u8 = 0x02;
/// Encrypted tensor message tag (activations encrypted, header fields are cleartext AAD).
pub const TENSOR_TAG_ENCRYPTED: u8 = 0x10;

// Binary layout for LayerForward envelope (v2 with model_id + required layer_range):
//   [0]        tag = TENSOR_TAG_FORWARD (0x01)
//   [1..17]    request_id (UUID, 16 bytes)
//   [17..21]   sequence_num (u32 LE)
//   [21..25]   index_pos (u32 LE)
//   [25]       format tag: 0=FP16, 1=FP32, 2=INT8
//   [26..30]   data_len (u32 LE)
//   [30..30+N] activation data
//   -- required trailer --
//   [T]        marker = 0x01
//   [T+1..T+5] layer_start (u32 LE)
//   [T+5..T+9] layer_end (u32 LE)
//   [T+9..T+11] model_id_len (u16 LE)
//   [T+11..T+11+M] model_id (UTF-8 string)

mod encrypted;
mod layer_forward;
mod layer_result;
pub(crate) mod packed;
mod picture_rows;

pub use encrypted::{
    build_layer_forward_aad, decode_layer_forward_encrypted, encode_layer_forward_encrypted,
};
pub(crate) use layer_forward::MOST_BLOCK_ROW_LAYERS;
pub use layer_forward::{decode_layer_forward, encode_layer_forward};
pub(crate) use layer_result::MOST_BLOCK_ROW_BYTES;
pub use layer_result::{decode_layer_result, encode_layer_result};
pub use picture_rows::{decode_picture_rows, encode_picture_rows, TENSOR_TAG_PICTURE_ROWS};
pub(crate) use picture_rows::{prompt_with_its_rows, take_the_rows_off_the_prompt};

impl serde::Serialize for SwarmRequest {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(serde::Serialize)]
        #[serde(tag = "type")]
        enum Inner<'a> {
            Message { data: &'a SwarmMessage },
            ShardTransfer { data: &'a ShardRequest },
            PrefixKvFetch { data: &'a PrefixKvFetchReq },
            ModelHeaderFetch { data: &'a ModelHeaderFetchReq },
        }
        match self {
            SwarmRequest::Message(m) | SwarmRequest::Packed(m) => {
                Inner::Message { data: m }.serialize(serializer)
            }
            SwarmRequest::ShardTransfer(s) => {
                Inner::ShardTransfer { data: s }.serialize(serializer)
            }
            SwarmRequest::PrefixKvFetch(r) => {
                Inner::PrefixKvFetch { data: r }.serialize(serializer)
            }
            SwarmRequest::ModelHeaderFetch(r) => {
                Inner::ModelHeaderFetch { data: r }.serialize(serializer)
            }
            SwarmRequest::TensorPayload(_) => Err(serde::ser::Error::custom(
                "TensorPayload should not be JSON-serialized",
            )),
            SwarmRequest::RelayedTensor(_) => Err(serde::ser::Error::custom(
                "RelayedTensor should not be JSON-serialized",
            )),
        }
    }
}

impl<'de> serde::Deserialize<'de> for SwarmRequest {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(tag = "type")]
        #[allow(clippy::large_enum_variant)]
        enum Inner {
            Message { data: SwarmMessage },
            ShardTransfer { data: ShardRequest },
            PrefixKvFetch { data: PrefixKvFetchReq },
            ModelHeaderFetch { data: ModelHeaderFetchReq },
        }
        match Inner::deserialize(deserializer)? {
            Inner::Message { data } => Ok(SwarmRequest::Message(Box::new(data))),
            Inner::ShardTransfer { data } => Ok(SwarmRequest::ShardTransfer(data)),
            Inner::PrefixKvFetch { data } => Ok(SwarmRequest::PrefixKvFetch(data)),
            Inner::ModelHeaderFetch { data } => Ok(SwarmRequest::ModelHeaderFetch(data)),
        }
    }
}

impl serde::Serialize for SwarmResponse {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(serde::Serialize)]
        #[serde(tag = "type")]
        enum Inner<'a> {
            Message { data: &'a SwarmMessage },
            ShardData { data: &'a ShardResponse },
            Ack,
            Dropped,
        }
        match self {
            SwarmResponse::Message(m) => Inner::Message { data: m }.serialize(serializer),
            SwarmResponse::ShardData(s) => Inner::ShardData { data: s }.serialize(serializer),
            SwarmResponse::Ack => Inner::Ack.serialize(serializer),
            SwarmResponse::Dropped => Inner::Dropped.serialize(serializer),
            SwarmResponse::TensorPayload(_)
            | SwarmResponse::PrefixKvData(_)
            | SwarmResponse::ModelHeaderData(_) => Err(serde::ser::Error::custom(
                "binary response variants should not be JSON-serialized",
            )),
        }
    }
}

impl<'de> serde::Deserialize<'de> for SwarmResponse {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(tag = "type")]
        #[allow(clippy::large_enum_variant)]
        enum Inner {
            Message { data: SwarmMessage },
            ShardData { data: ShardResponse },
            Ack,
            Dropped,
        }
        match Inner::deserialize(deserializer)? {
            Inner::Message { data } => Ok(SwarmResponse::Message(Box::new(data))),
            Inner::ShardData { data } => Ok(SwarmResponse::ShardData(data)),
            Inner::Ack => Ok(SwarmResponse::Ack),
            Inner::Dropped => Ok(SwarmResponse::Dropped),
        }
    }
}

// ---- A model's header, from a peer (#589) ----

/// Build a [`WIRE_TAG_MODEL_HEADER`] frame — see the tag for its layout.
fn encode_model_header_frame(resp: &ModelHeaderDataResp) -> io::Result<Vec<u8>> {
    let mut body = Vec::with_capacity(MODEL_HEADER_FIXED_LEN);
    body.extend_from_slice(resp.request_id.as_bytes());
    match &resp.answer {
        crate::types::HeaderAnswer::Declined => body.push(0),
        crate::types::HeaderAnswer::Busy => body.push(2),
        crate::types::HeaderAnswer::Piece(piece) => {
            body.reserve(8 * 2 + piece.bytes.len());
            body.push(1);
            body.extend_from_slice(&piece.header_len.to_le_bytes());
            body.extend_from_slice(&piece.offset.to_le_bytes());
            body.extend_from_slice(&piece.bytes);
        }
    }
    let len = u32::try_from(body.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "a header piece too long"))?;
    let mut frame = Vec::with_capacity(1 + 4 + body.len());
    frame.push(WIRE_TAG_MODEL_HEADER);
    frame.extend_from_slice(&len.to_be_bytes());
    frame.extend_from_slice(&body);
    Ok(frame)
}

/// Read a [`WIRE_TAG_MODEL_HEADER`] frame body. Every length is the sender's
/// word, and sizes nothing here: the bytes are those present, and a piece
/// longer than [`MODEL_HEADER_PIECE_BYTES`] is refused.
fn decode_model_header_frame(buf: &[u8]) -> io::Result<ModelHeaderDataResp> {
    let bad = |why: &str| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("ModelHeader frame: {why}"),
        )
    };
    if buf.len() < 17 {
        return Err(bad("too short"));
    }
    let request_id = uuid::Uuid::from_bytes(buf[..16].try_into().map_err(|_| bad("id"))?);
    let answered = |answer| Ok(ModelHeaderDataResp { request_id, answer });
    match buf[16] {
        0 if buf.len() == 17 => return answered(crate::types::HeaderAnswer::Declined),
        2 if buf.len() == 17 => return answered(crate::types::HeaderAnswer::Busy),
        1 => {}
        _ => return Err(bad("unknown flag or a refusal with bytes")),
    }
    if buf.len() < MODEL_HEADER_FIXED_LEN {
        return Err(bad("too short for a piece"));
    }
    let u64_at = |at: usize| u64::from_le_bytes(buf[at..at + 8].try_into().unwrap_or([0; 8]));
    let (header_len, offset) = (u64_at(17), u64_at(25));
    if (buf.len() - MODEL_HEADER_FIXED_LEN) as u64 > MODEL_HEADER_PIECE_BYTES {
        return Err(bad("a piece longer than any answer carries"));
    }
    answered(crate::types::HeaderAnswer::Piece(
        crate::types::HeaderPiece {
            header_len,
            offset,
            bytes: buf[MODEL_HEADER_FIXED_LEN..].to_vec(),
        },
    ))
}

// ---- Tensor Compression (zstd) ----

mod compression {
    use super::{WIRE_TAG_TENSOR, WIRE_TAG_TENSOR_COMPRESSED};

    /// Compress raw tensor bytes with zstd at the given level.
    pub fn compress_tensor(data: &[u8], level: i32) -> Result<Vec<u8>, String> {
        zstd::bulk::compress(data, level).map_err(|e| format!("zstd compress: {e}"))
    }

    /// Decompress zstd-compressed tensor bytes.
    pub fn decompress_tensor(data: &[u8]) -> Result<Vec<u8>, String> {
        // Cap decompressed size at 256 MB to prevent zip-bomb attacks.
        const MAX_DECOMPRESSED: usize = 256 * 1024 * 1024;
        zstd::bulk::decompress(data, MAX_DECOMPRESSED).map_err(|e| format!("zstd decompress: {e}"))
    }

    /// Build a wire frame for a tensor payload, optionally compressing it.
    /// Returns the complete frame bytes (tag + length + payload).
    pub fn build_tensor_frame(
        payload: &[u8],
        compress: bool,
        level: i32,
        threshold: usize,
    ) -> Vec<u8> {
        if compress && payload.len() >= threshold {
            if let Ok(compressed) = compress_tensor(payload, level) {
                // Only use compressed form if it's actually smaller.
                if compressed.len() < payload.len() {
                    let len = (compressed.len() as u32).to_be_bytes();
                    let mut frame = Vec::with_capacity(1 + 4 + compressed.len());
                    frame.push(WIRE_TAG_TENSOR_COMPRESSED);
                    frame.extend_from_slice(&len);
                    frame.extend_from_slice(&compressed);
                    return frame;
                }
            }
        }
        // Fallback: uncompressed tensor frame.
        let len = (payload.len() as u32).to_be_bytes();
        let mut frame = Vec::with_capacity(1 + 4 + payload.len());
        frame.push(WIRE_TAG_TENSOR);
        frame.extend_from_slice(&len);
        frame.extend_from_slice(payload);
        frame
    }
}

#[cfg(test)]
mod tests {
    use super::compression::{compress_tensor, decompress_tensor};
    use super::*;
    // The codec methods are trait methods; the tests below call them directly.
    use libp2p::request_response::Codec as _;

    /// **Why this counting lives in the codec at all.**
    ///
    /// The obvious home is the send site, and it is wrong: `compress_tensors`
    /// defaults on, so the bytes that travel are the zstd frame, not the
    /// activation the send site holds. This asserts the recorded figure is the
    /// COMPRESSED frame — i.e. materially smaller than the payload — because an
    /// over-count would not merely misreport inference, it would be subtracted
    /// from the transport total and corrupt `other_*`.
    #[tokio::test]
    async fn inference_bytes_are_counted_as_the_compressed_frame() {
        use futures::io::Cursor;
        let traffic = std::sync::Arc::new(crate::network::bandwidth::InferenceTraffic::default());
        let mut codec = SwarmCodec {
            inference_traffic: Some(traffic.clone()),
            ..SwarmCodec::default()
        };
        assert!(codec.compress_tensors, "the default this test is about");

        // Highly compressible, and far above `compress_threshold`.
        let payload = vec![0xA5u8; 64 * 1024];
        let mut sink = Cursor::new(Vec::new());
        codec
            .write_request(
                &StreamProtocol::new(PROTOCOL_ID),
                &mut sink,
                SwarmRequest::TensorPayload(payload.clone()),
            )
            .await
            .unwrap();

        let (sent, _) = traffic.totals();
        let wire = sink.into_inner();
        assert_eq!(
            sent,
            wire.len() as u64,
            "what is recorded must be what was written"
        );
        assert!(
            sent < payload.len() as u64 / 2,
            "the frame is compressed ({sent} bytes for a {} byte payload); a \
             counter at the send site would have recorded the payload and \
             reported more traffic than the interface ever carried",
            payload.len()
        );
    }

    /// The two directions must describe the same message, or a node's own split
    /// disagrees with its peer's about one exchange. The read side has already
    /// consumed the frame header, so it has to add it back.
    #[tokio::test]
    async fn the_two_directions_count_a_message_the_same() {
        use futures::io::Cursor;
        let out = std::sync::Arc::new(crate::network::bandwidth::InferenceTraffic::default());
        let r#in = std::sync::Arc::new(crate::network::bandwidth::InferenceTraffic::default());
        let mut writer = SwarmCodec {
            inference_traffic: Some(out.clone()),
            ..SwarmCodec::default()
        };
        let mut reader = SwarmCodec {
            inference_traffic: Some(r#in.clone()),
            ..SwarmCodec::default()
        };

        let mut sink = Cursor::new(Vec::new());
        writer
            .write_request(
                &StreamProtocol::new(PROTOCOL_ID),
                &mut sink,
                SwarmRequest::TensorPayload(vec![0x5Au8; 40_000]),
            )
            .await
            .unwrap();
        let wire = sink.into_inner();

        let mut source = Cursor::new(wire.clone());
        let got = reader
            .read_request(&StreamProtocol::new(PROTOCOL_ID), &mut source)
            .await
            .unwrap();
        assert!(matches!(got, SwarmRequest::TensorPayload(_)));

        let (sent, _) = out.totals();
        let (_, received) = r#in.totals();
        assert_eq!(sent, wire.len() as u64);
        assert_eq!(
            received, sent,
            "the receiver must account for the same bytes the sender did"
        );
    }

    /// **A picture's rows reach the computer that asked for them**, whatever the
    /// model: LLaVA's 576 rows are 4.7 MB. As JSON they are refused where they are
    /// written, so no picture read elsewhere ever came back (#738).
    #[tokio::test]
    async fn a_pictures_rows_cross_the_wire_whatever_the_model() {
        use futures::io::Cursor;
        let proto = StreamProtocol::new(PROTOCOL_ID);
        let mut embeddings = vec![0u8; 576 * 4096 * 2];
        blake3::Hasher::new().finalize_xof().fill(&mut embeddings);
        let answer = crate::types::VisionEncodeResponse {
            request_id: uuid::Uuid::from_u128(738),
            embeddings: embeddings.clone(),
            num_tokens: 576,
            hidden_dim: 4096,
            busy: false,
        };
        assert!(
            build_json_frame(&answer, "message").is_err(),
            "too large as JSON"
        );
        let mut sink = Cursor::new(Vec::new());
        let message = SwarmMessage::VisionEncodeResponse(answer);
        SwarmCodec::default()
            .write_request(&proto, &mut sink, SwarmRequest::Message(Box::new(message)))
            .await
            .unwrap();
        let wire = sink.into_inner();
        assert!(wire.len() < embeddings.len() + 64);

        let got = SwarmCodec::default()
            .read_request(&proto, &mut Cursor::new(wire))
            .await
            .unwrap();
        let SwarmRequest::TensorPayload(payload) = got else {
            panic!("a tensor payload");
        };
        assert_eq!(payload[0], TENSOR_TAG_PICTURE_ROWS);
        let read = decode_picture_rows(&payload, |id| id.as_u128() == 738).unwrap();
        assert_eq!(read.request_id, uuid::Uuid::from_u128(738));
        assert_eq!((read.num_tokens, read.hidden_dim), (576, 4096));
        assert!(read.embeddings == embeddings);
        assert!(decode_picture_rows(&payload[..20], |_| true).is_none());
        assert!(
            decode_picture_rows(&payload, |_| false).is_none(),
            "nobody here asked"
        );
    }

    /// The per-kind meter (#91) must name a message by its own variant, count
    /// the frame that really went (header included), and agree with the other
    /// side about it — for a request AND for the answer to it. It counts the
    /// same bytes the inference counter does, which is what makes it a
    /// breakdown of every frame rather than another category beside them.
    #[tokio::test]
    async fn direct_frames_are_counted_by_kind_the_same_on_both_sides() {
        use crate::network::bandwidth::{DirectFrame, DirectKindMeter, InferenceTraffic};
        use futures::io::Cursor;
        let proto = StreamProtocol::new(PROTOCOL_ID);
        let a_meter = std::sync::Arc::new(DirectKindMeter::default());
        let b_meter = std::sync::Arc::new(DirectKindMeter::default());
        let a_inference = std::sync::Arc::new(InferenceTraffic::default());
        let mut a = SwarmCodec {
            direct_traffic: Some(a_meter.clone()),
            inference_traffic: Some(a_inference.clone()),
            ..SwarmCodec::default()
        };
        let mut b = SwarmCodec {
            direct_traffic: Some(b_meter.clone()),
            ..SwarmCodec::default()
        };
        let row = |m: &DirectKindMeter, kind: &str, frame: DirectFrame| {
            m.totals()
                .into_iter()
                .find(|k| k.kind == kind && k.frame == frame)
                .unwrap_or_else(|| panic!("no {kind} {frame:?} row in {:?}", m.totals()))
        };

        // A asks; B reads the request.
        let mut sink = Cursor::new(Vec::new());
        a.write_request(
            &proto,
            &mut sink,
            SwarmRequest::Message(Box::new(SwarmMessage::PeerExchangeRequest)),
        )
        .await
        .unwrap();
        let wire = sink.into_inner();
        let got = b
            .read_request(&proto, &mut Cursor::new(wire.clone()))
            .await
            .unwrap();
        assert!(
            matches!(&got, SwarmRequest::Message(m) if matches!(**m, SwarmMessage::PeerExchangeRequest))
        );
        let sent = row(&a_meter, "PeerExchangeRequest", DirectFrame::Request);
        assert_eq!(
            (sent.sent_msgs, sent.sent_bytes),
            (1, wire.len() as u64),
            "the frame that was written, header included"
        );
        let recv = row(&b_meter, "PeerExchangeRequest", DirectFrame::Request);
        assert_eq!(
            (recv.recv_msgs, recv.recv_bytes),
            (1, wire.len() as u64),
            "the reader adds back the header it consumed"
        );

        // B answers; A reads the response.
        let mut sink = Cursor::new(Vec::new());
        b.write_response(&proto, &mut sink, SwarmResponse::Ack)
            .await
            .unwrap();
        let wire = sink.into_inner();
        let got = a
            .read_response(&proto, &mut Cursor::new(wire.clone()))
            .await
            .unwrap();
        assert!(matches!(got, SwarmResponse::Ack));
        assert_eq!(
            row(&b_meter, "Ack", DirectFrame::Response).sent_bytes,
            wire.len() as u64
        );
        assert_eq!(
            row(&a_meter, "Ack", DirectFrame::Response).recv_bytes,
            wire.len() as u64
        );

        // A tensor frame: the same bytes the inference counter records.
        let mut sink = Cursor::new(Vec::new());
        a.write_request(
            &proto,
            &mut sink,
            SwarmRequest::TensorPayload(vec![0x5Au8; 40_000]),
        )
        .await
        .unwrap();
        assert_eq!(
            row(&a_meter, "TensorPayload", DirectFrame::Request).sent_bytes,
            a_inference.totals().0,
            "the compressed frame, as `InferenceTraffic` counts it"
        );
    }

    /// Shard transfers have their own counters at the choke point that applies
    /// the bandwidth cap. Counting them here as well would make the named
    /// categories exceed the transport total and push the remainder to absent —
    /// the exact failure the first version of this split shipped with.
    #[tokio::test]
    async fn a_shard_transfer_is_not_counted_as_inference() {
        use futures::io::Cursor;
        let traffic = std::sync::Arc::new(crate::network::bandwidth::InferenceTraffic::default());
        let mut codec = SwarmCodec {
            inference_traffic: Some(traffic.clone()),
            ..SwarmCodec::default()
        };
        let mut sink = Cursor::new(Vec::new());
        codec
            .write_request(
                &StreamProtocol::new(PROTOCOL_ID),
                &mut sink,
                SwarmRequest::ShardTransfer(ShardRequest {
                    shard_id: crate::types::ShardId {
                        model_id: ModelId("m".into()),
                        index: 0,
                    },
                    chunk_offset: 0,
                    chunk_size: 1,
                }),
            )
            .await
            .unwrap();
        assert_eq!(
            traffic.totals(),
            (0, 0),
            "a shard transfer is counted elsewhere; counting it twice breaks the remainder"
        );
        assert!(
            !sink.into_inner().is_empty(),
            "control: something really was written"
        );
    }

    #[test]
    fn relayed_tensor_encode_decode_roundtrip() {
        let rt = RelayedTensor {
            relay_to: crate::types::NodeId([7u8; 32]),
            origin: crate::types::NodeId([9u8; 32]),
            request_id: uuid::Uuid::from_bytes([3u8; 16]),
            is_result: true,
            ephemeral_pub: [5u8; 32],
            sealed: vec![0xAB; 5000],
        };
        let body = encode_relayed_tensor(&rt);
        assert_eq!(body.len(), RELAYED_TENSOR_HEADER_LEN + 5000);
        let got = decode_relayed_tensor(&body).unwrap();
        assert_eq!(got.relay_to.0, rt.relay_to.0);
        assert_eq!(got.origin.0, rt.origin.0);
        assert_eq!(got.request_id, rt.request_id);
        assert!(got.is_result);
        assert_eq!(got.ephemeral_pub, rt.ephemeral_pub);
        assert_eq!(got.sealed, rt.sealed);
    }

    #[test]
    fn relayed_tensor_decode_rejects_short_frame() {
        assert!(decode_relayed_tensor(&[0u8; 10]).is_err());
    }

    #[test]
    fn relayed_tensor_is_in_request_large_tag_set() {
        // A relayed tensor carries a full activation forward — it MUST get the
        // MAX_MESSAGE_SIZE frame limit, not the small JSON cap, or a large
        // prefill forward would be rejected as oversized on the receiver.
        // Guards against a future edit silently dropping the tag.
        assert!(REQUEST_LARGE_TAGS.contains(&WIRE_TAG_RELAYED_TENSOR));
        assert!(REQUEST_LARGE_TAGS.contains(&WIRE_TAG_TENSOR));
        assert!(REQUEST_LARGE_TAGS.contains(&WIRE_TAG_TENSOR_COMPRESSED));
        // RelayedTensor is only ever a SwarmRequest, never a response.
        assert!(!RESPONSE_LARGE_TAGS.contains(&WIRE_TAG_RELAYED_TENSOR));
        // Shard + prefix-KV are the response-only large frames.
        assert!(RESPONSE_LARGE_TAGS.contains(&WIRE_TAG_SHARD));
        assert!(RESPONSE_LARGE_TAGS.contains(&WIRE_TAG_PREFIX_KV));
    }

    #[test]
    fn build_relayed_tensor_frame_layout() {
        // The send-side framing counterpart of the codec read path:
        // [WIRE_TAG_RELAYED_TENSOR][4B BE length][body], and the body decodes
        // back to the same struct.
        let rt = RelayedTensor {
            relay_to: crate::types::NodeId([1u8; 32]),
            origin: crate::types::NodeId([2u8; 32]),
            request_id: uuid::Uuid::from_bytes([4u8; 16]),
            is_result: false,
            ephemeral_pub: [6u8; 32],
            sealed: vec![0xCD; 1234],
        };
        let frame = build_relayed_tensor_frame(&rt).unwrap();
        assert_eq!(frame[0], WIRE_TAG_RELAYED_TENSOR);
        let declared = u32::from_be_bytes(frame[1..5].try_into().unwrap()) as usize;
        assert_eq!(declared, frame.len() - 5);
        let decoded = decode_relayed_tensor(&frame[5..]).unwrap();
        assert_eq!(decoded.sealed, rt.sealed);
        assert_eq!(decoded.origin.0, rt.origin.0);
        assert!(!decoded.is_result);
    }

    #[test]
    fn encode_decode_roundtrip() {
        let msg = SwarmMessage::HealthPing {
            nonce: 42,
            timestamp: 1000,
            node_id: None,
            active_request_count: 3,
        };
        let encoded = encode_message(&msg).unwrap();
        let decoded = decode_message(&encoded).unwrap();
        match decoded {
            SwarmMessage::HealthPing {
                nonce,
                timestamp,
                active_request_count,
                ..
            } => {
                assert_eq!(nonce, 42);
                assert_eq!(timestamp, 1000);
                assert_eq!(active_request_count, 3);
            }
            _ => panic!("wrong variant"),
        }
    }

    /// A message about the swarm written packed (#806) arrives as the message it is,
    /// under its own kind, in a fraction of the bytes.
    #[tokio::test]
    async fn a_packed_request_arrives_as_the_message_it_carries() {
        use futures::io::Cursor;
        use libp2p::request_response::Codec;
        let proto = StreamProtocol::new(PROTOCOL_ID);
        let mut codec = SwarmCodec::default();
        let msg = || {
            let models = (0..200)
                .map(|n| ModelId(format!("a-model-with-a-long-name-{n}b-q4-k-m")))
                .collect();
            Box::new(SwarmMessage::ManifestPull(crate::types::ManifestPull {
                models,
            }))
        };
        assert!(packed::tells_of_the_swarm(&msg()));
        let mut wire = Vec::new();
        for req in [SwarmRequest::Message(msg()), SwarmRequest::Packed(msg())] {
            assert_eq!(request_kind(&req), "ManifestPull");
            let mut sink = Cursor::new(Vec::new());
            codec.write_request(&proto, &mut sink, req).await.unwrap();
            wire.push(sink.into_inner());
        }
        assert_eq!((wire[0][0], wire[1][0]), (WIRE_TAG_JSON, WIRE_TAG_PACKED));
        assert!(
            wire[1].len() * 4 < wire[0].len(),
            "{} of {}",
            wire[1].len(),
            wire[0].len()
        );
        for bytes in wire {
            let got = codec
                .read_request(&proto, &mut Cursor::new(bytes))
                .await
                .unwrap();
            let SwarmRequest::Message(got) = got else {
                panic!("a request is read as the message it is");
            };
            let SwarmMessage::ManifestPull(got) = *got else {
                panic!()
            };
            assert_eq!(got.models.len(), 200);
        }
    }

    #[test]
    fn request_serde_roundtrip() {
        let req = SwarmRequest::Message(Box::new(SwarmMessage::HealthPing {
            nonce: 1,
            timestamp: 2,
            node_id: None,
            active_request_count: 0,
        }));
        let json = serde_json::to_string(&req).unwrap();
        let parsed: SwarmRequest = serde_json::from_str(&json).unwrap();
        match parsed {
            SwarmRequest::Message(msg) => match *msg {
                SwarmMessage::HealthPing { nonce, .. } => {
                    assert_eq!(nonce, 1);
                }
                _ => panic!("wrong variant"),
            },
            _ => panic!("wrong variant"),
        }
    }

    fn test_model_id() -> ModelId {
        ModelId("test-model".into())
    }

    #[test]
    fn layer_forward_encode_decode_roundtrip() {
        let forward = LayerForward {
            request_id: uuid::Uuid::new_v4(),
            sequence_num: 42,
            index_pos: 0,
            activations: vec![1, 2, 3, 4, 5, 6, 7, 8],
            format: TensorFormat::FP16,
            model_id: test_model_id(),
            layer_range: (0, 4),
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
        };

        let encoded = encode_layer_forward(&forward).unwrap();
        let decoded = decode_layer_forward(&encoded).unwrap();

        assert_eq!(decoded.request_id, forward.request_id);
        assert_eq!(decoded.sequence_num, 42);
        assert_eq!(decoded.activations, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(matches!(decoded.format, TensorFormat::FP16));
        assert_eq!(decoded.layer_range, (0, 4));
        assert_eq!(decoded.model_id, test_model_id());
    }

    #[test]
    fn layer_forward_all_formats() {
        for (fmt, tag) in [
            (TensorFormat::FP16, 0u8),
            (TensorFormat::FP32, 1u8),
            (TensorFormat::INT8, 2u8),
        ] {
            let forward = LayerForward {
                request_id: uuid::Uuid::nil(),
                sequence_num: 0,
                index_pos: 0,
                activations: vec![],
                format: fmt,
                model_id: test_model_id(),
                layer_range: (0, 2),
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
            };
            let encoded = encode_layer_forward(&forward).unwrap();
            assert_eq!(encoded[25], tag); // tag(1) + uuid(16) + seq(4) + index_pos(4) = 25
            let decoded = decode_layer_forward(&encoded).unwrap();
            assert!(matches!(
                (&forward.format, &decoded.format),
                (TensorFormat::FP16, TensorFormat::FP16)
                    | (TensorFormat::FP32, TensorFormat::FP32)
                    | (TensorFormat::INT8, TensorFormat::INT8)
            ));
        }
    }

    #[test]
    fn layer_forward_large_payload() {
        let data = vec![0xAB; 1024 * 1024]; // 1MB
        let forward = LayerForward {
            request_id: uuid::Uuid::new_v4(),
            sequence_num: 100,
            index_pos: 0,
            activations: data.clone(),
            format: TensorFormat::FP32,
            model_id: test_model_id(),
            layer_range: (0, 28),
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
        };

        let encoded = encode_layer_forward(&forward).unwrap();
        let decoded = decode_layer_forward(&encoded).unwrap();
        assert_eq!(decoded.activations.len(), 1024 * 1024);
        assert_eq!(decoded.activations, data);
    }

    #[test]
    fn layer_forward_with_layer_range_roundtrip() {
        let forward = LayerForward {
            request_id: uuid::Uuid::new_v4(),
            sequence_num: 7,
            index_pos: 128,
            activations: vec![0xAA; 64],
            format: TensorFormat::FP32,
            model_id: test_model_id(),
            layer_range: (10, 14),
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
        };

        let encoded = encode_layer_forward(&forward).unwrap();
        let decoded = decode_layer_forward(&encoded).unwrap();

        assert_eq!(decoded.request_id, forward.request_id);
        assert_eq!(decoded.sequence_num, 7);
        assert_eq!(decoded.index_pos, 128);
        assert_eq!(decoded.layer_range, (10, 14));
        assert_eq!(decoded.model_id, test_model_id());
    }

    #[test]
    fn layer_forward_missing_trailer_rejected() {
        // Messages without trailer should be rejected (no backward compat)
        let forward = LayerForward {
            request_id: uuid::Uuid::nil(),
            sequence_num: 0,
            index_pos: 0,
            activations: vec![1, 2, 3],
            format: TensorFormat::FP16,
            model_id: test_model_id(),
            layer_range: (0, 2),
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
        };
        let encoded = encode_layer_forward(&forward).unwrap();
        // Trim to remove the trailer — simulates an old encoder
        let trimmed = &encoded[..1 + 29 + 3]; // tag + header + 3 bytes data
        let result = decode_layer_forward(trimmed);
        assert!(result.is_err());
    }

    #[test]
    fn layer_result_encode_decode_roundtrip() {
        let result = LayerResult {
            request_id: uuid::Uuid::new_v4(),
            token_ids: vec![100, 200, 300],
            finish_reason: Some(NetworkFinishReason::Stop),
            activations: vec![],
            sealed_token_ids: None,
            spec_logits: Vec::new(),
            matched_stop_sequence: None,
            token_logprobs: Vec::new(),
            locally_constructed: false,
            refusal: None,
            answers_step: None,
            prompt_blocks_stored: None,
            block_rows: None,
            served_us: None,
            how_served: None,
        };

        let encoded = encode_layer_result(&result).unwrap();
        let decoded = decode_layer_result(&encoded).unwrap();

        assert_eq!(decoded.request_id, result.request_id);
        assert_eq!(decoded.token_ids, vec![100, 200, 300]);
        assert!(matches!(
            decoded.finish_reason,
            Some(NetworkFinishReason::Stop)
        ));
    }

    #[test]
    fn layer_result_no_finish_reason() {
        let result = LayerResult {
            request_id: uuid::Uuid::nil(),
            token_ids: vec![42],
            finish_reason: None,
            activations: vec![],
            sealed_token_ids: None,
            spec_logits: Vec::new(),
            matched_stop_sequence: None,
            token_logprobs: Vec::new(),
            locally_constructed: false,
            refusal: None,
            answers_step: None,
            prompt_blocks_stored: None,
            block_rows: None,
            served_us: None,
            how_served: None,
        };

        let encoded = encode_layer_result(&result).unwrap();
        let decoded = decode_layer_result(&encoded).unwrap();
        assert!(decoded.finish_reason.is_none());
    }

    #[test]
    fn layer_result_error_with_message() {
        let result = LayerResult {
            request_id: uuid::Uuid::nil(),
            token_ids: vec![],
            finish_reason: Some(NetworkFinishReason::Error("OOM".to_string())),
            activations: vec![],
            sealed_token_ids: None,
            spec_logits: Vec::new(),
            matched_stop_sequence: None,
            token_logprobs: Vec::new(),
            locally_constructed: false,
            refusal: None,
            answers_step: None,
            prompt_blocks_stored: None,
            block_rows: None,
            served_us: None,
            how_served: None,
        };

        let encoded = encode_layer_result(&result).unwrap();
        let decoded = decode_layer_result(&encoded).unwrap();
        match decoded.finish_reason {
            Some(NetworkFinishReason::Error(msg)) => assert_eq!(msg, "OOM"),
            _ => panic!("Expected Error finish reason"),
        }
    }

    #[test]
    fn decode_layer_forward_too_short() {
        assert!(decode_layer_forward(&[0u8; 10]).is_err());
    }

    #[test]
    fn decode_layer_result_too_short() {
        assert!(decode_layer_result(&[0u8; 10]).is_err());
    }

    // ---- Tensor Compression Tests ----

    #[test]
    fn compress_decompress_roundtrip() {
        let data = vec![0xAB; 4096]; // 4KB of repetitive data
        let compressed = compress_tensor(&data, 1).unwrap();
        assert!(
            compressed.len() < data.len(),
            "repetitive data should compress"
        );
        let decompressed = decompress_tensor(&compressed).unwrap();
        assert_eq!(decompressed, data);
    }

    #[test]
    fn build_tensor_frame_compresses_above_threshold() {
        let payload = vec![0x42; 2048]; // 2KB, above default 1024 threshold
        let frame = compression::build_tensor_frame(&payload, true, 1, 1024);
        // First byte should be the compressed tag
        assert_eq!(frame[0], WIRE_TAG_TENSOR_COMPRESSED);
        // Total frame should be smaller than uncompressed (1+4+2048)
        assert!(frame.len() < 1 + 4 + payload.len());
    }

    #[test]
    fn build_tensor_frame_skips_below_threshold() {
        let payload = vec![0x42; 512]; // 512 bytes, below 1024 threshold
        let frame = compression::build_tensor_frame(&payload, true, 1, 1024);
        // Should use uncompressed tag
        assert_eq!(frame[0], WIRE_TAG_TENSOR);
        assert_eq!(frame.len(), 1 + 4 + payload.len());
    }

    #[test]
    fn build_tensor_frame_skips_when_disabled() {
        let payload = vec![0x42; 4096];
        let frame = compression::build_tensor_frame(&payload, false, 1, 1024);
        assert_eq!(frame[0], WIRE_TAG_TENSOR);
        assert_eq!(frame.len(), 1 + 4 + payload.len());
    }

    #[test]
    fn build_tensor_frame_skips_when_compressed_is_larger() {
        // Random data typically doesn't compress well
        let mut payload = vec![0u8; 2048];
        for (i, byte) in payload.iter_mut().enumerate() {
            *byte = (i.wrapping_mul(17).wrapping_add(37) % 256) as u8;
        }
        let frame = compression::build_tensor_frame(&payload, true, 1, 1024);
        // Should fall back to uncompressed if zstd can't shrink it
        // (or compressed — either is fine as long as roundtrip works)
        let tag = frame[0];
        assert!(tag == WIRE_TAG_TENSOR || tag == WIRE_TAG_TENSOR_COMPRESSED);
    }

    #[test]
    fn codec_tensor_frame_roundtrip() {
        // Simulate the full codec write → read cycle for a compressed tensor
        let payload = vec![0xAA; 8192]; // 8KB repetitive
        let frame = compression::build_tensor_frame(&payload, true, 1, 1024);
        assert_eq!(frame[0], WIRE_TAG_TENSOR_COMPRESSED);

        // Parse: tag(1) + len(4) + data
        let tag = frame[0];
        let len = u32::from_be_bytes(frame[1..5].try_into().unwrap()) as usize;
        let data = &frame[5..5 + len];

        let recovered = match tag {
            WIRE_TAG_TENSOR => data.to_vec(),
            WIRE_TAG_TENSOR_COMPRESSED => decompress_tensor(data).unwrap(),
            _ => panic!("unexpected tag"),
        };
        assert_eq!(recovered, payload);
    }

    #[test]
    fn compressed_layer_forward_roundtrip() {
        // Encode a LayerForward as tensor payload, compress, decompress, decode
        let forward = LayerForward {
            request_id: uuid::Uuid::new_v4(),
            sequence_num: 99,
            index_pos: 512,
            activations: vec![0xBB; 4096],
            format: TensorFormat::FP32,
            model_id: test_model_id(),
            layer_range: (2, 8),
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
        };
        let encoded = encode_layer_forward(&forward).unwrap();

        // Compress
        let compressed = compress_tensor(&encoded, 1).unwrap();
        assert!(compressed.len() < encoded.len());

        // Decompress
        let decompressed = decompress_tensor(&compressed).unwrap();
        assert_eq!(decompressed, encoded);

        // Decode back
        let decoded = decode_layer_forward(&decompressed).unwrap();
        assert_eq!(decoded.request_id, forward.request_id);
        assert_eq!(decoded.sequence_num, 99);
        assert_eq!(decoded.index_pos, 512);
        assert_eq!(decoded.activations.len(), 4096);
        assert_eq!(decoded.layer_range, (2, 8));
        assert_eq!(decoded.model_id, test_model_id());
    }

    #[test]
    fn layer_forward_speculative_trailer_roundtrip() {
        let forward = LayerForward {
            request_id: uuid::Uuid::new_v4(),
            sequence_num: 7,
            index_pos: 100,
            activations: vec![0; 8],
            format: TensorFormat::FP32,
            model_id: test_model_id(),
            layer_range: (0, 32),
            tp_meta: None,
            vision_embeddings: None,
            chain: Vec::new(),
            sender_peer_bytes: None,
            requester_node_id: None,
            pre_embedded: false,
            generated_ids: Vec::new(),
            adapter_id: None,
            draft_tokens: vec![42, 137, 9000, 123456],
            spec_logits_requested: true,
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
        };

        let encoded = encode_layer_forward(&forward).unwrap();
        let decoded = decode_layer_forward(&encoded).unwrap();
        assert_eq!(decoded.draft_tokens, vec![42, 137, 9000, 123456]);
        assert!(decoded.spec_logits_requested);
    }

    #[test]
    fn layer_forward_spec_logits_requested_round_trips_with_empty_drafts() {
        // The DSD verify path (`build_spec_verify_forward`) packs the
        // verify token IDs into `activations` and leaves `draft_tokens`
        // empty — the worker only needs `spec_logits_requested` as the
        // gate. The encoder MUST emit the 0x03 trailer in this case so
        // the flag survives the round-trip; the previous "skip trailer
        // when draft_tokens empty" gate silently broke DSD-with-remote.
        let forward = LayerForward {
            request_id: uuid::Uuid::new_v4(),
            sequence_num: 0,
            index_pos: 0,
            activations: vec![0; 8],
            format: TensorFormat::FP32,
            model_id: test_model_id(),
            layer_range: (0, 4),
            tp_meta: None,
            vision_embeddings: None,
            chain: Vec::new(),
            sender_peer_bytes: None,
            requester_node_id: None,
            pre_embedded: false,
            generated_ids: Vec::new(),
            adapter_id: None,
            draft_tokens: vec![],
            spec_logits_requested: true,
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
        };
        let encoded = encode_layer_forward(&forward).unwrap();
        let decoded = decode_layer_forward(&encoded).unwrap();
        assert!(decoded.draft_tokens.is_empty());
        assert!(
            decoded.spec_logits_requested,
            "spec_logits_requested must survive round-trip even when draft_tokens is empty"
        );
    }

    #[test]
    fn layer_forward_no_speculative_trailer_when_both_empty() {
        // When BOTH draft_tokens is empty AND spec_logits_requested is
        // false, no trailer should be emitted.
        let forward = LayerForward {
            request_id: uuid::Uuid::new_v4(),
            sequence_num: 0,
            index_pos: 0,
            activations: vec![0; 8],
            format: TensorFormat::FP32,
            model_id: test_model_id(),
            layer_range: (0, 4),
            tp_meta: None,
            vision_embeddings: None,
            chain: Vec::new(),
            sender_peer_bytes: None,
            requester_node_id: None,
            pre_embedded: false,
            generated_ids: Vec::new(),
            adapter_id: None,
            draft_tokens: vec![],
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
        };
        let encoded = encode_layer_forward(&forward).unwrap();
        let decoded = decode_layer_forward(&encoded).unwrap();
        assert!(decoded.draft_tokens.is_empty());
        assert!(!decoded.spec_logits_requested);
    }

    #[test]
    fn layer_result_speculative_logits_roundtrip() {
        let result = LayerResult {
            request_id: uuid::Uuid::new_v4(),
            token_ids: vec![],
            finish_reason: None,
            activations: vec![],
            sealed_token_ids: None,
            spec_logits: vec![
                vec![1.0, 2.0, 3.0],
                vec![-1.5, 0.0, 2.5, 100.0],
                vec![0.0; 16],
            ],
            matched_stop_sequence: None,
            token_logprobs: Vec::new(),
            locally_constructed: false,
            refusal: None,
            answers_step: None,
            prompt_blocks_stored: None,
            block_rows: None,
            served_us: None,
            how_served: None,
        };
        let encoded = encode_layer_result(&result).unwrap();
        let decoded = decode_layer_result(&encoded).unwrap();
        assert_eq!(decoded.spec_logits.len(), 3);
        assert_eq!(decoded.spec_logits[0], vec![1.0, 2.0, 3.0]);
        assert_eq!(decoded.spec_logits[1], vec![-1.5, 0.0, 2.5, 100.0]);
        assert_eq!(decoded.spec_logits[2], vec![0.0; 16]);
    }

    #[test]
    fn layer_result_matched_stop_sequence_roundtrip() {
        let result = LayerResult {
            request_id: uuid::Uuid::new_v4(),
            token_ids: vec![42],
            finish_reason: Some(NetworkFinishReason::Stop),
            activations: vec![],
            sealed_token_ids: None,
            spec_logits: Vec::new(),
            matched_stop_sequence: Some("\n\nHuman:".to_string()),
            token_logprobs: Vec::new(),
            locally_constructed: false,
            refusal: None,
            answers_step: None,
            prompt_blocks_stored: None,
            block_rows: None,
            served_us: None,
            how_served: None,
        };
        let encoded = encode_layer_result(&result).unwrap();
        let decoded = decode_layer_result(&encoded).unwrap();
        assert_eq!(decoded.matched_stop_sequence.as_deref(), Some("\n\nHuman:"));
    }

    #[test]
    fn layer_result_token_logprobs_roundtrip() {
        let entries = vec![
            swarmllm_types::TokenLogProbEntry {
                token: "hello".to_string(),
                logprob: -0.5,
                top_logprobs: vec![("hi".to_string(), -1.2)],
            },
            swarmllm_types::TokenLogProbEntry {
                token: " world".to_string(),
                logprob: -2.3,
                top_logprobs: Vec::new(),
            },
        ];
        let result = LayerResult {
            request_id: uuid::Uuid::new_v4(),
            token_ids: vec![1, 2],
            finish_reason: None,
            activations: vec![],
            sealed_token_ids: None,
            spec_logits: Vec::new(),
            matched_stop_sequence: None,
            token_logprobs: entries.clone(),
            locally_constructed: false,
            refusal: None,
            answers_step: None,
            prompt_blocks_stored: None,
            block_rows: None,
            served_us: None,
            how_served: None,
        };
        let encoded = encode_layer_result(&result).unwrap();
        let decoded = decode_layer_result(&encoded).unwrap();
        assert_eq!(decoded.token_logprobs.len(), 2);
        assert_eq!(decoded.token_logprobs[0].token, "hello");
        assert!((decoded.token_logprobs[0].logprob - (-0.5)).abs() < 1e-6);
        assert_eq!(
            decoded.token_logprobs[0].top_logprobs,
            vec![("hi".to_string(), -1.2)]
        );
        assert_eq!(decoded.token_logprobs[1].token, " world");
    }

    /// The coordinator decides whether to send a forward again by the TYPE of
    /// the refusal, never by its message — so the type has to survive the
    /// wire, and an ordinary error must not come back wearing one.
    #[test]
    fn a_refusal_crosses_the_wire_as_a_type() {
        let id = uuid::Uuid::new_v4();
        let refused = LayerResult::error(id, "Could not decrypt forward")
            .with_refusal(swarmllm_types::ForwardRefusal::Undecryptable);
        let decoded = decode_layer_result(&encode_layer_result(&refused).unwrap()).unwrap();
        assert_eq!(
            decoded.refusal,
            Some(swarmllm_types::ForwardRefusal::Undecryptable)
        );
        assert!(matches!(
            decoded.finish_reason,
            Some(NetworkFinishReason::Error(ref m)) if m == "Could not decrypt forward"
        ));

        let plain = LayerResult::error(id, "Could not decrypt forward");
        let decoded = decode_layer_result(&encode_layer_result(&plain).unwrap()).unwrap();
        assert_eq!(
            decoded.refusal, None,
            "the same words without the type are no refusal"
        );
    }

    /// An older decoder reads 0x03, 0x04, 0x05 in order and stops at the first
    /// marker it does not know. So the refusal is harmless to it only while it
    /// is the LAST thing in the frame; placed any earlier it would hide the
    /// trailers after it. Pinned on the richest frame there is.
    #[test]
    fn the_refusal_trailer_is_the_last_thing_in_the_frame() {
        let mut result = LayerResult::error(uuid::Uuid::new_v4(), "refused")
            .with_refusal(swarmllm_types::ForwardRefusal::Undecryptable);
        result.spec_logits = vec![vec![1.0, 2.0]];
        result.matched_stop_sequence = Some("stop".into());
        result.token_logprobs = vec![swarmllm_types::TokenLogProbEntry {
            token: "x".into(),
            logprob: -1.0,
            top_logprobs: Vec::new(),
        }];
        let encoded = encode_layer_result(&result).unwrap();
        assert!(
            encoded.ends_with(&[0x06, 1]),
            "the refusal must close the frame"
        );

        // What a decoder without the trailer sees: everything before it, intact.
        let without = decode_layer_result(&encoded[..encoded.len() - 2]).unwrap();
        assert_eq!(without.refusal, None);
        assert_eq!(without.spec_logits, result.spec_logits);
        assert_eq!(without.matched_stop_sequence.as_deref(), Some("stop"));
        assert_eq!(without.token_logprobs.len(), 1);
    }

    /// The step a result answers (#113) crosses the wire, and a frame carrying
    /// it is EXACTLY the frame without it plus five trailing bytes — which is
    /// what makes it harmless to a coordinator that predates it: its decoder
    /// returns after the last trailer it knows and never reads further, with or
    /// without a refusal in front.
    #[test]
    fn the_step_a_result_answers_rides_after_everything_an_older_decoder_reads() {
        let rid = uuid::Uuid::new_v4();
        for refused in [false, true] {
            let mut plain = LayerResult::error(rid, "x");
            if refused {
                plain = plain.with_refusal(swarmllm_types::ForwardRefusal::Undecryptable);
            }
            plain.activations = vec![1, 2, 3, 4];
            let stepped = plain.clone().answering(0x01020304, (3, 9));
            let without = encode_layer_result(&plain).unwrap();
            let with = encode_layer_result(&stepped).unwrap();
            assert_eq!(&with[..without.len()], &without[..], "refused={refused}");
            assert_eq!(
                &with[without.len()..],
                &[0x07, 0x04, 0x03, 0x02, 0x01, 3, 0, 0, 0, 9, 0, 0, 0]
            );

            let back = decode_layer_result(&with).unwrap();
            assert_eq!(
                back.answers_step,
                Some(crate::types::ResultStep {
                    index_pos: 0x01020304,
                    layer_range: (3, 9),
                    stream_seq: None,
                })
            );
            assert_eq!(back.refusal.is_some(), refused);
            assert_eq!(back.activations, vec![1, 2, 3, 4]);
            assert_eq!(decode_layer_result(&without).unwrap().answers_step, None);
            // A truncated trailer is refused, not read as some other step.
            assert!(decode_layer_result(&with[..with.len() - 1]).is_err());
        }
    }

    /// A streamed verify's number rides inside the step, after `0x07`: an
    /// older decoder reads the step and stops, and this one reads the number.
    #[test]
    fn a_streamed_answer_names_its_number_after_the_step() {
        let rid = uuid::Uuid::new_v4();
        let plain = LayerResult::error(rid, "x").answering(9, (14, 28));
        let streamed = LayerResult::error(rid, "x").answering_step(crate::types::ResultStep {
            index_pos: 9,
            layer_range: (14, 28),
            stream_seq: Some(0x0102_0304),
        });
        let without = encode_layer_result(&plain).unwrap();
        let with = encode_layer_result(&streamed).unwrap();
        assert_eq!(&with[..without.len()], &without[..]);
        assert_eq!(&with[without.len()..], &[0x08, 0x04, 0x03, 0x02, 0x01]);
        assert_eq!(
            decode_layer_result(&with).unwrap().answers_step,
            streamed.answers_step
        );
        // What a decoder that stops after 0x07 sees: the step, no number.
        assert_eq!(
            decode_layer_result(&without).unwrap().answers_step,
            plain.answers_step
        );
        assert!(decode_layer_result(&with[..with.len() - 1]).is_err());
    }

    /// FUTURE_WORK #10: the blocks a segment stored ride after the step and its
    /// stream number, where a decoder that predates them has stopped — so it
    /// reads the step and the number as before.
    #[test]
    fn the_prompt_blocks_stored_ride_after_the_step_and_its_number() {
        let rid = uuid::Uuid::new_v4();
        let step = crate::types::ResultStep {
            index_pos: 0,
            layer_range: (0, 14),
            stream_seq: Some(7),
        };
        let without = LayerResult::error(rid, "x").answering_step(step);
        let mut with = without.clone();
        with.prompt_blocks_stored = Some(0x0102_0304);
        let a = encode_layer_result(&without).unwrap();
        let b = encode_layer_result(&with).unwrap();
        assert_eq!(&b[..a.len()], &a[..]);
        assert_eq!(&b[a.len()..], &[0x09, 0x04, 0x03, 0x02, 0x01]);
        let back = decode_layer_result(&b).unwrap();
        assert_eq!(back.prompt_blocks_stored, Some(0x0102_0304));
        assert_eq!(back.answers_step, Some(step));
        assert_eq!(decode_layer_result(&a).unwrap().prompt_blocks_stored, None);
        assert!(decode_layer_result(&b[..b.len() - 1]).is_err());
        // Without a step in front of it, too.
        let mut bare = LayerResult::error(rid, "x");
        bare.prompt_blocks_stored = Some(3);
        let c = encode_layer_result(&bare).unwrap();
        assert_eq!(
            decode_layer_result(&c).unwrap().prompt_blocks_stored,
            Some(3)
        );
    }

    /// #388: the served time rides LAST, after the step, its number and the
    /// stored blocks — a decoder that predates it reads all of those as before
    /// and stops at `0x0A`; one cut short is refused, never read as a time.
    #[test]
    fn the_served_time_rides_after_every_older_trailer() {
        let rid = uuid::Uuid::new_v4();
        let step = crate::types::ResultStep {
            index_pos: 9,
            layer_range: (0, 24),
            stream_seq: Some(3),
        };
        let mut without = LayerResult::error(rid, "x").answering_step(step);
        without.prompt_blocks_stored = Some(2);
        let mut with = without.clone();
        with.served_us = Some(0x0A0B_0C0D);
        let a = encode_layer_result(&without).unwrap();
        let b = encode_layer_result(&with).unwrap();
        assert_eq!(&b[..a.len()], &a[..]);
        assert_eq!(&b[a.len()..], &[0x0A, 0x0D, 0x0C, 0x0B, 0x0A]);
        let back = decode_layer_result(&b).unwrap();
        assert_eq!(back.served_us, Some(0x0A0B_0C0D));
        assert_eq!(back.answers_step, Some(step));
        assert_eq!(back.prompt_blocks_stored, Some(2));
        assert_eq!(decode_layer_result(&a).unwrap().served_us, None);
        assert!(decode_layer_result(&b[..b.len() - 1]).is_err());
        // Alone, too.
        let mut bare = LayerResult::error(rid, "x");
        bare.served_us = Some(41_000);
        let c = encode_layer_result(&bare).unwrap();
        assert_eq!(decode_layer_result(&c).unwrap().served_us, Some(41_000));
    }

    /// #428 stage 3: a block drafter's rows ride after the served time — a
    /// decoder that predates them reads everything before and stops at `0x0B`;
    /// one cut short, naming no layer, or claiming more bytes than its bound
    /// is refused, never read as rows.
    #[test]
    fn a_block_drafters_rows_ride_after_the_served_time() {
        let rid = uuid::Uuid::new_v4();
        let mut without = LayerResult::error(rid, "x");
        without.served_us = Some(41_000);
        let rows = crate::types::BlockRows {
            layers: vec![8, 30],
            from: 0x0102_0304,
            data: (0..24u8).collect(),
        };
        let mut with = without.clone();
        with.block_rows = Some(rows.clone());
        let a = encode_layer_result(&without).unwrap();
        let b = encode_layer_result(&with).unwrap();
        assert_eq!(&b[..a.len()], &a[..]);
        assert_eq!(b.len(), a.len() + 2 + 4 * 2 + 8 + 24);
        let back = decode_layer_result(&b).unwrap();
        assert_eq!(back.block_rows, Some(rows.clone()));
        assert_eq!(back.served_us, Some(41_000));
        assert_eq!(decode_layer_result(&a).unwrap().block_rows, None);
        for cut in 1..(2 + 4 * 2 + 8 + 24) {
            assert!(
                decode_layer_result(&b[..b.len() - cut]).is_err(),
                "cut {cut} bytes short"
            );
        }
        let mut forged = a.clone();
        forged.extend_from_slice(&[0x0B, 0]);
        forged.extend_from_slice(&[0; 8]);
        assert!(decode_layer_result(&forged).is_err(), "no layers");
        let mut forged = a.clone();
        forged.extend_from_slice(&[0x0B, 1]);
        forged.extend_from_slice(&8u32.to_le_bytes());
        forged.extend_from_slice(&0u32.to_le_bytes());
        forged.extend_from_slice(&((MOST_BLOCK_ROW_BYTES + 1) as u32).to_le_bytes());
        assert!(decode_layer_result(&forged).is_err(), "past the bound");
        let mut empty = with;
        empty.block_rows.as_mut().unwrap().layers.clear();
        assert!(encode_layer_result(&empty).is_err());
        // Alone, too.
        let mut bare = LayerResult::error(rid, "x");
        bare.block_rows = Some(rows.clone());
        let c = encode_layer_result(&bare).unwrap();
        assert_eq!(decode_layer_result(&c).unwrap().block_rows, Some(rows));
    }

    /// The report of how a segment served a forward rides LAST, after the
    /// block rows — a decoder that predates it reads everything before and
    /// stops at `0x0C`; one cut short is refused, and a layers code this build
    /// does not know is read as no report, never as one of ours.
    #[test]
    fn how_a_segment_served_rides_after_every_older_trailer() {
        let rid = uuid::Uuid::new_v4();
        let mut without = LayerResult::error(rid, "x");
        without.served_us = Some(41_000);
        without.block_rows = Some(crate::types::BlockRows {
            layers: vec![8],
            from: 0,
            data: vec![1, 2],
        });
        let how = crate::types::HowServed {
            layers: crate::types::LayersFrom::Copy,
            load_us: 0x0102_0304,
            worker_us: 0x0506_0708,
        };
        let mut with = without.clone();
        with.how_served = Some(how);
        let a = encode_layer_result(&without).unwrap();
        let b = encode_layer_result(&with).unwrap();
        assert_eq!(&b[..a.len()], &a[..]);
        assert_eq!(&b[a.len()..], &[0x0C, 2, 4, 3, 2, 1, 8, 7, 6, 5]);
        let back = decode_layer_result(&b).unwrap();
        assert_eq!(back.how_served, Some(how));
        assert_eq!(back.served_us, Some(41_000));
        assert!(back.block_rows.is_some());
        assert_eq!(decode_layer_result(&a).unwrap().how_served, None);
        assert!(decode_layer_result(&b[..b.len() - 1]).is_err());
        let mut unknown = b.clone();
        unknown[a.len() + 1] = 9;
        assert_eq!(decode_layer_result(&unknown).unwrap().how_served, None);
        // Alone, too, for each kind.
        for layers in [
            crate::types::LayersFrom::Loaded,
            crate::types::LayersFrom::Copy,
            crate::types::LayersFrom::Disk,
            crate::types::LayersFrom::DiskFirst,
            crate::types::LayersFrom::DiskAgain,
            crate::types::LayersFrom::DiskBesideCover,
            crate::types::LayersFrom::DiskBesideOthers,
        ] {
            let mut bare = LayerResult::error(rid, "x");
            bare.how_served = Some(crate::types::HowServed { layers, ..how });
            let c = encode_layer_result(&bare).unwrap();
            assert_eq!(
                decode_layer_result(&c)
                    .unwrap()
                    .how_served
                    .map(|h| h.layers),
                Some(layers)
            );
        }
    }

    /// A reason a newer peer knows and this build does not is read as no
    /// reason — the behaviour before the trailer existed — not as a broken
    /// result that loses the error it carries.
    #[test]
    fn an_unknown_refusal_code_reads_as_no_refusal() {
        let refused = LayerResult::error(uuid::Uuid::new_v4(), "refused")
            .with_refusal(swarmllm_types::ForwardRefusal::Undecryptable);
        let mut encoded = encode_layer_result(&refused).unwrap();
        *encoded.last_mut().unwrap() = 0xEE;
        let decoded = decode_layer_result(&encoded).unwrap();
        assert_eq!(decoded.refusal, None);
        assert!(matches!(
            decoded.finish_reason,
            Some(NetworkFinishReason::Error(_))
        ));
    }

    #[test]
    fn layer_result_old_decoder_skips_unknown_trailers() {
        // Encode a NEW-style result with both trailers; decode it. Verifies
        // the round-trip works even when both new optional trailers are
        // present alongside spec_logits.
        let result = LayerResult {
            request_id: uuid::Uuid::new_v4(),
            token_ids: vec![7],
            finish_reason: Some(NetworkFinishReason::Stop),
            activations: vec![],
            sealed_token_ids: None,
            spec_logits: vec![vec![0.1, 0.2, 0.3]],
            matched_stop_sequence: Some("STOP".to_string()),
            token_logprobs: vec![swarmllm_types::TokenLogProbEntry {
                token: "x".to_string(),
                logprob: -1.0,
                top_logprobs: Vec::new(),
            }],
            locally_constructed: false,
            refusal: None,
            answers_step: None,
            prompt_blocks_stored: None,
            block_rows: None,
            served_us: None,
            how_served: None,
        };
        let encoded = encode_layer_result(&result).unwrap();
        let decoded = decode_layer_result(&encoded).unwrap();
        assert_eq!(decoded.spec_logits.len(), 1);
        assert_eq!(decoded.matched_stop_sequence.as_deref(), Some("STOP"));
        assert_eq!(decoded.token_logprobs.len(), 1);
    }

    /// Build a PrefixKv response frame the same way `write_response` does
    /// (test helper, mirrors the production write path) so we can exercise
    /// the codec from both ends without standing up a libp2p stream.
    fn build_prefix_kv_frame(
        request_id: uuid::Uuid,
        payload: Option<&[u8]>,
        compress: bool,
        level: i32,
        threshold: usize,
    ) -> Vec<u8> {
        let (flag, body): (u8, std::borrow::Cow<'_, [u8]>) = match payload {
            None => (0, std::borrow::Cow::Borrowed(&[][..])),
            Some(raw) => {
                if compress && raw.len() >= threshold {
                    match compression::compress_tensor(raw, level) {
                        Ok(c) if c.len() < raw.len() => (2, std::borrow::Cow::Owned(c)),
                        _ => (1, std::borrow::Cow::Borrowed(raw)),
                    }
                } else {
                    (1, std::borrow::Cow::Borrowed(raw))
                }
            }
        };
        let payload_len = 16 + 1 + body.len();
        let len_bytes = (payload_len as u32).to_be_bytes();
        let mut frame = Vec::with_capacity(1 + 4 + payload_len);
        frame.push(WIRE_TAG_PREFIX_KV);
        frame.extend_from_slice(&len_bytes);
        frame.extend_from_slice(request_id.as_bytes());
        frame.push(flag);
        frame.extend_from_slice(&body);
        frame
    }

    /// Decode the body of a PrefixKv frame (skipping tag + length header,
    /// matching the read_response branch on WIRE_TAG_PREFIX_KV).
    fn decode_prefix_kv_body(frame: &[u8]) -> (uuid::Uuid, u8, Option<Vec<u8>>) {
        assert_eq!(frame[0], WIRE_TAG_PREFIX_KV);
        let len = u32::from_be_bytes(frame[1..5].try_into().unwrap()) as usize;
        let body = &frame[5..5 + len];
        let mut uuid_bytes = [0u8; 16];
        uuid_bytes.copy_from_slice(&body[..16]);
        let request_id = uuid::Uuid::from_bytes(uuid_bytes);
        let flag = body[16];
        let payload = match flag {
            0 => None,
            1 => Some(body[17..].to_vec()),
            2 => Some(decompress_tensor(&body[17..]).unwrap()),
            other => panic!("unknown PrefixKv flag: {other}"),
        };
        (request_id, flag, payload)
    }

    #[test]
    fn prefix_kv_compresses_when_flag_on() {
        let req_id = uuid::Uuid::new_v4();
        // 8 KB of zero-ish data — the realistic shape (KV padding regions
        // beyond token_count are zero-initialized).
        let payload = vec![0u8; 8192];
        let frame = build_prefix_kv_frame(req_id, Some(&payload), true, 1, 1024);
        let (got_id, flag, recovered) = decode_prefix_kv_body(&frame);
        assert_eq!(got_id, req_id);
        assert_eq!(flag, 2, "should have used compressed flag");
        assert_eq!(recovered.unwrap(), payload);
        // Compressed body is smaller than raw + uuid + flag overhead
        assert!(frame.len() < 1 + 4 + 16 + 1 + payload.len());
    }

    #[test]
    fn prefix_kv_skips_compression_when_flag_off() {
        let req_id = uuid::Uuid::new_v4();
        let payload = vec![0u8; 8192];
        let frame = build_prefix_kv_frame(req_id, Some(&payload), false, 1, 1024);
        let (got_id, flag, recovered) = decode_prefix_kv_body(&frame);
        assert_eq!(got_id, req_id);
        assert_eq!(flag, 1, "should have used raw flag");
        assert_eq!(recovered.unwrap(), payload);
    }

    #[test]
    fn prefix_kv_skips_compression_below_threshold() {
        let req_id = uuid::Uuid::new_v4();
        let payload = vec![0u8; 512];
        let frame = build_prefix_kv_frame(req_id, Some(&payload), true, 1, 1024);
        let (_id, flag, recovered) = decode_prefix_kv_body(&frame);
        assert_eq!(flag, 1, "below threshold should stay raw");
        assert_eq!(recovered.unwrap(), payload);
    }

    #[test]
    fn prefix_kv_falls_back_when_compressed_is_larger() {
        // Random data doesn't compress well — codec should silently fall
        // back to flag=1 rather than emit a larger compressed frame.
        let req_id = uuid::Uuid::new_v4();
        let mut payload = vec![0u8; 2048];
        for (i, byte) in payload.iter_mut().enumerate() {
            *byte = (i.wrapping_mul(31).wrapping_add(7) % 256) as u8;
        }
        let frame = build_prefix_kv_frame(req_id, Some(&payload), true, 1, 1024);
        let (_id, flag, recovered) = decode_prefix_kv_body(&frame);
        // Either path is acceptable as long as the round-trip is exact.
        assert!(flag == 1 || flag == 2);
        assert_eq!(recovered.unwrap(), payload);
    }

    #[test]
    fn prefix_kv_miss_has_no_payload_regardless_of_flag() {
        let req_id = uuid::Uuid::new_v4();
        let frame = build_prefix_kv_frame(req_id, None, true, 1, 1024);
        let (got_id, flag, recovered) = decode_prefix_kv_body(&frame);
        assert_eq!(got_id, req_id);
        assert_eq!(flag, 0, "miss frames always use flag=0");
        assert!(recovered.is_none());
    }
    /// #589: a header piece crosses the wire whole — the header's length, the
    /// piece's offset and bytes — and a refusal or a busy answer as itself; the frame's
    /// own header is the one `read_wire_frame` strips (tag, then its body's
    /// length).
    #[test]
    fn a_header_piece_and_a_refusal_cross_the_wire_unchanged() {
        use crate::types::HeaderAnswer;
        let piece = HeaderAnswer::Piece(crate::types::HeaderPiece {
            header_len: 6 << 20,
            offset: 1 << 20,
            bytes: vec![7; 4096],
        });
        for answer in [piece, HeaderAnswer::Declined, HeaderAnswer::Busy] {
            let resp = ModelHeaderDataResp {
                request_id: uuid::Uuid::new_v4(),
                answer,
            };
            let frame = encode_model_header_frame(&resp).unwrap();
            assert_eq!(frame[0], WIRE_TAG_MODEL_HEADER);
            assert!(RESPONSE_LARGE_TAGS.contains(&WIRE_TAG_MODEL_HEADER));
            let len = u32::from_be_bytes(frame[1..5].try_into().unwrap()) as usize;
            assert_eq!(len, frame.len() - 5);
            assert_eq!(decode_model_header_frame(&frame[5..]).unwrap(), resp);
        }
    }

    /// #589: what a peer may send wrongly in a header frame is refused, never
    /// sized from: a piece past the cap, a short frame, an unknown flag, a
    /// refusal carrying bytes.
    #[test]
    fn a_header_frame_shaped_wrong_is_refused_unread() {
        let good = encode_model_header_frame(&ModelHeaderDataResp {
            request_id: uuid::Uuid::nil(),
            answer: crate::types::HeaderAnswer::Piece(crate::types::HeaderPiece {
                header_len: 10,
                offset: 0,
                bytes: vec![2; 10],
            }),
        })
        .unwrap();
        let body = &good[5..];
        assert!(decode_model_header_frame(body).is_ok());
        assert!(decode_model_header_frame(&body[..MODEL_HEADER_FIXED_LEN - 1]).is_err());
        assert!(decode_model_header_frame(&body[..16]).is_err());
        let mut flag = body.to_vec();
        flag[16] = 3;
        assert!(decode_model_header_frame(&flag).is_err());
        for refusal in [0u8, 2] {
            let mut with_bytes = body[..17].to_vec();
            with_bytes[16] = refusal;
            with_bytes.push(0);
            assert!(decode_model_header_frame(&with_bytes).is_err());
        }
        let mut long = body[..MODEL_HEADER_FIXED_LEN].to_vec();
        long.resize(
            MODEL_HEADER_FIXED_LEN + MODEL_HEADER_PIECE_BYTES as usize + 1,
            0,
        );
        assert!(decode_model_header_frame(&long).is_err());
        long.pop();
        assert!(decode_model_header_frame(&long).is_ok());
    }
}
