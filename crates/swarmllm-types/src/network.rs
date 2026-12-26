//! Wire-level P2P protocol messages: SwarmMessage, commands, rebalancing.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::credits::{CreditGossip, CreditTransaction};
use crate::identity::NicknameGossip;
use crate::ids::{ModelId, NodeId, ShardId};
use crate::inference::{
    InferenceError, InferenceRequest, LayerForward, LayerResult, PipelineAssignment,
    RemoteGenerateRequest, ResultStep, StreamingToken, TpAllReduceRequest, TpAllReduceResponse,
    TpRingChunk, VisionEncodeRequest, VisionEncodeResponse,
};
use crate::model::ModelManifest;
use crate::node::{NodeCapability, PeerExchangeResponse};
use crate::pool::PoolMessage;

/// A SwarmMessage wrapped with transport-authenticated sender identity.
/// The `sender` field is set by NetworkManager from the Noise-authenticated PeerId
/// (for request_response) or from the Ed25519-verified gossip signature.
/// This allows the dispatch handler to verify that message-internal sender claims
/// (e.g., ShardAnnounce.node_id) match the actual authenticated sender.
#[derive(Clone, Debug)]
pub struct AuthenticatedMessage {
    /// Transport-authenticated sender NodeId. None only for locally-generated messages.
    pub sender: Option<NodeId>,
    pub message: SwarmMessage,
    /// How it reached us — which decides what its arrival PROVES. Required,
    /// so a new delivery path cannot leave it to a default.
    pub transport: MessageTransport,
}

/// How an inbound message reached this node. Local only; never on the wire.
///
/// The two say different things about everyone ELSE. GossipSub floods a
/// message to every subscriber, so receiving one is evidence the whole swarm
/// was handed it. A request-response delivery, a relayed envelope or a tensor
/// stream reached this node alone — the point-to-point manifest catch-up a
/// newcomer gets is the case that matters, since it arrives as an ordinary
/// `ModelManifest` and must not be mistaken for a swarm-wide announcement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MessageTransport {
    /// Delivered by GossipSub: every subscriber was sent it.
    Gossip,
    /// Delivered to this node alone (request-response, relay, tensor stream).
    Direct,
}

/// Top-level enum for all protocol messages sent over libp2p.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum SwarmMessage {
    // Discovery
    ShardAnnounce(ShardAnnounce),
    NodeCapabilityUpdate(NodeCapability),

    // Inference pipeline
    InferenceRequest(InferenceRequest),
    PipelineAssignment(PipelineAssignment),
    LayerForward(LayerForward),
    LayerResult(LayerResult),
    InferenceError(InferenceError),

    // Model manifest distribution
    ModelManifest(ModelManifest),

    // Credits
    CreditTransaction(CreditTransaction),

    // Health
    HealthPing {
        nonce: u64,
        timestamp: u64,
        /// Sender's node ID (for updating peer load in registry).
        #[serde(default)]
        node_id: Option<NodeId>,
        /// Number of active inference requests on the sender.
        #[serde(default)]
        active_request_count: u32,
    },
    HealthPong {
        nonce: u64,
        timestamp: u64,
        /// Sender's node ID (for updating peer load in registry).
        #[serde(default)]
        node_id: Option<NodeId>,
        /// Number of active inference requests on the sender.
        #[serde(default)]
        active_request_count: u32,
    },

    // Credits — gossip
    CreditGossip(CreditGossip),

    // Identity
    NicknameGossip(NicknameGossip),

    // Device Pools
    PoolMessage(PoolMessage),

    // Streaming — incremental token from the final pipeline node back to the originator
    StreamingToken(StreamingToken),

    // Shard download progress — broadcast so other nodes see downloads in progress
    ShardDownloadProgress(ShardDownloadProgress),

    // HuggingFace source gossip — tells peers where to download model shards from HF
    HfSourceGossip(HfSourceGossip),

    // Forward secrecy — ephemeral ECDH key exchange
    EphemeralKeyExchange(EphemeralKeyExchange),

    // Peer Exchange (PEX) — exchange known peer addresses on connection
    PeerExchangeRequest,
    PeerExchangeResponse(PeerExchangeResponse),

    // Vision — distributed mmproj encoding
    VisionEncodeRequest(VisionEncodeRequest),
    VisionEncodeResponse(VisionEncodeResponse),

    // Remote-generate fast path for single-segment distributed inference
    RemoteGenerateRequest(RemoteGenerateRequest),

    // Tensor Parallelism — AllReduce coordination
    TpAllReduceRequest(TpAllReduceRequest),
    TpAllReduceResponse(TpAllReduceResponse),
    /// Ring AllReduce: chunk sent between adjacent TP ranks.
    TpRingChunk(TpRingChunk),

    // Geo-aware regional gossip — Phase 18
    RegionShardSummary(RegionShardSummary),
    ModelDemandGossip(ModelDemandGossip),

    // Cross-node prefix-cache sharing (Item 8 Phase 1)
    PrefixCacheAnnounce(PrefixCacheAnnounce),

    // Cross-node inference cancellation. Sent by the request originator to
    // every peer involved in the pipeline when the caller flips
    // `InferenceRequest.cancel` or hangs up the SSE stream. Remote dispatch
    // resolves `request_id` against its `active_pipelines` map and signals
    // the worker subprocess to bail on the next decode iteration.
    CancelInference(CancelInference),

    // R130 — cross-pool / cross-node wishlist coordination. Opt-in publisher;
    // every node that opts in periodically gossips its top-K wishlist entries
    // on the existing regions topic. Receivers blend foreign interest into
    // their own wishlist score as a soft boost. Privacy-sensitive (publishes
    // what THIS node wants) so default-off.
    WishlistAnnouncement(WishlistAnnouncement),

    // R134 — inter-pool model availability. Pool owners opt in via
    // `pool.share_model_catalog` and announce which models their pool
    // serves. Receivers cache as a discovery signal — surfaces in the
    // admin UI as "Pool X also serves Y". Wire format ONLY; cross-pool
    // routing is a separate design decision still pending discussion.
    PoolModelAvailability(PoolModelAvailability),

    // NETWORKING_PLAN Phase 1 — application-level inference relay. When two
    // nodes cannot form a direct connection (both NAT'd, no hole-punch), an
    // inference message is routed through a mutually-reachable relay peer
    // (typically the anchor). The relay routes on the cleartext `relay_to`
    // header but never sees the plaintext inner message (end-to-end sealed
    // for `relay_to`). Additive: an older node that can't deserialize this
    // variant simply never receives one — the sender gates on the peer's
    // advertised capability before wrapping.
    RelayedEnvelope(RelayedEnvelope),

    // A coordinator asking the node serving a remote-generate reply to send
    // a range of its content tokens again (gotcha #438). Additive: gated on
    // `features::RESEND_TOKENS`, so an older node is never sent one.
    ResendTokens(ResendTokens),

    // Forward secrecy — the initiator of an ephemeral exchange proving it has
    // installed the new key. Additive: gated on
    // `features::SESSION_KEY_CONFIRM`, so an older node is never sent one.
    SessionKeyConfirm(SessionKeyConfirm),

    // Announce-then-pull for model manifests (FUTURE_WORK #91 (2)): which
    // version of each manifest a peer holds, and a request for the ones the
    // receiver lacks. Point to point only, gated on
    // `features::MANIFEST_DIGESTS` at the sender.
    ManifestDigest(ManifestDigest),
    ManifestPull(ManifestPull),

    // A split's coordinator asking each peer, before the prompt pass, whether
    // its conversation memory holds the prompt over its segments, and the
    // answer (FUTURE_WORK #252 (b)). Point to point, gated on
    // `features::PROMPT_ADMISSION` at the sender.
    PromptAdmissionAsk(PromptAdmissionAsk),
    PromptAdmissionAnswer(PromptAdmissionAnswer),

    // A requester's guesses for a split its head leads (#318). Point to point,
    // gated on `features::REQUESTER_GUESSES` at the sender.
    RequesterGuesses(RequesterGuesses),

    // A chain hop's own report of how long it held a request's forwards, to
    // that request's coordinator once the reply is over (#427). Point to
    // point, gated on `features::HOP_TIMINGS` at the sender.
    HopTimings(HopTimings),

    // How far a peer serving a whole-model hand-off has read its prompt, to
    // the requester that asked for it (#430). Point to point, sent only where
    // the request asked (`RemoteGenerateRequest::wants_prompt_progress`) and
    // the requester advertises `features::PROMPT_PROGRESS`.
    PromptProgress(PromptProgress),

    // A pool owner reading or changing one of its linked computers' settings
    // from its own dashboard, and that computer's answer (#565). Point to
    // point, never relayed or gossiped, gated at the sender on
    // `features::DEVICE_SETTINGS`.
    DeviceSettingsAsk(DeviceSettingsAsk),
    DeviceSettingsAnswer(DeviceSettingsAnswer),

    // A split's coordinator, at a reply's end, to a segment advertising
    // `features::KEEPS_REPLY`, in place of `CancelInference` (#433 (3)): keep
    // the conversation, then release it. And the segment's answer, straight
    // back to the coordinator. Point to point.
    KeepReply(KeepReply),
    ReplyKept(ReplyKept),
}

impl SwarmMessage {
    /// The variant's name, for diagnostics.
    ///
    /// Deliberately an EXHAUSTIVE match with no `_` arm: this is read when the
    /// message dispatcher has stopped consuming and the only question worth
    /// answering is *which message was it handling* (`docs/FUTURE_WORK.md` #90).
    /// A catch-all would answer "unknown" for precisely the new variant nobody
    /// has debugged yet, so a new variant must fail the build here instead.
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::ShardAnnounce(_) => "ShardAnnounce",
            Self::NodeCapabilityUpdate(_) => "NodeCapabilityUpdate",
            Self::InferenceRequest(_) => "InferenceRequest",
            Self::PipelineAssignment(_) => "PipelineAssignment",
            Self::LayerForward(_) => "LayerForward",
            Self::LayerResult(_) => "LayerResult",
            Self::InferenceError(_) => "InferenceError",
            Self::ModelManifest(_) => "ModelManifest",
            Self::CreditTransaction(_) => "CreditTransaction",
            Self::HealthPing { .. } => "HealthPing",
            Self::HealthPong { .. } => "HealthPong",
            Self::CreditGossip(_) => "CreditGossip",
            Self::NicknameGossip(_) => "NicknameGossip",
            Self::PoolMessage(_) => "PoolMessage",
            Self::StreamingToken(_) => "StreamingToken",
            Self::ShardDownloadProgress(_) => "ShardDownloadProgress",
            Self::HfSourceGossip(_) => "HfSourceGossip",
            Self::EphemeralKeyExchange(_) => "EphemeralKeyExchange",
            Self::PeerExchangeRequest => "PeerExchangeRequest",
            Self::PeerExchangeResponse(_) => "PeerExchangeResponse",
            Self::VisionEncodeRequest(_) => "VisionEncodeRequest",
            Self::VisionEncodeResponse(_) => "VisionEncodeResponse",
            Self::RemoteGenerateRequest(_) => "RemoteGenerateRequest",
            Self::TpAllReduceRequest(_) => "TpAllReduceRequest",
            Self::TpAllReduceResponse(_) => "TpAllReduceResponse",
            Self::TpRingChunk(_) => "TpRingChunk",
            Self::RegionShardSummary(_) => "RegionShardSummary",
            Self::ModelDemandGossip(_) => "ModelDemandGossip",
            Self::PrefixCacheAnnounce(_) => "PrefixCacheAnnounce",
            Self::CancelInference(_) => "CancelInference",
            Self::WishlistAnnouncement(_) => "WishlistAnnouncement",
            Self::PoolModelAvailability(_) => "PoolModelAvailability",
            Self::RelayedEnvelope(_) => "RelayedEnvelope",
            Self::ResendTokens(_) => "ResendTokens",
            Self::SessionKeyConfirm(_) => "SessionKeyConfirm",
            Self::ManifestDigest(_) => "ManifestDigest",
            Self::ManifestPull(_) => "ManifestPull",
            Self::PromptAdmissionAsk(_) => "PromptAdmissionAsk",
            Self::PromptAdmissionAnswer(_) => "PromptAdmissionAnswer",
            Self::RequesterGuesses(_) => "RequesterGuesses",
            Self::HopTimings(_) => "HopTimings",
            Self::PromptProgress(_) => "PromptProgress",
            Self::DeviceSettingsAsk(_) => "DeviceSettingsAsk",
            Self::DeviceSettingsAnswer(_) => "DeviceSettingsAnswer",
            Self::KeepReply(_) => "KeepReply",
            Self::ReplyKept(_) => "ReplyKept",
        }
    }
}

/// NETWORKING_PLAN Phase 1 — application-level inference relay envelope.
///
/// Routed through a mutually-reachable relay peer (usually the anchor) when a
/// direct connection between two NAT'd nodes cannot be formed. The relay is a
/// DUMB PIPE: it forwards based on the cleartext `relay_to` header, but the
/// `sealed` inner `SwarmMessage` is ephemeral-sealed end-to-end for
/// `relay_to`'s X25519 key (derived from its NodeId), so a middle relay never
/// sees the prompt or the streamed tokens — preserving the Layer-1 encryption
/// invariant that only the request's true endpoints read cleartext.
///
/// The seal AAD binds `origin || relay_to || request_id`, so a relay cannot
/// re-address, replay, or cross-wire an envelope without failing Poly1305.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RelayedEnvelope {
    /// Final recipient. The relay forwards to this node; only this node holds
    /// the X25519 secret that opens `sealed`.
    pub relay_to: NodeId,
    /// Original author of the inner message. The recipient derives the
    /// decryption key from it and learns a reverse route ("reach `origin` via
    /// the peer this arrived from"). A relay MUST refuse to forward unless the
    /// transport-authenticated sender equals `origin` — this bounds relaying
    /// to a single hop and blocks loops / traffic amplification.
    pub origin: NodeId,
    /// Correlation id (the inner message's request_id where one exists), bound
    /// into the seal AAD. Lets the relay rate-limit and endpoints correlate.
    pub request_id: uuid::Uuid,
    /// Ephemeral X25519 public key for the per-message ECDH (`ephemeral_seal`).
    pub ephemeral_pub: [u8; 32],
    /// ChaCha20-Poly1305-sealed inner `SwarmMessage` (serde_json bytes).
    pub sealed: Vec<u8>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CancelInference {
    pub request_id: uuid::Uuid,
}

/// A split's reply is over: keep this request's conversation, then release it
/// as [`CancelInference`] does (#433 (3)). Sent by the request's coordinator
/// in place of that cancel, only to a segment advertising
/// `features::KEEPS_REPLY`, and acted on only from the computer that owns the
/// request, as a cancel is (#512).
///
/// The keys name the conversation's whole blocks — its prompt and its reply
/// but the reply's last token, whose row no forward wrote — in the chain a
/// prompt pass carries (`PromptCacheHint::keys`), so the next turn's prompt
/// pass resumes from them where its text is the same. A segment stores only
/// what it KNOWS is the conversation: never past where its last forward began
/// (a check's rows past it may be guesses, a tree's rows are in tree order),
/// nor past the first row it skipped of a flowing tree. Prior art: SGLang's
/// `cache_finished_req` stores `(origin_input_ids + output_ids)[:kv_committed_len]`
/// (PR #16521, which fixed a regression that kept only the prompt); the
/// committed length is the part taken.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct KeepReply {
    pub request_id: uuid::Uuid,
    pub block_tokens: u32,
    /// At most [`KeepReply::MOST_KEYS`]; a longer list is refused whole and
    /// the request released as by a cancel.
    pub keys: Vec<[u8; 32]>,
}

impl KeepReply {
    /// The most keys a keep carries: 131,072 positions at 64 a block. A key is
    /// ~130 bytes of JSON, and a relayed message is sealed and re-encoded as a
    /// JSON byte array (~3.5x), so this stays near 1 MB under the 4 MB control
    /// frame where `PromptCacheHint::MAX_KEYS` (a binary trailer) would not. A
    /// longer conversation keeps its prompt only — a keep never replaces a
    /// longer stored chain with a shorter one.
    pub const MOST_KEYS: usize = 2048;
}

/// A segment's answer to [`KeepReply`]: how many of its keys' blocks it holds
/// for `layer_range` — what its coordinator may resume from there next turn.
/// The segment's word about itself: believed only of the coordinator's own
/// plan's segment of that range on the sending computer, and only for a keep
/// that coordinator sent; a lie costs its own next turn a read from position 0.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReplyKept {
    pub request_id: uuid::Uuid,
    pub layer_range: (u32, u32),
    pub blocks: u32,
}

/// How long one hop of a chained split held a request's forwards, said by the
/// hop itself to the request's coordinator once the reply is over (#427). The
/// coordinator times a chain only end to end — a middle hop hands its output
/// to the next, and the tail answers a coordinator that did not send it the
/// forward — so each hop's part is otherwise unknown there. Held: from the
/// forward's arrival at this hop to its hand-off onward (or the tail's answer),
/// one-position decode steps only. Sent in answer to the coordinator's
/// `CancelInference`, over the hop's own session, only to a coordinator
/// advertising `features::HOP_TIMINGS`. The hop's word about itself: the
/// coordinator believes it only from a hop of that request's own plan, and
/// only to price the hop SLOWER than its stated speed. As OpenTelemetry's
/// services export their own spans straight to the collector, never through
/// the next service — a report handed along the chain could be rewritten by
/// a later hop.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct HopTimings {
    pub request_id: uuid::Uuid,
    /// Layers this hop ran each step.
    pub layers: u32,
    /// One-position decode steps it held.
    pub steps: u32,
    /// Their median held time, in microseconds rounded to the millisecond.
    pub median_held_us: u32,
}

/// How far a peer serving a whole-model hand-off has read the request's
/// prompt (#430), while no token has come yet: `processed` of `total` parts
/// of what it has to READ — a share (1,000 parts), never a position. The
/// positions its prompt cache already held are not counted: other people's
/// requests fill that cache, and a position would tell the requester how
/// much of its prompt's opening someone else had sent. A requester waits for a first token as long as these keep ADVANCING — an
/// inactivity wait, where a fixed one set a minimum prompt speed nobody chose
/// (`architecture.md` § Timeouts) — up to a ceiling. The peer's word: it only
/// ever lengthens a wait, never prices anything. Prior art: llama.cpp's server
/// streams `prompt_progress {total, cache, processed, time_ms}` while it reads
/// a prompt when asked (`return_progress`), and pings a silent stream every
/// 30 s, so a client tells a slow read from a dead server.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PromptProgress {
    pub request_id: uuid::Uuid,
    /// Parts of the peer's own read done.
    pub processed: u32,
    /// Parts in all (the same in every report of one read).
    pub total: u32,
}

/// What a chain hop held a forward for (#427), handed from the forward's
/// dispatch to the network manager, which stamped its arrival: the peer that
/// sent it and the step it answers — the key that arrival is kept under
/// (`ServedSince`) — whether it was ONE decode step, and the layers it ran.
/// Local only, never on the wire.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeldAsHop {
    pub request_id: uuid::Uuid,
    /// The request's coordinator (`LayerForward::requester_node_id`).
    pub coordinator: NodeId,
    /// Who handed this hop the forward (`LayerForward::sender_peer_bytes`).
    pub predecessor_peer_bytes: Vec<u8>,
    pub step: ResultStep,
    pub decode_step: bool,
    pub layers: u32,
}

/// Ask the node serving a remote-generate reply to send some of its content
/// tokens again. Sent by the coordinator when the reply's token sequence has a
/// hole — tokens numbered past `from_token_id` have arrived and the ones from
/// `from_token_id` up to (not including) `to_token_id` have not.
///
/// Gated on `features::RESEND_TOKENS`: a serving node that advertises it keeps
/// the reply's tokens for a while after sending them (see the daemon's retained
/// replies), so filling a hole costs one round trip instead of the reply's
/// tail. The serving node re-sends the terminal token too when the reply has
/// finished, since that is the frame the requester is waiting on.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResendTokens {
    pub request_id: uuid::Uuid,
    /// First content token wanted (inclusive), as numbered by the sender.
    pub from_token_id: u32,
    /// One past the last content token wanted. Bounded by the serving node.
    pub to_token_id: u32,
}

/// The most guesses one [`RequesterGuesses`] may carry; a head drops a larger
/// window unread.
pub const MAX_REQUESTER_GUESSES: usize = 64;

/// A requester's guesses at how a reply its split's head leads goes on (#318):
/// `tokens` follow the reply's first `after` tokens. The head never waits for
/// one; each pass it checks those of the newest window that go past its reply
/// ([`Self::guesses_after`]). A guess is kept only where the target's own
/// sample equals it, so a late or wrong window costs rows, never a token.
/// Gated on `features::REQUESTER_GUESSES` at the sender.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RequesterGuesses {
    /// The hand-off's id on the wire (`RemoteGenerateRequest::request_id`).
    pub request_id: uuid::Uuid,
    /// How many reply tokens the guesses follow.
    pub after: u32,
    pub tokens: Vec<u32>,
}

impl RequesterGuesses {
    /// The guesses that go on from `reply` — the reply as the head has it — at
    /// most `max` of them: none where the window's overlap with `reply`
    /// disagrees with it (the target wrote something else), where the reply has
    /// gone past the window, or where the window claims more of the reply than
    /// there is.
    pub fn guesses_after(&self, reply: &[u32], max: usize) -> &[u32] {
        let after = self.after as usize;
        let Some(overlap) = reply.len().checked_sub(after) else {
            return &[];
        };
        if overlap >= self.tokens.len() || self.tokens[..overlap] != reply[after..] {
            return &[];
        }
        let rest = &self.tokens[overlap..];
        &rest[..rest.len().min(max)]
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardAnnounce {
    pub node_id: NodeId,
    pub shards: Vec<ShardId>,
    pub timestamp: chrono::DateTime<chrono::Utc>,
    /// Models for which `shards` is the sender's COMPLETE set.
    ///
    /// A receiver drops any holder record it has for this node under these
    /// models that is absent from `shards`. Models not listed here are only
    /// added to, never retracted.
    ///
    /// This field exists because the same message is sent with three different
    /// scopes — the whole local shard set (periodic re-announce), one model's
    /// remaining shards (shard deletion), and a single newly-acquired shard —
    /// and a receiver cannot tell them apart. Without it the handler had to
    /// assume the additive case, so nothing could ever retract: a peer that
    /// deleted shards kept its claim on them, and `delete_model`'s
    /// `shards: vec![]` "we no longer host anything" broadcast decoded to a
    /// loop over zero elements and did nothing at all.
    ///
    /// `#[serde(default)]` keeps this compatible with older nodes: their
    /// announcements arrive with an empty list and stay purely additive, which
    /// is exactly the pre-existing behaviour.
    #[serde(default)]
    pub complete_for_models: Vec<ModelId>,
    /// Build tag for each entry of `shards`, positionally parallel to it.
    ///
    /// A model id is derived from a display name (`slugify_model_name`), so
    /// every independent GGUF build of one model collapses into one identity —
    /// three Q4_K_M builds of Qwen2.5-Coder-7B were live on the swarm at once,
    /// within 800 bytes of each other, sharing not one shard hash. Holder
    /// records keyed on `ShardId` alone therefore pool nodes holding DIFFERENT
    /// FILES, and the scheduler routes to either: correctness is safe (every
    /// shard is hash-verified before load) but the fetch is a guaranteed
    /// wasted transfer.
    ///
    /// This is the sender's own content hash for that shard, truncated by
    /// `build_tag_from_hash` — see there for why a *per-shard* hash and not
    /// the manifest hash.
    ///
    /// `#[serde(default)]` keeps this compatible with older nodes: their
    /// announcements arrive with an empty vector, which reads as
    /// `BUILD_TAG_UNKNOWN` for every shard and is exactly the pre-existing
    /// behaviour. A length that does not match `shards` is treated the same
    /// way, wholesale — a positional field that has desynced says nothing
    /// trustworthy about any position, so guessing per-index is worse than
    /// admitting ignorance.
    #[serde(default)]
    pub shard_builds: Vec<u64>,
    /// Models whose parts in `shards` the sender has CHECKED against the
    /// model's origin this run — every part it holds compared with the upload
    /// on HuggingFace, its header and manifest the upload's. A part of a model
    /// not listed is announced as the bytes it is, unchecked.
    ///
    /// What a node that cannot reach HuggingFace itself (offline mode, no
    /// route) settles its own parts by: a part whose bytes differ from what
    /// several CHECKED holders agree on is the odd one out, and is fetched again
    /// from them. A tag alone cannot say that — a node that never checked
    /// announces its bytes too, wrong or not.
    ///
    /// `#[serde(default)]`: an older node's announcement arrives with none, and
    /// its parts count as unchecked — which is what they are.
    #[serde(default)]
    pub origin_checked_models: Vec<ModelId>,
}

/// The most parts one `ShardAnnounce` may list — and the most models its
/// `origin_checked_models` or `complete_for_models` may name — before a
/// receiver drops the WHOLE message unread (`daemon::dispatch`, a memory bound
/// every released node enforces; `complete_for_models` since 2026-11-04 — every
/// sender lists there only models it lists parts of, so no released sender's
/// message passes it).
///
/// A wire contract, not a tuning knob: a sender never puts more than this in
/// one message, and a node holding more parts sends its list in pieces
/// (`ShardAnnounce::into_pieces`). Raising it would make a new sender's lists
/// unreadable to every older node again — which is how the swarm lost sight of
/// its largest holder on 2026-11-02: 565 parts, dropped by every peer from the
/// moment it passed 512, so its 43 models read as held by nobody.
pub const MAX_SHARDS_PER_ANNOUNCE: usize = 512;

impl ShardAnnounce {
    /// Does a receiver take this as one message (`MAX_SHARDS_PER_ANNOUNCE`)?
    pub fn fits_one_message(&self) -> bool {
        self.lists_fit(MAX_SHARDS_PER_ANNOUNCE)
    }

    /// Is every list this message carries within `most`?
    fn lists_fit(&self, most: usize) -> bool {
        self.shards.len() <= most
            && self.origin_checked_models.len() <= most
            && self.complete_for_models.len() <= most
    }

    /// This announcement as messages a receiver takes: itself when it fits
    /// one, else pieces of at most `MAX_SHARDS_PER_ANNOUNCE` parts.
    ///
    /// **Every model's parts travel in ONE piece, with that model's flags.** A
    /// receiver reads `complete_for_models` per MESSAGE — it drops this node's
    /// holder records for a listed model that are missing from that message —
    /// so a model whose parts were split across two pieces would have its first
    /// half retracted by the second. Each piece therefore carries whole models:
    /// their parts, their build tags (still positionally parallel), their
    /// `complete_for_models` entry and their `origin_checked_models` entry. A
    /// model listed complete with no part here (a retraction of every part)
    /// goes in the first piece with room for it, and in pieces of its own once
    /// none has; a model checked but with no part listed tells a receiver
    /// nothing (it reads the flag per part) and is left out. Older
    /// receivers need nothing new: each piece is an announcement they already
    /// read correctly. IPFS Bitswap sends a large want-list the same way —
    /// several messages, each saying for itself whether it is the full list.
    ///
    /// A model with more parts than a piece holds (none has: a part number is
    /// under 256) still goes out, across pieces, but outside
    /// `complete_for_models` — added to, never retracted — rather than
    /// retracting its own parts.
    pub fn into_pieces(self) -> Vec<ShardAnnounce> {
        self.into_pieces_of(MAX_SHARDS_PER_ANNOUNCE)
    }

    fn into_pieces_of(self, most: usize) -> Vec<ShardAnnounce> {
        let most = most.max(1);
        if self.lists_fit(most) {
            return vec![self];
        }
        let ShardAnnounce {
            node_id,
            shards,
            timestamp,
            complete_for_models,
            shard_builds,
            origin_checked_models,
        } = self;
        // A tag vector that is not parallel says nothing per position (the
        // receiver discards it wholesale), so no piece carries one.
        let builds: Option<Vec<u64>> = (shard_builds.len() == shards.len()).then_some(shard_builds);
        // Each model's parts with their tags, models in the order they first appear.
        type PartsAndTags = Vec<(ShardId, Option<u64>)>;
        let mut groups: Vec<(ModelId, PartsAndTags)> = Vec::new();
        let mut group_of: std::collections::HashMap<ModelId, usize> =
            std::collections::HashMap::new();
        for (i, shard) in shards.into_iter().enumerate() {
            let tag = builds.as_ref().map(|b| b[i]);
            let g = *group_of.entry(shard.model_id.clone()).or_insert_with(|| {
                groups.push((shard.model_id.clone(), Vec::new()));
                groups.len() - 1
            });
            groups[g].1.push((shard, tag));
        }
        let complete: std::collections::HashSet<&ModelId> = complete_for_models.iter().collect();
        let checked: std::collections::HashSet<&ModelId> = origin_checked_models.iter().collect();
        let empty = || ShardAnnounce {
            node_id: node_id.clone(),
            shards: Vec::new(),
            timestamp,
            complete_for_models: Vec::new(),
            shard_builds: Vec::new(),
            origin_checked_models: Vec::new(),
        };
        let mut pieces: Vec<ShardAnnounce> = Vec::new();
        let mut piece = empty();
        for (model, parts) in &groups {
            let whole = parts.len() <= most;
            for chunk in parts.chunks(most) {
                if !piece.shards.is_empty() && piece.shards.len() + chunk.len() > most {
                    pieces.push(std::mem::replace(&mut piece, empty()));
                }
                for (shard, tag) in chunk {
                    piece.shards.push(shard.clone());
                    if let Some(tag) = tag {
                        piece.shard_builds.push(*tag);
                    }
                }
                if whole && complete.contains(model) {
                    piece.complete_for_models.push(model.clone());
                }
                if checked.contains(model) {
                    piece.origin_checked_models.push(model.clone());
                }
            }
        }
        pieces.push(piece);
        // A model listed complete with no part here says "none of its parts":
        // any piece may carry it, so each goes in the first piece with room,
        // and in pieces of their own past that — never more than `most`.
        let listed: std::collections::HashSet<&ModelId> = groups.iter().map(|(m, _)| m).collect();
        let mut with_room = 0;
        for model in complete_for_models.iter().filter(|m| !listed.contains(m)) {
            while with_room < pieces.len() && pieces[with_room].complete_for_models.len() >= most {
                with_room += 1;
            }
            if with_room == pieces.len() {
                pieces.push(empty());
            }
            pieces[with_room].complete_for_models.push(model.clone());
        }
        pieces
    }
}

/// "I could not say which build this is." Never compare equal to anything,
/// including itself — an unknown tag must never *exclude* a holder, the same
/// contract `max_hostable_layers` keeps for unknown capacity.
pub const BUILD_TAG_UNKNOWN: u64 = 0;

/// The build identity of one shard, as carried on the wire.
///
/// **Per-shard content hash, deliberately not the manifest hash.** A manifest
/// hash is recomputed locally whenever `merge_known_shard_hashes` recovers a
/// hash the sender did not have, so two nodes holding the SAME build can carry
/// different manifest hashes depending on what each has learned — which would
/// make it a source of false mismatches. A shard's content hash is a property
/// of the bytes and nothing else, so two holders of one build always agree.
///
/// The first 8 bytes of BLAKE3 are ample: this separates concurrent builds of
/// one model, it is not a security boundary (the full hash is still verified
/// on load), and a collision costs one wasted transfer — exactly what happens
/// today for every such holder.
///
/// An all-zero hash means "not known" in a manifest (`build_shard_infos_from_
/// layouts` writes zeros for shards its author does not hold), and maps to
/// `BUILD_TAG_UNKNOWN` here rather than to a real tag of zero.
pub fn build_tag_from_hash(hash: &[u8; 32]) -> u64 {
    if hash.iter().all(|b| *b == 0) {
        return BUILD_TAG_UNKNOWN;
    }
    let tag = u64::from_le_bytes([
        hash[0], hash[1], hash[2], hash[3], hash[4], hash[5], hash[6], hash[7],
    ]);
    // Vanishingly unlikely, but a real hash must never render as "unknown".
    if tag == BUILD_TAG_UNKNOWN {
        1
    } else {
        tag
    }
}

/// Do a known-expected and a claimed build tag positively DISAGREE?
///
/// Unknown on either side is not a disagreement. This is the single place that
/// decides, so a caller cannot accidentally read "unknown" as "wrong".
pub fn build_tags_conflict(expected: u64, claimed: u64) -> bool {
    expected != BUILD_TAG_UNKNOWN && claimed != BUILD_TAG_UNKNOWN && expected != claimed
}

/// State of a shard download.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DownloadState {
    Queued,
    Downloading,
    Verifying,
    Complete,
    Failed,
}

impl fmt::Display for DownloadState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Queued => write!(f, "queued"),
            Self::Downloading => write!(f, "downloading"),
            Self::Verifying => write!(f, "verifying"),
            Self::Complete => write!(f, "complete"),
            Self::Failed => write!(f, "failed"),
        }
    }
}

/// Shard download progress broadcast — lets other nodes see downloads in real time.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardDownloadProgress {
    pub node_id: NodeId,
    pub shard_id: ShardId,
    /// 0-100 percentage
    pub progress_pct: u32,
    pub state: DownloadState,
}

/// HuggingFace source gossip — tells peers where to download a model's shards from HF CDN.
/// Without this, only the node that originally downloaded from HF knows the repo_id/filename.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HfSourceGossip {
    pub model_id: ModelId,
    pub repo_id: String,
    pub filename: String,
    pub publisher: NodeId,
}

/// Which version of each model's manifest the sender holds — sent point to
/// point to a peer advertising `features::MANIFEST_DIGESTS`, in place of the
/// manifests themselves (FUTURE_WORK #91 (2)).
///
/// A manifest is ~35 KB and changes rarely; a version is its `manifest_hash`,
/// ~200 bytes as JSON. The receiver pulls ([`ManifestPull`]) only a version
/// it has not seen, so a peer that reconnects holding every version pulls
/// nothing. Bitcoin's `inv`/`getdata` and Plumtree's lazy push make the same
/// trade: announce what you have, send it only to whoever asks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestDigest {
    pub versions: Vec<ManifestVersion>,
}

/// One model's manifest, as the sender of a [`ManifestDigest`] holds it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestVersion {
    pub model_id: ModelId,
    pub manifest_hash: crate::ids::Blake3Hash,
    /// The context the sender's copy declares (`ModelManifest::context_length`),
    /// which lies OUTSIDE the hash — so one version can be held with it,
    /// without it, or with another figure, and a holder whose copy differs
    /// pulls the version again from a peer whose copy declares it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u32>,
}

/// Send me your manifest of each of these models — the answer to a
/// [`ManifestDigest`] naming versions the asker lacks. Answered with ordinary
/// point-to-point `ModelManifest` messages (and the model's upload claim), so
/// what arrives is checked by the same ingestion as any other manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestPull {
    pub models: Vec<ModelId>,
}

/// Will your conversation memory hold this prompt over these layers? Sent by a
/// split's coordinator to each peer whose segment runs after other work, before
/// the prompt pass starts (FUTURE_WORK #252 (b)) — the question #263 asks this
/// node's own worker (`ModelProcessPool::admit_prompt`), so a peer that has no
/// room says so before anyone reads the prompt, not after.
///
/// The question is only WEIGHED: the asked peer holds no room and records
/// nothing for it (vLLM's `can_allocate`, never `allocate`); the request's
/// forwards are admitted as they arrive, as before.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptAdmissionAsk {
    pub request_id: uuid::Uuid,
    /// Fresh for every question, echoed in the answer and what the answer is
    /// matched by: a re-plan keeps its request id, so a late answer to an
    /// earlier attempt's question must not settle the next one's.
    pub ask_id: uuid::Uuid,
    pub model_id: ModelId,
    /// Every range the plan gives the asked peer, each `start < end`.
    pub layer_ranges: Vec<(u32, u32)>,
    /// The prompt's length in positions.
    pub prompt_tokens: u32,
    /// The asker leads the reply itself, so what guesses beside the model's
    /// first layers is not read with them there (FUTURE_WORK #782). Not said —
    /// the asked computer will lead, or the asker is a version before this —
    /// it is.
    #[serde(default)]
    pub asker_leads: bool,
}

/// A peer's answer to a [`PromptAdmissionAsk`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptAdmissionAnswer {
    pub request_id: uuid::Uuid,
    /// The [`PromptAdmissionAsk::ask_id`] this answers.
    pub ask_id: uuid::Uuid,
    pub verdict: PromptAdmissionVerdict,
}

/// A pool owner asking one of its linked computers for its settings, or to
/// change some of them (FUTURE_WORK #565), so a person with several computers
/// manages them all from one dashboard.
///
/// The asked computer acts only on an ask that came straight from its pool's
/// owner — the computer whose id IS the pool's id, proven by the connection
/// itself (a node id is the key the connection was authenticated with) — and
/// changes only a fixed list of settings (`pool::device_settings`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceSettingsAsk {
    /// Fresh for every ask, echoed in the answer and what the answer is
    /// matched by.
    pub ask_id: uuid::Uuid,
    /// Rises with every ask this owner sends (its clock in milliseconds, kept
    /// rising across restarts). A change is applied only when this is later
    /// than the last change applied from the same owner, so a change that
    /// arrives after a newer one never undoes it.
    pub issued_at_ms: u64,
    /// The settings to change, as a JSON object of the same keys and values
    /// `PUT /api/admin/config` takes — `None` only reads them.
    pub change: Option<String>,
}

/// A linked computer's answer to a [`DeviceSettingsAsk`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceSettingsAnswer {
    /// The [`DeviceSettingsAsk::ask_id`] this answers.
    pub ask_id: uuid::Uuid,
    pub outcome: DeviceSettingsOutcome,
}

/// What a linked computer said to a [`DeviceSettingsAsk`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeviceSettingsOutcome {
    /// Its settings now — after the change, when one was asked — as a JSON
    /// object of the keys `GET /api/admin/config` reports for them.
    Settings(String),
    /// It did not act on the ask; the reason in its words.
    Refused(String),
}

/// What a peer said to a [`PromptAdmissionAsk`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PromptAdmissionVerdict {
    /// Go ahead: it fits, or nothing here could weigh it (no worker runs the
    /// model yet, the worker was busy, the asker has asked a lot lately) — the
    /// segments admit it as they arrive.
    Proceed,
    /// Its memory does not hold the prompt over those ranges:
    /// `layers_that_fit` of them it does, which the coordinator's re-plan
    /// holds this peer to; `message` is the refusal in the peer's words.
    Refused {
        message: String,
        layers_that_fit: u32,
        /// What `layers_that_fit` counts. Absent from a node that predates it
        /// (v0.3.255 and older), which reads it as [`LayersCounted::Unsaid`];
        /// an older coordinator ignores it.
        #[serde(default)]
        counted: LayersCounted,
    },
}

/// What a refusal's `layers_that_fit` counts — two limits in two units, and a
/// coordinator that cannot tell them apart holds a peer to the wrong one.
///
/// A coordinator counts a peer's memory in AVERAGE layers of the model, and
/// weighs a range as what it loads: a Llama 3.3 70B's layers run 460-519 MB,
/// its output head 822 MB. A count of layers that LOAD is a count of real
/// layers from the first one asked for, and is weighed there; a count of
/// layers whose CACHES fit is a count of layers wherever they are, every one
/// costing the prompt the same. Read as one, 45 of a 70B's lightest layers
/// admitted 47 heavier ones and the peer refused again (2026-10-26).
///
/// ⚠ A new variant is not decodable by an older coordinator: the whole answer
/// would fail to decode and read as "go ahead". Gate one on a feature bit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayersCounted {
    /// Not said: the sender predates the field.
    #[default]
    Unsaid,
    /// The widest run from the first asked layer whose weights would load.
    Loading,
    /// The asked layers whose conversation caches fit beside what is loaded.
    Caches,
}

/// Regional shard summary — compact per-region model availability gossip.
/// Published periodically by each node for its region on `swarm/regions`.
/// O(regions * models) entries (~1KB each), enabling geo-aware auto-manage
/// decisions without iterating all holders.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RegionShardSummary {
    /// ISO 3166-1 alpha-2 region code (e.g. "US", "DE").
    pub region: String,
    pub model_id: ModelId,
    /// Per-shard holder count in this region: (shard_index, holder_count).
    pub shard_counts: Vec<(u32, u32)>,
    /// Total nodes in this region (as seen by the publisher).
    pub region_node_count: u32,
    pub publisher: NodeId,
    /// Milliseconds since Unix epoch.
    pub timestamp_ms: u64,
}

/// R130 — wishlist announcement. Publisher's top-K wishlist entries with a
/// coarse score signal. Receivers aggregate per-model interest across
/// publishers and apply a small boost in their own wishlist score. The
/// model_id field is the canonical identifier shared across the swarm; we
/// do NOT leak hostnames, pool composition, or per-shard interest — only
/// "we'd like this model" at the model granularity.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WishlistAnnouncement {
    pub publisher: NodeId,
    /// Highest-scoring entries from the publisher's local wishlist
    /// (bounded; see `MAX_WISHLIST_ANNOUNCE_ENTRIES` on the publishing
    /// side for the cap). Smaller cap on the wire than the local
    /// wishlist itself — gossip carries the headline, not the full list.
    pub entries: Vec<WishlistAnnouncementEntry>,
    /// Milliseconds since Unix epoch.
    pub timestamp_ms: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WishlistAnnouncementEntry {
    pub model_id: ModelId,
    /// Publisher's local wishlist score (0..100). Receivers treat this
    /// purely as a ranking signal; absolute values aren't comparable
    /// across nodes (different swarm context, different VRAM, etc.).
    pub score: u32,
}

/// R134: inter-pool model availability announcement. When a pool opts
/// in via `pool.share_model_catalog`, the owner periodically broadcasts
/// the model_ids the pool can serve. Outsiders cache this as a
/// "discovery" signal — which pools claim to serve which models — but
/// nothing about pool composition, member count, or per-shard interest
/// is exposed. A k-anonymity floor on the sender side blocks pools
/// smaller than `MIN_K_ANONYMITY_MEMBERS` from announcing, so the
/// channel cannot be used to enumerate small private pools.
///
/// Routing across pool boundaries based on this signal is explicitly
/// out of scope for the wire format — the private-mode contract that
/// "your inference stays in your pool" is preserved. Cross-pool
/// routing is a separate design decision that needs its own opt-in,
/// trust model, and UI surface.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PoolModelAvailability {
    /// Pool ID = pool owner's NodeId. Receivers verify the
    /// `owner_signature` against this key.
    pub pool_id: NodeId,
    /// Model IDs the pool can serve. Capped at
    /// `MAX_POOL_MODEL_ANNOUNCE_ENTRIES` on the wire to keep gossip
    /// bounded; senders rank by recent local-host activity.
    pub model_ids: Vec<ModelId>,
    /// Milliseconds since Unix epoch. Receivers apply the standard
    /// one-sided staleness window to defeat replay.
    pub timestamp_ms: u64,
    /// Ed25519 signature over the gossip payload (see
    /// `pool::crypto::pool_model_availability_payload`).
    pub owner_signature: Vec<u8>,
}

/// Model demand gossip — EMA-smoothed request rate per model per region.
/// Published alongside RegionShardSummary to inform replication targets.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelDemandGossip {
    pub model_id: ModelId,
    /// ISO 3166-1 alpha-2 region code.
    pub region: String,
    /// Exponentially decayed request rate (requests per 10-minute window).
    pub decayed_rate: f64,
    /// Raw request count in the latest window (before decay).
    pub window_requests: u64,
    pub publisher: NodeId,
    /// Milliseconds since Unix epoch.
    pub timestamp_ms: u64,
}

/// Ephemeral ECDH key exchange message for forward secrecy.
///
/// When a node wants to establish a forward-secret session, it sends this message
/// containing an ephemeral X25519 public key. The recipient generates its own
/// ephemeral key, derives the session key from the DH, and replies with its
/// ephemeral public key.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EphemeralKeyExchange {
    /// Unique session identifier.
    pub session_id: uuid::Uuid,
    /// The sender's node identity.
    pub node_id: NodeId,
    /// Ephemeral X25519 public key (generated fresh for this session).
    pub ephemeral_pubkey: [u8; 32],
    /// Whether this is an initiation (true) or a response (false).
    pub is_initiator: bool,
}

/// The initiator of an ephemeral exchange telling the responder that the new
/// key is installed on its side, by sealing a fixed marker under it.
///
/// An exchange has two messages and the second one can be lost. The responder
/// derives the new key before it answers, so if its answer never lands the
/// initiator keeps the old key while the responder has moved on — and from
/// then on nothing the responder seals can be opened. This message is the
/// missing third leg: the responder adopts the new key only once this opens,
/// so a lost answer costs a rotation rather than the link.
///
/// It is the same rule WireGuard follows — a responder may not send under a
/// new keypair until it has received one transport message under it, because
/// only that proves the initiator got the handshake response.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SessionKeyConfirm {
    /// The `session_id` of the exchange being confirmed. Carried for logs and
    /// bound into the seal, so a confirmation cannot be replayed onto a
    /// different exchange.
    pub session_id: uuid::Uuid,
    /// The sender's node identity, checked against the transport-authenticated
    /// sender exactly as `EphemeralKeyExchange` is.
    pub node_id: NodeId,
    /// A fixed marker sealed under the newly installed session key. Opening it
    /// is the whole proof: only a node holding that key could have produced it.
    pub sealed: Vec<u8>,
}

/// Commands sent from daemon tasks to the NetworkManager.
///
/// `Broadcast` wraps a `SwarmMessage` for GossipSub. `SendTensor` and
/// `SendTensorResult` route tensor data through the unified request_response
/// codec with binary type-tag framing (WIRE_TAG_TENSOR = 0x01).
#[derive(Clone, Debug)]
pub enum NetworkCommand {
    /// Broadcast a message via GossipSub to all subscribers.
    Broadcast(SwarmMessage),
    /// Send a tensor forward pass to a specific peer via binary type-tag codec.
    SendTensor {
        target_peer_bytes: Vec<u8>,
        forward: LayerForward,
    },
    /// Internal: post-encrypt `SendTensor` continuation. The encrypt+encode
    /// step in `handle_send_tensor` is offloaded to a `tokio::spawn` task so
    /// the NetworkManager's event loop is not blocked for ~50–200µs/forward
    /// on ChaCha20 sealing of large activations. The spawned task posts
    /// this variant back through `internal_cmd_tx` once the wire-ready
    /// payload is in hand; the handler then performs only the synchronous
    /// `send_request` + `pending_tensor_outbound` bookkeeping on the
    /// critical task. Not constructed by daemon-side callers — they keep
    /// sending the plain `SendTensor` variant.
    SendEncodedTensor {
        target_peer_bytes: Vec<u8>,
        payload: Vec<u8>,
        request_id: uuid::Uuid,
        /// The forward's step (`LayerForward::step`): a failure of this send
        /// answers it, or a streamed wait never hears of it.
        step: ResultStep,
        activation_bytes: usize,
    },
    /// Internal: the off-loop encrypt+encode of a `SendTensor` failed (no
    /// session with the peer yet, most often). Posted back like
    /// `SendEncodedTensor` so the event loop fails the forward through
    /// `fail_tensor_forward`, the one failure path that also tells a chained
    /// hop's coordinator; from the spawned task only a local waiter could be
    /// told, and a hop has none (#285). Not constructed by daemon-side callers.
    FailEncodedTensor {
        target_peer_bytes: Vec<u8>,
        request_id: uuid::Uuid,
        /// The forward's step, which the failure answers.
        step: ResultStep,
        reason: String,
    },
    /// Send a tensor result back to a specific peer as a new request.
    SendTensorResult {
        target_peer_bytes: Vec<u8>,
        result: LayerResult,
    },
    /// Local (#427): a chain hop is about to hand a forward on, or its tail to
    /// answer the coordinator for a forward another hop sent — note how long
    /// it held it. Sent on the same channel just BEFORE that send, so the
    /// network manager reads it as the send goes.
    NoteHeldAsHop(HeldAsHop),
    /// Local (#427): `by`'s `CancelInference` for `request_id` arrived. The
    /// network manager answers with this hop's `HopTimings` where `by` is the
    /// coordinator it held the request's forwards for and takes them.
    ReportHopTimings { request_id: uuid::Uuid, by: NodeId },
    /// Send a streaming token to a specific peer (originator of the request).
    SendStreamingToken {
        target_peer_bytes: Vec<u8>,
        token: StreamingToken,
    },
    /// Send a shard transfer request to a specific peer.
    SendShardRequest {
        target_peer_bytes: Vec<u8>,
        request: ShardRequest,
    },
    /// Ask again for a part a holder answered BUSY (#335), once the wait has
    /// passed. Sent only if the transfer is still the one that waited: no
    /// request of its own in flight, at the same offset, not cancelled.
    ResumeShardAfterBusy {
        target_peer_bytes: Vec<u8>,
        request: ShardRequest,
    },
    /// Send an AllReduce partial to the TP coordinator.
    SendAllReduceRequest {
        target_peer_bytes: Vec<u8>,
        request: TpAllReduceRequest,
    },
    /// Send an AllReduce response to a specific TP rank.
    SendAllReduceResponse {
        target_peer_bytes: Vec<u8>,
        response: TpAllReduceResponse,
    },
    /// Send a ring AllReduce chunk to the right neighbor in the ring.
    SendRingChunk {
        target_peer_bytes: Vec<u8>,
        chunk: TpRingChunk,
    },
    /// Send a SwarmMessage directly to a specific peer via request_response.
    ///
    /// `delivery_request_id`, when set, opts into ACK-timeout tracking: if
    /// the receiver doesn't ACK within a few seconds, the daemon closes
    /// `streaming_token_txs[delivery_request_id]` so the caller fails fast
    /// instead of waiting the full FIRST_TOKEN_TIMEOUT (120s). Used by the
    /// remote-generate fast path to detect rare libp2p rr silent-drops.
    SendDirectMessage {
        target_peer_bytes: Vec<u8>,
        message: SwarmMessage,
        delivery_request_id: Option<uuid::Uuid>,
    },
    /// Dial a multiaddr to connect to a new peer.
    DialAddress(String),
    /// Connect to a peer this node knows of but is not connected to: the next
    /// hop of a chained run handed here, which it could not hand on. Its
    /// addresses are `hints` (what the peer registry heard) plus what Kademlia
    /// and identify know; a peer already connected or being dialled is left
    /// alone.
    DialPeer {
        peer_id_bytes: Vec<u8>,
        hints: Vec<String>,
    },
    /// S5: Register as a Kademlia provider for the given shards.
    /// Called on shard acquisition (download complete, startup scan).
    StartProviding(Vec<ShardId>),
    /// S5: Stop providing the given shards via Kademlia.
    /// Called on shard deletion.
    StopProviding(Vec<ShardId>),
    /// Item 8 Phase 2: send a cross-node prefix KV fetch to `target_peer`.
    /// The daemon caller installs a `tokio::sync::oneshot::Sender<Option<Vec<u8>>>`
    /// in `SharedState` keyed by `request_id` BEFORE sending this command;
    /// NetworkManager resolves it with the payload bytes on
    /// `SwarmResponse::PrefixKvData` arrival (or `None` on failure/timeout).
    SendPrefixKvFetch {
        target_peer_bytes: Vec<u8>,
        request_id: uuid::Uuid,
        model_id: ModelId,
        block_hash: [u8; 32],
    },
    /// Item 8 Phase 2b: deliver an inbound-served PrefixKv response. The
    /// serving task extracts a snapshot from the local worker and posts
    /// this command; NetworkManager looks up the stored ResponseChannel
    /// by `ticket` and emits the reply. `payload=None` produces a miss
    /// reply; `Some(bytes)` produces a hit reply.
    DeliverPrefixKvResponse {
        ticket: uuid::Uuid,
        request_id: uuid::Uuid,
        payload: Option<Vec<u8>>,
    },
    /// Mirror of `DeliverPrefixKvResponse` for shard-transfer serving. The
    /// serving task does the disk read + bandwidth-throttle sleep off the
    /// swarm event loop and posts this command with the produced bytes.
    /// NetworkManager looks up the stored ResponseChannel by `ticket`,
    /// constructs `SwarmResponse::ShardData { data, total_size }`, emits
    /// the reply, and bumps the `shard_bytes_served` atomic for credit
    /// seeding. `held`: a reply began crossing this computer while the
    /// answer waited for its share (#642) — it goes busy, without the bytes.
    DeliverShardResponse {
        ticket: uuid::Uuid,
        data: Vec<u8>,
        total_size: u64,
        held: bool,
    },
    /// #589: ask `target_peer_bytes` (a holder of a part of `model_id`
    /// advertising `features::SERVES_MODEL_HEADER`) for the piece of its
    /// header at `offset`. The caller installs a oneshot in
    /// `state.models.pending_header_fetches` keyed by `request_id` BEFORE
    /// sending this; NetworkManager resolves it with the holder's
    /// [`HeaderAnswer`], `Declined` on a failed request.
    SendModelHeaderFetch {
        target_peer_bytes: Vec<u8>,
        request_id: uuid::Uuid,
        model_id: ModelId,
        offset: u64,
    },
    /// #589: deliver an inbound-served header piece — the serving task checks
    /// and reads the header off the event loop, then posts this; NetworkManager
    /// answers on the stored channel by `ticket`.
    DeliverModelHeaderResponse {
        ticket: uuid::Uuid,
        request_id: uuid::Uuid,
        answer: HeaderAnswer,
    },
}

/// #589: a holder's answer to a header ask.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HeaderAnswer {
    /// The piece asked for.
    Piece(HeaderPiece),
    /// Too many asks served at once, or the upload limit spoken for: ask
    /// again soon — never counted as the holder failing (a part's BUSY, #335).
    Busy,
    /// Not served here: no header held that matches the model's manifest,
    /// the model kept on this computer, a metered connection, an unknown
    /// asker — or the request failed.
    Declined,
}

/// #589: bytes `[offset, offset + bytes.len())` of a model's `header_len`-byte
/// header. The sender's word until the whole header matches the digest in the
/// asker's manifest (`ModelManifest::header`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeaderPiece {
    pub header_len: u64,
    pub offset: u64,
    pub bytes: Vec<u8>,
}

/// Events that trigger shard rebalancing.
#[derive(Clone, Debug)]
pub enum RebalanceEvent {
    PeerLeft(NodeId),
}

// ---- Shard transfer protocol ----
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardRequest {
    pub shard_id: ShardId,
    pub chunk_offset: u64,
    pub chunk_size: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardResponse {
    pub data: Vec<u8>,
    pub total_size: u64,
}

impl ShardResponse {
    /// Build the canonical empty/error response — used for refused
    /// requests, queue-full rejections, and disk read/seek/open failures
    /// (R97). Centralised so adding an error field can't drift across
    /// the 8+ rejection sites in `network::manager::{requests,shard_transfer}`.
    pub fn empty() -> Self {
        Self {
            data: Vec::new(),
            total_size: 0,
        }
    }

    /// "Ask again later — keep what you have" (#335): this holder's upload
    /// limit is spoken for, so the downloader keeps its bytes and asks again
    /// at the same offset, here after `retry_after_ms` or at another holder at
    /// once. Sent only to a peer advertising `features::SHARD_BUSY`: an older
    /// one would read the marker size as a part too large and drop the
    /// transfer.
    ///
    /// It travels in the ordinary binary part frame: `total_size` is
    /// [`Self::BUSY_TOTAL_SIZE`], which no real part can have, and the data is
    /// the wait in milliseconds, 4 bytes little-endian.
    pub fn busy(retry_after_ms: u32) -> Self {
        Self {
            data: retry_after_ms.to_le_bytes().to_vec(),
            total_size: Self::BUSY_TOTAL_SIZE,
        }
    }

    /// The `total_size` that marks a busy answer.
    pub const BUSY_TOTAL_SIZE: u64 = u64::MAX;

    /// The wait a busy answer names, or `None` for any other answer. A busy
    /// marker whose wait is not 4 bytes reads as a wait of 0 — the downloader
    /// clamps it anyway.
    pub fn busy_retry_after_ms(&self) -> Option<u32> {
        if self.total_size != Self::BUSY_TOTAL_SIZE {
            return None;
        }
        Some(
            <[u8; 4]>::try_from(self.data.as_slice())
                .map(u32::from_le_bytes)
                .unwrap_or(0),
        )
    }
}

/// One block in a `PrefixCacheAnnounce`. The hash is a chained BLAKE3
/// rollup over the token IDs of the prompt prefix that produced this KV
/// snapshot, with `token_count` total tokens covered.
///
/// Hash chain: `block_hash[0] = blake3(u32_le(tokens[0..B]))`,
/// `block_hash[i] = blake3(block_hash[i-1] || u32_le(tokens[i*B..(i+1)*B]))`.
/// Two prompts that share the first `i` blocks (under the same block size
/// `B`) have identical `block_hash[0..i]`, so longest-prefix match by hash
/// works without ever transmitting tokens.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PrefixBlockEntry {
    /// Chained BLAKE3 hash uniquely identifying this token-prefix block.
    pub block_hash: [u8; 32],
    /// Number of prompt tokens covered by the prefix this block ends at
    /// (i.e. the strict prefix length the snapshot represents).
    pub token_count: u32,
}

/// Cross-node prefix cache announcement (Item 8 Phase 1).
///
/// Each worker broadcasts the BLAKE3 hashes of cached prompt-prefix blocks
/// it currently holds for a given model. Receivers build a per-model
/// `block_hash → {peer_id}` index that lets them, in Phase 2+, fetch a
/// pre-computed KV snapshot from the announcing peer instead of re-running
/// prefill.
///
/// Announcements supersede prior announcements from the same `(node_id,
/// model_id)` pair — the receiver replaces all prior entries for that pair
/// with the new `blocks` set, so the index reflects the announcer's
/// current cache state (including evictions).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrefixCacheAnnounce {
    pub node_id: NodeId,
    pub model_id: ModelId,
    pub blocks: Vec<PrefixBlockEntry>,
    pub timestamp: chrono::DateTime<chrono::Utc>,
}

/// Event emitted when auto-manage prunes (deletes) an over-replicated shard.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PruneEvent {
    pub model_id: ModelId,
    pub model_name: String,
    pub shard_index: u32,
    pub reason: String,
    pub freed_bytes: u64,
    pub remaining_local_shards: u32,
    pub holder_count_before: usize,
    pub holder_count_after: usize,
    pub timestamp: chrono::DateTime<chrono::Utc>,
}

#[cfg(test)]
mod busy_answer_tests {
    use super::*;

    /// A busy answer names its wait, and nothing else reads as busy: not the
    /// empty refusal, not a real chunk, not a malformed marker's wait.
    #[test]
    fn only_a_busy_answer_reads_as_busy_and_it_carries_its_wait() {
        assert_eq!(
            ShardResponse::busy(1_500).busy_retry_after_ms(),
            Some(1_500)
        );
        assert_eq!(ShardResponse::busy(0).busy_retry_after_ms(), Some(0));
        assert_eq!(ShardResponse::empty().busy_retry_after_ms(), None);
        let chunk = ShardResponse {
            data: vec![7; 4],
            total_size: 8,
        };
        assert_eq!(chunk.busy_retry_after_ms(), None);
        let malformed = ShardResponse {
            data: vec![1, 2],
            total_size: ShardResponse::BUSY_TOTAL_SIZE,
        };
        assert_eq!(malformed.busy_retry_after_ms(), Some(0));
    }
}

#[cfg(test)]
mod build_tag_tests {
    use super::*;
    use crate::ids::{ModelId, NodeId, ShardId};

    /// The shape an older node sends: no `shard_builds` key at all.
    ///
    /// The protocol rule is that a new field is not done until the pair has
    /// been run in BOTH directions — the swarm is always mixed-version during
    /// a rollout, and there is no second chance once an announcement fails to
    /// decode.
    #[test]
    fn an_older_nodes_announcement_still_decodes() {
        let older = serde_json::json!({
            "node_id": NodeId([1u8; 32]),
            "shards": [ShardId { model_id: ModelId("m".into()), index: 0 }],
            "timestamp": chrono::Utc::now(),
            "complete_for_models": [],
        });
        let decoded: ShardAnnounce =
            serde_json::from_value(older).expect("an older announcement must still decode");
        assert!(
            decoded.shard_builds.is_empty(),
            "and must read as 'no build stated', which the receiver treats as unknown"
        );
        assert!(
            decoded.origin_checked_models.is_empty(),
            "and its parts as unchecked, which is what they are"
        );
    }

    /// The other direction: a NEWER node's announcement reaching an older one.
    /// `ShardAnnounce` carries no `deny_unknown_fields`, so the extra key is
    /// ignored — reproduced here against a struct with the pre-change shape,
    /// because "serde ignores unknown fields" is the kind of assumption that
    /// is cheap to check and expensive to be wrong about.
    #[test]
    fn a_newer_announcement_decodes_on_a_node_that_predates_the_field() {
        #[derive(serde::Deserialize)]
        #[allow(dead_code)]
        struct OldShardAnnounce {
            node_id: NodeId,
            shards: Vec<ShardId>,
            timestamp: chrono::DateTime<chrono::Utc>,
            #[serde(default)]
            complete_for_models: Vec<ModelId>,
        }

        let newer = ShardAnnounce {
            node_id: NodeId([1u8; 32]),
            shards: vec![ShardId {
                model_id: ModelId("m".into()),
                index: 0,
            }],
            timestamp: chrono::Utc::now(),
            complete_for_models: vec![],
            shard_builds: vec![build_tag_from_hash(&[7u8; 32])],
            origin_checked_models: vec![ModelId("m".into())],
        };
        let wire = serde_json::to_string(&newer).expect("serialize");
        let old: OldShardAnnounce =
            serde_json::from_str(&wire).expect("an older node must not choke on the new field");
        assert_eq!(old.shards.len(), 1);
    }

    /// Two builds of one model must be distinguishable, and one build must
    /// look the same from every holder of it.
    #[test]
    fn a_tag_identifies_the_bytes_and_nothing_else() {
        let a = build_tag_from_hash(&[7u8; 32]);
        let b = build_tag_from_hash(&[8u8; 32]);
        assert_ne!(a, b);
        assert_eq!(a, build_tag_from_hash(&[7u8; 32]));
        assert_ne!(a, BUILD_TAG_UNKNOWN);
        assert_eq!(build_tag_from_hash(&[0u8; 32]), BUILD_TAG_UNKNOWN);
    }
}

#[cfg(test)]
mod manifest_digest_tests {
    use super::*;
    use crate::ids::ModelId;

    /// Both announce-then-pull messages survive the wire as `SwarmMessage`s,
    /// and a version that names no declared context reads as declaring none.
    #[test]
    fn a_digest_and_a_pull_round_trip_and_a_bare_version_decodes() {
        let digest = SwarmMessage::ManifestDigest(ManifestDigest {
            versions: vec![ManifestVersion {
                model_id: ModelId("m".into()),
                manifest_hash: [7u8; 32],
                context_length: Some(4096),
            }],
        });
        let pull = SwarmMessage::ManifestPull(ManifestPull {
            models: vec![ModelId("m".into())],
        });
        for message in [digest, pull] {
            let wire = serde_json::to_string(&message).expect("serialize");
            let back: SwarmMessage = serde_json::from_str(&wire).expect("deserialize");
            assert_eq!(
                serde_json::to_string(&back).expect("serialize"),
                wire,
                "{} must survive the wire unchanged",
                back.kind_name()
            );
        }
        let bare: ManifestVersion = serde_json::from_value(serde_json::json!({
            "model_id": "m",
            "manifest_hash": vec![7u8; 32],
        }))
        .expect("a version without a context must decode");
        assert_eq!(bare.context_length, None);
    }
}

#[cfg(test)]
mod requester_guesses_tests {
    use super::RequesterGuesses;

    fn window(after: u32, tokens: &[u32]) -> RequesterGuesses {
        RequesterGuesses {
            request_id: uuid::Uuid::nil(),
            after,
            tokens: tokens.to_vec(),
        }
    }

    /// A window drafted after the reply's first two tokens, while the head
    /// has written one more: the guesses past it are the ones to check, as
    /// many as the pass takes.
    #[test]
    fn a_window_is_checked_from_where_the_reply_has_reached() {
        let w = window(2, &[30, 40, 50, 60]);
        assert_eq!(w.guesses_after(&[10, 20], 8), &[30, 40, 50, 60]);
        assert_eq!(w.guesses_after(&[10, 20, 30], 8), &[40, 50, 60]);
        assert_eq!(w.guesses_after(&[10, 20, 30], 2), &[40, 50]);
    }

    /// Where the target wrote something else, or has written past the window,
    /// nothing of it is checked — and a window claiming more of the reply than
    /// the head has (a forged or confused one) gives nothing either.
    #[test]
    fn a_window_the_reply_has_left_behind_gives_nothing() {
        let w = window(2, &[30, 40, 50]);
        assert!(
            w.guesses_after(&[10, 20, 31], 8).is_empty(),
            "the target disagreed"
        );
        assert!(
            w.guesses_after(&[10, 20, 30, 40, 50], 8).is_empty(),
            "all used"
        );
        assert!(
            w.guesses_after(&[10, 20, 30, 40, 50, 60], 8).is_empty(),
            "passed"
        );
        assert!(
            window(5, &[1, 2]).guesses_after(&[10, 20], 8).is_empty(),
            "ahead of the reply"
        );
    }
}

#[cfg(test)]
mod prompt_admission_tests {
    use super::*;

    /// A refusal from a node that predates `counted` still decodes, as
    /// "not said"; a newer refusal decodes on a coordinator that predates it
    /// — reproduced against an enum of the old shape — and keeps its count.
    #[test]
    fn a_refusals_count_kind_crosses_between_old_and_new_nodes() {
        let older = serde_json::json!({
            "Refused": { "message": "no room", "layers_that_fit": 45 }
        });
        let decoded: PromptAdmissionVerdict =
            serde_json::from_value(older).expect("an older refusal must still decode");
        assert_eq!(
            decoded,
            PromptAdmissionVerdict::Refused {
                message: "no room".into(),
                layers_that_fit: 45,
                counted: LayersCounted::Unsaid,
            }
        );

        #[derive(serde::Deserialize, Debug, PartialEq)]
        enum OldVerdict {
            Proceed,
            Refused {
                message: String,
                layers_that_fit: u32,
            },
        }
        for counted in [LayersCounted::Loading, LayersCounted::Caches] {
            let newer = PromptAdmissionVerdict::Refused {
                message: "no room".into(),
                layers_that_fit: 45,
                counted,
            };
            let wire = serde_json::to_string(&newer).expect("serialize");
            let old: OldVerdict =
                serde_json::from_str(&wire).expect("an older node must not choke on the new field");
            assert_eq!(
                old,
                OldVerdict::Refused {
                    message: "no room".into(),
                    layers_that_fit: 45,
                }
            );
            let back: PromptAdmissionVerdict = serde_json::from_str(&wire).expect("round trip");
            assert_eq!(back, newer);
        }
        let _ = OldVerdict::Proceed;
    }
}

#[cfg(test)]
mod shard_announce_pieces_tests {
    use super::{ShardAnnounce, MAX_SHARDS_PER_ANNOUNCE};
    use crate::ids::{ModelId, NodeId, ShardId};
    use std::collections::{HashMap, HashSet};

    fn id(m: usize) -> ModelId {
        ModelId(format!("model-{m}"))
    }

    /// The shape that went unseen on 2026-11-02: one holder, 565 parts over
    /// 43 models of 1 to 79 parts, every model listed complete, every other
    /// one checked, a build tag per part.
    fn big_holder() -> ShardAnnounce {
        let sizes: Vec<usize> = (0..43).map(|m| [1, 2, 4, 9, 16, 22, 79][m % 7]).collect();
        let mut shards = Vec::new();
        for (m, &n) in sizes.iter().enumerate() {
            for index in 0..n as u32 {
                shards.push(ShardId {
                    model_id: id(m),
                    index,
                });
            }
        }
        assert!(
            shards.len() > MAX_SHARDS_PER_ANNOUNCE,
            "{} parts",
            shards.len()
        );
        let shard_builds = (0..shards.len() as u64).map(|i| 1000 + i).collect();
        ShardAnnounce {
            node_id: NodeId([7; 32]),
            complete_for_models: (0..43).map(id).collect(),
            origin_checked_models: (0..43).step_by(2).map(id).collect(),
            shards,
            timestamp: chrono::Utc::now(),
            shard_builds,
        }
    }

    fn tag_of(a: &ShardAnnounce) -> HashMap<ShardId, u64> {
        a.shards
            .iter()
            .cloned()
            .zip(a.shard_builds.iter().copied())
            .collect()
    }

    #[test]
    fn a_list_that_fits_is_sent_as_it_is() {
        let mut small = big_holder();
        small.shards.truncate(MAX_SHARDS_PER_ANNOUNCE);
        small.shard_builds.truncate(MAX_SHARDS_PER_ANNOUNCE);
        assert!(small.fits_one_message());
        let before = serde_json::to_value(&small).unwrap();
        let pieces = small.into_pieces();
        assert_eq!(pieces.len(), 1);
        assert_eq!(serde_json::to_value(&pieces[0]).unwrap(), before);
    }

    #[test]
    fn every_piece_is_one_a_receiver_takes_and_together_they_say_everything() {
        let whole = big_holder();
        assert!(!whole.fits_one_message());
        let tags = tag_of(&whole);
        let pieces = whole.clone().into_pieces();
        assert!(pieces.len() >= 2);
        let mut seen_parts = Vec::new();
        let mut piece_of_model: HashMap<ModelId, usize> = HashMap::new();
        for (p, piece) in pieces.iter().enumerate() {
            // What the receiver checks before it reads a single part.
            assert!(
                piece.fits_one_message(),
                "piece {p}: {} parts",
                piece.shards.len()
            );
            assert_eq!(
                piece.shard_builds.len(),
                piece.shards.len(),
                "tags stay parallel"
            );
            assert_eq!(piece.node_id, whole.node_id);
            for (shard, tag) in piece.shards.iter().zip(&piece.shard_builds) {
                assert_eq!(tags[shard], *tag, "{shard:?} kept its own tag");
                // A model's parts are all in ONE piece.
                let first = *piece_of_model.entry(shard.model_id.clone()).or_insert(p);
                assert_eq!(first, p, "{:?} split across pieces", shard.model_id);
            }
            seen_parts.extend(piece.shards.iter().cloned());
            // A model's flags go with its parts, and nowhere else.
            let here: HashSet<&ModelId> = piece.shards.iter().map(|s| &s.model_id).collect();
            for m in piece
                .complete_for_models
                .iter()
                .chain(&piece.origin_checked_models)
            {
                assert!(
                    here.contains(m),
                    "{m:?} flagged in a piece without its parts"
                );
            }
        }
        assert_eq!(seen_parts, whole.shards, "every part, once, in order");
        let complete: HashSet<ModelId> = pieces
            .iter()
            .flat_map(|p| p.complete_for_models.iter().cloned())
            .collect();
        let checked: HashSet<ModelId> = pieces
            .iter()
            .flat_map(|p| p.origin_checked_models.iter().cloned())
            .collect();
        assert_eq!(
            complete,
            whole.complete_for_models.iter().cloned().collect()
        );
        assert_eq!(
            checked,
            whole.origin_checked_models.iter().cloned().collect()
        );
    }

    #[test]
    fn a_model_retracted_whole_goes_with_the_first_piece() {
        let mut whole = big_holder();
        let gone = ModelId("deleted-here".into());
        whole.complete_for_models.push(gone.clone());
        let pieces = whole.into_pieces();
        assert!(pieces[0].complete_for_models.contains(&gone));
        assert_eq!(
            pieces
                .iter()
                .filter(|p| p.complete_for_models.contains(&gone))
                .count(),
            1
        );
    }

    /// The models named complete are a list the receiver bounds too
    /// (2026-11-04): past `MAX_SHARDS_PER_ANNOUNCE` names, a list goes in
    /// pieces — every name once, none more than the bound in a piece — whether
    /// its parts list is long or short. Before, a short parts list went as one
    /// message however many models it retracted.
    #[test]
    fn a_long_list_of_models_retracted_whole_goes_in_pieces_a_receiver_takes() {
        let gone: Vec<ModelId> = (0..MAX_SHARDS_PER_ANNOUNCE + 700)
            .map(|m| ModelId(format!("deleted-{m}")))
            .collect();
        let mut short = big_holder();
        short.shards.truncate(3);
        short.shard_builds.truncate(3);
        short.complete_for_models = vec![id(0)];
        for mut whole in [big_holder(), short] {
            whole.complete_for_models.extend(gone.iter().cloned());
            assert!(!whole.fits_one_message());
            let pieces = whole.clone().into_pieces();
            for (p, piece) in pieces.iter().enumerate() {
                assert!(
                    piece.fits_one_message(),
                    "piece {p}: {} parts, {} models named complete",
                    piece.shards.len(),
                    piece.complete_for_models.len()
                );
            }
            let named: Vec<&ModelId> = pieces.iter().flat_map(|p| &p.complete_for_models).collect();
            assert_eq!(
                named.len(),
                whole.complete_for_models.len(),
                "each name once"
            );
            assert_eq!(
                named.into_iter().collect::<HashSet<_>>(),
                whole.complete_for_models.iter().collect::<HashSet<_>>()
            );
            let parts: Vec<ShardId> = pieces.iter().flat_map(|p| p.shards.clone()).collect();
            assert_eq!(parts, whole.shards, "every part, once, in order");
        }
    }

    #[test]
    fn a_tag_vector_that_is_not_parallel_goes_in_no_piece() {
        let mut whole = big_holder();
        whole.shard_builds.pop();
        for piece in whole.into_pieces() {
            assert!(piece.shard_builds.is_empty());
        }
    }

    #[test]
    fn a_model_too_big_for_one_piece_is_added_to_and_never_retracted() {
        let mut whole = big_holder();
        whole.shards = (0..10)
            .map(|index| ShardId {
                model_id: id(0),
                index,
            })
            .collect();
        whole.shard_builds = (0..10).collect();
        // Named complete alone: `big_holder`'s other 42 names, with no part
        // listed, would go in pieces of their own past 4 to a piece.
        whole.complete_for_models = vec![id(0)];
        let pieces = whole.clone().into_pieces_of(4);
        assert_eq!(pieces.len(), 3);
        for piece in &pieces {
            assert!(piece.shards.len() <= 4);
            assert!(!piece.complete_for_models.contains(&id(0)));
        }
        let all: Vec<ShardId> = pieces
            .iter()
            .flat_map(|p| p.shards.iter().cloned())
            .collect();
        assert_eq!(all, whole.shards);
    }
}
