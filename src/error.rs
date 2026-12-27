use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::Json;
use thiserror::Error;

use crate::types::{ModelId, NodeId, ShardId};

#[derive(Error, Debug)]
pub enum SwarmError {
    // Network
    #[error("Network error: {0}")]
    Network(String),
    #[error("Peer not found: {0}")]
    PeerNotFound(NodeId),

    // Inference
    #[error("Model not available: {0}")]
    ModelNotAvailable(ModelId),
    #[error("Inference error: {0}")]
    Inference(String),
    #[error("Insufficient network capacity for model {0}")]
    InsufficientCapacity(ModelId),
    #[error("Pipeline assembly failed: {0}")]
    PipelineError(String),
    /// A peer took this request and then went silent — no acknowledgement, no
    /// first token, no explicit failure — until the delivery watchdog gave up
    /// (`RR_ACK_TIMEOUT_SECS` sweep, or the prompt-scaled first-token
    /// deadline).
    ///
    /// Transient and NOT this node's bug, which is why it is its own variant:
    /// as a `PipelineError` it answered `500 server_error` — a vanished peer
    /// reported as a bug in the node the user was talking to — and inherited
    /// `PipelineError`'s exemption from `failure_is_penalty_worthy`, so the
    /// peer that went silent was never docked even though "timeouts waiting on
    /// a peer" is exactly what that penalty exists for. The router retries a
    /// fresh assembly once before this surfaces, so a caller seeing it has had
    /// two attempts go quiet; a new request usually routes to a different
    /// holder, which is what the hint says.
    #[error("Peer unresponsive: {0}")]
    PeerUnresponsive(String),
    /// A peer serving one segment of a distributed pipeline failed
    /// mid-request and no hot-standby covered its layer range, so the request
    /// could not continue.
    ///
    /// 503, not 500: nothing is wrong with this node or with the caller's
    /// request — there was nobody free to take the segment over (observed
    /// live 2026-08-15 with two holders of a range, one busy; the manual
    /// retry succeeded once the peer was idle). Deliberately NOT
    /// `ModelIncompleteInSwarm`, whose variant makes
    /// `assembly_failed_for_lack_of_holders` wait on DHT results — pointless
    /// here, the holders are known and one just failed — and NOT
    /// `ServiceUnavailable`, whose wording marks a PEER as unable to serve
    /// and triggers the blacklist-retry. Credit attribution stays with the
    /// underlying segment failure, never with this summary (it names no
    /// culprit).
    #[error("Segment failover exhausted: {0}")]
    SegmentFailoverExhausted(String),
    /// A split's prompt pass asked a segment to restore the opening of the
    /// prompt it stored on an earlier turn, and it no longer holds it —
    /// evicted, restarted, never stored (FUTURE_WORK #10). The coordinator's
    /// answer is to send the prompt again from position 0, once, so this
    /// never reaches a caller; it is a variant only so the class survives the
    /// worker's and the network's string hops (`reclassify_flattened_error`).
    /// Not the segment's fault: a cache is allowed to forget, so it is in
    /// `failure_is_penalty_worthy`'s local-only list.
    #[error("Prompt cache miss: {0}")]
    PromptCacheMiss(String),
    /// A peer produced the whole answer and part of it was lost on the way
    /// here, so what arrived is not the reply that was generated.
    ///
    /// Every reply token is an independent fire-and-forget send with no
    /// acknowledgement and no retransmission, so one drop truncates the answer
    /// permanently — the reassembler may only release the consecutive run,
    /// because emitting past a hole would silently reorder the reply. Measured
    /// 2026-08-20: replies came back holding 3, 3 and 18 of 60 tokens.
    ///
    /// **This exists because the alternative was a lie.** Such a reply used to
    /// be handed to the caller as a normal completion with
    /// `finish_reason: "stop"` — i.e. the model chose to stop after three
    /// tokens. A client cannot tell that from a real answer.
    ///
    /// 503, not 500: nothing is wrong with this node, with the caller's request,
    /// or with the peer's hardware. Deliberately NOT `PeerUnresponsive`, whose
    /// whole meaning is that a peer went quiet — here it answered in full and
    /// the network dropped part of it, and blaming the peer for that is the
    /// wrong-culprit mistake this project has made twice. Penalty-exempt for the
    /// same reason, and deliberately NOT in `is_transient_remote_failure`: the
    /// retry there reuses the caller's token channel, so retrying a streaming
    /// request would emit its reply twice.
    #[error("Reply truncated in transit: {0}")]
    ReplyTruncated(String),
    #[error("Inference timeout after {0}s")]
    InferenceTimeout(u64),
    #[error("No model loaded")]
    NoModelLoaded,
    /// The model reads pictures, and no computer in reach holds the part that
    /// does (`daemon::state::pictures`): a gap in the swarm that may close.
    #[error("No computer in reach has the part of {0} that reads pictures")]
    VisionEncoderUnavailable(ModelId),
    /// The model called a tool the request's `tool_choice` does not allow, on a
    /// route that could only ask for the call (`tool_parse::RequestTools::allowed`).
    /// Its own variant, not `Inference`: that one's 500 and "try again" had a
    /// client retry what fails the same way every time (#710).
    #[error("Tool choice not followed: {0}")]
    ToolChoiceNotFollowed(String),
    /// The model answers text only here — it has no image reader, or one of a
    /// kind this build does not load. Never the variant above: that one may
    /// pass, this one will not, and until 2026-12-23 one text said both (#709).
    /// `instead` is a model a picture can be sent to now.
    #[error("{model_id} does not read pictures here{}", instead.as_ref().map(|m| format!(" — {m} does")).unwrap_or_default())]
    PicturesNotRead {
        model_id: ModelId,
        instead: Option<ModelId>,
    },

    // Shards
    #[error("Shard verification failed: expected {expected}, got {actual}")]
    ShardIntegrity { expected: String, actual: String },
    /// The shard file is the wrong SIZE — the transfer did not complete.
    ///
    /// Distinct from `ShardIntegrity`, which means the bytes arrived in full
    /// but are not the bytes we asked for. Only the latter is evidence about
    /// the sender; conflating them penalises honest peers on a flaky link.
    #[error("Shard transfer incomplete: expected {expected_bytes} bytes, got {actual_bytes}")]
    ShardIncomplete {
        expected_bytes: u64,
        actual_bytes: u64,
    },
    #[error("Shard not found: {0:?}")]
    ShardNotFound(ShardId),
    /// The header beside this node's parts of a model places or sizes a
    /// tensor differently from the tensor table the parts were cut by: two
    /// uploads of one model met on one node (`docs/FUTURE_WORK.md` #156).
    /// Loading anyway does not fail — every tensor is read from where the
    /// header says, which is somewhere else in the parts — and the model
    /// answers garbage or NaN. The shard loader refuses instead
    /// (`split::loader::shards::first_header_disagreement`).
    ///
    /// Only ever about THIS node's own files. A peer's refusal crosses the
    /// wire sanitised to `PEER_FACING_MISSING_SHARDS` (the Display carries
    /// "shard"), which retracts that peer's claim and re-routes — so this
    /// variant never names a peer, and sits in `failure_is_penalty_worthy`'s
    /// local-only list. Distinct from `ShardIntegrity`: the parts themselves
    /// may be perfectly good, and quarantining them would be the wrong repair.
    #[error("Mixed model copy: the header beside this model's shard files describes another upload — {0}")]
    MixedModelCopy(String),

    // Credits
    #[error("Insufficient credits: balance={balance}, required={required}")]
    InsufficientCredits { balance: i64, required: i64 },
    #[error("Invalid transaction signature")]
    InvalidSignature,
    #[error("Credit error: {0}")]
    CreditError(String),

    // Encryption
    #[error("Encryption error: {0}")]
    Encryption(String),
    #[error("Decryption failed (invalid key, corrupted data, or tampered ciphertext)")]
    DecryptionFailed,
    #[error("No encryption session for peer: {0}")]
    NoSession(NodeId),
    #[error("Nonce counter overflow — session must be re-established")]
    NonceOverflow,

    // Identity
    #[error("Keystore error: {0}")]
    Keystore(String),
    #[error("Invalid nickname: {0}")]
    InvalidNickname(String),

    // Storage
    #[error("Database error: {0}")]
    Database(String),
    #[error("Insufficient disk space: need {need_mb}MB, have {have_mb}MB")]
    InsufficientDisk { need_mb: u64, have_mb: u64 },

    // Auth
    #[error("Unauthorized: {0}")]
    Unauthorized(String),

    /// Refused because the action must be performed ON the machine running this
    /// node — NOT because the caller failed to authenticate.
    ///
    /// Kept separate from `Unauthorized` because the two need opposite advice
    /// and only one of them is fixable by the caller. `Unauthorized`'s hint
    /// sends the user to the dashboard to fetch their API key, which is exactly
    /// right for a missing key and useless here: the caller already sent a valid
    /// one, so following that hint loops forever. This is gotcha #295's shape —
    /// a permanent failure handed advice that cannot resolve it — and the reason
    /// a permanent refusal gets its own variant rather than a string stuffed
    /// into a general one.
    ///
    /// Holds the action, capitalised, e.g. `"Applying an update"`.
    #[error("{0} can only be done on the computer running this node")]
    LocalOnly(String),

    // Validation
    #[error("Validation error: {0}")]
    Validation(String),

    // Resource lookup miss (generic 404 — distinct from Validation 400). Use
    // for endpoints where the request shape is fine but the named resource
    // (response id, session id, etc.) doesn't exist in the store.
    #[error("Not found: {0}")]
    NotFound(String),

    // Config
    #[error("Configuration error: {0}")]
    Config(String),

    // Provider proxy
    #[error("Provider error ({status}): {body}")]
    ProviderError { status: u16, body: String },

    // Private mode
    /// The owner keeps this model on this computer (#251), and this computer
    /// cannot run the request on its own — it does not hold all of the model,
    /// or (an image request) its image encoder. A POLICY refusal, like the two
    /// privacy variants: retrying can never help, and nothing is sent out
    /// instead. Its own variant because its advice differs from private
    /// mode's: fetch the model HERE, or turn the per-model setting off.
    ///
    /// `missing_shards` names what this computer lacks — the parts
    /// (`SharedState::parts_missing_here`) or `MMPROJ_SHARD_INDEX` for the
    /// image encoder — so the refusal says why, not only which setting.
    #[error("{model_id} is kept on this computer, and this computer cannot run this request on its own{}", kept_here_shortfall(.missing_shards))]
    KeptOnThisComputer {
        model_id: String,
        missing_shards: Vec<u32>,
    },

    /// The same refusal when it is the CALLER who asked to keep this one
    /// request here (the `X-SwarmLLM-Keep-On-This-Computer` header, the body's
    /// `swarmllm.keep_on_this_computer` or MCP's `_meta`; FUTURE_WORK #251
    /// (2b)). Its own variant because the way out differs: the owner's
    /// setting is lifted on the model's card, this one by sending the request
    /// without the instruction — advice that would be wrong for the other.
    #[error("this request asked to stay on this computer, and this computer cannot run it on its own with {model_id}{}", kept_here_shortfall(.missing_shards))]
    RequestKeptOnThisComputer {
        model_id: String,
        missing_shards: Vec<u32>,
    },

    /// `missing_shards` may hold `MMPROJ_SHARD_INDEX`: no pool device holds
    /// the model's image encoder, and a request carrying an image may not send
    /// it to one outside the pool (`pipeline::vision`).
    #[error("Private mode: model {model_id} not fully available in your device pool (missing {})", missing_parts(.missing_shards))]
    PrivateModeUnavailable {
        model_id: String,
        missing_shards: Vec<u32>,
    },

    /// "Local network only" is on (`pool.offline_mode`, #564) and the
    /// computers on this network — this one, its linked devices, the LAN's —
    /// do not hold all of the model. A POLICY refusal like private mode's, with
    /// its own advice: the switch, not the pool. `missing_shards` as above.
    #[error("Local network only: model {model_id} not fully available on the computers on your network (missing {})", missing_parts(.missing_shards))]
    LocalNetworkOnlyUnavailable {
        model_id: String,
        missing_shards: Vec<u32>,
    },

    /// "Local network only" is on and what was asked needs the internet — a
    /// cloud provider's model (`api::providers::cloud_refused_for`), an update
    /// check the person asked for (#564). Refused before anything is sent;
    /// `http::OfflineGated` would refuse the connection anyway, in words no
    /// owner could act on. `what` names it for the message.
    #[error("Local network only: {what} needs the internet, and this computer uses only computers on its own network")]
    NeedsTheInternet { what: String },

    /// A request this computer cannot run on its own, refused before any peer
    /// is asked because this computer shares too few model parts for other
    /// computers to run its requests (`daemon::state::swarm_use`). A POLICY
    /// refusal for this node's own owner: sharing helps, so a retry helps once
    /// Auto-Download Models has fetched the parts (about a minute, 2026-12-21) —
    /// so its own variant and hint, never `ServiceUnavailable`'s "try
    /// another". Never sent to a peer as itself: a head's hand-off failure
    /// becomes a plain "cannot serve" (`dispatch::remote_generate::
    /// worker_failure_for_the_coordinator`), and a split led for a peer never
    /// raises it (the scheduler's up-front refusal).
    #[error("{model_id} needs other computers, and they run requests only for a computer that shares at least {} model parts — this one shares {parts_held}", crate::daemon::state::swarm_use::PARTS_TO_USE_THE_SWARM)]
    TooFewPartsToUseTheSwarm { model_id: String, parts_held: usize },

    /// The same refusal for a computer two or more releases behind the newest
    /// its update check found. A second variant because the fix differs: an
    /// update, not sharing.
    #[error("{model_id} needs other computers, and they run requests only for a computer at most one release behind — this one runs {running} while {newest} is out")]
    TooFarBehindToUseTheSwarm {
        model_id: String,
        running: String,
        newest: String,
    },

    /// Prompt privacy (`inference.encrypted_pipeline`) is on for this model, but
    /// this node does not hold shard 0 — the embedding table that has to stay
    /// local for the prompt's TEXT to stay here. Peers still receive the
    /// hidden states, which are partly invertible back to text, so the message
    /// claims no more than that (`docs/ARCHITECTURE.md` § Pipeline Privacy
    /// Model). It said the part "keeps your prompt away from every peer" until
    /// a tester quoted it back on 2026-10-15.
    ///
    /// This is a POLICY refusal, not a fault: the setting and the shards on disk
    /// disagree, commonly because privacy was switched on while shard 0 was
    /// present and the shard was later pruned. Retrying can never resolve it,
    /// which is why it is its own variant rather than a `PipelineError` — as the
    /// latter it inherited a generic "a peer went offline, try again" hint and
    /// sent users round a loop that had no exit.
    #[error("“Start and finish on this computer” is on for {model_id}, but this computer does not hold the model's first part (the embedding table), where every request for it has to start")]
    PromptPrivacyUnavailable { model_id: String },

    /// The OTHER end of the same refusal: prompt privacy is on, and this node
    /// does not hold the FINAL shard — the output head, which has to stay local
    /// for the reply to be produced here rather than on a peer.
    ///
    /// Split out of `PipelineError` on 2026-09-19 (`docs/FUTURE_WORK.md` #86).
    /// As a `PipelineError` it answered **500**, reporting a deliberate setting
    /// as a crash in the node the user was talking to — the exact fault five
    /// other variants were split out of that one to fix — and it inherited a
    /// hint telling the user a peer had gone offline and to try again, which is
    /// advice that can never work for a policy refusal and sends them round a
    /// loop with no exit (gotcha #295).
    ///
    /// Its own variant rather than a field on the sibling above, because the
    /// two situations need DIFFERENT next steps: one says fetch the start of
    /// the model, the other the end. A shared variant would have to pick one
    /// hint for both, and half its readers would be sent after the wrong piece.
    #[error("“Start and finish on this computer” is on for {model_id}, but this computer does not hold the parts it finishes on (its last layer and the output head), where every request for it has to finish")]
    PromptPrivacyNeedsFinalShard { model_id: String },

    /// The config-file setting `inference.local_embedding_privacy` is on, and
    /// this request's prompt cannot be turned into the model's first-layer
    /// input HERE for the computer that would run the first layers: this
    /// computer does not hold the model's first part, or that computer cannot
    /// be told its input is already embedded (`FORWARD_PRE_EMBEDDED`). The
    /// setting allows no other way to send it, so the request is refused
    /// (FUTURE_WORK #316).
    ///
    /// Its own variant, not `PromptPrivacyUnavailable`: that one's message and
    /// hint name "Start and finish on this computer", a dashboard switch that
    /// may well be off here, and the way out is a different setting.
    #[error("local_embedding_privacy is on, and the prompt for {model_id} cannot be prepared on this computer for the computer chosen to run the model's first layers")]
    EmbeddingPrivacyUnavailable { model_id: String },

    /// No reachable node holds the piece of this model covering `layer` — the
    /// swarm is missing part of it, so no pipeline can be assembled.
    ///
    /// A capacity problem, not a fault in this server, and the sibling of
    /// `InsufficientCapacity`: that one fires when NOTHING is available and
    /// already answered 503, while this one fired when SOME shards were missing
    /// and answered 500. Two readings of one situation — "the swarm hasn't got
    /// all of this model" — differing only by how much was absent.
    ///
    /// Carries the WHOLE gap, not just where it starts. "layer 35" and "layers
    /// 35-40" cost the same to compute — the scheduler is walking the coverage
    /// when it fails — and the second tells an operator how much is missing and
    /// therefore what to fetch. The first leaves them to discover the extent one
    /// failed request at a time.
    #[error("No reachable node holds {span} of {model_id}. A model can be listed, and even loaded here, while the peer that held that piece has gone")]
    ModelIncompleteInSwarm {
        model_id: String,
        layer: u32,
        /// Human-readable description of the missing range, e.g. "layer 35" or
        /// "layers 35-40". Built by [`describe_missing_layers`] so the two
        /// forms cannot drift apart at the call sites.
        span: String,
    },

    /// Part of this model is held by NO computer this node has heard of — not a
    /// peer that dropped out, but parts nobody has (field report 2026-12-11:
    /// 12 of 30 parts reachable, asked for by its exact id, answered "the peer
    /// that held that piece has gone" with a hint that it may fix itself).
    ///
    /// Its own variant, not `ModelIncompleteInSwarm`, because the advice is the
    /// opposite: waiting brings nothing back; a complete copy of the same
    /// model, or a download of the missing parts, does. Written only by
    /// `router::distributed_exec::nobody_holds_the_rest`, once the wait for
    /// holders has ended. `complete_copy` is a sentence naming one, or empty.
    #[error("No computer holds {span} of {model_id}: {reachable} of its {total} parts are on computers in reach, and no computer has held the rest in the last 10 minutes.{complete_copy}")]
    ModelPartialInSwarm {
        model_id: String,
        span: String,
        reachable: usize,
        total: usize,
        complete_copy: String,
    },

    /// The computers holding this model do not have the memory for it between
    /// them: the search found no route inside what they offered, planned past
    /// it, and the plan was refused (FUTURE_WORK #218).
    ///
    /// Its own variant, not `ModelIncompleteInSwarm`, because the advice is the
    /// opposite: nothing is missing and nobody left, and retrying will not help
    /// until a computer with more room holds the model. (A holder short of room
    /// while another model's worker holds its memory is a moment, not a size:
    /// that refusal is `HoldersDeclined`, `HolderRoom::short_while_busy`, #479.) Seen on Qwen3-30B-A3B
    /// (18.7 GB): its four holders offered room for 17 of its 48 layers, and
    /// the caller was told "the peer that held that piece has gone".
    #[error("Not enough memory in the swarm for {model_id}: {room}{other_build}")]
    SwarmShortOfMemory {
        model_id: String,
        /// Built by [`describe_room_by_holder`] from the figures the plan was
        /// checked against.
        room: String,
        /// A sentence naming another build of the model there is room for, or
        /// empty (`router::naming_a_build_with_room`).
        other_build: String,
    },

    /// The computers holding the part of this model a request needs are
    /// connected, but each one asked turned it down and the re-plan found no
    /// other (FUTURE_WORK #218).
    ///
    /// Its own variant, not `ModelIncompleteInSwarm` — which is what the
    /// re-plan's coverage walk answers once the refusing holders are barred,
    /// and which says they have GONE. They had not; they had said no, usually
    /// for memory they will have again shortly. Carries the last refusal in the
    /// holder's own words.
    #[error(
        "The computers holding the part of {model_id} this request needs are online but \
         turned it down — the last one said: {reason}{other_build}"
    )]
    HoldersDeclined {
        model_id: String,
        reason: String,
        /// As in [`Self::SwarmShortOfMemory`]: ours, never the holder's words.
        other_build: String,
    },

    // Overload
    #[error("Service unavailable: {0}")]
    ServiceUnavailable(String),

    /// THIS node's own memory budget refused to load the model.
    ///
    /// **Deliberately shares `ServiceUnavailable`'s wire wording and its
    /// (503, `server_error`) classification.** To a caller this IS "service
    /// unavailable", and to a peer receiving it flattened to text across the
    /// network it must behave exactly as it always has:
    /// `message_means_peer_cannot_serve` still matches the prefix, so a peer
    /// refusing for memory is still blacklisted and retried as before, and
    /// `reclassify_flattened_error` deliberately does NOT produce this variant —
    /// a remote refusal stays `ServiceUnavailable`. Nothing changes for a mixed
    /// -version swarm in either direction.
    ///
    /// The distinction is LOCAL, and exists for exactly one decision:
    /// [`crate::inference::router`]'s retry re-plans this and re-plans no other
    /// local `ServiceUnavailable`. Retrying a dead worker or a failed spawn just
    /// fails twice, which is why that variant's retry is gated on a remote
    /// segment having been involved. This one is different because the re-plan
    /// genuinely re-decides: `max_local_hostable_layers` is recomputed from live
    /// memory on the fresh assembly, so a request committed to this node while
    /// the budget looked sufficient is planned onto a peer the second time —
    /// which is the gap report #018 named and report #025 measured.
    ///
    /// **Its second producer is a card that has been stalling**
    /// (`inference::card_pace`, `docs/FUTURE_WORK.md` #146): the worker refuses
    /// a new generation past the pace's ceiling. Same decision, same variant —
    /// this node must not run the whole model for this request now, and the
    /// re-plan barring it is exactly what helps. The message says which cause.
    #[error("Service unavailable: {0}")]
    LocalMemoryUnavailable(String),

    /// The peer handed the WHOLE model refused the conversation as longer than
    /// the context IT serves, and that is less than the model's own — so a
    /// different machine, this one included, may serve it.
    ///
    /// **Deliberately shares `Validation`'s wording and its (400,
    /// `invalid_request_error`) classification**: if nothing else can serve the
    /// length, it IS the caller's conversation that is too long, and the message
    /// says whose limit it met. The variant exists for one decision, as
    /// `LocalMemoryUnavailable` does: the router re-plans this, with the peer
    /// barred, and re-plans no other `Validation`. Without it a delegate on the
    /// shipped 8192 default sank a 9000-token prompt that the model (32768) and
    /// another holder would have served — `docs/FUTURE_WORK.md` #111, the
    /// whole-model half of what `every_holder_would_refuse` fixed for segments.
    #[error("Validation error: {0}")]
    LongerThanPeerServes(String),

    /// Generation ran into the model's context window.
    ///
    /// **Not a validation failure, and the difference is the whole point.** A
    /// prompt that is too long at prefill IS the caller's to fix, and stays
    /// `Validation`. This one is raised mid-DECODE, after the server accepted
    /// the request and generated for as long as it took to reach the wall — so
    /// reporting it as a 400 blames the caller for a length the MODEL chose,
    /// and on the non-streaming surface threw away a complete reply to do it
    /// (`docs/FUTURE_WORK.md` #85: a 38-token prompt, 40 seconds of work, and
    /// "this conversation is 260 tokens, longer than the 256 …").
    ///
    /// A generation that reaches the window has finished for LENGTH, which is
    /// what `finish_reason: "length"` already means on the OpenAI surface and
    /// what `resolve_max_new_tokens` already does on the local path by lowering
    /// a non-explicit budget to the room available. The coordinator's decode
    /// loop converts this variant into that finish whenever tokens have been
    /// produced.
    ///
    /// It carries the numbers rather than a sentence because the class has to
    /// survive two boundaries that keep no types — the worker IPC hop and the
    /// network hop — and `reclassify_flattened_error` recovers it from this
    /// Display form. That is why the wording below is part of the TYPE and not
    /// prose for a human to read (gotcha #295).
    #[error("Context window reached: {used} of {window}")]
    ContextWindowReached { used: usize, window: usize },

    /// This build does not implement the thing that was asked for.
    ///
    /// Distinct from `ServiceUnavailable`, which means "not right now" and
    /// invites a retry. This one will never succeed however long you wait, so
    /// it must not wear a 503: a client with retry-on-5xx re-sends forever, and
    /// monitoring reads a permanent capability gap as this node being unwell.
    /// 501 says the honest thing; the message must name what to do instead.
    #[error("Not implemented: {0}")]
    NotImplemented(String),

    // Generic
    #[error("Internal error: {0}")]
    Internal(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Serialization(#[from] serde_json::Error),
}

impl SwarmError {
    /// Build `SwarmError::Internal` from any `Display`-able error. Use as
    /// `.map_err(SwarmError::internal)` to avoid the closure boilerplate.
    pub fn internal<E: std::fmt::Display>(e: E) -> Self {
        SwarmError::Internal(e.to_string())
    }
}

/// API-facing error that maps SwarmError to HTTP status codes.
pub struct ApiError(pub SwarmError);

impl From<SwarmError> for ApiError {
    fn from(err: SwarmError) -> Self {
        ApiError(err)
    }
}

/// Recover the CLASS of an error from a message that crossed a boundary which
/// does not carry types.
///
/// `SwarmError` survives neither the worker IPC hop nor the network hop — both
/// deliver a `String`. Whatever is left is re-wrapped as `Inference`, i.e. HTTP
/// 500 `server_error`, so a failure the caller could act on, or that another
/// peer could have served, is reported as this server having broken.
///
/// Both boundaries had the same problem; only the worker one had the remedy.
/// Measured 2026-08-12: an over-long prompt sent to a model held only by peers
/// came back `500 server_error: Inference error: Validation error: This
/// conversation is too long …` — the peer had diagnosed it exactly right, and
/// the diagnosis arrived wearing the wrong status. Locally the identical
/// request is a `400 invalid_request_error`.
///
/// `rfind` takes the INNERMOST marker so a message wrapped more than once
/// (worker → pipeline → router → peer) still yields the original reason rather
/// than a fragment of an outer wrapper. Precedence is fixed and matches the
/// order these are checked at the worker boundary.
///
/// This is deliberately matching on prose, which is normally the trap in gotcha
/// #295 — it is sound *only* because the markers are `SwarmError`'s own
/// `#[error(...)]` Display prefixes, which are part of the type, not
/// user-facing wording that gets rewritten. Adding a variant here means adding
/// its marker, and nothing else re-derives a class from a message.
pub fn reclassify_flattened_error(message: &str) -> Option<SwarmError> {
    fn detail_after(message: &str, marker: &str) -> Option<String> {
        let idx = message.rfind(marker)?;
        let detail = message[idx + marker.len()..].trim();
        (!detail.is_empty()).then(|| detail.to_string())
    }

    if let Some(d) = detail_after(message, "Validation error: ") {
        return Some(SwarmError::Validation(d));
    }
    if let Some(d) = detail_after(message, "Model not available: ") {
        return Some(SwarmError::ModelNotAvailable(ModelId(d)));
    }
    // Raised inside the worker, so the IPC hop would otherwise turn the
    // loader's refusal into a 500 `Inference` with no hint.
    if let Some(d) = detail_after(
        message,
        "Mixed model copy: the header beside this model's shard files describes another upload — ",
    ) {
        return Some(SwarmError::MixedModelCopy(d));
    }
    // Raised inside a segment's worker and answered over the network: the
    // coordinator must tell it from a failure to re-send the prompt from 0.
    // Before the generic markers, which a wrapper around it would carry too.
    if let Some(d) = detail_after(message, "Tool choice not followed: ") {
        return Some(SwarmError::ToolChoiceNotFollowed(d));
    }
    if let Some(d) = detail_after(message, "Prompt cache miss: ") {
        return Some(SwarmError::PromptCacheMiss(d));
    }
    if let Some(d) = detail_after(message, "Service unavailable: ") {
        return Some(SwarmError::ServiceUnavailable(d));
    }
    if let Some(d) = detail_after(message, "Peer unresponsive: ") {
        return Some(SwarmError::PeerUnresponsive(d));
    }
    if let Some(d) = detail_after(message, "Segment failover exhausted: ") {
        return Some(SwarmError::SegmentFailoverExhausted(d));
    }
    // `{used} of {window}` — the numbers are the payload, so an unparseable
    // tail is not this error and must not be guessed at.
    if let Some(d) = detail_after(message, "Context window reached: ") {
        if let Some((used, window)) = d.split_once(" of ") {
            if let (Ok(used), Ok(window)) =
                (used.trim().parse::<usize>(), window.trim().parse::<usize>())
            {
                return Some(SwarmError::ContextWindowReached { used, window });
            }
        }
    }
    None
}

/// How a forward refused for room to CONTINUE a conversation begins — the one
/// phrase `split::executor`'s head-room claim writes, read by
/// [`names_no_room_to_continue`] here and, once a peer's refusal has crossed
/// the wire as text, at the coordinator (#530).
pub const NO_ROOM_TO_CONTINUE: &str =
    "Not enough free memory on this node to continue this conversation";

/// Do these words say a computer had no room to continue a conversation —
/// this node's own refusal or a peer's, its type flattened on the wire? Read
/// off the writer's fixed phrase, as `router::holders_refusal_for_the_caller`
/// reads a peer's figures; never a class (that is
/// [`reclassify_flattened_error`]'s). A flow refused so is narrowed, not held
/// off (`dsd_flow::note_flow_refused_for_room`).
pub fn names_no_room_to_continue(words: &str) -> bool {
    words.contains(NO_ROOM_TO_CONTINUE)
}

/// Was `error` a refusal for room to continue ([`names_no_room_to_continue`])?
/// Only a 503 says so: the phrase quoted inside any other error is not one.
pub fn refused_room_to_continue(error: &SwarmError) -> bool {
    matches!(
        error,
        SwarmError::ServiceUnavailable(_) | SwarmError::LocalMemoryUnavailable(_)
    ) && names_no_room_to_continue(&error.to_string())
}

/// How a worker answers a call that a LATER call of the same request took over
/// at its pool — the one phrase `ModelProcessPool::reply_channel_closed`
/// writes (gotcha #180), read by [`names_a_superseded_call`].
pub const SUPERSEDED_BY_A_RETRY: &str = "superseded by a retry of the same request";

/// Do these words say the call they answer was taken over by a later call of
/// the same request (#611)? Such an answer is never the last word on a
/// forward: the later call is the one its coordinator now waits on, and that
/// call's answer is still to come. A coordinator that re-ran a chained segment
/// unchained took the chained call's "superseded" as the direct call's answer
/// and failed a request the peer was still serving (2026-12-16).
pub fn names_a_superseded_call(words: &str) -> bool {
    words.contains(SUPERSEDED_BY_A_RETRY)
}

/// How a computer refuses a second copy of a numbered check it has run or is
/// running — the end of `forward_streams::TurnRefused::AlreadyRan`'s words,
/// the same since the first release that ran them, so a computer on an older
/// one is understood too. Read by [`names_a_second_copy`].
pub const IT_ALREADY_RAN: &str = "had started — it already ran";

/// Do these words refuse a second copy of a check whose first copy arrived
/// (#760)? The first copy's answer is the one its coordinator waits for, and
/// it may still be computing: a check whose connection closed before the
/// receipt came back is sent again, and the refusal of the copy overtakes the
/// real answer.
pub fn names_a_second_copy(words: &str) -> bool {
    words.contains(IT_ALREADY_RAN)
}

/// What a refusal names as missing: its parts numbered from 1 as the activity
/// feed numbers them (`ShardId::display_index` — "Pruned part 9" is index 8),
/// and the image encoder by name — `MMPROJ_SHARD_INDEX` is a sentinel, not a
/// part anyone could look for. It printed raw indices (`shards: [8]`), so a
/// refusal and the feed named the same part two different numbers.
fn missing_parts(missing: &[u32]) -> String {
    let encoder = missing.contains(&crate::types::MMPROJ_SHARD_INDEX);
    let parts: Vec<String> = missing
        .iter()
        .filter(|i| **i != crate::types::MMPROJ_SHARD_INDEX)
        .map(|i| (i + 1).to_string())
        .collect();
    let named = match parts.len() {
        0 => "some of its parts".to_string(),
        1 => format!("part {}", parts[0]),
        _ => format!("parts {}", parts.join(", ")),
    };
    match (parts.is_empty(), encoder) {
        (true, true) => "its image encoder".to_string(),
        (false, true) => format!("{named}, and its image encoder"),
        (_, false) => named,
    }
}

/// What [`SwarmError::KeptOnThisComputer`] adds after its sentence: the parts
/// this computer is missing, or nothing when none are known to be.
fn kept_here_shortfall(missing: &[u32]) -> String {
    if missing.is_empty() {
        String::new()
    } else {
        format!(" — it does not hold {}", missing_parts(missing))
    }
}

/// Describe a missing layer range the way an operator needs to read it.
///
/// One layer says "layer 7"; several say "layers 7-12", end inclusive, because
/// a half-open range printed to a person invites an off-by-one they cannot
/// check. Shared so the error and anything else describing a gap agree.
pub fn describe_missing_layers(from: u32, to_exclusive: u32) -> String {
    if to_exclusive <= from.saturating_add(1) {
        format!("layer {from}")
    } else {
        format!("layers {}-{}", from, to_exclusive - 1)
    }
}

/// Describe how much room a model's holders offered, the way a caller reads it.
///
/// Shared so the error and anything else stating the figure agree; `None` is
/// "one of them did not say", which still leaves the plan's verdict — no route
/// fitted what they did offer — true to state.
///
/// **Room for every layer is not a route.** The figure counts each layer once,
/// on one computer holding it with room (`scheduler::layers_carried`), so it
/// can reach the whole model while no chain does: a 35B-A3B's holders held
/// pieces only a seven-hop chain crossing two continents could join, and the
/// refusal read "room for about 40 of its 40 layers" beside "not enough
/// memory" (2026-11-18). That case says where the room falls short instead.
pub fn describe_offered_room(offered_layers: Option<u32>, num_layers: u32) -> String {
    match offered_layers {
        Some(layers) if layers >= num_layers => format!(
            "the computers holding it have room for all {num_layers} of its layers between them, \
             but not in pieces one chain of them can run in turn"
        ),
        Some(layers) => format!(
            "the computers holding it have room for about {layers} of its {num_layers} layers \
             between them"
        ),
        None => format!(
            "the computers holding it do not have room for all {num_layers} of its layers \
             between them"
        ),
    }
}

/// One holder's room, as a short-of-memory refusal names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HolderRoom {
    /// "this computer", or the holder's node id as the dashboard shows it.
    pub holder: String,
    /// Layers of the model it holds.
    pub holds: u32,
    /// Layers it has room for; `None` where it did not say.
    pub room: Option<u32>,
    /// A worker of another model holds memory there that it does not give way
    /// yet (`NodeCandidate::room_held_by_other_models`, #479): room it may have
    /// again shortly.
    pub room_held_by_other_models: bool,
    /// It takes no work at all this minute but will again within minutes
    /// (#483 (b)): no candidate, so it offers nothing, and `room` is `Some(0)`.
    pub paused: Option<HolderPause>,
}

/// Why a connected holder takes no work now but will again within minutes, as
/// its capability says (`NodeCapability::inference_held_because`, written from
/// `PeerWorkHold::key`): its heat hold (#440, resumes `COOL_FOR` after it
/// cools) or an update's drain (#444, back after its restart). The other
/// reasons — a lost graphics stack, a stalled dispatcher, a metered connection
/// — last until someone acts, so they are no moment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HolderPause {
    Cooling,
    Updating,
}

impl HolderPause {
    /// The pause a capability's `inference_held_because` names, if it is one.
    pub fn of(held_because: Option<&str>) -> Option<Self> {
        use crate::daemon::host_heat::PeerWorkHold;
        let key = held_because?;
        if key
            == (PeerWorkHold::Heat {
                stops_running: false,
            })
            .key()
        {
            Some(Self::Cooling)
        } else if key == PeerWorkHold::Updating.key() {
            Some(Self::Updating)
        } else {
            None
        }
    }

    fn words(self) -> &'static str {
        match self {
            Self::Cooling => "is cooling down",
            Self::Updating => "is installing an update",
        }
    }
}

impl HolderRoom {
    /// Short of room for what it holds (or silent about it) WHILE another
    /// model's worker holds memory there — the holder's moment, not its size
    /// (#479). `router::report_after_a_replan` reports such a refusal as the
    /// holders declining, whose advice is to try again shortly.
    pub fn short_while_busy(&self) -> bool {
        self.room_held_by_other_models && self.room.is_none_or(|room| room < self.holds)
    }
}

/// Could the room the holders lack come back within minutes? Where a holder is
/// short while another model's worker holds its memory ([`HolderRoom::short_while_busy`],
/// #479), or the layers paused holders hold would close the gap
/// ([`HolderRoom::paused`], #483 (b)) — counted one-sided, at what they HOLD,
/// so a gap they could not close even back at work is still the swarm's size.
/// The one answer for both writers of [`SwarmError::SwarmShortOfMemory`]
/// (`scheduler::short_of_memory`'s caller and `router::report_after_a_replan`):
/// true makes it [`SwarmError::HoldersDeclined`], whose advice is to try again
/// shortly. Prior art: Kubernetes' FailedScheduling counts a not-ready node
/// apart from "Insufficient memory" and leaves the pod Pending to be retried.
pub fn room_short_for_a_moment(
    offered_layers: Option<u32>,
    num_layers: u32,
    holders: &[HolderRoom],
) -> bool {
    holders.iter().any(HolderRoom::short_while_busy)
        || paused_holders_would_close_the_gap(offered_layers, num_layers, holders)
}

/// The paused half of [`room_short_for_a_moment`]: some holder is paused and
/// the layers paused holders hold, beside what the others offered, reach the
/// model's. An unknown offer cannot rule it out.
pub fn paused_holders_would_close_the_gap(
    offered_layers: Option<u32>,
    num_layers: u32,
    holders: &[HolderRoom],
) -> bool {
    let paused: u32 = holders
        .iter()
        .filter(|h| h.paused.is_some())
        .map(|h| h.holds)
        .sum();
    paused > 0 && offered_layers.is_none_or(|layers| layers.saturating_add(paused) >= num_layers)
}

/// The paused holders' state in our words, for [`SwarmError::HoldersDeclined`]'s
/// reason: who, what it holds, and why it takes no work this minute. `None`
/// where no holder is paused.
pub fn describe_paused_holders(num_layers: u32, holders: &[HolderRoom]) -> Option<String> {
    let named: Vec<String> = holders
        .iter()
        .filter_map(|h| {
            h.paused.map(|pause| {
                format!(
                    "{} (holding {} of its {num_layers} layers) {} and takes no new work for a few minutes",
                    h.holder,
                    h.holds,
                    pause.words()
                )
            })
        })
        .collect();
    (!named.is_empty()).then(|| named.join("; "))
}

/// The holders [`describe_room_by_holder`] names before it says "and N more".
const HOLDERS_NAMED: usize = 4;

/// [`describe_offered_room`], then each holder's own room, the shortest first.
///
/// **A shortfall names the computer that is short** (field report 2026-10-31):
/// a 70B split refused for over an hour said only that "the computers holding
/// it do not have room for all 80 of its layers" — one holder had lost its
/// graphics card to a driver fault and was offering a fraction of what it
/// held, and nothing in the refusal said which one, or by how much.
pub fn describe_room_by_holder(
    offered_layers: Option<u32>,
    num_layers: u32,
    holders: &[HolderRoom],
) -> String {
    let mut text = describe_offered_room(offered_layers, num_layers);
    if holders.is_empty() {
        return text;
    }
    // Short first, by how short; then the ones that did not say; then the rest.
    let mut ordered: Vec<&HolderRoom> = holders.iter().collect();
    ordered.sort_by_key(|h| match h.room {
        Some(room) if room < h.holds => (0, u32::MAX - (h.holds - room)),
        None => (1, 0),
        Some(_) => (2, 0),
    });
    let named: Vec<String> = ordered
        .iter()
        .take(HOLDERS_NAMED)
        .map(|h| match (h.paused, h.room) {
            (Some(pause), _) => format!(
                "{} holds {} and {} — no work there for a few minutes",
                h.holder,
                h.holds,
                pause.words()
            ),
            (None, Some(room)) if room < h.holds => format!(
                "{} has room for {room} of the {} layers it holds",
                h.holder, h.holds
            ),
            (None, Some(_)) => format!("{} has room for all {} it holds", h.holder, h.holds),
            (None, None) => format!(
                "{} holds {} and did not say how much room it has",
                h.holder, h.holds
            ),
        })
        .collect();
    text.push_str(" — ");
    text.push_str(&named.join("; "));
    if ordered.len() > HOLDERS_NAMED {
        text.push_str(&format!("; and {} more", ordered.len() - HOLDERS_NAMED));
    }
    text
}

/// A prompt longer than the context ONE node serves for a model: how long the
/// conversation was when it was refused, and that node's limit.
///
/// **A property of the node, not of the request.** What a node serves is the
/// model's declared context capped by that node's own ceiling
/// (`inference.max_seq_len_override`, else the shipped default), so a machine
/// on the default refuses what another, raised to 65536, would run. Reading the
/// refusal as the caller's mistake is what made a coordinator give up on a
/// segment that had a standby (field report, 2026-09-25) — see
/// `pipeline::every_holder_would_refuse`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServedContextRefusal {
    /// Positions the conversation reached when the node refused it.
    pub tokens: usize,
    /// The longest conversation that node serves for this model.
    pub limit: usize,
}

/// The fixed half of [`longer_than_served`]'s wording, which
/// [`served_context_refusal`] reads back.
const SERVED_CONTEXT_OPENING: &str = "This conversation is ";
const SERVED_CONTEXT_MIDDLE: &str = " tokens, longer than the ";
const SERVED_CONTEXT_CLOSING: &str = " this model is currently set to serve.";

/// The refusal a node gives a prompt longer than the context it serves.
///
/// **The wording is wire format.** It crosses the worker IPC hop and the
/// network hop as text, and every release since v0.3.101 sends exactly this
/// opening sentence — so an older coordinator relays it unchanged and a newer
/// one recovers the numbers with [`served_context_refusal`]. Change it and a
/// peer on the old wording stops being recognised; the round-trip test and the
/// frozen v0.3.205 literal beside it fail first.
pub fn longer_than_served(tokens: usize, limit: usize) -> SwarmError {
    SwarmError::Validation(format!(
        "{SERVED_CONTEXT_OPENING}{tokens}{SERVED_CONTEXT_MIDDLE}{limit}{SERVED_CONTEXT_CLOSING} \
         Raise it in Settings → Advanced → max_seq_len_override (the model itself supports \
         more), or send a shorter prompt or a smaller max_tokens."
    ))
}

/// Recover a [`longer_than_served`] refusal from a message that crossed a
/// boundary as text — a peer's `LayerResult` error, a worker's reply, or a
/// `Validation` detail — or `None` if it is anything else.
///
/// The sibling of [`reclassify_flattened_error`] and held to the same rule: it
/// reads only a sentence this module WRITES, whose wording the constructor
/// above fixes and a test pins. The innermost occurrence wins, as there.
pub fn served_context_refusal(message: &str) -> Option<ServedContextRefusal> {
    // The whole-model path words it differently (`resolve_max_new_tokens`), and
    // its "limit" is the same thing: the window THAT worker loaded, which the
    // loader caps at the node's ceiling exactly as a segment's (the loaded
    // `max_seq_len`, never the GGUF's declared figure). It once read "the
    // model's limit" and was taken for one; it is the node's unless it equals
    // the model's, which only the reader holding the header can tell.
    if let Some(r) = whole_model_context_refusal(message) {
        return Some(r);
    }
    let start = message.rfind(SERVED_CONTEXT_OPENING)? + SERVED_CONTEXT_OPENING.len();
    let rest = &message[start..];
    let (tokens, rest) = rest.split_once(SERVED_CONTEXT_MIDDLE)?;
    let (limit, rest) = rest.split_once(' ')?;
    if !(String::from(" ") + rest).starts_with(SERVED_CONTEXT_CLOSING) {
        return None;
    }
    Some(ServedContextRefusal {
        tokens: tokens.trim().parse().ok()?,
        limit: limit.trim().parse().ok()?,
    })
}

/// The whole-model worker's two refusals (`model_worker::resolve_max_new_tokens`),
/// as every release since v0.3.183 sends them:
///
/// - `…too long for {model}: {prompt} tokens of prompt against a limit of {window}, …`
/// - `…too long for {model}: {prompt} tokens of prompt plus {asked} you asked to
///   reserve for the reply is {needed}, and the model's limit is {window}. …`
///
/// The conversation's length is the prompt in the first and the prompt plus the
/// reply the caller insisted on in the second — what another machine would
/// need room for. Anchored on the number before " tokens of prompt", because a
/// model id may itself contain ": ".
fn whole_model_context_refusal(message: &str) -> Option<ServedContextRefusal> {
    const OPENING: &str = "This conversation is too long for ";
    const PROMPT: &str = " tokens of prompt";
    let rest = &message[message.rfind(OPENING)? + OPENING.len()..];
    let at = rest.find(PROMPT)?;
    let prompt: usize = rest[..at].rsplit(' ').next()?.parse().ok()?;
    let tail = &rest[at + PROMPT.len()..];
    if let Some(after) = tail.strip_prefix(" against a limit of ") {
        return Some(ServedContextRefusal {
            tokens: prompt,
            limit: leading_number(after)?,
        });
    }
    let (_, after_needed) = tail.split_once(" for the reply is ")?;
    let (_, after_limit) = after_needed.split_once(" limit is ")?;
    Some(ServedContextRefusal {
        tokens: leading_number(after_needed)?,
        limit: leading_number(after_limit)?,
    })
}

fn leading_number(s: &str) -> Option<usize> {
    let end = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    s[..end].parse().ok()
}

#[cfg(test)]
mod missing_layer_span_tests {
    use super::*;

    /// The gap is described end-INCLUSIVE, and a single layer does not read as
    /// a range.
    ///
    /// A half-open range printed to a person is an off-by-one they have no way
    /// to check: told "layers 35-41" they fetch seven, told "layers 35-40" they
    /// fetch six, and only one of those is what is missing.
    #[test]
    fn a_missing_range_reads_the_way_an_operator_will_act_on_it() {
        assert_eq!(describe_missing_layers(7, 8), "layer 7");
        assert_eq!(describe_missing_layers(35, 41), "layers 35-40");
        // Degenerate and inverted inputs still say something true rather than
        // producing "layers 5-4".
        assert_eq!(describe_missing_layers(5, 5), "layer 5");
        assert_eq!(describe_missing_layers(5, 4), "layer 5");
    }

    /// What a node writes when a prompt is longer than it serves is read back
    /// with its numbers, from anywhere it may have been wrapped.
    #[test]
    fn a_served_context_refusal_survives_the_wire_with_its_numbers() {
        let err = longer_than_served(8560, 8192);
        assert!(matches!(err, SwarmError::Validation(_)));
        let want = Some(ServedContextRefusal {
            tokens: 8560,
            limit: 8192,
        });
        assert_eq!(served_context_refusal(&err.to_string()), want);
        // As a coordinator receives it: the worker's prefix, then the peer's.
        assert_eq!(
            served_context_refusal(&format!("Worker: {err}")),
            want,
            "wrapped once"
        );
        // Still the caller-facing class it always was.
        assert!(matches!(
            reclassify_flattened_error(&format!("Worker: {err}")),
            Some(SwarmError::Validation(_))
        ));
    }

    /// **Frozen: the refusal as a v0.3.205 peer actually sent it** (field
    /// report, 2026-09-25). Released peers keep sending this, so the reader must
    /// keep understanding it whatever the constructor says later.
    #[test]
    fn a_released_peers_context_refusal_is_still_recognised() {
        let from_v0_3_205 = "Worker: Validation error: This conversation is 8320 tokens, \
             longer than the 8192 this model is currently set to serve. Raise it in Settings → \
             Advanced → max_seq_len_override (the model itself supports more), or send a \
             shorter prompt or a smaller max_tokens.";
        assert_eq!(
            served_context_refusal(from_v0_3_205),
            Some(ServedContextRefusal {
                tokens: 8320,
                limit: 8192
            })
        );
    }

    /// **Frozen: the whole-model worker's two refusals as v0.3.183 → v0.3.206
    /// send them.** Their "limit" is the window that worker LOADED — capped at
    /// its node's ceiling like any segment's — so it is read exactly as the
    /// segment wording is, and the reader holding the header decides whether it
    /// was the model's own limit (#111's whole-model half).
    #[test]
    fn a_whole_model_peers_context_refusal_is_read_with_its_numbers() {
        let no_room = "Worker: Validation error: This conversation is too long for \
             qwen2.5-coder-7b-instruct-q4-k-m: 9000 tokens of prompt against a limit of \
             8192, which leaves no room for a reply. Shorten it by at least 808 tokens \
             (roughly 606 words), or start a new conversation.";
        assert_eq!(
            served_context_refusal(no_room),
            Some(ServedContextRefusal {
                tokens: 9000,
                limit: 8192
            })
        );
        // The caller named a reply budget: what another machine needs room for
        // is the prompt PLUS that budget. A model id with ": " in it must not
        // move the anchor.
        let explicit = "Validation error: This conversation is too long for org/m: v2: 8000 \
             tokens of prompt plus 400 you asked to reserve for the reply is 8400, and the \
             model's limit is 8192. Ask for at most 192 reply tokens, or shorten the \
             conversation.";
        assert_eq!(
            served_context_refusal(explicit),
            Some(ServedContextRefusal {
                tokens: 8400,
                limit: 8192
            })
        );
        // The worker's own constructor, so the frozen literals above cannot
        // drift from what is sent today without this failing too.
        let params = crate::types::SamplingParams {
            max_tokens: 400,
            max_tokens_explicit: true,
            ..Default::default()
        };
        let live = crate::inference::model_worker::resolve_max_new_tokens_for_test(
            8000, &params, 8192, "m",
        )
        .unwrap_err();
        assert_eq!(
            served_context_refusal(&live.to_string()),
            Some(ServedContextRefusal {
                tokens: 8400,
                limit: 8192
            })
        );
    }

    /// Other refusals are not this.
    #[test]
    fn other_refusals_are_not_read_as_a_served_context_limit() {
        for msg in [
            "Validation error: This conversation is too long for m: many tokens of prompt \
             against a limit of 4096.",
            "Validation error: This conversation is 12041 tokens, longer than the model's \
             limit of 8192",
            "Service unavailable: out of memory",
            "This conversation is many tokens, longer than the 8192 this model is currently \
             set to serve.",
        ] {
            assert_eq!(served_context_refusal(msg), None, "{msg}");
        }
    }

    /// The whole message a caller sees names the model and the span.
    #[test]
    fn the_error_names_the_model_and_the_missing_span() {
        let e = SwarmError::ModelIncompleteInSwarm {
            model_id: "qwen2.5-14b".into(),
            layer: 35,
            span: describe_missing_layers(35, 41),
        };
        let text = e.to_string();
        assert!(text.contains("qwen2.5-14b"), "{text}");
        assert!(
            text.contains("layers 35-40"),
            "the message must name the whole gap, not just where it starts: {text}"
        );
    }
}

/// Classify an error into (HTTP status, client-safe message, error type).
///
/// The single definition of what an error *is* to a caller. Extracted from
/// `ApiError::into_response` so the STREAMING paths can label an SSE error
/// frame with the same type the non-streaming sibling returns for the identical
/// failure.
///
/// They could not, so they hardcoded one: an over-long prompt came back as
/// `invalid_request_error` with a 400 when the client didn't stream, and as
/// `server_error` inside a 200 when it did — the same user mistake reported as
/// this server breaking (measured 2026-08-12). Anything that needs to name an
/// error to a client goes through here rather than choosing a type locally.
pub fn classify_error(err: &SwarmError) -> (StatusCode, String, &'static str) {
    match err {
        SwarmError::ModelNotAvailable(_) => {
            (StatusCode::NOT_FOUND, err.to_string(), "not_found_error")
        }
        SwarmError::NoModelLoaded => (
            StatusCode::SERVICE_UNAVAILABLE,
            err.to_string(),
            "server_error",
        ),
        SwarmError::InferenceTimeout(_) => {
            (StatusCode::GATEWAY_TIMEOUT, err.to_string(), "server_error")
        }
        SwarmError::InsufficientCredits { .. } => (
            StatusCode::PAYMENT_REQUIRED,
            err.to_string(),
            "insufficient_credits",
        ),
        SwarmError::NotImplemented(_) => (
            StatusCode::NOT_IMPLEMENTED,
            err.to_string(),
            "not_implemented_error",
        ),
        SwarmError::InsufficientCapacity(_)
        | SwarmError::ServiceUnavailable(_)
        // Same answer to a caller as its sibling above, on purpose: the
        // variant is a routing distinction, not a new thing to tell the user.
        | SwarmError::LocalMemoryUnavailable(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            err.to_string(),
            "server_error",
        ),
        SwarmError::PrivateModeUnavailable { .. } => (
            StatusCode::SERVICE_UNAVAILABLE,
            err.to_string(),
            "private_mode_error",
        ),
        // "Local network only" (#564): a policy refusal of its own, so a
        // client can tell the switch from a busy swarm or private mode.
        SwarmError::LocalNetworkOnlyUnavailable { .. } | SwarmError::NeedsTheInternet { .. } => (
            StatusCode::SERVICE_UNAVAILABLE,
            err.to_string(),
            "local_network_only",
        ),
        // A policy refusal about THIS computer (`swarm_use`): its own types,
        // as private mode's, so a client can tell "share more" and "update"
        // from a busy swarm.
        SwarmError::TooFewPartsToUseTheSwarm { .. } => (
            StatusCode::SERVICE_UNAVAILABLE,
            err.to_string(),
            "sharing_required_error",
        ),
        SwarmError::TooFarBehindToUseTheSwarm { .. } => (
            StatusCode::SERVICE_UNAVAILABLE,
            err.to_string(),
            "update_required_error",
        ),
        // Its own type: the owner's per-model choice, not private mode, and
        // the caller's fix is a different one (#251).
        SwarmError::KeptOnThisComputer { .. } => (
            StatusCode::SERVICE_UNAVAILABLE,
            err.to_string(),
            "kept_on_this_computer_error",
        ),
        // The same situation to a caller as the owner's setting, so the same
        // `error_type`; the variant differs only for the advice (#251 (2b)).
        SwarmError::RequestKeptOnThisComputer { .. } => (
            StatusCode::SERVICE_UNAVAILABLE,
            err.to_string(),
            "kept_on_this_computer_error",
        ),
        // The two ends of the same policy refusal, and deliberately the same
        // `error_type`: to a caller this is one situation — prompt privacy is
        // on and this node does not hold enough of the model to honour it. They
        // are separate VARIANTS because the piece to fetch differs, and the
        // hint has to name the right one.
        SwarmError::PromptPrivacyUnavailable { .. }
        | SwarmError::PromptPrivacyNeedsFinalShard { .. }
        | SwarmError::EmbeddingPrivacyUnavailable { .. } => (
            StatusCode::SERVICE_UNAVAILABLE,
            err.to_string(),
            "prompt_privacy_error",
        ),
        // The swarm is missing part of this model: "this server can't
        // serve", exactly like its sibling `InsufficientCapacity`. It
        // answered 500 until 2026-08-11, reporting a capacity shortfall as
        // a fault in the node the user is talking to.
        SwarmError::ModelIncompleteInSwarm { .. } | SwarmError::ModelPartialInSwarm { .. } => (
            StatusCode::SERVICE_UNAVAILABLE,
            err.to_string(),
            "server_error",
        ),
        // Its two siblings from #218: the holders are there, and either have
        // no room for the model or turned this request down. Still "this
        // server can't serve it", never a fault in the node or the request.
        SwarmError::SwarmShortOfMemory { .. } | SwarmError::HoldersDeclined { .. } => (
            StatusCode::SERVICE_UNAVAILABLE,
            err.to_string(),
            "server_error",
        ),
        SwarmError::VisionEncoderUnavailable(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            err.to_string(),
            "server_error",
        ),
        SwarmError::InsufficientDisk { .. } => (
            StatusCode::INSUFFICIENT_STORAGE,
            err.to_string(),
            "server_error",
        ),
        SwarmError::ShardIntegrity { .. } => (
            StatusCode::INTERNAL_SERVER_ERROR,
            err.to_string(),
            "server_error",
        ),
        SwarmError::ShardIncomplete { .. } => (
            StatusCode::SERVICE_UNAVAILABLE,
            err.to_string(),
            "service_unavailable",
        ),
        // This node cannot serve the model from its own files until they are
        // repaired — "this server can't serve", not a fault in our code.
        SwarmError::MixedModelCopy(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            err.to_string(),
            "server_error",
        ),
        SwarmError::PipelineError(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            err.to_string(),
            "server_error",
        ),
        // A peer going quiet is "this server couldn't serve it just now", not
        // a bug in this server — the 503 invites the retry that actually
        // helps (a fresh request usually routes to a different holder).
        SwarmError::PeerUnresponsive(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            err.to_string(),
            "server_error",
        ),
        // Same reasoning for a mid-pipeline holder failure with nobody free
        // to take the segment over.
        SwarmError::SegmentFailoverExhausted(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            err.to_string(),
            "server_error",
        ),
        // Answered by the coordinator re-sending the prompt from 0, so it does
        // not reach a caller; were it ever to, it is "this server could not
        // serve it just now".
        SwarmError::PromptCacheMiss(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            err.to_string(),
            "server_error",
        ),
        // The peer answered in full; the network lost part of it. 503 invites
        // the retry that helps, and a fresh request usually routes elsewhere.
        SwarmError::ReplyTruncated(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            err.to_string(),
            "server_error",
        ),
        SwarmError::Inference(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            err.to_string(),
            "server_error",
        ),
        SwarmError::ProviderError { status, ref body } => {
            let http_status = StatusCode::from_u16(*status).unwrap_or(StatusCode::BAD_GATEWAY);
            // Truncate provider body to avoid leaking upstream internals
            let safe_body: String = body.chars().take(512).collect();
            (
                http_status,
                format!("Provider error: {safe_body}"),
                "server_error",
            )
        }
        SwarmError::PeerNotFound(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            err.to_string(),
            "server_error",
        ),
        SwarmError::Unauthorized(_) => (
            StatusCode::UNAUTHORIZED,
            err.to_string(),
            "authentication_error",
        ),
        // 403, not 401: the caller IS authenticated. 401 tells them their
        // credentials were not accepted, which sends them off to re-check a key
        // that was fine all along.
        SwarmError::LocalOnly(_) => (StatusCode::FORBIDDEN, err.to_string(), "permission_error"),
        // SwarmError::Config is for daemon startup / config-file errors per
        // .claude/rules/arch-errors.md. If it surfaces in an HTTP response
        // path, the daemon has shipped misconfigured — that's a 500, not a
        // 400 (the user did not send invalid input).
        SwarmError::Config(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            err.to_string(),
            "server_error",
        ),
        // Only reachable when the conversation was ALREADY at the window, so no
        // token could be produced — the coordinator turns every other case into
        // a `length` finish. There the caller's conversation genuinely is too
        // long, which is what a 400 says, and it reads exactly as it did before
        // this variant existed.
        SwarmError::ContextWindowReached { .. }
        | SwarmError::InvalidNickname(_)
        | SwarmError::Validation(_)
        // The request asks this model for what it cannot do.
        | SwarmError::PicturesNotRead { .. }
        // A routing distinction only: when no other machine could serve the
        // length, the caller's conversation is too long for the swarm.
        | SwarmError::LongerThanPeerServes(_) => (
            StatusCode::BAD_REQUEST,
            err.to_string(),
            "invalid_request_error",
        ),
        // The request was read and run, and this model on this route does not
        // do what it asks. 422, which no client library retries by itself.
        SwarmError::ToolChoiceNotFollowed(_) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            err.to_string(),
            "invalid_request_error",
        ),
        SwarmError::ShardNotFound(_) => (StatusCode::NOT_FOUND, err.to_string(), "not_found_error"),
        SwarmError::NotFound(_) => (StatusCode::NOT_FOUND, err.to_string(), "not_found_error"),
        // Network upstream-unreachable: 502 + a distinct error_type so
        // SDK retry logic can distinguish 'try later' from a 500 bug.
        SwarmError::Network(_) => (StatusCode::BAD_GATEWAY, err.to_string(), "network_error"),
        _ => {
            // Return a generic message to avoid leaking internal paths, peer
            // errors, or DB details. The FULL error is still recorded — by
            // whoever logs this failure, from the original `SwarmError` rather
            // than from this genericised string.
            //
            // This arm used to `tracing::error!` here. That made the
            // classifier impure, and a classifier with a logging side effect
            // cannot be consulted by a logging path without emitting a line of
            // its own — which is exactly what `failure_log_level` below needs
            // to do.
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "An internal error occurred".to_string(),
                "server_error",
            )
        }
    }
}

/// How loudly a failure deserves to be recorded in **this node's** log.
///
/// The answer is already implied by the status `classify_error` picks, because
/// that status *is* the answer to "whose mistake was this". Deriving the level
/// from it, rather than choosing one per call site, is what keeps an operator's
/// log honest.
///
/// **Why this exists.** A caller's own too-long prompt was recorded as three
/// separate `ERROR` lines when the model happened to be peer-held, and one
/// `WARN` when it was local — the same user mistake, at a different severity,
/// depending on which machine held the model. A `501` for embeddings (a
/// deliberate, documented property of this build, answered with a helpful
/// message) was logged as `ERROR Server error`. `ERROR` in a log means "this
/// node is broken"; for a non-technical operator deciding whether to trust this
/// software, reporting their own typo that way is worse than saying nothing.
/// It is the logging-layer survivor of the class fixed at the HTTP surface in
/// gotchas #300-#305.
///
/// Driving it off the status keeps it in lockstep by construction: a new
/// `SwarmError` variant inherits a sensible level from the status it already
/// had to choose, with no second decision to forget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureLevel {
    /// Ours. A bug, or something genuinely broken on this node.
    Error,
    /// Real, but not a bug: a peer went quiet, an upstream provider failed,
    /// capacity ran out. Worth an operator's attention, not an alarm.
    Warn,
    /// Working as designed — the caller's own mistake, or a deliberate policy
    /// or build property. The response already told them; the log does not
    /// need to shout about it.
    Info,
}

/// Pick the log level for a failure. See [`FailureLevel`].
pub fn failure_log_level(err: &SwarmError) -> FailureLevel {
    let (status, _, _) = classify_error(err);

    // The caller's mistake. Their response said so; this node is fine. A
    // caller that left before the reply (`cancel::request_abandoned`) is
    // nobody's fault either, though its 503 shape reads as one.
    if status.is_client_error() || crate::inference::cancel::is_request_abandoned(err) {
        return FailureLevel::Info;
    }

    match status {
        // A deliberate property of this build, answered with a message that
        // says what to do instead. Not a fault.
        StatusCode::NOT_IMPLEMENTED => FailureLevel::Info,
        // Genuinely ours: `Internal`, `Config` reaching a request path,
        // `ShardIntegrity`, and the catch-all.
        StatusCode::INTERNAL_SERVER_ERROR => FailureLevel::Error,
        // Everything else in 5xx names an external party or a transient
        // condition: a silent peer, an exhausted failover, a provider outage,
        // a full disk. Real, but not this node malfunctioning.
        _ => FailureLevel::Warn,
    }
}

/// Record a failed request at the severity its cause deserves.
///
/// Takes the `SwarmError` first, then the ordinary `tracing` field/message
/// syntax. Use this instead of picking `error!` / `warn!` at the call site —
/// the level is not a call-site decision, for the reasons on [`FailureLevel`].
///
/// ```ignore
/// log_failure!(e, request_id = %id, model = %m, "inference failed");
/// ```
#[macro_export]
macro_rules! log_failure {
    ($err:expr, $($rest:tt)*) => {{
        $crate::log_at_level!($crate::error::failure_log_level($err), $($rest)*)
    }};
}

/// Emit a `tracing` event at an already-decided [`FailureLevel`].
///
/// [`log_failure!`] is the form to reach for, because it derives the level from
/// a `SwarmError` and so cannot be got wrong. This one exists for the surfaces
/// whose errors are **strings all the way down** and have their own predicate
/// for whose fault a failure was — the HuggingFace client is the case: it
/// returns `Result<_, String>`, and `probe_failure_is_user_fixable` is where
/// that surface decides. The point is still that ONE place decides and the call
/// site only reports.
#[macro_export]
macro_rules! log_at_level {
    ($level:expr, $($rest:tt)*) => {{
        match $level {
            $crate::error::FailureLevel::Error => tracing::error!($($rest)*),
            $crate::error::FailureLevel::Warn => tracing::warn!($($rest)*),
            $crate::error::FailureLevel::Info => tracing::info!($($rest)*),
        }
    }};
}

/// Describe a failure the way the API reports it: the `{"message", "type",
/// "param", "code"}` object, plus the hint when there is one.
///
/// **One builder, because there are now two readers.** A failed request carries
/// this under `"error"`; a read-only preview that finds nothing to show carries
/// the same object under `"reason"` and a 200, because a preview answering "no
/// route, and here is why" has answered rather than failed
/// (`api::admin_models::listing::pipeline_plan`). Built here so the two cannot
/// describe the same condition differently — the frontend reads both through
/// `utils.js::extractErrorMessage`, which needs `hint_key` present either way.
pub fn error_body(err: &SwarmError) -> serde_json::Value {
    let (_status, message, error_type) = classify_error(err);
    error_object(&message, error_type, error_hint_with_key(err))
}

/// [`error_body`] from its parts, for a failure that reached the answer
/// already classified: a stream refused before its first word is answered with
/// the status and object its non-streamed sibling would have had (#597), and
/// by then the typed error is a frame's fields.
pub fn error_object(
    message: &str,
    error_type: &str,
    hint: Option<(&str, &str)>,
) -> serde_json::Value {
    let mut error_obj = serde_json::json!({
        "message": message,
        "type": error_type,
        "param": null,
        "code": error_type
    });
    // `hint` stays exactly as it was — English prose, for API clients and
    // for anything that cannot translate. `hint_key` is additive: it is
    // what the dashboard looks up to show the same advice in the user's own
    // language, and what a client can branch on without matching prose.
    if let Some((key, hint_text)) = hint {
        error_obj["hint"] = serde_json::Value::String(hint_text.to_string());
        error_obj["hint_key"] = serde_json::Value::String(key.to_string());
    }
    error_obj
}

/// A failure answered as one: `status` and `{"error": object}`, the shape
/// [`ApiError`]'s response has (built by [`error_object`]).
pub fn failure_response(status: StatusCode, object: serde_json::Value) -> axum::response::Response {
    (status, Json(serde_json::json!({ "error": object }))).into_response()
}

impl IntoResponse for ApiError {
    fn into_response(self) -> axum::response::Response {
        let (status, _message, _error_type) = classify_error(&self.0);

        // Record every failure the API returns, at the severity its cause
        // deserves — see `FailureLevel`. Logs `self.0`, not `message`: the
        // catch-all genericises the message to keep internals out of the
        // response, so logging the message would record "An internal error
        // occurred" and throw away the only copy of what actually happened.
        crate::log_failure!(
            &self.0,
            status = status.as_u16(),
            error = %self.0,
            "API request failed"
        );

        failure_response(status, error_body(&self.0))
    }
}

/// Return an actionable hint for common error variants, as a stable
/// `(key, english)` pair.
///
/// These are user-facing — no curl commands or API paths.
///
/// **Why both, from one function.** These hints were the only user-facing text
/// in the product with no translation route at all: the dashboard ships 21
/// locales and every one of them showed these paragraphs in English. The key is
/// what lets the frontend translate them (`I18n.t("error_hint." + key)`, with
/// the English carried alongside as the fallback), and what an API client can
/// branch on instead of matching prose.
///
/// Returning the pair from a single match arm is deliberate. A separate
/// `error_hint_key` function would be a second decision to keep in step, and
/// this codebase's most-repeated defect is exactly that — one invariant
/// implemented per path. Here they cannot drift: only one place knows either.
pub fn error_hint_with_key(err: &SwarmError) -> Option<(&'static str, &'static str)> {
    match err {
        SwarmError::ModelNotAvailable(_) => Some((
            "model_not_available",
            "This model isn't available yet. Open the Models tab in the dashboard to browse \
             and download models, or wait for auto-manage to acquire it from the network.",
        )),
        SwarmError::NoModelLoaded => Some((
            "no_model_loaded",
            "No model is loaded yet. Go to the dashboard and select a model to download, \
             or connect to more peers so models can be served from the network.",
        )),
        SwarmError::InsufficientCredits { .. } => Some((
            "insufficient_credits",
            "Your credit balance is too low. Earn credits by hosting model shards \
             (happens automatically) or serving inference for other users. \
             Check your balance on the dashboard.",
        )),
        SwarmError::InsufficientCapacity(_) => Some((
            "insufficient_capacity",
            "Not enough peers have the shards needed for this model. \
             Try again later as more peers come online, or download the model \
             shards yourself from the Models tab.",
        )),
        SwarmError::InsufficientDisk { .. } => Some((
            "insufficient_disk",
            "Not enough disk space. Free up space or increase the storage limit \
             in Settings → Advanced → Max Disk.",
        )),
        SwarmError::Unauthorized(_) => Some((
            "unauthorized",
            "Authentication required. Your API key can be found on the dashboard \
             Settings page. Include it as a Bearer token in the Authorization header.",
        )),
        // Deliberately says nothing about API keys: the caller already has a
        // working one, and repeating the Unauthorized advice here is what sent
        // remote admins to re-copy a key that was never the problem.
        // Says why WITHOUT naming a mechanism: this covers replacing the
        // binary, downloading it, and shutting the node down, and "it writes to
        // that machine's disk" was false for the last one.
        SwarmError::LocalOnly(_) => Some((
            "local_only",
            "This one has to be done on the computer that is running SwarmLLM, \
             because it acts on that machine itself. Open the dashboard there \
             and try again — your API key is fine.",
        )),
        SwarmError::PeerNotFound(_) => Some((
            "peer_not_found",
            "That peer is offline or unreachable. Check your internet connection \
             and try again later.",
        )),
        SwarmError::ShardIntegrity { .. } => Some((
            "shard_integrity",
            "A model file was corrupted and will be re-downloaded automatically. \
             This is usually caused by an interrupted download — try again in a moment.",
        )),
        SwarmError::ShardIncomplete { .. } => Some((
            "shard_incomplete",
            "A model file did not download completely and will be fetched again \
             automatically. This usually means the connection dropped part-way.",
        )),
        // Retrying cannot help until the files are repaired, so this says what
        // repairs them and what to do if that does not happen.
        SwarmError::MixedModelCopy(_) => Some((
            "mixed_model_copy",
            "This computer's copy of the model is mixed up: part of it comes from a \
             different version of the model file than the rest, so it can't be used \
             until it is repaired. SwarmLLM repairs it by itself within a few minutes \
             when it can reach HuggingFace. If it stays like this, delete the model \
             and download it again.",
        )),
        // The remaining pipeline failures are a mix of transient and permanent
        // causes, and we do not know which this one is. The old wording picked
        // the transient reading and stated it as fact — "a peer went offline …
        // try again" — so every permanent cause sent the user round a loop with
        // no exit. Say what is known, offer both branches, promise neither.
        SwarmError::PipelineError(_) => Some((
            "pipeline_generic",
            "The route to run this model couldn't be put together. If a peer dropped out \
             this will fix itself — try once more. If it fails the same way again, the \
             model is missing a part: download it from the model's card on the \
             Dashboard, or pick a model marked as ready in the dashboard.",
        )),
        // Unlike `PipelineError`, this one is KNOWN to be transient — a peer
        // took the work and went silent — so the hint can promise the retry
        // branch without hedging.
        // Deliberately does NOT assert that the peer went offline. A tester
        // reported this exact hint for a machine that was up and had answered
        // immediately, twice, with a precise reason — its reply was lost on the
        // way, and the terminal frame carrying it is a single unacknowledged
        // send just like every content token. Naming a cause we cannot observe
        // sends people to check the wrong thing.
        SwarmError::PeerUnresponsive(_) => Some((
            "peer_unresponsive",
            "Another computer in the swarm took this request and no reply \
             arrived in time. It may have gone offline, or its answer may have \
             been lost on the way. Try again: a new request is usually routed \
             to a different machine.",
        )),
        SwarmError::ReplyTruncated(_) => Some((
            "reply_truncated",
            "Part of the answer was lost travelling back from the computer that \
             produced it, so what arrived was incomplete and has not been shown \
             as if it were the whole reply. Try again: a new request is usually \
             routed to a different machine.",
        )),
        SwarmError::SegmentFailoverExhausted(_) => Some((
            "segment_failover_exhausted",
            // Deliberately does NOT promise that retrying works. Where the
            // failed node is the only reachable holder, a retry rebuilds the
            // SAME route and fails identically. Measured on the live swarm
            // 2026-08-25: six consecutive retries over about an hour, against a
            // hint that said "usually momentary — try again". Advice that cannot
            // work is the trap gotcha #295 exists for, so this says what would
            // actually change the outcome.
            //
            // The CAUSE clause is deliberately general, because this variant now
            // carries two of them: no machine was free, and — since 2026-09-09 —
            // a machine was free but could not continue a reply already under
            // way, holding none of its conversation state. Both get the same
            // next step, which is why they share a variant; naming only the
            // first would send an operator hunting for capacity they already
            // have.
            "A computer running part of this model stopped responding, and the \
             answer could not be continued on another machine. Retrying may \
             work if it was a brief hiccup — but if it keeps failing, this model \
             is being held by too few machines right now. Pick a model the \
             dashboard marks as ready, or download this one's parts from its card \
             on the Dashboard so it no longer depends on them.",
        )),
        // Waiting cannot help, and the hint must say so — the opposite of
        // `model_incomplete_in_swarm`, which is why these are two variants.
        SwarmError::ModelPartialInSwarm { .. } => Some((
            "model_partial_in_swarm",
            "No computer has held the rest of this model recently, so waiting is unlikely \
             to help. Pick a complete copy of the same model if the dashboard lists one as \
             ready, or download its missing parts from the model's card on the Dashboard.",
        )),
        SwarmError::ModelIncompleteInSwarm { .. } => Some((
            "model_incomplete_in_swarm",
            "Part of this model isn't on any machine that's reachable right now. If a peer \
             just dropped out this may fix itself shortly. Otherwise download its missing \
             parts from the model's card on the Dashboard, or pick a model the dashboard \
             marks as ready.",
        )),
        // Retrying cannot help, and the hint must say so — the opposite of
        // `holders_declined` below, which is why these are two variants.
        SwarmError::SwarmShortOfMemory { .. } => Some((
            "swarm_short_of_memory",
            "This model needs more memory than the computers holding it can set aside, so \
             trying again won't help. Pick a smaller model, or wait until a computer with \
             more memory holds this one. If one of them is yours, closing other programs on \
             it helps, and so does raising its Contribution Level in Settings if it isn't at \
             Maximum yet.",
        )),
        SwarmError::HoldersDeclined { .. } => Some((
            "holders_declined",
            "The computers holding this part of the model are online but couldn't take the \
             request — usually because they are busy running other models and are short of \
             memory for now. Try again in a few minutes, or pick another model.",
        )),
        // Raised when no holder of the model in scope has its image reader, so
        // the picture cannot be read. It used to be swallowed and the model
        // answered without the picture (#115 (2)).
        SwarmError::VisionEncoderUnavailable(_) => Some((
            "vision_encoder_unavailable",
            "This model can read pictures, but no computer you can reach now has the part of it \
             that does. If this computer is downloading that part, try again in a few minutes. \
             Or send the message without the picture.",
        )),
        SwarmError::ToolChoiceNotFollowed(_) => Some((
            "tool_choice_not_followed",
            "The model used a different tool from the one this request requires, and sending the \
             same request again usually ends the same way. Pick a model that one computer can run \
             whole — its reply is then held to the tool you ask for — or a model made for tools.",
        )),
        SwarmError::PicturesNotRead { .. } => Some((
            "pictures_not_read",
            "This model answers text only, so trying again won't help. Send the message without \
             the picture, or choose a model marked with a camera in the model list.",
        )),
        SwarmError::PromptPrivacyUnavailable { .. } => Some((
            "prompt_privacy_unavailable",
            "“Start and finish on this computer” is on for this model, and that needs \
             the model's first part stored here — which it isn't. Either click “Get the \
             missing parts” on the model's card in the Dashboard (or run \
             `swarmllm privacy <name>`), or turn the setting off there to let the swarm \
             run it. Retrying as-is won't help.",
        )),
        // The sibling, naming the other end. Same shape and same two ways out,
        // because it is the same setting refusing for the same reason — what
        // must differ is WHICH part it sends the reader after.
        SwarmError::PromptPrivacyNeedsFinalShard { .. } => Some((
            "prompt_privacy_needs_final_shard",
            "“Start and finish on this computer” is on for this model, and that needs \
             the model's last part stored here — which it isn't. Either click “Get the \
             missing parts” on the model's card in the Dashboard (or run \
             `swarmllm privacy <name>`), or turn the setting off there to let the swarm \
             run it. Retrying as-is won't help.",
        )),
        // A different setting, set in a different place: the way out names it.
        SwarmError::EmbeddingPrivacyUnavailable { .. } => Some((
            "embedding_privacy_unavailable",
            "The local_embedding_privacy setting in config.toml is on: this computer \
             prepares every prompt itself and sends it no other way. For this model it \
             can't — it doesn't hold the model's first part, or the computer chosen to run \
             the first layers is on an older SwarmLLM. Run `swarmllm privacy <name>` to \
             download the model's first and last parts, or set \
             local_embedding_privacy = false in config.toml to let another computer start \
             the reply.",
        )),
        // The only refusal that had no hint, and its message is the least
        // readable of them: "missing shards: [0, 1, 2, 3]" tells a non-technical
        // user nothing, and nothing else on screen says what to do about it.
        //
        // Turning private mode off is deliberately listed LAST and with its
        // consequence stated. It is the quickest way to make the error go away
        // and the only one that changes where the user's prompts travel, so
        // offering it casually would trade someone's privacy for convenience
        // without telling them.
        // The way out is named in the order that keeps the request here:
        // fetch the rest of the model to this computer first; turning the
        // setting off — which lets other computers run it — last, with that
        // consequence said.
        SwarmError::KeptOnThisComputer { .. } => Some((
            "kept_on_this_computer",
            "“Keep on this computer” is on for this model, so its requests run only here — and \
             this computer can't run this one on its own: it doesn't have all of the model (or, \
             for a picture, the part that reads images). Download the rest from the model's card \
             on the Dashboard, or turn the setting off with the ⚙ button on that card — but then \
             other people's computers can run your requests. Retrying as-is won't help.",
        )),
        // The request's own instruction: the way out that keeps it here first
        // (fetch the rest of the model), dropping the instruction last, with
        // what that lets happen said.
        SwarmError::RequestKeptOnThisComputer { .. } => Some((
            "kept_on_this_computer_by_request",
            "This request asked to stay on this computer, and this computer can't run it on its \
             own: it doesn't have all of the model (or, for a picture, the part that reads \
             images). Download the rest from the model's card on the Dashboard, or send the \
             request without that instruction (the X-SwarmLLM-Keep-On-This-Computer header or the \
             \"swarmllm\" field) — but then other people's computers can run it. Retrying \
             as-is won't help.",
        )),
        SwarmError::PrivateModeUnavailable { .. } => Some((
            "private_mode_unavailable",
            "Private mode keeps your prompts on your own devices and your local network, \
             and none of those computers has all of this model. Either download it here from the model's card on the \
             Dashboard, or add the device that has it to your pool. You can also turn private mode off on the My Devices page \
             — but then your prompts can be sent to other people's machines to run.",
        )),
        SwarmError::LocalNetworkOnlyUnavailable { .. } => Some((
            "local_network_only_unavailable",
            "Local network only is on, so this computer uses only computers on your own network, and \
             none of them has all of this model. Turn Local network only off on the Dashboard's \
             network panel to use the whole swarm, or to download the model to this computer. \
             Retrying as-is won't help.",
        )),
        SwarmError::NeedsTheInternet { .. } => Some((
            "needs_the_internet",
            "Local network only is on, so this computer doesn't use the internet: not cloud \
             providers, not update checks. Turn Local network only off on the Dashboard's network \
             panel to use them again. Retrying as-is won't help.",
        )),
        SwarmError::TooFewPartsToUseTheSwarm { .. } => Some((
            "too_few_parts_to_use_the_swarm",
            "The swarm runs on what its computers share: other computers run your requests once \
             this computer holds 2 model parts. With Auto-Download Models on (the default) and \
             room on disk, it fetches them by itself — about a minute on a fast connection, \
             longer on a slow one — so try again then. If Auto-Download Models is off, turn it \
             on in Settings. Models this computer holds whole still run here.",
        )),
        SwarmError::TooFarBehindToUseTheSwarm { .. } => Some((
            "too_far_behind_to_use_the_swarm",
            "Other computers run requests only for computers on a recent release. Update this \
             computer (Apply & Restart on the update notice), or set Software updates to install \
             automatically in Settings. Models this computer holds whole still run here. Retrying \
             as-is won't help.",
        )),
        SwarmError::InferenceTimeout(_) => Some((
            "inference_timeout",
            "The request took too long. Try a shorter prompt, reduce the max tokens, \
             or wait for a less busy time.",
        )),
        SwarmError::Config(_) => Some((
            "config",
            "There's a configuration issue. Check Settings in the dashboard \
             or review your config.toml file.",
        )),
        SwarmError::ProviderError { status, ref body } => {
            let lower = body.to_lowercase();
            let is_quota = *status == 402
                || *status == 429
                || lower.contains("quota")
                || lower.contains("billing")
                || lower.contains("insufficient")
                || lower.contains("balance")
                || lower.contains("exceeded")
                || lower.contains("limit")
                || lower.contains("credits")
                || lower.contains("payment");
            if is_quota {
                Some((
                    "provider_quota",
                    "Your cloud provider credits may be exhausted or rate-limited. \
                     Top up your account on the provider's website, switch to a free-tier provider \
                     (DeepSeek, Groq, NVIDIA NIM), or use a local swarm model instead.",
                ))
            } else if *status == 401 || *status == 403 {
                Some((
                    "provider_auth",
                    "Your API key appears to be invalid or revoked. \
                     Update it in Settings → Cloud Providers.",
                ))
            } else {
                Some((
                    "provider_generic",
                    "The cloud provider returned an error. Try again, \
                     switch to a different model, or use a local swarm model.",
                ))
            }
        }
        _ => None,
    }
}

/// The English hint text alone. Prefer [`error_hint_with_key`] where the key is
/// useful (the HTTP envelope carries it so the dashboard can translate).
pub fn error_hint(err: &SwarmError) -> Option<&'static str> {
    error_hint_with_key(err).map(|(_, text)| text)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A paused holder is read from the same keys a capability is written with
    /// (`PeerWorkHold::key`): heat and an update's drain are moments, a metered
    /// connection is not; unknown words and no reason are none.
    #[test]
    fn a_holders_pause_is_read_from_the_key_its_capability_carries() {
        use crate::daemon::host_heat::PeerWorkHold;
        for stops_running in [false, true] {
            assert_eq!(
                HolderPause::of(Some(PeerWorkHold::Heat { stops_running }.key())),
                Some(HolderPause::Cooling)
            );
        }
        assert_eq!(
            HolderPause::of(Some(PeerWorkHold::Updating.key())),
            Some(HolderPause::Updating)
        );
        for other in [
            Some(PeerWorkHold::Metered.key()),
            Some("graphics_gone"),
            Some("stalled"),
            None,
        ] {
            assert_eq!(HolderPause::of(other), None, "{other:?}");
        }
    }

    /// Counted one-sided, at what the paused holders HOLD: a gap they could
    /// close is a moment, one they could not is the swarm's size, and an
    /// offer nobody stated cannot rule the moment out.
    #[test]
    fn paused_holders_close_the_gap_only_with_the_layers_they_hold() {
        let room = |holds, paused| HolderRoom {
            holder: "h".into(),
            holds,
            room: Some(0),
            room_held_by_other_models: false,
            paused,
        };
        let cooling = Some(HolderPause::Cooling);
        assert!(paused_holders_would_close_the_gap(
            Some(40),
            80,
            &[room(40, cooling)]
        ));
        assert!(!paused_holders_would_close_the_gap(
            Some(40),
            80,
            &[room(39, cooling)]
        ));
        assert!(paused_holders_would_close_the_gap(
            None,
            80,
            &[room(1, cooling)]
        ));
        assert!(!paused_holders_would_close_the_gap(
            Some(40),
            80,
            &[room(80, None)]
        ));
        assert!(room_short_for_a_moment(Some(40), 80, &[room(40, cooling)]));
        assert!(
            describe_paused_holders(80, &[room(40, None)]).is_none(),
            "nobody paused, nothing to say"
        );
        let named = describe_room_by_holder(Some(40), 80, &[room(20, cooling)]);
        assert!(named.contains("h holds 20 and is cooling down"), "{named}");
    }

    #[test]
    fn hint_for_model_not_available() {
        let err = SwarmError::ModelNotAvailable(ModelId("test-model".into()));
        assert!(error_hint(&err).unwrap().contains("Models tab"));
    }

    /// Every hint key must be distinct. Two variants sharing one key would show
    /// the wrong translated advice for one of them while the English stayed
    /// right — a divergence visible only to users not reading English, which is
    /// the group this whole mechanism exists for.
    #[test]
    fn hint_keys_are_unique() {
        let samples: Vec<SwarmError> = vec![
            SwarmError::ModelNotAvailable(ModelId("m".into())),
            SwarmError::NoModelLoaded,
            SwarmError::InsufficientCredits {
                balance: 0,
                required: 1,
            },
            SwarmError::InsufficientCapacity(ModelId("m".into())),
            SwarmError::InsufficientDisk {
                need_mb: 1,
                have_mb: 0,
            },
            SwarmError::Unauthorized("x".into()),
            SwarmError::LocalOnly("x".into()),
            SwarmError::PeerNotFound(NodeId([0u8; 32])),
            SwarmError::ShardIntegrity {
                expected: "a".into(),
                actual: "b".into(),
            },
            SwarmError::ShardIncomplete {
                expected_bytes: 2,
                actual_bytes: 1,
            },
            SwarmError::PipelineError("something else".into()),
            SwarmError::PeerUnresponsive("x".into()),
            SwarmError::SegmentFailoverExhausted("x".into()),
            SwarmError::ModelIncompleteInSwarm {
                model_id: "m".to_string(),
                layer: 3,
                span: crate::error::describe_missing_layers(3, 3 + 1),
            },
            SwarmError::ModelPartialInSwarm {
                model_id: "m".to_string(),
                span: crate::error::describe_missing_layers(3, 3 + 1),
                reachable: 1,
                total: 2,
                complete_copy: String::new(),
            },
            SwarmError::SwarmShortOfMemory {
                model_id: "m".into(),
                room: crate::error::describe_offered_room(Some(17), 48),
                other_build: String::new(),
            },
            SwarmError::HoldersDeclined {
                model_id: "m".into(),
                reason: "short by 330 MB".into(),
                other_build: String::new(),
            },
            SwarmError::PromptPrivacyUnavailable {
                model_id: "m".into(),
            },
            SwarmError::EmbeddingPrivacyUnavailable {
                model_id: "m".into(),
            },
            SwarmError::KeptOnThisComputer {
                model_id: "m".into(),
                missing_shards: vec![],
            },
            SwarmError::RequestKeptOnThisComputer {
                model_id: "m".into(),
                missing_shards: vec![],
            },
            SwarmError::PrivateModeUnavailable {
                model_id: "m".into(),
                missing_shards: vec![0],
            },
            SwarmError::LocalNetworkOnlyUnavailable {
                model_id: "m".into(),
                missing_shards: vec![0],
            },
            SwarmError::NeedsTheInternet { what: "m".into() },
            SwarmError::InferenceTimeout(1),
            SwarmError::Config("x".into()),
            SwarmError::ProviderError {
                status: 429,
                body: "quota".into(),
            },
            SwarmError::ProviderError {
                status: 401,
                body: "bad key".into(),
            },
            SwarmError::ProviderError {
                status: 500,
                body: "boom".into(),
            },
        ];

        let mut seen = std::collections::HashSet::new();
        for err in &samples {
            let (key, text) = error_hint_with_key(err)
                .unwrap_or_else(|| panic!("every sampled variant has a hint: {err}"));
            assert!(
                seen.insert(key),
                "duplicate hint key {key:?} — two variants would share one translation"
            );
            assert!(
                !key.is_empty() && key.chars().all(|c| c.is_ascii_lowercase() || c == '_'),
                "hint keys are lower_snake_case i18n identifiers, got {key:?}"
            );
            assert!(!text.is_empty(), "hint {key:?} has no English text");
        }
        assert_eq!(seen.len(), samples.len());
    }

    /// A new install is refused this until its first parts land, about a
    /// minute with Auto-Download Models on (the default, 2026-12-21). Its hint
    /// once said "Retrying as-is won't help" — the one thing that does help
    /// on a default install — and the dashboard shows en.json's copy of it.
    #[test]
    fn a_computer_short_of_parts_is_told_a_retry_will_work_once_they_land() {
        let err = SwarmError::TooFewPartsToUseTheSwarm {
            model_id: "m".into(),
            parts_held: 0,
        };
        let (key, hint) = error_hint_with_key(&err).expect("a hint");
        assert!(hint.contains("try again"), "{hint}");
        assert!(!hint.contains("won't help"), "{hint}");
        assert!(hint.contains("Auto-Download Models is off"), "{hint}");
        let en: serde_json::Value =
            serde_json::from_str(include_str!("../frontend/i18n/en.json")).expect("en.json parses");
        assert_eq!(
            en[format!("error_hint.{key}")].as_str(),
            Some(hint),
            "the dashboard shows en.json's copy"
        );
    }

    /// `error_hint` must stay a view of `error_hint_with_key`, never a second
    /// copy of the text.
    #[test]
    fn the_english_hint_comes_from_the_keyed_one() {
        let err = SwarmError::NoModelLoaded;
        assert_eq!(error_hint(&err), error_hint_with_key(&err).map(|(_, t)| t));
    }

    /// A caller's own mistake is not this node breaking, and the log must not
    /// say it is.
    ///
    /// The over-long prompt is the measured case (2026-08-17, live v0.3.99
    /// node): it produced three `ERROR` lines when the model happened to be
    /// peer-held and one `WARN` when it was local — the same user typo, at a
    /// different severity, decided by which machine held the model.
    #[test]
    fn a_callers_mistake_is_not_logged_as_this_node_failing() {
        for err in [
            SwarmError::Validation("conversation is too long".into()),
            SwarmError::InvalidNickname("bad".into()),
            SwarmError::ModelNotAvailable(ModelId("nope".into())),
            SwarmError::NotFound("nope".into()),
            SwarmError::Unauthorized("no key".into()),
            SwarmError::LocalOnly("loopback only".into()),
        ] {
            assert_eq!(
                failure_log_level(&err),
                FailureLevel::Info,
                "a 4xx is the caller's mistake, not an error on this node: {err}"
            );
        }
    }

    /// A deliberate property of this build, answered with a message saying what
    /// to do instead, logged as `ERROR Server error` on the live node.
    #[test]
    fn a_deliberate_refusal_is_not_an_error() {
        assert_eq!(
            failure_log_level(&SwarmError::NotImplemented("no embeddings".into())),
            FailureLevel::Info,
        );
        // Policy refusals are configuration doing its job, not a fault. They
        // are 503s, so they land on the Warn arm rather than Info — still not
        // ERROR, which is the property that matters here.
        for err in [
            SwarmError::PrivateModeUnavailable {
                model_id: "m".to_string(),
                missing_shards: vec![],
            },
            SwarmError::LocalNetworkOnlyUnavailable {
                model_id: "m".to_string(),
                missing_shards: vec![],
            },
            SwarmError::NeedsTheInternet {
                what: "m".to_string(),
            },
            SwarmError::PromptPrivacyUnavailable {
                model_id: "m".to_string(),
            },
            SwarmError::EmbeddingPrivacyUnavailable {
                model_id: "m".to_string(),
            },
            SwarmError::KeptOnThisComputer {
                model_id: "m".to_string(),
                missing_shards: vec![],
            },
            SwarmError::RequestKeptOnThisComputer {
                model_id: "m".to_string(),
                missing_shards: vec![],
            },
        ] {
            assert_ne!(failure_log_level(&err), FailureLevel::Error, "{err}");
        }
    }

    /// The converse: our own bugs must still be loud. A rule that only ever
    /// quietens things would "fix" this by hiding real faults.
    #[test]
    fn our_own_faults_are_still_errors() {
        for err in [
            SwarmError::Internal("bug".into()),
            SwarmError::Config("misconfigured".into()),
            SwarmError::Inference("worker blew up".into()),
        ] {
            assert_eq!(failure_log_level(&err), FailureLevel::Error, "{err}");
        }
    }

    /// Room for every layer that no chain lines up is told as that — never as
    /// "room for about 40 of its 40 layers" beside "not enough memory" (the
    /// 35B-A3B's re-plan, 2026-11-18) — and a real shortfall keeps its figure.
    #[test]
    fn room_for_every_layer_is_not_told_as_a_shortfall_figure() {
        let whole = describe_offered_room(Some(40), 40);
        assert!(!whole.contains("about 40 of its 40"), "{whole}");
        assert!(whole.contains("room for all 40 of its layers"), "{whole}");
        assert!(whole.contains("one chain"), "{whole}");
        let short = describe_offered_room(Some(17), 48);
        assert!(
            short.contains("room for about 17 of its 48 layers"),
            "{short}"
        );
    }

    /// A peer going quiet is real and worth seeing, but it is not this node
    /// malfunctioning — it must sit between the two.
    #[test]
    fn someone_elses_fault_is_a_warning_not_an_error() {
        for err in [
            SwarmError::PeerUnresponsive("peer never acknowledged".into()),
            SwarmError::SegmentFailoverExhausted("no standby".into()),
            SwarmError::Network("upstream unreachable".into()),
            SwarmError::ServiceUnavailable("worker restarting".into()),
            SwarmError::SwarmShortOfMemory {
                model_id: "m".into(),
                room: describe_offered_room(None, 48),
                other_build: String::new(),
            },
            SwarmError::HoldersDeclined {
                model_id: "m".into(),
                reason: "busy".into(),
                other_build: String::new(),
            },
        ] {
            assert_eq!(failure_log_level(&err), FailureLevel::Warn, "{err}");
        }
    }

    /// A reader who pressed Stop is no fault of this node's, though the
    /// abandoned request's error has the 503 shape of one (field report
    /// 2026-10-15). Any other `ServiceUnavailable` stays a warning, above.
    #[test]
    fn a_request_its_reader_left_is_logged_as_information() {
        assert_eq!(
            failure_log_level(&crate::inference::cancel::request_abandoned()),
            FailureLevel::Info
        );
    }

    /// `failure_log_level` consults `classify_error`, so the classifier must be
    /// pure. It used to `tracing::error!` from its catch-all arm, which would
    /// make merely *asking* what level to use emit an ERROR line of its own —
    /// the precise thing this change removes.
    ///
    /// Asserted behaviourally, by counting emitted events, rather than by
    /// scanning the source for `tracing::` — the first cut did the latter and
    /// tripped over the comment that explains the removal.
    #[test]
    fn classifying_an_error_does_not_log() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        #[derive(Clone)]
        struct Counter(Arc<AtomicUsize>);

        impl tracing::subscriber::Subscriber for Counter {
            fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
                true
            }
            fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::Id {
                tracing::Id::from_u64(1)
            }
            fn record(&self, _: &tracing::Id, _: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _: &tracing::Id, _: &tracing::Id) {}
            fn event(&self, _: &tracing::Event<'_>) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
            fn enter(&self, _: &tracing::Id) {}
            fn exit(&self, _: &tracing::Id) {}
        }

        let count = Arc::new(AtomicUsize::new(0));
        let sub = Counter(count.clone());

        crate::test_log::capture(sub, || {
            // The catch-all arm — the one that used to log — plus a couple of
            // ordinary variants for good measure.
            let _ = classify_error(&SwarmError::InvalidSignature);
            let _ = classify_error(&SwarmError::Validation("too long".into()));
            let _ = classify_error(&SwarmError::Internal("bug".into()));
            // And the level helper itself, which is the actual caller at risk.
            let _ = failure_log_level(&SwarmError::InvalidSignature);
        });

        assert_eq!(
            count.load(Ordering::SeqCst),
            0,
            "classify_error must stay free of logging side effects — a logging \
             path has to be able to call it without emitting a line of its own"
        );
    }

    /// The caller's own mistake must never be reported as this server failing.
    ///
    /// The streaming encoders could not reach this classification, so they
    /// hardcoded `server_error` for every failure: an over-long prompt was a
    /// `400 invalid_request_error` when the client did not stream and a
    /// `server_error` when it did (measured on the released v0.3.95 binary,
    /// 2026-08-12). Both now read the type from here, so the two surfaces agree
    /// by construction — this test pins the classification they share.
    #[test]
    fn a_users_own_input_error_is_never_classified_as_a_server_fault() {
        for err in [
            SwarmError::Validation("This conversation is too long".into()),
            SwarmError::InvalidNickname("bad".into()),
        ] {
            let (status, _msg, error_type) = classify_error(&err);
            assert_eq!(status, StatusCode::BAD_REQUEST, "{err}");
            assert_eq!(error_type, "invalid_request_error", "{err}");
            assert!(
                !status.is_server_error(),
                "a caller-fixable error must not be a 5xx: {err}"
            );
        }
    }

    /// A peer's diagnosis of the CALLER's mistake must not arrive as a server
    /// fault.
    ///
    /// `SwarmError` survives neither the worker hop nor the network hop. Only
    /// the worker one recovered the class, so an over-long prompt sent to a
    /// model held by peers came back `500 server_error` while the identical
    /// request on a local model came back `400 invalid_request_error`
    /// (measured 2026-08-12). It also charged the peer, which had done nothing
    /// wrong — `failure_is_penalty_worthy` exempts `Validation` but never saw
    /// one, because the class had already been flattened to `Inference`.
    #[test]
    fn a_peers_diagnosis_of_the_callers_mistake_survives_the_wire() {
        let from_peer = "Inference error: Validation error: This conversation is too long \
                         for qwen2.5-0.5b-instruct-fp16: 9020 tokens of prompt plus 20 \
                         reserved for the reply is 9040, and the model's limit is 4096.";
        let recovered = reclassify_flattened_error(from_peer).expect("class must be recovered");
        let (status, _msg, error_type) = classify_error(&recovered);
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error_type, "invalid_request_error");
        assert!(
            matches!(recovered, SwarmError::Validation(ref d) if d.starts_with("This conversation"))
        );
    }

    /// A genuine fault must NOT be laundered into something caller-fixable —
    /// that would hide a real bug behind a 400 and stop it being retried.
    #[test]
    fn an_ordinary_failure_is_left_as_a_server_fault() {
        for msg in [
            "Inference error: tensor shape mismatch",
            "CUDA out of memory",
            "Validation error: ",
        ] {
            assert!(
                reclassify_flattened_error(msg).is_none(),
                "{msg:?} must not be reclassified"
            );
        }
    }

    /// A permanent capability gap must not wear a "try again later" status.
    ///
    /// Embeddings returned `503 server_error` for something no amount of
    /// waiting can fix — inference runs in worker subprocesses in every
    /// supported configuration — so a client with retry-on-5xx re-sends it
    /// forever and monitoring reads a missing feature as this node being
    /// unwell (measured 2026-08-15). 501 is the honest status, and it is the
    /// same lesson as #295 expressed in the status rather than the hint.
    #[test]
    fn an_unimplemented_feature_is_501_not_a_retryable_503() {
        let err = SwarmError::NotImplemented("no embeddings in this build".into());
        let (status, _msg, error_type) = classify_error(&err);
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        assert_eq!(error_type, "not_implemented_error");
        assert_ne!(
            status,
            StatusCode::SERVICE_UNAVAILABLE,
            "503 invites a retry that can never succeed"
        );
        // And it must never be blamed on a peer.
        assert!(error_hint(&err).is_none() || !error_hint(&err).unwrap().contains("Try again"));
    }

    /// A policy refusal is this node declining by configuration, not a crash.
    /// It is the case that reached an Anthropic streaming client as a clean
    /// empty turn until 2026-08-12, so the classification it now streams with
    /// is worth pinning.
    #[test]
    fn a_policy_refusal_classifies_as_unavailable_not_internal() {
        let err = SwarmError::PromptPrivacyUnavailable {
            model_id: "m".into(),
        };
        let (status, _msg, error_type) = classify_error(&err);
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(error_type, "prompt_privacy_error");
    }

    #[test]
    fn hint_for_no_model_loaded() {
        let err = SwarmError::NoModelLoaded;
        assert!(error_hint(&err).unwrap().contains("dashboard"));
    }

    #[test]
    fn hint_for_insufficient_credits() {
        let err = SwarmError::InsufficientCredits {
            balance: 10,
            required: 100,
        };
        assert!(error_hint(&err).unwrap().contains("Earn credits"));
    }

    #[test]
    fn hint_for_unauthorized() {
        let err = SwarmError::Unauthorized("missing token".into());
        assert!(error_hint(&err).unwrap().contains("Authorization"));
    }

    /// A caller who already sent a valid API key must not be told to go and
    /// find their API key. The update endpoints are loopback-only on purpose,
    /// but they filed that refusal under `Unauthorized`, so a LAN or Docker
    /// admin clicking "Check for updates" got a 401 whose hint pointed at the
    /// one thing that was never wrong — the same shape as gotcha #295.
    ///
    /// Asserted on the ADVICE rather than the wording: pinning the sentence
    /// lets a rewrite keep passing while the user is still looping.
    #[test]
    fn a_local_only_refusal_never_blames_the_callers_api_key() {
        let err = SwarmError::LocalOnly("Applying an update".into());
        let hint = error_hint(&err).expect("a refusal the caller cannot retry needs a hint");
        let misleading = ["api key can be found", "bearer", "authorization header"];
        for phrase in misleading {
            assert!(
                !hint.to_lowercase().contains(phrase),
                "hint sends an authenticated caller after credentials: {hint}"
            );
        }
        // And it must say where the action CAN be performed, or the user is
        // left knowing only that it failed.
        assert!(hint.to_lowercase().contains("computer"), "hint: {hint}");

        // The genuinely-unauthenticated case keeps the opposite advice.
        let missing = SwarmError::Unauthorized("missing token".into());
        assert!(error_hint(&missing).unwrap().contains("Authorization"));
    }

    /// 401 says "your credentials were rejected"; these callers authenticated
    /// fine and are being refused on where the request came from.
    #[test]
    fn a_local_only_refusal_is_forbidden_not_unauthenticated() {
        let (status, _, error_type) = classify_error(&SwarmError::LocalOnly("Shutdown".into()));
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(error_type, "permission_error");
        let (status, _, _) = classify_error(&SwarmError::Unauthorized("no key".into()));
        assert_eq!(status, StatusCode::UNAUTHORIZED, "regression guard");
    }

    #[test]
    fn hint_for_insufficient_disk() {
        let err = SwarmError::InsufficientDisk {
            need_mb: 1000,
            have_mb: 100,
        };
        // The control's label, not its config key: the reader is in Settings.
        assert!(error_hint(&err).unwrap().contains("Max Disk"));
    }

    #[test]
    fn hint_for_shard_integrity() {
        let err = SwarmError::ShardIntegrity {
            expected: "abc".into(),
            actual: "def".into(),
        };
        assert!(error_hint(&err).unwrap().contains("corrupted"));
    }

    /// A failure that retrying cannot fix must never be answered with advice to
    /// retry. This is the third time that rule has been broken the same way: the
    /// generic `PipelineError` hint asserts a transient cause ("a peer went
    /// offline"), and each permanent failure filed under that variant inherited
    /// it — first the missing-layer case (reported 2026-07-30), then prompt
    /// privacy, which is why the latter is now its own variant.
    ///
    /// Asserting on the ADVICE rather than the wording is deliberate: the prose
    /// gets rewritten, and a test pinned to a phrase would pass while the user
    /// was still being sent round a loop with no exit.
    #[test]
    fn permanent_failures_are_never_told_to_retry() {
        for err in [
            SwarmError::PromptPrivacyUnavailable {
                model_id: "m".into(),
            },
            SwarmError::EmbeddingPrivacyUnavailable {
                model_id: "m".into(),
            },
            SwarmError::KeptOnThisComputer {
                model_id: "m".into(),
                missing_shards: vec![],
            },
            SwarmError::RequestKeptOnThisComputer {
                model_id: "m".into(),
                missing_shards: vec![],
            },
            // Permanent because no amount of waiting frees disk, and its hint
            // names the two actions that do. `LocalOnly` was tried here first
            // and is NOT a fit: its hint says "try again", correctly — on the
            // right machine — so it would have failed this test for the one
            // reason that is not a defect.
            SwarmError::InsufficientDisk {
                need_mb: 100,
                have_mb: 10,
            },
        ] {
            let hint = error_hint(&err).expect("permanent failure needs a hint");
            let lower = hint.to_lowercase();
            assert!(
                !lower.contains("try again")
                    && !lower.contains("a different route")
                    && !lower.contains("peer went offline"),
                "{err} is permanent but its hint advises retrying: {hint}"
            );
        }
    }

    /// Prompt privacy is a policy refusal by THIS node, not a bug in it, and not
    /// the caller's mistake — so it answers 503, the same as the sibling
    /// `PrivateModeUnavailable`. It answered 500 "server_error" until
    /// 2026-08-11, which reports a deliberate configuration as a crash.
    #[test]
    fn prompt_privacy_refusal_is_service_unavailable_not_a_bug() {
        let resp = ApiError(SwarmError::PromptPrivacyUnavailable {
            model_id: "m".into(),
        })
        .into_response();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    /// FUTURE_WORK #316: a refusal by `local_embedding_privacy` sends the reader
    /// to THAT setting, in config.toml — never to "Start and finish on this
    /// computer", which `PromptPrivacyUnavailable` names and which may be off.
    /// The same 503 and `error_type` as its siblings: the same situation to a
    /// caller, a different way out.
    #[test]
    fn an_embedding_privacy_refusal_names_the_setting_that_refused() {
        let err = SwarmError::EmbeddingPrivacyUnavailable {
            model_id: "m".into(),
        };
        let (status, msg, error_type) = classify_error(&err);
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(error_type, "prompt_privacy_error");
        let (key, hint) = error_hint_with_key(&err).expect("a hint");
        assert_eq!(key, "embedding_privacy_unavailable");
        for text in [msg.as_str(), hint] {
            assert!(text.contains("local_embedding_privacy"), "{text}");
            assert!(!text.contains("Start and finish"), "{text}");
        }
        assert!(hint.contains("config.toml"), "{hint}");
    }

    /// The last-shard half of the same refusal, and the reason it is a separate
    /// variant: **the two ends send the reader after DIFFERENT parts.**
    ///
    /// It was `SwarmError::PipelineError` until 2026-09-19, which meant 500 —
    /// a deliberate setting reported as a crash in the node the user is talking
    /// to — and a hint chosen by substring-matching our own prose, so it
    /// inherited the default "a peer went offline, try again". Retrying is the
    /// one thing that cannot resolve a policy refusal, and a user following
    /// that advice loops for ever (gotcha #295).
    ///
    /// Asserted on the ADVICE rather than the wording: a test pinned to a
    /// phrase passes while the reader is still being sent to the wrong end of
    /// the model.
    #[test]
    fn each_end_of_the_privacy_refusal_sends_the_user_after_the_right_part() {
        let first = SwarmError::PromptPrivacyUnavailable {
            model_id: "m".into(),
        };
        let last = SwarmError::PromptPrivacyNeedsFinalShard {
            model_id: "m".into(),
        };

        // Same situation to a caller, so the same status and the same type.
        for err in [&first, &last] {
            let (status, _msg, error_type) = classify_error(err);
            assert_eq!(
                status,
                StatusCode::SERVICE_UNAVAILABLE,
                "a refusal by configuration is not a crash in this node"
            );
            assert_eq!(error_type, "prompt_privacy_error");
        }

        let (first_key, first_hint) = error_hint_with_key(&first).expect("first-part hint");
        let (last_key, last_hint) = error_hint_with_key(&last).expect("last-part hint");

        assert_ne!(
            first_key, last_key,
            "two hints that cannot both be right need two keys — one of them \
             would otherwise name the wrong end in all 21 languages"
        );
        assert!(
            first_hint.contains("first part") && !first_hint.contains("last part"),
            "the shard-0 refusal must send the reader after the model's START"
        );
        assert!(
            last_hint.contains("last part") && !last_hint.contains("first part"),
            "the final-shard refusal must send the reader after the model's END"
        );

        // Neither may suggest the one thing that cannot work.
        for hint in [first_hint, last_hint] {
            assert!(
                hint.contains("won't help"),
                "a policy refusal must say plainly that retrying cannot resolve \
                 it — the advice, not the wording, is what a reader acts on"
            );
        }

        // The matching "must not dock a peer" assertion lives beside the
        // predicate that decides it, in `router::distributed_exec`'s tests —
        // `a_privacy_refusal_never_docks_a_peer`.
    }

    /// A peer going silent mid-request is a transient serve failure, not a bug
    /// in this node: 503, not 500 — it wore `PipelineError`'s 500 until
    /// 2026-08-16, telling monitoring the node the user talked to was broken.
    /// The variant must also survive the typeless boundaries (worker IPC, the
    /// wire), or a nested route re-flattens it back into a 500.
    #[test]
    fn a_silent_peer_is_service_unavailable_and_survives_flattening() {
        let err = SwarmError::PeerUnresponsive(
            "remote-generate: peer never acknowledged request_id=x (silent drop or disconnect)"
                .into(),
        );
        let (status, _, _) = classify_error(&err);
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);

        let flattened = format!("Inference error: {err}");
        match reclassify_flattened_error(&flattened) {
            Some(SwarmError::PeerUnresponsive(d)) => {
                assert!(d.contains("never acknowledged"))
            }
            other => panic!("expected PeerUnresponsive back, got {other:?}"),
        }

        // The hint may promise the retry branch — the cause is KNOWN to be
        // transient — but it must actually advise retrying.
        let hint = error_hint(&err).expect("transient peer failure needs a hint");
        assert!(
            hint.to_lowercase().contains("try again"),
            "hint must advise the retry that helps: {hint}"
        );
    }

    /// A mixed copy (#156) is refused inside the WORKER, so the class has to
    /// survive the IPC hop or the user gets a hintless 500. The advice is what
    /// repairs it — the automatic repair, then deleting and re-downloading —
    /// never "try again", which reproduces the refusal until the files change.
    #[test]
    fn a_mixed_copy_survives_the_worker_hop_and_says_what_repairs_it() {
        let err = SwarmError::MixedModelCopy(
            "blk.3.attn_q.weight is 4608 bytes at byte 7003808 in the header, but 4608 \
             bytes at byte 7000000 in the table its part was cut by"
                .into(),
        );
        let (status, _, _) = classify_error(&err);
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);

        let flattened = format!("Inference error: Worker: {err}");
        match reclassify_flattened_error(&flattened) {
            Some(back @ SwarmError::MixedModelCopy(_)) => {
                assert_eq!(back.to_string(), err.to_string(), "nothing doubled or lost")
            }
            other => panic!("expected MixedModelCopy back, got {other:?}"),
        }

        let hint = error_hint(&err)
            .expect("a mixed copy needs a hint")
            .to_lowercase();
        assert!(
            hint.contains("repairs it by itself") && hint.contains("download it again"),
            "{hint}"
        );
        assert!(!hint.contains("try again"), "a retry cannot help: {hint}");
    }

    /// The second 500-shaped transient from the same report: a mid-pipeline
    /// holder failure with no standby. Same contract — 503, survives
    /// flattening, hint advises the retry.
    #[test]
    fn exhausted_failover_is_service_unavailable_and_survives_flattening() {
        let err = SwarmError::SegmentFailoverExhausted(
            "Segment 1 failed with no standby available".into(),
        );
        let (status, _, _) = classify_error(&err);
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);

        let flattened = format!("Inference error: {err}");
        assert!(matches!(
            reclassify_flattened_error(&flattened),
            Some(SwarmError::SegmentFailoverExhausted(_))
        ));

        // Assert the ADVICE, not the wording. This used to require the literal
        // phrase "try again", which passed while the hint was promising a retry
        // that could not work: the condition is "no other machine had the part
        // free", so where the failed node is the only reachable holder, a retry
        // rebuilds the same route. Six consecutive retries were observed failing
        // against that hint (gotcha #386).
        let hint = error_hint(&err).expect("transient failure needs a hint");
        let lower = hint.to_lowercase();
        assert!(
            lower.contains("retry") || lower.contains("again"),
            "a genuinely transient case must still be offered a retry: {hint}"
        );
        assert!(
            lower.contains("dashboard"),
            "and a way out that does not depend on the same machines coming \
             back, for when retrying does not help: {hint}"
        );
    }

    /// The generic pipeline hint covers causes we cannot tell apart, so it must
    /// not state one of them as fact. It may offer retrying as a possibility;
    /// it may not promise it will work.
    #[test]
    fn generic_pipeline_hint_does_not_assert_a_cause_it_cannot_know() {
        let hint = error_hint(&SwarmError::PipelineError("segment 1 failed".into())).unwrap();
        let lower = hint.to_lowercase();
        assert!(
            !lower.contains("this usually means") && !lower.contains("a different route will"),
            "generic hint asserts a cause it cannot know: {hint}"
        );
    }

    /// The swarm not having all of a model is a capacity shortfall, not a fault
    /// in the node the user is talking to. Its sibling `InsufficientCapacity` —
    /// same situation, nothing rather than something available — has always
    /// answered 503; this one answered 500 until 2026-08-11, so which status you
    /// got depended on HOW MUCH of the model was missing.
    #[test]
    fn a_model_the_swarm_cannot_complete_is_503_like_its_sibling() {
        let incomplete = ApiError(SwarmError::ModelIncompleteInSwarm {
            model_id: "m".into(),
            layer: 0,
            span: crate::error::describe_missing_layers(0, 1),
        })
        .into_response();
        let nothing_available =
            ApiError(SwarmError::InsufficientCapacity(ModelId("m".into()))).into_response();
        assert_eq!(
            incomplete.status(),
            nothing_available.status(),
            "missing SOME of a model and missing ALL of it must not differ in status"
        );
        assert_eq!(incomplete.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    /// Every refusal a user can hit must say what to do about it. Private mode
    /// was the only one with no hint at all, and its message ("missing shards:
    /// [0, 1, 2, 3]") is the least readable of them — a non-technical user was
    /// shown a refusal, a list of numbers, and no way forward.
    ///
    /// The hint must not push them to disable private mode without saying what
    /// that costs: it is the fastest way to clear the error and the only one
    /// that changes where their prompts travel.
    #[test]
    fn private_mode_refusal_explains_the_options_including_the_cost() {
        let hint = error_hint(&SwarmError::PrivateModeUnavailable {
            model_id: "m".into(),
            missing_shards: vec![0, 1],
        })
        .expect("private mode refusal needs a hint like every other refusal");
        let lower = hint.to_lowercase();
        assert!(
            lower.contains("pool"),
            "must name a way to keep private mode on, got {hint:?}"
        );
        assert!(
            lower.contains("other people's machines") || lower.contains("sent to other"),
            "if it offers turning private mode off, it must say what that costs: {hint:?}"
        );
    }

    /// "Local network only" refuses by the owner's choice (#564): a 503 a
    /// retry cannot clear, told as the switch — where it is, and that a retry
    /// will not help — never as a swarm short of capacity or a peer gone.
    #[test]
    fn local_network_only_refusals_name_the_switch_and_where_it_is() {
        for err in [
            SwarmError::LocalNetworkOnlyUnavailable {
                model_id: "m".into(),
                missing_shards: vec![0],
            },
            SwarmError::NeedsTheInternet {
                what: "Checking for updates".into(),
            },
        ] {
            let (status, message, kind) = classify_error(&err);
            assert_eq!(status, axum::http::StatusCode::SERVICE_UNAVAILABLE, "{err}");
            assert_eq!(kind, "local_network_only", "{err}");
            assert!(message.starts_with("Local network only:"), "{message}");
            let hint = error_hint(&err).expect("a refusal says what to do");
            assert!(hint.contains("Turn Local network only off"), "{hint}");
            assert!(
                hint.contains("network panel"),
                "names where the switch is: {hint}"
            );
            assert!(hint.contains("Retrying as-is won't help"), "{hint}");
        }
    }

    #[test]
    fn no_hint_for_generic_error() {
        let err = SwarmError::Internal("something broke".into());
        assert!(error_hint(&err).is_none());
    }
}
