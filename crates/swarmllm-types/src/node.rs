//! Node capability, peer info, and node-level stats.

use serde::{Deserialize, Serialize};

use crate::ids::NodeId;
use crate::pool::ContributionMode;

/// Wire-protocol epoch. Bumped ONLY on a genuinely breaking change to the
/// `SwarmMessage` wire format (a variant repurposed or removed — which the
/// project rule forbids without a negotiated fallback). Additive changes (a new
/// variant behind a `features` bit) do NOT bump this. A receiver that sees a
/// higher epoch than it knows treats the peer as "newer, some features I don't
/// speak" and keeps interoperating on the common subset, rather than failing.
pub const PROTOCOL_VERSION: u16 = 1;

/// Optional, additively-negotiated protocol features. A node advertises the set
/// it implements in `NodeCapability::features`; a sender gates an optional
/// message type on the recipient advertising the corresponding bit, so an older
/// node is never handed a variant it can't decode. This is the mechanism that
/// makes network evolution backward-compatible — new features are extensions,
/// never a hard cutover (see `.claude/rules/architecture.md`).
///
/// **Bit 63 is the last free bit** (2026-12-21). The feature after it starts a
/// second word: a new `NodeCapability` field, `#[serde(default)]` so an older
/// node reads as advertising none of it, with its own `ALL` and its own check
/// beside `features::supports`. Never reuse a bit: a node two releases back
/// may still read it as the old feature until the cut-off removes it. A rule
/// that only has to be SAFE beside older nodes may need no bit at all: #638's
/// cooled copies are kept where either the old or the new order keeps them.
pub mod features {
    /// Understands the NETWORKING_PLAN Phase 1 `RelayedEnvelope` (can receive an
    /// inference message routed through a relay).
    pub const RELAY: u64 = 1 << 0;

    /// Understands the NETWORKING_PLAN tensor relay (`SwarmRequest::RelayedTensor`
    /// / `WIRE_TAG_RELAYED_TENSOR`): a distributed-pipeline tensor forward or
    /// result routed through a relay, ephemeral-sealed for the recipient's static
    /// key. A sender only relay-wraps tensors for a peer that advertises this bit.
    pub const TENSOR_RELAY: u64 = 1 << 1;

    /// Understands `LayerForward.next_hop`: after computing its segment, this
    /// node can forward the activations straight to the NEXT segment holder
    /// rather than returning them to the coordinator.
    ///
    /// A coordinator only sets `next_hop` for a peer advertising this bit, so an
    /// older node is simply never given one and keeps replying to the
    /// coordinator — which is the existing behaviour and always correct, just
    /// one round trip more expensive.
    pub const PIPELINE_CHAIN: u64 = 1 << 2;
    /// Direct peer chaining, second wire form: the chain trailer (0x06) is
    /// followed by a reply-to trailer (0x07) naming the COORDINATOR, so the
    /// tail of a chain answers the node that asked rather than the hop that
    /// handed it the activations. The first form never carried that identity —
    /// the receiver treated the forward's sender as the requester, which is
    /// right for one hop and wrong for a chain — so a v1-only peer would
    /// answer its predecessor and the run would time out. The planner
    /// therefore requires THIS bit; v1 is kept defined, never re-used.
    pub const PIPELINE_CHAIN_V2: u64 = 1 << 3;
    /// The node acknowledges a tensor forward the moment it is received and
    /// sends the computed result back as its own request, instead of holding
    /// the request open until the result is ready. A coordinator that sees this
    /// bit may treat "no acknowledgement within the ACK deadline" as a dead path
    /// and fail over in seconds; without it, a forward that lands on a peer that
    /// never answers costs the whole segment deadline (observed 2026-08-21:
    /// 300 s, twice in one request). Older coordinators still work: they accept
    /// an ACK response and a result arriving as a request.
    pub const FORWARD_ACK: u64 = 1 << 4;
    /// The node keeps the tokens of a reply it streams on the remote-generate
    /// fast path for a short while after sending them, and answers a
    /// `SwarmMessage::ResendTokens` naming a range by sending those tokens
    /// again. Each token of such a reply is its own fire-and-forget
    /// `request_response` send, so one lost send used to strand every token
    /// after it (gotcha #438); a requester that sees a hole in the sequence
    /// asks this peer to fill it instead of waiting out a deadline for
    /// nothing. A requester only asks a peer advertising this bit, and only
    /// answers a dropped inbound token with `SwarmResponse::Dropped` to a
    /// peer advertising it; an older peer keeps today's behaviour in both
    /// directions.
    pub const RESEND_TOKENS: u64 = 1 << 5;

    /// The node maintains and publishes a Vivaldi coordinate
    /// (`NodeCapability::coord`), so readers can estimate the round trip
    /// between it and any OTHER node carrying one.
    ///
    /// Unlike the bits above, nothing is ever *sent* on the strength of this
    /// one — it advertises a fact, not a message type, and the field is an
    /// `Option` that a reader already has to handle. It exists so a node can
    /// tell "this peer has no coordinate yet" from "this peer's build has
    /// none", which decides whether a missing coordinate is worth waiting for.
    pub const NETWORK_COORDS: u64 = 1 << 6;

    /// The node CONFIRMS a re-keyed session before the other end starts using
    /// it: having completed an ephemeral exchange it initiated, it immediately
    /// sends a `SwarmMessage::SessionKeyConfirm` sealed under the new key.
    ///
    /// A responder that sees this bit may therefore keep sealing with the key
    /// it already has until that confirmation opens — which is what stops a
    /// lost exchange reply leaving one end holding a key the other has never
    /// seen. Without the bit the responder adopts the new key immediately, as
    /// every build before this one did, because an older peer will never send
    /// a confirmation and waiting for one would strand the link instead.
    pub const SESSION_KEY_CONFIRM: u64 = 1 << 7;

    /// Understands the decoded-so-far trailer (`0x08`) on a `LayerForward`: the
    /// tokens generated so far, which the SAMPLING segment needs to apply the
    /// caller's `frequency_penalty` / `presence_penalty`.
    ///
    /// The field existed from the beginning and never reached the wire — both
    /// binary encoders omitted it and both decoders set it empty — so a
    /// distributed request whose last segment was remote had its penalties
    /// silently dropped. A coordinator only emits the trailer to a peer
    /// advertising this bit, because an older peer does not merely ignore an
    /// unknown trailer: it rebuilds the seal's AAD from the trailers it parsed,
    /// so an unrecognised one makes every encrypted forward fail to open.
    ///
    /// ⚠ The history alone did not make penalties work remotely: the penalty
    /// VALUES arrive only with `FORWARD_SAMPLING`'s trailer (2026-09-25).
    pub const FORWARD_GENERATED_IDS: u64 = 1 << 8;

    /// Understands the pre-embedded trailer (`0x09`) on a `LayerForward`: the
    /// payload is already embedded hidden states rather than prompt text.
    ///
    /// `LayerForward.pre_embedded` travelled ONLY inside the tensor-parallel
    /// trailer (`0x02`), which an ordinary pipeline forward never carries, so a
    /// node receiving a locally-embedded prompt read the flag as false and
    /// tokenised a float tensor as UTF-8 text. That is the whole of
    /// `inference.local_embedding_privacy`, whose entire purpose is to hand a
    /// REMOTE first segment hidden states instead of raw token ids.
    ///
    /// Gated for the same reason as the trailer beside it: an older peer
    /// rebuilds the seal's AAD from the trailers it parsed. A coordinator that
    /// cannot send this to the peer holding segment 0 refuses the request
    /// rather than silently sending tokens the caller asked to keep private.
    pub const FORWARD_PRE_EMBEDDED: u64 = 1 << 9;

    /// Understands the refusal trailer (`0x06`) on a `LayerResult`: a typed
    /// reason a forward was turned away before any of it ran
    /// (`ForwardRefusal`). A coordinator with this bit sends a forward its
    /// peer could not decrypt AGAIN, to the same peer, once the repair
    /// handshake the refusal armed has re-keyed the link — instead of failing
    /// over, which with one holder meant failing the request.
    ///
    /// An older coordinator would skip the trailer harmlessly (a result's seal
    /// does not depend on its trailers, unlike a forward's), but the serving
    /// node still only sends it to a peer advertising this bit, so the
    /// additive-protocol rule holds without an argument about each decoder.
    pub const FORWARD_REFUSAL_REASON: u64 = 1 << 10;

    /// Understands the sampling trailer (`0x0A`) on a `LayerForward`: the
    /// caller's temperature, top-p, top-k, penalties and logprobs, for the
    /// segment that turns logits into a token.
    ///
    /// `LayerForward.sampling` was in-process only, so a REMOTE last segment
    /// sampled with the worker's defaults (0.7 / 0.9 / 40, no penalties)
    /// whatever the caller asked: a request for temperature 0 came back
    /// sampled, differently each run, whenever the model was split and its
    /// last part was on another computer — the usual shape of a split
    /// (measured 2026-09-25, `docs/FUTURE_WORK.md` #106). Gated like the
    /// trailers before it: an older peer rebuilds the seal's AAD from the
    /// trailers it parsed, so one it does not know fails every encrypted
    /// forward.
    pub const FORWARD_SAMPLING: u64 = 1 << 11;

    /// Matches a `LayerResult` to the forward it answers (`answers_step`,
    /// the `0x07` result trailer), not only to the request — so a stale copy of
    /// an earlier step is discarded rather than taken as the current one.
    ///
    /// What a serving node needs to know before it may RESEND a result it
    /// could not deliver (#113): to a coordinator without this bit, a resend
    /// that lands after the first copy was in fact received — only its
    /// acknowledgement lost — would answer the NEXT step with this one's
    /// activations. The trailer itself is harmless to an older coordinator (a
    /// result is not sealed, and its decoder stops at the first marker it does
    /// not know), so only the resend is gated.
    pub const RESULT_STEP: u64 = 1 << 12;

    /// Walks a speculative verify's drafts where the logits are: the `0x03`
    /// trailer's flag bit 1 (`LayerForward::spec_walk_at_tail`). The last
    /// segment samples each drafted position with the caller's sampler, keeps
    /// the drafts while its own sample agrees, and answers with those token ids
    /// plus the one it sampled where they parted (SpecExec's walk, exact at any
    /// temperature for a deterministic draft) — instead of a full-vocabulary
    /// f32 vector per position, 608 KB each on a 152K-vocabulary model, which
    /// cost more wire time than the round trips speculation saved
    /// (`docs/plans/split_speculation.md`).
    ///
    /// Gated at the sender like every trailer change: an older peer rebuilds
    /// the seal's AAD from the flags it parsed (`flags & 1`), so bit 1 would
    /// fail every encrypted verify it was sent.
    pub const SPEC_WALK_AT_TAIL: u64 = 1 << 13;

    /// Reads the coupling trailer (`0x0B`, `LayerForward::coupling_seed`) and
    /// samples a verify's positions with the request's SHARED noise
    /// (`inference::coupled_noise`): Gumbel-max keyed by (seed, absolute position,
    /// token id). Each side still draws an exact sample of its own distribution;
    /// with the noise shared, a close drafter draws the same token as the
    /// sampler — 92.5% at temperature 1.0 for a 3-bit copy of a 7B's far half,
    /// against 71.3% for a deterministic draft.
    ///
    /// Gated at the sender: an older peer rebuilds the seal's AAD from the
    /// trailers it parsed, so an unknown one fails every encrypted forward.
    pub const COUPLED_SAMPLING: u64 = 1 << 14;

    /// Serves a STREAM of verify forwards for one request: several in flight
    /// at once, each numbered (`LayerForward::stream_seq`, the `0x0C`
    /// trailer), run here strictly in that order whatever order they arrive
    /// in, and each answered with its number echoed (`ResultStep::stream_seq`,
    /// the `0x08` result trailer) so the coordinator can tell the answer to
    /// chunk N from the answer to chunk N+1 at the same position — which a
    /// restarted stream reuses (`docs/plans/split_speculation.md` § 4b).
    ///
    /// Gated at the sender like every trailer: an older peer rebuilds the
    /// seal's AAD from the trailers it parsed, and would also run two forwards
    /// of one request concurrently, writing each at its cache's length.
    pub const STREAMED_VERIFY: u64 = 1 << 15;

    /// Serves such a stream as ONE piece of the sender's work: its chunks
    /// share one per-peer slot, and a chunk this node refuses on arrival is
    /// stepped over in the stream's order rather than waited for.
    ///
    /// No wire change — it gates the coordinator's DEFAULT. A node advertising
    /// only `STREAMED_VERIFY` (v0.3.213-v0.3.215) counted every chunk against
    /// its per-peer cap of 4, so a stream with a few stale chunks queued was
    /// refused one, and every chunk after the refused one then waited 60 s
    /// for it to take its turn (2026-10-01, the .215 release gate). A
    /// coordinator streams only to a peer advertising this bit.
    pub const STREAM_AS_ONE_WORK: u64 = 1 << 16;

    /// Coordinates a split on behalf of a peer: a `RemoteGenerateRequest`
    /// carrying `delegation` asks this node — the one holding the model's
    /// first layers — to plan the request among ITS peers, lead that plan
    /// itself, run the decode loop and stream the reply back, as the
    /// whole-model hand-off does for a peer holding everything
    /// (`docs/FUTURE_WORK.md` #143). Without it a requester holding none of a
    /// split model sat inside every token's round trip.
    ///
    /// Gated at the sender: an older node would read the request as a
    /// whole-model hand-off, find it does not hold the whole model and refuse
    /// it as "not hosted", which the requester treats as a stale holder record.
    pub const DELEGATED_SPLIT: u64 = 1 << 17;

    /// Carries a speculative CHECK down a chain: a hop handed a verify forward
    /// with a `chain` passes its guesses, walk flag, shared-noise seed and
    /// rewind on to the next hop with the activations, so the run's tail walks
    /// the guesses and answers the coordinator — one trip around the machines
    /// per check, where checks used to visit every segment through the
    /// coordinator (a plan of N remote segments paid N round trips a round).
    ///
    /// No wire change — the fields are trailers every such peer reads. It gates
    /// the coordinator: an older hop forwards only the activations, and the
    /// tail would answer a guess-check as a plain decode step.
    pub const CHAINED_VERIFY: u64 = 1 << 18;

    /// Keeps its KV cache on a graphics card as f16 alone — the half cache
    /// (FUTURE_WORK #194) — for the head geometries its card decode kernel
    /// covers, where an older build kept f32 plus an f16 copy for the flash
    /// kernel: a third of the memory per cached token.
    ///
    /// Not a message, and NOT in [`ALL`]: a node sets it only when its build
    /// and its settings actually keep the half cache (a build without the
    /// flash kernel, or `SWARMLLM_KV_F16=0`, does not). It tells a coordinator
    /// how much of a prompt that peer's card can hold, so the peer is planned
    /// the conversation its own budget will admit; a peer without it is priced
    /// as before.
    pub const KV_HALF_ON_CARD: u64 = 1 << 19;

    /// Keeps its part of a split's prompt between turns (FUTURE_WORK #10,
    /// `docs/plans/split_prompt_cache.md`): it reads the `0x0D` trailer on a
    /// prompt pass — restores `0..resume_at` from what it stored on an earlier
    /// turn, or refuses — and answers with the blocks it stored (`0x09`). A
    /// coordinator puts the trailer on a plan only when EVERY segment
    /// advertises this: a segment without it would compute from `resume_at`
    /// with nothing before it.
    pub const SPLIT_PROMPT_CACHE: u64 = 1 << 20;

    /// Reads a split's prompt in pieces (FUTURE_WORK #171,
    /// `docs/plans/pipelined_prompt_pass.md`): it reads the `0x0E` trailer on a
    /// prompt pass — `LayerForward::prompt_span`, the positions of the whole
    /// pass this forward is a piece of — and continues a pass across pieces
    /// instead of starting it over at each. A coordinator sends pieces only to a
    /// peer advertising this; a peer without it would clear its cache at every
    /// piece and read each as a whole prompt.
    pub const PROMPT_CHUNKS: u64 = 1 << 21;

    /// Keeps only its window in a sliding-window layer's KV cache, reading a
    /// prompt in chunks no wider than 4,096 positions (FUTURE_WORK #281). Not a
    /// message, and NOT in [`ALL`] — like [`KV_HALF_ON_CARD`], a statement a
    /// node makes only where its settings make it true. A coordinator charges
    /// such a peer's windowed layers their window and one chunk for a prompt,
    /// as the peer's own admission does; a peer without it (every build before
    /// it, or one reading a prompt in one forward) is charged every position.
    pub const KV_WINDOW_SLIDES: u64 = 1 << 22;

    /// Understands [`crate::network::ManifestDigest`] and
    /// [`crate::network::ManifestPull`]: told which version of each model's
    /// manifest a peer holds, it pulls only the ones it lacks (FUTURE_WORK #91
    /// (2)). Both go point to point, never on gossip, so the bit is checked per
    /// recipient: a peer without it is caught up with whole manifests, and a
    /// node with one such peer keeps broadcasting its repeats.
    pub const MANIFEST_DIGESTS: u64 = 1 << 23;

    /// Reads a relayed message or tensor whose sealed body carries its origin's
    /// signature, signs its own, and refuses one without it (FUTURE_WORK #298).
    /// A relay forwards the body without opening it, so an older relay passes
    /// it on unchanged; the bit is checked per TARGET, and a target without it
    /// is not relayed to at all — it could not parse a signed body, and its
    /// reply would come back unsigned.
    pub const RELAY_SIGNED: u64 = 1 << 24;

    /// Answers [`crate::network::PromptAdmissionAsk`]: asked before a split's
    /// prompt pass whether its conversation memory holds the prompt over the
    /// ranges the plan gives it, it weighs it — holding nothing — and says
    /// "go ahead" or how many of those layers it holds (FUTURE_WORK #252 (b)). A peer without it is not
    /// asked: its segments admit the prompt as their forwards arrive, as before.
    pub const PROMPT_ADMISSION: u64 = 1 << 25;

    /// Its first segment puts each image's rows where the prompt's text marks
    /// the image (`<__media__>`, llama.cpp's marker), tokenized as the
    /// coordinator counted it. An older node reads the marker as text and
    /// prepends the rows, so it is sent no image prompt: the coordinator bars
    /// it from the request and plans again (#115 (2)). It also reads a prompt
    /// pass's picture spans (`LayerForward::image_spans`, the `0x0F` trailer):
    /// for a family whose picture rows attend both ways (Gemma 3), EVERY
    /// segment and stand-in of that pass must advertise it (#115 (2b)).
    pub const IMAGES_AT_MARKERS: u64 = 1 << 26;

    /// Serves a streamed check (`LayerForward::stream_seq`) as one hop of a
    /// CHAIN (#318): it hands the check's number on with the activations, so
    /// the next hop runs the stream in its order too; it keeps what it owes
    /// the coordinator for each check it handed on, not only the newest; and a
    /// check that restarts the stream here goes as soon as nothing runs,
    /// without waiting for the checks it replaced — a hop before this one may
    /// have stepped over them, so they may never come. The coordinator
    /// streams through a chain only when EVERY hop advertises it, beside
    /// [`STREAMED_VERIFY`], [`STREAM_AS_ONE_WORK`] and [`CHAINED_VERIFY`];
    /// otherwise the checks go round by round.
    pub const CHAINED_STREAM: u64 = 1 << 27;

    /// Takes a requester's guesses for a split it leads (#318): a request
    /// handed over with `DelegatedSplit::guesses` gets the ids of its reply
    /// beside the text (`StreamingToken::reply_ids`), and the requester's
    /// [`RequesterGuesses`](crate::RequesterGuesses) are checked in its passes
    /// — never waited for. A requester asks, and sends windows, only to a head
    /// advertising it; a head attaches ids only to a reply that asked. NOT in
    /// [`ALL`]: a head advertises it only where its owner leaves speculation
    /// on, so a requester never loads a drafter for a head that checks none.
    pub const REQUESTER_GUESSES: u64 = 1 << 28;

    /// Checks a TREE of guesses in one pass (#134): a forward carrying
    /// `LayerForward::draft_parents` (the `0x10` trailer, up to 512 rows
    /// where a chain's check carries 32 guesses) gives each row its
    /// tree position and lets it read only its ancestors, a chained hop hands
    /// the shape on, and a last segment walks the tree. A coordinator sends a
    /// tree only when every segment advertises it, and only for a family whose
    /// layers read one; a segment whose layers cannot refuses it, and the
    /// request goes on with chains.
    pub const DRAFT_TREES: u64 = 1 << 29;

    /// Leads a split under the requester's `swarm_route` instruction (#318
    /// (b)): a hand-off carrying `DelegatedSplit::route` is planned with it,
    /// read from the head's side, every part of it only shrinking the plan's
    /// candidates. A requester hands a request with an instruction only to a
    /// head advertising this; an older head would plan without it.
    pub const CARRIED_ROUTE: u64 = 1 << 30;

    /// Reads a tree of guesses that FLOWS (#134 (b)): a forward carrying
    /// `LayerForward::draft_tree_from` (the `0x11` trailer, beside `0x10`)
    /// holds the LAST rows of one tree whose earlier rows the segment read in
    /// earlier forwards, `draft_parents` naming every row from that position;
    /// the last segment answers one draw per row it read, never a walk — the
    /// requester walks. A requester streams a tree only when every segment
    /// advertises this; an older one would read the rows as a tree of their
    /// own and refuse them.
    pub const DRAFT_TREE_FLOW: u64 = 1 << 31;

    /// Reads a BUSY answer to a part request (#335): a holder whose upload
    /// limit is spoken for answers `ShardResponse::busy` instead of a chunk,
    /// and the downloader keeps the bytes it has, asking again at the same
    /// offset — another holder at once, or this one after the wait the answer
    /// names. A holder sends a busy answer only to a downloader advertising
    /// this; an older one is answered empty, as before, and starts the part
    /// again elsewhere.
    pub const SHARD_BUSY: u64 = 1 << 32;

    /// Takes a check of a model with recurrent state back INTO it (#228 (5)):
    /// a truncate to a position inside the last check replays each DeltaNet
    /// layer's accepted rows from the state the check read
    /// (`SsmState::rewind_to`). A coordinator checks guesses in a split of
    /// such a model (Qwen 3.5) only where every peer segment advertises this;
    /// an older node refuses the truncate, and the forward after it.
    pub const RECURRENT_REWIND: u64 = 1 << 33;

    /// Reads a streamed check's look-ahead (#382): a forward carrying
    /// `LayerForward::stream_lookahead` (the `0x12` trailer, after `0x11`,
    /// bound into the AAD) names the guess the coordinator built its next
    /// chunk on, and a tail that walks the check and keeps every guess but
    /// draws another token there skips the turns built on it, as after any
    /// refused guess. A coordinator sends it only to a tail advertising this:
    /// an older one would rebuild the AAD without the trailer and fail to
    /// open the forward.
    pub const STREAM_LOOKAHEAD: u64 = 1 << 34;

    /// Runs a streamed check's SPARE restarts (#381): a forward carrying
    /// `LayerForward::stream_branch` (the `0x13` trailer, after `0x12`, bound
    /// into the AAD) is either a spare — run only where the check it names
    /// was walked here to refuse the guess it names for the token it names,
    /// skipped unrun otherwise — or a check built on a spare, refused unless
    /// that spare ran here. A coordinator sends either only to a tail
    /// advertising this that walks the checks itself: an older one would
    /// rebuild the AAD without the trailer and fail to open the forward.
    pub const STREAM_SPARES: u64 = 1 << 35;

    /// Takes a result's SERVED TIME (#388): `LayerResult::served_us`, the
    /// `0x0A` trailer after `0x09` — how long the answering node held the
    /// forward, from its arrival there to the answer leaving. A serving node
    /// sends it only to a coordinator advertising this; an older decoder
    /// stops at the first marker it does not know, and `0x0A` is the last,
    /// so nothing would hide behind it either way.
    pub const SERVED_TIME: u64 = 1 << 36;

    /// Renders a delegated split's conversation with the caller's TEMPLATE
    /// VARIABLES (#391): `DelegatedSplit::template_vars` — `enable_thinking`
    /// and the rest of a request's `chat_template_kwargs`. An older head
    /// skips the field it does not know and renders without it, so
    /// the reply thinks where the caller turned thinking off: a coordinator
    /// hands such a request only to a head advertising this
    /// (`remote_generate::features_a_head_needs`).
    pub const TEMPLATE_VARS: u64 = 1 << 37;

    /// Judges a chained prompt pass's coordinator by FUTURE_WORK #403's rule
    /// before it runs the pass or hands it on (the dispatcher's admission, at
    /// `sequence_num == 0`): a coordinator with no capability on record is
    /// refused unless connected or a pool device. So a later hop with no
    /// record of that coordinator — one it reaches only through a relay, or
    /// not at all — takes the authenticated sender's word for it
    /// (`layer_forward::swarm_use_of_forward`) where the sender advertises
    /// this. An older hop judged an unheard coordinator allowed, so its word
    /// is not taken. A streamed check's chunks are judged at no hop, this one
    /// or the next. Nothing on the wire changes.
    pub const JUDGES_THE_COORDINATOR: u64 = 1 << 38;

    /// Answers a forward naming a block drafter's layers
    /// (`LayerForward::block_rows_wanted`, the `0x14` trailer, AAD-bound)
    /// with the rows of those it ran (`LayerResult::block_rows`, `0x0B`,
    /// after `0x0A`) — the coordinator's drafter reads them (#428 stage 3).
    /// Asked only of a peer advertising this.
    pub const SENDS_BLOCK_ROWS: u64 = 1 << 39;

    /// Takes a chain hop's own report of how long it held this node's
    /// forwards (`SwarmMessage::HopTimings`, #427): a coordinator times a
    /// chain only end to end, so each hop says its own part, once a reply, in
    /// answer to the coordinator's `CancelInference`. A hop sends one only to
    /// a coordinator advertising this.
    pub const HOP_TIMINGS: u64 = 1 << 40;

    /// Reports how far it has read a whole-model hand-off's prompt
    /// (`SwarmMessage::PromptProgress`, #430) to a requester that asked for it
    /// (`RemoteGenerateRequest::wants_prompt_progress`), and takes such
    /// reports: a requester asks only a peer advertising this, and a peer
    /// reports only to a requester advertising it.
    pub const PROMPT_PROGRESS: u64 = 1 << 41;

    /// Serves any run of layers inside a range it has loaded from that range's
    /// own weights (FUTURE_WORK #449): a forward naming `[a..b)` of a resident
    /// `[s..e)` loads nothing. A coordinator credits such a peer's held ranges
    /// for the runs inside them (`process_pool::HeldRange::serves_slices`) —
    /// an older peer reads those layers from disk again, so it is charged the
    /// load. NOT in [`ALL`]: advertised only where the node's setting serves
    /// them (`SWARMLLM_ELASTIC_SPANS`, on by default).
    pub const SERVES_SLICES: u64 = 1 << 42;

    /// Takes a segment's report of how it served each forward
    /// (`LayerResult::how_served`, the `0x0C` trailer after `0x0B`): where its
    /// layers came from — loaded, a copy's view (#449), or disk — and the load
    /// and model-process time. A serving node answers with one only to the
    /// peer that sent the forward, and only where that peer advertises this.
    pub const HOW_SERVED: u64 = 1 << 43;

    /// Reads WHY a segment read its layers from disk in that report
    /// (`LayersFrom`'s codes 4-7: a new model process, a copy taken away, a
    /// covering copy that did not serve the run, other ranges only). A
    /// serving node sends a recipient without this bit a plain "disk"
    /// (`LayersFrom::without_reason`), which every build since
    /// [`HOW_SERVED`] reads.
    pub const HOW_SERVED_WHY: u64 = 1 << 44;

    /// Splits a range that does not start the model between its card and its
    /// processor with the processor taking the range's FIRST layers and the
    /// card the rest (#461 (4), llama.cpp's order); a range starting the
    /// model keeps the card-first tail. A coordinator prices which of a
    /// range's layers run on such a peer's card by it
    /// (`scheduler::NodeCandidate::layers_by_device`); a peer without it
    /// fills its card from the range's first layer. NOT in [`ALL`]:
    /// advertised only where the node's setting places it so
    /// (`SWARMLLM_PROCESSOR_RUN_FIRST`, on by default).
    pub const PROCESSOR_RUN_FIRST: u64 = 1 << 45;

    /// Checks a block drafter's tree of guesses (#437), beside
    /// [`DRAFT_TREES`]: reads one on layers that keep a recurrent state (Qwen
    /// 3.5/3.6's DeltaNet layers, each row from its parent's state) and
    /// answers the drafter's rows ([`SENDS_BLOCK_ROWS`]) for a tree it holds
    /// whole — every row, or along the kept path where it walks the check. A
    /// coordinator sends a block tree only where every peer segment
    /// advertises both, on any family: an older peer answers a tree with no
    /// rows, and the drafter stops for the reply.
    pub const BLOCK_TREES: u64 = 1 << 46;

    /// Reads a tree that FLOWS through layers that keep a recurrent state
    /// (Qwen 3.5/3.6/3.8's DeltaNet layers, `docs/plans/recurrent_flow.md`),
    /// beside [`DRAFT_TREE_FLOW`]: takes the walk's row on each forward
    /// (`LayerForward::flow_walk`, the `0x15` trailer), keeps a checkpoint
    /// there and every following row's inputs, and reads each new row from its
    /// parent's line. A coordinator lets a recurrent model's tree flow only
    /// where every peer segment advertises it; an older peer refuses a flowing
    /// tree on those layers.
    pub const RECURRENT_FLOW: u64 = 1 << 47;

    /// Places its parts by the card ranges (#506): for an asked-for model it
    /// fetches the one contiguous run of layers its card is planned and gives
    /// back a copy outside it that other cards hold inside theirs. A node
    /// planning the ranges plans a run only for a computer advertising it —
    /// an older one fetches by its own rules, and planning it a run it never
    /// fetches would leave those layers "covered" by nobody. NOT in [`ALL`]:
    /// advertised only while the node's setting places parts so
    /// (`SWARMLLM_CARD_RANGES`, on by default).
    pub const CARD_RANGES: u64 = 1 << 48;

    /// As the last segment of a tree that FLOWS, runs only the rows its own
    /// draws leave on the walk and answers the rest "not drawn" (`u32::MAX`)
    /// where the requester says it takes them (`LayerForward::rows_may_skip`,
    /// #510): a requester sets that flag only for a peer advertising this —
    /// an older one would draw a word for every row and fail the seal on the
    /// flag's bit. NOT in [`ALL`]: advertised while the node's switch is on
    /// (`SWARMLLM_FLOW_LIVE_ROWS`, on by default).
    pub const FLOW_LIVE_ROWS: u64 = 1 << 49;

    /// Plans the card ranges (#506) for a model nobody asks for now too — one
    /// the swarm served within the quiet window, or worth trying for what
    /// people run outside it (2026-11-30) — and keeps its run of one. A node
    /// planning such a model plans a run only for a computer advertising this
    /// and counts only its run as keeping a part: one advertising
    /// [`CARD_RANGES`] alone keeps no run of a model nobody asks for, and
    /// counting it as the keeper would let both give the copy back. NOT in
    /// [`ALL`]: advertised while the node places parts so
    /// (`SWARMLLM_CARD_RANGES` not `0`, `SWARMLLM_CARD_RANGES_FOR` not `asked`).
    pub const CARD_RANGES_BY_USE: u64 = 1 << 50;

    /// A computer whose models run on its PROCESSOR places its parts by the
    /// card ranges too (#532): it fetches the one contiguous run it is
    /// planned, sized by its memory ceiling and placed only over the layers
    /// the cards leave short, after every card. A node planning the ranges
    /// plans a processor computer a run only where it advertises this (beside
    /// [`CARD_RANGES`] or [`CARD_RANGES_BY_USE`] as the model asks). An older
    /// one fetches part by part and would never fetch it, leaving those
    /// layers "covered" by nobody. NOT in [`ALL`]: advertised while the
    /// node's setting places parts so (`SWARMLLM_PROCESSOR_RUNS` not `0`,
    /// card ranges on).
    pub const PROCESSOR_RUNS: u64 = 1 << 51;

    /// Keeps its KV cache on the processor as f16, the half cache
    /// (FUTURE_WORK #174), where an older build kept f32: half the memory per
    /// cached token, as llama.cpp keeps it. NOT in [`ALL`] — like
    /// [`KV_HALF_ON_CARD`], a statement a node makes only where its settings
    /// make it true (`SWARMLLM_KV_F16_PROCESSOR=0`, either processor
    /// attention kernel switched off, or a processor without hardware f16
    /// widening keeps f32). A coordinator charges such a
    /// peer's processor layers the half cache; a peer without it is priced as
    /// before.
    pub const KV_HALF_ON_PROCESSOR: u64 = 1 << 52;

    /// Reads and applies a [`DeviceSettingsAsk`] from its pool's owner, and
    /// answers it (FUTURE_WORK #565). An owner asks only a computer that
    /// advertises this; one that does not is shown as needing an update.
    ///
    /// [`DeviceSettingsAsk`]: crate::DeviceSettingsAsk
    pub const DEVICE_SETTINGS: u64 = 1 << 53;

    /// Reads the sampling-extras trailer (`0x16`: `min_p`, `repetition_penalty`,
    /// `seed`) on a `LayerForward` and applies all three where it samples. A
    /// forward to a peer without it is encoded with the extras at their neutral
    /// values (`pipeline_stream::encode_forward_for_wire`): an older peer
    /// rebuilds the seal's AAD from the trailers it parsed, so an unknown one
    /// would fail every encrypted forward.
    pub const SAMPLING_EXTRAS: u64 = 1 << 54;

    /// Reads a peer-exchange answer's bare circuit through the peer that
    /// answered — `/p2p/<answerer>/p2p-circuit/p2p/<reserver>`, naming a
    /// computer that reaches the swarm only through that peer (FUTURE_WORK
    /// #586) — and dials it over its own direct connection to the answerer. An
    /// older node dials the bare form as given and fails (no relay address), so
    /// the answerer names one only to an asker advertising this.
    pub const PEX_CIRCUITS: u64 = 1 << 55;

    /// Holds a handed-off reply's draws as its asker would (#587): reads a
    /// `RemoteGenerateRequest`'s `reply_grammar` (the JSON the reply is held
    /// to, #336) and `scratchpad_budget` (Anthropic's `thinking.budget_tokens`)
    /// and holds every draw to them. An older node ignores both fields and
    /// writes the reply unheld, so a hand-off sends them only to a node
    /// advertising this.
    pub const HELD_DRAW: u64 = 1 << 56;
    /// Serves a model's header in pieces (`SwarmRequest::ModelHeaderFetch`,
    /// #589) to a node that cannot fetch it from the model's origin. The asker
    /// checks the whole header against the header hash and size in its
    /// manifest (`ModelManifest::header`), which bind it to the same upload as
    /// the parts. An older node cannot decode the request, so a node asks only
    /// a holder advertising this.
    pub const SERVES_MODEL_HEADER: u64 = 1 << 57;

    /// Keeps its processor-held KV cache as 8-bit rows with an f16 scale per
    /// 32 values (FUTURE_WORK #606, llama.cpp's `q8_0`): 17 bytes for every
    /// 16 values where the half cache keeps 32, at every head width that is
    /// whole blocks of 32. NOT in [`ALL`]: advertised, beside
    /// [`KV_HALF_ON_PROCESSOR`], only where the node's settings keep it so. A
    /// coordinator charges such a peer's processor layers the 8-bit cache; a
    /// peer without it is charged the half cache, which over-charges an older
    /// node that keeps 8-bit rows — the safe direction.
    pub const KV_Q8_ON_PROCESSOR: u64 = 1 << 58;

    /// Keeps a finished split reply with its prompt (FUTURE_WORK #433 (3)): it
    /// takes `SwarmMessage::KeepReply` from the request's coordinator in place
    /// of `CancelInference` — the request's cache stored under the keys of its
    /// prompt and reply before it is released, never past where its last
    /// forward began — and answers `SwarmMessage::ReplyKept` with the blocks
    /// it stored. A coordinator sends `KeepReply` only to a segment
    /// advertising this; any other is released as before, and a later turn
    /// reads the reply again there.
    pub const KEEPS_REPLY: u64 = 1 << 59;

    /// Honours a forward asking for its run of layers LOADED ON ITS OWN
    /// (`LayerForward::fresh_slice`, the `0x17` trailer; FUTURE_WORK #574): a
    /// run inside a wider copy this node holds is otherwise served as a view of
    /// that copy (#449), whose card share sits at the copy's FRONT — so a slice
    /// past it runs on the processor. NOT in [`ALL`]: advertised only where the
    /// node honours the ask. A coordinator asks only a peer advertising this,
    /// and the sender gate strips the ask for any other.
    pub const FRESH_SLICE: u64 = 1 << 60;

    /// Reads a prompt pass's hidden-state rows ROTATED and narrowed (dtype tag
    /// 2, `inference::quant::rotated`, FUTURE_WORK #647): each 32-value block
    /// turned by a Walsh-Hadamard transform and kept at 4-8 bits with an f16
    /// scale, a row carrying a massive activation kept Q8_0 — 0.69 bytes a
    /// value at 5 bits where Q8_0 takes 1.06. A node narrows a prompt pass's
    /// rows, a forward's or a result's, only for a peer advertising this; an
    /// older one is sent Q8_0 as before.
    pub const ROTATED_ROWS: u64 = 1 << 61;

    /// Saves a split's prompt also where a first conversation's opening ends
    /// (`PromptCacheHint::opening_blocks`, the `0x18` trailer; FUTURE_WORK
    /// #639): a model whose layers keep a recurrent state restores only at a
    /// position it saved, so a new conversation sharing the opening (an
    /// agent's instructions) otherwise reads it again on every machine. A
    /// coordinator names the opening only to a peer advertising this; the
    /// sender gate strips it for any other, which saves near the prompt's end
    /// as before.
    pub const SPLIT_OPENING_SAVE: u64 = 1 << 62;

    /// Reads a tree of guesses ([`DRAFT_TREES`]) through layers that attend a
    /// SLIDING WINDOW (Gemma 2-4, gpt-oss; FUTURE_WORK #753): each row its own
    /// window, by its position and not by where it lies in the cache. A build
    /// before it refuses such a tree, so a coordinator sends one only to a peer
    /// advertising this, and checks chains with any other.
    ///
    /// ⚠ The LAST bit of this word: the next feature goes in [`More`].
    pub const WINDOWED_TREES: u64 = 1 << 63;

    /// Reads hidden-state rows sent as 8-bit FLOATS (`quant::float8`,
    /// FUTURE_WORK #757), a Gemma's: an older peer is sent Q8_0. It shares
    /// [`WINDOWED_TREES`]' bit: this word is full (#754) and v0.3.360 is the
    /// first release to read either, so no build says one and not the other.
    pub const FLOAT8_ROWS: u64 = WINDOWED_TREES;

    /// The full feature set THIS build implements. Advertised by every node,
    /// with [`KV_HALF_ON_CARD`], [`KV_WINDOW_SLIDES`], [`REQUESTER_GUESSES`],
    /// [`SERVES_SLICES`], [`PROCESSOR_RUN_FIRST`], [`CARD_RANGES`],
    /// [`FLOW_LIVE_ROWS`], [`CARD_RANGES_BY_USE`], [`PROCESSOR_RUNS`],
    /// [`KV_HALF_ON_PROCESSOR`] and [`KV_Q8_ON_PROCESSOR`] beside it where
    /// they apply.
    pub const ALL: u64 = RELAY
        | TENSOR_RELAY
        | PIPELINE_CHAIN
        | PIPELINE_CHAIN_V2
        | FORWARD_ACK
        | RESEND_TOKENS
        | NETWORK_COORDS
        | SESSION_KEY_CONFIRM
        | FORWARD_GENERATED_IDS
        | FORWARD_PRE_EMBEDDED
        | FORWARD_REFUSAL_REASON
        | FORWARD_SAMPLING
        | RESULT_STEP
        | SPEC_WALK_AT_TAIL
        | COUPLED_SAMPLING
        | STREAMED_VERIFY
        | STREAM_AS_ONE_WORK
        | DELEGATED_SPLIT
        | CHAINED_VERIFY
        | SPLIT_PROMPT_CACHE
        | PROMPT_CHUNKS
        | MANIFEST_DIGESTS
        | RELAY_SIGNED
        | PROMPT_ADMISSION
        | IMAGES_AT_MARKERS
        | CHAINED_STREAM
        | DRAFT_TREES
        | CARRIED_ROUTE
        | DRAFT_TREE_FLOW
        | SHARD_BUSY
        | RECURRENT_REWIND
        | STREAM_LOOKAHEAD
        | STREAM_SPARES
        | SERVED_TIME
        | TEMPLATE_VARS
        | JUDGES_THE_COORDINATOR
        | SENDS_BLOCK_ROWS
        | HOP_TIMINGS
        | PROMPT_PROGRESS
        | HOW_SERVED
        | HOW_SERVED_WHY
        | BLOCK_TREES
        | RECURRENT_FLOW
        | DEVICE_SETTINGS
        | SAMPLING_EXTRAS
        | PEX_CIRCUITS
        | HELD_DRAW
        | SERVES_MODEL_HEADER
        | KEEPS_REPLY
        | ROTATED_ROWS
        | SPLIT_OPENING_SAVE
        | WINDOWED_TREES;

    /// Does `advertised` include every bit in `needed`?
    pub fn supports(advertised: u64, needed: u64) -> bool {
        advertised & needed == needed
    }

    /// Every bit by its name, lowest first — what the diagnostics report and
    /// the peers list print, so a peer that lacks one is read without this
    /// file. A new bit is named here too (`every_feature_bit_is_named`).
    pub const NAMED: [(u64, &str); 64] = [
        (RELAY, "RELAY"),
        (TENSOR_RELAY, "TENSOR_RELAY"),
        (PIPELINE_CHAIN, "PIPELINE_CHAIN"),
        (PIPELINE_CHAIN_V2, "PIPELINE_CHAIN_V2"),
        (FORWARD_ACK, "FORWARD_ACK"),
        (RESEND_TOKENS, "RESEND_TOKENS"),
        (NETWORK_COORDS, "NETWORK_COORDS"),
        (SESSION_KEY_CONFIRM, "SESSION_KEY_CONFIRM"),
        (FORWARD_GENERATED_IDS, "FORWARD_GENERATED_IDS"),
        (FORWARD_PRE_EMBEDDED, "FORWARD_PRE_EMBEDDED"),
        (FORWARD_REFUSAL_REASON, "FORWARD_REFUSAL_REASON"),
        (FORWARD_SAMPLING, "FORWARD_SAMPLING"),
        (RESULT_STEP, "RESULT_STEP"),
        (SPEC_WALK_AT_TAIL, "SPEC_WALK_AT_TAIL"),
        (COUPLED_SAMPLING, "COUPLED_SAMPLING"),
        (STREAMED_VERIFY, "STREAMED_VERIFY"),
        (STREAM_AS_ONE_WORK, "STREAM_AS_ONE_WORK"),
        (DELEGATED_SPLIT, "DELEGATED_SPLIT"),
        (CHAINED_VERIFY, "CHAINED_VERIFY"),
        (KV_HALF_ON_CARD, "KV_HALF_ON_CARD"),
        (SPLIT_PROMPT_CACHE, "SPLIT_PROMPT_CACHE"),
        (PROMPT_CHUNKS, "PROMPT_CHUNKS"),
        (KV_WINDOW_SLIDES, "KV_WINDOW_SLIDES"),
        (MANIFEST_DIGESTS, "MANIFEST_DIGESTS"),
        (RELAY_SIGNED, "RELAY_SIGNED"),
        (PROMPT_ADMISSION, "PROMPT_ADMISSION"),
        (IMAGES_AT_MARKERS, "IMAGES_AT_MARKERS"),
        (CHAINED_STREAM, "CHAINED_STREAM"),
        (REQUESTER_GUESSES, "REQUESTER_GUESSES"),
        (DRAFT_TREES, "DRAFT_TREES"),
        (CARRIED_ROUTE, "CARRIED_ROUTE"),
        (DRAFT_TREE_FLOW, "DRAFT_TREE_FLOW"),
        (SHARD_BUSY, "SHARD_BUSY"),
        (RECURRENT_REWIND, "RECURRENT_REWIND"),
        (STREAM_LOOKAHEAD, "STREAM_LOOKAHEAD"),
        (STREAM_SPARES, "STREAM_SPARES"),
        (SERVED_TIME, "SERVED_TIME"),
        (TEMPLATE_VARS, "TEMPLATE_VARS"),
        (JUDGES_THE_COORDINATOR, "JUDGES_THE_COORDINATOR"),
        (SENDS_BLOCK_ROWS, "SENDS_BLOCK_ROWS"),
        (HOP_TIMINGS, "HOP_TIMINGS"),
        (PROMPT_PROGRESS, "PROMPT_PROGRESS"),
        (SERVES_SLICES, "SERVES_SLICES"),
        (HOW_SERVED, "HOW_SERVED"),
        (HOW_SERVED_WHY, "HOW_SERVED_WHY"),
        (PROCESSOR_RUN_FIRST, "PROCESSOR_RUN_FIRST"),
        (BLOCK_TREES, "BLOCK_TREES"),
        (RECURRENT_FLOW, "RECURRENT_FLOW"),
        (CARD_RANGES, "CARD_RANGES"),
        (FLOW_LIVE_ROWS, "FLOW_LIVE_ROWS"),
        (CARD_RANGES_BY_USE, "CARD_RANGES_BY_USE"),
        (PROCESSOR_RUNS, "PROCESSOR_RUNS"),
        (KV_HALF_ON_PROCESSOR, "KV_HALF_ON_PROCESSOR"),
        (DEVICE_SETTINGS, "DEVICE_SETTINGS"),
        (SAMPLING_EXTRAS, "SAMPLING_EXTRAS"),
        (PEX_CIRCUITS, "PEX_CIRCUITS"),
        (HELD_DRAW, "HELD_DRAW"),
        (SERVES_MODEL_HEADER, "SERVES_MODEL_HEADER"),
        (KV_Q8_ON_PROCESSOR, "KV_Q8_ON_PROCESSOR"),
        (KEEPS_REPLY, "KEEPS_REPLY"),
        (FRESH_SLICE, "FRESH_SLICE"),
        (ROTATED_ROWS, "ROTATED_ROWS"),
        (SPLIT_OPENING_SAVE, "SPLIT_OPENING_SAVE"),
        (WINDOWED_TREES, "WINDOWED_TREES"),
    ];

    /// The names of the bits set in `bits`, lowest first.
    pub fn names(bits: u64) -> Vec<&'static str> {
        NAMED
            .iter()
            .filter(|(bit, _)| bits & bit != 0)
            .map(|(_, name)| *name)
            .collect()
    }

    /// The SECOND word of features (`NodeCapability::features_more`, FUTURE_WORK
    /// #754): the first is full. A type of its own, so a feature of one word cannot
    /// be looked for in the other. An older node sends none and reads as none.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    #[serde(transparent)]
    pub struct More(u64);

    impl More {
        /// Reads a message about the swarm sent PACKED (zstd; `network::protocol::
        /// packed`, FUTURE_WORK #806), as gossip and to it alone. A node packs what
        /// it sends one computer when that one says so, and what it gossips when
        /// every computer it is connected to does.
        pub const READS_PACKED: Self = Self(1);

        /// Multiplies weights stored turned, and reads the two formats such uploads
        /// pack them in (FUTURE_WORK #837, the Ternary Bonsai models). An older
        /// computer reads the same file without an error and answers nonsense, so a
        /// request for such a model is never sent to one.
        pub const TURNED_WEIGHTS: Self = Self(1 << 1);

        /// What THIS build implements of the second word.
        pub const ALL: Self = Self(Self::READS_PACKED.0 | Self::TURNED_WEIGHTS.0);

        /// Every one by its name, lowest first, as [`NAMED`] is for the first word.
        pub const NAMED: [(Self, &'static str); 2] = [
            (Self::READS_PACKED, "READS_PACKED"),
            (Self::TURNED_WEIGHTS, "TURNED_WEIGHTS"),
        ];

        /// Does this include everything in `needed`?
        pub fn supports(self, needed: Self) -> bool {
            self.0 & needed.0 == needed.0
        }
    }

    /// The names of what this build has that a node advertising `first` and `more`
    /// does not, lowest first.
    pub fn lacking(first: u64, more: More) -> Vec<&'static str> {
        let mut lacks = names(ALL & !first);
        lacks.extend(
            More::NAMED
                .iter()
                .filter(|(feature, _)| More::ALL.supports(*feature) && !more.supports(*feature))
                .map(|(_, name)| *name),
        );
        lacks
    }
}

/// The parts list a capability carried until #91 (2j): sent EMPTY, and its
/// contents never kept.
///
/// What a peer holds is read from its parts lists (`ShardAnnounce`, the
/// registry they fill) — the capability's copy was ~3/4 of every capability
/// (250 parts ≈ 12.8 KB of JSON), re-sent whole on every republish for any
/// reason, beside the parts list that already carried it. v0.3.298 moved
/// every reader off it; a computer before that release still reads it, and is
/// two releases behind (cut off, `cut_off_for`) by the time this ships.
///
/// The key stays on the wire: a v0.3.298 node requires it (its field has no
/// `#[serde(default)]`). What arrives from such a node is COUNTED, never
/// allocated, so a receiver can still refuse an oversized capability
/// (`capability_fits`) — and nothing can be read from it, which is the point:
/// a reader left on it would see every peer as holding nothing.
/// Prior art: Cassandra's gossiper sends each application state apart and only
/// what is newer than the peer's digest (Scuttlebutt reconciliation) — one
/// state, one message; ours keeps parts in the parts list alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PartsNotListed {
    arrived: usize,
}

impl PartsNotListed {
    /// How many entries the SENDER's list had: 0 from any node of this
    /// release on, up to 1,024 from a v0.3.298 one. Only for a size bound.
    pub fn arrived(&self) -> usize {
        self.arrived
    }
}

impl Serialize for PartsNotListed {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        serializer.serialize_seq(Some(0))?.end()
    }
}

impl<'de> Deserialize<'de> for PartsNotListed {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Count;
        impl<'de> serde::de::Visitor<'de> for Count {
            type Value = PartsNotListed;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a list")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut arrived = 0usize;
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                    arrived = arrived.saturating_add(1);
                }
                Ok(PartsNotListed { arrived })
            }
        }
        deserializer.deserialize_seq(Count)
    }
}

/// A computer's looks for an update that failed, one after the other. A field a
/// later build leaves out reads as its default.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct UpdateTrouble {
    pub looks_failed: u32,
    /// What the last one met: `refused`, `server_error`, `no_answer`, `no_name`
    /// (the name lookup failed), `not_secure` (no TLS connection),
    /// `not_reached` or `unreadable` for GitHub's API, `_then_` the same for its
    /// release page; or `download`, `disk`, `rejected`, `other`. Text, so that a
    /// later build's new word does not cost an older one the whole capability.
    pub met: String,
}

/// What a virtual machine's host returned of the memory it holds, the last time
/// it was asked (the daemon's `balloon`, #793).
/// A field a later build leaves out reads as its default.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HostAsked {
    /// What the host held as the ask began, MB.
    pub held_mb: u64,
    pub wanted_mb: u64,
    pub returned_mb: u64,
    pub took_s: u64,
    /// Why the ask ended: `enough`, `stood_still`, `stood_still_in_use`, `swapping`, `needed_elsewhere`,
    /// `out_of_time`, `interrupted` or `failed`; `asking` while it runs. Text, so that
    /// a later build's new reason does not cost an older one the whole capability.
    pub ended: String,
}

/// What a Mac's graphics did with the prompts its model workers gave them (the
/// daemon's `apple_graphics`, #1), as this release's last worker to say anything
/// said it. A field a later build leaves out reads as its default.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppleGraphics {
    /// `on`, `off`, or `compiling` while macOS makes their kernels ready (and for
    /// good where it never ended). Text, so that a later build's new word does not
    /// cost an older one the whole capability.
    pub state: String,
    /// macOS's major version, whose compiler makes the kernels; no more of it
    /// ([`NodeCapability::os`] says why).
    pub macos: u16,
    /// Why they are off, or the last thing that went wrong: `asked_off` (the owner's
    /// choice), `too_old`, `wrong` (an answer), `went_down` (the Mac started again in
    /// the middle of a command), `ended` (a worker did), `held_the_screen_up`,
    /// `too_long`, `failed`, `refused`, `no_folder`; empty where nothing did.
    pub trouble: String,
    /// How often something went wrong in this release.
    pub troubles: u32,
    pub opened_ms: u32,
    /// A prompt's matrix products, and its attention: the largest kind of call timed
    /// on both sides.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub products: Option<SidesTimed>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attention: Option<SidesTimed>,
    /// Who did the work of the last prompt read there: what says whether they are
    /// used, where the two above say how fast they are.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_prompt: Option<SidesShared>,
}

/// A prompt's matrix products and attention, by who did them and how long they took,
/// and how much of it was read: `tokens`, at most `piece` of them in one go.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SidesShared {
    pub graphics_calls: u32,
    pub processor_calls: u32,
    pub graphics_ms: u32,
    pub processor_ms: u32,
    /// Done by both at once, each a part of the rows.
    pub at_once_calls: u32,
    pub at_once_ms: u32,
    pub tokens: u32,
    pub piece: u32,
}

/// One kind of call as a Mac's graphics and its processor did it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SidesTimed {
    /// Of the prompt, in one call.
    pub rows: u32,
    /// Multiplications in it, in millions.
    pub millions: u32,
    pub graphics_us: u32,
    pub processor_us: u32,
    /// The rows shared by both, working at once (0: not tried).
    pub at_once_us: u32,
    /// The longest a command of any kind kept the graphics.
    pub longest_ms: u32,
    /// The largest error of an answer that was taken, in percent of the one that
    /// would have been refused.
    pub worst_error_pct: u8,
}

/// How a computer's last run of this program ended, where one ended within a day
/// that nobody had asked to (#815). A field a later build leaves out reads as its
/// default.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LastRun {
    /// `killed` (nothing was written: the system or somebody ended the program),
    /// `machine_restarted` (the same, and the computer has started again since),
    /// `failed:` and the subsystem's name, `panicked`; or `stopped` / `updated`
    /// where that was the last one, and an earlier one ended unasked. Text, so that
    /// a later build's new word does not cost an older one the whole capability.
    pub ended: String,
    /// How long it lasted, seconds: as of the last time it said so, up to a tenth
    /// or a health tick (30 s) less than it did.
    pub lived_s: u64,
    /// Runs that ended unasked in the last 24 hours, 200 at the most.
    pub unasked_a_day: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NodeCapability {
    pub node_id: NodeId,
    pub gpu: Option<GpuInfo>,
    /// What this node's processor is, for a node that has no graphics card —
    /// and for one that does, since the processor still runs anything the card
    /// cannot hold.
    ///
    /// A graphics card has been described in full since the beginning
    /// ([`GpuInfo`]), while the processor had no representation at all, so a
    /// peer without a card appeared in the dashboard as the bare word "CPU".
    /// Every such machine looked identical to every other, from a fanless
    /// mini-PC to a sixteen-core server.
    ///
    /// Carries the same kind of information the card already does, and no more.
    /// Deliberately NOT the fingerprinting material the `os` field declines to
    /// send: a processor model is the hardware doing the work, which is exactly
    /// what a peer needs to judge, whereas an operating-system build number
    /// identifies the install rather than the machine.
    ///
    /// `#[serde(default)]` → `None` from a node predating the field, which
    /// renders as it always did rather than being guessed at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu: Option<CpuInfo>,
    pub ram_total_mb: u64,
    /// The operating system's free-memory reading. A peer reads it only through
    /// `memory_for_model_layers_mb`, so a node does not republish a change to it
    /// that reader would not see (`capability_news` in the node's health
    /// monitor): a new reader gets it up to five minutes stale.
    pub ram_available_mb: u64,
    /// How much system memory this node will actually let a model take right
    /// now — its own admission ceiling, not the operating system's free-memory
    /// reading.
    ///
    /// The two differ by a lot and always in the same direction. A node sizes
    /// a swap-safe budget from its total RAM and its contribution level, so an
    /// 8 GB machine at the default level admits about 4 GB; `ram_available_mb`
    /// is `sysinfo`'s raw figure with no margin at all. A scheduler routing on
    /// the raw number offers segments that the receiving node's own gate then
    /// refuses — measured, twice against one peer inside two seconds, at 46
    /// then 28 layers, each costing a round trip before the refusal was known
    /// (report #022).
    ///
    /// `None` from a node predating the field, and `None` on a node whose
    /// models go to a graphics card (`vram_available_mb` answers for those).
    /// Unknown never excludes: a reader falls back to `ram_available_mb` and
    /// behaves exactly as it did before this field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram_model_budget_mb: Option<u64>,
    /// The room for models this computer has HAD lately, MB, by its own
    /// reckoning (#550): through each half hour, the least `ram_model_budget_mb`
    /// plus what its idle workers would give back; the largest of those over
    /// the last six hours, this half hour's least so far included. A figure
    /// that swings within each half hour counts at its low.
    ///
    /// Carrying counts a holder by it (`coverage::carry_layers`), and a carrier
    /// is elected by every computer from the same counts, so the count must be
    /// one every computer reads the same: built by each from what it happened
    /// to hear, one up for hours and one just started elected different
    /// carriers, or none (review of #550, 2026-12-15). Moves within the
    /// memory deadband are not news (`health::monitor::capability_news`).
    ///
    /// `None` from a node predating the field, and wherever
    /// `ram_model_budget_mb` is `None` (a node whose models go to a card).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram_room_stood_mb: Option<u64>,
    pub disk_available_mb: u64,
    pub bandwidth_mbps: f32,
    /// Always sent empty, never read ([`PartsNotListed`]): a peer's parts
    /// come from its parts lists. `default` so a later release may leave the
    /// key off once no v0.3.298 node, which requires it, can connect.
    #[serde(default)]
    pub hosted_shards: PartsNotListed,
    pub max_contribution: ContributionLevel,
    /// The one limit this node serves model parts under, in Mbit/s, shared by
    /// every part it sends (its `UploadPacer`); `Some(0)` means no limit set.
    /// What a downloader reads to choose where to ask for a part (#517). An
    /// older node sends nothing (`#[serde(default)]`, the additive rule) and
    /// its limit is guessed from `max_contribution` instead, which misses an
    /// owner's own setting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part_upload_mbps: Option<u64>,
    /// Parts this node sends to a computer on its own local network are not
    /// held to `part_upload_mbps` (#775): the limit is there for its owner's
    /// internet connection, which they never touch. What a downloader on the
    /// same network reads to ask it first. An older node says nothing: false.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub home_parts_unlimited: bool,
    pub uptime_seconds: u64,
    pub version: String,
    /// Voluntary ISO 3166-1 alpha-2 country code (e.g. "US", "DE").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    /// This node's Vivaldi network coordinate, so ANY reader can estimate the
    /// round trip between this node and another — including two peers neither
    /// of which is the reader.
    ///
    /// That estimate is the one fact the routing cost model never had: it
    /// prices each candidate by the reader's OWN round trip to it, so a chain
    /// of peers in one city and a chain spanning three continents came out the
    /// same. `region` is the coarse stand-in (same / adjacent / distant) and
    /// stays as the fallback.
    ///
    /// `None` from a node predating the field, and `None` on a node whose
    /// coordinate has not settled yet (`NetworkCoord::is_usable`) — a reader
    /// falls back to exactly what it did before, so unknown never excludes.
    /// Gated by [`features::NETWORK_COORDS`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coord: Option<crate::netcoord::NetworkCoord>,
    /// Estimated tokens/s for a 7B Q4 model based on GPU memory bandwidth.
    /// Used by the scheduler as a speed tie-breaker.
    #[serde(default)]
    pub est_tokens_per_sec_7b: f32,
    /// Operating-system family this node runs on — `linux` | `windows` |
    /// `macos` | other `std::env::consts::OS` value.
    ///
    /// Display and filtering only; nothing routes on it. Deliberately the OS
    /// *family* and not a version or build string: the leaderboard wants "what
    /// kind of machines make up this network", and a precise OS build is
    /// fingerprinting material that would be gossiped to every peer forever
    /// for no functional gain.
    ///
    /// `#[serde(default)]` → `None` from a node predating the field, which
    /// renders as "unknown" rather than being guessed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub os: Option<String>,
    /// What the sender timed of OTHER computers, per layer. **Sent empty and
    /// read by nothing since 2026-12-23** (#708): it describes the sender's path
    /// to them, and passed on from node to node it became a figure no one had
    /// measured. Kept for the announcements of older nodes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub observed_latencies: Vec<LatencyObservation>,
    /// This node's measured minimum round trip to each of its nearest
    /// connected peers, at most [`MOST_RTT_MINIMA_SENT`], each rounded UP to
    /// [`RTT_MINIMUM_STEP_MS`] (FUTURE_WORK #540, `docs/plans/regional_chains.md`
    /// § 5 phase 2).
    ///
    /// Why: a region of computers must be read from MEASURED pair minima, not
    /// network coordinates — simulated on the 12-02 fleet, coordinate noise
    /// moved a computer in or out of its region 2.5-9.8 times an hour, measured
    /// minima never. Only the two ends of a pair can measure it, so each
    /// publishes its own; a third computer could not read Australia↔Belgium at all.
    ///
    /// A computer speaks only for pairs it is one end of, and a reader takes a
    /// pair only where BOTH ends published it, at the LARGER of the two
    /// (`SharedState::pair_min_rtt_ms`): a pair with one honest end never reads
    /// nearer than that end measured. Two colluding computers can still say
    /// anything of their OWN pair, so a region must judge every pair of its
    /// members, never a chain of pairs; and an absent pair is unknown, never
    /// far (security review 2026-12-06). Prior art: Veracity (Sherr, Loo, Blaze 2009)
    /// verifies coordinates by peers' votes, and the frog-boiling attack
    /// (Chan-Tin et al., TISSEC 2011) shows a consistent liar passes any
    /// check that rejects only what does not fit — so nothing here is judged
    /// by fit; each end's word is bounded by the other's. Pharos keeps a
    /// second, local tier of measurements beside its global coordinates.
    ///
    /// A moving figure is not news (`capability_news`): it rides the next
    /// round; the list first filling or emptying is. A
    /// reader keeps at most [`MOST_RTT_MINIMA_KEPT`], finite and in range
    /// ([`NodeCapability::keep_rtt_minima_bounded`]); an older build sends none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rtt_minima: Vec<RttMinimum>,
    /// NETWORKING_PLAN Phase 1 — this node will forward inference messages
    /// between two peers that cannot reach each other directly (it is
    /// publicly reachable and opted into relaying, e.g. an `--anchor`). Peers
    /// gate relay use on this flag before wrapping traffic for it, so the
    /// capability is negotiated, never assumed. `#[serde(default)]` (false)
    /// means an older node advertising no flag is simply never used as a relay.
    #[serde(default)]
    pub relay_capable: bool,
    /// Wire-protocol epoch this node speaks (see [`PROTOCOL_VERSION`]).
    /// `#[serde(default)]` (0) marks a pre-negotiation node.
    #[serde(default)]
    pub protocol_version: u16,
    /// Bitfield of optional protocol features this node implements (see
    /// [`features`]). A sender gates an optional/new message type on the
    /// recipient advertising the matching bit, so evolution stays additive and
    /// an older node is never handed a variant it can't decode. `0` (default)
    /// means "advertises no optional features" — the safe pre-negotiation base.
    #[serde(default)]
    pub features: u64,
    /// The features past [`Self::features`]' 64 (see [`features::More`]), asked the
    /// same way.
    #[serde(default)]
    pub features_more: features::More,
    /// NETWORKING_PLAN Phase 3 — the relay-capable peers this node is currently
    /// connected to (bounded). Lets a sender that can't reach this node directly
    /// pick a relay the node is ALSO connected to, so the forward actually
    /// lands — the mechanism that makes multiple relays work rather than all
    /// traffic funnelling through one anchor. Empty (default) → the sender falls
    /// back to any relay it is connected to.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub relay_reservations: Vec<NodeId>,
    /// This node runs in `--anchor` mode: a dedicated bootstrap/relay node that
    /// never serves inference and hosts no shards.
    ///
    /// Advertised so the dashboard can label it, because an anchor is otherwise
    /// indistinguishable from an ordinary peer that happens to hold nothing —
    /// which is exactly what a struggling node looks like. Deliberately NOT
    /// inferred from relaying on and holding no parts: an ordinary
    /// node that has relaying on and has not acquired a shard yet matches that
    /// too, and mislabelling it "anchor" would be worse than no label.
    ///
    /// `#[serde(default)]` (false) so a node on an older build simply carries
    /// no label, per the additive-evolution rule.
    #[serde(default)]
    pub anchor_mode: bool,

    /// Can this node run inference work **right now**?
    ///
    /// `false` means peers should route inference elsewhere, however much
    /// memory or how many shards it advertises. After an outage it keeps
    /// serving SHARDS: a byte-range read needs no worker, and a node in this
    /// state is still the most useful thing it can be.
    ///
    /// Two outages set it, both reporting themselves as health (see
    /// `SharedState::inference_outage`):
    ///
    /// - the graphics stack died under a running node, so no worker of any kind
    ///   starts — this binary links `libcuda`, so a processor-only worker fails
    ///   in the loader exactly as a card-bound one does;
    /// - the message dispatcher has stopped consuming, so nothing inbound is
    ///   reaching this node in the first place.
    ///
    /// And one that is a choice, not an outage: the node's connection is
    /// metered (a phone's hotspot, a mobile plan), where it takes no new work
    /// for other computers and serves no parts (#277). It runs its owner's
    /// requests as ever.
    ///
    /// **`#[serde(default)]` must answer `true`, not `false`.** A node on an
    /// older build advertises nothing here, and reading that silence as "cannot
    /// serve" would route around every peer that has not upgraded — the exact
    /// failure `resident_layers`' third state exists to avoid. Unknown means
    /// "no reason to think otherwise", as it does for every other field here.
    #[serde(default = "serving_inference_unless_told_otherwise")]
    pub can_serve_inference: bool,

    /// WHY [`Self::can_serve_inference`] is false, as a short key —
    /// `graphics_gone`, `stalled`, `metered`, `cooling` or `updating` — and
    /// absent while it is true (or from an older build). Shown, never planned
    /// by. A 16 GB card holding the swarm's popular models was no candidate
    /// on 2026-11-19 and nothing on this side of the wire could say which of
    /// the five it was (Kubernetes' pod condition carries a `reason` beside
    /// its status for the same need).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inference_held_because: Option<String>,

    /// Does this node fetch parts for the swarm on its own (auto-manage on)?
    ///
    /// A peer list shows "Auto-manage off" so a computer that shares only
    /// what its owner downloaded by hand — or nothing — can be told from one
    /// still fetching its first parts. And a computer that says `false` is
    /// handed no part to FETCH (2026-11-04, #400: no download-ring positions,
    /// no carrier's lease, no chain segment it lacks —
    /// `auto_manage::coverage::fetches_parts`); saying so falsely only takes
    /// it out of that share. Never a routing or admission input: whether a
    /// computer may use the swarm is judged on the parts it HOLDS (its
    /// parts lists), which a setting cannot fake for a released build
    /// (`daemon::state::swarm_use`). `None` = an older build, which says
    /// nothing (`#[serde(default)]`, the additive rule) and is handed parts
    /// as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_manage: Option<bool>,

    /// Does this node install updates on its own (`[updates] mode = "install"`,
    /// the default)? For DISPLAY only, beside `version`: a peer list shows
    /// "Updates off" so a computer falling behind by choice can be told from
    /// one an update has not reached yet. `None` = an older build.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updates_itself: Option<bool>,

    /// Why it does not get its updates, while its looks for one fail. For
    /// DISPLAY only: a computer that stayed a release behind for hours, with
    /// updates on, could not be told from one the update had not reached yet.
    /// Absent while its looks work, and from an older build. Boxed: rare, and
    /// this struct travels inside every message's enum.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub update_trouble: Option<Box<UpdateTrouble>>,

    /// Why the driver's library does not say what this computer's card holds:
    /// NVIDIA's own number (18: the driver was updated, the computer not restarted
    /// since), or below zero ours (-1 no library, -2 no answer). For DISPLAY only:
    /// a 12 GB card that worked was offered as 0 MB free for hours, and nothing that
    /// crossed the wire said why (2027-01-02). Absent while it is read, without a
    /// card, and from an older build.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card_unread: Option<i32>,

    /// How its last run ended, for a day after one ended unasked. For DISPLAY only:
    /// a computer that left and came back 62 times in an hour could not be told from
    /// one with a bad line, nor a program that was killed from one that failed.
    /// Absent otherwise, and from an older build. Boxed like the field above.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_run: Option<Box<LastRun>>,

    /// This computer's storage for parts: its limit, what it holds, and what of
    /// that it would give back for a part of a model people ask for more
    /// (#400, 2026-11-14). A peer hands it a part to FETCH by this
    /// (`auto_manage::coverage::room_to_fetch_bytes`), never by its free disk:
    /// a computer at its 25 GB limit with 779 GB free was planned 24 layers of
    /// a 70B it would never fetch, held them 20 minutes, was passed over two
    /// hours and planned again. Kubernetes' kubelet publishes its
    /// `DiskPressure` the same way, in the node's status, for the scheduler to
    /// read. A claim, like every field here: saying less only takes it out of
    /// its share, saying more only gets it planned what it will not fetch, as
    /// before. `None` = an older build, whose free disk (`disk_available_mb`)
    /// is read as its room, as before (`#[serde(default)]`, the additive rule).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub storage: Option<StorageRoom>,

    /// The swarm's use of each model this computer holds a part of, as it saw
    /// it, and the models it gave back because nobody ran them ([`ModelServed`],
    /// FUTURE_WORK #452) — what decides whether the swarm KEEPS a model
    /// (`auto_manage::unused::nobody_runs`). `None` = an older build, which
    /// says nothing: a model it holds is not judged unused while it is
    /// connected (`#[serde(default)]`, the additive rule).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub models_served: Option<Vec<ModelServed>>,

    /// Layers of each model this node currently has LOADED, by model id.
    ///
    /// Its parts lists say what is on disk; this says what is in memory right
    /// now and therefore already paid for. The distinction decides how a peer's
    /// spare capacity is priced: a node already serving a model has paid for the
    /// weights it is holding, and charging it for them again routes around the
    /// one machine best placed to answer (gotcha #329). Exempting EVERY layer
    /// instead, which is what a bare "is it warm" flag forces, credits it with
    /// weights it has not paid for.
    ///
    /// Petals announces the same thing for the same reason — each server
    /// publishes the contiguous blocks it is actively serving, not the blocks it
    /// could load — and clients route over those announcements
    /// (<https://arxiv.org/pdf/2209.01188>).
    ///
    /// `#[serde(default)]` (empty) per the additive-evolution rule. **Empty is
    /// ambiguous on purpose**: it means "this node said nothing about residency",
    /// which is true both of an older build and of a node with nothing loaded.
    /// A consumer must therefore treat a model's ABSENCE as no information and
    /// fall back to whatever it did before, never as proof the model is cold —
    /// reading absence as "not resident" would route around every peer running
    /// an older build, which is the failure the additive rule exists to prevent.
    #[serde(default)]
    pub resident_layers: Vec<ResidentModelLayers>,

    /// How this node's last model workers ENDED in the last day, oldest
    /// first, at most [`MOST_WORKER_ENDS`] (#551): which model, when, after how long, and
    /// whether this node stopped it or it died — exited, a fatal error (most
    /// often the card out of memory) or lost. Shown, never planned by.
    ///
    /// Why: a peer's worker ending under a swarm load was invisible from every
    /// other computer. On 2026-12-05 a peer's 14B left its card within 35 s of
    /// answering a conversation's first turn and loaded again for the second
    /// with a gigabyte less card free (37 → 32 layers on the card), and no
    /// field said whether it was stopped or crashed; on 12-04 a newcomer's
    /// request died on another peer's cold load the same way. Kubernetes keeps
    /// each container's `lastState.terminated` (`reason`, `exitCode`,
    /// `finishedAt`) on its status for the same need.
    ///
    /// `#[serde(default)]` (empty) for an older build; a reader keeps at most
    /// [`MOST_WORKER_ENDS`] ([`NodeCapability::keep_worker_ends_bounded`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub worker_ends: Vec<WorkerEnd>,

    /// The parts this node's OWN rules took or gave back in the last day,
    /// oldest first, at most [`MOST_PART_MOVES`], each with the rule that did
    /// it. What its owner downloaded or removed is never in it. Shown, never
    /// planned by.
    ///
    /// Why: a peer's parts lists say WHAT it holds, so the swarm saw parts come
    /// and go and no computer could say why. On 2026-12-22 eight computers
    /// gave back and took dozens of parts in a day; the cause was found for
    /// the one whose log could be read, and for no other. Kubernetes keeps an
    /// evicted pod's `status.reason` for the same need.
    ///
    /// `#[serde(default)]` (empty) for an older build; a reader keeps at most
    /// [`MOST_PART_MOVES`] ([`NodeCapability::keep_part_moves_bounded`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub part_moves: Vec<PartMove>,

    /// The run of each model this node's OWN placement last gave it
    /// (`coverage::card_ranges`), at most [`MOST_PLANNED_RUNS`]. Shown, never
    /// planned by: every node plans for itself.
    ///
    /// Why: a 12 GB card with room for a 12B's 48 layers held its last four
    /// for days, and from here "it was planned four", "it cannot fetch the
    /// rest" and "it plans nothing for it" read alike (#773, 2026-12-26).
    ///
    /// `#[serde(default)]` (empty) for an older build, and where nothing is
    /// planned; a reader keeps at most [`MOST_PLANNED_RUNS`]
    /// ([`NodeCapability::keep_planned_runs_bounded`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub planned_runs: Vec<PlannedRun>,

    /// The longest conversation this node serves for ANY model, before each
    /// model's own declared limit: its `inference.max_seq_len_override`, or the
    /// shipped default cap when that is unset. What it serves for a given model
    /// is this capped by the model's declared context
    /// (`split::effective_context_length_with`).
    ///
    /// Exists so a coordinator can know, before sending a prompt, that a peer
    /// will refuse it. Without it the limit was known only to the peer, which
    /// refused minutes into the prompt pass — and the coordinator read the
    /// refusal as the request's own fault and gave up on a segment that had a
    /// standby (field report, 2026-09-25).
    ///
    /// `None` from a node predating the field, and `None` must mean UNKNOWN:
    /// such a node is still a candidate, exactly as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_ceiling_tokens: Option<u32>,

    /// How long this node takes to read one GiB of a model into memory, from
    /// its own loads (an average; the daemon's `process_pool::LoadRate`).
    ///
    /// A peer that must first LOAD a model was predicted like a warm one — 4.5 s
    /// predicted, 46 s taken (FUTURE_WORK #129) — and loads differ twentyfold
    /// between machines, so a coordinator prices a cold candidate's load with
    /// the candidate's own figure, as ServerlessLLM (OSDI '24) schedules on each
    /// server's measured loading speed.
    ///
    /// `None` from a node predating the field or one that has not yet timed a
    /// load; a coordinator then uses its prior. Never zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_load_ms_per_gib: Option<u32>,

    /// How this virtual machine's last ask of its host for memory went (#793).
    /// Shown, never planned by: what came back is in the memory it offers.
    /// `None` on every other machine, and from an older node. Boxed: next to no
    /// node has one, and every message is as large as this struct.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_asked: Option<Box<HostAsked>>,

    /// What this Mac's graphics did with its prompts (#1). Shown, never planned by:
    /// a node's speed is what it was timed at. `None` from an older node, from one
    /// that is no Mac, and from a Mac that has run no model since it was updated.
    ///
    /// Why: they are used without anybody asking for them, on computers nobody here
    /// can look at, and a wrong answer or a slower side would show nowhere else.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub apple_graphics: Option<Box<AppleGraphics>>,

    /// The most memory this node could EVER give one model, in MB: its
    /// admission ceiling with nothing else loaded — the system-memory cap
    /// (`resources.max_ram_mb`, or the size it was auto-sized to), plus the
    /// graphics budget where models go to a card (whose loader splits a model
    /// across the two). Not what is free now: that is
    /// [`Self::memory_for_model_layers_mb`], which a stale reading or an idle
    /// model can leave below what admission will actually grant.
    ///
    /// A coordinator may plan past a peer's CURRENT figure, because memory may
    /// have been freed since it was sent; it never plans past this one, which
    /// no amount of freeing can raise. On v0.3.229 a 6 GB processor-only peer
    /// capped at 5200 MB was handed a model needing 6688 MB, and refused it
    /// 8.8 s later from another continent (a tester's report, 2026-10-07).
    ///
    /// `None` from a node predating the field: unknown, never "no room".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_memory_ceiling_mb: Option<u64>,

    /// On a node whose models go to a graphics card: the system memory a
    /// segment's PROCESSOR share may take now, in MB — what its RAM admission
    /// grants the swarm's work, less what is committed there. A segment wider
    /// than the card holds is split by its loader, the first layers on the
    /// card and the rest on the processor, each share charged to its own
    /// memory, so a coordinator may plan such a node the layers its card takes
    /// PLUS the layers this buys, the latter priced at
    /// [`Self::processor_tokens_per_sec_7b`]. llama.cpp counts every device
    /// of a machine, its processor's memory included, when it spreads a model
    /// across them.
    ///
    /// Without it a card node offered its card alone: a 12 GB card already
    /// holding other work, with 24 GB of system memory free beside it, offered
    /// room for 2 of a 70B's 80 layers, and no route fitted (2026-10-25).
    ///
    /// `None` from a node without a card (`ram_model_budget_mb` is its whole
    /// answer), from a card node whose loader does not split a model, and from
    /// an older node: then the card alone, as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine_room_beside_card_mb: Option<u64>,

    /// On a node whose models go to a graphics card: the card memory a NEW
    /// model's load is admitted against now, in MB — its card budget for the
    /// swarm's work (the card less what other programs hold and the reserve
    /// its contribution level keeps back) less what its own models have
    /// committed there. The card's half of what [`Self::machine_room_beside_card_mb`]
    /// is for system memory: the room the node will HONOUR, where
    /// `gpu.vram_available_mb` is the driver's free figure, the reserve
    /// included.
    ///
    /// Without it a coordinator priced a peer that must first load a model by
    /// the driver's figure: Llama 3.3 70B was planned 60 layers on a 12 GB card
    /// whose own load would take 54, and the peer refused before the prompt
    /// pass — a wasted attempt and a re-plan on every cold request
    /// (FUTURE_WORK #483 (b) D1, 2026-11-20). Kubernetes' rule: a node
    /// publishes its Allocatable, and the scheduler and the node's admission
    /// weigh the same request against it.
    ///
    /// `None` from a node without a card, from one whose card budget cannot be
    /// read, and from an older node: then the driver's figure, as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card_room_mb: Option<u64>,

    /// On a node whose models go to a graphics card: the card memory its
    /// models may hold at most, in MB — its card budget for the swarm's work
    /// (the reserve its contribution level keeps back taken off) with the
    /// LEAST that other programs held on the card over the last hours, and
    /// nothing taken off for its own models. What a planner sizes a run of
    /// parts kept for this card by (`near_chain::Devices::of`): where
    /// [`Self::card_room_mb`] is the room for a load NOW, this is the most a
    /// card can be given across loads, steady while a game holds the card for
    /// an hour.
    ///
    /// Without it card ranges were sized by `gpu.vram_total_mb`: a 12 GB card
    /// was planned 44 layers of Qwen3.8-27B where its load placed 32 with
    /// 9,840 MB free (2026-11-30), and an 8 GB card with a 6,676 MB budget 30
    /// where ~24 fit — the rest of each run sat on disk or on a processor.
    /// Prior art: Kubernetes' node Allocatable (capacity less kube-reserved,
    /// system-reserved and the eviction threshold, published by the node and
    /// never over-subscribed by the scheduler, apart from what pods request
    /// now — `card_room_mb`'s part); Petals sizes a server's blocks from its
    /// accelerator's memory (`_choose_num_blocks`); a capacity is read at its
    /// best (`GoodputEstimator` keeps a maximum).
    ///
    /// `None` from a node without a card, from one whose card budget cannot be
    /// read, and from an older node: then `gpu.vram_total_mb`, as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card_budget_mb: Option<u64>,

    /// This node's PROCESSOR speed, in the units of `est_tokens_per_sec_7b` —
    /// which on a card node is the card's. What a layer planned into
    /// [`Self::machine_room_beside_card_mb`] runs at. Stated beside that field
    /// and `None` wherever it is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub processor_tokens_per_sec_7b: Option<f32>,

    /// When the node built this capability, in Unix milliseconds by ITS clock.
    /// A capability is signed by its sender only as a gossip message, and any
    /// peer can publish a recorded one again; a receiver holding a capability
    /// of the same version stamped later keeps it (`swarm_use::
    /// capability_may_replace`), so a replay cannot put back old parts,
    /// residency or memory figures (FUTURE_WORK #402). Never news by itself
    /// (`health::monitor::capability_news`), and only compared with the same
    /// node's own stamps — never read as a time.
    ///
    /// Prior art: libp2p's routing records (specs RFC 0003) — `seq` MUST
    /// increase with each new record, a receiver takes only one greater than
    /// it holds, and the clock MAY be the `seq` so nothing is kept across
    /// restarts.
    ///
    /// `0` from a node predating the field: unordered, taken as before.
    #[serde(default)]
    pub issued_at_ms: u64,
}

/// What a computer's storage limit leaves it room to fetch
/// ([`NodeCapability::storage`], #400). Whole megabytes; every figure is the
/// computer's own word.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StorageRoom {
    /// The most it holds of model parts, MB (`auto_manage::storage_budget`).
    pub limit_mb: u64,
    /// What it holds now, MB — everything under its models directory.
    pub held_mb: u64,
    /// What of that it would give back for a part of a model people ask for
    /// more, MB: copies other computers keep enough of, not loaded, not its
    /// owner's choice (`prune::spare_for_any_room`) — judged on what other
    /// computers can see, never on its owner's own use of a model.
    #[serde(default)]
    pub spare_mb: u64,
    /// What set the limit, for display.
    #[serde(default)]
    pub limited_by: StorageLimitKind,
    /// What it keeps of the rest, by the kind of rule that keeps it — display
    /// only: a full computer said how little it would give back, and nothing on
    /// any other computer could say why (2026-12-25).
    #[serde(default, skip_serializing_if = "StorageKept::is_empty")]
    pub kept: StorageKept,
}

/// What a computer would not give back for a part people ask for
/// ([`StorageRoom::kept`]), in whole megabytes, judged as
/// [`StorageRoom::spare_mb`] is: on what other computers can see.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct StorageKept {
    /// Its owner's choice: a model kept, a part locked or pinned, prompt
    /// privacy, or giving parts back turned off.
    pub owner_mb: u64,
    /// What a model needs to run at all, and a run of layers its card holds.
    pub runs_mb: u64,
    /// The copies the network keeps of a model nobody ran lately.
    pub quiet_mb: u64,
    /// Too few other computers hold the part.
    pub copies_mb: u64,
}

impl StorageKept {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

impl StorageRoom {
    /// MB it fetches into without giving anything back.
    pub fn free_mb(&self) -> u64 {
        self.limit_mb.saturating_sub(self.held_mb)
    }

    /// MB it may be handed to fetch for a part of a model people ask for more:
    /// what is free, and what it would give back.
    pub fn room_mb(&self) -> u64 {
        self.free_mb().saturating_add(self.spare_mb)
    }

    /// No room for one more part, given back or free
    /// ([`StorageRoom::ROOM_FOR_A_PART_MB`]): what a peer list shows as
    /// "Storage full".
    pub fn full(&self) -> bool {
        self.room_mb() < Self::ROOM_FOR_A_PART_MB
    }

    /// About one part of a mid-sized model, MB: less room than this takes no
    /// part at all.
    pub const ROOM_FOR_A_PART_MB: u64 = 1024;
}

/// What set a computer's storage limit ([`StorageRoom::limited_by`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StorageLimitKind {
    /// Its owner set the limit (`auto_manage.max_storage_mb`).
    Setting,
    /// A share of its disk limit, by how much it contributes.
    ShareOfDisk,
    /// Its disk limit (`resources.max_disk_mb`).
    DiskLimit,
    /// Its disk itself is nearly full.
    FreeDisk,
    /// No limit is set, so it holds nothing it fetches by itself.
    NoneSet,
    /// A kind a newer build names, or none said.
    #[default]
    #[serde(other)]
    Unknown,
}

/// What a computer saw of the SWARM's use of one model it holds, or that it
/// gave the model back because nobody ran it ([`NodeCapability::models_served`],
/// FUTURE_WORK #452). The swarm's own statistic, kept apart from what people
/// outside it run (HuggingFace's list — what the swarm TRIES) and from the
/// owner's own use, which is never sent (#389 (a)): only work served FOR
/// ANOTHER computer counts, as in the demand a node gossips. Every time is
/// Unix seconds by the sender's clock cut to the start of its day
/// ([`ModelServed::day_of`] — a week's window needs no finer, and a day says
/// less of who asked when); `0` = none. A claim, like every field: saying a
/// model was served keeps it a window longer, saying one was given back keeps
/// others from TRYING it on popularity alone — a request still brings it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ModelServed {
    pub model_id: String,
    /// The day it began holding a part of the model under a build that
    /// records use; `0` = it holds none (a give-back record).
    #[serde(default)]
    pub held_since: i64,
    /// The last day it served the model for another computer.
    #[serde(default)]
    pub served: i64,
    /// The day it gave every part back because nobody ran it.
    #[serde(default)]
    pub gave_back_unused: i64,
    /// The first whole day its record of `served` covers, where that began
    /// AFTER it began holding — it updated from a build that did not record
    /// serving for others, so what it served before is not known; `0` = the
    /// record covers every day since `held_since`. Until it covers the window
    /// a reader takes it as unable to say the model went unserved.
    #[serde(default)]
    pub served_since: i64,
}

impl ModelServed {
    /// The most entries a receiver reads from one capability: a computer
    /// holds a part of at most this many models it reports, and the rest of
    /// a longer list is not read (`dispatch::capability_fits`).
    pub const MOST_ENTRIES: usize = 512;

    /// `unix_secs` cut to the start of its day (UTC); `0` stays `0`.
    pub fn day_of(unix_secs: i64) -> i64 {
        if unix_secs <= 0 {
            0
        } else {
            unix_secs - unix_secs.rem_euclid(86_400)
        }
    }
}

/// The serde default for [`NodeCapability::can_serve_inference`].
///
/// Named rather than `|| true` so the reason survives: a node that says nothing
/// is not a node that has said no. See the field's own documentation.
fn serving_inference_unless_told_otherwise() -> bool {
    true
}

/// The most worker ends a node publishes, and a reader keeps
/// ([`NodeCapability::worker_ends`]).
pub const MOST_WORKER_ENDS: usize = 8;

/// The longest model id a reader keeps in a [`WorkerEnd`] — the bound the
/// parts lists hold model ids to.
pub const MOST_WORKER_END_MODEL_ID_BYTES: usize = 256;

/// One model worker's end on the node that ran it
/// ([`NodeCapability::worker_ends`]).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct WorkerEnd {
    pub model_id: String,
    /// When it ended, Unix seconds by that node's clock.
    pub at: i64,
    /// How long the worker had run, seconds.
    pub ran_secs: u64,
    pub how: WorkerEndKind,
}

/// How a model worker ended ([`WorkerEnd::how`]).
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum WorkerEndKind {
    /// Its node stopped it: idle, to give its memory to another model,
    /// replaced by a worker of another shape, or by its owner.
    Stopped,
    /// Its process exited on its own — a crash, the system's out-of-memory
    /// killer, or a person closing it.
    Exited,
    /// It reported an error it cannot go on from, most often the card out of
    /// memory; its node ended it.
    Fatal,
    /// Its connection closed, or a message to it could not be sent.
    LostContact,
    /// A kind a newer build names.
    #[serde(other)]
    Unknown,
}

/// The most part moves a node publishes, and a reader keeps
/// ([`NodeCapability::part_moves`]).
pub const MOST_PART_MOVES: usize = 16;

/// One part a node's own rules took or gave back
/// ([`NodeCapability::part_moves`]).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct PartMove {
    pub model_id: String,
    pub part: u32,
    /// When, Unix seconds by that node's clock: a fetch as it began, a
    /// give-back as the file went.
    pub at: i64,
    pub how: PartMoveKind,
    /// Of a part fetched from other computers and checked: how fast it came,
    /// in kbit/s from [`Self::at`] until it had landed, its wait for a sender
    /// included. `None` while it is on its way, for a part from its origin,
    /// and from an older build.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kbps: Option<u32>,
    /// Did more than one computer send it — it moved off a slow one (#774), or
    /// was begun again from what an earlier attempt had left?
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub from_several: bool,
}

/// The most planned runs a node publishes, and a reader keeps
/// ([`NodeCapability::planned_runs`]).
pub const MOST_PLANNED_RUNS: usize = 8;

/// The layers `[start, end)` of one model a node's own placement gave it
/// ([`NodeCapability::planned_runs`]).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct PlannedRun {
    pub model_id: String,
    pub start: u32,
    pub end: u32,
}

/// The rule that moved a part ([`PartMove::how`]): `took_…` began a fetch,
/// `gave_back_…` deleted this node's copy.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PartMoveKind {
    /// No computer held it.
    TookAHole,
    /// This node's place in a chain, a card's run or a model it carries.
    TookItsPlace,
    /// Too few computers held it, of a model people run.
    TookAScarcePart,
    /// To share enough parts to use the swarm.
    TookToUseTheSwarm,
    /// One more copy, short of the target for that model.
    TookAnotherCopy,
    /// Past this node's storage limit, or its disk short of the reserve.
    GaveBackOverTheLimit,
    /// Room for a part the swarm was shorter of.
    GaveBackForRoom,
    /// Nobody ran the model.
    GaveBackUnused,
    /// More copies than the target for that model.
    GaveBackASpareCopy,
    /// A kind a newer build names.
    #[serde(other)]
    Unknown,
}

impl PartMoveKind {
    /// Did the part leave the node?
    pub fn gave_back(self) -> bool {
        matches!(
            self,
            Self::GaveBackOverTheLimit
                | Self::GaveBackForRoom
                | Self::GaveBackUnused
                | Self::GaveBackASpareCopy
        )
    }
}

/// `text` as a reader keeps a word another computer chose: ours or a later build's,
/// never a text of its own.
fn keep_a_word(text: &mut String, longest: usize) {
    let a_word = text.len() <= longest && text.bytes().all(|b| b.is_ascii_lowercase() || b == b'_');
    if !a_word {
        text.clear();
    }
}

impl NodeCapability {
    /// A peer's [`Self::part_moves`] as a reader keeps them: the newest
    /// [`MOST_PART_MOVES`], none naming an over-long model id.
    pub fn keep_part_moves_bounded(&mut self) {
        self.part_moves
            .retain(|m| m.model_id.len() <= MOST_WORKER_END_MODEL_ID_BYTES);
        let over = self.part_moves.len().saturating_sub(MOST_PART_MOVES);
        self.part_moves.drain(..over);
    }

    /// A peer's [`Self::planned_runs`] as a reader keeps them: the first
    /// [`MOST_PLANNED_RUNS`], none naming an over-long model id.
    pub fn keep_planned_runs_bounded(&mut self) {
        self.planned_runs
            .retain(|r| r.model_id.len() <= MOST_WORKER_END_MODEL_ID_BYTES);
        self.planned_runs.truncate(MOST_PLANNED_RUNS);
    }

    /// A peer's [`Self::worker_ends`] as a reader keeps them: the newest
    /// [`MOST_WORKER_ENDS`], and none naming a model id longer than
    /// [`MOST_WORKER_END_MODEL_ID_BYTES`] — every list here is one the other
    /// computer sized.
    pub fn keep_worker_ends_bounded(&mut self) {
        self.worker_ends
            .retain(|end| end.model_id.len() <= MOST_WORKER_END_MODEL_ID_BYTES);
        let over = self.worker_ends.len().saturating_sub(MOST_WORKER_ENDS);
        self.worker_ends.drain(..over);
    }

    /// A peer's [`Self::host_asked`] as a reader keeps it: its reason is one of
    /// ours or a later build's word, never a text of the peer's choosing.
    pub fn keep_host_asked_bounded(&mut self) {
        if let Some(asked) = self.host_asked.as_mut() {
            keep_a_word(&mut asked.ended, 24);
        }
    }

    /// A peer's [`Self::apple_graphics`] as a reader keeps it, by the same rule.
    pub fn keep_apple_graphics_bounded(&mut self) {
        if let Some(graphics) = self.apple_graphics.as_mut() {
            keep_a_word(&mut graphics.state, 24);
            keep_a_word(&mut graphics.trouble, 24);
        }
    }

    /// A peer's [`Self::update_trouble`] as a reader keeps it, by the same rule.
    pub fn keep_update_trouble_bounded(&mut self) {
        if let Some(trouble) = self.update_trouble.as_mut() {
            keep_a_word(&mut trouble.met, 32);
        }
    }

    /// A peer's [`Self::last_run`] as a reader keeps it: a word of ours, or a later
    /// build's, with at most a subsystem's name behind it.
    pub fn keep_last_run_bounded(&mut self) {
        if let Some(last) = self.last_run.as_mut() {
            let of_a_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b':';
            if last.ended.len() > 40 || !last.ended.bytes().all(of_a_word) {
                last.ended.clear();
            }
        }
    }

    /// A peer's [`Self::rtt_minima`] as a reader keeps them: finite, above
    /// zero and at most [`MOST_RTT_MINIMUM_MS`], never about the sender itself,
    /// one per peer (the first), the first [`MOST_RTT_MINIMA_KEPT`], and each
    /// rounded up as this build publishes ([`RttMinimum::published_ms`]) — no
    /// sender's figure reads finer than ours.
    pub fn keep_rtt_minima_bounded(&mut self) {
        let mut seen = std::collections::HashSet::new();
        let sender = self.node_id.clone();
        self.rtt_minima.retain(|m| {
            m.ms.is_finite()
                && m.ms > 0.0
                && m.ms <= MOST_RTT_MINIMUM_MS
                && m.peer != sender
                && seen.insert(m.peer.clone())
        });
        self.rtt_minima.truncate(MOST_RTT_MINIMA_KEPT);
        for m in &mut self.rtt_minima {
            m.ms = RttMinimum::published_ms(m.ms);
        }
    }
}

/// How many layers of one model a node has resident. See
/// [`NodeCapability::resident_layers`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct ResidentModelLayers {
    pub model_id: String,
    pub layers: u32,
    /// The exact ranges behind `layers`, as this node's loader keys them.
    ///
    /// **The count alone cannot say which plans are free** (FUTURE_WORK #99).
    /// A worker keys its layers by exact `(start, end)`: an equal range loads
    /// nothing, a range that strictly contains held ones drops them before
    /// loading, and one contained in a held range is loaded a second time. So a
    /// node holding `[2..14)` credited with "12 resident layers" was planned
    /// `[10..22)`, needed 12 new layers, refused, and failed over. Petals routes
    /// on exactly this — each server announces the contiguous block span it
    /// serves, and clients route over the spans (<https://arxiv.org/pdf/2209.01188>).
    ///
    /// `#[serde(default)]` (empty), and empty keeps the count-only pricing an
    /// older build's announcement gets — the additive-evolution rule. Adding a
    /// field needs no feature bit here: gossip is JSON, and nothing in these
    /// types denies unknown fields, so an older node reads past it.
    #[serde(default)]
    pub ranges: Vec<ResidentLayerRange>,
    /// What one decode step of this model costs this node's OWN worker, per
    /// layer, in MICROSECONDS: the fastest of the last 32 single-token steps
    /// its worker ran for OTHER nodes — never its owner's own requests, so the
    /// figure says nothing about when the owner used a model
    /// (`process_pool::OwnDecodeSpeed`). Petals servers publish the same thing (`inference_rps`, timed on the
    /// real block and kept per model, device and data type) and its clients
    /// price a span's compute from it.
    ///
    /// **A coordinator prices with it only where it has measured nothing
    /// itself** — never over a figure it timed, and never as a measurement
    /// that clears a gate. Without it, a peer only ever reached inside a chain
    /// another peer leads is never timed by the coordinator at all, and was
    /// priced from its bandwidth-derived speed: a warm two-peer chain priced
    /// 2.3 s of compute took 19.4 s (FUTURE_WORK #3 (f)).
    ///
    /// `None` until measured, and from a node predating the field (read past
    /// by older nodes, as `ranges` is).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_us_per_layer: Option<u32>,
    /// How many of `layers` this node runs on its graphics card — the rest
    /// run in its system memory, on its processor. A peer prices the first
    /// this many of a range at the card's speed (`NodeCandidate::card_layers`),
    /// and without it read every layer the node held as the card's: a 12 GB
    /// card holding 57 of a 70B's layers, about 20 on the card, was priced as
    /// 59 card layers (FUTURE_WORK #361). Summed over ranges as `layers` is.
    ///
    /// `None` from a node predating the field (read past by older nodes, as
    /// `ranges` is); a peer then bounds it by the card's total memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card_layers: Option<u32>,
    /// What this model's worker would give back were ANOTHER model's work to
    /// need the room — `Some` only while it is idle as this node's own
    /// admission would reclaim it (no reply or held conversation, idle past
    /// the advertised floor, not a drafter — whoever used it last does not
    /// enter into it, security review 2026-11-12). A peer planning a DIFFERENT model counts it as
    /// room ([`NodeCapability::memory_for_model_layers_mb`]); the model's own
    /// layers are its `ranges` (#447: a computer that had served ten models in
    /// turn was offered room for 3 of a 14B's 40 layers on its card and 5 of a
    /// 70B's 80, while its own admission would have reclaimed the room).
    ///
    /// A hint, never a promise: the node re-checks on arrival and refuses out
    /// loud. `None` from an older node and from a worker in use — read past by
    /// older nodes, as `ranges` is. Prior art (FUTURE_WORK #447): Ollama evicts
    /// one idle runner and re-reads the driver; ModelMesh keeps a recently used
    /// model from being displaced — hence the idle floor. `None` beside a
    /// worker's layers is room that may come back ([`NodeCapability::room_held_by_other_models`], #479).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gives_way: Option<GivesWay>,
    /// The graphics card's free memory, in MB, as this model's worker READ it
    /// when its load placed the layers (`WorkerMsg::CardFree`, #365). It is
    /// diagnostic only and nothing plans on it. With `card_layers` it tells a
    /// reload that read memory still held by the worker it replaced from one
    /// sized short on a true reading (FUTURE_WORK #3 (j13): a far computer's
    /// 14B reloaded with 17 of its 48 layers on a 12 GB card). It is the
    /// reading of the worker's SPAWN: layers a live worker added later by
    /// growth were placed on the room then, not on this figure, so read it
    /// against `card_layers` only while `ranges` is the one range it loaded.
    /// `None` comes from an older node and from a spawn that did not read
    /// the card.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card_free_at_load_mb: Option<u64>,
    /// Why this model's worker runs every layer on the processor, as the
    /// worker's own placement recorded it — `Some` for a worker placed wholly
    /// off the card, and since v0.3.359 for one split between card and
    /// processor (a 14B with 10 of its 48 layers on Australia's processor and
    /// 12,040 MB of card free at its load, 2026-12-23, said nothing of why);
    /// diagnostic only: nothing plans on it. Without
    /// it a far computer's `card_layers: 0` beside a card with 10 GB free said
    /// nothing a coordinator could act on (Qwen3.8-27B, the Australian
    /// computer, 47 layers on its processor at 6.6 ms a layer, 2026-11-23,
    /// FUTURE_WORK #498). Fixed words only ([`OnProcessorBecause`]); a word
    /// this build does not know reads as `Unknown`, never a refused capability.
    /// `None` from an older node, from a worker wholly on the card,
    /// and on a computer with no card this build can use — nothing was moved
    /// off one ([`NodeCapability::gpu`] tells that case apart).
    /// Prior art: a Kubernetes condition carries a machine-readable `reason`
    /// beside its status (`meta/v1 Condition`, KEP-1623) — the status alone
    /// says what, not why; Ollama's `ps` shows only the processor/card split.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_processor_because: Option<OnProcessorBecause>,
    /// This model's expert banks, for a worker that keeps every routed expert
    /// in the machine's memory and the ones each layer used lately in slots on
    /// the card (#366 (5)) — read for how long the pieces of a prompt sent there
    /// are (#820: a prompt copies those experts once a piece), and otherwise
    /// diagnostic only: nothing plans on it. Without it a coordinator could not tell a peer banking a 35B-A3B for a swarm
    /// request from one running those experts on its processor. `None` from an
    /// older node and from a worker with no banks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_banks: Option<ExpertBanks>,
    /// Where these layers END a split: whether a guesser sits beside them for
    /// whoever leads it (#772, Gemma 4's own #745), and if not why —
    /// diagnostic only: nothing plans on it. A far end that guesses for nobody
    /// looks from here like one that guesses badly; only the leader of a split
    /// hears it from the end's answers. Never said of a model's first layers:
    /// what guesses beside those is read only for a reply led from that
    /// computer (#782), so it would tell a peer that its owner had asked
    /// (#389 (a)). `None` from an older node and where no range held ends the
    /// model without starting it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_guesser: Option<crate::BlockDrafterState>,
}

/// A worker's expert banks as its node tells peers
/// ([`ResidentModelLayers::expert_banks`], #366 (5)): how many layers keep one
/// and their slots each, and how its decode steps' picks were served since the
/// model loaded — found in a slot, copied into one, the rest read in place
/// from the machine's memory. The shares are whole percents rounded DOWN to a
/// multiple of [`ExpertBanks::SHARE_STEP_PCT`], so a capability is not news on
/// every step (gossip compares a residency entry exactly); `None` before a
/// decode step picked anything.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ExpertBanks {
    pub banked_layers: u32,
    pub slots: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub found_pct: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub copied_pct: Option<u8>,
}

impl ExpertBanks {
    /// The step the published shares move in, in percent.
    pub const SHARE_STEP_PCT: u64 = 5;

    /// `part` of `whole` as a published share: whole percent, rounded down to
    /// a multiple of [`Self::SHARE_STEP_PCT`]; `None` for an empty `whole`.
    pub fn share_pct(part: u64, whole: u64) -> Option<u8> {
        if whole == 0 {
            return None;
        }
        let pct = (u128::from(part.min(whole)) * 100 / u128::from(whole)) as u64;
        Some((pct - pct % Self::SHARE_STEP_PCT) as u8)
    }
}

/// Why a worker runs layers on the processor beside a card — see
/// [`ResidentModelLayers::on_processor_because`]. The words are the node's
/// own placement reasons (`process_pool::CpuReason::as_str` for a worker wholly
/// off the card, `WorkerHandle::why_short_of_the_card` for a split), stated by
/// the node about itself.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OnProcessorBecause {
    /// Its owner set the model, or the node, to the processor.
    ConfiguredCpuOnly,
    /// The card is too old for this build's kernels.
    GpuTooOldForThisBuild,
    /// The graphics stack stopped working while the node ran.
    GpuStoppedResponding,
    /// The card had no room for even part of the model when it was placed.
    NotEnoughVram,
    /// The graphics driver was not answering when it was placed.
    DriverNotAnswering,
    /// NVIDIA's libraries this build opens are not installed.
    CudaLibrariesMissing,
    /// The model's weights are in a format only the processor reads there: said
    /// by releases up to v0.3.363 of IQ4, which a card reads since.
    WeightFormatNeedsTheProcessor,
    /// Split: a prompt too long for the room beside the whole model came
    /// lately, and layers moved off the card to keep room for the next.
    RoomForALongPrompt,
    /// Split: the card would have held the whole model, with too little left
    /// beside it for an ordinary conversation.
    RoomForAConversation,
    /// A word this build does not know — a newer node's.
    #[serde(other)]
    Unknown,
}

/// The memory an idle worker gives back to another model's work — see
/// [`ResidentModelLayers::gives_way`]. Each figure is in the unit of the room
/// the node states beside it: `card_mb` of the card's free memory
/// (`GpuInfo::vram_available_mb`), `machine_mb` of the system-memory room
/// (`ram_model_budget_mb` or `machine_room_beside_card_mb`), already scaled to
/// what that figure would read after the unload — a node's machine room is
/// capped by the memory the operating system reports free, of which an unload
/// returns only part, so a peer adds these and never re-derives them.
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct GivesWay {
    #[serde(default)]
    pub card_mb: u64,
    #[serde(default)]
    pub machine_mb: u64,
}

/// One range a node's worker holds, and what loading a range that strictly
/// contains it would give back. See [`ResidentModelLayers::ranges`].
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct ResidentLayerRange {
    pub start: u32,
    pub end: u32,
    /// Layers of memory the loader releases when a strictly containing range
    /// replaces this one — ZERO for the range a worker was spawned with, which
    /// its admission recorded at no cost (`process_pool::HeldRange`). A peer
    /// that sent nothing here is read as releasing nothing: the conservative
    /// side, since over-crediting it is what plans a load it refuses.
    #[serde(default)]
    pub releasable_layers: u32,
    /// How many of THIS range's layers its node runs on its graphics card —
    /// [`ResidentModelLayers::card_layers`] range by range. A range loaded
    /// first may sit whole on the card and one grown beside it partly on the
    /// processor (2026-12-22: a 27B's `[39..64)` all on a 12 GB card, its
    /// `[21..35)` with four layers beside it), which the sum cannot say.
    ///
    /// `None` from a node predating the field; a peer then shares the sum by
    /// width. Read past by older nodes, as `ranges` is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card_layers: Option<u32>,
}

impl ResidentModelLayers {
    /// How many layers of `range` — one of [`Self::ranges`] — run on this
    /// node's card, by its own word: the range's own count, else the model's
    /// ([`Self::card_layers`]) where that settles it (every layer on the card,
    /// or one range), else the model's shared by width, rounded down: a range
    /// is never read as all on the card while the node says some layer is not.
    /// `None` from a node that says neither.
    pub fn card_layers_of(&self, range: &ResidentLayerRange) -> Option<u32> {
        let width = range.end.saturating_sub(range.start);
        if let Some(own) = range.card_layers {
            return Some(own.min(width));
        }
        let on_card = self.card_layers?;
        let held: u64 = self
            .ranges
            .iter()
            .map(|r| u64::from(r.end.saturating_sub(r.start)))
            .sum();
        if u64::from(on_card) >= held {
            return Some(width);
        }
        let share = u64::from(on_card) * u64::from(width) / held;
        Some(u32::try_from(share).unwrap_or(width))
    }
}

impl NodeCapability {
    /// How much memory this node can give a model's layers right now, on
    /// whichever device it would load them on.
    ///
    /// The single answer, because two callers were choosing the device
    /// themselves — the routing bound (`scheduler::max_hostable_layers`) and
    /// the capacity planner — and a third would have had to get the same
    /// two-line match right again.
    ///
    /// **A stated system-memory budget is how a node says its models load
    /// there**, and it is therefore tested before the card. That figure is
    /// computed only on the branch where models go to system memory, so its
    /// presence carries the placement decision and not merely a number.
    ///
    /// Which matters for a node that HAS a card and has been told not to use
    /// it (`inference.gpu_layers = 0`): it still gossips its `gpu`, because the
    /// card is really there, so keying on that field alone judged it by memory
    /// its models would never occupy while it loaded every one of them into
    /// RAM. Asking about the card first was right only while the card was the
    /// only thing that answered.
    ///
    /// Otherwise a graphics card answers with its free memory, which already
    /// excludes whatever is resident on it — the property warm-peer pricing
    /// depends on, and one the RAM budget shares because it nets off what is
    /// already committed. A node that has told us neither falls back to the
    /// operating system's free-memory reading, exactly as before this field
    /// existed: that reading is not a promise the node can keep, and routing
    /// on it produced segments the receiving node refused on arrival.
    ///
    /// **For `model_id`, a REQUIRED argument (#447):** the stated room plus what
    /// the node's idle workers of OTHER models would give back
    /// ([`Self::given_way_for`]) — the reclaim its own admission makes for that
    /// model's work, and the room its own planner counts for itself (#125). A
    /// worker of `model_id` itself gives nothing: its layers are held ranges.
    pub fn memory_for_model_layers_mb(&self, model_id: &str) -> u64 {
        let given = self.given_way_for(model_id);
        match self.ram_model_budget_mb {
            Some(mb) => mb.saturating_add(given.machine_mb),
            None => match &self.gpu {
                Some(g) => g.vram_available_mb.saturating_add(given.card_mb),
                None => self.ram_available_mb,
            },
        }
    }

    /// The card's free memory for `model_id`'s layers: its stated free memory
    /// plus what idle workers of other models would give back there — `None`
    /// without a card. The card's half of [`Self::memory_for_model_layers_mb`],
    /// for a reader that asks about the card whatever the placement.
    pub fn card_free_for_mb(&self, model_id: &str) -> Option<u64> {
        let g = self.gpu.as_ref()?;
        Some(
            g.vram_available_mb
                .saturating_add(self.given_way_for(model_id).card_mb),
        )
    }

    /// The card memory a NEW load of `model_id` is admitted against
    /// ([`Self::card_room_mb`]) plus what idle workers of other models would
    /// give back there — `None` where the node does not state it or its models
    /// do not run on its card. The room a coordinator weighs a range the node
    /// must LOAD against, as its spawn will; a range it holds loaded is weighed
    /// by [`Self::memory_for_model_layers_mb`].
    pub fn card_room_for(&self, model_id: &str) -> Option<u64> {
        if !self.models_run_on_card() {
            return None;
        }
        Some(
            self.card_room_mb?
                .saturating_add(self.given_way_for(model_id).card_mb),
        )
    }

    /// What this node's idle workers of models OTHER than `model_id` would
    /// give back, summed — the one reading of [`ResidentModelLayers::gives_way`].
    pub fn given_way_for(&self, model_id: &str) -> GivesWay {
        self.resident_layers
            .iter()
            .filter(|r| r.model_id != model_id)
            .filter_map(|r| r.gives_way)
            .fold(GivesWay::default(), |sum, g| GivesWay {
                card_mb: sum.card_mb.saturating_add(g.card_mb),
                machine_mb: sum.machine_mb.saturating_add(g.machine_mb),
            })
    }

    /// The layers of `model_id` this node says its workers hold in memory,
    /// summed over them — 0 where it names none (an older build names none
    /// either: absence is no information, see [`Self::resident_layers`]).
    pub fn layers_loaded_of(&self, model_id: &str) -> u32 {
        self.resident_layers
            .iter()
            .filter(|r| r.model_id == model_id)
            .map(|r| r.layers)
            .fold(0u32, u32::saturating_add)
    }

    /// Does a worker of a model OTHER than `model_id` hold memory here that it
    /// does not give way yet — in use, holding a conversation, or idle under
    /// the advertised floor (`gives_way` is `None`)? Room this node may have
    /// again shortly, so a refusal short of it is the node's moment, not its
    /// size (FUTURE_WORK #479: a 70B refused "room for 28 of 80 layers" on a
    /// computer that had served another model 19 s before, and planned 80 there
    /// 69 s later). The other half of [`Self::given_way_for`]'s reading.
    pub fn room_held_by_other_models(&self, model_id: &str) -> bool {
        self.resident_layers
            .iter()
            .any(|r| r.model_id != model_id && r.layers > 0 && r.gives_way.is_none())
    }

    /// Do this node's model layers run on its graphics card?
    ///
    /// **Not the same as having one**, for the reason above: a node told to
    /// use its processor (`inference.gpu_layers = 0`) still gossips its card,
    /// and says where its models go by stating a system-memory budget
    /// (`ram_model_budget_mb`, which a node running on its card leaves `None`).
    /// Reading the card alone priced such a node as reading a prompt ~40x
    /// faster than it writes a reply — a processor manages ~4.5x — so a route
    /// through it looked nine times cheaper to prefill than it was, and it was
    /// booked KV at the card's size.
    ///
    /// A node predating the budget field states nothing, and a card then
    /// means the card, exactly as before.
    pub fn models_run_on_card(&self) -> bool {
        self.gpu.is_some() && self.ram_model_budget_mb.is_none()
    }

    /// The system memory a segment's processor share may take beside the
    /// card, with the processor's speed — `Some` only on a node whose models
    /// run on its card and that states both (see
    /// [`Self::machine_room_beside_card_mb`]). The single reading: a node
    /// whose models run on its processor answers through
    /// [`Self::memory_for_model_layers_mb`] already, and must not be counted
    /// twice. A speed that is not a finite positive number states nothing: an
    /// infinite one would price the layers beside the card at nothing.
    ///
    /// For `model_id`, REQUIRED as in [`Self::memory_for_model_layers_mb`]: the
    /// room plus what idle workers of other models give back in system memory.
    pub fn processor_beside_card(&self, model_id: &str) -> Option<(u64, f32)> {
        if !self.models_run_on_card() {
            return None;
        }
        match (
            self.machine_room_beside_card_mb,
            self.processor_tokens_per_sec_7b,
        ) {
            (Some(mb), Some(speed)) if speed.is_finite() && speed > 0.0 => Some((
                mb.saturating_add(self.given_way_for(model_id).machine_mb),
                speed,
            )),
            _ => None,
        }
    }
}

/// One entry in [`NodeCapability::observed_latencies`], as older nodes send
/// it: ms per layer of whichever model the sender last ran on `peer`, and what
/// that model's layer weighs in reference layers (#250).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LatencyObservation {
    pub peer: NodeId,
    pub ms_per_layer: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_work: Option<f32>,
}

/// The most round-trip minima a node publishes: its nearest connected peers
/// ([`NodeCapability::rtt_minima`]). A region needs only near pairs, and each
/// entry is ~150 bytes of a capability, which a changed figure alone never
/// republishes. Thirty-two, not fewer: a pair is read only where both ends
/// list it, so a list this long is how many genuinely near computers it takes
/// to crowd an honest one's other pairs out (security review 2026-12-06), and
/// one more than it is the most members a region can be read with.
pub const MOST_RTT_MINIMA_SENT: usize = 32;

/// The most a reader keeps from one capability — room for a later build to
/// send more without a reader of this one dropping the list.
pub const MOST_RTT_MINIMA_KEPT: usize = 64;

/// Published minima are rounded UP to this step: a region's reach is ~200 ms,
/// and a coarse figure says less about where two computers sit. Up, so a
/// rounded pair never reads nearer than it measured.
pub const RTT_MINIMUM_STEP_MS: f32 = 5.0;

/// A published minimum past this is no round trip on Earth; a reader drops it.
pub const MOST_RTT_MINIMUM_MS: f32 = 10_000.0;

/// One entry in [`NodeCapability::rtt_minima`]: the sender's smallest round
/// trip to `peer` in its measuring window (`netcoord::LatencyFilter`).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct RttMinimum {
    pub peer: NodeId,
    /// Milliseconds, rounded up to [`RTT_MINIMUM_STEP_MS`].
    pub ms: f32,
    /// How many round trips the window held — a minimum of eight is not one
    /// of sixty.
    pub samples: u32,
}

impl RttMinimum {
    /// `ms` as published: rounded UP to [`RTT_MINIMUM_STEP_MS`], at least one step.
    pub fn published_ms(ms: f32) -> f32 {
        (ms / RTT_MINIMUM_STEP_MS).ceil().max(1.0) * RTT_MINIMUM_STEP_MS
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CpuInfo {
    /// Model as the operating system reports it, e.g.
    /// "AMD Ryzen 7 5800H with Radeon Graphics".
    pub name: String,
    /// Logical processors visible to the machine.
    pub cores: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GpuInfo {
    pub name: String,
    pub vram_total_mb: u64,
    pub vram_available_mb: u64,
    pub compute_capability: Option<(u32, u32)>,
    /// Memory bandwidth in GB/s, looked up from GPU name.
    #[serde(default)]
    pub memory_bandwidth_gbps: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ContributionLevel {
    Minimal,
    Moderate,
    Maximum,
}

impl From<ContributionMode> for ContributionLevel {
    fn from(mode: ContributionMode) -> Self {
        match mode {
            ContributionMode::Minimal => Self::Minimal,
            ContributionMode::Moderate => Self::Moderate,
            ContributionMode::Maximum => Self::Maximum,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NodeStats {
    pub peers_connected: u32,
    pub requests_made: u64,
    pub uptime_start: chrono::DateTime<chrono::Utc>,
    /// The LAST NAT event (AutoNAT, UPnP), e.g. "Public (UPnP-mapped)". Each
    /// describes one address, so it is not the node's reachability — the
    /// diagnostics headline combines it with `SharedState::publicly_reachable`.
    #[serde(default)]
    pub nat_status: Option<String>,
}

impl Default for NodeStats {
    fn default() -> Self {
        Self {
            peers_connected: 0,
            requests_made: 0,
            uptime_start: chrono::Utc::now(),
            nat_status: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PeerInfo {
    pub node_id: NodeId,
    pub addresses: Vec<String>,
    pub capability: Option<NodeCapability>,
    pub last_seen: chrono::DateTime<chrono::Utc>,
    pub latency_ms: Option<u32>,
    pub trust_score: f32,
    /// Raw libp2p PeerId bytes for directed request_response messages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peer_id_bytes: Option<Vec<u8>>,
    /// Smoothed send-to-acknowledgement latency of tensor forwards to this
    /// peer, in ms — the RFC 6298 `srtt` the ACK deadline is built from.
    /// Measured on real work, so it sees queueing on a loaded peer that a
    /// ping cannot (gotcha #386). Routing prefers it to `latency_ms` when
    /// present. Local only, never gossiped: it describes OUR path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ack_srtt_ms: Option<u32>,
    /// Measured throughput to this peer in bytes per second — a windowed
    /// MAXIMUM over completed tensor forwards, not an average.
    ///
    /// The companion to `ack_srtt_ms` and deliberately the other half of the
    /// same split: the round-trip figure is taken only from SMALL forwards
    /// (where the time is the peer's) and this one is driven by LARGE ones
    /// (where the time is the payload's). A sample is dominated by one or the
    /// other and cannot measure both.
    ///
    /// It exists because loss on a healthy TCP path is absorbed by
    /// retransmission and so appears as a slower transfer, never as a failed
    /// forward — which is why the delivery-ratio term cannot see it, and why a
    /// peer at 60 ms with 3% loss out-sorted one at 81 ms with none while being
    /// 2.9x slower on a 513 KB payload (issue #21). It also captures a rate
    /// limit, which no small-message probe can detect.
    ///
    /// Local only, never gossiped: like `ack_srtt_ms` it describes OUR path to
    /// that peer, which is not a property of the peer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goodput_bytes_per_sec: Option<u64>,
    /// How many forwards have moved the goodput filter. Carried beside the
    /// estimate so "nothing is measuring" is distinguishable from "measured,
    /// and the path is fine" — the ambiguity that hid #495 being inert.
    #[serde(default)]
    pub goodput_samples: u32,
    /// Active inference request count reported by this peer's last health ping/pong.
    #[serde(default)]
    pub active_request_count: u32,
    /// When this peer was first discovered (Unix timestamp).
    /// Used for leaderboard eligibility: peers must be at least `min_lifetime_days` old.
    #[serde(default)]
    pub first_seen: u64,
    /// Number of verified dual-signed credit transactions from this peer.
    /// Used for leaderboard eligibility: peers need `min_verified_transactions`.
    #[serde(default)]
    pub verified_transaction_count: u32,
    /// Whether this peer was discovered via mDNS (on the same LAN).
    /// LAN peers have ~1ms latency and are automatically preferred by the scheduler.
    #[serde(default)]
    pub is_lan_peer: bool,
}

impl PeerInfo {
    /// What one exchange with this peer costs (ms): forwarding to it
    /// (`ack_srtt_ms`, taken on real work, so it sees a loaded peer's
    /// queueing), else the health ping (`latency_ms`, taken idle). `None`
    /// before either was measured. A COST — what routing or a wait prices —
    /// read as the sample is; the planner prices the daemon's
    /// `SharedState::priced_round_trip_ms` instead, which reads past a lone
    /// spike in the last sample (#616). Never a DISTANCE: the smoothed figure carries
    /// transfer and a starting peer's queueing (2.5-5 s on a 20 ms link through
    /// a first request); distance is the least round trip measured, the
    /// daemon's `LatencyFilter` window.
    pub fn round_trip_ms(&self) -> Option<u32> {
        self.ack_srtt_ms.or(self.latency_ms)
    }
}

/// Peer Exchange response — a list of known peer multiaddrs.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PeerExchangeResponse {
    /// Up to 20 known peer multiaddrs.
    pub peers: Vec<String>,
    /// The answering node's network coordinate as it stands NOW — the
    /// reference the asker's Vivaldi step needs for the round trip this very
    /// answer timed. Serf appends its coordinate to every ping ack for the
    /// same reason (`serf/ping_delegate.go`, `AckPayload`). The capability's
    /// copy then repeats only when the position has really moved, instead of
    /// a whole capability on every drift (#91). `None` from a node before
    /// this field: the asker falls back to the capability's coordinate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coord: Option<crate::netcoord::NetworkCoord>,
}

/// Mixed-version wire-compatibility guard (NETWORKING_PLAN cross-cutting). These
/// tests fail the build if a change makes a node on one release unable to
/// interoperate with a node on an adjacent release — the exact adoption blocker
/// the additive-protocol rule exists to prevent. Both directions of skew:
///  - an OLDER peer's capability (missing the new fields) must still parse, and
///    default to "advertises no features" so we never route it new traffic;
///  - a NEWER peer's capability (with fields we don't know) must still parse,
///    so we keep interoperating on the common subset.
#[cfg(test)]
mod version_compat_tests {
    use super::*;

    pub(super) fn base_fields() -> serde_json::Value {
        serde_json::json!({
            "node_id": vec![0u8; 32],
            "gpu": null,
            "ram_total_mb": 8192u64,
            "ram_available_mb": 4096u64,
            "disk_available_mb": 100000u64,
            "bandwidth_mbps": 100.0f32,
            "hosted_shards": [],
            "max_contribution": "Moderate",
            "uptime_seconds": 100u64,
            "version": "0.3.16-alpha"
        })
    }

    /// #91 (2j): a capability goes out with its parts list empty however it
    /// arrived — the key kept, since a v0.3.298 node requires it — and a v0.3.298
    /// peer's list is counted, never kept; one with no key at all still parses.
    #[test]
    fn a_capability_sends_no_parts_and_keeps_none_it_was_sent() {
        let mut v = base_fields();
        v["hosted_shards"] = serde_json::json!([
            {"model_id": "llama", "index": 0},
            {"model_id": "llama", "index": 1},
            {"model_id": "qwen", "index": 4},
        ]);
        let cap: NodeCapability = serde_json::from_value(v).unwrap();
        assert_eq!(cap.hosted_shards.arrived(), 3, "counted for the size bound");
        let out = serde_json::to_value(&cap).unwrap();
        assert_eq!(out["hosted_shards"], serde_json::json!([]), "sent empty");
        let again: NodeCapability = serde_json::from_value(out).unwrap();
        assert_eq!(again.hosted_shards.arrived(), 0);

        let mut v = base_fields();
        v.as_object_mut().unwrap().remove("hosted_shards");
        let cap: NodeCapability = serde_json::from_value(v).unwrap();
        assert_eq!(cap.hosted_shards, PartsNotListed::default());
    }

    /// The room a computer has had (#550) crosses the wire both ways: an older
    /// computer's capability, without it, reads as `None` (carrying then uses
    /// what it heard that computer state), and one stating it keeps it, while a
    /// `None` is left off what is sent.
    #[test]
    fn the_room_a_computer_has_had_crosses_the_wire() {
        let cap: NodeCapability = serde_json::from_value(base_fields()).unwrap();
        assert_eq!(cap.ram_room_stood_mb, None);
        let sent = serde_json::to_value(&cap).unwrap();
        assert!(sent.get("ram_room_stood_mb").is_none());

        let mut v = base_fields();
        v.as_object_mut()
            .unwrap()
            .insert("ram_room_stood_mb".into(), serde_json::json!(3072u64));
        let cap: NodeCapability = serde_json::from_value(v).unwrap();
        assert_eq!(cap.ram_room_stood_mb, Some(3072));
        let back: NodeCapability =
            serde_json::from_value(serde_json::to_value(&cap).unwrap()).unwrap();
        assert_eq!(back.ram_room_stood_mb, Some(3072));
    }

    /// What a virtual machine's host returned crosses the wire, an older node's
    /// silence and a later one's new reason included; a text does not.
    #[test]
    fn what_a_host_returned_crosses_the_wire() {
        let cap: NodeCapability = serde_json::from_value(base_fields()).unwrap();
        assert_eq!(cap.host_asked, None);
        assert!(serde_json::to_value(&cap)
            .unwrap()
            .get("host_asked")
            .is_none());

        let mut v = base_fields();
        v["host_asked"] = serde_json::json!({
            "held_mb": 5538, "wanted_mb": 3000, "returned_mb": 384, "took_s": 20,
            // Said by v0.3.365 to .367, read by nobody since.
            "pressed": true, "ended": "a_later_reason",
        });
        let mut cap: NodeCapability = serde_json::from_value(v).unwrap();
        cap.keep_host_asked_bounded();
        let asked = cap.host_asked.clone().unwrap();
        assert_eq!(asked.returned_mb, 384);
        assert_eq!(asked.ended, "a_later_reason");
        let back: NodeCapability =
            serde_json::from_value(serde_json::to_value(&cap).unwrap()).unwrap();
        assert_eq!(back.host_asked, cap.host_asked);

        cap.host_asked.as_mut().unwrap().ended = "<b>hello</b>".into();
        cap.keep_host_asked_bounded();
        assert_eq!(cap.host_asked.unwrap().ended, "");
    }

    /// What a Mac's graphics did crosses the wire, words only; an older node says nothing.
    #[test]
    fn what_a_macs_graphics_did_crosses_the_wire() {
        let mut cap: NodeCapability = serde_json::from_value(base_fields()).unwrap();
        assert_eq!(cap.apple_graphics, None);
        let silent = serde_json::to_value(&cap).unwrap();
        assert!(silent.get("apple_graphics").is_none());

        cap.apple_graphics = Some(Box::new(AppleGraphics {
            state: "off".into(),
            macos: 26,
            trouble: "a_later_word".into(),
            products: Some(SidesTimed {
                rows: 512,
                worst_error_pct: 3,
                ..Default::default()
            }),
            ..Default::default()
        }));
        let mut back: NodeCapability =
            serde_json::from_value(serde_json::to_value(&cap).unwrap()).unwrap();
        back.keep_apple_graphics_bounded();
        assert_eq!(back.apple_graphics, cap.apple_graphics);

        back.apple_graphics.as_mut().unwrap().trouble = "Click here!".into();
        back.keep_apple_graphics_bounded();
        let kept = back.apple_graphics.unwrap();
        assert_eq!((kept.state.as_str(), kept.trouble.as_str()), ("off", ""));
    }

    /// Why a computer's looks for an update fail crosses in a word (#803); a
    /// text of a peer's own choosing does not, and an older build says nothing.
    #[test]
    fn what_a_look_for_an_update_met_is_kept_as_a_word_only() {
        let mut cap: NodeCapability = serde_json::from_value(base_fields()).unwrap();
        assert_eq!(cap.update_trouble, None);
        let mut kept_as = |met: &str| {
            cap.update_trouble = Some(Box::new(UpdateTrouble {
                looks_failed: 3,
                met: met.into(),
            }));
            cap.keep_update_trouble_bounded();
            let kept = cap.update_trouble.clone().unwrap();
            (kept.looks_failed, kept.met)
        };
        let both = "server_error_then_server_error";
        assert_eq!(kept_as(both), (3, both.to_string()));
        assert_eq!(kept_as("<b>hello</b>"), (3, String::new()));
        assert_eq!(kept_as(&"x".repeat(5_000)), (3, String::new()));
    }

    /// How a computer's last run ended crosses in a word (#815); a text of a peer's
    /// own choosing does not, and a computer with nothing to say sends nothing.
    #[test]
    fn how_the_last_run_ended_is_kept_as_a_word_only() {
        let mut cap: NodeCapability = serde_json::from_value(base_fields()).unwrap();
        assert_eq!(cap.last_run, None);
        assert!(serde_json::to_value(&cap)
            .unwrap()
            .get("last_run")
            .is_none());
        let mut kept_as = |ended: &str| {
            cap.last_run = Some(Box::new(LastRun {
                ended: ended.into(),
                lived_s: 97,
                unasked_a_day: 62,
            }));
            let sent = serde_json::to_value(&cap).unwrap();
            let mut heard: NodeCapability = serde_json::from_value(sent).unwrap();
            heard.keep_last_run_bounded();
            let kept = heard.last_run.unwrap();
            assert_eq!((kept.lived_s, kept.unasked_a_day), (97, 62));
            kept.ended
        };
        assert_eq!(kept_as("killed"), "killed");
        assert_eq!(kept_as("failed:NetworkManager"), "failed:NetworkManager");
        assert_eq!(kept_as("<b>hello</b>"), "");
        assert_eq!(kept_as(&"x".repeat(5_000)), "");
    }

    /// A node that predates `ram_model_budget_mb` states no budget, and a
    /// reader must fall back to the raw free-memory figure — behaving exactly
    /// as it did before the field existed. Unknown never excludes.
    #[test]
    fn a_peer_that_states_no_memory_budget_is_read_as_it_always_was() {
        let cap: NodeCapability = serde_json::from_value(base_fields()).unwrap();
        assert!(cap.ram_model_budget_mb.is_none());
        assert_eq!(
            cap.memory_for_model_layers_mb("m"),
            4096,
            "with no budget stated, the raw figure is all there is"
        );

        // And when one IS stated it is what routing weighs, because it is the
        // only one of the two the node will actually honour.
        let mut v = base_fields();
        v.as_object_mut()
            .unwrap()
            .insert("ram_model_budget_mb".into(), serde_json::json!(2048u64));
        let cap: NodeCapability = serde_json::from_value(v).unwrap();
        assert_eq!(cap.memory_for_model_layers_mb("m"), 2048);

        // A card answers when the node has stated no system-memory budget —
        // which is what a node running its models ON the card reports. Its
        // free figure already excludes what is resident there, the property
        // warm-peer pricing depends on.
        let mut v = base_fields();
        v.as_object_mut().unwrap().insert(
            "gpu".into(),
            serde_json::json!({
                "name": "card",
                "vram_total_mb": 8192u64,
                "vram_available_mb": 6000u64,
                "memory_bandwidth_gbps": 0.0f32,
            }),
        );
        let cap: NodeCapability = serde_json::from_value(v).unwrap();
        assert!(cap.ram_model_budget_mb.is_none());
        assert_eq!(cap.memory_for_model_layers_mb("m"), 6000);
    }

    /// The processor's room beside a card is read only from a node whose
    /// models run on the card and that states it with a speed — an older
    /// node, and one whose models run on its processor, offer exactly what
    /// they did before the fields existed.
    #[test]
    fn the_processor_beside_a_card_is_offered_only_by_a_card_node_that_states_it() {
        let card = serde_json::json!({
            "name": "card",
            "vram_total_mb": 12288u64,
            "vram_available_mb": 1000u64,
            "memory_bandwidth_gbps": 360.0f32,
        });
        let mut older = base_fields();
        older
            .as_object_mut()
            .unwrap()
            .insert("gpu".into(), card.clone());
        let cap: NodeCapability = serde_json::from_value(older.clone()).unwrap();
        assert_eq!(cap.processor_beside_card("m"), None, "an older card node");

        let mut stating = older;
        let obj = stating.as_object_mut().unwrap();
        obj.insert(
            "machine_room_beside_card_mb".into(),
            serde_json::json!(24000u64),
        );
        obj.insert(
            "processor_tokens_per_sec_7b".into(),
            serde_json::json!(6.5f32),
        );
        let cap: NodeCapability = serde_json::from_value(stating.clone()).unwrap();
        assert_eq!(cap.processor_beside_card("m"), Some((24000, 6.5)));
        assert_eq!(
            cap.memory_for_model_layers_mb("m"),
            1000,
            "the card's figure is still the card's"
        );

        // A node whose models run on its processor states a RAM budget; its
        // memory is already the whole answer and is not counted twice.
        stating
            .as_object_mut()
            .unwrap()
            .insert("ram_model_budget_mb".into(), serde_json::json!(4096u64));
        let cap: NodeCapability = serde_json::from_value(stating).unwrap();
        assert_eq!(cap.processor_beside_card("m"), None);

        // A speed that is not a number a processor could run at states nothing.
        let mut card = NodeCapability {
            issued_at_ms: 0,
            inference_held_because: None,
            ram_model_budget_mb: None,
            ram_room_stood_mb: None,
            host_asked: None,
            apple_graphics: None,
            ..cap
        };
        for speed in [f32::INFINITY, f32::NAN, 0.0, -1.0] {
            card.processor_tokens_per_sec_7b = Some(speed);
            assert_eq!(card.processor_beside_card("m"), None, "speed {speed}");
        }
        card.processor_tokens_per_sec_7b = Some(6.5);
        assert_eq!(card.processor_beside_card("m"), Some((24000, 6.5)));
    }

    /// **What idle workers of OTHER models give back is room for a model; a
    /// worker of that model itself gives nothing** (#447). Every room reading
    /// — the card, the machine beside it, a processor node's budget — adds the
    /// others' and only the others'.
    #[test]
    fn idle_workers_of_other_models_are_room_and_the_planned_models_own_is_not() {
        let card = serde_json::json!({
            "name": "card",
            "vram_total_mb": 12288u64,
            "vram_available_mb": 1000u64,
            "memory_bandwidth_gbps": 360.0f32,
        });
        let mut fields = base_fields();
        let obj = fields.as_object_mut().unwrap();
        obj.insert("gpu".into(), card);
        obj.insert(
            "machine_room_beside_card_mb".into(),
            serde_json::json!(2000u64),
        );
        obj.insert(
            "processor_tokens_per_sec_7b".into(),
            serde_json::json!(6.5f32),
        );
        let mut cap: NodeCapability = serde_json::from_value(fields).unwrap();
        let resident = |model: &str, gives_way: Option<GivesWay>| ResidentModelLayers {
            model_id: model.into(),
            layers: 10,
            ranges: Vec::new(),
            decode_us_per_layer: None,
            card_layers: None,
            gives_way,
            card_free_at_load_mb: None,
            on_processor_because: None,
            expert_banks: None,
            end_guesser: None,
        };
        cap.resident_layers = vec![
            resident(
                "idle-a",
                Some(GivesWay {
                    card_mb: 3000,
                    machine_mb: 500,
                }),
            ),
            resident(
                "idle-b",
                Some(GivesWay {
                    card_mb: 2000,
                    machine_mb: 0,
                }),
            ),
            resident("busy", None),
        ];

        // A third model: both idle workers give way.
        assert_eq!(cap.memory_for_model_layers_mb("other"), 1000 + 3000 + 2000);
        assert_eq!(cap.card_free_for_mb("other"), Some(6000));
        assert_eq!(cap.processor_beside_card("other"), Some((2500, 6.5)));
        // Model `idle-a` itself: its own worker is held layers, not room.
        assert_eq!(cap.memory_for_model_layers_mb("idle-a"), 1000 + 2000);
        assert_eq!(cap.processor_beside_card("idle-a"), Some((2000, 6.5)));

        // A processor node: its machine budget gains the machine figures.
        cap.ram_model_budget_mb = Some(4096);
        assert_eq!(cap.memory_for_model_layers_mb("other"), 4096 + 500);
        assert_eq!(cap.memory_for_model_layers_mb("idle-a"), 4096);
    }

    /// **A card node's room for a NEW load is the budget it states, plus what
    /// idle workers of other models give back there** (#483 (b) D1) — never
    /// the driver's free figure, and nothing from a node that does not state
    /// it or whose models run on its processor.
    #[test]
    fn a_card_nodes_room_for_a_new_load_is_the_budget_it_states() {
        let card = serde_json::json!({
            "name": "card",
            "vram_total_mb": 12288u64,
            "vram_available_mb": 8768u64,
            "memory_bandwidth_gbps": 360.0f32,
        });
        let mut fields = base_fields();
        fields.as_object_mut().unwrap().insert("gpu".into(), card);
        let older: NodeCapability = serde_json::from_value(fields.clone()).unwrap();
        assert_eq!(older.card_room_for("m"), None, "an older card node");

        fields
            .as_object_mut()
            .unwrap()
            .insert("card_room_mb".into(), serde_json::json!(7900u64));
        let mut cap: NodeCapability = serde_json::from_value(fields).unwrap();
        assert_eq!(cap.card_room_for("m"), Some(7900));
        assert_eq!(
            cap.memory_for_model_layers_mb("m"),
            8768,
            "the driver's figure is still what a held range is weighed by"
        );
        cap.resident_layers = vec![ResidentModelLayers {
            model_id: "idle".into(),
            layers: 10,
            ranges: Vec::new(),
            decode_us_per_layer: None,
            card_layers: None,
            gives_way: Some(GivesWay {
                card_mb: 3000,
                machine_mb: 500,
            }),
            card_free_at_load_mb: None,
            on_processor_because: None,
            expert_banks: None,
            end_guesser: None,
        }];
        assert_eq!(cap.card_room_for("m"), Some(7900 + 3000));
        assert_eq!(cap.card_room_for("idle"), Some(7900), "its own worker");

        cap.ram_model_budget_mb = Some(4096);
        assert_eq!(
            cap.card_room_for("m"),
            None,
            "a node whose models run on its processor"
        );
    }

    /// **A worker of ANOTHER model that does not give way yet is room this node
    /// may have again; the planned model's own, an idle one, or an empty entry
    /// is not** (#479). The other half of the `gives_way` reading above.
    #[test]
    fn room_held_by_another_models_busy_worker_is_named_and_only_that() {
        let mut cap: NodeCapability = serde_json::from_value(base_fields()).unwrap();
        let resident =
            |model: &str, layers: u32, gives_way: Option<GivesWay>| ResidentModelLayers {
                model_id: model.into(),
                layers,
                ranges: Vec::new(),
                decode_us_per_layer: None,
                card_layers: None,
                gives_way,
                card_free_at_load_mb: None,
                on_processor_because: None,
                expert_banks: None,
                end_guesser: None,
            };
        // Nothing resident (also what an older build states): nothing held.
        assert!(!cap.room_held_by_other_models("planned"));
        let idle = Some(GivesWay {
            card_mb: 3000,
            machine_mb: 0,
        });
        cap.resident_layers = vec![resident("planned", 10, None), resident("idle", 10, idle)];
        assert!(
            !cap.room_held_by_other_models("planned"),
            "the planned model's own worker is held layers, an idle one is room already"
        );
        cap.resident_layers.push(resident("empty", 0, None));
        assert!(
            !cap.room_held_by_other_models("planned"),
            "an entry with no layers holds nothing"
        );
        cap.resident_layers.push(resident("busy", 10, None));
        assert!(cap.room_held_by_other_models("planned"));
    }

    /// A card is where models run only when the node says so by stating NO
    /// system-memory budget. One told to use its processor (`gpu_layers = 0`)
    /// still gossips the card and must not be priced as reading prompts on
    /// it; one predating the budget field is read as it always was.
    #[test]
    fn a_card_the_node_does_not_use_is_not_where_its_models_run() {
        let card = serde_json::json!({
            "name": "card",
            "vram_total_mb": 8192u64,
            "vram_available_mb": 6000u64,
            "memory_bandwidth_gbps": 0.0f32,
        });
        let with = |fields: &[(&str, serde_json::Value)]| {
            let mut v = base_fields();
            for (k, val) in fields {
                v.as_object_mut().unwrap().insert((*k).into(), val.clone());
            }
            serde_json::from_value::<NodeCapability>(v).unwrap()
        };
        assert!(with(&[("gpu", card.clone())]).models_run_on_card());
        assert!(
            !with(&[
                ("gpu", card),
                ("ram_model_budget_mb", serde_json::json!(4096u64))
            ])
            .models_run_on_card(),
            "a card beside a stated RAM budget is a card the node does not use"
        );
        assert!(!with(&[]).models_run_on_card(), "no card, no card");
    }

    /// A node that HAS a card and has been told not to use it
    /// (`inference.gpu_layers = 0`) still gossips that card, because it is
    /// really there. Its models nonetheless load into system memory, so
    /// judging it by video memory measured what its models would never
    /// occupy — and a peer scheduling onto it sized the segment from the
    /// wrong pool entirely.
    ///
    /// Stating the system-memory budget is how such a node says where its
    /// models go, which is why that field is tested before the card.
    #[test]
    fn a_card_the_node_will_not_use_does_not_answer_for_its_memory() {
        let mut v = base_fields();
        let obj = v.as_object_mut().unwrap();
        obj.insert("ram_model_budget_mb".into(), serde_json::json!(2048u64));
        obj.insert(
            "gpu".into(),
            serde_json::json!({
                "name": "card it will not use",
                "vram_total_mb": 8192u64,
                "vram_available_mb": 6000u64,
                "memory_bandwidth_gbps": 0.0f32,
            }),
        );
        let cap: NodeCapability = serde_json::from_value(v).unwrap();
        assert_eq!(
            cap.memory_for_model_layers_mb("m"),
            2048,
            "the models load in RAM, so the RAM budget is what bounds them"
        );
    }

    /// #551 (2026-12-05): a capability from before `worker_ends` decodes with
    /// none, and ours reads back the same; a kind a newer build names reads as
    /// `Unknown`, never a failed decode — a capability that fails to decode
    /// loses the peer's whole announcement; a reader keeps the newest
    /// `MOST_WORKER_ENDS` and none naming an over-long model id; and a node
    /// with no ends sends no field at all.
    #[test]
    fn worker_ends_decode_on_either_release_and_a_reader_keeps_them_bounded() {
        let old: NodeCapability = serde_json::from_value(base_fields()).unwrap();
        assert!(old.worker_ends.is_empty());
        assert!(
            serde_json::to_value(&old)
                .unwrap()
                .get("worker_ends")
                .is_none(),
            "no ends, no field"
        );
        let end = |model: &str, at: i64, how: &str| serde_json::json!({"model_id": model, "at": at, "ran_secs": 40u64, "how": how});
        let mut v = base_fields();
        v.as_object_mut().unwrap().insert(
            "worker_ends".into(),
            serde_json::json!([
                end("qwen2.5-14b", 1, "stopped"),
                end("qwen2.5-14b", 2, "fatal"),
                end("m", 3, "a_kind_from_a_newer_build"),
            ]),
        );
        let cap: NodeCapability = serde_json::from_value(v).unwrap();
        let kinds: Vec<_> = cap.worker_ends.iter().map(|e| e.how).collect();
        assert_eq!(
            kinds,
            [
                WorkerEndKind::Stopped,
                WorkerEndKind::Fatal,
                WorkerEndKind::Unknown
            ]
        );
        let back: NodeCapability =
            serde_json::from_value(serde_json::to_value(&cap).unwrap()).unwrap();
        assert_eq!(back.worker_ends, cap.worker_ends);

        let mut v = base_fields();
        let mut many: Vec<serde_json::Value> = (0..20).map(|i| end("m", i, "exited")).collect();
        many.insert(
            5,
            end(
                &"x".repeat(MOST_WORKER_END_MODEL_ID_BYTES + 1),
                99,
                "exited",
            ),
        );
        v.as_object_mut()
            .unwrap()
            .insert("worker_ends".into(), serde_json::Value::Array(many));
        let mut cap: NodeCapability = serde_json::from_value(v).unwrap();
        cap.keep_worker_ends_bounded();
        let kept: Vec<i64> = cap.worker_ends.iter().map(|e| e.at).collect();
        assert_eq!(
            kept,
            (12..20).collect::<Vec<_>>(),
            "the newest eight, oldest first"
        );
    }

    /// A capability from before `part_moves` decodes with none and sends no
    /// field; a kind a newer build names reads as `Unknown`; a reader keeps the
    /// newest `MOST_PART_MOVES`, none naming an over-long model id.
    #[test]
    fn part_moves_decode_on_either_release_and_a_reader_keeps_them_bounded() {
        let old: NodeCapability = serde_json::from_value(base_fields()).unwrap();
        assert!(old.part_moves.is_empty());
        let sent = serde_json::to_value(&old).unwrap();
        assert!(sent.get("part_moves").is_none(), "no moves, no field");
        let one = |model: &str, at: i64, how: &str| serde_json::json!({"model_id": model, "part": 3, "at": at, "how": how});
        let mut many: Vec<serde_json::Value> =
            (0..40).map(|i| one("m", i, "gave_back_for_room")).collect();
        many.push(one(
            &"x".repeat(MOST_WORKER_END_MODEL_ID_BYTES + 1),
            99,
            "took_a_hole",
        ));
        many.push(one("m", 100, "a_kind_from_a_newer_build"));
        let mut v = base_fields();
        v.as_object_mut()
            .unwrap()
            .insert("part_moves".into(), serde_json::Value::Array(many));
        let mut cap: NodeCapability = serde_json::from_value(v).unwrap();
        cap.keep_part_moves_bounded();
        let kept: Vec<i64> = cap.part_moves.iter().map(|m| m.at).collect();
        assert_eq!(kept, (25..40).chain([100]).collect::<Vec<_>>());
        assert_eq!(cap.part_moves[15].how, PartMoveKind::Unknown);
        assert!(!PartMoveKind::Unknown.gave_back());
        let back: NodeCapability =
            serde_json::from_value(serde_json::to_value(&cap).unwrap()).unwrap();
        assert_eq!(back.part_moves, cap.part_moves);
    }

    /// #540 (2026-12-06): a capability from before `rtt_minima` decodes with
    /// none and sends no field; a published figure is rounded UP, so it never
    /// reads nearer than it measured; and a reader keeps only finite, in-range
    /// figures, none about the sender itself, one per peer, at most
    /// `MOST_RTT_MINIMA_KEPT` — every list here is one the other computer sized.
    #[test]
    fn rtt_minima_decode_on_either_release_round_up_and_a_reader_keeps_them_bounded() {
        let old: NodeCapability = serde_json::from_value(base_fields()).unwrap();
        assert!(old.rtt_minima.is_empty());
        assert!(serde_json::to_value(&old)
            .unwrap()
            .get("rtt_minima")
            .is_none());

        assert_eq!(RttMinimum::published_ms(0.4), 5.0);
        assert_eq!(RttMinimum::published_ms(5.0), 5.0);
        assert_eq!(RttMinimum::published_ms(5.1), 10.0);
        assert_eq!(RttMinimum::published_ms(126.0), 130.0);

        let entry = |peer: u8, ms: serde_json::Value| serde_json::json!({"peer": vec![peer; 32], "ms": ms, "samples": 9});
        let mut list = vec![
            entry(1, serde_json::json!(130.0)),
            entry(0, serde_json::json!(5.0)), // the sender, about itself
            entry(2, serde_json::json!(-5.0)),
            entry(3, serde_json::json!(0.0)),
            entry(4, serde_json::json!(MOST_RTT_MINIMUM_MS + 1.0)),
            entry(1, serde_json::json!(10.0)), // a second word on the same peer
            entry(5, serde_json::json!(0.3)),  // finer than any build publishes
        ];
        list.extend((10..100u8).map(|p| entry(p, serde_json::json!(20.0))));
        let mut v = base_fields();
        v.as_object_mut()
            .unwrap()
            .insert("rtt_minima".into(), serde_json::Value::Array(list));
        let mut cap: NodeCapability = serde_json::from_value(v).unwrap();
        let back: NodeCapability =
            serde_json::from_value(serde_json::to_value(&cap).unwrap()).unwrap();
        assert_eq!(back.rtt_minima, cap.rtt_minima, "ours reads back the same");
        cap.keep_rtt_minima_bounded();
        assert_eq!(cap.rtt_minima.len(), MOST_RTT_MINIMA_KEPT);
        assert_eq!(cap.rtt_minima[0].peer, NodeId([1; 32]));
        assert_eq!(
            cap.rtt_minima[0].ms, 130.0,
            "the first word on a peer stands"
        );
        assert_eq!(cap.rtt_minima[1].peer, NodeId([5; 32]));
        assert_eq!(
            cap.rtt_minima[1].ms, 5.0,
            "rounded up as this build publishes"
        );
        assert_eq!(cap.rtt_minima[2].peer, NodeId([10; 32]));
        assert!(cap
            .rtt_minima
            .iter()
            .all(|m| m.peer != cap.node_id && m.ms > 0.0 && m.ms <= MOST_RTT_MINIMUM_MS));
    }

    /// #400 (2026-11-14): a capability from before `storage` decodes with none
    /// (a peer then reads its free disk as its room, as before); ours carries
    /// it and reads back the same; a limit kind a newer build names reads as
    /// `Unknown`, never a failed decode — a capability that fails to decode
    /// loses the peer's whole announcement.
    #[test]
    fn storage_decodes_on_either_release_and_an_unknown_limit_kind_is_unknown() {
        let old: NodeCapability = serde_json::from_value(base_fields()).unwrap();
        assert_eq!(old.storage, None);
        let mut v = base_fields();
        v.as_object_mut().unwrap().insert(
            "storage".into(),
            serde_json::json!({
                "limit_mb": 25_000u64,
                "held_mb": 40_000u64,
                "spare_mb": 3_000u64,
                "limited_by": "share_of_disk",
            }),
        );
        let cap: NodeCapability = serde_json::from_value(v.clone()).unwrap();
        let storage = cap.storage.expect("said");
        assert_eq!(
            (storage.free_mb(), storage.room_mb(), storage.limited_by),
            (0, 3_000, StorageLimitKind::ShareOfDisk),
            "over its limit: nothing free, what it would give back is its room"
        );
        assert!(!storage.full());
        assert_eq!(serde_json::to_value(&cap).unwrap()["storage"], v["storage"]);
        v["storage"]["limited_by"] = serde_json::json!("a_kind_from_a_newer_build");
        let newer: NodeCapability = serde_json::from_value(v.clone()).unwrap();
        assert_eq!(newer.storage.unwrap().limited_by, StorageLimitKind::Unknown);
        v["storage"] = serde_json::json!({ "limit_mb": 1_000u64, "held_mb": 400u64 });
        let bare: NodeCapability = serde_json::from_value(v).unwrap();
        assert!(
            bare.storage.unwrap().full(),
            "600 MB free and nothing to give back holds no part"
        );
    }

    /// The other direction: OUR announcement reaching a node that predates the
    /// field. Reproduced against a struct with the pre-change shape, because
    /// "serde ignores unknown fields" is cheap to check and expensive to be
    /// wrong about — a mixed-version swarm is the normal state during a
    /// rollout, and a deserialisation failure here would be silent.
    #[test]
    fn our_announcement_still_decodes_on_a_node_that_predates_the_budget_field() {
        #[derive(serde::Deserialize)]
        #[allow(dead_code)]
        struct OldCapability {
            node_id: NodeId,
            ram_total_mb: u64,
            ram_available_mb: u64,
            disk_available_mb: u64,
            version: String,
        }

        let mut v = base_fields();
        v.as_object_mut()
            .unwrap()
            .insert("ram_model_budget_mb".into(), serde_json::json!(2048u64));
        let json = serde_json::to_string(&v).unwrap();
        let old: OldCapability =
            serde_json::from_str(&json).expect("an older node must still decode our announcement");
        assert_eq!(
            old.ram_available_mb, 4096,
            "and reads the field it does know, unchanged"
        );
    }

    /// #91: a peer-exchange answer carries the answerer's coordinate. A node
    /// from before the field still decodes our answer (control messages are
    /// JSON and these structs take unknown fields), an answer from such a node
    /// reads as "no coordinate" (the asker then uses the capability's), and an
    /// answer without one is the old bytes exactly.
    #[test]
    fn a_peer_exchange_answer_with_or_without_a_coordinate_decodes_on_either_release() {
        #[derive(serde::Deserialize)]
        struct OldPeerExchangeResponse {
            peers: Vec<String>,
        }
        let ours = PeerExchangeResponse {
            peers: vec!["/ip4/1.2.3.4/tcp/8810".into()],
            coord: Some(crate::netcoord::NetworkCoord::new()),
        };
        let json = serde_json::to_string(&ours).unwrap();
        assert!(json.contains("\"coord\""));
        let old: OldPeerExchangeResponse =
            serde_json::from_str(&json).expect("an older node must still decode our answer");
        assert_eq!(old.peers, ours.peers);

        let from_old: PeerExchangeResponse =
            serde_json::from_str(r#"{"peers":["/ip4/1.2.3.4/tcp/8810"]}"#).unwrap();
        assert!(from_old.coord.is_none());
        let without = PeerExchangeResponse {
            peers: vec![],
            coord: None,
        };
        assert_eq!(
            serde_json::to_string(&without).unwrap(),
            r#"{"peers":[]}"#,
            "no coordinate adds nothing to the wire"
        );
    }

    /// A report names a peer's missing features from `features::NAMED`; a bit
    /// left out of it would be missing from every report without a sound. Read
    /// against this file's own definitions, settings-only bits included.
    #[test]
    fn every_feature_bit_is_named() {
        let src = include_str!("node.rs");
        let module = src.split("pub mod features").nth(1).unwrap();
        let defined = module
            .split("pub const ALL")
            .next()
            .unwrap()
            .matches(": u64 = 1 << ")
            .count();
        assert_eq!(features::NAMED.len(), defined, "every bit defined is named");
        let named = features::NAMED.iter().fold(0u64, |acc, (bit, _)| {
            assert_eq!(bit.count_ones(), 1);
            assert_eq!(acc & bit, 0, "a bit named twice");
            acc | bit
        });
        assert_eq!(features::ALL & !named, 0);
        assert_eq!(
            features::names(features::PEX_CIRCUITS | features::RELAY),
            vec!["RELAY", "PEX_CIRCUITS"]
        );
    }

    /// The second word (#754): none from an older node, its own names in a report,
    /// and a bit this build does not know is carried on without a sound.
    #[test]
    fn the_second_word_of_features_is_none_from_an_older_node() {
        let mut v = base_fields();
        let old: NodeCapability = serde_json::from_value(v.clone()).unwrap();
        assert!(!old.features_more.supports(features::More::READS_PACKED));
        assert_eq!(
            features::lacking(features::ALL & !features::RELAY, old.features_more),
            vec!["RELAY", "READS_PACKED", "TURNED_WEIGHTS"]
        );

        v.as_object_mut().unwrap().insert(
            "features_more".into(),
            serde_json::json!(0b11u64 | (1 << 40)),
        );
        let newer: NodeCapability = serde_json::from_value(v).unwrap();
        assert!(newer.features_more.supports(features::More::READS_PACKED));
        assert!(features::lacking(features::ALL, newer.features_more).is_empty());

        let src = include_str!("node.rs");
        let defined = src
            .split("impl More {")
            .nth(1)
            .unwrap()
            .split("pub const ALL")
            .next()
            .unwrap()
            .matches(": Self = Self(")
            .count();
        assert_eq!(features::More::NAMED.len(), defined, "every one is named");
    }

    #[test]
    fn old_capability_parses_as_featureless() {
        // A pre-negotiation node announces NONE of the new fields.
        let cap: NodeCapability = serde_json::from_value(base_fields()).unwrap();
        assert!(!cap.relay_capable);
        assert_eq!(cap.features, 0);
        assert_eq!(cap.protocol_version, 0);
        assert!(cap.relay_reservations.is_empty());
        // The negotiation gate correctly refuses to send it relay traffic.
        assert!(!features::supports(cap.features, features::RELAY));
    }

    #[test]
    fn future_capability_with_unknown_fields_still_parses() {
        // A NEWER node announces extra fields we don't know about, and feature
        // bits beyond the ones we implement.
        let mut v = base_fields();
        let obj = v.as_object_mut().unwrap();
        obj.insert("version".into(), serde_json::json!("9.9.9"));
        obj.insert("relay_capable".into(), serde_json::json!(true));
        obj.insert("protocol_version".into(), serde_json::json!(9u16));
        // RELAY bit set plus higher, unknown bits.
        obj.insert(
            "features".into(),
            serde_json::json!(features::RELAY | (1u64 << 40)),
        );
        obj.insert("a_future_field".into(), serde_json::json!({"nested": true}));
        obj.insert("another_future_list".into(), serde_json::json!([1, 2, 3]));

        let cap: NodeCapability = serde_json::from_value(v).unwrap();
        assert!(cap.relay_capable);
        // We act on the common subset: we understand RELAY even though the peer
        // also advertises bits we don't.
        assert!(features::supports(cap.features, features::RELAY));
    }

    #[test]
    fn current_capability_round_trips() {
        let mut v = base_fields();
        let obj = v.as_object_mut().unwrap();
        obj.insert("relay_capable".into(), serde_json::json!(true));
        obj.insert(
            "protocol_version".into(),
            serde_json::json!(PROTOCOL_VERSION),
        );
        obj.insert("features".into(), serde_json::json!(features::ALL));
        let cap: NodeCapability = serde_json::from_value(v).unwrap();
        let round: NodeCapability =
            serde_json::from_str(&serde_json::to_string(&cap).unwrap()).unwrap();
        assert_eq!(round.features, features::ALL);
        assert_eq!(round.protocol_version, PROTOCOL_VERSION);
        assert!(round.relay_capable);
    }
}

#[cfg(test)]
mod resident_ranges_tests {
    use super::version_compat_tests::base_fields;
    use super::*;

    /// How many of ONE range's layers a peer's card runs: the range's own word,
    /// else the model's count shared by width and never rounded up to "all on
    /// the card" while the node says some layer is not.
    #[test]
    fn a_ranges_card_layers_are_its_own_word_or_its_share_of_the_models() {
        let range = |start, end, card_layers| ResidentLayerRange {
            start,
            end,
            releasable_layers: 0,
            card_layers,
        };
        let entry = |card_layers: Option<u32>, ranges: Vec<ResidentLayerRange>| {
            let entry: ResidentModelLayers = serde_json::from_value(serde_json::json!({
                "model_id": "m", "layers": 39, "card_layers": card_layers, "ranges": ranges,
            }))
            .unwrap();
            let of: Vec<_> = entry
                .ranges
                .iter()
                .map(|r| entry.card_layers_of(r))
                .collect();
            of
        };
        let own = vec![range(39, 64, Some(25)), range(21, 35, Some(10))];
        assert_eq!(entry(Some(35), own), [Some(25), Some(10)]);
        let unsaid = || vec![range(39, 64, None), range(21, 35, None)];
        assert_eq!(entry(Some(35), unsaid()), [Some(22), Some(12)], "shared");
        assert_eq!(entry(Some(39), unsaid()), [Some(25), Some(14)], "all");
        assert_eq!(entry(Some(0), unsaid()), [Some(0), Some(0)], "none");
        assert_eq!(entry(None, unsaid()), [None, None], "an older node");
        assert_eq!(
            entry(Some(9), vec![range(0, 9, Some(12))]),
            [Some(9)],
            "never more than the range is wide"
        );
    }

    /// A residency entry from a build before FUTURE_WORK #99 carries a count
    /// and no ranges, and must still parse — to NO ranges, which a reader
    /// takes as "priced by the count, as before". And one that carries ranges
    /// must survive the wire exactly, `releasable_layers` included, because a
    /// peer's plan is priced off it.
    #[test]
    fn a_residency_entry_with_or_without_ranges_reads_as_it_was_sent() {
        let mut v = base_fields();
        v.as_object_mut().unwrap().insert(
            "resident_layers".into(),
            serde_json::json!([{ "model_id": "glm", "layers": 12 }]),
        );
        let old: NodeCapability = serde_json::from_value(v).unwrap();
        assert_eq!(old.resident_layers.len(), 1);
        assert_eq!(old.resident_layers[0].layers, 12);
        assert!(
            old.resident_layers[0].ranges.is_empty(),
            "an older build's entry has no ranges, and must not be given any"
        );

        let entry = ResidentModelLayers {
            model_id: "glm".into(),
            layers: 14,
            ranges: vec![
                ResidentLayerRange {
                    start: 2,
                    end: 14,
                    releasable_layers: 0,
                    card_layers: None,
                },
                ResidentLayerRange {
                    start: 20,
                    end: 22,
                    releasable_layers: 2,
                    card_layers: None,
                },
            ],
            decode_us_per_layer: Some(1_250),
            card_layers: Some(9),
            gives_way: Some(GivesWay {
                card_mb: 900,
                machine_mb: 300,
            }),
            card_free_at_load_mb: Some(5_748),
            on_processor_because: Some(OnProcessorBecause::NotEnoughVram),
            expert_banks: None,
            end_guesser: None,
        };
        let back: ResidentModelLayers =
            serde_json::from_str(&serde_json::to_string(&entry).unwrap()).unwrap();
        assert_eq!(back, entry);
        assert!(serde_json::to_string(&entry)
            .unwrap()
            .contains(r#""on_processor_because":"not_enough_vram""#));

        // Why a worker sits on the processor (#498): a word this build does
        // not know is `Unknown`, never a capability refused whole.
        let newer: ResidentModelLayers = serde_json::from_value(serde_json::json!({
            "model_id": "glm", "layers": 3, "on_processor_because": "a_reason_from_later"
        }))
        .unwrap();
        assert_eq!(
            newer.on_processor_because,
            Some(OnProcessorBecause::Unknown)
        );

        // A worker's own decode speed (#3 (f)), its card's share (#361) and
        // what it gives way (#447): an older build's entry has none, and an
        // entry without them sends nothing an older build would have to read
        // past.
        assert_eq!(old.resident_layers[0].decode_us_per_layer, None);
        assert_eq!(old.resident_layers[0].card_layers, None);
        assert_eq!(old.resident_layers[0].gives_way, None);
        assert_eq!(old.resident_layers[0].card_free_at_load_mb, None);
        assert_eq!(old.resident_layers[0].on_processor_because, None);
        assert_eq!(old.resident_layers[0].expert_banks, None);
        assert_eq!(old.resident_layers[0].end_guesser, None);
        let unmeasured = ResidentModelLayers {
            decode_us_per_layer: None,
            card_layers: None,
            gives_way: None,
            card_free_at_load_mb: None,
            on_processor_because: None,
            expert_banks: None,
            end_guesser: None,
            ..entry
        };
        let sent = serde_json::to_string(&unmeasured).unwrap();
        assert!(!sent.contains("decode_us_per_layer"));
        assert!(!sent.contains("card_layers"));
        assert!(!sent.contains("gives_way"));
        assert!(!sent.contains("card_free_at_load_mb"));
        assert!(!sent.contains("on_processor_because"));
        assert!(!sent.contains("expert_banks"));
        assert!(!sent.contains("end_guesser"));

        // A peer's expert banks (#366 (5)) cross whole, a share a later build
        // leaves out reads as none, and a field it adds is read past.
        let banked = ResidentModelLayers {
            expert_banks: Some(ExpertBanks {
                banked_layers: 48,
                slots: 18,
                found_pct: Some(60),
                copied_pct: Some(25),
            }),
            ..unmeasured.clone()
        };
        let back: ResidentModelLayers =
            serde_json::from_str(&serde_json::to_string(&banked).unwrap()).unwrap();
        assert_eq!(back, banked);
        // What guesses where a split ends there: a word a later build adds is
        // read as unknown, never a refused capability.
        let guesses: ResidentModelLayers = serde_json::from_value(serde_json::json!({
            "model_id": "q", "layers": 18, "end_guesser": "no_room"
        }))
        .unwrap();
        assert_eq!(guesses.end_guesser, Some(crate::BlockDrafterState::NoRoom));
        let later: ResidentModelLayers = serde_json::from_value(serde_json::json!({
            "model_id": "q", "layers": 18, "end_guesser": "asleep"
        }))
        .unwrap();
        assert_eq!(later.end_guesser, Some(crate::BlockDrafterState::Unknown));
        let sparse: ResidentModelLayers = serde_json::from_value(serde_json::json!({
            "model_id": "q", "layers": 48,
            "expert_banks": { "banked_layers": 48, "slots": 18, "pinned_mb": 10008 }
        }))
        .unwrap();
        assert_eq!(
            sparse.expert_banks,
            Some(ExpertBanks {
                banked_layers: 48,
                slots: 18,
                found_pct: None,
                copied_pct: None,
            })
        );

        // A range whose sender left `releasable_layers` out releases nothing —
        // the side that cannot over-credit a peer.
        let partial: ResidentLayerRange =
            serde_json::from_value(serde_json::json!({ "start": 2, "end": 14 })).unwrap();
        assert_eq!(partial.releasable_layers, 0);
    }
}

#[cfg(test)]
mod expert_banks_tests {
    use super::ExpertBanks;

    /// A published share moves in 5-point steps, rounded DOWN, so a banked
    /// worker's capability is not news after every decode step; nothing
    /// picked is no share at all, and a part past its whole is the whole.
    #[test]
    fn a_banks_share_is_published_in_coarse_steps() {
        assert_eq!(ExpertBanks::share_pct(0, 0), None);
        assert_eq!(ExpertBanks::share_pct(0, 7), Some(0));
        assert_eq!(ExpertBanks::share_pct(615, 1000), Some(60));
        assert_eq!(ExpertBanks::share_pct(649, 1000), Some(60));
        assert_eq!(ExpertBanks::share_pct(650, 1000), Some(65));
        assert_eq!(ExpertBanks::share_pct(1000, 1000), Some(100));
        assert_eq!(ExpertBanks::share_pct(u64::MAX, 3), Some(100));
        assert_eq!(ExpertBanks::share_pct(u64::MAX / 2, u64::MAX), Some(45));
    }
}

#[cfg(test)]
mod serving_inference_tests {
    use super::version_compat_tests::base_fields;
    use super::*;

    /// **A node that says nothing about serving is willing to serve.**
    ///
    /// `can_serve_inference` was added after v0.3.189, so every node already in
    /// the swarm advertises a capability without it. If the missing field read
    /// as `false`, a coordinator on the new build would exclude every peer on
    /// an older one from inference — the whole swarm, on the day of release,
    /// and silently, because each such node is healthy and simply never chosen.
    ///
    /// This is `PeerResidency::WarmAmountUnknown`'s rule in a second place:
    /// silence is unknown, and unknown is never a refusal.
    #[test]
    fn a_capability_without_the_field_can_still_serve() {
        let v = base_fields();
        assert!(
            v.as_object().unwrap().get("can_serve_inference").is_none(),
            "this fixture must NOT carry the field — it stands in for a node \
             built before it existed"
        );
        let cap: NodeCapability = serde_json::from_value(v).unwrap();
        assert!(
            cap.can_serve_inference,
            "a peer that has never heard of this field must remain a candidate"
        );
    }

    /// And an explicit refusal survives the wire, in both directions — the
    /// withdrawal is worthless if it does not reach the peers doing the routing.
    #[test]
    fn an_explicit_refusal_round_trips() {
        let mut v = base_fields();
        v.as_object_mut()
            .unwrap()
            .insert("can_serve_inference".into(), serde_json::json!(false));

        let cap: NodeCapability = serde_json::from_value(v).unwrap();
        assert!(!cap.can_serve_inference);

        let round: NodeCapability =
            serde_json::from_str(&serde_json::to_string(&cap).unwrap()).unwrap();
        assert!(
            !round.can_serve_inference,
            "the refusal must not be dropped when we re-serialise it — this \
             struct is re-broadcast, so a lost `false` reads as a recovery"
        );
    }
}
