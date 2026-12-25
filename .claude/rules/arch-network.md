---
paths:
  - "src/network/**"
  - "src/daemon/dispatch/**"
  - "src/crypto/**"
  - "src/pool/**"
  - "src/update.rs"
  - "src/model/manifest.rs"
  - "src/model/registry.rs"
  - "src/model/acquisition.rs"
  - "src/model/distribution.rs"
  - "crates/swarmllm-types/**"
  - "vendor/libp2p-request-response/src/**"
  - "vendor/quinn-proto/src/**"
  - "src/model/huggingface/**"
  - "src/model/shard.rs"
  - "src/model/parts_checked.rs"
  - "src/model/read_pace.rs"
  - "src/model/lora.rs"
  - "src/identity/**"
  - "src/model/mod.rs"
  - "src/model/canonical.rs"
  - "src/model/reference.rs"
  - "src/daemon/metered.rs"
  - "src/daemon/host_heat.rs"
---

# Network protocol, peers, shards and the model registry

Headings are the rules; read the pointed `docs/invariants/network.md` section before changing what a rule names.

## A disconnect retires a session key; it must not destroy it — and must not keep it

`SessionManager::remove_session` retires the key (openable, never sealable, `PREVIOUS_KEY_GRACE`); a failed `open` calls `request_rekey`.

→ `docs/invariants/network.md` § "A disconnect retires a session key; it must not destroy it"

## A key derived while ANSWERING an exchange waits until the peer proves it has it

A responder parks the key in `unconfirmed`; `open` promotes it. Gated on `features::SESSION_KEY_CONFIRM`.

→ `docs/invariants/network.md` § "A key derived while ANSWERING an exchange…"

## A downloaded shard is hashed OFF the event loop

Never hash a whole shard on the event loop (`shard_verdict_tx`). Guard `the_network_loop_never_hashes_a_shard_inline`.

→ `docs/invariants/network.md` § "A downloaded shard is hashed off the event loop"

## The network loop never waits for the disk (#314)

No disk wait, header parse, or `peer_registry` guard across a write on the loop; commit via `Database::with_write_table`.

→ `docs/invariants/network.md` § "The network loop never waits for the disk"

## One writer per shard file, and finishing one shard says nothing about the others

Claim with `ModelMgmt::claim_shard_download` from the first byte; blame only a sole sender (`PartTransfer::sole_sender`).

→ `docs/invariants/network.md` § "One writer per shard file, and finishing one…"

## Destroying a shard we hold needs better evidence than a stranger's claim

**`ModelRegistry::mismatch_policy`**: quarantine our copy only against the ORIGIN hash; a gossiped disagreement is kept, never settled.

→ `docs/invariants/network.md` § "Destroying a shard we hold needs better…"

## A holder claim means VERIFIED, not transferred

Record a holder only after its BLAKE3 check passed (`progress_claims_the_peer_holds_it`); **`SharedState::parts_servable_here`** says what is served.

→ `docs/invariants/network.md` § "A holder claim means VERIFIED, not transferred"

## A held part is read again only when it changed (#477)

`verify_shard` takes a required `Reread`; a part that changed while read judges nothing (`shard::judged_nothing`). A/B `…_PARTS_CHECKED=0`.

→ `docs/invariants/network.md` § "A held part is read again only when it changed"

## The activity list reports a TRANSITION; the log may report every message

Gate an `emit_activity` event on a state change, one entry per event not per item.

→ `docs/invariants/network.md` § "The activity list reports a TRANSITION; the…"

## A holder record names a BUILD, not just a shard

**`ModelRegistry::shard_holders`** filters other builds; never count from `all_shard_entries`. Guard `a_holder_count_shown_to_a_person_is_the_count_that_can_serve`.

→ `docs/invariants/network.md` § "A holder record names a BUILD, not just a shard"

## One upload per model id, on every node

**`model::canonical`** answers which file IS a model; never reorder `TRUSTED_HF_PUBLISHERS`; peer manifests pass `SharedState::judge_peer_manifest`. A peer's header must match `ModelRegistry::header_digest` (#589).

→ `docs/invariants/network.md` § "A vision encoder is fetched by its own origin, and pinned"
→ `docs/invariants/network.md` § "One upload per model id, on every node"

## ACK-Timeout Fast-Fail for rr Sends

Streaming rr sends MUST set `SendDirectMessage.delivery_request_id` for the `RR_ACK_TIMEOUT_SECS` sweep, relayed too: ACKed once the TARGET is (`relay::RelayHop`, #610). A repeated hand-off (same id, sender, digest) is left to its run (`dispatch::hand_offs_running::claim`).

→ `docs/invariants/network.md` § "ACK-Timeout Fast-Fail for rr Sends"

## A connection the swarm DENIED is forgotten by request-response

**`forget_denied_connection`** drops it; per-connection state also cleans up on `ListenFailure` / `DialFailure`.

→ `docs/invariants/network.md` § "A connection the swarm DENIED is forgotten by…"

## A request failure closes a connection only when it means silence (#290)

**`connections::failure_counts_as_silence`** (in `note_rr_failure`): only `Timeout` and `UnsupportedProtocols` count.

→ `docs/invariants/network.md` § "A connection that just died is not a peer…"

## A split keeps its conversation's prompt between turns (#10; reply: #433 (3))

**`pipeline::split_prompt_cache`** decides, only if EVERY segment advertises `features::SPLIT_PROMPT_CACHE`; trailers `0x0D` (AAD-bound), `0x09`. A reply's end sends `KeepReply` for the cancel (`KEEPS_REPLY`, owner-checked), not for a recurrent model (#643). A/B `…_SPLIT_PROMPT_CACHE=0`, `…_KEEP_REPLY=0|always`. A recurrent first conversation saves its opening too (#639): `0x18`, only if EVERY segment advertises `features::SPLIT_OPENING_SAVE`; `model_worker::split_opening_point` bounds it, `PrefixCache::mark_chain_opening` keeps it. A/B `…_SPLIT_OPENING_SAVE=0`.

→ `docs/invariants/network.md` § "A split keeps its conversation's prompt between turns"

## A split reads its prompt in pieces, every machine at once (#171)

`pipeline::prompt_chunks`; trailer `0x0E` (AAD-bound) gated at the SENDER on `features::PROMPT_CHUNKS`. A/B `…_PROMPT_CHUNKS=0`.

→ `docs/invariants/network.md` § "A split reads its prompt in pieces"

## A prompt pass's rows cross rotated to a peer that reads them (#647)

**`pipeline_stream::rotated_rows_for`** is the one answer; `features::ROTATED_ROWS`, off-thread (`rows_as_read_by_off_thread`), only a family it was MEASURED on (`rotated::MEASURED_ON`, #672). A/B `…_ROTATED_ROWS=0`. Checks too where no stand-in learns (#652): `SharedState::narrowing_checks`; a serving node narrows where a check ARRIVED so (`HiddenRows::served`).

→ `docs/invariants/network.md` § "A prompt pass's rows cross rotated…" and the next

## Gemma's rows cross as 8-bit floats to a peer that reads them (#757)

A WORKER writes rows with **`tensor_util::rows_to_bytes`** (`ModelArch::rows_cross_as_floats`: `quant::float8`, else Q8_0); **`pipeline_stream::rows_in_an_encoding_it_reads`** gives a peer without `features::FLOAT8_ROWS` Q8_0, whole rows only (answers: `answer_…`). A/B `…_FLOAT8_ROWS=0`.

→ `docs/invariants/network.md` § "Gemma's rows cross as 8-bit floats"

## A tensor forward is acknowledged on receipt; a result is always its own request

Ack a `LayerForward` at decode (`features::FORWARD_ACK`); `LayerResult` trailers `0x0A` (`features::SERVED_TIME`), `0x0C` (`features::HOW_SERVED`).

→ `docs/invariants/network.md` § "A tensor forward is acknowledged on receipt;…"

## A conversation served here is ended only by the computer that owns it (#512)

A `CancelInference` acts only from the owner (`dispatch::cancel_is_the_owners`); never act on a request id alone.

→ `docs/invariants/network.md` § "A conversation served here is ended only by…"

## A chain hop tells its coordinator its own time, once, straight (#427)

`SwarmMessage::HopTimings`: once, gated at the SENDER on `features::HOP_TIMINGS`, never relayed (`is_relay_eligible`).

→ `docs/invariants/network.md` § "A chain hop tells its coordinator its own time"

## A hand-off's prompt read is reported while it runs, and only lengthens a wait (#430)

`SwarmMessage::PromptProgress` needs `features::PROMPT_PROGRESS`; a report only lengthens a wait, never prices a peer.

→ `docs/invariants/network.md` § "A hand-off's prompt read is reported while it runs"

## A hand-off's last frame says how its writer guessed

`GenerateUsage::how_guessed` is logged, never priced; never add a field that narrows `Plain`.

→ `docs/invariants/network.md` § "A hand-off's last frame says how its writer guessed"

## A block drafter's rows come back with the answer, asked for and bounded (#428 stage 3)

`block_rows_wanted` (`0x14`) gated at the SENDER on `features::SENDS_BLOCK_ROWS`; `LayerResult::block_rows` (`0x0B`) bounded on read; over a link PACKED where the ask names `BlockRowsWanted::READS_PACKED` (`block_draft::packed`, #683). A refused drafter is asked none.

→ `docs/invariants/network.md` § "A block drafter's rows come back with the answer"

## A split token crosses on the pipeline stream, keyed by (request, peer)

`inference.persistent_pipeline_stream` stays OFF (#133); run the failover rigs before any default flip.

→ `docs/invariants/network.md` § "A split token crosses on the pipeline stream, keyed by…"

## A substream sends with its protocol proposal; a ping sample is a COST, a distance is converted

A distance goes through **`network::manager::physical_rtt_ms`**. A/B `…_SUBSTREAM_V1=1`.

→ `docs/invariants/network.md` § "A substream sends with its protocol proposal;…"

## A burst is paced by the link, not by a window it never fills (#318)

QUIC runs BBR via **`network::transport::quic_congestion`** (A/B `…_QUIC_CC=cubic`). On a losing line small messages go twice (`EarlyCopies`, A/B `…_QUIC_COPIES=0`).

→ `docs/invariants/network.md` § "A QUIC stream behind lost packets is kept…", § "A burst is paced by the link…", § "A small message on a line…"

## A speculative verify is walked where the logits are

`spec_walk_at_tail` gated at the SENDER on `features::SPEC_WALK_AT_TAIL`; one rule `sampling::sampled_accept_reject`. Flowing trees: `0x11` (`features::DRAFT_TREE_FLOW`), `0x15` (`features::RECURRENT_FLOW`).

→ `docs/invariants/network.md` § "A speculative verify is walked where the logits are"
→ `docs/invariants/scheduling.md` § "A tree that flows"

## A check travels a chain like a decode step does

`PipelineExecutor::verify_may_chain` (`features::CHAINED_VERIFY`); a failed chained run re-runs unchained. Control arm `SWARMLLM_CHAIN_VERIFY=0`.

→ `docs/invariants/network.md` § "A check travels a chain like a decode step does"

## A result names the step it answers; one that did not arrive is sent again

`LayerResult::answers_step` (`0x07`) is built from **`LayerForward::step`**; resend only to `features::RESULT_STEP`.

→ `docs/invariants/network.md` § "A result names the step it answers"

## A stream of verifies runs in its order, and its answers are found by number

`stream_seq` (`0x0C`, `features::STREAMED_VERIFY`) runs in order; trailers `0x12` (`features::STREAM_LOOKAHEAD`), `0x13` (`features::STREAM_SPARES`) gated at the SENDER; chains need `features::CHAINED_STREAM`.

→ `docs/invariants/network.md` § "A stream of verifies runs in its order, and…"

## Every reply a serving node sends goes to whoever is WAITING — failures included

**`layer_forward::reply_target`** says who is WAITING; a refusal not addressable past its hop is passed on (`HopForwards::take_onward_failure`).

→ `docs/invariants/network.md` § "A chained hop's refusal goes to the coordinator"

## Work a serving node will not run is refused OUT LOUD, and counted per peer whatever its kind

Every peer work takes a `PeerWorkSlot`; a refusal is ANSWERED (`layer_forward::refuse_forward`), never dropped.

→ `docs/invariants/network.md` § "Work a serving node will not run is refused…"

## UPnP that the router refuses is said out loud, and a stopping node hands its ports back

Use the patched `vendor/libp2p-upnp`; `UpnpWatch` explains a silent refusal; never ask for a port another computer holds.

→ `docs/invariants/network.md` § "UPnP that the router refuses is said out loud"

## Every node keeps a home relay, reachable or not (#464)

`relay::reason_to_reserve` is the one decision; a refusal backs off, the next try asks another relay (`relay_preference`). Never offline.

→ `docs/invariants/network.md` § "Every node keeps a home relay, reachable or not"

## A relayed circuit lasts while both ends hold it (#473 (c))

**`relay::server_config_for`** is the one builder of relay limits; never add a total deadline a redial undoes.

→ `docs/invariants/network.md` § "A relayed circuit lasts while both ends hold it"

## A hole punch offers our confirmed addresses, handed straight to DCUtR (#466)

Hand confirmed direct addresses to DCUtR's `on_swarm_event` (`relay::offer_for_hole_punch`); never raise them as swarm candidates.

→ `docs/invariants/network.md` § "A hole punch offers our confirmed addresses,…"

## A lost peer is looked up; peer exchange names every peer in turn (#465)

Peer-exchange answers are built ONLY by **`helpers::pex_answer`**; lost peers are looked up (`lost_peers::LostPeers`).

→ `docs/invariants/network.md` § "A lost peer is looked up, and peer exchange…"

## Offline mode reaches nothing on the internet — one gate at the transport, one for HTTP (#468, #564)

`network::transport::OfflineGate` refuses internet dials; every reqwest client comes from `http::build_client*`, behind `http::OfflineGated`. Never gate per site.

→ `docs/invariants/network.md` § "Offline mode dials nothing on the open internet", § ""Local network only" reaches no internet over HTTP either"

## "Is this connection direct?" — `network::relay::addr_is_direct_transport`

**`network::relay::addr_is_direct_transport`** is the single answer (real `/ip4`, `/ip6` or `/dns*` hop, no circuit).

→ `docs/invariants/network.md` § ""Is this connection direct?" — `network::relay::addr_is_direct_transport`"

## A relayed body is its origin's only once its origin is PROVEN

`Some(origin)` only on `relay_seal::Opened::Proven`; relay only to `target_speaks(RELAY_SIGNED)`; shares counted by **`helpers::NetGroup`**.

→ `docs/invariants/network.md` § "A relayed body's origin is signed"

## Whether a peer is on our LAN is decided only from what WE observed

Never derive `is_lan_peer` from `identify::Info`; a round trip counts only behind our own router (**`exchange_says_lan`**, #656). Guard `lan_membership_is_never_decided_from_what_a_peer_told_us`.

→ `docs/invariants/network.md` § "LAN membership is decided only from what we observed"

## Completing libp2p Identify does not make a peer one of ours

**`network::manager::identify::peer_speaks_swarmllm`** is the single answer, gated before the Kademlia insert.

→ `docs/invariants/network.md`

## One dial per PEER, not per address

Dial a peer only by **`NetworkManager::dial_peer`** (a circuit waits for its relay, #576); rank: `helpers::addresses_worth_passing_on`

→ `docs/invariants/network.md` § "One dial per PEER"

## An address another computer answered at is forgotten for the peer it named (#155)

`WrongPeerId` removes exactly that pair (`forget_address_answered_by_another`); never back off the peer.

→ `docs/invariants/network.md` § "An address another computer answered at is forgotten"

## Peer Cache: storable vs dialable

**`filter_storable`** (keep) and **`filter_dialable`** (dial) answer different questions; never swap them.

→ `docs/invariants/network.md` § "Peer Cache: storable vs dialable"

## ModelRegistry Holder Counts

**`merge_dht_providers`** is the one `shard_holders` writer that cannot remove a holder; it must never win over one that does.

→ `docs/invariants/network.md`

## A report built to be handed to a stranger is a publishing surface

**`network::redact::redact_addresses`** hides hosts in the diagnostics report; `?full=1` opts in.

→ `docs/invariants/network.md` § "A report built to be handed to a stranger is…"

## A peer's question is weighed, never granted — nothing is held or keyed by the asker's request id (#252 (b))

`PromptAdmissionAsk` gated at the SENDER on `features::PROMPT_ADMISSION`; never key or hold anything by a peer's request id.

→ `docs/invariants/memory.md` § "A split's peers are asked about room before the pass too"

## A request someone waits on is sent until answered

Resend what someone waits on: a pool join via `pool::manager::JoinResend`, answered with the same invitation.

→ `docs/invariants/network.md` § "A request someone is waiting on is sent until…"

## A metered connection holds back what this node uploads for others (#277)

Read `SharedState::metered_hold_now`; relaying: **`relay_forwarding_enabled`** (all), **`relay_for_now`** (circuits, #586).

→ `docs/invariants/network.md` § "A metered connection holds back what this…"

## A hot computer takes no new work for others (#440)

**`SharedState::peer_work_hold_now`** is a required argument of every dispatch admission; unknown is never hot. Test nodes set `SWARMLLM_HEAT_GUARD=0`.

→ `docs/invariants/network.md` § "A hot computer takes no new work for others"

## A computer that shares nothing may look at the swarm, not use it

`swarm_use::verdict` is the one rule; a forward is judged as its coordinator (`features::JUDGES_THE_COORDINATOR`).

→ `docs/invariants/network.md` § "A computer that shares nothing may look at…", § "A computer this node has not heard from is…"

## A computer two releases behind loses contact, not only use

`SharedState::cut_off_for` is the one judgment, `NetworkManager::cut_off_peer` the one actor; never a pool device or bootstrap.

→ `docs/invariants/network.md` § "A computer two releases behind loses contact, not only use"

## A peer's catch-up that lands before its Identify is held, not dropped (#415)

**`NetworkManager::dispatch_authenticated`** holds an unmapped peer's catch-ups (`is_a_catch_up`), no forward; bulk sends ≤ 32/peer (`bulk_window`, #569).

→ `docs/invariants/network.md` § "A peer's catch-up that lands before its…"

## Every part this node serves shares ONE upload limit (#335)

**`UploadPacer`** is the one timeline; BUSY to a `features::SHARD_BUSY` downloader. A/B `…_UPLOAD_SHARE=0`. Inference crossing this node holds it (`upload_pacer::uploads_yield`, #642); an answer is sized by how the last fared, only via `UploadPacer::grant` (`next_answer_bytes`).

→ `docs/invariants/network.md` § "Every part this node serves shares ONE upload limit", § "A reply crossing…"

## A part is asked of the holder with the most upload to spare for it (#517)

**`SharedState::select_best_allowed_peer`** ranks by upload to spare, then nearness; mid-part `faster_part_source` moves (#517 C); a newcomer, or a part repairing a model asked for (`a_reply_waits_for`, #670), takes the origin unless a holder was MEASURED past 50 Mbit/s (`origin_before_peers`). A/B `…_SPREAD_PART_SOURCES=0`; the rest are in the section.

→ `docs/invariants/network.md` § "A part is asked of the holder with the most…"

## Centralised Wire-Format Helpers

- `network::protocol::build_layer_forward_aad`: the AAD; gate new trailers at the SENDER.
- `network::pipeline_stream::chunk_layer_forward`: chunked sends.
- `SharedState::resolve_pending_layer_result`: only way into `pending_layer_results`.
- `dispatch::timestamp_fresh_one_sided`, `credit::ledger::check_signed_freshness`: staleness.
- `pipeline::{pack_verify_tokens_to_le_bytes, build_spec_verify_forward, build_kv_truncate_forward, register_pending_layer_result}`: forward builders.
- `storage::Database::with_write_table`: write wrapper.
- `ShardResponse::{empty, busy}`, `LayerResult::error`: refusals.
- `network/manager/connections::try_enqueue_redial`: redial dedup and cap.
- `model::auto_manage::spawn_check_and_load`: landed, reload, refresh.
- `pool::invite::{encode_invite_code, decode_invite_code, addresses_for_invite}`: `swarmpool://` v2 codec.

→ `docs/invariants/network.md` § "Centralised Wire-Format Helpers"

## The models peers name are bounded, and one in good standing is never displaced (#333)

**`SharedState::admit_a_peers_manifest`** is the one bound; room comes only from a model nobody holds.

→ `docs/invariants/network.md` § "The models peers name are bounded"

## A full holder list takes a stranger's claim only in a stale record's place (#339)

`holder_to_give_up` at `MAX_HOLDERS_PER_SHARD`; a DHT record is never the holder's word. `a_lookup_could_tell`: parts looked up (#766).

→ `docs/invariants/network.md` § "A full holder list takes a stranger's claim…"

## Gossip says what CHANGED, to everyone — and what one peer lacks, to that peer

Publish on change, gated on a digest without timestamps; **`health::monitor::capability_news`** compares whole capabilities. A/B `…_QUIET_REPEAT=fixed`.

→ `docs/invariants/network.md` § "Gossip says what CHANGED, to everyone — and…"

## A parts list longer than a receiver takes goes in pieces, each model whole

Senders cut with `pieces_if_too_long` / `ShardAnnounce::into_pieces` (**`MAX_SHARDS_PER_ANNOUNCE`**); never raise the bound.

→ `docs/invariants/network.md` § "A parts list longer than a receiver takes goes in pieces"

## A peer's parts are read from its parts lists, never its capability (#91 (2j))

Read via **`ModelRegistry::holds_part_of`**. Guard `a_peers_parts_are_read_from_its_parts_lists_never_its_capability`.

→ `docs/invariants/network.md` § "A peer's parts are read from its parts lists"

## A peer's clock may run minutes fast; gossip's gate allows 5 (#416)

**`gossip_out_of_time`** gates timed gossip; never one constant raised for all.

→ `docs/invariants/network.md` § "A peer's clock may run minutes fast"

## A reconnected peer is told our subscriptions again

Keep the vendored `libp2p-gossipsub` patch (**`Behaviour::send_our_subscriptions`**); guard `gossip_runs_on_the_vendored_copy_that_tells_a_reconnected_peer_our_subscriptions`.

→ `docs/invariants/network.md` § "A peer that reconnects beside an old…"

## A computer's country is read as two letters, in one place (#407)

**`api::admin::country_code`** reads every country; a peer's region goes through `capability_as_kept`.

→ `docs/invariants/network.md` § "A peer that reconnects beside an old…"

## A counter named for an outcome may only be counting the attempt

GossipSub's `sent_bytes` counts attempts; never assert `sum(sent_bytes) <= out_bytes`.

→ `docs/invariants/network.md` § "A counter named for an outcome may only be…"

## A manifest's tensor table is DERIVED data, and the shard count is its OUTPUT

**`derive_tensor_entries`** is a fallback; tables come from `LayerShardLayout::tensor_entries`; return `None` rather than a partial table.

→ `docs/invariants/network.md` § "A manifest's tensor table is DERIVED data,…"

## A request reaches only the nodes its scope names, on every path

**`pool::scope::request_scope`** is the single answer; `InferenceRequest::local` takes `KeepAsked` as a required argument.

→ `docs/invariants/network.md` § "A request reaches only the nodes its scope…"

## Network coordinates: publish them rough, feed them a MINIMUM

Feed the windowed MINIMUM, never a raw sample (**`SharedState::observe_network_coord`**); A/B `…_COORD_FILTER=0`.
Two OTHER computers' distance: **`SharedState::pair_min_rtt_ms`** (both ends' word, the larger; #540).

→ `docs/invariants/network.md` § "A network coordinate must be published rough,…"

## Single-source-of-truth helpers — Network protocol, peers and the model registry

- `SharedState::publicly_reachable`: internet-reachable (not `node_stats.nat_status`).
- `inference::pipeline::remote_generate::StreamReassembler`: reorders a remote reply's tokens.
- `RetainedReplies`, `SwarmMessage::ResendTokens`: fill a hole in a served reply.
- `NodeCapability.cpu`: a processor described like a card.
- `round_trip_ms`: raw COST (deadlines); price `priced_round_trip_ms`; distance `LatencyFilter::min`.
- `mem_bandwidth::remeasure_keeping_the_best`: may rise, never fall.
- `update::PeerVersionWatch`: a peer's version only brings the check forward.
- `update::SelfUpdateBlocker`: why this node cannot update itself.
- `update::InstallTarget`: the file an update replaces, restarts and asks the asset for (#538).
- `ModelRegistry::manifests_to_gossip`: to re-broadcast.
- `model::manifest::{merge_known_shard_hashes, keep_known_hashes_over_contradicting_ones}`: hashes go unknown to known.
- `types::slugify_model_name`: id from name.
- `huggingface::is_trusted_publisher`: allowlist.
- `SharedState::resolve_connected_peer_id_bytes`: sender when `network::manager::relay::is_relay_eligible` refuses.
- `ModelRegistry::describes_a_different_build`: another build under the name; shape, not hashes.
- `model::manifest::is_backup_artifact_id`: backup ids.
- `pool::types::member_is_online`: never `PoolMembership::online`.
- `pool::device_settings`: set only by the pool's owner (#565).
- `ModelManifest::context_length`: outside `manifest_hash`.
- `NodeCapability::keep_worker_ends_bounded`, `keep_part_moves_bounded` (in `capability_as_kept`): a peer's worker ends, part moves: shown, never planned by.

→ `docs/invariants/network.md` § "Single-source-of-truth helpers — Network…"
