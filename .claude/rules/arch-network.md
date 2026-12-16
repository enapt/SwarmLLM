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
---

# Network protocol, peers, shards and the model registry

Headings are the rules; read the pointed `docs/invariants/network.md` section before changing what a rule names.

## A disconnect retires a session key; it must not destroy it — and must not keep it

`SessionManager::remove_session` retires the key (openable, never sealable, `PREVIOUS_KEY_GRACE`); a failed `open` calls `request_rekey`.

→ `docs/invariants/network.md` § "A disconnect retires a session key; it must not destroy it"

## A key derived while ANSWERING an exchange waits until the peer proves it has it

A responder parks the key in `unconfirmed`; `open` promotes it. Gated on `features::SESSION_KEY_CONFIRM`.

→ `docs/invariants/network.md` § "A key derived while ANSWERING an exchange waits until the peer proves it has it"

## A downloaded shard is hashed OFF the event loop

Never hash a whole shard on the event loop (`shard_verdict_tx`). Guard `the_network_loop_never_hashes_a_shard_inline`.

→ `docs/invariants/network.md` § "A downloaded shard is hashed off the event loop"

## The network loop never waits for the disk (2026-10-20, #314)

No disk wait, header parse, or `peer_registry` guard across a write on the loop; commit via `Database::with_write_table`.

→ `docs/invariants/network.md` § "The network loop never waits for the disk"

## One writer per shard file, and finishing one shard says nothing about the others

Claim with `ModelMgmt::claim_shard_download` from the first byte; blame only a sole sender (`PartTransfer::sole_sender`).

→ `docs/invariants/network.md` § "One writer per shard file, and finishing one shard says nothing about the others"

## Destroying a shard we hold needs better evidence than a stranger's claim

**`ModelRegistry::mismatch_policy`**: quarantine our copy only against the ORIGIN hash; a gossiped disagreement is kept, never settled.

→ `docs/invariants/network.md` § "Destroying a shard we hold needs better evidence than a stranger's claim"

## A holder claim means VERIFIED, not transferred

Record a holder only after its BLAKE3 check passed (`progress_claims_the_peer_holds_it`); **`SharedState::parts_servable_here`** says what is served.

→ `docs/invariants/network.md` § "A holder claim means VERIFIED, not transferred"

## A held part is read again only when it changed (2026-11-18, #477)

`verify_shard` takes a required `Reread`; a part that changed while read judges nothing (`shard::judged_nothing`). A/B `SWARMLLM_PARTS_CHECKED=0`.

→ `docs/invariants/network.md` § "A held part is read again only when it changed"

## The activity list reports a TRANSITION; the log may report every message

Gate an `emit_activity` event on a state change, one entry per event not per item.

→ `docs/invariants/network.md` § "The activity list reports a TRANSITION; the log may report every message"

## A holder record names a BUILD, not just a shard

**`ModelRegistry::shard_holders`** filters other builds; never count from `all_shard_entries`. Guard `a_holder_count_shown_to_a_person_is_the_count_that_can_serve`.

→ `docs/invariants/network.md` § "A holder record names a BUILD, not just a shard"

## One upload per model id, on every node (2026-10-02)

**`model::canonical`** answers which file IS a model; never reorder `TRUSTED_HF_PUBLISHERS`; peer manifests pass `SharedState::judge_peer_manifest`. A peer's header must match `ModelRegistry::header_digest` (#589).

→ `docs/invariants/network.md` § "A vision encoder is fetched by its own origin, and pinned"
→ `docs/invariants/network.md` § "One upload per model id, on every node"

## ACK-Timeout Fast-Fail for rr Sends

Streaming rr sends MUST set `SendDirectMessage.delivery_request_id` for the `RR_ACK_TIMEOUT_SECS` sweep, relayed too: ACKed once the TARGET is (`relay::RelayHop`, #610). A repeated hand-off (same id, sender, digest) is left to its run (`dispatch::hand_offs_running::claim`).

→ `docs/invariants/network.md` § "ACK-Timeout Fast-Fail for rr Sends"

## A connection the swarm DENIED is forgotten by request-response (2026-10-02)

**`forget_denied_connection`** drops it; per-connection state also cleans up on `ListenFailure` / `DialFailure`.

→ `docs/invariants/network.md` § "A connection the swarm DENIED is forgotten by request-response"

## A request failure closes a connection only when it means silence (2026-10-16, #290)

**`connections::failure_counts_as_silence`** (in `note_rr_failure`): only `Timeout` and `UnsupportedProtocols` count.

→ `docs/invariants/network.md` § "A connection that just died is not a peer that stopped answering"

## A split keeps its conversation's prompt between turns (2026-10-09, #10; reply: #433 (3))

**`pipeline::split_prompt_cache`** decides, only if EVERY segment advertises `features::SPLIT_PROMPT_CACHE`; trailers `0x0D` (AAD-bound), `0x09`. A reply's end sends `KeepReply` for the cancel (`KEEPS_REPLY`, owner-checked; cut at `known_conversation`). A/B `…_SPLIT_PROMPT_CACHE=0`, `SWARMLLM_KEEP_REPLY=0`.

→ `docs/invariants/network.md` § "A split keeps its conversation's prompt between turns"

## A split reads its prompt in pieces, every machine at once (2026-10-10, #171)

`pipeline::prompt_chunks`; trailer `0x0E` (AAD-bound) gated at the SENDER on `features::PROMPT_CHUNKS`. A/B `SWARMLLM_PROMPT_CHUNKS=0`.

→ `docs/invariants/network.md` § "A split reads its prompt in pieces"

## A tensor forward is acknowledged on receipt; a result is always its own request (2026-08-21)

Ack a `LayerForward` at decode (`features::FORWARD_ACK`); `LayerResult` trailers `0x0A` (`features::SERVED_TIME`), `0x0C` (`features::HOW_SERVED`).

→ `docs/invariants/network.md` § "A tensor forward is acknowledged on receipt; a result is always its own request"

## A conversation served here is ended only by the computer that owns it (2026-11-28, #512)

A `CancelInference` acts only from the owner (`dispatch::cancel_is_the_owners`); never act on a request id alone.

→ `docs/invariants/network.md` § "A conversation served here is ended only by the computer that owns it"

## A chain hop tells its coordinator its own time, once, straight (2026-11-12, #427)

`SwarmMessage::HopTimings`: once, gated at the SENDER on `features::HOP_TIMINGS`, never relayed (`is_relay_eligible`).

→ `docs/invariants/network.md` § "A chain hop tells its coordinator its own time"

## A hand-off's prompt read is reported while it runs, and only lengthens a wait (2026-11-12, #430)

`SwarmMessage::PromptProgress` needs `features::PROMPT_PROGRESS`; a report only lengthens a wait, never prices a peer.

→ `docs/invariants/network.md` § "A hand-off's prompt read is reported while it runs"

## A hand-off's last frame says how its writer guessed (2026-11-14)

`GenerateUsage::how_guessed` is logged, never priced; never add a field that narrows `Plain`.

→ `docs/invariants/network.md` § "A hand-off's last frame says how its writer guessed"

## A block drafter's rows come back with the answer, asked for and bounded (2026-11-08, #428 stage 3)

`block_rows_wanted` (`0x14`) gated at the SENDER on `features::SENDS_BLOCK_ROWS`; `LayerResult::block_rows` (`0x0B`) bounded on read.

→ `docs/invariants/network.md` § "A block drafter's rows come back with the answer"

## A split token crosses on the pipeline stream, keyed by (request, peer) (2026-09-27)

`inference.persistent_pipeline_stream` stays OFF (#133); run the failover rigs before any default flip.

→ `docs/invariants/network.md` § "A split token crosses on the pipeline stream, keyed by (request, peer)"

## A substream sends with its protocol proposal; a ping sample is a COST, a distance is converted (2026-09-27)

A distance goes through **`network::manager::physical_rtt_ms`**. A/B `SWARMLLM_SUBSTREAM_V1=1`.

→ `docs/invariants/network.md` § "A substream sends with its protocol proposal; a ping sample is a COST, a distance is converted"

## A burst is paced by the link, not by a window it never fills (2026-10-20, #318)

QUIC runs BBR via **`network::transport::quic_congestion`** (A/B `SWARMLLM_QUIC_CC=cubic`). Keep the vendored `quinn-proto` patch; guard `quic_runs_on_the_vendored_quinn_proto_that_keeps_a_lossy_stream`.

→ `docs/invariants/network.md` § "A QUIC stream behind lost packets is kept, not closed"
→ `docs/invariants/network.md` § "A burst is paced by the link, not by a window it never fills"

## A speculative verify is walked where the logits are (2026-09-27)

`spec_walk_at_tail` gated at the SENDER on `features::SPEC_WALK_AT_TAIL`; one rule `sampling::sampled_accept_reject`. Flowing trees: `0x11` (`features::DRAFT_TREE_FLOW`), `0x15` (`features::RECURRENT_FLOW`).

→ `docs/invariants/network.md` § "A speculative verify is walked where the logits are"
→ `docs/invariants/scheduling.md` § "A tree that flows"

## A check travels a chain like a decode step does (2026-10-02)

`PipelineExecutor::verify_may_chain` (`features::CHAINED_VERIFY`); a failed chained run re-runs unchained. Control arm `SWARMLLM_CHAIN_VERIFY=0`.

→ `docs/invariants/network.md` § "A check travels a chain like a decode step does"

## A result names the step it answers; one that did not arrive is sent again (2026-09-25)

`LayerResult::answers_step` (`0x07`) is built from **`LayerForward::step`**; resend only to `features::RESULT_STEP`.

→ `docs/invariants/network.md` § "A result names the step it answers"

## A stream of verifies runs in its order, and its answers are found by number (2026-09-30)

`stream_seq` (`0x0C`, `features::STREAMED_VERIFY`) runs in order; trailers `0x12` (`features::STREAM_LOOKAHEAD`), `0x13` (`features::STREAM_SPARES`) gated at the SENDER; chains need `features::CHAINED_STREAM`.

→ `docs/invariants/network.md` § "A stream of verifies runs in its order, and each answer names its number"

## Every reply a serving node sends goes to whoever is WAITING — failures included

**`layer_forward::reply_target`** says who is WAITING; a refusal not addressable past its hop is passed on (`HopForwards::take_onward_failure`).

→ `docs/invariants/network.md` § "A chained hop's refusal goes to the coordinator"

## Work a serving node will not run is refused OUT LOUD, and counted per peer whatever its kind (2026-09-26)

Every peer work takes a `PeerWorkSlot`; a refusal is ANSWERED (`layer_forward::refuse_forward`), never dropped.

→ `docs/invariants/network.md` § "Work a serving node will not run is refused OUT LOUD, and counted per peer whatever its kind"

## UPnP that the router refuses is said out loud, and a stopping node hands its ports back (2026-10-08)

Use the patched `vendor/libp2p-upnp`; `UpnpWatch` explains a silent refusal; never ask for a port another computer holds.

→ `docs/invariants/network.md` § "UPnP that the router refuses is said out loud"

## Every node keeps a home relay, reachable or not (2026-11-16, #464)

`relay::reason_to_reserve` is the one decision; a refusal backs off, the next try asks another relay (`relay_preference`). Never offline.

→ `docs/invariants/network.md` § "Every node keeps a home relay, reachable or not"

## A relayed circuit lasts while both ends hold it (2026-11-17, #473 (c))

**`relay::server_config_for`** is the one builder of relay limits; never add a total deadline a redial undoes.

→ `docs/invariants/network.md` § "A relayed circuit lasts while both ends hold it"

## A hole punch offers our confirmed addresses, handed straight to DCUtR (2026-11-16, #466)

Hand confirmed direct addresses to DCUtR's `on_swarm_event` (`relay::offer_for_hole_punch`); never raise them as swarm candidates.

→ `docs/invariants/network.md` § "A hole punch offers our confirmed addresses, handed straight to DCUtR"

## A lost peer is looked up; peer exchange names every peer in turn (2026-11-16, #465)

Peer-exchange answers are built ONLY by **`helpers::pex_answer`**; lost peers are looked up (`lost_peers::LostPeers`).

→ `docs/invariants/network.md` § "A lost peer is looked up, and peer exchange names every peer in turn"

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

Never derive `is_lan_peer` from `identify::Info`. Guard `lan_membership_is_never_decided_from_what_a_peer_told_us`.

→ `docs/invariants/network.md` § "LAN membership is decided only from what we observed"

## Completing libp2p Identify does not make a peer one of ours

**`network::manager::identify::peer_speaks_swarmllm`** is the single answer, gated before the Kademlia insert.

→ `docs/invariants/network.md`

## One dial per PEER, not per address

Dial a peer only by **`NetworkManager::dial_peer`** (a circuit waits for its relay, #576); rank: `helpers::addresses_worth_passing_on`

→ `docs/invariants/network.md` § "One dial per PEER"

## An address another computer answered at is forgotten for the peer it named (2026-11-02, #155)

`WrongPeerId` removes exactly that pair (`forget_address_answered_by_another`); never back off the peer.

→ `docs/invariants/network.md` § "An address another computer answered at is forgotten"

## Peer Cache: storable vs dialable

**`filter_storable`** (keep) and **`filter_dialable`** (dial) answer different questions; never swap them.

→ `docs/invariants/network.md` § "Peer Cache: storable vs dialable"

## ModelRegistry Holder Counts

**`merge_dht_providers`** is the one `shard_holders` writer that cannot remove a holder; it must never win over one that does.

→ `docs/invariants/network.md`

## A report built to be handed to a stranger is a publishing surface (2026-09-01)

**`network::redact::redact_addresses`** hides hosts in the diagnostics report; `?full=1` opts in.

→ `docs/invariants/network.md` § "A report built to be handed to a stranger is a publishing surface"

## A peer's question is weighed, never granted — nothing is held or keyed by the asker's request id (2026-10-18, #252 (b))

`PromptAdmissionAsk` gated at the SENDER on `features::PROMPT_ADMISSION`; never key or hold anything by a peer's request id.

→ `docs/invariants/memory.md` § "A split's peers are asked about room before the pass too"

## A request someone waits on is sent until answered (2026-10-15)

Resend what someone waits on: a pool join via `pool::manager::JoinResend`, answered with the same invitation.

→ `docs/invariants/network.md` § "A request someone is waiting on is sent until it is answered"

## A metered connection holds back what this node uploads for others (2026-10-15, #277)

Read `SharedState::metered_hold_now`; relaying: **`relay_forwarding_enabled`** (all), **`relay_for_now`** (circuits, #586).

→ `docs/invariants/network.md` § "A metered connection holds back what this node uploads for others"

## A hot computer takes no new work for others (2026-11-11, #440)

**`SharedState::peer_work_hold_now`** is a required argument of every dispatch admission; unknown is never hot. Test nodes set `SWARMLLM_HEAT_GUARD=0`.

→ `docs/invariants/network.md` § "A hot computer takes no new work for others"

## A computer that shares nothing may look at the swarm, not use it (2026-11-04)

`swarm_use::verdict` is the one rule; a forward is judged as its coordinator (`features::JUDGES_THE_COORDINATOR`).

→ `docs/invariants/network.md` § "A computer that shares nothing may look at the swarm, not use it", § "A computer this node has not heard from is not judged allowed"

## A computer two releases behind loses contact, not only use (2026-11-04)

`SharedState::cut_off_for` is the one judgment, `NetworkManager::cut_off_peer` the one actor; never a pool device or bootstrap.

→ `docs/invariants/network.md` § "A computer two releases behind loses contact, not only use"

## A peer's catch-up that lands before its Identify is held, not dropped (2026-11-06, #415)

**`NetworkManager::dispatch_authenticated`** holds an unmapped peer's catch-ups (`is_a_catch_up`), no forward; bulk sends ≤ 32/peer (`bulk_window`, #569).

→ `docs/invariants/network.md` § "A peer's catch-up that lands before its Identify is held, not dropped"

## Every part this node serves shares ONE upload limit (2026-10-24, #335)

**`UploadPacer`** is the one timeline; BUSY to a `features::SHARD_BUSY` downloader. A/B `SWARMLLM_UPLOAD_SHARE=0`.

→ `docs/invariants/network.md` § "Every part this node serves shares ONE upload limit"

## A part is asked of the holder with the most upload to spare for it (2026-11-29, #517)

**`SharedState::select_best_allowed_peer`** ranks by upload to spare (`part_upload_mbps` ≤ `part_source_share_kbps`, shared among what each sends us), then nearness; mid-part `faster_part_source` moves (#517 C); a newcomer takes the origin below 50 Mbit/s (`origin_before_peers`). A/B `SWARMLLM_SPREAD_PART_SOURCES=0`, `…_NEWCOMER_ORIGIN_FIRST=0`, `…_PART_RATE_SWITCH=0`.

→ `docs/invariants/network.md` § "A part is asked of the holder with the most upload to spare for it"

## Centralised Wire-Format Helpers

- `network::protocol::build_layer_forward_aad`: the AAD; gate new trailers at the SENDER.
- `network::pipeline_stream::chunk_layer_forward`: chunked sends.
- `SharedState::resolve_pending_layer_result`: only way into `pending_layer_results`.
- `daemon::dispatch::timestamp_fresh_one_sided`, `credit::ledger::check_signed_freshness`: staleness.
- `pipeline::pack_verify_tokens_to_le_bytes`, `pipeline::build_spec_verify_forward`, `pipeline::build_kv_truncate_forward`, `pipeline::register_pending_layer_result`: forward builders.
- `storage::Database::with_write_table`: write wrapper.
- `swarmllm_types::ShardResponse::empty()`, `ShardResponse::busy(retry_after_ms)`, `swarmllm_types::LayerResult::error(request_id, reason)`: refusals.
- `network/manager/connections::try_enqueue_redial`: redial dedup and cap.
- `model::auto_manage::spawn_check_and_load`: landed, reload, refresh.
- `pool::invite::{encode_invite_code, decode_invite_code, addresses_for_invite}`: `swarmpool://` v2 codec.

→ `docs/invariants/network.md` § "Centralised Wire-Format Helpers"

## The models peers name are bounded, and one in good standing is never displaced (2026-10-24, #333)

**`SharedState::admit_a_peers_manifest`** is the one bound; room comes only from a model nobody holds.

→ `docs/invariants/network.md` § "The models peers name are bounded"

## A full holder list takes a stranger's claim only in a stale record's place (2026-10-25, #339)

`holder_to_give_up` at `MAX_HOLDERS_PER_SHARD`; a DHT record is never the holder's word. A/B `SWARMLLM_HOLDERS_ON_THEIR_WORD=0`.

→ `docs/invariants/network.md` § "A full holder list takes a stranger's claim only in a stale record's place"

## Gossip says what CHANGED, to everyone — and what one peer lacks, to that peer

Publish on change, gated on a digest without timestamps; **`health::monitor::capability_news`** compares whole capabilities. A/B `SWARMLLM_QUIET_REPEAT=fixed`.

→ `docs/invariants/network.md` § "Gossip says what CHANGED, to everyone — and what one peer lacks, to that peer"

## A parts list longer than a receiver takes goes in pieces, each model whole (2026-11-02)

Senders cut with `pieces_if_too_long` / `ShardAnnounce::into_pieces` (**`MAX_SHARDS_PER_ANNOUNCE`**); never raise the bound.

→ `docs/invariants/network.md` § "A parts list longer than a receiver takes goes in pieces"

## A peer's parts are read from its parts lists, never its capability (2026-11-18, #91 (2j))

Read via **`ModelRegistry::holds_part_of`**. Guard `a_peers_parts_are_read_from_its_parts_lists_never_its_capability`.

→ `docs/invariants/network.md` § "A peer's parts are read from its parts lists"

## A peer's clock may run minutes fast; gossip's gate allows 5 (2026-11-06, #416)

**`gossip_out_of_time`** gates timed gossip; never one constant raised for all.

→ `docs/invariants/network.md` § "A peer's clock may run minutes fast"

## A reconnected peer is told our subscriptions again (2026-11-05)

Keep the vendored `libp2p-gossipsub` patch (**`Behaviour::send_our_subscriptions`**); guard `gossip_runs_on_the_vendored_copy_that_tells_a_reconnected_peer_our_subscriptions`.

→ `docs/invariants/network.md` § "A peer that reconnects beside an old connection is told our subscriptions again"

## A computer's country is read as two letters, in one place (2026-11-05, #407)

**`api::admin::country_code`** reads every country; a peer's region goes through `capability_as_kept`.

→ `docs/invariants/network.md` § "A peer that reconnects beside an old connection is told our subscriptions again"

## A counter named for an outcome may only be counting the attempt

GossipSub's `sent_bytes` counts attempts; never assert `sum(sent_bytes) <= out_bytes`.

→ `docs/invariants/network.md` § "A counter named for an outcome may only be counting the attempt"

## A manifest's tensor table is DERIVED data, and the shard count is its OUTPUT

**`derive_tensor_entries`** is a fallback; tables come from `LayerShardLayout::tensor_entries`; return `None` rather than a partial table.

→ `docs/invariants/network.md` § "A manifest's tensor table is DERIVED data, and the shard count is its OUTPUT"

## A request reaches only the nodes its scope names, on every path (2026-10-12)

**`pool::scope::request_scope`** is the single answer; `InferenceRequest::local` takes `KeepAsked` as a required argument.

→ `docs/invariants/network.md` § "A request reaches only the nodes its scope names, on every path"

## Network coordinates: publish them rough, feed them a MINIMUM

Feed the windowed MINIMUM, never a raw sample (**`SharedState::observe_network_coord`**); A/B `SWARMLLM_COORD_FILTER=0`.
Two OTHER computers' distance: **`SharedState::pair_min_rtt_ms`** (both ends' word, the larger; #540).

→ `docs/invariants/network.md` § "A network coordinate must be published rough, and fed a MINIMUM"

## Single-source-of-truth helpers — Network protocol, peers and the model registry

- `SharedState::publicly_reachable`: internet-reachable (not `node_stats.nat_status`).
- `inference::pipeline::remote_generate::StreamReassembler`: reorders a remote reply's tokens.
- `RetainedReplies`, `SwarmMessage::ResendTokens`: fill a hole in a served reply.
- `NodeCapability.cpu`: a processor described like a card.
- `PeerInfo::ack_srtt_ms`, `PeerInfo::round_trip_ms`: routing COST; distance is `LatencyFilter::min`.
- `mem_bandwidth::remeasure_keeping_the_best`: may rise, never fall.
- `update::PeerVersionWatch`: a peer's version only brings the check forward.
- `update::SelfUpdateBlocker`: why this node cannot update itself.
- `update::InstallTarget`: the file an update replaces, restarts and asks the asset for (#538).
- `ModelRegistry::manifests_to_gossip`: manifests to re-broadcast.
- `model::manifest::merge_known_shard_hashes`, `model::manifest::keep_known_hashes_over_contradicting_ones`: hashes go unknown to known.
- `types::slugify_model_name`: model id from display name.
- `model::huggingface::is_trusted_publisher`: curator allowlist.
- `SharedState::resolve_connected_peer_id_bytes`: sender when `network::manager::relay::is_relay_eligible` refuses.
- `ModelRegistry::describes_a_different_build`: another build under the name; shape, not hashes.
- `model::manifest::is_backup_artifact_id`: copied-folder backup ids.
- `pool::types::member_is_online`: pool liveness, never `PoolMembership::online`.
- `pool::device_settings`: a device's settings, set only by its pool's owner (#565).
- `ModelManifest::context_length`: declared context, outside `manifest_hash`.
- `NodeCapability::keep_worker_ends_bounded` (in `capability_as_kept`): a peer's worker ends, shown, never planned by (#551).

→ `docs/invariants/network.md` § "Single-source-of-truth helpers — Network protocol, peers and the model registry"
