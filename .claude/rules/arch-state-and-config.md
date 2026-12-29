---
paths:
  - "src/daemon/state/**"
  - "src/config/**"
  - "src/credit/**"
  - "src/storage/**"
  - "src/health/**"
  - "src/lib.rs"
  - "src/types.rs"
  - "src/daemon/mod.rs"
  - "src/daemon/startup.rs"
  - "src/daemon/supervisor.rs"
  - "src/daemon/stop_signals.rs"
  - "src/daemon/background.rs"
  - "src/daemon/helpers.rs"
  - "src/daemon/manifest.rs"
  - "src/main.rs"
  - "src/update.rs"
  - "src/update_restart.rs"
  - "src/bin/launcher.rs"
  - "src/update_signature.rs"
  - "src/inference/owner_replies.rs"
  - "src/logging.rs"
  - "src/test_log.rs"
---


# SharedState, live config and credits

Invariants this codebase has paid to learn. Each heading is the rule; the text
under it is what to do. The evidence lives in `docs/invariants/`. This file loads
only when you touch the code it governs; read the linked section before
changing code a rule names.

## SharedState Sub-Structs

The 4 sub-structs and the `cfg()` / `classify` accessors are in `architecture.md`
(always loaded). One line per field: what it is, who writes it, how it is read.
The full per-field notes are in the evidence file's "SharedState fields" section.

Sub-struct placement (use `state.events.*` / `credits.*` / `models.*` / `metrics.*`, never the bare root name): `activity_tx`, `dashboard_tx`, `credit_balance`, `pool_state`, `acquisition_progress`, `node_stats`, `providers_config`.

- `state.pictures` — `Pictures` (#730): image readers in memory and the rows of pictures read; a picture is read here ONLY through `SharedState::read_a_picture` (one load), its rows kept by the ASKING side alone (`keep_rows`: another computer's picture is never kept); `let_go_of_the_idle` each health tick. → `docs/invariants/network.md` § "A picture is read once"

Models (`state.models.*`):
- `wishlist` / `hf_trending_cache` / `quant_recommendations` — ArcSwap snapshots; refresh via `auto_manage::refresh_wishlist(state)` / `quant::refresh_quant_recommendations(state)`; `hf_trending_cache` is written by `HfWatcher` only.
- `foreign_wishlist` — peers' wishlist scores, capped (`MAX_FOREIGN_WISHLIST_ENTRIES`), 2h fresh; written only by `apply_wishlist_announcement`.
- `part_moves` — parts this node's OWN rules took and gave back (`auto_manage::part_moves`, #682); written by `note` and `landed` (how fast a part came), asked by `gave_back_lately`; never an owner's action. → `docs/invariants/memory.md`
- `planned_runs` — the run of each model this node's own placement gave it; written only by `AutoShardManager::card_ranges`, read only by `published_planned_runs` for the capability. Told, never planned by (#773).
- `shard_download_claims` — shards being written now; take `claim_shard_download`, read `is_shard_in_progress`, never `acquisition_progress`. → `docs/invariants/network.md`
- `parts_promised` (#567) — an owner's download's parts by size, from the job's start; written only by `promise_parts` (its `PartsPromise` guard takes them back), read only by `auto_manage::bytes_still_to_come`, which `StorageReading::now` charges (downloads in flight are held, not free; what a person reads is `on_disk()`; A/B `SWARMLLM_BYTES_TO_COME=0`). → `docs/invariants/memory.md` § the storage budget
- `guesser_room` (#772) — split-end guessers this computer is to fetch and has no disk room for, with their bytes; written only by `huggingface::block_drafter`'s pass, read by `bytes_still_to_come` and by prune (`room_guessers_lack`). → `docs/invariants/inference.md` § "A block drafter where a split ends"
- `room_lost` (#666) — the disk's room for models at each give-back it forced, over a day; written only by `note_room_lost` (prune), read only by `StorageReading::now`. → `docs/invariants/memory.md` § "Room the disk lost is not filled again the same day"
- `shard_download_backoff` — per-shard download cooldown; `record_shard_download_failure` / `shard_in_backoff` / `clear_shard_download_backoff`.
- `stated_room` (#550) — the room each computer stated for models (a capability's `ram_model_budget_mb` + what its idle workers give back), by half-hour runs; written only by `SharedState::note_stated_room` (the dispatcher's capability installs, the monitor's own round); read by the monitor for this node's published `ram_room_stood_mb`, and by coverage's `carry_layers` only for a peer publishing none. → `docs/invariants/memory.md` § carrying (#231)
- `part_rate_from` (#517 C) — what each holder was measured delivering parts here; written only by `note_part_rate_from` (`PartTransfer::rate_reading`, #774), read only via `part_rate_kbps_from` by the holder ranking. → `docs/invariants/network.md` § "A part is asked of the holder with the most upload to spare for it"
- `manifest_heard` — manifest versions gossiped swarm-wide; written only by `note_manifest_heard`, read by `manifest_heard_within`; persisted via `persist_manifests_heard` / `load_manifests_heard`. → `docs/invariants/network.md` § "The repetition, not the size", § "Announce, then pull"
- `manifest_sync` — `ManifestSync` (#91): versions seen/taken, pulls in flight, answer budgets, per-peer newest connection; each writer is named on its method (`note_seen`, `note_taken`, `note_new_connection`, `forget_connection`); `want_catch_up` rung only by `note_capability_heard`. → `docs/invariants/network.md` § "Announce, then pull"
- `peer_models` — models adopted from peers; written only by `admit_a_peers_manifest`. → `docs/invariants/network.md` § "The models peers name are bounded"
- `origin_trust_notify` — notified only by `write_hf_source`, awaited only by `HfWatcher::run`.
- `hf_sources` / `origin_claims` / `canonical_builds` / `origin_refusals` / `canonical_holding` — one upload per model id (#151); `hf_sources` written ONLY by `write_hf_source`; downloads ask `canonical_allows_acquisition`; `canonical_holding` + `ModelRegistry::withheld_models` written only by `note_canonical_holding`; guards `a_models_source_is_written_only_through_the_canonical_choice`, `a_models_header_is_fetched_only_from_the_upload_its_parts_are`. → `docs/invariants/network.md` § "One upload per model id"
- `ModelRegistry::bytes_disputed` — kept-but-disagreeing shards (not `shards_needing_repair`); write `note_shard_disputed` / `note_shard_verified` / `clear_shard_dispute`, read `disputed_shards_now` / `shard_is_disputed`; guards `every_path_that_keeps_disagreeing_bytes_records_the_dispute`, `a_passing_check_of_held_bytes_is_judged_against_the_hash_named_now`. → `docs/invariants/network.md` § "One upload per model id"
- `owner_replies` — owner's earlier reply ids, memory only; reached only via `OwnerReplies::for_the_owner(request)`. → `docs/invariants/scheduling.md` § "A tree that flows"
- `auto_model` — written/read only by `api::openai::resolver::auto_model_for`; never make `auto` read `loaded_model_info`.
- `local_models_registered` — watch flag, startup registration done; mark `note_local_models_pending`, wait only via `local_models_registered_within`. → `docs/invariants/scheduling.md` § "A request after a start waits for the models held here"
- `requests_served_for_peers` — the only input to gossiped demand; written only by `note_request_served_for_a_peer`. → `docs/invariants/network.md` § "Gossip volume"
- `hf_popular` — read only through `SharedState::popular_outside_the_swarm`; written by `HfWatcher`. → `docs/invariants/memory.md` § "What people run is read from outside the swarm"
- `model_use` / `served_for_peers_at` — per-model use record; written by `AutoShardManager::watch_model_use` and `note_gave_back_unused`, read via `unused_verdict`. → `docs/invariants/memory.md` § "A model nobody runs is given back"
- `parts_kept_by` — last prune pass's report (`PartsKeptReport`); written only by `evaluate_and_prune`.
- `metered` — `MeteredWatch`; written only by `metered_hold`, read via `metered_hold_now`.
- `header_fetches` / `header_fetch_retry_after` (#580) — taken and written only by `SharedState::model_header_here`, the one fetch of a missing header (cooldown after a FAILED fetch only). `pending_header_fetches` (#589) — inserted only by `ask_header_piece`, resolved only by the network manager's `model_header_answered`; `header_asks` set once at start (`daemon::run`). → `docs/invariants/api-surfaces.md` § "A prompt is rendered from the model's own header"
- `side_file_fetches` (#672, #673) — taken and written only by `SharedState::side_files_asked_for` (a part on its way or landing asks and never waits; a request that loads the model waits, `side_files_for_a_load`) and `side_files_before_a_download`. → `docs/invariants/inference.md` § "A side file is kept only for the parts read with it"
- `removed_by_user` — only via helpers in `daemon/state/removed_shards.rs` (`mark_shard_removed_by_user`, `shard_removed_by_user`, `clear_shard_removed_by_user`, `clear_removed_by_user_for_model`); never write the map or tree directly.
- `model_trust`'s `pinned_by_user` — set only by `owner_fetches`, cleared only by `let_use_decide`. → `docs/invariants/memory.md` § "Stop keeping it for me"
- `shards_needing_repair`, `shards_pending_verification`, `ModelRegistry::origin_verified`, `AckRttEstimator`, `can_fetch_shard_from_origin`, `observed_inbound_connection`, `model_is_in_use` (the answer to "may I delete this model's files?"), and a KV-budget refusal releasing what the request took — see the evidence file.
- `drafters_wanted` — written only by `engine_drafter::note_split_wanting_a_drafter`; `siblings_wanted` (a whole processor model's sibling, #541) only by `engine_drafter::beside_a_whole_model`. → `docs/invariants/memory.md` § "A split with no drafter fetches one"
- `own_shard_announce` — written only by `shard_announce_round`; never build a second parts list. → `docs/invariants/network.md` § "Gossip says what CHANGED"
- `kept_on_this_computer` — write only `keep_on_this_computer`; routing asks `pool::scope::request_scope`; "may it run here" is `parts_missing_here`.
- `heal_verdicts` / `heal_pass_times` — written only by `canonical::note_verdict` / `canonical::pass`.
- `demand_heard` — written via `note_region_demand_heard` only.

Root and other sub-structs:
- `state.connected_networks` / `peers_own_versions` — written only by the network manager (`note_peers_own_version`, `forget_peers_own_version`), read by `holder_standing` / `cut_off_verdict`; never fed gossiped capability. → `docs/invariants/network.md` § "A full holder list", § "A computer two releases behind loses contact, not only use"
- `state.local_memory_refusals`, `peer_prompt_refusals`, `planned_past_offered_memory`, `request_peers` — per-request maps; write only their `note_*` methods; released by `release_request_state`.
- `state.pending_prompt_admissions` — keyed by `ask_id` + peer; inserted only by `ask_peers`, resolved by dispatch's authenticated arm. `prompt_ask_budget` / `next_hop_dial_budget` — `AskBudget`, spent only through `try_spend` / `try_spend_within`. `route_warmups` (#516) — spent only by `warm_the_route_ahead` (`RouteWarmups::try_start`).
- `state.requester_guesses` (#318) — opened only by `handle_delegated_split`, offered to only by the authenticated `RequesterGuesses` arm; never looked up by the requester's id.
- `state.request_owners` (#512) — written by `note_forward`, read only by the `CancelInference`/`KeepReply` arm (a keep only from `CancelFrom::Owner`, #433 (4)) and the hand-off's admission. → `docs/invariants/network.md` § "A conversation served here is ended only by the computer that owns it"
- `state.encrypted_pipeline_models` — never read directly; use `encrypted_pipeline_for`, write `set_prompt_privacy_choice`; guard `prompt_privacy_is_never_re_derived_from_the_per_model_map`.
- `state.region_demand` / `local_region_demand` — only the LOCAL map is gossiped (`the_demand_we_gossip_is_the_demand_we_measured`); a peer's demand enters via `note_region_demand_heard`. → `docs/invariants/network.md` § "Gossip volume", § "Gossip says what CHANGED"
- `state.standalone_tokenizers` (read `standalone_tokenizer(&model_id)`), `pending_activation_chunks` (`try_assemble_chunked_forward`, `sweep_stale_chunk_assemblies`), `listen_multiaddrs` (written only by `refresh_listen_multiaddrs()`), `relay_proven_features` (`record_relay_proven_features`; a relay send gate consults `relay_feature_proven(peer, bit)` before gossiped features).
- `state.credits.foreign_pool_catalog` — written by the `PoolModelAvailability` handler, read via `pool::scope::cross_pool_extras`.
- `state.credits.pool_device_left_at` — written only by `pool::types::note_connection_lost` (in `forget_connected_node`, pool devices only), cleared only by `note_connection_back` (Identify); read only by `member_is_online`. → `docs/invariants/network.md` § "A pool member's liveness is derived, never stored"
- `config.api.dashboard_trust_lan` — read via `cfg()`, by `classify` (`architecture.md`); same-origin checks use `ws_origin_allowed`.

Metrics (`state.metrics.*`) and events (`state.events.*`):
- `peer_outliers` — fed only by `record_peer_delivery`, reset by `note_peer_completed_request`. → `docs/invariants/scheduling.md` § "A peer that fails a model on every request"
- `served_lengths` (#598) — written only by `note_peer_refused_past`, read only inside `peer_served_context` (the lesser of advertised and refused, 10 min). → `docs/invariants/scheduling.md` § "A prompt longer than ONE peer serves"
- `hop_reports_awaited` (#427) — written by `expect_hop_reports`, taken by `note_hop_report`. → `docs/invariants/scheduling.md` § "A chain hop's own report prices it"
- `fresh_slice_asks` (#574) — written only by `asking_fresh` (`PipelineExecutor::execute`, its guard takes them back), read only by `fresh_slice_asked` (the sender gate) and `fresh_slice_unanswered` (`LoadAllowance::for_peer`); its views-when-asked by `note_fresh_slice_answer` (`wait_for_result`), read via `fresh_slice_declined_lately`. → `docs/invariants/memory.md` § "A slice asked for on its own"
- `narrowed_checks` (#652) — written only by `narrowing_checks` (`PipelineExecutor::execute`, its guard takes the mark back), read only by `checks_narrowed` (the sender gate's `HiddenRows::of_a_forward`). → `docs/invariants/network.md` § "A prompt pass's rows cross rotated"
- `peer_worker_uses` (#484) — written by `using_peer_workers` (`PipelineExecutor::execute`) and `note_capability_installed` (dispatch), read only via `own_use_of_peer_worker`. → `docs/invariants/scheduling.md` § "A peer advertises the memory it will HONOUR"
- `peer_links` (#586) — each peer's live connections (direct / relayed via, who dialled, the dial's site); written only by the network manager's connection handlers, read by `/api/admin/peers` and the report; display only, but for `reached_without_a_relay` (#741: a wrong answer costs a retry). Root `relay_reservations_here` / `relay_reservations_own_network` — written only by `publish_relay_reservations`. → `docs/invariants/network.md` § "A computer behind NAT relays for its own network"
- `upnp_verdict` — written only by `publish_upnp_verdict`, read by `reachability_json`; reachability is `publicly_reachable`. → `docs/invariants/network.md` § "UPnP that the router refuses is said out loud"
- `declined_leads` (#372) — `note_head_declined_to_lead` / `note_head_led`, read by `peer_may_lead`. → `docs/invariants/scheduling.md` § "A split none of which is ours is LED by its head"
- `declined_guesses` (#539) — `note_head_took_no_guesses` / `note_head_took_guesses`, read by `head_takes_requester_guesses`. → `docs/invariants/scheduling.md` § "A requester guesses for the split its head leads"
- `host_heat` (#440) — written by `refresh_host_heat`, read via `host_heat_hold_now` / `peer_work_hold_now`.
- `prompt_progress_to` (#430) — started by the remote-generate handlers, read via `frame_due`. `update_drain` (#444) — a count of draining updates; started only by `update_restart::drain`.
- `segment_latency` — `record_segment_latency` / `peer_performance_rows`; no hedging of a stateful step (#94). `peer_speed` — price only through `peer_model_speed`. → `docs/invariants/scheduling.md` § "A layer is priced as the model it belongs to"
- `prompt_copy_promised_at` — `note_prompt_copy_promised`, taken by `record_peer_segment_latency`. → `docs/invariants/scheduling.md` § "A node is ranked on warm work only"
- `split_rounds` (#3 (d)) — written only by `PipelineExecutor::execute`, read by `gather_candidates`; persisted with `reply_lengths` (`persist_measured_here`). → `docs/invariants/scheduling.md` § "A split is priced for the rounds it takes"
- `flow_balances` (#504) — written only by `pipeline::dsd_flow`, read by `gather_candidates`. → `docs/invariants/scheduling.md` § "A flowing split is cut where its flows balanced"
- `exchange_samples` (#616) — written only by `note_exchange_round_trip` (PEX answer, health pong), read only by `priced_round_trip_ms`; it and `network_coord_samples` lose a gone peer's record only in `forget_round_trips_of_departed_peers` (each health tick), and a computer of this network its distance at its last close (`forget_the_home_distance`, #775). → `docs/invariants/scheduling.md` § "A peer no forward has timed is priced by the least of its last four exchanges"
- `swarm_capacity` — refresh via `refresh_swarm_capacity(state)`. `prefetch_orchestrator` — `PrefetchHandle`. `lifetime_served` — read `served_lifetime`, written `persist_served_lifetime`; not a balance.
- `peer_exchange` — written by `note_request_served_for_a_peer` and `note_peer_completed_request`; display only, nothing serves or refuses by it. → `docs/invariants/state-and-config.md` § "A computer's give and take is counted first-hand"
- `work_for_others` (#748) — what the owner sees of work done for peers. Written by `peer_work_begins` and by `record_peer_serve`, whose `PeerServe` REQUIRES the job: a new serving path cannot be counted and stay invisible. Read through `SharedState::work_for_others`; display only; never a prompt, a reply or an address. → `docs/invariants/state-and-config.md` § "Work done for others is shown to the owner"
- `run_record` (#815) — how this run ends and how the last one did; written only by `begin_run`, `note_run_lives`, `note_run_ends` (before the drain, and before an exec), `note_run_goes_on`; read via `last_run`. Display only. System stops: `daemon::stop_signals`. → `docs/invariants/state-and-config.md` § "A run says how it ended"
- `plain_readers_until` (#806) — until when one that reads no packed message may be about (from the start on); written only by `note_what_it_reads`, read only by `all_peers_read_packed`.
- Traffic meters: `bandwidth` (`totals()` answers `None`, never `0`; `refresh()` only from the health tick); `gossip` (`GossipMeter`; `libp2p-gossipsub` is a direct dep for `metrics`; guard `the_gossip_counters_come_from_the_same_crate_libp2p_uses`); `gossip_by_kind`, `direct_by_kind` (written only by `SwarmCodec`), `by_protocol` (guard `every_transport_the_node_builds_is_metered_by_protocol`), `kad_inbound`; `inference` is counted in the CODEC only. `sent` counts attempts, so never assert `sum(parts) <= whole` (#674).
- `last_dispatch_at_ms` + `last_dispatch_kind` — written by `note_dispatch` before the `match`; guards `the_dispatcher_liveness_marker_is_written_before_the_match_and_watched_elsewhere`, `both_inference_outages_withdraw_through_one_predicate`.

→ `docs/invariants/state-and-config.md`

## A settle that cannot be written down has not happened

`credit::escrow`'s `release_escrow`, `refund_escrow` and `cleanup_expired` MUST leave the entry `Pending` and the balance untouched, and return `Err`, when the status write fails. Direction is fixed: **lost-or-refunded, never double-paid.** Test a persist failure with `Database::set_write_failure(Some(tree))`, scoped to a TREE.

→ `docs/invariants/state-and-config.md` § "A settle that cannot be written down has not happened"

## A platform predicate answers "what kernel is this", not "where am I running"

**`config::network::wsl_network_adaptation(is_wsl2, in_container, mirrored)` is the one decision** about WSL2 network overrides (`None` / `Mirrored` / `NatSafeDefaults`). `is_wsl2()` is true inside a Docker container on Windows (#640): keep `running_in_container()` strict.

→ `docs/invariants/state-and-config.md` § "A platform predicate answers "what kernel is this", not "where am I running""

## Starting with the computer is an entry in the owner's system, made on their word (#797)

**`config::start_at_login`** alone writes it, asked by `update_config` from THIS computer (never `save_and_apply_config_update`, a pool owner's way in). It starts and ends nothing, and never remakes one that is gone.

→ `docs/invariants/state-and-config.md` § the same

## Config defaults must stay live

The daemon must write **only values that differ from the compiled default**.
`config::to_minimal_toml` is the one serializer for the config file; do not call
`toml::to_string_pretty(&config)` directly.

→ `docs/invariants/state-and-config.md`

## A partial config update builds on the FILE, not on what the daemon remembers

`api::admin::base_for_partial_update` is the base for `PUT /api/admin/config`: the parsed `config.toml` when it parses, the live config otherwise; never `cfg()`, never a refusal. **`SharedState::make_config_live` is the live config's one production writer** (dashboard save, `reload_config`, SIGHUP), each with the file it wrote or re-read (`config::read_config_file`); test `a_reload_makes_every_setting_in_the_file_live`. What a subsystem keeps OUTSIDE `cfg()` is set from the live config just stored, in `apply_what_subsystems_hold` (test `a_config_made_live_sets_what_subsystems_keep_outside_it`), never in one handler. Everything the start set above the file — `config::StartOverrides` (every flag and `SWARMLLM_*` override), `--no-update-check`, `--anchor` — and the bootstrap settle (`Config::settle_bootstrap_peers`) are re-applied inside `apply_live_config`, in the start's order; `changed` compares the file with the file (`Config::file_said`), never the derived config (test `a_reload_keeps_what_the_start_set_above_the_file`).

→ `docs/invariants/state-and-config.md` § "A partial config update builds on the FILE, not on what the daemon remembers"

## config.toml has ONE reader, and a setting's meaningful 0 is never floored (2026-10-08)

**`config::parse_config_file`** is the only parse of the document (loader, dashboard save, reload, settings read) because it applies `migrate_superseded_defaults`; guard `the_config_file_is_read_through_one_parser`. **`api::admin::apply_numeric_limits`** keeps a 0 that means automatic / at once and enforces only ceilings (#242).

→ `docs/invariants/state-and-config.md` § "config.toml has ONE reader, and a setting's meaningful 0 is never floored"

## A node asked to stop does not restart into its update (2026-10-14, #271)

**`update_restart::restart_into(state, exe, &drained)`** is the only way to restart into an update (`exec_into` is private) and refuses once `SharedState::shutdown` has been asked; `install_and_restart` also asks before installing and after the drain. Guards `a_node_asked_to_stop_is_not_restarted_into_its_update`, `a_node_asked_to_stop_does_not_install_and_restart_into_its_update`. A restart that fails leaves the process whole: `become_the`, never `CommandExt::exec` (#807, `clippy.toml`). It closes every connection first (`state.events.close_before_restart`, `CloseBeforeRestart`, asked only by `restart_into`, answered only by the network manager's `close_every_connection`). The drain counts work IN FLIGHT (`active_inference_load`, `models_with_inflight_requests`), never `serving_models`. It stops ADMISSION first: `peer_work_hold_now` answers `PeerWorkHold::Updating` until the `Drained` drops; `restart_into` requires it. Tests `a_restart_closes_every_connection_before_it_execs`, `a_stop_asked_while_connections_close_is_not_a_restart`, `a_model_served_earlier_does_not_hold_an_update`, `a_peers_reply_between_two_forwards_holds_an_update`, `an_update_takes_no_new_work_from_other_computers_while_it_drains`.

→ `docs/invariants/state-and-config.md` § "A node asked to stop does not restart into its update"

## Single-source-of-truth helpers — SharedState, live config and credits

Each names the ONE place a decision is made; a second implementation is this codebase's most-repeated defect (`architecture.md` § "One invariant, N paths").

- `SharedState::release_request_state` (per-request maps), `SharedState::cfg()` (live config), `SharedState::record_peer_serve`, `config::InferenceConfig::claims_shard` (never read `shard_range` directly).
- `SharedState::local_executor_serves(&request)` — guard `the_singleton_executor_is_handed_a_request_only_through_one_predicate`; `SharedState::local_fast_path_for` (takes `swarm_route`, the request's `KeepAsked` and its `pipeline::FastPathNeeds` as REQUIRED arguments).
- Credits are DORMANT — nothing may publish or act on a balance.

→ `docs/invariants/state-and-config.md` § "Single-source-of-truth helpers — SharedState, live config and credits"
