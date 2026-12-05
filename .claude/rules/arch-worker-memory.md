---
paths:
  - "src/inference/process_pool.rs"
  - "src/inference/model_worker.rs"
  - "src/inference/worker_ipc.rs"
  - "src/inference/cuda_pool.rs"
  - "src/inference/card_pace.rs"
  - "src/inference/slot_table.rs"
  - "src/inference/split/kv_cache.rs"
  - "src/inference/split/kv_budget.rs"
  - "src/model/auto_manage/**"
  - "src/daemon/shard_loader.rs"
  - "src/daemon/gpu_support.rs"
---

# Worker memory: graphics, RAM and the KV cache

Each heading is the rule; the text under it is what to do. The evidence lives in
`docs/invariants/`: read the linked topic before changing code a rule names.

## What a task took, a task gives back by being dropped — an abort is not a return

A resource taken before an `.await` is returned by a guard that releases on DROP; `cancel::unless_cancelled` and `CancelInference`'s `abort_handle().abort()` skip everything after the await. Guards: **`PendingSpawnCharge`**, `InboundForwardSlot`, `ShardDownloadClaim`. Never wrap `pool.generate(..)` in `unless_cancelled` in `local_generate.rs` (#459).

→ `docs/invariants/memory.md` § "What a task took, a task gives back by being dropped"

## "Used recently" has four answers, and one of them is never written locally

**`model::auto_manage::prune::effective_idle_secs`** is the single answer to "used recently"; `model_trust.last_request_at` alone is not.

→ `docs/invariants/memory.md` § ""Used recently" has four answers, and one of them is never written locally"

## A budget is charged by whatever owns the resource

**`SharedState::committed_memory_mb`** is the single answer to "how much memory is committed", asked of `ModelProcessPool`; never sum `split_models`. Guard: `a_memory_budget_is_charged_by_the_pool_never_by_the_metadata_map`. Every byte a spawn places is charged to the device it lands on; `ModelProcessPool::machine_charge` is the ONE machine figure. A spawn's split is refit to what its worker READS (`refit_split_to_the_load`; A/B `SWARMLLM_SPLIT_READS_CARD=0`), a whole placement too (`SWARMLLM_WHOLE_READS_CARD=0`).

→ `docs/invariants/memory.md` § "A budget is charged by whatever owns the resource"

## The contribution level caps the SWARM's work, not the owner's prompt or memory (2026-09-26, #266)

**`process_pool::Requester`** (`Owner` / `Swarm`) is a REQUIRED argument of `ModelProcessPool::generate` and `forward_for_request`, as is `ram_budget_now(requester)` wherever a RAM budget is read and `WorkerHandle::idle_secs_for(asking)` for every card reclaim. The owner's model budget is `vram::owners_model_budget_mb`, never `node_model_budget_mb`; a drafter is weighed as `process_pool::drafter_requester`.

→ `docs/invariants/memory.md` § "The contribution level caps the swarm's work, not the owner's prompt (2026-09-26)"

## A worker's stream has ONE writer at a time (2026-11-12, #430)

The worker's IPC writer is the main loop's; **`IpcWriter::second_handle`** exists for ONE use, `model_worker::PromptProgressOut::open`. A forward reports through `KvCacheStore::note_prompt_progress`.

→ `docs/invariants/network.md` § "A hand-off's prompt read is reported while it runs"

## A subprocess you are waiting for can die instead, and the graphics stack can go mid-run

Code waiting for a subprocess handles it dying (`spawn_worker` races `child.wait()` against `listener.accept()`). **`daemon::gpu_support::gpu_runtime_has_failed`** is the single answer to "has the graphics stack stopped working?"; never tell the owner the processor takes over. Guard: `both_inference_outages_withdraw_through_one_predicate`.

→ `docs/invariants/memory.md` § "A worker that dies is not a worker that is slow, and the graphics stack can go mid-run"

## A reply between two forwards is not idle

Idle time starts at a reply's END (`ResponseGuard::used_until_now`). **`WorkerHandle::in_use`** is the single answer to "is this worker in use?" (a response in flight or a conversation held between forwards). Guard: `whether_a_worker_is_in_use_is_decided_in_one_place`. A new forward path states its `HoldStamp` (`WorkerHandle::note_conversation`); a new way to take a worker handle out of the map stamps `WorkerHandle::handed_out_ms`.

→ `docs/invariants/memory.md` § "A reply between two forwards is in use, and a lost conversation is refused"

## A worker that cannot grow gets the spawn's ladder, not a refusal (2026-09-27)

**`ModelProcessPool::grow_worker` is the one place a live worker takes on a new range**: reclaim idle models' graphics memory, then the range across card and processor, then — only if `WorkerHandle::in_use` is false — retire it for `get_or_spawn` to place afresh. Never retire one mid-conversation (#93). `WorkerHandle::step_aside_for` is the ONE answer to skipping the split rung; `replacement_keeps_the_card` only by the up-front weighing, never at the forward. A range loads where it was charged (`DaemonMsg::PlaceRange`), never `--gpu-layers` alone.

→ `docs/invariants/memory.md` § "A worker that cannot grow gets the spawn's ladder (2026-09-27)"

## A model process holds ONE copy of the output head (2026-11-16, #458)

**`split::OutputHeadLent::of`** lends the head to the next load, taken only through `split::lent_output_head`; a borrowing load runs on the LENDER's device (`split::device_of_the_lent_head`). The daemon charges it once (`charge_what_its_guessers_hold`). A/B `SWARMLLM_SHARE_OUTPUT_HEAD=0`.

→ `docs/invariants/memory.md` § "A model process holds one copy of the output head", § "The tail's growth is priced at the mean layer"

## A long prompt asks for the room back (2026-11-15, #454)

**`ModelProcessPool::make_room_for_a_longer_prompt`** reloads a fitted whole placement that refused a prompt as too long (`Shortfall::TooLong`), only where that keeps MORE and no other request uses it, under the spawn lock. A/B `SWARMLLM_LONG_PROMPT_RELOAD=0`.

→ `docs/invariants/memory.md` § "A long prompt asks for the room back"

## A part of a recurrent model keeps its flows' room where its processor already waits (2026-12-02, #530)

**`process_pool::card_layers_beside_the_flows_room`** decides inside `split_for_card` from plans with and without `KvPrice::flow_room` (`kv_budget::Holding` REQUIRED by `KvLayout::price`): only where the part already runs processor layers and the room moves at most a quarter as many again, never its last card layer; never at admission. A/B `SWARMLLM_FLOW_ROOM_AT_LOAD=0`.

→ `docs/invariants/memory.md` § "A part of a recurrent model keeps its flows' room where its processor already waits"

## A flow's step the card had no room for is refused for room, and the worker keeps its card (2026-12-02, #530)

**`SplitModel::a_flows_step_without_room`** (every error path of `forward_inner_unpaced`, after the rerun): a card's out-of-memory in a forward with `flow_walk` set, its caches put back, answers `NO_ROOM_TO_CONTINUE` with `kv_budget::what_the_card_held` — never fatal, never a pin; any other forward keeps the raw error. A card out-of-memory a worker sends carries the same clause (`model_worker::with_the_card_if_it_ran_out`). A/B `SWARMLLM_FLOW_OUT_OF_MEMORY=fatal`.

→ `docs/invariants/memory.md` § "A flow's step the card had no room for is refused for room"

## A flow's rollback copy is taken after the walk (2026-12-03, #530)

**`SsmState::advance_walk`** is the one first advance of a flowing forward: the copy let go, the old pair freed as the new is made (`Freeing::AsItGoes`), the copy taken again — never inside a capture. The claim reads the walk (`WalkAt` REQUIRED, `FlowRows::bytes_the_walk_adds`). A/B `SWARMLLM_FLOW_ROLLBACK=before-walk`.

→ `docs/invariants/memory.md` § "A flow's rollback copy is taken after the walk"

## A worker serves any run inside a range it loaded (2026-11-13, #449)

**`WorkerHandle::serves_segment(segment, RunShape)`** is the ONE answer at every charge, load and residency site; `RunShape` is REQUIRED. Views come from `split::view::view_of` (never a view of a view); what the daemon did not charge is never loaded (`IpcForward::served_from`). A/B `SWARMLLM_ELASTIC_SPANS=0`.

→ `docs/invariants/memory.md` § "A worker serves any run inside a range it loaded"

## A far end that skips rows holds only those it ran (2026-11-28, #510)

**`KvCacheStore::local_position`** is the ONE translation of a requester's position into a cache that skips dead rows (`draft_tree::LiveRows`); any new position check reads it, and a position already the cache's own is cut with `truncate_request_to_local`, never translated twice. **`ServeRows::local_walk`** is the ONE translation of its walk row for recurrent layers (#535): a row computed AND sound, never one run past a skipped row. `NOT_DRAWN` is never a word at the requester. A/B `SWARMLLM_FLOW_LIVE_ROWS=0`.

→ `docs/invariants/memory.md` § "A far end that skips rows holds only those it ran"

## A split's stored prompt lives in the worker's prefix cache (2026-10-09, #10)

Chain-keyed entries in the worker's `PrefixCache`, never a second store (#440). In `handle_forward`: look up BEFORE admission, hydrate AFTER; copy only once the answer is SENT (`plan_chain_insert`, `finish_chain_insert`). A/B `SWARMLLM_SPLIT_PROMPT_SAVE=before-answer`.

→ `docs/invariants/memory.md` § "A split's stored prompt lives in the worker's prefix cache"

## A prompt pass read in pieces is admitted once, for its whole span (2026-10-10, #171)

In `handle_forward` only the FIRST piece of a `prompt_span` is admitted, for the whole span; a later piece is admitted nothing and continues where the cache ends.

→ `docs/invariants/memory.md` § "A prompt pass read in pieces is admitted once"

## A split's local segments are admitted together, before the first forward (2026-10-13, #263)

**`ModelProcessPool::admit_prompt`**, admits the prompt over every range the plan gives this node; up front nothing is evicted. Its peers only WEIGH (`Admitting::OnlyWeigh`, REQUIRED) — never let a peer's question write worker state.

→ `docs/invariants/memory.md` § "A split's local segments are admitted together", § "A split's peers are asked about room before the pass too"

## A model loaded for ANOTHER model's request is a guest (2026-09-28)

**`process_pool::Tenancy` is a REQUIRED argument of `get_or_spawn`.** A `Guest` (the drafter) takes only memory that stands free: no reclaim, split, promotion, growth or notice. Whether it would load is asked without loading, through `ModelProcessPool::guest_fit`; `guest_fits_the_card` is the ONE card check. A/B `SWARMLLM_DRAFTER_ROOM_FIRST=average`.

→ `docs/invariants/memory.md` § "A model loaded for another model's request is a guest (2026-09-28)"

## A fan-out to every worker is bounded, and the two waits mean different things

**`ModelProcessPool::notify_every_worker` is the one fire-and-forget fan-out** (`cancel_request`, `release_request_kv`), awaited inline from the dispatch loop (#74). The writer LOCK timing out stands down at `debug!`; the SEND timing out marks the worker `dead`.

→ `docs/invariants/memory.md` § "`ModelProcessPool::notify_every_worker` — a fan-out to every worker is bounded"

## A conversation that is over gives its room to one that is not (2026-10-08)

**`KvCacheStore::release_finished_conversations`** runs before a prompt is refused and before a growth claim (`claim_room`, `claimant` REQUIRED). A worker settles cancels BEFORE the next message it handles (`model_worker::apply_cancels`; guard `a_worker_settles_the_cancels_before_each_message_it_handles`). A peer's question is never weighed against that request's own caches.

→ `docs/invariants/memory.md` § "A conversation that is over gives its room to one that is not"

## A card's free memory is read after a synchronize (2026-09-26)

**`kv_budget::device_free_and_total_bytes`** synchronizes the stream before `mem_get_info`; every budget decision reaches the card through `SplitModel::kv_budget_now`. Guard: `the_cards_free_memory_is_read_after_a_synchronize`; A/B `SWARMLLM_KV_DEVICE_SYNC=0`. `reply_reserve_positions(max_tokens)` is a REQUIRED argument of `ensure_room_for_prompt`.

→ `docs/invariants/memory.md` § "A card's free memory is read after a synchronize"

## A cache is charged to the memory it lives in (2026-10-13, #262)

**`KvOccupancy::allocated_in(home)`** is the only figure a budget is weighed against; `allocated_bytes` counts every device — report it, never compare it. A saved prompt is charged the same way: `PrefixCache::bytes_on(home)` (#1105), never `bytes_in(SnapshotHome::BesideLive)`.

→ `docs/invariants/memory.md` § "A cache is charged to the memory it lives in"

## A card's KV budget is kept whatever the context setting (2026-10-09)

The loader records the card's KV budget with or without `inference.max_seq_len_override` (#440). A budget refuses one request that does not fit NOW; it never shortens a context.

→ `docs/invariants/memory.md` § "A card's KV budget is kept whatever the context setting"

## A retired card worker's memory is waited for before the next load reads the card (2026-11-14, #3 (j13))

`unload_model` waits after reaping until the card reads free (`await_card_memory_back`), THEN releases the budget. A new path that sends a worker loading work sets `WorkerHandle::asked_to_load` first. A/B `SWARMLLM_CARD_MEMORY_BACK=0`.

→ `docs/invariants/memory.md` § "Graphics memory has ONE owner" (**And a retired card worker's memory is waited for**)

## The daemon holds no CUDA context — only workers do (2026-10-05)

**`gpu_support::describe_local_gpu`** (driver API) is how the daemon learns its card. Never llama.cpp's device list or `Device::cuda_if_available` in the daemon.

→ `docs/invariants/memory.md` § "The daemon holds no CUDA context (2026-10-05)"

## The card is read through ONE NVML session, bounded (2026-11-21, #490)

**`model::auto_manage::nvml`** is the only reading of the card: one init per process, every call on ONE thread, a caller waits ≤ `READING_TIMEOUT`. No `nvidia-smi` in `src/` (guard `the_card_is_read_through_one_nvml_session`); a wait never holds a Tokio runtime worker (`executor::without_starving_the_runtime`).

→ `docs/invariants/memory.md` § "The card is read through one NVML session, bounded"

## A card full of our own model is not pressure (2026-10-12, field report #035)

Prune's soft-unload narrows only the largest model NOT in use, priced by its own charge, and only when our CHARGED memory exceeds `compute_vram_budget` — never a fraction of the card's total.

→ `docs/invariants/memory.md` § "A card full of our own model is not pressure"

## A memory pin ends, and it ends in `cpu_reason` (2026-10-31)

**`process_pool::CpuPins`**: a card that FAILED a model holds it on the processor for a doubling hold (`PIN_HOLD_FIRST`), then `cpu_reason` stops reporting it. Never end a pin in one path, nor wait for another worker to leave. `ArchitectureTooOld` never ends.

→ `docs/invariants/memory.md` § "Graphics memory has ONE owner" (**A memory pin ENDS**)

## A card that stalls is given less work, not more (2026-09-28)

**`inference::card_pace::CardPace` is the one answer to "may this worker start another generation on its card now"**; the gate sits in the `Generate` arm BEFORE the batched/sequential choice. A/B `SWARMLLM_CARD_PACE=0`.

→ `docs/invariants/memory.md` § "A card that stalls is given less work (2026-09-28)"

## A hot computer's own work is slowed, never refused (2026-11-11, #440 step 4)

**`inference::pace::Step`** is the one place a worker's work is paced, opened at the top of each forward entry point; only the OUTERMOST on a thread pauses. A new entry point opens a `Step`; a timer judging a step reads `pace::Stopwatch::worked()`. Never fewer threads.

→ `docs/invariants/memory.md` § "A hot computer's own work is slowed, never refused"

## Machine memory is read in one place, under the cgroup's limit (2026-10-09)

**`daemon::machine_memory::machine_memory()`** is the only reading of how much memory this process may use. Guard: `machine_memory_is_read_in_one_place`.

→ `docs/invariants/memory.md` § "Machine memory is read in one place, and a container's limit counts"

## A card's memory pool keeps what the worker frees, until the worker is idle (2026-09-28)

**`split::loader::load_device` is the one place a worker picks the card** (guard `every_split_model_reaches_the_card_through_load_device`; A/B `SWARMLLM_CUDA_POOL_KEEP=0`); any "free for this process" reading adds `cuda_pool::reusable_bytes`. Allocate the device's own buffers through vendored `CudaDevice::ask_again_after_a_refusal`, never cudarc's allocating calls. A refused step is put back by `executor::put_back_where_the_step_began` and reruns once (A/B `SWARMLLM_FORWARD_RERUN=0`).

A buffer outliving its forward (weights, caches, saves) is made inside vendored `long_lived::allocating_long_lived` (a second pool). Packing — at idle, and between turns where saves stay on the card (`model_worker::pack_between_turns`) — runs past `cuda_pool::worth_packing`, yields to a request, brings back only `Entry::parked` (#367 (d); A/B `SWARMLLM_CUDA_CACHE_POOL=0`, `…_COMPACT=0|always`, `…_PACK_GAP=0`).

→ `docs/invariants/memory.md` § "A card's memory pool keeps what the worker frees (2026-09-28)", § "A buffer that outlives its forward has a pool of its own"

## Under WSL2 a card's saved prompts live in host RAM (2026-10-13, #257)

**`prefix_cache::SnapshotHome::for_device`** is the one answer to where a snapshot is kept; `model_worker::snapshot_room` is REQUIRED by both inserts; the card's budget and `release` see only `BesideLive`. A/B `SWARMLLM_PREFIX_CACHE_HOME=card|host`.

→ `docs/invariants/memory.md` § "Under WSL2 a card's saved prompts live in host RAM"

## A save copies only what the entry it replaces lacks (2026-11-29, #367 (e))

**`prefix_cache::Segmenting`** is REQUIRED at `insert_from_kv` and `finish_chain_insert` (a split's base cut to its proven blocks), chosen only by `Segmenting::for_model` (whole where a cache slides or recurs). A replaced entry's runs are kept only where `base_extends` says, never past `MOST_SEGMENTS`; a failed copy puts it back. A/B `SWARMLLM_PREFIX_SEGMENTS=whole`.

→ `docs/invariants/memory.md` § "A save copies only what the entry it replaces lacks"

## The owner is told when fresh card memory has become slow (2026-10-01)

**`cuda_pool::probe_once`** times fresh allocations once per worker at `load_device`, never per request. `pace::Step::begin`'s `CardStep` is REQUIRED at every forward entry point; a step that waits on other computers is `NotJudged`. To watch it fire: `SWARMLLM_CARD_STALL_MS=0` (every judged step a stall).

→ `docs/invariants/memory.md` § "The owner is told when the card has become slow to hand out memory (2026-10-01)", § "… and when its short steps stall (2026-11-21, #146 (4))"

## A lone decode stream is never held for a batch (2026-09-29)

**`process_pool::collection_target`** waits for a batch only when ANOTHER request is decoding on the same model (`ActiveStreams`).

→ `docs/invariants/memory.md` § "A lone decode stream is never held for a batch (2026-09-29)"

## The download pass fetches only what prune would keep (2026-10-06)

**`AutoShardManager::would_shed_copy` is the one answer to "would prune shed this copy?"** — prune asks it of what it holds; EVERY automatic fetch path asks it before fetching, through **`fetch_passes_over`** — selection, the pending fetches and the room a part asks prune for alike (#533). File decisions read DISK pressure, never graphics memory. Guards: `fetch_what_prune_keeps::*`, `coverage::tests::*`.

- A rule about which copies matter goes in `coverage.rs`, asked by both passes; prune sheds against `shed_target_replicas`, the pass reads the target as it is.
- A room ask takes a copy only through **`prune::not_spare_for_room`**; a copy PLACED here (chain part, card run) goes to a part only placed too only for a model asked for MORE (#534); a placed ask prune made no room for steps aside 30 min (`note_placed_room_unmet`).
- `room_to_fetch_bytes` is the ONE disk reading a part is planned by (never `disk_available_mb`); `NodeCapability::storage` is built ONLY by `auto_manage::storage_room`.
- An unused model is judged by `AutoShardManager::unused_verdict` — the swarm's use, not the owner's (`unused::models_served`); a model nobody holds answers `ModelIncompleteInSwarm` (`SharedState::no_route_error`). It never leaves a HOLE in a popular model others hold the rest of (`prune::popular_models_last_copy_kept_because`); a hole fills into free room within `coverage::HOLE_REPAIR_BYTES_A_DAY` (#491).
- The owner's choice holds a copy only through **`AutoShardManager::owner_choice_holds`** ("Keep on this computer" always; a download until a week unused under pressure, `OWNER_FETCH_LAPSES_SECS`) — the use rule and prune's per-part pin alike; the advertised room reads `owner_chose` whole (#389 (a), #531).
- Holes first: `scoring::fills_a_hole`, not a multiplier. Room is made by `manager::RoomFor` tier, never past a rule keeping a copy for what it does.
- A computer short of `PARTS_TO_USE_THE_SWARM` parts fetches them and prune never takes it under (`SharedState::parts_short_of_using_the_swarm`; #518).
- `SharedState::metered_hold` is asked before every automatic download (guard `every_automatic_download_asks_whether_the_connection_is_metered`). A/B `SWARMLLM_NEAR_CHAIN=0`, `SWARMLLM_CARD_RANGES=0`.
- Layers loaded outside this computer's near-chain segment go back after the conversation gap (`near_chain::loaded_outside_near_segment`, via `try_idle_vram_unload`), held off 30 min doubling to 240 per undone give-back (`OffSegmentRelease::after`). A/B `SWARMLLM_OFF_SEGMENT_HOLD=fixed`. → `docs/invariants/memory.md` § Nearby machines
- Card ranges plan a model the cards should split — **`AutoShardManager::wanted_on_cards`** (asked for, served within the quiet window, or worth trying), never `asked_for` alone; for an unasked model only a `features::CARD_RANGES_BY_USE` computer follows, into FREE room only (`coverage::RoomTaken`, REQUIRED by `room_to_fetch_bytes`; #537). A/B `SWARMLLM_CARD_RANGES_FOR=asked`. A card's run is sized by **`NodeCapability::card_budget_mb`** (`vram::node_card_budget_mb`: least other programs over 6 h), never its whole memory. A processor computer (`features::PROCESSOR_RUNS`, #532) is planned one run AFTER every card and only beside a card PLANNED a run, toward one copy, trimmed to what it lifts (`trimmed_to_what_it_lifts`); A/B `SWARMLLM_PROCESSOR_RUNS=0`.
- **The owner's own download comes first**: while an acquisition with `trigger` "user" runs (`scoring::owners_downloads`, 3 h cap), the cycle hands on no part of another model but one the owner needs to use the swarm — applied at `gather_candidates`' return (`owner_first`), one list for selection and room. → `docs/invariants/memory.md` § Card ranges (#506)

→ `docs/invariants/memory.md` § "`AutoShardManager::would_shed_copy` is the ONE answer"

## A model is admitted against the card as it stands NOW (2026-09-29)

**`ModelProcessPool::vram_budget_now`** is what `admit_to_gpu` weighs a model against, re-read at admission, and what promotion weighs (`promotion_weighed`). Promotion never serves a request answered as a slice (`segment` REQUIRED in `worker_should_return_to_gpu`). A plan reads the card through `card_budget_for_planning`; never cache a live condition. A/B `SWARMLLM_SPLIT_PROMOTION=whole`.

→ `docs/invariants/memory.md` § "A model is admitted against the card as it stands NOW (2026-09-29)"

## Single-source-of-truth helpers — Worker memory: graphics, RAM and the KV cache

- `DaemonMsg::ReleaseRequestKv` (a finished request releases its cache); `ModelProcessPool::reply_channel_closed`; `inference::worker_ipc::worker_error_is_fatal`; `api::process_memory::resident_bytes`.
- `daemon::shard_loader::force_cpu_for`; `daemon::gpu_support::MIN_COMPUTE_CAP` + `local_gpu_is_supported`.
- `model::auto_manage::vram::ADMISSION_KV_CONTEXT`; `ModelProcessPool::footprint_inputs` reads WEIGHTS from the model's header, never this node's shards (#803); `kv_budget::KvLayout` → `KvGrowth` / `KvPrice` is the ONE price of a conversation's caches (→ `docs/invariants/inference.md` § "A windowed layer is charged as its window").
- `ModelProcessPool::free_vram_for_admission` + `plan_vram_reclaim` (never from a drafter); `should_return_to_gpu` + `worker_should_return_to_gpu` asked in `get_or_spawn`, not on a timer. A/B `SWARMLLM_RECLAIM_HEADROOM=whole`.
- Graphics memory has ONE owner, `ModelProcessPool`; a worker's growth is weighed by `WorkerHandle::holds_gpu_memory`.
- `model::auto_manage::storage_budget` / `held_disk_bytes` for shard storage.
- An admitted prompt is RECORDED (`forget_request_bookkeeping`); `kv_budget::admit_prompt` + `PrefixCache::release` make ONE decision per prompt (`SWARMLLM_KV_RESERVE=0`).
- `process_pool::worker_socket_path` builds the IPC socket path; a new spawn path calls `process_pool::end_with_this_daemon` (#153) and pipes through `logging::forward_worker_output`.

→ `docs/invariants/memory.md` § "Single-source-of-truth helpers — Worker memory: graphics, RAM and the KV cache"
