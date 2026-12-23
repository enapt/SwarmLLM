---
paths:
  - "src/inference/process_pool.rs"
  - "src/inference/model_worker.rs"
  - "src/inference/worker_ipc.rs"
  - "src/inference/cuda_pool.rs"
  - "src/inference/*pace.rs"
  - "src/inference/slot_table.rs"
  - "src/inference/split/kv_*.rs"
  - "src/model/auto_manage/**"
  - "src/daemon/shard_loader.rs"
  - "src/daemon/gpu_support.rs"
  - "src/daemon/machine_memory.rs"
---

# Worker memory: graphics, RAM and the KV cache

Heading = rule; read the linked section before changing it.

## What a task took, a task gives back by being dropped — an abort is not a return

A resource taken before an `.await` is returned by a guard that releases on DROP; `cancel::unless_cancelled` and `CancelInference`'s `abort_handle().abort()` skip all after the await. Guards: **`PendingSpawnCharge`**, `InboundForwardSlot`, `ShardDownloadClaim`. Never wrap `pool.generate(..)` in `unless_cancelled` in `local_generate.rs` (#459).

→ `docs/invariants/memory.md` § "What a task took, a task gives back by being dropped"

## "Used recently" has four answers, and one of them is never written locally

**`model::auto_manage::prune::effective_idle_secs`** is the single answer to "used recently"; `model_trust.last_request_at` alone is not.

→ `docs/invariants/memory.md` § ""Used recently" has four answers, and one of them is never written locally"

## A budget is charged by whatever owns the resource

**`SharedState::committed_memory_mb`** is what is committed (asked of the pool); never sum `split_models` (guard `a_memory_budget_is_charged_by_the_pool_never_by_the_metadata_map`). A spawn's bytes charge their device; `ModelProcessPool::machine_charge` is the ONE machine figure. A spawn's split (and a whole placement) is refit to what its worker READS, its leave kept in the live budget (`refit_split_to_the_load`, #562; A/B `SWARMLLM_SPLIT_READS_CARD=0`, `…_WHOLE_READS_CARD=0`).

→ `docs/invariants/memory.md` § "A budget is charged by whatever owns the resource"

## The contribution level caps the SWARM's work, not the owner's prompt or memory (#266)

**`process_pool::Requester`** is REQUIRED by `ModelProcessPool::generate` and `forward_for_request`, as are `ram_budget_now(requester)` and `WorkerHandle::idle_secs_for(asking)`. An `Asker` is only the authenticated sender (`Requester::from_peer`); the card's idle floor yields to a sole recent user (`used_lately_only_by`, #553). The owner's model budget: `vram::owners_model_budget_mb`, never `node_model_budget_mb`; a drafter's: `process_pool::drafter_requester`.

→ `docs/invariants/memory.md` § "The contribution level caps the swarm's work, not the owner's prompt"

## A worker's stream has ONE writer at a time (#430)

The worker's IPC writer is the main loop's; **`IpcWriter::second_handle`** exists for ONE use, `model_worker::PromptProgressOut::open`. A forward reports through `KvCacheStore::note_prompt_progress`.

→ `docs/invariants/network.md` § "A hand-off's prompt read is reported while it runs"

## A subprocess you are waiting for can die instead, and the graphics stack can go mid-run

A wait on a subprocess handles its death (`spawn_worker`). **`daemon::gpu_support::gpu_runtime_has_failed`** answers "has the graphics stack stopped working?"; never tell the owner the processor takes over. Guard: `both_inference_outages_withdraw_through_one_predicate`.

→ `docs/invariants/memory.md` § "A worker that dies is not a worker that is slow, and the graphics stack can go mid-run"

## A reply between two forwards is not idle

Idle starts at a reply's END (`ResponseGuard::used_until_now`). **`WorkerHandle::in_use`**: is it in use (a reply or conversation held)? Guard: `whether_a_worker_is_in_use_is_decided_in_one_place`. A new forward path states its `HoldStamp` (`note_conversation`) and answers a late step of a request `EndedHow::Over` itself (#694). Taking a handle off the map stamps `handed_out_ms`.

→ `docs/invariants/memory.md` § "A reply between two forwards is in use, and a lost conversation is refused"

## A worker that cannot grow gets the spawn's ladder, not a refusal

**`ModelProcessPool::grow_worker` is the one place a live worker takes on a new range**: reclaim idle models' card memory, then the range on card and processor, then (never while `WorkerHandle::in_use`, #93) retire it for `get_or_spawn`. `WorkerHandle::step_aside_for` alone skips the split rung; `replacement_keeps_the_card` only by the up-front weighing, never at the forward. A range loads where it was charged (`DaemonMsg::PlaceRange`), never `--gpu-layers` alone.

→ `docs/invariants/memory.md` § "A worker that cannot grow gets the spawn's ladder"

## A model process holds ONE copy of the output head (#458)

**`split::OutputHeadLent::of`** lends the head to the next load, taken only through `split::lent_output_head`; a borrowing load runs on the LENDER's device (`split::device_of_the_lent_head`). The daemon charges it once (`charge_what_its_guessers_hold`). A/B `SWARMLLM_SHARE_OUTPUT_HEAD=0`.

→ `docs/invariants/memory.md` § "A model process holds one copy of the output head", § "The tail's growth is priced at the mean layer"

## A long prompt asks for the room back (#454)

**`ModelProcessPool::make_room_for_a_longer_prompt`** reloads a fitted whole placement that refused a prompt as too long (`Shortfall::TooLong`), only where that keeps MORE and no other request uses it, under the spawn lock. A/B `SWARMLLM_LONG_PROMPT_RELOAD=0`.

→ `docs/invariants/memory.md` § "A long prompt asks for the room back"

## A part of a recurrent model keeps its flows' room where its processor already waits

**`process_pool::card_layers_beside_the_flows_room`** decides inside `split_for_card` from plans with and without `KvPrice::flow_room` (`kv_budget::Holding` REQUIRED by `KvLayout::price`): only where the part already runs processor layers and the room moves at most a quarter as many again, never its last card layer, nor at admission. A/B `SWARMLLM_FLOW_ROOM_AT_LOAD=0`.

→ `docs/invariants/memory.md` § "A part of a recurrent model keeps its flows' room where its processor already waits"

## A flow's step the card had no room for is refused for room, and the worker keeps its card

**`SplitModel::a_flows_step_without_room`** (every error path of `forward_inner_unpaced`, after the rerun): a card's out-of-memory in a forward with `flow_walk` set, its caches put back, answers `NO_ROOM_TO_CONTINUE` with `kv_budget::what_the_card_held` — never fatal, never a pin; any other forward keeps the raw error. A card out-of-memory a worker sends carries the same clause (`model_worker::with_the_card_if_it_ran_out`). A/B `SWARMLLM_FLOW_OUT_OF_MEMORY=fatal`.

→ `docs/invariants/memory.md` § "A flow's step the card had no room for is refused for room"

## A flow's rollback copy is taken after the walk (#530)

**`SsmState::advance_walk`** is the one first advance of a flowing forward: the copy let go, the old pair freed as the new is made (`Freeing::AsItGoes`), the copy taken again — never inside a capture. The claim reads the walk (`WalkAt` REQUIRED, `FlowRows::bytes_the_walk_adds`). A/B `SWARMLLM_FLOW_ROLLBACK=before-walk`.

→ `docs/invariants/memory.md` § "A flow's rollback copy is taken after the walk"

## A worker serves any run inside a range it loaded (#449)

**`WorkerHandle::serves_segment(segment, RunShape)`** is the ONE answer at every charge, load and residency site (`RunShape` REQUIRED); views via `split::view::view_of`, never of a view; nothing uncharged is loaded (`IpcForward::served_from`); a `fresh_slice` ask (#574): **`ModelProcessPool::give_way_to_a_fresh_slice`** only. A/B `SWARMLLM_ELASTIC_SPANS=0`, `…_FRESH_SLICE=0`.

→ `docs/invariants/memory.md` § "A worker serves any run inside a range it loaded"

## A far end that skips rows holds only those it ran (#510)

**`KvCacheStore::local_position`** is the ONE translation of a requester's position into a cache skipping dead rows (`draft_tree::LiveRows`); a position already the cache's own is cut with `truncate_request_to_local`, never translated twice. **`ServeRows::local_walk`** translates its walk row for recurrent layers (#535): computed AND sound, never past a skipped row. `NOT_DRAWN` is never a word at the requester. A/B `SWARMLLM_FLOW_LIVE_ROWS=0`.

→ `docs/invariants/memory.md` § "A far end that skips rows holds only those it ran"

## A split's stored prompt lives in the worker's prefix cache (#10)

Chain-keyed entries in the worker's `PrefixCache`, no second store (#440). In `handle_forward`: look up BEFORE admission, hydrate AFTER; copy once the answer is SENT (`plan_chain_insert`, `finish_chain_insert`). A/B `SWARMLLM_SPLIT_PROMPT_SAVE=before-answer`. A split's DRAFTER keeps its own in RAM (`drafter_keeps_its_prompt`, #705).

→ `docs/invariants/memory.md` § "A split's stored prompt lives in the worker's prefix cache"

## A prompt pass read in pieces is admitted once, for its whole span (#171)

In `handle_forward` only the FIRST piece of a `prompt_span` is admitted, for the whole span; a later piece is admitted nothing and continues where the cache ends.

→ `docs/invariants/memory.md` § "A prompt pass read in pieces is admitted once"

## A split's local segments are admitted together, before the first forward (#263)

**`ModelProcessPool::admit_prompt`** admits the prompt over every range the plan gives this node, evicting nothing up front. Peers only WEIGH (`Admitting::OnlyWeigh`, REQUIRED), never writing worker state; their answer is awaited only before the pass first SENDS to a peer (`prompt_admission::PeersRoomAnswer`, #649; A/B `SWARMLLM_ROOM_ASK_BESIDE=0`).

→ `docs/invariants/memory.md` § "A split's local segments are admitted together", § "A split's peers are asked about room before the pass too"

## A model loaded for ANOTHER model's request is a guest

**`process_pool::Tenancy` is a REQUIRED argument of `get_or_spawn`.** A `Guest` (the drafter) takes only memory that stands free: no reclaim, split, promotion, growth or notice. Whether it would load is asked without loading, through `ModelProcessPool::guest_fit`; `guest_fits_the_card` is the ONE card check. A/B `SWARMLLM_DRAFTER_ROOM_FIRST=average`.

→ `docs/invariants/memory.md` § "A model loaded for another model's request is a guest"

## A fan-out to every worker is bounded, and the two waits mean different things

**`ModelProcessPool::notify_every_worker` is the one fire-and-forget fan-out** (`cancel_request`, `release_request_kv`), awaited inline from the dispatch loop (#74). The writer LOCK timing out stands down at `debug!`; the SEND timing out marks the worker `dead`.

→ `docs/invariants/memory.md` § "`ModelProcessPool::notify_every_worker` — a fan-out to every worker is bounded"

## A conversation that is over gives its room to one that is not

**`KvCacheStore::release_finished_conversations`** runs before a prompt is refused and before a growth claim (`claim_room`, `claimant` REQUIRED). A worker settles cancels BEFORE the next message it handles (`model_worker::apply_cancels`; guard `a_worker_settles_the_cancels_before_each_message_it_handles`). A peer's question is never weighed against that request's own caches.

→ `docs/invariants/memory.md` § "A conversation that is over gives its room to one that is not"

## A card's free memory is read after a synchronize

**`kv_budget::device_free_and_total_bytes`** synchronizes the stream before `mem_get_info`; every budget decision reaches the card through `SplitModel::kv_budget_now`. Guard: `the_cards_free_memory_is_read_after_a_synchronize`; A/B `SWARMLLM_KV_DEVICE_SYNC=0`. `reply_reserve_positions(max_tokens)` is a REQUIRED argument of `ensure_room_for_prompt`.

→ `docs/invariants/memory.md` § "A card's free memory is read after a synchronize"

## A cache is charged to the memory it lives in (#262)

**`KvOccupancy::allocated_in(home)`** is the only figure a budget is weighed against; `allocated_bytes` counts every device — report it, never compare it. A saved prompt is charged the same way: `PrefixCache::bytes_on(home)` (#1105), never `bytes_in(SnapshotHome::BesideLive)`.

→ `docs/invariants/memory.md` § "A cache is charged to the memory it lives in"

## A card's KV budget is kept whatever the context setting

The loader records the card's KV budget with or without `inference.max_seq_len_override` (#440). A budget refuses one request that does not fit NOW; it never shortens a context.

→ `docs/invariants/memory.md` § "A card's KV budget is kept whatever the context setting"

## A retired card worker's memory is waited for before the next load reads the card

`unload_model` waits after reaping until the card reads free (`await_card_memory_back`), THEN releases the budget. A path sending a worker loading work sets `WorkerHandle::asked_to_load` first. A/B `SWARMLLM_CARD_MEMORY_BACK=0`.

→ `docs/invariants/memory.md` § "Graphics memory has ONE owner" (**And a retired card worker's memory is waited for**)

## The daemon holds no CUDA context — only workers do

**`gpu_support::describe_local_gpu`** (driver API) is how the daemon learns its card. Never llama.cpp's device list or `Device::cuda_if_available` there.

→ `docs/invariants/memory.md` § "The daemon holds no CUDA context"

## The card is read through ONE NVML session, bounded (#490)

**`model::auto_manage::nvml`** is the only reading of the card, on ONE thread; a caller waits ≤ `READING_TIMEOUT`. No `nvidia-smi` in `src/` (guard `the_card_is_read_through_one_nvml_session`); a wait never holds a runtime worker (`executor::without_starving_the_runtime`).

→ `docs/invariants/memory.md` § "The card is read through one NVML session, bounded"

## A card full of our own model is not pressure (#035)

Prune's soft-unload narrows only the largest idle model, by its own charge, only when our CHARGED memory exceeds `compute_vram_budget` — never a share of the card.

→ `docs/invariants/memory.md` § "A card full of our own model is not pressure"

## A memory pin ends, and it ends in `cpu_reason`

**`process_pool::CpuPins`**: a card that FAILED a model holds it on the processor for a doubling hold (`PIN_HOLD_FIRST`), then `cpu_reason` stops reporting it. Never end a pin in one path, nor wait for a worker to leave. `ArchitectureTooOld` never ends.

→ `docs/invariants/memory.md` § "Graphics memory has ONE owner" (**A memory pin ENDS**)

## A card that stalls is given less work, not more

**`inference::card_pace::CardPace` is the one answer to "may this worker start another generation on its card now"**; the gate sits in the `Generate` arm BEFORE the batched/sequential choice. A/B `SWARMLLM_CARD_PACE=0`.

→ `docs/invariants/memory.md` § "A card that stalls is given less work"

## A hot computer's own work is slowed, never refused (#440 step 4)

**`inference::pace::Step`** is the one place a worker's work is paced, opened at the top of each forward entry point; only the OUTERMOST on a thread pauses. A new entry point opens a `Step`; a timer judging a step reads `pace::Stopwatch::worked()`. Never fewer threads.

→ `docs/invariants/memory.md` § "A hot computer's own work is slowed, never refused"

## Machine memory is read in one place, under the cgroup's limit

**`daemon::machine_memory::machine_memory()`** is the only reading of how much memory this process may use. Guard: `machine_memory_is_read_in_one_place`.

→ `docs/invariants/memory.md` § "Machine memory is read in one place, and a container's limit counts"

## A card's pool keeps what the worker frees until it is idle

**`split::loader::load_device` is the one place a worker picks the card** (guard `every_split_model_reaches_the_card_through_load_device`; A/B `SWARMLLM_CUDA_POOL_KEEP=0`); any "free for this process" figure adds `cuda_pool::reusable_bytes`. Allocate via vendored `CudaDevice::ask_again_after_a_refusal`, never cudarc's; refused twice, a forward's buffer borrows the long-lived pool's idle space (`borrow_idle_long_lived`; A/B `…_CUDA_BORROW_IDLE=0`). A refused step is put back (`executor::put_back_where_the_step_began`), rerun once (A/B `…_FORWARD_RERUN=0`).

A buffer outliving its forward (weights, caches, saves) comes from vendored `long_lived::allocating_long_lived` (a second pool). Packing (idle; between turns, `model_worker::pack_between_turns`) runs past `cuda_pool::worth_packing`, yields to a request, brings back only `Entry::parked` (#367 (d); A/B `SWARMLLM_CUDA_CACHE_POOL=0`, `…_COMPACT=0|always`, `…_PACK_GAP=0`).

→ `docs/invariants/memory.md` § "A card's memory pool keeps what the worker frees", § "A buffer that outlives its forward has a pool of its own"

## The owner's saved prompts outlive their worker, on disk (#605)

**`split::saved_prompts::DiskTier`** on `PrefixCache`: `save_prompt_opening` (`model_id` REQUIRED) notes the OWNER's saves, written at a 30 s pause, read by `restore_saved_prompt`, only where `InferenceConfig::writes_saved_prompts_to_disk`. A/B `SWARMLLM_SAVED_PROMPTS=0`.

→ `docs/invariants/memory.md` § "The owner's saved prompts outlive their worker, on disk"

## Under WSL2 a card's saved prompts live in host RAM

**`prefix_cache::SnapshotHome::for_device`** alone answers where a snapshot is kept; `model_worker::snapshot_room` is REQUIRED by both inserts; the card's budget and `release` see only `BesideLive`. A/B `SWARMLLM_PREFIX_CACHE_HOME=card|host`.

→ `docs/invariants/memory.md` § "Under WSL2 a card's saved prompts live in host RAM"

## A save copies only what the entry it replaces lacks (#367 (e))

**`prefix_cache::Segmenting`** is REQUIRED at `insert_from_kv` and `finish_chain_insert`, chosen only by `Segmenting::for_model` (whole where a cache slides). A recurrent save replaces its last, never an opening (`extended_by_a_recurrent_save`); a first save shares the opening's runs (`Base::Staying`, #639), a run counted once (`held_once`). Runs kept only where `base_extends` says, ≤ `MOST_SEGMENTS`; a failed copy puts it back. A/B `SWARMLLM_PREFIX_SEGMENTS=whole`, `…_RECURRENT_SEGMENTS=whole`, `…_SHARED_OPENING=0`.

→ `docs/invariants/memory.md` § "A save copies only what the entry it replaces lacks"

## The owner is told when fresh card memory has become slow

**`cuda_pool::probe_once`** times fresh allocations once per worker at `load_device`, never per request. `pace::Step::begin`'s `CardStep` is REQUIRED at every forward entry point; a step waiting on other computers is `NotJudged`. To see it fire: `SWARMLLM_CARD_STALL_MS=0` (every step a stall).

→ `docs/invariants/memory.md` § "The owner is told when the card has become slow to hand out memory", § "… and when its short steps stall (#146 (4))"

## A lone decode stream is never held for a batch

**`process_pool::collection_target`** waits for a batch only when ANOTHER request is decoding on the same model (`ActiveStreams`).

→ `docs/invariants/memory.md` § "A lone decode stream is never held for a batch"

## The download pass fetches only what prune would keep

**`AutoShardManager::would_shed_copy` is the one answer to "would prune shed this copy?"** — prune of what it holds, EVERY automatic fetch (**`fetch_passes_over`**: selection, pending, asks, #533), asked `prune::FETCH_HEADROOM` above the landing pressure (#620; A/B `…_FETCH_HEADROOM=0`), into the least room the disk had that day (`FetchInto` REQUIRED, #666; A/B `…_ROOM_LOST_HOLD=0`), none given back lately (`part_moves`; A/B `…_GAVE_BACK_HOLD=0`). Guard `fetch_what_prune_keeps`.

- Prune sheds a HELD copy over target by rank (`kept_over_the_target_by_rank`), counting a returning holder after `HOLDER_SETTLES_AFTER` (#660).
- A room ask takes a copy only through **`prune::not_spare_for_room`** (`copy_floor`, `model_value`, rank); a PLACED copy only for a placed part worth MORE (#534), else steps aside 30 min (`note_placed_room_unmet`); a CARRIER's takes what the advertised room counts (`spare_in_the_advertisement`, #550).
- **A card's run is taken whole or not at all** (`whole_runs`, #703): `runs_worth_fetching` offers one only where its whole rest fits, nearest first, one at a time; `run_kept_from` answers a room ask; the count never takes a run's part. A/B `SWARMLLM_WHOLE_RUNS=0`.
- **The limit is a ceiling** (`copies_past_the_ceiling`): all but the owner's choices and work in hand go, least used first (`ceiling_order`); a part's last copy (`keeps_the_parts_last_copy`) last, never if no origin or for the reserve.
- `room_to_fetch_bytes` is the ONE disk reading a part is planned by (never `disk_available_mb`); `NodeCapability::storage` is built ONLY by `auto_manage::storage_room`.
- An unused model: `unused_verdict` (`unused::models_served`; `ServedHeard` outlives a peer's drop, #631); a cooled part keeps its cards' two (`OnCards`, #638). Never leave a HOLE in a popular model (`popular_models_last_copy_kept_because`); a hole fills free room ≤ `HOLE_REPAIR_BYTES_A_DAY`, #491. The completer completes only what **`someone_runs`** (A/B `SWARMLLM_COMPLETE_ONLY_RUN=0`).
- The owner's choice holds a copy only through **`owner_choice_holds`** ("Keep on this computer" always; a download until a week unused under pressure, `OWNER_FETCH_LAPSES_SECS`); the advertised room reads `owner_chose` whole (#389 (a), #531).
- Holes first: `scoring::fills_a_hole`; room by `manager::RoomFor`; an away holder counts (`holders_away_within`, #625).
- Short of `PARTS_TO_USE_THE_SWARM` parts, a computer fetches them; prune never takes it under (`SharedState::parts_short_of_using_the_swarm`, #518).
- `SharedState::metered_hold` before each auto download.
- Carrying (#231), card ranges, near chains count a machine by max(loaded layers, PUBLISHED room) (**`carry_layers`**); a carrier takes only parts raising the flow; a roomless SOLE holder keeps (`seeds_a_part`). A/B in the section.
- A near chain's processor layers stand only through **`near_processors_weighed`** (#560, #667); layers outside it go back after the conversation gap (`loaded_outside_near_segment`; never a far chain's, #671), later per undone give-back (`OffSegmentRelease::after`). A/B `SWARMLLM_NEAR_CHAIN=0`, `…_NEAR_VS_FAR=0`, `…_OFF_SEGMENT_HOLD=fixed`. → `docs/invariants/memory.md` § Nearby machines
- Card ranges plan a model the cards should split (**`wanted_on_cards`**); an unasked one only into FREE room (`RoomTaken`, #537) — but ONE a day people run outside, past the use rule (`outside_runs`, #669; A/B `…_OUTSIDE_RUNS=0`). A run is sized by **`NodeCapability::card_budget_mb`**, its own processor carrying what no card holds beside it (`processor_tails`, #637); processor runs (#532) follow (`trimmed_to_what_it_lifts`); the end weighs its head (#657). A/B `SWARMLLM_CARD_RANGES=0`, `…_FOR=asked`, `…_PROCESSOR_RUNS=0`, `…_CARD_END_WEIGHED=0`, `…_CARD_TAILS=0`.
- **The owner's own download comes first** (`scoring::owners_downloads`, ≤3 h; `owner_first`).

→ `docs/invariants/memory.md` § "`AutoShardManager::would_shed_copy` is the ONE answer"

## A model is admitted against the card as it stands NOW

**`ModelProcessPool::vram_budget_now`** is what `admit_to_gpu` and promotion (`promotion_weighed`) weigh, read live. Promotion: `segment` REQUIRED in `worker_should_return_to_gpu`, a processor-only slice moves for any range (#571); no idle gap. A plan reads the card through `card_budget_for_planning`; never cache a live condition. A/B `SWARMLLM_SPLIT_PROMOTION=whole`, `…_PROMOTION_FLOOR=swarm`.

→ `docs/invariants/memory.md` § "A model is admitted against the card as it stands NOW"

## Single-source-of-truth helpers — Worker memory: graphics, RAM and the KV cache

- `DaemonMsg::ReleaseRequestKv` (a finished request's cache); `ModelProcessPool::reply_channel_closed`; `inference::worker_ipc::worker_error_is_fatal`; `api::process_memory::resident_bytes`.
- `daemon::shard_loader::force_cpu_for`; `daemon::gpu_support::MIN_COMPUTE_CAP` + `local_gpu_is_supported`.
- `model::auto_manage::vram::ADMISSION_KV_CONTEXT`; `ModelProcessPool::footprint_inputs` reads WEIGHTS from the model's header, never this node's shards (#803); `kv_budget::KvLayout` → `KvGrowth` / `KvPrice` is the ONE price of a conversation's caches; memory is planned for `planned_context_length_with`, not the ceiling (#608) (→ `docs/invariants/inference.md` § "A windowed layer is charged as its window").
- `ModelProcessPool::free_vram_for_admission` + `plan_vram_reclaim` (never from a drafter); `should_return_to_gpu` + `worker_should_return_to_gpu` asked in `get_or_spawn`, not on a timer. A/B `SWARMLLM_RECLAIM_HEADROOM=whole`.
- Graphics memory has ONE owner, `ModelProcessPool`; a worker's growth: `WorkerHandle::holds_gpu_memory`.
- `model::auto_manage::storage_budget` / `held_disk_bytes` (shard storage).
- An admitted prompt is RECORDED (`forget_request_bookkeeping`); `kv_budget::admit_prompt` + `PrefixCache::release` make ONE decision per prompt (`SWARMLLM_KV_RESERVE=0`).
- `process_pool::worker_socket_path` (the IPC socket); a new spawn path calls `process_pool::end_with_this_daemon` (#153) and pipes through `logging::forward_worker_output`.

→ `docs/invariants/memory.md` § "Single-source-of-truth helpers — Worker memory: graphics, RAM and the KV cache"
