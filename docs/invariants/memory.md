# Worker memory: graphics, RAM and the KV cache

The evidence behind the rules in `.claude/rules/arch-worker-memory.md`: what each
rule replaced, what it was measured at, and what a change must keep.

Every entry here was paid for. **Read the entry before changing the code it
names** — the rule statement in `architecture.md` is the summary, this is the
reasoning, and several of these describe a fix that looked obviously correct
and was not.

## A process's memory is the largest accounting the platform offers

**`api::process_memory::resident_bytes(pid, sysinfo_bytes)`** is the single
answer to "how much memory is one of our processes holding", and it takes the
maximum of every reading the platform has rather than choosing one.

macOS keeps two and they are not interchangeable: `sysinfo` reports
`pti_resident_size` from `proc_pidinfo`, Activity Monitor reports the memory
footprint (`ri_phys_footprint` from `proc_pid_rusage`), and the two can differ by
orders of magnitude depending on how the pages were obtained. Reported (report
#017, 2026-09-11): a worker holding a 14B showed **13 MB** in the dashboard's
tooltip while Activity Monitor showed ~13 GB and the machine was at 13-15 of
16 GB. The system-wide figure the same endpoint reads was correct throughout —
only the per-process half collapsed.

**The direction is not symmetric and that is why the maximum is right.**
Under-reporting is the observed failure and the one that matters: a bar near zero
on a nearly-full machine tells a user their node is idle when it is the thing
filling their memory. Over-reporting is bounded by the machine's own total, which
the bar is drawn against.

⚠ **The report's stated mechanism is probably backwards** — footprint is the
accounting that EXCLUDES clean file-backed pages, and footprint is what showed
13 GB, so "mmap'd pages invisible to the process figure" predicts the opposite of
what was seen. The fix deliberately does not depend on which is right. Not
testable from Linux; CI's macos-15 job compiles and runs it, and
`this_process_reports_a_footprint_on_macos` fails there if the syscall stops
answering — without it a permanently-failing call would leave the figure silently
equal to the one it exists to correct.

## A finished request releases its conversation cache, wherever it is held

**`DaemonMsg::ReleaseRequestKv`**, sent by
`ModelProcessPool::release_request_kv` at the one place a request finishes, is
how a segment's KV entry is freed. The `Generate` handlers clear their own on
the way out; the FORWARD path had nothing, so what it held stayed charged
against the shared budget until the ten-minute idle sweep.

The daemon's own `kv_cache_store.cleanup_request_id` looks like it covers this
and does not: **the worker's store is a different process's.** That is the whole
defect in one line.

**Unconditional, session or not.** The worker keys entries by REQUEST id —
`session_id` rides along on `IpcGenerate` and nothing in the worker reads it —
so the next turn of a conversation arrives under a new id and could never find
the old entry. What carries a conversation forward is the prefix cache, and its
snapshot is taken before the entry is cleared. The daemon-side skip for
session-keyed requests is about a different store and is left alone.

Measured (report #019, 2026-09-11) on a 16 GB processor-only machine: three
refusals seconds apart, across two different conversations one of which the user
had finished, all reporting the identical `live_mb=2472` — a figure that cannot
move because nothing ever gave anything back.

**A KV-admission refusal is `LocalMemoryUnavailable`, and the class travels as a
flag.** `WorkerMsg::Error::local_memory_refusal` carries it across the IPC
boundary because the wire WORDING is deliberately identical to a peer's memory
refusal (see `SwarmError::LocalMemoryUnavailable`), so
`classify_worker_error` cannot and must not re-derive it from the text —
`reclassify_flattened_error` deliberately never produces this variant. It is the
one local failure the router re-plans, and in the reported case a five-segment
route across peers had been priced one line earlier in the same scheduling pass
and was discarded when the refusal read as final.

## A conversation that is over gives its room to one that is not

(2026-10-08, FUTURE_WORK #235, report #005.) A reply 71 s into a whole-model
hand-off was refused by the peer serving it — "other conversations on this node
are using 330 MB of the 469 MB budget. It fits once they finish" — and, already
streaming, could not be re-planned. Two things made those conversations hold the
room, and neither is the peer's fault:

- **A node serving a SEGMENT is never told the reply finished.** `ReleaseRequestKv`
  (above) is sent by `release_request_kv` to the COORDINATOR's own workers; a peer
  running layers for that request keeps the cache. The section above assumed a
  ten-minute idle sweep would bound it.
- **A worker never ran that sweep.** Its `KvCacheStore` was built with the TTL
  (`--kv-cache-ttl`, 600 s) since the store's first version, and `cleanup_expired`
  was called only on the DAEMON's store (`router/mod.rs`'s cache tick). So every
  segment a node served for another computer stayed in its worker's store for as
  long as that worker lived, and counted as "other conversations" against every
  live one.

Fixed on both sides of the trade. The worker sweeps on its 30 s occupancy tick
(guard `a_workers_kv_store_is_swept_by_the_worker_that_builds_it`, with a planted
self-test). And when a live conversation needs the room — a prompt's admission, a
reply's growth claim — caches silent for `FINISHED_CONVERSATION_AFTER` go first,
before the prefix cache's snapshots (which may yet be reused) and before any
refusal. That figure IS `process_pool::CONVERSATION_GAP_SECS`, the daemon's
reading of "this conversation is over", so the two cannot disagree.

**The trade, stated.** A conversation that was only WAITING that long — a long
prompt pass on a later machine of its chain — loses its cache here and is refused
at its next forward (`forward_lacks_its_conversation`, visibly, never decoded from
nothing). It has shown its reader nothing yet, so the router re-plans it. A reply
refused mid-stream cannot be re-planned at all. vLLM's preemption chooses the same
way: the request that can be recomputed gives way to the one being served.

Tests: `a_finished_conversation_gives_its_room_to_a_live_one` (red with the release
off; controls: a conversation silent for half the gap keeps its cache and the claim
is refused as before, and the claimant's own cache is never released),
`the_ttl_sweep_removes_a_conversation_nobody_released`.

**And the peer is now told (#238).** Each attempt's executor records the peers it
ran segments on — as planned and as it ended, so a stand-in that took a segment
over is included (`SharedState::note_request_peers`). When the REQUEST is over,
`finalize_request` sends each of them the existing `CancelInference` once
(`router::release_request_on_peers`), and the worker drops a cancelled request's
cache in its main loop, between messages (`release_caches_of_cancelled`). It is the
request's end and never an attempt's: a worker skips the next forward of an id it
saw cancelled (60 s), and a router retry reuses the request id — gotcha #749's
shape, which is what placed it. An older peer forgets the conversation and keeps
the cache to its own timers. Tests `a_finished_request_tells_each_of_its_peers_once`,
`a_cancelled_requests_cache_is_released_once` (each red with its half off). Rig
(`~/swarmllm-rig-234/release238.sh`, TinyLlama split over two processor nodes, debug
logs): for each of two requests the coordinator logged `told=1` as it finished and
the peer logged that request's `CancelInference` ~10 ms later, its worker
`request cancelled by daemon`; both replies 200. What
remains: seeing the peer's room before choosing it (#237); a reply whose peer
refuses mid-stream still ends (#236).

**And before the next message it handles (2026-11-25, #501).** "In its main
loop, between messages" was the loop's BOTTOM: after the next message and the
drain behind it. The reader task marks a cancel (`reader_cancelled`) and does
not wake the loop, so an idle worker settled a cancel only when the next message
came, and only after handling it. On a computer serving part of a split, that
next message is usually the coordinator's next request asking up front whether
it fits (#252 (b)). During the README re-timing on 2026-11-25, Australia's card
held one conversation of the 14B's far half. It refused every prose request that
followed another by 130-220 ms ("has room for this conversation in 15 of the 23
layers"), and served the same request 12 s later. Now `model_worker::apply_cancels`
runs before every message the loop handles (the drain's too), and at the bottom
as before. The reader does NOT queue the cancel to wake the loop instead. The
loop would mark the request again after a dropped decode slot had removed its
mark, and a router retry keeps the id (#749), so the retry would be skipped.
Prior art: vLLM's `EngineCore` processes its input queue, aborts included,
before every engine step, and vLLM #29987 aborts cancelled requests before a
step's output.

Rig `split_rig.sh backtoback` (Llama 3.2 3B; B holds the last two parts on the
processor at `RAM_B=1700`, a 719 MB cache budget; two different ~7,000-token
prompts, the second asked the moment the first's reply is back). On v0.3.310, B
weighed q3's question 312 ms after q2's cancel, still counting q2's 420 MB
(`live_tokens=49021`), and refused it. A's re-plan found nothing, and the reply
failed with a 503 ("turned it down"). With the fix, B logged "released a
cancelled request's KV cache … freed_mb=420" and then answered go ahead. That arm
was a debug build, which reads a 7,000-token prompt about 7x slower than a
release, so its replies outlived the 105 s segment wait. The verdict at the
question is what the fix changes. On the published v0.3.311 (an optimised
build, 2026-11-25) the same rig served all three: q2 and q3 answered 200, B
released q2's 420 MB and answered go ahead, A re-planned nothing
(`~/swarmllm-gate/deep/lease1125/b2b/rel311.console`). In the field the same
evening, "Start and finish on this computer" on the 14B (Thailand ↔ Australia)
served every back-to-back prose and code request it was asked, none refused —
on v0.3.310 it had refused them.

**A second cancel of a retried id releases again** (the .311 review): the loop
remembers each cancel MARK it acted on by the moment the mark was made, never by
request id alone (`ReleasedForCancel`). A router retry keeps the id (#749); by id
alone, a retry's own cancel read as the first one, already released, and the
retry's cache waited out the TTL. The usual fix for that shape — a value removed
and put back reads as unchanged, the ABA problem — is a version tag beside the
value; a mark's `Instant` is that tag. Test
`a_second_cancel_of_a_retried_id_releases_its_cache` (red with the id-only
bookkeeping put back).
Guard `a_worker_settles_the_cancels_before_each_message_it_handles` (planted
self-test `the_cancel_order_guard_catches_a_message_handled_before_the_cancels`).

### A cache whose prompt pass ran here waits for its first step (2026-11-12, #448)

The TTL sweep above bounds what nobody released, and measures "nobody" as ten
minutes since the entry's last forward. A split's EARLIER segments are untouched
for as long as every later machine takes to read the prompt, and #430 made the
coordinator wait for that read up to an hour. On this node a Gemma 4 31B with a
4,306-token prompt, split [0,1) here / [1,38) Australia / [38,59) Italy / [59,60)
here, lost [0,1) to the sweep 12.6 min into the peers' 771 s read — the sweep runs
at the worker's next message, which was [59,60)'s forward — and its first step was
refused (`forward_lacks_its_conversation`, correctly: the alternative is an answer
from nothing). The re-plan read it again and lost it again. So a prompt pass marks
its request (`note_forward_ran`, sequence 0, after the pass's clear; any later step
ends it), and the sweep keeps such a request's caches and bookkeeping up to
`PROMPT_PASS_HOLD`, defined AS the coordinator's ceiling
(`MEASURED_FIRST_TOKEN_MAX`) so the two cannot drift apart. Pressure still
releases it after `FINISHED_CONVERSATION_AFTER`, as before (#448 (a)).

The worker's hold is half of it. Reading the daemon's unload path after it (an
agent's trace, then the code) found the other half: the idle unload judges a model
by `effective_idle_secs` and skips only what `models_with_inflight_requests` names,
and `in_use` stops naming a remote coordinator's conversation 120 s after its last
forward — a figure chosen because "its coordinator abandons a decode step long
before two minutes" (§ "Why a conversation stops counting after two minutes"),
which #430's hour-long wait for a prompt read made untrue. So a segment silent
past 300 s while later machines read was unloaded, cache and all, and the reply
failed at its first word (`forward_lacks_its_conversation`) — on a card peer, the
same shape as the sweep. `WorkerHandle::note_forward_sent` now marks a prompt pass
as the daemon SENDS it (both forward paths; a step, `forget_conversation` or
`PROMPT_PASS_HOLD` ends it), and `try_idle_vram_unload` keeps every model in
`models_awaiting_a_first_step`. Not `in_use`: the two minutes stay what a reclaim
for another model reads, so a leaked hold cannot refuse the owner's own request
for an hour — the line the worker's pressure release draws too. Petals bounds a
session's server-side cache by a wait per step and one per session and reports
free cache for routing; vLLM frees a running request's blocks on finish, abort or
preemption under pressure, never on idle time. Tests
`a_prompt_pass_awaits_its_first_step_until_a_step_or_a_release`,
`a_segment_whose_prompt_pass_awaits_its_first_step_is_not_unloaded_as_idle`
(control: an hour-silent worker with nothing awaited is unloaded; fails with the
unload's check removed).

The third attempt met a second defect: a router re-plan (and a continuation)
keeps the REQUEST id, and the caches are keyed by it, so the previous attempt's
cache was still on the Italian peer when it was asked again — and its question
(`Admitting::OnlyWeigh`) weighed it as "other conversations", which the release
rule spares (`keep` is the asker). The pass's first piece would have cleared it.
The question reaches the worker under a FRESH correlation id (security review
2026-10-18: the worker routes answers by id), so it now also NAMES the request it
weighs for — `IpcAdmitPrompt::weighs_for`, from `PromptAdmissionAsk::request_id`
through `weigh_peer_prompt`'s required `for_request` — and `admit_prompt_in`, for
`OnlyWeigh` only, takes off `bytes_a_prompt_pass_replaces`: the entries the clear
removes, matched by the clear's own predicate (`a_prompt_pass_clears`), and what
the request's own claim still owes. The named id keys, holds and records nothing;
a route member could learn from it only how much of that request this node holds,
which it already knows from the activations it handles. Only the question: this
node's own forward admits after its first piece's clear and its up-front admission
clears first (`cleanup_request_id`), so there is nothing to take off, and a
whole-model generate or a drafter may go on from the cache it holds (the first cut
took it off for every admission; review 2026-11-12 found the question — the path
that refused — never named the request, so it took off nothing). vLLM's recompute
frees a preempted sequence's blocks before it is scheduled again; Petals holds a
session's state for a fixed 5-min `step_timeout`. Tests
`a_cache_whose_prompt_pass_waits_for_the_chain_outlives_the_ttl` (controls: a
request that stepped, one never noted, the hold's own limit, a release),
`a_prompt_pass_replaces_its_own_earlier_caches_and_claim`,
`a_peers_question_for_a_replanned_prompt_leaves_out_that_requests_earlier_cache`
(through the worker's handler; controls: no request named, another request's
cache, and the up-front admission's own clear) and
`a_peers_question_names_its_request_but_is_answered_by_a_fresh_id`; both fail with
the naming turned off.

The hold made one failure longer (#448 (d), delta review of the daemon half): a
coordinator that sleeps, crashes or loses its network mid-pass sends no cancel
(`release_request_on_peers` is a best-effort `try_send`, and nothing on a peer's
disconnect ends the forwards it sent), so its pass kept each segment's cache and a
waiting segment's loaded model for the whole hour instead of the old five to ten
minutes. The beat that says a party is still there is its CONNECTION to this node.
(The first write-up said otherwise — a quiet link closes after
`IDLE_CONNECTION_TIMEOUT_SECS` (120 s) unless gossipsub keeps a mesh peer's, so the
peer registry, refreshed by `HealthPing` gossip, would be the beat — and the
pre-release review of 2026-11-12 found both halves wrong: the network manager drops a
registry entry with its last connection (`connections.rs`, keeping only a relayed
origin's and a computer's in one of THIS node's pipelines), and a connected pair is
never quiet: every node gossips a `HealthPing` each round and every CONNECTED
computer answers it with a direct `HealthPong` over request-response
(`dispatch/mod.rs`'s `HealthPing` arm), which resets the idle timeout both ways; a
connection that closes anyway is redialled. So `still_in_the_swarm` is in practice
the connected set, and a computer two hops away is not on record at all.) So each waiting pass records its parties
(`PassParties`: the network layer's authenticated sender and the coordinator it
names — naming an absent one releases only the namer's pass), and the idle tick,
before the unload, releases a pass whose party was SEEN since the pass began and
has since been out of
`SharedState::still_in_the_swarm` (this node, a connected computer, or one in the
registry) for `PASS_PARTY_GONE_AFTER` — 300 s, the idle unload's own default,
counted from the first tick that finds it gone and restarted when it is seen again
— through `release_request_kv`, which ends the worker's hold too. A lease renewed
by its holder's heartbeat and ended by its silence after a grace: Chubby's session
KeepAlives, etcd's `LeaseKeepAlive`, Kubernetes' node lease (KEP-589, the same
reasoning `health::monitor` already cites for the capability's repeat). Only a party SEEN since the pass began can leave (`a_party_left`, the review of
this change): a later hop of a chain may never have the coordinator on record — a
gossiped capability installs only into an entry that exists (§ the swarm-use gate's
`NotHeardFrom`) — so its absence proves nothing, and that pass is watched by its
sender alone. The SENDER starts seen, and so does a coordinator that is the sender
(`AwaitedPass::seen_at_arrival`): it has just delivered the pass over an
authenticated connection, as a lease is granted to a live holder. The first cut left
that to the first idle tick, and the vanished-coordinator rig (`~/rig448/rig448d.sh`,
run4, 2026-11-12) showed the hole: the coordinator, killed 0.2 s after its pass
reached the middle segment, left the registry before any tick (every 30 s) saw it,
so the pass was never released (0 releases, 0 unloads in 13 min). Tests
`a_prompt_pass_whose_sender_or_coordinator_left_is_released` (the count's start, its
restart, the sender alone, a coordinator never seen, a pass naming nobody, and the
release forgetting the conversation as a cancel does),
`a_passes_parties_are_its_authenticated_sender_and_the_coordinator_it_names`,
`still_in_the_swarm_is_this_node_a_connected_computer_or_one_in_the_registry`.

From the rules file (moved 2026-11-29):

**`KvCacheStore::release_finished_conversations`** runs before a prompt is refused (`ensure_room_for_prompt`) and before a growth claim (`claim_room`, `claimant` REQUIRED): caches silent for `FINISHED_CONVERSATION_AFTER` (= `process_pool::CONVERSATION_GAP_SECS`) go first; a segment served for another computer is never released by its coordinator. The worker runs `cleanup_expired` on its 30 s tick (guard `a_workers_kv_store_is_swept_by_the_worker_that_builds_it`). At a REQUEST's end (never an attempt's, #749) the coordinator tells every peer (`router::release_request_on_peers`, `CancelInference`); a worker drops a cancelled request's cache (`release_caches_of_cancelled`, #238) **BEFORE the next message it handles** (`model_worker::apply_cancels`, #501: the next one is often that coordinator's next question about room; guard `a_worker_settles_the_cancels_before_each_message_it_handles`).

- **A cache whose prompt pass ran here is held past the TTL until its first step** (#448: `note_forward_ran`), up to `kv_cache::PROMPT_PASS_HOLD` = `remote_generate::MEASURED_FIRST_TOKEN_MAX` (one figure).


## `inference::worker_ipc::worker_error_is_fatal`

(R146) — the single
source of truth for "did this worker error destroy the worker's device
state, or just this request?". Used by the worker to stamp
`WorkerMsg::Error.fatal` AND by the daemon's
`ModelProcessPool::classify_worker_error` to re-derive the verdict from
the message text (the field is `#[serde(default)]`, so a worker binary
older than the field always reports `false`). A `true` verdict evicts
the worker from the pool, which drops the last `Arc<WorkerHandle>` and
lets `Drop` kill the child — the only thing that actually returns VRAM
to the OS. New fatal-error classes go in the pattern list, not into a
caller-side special case; divergence between the two sides means a
stranded worker holding its whole allocation for the daemon's lifetime.
Lean inclusive: a needless respawn costs one model reload.

## `daemon::shard_loader::force_cpu_for`

(R146) — the single mapping
from `inference.gpu_layers` (`-1` auto / `0` CPU only / `>0` GPU) to the
loader's `force_cpu` flag. Every device-placement decision goes through
it: `ModelProcessPool::effective_gpu_layers` → `--gpu-layers` spawn arg
→ `model_worker::set_worker_force_cpu` → `ShardLoadParams.force_cpu` /
`SplitModel::load_from_gguf(force_cpu)`. Do NOT re-derive placement by
calling `Device::cuda_if_available` directly in a new load path — that
is exactly how `gpu_layers` came to be silently ignored for every
sharded model. Partial offload is not expressible (see
`docs/FUTURE_WORK.md`); a fractional value logs a warning rather than
being quietly rounded.

## `daemon::gpu_support::MIN_COMPUTE_CAP` + `local_gpu_is_supported`

(2026-08-07) — the single answer to "can this card run OUR kernels?".
`MIN_COMPUTE_CAP` is a property of the BUILD and MUST equal
`CUDA_COMPUTE_CAP` in `release.yml` / `cache-warm.yml` / `ci.yml`;
`compute_cap_matches_release_workflow` fails the build if they drift, and
`flash_attn_and_the_compute_cap_floor_agree` ties the floor to the feature
in BOTH directions (8.0 is only worth paying for because of flash-attn).
Do NOT ask `Device::cuda_if_available` whether the GPU is usable — it
SUCCEEDS on a pre-Ampere card and only module load fails, per request, so
the node starts cleanly, logs "GPU detected", advertises itself to the
swarm as a GPU node, and then fails everything with
`CUDA_ERROR_NO_BINARY_FOR_GPU`. An unreadable capability is **unknown,
never unsupported**: sending a working card to the CPU because nvidia-smi
misbehaved is a worse bug than the one this prevents. Enforcement is at
`ModelProcessPool::effective_gpu_layers` (the same choke point as
`gpu_layers` and OOM CPU-pinning), with
`worker_ipc::permanent_gpu_failure` as the backstop for when the probe
returned unknown.

## `model::auto_manage::vram::ADMISSION_KV_CONTEXT`

(2026-08-18; CPU since
2026-08-21) — the context length admission charges KV cache for, on either device,
whatever the user configured.
**Admission may charge less than the worst case exactly where a runtime check
catches the difference, and nowhere else.** Both workers now have one:
`kv_budget::claim_exceeds_headroom` in `forward_inner_impl`, a 503 that re-routes.
The GPU worker derives its budget from free VRAM at load; the CPU worker is HANDED
its budget by the daemon at spawn (`--kv-budget-bytes` →
`inference::split::CPU_KV_BUDGET_BYTES`, computed by
`ModelProcessPool::record_cpu_kv_budget` as the typical-context charge plus the RAM
budget still uncommitted at admission), because only the daemon knows what else is
resident. **`ModelProcessPool::charges_ram` decides whether a spawn is charged against
RAM at all** — going to the CPU, OR no GPU detected, OR a build without CUDA. The
first alone missed every CPU-only node: with no GPU there is no VRAM budget,
`admit_to_gpu` admits everything, and the model landed in RAM uncharged and
un-budgeted. It changes charging, never placement — the worker still falls back
to the CPU on its own, so a working card whose probe failed is not sent to the CPU
by it (unreadable is unknown, not absent). Until 2026-08-21 the CPU had no guard, so `estimate_worker_ram_mb` priced
the WHOLE ceiling — correct for the mechanism that existed, and what turned a 2.3 GB
phi-3.5 into a "needs 27125 MB" refusal at a 32k override (external report; MHA,
0.75 MB/token). **Do not remove one side without the other**: admission at a typical
context with no runtime guard means swapping, which degrades every request on the
machine; a guard with ceiling-priced admission means refusing models that fit.
`a_cpu_refusal_itemises_weights_kv_and_context` pins that the same model is now
admitted and that the old ceiling figure is still what `resident_footprint` reports
when asked for it.
**The RAM budget itself is a LIVE snapshot, never a startup figure**:
`vram::ram_budget_now` → `RamBudget { cap_mb (from `cfg()`), live_headroom_mb
(max(70% of available NOW, total/4)) }`, installed into the pool as a provider
closure (`set_ram_budget_provider`, `Weak<SharedState>`) and asked at EVERY
admission, by `free_ram_for_admission`'s retry loop, and by `record_cpu_kv_budget`.
The clamp used to be folded into the cap once at startup, so a daemon restarted
while memory was busy carried the smaller figure for life — the same
`max_ram_mb = 18000` answered "budget allows 13370 MB" one day and "10500 MB" the
next with 14773 MB actually free (external report, gotcha #362). The refusal names
whichever limit applied (`RamBudget::limiting_figure`). `set_ram_budget_mb` is the
no-provider fallback (tests) and the startup log figure; do not read it for a
decision.
Why it exists: `inference.max_seq_len_override` is the only way to hold an agentic
client's system prompt (~5000 tokens of tool schema before the user speaks), and
raising it used to raise this charge in step, so the model stopped fitting the card
and was loaded on the CPU — measured at 396 s of prompt processing and a thermal
warning (external report 2026-08-17). Pre-paying at load bought nothing the runtime
check was not already enforcing.
**Deliberately NOT `DEFAULT_MAX_SEQ_LEN`.** That is a product default and moves with
the audience — it went 4096 → 8192 the same day, and 8192 → 65,536 on 2026-12-14
(#604: OpenClaw's first turn is 6-40K tokens; the decoupling here is what let it move
without re-pricing any admission) — while this is a statement about a typical working
conversation. Tying them would mean raising the default silently re-broke the case above. `raising_the_context_no_longer_costs_a_model_its_place_on_the_gpu`
and `the_cap_is_inert_at_the_context_it_was_derived_from` pin both halves.
**The other planners follow the same split (#608, 2026-12-15).** #604 raised the ceiling on this decoupling, but
two planners still charged the ceiling as one conversation's room: a card split's cache
(`process_pool::card_kv_bytes_of_split`, every card placement's KV term) and the room a drafter must leave beside
its model (`sibling_keeps_at_least`, the block drafter's `fits_beside_one_conversation`). The first cut's release
check measured the cost in one sitting against the release before: the 7B lost its sibling drafter (half of
65,536 is 1,792 MB beside it, more than the card's 1,700 MB budget; 76-77 tok/s against 86-89), the 14B kept 17 of
48 layers on an 8 GB card where it kept 26 (9.4-10.7 against 14.2-14.6), and the 30B-A3B left 32 layers to the
processor where all 48 had stayed on the card with their experts in RAM (23.1-23.5 against 31.6).
`split::planned_context_length_with` is now the one answer to what memory is PLANNED for: `PLANNED_CONTEXT` (the
8,192 the ceiling was) unless the user set a ceiling, which is planned for whole, as before. Carried as
`VramFootprintInputs::planned_context` and `SplitModel::planned_seq_len`; a long prompt's own placement
(`fit_whole_placement_to_the_load`, `KvCharge::LongPrompt`) still plans for its positions, and a split now does too:
`split_geometry` plans a remembered long prompt (`long_prompt_room_now`), a split spawn records `room_sized_for`, and
`make_room_for_a_longer_prompt` reloads a split only for a prompt longer than its planned context (Ollama's reload on a
changed `num_ctx`; llama.cpp's fit lowers an automatic context, never a user-set one). Guards:
`memory_is_planned_for_the_old_default_not_the_ceiling`, `a_higher_ceiling_leaves_a_splits_layers_on_the_card`,
`a_split_reloads_with_room_for_a_prompt_longer_than_it_planned`.

## `ModelProcessPool::free_vram_for_admission` + `plan_vram_reclaim`

(2026-08-25)
— reclaim graphics memory from models nothing is using rather than demoting the
requested one to the processor. Called from the admission-refusal branch in
`get_or_spawn`, BEFORE the CPU fallback is taken. **The exact sibling of
`free_ram_for_admission`**, which has done reclaim-then-retry for the RAM budget
since v0.3.111; the GPU side simply never had it, so a model that happened to
load first kept the card for as long as it stayed resident and everything asked
for afterwards ran on the CPU (gotcha #388).
**Why the pre-existing LRU eviction did not cover it**: `evict_split_models_lru`
frees against `estimate_vram_from_shard_dir` (shard bytes × layer fraction —
weights ONLY) while `admit_to_gpu` weighs `estimate_gpu_footprint_mb` (weights +
KV at `ADMISSION_KV_CONTEXT`). Two estimates of one quantity, and the SMALLER one
decides how much to free — so eviction reaches its own stop condition while
admission is still short, every time. Measured live: eviction freed 1202 MB, then
admission refused against a 2449 MB shortfall and the model loaded on the CPU at
~7 tok/s with the card at 12%.
**Neither timer can do this job.** `try_idle_vram_unload` runs on its own
30 s clock (`IDLE_UNLOAD_CHECK_EVERY`), so it cannot act on the request arriving
*now*, and an idle model keeps its memory for the whole `idle_unload_secs`
window. (Until 2026-11-02 a deliberate hold — pin, lock, privacy setting — kept
it up to an hour, and until field report #035, 2026-10-12, regional demand
bought the same reprieve — precisely a popular 8B.)
Three properties a change here must keep. **Plan before destroying**: the whole
plan is costed first and abandoned whole if it cannot succeed, because unloading
models and still not fitting costs a cold start and buys nothing. The RAM sibling
may unload opportunistically — its alternative is failing the request outright;
here the alternative is a slower answer, so a wasted eviction is a real
regression. **An idle floor** (`VRAM_MAKE_ROOM_MIN_IDLE_SECS`): two models
alternating faster than they load would otherwise evict each other on every
request; below the floor the previous behaviour is kept, so this can only improve
placement. **LRU by real idle time, not residency**: `spawned_at` cannot tell a
worker answering steadily for an hour from one loaded an hour ago and never used
since, so `WorkerHandle::last_used` is stamped in `register_response` — the ONE
place every execution path (local, distributed, peer-served) passes through.
**Do not "correct" the estimate.** 6033 MB charged against a measured
`vram_after_load_mb=4853` is not a 24% over-charge; the difference is the KV
headroom doing its job, and trusting the measured figure would admit a model and
then OOM it.

**The floor is waived for the peer that was the model's only recent user** (#553, 2026-12-05). The floor
protects one asker's model in steady use from ANOTHER's request; a single peer switching models (asks X, then Y
2 s later) met it against its own idle X, and Y loaded on the processor — rig `peer_promotion_rig.sh switch`
(3070 Laptop, Qwen2.5-Coder-7B ↔ Llama 3.1 8B, card budget for one): Y's first ask 15.2 s at 8 tok/s, against 3.0 s
with the floor at 0; with the waiver, same binary (`~/swarmllm-gate/switch553/ab1/`): 4.6 s at 57 tok/s against 15.3 s
at 8.5 with it kept, six alternating asks 22.3 s against 36.6 s (X reloads at each switch back, 3.1-4.5 s against
1.3-1.5 s — the floor's cost, outweighed here); on Australia's 3060 the switch's first token took 31-49 s (Qwen3-14B, the 27B, Qwen3-30B-A3B,
Gemma 4 26B-A4B). Now `vram_reclaim_eligible` also admits a candidate whose
`WorkerHandle::used_lately_only_by(asking)` holds: every use inside the floor's window is the new request's own
asker. One other user inside the window — a second peer, the owner, a hop that proved no asker — keeps the floor
for everyone, so a peer's small request after another's conversation cannot make itself the last user and take
the card (a per-worker `recent_users` record, ≤ `RECENT_USERS_KEPT`, stamped with `last_used` in `mark_used_now`).
**The asker is only ever the AUTHENTICATED sender** (`Requester::from_peer`): the hand-off's `sender_peer_bytes`,
the split forward's `asked_by_itself` (the sender only when the body names no other coordinator — a chain's later hop
proves no asker), the load-ahead's `PromptAdmissionAsk` sender; never `requester_node_id`, a body field. Every other
path builds `Requester::Swarm(None)`, which keeps the floor. **And the waiver weighs what it evicts**
(`reloads_cheaply_beside`): only a victim at most `WAIVER_VICTIM_RATIO` (2) times the placed model's whole card
footprint (`estimated_gpu_mb`; unknown keeps the floor) — so an agent's small helper model beside its 70B runs on the
processor, where a small model is quick, rather than evicting a share whose reload takes minutes on every turn. A
size proxy until a reload is priced from measured load rates. The planner's ceilings and the reclaim read the one
predicate through `vram_reclaim_candidates`, so they agree. Prior art: Ollama unloads an idle runner as soon as a new
model needs its memory (`server/sched.go` `findRunnerToUnload`, no idle floor) and llama-swap swaps at once — both
single-tenant; the floor stays for a node several peers share. A/B `SWARMLLM_FLOOR_FOR_THE_SAME_ASKER=keep`; tests
`a_peer_that_switches_models_takes_its_own_last_models_card` (red with the waiver kept, and red with the size rule
off), `only_a_worker_used_by_the_asker_alone_waives_the_floor`.

**And for the owner's own switch** (2027-01-01). The waiver was written for peers and answered `false` for the owner, so
the person at the computer met the floor against their own last model: Mistral 7B asked 0.1 s after Llama 3.1 8B's
reply, 8 GB card, was placed 5 of 32 layers beside the idle 8B (69 MB left of the budget) and wrote its first answer
at 8-10 tok/s in 18 s; the NEXT question freed the 8B, loaded it again and wrote at 70 (`~/swarmllm-gate/n0101/tablehome-b/`).
`used_lately_only_by(Owner)` is now true wherever the owner used the model inside the floor, a peer's use beside it or
not, since no peer's use holds the card from the owner (#483); the size rule (`reloads_cheaply_beside`) is the same, so
an agent's small helper still runs on the processor beside its large model. A model the owner has NOT asked yet keeps
the floor: it may be loading for a question on its way. Prior art: llama.cpp's own router unloads the least recently
used model at once and spares the same two, one mid-reply and one still coming up (`server-models.cpp` `pick_victim`).
Measured the same day, one binary, two arms each (`~/swarmllm-gate/n0101/swap.sh`, 8 GB card, the 8B and Mistral 7B asked in turn, three
times each, 0.1 s apart): 22 and 23 s for the six answers against 45 and 47; Mistral at 65-70 tok/s against 10-12. The
cost is the way back: the 8B's first word after 1.6-1.7 s, a reload, where it had kept the card and answered in 0.2.
Same A/B; test `the_owners_next_model_takes_the_card_of_the_one_that_just_answered`.

**Before the owner's request is refused, the floor falls** (#827, 2026-12-30). The floor weighs a slower answer
against a reload; where the machine's memory has no room for the rest of the model either, the other answer is none.
Windows 11, 8 GB card, ~6 GB of memory free: Qwen2.5 14B asked 15 ms after Mistral 7B's reply was placed 4 of 48
layers on the card beside the idle 7B, needed 7,518 MB of memory, had 4,130, and ended in a 503 — 12 to 26 s later,
since #575's start-up wait ran first; asked again it took the 7B's 5,017 MB and answered. v0.3.368 does the same
(`~/swarmllm-gate/n1230/win/{gpu,gpuold}.out`). `ModelProcessPool::free_vram_before_refusing` is asked where
`get_or_spawn_once` would return `LocalMemoryUnavailable`, frees the card and sends the spawn round again. What it
must keep: the OWNER's request only (a peer asks its next holder; it never takes a model used here seconds ago);
never a busy worker, never a drafter a split must keep; and nothing is unloaded unless the model then loads — whole,
or split with a processor share the machine has the memory for. Prior art as above: Ollama and llama-swap have no
floor at all. A/B `SWARMLLM_FLOOR_BEFORE_REFUSING=keep`; test
`the_owners_switch_takes_an_idle_card_before_it_is_refused`. Since the owner's own switch waives the floor (above),
what is left for this step is a small model asked after a much larger one.

### A split takes idle models' card memory too (2026-10-26, #355)

"Plan before destroying" was written when a model that did not fit went to the
processor whatever was freed, so the plan frees nothing unless the model then
fits WHOLE. Card/processor splits (#265 and the spawn's `partial_gpu_layers`)
made that reason stale: a split's card share grows with every layer's worth
freed, and each layer moved to the card runs several times faster for every
token. Field, 2026-10-25 15:53:36: the 70B's spawn placed "its first 6 of 19
layers" on the card while gemma-2-2b-it — last used at 15:24:41, 29 minutes idle
— held 2,367 MB of it, about four of the 70B's layers. Gemma was unloaded three
minutes later only because an unrelated growth range then fit whole.

`plan_vram_reclaim_for_split` asks the split's own question: the same
candidates, predicate (`vram_reclaim_eligible`: idle floor, never busy) and
order (most idle first), freeing a prefix only as far as reclaiming every
eligible model would put more layers on the card, and nothing when none adds a
layer. The spawn's split branch (`spawn_split_on_card`) and growth's split rung
(`growth_split`, before `charge_segment_as_split`) each pass their own split as
`on_card_with(extra_mb)`, so what is freed is measured in the placement the
loader makes. The planners of a split — `card_share_for_planning`,
`fresh_run_layers_for_planning`, `fresh_spawn_machine_mb`, `planning_on_card` —
read `split_budget_for_planning` (planning budget + `idle_vram_reclaimable_mb`),
a ceiling as #125's is. Ollama does the same: a load that does not fit whole
beside the others `needEvict`s, `findRunnerToUnload` taking an idle runner
first, before it settles for a partial offload (`server/sched.go`).
"Plan before destroying" still holds, in the split's own unit: a model whose
memory adds no layer stays loaded.

**A drafter is never a split's** (`split_reclaim_eligible`,
`WorkerHandle::drafts_for_another_model`, set by `ModelProcessPool::draft`).
Found reading the path before commit, gotcha #747's shape the other way round:
the 70B's own drafter (Llama 3.1 8B, three times its speed, #351) sits idle on
the card between conversations, and the split would have unloaded it for about
four layers; reloaded as a guest it gets only the memory standing free — none,
beside a split that fills the card. The whole-model reclaim is unchanged.

**Except for a whole placement of the one model it guesses for (2026-11-11,
#442).** Field report v0.3.280, its run on v0.3.278: request 1 of Qwen2.5-14B
went to a peer with the 3B drafter (2,137 MB) on this node's 12 GB card;
request 2 placed the 14B here, and the split's reclaim, keeping the drafter,
put 10 of 48 layers on the card (5.4-5.6 tok/s, slower than the peer route).
The drafter left five minutes later; the 14B kept its 10/48 for 17 more
requests, as promotion waits for a quiet worker (#93). A whole model here is a
local generation (`try_local_generate_fastpath` → `ModelProcessPool::generate`),
which no engine drafter guesses for — that is a split route's
(`try_dsd_distributed`, the requester's guesses for a led split) — so the
drafter protected nothing. `split_reclaim_eligible` now takes a `SplitFor`:
`Whole` where the ranges placed cover every layer (`ModelProcessPool::split_for`
— the spawn's segment, a growth's held ranges plus the new one), and then a
drafter that has guessed ONLY for that model (`WorkerHandle::guesses_only_for`,
recorded by `draft`'s `beside`) may go like any idle model. #972's case — the
70B's segment beside its own drafter — is a `Part` and keeps it, as does a
drafter that has guessed for another model too. The planner reads the same
predicate (`split_budget_for_planning(model, SplitFor)`): the whole run in
`fresh_run_layers_for_planning` and a fresh spawn's run; the share priced for
any range (`card_share_for_planning`) stays a `Part`, which can only price a
whole run's card short, never long. Prior art: llama.cpp's server and vLLM
load a drafter with its target and free it with it. Tests
`a_whole_placement_takes_the_card_from_a_drafter_of_that_model_alone` (pure),
`a_spawn_split_unloads_an_idle_model_that_adds_card_layers` (cases
`drafter-of-it` taken whole, kept for a part and when it guessed for another
model too) and `a_whole_run_is_planned_with_the_card_a_drafter_of_it_alone_gives`
— all three red with the exception switched off (2026-11-11).

**And the keep is for a split of a model it guesses for, never another's
(2026-12-10, #570).** #355's drafter was the 70B's own, kept from the 70B's
split; the predicate kept EVERY drafter from every split. On this laptop's 8 GB
card the 70B's Llama 3.1 8B outlived the 70B's last request (15:01:08) and the
Qwen3.8-27B asked a second later placed every layer it was given here on the
processor ("Not enough GPU memory budget … committed_mb=6753 budget_mb=6621",
`force_cpu=true`) — the 27B gains nothing from a 70B's drafter. A drafter that
has never guessed for the model placed (`VramReclaimCandidate::guesses_for_the_placed`,
`WorkerHandle::has_guessed_for`) now goes as any idle model goes, by
`vram_reclaim_eligible` — never in use, never inside the floor; one of the
model placed keeps #355's rule, #442's exception unchanged. The planner reads
the same predicate. Prior art: llama.cpp's server frees its draft model with
its target (`server_context_impl::destroy`, on idle sleep) and its router
evicts an idle model's whole process, draft included, for another model's
request (`server-models.cpp`, "evicting idle LRU"). That first 27B spawn was
held off the card by the drafter's conversation hold as well (the 70B request
had ended a second before) — #570 decides only once that hold has lapsed.
Tests `a_split_of_another_model_takes_the_card_from_an_idle_drafter` (pure),
`a_spawn_split_unloads_an_idle_model_that_adds_card_layers` (cases
`drafter-of-another`, `drafter-of-another-part`); A/B `SWARMLLM_DRAFTER_GIVES_WAY=0`.

Tests: `a_split_takes_idle_models_card_memory_as_far_as_it_adds_layers`,
`nothing_is_unloaded_for_a_split_it_would_not_widen` (pure);
`a_plan_counts_the_card_an_idle_model_gives_a_split`,
`a_spawn_split_unloads_an_idle_model_that_adds_card_layers` (controls: in use,
a drafter); `a_split_worker_grows_onto_the_card_an_idle_model_gives_back`. Each
red with its fix off (the planner's budget, the growth rung, the drafter rule,
separately). The spawn branch's wiring in `get_or_spawn` needs a real worker
and is checked on the card, not by a unit test.

**On the card** (2026-10-26 13:41Z, CUDA build of `25d94f53` as the live node,
`~/swarmllm-70b/verify355.sh`): Gemma-2-2B loaded on the card (1,781 MB) and left
idle 2.5 min, then Llama 3.3 70B asked across this node and AU (plan here 0-21):
"Freeing graphics memory from an idle model so more of the requested one runs on
the GPU … reclaimed_mb=2367", then "placing its first 10 of 21 layers there" —
against 6 of 19 beside the same idle Gemma on 10-25. Reply correct, 1.22 tokens/s.

## `should_return_to_gpu` + `ModelProcessPool::worker_should_return_to_gpu`

(2026-08-27) — the single answer to "is this resident worker still in the right
place?", asked on the request path in `get_or_spawn` rather than on a timer.
**A pin that clears buys nothing while the worker it produced is still running.**
A momentarily-full card demotes a model and pins it; `unload_model` lifts the pin
when a GPU tenant goes away and logs `clearing CPU pins`; and `get_or_spawn`'s
fast path then returned the processor worker regardless of device. `clear_cpu_pin`
is documented as letting "the next worker spawn" use the card, and there is no
next spawn — the worker survives until `idle_unload_secs` (15 min) of *no requests
at all*, which someone actively using the model never reaches. Reported by an
external tester: gemma-2-2b-it re-requested against a card at 653 of 6141 MB
reused its processor worker (gotcha #401).
**The decision reads the WORKER, not the model.**
`WorkerHandle::placed_on_cpu_because` records why the process actually went to
the processor, at the moment it was spawned; `cpu_reason` (and so
`effective_gpu_layers`) answers for a spawn happening *now*, off the pin that is
exactly the thing being cleared. **A running worker is a fact; `cpu_reason` is a
prediction**, and they differ precisely in the window this change creates. Three
callers were asking the prediction about a resident worker and are now corrected
to the fact: `unload_model` (whether killing this worker freed graphics memory —
a model on its way back to the card would have lifted every other model's pin on
the strength of memory it never held), `cpu_placement_reason` (the dashboard's
"why is this not on my GPU?" — which would have dropped its explanation from a
model still on the processor, and explained a model happily on the card as "you
configured CPU-only"), and `would_fit_on_gpu`'s already-charged short-circuit,
which would otherwise have re-created the 2026-08-18 contradiction its own
comment describes. **A new caller asking about a model that has a worker should
ask the worker — a LIVE one.** `ModelProcessPool::live_worker` is that
accessor. The reader task marks a worker dead the instant its socket closes
and leaves it in the map for whoever notices to retire, so a bare
`workers.get` can hand back a corpse, and a corpse's placement describes a
process that no longer exists while the prediction for the next spawn is
available and correct. On the request path the same gap cost one request per
worker death: `get_or_spawn` returned the dead handle, the caller's own
liveness check failed with `worker is dead`, and only the NEXT request — which
found the map cleaned — succeeded (gotcha #475). It now retires the corpse and
spawns, in both places a resident worker is handed back, since one can die
between them.
`WorkerHandle::gpu_estimate_mb` caches what admission priced the model at,
because `estimate_gpu_footprint_mb` re-reads `gguf_header.bin` and scans the
model directory: fine once per spawn, not fine once per request.
Four guards, three carried over from `plan_vram_reclaim` because this destroys
something that works. Only a worker THIS NODE demoted (on a machine with no card
`cpu_placed` is false, and there is nowhere to promote to). The demotion must have
stopped applying — of `cpu_reason`'s three causes only the OOM pin ever clears, so
this fires on the event that lifted it rather than polling. Never a busy worker,
and not one used inside `VRAM_MAKE_ROOM_MIN_IDLE_SECS`, because unloading kills
the subprocess and the idle floor makes the race window empty rather than merely
unlikely (the residual — a model under continuous load waits for a gap — is in
`docs/FUTURE_WORK.md`). And **cost the move before making it**: an unreadable
footprint or an unset budget is not evidence, and leaves the model where it is.
`admit_to_gpu` treats the same gap as "do not judge" and lets a spawn through;
the question here is whether to destroy something working, and the answer on no
information is no.
**The outcome is announced after admission, not before it.** The retirement logs
what it is doing; the user-facing `model_gpu_restored` event is emitted only once
the worker is on the card, because admission prices the model again and has the
last word — the same correction `admit_to_gpu`'s refusal log already carries.

## A worker's growth is weighed by the budget its spawn charged

(2026-09-13, report #030, gotcha #586.)
**`WorkerHandle::holds_gpu_memory` is the single answer to "does this worker's
memory come out of the graphics budget or the system-RAM one?"**, and it reads
`charged_against_ram` — what `charges_ram` decided at spawn — never
`placed_on_cpu_because`.

**Why the two are not interchangeable.** `placed_on_cpu_because` records why a
model was *demoted*, for the user and the dashboard. On a machine with no
graphics card nothing was demoted — there is nowhere to demote to — so it reads
`None`, exactly as it does for a worker holding a card. `charges_ram` is the
other question, "who pays", and it knows the two cases `cpu_reason` cannot see:
*no card detected* and *this build has no CUDA*.

**What it replaced.** `charge_additional_segment` re-derived `on_gpu =
handle.placed_on_cpu_because.is_none()`, so on every GPU-less node each later
layer-range growth of a live worker was weighed by `admit_to_gpu` — which
returns `true` unconditionally when `vram_budget_mb` is 0, as it is on a
machine with no card. The delta was also priced with the VRAM estimator and
subsumed ranges released from the VRAM map. Only a worker's FIRST admission
ever met the real anti-swap check.

**Measured.** A 16 GB CPU-only Mac mini on v0.3.177: the 14B's spawn was weighed
honestly (`estimated_mb=470 cap_mb=13107 available_mb=12092
live_headroom_mb=8400`), then four growths — `delta_mb=6090`, `2730`, `2520`,
`210`, ≈ 11.5 GB — were each logged `on_gpu=true` and admitted without a check.
`grep -c "admitting model to system RAM"` over the whole run returned 3, one per
model spawned. No refusal line anywhere; the machine swapped.

**What a change must keep.**

- **Growth is the common case, not the rare one.** A swarm node's coverage is
  reassigned by scheduling, failover and re-plans. A gate that only runs on the
  create path is a gate that mostly does not run — the same lesson the KV grant
  learned as gotcha #440, recorded in this very function's own comment ("the
  bound lives with the worker … reconciles at every decision that takes
  memory") while the weights beside it still decided once.
- **One accountant per worker, chosen once.** `charged_against_ram` is set at
  spawn and every later charge, release and price must follow it. A worker
  charged against RAM must hold no VRAM reservation: the spawn's own
  `admit_to_gpu` charge is released the moment `charges_ram` says RAM, which
  the RAM-refusal arm below it had always done and the success arm had not.
- **`placed_on_cpu_because` answers only "why was this demoted".** Three other
  readers were asking it the accountant's question. `would_fit_on_gpu` and
  `gpu_estimate_and_fit` answered `Some(true)` — "it fits on your GPU" — for
  every resident model on every Mac; the honest answer with no card and no
  budget is `None`, which is what the API documents that field to mean.
  `DepartedWorker::freed_gpu_memory` logged `device="gpu"` for workers that had
  never touched one.
- **The guard.** `a_live_workers_growth_is_weighed_by_the_budget_its_spawn_charged`
  in `tests/repo_consistency.rs` fails the build if `charge_additional_segment`
  mentions `placed_on_cpu_because`, scanning statements so a chain rustfmt has
  wrapped is still seen, and with its own planted-violation self-test.

## Graphics memory has ONE owner: `ModelProcessPool`

(2026-08-27). It admits
(`admit_to_gpu`), charges (`vram_reserved_mb`), and reclaims — on demand
(`free_vram_for_admission`) and on the idle timer (`try_idle_vram_unload`,
which runs outside the auto-manage gate). **Nothing else may take memory away
from a loaded model.**
**What this replaced.** `SharedState.split_models` — a cache of per-segment
metadata read out of `gguf_header.bin` — was governed by its own VRAM budget
that evicted entries *and unloaded their workers*. Two accountants for one
card, and the second was the weaker: a different estimate (weights only,
against the pool's weights + KV — gotcha #388's shape), a different in-flight
oracle (`active_pipelines`, which per gotcha #194 cannot see peer-served work
or the split fast path), and **no idle floor at all** — measured, it evicted a
model that had answered a request three seconds earlier, which
`free_vram_for_admission` refuses by design. Worse, it was placement-blind, so
registering a metadata entry for a segment bound for the PROCESSOR killed a
model running happily on the card (gotcha #402).
**And it charges what it places, a split included (2026-10-08, #240).** A worker
the pool placed part on the card and part on the processor (`partial_gpu_layers`)
was charged NOTHING — the spawn's `charged_vram_mb` stayed 0 on that branch. The
card share then read as ANOTHER program's memory (`compute_vram_budget`'s
`other_process_mb` is the card's used total less what WE charged), which hides it
from two decisions: a configured `max_gpu_vram_mb` caps only what is charged, so a
14B split on the card took 5,782 MB against a 5,000 MB cap once a further range
grew onto the card (found by the #234 rig); and the reclaim's candidates are
workers WITH a charge, so an idle split worker could never be unloaded for another
model. The share is now the first `n` layers of the segment by the admission
estimator, never past the room the split was sized against
(`card_share_of_split_mb`). Measured on the card with TinyLlama admitted beside a
14B split (16 of 48 layers on the card, 3,851 MB measured): v0.3.230's admission
read `committed_mb=0 budget_mb=2666`, the fix `committed_mb=3691 budget_mb=5000`.
Test `a_split_charges_the_card_for_the_layers_it_puts_there`.
**Researched, not guessed.** Ollama's scheduler is the direct analogue and
keeps one owner: a single centralised free-space tracker, `runnerRef.vramSize`
reported by the runner, victims chosen by refCount (in-flight) → keep-alive →
`lastUsedAt`. Our pool already had the equivalent of all three.
**The split-model map is now a metadata CACHE**, bounded by
`MAX_SPLIT_MODEL_ENTRIES` via `inference::split::trim_split_model_cache` —
count-capped, LRU, active-pipeline-protected, and structurally unable to
unload anything (it takes no pool and returns only keys). **Do not restore the
unload**: it existed (2026-07-21) because eviction was *supposed* to free
graphics memory and did not, so the budget was enforced against a phantom.
That premise is gone — this no longer claims to free anything. Trimming an
entry still wanted now costs a header re-read, not a killed worker.
**A registration budget survives, and may refuse but never take.**
`SharedState::split_model_budget_with` + `committed_memory_mb` + the
`MemoryScope` enum answer "should this node advertise another segment as
locally servable?" — `compute_vram_budget` (the card) or, on a node with no
card, `inference.max_split_model_memory_mb`. `MemoryScope` exists because
those two were reached through one `.or()` and describe different memory.

**And the budget is charged by the component that OWNS the memory** —
`ModelProcessPool::vram_committed_mb` / `ram_committed_mb` — not by summing
`estimated_vram_mb` over `split_models`, which is what it did until v0.3.190
(`docs/FUTURE_WORK.md` #55). Those entries are GGUF headers read while scanning
the models directory: no worker, no allocation, just a prediction about a model
that may never load. So the cap filled at scan time with memory nothing held and
could never fall — measured on the live node 2026-09-17 as `loaded_mb=5124`
**eighteen seconds after boot with zero workers spawned**, against 2027 MiB
actually on the card and the pool's own `committed_mb=1044` in the same second.
The consequence was not a log line: the cap consumed itself permanently in scan
order, so a node locally served only the first card's-worth of models it
happened to scan, and the scheduler reported even a 0.5B as "does not fit our
GPU" and delegated it to a peer.

**The tell was already in the code.** The deleted helper's own doc said "this is
a registration figure, not a residency figure" and named `vram_committed_mb` as
the residency one; the budget read the registration figure regardless. A doc
comment describing the trap did not stop the trap — the guard
`a_memory_budget_is_charged_by_the_pool_never_by_the_metadata_map` does, and
`model_uses_gpu_memory` (the placement predicate that existed only to filter
that sum) went with it. The placement rule itself is unchanged: `charges_ram`
decides at spawn, is recorded as `charged_against_ram`, and is read back by
`holds_gpu_memory`.

**The rule to carry**: a budget must be charged by whatever admits and releases
the resource, so the figure falls again when the resource is freed — and a
component that does not own a resource must not be able to reclaim it.

**`evict_worker_where` / `evict_this_worker` is how a worker leaves
`workers`** (2026-09-05, gotcha #467), and `unload_model` is the one
exception — it must DRAIN before killing, so it removes the entry itself and
ends in the same `after_worker_gone`.
`a_worker_only_leaves_the_pool_where_its_memory_is_released` in
`tests/repo_consistency.rs` fails the build on a tenth site, with a self-test
that plants the violation.
**Why**: #461 fixed the three `handle.dead` fast-fail sites; there were NINE.
The other six are the paths a worker actually dies on — a failed IPC send and
a closed reader channel on each of `forward` / `forward_batch` / `generate`,
plus `classify_worker_error`'s fatal arm, which is the CUDA-OOM path. And the
health-tick reap could not cover them: it scans `workers` for `dead` entries,
and these had already removed the entry, so the charge leaked exactly as
before on the six paths that matter most.
**`evict_this_worker` compares identity, not just the key** (`Arc::ptr_eq`).
A bare `remove(key)` lets a caller holding a handle that has already been
replaced evict the LIVE worker that replaced it — a latent hazard on all six
sites, closed on the way past.
**When a report names three call sites, it is describing symptoms, not scope**
— grep the operation and count them before calling the fix complete, and ask
what the safety net you just added can actually see.

**`after_worker_gone` is everything that follows a worker's process no longer
existing**, however it stopped: release BOTH budgets, and — if it held
graphics memory — lift the CPU pins its occupancy caused. `unload_model` and
`retire_dead_worker` both end in it.
**Why it is one function.** The two halves are one event and were written
separately: `unload_model` had done both since gotcha #401,
`retire_dead_worker` was added for #461 and did only the release. So a GPU
worker that CRASHED or was OOM-killed — the exact case #461 was written for —
freed the card and left every other model pinned to the processor at ~10x the
cost, indefinitely (gotcha #466). The pin's clearing condition is "GPU memory
freed"; it does not care how the process ended.
**After adding a second path to an existing invariant, read what the old path
does AFTER the part you copied.** Knowing the "one invariant, N paths" rule
did not prevent this; applying it deliberately, as a checklist over the new
path's siblings, is what caught it within hours.

**A memory pin ENDS — `process_pool::CpuPins`** (2026-10-31, field report
"shared vs alone, sustained"). A 14B alone on a 12 GB card grew its card memory
over 4-6 min of one back-to-back chat, ran out (`CUDA_ERROR_OUT_OF_MEMORY`), was
pinned, and stayed on the processor at a fifth of its speed for the rest of the
block — twice, and only an unload by hand brought it back. **The pin's clearing
condition could not happen on a card with one tenant**: it lifted only when a
worker that HELD graphics memory went away (above), and the worker that ran out
is evicted BEFORE `classify_worker_error` takes its pin, so the one event that
freed the card had already passed. Nothing else asked again: `cpu_reason`
returned the pin, so the promotion's `reason_still_holds` stayed true for ever,
and a fresh spawn went straight to the processor. llama.cpp, vLLM and SGLang pin
nothing — they shed cache and retry (vLLM preempts and recomputes; SGLang evicts
radix-cache leaves; llama.cpp's server keeps its prompt cache in host RAM,
`--cache-ram`).
**The rule**: a memory pin (`OutOfMemory`, `NoKvCacheRoom`) holds for
`PIN_HOLD_FIRST` (120 s), doubled up to `PIN_HOLD_MOST` (30 min) while the card
fails the model again within `PIN_REPEAT_WITHIN` (30 min) of the last pin ending
— `peer_outliers`' shape, so a model that fails at every load costs one load per
hold, not one per request. Then it **stops holding in `cpu_reason`**, the one
place every placement asks — not in whichever path lifts it: ended in the
promotion alone (the first draft), a processor worker unloaded while idle came
back pinned on its next spawn. Past the hold, the promotion weighs the card as it
stands (`promotion_weighed`, its other guards unchanged — a 5 s gap in the
traffic, the estimate fitting `vram_budget_now`), and a fresh spawn goes through
admission, which takes no pin. A card too old for the kernels
(`ArchitectureTooOld`) never ends its pin, and freed memory does not lift it.
Tests: `a_memory_pin_ends_after_its_hold_and_doubles_when_the_card_fails_again`
(the clock passed in, never back-dated: a CI runner minutes old cannot express
an `Instant` an hour ago), `a_pinned_model_returns_to_an_empty_card_once_its_hold_runs_out`.
**A pin after a long run on the card starts over** (2026-11-04, field report on
v0.3.271: a 14B alone on a 12 GB card was held 120, 240, 480, then 960 s over
47 min, the last two after many minutes of clean card use — "is that
intended?"). It was not: the doubling exists so a model the card fails AT ITS
LOAD costs one load per hold, not one per request, and four failures of a long
conversation (the creep, #367 (d)) read as that. The hold now doubles only when
the failed worker had run less than `PIN_CLEAN_RUN` (3 min) since its spawn —
`classify_worker_error` reads its age BEFORE it evicts it (`CpuPins::pin`'s
`ran_for`, REQUIRED; no worker found reads as a failure at once, the old answer).
Kubernetes resets CrashLoopBackOff the same way once a container has run 10 min
without trouble; 3 min here because the creep fails a card's model after 5-7 min
of one chat, so at 10 every one of those would still double, and a load slower
than 3 min that then fails costs at most one load per `PIN_HOLD_FIRST`, never one
per request. Tests `a_pin_after_a_long_run_on_the_card_starts_its_hold_over`,
`the_worker_a_card_failed_is_timed_before_it_is_evicted` (red with the rule
always doubling, and with `classify_worker_error` passing no run).
**The failure is answered on the worker that failed** (v0.3.332 pre-release review): `classify_worker_error`
takes the failing worker's handle (REQUIRED), reads ITS age, evicts exactly it (`evict_this_worker`, by identity —
the hazard #461's rework closed at six other sites) and pins only when no OTHER worker holds the key: a worker already
retired and replaced (an unload whose reply outlived its drain, a promotion, #552) that reports a fatal error leaves the
live worker and the model's placement alone, where it used to evict whatever was under the key and pin the model for
it. An empty key still pins (another path removed the failing worker first). A refusal for room the worker made itself
and handed to `make_room_for_a_longer_prompt` is classified by its words alone (`classify_worker_message`): no device
fault, and its handle went with the retirement. Test `a_retired_workers_failure_leaves_the_worker_that_replaced_it`
(red with the eviction by key, and red with the pin unconditional).
⚠ **Under traffic with no 5 s gap the promotion still waits** (its idle floor
keeps a request from dying with the worker it was about to use); the creep that
caused the out-of-memory is fixed separately — the driver keeps its margin
(#385, § "A card's memory pool keeps what the worker frees").

**A range that subsumes loaded ranges replaces them, before it loads**
(2026-09-05, report #010). `model_worker::subsumed_segment_keys`; the worker's
`models` map is keyed by the exact `(start, end, tp_rank, tp_size)`, so a plan
restating coverage the worker already has — [16..48) plus [0..16) becoming
[0..48) — misses, and the whole model is read from disk again beside the copy
already resident. Measured: 63 seconds, and sustained swap on a 16 GB
processor-only node.
**Dropped BEFORE the load**, so the process holds `max(old, new)` and not
their sum; the peak is the thing that kills a small machine. **Strict
subsumption only** — a partial overlap describes layers each range still needs
— and **within one tensor-parallel shape**, since another rank's range says
nothing about this one's.
**Do not "fix" this by skipping the CHARGE for a covered range**, which is what
the report proposed: the worker really did load a second copy, so the charge
was accurate, and skipping it would have under-counted real memory on a machine
that was already swapping. The accounting was the part working correctly. Ask
which side of a double-count is the lie before removing either.

**What WAS missing is the release, the mirror image of that** (2026-09-08).
The worker drops the covered ranges and frees their memory; the daemon went on
charging for them, because `charged_segments` recorded which ranges existed and
nothing ever removed one. A worker that had consolidated its coverage kept
paying for what it had dropped — and since the charge is what admission weighs,
the node then refused later models that would have fitted.
`WorkerHandle::release_subsumed_segments` mirrors `subsumed_segment_keys` on the
daemon side, which is why `charged_segments` now records what each range COST
rather than just which ranges exist.
Three things a change must keep. **The release happens AFTER admission**, never
before: admission is deliberately weighed against everything still charged, and
a refusal means the forward is never sent and the worker never drops anything,
so releasing first would free a charge for memory still held. **Strict
containment only**, the worker's own rule — a partial overlap is two ranges that
each still need their layers. And **the subtraction saturates**, because an
under-run on a `u64` budget is 18 exabytes of free memory and admits everything
for ever.
**Known gap, pre-existing rather than introduced**: the worker keys its map by
`(start, end, tp_rank, tp_size)` and drops within one tensor-parallel shape,
while the daemon's charges carry no rank — `record_charged_segment` is
idempotent on the range, so a range serving several ranks is charged once for
all of them. Under tensor parallelism the release can free a charge the worker
only partly dropped. Smaller than the error being fixed and in the same
direction as the daemon's existing simplification; a rank-aware daemon model is
the real fix (`docs/FUTURE_WORK.md`).

**And the ADMISSION weighs the same peak the drop produces** (2026-09-24,
FUTURE_WORK #95). The worker drops the subsumed ranges BEFORE loading, so its
peak is the new range LESS what they held — yet admission weighed the full
width against a total still counting them, and refused a consolidation that
fits: [0..2) + [14..40) → [0..40) of a 40-layer model was charged 40 new layers
when it needed 12. `charge_additional_segment` now admits
`delta − WorkerHandle::subsumed_charge(..).mb` (read-only, same predicate as the
release, `strictly_subsumes`), then records the segment at its full cost and
drops the subsumed records. **It must NOT release them from the pool as well**:
`admit_to_*` both checks AND charges, so the pool already took the net figure,
and releasing the subsumed charge again frees it twice (the test pins the pool
at 4250 where a double release reads 1650). "Admission before release" is kept
— nothing is released until admission has answered, so a refusal leaves every
charge standing. The planner prices a local range with the same discount
(`process_pool::layers_added_by`), which is why the SPAWN's segment discounts
nothing: it is recorded at zero MB, so its subsumption releases nothing. →
`docs/invariants/scheduling.md` § "Room for more layers is not room for the
layers already held".

**A worker's charge is released by SUBTRACTING what THAT worker owed**
(2026-09-05). `WorkerHandle::charged_mb` records the spawn's admission charge
plus every range `charge_additional_segment` adds; `charged_segments` records
the ranges. `release_reserved` subtracts and removes the key only at zero.
**Why**: `ram_reserved_mb` / `vram_reserved_mb` are keyed by `ModelId` and
`add_reserved` accumulates — right, because one worker can hold several
segments — so a release that dropped the key could not say "only this
worker's share". Several workers' lifetimes overlap under one id: a
replacement is admitted and charged while the corpse is still in `workers`,
and dropping the key discarded the replacement's charge, leaving it running
un-accounted. That is UNDER-charging, the opposite direction from #461/#467
and milder, but the same class.
Taking `spawn_lock` in the eviction paths would also close it and is the
wrong trade — six of those callers are on the request hot path and that lock
is held for a whole model load, minutes on a processor.
Three things a change must keep. **The subtraction saturates**: an under-run
wraps a `u64` budget to 18 exabytes and admits everything for ever. **It
comes off the budget the worker was charged against** (`charged_against_ram`),
or the two drift apart on churn. And **`unload_model` reads the figures before
dropping the handle** — it waits for the process to exit afterwards, which
outlives the handle; `DepartedWorker` carries them across.
A test that charges the pool but leaves the handle's figure at zero now
asserts nothing; `admit_and_insert_cpu_worker` does what a spawn does, in the
order it does it.

**A worker that DIED gives its budget back too** (2026-09-04, gotcha #461).
`ModelProcessPool::retire_dead_worker` is the single answer to "this worker's
process is gone": under `spawn_lock`, `remove_if(dead)` then
`release_vram_charge` + `release_ram_charge`. Every site that discovers
`handle.dead` goes through it, and so does `reap_dead_workers` on the health
tick.
**Why both.** Only the graceful `unload_model` released the charge; the three
`dead` fast-fail sites did `workers.remove(&model_id)` and nothing else. So a
worker that exited any other way — an internal crash, an OS OOM-kill, or a
user closing the process in a system monitor to free memory — left its whole
reservation charged until the daemon restarted. Measured on a 16 GB Mac mini:
six consecutive requests refused with a byte-for-byte identical "11487 MB is
already in use", over a minute, immediately after real free memory had gone
UP.
And the call-site half alone is not enough: the charge is ONE shared budget
(`ram_committed_mb` sums every model), so a dead 14B refuses every OTHER
model, while the call-site check only fires if someone asks for *that* model
again — which nobody need ever do. `spawn_lock` is required because a spawn
charges and inserts under it, and releasing between the two would free the
NEW worker's charge; `remove_if` is required so a late caller holding the
corpse cannot retire the live worker that replaced it.
**Ask of any "clean up on next use" fix: what if there is no next use, and
who else is paying meanwhile?**

**Retirement DRAINS, it does not kill** (2026-08-29).
`unload_model` waits for the worker's `responses` map to empty
(`await_responses_drained`, bounded by `WORKER_DRAIN_WAIT`) before sending
`DaemonMsg::Shutdown`. Every retirement funnels through `unload_model` —
`free_vram_for_admission` against its victims, `worker_should_return_to_gpu`
against the processor copy it replaces, the idle timer — so all of them
inherit it, and a new displacement path gets it for free.
**Two things worth knowing before touching it.** The "stop admitting" half is
already done by `workers.remove`, because every forward path re-acquires the
handle from that map; a request arriving after the remove spawns a fresh
worker. And **dropping the handle is not what kills the in-flight request** —
the map holds an `Arc` and the caller holds another, so the child outlives the
drop. The explicit `Shutdown` is the entire race, which is why one wait in one
place closes it rather than the cross-cutting change `docs/FUTURE_WORK.md`
anticipated.
The bound is not negotiable: a request that never completes must not hold that
model's memory for the daemon's lifetime, since that would refuse every later
load on the device — the same trade `WORKER_EXIT_WAIT` already makes, and a
worse failure than the race. It reports what it stranded. Retirement only ever
targets idle models, so the common path returns without sleeping at all, and a
test pins that so no unload pays for a race that is not happening.

**And a retired card worker's memory is waited for, not only its process**
(2026-11-14, FUTURE_WORK #3 (j13)). A process that has been reaped has not
necessarily given its memory back by the driver's reading. A far computer's 14B
was reloaded right after its `[24..48)` worker was retired, and placed 17-18 of
48 layers on its 12 GB card. Its cold load of the same model in the same run had
placed 45. Two runs showed it (`TAG=j11`, `TAG=j13`). The layer count fits a
reading of about 5.7 GB free, the figure with the old worker's ~4.3 GB still
held. `unload_model` now reads the card's free memory before `Shutdown`. After
the reap, `await_memory_back` waits until free memory has risen by three
quarters of the worker's card charge (`DepartedWorker::card_mb_it_frees`). It
reads every 250 ms (`CARD_MEMORY_POLL`) for up to 5 s (`CARD_MEMORY_BACK_WITHIN`),
and only then releases the budget. A spawn under the same `spawn_lock` (growth's
retirement, promotion) reads the card after that. A DEAD worker's eviction
(`retire_dead_worker`, a crash or an out-of-memory) does not go through it and
does not wait (pre-release review 2026-11-14: a gap, not built).
**The wait also ends once the release has SETTLED short of three quarters**:
free memory risen by a quarter of the charge, then steady (within
`CARD_MEMORY_STEADY_MB`, 32, of the steady run's FIRST reading — held to the one
before, a release trickling back 30 MB a reading passed as settled; review
2026-11-14) for two readings after (`MemoryBack::Settled`).
Ollama's runner has its cache allocated up front by llama.cpp, so its release is
the whole charge; ours is charged a cache it fills only as conversations come,
and an idle worker gives back less. On the laptop's card a gemma-2-2b worker
charged 2,367 MB freed 1,962 (83%; the wait fired, 68 and 140 ms). A worker
charged well over what it held would otherwise have held every unload, under
the spawn lock, for the whole 5 s (pre-release review 2026-11-14). Test
`a_stopped_card_workers_memory_is_waited_for_until_it_is_back` (red with the
settle rule off).
Prior art: Ollama `server/sched.go` `waitForVRAMRecovery`, whose figures and 75%
are taken as is. Their rationale is our symptom: "subsequent model loads will
get far less layers loaded". It was not seen on the WSL2 laptop: 2 GB came back
0.07 s after `kill -9`, 3 of 3, and a real card worker's unload waited 68-140 ms.
On the far computer with v0.3.286 (`TAG=r286`, 2026-11-14) no
reload happened in 12 requests — j8's and j12's narrowing is gone — and its one load read
10,814 MB and placed 47 of 48 layers; the wait there awaits a real retirement. Only a worker with a process waits; a
test's stand-in has none and would wait out the bound. A/B
`SWARMLLM_CARD_MEMORY_BACK=0`.
**On a Mac the machine's memory is waited for the same way** (2026-12-28,
FUTURE_WORK #802). A 16 GB M4 (v0.3.366) held a 3B and a 2B, both idle, and was
asked for Qwen3 8B, 5,371 MB. `free_ram_for_admission` let both go, their charge
read 0, and 3,816 MB read free where 3,768 had stood with both loaded: refused.
The same request 2.6 s later loaded. So a reaped process's pages were not yet
back in the counts the planner reads (`machine_memory`). Not met on Linux, where
the wait is off. `machine_mb_it_frees` is a processor worker's charge, or a card
worker's share beside the card. A/B `SWARMLLM_MACHINE_MEMORY_BACK=0`, `=1` on any
system. Not yet seen on a Mac with the wait in.
**Only a worker ASKED TO LOAD is waited for** (2026-11-14, the pre-release
review's open case, confidence ~45). A worker is charged its card share at the
spawn and loads on its first message. Retired before one, it holds only the
device context its spawn opened to read the card. Its release could never rise
by a quarter of the charge, so the wait would never settle and would hold the
spawn lock for the whole 5 s. `WorkerHandle::asked_to_load` is set BEFORE
anything that may load is sent: a request (`register_response`) or a load ahead
(`load_ranges_ahead`). The reader also sets it when a worker reports a load
(`WorkerMsg::ModelLoadTimed`, from `ensure_model_loaded`, the one load path).
Until then `card_mb_it_frees` is 0, and the charge is released without a wait.
A worker whose release lags still gets .285's behaviour, no wait, so nothing is
waited for that the old code would not have. Set before the send, the flag
never misses a load already under way. The card probe (`CardAllocationProbe`)
cannot stand in: a worker that never loaded sends it after its first message of
any kind (a cancel or release broadcast). Ollama never meets this case, because
a runner enters `s.loaded` only once its load has finished. The live node's
unloads since v0.3.286 have all come back within one poll (INFO shows none of
the slow outcomes). Tests `a_card_worker_never_asked_to_load_is_owed_nothing_back`
and `a_reported_load_marks_the_worker_as_asked_to_load`.

## `model::auto_manage::storage_budget` is the ONE answer to "how much shard storage may this node hold?", and `held_shard_bytes` the one answer to "how much does it hold?"

(2026-09-03, gotcha #448). `storage_budget_now(&state)`
gives both for this node, live. Consumers: the download pass
(`scoring::remaining_budget`, whose refusal logs every figure and the rule
that produced it), prune's disk pressure (`AutoShardManager::disk_pressure`),
the settings storage bar (`api::admin::storage_breakdown`), the pool page
(`api::pool`) and the diagnostics report's `storage:` line.
`the_storage_budget_has_one_accountant` in `tests/repo_consistency.rs`
fails the build on a new spelling of the rule.
**Why**: there were three. The download pass quartered the figure for
Minimal contribution (the DEFAULT level) — half of `max_disk_mb`, then a
quarter of that, 6.25 GB on a stock install — while prune pressure and the
pool page used the unscaled figure, and the settings bar drew the cap as
headroom AFTER "used". A tester holding 18 GB against an explicit 50 GB
read "no remaining storage budget" every cycle with nothing on any surface
saying what the budget was, and built a careful theory about phantom
manifest reservations — there is none; held bytes come from the registry's
reverse index, so a manifest with no local shard contributes nothing. The
node was over budget for downloading and at 36% for pruning, so it refused
every download and pruned nothing, for ever. **Two accountants for one
resource wedge exactly where they disagree** — the same shape as the
graphics-memory rule above, on the disk.
The rule: an explicit `max_storage_mb` is honoured as written (the VRAM
precedent — a number the user typed is not silently scaled by a level they
may not connect to it); otherwise 25 / 50 / 75% of `max_disk_mb` by
contribution level, the shares the setup wizard has always promised
(`contribution_disk_share_pct`); never above `max_disk_mb`; never above
held + what is free beyond 10% of the filesystem (`FREE_DISK_RESERVE_PCT`,
2026-10-06 — it was held + 80% of free, which had no floor; see the next
section) — the held term makes the clamp invariant under our own holdings,
where the old form subtracted held from a figure that already excluded it.
**A refusal must name its arithmetic**: `held_mb`,
`budget_mb`, `budget_from`, and what to do about it. A competent reader
handed a bare "no remaining budget" will build a theory from the numbers
they CAN see.
Two siblings fixed in the same pass: `evaluate_and_download` read
`max_storage_mb`/`max_shards` from the boot snapshot through a local
binding the live-config guard cannot see (#281's shape); and the quarantine
sweep named only `.quarantine`, so `.mismatched` files (2026-07-27) were
never reclaimed — `QUARANTINE_EXTENSIONS` now lists both.

**The disk the data directory is on has ONE reading too** (2026-10-27, #334 (4)):
`auto_manage::disk_space_for`, asked by the download preflight (`model::check_disk_space`),
the budget's free-disk clamp (`StorageReading::now`) and the free disk the capability
advertises (`health::monitor`). There were three copies of a longest-mount-point search over
sysinfo's disk list, and they disagreed on a path that matched nothing: the preflight passed,
the budget had no disk limit, the monitor advertised every disk's free space added together.
Such paths were ordinary. A relative `--data-dir` never matches an absolute mount point. A
symlinked one matched the disk the link sits on. One on NFS, CIFS, autofs or tmpfs matched the
disk ABOVE its mount, because sysinfo 0.38 leaves those filesystems out of its list on Linux
(`unix/linux/disk.rs`; its `linux-netdevs` / `linux-tmpfs` features put them back) — a data
directory on a network share was given the root disk's free space. Research: `df PATH` and
Python's `shutil.disk_usage` ask the filesystem holding the path (`statvfs`), never a mount
table. So on Linux the reading is `statvfs` of the nearest EXISTING ancestor (a download's
directory is made after its check) of the path made absolute, with the figures sysinfo reads per
mount (`f_bavail`, `f_blocks` × `f_frsize`). Elsewhere the mount search stays, over the
absolute path: macOS's figure counts purgeable space as available, which `statvfs` does not,
and neither platform has been measured with a change. An unreadable disk is 0 in the
capability, as a peer with none counts. Tests `disk_space_tests::*`, toggled 2026-10-27:
- the old code (mount search, path as spelled) fails the relative-path, preflight, tmpfs and
  symlink tests (4 of 6);
- the mount search on Linux with only the absolute path kept fails the tmpfs and symlink tests;
- no ancestor walk fails the not-yet-made, preflight and symlink tests.

The sixth test is the known answer: where sysinfo's list has `/`, both readings give the same
size. sysinfo's `Disks::refresh` re-lists on every platform, so `Disks::new()` + `refresh` (the
preflight's) was never blind.

A fourth copy survived the fix: `api::admin::detect_hardware` still summed every disk in
sysinfo's list for `/api/admin/stats` (sweep 2026-10-27). The setup wizard sizes its storage
preview from that `available_disk_mb` (gotcha #448), and the dashboard's disk meter shows
`used_disk_mb` / `total_disk_mb`, so both read a different disk from the budget they describe.
It now reads `disk_space_for(data_dir)` for all three figures, and
`a_disk_is_read_only_through_disk_space_for` fails the build on a `Disks::` outside
`auto_manage/mod.rs` (with the stats copy put back it names `src/api/admin.rs`).

**…and the disk the MODELS are on is asked of the models directory** (2026-10-29, #368). One
reading of "the disk a path is on" was not enough: its three readers of "the models' disk" — the
budget's clamp, the dashboard meter, the advertised free disk — asked it about the DATA
directory, while what is held is counted under `models/` (`held_disk_bytes`). A field report
(v0.3.259, 2026-10-28): a Mac mini's data directory on a 229 GB SSD at 93%, `models` a link to a
9.1 TB drive holding a 70B — budgeted, shown and advertised the SSD's ~18 GB free, its seeding
capped by a disk that held no models. Off Linux a second fault hid behind the first: the mount
search matched the path's SPELLING, so even a path under `models/` (the download preflight) read
the disk the link sits on — 10-27's "a symlinked one matched the disk the link sits on" was fixed
for Linux only (`statvfs` follows links; the list search does not). Now **`models_disk`** is the
one answer, asked of `models_root(data_dir)` — the directory `held_disk_bytes` counts — and
`disk_space_for` follows a path through any link (`std::fs::canonicalize`) before asking. On
Windows `canonicalize` answers a verbatim path (`\\?\C:\…`), which no mount point (`C:\`) is a
prefix of — every reading would have been `None` — so a verbatim DISK prefix is spelled back as a
drive (`as_a_mount_point_spells_it`, dunce's rule; a `\\?\UNC\` share is left alone, no mount is
listed for it either way). Verified 2026-10-29:
- Linux, toggled: `models_disk` asking the data directory fails
  `a_models_directory_linked_to_another_disk_is_read_as_that_disk` (a `models` link to
  `/dev/shm`) and `the_models_disk_is_asked_of_the_models_directory`, which names the line; the
  guard's planted forms (wrapped across lines, bare, in a comment, a destination, the answer
  itself) are pinned by `the_models_disk_guard_catches_a_data_directory_however_it_is_wrapped`.
- Windows, natively (`~/swarmllm-gate/deep/fr/wdisk.sh`: a data folder on C:, `models` a
  junction to D:, the node's `/api/admin/stats`): the published v0.3.259 reports C:'s free space
  (541,181 MB) beside D:'s 19,163 — the report reproduced; the fix (`4130e0a1` + this change,
  MinGW cross-build) reports D:'s: 19,162 MB free of 976,759. Windows clippy (`--all-targets`)
  caught an import used only by the Linux test (gotcha #264's shape) before it shipped.
- macOS: not run here (no machine); it runs the same non-Linux search over the resolved path that
  the Windows run exercises.

**…and the room a running download has spoken for is taken already** (2026-12-10, #567).
`held_disk_bytes` counts a `.tmp` at its current length and the free disk is read from the
filesystem, so neither saw a download's unwritten rest — nor the parts an owner's
`download-shards` job had queued, since its loop claims one part at a time. On the LAN i5 (59 GB,
10 GB free, reserve 5.9 GB) an owner's five-part job (7.3 GB) started at 06:07:10; two auto-manage
passes mid-job each fetched a 1.6 GB part into that room, and the disk stood at 76 MB free. Now
**`StorageReading::now`** charges **`bytes_still_to_come`** — every claimed part and every part an
owner's job promised (`models.parts_promised`, taken back by `PartsPromise`'s drop), each at its
size less its `.tmp`, nothing once its file is there — as `with_added` charges a part about to
land: held, and no longer free, so the free-disk budget itself does not move, only the share of it
taken. Prune's pressure, the download pass's room and the room this node advertises read that;
what a person is shown (settings bar, pool page, the over-budget warning) and the decisions about
the disk as it stands — reclaiming a failed download's leftovers with no grace period, the room a
deletion makes — read **`StorageReading::on_disk`** through `storage_budget_now`: counted in
flight, an owner's promised part's resumable `.tmp` would have been reclaimed for room its charge
already held. `on_disk` gives back what the charge TOOK from the free disk (`coming_from_free`),
never all that is coming: the charge stops at 0 free, so on a disk with less free than is coming
the first version showed the coming bytes as free — on the near-full disks this exists for, prune's
room for a give-back and the reclaim's over-budget test read room that was not there (pre-release
review; the test's squeezed disk is red with it). Prior art: apt totals a transaction before
fetching and judges free space less the total; libtorrent's `storage_mode_allocate` reserves a file's size at its start — preallocation does
not fit a HuggingFace resume, which reads a `.tmp`'s length as how far it got.
`the_storage_reading_charges_the_downloads_still_to_come` is red with the charge off (`left: 0`)
and with a `.tmp`'s bytes not subtracted. A/B `SWARMLLM_BYTES_TO_COME=0`.

## `AutoShardManager::would_shed_copy` is the ONE answer to "would prune shed this copy?" — and the download pass asks it before every fetch

(2026-10-06, gotcha #795.) Prune asks it of each part it holds; the download
pass asks it in `select_within_budget` of each part it is about to fetch,
counting this node among the live holders and judging at the disk pressure
that part — and the others chosen the same cycle — would leave behind
(`StorageReading::with_added`). A part prune would shed is not fetched.
Guards: `fetch_what_prune_keeps::*` in `auto_manage/scoring.rs` (each fails
with its half of the fix switched off, checked 2026-10-06).

**What "asked for" reads survives a restart** (2026-12-04, #491). `coverage::asked_for` and `demand_for` read
`region_demand`, `local_region_demand` and the two counters not yet folded in, all in memory. A node restarts into
every release's update, so an ask's repair stopped at the next one. Measured on this node on 12-04: five asks of
Qwen3.6-35B-A3B (layers 10-39 held by nobody) at 18:42Z. It fetched ten missing parts by 19:25 (from HuggingFace,
making room by giving back spare copies), was restarted by a rig at 19:19, and fetched none after. The model was
"asked for now" in prune's use report at 19:10:59 and not at 19:22:14. `auto_manage::demand_kept` writes the figures
at each decay tick, when the manager stops and just before an update's `exec` (`update_restart::restart_into` stops no
task), under `measured_here`/`demand_rates`. It reads them back when the manager is built, each decayed by the time
down as the missed ticks would have: only this node's own view (re-filed under its region now) and what it publishes,
never another region's demand it only heard. An entry gossip wrote first is kept. Read back, an entry decays at every
tick: `decay_request_counts` walks every entry filed under this node's region, not only those with a counter (a
review caught that a restored ask, with no counter, never decayed and held its model for good). What is read back is
usually filed under `NO_REGION` ("??"), as the region is looked up after the manager is built; the first tick that
knows the region re-files it there (a second review: filed under "??" it never faded), and so does `keep` as it writes
(2027-01-02): a node stopped again before that tick, its region known by then, wrote the entry under "??" and the region's
name on the record, and `restore` passes over an entry that is not of the record's region, so a second restart within ten
minutes forgot every ask. Guard: `a_second_restart_before_the_region_is_joined_keeps_the_ask`. Only this node's own demand is
ever under "??": a node with no region publishes none. Checked on a dev probe node: one ask, SIGTERM 7 s after the start
(inside the manager's first-pass offset, whose stop now writes too), next start logs `read back the demand … restored=1`.
The `target_hold` pattern (#286) and Redis's LFU counter in its snapshot (`RDB_OPCODE_FREQ`). Guard:
`demand_kept::tests::an_ask_is_still_an_ask_after_a_restart` (red with the restore off, checked 2026-12-04). A/B
`SWARMLLM_DEMAND_KEPT=0`.

**The download pass was not the only way in (found the same day, on v0.3.228,
gotcha #797).** `complete_pending_shard_fetches` finishes fetches a peer
transfer could not prove intact, from `shard_p2p_failed`, and asked nobody.
That set was drained only by a successful PEER transfer, so a part fetched
from the origin stayed in it for the node's life, and "the file is on disk"
was the only thing stopping a re-fetch. On a tester's RTX 4050 node
(`bf7b3263`, disk pressure 0.56, nothing to do with the storage limit), prune
deleted Qwen3-30B part 17 as surplus (`holders=3 target=2`) and the pass
fetched it back from HuggingFace 15 s later (`Fetching from the model's
origin — no peer copy could be verified`; the auto-manage cycle itself logged
`0 download(s) started`) — every ~5-6 min from 11:36 UTC, ~4 GB an hour. Two
changes: `SharedState::announce_shard_acquired`, where every origin download
ends, removes the part from the set (its own doc already said "cleared when
a download for the shard successfully completes"); and the pending pass asks
`would_shed_once_fetched` and DROPS an entry prune would delete again —
dropped, because a stale entry also keeps the evaluation cooldown bypassed
(the tester's log shows prune evaluating every ~15 s). Guards:
`pending_fetches_follow_prune::*` in `auto_manage/manager.rs`, each red with
its half switched off. **A change must keep**: any new automatic fetch path
asks `would_shed_copy` too — this rule is about FETCHING, not about one pass.

**And the room a part asks prune for is asked the same question (2026-12-01,
#533).** The room ask (`first_part_wanting_room`) took the first candidate with
a `RoomFor` reason, and `is_scarce` read "people run it outside the swarm" off
the day's popularity reading alone. Selection then skipped that candidate as
one prune would shed again: `unused::judge` answers `Unused` for a model held
nowhere here that this node gave back recently, or that the swarm tried and
nobody ran. Prune evicted a victim every cycle for a candidate the admission
then rejected. On the live node after v0.3.323's deploy, it gave back five
Qwen2.5-14B parts in an hour for an Ornith-1.5-9B part, and other Qwen2.5-14B
parts were fetched into the room. Now one helper,
`AutoShardManager::fetch_passes_over` (`would_shed_once_fetched` plus the
`for_the_swarm` bypass, #518), is asked by selection, the pending fetches AND
the room ask, at the pressure selection judges by (`with_added(part)`). A part
selection would pass over asks no room. Prior art: Caffeine's
`BoundedLocalCache.evictFromMain` evicts a victim only once
`admit(candidate, victim)` says the candidate wins; a rejected candidate is
dropped, never the victim (TinyLFU). Guard
`fetch_what_prune_keeps::a_part_selection_would_pass_over_asks_no_room`, which
fails with the room ask's check removed.

**And an entry nothing can fetch is dropped (2026-10-07, the residual).** The
pass skipped (`continue`) an entry whose model had no recorded origin, and its
own check was `hf_sources.contains_key` — not `can_fetch_shard_from_origin`,
the single answer, so offline mode slipped through too. Such an entry is not
pending, it is stuck, and worse than the CPU cost recorded first: the
download pass reads the set as "peers are exhausted for this part" and goes
straight to the origin, so with no origin the part was never fetched again
for the node's life. It arises from the stalled-permit sweep, which adds an
entry with no regard for an origin — a model with no HuggingFace source, or
an offline node, whose peer download stalls once. Now the pass asks
`pending_fetch_can_proceed` (a repair, or `can_fetch_shard_from_origin`) and
drops what it cannot serve; the part is the download pass's again, and with no
origin the accept path keeps a peer's copy. Guards
`a_pending_fetch_with_no_origin_goes_back_to_its_peers`,
`an_offline_node_hands_a_pending_fetch_back_to_its_peers` (both red with the
predicate forced true); the prune test now gives its model an origin, so the
prune check — not the missing origin — is what drops its part.

**Why**: the two passes answered "how many copies are enough?" separately.
Prune shed above `pressure_adjusted_target` — one copy fewer above 0.8 disk
pressure, two above 0.95 — while `gather_candidates` fetched below the RAW
`geo_target_replicas`. A part between the two was surplus to one pass and
missing to the other. Field evidence, all from the live node's log of peer
announcements: a tester's 30 GB container (`e561df35`) went 62 → 59 → 62
parts every ~25-30 min from 02:00 UTC 2026-10-06, one Qwen3-30B-A3B part
dropped per `prune_cooldown_secs` (300 s) and the SAME indices re-fetched once
`SHARD_RECENTLY_ACQUIRED_SECS` (30 min) lapsed — shard 4 re-fetched 04:03,
dropped 04:37, back 04:38; ~1.6 GB a cycle. It began when the same tester's
second Australian node took copies of those parts, which stopped
`would_eliminate_region` blocking the prune. Two other peers showed the same
signature for days (`9594e1ff` ~100 parts a day across 7 models,
`bf7b3263` 170 on 10-01). It is #448's shape again: two accountants for one
decision, and the node oscillates exactly where they disagree.

What the shared method covers, and what it deliberately does not:
- **In**: what DECIDES a prune — prune disabled, the per-model policy, a locked
  part, a pool pin to this node, prompt privacy's ends, a user-pinned model,
  the configured `--shards` range, the replica count at disk pressure
  (`sheds_at`, over `effective_prune_target`), and the last copy in the
  region. A download refused on any of these would under-fetch a part prune
  keeps — `a_part_prune_never_deletes_is_fetched_at_any_pressure` pins the
  configured-range case.
- **Out**: what only POSTPONES one — cooldown, a download in flight, a part on
  an active pipeline, busy holders, a recent request, a way to re-fetch. A
  part they shield today is shed tomorrow; the download pass must not count on
  them.
- **Pressure is DISK pressure for every file decision.** Prune used
  `max(disk, vram)`: deleting a part frees no graphics memory (prune even
  prefers parts that are not loaded), and a card fills whenever a model is
  resident, so a GPU node shed parts the download pass fetched back as soon as
  its card emptied. Phase 0's soft-unload reads no pressure figure at all
  since field report #035 (§ "A card full of our own model is not pressure").
- **The reserve is a FLOOR on free space, not a share of it.** "Held + 80% of
  free" kept offering room while a part fit in 80% of what was left: 550 MB
  parts filled a 30 GB container (3 GB of system) to 148 MB free, 99.5% —
  into the tester's own fill safeguard, and to disk pressure ~1.0 where prune
  is most eager. Kubernetes' kubelet treats a node filesystem under 10%
  available as a hard eviction threshold (`evictionHard: nodefs.available<10%`,
  KubeletConfiguration default), and its image GC deletes above 85% and stops
  under 80% — a delete trigger above the point acquisition stops at, which is
  the property `select_within_budget` now gives this pair. The same container
  now stops at 88.8% (`downloading_until_the_budget_says_stop_leaves_a_tenth_of_the_disk_free`).

What a change must keep: one method answers for both passes; the download
side judges at the pressure AFTER the fetch, cumulatively within a cycle
(`parts_chosen_together_are_judged_together`); file decisions never read
graphics memory.

### A target that moves is held for a day — and a model held whole is not holed by the count (2026-10-16, FUTURE_WORK #286)

**One predicate, one input read at two moments.** After #795 both passes ask
`copy_kept_because`, but its replica target (`geo_target_replicas`) is a
function of things that move while the part does not: the demand factor (one
request puts the 10-minute EMA at 0.15, over the 0.1 threshold — ×1.5, so 2 → 3
copies on a swarm of up to eight — and three decays later it is back under),
the pool size (`peer_registry.len() + 1`: a ninth peer lifts the floor from
`pool/3 = 2` to 3, and peers reconnect ~7 times an hour), and a restart, which
starts demand at zero (it is in memory only, and every release's auto-update
restarts every node). The download pass fetched below the target as it read at
its moment; prune shed above it as it read at its own.

Field evidence. Report #037 (2026-10-16): `aa3d1e66`, all 34 parts of
Qwen3-30B-A3B-Q4, part 25 pruned at `holders=3 target=2` 10:53, fetched back
11:07-11:09, pruned again at 11:09:31 (28 s after it landed), then again
13:42 and 02:34 — and a card-free request that 0.3.238 answered locally failed
on the hole (two local segments around a one-layer hop, the second refused).
From the live node's log of peer announcements (`examples/peer_prune_churn.py`,
which groups `Peer retracted shards it no longer hosts` and `withdrawn was
reinstated` by peer and model): `e561df35` 53 drops of a 14B over 10-09/10, its kept count
climbing back between them (~27 GB of re-fetch for one model); `e561df35` 52
events on a 30B Q2-K 10-12/13; `d7054949` dropping Q2-K parts from 05:39
10-16, three minutes after its v0.3.240 restart, fetching eight back from
06:53 and dropping again at 07:27.

**The rule, from Kubernetes' Horizontal Pod Autoscaler** (KEP-853,
`behavior.scaleDown.stabilizationWindowSeconds`, default 300 s against a 15 s
sync — ~20 samples): scale up at once; scale DOWN only to the HIGHEST
recommendation within the window. Here: the download pass reads the target as
it is; prune reads `shed_target_replicas` — the highest `geo_target_replicas`
has returned in the last 24 h (`target_hold::TargetsSeen`, every reading
recorded whichever pass took it). A day, not five minutes: demand follows the
day, and an hour's window sheds a model used each evening every night. Kept in
redb (`measured_here` / `replica_targets_seen`, as the load rate is), written
after each evaluation when it changed, each target re-recorded at most every
10 min — so an update does not read as "nobody needs the extra copies". Disk
pressure still lowers the held figure (`effective_prune_target`), so a filling
disk frees space as before; the fetch side's own judgment at the pressure
after the fetch is unchanged.

**A model held whole is not holed by the count.** Below urgent disk pressure,
a part is not surplus when this node holds every part of its model counting
that part — or all but one in eight of them, #320 below
(`completes_model_here_counting`, through `parts_missing_here`).
Shedding it frees one part and turns the one computer answering the model with
no hop into a split. Counting the part makes the download pass's question
("would prune shed it once landed?") the same as prune's, so a part that
completes a model is fetched at the pressure prune keeps it at
(`a_part_of_a_model_held_whole_here_is_not_shed_by_the_count`, a MIDDLE part:
a whole model's ends are already held by prompt privacy, which passed the first
draft of that test without the rule). It is asked after the count says shed,
so the files are read only for the few parts the count would delete.

**A model held all but a few parts is completed (2026-10-20, #320).** Until then the keep added
no fetch, so a model a pre-#286 prune had holed stayed holed: a tester's Qwen3-30B-A3B sat at
33/34 parts for three days with part 20 held by three others, and every request went through a
peer in Belgium — 120.7 s warm against 2.3 s with 34/34. Now the download pass fetches past the
target every part a model lacks when this node holds all but ≤ 1 in 8 of its parts
(`coverage::parts_completing_model_here`, judged before any lands), and the keep covers such a
model too, counting the part (`short_of_whole_by_few`): each fetch lands in a state prune keeps
(gotcha #795). One in eight leaves a model in fewer than eight parts to the replica spread and
never completes a model this node holds by half — the spread the target exists for. Test
`the_part_a_model_held_but_for_it_lacks_is_fetched_past_the_target` (with a 2-of-8 control).

**And a part that has just arrived waits.** `SHARD_RECENTLY_ACQUIRED_SECS`
(30 min) lowered the score by 0.2 and nothing else — the tester's 28 s prune
was a node whose only candidate was that part. Below eager pressure it now
skips the part (a copy that is not ours to host is still given back at once);
above, it is scored down as before. It covers fetches the target does not
drive — a carrier, a repair.

What a change must keep: the download pass never reads the held target (it
would stop fetching what demand asks for); every target reading goes through
`geo_target_replicas`, so both passes' readings are recorded.

### A copy over the target goes only from a holder ranked below the target's first (2026-12-17)

The count alone let every holder give its copy back at once. Proxmox, at disk pressure 0.97-1.00,
fetched the Qwen 27B's 988 MB part 0 four times between 12:22Z and 15:45Z and gave it back three
times. Each prune counted three or four holders against a target of two (`Pruning over-replicated
shard … holders=3 target=2`), and each fetch counted one (`requesting shard download … holders=1
asks_room=Some(Scarce)`). Several computers had fetched the same short part at once, and then every
one over the target gave its copy back. Four more parts did the same from 12:14Z (gemma-4-26B
part 19 twice, ornith-122b part 29, the 70B's part 78). Two other rules already ranked holders this
way: the room give-back (`spare_for_room`, `coverage::kept_by_rank`) and a cooled model's copies
(`keeps_a_cooled_copy`). Now the plain count does too:
`AutoShardManager::kept_over_the_target_by_rank`, asked in `copy_kept_because` (scan and download
pass) and in the execution re-check. Of a part's live holders, the first `target` in rendezvous
order (`RankBy::of_holders`) keep theirs, so three holders against a target of two lose exactly
one copy, whoever decides first.

Prior art: HDFS removes a block's excess replicas through one decider (the NameNode's
`chooseReplicaToDelete`), never below the block's replication. Rendezvous hashing is how holders
with no decider agree, as CRUSH places replicas.

Only a copy HELD here is ranked. Asked of a part not held (the download pass), the count decides
as before. Otherwise a node ranked first would fetch a part already at its target, and copies would
drift toward the holders the rank names. A rank-kept copy may still go for a room
(`KEPT_FOR_ITS_RANK` sits beside `KEPT_FOR_ITS_COUNT` in the room override). Test
`a_copy_over_the_target_goes_only_from_the_holder_ranked_last` fails with the rank off. Eight older
tests that assumed any holder over the target sheds now draw this node ranked below their peers
(`test_support::manager_ranked_below`). A/B: `SWARMLLM_SHED_BY_RANK=0`.

What a change must keep: every reading of "over the target, so shed" asks the rank, including the
execution re-check, or the herd comes back through the path that skipped it.

**A holder back from an absence counts over the target only once it has stayed (#660, 2026-12-21).**
The download pass counts an away holder as a copy for `HOLDER_MAY_RETURN_WITHIN` (10 min, #625); past
that the part is short and is copied again. When the away holder returned, the count read one over and
the copy made in its absence went straight back — to be fetched again at the next absence. Proxmox did
this to six parts of Gemma 4 26B twice in three hours on 2026-12-20 as this laptop came and went for
builds (~3 GB each way a cycle). `ModelRegistry::holder_just_returned` (departures kept a day) and
`HOLDER_SETTLES_AFTER` (1 h): `prune::holders_counted_over_the_target` leaves such a holder out of the
over-target count of a copy HELD here, at the scan and the execution re-check (`still_over_the_target`).
A holder that never left, or left before this node started, counts at once; a part not held here is
counted as before, so the download pass never sees a copy prune would not. Prior art: Kubernetes' HPA
adds replicas at once and removes them only after its stabilization window; BGP damps a route that keeps
returning (RFC 2439). Test `a_copy_is_not_given_back_for_holders_that_have_just_returned` fails with
`SWARMLLM_SETTLED_HOLDERS=0`.

**The fetch half (2026-12-17 ~18:00Z): a part fetched from a peer says it is coming.** Each fetch
that started the herd read `holders=1`. Other computers count a fetch under way as a holder on its
way (`peer_shard_downloads`: the download pass's candidate count, the hole repair, card ranges and
near chains). Only a HuggingFace fetch announced itself, though, and only from 5 %. A part fetched from
another computer, owner's or automatic, was invisible until it landed. Now
`NetworkManager::announce_part_progress` sends `ShardDownloadProgress` at the transfer's first ask
(0 %, before the first byte). It sends again every 5 % as chunks land
(`PartTransfer::progress_to_announce`; since 2026-12-29 one rule for every fetch, `acquisition::ProgressTold`: the owner's from
HuggingFace said it every 2 %; of ~8,000 gossiped messages heard in 3.6 h, 3,938 were of fetches under way), and after 45 s quiet on any movement, because receivers sweep
a figure that has not moved in 90 s (`DOWNLOAD_STALL_THRESHOLD`). That sweep is also what forgets a
fetch that failed. The message is built in one place, `acquisition::in_flight_progress`, which keeps
the 99 % in-flight cap. It is an existing message on an existing topic, so older peers count it too.
Prune does not read the map, so a fetch under way never makes a holder shed. Prior art: HDFS counts
a replication in flight toward a block's replicas, its pending reconstructions, re-queued after a
timeout. Two-node rig (`~/swarmllm-gate/n1217/chunkrig/`): the holder logged 73 announcements for 4
parts, each with a 0 % at the first ask. Tests: `a_part_fetched_from_a_peer_is_announced_from_its_first_ask`
(red without the start call), `a_fetch_says_it_is_under_way_then_every_step_or_after_a_quiet_spell`.
A/B: `SWARMLLM_ANNOUNCE_PEER_FETCH=0`. Two computers deciding in the same second still both fetch.
Rank the fetch too only if the field check shows that.

### A fetch lands a band below the line where prune lets the copy go (2026-12-19, FUTURE_WORK #620)

The download pass asks prune's keep question (`fetch_passes_over` → `would_shed_once_fetched`) at the
pressure the fetch lands at PLUS `prune::FETCH_HEADROOM` (2 points). Prune's keep rules draw lines in
pressure — a card's run, a near chain, a drafter below `PRESSURE_URGENT` (0.95); a spare copy and the
quiet window at `PRESSURE_NORMAL` (0.8) — and asked at the landing pressure, the pass filled a computer
to just under a line, where any small growth tipped it over and prune gave back what it had just
fetched. Field, v0.3.353 (Proxmox, 12-19, pressure 0.95 all morning): parts 30 and 31 of the Qwen3.8
27B's planned run took turns — 30 fetched at 05:20 (`pressure_urgent` true from that pass on, the
fetch in flight counted), 31 given back over-replicated at 05:51 (0.93), fetched at 06:03, 30 given
back at 06:08. Prune is unchanged: it keeps the run up to the line; only the fetch stops short of it.
Two points is ~1 GB of a 44-60 GB budget, past the half-percent a reading moves between passes; a
part bigger than the band still lands the band below the line. Prior art: the kubelet's image GC frees
from `imageGCHighThresholdPercent` (85%) down to `imageGCLowThresholdPercent` (80%); Linux's kswapd
wakes below the `low` watermark and sleeps above `high` — never filling and freeing at one line.
What a change must keep: no fetch is judged at the exact pressure prune judges by. Test:
`card_ranges::manager_tests::a_run_part_is_fetched_only_a_band_below_where_prune_lets_it_go` (red with
`SWARMLLM_FETCH_HEADROOM=0`, the A/B).

### One model people run outside the swarm gets a card run before anybody asks (2026-12-22, FUTURE_WORK #669)

**Seen**: the swarm's largest card held 144.5 GB, all its disk allowed, about 40 GB of it models no computer had
asked for in days, beside 6 of Gemma 4 26B's 30 parts and 3 of gpt-oss-20b's 21 — both named by the day's reading of
what people run. Asked, the first was refused three times of three and the second ran at 2-3 tok/s on processors;
sixteen days before, that card had answered the first at 45-51. Three rules kept it so: a model the swarm tried and
nobody ran for a day is never planned again (`unused::kept_on_the_cards`); an unasked plan takes free room alone
(#537), which a full disk never has; and the use rule gives such a model's parts back.

**The rule** (`auto_manage::outside_runs`): a computer with a card takes ONE such model a day
(`choose_an_outside_run`, once a download pass, a full disk's too): people run it outside, the swarm's cards could,
nobody asks for it now, no chain is planned for it, an origin has it, and part of it is on no card. First one no
computer can run, then the one people run most (#836), then the least missing. It must yield a run of a quarter of the model or more. `why_on_cards`
answers WHY a model is planned, and for this reason (`OnCardsFor::AnOutsideRun`) the plan is this card's alone, with no
processor tail (but a mixture one computer can run is taken whole, #836), into the free room plus what prune's last
pass said it would give back for a run of THAT model (`PartsKeptReport::rooms_for_outside_runs`; computed in prune, never in the planner: prune's keep rules ask the
planner, so it would call itself). The parts come through the ordinary room ask, one a pass
(`RoomFor::Placed`), with `RoomAsk::outside_run` set.

**What a change must keep**:
- *The victim is worth less, and a tie keeps the incumbent* (`worth_more_than(model_value)`): two popular models never
  take each other's place.
- *The copy the hash ranks first never goes*: every release keeps that one, so two computers of different releases never
  both let go of a part's last two. For this ask alone the cards-first keep (#638) steps aside.
- *Only the newest run may take given-back room*; older ones keep what they hold and fill free room. Six runs planned
  into the same room lapsed together (#537).
- *Peers are counted at what they HOLD*, never at what they might fetch: nothing on the wire names another computer's
  run. The figure is never advertised either — it reads what this owner runs (#389 (a)).
- *The keep (`prune::KEPT_IN_AN_OUTSIDE_RUN`) comes before the use rule, at any pressure*, and gives way to a model of the
  swarm's own worth more and to the storage ceiling, where such a copy goes no earlier than one on its trial.
- *Only a model the download pass may take parts of* (`may_adopt_unasked`: not switched off, no part deleted by its
  owner, trusted, a family this build runs): any other would spend the day and hold the room for parts that never come.
- *Kept across restarts* (`measured_here/outside_runs`), so a release does not reopen the day; a run ends once its model
  has been off the reading for 7 days, and a day without a reading says nothing. Runs are let go before the question
  "does this computer take runs": a card that stopped working kept them for good (#678).

A/B `SWARMLLM_OUTSIDE_RUNS=0`. Tests: `outside_runs::tests`. **Not measured on the fleet yet**: the effect expected is
that a popular model runs at all (an estimate of 14-16 tok/s on code over two cards), read from the big card's
advertised holdings after its first day on a release carrying this.

### How MUCH people run a model decides whose place it takes (2027-01-01, FUTURE_WORK #836)

**Seen**: on v0.3.372, every peer on it, the two most run models of the day's reading were refused (503,
`SwarmShortOfMemory`) from the live node at 12:03-12:11Z: Qwen4 35B-A3B (113 million downloads a month, "room for about
20 of its 40 layers") and Qwen3.8 27B (42 million, 55-57 of 64). The swarm's largest card, which has the room to run the
first alone, had its disk full of smaller models run far less. Three causes, each found in the code and, for the
third, in the log:
1. *Every model on the list was worth the same* (`use_value`: plus ONE where people run it outside), and a tie keeps
   what is here. So the first popular models a card took kept their place against any other, and the day's choice among
   the rest went to the fewest bytes missing, which is the smallest model.
2. *A mixture of experts was held to the cards' memory added up*: Qwen4 35B needs 22.1 GB by that estimate against
   20.1 GB of cards, so it was never tried, though one computer can run it with its experts in ordinary memory.
3. *Quiet for a day on a full disk, a popular model went first of all.* On 2026-12-30 08:31-08:36Z that computer's free
   disk shrank by 57 GB and it gave back the 27B's 22 parts (`Cooled`, rank 1) before models run far less, which it had
   taken a run of (rank 2).

**The rule**:
- `use_value(demand, outside)` = √demand + 1 + share, the share being 1 / √(its place by downloads)
  (`PopularSnapshot::share_of`, 0 to 1). So two models change places only where one is worth a third more
  (`ASKED_MORE_BY`): the first of the list (2.0) takes the room of any model under 1.5, the second (1.71) of those under
  1.28, and nothing else moves. Until 2027-01-02 it was √(downloads / the most run base's), which one made-up count
  would have scaled for every model on the list: ten times the largest, and every other share fell to a third. A place
  moves by one. Of that day's ten bases the two readings lie within 0.21 of one another, in the same order (1.00,
  0.61, 0.45, 0.40, 0.28 … against 1.00, 0.71, 0.58, 0.50, 0.45 …). Each ask is made with ITS model's value, room included (`rooms_for_outside_runs`).
- `worth_trying` takes a mixture also where ONE computer that runs models on a card could hold it
  (`the_swarm_could_run`, `most_memory_beside_a_card_mb`, the highest reading of 6 hours). A mixture is told by its
  manifest's tensor names (`_exps.`): a model nobody here holds has no header to ask.
- Such a run is planned whole on that computer (`takes_a_mixture_whole`, #787) where its room takes all of it, else the
  card's window as before.
- Past the storage ceiling a model people run that the swarm could run goes no earlier than a copy on its trial, whether
  or not a run of it was taken; then its value decides. So past its OWNER's limit a spare copy of such a model outlasts the
  last copy of one nobody ran for a day and nobody runs outside (weighed in review and kept: that one an origin gives
  back, while the spare copy is what the card runs; a copy on its trial already had this place). Past the disk's reserve
  alone a last copy never goes, as before.
- The rooms of all models asking are read in one go, the one worth most first, the next only of the copies that went for
  it: what goes for a model goes for any worth more. At worst, 20 models and 300 parts that would all go, 1.07 s in a
  test build (53 ms a model; `outside_runs::tests::how_long_the_rooms_take_to_read`, ignored), once a prune pass.

**What a change must keep**: the margin and the tie (shares lie between 1 and 2, so at most two such swaps follow one
another and none comes back); a copy goes only while another computer holds the part; a model off the list for a day
loses its share, never its one; demand from the swarm's own people still outweighs the list from 1 upward.

Prior art: TinyLFU admits by how often a thing is used (Caffeine, `BoundedLocalCache.admit`), a list of names is no
frequency; Petals moves a span only past `balance_quality` 0.75; Fiddler (arXiv 2402.07033) and llama.cpp's `--n-cpu-moe`
keep the experts in memory beside one card. A/B `SWARMLLM_OUTSIDE_SHARE=0` (the share and the ceiling's order),
`SWARMLLM_WHOLE_MIXTURES=0` (the mixture's halves). Tests: `outside_runs::tests`,
`unused::tests::a_mixture_is_tried_where_one_computer_with_a_card_could_run_it`. **Not measured on the fleet yet.**

### Room the disk lost is not filled again the same day (2026-12-22, FUTURE_WORK #666)

A computer whose disk is nearly full holds parts up to a limit that follows the FREE disk (a tenth is always
left free), and the free disk moves with everything its owner's other programs write. Prune gave copies back
the moment the disk was short (`copies_past_the_ceiling`, which outranks every keep rule), and the download
pass fetched them again the moment it was not. The band above is no guard: it is two points of what is HELD
(~1.3 GB here), it is asked of prune's KEEP question, and the ceiling's path never asks that question.

**Measured on this laptop's log (2026-12-21 02:47Z → 12-22 03:51Z, ~25 h, disk-limited)**: 30 parts of the
Qwen3.6 35B fetched and 20 given back, ~15 GB fetched. Between 21:05 and 21:47Z parts 36 and 37 were each
given back three times and fetched back twice: free disk 102.3-103.0 GB against a 103.1 GB reserve, then ~2 GB
more for a few minutes. The card's planned run of the model moved with it: `[28,40)` all afternoon, then
33-39, 29-39, 36-39, 38-39, none. The fetches come off other people's home uplinks, whose split replies queue
behind part uploads (#642). Three of the swarm's seven peers were limited by their free disk that morning.

**The rule**: a pass that gives a copy back while the DISK is short of its reserve — past the ceiling, or
over the target the pressure of a full disk lowered, which goes first and pays the same shortfall — records the
room the disk had for models as the pass began (`StorageReading::disk_room`: held + free − reserve, a figure
this node's own fetches and deletes do not move) in `state.models.room_lost` (`auto_manage::room_lost`, one
writer `note_room_lost`, kept across restarts). For a day a fetch is planned into the LEAST room so recorded:
`StorageReading::budget_into(FetchInto)`, the reason REQUIRED — the selection's room and pressure, the room
asked of prune, what prune measures that room against, and the room advertised to other computers' plans
(`storage_room`). `FetchInto::RoomNow` stays for a part no computer holds of a model somebody asked for (prune
never gives the swarm's last copy back for the reserve) and for the parts a computer needs to use the swarm (#518):
a swinging disk may cost one of those two twice, where waiting for the day would cost its owner the swarm. Prune
itself, the storage bar and the owner's notices read the disk as it stands. A mark is the disk's it was read on
(`same_disk`, by its size within a quarter): an owner whose disk ran short moves the data folder to a larger one.
A carrier's or a chain's part keeps to the line too — the room advertised keeps to it, so a computer without that room
is not the one elected.

**What a give-back may cost for the past (#697, the pre-release review of v0.3.358)**: the line is the least of a day,
and a large file that came and went (a game being unpacked) can leave it tens of GB under what is held, on a disk with
hundreds free. What copies given back pay first is that whole gap, so one 500 MB part could cost every spare copy, which
`part_moves` then keeps from being fetched back for a day. A part asks for room only where the gap that is the past's
alone (`StorageReading::owed_to_the_room_lost`) is no more than its own size (`first_part_wanting_room`, the one place
both the full and the not-full pass choose from); else it waits for the line to lapse. What the disk is short of NOW is
paid as before. Where more than one part of the usual size is owed, spare copies are worth no room to a plan either, here
or elsewhere (`StorageReading::room_giving_back_makes`: `storage_room`, `room_for_an_outside_run`). Test `a_part_asks_for_no_room_that_would_go_to_a_shortage_that_has_passed`.

**What a change must keep**: the budget is shaped as a disk under its reserve is — never below what is held,
with what stands past the line in `short_of_the_reserve` — or prune gives back a spare copy for a part the
fetch then refuses (#511's shape). Only the disk leaves a line: the owner's own limit moves by their hand
alone, and raising it fills at once. A dip that cost no copy holds nothing back.

**Prior art**: Kubernetes' HPA acts on the most conservative figure of a window (KEP-853; `target_hold` is the
same rule for the replica target); the kubelet holds a disk-pressure condition after it clears
(`eviction-pressure-transition-period`); a CI fleet's npm cache emptied itself 248 times in ten days around a
100 GiB free-space reserve (vitalyiegorov/tart-runner-fleet#561). Not taken: a hold doubling with each undone
fetch (BGP route-flap damping, RFC 2439) — the whole disk's room is what flaps, so holding one part back moves
the fetch to the next. **Accepted knowingly**: an owner who frees space for the node waits up to a day for it to
be filled; an hourly `DIAG: the disk has room that parts are not fetched into yet` line says so.

A/B `SWARMLLM_ROOM_LOST_HOLD=0`. Tests: `room_the_disk_took_a_part_back_for_is_not_filled_again_that_day` (its
control, without the line, fetches at once), `a_copy_a_full_disk_put_over_its_target_marks_the_room_too`,
`a_part_the_owners_limit_took_back_holds_no_fetch`,
`a_fetch_keeps_to_the_room_the_disk_last_lost`, `room_lost::tests::*` (`another_disk_has_lost_nothing`).

### A part given back is not fetched straight back (2026-12-22, FUTURE_WORK #682)

Every rule that sheds a copy has a fetch rule written to agree with it, and each time the two disagreed the same
part went round: a Qwen2.5-14B part an hour, five times (#533); ~4 GB an hour from HuggingFace (gotcha #797);
parts 36 and 37 of the Qwen3.6 35B three times in 45 minutes (#666). Each was a different pair of rules, found
after it had cost somebody's uplink. On 2026-12-22 the user saw parts churn across the whole fleet again: this
computer's share was #666's, found in its log; a pressure line crossed after a fetch and the origin's retry are two
more shapes read in the code and proven by nothing; and no other computer's could be read at all.

**The rule**: the download pass asks what this computer DID, beside what prune would do. `state.models.part_moves`
(`auto_manage::part_moves`, one writer `note_part_move`, a week, at most 512, kept across restarts) records each part
its own rules took — as `trigger_download` begins it — or gave back — as prune deletes it — with the rule that did it
(`PartMoveKind`). `fetch_passes_over` passes over a part whose last move is a give-back: as one more copy, for a day;
wanted HERE (`ShardCandidate::asks_room`: too few hold it, or a chain, a card's run or a carried model was planned over
it), 3 h after its first give-back of the week, doubled for each further one, never past the day.

**What a change must keep**: the hold never covers a part nobody holds, a hole, a part the computer needs to use the
swarm (#518; asked first) or a model its owner chose — a hold that keeps the swarm from a part it lacks costs more than
the churn. What the OWNER downloads or removes is never recorded, so never told. A retried fetch is one move.

**A part of a run waits like any other wanted here** (2027-01-01; before it, #817, 2026-12-30). A part of this computer's
card run was exempt from the hold, since a run is given up only whole (#703) and one part held back for a day would hold
back the run. Twice that exemption was the churn, both times on a card in Australia with its disk at the limit
(`fleet_report.py`). 12-29: the limit took all five parts of a small model within a second, a run of the last of them was
planned into the room that left over, fetched 116 s later, given back after 43 minutes and fetched again; so a part the
limit took waited, and its run with it. 12-31 and 01-01: a quiet Llama 3.2 3B was given up FOR ROOM, for a run worth more,
and begun again 2 and 45 minutes later, when the other run had stopped: it had left the plan the first time; the second
time the storage limit had taken part 5 of that Gemma 4 12B, a part of the 3B came into its place, and four minutes later
the limit took part 6 too. A run is given up for room only after a day unused and for one worth more, so room for it
within the hour means the other run failed, not that this one is wanted again. Now every part wanted here waits 3 h after
its first give-back of the week, then doubled, whichever rule took it, and its run with it (`whole_runs::a_part_waits`).
Keeping the run made room for in the plan (the fix first thought of) would have covered the first case and not the second.
Prior art: Kueue queues a whole group of pods again after a wait that doubles (60 s to an hour), but only one evicted for never
becoming ready (`waitForPodsReady.requeuingStrategy`); one another group pushed out is tried again at once, which is the case here.
Tests: `a_run_a_part_was_given_back_of_waits_before_it_is_begun_again`, `a_part_given_back_holds_its_run_back_for_hours_not_a_day`;
the evenings simulated in `whole_runs` (`a_full_computer_ends_an_evening_with_whole_runs`,
`two_runs_do_not_trade_the_one_room_there_is`) end as before.

**And peers say why** (`NodeCapability::part_moves`, additive, the newest 16 of the last day, bounded at the door by
`keep_part_moves_bounded`; `/api/admin/peers`, `examples/fleet_report.py`): a parts list says what a computer holds,
never why that changed. A move alone republishes nothing (`capability_news`); the next round carries it.

**Prior art**: Linux's shadow entries tell a page read straight back from a new one (`mm/workingset.c`); BGP
route-flap damping doubles a flapping route's hold (RFC 2439); Kubernetes' `stabilizationWindowSeconds`; an evicted
pod's `status.reason`. #666 did not take the per-part hold because what flapped there was the disk's room, and holding
one part back moves the fetch to the next: the two stand side by side.

A/B `SWARMLLM_GAVE_BACK_HOLD=0`. Tests: `a_part_given_back_is_not_fetched_straight_back`, `part_moves::tests::*`,
`a_full_node_gives_back_a_spare_copy_for_a_part_no_computer_holds` (the move told),
`part_moves_decode_on_either_release_and_a_reader_keeps_them_bounded`, `a_peers_part_moves_are_kept_bounded_at_the_door`.

### A card's run of layers is taken whole or not at all (2026-12-23, FUTURE_WORK #703)

A run (`coverage::card_ranges`) is worth what it runs without a gap. On 2026-12-22 the network's largest card held all 21
far parts of a 27B at 16:17Z and served them; between 22:25Z and 01:53Z this node's log shows its holdings of three models
move about fifty times (27B 44 layers to 18; gpt-oss-20b 8-7-9-11-8-6-9-13; Gemma 4 12B 16-13-19-24-28-24-19), and at the
end none of its runs was whole. v0.3.358's `part_moves` named the rules: `took_its_place` eight times, and a gpt-oss part
`gave_back_for_room` for a Gemma part. Read in the code, each checked against its holdings:

1. **The count.** A disk at its limit is always at urgent pressure, where `KEPT_IN_CARD_RUN` lapsed and the lowered target
   decided. Of its Gemma 4 26B run it held exactly the nine parts with one other holder and lacked the six with two (15 of
   15). Now a copy in this computer's run is kept from the count at any pressure under the limit, and so fetched
   (`would_shed_copy` is one answer); past the limit it goes as every copy does (`copies_past_the_ceiling`).
2. **One room, planned three times.** Every model's run was planned into the same free room; each fits alone.
   `runs_worth_fetching` is the choke point after `gather_candidates`: a run is offered only where the WHOLE rest of it
   fits, in free room beside the runs before it, or, for one run a pass and none while a run before it is still being
   finished, with what prune would give back for it.
3. **Part against part.** #534 weighed a part of one run against a part of another by their models' demand, which a chat
   multiplies by ten and half an hour halves. `run_kept_from`: a whole run that answered from here within the day, or a
   part of which was taken within it (`PartMoves::took_within`: a new run has had no day to be used in), goes for no other
   run and no scarce or carried part, only for a part nobody holds; a quiet whole run goes to a model worth
   `ASKED_MORE_BY` more; an unfinished run gives way to the ONE being finished, and to any other only where that is nearer
   whole, which is monotone: each part moved widens the gap. (A scarce part may take of an unfinished run, as of any placed copy; it asks only once no run here
   does.) Asked at any pressure: kept below urgent, a quiet run held the room of one that is begun only where all fits.
4. **Every run at once.** Parts were taken in turn across models. Now the run nearest whole first, one model's at a time.

**What a change must keep.** The run prune makes room for is remembered (`RunsHere::makes_room_for`) and asks as if whole:
a quiet run broken into by its first part is the one nearer whole, and a trade judged afresh at each part stopped there
with two broken runs (found writing the test, `a_run_begun_on_a_quiet_runs_room_is_finished`). Three more ways a begun
trade stopped or a run was locked out, found by an independent review before release: prune's 5-minute cooldown on the model
giving way read as "no room to be had" (the run made room for is exempt, and keeps its room while it waits); the hold on a
part given back (#682, 3 to 24 h) held back the whole run it belongs to (a run's part is exempt: a run goes and comes whole);
and a lapsed half-run, planned only what it holds, read as a whole one in use (`run_parts_here` keeps the run it was given).
And one found by the replay below once its disk was as full as the field's: two runs each a part short of whole kept their
parts from each other for ever, since a run was weighed as one of several until it was the chosen one and could be chosen
only by already winning. The first in line is weighed as the one being finished (`room_given_back_for`), and a run that
needs prune's room waits while one before it lacks parts, or it would take them from that one
(`a_run_waits_for_the_one_before_it_to_be_finished`).
A run is fetched by the
plan of NOW (`run_planned_here`) but kept for an hour past its last plan (`RUN_KEPT_WITHOUT_A_PLAN`): the 27B's plan lost
that card twice for 14 minutes. A computer whose lease lapsed is planned what it HOLDS (`Card::fetches_nothing`), where
it was left out of the plan and its half-run became copies for the count. The ADVERTISED room is unchanged: whether a run
is in use here follows this owner's own requests (#389 (a)); a peer that plans a run into room this computer then
refuses sees the lease lapse, as before. (A review before v0.3.359 raised it again: a full computer advertises a whole run
that answered today as room, and a run planned into it is fetched only once it goes quiet. Kept: hiding the run would tell
every peer, by the figure dropping, which model this owner had just asked for.)

**A tail without room never costs the card its window (2026-12-23, #714).** A run is the card's window and the layers its
processor carries past it (`processor_tails`, #637), and `runs_worth_fetching` took or refused the two together: with room
for the window and not the tail nothing was fetched, both leases ran out, the window's first, and two hours later the same
run was planned again. Found by the pre-release review, from the code. Now where the whole has no room and the window has,
the tail is given up for a while, as if its lease had lapsed (`give_up_a_tail_without_room` → `plan_no_tail_here`), and the
next pass fetches the window. And a window held whole IS a whole run (`run_of_the_copy`): a tail planned anew past it made
it half a run, any other's for the taking. Prior art: Volcano's `minAvailable` — the members a gang needs are placed without
those it may have. Test `a_tail_without_room_never_costs_the_card_its_window`.

**A run held whole is judged as the run that was taken, not as the plan's latest (2026-12-26).** From 18:42Z on 12-25 (its
list of moves goes no further back) Australia's full disk fetched a part of Gemma 4 12B and a part of gpt-oss-20b in turn,
every three to six minutes, 15 of its 16 last moves, for as long as it was watched; no run was ever longer than a part. How:
a card's run is planned as wide as its disk takes (`Card::disk_bytes`), and the room a computer says it has counts the copies
it could give back, this run's own among them. So a run whole at one part was planned at two a minute later, into its own
room; now half a run, with no room for the second part, it gave its place to the other model's one-part run, which became
whole, was planned at two, and gave it back. Three rules, all in `whole_runs`:
- `whole_run_here`: the run last TAKEN here (what was offered with its whole rest having room), or last seen whole, stays
  the run its parts are judged by when a plan widens it; where the plan MOVED it, for a day. `run_of_the_copy`,
  `in_a_run_here` and prune's order read it.
- `in_a_whole_run_taken_lately`: a run taken here within the day and since whole (`RunsHere::finished`) is not in the room
  ADVERTISED. Only that: its fetch was published (`NodeCapability::part_moves`), so it tells no one what this owner runs, which
  `in_use_here` would (the paragraph on the advertised room above stands for a run kept for its use alone), and so would the
  plan of the minute, which follows this owner's asks (review 2026-12-26): it reads no plan.
- `leaves_the_runs_their_room`: while a run is being finished, a further copy and a part too few hold are offered only into
  the room beside it. Belgium's computer took a further copy of a gpt-oss part into the room being made for its 27B run and
  gave it back 67 s later; two more copies took what the next give-back freed.
  Not held back: the part nobody holds of a model asked for here, or of one people run outside the swarm (#491), which asks no room and so
  was first left waiting for the run (review of 2026-12-26; test `a_popular_models_missing_part_does_not_wait_for_a_run_here`).

Prior art: Volcano's and Kueue's `minMember` is fixed when a gang is admitted; kube-scheduler's `nominatedNodeName` reserves
the room a preemption made for the pod it was made for; EASY backfill (Lifka 1995) starts a later job early only where it
does not delay the first one's reservation. Tests `two_runs_do_not_trade_the_one_room_there_is` (the replay),
`a_whole_run_stays_whole_when_its_plan_changes`, `the_room_of_a_run_being_finished_is_its_own`.

**A mixture of experts held whole beside a card is one run (2026-12-27, #787).** A card's run is as wide as the card holds layers, experts and all: 19 of Gemma 4 26B's 30 on a 12 GB card. But such a
model runs well with experts in system memory, a token reading few of them, and that computer held all of it: 68 tokens a second of code and 57 of prose alone (12-26 15:53Z). Its plan was layers 11-29, so
parts 0-10 were in no run; between then and 17:12Z they went, one at a time, for gpt-oss-20b's run (`gave_back_for_room` eight times, `took_its_place` seven). The next reply was planned over Belgium and
Australia, eight of Belgium's eleven layers on its processor: 11 tokens a second of code, 3.3 of prose (18:54Z, v0.3.362 at both times). So all of it is a run held whole (`the_whole_mixture_beside_a_card`)
while this computer, which runs models on a card, answered from it within the day. Every such computer keeps its own copy: leaving it to the one all of them rank first (the first draft) let a computer that uses it defer to one that does not,
and a peer's use is not known (#389 (a)), so neither kept it.
A hole still takes a part. Not for a dense model wider than its card: its layers on the processor set the pace (the 27B whole on that card wrote 6 tokens a second), and the cards of several computers beat it.
Prior art: Fiddler (arXiv 2402.07033) and llama.cpp's `--n-cpu-moe` leave the experts in system memory for the same reason; Petals moves a span only where measured throughput gains by it. Test
`a_mixture_held_whole_beside_a_card_stays_whole_while_used`.

**And one computer is planned all of it (2026-12-28, #787).** That rule keeps a whole copy; it brought none back. Two days later the same computer held layers 4-29 of the 30 and had been planned `4-30 (card 9-28)`:
its processor carried the layers on both sides of its card's run (`processor_tails`, #637) and stopped where another card's run began, layers 0-3 on this 8 GB card. Every reply crossed from Asia to Australia and back: 12.7 tokens a
second of code, 8.6 of prose (v0.3.366, 19:50Z), and the 35B-A3B it did hold whole, a larger model, wrote 61 and 66 from the same machine five minutes later. Giving way to a card is right for a dense model, whose
layers on a processor set the pace. So a mixture of experts is planned whole on ONE computer (`card_ranges::takes_a_mixture_whole`): a card there, a processor that carries every other layer within the 40 ms a token
a tail may cost (`TAIL_BUDGET_US`), disk for what it lacks. The one lacking least takes it, so its own fetches settle it there, and a fixed rank where two lack the same: both
are what every computer hears, while a computer's own last plan, asked first, kept two of them each fetching all of it. Where a computer holds it whole already nobody else is planned a whole copy. The other cards
keep their runs. Its layers count toward the copies wanted as a tail's do. A computer that fetches nothing loses it as it would a tail (`tail_keeps_its_place`), and the plan is the old one.
A/B `SWARMLLM_WHOLE_MIXTURES=0`. Tests `a_mixture_of_experts_goes_whole_to_the_one_computer_that_can_carry_it`, `a_mixture_nobody_holds_whole_is_fetched_whole_by_a_computer_that_can_carry_it`.

**The cost, chosen**: a full computer whose runs are all used daily takes no new one. That is the trap of every gang
scheduler, a big newcomer that never gets in; here a run nobody used for a day is anybody's, a hole still takes a part,
and the plan moves to another computer.

**Prior art**: kube-scheduler dry-runs a preemption and rejects a node where the pod would not fit with every victim gone
(`default_preemption.go`); Volcano commits evictions only once the whole gang is placed (`preempt.go`); Kueue evicts
whole workloads, and with `waitForPodsReady.blockAdmission` admits none until the last one admitted runs, against two
half-placed gangs each waiting for the other's room; Denning's working-set control (AFIPS 1968) keeps fewer programs, each with its whole set, instead of
thrashing. Petals moves a server's span only for a third more throughput (`balance_quality`): a margin alone was not
taken, since demand here swings by more than any margin.

Tests `whole_runs::tests::*`, red with `SWARMLLM_WHOLE_RUNS=0`. `a_full_computer_ends_an_evening_with_whole_runs` replays
the evening, and only as it was: a FULL disk, a run whole and in use beside two begun, every second part with one other
holder. With free room and three holders of every part the rules before #703 passed it too. By them the run in use loses a
part and none is whole. The band test of #620, whose shape was a run's part at the line, now stands on a near chain's
part (`a_placed_part_is_fetched_only_a_band_below_where_prune_lets_it_go`).

#### A run grows and shrinks with the room, around what is held of it, and never moves off that (2026-12-26, FUTURE_WORK #773)

A run is planned as wide as the room of the day (`windows`' `takes`), and the plan keeps the run it gave (`Card::before`), so that a card
part-way through one is not sent elsewhere because another card settled. Two things went wrong with that. **A run held whole that ended the model
stayed as it was for as long as the program ran**: `windows` gives the widest window from each start, and from that start none is wider than the
model's end, so the run was always one the card may take. Seen in this computer's own plans of 2026-12-26 for Gemma 4 12B and Australia's 12 GB card:
planned `[44,48)` at 01:46Z with 6.6 GB counted for it, and `[0,48)` at 04:46Z by a process just restarted. (Whether Australia's own process holds the
same short run by this rule cannot be read from here; it held those four layers and no others for as long as it was watched, with 17 GB it could give
back.) **And a run that was no longer one of the windows was forgotten**, by more room anywhere but at the model's end (the widest window from its start
is then another), and by less room anywhere (the room counted moves between 1 and 17 GB within an hour): the card chose freely, so one with room for
two parts took the two weakest of the model, gave back the two it had, and could go on so.

`keeps` is the one answer: a run part-way through and still one the card may take stays as it stood; otherwise the longest stretch the card holds OF
that run stays, inside whatever window does most now — the stretch itself where it can fetch nothing. A wider window is taken only where it lifts a
layer still short; a processor's is trimmed to what it lifts. **What a change must keep:** no plan leaves out what the card holds of its run, and a run
still being fetched keeps its size — that is what `Card::before` was for. A card that holds NOTHING of its run yet chooses freely. Found in two steps:
the first version (`bf04c48b7`) covered only a run held whole; its review the same day named the other two cases. Prior art: Petals
(`block_selection.py`) moves a span and never sizes one again — its servers fix `num_blocks` when they start — so it has no such case. Tests:
`a_short_run_held_whole_grows_with_the_room_and_never_moves` (at the model's end and in its middle), `a_run_the_room_no_longer_takes_shrinks_around_what_is_held`,
`a_processors_short_run_held_whole_grows_over_the_layers_nobody_holds`; the older `a_run_the_disk_narrowed_stays_put_while_its_parts_download`.

### A model nobody chose that has its safety training removed is not hosted automatically (2026-10-15)

> **Hosting part lifted 2026-11-01 (#389 (c))** — the owner's words: "dont filter out uncensored -
> we want to allow all models just not get carried away". Nothing automatic judges content now:
> such a model is hosted, fetched, planned a near chain and chosen as a drafter like any other, and
> given back when nobody runs it (§ "A model nobody runs is given back", below). What stands is the
> rest of this section's PICKING half: `auto` and the chat picker's default never name one the
> owner did not choose (`SharedState::unchosen_uncensored_model`, now asked only there). The
> trending list no longer leaves it out. The text below is the 2026-10-15 rule as it was.

A tester's brand-new laptop held all 8 parts of
`qwen2.5-coder-7b-instruct-abliterated-q4-k-m` within minutes of starting,
with nothing chosen, and its chat picker pre-selected it (field report
2026-10-15). Nothing was wrong in the mechanics: three peers held it, so
`update_model_trust` promoted it to `NetworkPopular`, which clears
auto-manage's trust gate, and the picker's default is the first model held
whole.

The policy now: a model whose id, name or HuggingFace repo marks it as having
its safety training removed ("abliterated", "uncensored") or as adult content
("nsfw", HuggingFace's `not-for-all-audiences` tag) —
`model::huggingface::is_uncensored_model` — is hosted, and picked, only where
the owner chose it: downloaded or pinned it (`pinned_by_user`), kept it on this
computer, made it the default model, or gave it prompt privacy by hand.
`SharedState::unchosen_uncensored_model` is the one answer. It is asked:

- in `near_chain::may_plan_a_near_chain`, so this node plans such a model no
  near chain and fetches no header for one (security review, v0.3.247; test
  `an_unchosen_uncensored_model_is_planned_no_near_chain`);
- in `copy_kept_because`, so `would_shed_copy` sheds such a copy and both
  download passes refuse to fetch it — one place, not a gate per adoption
  path (trust has four writers: `NetworkPopular`, quant siblings, the trusted
  publisher promotion, requests). It sits BEFORE prompt privacy's exemption:
  the automatic privacy rule (the default until 2026-11-09) keeps both ends of
  any model held whole, which
  would have kept two parts of a model nobody chose. A copy taken up before
  this change is given back by the same rule. Prune's checks that guard the
  swarm's copies — the replica count, busy holders, re-acquirable, the
  per-model cap — are skipped for it (`PruneCandidate::not_ours_to_host`):
  they kept it wherever three computers or fewer held it, which in a small
  swarm is everywhere. What still keeps it is the model being IN USE, asked
  through `SharedState::model_is_in_use` whatever the disk pressure — the
  skipped checks had been what kept a model's files while a reply was written
  (pre-release review, 2026-10-15; tests
  `prune_gives_back_an_uncensored_copy_nobody_chose_however_few_hold_it`,
  `prune_waits_for_an_uncensored_copy_nobody_chose_while_it_is_in_use`);
- by `auto` (`resolver::auto_model_for`), which also skips `refused_model` — an
  embedding model held whole could be `auto` (fd9b9394 missed that path);
- by the chat picker's default (`never_default` on `/api/admin/models`): still
  listed, still pickable, never pre-selected; a remembered pick of one is not
  honoured unless a conversation uses it or the reader picked it on this page.
  Since 2027-01-01 the same for a model of one to three bits a weight the owner
  did not choose (`SharedState::unchosen_last_resort`), except that `auto`, and
  with it the page, names one where no other could ANSWER: it ranks by size, and a
  27B of two bits is larger than a 9B of four (found by review before such files
  ever ran in a release). The others are planned first and these after them: as
  first written they were dropped wherever another model had all its parts in
  reach, so a 70B nobody had room for took the place of the 27B held here (found
  by review the same morning; test
  `auto_names_a_model_under_three_bits_only_where_no_other_could_answer`);
- by the HuggingFace trending list, which feeds the wishlist and what a new
  user is shown. Search still finds such a model.

Research: HuggingFace's `not-for-all-audiences` tag puts a click-through
warning before the model card, so the Hub treats it as a choice, not a ban.
That is the model followed here: never a default, always available to an owner
who picks it.

Tests: `an_uncensored_model_is_hosted_only_by_an_owner_who_chose_it` (red with
the prune rule off), `auto_never_names_an_uncensored_model_the_owner_did_not_choose`
(red with the predicate answering "never"),
`an_uncensored_model_is_told_by_its_name_or_its_tag`.

### A model nobody runs is given back (2026-11-01, #389 (d))

The swarm held 34 models on 2026-11-01, nearly all of 2024 — Qwen2.5 in nine sizes and variants,
the 0.5B in four copies — most of them this node's test models that peers had copied. Nothing gave
a model back for not being used: prune acts on disk pressure and the replica target, trust decays
after seven idle days and deletes nothing, and `update_model_trust` re-promotes any model three
computers hold to `NetworkPopular` on every tick, so a copied model kept itself trusted.

**The rule** is TinyLFU's admission (Einziger et al., ACM TOS 2017: a newcomer displaces a holding
only with a higher estimated frequency): a model is held only on evidence it is used.
`AutoShardManager::unused_verdict` (`auto_manage/unused.rs`) is the one answer, asked in
`copy_kept_because` — so prune sheds such a copy and the download pass, asking the same through
`would_shed_once_fetched`, never fetches it — and per model in the prune pass, which gives back
every part in one pass however few hold it (`PruneCandidate::nobody_runs`, the machinery the
2026-10-15 rule built: the replica count, busy holders and re-acquirable are skipped, a model IN
USE is still waited for), its projector too. As built on 2026-11-01 it answered yes only when a
fresh reading of what people run did not name the model (`SharedState::popular_outside_the_swarm`,
#389 (b)) — **superseded 2026-11-14 by the swarm's use, below** — AND the model is none of:

- **run here within the window after being watched for it** (`unused::quiet_window_secs`:
  1 day where storage is pressed, 2 days below, before the copies past two of each part go;
  `USE_WINDOW_SECS`, 7 days, before every copy goes — § "A quiet model cools before it goes"
  below; 14 days until 2026-11-14) — the record
  (`ModelUse`, `models.model_use`, saved in `model_use`) begins at this node's first part of the
  model and ends with its last; `watch_model_use`, at the start of every prune pass, folds in a
  request a worker ran (`ModelProcessPool::model_used_secs_ago`: `register_response`, which every
  execution path passes, the owner's and peers' alike — a peer's QUESTION does not count) and one
  the router took (`ModelTrustInfo::last_request_at`). A new copy has the window as its trial,
  and an upgrade gives nothing back for a window;
- **chosen by this computer's owner** (`SharedState::owner_chose`: pinned — a dashboard download
  pins — kept on this computer, the default model, prompt privacy set by hand);
- **asked for on the swarm now** (`coverage::asked_for`: the demand this node routed, or peers'
  gossip of work they served for others — so the parts carrying, a near chain and the holes rule
  fetch are always of a model asked for);
- **a reference model** (`model::reference`: testers compare results on them);
- **the drafter of a split this computer runs** (`drafts_for_a_split`: its work is counted
  toward the model it drafts for, and a drafter given back could never be fetched to be used).

~~**No fresh reading, nothing given back for want of use**~~ (superseded 2026-11-14, #452: an
offline node now gives back nothing because no computer ADVERTISES the swarm's use, below). On
2026-11-01 swarm use only ever spared: with a handful of testers it said little about what people
run, so the outside reading decided what was added and what was kept beyond use.

#### The swarm's use decides what is KEPT; the outside reading only what is TRIED (2026-11-14, #452)

**What it replaced, measured**: on the Proxmox box (44,000 MB limit, journal 11-07 → 11-14) 4,222
prune passes gave back **0** models for nobody running them: HuggingFace's list named nearly every
model held (the Qwen 3.5/3.6 family, Gemma, the 70B's base), and while no reading was fresh nothing
at all could go. Its full computers kept 57 parts "not more copies than the target" and 21 "the last
close holder in this region", so with 3-4 cards online the models people used found no room and
requests were forced over the Australia-Thailand link. The owner (2026-11-14): "nobody_runs should
be true for the swarm rather than huggingface, should have separate statistic pools" — and "we need
to be leaning much harder towards usable/popular/recent models".

**Three pools, each deciding one thing** (`unused::judge`, its `Verdict` naming the pool that decided):

- **The swarm's use — KEEP.** `SharedState::note_request_served_for_a_peer` (the one writer, past
  the pool-member and unknown-model checks) stamps `models.served_for_peers_at`;
  `watch_model_use` folds it into `ModelUse::served_for_others` (saved, moved by ten minutes) — on
  every auto-manage tick, OUTSIDE the enabled gate, or a node with auto-manage or prune off (the
  live node, an anchor) never moved its stamps and every other holder read its models as unused.
  `unused::models_served` advertises it by the DAY in `NodeCapability::models_served` (additive,
  `Option`: `None` = an older build), beside the day the node began holding each model, sorted by
  id, ≤ `ModelServed::MOST_ENTRIES` (512; `dispatch::capability_fits` refuses more, or an id over
  256 bytes). A copy held here is given back once quiet here for the window (its trial, as before)
  AND no connected holder advertises a serve within it (`SwarmUse::Quiet`). **One connected
  holder that cannot say** — `models_served` absent and a part held by its capability's
  `hosted_shards`, or no capability yet and the registry names it a holder — **or no computer
  advertising at all** (offline) is `SwarmUse::Unknown`, and nothing is given back.
  **A computer's serve outlives its dropping** (#631, 2026-12-19): `unused::ServedHeard` keeps what
  each computer last said it served of each model, and a computer not saying it now — dropped, or not
  heard since it came back — is weighed by that serve (`Word::Earlier`), toward `SwarmUse::Served`
  only. Field, v0.3.353: the Australian card was the one computer saying it served Qwen3.6 35B-A3B
  within the Proxmox box's one-day window (stamp 12-18; the others' 12-16/12-17). It dropped
  04:48:50-04:55:31; Proxmox's verdict went served → cooled and it gave six parts back at 04:50:55
  (`copies_stay=true`, part 12 inside its own planned run among them: the cooled verdict turns
  `wanted_on_cards` off, so no plan stood), the 35B's card plan came back at 04:56:24 and fetched
  four of them again by 05:03. Only the word that KEEPS is remembered — a give-back or a held-unserved
  stamp counts only from a computer saying it now (the 11-14 security review's witnesses); a stamp
  past `USE_WINDOW_SECS` is dropped, one past tomorrow never kept, ≤ 64 computers a model, and a word
  said now replaces the earlier one. Prior art: Carbonite (NSDI '06) counts the replicas on a node
  only briefly unreachable, so a transient absence triggers no repair; Ceph keeps a down OSD "in" for
  `mon_osd_down_out_interval` (600 s). What a change must keep: a computer leaving is never itself a
  reason to give back. Test: `unused::tests::a_computer_away_for_minutes_never_cools_what_it_said_it_served`
  (fails with `SWARMLLM_EARLIER_WORD=0`, the A/B).
- **This computer's use — keeps THIS copy.** `ModelUse::last_used` (the owner's and peers' use
  here) keeps the copy here and is never advertised (#389 (a)): a model the owner runs keeps the
  owner's copy, and other computers' unused copies go.
- **What people run outside the swarm — TRY.** For a model this node holds none of: fetched when
  the reading names it AND the swarm's online cards could hold it between them (or one computer a mixture, #836)
  (`AutoShardManager::worth_trying` → `unused::the_cards_could_run`: its estimate against
  `swarm_card_mb`, the download pass's once-a-cycle `global_pool_vram_mb`, 0 = unknown, anything
  goes — the 122B and 397B parts that took the 70B's room had been tried on cards that could not
  hold them; the same answer is `is_scarce`'s `run_outside`), not when the reading says nobody runs it (as before), and **never where
  the swarm tried it and nobody ran it** — a holder advertising a hold of the whole window with no
  serve in it, or a give-back for want of use within `GAVE_BACK_FOR_SECS` (two windows: prune
  writes `ModelUse::gave_back_unused` with the model's last part, `note_gave_back_unused`, and the
  record is advertised with `held_since` 0). Without this the reading would bring a model nobody
  runs back every window — the #246 loop at the scale of a whole model. **A peer's stamp is only
  its word** (security review 2026-11-14): a connected computer could list 512 new releases as
  given back and no node would try any. So "held it the window unserved" is weighed only from a
  computer holding a part (its capability's parts or the registry's — what it announced, the lever
  announcing already gives), a peer's give-back only with a second (`unused::GAVE_BACK_WITNESSES`,
  gotcha #788's rule — a model nobody runs is given back by every holder within days, so two is met
  wherever more than one held it), no stamp dated past tomorrow, and a list full at `MOST_ENTRIES`
  that stops short of a model it holds cannot say (`Word::Silent`). Guards:
  `one_computers_word_alone_never_makes_a_model_tried` and the scoring test above. **An update
  starts the record of serving for others EMPTY** (found before the release, 2026-11-14): v0.3.287
  kept only `last_used` (the owner's and peers' alike), so on the update every holder would have
  said "served nothing" and every copy idle here 14 days would have gone within minutes — idle
  replicas of models another holder serves daily included, fetched back later over the slow links.
  `ModelUse::served_recorded_since` (the first pass after the update, for a record the old build
  wrote) goes out as `ModelServed::served_since`, the first whole day the record covers where it
  began after the holding did; a holder whose record does not cover the window cannot say
  (`Word::Silent`) — Kubernetes HPA counts a pod missing metrics as fully used when scaling down.
  So a model one computer holds is judged at once (its own `last_used` is whole), one several hold
  once their records cover the window (a window after the update — 2 days on a full computer
  since 2026-11-14, below). Tests
  `a_record_from_before_the_update_records_serving_for_others_from_the_update`,
  `a_holder_whose_record_is_younger_than_the_window_cannot_say`.

**Prior art** (FUTURE_WORK #452): Scarlett (EuroSys '11) pays a base and budgets every replica above
it by demand over a long window; the kubelet's image GC and IPFS keep only what is in use or pinned
— none keeps a copy floor for content nobody asks for. TinyLFU's admission stays the frame: the
reading is what ADMITS a newcomer for a trial; only use keeps it.

**Peers' word** (P3): a peer can claim a serve to keep a model (what holding already does) or a
give-back to keep the reading from trying one (a request still fetches it); the list is bounded at
the door. Only connected computers are read.

**A model nobody holds stays usable and visible** (2026-11-14). Given back everywhere, its manifest
stays known (`cleanup_orphaned_model_files` keeps `manifest.json`) and the code that runs it stays,
but before this the request path went router → peer → cold-start wait → `NoModelLoaded` ("go and
select a model" — wrong advice), counted nothing (the router counts only a request it takes), and the
dashboard's ghost filter dropped the row. Now **`SharedState::no_route_error`** — the one last answer,
every surface — for a known model whose parts no computer in reach holds
(`a_reachable_computer_holds_a_part_of`: `part_has_a_holder_where` + `holder_standing`, #333's
reading) answers `ModelIncompleteInSwarm` over all its layers (the hint: get its parts from its
card), counts the request in `model_request_counts` and wakes the download pass — `asked_for` beats
`unused_verdict` and the give-back record. Counted here only (the owner's use is never gossiped), so the
ring's share of parts comes back on its own; the owner's whole copy comes from the dashboard. The
listing marks such a model `held_before` (`unused::held_before`: this node's give-back record and
every connected computer's advertised one, while remembered — `GAVE_BACK_FOR_SECS`; the latest
serve any of them saw) and the dashboard shows it in a folded group, "No computer holds these now",
with "Get it again" (`POST /api/admin/models/:id/add`). Tests:
`resolver::tests::a_known_model_nobody_in_reach_holds_is_told_so_and_counted_as_asked_for`, the
`held_before` half of `prune_gives_back_a_model_nobody_runs_however_few_hold_it`.

What a change must keep: a held copy is never judged by the outside reading; the swarm is judged
only where every connected holder can say; the owner's use is never advertised; the give-back is
remembered past its last part. Tests: `unused::tests::*`,
`scoring::fetch_what_prune_keeps::{a_model_nobody_runs_is_given_back_and_each_kind_of_use_keeps_it,
a_model_the_swarm_tried_and_nobody_ran_is_not_fetched_on_popularity_alone,
prune_gives_back_a_model_nobody_runs_however_few_hold_it,
a_held_model_is_watched_from_its_first_part_and_forgotten_with_its_last}`,
`dispatch::capability_fits_tests::a_capability_listing_more_served_models_than_a_node_could_is_refused`.

#### The window follows the disk (2026-11-14)

**What it replaced, measured**: one `USE_WINDOW_SECS` of 14 days whatever the disk. With every
holder updated to .288 that day, `served_since` (above) left every model several computers hold
"cannot say" until ~11-29, and a full computer kept two weeks of what nobody ran: the Proxmox box
(disk pressure 1.00) wanted 1,458 MB for a Qwen3.6-35B-A3B part and could free 384 (`DIAG: no copy
given back for room`), holding parts of `ornith-1.5-122b` no card in the swarm can run; Jeff's
16 GB 5080 sat at its 392 GB limit with parts of the 122B and the 397B. The owner: "we need to be
pruning more aggressively at this scale, so nodes make room for usable models faster".

**The rule as built that day** (superseded 2026-11-15 by § "A quiet model cools before it goes"
below, which keeps everything else here): `unused::use_window_secs(disk_pressure)` — every copy
went after **2 days** from `prune::PRESSURE_NORMAL` (0.8 — where prune stops keeping a spare copy),
**7 days** (`USE_WINDOW_SECS`, trust's idle week) below it. The same window
decides this copy's trial, its quiet here, the swarm's serves (`swarm_use_of`'s `window_from`) and
whether a holder's record covers it (`served_since`) — so an update's blind spot lasts one window
(2 days on a full computer). `GAVE_BACK_FOR_SECS` stays fixed whatever the pressure (14 days, two
of the 7-day windows — 28 before 2026-11-14, when the window was 14): a computer whose disk
eased must not fetch back what it gave back while pressed. A NaN pressure reads as room. The pass
reports which pool decided each model held here (`unused::Verdict`, `UsesReport`: `DIAG: models
held here, by what the use rule says of each`, every 10 min, and the diagnostics report's storage
section), and `/api/admin/peers` shows each peer's `models_served` — the input every verdict reads.

**Prior art**: the kubelet's image garbage collection (KEP-4210) — an image unused for
`imageMaximumGCAge` goes whatever the disk; above `imageGCHighThresholdPercent` (85%) unused images
go least recently used first, with no age asked past `imageMinimumGCAge` (2 min). Ours keeps a
short age even when pressed: a model run every day (the AU tester's nightly script, the swarm's
steadiest use) survives one missed night, and the swarm's word is a day stamp.

What a change must keep: one window per decision, from the pressure that decision is judged at; the
give-back memory independent of it. Tests: `unused::tests::a_quiet_copy_cools_before_it_goes`,
`the_verdict_names_the_pool_that_decided`, the pressed half of
`a_model_nobody_runs_is_given_back_and_each_kind_of_use_keeps_it`.

#### A quiet model cools before it goes (2026-11-15)

**What it replaced**: the window above gave EVERY copy back at once — every holder judged the same
swarm-wide word over the same window, so a model nobody ran for two days left the swarm whole, from
every computer in the same pass; a request for it then waited on HuggingFace for every part. The
owner: "2 days is still too long", and "we need to ensure the pruning doesnt just, remove all
parts. it needs to be smart".

**The rule** — two steps (`unused::Verdict::Cooled`, then `Unused`):

1. **Cooled** — run by nobody here and served by no connected holder for the QUIET window
   (`unused::quiet_window_secs`: **1 day** from disk pressure 0.8, `PRESSED_QUIET_WINDOW_SECS`;
   **2 days** below, `QUIET_WINDOW_SECS`), but not for the week (`unused::cools`, which asks the
   week only of a quiet copy held here). Every copy of each part goes but TWO
   (`coverage::COOLED_COPIES`): the part's live holders ranked first for the MODEL
   (`coverage::keeps_a_cooled_copy`, rendezvous by the model, not by the part (`coverage::RankBy`) —
   a model three computers hold whole keeps two whole copies on two of them, never its parts
   scattered over three; a holder gives back only once two holders it ranks above itself hold the
   part, so the first two, which see fewer above them, never do). **Beside the hash's two, the first two
   with CARDS ranked first keep theirs too (#638, 2026-12-21)**: `coverage::OnCards`, built only by
   `AutoShardManager::on_cards` from what each holder advertises (`NodeCapability::models_run_on_card`,
   this node by its own last broadcast), is a REQUIRED argument of `keeps_a_cooled_copy` and
   `keeps_the_first_cooled_copy`, and a holder keeps where EITHER order keeps it (the first likewise).
   Why: ranked by the hash alone, a quiet model kept its copies on processors as readily as on the
   card whose run made it fast. On 12-19 the Australian 3060 gave back the 35B-A3B run every node's
   card plan gave it while two Italian processors, a US one and a nearby one kept theirs, and the next
   request would have run the processor zigzag. Why BOTH orders and not the card order alone: a
   computer of an older release ranks by the hash only, and a card ranked first by one computer
   beside a processor ranked first by another could both give their copies back. Kept by both, nothing the
   hash keeps is ever given back, so any mix of releases keeps at least the hash's two. No feature
   bit is spent (one is left). Narrowing to the card order alone later is safe too, since both rules keep the
   cards' two. Cost: up to two more copies of a quiet part where its cards are outside the hash's two,
   until a room ask takes the second. Prior art: Raft's joint consensus (during a membership change a
   decision needs both the old and the new configuration); HDFS chooses which excess replica to
   delete by policy (`BlockPlacementPolicy::chooseReplicasToDelete`). Tests
   `a_cooled_part_keeps_its_cards_copies_beside_the_hashs_two`,
   `a_cooled_models_copy_on_a_card_stays_beside_the_hashs_two` (prune keeps the card's copy, red
   without the card order). A/B `SWARMLLM_COOLED_CARDS_FIRST=0`. The download pass asks the same
   (`cooled_copy_kept_because`: a part not held here is never fetched). The FIRST of the two stays
   for the week whatever room is asked (`coverage::keeps_the_first_cooled_copy`,
   `KEPT_AS_THE_FIRST_COOLED_COPY`, re-checked at execution against the live holders — pre-release
   review 2026-11-15: with both keepers full and a room asked on each, the two gave a model's last
   copies back in the same pass; HDFS deletes excess replicas down to its minimum, never the last).
   **The cards' first copy yields to a run people want (2026-12-26)**: with three cards in the network, each was ranked
   first of nearly every quiet model's holders, and the largest card's disk was full of small models (12-25, from what
   each computer tells: ten, ~40 GB of 139, that no computer had run for two days; it said it could give back 0.4 GB, and
   its runs of the 27B and Gemma 4 12B were planned one to seven layers wide). That the card order is what kept
   them is read in the code, not on that computer: its `StorageRoom::kept` (below) will say. For a run of layers of a model worth more
   (`worth_more_than`), and in the advertised room, the card order steps aside, as it does for an outside run (#669):
   the copy the HASH ranks first still stays, as every release keeps it, and the quiet model
   must be one some computer could run alone (`one_computer_could_run`; a header not here is "cannot tell", and keeps).
   What #638 is for, a card's share of a model only a split runs, is untouched. Prior art: HDFS storage policies (cold blocks on
   the plain tier, the replica count unchanged). `cards_keeping_a_cooled_copy` is the one answer, as a copy is chosen and
   again as it goes; a carrier's ask (`RoomAsk::carries`) is answered as the advertised room was, or it would be promised a
   copy the check at deletion keeps (review 2026-12-26). A/B `SWARMLLM_COOLED_CARDS_YIELD=0`. Test
   `a_cards_copy_of_a_small_quiet_model_goes_for_a_run_people_want`.
   The SECOND goes only for the room a part somebody wants asks for (`RoomAsk`, not of its own
   model), and only where an origin could give it back (`SharedState::can_fetch_shard_from_origin`,
   else `KEPT_NO_ORIGIN`) — `prune::room_order` gives such copies back after what goes anyway and
   before the copies the replica count keeps, the model quiet the LONGEST first
   (`CooledCopy::Kept { quiet_since }`) and one model's parts together, so a room leaves at most
   one model partly held; the room is still all or nothing (`room_this_pass_could_make`, which
   counts every cooled copy with no floor).
2. **Unused** — quiet for `USE_WINDOW_SECS` (7 days) at any pressure: every copy goes, as before,
   and it is remembered as given back (`note_gave_back_unused`, with the last part — a cooled copy
   that was this node's last part notes it too) — but the two copies a cooled part would keep stay
   where no origin could give them back (`prune::unused_copy_kept_because`, `KEPT_NO_ORIGIN`: no
   known HuggingFace upload, or this node offline).

The room advertised to other computers (`RoomAsk::advertised`) asks `cools_whoever_asked`: the
quiet window over what other computers can see alone — this node's serves for others, never the
owner's use (#389 (a)).

**Why a day and two copies, not six hours and one** (the research run the same morning, before the
first version reached a release; it had shipped to main as 6 h and one copy): the swarm's word is a
DAY stamp (`ModelServed`) and people use models on a daily cycle — the AU tester's nightly script is
the swarm's steadiest use — so a six-hour window read a model served every night as quiet in the
hours before each night's run, gave its copies back and fetched them again after it (tens of GB a
day for a 70B); and the swarm snapshot that morning (03:06Z, 8 computers, all on .289) had nearly
every computer past 0.8 (macmini 0.84, AU 0.85, three full), so the pressed window IS the swarm's
window. One copy is not a copy the swarm can count on: Ceph treats `size 2` as already at risk,
Carbonite (NSDI 2006) and Tahoe-LAFS find home computers away for hours to days at a time, so the
one keeper being off made a cooled model unrunnable until it came back. Caches and replica
managers hold what was used or fetched within about a day — the kubelet's minimum image age, S3's
minimum storage durations, Carbonite's timeout masking transient absence. A model no origin could
give back is never let go of whole — IPFS keeps what is pinned, HDFS deletes into a trash first;
Dynamo's eventually consistent membership is why a stale view must not be trusted to have another
copy somewhere (the two kept are counted from the registry this node sees).

**Prior art**: ERMS (Cheng et al., IEEE Cluster 2012) adds replicas while data is hot and removes
the EXTRA ones once it cools, keeping the data — the shape here; the kubelet (KEP-4210) above gives
the least recently used first under pressure and every unused image past a maximum age, which the
week is. Rendezvous hashing (Thaler & Ravishankar 1998) is why every holder agrees on the keeper
with no coordinator.

What a change must keep: two copies of each part of a cooled model on the swarm until the week or
a room ask — a keeper's copy goes only while its candidate makes room (`still_spare`, and
`room_this_pass_could_make` counts it only then: a room note that lapses mid-pass leaves it), and
only where an origin could give it back; the last copies of a model with no origin kept past the
week; the keepers ranked by the model; a cooled part not held here never fetched; the advertised
room never reading the owner's use; a window no shorter than the day the swarm's stamps measure;
the operator's configured `--shards` range asked BEFORE the use rule (review 2026-11-15: after it,
the cooled step took the range in one pass). Tests: `unused::tests::{a_quiet_copy_cools_before_it_goes,
only_a_quiet_copy_held_here_cools}`, `coverage::tests::a_cooled_model_keeps_two_whole_copies_on_the_same_holders`,
`prune::room_all_or_nothing_tests::a_cooled_model_gives_its_room_least_recently_used_first`,
`scoring::fetch_what_prune_keeps::{prune_gives_back_a_cooled_models_extra_copies_and_keeps_two,
a_configured_shard_range_is_kept_past_the_use_rule}`, and the no-origin half of
`a_model_nobody_runs_is_given_back_and_each_kind_of_use_keeps_it`. With the keeper rule off, the
first and that one fail (checked 2026-11-15).

#### An owner's fetch lapses after a week unused where storage is pressed (2026-11-15; a week since 2026-12-01)

**What it replaced**: `SharedState::owner_chose` exempted every model whose `pinned_by_user` was
set — and a dashboard download sets it, with no way to unset it but deleting the model. A test of
the use rule on this project's own node (its data hard-linked into a probe run as the node, the dev
build, pressure 1.00 from the disk's 10% reserve) found all 31 models held exempt as "its owner
chose it", 254 of 254 parts: no rule, the use rule or any other, could ever give back a model the
owner had once downloaded, however many months it sat unused on a full disk. The owner: "its got
loads of models that are outdated or havent been used for months".

**The rule**: the owner's choices split in two. `SharedState::owner_keeps` — "Keep on this
computer", the default model, prompt privacy given by hand — never lapses. `owner_fetched` (the
download pin) lapses in the use rule alone (`unused::owner_fetch_lapsed`, asked by
`AutoShardManager::unused_verdict`): at disk pressure ≥ `PRESSURE_NORMAL` (0.8) and once nobody
has run the model here — a request here or one served for a peer, `ModelUse::last_used` — for
`unused::OWNER_FETCH_LAPSES_SECS` (30 days) since it was first watched. The model is then judged as
any other: kept while the swarm runs it, cooled to two copies, given back whole after the week —
the last copies of one no origin could give back never — and it stays listed and comes back when
asked for. The give-back reason says the owner fetched it and how long it went unused. Everything
else that reads the owner's choice (the room this computer advertises, `cools_whoever_asked`; the
whole-model room rule; the uncensored default) still reads `owner_chose` whole: the lapse reads
the owner's own use, which no other computer may learn (#389 (a)).

**Prior art**: Windows Storage Sense makes a OneDrive file not opened for 30 days online-only (the
Windows 11 22H2 default) and never one marked "Always keep on this device"; Android's auto-archive
removes an app nobody used when storage is low, keeps its icon and re-downloads it on a tap while
the store lists it. Both give back only what can be fetched again, keep an explicit keep, and act
only when storage is short — the three conditions here.

What a change must keep: "Keep on this computer" never lapsing; the lapse only under pressure and
only past a month from the later of the watch's start and the last use; the advertised room never
reading it. Tests: `unused::tests::an_owners_fetch_lapses_after_a_week_unused_where_storage_is_pressed`,
the fetch half of `scoring::fetch_what_prune_keeps::a_model_nobody_runs_is_given_back_and_each_kind_of_use_keeps_it`.
Records began with #389 (d)'s watch (2026-11-01), so the first fetch lapsed on 2026-12-01.

**2026-12-01 — a week, and prune's per-part rule reads the lapse too** (#531; user: "ensure the pruning
and auto manage system works so we can move forward properly", "we keep hitting this issue"). This
project's node sat at its 100 GB budget (`held_mb=99863`) with every part kept by a rule — 101 of 180 by
"the user pinned the model" — and refused room every pass to the models the swarm asked it to hold
(`a part asks for room and prune gave none back … candidates=0`: Ornith 1.5 9B ×16 in a day, Gemma 4 12B
×12, Qwen3-30B-A3B, Qwen2.5-14B). Every pinned model had been run within the month, so the 30 days freed
nothing; several had not been run for 9-14 days. Two changes: (1) the lapse is the swarm's own week
(`OWNER_FETCH_LAPSES_SECS = USE_WINDOW_SECS`): a model its owner runs every week keeps every part; (2)
**prune's per-part pin check read the bare pin**, so a lapsed fetch of a model the swarm still runs —
the use rule's verdict for it is "kept", which falls through to the per-part rules — kept EVERY copy,
never counted against the target. Both now ask `AutoShardManager::owner_choice_holds` ("Keep on this
computer" always, a fetch until it lapses); the room this computer advertises reads `owner_chose` whole
(the lapse follows the owner's own use, #389 (a)). Prior art: macOS's "Optimize Mac Storage" removes the
least recently opened iCloud downloads when space is needed and never one set "Keep Downloaded"; Storage
Sense offers 1, 14, 30 or 60 days. Test `scoring::fetch_what_prune_keeps::a_lapsed_owners_fetch_keeps_no_more_copies_than_any_other_model`
(a fourth copy of a part of a model a holder served yesterday, fetched here and not run for 8 days, goes
at pressure 0.9; red with the bare pin read back, 2026-12-01).
Live (2026-12-01 08:47-09:07Z, the fixed build as this project's node): six minutes in, prune gave back the
two models whose download had lapsed — Qwen3.5-9B whole (three other holders of each part) and a stray copy
nobody ran — 5.1 GB, and the download pass filled it with the parts it had been refused (Qwen2.5-14B ×7,
Qwen3-30B-A3B ×3); the parts kept by a pin fell 101 → 94. The models run within the week stayed.

#### "Stop keeping it for me" hands a model to the use rule; Remove stays "never again" (2026-11-19)

**What it replaced**: an owner done with a model had one control, Remove. It deletes the parts AND
records every one as removed by the owner (`removed_by_user`, persisted), which stops auto-manage
fetching them again until the owner asks for the model again. Cleaning this project's own node of
15 older models that way (2026-11-19) struck them all for good: had the swarm's demand for one come
back, this computer would never have held it again. The owner: "the stop keeping it for me option
and letting use and popularity decide would be better than perma striking. there should be an
option for users to NOT download parts of models etc though, so they can manually remove of course".

**The rule**: two ways to let a model go. **`SharedState::let_use_decide`** ("Stop keeping it for
me", `POST /api/admin/models/{id}/let-use-decide`) forgets the owner's download pin
(`pinned_by_user`, stored; a `Pinned` level goes back to `Discovered`, a level earned by use stays),
"Keep on this computer" and the model's removal records, and deletes nothing: from then on the use
rule decides (#452), and prune gives the parts back once nobody runs it and other computers hold
it. The default model and "Start and finish on this computer" turned on by hand stay the owner's
(`owner_keeps`) and are answered `still_yours`. **Remove** keeps its records: it is the owner's "do
not download its parts again". The pin has one writer, **`SharedState::owner_fetches`** (the
dashboard's Download and a HuggingFace download), and one way back, `let_use_decide`. The dashboard's
Download now also forgets the model's removal records, as the HuggingFace path did; kept, they would
have stopped the parts coming back once the use rule had given them back.

**Prior art**: Windows Storage Sense's "Free up space" beside Delete (an "Always keep on this
device" file goes online-only and comes back when opened); iOS's "Offload App", which keeps the
app's place and fetches it again on a tap. Both keep deletion as a separate, deliberate act.

What a change must keep: Remove's records honoured until an equally explicit request; "Stop
keeping it for me" deleting nothing; the list's `kept_for_you` (download pin or "Keep on this
computer") deciding when the dashboard offers it. Tests:
`removed_shards::tests::letting_use_decide_forgets_only_what_the_owner_chose_for_that_model`,
`the_owners_download_is_stored_and_letting_use_decide_undoes_it`.

**One quantisation per model** (#389 (e)) follows: the reading names one file per base
(`popular::pick_file` — Q4_K_M, Q8_0 at 2B and under), so a second quantisation of a base people
run is held only while it is used or chosen.

What a change must keep: one predicate, asked by both passes (gotcha #795's loop); the record
starts only from a held part, so "unused" is never claimed of a span nobody watched; a model in
use is never deleted under it. Tests (`scoring::tests`):
`a_model_nobody_runs_is_given_back_and_each_kind_of_use_keeps_it`,
`a_reference_model_is_never_given_back_for_want_of_use`,
`prune_gives_back_a_model_nobody_runs_however_few_hold_it`,
`prune_waits_for_a_model_nobody_runs_while_it_is_in_use`,
`a_held_model_is_watched_from_its_first_part_and_forgotten_with_its_last`,
`an_uncensored_model_is_hosted_like_any_other`; `unused::tests::*` for the window.

**The use rule never leaves a HOLE in a model people run outside the swarm (2026-12-05, #491).**
A cooled model leaves the swarm part by part, for the room others ask; a model one computer holds
alone leaves whole, but one spread over several left holes behind — Qwen3.6 35B-A3B's 10-39 and
Gemma 4 31B's 19-59 from 11-20 on — and a model with a hole runs nowhere, so nobody ran it, so the
use rule fetched none of it again: two of the five models between answered "no reachable node
holds" for two weeks. An unserved ask could not be the repair's signal: published, it names a
model one owner wanted to every peer and is an abuse lever (#389 (a)). So the repair keys on a
PUBLIC count, as HDFS re-replicates on the NameNode's count whoever reads: a part no computer holds
of a model the day's reading names (`popular_outside_the_swarm`, no card clause) whose other parts
other computers hold (`coverage::held_in_part_elsewhere`). Prune keeps that part's one copy past
the use rule (`prune::popular_models_last_copy_kept_because` — the holder ranked first for the
model, so two never let go in the same minute) and gives it for another model's room where an
origin could give it back; the download pass fetches such a hole into FREE room only (no
`RoomFor`), at most `coverage::HOLE_REPAIR_BYTES_A_DAY` (4 GiB) a computer a day — HDFS's
`replication.max-streams` and Ceph's `osd_max_backfills` bound the same work. #452 holds: what
people run outside the swarm still fetches no FURTHER copy, and a model nobody else holds a part of
still leaves whole. **A hole is read off the registry, on both sides** (pre-release review, 12-05): the keep rule,
asked of a part not held here, once counted CONNECTED holders while the allowance read the registry — a part whose
holder this computer was not connected to (met through gossip, or restarting into an update) was fetched by every
computer with room outside the allowance, and shed again when its holder was back. Both ask
`coverage::nobody_else_holds_or_fetches` (registry holders and peers' downloads, scope-filtered); a holder this
computer loses leaves the registry at the disconnect or the stale sweep — HDFS re-replicates a block only once its
DataNode is declared dead. Prune's own copies still count live holders: there an absent one keeps MORE. The
allowance is charged once per part a day (`HoleRepairs::take`): selection runs before the metered check and any
transfer, and charged per choice a metered day or one failed fetch spent it. Tests: `scoring::tests::a_popular_models_last_copy_stays_while_others_hold_the_rest`,
`a_hole_in_a_popular_model_is_fetched_within_the_days_allowance`,
`coverage::tests::the_days_hole_repairs_stop_at_the_allowance`.

#### The storage limit is a ceiling, and a model asked for more takes room (2026-12-17, #452)

**What it replaced**: two rules that each looked safe and together froze a full swarm. (1) Past its
limit a node kept every copy a rule kept — "a local disk preference is not worth under-replicating the
network" — and said so hourly: Kubo's shape, pins past `StorageMax`, which the node can then never get
under. (2) A part asking a full node for room could take only a copy with MORE live holders than the
room's floor of two (`floor_for_room`), and a cooled model's first copy stayed for the week whatever
was asked. In a swarm of six, nearly every part has two holders or fewer.

**Measured on 2026-12-17 (~06:50Z)**: US `6871fc97` held 92,745 MB against its 80,000 MB setting; the
Proxmox box 44,660 against 44,000 — kept: 50 parts "not more copies than the target, not given back for
room: too few other holders", 22 cooled models' first copies, 6 carrying, 2 region. This node refused
a room of 508 MB for Gemma 4 26B (asked for) on 75 parts of two holders or fewer, 26 the owner's, 23
first cooled copies, 13 carrying — every pass, at disk pressure 1.00. Gotcha #1229 had BE at 52,494 MB
against 30,000 on 12-02.

**The rule**:
- **The ceiling** (`AutoShardManager::ceiling_excess_bytes`, `copies_past_the_ceiling`): over the limit
  on disk, or with the disk short of the share it always leaves free, every part held here is listed
  after what goes anyway, in `prune::ceiling_order` — the use rule's verdict (`use_rank`: nobody runs it,
  cooled, on trial, cannot say, served, run here, asked for), then a part other computers also hold before
  a sole copy, one an origin could give back before one none could, the model asked for less, the part
  with more holders — and goes while the node is still over. Only `kept_whatever_the_storage` (prune off
  for the model, a locked part, a pool pin, the `--shards` range), the owner's choice
  (`owner_choice_holds`), work in hand (an answer reading it, its model answering, a download writing
  it) and prompt privacy's ends of a model still in use stay. Every part held is listed — those listed for
  a room too: a room the pass cannot complete skips its copies, and the first draft had left them off the
  ceiling's list, so copies more worth keeping went instead (review 2026-12-17). A part goes once a pass
  (`given_back`); the excess is counted down by the bytes each deletion frees, never re-read from the disk
  (whose free space does not move while a deleted file is still open). Copies past the ceiling never count
  as room under the limit (`room_this_pass_could_make`).
  The warning is now "every part left is kept by its owner's choice", once a pass ends still over with
  nothing at work (`KeptBy::kept_at_work`); its "nothing can be removed without leaving the network short"
  texts went with the rule that made them true.
- **Room for a model worth more** (`RoomAsk::worth_more_than`, `asked_less_than`, `copy_floor`): a
  copy of a model worth less than the model asking, by `ASKED_MORE_BY` (a third), goes for its room
  down to ONE other live holder — the part stays on the swarm, and `kept_by_rank` at that floor keeps the
  holder every computer ranks first, so two judging at once never both let go. A cooled model's first copy
  still stays for the week (the second keeper may give its copy in the same minute; a first draft let it
  go and the review of 2026-12-17 caught the hole); past the ceiling it goes. Never for the room this
  computer advertises (its value is no model's, #389 (a)); never for a model nobody asks for or runs
  outside the swarm. The floor, the room's sum and the re-check before a copy goes read one `copy_floor`
  (the candidate carries `asked_less`).
- **One value per model** (`AutoShardManager::model_value` = `use_value(demand_for, outside_share)`: the
  demand by its square root, plus one and its share where people run it outside the swarm and the swarm
  could run it, `worth_trying`; the share since 2027-01-01, #836). The room swap, a model held whole (#400), a placed copy (#534) and the
  ceiling's order all weigh it; the download pass ranks by `1 + use_value` — never the holder count (a
  model held widely and run by nobody drew copies ahead of one people use). Outside popularity counts
  because the first build of this fix still refused Nemotron 3.5 Bolt's 99 MB on the Proxmox box (on
  trial for what people run elsewhere, asked for by nobody in the swarm yet) on 54 parts of models nobody
  used: a newer popular model could not take an older unused one's place (2026-12-17 ~08:21Z, on
  `4fc08d6d1`). Guard `a_model_people_run_outside_takes_the_room_of_a_copy_nobody_uses` (red with the
  copy's side on raw demand).
- **The swarm's last copy of a part goes last, and not always** (a second review of the whole change,
  2026-12-17, before it shipped). `AutoShardManager::keeps_the_parts_last_copy` — this node is the part's
  only live holder, or the one every computer ranks first (`kept_by_rank` at one, the holder a room swap's
  floor of one leaves the part on) — is the ceiling's "last copy". Three holes it closes, each reasoned
  from the first build's code: (1) a computer swapped its copy away because the other holder ranked
  first, while that holder, over its own limit, counted two holders and gave its copy back in the same
  minute; (2) a model no origin could give back lost its last copies to the limit, "no origin" being only
  the third sort key — now such a copy stays (`KEPT_LAST_COPY_NO_ORIGIN`), as `KEPT_NO_ORIGIN` keeps them
  under the limit; (3) the disk's free-space reserve, short because the owner's other files grew (this
  laptop's build caches), counted like the owner's limit, so each gigabyte of caches would have deleted a
  gigabyte of the swarm's last copies — now only the owner's own limit takes a last copy
  (`prune::last_copies_may_go`, `KEPT_LAST_COPY_FOR_THE_RESERVE`), Ceph's operator `full_ratio` against
  the disk's own state. A copy that became its part's last between the scan and the delete waits for the
  next pass (`ceiling_copy_still_spare`). The hourly toast, which says the parts left are the owner's own
  downloads, shows only when an owner's choice kept one (`KeptBy::kept_by_the_owner`); else a `DIAG:` line.
  And the card pool a model is weighed against (`the_cards_could_run`, read by `model_value` and the trial
  verdict) keeps its highest reading for six hours (`unused::card_pool_held`, `CARD_POOL_HELD_FOR`): a card
  computer restarting flipped a model's value by one, enough for a swap to thin its copies and the fill to
  fetch them back — Kubernetes' autoscaler acts on the highest recommendation of its stabilization window.
  Guards: `past_its_limit_the_copy_the_swarm_keeps_last_goes_last`,
  `past_its_limit_the_last_copy_of_a_model_no_origin_has_stays` (each red with its change off),
  `only_the_owners_limit_takes_the_swarms_last_copy`, `a_copy_that_became_its_parts_last_since_the_scan_waits`,
  `the_owners_toast_is_shown_only_for_the_owners_choice`, `the_card_pool_keeps_its_peak_through_a_restart`.
  Accepted knowingly: a tie in value (two models run outside, asked for by nobody inside) swaps nothing
  (TinyLFU keeps the incumbent); a model dropping off the day's outside reading loses its one; a stale
  reading (`None`) adds nothing to any model alike; the swap leaves a less-used model on one holder, below
  `COOLED_COPIES`' two.

**Prior art**: TinyLFU's admission (Einziger et al., ACM TOS 2017) — a newcomer evicts only a victim it
beats; GDSF / LFU-DA (Cherkasova, HP Labs 1998) — one value per object, scarcity a weight, so a full
cache always has a victim; Petals' `block_selection.py` (`balance_quality = 0.75`: move only for a third
more throughput, never uncover a block); Cohen & Shenker (SIGCOMM 2002) — copies by the square root of
demand, and counting holders as demand makes content popular for being held; Ceph's `full_ratio` and
HDFS-11295 (an over-replicated block loses the copy on the fullest node) — capacity outranks
replication; Kubo's GC — pins past `StorageMax` keep a node over it for good, which is what we had.

**What a change must keep**: the owner's choices stay past the ceiling; a swap never takes a part's last
live copy (`FLOOR_FOR_A_MODEL_ASKED_LESS` = 1 other holder); the margin (`ASKED_MORE_BY`) keeps two
models asked for alike from trading one room back and forth; the download pass still asks
`would_shed_copy` (gotcha #795), so a part the swap would give back is not fetched. Guards (each red with
its change switched off, 2026-12-17): `room_wanted::over_its_limit_a_computer_gives_back_the_least_used_copies_until_it_is_under`,
`past_its_limit_the_owners_own_choice_stays`, `a_model_asked_for_more_takes_the_room_of_a_copy_with_one_other_holder`,
`prune::room_all_or_nothing_tests::{the_ceiling_gives_back_the_least_used_copies_first, a_model_asked_for_more_relaxes_the_floor_to_one_other_holder, a_room_the_pass_cannot_complete_takes_no_copy}`,
`past_its_limit_a_room_it_cannot_make_leaves_the_least_used_copies_first`,
`past_its_limit_the_ends_prompt_privacy_needs_stay`,
`fetch_what_prune_keeps::a_room_ask_takes_the_second_cooled_copy_never_the_first`,
`holes_first::a_further_copy_of_a_model_people_use_outscores_one_only_held_widely`.

### What people run is read from outside the swarm, every day (2026-11-01, #389 (b))

The HuggingFace watcher adopted from `library=gguf&sort=downloads&limit=100`, whose top on
2026-11-01 was MiniLM, BERT, bge, audio and image repos — HuggingFace counts every GET of a weight
file (`docs/hub/models-download-stats`), so automated pulls of small models lead it — at 100,000
downloads (10,000 from a trusted publisher). `HfWatcher::refresh_popular_if_due` reads, once a day,
GGUF repos with their GGUF facts (`?filter=gguf&expand[]=gguf`, `popular::HF_POPULAR_URL`): only
families this build loads, only chat pipelines, summed PER BASE MODEL
(`base_model:quantized:<repo>`), the top three per size tier (3/6/12/24 GB at Q4_K_M), each held
as ONE upload — the trusted publishers' order (`model::canonical`'s), an upload adoptable only on
its OWN downloads and a day old (the watcher's anti-pump rule) — and one file. On 2026-11-01 that
read Qwen3.8-27B, Qwen3.6-35B-A3B, Gemma 4 12B / 26B-A4B, Qwen3.5-9B / 4B on top whether sorted by
trending, downloads or likes. The reading is saved (`hf_popular`), so a restart acts on it at once,
and kept until 3 days old. Each pass of the watcher keeps its models trusted (`keep_trusted`:
`DemandVerified` whatever their strikes — those count promotions that drew no request HERE — never
over a pin), exempts them from trust decay, and registers up to 3 a day the swarm has not heard of
(`popular::register_without_parts`: the header and manifest, no part — the dashboard download's
own steps, `model::manifest::generate_manifest_from_header`), after 10 minutes of uptime so the
swarm's own manifests arrive first. Not offline, not on a metered connection. The list is read
through a client with a 30 s INACTIVITY timeout: ~5 MB under the watcher's 30 s total would make a
connection under ~1.3 Mbit/s a condition for the swarm to follow what people run.

**A file is chosen by its NAME, so a file this build cannot read is passed over for good (#394).**
The pick reads the file list, never the tensors (`popular::pick_file`: Q4_K_M or Q8_0 by the
name's label), and a name hides what is inside: unsloth's `Qwen3-Coder-Next-Q4_K_M.gguf` keeps two
tensors a layer as MXFP4 (header read 2026-11-01), bartowski's and lmstudio-community's builds are
K-quants and Q8_0 throughout. Knowing the types needs the header — HuggingFace's own GGUF viewer
reads it the same way — and probing every base's file on every node every day would cost each a
16 MB fetch per new base. So the registration's own probe decides: a failure that is the FILE's
(`model::huggingface::probe_failure` other than `Upstream`, or `GgufTensorMeta::refusal`) is
`popular::NotRegistered::PassOver`; `HfWatcher::pass_over` records it in
`PopularSnapshot::passed_over` (kept across reads and restarts, at most 64), never picks it again
(`pick_file_of`, `carried_for`) and points the base at its next upload at once. Without it the
base stayed on the file, failed at every pass and spent one of the day's three registrations each
day, and no other upload was ever tried.

### A download nobody asked for waits while the connection is metered (2026-10-15)

A tester's fresh laptop, left on a phone's USB tether for five minutes, took
1,434 MB: the download pass started a new part at 03:35, 03:40, 03:43:54,
03:44:09 and 03:44:24Z, and the node had pulled 9.17 GB in its first 44
minutes with nothing asked of it but the default "Help the network" (field
report 2026-10-15). `max_bandwidth_mbps` caps serving only; nothing anywhere
asked what the connection costs.

**`SharedState::metered_hold`** (`daemon::metered`) is the one
answer to "may a download nobody asked for start now?", asked just before one
starts by the one path that starts one on its own — the download pass
(`evaluate_and_download`, after selection, so the system is asked only when
there is something to fetch). The rebalancer used to be a second: at a
departure it sent `AcquisitionCommand::Acquire` for the WHOLE model, asking
none of the pass's checks (auto-download on, the storage budget,
`would_shed_copy`, the swarm's upload, a removed part, the metered
connection). It now wakes the pass (`auto_manage_notify`), which already ranks
a part by how few hold it (pre-release review, 2026-10-15). Guard:
`every_automatic_download_asks_whether_the_connection_is_metered` — a new
`trigger_download` or `AcquisitionCommand::Acquire` site must ask, or be listed
with why it need not. Deliberately not paused: a download the owner asked for,
a part already held being repaired (`complete_pending_shard_fetches` — the
repair set, and the origin fallback of a download already under way), and a
transfer already running.

The setting is `auto_manage.on_metered_connection`: `auto` (default) asks the
system, `pause` always waits (for a system that cannot tell), `allow` never
does. The reading answers for 60 s (`READING_ANSWERS_FOR`); a reading the
system could not give keeps the last one it did (a check that times out on a
hotspot is still a hotspot), and a system that has never said pauses nothing.
The owner is told once per change (`activity.metered_paused` / `_resumed`),
never per pass.

Research, and what it changed:

- **NetworkManager** puts `Metered` (`NMMetered`: 0 unknown, 1 yes, 2 no, 3
  guess-yes, 4 guess-no) on the manager object — the primary connection's —
  and guesses yes for an Android hotspot from its `ANDROID_METERED` DHCP
  option; its documentation says a guess should be treated as the answer. So
  3 = metered. Read with `busctl get-property` through a `BoundedCommand`
  (bounded, one copy at a time, off the runtime worker — #244), not a D-Bus
  crate.
- **Windows** (`Windows.Networking.Connectivity.ConnectionCost`): Microsoft's
  guidance is to re-check the cost just before a sizable transfer, and to defer
  large optional downloads on `Fixed` AND `Variable` — and on `Unrestricted`
  while roaming or over the data limit. That is why the check sits at the
  start of each download rather than on a timer. Read through Windows
  PowerShell 5.1 (`powershell.exe`, whose WinRT type syntax pwsh 7 lacks);
  0.3 s from WSL2. Checked on native Windows (MinGW build, 2026-10-15): the
  diagnostics line read `metered connection: no` on this machine's unmetered
  link, the setting round-tripped through `PUT /api/admin/config` into
  `config.toml`, an unknown value was refused 400, and no PowerShell was left
  running.
- **WSL2** has no NetworkManager but the Windows host knows the cost, so an
  unknown Linux reading falls back to the Windows one when `is_wsl2()`.
- **macOS** (`NWPath.isExpensive`) is deferred — `docs/ARCHITECTURE.md` §
  Deferred Items.

Since #277 (2026-10-15) the same answer holds back uploads to peers —
`docs/invariants/network.md` § "A metered connection holds back what this node
uploads for others".

Tests: `this_node_holds_back_on_a_metered_connection_and_the_owner_is_told_once`,
`a_system_that_cannot_say_pauses_nothing_and_a_failed_check_changes_nothing`,
the two parser tests, and the guard (red with either call site's check
replaced by `false`).

**Holes first (2026-10-25).** A part no computer holds or is fetching, of a model somebody asked
for that the swarm already holds part of (`scoring::fills_a_hole`, the flag
`scoring::fills_a_hole`), is chosen before any further copy, whatever its score: the sort
puts holes first and `select_within_budget` runs its per-model round-robin in two tiers, every
hole across models, then the rest. The score multiplies by how many machines hold any part of a
model and by `vram_fitness` (down to 0.1 for a model larger than the swarm's graphics memory) —
both against exactly the large model a swarm is assembling. Live: a 70B seeded on one machine (16
of 79 parts), asked for, its other 63 parts on none; the Proxmox node, given room, scored those
parts 26 and further copies of Qwen2.5-14B and Qwen3-30B-A3B parts 52-60, and at one or two slots
a cycle the copies won. BitTorrent's rarest-first and Petals' `choose_best_blocks` (the span with
the least throughput) order by the same thing. Not a multiplier: the product of eight factors
makes any bonus a guess about the others' range. A model nobody holds any of is not "being
assembled" — its parts compete as before, so a trending model nobody asked for is not pulled onto
every machine — and the hash ring still spreads a model's holes across machines that hold none of
it. Prune keeps the fetched part (one holder, under the target), so nothing is shed and refetched.
The `requesting shard download` line carries `fills_a_hole`. Test:
`a_part_nobody_holds_of_an_asked_for_model_goes_before_a_further_copy` (the live shape: red with
`fills_a_hole` returning false — the small model's copy takes the slot; the control without the
demand is the score's order).

**A full node makes room for a hole (2026-10-25).** Holes first orders what a node with room
fetches; a FULL node fetched nothing, and with every node full a model being assembled never was.
The Proxmox node sat at 12.9 of 12.5 GB, warning "nothing can be removed" hourly (17 times in 16 h),
while 63 of the 70B's 79 parts were on no computer. Read once its limit was raised, its copies had three to
five holders each, and of 21 of 28 it was the only CLOSE one (the others 200-400 ms away): the
region rule held them, not the count. Now the download pass, finding the first hole it cannot fit
(at `budget == 0` too, before the early return), notes the room it lacks — its size less what is
left, plus anything held past the budget (`scoring::room_lacked`, then `room_a_hole_lacks`) — in
`AutoShardManager::room_wanted` (then `room_for_holes`); it alone writes it, every cycle, clearing it once a hole is
chosen or none is offered, and a note older than `ROOM_WANTED_KEPT` (600 s, two cycles) gives
nothing back. The hole is one `gather_candidates` OFFERS this node, so the hash ring and the trust
gate apply: a node holding none of the model makes room only for the parts the ring assigns it
(another node is assigned the rest), one holding part of it for any of its gaps. While it stands, `copy_kept_because` sheds a copy kept ONLY for how many copies there
are or where they are (the replica count, the last close holder in this region) when
`prune::spare_for_room` (then `spare_for_a_hole`) holds: more than `floor_for_room` live holders counting this node
(`min_replicas`, never under two — two other copies remain), this node not among the first that
many holders in rendezvous order (`coverage::kept_by_rank`, `blake3(model ‖ 0 ‖ index ‖ node)` —
without it each of three full holders counts one copy to spare and gives its own back in the same
minute; every computer ranking alike, the first two never do, as CRUSH-style placement agrees on
replicas with no coordinator), not a copy of a model being assembled
itself (`coverage::model_has_holes`: asked for, a part on a live computer and a part on none), not
loaded here, not held here whole or all but a few parts of (`completes_model_here_counting`, at
any pressure). Never past what keeps a copy for what it does — carrying a model, a near chain, a
drafter, privacy's ends, pins, the `--shards` range. Prune gives such copies back
(`PruneCandidate::to_make_room`) until the bytes it frees this pass reach the room noted, and
re-checks each against the floor rather than the target. **All or nothing (2026-11-14, #452)**:
before any copy goes for the room, `prune::room_this_pass_could_make` adds what the pass gives back
anyway (copies over their target, a model nobody runs) to the copies that may go only for the room
(above its floor, within the per-model limit, in the pass's order); short of the room, none goes
for it (AdaptSize, NSDI '17 § 3.1 — admission decided before eviction). Without it the Proxmox box
(11-08) gave back a 70B copy a pass toward a 1,539 MB room its one-a-pass candidates made 518 MB
of; the part asking never fit, and the download pass spent the 518 MB on the copy just given back
— shard 72 three times in 8 days, its holders falling to 0 (#246's mechanism). Logged
"DIAG: no copy given back for room". Tests `room_all_or_nothing_tests::*` in `prune.rs` (the
arithmetic) and `room_wanted::a_room_the_pass_cannot_complete_takes_no_copy` in `manager.rs` (the
pass: red with `!room_completes` taken out, a part given back for a room three parts large). Both passes ask through `would_shed_copy`,
so while the room is noted the download pass does not fetch a spare copy back (gotcha #795), and
`select_within_budget` skips the copies tier when a hole did not fit and none was chosen — else
the room would fill with copies before the hole could use it. Petals moves a server only when no
block is left uncovered (`block_selection.should_choose_other_blocks`); this keeps two copies
besides. Past the region rule deliberately: the last close copy of a runnable model costs a slower
reply, a hole costs every reply. Tests: `room_wanted::*` in `manager.rs` (the live shape end to
end through both passes: red with `spare_for_room` false — nothing is given back; the floor
with one other holder; a model missing parts of its own keeps its copies; a holder ranked among the
kept gives nothing back — the far computers are drawn until the ranking holds, since a test node's
id is random), and
`a_hole_that_does_not_fit_keeps_the_room_from_further_copies`.

**A full node makes room for its planned part, and for a part too few computers hold (2026-10-29,
#371).** A hole was the only part a full node made room for. An RTX 4050 laptop in Europe held 14
models in 96 parts — small ones, and 14 of the 14B's 16 — and no part of a Llama 3.3 70B the network
map listed as a gap in its region, while the 70B ran on two machines with one or two holders a part:
copies of models any single computer runs filled it, and the parts only a split can use went
unhosted. The early return at `budget == 0` also came BEFORE `learn_headers_near_chains_need`, so a
full node never even planned its part of a chain, while the planner — which reads the filesystem's
free disk, not the storage budget — went on naming it until its lease lapsed (`CARRIER_PATIENCE`).
Now each candidate carries `ShardCandidate::asks_room: Option<RoomFor>`, ordered weakest first so
the sort and the tiers of `select_within_budget` put the strongest reason first: `Hole`; `Placed`
(this node's part of a planned chain, near or far, or of carrying — `parts_this_node_plans`,
`parts_this_node_carries`); `Scarce` (`scoring::is_scarce`: of a model somebody asked for, held or
being fetched by ONE computer, or under its replica target where only a split can run it —
`coverage::only_a_split_runs`: no machine in scope states a ceiling holding every layer; unknown is
no). The download pass notes room for the FIRST that asks (`first_part_wanting_room`, header
learned before the full check), with its model and floor (`RoomWanted`), the lack measured against
THAT part after the cycle's choices (`scoring::room_lacked_after`). Only a hole that did not fit, with
no hole chosen, still stops the tiers below (2026-10-25's rule). A review of #371 found the first
draft extended that stop to every reason and measured the lack before the cycle's choices: a part
one computer holds — common in a small swarm — held a node's further copies back for good wherever
prune could free nothing, and any smaller part asking room, chosen beside it, hid a larger one's
lack. Measured after the choices, what prune frees covers the part whatever the tiers below took,
so the stop is no longer what makes the room land. Prune's `spare_for_room` is the hole
rule's with two additions: never a copy of the wanted part's own model (no gap opened in this
node's run of it), and for `Scarce` a floor of `wanted_holders + 1` (`floor_for_room`) — a copy is
given back only from a part with `a` live holders at least two more than the wanted part's `b`.
That is exactly where the trade gains: the sum of squared holder counts falls by `2(a − b − 1)`,
and with each computer leaving with probability `p` the expected parts lost, `Σ p^n`, falls by
`(1 − p)(p^b − p^(a−1))` — positive only for `a ≥ b + 2`. It is TinyLFU's admission rule (a
newcomer replaces the victim only when it is worth more: here the wanted part's second copy
against the donor's third). A donor ends at `a − 1 ≥ b + 1`, above the level of the part it made
room for, so the parts at the lowest count only ever become fewer and no run of trades between
full machines returns to where it started, even on counts a round stale. A hole's or a planned
part's floor stays two others, since a plan decides those and the copy given back is wanted by
neither. Several full machines deciding at once can overshoot by one round — each gives back down
to the floor, never past it, since the first `floor` holders by rendezvous keep theirs — and the
next trades close the gap to two; churn, bounded, not a cycle (review, 2026-10-29). The same
review asked to keep the region rule for `Scarce`; declined: on a full machine the region rule is
what keeps its copies (21 of 28 on 10-25), so a reason held to copies the count keeps would seldom
make room. The hash ring still spreads `Scarce` parts of a model a node holds none of, so full
machines do not all trade for the same part.

**#401 (2026-11-04): the margin was one holder too many.** #371 shipped the `Scarce` floor as
`wanted_holders + 2` — a donor three holders richer than the wanted part, hysteresis like Petals'
`balance_quality` (`should_choose_other_blocks` moves a server only where the swarm's weakest span
gains enough). In a swarm of seven computers that traded nothing. The full Proxmox node (44,000 MB
budget, 97 MB left) noted room for a part one computer held about once a minute (105 times in 3 h)
and prune gave back none: `candidates=0`, `kept=` 77 "too few other holders to give one back" + 8
"prompt privacy needs this end". Its own `/api/admin/models` agreed with the check: of the 85 parts
it held, 78 had exactly three holders (itself, `99aafc41`, `aa3d1e66`), and the seven with four to
six were each a model's first or last part, kept for prompt privacy. So the count was right and
the rule was the blocker: three is what nearly every part has in a swarm this size, and the
potential argument needs no margin beyond `a ≥ b + 2`. The download pass's line naming the part
that asks is now written when that part changes, otherwise every `KEPT_REPORT_EVERY` (10 min) —
prune's account beside it already was — while the note itself is still renewed every cycle.
Tests: `a_full_node_gives_back_a_copy_two_holders_richer_for_a_part_one_computer_holds` (its
control: two holders, room noted, nothing given back; red with the old floor),
`a_copy_of_the_wanted_parts_own_model_is_never_given_back`,
`near_chain::a_full_node_makes_room_for_its_part_of_the_chain` and
`kept_by_tests::a_report_about_one_part_repeats_when_the_part_changes_or_once_per_interval`.

**A part of a model people run, held by one computer, is scarce too (2026-11-02).** `is_scarce`
took only a model somebody had asked for, so a model released lately — run by many outside the
swarm, asked for by nobody inside it yet — gave a full node no reason to make room, and could land
only on a node with room to spare. On 2026-11-02 (14:29Z) seven of the twelve models the day's
reading named (`SharedState::popular_outside_the_swarm`, #389 (b)) — Gemma 4 12B, Qwen3.5 4B,
Qwen3.6 35B-A3B, Qwen3.8 27B, Ornith 1.0 9B / 1.5 9B / 1.5 122B — were held by ONE computer, and
none of the five peers whose parts lists arrived held a part of any of them, while those peers
held older models' copies with four or five holders each (Qwen2.5 14B 5, GLM-4 9B 5, xLAM 8B 5,
Mistral 7B 4, Llama 3.2 3B 4, TinyLlama 4); their part counts did not move in the 50 minutes
watched, and the one whose log could be read (the Proxmox box: 43.9 of 44 GB) noted room only for
other reasons. The #389 give-back of a model nobody runs, which would free that room, needs 14
quiet days after a 14-day watch, so the swarm could not follow a release for a month. Now
`is_scarce(asked_for, run_outside, …)`: a part of a model the reading names, held by ONE computer,
asks for room as a scarce one does — the split clause (under target where only a split runs it)
stays for a model somebody asked for. Nothing else changes: the floor (`wanted_holders + 1` since
#401 — a copy two holders richer; `+ 2` when this was written) and the ring (one node per part while
a model is held nowhere here) are the scarce rule's, so popularity alone takes a model to a second
holder and no further, from copies with three or more. That is TinyLFU's admission rule (Einziger, Friedman & Manes 2017,
arXiv:1512.00727; Caffeine's W-TinyLFU): a full cache admits a newcomer only when it is worth more
than the victim it evicts, a tie going to the incumbent. A stale reading (`None`, past
`MOST_SNAPSHOT_AGE_SECS`) gives no reason, as everywhere popularity is read. Holes are unchanged —
a part NO computer holds asks for room only for a model somebody asked for: popularity outside the
swarm makes a second copy sturdier, it does not make anybody wait. Test:
`holes_first::a_part_of_a_model_people_run_held_by_one_computer_asks_for_room` (controls: no
reading, a reading naming another model, two holders).

**A computer that does not fetch is handed no part to fetch (2026-11-04, #400).** The download ring
(`scoring::download_ring`) gave every connected computer ten places, and a part short of its target
went to the `replicas_needed` machines its positions named — every other machine skipped it ("not
assigned on consistent hash ring", `debug!`). A machine that never fetches took its places all the
same: automatic downloads off (this laptop, by choice), an anchor (`--anchor` holds them off;
`bfbfeebc` held 0 parts), so a one- or two-part model the ring handed one stayed at one holder (a
many-part model escapes: `already_hosting_model` lets whoever holds one part fill the rest). On
2026-11-02 two of the nine connected machines were such (why the third that fetched nothing, a
0.3.268 node, did not was never read). The same mistake had two more doors: carrying's carrier (`carrier_for`) and a
chain's segment (`near_chain`'s `disk_bytes`) are handed to a machine by the free disk it advertises,
so a computer with room and downloads off could hold a carrier's lease for `CARRIER_PATIENCE`
(20 min) or a chain's place, fetching nothing. Since v0.3.271 a capability says whether its computer
fetches (`NodeCapability::auto_manage`, display only until now), and **`coverage::fetches_parts`** is
the one reading: the ring leaves out a machine saying `false`, and **`room_to_fetch_bytes`** — the
only disk reading either planner has (`advertised` now takes a closure, and the ceiling has its own
`advertised_ceiling_mb`) — is 0 for one, so it is planned only what it HOLDS. An older build says
nothing and is counted as before; a false `false` only takes a machine out of its own share (the
others fetch it), a false `true` is what every machine was. What is left: a FULL machine prune can
free nothing on still takes its places (it cannot say so yet — `disk_available_mb` is the
filesystem's, not the budget's). Tests:
`coverage::tests::a_computer_that_does_not_fetch_takes_no_place_on_the_download_ring`,
`coverage::tests::a_computer_that_does_not_fetch_is_never_handed_a_part_to_fetch` (control: the same
machine saying nothing is the carrier, `a_model_its_holders_cannot_carry_gets_a_carrier_that_can`).

**Nor is one at its storage limit — and a whole small model gives its room to a model asked for
more (2026-11-14, #400).** The US computer with the RTX 3080 Ti (`a661155f`, auto-manage ON) held
thirteen models whole — about 40 GB by their published sizes, above every automatic limit (the
default is 50% of `max_disk_mb` = 50,000, i.e. 25 GB; 37.5 GB at Maximum) — and advertised 779 GB
free. Every planner read that free disk (`room_to_fetch_bytes`), so the far chain for Llama 3.3 70B
named it for layers 36-59 every time; it fetched none (its own download pass is bound by its BUDGET),
its place lapsed after `CARRIER_PATIENCE`, it was passed over for `PASSED_OVER_FOR` and planned again.
Had it noted the room, prune would still have given nothing back: `not_spare_for_room` refused any
copy of a model held whole here, at any pressure, and below urgent pressure the whole-model keep
returned before the room was even asked — a computer full of small whole models gave a 70B nothing,
however few people ran them. Two halves now. (1) **The capability says the room**
(`NodeCapability::storage`, `StorageRoom`: limit, held, `spare_mb`, what set the limit — built only
by `auto_manage::storage_room`); `room_to_fetch_bytes` reads `room_mb()` = free under the limit +
(from v0.3.361 `StorageRoom::kept` too: what it would NOT give back, by the kind of rule — the owner's choice, runs, quiet
models' copies, too few holders; display only, `kept_from_any_room`)
what prune would give back for a part asked for more (`prune::spare_for_any_room`, the prune pass's
`PartsKeptReport::spare_bytes`), and the ring takes a machine only with `RING_ROOM_MB` free under its
limit (`coverage::takes_ring_places` — a further copy asks no room of prune, so a full machine
handed one fetched it never, the residual this entry left on 11-04). Kubernetes' kubelet publishes
`DiskPressure` the same way, in the node's status, for the scheduler to read. (2) **TinyLFU's
admission for a whole model** (Einziger et al., arXiv 1512.00727, Caffeine): the room carries its
model's demand (`RoomWanted::demand`, `coverage::demand_for` — every region's heard demand summed,
plus the requests here since the last decay), and a copy of a model held whole is spare for it only
when the wanted model is asked for STRICTLY more and the owner did not choose the held one
(`SharedState::owner_chose`; a dashboard download pins, which an earlier rule keeps anyway). The
floor, the rendezvous rank, a model with holes and a loaded one still refuse, as for every copy;
the 2026-10-16 30B report (#286, a part of a model the owner ran pruned beside two other holders,
120 s against 2.3 s) is still answered: a model its owner runs is asked for, and is kept unless what
asks is asked for more. **What is advertised is judged on what other computers can see**:
`RoomAsk::advertised` asks a demand above any (so this owner's own requests, which only
`model_request_counts` holds, never move it — #389 (a)) and skips `nobody_runs` (which reads this
owner's use). The security review (2026-11-14) found four more rules that read "asked for" — and
"asked for" counts this owner's requests: carrying (and its lease), a planned chain, a model with
holes, a split's drafter, and the demand-raised replica target. A node holding parts of a model
nobody asked for counted them as room until its owner asked for it, then dropped by exactly those
parts — the model's name, to every peer, with nothing fetched. So the advertised pass reads every
such rule WHOEVER ASKED (`copy_kept_because` with `room.advertised`): a copy the model would fall
short without is kept (`coverage::copy_carries_model_whoever_asks` — a far chain's part is one), a
model with parts on no computer keeps its copies (`has_holes_whoever_asks`), and every other copy
is weighed by `spare_for_room` alone; a near chain's part and a drafter's, kept below urgent
pressure for speed, count as room (an over-reading bounded by them, where reading them would say
what this owner runs). Chain planning itself is not asked: it updates the lease book as it runs.
What remains for the owner to move is a loaded model, which `resident_layers` already shows, and
the owner's explicit choices (`owner_chose`). Accepted residual (review, low): `held_mb` is the
directory walk the budget counts, so it includes bytes the capability does not announce (a
withheld other upload, a part being fetched) — their size, never which requests. A peer's demand
gossip weighing whole copies is #450. The owner is told on the dashboard, at most every 6 h, when the
limit stops a part people ask for (`tell_owner_storage_is_full`, `activity.storage_full_part_wanted` /
`disk_full_part_wanted`); a peer list shows "Storage full" (`StorageRoom::full`: under
`ROOM_FOR_A_PART_MB` of room). Tests: `room_wanted::a_whole_model_gives_its_room_only_to_a_model_asked_for_more`
(below urgent and at it; controls: asked for as much, the owner's choice — red without either half),
`room_wanted::the_room_advertised_counts_copies_others_keep_and_never_the_owners_use` (red with a
finite advertised demand),
`room_wanted::the_room_advertised_keeps_a_model_being_assembled_whoever_asked` (red with the asked-for
holes check) `coverage::tests::the_room_advertised_keeps_a_carrying_copy_whoever_asked`
(red with the asked-for carrying check), `coverage::tests::a_computer_at_its_storage_limit_is_handed_only_the_room_it_has`,
`health::monitor::tests::storage_is_news_only_past_its_deadband`, and the types crate's
`storage_decodes_on_either_release_and_an_unknown_limit_kind_is_unknown`.

**A copy placed here goes to a part only placed too only for a model asked for more (2026-12-01, #534).** On a full disk
every prune pass is urgent (pressure 0.98-1.00 all of 12-01), and at urgent pressure the near-chain and card-run keeps
lapse (`copy_kept_because`), so this computer's planned part of one model was a spare copy for a room asked by its
planned part of another — and that one, fetched, was later the spare for the first. Qwen2.5-14B's part 6 was given back
at 04:42Z (for Gemma 4 12B), 05:02Z (Qwen3-30B-A3B), 09:25Z (Qwen3-14B) and 12:01Z (Ornith), fetched back three times
in between (each a `Placed` ask at three holders), and at 14:28Z a Qwen3-30B-A3B part went for a Qwen2.5-14B part:
about 25 give-backs of ~650 MB in a day, each fetched again. The room floor (`floor_for_room`, two holders) was the only
bar; nothing weighed the asker against the victim, and nothing kept a part given back from being fetched straight
back. **Now** `not_spare_for_room` refuses a copy this computer is placed to hold (`copy_placed_here`: its chain part or
card run) to a room asked for a `RoomFor::Placed` part (`RoomAsk::placed`) unless the asker's model is asked for MORE
(`demand_for`) — the comparison the whole-model rule beside it already made (#400). The rule is antisymmetric, so of
two models only one can take the other's place, and the swap cannot recur until their demand reverses (it did, every half hour: since #703 a card's run goes by § "A card's run of layers is taken whole or not at all"). A hole or a
scarce part still takes such a copy, under its own floor; the count's own shedding at urgent pressure is untouched
(only the room's taking is). A placed part refused room is not fetched, so its plan lease lapses and the plan moves
on (`CARRIER_PATIENCE`) — a stall the plan resolves, not a swap that costs a download each way. Prior art: Caffeine's
W-TinyLFU admits a candidate only when its frequency exceeds the victim's, and a tie keeps the incumbent; ARC's ghost
lists (a re-request of a recent eviction marks the eviction a mistake) were considered and not taken — the antisymmetric
test already breaks the cycle without a second record. Test
`a_run_part_makes_room_only_for_a_placed_part_of_a_model_asked_for_more` (red with the check removed). Found by the
root-cause read of the live node's 12-01 log (`gave back a spare copy to make room`, 25 lines).

**And a placed ask nothing could answer steps aside (pre-release review, 2026-12-01).** The rule above left a placed ask
nothing spare at a full disk, and `first_part_wanting_room` named that ask first every cycle, so a part one computer
holds behind it was never noted until the run's lease lapsed (20 min) and again after each 2 h pass-over. Prune now
records a `Placed` room it made none of (`AutoShardManager::note_placed_room_unmet`), and the room ask passes that
model's placed parts over for `PLACED_ROOM_UNMET_PASSES_OVER` (30 min, longer than the lease); a hole or a scarce ask is
never passed over. Test `a_placed_ask_prune_could_not_meet_steps_aside_for_a_scarce_part`.

**Prune says which rule kept each copy (2026-11-02).** After v0.3.270 the Proxmox box (43.9 of
44 GB) noted room every minute for Ornith 1.5 35B's part 9 (one holder, `Scarce`, floor 3), held
seven copies with four to six live holders (Llama 3.2 1B parts 0 and 2, xLAM 3B parts 0 and 3,
Qwen2.5 14B parts 0 and 15, xLAM 8B part 1), and gave none back. Its only word was the hourly
over-budget warning, which said nothing could go "without dropping a model below the number of
copies the network needs" — a claim no code checked: fourteen rules keep a copy, and `spare_for_room`
alone refuses for six reasons. Which one held these could not be read from outside (`kept_by_rank`
needs the full 32-byte node ids, which the API does not give). Now the pass counts, per rule, the
parts it kept (`prune::KeptBy`: every `continue` in the loop notes why, and a copy the count or
region rule kept while room is asked also names `not_spare_for_room`'s refusal); the warning
carries it as `kept`, and `DIAG: a part asks for room and prune gave none back` (every 10 min
while a room note stands and the pass freed nothing) prints it beside the room asked. Tests:
`kept_by_tests` (the summary's order and counts, the rate limit).

From the rules file (moved 2026-11-29):

- **The target moves while a part does not (#286)**: prune sheds against `shed_target_replicas` (`target_hold`), the pass reads the target as it is; never the reverse. A part of a model held whole here (or all but one in eight parts) is kept below urgent (`coverage::completes_model_here_counting`) and its missing parts fetched past the target (`parts_completing_model_here`, #320).

- **Carrying (#231)**: `would_shed_copy` keeps a copy the model would fall short without (`coverage::copy_carries_model`); `coverage::carrier_for` chooses the one carrier, fetched past the target and the ring. A new rule about which copies matter goes in `coverage.rs`, asked by both passes. Guards: `coverage::tests::*`.

- **Near chains**: for an asked-for model no NEAR machine (≤ 30 ms) can run whole, every near machine plans one chain alike (`coverage::near_chain`; `Planner::reach`, #353; `Planner::{compute_us, hop_into_us}`, #356; `worth_moving`, #318; `MOST_CARD_SEGMENTS`) and fetches its segment (`parts_this_node_plans`); prune keeps it (`copy_in_near_chain`, below urgent; #876). Where they cannot carry it, or one runs it whole only beside its processor (`Planned::OneRunsItWhole`, `ACardHoldsItWhole`, #318), the chain is planned over every machine in scope (`Reach::Far`, #346), its parts kept at ANY pressure (`ChainPart`); **carrying stands down while any chain is planned** (`near_chain::chain_planned_for`; `scheduler::layers_carried`). Layers loaded outside this node's segment of a chain every machine HOLDS (`chain_held_by_its_machines`) go back once idle past the conversation gap (`loaded_outside_near_segment`). A/B `SWARMLLM_NEAR_CHAIN=0`; rig `examples/near_chain_rig.sh`.

- **Card ranges (#506)**: for a model the cards should split (`AutoShardManager::wanted_on_cards`: asked for now, served for another computer within the quiet window, or worth trying for what people run outside the swarm where the swarm has not tried it — the word prune's unused verdict keeps a held copy by; asked-for only until 2026-11-30, which left a popular model nobody happened to be asking for placed part by part, FUTURE_WORK #506) no chain is planned for, every card is planned ONE contiguous run of its card's width — or, where its disk cannot take that, the widest its disk takes from each start (the run it holds when it can fetch nothing; `card_ranges::windows`' `takes`, 2026-11-28) — staggered so each layer is on the replica target's cards (`coverage::card_ranges`: settled runs first where they lie, then the weakest window); the download pass fetches the run (`this_nodes_card_run`, past target and ring) and nothing else of the model on a weighed card but a hole; prune keeps it below urgent and sheds an off-run copy the target's worth of other cards hold in theirs (`card_range_copy`, never a model whole here). Room is given back by the MODEL's rank — **only where every holder of the part advertises `CARD_RANGES`, else by the part as older releases rank** (`AutoShardManager::rank_by` → `coverage::RankBy`, the one reading; holders deciding at once must rank ALIKE). A run is planned only for a computer advertising `features::CARD_RANGES` (bit 48, not in `ALL`; an older one only for a run it holds); a card part-way through its last plan's run keeps it (`Card::before`); an off-run copy goes lowest-ranked first (`kept_by_rank`), never the last in its region, re-checked as itself (`PruneCandidate::card_surplus`). For a model nobody asks for, only a computer advertising `features::CARD_RANGES_BY_USE` (bit 50) follows: a v0.3.321 card advertising `CARD_RANGES` keeps no run of one, and counting it as the keeper would let both give a copy back. **And its run takes only FREE room** (2026-12-02, #537; `coverage::RoomTaken::FreeOnly`, chosen with the follows bit from one `asked_for`): the planner read `StorageRoom::room_mb` — free plus `spare_mb`, what prune advertises it would give back for a part of a model asked for MORE than any (`RoomAsk::advertised`) — while prune answers a by-use run's own ask (a placed part of a model nobody asks for, demand ~0) with no placed copy (#534's tie keeps the incumbent) and no model held whole. Two readings of one room, #533's shape: a full node (100 GB budget, 102 GB held) was planned runs of six such models that lapsed together 28 min after a start, every start (plan churn, no bytes). The entry's sketch — a second advertised figure, `spare_for_placed_mb` — was weighed and not taken: computing it reads which copies are placed here, and a placed near-chain part follows this owner's own requests, which the advertised room must never say (#389 (a), the 11-14 security review); free room needs no wire change and no new reading. What it costs: a full computer with surplus copies hosts no by-use run until prune's pressure sheds them into free room. Prior art: Kubernetes' non-preempting priority (KEP-902, `preemptionPolicy: Never`) — a pod that may evict nothing is placed only where a node has the free resources for it. Test `a_full_computer_is_planned_no_run_of_a_model_nobody_asks_for`. A model asked for a little is still planned on `room_mb` and can lapse the same way: FUTURE_WORK #537's residual. A card learns such a model's header first (`learn_headers_the_cards_need`, four a pass): a plan is priced from it. A planned run's lease (`CARRIER_PATIENCE`) waits while its card makes progress on any of its other runs, up to `RUN_QUEUED_FOR` (2 h; `card_ranges::run_lease`, 2026-11-30: by use a card is planned a dozen runs and fetches three parts at a time). A/B `SWARMLLM_CARD_RANGES=0`, `SWARMLLM_CARD_RANGES_FOR=asked`. **A processor computer is planned one run too (2026-12-01, #532)**: a machine whose card holds none of the model (no card, or one too small) is weighed with its memory ceiling's width where it advertises `features::PROCESSOR_RUNS` (bit 51, not in `ALL`; an older one fetches part by part, as before) and planned AFTER every card over the layers cards and earlier processor runs leave short — a settled one's held run is MARKED first, which a card weighs only to break a tie (`on_any` beside `on_cards`), so a card joining takes the layers it leaves rather than the same ones, and it then grows only over layers still short (planned first against an empty count, a settled 64 GB computer was given a whole 70B: pre-commit review, `a_settled_processor_is_not_widened_past_what_the_cards_leave_short`) — its window trimmed to the parts it lifts or holds (`trimmed_to_what_it_lifts`) and, of equal lifts, the one fetching least. Planned no run, it is not weighed (`CardRanges::weighed`), so its parts stay today's rules' to place; `least` counts cards only. Why: on 12-01 the Thai processor computer held exactly the gaps of this laptop's 70B parts (34-38, 49-51, 58-60, 62-64, 65-67, 70-75) and Qwen3-30B-A3B's last nine layers lay in one- and two-layer pieces on three computers — coverage evened out, runs did not, and the 30B route took a one-layer hop. The trim matters as much as the run: a 64 GB computer's ceiling is all of a 70B, and an untrimmed window (widest wins a tie) would fetch a whole model to lift eight layers. A processor copy of a card's off-run part counts as a keeper (`held_in_runs`): the card ran that part on its processor too. Whether a run is worth a hop is the scheduler's price, not placement's — a run is one segment, scattered parts are none. Prior art: Petals' servers, GPU or CPU alike, each serve one span of `num_blocks` blocks sized by memory where the swarm's throughput is lowest (`block_selection.py`); taken: one span per machine; not taken: weighing processors and cards in one throughput sum — cards first (the user, 11-15 and 11-30), so a processor plans only over what cards leave. Tests `a_processor_computer_takes_one_run_where_the_cards_leave_layers_short`, `a_card_joining_takes_the_layers_a_settled_processor_run_leaves`, `a_settled_processor_is_not_widened_past_what_the_cards_leave_short`, `a_processor_only_machine_is_planned_the_run_the_cards_leave_short`. A fleet with no card weighed for the model plans nothing here: processors alone are the near chain's and the carrier's to place (#371). Planned here too, the near-chain and carrier tests' card-less fleets fetched where those planners say nothing moves (six of them, caught before the commit). A/B `SWARMLLM_PROCESSOR_RUNS=0`. **The model's end weighs as its head (2026-12-21, #657)**: a window ending the model lifts the parts past its last layer too, counted as their bytes over a layer's mean (`card_ranges::end_weight`; the 27B's 1.28 GB head is ~5 layers), and a settled card moves to end a model whose end no card planned before it holds, while the new window still holds half its card's width. Why: the plan held by layers alone. Australia's 3060 sat settled on the 27B's `[21,62)`, whose tie with `[23,64)` went to the earlier start, and the last two layers and the head stood on no card (`least=0`). The router ran them where their parts were, this laptop, whose worker then left 1,620 MB for them and put 8 of its own 21 layers on the processor. On this card (`prefill_bench`, live node stopped, 2,000 positions, min of pairs) a check of 8 rows took 122.5-154.5 ms that way against 22.3 with all 21 on the card, and one token 94.4 against 22.0 ms. The field round was 464 ms, ~190 of it on this computer. Replayed on that day's holdings, Australia moves to `[24,64)`: it holds 38 of those 40 layers, fetches the last three parts (1.87 GB) and gives part 10 back in time. This node keeps `[0,21)`. Not taken: weighing the head in the settled comparator for every card. A settled card whose run starts the model (this node's) has no end window holding half its width, and a card already holding the end keeps where it holds most (`a_settled_card_moves_to_end_a_model_whose_end_no_card_holds`, red without the weight). Prior art: Megatron-LM's `--account-for-loss-in-pipeline-split` and `--account-for-embedding-in-pipeline-split` count the output layer and the token table as a layer each when splitting a pipeline; DeepSpeed's `partition_method="parameters"` balances stages by their parameters. A/B `SWARMLLM_CARD_END_WEIGHED=0`. **A card machine's own processor carries what no card holds beside its run (2026-12-21, #637's second debate)**: after every card is planned and before any processor machine, a card machine's run continues onto its processor over layers no card is planned on and no earlier tail took — toward the model's end first, then its start, whole parts, within `Card::tail` (`card_ranges::tail_layers`: its memory ceiling's room past the card, no more than its processor reads in `TAIL_BUDGET_US`, 40 ms a token, at `near_chain::Devices::processor_us`) and its disk (`processor_tails`). A tail counts in `on_any`, never `on_cards`: a card is still planned over those layers and the tail gives way; processor machines plan around it. `CardRanges::runs` carries the tail (fetched, and kept as `InThisRun`); `CardRanges::windows` keeps the card's window, which incumbency (`Card::before` via `window_of`), the lease and `least` read. Review the same day (Sonnet) found three holes, each closed with a test red without it: the tails were claimed in the plan's own order, which sorts a machine by its held run — a fetched tail lengthens it, so the card across the gap took the tail, the first gave its copy back, and back again (now a machine that carried a tail last plan claims first, then rank: `Card::had_tail`, `a_tail_stays_with_the_machine_that_carried_it`); a tail never fetched held its layers from every processor for good (now its own lease, `run_lease` apart from the window's, lapsing into `PASSED_OVER_FOR` without a tail: `tail_keeps_its_place`); and a machine stating no processor speed was priced at the routers' 25 ms guess and still given one (now `Devices::processor_stated`). Not changed: a tail may cover layers a settled processor machine holds — replacing the crossing to it is the point. Why: on 12-21 the 35B ran Proxmox → AU's card `[1,23)` → the Italian Mac → the Italian Windows machine at 0.65 tok/s while AU's 47 GB of memory was planned nothing — a card machine was sized by its card alone; on 11-20 the same machine, holding the model whole on card and processor, answered a Thai asker at 33.9-37.4 tok/s. The cluster count (#637's first debate) does not reach it today: the cards in reach hold ~31 of 40 layers, so the cluster is the whole fleet. Chosen by a Fable + Opus debate, judged by Opus (`wf_aea3e85a-666`), with its "bridge" (processor layers over a span a card holds) dropped and the per-span price comparison with processor machines reduced to the fixed budget — every planner must compute alike from advertised figures. Expected (ESTIMATE, the debate's): the 35B for a Thai asker 11-17 tok/s prose, 26-39 code; the 27B stays card-memory-bound. Costs: while cards are few a card machine holds most of a model (AU ~37 of 40 layers), gone as cards arrive; a by-use model's tails fill free disk only (`RoomTaken::FreeOnly`). Prior art: llama.cpp's partial offload (`--n-gpu-layers`) runs the layers past the card's on the same machine's processor with no hop; Petals serves one span per server. Tests `a_card_machines_run_continues_onto_its_own_processor_where_no_card_is`, `a_tail_gives_way_to_a_card_and_takes_no_layer_another_tail_carries`, `a_card_machines_tail_is_planned_fetched_and_kept` (all red with the tail pass off). Tests written for the cards' windows or the processor runs before this plan without tails (`without_card_tails`, per test thread). A/B `SWARMLLM_CARD_TAILS=0`. **The owner's own download comes first** (`scoring::owners_downloads`, 2026-11-30): while this computer's owner downloads a model (an acquisition with `trigger` "user", started within `OWNER_FIRST_FOR`, 3 h), a cycle fetches no part of another model for the swarm — every tier, card runs included — only that model's parts and the parts the owner needs to share to use the swarm. Planned by use, a new install with a card is handed runs of about a dozen models it never asked for, and three download slots of them would split the owner's link three or four ways in their first hour (found by a code read the same night, before any release carried by-use runs). Bounded so a stalled or very slow owner's download stops holding back sharing after 3 h. Prior art: Windows' Background Intelligent Transfer Service runs background jobs on idle bandwidth and gives way to foreground transfers; Steam pauses background downloads while a game runs. Test `the_owners_own_download_comes_before_parts_for_the_swarm` (red without the yield). Review the same night: the yield sat inside `select_within_budget`, after `first_part_wanting_room` had already asked prune for room, so prune could free room (and the owner be told storage is full) for a part the cycle would not fetch. It now applies where candidates are made (`owner_first` at `gather_candidates`' return), which every consumer reads. And an auto-manage fetch that reopened an owner's ENDED entry kept its "user" mark, reading as the owner downloading again; it now takes the mark off (`download::revive_as_auto_manage`, test `a_reopened_entry_is_the_owners_only_while_their_download_runs`).

  - **The swarm's use decides what is KEPT**: run here by nobody AND served by no connected holder (**`unused::SwarmUse`**, from advertised `NodeCapability::models_served`, built ONLY by **`unused::models_served`**, never the owner's use, #389 (a)); `watch_model_use` runs every tick OUTSIDE the enabled gate. A holder that cannot say (`ModelServed::served_since`), or none advertising, gives back nothing.

- **A drafter a split lacked (#134), or a larger one (#331)**: a split that guesses here records its target (`engine_drafter::note_split_wanting_a_drafter`) and the pass fetches **`engine_drafter::drafter_to_acquire`** — what `chosen` would pick were it held, of the target's family, ≤ `MOST_DRAFTER_BYTES_TO_FETCH` (2 GiB), trusted as adoption requires (`coverage::drafter::may_fetch_as_a_drafter`), once every likely candidate's header is here, never another copy of what is held (`HeldDrafter::beaten_by`, #370) — past the target and the ring (`parts_of_a_drafter_to_fetch`); prune keeps below urgent (`copy_drafts_for_a_split`) what **`DrafterToAcquire::keeps`**: the held one on EVERY step and the one being fetched — while splits want one (`DRAFTER_WANTED_FOR`, 7 days).

- **A full node makes room for one — and for its planned part, and a part too few hold (#371)**: `ShardCandidate::asks_room` (**`manager::RoomFor`** `Hole` > `Placed` > `Scarce` — `scoring::is_scarce`, `AutoShardManager::worth_trying`, #452, `coverage::only_a_split_runs`); strongest tier first, and only a HOLE that did not fit, with no hole chosen, stops the tiers below.

- The pass notes the room the FIRST that asks lacks (`scoring::room_lacked_after`, `first_part_wanting_room`; `AutoShardManager::room_wanted`, written by it alone every cycle, `budget == 0` included). While it stands `copy_kept_because` sheds a copy kept ONLY by the replica count or region rule if **`prune::spare_for_room`**: above the room's floor of live holders (`floor_for_room`; `Scarce` also `a ≥ b + 2`, #401), this node not among the first that many by rendezvous (`coverage::kept_by_rank`), not of the wanted part's model or a model with holes, not loaded, not completing a model here unless the wanted part's model is asked for MORE (**`coverage::demand_for`**, `RoomWanted::demand`), not `SharedState::owner_chose` (#400; `KEPT_WHOLE_HERE`) — up to `PruneCandidate::to_make_room`, and only where the pass could make ALL of it (**`prune::room_this_pass_could_make`**, #452). The owner is told at most every 6 h (`tell_owner_storage_is_full`). Never past a rule that keeps a copy for what it does (carrying, near chain, drafter, privacy, pins).


## A computer that cannot use the swarm yet runs its first download pass at once (2026-11-29, #515)

**What it replaced.** The auto-manage loop skips its first tick and then waits a per-node phase offset — the first
two bytes of BLAKE3(node id) modulo the interval, 0-299 s at the default five minutes, 150 s on average — before its
first catalogue pass (`evaluate`), so a fleet that restarts together (an automatic update reaches every node within
minutes) does not scan and fetch in the same minute. #216 let REPAIR run during the offset; everything else waited it
out, the catch-up wake-up a new connection sends (#445) included: inside the offset a wake-up runs only the repair
calls, and the next pass came at the end of the offset with a new wake-up, or at the interval's first tick (300 s).

**Why that is wrong for a new install.** Since v0.3.271 a computer has others run its requests only if it shares at
least `PARTS_TO_USE_THE_SWARM` (2) parts (`swarm_use`). A new install holds none, so until this pass fetches parts
its owner's chats cannot use the swarm at all — the offset sat between the first word from a peer and the first
fetch, on every new install, for a reason (a synchronized fleet) that does not apply to it. Found by a code map of a
new user's start to first reply (2026-11-29, the night's first-hour track).

**The rule.** `manager::phase_offset_secs(node, interval, parts_here)` is 0 where `parts_here <
PARTS_TO_USE_THE_SWARM`; `parts_here` is `auto_manage::parts_on_disk` — a disk count of `shard_NNN.bin` files, read
once as the loop starts, so it does not depend on the startup pass having registered anything (a restarting node
holding parts would otherwise read 0 for its first seconds and lose its offset — the herd the offset exists for).
A computer that already shares parts keeps its offset exactly as before. A/B `SWARMLLM_NEWCOMER_OFFSET=1`.

**Measured, and what it is worth** (2026-11-29, `~/swarmllm-gate/deep/fr/newcomer_1129.sh`: the dev binary, a fresh
data dir, the real swarm, 400 s an arm). With the rule the first pass ran 15 s after start (the notify settle after
the first peer's word); with `SWARMLLM_NEWCOMER_OFFSET=1` it waited its offset (92 s on the first run). But a new
install has NOTHING it may fetch before a model's upload is settled here (`canonical_allows_acquisition`), and only
its own copy check settles one — at most four models a pass, 120 s apart, the first ~160 s after start
(`auto_manage::canonical`). So the offset cost a new install time only where it ran past that, about 30 s on average
and at most ~140 s; the gain is that, not the five minutes. And in both arms the node fetched NO part in 400 s: every
candidate was off its place on the ring, at its replica target, or a part of a model nobody runs that prune would give
back again (FUTURE_WORK #518).

**Prior art.** Jitter spreads SYNCHRONIZED periodic work — AWS's "Exponential Backoff And Jitter", Kubernetes'
jittered resync periods — never a new member's first sync: BitTorrent asks for pieces at the first handshake,
Kademlia bootstraps at once. A new install's first fetches go to peers before any origin, which is the load the
offset protected.

**What a change must keep.** The count is the DISK, read before anything registers; never the registry or the
announced parts list at startup. Tests `a_computer_that_cannot_use_the_swarm_yet_waits_no_offset`,
`parts_on_disk_counts_the_parts_of_every_model_and_nothing_else`.

## A pass the cooldown or the peer warm-up held back is owed, never dropped (2026-12-14, #600)

**What it replaced.** The auto-manage loop runs its catalogue pass on the interval tick (300 s) and on a notify — a new
manifest or HuggingFace source, or a part that finished downloading — after a 15 s settle, at most once a minute
(`AUTO_MANAGE_NOTIFY_COOLDOWN_SECS`). A notify inside that minute was DROPPED (`continue`), and so was the pass a
computer with no peers made in its first 60 s (`evaluate_and_download` returned for "peer discovery"): in both cases
nothing asked again until the next tick.

**What it cost.** A model the owner fetches arrives a part a pass (Minimal contribution: one part a cycle), each part's
completion notifying the next. Where a part downloads in under ~45 s the next notify lands inside the cooldown and is
lost. Measured on v0.3.344 (`~/swarmllm-gate/n1214/complete/first344/`: the release binary in its own network namespace,
HuggingFace only, no peer, default auto-manage, `get-model bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M`, 4 parts of
~500 MB at ~9 s each): part 1 at +18 s (the request's seed); the warm-up turned the +28 s pass away; part 2 at the
5-minute tick (+308 s), part 3 by notify 20 s later, its own notify dropped ("remaining_secs=39"), part 4 at the next
tick: **608 s** for a model whose parts took 36 s. With peers the warm-up does not apply, but the dropped notify does.

**The rule.** `manager::notify_verdict` answers a notify inside the cooldown `OweIn(remaining)`, never nothing; the run
loop keeps ONE owed deadline (`owe_a_pass`, the earliest kept) and a `select!` arm runs the pass at it, counting against
the cooldown as the notify's own pass would — the rate cap is unchanged. `AutoShardManager::peer_warmup_left` is the
one answer to "is the warm-up holding the pass back", read by `evaluate_and_download`'s early return AND after every
pass (`owe_what_the_warmup_held`), which owes a pass at the warm-up's end. The interval tick clears what is owed (it is
that pass). A/B `SWARMLLM_OWED_PASS=0` drops them, as before.

**Measured** (2026-12-14, `~/swarmllm-gate/n1214/complete/ab600.sh`: the same rig, ONE dev binary, the owner's 4-part
model, no peer): owed passes kept — parts at +18, +68, +128, +188 s, **188 s** (the warm-up turned the +28 s pass away,
`wait_secs=31`; "running the pass a notify was owed (#600)" 31 s later; then a part a cooldown); `SWARMLLM_OWED_PASS=0` —
dropped as before — parts at +18, +308, +338, +608 s, **608 s** ("owed=false" on the
cooldown line), exactly the v0.3.344 release's. Both answered "Paris.". The rest is the rate cap, unchanged: one notify-driven pass a minute, one part a
pass at Minimal contribution.

**Prior art.** client-go's `util/workqueue` delays an item and never drops it: `AddAfter` merges a key already waiting
and keeps the EARLIEST ready time; lodash's `throttle` with `trailing: true` runs once at the window's end if a call
came during it. Both checked against source (12-14). The failure has no common name; Elastic's `rate_limit` processor
discards by design, which is the behaviour this removes.

**What a change must keep.** A new early return in a pass that means "not yet" owes the pass at the time it names,
through `owe_a_pass`; a later owed time never pushes an earlier one back. Tests
`a_notify_inside_the_cooldown_is_owed_a_pass_at_its_end_never_dropped`, `an_owed_pass_keeps_its_earliest_time`.

### A part the owner waits on starts the next pass when it lands (2026-12-14, FUTURE_WORK #602)

**What it replaced.** `swarmllm get-model` on a computer no other holds the model on fetches one part (its fair
share's seed); its entry then reads complete and auto-manage fetches the rest as the swarm's work — one part a pass
(`select_within_budget`'s per-cycle cap at Minimal and Moderate contribution), a notify-driven pass a cooldown (60 s),
each after a 15 s settle. The owner could not run the model until the last part landed, and the link sat idle ~54 s
of every minute: 188 s for a 4-part 3B after #600, ~18 min for an 18-part 14B on a link that moves a part in 6 s.

**Now** a pass that starts a part no computer holds (`holder_count` 0) of a model the owner chose
(`SharedState::owner_chose`) remembers it (`manager::parts_the_owner_waits_on`). A notify while one is remembered
settles 2 s, not 15; if the part has landed (or failed: no longer `is_shard_in_progress`), the pass runs at once, past
the cooldown, and notes the next. One such part is in flight at a time, so a slow link is never split many ways; a part
a peer holds, and every model the owner did not choose, keep the swarm's pace. Not `RoomFor::Hole`: that needs request
demand (`asked_for`), which an owner waiting for a download to finish has not made. Prior art: Windows' BITS runs a
FOREGROUND job at full speed and paces only BACKGROUND jobs to idle bandwidth (`scoring::owner_first`'s reasoning).
A/B `SWARMLLM_OWNER_PACE=0`.

**Measured** (2026-12-14, `~/swarmllm-gate/n1214/complete/ab602.sh`: the #600 rig — one dev binary, `get-model` of
the 4-part Llama-3.2-3B on a computer with no peer, HuggingFace through the allow-list proxy — then
`SWARMLLM_OWNER_PACE=0`): the owner's pace had the model whole at **+88 s** (parts at +18/+68/+78/+88: the seed, the
60 s peer warm-up, then one part ~8 s after the last), the swarm's pace at **+188 s** (+18/+68/+128/+188, #600's
figure). The #602 line fired 3 times, 0 in the paced arm; the parts themselves took the same (16.4 s against 15.8 s
in all). Both answered "Paris.".

**What a change must keep.** Only a part nobody holds of a model the owner chose, and only one that STARTED: the list
is noted after `trigger_download`, whose early returns (download slots full, the upload not settled, a claim lost)
leave a part not in progress — read as landed, it ran a pass past the cooldown at every notify (found by the
v0.3.345 pre-release review; re-measured after the fix: whole at +86 s, the #602 line 3 times). A stale list runs
one pass at most (taken when found landed). Tests `owner_pace_tests::{the_owner_waits_only_on_a_part_nobody_holds_of_a_model_the_owner_chose,
a_part_the_owner_waits_on_has_landed_only_once_nothing_is_in_progress,
a_part_that_did_not_start_is_not_waited_on}`.

## A computer short of the parts it needs to use the swarm fetches them, and prune never takes it under (2026-11-29, #518)

**What happened.** The first-hour rig for #515 (above) started the dev binary on a fresh data dir against the real
swarm (8 peers, a 13 GB budget, 133 GB free) and the node fetched NO part in 400 s, twice. Once the first models'
uploads had settled, the download pass turned down every part: 140 "not assigned on consistent hash ring", 69 "prune
would delete again once it landed" — 0-1-holder parts of gpt-oss-20b, Gemma 4 26B, a 122B, a 9B: models nobody runs,
which the use rule (#452) gives back however few hold them — and 29 "replica target met". Each rule is right for a
computer that already shares: it spreads copies across the swarm and keeps no copy nobody runs. None of them asked what
it left a computer that shares nothing, and since v0.3.271 such a computer cannot use the swarm at all
(`swarm_use`, `PARTS_TO_USE_THE_SWARM` = 2). A code map (2026-11-29) found no path that gives it those parts: the ring
gives a newcomer a part of a model people use with chance ~1/pool size per needed copy, only while the swarm is short
of copies; an owner's request raises a model's target only for that model and only by demand. The refusal's hint told
the owner "Turn on Auto-Download Models … once this computer holds 2 model parts, other computers will run your
requests" — with Auto-Download on, in a swarm like this one, it would not. The design note that set the gate said "parts keep flowing to a
computer that shares too few — fetching is how it starts to share" (`docs/invariants/network.md` § "A computer that
shares nothing may look at the swarm, not use it"): true of the gate, which never blocks a fetch, and not of the
rules that choose the fetch.

**Prior art.** BitTorrent's choking algorithm (Cohen 2003, "Incentives Build Robustness in BitTorrent" § 3.4): tit
for tat would starve a peer with nothing to trade, so one upload slot rotates as the optimistic unchoke, and "new
connections are three times as likely to start as the current optimistic unchoke as anywhere else in the rotation" —
a newcomer is handed its first pieces so it CAN reciprocate. IPFS Bitswap starts a peer with no history at a debt
ratio of 0. A contribution rule and the way a newcomer first meets it are one design. Here the newcomer fetches its own
parts (origin or peers), so the "unchoke" is a fetch-and-keep rule on its own side.

**The rule.** `SharedState::parts_short_of_using_the_swarm` = `PARTS_TO_USE_THE_SWARM` − the larger of the parts the
parts the last announcement lists and the registry's (a part that landed before the next announcement, which the
peers credit from its gossiped `Complete`) − the parts being written now (`shard_download_claims`). Counted high so nothing is fetched twice.
`gather_candidates` offers, while that is above 0, the parts the replica target or the ring would skip
(`ShardCandidate::to_use_the_swarm`); `select_within_budget` takes exactly that many first — past the would-shed check —
in ONE cycle (its cap is at least the shortfall: `Minimal` takes one part a cycle) and no `to_use_the_swarm` part after
it. The tiers still order them: a part the swarm is short of before a further copy. A part of a model people run is
NOT preferred over one of a model nobody runs: the first pass, ~150 s in, chooses among the four to eight models whose
uploads have settled (`auto_manage::canonical`), and on the night's swarm those were all models nobody ran; once the
computer shares more, the use rule gives such parts back down to the gate. Prune keeps a held part while the
computer counts (`parts_toward_using_the_swarm`) no more than `PARTS_TO_USE_THE_SWARM` (`KEPT_TO_USE_THE_SWARM`, in
`copy_kept_because` after the owner's and operator's rules, before the use rule), and its execution loop counts down
from that count as it gives parts back, because the announcement moves only at the next health round. Neither applies
at urgent disk pressure (`PRESSURE_URGENT`): the disk is the owner's — the download pass takes a part past prune's
question only where the part leaves the disk below it. The registry's count leaves out a model withheld as another
upload (`parts_the_next_announcement_lists`): its announcement does, so peers credit it nothing. A part the shortfall
chose whose peer transfer failed stays pending past prune's question too (`complete_pending_shard_fetches`), and
prune's all-or-nothing room check stops where the count would fall under the gate (`room_this_pass_could_make`'s
`may_give_back`), as its loop does. One residual is accepted: a second prune pass inside the same health round reads
the old announcement and can give back one part more; the next download pass fetches it again, and no loop follows
(review, 2026-11-29).

**Measured (2026-11-29, `ticket_1129.sh`: the dev binary on a fresh data dir against the real swarm, 8 peers, the live
node watching).** Asked at +69 s, the chat was refused ("shares 0"). At +190 s the first download pass chose exactly two
parts (Gemma 4 26B parts 4 and 9, one holder each; "fetching a part so this computer shares enough to use the swarm",
still_short 1 then 0), both from one peer at ~10 MB/s; they landed at +254 s and +257 s and the live node credited 2
parts at +261 s. The computer's own count (its announcement) followed at the next health round, +289 s; a chat asked
by hand was served. Nine prune passes after the parts landed gave back nothing. The existing rules then filled a
contiguous run of that model (card ranges, #506): six parts at +630 s. Before the fix the same rig fetched no part in
400 s, twice.

**What a change must keep.** Every part the download pass takes on the shortfall is one prune keeps (gotcha #795's
loop): the pass counts high, prune counts down, so a part fetched to reach the gate is never surplus at it. A new rule
that spreads or sheds copies is asked what it leaves a computer sharing fewer than the gate. Tests
`a_new_install_fetches_the_parts_it_needs_to_use_the_swarm`, `the_parts_a_computer_needs_to_use_the_swarm_are_kept`,
`prune_never_takes_a_computer_below_the_parts_it_needs_to_use_the_swarm` (each red with its half of the rule off),
`a_pending_fetch_a_new_install_needs_to_use_the_swarm_stays_pending`, and the stop in
`a_cooled_model_gives_its_room_least_recently_used_first`. The
auto-manage test fixture (`make_test_manager_with_config`) announces three parts, as the computers those tests model
share; `newcomer_with_config` announces none.

## `model::auto_manage::prune::effective_idle_secs` — residency is a hard UPPER BOUND on "idle since", and the worker's own `last_used` is the signal that moves

(2026-09-02, gotcha #437). The idle unload used to trust
`model_trust.last_request_at`, which NOTHING in the current code writes; a
two-day-old persisted value outranked a worker loaded 215 s earlier and the
model was unloaded five seconds after answering, so every request after that
paid a cold reload and lost the worker's prefix cache. `ModelProcessPool::
model_idle_secs` (seconds since `register_response`, the one place every
execution path passes) is now a fourth input, and residency clamps the answer.
A new "how long has X been idle" judgement must be bounded by "how long has
X existed", and must read a signal the COMMON path actually writes — grep for
the writer before trusting a doc comment that names one.

**Regional demand buys no idle reprieve (2026-10-12, field report #035).** The
loop asks `prune::stays_loaded_while_idle(idle, window)` (until 2026-11-02 also
`deliberately_held`), the one gate, and the tests call it rather than a copy. Regional demand once kept an
idle model loaded for up to an hour: it stood in for "is anyone asking US", from
before `effective_idle_secs` read the served clock. Once it did, what the demand
figure still measured was the region in the abstract plus this node's OWN
recent requests, an average that decays over tens of minutes — so a 14B the
owner had stopped using sat on 9.2 GB at "graphics card idle 20m" and the owner
unloaded it by a timer. Ollama unloads after `keep_alive` (5 min) whatever the
demand.

**A hold on a model's PARTS buys its memory nothing (2026-11-02).** The gate is
`stays_loaded_while_idle(idle, window)` — every model alike. A pin, locked parts,
a pool pin and the privacy setting had kept an idle model loaded 12x the window
(`IDLE_HARD_UNLOAD_MULTIPLIER`, an hour at the default), on the reasoning that
"a pinned model stays warm while the machine is quiet". But a download from the
dashboard pins what it fetches (`admin_hf::shards`, `pinned_by_user`, #389 (b)),
so EVERY model a person had downloaded held the card for an hour after its last
reply: measured on this node, gpt-oss-20b 6.5 GB of the 8 GB card (7,376 MiB
used) 28 minutes after the release check, the owner asking why the card was full
with nothing running; every idle unload in that log fired at 3,648-3,898 s idle
against `threshold_secs=300`. Each of those holds is a statement about the FILES,
which an unload never touches; the one setting about memory is
`idle_unload_secs` (`0` keeps models loaded). The check also moved off the
auto-manage tick (5 min) onto a 30 s clock: a model waited up to a whole tick past
its window. Ollama's `keep_alive` (5 min, whatever the model) is the reference.

## An admitted prompt is RECORDED, not just decided

(2026-09-05).
`KvCacheStore::record_prompt_admission` / `outstanding_admission_bytes`;
`ensure_room_for_prompt` adds the outstanding total to the live figure before
calling `admit_prompt`, and records its own claim once admitted.
**Why**: admission reads occupancy, decides, evicts and returns — and the
prefill allocates afterwards. On the batched path they are not even adjacent:
`admit_slot` marks the slot `Prefilling` and returns to the worker's message
loop, with the chunks run on later scheduler ticks. So the next prompt is
weighed against memory the previous one has already been promised, and the
loop being strictly sequential does not help — the window spans a return to
it. The coordinator-side reservation (`peer_vram_commitments`, #457) makes two
large prompts reaching one worker rare, not impossible, and the peer's own
admission is what these rules call the backstop.
Three things a change must keep. **The claim is drawn down by what that
request has actually allocated**, so nothing is charged twice. **`clear_request`
releases it**, so all eight worker paths that end or abandon a request inherited
the release unedited and a new one cannot forget. And **the TTL sweep covers the case draw-down cannot** — a prompt
admitted and then never prefilled at all.

⚠ **The draw-down is NOT a leak bound, and this file said it was for two
releases** (corrected 2026-09-17, gotcha #637). "A claim nothing removed
contributes zero once its prefill finished" holds only while the request's cache
entry is in `caches`, because that is where the draw-down reads what was
allocated. Delete the entry and the subtrahend goes with it: the claim springs
back from zero to its FULL size. `cleanup_request_id` did exactly that — it
released `reserved_positions` and the caches and left `admitted_claims` — so
every request on the SEGMENT path (`DaemonMsg::ReleaseRequestKv`, which is every
request on a node serving a model it holds, since a single local segment is
still assembled as a pipeline) left its whole admission owed until the TTL
sweep. Measured on the live node: a 5101-token prompt left 1848 MB owed against
a 3042 MB conversation budget, and identical prompts were refused for ten
minutes with advice ("close other programs") that could not work. The two maps
are released together by `forget_request_bookkeeping`, which both cleanup paths
call. **Introduced by the fix for report #019** — before it the forward path
released nothing, so the entry stayed and the draw-down was correct; freeing the
memory is what started the phantom charge. Pinned by
`a_finished_requests_admission_claim_does_not_outlive_its_cache`.

**The general form**: a quantity defined as "X minus what Y has already done"
becomes plain X the moment Y is deleted. Any offset that reads a second
structure must be asked what it reads when that structure is gone. `promised_mb` appears beside
`live_mb` in both DIAG lines, because a refusal caused by an invisible
reservation is the kind of thing a reader invents a mechanism to explain.

## `inference::split::kv_budget::admit_prompt` + `PrefixCache::release`

(2026-09-02, gotcha #440) — ONE decision for a whole prompt, before prefill,
charging live caches PLUS the prefix cache's snapshots (the same device
memory, previously charged nowhere): fit → evict cached prompts, oldest hit
first → refuse with a 503 at token 0. Wired at both worker entry points
(`ensure_room_for_prompt`, after the lookup and before hydration — hydration
is itself an allocation of the matched prefix). The per-chunk guard below now
charges `KvOccupancy::external_bytes`, set by the worker after every
snapshot insert or release. **A budget must see every tenant of the memory
it bounds**: on an 8 GB card the second 6.4k-token prompt found ~300 MB free,
was admitted against a KV-store-only figure, and its cache landed in WSL2's
host-backed memory — 3-5 tok/s where the empty card did 19-33, with nothing
refused and nothing logged. A cache of reconstructible data ranks below the
request in hand. **The snapshot taken AFTER a prefill is sized the same
way** (`plan_snapshot` → `insert_from_kv(.., room)`): it is a full
copy of the request's own cache, and taken whole it put the card straight
back over the top — every reply cut at the next growth quantum, measured
after the admission half alone had shipped to the card. Older prompts go
first, then the snapshot is cut to what fits (a partial prefix still saves
its length next turn — `lookup` narrows), then skipped.
`SWARMLLM_KV_PREFIX_CHARGE=0` disables all of it for A/B.
**The per-chunk guard goes through `KvCacheStore::claim_room`**, which
evicts through `set_external_evictor` (installed by the worker over its
prefix cache, `Weak` on both sides) BEFORE refusing. Shipping the charge
without the eviction (v0.3.149) refused admitted prompts mid-prefill
where the release before had served them slowly. **A guard that can see a
reclaimable tenant must be able to reclaim it, or it is stricter than the
guard it replaced.**
**The reconciliation covers the PROCESSOR too** (2026-09-04, gotcha #462).
`device_free_and_total_bytes` answers for `Device::Cpu` from sysinfo's
`available_memory` (cached 250 ms — every caller is already off the
per-token path), so a CPU worker's budget is reconciled exactly as a card's
is. It had a CUDA arm and no processor arm, so `kv_budget_now` returned the
load-time figure unchanged and a CPU worker's ceiling stayed the grant the
daemon made at spawn, for life: it could not see a second worker start, the
machine fill, or **its own weights grow** when repeated local-standby
failovers took it from 12 to 29 of a 48-layer model — the process was killed
and a reply that had already streamed 238 tokens over ~10 minutes was lost.
`available`, never `free`: reclaimable page cache is memory this process can
have. **A reconciliation written for one device is not device-independent
because its arithmetic is — grep the "cannot say" arm and ask which
population lands there.** Here it was every processor-only node.

**The budget is reconciled with the CARD at every decision that takes
device memory** (2026-09-03): `SplitModel::kv_budget_now(live, cached)` =
`min(load-time budget, live + cached + free_now − margin)`, `free_now` from
cudarc's `mem_get_info` (microseconds), margin 5% of the card with a
256 MB floor (`kv_budget::budget_reconciled_with_device`). Asked by
`ensure_room_for_prompt`, `model_worker::room_beside_live` and the per-chunk
guard — never on the per-token path. **The load-time budget is a
prediction; the card is the fact**: `kv_headroom_bytes` was taken from free
memory at load and could not see a tenant that arrived later (a second
worker, the full build's llama.cpp context, a snapshot), so on the released
v0.3.149 it said 4491 MB of room where the card had ~2 GB, and the admitted
prompt's cache spilled to host memory at 1.95 tok/s. The reconciled form is
invariant under evicting a cached prompt (bytes move from `cached` to
`free_now`), which is what keeps `admit_prompt`'s evict-then-fit arithmetic
valid against it. A device that cannot say (the processor) leaves the
load-time figure alone; `None` still means unknown, never zero.

## A card's free memory is read after a synchronize

(2026-09-26, `docs/FUTURE_WORK.md` #121.) `kv_budget::device_free_and_total_bytes`
synchronizes the device's stream before `mem_get_info`, and it is the only
reading of device memory behind a budget decision (`SplitModel::kv_budget_now`
→ admission, snapshot sizing, the executor's growth guard).

**What it replaced.** The reconciliation above says an eviction "moves x from
`cached` to `free_now`". On a card that was never true at the moment it was
read. cudarc 0.19.9 frees every `CudaSlice` with `cuMemFreeAsync` when the
device supports memory pools (`Drop for CudaSlice`, gated on `has_async_alloc`),
and a pool returns freed memory to the device — the only memory `cuMemGetInfo`
counts as free — at the next stream, event or context synchronize: its release
threshold defaults to zero and nothing in this repo or the vendored candle
raises it (CUDA Runtime API § Stream Ordered Memory Allocator,
`cudaMemPoolAttrReleaseThreshold`). So the reading after an eviction, or after
the previous request's cache was dropped, still counted those bytes as used.

**Measured** on the released v0.3.207, isolated node, RTX 3070 Laptop 8 GB, one
model, nothing else in flight. llama-3.1-8b: a 1,835-token prompt served, the
next of the same size refused — "0 MB in use, 683 MB available" against a
1,336 MB budget — four runs of four, with the prefix cache ON and OFF alike, so
the cache was not the cause: the first request's own released cache was enough.
The same shape on llama-3.2-3b, qwen2.5-coder-7b (right after the loader logged
that the budget "comfortably covers" 9,405 tokens), phi-3.5-mini and
qwen3-1.7b. The budget dropped by exactly what had just been released: phi
2,197 → 780 MB (the 1,417 MB evicted 674 µs earlier); qwen3 2,899 → 1,410 MB a
full 1.4 s later, so this is not a race to be waited out.

**Verified**, A/B/A/B inside the new `--features cuda` build with
`SWARMLLM_KV_DEVICE_SYNC=0` as the control, confirmed in the worker's own
environment: with the synchronize, three 1,835-token prompts on the 8B all
served, zero refusals, twice; without it the second was refused against
661 MB, twice. qwen2.5-coder-7b's three 4,029-token prompts and phi-3.5's
three 2,011-token prompts, each refused on v0.3.207, all served.

**What a change here must keep.** The synchronize stays inside the one reading,
not at its callers — every caller would otherwise have to remember it, and a
new one would not (`.claude/rules/architecture.md` § "One invariant, N paths").
It costs a wait for queued work, so the reading stays off the per-token path:
admission, snapshot sizing and the guard on a growth boundary only. The
loader's figure at load (`query_gpu_vram_free_mb`, before the model's weights
exist) has nothing of ours to miss and is left alone. Guard:
`the_cards_free_memory_is_read_after_a_synchronize`, with the unsynchronized
source planted in `the_free_memory_sync_guard_catches_an_unsynchronized_read`
— the arm is CUDA-gated, so no default build or test compiles it.

**A flowing level leases its budget** (2026-11-25). From 2026-11-22 every
flowing forward's head-room claim counts the walk's checkpoint pair
(`bytes_a_flowing_forward_may_add`, a security review's fix), so every level of
a recurrent drafter's tree, and every flowing forward of a target, read the
device: a synchronize and `cuMemGetInfo` (85-105 µs, Fable pass 11-24) — ON the
per-level path this section keeps the reading off, for the same bytes again
each level (the pair is taken as the last is let go). *Now*: a level whose
forward newly allocates no position and claims no more flowing bytes than one
that read the device within `kv_cache::FLOW_ROOM_LEASE` (250 ms, the
processor reading's `SYSTEM_MEMORY_TTL`) is weighed against that reading's
budget (`KvCacheStore::leased_flow_budget`, per memory); a claim the lease
would refuse reads the device first, so a lease never refuses or clears
anything. Sound because the reconciled budget, `min(load-time, ours + free −
margin)`, does not move when THIS store's caches grow or its snapshots go; what
a lease cannot see is memory another program took in the last quarter second,
which an ordinary decode step between growth boundaries never re-reads either.
*Measured* (the pace probe `flowing_levels_pace_captured_and_op_by_op`, 8 rows,
the card 60-66 °C before each run, four runs an arm interleaved,
`~/swarmllm-gate/deep/lease1125/run_lease.console`): a captured level, median
of runs, 0.8B 5.62 → 5.44 ms (best 5.53 → 5.33), 2B 9.66 → 9.45 (9.50 → 9.31);
150-154 of the probe's 160 levels leased, 0 under the switch. *Must keep*: the
claim itself is weighed every level against the store's occupancy as it is;
a larger flowing claim (the flow's store grew — a real allocation) or any new
position reads the device. A/B `SWARMLLM_FLOW_ROOM=per-level`; test
`a_flowing_levels_budget_is_leased_only_for_no_larger_a_claim_and_a_quarter_second`
(fails with the claim-size condition removed). Prior art: PyTorch's CUDA
caching allocator reads the device's free memory only to word an
out-of-memory error, after its cache, `cudaMalloc`, a flush and a retry have
failed (`c10/cuda/CUDACachingAllocator.cpp`).

### A reply is reserved by what it can reach (#122)

`ensure_room_for_prompt` takes the reply's reserve as a REQUIRED argument:
`reply_reserve_positions(max_tokens)` — the granted budget plus a 32-position
speculative-draft margin, never more than one quantum — from both chat entry
points; the full `REPLY_RESERVE_POSITIONS` from a segment's prompt pass, which
never sees the budget. With the quantum as the reserve the figure is exactly the
old one (`round_up(p + 512) == round_up(p) + 512`), so only a reply budgeted
under a quantum changes. Before, every short chat held two quanta: on the 8B,
f32 cache plus its f16 mirror, 384 MB a chat, and a fourth 45-token chat was
refused against 1,152 of 1,336 MB. After, four chats at once served on the 8B
and on phi-3.5 (768 MB a chat before, full multi-head attention). The item
above this one — "a twenty-token prompt reserves two quanta … ~4 MB per
request" on a 3B — was wrong by ~30x (a quantum there is ~117 MB f32); the
reserve is now one quantum for such a chat.

**Advice follows the cause.** A refusal where the prompt would fit an empty cache
but other live conversations hold the room (`other_conversations_hold_the_room`,
and the executor's matching check) says it fits once they finish; only a prompt
too long for the card is told a shorter one will work. Still open: WAITING
behind live requests instead of refusing. Batched admission runs inside the
worker's one message loop, so a wait there would stall every other chat's
decode; it needs a deferred-admission queue, and in a swarm it trades against
the re-plan to a peer that the refusal already buys.

**From the rules file (moved 2026-10-02):**

**`kv_budget::device_free_and_total_bytes` synchronizes the device's stream
before `mem_get_info`, and adds what this process's pool keeps unused.** cudarc
frees through the card's memory pool (`cuMemFreeAsync`); a buffer freed on the
stream counts as unused only after a synchronize, so an unsynchronized reading
counts what the previous request just released as still in use — the next long
prompt was refused against half its budget, every time, on the released
v0.3.207 (#121). Since #146 the pool KEEPS freed memory (below), which
`mem_get_info` reports as used; `cuda_pool::reusable_bytes` is the other half of
"free for this process". Every budget decision reaches the card through
`SplitModel::kv_budget_now` → this one function; a new reading of device memory
goes through it too. Guard: `the_cards_free_memory_is_read_after_a_synchronize`;
A/B: `SWARMLLM_KV_DEVICE_SYNC=0`.

**A reply is reserved by what it can reach** — `reply_reserve_positions(max_tokens)`,
a REQUIRED argument of `ensure_room_for_prompt`; a segment's prompt pass, which
never sees the budget, passes the full `REPLY_RESERVE_POSITIONS`. And a refusal
caused by OTHER live conversations says to wait, never to shorten the prompt
(`other_conversations_hold_the_room`, both refusal sites) (#122).

## A card's KV budget is kept whatever the context setting (2026-10-09)

**What.** The loader records a card worker's KV budget (`kv_headroom_bytes`, reconciled with the
card at every decision by `SplitModel::kv_budget_now`) whether or not
`inference.max_seq_len_override` is set.

**What it replaced.** It was recorded only when the override was UNSET. The condition came in with
2907cb7e (2026-07-29), when this step SHRANK the context to what the card could hold, and "an
explicit setting wins" meant "never shorten a context the operator named". On 2026-08-08 the
shrink became a runtime budget — refuse one request that does not fit NOW, never shorten a context
— and the condition stayed. So a node set up for an agent, which is exactly what the override is
for (the README's advice to agent users), admitted every prompt and let the cache grow past the
card. On WSL2 and Windows the driver backs the overflow with host memory instead of failing, and
every decode step then reads the cache over PCIe: #440's crawl, which `admit_prompt` +
`kv_budget_now` had removed for every other node. The comment's backstop — "the load-time OOM
fallback to CPU" — runs at load, before any cache exists, so it never saw the overflow.

**Measured** (the released v0.3.231 against this change, Qwen2.5-Coder-7B on an RTX 3070 Laptop
8 GB, `max_seq_len_override = 32768`, a 15,648-token prompt of real text, 64 tokens out;
`~/swarmllm-kv194/run.sh` step 4):

| | outcome |
|---|---|
| v0.3.231 | answered in **307 s** (0.2 tok/s overall); the card peaked at 7885 of 8192 MiB; no budget line in the worker's log |
| this change, f32 + mirror (`SWARMLLM_KV_F16=0`) | refused before the prompt pass in 5.8 s — "short by 516 MB" — which a swarm re-routes to a peer |
| this change, the half cache | answered in **51.5 s**; budget "comfortably covers" 38,164 tokens |

**What a change must keep.** A setting that names a longer context raises the ceiling a
conversation may grow to; it never switches the memory guard off. Any new skip of the budget needs
its own measurement of what the card does without it.

## `inference::split::kv_budget`

(2026-08-08) — the KV memory budget and the
admission check against it. The loader records the model's `kv_budget_bytes`
(from `kv_headroom_bytes`); before a forward ALLOCATES more positions,
`forward_inner_body` asks `KvCacheStore::claim_room` (→
`kv_budget::claim_exceeds_headroom`) against `kv_budget_now` — the load-time
figure capped by what the card has left — and claim_room evicts cached prompts
before it refuses. A refusal is `LocalMemoryUnavailable` (503; the router
re-plans, in a swarm onto a peer). Updated 2026-10-02: until then this section
named `quantum_exceeds_headroom` and `positions_claimed`, both since renamed. **Do NOT re-introduce a load-time
context clamp** — one existed, it shrank every user's context so a single
full-length conversation would fit, and it did not bound concurrency at all.
Three invariants a new caller must preserve: the check runs ONLY when
`kv_budget::positions_to_allocate` is non-zero — zero for almost every decode
step, read off the buffer the request already holds, reservation included
(otherwise it walks the whole store per generated token for an answer that is
almost always "no") — or the forward is a tree that FLOWS through recurrent
layers, which grows the cache on every forward by the rows the flow keeps
(`KvCacheStore::bytes_a_flowing_forward_may_add`, added to the claim since
2026-11-22: ~80 KB a row a layer on a 27B-class model, which the positions
figure never saw — security review, `docs/plans/recurrent_flow.md`; less what the
forward lets go as it begins, since 2026-11-27 — the last rollback copy's own pair, counted in use
until then, and a flow's first forward's `previous` pair: `SsmState::bytes_a_flow_lets_go_as_it_begins`.
Claimed whole, the pair was counted twice, and every 27B flow over a far card refused at 259 MB in
use plus 224 claimed against 441 at its first forward; a tensor anything else still holds is
never credited, and the flow script's tests check every forward grows by no more than its claim; and
the occupancy itself lists a tensor its holders share ONCE — `SsmState::tensors()` dedups by id, since
the flow's start, anchor and the state before it are clones of `current`, gotcha #1188);
it charges the
POSITIONS claimed, not one quantum, because a prefill jumps many quanta in a
single forward and charging one under-counted the largest claim a request
ever makes by 10x; and `kv_budget_bytes: None` means UNKNOWN, never zero — every CPU node
and any GPU node whose free VRAM could not be read records `None`, and reading
that as a zero budget refuses everything.

## A prompt of known length is reserved, not grown into

(2026-09-12, FUTURE_WORK #32.) `KvCacheStore::set_reserved_positions` is
written by the worker at the top of `ensure_room_for_prompt` — the first
point the prompt's length is known, before any budget question, since a node
with no budget still pays for growth — with `kv_cache_reservation(prompt) +
REPLY_RESERVE_POSITIONS`, the same figure admission charges. The executor
reads it (`reserved_positions`, clamped to the context window) and hands it to
`new_kv_cache` as the size of each layer's FIRST allocation; prefix-cache
hydration builds its caches to the larger of the snapshot and the reservation,
so the suffix appends into the same buffer. **`SeqCache::with_capacity(dim,
initial, grow_by)`** separates the first allocation from the growth quantum;
`new` remains the case where they agree, and the f16 mirror is born the same
size as the f32 cache it shadows.

**Why.** The cache grew by `Tensor::cat` in 512-position quanta, and a
concatenation copies everything so far: a 20837-token prompt on a 3B was 41
grows per layer, 2279 `cat` calls, **97 GB copied**, each step holding the old
buffer, the new block and the result live at once — ~170 MB of transient per
layer at that length — and every one of those was a fresh device allocation on
a card admission had just judged full. None of it was charged: admission
charges the FINAL size. That is the shape of the field OOM in FUTURE_WORK #32
(v0.3.168, `xlam-2-3b`, prompt privacy on, 20837 tokens: `CUDA_ERROR_OUT_OF_MEMORY`
during the forward, and a 16126-token retry that ran five minutes without a
first token). vLLM allocates a request's KV blocks for the whole prompt before
prefill runs (Kwon et al., *Efficient Memory Management for LLM Serving with
PagedAttention*, 2023, §4.1) — a 32K request holds 32K of capacity from the
start, never grown into — and the general rule in every production cache is
the same: allocate once, write in place, never `cat`.

**What a change here must keep.**

- **The guard charges what will be ALLOCATED, read off the buffer.**
  `kv_budget::positions_to_allocate(allocated, reserved, total_seq, quantum)`
  replaced `positions_claimed(index_pos, total_seq, quantum)`. The old form
  derived the buffer from `index_pos` rounded up, which is true only while a
  cache grows from one quantum; a reserved cache is larger than that from its
  first append, so the old arithmetic charged a reply for every quantum
  boundary it crossed inside memory it already held, and could refuse it for
  room it did not need. `allocated` comes from `KvCacheStore::allocated_positions`
  — the buffer, not the tokens; 0 before the first append. The first
  allocation's claim is `max(reserved, round_up(total_seq))`, which is what
  `new_kv_cache` then allocates, so the claim and the allocation cannot drift.
  Rounding is by `layers::kv_growth_quantum(max_seq_len)` — the quantum the
  cache is actually built with (`KV_CACHE_GROWTH_TOKENS`, or the whole window
  when that is smaller) — not the bare constant, which over-charged any model
  whose window is under a quantum by up to 4x and was one more way for the
  claim and the allocation to disagree.
- **The test that guards the ratchet drives a real growth.**
  `a_refused_request_gives_back_the_cache_it_had_taken` used to re-run
  `index_pos = 0` on the same request, which never grows anything; it passed
  only because the old guard derived its claim from the position. It now
  sends a first chunk that fits and a second that outgrows the buffer, on a
  model whose window is wider than a quantum (`make_test_split_model_with_window`)
  — the default 128-position test model can never grow, which is why no test
  had exercised a growth boundary against the guard until now.
- **Absent means "grow as before".** A forward whose worker never recorded a
  reservation — speculative verify rounds, tensor-parallel phases, the bench
  harnesses, a request on a build that predates this — reads 0, `new_kv_cache`
  clamps that to one quantum, and every number the budget sees is the number
  it saw before. Nothing may treat 0 as "hold nothing".
- **`SWARMLLM_KV_RESERVE=0`** records no reservation, so the two behaviours
  compare inside ONE binary: the executor's `DIAG: KV cache growth during a prompt chunk` line reports `growth_steps` (from the process-wide
  `KV_GROWTH_STEPS` counter, one per `cat`) — with the switch on it must read
  0 for the prompt pass, with it off the old count. That line, not a faster
  wall clock, is the mechanism check. Measured 2026-09-12 on an isolated
  node, qwen2.5-0.5b (24 layers) on the processor, a 1901-token prompt:
  `reserved_positions=2560 growth_steps=0` with the reservation;
  `reserved_positions=0 growth_steps=144` without — three concatenations
  (512→1024→1536→2048) × K and V × 24 layers, exactly the arithmetic.
- **The reservation is per REQUEST and dies with it** — recorded beside
  `admitted_claims`, released by `clear_request`, `cleanup_request_id` and the
  TTL sweep. A retry replaces it, never stacks.
- **A small chat now holds its reply reserve.** Admission has charged
  `REPLY_RESERVE_POSITIONS` since gotcha #440; the memory is now actually held
  from the first token rather than claimed at the first quantum boundary, so a
  twenty-token prompt reserves two quanta where it held one. On a 3B that is
  ~117 MB per request (one 512-position f32 quantum; this line first said
  ~4 MB, wrong by ~30x), and on an 8 GB card it capped an 8B at three chats —
  so since 2026-09-26 a reply budgeted under a quantum reserves only what it
  can reach (§ "A reply is reserved by what it can reach", #122).
- **Not reproduced here.** The card is 8 GB with ~3.6 GB in use, so admission
  refuses the prompt lengths that reach the failure; the mechanism is
  established by reading, arithmetic and the growth counter, not by observing
  the OOM stop. The reporter's machine is the place that can confirm it.

## `inference::process_pool::worker_socket_path`

(2026-09-04, gotcha #449) —
the worker IPC socket path, and the ONLY place it is built. `sun_path` in
`sockaddr_un` is a fixed array of **104 bytes on macOS/BSD and 108 on
Linux**, so a path one byte over does not truncate — `bind` refuses, the
worker never starts, and since prompt privacy keeps the first and last
layers local, the node answers nothing at all whatever the swarm holds.
That was every request on every Mac: macOS hands each user a private
per-boot temp dir (49 characters, measured) and the name was
`swarmllm-worker-<36-char uuid>.sock` (57).
Three things a change must keep. The name stays SHORT
(`worker_socket_filename`, 12 hex chars — every character here is one the
directory cannot use). `$TMPDIR` is tried first (per-user and private on
macOS, short on Linux) and `/tmp/swarmllm-<uid>` only as a fallback,
created 0700 and **verified after creation** — `/tmp` is world-writable, so
a pre-created hostile directory is the attack, and the check is
`symlink_metadata` + uid + `mode & 0o077 == 0`, refusing rather than
repairing. And the arithmetic lives in `first_dir_that_fits`, a pure
function tested against the literal 104: **a platform-dependent length
limit is invisible to a single-platform suite**, so a test that asks the
host cannot see the bug that only exists on the other host.

## What a task took, a task gives back by being dropped

*Rule: `.claude/rules/arch-worker-memory.md` § "What a task took, a task gives back by
being dropped". Found by audit 2026-09-14, each verified against the code.*

### The shape

A resource acquired, then an `.await`, then a plain statement giving it back.
That statement runs only if the await RETURNS. Two ordinary things stop it:

- **`cancel::unless_cancelled` cancels by dropping the future.** It is the
  standard way a client disconnect or Stop reaches running work.
- **`abort_handle().abort()`** from the `CancelInference` handler. Tokio drops
  the task's future wherever it is suspended. **No in-band checkpoint can help**
  — `bail_if_cancelled` bracketing defends against cooperative cancellation and
  is powerless here.

### The three instances

**`PendingSpawnCharge`** — `get_or_spawn` charges `vram_reserved_mb` /
`ram_reserved_mb`, then awaits `spawn_worker` (a subprocess spawn plus an IPC
connect; `WORKER_CONNECT_TIMEOUT_SECS` is 30, so the window is seconds). Release
lived in the `Err` arm and in the `WorkerHandle` the `Ok` arm creates. Dropped
mid-await, neither exists — and the `Err` arm's own comment already said what
that costs: *"Leaving the charge would shrink the budget permanently."* The
budget is keyed by model and accumulates, so repeated cancellations during cold
starts shrink the node's usable memory monotonically until a restart, while the
logs report headroom that is not real.

Two live triggers. `pipeline::local_generate::try_local_generate_fastpath`
**wraps** `pool.generate(..)` in `unless_cancelled` — the exact pattern
`forward_direct` rules out in a comment two thousand lines away, so this is
gotcha #459 reintroduced by a file added later. And `CancelInference` aborts the
task serving an inbound segment, which no bracketing can survive.

The guard is armed only ACROSS the await and disarmed the moment it returns
(`handed_back_to_the_caller`), so the `Ok`/`Err` arms keep owning the charge
exactly as before and cannot double-release.

**`InboundForwardSlot`** — the per-peer concurrency count and the
abort-registry entry for one inbound `LayerForward`. Both were statements after
`handle_layer_forward(..).await`, and that function processes untrusted network
input, so a panic skips them too. The sweep is
`peer_forward_counts.retain(|_, v| v.load(..) > 0)`: it removes entries that
have reached ZERO and **cannot repair one stuck above it**.
`max_forwards_per_peer` is `(max_concurrent_forwards / 2).max(4)`, so **four**
leaked forwards from one peer refuse every later forward from it with "per-peer
limit reached" while nothing is in flight. A `NodeId` is cryptographically
stable, so reconnecting does not clear it; only a restart does.

### What a change here must keep

- Release by `Drop`, never by a statement after an await. If a resource must
  survive the await's return, disarm the guard at that point rather than moving
  the release back out.
- A guard that is armed across an await must not double-release on the normal
  path — disarm, and test both directions.
- Do not answer "is this cancellation-safe?" by finding a `bail_if_cancelled`.
  That defends against cooperative cancellation only; an external `abort()`
  ignores it entirely.

**From the rules file (moved 2026-10-02):**

Three resources were released by plain statements placed after an `.await`,
which run only when that await RETURNS. Two ordinary things stop it doing so:
`cancel::unless_cancelled` cancels by DROPPING the future, and
`SwarmMessage::CancelInference` calls `abort_handle().abort()` — and **no
in-band checkpoint can defend against an external abort**, so `bail_if_cancelled`
bracketing is not a defence either.

- **`PendingSpawnCharge`** (`inference::process_pool`) — memory charged by
  `admit_to_gpu`/`admit_to_cpu` before `spawn_worker(..).await`. No
  `WorkerHandle` exists yet, so nothing downstream reconciles it; the budget is
  keyed by model and ACCUMULATES until a restart.
- **`InboundForwardSlot`** (`daemon::dispatch`) — the per-peer forward count and
  the abort-registry entry. The sweep removes entries that reach ZERO and cannot
  repair one stuck above it, and `max_forwards_per_peer` floors at 4, so four
  aborts permanently refuse everything that peer sends afterwards.
- **`ShardDownloadClaim`** — see the rule above.

**`local_generate.rs` WRAPPING `pool.generate(..)` in `unless_cancelled` is how
this came back**: `forward_direct` brackets the same call instead, and its
comment says why — "dropping a load half-done abandons a spawning subprocess"
(gotcha #459). A rule that lives only in a comment gets re-broken by the next
file.

## A storage budget must count what is on disk, and may only count what can be freed

**Rule:** `.claude/rules/arch-worker-memory.md` § the `storage_budget` /
`held_disk_bytes` bullet.

### What happened (measured 2026-09-14, fixed 2026-09-17)

`held_shard_bytes` prices the MANIFEST, so it can only see `shard_NNN.bin`. The
live node held **33062 MB on disk against 31423 MB counted** — a 1637 MB gap,
~5%, invisible to the setting the user typed. The breakdown matters, because it
is not evenly spread:

| file | bytes here | note |
|---|---|---|
| `tied_output_weight.bin` | **1566 MB** (4 files) | 95% of the gap; 279 MB for one 1.3 GB model |
| `gguf_header.bin` | 71 MB (13 files) | one per model, ~6 MB |
| `mmproj.gguf` | 0 here | 595 MB for LLaVA-7B when present |
| quarantined / dead `.tmp` | varies | nothing sweeps them |

**The sharp edge is a cancelled download.** The parts are cleaned up correctly,
but the header and tied weight stay — ~287 MB attached to a model that then
counts as zero shards and therefore zero bytes. Repeated cancels accumulate disk
the budget cannot see at all.

### Why the accounting fix alone would have been a REGRESSION

Prune deletes `shard_NNN.bin` and nothing else. Disk pressure
divides `held_bytes` by the budget, so counting bytes prune cannot free gives a
node near its limit a floor it can never get under: it sheds two shards per
model per cycle, forever, and the redundancy check is the only brake. That is
exactly the shape of the still-open sole-replica prune report
(`docs/FUTURE_WORK.md` item 49), which describes a node in a continuous
urgent-pressure prune loop that ended up missing shards it was the sole replica
of.

So the fix is a PAIR, and the halves must not be separated:

1. `held_disk_bytes` measures the models directory.
2. `prune::reclaim_orphaned_model_files` → `shard::cleanup_orphaned_model_files`
   gives back the derived files of any model this node holds no part of, once
   per prune cycle.

Convergence is preserved because shedding a model's last shard makes its
leftovers reclaimable on the next cycle.

### What a change must keep

- **Four guards on the deletion, all required**, each verified by removing it
  and watching its test go red: the registry records no held part (which
  includes the `MMPROJ_SHARD_INDEX` sentinel, so a node holding only a vision
  encoder is skipped); no `shard_NNN.bin` remains on disk (a file present but
  unregistered means mid-adoption, not gone); no download of the model is under
  way (`ModelMgmt::model_download_under_way` — a claim, OR a registered download
  not yet finished); and no derived file of it is younger than
  `shard::DERIVED_FILES_KEPT_FOR` (1 h). `manifest.json` and `hf_source.json` are
  kept — they are what the model IS.
- **The header stays while it is in use** (2026-12-21, #659). Given back an hour after
  its WRITE, a model's header was fetched again (2.0 s for Gemma 2 2B, 1-3 s for the
  35B's 11 MB) by the first ask after each restart, when the plan needs its geometry.
  `SharedState::model_header_here` (the request path's one header reader) marks it
  used (`ModelMgmt::header_used_at`); the sweep marks a header it has not seen used
  since this node started as used at that moment, and keeps it
  `shard::HEADER_KEPT_AFTER_USE` (24 h) past that (`prune::header_kept_by_use`,
  `keep_header`) — unless disk pressure is urgent. The other derived files keep the
  hour. Prior art: kubelet's image garbage collection keeps `lastUsed` and
  `firstDetected` in memory and, after a restart, waits its whole maximum age before
  an image counts as unused. Test `a_header_in_use_is_kept_past_its_write_and_goes_once_unused`
  (red with `SWARMLLM_HEADER_KEPT_BY_USE=0`, the A/B).
- **Claims alone are not "a download is running"** (2026-11-17, gotcha #1128). A
  download fetches the header and side files BEFORE it claims its first part, so a
  sweep reading only claims took a dashboard download's header three seconds after
  it landed; the six parts arrived and the model would not load until a restart
  fetched the header again. The registered download covers the owner's and the
  automatic downloads; the age covers a writer that registers nothing (the
  download pass learning a header for its plans) — `git gc`'s `prune --expire`
  grace exists because a writer creates objects before the refs that name them.
  Tests: `a_download_before_its_first_part_keeps_its_header`,
  `a_derived_file_written_just_now_is_kept_with_nothing_registered`.
- **Losing the derived files is cheap where it is not free.**
  `tied_output_weight.bin` (and every other sidecar in
  `GgufTensorMeta::sidecar_tensors`) is extracted from `shard_000.bin` by
  `daemon::manifest::extract_sidecar_tensors` and re-extracted automatically
  at startup.
- **The byte figure and the shard COUNT are different questions.**
  `storage_budget_now` takes bytes from the directory and the count from the
  registry; pricing the count off the directory would count a header as a shard.
- **Not cached.** The consumers are a timer pass and user-triggered handlers; a
  cached storage figure that lags a prune is its own defect.

### The trap found underneath it

`auto_manage::test_support::make_test_manager` never set
`config.node.data_dir`, so `Config::default()` pointed every auto-manage unit
test at the developer's real `~/.local/share/swarmllm`. Harmless only while
nothing under test touched the filesystem — the moment the budget measured a
directory, a test asserting a node "holding 14 GB" measured this machine's
actual 33 GB. **When a pure-logic function starts touching the filesystem, audit
the fixtures before the code** (gotcha #629). `write_sparse_shards` gives a test
real multi-gigabyte holdings via `set_len` at no disk cost.

## `ModelProcessPool::notify_every_worker` — a fan-out to every worker is bounded

**The rule.** One fire-and-forget message to every live worker, with both waits
bounded, running concurrently. `cancel_request` and `release_request_kv` are its
only callers.

**What it replaced.** Both open-coded the same loop: `worker.writer.lock().await`
then `send_daemon(..).await`, neither bounded.

**Why it matters.** `cancel_request` is awaited INLINE from the dispatch loop's
`CancelInference` arm (`daemon/dispatch/mod.rs`). That loop is the single
consumer of `network_out`, which carries gossip AND every inbound `LayerForward`
/ `LayerResult` / `StreamingToken` / `RemoteGenerateRequest`. An unbounded wait
there makes the node a black hole for the swarm while `/health/ready` still
answers `true` — which is what `docs/FUTURE_WORK.md` #90 records for 45 minutes
on 2026-09-18. **It is NOT established that this call site caused that
incident** — the worker had been idle-unloaded two hours earlier, so the fan-out
would have short-circuited on its `is_empty` guard. It is fixed because it is
the shape gotcha #74 already forbids, found while eliminating candidates.

It was also the ONLY inline un-spawned `.await` in the 2932-line dispatch file
besides two `RwLock` reads, and every other site that takes `writer`
(`process_pool.rs:1857,4808,4991,5176`) scopes the guard and bounds the wait
*specifically so a stalled worker cannot block the manager*. This fan-out was
the exception.

**What a change must keep.**

- **Two separate bounds, two different responses.** A lock timeout proves
  another task is mid-message and nothing has been written — stand down quietly.
  A send timeout proves the socket will not take a few dozen bytes, and dropping
  that future can leave a **partial frame** that desynchronises every later
  message — so mark the worker `dead` (reaped by `reap_dead_workers`, which also
  returns its memory charge). Collapsing the two into one bound means either
  condemning a healthy busy worker or leaving a corrupted stream in service.
- **Concurrent fan-out.** Sequential, N stuck workers cost N timeouts and the
  dispatch loop pays every one.
- **A worker that is reading never reaches either bound** — the message is a few
  dozen bytes into a socket buffer.

**Tests.** `a_cancel_cannot_be_held_up_for_ever_by_a_busy_worker` and
`the_fan_out_is_bounded_once_not_once_per_worker`. Both verified by removing the
bound: they do not merely fail, they hang until the harness timeout.

**From the rules file (moved 2026-10-02):**

**`ModelProcessPool::notify_every_worker` is the one place a fire-and-forget
message goes to every live worker** — `cancel_request` and `release_request_kv`
both go through it. It matters because `cancel_request` is awaited INLINE from
the dispatch loop's `CancelInference` arm, and that loop is the network event
loop's only consumer: an unbounded wait there is not a slow cancel, it is a node
that stops receiving anything (gotcha #74).

Both waits are bounded **separately**, because the wrong response to either is
worse than the wait:

- **The writer LOCK timing out** says another task is mid-message. Nothing has
  been written, so stand down at `debug!` — that task owns the worker's fate.
- **The SEND timing out** says the socket will not take a few dozen bytes.
  Dropping that future can leave a PARTIAL FRAME, desynchronising every later
  message, so the worker is marked `dead` and reaped rather than left in a state
  no reader could parse.

Sends run concurrently, so the fan-out costs one timeout, not one per worker.

## A worker that dies is not a worker that is slow, and the graphics stack can go mid-run

**The rule**: `.claude/rules/arch-worker-memory.md` § "A subprocess you are
waiting for can die instead, and the graphics stack can go mid-run".

### What it replaced

`spawn_worker` waited on `listener.accept()` with a 30 s
`WORKER_CONNECT_TIMEOUT_SECS` and nothing else. A worker that died before
connecting was indistinguishable from one that was merely slow, so:

- every startup failure cost the **full timeout**, per model and per arriving
  request, on a node that could not serve at all;
- every startup failure arrived as the same `worker connect timeout`, which
  names the symptom and nothing an owner can act on;
- the actual cause was **discarded by being unreadable rather than by being
  absent**. The worker inherits the daemon's stderr, so on 2026-09-18 the
  reason was in `node.log` 14 lines above the timeout:

  ```
  Inconsistency detected by ld.so: dl-setup_hash.c: 36: _dl_setup_hash: Assertion `(bitmask_nwords & (bitmask_nwords - 1)) == 0' failed!
  ```

  Raw loader output: no timestamp, no level, no module, no request id — so it
  appears in no level filter and no structured view, and matches none of
  `libcuda`, `CUDA`, `shared libraries` or `ERROR`. The whole of gotcha #646 was
  diagnosed believing nothing had been logged.

### Why the probe re-runs the binary instead of reading the error

Classifying that loader text would be guesswork: it names no library and
carries no error code, and the next libc release may word it differently.
Re-running the binary is not guesswork. `executable_still_starts` runs
`--version` — the cheapest thing this binary does, and on a healthy node an
answer in milliseconds that never touches the GPU. An executable that has
stopped starting, on a build linked against `libcuda.so.1`, **is** the graphics
stack failing. The probe runs only on a path that has already failed.

### Why it is a latch, and why it must clear

The NVIDIA driver is a kernel module plus userspace libraries that must agree.
An update replaces the libraries but cannot replace a module that is loaded and
in use, so processes that already mapped the old libraries keep working while
every new process fails. (Under WSL the same shape arrives from the Windows
host driver behind `/usr/lib/wsl/lib`.) That asymmetry is why the daemon cannot
detect this by asking about itself — it is the process that still works — and
why the state is latched rather than re-probed: `exec` resolves the libraries,
so the node cannot recover without a restart.

It clears on the one observation that disproves it, a worker that starts.
**Marking a device unhealthy is the easy half; coming back is the half that
gets forgotten** — NVIDIA's own Kubernetes device plugin is repeatedly
bug-reported for exactly that (k8s-device-plugin #1014, gpu-operator #1065).

### What a change must keep

- **The happy path must not pay for it.** `accept` wins the race and the
  `wait` future is dropped; tokio fuses the child, and `wait`'s only side
  effect is closing a stdin this worker never opened.
- **The advertised capability must follow.** `health/monitor.rs` withdraws
  `gpu_info` from the broadcast capability while the latch is set — a node that
  keeps claiming a GPU keeps being sent segments it will fail, which harms
  peers, not just itself. It is rebuilt every broadcast, so withdrawal and
  return both take effect on the next cycle.
- **The copy must not promise the processor takes over.** It is false here:
  this binary links `libcuda.so.1`, so a CPU-only worker exits 127 exactly as a
  GPU one does (verified 2026-09-18 by running `model-worker --help` under a
  deliberately corrupt `libcuda.so.1`). Guarded by
  `the_unavailable_message_does_not_promise_the_processor_takes_over`.

**From the rules file (moved 2026-10-02):**

`spawn_worker` races `child.wait()` against `listener.accept()`. Watching the
socket alone made every startup failure cost the full 30 s
`WORKER_CONNECT_TIMEOUT_SECS` — per model, per arriving request — and arrive as
one contentless `worker connect timeout`, while the real cause sat in the log
as raw untimestamped `ld.so` output matching nothing anyone would grep for
(#646/#647). **Whenever code waits for a subprocess to do something, handle it
dying instead.**

**`daemon::gpu_support::gpu_runtime_has_failed` is the single answer to "has the
graphics stack stopped working since we started?"** — the half of the GPU
question that is NOT a property of the card, and the half `local_gpu_is_supported`
originally cached away on the reasoning that the answer "cannot change while the
process runs". A driver update changes it: the daemon keeps running on libraries
it already mapped while every worker it `exec`s dies, so only a failed worker
start reveals it. Set by `diagnose_failed_start` (which re-runs `--version`
rather than guessing from loader text), cleared by any worker that starts, read
by `cpu_reason` (`CpuReason::GpuUnavailable`) and by the health monitor, which
**withdraws the advertised GPU so peers stop routing work this node would fail**.

⚠ **Do not tell the owner the processor takes over.** This binary links
`libcuda.so.1`, so a bad library stops every new process in the loader and a
CPU-only worker exits 127 exactly as a GPU one does.

**Which is why it also withdraws INFERENCE, not just the card.**
`SharedState::inference_outage` is the single answer to "can this node run a
request right now", and it answers for this AND for a stalled message
dispatcher — two unrelated faults with one shape: a total inference outage that
reports itself as healthy. `NodeCapability::can_serve_inference` carries it, and
the scheduler's `gather_candidates` acts on it. **Shard serving stays up** — a
byte-range read needs no worker — and the field defaults to `true` on the wire,
because a peer that says nothing has not said no. Guard:
`both_inference_outages_withdraw_through_one_predicate`.
→ `docs/FUTURE_WORK.md` #90 (#89 is closed).

## On Windows a model worker ends with its daemon (2026-10-04, FUTURE_WORK #153)

`process_pool::end_with_this_daemon` puts every worker `spawn_worker` starts in one Windows job
object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`; the job handle is created NOT inheritable and
never closed, so when the daemon exits — cleanly, killed or crashed — Windows terminates the
workers. **A new place that starts a worker process calls it too.**

What it replaced: std's `Command` passes a Windows child every inheritable handle, and the
node's QUIC socket is one. A worker that outlived its daemon held UDP on the node's port, and
the next start failed. Reproduced on Windows before the fix (`C:\temp\swarm153\worker153load.ps1`,
GNU cross-build): daemon killed as its worker began loading Llama-3.2-3B → at +300 ms the
worker alive and UDP 8950 still listed under the DEAD daemon's pid → the restart died on
"Port 8950 is already in use". After: worker gone at +300 ms, the restart ready in 2 s.

What a change must keep: (1) the job handle stays non-inheritable — a worker holding it would
keep the job, and itself, alive; (2) a failed `AssignProcessToJobObject` (a host job that
forbids it) warns and the worker runs as before — never fail the spawn on it; (3) the daemon
itself is never put in the job, or the update hand-off's replacement would die with it.
Killing a worker mid-GENERATION never reproduced the bug (it reads end-of-file and exits in
~50 ms); the window is a phase that writes nothing to the pipe, such as a model load — test
there.

**On Linux and macOS the worker ends itself (2026-12-28).** Its reader task sees the socket close at once, but the main
loop looks at the socket again only between two pieces of work: v0.3.365 on a processor, node killed with SIGKILL while
its worker read an 8,000-token prompt, left the worker alive 40 s later (3,645 MB, several cores), beside whatever the
restarted node loads; killed in the middle of a reply it was gone after 3.6 s. `model_worker::end_without_a_node` gives
it `GRACE_WITHOUT_A_NODE` (5 s) to end by itself, then `_exit`s — `_exit`, because exit handlers would take the graphics
driver apart under the thread still using it. Not `PR_SET_PDEATHSIG`: it fires when the parent's THREAD ends, and tokio
ends idle threads.

## A reply between two forwards is in use, and a lost conversation is refused

**The rule**: `.claude/rules/arch-worker-memory.md` § "A reply between two
forwards is not idle".

### What it replaced

Five places in `ModelProcessPool` decided "is this worker in use?" as
`!worker.responses.is_empty()`: promotion to the card
(`worker_should_return_to_gpu`), the graphics-memory reclaim and its dry run,
the RAM reclaim, and `models_with_inflight_requests`, which auto-manage reads.
A split reply reaches its worker as **one forward per token**, so for most of
its life nothing is in flight — and `last_used` is stamped at the START of a
forward, so a slow processor forward already reads as idle past the 5 s floor
the moment it returns.

Promotion made it fatal. Its doc listed "the reason must actually be gone" as a
guard, but the body only asked whether `gpu_estimate_mb` fit — and the
estimate was for the slice the worker had been spawned with. Two layers of
GLM-4-9B (631 MB) always fit, so a model still pinned after a graphics
out-of-memory was retired; the respawn read the pin first and went straight
back to the processor; the next forward retired it again.

Measured 2026-09-23 at the v0.3.201 gate, on the released v0.3.200: a node
short of graphics memory planned the default start-and-finish split — its own
CPU for layers 0-2 and 14-40, a peer for 2-14. **14 retirements and 28 model
loads in one 96-token reply**, the log saying "Graphics memory has freed up —
retiring this model's processor worker" before each. Every reload began with an
empty cache and the worker computed the next token anyway: `使用命令命令命令…`.
Qwen2.5-Coder-7B and Mistral-7B produced the same kind of nonsense.

### How the cause was established

Five hypotheses died on a two-node rig with room for every worker: the n-gram
path (off → same garbage), activation compression, CPU↔GPU mixing, the
three-segment shape, and model size — a Mistral-7B boomerang answered
correctly. What the failing runs had and the rig did not was **memory
pressure on the coordinator**. Then removal: `SWARMLLM_VRAM_SWAP_MIN_IDLE_SECS=100000`
on the same node, same split, same peer → **0 retirements, 3 loads, "The
capital of France is Paris."**; the default restored → the garbage back.

### The fix, and why it has three parts

- **`WorkerHandle::in_use`** — a response in flight OR a conversation held
  between forwards (`kv_holders`, stamped by every forward, removed by
  `release_request_kv` / `cancel_request`). All five sites ask it; guarded by
  `whether_a_worker_is_in_use_is_decided_in_one_place`.
- **`PromotionInputs::reason_still_holds`**, fed by `cpu_reason` — the
  predicate the respawn itself reads first, so promotion and respawn cannot
  disagree about where the model will land.
- **`model_worker::forward_lacks_its_conversation`** — a forward past the
  prompt pass whose request holds nothing on this worker is refused as
  `ServiceUnavailable`. The first two stop THIS cause; this one turns every
  other way of losing a worker mid-reply (a crash, an explicit unload, a peer
  that restarted) into a visible failure instead of a wrong answer. vLLM's rule
  for a preempted sequence is the same: swap its cache back or recompute it,
  never decode without it.

### Why a conversation stops counting after two minutes

`CONVERSATION_GAP_SECS` (120 s since the last forward, or the cache TTL if
shorter). A node serving a slice for a REMOTE coordinator is never told that
reply finished — only the coordinator calls `release_request_kv` — so without
a bound, a model that answered a peer once would stay "in use" for the whole
ten-minute cache TTL, and a small machine would refuse its owner's own request
for memory. An active reply touches its worker every few seconds (3-10 s per
token on the slowest chains measured here), and its coordinator abandons a
decode step long before two minutes. A reply that is silent longer and then
resumes on a retired worker meets the refusal above — visibly.

### What a change must keep

- **Never read `responses` alone to mean "in use".** A sixth site would have
  the same hole; the guard fails the build.
- **Stamp on every forward path.** `forward_direct` and `forward_batch` both
  call `note_conversation`; `generate` does not need to (its worker clears the
  cache when the call returns).
- **The refusal must stay `ServiceUnavailable`** across the IPC and network
  hops (`the_refusal_keeps_its_type_across_the_process_boundary`) — that is what
  lets the router re-plan a request that has not streamed yet.
- **A fused decode batch declines when any member lacks its conversation**, so
  the per-request path refuses that one and runs the rest.

### Residual, deliberately left

Promotion prices the slice a worker was SPAWNED with, while admission prices
the slice being requested now, so between requests a promotion can still cost
one pointless reload (never a wrong answer). And a serving node could be told
when a remote reply ends — a completion notice would release its cache and its
protection at once instead of after the gap. `docs/FUTURE_WORK.md` #93.

**From the rules file (moved 2026-10-02):**

**`WorkerHandle::in_use` is the single answer to "is this worker in use?"** —
a response in flight OR a conversation it holds between forwards
(`kv_holders`, stamped by every forward, released by `release_request_kv` /
`cancel_request`, aged out `CONVERSATION_GAP_SECS` after the last forward).
Promotion, both reclaims and `models_with_inflight_requests` ask it. Reading
`responses` alone saw a split reply as idle between tokens, and promotion
retired its worker 14 times in one reply — each respawn decoding from an empty
cache (#93, gotcha #690). Guard:
`whether_a_worker_is_in_use_is_decided_in_one_place`.

**Promotion waits for the reason to be GONE** — `reason_still_holds` reads
`cpu_reason`, the predicate the respawn reads first. **And a forward past the
prompt pass whose conversation is gone is refused**
(`model_worker::forward_lacks_its_conversation`, `ServiceUnavailable`), never
decoded from nothing — whatever lost the worker.

### A released request's straggler holds nothing (2026-11-26, #503)

A flow sends its forwards ahead of the reply. On the real link to Australia (v0.3.313, `real_link_n312r`),
the coordinator finished a 14B flow at 13:52:32.813Z and told Australia it was over at .816; Australia went on
answering four more forwards of it (results at .845-.910 reached "No pending channel"), and each forward the
daemon handed its worker stamped `kv_holders` again AFTER the release had cleared it. For the next 120 s
`in_use_beside` read true: a "start and finish" split asked 44 s and 63 s later was refused "beside the copy this
node is running for a conversation now", then loaded `[12,38)` BESIDE `[16,48)` (12 of the 58 layers off the card)
and timed out; asked ~130 s after the flow instead (`run_n313g.sh`), Australia stepped aside and held `[12,38)`
alone on its card (prose 10.4, code 32.1 tok/s against 8.8 / 25.7 for the same shape from nothing).

The fix remembers a released id for `CONVERSATION_GAP_SECS` (`WorkerHandle::released`) and makes every stamp say
what it is (`HoldStamp`): a forward that opens a pass from the first position holds the worker whatever was
released (a re-plan and a continued reply keep their id, #448, and send their pass from 0 — `starts_a_pass`); a
later step of a released request is a straggler and holds nothing. What a change must keep: a released request's
straggler never makes `in_use` true, and a pass from 0 after a release always does
(`a_released_requests_straggling_forward_does_not_hold_the_worker`, red with the check off). The residual risk
is a request cancelled on a computer mid-request (a failover's `cancel_segment_on`) and sent back to the same
computer within two minutes RESUMING past a kept opening: its steps would not hold the worker. A written-off
computer is barred from that request's retry, so no path is known to do it.

The remembered ids are pruned at BOTH ends — at every stamp and at every release — because every worker
hears every release (`forget_conversation_everywhere`): pruned only at a stamp, a worker that got no forward kept
each id for ever (found by the v0.3.314 pre-release review; the test plants an expired id and fails without it).

Prior art: HTTP/2 ignores the frames still in flight on a stream it has reset, and they never reopen it (RFC 9113
§ 5.1); vLLM V1's `OutputProcessor.process_outputs` skips output for a request it has already aborted; this
repo's worker remembers a cancel that overtakes its own request for `CANCEL_RETENTION_SECS`. And the refusal now
says what holds the copy ("its last forward came N s ago" / "a reply is under way"): Australia's own log is out
of reach, and its words are all the asking computer sees.

From the rules file (moved 2026-11-29):

- **A released request's straggler holds nothing** (#503): `WorkerHandle::note_conversation`'s `HoldStamp` is REQUIRED; once `forget_conversation` ran (a release or cancel), only `OpensAPass` — a pass from the first position (`starts_a_pass`: a re-plan or a continued reply keeping its id) — holds the worker again; a later step of it (`WithinAPass`) stamps nothing for `CONVERSATION_GAP_SECS`. A new forward path states its stamp.

- **A prompt pass awaiting its first step keeps its model from the IDLE unload only** (#448 (b): `ModelProcessPool::models_awaiting_a_first_step`, read by `try_idle_vram_unload`, up to `kv_cache::PROMPT_PASS_HOLD`) — never `in_use`.


## The contribution level caps the swarm's work, not the owner's prompt (2026-09-26)

The Settings page defines the contribution level as "how much of your computer
SwarmLLM may use to answer requests from the swarm". Since #237 (2026-08-05) it
sized the worker's whole rayon pool — `RAYON_NUM_THREADS = round(physical ×
{0.5, 0.75, 1.0})` — so the owner's OWN prompts were read on half the physical
cores at the default level: 4 threads on an 8-core machine where llama-server
uses 8. That was most of a field report's "3x slower than llama.cpp"
(FUTURE_WORK #119, measured: at matched threads the gap is 1.17x).

**What changed.** `process_pool::Requester` (`Owner` / `Swarm`) is a required
argument of `ModelProcessPool::generate`; the four callers are the API fast
path (twice, streaming and not), the router's local plan (the router only ever
receives this node's API requests — `api/mod.rs` and `api/openai/streaming.rs`
are its only submitters) and the peer-serving `dispatch/remote_generate.rs`.
`IpcGenerate::for_the_owner` carries it; the worker marks the request ONCE at
its `DaemonMsg::Generate` entry, before either admission path, on the KV store
(`mark_owner_request`) — released by `forget_request_bookkeeping` with the
reservation and the admission claim, and swept by TTL like them. The two pool
choke points (`forward_inner_impl`, `forward_batch`) ask `serves_the_owner`;
one owner item makes a batch the owner's. The width comes from the daemon as
`SWARMLLM_OWNER_PREFILL_THREADS` (an operator's own export wins, as for
`RAYON_NUM_THREADS`).

**What did not change, and why.** Decode keeps its calibrated width: it is
bandwidth-bound and #237's sweep put its optimum at or below the cap (16 threads
37% slower than 6). The swarm's prompts keep the cap — the case #237 was about
(529-534% of 600% on a 6-core Minimal node). An explicit `max_cpu_threads` binds
the owner too: a number the operator chose is not overridden. Physical, not
logical cores: the plateau argument, and llama.cpp's default.

**Measured** (Ryzen 7 5800H, llama-3.2-3b Q4_K_M, node at Minimal, one binary,
control `SWARMLLM_OWNER_PREFILL_THREADS=0`): 2,427 tokens 35.5 → 49.5 tok/s
(+39%); 6,911 tokens 28.8 → 32.4 (+12%). The long prompt barely scales where
llama.cpp gains 49% for the same 4→8 — attention there is the next lever.
**The owner's check of a few positions too** (2026-10-28,
`cpu_pools::check_pool`): a speculative check streams the weights
once and pays compute per extra position, which scales with cores — llama.cpp
gives every forward of more than one token `n_threads_batch`. On a 14B split it
cost 9-19 ms a position on every core against 34-54 at the 4 decode threads, and
decode rose 1.09-1.21x (`docs/invariants/inference.md` § the card guesses). A
one-token step keeps the calibrated width. A/B `SWARMLLM_CHECK_POOL=narrow`.
Tests: `only_the_owners_prompts_and_checks_run_on_the_owners_width` (asserts the
pool the work RAN on; fails with the branch disabled),
`an_owner_request_is_marked_per_request_and_released_with_it`,
`the_owners_prompt_is_read_on_every_core_unless_the_operator_said_otherwise`.

**The owner's decode step of experts in RAM, and every width confirmed side by side** (2026-11-04,
`cpu_pools`, FUTURE_WORK #399 and #396; since 2027-01-01 also a step whose processor layers are mostly in a format of three bits or
less, bound by arithmetic too: `docs/invariants/inference.md` § "The formats of three bits and less"). A one-token step whose processor work is ONLY routed
experts of card-held layers (`SplitModel::processor_works_only_on_experts`: the card is the main
device, no layer runs on the processor, one or more keep their experts there) is not dense decode's
bandwidth-bound shape, and llama.cpp gives every decode step `common_cpu_get_num_math()` threads,
`--n-cpu-moe` included. For the OWNER's request such a step calibrates among widths up to
`owner_decode_threads` (the owner's prompt width on physical cores, never below the contribution's)
in a calibration of its own, whose DEFAULT is the contribution's width (`Calibration::base`). Every
calibration now ends the same way: a width other than the default is taken only after a paired
re-check against it — default, pick, pick, default, `CONFIRM_SAMPLES` = 5 each — 15% faster to go
narrower (5% since #599, below), `WIDEN_MARGIN_PCT` = 5% to go wider. The search alone could not be trusted with either:
the widest always takes a worker's first decode step, which on a step alternating card and
processor reads slow (58-128 ms against a steady 36-57), so one sample moved the choice. On the
gate's MoE arm 16 workers had picked 4 threads 8 times, 3 threads 7 and 2 once, while 4 pinned
decoded ~12% faster than 3.

Measured on this 8-core laptop at the default contribution (offered 4), one CUDA build, ABBA, live
node stopped, 0 driver events, 4 replies of 256 tokens an arm (`~/swarmllm-gate/deep/cg/ab399v.sh`,
then `ab399w.sh` for the final rule); the old arm is `SWARMLLM_OWNER_DECODE=contribution
SWARMLLM_DECODE_CONFIRM=0`:

| model (placement) | before | widest as the owner's default | contribution's width as default |
|---|---|---|---|
| gpt-oss-20b MXFP4 (24 layers on the card, experts of 16 in RAM) | 4 threads 14.4 tok/s median (12 replies); a worker that drew 3: 11.0 | 8 threads, 16.2 (14.1-20.2) | 8 threads: re-checked 44/55 and 45/50 ms (4 vs 8), 19.4 median of 8 |
| Qwen3-30B-A3B Q2_K (every layer on the card, experts of 26-29 in RAM) | 4 threads 21.2 decode median | 8 threads: re-checked 8 = 4 (38/38, 36/36 ms), the tie kept 8 — 19.8 | 4 threads (re-checked 36/37 against 6, or chosen outright), 21.4 |
| Qwen2.5-14B Q4_K_M (dense, part on the processor; control) | — | 4 threads, `for_the_owner=false`, early settle | unchanged |

gpt-oss's rate is the reply's whole rate (its tokens arrive as reasoning, which `stream_bench` does
not time as decode). **Why the default is the contribution's width, not the widest:** the first rule
let the widest stand on a tie, and Qwen3-30B's tie was not a steady-state tie — 8 decoded ~7%
slower than 4, over 8 replies each. Why a paired re-check reads equal widths that decode apart is
NOT established (the re-check samples 5 steps early in a reply; a reply runs 256). So a wider width
has to WIN, by a margin above the re-check's own spread (0-4% across six near-equal pairs). Tests:
`a_tie_keeps_the_contributions_width` (asserts the widest-default rule keeps 8 on the same timings,
so it is red without `base`), `a_wider_width_that_wins_side_by_side_is_taken` (red at a 15% widen
margin), `a_narrower_width_than_the_contributions_needs_a_side_by_side_win`,
`a_narrower_pick_is_taken_only_when_it_wins_side_by_side` (#396, red with the re-check off).

**The search only nominates a narrower width; the side-by-side re-check decides it at 5%** (2026-12-14,
`cpu_pools::SCREEN_MARGIN_PCT`, `NARROW_MARGIN_PCT`, FUTURE_WORK #599). A node offered every core kept them all: in 51
runs at 8 offered (`~/swarmllm-gate/night1213/pfnode/out*/`) the search read the best narrower width 0-16% ahead of 8
where it is 4.6-8.3% faster end to end, so its 15% passed only the luckiest reading, and the re-check never ran.
Where the re-check runs (the default) the search now nominates any narrower width whose median is 5% ahead, with no
worst-timing condition, and the re-check takes it at 5% side by side — about twice its own 0-4% spread, so a wrong
pick costs at most ~1%; the early settle asks the same 5%. With the re-check off the search keeps 15% and its
worst-timing condition. A/B: `SWARMLLM_DECODE_SCREEN=strict` (the 15% screen and re-check). Prior art: no engine tunes
decode threads at run time (llama.cpp, ONNX Runtime, Firefox fix physical or performance cores); racing (irace/F-race)
and benchmark comparison (Criterion, zenbench) let a cheap screen nominate and a paired, interleaved comparison decide
with a floor sized to its own spread.

Measured 2026-12-14, one CUDA build, live node stopped, 0 driver events, `test-split --gpu-layers 0`, 300 tokens,
`RAYON_NUM_THREADS=8`, loose/strict/strict/loose ×2 (`~/swarmllm-gate/n1214/screen/` rig): Qwen2.5-1.5B Q5_K_M
— loose took 4 in all four runs (re-checked e.g. "8:32ms against 4:28ms"), 29.0-30.5 ms a step against strict's
31.7-35.2 (1.09-1.14×), the 4-offered run 29.2; Llama-3.2-3B Q4_K_M — loose took 4 in the second repetition (54 → 47,
53 → 50 side by side), 49.4/51.3 against strict's 52.9/61.8, the 4-offered run 50.1, and in the first nominated nothing
(the search read 4 under 5% ahead) and kept 8 like strict; Qwen2.5-Coder-7B Q4_K_M — nominated nothing in all four
(8 as fast as 4 in this sitting: 4 offered 111.2, 8 offered 110.7-121.2), the same width as strict. No run that moved
decoded slower than its strict neighbours. The width at 4 also turns on the weight prefetch (`weight_prefetch_for`:
threads ≤ half the physical cores), so the two gains compound. Tests: `a_modest_win_is_nominated_by_the_search_and_taken_side_by_side`
and `a_search_reading_noise_is_not_taken_once_timed_side_by_side` (both red with the screen off), the owner's
`a_narrower_width_than_the_contributions_needs_a_side_by_side_win` (a 9% SEARCH reading that the side-by-side reads as
equal keeps 4).

**A wider pick is proved in blocks before it is kept** (2026-11-14, `cpu_pools::PROVE_BLOCK_STEPS`,
FUTURE_WORK #453). The step-by-step re-check did not hold over a reply on the release checks' MoE
arm: v0.3.288 re-checked "4:63ms against 8:46ms", took 8, and decoded the whole reply at 63 ms a
token where workers keeping 4 decoded at 45-48; three of five wider picks across v0.3.284/.288
decoded slower than the default they left. All five came in the gate's MIDDLE slots, where this
laptop's processor runs ~95 °C (gotcha #1086); the cause is not established — the proof does not
need it. Once the re-check takes a WIDER width, decode runs PROVE_BLOCKS (4) blocks of 8 plain steps
— pick, default, default, pick — the first 2 of each block not counted (a pool woken from sleep), and
keeps the pick only where its median over its 12 steady steps is below the default's; a tie or
worse goes back to the default. No margin there: the re-check already asked `WIDEN_MARGIN_PCT`, and
asking it again sent gpt-oss-20b back to 4 on a block reading of "4:44ms against 8:41ms". Until it
ends the width is not settled (`decode_width_settled`), so a speculating loop steps plainly for those
≤ 32 steps, once per worker and depth. Prior art: FFTW's measured planner and TVM's tuner time each
candidate in one short burst and guard only timer noise; llama.cpp does not tune (physical cores);
Emurian et al. ("Pitfalls of Accurately Benchmarking Thermally Adaptive Chips") put 8%+ between a
short run and steady state. No tuner found re-validates a pick under sustained load.

Measured 2026-11-14, one CUDA build, live node stopped, 0 driver events, ABBA, 4 replies of 256
tokens an arm, off arm `SWARMLLM_DECODE_PROVE=0` (`~/swarmllm-gate/deep/cg/ab453{,g}.sh`):
Qwen3-30B-A3B Q2_K (experts of 26 card-held layers in RAM), 12 arms — the re-check took a wider
width in NONE of them (each rig arm starts after a cool-down), so the proof never ran; every arm
decoded at 4 threads, 19.7-27.9 tok/s a reply, the noise this placement has at one width.
gpt-oss-20b MXFP4, 8 arms: the proof RAN in all 4 on-arms — kept 8 on "4:55ms against 8:44ms" and
"4:58ms against 8:41ms", went back to 4 on "4:46ms against 8:47ms" (a tie) and on 44/41 (under the
5% margin since dropped); the off arms kept the re-check's 8, 8, 8 and 4. Replies: 17.2 tok/s median
on, 17.7 off (16 each; 8-thread arms 17.4-19.1, 4-thread arms 16.5-16.8 by median). The case the
proof is for — a wider pick that reverses under heat — awaits a gate whose MoE arm widens; the
`proved=` field of the "Decode thread width calibrated" line says what it read. Tests:
`a_wider_pick_that_is_slower_in_blocks_goes_back_to_the_default` (v0.3.288's timings; the off arm
keeps 8), `a_wider_pick_that_holds_in_blocks_is_kept` (red with the margin asked again),
`a_proofs_blocks_alternate_pick_default_default_pick`.

**The swarm's checks at the contribution width** (2026-10-30, `cpu_pools::swarm_check_threads`,
FUTURE_WORK #379). The change above widened only the OWNER's checks; a machine checking another's
guesses — every processor peer of a split, and the owner's own where the owner's pool is no wider
(a node at Maximum) — still ran a forward of 2-32 positions at the width decode CALIBRATES on one
position, which sits at or below the contribution level's (4 of this Ryzen 7 5800H's 8). The rule
above already said "the swarm's work keeps the contribution width"; the code gave it less. The
70B split's far end (an i7-12700 + RTX 3060 reading 41 of its 64 layers on its processor) paid
~42 ms a position that way — the stream's own reading of its pace, 700 → 784 ms from 3 guesses a
chunk to 5 (`dsd_controller::FarPace`). Now such a forward runs at `decode_threads(contribution,
physical)` — the cap decode's own width sits under, never past what the owner offered, never on an
SMT sibling (the microbench under `DECODE_SHAPED_MAX_TOKENS` is why) — the width the swarm's
prompts of more than 32 positions already ran at.
**Measured** (`~/swarmllm-70b/checkpool.sh`, one release card build, live node stopped, Qwen2.5-
Coder-7B Q4_K_M processor-only through `test-split --prompt-chunk N` — its cache is not the
owner's, so this IS the swarm's path — at `RAYON_NUM_THREADS=8`, decode pinned at 4, arms ABBA
twice, 130-token prompt): 4 positions a forward 19.8-21.2 → 29.4-31.7 tokens a second (a forward
~191 → ~128 ms), 8 positions 21.3-21.9 → 34.4-36.0 (~353 → ~218 ms); the one-token steps of both
arms level (105-128 ms). Not measured on a peer's real split: the release reaches AU's node by
auto-update, and its own decode width is not visible from here — where its calibration settled AT
the cap, nothing changes there. A/B `SWARMLLM_CHECK_POOL=owner-only` (v0.3.262), `=narrow`
(before 10-28). Test: `the_swarms_check_runs_at_the_contribution_width_not_the_decode_width`
(a depth's calibration settled at one thread; asserts the pool the check RAN on; fails with
`owner-only`).

**The forward path too (pre-release review, 2026-09-26).** The change above
marked only `Generate`, so when the router SPLIT the owner's request, this
node's own segment — `PipelineExecutor::process_local_segment`, a `Forward` —
read its prompt at the contribution width: the "one invariant, N paths" shape,
found by a reviewer before it shipped. `ModelProcessPool::forward_for_request`
now takes the `Requester` as a REQUIRED argument, as `generate` does;
`IpcForward::for_the_owner` carries it and `handle_forward` marks the request —
**after** the prompt pass's `clear_request`, which releases the owner mark with
the rest of the request's bookkeeping. The first version of this fix marked at
the top of the handler, so the clear wiped it on every prompt pass; the unit
tests and the review passed it, and a split request run on the rig showed the
owner's pool was never built. Verified on `split_rig.sh split` (llama-3.2-3b,
both nodes on the processor, A holding parts 0-1): the coordinator's worker
logs `This computer's own prompts are read on every core … owner_prefill_threads=8
swarm_threads=4` for its own segment, and the node serving the peer's segment
logs nothing — before the move, neither did.
The plain `forward` (a peer's segment, a tensor-parallel phase) is the swarm's,
the batch-scheduled decode steps carry `false` (decode keeps the contribution
width whoever asked, and the prompt pass's mark persists), and the flag is set
only by the daemon — `LayerForward`, the network form, has no such field, so a
peer cannot claim the owner's width. Guard:
`the_owners_own_segment_is_forwarded_as_the_owners` (planted forms in
`the_owner_segment_guard_catches_a_forward_that_says_nothing`); round trip:
`a_forward_says_whether_it_is_the_owners`.


### A late step of a request that ended here is answered, never waited on (2026-12-22, #694)

The other half of #503, which its own entry had named as a possibility ("a response slot left in `responses` would
also read as use"). A cancel or a keep marks the request's id in the worker, and the worker skips the next message
naming it WITHOUT A WORD (`model_worker::handle_daemon_msg`), so that a cancel overtaking its own request stops it.
That is right where the asker has gone: its `ResponseGuard` closed the slot. A step that reaches this computer AFTER
the end has an asker of its own, the task spawned for it, and `ModelProcessPool::forward` for another computer's
segment has no timeout. So the slot stayed open until the coordinator disconnected. While it was open:

- `in_use` was true: the worker was never unloaded for idleness, never reclaimed, never replaced;
- the next split of another shape was refused beside it. A whole model asked of that computer was sized on the room
  BESIDE the copy it replaces, because a worker in use is grown in place (#461);
- the sender's place among the forwards run at once (`max_forwards_per_peer`, 4 at the least) stayed taken.

A flow sends ahead of the reply, so on a far link such a step is ordinary. Over QUIC the end travels on a stream of
its own and can overtake steps already sent.

Seen on the real link with Australia on v0.3.357 (`~/swarmllm-gate/n1223/au_gap.py`, the 14B, a fresh node here).
After ONE flowing reply the whole model asked 2 s and 13 s later went 43 of 48 layers on its card, as from nothing.
After TWO, `[20,48)` asked 13 s and 25 s after the last reply was refused ("... beside the copy this node is running
for a conversation now ... (a reply is under way)"), the request failed, and the whole model 37 s after went 15 of 48.
The same evening's free-planner runs had it at 20 of 48, twice: a 14B split at 20-42 tok/s left for a whole copy at
9-15. "A reply is under way" is `last_heard_beside` finding no conversation, so only a slot could be holding it.

**Reproduced on one machine** with a simulated far link: two nodes on this laptop's card, `split_rig.sh`'s `RIG_NETNS=1
RIG_RTT_MS=130 RIG_TRANSPORT=quic` and 15 ms of jitter (`~/swarmllm-gate/n1223/farlink.sh`), five flowing replies of
Qwen2.5-Coder-7B and then the whole model. Over TCP no step arrived late in three replies. Over QUIC three replies of
five left one, 3, 20 and 27 ms after the end, each followed by "skipping already-cancelled request", and the whole
model asked 6 s after the last was refused: the worker could not be replaced, and the request came back 503. With the
fix, the same run again had three late steps in five replies, each answered, none skipped, and the whole model was placed
afresh and answered in 7.0 s. The repo's rig does it with `OVERLAP_STEPS` (`docs/DIAGNOSTICS.md`).

The fix is in the daemon, at the point every such step passes: `EndedHow` says how the request ended (REQUIRED by
`forget_conversation`), and a step within a pass of one that is `Over` returns `request_abandoned` before a slot is
opened. `Released` alone still sends it: that worker holds no mark and answers. A pass from the first position is a new
pass (#448) and is sent, with `DaemonMsg::RequestGoesOn` just ahead of it: a failover ends a request on the computer it
gives up, a later plan of the same request may choose that computer again, and the mark would have skipped it. The answer goes out without a warning (`layer_forward`, `send_refusal`). What a change must keep:
no path waits on a worker for a message the worker skips. Test
`a_late_step_of_an_ended_request_is_answered_and_leaves_the_worker_free` (its worker never answers, as the skip does;
red with `SWARMLLM_LATE_FORWARDS=wait`, the A/B). Prior art: RFC 9113 § 5.1, as #503: frames still in flight on a
reset stream are ignored, and a closed stream takes no place among the concurrent ones.

Left (#461): a worker that IS in use still takes a wider range sized beside the copy it drops, and goes on being
charged for that copy.

### The card too: the owner's request takes it from a model only the swarm used lately (2026-11-20, FUTURE_WORK #483 (a))

**What it replaced.** Both card reclaims (`free_vram_for_admission`,
`free_vram_for_split`) and every planner reading of them (`fits_in_budget` →
`reclaimable_vram_mb`, `idle_vram_reclaimable_mb`, `split_budget_for_planning`,
`card_share_for_planning`, `held_layer_ranges_for_planning`, `serves_on_cpu`)
took a worker only when it was not `in_use` AND had been idle
`vram_make_room_min_idle_secs()` (5 s) — idle by ANY use. A model serving a
peer's replies one after another is never idle 5 s, so the owner's own request
for another model planned and loaded it partly on the processor, every time.
A tester's nightly on 0.3.300 (2026-11-20): the owner's 14B alone ran 5.1 tok/s
(usually ~20), 4 of 4, beside a Gemma 4 12B on the card. That cause is INFERRED
— the tester's log was not read — but the code path is exact: `Requester` set the
RAM cap (above) and never reached the card.

**Prior art.** Ollama's scheduler (`server/sched.go`, `findRunnerToUnload`)
never evicts a runner with a reference held (a request in flight) and takes the
idle one first. It has no owner, so whoever asks waits behind whoever is busy.
BOINC suspends GPU work while the computer's user is active: the volunteer's own
use comes first, whatever the project was doing. vLLM's priority scheduling
preempts the lower-priority sequence and recomputes it later, because it has
nowhere else to run it. A swarm has somewhere else to run it, so the swarm
tenant's next request is re-planned elsewhere and nothing is preempted.

**The rule.** Idle time is read as the ASKER sees it —
**`WorkerHandle::idle_secs_for(asking)`**:
- the swarm's request sees every use (`idle_secs`, as before);
- the owner's sees only the owner's own (`owner_last_used`, stamped at the same
  two moments as `last_used` — `register_response` and `ResponseGuard`'s drop —
  for `Requester::Owner` only; `NEVER_USED` reads as the worker's residency).

`asking` is a REQUIRED argument from `vram_reclaim_candidates` through both
reclaims and every planner reader listed above, so the plan and the spawn take
the same card. `register_response`'s requester is REQUIRED as well, so no reply
stamps use without saying whose it was. The batched decode path carries it per
step (`BatchSchedulerMsg::Forward::requester`; `forward_batch(.., users)`).
`in_use` still protects a worker MID-REPLY from both (#93). The owner's own use
protects a model from the owner for the same 5 s, so two of the owner's models
alternating do not evict each other.

**What it costs the swarm.** A peer's next request for the model that gave way
is re-planned around this node (`get_or_spawn` as the swarm's tenant reads the
owner's model as recently used), or loads on whatever is left. Nothing a peer
sends can claim the owner's view: `Requester` is set by the daemon
(`pipeline::worker_requester`, `requester_for_override`), never off the wire. A
peer sees this node refuse more often while its owner is using it. That reveals
about as much as reply timing already does.

**Callers that keep the swarm's view, and why:**
- `replacement_keeps_the_card` and `peer_load_refusal`: a peer's up-front
  question.
- the near chain's `loaded_outside_near_segment`: it serves the swarm.
- the batched load in `forward_batch`: its prompt passes already loaded it.

The dashboard's "fits on the card" reads the owner's view.

**Its promotion half (F2, the same day).** A worker placed short of the card
on one ask stayed there for the owner's next asks if they came less than 5 s
apart — an agent's loop, a nightly's four. `promotion_is_worth_weighing`
required the worker's own idle ≥ `vram_make_room_min_idle_secs()`. The floor
stood in for a race: a request handed the worker just before the retirement,
registering its reply just after the drain looked, dies with the worker. That
race is closed at the funnel, so the floor then applied to the swarm's requests
only (`PromotionInputs::idle_floor_secs`; a peer's request is not charged a cold
load under continuous load) — until #552 took it from those too (below). How the
race is closed:
- every hand-out is stamped under the `workers` map's read guard
  (`WorkerHandle::handed_out_ms`: `live_worker`, `get_existing`,
  `get_or_spawn_once`'s two reads);
- the retirement removes the handle under the write guard, so it sees every
  stamp before it;
- `unload_model` sleeps `HAND_OUT_GRACE` (250 ms) past the last stamp before its
  drain. Every caller registers its reply with no await after the hand-out
  (`forward_direct`, `generate_attempt`, `draft`, `forward_batch`), so by then
  the reply is in `responses` and the drain waits for it.

HikariCP's `ConcurrentBag` is the prior art: a borrow and an idle eviction
contend on one compare-and-set, so the evictor never closes what a borrower
just took. Here the map's lock is that point, and the grace covers the
registration that follows.

The owner's card reading (one `nvidia-smi`) is held off for 5 s after a refusal
(`WorkerHandle::promotion_refused_ms`), so a back-to-back loop on a card that
stays full reads it at most that often.

Tests:
- `the_owners_back_to_back_asks_move_a_split_model_to_the_card` (fails with the
  owner's floor restored);
- `a_retirement_waits_for_the_request_it_last_handed_the_worker_to` (fails with
  the grace at 0: the drain shut the worker under a reply registered 50 ms after
  the hand-out).

**Still open:** a tenant that is busy mid-reply when the owner asks. The
owner's request is placed as before and promoted at a later ask once the tenant
is between replies. Draining the tenant (Ollama) and preempting it (vLLM) were
not taken.

**And a peer's request (2026-12-05, #552).** The floor kept for the swarm's
requests did to a peer what F2 fixed for the owner. Measured on the live swarm
(`~/swarmllm-gate/tiers1205/`, the #427 tier run, v0.3.331 on both ends): this
computer asked the Australian 3060 `aa3d1e66` for Qwen2.5-14B four times (whole
there, 46 of 48 layers on its card, 26-31 tokens a second), then for Qwen3-14B
two seconds after the last. Qwen3-14B loaded beside the idle 14B with none of
its 40 layers on the card (`on_processor_because: not_enough_vram`, its own
capability) and wrote 6.1-6.8 tokens a second for all four asks: each came
within a second of the last reply, so the worker never sat idle the 5 s the
swarm's promotion waited for, while the 14B beside it was reclaimable from its
fifth idle second on. **The floor alone held it** (`~/swarmllm-gate/promo552/au/`, 17:49-17:51Z, the same two
models, Australia still on the old rule): Qwen2.5-14B asked twice (27.1 tok/s on its card), Qwen3-14B 2 s after —
loaded with 0 of 40 layers on the card — then twice more back to back: 5.95, 6.45, 6.45 tokens a second. After an
8 s gap the next ask reloaded it onto the card (first token 8.0 s) and wrote 28.2; the one after, 30.0 (first token
0.3 s). **And the fix, on this machine's card** (`examples/peer_promotion_rig.sh`, the same binary both arms):
Qwen2.5-Coder-7B asked once, then Llama 3.1 8B four times back to back under a 6,000 MB card budget — the old rule
(`SWARMLLM_PROMOTION_FLOOR=swarm`) left the 8B on the processor at 7.4-7.5 tokens a second for every ask, no move;
the fix moved it ONCE, at the second ask (17.3 over the ask, the card load included), and it wrote 54.6 and 46.7.
"A peer's request is not charged a cold load under
continuous load" priced one load against nothing: the load is paid once, the
processor's quarter speed on every reply after. Now the floor is gone for both
requesters (`promotion_idle_floor_secs`); the refusal hold reads the card at
most once per 5 s for a peer's requests too, and the in-use guard is unchanged
— a reply in flight, or a split's cache held between forwards, is never moved.
The reclaim of ANOTHER model's worker keeps its floor (`vram_reclaim_eligible`):
that floor protects someone else's model from thrash; this one protected only
the slow placement. A/B `SWARMLLM_PROMOTION_FLOOR=swarm`. A promotion's reload
fits every wait the asker holds: a hand-off's first token waits at least 120 s
(`FIRST_TOKEN_TIMEOUT`), a split's forward at least 30 s
(`SEGMENT_TIMEOUT_MIN_SECS`) — the same budgets a promotion already met when a
peer's gap happened to pass 5 s. Prior art: Ollama expires a runner that must be
reloaded as soon as its in-flight count reaches zero, no idle timer
(`server/sched.go`, `processPending` → `sessionDuration = 0`,
`processCompleted` → `expiredCh` at `refCount <= 0`). Test:
`a_peers_back_to_back_asks_move_a_model_placed_short_of_the_card`.

**And this node's own split (2026-12-29, #809).** None of its workers ever
moved while the plan had a segment on another computer: the up-front admission
of the prompt (`admit_prompt`, #263) stamps the request's hold on the worker,
and the forward that follows asks `in_use`, which counts it — the worker was in
use by the request it would move for. A peer's segment is only weighed up
front (`only_weigh`), so there #552 worked. Met on the real link, 2026-12-28
20:24-20:29Z: Qwen3.8 27B, this laptop's 21 layers of it and Australia's 43,
asked 4 s after a Gemma 4 26B split. Gemma's worker held 3,834 MB of the card,
8 of the 21 layers fitted beside it, and 8 it stayed for all seven replies,
Gemma idle past every floor and then unloaded: 127-260 ms a round for this
node's layers, 54 at the far card, 165 on the line; 5.4-9.2 tokens a second. The node's log
since November has the 27B's 21 layers split so on 86 loads (13 to 17 on the card).
`admit_prompt` now asks `worker_should_return_to_gpu` beside
`forward_replaces_the_worker` and leaves such a worker alone, as #350 does for a
wider run. And a drafter leaves the room (`room_a_move_to_the_card_takes_mb`):
the plan spawns it before the prompt is admitted, and at 20:28:25Z, Gemma gone,
a 2B drafter took 2,250 MB of the 3,443 the move needed 2,841 of. A prompt
longer than a typical conversation (`ADMISSION_KV_CONTEXT`) is read where the worker stands: the move leaves room for no more. A/B
`SWARMLLM_OWN_SPLIT_PROMOTION=0`. Tests:
`an_up_front_admission_leaves_alone_a_worker_its_forward_moves_to_the_card`,
`a_guest_leaves_its_target_the_room_to_move_to_the_card`.
The room of the move is the GUEST's figure alone (`room_a_guest_leaves_mb`). A plan's bound for the target beside a guest
prices each layer it would place, so there only the conversations are left out (`conversations_a_guest_leaves_mb`): with both, a
computer holding a model on its processor beside a card free for it was offered a few of its layers (found in the
release's review, never shipped). Test `a_plan_beside_a_guest_counts_its_targets_move_once`.

Test: `the_owners_request_takes_the_card_from_a_model_only_the_swarm_used`
(fails with `idle_secs_for` reading `idle_secs` for the owner: 0 MB reclaimable
instead of 3,138).

**From the rules file (moved 2026-10-02):**

**`process_pool::Requester`** is a REQUIRED argument of `ModelProcessPool::generate`
AND of `forward_for_request` — the owner's own segment of a split request is
the owner's too (`IpcForward::for_the_owner`) (`Owner` = this node's own API,
`Swarm` = a peer's). The worker records it once, at
its `Generate` entry (`KvCacheStore::mark_owner_request`), and `cpu_pools::in_phase_pool`
reads it where every forward picks its pool: the owner's PROMPT reading runs on
`ResourceConfig::owner_prefill_threads` (physical cores, or an explicit
`max_cpu_threads`); decode and the swarm's work keep the contribution width. A
default node read its owner's prompts on half its cores (+39% at 2.4K tokens).

From the rules file (moved 2026-11-29):

- A one-token decode keeps its calibrated width, widened for the OWNER's step only where processor work is routed experts in RAM (`SplitModel::processor_works_only_on_experts`, #399; A/B `SWARMLLM_OWNER_DECODE=contribution`). A wider pick must beat the default (`cpu_pools::WIDEN_MARGIN_PCT`), is re-checked (#396; A/B `SWARMLLM_DECODE_CONFIRM=0`) and proved in blocks (`cpu_pools::PROVE_BLOCK_STEPS`, #453; A/B `SWARMLLM_DECODE_PROVE=0`).

- **Memory:** `ModelProcessPool::ram_budget_now(requester)` is REQUIRED everywhere a budget is read and picks the cap via `RamBudget::judging` — swarm `inference_ram_budget_mb`, owner `ResourceConfig::owners_ram_budget_mb`; anti-swap headroom binds both. The scheduler names it with `pipeline::requester_for_override`. A drafter is weighed as the request it guesses for (`process_pool::drafter_requester`; #351; A/B `SWARMLLM_DRAFTER_CAP=swarm`). What the OWNER may run is **`vram::owners_model_budget_mb`** (`fits_here`); `node_model_budget_mb` stays the swarm's (#438).


## A worker that cannot grow gets the spawn's ladder (2026-09-27)

**`ModelProcessPool::grow_worker` is the one place a live worker is given a
range it has not held**, called from `get_or_spawn`'s fast path. A spawn has
always run a ladder — the whole model on the card, else reclaim the card from
idle models (`free_vram_for_admission`), else part of the model on the card and
the rest on the processor (`partial_gpu_layers`), else the processor. Growth
(`charge_additional_segment`) had only the first rung and refused on the rest.

### What it replaced, measured on the live node

RTX 3070 Laptop, graphics budget 6019-6162 MB (Windows and a browser hold
~1.3 GB of the card), v0.3.209, found by the GPU spread benchmark:

- **An idle model blocked one the node holds whole.** An idle llama-3.2-3b held
  3138 MB. A plain request for meta-llama-3.1-8b (6033 MB estimated) was
  planned around it — a boomerang through a peer in Belgium — which left an 8B
  worker holding one layer; every attempt to widen it was refused, and the
  request 503'd after 11.8 s (`fb92fd13`). The reclaim that would have admitted
  it existed, in the spawn path only; FUTURE_WORK had deferred it from growth
  on 2026-09-04 "until a real workload shows this refusing ranges a reclaim
  would have admitted". Root-caused CAUSED by a `root-cause` agent: the only
  difference between this and three earlier clean 8B loads on the same node was
  `committed_mb` 0 against 3138.
- **A partial worker wedged the model.** After a split left the 8B worker
  holding [0..1) and [26..32) (1570 MB), EVERY request for the whole model was
  refused in ~50 ms — the streaming chat path included, which goes straight to
  the local worker (`local_fast_path_for`) and never reaches the router. An 8B
  14 MB over the budget can only run PART on the card; a fresh spawn would have
  placed 31 of its 32 layers there, and growth could not.
- **The same on the peer.** A partial 14B worker left on the peer by an earlier
  failed plan refused the whole model three times in a row ("need about 10080 MB
  more … its worker is already holding 2440 MB"), and each refusal touched the
  worker's idle clock, so it never aged out while it was being asked.

### The fix, and what it must keep

1. **Reclaim first**, outside `spawn_lock` (the charge takes and releases it;
   a reclaim waits for workers to exit), with the spawn's planner and guards:
   the idle floor, never a busy worker, all-or-nothing.
2. **Then replace, only an idle worker.** If the range still does not fit and
   `WorkerHandle::in_use` is false, retire the worker and fall through to the
   slow path, which places the range afresh. `in_use` is the single answer
   because it sees a conversation between two forwards — retiring one of those
   is #93's garbage-reply defect.
3. **A worker in use keeps its refusal** (`LocalMemoryUnavailable`, which the
   router re-plans) — once the split rung below has also said no. A worker
   charged against system memory skips the reclaim and the split, which are
   about the card, but NOT the replacement (2026-10-25, FUTURE_WORK #348):
   retiring an idle worker gives its memory back on either device. Proxmox
   (no card, 4096 MB for the swarm) held [17..23) of a 70B — 3330 MB, loaded
   for a plan that failed before its first forward — when the next plan asked
   for [19..26) (3773 MB): either fitted, not both, and the request failed with
   all 80 layers otherwise covered; it happened again with [73..80) ten minutes
   later. There — and on the card too since #349 — the worker is retired only
   where a fresh spawn of the range would be admitted with its memory given back
   (`a_fresh_spawn_fits_in_place_of_the_worker`, the spawn's own figure
   `fresh_spawn_machine_mb` against `machine_would_take`): with no card to fall
   back to, a range too big for the machine alone would cost the worker and
   still be refused. Test
   `an_idle_worker_in_system_memory_that_cannot_grow_is_replaced_where_the_range_fits`
   (and its two controls: too big alone, in use). A/B
   `SWARMLLM_RAM_GROWTH_RETIRE=0`.
4. **Retire the handle this call was given, never whichever the map holds** —
   a concurrent spawn may already have replaced it (`Arc::ptr_eq`).

Tests: `a_worker_that_cannot_grow_takes_the_card_back_from_an_idle_model`,
`an_idle_worker_that_cannot_grow_on_the_card_is_replaced_not_refused`, and the
control `a_worker_in_use_that_cannot_grow_keeps_its_refusal` — the first two go
red with the reclaim, respectively the retirement, planted out. The admission
guard (`an_admission_refusal_is_the_variant_the_router_re_plans`) was
re-pointed: the growth refusal now carries its variant inside `GrowthRefused`,
and the guard's needle `return Err(SwarmError::` counted one refusal where there
are two. Its self-test now plants the wrapped spelling too.

### The split rung, and a range loaded where it was charged (2026-10-16, FUTURE_WORK #265)

Growth still lacked the spawn's third rung — part of the range on the card, the rest on the
processor — and the loader did not do what growth charged anyway. **Field report #037** (RTX 3060
12 GB, Qwen3-30B-A3B, v0.3.239 and v0.3.240): a node holding all but one or two parts was planned
two or three local runs around a one-layer hop; the worker took the first as a split (26 layers'
experts in RAM), and the next run was refused on the card alone — `8 layers 40..48 … need about
3016 MB more … (its worker is already holding 5992 MB)`, `26 layers 13..39 … 9802 MB more … 3345
MB` — with the machine's 24,000 MB cap far from reached. The worker was in use, so the retirement
rung could not help, and the request failed where a whole copy ran locally in 6.7 s. Underneath:
the worker's loader applied the spawn's process-wide `--gpu-layers` / `--cpu-moe-layers`
(`GPU_LAYER_LIMIT` / `CPU_EXPERT_LAYERS`) to EVERY range it loaded, so a growth charged to the
card whole was loaded with the spawn's split, and a refused range was priced as a placement the
loader would never have used.

**The rule.** A live card worker that cannot take a range whole is offered it as a split
(`ModelProcessPool::charge_segment_as_split`), after the reclaim and BEFORE retirement — a worker
in use, report #037's case, can never be retired:

- **Placed by the spawn's own decision** — `card_split` against the card's room as the refused
  admission read it (budget − committed + what the replaced ranges hold), every layer on the card
  with the fewest layers' experts in RAM, else the range's first layers on the card. The worker's
  forward buffers are already held, so they are not kept back a second time.
- **Each share charged to its own budget** (`split_growth_cost`: the card share at the card's
  per-layer rate, capped at the room; the machine's at the processor's rate, or the experts kept in
  RAM alone) — the card through `admit_to_gpu`, the machine through `admit_to_cpu` under the
  requester's cap (#266). A machine that cannot take its share is the refusal
  (`LocalMemoryUnavailable`, the third `if !admitted` block the admission guard counts).
- **Recorded on the range** — `RangeCharge { range, cost: RangeCost { mb, host_mb } }` — so a
  departure or a range that later replaces it releases BOTH shares (`release_subsumed_segments`,
  `after_worker_gone_charge` → `host_share_mb`).
- **The worker is told where the range goes** — `DaemonMsg::PlaceRange`, sent under `spawn_lock`
  right after the charge, so it precedes every forward for the range (a worker reads its socket in
  order). The loader asks **`split::placement_of(layer_start, layer_end)`** at all three load
  sites — the daemon's placement for that range, else the spawn's. A range a split worker takes
  whole on the card is told `RangePlacement::ON_THE_CARD`, or the loader would split it by the
  spawn's numbers after it was charged as whole.

The planner's bound for a running worker stays the card's room (gotcha #806: an allowance that
holds for one loader call must not be handed out for every call). This rung serves the plans that
already ask for more — the relaxed `LocalUnbounded` rung, a failover onto this node.

Tests: `a_running_split_worker_grows_a_range_across_the_card_and_the_processor` (a worker in use
with 26 layers' experts in RAM on a 7,000 MB card grows 26..28 whole on the card, then 28..48 with
some experts in RAM: the machine charged exactly those experts, the card never past its budget,
both released on departure) — red with the rung skipped (report #037's own refusal, "20 layers
28..48 … need about 4800 MB more"), and red with the whole-card placement message removed;
`a_range_loads_where_the_daemon_placed_it_and_any_other_as_the_spawn_said` — red with the
daemon's table ignored. Left (FUTURE_WORK #291): the planner does not yet offer a running split
worker's further room, a worker that grew a split is not weighed for promotion back to the card
(its handle's `card_split` stays the spawn's), and a later range's processor-held caches are
bounded inside the worker by the spawn's grant (`--kv-budget-bytes`), else by the machine — the
pool charges them, the worker's own ceiling is not raised.

### The planner's half (added the same day)

`max_local_hostable_layers` — this node's room for the search — counted an idle
model's charge as spent, so the planner routed around memory the spawn would
reclaim in one call: with an idle 3B on the card it offered 14 of an 8B's 32
layers and sent 22 to Belgium. It now adds `idle_vram_reclaimable_mb`: every
charge `vram_reclaim_eligible` admits — the ONE predicate the reclaim itself
filters with, so the planner can never be promised room admission would refuse
to make. A ceiling, not a plan: admission still frees least-recently-used first
and only what it needs. Test: `room_an_idle_model_holds_is_room_the_planner_may_use`
(controls: a model in use, and one used moments ago, give nothing back); red with
the credit removed. ⚠ `max_local_hostable_layers` also feeds what this node
ADVERTISES; peers now see the same room, and their segment triggers the same
reclaim here — consistent with "graphics memory has ONE owner".

### The fit verdict's half (2026-10-05, FUTURE_WORK #129)

The ceiling counted the reclaim; the FIT VERDICT did not. `fits_in_budget` —
behind `would_fit_on_gpu`, `gpu_estimate_and_fit`, and through
`is_cpu_bound_for_lack_of_vram` behind `serves_on_cpu` (the local fast path's
gate, the router's local price, the hand-off trigger) — compared
`committed + estimate` with the budget, an idle model's charge included. With
qwen2.5-0.5b and qwen3-1.7b idle on the card, a cold Coder-7B held here "did not
fit": the fast path stood aside, the router priced this node at processor speed
(`local_processor_cost_ms=27025`) and sent the request to a cold peer in Italy
(46.5 s for 120 tokens, `predicted_ms=4495`). Kept here, the loader freed both
(`freed_mb=3754`), admitted the 7B whole (`estimated_mb=5232 budget_mb=6354`) and
answered in 13.2 s, load included — the same release binary, the same hour.
`fits_in_budget` now answers "fits" when admission would MAKE the room:
`reclaimable_vram_mb` is the reclaim's own dry run (`vram_reclaim_candidates`,
`plan_vram_reclaim`: idle floor, never busy, all or nothing). Ollama places a
model the same way — it unloads idle runners before it settles for less
(`server/sched.go`, `findRunnerToUnload`). Test:
`a_model_fits_the_card_if_admission_would_free_an_idle_one_for_it` (controls: in
use, and used moments ago); red with the reclaim term removed. ⚠ The dashboard's
"fits on your GPU" now reads yes for a model that would displace an idle one —
which is what loading it does.

### Hardened in pre-release review (same day)

Two races a `code-reviewer` pass found in the fix, both closed and tested:

- **A retirement could kill a worker another request had just grown.** That
  request's smaller range fit where ours did not, and until it registers its use
  `in_use` reads false. The retirement is now decided under `spawn_lock` by
  `retirement_decision`, against the charge total the refusal saw
  (`GrowthRefused::worker_charged_mb`, read under the same lock): a changed total
  is someone's admitted range → `Keep`, refuse ours. Test
  `a_worker_grown_by_another_request_since_it_refused_is_kept` (red without the
  total check).
- **The spawn path could hand back a worker that did not hold the caller's
  range.** Its "another task spawned it while we waited" return predates this
  fix, but a retirement now sends traffic there: returned uncharged, the worker
  loads whatever a forward names and memory the pool never admitted is in use.
  `get_or_spawn` is now bounded rounds of `get_or_spawn_once`, and that return
  hands the worker back only if it holds the range — otherwise another round,
  whose fast path grows it. Three rounds that each find a replacement fail as a
  lifecycle error (`ServiceUnavailable`), which is contention, not progress.

**From the rules file (moved 2026-10-02):**

**`ModelProcessPool::grow_worker` is the one place a live worker takes on a new
range.** Where the card will not take it: reclaim idle models' graphics memory
(the spawn's `free_vram_for_admission`, outside `spawn_lock`), then — only if
`WorkerHandle::in_use` is false — retire the worker so `get_or_spawn`'s slow
path places the range afresh, part on the processor if need be. Growth used to
refuse on the first rung, and a partial worker then wedged its model — every
chat request refused in ~50 ms — until it aged out. A worker in use keeps the
refusal; never retire one mid-conversation (#93).

**A range taking in the one the worker was started with skips the split rung
while the worker is idle** (2026-11-15, FUTURE_WORK #461). The spawn's own range
— and one grown with nothing judged — is recorded at no cost of its own
(`record_segment_placed_as_spawned`): its memory is the worker's base charge. So
`subsumed_charge` counted nothing for it, and `charge_segment_as_split` sized a
wider range on the room BESIDE it, though the worker drops the covered range
before loading the new one. On this laptop a worker spawned on `[0..24)` whole
on the card was asked `[0..26)` (the drafter's room had moved the plan by two
layers) and placed 3 of 26 layers on the card, ~4.9 GB freed a moment later
unused; the 14B split with Australia ran 7.4 tok/s against 42.7. The far
computer's `[26..48)` widened to `[20..48)` the same night kept 10 of 28 (bal292,
gotcha #1113). The planner had priced that run as the idle worker's RETIREMENT
(`a_fresh_spawn_fits_in_place_of_the_worker`, #350); the ladder's split rung ran
first and pre-empted it. Now `charge_segment_as_split` answers `Ok(false)` where
the range takes in one charged in the worker's base
(`WorkerHandle::takes_in_a_range_charged_in_its_base`) and the worker is not in
use, so the ladder retires it and the fresh spawn reads the card once the old
memory is back (#3 (j13)). A worker in use keeps the split: refused, a running
conversation would be planned again. Prior art: Kubernetes' in-place pod resize
falls back to recreating the pod when the node cannot fit the resize in place
(VPA's eviction), never to running it starved.

Real link, one binary each way (`real_link.sh` with `WARM_LOCAL=0-6
WARM_PEERS=aa3d1e66:7-15`: the warm-up spawns `[0..23)` here, the measured code
reply plans `[0..26)`; 21:37-21:40Z, the far computer holding nothing of the
model before): old — "Hybrid placement: 4 layers on the graphics card", 266 ms a
forward here, 7.56 tok/s; fixed — "This range takes in the one this model's
worker was started with", retired, `[0..26)` loaded whole 0.7 s later, 32.6 ms
a forward, 35.25 tok/s (the far card shared with another program that sitting).
Tests: `a_range_taking_in_the_spawn_range_is_placed_afresh_not_beside_it` (red
with the rung on), `a_worker_in_use_still_takes_a_wider_range_as_a_split`. A/B
`SWARMLLM_GROWTH_OVER_BASE_RANGE=split`. Left open: the accounting itself (the
daemon still charges a dropped spawn range's base while a split stands beside a
worker in use).

**And a range that PARTLY overlaps a held one** (2026-11-25). Containment was
the only shape the step-aside knew. A range sharing layers with a held one,
neither holding the other, met the split rung, and the worker keeps BOTH — it
drops only what a load strictly contains — so the new range's own copy was sized
on the room beside a card copy of the very layers they share. Real link n311r
(v0.3.311 both ends, the 14B, Australia's advertised placement polled between
arms): `[12..38)` loaded whole for start-and-finish (26 on its card), then
flowq's `[16..48)` beside it — `[[12,38],[16,48]]`, 43 on its card — every
flowq forward 135-136 ms of Australia's own time against 33 when it held that
range alone (n311d), 2.92 / 2.76 prose tok/s, while start-and-finish's stayed
17-19 ms. Whichever shape came second ran slow. Now `charge_segment_as_split`
also answers `Ok(false)` for a plain range PARTLY overlapping any charged range
(`WorkerHandle::partly_overlaps_a_charged_range`) while the worker is idle: the
ladder retires it and the range is placed afresh, the retirement
`forward_would_load` and `forward_replaces_the_worker` had already priced. For
the asked run this never places fewer layers on the card than the split did
(the split's room is the fresh spawn's less the held copy); what it gives up is
the held range's copy, reloaded if asked for again. Prior art: a Petals server
holds one contiguous span of blocks and, moved, loads the new span in place of
the old (`block_selection.py`'s `should_choose_other_blocks`), never a second
beside it. Tests `a_range_overlapping_a_held_one_is_placed_afresh_not_beside_it`
(red with the step-aside off), `a_worker_in_use_still_takes_an_overlapping_range_as_a_split`,
`only_a_partial_overlap_shares_layers_with_a_held_range`. A/B
`SWARMLLM_GROWTH_ACROSS_HELD_RANGE=split`. On the card (`split_rig.sh overlap`,
A/B/B/A, Qwen2.5-Coder-7B, B capped at 5,000 MB): B holding `[6..28)` asked
`[0..22)` — fixed, retired and loaded whole 2.4 s later, its forwards 10 ms;
old, 5 of 22 layers on the card, 77-79 ms; both replies the model's by
llama.cpp (95 of 96 tokens at rank 1). **And where the retirement cannot
happen, the split serves** (pre-release review, same day; #461's containment
step-aside had the same gap since v0.3.292): after the step-aside, a fresh spawn
that would not load in the worker's place, or a conversation registered between
the step-aside and `retirement_decision` (`Keep`), returned the refusal the
split rung would have avoided. The split rung now says why it declined
(`SplitRung`), and `split_after_all` runs it without the step-aside there. Test
`an_overlapping_range_the_worker_cannot_be_replaced_for_is_split_not_refused`
(the card pinned off for the model, so a fresh spawn is priced on the processor
the machine cannot take; red with the fallback off). Prior art: Kubernetes
keeps a pod running as it is where an in-place resize cannot be granted now
(`Deferred`). Left: two shapes used in turn reload
at each switch past the conversation gap, where their union would serve both as
views (#449) in less memory than the two copies (FUTURE_WORK #461). The
retirement's worse-placement guard follows.

**A replacement keeps on the card the held layers it goes on serving**
(2026-11-17, FUTURE_WORK #461 contributor 1). The retirement asked only whether
the replacement would load at all (`a_fresh_spawn_fits_in_place_of_the_worker`).
Australia's `[26..48)`, all 22 layers on its card, was retired for `[20..48)` and
the fresh copy ran 10 of 28 there; every forward after, the old range's too as a
slice of the new copy (#449), took ~1,000 ms instead of ~30 (19.6 / 44.9 →
3.2-3.7 / 8.3 tok/s, bal292). Now `ModelProcessPool::replacement_keeps_the_card`,
asked beside the fit by a peer's up-front weighing (`forward_would_load`, read by
`peer_load_refusal`), counts the held layers inside the run that the worker runs on the card now (each
range as placed, `processor_layers_of`) and refuses where a fresh spawn of the run
(`held_layers_a_fresh_spawn_keeps_on_card`: the spawn's card rungs, the processor
run where the loader puts it) would keep fewer of them there — fewer than now, or
than a fresh spawn of just the held hull would, whichever is fewer. That second
figure compares like with like: against the worker's own count alone, the 70B
fixture's `[0..25)` over `[0..13)` read 9 against 13 recorded (10 placed) and was
refused, though it served 12 more layers here — the planning estimate sits below
what a load refits to (#365). It is judged on any overlap, not only a run taking in
every held range: `peer_load_refusal`'s bisection probes narrower runs from the
asked start, and `[20..47)` would have retired the same copy. A peer asked up front
is told in the card's words, never system memory's "needs about 0 MB". **Only up
front, never at the forward**: a first version also refused in `grow_worker` (and
`forward_replaces_the_worker`, which predicts it, #350), but a forward refused there
bars this node from the request's re-plan, and a forward arrives unasked exactly
where the question was not weighed (the ask budget spent, a late answer, an older
coordinator) — a slow copy beats a refused request, so that forward is served as
before. Left: an up-front "no" whose re-plan finds no route fails the request where
the slow copy would have served it (a coordinator with no room for the layers
refused); the fix is placement, not refusal (FUTURE_WORK #461). Prior art:
Ollama never re-places a loaded runner while it can serve (`server/sched.go`
`needsReload`); Kubernetes' preemption never evicts for an equal or lower priority;
the promotion path already had the rule (`promotion_keeps_what_it_holds`, #3 (j12)).
Test: `a_peer_is_told_no_up_front_where_its_range_would_swap_a_card_copy_for_a_slower_one`
(red with the guard off; the partial-overlap case red under the first version, which
judged only a run taking in every held range; its controls: a card with room for the
whole ask allows it, and the unasked forward is replaced as before). A/B `SWARMLLM_REPLACEMENT_KEEPS_CARD=0`. Not yet checked on the
real link: it needs the far computer on a build carrying it.
**Counted over the whole run (2026-12-11, FUTURE_WORK #577 (a))**: the rule counted only the HELD layers a
replacement keeps on the card, so a range widened from a copy loaded processor-first was refused though the card
stayed as full. Llama 3.3 70B's copy `[2, 53)` on a 3060 ran its last 18 layers on the card; a re-plan asking for
`[0, 75)` would load card-first, about 18 there, 16 of them held, and was refused two short — every re-plan of the
request asked that computer for such a range ("so it is kept") until the request failed after a 27B ask
(`~/swarmllm-gate/rc339_1211/`, `ab70_1211/`). Now the replacement's card layers are counted over the run
(`held_layers_a_fresh_spawn_keeps_on_card` with the run as its own held range) against the copy's, less an eighth
and never the last card layer (`keeps_the_card`): #461's case (22 → 10 of 28) is still refused, and a card that
can no longer hold as many is refused as before. The cost: an idle copy's held slice can move to the processor,
which is the plan's to route around. A/B `SWARMLLM_REPLACEMENT_CARD_BY=held` (the held count, as before);
`SWARMLLM_REPLACEMENT_KEEPS_CARD=0` remains the upper bound. Tests:
`a_peer_is_told_no_up_front_where_its_range_would_swap_a_card_copy_for_a_slower_one` (on a card with room for the
held three the widened-at-its-end ask runs fewer of its layers there and is refused; on a card it fills while moving
the held layers to the processor it is taken, where the held count refused it) and
`a_replacement_is_weighed_by_the_card_layers_of_its_whole_run` (both field cases). Prior art: Ollama's
`processPending` reloads a runner whose options differ and never refuses the request (`server/sched.go`). Needs
the far holder on a build carrying it to check on the real network.
**The placement half (2026-11-18, #461 (4))**: a far range's processor now takes its FIRST layers
(`hybrid::RunPlace::Start`, `inference.md` § "A far range's processor run is its FIRST layers"), so the field
case's shape — a far range widened at its START — keeps its held layers on the card wherever the card has room
for them, and the guard has nothing to refuse there (`a_far_range_widened_at_its_start_keeps_its_held_layers_on_the_card`).
It still refuses a range widened at its END (`[2..5)` asked as `[2..8)`: the processor-first run is the held
layers) and a card too short for the held layers beside a split's own costs — the guard test's fixture now.

### An idle worker whose range would be placed afresh is replaced before another model gives way (2026-11-27, #509)

The step-aside of #461 stood only at the SPLIT rung; the two reclaim rungs before it still ran. They
weigh the range as BOOKED: a range taking in the worker's base is charged whole, the base it drops
counting nothing (`subsumed_charge`), so the reclaim took other models' card memory the base was about
to give back. Measured on the real link (t316rd, 2026-11-27, Qwen2.5-14B here `[0..16)` + AU's 3060
`[16..48)`, the 1.5B Q8_0 guessing on this card, the flow): the flow balance (#504) moved this node's
cut to `[0..17)`; the growth booked 2,977 MB against a 6,601 MB budget with 5,250 committed, reclaimed
the idle 1.5B (2,139 MB, "Freeing graphics memory from an idle model"), which came back as a guest to
272 MB free beside its conversation room and loaded on the processor. That reply ran streamed checks at
6.4 tok/s against 20.7-23.2; in the second arm every reply after the move did (prose 5.5-6.8, code 11.5
against 21-24 / 48-52), for the rest of the session. Now `grow_worker` asks first: an idle worker whose
range `WorkerHandle::step_aside_for` would place afresh (`StepAside::TakesInItsBase` /
`OverlapsAHeldRange`, the split rung's own answer) is retired before any reclaim where the replacement
fits the card standing free once the worker's own charge is back
(`replacement_fits_the_card_as_it_stands`: committed − its charge + the spawn's tenant estimate + the
plan's other ranges' room ≤ the budget now) and the machine (`a_fresh_spawn_fits_in_place_of_the_worker`).
Test `an_idle_worker_whose_new_range_takes_in_its_own_is_replaced_before_another_model_gives_way` (red
with the rung off: the old ladder reclaims the idle model and grows). *Must keep*: a replacement that
needs another model's room goes down the old ladder (control:
`a_worker_that_cannot_grow_takes_the_card_back_from_an_idle_model`); a worker in use is never retired.
Prior art: Ollama's scheduler unloads a runner that `needsReload` rather than another runner
(`server/sched.go`); a Petals server loads a moved span in place of the old. A/B
`SWARMLLM_GROWTH_RETIRE_FIRST=0`.

### A give-back on a disk under its reserve pays the shortfall before it is room (2026-11-27, #511)

**Rule**: `StorageBudget::room_a_give_back_makes(bytes)` — `bytes` less `short_of_the_reserve_bytes()` — is what
giving copies back makes room for. `auto_manage::storage_room` advertises its spare through it, and prune's room
check (`room_this_pass_could_make` → `room_completes`) and stop (`room_made`) read it.

**Why**: under `FREE_DISK_RESERVE_PCT` the budget is `held + max(0, free − reserve)` = exactly what is held, so
`StorageRoom` carried no trace of the shortfall: `room_mb = (limit − held) + spare` read the spare copies as room,
and every copy given back lowered the limit with it. Measured on this node's real holdings with main's build as the
live node (2026-11-27 19:20-19:45Z, 11 GB free of 1,031 GB, 92 GB under the reserve): the card-range planner (#506)
planned this card a run of the 14B needing 1,274 MB it lacked (`lacking_bytes ≤ disk_bytes`, read from that room);
the download pass asked room for part 14 (499 MB); prune gave back gemma-2-2b's parts 1 and 3 (720 MB, holders 4),
leaving a small model held whole here in pieces; the next pass planned only part 15, and nothing was fetched — the
disk was still 91 GB under. The rule predates the ranges (#371 holes and scarce parts, #452's all-or-nothing): any
full disk under its reserve could give copies away for nothing; the ranges made a full card ask for its run.

**What a change must keep**: a new reader of "how much room would this computer make" asks
`room_a_give_back_makes`; never `StorageRoom::room_mb` built from an unadjusted spare. The shortfall
(`StorageBudget::short_of_the_reserve`) is read off the disk whatever limit bound the budget — a first cut read
it off `StorageLimit::FreeDisk` and missed a node over its own configured limit too (pre-release review). Prior art: Ceph's
`backfillfull_ratio` refuses recovery onto an OSD that cannot take the data.

**And a card on such a disk is planned the run it holds** (2026-11-28, #506): the planner weighed each card only at
its card's full width, one window from each part start, then dropped the windows whose missing parts the disk could
not take. On v0.3.316's field plan for the 27B this laptop — layers 0-21 held, its disk under the reserve, so no
room to fetch — had every full-width window dropped but the one narrowed by the model's END: it was planned
`225e6fe7:63-64`, and its real run counted as off-run copies prune may give back. `card_ranges::windows` now takes the
card's disk (`takes`) and keeps, from each start, the widest window it can take — the parts it is still
downloading charged against its room, since they count as held before their bytes leave the room it advertises
(`a_run_the_disk_narrowed_stays_put_while_its_parts_download`). Test
`a_card_that_can_fetch_nothing_is_planned_the_run_it_holds` (red without it: the stub `(28, 32)` against `(0, 12)`).

### A spawn leaves the card the room the plan's other ranges here will be grown into (2026-11-19, #481 (5))

A split that starts and finishes here gives this node two ranges, and they arrive one by one: the first range's
forward spawns its worker, the last range's forward grows it. Every split sizing fills the card to the budget —
the spawn's (`partial_gpu_layers`) and then its refit by the load's reading (#365, only ever more on the card) —
so the growth found the card full. **Measured** (`~/swarmllm-gate/split27_1119n`, main at 79d5f182e, live node
stopped, 2026-11-19 15:32-15:47Z): Qwen3.8-27B planned `[0,21)` + `[63,64)` here and `[21,63)` in Australia;
17 of 21 layers split onto the 8 GB card, the load read 6,994 MB free and refitted 20, the budget held 6,351 of
~6,366 MB, and `[63,64)` asked 261 MB (one MEAN layer at growth's rate; that the head was lent, #458, was assumed, not read — see "A growth is priced as the range it loads" below): refused at the daemon
(`charge_additional_segment`), the worker in use so no retirement — **5 of 6 requests failed**.

**Now**: `ModelProcessPool::admit_prompt` (the up-front admission, asked with every range the plan gives this
node before the first forward wherever a peer takes part) notes them in `PlannedHere` (kept `PLANNED_HERE_FOR`,
60 s; a plan of one range here clears it), and a split spawn of one of those ranges sizes its card share in the
budget less `room_for_the_plans_other_ranges` — each other range's layers at growth's per-layer card rate, the
figure the growth will be charged — in BOTH sizings: `partial_gpu_layers`' budget and the refit's budget and
reading. Nothing else reads it (the planner's own room questions are unchanged). A/B
`SWARMLLM_SPAWN_LEAVES_PLANNED=0`. Test `a_split_spawn_leaves_room_for_the_plans_other_ranges_here`: with the plan
noted the growth is admitted after a refit onto a 7,300 MB reading, with nothing noted (the behaviour before) it is
refused. **The whole admission leaves it too** (`fits_whole_leaving`, asked by `admit_to_gpu_as` and the
admission after the split's reclaim): the second run the same evening (`~/swarmllm-gate/split27_1119p`, 16:08Z) found
the card freer, `[0,21)` admitted WHOLE (6,351 of a 6,511 MB budget, 160 left) and the same refusal — the case the first
fix had listed as not covered. A whole admission that would leave less than the room is refused, nothing charged, and the
spawn splits to leave it; the room is weighed, never charged (the growth charges its own share). Test
`a_first_range_that_fits_the_card_whole_still_leaves_the_plans_other_ranges_room`. **A load ahead notes them too**
(2026-12-19): the route warmed while the owner types (#516), the owner's load and a peer's load ahead all reach the
spawn through `load_ranges_ahead`, which notes two ranges or more as the plan's before the first spawn (one range
notes nothing and clears nothing). The warm-up had loaded the ranges one at a time, noting nothing, so a warmed first
range filled the card and the tail was refused at the question — the shape the search now plans on purpose
(`parallax::ends_here_together`). Test `a_load_ahead_notes_the_plans_ranges_for_its_spawn`. **Not covered**: a worker
already resident for the first range (no spawn to size) — the search therefore offers the two ends only to a node
holding no range of the model.

**A re-plan is not in its own way.** The same run's re-plan asked Australia for `[21,64)` and was refused "beside the
copy this node is running for a conversation now" — the conversation was the SAME request's first attempt (a re-plan
keeps its id, the #448 rule). A peer's question is weighed beside the request it names (`ModelProcessPool::busy_beside`
→ `WorkerHandle::in_use_beside` in `peer_load_refusal`, `forward_would_load`, and this node's own
`forward_replaces_the_worker` in `admit_prompt`), and a forward that starts a pass from position 0 (`starts_a_pass`: no
truncation, the pass's first piece, not a resumed pass) releases that request's earlier hold (`release_an_earlier_pass`,
the hold only — a reply in flight is still use) before `get_or_spawn`. It names no new lever: the request id is the one
a `CancelInference` from any authenticated peer already reaches. Tests: the `own-attempt` case of the peer-weighing
test, `only_a_pass_from_its_first_position_releases_its_requests_earlier_hold`.

**Only over layers that request's earlier pass was sent for (same evening).** The first version released the hold on
ANY pass from position 0, and a split that starts and finishes here sends two: `~/swarmllm-gate/split27_1119q`
(17:16Z, the 27B forced here `[0,21)` + AU `[21,63)` + here `[63,64)`) loaded `[0,21)` on the card, then the tail's
pass released the request's own hold, its growth fell 261 MB short and the pool retired the card worker
mid-request ("nothing is using it — replacing it") — both ranges reloaded on the processor and the split ran at
2.6-4.0 tok/s, the #93 failure a hold exists to stop. A chain sends each layer to one machine once, so the worker now
records the ranges each request's passes from 0 were sent for (`WorkerHandle::pass_ranges`, noted on the handle that
serves the forward, `note_pass_range`) and releases only where the new pass OVERLAPS one — a re-plan re-sends its layers
(Australia's `[21,63)` then `[21,64)`); a pass beside them is the same pass's other range and its hold stands. Test: the
`own-attempt` case (beside: held; overlapping: released).

**The tail's growth is priced at the mean layer, and the honest price is not yet shippable (same evening, measured,
NOT shipped).** With the hold and the trim in, `~/swarmllm-gate/split27_1119s` (18:16Z, the same forced 27B, main at
6b17f2c95) kept the first range's worker, the trim handed back 992 MB, and the tail's 261 MB growth was admitted with
36 MB to spare — then the loader put 1,336 MB of weights on the card for `[63,64)`: the layer (342 MB, a full-attention
layer, against the mean 261) and the 994 MB output head, which that first range had read for its guess head and dropped
for want of room (a head is lent, #458, only while the process still holds one). The cache found nothing left
(`gpu-kv-budget-exhausted`), the worker was ended and the retry pinned the WHOLE model to the processor for 120 s: every
request answered, at 4.4-7.5 tok/s. Growth is priced off `segment_cost_curve`, a line through the whole model with
`head_bytes = 0` — both ends' tables spread over every layer: right on average, wrong at the ends.
Priced instead as the estimator prices the range itself (`footprint_inputs(Some(range))` less the curve's fixed term;
llama.cpp places the head as a layer of its own, `dev_output = get_layer_buft_list(n_layer)`), the spawn left 1,405 MB
(13 of 21 layers on the card, refitted to 14, charged 4,732 MB) — and `~/swarmllm-gate/split27_1119t` (18:44Z) was
refused at the growth, **4 of 4 requests failed**: the first range's worker used ~5,359 MB (its pool's in-use at the idle
trim; 5,664-5,888 reserved) against its 4,732 MB charge; the growth asked 1,405 MB and was refused; the re-plan found
no route ("room for about 63 of its 64 layers"). A slow answer had become none, so it was set aside (patch:
`~/swarmllm-gate/split27_1119t/growth_price_aside.patch`).

⚠ **Corrected 2026-11-20 — the excess did not take the room by being read as another program's.** This paragraph said
the live budget read the worker's excess as ANOTHER program's (`compute_vram_budget`: used − committed), "so the room
was gone before the growth asked". Who the excess is blamed on changes no admission: the budget is
`total − (used − committed) − reserve` and admission asks `committed + estimate ≤ budget`, which is
`estimate ≤ free − reserve` whatever `committed` says (with no card cap; under `max_gpu_vram_mb` the budget is
`min(cap, usable)` and the excess, uncounted, let us hold more than the cap). The room was REALLY used: the first
range's guess head read the 994 MB output head onto the card (`loader::shards`, `model.device`; "guess head beside the
split's first segment … head_mb=994 … budget_left_mb=Some(751) … kept=true" at 18:45:10; the 227 MB next-token block
went to the processor with layer 20, `on_card=false`), charged only to the worker's own conversation budget — no
estimate of a range short of the model's end counts a head (`segment_weights`). And the growth then asked for that same
head AGAIN: `[63,64)`'s honest price includes `output.weight`, which #458 lends the range from the head the process
already holds. The miscounted charge did skew two other readers: the dashboard's "other programs held X of the card"
(shipped in .301) and the room a reclaim is told an idle worker gives back.

**The head is charged once, to the range that holds it (2026-11-20, #481 (5)).** A worker reports after each batch
what its models' guessers keep on the card and the head a range ending the model would borrow
(`WorkerMsg::CardBeside`, gated at the sender by `DAEMON_READS_CARD_BESIDE`; `SplitModel::guessers_card_bytes` — the
next-token block while `mtp` still holds it on the card, the borrowed head while `drafter_head` is on the card, a block
drafter on the card — computed from what the model still holds, since `keep_the_split_guess_head` can drop the block
after the load; `SplitModel::output_head_card_bytes` the lend). The daemon folds the first into the worker's charge
under `spawn_lock` (`ModelProcessPool::charge_what_its_guessers_hold`: `charged_mb` and `vram_reserved_mb` move by the
difference, from the growth and the idle tick; a departure releases `charged_mb` whole; A/B
`SWARMLLM_CHARGE_GUESSERS=0`), and a range ending a non-tied model grown on a worker lending a card head is priced
without it (`range_growth_mb(.., lent_head_mb)` → `output_head_lent_mb`, never more than the lend or the file's
`output.weight`; A/B `SWARMLLM_SHARE_OUTPUT_HEAD=0`). For 1119t's figures that is 4,732 + 994 MB charged and a
`[63,64)` growth of ~411 MB, not 1,405. Prior art: vLLM's `determine_available_memory` profiles what its OWN instance
holds after the load against a `MemorySnapshot` baseline, so another process's memory is the baseline and never its
own excess; llama.cpp's `llama_memory_breakdown` reports each context's own buffers per device; vLLM's EAGLE/MTP heads
share the target's `lm_head` rather than load a second. Tests: `a_workers_charge_counts_what_its_guessers_keep_on_the_card`,
`a_range_ending_the_model_is_not_charged_a_head_its_worker_lends`, `a_reported_card_beside_reaches_the_workers_figures`
(each red with its mechanism off), `a_range_that_ends_the_model_is_charged_its_output_head` (red under
`SWARMLLM_GROWTH_PRICE=line`).

What it does NOT settle, measured next on the forced split: the spawn left room for the head inside the tail's price
(1,405 MB) and the guess head took 994 MB of it plus nothing for its block on the card, so the tail's ~411 MB is asked
of about what is left — Fix C (weigh a growth against the free memory the WORKER reads, its pool's reusable bytes
included) if it is still refused; the refit (#365) put 20 of 21 layers on the card where 17 were planned in the
20:07Z run and refused the guess head (Fix B: the refit keeps the guesser's room); and the next-token block's room on
the card at the spawn (#481 (3c), `~/swarmllm-gate/tier_1119q/guess_head_room_aside.patch`).

**Measured 2026-11-20 (`~/swarmllm-gate/split27_1120a`, forced 27B split, this 8 GB card): the charge fixes held
and the tail was still refused.** The fold fired (`guessers_mb=995`, `worker_charged_mb=5727`) and the tail asked
411 MB, refused 4 of 4: the card read 1,080-1,130 MB free mid-request (telemetry `gpu_mem_mb` 7,062-7,112) against
the 1,231 MB the ask needed above the 820 MB reserve, and 1,399 between requests. The gap was the prompt pass's
freed buffers (`last_forward_took_mb=388`, ~215-320 MB kept) in the first range's worker pool — the pool keeps
freed memory by design (`cuda_pool::keep_freed_memory`), and the driver's free figure counts it as taken. **So a
growth the card would refuse asks its live worker what that pool holds freed** (`WorkerHandle::pool_reusable_mb`:
`DaemonMsg::ReadCardFree` → `WorkerMsg::CardFree::reusable_bytes`, routed by the reader through
`card_free_asked`, 3 s, 0 without an answer) and weighs only the rest against the card
(`admit_to_gpu_reusing`), charging the WHOLE growth, which is what the worker then holds. A growth that fits asks
nothing; the dry run (`growth_would_be_admitted`) weighs whole, asked before the pass that fills the pool. Prior
art: vLLM counts the memory its own PyTorch caching allocator reserved as its own; PyTorch serves an allocation
from a reserved free block before asking the driver. Tests: `a_growth_loads_first_into_what_its_workers_pool_holds_freed`
(red under `SWARMLLM_GROWTH_REUSES_POOL=0`), `a_growths_question_about_the_pool_is_answered_through_the_reader`.
On the same rig (run 2, 09:13Z): the worker answered `free_mb=1315 reusable_mb=160`, the admission logged
`estimated_mb=411 reusing_mb=160 committed_mb=5727 budget_mb=6071 headroom_mb=93`, the tail loaded beside the lent
head, and 4 of 4 asks were answered (code 5.7-7.2 tok/s, prose 5.3) where run 1 failed 4 of 4.

**The refit keeps that room in the budget as it stands (2026-12-09, #562).** The first ask after a restart still
lost the tail: the release (0.3.335), restarted, asked gemma-2-2b, Qwen3-14B, then Qwen3.8-27B (`~/swarmllm-gate/lan/ab_562.sh`).
The 27B's spawn placed 15 of `[0..21)`'s layers leaving 1,405 MB, its worker read 7,002 MB free, the refit put 18 on the
card (5,003 MB), and `[63..64)` was refused: `net_mb=411 reusing_mb=202 weighed_mb=209 budget_mb=5991 committed_mb=5998`,
with 1,006 MB free on the card by the worker's own reading — free less the 819 MB reserve, 187, under 209. The re-plan
found no route (Australia's card held our 14B) and the ask FAILED. The same binary restarted with
`SWARMLLM_SPLIT_READS_CARD=0` minutes later kept 15 layers, and the tail was admitted (`budget_mb=6038
committed_mb=5310 headroom_mb=317`, answered in 29.5 s): CAUSED. The leave was the right total; the figure it was
kept in was not. The refit sized on the budget ADMISSION read, before the gemma worker it reclaimed had gone: that
worker was charged 2,367 MB and held ~1,950, so `used − committed` read ~420 MB low and the budget that much high —
within one reading who the excess is blamed on changes nothing (the correction above), carried across a reclaim it
does. Now, where the plan keeps room for another range here, `refit_split_to_the_load` sizes on
`min(admission's budget, vram_budget_now())`, read after the spawn's own charge is released; a spawn with nothing
else planned here keeps #365's sizing. Test `a_split_refit_keeps_the_plans_other_ranges_room_in_the_budget_as_it_stands`
(red without the cap). Prior art: llama.cpp's `common/fit.cpp` reads each device when it fits; vLLM's
`determine_available_memory` sizes from a snapshot after the load.
On the card (main's CUDA build as the live node, `~/swarmllm-gate/lan/verify_562_tail2.sh`, 02:48Z): gemma asked, idle
20 s, then the 27B with every peer told it holds parts 0-29 (so the tail is here) and Australia excluded — the spawn
reclaimed gemma (2,367 MB), "The split stays as planned … layers_on_card=15 load_reads_free_mb=6985", and `[63..64)`
was admitted on the first attempt: `budget_mb=5990 committed_mb=5310 headroom_mb=269` (the release: 5991 against
5998, refused), answered in 30.7 s.

From the rules file (moved 2026-11-29):

- A range taking in one charged in the worker's BASE (`takes_in_a_range_charged_in_its_base`) **skips the split rung while idle** (#461). A/B `SWARMLLM_GROWTH_OVER_BASE_RANGE=split`. So does a plain range PARTLY overlapping any held one (`partly_overlaps_a_charged_range`): the worker keeps both, so a split beside it put the shared layers' new copy on the processor (2026-11-25). A/B `SWARMLLM_GROWTH_ACROSS_HELD_RANGE=split`. `WorkerHandle::step_aside_for` (`StepAside`) is the ONE answer both rungs ask. **Where the replacement fits the card standing free once the worker's own charge is back (`replacement_fits_the_card_as_it_stands`) and the machine, the idle worker is replaced BEFORE the reclaim rungs** — no other model gives the card back (#509: a range taking in the base is booked whole, so the reclaim took the drafter guessing for that reply). A/B `SWARMLLM_GROWTH_RETIRE_FIRST=0`. Where the retirement it stood aside for then cannot happen (no fresh spawn loads in its place, or a conversation took the worker), **the split serves after all** (`split_after_all`, `SplitRung::SteppedAside`): a slow copy beats a refused request.


## A model process holds one copy of the output head (2026-11-16, FUTURE_WORK #458)

### What it replaced

A split that starts and finishes here holds two ranges in one model process: the
first segment, beside which the file's guess head (#425 (a)) or a block drafter
(#428) keeps the model's output head (`SplitModel::drafter_head`), and the range
ending the model, which loads `output.weight` as its own `output`. Each range is
its own `SplitModel`, loaded on its own, so the process held the head twice. On
the real link (`real_link27d.sh TAG=c2hfresh1115`, 2026-11-15, Qwen3.8-27B
Q4_K_M, `[0..15)` + `[63..64)` here, `[15..63)` on the Australian RTX 3060) the
daemon admitted `[0..15)` (4,997 MB), the worker kept the guess head beside it
(994 MB of head + the 227 MB next-token block, `budget_left_mb=280`), and the
daemon then grew the same worker by `[63..64)` at one average layer (261 MB,
headroom 144). The loader read 1,261 MB free against 1,336 MB of weights — the
layer and a SECOND copy of the head — refused the cache (`NO_KV_CACHE_ROOM_MARKER`),
and that refusal is a permanent card failure: the worker that had run the prompt
pass was killed and the whole model pinned to the processor for 120 s; the retry
ran `[0..15)` there at ~148 ms a round against ~15 on the card.

### The fix

The worker lends the head a loaded range holds to the next load
(`split::OutputHeadLent::of`, a scoped process-wide slot beside
`split::placement_of`, taken in `model_worker::ensure_model_loaded` before any
covered range is dropped, so a head a dropped range held stays for the new one).
The loader asks `split::lent_output_head` at the two places it reads that
tensor: a range ending the model uses the lent head as its `output` and leaves its
bytes out of the card's room (they are already in the free memory it reads as
used), and a first segment borrowing the head for its guesses uses a last range's
(`drafter_head_bytes` 0, so the guess head and the block drafter are not charged
it twice). Only the file's `output.weight` is ever taken — the lend must be
quantized and of that tensor's type, shape and device — so a tied model's head
(the token table) is never lent as one, a processor copy never serves a card load,
and a tensor-parallel share (its own slice) neither lends nor borrows. Sharing is
by `Arc` (`QMatMul` clones share their weight), so the head lives while any range
serves from it; nothing mutates a head in place.

Prior art: vLLM's EAGLE and MTP drafters load no head of their own and share the
target's `lm_head` (`Llama4ForCausalLMEagle` skips its `lm_head` weights, "tied
with target model"); llama.cpp's MTP reads the model's own `output`; in this
repo a tied model's head already shares `token_embd` (`QMatMul::from_arc`). Here
the sharing runs both ways inside one process.

### On a card the borrower runs on the lender's device

The first card build of the fix lent the head and the loader still read its own
copy (`weight_mb=1336`, refused, pinned — `real_link_share458b`, arm 2,
2026-11-16 06:04:07Z): `loader::load_device` built a new `CudaDevice` for every
load, and vendored candle gives each its own `DeviceId` and its own stream
(event tracking off — `cuda_backend/device.rs`, "one per segment when a process
holds two"), so the device check refused the lend. Relaxing the check to "the
same card" would have been the wrong fix: the head would be read on the
borrower's stream with nothing ordering it against the lender's, and freed by
whichever range dropped last on a stream the other's kernels were not ordered
on — a silently wrong reply, not an error. Instead a load with a card head lent
runs on the LENDER's device (`split::device_of_the_lent_head`, the first thing
`load_device` asks): one stream, so every use is ordered, and the worker runs
every range's work on its one loop. Prior art: llama.cpp keeps one CUDA backend
(one stream) per device for every layer a model places there; vLLM's EAGLE
drafter runs on the target's device and stream and reads its `lm_head` in place.
The unit test cannot see this half (`Device::Cpu.same_device` is always true,
gotcha #1118); it is checked by the log line on a card.

### What a change must keep

- One reading of "is this the file's head": `lent_output_head`. A new place that
  reads `output.weight` asks it first.
- The lend is taken BEFORE `subsumed_segment_keys` drops ranges, and lives until
  the load returns.
- A borrowing load runs on the lender's `Device` (its clone — same id, same
  stream); the device check in `lent_output_head` stays exact.
- A shared head is weighed once: never in a second range's room, never in
  `drafter_head_bytes`.

Test: `a_range_ending_the_model_shares_the_output_head_its_process_holds` (the
very weight, `Arc::ptr_eq`; another shape is read; the lend ends with its guard;
red with `SWARMLLM_SHARE_OUTPUT_HEAD=0`). A/B `SWARMLLM_SHARE_OUTPUT_HEAD=0`.

## A part of a recurrent model keeps its flows' room where its processor already waits (2026-12-02, FUTURE_WORK #530)

**The rule**: a PART of a recurrent model (Qwen 3.5 family; a whole copy never flows) is priced the room its flowing
trees hold on its recurrent layers — five states and a 96-row store a layer (`layers::flow_room_reserved`, from
`gguf_meta::recurrent_state_and_row_bytes`; `KvLayout::price` with `Holding::Part`) — and `split_for_card` plans its
card layers with and without that room. `process_pool::card_layers_beside_the_flows_room` keeps the reserved plan only
where the unreserved one already leaves layers on the processor, the room moves at most a quarter as many again, and
some layer stays on the card. Admission's footprint never adds it (a part wholly on its card is never pushed onto its
processor for it), and neither does the block drafter's weighing. A/B `SWARMLLM_FLOW_ROOM_AT_LOAD=0`.

**What it replaced**: no placement priced a recurrent layer's states at all (`KvLayout` keeps attention caches only),
so a flow's states and rows came out of what the weights left. On the 27B's far end in Australia (layers 9-64, 32 on
its 12 GB card, 23 on its processor; both ends v0.3.324, 12-02 04:05-04:50Z) every flowing forward was refused: "238
MB of KV cache already in use, budget 290 MB, this step asked 135 MB more", at 32 and 128 live rows alike — the 32-row
store's least and one net state on each of 23 card recurrent layers. A steady flow holds four to five states and its
store, ~16-19 MB a layer of the 27B, 370-440 MB; dropping one copy of a state (start A in host memory, or a settle
message) frees ~76 MB, so no lever on the copies fits that budget. The room has to come from the card's weights.

**Why the condition**: reserved everywhere (12-01, the same price), it moved the 4B rig's far end from 3 processor
layers to 7 and its replies took 27.7-32.3 s against 13.9-15.8 s: on a far end wholly or nearly on its card, a moved
layer is a new wait on every forward. Where the processor already holds layers, each forward waits on them, and a few
more add their share: Australia's two of 23 is ~9%. A part the reservation would leave nothing on its card is never
handed a flowing tree, so the room is not bought with its last card layer.

**Measured (12-02 05:18-05:26Z, `~/swarmllm-gate/flow530_1201/` arms gU1-gR4, main's CUDA build, Qwen3.5-4B over the
netns rig at 150 ms, B's card held to 2,602 MiB free at its load, four 160-token replies an arm, U R U R, 0 driver
events)**: unreserved B ran 16-17 of its 31 layers on its processor, reserved 18 — the mechanism fired, moving 1-2. On
this rig B's budget fits a 32-row flow either way (every arm flowed 4 of 4, no refusals), so it shows only the cost:
U 86.0 / 97.2 s, R 98.3 / 98.0 s for the four replies. The R arms sit at the slower U arm (+1.1% and +0.8% beside
it, +14% beside the faster), and the U arms differ by 13% between themselves, so four replies an arm bound the cost by
that spread and no closer. The reservation is ~24 MB a 27B layer against the 16-19 MB a steady flow was read to hold:
~5 MB of slack, half a layer of weights over Australia's card layers. The gain is the field's to show: on Australia every flow was refused without it. Field check after the
release: the far end's `processor_layers=` one or two higher, and `a tree that flowed is complete` with no `this step
asked` refusal on the 27B route.

**Prior art**: SGLang gives each draft token of a hybrid model its own state slot, sized at startup per running request
(PR #14792); llama.cpp allocates `mem_size * (1 + n_rs_seq)` state cells up front (`llama-memory-recurrent.cpp`); vLLM
sizes them per request in `MambaSpec` pages. All reserve up front and hold every layer on one device, so what the room
costs in LAYERS is ours to weigh. Tests `the_flows_room_is_kept_only_where_the_processor_already_waits`,
`a_part_of_a_recurrent_model_leaves_its_flows_room_on_the_card`, `a_part_is_priced_its_flows_room_and_a_whole_copy_none`.

## A flow's step the card had no room for is refused for room, and the worker keeps its card (2026-12-02, FUTURE_WORK #530)

**What it replaced.** A card's out-of-memory inside a forward is fatal to its worker (`worker_ipc::worker_error_is_fatal`):
the daemon recycles the worker and pins the model to the processor for a doubling hold (`CpuPins`, 120 s first). For a
load that cannot fit, that is right — the respawn would fail the same way. For a FLOW's step it is not: the step's
caches are put back where it began (`executor::put_back_where_the_step_began`), the memory that ran out went with the
flow's rows and states, and the flow's requester already answers "no room": it finishes the reply in tree rounds and
halves the rows its run's next flows keep ahead of the walk (`dsd_flow::note_flow_refused_for_room`). The 27B's far
end in Australia ran out inside its output head 87 forwards into a flow, twice (2026-11-30 18:34Z; 2026-12-02
13:54:51Z, `~/swarmllm-gate/split27i_1202/` arm N): `Forward speculative verify (pre-embedded): … output_proj:
DriverError(CUDA_ERROR_OUT_OF_MEMORY)`. Its 55 layers reloaded with `card_layers: 0` and the next reply read 1.78 tok/s,
against 4.3-9.3 for the n-gram loop's replies with the far part on its card.

**What it is now.** `SplitModel::a_flows_step_without_room`, on every error path of `forward_inner_unpaced` (the one
forward both verify entry points pass): the card's out-of-memory (`permanent_gpu_failure` → `OutOfMemory`) in a
forward with `flow_walk` set, on a card, its caches holding as many positions as before
(`KvCacheStore::positions_in_place`, as `worth_running_again` reads them) becomes `LocalMemoryUnavailable` with
`error::NO_ROOM_TO_CONTINUE` — the words this executor's own budget writes when it sees the step coming — and the card's
state (`kv_budget::what_the_card_held`: the driver's free, the total, the worker's caches, graphs and pool apart). It
runs after the rerun (`worth_running_again`), never instead of it. The words carry nothing the fatal reading matches,
and survive `handle_forward`'s flattening and the wire: `reclassify_flattened_error` reads `Service unavailable: ` back
and `refused_room_to_continue` holds (test `a_flows_refusal_for_room_narrows_the_flow_and_recycles_no_worker`).
**Verified on the card** (2026-12-02 15:05Z, `~/swarmllm-gate/split27j_1202/` arm F, fault switch
`SWARMLLM_FAULT_FLOW_OUT_OF_MEMORY_AT=10`, the 27B over this laptop and Australia): the DIAG line with the card's
clause (`3190 MB free of 8191 MB; … caches 189 MB, its graphs 32 MB, its pool keeping 44 MB`), the reply finished in
tree rounds, no fatal line and no pin, the next two replies on the card at 4.55 and 6.87 tok/s. **And the reply is
right, not only finished** (20:04-20:22Z, `~/swarmllm-gate/split27o_1202/`, main `3f3876219`, each reply's text kept,
greedy, the pace choice off so every reply flows): the faulted reply (refused for room at its 10th flowing step,
finished in tree rounds) is word for word the control arm's, as is the code reply; the prose reply after it parts at
character 300 ("subway turnstile" / "subway station") — after the fault that arm's replies took the loop while the
control's flowed, and different forward widths part greedy text at a near tie. A cache put back wrong would not
write the control's 48 tokens.

**What a change must keep.** Only a flow's step: a flow is the one forward whose requester asks for less on a refusal
(every other check fails its reply, and on a worker that kept its card would fail the next the same way — survey of
the callers, 2026-12-02: DSD chains, n-gram-only chains, the local n-gram loop, SWIFT). Never where the caches moved or
were lost (the conversation is gone whatever answers). Test `only_a_flows_step_the_card_had_no_room_for_is_refused_for_room`.
A/B `SWARMLLM_FLOW_OUT_OF_MEMORY=fatal`.

**Prior art**: llama.cpp's server answers a decode with no KV room by halving its batch and trying again, resetting it
on success, and fails only the slots at a batch of one — never the process (`server.cpp`, "retrying with smaller
batch", PRs #6637 and #13746); fairseq's trainer catches an out-of-memory in one step and goes on ("attempting to
recover from OOM"); PyTorch's out-of-memory message names the card's total and free, what the allocator holds and what
it keeps reserved but unused — the figures `what_the_card_held` sends. **Since 2026-12-04 the pool's whole holding, its in-use part (the
caches and the saved prompts on the card named) and what the card holds outside the pool and the graphs are sent
too** (`kv_budget::CardThen`): the 27B's far end in Australia ran out with 69 MB free beside 1,310 MB idle in its pool
(FUTURE_WORK #367 (d)'s field read), and the old clause could not say whether that idle memory was pieces the trim
cannot give back or the room another program had taken. PyTorch's message names fragmentation where the reserved part
is large and points to `expandable_segments`.

## A flow's rollback copy is taken after the walk, so a recurrent layer holds the walk's pair once (2026-12-03, FUTURE_WORK #530)

**What it replaced.** A flowing forward of a recurrent layer took its rollback copy (`SsmState::flow_begun`, a clone
of the flow sharing its tensors) as it BEGAN, then moved the walk's checkpoint (`FlowRows::advance_to`), making a new
pair — the anchor and the state before it — while the copy still held the old one. Through every forward a layer held
the tree's start, the pair and the copy's pair: five states where the walk moved two rows, the figure
`FLOW_STATES_RESERVED` names, and the claim (`bytes_a_flowing_forward_may_add`) asked for the new pair less what only
the last copy held. On Australia's RTX 3060 (the 27B's far end, v0.3.326, 2026-12-03 03:39Z) that was one state too
many at 32 live rows: "339 MB of KV cache already in use, budget 346 MB, this step asked 43 MB more" — 43 MB is one
state over its ~30 recurrent card layers — and the run held off the flow.

**What it is now.** `SsmState::advance_walk` is the one place a forward's first advance runs (the ordinary forward
and `stage_flowing_level` alike): where `qwen35::rollback_after_the_walk` and no capture is under way, it lets the
copy go, advances with `Freeing::AsItGoes` — the state before the anchor dropped before the replays (neither reads
it), the anchor dropped once the state before the walk's row is made — so each new state is made into the memory an
old one gave back, then takes the copy again, of the flow ADVANCED. The free list is recomputed after the advance
(`FlowRows::note_begun`): no copy holds the rows the walk left, so this forward's rows may go there. A put-back
(`put_back_where_the_step_began`) restores the advanced flow without the forward's rows; a rerun's advance moves
nothing and its rows read the same bits (`a_flows_new_rows_go_where_the_walk_left_old_ones` puts every forward back
and reads it again). A failure between the replays leaves an anchor on the walk's line — the state before the walk's
row IS the anchor of the row before it — with `before_known` false, so no cut goes to the state before the anchor
(`state_at`, `rebase_onto`) until an advance succeeds. The claim reads the walk (`WalkAt`, the row and the tree's
base the layers read, from `flow_walk` and `draft_tree`): `FlowRows::bytes_the_walk_adds` — a state for each row of
the first advance's reach up to two, less the anchor's and the state before it where nothing else holds them (the
state before it only with two starts: a rebase makes it a start), plus a pair where the walk stands on one of the
forward's own rows (the advance after its rows, `Freeing::Never`: the copy holds what it replaces). A walk that moves
nothing into a store with room claims nothing.

**What a change must keep.** Nothing is freed inside a capture (gotcha #1165): the staging, outside it, is where a
captured forward's walk moves, and `advance_walk` keeps the old order whenever `capturing`. The claim is never under
what a forward adds (the 11-22 security finding): `a_flowing_trees_rows_are_their_lines_read_alone` checks a forward's
growth against its claim, a walk onto its own row included — the case the first draft under-claimed by a pair.
Test `a_walk_that_moves_lets_the_pair_it_replaced_go` (red under the old order: "the pair the walk left is still
held"). A/B `SWARMLLM_FLOW_ROLLBACK=before-walk`.

**Prior art**: llama.cpp's recurrent memory allocates its rollback snapshots up front, one per token a rollback may
undo (`llama-memory-recurrent.cpp`, `n_rows = mem_size * (1 + n_rs_seq)`, "partial rollback via per-token snapshot
index") — it keeps only what a rollback can return to; an undo log (ARIES) records the state a rollback returns to,
never work already committed. The walk's advance is the committed part: every row it replays was read by an earlier
forward and the reply stands on it.

## A worker serves any run inside a range it loaded (2026-11-13, FUTURE_WORK #449)

### What it replaced

A worker keyed its loaded copies by the exact `(start, end, tp_rank, tp_size)`
and ran every layer a copy held: the layer loop had no offset, and the token
table and output head were fixed at load. So a computer with a model loaded
WHOLE that a split planned `[0..25)` read those 25 layers from disk again and
held them twice — report #021 (19 of 48 layers, ~3.4 GB of a 14B), and the
2026-11-13 real-link run of #3 (j1): the Australian peer loaded `[0..25)`
beside its resident `[0..48)`, first token 4.4-4.6 s against 0.4-0.6 s for the
hand-off it replaced. The planner was right to charge it as a cold load
(`layers_added_by` credited only an exact or strictly-subsumed range), which is
why no split of computers that each hold a model whole ever looked cheaper than
a hand-off — and load spreading (each computer running as little as it can)
needs a computer to serve any slice of what it holds.

### Prior art

Petals (`petals/server/handler.py`, read 2026-11-13): a server keeps one
backend per hosted block, a request names the blocks it wants as a chain of
ids, `_check_uids` refuses any it does not host, and `rpc_inference` runs
exactly those (`requested_backends`) with an attention cache allocated for them
alone (`_allocate_cache(requested_backends, …)`) — never a reload. Taken: a run
inside a loaded range is served from it, with a cache of its own sized by its
own layers.

### The design: a view, not an offset

The alternative — teach every forward an offset into its instance — touches
every path keyed by a range: the KV store (`"{model_key}\0{request}"`), the
prefix cache's chains, admission's layer count, the decode graphs (a captured
step replays the WHOLE loop), the masks. A view is a `SplitModel` over exactly
`[a..b)` (`split::view::view_of`): the layer clones are shallow (candle's
tensors and quantized matrices are `Arc`s), the token table is taken only where
`a == 0`, norm, head and suppressed logits only where `b == total`, and it
keeps its own `kv_model_key` (`"{a}-{b}-{total}"`), decode graph, masks and
prompt room — so every one of those paths runs it unchanged. The vocabulary
and tokenizer became `Arc`s for the same reason. No guess head, block drafter,
drafter head or stand-in prior: each belongs to a whole model or a first
segment loaded beside the head's part.

- **One budget.** A view keeps its parent's `kv_budget_bytes` and
  `host_kv_budget_bytes`: `claim_room` weighs the whole store's allocation in a
  home against the budget, every model's conversations included, so a view adds
  no room it does not have. Its `KvGrowth` is the loader's own price
  (`KvLayout`, now kept on `SplitModel`), per run of the parent's device
  placement — card-held layers to the main budget, processor-held to the host's.
- **Table and head as the parent has them.** A first refusal (no view where the
  parent lacked a table or head the run would need) was dropped: a load of the
  same run from the same disk would lack them too (`shard::compute_first_last`),
  and the daemon — which counts the run served without a load — must agree with
  the worker.
- **Always from a root.** A view is built only from an instance that LOADED its
  weights (`viewed_from() == None`) and records that range; `drop_views_of`
  removes every view of a range when the daemon unloads it or a larger load
  supersedes it, so no view keeps weights the daemon has released.
- **Refused**: tensor parallelism (a rank's weights are cut, and the daemon
  never charged a tp range by its tp anyway), and a model whose layers read
  another layer's cache or take per-layer inputs from the tokens (Gemma 4
  E2B/E4B — `runs_only_whole`, so no split names a part of it).

### The daemon and the planner

`WorkerHandle::serves_segment` — exact, or inside a charged range while
`elastic_spans_on()` — replaced the exact `segment_is_charged` at all eleven
production sites (spawn, growth both ways, `forward_would_load`,
`forward_replaces_the_worker`, the guest fit, `holds_range` / `holds_segment`,
`peer_load_refusal`): a contained run is charged nothing and never retires a
worker.

**What the daemon did not charge is never loaded** (hardening, same day). As
first pushed, a run asked for before its charged copy had loaded was read from
disk on its own, on the reasoning that it sat inside memory the copy's charge
held and the copy's later load would drop it. That held for ONE run. Runs that
overlap without one containing another — `[0..20)`, then `[10..30)` inside a
charged `[0..48)` that no forward had loaded — each loaded beside the other, and
together could pass the charge. So a forward for a contained run carries the
charged range it is counted against (`IpcForward::served_from`, the narrowest
from `WorkerHandle::serving_range`; never for tensor parallelism), and
`ensure_model_loaded` serves it from a loaded copy if one holds it, else loads
THAT range (charged) and serves the run from it, else refuses with
`ServiceUnavailable` — a run whose copy cannot be cut. An older daemon sends no
`served_from` (serde default), and the worker behaves as before.

**A charged range that could not be read serves nothing (2026-12-26, FUTURE_WORK #784).** A charge is taken when a range is asked for, and a part can leave
the disk before it is read. On the real network, v0.3.362: a question for Qwen3.6 35B was planned over six computers, Belgium with `[21..30)`; 19 s later its disk
took back the part with layer 29. Its load failed on `blk.29.attn_norm.weight` ("a missing region"), and the next question, planned right as `[21..29)`, failed
on the same tensor: `serving_range` counted the run against the charged `[21..30)`, so the worker went back to the range it could never read, for as long as the
worker lived. `WorkerHandle::note_range_cannot_be_read` (from `classify_error_of_a_run`, which every forward's and whole reply's error passes) takes the
range out of `serving_range`; charged afresh, it is tried again. A worker with nothing it could read is replaced in `grow_worker`, not grown beside a charge
for nothing. Prior art: Go's `singleflight` and tokio's `OnceCell` keep no failed initialisation. Test `a_range_that_could_not_be_read_serves_no_run_inside_it`.
Its charge goes with it: `RangeCharge::gives_way_to` is the one answer to which charges a new one takes the place of (the ranges the worker drops, and those it
could not read), asked by the discount an admission is given and by the release after it. As first written the range was admitted a second time and recorded once,
so each try left its price in the pool, more than any worker's leaving gave back (found in review before it was pushed, 2026-12-27). The spawn's own range is
recorded at no cost, its memory in the worker's base: it is tried again as it stands (`tried_again_for_nothing`). `ranges_held_by` and `hosts_whole_model` leave
an unread range out: charged is not held. Test `a_range_that_could_not_be_read_is_paid_for_once`.
The asking half: `docs/invariants/scheduling.md` § "A plan is checked again after a wait".

**A tensor-parallel share is charged as itself** (review, same day). As
first pushed, `serves_segment` took no shape, so a tensor-parallel forward for
`[c..d)` inside a charged `[a..b)` was handed the worker uncharged — while the
worker, which never makes a view of a rank's share (it holds a slice of every
matrix, not the copy's weights), read `(c, d, rank, size)` from disk. Before
#449 that forward was charged as growth. `process_pool::RunShape` (`Plain` /
`TensorParallel`) is now a REQUIRED argument of `serves_segment` /
`serving_range`, threaded from `forward_for_request` (`RunShape::of(tp_meta)`)
through `get_or_spawn`, `get_or_spawn_once`, `grow_worker`,
`charge_additional_segment` and `charge_segment_as_split`; every other site
names `Plain` (a guest, a peer's question, the load ahead, a batch — batches
carry no tensor-parallel forward). A share charged exactly as a plain range
already was is still charged once, as before #449.

**A copy keeps at most `view::MOST_VIEWS_A_COPY` (8) views.** A view costs no
weights, but what a forward keeps per model is its own — on a card each decode
graph holds its working memory while the view lives — and the daemon charges a
view nothing, so a peer naming run after run inside a loaded range could grow
the worker without end. Past the bound, `model_worker::serve_from_a_loaded_copy`
removes the least recently used view not in use — in use meaning a
conversation holds it (`KvCacheStore::holds_a_conversation_of`: any cache entry
under its key) AND a forward ran on it within `view::VIEW_BUSY_FOR` (30 s,
`SplitModel::note_view_used` on every forward served from it); its caches stay,
keyed by its range, and it is rebuilt on its next forward — INFO "a run of
layers not in use gave its place to another"; where every one is in use, the run
is refused. **Busy, not merely held** (security review 2026-11-13): held by the
existence of a conversation alone, eight one-token conversations kept alive once
a cache TTL held every place, and every other coordinator's run inside the range
was refused and re-planned; now that takes eight runs kept busy — load any peer
can send anyway. A model instance keeps no conversation's state of its own (the
picture spans and a guess tree are set for one call only), so a view rebuilt
between two forwards loses nothing. Test:
`a_copy_keeps_a_bounded_number_of_views_and_an_idle_one_gives_way`. Prior art: vLLM records
graphs only for a fixed list of batch sizes (`cudagraph_capture_sizes`), so their
memory is bounded before the first request; NVIDIA's forum (threads 294148,
244901) — a graph's memory nodes stay with it, and destroying one does not hand
the memory back at once. Taken: a fixed bound per copy, idle views first. A
split names a few runs of a model; eight leaves room for several coordinators'
plans at once. The cost of the bound: eight runs each holding a live
conversation refuse a ninth until one ends (the finished-conversation release,
`FINISHED_CONVERSATION_AFTER`) — memory stays bounded, and the refusal is an
ordinary `ServiceUnavailable` the coordinator re-plans around. A view dropped
by a larger load or an `Unload` takes no conversation with it: its caches are
keyed by its range and the view is rebuilt on its next forward.

The planner's credit is `HeldRange::serves_slices` (`covers_without_a_load`, read
by `layers_added_by` and `bytes_added_by`): this node's ranges by the switch, a
peer's only where it advertises `features::SERVES_SLICES` (bit 42, not in
`ALL` — `advertised_features` sets it with the switch, so a node run with
`SWARMLLM_ELASTIC_SPANS=0` tells peers the truth). A peer on an older release
loads a contained run again, so it is charged as one.

### Tests

- `split::tests::views::a_view_runs_its_layers_of_the_loaded_copy` — a view's
  forward over a prompt and a step is bit-for-bit its parent's with the other
  layers skipped; another run's differs.
- `split::tests::views::a_view_is_only_a_run_inside_a_model_that_may_be_cut` —
  the range itself, a run outside it and an empty run are refused, and a layer
  with `kv_source` refuses every view.
- `model_worker::…::a_run_inside_a_loaded_range_is_served_from_it_and_goes_with_it`
  — in a data directory with no model (a load fails): served, sharing the
  parent's weights, a view inside a view is still the root's, tp and a run
  reaching outside load (and fail), and `drop_views_of` empties the map.
- `model_worker::…::a_copy_keeps_a_bounded_number_of_views_and_an_idle_one_gives_way`
  — all nine runs inside a 4-layer copy: the ninth evicts the oldest; with every
  view but one holding a conversation, that one goes though older ones stand;
  with all in use the run is refused and nothing moves.
- `model_worker::…::a_run_counted_against_a_loaded_range_is_never_loaded_on_its_own`
  — `served_from` is served from the copy; a copy whose layer lends its cache is
  REFUSED (`ServiceUnavailable`), not read from disk; a `served_from` that does
  not hold the run is an `Internal` error.
- `process_pool::…::a_run_inside_a_charged_range_is_served_without_a_charge`
  and `layers_added_by_mirrors_what_the_worker_loads` (its `serves_slices`
  block) — the daemon charges nothing for a contained run, and charges a
  tensor-parallel share inside one as itself (never `served_from`);
  `a_loaded_drafter_is_asked_about_its_own_range` — a guest's run inside its
  loaded range fits (no growth), a range it would grow into still does not.
- `scheduler::tests::a_run_inside_a_peers_loaded_range_costs_no_load_where_it_serves_slices`
  — through `gather_candidates`: with the peer's bit, `[0..25)` of its resident
  `[0..48)` adds 0 layers and 0 ms of cold load; without it 25 and > 0.

**Rig, 2026-11-13** (`RIG_NETNS=1 examples/split_rig.sh slices target/debug/swarmllm`,
TinyLlama, both nodes on the processor): B ran its own request whole, then A's
split gave B `[12..22)` — B logged "serving a run of layers from the copy already
loaded … layers=[12..22) from_resident=[0..22)" and no load; route `distributed`,
2 segments, the reply B's own word for word. Control `ENV_B=SWARMLLM_ELASTIC_SPANS=0`:
no view, `Model loaded … layers="[12..22)" load_ms=445` beside the whole copy, the
same reply.

### What a change must keep

- A view never outlives the copy it shares weights with.
- The worker's rule (`ensure_model_loaded`), the daemon's (`serves_segment`)
  and the advertisement (`SERVES_SLICES`) read the ONE switch; a refusal the
  worker adds must be one the daemon also makes, or the daemon charges nothing
  for a run the worker then loads.
- A peer's contained run is credited only on its bit.
- The worker loads only what the daemon charged: a contained run is served from
  its charged range or refused, never loaded on its own; a tensor-parallel share
  is charged as itself.
- A copy's views are bounded, and a view a conversation is using is never the
  one that goes.

### Residual

A view's prompt-cache entries are its own (keyed by its range): a conversation a
split stored under `[0..25)` is not found by a later whole-model request on the
same copy, as it was not before. Tensor-parallel ranges still load as
themselves.

### A slice asked for on its own (2026-12-18, FUTURE_WORK #574)

A view runs on the devices its copy was loaded to, and a copy's card share sits
at its front (or its end, `processor_run_first`). A split that gives this node
a model's first layers asks the copy's holder for a slice past them, exactly the
layers its card does NOT hold: AU's 27B copy `[0..63)` kept 41 layers on its
card, the slice `[21..63)` ran 20 there and 22 on its processor, 196-239 ms a
round; loaded fresh, 39 of its 43 layers on the card, the same slice ran 61-82
ms (2026-12-10, 2026-12-16). So a coordinator may ASK for the slice loaded on
its own (`LayerForward::fresh_slice`, trailer `0x17`, `features::FRESH_SLICE`),
and `ModelProcessPool::give_way_to_a_fresh_slice` honours it by retiring the
worker so the spawn loads exactly the range — only where:

- the forward begins a pass (`starts_a_pass`), so no request's cache goes with
  the copy, and is no tensor-parallel share;
- the copy has layers off the card (`WorkerHandle::view_has_layers_off_the_card`)
  — a copy wholly on the card already gives the slice the card;
- nothing but this request uses the worker, checked again under the spawn lock,
  as every retirement is (#93, #481 (5));
- the slice would load WHOLLY on the card with the worker's memory back
  (`replacement_fits_the_card_as_it_stands`), and the spawn would be admitted
  in its place (`a_fresh_spawn_fits_in_place_of_the_worker`);
- the model's worker was not replaced for such an ask within
  `FRESH_SLICE_GIVE_WAY_EVERY` (10 min), whoever asked — a coordinator's own
  hold covers only its asks, and two wanting different cuts of one copy (or
  one asking in bad faith) would have the copy dropped and read again turn
  after turn (design debate 2026-12-18);
- the worker is idle as its capability offers to give way (past
  `GIVES_WAY_AFTER_IDLE_SECS`, `gives_way`'s floor) and the OWNER has not used
  it within `CONVERSATION_GAP_SECS` (`WorkerHandle::idle_enough_for_a_fresh_slice`)
  — a security review of 2026-12-18 found the check was only "nothing in
  flight", so any peer could unload a copy the owner had used a minute before,
  once per 10 min per model: the lowest eviction bar in the pool, and remote.

Otherwise the view is served and the answer says so (`LayersFrom::Copy`). The
worker's other ranges go with it, as for the growth's step-aside (#461). Prior
art: Petals tears a span down and loads the new one from scratch when the
swarm's throughput would rise (`block_selection.py::should_choose_other_blocks`);
Ollama unloads a runner that `needsReload` (`server/sched.go`). Test
`a_fresh_slice_ask_replaces_an_idle_copy_only_where_the_view_leaves_the_card`;
A/B `SWARMLLM_FRESH_SLICE=0`.

**The coordinator half** (2026-12-18, design debate of the same day, Fable and
Opus drafts, Opus judge):

- **The planner prices it, one mode per peer per search.** A peer offering a
  fresh slice (`NodeCandidate::fresh_slice_offered`: the bit, an idle worker by
  its own `gives_way`, a copy serving slices wider than its card —
  `scheduler::offers_a_fresh_slice`) is priced once more as
  `NodeCandidate::fresh_arm`: its copies serve no slices, its bound is its card
  at every rung, its decode is at the priors (a measured figure was measured on
  the copy's placement). `parallax::route_each_slice_mode` runs the search once
  with views and once per such peer (`MOST_FRESH_ARMS`, 2), keeping a fresh plan
  only where it gives the peer exactly one run strictly inside its copy, is not
  led by its head, and saves more than a third of the peer's own compute
  (`FRESH_ARM_QUALITY` 0.75, Petals' `balance_quality`). Never per piece: the
  search prices a run piece by piece and a piece does not know where its run
  ends, so a per-piece cheaper-of-two priced runs half view, half fresh — runs
  the peer can never be given. The card bound moves the cut until the slice
  fits. The chosen segment is marked (`PipelineSegment::fresh_slice`,
  `#[serde(skip)]`). OFF until its field A/B: `SWARMLLM_FRESH_ASK=1` asks (a peer honours
  an ask whatever the switch, so the A/B needs only the asker's).
- **The ask is set at the sender gate, never by a builder.** The attempt
  records its asks (`SharedState::asking_fresh`, taken only by
  `PipelineExecutor::execute`, dropped with the attempt);
  `pipeline_stream::as_this_peer_reads_it` sets `fresh_slice` on the forward
  that starts a pass of exactly that segment (`fresh_slice_asked`), to a peer
  that reads it, and marks the ask sent (`note_fresh_slice_sent`). A failover
  stand-in is another machine or range and is never asked; a decode step never;
  nor a later turn's pass resumed past a prompt the segment kept (#10), which
  does not start at position 0 — the fresh arm prices the prompt read whole
  (a kept prompt lives in the worker the load retires), and a view answered
  to an ask never sent declines nothing.
- **A warm peer asked fresh waits as a cold one** until it answers the model
  since the ask (`fresh_slice_unanswered`, read inside
  `LoadAllowance::for_peer`, from which every allowance is built).
- **A prompt pass with a segment asked fresh goes unchained**, once (an onward
  hop's forward is built by the hop before it, which cannot ask);
  `distributed.rs` beside `keeping_the_prompt`.

Tests: `a_slice_past_a_copys_card_share_is_asked_fresh`,
`a_copy_one_layer_off_the_card_stays_a_view` (the margin),
`a_peer_asked_fresh_is_priced_fresh_on_every_count`,
`no_fresh_slice_without_gives_way_or_the_bit`,
`only_the_pass_starting_forward_to_an_asked_segment_carries_the_ask`,
`the_gate_asks_a_peer_for_the_slice_its_attempt_asks_for`,
`a_warm_peer_asked_fresh_gets_the_load_allowance`.
- **A peer that served the view when asked is priced as views** for that
  model for 10 minutes (`SharedState::note_fresh_slice_answer`, asked in
  `pipeline::local::wait_for_result` where every peer answer arrives, on a
  `LayersFrom::Copy` answer to an attempt that asked it;
  `fresh_slice_declined_lately` is read in `offers_a_fresh_slice`) — the
  peer's own give-way hold is the same 10 minutes, and planning a fresh run
  it will decline again plans slower than the views. Test
  `a_copy_answer_holds_the_peer_off_fresh_pricing`.

Not built: speed figures kept per placement. The fresh arm prices its peer at
the priors (a figure measured on the view would price it as the view); once
the slice is loaded the peer holds exactly that range, offers no fresh arm,
and its figures price what it serves. A figure kept per placement would let a
fresh arm use a figure measured fresh — worth it only once field runs show
the priors misjudge it.

## A model loaded for another model's request is a guest (2026-09-28)

### What it replaced

The in-engine drafter (`pipeline::engine_drafter`, v0.3.212) is an ordinary
model this node holds, run by its own worker through `ModelProcessPool::draft`,
and it went through `get_or_spawn` like any request FOR that model. Admission
therefore did what it does for a tenant: refused as it stands, it reclaimed
graphics memory from every model not in use and idle past
`VRAM_MAKE_ROOM_MIN_IDLE_SECS` (5 s). Between two chat turns the TARGET's own
segment worker is exactly that — its conversation released, idle for longer than
the floor — so the drafter's load could unload the model it was about to guess
for. The target's prompt pass then reloaded its segment beside the drafter,
which now held the card, and admission placed it part-card or on the processor.
On the next turn promotion could evict the idle drafter and the drafter's load
evict the idle target again: the "two models alternating faster than they load"
case the idle floor exists for, with the floor too short to cover a chat turn.

The read-ahead (`engine_drafter::read_ahead`, spawned before the target's prompt
pass so the drafter's load overlaps it) made the cold start a race too: with
neither loaded, whichever took `spawn_lock` first took the free memory, and the
drafter usually got there first.

Found by reading the path before a default flip, not by a failure on the WAN
bench: that run's target segment was warm and the card had room for both.

### Research

vLLM hit the static form: the draft model's weights were missing from its
memory profiler, so it went out of memory once the KV cache had taken the
remainder (vllm-project/vllm#14067); its fix plans draft and target memory
together, up front, and llama.cpp's server likewise loads both at startup. A
swarm node loads models on demand and the planner prices only the target, so
there is no up-front plan to join; the drafter is made subordinate instead.

### The rule

`Tenancy::Guest` takes memory only as it stands free: `admit_to_gpu_as` and
`admit_to_cpu_as` skip the reclaim, the partial card/processor placement is not
offered (a guess is paced by its slowest layer), promotion is skipped, a worker
that would have to GROW is refused rather than grown (growth reclaims or
replaces), and neither the processor-fallback nor the RAM-refusal notice reaches
the dashboard — nobody asked for the drafter by name, and a refused drafter only
means a reply goes unguessed (`drafting_off`). The TARGET may still reclaim an
idle drafter: guest status is a property of the load, not of the model, so the
same model asked for by name is an ordinary tenant.

The ordering half is in `dsd.rs`: the read-ahead starts only when
`holds_segment` says every segment of the plan assigned to this node is already
loaded. Otherwise the first round reads the prompt, as it did before the
read-ahead existed. Two contiguous local segments that the loader merged into
one run read as "not loaded" and lose only the overlap.

**A drafter on the processor moves into free card memory (2026-12-23, #713).** "Promotion is skipped" went too far: a
promotion takes memory from others, but a drafter can also move into memory that stands FREE. One loaded while another
model filled the card stayed on the processor for as long as it was loaded (5 idle minutes), whatever the card held by
then, and `max_hostable_layers_beside_guest` answered "already loaded, nothing to leave", so no plan made it room either.
Seen on TH-AU: a 14B's split left the 1.7B on the processor; the next model, a 30B with 9 layers here and 4 GB of the card
free, guessed at 45 ms a token and its tree could not flow (`drafter_on_card=false`, `~/swarmllm-gate/n1224/moe30.out`).
Now `get_or_spawn` asks **`worker_moves_to_the_card`** for guest and tenant alike; a guest's answer is
`guest_moves_to_the_card`: placed there for want of the card, in no reply's use, keeping every layer it holds, and
`guest_fits_the_card` as its spawn asks it. A move that lands on the processor again is not repeated (`promotion_missed`).
The planner is told before anything loads: `guest_fit`, `guest_fit_beside` and `max_hostable_layers_beside_guest` count
such a drafter as one not loaded yet. A/B `SWARMLLM_DRAFTER_PROMOTION=0`. Prior art: Ollama never moves a loaded runner;
llama.cpp places its draft model once, at start. Test `a_drafter_on_the_processor_moves_to_a_card_with_room_for_it`.

### What a change must keep

- Every load names its tenancy; the parameter is required so a new caller
  cannot inherit the tenant's reclaim by omission.
- Tests: `a_guest_never_takes_the_card_from_an_idle_model`,
  `a_guest_never_takes_system_memory_from_an_idle_model` (each with the tenant
  as control), `a_guest_does_not_grow_a_worker_it_finds` — all three red with
  the guest checks removed.
- **A closed reply channel is judged in one place** (`reply_channel_closed`, 2026-09-28, gotcha #749):
  superseded by a later call under the same id → a plain error and the worker stays; otherwise evict.
  The draft wait had copied `forward_direct`'s loop, which never got #180's check, and evicted the
  healthy drafter a router retry had just started on. Test
  `a_superseded_draft_leaves_the_worker_for_the_call_that_superseded_it`, red without the check.
- Residual: a guest placed on the processor stays there until it is unloaded
  idle, even if the card frees up; promoting it would mean taking memory.
- **A guest is asked before it is chosen, and a split leaves it room**
  (2026-10-14, #275): `guest_fit` walks this ladder charging
  nothing, and the planner cuts this node's layers to what leaves the drafter
  room (`max_hostable_layers_beside_guest`). Subordinate still — the room is
  made by the PLAN, never by a reclaim. Evidence and measurements:
  `docs/invariants/scheduling.md` § "A split leaves room for the model that
  guesses for it".

**The room is weighed on the first range as its spawn charges it (2026-10-30,
#376).** Rig `bigsend` arm 6: Qwen2.5-14B [0,12) + [35,48) here, the planner left
room for the 0.5B drafter at 25 layers, the plan took all 25, and the drafter's
spawn refused the card by 23 MB (`committed_mb=5390` + `estimated_mb=966` against
6,333) — the reply ran with its drafter on the processor at half speed (3.55 /
8.39 tok/s against 6.65 / 14.98 an hour earlier, 70 MB less free at boot). The
room came from `cost_curve_of`, a MIDDLE segment's line (no token table, the
tables spread evenly), while a fresh spawn charges its first range through the
estimator with the table and its dequantized copy. `local_layers_leaving` now
walks the room down from that line's answer until `estimate_*_footprint_mb` of
the first `layers` leaves the guest's room — on the device the layers are
planned (a grown range is charged at the average, as `growth_figures` charges
it, so only a fresh first range is re-priced). llama.cpp's `common/fit.cpp`
sizes a device by the tensors each layer holds, for the same reason. Test
`room_beside_a_drafter_prices_the_first_range_as_its_spawn_does` (a 48-layer
target and a 1.7B guest: at the room the guest is admitted, one layer more it
is refused) — red with `SWARMLLM_DRAFTER_ROOM_FIRST=average`, the A/B.

**A guest on the card leaves its target the room for its conversations
(2026-11-11, field report v0.3.280).** A 12 GB RTX 3060 shared with a game
streaming client: Qwen2.5-14B's [12,48) loaded on the card, and 3 s later its
drafter, Qwen2.5-3B (2,137 MB), was admitted beside it. The 14B's worker had
1,946 MB for conversations at load; afterwards it had 0 and refused 54 prompts
in a row ("short by 144 MB"). Nothing was mis-charged — the guest's estimate was
right and the target's spawn had been charged its typical conversation cache
(`KvCharge::Typical`, `ADMISSION_KV_CONTEXT`). The gap is what a charge that is
not yet ALLOCATED protects: `compute_vram_budget` counts other programs as
`used − committed`, so a load's room is `min(free now, total − committed) −
reserve` (Ollama's `updateFreeSpace` takes the same smaller of the two). While
other programs keep the card full, free-now binds, and free-now still includes
the target's unallocated conversation room — so a guest weighed on its own
figure takes it, and the worker's own reading (`live + cached + free −
device_free_margin_bytes`) finds nothing left. The pool's reserve (≥ 512 MB)
and the worker's margin (5% of the card, ≥ 256 MB) are close to the same size,
so neither leaves a slice the other cannot spend.

A guest is now admitted on the card only where the room covers its estimate
PLUS **`ModelProcessPool::room_a_guest_leaves_mb(target)`**: the target's
typical conversation cache on the card (`vram::card_kv_mb_for` with
`KvCharge::Typical`, the figure its spawn charged), scaled by the share of its
layers the card holds; 0 with no live worker or one in system memory. The ONE
check is `guest_fits_the_card`, asked by `guest_fit` (before the drafter is
chosen, `beside` the target) and by `admit_to_gpu_as` for `Tenancy::Guest {
leaves_mb }` (the spawn), so the two answers cannot part; `draft`'s `beside` is
REQUIRED, from `DrafterSpec::guesses_for`. The guest is still CHARGED only its
own figure — the room it leaves is the target's charge already. Where the card
cannot leave it, the guest goes to system memory if that fits, else nowhere.
Prior art: vLLM loads the drafter before `determine_available_memory`, so the
target's cache is sized with the drafter already resident; llama.cpp's server
sizes both contexts at start. Neither ever lets the drafter land in memory the
target's cache was sized for — here a guest arrives later, so it must leave
what the target was promised. Tests
`a_guest_on_the_card_leaves_its_target_the_room_for_its_conversations` (one MB
short of the room: system memory and the spawn refused; at the room: the card,
charged only its own figure — red with the leave term zeroed, checked
2026-11-11) and `the_room_a_guest_leaves_is_the_targets_card_share`.

**The planner leaves the same room (2026-11-13, FUTURE_WORK #3 (j10)).** The
11-11 rule reached `guest_fit` and the spawn, not the third asker: the
planner's room beside a guest on the card (`local_layers_leaving`, through
`max_hostable_layers_beside_guest`, which `guest_fit_beside` and the drafter
room's cut both read) was still the budget less the guest's estimate. A plan cut
to it loaded the target's layers, and the guest then found the card short by
their conversation room and went to system memory — where a split's tree of
guesses cannot flow (`dsd_tree::trees_wanted`), the drafter room's whole point
(#275 (4), #3 (j1)). Now the room is also less `room_a_guest_leaves_mb` (the
target's card layers held now) and each layer the plan adds costs
`room_a_guest_leaves_per_card_layer_mb` beside its own price; the first-range
check adds `card_kv_mb_for` of the range, as the spawn will read it. On the
test's 11,000 MB card (Qwen2.5-14B, Qwen3-1.7B guest at 3,017 MB) the old figure
cut 37 layers and the guest was refused beside them; the cut is now 32, which
left the guest 13 MB (charge 6,946 + room 1,024 + guest 3,017), and 33 were 226
MB over. Test `the_room_beside_a_guest_on_the_card_is_the_one_its_own_check_admits`
(red with the three terms zeroed: the planner cut 37). Prior art as above:
Ollama's `updateFreeSpace` weighs a load with the same per-runner prediction its
fit used.

**From the rules file (moved 2026-10-02):**

**`process_pool::Tenancy` is a REQUIRED argument of `get_or_spawn`.** A `Guest`
— the split drafter, `ModelProcessPool::draft` — takes memory only as it stands
free: no reclaim, no card/processor split, no promotion, no growth, no dashboard
notice. As an ordinary load it evicted the very target it guessed for, which is
idle between turns after the 5 s floor, and the target's next prompt pass then
reloaded beside it, on the processor if the card was full. **`dsd.rs` reads
ahead only once this node's target segments are loaded** (`holds_segment`): on a
cold start the free memory is the memory those segments are about to take.

From the rules file (moved 2026-11-29):

**`process_pool::Tenancy` is a REQUIRED argument of `get_or_spawn`.** A `Guest` (the drafter, `ModelProcessPool::draft`) takes only memory that stands free: no reclaim, split, promotion, growth or notice; charged the cache of the reply it guesses for (`Tenancy::kv_charge`), not `ADMISSION_KV_CONTEXT` (#275). `dsd.rs` reads ahead only once `holds_segment`.

- **On the card it leaves its target room for its conversations**: **`guest_fits_the_card`** — its estimate plus **`room_a_guest_leaves_mb(target)`** — is the ONE check, asked by `guest_fit` and the spawn (`Tenancy::Guest { leaves_mb }`); `draft`'s `beside` is REQUIRED. The planner leaves the same (`room_a_guest_leaves_per_card_layer_mb` per added layer, #3 (j10)).



## A card that stalls is given less work (2026-09-28)

**What it replaced.** Nothing watched what the card did. Admission on the card was the slot
count (`batch_generate_max_slots`, default 8) and the KV budget; #122's fix (v0.3.208) let an
8 GB card with an 8B take six short chats instead of three, verified by counting refusals.
`split::kv_budget` already recorded that on WSL2 and Windows the driver answers an
over-commitment with host-backed memory rather than an error, so the model keeps answering
while decode crawls — "the accounting is the only guard there is".

**What it was measured at.** The live node, 2026-09-28 (RTX 3070 Laptop 8 GB that also drives
a 320 Hz desktop, hardware GPU scheduling on, WSL2, driver 616.92, Llama-3.1-8B Q4_K_M), from
`node.log` alone: the device calls between the prefix-cache lookup and slot registration took
**< 0.1 s every time from 2026-09-17 to 09-28 morning** (a handful at 0.1-2 s), then **2-60 s,
34 times in ~90 minutes** of 2-8 simultaneous chats. Every running chat froze for as long —
the worker is one loop, admission runs inline before the tick — and per-chat speed fell to
2-7 tok/s against 50 alone. The hour ended with a hard hang of the whole PC (gotcha #754). Why
the card stalled is NOT known (host paging, contention with the compositor — nvlddmkm FECS
exceptions recur on heavy-GPU days —, the laptop, or v0.3.212 itself); the guard does not
need it.

**The rule.** `inference::card_pace::CardPace`, one per worker: a device-bound step (the
admission section of `try_register_generate_slot`, after the model load and before the
network-bound remote prefix probe; each `step_decode_pool` tick) of ≥ `STALL` = 2 s on a model
that runs entirely on the card (`SplitModel::runs_entirely_on_card`) sets the ceiling to
`max(1, running / 2)` if that is lower; one more is allowed after each `HOLD` = 60 s without a
stall, back to capacity. The first `WARM_STEPS` = 16 card steps of a worker never count.
Past a LOWERED ceiling, `Generate` is refused with `LocalMemoryUnavailable` BEFORE the
batched/sequential choice; at capacity the pace refuses nothing — a full table's extra request
falls through as it always did, and a refusal saying the card stalled would be untrue. The constants are Windows' own: `TdrDelay` 2 s ("the number of
seconds that the GPU can delay the preempt request from the GPU scheduler") and
`TdrLimitTime` 60 s (learn.microsoft.com, "TDR registry keys"). The shape is congestion
control on concurrency — Netflix `concurrency-limits`, Envoy adaptive concurrency — reduced to
AIMD on one unambiguous signal.

**What a change must keep.**
- **Processor steps never count** — a CPU tick legitimately takes seconds (gotcha #191), and a
  card/processor split is excluded for the same reason.
- **The gate precedes the path choice.** A request the full table turns away falls through to
  `handle_generate` and runs on the card; a gate on the table alone caps nothing.
- **Never below one**, so the owner is never locked out of their own card.
- **The refusal must not read as fatal** (`worker_ipc::worker_error_is_fatal`): the pool would
  kill a healthy worker. `the_refusal_is_never_mistaken_for_a_broken_worker`.
- **Refuse, never queue inside the loop**: a wait there stalls every running chat (the #122
  "still open" note says the same about queueing).

**Not covered** (`docs/FUTURE_WORK.md` #146): segment forwards of split pipelines are neither
timed nor refused — refusing one mid-request kills that request, so only a prompt pass could be
refused; `handle_generate`'s per-token forwards are not timed; the daemon does not advertise a
tripped card to peers. **Measured on a card: not yet** — that is a stress test, and follows
`memory/feedback_research_before_stress_tests.md`.

**From the rules file (moved 2026-10-02):**

**Memory arithmetic is not a limit on what the CARD can do.** Every admission
gate on the card was arithmetic (slot count, KV budget), and on WSL2/Windows the
driver hands out host memory instead of failing — so a worker kept admitting
chats while its card stalled 2-60 s per step, for an hour, until the PC hung
(gotcha #754, #146). **`inference::card_pace::CardPace` is the one answer to "may
this worker start another generation on its card now"**: a device-bound step of
≥ 2 s (Windows' `TdrDelay`) on an all-card model halves the ceiling, one comes
back per quiet minute, never below one. The gate sits in the `Generate` arm
BEFORE the batched/sequential choice — a full table falls through to
`handle_generate`, which runs on the card anyway, so lowering the slot count caps
nothing. A new device-bound step on the worker loop is timed into it; a new
generation path is gated by it. Refusal = `LocalMemoryUnavailable` (the busy 503
the router re-plans). A/B: `SWARMLLM_CARD_PACE=0`.

## A hot computer's own work is slowed, never refused (2026-11-11, #440 step 4)

**What it replaced.** Once the heat guard (`daemon::host_heat`) held back, work for other computers
stopped (steps 2-3), but the owner's own chats ran at full power: a long reply kept the card at its
target temperature for as long as it ran. Refusing the owner is not an option (it is their computer,
and they asked), so the lever is TIME. The one earlier lever tried was WIDTH — half the processor's
threads while the package was hot — and it measured nothing (`FUTURE_WORK_ARCHIVE.md` § "Thermal
throttling had no measurable effect", 2026-08-10): the kernels are bandwidth-bound, so fewer threads
finished in nearly the same time at nearly the same power.

**Prior art.** BOINC's processor throttle runs work for a fraction of each second and suspends it for
the rest (it never throttles graphics work, which it can only suspend). A frame-rate cap paces a
card's work with gaps between frames, and lowers its power for it (AMD's Frame Rate Target Control,
measured at the wall). Taken: a duty cycle. Not taken: a fixed window — a step here lasts 2 ms to
seconds, so a fixed 1 s window would pause in the middle of nothing or never; a pause PROPORTIONAL to
the step keeps each step's share of the time whatever its length.

**How it works.** `pace::Step` opens at each forward entry point and ends after it; only the outermost
on a thread pauses, so a batch of one (which runs through `forward`) or a block drafter's draft
(inside a reply's round) pauses once. On a card the step synchronizes first: a launch returns at once,
and the time that matters is the card's. The pause is `HOT_PAUSE_PERMILLE` (1000 = as long as the
step: half the duty cycle) of the step, capped at 5 s (a long prompt read in one processor forward is
paced only so far: the first word is not held back past it), slept in 50 ms slices so a cancel lands
within one. A pause under 2 ms is carried into the next step and an overshoot credited back, so the
cycle holds on average however coarse the timer. Proportional pauses keep the RATIOS the speculation
controllers price steps by (a check against a plain step), so they choose as they would cool.

**Two things a change must keep.**
- **A step's timer leaves the pauses out.** `CardPace` reads a device-bound step of 2 s as a stall
  and halves what the card may run; a paused tick read whole would trip it. `pace::Stopwatch`
  subtracts the process's pauses (`paused_total`) from the section it times; the decode tick uses it.
- **Told once per change, and again to whoever missed it.** The health round calls
  `ModelProcessPool::pace_steps` every 30 s; it sends `DaemonMsg::Pace` only to workers whose
  `told_pace` differs (the bounded fan-out, `notify_workers`), so a steady pace sends nothing, and a
  worker spawned while it changed or whose writer was busy is told the next round. A spawn starts at
  the current pace (`pace::WORKER_PACE_ENV`); the worker's reader task applies a pace at once, like a
  cancel, so a worker in the middle of a long reply is paced from its next step.

**What it was measured at.** One rig node, TinyLlama 1.1B whole on the processor, the same greedy
160-token reply three times per arm, the heat faked by file (`SWARMLLM_FAULT_HOST_HEAT=file:`), the
worker's processor time read from `/proc/<pid>/stat` (2026-11-11): cool 17.9-18.5 tok/s at 4.07 cores;
hot 8.8-8.9 tok/s at 2.03-2.04 cores; cool again 17.0-18.3 at 4.01-4.09. A reply cost the same
35-37 processor seconds in every arm — the work is the same, spread over twice the time, so the
average draw halves — and its text was identical.

**On a card, the pause is slept in pieces of 250 ms (`pace::PAUSE_PIECE`), never after every step**
(#440 step 4 (a), 2026-11-11). A throwaway node, Llama-3.1-8B Q4_K_M whole on this laptop's RTX 3070
Laptop (power-capped ~95 W), the same greedy 256-token reply three times an arm, `nvidia-smi` every
500 ms, arms alternating in ONE binary (`SWARMLLM_PACE_PAUSE_FROM_MS`), safety kit on, 0 driver
events. First run: cool 94-95 W at 60 tok/s, 95% busy, 1150 MHz; paused after every step (each decode
step ~16 ms, its pause as long) 82 W at 30-32 tok/s, 47% busy — **at 1600 MHz**. Half the work, 13%
less power: the card's power limit is an AVERAGE, and gaps of 16 ms let it boost the clock instead of
resting (NVIDIA's TensorRT measurement guide: "the gaps cause the GPU to consume less power on
average, so the clock is throttled less"). Second run, ABBA over the piece: per step 82.5 / 82.9 W,
250 ms 67.5 / 67.8 W, 1000 ms 66.2 / 66.7 W, cool 94.7 / 94.6 W; every arm hot at 30-35 tok/s, the
hottest reading 76 °C per step against 72 °C in pieces (arms of ~25 s, so not settled). 250 ms keeps
almost all of 1000 ms's saving with a quarter of its gaps in the stream. The measured replies were
identical in every arm (each node's FIRST reply differed in cool arms too — its n-gram checks' batch
shape, gotcha index "a speed A/B on ONE greedy prompt can compare two REPLIES"). Prior art for the
piece: BOINC's throttle runs and suspends work in seconds (5 s of every 10 at 50%). Not taken: 1 s —
no saving over 250 ms here, and the stream would arrive in second-long bursts. **Time the thread
rested since its last step pays what it owes** (`pace::after_rest`), so a piece owed at the end of
one reply never lands on the next one's first word. A pause in pieces lands in ONE timed step in
~15; the speculation controllers read it as one slow check and hold it back (`CheckCost::record`),
and the plain step is a median. A/B `SWARMLLM_PACE_PAUSE_FROM_MS=2` (after every step).

**Not paced.** A worker's idle-time work (graph recording, refits), and the old single-model setting
(`inference.model_path`, llama.cpp in the daemon).

**Not run at all while paced: the guess head's guesses ahead** (2026-11-11, `pace::work_ahead_may_run`,
asked first by `model_worker`'s `guess_ahead`). That work (#425 (f), `extend_ahead`) runs only while a
far check is out — exactly when the device would otherwise rest — and no reply waits for it: the next
draft is made fresh where nothing was grown. Pacing it would still keep the device busy in those gaps;
skipping it gives them back. Test `work_ahead_waits_while_the_computer_is_paced`.

**Tests** (each fails with its part switched off): `pace::tests::*` — a hot step pauses as long as
itself, a cool one never pauses or synchronizes, only the outermost pauses, an early return leaves the
next step outermost, a cancel cuts the pause, short pauses are carried, the stopwatch leaves pauses
out, the spawn pace is read and bounded; `a_pace_is_told_to_each_worker_once_and_again_when_it_changes`.

From the rules file (moved 2026-11-29):

**`inference::pace::Step`** is the one place a worker's work is paced, opened at the top of each forward entry point (`SplitModel::forward_inner_impl`, `forward_batch`, `forward_tp_phase`, `BlockDrafter::draft`, `MtpGuesses::guesses`); only the OUTERMOST on a thread pauses. While the daemon holds back for heat (`host_heat_hold_now` → `ModelProcessPool::pace_steps` → `DaemonMsg::Pace`; a spawn starts at `pace::WORKER_PACE_ENV`) it synchronizes the device and owes `HOT_PAUSE_PERMILLE` of the step (≤ 5 s, 50 ms slices a cancel cuts), **slept in pieces of `PAUSE_PIECE` (250 ms), never after every step** (A/B `SWARMLLM_PACE_PAUSE_FROM_MS=2`); rest between steps pays what is owed (`after_rest`). A new entry point opens a `Step`; work no reply waits for does not run while paced (`pace::work_ahead_may_run`). **A timer judging a step's length reads `pace::Stopwatch::worked()`** (`CardPace`'s decode tick does). Never fewer threads.


## A card's memory pool keeps what the worker frees (2026-09-28)

**What it replaced.** cudarc allocates every candle buffer with `cuMemAllocAsync` from the
device's current memory pool and frees into it, and nothing in cudarc, candle or this repo set
the pool's release threshold — so it was the driver default, ZERO: "all unused memory in the
pool is released back to the OS during every synchronization operation" (NVIDIA, "Using the
CUDA Stream-Ordered Memory Allocator", part 1). The worker synchronizes at every admission
(#121's budget reading) and at every token's logits copy, so every admission's buffers, every
prefix snapshot and every token's ~650 temporaries went back to the driver and were fetched
fresh. On WSL2 a fresh fetch crosses the host's GPU channel, and on the dev machine that cost
grew ~1000× over two days of Windows uptime (the same first snapshot copy: 0.007 s at ~8 h,
8.8 s at ~49 h — `docs/FUTURE_WORK.md` #146 deep dive, gotcha #755) until a worker admitting
several chats stalled 2-60 s per admission and the PC hung (#754).

**Research.** PyTorch's `cudaMallocAsync` backend sets the threshold to `UINT64_MAX`; RAPIDS RMM
holds its pool for the process's life; ggml plans its buffers once. NVIDIA, part 2: "Exclusive
to a single process: Use the maximum release threshold"; "Shared among cooperating processes:
… set each process pool to an appropriate value to avoid any one process monopolizing all
device memory". And part 1: memory in a pool "can also be released implicitly by the CUDA
driver to enable an unrelated memory allocation request in the SAME process to succeed" — never
for another process. A node runs one worker process per model beside the desktop, so a pool
that keeps everything forever would hold room another worker, or a model the daemon wants to
load, cannot get; and the daemon reads the card through `nvidia-smi`, which charges a worker's
kept memory to "other programs" (`compute_vram_budget`).

**The rule.** `inference::cuda_pool`:
- `split::loader::load_device` — the one place a worker picks the card — raises the threshold
  to max once per process (`keep_freed_memory`). Guard:
  `every_split_model_reaches_the_card_through_load_device` (planted violation verified red).
- `kv_budget::device_free_and_total_bytes` adds the pool's reserved-but-unused bytes
  (`RESERVED_MEM_CURRENT − USED_MEM_CURRENT`) to `cuMemGetInfo`'s free figure, after the
  synchronize, so #121 stays fixed without the hand-back; the loader's load-time budget does the
  same. The reading is logged at debug: `DIAG: card memory reading`.
- `model_worker::run_worker` hands the unused part back (`cuMemPoolTrimTo(pool, 0)` after a
  synchronize) once the worker has had nothing to do for `IDLE_TRIM` = 60 s, logged as `DIAG:
  card memory pool handed its unused memory back after idle` — inside the daemon's own idle
  unload (`idle_unload_secs`, 300 s by default).
- A/B in one binary: `SWARMLLM_CUDA_POOL_KEEP=0` (driver default, no trim).

**Measured 2026-09-28 23:04-23:12 +07** on the CUDA release build of `4abb05be`, RTX 3070 Laptop
8 GB, Llama-3.1-8B Q4_K_M alone on the card, isolated node, live node stopped, Windows uptime
5.5 h, SINGLE requests only (`~/swarmllm-pool-0928/pool_ab.sh`, arms interleaved keep /
control / keep / control):
- **Mechanism fired**: with the switch unset the pool held 5,856 MB reserved between requests
  with ~850 MB of it unused and counted free (device 974 MB + pool 853 MB); the idle hand-back
  took 11 ms and returned it to 5,248 / 5,120 MB (in use 5,013). The control arm logged the
  driver-default line.
- **#121 stays fixed**: three ~1,835-token prompts in sequence served in both arms, zero
  refusals of any kind.
- **Speed at 5.5 h uptime**: prompt 2.36-2.47 s keep vs 2.42-2.48 s control (no difference —
  fresh allocations are still cheap this soon after a boot, which is the deep dive's
  prediction); decode best-of-3 50.1 / 50.4 tok/s keep vs 48.6 / 48.7 control, the same
  direction in both pairs (~3%, inside this box's spread, so no claim beyond "not slower").
  The win this exists for — admissions at high host uptime — needs a run after ~2 days of
  uptime, the same script.
- **Replies byte-identical** between the arms, greedy, after a long prompt had used and freed
  memory, on Llama-3.1-8B and Qwen2.5-Coder-7B (`replies_ab.sh`) — a reused buffer read before
  it is written would show there.
- ⚠ The prompt sent after 75 s idle took ~0.2-0.3 s longer in BOTH arms, so it is not the
  hand-back (the card clocks down when idle); without the control arm it would have read as
  the trim's cost.

**What a change must keep.**
- **Count kept memory as free wherever this process asks how much room it has** — otherwise the
  budget reads a finished request's cache as used and refuses the next long prompt (#121 by
  another road).
- **Hand it back when idle**; the driver will not lend it to another process, and the daemon
  cannot tell it from another program's memory.
- **The synchronize before the reading stays**: a buffer freed on the stream counts as unused
  only after it.
- **The driver keeps its margin too (2026-10-31, #385).** The budget's room is the driver's
  free memory PLUS the pool's idle bytes, so it cannot see the pool slowly taking the driver's
  last memory. `kv_budget::device_free_and_total_bytes` asks `cuda_pool::hold_driver_margin`
  after its synchronize: when the driver's own free memory is under
  `device_free_margin_bytes`, the pool hands back the shortfall from what it holds idle
  (`cuMemPoolTrimTo(pool, reserved − shortfall)`, `bytes_to_keep_for_margin`) and the reading
  is taken again. Never more than the shortfall — the rest is what the pool reuses turn after
  turn, which #146 exists to keep.

### The driver's margin, measured (2026-10-31, FUTURE_WORK #385)

**What it cost.** A field report (v0.3.262, Linux, RTX 3060 12 GB): a 14B alone on the card,
back-to-back 256-token replies with the last six turns kept, crept from ~10.0 to ~11.8 GB over
4-6 minutes, then `CUDA_ERROR_OUT_OF_MEMORY`, and the model was moved to the processor at a fifth
of its speed (#384 ends that pin; this ends the creep).

**What it was not** (each measured on this laptop's RTX 3070 8 GB, under WSL2):
- *A prompt pass needing more than the margin*: every card prompt forward took 15-302 MB, under
  the 409 MB margin (gotcha #1003).
- *A pool that cannot reuse its idle bytes for another size*: a driver-API probe filled the pool
  to a steady chat's shape (weights, transients, four ~220 MB saved prompts a turn; driver free
  346-361 MB, 852 MB idle) and then asked it for one 788 MB block — served from idle memory —
  and for 788 MB OUTSIDE the pool (`cuMemAlloc`, as a library workspace would), which the driver
  served by taking idle memory back from the pool of the same process. 200 turns, no failure.
- *Cache growth*: a cache grows one layer's buffer at a time (`SeqCache::append`), ~6 MB on a
  14B.

**What it was.** The reporter's shape — Llama-3.1-8B, saved prompts on the card
(`SWARMLLM_PREFIX_CACHE_HOME=card`, as on a native node), ~3,100-token prompts so each saved
prompt is ~390 MB against the 409 MB margin, as theirs was ~400 against 614
(`~/swarmllm-gate/deep/fr/creep_repro_ab.sh`, `PAD=130`): the pool's peak use stayed flat at
~5.9 GB a turn while its reservation took one more 32 MB block every few minutes, with 450-1,200
MB idle. The driver's free memory fell 721 → 256 → 128 → 64 MB in 20 minutes, and Windows began
lending host memory to the card (118 → 236 MB) — WSL2's form of running out. The budget saw
none of it: driver free + idle stayed well above the margin.

**The A/B** (CUDA release build of main + this change, one binary, arms 20 min each, the live
node stopped, Windows up ~6 h; `creep_out/1031_0913`):

| | `SWARMLLM_CUDA_POOL_MARGIN=0` | on (default) |
|---|---|---|
| driver free memory | 721 → 64 MB, falling | 384-416 MB, held |
| pool reserved | 6,112 → 6,784 MB, rising | 6,432-6,464 MB, flat |
| host memory lent to the card | 119 → 236 MB | 117-120 MB |
| decode, median / slowest tenth (turn ≥ 10) | 41.0 / 36.3 tok/s | 40.5 / 35.5 tok/s |
| first token, median / slowest tenth | 2.02 / 2.35 s | 2.00 / 2.90 s |

The mechanism fired 44 times (32-288 MB each, `DIAG: card pool handed idle memory back to keep
the driver's margin`); 148 and 145 turns, no errors. The slower tenth of first tokens is the pool
growing back from the driver after a hand-back — a fresh allocation, which under WSL2 slows with
host uptime (#146) — and it arises only with saved prompts ON the card, which WSL2 does not do by
default (#257). A native driver grows the pool quickly at any uptime.

⚠ **Corrected 2026-10-31 (FUTURE_WORK #367 (d)):** "only with saved prompts ON the card" is wrong. A
card/processor split under WSL2 with its saved prompts in host RAM (Qwen2.5-14B, 15 of 48 on the
8 GB card beside a 1.8 GB hog, unique 1,800-token prompts) hands back 96-288 MB after nearly every
prompt forward and grows it back in the next — whatever the chunk's width: the trim keeps the pieces
around live buffers and releases the blocks the forward uses. The growth starts from the margin, so
it bottoms at margin − growth (103-263 MB), and below ~200 MB Windows places it in host memory
(`Shared Usage` +50-120 MB): first tokens 6.6-23 s against 5.5-6.1. The cost is not only the fresh
allocation.

**What others do.** PyTorch's caching allocator reclaims cached blocks once the card's use passes
`garbage_collection_threshold`, "to avoid triggering expensive sync-and-reclaim-all"; its
`cudaMallocAsync` backend keeps the release threshold at `UINT64_MAX`, as `keep_freed_memory`
does, and synchronizes and trims the pool to 0 before it reports out of memory
(`c10/cuda/CUDAMallocAsyncAllocator.cpp`). A retry at the allocation would need cudarc patched
(its `result::malloc_async` is the one choke point); the hold at the reading prevents the dry
driver instead, and needs no vendored crate. (Since 2026-11-06 the retry is in the vendored candle
allocator, one level above cudarc — § "A refused allocation is asked again after the pool gives back
its idle memory" below; the hold stays.)

**What a change must keep.** Hold the margin against the DRIVER's figure, not the sum; give back
only the shortfall; read again after a hand-back. A/B `SWARMLLM_CUDA_POOL_MARGIN=0`. Test
`the_pool_gives_back_only_the_drivers_shortfall_and_only_idle_memory`.

**From the rules file (moved 2026-10-02):**

**The pool's release threshold defaults to 0** — every synchronize handed all
freed card memory back to the driver, and the next admission (and, with the
per-token logits copy, the next token) fetched it fresh; on WSL2 that fresh
fetch slowed ~1000× over two days of host uptime (#146, #755). **`split::loader::load_device`
is the one place a worker picks the card**, and it raises the threshold to max
(`inference::cuda_pool::keep_freed_memory`); **`model_worker::run_worker` hands
the unused part back after `cuda_pool::IDLE_TRIM` (60 s) idle**, because the
driver lends a pool's spare memory only within its own process and the daemon's
`nvidia-smi` reading cannot tell a worker's kept memory from another program's.
Any reading of "free for this process" adds `cuda_pool::reusable_bytes`. Guard:
`every_split_model_reaches_the_card_through_load_device`; A/B:
`SWARMLLM_CUDA_POOL_KEEP=0`.

### A refused allocation is asked again after the pool gives back its idle memory (2026-11-06, FUTURE_WORK #367 (d) fix (3a))

**Why.** Fixes (1) and (2) of #367 (d) — a second pool for the conversation cache, then a margin
split into the driver's floor and one forward's room — were each measured and not adopted: a
forward's working set grows past any room the budget leaves, because the budget counts the pool's
idle memory as room, and that memory sits in pieces no request of another size can use while they
stay mapped (gotcha #1043). Where the card then says no, a native driver answers
`CUDA_ERROR_OUT_OF_MEMORY`, the worker ends (`worker_ipc::worker_error_is_fatal` reads "out of
memory" as fatal) and the model is pinned to the processor (`permanent_gpu_failure`) — the field's
failure, at a fifth of the speed.

**What others do.** PyTorch's `cudaMallocAsync` backend (`c10/cuda/CUDAMallocAsyncAllocator.cpp`,
`mallocAsync`), which keeps the same release threshold `keep_freed_memory` sets: on
`cudaErrorMemoryAllocation`, "Before declaring OOM, reclaim freed-but-cached pool backing and retry
once", synchronizing the stream first because "cudaMemPoolTrimTo only releases backing whose frees
have completed"; "a true peak-live OOM has nothing to reclaim and falls through to the error".
SGLang evicts cached prefixes BEFORE it allocates, from its own count of free slots
(`mem_cache/common.py`, `_evict_until_allocatable`) — this node's admission does the same
(`PrefixCache::release` before a prompt is refused); neither sees a refusal the driver makes out of
fragmented memory.

**The change.** The vendored candle `CudaDevice::ask_again_after_a_refusal` wraps every allocation
of the device's own buffers — `alloc`, `alloc_zeros`, `clone_htod`'s buffer (cudarc's `clone_htod` is
an allocation and then a copy, so it is now made as one through `alloc`; left direct, it was the one
upload path a retry missed) and `clone_htod_beside`'s three — and, on `CUDA_ERROR_OUT_OF_MEMORY`
outside a capture, synchronizes the device's stream, trims its CURRENT pool (the one
`cuMemAllocAsync` takes from; PyTorch names the default pool — the same pool here, SwarmLLM sets no
other) to its live buffers and asks once more. Inside a capture a synchronize would end it, so a
refusal stands there. Counts: `candle_core::cuda_backend::allocations_asked_again()`, reported at the
card's one memory reading (`kv_budget::device_free_and_total_bytes` →
`cuda_pool::report_allocations_asked_again`: INFO "The graphics card refused memory; its pool gave
back what it held idle and asked again", `asked_again` / `granted` / `still_refused`, totals for the
worker's life, logged when they grow). Not covered: a card-to-card copy (`transfer_to_device`, two
cards) and `cuda_pool::prime`'s own growth, a request the pool may refuse.

**Measured.** Under WSL2 the driver never refuses — Windows lends the card host memory instead — so
a fault switch refuses every n-th first ask outside a capture as the driver would
(`SWARMLLM_FAULT_CARD_OOM=1000`). One CUDA release build, the live node stopped, Windows up ~17 h,
0 driver events; Llama-3.1-8B Q4_K_M whole on the 8 GB RTX 3070 Laptop, saved prompts on the card,
the field's ~3,100-token prompts (`~/swarmllm-gate/deep/fr/creep_repro_ab.sh`, `PAD=130`), 3 min an
arm (`creep_out/1106_0415`):

| | refused, asked again | refused, `SWARMLLM_CUDA_ASK_AGAIN=0` | no refusals |
|---|---|---|---|
| refusals asked again / granted | 132 / 132 | — | the line never logged |
| turns (failed) | 22 (0) | 6 (2) | 22 (0) |
| worker ended, model pinned to the processor | 0 | 2 (120 s, then 240 s) | 0 |
| decode | 32.9 tok/s (median from turn 10) | 7.5-7.8 on the processor | 32.9 |
| refused graph captures | 3 | — | 3 |

The middle arm is the field report's failure, made by the switch: the worker ended on
`CUDA_ERROR_OUT_OF_MEMORY` (in "Token tensor", then "attn") and the chat ran on the processor at a
fifth of the card's speed. Replies (`~/swarmllm-gate/deep/fr/greedy_fault_ab.sh`: one ~1,500-token
question at temperature 0, three times an arm, the first cold and the rest restored from the saved
prompt, `SWARMLLM_FAULT_CARD_OOM=200`): 41 asked again, 41 granted, all six replies the same bytes as
the arm without refusals. A build that still allocated `clone_htod`'s buffer directly read 126 / 126
over 22 turns and six identical replies.

**What a change must keep.** Ask again ONCE, after a synchronize, only on out-of-memory, never
inside a capture; count both outcomes. A refusal with nothing idle to give back stands — the next
rung is the worker's (FUTURE_WORK #367 (d), (3b)). A/B `SWARMLLM_CUDA_ASK_AGAIN=0`; the fault switch
is for a machine whose driver never refuses.

### A forward the card ran out of memory for is run once more, after the saved prompts go (2026-11-06, FUTURE_WORK #367 (d) fix (3b))

**Why.** Asking again after a trim (3a) can only find memory the pool held idle. Where the card is
full of LIVE buffers — the conversation's caches and the saved prompts kept beside them on a native
card (`SnapshotHome::BesideLive`, ~400 MB each for the field's 14B) — the second ask is refused too,
and the worker ends. Saved prompts are a cache; the conversation is not.

**What others do.** vLLM and SGLang count cached prefix blocks as free and evict them when an
allocation needs the room (SGLang's `_evict_until_allocatable`, before allocating); PyTorch's
allocator frees its cached blocks and retries. Here the refusal arrives as an error from inside a
forward, so the forward is the unit that is run again. For a batch SGLang goes further:
`retract_decode` (`managers/schedule_batch.py`) frees requests one at a time — the fewest generated
tokens first — until the next step fits, keeps at least one, and the retracted ones start over.

**The change.** `SplitModel::forward_inner_impl` — every single forward passes it: decode steps,
prompt chunks, checks, a split's segment, images — runs the forward once (`forward_once`) and, where
`worth_running_again` holds, lets the saved prompts go (`KvCacheStore::let_saved_prompts_go`: the
worker's evictor, `PrefixCache::release(.., BesideLive)`, asked for everything) and runs it again,
once. `worth_running_again`: on a card; the error is the one that would pin the model for memory
(`worker_ipc::permanent_gpu_failure` → `OutOfMemory`); and the request's caches hold as many
positions as before the forward, IN PLACE (`KvCacheStore::positions_in_place`) — the layer loop's
error arm cuts them back, but an error after the write-back leaves them advanced and a recurrent
state that cannot rewind is dropped. ⚠ "In place" is the half the first version missed (pre-release
review, 2026-11-06, gotcha #1047): a failure BEFORE the first layer (`spans_in_forward`, the
masks — on a card an allocation that can be refused —, a staged tree) returned with the lists still
taken out, and `request_positions` reads an emptied entry as 0 — the same as a prompt's first chunk
— so a first chunk refused there compared 0 with 0, ran again and indexed the empty lists: a panic
where the failure was a plain error. (The review also named a first chunk that cannot be put back;
there is none — a window slides only on a later append and a recurrent state made in the step keeps
the zero state it read, pinned by `a_first_chunk_wider_than_its_window_still_goes_back_to_the_start`.)
Now such a failure gives the caches back untouched, so a conversation refused there keeps its
positions too; an entry a step could not put back reads `None` (`positions_in_place`) and is never
run again; and both forwards refuse an emptied entry before taking anything
(`KvCacheEntry::holds_every_layer`), so a refused capture's plain step or a later forward cannot
index it either. llama.cpp's `llama_context::decode` removes a failed ubatch's positions per
sequence, and its recurrent memory refuses a partial rollback, the server failing the slot — the
same two outcomes. Tests: `a_forward_refused_before_its_first_layer_gives_the_caches_back`,
`a_forward_on_caches_a_failed_step_could_not_put_back_is_refused`. The second review of that fix found
one more step after the layers and before the write-back: the output's move to the primary device, on a
card/processor split a copy the card can refuse. It returned with `?`, dropping the lists (no panic —
the entry read `None` — but no rerun and the conversation gone); it now runs inside the layers' closure,
so it shares their put-back, as the batched path's `stepped` closure did. Unreachable on the processor
and by the fault switch (it refuses only a first ask), so no red test. Nothing kept beside the live caches (WSL2 keeps them in host RAM) → no
rerun, but for a guess head's copy, let go before any saved prompt (`SplitModel::let_lent_room_go`, #481 (3c)). INFO
"The graphics card ran out of memory in a forward; room it lends was let go and the forward run again" (`let_go`,
`let_go_mb`, `ran_again`, `first_error`).

**Not covered.** The batched step (`forward_batch`) — covered since (3c), the next section. An
allocation outside a forward: the worker's token uploads (`tokenize`, `token_tensor`,
`tensor_from_ids`) and a saved prompt's copy (whose failure is already only a skipped save).

**Measured.** Saved prompts are kept on the card for the arms (`SWARMLLM_PREFIX_CACHE_HOME=card` —
under WSL2 they live in host RAM, and (3b) would free nothing) and (3a) is off
(`SWARMLLM_CUDA_ASK_AGAIN=0`), so a refusal reaches the forward as the field's did; the fault switch
refuses every 20,000th first ask of at least 1 MiB (`SWARMLLM_FAULT_CARD_OOM_MIN_BYTES=1048576`, the
sizes the field's refusals were: `attn`, `mlp`, a split's transfer). One CUDA release build, the live
node stopped, Windows up ~18 h, 0 driver events; Llama-3.1-8B Q4_K_M whole on the 8 GB RTX 3070
Laptop, the field's ~3,100-token prompts (`~/swarmllm-gate/deep/fr/creep_repro_ab.sh`, `PAD=130`),
5 min an arm (`creep_out/1106_0522`):

| | no refusals | refused, run again | refused, `SWARMLLM_FORWARD_RERUN=0` |
|---|---|---|---|
| forwards run again (ran again) | — | 2 (2): 1,144 and 1,167 MB let go | — |
| turns (failed) | 37 (0) | 36 (0) | 20 (0) |
| worker ended, model pinned to the processor | 0 | 0 | 1, at turn 9 (113.9 s first token, 8.0 tok/s) |

A denser switch (every 2,000th) ran three forwards again, all three ran, but the next 512-position
chunk, 0.3 s later, was refused again with nothing left to let go, and the worker ended in both arms
(2 pins each): a rerun answers one refusal per saved prompt, not a card refused every other chunk.
The long chat's streamed replies are not byte-repeatable between runs even with no refusals (turn 0
differed between arms; the cause was not chased), so replies are judged by
`~/swarmllm-gate/deep/fr/greedy_fault_ab.sh` (`WARM=2`: two other ~1,500-token questions, then one
three times; temperature 0, every reply compared): with refusals every 3,500th ask, one forward of
the second question ran again (its predecessor's saved prompt, 196 MB, let go), and all five replies
were the same bytes as the arm without refusals.

**What a change must keep.** Once, never in a loop; only on a card's out-of-memory; only where the
caches stand where the forward began; the saved prompts go, never a conversation. A/B
`SWARMLLM_FORWARD_RERUN=0`. Tests `forward_rerun_tests::*`,
`letting_saved_prompts_go_asks_for_all_of_them_and_only_when_some_are_kept` (each red without its
guard, checked).

### A batched step the card ran out of memory for is put back and run again, then in halves (2026-11-06, FUTURE_WORK #367 (d) fix (3c))

**Why.** Two conversations answered together decode through `forward_batch`, and its layer loop takes
every item's caches out of the store; a refused step put none back, so (3b) could not run it again and
the worker ended — the batched decode step is never graph-captured, so on a card its allocations are
asked fresh every step and a refusal lands there more often than anywhere else (15 of 16 forced
refusals below).

**What others do.** llama.cpp's server, a decode with no room (`server-context.cpp`): first
`try_clear_idle_slots()`, else `n_batch /= 2`, and the step is tried again. SGLang's `retract_decode`
sheds requests from the batch (the fewest generated tokens first) until the next step fits, and the
shed ones start over. Here every request keeps its place: llama.cpp's order, with the saved prompts as
its idle slots.

**The change.** On an error inside the step (`forward_batch_body`'s `stepped` closure: the masks
through the output head), each item's caches go back cut to where the step began
(`executor::put_back_where_the_step_began` — the single path's error arm calls the same function), and
a recurrent state that cannot rewind or a cache slid past the step's start is left out (the entry
stays empty — `positions_in_place` reads `None`, so `worth_running_again` fails and the error
stands), and an emptied item refuses the batch before anything is taken. `forward_batch` then, where `worth_running_again` holds
for EVERY item: lets the room the card lends go (`let_lent_room_go`) and runs the step once more (`forward_batch_once`); still
refused or nothing let go, runs it as two halves, each half by the same rule — a half of one is a
single forward, with (3b)'s own rerun. INFO "The graphics card ran out of memory in a batched step;
room it lends was let go and the step run again" (`batch_size`, `let_go`, `let_go_mb`,
`ran_again`, `first_error`) and "…; it is run again as two halves".

**Measured.** As (3b)'s, with two conversations at once so decode steps batch (`CHATS=2`), the fault
switch every 100,000th ask of at least 64 KiB (below (3b)'s 1 MiB: a two-row step's logits, its
largest output, are 1.0 MB),
5 min an arm, the live node stopped, Windows up ~19 h, 0 driver events (`creep_out/1106_0615`):

| | no refusals | refused, run again | refused, `SWARMLLM_FORWARD_RERUN=0` |
|---|---|---|---|
| batched steps run again (ran again) | — | 15 (15): 122-708 MB let go | — |
| single forwards run again | — | 1 (1) | — |
| turns, both chats (failed) | 22 + 21 (0) | 22 + 22 (0) | 7 + 5 (0) |
| decode from turn 10, median | 19.5 tok/s | 19.9 tok/s | — |
| worker ended, model pinned to the processor | 0 | 0 | 1, the first refusal (a batched step, 1 min in): 4.6-8.8 tok/s after |

Halves, with the saved prompts in host RAM (WSL2's default — nothing on the card to let go;
`creep_out/1106_0638`): one batched step was refused, run as two halves, and both ran; 12 s later a
single prompt chunk was refused with nothing to let go and the worker ended — (3b)'s limit, and with
(3a) on (it was off, as the field's refusals were) a one-off refusal is asked again before either
runs. A one-off forced refusal shows the halves are put back and run correctly; it cannot show a
half fits where the whole did not. Every reply of every arm was screened: no loop (at most 4 repeats
of any four words), no stray control character, no error. A batched reply is not byte-comparable
between runs — which steps pair depends on timing — so the bytes rest on the tests:
`put_back_tests::*` (a failed step's caches cut back to its start; a window slid past it left out),
each red with its guard removed (checked).

**What a change must keep.** Every item's caches put back before any rerun; a rerun only where every
item stands where the step began; once with the saved prompts gone, then halves, never a loop at one
size. A/B `SWARMLLM_FORWARD_RERUN=0` (both (3b) and (3c)).

**Not covered.** A half that still fails fails the whole tick (`decode tick failed`, every slot
answered with the error) — a request is never shed from the batch as SGLang's `retract_decode` would.

**And a load hands back what it freed as it ends (2026-11-19).** The pool keeps a load's freed
memory as it keeps a forward's, and the daemon reads the card from outside the process, so what a
worker holds unused reads as ANOTHER program's. `~/swarmllm-gate/split27_1119q` (17:16Z, the 27B
forced here `[0,21)` + AU + here `[63,64)`): the first range read the output head (994 MB) for the
guess head beside it, refused it (`budget_left_mb=594`) and dropped it; the worker measured 6,538 MB
after the load against a 5,900 MB charge, and the tail range's growth beside it fell 261 MB short —
the spawn had left the tail's room (`leaving_mb=261`), and the pool's hold took it. Now
`model_worker::give_back_what_the_load_freed` trims the pool once a load (and the drafters it
attaches) is done, BEFORE the worker measures what the load cost — vLLM empties torch's cache before
it measures memory (`gpu_worker`'s `init_device` and `determine_available_memory`). It costs the
first forward the driver's allocations a trimmed pool would have reused; the idle trim stays.
DIAG `card memory the load freed handed back to the driver`. A/B `SWARMLLM_TRIM_AFTER_LOAD=0`.

From the rules file (moved 2026-11-29):

- **A refusal is asked again ONCE** (#367 (d) (3a), PyTorch's `mallocAsync`): vendored **`CudaDevice::ask_again_after_a_refusal`** — every allocation of the device's own buffers, `clone_htod`'s included, never cudarc's allocating calls directly — synchronizes, trims the pool and asks again on `CUDA_ERROR_OUT_OF_MEMORY`, never inside a capture. A/B `SWARMLLM_CUDA_ASK_AGAIN=0`; fault `SWARMLLM_FAULT_CARD_OOM=<n>` (`SWARMLLM_FAULT_CARD_OOM_MIN_BYTES`).

- **A forward still refused runs ONCE more after the saved prompts go** (#367 (d) (3b)): `forward_inner_impl` → `forward_once`; where **`executor::worth_running_again`** holds (a card, `permanent_gpu_failure` → `OutOfMemory`, caches in place: `KvCacheStore::positions_in_place`) **`KvCacheStore::let_saved_prompts_go`** (0 → no rerun) and `forward_once` again. Never a loop, never a conversation's cache.

### A buffer that outlives its forward has a pool of its own, packed back together at idle (2026-12-05, FUTURE_WORK #367 (d))

**What it replaced.** One stream-ordered pool per card held everything: each forward's scratch,
freed whole, and the buffers that outlive the forward that made them — a conversation's KV cache
(re-made larger at each growth step, inside a forward), a saved prompt kept on the card (native
Linux's default; #367 (e)'s segments, made a turn at a time), the decode graphs' boundary pairs and
the device's cached layouts. A pool gives memory back to the driver only in whole 32 MB chunks — a
trim cannot release a chunk with a live buffer in it — so each long-lived buffer made inside a
forward pinned a chunk of freed scratch. nsys's memory trace matched the worker's own stuck figure
to the MB (62.7 / 120.7 against 63 / 121, 12-04). On this 8 GB card with the saved prompts on the
card, the memory a full trim could not give back climbed with the conversation; a tester's RTX 3060
worker ended with 1,310 MB stuck beside 69 MB free at the driver (12-04).

**What it does.**
- Vendored `candle_core::long_lived::allocating_long_lived` sends every card allocation on the
  calling thread to a second pool — ONE per card for the whole process
  (`CudaDevice::give_long_lived_pool`; a worker makes a `CudaDevice` per range, gotcha #1118, and a
  pool per device left a second range's pool untrimmed and unread). Inside a capture it allocates as
  before. A model's whole load (`load_model_from_content`), the caches' growth, a card-kept save
  (`snapshot_copy`) and a split's base cut, a history `LayerKv::conform_to` moves, the boundaries and
  the layouts go there.
- **The weights go there too.** Loaded into the forwards' pool, a load leaves gaps among its weights
  (its own temporaries, freed) that a trim cannot give back; with one pool the caches were made into
  them, with the caches moved out nothing long-lived filled them — a split segment of the 7B kept
  ~100 MB stuck in the forwards' pool from its first idle (35 → 20 MB with one pool, 131 → 116 with
  the caches' pool beside weights loaded as before, 12-05). Loaded into the long-lived pool, the
  caches fill the gaps again and the forwards' pool holds only what a forward frees whole: that
  segment's long-lived pool read 35, 32, 29 … 23 MB stuck, the one-pool figures to the MB. vLLM
  does the same (`load_model` inside `CuMemAllocator`'s `tag="weights"` pool).
- ⚠ With the weights out of it, the forwards' pool still reads ONE 32 MB chunk reserved with
  nothing in use after a full trim, at every idle, on both shapes; cause UNDETERMINED (not the
  graphs' memory: trimming that first changed nothing, 12-05). Constant, it never grows.
- A pool of their own alone was NOT the fix: with both pools counted, more was stuck (127-153
  against 63-89 MB) — the caches, re-made at each growth step beside buffers never freed, fragment
  their own pool just as they fragmented the shared one.
- So an idle worker packs it (`KvCacheStore::compact_card_caches`, from
  `model_worker::hand_back_idle_card_memory`). After the trim, only where the cache pool still holds
  ≥ 64 MB that the trim could not give back, that is ≥ 10 % of what the pass would copy (the caches
  and card-kept saves — never of the pool, which holds the weights), and a chunk more than the last
  packing left (`cuda_pool::worth_packing`): each card cache is re-made in the forward pool
  (only where the card holds twice them), the saved prompts are parked in host RAM — the form WSL2
  keeps them in, valid to look up and restore as they stand
  (`PrefixCache::park_card_copies_on_host`) — the pools are trimmed, and both are re-made inside the
  scope. A saved prompt comes back only if the packing parked it (`Entry::parked`; a save the card
  had no room for stays in host RAM), a model's entries together so a run two entries share is
  never doubled, into the room above the card's margin less what admitted prompts have yet to
  allocate (`KvCacheStore::outstanding_admission_bytes`); what does not fit is tried at every idle
  (`PrefixCache::bring_back_parked_copies`). A run a cut left as a view moves as its own copy
  (`to_device` copies a view's whole buffer).
- The worker's queue is asked between conversations and between runs: a request stops the pass, the
  caches that went out come straight back (tens of ms), and every entry stays whole wherever it
  stands. The pass runs under `block_in_place`, as the worker's other idle work does.
- **And between turns** (`model_worker::pack_between_turns`, after `cuda_pool::pack_gap`, 2 s): an
  agent sending its next turn seconds after each reply never gives the idle step its minute. Only
  where a card keeps saved prompts beside the live caches, for they are what strands the pool: with
  no packing, 24 turns stranded the cache pool 59 → 157 MB with the saves on the card and 63 → 89 MB,
  flat, with them in host RAM (`ab_long_card9.sh`, 12-05) — growing the caches in place, the plan
  until then, would have fixed buffers that strand nothing. The pass trims only the cache pool,
  first keeping the packing's own line (`cuda_pool::packing_line`) idle past what is in use
  (`cuda_pool::cache_stuck_past`), so a pause with nothing worth packing gives back no chunk the next
  turn takes again. Redis's active defrag runs its bounded cycles while serving for the same reason.

**Measured** (this RTX 3070 Laptop 8 GB under WSL2, Qwen2.5-Coder-7B whole, 24 turns as four of
6 turns + 75 s idle, `SWARMLLM_PREFIX_CACHE_HOME=card`, one binary, live node stopped, safety kit,
`~/swarmllm-gate/deep/cg/stuck367_1204/ab_long_card5.sh`): the memory stuck after each idle trim
**59, 109, 198, 189 MB with one pool (`SWARMLLM_CUDA_CACHE_POOL=0`), 91, 109, 70, 61 with the
packing** — both reproduced to the MB from the 12-04 runs. Each pass moved 12-18 MB of caches and
36-156 MB of saved prompts in 99-256 ms of idle time; every turn answered.
Between turns (`ab_gap1.sh`: 36 turns 4 s apart, saves on the card, `SWARMLLM_CUDA_CACHE_PACK_GAP=0`
against the default): **269 MB stranded by the end with the idle packing alone; with the pass, 64-90 MB
before each of its 8 runs and 2-32 after (42-228 ms each), 46 MB at the end**; turns 649 / 826 ms
(median / mean) against 661 / 831.

**What a change must keep.**
- The card tests `a_cache_remade_on_the_card_holds_what_it_held_and_comes_back_to_the_cache_pool`
  and `a_saved_prompt_parked_off_the_card_comes_back_to_the_cache_pool_holding_what_it_held` (bits
  and pool after each move); `a_parked_saved_prompt_comes_back_holding_what_it_held_with_shared_runs_shared`
  (an interrupted move swaps nothing, a shared run stays shared — red without either),
  `a_cut_run_moves_only_its_own_positions`, `the_idle_packing_runs_only_past_both_thresholds`,
  `the_packing_line_is_where_the_threshold_says_yes` (the probe's line IS the threshold).
- A/B `SWARMLLM_CUDA_CACHE_POOL=0` (one pool, as before), `SWARMLLM_CUDA_CACHE_COMPACT=0` (a pool
  of their own, never packed) or `=always` (every idle, past no threshold);
  `SWARMLLM_CUDA_CACHE_PACK_GAP=0` (idle only) or `=<seconds>`. DIAG lines `card caches packed back
  together` (`between_turns`), `card cache pool handed its stuck memory back between turns`, `saved
  prompts an earlier idle packing parked are back on the card`.
- Not moved yet: the boundary pairs and layouts (never freed, they pin a chunk of their own);
  `CudaStorage::transfer_to_device` (between two devices) ignores the scope.

Prior art: llama.cpp DEPRECATED its `--defrag-thold` — its cache is one buffer per context whose
cells any position reuses, so it never fragments; PyTorch's caching allocator never moves a tensor
and splits blocks instead; Redis's active defrag moves live allocations in bounded cycles that yield,
only past `active-defrag-ignore-bytes` (100 MB) and `active-defrag-threshold-lower` (10 %) — the
shape taken here. The lasting fix is llama.cpp's: buffers that grow without moving (FUTURE_WORK
#367 (d) § Next).


### A forward's buffer refused twice borrows the long-lived pool's idle space (2026-12-16, FUTURE_WORK #367 (d))

**Why.** The second pool (above) put a forward's scratch and the model's weights in two pools, and
a trim gives back only WHOLE free chunks. Where the weights' pool holds free pieces inside chunks
that also hold weights, those pieces stay that pool's, and a forward's buffer, which asks only the
forward pool, never reaches them. The field read of 2026-12-16 (Australia, RTX 3060 12 GB, the 27B's
`[21,64)` loaded fresh, four times in 20 min): `47 MB free of 11902; pool holding 11200, 9382 in use
(caches 0, saved prompts 0), 1817 kept; … asked again 11, granted 0` — the ask-again (above) trimmed
both pools and asked the forward pool again eleven times, and 1.8 GB the process held idle stayed out
of reach; the worker ended fatal at its first prompt pass each time — at `Device transfer failed`
(`executor.rs`, copying the prompt's token ids to the card: a few KB) — and the request re-planned
through processors at a fifth of the speed. That load is the shape measured on this node the same
day: a range carrying the output head, its projections joined after the build, strands what the
parts held (317 MB stuck with the join, 29 without, FUTURE_WORK #367 (d)).

**What it does.** `CudaDevice::ask_again_after_a_refusal` takes a third step: a forward's buffer the
forward pool refused twice is asked of the long-lived pool (`borrow_idle_long_lived`), never inside a
long-lived scope (that is the second pool's own ask), never while the stream captures (a capture
must not reach a pool it did not start in), and only where a second pool exists. A borrowed buffer
frees back to the long-lived pool when it drops, as any allocation does to its own pool. The card
clause counts the borrows (`…then of the long-lived pool's idle space: N, granted: M`) and names
how much of the kept memory sat in the long-lived pool, so a field read says whether the step ran
and whether the idle space was there. A/B `SWARMLLM_CUDA_BORROW_IDLE=0`; `SWARMLLM_FAULT_CARD_OOM_AGAIN=1`
makes a faulted ask refuse its second ask too, so the borrow can be driven on a card that has room.

**Measured** (2026-12-16, `~/swarmllm-gate/n1216/borrow/borrow.sh`, the live node, one CUDA build, Llama 3.1 8B
whole on this card; under WSL2 the driver never refuses, so `SWARMLLM_FAULT_CARD_OOM=40` with `…_MIN_BYTES=1048576`
and `…_AGAIN=1` refuses every 40th forward ask of ≥ 1 MB twice), two sittings each, alternated: borrow on, **29 and 17
buffers refused twice, all borrowed and granted**, no worker lost, both replies on the card (160 tokens at 53.5 and
66.0 tok/s); borrow off (`SWARMLLM_CUDA_BORROW_IDLE=0`), the FIRST such refusal ended the worker each time
(`attn_norm: CUDA_ERROR_OUT_OF_MEMORY`, `fatal device error`; 2 and 1 workers lost), the replies finishing at 5.5 and
8.2 tok/s behind the reload. The first sitting faulted the LOAD's weights too and the model fell back to the processor:
the fault switch with `…_AGAIN=1` now faults only asks outside the long-lived scope.

**What a change must keep.** The borrow is the LAST ask before an out-of-memory is final:
`REFUSED_FOR_GOOD` counts only after it fails. The long-lived pool's own allocations never borrow
(no step back into the pool that refused). A borrowed buffer inside the weights' pool makes that
chunk harder to give back at idle; the idle packing (above) moves only caches and saves, so a
borrow that lives as long as a forward is what keeps this cheap — never borrow for a buffer that
outlives its forward.

Prior art: glibc's `malloc` answers an arena's refusal by retrying in another arena
(`arena_get_retry`) before failing; PyTorch's `mallocAsync` trims and asks once more in the SAME
pool (the ask-again above), and its native caching allocator frees cached blocks of every stream
(`release_cached_blocks`) before an out-of-memory. Neither pools by lifetime, so neither needs the
cross-pool step; ours does because the lifetimes were split on purpose.

## The daemon holds no CUDA context (2026-10-05)

**What it cost.** The daemon never runs a model — its workers do — yet `nvidia-smi` listed it as a
compute process. Startup detection asked llama.cpp's device list
(`llama_cpp_2::list_llama_ggml_backend_devices`, linked into every release CUDA build through the
`cuda` feature), which reads free memory and so creates the CUDA runtime's primary context; the
runtime keeps that until the process exits. Measured 2026-10-05, RTX 3070 Laptop 8 GB, WSL2: the
card read 1021 MiB used with the idle daemon up and 884 MiB with it stopped — **137 MiB**, exactly
what one idle `cudaFree(0)` context costs on its own (1018 → 1155 MiB). That is card memory a
model's layers or its conversation could use, held for the node's whole life, on every CUDA node —
and on an 8 GB card the difference between a model fitting and going abroad (#129). It was also
one more context on a card whose context-switch engine has logged faults under load (FUTURE_WORK
#146, #220).

**The rule.** `gpu_support::describe_local_gpu` asks the driver API — `cuInit`, `cuDeviceGetName`,
`cuDeviceTotalMem` — none of which makes a context, guarded by `is_culib_present` because
cudarc's loader panics when the driver library is missing. llama.cpp's list answers only on a
build without candle's CUDA. `Device::cuda_if_available` is not used either: it, too, makes a
context. Free memory is read live where it is needed (`vram::query_gpu_vram_free_mb`, nvidia-smi)
and `GpuInfo` no longer carries a free figure at all — the startup one had already made every node
advertise zero room once (`health::monitor`), and a stale field nobody can read cannot do that
again. The diagnostics report reads it live; the dashboard's fallback no longer subtracts it.

**Verified on a `--features cuda` build** (2026-10-05, an isolated idle daemon, nothing else
starting): v0.3.225 card 1929 → 2066 MiB (+137) and its pid listed by `nvidia-smi
--query-compute-apps`; the new build 1929 → 1929 MiB, not listed — twice. A program that only calls
`cuInit`, `cuDeviceGetName` and `cuDeviceTotalMem` costs +0 MiB. Still `GPU detected gpu=NVIDIA
GeForce RTX 3070 Laptop GPU vram_mb=8191 backend=CUDA`.

**One deliberate change of answer.** The Windows GPU build carries candle's CUDA AND llama.cpp's
Vulkan (`windows-gpu`). On a Windows machine with an AMD or Intel card and no NVIDIA driver, the
old detection reported the Vulkan device as "GPU detected" — but the workers that serve shards are
candle and can only use CUDA, so the node planned and advertised graphics memory its models never
ran in. It now reports no card there (`is_culib_present` is false), which is what its workers do.
A build without candle's CUDA (macOS, Metal) still asks llama.cpp.

## A model its holders cannot run is fetched by a machine that can (2026-10-07, #231)

**What happened.** A tester's report on v0.3.229: the only computer holding a whole Qwen 3.5 9B
was a 6 GB processor-only peer capped at 5200 MB (the model needs 6688 MB at its admission),
while an RTX 3060, an RTX 4060 and the reporter's RTX 4050 held none of it. Every part had a
holder, so the replica target (`geo_target_replicas`) was met and nothing asked a machine that
could RUN the model to fetch it. #230 made the request refuse at once ("not enough memory in the
swarm") instead of being sent to be refused — honest, and still no answer.

**The rule** (`auto_manage::coverage`). Replicas count copies; carrying counts what the copies can
DO: the layers a model's live holders could ever carry between them, each at the smaller of the
layers it holds and its ceiling (`NodeCapability::model_memory_ceiling_mb` weighed with the
model's admission curve — the planner's arithmetic, `scheduler::layers_carried`) — and, where
the holder states a model budget, at the room it STATED lately (#550, below). When that falls
short of the model, for a model somebody asked for (regional demand, or this node's requests) and
only when the connected swarm's ceilings could carry it at all:

- **A holder counts at the room it stated lately** (#550, 2026-12-15; `AutoShardManager::carry_layers`,
  `daemon::state::stated_room`). Its ceiling says what it could EVER give a model; a computer whose
  owner's programs hold its memory gives far less. `6871fc97` (US, no card) stated a model budget
  of 0 in 44 of 45 plans this node logged (12-13 → 15) while holding the only servable copies of
  Qwen3.8-27B's layers 45-63 and most of Qwen3.6 35B-A3B; its ceiling counted 12 layers of the
  35B, carrying saw both models carried, elected nobody, and both answered 503 on every ask
  (#427's tier run). So a holder stating a budget (`ram_model_budget_mb` + what its idle workers
  give back — a card node states none and keeps its ceiling) counts at its ceiling held to the
  larger of the layers of the model it has loaded and what the room it has HAD lately fits —
  never their sum: the room counts every idle worker, the model's own among them, so adding the
  loaded layers counted an idle worker twice (test `a_holders_own_idle_worker_is_counted_once`).
  **The room it has had is the holder's own figure, published** (`NodeCapability::ram_room_stood_mb`,
  set each health round from its own `StatedRoom` record, and read by the holder itself as it was last
  PUBLISHED while within the 256 MB deadband — `monitor::room_stood_as_published`: peers keep the sent
  figure up to the quiet repeat's 40 min, and a fresher private one counted the holder a 27B layer apart
  from them, test `a_node_counts_its_own_room_by_the_figure_its_peers_were_sent`, review 2026-12-16): through each 30-min run the LEAST it
  stated; the most of those over 6 h; with no finished run yet, the least of the run under way.
  One free minute in a busy day does not re-count it, a live budget moving by a few MB a round
  still stands, and a figure swinging within each half hour counts at its low (test
  `room_that_swings_within_each_half_hour_counts_at_its_low`; counting the run under way beside
  finished ones read it high for a moment at every run's start). **Why the holder's own figure**
  (the deep review of 2026-12-15, the day the rule landed): a carrier is elected by every computer
  from the same counts (rendezvous), and a history each observer built from what IT heard
  differed between a computer up for hours and one just started — different carriers, or none —
  and credited time unheard (a link that dropped) as time the room stood. Published, every
  computer reads one figure, the source samples every round, and no gap is unheard. What this
  node heard a peer state (`note_stated_room` at each capability install) answers only for a
  build that publishes none. Moves within the memory deadband are not news. A busy holder with
  room past its worker is counted short — a carrier fetching more than needed, never a model left
  uncarried. Test `a_holder_is_counted_by_the_room_it_publishes_over_what_was_heard`.
  Asked by `carried_layers`, `swarm_could_carry` and the carrier's
  plan, so `copy_carries_model` reads it too. **The seed clause**: a copy the ceiling rule would
  have kept, of a part no other in-scope computer HOLDS, is kept (`seeds_a_part`) — a fetch in
  flight is no holder, the fetcher reads from it — asked whether carrying is wanted at CEILINGS
  too, or a popular model's roomless holder read it past the popular branch's few and its only
  copy went unguarded (test `a_popular_models_roomless_holder_keeps_its_only_copy`). Prior art: HDFS counts only replicas on
  DataNodes able to serve a block; Kubernetes places by what a node can allocate now. Tests
  `a_holder_that_states_no_room_carries_nothing_and_its_layers_are_carried`,
  `a_holder_running_the_model_counts_the_layers_it_has_loaded`,
  `a_roomless_holder_keeps_the_part_only_it_holds_until_another_does` — each red with its clause
  planted off. A/B `SWARMLLM_CARRY_BY_ROOM=0`. Known limits: a restart starts the holder's record empty (the
  least of the run under way); a peer may state any figure, bounded by the ceiling it states.
  **Every placement path counts a machine so (2026-12-16)**: card ranges (`card_ranges.rs`, a processor's run)
  and near chains (`near_chain.rs`, a machine's share) weighed it by `ceiling_layers` alone. The 35B's card-ranges plan
  at 04:11Z gave `6871fc97` (0 MB stated for hours, 72 MB stood) a 12-layer processor run and the Italian Mac `0-25`
  with room for 16, so the plan read covered and nobody with room fetched — while carrying, on the same figures,
  counted both short. Both now ask `carry_layers(.., RoomLately)`, under carrying's switch. The request planner holds
  its ceiling the same way (`scheduler::ceiling_held_to_room_lately`, `docs/invariants/scheduling.md`). Tests
  `a_processor_with_no_room_lately_is_planned_no_run`, `a_machine_with_no_room_lately_is_named_for_no_layer`.
- **One carrier at a time, fetching only the shortfall.** `parts_to_carry` is the ONE plan: the
  parts a machine lacks, in model order, each counted only for what it ADDS to the holders' max flow
  (`layers_carried` with the machine holding it; a part whose layers another holder already carries
  adds nothing and is passed over — #550, 2026-12-15: counted by its layers, a carrier holding
  nothing took a model's first parts, "closed" the shortfall, and never reached the layers nobody
  could run; test `a_carrier_takes_the_layers_nobody_carries_not_the_first_ones`, red without it;
  A/B `SWARMLLM_CARRY_BY_GAIN=0`), until they close the shortfall, never past what it could RUN, which
  that flow counts. **A layer it holds takes none of its room where another computer runs it** (#668,
  2026-12-22): its room was its ceiling less every layer it HELD, so `99aafc41` — 34 GB of storage free,
  memory for 14 layers of Gemma 4 26B-A4B, holding 13 of them that other computers mostly ran — could be asked for one,
  while six layers had copies only where no memory was. Test
  `a_carrier_holding_layers_others_run_takes_the_ones_nobody_can`. The carrier is the highest rendezvous weight
  (`blake3(model ‖ node)`) among machines whose plan is not empty and fits the disk they advertise,
  judged from the figures every node gossips — its own included (`local_capability`) — so all of
  them pick the same one, and the one picked is one that will fetch. Its parts skip the replica
  target and the hash ring, still through the trust gate, the budget and `would_shed_copy`. **Only
  the shortfall** — a machine with room for the whole model is not asked to hold it: "no machine
  holds the whole model" (the user, 2026-09-28, `docs/plans/wan_parallel.md`); the first cut
  fetched up to the carrier's ceiling and was changed before release.
- **Prune keeps what carries.** `would_shed_copy` asks `copy_carries_model` before the replica
  count: the chosen carrier's parts while the model needs one (the download pass asks BEFORE the
  part is held), and any copy whose holder adds to what carries the model while it would fall short
  without it. The download pass asks the same function before each fetch, so the two agree and a
  carried part is never shed and refetched (gotcha #795's loop).
- **A carrier keeps its lease only by progress.** A machine whose own storage budget or disk
  reserve will not take its plan never fetches, and nothing it gossips says so — it stayed elected
  for ever in the first cut (the review). After `CARRIER_PATIENCE` (20 min) with no part gained and
  none being fetched (`peer_shard_downloads`, this node's own claims), every node passes it over for
  `PASSED_OVER_FOR` (2 h) and the next in the same ranking carries: a stalled leader replaced the way
  a lease does it (Kubernetes' leader lease, CRUSH re-placing data off an "out" OSD).
- **A carrier takes the room it was chosen by** (#550's third shape, 2026-12-18; `RoomFor::Carried`,
  `RoomAsk::carries`, `AutoShardManager::spare_in_the_advertisement`). A carrier of a model somebody
  asked for is elected on `StorageRoom::room_mb` — free plus `spare_mb`, what prune advertises it would
  give back — and that figure, to say nothing of what this owner runs (#389 (a)), counts as room a near
  chain's part, a drafter's, a card run's and a copy placed for another placed model. Its own room ask
  was a PLACED ask (`placed: true`) and kept exactly those, so the promise and the delivery were two
  readings of one room, #533's and #537's shape again. Measured on this node, 2026-12-17 15:05-16:56Z:
  every placed carrier ask (the 35B, the 30B, a 4B) logged `candidates=0` at `disk_pressure=1.00` for one
  part of 277-422 MB, and the kept-by account named 14-18 copies "placed to hold this copy, and the part
  asking is placed too" (`PLACED_FOR_A_PLACED_ASK`) beside the owner's pins and what carries a model —
  any one placed copy was the room; the carrier was passed over at 15:28:02Z. On a full disk the near
  chain's, drafter's and card run's own keeps have already lapsed (urgent pressure), so the placed keep
  is what binds. Now a carrier's ask also takes every copy the advertisement counts, never one of the
  model it is fetching (which the advertisement, asking for any model, counts too). Weighed in a
  `/design-debate` (Fable and Opus drafts, Opus judge) against moving the ELECTION — a gossiped "could
  not make room" bit, or electing on free room alone: the bit publishes the same gap the lapsed lease
  shows, faster and on a new field; free room alone leaves a 70B on a fleet of full disks with no
  carrier at all. Advertising less was ruled out: card runs follow `asked_for` (`wanted_on_cards`), so
  subtracting them would gossip the owner's use. The judge's one piece of the election — a machine whose
  FREE room holds the plan ranks first — was built and dropped before commit: free room counts a part while
  it is written, the plan only once it lands, so a carrier near the edge fell out of the free tier
  mid-part and another took the lease. While a carrier's room is noted the download pass, asking the same
  predicate, fetches no part of another model the advertisement counts (gotcha #795's one predicate).
  What it costs: a carrier may take a card run's part of a model that runs fast elsewhere (a 14B's on
  Australia's card) — carrying a model nobody can run outranks speeding one that runs; if a model loses
  its card cover to it, bound the take to placed copies whose model keeps another all-card cover.
  Prior art: Petals' `should_choose_other_blocks` (a server leaves blocks it serves to cover the weakest
  span — the take); HDFS's `isGoodTarget` (remaining space, no eviction — the dropped order).
  Test `a_carriers_room_ask_takes_what_the_advertised_room_counted` (control: a placed ask keeps the
  run part, by `PLACED_FOR_A_PLACED_ASK`). A/B `SWARMLLM_CARRY_TAKES_PROMISED=0`.
- **In scope only.** In private mode the carrier candidates and "could the swarm carry it" are the
  pool's (`pool::scope::allowed_node_set`, which `holdings` already applied): a machine outside the
  pool was electable in the first cut.
- **A partial mesh can elect two.** Nodes that see different machines can rank different winners;
  the cost is duplicate parts, bounded by the shortfall, never a loop.
- **Unknown changes nothing**: no header here, or any machine with no ceiling advertised (older than
  v0.3.230) — no carrying, no protection, everything as before.

**And a popular model a few layers short is carried with nobody asking (2026-12-10, FUTURE_WORK #572).**
Qwen3.6 35B-A3B — one of the models between — could not be asked: every part was held, but eight only by a
LAN computer with 8 GB of memory and room for 7 of the 14 it held, so the holders carried 39 of its 40
layers. Nobody asked for it, so carrying kept nothing: this node gave back ITS copies of parts 9, 10 and 11
as "spare" for another model's room (12-07, 12-10), each with one other holder — one that could not run
it — and the popular-model keep (#491) counted that holder as the part's one copy. `coverage::carrying_wanted`
is now asked where `asked_for` was (`needs_carrier`, `copy_carries_model`): asked for, OR named by the
PUBLIC reading of what people run (`popular_outside_the_swarm`, #389 (a)) and short of carrying by at most
one layer in eight (`carry_short_by_few`) — the 35B's one of 40, never a 122B missing a third. With no ask,
the carrier is chosen by FREE room alone (`RoomTaken::FreeOnly`, as an unasked card run, #537). Prior art: HDFS
counts only replicas on DataNodes able to serve a block when it decides one is under-replicated. Guard:
`a_popular_model_a_few_layers_short_is_carried_though_nobody_asked`; A/B `SWARMLLM_POPULAR_CARRYING=0`.

**And a small model fetched whole to a computer that cannot run it (2027-01-02, `coverage/runner.rs`).** A tester fetched Ternary
Bonsai 2 9B, 2 GB, to a virtual machine with 349 MB to give a model. The request made there was refused with the right figures, and a Mac
two computers away with 5 GB to give never fetched a part. Every part had a holder, and an owner's own requests are told to nobody
(#389 (a)), so no computer knew that anybody wanted it run. What is public is that one computer holds EVERY part: parts are handed out a few at
a time, so a model whole where there is no memory for it was fetched there by hand. Such a model is carried
(`AutoShardManager::waits_for_a_runner`) by one computer that runs ALL of it in the room it has had lately; nobody asked for a slow split.
It is the one door in the trust gate, and it costs somebody else's disk and connection on a stranger's word, so:
- it opens for the chosen computer alone (`this_computer_is_its_runner`); demand that peers gossip still opens it for nobody;
- at most 8 GiB, one such model a day a computer (`RunnersGiven`), into free room only (`asks_room` is `None`);
- only an upload this computer checked on HuggingFace itself (`canonical_build`);
- as a trial: `unused_verdict` reads it as worth trying, so where nobody runs it in the quiet window it is given back and not tried again.

The runner fetches EVERY part it lacks (`parts_of_its_runner`), not the shortfall: beside a holder with room for 8 of 32 layers the shortfall is
24, and a split of the two is what nobody asked for. And a holder that cannot run it is left out of the swarm's word on its use
(`holders_that_never_tried`): "held for weeks and served to nobody" would else read as tried and wanted by nobody, and only a model fetched a day or
two ago would ever have had a runner. Both found in review before any release; tests
`a_runner_fetches_the_whole_model_beside_a_holder_that_runs_some_of_it`, `a_model_that_has_waited_for_weeks_is_given_a_runner_still`.
Without the model's header here "cannot run it" is read from the weights alone, and the header is then learned with a near chain's
(`models_a_near_chain_needs_a_header_for`). Prior art: HDFS, as above; Petals and exo place only what their operator names, so neither has the
case. Tests `a_model_fetched_where_it_cannot_run_is_given_a_computer_that_can`, `no_runner_is_given_where_a_reason_for_it_is_missing`,
`a_computer_gives_one_model_a_runner_a_day`. Not yet seen on the real swarm. A/B `SWARMLLM_GIVE_A_RUNNER=0`.

**The first ask starts the carriers' turns anew (2026-12-22, review of #668).** The carrier of a popular model nobody
asked for is elected from public figures, but its own use rule refuses the parts where nobody ran the model lately
(`Verdict::Cooled`, #630; it reads the owner's use, so the election cannot ask it, #389 (a)). Such a machine fetches
nothing, its lease lapses after 20 min, and it is passed over for 2 h; the next one likewise. Somebody who then asked
found the machines passed over. `CarrierLease::asked` and `PassedOver::asked` say whether anybody was asking: a turn
that lapsed unasked is given again on the first ask, one that lapsed with somebody asking is not. Prior art:
kube-scheduler queues an unschedulable pod again on the event that may change its answer (`QueueingHint`, KEP-4247),
not on a timer alone. Test `the_first_ask_starts_the_carriers_turns_anew`.

**Dropped before it shipped: electing a carrier for a popular model short by few BYTES.** Gemma 4 26B-A4B was six of 30
layers short on 2026-12-22 (3 GB; `6871fc97` held 17 layers with room for none, `9594e1ff` 14 with room for 7,
Australia's card had room for all 30 and held 6), nobody had asked it for days, and the first three asks were answered
503. Letting ≤ 4 GiB count as few elected a carrier before anybody asked — and the use rule above then refused it the
parts, since the swarm had tried the model and it had cooled. The tests stopped at the election and never asked
whether the parts were fetched. Placing a popular model before it is asked for is #669's, with the keep rule it needs.

**Evidence.** `coverage::tests::*` — the carrier is the machine that can, not the holder that
cannot nor one without room; 8 layers short, a carrier with room for 16 is offered part 0 alone,
and 24 short it is offered the two parts its room holds; nothing with no demand; prune keeps a
carrying copy and sheds it once another holder can; an unknown ceiling changes nothing; a
carrier with no progress past the patience is passed over (one that gained a part is not); a
machine outside the pool is never the carrier (red with the scope removed; the lease test red
with the lease never lapsing). The carrier
test is red with carrying switched off and again with the shortfall ignored; the prune test red with
the protection switched off (its first version passed both ways — two holders, where prune would
not shed anyway; three make it real). Rig `examples/carry_test.sh`, three nodes in a private
network namespace (S whole but capped at half its footprint, C holding part 0, client K in another
region): first request refused in 0.0 s ("room for about 19 of its 22 layers"); C named carrying
30 s after K's demand reached it (K decays its counts every 600 s, then gossips) and fetched part 1
at score 1500 against routine 30; the next request was served in 1.2 s. With routine replication
satisfied C had fetched nothing for ten minutes. **The rig's first run left `min_replicas` at 2,
and C fetched the part by ROUTINE replication 30 s in, before any request — the right outcome for
the wrong reason, caught only by the mechanism check** (the carry line in C's log); the rig now
asserts it.

**A change must keep**: a new rule about which copies matter goes in `coverage.rs` and is asked by
BOTH passes; carrying never bypasses the storage budget or `would_shed_copy`, nor the trust gate but for the one
small model a day of `coverage/runner.rs`, and never asks a machine for more than the shortfall.

## Nearby machines hold complementary parts of a model none of them can run whole (2026-10-21, Stage 3)

**Why.** A split is only fast when its machines are close (6.76 tok/s at 18 ms, 0.35
Thailand↔Italy), and placement ignored distance: replication counts copies, carrying (#231)
asks whether SOME holders could run the model, wherever they are. So whether a large model had a
chain of nearby machines was luck. Design, simulation and the alternatives (Petals'
`block_selection.py`, one-at-a-time carrying, each machine closing its own gap):
`docs/plans/regional_pipelines.md` § "The design, simulated 2026-10-21".

**The rule** (`auto_manage/coverage/near_chain.rs`). For a model somebody asked for that no near
machine can run whole and whose near machines' ceilings could carry it between them, every near
machine computes the SAME chain — each machine used once for one run of at most its ceiling, the
cheapest a token by the speeds the machines state (#356, below; machines stating none: the fewest
segments, within one of the least the ceilings allow), then the fewest parts fetched, ties in
rendezvous order — and fetches its own segment's missing parts:

- **One predicate for both passes, judged after the fetch** (gotcha #795): the download pass
  fetches `parts_this_node_plans` and `copy_kept_because` keeps `copy_in_near_chain`, both from
  the one chain, which counts in-flight downloads as held — the chosen chain's cost falls by all
  this machine fetches, any other's by no more, so the chain a fetch starts under is the chain it
  lands under.
- **A complete chain is rebalanced only onto cards** (#356): while one exists over what is held
  it is kept, unless a chain running fewer layers on processors is priced at most three quarters
  of it — fewer hops alone never move it.
- **Moving inputs are held** (gotcha #876): a near machine keeps its place, and its parts count,
  30 min after it was last measured near; a part this node was named for is kept 24 h after it
  was last named. In simulation a neighbour off 15 minutes in every three hours made the other
  policies fetch, shed and fetch back 15-27 parts in two days; with both holds, none.
- **Near is MEASURED**: the windowed-minimum round trip PEX keeps per peer (≤ 30 ms), never the
  coordinate. In scope only (private mode's pool).
- **Progress keeps a place**: a machine named for parts it never fetches (its own budget, disk
  or metered link refuses, and nothing gossiped says so) is passed over after #231's patience.
- **The header is the plan's input**: ceilings are weighed with the model's cost curve, read
  from its header, which a node fetches only to route the model or fetch a part — so a near
  machine holding none of it never planned at all. Each pass learns the header of an asked-for
  model a near machine holds part of (at most two, HuggingFace, not offline or metered).
- Below urgent disk pressure only: a near chain makes a split fast, carrying makes it possible
  (and so does a far chain, #346, kept at any pressure for that reason).
- **Used for being faster, never for being near** (#560, 2026-12-07, `docs/plans/lan_by_speed.md`).
  Before, a near chain was taken whenever the near machines could carry the model, every near hop a
  flat 30 ms. This laptop's `node.log` (884 plans 11-07 → 12-06) had 35 near plans, all this laptop
  + its home server: Qwen3-14B at 417-421 ms a token with every layer on processors — the episodes
  with the laptop's card counted out, while AU's 3060 held it whole (`card=40` of 40) — and the 27B
  one layer of room (63 of 64) from a ~588 ms near chain against the 221 ms far plan. Now a near
  chain with processor layers gives way where the cards in scope already hold every layer it would
  run on a processor to `shed_target_replicas` (each layer's card copies held at their 6 h maximum),
  or where a far alternative (far chain, a card holding it whole, one machine alone) costs a token
  under HALF of it on what the two do not share — half, not 3/4, because a static price ranks routes
  poorly (the 14B's far split priced 172 ms, measured 17-19; stated processor speeds 1.66× off a
  measured one), and never on a total (#318). Giving way plans nothing, so card ranges keep the near
  cards' runs (#506) and processor computers take only what cards leave short (#532). A changed
  verdict waits 30 min; the plans weighed touch no lease (a far machine never asked to fetch must not
  lapse). Near hops: half the pair's measured round trip (`pair_min_rtt_ms`, rounded up to 1 ms; a
  pair nobody published — private mode publishes none — at the triangle bound through this node) +
  a stated 5 ms visit until K3 measures one. Prior art: prima.cpp drops a device that costs more than
  it saves; Petals' 0.75 move margin. Guards: `near_chain::tests::{a_near_hop_costs_its_measured_round_trip,
  the_14b_on_two_processors_gives_way_to_the_card_holding_it, the_27b_one_layer_from_a_near_chain_plans_the_far_cards,
  gemma_4_12b_leaves_the_processors_and_keeps_the_laptops_card_run,
  between_processors_the_faster_by_twice_wins_on_what_is_not_shared, a_changed_verdict_waits_out_its_hold,
  a_near_chain_on_processors_gives_way_to_a_card_in_reach_after_its_hold}` — each red with its mechanism
  off (12-07). A/B `SWARMLLM_NEAR_VS_FAR=0`.
- **Fewer layers on processors: three quarters is enough** (#667, 2026-12-22). The factor of two was asked of
  every far alternative, one wholly on cards included; the design meant it between chains that both run on
  processors, whose stated speeds it allows for. This laptop's log (12-21 10:25Z, 12-22 03:54Z): the 27B split
  over this laptop's card and Australia's, held whole, was priced 214 ms a token with no layer on a processor
  (Australia's machine alone: 237) and lost to 392 ms of this laptop and its home server with 37 of 64 layers on
  processors, so the near chain was planned — layers 11-64 here, eighteen parts to fetch — while that split was
  answering at 7.7-14.1 tokens a second (392 ms a token is 2.6 before any guess). A price for cards errs the
  other way: they are stated 1.7-3x slow on large layers (K3). Now a far alternative running FEWER layers on
  processors wins at `MOVE_AT_MOST` (3/4), the margin `worth_moving` already moves a chain onto cards at; any
  other still has to cost under half. The log line names `far_processor_layers`. The replica-target rule above
  could not help: at a target of 4, three cards never hold every layer to it. Test
  `a_split_over_far_cards_need_not_be_twice_as_fast_as_processors_nearby`.

**Evidence.** `coverage::near_chain::tests::*` — the reported fleet shape (this node 16 layers,
the LAN box 20 holding parts 2-6, a far peer holding everything): the chain is this node 0-12 and
the box 12-32, and parts 0-2 are offered and started where routine replication offers nothing;
nothing with the box far or nobody asking; prune keeps a MIDDLE part of the segment (an end is
kept by prompt privacy anyway — #876's first test passed without its rule that way) and sheds one
outside it, and an urgent disk takes it; a complete three-segment chain is not rebalanced into
two; a neighbour that drops off keeps its place until its 30 minutes lapse; a named part is kept
until its day lapses; a stalled machine is passed over and one that gained a part is not; private
mode; an unknown ceiling; the header rule; and the planner alone — two machines moving at once,
a split inside a part, a machine without the disk for its segment.

**Layers LOADED outside the segment are given back (2026-10-21).** The rig's third run: the
near machine named 12-22 still held layers 0-12 loaded from the first request (it had led a split
with a far machine), and a router holds a peer to its room BESIDE what it has loaded
(`scheduler::PublishedRoom`: 2.4 layers) — so the chain was never planned and the second request
went B + far again. A machine kept busy never reaches the 5-minute idle window. A Petals server
serves only the span it chose (`block_selection.py`) and clients route over what is served; here
a near machine whose loaded layers reach outside its segment of a chain every machine HOLDS — each
part of each segment on its machine's disk, this node's included, fetches not counted
(`chain_held_by_its_machines`) — gives them back once idle past the conversation gap
(`CONVERSATION_GAP_SECS`, 120 s) — `near_chain::loaded_outside_near_segment`, asked by
`try_idle_vram_unload` — then leaves the model to the ordinary rule for 30 min, Petals'
hysteresis, so a router that still prefers the old route (a far card faster than the near
processors) is not fought every conversation. (It skipped a deliberately held model until 2026-11-02, when holds stopped governing memory at all.)
**Each give-back after the first doubles the hold** (2026-12-02): a second give-back can only follow a router
planning the range outside the segment AGAIN, i.e. preferring the old route. That day all sixteen give-backs of
Llama 3.3 70B's 0-25 here were loaded back by the very next request (one at 19:51Z cost 9.3 s of a 19.9 s first
token) while its near chain (0-13 here, 13-80 mostly on a far processor) was never planned; their ~10-minute spacing
came from rigs restarting the node, which clears the in-memory hold, not from the hold failing. So 30, 60, 120, then
240 min at most (`OffSegmentRelease::after`, Akka/Pekko `CircuitBreaker`'s capped exponential backoff, as
`dsd_flow::flow_retried_after`); a give-back 4 h after the last hold ended starts over. The give-back's log line
carries `held_off_mins`. Test `a_give_back_the_router_undid_holds_the_model_off_twice_as_long` (red with the doubling
off); A/B `SWARMLLM_OFF_SEGMENT_HOLD=fixed`. **Verified on the live node** (2026-12-02, `~/swarmllm-gate/hold_1202/`,
main `d3b8ad156`, the 70B on the planner's own route): a 32-token ask at 20:57Z, given back at 21:01:07Z with
`outside_near_chain_segment=true … held_off_mins=Some(30)`; the router loaded 0-25 again for the next ask once the hold
ended (21:32Z), given back at 21:36:07Z with `held_off_mins=Some(60)`. Tests
`layers_loaded_outside_this_computers_segment_are_given_back`,
`a_segment_still_being_fetched_keeps_what_is_loaded`; each of the four conditions toggled off →
red. **A peer's segment counted only once HELD** (security review, v0.3.247): the chain had been
read complete with a PEER's parts in flight, and `peer_shard_downloads` is only that peer's word —
any near machine could have this node give its layers back at 120 s instead of the idle window,
and no router plans a part still on its way either. Test
`a_peer_segment_still_being_fetched_keeps_what_is_loaded` (red with the old check).
**Never for a FAR chain (2026-12-22, FUTURE_WORK #671).** The rule makes room for a NEAR split; what a far chain's
segment would replace is another route over the same far machines. Llama 3.3 70B was asked three times in 11 minutes on
one route (here → Australia → a processor `[65,70)` → a Mac `[70,80)`): first tokens at 165, 19.3 and 65.2 s. That
processor had read its slice in 159 s, gave it back at 04:44:59Z after 125 s idle
(`outside_near_chain_segment=true held_off_mins=Some(30)`) and read it again (14.9 s) inside the next request's 18.4.
Each computer of a route pays once per hold, so a person waits up to once per computer. The sixteen undone give-backs of
12-02 were a far chain's too. `Reach::Far` now keeps what is loaded for the ordinary idle window. Prior art: a Petals
server moves only where the swarm gains (`should_choose_other_blocks`); Ollama's `keep_alive` is 5 min. Test
`a_far_chains_segment_takes_no_loaded_layers_back`; A/B `SWARMLLM_OFF_SEGMENT_FAR=1`.

**End to end** (`examples/near_chain_rig.sh`, 2026-10-21; TinyLlama capped at 735 of its 980 MB on
every holder; two far holders 200 ms away by netem on their QUIC ports — with ONE, a single request
raised the routine replica target to 2 and the control fetched the part too; 160-token replies,
because for nine tokens the router rightly keeps a warm far route over a near cold load):

| Run | Part 1 fetched | Second request | 160 tokens |
|---|---|---|---|
| near chains on | by one near machine (score 4500; replication at target 1), which then gave back its idle 0-12 | the two near machines (TH,TH) | 13.9 s (first, with a far machine: 40.0 s) |
| control, `SWARMLLM_NEAR_CHAIN=0` on the near machines, same binary | by nobody in 1512 s | a near and a far machine (TH,AU) | 36.8 s (first: 41.4 s) |

**A change must keep**: both passes ask the one chain; in-flight counted as held; the holds
deadlines, never an `Instant` set in the past (a just-booted host cannot represent one).

**Where the near machines cannot carry it, the chain is planned over every machine in scope
(2026-10-25, #346).** Llama 3.3 70B Q4_K_M (80 layers), asked at 10:48Z with every peer on
v0.3.253 (request `5a383498`): four holders 300-410 ms apart but for this node's LAN box, none
able to run it — this node [0,17) (room for 22), `99aafc41` [0,13),[43,44),[73,80) (23),
`aa3d1e66` [13,73) (35 at face value — the 80 its v0.3.253 ceiling claimed was #344's defect), `96842635` [17,43),[44,80) (7). No near set could
carry it, so no near chain; and carrying's count SUMMED each holder's own figure (the smaller of
the distinct layers it held and its ceiling), counting a layer once per holder: 21 + 17 + 35 + 7
= 80 of 80 "carried" while a maximum flow from layers to holders places 67. `copy_carries_model`
was false everywhere, nothing fetched, and the replica count shed the Mac's middle parts (21
layers at 10:48Z from 40 at 08:38Z) — the one holder with room to spare there. Two changes:

- **`scheduler::layers_carried` is a maximum flow** — each layer given to ONE holder of it, none
  past what it could take (Edmonds-Karp over stretches of layers held by the same computers, so
  the network follows the ranges). It is also the planner's "room for about N of its L layers",
  which read the same overcount. Test
  `scheduler::tests::a_layer_held_by_several_computers_is_carried_once` (four holders of the same
  ten layers carry 20 of 28, not 40; the 70B's holders 67, not 80).
- **`compute_near_chain` falls back to `Reach::Far`** — the same plan (`plan_over`: one run per
  machine within its ceiling, fewest segments, fewest parts, rendezvous ties; leases and holds
  unchanged) over `machines_in_scope`, where the near ones `CannotCarry`; a machine able to run
  the model whole is still carrying's. Prune keeps a part of the far chain planned NOW at ANY
  pressure, as carrying's copies are — it is how the model runs at all — and a near chain's, or
  one named only within the day, below urgent (`copy_in_near_chain` → `ChainPart`): the day's hold
  rides out a neighbour that flaps, never a full disk — the first cut kept a dissolved far chain's
  part at urgent pressure for 24 h, which
  `prune_keeps_the_copies_that_carry_a_model_until_another_holder_can` caught. A far machine
  stating no ceiling yet (connected a moment ago) is planned without — the far set differs per
  observer anyway, and aborting on every newcomer would hand a large swarm's model back and
  forth between the chain and carrying; a NEAR one still stops the plan (test
  `a_far_chain_is_planned_without_a_machine_that_has_not_stated_its_memory`). A machine that
  could run the model whole survives the cut to `MOST_MACHINES` whatever it holds — the cut ranked
  by layers held, so ten holders of a part each hid it and a far chain was planned for a model one
  machine could run (v0.3.254's pre-release review; test
  `a_machine_that_could_run_the_model_whole_is_never_cut_from_the_count`, red without it). **Carrying stands
  down while any chain is planned** (`chain_planned_for`, asked by `needs_carrier` and `copy_carries_model`): a carrier
  fetching in model order beside the chain fetched what the chain did not use, and its per-holder
  keep held all 62 layers of a holder with room for 7. A machine with no header learns it when
  the model's weights alone outgrow every in-scope ceiling and any in-scope machine holds part of
  it. Test `machines_far_apart_that_only_together_can_run_a_model_plan_one_chain` (this node 20,
  a peer 250 ms away 16, a holder 200 ms away 12: chain holder 12 + this node 20, its five parts
  offered and kept, carrying down; controls: a machine able to run it whole, ceilings short).

This is Petals' placement (Borzunov et al. 2023, arXiv 2312.08361 § 3.2;
`petals/server/block_selection.py` `choose_best_blocks`): each server one contiguous span sized to
its memory, over the blocks the swarm covers worst. Petals moves a server only when a simulated
rebalance leaves the old throughput below 75% of the new (`should_choose_other_blocks`,
`balance_quality`); here a complete chain moves only onto cards, at the same threshold (#356,
below). **What it does not do**: measure distance inside a reach — each segment is priced at the
reach's bound (30 ms near, 300 ms far), and the router prices the chain it is given; and agree
where machines see different peers (a partial mesh): each plan's fetch is bounded by one
machine's ceiling, and both settle on what is then held.

**And where one machine runs it whole beside its processor (2026-11-14, #318).** The far pass ran
only where the near pass `CannotCarry`. A machine whose own memory covers the model with its
processor's help (Australia's 3060 for the 70B: ceiling 80, card 22) ended at its near pass —
`whole_us <= chain_us` over itself alone, `OneRunsItWhole` — and planned nothing, while every
machine short of the model reached the far pass and planned the chain of cards (this node:
since 02:53Z: here 0-13, Australia 13-36, the US 3080 Ti 36-59, the US 5080 59-80, 510 ms a
token by stated speeds).
One plan computed alike is the design, and on two machines it was two answers. Now the near
pass's `OneRunsItWhole` goes on to the far pass, which weighs that run against every far chain
(`plan_over`'s `whole_us` over every machine in scope); only a near CARD holding the model whole
ends it there (`Planned::ACardHoldsItWhole` — no chain of cards beats one card, and the far pass
would answer the same). Petals' `block_selection.py` has no local-only answer either: a server
chooses its span over every server's announced span. Test
`a_machine_that_runs_a_model_whole_only_beside_its_processor_still_joins_a_chain_of_cards`
(nothing near; this node and the far holder each run 32 layers, 12 on a card and 20 at 125 ms
a layer: the three-card far chain, ~0.9 s against 2.5 s, is planned and this node fetches its
card's segment; control at 20 tokens/s: running it whole wins, nothing planned). **What it is
not**: the cause of the US 3080 Ti never fetching its segment — it states `ceiling=46` (every
line this node logged, 11-05 → 11-08), short of 80, so its own near pass already went far; that
stays open in FUTURE_WORK #318.

### Cards first: a chain is priced by the speeds its machines state (2026-10-26, #356)

**Why.** A machine's ceiling (`NodeCapability::model_memory_ceiling_mb`) is its card PLUS the
system memory the swarm may use beside it (#344), and the plan filled ceilings — fewest segments —
without asking which device a layer would run on. A layer beside the card runs on the processor,
several times slower: the 70B's split here (#350's live check, 2026-10-26) put 9 of this node's 21
layers on the card and 12 on the processor, every token. With more machines, the same model fits
on cards alone; the user's aim (2026-10-26): "once the swarm grows large enough nodes won't need
to use both GPU and CPU — processing spread by speed".

**Research.** Petals sizes a server by its accelerator's memory only
(`server.py::_choose_num_blocks`; CPU only without a GPU), picks spans by throughput, and moves a
server when a simulated rebalance clears `balance_quality` 0.75. Parallax (arXiv 2509.26182)
water-fills layers by compute (`x_i = min(c_i, λ·F_i)`, memory-capped) and re-places on coverage
loss or load imbalance; Helix (arXiv 2406.01566) solves placement once as a max-flow MILP; exo
and llama.cpp's RPC split by memory. None has a processor share beside a card to weigh, so the
trade between processor layers and extra hops is ours.

**The rule** (`near_chain::plan_chain`, `Planner::{compute_us, hop_into_us}`, `Devices::of`,
`worth_moving`; the hop, the segment allowance and the move bar as amended by #318 below).
Each machine's devices come from what it advertises: a card where its models run on one
(`models_run_on_card`), holding `layers_that_fit(card_budget_mb)` on the model's CARD curve
(`NodeCapability::card_budget_mb`, 2026-11-30: the spawn's card budget with the LEAST other programs
held over 6 h — counted only once this node's own card charge has stood 5 min (`CHARGES_SETTLE_FOR`; a
load is charged before it allocates, so `used − committed` reads ~0 while it loads; the kubelet's
`eviction-pressure-transition-period`; test `a_loads_moment_is_not_the_least_other_programs_held`) —
never above the card; `gpu.vram_total_mb` from an older machine — by total memory a
12 GB card was planned 44 layers of Qwen3.8-27B where its load placed 32 at 9,840 MB free, an 8 GB
card with a 6,676 MB budget 30 where ~24 fit; Kubernetes' node Allocatable, apart from
`card_room_mb`'s room now; test `a_cards_run_is_sized_by_its_budget_not_its_whole_memory`, red on the
total), the card's layers the first of any run it is given as
the loader places them; card layers at `est_tokens_per_sec_7b`, the rest at
`processor_tokens_per_sec_7b` (a machine without a card: every layer at its stated speed), each
converted by `scheduler::stated_layer_ms` — the routers' own `prior_ms_per_layer` arithmetic,
`UNKNOWN_COMPUTE_MS` for a speed not stated. A chain's price is each segment's hop (30 ms near, 300
ms far: the 70B's far holders measured 300-410 ms) plus each layer on its device; the search is
exact over (position, machines used) as before, minimising (price, parts fetched), with a card's
end added to the ends worth trying and room for one segment past the fewest the CARDS allow. So
where the cards can carry the model, a chain on cards alone wins once its processor layers saved
outweigh its extra hops; where they cannot, the processor fills the gap. Machines stating no
speeds price every layer alike: the fewest segments, unchanged. `plan_over`: a CARD that holds the
model whole leaves it to the ordinary rules; a machine that runs it whole only with its processor
competes: where it costs no more than any chain — priced whatever its disk, as carrying
chooses who fetches — the model is carrying's, as before. A
complete chain is kept unless a chain with fewer processor layers costs ≤ 3/4 of it
(`MOVE_AT_MOST`, Petals' threshold): speeds are static tables (no jitter to chase), a move is a
download, and the 24 h part hold already stops a flapping set re-fetching.

**Evidence.** Tests `a_chain_runs_on_cards_where_the_cards_can_carry_it` (cards 10/12/10 of 32
layers: three card segments, 154 ms, against two segments with 10 processor layers, 304 ms;
controls: at a far hop the two-machine chain wins, and machines stating no speeds plan the
fewest segments), `a_complete_chain_moves_only_onto_cards_and_only_for_a_quarter_off` (since
#318 `…_its_slowest`), and
`a_complete_chain_moves_onto_cards_that_can_carry_it` (this node and the near peer complete the
chain with 4 processor layers each at 1 token/s: planned onto three cards, 108 ms against 323,
the third machine fetching the two parts between; control at 6.3 tokens/s, 108 against 113: kept).
`a_complete_near_chain_is_never_rebalanced` still holds for machines without cards, and
`coverage::tests::the_chosen_carrier_fetches_only_what_closes_the_shortfall` pins the one-machine
rule's disk aside (gotcha #973: priced through the plan's disk filter, a machine able to run the
model whole with a full disk stopped counting, and a chain took carrying's case). Red checks: the
card ignored → both card tests red; no move → both move tests red; the one machine priced by its
disk → the carrying test red. The INFO line
gains `price_ms` and `processor_layers` (DIAGNOSTICS.md). **Left**: within the slack a chain
leaves, layers are not spread in proportion to speed (Parallax's water-filling) — the router
already chooses the fastest route among holders at request time, which is where that spread
pays.

**Amended by #318 (2026-11-05): a far chain is priced as the router prices it, every card may
join, and a move is judged on the slowest machine.** Measured on the live node at `-v` with one
70B request (`~/swarmllm-gate/deep/fr/s318/`): the US 3080 Ti (`ceiling=46, card=22`) was WEIGHED,
never filtered, and lost for three reasons. (1) Every far segment cost a flat 300 ms, a lone
machine's too — so the Australian 3060, holding all 80 layers, was "held" alone at 1448 ms, though
the router ran here 0-15 + AU (a whole-model hand-off pays the network once a request, not a
token). (2) The search allowed one segment past the fewest the CEILINGS allow — AU's 80 made that
1 + 1 — so where the cards cannot carry the model a third card was never tried. (3) The 3/4 bar
was laid on the SUM of a token's price; Petals' `block_selection.py::should_choose_other_blocks`
(read 2026-11-05) compares `throughputs.min()` before and after — the BOTTLENECK, which is what a
stream of checks runs at (each machine works on a different chunk). Now: (1) a far chain's hops are
the router's own — `scheduler::hop_one_way_ms` (half the coordinates' round trip; `led_hop_ms`
calls it too), each segment's hop from the one before, the tail's back to the head included, none
for a lone machine; a machine with no usable coordinate pays `FAR_HOP_MS`; a near chain keeps 30
ms a segment (`Hops`, the memo keyed by the previous machine and the head). (2) Where the cards
cannot carry the model, the allowance counts every card, up to `MOST_CARD_SEGMENTS` (3), plus one.
(3) A complete chain moves only to fewer processor layers, a lower price, AND a slowest machine at
most 3/4 as slow (`ChainPrice::slowest_us`): the price keeps every reply from getting slower, the
bottleneck keeps a move for a gain worth a download. A published coordinate is the peer's own
word: `NetworkCoord::is_usable` refuses one our Vivaldi could never produce (a height under
`MIN_HEIGHT_MS`, a position past `MAX_COORD_MS`), and a forged one inside those bounds cannot make
a hop through it cheaper than the direct one by more than its height — the planar distance obeys
the triangle inequality. Evidence: `a_far_chain_prices_its_hops_by_the_coordinates_and_takes_in_a_third_card`
(the live figures: held = here 0-15 + AU, ~1018 ms, against AU alone 1448; best takes the US card
for 22 layers, ~786 ms, slowest machine 447 against 855 ms → moves; control without coordinates:
the three-card chain is not the cheapest), `where_the_cards_cannot_carry_a_model_every_card_may_join_its_chain`,
`a_complete_chain_moves_only_onto_cards_and_only_for_a_quarter_off_its_slowest`, and
`a_complete_chain_moves_onto_cards_that_can_carry_it`, whose old control (6.3 tokens/s, 108
against 113 ms, kept) now moves — its slowest machine 27 → 7 ms — and whose new control (20
tokens/s: the complete chain the cheaper a token) is kept; `netcoord`'s
`a_coordinate_this_code_could_never_produce_is_not_usable`.

## A split with no drafter fetches one (2026-10-22, #134)

**Why.** On a long link a split's speed is the tokens each round keeps, and the round costs
about the round trip whatever it carries (TH↔AU receipts: ack 417 ms median against a minimum
RTT of ~395-411 ms). With a same-family small model guessing, a round keeps 3-6 tokens; with
none, one. `engine_drafter::chosen` picks only among models held WHOLE here, so a node that had
never fetched a small model never guessed with one. Replayed on Qwen2.5-Coder-7B's own replies
(`examples/spec_coverage.py`, `spec_best_tree.py`, 2026-10-22): the 1.5B's top-1 coverage 0.793
against the 0.5B's 0.735, a chain of 4 kept 3.21 tokens against 2.81, a best tree of 64 6.24
against 5.18 — the larger drafter keeps ~20% more, so the largest that can draft is fetched.

**The rule** (`pipeline::engine_drafter`, `auto_manage/coverage/drafter.rs`):

- **The trigger is a split that guesses**: `note_split_wanting_a_drafter` (DSD, before its
  rounds; a led split's requester when the head would take guesses) records the target in
  `state.models.drafters_wanted`, and wakes the download pass when none is held. Not where the
  owner named a drafter. Where one is held (found, or refused for memory — the room rule's
  business, #275) the record is refreshed, so the drafter is kept while splits keep USING it,
  not 7 days after the last miss (review, 2026-10-22) — and since 2026-10-24 (#331) it is
  written there too, not only refreshed: the pass may have a LARGER one to fetch. Recorded only
  on a miss, a node holding a small model for any other reason (the owner's, one it serves for
  the swarm) never reached the pass and guessed with that model for good.
- **A held drafter is replaced only by a larger one, fetched beside it** (#331): where one is
  held, `drafter_to_acquire` fetches only a candidate larger by `size_proxy` than it — never a
  copy of the same size, whose cheaper guesses a flow turned into waiting (Q8_0 against fp16,
  2026-10-23) — and the answer is `DrafterToAcquire { held, next }`, so the held one is kept
  on EVERY step (headers learned, parts arriving) by construction, not by each consumer
  remembering it: prune and the download pass ask `DrafterToAcquire::keeps`. It is let go once
  the larger one is held whole and `chosen`, which makes that one `held` — a rolling update's
  surge (`maxUnavailable: 0`: the new copy ready before the old stops). The old answer was one
  of `Held` / `Fetch` / `LearnHeaders`, none of which could keep one model and fetch another,
  so a node that fetched the 1.5B under 0.3.248's quarter kept it after 0.3.249 allowed the 3B
  (18.1 against 16.0 tok/s on the real link, `docs/invariants/scheduling.md` § "A tree that
  flows"). Once let go, the old one is pruned like any model held whole (kept below urgent
  pressure, `completes_model_here_counting`) — nothing deletes it on purpose.
- **One choice**: `drafter_to_acquire` is `chosen`'s own size rule (`largest_that_can_draft`,
  half the target for a small drafter on a node with a card since 0.3.249, `within_reach`) and vocabulary check (`could_draft`), over the registry's models of
  the target's manifest family that this node does not hold whole — but only once every likely
  candidate's header is here (`LearnHeaders`, two a pass, largest first, through
  `ensure_model_geometry`'s cooldown), so a header learned later cannot turn up a better drafter
  after the parts were fetched.
- **Small things only**: ≤ `MOST_DRAFTER_BYTES_TO_FETCH` (2 GiB — a 3B at Q4, a 1.5B at Q8).
  A quarter of a 70B target is a 17B, and no design for split speed may need a user to hold a
  large model (user, 2026-09-28). A drafter the owner holds is still chosen at any size.
- **The download pass's own gates** (`may_adopt_unasked`, shared with the runs of #669; `may_fetch_as_a_drafter` adds the header): not a backup artifact, not a
  refused family, the canonical upload settled, not off by policy, no part the owner deleted
  (scoring never fetches one back, so such a model would be named and never come), trust ≥
  `DemandVerified` or pinned (what adopting a model requires) — content is not judged (#389 (c));
  offline and metered connections fetch nothing (the pass's own `metered_hold`).
- **Both passes ask one answer** (gotcha #795): the download pass fetches
  `parts_of_a_drafter_to_fetch` past the replica target and the ring (a drafter must be HERE;
  the target counts the swarm's copies) with `CARRY_BONUS`; prune keeps `copy_drafts_for_a_split`
  below urgent pressure — the held chosen drafter (`DrafterToAcquire::held`) or the one being
  fetched, for any target wanted within `DRAFTER_WANTED_FOR` (7 days). Each target's answer is
  cached 60 s (`DrafterBook`) and prune reads only that: it asks of every part it holds.
- **Known cost**: the manifest's family is coarse (`ModelArchitecture::Llama` covers several
  vocabularies), so for a Llama target every small Llama-tagged model with an origin is a likely
  candidate whose header (a few MB) is learned, two a pass, before the first fetch. The
  vocabulary check stays the final word.

**Evidence.** `coverage::drafter::tests::the_drafter_a_split_lacked_is_fetched_and_kept`: a
three-part model two nearby peers hold, its replica target met, is offered and started only once
a split wanted a drafter (control: nothing offered), a MIDDLE part is kept at 0.9 and shed at 0.99, and shed at
0.9 once nothing wants it — with the download rule off nothing is offered, with prune's rule off
nothing is started (the download pass fetches only what prune keeps).
`every_split_that_guesses_keeps_its_target_wanted` (with an owner-named drafter as the null control), `a_model_the_owner_deleted_a_part_of_is_not_fetched_to_draft`.
**End to end** (`split_rig.sh repeat` with `FETCH_DRAFTER`, dev build, both nodes on the processor, 2026-10-21): A held
part 0 of Qwen2.5-Coder-7B and only the 0.5B Q8's manifest and header, B parts 1-7 and the 0.5B whole. 18:59:07 the
first split noted it had none; 19:08:36 the trust update promoted the 0.5B (one holder in a two-node swarm); 19:09:53
the download pass fetched it; both parts over P2P from B by 19:14:00; the 19:17:29 split ran
`drafter=qwen2.5-0.5b-instruct-q8-0`, 39 of 51 guesses kept. A fetched no part of the target (its policy off). The first
run FAILED for the trust floor alone: a model is trusted only by the update every 10 min, the first 10 min after start
(gotcha #930) — that run lasted 8.
`only_a_small_model_is_ever_fetched_to_draft`: a 4 GiB candidate of the family is not even
named for its header (red without the cap). `engine_drafter::tests::a_drafter_is_fetched_only_once_every_likely_header_is_here`
(red with the header rule off).
**The replacement (#331)**: `a_node_holding_a_drafter_fetches_only_a_larger_one` (a held 0.5B gets
the 1.5B, headers first; a held 1.5B gets nothing — never a copy of the same size),
`an_answer_keeps_the_drafter_held_while_a_better_one_comes`,
`a_drafter_being_replaced_is_kept_until_its_replacement_is_held` (both kept at 0.9 while the new
one's parts are offered, the old one shed once the new one is held) and
`every_split_that_guesses_keeps_its_target_wanted` — all four red with the size rule, `keeps` and
the widened trigger switched off, the other 21 green. End to end (`split_rig.sh repeat`,
`DRAFTER=qwen2.5-0.5b-instruct-q8-0 FETCH_DRAFTER=qwen2.5-coder-1.5b-instruct-q8-0`, the coder-7B
target, dev build, both nodes on the processor, 2026-10-24): replies at 06:37 and 06:50 guessed
with the 0.5B; 06:46:05 the pass logged `replacing="qwen2.5-0.5b-instruct-q8-0"`; the 1.5B's 4
parts arrived 06:51:58-06:58:47 (B's `Minimal` upload cap, 1.25 MB/s a part — #335) while the
0.5B kept serving; the 07:02 reply guessed with `drafter=qwen2.5-coder-1.5b-instruct-q8-0`. The
first run failed on timing alone: its last reply came before the last part, and DSD had stepped
aside for one reply after a γ = 0 round (`dsd_controller::REPROBE_AFTER`, 600 s) — so the rig
waits for the parts before its last reply, and replies 610 s apart.

**A change must keep**: one choice with `chosen`; the byte cap; both passes asking
`copy_drafts_for_a_split`'s answer; the parts through the shard system like any other part
(from peers, or the origin's byte ranges where the shard system already allows them), never a
whole file.

**Left** (FUTURE_WORK #134): a fetched drafter later refused for memory at request time does not
lead to a smaller one; a family the swarm holds no small model of (the HuggingFace catalog) is
not looked for.

## A model's weights are its header's, on every node (2026-10-07)

**What happened.** `ModelProcessPool::footprint_inputs` — the one source of a model's memory
footprint, for admission, the local planner (`segment_cost_curve`), the model list
(`estimated_vram_mb`, `fits_on_gpu`) and `would_fit_on_gpu` — took a model's weight bytes from the
shard FILES on this node's disk, and `segment_shape` charges a segment those bytes over ALL the
model's layers. That is the model only on a node holding all of it:

- a node holding NONE of a model still has its header — routing fetches it to price peers
  (`ensure_model_geometry`) — and was charged no weights at all: our node's list showed Qwen 3.5 9B
  needing 1346 MB and Qwen3-30B 1092 MB, both `fits_on_gpu: true` (2026-10-07, v0.3.229);
- a node holding PART was charged about that part's share of its part: `xlam-2-3b` held 2 of 4
  parts, 951 of 1840 MiB on disk, so a segment of the half it held was charged about half its
  weights — an under-charge at admission on exactly the partial holders a split uses;
- and the same disk read made the first cut of #230's peer pricing compute nothing on a coordinator
  holding none of the model (gotcha #803).

**The rule.** The weights are summed from the header's tensor table
(`split::tensor_byte_size`, the size the tables are cut by): a property of the MODEL, identical on
every node, and what a load's shards carry. Measured against the files on a node holding whole
models: TinyLlama 636 vs 638 MiB, Mistral-7B 4170 vs 4170 MiB. Test
`a_models_weights_are_its_headers_whatever_this_node_holds` (none, part, and a segment's share of
the WHOLE model; red with a disk sum restored).

## The card is read through one NVML session, bounded (2026-10-05, 2026-11-21)

**Why one session (2026-11-21, FUTURE_WORK #490).** Under WSL2 every `nvidia-smi` the node started
left ~15 KB of Windows' non-paged kernel pool behind: 5,000 launches in 222 s grew it 534.3 → 609.4
MB and it stayed, while the same readings through ONE NVML session in one process (5,000 each in
0.4 s) moved it +0.2 MB. The live node started ~9,500 a day (the card budget, the health monitor,
the split loader, the 30 s heat read) — ~140 MB a day. So `auto_manage::nvml` loads NVIDIA's library
at runtime (`libnvidia-ml.so.1`, WSL's `/usr/lib/wsl/lib/`, Windows' `nvml.dll` from System32 then
`NVSMI` — Ollama's search; the `nvml-wrapper` crate was left because its memory call has no v1
fallback), calls `nvmlInit` once and keeps it, and serves every reading `nvidia-smi` gave. Each
field was checked against `nvidia-smi` on this card (driver 621.24): `memory.used` is `_v2`'s
`used` (v1's counts the driver's 174 MB reserve), the target temperature the lowest of thresholds
`ACOUSTIC_CURR`/`GPS_CURR` within 40-120 °C, the cooling flags the clocks-event reasons 0x20/0x40.
⚠ An NVML call that answers NOT_SUPPORTED leaves its out-parameter as the last call wrote it
(`ACOUSTIC_CURR` under WSL2 kept the previous card's 45), so a field is read only on `NVML_SUCCESS`
(test `a_field_is_read_only_where_its_call_answered`). NVML opens no CUDA context, so the daemon
still holds none. The rules below are `nvidia-smi`'s, kept: the history names it.


**What happened.** At 18:52:06 UTC on 2026-10-04 a worker died of an illegal memory access and
the graphics driver began resetting the card ("UCodeReset TDR"); the reset finished at 19:06:16.
The node's re-plan logged "Starting pipeline execution" at 18:52:06.7 and its next line for that
request — "admitting model to GPU" — at 19:06:16.5, the second the driver came back: GPU admission
reads the card's free memory through `nvidia-smi` (`compute_vram_budget` →
`query_gpu_vram_free_mb`), and `nvidia-smi` does not answer while the driver resets. Every
`nvidia-smi` in the crate was a bare `Command::output()` — no bound — and several run on async
threads: the capability broadcast every cycle, admission, the dashboard's stats. During a reset
each one parks its thread for the reset's length, and each new call starts one more process
waiting on a driver that is trying to recover (FUTURE_WORK #220).

**The rule.** A reading waits at most 10 s (`nvml::READING_TIMEOUT`; `nvidia-smi` answered in
~90 ms, NVML in microseconds — the bound is generous on purpose), then `None` — the "unknown" every caller already handles
(admission charges no other program; the broadcast advertises 0 room; the dashboard shows nothing).
A call that outlived the bound is never followed by a second: while it is still in the driver the
next reading is `None` at once, and when it returns readings resume ("the graphics card answers
again after a stall", with the stall's length — which dates the reset in the node's own log). Every
call runs on the session's one thread, so two never overlap, and the session is never shut down
under a stuck call (NVML has no timeout, and a call stuck in the driver cannot be cancelled). Test:
`a_reading_that_outlives_its_bound_makes_the_next_unknown_at_once`; guard:
`the_card_is_read_through_one_nvml_session` (green on the tree, red on a planted `nvidia-smi` or a
second load of the library). The launcher (`src/bin/launcher.rs`) is exempt: it asks once, before
the daemon exists. Until #490 this was `vram::nvidia_smi`, a `BoundedCommand` that killed the
timed-out process and KEPT it (a process blocked in the driver dies only when the driver answers);
`BoundedCommand` still runs `busctl` and `powershell` that way (test
`a_reading_that_does_not_answer_is_unknown_and_never_asked_twice_at_once`).

**A card that works and that the library does not read (2027-01-02, FUTURE_WORK #839).** The 12 GB card of the swarm's largest computer was offered as
0 MB free from the minute its node restarted on v0.3.373, with no budget and no room stated, and wrote a 4B model at 91 tok/s when asked alone: NVML gave
no reading, CUDA worked. Nothing of ours had changed there since v0.3.370; the cause on that computer is not known, for nothing that crossed the wire said
it. What one missing reading did:
- *To its peers*: no card room (`vram_available_mb` 0), so a split gave it processor layers only, priced at its card's speed, while the plans for what it
  should hold took its whole card as free (`card_budget_mb` absent = the total).
- *To itself*: other programs counted as nothing; the loader kept no room for a conversation and refused no question for room.
- *To its owner*: nothing. The reading failed in silence.

Now `vram::card_free_mb` asks CUDA where the library is silent: `auto_manage::card_by_cuda` starts `swarmllm card-memory`, which opens a context, prints what
the card holds and ends, once a minute at most, never while a driver call is stuck. The daemon still holds no context (137 MB). Between two readings its own
models are followed by their charges: one unloaded since is not another program's. A load is charged before it takes its memory, so other programs are believed
to hold LESS only where the charge stood between two readings (`Read::of`), and an answer the charges moved across is asked again. A worker asks the context it
has (`loader::card_free_bytes`).
A wait for memory to come back (`process_pool`, `pictures_read`) still asks the library alone: it needs this moment's figure. The library's own number is said
once in the log and crosses as `NodeCapability::card_unread` (18 = the driver was updated and the computer not restarted since; -1 no library, -2 no answer).
To see it here: `SWARMLLM_FAULT_CARD_UNREAD=18`.

Prior art: Ollama 0.9 asks NVML, then CUDA's driver; PyTorch's `device_count` falls back from NVML to CUDA with a warning; llama.cpp asks CUDA alone. Ollama
now keeps its last figure where every reading fails.

**Placement while the driver is not answering (v0.3.230, FUTURE_WORK #220 (2)).** A worker started
on the card during a reset blocks in its context creation for as long as the reset takes, so
`vram::graphics_driver_not_answering` puts new workers on the processor
(`CpuReason::DriverNotAnswering`; promotion moves them back). It asks
`nvml::still_not_answering`, which reads the reader's state and never starts a reading or the
session — a placement question never queues behind the driver it is asking about — and only once
the stuck call has been stuck for
`DRIVER_NOT_ANSWERING_AFTER` (60 s). **One slow answer is not a reset** (gotcha #802): the first
draft of v0.3.230 acted on the 10 s bound alone, and in its gate (Windows up 151 h) the node's
`nvidia-smi` outlived it while a 9B worker handed back 5.3 GB; 34 ms later Mistral-7B — which fits
only on the card — went to the processor and was refused for lack of system memory, where v0.3.229
had served it. The driver answered within ~15 s (the safety kit's own readings). Windows detects
a hung card after `TdrDelay` (2 s) and gives threads `TdrDdiDelay` (5 s) to leave the driver
(Microsoft, "TDR registry keys"); a real reset that morning held `nvidia-smi` 4-8 s, while the one
the rule exists for (2026-10-04) held it 14 minutes — so the threshold separates them, like a
health probe's failure threshold. Test: `a_reading_that_outlives_its_bound_makes_the_next_unknown_at_once`
(its minute half: not stuck at 0 s past the bound's start, stuck past 61 s).

**Never on a runtime worker (2026-10-12, FUTURE_WORK #244).** `BoundedCommand::run` waited by
polling the child with a 5 ms `std::thread::sleep` — on whatever thread called it, and the
capability broadcast, admission and the dashboard call it from async tasks. On WSL with the card
busy `nvidia-smi` takes 2-6 s, and for that long the Tokio worker running it ran nothing else. The
network manager was the task stuck behind it: tokio 1.53 puts a task woken by another task in the
waking worker's LIFO slot, and "this LIFO slot is not currently stealable" (`runtime/scheduler/
multi_thread/worker.rs`), so idle workers could not take it. A split's segment replies sat
unread for 2.5-4 s, and the release gate's 12h row read 13-15 tok/s where it reads 24-27. Found by
sampling every thread of the stalled node (`examples/` has no copy; the method is
`docs/DIAGNOSTICS.md` § "Which thread is a stalled node sitting in") — the node's runtime worker
was in `clock_nanosleep` with an `nvidia-smi` child alive, not in the HF watcher that the stall's
timing first pointed at (a coincidence). A reading now waits through
`executor::without_starving_the_runtime` (`block_in_place` on a multi-thread runtime, so the
worker's other tasks — its LIFO slot among them — move to a fresh thread); NVML's session keeps the
rule. Tests: `a_slow_card_reading_does_not_hold_the_runtime_worker`,
`a_slow_bounded_command_does_not_hold_the_runtime_worker` (a 10 ms ticker on a one-worker runtime;
largest gap 506 ms without the fix). Its A/B switch, `SWARMLLM_NVIDIA_SMI_ON_RUNTIME`, went with #490.

From the rules file (moved 2026-11-29):

**`model::auto_manage::nvml`** is the only reading of the card — memory, temperature and cooling flags, target, name, compute capability: NVIDIA's library loaded at runtime, `nvmlInit` once a process, every call on ONE thread. A caller waits ≤ `READING_TIMEOUT` (10 s); while a call has outlived it, every reading is `None` at once, and the session is never shut down under it. A field is read only where its call answered `NVML_SUCCESS`. `src/` starts no `nvidia-smi` — under WSL2 each one left ~15 KB of Windows' kernel memory behind — and loads the library nowhere else: guard `the_card_is_read_through_one_nvml_session` (the launcher is exempt). A call stuck 60 s (`DRIVER_NOT_ANSWERING_AFTER`, #802; `nvml::still_not_answering`, which never starts a reading) makes `vram::graphics_driver_not_answering` true: new workers go to the processor (`CpuReason::DriverNotAnswering`, transient). **A wait never holds a Tokio runtime worker** (`executor::without_starving_the_runtime`, #244; test `a_slow_card_reading_does_not_hold_the_runtime_worker`). `vram::BoundedCommand` keeps the same rules for the programs still started (`busctl`, `powershell`).


## A card full of our own model is not pressure (2026-10-12, field report #035)

Prune's phase 0 narrowed a loaded model's shard window — "VRAM soft-unload" — whenever
`max(disk, used ÷ total card memory)` passed 0.7, pricing the model at its whole file ×1.15. Both
halves were wrong. A card is FULL of our own model whenever one is loaded — that is the point of
loading it — so the figure crossed 0.7 on every node with a model bigger than 70% of its card. And
a card/processor split model is charged only its card share, so priced at its whole file it was
always "too big" and always narrowed. The narrowed window keeps the first and last parts and some
middles, so this node could no longer run the model alone and its next request routed the middle
through peers — the report's 14B, on a 24 GB-class card, went from local to a pipeline through two
peers while the owner watched. It also retired workers that were serving.

**The rule.** `AutoShardManager::try_vram_soft_unload` narrows only when the graphics memory our
models are CHARGED (`ModelProcessPool::vram_committed_mb`, the one owner of that figure) exceeds
`compute_vram_budget` — what the card has room for NOW, which shrinks when another program takes
some. Then it narrows the LARGEST model with no request in flight
(`models_with_inflight_requests`, which asks `WorkerHandle::in_use`), to what the budget leaves
after the others, priced at that model's own charge per part (`vram_committed_by`). Never an
in-use model: reclaiming from a model mid-reply strands the reply (#93's rule for growth, the same
here). The choice is the pure `prune::card_room_to_give_back`; tests
`a_card_full_of_our_own_model_is_not_pressure`,
`room_taken_by_other_programs_is_given_back_by_the_largest_idle_model`. Ollama's equivalent never
narrows a loaded model for its own footprint either: it unloads idle runners when a NEW load needs
the room, and otherwise only after `keep_alive`.

**Measured end to end** with `examples/split_rig.sh softunload` (Qwen2.5-14B Q4_K_M whole on node
A, which runs auto-manage every 30 s; node B holds the middle parts, processor only). v0.3.235:
"narrowing shard window … window_shards=8 pressure=0.80" 4 s after the first reply's load, and the
second request took 23.2 s (it reloaded). Main: no narrowing in two passes, second request 9.6 s.
The rig prints both counts and the time; it did not reproduce the report's detour through peers
(FUTURE_WORK #250 keeps that).

**A promotion never narrows what a worker holds (2026-11-13, FUTURE_WORK #3 (j12)).** The
promotion back to the card is weighed on the WORKER's estimate (`promotion_weighed`:
`gpu_estimate_mb` less its own card share against the card's room), but the slow path of
`get_or_spawn_once` spawns the range the REQUEST named. Asked for a slice of a whole copy short of
the card, the replacement held the slice alone. The far computer of the real link's 14B split
(`real_link.sh` `TAG=j11`, with the new per-request peer snapshots `peers_seen.jsonl`): before the
first split it advertised `[0..48)` with 45 layers on its card and 2,042 MB free; the split asked
it for `[23..48)` seconds after its last whole reply — past the promotion's 5 s idle floor
(`VRAM_MAKE_ROOM_MIN_IDLE_SECS_DEFAULT`) — and after it advertised `[23..48)` alone, 25 card layers,
5,748 MB free; the next whole reply reloaded `[0..48)` with 17 layers on the card, and its
hand-offs ran 9-10 tokens a second for the rest of the session against 24 before. The same shape on
`TAG=j5`, `j7`, `j9` and `j10` (its forward read the range from disk, 868 ms). INFERRED from its
broadcasts — the far side's own log is not visible from here — and one of two mechanisms that fit
(prune's narrowing, below, is the other). `promotion_keeps_what_it_holds(held, asked)`: a
replacement spawned for `asked` must hold every range the worker holds; else the worker serves the
slice as it stands (it serves any run inside a range it loaded, #449) and is promoted by a request
for everything it holds. Prior art: Ollama never re-places a loaded runner while it can serve the
request (`server/sched.go`, `needsReload`). Test `a_promotion_for_a_slice_never_narrows_the_worker`
(red with the predicate always true). Why the reload placed 17 layers with 5.7 GB free is not
known from here; `gpu_vram_available_mb` and the snapshots read it after the release.

**A narrower ask moves the copy as ALL it holds (2026-12-24, FUTURE_WORK #461 (3)).** j12 refused the move outright, so a
copy short of the card stayed so for as long as it was asked for less than it held — and its own slowness is what made
plans ask less. The real link's 14B split (`real_link.sh` `TAG=n1224a`, Australia's 12 GB card on v0.3.358): its `[8..48)`
was loaded with 3 of 40 layers on the card at a moment when 2,489 MB stood free. The first reply asked `[8..48)`, held the
copy busy, and ran at 1.7 tok/s; the planner here, told 8.1 ms a layer, then took 26 layers itself and asked `[26..48)` for
the next six, each 12-14 s after the last, with 10,362 MB of that card free: 4.8-5.3 tok/s prose, 7.9-9.0 code, where the
laptop alone wrote 12-15. The next arm asked `[8..48)` first: loaded again from disk in 1,519 ms, 40 of 40 on the card, 0.59 ms a
layer, 20-23 and 36-54. **`promotion_spawns_for(held, asked, ..)`** now answers the RANGE the replacement is spawned for, and
`get_or_spawn_once` spawns that range: the one asked where it keeps everything held; the one asked for #571's slice; else the
held ranges and the ask as ONE run (`one_run_of`; with a hole, `None`: nothing nobody asked for is loaded to bridge it).
The run asked is then served from inside it (#449), so a tensor-parallel share, or `SWARMLLM_ELASTIC_SPANS=0`, keeps j12's refusal.
`PlannedHere::beside` leaves room for the plan's ranges outside that run. Two guards came from
its review: the move is weighed at the size it LOADS (`promotion_weighed` prices `segment`; the spawn's estimate of `[0..8)` would have
moved a copy grown to `[0..48)` onto a card with room for eight layers), and a copy is retired only where the new one's processor
share is taken too (`a_fresh_spawn_fits_in_place_of_the_worker`, as `grow_worker` asks): a peer's memory cap is below the owner's, so
its ask could have cost the owner a copy that worked. Two explanations were written down first and were wrong:
that the record of a split its LOAD made held it (`SplitByTheLoad`; a card that full would have been split at admission), and that
the finished reply still held the copy (the end of all seven replies was told to the peer). The far log was not readable: the
asked ranges are from our own log, the rest is the code. Prior art: Ollama never re-places a loaded runner it can serve from
(`needsReload`); Petals re-chooses a server's blocks as one run of the same length. Tests
`a_narrower_ask_moves_a_copy_to_the_card_as_all_it_holds`, `a_copy_placed_beside_a_full_card_moves_there_whole_for_a_narrower_ask`,
`a_grown_copy_is_weighed_for_the_card_at_all_it_would_load`, `a_promotion_for_a_slice_never_narrows_the_worker`; A/B
`SWARMLLM_NARROW_ASK_PROMOTION=0`; the move logs `DIAG: moving this model's worker to the card for a request that asks for less than it
holds`. Rig: `split_rig.sh overlap` with
`OVERLAP_STEPS="split free narrow narrow"`. Not yet seen on the link: the read after the release is Australia's `card_layers` in a reply that asks it for less than it holds.

**Except a slice WHOLLY on the processor (2026-12-10, FUTURE_WORK #571).** j12 guards a copy
with card layers. A worker placed wholly on the processor for want of the card has no card share
to lose, and a split's segment never asks for everything a worker of several ranges holds — so
under j12's rule it never left the processor. This laptop, v0.3.338: Qwen3.8-27B's first spawn
went to the processor beside the 70B's idle 8B drafter (15:01:09Z, `committed_mb=6753
budget_mb=6621`), grew `[0..7)`, `[8..21)`, `[63..64)` there; prune unloaded the drafter at
15:03:14Z (~5.7 GB of the card then free) and the three later requests asked this node only for
`[63..64)` — no "Graphics memory has freed up — retiring" line, 0.68-1.64 tok/s, the planner
pricing this node as a processor and routing the rest through processors in Italy, the US and
the LAN (root-cause read of `forward_direct` → `get_or_spawn` → `worker_should_return_to_gpu`;
the refusing line is `debug!`, not seen at INFO). `promotion_may_retire(held, asked,
a_processor_slice, switch)`: j12's rule, or a worker with `placed_on_cpu_because` set that holds
PART of the model (`split_for` → `Part`; a whole copy on the processor moves when asked whole, and a
peer's one-layer ask must not cost the owner's next reply a reload — review, 2026-12-10).
What the move drops ran on the processor; the next plan reads the card where the replacement
is. `DIAG: this model's processor worker may move to the card for the range asked` (debug). Test `a_processor_worker_of_several_ranges_moves_to_the_card_for_one`; A/B
`SWARMLLM_PROCESSOR_SLICE_PROMOTION=0`.

**A worker's idle time starts at its last reply's end (2026-11-13, pre-release review).**
`last_used` was stamped only in `register_response`, at a request's START, so a reply that ran
longer than a window read idle the moment it ended — two minutes into a long owner reply, the
narrowing below and the idle unload could take the model just used (peer work was covered by
`ServingGuard`'s stamp at its end, `serving_models.last_served_at`). `ResponseGuard::used_until_now`
(set by `register_response` alone; a peer's question still marks nothing, the 2026-10-18 security
review) stamps `mark_used_now` (`fetch_max`) when the slot closes. Ollama resets a runner's
keep-alive when a request finishes (`server/sched.go`, `finishedReqCh`). Test
`a_replys_end_starts_its_workers_idle_time_over_and_a_question_does_not` (red without the stamp).

**Nor a model that served within two minutes (2026-11-13, FUTURE_WORK #3 (j8)).** "Other
programs" is the card's used memory less our CHARGES, and a worker's pool keeps what it freed
until it has been idle `cuda_pool::IDLE_TRIM` (60 s) — a long reply's scratch, a speculative
check's buffers. Read inside that minute, the card counted our own freed memory as another
program's, the budget fell below what our models were charged, and phase 0 narrowed the model
that had just served: `restart_with_window` kills its worker, and the next forward spawns one that
loads only the run it names, from disk. On the real Thailand↔Australia link (`real_link.sh`,
TAG=j7, j5, j9, j10 — four runs, 11-13) the far computer's Qwen2.5-14B, whole on its 12 GB RTX 3060
after two or three hand-offs (advertised `(0, 48)`, 48 layers on the card), served the next
request's first split forward from disk (868-869 ms of a ~1,470 ms forward) and then advertised
`(24, 48)` alone; its next hand-offs grew back as a card/processor split, 45 then 44 of 48 layers
on the card, and ran 9.8-12.0 tok/s against 23-25 before. A diagnostics report from the same card
class (v0.3.239, 2026-10-16) shows "VRAM pressure: narrowed Qwen3-30B-A3B to 32 of 34 parts"
between two requests, and the next ones failing for lack of room. The far computer's own log is
out of reach, so the narrowing there is INFERRED (the kill-and-respawn-the-named-run shape is
`restart_with_window`'s, and only it and the idle unload end a worker unasked within seconds);
the next release's `disk_first` report and the peer list's `gpu_vram_available_mb` read it. Now
`prune::held_back_from_narrowing` holds back, beside the models in use, every model used within
`NARROW_ONLY_AFTER_IDLE_SECS` (2 × the trim) by `effective_idle_secs` — the idle unload's own
answer (`AutoShardManager::idle_secs_of`, one reading for both). Prior art: Ollama never shrinks a
runner inside its `keep_alive`; the HPA scales down only after its stabilization window; PyTorch's
caching allocator reports reserved above allocated for the same reason. Test
`a_model_that_served_within_its_pools_trim_is_not_narrowed`.

## The owner is told when the card has become slow to hand out memory (2026-10-01)

**Why.** The pool above and `card_pace` defend the node against a host whose fresh card
allocations have slowed; neither tells the OWNER, and the owner holds the only fix. On WSL2 the
slowdown grows with Windows uptime (#146's series: a few hundred MB of fresh allocations took
0.007 s at ~8 h, 2.3 s at ~24 h, 4.0 s at ~35 h, 8.8 s at ~49 h), and only a Windows restart
clears it. The dev PC then crashed twice under GPU load at 52-54 h of uptime — a hard hang during
twelve simultaneous chats (#754) and bugcheck 0x116 VIDEO_TDR_FAILURE right after an 8B worker
exited and the next node started (#762).

**Research (2026-10-01).** microsoft/WSL#41701 is the same shape — CUDA through GPU-PV slowing
over days of host uptime, `dxgvmb_send_sync_msg` failures accumulating — and is OPEN with no
root cause or fix from Microsoft or NVIDIA; `wsl --shutdown` does not clear it; one report says
`pnputil /restart-device` on the card does, which is not advice for a card that drives the
display. NVIDIA 617.14's notes list no WSL, CUDA or TDR fix. Microsoft documents the TDR registry
keys for driver development only. The 0x116 arguments (`c000009a`, `4`) are identical to
Microsoft's own documentation example — generic, not a diagnosis. No source links the pool or
CUDA graphs to GPU-PV failures (the CUDA-on-WSL known limitations list neither).

**The rule.** `inference::cuda_pool::probe_once`, called by `split::loader::load_device` beside
`keep_freed_memory` — once per worker, before the model's weights load — times 16 fresh 4 MB
allocations straight from the driver (`cuMemAlloc`, never the pool) with their frees, after one
untimed warm-up allocation. Every worker logs `DIAG: card allocation probe` with the figure, so
the uptime curve builds up in `node.log`. The worker sends it once
(`WorkerMsg::CardAllocationProbe`, side-band like `Progress`); `ModelProcessPool::slow_card_notice`
keeps the slowest one at or over `SLOW_FRESH_ALLOCATIONS` (0.5 s); the health monitor's tick
(`maybe_warn_slow_card`) logs a warning everywhere and, under WSL2 only — where its advice
applies — shows `activity.card_slow_restart_windows` as a toast, at most once per 12 h.
A/B / off: `SWARMLLM_CARD_PROBE=0`; `SWARMLLM_CARD_PROBE_SLOW_MS=N` moves the threshold (0 = every probe slow — how the chain was checked end to end on a healthy card).

**What it deliberately does NOT do.** It changes nothing the node does: no pacing, no refusal.
The threshold is a CALIBRATION GUESS from #146's series (16 calls, 64 MB — some of the ~64 calls
and a fraction of the bytes that slowed, since whether the cost grows per call or per byte is not
known); the probe's own figure at high uptime is the measurement still owed. Read the DIAG lines
across a few days of uptime before tuning the threshold or letting the figure drive anything.

**What a change must keep.**
- **The probe goes straight to the driver.** Timed through the pool it measures nothing once the
  pool holds memory.
- **Once per worker, at the device choice** — a probe per request adds the very allocations it
  measures to every admission.
- **The advice only where it applies**: the log line on every platform, "restart Windows" only
  under WSL2.

**From the rules file (moved 2026-10-02):**

**`cuda_pool::probe_once` times 16 fresh 4 MB allocations straight from the driver, once per
worker, at `load_device`** — never through the pool, never per request. Every worker logs
`DIAG: card allocation probe`; a probe ≥ 0.5 s reaches the health monitor
(`WorkerMsg::CardAllocationProbe` → `ModelProcessPool::slow_card_notice`), which tells the owner
to restart Windows, under WSL2 only, at most every 12 h (#762, WSL#41701). It changes nothing the
node does; the threshold is a guess until the DIAG lines cover a few days of uptime.

## … and when its short steps stall (2026-11-21, #146 (4))

**Why.** The probe misses the slowdown's second shape. At 46-51 h of Windows uptime every model
process here stalled 0.45-5.0 s ONCE, early in its first reply — a 14B split's half and its guesser,
each — with the worker's main thread in `dxgvmb_send_sync_msg`, state D, for the whole stall, while
the probe read 7-8 ms (gotcha #1151; sampler `~/swarmllm-gate/deep/fr/threads_stall303.txt`). The
worst single forward of a reply, its first included, followed uptime, not the version: 63-178 ms at
2-14 h, ≤ 965 ms at 30-34 h, 1,819-4,995 ms at 46-51 h (.302 and .303); on a fresh boot 118 ms, the
longest driver wait 45 ms. A 14B split's prose fell from 18-20 to 8.4-14.5 tok/s and the first read
blamed the far computer.

**Prior art (2026-11-21).** Ollama, llama.cpp, vLLM, SGLang, TGI and PyTorch watch for a card that
HANGS (a watchdog, a timeout, a NCCL abort), none for one that is SLOW and still answers; NVIDIA's
DCGM reads clocks and throttle reasons, not a step's length. microsoft/WSL#41701's reporters find it
by hand, by timing a known kernel across days. So a fixed floor where the healthy and stalled
distributions do not touch, never a learned baseline that a slow week would teach as normal.

**The rule.** `pace::Step` — already the one place every forward entry point opens (#440) — is told
whether the step's length says anything about the card (`pace::CardStep`, REQUIRED by `begin`):
`forward_inner_impl` and `forward_batch` by their rows and `SplitModel::runs_entirely_on_card`, the
block drafter by the rows it reads (context taken in + block) on its own device, the guess head by
its rows where it is not in system memory, a tensor-parallel phase never (it waits on other
computers). Only the OUTERMOST step is judged — a batch of one through `forward` is one step — and
only by the time its thread was BLOCKED: wall time less the thread's processor time
(`CLOCK_THREAD_CPUTIME_ID`; an all-card forward runs on its caller's thread, `in_phase_pool` hands
`cpu_layers == 0` straight back). A first launch compiling a kernel the release carries no machine
code for keeps the thread WORKING and is never a stall; the driver stall sleeps it. At ≥
`CARD_STEP_STALL` (0.5 s) the worker logs `DIAG: card step stalled` and keeps its longest; the drain
point sends it (`WorkerMsg::CardStepStalled { blocked_ms, pid }`, sent only where the daemon set
`DAEMON_READS_CARD_STALL`). `SlowCardNotice::record_stall` keeps each process's longest for
`STALLS_COUNTED_FOR` (6 h); `take` answers `SlowCard::Stalled` once `STALLED_PROCESSES_TO_TELL` (2)
processes stalled — before a slow probe, both under the one 12 h cadence — and the health monitor
tells the owner `activity.card_stalled_restart_windows` under WSL2 (the log line everywhere).

**What a change must keep.**
- **No warm-up exclusion.** The stall comes EARLY in a process's first reply; a rule skipping the
  first steps would skip it. The floor holds because healthy first replies stay ≤ 178 ms.
- **Blocked time, not wall time** — and no step is judged where the platform cannot say (off Linux):
  wall time there would log a first launch's kernel compile as a stall (candle ships PTX, which the driver
  compiles at a kernel's first launch after every update, gotcha #159; the pre-release review, 2026-11-21).
- **Two processes, not one sample** — a single slow step is a hiccup; the shape is every process.
- **Changes nothing the node does**, like the probe. `CardPace` (2 s, wall time) still paces.
- Test end to end on a healthy card with `SWARMLLM_CARD_STALL_MS=0` (every judged step a stall).

From the rules file (moved 2026-11-29):

**And when its short steps STALL (2026-11-21, #146 (4))** — the probe read 7-8 ms through 0.45-5 s stalls (gotcha #1151). `pace::Step::begin`'s **`CardStep` is REQUIRED** at every forward entry point: only an OUTERMOST step of ≤ `SHORT_STEP_ROWS` (64) rows on a model wholly on the card is judged (`cuda_pool::note_card_step`), by the time its thread was BLOCKED (wall − `CLOCK_THREAD_CPUTIME_ID`: a kernel compile keeps the thread busy, the stall sleeps in the driver; off Linux nothing is judged) ≥ `CARD_STEP_STALL` (0.5 s). The worker sends its longest once per drain (`WorkerMsg::CardStepStalled`, gated `DAEMON_READS_CARD_STALL`); the owner is told (`card_stalled_restart_windows`) once `STALLED_PROCESSES_TO_TELL` (2) processes stalled within 6 h, on the same 12 h cadence. A new entry point states its `CardStep`; a step that waits on other computers is `NotJudged`. End to end on a healthy card: `SWARMLLM_CARD_STALL_MS=0`.


## A shared step that fails ends only the request it fails for (2026-12-24, FUTURE_WORK #722)

**What it replaced.** `step_decode_pool` ran the batch's forward with `?`, and its caller ended EVERY slot of the table on
an error: those in the step, those still reading their prompts, those already finished. A step stopped because its reader had
left is an error too (`CANCELLED_MID_FORWARD`, § "A prompt pass asks between layers whether its request was cancelled"), and
a lone decoding slot goes through `SplitModel::forward`, which asks. So one person closing a chat ended every other reply that
computer was preparing, as a 500 "BatchGenerate decode failed: … cancelled by the client before the forward pass finished".

**Seen** 2026-12-23 17:01Z on a volunteer's processor (v0.3.358) shared by several requests from this node: one had written
nothing for 60 s, this node gave up on it and cancelled it, and 12 s later another, still reading its prompt and cancelled by
nobody, came back with that error.

**The rule.** `model_worker::step_each` runs the step (a decode step or fused prompt chunks) and says per request what came of
it: scores, cancelled (its slot goes at the next `apply_cancels`, before another step), or failed. A step that fails for several is
run again one request at a time, for each request whose caches are where the step began
(`KvCacheStore::positions_in_place`, before and after); only one that fails alone has failed. `Err` is kept for a lost device
(`worker_error_is_fatal`), where nothing can run again and the caller still ends them all. Tests
`a_step_stopped_for_the_reader_who_left_is_no_failure`, `a_shared_step_that_fails_ends_only_the_request_it_fails_for`.

**Prior art.** llama.cpp's server retries a failed `llama_decode` in smaller batches and ends a slot only where the batch
cannot be made smaller (`server-context.cpp`, `update_slots`); vLLM processes aborts between engine steps, never as a step's
failure.

## A lone decode stream is never held for a batch (2026-09-29)

**What it replaced.** `process_pool::batch_scheduler_loop` — which every decode forward a node
serves passes through while `inference.continuous_batching` is on (the default), on the
coordinator's own segment and on every peer's — waited `batch_collection_ms` (5 ms) after the
FIRST forward for others to join, whether or not anything else was decoding. The config said
"single-request workloads are unaffected" and that WSL2's ~15 ms timer resolution made the
window moot. Neither held.

**Measured** (RTX 3070 Laptop, both nodes of a two-node split of qwen2.5-coder-7b on the one
card, ~0 ms of network, `~/swarmllm-split-0929/split_speed.sh` + the worker's `DIAG: worker
forward received` / `answered` lines): per decoded token, 6.6 ms from the daemon's send to the
worker's receipt on EACH node — 13 of a 36 ms token; the split ran at 25.3-26.7 tok/s against
46-49 for the same model on one node (54%). The per-token breakdown after the fix: 0.3 ms per
hand-off, 5 ms of layers per node, ~3.6 / ~5.3 ms after each forward (the card finishing, the
hidden state or logits to the host, sampling at the tail), under 1 ms per network hop.

**The rule.** `collection_target(others_decoding, collection_ms, max_batch)`: no wait unless
ANOTHER request is decoding on the same model, and then only until each of those has arrived,
capped by the window. `ActiveStreams` says who is decoding by each stream's own pace — a request
counts while its next forward is due, within twice the gap between its last two (a first
forward: 250 ms; a cap of 3 s). The first version used a fixed 2 s window and the rig showed
the next of two back-to-back requests paying the full wait for its first 2 s — half of 390
tokens — which is an agent's next call exactly. Iteration-level schedulers (Orca, OSDI '22;
vLLM) never delay one request for a batch that is not there; Triton's dynamic batcher waits
only up to a queue delay it is configured to accept.

**After** (same rig, one binary, arms interleaved): one chat through the split **38.4-42.0
tok/s** against 50.3-50.9 local (~80%); two chats at once 15.1 + 18.2 tok/s against 13.7 +
15.5 on the released v0.3.212. Pooled (Nehanth/pooled) reports two devices at 0 ms emulated
latency at 86% of one.

⚠ **Two chats through a split were NOT batched before or after** — 0 `batched forward
complete` lines on either node, on either binary: their forwards reach each node a segment's
compute apart (5-9 ms), past the window. The config's "1.34-1.55× at batch 2-8" was not
reproduced in a split; FUTURE_WORK #148.
⚠ The rig puts both nodes' workers on ONE card, so what is left includes two CUDA contexts
sharing it — a real split does not pay that; the numbers above are an upper bound on its cost.

**From the rules file (moved 2026-10-02):**

**`process_pool::collection_target` decides whether the batch scheduler waits**: only when
ANOTHER request is decoding on the same model (`ActiveStreams`, judged by each stream's own
pace — twice its last forward gap), and only until those have arrived. The old rule waited
`batch_collection_ms` after every first forward: 6.6 ms per node per token for a lone split
request, the split at 54% of local; now ~80%. Never reintroduce a wait a lone stream pays.

## A model is admitted against the card as it stands NOW (2026-09-29)

**What it replaced.** `ModelProcessPool::admit_to_gpu` — the one decision that puts a model
(or a range of one) on the card — weighed it against `vram_budget_mb`, computed ONCE in
`SharedState::new`. That budget subtracts what OTHER programs hold on the card, so memory any
program took after the node started was invisible to admission, while every other reader of
the same budget (routing, downloads, scans, pruning) called `compute_vram_budget` live.

**Found** on the split rig (two nodes on one card, DSD on, a drafter on A): A admitted the
3,081 MB drafter beside its 1,621 MB segment against 6,314 MB — the figure from before B's
worker took 1,705 MB of the same card. Free memory then sat under the KV margin, and BOTH of
A's workers refused every prompt with a 0 MB conversation budget (18 refusals, three requests
failed after the router's retries), on the released v0.3.212 as on main — and with the #146
pool keep switched off, so not that change. On a desktop the other program is a game or a
browser started after the node.

**The rule.** `vram_budget_now()` re-reads the budget at every admission through a source
`SharedState::new` sets (`compute_vram_budget`: `nvidia-smi`, ~0.1 s, beside a spawn that takes
seconds), falling back to the last reading when it fails. Test
`admission_reads_the_card_budget_at_the_moment_of_admission` replays the case (verified red
with the fix reverted). **After, same rig:** the drafter was refused the card ("does not fit
the graphics memory that is free"), ran on the processor, 0 refusals, every request answered.

**From the rules file (moved 2026-10-02):**

**`ModelProcessPool::vram_budget_now` is what `admit_to_gpu` weighs a model against** —
`compute_vram_budget` re-read at the admission (other programs' use included), the last
reading only as a fallback. It was the startup figure, so a program that took part of the card
later let the node overcommit it: a drafter admitted that way left both workers with a 0 MB
conversation budget and every prompt refused. Never cache a live condition at startup.

**A split is sized by the card read AFTER the idle models left it (2027-01-01).** `get_or_spawn` took the budget, let
`free_vram_for_split` unload what stood idle, and sized the split by the figure from before. Whatever the workers hold past their charge
reads as another program's while they stand. **Measured under native Windows, 8 GB card:** asked for after a 3B and a 4B, a 27B was
planned on 6,236 MB with 1,136 MB of "other programs" though the admission had just read 7,164, and 55 of its 64 layers went to the card
(9.7 and 14.4 tok/s); the same program asked for it first read 208 MB, placed 61 and wrote 18.7-21.0. **Not reproduced under WSL2 on the
same card:** the same switch read 0 and 28 MB (without and with a long question to the 4B just before) and placed 61, so how much a node
loses depends on what its workers hold past their charge there; what that memory was on Windows is not established.
`free_vram_for_split` now reads the budget again where it freed any, for the spawn and the growth alike, and the spawn takes the figure
after it. Test `a_split_is_weighed_by_the_card_read_after_the_idle_models_left_it`. Prior art: Ollama reads the card again after
unloading a runner, before it sizes the next (`server/sched.go`).

**The promotion back to the card read the same budget the other way round (2026-10-13,
#260).** `worker_should_return_to_gpu` weighed the figure in `vram_budget_mb` — which only an
admission writes — so the reading that REFUSED a model the card was the one its promotion was
judged against for as long as the worker lived. A tester's Mistral 7B, asked for while Ollama
held 6.2 GB of a 12 GB card, went to the processor (9-13 tok/s); Ollama stopped, ~8 GB stood
free, and three more requests reused the processor worker with no `admitting model to GPU`
line; after an unload it loaded on the card at 55 tok/s. `promotion_weighed` now reads
`vram_budget_now` like admission, and only once every guard that needs no reading has passed
(a demoted worker, nothing still holding it there, not in use, idle past
`vram_make_room_min_idle_secs`, a known estimate) — so the `nvidia-smi` it costs (~0.1 s) is
paid only where a move could follow. Ollama never moves a loaded runner (it waits for the
keep-alive to expire), so there was nothing to borrow. Test
`promotion_reads_the_card_as_it_stands_now` (red with the stored figure; also asserts a busy
worker causes no reading).

**…and a SPLIT was never weighed at all (the same day, #260 again).** The live-reading fix
covered only a worker `placed_on_cpu_because`, but admission SPLITS a model before it gives up
the card (`get_or_spawn`'s `hybrid_layers`), so a model squeezed by another program is far more
often split than sent to the processor — the report's own "one swarmllm GPU process at 1.4 GB,
too small to be Mistral" was a split's card share. The real-path rig (`~/swarmllm-260/node2.sh`,
5,000 MB held on the 8 GB card) reproduced exactly that: gemma-2-2b split 11 of 26 layers, and
after the hold was released two more requests reused the split with no retirement line.
`WorkerHandle::short_of_the_card` now answers "placed short of the card for want of memory" —
processor OR split (a split is only ever admission's answer; the user's own `gpu_layers` never
makes one) — and the split's own card charge (`card_mb_held`) counts as given back when it is
retired (`PromotionInputs::own_card_mb`; without it a 5,005 MB model holding 1,400 MB never fits
a 6,000 MB budget). A split of a model larger than the card could EVER give — a 14B on 8 GB —
would have read `nvidia-smi` on every request after 5 s idle, so `PromotionInputs::ceiling_mb`
(`auto_manage::vram_budget_ceiling`: the budget with no other program on the card, from the live
config alone) dismisses it before any reading — since #461 (3) only a model past TWICE what the card could ever
give, a split that might still double its card layers being weighed (below). Tests `a_split_worker_moves_whole_once_the_card_has_room`
(red with the old `placed_on_cpu_because` gate), `a_split_worker_counts_its_own_share_of_the_card`,
`a_model_larger_than_the_card_could_ever_give_is_not_weighed`.

**…and the PLAN weighed the stored figure too (2026-10-15, #250, report #036).** Admission and
promotion read the card live; the planner's readers — `would_fit_on_gpu`, `gpu_estimate_and_fit`,
`partial_gpu_layers` for a plan, `local_layers_leaving`'s card branch — read the atomic, which
only an admission writes. A tester's Qwen3-30B-A3B ran as a card/processor split while the card
stood free (the spawn stored ~7.5 GB); Ollama then took ~10 GB, and the model was unloaded. The
next plan still saw 7.5 GB, so it offered a fresh split of all 48 layers here
(`fresh_run_layers_for_planning`) and `local_can_hold_every_layer` kept the request home. The
spawn read 556 MB, placed the model on the processor and was refused 18,719 MB of system memory in
247 ms; the re-plan sent 8 layers to a peer abroad (cold 137.5 s at 0.2 tok/s against 51.8 s
local with the card free). **The rule:** `ModelProcessPool::card_budget_for_planning` reads the
card live (`vram_budget_now`) where a spawn could follow — a card in play and no live worker of
the model (a live one answers from what it holds; its growth and promotion read the card
themselves) — and one reading stands for `PLANNING_CARD_READING_FOR` (2 s), since a plan asks
the budget a dozen times. Every planning reader takes it; the spawn's own split weighs the
reading its admission just stored (`partial_gpu_layers` takes the budget as an argument). Ollama
does the same before every placement: `server/sched.go` refreshes GPU and system memory and
fits against both. Test `a_plan_weighs_the_card_as_it_stands_where_a_spawn_could_follow` (red with
the atomic: the fresh split stays 48; also asserts one reading serves the plan, and the card is
read again once the reading has aged).

**A fresh split's processor share is weighed as the spawn will weigh it (the same report).**
Even with the card read right, `fresh_run_layers_for_planning` priced the split's card share
only; the spawn then charges its processor share to the machine (#264) against the requester's
cap (#266). The allowance now asks `ram_charged_share` → `ram_verdict` with the same estimators
(`estimate_cpu_footprint_mb` for a whole-layer split's processor-held run, `experts_in_ram_mb` for
experts kept in RAM) and the requester the scheduler names (`requester_for_override`), and
offers no split the spawn would refuse. Test
`a_fresh_split_is_planned_only_if_its_processor_share_would_be_admitted` (both split kinds; red
without the check: one MB short still offered 48). **It counts the RAM the spawn would reclaim
first** (`idle_ram_reclaimable_mb` through `RamBudget::allows_after_reclaim`, both terms; the
victims are `free_ram_for_admission`'s own, `ram_reclaim_eligible`): first written without it,
an idle model held in RAM sent abroad a model the spawn would have run here after unloading it —
found by v0.3.239's pre-release review before release. Test
`a_fresh_split_counts_the_ram_an_idle_model_would_give_back` (red without the count).

**The processor's planning bound counts it too (2026-10-15, #276).** `local_layers_leaving`
offered a processor-only node the RAM cap less everything charged, an idle model's charge
included, so a node switching between models that do not fit together was offered fewer layers
of the one asked for than its spawn would load, and the rest went to peers: #125's shape, fixed
on the card two weeks earlier. Its RAM room is now `RamBudget::headroom_after_reclaim(committed,
idle_ram_reclaimable_mb)`, the quantity behind `allows_after_reclaim` (which is now written in
terms of it, so the yes/no and the size cannot drift apart). Ollama does the same reclaim at load
time (`server/sched.go`'s `findRunnerToUnload` evicts an idle runner when the new model does not
fit). We also have to say it at planning time, because our plan is made before the load.
**Beside a drafter the room is NOT counted after a reclaim.** A guest makes none, and the
target's reclaim (`free_ram_for_admission`) stops once the TARGET fits, so in the worst case it
frees nothing for the guest. Counted, the drafter would be chosen beside layers that fit only
after the reclaim, and refused at its spawn, which is #275's failure again. Within the room as
it stands, the target fits with no reclaim and the guest fits beside it. Test
`the_processor_bound_counts_the_memory_an_idle_model_would_give_back`: 30 layers with an idle
4,000 MB model (14 without the count, red), the drafter's own admission agreeing at the edge of
the room beside it, and 14 once the idle model is in a conversation. Not fixed here: the memory
a node ADVERTISES (`node_model_budget_mb`, and `vram_available_mb` on a card) counts an idle
model as spent on both devices, so a peer plans fewer layers onto it. A relaxed rung plans past
that figure, up to the ceiling.

**What the unload gives back is counted as the spawn will read it (2026-10-29, #372).** The
count added the reclaimed memory to the LIVE headroom whole: `live_headroom + reclaimable`. The
live headroom is 70% of what is free, and the spawn re-reads it after the unload, so it sees
0.7 × (free + reclaimed) — the planner over-counted by 30% of everything it reclaimed. Field
case, v0.3.261: the Australian RTX 3060 held all of Llama-3.3-70B with `[0,70)` loaded (~27 GB
of machine memory charged, ~19.7 GB free). Handed a split to lead, its planner put the whole
model in that worker's place — 0.7 × 19.7 + 27 = 40.8 GB of room, through
`a_fresh_spawn_fits_in_place_of_the_worker` and `fresh_run_layers_for_planning` — `grow_worker`
retired the worker, and the spawn refused: "needs about 36798 MB … 70% of [46663 MB free]
(32620 MB)". 46,663 × 0.7 is exactly 32,620, the figure the refusal quotes; every request the
requester handed it was declined that way. `RamBudget::after_unloading` is `after_loading`
run backwards (that function's doc already said the headroom is a fraction of what is free,
never the headroom less the load; the reclaim side did the opposite), and
`headroom_after_reclaim` — the one reader for all three planner-side callers — takes its live
term from it. Found by a code trace (sonnet, 2026-10-29) from the refusal's numbers, not on
the head itself (its log is on its machine): the arithmetic fits the refusal exactly, which a
stale card reading (the trace's second suspect, ~2.7 GB) does not. Field check after the
release: a led 70B on that head is planned within 32.6 GB or not at all. Test
`the_memory_an_unload_gives_back_is_counted_as_the_spawn_reads_it` (the field figures, and a
sweep over machine sizes: the plan never offers more than the spawn then reads; red under
`SWARMLLM_RECLAIM_HEADROOM=whole`).

**A full card's budget is 1 MB, never 0 (the same day).** The pool reads a 0 card budget as
"none configured" — `card_verdict` answers `Unjudged` and `admit_to_gpu` admits — while
`inference_vram_budget_mb` saturated to 0 once other programs held the card past our reserve.
Read live at every admission since 2026-09-29, that 0 put a model on a card another program had
filled, unchecked. The explicit-ceiling branch already floored it at 1; now both do, at the one
place the figure is made. Test `a_card_another_program_has_filled_admits_nothing_rather_than_anything`
(red without the floor: `Some(0)`).

**Peers are told the room an idle worker of another model would give back (2026-11-12, #447).**
This node plans ITSELF counting the memory its admission would take back from idle workers of
other models (#125, #276); what it ADVERTISED counted that memory as spent — `gpu.vram_available_mb`
the card's raw free figure, `ram_model_budget_mb` / `machine_room_beside_card_mb` the swarm's cap
less every reservation. Measured on #427's 11-12 tier run: after the Australian RTX 3060 had served
ten models in turn, every coordinator saw its card with room for 3 of Qwen3-14B's 40 layers
(`card_layers=Some(3) max_hostable_layers=Some(19)`), split the 30B-A3B across Italy where it had run
whole, and refused Llama 3.3 70B ("room for 5 of the 80 layers it holds", 64 on 11-08). One
invariant, two paths: the local half was fixed by #125. Now each `ResidentModelLayers` entry carries
`gives_way` (`#[serde(default)]`, older peers read past it): **`ModelProcessPool::gives_way`** offers a
worker only where admission would reclaim it (`vram_reclaim_eligible` / `ram_reclaim_eligible`: not
in use) AND it is idle past `GIVES_WAY_AFTER_IDLE_SECS` (30, one capability round — a model in
steady use never flaps in and out) and not a drafter (a split never reclaims one) — so the
advertisement can promise less than admission takes, never more. **Whoever used a worker last does
not enter into it**: the first design also left out workers the owner had used last (ModelMesh's
recently-used age), and its security review found that told every peer, round by round, when the
owner last asked which model — what `OwnDecodeSpeed` keeps from peers — while admission reclaims
those workers all the same (#125); dropped before it landed. The same review found a peer's
prompt-cache snapshot fetch (`fetch_local_snapshot`, a `PrefixKvFetch`) marking the worker used: one
every few seconds held off the idle unload and both reclaims and kept `gives_way` coming and going in
the capability; it now takes the slot as a peer's question does (`register_unseen`, test
`a_peers_snapshot_fetch_does_not_mark_the_worker_used`). Its card figure is the worker's charge; its machine figure is that worker's share of what
the STATED room gains after unloading every offered worker (`RamBudget::headroom_after_reclaim`, the
planner's own reading, 70% of what an unload frees where the live headroom binds) — the gain is
concave in what is reclaimed, so any subset's shares never exceed what unloading that subset gives.
The reader is **`NodeCapability::memory_for_model_layers_mb(model_id)`** (and
`processor_beside_card(model_id)`, `card_free_for_mb(model_id)`): the model is a REQUIRED argument,
and a worker OF that model gives nothing (its layers are held ranges). Prior art (FUTURE_WORK #447):
Ollama evicts one idle runner and polls the driver until 0.75× its size comes back; ModelMesh keeps
a recently used model from being displaced. Admission here lets a peer's work reclaim an idle model
the owner used (#125, unchanged) — no system found lets an outside party do that, so whether
admission should keep the owner's recently used model is its own question, not this one.
The figure is a hint: the up-front prompt admission (#252 (b)) and the spawn still decide, and a
refusal still holds the peer to `layers_that_fit`. Tests
`an_idle_worker_of_another_model_is_offered_as_room_and_only_as_admission_would_take_it`,
`a_peers_idle_workers_of_other_models_are_room_for_this_one`,
`idle_workers_of_other_models_are_room_and_the_planned_models_own_is_not` (types crate),
`a_peers_snapshot_fetch_does_not_mark_the_worker_used`. A/B `SWARMLLM_GIVES_WAY=0` (B tells peers
nothing of its idle workers). Rig `split_rig.sh givesway` (`~/rig447/rig_givesway.sh`, 2026-11-12,
processor, llama-3.2-3b with B's 7 last layers held only there, B serving qwen2.5-coder-0.5b for A
then idle 90 s): A priced B at 14 layers against 8 with the switch off (RAM_B 1700), 11 against 4
(1400) — the figure reaches the planner. Both arms ran the same split there: B is the only holder, so
the relaxed ceiling rung takes it either way.

**A worker WHOLLY on the processor moves for a card SPLIT too (2026-11-23, #498).** Promotion weighed only a WHOLE
move (`gpu_estimate_mb` against the room, never above `ceiling_mb`), so a slice placed on the processor while the card
was busy, and too big for the card whole, stayed there for its worker's life. On 2026-11-23 the user's Qwen3.8-27B
route ran at 2.3-3.7 tokens a second with the Australian computer's 47 layers on its processor (~6.6 ms a layer)
beside 10,063 MB of its card free: never a whole fit, so never weighed. Now `moves_for_a_card_split` also moves such
a worker where the spawn's OWN split of the asked range, in the room as it stands less the plan's other ranges here
(`partial_gpu_layers` → `CardSplit::card_share`), puts at least half its layers on the card. It is weighed above
the ceiling too, since the ceiling only rules out a whole move. Half, so the cold reload a promotion costs buys at
least a halving of that hop's step. Reclaim is not counted, so the prediction can only under-promise against a
spawn that reclaims. A respawn that lands wholly on the processor anyway, for want of room, is marked
(`WorkerHandle::promotion_missed`, a WARN) and never retired for a split again: a reload a request for nothing was #93's loop. The card is read for such a worker past the ceiling only while the ceiling could hold half of it and splits are
offered (`may_move_as_a_split`, from the review): otherwise the read the ceiling guard saves would come back on
every request. A split is moved only
whole, as before, so one split is never traded for another (until #461 (3), below).

**And a SPLIT moves for a split that at least doubles its card layers (2026-11-28, #461 (3)).** The rule above moved
a split only whole, so a split placed while the card was busy kept its few card layers once the card freed whenever
the model was too big for the card whole. Seen on the real link (t510far2, v0.3.318 both ends, Australia's 3060
polled after every reply): its 14B re-placed whole with 5 of 48 layers on the card while a 9B sat beside it; the 9B
went, 7,572 MB of the card stood free, and for ten minutes the copy served a split's far half at 2.0-2.7 s an answer
against 32-56 ms, every reply ~2 tokens a second, until a later load happened to place it again (25, then 40 layers).
Now `moves_for_a_card_split` also moves a split where the respawn's own split of the asked range puts at least half
the layers on the card AND at least twice the card layers it runs now (`PromotionInputs::card_layers_now`, read
by `WorkerHandle::split_card_layers` over EVERY range it holds, as `layers_on_card` counts them — the release review
of 2026-11-29 found it read off the spawn's split alone, so a worker grown later, 13 of 28 at spawn plus 6 card layers
grown, could be retired for a split of 26 that only looked like a doubling; the test
`a_workers_card_layers_count_every_range_as_it_was_placed` pins both counts):
doubling, so a reload is never paid for a few layers — the reason the rule above kept splits whole. The worker's own
card share is counted as given back (`promotion_weighed` adds `own_card_mb` to the room `partial_gpu_layers` is asked
with, since `split_against` takes every committed megabyte off, the worker's included — 0 for one wholly on the
processor, which is why #498 never needed it). A split already running more than half its layers on the card can
never double, so the card is not read for it (`may_move_as_a_split`, the ceiling guard's reason). A respawn after
such a move that runs no more layers on the card than before is a miss, marked as a processor landing is
(`promotion_missed`). Still not covered: a request for a SLICE of a held copy never promotes it
(`promotion_keeps_what_it_holds`, #3 (j12)), nor does a swarm request inside the idle floor — so a far computer under
steady slice traffic promotes only on its next whole request or after a gap. A/B `SWARMLLM_SPLIT_PROMOTION=whole`.
Tests `a_split_moves_for_a_split_that_at_least_doubles_its_card_layers` (the predicate) and
`a_split_is_weighed_by_the_spawns_own_split_with_its_share_given_back` (the pool, at a card reading where only the
share given back makes the move). **Measured 2026-11-28** (`~/swarmllm-gate/deep/fr/promo461.sh`, one CUDA build,
Mistral 7B on this RTX 3070 Laptop, the cap 1,500 MB then raised to 4,000 by SIGHUP, past the conversation gap):
both arms placed 5 of 32 layers on the card; with `SWARMLLM_SPLIT_PROMOTION=whole` it stayed there (card 1,893 MiB,
48-token replies 6.6-7.3 s), without it the worker was retired ("Graphics memory has freed up") and came back with
21 of 32 on the card (3,909 MiB): the reply after the move took 1.7 s. Prior art: nothing moves a loaded model (llama.cpp places `n_gpu_layers` at load,
`i_gpu_start` in `src/llama-model.cpp`; Ollama's `needsReload` fires only on changed options, `server/sched.go`).

Tests: `a_slice_wholly_on_the_processor_moves_where_the_card_takes_half_of_it` (the predicate) and
`a_slice_on_the_processor_is_weighed_by_the_spawns_own_split` (the pool, 70B geometry: 3 GB → fewer than half, stays;
9.5 GB → moves; missed → stays). Both go red with the branch forced off.

Card run (`~/swarmllm-gate/deep/fr/promo498b.sh`, 11-23 18:28-18:35Z, the published v0.3.308 as the null control
against main's CUDA build): Mistral 7B was placed wholly on the processor under a 300 MB `max_gpu_vram_mb`. Raising
the cap to 4,000 MB (SIGHUP; whole it needs ~5.0 GB) changed nothing on v0.3.308: still on the processor, the card at
777 MiB, 48 tokens in 5.7 / 6.8 s. On main the first ask after the raise retired the worker once and placed 20 of its
32 layers on the card (a 1.1 s load). The next ask took 2.7 s for the same 48 tokens, with no second retirement.
A 14B under the same cap is refused out loud ("needs about 10362 MB of memory"), not placed on the processor: the
processor cannot hold it either, which is the RAM budget's answer and correct (`promo498_1820`).
Prior art: llama.cpp fixes `--n-gpu-layers` at load; Ollama places layers at load and never moves a running model.

## "Used recently" has four answers, and one of them is never written locally

`model::auto_manage::prune::effective_idle_secs` combines all of them — a
request this node routed, one it served for a peer, the worker's own
`last_used`, and residency as a hard upper bound. **`model_trust.last_request_at`
alone is not an answer**: `record_request` has one caller
(`router::distributed_exec`), so the local fast path and peer-served work both
leave it untouched, and a persisted value from an older build can be stale by
days.

Both consumers read it through that helper now — the idle-VRAM unload since
2026-09-02 (gotcha #437), and R134.7's prune protection since 2026-09-14, which
had been left on the broken signal 400 lines below the fix.

## A budget is charged by whatever owns the resource

**`SharedState::committed_memory_mb` is the single answer to "how much of this
memory is committed right now"**, and it asks `ModelProcessPool`
(`vram_committed_mb` / `ram_committed_mb`) because the pool admits, charges and
reclaims. Never charge a budget by summing `split_models` — those entries are
GGUF headers read at scan time with no worker behind them, so the figure can
only go up. It read `loaded_mb=5124` eighteen seconds after boot with zero
workers, and nodes delegated models smaller than their free graphics memory.
Guard: `a_memory_budget_is_charged_by_the_pool_never_by_the_metadata_map`.

From the rules file (moved 2026-11-29):

- **Every byte a spawn places is charged to the device it lands on**: a split's card share to the card (`card_share_of_split_mb`), its processor share to the machine (`process_pool::ram_charged_share`; #264); experts in RAM (`CardSplit::ExpertsInRam`) charge the machine only those (`experts_in_ram_mb`). `SpawnCharge` puts both on the worker (`WorkerHandle::host_share_mb`), a departure releases both, a grown range is charged the same (`RangeCharge`, #265).

- **A spawn's split is sized by the memory its worker READS** (#365: `DaemonMsg::ReadCardFree`): **`ModelProcessPool::refit_split_to_the_load`**, only toward the card, then `PlaceRange` before anything loads; a plan or growth uses `SplitCard::room`. A/B `SWARMLLM_SPLIT_READS_CARD=0`.

- **A WHOLE card placement is read too (#322)**: **`ModelProcessPool::fit_whole_placement_to_the_load`** splits it where its weights leave less than the spawn's cache (`whole_placement_short_by_bytes`); promotion waits for the shortfall (`SplitByTheLoad`). Never a guest. A/B `SWARMLLM_WHOLE_READS_CARD=0`.


## A model process's output reaches the log file through the daemon (2026-10-08)

The node keeps its log in `<data dir>/logs/swarmllm.log` as well as its window (`src/logging.rs`,
a tester's request; `logging.file` had been accepted and documented "not applied yet"). Model
processes wrote straight to the window they inherited, so a file inside the daemon alone would
have missed exactly the lines a memory refusal is explained by. Having each process append to the
same file would make rotation unsafe: Windows refuses to rename a file another process holds, and
on Linux the others would keep writing into the renamed file. So while there is a file, a worker
is spawned with its stdout and stderr PIPED, and `forward_worker_output` copies each line to the
daemon's window and the file — one writer; a worker's panic lands in the file too. The worker's
own colour codes go (its stdout is no longer a terminal). Rotation: 50 MB, three older files; a
rename a viewer refuses (PowerShell's `Get-Content -Wait` shares read and write, not delete) starts
the file over in place; one that refuses even that keeps appending and retries a quarter-bound
later — the log never stops. Checked: Linux, a CUDA build as the live node — the file held 102
daemon and 30 worker lines, no escapes, and the window's output still had both; Windows natively
(MinGW cross-build, throwaway node, TinyLlama) — 185 lines in both, 24 from the worker, and
`a_viewer_holding_the_log_open_on_windows_neither_stops_it_nor_unbounds_it` passing there with
the refused rename asserted.

## Single-source-of-truth helpers — Worker memory: graphics, RAM and the KV cache

Each names the ONE place a decision is made. A second implementation of any of
them is this codebase's most-repeated defect — see `.claude/rules/architecture.md`
§ "One invariant, N paths". **Read the topic file before changing one.**

Full evidence: `docs/invariants/memory.md`

- **`DaemonMsg::ReleaseRequestKv` — a finished request releases its conversation cache, wherever it is held.** Sent by `ModelProcessPool::release_request_kv` at the one place a request finishes. The `Generate` handlers clear their own; the FORWARD path had nothing, and the daemon's own `cleanup_request_id` is a DIFFERENT PROCESS's store. Unconditional: the worker keys by REQUEST id, so no later turn can find the entry. A KV-admission refusal is `LocalMemoryUnavailable`, carried over IPC as `WorkerMsg::Error::local_memory_refusal` because the wording is deliberately identical to a peer's refusal.
- **`api::process_memory::resident_bytes` — a process's memory is the LARGEST accounting the platform offers.** macOS keeps two that differ by orders of magnitude; under-reporting is the failure that matters.

- **`ModelProcessPool::reply_channel_closed` — a closed reply channel is judged in ONE place.** A later call under the same `request_id` displaces the entry (the worker is healthy and busy for it) or the worker died; only the second evicts. `generate` had the check since gotcha #180 and forward, batch and draft did not — the draft wait evicted the drafter a router retry was about to use (#749). Every wait on a worker ends there. → `docs/invariants/memory.md` § "A model loaded for another model's request is a guest"
- **`inference::worker_ipc::worker_error_is_fatal`** — the single source of truth for "did this worker error destroy the worker's device state, or just this request?".
- **`daemon::shard_loader::force_cpu_for`** — the single mapping from `inference.gpu_layers` (`-1` auto / `0` CPU only / `>0` GPU) to the loader's `force_cpu` flag.
- **`daemon::gpu_support::MIN_COMPUTE_CAP` + `local_gpu_is_supported`** — the single answer to "can this card run OUR kernels?".
- **`model::auto_manage::vram::ADMISSION_KV_CONTEXT`** — the context length admission charges KV cache for, on either device, whatever the user configured.
- **`ModelProcessPool::free_vram_for_admission` + `plan_vram_reclaim`** — reclaim graphics memory from models nothing is using rather than demoting the requested one to the processor.
- **`should_return_to_gpu` + `ModelProcessPool::worker_should_return_to_gpu`** — the single answer to "is this resident worker still in the right place?", asked on the request path in `get_or_spawn` rather than on a timer.
- **Graphics memory has ONE owner: `ModelProcessPool`** — it admits (`admit_to_gpu`), charges (`vram_reserved_mb`) and reclaims (`free_vram_for_admission`, `try_idle_vram_unload`). Nothing else may take memory away from a loaded model.
- **A worker's growth is weighed by the budget its spawn charged** — `WorkerHandle::holds_gpu_memory` reads `charged_against_ram` (what `charges_ram` decided at spawn), NEVER `placed_on_cpu_because`, which records why a model was *demoted* and so reads `None` on a machine with no card exactly as it does for a worker holding one. Re-deriving it sent every later layer-range growth on every GPU-less node to `admit_to_gpu`, which has no ceiling when `vram_budget_mb` is 0 — the anti-swap gate ran once per model and never again, and a 16 GB Mac swapped. Growth is the COMMON case on a swarm node. `a_live_workers_growth_is_weighed_by_the_budget_its_spawn_charged` in `tests/repo_consistency.rs` fails the build on a re-derivation.
- **`model::auto_manage::storage_budget` is the ONE answer to "how much shard storage may this node hold?", and `held_disk_bytes` the one answer to "how much does it hold?"** — `storage_budget_now(&state)` gives both, live; the download pass, prune's disk pressure, the settings storage bar, the pool page and the diagnostics report all read it instead of re-deriving one. **The byte figure measures the DIRECTORY, not the manifest** (`held_shard_bytes` prices the manifest and so sees only `shard_NNN.bin`, missing the header, the tied output weight, mmproj, quarantined files and dead `.tmp` — 5% on the live node, 95% of it one file kind). **It is only safe to charge for them because each kind is reclaimable**: derived files by `shard::cleanup_orphaned_model_files` (once per prune cycle), quarantined shards and `.tmp` partials by `daemon::background::spawn_failed_download_reclaim` (every 10 min; over budget with NO retention, partials only when no download claims them). Prune deletes shards and nothing else, so a figure counting bytes nothing frees makes a node near its limit shed shards forever chasing an unreachable floor — or, where nothing may be shed, wedge: quarantines were swept only at STARTUP until 2026-09-28, and 9.37 GiB of them filled a field node's disk and blocked the update carrying the fix (gotcha #751). Never re-couple the two — changing the byte source without the reclaim pass is `docs/FUTURE_WORK.md` item 49's shape. And a test fixture that exercises this must own its `data_dir`, or it measures the developer's real node.
- **`model::auto_manage::prune::effective_idle_secs` — residency is a hard UPPER BOUND on "idle since", and the worker's own `last_used` is the signal that moves** — NOT `model_trust.last_request_at`, which has ONE writer (`router::distributed_exec`, so the local fast path and peer-served work never touch it) — a stale persisted value once unloaded a model five seconds after it answered.
- **An admitted prompt is RECORDED, not just decided** — `KvCacheStore::record_prompt_admission` / `outstanding_admission_bytes`; `ensure_room_for_prompt` adds the outstanding total to the live figure before `admit_prompt`, and records its own claim once admitted. **A request's claim and its reservation are released TOGETHER, by `forget_request_bookkeeping`, which `clear_request` and `cleanup_request_id` both call** — the draw-down that makes a stale claim harmless reads the request's CACHE ENTRY, so a cleanup that removes the entry and keeps the claim charges the full admission for memory it just freed (gotcha #637: 1848 MB owed against a 3042 MB budget, identical prompts refused for ten minutes). Never release one of the two maps alone.
- **`inference::split::kv_budget::admit_prompt` + `PrefixCache::release`** — ONE decision for a whole prompt, before prefill, charging live caches PLUS the prefix cache's snapshots (the same device memory, previously charged nowhere): fit → evict cached prompts, oldest hit first → refuse with a 503 at token 0. **A budget must see every tenant of the memory it bounds.**
- **`inference::split::kv_budget`** — the KV memory budget and the admission check against it.
- **A prompt of known length is RESERVED, not grown into** — `KvCacheStore::set_reserved_positions` (written by the worker at the top of `ensure_room_for_prompt`, before any budget question) sizes every layer's FIRST allocation via `new_kv_cache(.., reserve_positions)`; growth by `Tensor::cat` is O(n²/quantum) in copies and one device allocation per step, none of it charged (97 GB copied and 2279 allocations for a 20837-token prompt). The guard charges what will be allocated, read off the buffer (`kv_budget::positions_to_allocate`), never derived from `index_pos`. Absent means "grow as before"; `SWARMLLM_KV_RESERVE=0` is the in-binary A/B. → `docs/invariants/memory.md` § "A prompt of known length is reserved"
- **`inference::process_pool::worker_socket_path`** — the worker IPC socket path, and the ONLY place it is built.

From the rules file (moved 2026-11-29):

- **`kv_budget::KvLayout` → `KvGrowth` / `KvPrice`** — the ONE price of a conversation's caches, per layer off the header: the loader's budget, admission, the snapshot plan and the reported context read `KvGrowth`; before a load, admission's footprint, `process_pool::cost_curve_of` and the split read `VramFootprintInputs::kv` (`KvPrice::reading(reader, context)`, #281 (3)). Never restate `layers × heads × head_dim × positions`. The head-room guard reads the BUFFERS (`KvCacheStore::bytes_a_forward_adds`). → `docs/invariants/inference.md` § "A windowed layer is charged as its window".

- **`ModelProcessPool::free_vram_for_admission` + `plan_vram_reclaim`** — reclaim idle models first; **`fits_in_budget`** (every fit verdict, so `serves_on_cpu`) and the planner's ceiling count it (`reclaimable_vram_mb` / `idle_vram_reclaimable_mb`), or a held model goes abroad (#125, #129). A model that will not fit whole gets idle models' card memory for its SPLIT (`free_vram_for_split` + `plan_vram_reclaim_for_split`), never from a drafter of the model placed (`split_reclaim_eligible`; another model's drafter goes as any idle model, #570) — but for a WHOLE placement (`SplitFor::Whole`) of the one model it guessed for (`WorkerHandle::guesses_only_for`, #442); every split planner reads `split_budget_for_planning` with the same `SplitFor` (#355). On the processor the bound counts `idle_ram_reclaimable_mb` (`RamBudget::headroom_after_reclaim`, #276), never beside a guest; **an unload is counted as the spawn will READ it** (`RamBudget::after_unloading`, #372), and every reclaim reader goes through `headroom_after_reclaim`. A/B `SWARMLLM_RECLAIM_HEADROOM=whole`.

- **`model::auto_manage::disk_space_for`** — the ONE reading of the disk a path is on (#334 (4); guard `a_disk_is_read_only_through_disk_space_for`): `statvfs` of the nearest existing ancestor on Linux, never sysinfo's disk list; the path is followed through any link first (`canonicalize`). **`auto_manage::models_disk`** is the disk the MODELS are on, asked of `models/` (`models_root`), never the data directory (#368; guard `the_models_disk_is_asked_of_the_models_directory`).

- **`logging::forward_worker_output`** — while the log has a file (`logging::pipes_worker_output`), a worker's output is piped through the daemon: ONE writer, so the file can rotate; a new spawn path pipes through it too. → `docs/invariants/memory.md` § "A model process's output reaches the log file through the daemon"


## Under WSL2 a card's saved prompts live in host RAM (2026-10-13, FUTURE_WORK #257)

**Why.** A prefix-cache snapshot is a copy of a finished prompt's KV (264 MB for ~4,800
tokens of Qwen2.5-Coder-7B). Kept on the card, it stays in the memory pool's used set
between requests, so the next long prompt's peak no longer fits what the pool holds (§ "A
card's memory pool keeps what the worker frees") and the pool takes fresh memory from the
driver at that peak. Under WSL2 that is the call that slows with Windows uptime (§ "The owner
is told when the card has become slow"): at 56 h nsys timed it at 1.1-6.9 s inside the next
prompt's first 512-token forward, and later prompts read at 474-640 tok/s against
1,355-1,580 with the cache off (2026-10-12, v0.3.235 and v0.3.236).

**Research.** llama.cpp's server keeps its prompt cache in host RAM (`--cache-ram`, PR #16391,
8 GiB by default) and copies a slot's state there LAZILY, in `get_available_slot`, when the slot
takes a new prompt that would lose most of its context. So it pays the device-to-host copy on a
request's path too. Its KV buffer is planned once for the whole context, so keeping the last
prompt on the card costs it no new memory; ours is allocated per request from the pool, which
is the difference.

**Measured 2026-10-13, fresh boot (1.4-1.8 h)**, two binaries, rounds card / host / off /
host / card. Neither arm stalls at this uptime (first forwards 56-234 ms), so the figure that
transfers is the COUNT of pool growths (`pool_reserved_mb`): three after the first prompt with
snapshots on the card (5,184 → 5,472 → 5,824 → 5,856 MB, all four card rounds), none in host RAM
(5,184 flat through a hit, all four host rounds), one with the cache off. The price at any uptime:
59-169 ms per snapshot copy inside its request (662 and 924 ms in one round right after a long
build filled the page cache), 48-58 ms per restore; a hit ~0.5 s against ~0.3 s on the card.
The first build also compacted a narrowed snapshot on the host before restoring it (a hit took
1.22 s); a narrowed host layer now stays a view. Replies to the repeated prompt were identical in
every round, the cache-off recompute included.

**The rule.** `prefix_cache::SnapshotHome::for_device` is the one answer: host RAM for a CUDA
card reached through WSL2 (`cuda_pool::card_is_reached_through_wsl`, `/dev/dxg`), beside the live
cache everywhere else. `model_worker::snapshot_room` plans the home AND the positions that fit
there, and both inserts REQUIRE that plan (`SnapshotRoom`), so the memory a snapshot was sized
against is the memory it lands in. Host RAM is bounded by `kv_budget::host_snapshot_budget`
(available + already held − a quarter of the machine, under `InferenceConfig::saved_prompts_mb` first); the
card's KV budget and `set_external_reserved` count only `BesideLive` bytes; `PrefixCache::release`
evicts only the home that needs the room. A/B `SWARMLLM_PREFIX_CACHE_HOME=card|host`.

**What a change must keep.**
- **Not on native Linux.** There the pool grows fast at any uptime, and the copy is pure cost.
  Native Windows (WDDM without WSL's GPU paravirtualisation) is unmeasured: measure before
  widening the gate.
- **The copy moves one layer at a time**, dropping each card transient before the next, so the
  card never holds more than one layer's copy (~9 MB here).
- **A narrowed host-RAM layer stays a view** (`narrow_snapshot`); the restore copies it to the
  card as it is and `LayerKv::append` compacts it there. Test
  `a_host_ram_snapshot_narrows_to_a_view_and_restores_only_the_prefix` fails without it.
- **Dropping a host-RAM snapshot frees nothing on the card.** Counting it as freed would let
  through a refusal the card still owes (test
  `a_snapshot_in_host_ram_is_neither_charged_to_nor_evicted_for_the_card`).
- **Still owed:** the end-to-end figure at ≥ 48 h of uptime.

**Elsewhere, a card with no room beside its live cache keeps the copy in host RAM (2026-10-20,
#321).** Outside WSL2 the copy stays beside the live cache, cut to what fits. A tester's 12 GB card
holding two segments of a 30B had ~190 MB left for caches; the cut copy did not cover the next
turn's opening, and the whole split read a 3,718-token prompt again (103 s on the peer abroad). A
card's copy that does not fit whole now goes to host RAM when that holds more
(`model_worker::room_off_the_card_if_more`; `SnapshotHome::may_leave_the_card`: a card, not under
`SWARMLLM_PREFIX_CACHE_HOME=card`). Host RAM is asked only when the card falls short. The "not on
native Linux" bullet above is about the DEFAULT home; this fallback is for a copy the card cannot
hold. Test `a_snapshot_the_card_cannot_hold_whole_goes_to_host_memory`.

From the rules file (moved 2026-11-29):

**`prefix_cache::SnapshotHome::for_device`** is the one answer to where a snapshot is kept: host RAM for a card reached through WSL2 (`cuda_pool::card_is_reached_through_wsl`), beside the live cache elsewhere. `model_worker::snapshot_room` is REQUIRED by both inserts; host RAM is bounded by `kv_budget::host_snapshot_budget`; a card's copy that does not fit whole goes to host RAM (`room_off_the_card_if_more`, #321); the card's budget and `release` see only `BesideLive`. Judge a change by `pool_reserved_mb` rises, not tok/s on a fresh boot (gotcha #834). A/B `SWARMLLM_PREFIX_CACHE_HOME=card|host`.


**No home holds a whole copy: the conversation stays in its own buffers (2026-12-30, #830).** A 20-30B mixture placed by use fills both
memories of a 16 GB computer with an 8 GB card: the card is planned for one conversation, the experts sit in pinned memory. Every save
was cut or dropped (`available_mb=3987 budget_mb=0`), so every turn read the whole conversation again. A copy is only needed where the
live cache goes on; a finished request's does not. `snapshot_room` now answers `SnapshotHome::InPlace` for `ReplyAhead::DoneAndFreed`:
the entry is the live buffers themselves (views, no copy), and `save_prompt_opening` clears the request.
- **Its bytes are the BUFFERS'** (`pair_bytes`), not what is read of them: a cache is born at its reservation.
- **The next turn takes it out** (`PrefixCache::find`, where it shares at least half) and writes it into a new cache layer
  by layer, each old layer freed as its new one is made. A restore never appends into the old buffers, so nothing shares one that is written.
- **It leaves the cache BEFORE that turn's room is weighed** (`FoundPrompt`, a guard: a refusal puts it back). Its memory is the room the turn is
  restored into, so admission counts it as ours (`handed_to`, beside free memory) and never as another's saved prompt. Until the review of
  2026-12-30 it left after: counted beside the turn's own claim, it cost another chat its saved prompt for room that was coming back; and on a
  model shared by a card and the processor the card's pass could let go of this very entry, whose processor half was then neither cached nor
  free, and a turn that fits was refused. `handed_to` answers the same for a copy let go of between the two passes, or cut for its reader.
  A refused turn puts it back AND counts it (`put_back`, all three admissions); one whose layers came back only in part clears its caches and
  reads the prompt from the first word (12-31).
- **"Keep on this computer" goes with the request** (`KvCacheStore::kept_here`, set by `FoundPrompt::take`, read by the insert itself): a
  replaced entry passes its mark to the one that replaces it (#251 (2b)), but one handed over is replaced by nobody, and with
  `share_prefix_cache_with_peers` on its blocks were announced after the next turn. A restore that fails clears the caches, not the request.
  The third way out was the disk (#605): a prompt read back by a new worker had lost its mark, so the file carries it (`Header::kept_here`; one
  that does not say counts as kept) and `restore_saved_prompt` marks the request.
- **On a processor a copy that fits only once ANOTHER conversation goes is no copy** (`snapshot_room`, `evict_bytes > 0`): the finished cache is
  already held, and two chats taking turns each read theirs again. Not on a card: there a long prompt takes the room of one kept so.
- **Stop during that read gives it back** as far as it was read (`give_back_the_conversation`): the entry had left the cache.
- **A long prompt of another conversation takes its room** (`let_go_of_those_in_place`, past one narrow forward, 512 tokens): the width a
  prompt is read at follows the room (#829), and #257's rule stands. llama.cpp's server gives up a slot the same way.
- **Every reader cuts it as a view** (`narrow_snapshot_as`): the disk's write, another computer's block. A second copy is what had no room.
- Never where a cache slides or a layer is recurrent (written in place, cannot be cut back); never packed, never a later save's base.
- **Measured** (12-30 15:06-15:11, 30B-A3B Q2_K, 1,200 MB of the machine held by another program, three turns, with / without / without /
  with): the second and third turn's first word 0.25-0.31 s for 3.3-3.4 at ~4,150 tokens, 0.29-0.30 for 6.5-6.8 at ~7,800; every save
  that found `budget_mb=0` was kept in place (6 of 6, twice). With memory for a copy the same conversation began its replies alike.
  A copy cut short counts as none: 6,973 of 7,778 positions copied cost the next turn 1.3 s.
Prior art: llama.cpp's server leaves a conversation in its slot and copies it to `--cache-ram` when another prompt takes the slot; SGLang and vLLM
keep finished prompts where they are until room is asked for. A/B `SWARMLLM_SAVED_PROMPT_IN_PLACE=0`.

## A save copies only what the entry it replaces lacks (2026-11-29, FUTURE_WORK #367 (e))

**Why.** A growing conversation's every turn saved its whole prompt again: the turns before
it were already in the entry the save replaces, and were copied a second time. On this
laptop's card under WSL2 a 7B's 1,812-position save (99 MB) copied in 47-70 ms, and a
back-to-back ask waited for it — the first token of the second to fourth asks came 45-67 ms
later than the first's (2026-11-28). At 20K positions it is ~1.1 GB a turn. The cost is the
first touch of fresh host pages, not pageable memory: pinning was measured and bought
nothing (#367 (f), `~/swarmllm-gate/deep/pinbw_1129/`).

**What it does.** A saved prompt is held as runs of positions (`KvSnapshot::segments`,
`SnapshotSegment`, each shared by `Arc`). A save that replaces an entry whose tokens are a
prefix of its own keeps that entry's runs and copies only the positions past them, as one
more run (`snapshot_at`'s `base`). Restore appends run by run into a cache sized once for
the whole length (`SeqCache::append` writes each where the last ended, so the buffer equals
one append of their concatenation; every storage — f32, f32 + f16 mirror, f16 — converts
element by element). Narrowing shares the runs before its cut; the wire format joins them
(`KvSnapshot::joined_layer`) and is unchanged.

**When it does not.** `Segmenting` is a REQUIRED argument of `insert_from_kv`, chosen only by
`Segmenting::for_model`: whole for a model whose cache can slide (a slid layer's copy no
longer starts at the opening); one that carries a recurrent state keeps runs too since
2026-12-19 (below). A replaced entry is kept only where `base_extends` says its bytes are what a
whole copy would make — every layer present in both or neither, from position 0, the same
type and shape, kept where this save keeps it — and never past `MOST_SEGMENTS` (16) runs: a
restore sends each run to the card on its own, so the 17th save copies the whole prompt
again as one run. A prompt carrying a picture is never a key (§ "An image sits at its
marker", `inference.md`), so equal tokens give equal keys and values.

**Accounting.** The room is planned with the replaced entry's bytes as let go and the whole
new snapshot as coming; the kept runs move into the new entry instead of being freed, so what
is held at the peak — what stays, the base, the new run — is what the plan sized. Since #639 (2)
(below) two live entries can share a run, so every byte figure counts a run once
(`held_once`, `Measure`): the cache-wide `bytes_on` / `bytes_in`, both byte caps
(`make_room`, `evict_over_caps`), and an eviction credits only what it frees NOW — its states
and the runs no other entry, nor the save in hand, still holds (`frees_now`,
`take_least_recently_hit`); `LetGo::of` counts a replaced entry's freed bytes the same way
and adds the base's runs a staying entry holds anyway. Where nothing is shared each figure is
the plain sum it was. The three traps were in memory `issue367e_plan_1129.md` § 2: a double
count (early eviction), an early free (a refusal let through), an overstated let-go.

**A failed copy keeps what it had.** A whole copy that fails keeps neither the old entry nor
the new (`a_restored_snapshot_is_freed_by_the_save_that_replaces_it`); a delta copy puts its
base back (`PrefixCache::put_back`), since the copy took nothing from it.

**Tests** (each red with its part of the change switched off, 2026-11-29):
`a_growing_conversations_save_copies_only_the_positions_past_the_entry_it_replaces` (runs
kept by `Arc`, only each turn's positions copied, restore and bytes equal to the whole
copy's), `a_conversation_held_in_the_most_runs_is_copied_whole_again`,
`a_failed_delta_copy_keeps_the_entry_it_would_have_replaced`,
`a_base_is_kept_only_where_its_bytes_are_what_a_whole_copy_makes`,
`a_snapshot_in_runs_restores_narrows_and_sends_as_one_copy`.

**Measured** (2026-11-29, `~/swarmllm-gate/deep/fr/conv_ab_1129.sh`: Qwen2.5-Coder-7B on this
laptop's card under WSL2, one CUDA release binary, `SWARMLLM_PREFIX_SEGMENTS=whole` the off arm,
arms ABBA on a fresh node each, live node stopped, safety kit, 0 driver events; an 8-turn
conversation from the 1,812-token speed prompt, ~200 tokens a turn, asked back to back). The
node's own save lines: each save from the second on copied only its turn's 175-206 positions in
7-31 ms with 2-14 minor faults, keeping 2-8 runs; the whole arm copied 2,010-3,163 positions in
37-108 ms with 306-3,130 faults. First token, turns 3-8, min of the two arms of each kind:
**143-164 ms against 167-207 ms** (mean 152.8 against 181.4), lower on every turn; turns 1-2
level. The whole copy grows with the conversation and the delta does not.

**Prior art.** vLLM's prefix caching shares reference-counted KV blocks between requests and
computes or copies only the blocks a request lacks; llama.cpp's server copies a slot's whole
state into its host prompt cache (`server_prompt_cache`), no delta.

**A split's segment saves the same way** (step 5, 2026-11-29). `finish_chain_insert` takes the
same REQUIRED `Segmenting` (the worker passes `Segmenting::for_model`) and keeps the longest
split entry it replaces as its opening, cut first to `chain.len() * chain_block` (a chain's
hashes prove only whole blocks equal; `narrow_snapshot` shares the earlier runs and cuts the
last), where `base_extends` allows; a failed copy puts the uncut entry back. The copy runs
after the answer is sent, before any decode message, so the cache holds prompt rows only — a
far end's dead tree rows (`live_rows`, #510) are a decode matter and never reach it. The
node's line `DIAG: prefix-cache stored a split's prompt` carries `copied_positions`,
`kept_positions` and `runs`. Test `a_split_conversations_save_copies_only_the_blocks_past_its_last_one`
(runs kept by `Arc`, restore and bytes equal to the whole copy's).

**A recurrent model's conversation keeps its runs too (2026-12-19, FUTURE_WORK #639's residual).**
Until then a model with recurrent layers (Qwen 3.5) saved every turn whole, and a save replaced only an
entry of its own length (`replaced_by_tokens`: a state restores at exactly its position), so a six-turn
conversation held six whole copies. Now a save that is a pass's END (`Saved::End`; a first turn's opening
is `Saved::Opening`, through `insert_opening_from_kv`) also replaces the conversation's earlier save it
extends (`Entry::extended_by_a_recurrent_save`: no chain, not an opening, carries a state, a strict prefix),
keeping its attention runs as the base; the states are copied whole at their own position past it
(`snapshot_at`), and `base_extends` takes a recurrent base only where the live cache carries states too.
The opening is never replaced (an opening's save that finds its entry already there marks it,
`mark_opening`), so a new conversation still resumes there; it is never REPLACED as a base, and since #639 (2) (below) the
first turn's end shares its runs instead of copying them beside it. A split's chain save does the same since 2026-12-21 (below, **A split's segment
too**). A/B `SWARMLLM_RECURRENT_SEGMENTS=whole`
(every turn a whole copy of its own, as before). Measured (`~/swarmllm-gate/n1219/open639/open639f.sh`,
one CUDA release binary, a fresh node per arm, live node stopped, safety kit, 0 driver events; a six-turn
conversation from a long opening, then a new one): on the card (Qwen3.5-4B, 7,754-token opening, ABBA)
each save from turn 2 on copied 18-22 positions in 81-99 ms against the whole ~243 MB in 194-316 ms, the
first word of turns 2-6 came in 0.20-0.24 s against 0.30-0.44 s (one 3 s outlier in each kind, outside
the worker's own `ttft_ms`), and the cache held 2 entries against 6; on a processor (Qwen3.5-2B, 3,745
tokens) 55-59 positions in 3-7 ms against 10-22 ms, 2 entries against 7, all 8 replies byte-identical to
the off arm. A card rerun recording the thinking text (`open639g.sh`) gave all six turns identical to the
off arm; the new conversation resumed at the opening (7,754) instead of turn 1's end (7,757) and its card
reply parted, the card's width non-invariance. Tests:
`a_recurrent_conversations_save_keeps_its_last_runs_and_never_the_opening` (red with the replacement off:
one run, `[20]`; red with the opening guard off: the opening replaced).

**A conversation's first save shares the opening it resumed from (2026-12-21, FUTURE_WORK #639 (2)).**
The opening is kept for every other conversation, so it was never a base: each conversation's first end
save copied it whole beside it — on this laptop's card under WSL2 242 MB in 144-232 ms for Qwen3.5-4B's
7,754-token opening, and the opening's bytes again in the cache for every conversation sharing it. Now
such a save extends the opening without replacing it (`Base::Staying`, found by
`PrefixCache::opening_to_share`: the longest first-turn opening whose tokens open the prompt, only where no
entry of the conversation is replaced, checked by `base_extends` against the live cache where the opening
is kept); both entries hold its runs by `Arc`. The room plan counts those runs as the save's own, in the
memory they are in and only there (`LetGo::of`'s `base`), so a plan in another home is a whole copy and
copies one; a save whose plan counted on keeping runs it then cannot keep is not made
(`planned_on_keeping`) rather than copied whole past its room. A/B `SWARMLLM_SHARED_OPENING=0`. Measured
(`~/swarmllm-gate/n1221/open639b/rig.sh`, one CUDA release binary, a fresh node an arm, live node stopped,
safety kit; three new conversations A, B, C sharing one system prompt, temperature 0): on the card
(Qwen3.5-4B, ABBA) the first saves of A and B copied 3-4 positions and 0 MB in 34-87 ms against 7,757-7,758
positions and 242 MB in 144-232 ms, B's first word came in 0.24-0.27 s against 0.385-0.387 s, and every
reply of A, B and C was byte-identical across the four arms; on a processor (Qwen3.5-2B, 3,745 tokens) all
three conversations' saves copied 1-6 positions against the whole 3,746-3,751 (5-9 ms against 14-22 ms;
B and C answered in 2.4-2.5 s against 3.2-3.3 s, one arm each), replies identical. A split's chain save
does the same since that night (below). Tests
`a_run_two_saves_share_is_counted_once_and_given_back_with_the_second` (red with an eviction credited its
whole bytes; red with the switch off), `a_byte_cap_counts_a_shared_run_once` (red with the caps summed per
entry), and the test above (red with the switch off). Prior art: vLLM's prefix caching shares
reference-counted KV blocks between requests and frees a block when its count reaches zero — here the count
is the `Arc`'s, and the byte figures follow the memory, not the entries.

**A split's segment too (2026-12-21, FUTURE_WORK #639's split residual).** A segment's chain save
(`finish_chain_insert`) offered `base_extends` no live state, so a recurrent base was refused and each turn of a
Qwen 3.5 split copied its whole prompt on every machine, the first conversation's end and every new
conversation's first save beside the opening. Now the live states are offered (a recurrent split entry is saved
where its pass stopped, a block boundary, so the cut to the chain's proven blocks is its whole length and the
state is never cut back), and a save that replaces nothing extends the longest entry marked an opening
(`mark_chain_opening`) whose chain opens its own and which holds exactly its whole blocks
(`PrefixCache::chain_opening_to_share`, `ChainBase::Staying`), checked by `base_extends` in the home the room
chose. The room is still planned for a whole copy, so a base refused at the copy still fits; the cost is a save
refused on a full card that the new positions alone would fit (the token path's `planned_on_keeping`, not yet
here). Rig and figures: FUTURE_WORK #639 (B held the runs of 2,944 positions against 7,424; 20 replies
byte-identical). Tests `a_split_segments_recurrent_save_keeps_its_last_runs_and_copies_its_states`,
`a_split_conversations_first_save_shares_the_opening` (red with the states withheld and the opening not offered).

## A split's stored prompt lives in the worker's prefix cache, under its one budget (2026-10-09, FUTURE_WORK #10)

A segment keeps its part of a split's prompt between turns
(`docs/invariants/network.md` § "A split keeps its conversation's prompt between
turns") in the worker's `PrefixCache` — chain-keyed entries
(`Entry::chain`, `chain_block`) beside its token-keyed ones, never in a second
store. **Why not a store of its own:** gotcha #440 was a cache whose snapshots
nobody charged — a long prompt's live cache spilled to host memory at 3-5 tok/s
with nothing refused or logged. In the same cache the entries inherit the
charge (`set_external_reserved` after storing, as the generate path does), the
sizing before the copy (`model_worker::snapshot_room` → `kv_budget::plan_snapshot`),
the byte and entry caps (`evict_over_caps`, shared by both kinds), and the
eviction before a refusal (`claim_room`'s evictor).

**The order in `handle_forward`** is the generate path's: look the stored
opening up (`lookup_chain`) BEFORE admission, admit `restored + computed`
positions (only a RESUMED pass counts what it restores — the local-embedder path
also sends its prompt pass at a nonzero position, with nothing before it), then
copy it in (`hydrate_request_from_snapshot`) AFTER — the copy is itself an
allocation the admission must have room for. A lookup that misses, a hydrate
that fails or one that restores a different number of positions than the pass
resumes from is `PromptCacheMiss`, never a forward computed from the wrong
opening.

**What is stored.** After the prompt pass, `insert_chain_from_kv` keeps as many
WHOLE blocks of the request's cache as the cache holds, the card has room for
beside the live cache, and the byte ceiling allows, and answers how many — what
the coordinator may resume from next turn. A growing conversation keeps ONE
entry (a chain the new one extends is dropped), as on the token path. A model
with a recurrent state (Qwen 3.5's DeltaNet) stores nothing: its state cannot be
cut at a block boundary.

**When it is copied (2026-11-11, #433): after the answer is sent.** The store is
PLANNED at the final piece (`plan_chain_insert`: the blocks, the room, what it
replaces — answered in the `LayerResult` as `prompt_blocks_stored`) and COPIED
once `send_worker` has handed the answer on (`finish_chain_insert`). Before,
every segment copied the whole conversation from position 0 before answering, so
the copies of a chain ran one after another in front of the first token. On
`split_rig.sh splitcache TURNS=5` (Llama-3.2-3B, A shard 0, B the rest, both on
the processor, one binary, arms ABBA), B's copy was 450-475 MB at 150-580 ms, and
the coordinator's prompt pass read:

| turn | stored after the answer | stored before (`SWARMLLM_SPLIT_PROMPT_SAVE=before-answer`) |
|---|---|---|
| 2 | 1541, 1303 ms | 1959, 1673 ms |
| 3 (stores nothing: under a block added) | 1294, 1178 | 1257, 1225 |
| 4 | 2332, 2379 | 2709, 2583 |
| 5 | 2189, 2134 | 2385, 2349 |

Turn 3 is the control: it copies nothing, and the arms agree. The copy now
delays the request's NEXT forward instead (the first decode step, 200-630 ms
against ~68 on one machine); over a real link part of it runs while the answer
crosses back and the coordinator's own layers run. Replies identical in all four
arms. Prior art: llama.cpp's server saves a slot's prompt when the slot is
reused, after the reply (the whole-model path's `prompt_saved_when_done` follows
it); vLLM and SGLang copy nothing — the cached blocks ARE the request's blocks,
referenced (SGLang's `cache_finished_req` inserts prompt AND output at the end).
**Still on the first token: the RESTORE** (`hydrate_request_from_snapshot`,
110-180 ms for 450 MB here) copies the stored opening into a fresh live cache in
every segment, before the forward; a cache whose stored blocks ARE the live
ones (the paged designs above) would remove both copies and is a redesign.
**The delayed decode step is never a speed** (v0.3.282 review): the coordinator
notes each segment that promised a copy and records that segment's next decode
step cold (`SharedState::note_prompt_copy_promised`, `PROMPT_COPY_DELAYS_FOR`) —
`docs/invariants/scheduling.md` § "A node is ranked on warm work only".

**Resumes come in whole blocks.** A turn resumes from the last WHOLE block the
turn before it stored (64 positions): a turn adding less than a block stores
nothing new (`covered_by_chain`), and the next resumes where it did — on the rig
turn 4 resumed at 2304 like turn 3. The rig's PASS asks exactly that: each turn
resumes from all its predecessor's whole blocks.

## A split's drafter keeps its prompt between turns, in RAM (2026-12-23, #705)

**What it replaced.** Each turn of a conversation is a new attempt under a new key (`engine_drafter::draft_key`), so the
model that guesses for a split read the whole conversation again every turn, at ~163 tokens a second on the processor,
while the split's own segments resumed theirs (#10). Since #704 the reply no longer waits for that read, but it is written
without guesses until the read ends.

**The rule.** The drafter's first call of a turn looks its prompt up in the worker's `PrefixCache` before admission and
takes it back after (`model_worker::begin_a_drafters_reply` → `take_back_a_saved_prompt`, the one helper both whole-model
paths use as well), then reads only what is new. Its read ahead of the reply saves what it read once the answer is out
(`keep_a_drafters_prompt`); a read told to stop because the reply was over saves the whole chunks it finished
(`keep_what_a_stopped_read_left` — the chunk it stopped in is cut from every layer by
`executor::put_back_where_the_step_began`).

**What a change must keep.**
- **Only where the drafter's cache is in the machine's memory** (`drafter_keeps_its_prompt`). A drafter is the card's guest
  (`process_pool::Tenancy`), so it claims no graphics memory for prompts it can read again.
- In memory only: `save_opening_in_memory` is `save_prompt_opening` without the disk tier, and `KeepAsked::OnThisComputer`
  keeps the entry out of every manifest, so no other computer is told of it.
- A recurrent drafter is taken back whole or not at all (#228): it is read to `PrefixCache::save_point` and saved there,
  short of the prompt's end, where the next turn's text still agrees.
- The copy is weighed against the machine's free memory as it stands (`room_beside_live` → `kv_budget_now`), and older
  prompts go first. The daemon's admission of the drafter as a guest does not count it, as for every worker's saved prompts.

**Measured** (`~/swarmllm-gate/n1223eve/turn705.py`, `turn705.out`: Qwen3-14B over this laptop and Australia, parts 0-8 and
9-15, the 1.7B drafter on the processor, ONE CUDA binary, a fresh start an arm, one pass each; three turns, the first
~2,034 tokens): the second turn took back 1,920 of its 2,119 tokens and the third 2,115 of 2,264. The reply was written
without the drafter for 1.3 and 0.9 s, against 14.1 and 15.8 with the switch off, and the whole 120 tokens took 17.4 and
18.4 s against 20.9 and 21.4. The first turn's 60-token reply ended before the read did, and what that stopped read left is
what the second turn took back. With the drafter on the card (parts 0-4 here) it was ready before the prompt pass on all
three turns, so nothing is lost by keeping nothing there.

A/B inside one binary: `SWARMLLM_DRAFTER_KEEPS_PROMPT=0`. Tests `the_next_turn_reads_only_what_is_new_and_guesses_the_same`,
`a_read_told_to_stop_leaves_the_next_turn_what_it_read`, and on a real Qwen 3.5 file (ignored)
`a_recurrent_drafter_takes_back_what_it_read_last_turn`.

**Prior art.** exo PR 2576 (first token 0.79 s to 5.73 with a drafter, fixed by keeping its cache between turns);
llama.cpp's server cuts its draft context to the prompt's common prefix; ours beside a whole model,
`SiblingDrafter::start_a_reply` (#541 (g)).

## A prompt pass read in pieces is admitted once, for its whole span (2026-10-10, FUTURE_WORK #171)

A forward carrying `LayerForward::prompt_span` is one piece of a prompt pass
(`docs/invariants/network.md` § "A split reads its prompt in pieces"). In `handle_forward` the
FIRST piece (`index_pos == span.start`) does everything a whole pass does — clears the request's
cache, restores #10's opening, and is admitted (`ensure_room_for_prompt`) for `span.end -
index_pos` positions, not its own; a LATER piece clears nothing, restores nothing, is admitted
nothing, and must continue exactly where the cache ends or it is refused. **Why the whole span at
the first piece:** gotcha #447 — a segment's prompt pass admitted chunk by chunk filled a 6 GB
card until attention's transient allocation, not the cache, hit the wall 22 s in, with no
standby. Admitted once for the span, the reservation (`set_reserved_positions`) sizes the caches
for the whole prompt at birth, and a later piece appends without growing. #10's store runs at
the FINAL piece only; a piece outside its span is refused (`PromptSpan::holds`). The batch path
never takes a piece (`forward_is_schedulable`).

From the rules file (moved 2026-11-29):

In `handle_forward` the FIRST piece of a `prompt_span` clears, restores and is admitted for `span.end - index_pos` positions (gotcha #447); a later piece is admitted nothing and continues exactly where the cache ends. #10's store runs at the FINAL piece only.


## A split's local segments are admitted together, before the first forward (2026-10-13, FUTURE_WORK #263)

**With no worker yet, the loads are weighed together too (2026-12-26, FUTURE_WORK #785).** Two places asked whether a plan's layers would load, and neither asked it of
the plan: a peer's question weighed the first range alone (`peer_load_refusal`), and a computer leading a split itself weighed none (`Admission::NoWorker => Ok`). A question for
Qwen3.6 35B went to a head given layers 0-4 and 30-40; it loaded 0-4 (2,662 MB), was refused 5,487 MB more for 30-40, and said so after 109 s. `ModelProcessPool::later_ranges_refused` adds
each later range's growth (`range_growth_mb`, what the growth itself is charged) to the first's fresh spawn (`fresh_spawn_machine_mb`), against the same reading a spawn is admitted by
(`machine_would_take`), and refuses with the layers that would load, which the re-plan holds this computer to. Processor only: where the card takes part each range is split between the two and
the split is not known before the first has loaded, so the growth's own ladder answers there. A worker that is running is weighed as before. Prior art: Kubernetes sums a pod's containers before
it binds the pod to a node. Test `a_plans_runs_are_weighed_together_before_the_first_loads` (room for either run and not for both, asked by a peer and led from here).

`PipelineExecutor::forward_through_segments` — the choke point every prompt pass goes through
(the kept pass, the pass in pieces, the plain one) — asks this node's worker, before any segment
runs, to admit the prompt over EVERY range the plan gives this node at once
(`ModelProcessPool::admit_prompt` → `DaemonMsg::AdmitPrompt` →
`model_worker::admit_prompt_up_front`). One decision: `admit_prompt_over` is
`ensure_room_for_prompt`'s body over several ranges — the per-token cost summed (a range inside a
loaded one pays its share; a range not loaded yet pays the loaded layers' average), the tightest
budget binding, the same reply reserve, release of finished conversations and eviction of cached
prompts. Admitted, the worker records the ranges (`KvCacheStore::record_ranges_admitted`); each
local segment's first forward then starts its cache afresh WITHOUT forgetting the request's
promise (`clear_request_caches`, not `clear_request`) and skips its own admission
(`admitted_up_front`). The served-context refusal still runs per forward.

**What it replaced.** Each local segment was admitted when its own forward arrived, against one
shared store. A tester's node (test round 3, v0.3.236, RTX 3060 12 GB) was planned three local
segments of Qwen2.5-14B (0..1, 8..20, 32..48 — 30 of 48 layers) between peers in Italy, Belgium
and Thailand; a 6,002-token prompt's first two segments fit, and the LAST was refused
(`budget_mb=388 short_by_mb=378`) after the peers had read the prompt for 277 s, 125 s and 30 s.
The same shape on v0.3.235 cost 12 s of remote prefill. vLLM asks the block manager
`can_allocate` for a whole sequence group before scheduling its prefill and never per layer
during it; a prompt that can never fit is `AllocStatus.NEVER`, not a retry.

**Only where a peer takes part** — a plan of this node alone loses nothing to the per-segment
check, which a first local segment runs before anyone else anyway. A prompt that is not text (an
image, pre-made embeddings) is left to the per-segment check, and so is a model no worker here
runs yet, once its ranges would LOAD together (below). A refusal cleans the
request's bookkeeping at once (a reservation would otherwise hold room until the re-plan) and
carries `layers_that_fit` — the share of the asked-for cache the room holds, times the plan's
local layers, rounded down — which the re-plan holds this node's TOTAL layers to
(`docs/invariants/scheduling.md` § "A re-plan is warranted by a changed fact"). Log line on the
coordinator: `DIAG: KV admission up front — …`.

**The wait is bounded, and the bound is not on the work** (`UP_FRONT_ADMISSION_WAIT`, 1 s). A
worker answers one message at a time (`run_worker`'s loop awaits each `handle_daemon_msg`), so an
admission sent while it reads ANOTHER request's prompt is answered only when that forward ends —
time a peer's first segment of this request never used to wait. The answer itself is a budget
sum and one device reading. Past the bound the pass goes ahead as before, each local segment
admitting itself; the admission still reaches the worker ahead of this request's forwards, so a
late "yes" is still recorded and honoured, and a late "no" leaves the per-segment check to refuse.
The conversation is noted on the worker (`note_conversation`) only on a "yes". Test:
`an_up_front_admission_does_not_wait_on_a_busy_worker` (a fake worker that never reads).

**Worker IPC compatibility.** A worker can be newer than its daemon, never the reverse in one
binary; the worker sends `PromptAdmitted` / `PromptRefused` only in answer to `AdmitPrompt`.

**Up front, nothing is evicted (2026-10-20, #321).** The up-front admission runs before any
segment has looked its saved opening up, so a prompt that fit only once saved prompts went
evicted the least recently used ones — on a tester's node, the very opening the pass was about to
resume from, and every segment then read the whole prompt again. `Admitting::UpFront` (a
REQUIRED argument, beside `Record` and `OnlyWeigh`) answers such a prompt
`Admitted::LeftToTheForwards`: nothing evicted, no ranges recorded, and each segment admits
itself after its lookup — the order § "A split's stored prompt lives in the worker's prefix
cache" requires. A refusal and a plain fit are unchanged. Test
`an_up_front_admission_leaves_saved_prompts_to_the_forwards`.

**Residuals.** A PEER's segments are weighed before the pass too since 2026-10-18 (#252 (b), the
next section). The planner itself does not yet ask our cache
room before planning — #252 (1). A later attempt of the same request that sends no admission (a
re-plan of this node alone) finds the earlier attempt's record: a subset of ranges the same
prompt was admitted for, under the same reservation, so it is still covered. Tests:
`an_up_front_admission_survives_each_segments_first_forward` (kv_cache),
`a_refused_prompt_says_how_many_of_its_layers_fit`,
`a_prompt_is_admitted_up_front_only_where_a_worker_runs_the_model`.

**A worker the forward will replace is skipped (2026-10-26, #350).** An admission marks
the worker in use for the request (`note_conversation`), and `grow_worker`'s retirement
keeps a worker in use — so an idle worker that could not grow into the plan's range, and
would have been replaced, was pinned by the very request that needed it replaced: a 70B's
[0..28) refused "its worker is already holding 6236 MB" (request `c2cde5c3`). Its caches
are not the ones the prompt will use; `forward_replaces_the_worker` (not held, not grown
beside, nothing using it, loading in its place) answers like "no worker". Evidence and
test: `docs/invariants/scheduling.md` § "An idle worker's own memory is the fresh run's,
and its own request does not pin it".

## A split's peers are asked about room before the pass too (2026-10-18, FUTURE_WORK #252 (b))

#263 asks this node's worker before any segment runs; a PEER's segment was still admitted only
when its forward arrived — after every machine before it had read the prompt — and its refusal
barred it from the re-plan, though most of its layers might have fit. On the `split_rig.sh peerkv`
tight case (v0.3.242: a peer on the processor with 660 MB for conversations, a 5,097-token prompt)
that was a 503 after 132.8 s with the peer refusing two forwards, and up to 712 s on another
shape. A field refusal on v0.3.243 (12:17Z 10-18, Qwen3-30B-A3B) refused the same peer twice.

**The mechanism.** `PipelineExecutor::admit_segments_up_front` (`pipeline/distributed.rs`, the
#263 call site) sends `SwarmMessage::PromptAdmissionAsk { request_id, model_id, layer_ranges,
prompt_tokens }` to each peer whose segment runs after other work
(`pipeline::prompt_admission::peers_to_ask`; a peer whose only segment opens the pass is not
asked — its own forward answers as early and nobody has read the prompt yet), concurrently with
this node's own admission, and only to a connected peer advertising `features::PROMPT_ADMISSION`
(bit 25). A "no" carries `layers_that_fit` and what it counts (`LayersCounted`); the coordinator
records it with the start it was counted from (`SharedState::note_peer_prompt_refusal`, the fewest
per start and kind — `scheduling.md` § "A peer's count of what fits is weighed in its own unit") and returns
`ServiceUnavailable` — ALWAYS that class, whatever the peer wrote. The router re-plans (a remote
segment was planned), and `gather_candidates` holds that peer's TOTAL layers to the figure on
every rung (`max_hostable_layers_at_ceiling`, which `clamp_to_ceiling` applies to every bound) with
`prompt_memory_refused` and `memory_refused_this_request` set — the same treatment #263 gives
this node. Nothing bars the peer: the bar for a forward's refusal is set in dispatch when its
error result arrives, and an up-front answer never passes there.

**A question is weighed, never granted.** The asked node runs #263's arithmetic and records
NOTHING: `ModelProcessPool::weigh_peer_prompt` sends `IpcAdmitPrompt { only_weigh: true }` under a
FRESH correlation id, and the worker's `admit_prompt_over` takes `Admitting::OnlyWeigh` — a
required argument, so no caller can forget it — under which it sets no reserved positions,
records no promise, releases no ended conversation (it counts what the release WOULD free,
`KvCacheStore::finished_conversations_bytes_in`), treats "fits after an eviction" as fits, and
cleans nothing; the pool notes no conversation. The request's forwards are admitted as they
always were when they arrive. This is vLLM's split between `can_allocate` (a question) and
`allocate` (done only once the group is scheduled).

The first design ADMITTED on a peer's ask — the room held until the forwards, the request's end
or the KV TTL, at most four outstanding asks per peer — and a security review the same day
(security-reviewer, 2026-10-18) found it unsound: (1) the pool registered the worker's answer slot
under the asker's request id, and a request id is known to every machine on a route, so a peer's
ask could take a live forward's answer — the request failed and an honest node was barred;
(2) an ask reserved up to the whole budget for the TTL and could be refreshed forever, so any peer
could refuse or evict the owner's own prompts, the per-peer cap counting asks not bytes;
(3) refused asks were unmetered worker work and a free reading of this node's memory and
activity; (4) the coordinator let the peer's TEXT choose the error class
(`reclassify_flattened_error`: a forged "Validation error:" ended the request 400, no re-plan),
unbounded and logged unescaped; (5) a route member could overwrite another coordinator's promise.
Weighing closes (1), (2) and (5) by construction — nothing is keyed by the asker's id and nothing
is held. A second pass over the redesign found four smaller holes, each fixed: the question's
response slot stamped the worker's `last_used`, so one question every 5 s from any peer kept a
model from ever being idle-unloaded or reclaimed (`WorkerHandle::register_question` takes the slot
without the stamp); a late answer to one attempt's question settled the re-plan's, the request id
being the same (every question carries a fresh `ask_id`, echoed in its answer, and the wait is
keyed by it); the worker's refusal arithmetic over peer-named ranges overflowed — a panic in a
debug build, the worker with it (`layers_named` saturates, `layers_that_fit` multiplies in u128);
and an unweighed answer (over budget, metered) cost a task and an info line each (now one
`try_send` from the dispatcher and a debug line). What weighing gives up: two coordinators asked at once may both hear "yes" and one
forward is then refused as before — no worse than before the question existed.

**Bounded on both ends.** The coordinator waits `UP_FRONT_ADMISSION_WAIT` (the asked worker's own
bound) plus two round trips to the slowest peer asked (`answer_wait`: `ack_srtt_ms`, else the
ping; an untimed peer counts 500 ms, none more than 2 s), and stops waiting when the request is
cancelled. Past the wait the pass goes ahead and each segment admits itself, exactly as before the
ask — a peer that never answers costs at most ~5 s, never a refusal. The asked node weighs at most
`ASKS_PER_PEER` (12) questions a minute from one peer and `ASKS_PER_NODE` (60) from all
(`daemon::state::prompt_admission::AskBudget`, a sliding window pruned as it goes); past either it
answers "go ahead" without the worker — the pre-question behaviour, so a flood costs an honest
coordinator only its early answer (closes (3)). A metered connection answers `Refused` with 0
layers (its forwards would be refused, #277). A malformed ask (no range, an empty or reversed one,
more than 16, no prompt) is dropped.

**Words.** The asked node's refusal goes through `sanitize_peer_facing_error`, as a forward's
does; the coordinator repeats it through `pipeline::prompt_admission::peer_words` — the error
type's "Service unavailable: " dropped, cut to 1,024 bytes, every control character a space —
so a peer cannot forge a log line or choose the reply's class (closes (4)).

**Wire.** Two new variants, never a changed one; gated at the sender on the feature bit, so an
older node is never sent one; neither is relay-eligible. An answer is accepted only from the peer
it was asked of, for the question it was asked: the waiter is keyed `(ask_id, NodeId)` and the
answer arm resolves the key of its authenticated sender; asker and answerer both resolve the peer through
`resolve_connected_peer_id_bytes`.

Log lines: coordinator `DIAG: KV admission up front — asked this split's peers` (asked, answered,
refused, took, wait) and `… a peer refused the prompt before the pass; re-planning`; the asked
node `DIAG: answered a peer's up-front prompt admission`. The worker's `refusing this prompt
before prefill` warning is a FORWARD's (or this node's own up-front admission's) — a weighed
question logs none. Rig: `split_rig.sh peerkv` (RIG_NETNS=1 beside a live node). Tests:
`a_peer_that_refused_the_prompt_up_front_is_held_to_the_layers_it_said_fit` (scheduler),
`the_room_a_question_is_weighed_with_is_what_the_release_would_free` (kv_cache),
`questions_are_weighed_a_few_a_minute_per_peer_and_in_all`,
`a_peers_question_does_not_mark_the_model_used`,
`the_layers_a_peer_names_cannot_overflow_the_refusal`,
`a_peers_refusal_is_repeated_bounded_and_on_one_line`,
`a_peer_is_asked_for_every_range_it_runs_after_other_work`,
`the_wait_for_answers_follows_the_slowest_link_asked`,
`only_an_ask_an_honest_coordinator_could_send_is_answered`.

**Measured** (`split_rig.sh peerkv`, `RIG_NETNS=1`, dev build, 2026-10-18, final design): the
tight case answers in 1.4 s — B asked once, answered in 3 ms (`took_ms=3`, `wait_ms=1004`),
refused with `layers_that_fit=12`, A re-planned once, and the reply is the accurate
`SwarmShortOfMemory` (A's two shards and B's twelve layers cannot hold 28), with NO forward
refused; v0.3.242 on the same shape: 132.8 s, B refusing two forwards. With A holding three shards
on four cores (B's worker then has 1,277 MB for conversations) B is asked, says "go ahead", and the
request answers 200 — the released v0.3.243 asks nothing there and also answers 200. The case
"B refuses, the re-plan gives A the excess, 200" did not arise in either shape; the clamp it rests
on is the scheduler test above.

**A "go ahead" also starts the load (2026-10-25).** A split's forwards reach each machine only
after every machine before it has answered, and a worker reads a range's weights on the forward
that first names it — so a split whose machines were all cold loaded one after another: Qwen3-30B-A3B
across three peers waited 73 s for its first token, three loads end to end. Now, after answering
`Proceed` (and only then, so the asker's wait never includes a load), the asked node loads the
ranges it was asked about (`ModelProcessPool::load_ahead_for_a_peer`): `get_or_spawn` as the
forward would — the swarm's tenant, weighed against the swarm's memory cap, refused where the
forward would be — then `DaemonMsg::LoadRange`, which the worker answers with `ensure_model_loaded`
(the forward's own call, a no-op on a range held). Not when the range is already charged to a live
worker, not during an inference outage, not past the ask budget (an unweighed answer loads
nothing), and only what a forward naming the ranges could load (`may_load_ahead`): each range inside
the model by the forward's own check (`layer_forward::layer_range_is_valid`), every part overlapping
it held here (a load of layers it lacks would spawn a worker to fail), at most two ranges
(`MAX_RANGES_LOADED_AHEAD` — a plan gives one machine a segment or two) and none overlapping
another. The security review of the change (security-reviewer, 2026-10-25) found the range check
missing: an ask for `[0, N+1)` of an N-layer model overlapped every part, so the worker dropped a
resident `[0, N)` it subsumed, read N layers for ~20 s, failed at the last one and left the range
charged — a forward is refused before it reaches the worker. It also found the loads unmetered
beside a forward's per-peer work slot (16 ranges an ask, nested ones each held as a copy), hence
the two-range, no-overlap bound. This is the one thing a question WRITES,
and it writes nothing a forward from the same peer could not: the same authenticated, registered
sender, the same metered refusal, the same admission; nothing keyed by the asker's request id, no
KV reserved, no conversation noted, and an ask about a range already charged spawns nothing, so
questions cannot keep a model from its idle unload. A first cut stopped at the spawn and measured
the serial figure — the spawn charges a range, the worker reads nothing until told. Measured (TinyLlama split across two nodes, `split_rig.sh split`, `RIG_NETNS=1`, a 50 ms round trip, every load held 20 s by `SWARMLLM_FAULT_LOAD_DELAY_SECS` on both nodes, dev build, 2026-10-25, two runs an arm): the first reply in 23.2-24.0 s against 43.6-43.7 s with `SWARMLLM_LOAD_AHEAD=0` — B's worker read its range in 20.5-21.1 s beside A's own load — every reply identical; the spawn-only first cut 43.5-43.7 s.
A/B `SWARMLLM_LOAD_AHEAD=0`. Rig: `RIG_NETNS=1 RIG_RTT_MS=50 ENV_A=SWARMLLM_FAULT_LOAD_DELAY_SECS=20
ENV_B=SWARMLLM_FAULT_LOAD_DELAY_SECS=20 split_rig.sh split` (add `SWARMLLM_LOAD_AHEAD=0` to `ENV_B`
for the control), the first ask's `DIAG: request complete` `total_ms` on A. Log lines: the asked node
`DIAG: loading the layers a peer's split will send here, before its first forward`, its worker
`DIAG: model-worker: read a range ahead of its first forward` (`load_ms`).

**With no worker, the asked node weighs the LOAD (2026-10-25, #345).** "No worker" answered "go
ahead" — there was no conversation memory to weigh — so a cold peer said yes to whatever it was
planned. Llama 3.3 70B Q4_K_M, request `b6a07b44` (08:38Z): no strict rung found a chain, the
`PeersAtCeiling` rung gave `aa3d1e66` (RTX 3060 12 GB, v0.3.252) layers 17-73, it answered the ask
"go ahead" (`asked=2 answered=2 refused=0`), and its first forward was refused at the spawn ("needs
about 30432 MB … `resources.max_ram_mb` is 24000 MB"). A forward's refusal is a peer failure, so
failover barred it (`tried=["aa3d…"]`), and the holders left had room for 43 of the 80 layers. Now
`weigh_peer_prompt` asks `ModelProcessPool::peer_load_refusal` first when no worker runs the
model: the first asked range is weighed as its forward's spawn would weigh it, charging nothing —
`get_or_spawn_once`'s rungs in its order (`fresh_spawn_machine_mb`: on a card whole or split by
`machine_mb_beside_card`, the SAME function the planner's `fresh_run_layers_for_planning` bounds
this node by, else the whole run on the processor), against the swarm's RAM cap with the idle
reclaim counted (`machine_would_take`). A "no" carries the widest run from the asked start that a
spawn takes (bisection, a run's charge growing with its width) and the spawn's own words
(`ram_refusal_words`), and the coordinator's re-plan holds the peer to it — the path #252 (b)
already had. The ask runs off the runtime's workers (`without_starving_the_runtime`: each weighing
parses the header). What it does not weigh: a later range (it grows the first's worker) and the
card's idle reclaim (as the planner's bound). A live worker asked for a range it lacks was not
weighed either until #349 (below).

**A live worker asked for a range it lacks is weighed too (2026-10-25, #349).** Two requests of
the same 70B failed past #345 on `aa3d1e66`: an earlier plan had loaded [26..66) there, the next
asked for [13..73), and the worker's prompt check — the only one made when a worker runs — said go
ahead. The first forward grew the worker, the card could not take the range, nothing was using the
worker so the growth ladder RETIRED it, and the fresh spawn then asked 29542 MB of the 24000 MB
budget: 40 loaded layers lost, the forward refused, the peer barred (requests `fd9ed40c`,
`c8060e2f`). Now `weigh_peer_prompt` weighs the load whenever the worker does not hold the first
range, by `ModelProcessPool::forward_would_load` — the growth ladder's outcome, charging nothing:
the range beside what the worker holds (`growth_would_be_admitted`, the same `growth_figures` and
verdict `charge_additional_segment` uses), else, only where nothing is using the worker, a fresh
spawn in its place (`a_fresh_spawn_fits_in_place_of_the_worker`: `fresh_spawn_machine_mb` with the
worker's card memory counted free, against `machine_would_take` with its system memory released).
And the ladder itself asks that predicate before it retires, on either device: a worker is never
given up for a range that would not load in its place. Not weighed: the card's reclaim and split
rungs for a worker IN USE, so one can be answered no where the split would have taken the range —
the cheaper error, a refusal up front holding the peer to `layers_that_fit` where a refused forward
bars it. Tests `a_peer_with_a_worker_weighs_the_load_of_a_range_it_does_not_hold` (idle refused /
idle fits / in use) and `an_idle_card_worker_is_kept_where_the_range_would_not_load_in_its_place`;
the retirement that must still happen is
`an_idle_worker_that_cannot_grow_on_the_card_is_replaced_not_refused`. Test `a_peer_with_no_worker_weighs_the_load_it_is_asked_for` (fails with
the weigh off: the 8-layer ask is answered go ahead); A/B `SWARMLLM_PEER_LOAD_WEIGH=0`; log line on
the asked node `DIAG: a peer's split asks this node for more layers than a worker here would be
given memory for`.

From the rules file (moved 2026-11-29):

**The same question warms a route while its owner types (2026-11-29, FUTURE_WORK #516).** The chat box's
`POST /api/admin/models/{id}/load` loaded only a model run whole here (#424); a model split across computers or handed
to one met every cold worker at the question — a slice's cold load is p50 3.4 s, p90 8 s on this laptop's log (70B
6.4 / 11.6 s), and #263's per-request ask covers neither the pass's first peer nor a whole hand-off. Now, where the
model does not run whole here, `pipeline::prompt_admission::warm_the_route_ahead` takes the route preview's plan
(`Purpose::Preview`, no prompt, `KeepAsked::Unasked` — the question's scope and swarm-use rule, no header fetched, no
commitment booked), loads this node's segments as the owner's (`load_ahead_for_the_owner`) and sends every planned
peer, the first and a hand-off's included (`each_peer_with_its_ranges`), this question with 1 token: its "go ahead"
loads the ranges through the peer's own `may_load_ahead`, its answer is dropped unawaited. Nothing new on the wire,
and the asked node's bounds are unchanged; once a model a minute (`RouteWarmups`). Measured
(`split_rig.sh typing`, TinyLlama, `RIG_NETNS=1 RIG_RTT_MS=50`, every load held 20 s on both nodes, a dev build on the
processor, the question 25 s after `/load`, 2026-11-29 03:48-03:53Z): a split (A part 0, B the rest) answered in
1.63 / 1.61 s against 23.30 / 23.28 s with `SWARMLLM_ROUTE_PRELOAD=0`; a whole hand-off (A the header only) 1.37 s
against 23.01 s. Mechanism, read on the logs: A `DIAG: warming the route …` then its own `read a range ahead` and B's
`loading the layers a peer's split will send here`, both before the question, ONE spawn per node, and the hand-off
ran on the worker loaded `[0..22)` ahead (no growth). Every reply 200; the control arms logged none of it.

**The small model that guesses is loaded with it (2026-12-25, FUTURE_WORK #755).** The warm-up loaded a split's layers
and left out the model that guesses for it, so a first question's reply went a token a round trip until that had loaded;
on one computer the model's helper (#541) loaded at the first reply, ahead of its prompt. Both now load while the owner
types: `engine_drafter::load_the_helper_ahead` once this node's own ranges were asked for (their charge stands in the
room the helper is weighed for), and `DaemonMsg::LoadRange.sibling_drafter` for a model run whole here. Each asks the
reply's own choice (`engine_drafter_for`, `sibling_held_for`) and loads as the reply would: a guest, into memory that
stands free, evicting nothing (`a_helper_loaded_ahead_is_a_guest`). A/B `SWARMLLM_HELPER_PRELOAD=0`. Measured on the 130 ms
rig (`learn/ahead.sh`: `/load`, 15 s, one question of 60 tokens, Mistral 7B split with Llama 3.2 1B guessing, files in the page cache): 5.09 and 5.64 s off,
4.49 and 5.22 on, the helper's own load. A plan of ONE computer, this one, goes the same way (`prompt_admission::run_whole_here`): a computer without a card
and with peers around never takes the fast path, and the first build loaded its model without the helper.
On one computer (Qwen2.5 Coder 7B on the card, its 0.5B guessing, 80 tokens, off/on/off/on): the first word after 0.64 / 0.36 / 0.63 / 0.36 s, the whole
reply 1.56 / 1.27 / 1.56 / 1.28 s.

**The question is asked beside the pass, and only a send waits for it (2026-12-20, FUTURE_WORK #649).** The pass
used to start after every answer: one round trip on every prompt pass of a split (138-140 ms to Australia from here,
~241 ms mean over 1,190 field asks), though nothing of the pass reaches a peer before its first send.
`pipeline::prompt_admission::PeersRoomAnswer` asks in a task of its own; this node's admission is still awaited
first (its own segments run next), and every send of a prompt pass to a peer awaits the answer — `send_piece` and
`forward_through_segments_inner`'s remote branch, which a chained run takes too. A refusal ends the pass with
nothing sent and `PiecesFailed::may_read_whole` false: a whole pass would meet the same refusal after this node's
segment ran again. Where this node's own segment refuses, the peers' verdicts are awaited before the error returns,
so the re-plan sees both as before. Measured (`split_rig.sh split`, network namespace, 200 ms round trip, 10 Mbit/s,
Llama-3.2-1B A → B → A, 1,880-token prompts, ONE release binary, ABBA, A/B `SWARMLLM_ROOM_ASK_BESIDE=0`;
`~/swarmllm-gate/n1220/room/ab1`): the first send waited 0 ms in 10 of 10 passes beside the question, against
138-235 ms before the pass in the control arms (question 202-235 ms). End to end the 8 prompts an arm took 15.63 s
against 15.42 s, inside the rig's ±0.6 s spread: the gain is the wait the logs show, too small for this rig's
clock. Prior art: HTTP's `Expect: 100-continue` (RFC 9110 § 10.1.1) — the body is made during the wait; TLS 1.3
0-RTT. Test `a_pass_sends_to_no_peer_before_the_room_answer_and_ends_on_a_refusal` (red with the gate removed: a
piece reached the peer at 0 ns, the answer at 250 ms).

**A short prompt goes ahead of the answer (2026-12-29, FUTURE_WORK #812).** Where this node's own segment is a few layers it
is done before the round trip, and the first word waited for the rest of it. `PeersRoomAnswer::goes_ahead`: a prompt of at most
256 tokens is sent at once where every asked peer ran these very layers for this node minutes ago
(`SharedState::layers_were_loaded`); a longer prompt, or a peer that may have to load, is waited for as before. The question
is still asked. **A forward sent ahead and refused ends as the ANSWER says**: `failover_segment` and the pieces path await it
first. Without that the peer refused twice, and the second refusal barred it from the re-plan
(`a_refused_part_is_held_to_what_fits` counts one a request) where it should be held to the layers it has room for: test
`a_prompt_sent_ahead_and_refused_ends_as_the_room_answer_says`. Measured over the real link (Thailand to Australia, ~150 ms,
v0.3.367 there; Gemma 4 26B with 4 of its 30 layers here, 29-37 tokens, 24 words, one binary, on/off/off/on, A/B
`SWARMLLM_SHORT_PROMPT_AHEAD=0`, `~/swarmllm-gate/n1229/s812/ab.sh`): off, every first send waited, 8-160 ms, mean 67; on,
none did. First word by question 1.10 s mean off, 0.99 on, sooner in 13 of 16. Half the replies of BOTH arms took 1.2-1.9 s:
the trial replies of the guessers here (#814). Since 2026-12-30 the first ≤ 256 positions of a LONGER prompt go ahead too, to
the same peers (#819), where the plan has only one: a pass in pieces sends one while the question is out, the rest after the answer
(`goes_ahead_of_the_answer`, `one_peer`). Prior art: TLS 1.3 early data (RFC 8446 § 4.2.10: rejected early data is no error
of the connection, the handshake's verdict decides); curl sends no `Expect: 100-continue` for a small body.

`SwarmMessage::PromptAdmissionAsk` / `PromptAdmissionAnswer`, gated at the SENDER on `features::PROMPT_ADMISSION` (bit 25). The coordinator's wait is keyed `(ask_id, NodeId)` — a fresh id per QUESTION (`pending_prompt_admissions`) — and dispatch resolves only the AUTHENTICATED sender's key (`resolve_connected_peer_id_bytes`). The asked node drops a malformed ask (`ask_is_well_formed`), answers a metered hold with `Refused`, rations weighing (`AskBudget`: 12/min per peer, 60/min in all) and weighs under a FRESH correlation id (`weigh_peer_prompt`): anything keyed or held by a request id is a peer's lever on a live request; the question may NAME it only to leave its own caches out (`IpcAdmitPrompt::weighs_for`, #448). A refusal is ONE class (`ServiceUnavailable`), told the caller in OUR words (`PeerRefusal::in_our_words`, #483 (b) E) — the peer's own (`peer_words`) only to the log; a missing answer is "go ahead". `Refused::counted` (`#[serde(default)]`) says what `layers_that_fit` counts; a NEW `LayersCounted` variant needs a feature bit. Worker side: `arch-worker-memory.md`.

## A cache is charged to the memory it lives in (2026-10-13, FUTURE_WORK #262)

**What was wrong.** A card/processor split (`process_pool::split_for_card`, `hybrid::LayerPlacement`)
keeps its card-held layers' caches on the card and its processor-held layers' caches in host memory.
The loader set ONE budget — the card's — and priced a position at the card-held layers only
(`kv_bytes_per_token` over `layers_on_device`, #104), but every check weighed it against
`KvCacheStore::occupancy().allocated_bytes`, which `KvCacheEntry::occupancy` summed over every
layer wherever it lived. So the card's budget was charged the host-side caches too: on #138 (1e)'s
rig the 30B-A3B Q2_K 26/22 on an 8 GB card (card budget 303 MB, 52 KB a position on the card, 88 KB
on the processor) was refused a 2,585-token prompt at position 2,176 in every arm — `in_use_mb=280
live_entries=1 budget_mb=303` — and the message said "other conversations on this node are using
176 MB … a shorter conversation will not help": the 176 MB was its own host-side cache. The other
half: the host side was charged NOWHERE. Admission charges a split only its card share
(`card_share_of_split_mb`), `record_cpu_kv_budget` runs only for a processor placement, so the
miscount was the only bound a split's host-side cache had.

**The rule.** `kv_cache::KvHome` (`Card`, `Host`) names a memory; `KvOccupancy::host_bytes` splits the
store's figure by the device each cache tensor is on, and **`allocated_in(home)` is the only figure a
budget is weighed against** — `allocated_bytes` stays as the every-device report. `SplitModel::kv_homes`
lists every memory a model charges (its device's, plus `Host` for a split); `kv_budget(home)` /
`kv_budget_now(home, live, cached)` answer per memory (the host side reconciled with the machine via
`device_free_and_total_bytes(&Device::Cpu)`, as a processor worker's is — gotcha #462). Consumers
ask each: the executor's growth claim (`claim_room(home, …)`, a REQUIRED argument), prompt
admission (`admit_prompt_over` → `admit_prompt_in` per home; the promises — `admitted_claims` now
one figure per home, drawn down by what the request wrote IN that home — are recorded only once
every home has room), `room_beside_live` (the model's own home) and the host snapshot sizing
(every home's per-position cost: a snapshot copies every layer). The split's host budget
(`host_kv_budget_bytes`) is the daemon's `--kv-budget-bytes` when it handed one, else the machine's
available memory at load less `device_free_margin_bytes` — the bound the reconciliation applies at
every claim anyway. Prior art: vLLM keeps a block pool per device (GPU blocks vs CPU swap blocks);
Ollama weighs a split's processor share (`TotalSize − VRAMSize`) against the machine's free memory,
not the card's (`llm/server.go`).

**Measured** (`~/swarmllm-262/kv.sh`, `swarmllm test-split --prompt-chunk 128`, the released
v0.3.236 as control, Windows up 14.5 h, 0 driver events): the 30B 26/22 on the 2,585-token prompt —
release refused at position 2,176 (above), this fix read the whole prompt and replied, logging the
host side (22 layers, 88 KB a position, 12,327 MB); the 14B Q4_K_M 20/28 on 6,901 tokens — both
replied, the same 16 tokens (this card state left the card budget room for 28,171 positions, so it
shows no regression rather than the bug). Tests: `a_claim_is_weighed_against_the_caches_in_its_own_memory`,
`an_admission_promise_is_kept_and_drawn_down_per_memory` — both red with `allocated_bytes` back in
`claim_room` and the draw-down.

**Residuals.** A refusal's `layers_that_fit` (#263) scales the whole range by the refusing home's
fraction, so a split refused on one side is re-planned to fewer layers than would fit — conservative.
The split's processor-held weights were charged to no RAM budget either — #264, closed the same
day (§ "A split's processor share is charged to the machine"): since then the daemon hands the
split `--kv-budget-bytes` and the machine's figure is only the fallback.

### …and so is a saved prompt, layer by layer (2026-11-15, gotcha #1105)

**What was wrong.** #262 split the LIVE caches by memory and left the prefix cache's snapshots whole:
`PrefixCache::bytes_in(SnapshotHome::BesideLive)` summed every layer of every snapshot kept beside the
live cache, and every budget read that one figure — prompt admission (`admit_prompt_in`), the
head-room guard (`KvOccupancy::external_bytes` in `claim_room` and the executor's `kv_budget_now`),
the evictor, `room_beside_live` and `whole_model_context_fits` — for the card AND the machine. A
split's snapshot keeps its processor layers' copies in machine memory (f32, twice a card layer's
f16 bytes), so the card was charged them and an eviction counted them as card room. Measured on the
released v0.3.289 (`~/swarmllm-gate/ab-1115/ladder.sh`, Qwen2.5-14B 28/20 on the 8 GB card,
`SWARMLLM_PREFIX_CACHE_HOME=card` — the default off WSL2): a 5,756-token prompt's admission read
`cached_mb=991 budget_mb=912 needed_mb=750`, evicted every saved prompt (`freed_mb=991`), and the
growth guard refused the prompt 8 ms later against 647 MB — the pool's use fell 6,219 → 5,811 MB,
408 MB; the other 583 were the processor layers'. Reconciled against the card, the budget is
invariant under an eviction only when the bytes counted as cached are the card's (§
`budget_reconciled_with_device`). A field report (12 GB card, 14B at 47/48) showed the same shape
at a 4% processor share: `needed_mb=382 freed_mb=395`, about 379 back on the card.

**The rule.** A snapshot's bytes are charged per memory at the source: **`KvSnapshot::bytes_on(KvHome)`**
counts each layer pair where its tensor is (`KvHome::of(tensor.device())`), nothing for a snapshot
moved to host RAM (#257, its own bound). `PrefixCache::bytes_on` is the only figure a KV budget reads;
`release(needed, KvHome)` evicts snapshots holding bytes in that memory until THAT memory's bytes
reach `needed` and returns those; `KvCacheStore::set_external_reserved(home, bytes)` keeps one figure
per memory (`KvOccupancy::external_in`, `external_bytes` the every-device report), set only through
`model_worker::reserve_beside_live`; the evictor (`ExternalEvictor`) and `let_saved_prompts_go` are
asked per memory; a snapshot's room is planned in the model's own memory (`SnapshotRoom::memory`)
and counts what a save lets go there (`LetGo::beside_card` / `beside_host`). Prior art: as for the
live caches — vLLM's per-device block pools (a freed CPU block is never a free GPU block).

**Tests.** `each_memory_is_charged_only_the_saved_prompts_it_holds` (the guard and the evictor per
memory), `the_processors_snapshot_stays_charged_beside_its_live_cache` (a processor's snapshot is the
machine's, never a card's). A CPU test cannot hold a card tensor, so the split's card share is
verified on a CUDA build by the ladder above.

**Card check (2026-11-15 04:25Z, a CUDA build of `1ec0f8df`, the same ladder → `ladder_fix/`).** The admission
read the card's share only (`cached_mb=351` and `409`, where v0.3.289 read 587-991), evicted for 2 of the 7 prompts
instead of 5 (at 4,317 and 5,754 tokens; from 1,850 before), and the 4.3k prompt fit after its eviction and was
answered (first word 6.6 s against 15.5 s; one run each). The 5.7k prompt still evicted and was refused 13 ms
later. Its claim was about 671 MB; the admission read 913 counting 409 MB of saved prompt, and the eviction did give
the pool 410 MB back (`pool_used` 6,221 → 5,811). The pool then handed 384 MB to the driver to keep its margin
(`hold_driver_margin`), but WSL2's driver showed only 132 MB of it free (`driver_free_after_mb=132`), still 388
MB 230 ms later. So the reading after the eviction was 646, and the re-plan's up-front ask refused 33 MB short with
nothing evicted. What happened to the other ~250 MB is not established. The rig forces saved prompts onto the
card, which under WSL2 they never are by default (#257), and no native driver was checked. (Corrected 2026-11-15:
this note blamed the rest on a split sized for a typical conversation. That split was admitted short of the room,
and such a split is sized for the model's FULL context (`card_kv_bytes_of_split`). Only a whole admission that its
load fits to 4,096 positions keeps less, and that is what #454's reload answers — see "A long prompt asks for the
room back" below.)

### A long prompt asks for the room back (2026-11-15, FUTURE_WORK #454)

**Found by** a field report: a 12 GB card held Qwen2.5-14B at 47/48 layers. Admission had taken it whole, and its
load's own reading split it to keep a 4,096-position conversation (#322). Prompts past that room were refused
however long they waited (7,064 tokens took 338 s, and 9.5k was refused). llama.cpp's `--fit` makes the same first
choice: the context comes down to 4,096 before layers leave the card (`common/fit.cpp`). Ollama's answer to a
longer request is to reload the runner with the context it asks for, its card layers fitted to it
(`server/sched.go` `needsReload`, `llm/memory.go` `EstimateGPULayers`).

**The rule.** Only the two generate admissions send `WorkerMsg::PromptRoomWanted` (the prompt plus its reply's
reserve). Each sends it just before the request's `Error`, and only where a placement could hold the prompt
(`PromptRefusal::a_placement_may_hold_it`): one too long for the room, or a card with less free than at load, never
for room that other conversations hold or a machine is short of. It is sent only where the daemon set `SWARMLLM_DAEMON_READS_PROMPT_ROOM`
(gotcha #765). The pool routes it to that request's generate. `ModelProcessPool::make_room_for_a_longer_prompt`
retires the worker only where three things hold:
- its placement was fitted by its load (`WorkerHandle::room_sized_for`, set only where `fit_whole_placement_to_the_load` runs),
  or it was PLANNED as a split by layers, once (below);
- a load fitted to `long_prompt_room(positions)` keeps MORE positions than that one was fitted to (no loop);
- no other request uses it (`WorkerHandle::in_use_beside`).

It does this under the spawn lock. It always remembers the room (`LongPrompts`, 30 min from the last, the longest
kept). `generate` then asks once more before any token, and the new load is fitted to the prompt
(`whole_placement_kv` → `KvCharge::LongPrompt`, never below a typical conversation, never past the context).

Admission is NOT asked with the longer charge. A model admitted whole is still admitted, and where the machine
cannot take the moved layers it loads whole as before. So remembering a long prompt can never stop a model loading.
A/B `SWARMLLM_LONG_PROMPT_RELOAD=0`.

**A split from the start asks for it too (2027-01-01).** A 27B on an 8 GB card was planned as a split that leaves the card 497 MB for conversations
by the load's reading, and 204 to 227 MB were there at a question: every one past about 3,500 tokens was refused at the DEFAULT setting, for as long as
the model stayed loaded. Two things were in the way. The pool reloaded only a placement its load had fitted; and the worker sent nothing, since a card
with less free than at load was taken for another program's doing (`Shortfall::TakenSinceLoad`), when what was gone was its own working memory and what
Windows keeps. The first fix alone changed nothing: the same refusals, and no reload in the log. Now a planned split is loaded again once, with its
conversation's room kept (`SplitCard::keeping_its_conversation`) and bounded by what the DRIVER gives (`as_the_driver_gives`); its next refusal is
judged like any other placement fitted to a long prompt, so it cannot loop. Seen on the card the same day, 59 of 64 layers: 10,652 tokens needed 587 MB, 460 were there
and 631 had been at load: refused, loaded again with 57 layers, answered; 17,712 tokens: 53 layers. A second question as long was answered without another load. Tests `a_split_that_refused_a_prompt_keeps_the_room_it_plans`,
`a_card_short_since_the_load_asks_for_a_placement_with_more_room`.

**Tests.** `a_whole_placement_fitted_to_a_long_prompt_keeps_room_for_it`: the reading that keeps the 14B whole
for 4,096 splits it for 8,192.
`a_refused_long_prompt_retires_the_worker_only_where_a_reload_gives_room` covers four cases:
- retired, with the room noted;
- not again for the same prompt;
- not for a placement its load did not fit;
- kept while another request is in flight, with its next load fitted.

**The load fitted to the prompt keeps the forward's buffers beneath the load's line too**
(`hybrid::split_room_bytes` with `SplitCard::for_one_long_prompt`; `whole_placement_short_by_bytes` adds
`FORWARD_BUFFER_RESERVE_BYTES`). Elsewhere the line's 15% covers them, because a cache sized to the context is
rarely filled. A reload is sized to the very prompt it was refused, so it has nothing left over. The first card
check found this (2026-11-15 08:01Z, this node's RTX 3070 Laptop, Llama-3.1-8B, context 16,384, a 15,283-token
prompt):
- The reload fired. The prompt was refused at 32 card layers, 177 MB short, and the model was loaded again with 31.
- The new load's cache budget was 2,017 MB.
- During the prompt's first forward the card had room for 1,760 MB of cache, against the 1,860 MB needed, so
  the prompt was refused again.
- The forward held 239 MB more in the pool, and first use took ~130 MB outside it.

llama.cpp's fitting counts the compute buffers it measures and keeps 1 GiB free on top (`common/fit.cpp`,
`fit_params_target`). Tests: `a_split_sized_to_one_long_prompt_keeps_its_forward_beneath_the_line`. In the
long-prompt test above, the fitted placement keeps fewer card layers than a split filled to the line. Both fail
with the reserve off.

**Card check, run 2 (08:19Z, with the reserve): PASS.** Both long prompts (15,285 and 15,248 tokens) were refused
at 32 card layers, loaded again with 29 and answered; with `SWARMLLM_LONG_PROMPT_RELOAD=0` both were refused. The
answers were slow (first word 135 s and 101 s): FUTURE_WORK #456 and #457.

From the rules file (moved 2026-11-29):

**`KvHome`** names the memory, **`KvOccupancy::allocated_in(home)`** is the only figure a budget is weighed against (`allocated_bytes` counts every device — report it, never compare it), **`SplitModel::kv_homes`** lists every memory a model charges; the growth claim (`claim_room(home, …)`) and admission (`admit_prompt_in`) ask each. A split's processor side has its own budget (`host_kv_budget_bytes`: `--kv-budget-bytes`, else available memory less the margin). **A saved prompt is charged the same way** (gotcha #1105): **`PrefixCache::bytes_on(home)`** is the only snapshot figure a budget reads, `release(needed, home)` counts only what THAT memory gets back, one external figure per memory (`KvOccupancy::external_in`, set only by `model_worker::reserve_beside_live`) — never `bytes_in(SnapshotHome::BesideLive)`.


## A split's processor share is charged to the machine (2026-10-13, FUTURE_WORK #264)

Found closing #262. A card/processor split (`get_or_spawn_once`'s `hybrid_layers`) was charged
its card share (`card_share_of_split_mb`, 2026-10-08) and nothing else: `charges_ram` is false for a
placement that reaches the card, so the processor-held layers' weights (~5 GB for Qwen2.5-14B
20/28), their conversation cache and the worker process sat outside `resources.max_ram_mb`;
`ram_committed_mb` left them out, so a processor worker started beside the split was admitted into
memory the split already held; and the split never got `--kv-budget-bytes`, so its processor-side
cache was bounded only by the machine (#262's fallback). Ollama weighs exactly this share —
`TotalSize − VRAMSize` — against the machine's free memory before it loads (`llm/server.go`).

**The rule.** `process_pool::ram_charged_share(charge_ram, segment, card_split)` is the one answer
to "what does this spawn charge to the machine": the whole segment for a processor placement, the
run after the card's layers for a whole-layer split (`RamShare::Layers`), the experts a split keeps
in RAM (`RamShare::Experts`, #138 (3) stage B — below), nothing for a model wholly on the card.
A run of layers goes through the SAME block a processor placement does — `estimate_cpu_footprint_mb`,
`admit_to_cpu_as` (reclaiming idle models first), the itemised refusal
(`LocalMemoryUnavailable`, so the router re-plans), and `record_cpu_kv_budget`, whose grant the
worker's loader prefers for the split's host side (#262). `SpawnCharge::decided` carries both
charges onto the worker (`charged_mb` against the card, `host_share_mb` against RAM) and
`after_worker_gone_charge` releases both. Tests:
`a_split_charges_the_machine_for_the_layers_it_keeps_on_the_processor`,
`a_departing_split_gives_back_both_of_its_charges` — both red with the split arm / the second
release removed.

**Experts kept in RAM (2026-10-14, #138 (3) stage B).** A `CardSplit::ExpertsInRam` puts every
layer on the card and the routed experts of its first K in host memory. The machine is charged
those experts alone — `experts_in_ram_mb`, the loader's own count (`split::routed_expert_bytes`)
— through the same `admit_to_cpu_as` and refusal; no `record_cpu_kv_budget`, because every layer's
cache is on the card. The card is charged the whole segment by the admission estimator LESS
those experts (`card_share_of_split_mb`), capped at the room the split was sized against.
Test: `a_split_keeping_experts_in_ram_charges_each_device_for_its_share`.

**A later range** loaded into a split worker is placed and charged the same way, share by share
(2026-10-16, #265) — § "A worker that cannot grow gets the spawn's ladder" → "The split rung".

**Tensors the loader keeps in the machine's memory whatever the device (2026-10-17, #296).**
Gemma 4 E2B/E4B carry a per-layer token table (`per_layer_token_embd`, 1,837 MiB of the E2B's
3,287 at Q4_K_M, 2,205 MiB of the E4B's 5,139) that the loader keeps in host memory on every device
(`split::host_resident`), as llama.cpp keeps its whole input layer on the processor
(`pimpl->dev_input = { cpu_dev, … }`, `src/llama-model.cpp`); a token gathers one row of it. The
pool summed every tensor in the header as weights, so a card spawn of the E2B was priced the
table too — on a 4 GB card, the size these models are for, that sent it to the processor or into a
split it did not need — and the machine holding the table was charged nothing for it. Ollama
weighs exactly this share (`TotalSize − VRAMSize`) against the machine's memory (§ #264 above).

The rule: `VramFootprintInputs::host_resident_bytes` names those bytes apart (the first
segment's; `segment_geometry` spreads the rest over the layers as before). A card's estimate —
`estimate_worker_vram_mb`, the card/processor split's sizing (`split_for_card`,
`experts_in_ram_for_card`) — holds `card_weight_bytes`; the processor's holds everything. The
planning curve scales the bytes with the layers, as it scales the weights they are part of
(`cost_curve_of`), so the card's curve prices what a card holds and the processor's all of it.
**`ModelProcessPool::machine_charge`** is the ONE figure a spawn charges the machine: the share
`ram_charged_share` names, priced, plus — for any placement reaching the card — the
host-resident tensors (`MachineCharge::beside_card_mb`), carried onto the worker as its
`host_share_mb` and released with it. The spawn's RAM admission, `fresh_run_layers_for_planning`
and the card's bound in `max_local_hostable_layers` (a spawn there is refused the table where the
machine has no room for it — `Some(0)`, asked while the plan can still change; the model's own
processor worker is room there, since the promotion retires it before the card's spawn is
admitted, `unload_model` in `get_or_spawn`) all ask it. A
coordinator prices a PEER the same way (`scheduler::weight_bytes_per_layer`: the file over its
layers, less the header's `GgufTensorMeta::host_resident_bytes` where the peer's layers run on
its card) in the bound, the published room, the commitment it books and `allocate_offline`; a
load's price keeps the file's figure (loading reads every byte), and the peer's ceiling is the
machine's cap plus its card — a model held across both — so it keeps the processor's curve.
Decode's per-layer read (`GgufTensorMeta::active_bytes_per_layer`, the speed prior and the
drafter's size) no longer counts the table, a row per token like an untied embedding: it had
priced the E2B's layers at over twice their work.

Measured through the pool on the real headers (bartowski Q4_K_M, a scratch test reading
`segment_geometry` off each file, at the 4,096-position admission context):

| | E2B | E4B |
|---|---|---|
| host-resident (the table) | 1,837 MiB of 3,287 | 2,205 MiB of 5,139 |
| card estimate, whole | **1,859 MB** (was 3,696) | **3,483 MB** (was 5,688) |
| charged to the machine beside it | 1,838 MB | 2,205 MB |
| processor estimate, whole | 3,632 MB (unchanged) | 5,624 MB (unchanged) |
| card curve (fixed, per layer) | (319, 44) (was (336, 96)) | (333, 75) (was (312, 128)) |

So the E2B now runs whole on a 4 GB card and the E4B on a 6 GB one, where both went to the
processor. Not taken from the plan: cutting a card/processor split at or before the first shared
source — it moves up to 21 more layers to the processor to save a history copy, a trade to
measure first (FUTURE_WORK #295).

Tests: `an_e2b_on_a_small_card_keeps_its_per_layer_table_in_the_machine` (the E2B's shape fits a
3,000 MB card budget whole, the control charged the table does not; the machine charge beside the
card, beside a split's processor run and in a processor placement's own estimate; the card bound
`Some(0)` when the machine cannot take the table; a fresh split planned only where the machine
takes its run and the table), `a_models_own_processor_worker_is_room_for_its_table_beside_the_card`
(found in review: weighed as still spent, an E2B on the processor with the machine near its cap
was offered no card room, and the plan sent abroad a model this node runs; another model's worker
in use is not room), `a_card_is_not_charged_the_weights_the_machine_keeps`,
`a_cards_room_is_charged_only_the_weights_the_card_holds` (a 3,000 MiB card peer holds all 35
layers, a processor peer with the same room and the control card do not; the booking is the
card's share), `the_per_layer_token_table_is_a_row_per_token_held_off_the_card`.

**The tables a segment's ends load, where the loader loads them (2026-10-25, #342).** The loader
puts the token table on a first segment's MAIN device and the output head (weight-tied: the token
table again) on a last one's — in a card/processor split, the card, whichever layers go there
(`split::loader`: `token_embd.weight`, `output.weight` onto `device`). The pool spread every
weight evenly over the layers (`segment_shape`), so on Llama 3.3 70B Q4_K_M (80 layers; token
table 564 MiB Q4_K, output head 822 MiB Q6_K, layers 460-519 MiB) the first 17 layers were charged
~7 MiB of the table. This laptop's card (budget 6,510 MB) was given 11 of them: 5,649 MiB of
layers + 564 of table = the worker's "6212 MB of weights", against `VRAM_HEADROOM_PCT` (85%) of
the 7,180 MB free — no room for the 352 MB cache, `gpu-kv-budget-exhausted`, the model pinned to
the processor. llama.cpp keeps the input layer on the processor outright ("there is very little
benefit to offloading the input layer", `src/llama-model.cpp`) and counts the output layer as
layer `n_layer`, offloaded with the last layers; we keep both on the card and charge them there.

The rule: `split::segment_tensor` is the ONE classification of a tensor to the segment that loads
it — the loader's KV budget (`segment_weight_bytes`) and the pool (`process_pool::segment_weights`)
both match on it. `segment_geometry` counts a segment's own layers, its ends' tables and the
shared tensors off the header (`VramFootprintInputs::head_bytes` = the tables; proportional only
for a table naming no layer). `split_for_card` pays `head_bytes` to the card before placing a
layer; a split whose processor run ends the model leaves the run's output head to the card's
share (`tables_beyond_card_run_mb`, the segment's tables less the card run's, added in
`card_share_of_split_mb`; `head_of_processor_run_mb`, taken off the processor run in
`machine_charge`) — the difference, not the processor run's head, because a weight-tied model
held from layer 0 to its end loads ONE token table for both ends (`load_split_model` shares it),
and adding the run's head charged the card that table twice (281 MiB in the 70B-shaped fixture;
found by the v0.3.253 pre-release review, test `a_split_charges_its_output_head_to_the_card`);
`fresh_run_layers_for_planning` weighs a width at BOTH ends of the model,
since the last carries the larger table and it pushes layers off the card. On this laptop's
segment the split now places 10 layers (5,754 MiB with the table, 349 MiB of cache room against
the 320 the conversation needs) — confirmed live on 2026-10-25 08:38:51Z: "placing its first 10 of
17 layers", the loader's cache budget "comfortably covers" 8,192 tokens (9,411 affordable).

**Each layer placed on the card is charged its own weights (2026-10-25, #343).** `plan_gpu_layers`
divided the room by the segment's AVERAGE layer while the card takes the FIRST layers. Q4_K_M
gives a model's first and last eighth, and every third layer between, more bits (llama.cpp's
`use_more_bits`): the 70B's first ten weigh 519 MiB each against 502 averaged over 17 — 170 MiB
the plan did not see, on a card whose cache had 29 MiB to spare. `segment_geometry` now reads
each layer's own tensors (`LayerBytes::weights`, by `split::segment_tensor`; spread evenly only
where no tensor names a layer) and `plan_gpu_layers` walks them in order, each with its share of
the cache, after the ends' tables and the shared tensors are paid. llama.cpp's own fitting
(`common/fit.cpp`, `llama_params_fit_impl`) weighs each candidate count by the tensors it would
place, never by an average. On this laptop's segment both rules give 10 (10.09 layers of room
exactly, 10.4 averaged): the fix moves the line where a segment sits near it.

**A split's room is the share its LOAD takes, not the budget less a reserve (2026-10-28, field
report on v0.3.258, FUTURE_WORK #364).** `plan_gpu_layers` filled the pool's room less
`FORWARD_BUFFER_RESERVE_BYTES` (384 MB) with layers and their caches at the full context, while the
loader lets weights and caches take `VRAM_HEADROOM_PCT` (85%) of the free memory it reads and,
past that, gives the cache nothing and refuses the card (`kv_headroom_bytes` → 0 →
`NO_KV_CACHE_ROOM_MARKER` → the whole model pinned to the processor). Two rules for one line, and
the gap grows with the card: 15% of free memory against the pool's reserve (5-10% of the card,
512-2048 MB) plus 384 MB — ~230 MB on this laptop's 8 GB card (the 10-25 case above had 29 MiB to
spare), ~730 MB on 12 GB, ~1.9 GB on 24 GB. A tester's RTX 3060 (11,902 MB, 11,384 free, room
10,890) was given 17 of the 70B's 80 layers: 9,912 MiB of weights with the token table and head
(the file's sizes: 17 layers + 822 + 564 = 9,912.6 MiB) and 544 MiB of cache, inside 10,890 less
384; the load allowed 9,676 and refused, and the processor alone could not take the 43 GB model
(70% of 53.8 GB available). It showed on v0.3.258 and not .256 because .257 gave a split the card
memory idle models held (#355): on .256 an idle Qwen 3.5 0.8B and Llama 3.2 1B (2,835 MB) stayed,
the split was 11 layers and 7,036 MB, and 85% of the 8,549 MB left free covered it with 230 MB of
cache — a shortfall that shrinks with the free memory (the arithmetic on the report's figures; no
run on that machine). Now **`hybrid::split_room_bytes`** is the room both of the pool's placements
fill (`split_for_card` → `plan_gpu_layers`, which takes a ROOM, and `experts_in_ram_for_card`): the
smaller of the budget less the reserve and `kv_budget::weights_and_caches_room` — the loader's own
statement of its line, which `kv_headroom_bytes` reads too. The share is taken of the pool's room,
which stands in for the free memory the load reads and is never more than it: the room is free
memory less the pool's reserve (≥ 512 MB), which covers the new worker's CUDA context (~320 MB,
`CUDA_PROCESS_OVERHEAD_BYTES`), and the cache at the full context is charged on top, so even a
context larger than the reserve leaves a shorter conversation, never none. The same card now
takes 14 layers (8,474 MiB with the tables, 448 MiB of cache, inside 85% of 10,890). llama.cpp
keeps a fixed 1 GiB of free memory per device for the same reason (`common/fit.cpp`,
`--fit-target`). Test `a_card_split_leaves_the_card_what_its_load_keeps_back` (the file's own
layer sizes; red with the old room: 17 layers, the load's budget 0 of the 544 MiB needed).
**And what the worker takes once it is placed (2026-12-30, #831).** The load's line left Qwen2.5-14B Q4_K_M 28 of 48 layers on an 8 GB
card and 925 MB for conversations. By its first long question the worker held its context, its captured steps, the pool's pieces
(`hybrid::WORKER_TAKES_BESIDE_ITS_MODEL_BYTES`, 640 MB) and the 256 MB copy ring, the question's budget keeps the card's margin besides
(`device_free_margin_bytes`), and 751 MB were left of the 896 planned for 8,192 tokens: 7,500 were refused for 88 MB.
`hybrid::short_of_the_planned_conversation` counts it, on the terms of the flows' room (`card_layers_beside_both_rooms`: never a run's
first processor layer, a quarter as many more at most; the flows' room alone where both cost too much). Only where a load read the card:
the pool's room stands in for the reading, short by 494-670 MB. A 12 GB card's line leaves enough and gives up nothing.
⚠ A refit only ever ADDS card layers, so on a card with under ~5 GB free, where the worker's share is more than that stand-in is short by,
the first plan's layers stay (#833). A/B `SWARMLLM_SPLIT_LEAVES_WORKER_ROOM=0`; test
`a_split_leaves_its_worker_room_beside_the_planned_conversation`. Prior art: llama.cpp's fitting counts the compute buffers it measured
before it places a layer.
Read 14:58, a load that read 7,413-7,449 MB free: 27 layers before, 26 with it; budget at the load 968 -> 1,165 MB; 7,500 tokens were
taken by both (the refusal was at 28 layers, on a card with 7,537 MB free).
⚠ **Whole-card admission is not covered**: it weighs `estimate_gpu_footprint_mb` (weights, the
cache at `ADMISSION_KV_CONTEXT`, 320 MB) against the budget, so a model whose weights fall between
85% of free memory and the budget less that is admitted whole and refused at load — on a 24 GB card
a 32B Q4_K_M (19.85 GB) beside 1 GB of desktop use. → FUTURE_WORK #322. ⚠ **Do not close it by
applying the 85% to the pool's ROOM**: a whole placement sits too close to the line for that stand-in
— a GLM-4-9B load here held 82% of what the load read and 90.5% of the room, and served with a
5,239-token cache (2026-10-18); the room-based line would have split it. A split pays the
room's caution in layers (3-4 on this 8 GB card, #365); a whole placement pays it with the card. #322 has the
measurement and the rescoped fix: the load's own refusal sends the model to the split rung.

**A spawn's split is sized by the free memory its worker READS (2026-10-28, FUTURE_WORK #365).** The
room above is never more than the load's reading, and on this laptop it was 670 MB less: v0.3.259
planned a Qwen2.5-14B split on a 6,621 MB budget (8,192 less the desktop's 751, counted as other, less
the pool's 820 MB reserve), its worker's load read 7,291 MB free (the worker's own CUDA context takes
~150 MB of what the reserve stands for), and 85% of the room put 23-24 of 48 layers on the card where
the load takes 27 — the cache it then sized held ~14,800 tokens for an 8,192-token context; decode
0.92x against v0.3.258 (A/B/B/A of the two released builds, fresh boot, 07:05-07:19Z). No better guess
closes it: the field report's 12 GB card read only 494 MB more than its room, so "room + reserve − a
context" over-reads that card for any reserve above 814 MB. So the spawn ASKS. `spawn_worker` sends
`DaemonMsg::ReadCardFree` before the reader actor owns the connection; the worker opens its card
(`load_device` — the primary context its load then uses) and answers `WorkerMsg::CardFree` with the
loader's own reading (`card_free_bytes`: the driver's free memory plus the pool's reusable bytes);
`refit_split_to_the_load` gives back the spawn's card charge, sizes the split again
(`SplitCard::read_by_the_load`: the room less the 384 MB forward reserve, capped at 85% of the
reading) and takes it only when it leaves less in the machine than was charged — more on the card,
inside the budget the spawn was weighed against, so no admission can refuse it. It moves both
charges, sets the handle's split and sends `PlaceRange` for the segment before anything loads (a
`PendingSpawnCharge` covers that send). Ollama does the same in two steps (`LoadOperationFit`, the
runner reports, `LoadOperationAlloc`); llama.cpp's `--fit` reads the device itself. A worker that does
not answer in 20 s, or a reading no larger than the room, keeps the first plan, and a late answer is
dropped by the reader (`worker_msg_request_id` → `None`). The load-time fit the entry first proposed
was not built: it moves a charge AFTER admission, from the reader actor, outside the spawn lock that
decided it. **Measured inside ONE binary** (`SWARMLLM_SPLIT_READS_CARD=0` against unset, A/B/B/A,
live node stopped, Windows up 2.5 h, `~/swarmllm-gate/365/ab2.sh`): the 14B 24 → 27 layers (v0.3.258's),
cache 14,961 → 8,920 tokens, decode 5.88/5.85 → 6.38/6.25 tok/s (1.10x; AB 1.11, BA 1.09), prompt
1.04x; Qwen3-30B-A3B Q2_K 29 → 26 layers' experts in RAM (v0.3.258's; 6,046 → 5,421 MB), decode 1.00x
(AB 0.93, BA 1.07 — this model's single runs span 17-21 tok/s on one placement, so the run cannot
resolve it). The worker's reading and the load's were the same figure in every arm (7,284-7,293 MB).
⚠ A first A/B against the v0.3.258 RELEASE read 1.11x too, but proved nothing: a native local build
against a portable release, and the old binary installed v0.3.259 over itself mid-run (gotcha #982).
Not covered, nothing measured short: a growth onto the card (`growth_split`) and the scheduler's plan
still size on the room — there is no worker to ask. Tests `a_split_spawn_fills_the_card_its_worker_reads`,
`a_split_spawn_keeps_fewer_experts_in_ram_where_its_worker_reads_more`,
`a_split_spawn_reads_the_card_its_worker_will_load_on`, `a_split_fills_the_share_its_load_reads` — each
red with the reading ignored or never asked.

**A WHOLE card placement is weighed by the same reading, and split before its load where the load
would leave no conversation room (2026-11-04, FUTURE_WORK #322).** The room admits a model whole on
`estimate_gpu_footprint_mb` (weights, a 4,096-token cache and 320 MB) against the budget; the loader
then holds weights and caches to 85% of what IT reads. Where the weights fall between the two, the
model loads whole and its cache gets what the line leaves: a tester's 12 GB card (v0.3.270,
2026-11-03) admitted Qwen2.5-14B whole and kept ~251 MB, ~1,300 tokens, so every longer prompt was
refused — with no other computer, for good. The 10-28 note above showed why admission cannot carry
the line (the room is not the reading; GLM-4-9B loaded whole at 82% of its reading and 90.5% of its
room), so the decision moved to the one place the reading exists: the spawn. `get_or_spawn_once`
asks `whole_placement_reads_the_card` (no split, not the processor, not charged to the machine,
never a guest — it takes only memory standing free); `spawn_worker` then asks the same
`ReadCardFree` as a split's spawn; and **`fit_whole_placement_to_the_load`** weighs the whole
placement on it with `whole_placement_short_by_bytes` — every layer charged as `split_for_card`
charges it (the ends' tables up front, each layer by its own weights) plus the cache at the
spawn's positions (`KvCharge::positions`: 4,096 for a typical tenant), against
`weights_and_caches_room(read)`. Short, it gives back the whole charge, sizes a split on the reading
through the ONE sizing every split uses (`split_in_room`, `SplitCard::read_by_the_load`) **with the
context brought down to those positions** — llama.cpp's `common/fit.cpp` order: the context comes
down to `fit_params_min_ctx` (4,096) before any layer leaves a device, so the fewest layers move
(test: sized at the full 8,192, more leave the card) — admits the machine's added share
(`admit_to_cpu`, the requester's cap), charges both, sets the handle's split and sends
`PlaceRange` under a `PendingSpawnCharge`, before anything loads. Refused by the machine, or with no
layer fitting, the model loads whole as before, said at `warn`. The processor side's caches meet the
worker's host budget as a growth's range does (no `--kv-budget-bytes`: the grant goes on the
command line, before the reading exists; `host_kv_budget_bytes` then reads the machine, reconciled
at every claim). **Promotion would undo it**: the room admitted the model whole, so
`should_return_to_gpu` alone would retire the split at its first idle request and reload it whole
into the same reading. `SplitByTheLoad` records the shortfall and the budget when it split; the
promotion waits until the budget (the card less OTHER programs, `vram::compute_vram_budget`, which
never counts our own charges — so the worker's own share is not added back) has risen by the
shortfall. **Not reproducible on this laptop**: by #365's figures (room 6,621 MB, reading 7,291 MB)
a model is admitted whole and left short only if its weights and 4,096-token cache fall between
6,197 and 6,301 MB; the 12 GB card's window (room 10,890, reading 11,384) is ~900 MB wide. Tests
`a_whole_placement_its_load_leaves_no_room_for_a_conversation_is_split_first` (a 14B fixture on a
10,500 MB room reading 10,400 MB), `a_whole_placement_stays_whole_where_its_load_reads_enough_or_the_machine_refuses`,
`only_a_whole_card_placement_is_weighed_by_its_loads_reading`,
`a_split_the_load_made_waits_for_the_card_to_gain_its_shortfall`. Not covered: a range GROWN whole
onto a live card worker (`grow_worker`) is still weighed on the room — the worker's reader owns its
connection by then (FUTURE_WORK #322's residual). A/B `SWARMLLM_WHOLE_READS_CARD=0`.

**A run wholly on the card keeps 1 GiB free, not 15% of the card (2026-12-22, FUTURE_WORK #681).** The line held every
load to 85% of the free memory it read. What is kept absorbs a forward's buffers, and those follow the prompt chunk and
the model, not the card: a 2,023-token prompt of a 27B took ~330 MB on an 8 GB card that keeps 1.1 GB, while a 12 GB
card kept 1.8 GB and a 24 GB one 3.5. Qwen3.8-27B's last 43 layers and its output head weigh 10,447 MB (the file's
header); Australia's RTX 3060 read 12,040 MB free, so the line was 10,234 and two layers went to its processor. The
whole check waited for them: 41 or 42 layers all on that card took a flat 37-42 ms a check at 3 to 9 rows (12-20, 12-21,
58 replies), the 43 with two on the processor 60-125 ms at the same widths (12-22), of a ~300 ms round.
**`kv_budget::CardHolds`** (REQUIRED by `weights_and_caches_room` and `kv_headroom_bytes`) says which line is asked for.
`EveryLayer` keeps the smaller of the 15% and 1 GiB, and never less than what the running card must keep free
(`device_free_margin_bytes`, 5%) with a forward's reserve (384 MB): 1,024 MB on 12 GB, ~1.5 GB on 24 GB, unchanged under
~6.8 GB free. `APart` keeps the 15%: there a prompt also copies each processor-held weight through what is free
(`Mlp::copied_block_tokens`), 410 MB of it on a 12 GB card at 1 GiB kept against 683 on an 8 GB one today, and that is
not measured. Pool and loader draw the same line: `whole_placement_short_by_bytes` weighs a whole placement on the one
its load will draw (`ModelProcessPool::a_whole_placement_holds`: a part's where the owner's `gpu_layers` names fewer
layers; `free_that_holds` is its inverse), and the loader picks it by what it is about to leave to the machine
(`processor_run` empty, no experts in RAM). Test `a_whole_placement_is_weighed_on_the_line_its_load_draws`. Prior art: llama.cpp's fitting leaves 1 GiB a card whatever its size
(`common/fit.cpp`, `fit_params_target`); Ollama ~457 MiB plus overhead; TabbyAPI 96-512 MiB. On an 8 GB card the two
rules differ by ~70 MB, so 1 GiB kept is what the 8 GB cards have run with since v0.3.149. ⚠ The reading is the card's
total less what is used and does not take off the driver's own share (174 MB of 8 GB, ~377 of 12): at the line a 12 GB
card has ~650 MB really free, of which `budget_reconciled_with_device` keeps 595 out of the caches' reach. That is why a
conversation longer than the placement planned for is refused there and refitted (#454), never spilled. After the 27B's
weights Australia has ~1,220 MB really free, what GLM-4-9B whole leaves on an 8 GB card. A/B
`SWARMLLM_CARD_KEEPS=share`. Test `a_run_wholly_on_its_card_keeps_a_gibibyte_and_not_a_share`. Not yet seen on a 12 GB
card: the read after the release is Australia's `card_layers` (43 of 43) and its milliseconds a check.

**The planning curve keeps the tables spread (decided 2026-10-25, #343).** `cost_curve_of` gives
every layer 1/L of both tables (17 MiB on the 70B), so a first or last run held wholly on a card
is offered up to a layer more than its spawn places (the spawn splits it, priced a little slow),
while a middle run is charged 17 MiB a layer it does not load. Putting the larger table in the
curve's fixed term would charge every MIDDLE segment 822 MiB it never loads: about 1.6 layers off
every machine's ceiling, on the model that needs every layer of ceiling to run at all (the 70B
sat 2 layers short at face value). A ceiling is one number per model, so it cannot be right at
both; the end's over-offer is the cheaper error, met by the spawn's split and the re-plan.

Tests: `a_segment_is_charged_the_tables_its_ends_load` (a header-only 70B shape, tied and untied:
first, middle, last, whole), `a_split_pays_the_cards_tables_before_it_places_a_layer` (the
control, the tables spread, places six layers where five fit),
`a_split_charges_its_output_head_to_the_card`, `a_fresh_segment_is_weighed_at_both_ends_of_the_model`.
Each fails with its part of the fix removed.

## The owner's own load is weighed against the owner's memory cap (2026-10-14, FUTURE_WORK #266)

Found by #138 (3) stage B's first rig. #264 charged a split's processor share to the RAM budget,
and that budget is the SWARM's: `inference_ram_budget_mb` takes half of a GPU node's RAM ("support
work where a GPU runs the models") scaled by the contribution level, so a default (Minimal) 16 GB
node offers 31% — 4997 MB. Qwen3-30B-A3B Q2_K on an 8 GB card needs 5213 MB of experts in RAM or
5530 MB as 26 whole layers, and the owner's own request was refused under either placement with
~13 GB of the machine available. v0.3.236, which charged a split nothing, ran it.

**The precedent.** The contribution level is "how much of your computer SwarmLLM may use to answer
requests from the swarm" (Settings), and since 2026-09-26 it no longer caps the owner's prompt
reading (`owner_prefill_threads`, above). Ollama weighs a split's processor share against the
machine's free memory alone (`llm/server.go`); no other runner caps the owner's own model to a
fraction set for strangers (llama.cpp has no memory cap at all).

**The rule.** `ResourceConfig::owners_ram_budget_mb` is the owner's cap: an explicit
`resources.max_ram_mb` (binding everyone, as `max_cpu_threads` binds the owner's threads), else what
a node whose processor is the whole job offers at Maximum — 80% of RAM — at any contribution level
and with or without a card. `ram_budget_now` gives it beside the swarm's
(`RamBudget::with_owners_cap`), and **`ModelProcessPool::ram_budget_now(requester)`** — REQUIRED —
picks one through `RamBudget::judging`. Every reader names whose request it weighs: `get_or_spawn`
(from `forward_direct` / `generate_attempt`'s `Requester`), `charge_additional_segment` and
`grow_worker`, `free_ram_for_admission`, `record_cpu_kv_budget`, the refusal's figure and note
("… for this computer's own requests"), and the planner's bound on this node
(`max_hostable_layers_for_planning`, whose requester the scheduler reads with
`pipeline::requester_for_override` — a split a peer delegated here is the swarm's). A decode batch (which does
not say whose requests it carries) is weighed as the swarm's, the narrower cap. **A drafter is
weighed as the request it guesses for** (`process_pool::drafter_requester`, 2026-10-26, #351). It
was the swarm's for every request until then. On the live node (16 GB, contribution minimal) the
owner's Llama-3.3-70B held 9470 MB of system memory against a swarm cap of 4997 MB, so no drafter
could ever load beside it:
- Llama-3.2-3B was chosen while it was still loaded and idle.
- The target's own spawn unloaded it (`free_ram_for_admission`).
- Its reload was refused at `cap_mb=4997` (16:33:00Z 10-25).
- The 1B was never admitted, and every reply ran unguessed.

It stays a guest: free memory only, no reclaim, the live headroom binding. `EngineDrafter`
names the requester on every call (`IpcDraft::for_the_owner`). That flag had been `true` for
every drafter, so a reply led for a peer also read its prompt on the owner's threads. A/B
`SWARMLLM_DRAFTER_CAP=swarm`. The live anti-swap headroom (70% of what is free now) is the machine's
and binds both; the advertised `model_memory_ceiling_mb` stays the swarm's, an upper bound.

**Beside a card plan, a drafter bound for system memory is weighed AFTER the plan's own share of
it loads** (`guest_fit_beside` → `machine_mb_a_plan_adds`, `RamBudget::after_loading`;
#351's second contributor). The card branch asked "would it fit in system memory instead?" of the
machine as it stood, before the target's layers loaded. With the owner's cap set for both (the
first fix's effect), the 70B's first reply after a restart chose Llama 3.1 8B (5073 MB) beside
[0..27) — 10 layers on the card, 17 in system memory — with 13.7 GB free; once those layers
loaded the live headroom was 3430 MB, the spawn was refused, and the reply ran unguessed
(02:19:52Z 10-26). The next replies, with the 3B, decoded at 1.90-1.96 tok/s. `after_loading`
takes the load from what is AVAILABLE and recomputes the 70% from what is left, never the
headroom less the load. Only the spawn's one run counts: a later range grows the worker on the
card, the planner's own model (`fresh_run_layers_for_planning`). Test
`a_drafter_beside_a_card_plan_is_weighed_after_the_plans_share_of_system_memory` (the field
figures) fails with the plan's share read as zero.

**Verified on the live node** (`~/swarmllm-138e/verify4.sh`: the stage B rig's DEFAULT-config
shape, which had refused both placements at `cap_mb=4997`; ABBA, Windows up 19.2 h, 0 driver
events): every admission of the owner's request was now weighed at `cap_mb=12792` and noted "for
this computer's own requests". This time the live headroom refused it: 5.7-7.4 GB of the machine was
free (a browser held ~4 GB, 3 GB was in swap), and 70% of that is under 5213 MB. That is the
machine, and the guard working as intended. With ~13 GB free the same placements loaded and replied
under a 9000 MB cap, below the owner's 12792 (#138 (3) stage B's rig).

**What it does not change.** The swarm's work is held where it was. A model the owner loaded past the
swarm's cap leaves the swarm no room for ANOTHER model until it unloads; it serves the swarm's
requests for itself as any loaded model does.

Tests: `the_owners_own_load_is_weighed_against_the_owners_memory_cap` (the spawn's admission and
the planner's bound, owner vs swarm), `a_budget_judges_the_owner_against_the_owners_cap_and_the_machine_for_both`
(both red with `judging` ignoring the requester),
`the_owners_memory_budget_is_the_machines_whole_job_share_at_any_level`.

## A far end that skips rows holds only those it ran (2026-11-28, FUTURE_WORK #510)

**What it replaced.** The far end of a split whose guess tree FLOWS ran every row it was sent and drew one
token a row; the requester walked. Measured on the real link (TH→AU, the 14B, 2026-11-27), 86-90% of those rows
were already off the walk when the far served them, and on a card 24 rows cost 24-29% more than 8.

**What it does now.** Told the whole tree's tokens and the requester's walk row (`rows_may_skip`, only to a peer
advertising `features::FLOW_LIVE_ROWS`), the far walks its OWN draws from that row and runs only the rows the walk
may reach, padded to one captured shape (`draft_tree::LIVE_ROWS_WIDTH`, `cuda_graph::MAX_POSITIONS`). Its cache
holds only the rows it ran, in row order: `KvCacheEntry::live_rows` maps each row of the tree to its slot. Every
check of a forward's position against the cache — the stream's continuity check, `truncate_request_to` — reads
the requester's position through **`KvCacheStore::local_position`**; a new check that compared `fwd.index_pos` to
`request_positions` directly would refuse every skipping forward after the first skip, or, worse, pass a wrong one.

**The rule that keeps it correct: a draw goes back only for a row live AND sound.** A row is sound where every row
on its path was computed (`LiveRows::plan` keeps `sound` per row). A padding row, and a row whose path lost a
skipped row (the requester's walk row being one the far left), are computed over a cache missing what they read:
they answer `NOT_DRAWN`. So the far never sends a word it read wrongly, and a requester whose walk parted from the
far's meets `NOT_DRAWN` on its walk and rebases there (`dsd_flow::FlowRun::rebase_where_the_walks_parted`): the
rebase's forward runs the walk's row and its followers whole and the far answers each, one round trip. Liveness only
shrinks as the walk moves, so a row the walk reaches in agreement was live, and sound, when it ran.

**The first draw sent for a row stands at both ends** (`draft_tree::SentBefore`). A rebase's forward reads its kept
rows again in ONE forward — the path and every kept row, a different row count from the forwards that first drew
them — and a card's sums depend on the row count (batch invariance: Thinking Machines, "Defeating Nondeterminism in
LLM Inference", 2025; vLLM's `VLLM_BATCH_INVARIANT` mode buys it with speed). At a near-tie the greedy draw comes out
the other way. The requester keeps the draw that came in FIRST (`dsd_flow::take_row_answer`); v0.3.317's far started
afresh at the rebase's cut and walked by the SECOND, skipped the rows the requester's walk then reached, and the
reply finished in tree rounds. **Measured** on the published v0.3.317 at both ends (TH→AU, the 14B, the 1.5B helper,
2026-11-28 05:46Z, `~/swarmllm-gate/deep/fr/real_link_t517ab/`): 2 of 5 replies of the first skipping arm ended
their flow ("the walk reached row 1 / 14, which the far computer left undrawn"), each after 2 rebases, one with NO
miss; prose 12.1 tok/s against 21.4-21.8 for the replies that kept flowing, code 30.6. Now the far remembers, at a
cut into the tree, the draw it sent for each row by the row's tokens from the tree's start (the rows of one parent
carry distinct tokens, `FlowTree::push`), and answers and walks a row read again by that draw. Prior art: LLM-42
keeps a token once decided rather than run batch-invariant kernels; taken here: never decide a row twice. The
requester counts rows answered again otherwise (`redrawn_otherwise` on the reply line) and rebases where walks
parted (`walks_parted`). Test: `draft_tree::tests::a_row_read_again_after_a_rebase_keeps_the_draw_sent_first` —
red with the rebase's second draws kept (the next forward runs nothing where the requester's walk reaches).
**The requester's half verified on the real link** (t510fix, 2026-11-28 06:36-07:07Z, AU still on v0.3.317, here
[0,12)): 0 of 24 flows ended, 8 partings rebased and went on; `redrawn_otherwise` read 0-11 a reply in skipping AND
non-skipping arms — a card's re-draw differs from its first draw in nearly every reply.

**Padded only where a step is recorded (2026-12-23).** The one shape exists for the card's recorded graph. A segment with
a layer or a layer's experts on the processor records nothing (`decode_graph_ineligibility`), so its padding rows were work
for nothing — and a mixture of experts reads each row's OWN experts. `draft_tree::live_rows_width` answers 8 where
`SplitModel::records_a_flowing_trees_steps`, else 0: exactly the live rows. A/B `SWARMLLM_FLOW_PAD_ROWS=always`.

**A tree's first forward runs whole** — a rebase's leads with the path the walk took, rows BEFORE the walk's row
that every kept row reads; skipping them as "not on the walk" would leave every kept row unsound.

**The tree after a rebase starts where the path ends** — its first rows are the ones the rebase kept, held under the
rebase forward's base. `LiveRows::rebased_to` re-keys the map at the new base only where every row before it was
computed: then the cache holds those positions where they say. Refusing any other base (the first cut, after the
security review) failed every flow at its first rebase on the rig; accepting any (the cut before it) let a
requester truncate into a skipped region and start a tree there.

Tests: `draft_tree::tests::a_far_keeps_only_the_live_rows_and_answers_only_sound_ones`,
`a_rebase_forward_runs_whole_and_answers_its_kept_rows`, `a_far_refuses_rows_it_kept_a_different_count_of`;
`split::tests::draft_trees::a_far_that_runs_only_its_live_rows_reads_them_as_their_paths_do` — three forwards on a
model, the third's row read at a slot one lower than its row — red with the slot map read as wire rows.

**Recurrent layers skip too (2026-12-02, FUTURE_WORK #535).** A Qwen 3.5-family far ran every row it was sent:
the skip was off wherever the flow carried the walk. Measured (12-01, Qwen3.5-4B over the netns rig at 150 ms, the
0.8B drafter here): 75-92% of a far's rows were off its walk when it served them, on the processor and on a far
with layers on both. Now the DeltaNet layers read the rows run as their own tree, as attention does, and the
checkpoint (`qwen35::FlowRows`'s anchor) goes to the walk's row AMONG THEM: **`ServeRows::local_walk`** is the one
translation of the requester's walk row. A row's slot is stable across forwards (`plan` numbers rows in the order
run; `rebased_to` shifts every slot alike, and only where no row before the new base was skipped), so the layer's
tree rows, `kept` and `read` stay in one numbering. **The danger is silent:** a recurrent state advanced along a
line with a skipped row is wrong where attention only misses a key, so the checkpoint goes only to a row computed
AND sound — the walk's own, else the deepest such row on its path (the walks parted: the requester rebases on the
`NOT_DRAWN` it meets). That row is never behind the checkpoint: every earlier walk stood on the same path, and a
path's sound rows are a run from its start. A far of v0.3.323 or before runs such a flow whole whatever
`rows_may_skip` says (its worker kept `!carries_recurrent_state()`), so nothing on the wire changed. Tests:
`draft_tree::tests::a_walk_goes_to_its_deepest_row_computed_on_its_own_path`;
`qwen35::tests::a_far_that_skips_rows_writes_each_sound_row_as_its_line_alone` — every sound row run 0.0 from its
line read alone, through padding, a row run past a skipped one, a walk onto a row the far left, and one onto a row
it skipped. **Measured 12-02** (`~/swarmllm-gate/flow530_1201/kL*`: Qwen3.5-4B over the netns rig at 150 ms, the 0.8B drafter on this card, the far end with 3 of its layers on its processor, 32 live rows, two 96-token replies an arm, arms alternating): skipping, the far ran 17-23% of the rows it was sent (522-853 of 670-1,026 not drawn; no walk parted, no flow failed or refused), its forward's median 87-143 ms against 258-314, and the replies took 9.3-11.4 / 5.9 s against 11.8-12.7 / 7.1-7.7 (16.3-19.7 tok/s while flowing against 11.1-15.6). Every text parts from the first unskipped arm where the second unskipped arm parts from it too (q1 at character 190, q2 at 358): near-equal words the run without the skip writes both ways. **A forward put back where it began cuts at the cache's OWN position**
(`KvCacheStore::truncate_request_to_local`): a refused capture (`SplitModel::forward` with a graph) reran the step
after `truncate_request_to(index_pos)`, which translated the far's already-local position again and cut a row it
held — on a dense far since #510, a failed flow on a recurrent one (Fable review of #535, 2026-12-02). Test:
`kv_cache::tests::a_forward_put_back_cuts_at_this_caches_own_position` (the translating call cuts to 6 of 7).

From the rules file (moved 2026-11-29):

Where the far end of a flowing tree skips dead rows (`draft_tree::LiveRows`, kept on `KvCacheEntry::live_rows`), its cache holds only the rows it ran: **`KvCacheStore::local_position`** is the ONE translation of a requester's position into it — the continuity check and `truncate_request_to` read it, and so does any new check of a forward's position against the cache. **A draw goes back only for a row live AND sound** (computed after its whole path); `NOT_DRAWN` is never a word at the requester. **The first draw sent for a row stands at BOTH ends** (`draft_tree::SentBefore`, kept across a rebase's cut): a rebase's forward reads rows again in another row count and a card's near-tie can flip, so a far walking by the second draw parts from the requester (2 replies of 5, 2026-11-28). A walk standing on `NOT_DRAWN` rebases there (`FlowRun::rebase_where_the_walks_parted`), never hands the reply to the rounds. A tree's first forward (a rebase's too) runs whole. A/B `SWARMLLM_FLOW_LIVE_ROWS=0`.


## Memory a virtual machine's host holds is offered as far as it came back, and fetched before a load (2026-12-27, FUTURE_WORK #793)

**Rule.** `daemon::balloon` alone knows what the host of this virtual machine holds of its memory. Offers and plans
count what the host RETURNED when last asked and has taken again since (`RamBudget::with_the_hosts`, in
`vram::ram_budget_now`); an admission that charges a load judges the machine as it stands (`RamBudget::standing`), after
`ModelProcessPool::fetch_from_the_host` had the memory back for real. A path that does not fetch is refused, as before;
none is let past what is free.

**What it replaces.** A host takes an idle guest's memory through a balloon, and `MemAvailable` then reads a few hundred
MB. A field report's 8 GB machine (kernel 7.0, 5.5 GB in the balloon, 396 MB available) held an 8B whole, was its only
visible holder, and offered room for 0 of 36 layers: the live headroom is `min(70 %, available − margin)`, 0 there. The
memory comes back as soon as something uses it (384 MB within 4 s of 512 MB touched), but the request was refused before
anything could. Its contribution was at Maximum already, and our refusal advised raising it: the hint now names other
programs first, and the level only "if it isn't at Maximum yet", in 21 languages.

**What a change must keep:**
- *Never the balloon's size.* Nothing in the guest says what comes back: the host decides, and a full host gives nothing.
  The node asks (`learn`, from the health tick, for what the largest model it holds is short of) and remembers how far DOWN
  the balloon went. What came is free memory from then on; only what the host holds beyond that level is still to come.
  Counted as "what came, at most what it holds now", 3,000 MB returned of 5,538 were offered twice.
- *No more than comes in the minute a load waits*, at the pace measured: a host that moves 100 MB in ten seconds gives a
  load 600, however much three minutes of learning brought.
- *Only where no model runs or loads* (`host_may_be_asked`), and offered only then: asking takes the free memory a
  running reply grows into, and an offer nobody may fetch is refused at every request. A request for a model that IS
  loaded ends a fetch for another (`asks_give_way`, where a worker is handed out and in `send_admission`).
- *An ask that came short is the new figure*, so a host that stops giving ends the offer after one refused load; the
  requester then goes to another holder (`LocalMemoryUnavailable`). One cut short by this machine's own doings (it swapped,
  something needed its last memory, work came) says nothing against the host: the figure stands, asked again in ten minutes.
- *Asking is taking, in small steps*: 64 MB at a time, waiting while the balloon shrinks, and never below 192 MB free;
  over after 12 s without movement (a balloon that drifts by less than 16 MB has not moved, `AN_ANSWER_MB`), at 64 MB swapped
  out, below 96 MB free, or after 60 s (180 s when only learning).
- *What programs use is given back, and the rest is held* (2026-12-31; the section's last part): "available" counts files in use.
  Where the machine reads files again (`workingset_refault_file`, 32 MB more) or swaps (8 MB more), the ask lets go of a step, of
  another each second that goes on, and from then on takes only what the host returned. It does not END there: a host looks
  every ten seconds or so. Test `an_ask_steps_back_until_the_files_in_use_fit_again`. An ask that gave ALL of it back showed the
  host no need: what an earlier one brought stands (`Returned::showed_mb`, `an_ask_left_with_nothing_takes_nothing_back`).
- *An ask in vain is not repeated at the same pace*: ten minutes, then twice as long each time, up to six hours; each may push
  pages out. A host that gave is asked again after ten minutes, and an ask that begins where the last one ended adds to it.
- *Never past what is free, whatever the swap reads* (2026-12-29; the section's last part has the measurements). Some hosts give
  only to a guest that has run out, and v0.3.365 to v0.3.367 ran it out for them, "as far as the swap takes". The kernel ended
  the node for it in a real guest. A host that gives only then is worth less than the node: its memory is simply not offered.
  Test `no_ask_runs_the_machine_short`.
- *How the last ask ended is told* (`NodeCapability::host_asked`, `/api/admin/peers`): an ask that learned nothing on a
  computer nobody can look into was indistinguishable from a host that gives nothing.
- *An ask that learns is invisible.* What it took counts as free (`machine_memory` adds `balloon::taken_bytes`), and every
  request and load ends it before it gets its worker (`learning_gives_way` in `get_or_spawn`), because the worker reads
  the machine's memory itself. Without that a machine that served a small model before refused its requests for three
  minutes every six hours.
- *It runs on a thread of its own*: the runtime waits for `spawn_blocking` work when the node stops.
- *A guest model fetches nothing* (`Tenancy::Guest`: a drafter takes only what is free), so it is CHOSEN by what is free too
  (`ram_verdict_of_a_guest`), or it is chosen and refused at every request (#275).
- *The wait is said*: `model_load_ms_per_gib` counts what a GiB took to come back, so a requester prices it.
- *0 available means unreadable, not empty.* `RamBudget::after_loading` could reach 0 by subtraction, which every reader
  takes as "no limit": a drafter beside a load that took all the free memory was let through. Never below 1 now.

Measured in a real guest (QEMU's virtio balloon, 3 GB, Linux 7.3, ~490 MB available, ~2,100 held; 1,200 MB asked for,
2026-12-27, `this_machines_host_is_asked`). A learning ask of 256 MB was let go 20-27 ms after work came (200 with three such
machines on one processor), a load's 128 MB in ~30, the memory read as free throughout. What was learned, then the host took it
again, then a fetch of half of what was counted on:

| Host | Came back | Free after it | Counted on then | Once taken again | Fetched |
|---|---|---|---|---|---|
| gives 150 MB a second | 1,350 MB | 1,782 | 0 | 1,173 | 613 |
| keeps it | 0 (12 s) | 482 | 0 | 0 | 0 |
| gives 500 MB in all | 500 | 970 | 0 | 300 | 238 |
| the first, `deflate-on-oom=off` (its total read 812 of 3,072 MB) | 1,351 | 1,819 | 0 | 1,182, outside the total | 733 |

No page was swapped out in any of them. Null controls: each of six rules removed fails its test alone.

**The shortage that was made for a host, and why it is gone (2026-12-27 to 12-29).** A field report's host answered to 512 MB
touched with 388 available and to nothing gentler, so v0.3.365 went 128 MB past what was free and held it for 12 s, and v0.3.367
did so again after a host that had stopped giving, bounded by the free swap (192 to 384 MB, a fifth of the swap left free). Every
guest it was tested in had 3 GB, ~490 MB available and its swap in zram, and there it worked: 1,152 MB back in 31 s, nobody ended.

On a swap that is a DISK it does not hold. The kernel swaps out as fast as the disk takes it while the ask's own page fault
waits, so the bound was read once per 64 MB step and passed inside one. Guests of 4.6 GB, ~3 GB available, ~1 GB held, a host that
keeps it, 458 of 1,024 MB of swap in use, 2,500 MB asked for (the released code; `vmd.sh`, `DISK=<bytes a second>`):

| Swap | `deflate-on-oom` | Result |
|---|---|---|
| zram, the host gives | on | as before |
| disk, 50 MB/s | on | 441 MB of swap free to 0 within one step; the kernel took 41 MB back from the balloon rather than kill |
| disk, 50 MB/s | off | 416 MB of swap left |
| disk, 50 MB/s, no shortage (control) | off | swap untouched |
| disk, 20 MB/s | on | swap to 0 |
| disk, 20 MB/s | off | **the kernel ended the node** (`oom_kill 1`, 2,749 MB resident) |

The ask as it is now, in the same guests (`after_fix.sh`): 579 MB of swap free before and after in all four (20 and 50 MB/s,
`deflate-on-oom` on and off), `oom_kill 0`, 2,955 to 3,029 MB still available. In the 3 GB guests a host that gives 150 MB a second
returned 1,021 of 1,000 asked for, one that gives 320 and stops 320, one that gives only to a shortage 0: that is the price.

Smaller steps or a second thread that gives pages back would only move the line: no reading in the guest says how long the next
page will wait. Prior art: `senpai` squeezes one cgroup and backs off on its pressure, never the machine; `earlyoom` and
`systemd-oomd` END programs at 90 % of swap used, which is where such a shortage goes; Firecracker's notes call `deflate-on-oom` a
net against crashes, not a way to get memory. None makes a shortage on purpose. ⚠ Test an ask on a disk swap, with GBs available:
zram and 490 MB hid all of it.

**An ask that ended before its host had looked (2026-12-31).** A field report's machine (v0.3.369, 1,102 MB available, 1,276 cached, 5.9 GB
held, 151 of 1,024 MB of swap used) asked twice, ten and a half minutes apart; each ask took what was "available" in 1.1 s, pushed more
than 64 MB out and ended, 0 MB returned. Earlier asks there that lasted 24 to 43 s brought 320 to 730 MB. Its swap went from 873 to 657 MB
free in 13 minutes.

Two guests filled with files that nobody read did NOT show it: the kernel drops such files and swaps nothing. With a program that goes on
reading 600 MB of them (4.6 GB guest, 1,200 MB available, 1.8 GB held, a host that gives 60 MB every 10 s, the swap on a disk;
`balloon_vm/vm.sh`, `BUSY=1`), old and new:

| Page lists | Ask | Lasted | Came back | Swap free, before and least |
|---|---|---|---|---|
| today's (`lru_gen`) | old | ~6 s | 60 MB | 1,023 → 869 |
| today's | new | 36 s, when the guest was stopped | 240 | 1,023 → 988 |
| the older ones (`LRU=0`) | old | ~8 s | 60 | 1,023 → 650, 366 of it within ~0.6 s |
| the older ones | new | 36 s, when the guest was stopped | 240 | 1,023 → 1,023 |

No bound on the swap is quick enough for the third row (as in the shortage above): what comes BEFORE it is files dropped and read again,
which the kernel counts, and which is what `senpai` holds a cgroup at (memory pressure; it backs off, waits six seconds and probes again).
Hosts are slow: Proxmox looks every 10 s and moves 100 MB at most, oVirt's MOM 5 % of the balloon a step.

Where the balloon is read: `Balloon:` in `/proc/meminfo` (Linux 6.15 and later, every driver), before it
`balloon_inflate − balloon_deflate` in `/proc/vmstat` (virtio and VMware). Prior art: none asks before a load. Ollama trusts
`MemAvailable`, llama.cpp reports a processor's whole memory as free, the kubelet reads its working set. virtio's own
`DEFLATE_ON_OOM` returns memory only when the guest is out of it; Proxmox moves a balloon every 10 s by at most 100 MB.
Tests: `daemon::balloon::tests`, `a_load_fetches_what_the_host_holds_before_it_is_charged`,
`the_hosts_memory_is_not_offered_beside_a_running_reply`, `the_offer_counts_what_the_host_returned`,
`a_host_that_returns_memory_is_offered_and_not_loaded_into`, `a_load_that_takes_everything_leaves_nothing`; inside a real
guest `this_machines_host_is_asked` (`~/swarmllm-gate-common/balloon_vm/vm.sh`).

## A Mac's programs are not free memory (2026-12-27, FUTURE_WORK #794)

**Rule.** On macOS `machine_memory()` reads the kernel's page counts (`daemon::mac_memory`), never `sysinfo`'s "available".
What is available there is what can be taken without touching another program: free pages less the ones read ahead, the file
cache, and what programs marked purgeable. What the Mac would give beside that by compressing other programs' memory
(`by_compressing_bytes`) is for its OWNER's own requests alone, and `short` stops new models for the swarm. Both are applied in
one place, `RamBudget::judging`.

**What it replaced.** `sysinfo` gives `active + inactive + free`: what is not compressed YET. Every running program is in it, and
so is a model this node has loaded. A 16 GB Mac with 9 GB of programs read 13 GB available and offered 70 % of that, so a
swarm request could push its owner's programs into compression and then the disk (a field report). The conclusion this repo
had drawn on 2026-08 (gotcha #482, "comparable to Linux's `MemAvailable`") was wrong: Linux's figure leaves programs' memory out.

**What a change must keep:**
- *Read-ahead pages once.* XNU counts them as free and as file cache (`vm_page_speculate`).
- *Active or inactive says nothing*: XNU keeps about half of the programs' pages inactive, whatever their use.
- *The strict figure is too strict for the owner.* A browser holds gigabytes that compress well; Ollama's users read 5.3 GB
  free on a 48 GB Mac where ~15 were usable (ollama#19907). So the owner gets HALF of what other programs hold, only while
  `kern.memorystatus_vm_pressure_level` is 1. This node's own processes are left out, asked from the node or from a model's
  process (`our_processes`): compressing a model of ours makes no room for the next.
- *Short means closed, everywhere*: `RamBudget::with_available` is the one place a live headroom is set, and it gives 0 to
  whoever `takes_nothing_new`. Set only in `judging`, the offer, the planner's "after unloading" and the reclaim all said
  yes to work the admission then refused, and idle models were unloaded for it one by one.
- *The kernel's page size*, not the process's: under Rosetta they differ.
- *A loaded model's conversations* count the compressible part whoever asks (`MachineMemory::for_a_loaded_model`), until the
  level is critical: a level that rises to "warning" in the middle of a reply is no reason to end it.
- *When graphics on a Mac come (#1)*: memory is one pool there. Never add a card's budget to this one; the card's is bounded
  by `recommendedMaxWorkingSetSize − currentAllocatedSize` AND by this figure.

A/B: `SWARMLLM_MAC_MEMORY=whole` (the old reading).

Prior art: Ollama's `getMemoryHeadroom` (free + purgeable − speculative + external, refused under pressure); XNU's own
"available" on systems that end programs for memory (`vm_page.h`); psutil and `sysinfo` report the loose figure. Tests:
`daemon::mac_memory::tests`, `a_budget_judges_the_owner_against_the_owners_cap_and_the_machine_for_both`.

## Machine memory is read in one place, and a container's limit counts (2026-10-09)

`daemon::machine_memory::machine_memory()` is the one reading of how much memory this process
may use — the planner's RAM budget (`vram::system_memory_mb`), the worker's admission
(`kv_budget::system_free_and_total_bytes`), the health monitor's advertisement, the stats API and
the pool's device stats all read it. Guard: `machine_memory_is_read_in_one_place` (+ its
planted self-test). A cgroup that is full leaves 1 MB, never 0: 0 reads as memory that could not be read, which nothing
is judged by.

**What it replaced.** Each of the five called `sysinfo` itself, and `sysinfo`'s total and
available memory are `/proc/meminfo` — the HOST's figures, inside a container too. A node run
with `docker run --memory=4g`, or under a Kubernetes limit, planned, advertised and admitted
against the whole host, and the kernel's OOM killer, not the node, decided what did not fit. The
JVM has read its container's limit since JDK 10 (`-XX:+UseContainerSupport`) for this reason;
.NET and Node.js do too. Three of the readers disagreeing was also half of why the release
gate's failover step depended on the machine's free RAM (FUTURE_WORK #162 b).

**How it reads the limit.** Its own cgroup from `/proc/self/cgroup` (v2 `0::/path`, v1 the
`memory` controller's line), then every ancestor up to the mount's root, keeping the limit that
leaves the least room — a slice's limit binds the scope inside it. Inside a container with its
own cgroup namespace the path is `/`, and the mount's root is the container's cgroup. A limit at
or above the host's total is none (v1's ~2^63, the host's own root, which in v2 has no
`memory.max`).

**Available under a limit is the limit less what the kernel could not reclaim** —
`memory.current` less `active_file` + `inactive_file` + `slab_reclaimable` (v1:
`usage_in_bytes` less `total_active_file` + `total_inactive_file`) — and then the tighter of that
and the host's `MemAvailable`. It is LXCFS's `MemAvailable` for a cgroup v2 container
(`proc_fuse.c`: `memlimit - memusage + active_file + inactive_file + slab_reclaimable`), and it
counts what the host's `MemAvailable` counts: clean file cache on either LRU list goes before the
OOM killer does. `sysinfo::System::cgroup_limits` was NOT used: its free figure is limit less
`memory.current`, which counts page cache, so a node that had just read a model file would have
looked full and refused work — the false-refusal side of gotcha #440.

⚠ **The first version subtracted the kubelet's WORKING SET (`inactive_file` only) and the .233
gate caught it.** The working set is an EVICTION metric and counts ACTIVE cache as used; a file
read twice — a shard BLAKE3-checked, then loaded — sits on the active list. In the gate's 13 GB
scope after a few model steps, the live breakdown read 2.48 GB `active_file` beside 321 MB
`inactive_file`; at step 12e (DSD failover) every holder computed `available_mb=1369` with
nothing committed and refused a 2,772 MB segment, so even the CONTROL request got a 503 — a step
.229-.232 passed reading the host's figure. Guard: `active_file_cache_is_room_too`. Reproduced on
purpose the same day: a fresh `MemoryMax=13G` scope, a 6 GB file written and read twice inside it
(6,143 MB `active_file`, 0 inactive, 0 anon), then a node started there — the .233 artifact read
6,505 MB used, the fixed build 187 MB. The
working set's overstatement for file-heavy workloads is a known complaint about the metric
(Postgres on Kubernetes, ardentperf 2026-08).

**Measured on this machine (WSL2, cgroup v2)**: a test under the cargo shim's `build.slice`
(10 GiB `memory.max` on the slice, none on the scope) read total 10,240 MB, available 7,540 MB,
while the host read 15,991 / 12,423. The live node's own scope has no limit and reads the host.

**What a change must keep.**
- A new reader of machine memory calls `machine_memory()`; never `sysinfo`'s memory methods.
- A node started inside a capped scope now SEES the cap: a gate or rig that restarts the live
  node uses `systemd-run --user --scope`, or the node plans against the rig's limit
  (`memory/open_cautions.md` 10-09 17:40Z).
- Process RSS (`api::process_memory::resident_bytes`) is a different question — what a process
  holds, not what the machine allows — and stays where it is.

## The owner's saved prompts outlive their worker, on disk (2026-12-14, FUTURE_WORK #605)

**What it replaced.** A saved prompt (`PrefixCache`) lived only inside the worker process, card or host memory, and
the idle unload (`auto_manage.idle_unload_secs`, 300 s, `prune::try_idle_vram_unload`) retires EVERY worker, card and
processor alike, once its model is idle — so an agent that paused five minutes, and every node at each auto-update
restart, read its whole prompt again on the next turn. Measured on the OpenClaw rig (2026-12-14, Llama-3.2-1B Q8_0 on
the processor): the first turn's 7,614 tokens took 63 s, the next turn from a saved prompt 0.75 s. Nothing survived the
process: no disk copy, no hand-over (`KV_SNAPSHOT_VERSION` framed only the peer format).

**The rule.** `split::saved_prompts::DiskTier`, attached to the worker's `PrefixCache` at start
(`inference.prefix_cache_on_disk`, default true; `SWARMLLM_SAVED_PROMPTS=0` the A/B):
- **Only the owner's conversations are written** (`save_prompt_opening`, `KvCacheStore::serves_the_owner`) and only
  the owner's requests read one back (`restore_saved_prompt`): a prompt read for another computer never reaches this
  disk. The folder is the account's alone (0700).
- **Written at the conversation's PAUSE**, not at the worker's end: `unload_model` sends `Shutdown` and drops the
  handle at once (`kill_on_drop`), and a crash or an update restart gives no notice. The worker's idle branch writes the
  pending saves once 30 s pass without a save (`PAUSE_BEFORE_WRITING`) — AHEAD of the card pool's trim, whose 60 s
  wait any message starts, or the write comes a minute late (gotcha #1299); each layer asks `ipc_rx.is_empty()`, and a
  message stops the write (no file, no temporary left) until the next pause. The daemon sends an idle worker no
  periodic message, so a pause does come.
- **Read before the peer probe**, after a local miss, on both generate paths; seeded through
  `hydrate_request_from_snapshot` (each layer back to its device via `KvSnapshot::restore_to`), then
  `reconcile_hydrated_prefix`. Any failed check deletes the file and reads the prompt in full.
- **Keyed strictly**: model id, layer range (`kv_model_key`), blake3 of the model's `gguf_header.bin` (another upload
  is a miss), each layer's element type and shape, the format version; a blake3 trailer over the whole file is checked
  before anything is used, every size against the file's length.
- **Bounded**: 512 tokens at least (`DISK_MIN_TOKENS`), 8 files and `prefix_cache_max_mb` (2 GB where not set; past it a
  conversation's opening) per model, a conversation's
  next turn replacing its last, 4 GB of disk left free, a day unused at most (`KEPT_FOR`), killed writes' temporaries
  swept after 10 minutes.

**Measured** (2026-12-14, `~/swarmllm-gate/n1214/saved_prompts`, isolated, Llama-3.2-1B Q8_0 on the processor, the
node restarted between two turns): the second turn 1.68 s against 45.73 s with `SWARMLLM_SAVED_PROMPTS=0`, the same
reply; 5,844 positions written in 329 ms (191.5 MB), read back in 102 ms.

**Prior art** (FUTURE_WORK #470's reading of vLLM, LMCache, SGLang HiCache, llama.cpp; Unsloth #7204, erllama, Ollama
#17247): none of them weighs a disk read against reading the prompt again, and only erllama checks a file's content.
**Left open**: the read is not yet weighed against the prompt pass it replaces (a fresh worker has no measured prompt
rate); a split's chain-keyed entries and a recurrent or slid snapshot are not written; the wire format is untouched.

**`privacy_mode` keeps them off the disk too (2026-12-16).** `inference.privacy_mode` is documented as "never write
user prompts to disk", but from 0.3.346 the files were written whatever it said: the switch reached only the router's
database copy. Found by a docs review the same day. Now `InferenceConfig::writes_saved_prompts_to_disk`
(`prefix_cache_on_disk && !privacy_mode`) is the one answer the worker pool is given, at the start and on every
reload (`apply_what_subsystems_hold`). Turned OFF while the node runs, it reaches what is already running too — the
review of the first fix caught that it reached only the next worker: the reload deletes the files at once and tells
every live worker (`DaemonMsg::SavedPromptsOffDisk`, the bounded fan-out), which withdraws its tier
(`PrefixCache::withdraw_disk_tier`, so `disk_tier()` answers `None`) and deletes again in its main loop, where every
write is made, so a write between the two goes too. A worker still STARTING at the reload — its arguments already
said "save", and the fan-out reads only the map — is told as it joins the pool (`put_a_new_worker_in_the_pool`, the
one insert of a spawn, reading the switch after the insert; the second review's catch). Turned back ON, it reaches
the next worker only. The router's
shutdown save of KV sessions reads `privacy_mode` live (`cfg()`; it read the boot snapshot). Tests:
`privacy_mode_turned_on_while_running_keeps_saved_prompts_off_the_disk` (its own data directory — the default is
this machine's real one), `a_withdrawn_tier_is_no_tier`, `a_worker_joining_after_privacy_mode_is_told_to_keep_prompts_off_disk`. Prior art: llama.cpp's server writes a slot's cache to disk only with
`--slot-save-path`; a browser's private mode keeps no history on disk.

## A guesser leaves a conversation the room admission will ask for (2026-12-30, FUTURE_WORK #816)

**Seen.** Gemma 4 26B, layers 0-3 on one computer and 4-29 on a 12 GB card in Australia: a question of 4,257 tokens was accepted and then refused, 159 MB
short, on v0.3.367 and v0.3.368 alike. The placement had left the conversation its room, 1,330 MB for the 8,192 positions it plans for. The guesser that sits
where a split ends (Gemma's helper, 440 MB) then took it: beside a guesser one conversation must still fit (`block_drafter::fits_beside_one_conversation`),
and that conversation was priced at 742 MB.

**Why.** A sliding-window layer's cache holds the window AND the widest forward that writes into it (`KvGrowth::widened_to`). The placement
(`process_pool::card_kv_bytes_of_split`) and admission charge both. Ten places that attach a guesser read the bare growth field, without the forward's width.
Only a windowed family (Gemma 2, 3, 4) whose prompt forward is wider than a cache quantum is affected: a part of a split, or a model shared between card and processor.

**The rule.** `SplitModel::one_conversation_in(home)` is the one price; the bare fields are not multiplied out where a guesser is weighed (guard
`one_conversation_beside_a_guesser_has_one_price`, which refuses its own planted forms). Test: `a_guesser_leaves_a_conversation_the_room_admission_will_ask_for`.

**And the placement leaves the guesser its own room.** With the price alone, that card would have lost the helper, which makes a split 1.5 to 2.4 times as
fast (#745). So `LayerBytes::drafter` now names the helper beside a PART of a model too (`split::helper_charged_in`, `helper_reads_a_run`), and `card_split`
takes it off the room where a step then takes at most a quarter longer, a processor layer priced as six on the card (`layers_moved_for_a_guesser`). Never a
card's first layer: a processor's turn on every forward costs more than the guesses bring. Never beside a first segment's tail, whose helper sits in the machine's memory.
A/B `SWARMLLM_PLACED_BESIDE_GUESSER=0`. Test: `a_guesser_beside_a_split_keeps_its_room_for_one_layer_more_in_ram`, red with the switch off.

**Shown on a rig** (2026-12-29, `~/swarmllm-gate/n1230/room.sh`: Gemma 4 12B, layers 0-8 on a processor, 9-47 on an 8 GB card held to a limit, the helper
beside them, then a question of 4,204 tokens and 60 tokens of answer). Limit 6,500 MB: v0.3.368 put 29 layers and the helper on the card, had 838 MB left for
conversations and refused the question, 271 MB short; with both changes 24 layers and the helper are there, 1,579 MB are left, and the question is
answered at 9.4 tokens a second. At 5,800 and 5,000 MB both versions answer.

**The first bound was a count of layers, and lost the helper there.** "A quarter as many again" is one layer of a mixture's 454 MB, but the helper takes three
of this model's: with 9 layers on the processor it was left out, and the reply was written at 5.2 tokens a second. What three layers more on the processor cost
was measured one limit down: 9.0 tokens a second with 13 there, 7.8 with 16, 15%, which is what the price above says (14%).

**Prior art:** llama.cpp adds a draft model to every measurement its fitting makes, at the main model's context, and fits without it only where it cannot be
measured (`common/fit.h`, `common_fit_extra_model`).

## Large memory pages are taken while free, never waited for (2026-12-28)

`inference::large_pages::before_filling`, told of every weight about to be read into the processor's memory
(`ggml_file::before_each_weight_read`, set by `split::repack_processor_weights_here`) and of every layer of a prompt
saved there (`prefix_cache::fills_this_computers_memory`). It reads `/proc/buddyinfo` and switches the process's large
pages (`prctl(PR_SET_THP_DISABLE)`) on where twice the piece lies free in blocks of their size, off where it does not.
Linux only: no other system gives them unasked. A/B `SWARMLLM_LARGE_PAGES=always`.

**Why.** mimalloc asks for 2 MB pages for everything big (`MADV_HUGEPAGE`). Linux's default `defrag` (`madvise`) makes a
thread that touches such memory wait while the kernel moves other pages about to build one, and a machine whose spare
memory is full of cached files mostly cannot. Measured on the 16 GB WSL2 laptop, 1.5-6 GB free, the same binary and
cached files (`~/swarmllm-gate/n1228`, `prefill_bench`, one load a process): the 8B's load 5,433-5,536 ms with 33.5 s of
kernel time over 8 threads, 22,700 tries of which 22,600 failed, against 2,294-2,330 ms and 11 s with
`MIMALLOC_ALLOW_THP=0`. It is why the same load read 3.6 to 8.3 s from one hour to the next. A saved prompt's copy was
the same story: 624-817 ms against 409-461 (`docs/invariants/inference.md`, snapshot room).

**What small pages cost a reply: nothing that shows.** Llama 3.2 3B Q4_K_M on 4 threads, arms in turn, seven runs each:
a decoded token 52.6-56.2 ms with 1.3-1.9 GB of its 2.4 on large pages, 51.8-61.2 without (128-token replies alone:
53.7-56.2 against 51.8-54.9), prompts level. Where large pages ARE free they fill faster (569 MB in 255 ms), which is
why the free list is asked rather than the pages switched off for good.

**A reply asks too (2026-12-30, FUTURE_WORK #663).** A model on a graphics card fills no weight in this computer's memory, so nothing had
asked, and large pages stood allowed: what a forward does touch here (a prompt's rows, what the driver writes back) was fresh memory
the kernel first had to make large pages for. Qwen3 30B-A3B on the 8 GB laptop card and the processor, one question of 1,780 tokens
after another, 16 GB WSL2 with 120-150 MB free and 3.7 GB of cached files, something else searching through many files beside it; the
same binary in turn, twelve replies a run (`~/swarmllm-gate/n1230/swing/u1`-`u5`), the seconds to the first word:

| large pages | first word | words a second |
|---|---|---|
| allowed (as before) | 1.6-8.3 s | 31-48 |
| off | 1.6-2.1 s | 32-47 |
| allowed | 1.9-19.2 s | 19-51 |
| off | 1.6-2.1 s | 37-54 |
| allowed | 14.8-28.0 s, every one | - (the run was stopped after 7) |

And with the fix, one build in turn (`w1`-`w4`, the experts in the driver's memory as in those releases): asked before every forward 1.7-2.0 s in 24 of 24 replies,
never asked (`SWARMLLM_LARGE_PAGES=always`) 3.7-16.5 s and 1.8-20.3 s in twelve each. With the experts' memory filled first (#824) the same machine stalled far
less even unasked (1.6-2.6 s both ways): which state the memory is in decides, and nothing says beforehand.

In a slow one the worker's thread stood 90-96% in the kernel, the card idle at 210 MHz, `compact_stall` and `allocstall_movable` counting up
in `/proc/vmstat`. It needs no search beside it, only a page cache that is full: sixteen replies with nothing beside them had first words of
1.6 to 19.7 s, and one was written at 7 words a second. It is what made this model read 21-41 words a second from one release check to
the next, and it is not this model's alone: any forward of a worker touches such memory.

So `pace::Step::begin`, which every forward passes, asks `large_pages::before_a_forward` for 256 MB, a look standing for 100 ms (it takes
30 µs). The kernel is told only when the answer changes: the call takes the lock every page fault of the process waits for. Test:
`a_step_asks_whether_large_memory_pages_are_free`. `DIAG: few large memory pages are free` is logged once a worker.

**What a change must keep:** a process whose owner switched them off already (`MIMALLOC_ALLOW_THP=0`) is left alone; the
switch is the whole process's, so nothing is assumed of a thread that fills memory without asking; on several memory nodes the one with the
least decides. The daemon itself is left as it was: it holds no weights, and its workers would inherit the switch.

**Prior art:** Redis turns them off for its process (`disable-thp`, the same `prctl`); mimalloc has the switch
(`allow_thp`); the kernel's `defrag` = `defer` is this rule for a whole machine (`admin-guide/mm/transhuge`), and what Go's guide,
MongoDB 8 and TCMalloc ask an administrator to set; Go took its own `MADV_COLLAPSE` out again for these stalls (golang/go#63334).
None asks the free list first.

## Moved from arch-worker-memory.md (trim of 2026-11-17)

Detail the rules file no longer carries, kept here so the evidence stays greppable. Each entry names the rules-file heading it belongs to.

### The download pass fetches only what prune would keep — card ranges (trim of 2026-12-14)
- Card ranges plan a model the cards should split — **`AutoShardManager::wanted_on_cards`** (asked for, served within the quiet window, or worth trying), never `asked_for` alone; for an unasked model only a `features::CARD_RANGES_BY_USE` computer follows, into FREE room only (`coverage::RoomTaken`, REQUIRED by `room_to_fetch_bytes`; #537). A/B `SWARMLLM_CARD_RANGES=0`, `SWARMLLM_CARD_RANGES_FOR=asked`. A card's run is sized by **`NodeCapability::card_budget_mb`** (`vram::node_card_budget_mb`: least other programs over 6 h), never its whole memory. A processor computer (`features::PROCESSOR_RUNS`, #532) is planned one run AFTER every card and only beside a card PLANNED a run, toward one copy, trimmed to what it lifts (`trimmed_to_what_it_lifts`); A/B `SWARMLLM_PROCESSOR_RUNS=0`.

### A budget is charged by whatever owns the resource
- A split fills the share its LOAD takes: `hybrid::split_room_bytes` reads `kv_budget::weights_and_caches_room`, never the budget less the forward reserve alone — which gave a 12 GB card's 70B 9,912 MB where the load allowed 9,676 (#364).
- A spawn's split is sized by what its worker READS (#365): `hybrid::SplitCard::read_by_the_load` is the reading, `SplitCard::room` what a plan or a growth uses (never more than the reading — 670 MB short on the 8 GB card).
- A whole placement is sized for the spawn's cache, not the full context (llama.cpp `common/fit.cpp`: context first, then layers).
- A first run's `machine_charge` is asked by the spawn, `fresh_run_layers_for_planning` and the card bound alike (#296); token table and head are paid first on the main device, a fresh run is weighed at BOTH ends.

### A reply between two forwards is not idle
- A reply stamped at its START alone read idle as it ended when it ran longer than the window; `ResponseGuard::used_until_now` is set only by `register_response`.
- `PassParties` is the authenticated sender and the named coordinator. The sender, and a coordinator that is the sender, count as seen from the pass's arrival (`seen_at_arrival`); a coordinator a later hop never had on record proves nothing (`a_party_left`). The release is `ModelProcessPool::release_abandoned_prompt_passes` → `release_request_kv`, from the idle tick before the unload. "Still in the swarm" is in practice the CONNECTED set (a registry entry goes with its last connection, but a relayed origin's or one in this node's pipelines also counts); a live pair's connection never idles out because every connected computer answers each `HealthPing` with a direct `HealthPong`, and a closed one is redialled.
- A prompt pass is kept from the idle unload only, never `in_use`: `in_use`'s two minutes would let a peer's silent cache refuse the owner's request for memory.

### A worker that cannot grow gets the spawn's ladder, not a refusal
- Skipping the split rung while idle (#461): sized on the room beside a range the worker drops before loading, a 14B's `[0..26)` went 4 of 26 layers on the card (7.6 against 35 tok/s); the retirement the planner priced places it afresh.

### A model process holds ONE copy of the output head
- A second 994 MB copy of a 27B's head refused a near-full card and pinned the model to the processor. Every load otherwise builds its own `CudaDevice` — its own id AND stream.

### A long prompt asks for the room back
- The load fitted to that prompt keeps the forward's buffers beneath the load's line too (`SplitCard::for_one_long_prompt`); without it the card check's reload was refused again by 100 MB.

### A worker serves any run inside a range it loaded
- `WorkerHandle::serves_segment(segment, RunShape)` is exact, or contained while `elastic_spans_on()` for a `RunShape::Plain` run; a tensor-parallel share holds other weights, so it is charged and loaded as itself.

### A split's stored prompt lives in the worker's prefix cache
- `PrefixCache::plan_chain_insert` promises its blocks in the answer and `finish_chain_insert` copies after `send_worker` (#433); copying between the prompt pass and the first token ran each segment's copy of the whole conversation in series (prompt pass -9-22% on the rig's turns that store). A copy that then fails stores nothing; the next turn misses and is read from 0.

### A split's local segments are admitted together, before the first forward
- A worker the forward will replace is not admitted on (#350): the admission marked it in use for the request and the forward's own retirement then kept it — a 70B's [0..28) refused beside an idle worker it could have replaced.
- A peer's "go ahead" loading is bounded by `dispatch::prompt_admission::may_load_ahead` (inside the model by `layer_range_is_valid`, every part held here, at most 2 ranges, none overlapping — security review 2026-10-25), so a cold split's machines load side by side.
- `peer_load_refusal` weighs by `forward_would_load`: a fresh spawn by the spawn's rungs (`fresh_spawn_machine_mb`, on a card through `machine_mb_beside_card`), a live worker by its growth (`growth_would_be_admitted`), else, idle, a fresh spawn in its place; a "go ahead" there let the first forward's refusal bar the peer.

### A model loaded for another model's request is a guest
- `GuestFit`'s `.admitted()` is the yes/no of `guest_fit` (`Refused` / `OnCard` / `InSystemMemory`); the drafter choice reads it (#373).
- `local_layers_leaving` weighs the first range as its spawn charges it, token table included (#376): the middle segment's line was 23 MB generous and the drafter went to the processor at half speed. On the card (field report v0.3.280) a 3B drafter took a 14B's 1,946 MB and the 14B refused 54 prompts; `room_a_guest_leaves_per_card_layer_mb` per added layer is what the planner leaves (#3 (j10): cut to the estimate alone, the guest's own check refused the card the plan had promised it).
- Requester guesses reach a guest through `requester_guesses::start` and `dsd.rs`, which record the target a split wants a drafter for.

### A hot computer's own work is slowed, never refused
- A card paused every 16 ms boosted its clock into the gaps and drew 87% of its cool power at half the work, 71% when slept in pieces of `PAUSE_PIECE` (A/B `SWARMLLM_PACE_PAUSE_FROM_MS=2`). Fewer threads were measured to change nothing (2026-08).

### A card's memory pool keeps what the worker frees
- A steady chat's driver free fell 721 → 64 MB without `cuda_pool::hold_driver_margin`. A forced refusal ended the worker and pinned the model without `ask_again_after_a_refusal`; 132 of 132 were granted with it. WSL2's driver never refuses, hence the fault switch `SWARMLLM_FAULT_CARD_OOM`.
- A failure before the first layer (the masks, a picture's spans, a staged tree) gives the caches back UNTOUCHED. Read as 0 positions, a first chunk refused before its first layer ran again on the taken-out lists and panicked the worker (gotcha #1047).

### A cache is charged to the memory it lives in
- A 14B's admission evicted 991 MB for a card that got 408 back, then refused (#1105): `bytes_in(SnapshotHome::BesideLive)` sums both memories of a split.

### The card is read through one NVML session, bounded
- Each `nvidia-smi` under WSL2 left ~15 KB of Windows' non-paged pool behind — ~140 MB a day from the node's own readings (#490).
- A bare `Command::new("nvidia-smi")` waits as long as the driver does — 14 min during one card reset. 2-6 s of `nvidia-smi` parked the network manager in a Tokio worker's unstealable LIFO slot (#244).

### A conversation that is over gives its room to one that is not
- `KvCacheStore::note_forward_ran` (both forward paths) holds a cache whose prompt pass ran here until its first step; at 600 s a split's first segment was swept while two peers read the prompt.
- A peer's question was once weighed against that request's own caches, and a re-plan (same request id) refused a peer for its earlier attempt's cache.

### A retired card worker's memory is waited for
- A worker charged at its spawn and retired before its first message holds its context alone; waited for at its charge it held the spawn lock 5 s (hence `asked_to_load`). Our cache fills lazily, Ollama's is allocated up front, so the wait ends on a settled rise (a quarter risen, two steady readings).
