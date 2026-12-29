# SharedState, live config and credits

The evidence behind the rules in `.claude/rules/arch-state-and-config.md`: what each
rule replaced, what it was measured at, and what a change must keep.

Every entry here was paid for. **Read the entry before changing the code it
names** — the rule statement in `architecture.md` is the summary, this is the
reasoning, and several of these describe a fix that looked obviously correct
and was not.

## `state.models.shards_needing_repair`

`state.models.shards_needing_repair` — 2026-08-25 (gotchas #381/#382). `DashSet<ShardId>`
of shards whose bytes were found WRONG and which need a fresh, verified copy. Written
by `SharedState::mark_shard_for_repair`, and by `ask_the_peers_again` (#687, below); drained by
`AutoShardManager::complete_pending_shard_fetches`; cleared by
`clear_shard_repair` on a landed copy.
**Why it exists**: three places can catch a bad shard — the P2P accept path, the
background verification sweep, the auto-manage rescan — and all three removed the file
and stopped. "Removed" was implemented three times and "and get a good one" nowhere, so
repair happened only as a side effect of auto-manage noticing the gap: a node with
auto-manage OFF kept a permanently incomplete model, and every rescan re-hashed the same
bad file to reach the same conclusion. A new site that detects a bad shard calls the
helper; it must not open-code the removal.
**Deliberately NOT `shard_p2p_failed`**, which forces the HuggingFace path. Having
DETECTED the corruption means we hold the real hash, so a peer copy is checked against
it — and if that one is bad too the accept path quarantines it and docks the sender,
which is the behaviour wanted. Repair therefore runs from peers OR the origin.
**It runs outside the `auto_manage.enabled` gate** for the same reason
`try_idle_vram_unload` does: a shard this node already held is not a new acquisition
decision. And it refuses a shard in `removed_by_user` — a deletion is an instruction,
not a gap.
**A part whose origin keeps failing goes back to its peers by this set (#687, 2026-12-22).**
`shard_p2p_failed` sends a part to HuggingFace alone and was left only by a success, so a part
whose peers failed once (five tries on a home link) and whose file there was then replaced was
asked of that file on every pass, and of the computers holding it never again before a restart.
`manager::pending_turn` is the one answer now: ask; wait, where the origin failed three times in
a row and is pausing (`shard_keeps_failing`; the first two failures are tried at the next pass,
which a new install's first minutes need); or `ask_the_peers_again`, once the origin has failed
for an hour (`peers_turn_again`, at most once each such hour). Not at the first failure: a part
can be in that set because the peers' BYTES failed their check, and asking again costs somebody a
whole part of upload. **And only where one can be asked** — connected, permitted in private mode
(`SharedState::a_holder_can_be_asked_for_now`), its copy checkable (`download::a_peers_copy_can_be_checked`):
the turn takes the part out of `shard_p2p_failed`, so a turn nobody could answer lost it its origin too. The
download asks the same private-mode question (`a_holder_may_be_asked_for`): it counted ANY holder, so a part held
only by strangers was asked of nobody and never of its origin (#691). Test `a_part_whose_origin_keeps_failing_goes_back_to_the_computers_holding_it`.

## `state.models.shards_pending_verification`

`state.models.shards_pending_verification` — 2026-08-25. `DashSet<ShardId>` of shards
THIS NODE HOLDS whose expected hash just changed. Written by the registry's
manifest-update hook (`set_persist_hook`, which now carries
`(manifest, persist, recheck_shards)`); drained by
`AutoShardManager::verify_pending_shards`, which re-hashes and, on mismatch,
drops the holder claim and calls `mark_shard_for_repair`.
**This is how a node learns from the SWARM that what it is serving is wrong.**
The only other re-check of an already-held shard is the one-shot startup sweep,
which runs ~2 s after boot against whatever the DB held — i.e. BEFORE a corrected
hash can arrive by gossip — and the rescan explicitly skips shards already
registered. So a node holding a corrupt shard could not discover the fact from its
peers at all; it took a further restart, after the persist hook had written the
corrected hash to the DB. Measured on the live swarm (gotcha #382).
Three things to keep: only shards we ACTUALLY HOLD are queued (re-hashing one we do
not have is hundreds of MB of I/O for no answer — pinned by
`a_held_shard_is_rechecked_when_its_expected_hash_changes`); a shard with a download
in flight is skipped, since re-hashing a partly-written file is a false alarm; and
the drain runs OUTSIDE the `auto_manage.enabled` gate, because serving neighbours
bad bytes is not a disk-management preference.

## `ModelRegistry::origin_verified`

(2026-08-25) — a shard hash derived from bytes
THIS node fetched from the model's origin, which outranks any gossiped claim. Applied
in `register_manifest` BEFORE change-detection, so a claim the origin has already
disproved does not even provoke a re-check. Persisted (`ORIGIN_VERIFIED_TREE`) and
loaded FIRST in `load_from_db`, or a restart hands the argument back to gossip.
Recorded by `SharedState::accept_origin_part` (was `record_origin_downloaded_shard`)
from BOTH origin-download paths — the auto-manage downloader and the admin "download
this part" handler; the second recorded nothing until it was added, which is the same
one-invariant-N-paths trap as everything else in this file. **Since 2026-10-04 an
origin download is recorded only when something CORROBORATES it** — a connected holder
that checked its copy holds these bytes, or the previous download of the part brought
the same ones (`uncorroborated_origin_parts`); otherwise it is deleted and fetched again
(FUTURE_WORK #217: one node's two downloads in a row came out as two different wrong
builds, each recorded here as the origin's; huggingface/huggingface_hub#3643 reports the
same shape — right size, a different hash per attempt). `huggingface::download_shard`
itself now syncs the file and checks it reads back as the bytes that arrived.
**Why**: manifest registration is last-writer-wins, and a real hash replaces a real
hash (deliberately, for re-publishes). A peer that had self-certified a corrupt shard
gossiped its wrong hash, our node adopted it over one verified against the origin, and
v0.3.121's new re-check then faithfully **quarantined the GOOD copy** and refetched
against the same wrong reference — an unbounded ~500 MB loop, observed live within an
hour of shipping (gotcha #384).
**Deliberately local and NEVER gossiped**: provenance that travels the network is just
another assertion, and forgeable. A node trusts only what IT fetched.
**The general rule this encodes**: a repair mechanism is a destruction mechanism
pointed at whatever it believes is wrong. Before adding one, ask what happens when the
REFERENCE is the thing that is wrong.

## `network::manager::tensors::AckRttEstimator`

(2026-08-25) — how long a peer gets to
acknowledge a tensor forward before the pipeline gives up on it. **RFC 6298**, the same
algorithm TCP uses to decide a packet is lost: `deadline = SRTT + 4*RTTVAR`, alpha=1/8,
beta=1/4, clamped to `RR_ACK_TIMEOUT_SECS`..`RR_ACK_TIMEOUT_MAX_SECS`, over the
observed send→ACK latency of THAT peer.
**The variance term is the point.** The rule it replaces scaled a ping RTT, and a ping
cannot see queueing delay on a loaded node — the ACK is emitted by the network event
loop, so it is late exactly when that loop is busy. Measured: a peer at ~500 ms RTT (so
the 10 s floor) failed EVERY distributed request for about an hour, then served the
same request in 6.1 s once it settled. Its ACKs were arriving late, not missing —
proved by running a node at `-v` and seeing `kind="ack"` from six peers including that
one (gotcha #386).
**`observe_timeout` (RFC 6298 §5.5) is not optional.** The estimator only ever sees
acknowledgements that ARRIVE, and an abandoned forward is one whose ACK we stopped
waiting for — so a peer needing longer than the current deadline can never produce the
sample that would widen it. Without backing off on a miss the whole scheme is INERT
exactly where it is needed. Bounded by the same ceiling; a peer that recovers returns
to the floor.
**The fast-fail also requires a standby** (`request_has_standby`). It is justified by
the failover it enables — the premise of hedged requests in Dean & Barroso's *The Tail
at Scale*, which send a second copy to a DIFFERENT replica. With none, abandoning
cannot buy a failover and can only turn a slow success into a 503: measured, a reply
arrived 1.6 s after we gave up and was discarded. Absence of the pipeline entry counts
as "yes", so paths this check cannot see (a chain hop) keep the old behaviour.
**The standby gate is for a peer that is CONNECTED but silent.** A peer whose
connection closed AND whose re-dial failed is a different fact: no result can
arrive over a connection that does not exist, and the serving side abandons
inbound forwards on the close, so there is no slow success left to protect.
That case bypasses the gate deliberately — `schedule_redial_retry` →
`fail_forwards_awaiting_departed_peer` → `SharedState::
fail_layer_results_awaiting`, which fails only waiters PINNED to the departed
node via `resolve_pending_layer_result` (2026-09-02, gotcha #436). A new
fast-fail must decide which of the two facts it has: silence gets the gate,
proven departure does not.
**The deadline includes the payload** (2026-09-03, gotcha #446):
`tensors::ack_deadline_with_payload(base, activation_bytes)` adds
`bytes / ACK_ASSUMED_TRANSFER_BYTES_PER_SEC` (1 MiB/s, rounded down so a
decode step adds nothing), capped at the protocol timeout. An
acknowledgement is sent when the WHOLE message has arrived; the RTT-only
deadline gave a 20 MB prompt pass to a peer 625 ms away the same 10 s floor
as a 2 KB decode step and failed it in flight. **And the estimator only sees
small forwards** (`ACK_OBSERVE_MAX_BYTES`, 256 KiB): a transfer-dominated
sample measures the payload, not the peer, and routing reads the estimator.

## A KV-budget refusal MUST release what the request already took

(2026-08-25) —
`executor.rs` calls `kv_cache_store.clear_request` before returning the
`ServiceUnavailable`. A chunked prefill claims a quantum per boundary, so a request
refused at chunk N has already allocated N-1; leaving them made a refusal a RATCHET —
the request failed, its cache survived the 10-minute session TTL, and the next attempt
started from a higher floor. Measured in exact 1152 MB steps: 1152 → 2304 → 3456
against a 1166 MB budget, card at 97%, decode 29 → 1.0 tok/s (gotcha #387).
Safe because the request is over: an error is being returned, no later forward reuses
the cache, and a retry rebuilds it from the prompt.
**Generalise it**: a resource check that refuses but does not release is worse than no
check under repetition, because the failed attempts are exactly the ones that
accumulate. Ask of any admission check what happens to what the refused request took.

## `SharedState::can_fetch_shard_from_origin`

2026-08-25 — the single answer to
"will an origin fetch actually HAPPEN?", which is NOT "does an origin exist". Every
caller about to discard local bytes in favour of an origin copy asks this first:
**never throw away data you cannot replace.** Two conditions, found one at a time and
each after concluding the other was the only one — a recorded `hf_source`, AND not
offline mode (`trigger_download` skips the HuggingFace branch entirely when set, by
design). Auto-manage being off is deliberately NOT one, since the drain runs outside
that gate. Consumed by the P2P accept path (`classify_p2p_shard_acceptance`) and by the
rescan's no-hash branch. A third condition belongs here, not at a call site.

## `state.observed_inbound_connection`

`state.observed_inbound_connection` — `AtomicBool` on the ROOT SharedState,
**persisted, and written only via `SharedState::record_inbound_connection_observed`**.
Set by `handle_connection_established` for a non-loopback connection where we
are the LISTENER. **The only direct evidence that inbound reaches this node**:
outbound succeeds from behind almost anything, so a node with peers, a real
LAN address and clean logs can still be silently dropping every inbound packet
and look perfectly healthy from the inside. Read by the WSL2 firewall check in
`health::monitor`. Any future "are we reachable" question should use this
rather than inferring from peer count — having peers proves only that WE
dialled successfully.
**It is seeded from the database at startup, and the persistence is the load-
bearing part.** The fact being recorded is a property of the machine's
network, and restarting the daemon does not reconfigure a firewall — so an
in-memory-only observation made the check re-decide that question every start
from whatever happened in the next few minutes. A reachable node routinely
sees nothing in that window: it dials every peer it already knows in the first
seconds of starting (10 connections inside 2 seconds, measured), so it is the
dialer on every link and may never be dialled back at all. The result
was a node telling its owner to run Administrator PowerShell firewall commands
it did not need. Measured 2026-08-18 on this development machine: inbound TCP
open and verified by hand from a peer on the same subnet, 181 inbound
connections across the log's history, **zero in a 9-hour run**, and a run that
warned at 06:47 contradicted by its own inbound connection at 07:41. Three of
the four most recent runs warned; all three were wrong (gotcha #335).
**There is no length of silence that proves unreachability**, so the grace
period is a noise control, not the fix, and the message reports what was
observed rather than naming a cause. A new check that wants to conclude
something about this machine's network must persist its evidence the same way;
an observation whose lifetime is shorter than the fact's cannot support the
claim.

## `SharedState::model_is_in_use` is the answer to "may I delete this model's files?"

— NOT `active_pipelines` on its own. That is the COORDINATOR's map of
DISTRIBUTED assignments (gotcha #194) and holds nothing for peer-served work or
for a reply the local model is producing through the split fast path, which
bypasses the router entirely. Deleting during a local reply therefore returned
`200 files_removed: 8` and killed the worker mid-stream (measured 2026-08-05) —
the exact outcome the guard below exists to prevent, on the most common
single-node path. The helper asks `active_traces` first, because every
in-flight request registers one for progress reporting whichever path serves
it; `serving_models` and `active_pipelines` remain as belt-and-braces. Both
`delete_model` and `delete_shard` go through it.

## Config defaults must stay live

The daemon must write **only values that differ from the compiled default**.
`config::to_minimal_toml` is the one serializer for the config file; do not call
`toml::to_string_pretty(&config)` directly.

**Why.** A `#[serde(default)]` fills a key that is *missing*. Once a key is
written to disk it wins forever, so any later change to that default can never
reach that install — and the file looks like a deliberate user choice, which is
indistinguishable from one. `PUT /api/admin/config` is called by the setup
wizard on "Start SwarmLLM", so in practice every field landed on disk on first
run. This produced three separate user-visible faults before it was fixed:

- `bootstrap_peers = []` stranded every node set up before 2026-07-21 with no
  bootstrap peer, no DHT route and no log line (gotcha #198).
- A default-on dashboard-trust flag shipped *off* to exactly the fresh installs
  it was written for (gotcha #196).
- `check_interval_hours = 6` kept nodes on a six-hour update check after the
  default became hourly — found live on 2026-07-29 while watching a node fail
  to notice a release.

Rules that follow:

1. **Never serialize the whole `Config` to disk.** Use `to_minimal_toml`.
2. **A section's `impl Default` MUST agree with its fields' `#[serde(default)]`.**
   These are different code paths: a *missing* section uses `impl Default`, a
   *present but empty* section uses each field's serde default. They disagreed
   for `updates.mode` (`Some(Notify)` vs `None`), which made the effective
   update mode depend on whether the `[updates]` header happened to exist.
   Pinned by `empty_section_matches_missing_section`, which checks every
   section, so a new one inherits the coverage.
3. **Every field needs a serde default**, or a pruned file will not reload.
   Pinned by `empty_toml_parses_to_full_default`.
4. **Changing a default does not reach existing installs.** If the old value is
   already on disk it stays. When a default changes in a way that matters, add
   an entry to `migrate_superseded_defaults` — and only when the old value was
   the daemon's, never something a user could plausibly have chosen, because
   silently overriding a deliberate setting is worse than a stale default.
   The entries apply wherever the file is read, because `parse_config_file` is
   its one reader (until 2026-10-08 only the loader applied them, and the next
   dashboard save put the old value back — #242).
5. **Unknown keys warn, they do not fail.** `deny_unknown_fields` would refuse
   to start on a config mentioning a later release's key. `warn_unknown_keys_in`
   names the key and continues.

## `SharedState::release_request_state`

(2026-08-09) — clears the maps a
finished request leaves behind: `active_pipelines`, `active_traces`,
`request_holder_blacklist`, `peer_vram_commitments` and
`local_memory_refusals` (since then also `route_plan_overrides`,
`salvaged_replies` and `retained_activations`). They are keyed by request id and share one
lifetime. Five call sites removed all three by hand and the invariant was held
by three adjacent lines plus a comment asserting it — the shape this codebase
keeps getting caught by. Dropping one is silent and unbounded: `active_traces`
is the oracle behind `model_is_in_use`, so a stranded entry refuses to delete
that model for the rest of the daemon's life, and a stale blacklist entry keeps
barring a peer that was only meant to be skipped once.
It deliberately does NOT touch `active_count` or `queue_notify` — those belong
to the dispatch path that owns the slot, and must move together (§ Inference
Router Queue). `per_request_state_is_released_in_one_place` fails the build on
a new direct removal; `TraceGuard` is allowlisted because it registers a trace
for the split fast path and owns nothing else.

## Credits are DORMANT — nothing may publish or act on a balance

(2026-08-17).
`MIN_BALANCE_FOR_INFERENCE = 0` and `credit::priority::calculate_tier` returns
`DORMANT_TIER` regardless of its arguments, so no balance affects who is
served or how fast; the leaderboard neither ranks by credits nor publishes
them. The figure is self-minted — no credit has ever moved between nodes as
payment for work — so acting on it meant rationing the product by a number
nobody can stand behind. `credits_stay_dormant` in `tests/repo_consistency.rs`
fails the build if that changes, and it scans the WHOLE of `api/identity.rs`
rather than the lines that were fixed: the leaderboard's *self* entry is built
by different code from its peer entries, so the first fix left the node still
publishing its own (gotcha #317). **It also scans `frontend/js` for code that
reads a credit figure** (2026-08-30) — the backend half was checked and the
dashboard half was not, so an unreachable `sortKey === 'credits'` branch
survived the cleanup that removed every element rendering the balance. It
sorted on a field the peer payload has not carried for releases, so it read
`undefined` and nobody noticed; one restored column header would have had the
peer list ranking by a self-minted number with nothing to catch it. Comments
are excluded, because one of them documents precisely why nothing renders the
figure. Design and exit criteria in `docs/CREDITS_DESIGN.md`.

## Work done for others is shown to the owner (2026-12-24)

**What it replaced.** An operator on v0.3.358 saw memory in use and "Served forwards" rising and could not tell
what their computer was doing: which model, which part of it, for whom, how fast, since when, or whether it was
stuck (field report 2026-12-23, FUTURE_WORK #748). The counters said how MUCH and never WHAT, and restarted with
every update.

**One entry a request** in `state.metrics.work_for_others` (`daemon/state/work_for_others.rs`), written at the two
places every serving path already passes: `peer_work_begins` (an RAII value: however the path ends, the work is no
longer running) and `record_peer_serve`, whose `PeerServe` takes the job (`WorkAsked`) and how far it got (`Moved`) as
REQUIRED fields. A path that is counted is a path that shows. A picture read for another computer, which no serving
counter counts, shows through `a_picture_is_read_for_a_peer`.

**The figures.**
- A split's reply is measured in POSITIONS, never in steps or in the tokens a step carried: a round of guesses begins
  where the settled words end (`draft_tree_from` for a tree that flows, whose later rows stand past it, dead branches
  included), and guesses streamed ahead of their check are asked again from the refused one. So the count follows the
  LATEST step, down as well as up; the most ever seen counted refused guesses as words. The first reply step's position is
  also the prompt's exact length; a first segment's own count of prompt text is an estimate. A pass from position 0 reads,
  whatever its sequence number: a computer taking over mid-reply is sent the prompt and the reply so far.
- Speed is what came after the first reading over the time that took: idle time is never in it (vLLM's per-interval
  figure reads as a slow machine), and neither is the prompt.
- "Loading" ends with the worker's own word (`WorkerMsg::ModelLoadTimed` → `live_worker_has_loaded`), sent the moment the
  load returns (`model_worker::tell_of_loads`) and not after the reply it was for. Read off the worker's age, a reply led
  here said "loading" for 43 s where the load took 4.4 and the prompt the rest (two processor nodes, 2026-12-24).
- A quiet job WAITS after 2 s, is shown as over after 60 s and forgotten after 10 minutes; one that resumes within
  that is the same entry. The asker's own end message (`dispatch::end_request_here`, after its owner checks) ends it at
  once. It reads the same for a finished split and one cut short, so a split's part is never called "stopped".

**Bounded and kept.** Peers choose request ids: 128 live jobs, and the quietest goes first, never one at work. 50
finished ones, saved on the monitor tick and at shutdown only when changed (the `lifetime.rs` pattern).

**What a change must keep**: display only. Never a prompt, a reply or an address: the asker is the first 8 characters
of its node id and its country. `asked_by` of a chained part is what the chain says, so nothing may decide by it.
Pulled by the two panels while they are on screen, never on the stats tick. Tests: `state::work_for_others::tests`.

## A computer's give and take is counted first-hand (2026-11-04)

The peer list shows, per computer, how many whole requests this node ran for it
("You did for it") and how many it saw through for this node ("Did for you"),
and tags one this node has run 10 or more for with none back "Takes only".
Asked for so people can SEE a computer that uses the swarm without contributing.

**Why not the credit balance.** Every node mints its own (`docs/CREDITS_DESIGN.md`
§ 1); a freeloader's balance reads as high as anyone's, so showing it would hide
exactly the abuse it was asked to reveal — and § 6 forbids publishing it.

**Why first-hand only.** Each count is one this node observed on traffic the
network authenticated — the shape of BitTorrent's per-peer "Uploaded" /
"Downloaded" (libtorrent `peer_info::total_upload` / `total_download`) and of
tit-for-tat (Cohen 2003): nobody else's report enters it, so no third party can
inflate a count or blame anyone. That decided the one non-obvious line: a
CHAINED layer forward names its coordinator in cleartext the seal does not
authenticate (`requester_node_id`), so it is counted only where that name is the
sender (`layer_forward::asked_by_itself`) — the chain's first hop counts it,
later hops count nobody. Counted by the name, any peer could make any computer
look like it only takes. The demand count beside it keeps reading the name
(`requester_of`): there a forger only moves a number about models.

**Where it is written.** Inside the two choke points that already recorded the
same events — `note_request_served_for_a_peer` (a whole hand-off, a led split, a
peer split's first forward here) with `asked_by` a REQUIRED argument, and
`note_peer_completed_request` (a segment of a split led here, a whole hand-off).
Both take the request id, and the counter counts each (request, computer,
direction) once (`PeerExchange::first_count_of`, the last 1,024 remembered): a
whole hand-off is reported seen-through by `run_hand_off` AND by
`distributed_exec`'s success loop, a plan can name one computer twice, and a
peer re-planning a request sends its first forward again. Deduped in the
callers, the next path to report it would have counted twice.

**Bounded and kept.** `MAX_TABS` = 1024 computers; the least recently active one
makes room. Saved as one record (hex node id → tab) on the monitor tick and at
shutdown, only when changed — the `lifetime.rs` pattern — because an auto-update
restarts a node about once a day and a reset count would show every freeloader
as new. Tests: `a_restart_keeps_each_computers_tab`,
`the_least_recent_computer_makes_room`,
`one_request_counts_once_however_many_paths_report_it`,
`a_forward_goes_on_the_tab_of_the_computer_that_asked_for_itself`,
`the_peer_list_shows_what_each_computer_and_this_one_did_for_each_other`.

**What a change must keep**: display only (credits are dormant — nothing may
serve or refuse by a tab); only authenticated attribution; the "Takes only" tip
says the computer may be helping others, because only what passed between these
two is counted.

## A settle that cannot be written down has not happened

(2026-09-10). `credit::escrow` has three paths that change an escrow's status
and then move a balance — `release_escrow`, `refund_escrow`, `cleanup_expired`
— and **all three must leave the entry `Pending` and the balance untouched when
the status write fails.** Two of them did. `release_escrow` logged a warning and
reconciled anyway, which mints credits.

The mechanism is the restart. `EscrowManager::new` re-inserts every `Pending`
entry it finds in the `escrow` tree, so a settle whose status never reached the
disk comes back claimable; `cleanup_expired` then refunds the **full**
reservation at TTL with no caller involved at all. Measured on the replayed
counterexample: 500 in, 40 of real compute consumed, **560 out**.

Reported against v0.3.170 by a contributor who modelled the file in TLA+ and ran
TLC against it (issue #21). It is a good illustration of what model checking
finds and review does not: **the hazard was already understood twenty lines
below, in the same file, with a comment explaining it** — "if DB write fails,
revert status to prevent double-refund on restart" — and each path reads as
careful in isolation. Nothing about `release_escrow` looks wrong until you ask
what the *other* two do with the same failure. This is the codebase's
one-invariant-N-paths defect again (`.claude/rules/arch-state-and-config.md`), in the one
shape a reviewer cannot catch by reading the function in front of them.

The direction of the trade-off is fixed and is the one `create_escrow`'s own
`SEC:` comment already chose: **credits are lost-or-refunded, never
double-paid.** On a failed release the requester keeps the whole reservation and
the serving node is paid nothing — wrong, but wrong in the direction that cannot
inflate the supply. Do not "fix" that asymmetry by settling optimistically.

Pinned by three tests in `credit::escrow`, one per path, each verified by
planting the violation the test exists to catch (gotcha #413). They are only
possible because of `Database::set_write_failure`, below.

**The other 30 `Failed to persist` sites were swept and are not this class.**
The dangerous shape is narrow: a persisted record meaning *"this is still
owed"* left behind while memory proceeds as though it were settled, **and a
startup path that re-reads that record and acts on it**. Most of the rest are
settings that revert on restart, and their own warning says so. The three
credit-adjacent ones are all safe for reasons worth writing down rather than
re-deriving: `apply_credit_direct_noted` (the inference charge) reverts its own
in-memory mutation, so memory and disk agree that nothing happened;
`CreditLedger`'s periodic balance flush is a retry loop and the next tick
carries the same figure; and the pool credit-forward totals are running
statistics, so a failure under-counts a contribution rather than creating a
second claim on the same credits.

**From the rules file (moved 2026-10-02):**

`credit::escrow` has three paths that change an escrow's status and then move a
balance — `release_escrow`, `refund_escrow`, `cleanup_expired`. **All three
leave the entry `Pending` and the balance untouched when the status write
fails**, and return `Err`. Two of them did; `release_escrow` warned and
reconciled anyway, which mints credits — `EscrowManager::new` re-inserts every
`Pending` entry at startup, so the settled escrow comes back claimable and the
expiry sweep refunds the full reservation. 500 in, 40 consumed, 560 out.

The trade-off direction is fixed: **lost-or-refunded, never double-paid.**

`Database::set_write_failure(Some(tree))` is how a persist failure is caused in
a test, armed at `with_write_table`. It is scoped to a TREE deliberately —
failing every write hides this class of bug, because the balance move reverts
itself and the books come out even.

→ `docs/invariants/state-and-config.md`

## `Database::set_write_failure` — a persist failure you can actually cause

(2026-09-10). Several subsystems reason in comments about what happens when a
redb write fails, and until this existed **none of those reverts had ever been
executed**. They were argued for, reviewed, and never run; one of the three in
`credit::escrow` turned out not to be there at all.

The switch is armed at `Database::with_write_table`, the single write-transaction
site (`begin_write` appears exactly once in `storage/db.rs`), so no mutating
method can quietly keep working while another fails.

**It is scoped to a TREE, and that is the whole point rather than a
convenience.** The first version failed every write, and under it the escrow
double-pay *did not reproduce* — because the balance write failed too, and
`apply_credit_direct_noted` reverts its in-memory mutation when its persist
fails, so the books came out even. A blanket failure is a different experiment
from a partial one: the interesting case is a subsystem writing its own state
and then moving a balance, with only the first write failing. **An instrument
that makes the defect disappear is not a null result** — check what the
injection actually covers before reading "no minting" as "no bug".

`the_injected_write_failure_fires_on_one_tree_through_a_clone` pins the
instrument itself: the armed tree fails, a second tree keeps working, the write
really does not land, and the switch reaches a *clone* of the handle — which is
how every subsystem holds its `Database`.

## `SharedState::cfg()`

(2026-08-09) — the live config, and the single answer
to "what is this setting **now**". `state.config` is the boot-time snapshot:
correct for what is decided once at startup (listen addresses, data dir, how
the swarm was built), wrong for anything the Settings panel can change.
**Reading a user-settable value from `state.config` is the recurring bug this
ends**: the setting saves, answers `{"status":"ok"}`, shows its new value, and
the running daemon carries on with the old one. Measured on the released
v0.3.87 — `max_disk_mb` 50000 → 123456 still reported 50000; contribution →
Maximum left the storage target at 6250 MB.
`PUT /api/admin/config` stores the whole updated config here, so a new setting
is live with no extra wiring. The `OperationalParams` watch channel remains,
but ONLY to wake subsystems that must *react* rather than re-read — resizing
the router's concurrency, retiming the auto-manage interval. A value that is
merely read each tick needs nothing but `cfg()`.
**Do not add another per-setting mirror.** Four already existed
(`contribution_auto` from R121, `dashboard_trust_lan`, the two cross-pool
toggles) because each was bolted on when someone noticed one setting doing
nothing, which left the next one broken; `OperationalParams` meanwhile carried
five fields nothing consumed while documenting itself as hot-reloadable.
`user_settable_config_is_read_live_not_from_the_boot_snapshot` in
`tests/repo_consistency.rs` fails the build on a new frozen read. It checks
whole SECTIONS, not field names, because the frozen value is just as often
reached through a method — `config.resources.shard_upload_mbps(..)` never
mentions `max_bandwidth_mbps`, and that is how that one survived a first pass.
**Some things genuinely cannot follow live and the UI must say so** rather than
implying otherwise: libp2p connection limits are fixed when the swarm is built,
and CPU thread counts are handed to a worker as it spawns (recycling a live
worker would drop whatever it is answering). `settings.contribution_restart_note`
is where that is said.

## `SharedState::record_peer_serve`

(2026-08-09) — the single answer to "this
node did inference work for a peer", counting it AND billing for it. Reached
from exactly two places, the only two inbound paths that serve someone else:
`dispatch/layer_forward.rs` (one segment of a pipeline) and
`dispatch/remote_generate.rs` (the whole decode, the fast path).
**Do not count or bill serving at a call site**, and do not write
`requests_served_atomic`, `forwards_served_atomic` or `pending_credit_earn`
anywhere else — `serving_is_counted_and_paid_in_exactly_one_place` in
`tests/repo_consistency.rs` fails the build if you do.
**Why it is enforced rather than documented**: the previous helper,
`track_forward_participation`, had a doc comment saying exactly this and was
still called by only one of the two paths — the *less* travelled one. The fast
path is how a machine holding a whole model answers a peer, so in practice
most serving recorded nothing and earned nothing while the requester was still
debited (gotcha #279).
**The converse is equally load-bearing**: work the node does for ITSELF must
not come through here. The router's completion hook and the local-segment path
both used to bump these counters, and `pipeline/distributed.rs` used to credit
the node for its own segment, so a user whose only traffic was their own chat
was told they had served the swarm and was paid for it. The product promises
"earn credits by serving inference for others" and "inference across your own
devices is free"; both directions have to hold for that to be true.
Note that `release_escrow` transfers nothing to `to_node` despite recording it,
and `credit::transaction::create_transaction` has no production callers — so
this accumulator is the ONLY way a serving node is ever paid (gotcha #280).

## `config::InferenceConfig::claims_shard`

(2026-08-09) — the single answer to
"does this node claim shard N?", i.e. how `inference.shard_range` is read.
**Never read `shard_range` directly.** Five places asked the question with
their own copy of the comparison and THREE never asked at all: the startup
disk scan, the periodic rescan, and one manifest path. The rescan is the one
that mattered — startup applied the range correctly and then, minutes later,
the rescan found the remaining files still on disk and re-registered them, so
a node configured for shards 0-1 of a four-shard model came up serving
`layers=[0..12)` and was serving `[0..28)` on its own five minutes later.
The feature then fails twice over: the node stops being half of a split model
AND loads the whole thing into memory, which is the saving being asked for.
Silent — no error, no warning, and the config key parses.
**A new shard-registration path MUST call this**; that is the whole reason it
is a method on the config that owns the field rather than a free function
someone can forget. Verified on two machines: the restriction held for 10
minutes against the 4m47s it previously took to lose it, and a genuine
two-segment pipeline then answered correctly across both.

## `SharedState::local_fast_path_for` is the single answer to "may this request take the local split fast path?"

(2026-09-03, gotcha #443). Both
API surfaces used to compose it themselves (`has_complete_split_model &&
!should_offer_work_to_the_swarm`), and the fast path skips the router —
which is where `delegation_target` lives. On a node whose card is too
small the model is not REGISTERED (`scan.rs` refuses over the graphics
budget), so the fast path was skipped by accident and delegation looked
reachable; on a node with no card the model is always registered, the fast
path always won, and the #442 fix shipped in v0.3.150 was unreachable on
the very node it was for. The predicate now stands aside when
`serves_on_cpu` AND a connected peer exists; the scheduler then delegates
or assigns locally. A feature behind a gate is only as reachable as the
gate's callers: test it from the API, not from the function.



### The request's needs half (2026-10-19, gotcha #901)

The fast path is `ModelProcessPool::generate` — text in, text out. It reads no
image and loads no adapter. The pipeline's own fast paths already stood aside
for both (`request_disqualifies_fast_paths`), but this predicate is asked at the
API edge, BEFORE the request is built, and only the OpenAI surface checked
LoRA beside the call; nothing on either surface checked images. A picture sent
to a model held whole here was generated from its text alone, answered 200.
Found by the first real picture request through the Anthropic surface.

**`pipeline::FastPathNeeds` is a REQUIRED fourth argument**, built by
`FastPathNeeds::of(messages, lora_adapter)` — the same rule the pipeline uses,
so the two cannot drift. The admin listing passes `FastPathNeeds::NO_REQUEST`.
Test: `a_picture_or_an_adapter_keeps_a_request_off_the_fast_paths`.

### The override half (2026-09-17, gotcha #633)

The predicate now takes the request's `swarm_route` override as a **required**
argument. `pretend_local_holds: "none"` means "plan as if this node held none of
this model", and it answered `x-swarm-route: local`, `x-swarm-peers: 0` —
byte-identical to the same request without the block. The instruction was
parsed, validated (a mistyped value still returned a 400 naming the field) and
then dropped, because this predicate decides whether the request ever reaches
the router and **the router is the only reader of the override**.

Auto-manage converges nodes on holding whole models — that is its job — so the
knob was inert on precisely the machines it was written for. Its own module doc
names that convergence as the reason it exists.

**`override_keeps_whole_model(pretend, shard_count)` is the pure decision**, a
truth table beside `local_fast_path_allowed`: `None`/`Everything` keep the fast
path, `Nothing` refuses it, and a range keeps it only when it covers every shard
of the model. A range with **no manifest to size it against refuses**, because
it cannot be shown to cover the model and the caller explicitly asked this node
to hold less. `exclude_nodes` is deliberately NOT consulted — leaving a peer out
of the candidate set says nothing about what WE hold, and the fast path asks no
peer for anything.

Three callers, each of which must now say what it means: the two dispatch paths
pass the request's override, and `api::admin_models::listing` passes `None`
because a listing answers for the node rather than for a request.

**The generalisable half.** This is the third feature this fast path has eaten
— #187 (a predicate and a getter disagreeing about which split entry),
#443 (the #442 delegation fix unreachable because the fast path always won on a
processor-only node), and now this. The section above already ends with the
sentence that would have caught it: *a feature behind a gate is only as
reachable as the gate's callers: test it from the API, not from the function.*
**When adding anything request-scoped, enumerate every early return between the
API edge and the code that reads it.** Validating the field at the edge proves
nothing: a 400 on a mistyped value is exactly what a knob that is then discarded
also produces.

Verified from the API, not the function: on a node holding the model in full,
unchanged without the block and genuinely answered by another machine with it
(`route: distributed`, `peers: 1`, a real remote node id).
## Prompt privacy is read through one accessor, and the map is not it

(2026-09-11.) `SharedState::encrypted_pipeline_for` resolves three cases in
order: an explicit per-model choice, an explicit global `encrypted_pipeline`,
and `encrypted_pipeline_auto`, which switches privacy on wherever this node
holds both ends of a model. That third case was ON by default from 2026-07-27 to
2026-11-09, and was then how prompt privacy was normally in force at all; it is
off by default since, because holding a model's ends kept its middle from being
handed whole to a faster computer (#427).

`encrypted_pipeline_models` holds the FIRST case alone. Four sites re-derived
the setting from it, each implementing a different prefix of the precedence
rule, and every one of them under-reported privacy:

- **`auto_manage::prune`** — its skip read the map, so it protected models a
  user had toggled by hand and left unprotected exactly the models privacy was
  actually in force for. Pruning an END shard strands the setting: it stays on,
  nothing can satisfy it, and every request for that model then fails at
  pipeline assembly. A live node reached that state on 2026-08-09, and the
  investigation named `delete_shard` as the suspect — which was guarded, and
  which is why the entry stayed open with its own question unanswered. Prune had
  been reading the map since before auto-enable existed, so the guard was correct
  when written and was silently outgrown by the default changing underneath it.
- **`pipeline::distributed`** and **`pipeline::remote_generate`** — both did
  `map.get(..).unwrap_or(config.inference.encrypted_pipeline)`, i.e. cases 1 and
  2 without 3. The first decides whether to embed locally so a peer sees
  activations rather than token ids; the second decides whether a request may
  take the fast path that puts the RAW PROMPT on the wire to a peer. Both are
  defence in depth for the case they were mis-answering. No live leak is
  demonstrated — the scheduler reads the accessor and would not produce those
  shapes with privacy on — but that masking is a property of today's scheduler,
  not a guarantee, and two components disagreeing about one setting is the
  standing defect of this codebase.

What a change here must keep:

- `privacy_required_shards` is the shared rule for "which shards may not be
  removed", and BOTH `delete_shard` (refuses) and prune (skips) ask it.
- Prune keeps a second, broader hold for an EXPLICIT choice: every shard, not
  just the ends. Privacy needs only the ends, so this is not correctness —
  narrowing a protection a user deliberately asked for is a privacy-affecting
  change and does not belong in a fix for the automatic case.
  `privacy_holds_shard` states both holds in one pure function, tested directly.
- `prompt_privacy_is_never_re_derived_from_the_per_model_map` scans `src/` for
  READS of the map (writes are how tests set the explicit choice), allowing only
  `daemon/state` (owner) and `api/admin_models/lifecycle.rs` (the endpoints that
  deliberately expose the explicit value as distinct from the effective one).
  Its self-test plants the violation in the wrapped shape rustfmt produced,
  which is the form that went unnoticed; the guard was also verified by
  restoring the original prune code and watching it fail.

## A partial config update builds on the FILE, not on what the daemon remembers

**Rule:** `.claude/rules/arch-state-and-config.md` § "A partial config update
builds on the FILE, not on what the daemon remembers".

### What happened (fixed 2026-09-17)

`PUT /api/admin/config` rewrites the whole `config.toml`, so whatever it builds
on decides what survives. It built on `state.shared_state.cfg()` — the live
in-memory config — and never re-read the file.

Editing `config.toml` by hand while the daemon runs is the documented way to set
what the dashboard does not expose; `bootstrap_peers` is the usual one. The live
config does not learn about that edit until a
`POST /api/admin/config/reload`. So an operator who edited the file and then
changed any setting in the dashboard had the whole document rewritten from a
snapshot taken before their edit — the hand-written settings silently gone,
under a toast saying "Settings saved".

### Why this sat open, and why the reason was wrong

It was ranked as "a design question rather than a patch", on the grounds that a
correct read-modify-write "has to be reconciled with runtime changes made
through other endpoints".

**There are no other endpoints.** `SharedState::apply_live_config` has exactly
one production caller besides `reload_config`, and it is this same handler; the
remaining call sites are tests. So no runtime state lives outside the document,
the only way file and live config can diverge is a hand edit, and re-reading is
therefore strictly correct rather than a trade-off.

**The general lesson is the expensive part** (gotcha #631): an entry's stated
reason for being deferred is a claim to check, not a fact to inherit —
especially when the claim is "there are other callers", which is a grep.

### What a change must keep

- **A file that does not parse must NOT refuse the save.** The operator may be
  mid-edit, or it was already broken; losing the change they just made in the
  dashboard helps nobody. `base_for_partial_update` falls back to the live
  config and logs loudly enough to explain why a hand edit did not survive.
- **A second production writer of the live config breaks the argument above.**
  Adding one means this rule needs revisiting, not extending.
- **Consequence, and it is intended**: a hand edit now takes effect on the next
  dashboard save rather than waiting for a reload. Taking effect is strictly
  better than being destroyed.

### The reload never made the file live (fixed 2026-10-27)

The argument above assumed `reload_config` called `apply_live_config`. It never
did: since the live config was added (`fd9e6fff`, 2026-08-09) both reloads —
`POST /api/admin/config/reload` and SIGHUP — pushed only the five
`OperationalParams` to their subscribers. A hand-edited cap, contribution level
or any other setting stayed out of `cfg()` until the next dashboard save, while
the reload's reply listed the contribution and the caps as `applied` (read from
the unchanged `cfg()`). `changed` was also judged against the BOOT snapshot, so
every reload after the first edit said it changed. Found by the 2026-10-27
sweep reading the handler against its own doc comment.

Now **`SharedState::make_config_live`** is the one writer: it swaps the live
config (`apply_live_config`, which keeps the command-line facts) and wakes the
subsystems, and says whether ANY setting changed against the LIVE config — the
reload's `changed` and its log line. Until 2026-12-10 it compared only the five
`OperationalParams`, so a hand-added `[resources] max_ram_mb` on the LAN test node
was made live while SIGHUP logged "Config reloaded — no changes detected" (#558's
ring rig); the last step of `a_reload_makes_every_setting_in_the_file_live` changes
only `max_ram_mb` and asks for `changed: true`. **And the file is not the whole config (v0.3.338
pre-release review).** The start puts the command line and seven `SWARMLLM_*` variables above the file
(`load_or_create`), and settles an empty bootstrap list to the built-in anchors; a reload re-reads only the
file. So the whole-config comparison reported every reload on a node started with `--anchor` or
`SWARMLLM_LOGGING_LEVEL` (this machine's live node) as a change — and underneath, every save or reload had
always dropped those values from `cfg()`: harmless for the startup-only ones, not for
`network.bootstrap_peers`, which `bootstraps_from` (the cut-off's exemption) and the connection log read
live, nor for a pre-2026-07-21 file holding `bootstrap_peers = []`, which emptied it. Now `load_or_create`
records what it set as `config::StartOverrides` (`#[serde(skip)]`, carried on the boot snapshot), and
`apply_live_config` re-applies it, then `Config::settle_bootstrap_peers`, then the two process facts — the
start's own order. **`changed` compares FILE with FILE** (`Config::file_said`, the parsed file a config was made
from): the second review found two more values the start derives where the file is silent (the WSL2 NAT-mode network
defaults, a shard range kept in the database), each a false "changed" — re-deriving every one on a reload only to
report on it would miss the next. A live config with no file behind it (a test's) is judged on the stored config. Prior art: PostgreSQL keeps a
source per setting and a SIGHUP changes only what the file set; nginx re-applies its `-g` directives on
every reload. `a_reload_keeps_what_the_start_set_above_the_file` is red with each of the three parts
removed (the overrides, the settle, the comparison before the store), and with the file comparison removed. All three paths call it with the file (`config::read_config_file`, the
same `parse_config_file` as the save's base). `a_reload_makes_every_setting_in_the_file_live`
fails with the old handler (the cap stays 0, not 37). The argument above still
holds: the file is the only source either way.

**And it sets what a subsystem keeps outside `cfg()` (2026-10-28).** Two
settings act through a copy: the threads a worker spawns with
(`ModelProcessPool::set_cpu_threads` / `set_owner_prefill_threads` — the spawn
path cannot reach `SharedState`) and the switch `AutoShardManager` reads
(`models.auto_manage_enabled`). Both were set only in the dashboard save, from
the REQUEST — so the reload above, though it made the file live, reached
neither: its reply listed a hand-edited contribution level as applied while the
next worker kept the old threads, and `[auto_manage] enabled` changed `cfg()`
alone. The save had a fault of its own: it stored the requested switch, so on an
anchor (whose `apply_live_config` forces auto-manage off) a Settings toggle
turned auto-manage on, and a save whose disk write failed flipped it anyway.
Found by the v0.3.259 pre-release review reading the reload against the save.
Now `make_config_live` → `apply_what_subsystems_hold` sets both from the live
config it has just stored (after the command-line facts), and wakes the
auto-manage pass when the switch turns on or the metered rule changes; startup
derives the threads through the same `set_worker_threads_from`. Test
`a_config_made_live_sets_what_subsystems_keep_outside_it` (red with the call
removed). **A new copy of a setting outside `cfg()` is set there**, never in a
handler. The v0.3.282 review found a third: `inference.activation_compression`,
copied into the model process pool at startup only (`ModelProcessPool::set_activation_compression`),
so a saved change reached no model process until the node restarted; set there
now, it reaches every model process started after the save (a running one keeps
its own), and the test flips it (red with the line removed).
- The staging-and-rename half (a bare `std::fs::write` truncates first, and a
  crash mid-save left a file the daemon refuses to start on) was fixed earlier
  and is separate; keep both.

### The exception: how the process was started (2026-09-24, FUTURE_WORK #107)

"No runtime state lives outside the document" was false in one respect: the
command line. Config priority is CLI > env > file, and `run.rs` applies the
flags to the config before `SharedState` exists — so both the boot snapshot and
the first live config carry them, and the first save, rebuilt from a file that
cannot hold them, dropped them. Two were exposed, because they touch settings
the dashboard can switch: `--no-update-check` (which had done nothing at all
since v0.3.191, for a separate reason — gotcha #699) and `--anchor`, whose
`apply_anchor_mode` forces auto-manage and `contribution_auto` off. The
environment overrides were audited and all target startup-only settings.

**What changed**: `SharedState::apply_live_config` — the one writer — re-applies
both from the BOOT snapshot, which is the right source precisely because these
are facts about how the process started. Tests:
`a_settings_save_does_not_undo_the_no_update_check_flag` and
`a_settings_save_does_not_turn_an_anchor_back_into_a_model_host`, each red with
its re-apply removed. **A new command-line override of a live setting must be
added to `apply_live_config`**, or it lasts until the first click in Settings.

**From the rules file (moved 2026-10-02):**

`PUT /api/admin/config` rewrites the whole document from a base, so the base
decides what survives. `api::admin::base_for_partial_update` is that choice: the
parsed `config.toml` when it parses, the live config when it is missing or
broken — never a refusal, because a file someone is mid-edit must not cost them
the change they just made in the dashboard.

Building it from `cfg()` destroyed any hand edit made while the daemon ran, which
is the documented way to set what the dashboard does not expose
(`bootstrap_peers`). Re-reading is correct rather than a trade-off because
**the live config's one production writer, `SharedState::make_config_live`, is
called only with the file** (this handler, `reload_config`, SIGHUP; the reloads
never called it until 2026-10-27) — so no runtime state lives outside the document, and
the only way file and live config diverge is an edit worth keeping. A second
production writer would break that argument: add one and this rule needs
revisiting, not just extending.

**The one exception is how the PROCESS was started**, which no file holds:
command-line flags outrank the file, and a save rebuilt from the file drops
them — it would undo `--no-update-check` and turn `--anchor`'s forced-off
auto-manage back on (FUTURE_WORK #107). `apply_live_config`
re-applies both from the boot snapshot; **a new command-line override of a live
setting must be added there**. Every environment override targets a
startup-only setting today, so none is needed for them.

→ `docs/invariants/state-and-config.md`

## config.toml has ONE reader, and a setting's meaningful 0 is never floored

**Rule:** `.claude/rules/arch-state-and-config.md` § "config.toml has ONE reader,
and a setting's meaningful 0 is never floored".

### What happened (report #006, fixed 2026-10-08, FUTURE_WORK #242)

`PUT /api/admin/config` clamped `max_bandwidth_mbps` to `1..=100_000` since an
April sweep added the bounds. In August `0` became AUTOMATIC (10 / 50 Mbps / no
cap by contribution level) — and the floor turned every choice of it into a
1 Mbps cap on serving model parts. The Settings slider labels 0 "Unlimited",
steps by 10 and snaps a stored 1 back to 0, so the panel kept saying
"Unlimited" over a node seeding at 125 KB/s; the request answered `ok`. Before
v0.3.180 every save sent every field, so saving ANY setting did it. A user found
the cap "already set to 1" on 2026-09-11 and was told the setting covers only
model-part serving, which was true and missed this. The same floor hit
`auto_manage_max_storage_mb` (0 = a share of the disk) and `batch_timeout_ms`
(0 = at once).

### Why the repair needed a second fix

`migrate_superseded_defaults` exists for exactly this, a value the daemon wrote
that no person chose. But only the LOADER applied it. A dashboard save
(`base_for_partial_update`), a reload and `GET /api/admin/config` each parsed the
file with a bare `toml::from_str`, so the first save after a start put the
stranded value back into the live config and wrote it to disk again. Every
migration ever added had been undone by the next save. `parse_config_file` is
now the one reader. Its log lines fire once per process, because the settings
read re-parses on every poll.

### What a change must keep

- **A floor belongs only on a setting with no meaning at 0** (`max_concurrent_requests`,
  `max_batch_size`). Before clamping a field, read its doc comment for "0 =".
- **A value a defect stored is repaired only where no UI could produce it.**
  The slider cannot make 1, and 1 MB holds no model part. A deliberate 1 Mbps
  cap is lost, so the smallest honoured cap is 2. That trade is written in the
  book.
- `unknown_config_keys` is the one other parse, and it only round-trips the
  document to learn its schema.

From the rules file (moved 2026-11-29):

**`config::parse_config_file`** is the only parse of the document — loader, dashboard save, reload and the settings read — because it applies `migrate_superseded_defaults`; guard `the_config_file_is_read_through_one_parser`. **`api::admin::apply_numeric_limits`** keeps a 0 that means automatic / at once and enforces only ceilings (#242: "Unlimited" stored a 1 Mbps cap for six months).


## A platform predicate answers "what kernel is this", not "where am I running"

(2026-09-17, field report #003 against v0.3.182, gotcha #640.)

`config::network::is_wsl2()` reads `/proc/version` for "microsoft"/"wsl". A
container started by Docker Desktop's WSL2 backend inherits the host kernel's
version string **without inheriting the host's networking**, so the predicate is
true for an ordinary Linux container on Windows.

The mirrored-mode probe cannot rescue it either: inside a container namespace
there is no `wslinfo` binary and the interface layout is the container's own, so
`wsl_networking_is_mirrored()` always answers false there. Every containerised
node on Windows therefore took the pessimistic branch and had `listen_address`
forced to `127.0.0.1`, with QUIC, AutoNAT, DCUtR, UPnP and mDNS off.

**Why loopback is the damaging part.** Docker's `-p host:container` mapping
forwards to a listener on a non-loopback interface *inside* the container. Bound
to `127.0.0.1` the peer-to-peer port is published and unreachable. The node
dials out fine and looks healthy from the inside; what it loses is precisely the
NAT'd peers that needed the disabled features. The reporter's only symptom was
"my Docker node sees fewer peers than my Mac on the same account".

**What a change must keep:**

- **The decision stays a truth table.** `wsl_network_adaptation(is_wsl2,
  in_container, mirrored)` returns `None` / `Mirrored` / `NatSafeDefaults` and is
  asserted as one; the previous form asked three questions at the use site and a
  fourth condition had nowhere to go.
- **Detection strictness is set by the asymmetry.** A missed container leaves
  this bug; a container falsely detected on a real WSL2 shell undoes gotcha
  #161's mirrored-mode fix. So only signals a bare WSL2 shell cannot produce
  count — verified on this project's own WSL2 box: `/.dockerenv` absent,
  `/run/.containerenv` absent, `container` unset, `/proc/1/cgroup` =
  `0::/init.scope`.
- **Several signals, OR'd.** No single one survives every runtime and cgroup
  version; cgroup v2 inside a container can read a bare `0::/`, so the cgroup
  path cannot be the only signal.
- **`health::monitor::maybe_warn_wsl_firewall` is correct today by accident.**
  It gates Windows-firewall advice on `is_wsl2() && wsl_networking_is_mirrored()`,
  and the mirrored probe already fails in a container. If that probe ever learns
  another signal, that site needs the container exclusion too.

**Generalisable**: a predicate named for a PLATFORM answers "what kernel is
this", not "what environment am I in". Ask what else inherits the signal before
letting it choose settings.

**From the rules file (moved 2026-10-02):**

**`config::network::wsl_network_adaptation(is_wsl2, in_container, mirrored)` is the one
decision** about WSL2 network overrides, returning
`None` / `Mirrored` / `NatSafeDefaults` as a truth table rather than three
separate calls at the use site.

`is_wsl2()` reads `/proc/version`, so it is **true inside a Docker container on
Windows**, which inherits the host kernel's string and none of its networking.
That forced `listen_address = 127.0.0.1` on every containerised node — a
published container port cannot reach a loopback listener, so the node was
unreachable while looking healthy (report #003, gotcha #640). **This is the
SECOND time this predicate proved too broad**; gotcha #161 was the first.

`running_in_container()` ORs several signals because none survives every runtime
and cgroup version. Keep it strict: a missed container leaves the bug, but a
false positive on a real WSL2 shell undoes #161's fix. Before letting any
platform predicate choose settings, ask what else inherits its signal — a
container, a VM, a chroot, an emulator.

→ `docs/invariants/state-and-config.md`

## A node asked to stop does not restart into its update

**Rule:** `.claude/rules/arch-state-and-config.md` § "A node asked to stop does not
restart into its update".

### What happened (2026-10-14, FUTURE_WORK #271)

The release deploy stopped the live node at 03:11:02 while its own update check
was still downloading v0.3.237. The supervisor gives subsystems a 10 s grace
after the shutdown signal, so the update task was still running: the download
finished a second later, `install_and_restart` drained, applied the binary and
`exec`ed into it at 03:11:05. The stop had become a restart, and the deploy
script, having waited out the PID it signalled, started a second daemon that
found the database held (`Database already open`). Under systemd the same
`exec` keeps the stopped unit's process running until `TimeoutStopSec`
kills it mid-start.

### What a change must keep

The last check sits at the choke point: `update_restart::restart_into` asks
`SharedState`'s shutdown watch (the one `supervisor.rs` signals) and is the
only way into `exec_into`, which is private. The first fix put the check in
`install_and_restart` alone; the pre-release review of v0.3.238 found the
dashboard's Apply & Restart (`admin_providers.rs`) draining and `exec`ing with
no check — the "one invariant, N paths" shape, closed by moving the check
where neither path can skip it. Nothing awaits between that check and the
`exec`. `install_and_restart` still asks before the install is announced and
after the drain (which can take minutes), so a stopping node does not install
either. Stopping loses nothing: the staged download is reused at the next
start (`download_update`), and a binary already applied is simply what the
next start runs. Guards: `a_node_asked_to_stop_is_not_restarted_into_its_update`
(a missing binary, so a missing check shows as `Failed(NotFound)` rather than
an exec) and `a_node_asked_to_stop_does_not_install_and_restart_into_its_update`
(fails with the checks removed: `["installing", "install_failed"]`).

### A restart that fails leaves the process whole (2026-12-29, FUTURE_WORK #807)

**Seen.** A whole run of the unit tests died of a memory fault in the C library's `getenv`, on a thread that only looked something up. Of the nine
tests still running, two restarted on purpose into a binary that is not there.

**Cause.** std's `CommandExt::exec` changes the process before it knows whether it will succeed (`sys/process/unix/unix.rs`, Rust 1.101). It points
`environ` at the new variable list and frees that list when the exec fails, so a thread walking it reads freed memory. It also sets `SIGPIPE` to
its default and leaves it there. Shown apart from the node: three threads calling `getenv` beside failing execs crashed within 10 s in two runs of
two, at the same instruction as the test run; with `execve` called directly, 640,000-680,000 failing execs in each of two runs and no crash.

**For a user** it is the update that could not start its new version: the node says so and is meant to run on. It could crash at that moment, or
end without a word at its next write to a pipe nobody reads any more — a model worker's that had just stopped.

**The rule.** `update_restart::become_the` builds the lists first and calls `execve`; on failure nothing of the process has changed. `clippy.toml`
refuses `CommandExt::exec`. Tests `a_restart_that_fails_leaves_this_process_as_it_was` (red with std's exec) and
`a_restart_becomes_the_program_with_its_arguments_and_variables`. Prior art: Go's `syscall.Exec` hands its variables straight to `execve`.

### The drain counts work in flight, never a model's serving record (2026-11-08)

`update_restart::drain` waited for `state.serving_models` to empty. That map is
permanent by design — prune reads its `last_served_at` to know a model was used
— so a node that had ever served a peer never drained: every update waited the
full `DRAIN_TIMEOUT` (600 s) and logged `drained_cleanly=false`. A field report
(2026-11-08, v0.3.275 and v0.3.278) showed it on both updates, `serving=1` and
`serving=7`, with nothing in flight. The drain now asks
`SharedState::active_inference_load()` — the requests running now, the same
figure admission reads — beside `active_pipelines`. Prior art: Envoy's drain
and Kubernetes' pre-stop hooks count active requests and connections, never a
history. Test: `a_model_served_earlier_does_not_hold_an_update` (paused time:
a dropped `ServingGuard` leaves its entry and the drain returns at once; a live
one holds it to the timeout) — it fails with the old count.

The in-flight count alone is too narrow for a split (pre-release review,
2026-11-09): a peer's split reply runs one forward here per word, its
`ServingGuard` lives for that forward only (`handle_layer_forward`), and
between two forwards — the coordinator's own layers, the round trip — nothing
is in flight. A drain polling every 2 s returned in that gap and the restart cut
the reply's segment. The drain now also asks the pool's single answer to "is
this worker in use" (`models_with_inflight_requests` → `WorkerHandle::in_use`:
a conversation that sent a forward within `CONVERSATION_GAP_SECS`). A reply
nobody releases stops counting after the gap, so the bound is unchanged.
Envoy's HTTP/2 drain is the same rule: an open stream counts between its frames.
Test: `a_peers_reply_between_two_forwards_holds_an_update` (a held conversation,
`active_inference_load() == 0`, the drain holds to the window; released, it
returns).

### The drain stops new work for other computers first (2026-11-12, #444)

The drain only WAITED: for up to `DRAIN_TIMEOUT` (600 s) it polled the work in
flight while admission ran as usual, and peers learned the node was going only
when `restart_into` closed its connections in the last ~3 s. A node other
computers kept busy took new work all through the wait, never reached zero, and
its restart cut what it was running (field report 2026-11-12, the AU tester's
node; most of its "restarted with requests in flight" entries were the pre-.279
false flag above, this was the residual).

Now the drain stops admission before it waits. `update_restart::drain` takes a
`DrainHold` at its start (`state.events.update_drain`, a COUNT: the dashboard's
Apply & Restart and the automatic install can overlap, and the first to end must
not lift the other's hold), and `SharedState::peer_work_hold_now` — the one
answer every dispatch admission and prompt admission already takes — answers
`PeerWorkHold::Updating`: a peer's new request is refused out loud
(`update_refusal`, `ServiceUnavailable`: the coordinator bars this node for the
request and re-plans, no penalty), the next step of work already running is
served. The capability's `can_serve_inference` now reads the same predicate
(it read the metered and heat holds one by one), and the drain's start wakes the
health monitor (`UpdateDrain::started`, a `Notify`'s single permit) to broadcast
at once rather than at its next 30 s round.

The hold lives in the drain's result, `Drained`, which `restart_into` takes as a
REQUIRED argument: a restart without a drain cannot be written, and the caller
keeps the hold up to the exec. Dropped — the install failed, the exec failed,
the stop was asked — the node takes work again (said in the log unless a stop
was asked). Precedence: a heat hold that stops running work first (an update's
answer would let a split's next steps through), then the update, then the
metered connection, then a soft heat hold.

Prior art: Kubernetes marks a terminating pod not-ready, so it leaves the
Service's endpoints, before `terminationGracePeriodSeconds` runs; Envoy fails
its health check (`/healthcheck/fail`) before `--drain-time-s`. Both stop
admission, then wait — a drain that only waits is the gap they close. Their
known trap, endpoints learning the change late, is why the capability goes out
at the drain's start. Tests: `an_update_takes_no_new_work_from_other_computers_while_it_drains`
(paused time: the hold from the start, the monitor woken, a running request
finishing the drain, the hold kept until the result drops, a second drain
keeping it; red with the hold not taken), the dispatch tables
`a_held_back_node_refuses_new_work_and_lets_running_work_finish` and
`a_prompt_piece_starts_a_request_and_a_streamed_check_continues_one`, and
`a_hold_that_stops_running_work_is_never_hidden_by_a_metered_connection`.

From the rules file (moved 2026-11-29):

**`update_restart::restart_into(state, exe, &drained)`** is the only way to restart into an update (`exec_into` is private) and refuses once `SharedState::shutdown` has been asked: a stop that lands while an update downloads, drains or installs — inside the supervisor's 10 s grace too — must not become a restart. Both restart paths (the automatic install, the dashboard's Apply & Restart) go through it; `install_and_restart` also asks before installing and after the drain. Guards `a_node_asked_to_stop_is_not_restarted_into_its_update`, `a_node_asked_to_stop_does_not_install_and_restart_into_its_update`. **It closes every connection before the exec** (2026-11-05, #407): `state.events.close_before_restart` (`CloseBeforeRestart`) is asked ONLY by `restart_into` and answered ONLY by the network manager's loop (`close_every_connection`), at most `CLOSE_BEFORE_RESTART_WAIT`; the stop is asked again after it. Tests `a_restart_closes_every_connection_before_it_execs`, `a_stop_asked_while_connections_close_is_not_a_restart`. **The drain before it counts work IN FLIGHT** (`SharedState::active_inference_load` beside `active_pipelines`), never `serving_models`, whose entries are permanent (prune's `last_served_at`): every update of a node that had served a peer waited the whole 600 s (field report 2026-11-08); test `a_model_served_earlier_does_not_hold_an_update`. **And a reply held between two forwards** (`ModelProcessPool::models_with_inflight_requests` → `WorkerHandle::in_use`): a peer's split reply has nothing in flight here between its words, and the in-flight count alone restarted mid-reply; test `a_peers_reply_between_two_forwards_holds_an_update`. **And it stops ADMISSION first** (2026-11-12, #444): from its start `peer_work_hold_now` answers `PeerWorkHold::Updating` — a peer's new request refused out loud, running work served, the capability withdrawn and broadcast at once (`UpdateDrain::started`) — until the drain's `Drained` drops; `restart_into` REQUIRES it, so no restart skips the drain or lets new work in before the exec, and a restart that never comes gives the work back. Test `an_update_takes_no_new_work_from_other_computers_while_it_drains`. → `docs/invariants/state-and-config.md` § "The drain stops new work for other computers first"


## A run says how it ended, and the next one tells the swarm (2026-12-29, FUTURE_WORK #815)

**Rule.** `daemon::state::last_run` keeps one record in redb: that this run began, that it still goes, how it ends. An end
is written the moment it is known: by the supervisor BEFORE it drains (whoever stops a program may not wait for the drain), and
by `restart_into` before the exec, which nothing survives. The next run reads it. Nothing written means nobody asked:
`killed`, or `machine_restarted` where the computer has started again since (Linux's boot id, elsewhere the start time).
For a day after an unasked end it goes out as `NodeCapability::last_run`, and is in `/api/admin/peers`,
`examples/fleet_report.py` and the diagnostics report.

**What it replaces.** On 2026-12-29 two of our nodes lost and regained one computer 62 times in 55 minutes, its uptime starting
over each time. Its kernel, a failing subsystem, a watchdog and a rebooting machine all looked alike from here. The time of
the first one fitted a change of ours; the rest did not, and nothing could be proven without a log nobody here can open.

**What a change must keep:**
- *Nothing is refused, switched off or priced by it.* A kill by hand and a power cut look like a crash (Chromium's clean-exit flag has the
  same trap). It is shown, and one thing acts on it, which costs a second where it was wrong: the early look below.
- *The exit status says it too*: `supervisor::run` returns what failed and `Daemon::run` ends in an error, so the process exits with 1. Our
  systemd units say `Restart=on-failure`; until 2026-12-29 a node whose API could not bind its port, or whose network task ended, exited
  with 0 and stayed down.
- *What a system calls a stop is a stop* (`daemon::stop_signals`, the one listener). On Windows that is Ctrl+C, a closed window
  (`CTRL_CLOSE_EVENT`) and the end of the session, which a console program that has loaded `user32.dll` (ours has, through `shell32`) is told
  only through a window: it keeps one that is never shown, top level, since a message-only window gets no broadcast. Until 2026-12-29 the
  documented way to stop SwarmLLM on Windows, closing its window, ended it within 234 ms: no peer was told, and the next start told the swarm
  `killed`. Windows ends the program 5 s after either, so a stop of that kind drains for 3 s, not 10.
- *A restart that failed is not an end*: `note_run_goes_on`. Test `a_restart_that_failed_is_not_how_the_run_ended`.
- *It does not grow with a loop*: 200 ends at most, a day long. *A long run writes seldom*: after a tenth of its age, hourly at
  most, ~250 writes in ten days.
- *A word, never a text*: a peer's is held to 40 letters (`keep_last_run_bounded`).
- *A program that dies as it starts can still be replaced* (`looks_for_an_update_first`, `UpdateChecker::look_before_the_start`). A look comes
  30 s into a run and then has to fetch the file, so a release that died sooner would have kept every computer that updates by itself on it
  until its owner downloaded another by hand. After a run that ended unasked within 120 s, the next start looks BEFORE anything else runs,
  and where there is a newer version, fetches it, checks its signature as ever and starts that. At most once in ten minutes, a time kept
  across restarts: GitHub answers an address 60 times an hour, and a ten-second loop starts 360 times. Only where updates install by themselves.
  Never back to the version before, which stays on the disk: it may not read what the newer one wrote.
  Measured 2026-12-29 (`earlylook.sh`, the real release from GitHub): a build calling itself 0.3.366, killed a second after it was up, was
  0.3.367 and up 14 s after its next start; with nothing newer the look costs 1 s; the start after that did not look.

Prior art: expo-updates looks for a newer version after a crash at launch, before anything else, and goes back to an older one only last,
with the warning that this is unsafe once data has moved on; WLED counts its crashes before it reads its settings; Chromium keeps a clean-exit flag and a streak of crashes; Firefox's `DriverCrashGuard` writes a mark, flushed, before a
risky step and takes a leftover for a crash; systemd names an end by `Result` (`exit-code`, `signal`, `oom-kill`, `watchdog`) and counts
`NRestarts`, for whoever is at the machine. Tests: `daemon::state::last_run::tests`,
`how_the_daemon_ends_is_written_for_the_next_run`, `the_look_before_a_start_is_made_only_where_updates_install_themselves`, `how_the_last_run_ended_is_kept_as_a_word_only`.

## Starting with the computer is an entry in the owner's system, made on their word (2026-12-29, FUTURE_WORK #797)

**Rule.** `config::start_at_login` is the only writer of the entry by which a system starts SwarmLLM when its owner signs in: a
LaunchAgent on a Mac, the registry's `Run` value on Windows, an autostart file on a Linux desktop. Off until the owner turns it on in
Settings.

Until then a computer left the swarm at every restart until somebody opened the program again; only a Linux package had a service.

**What a change must keep**
- *Only the computer itself switches it.* `api::admin::update_config` does, after `is_this_machine`, as for installing an update; never
  `save_and_apply_config_update`, through which a pool's owner changes ANOTHER computer's settings (`DeviceSettingsChange` refuses the
  key too). Tests `starting_with_the_computer_is_not_switched_from_another_one`, `only_the_listed_settings_can_be_changed_from_another_computer`.
- *Turning it on starts nothing, off ends nothing.* `launchctl bootstrap` would start a second node beside the running one, `bootout`
  would end the node being asked. The file alone is read at the next sign-in. `RunAtLoad`, never `KeepAlive`: it would undo a stop.
- *Only a change of the switch touches the entry* (`is_a_change`). The page sends only what changed, but `PUT` takes a whole form from anyone:
  "off" said again must not delete an entry its owner had only switched off in Task Manager, nor "on" write a working one again for however
  this run began.
- *What a line cannot say is refused* (`is_plain_text`): a name that is not text would be written as another one, a line break ends the line.
- *Never made again.* An entry that is gone was removed by its owner (Ollama guards against the same). A start only FOLLOWS one: where it
  names a program that no longer exists and is otherwise word for word what this node would write, it is made to name this one.
- *"The file is there" is not "it will start".* Task Manager keeps its own switch beside the entry (`StartupApproved\Run`: the first
  byte is odd where it is off), a Linux desktop writes `Hidden=true` into it. A Mac's Login Items switch is not read: no plain program can.
- *It starts the node that was running*: the same arguments, the folder in `--at-login=<folder>` where that is not the program's own
  (the `Run` key starts a program in a folder of Windows' choosing), and a data folder that only `SWARMLLM_NODE_DATA_DIR` named, or the
  next sign-in would begin another node. Other variables of a shell are NOT carried.
- *Windows starts nothing past 260 characters* and says nothing: refused when it is turned on (`fits_the_run_key`).
- *No page is opened and nothing is hidden*: `started_at_login` counts as "nobody started it" (`dashboard_on_start`), and a second
  start ends quietly. On Windows the window opens in the task bar: the security page promises that the program never hides.
- *No `schtasks`, no PowerShell*: virus scanners report a program that makes itself start through them; an entry written in-process
  passed (`Behavior:Win32/Persistence.A!ml`, two projects' reports).

**Asked once, unticked, in the first-run welcome** (`setup.offerToStart`), and in Settings. Not a hint and not a reminder: the welcome already asks
what the computer gives, and Apple's guidelines allow no start at login without consent. It goes in a request of its own, so that a system that
refuses the entry does not keep a first-time user from finishing; a language change halfway (`redraw`) does not ask the node again, which would
undo the tick.

An owner whose setup is older than the question gets it once, on the Dashboard (`setup.askAboutStart`): only where this browser finished a setup, the
node says it is OFF, and nothing was answered yet (`START_ASKED_KEY`). A tick, a dismissal, a finished welcome or a saved Settings form
(`markDone`) answers it for good. A refused tick unticks itself and leaves the card.

**Seen working** (2026-12-29), nowhere by a real sign-out and back in: on Windows 11 the entry's own command line, started in System32 as the shell
starts it; on Linux the autostart file, launched by GLib; on a Mac launchd loading the entry (GitHub's runner: started, no page, the open-files
limit raised, not restarted after a stop, removed).

**Not offered** (`is_offered`) to an anchor, in a container, under WSL, for a Linux package (its service does it) or without a desktop;
an entry that is there can always be switched off.

## Single-source-of-truth helpers — SharedState, live config and credits

Each names the ONE place a decision is made. A second implementation of any of
them is this codebase's most-repeated defect — see `.claude/rules/architecture.md`
§ "One invariant, N paths". **Read the topic file before changing one.**

Full evidence: `docs/invariants/state-and-config.md`

- **`SharedState::release_request_state`** — clears the maps a finished request leaves behind: `active_pipelines`, `active_traces`, `request_holder_blacklist`, `peer_vram_commitments`, `local_memory_refusals`, `route_plan_overrides`, `salvaged_replies` and `retained_activations` — keyed by request id, sharing one lifetime. Deliberately does NOT touch `active_count` or `queue_notify`.
- **Credits are DORMANT — nothing may publish or act on a balance** — `MIN_BALANCE_FOR_INFERENCE = 0` and `calculate_tier` returns `DORMANT_TIER` whatever it is given, so no balance affects who is served or how fast, and the leaderboard neither ranks by credits nor publishes them.
- **`SharedState::cfg()`** — the live config, and the single answer to "what is this setting **now**".
- **`SharedState::record_peer_serve`** — the single answer to "this node did inference work for a peer", counting it AND billing for it.
- **`config::InferenceConfig::claims_shard`** — the single answer to "does this node claim shard N?", i.e. how `inference.shard_range` is read. **Never read `shard_range` directly.**
- **`SharedState::local_executor_serves(&request)` is the single answer to "may the singleton executor (a whole GGUF) answer this request?"** — it holds THIS model, and the request names no LoRA adapter (it applies none). It takes the REQUEST: as `(model_id)` it could not see the adapter, and three gates (`execute_batch` — every request, not the first — `PipelineExecutor::execute`, `execute_request`) answered LoRA requests from the base model, the last one any model from the resident one (gotcha #711). Guard: `the_singleton_executor_is_handed_a_request_only_through_one_predicate`.
- **`SharedState::local_fast_path_for` is the single answer to "may this request take the local split fast path?"** — both API surfaces used to compose it themselves (`has_complete_split_model && !should_offer_work_to_the_swarm`), and the fast path skips the router — which is where `delegation_target` lives. **It takes the request's `swarm_route` override as a REQUIRED argument**, because it decides whether the request ever reaches the router and the router is the only reader of that override: without it the knob was inert on every node holding a whole model, which auto-manage deliberately converges nodes on being (gotcha #633). The two dispatch callers pass what the caller asked for; the admin LISTING passes `None`, because a listing answers for the node and not for a request. `override_keeps_whole_model` is the pure decision, a truth table beside `local_fast_path_allowed`. **This fast path has now eaten a feature three times** (#187, #443, #633) — when adding anything request-scoped, grep for every early return between the API edge and the code that reads it.

## SharedState fields — the full per-field notes (moved 2026-10-02)

- `state.models.foreign_wishlist` — R130. `DashMap<(NodeId, ModelId), (score_0_100, received_at_ms)>`; capped at `MAX_FOREIGN_WISHLIST_ENTRIES = 10_000` with oldest-first eviction, 2h freshness window enforced on read. Written by `apply_wishlist_announcement` on inbound `SwarmMessage::WishlistAnnouncement`; read by `compute_wishlist` for the 0..10 cross-pool demand boost.
- `state.models.quant_recommendations` — R133. `ArcSwap<QuantRecommendations>`; refreshed via `crate::model::auto_manage::quant::refresh_quant_recommendations(state)` on every auto-manage tick AND on every WS stats build. Read by `GET /api/admin/quant-recommendations` and the swarm-tab tips tile.
- `state.models.shard_download_claims` — the shards a download task is WRITING right now, one RAII `ShardDownloadClaim` each, taken by `claim_shard_download` and released only by dropping it. `is_shard_in_progress` reads it; `shard_marked_in_progress` is the map-only sibling for a caller that already holds the claim. **Exclusion between writers must not rest on `acquisition_progress`** — that is a progress structure with several writers and a timer-driven deleter, and coupling the guard to it has failed in the field twice. → `docs/invariants/network.md`
- `state.models.shard_download_backoff` — external report 2026-07-23. `DashMap<ShardId, ShardDownloadBackoff { fail_count, retry_after: Instant }>`. Exponential per-shard download cooldown (30→60→120→240→300s cap, via the pure `shard_backoff_delay_secs`). Recorded via `record_shard_download_failure` at every terminal *transient* download-failure site (HF `download_shard` error + GGUF-probe failure in `model/auto_manage/download.rs`, P2P give-up-with-no-HF-source in `network/manager/shard_transfer.rs`, and stall-reconciliation in `health/monitor.rs::cleanup_acquisition_progress`). Checked by `shard_in_backoff` in `scoring.rs::gather_candidates` (skips the shard while cooling down). Cleared via `clear_shard_download_backoff` on success (HF success arm + P2P completion in `requests.rs`). Distinct from `shard_p2p_failed`, which only *forces* the HF path without throttling re-selection — the two solve different problems and a new failure site should touch whichever it needs. Do NOT record backoff on the P2P→HF fallback branch: that path wants an *immediate* HF retry. Entries self-evict from `shard_in_backoff` once idle past `SHARD_BACKOFF_FORGET_SECS` (1h), so the map stays bounded without a dedicated sweep.
- `state.models.manifest_heard` — 2026-09-23, re-keyed 2026-09-25. `DashMap<(ModelId, [u8; 32]), Instant>`: every manifest VERSION the WHOLE SWARM was gossiped in the window, and when. **Per version, not per model** — holding only the last hash per model made holders that disagree about a part (#61) each forget their own version the moment the other's arrived, so both re-announced every round (~90% of manifest gossip, measured 2026-09-25). Written only by `note_manifest_heard` — from the dispatcher's `ModelManifest` arm AFTER `verify_hash_strict`, and from `HealthMonitor::broadcast_manifests` for our own broadcast. **It takes the `MessageTransport` as a required argument and ignores `Direct`**: a point-to-point catch-up reached this node alone, and counting it would let reconnects keep every holder of a model quiet. Read only by `manifest_heard_within` (exact hash, inside a window), which is Trickle's suppression test (RFC 6206); swept each broadcast round by `forget_manifests_heard_before`, so it holds at most one window's worth. → `docs/invariants/network.md` § "The repetition, not the size"
- `state.models.hf_sources` / `origin_claims` / `canonical_builds` / `origin_refusals` / `canonical_holding` — 2026-10-02 (#151, v0.3.221). One upload per model id (`model::canonical`). `origin_claims` = every upload heard of, best-first, bounded; `canonical_builds` = the verified choice (persisted, tree `canonical_builds`, restored in `SharedState::new` BEFORE anything reads `hf_sources`, which it overrides); `origin_refusals` = uploads HuggingFace would not serve, with a retry time; `canonical_holding` = what this node's copy is against the choice (`Holding`), read by the listing and the acquisition gate. ⛔ **`hf_sources` is written ONLY by `SharedState::write_hf_source`** (behind `note_origin_claim` / `adopt_canonical_build`) and the startup restore — guard `a_models_source_is_written_only_through_the_canonical_choice`; a header is fetched only by `fetch_model_header` — guard `a_models_header_is_fetched_only_from_the_upload_its_parts_are`. Every download path asks `canonical_allows_acquisition`. → `docs/invariants/network.md` § "One upload per model id"
- `state.metrics.peer_outliers` — 2026-10-02. `PeerOutliers`: per-(peer, model) consecutive failures and ejection (Envoy-style). Fed ONLY by `record_peer_delivery` (model a required `Option` argument) and reset by `note_peer_completed_request`; read by the scheduler's `gather_candidates`, which still admits an ejected peer for a part nobody else holds. → `docs/invariants/scheduling.md` § "A peer that fails a model on every request"
- `state.models.auto_model` — 2026-09-26 (#120). `parking_lot::Mutex<Option<ModelId>>`: the model `auto` last resolved to. Read and written ONLY by `api::openai::resolver::auto_model_for`, which keeps answering with it while it is still servable, so a conversation on `auto` stays on one model. **Never make `auto` read `loaded_model_info` again** — the shard scan overwrites it with every model it registers, partial holdings included.
- `state.models.removed_by_user` — 2026-08-21 (gotcha #360). `DashMap<ShardId, bool>`, persisted in DB tree `removed_shards`, loaded in `SharedState::new` like `locked_shards`. A shard the USER deleted (`delete_shard`, `delete_model` — every manifest shard) is an instruction, not a gap: `gather_candidates` skips it unless `in_configured_range || pinned_to_us`; an explicit request clears it (`hf_download_shards` for the named shards, `download_shard`, `pool_add_pin` naming this node). Helpers live in `daemon/state/removed_shards.rs` (`mark_shard_removed_by_user`, `shard_removed_by_user`, `clear_shard_removed_by_user`, `clear_removed_by_user_for_model`); the shard listing emits `removed_by_user` (only when not local) and the dashboard shows a "Removed" badge. Never write the map or the tree directly.
- `state.models.disputed_shards` — shards this node HOLDS whose bytes disagree with the swarm's hash and which are KEPT and served anyway, because that hash has no origin backing (`ModelRegistry::mismatch_policy`). Written and cleared only by `SharedState::note_shard_disputed` / `clear_shard_dispute`, from the **three** paths that compute `mismatch_policy` and can land on `KeepBytes`: the startup verification sweep, the auto-manage rescan, and the pending-verification drain (`auto_manage::manager::verify_pending_shards` — silent until 2026-09-14, and the path a PEER-PROVISIONED node actually reaches, so the report read `0` while the warning fired twice). All three clear on a later successful verify, which is the only thing that settles a dispute, and all three clear on EVERY success rather than only where a dispute is known — a clear that has to be predicted is a clear that gets forgotten. Passing `KeepBytes` as a CONSTANT to ask whether a file is already on disk is a question, not an acceptance, and records nothing. Guard: `every_path_that_keeps_disagreeing_bytes_records_the_dispute`. **Deliberately NOT `shards_needing_repair`** — that set's drain clears any mark whose file is on disk, which is every shard on this path. It exists so the disagreement is countable from OUTSIDE the log: the diagnostics report prints the section even at zero, because a pasted report saying `0` is a measurement and one that says nothing is not. **Read it through `SharedState::disputed_shards_now`, which self-evicts entries whose file has gone** — a dispute also ends when the shard is deleted or pruned, and those three call sites do not know about the set; a phantom would corrupt the very figure the set exists to measure. → `docs/invariants/network.md`
- `state.credits.foreign_pool_catalog` — R134. `DashMap<(PoolId, ModelId), received_at_ms>`; capped at 5000 with oldest-first eviction, 2h freshness window. Written by inbound `SwarmMessage::PoolModelAvailability` handler. Read by `GET /api/admin/foreign-pool-catalog` and by `pool::scope::cross_pool_extras` (R134.7) when `pool.allow_cross_pool_inference` AND `private_mode` are both on.
- `state.local_memory_refusals` — 2026-09-07. `DashSet<Uuid>` on the ROOT
  SharedState, beside `request_holder_blacklist` and released by
  `release_request_state` with it. Written ONLY by
  `note_local_memory_refusal`, read only by
  `local_memory_refused_for_request`. It is the re-plan's queueing hint — see
  "A re-plan is warranted by a changed fact, never by a failed attempt".
- `state.encrypted_pipeline_models` — **never read directly.**
  `SharedState::encrypted_pipeline_for` is the single answer to "is prompt
  privacy on for this model"; the map holds only the EXPLICIT per-model toggle
  and misses both automatic cases, one of which
  (`encrypted_pipeline_auto`, wherever the node holds both ends — ON by
  default from 2026-07-27 to 2026-11-09, off since) switches privacy on with no
  per-model choice. Use
  `privacy_explicitly_enabled_for` only where a DELIBERATE user choice is the
  question. `prompt_privacy_is_never_re_derived_from_the_per_model_map` in
  `tests/repo_consistency.rs` fails the build on a direct read.
- `state.region_demand` / `state.local_region_demand` — 2026-09-21. TWO maps, and the split IS the fix. `region_demand` is the MERGED view `(model, region) → rate`, written by the inbound `ModelDemandGossip` handler as well as locally, and read by auto-manage scoring, pruning and the wishlist, which all want the whole picture. `local_region_demand` is `model → rate` for THIS node's own region — the EMA of `models.model_request_counts`, maintained by `auto_manage::manager::decay_request_counts`, whose `old` value comes from this map so a same-region peer's gossip cannot inflate the figure we then publish as our own measurement. ⚠ **Only the local map may be GOSSIPED.** Publishing the merged one re-originated every peer's demand under this node's id every 30 s, refreshing the timestamps the staleness check relies on so entries could never age out — a node that had served zero requests published ~93 demand messages per tick about other people's traffic. The two have different key types, so the wrong one no longer compiles at the publish site, and `the_demand_we_gossip_is_the_demand_we_measured` guards the rest of the file. **GossipSub already propagates the originator's message; re-originating is not what makes it travel.** → `docs/invariants/network.md` § "Gossip volume"
- `state.metrics.gossip`'s per-topic MESSAGE counts (`GossipTopicTotals`; this entry named a field `inference_counts` until 2026-10-02, which never existed) — the per-topic MESSAGE counts (`published`, `sent`, `recv`, `recv_unfiltered`) are parsed beside the byte counters, because bytes alone cannot say whether a topic is expensive from size, frequency or duplication. `published` vs `sent` separates speaking from relaying; `recv_unfiltered` vs `recv` is the duplicate factor. ⚠ **`sent` counts ATTEMPTS, once per recipient** — `msg_sent` runs before the queue that can refuse the message — so a topic's `sent_bytes` may legitimately exceed `BandwidthMeter`'s total and **`sum(parts) <= whole` must not be asserted**. The three `*_messages_dropped_per_topic` families (queue expiry) and `GossipMeter::send_failures` (queue full, from `gossipsub::Event::SlowPeer`, which no metric covers) are what make the gap readable. Gotcha #674.
- `state.metrics.bandwidth` — 2026-09-12. `Arc<BandwidthMeter>`; libp2p's transport counters, armed once when the swarm is built (`with_bandwidth_metrics`, the ONLY builder phase where a transport can be wrapped) and read back by encoding the registry. **`totals()` answers `None`, never `0`, when nothing is counting** — a figure that reads zero whether the node is silent or the counters were never wired is the reading this replaces. `refresh()` is called from the health-monitor tick and NOWHERE else, because a rate needs two readings at a known cadence; everything else reads `current()`. libp2p's transport counters, armed once when the swarm is built (`with_bandwidth_metrics`, the ONLY builder phase where a transport can be wrapped) and read back by encoding the registry. **`totals()` answers `None`, never `0`, when nothing is counting** — a figure that reads zero whether the node is silent or the counters were never wired is the reading this replaces. `refresh()` is called from the health-monitor tick and NOWHERE else, because a rate needs two readings at a known cadence; everything else reads `current()`.
- `state.metrics.gossip` — 2026-09-21. `Arc<GossipMeter>`; GossipSub's own per-topic byte counters, armed in `build_behaviour` (the ONE point `with_metrics` can attach, since it consumes and returns the behaviour). **Its own registry, not `bandwidth`'s** — the swarm builder holds a `&mut` borrow of that one while it runs, and the two are independently absent: the transport counters appear on the first byte of any protocol, these on the first gossip message SENT TO A PEER. An isolated node therefore reads `None` for ever and that is correct, not broken (`msg_sent` is recorded per recipient inside `send_message`). **Answers `None`, never `0`** — same reason as `bandwidth`. **Warns about nothing**, deliberately: every node reads `None` for its first seconds because `prometheus_client` writes a `Family`'s rows only once a label set exists, and a diagnostic on that fires on every start (gotcha #582). ⚠ **`libp2p-gossipsub` is a DIRECT dependency solely to enable its `metrics` feature** — the `libp2p` facade's `metrics` feature does not — and if that requirement ever drifts from libp2p's pin, cargo builds two copies and the split reads as silently absent. Guard: `the_gossip_counters_come_from_the_same_crate_libp2p_uses`.
- `state.metrics.inference` — 2026-09-21. `Arc<InferenceTraffic>`; the inference half of the traffic split, **counted in the CODEC** (`network/protocol/mod.rs`) and nowhere else. ⚠ **Not at the send sites, and that is the whole point**: `network.tensor_compression` defaults ON, so `dispatch_tensor_payload` holds the UNCOMPRESSED activation and a counter there reports bytes the interface never carried. `other_*` is the total minus the named categories, so an over-count corrupts the remainder as well as itself. `counts_as_inference` excludes shard transfers (counted at the cap's choke point — twice would break the sum) and `RelayedTensor` (somebody else's work, already `relay_bytes_forwarded`), and INCLUDES `StreamingToken`, which is most of what a whole-model node's inference costs. Counted as the full frame, header included, in both directions. Plain atomics, so zero genuinely means zero — unlike `bandwidth` and `gossip`, nothing here can be "not counting yet".
- `state.metrics.last_dispatch_at_ms` + `last_dispatch_kind` — 2026-09-19. Message-dispatcher liveness: epoch millis of the last message taken off `network_out`, and that message's `SwarmMessage` variant name. **Written by the dispatcher (`metrics.note_dispatch`, immediately after `recv()` returns and BEFORE the `match`, so it covers every arm including the `continue`s), read by `HealthMonitor::report_dispatcher_stall` on its own tick.** The split across two tasks is the point: `daemon::supervisor` reacts only when `JoinSet::join_next()` returns, i.e. to a panic or a clean exit, so a task parked for ever inside an `.await` produces no signal — 45 minutes of total silence produced not one supervisor line (`docs/FUTURE_WORK.md` #90). A heartbeat emitted from inside the dispatch loop would be just as silent, for the same reason the loop is stuck. `0` means nothing has been dispatched yet, which is not a stall. **A stall is a message WAITING, not a dispatcher idle** — `dispatch_stalled_for` (read by both the report and `inference_outage`) reads `network_out`'s depth through `metrics.dispatch_queue` (a `WeakSender`, set once in `daemon/mod.rs`) and times it from the later of the last take and the last time the queue was seen empty; idle time alone fired for 52 minutes on a node whose host had lost its network (2026-09-25). Guard: `the_dispatcher_liveness_marker_is_written_before_the_match_and_watched_elsewhere`. **Past `DISPATCH_STALL_AFTER` the node also WITHDRAWS inference from what it advertises**, through `SharedState::inference_outage` — the one predicate it shares with the dead-graphics-stack case, so two unrelated outages cannot advertise different things about the same node. Shard serving is untouched; `NodeCapability::can_serve_inference` carries it and defaults to `true` on the wire. Guard: `both_inference_outages_withdraw_through_one_predicate`.
- `state.metrics.swarm_capacity` — R110. ArcSwap<SwarmCapacity>; refresh via `crate::daemon::state::refresh_swarm_capacity(state)`. Eagerly refreshed on peer connect (`network/manager/identify.rs`) and disconnect (`network/manager/connections.rs`) so the dashboard banner stays consistent with the peer-list panel under churn — the WS stats-cache 1.5s coalesce alone is too lazy.
- `state.metrics.segment_latency` — `Arc<SegmentLatencyTracker>`: per-(model, segment, holder) forward-latency EWMA and sample count, written by `SharedState::record_segment_latency` from the distributed forward-success path and read by `peer_performance_rows` (the per-peer performance table); `evict_stale` on the HealthMonitor tick bounds it. It was the measuring half of hedged verify dispatch, **removed 2026-09-24 (FUTURE_WORK #94)**: a hedge sent a decode-time verify to a holder with no cache for that conversation, so it could never be right, and making it right costs a prompt-pass replay per hedge. Do not re-add hedging of a stateful step; failover with `assemble_replay` is the mechanism.
- `state.metrics.prefetch_orchestrator` — R136 Layer 3. `PrefetchHandle` (Arc<PrefetchOrchestrator>) with per-session first-token histogram + idle-time learner + throttling. Observation via `observe_user_turn(session, first_token)` + `record_response_completion(session, now_ms)` at the router success site. R142.6 wired `evict_idle` to the HealthMonitor tick to bound the histories map. K-layer prefetch dispatch is the remaining integration; data-collection and orchestration are complete.
- `state.standalone_tokenizers` — R136 Layer 1/3 follow-on. `DashMap<ModelId, Arc<SplitTokenizer>>` on the ROOT SharedState (not a sub-struct — used by both `state.metrics`-derived L3 prefetch AND the `pipeline/ngram_only_spec.rs` L1 path, so cross-cutting). Lazy-loaded from `gguf_header.bin` via `state.standalone_tokenizer(&model_id)` accessor. Returns `None` when the header isn't on disk; caller falls through gracefully.
- `state.pending_activation_chunks` — R139 Tier 4K. `DashMap<Uuid, ChunkAssemblyState>` on the ROOT SharedState (cross-cuts the RR-decrypt path in `network/manager/tensors.rs` and the persistent-stream reader in `network/pipeline_stream.rs`). Receiver-side assembly for STREAM-chunked activation forwards. Entry-locked insert via `state.try_assemble_chunked_forward(forward, sender_peer_bytes)`. Periodic stale-entry sweep wired to the HealthMonitor tick via `state.sweep_stale_chunk_assemblies(ttl_secs)`. Chunk-meta is bound into AAD via `build_layer_forward_aad`, so reorder/truncation/cross-transfer-substitution fail Poly1305 before reaching the assembly.
- `state.listen_multiaddrs` — R140. `arc_swap::ArcSwap<Vec<String>>` on the ROOT SharedState (cross-cuts NetworkManager-writes and PoolManager-reads). Live snapshot of the swarm's reachable addresses, each terminated with `/p2p/<local_peer_id>`. Written by `NetworkManager::refresh_listen_multiaddrs()` (events.rs) on `NewListenAddr` / `ExpiredListenAddr` / `ListenerClosed` / `ExternalAddrConfirmed` / UPnP `NewExternalAddr` / `ExpiredExternalAddr`, plus once at startup after `listen_on()` (and after the `network.external_addresses` config override is added). **R143: the snapshot is the UNION of `swarm.listeners()` (bound sockets — private LAN on a NAT'd node) AND `swarm.external_addresses()` (UPnP-mapped / AutoNAT-confirmed / relay-circuit / manually-declared public addrs).** Without the union a NAT'd node's invite code silently shipped a LAN-only address. Built via the extracted, unit-tested `build_reachable_multiaddr_list(candidates, peer_id)` + `ensure_p2p_suffix` helpers; filtered through `addr_is_remotely_reachable` — keeps LAN + Tailscale CGN (100.64.0.0/10) + public, drops loopback / unspecified / link-local / IMDS. Read by `PoolManager::handle_generate_invite_code` when minting v2 `swarmpool://` codes; empty list → `SwarmError::ServiceUnavailable`. When the list has entries but NONE pass the stricter `pool::invite::any_internet_reachable` (public IP / DNS / relay-circuit — excludes LAN + CGN), invite generation still succeeds but emits a `pool`/`invite_lan_only` warning ActivityEvent so the user isn't handed a LAN-only code that dies over the internet.
- `config.api.dashboard_trust_lan` — read via `SharedState::cfg()` (see below), never re-derived with `addr.ip().is_loopback()`. `api::dashboard_trust::classify` is the single answer to "may this request be handed the API key automatically?"; the sibling `dashboard_trust_overlay` is read the same way. Was a private `AtomicBool` mirror until 2026-08-09, folded into the live config when that became general.
- **`api::dashboard_trust::classify` is the single answer to "may this request be handed the API key automatically?"** Do NOT re-derive it with `addr.ip().is_loopback()`. That predicate means "the last TCP hop began inside this daemon's network namespace", which is simultaneously broader than intended (a same-host reverse proxy such as `tailscale serve` satisfies it on behalf of a fully remote client) and narrower (a container publish, a NAT, or a Tailscale subnet router never satisfies it — not even from the host's own `localhost` — because subnet routers SNAT by default). Same-origin checks belong on `Origin` vs the request's own `Host` (`websocket.rs::ws_origin_allowed`), never on a hardcoded loopback allowlist: that mistake independently cost every non-loopback dashboard its live WebSocket updates. See gotcha #195.
- `state.relay_proven_features` — `DashMap<NodeId, RelayProvenFeatures { features: u64, proven_at: Instant }>` on the ROOT SharedState (`daemon/state/relay.rs`). Records relay features a peer has *demonstrably* used by relaying a message addressed to us: a relayed body PROVEN to come from its origin (`take_proven_relayed_origin` in `network/manager/relay.rs`, #298) records the relay feature it arrived by (`features::RELAY` or `features::TENSOR_RELAY`) together with `features::RELAY_SIGNED` (via `record_relay_proven_features`, which ORs bits + refreshes `proven_at`). The relay send path's feature gate (`NetworkManager::target_speaks(target, feature)` in `network/manager/relay.rs`) consults `relay_feature_proven(peer, bit)` FIRST, before the gossiped `NodeCapability.features`. **This is the cold-start return-path fix**: a serving node reaches a coordinator known only via `ensure_relayed_origin_known` (whose `peer_registry` entry has `capability: None`, because the capability-gossip handler at `daemon/dispatch/mod.rs` is update-only and can't populate a not-yet-existing entry). Without the proof, the return relay of a computed `LayerResult` was refused until a capability-gossip round landed (≤30s), dropping the first result. Freshness = `RELAY_ROUTE_TTL_SECS` (re-proven on every inbound relayed message, so an active session never goes stale); swept alongside `relay_routes` in `sweep_stale_relay_state`. New relay send paths that gate on a peer's relay capability MUST consult this proof, not just the gossiped capability.

(The rules file repeated the sentence below twice; the second copy is kept here only so no word is lost.)

When adding new fields to SharedState, put them in the appropriate sub-struct unless they're accessed by 10+ files across 3+ subsystem boundaries.

From the rules file (moved 2026-11-29):

The 4 sub-structs and the `cfg()` / `classify` accessors are in `architecture.md`
(always loaded). Per-field rules:

- `state.events.activity_tx` — NOT `state.activity_tx`
- `state.events.dashboard_tx` — NOT `state.dashboard_tx`
- `state.credits.credit_balance` — NOT `state.credit_balance`
- `state.credits.pool_state` — NOT `state.pool_state`
- `state.models.acquisition_progress` — NOT `state.acquisition_progress`
- `state.models.wishlist` — R111. ArcSwap<Wishlist>; refresh via `crate::model::auto_manage::refresh_wishlist(state)`.
- `state.models.hf_trending_cache` — R112. ArcSwap<HfTrendingSnapshot>; written by `HfWatcher` only.
- `state.models.foreign_wishlist` — R130. `DashMap<(NodeId, ModelId), (score, received_at_ms)>`, capped (`MAX_FOREIGN_WISHLIST_ENTRIES`), 2h freshness; written only by `apply_wishlist_announcement`, read by `compute_wishlist`.
- `state.models.quant_recommendations` — R133. `ArcSwap<QuantRecommendations>`; refresh via `crate::model::auto_manage::quant::refresh_quant_recommendations(state)`.
- `state.models.shard_download_claims` — shards being WRITTEN now, one RAII `ShardDownloadClaim` from `claim_shard_download`; read `is_shard_in_progress`. Never rest writer exclusion on `acquisition_progress`. → `docs/invariants/network.md`
- `state.models.shard_download_backoff` — per-shard exponential download cooldown; record via `record_shard_download_failure`, check `shard_in_backoff`, clear via `clear_shard_download_backoff`. Not on the P2P→HF fallback branch.
- `state.models.manifest_heard` — manifest VERSIONS gossiped swarm-wide, per version not per model; written only by `note_manifest_heard` (takes the `MessageTransport`, ignores `Direct`; bumps `manifest_heard_changes`), read by `manifest_heard_within`. It outlives a restart (#91 (2c)): stored by `SharedState::persist_manifests_heard` (the monitor's manifest round, only when changed), read back at boot by `load_manifests_heard` on the wall clock; a round with no peer connected gossips no manifest. → `docs/invariants/network.md` § "The repetition, not the size", § "Announce, then pull"
- `state.models.manifest_sync` — `ManifestSync` (#91 (2)): manifest versions SEEN by any transport (`note_seen`, written only by dispatch's `ModelManifest` arm, after verification), each model's version last TAKEN whole from a peer (`note_taken`, written only there where `ModelRegistry::register_peer_manifest` says this node's version became exactly the sender's; read only by the manifest round, `taken_at`, #91 (2n)), pulls in flight per VERSION (asked once of EVERY digest-capable peer by the manifest round, `retry_overdue_pulls`, after `PULL_PATIENCE`; a digest never re-arms one), each peer's answer budget (`ANSWERS_PER_WINDOW`, each model once per `ANSWER_AGAIN_AFTER`); read by `daemon::dispatch::manifest_sync`, swept by the manifest round (`forget_stale`); each connected peer's newest connection (number and time), written ONLY by the network manager (`note_new_connection` on every connection established — it clears the peer's answered models at most once per `ANSWER_AGAIN_AFTER` — and `forget_connection` on the last close, both keyed by `peer_id_to_node_id`), read by the round's catch-up (`connection_of`) and `SharedState::reject_if_unknown_model` (`catching_up`, `CATCH_UP_WITHIN`); its catch-up wake (`want_catch_up`) rung ONLY by `SharedState::note_capability_heard` (a connected peer's own capability) and awaited ONLY by the health monitor's loop (`catch_up_new_connections`). → `docs/invariants/network.md` § "Announce, then pull"
- `state.connected_networks` — `DashMap<NodeId, NetGroup>` on the root (#339): the network each node in `connected_node_ids` connects from; written ONLY by the network manager beside `connected_node_ids` (Identify inserts, the last close removes), read ONLY by `SharedState::holder_standing` — the one answer to where a part's holder stands (the registry's full lists and age-out, `holder_counts`). → `docs/invariants/network.md` § "A full holder list"
- `state.peers_own_versions` — `DashMap<NodeId, String>` on the root: the release each CONNECTED node stated itself (its Identify agent version — libp2p's own agent, every release before v0.3.271, read as v0.3.270 at most by `swarm_use::release_in_agent` — or a capability it sent direct), the newest winning; written ONLY by `SharedState::note_peers_own_version` (the identify handler; dispatch through `note_capability_heard`, Direct and connected only), removed ONLY by `forget_peers_own_version` (the network manager, on the last close), read ONLY by `cut_off_verdict`. Never fed a gossiped or DHT capability. → `docs/invariants/network.md` § "A computer two releases behind loses contact, not only use"
- `state.models.peer_models` — `PeerModels` (#333): the models adopted as NEW from peers, in arrival order, and what each weighs (its stored JSON, `weight_of`); written ONLY by `SharedState::admit_a_peers_manifest` (`judge_peer_manifest`), which forgets a model nobody holds and this node has not acted on to make room. → `docs/invariants/network.md` § "The models peers name are bounded"
- `state.models.origin_trust_notify` — notified ONLY by `SharedState::write_hf_source` when a model gets an origin it did not have; waited on ONLY by `HfWatcher::run`, which asks that origin about trust within a minute (`watcher::origins_to_ask`) instead of at its hourly poll — no peer fetches a part of a model it holds none of until it is trusted.
- `state.models.hf_sources` / `origin_claims` / `canonical_builds` / `origin_refusals` / `canonical_holding` — one upload per model id (#151). ⛔ `hf_sources` is written ONLY by `SharedState::write_hf_source`; guards `a_models_source_is_written_only_through_the_canonical_choice`, `a_models_header_is_fetched_only_from_the_upload_its_parts_are`; downloads ask `canonical_allows_acquisition`. → `docs/invariants/network.md` § "One upload per model id"
- `state.metrics.peer_outliers` — `PeerOutliers`; fed ONLY by `record_peer_delivery`, reset by `note_peer_completed_request`. → `docs/invariants/scheduling.md` § "A peer that fails a model on every request"
- `state.metrics.hop_reports_awaited` — `daemon::state::hop_reports::HopReportsAwaited` (#427): chains driven from here waiting for each hop's own report, 256 replies, 120 s each; written ONLY by `SharedState::expect_hop_reports` (`PipelineExecutor::execute`, which reads the model's weight there — the dispatcher never parses a header for it), taken ONLY by `SharedState::note_hop_report` (dispatch's `HopTimings` arm: an authenticated sender, never gossip; the message is never relayed). → `docs/invariants/scheduling.md` § "A chain hop's own report prices it"
- `state.metrics.upnp_verdict` — `parking_lot::Mutex<UpnpVerdict>`: what stands between this node and a direct connection, as UPnP and its settings say; written ONLY by `NetworkManager::publish_upnp_verdict` (every UPnP event, the discovery tick), read ONLY by `SharedState::reachability_json`. WHETHER it is reachable is `publicly_reachable`, never this. → `docs/invariants/network.md` § "UPnP that the router refuses is said out loud"
- `state.metrics.declined_leads` — `DeclinedLeads` (#372): heads that declined to lead a model's split, per (head, model), passed over 5 min doubling to 60; written ONLY by `SharedState::note_head_declined_to_lead` / `note_head_led` (`try_delegated_split`), read ONLY by `SharedState::peer_may_lead` (the hand-off and the planner's led pricing). → `docs/invariants/scheduling.md` § "A split none of which is ours is LED by its head"
- `state.models.owner_replies` — `Arc<OwnerReplies>` (#337): the owner's earlier reply ids per model, memory only (256K tokens a model, 4 models). Reached ONLY through `OwnerReplies::for_the_owner(request)` — `None` unless `InferenceRequest::requested_by` is `Owner` (set at the API by `api::requested_by`, never off the wire) and `worker_requester` is the owner's — read and written by `pipeline::dsd_flow` and the three round loops (through `speculative::ngram_lookup_drafts`) — a model process keeps its own for the replies it writes whole (`OwnerReplies::in_this_process`, flagged from the same `owner_replies::the_owner_asked`); a copy only from replies every peer it reaches served, as ids only to one that knew it as ids (`owner_replies::Exposure`). → `docs/invariants/scheduling.md` § "A tree that flows"
- `state.models.auto_model` — `Mutex<Option<ModelId>>`; read/written ONLY by `api::openai::resolver::auto_model_for`. Never make `auto` read `loaded_model_info`.
- `state.models.local_models_registered` — `watch::Sender<bool>` (#460): whether the startup pass has registered the models held here in `split_models`; `true` unless pending (tests and tools never wait). Marked pending ONLY by `ModelMgmt::note_local_models_pending` (the daemon, before its API serves), done ONLY when its `LocalModelsRegistered` guard drops (the autoload task, however it ends); waited on ONLY through `local_models_registered_within` — by `router::distributed_exec::execute_request`, before any plan or drafter choice (`LOCAL_MODELS_REGISTERED_WAIT`, 10 s). The pass asks the card only for a model with a part here. → `docs/invariants/scheduling.md` § "A request after a start waits for the models held here"
- `state.models.requests_served_for_peers` — `DashMap<ModelId, AtomicU64>` (#389 (a)): requests served FOR A PEER, the ONLY input to the gossiped demand (`local_region_demand`, `decay_request_counts`); written ONLY by `SharedState::note_request_served_for_a_peer` (a whole hand-off or led split, `dispatch::remote_generate`; a peer request's first forward here, `dispatch::layer_forward`), which skips pool members and unknown models. The owner's requests never reach it. → `docs/invariants/network.md` § "Gossip volume"
- `state.models.hf_popular` — `ArcSwap<PopularSnapshot>` (#389 (b)): what people run outside the swarm, HuggingFace's GGUF list per base model, one file each; written ONLY by `HfWatcher::refresh_popular_if_due` (daily, saved in tree `hf_popular`, loaded at boot) and `HfWatcher::pass_over` (a file the registration found unreadable, #394), read ONLY through `SharedState::popular_outside_the_swarm` (`None` once stale — never read the snapshot's list as current). → `docs/invariants/memory.md` § "What people run is read from outside the swarm"
- `state.models.model_use` — `DashMap<ModelId, ModelUse>` (#389 (d), #452): per held model, when this node first held a part, its last request here and its last served for a peer — and, for one given back because nobody ran it, when (kept `unused::GAVE_BACK_FOR_SECS`); written ONLY by `AutoShardManager::watch_model_use` (every auto-manage tick, outside the enabled gate; saved in tree `model_use`, moved only by ten minutes) and `note_gave_back_unused` (prune, with the last part), read ONLY by `AutoShardManager::unused_verdict` (and `cools_whoever_asked`), `unused::held_before` (the dashboard) and `unused::models_served` (the capability's `models_served`). `state.models.served_for_peers_at` — when each model was last served FOR A PEER, memory only; written ONLY by `note_request_served_for_a_peer`, read ONLY by `watch_model_use`. → `docs/invariants/memory.md` § "A model nobody runs is given back"
- `state.models.parts_kept_by` — `ArcSwapOption<PartsKeptReport>` (#432): the last prune pass's `KeptBy` summary (each rule with the parts it kept), what the use rule said of each model held (`uses`, `unused::UsesReport`, #452), what it would give back for a part asked for more (`spare_bytes`, #400) and when; written ONLY by `AutoShardManager::evaluate_and_prune`, read ONLY by the diagnostics report's storage section and `auto_manage::storage_room` (the capability's `storage`, through `spare_bytes_now`: nothing once 10 min old).
- `state.models.metered` — `daemon::metered::MeteredWatch`: the last metered-connection reading and whether this node holds back (automatic downloads, work and parts for peers); written ONLY by `SharedState::metered_hold` (the one answer), read without asking by `SharedState::metered_hold_now` (network and dispatch loops, the capability), `MeteredWatch::holding_back` for display.
- `state.metrics.host_heat` — `daemon::host_heat::HostHeatWatch` (#440): the last heat reading and whether this node holds back new work for peers because of it; written ONLY by `SharedState::refresh_host_heat` (the health tick, every round, off-loop), read without asking by `SharedState::host_heat_hold_now` / `peer_work_hold_now` (dispatch, prompt admission, the capability), `last_reading` for the diagnostics report.
- `state.events.prompt_progress_to` — `daemon::state::prompt_progress::ProgressTargets` (#430): whole-model hand-offs served here, and splits led here, whose requesters asked to be told how far the prompt has been read; started ONLY by the remote-generate handlers (`ProgressTargets::start` / `start_led`, ≤ 256, ended by its guard when the reply ends), read ONLY through `frame_due` (at most every 2 s, only once moved, from the target's own `ReadBy` source: the progress forwarder for a worker's pass, the prompt-pieces drivers for a led chain). The requester's half is `StreamingTokenSink::prompt_progress` (`ProgressSeen`), written ONLY by dispatch's `PromptProgress` arm for the attempt's `expected_peer`, read ONLY by the first-token wait.
- `state.events.update_drain` — `update_restart::UpdateDrain` (#444): a COUNT of updates draining this node (the dashboard's restart and the automatic install can overlap) and the `Notify` that wakes the health monitor to broadcast the capability; started ONLY by `update_restart::drain` (its `DrainHold`, inside the `Drained` it returns, released on drop), read by `SharedState::peer_work_hold_now` and the monitor's loop (`started`).
- `state.models.removed_by_user` — `DashMap<ShardId, bool>` of user-deleted shards (#360); only via the helpers in `daemon/state/removed_shards.rs` (`mark_shard_removed_by_user`, `shard_removed_by_user`, `clear_shard_removed_by_user`, `clear_removed_by_user_for_model`); never write the map or tree directly.
- `state.models.model_trust`'s `pinned_by_user` (the owner's download, `owner_fetched`) — set ONLY by `SharedState::owner_fetches` (the dashboard's Download, a HuggingFace download, a part asked of a peer — `admin_models::shards::download_shard`; stored), cleared ONLY by `SharedState::let_use_decide` ("Stop keeping it for me", which also forgets "Keep on this computer" and the model's removals and deletes nothing). Remove is "never again", this is "use decides". → `docs/invariants/memory.md` § "Stop keeping it for me"
- `state.models.shards_needing_repair` — see `docs/invariants/state-and-config.md`
- `state.models.shards_pending_verification` — see `docs/invariants/state-and-config.md`
- `ModelRegistry::bytes_disputed` (was `state.models.disputed_shards`, moved 2026-10-03) — kept-but-disagreeing shards WITH the hash their bytes have, which is what the node announces for them (`announced_build_tag`); write only `SharedState::note_shard_disputed(shard, &verdict)` / `note_shard_verified(shard, &hash_checked_against)` (a check's verdict, judged against the manifest's hash NOW, #224) / `clear_shard_dispute` (bytes gone or replaced — never a pass), read only `SharedState::disputed_shards_now` / `shard_is_disputed`; guards `every_path_that_keeps_disagreeing_bytes_records_the_dispute`, `a_passing_check_of_held_bytes_is_judged_against_the_hash_named_now`. NOT `shards_needing_repair`. → `docs/invariants/network.md` § "One upload per model id"
- `state.models.siblings_wanted` — targets run WHOLE on this node's processor (#541 (b)); written ONLY by `engine_drafter::beside_a_whole_model` (found or not), answered by `sibling_to_acquire` in the same pass and prune keep as `drafters_wanted` (`coverage::drafter::WantedFor`).
- `state.models.drafters_wanted` — targets a split driven from here guessed for, and when a split of them last ran; written ONLY by `engine_drafter::note_split_wanting_a_drafter` (by every split that guesses, a drafter found or not — #331: a held one may be replaced by a larger), read by `auto_manage::coverage::drafter` within `DRAFTER_WANTED_FOR`. → `docs/invariants/memory.md` § "A split with no drafter fetches one"
- `state.models.canonical_holding` + `ModelRegistry::withheld_models` — written together ONLY by `SharedState::note_canonical_holding`; a copy of another upload is withheld from the swarm. → `docs/invariants/network.md` § "One upload per model id"
- `state.models.own_shard_announce` — `ArcSwapOption<ShardAnnounce>` (#359): the parts list this node's last health round built, gossiped or not (`None` while nothing is held); written ONLY by `health::monitor::shard_announce_round`, read ONLY by the identify handler, which sends it to a newly connected peer beside the capability. Never build a second parts list for a newcomer — the round has already reconciled the disk and the withheld models. → `docs/invariants/network.md` § "Gossip says what CHANGED"
- `ModelRegistry::origin_verified` — see `docs/invariants/state-and-config.md`
- `network::manager::tensors::AckRttEstimator` — see `docs/invariants/state-and-config.md`
- A KV-budget refusal MUST release what the request already took — see `docs/invariants/state-and-config.md`
- `SharedState::can_fetch_shard_from_origin` — see `docs/invariants/state-and-config.md`
- `state.credits.foreign_pool_catalog` — R134. `DashMap<(PoolId, ModelId), received_at_ms>`, cap 5000, 2h; written by the `PoolModelAvailability` handler, read via `pool::scope::cross_pool_extras`.
- `state.local_memory_refusals` — `DashMap<Uuid, LocalMemoryRefusal>` on the root (the fewest layers a LOAD refused to add, `ModelProcessPool::take_layers_refused`, and the fewest the prompt's cache fits in, `take_layers_fitting`, #263); write ONLY `note_local_memory_refusal`, read only `local_memory_refused_for_request` / `local_layers_refused_for_request` / `local_layers_fitting_for_request`; released by `release_request_state`, which also drops a refusal the router never took.
- `state.models.heal_verdicts` / `heal_pass_times` — the copy repair's account (#217): write ONLY `canonical::note_verdict` and `canonical::pass`; read only by diagnostics (`-- copy repair --`). Every quiet return in `canonical::settle` records why.
- `state.peer_prompt_refusals` — `DashMap<Uuid, HashMap<NodeId, Vec<PeerPromptFit>>>` on the root: what each PEER said fits when asked before the pass (#252 (b)) — the layers, the start it counted from and what it counted (`LayersCounted`), the fewest per start and kind, at most 8; write ONLY `note_peer_prompt_refusal` (`admit_segments_up_front`; a whole hand-off its peer could not serve, `remote_generate::after_the_whole_model_was_refused`, #378), read only `peer_prompt_fits_for_request` (`gather_candidates`, which weighs each in its own unit) and `peer_refusals_counted_loads` (the router's report of a failed re-plan, #483 (b) E); released by `release_request_state`.
- `state.pending_prompt_admissions` — `DashMap<(Uuid, NodeId), oneshot::Sender<PromptAdmissionVerdict>>` on the root, keyed by the QUESTION's `ask_id` (never the request id) and the peer: the waits for peers' answers; inserted ONLY by `pipeline::prompt_admission::ask_peers` (removed by its `Waiters` guard on every exit), resolved only by dispatch's `PromptAdmissionAnswer` arm with the AUTHENTICATED sender's key.
- `state.requester_guesses` — `Arc<RequesterGuessSlots>` on the root (#318): each led split's newest window of the requester's guesses and the reply ids streamed back, by wire id and led id; opened ONLY by `dispatch::remote_generate::handle_delegated_split` (an RAII `OpenSlot`, closed on every way the reply ends), offered to ONLY by dispatch's `RequesterGuesses` arm with the AUTHENTICATED sender (`offer_from` takes only the peer that handed the reply over); read by `ngram_only_spec` (`for_led`, the head's own fresh id) and HANDED to the reply's stream (`OpenSlot::slot`) — never looked up by the requester's id, which the requester chose; `open` refuses an id already open.
- `state.prompt_ask_budget` — `AskBudget` (`daemon::state::prompt_admission`): the peers' questions this node weighed in the last minute, per peer and in all; spent ONLY by `dispatch::prompt_admission::on_ask` (`try_spend`, which prunes aged-out peers).
- `state.next_hop_dial_budget` — a second `AskBudget`: the next-hop dials peers' forwards bought in the last minute (a sender names the target); spent ONLY by `dispatch::layer_forward::dial_next_hop` (`try_spend_within`, 4 per sender, 16 in all).
- `state.request_owners` — `daemon::state::request_owners::RequestOwners` on the root (#512): the computer that owns each conversation served here (its first admitted forward's coordinator, a hand-off's originator); written ONLY by dispatch's `LayerForward` arm and `remote_generate::stream_reply_to_requester` (`note_forward`), forgotten by the owner's own cancel, read ONLY by the `CancelInference` arm (`cancel_from` → `dispatch::cancel_is_the_owners`). → `docs/invariants/network.md` § "A conversation served here is ended only by the computer that owns it"
- `state.request_peers` — `DashMap<Uuid, HashSet<NodeId>>` on the root: the peers each request this node led ran segments on, every attempt; write ONLY `note_request_peers` (`PipelineExecutor::execute`), take ONLY `take_request_peers` (`router::release_request_on_peers`, once, at the request's end); released by `release_request_state` (#238).
- `state.planned_past_offered_memory` — `DashMap<Uuid, OfferedMemory>` on the root; write ONLY `note_planned_past_offered_memory` (the scheduler, real requests only), read only `planned_past_offered_memory` (the router, at the refusal); released by `release_request_state`.
- `state.models.kept_on_this_computer` — `DashSet<ModelId>` (#251), persisted in tree `kept_on_this_computer`; write ONLY `SharedState::keep_on_this_computer`, read `kept_on_this_computer` — and a routing decision asks `pool::scope::request_scope`, never the set. "May a kept model run here" is `SharedState::parts_missing_here` (the request gate AND `whole_model_here`), never `has_complete_split_model`: the scan registers nothing past the graphics budget (#259).
- `state.encrypted_pipeline_models` — **never read directly**: use `SharedState::encrypted_pipeline_for` (`privacy_explicitly_enabled_for` only for a deliberate user choice; `prompt_privacy_status` for the choice, the rule that decided — `PrivacyDecidedBy` — and the value without a choice); write ONLY `set_prompt_privacy_choice` (`None` forgets it — the setting has THREE states); guard `prompt_privacy_is_never_re_derived_from_the_per_model_map`. Both global switches are read from `cfg()` (a reload applies them).
- `state.region_demand` / `state.local_region_demand` — merged vs own-region demand. ⚠ Only the LOCAL map may be GOSSIPED; guard `the_demand_we_gossip_is_the_demand_we_measured`. A peer's demand reaches `region_demand` ONLY through `SharedState::note_region_demand_heard`, which owns `state.models.demand_heard` (`DemandHeard`: each publisher's latest rate per (model, region), 8 a key, fresh 25 min; their mean blended by elapsed time, #91 (2m)). → `docs/invariants/network.md` § "Gossip volume", § "Gossip says what CHANGED"
- `state.metrics.gossip` also yields per-topic MESSAGE counts (`GossipTopicTotals`: `published`, `sent`, `recv`, `recv_unfiltered`) beside the bytes; `state.metrics.gossip_by_kind` (`GossipKindMeter`) splits a topic by message variant. ⚠ `sent` counts attempts, so never assert `sum(parts) <= whole`. Gotcha #674. `state.metrics.direct_by_kind` (`DirectKindMeter`, written only by `SwarmCodec`) counts every request-response frame by kind both ways — a breakdown of ALL direct traffic, so never subtract it from `other_*` (#91). `state.metrics.by_protocol` (`ProtocolTrafficMeter`, written only by `network::protocol_traffic`'s muxer wrapper) splits the WHOLE total by negotiated protocol and must add up to `bandwidth`'s totals; every transport the swarm build adds is wrapped (guard `every_transport_the_node_builds_is_metered_by_protocol`). `state.metrics.kad_inbound` (`KadInboundMeter`, written only by the network loop's `kad::Event::InboundRequest` arm) counts the Kademlia requests peers sent, by kind.
- `state.metrics.lifetime_served` — serving totals since the node FIRST started (#226): the redb record as this run found it; read ONLY `SharedState::served_lifetime`, written ONLY `persist_served_lifetime` (monitor tick + shutdown), as one absolute figure. Not a balance — credits are dormant.
- `state.metrics.peer_exchange` — `PeerExchange`: per computer, the whole requests this node ran for it and it saw through for this node, first-hand, capped at `MAX_TABS` (least recent goes), kept in tree `peer_exchange` (`persist_peer_exchange`, monitor tick + shutdown, only when changed). Written ONLY by `SharedState::note_request_served_for_a_peer` (its REQUIRED `asked_by`: the AUTHENTICATED sender, `None` for a chained forward naming another coordinator — `layer_forward::asked_by_itself`) and `note_peer_completed_request`, each counting a REQUEST ID once per computer (`first_count_of`: a whole hand-off reports completion twice). Read by `serialize_peer_to_json` for display ONLY — nothing may serve or refuse by it. → `docs/invariants/state-and-config.md` § "A computer's give and take is counted first-hand"
- `state.metrics.work_for_others` — `WorkForOthers`: live and recent jobs done for peers, tree `work_for_others` (`persist_work_for_others`). → § "Work done for others is shown to the owner"
- `state.metrics.bandwidth` — `Arc<BandwidthMeter>`; `totals()` answers `None`, never `0`; `refresh()` only from the health-monitor tick, everything else reads `current()`.
- `state.metrics.gossip` — `Arc<GossipMeter>`; per-topic GossipSub bytes, answers `None` never `0`, warns about nothing. ⚠ `libp2p-gossipsub` is a DIRECT dep only for its `metrics` feature; guard `the_gossip_counters_come_from_the_same_crate_libp2p_uses`.
- `state.metrics.inference` — `Arc<InferenceTraffic>`; inference bytes counted in the CODEC (`network/protocol/mod.rs`) and nowhere else — never at the send sites.
- `state.metrics.last_dispatch_at_ms` + `last_dispatch_kind` — dispatcher liveness, written by `metrics.note_dispatch` before the `match`, read by `HealthMonitor::report_dispatcher_stall`; stall = message WAITING (`dispatch_stalled_for`); withdraws inference via `SharedState::inference_outage`. Guards `the_dispatcher_liveness_marker_is_written_before_the_match_and_watched_elsewhere`, `both_inference_outages_withdraw_through_one_predicate`.
- `state.metrics.node_stats` — NOT `state.node_stats`
- `state.metrics.providers_config` — NOT `state.providers_config`
- `state.metrics.swarm_capacity` — R110. ArcSwap<SwarmCapacity>; refresh via `crate::daemon::state::refresh_swarm_capacity(state)`.
- `state.metrics.segment_latency` — `Arc<SegmentLatencyTracker>`; write `SharedState::record_segment_latency`, read `peer_performance_rows`. Do not re-add hedging of a stateful step (#94).
- `state.metrics.peer_speed` — `DashMap<NodeId, PeerSpeed>`: delivery per node, speed per model (`ModelSpeed`, #250). Write `record_peer_segment_latency` / `record_peer_delivery` (never from gossip, #708); price or wait ONLY through `SharedState::peer_model_speed` (the `observed_*` wrappers, `predict_segment_ms`); `PeerSpeed::latest` is for display. → `docs/invariants/scheduling.md` § "A layer is priced as the model it belongs to"
- `state.metrics.prompt_copy_promised_at` — `DashMap<(NodeId, ModelId), Instant>`: segments that promised to copy a prompt's opening after answering (#433), so their next decode step is timed cold; written ONLY by `SharedState::note_prompt_copy_promised` (`PipelineExecutor::note_prompt_blocks_stored`), taken ONLY by `record_peer_segment_latency` (the next decode step, within `PROMPT_COPY_DELAYS_FOR`). → `docs/invariants/scheduling.md` § "A node is ranked on warm work only"
- `state.metrics.split_rounds` — `SplitRounds` (#3 (d)): each model's recent splits driven from here, (tokens, rounds), per tail and per predicted kind of reply (#469); write ONLY `PipelineExecutor::execute` (`note_split_rounds`), read ONLY `gather_candidates` → `NodeCandidate::rounds_entered`. Rounds come from the request's trace (`SharedState::note_decode_round` / `decode_rounds_of`; a flow or stream adds the round trips it waited through `note_decode_rounds`). Kept across restarts with `state.metrics.reply_lengths` (`recent_by_model`: redb tree `measured_here`, `persist_measured_here` on the monitor tick and at shutdown, `restore_measured_here` as the state is built; a record with another `counted_as` is dropped). → `docs/invariants/scheduling.md` § "A split is priced for the rounds it takes"
- `state.metrics.flow_balances` — `FlowBalances` (#504): per model, how many leading layers a flowing split runs here (`FlowCap`, with the far node it was measured with), stepped by four flows' stage times (a shed to ONE far segment by half the measured gap, at most 4 layers; a chain's, and a step back, one), kept only where its forwards ran no slower like for like, a cut the plans could not take not asked for again while trusted; memory only. Write ONLY `pipeline::dsd_flow` at a flow's end (the far end drawing, this node's one run first); read ONLY `gather_candidates` → `NodeCandidate::flow_cap` (local only). → `docs/invariants/scheduling.md` § "A flowing split is cut where its flows balanced"
- `state.metrics.prefetch_orchestrator` — R136. `PrefetchHandle`; `observe_user_turn` / `record_response_completion`, `evict_idle` on the HealthMonitor tick.
- `state.standalone_tokenizers` — `DashMap<ModelId, Arc<SplitTokenizer>>` on the root; read via `state.standalone_tokenizer(&model_id)` (`None` without `gguf_header.bin`).
- `state.pending_activation_chunks` — `DashMap<Uuid, ChunkAssemblyState>` on the root; insert via `state.try_assemble_chunked_forward`, sweep via `state.sweep_stale_chunk_assemblies(ttl_secs)`.
- `state.listen_multiaddrs` — `ArcSwap<Vec<String>>` on the root; written ONLY by `NetworkManager::refresh_listen_multiaddrs()` (listeners ∪ external addrs, built by `build_reachable_multiaddr_list`); read by `PoolManager::handle_generate_invite_code`.
- `config.api.dashboard_trust_lan` — read via `SharedState::cfg()`; `api::dashboard_trust::classify` decides API-key hand-out, never `addr.ip().is_loopback()`.
- `state.observed_inbound_connection` — see `docs/invariants/state-and-config.md`
- `SharedState::model_is_in_use` is the answer to "may I delete this model's files?" — see `docs/invariants/state-and-config.md`
- Same-origin checks use `Origin` vs `Host` (`websocket.rs::ws_origin_allowed`), beside `classify` (gotcha #195).
- `state.relay_proven_features` — `DashMap<NodeId, RelayProvenFeatures>` on the root; recorded by `record_relay_proven_features`, read by `relay_feature_proven(peer, bit)`; any new relay send gate MUST consult it before the gossiped `NodeCapability.features`.
