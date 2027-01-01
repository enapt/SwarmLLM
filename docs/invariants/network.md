# Network protocol, peers and the model registry

The evidence behind the rules in `.claude/rules/arch-network.md`: what each
rule replaced, what it was measured at, and what a change must keep.

Every entry here was paid for. **Read the entry before changing the code it
names** — the rule statement in `architecture.md` is the summary, this is the
reasoning, and several of these describe a fix that looked obviously correct
and was not.

## A disconnect retires a session key; it must not destroy it

`SessionManager::remove_session` moves the live key into `retired` — openable,
never sealable, for `PREVIOUS_KEY_GRACE`, carrying its own replay window — and
`open` falls back to it after the current and superseded keys, including when
there is no session at all.

**Why.** The removal exists to force a fresh handshake and stop epoch desync,
and that part is right. Destroying the key with it is not: a forward sealed
moments before the drop then cannot be read, and the `previous` slot that exists
for exactly this problem goes with the entry.

**The two ends do not drop together, and that asymmetry is the bug.**
`handle_connection_closed` keeps the session when the peer is
`in_active_pipeline` — but that reads `active_pipelines`, which is the
COORDINATOR's map and holds nothing for work a node is SERVING for someone else
(gotcha #194). So on a brief drop the server clears its session while the
coordinator keeps sealing with the old key, and every forward in flight fails to
decrypt. The serving side has no equivalent signal to consult: between decode
tokens it has no inbound forward outstanding at all, so "is work in flight" is
false precisely when the request is alive.

Measured on v0.3.164 (report #028): a 4m43s generation, already streaming, died
outright when its tail peer's connection dropped and the retry reached the same
node with `Could not decrypt forward`. The identical signature was recorded five
weeks and ninety-five versions earlier and closed as a rotation race on one
peer; it is the same shape seen from the other side — a key one end threw away.

Four things a change here must keep.

- **Retired keys OPEN, never SEAL.** That is what keeps this from reintroducing
  the nonce reuse the removal exists to prevent, and it is pinned by
  `a_retired_key_cannot_be_used_to_seal`.
- **The reconnect still handshakes afresh.** `retired` is a separate map, so it
  does not satisfy `establish_session`'s idempotence guard.
- **Its own replay window travels with it**, so this is a second authenticated
  check rather than a relaxed one — WireGuard's per-keypair counter, the same
  detail that made the previous-key grace safe when it was added.
- **The window is bounded and swept.** `evict_stale` drops retired keys past the
  grace period; holding one longer widens the window in which an old key opens
  anything, for no benefit.

**A test here must use an EPHEMERAL session.** `establish_session` derives from
long-term identity keys, so a reconnect re-derives the identical key and a
static-key test passes with the fix reverted — which is how the first version of
`a_forward_in_flight_survives_the_peer_reconnecting` was written, and a null
control caught it. Forward secrecy means the real link is ephemeral and a
reconnect genuinely changes the key.

### The mirror image: a key that must not be KEPT (2026-09-12, report #016)

Everything above is about a key destroyed too eagerly. The same asymmetry has a
second failure, in the other direction, and the paragraph above describes the
mechanism without drawing the conclusion: **the `in_active_pipeline` exemption
was also wrong for the side that KEPT its session.**

The coordinator kept an ephemeral key across a reconnect. The serving node — not
in `active_pipelines`, because that map is the coordinator's — retired its own
and came back on a fresh static one. Nothing then noticed: `seal` succeeds
whatever the peer holds, the failure happens on the far side, and
`establish_session` is idempotent, so the Identify that follows the reconnect
left the stale key exactly where it was. 29 forwards to that peer, 29 `Could not
decrypt forward`, zero successes, every request routed through it dead until one
end aged the session out ten minutes later.

The exemption dated from April 2026, when `establish_session` reinstalled on
every Identify and its comment — "reconnection will refresh it" — was true. It
stopped being true when that became idempotent, and **the comment is how the
contradiction survived**: a claim about another function's behaviour goes stale
silently, which is why `a_disconnect_retires_the_session_even_mid_pipeline` in
`tests/repo_consistency.rs` is a test and not a comment.

What it was protecting is gone too. It bought a sealable key across the gap, but
a peer we are not connected to cannot be sent to, and after the reconnect that
peer has no session to open with — so the seal it saved produced a forward
nobody could read.

**And a session the other end cannot open now repairs itself.** A failed `open`
arms a repair (`SessionManager::request_rekey`, at that single choke point so a
third decrypt site inherits it) and `crypto::key_rotation` performs one ephemeral
exchange, which both ends install. That covers every other way the two can
diverge — a lost exchange reply, two rotations crossing — none of which either
end can detect locally. Rate-limited per peer, because a broken session fails
every forward of every request and one exchange repairs all of them: without the
limit, 29 failures would have meant 29 handshakes.

A forged or replayed frame also arms a repair. That is deliberate and costs
nothing — connections are authenticated by PeerId at the Noise layer, so only
that peer can trigger it, and it can always ask for a fresh key anyway.

### The third failure: a key only ONE end ever had (2026-09-21, field-reported on v0.3.193)

The repair above treats divergence as something to recover from. This is where
it came from, and it was being manufactured on a timer.

**A rekey is two messages, and the second one can be lost.** The responder
derived the new key and installed it *before* answering, so if its answer never
arrived the initiator kept the old key while the responder had moved on. From
that moment nothing the responder sealed could be opened — in ONE direction,
which is why neither end could see it: the initiator's forwards still arrived
and were still answered.

**Measured, not reasoned about.** A peer's forward reached this node under a key
it had never installed — `recv_nonce=0`, the first message of a session, 102 s
after this node's own rotation tick — and the request died with `Could not
decrypt forward`. The same peer's own report that evening carried two more, on
two different peers, in two different topologies, both on the FIRST segment of a
pipeline. One sender, three receivers, one signature: the divergence was being
made by whoever answered an exchange, not by any particular peer.

Three ways an answer is lost, and none of them is exotic: the reply is a
fire-and-forget `SendDirectMessage` with no delivery id, so libp2p's
request-response layer may drop it silently under load; `network_tx.try_send`
drops it when the channel is full; and the peer may be unresolvable for the
moment it takes to answer. The comment beside the send said a dropped reply
"re-runs on the next exchange" — true of the reply, false of its consequence,
because the responder had already committed.

**The rule: a key derived while ANSWERING an exchange does not take effect until
the peer proves it has it.** This is WireGuard's, for the same reason — a
responder may not send under a new keypair until it has received one transport
message under it, because only that proves the initiator got the handshake
response ([wireguard.com/protocol](https://www.wireguard.com/protocol/)).

The implementation is `SessionManager`'s `unconfirmed` slot:

- `accept_ephemeral_exchange` parks the derived key there instead of installing
  it, and keeps sealing with the key both ends still agree on. With no session
  at all it installs as before — there is nothing else to seal with, and no
  working state to protect.
- `open` tries the parked key after the live one and, when it opens, promotes
  it. **The window it accumulated travels with it** (`install_with_window`), or
  the message that confirmed it could be replayed under the promoted key.
- The initiator seals `SESSION_CONFIRM_MARKER` the moment it installs;
  `complete_ephemeral_session` RETURNS those bytes so the seal and the install
  cannot come apart, and the dispatch handler sends them as
  `SwarmMessage::SessionKeyConfirm`.
- **Ordinary traffic confirms a key just as well.** The message is a prompt, not
  the proof — which is what keeps an older initiator working: it never sends one
  and is adopted the moment it forwards anything.

**Gated on `features::SESSION_KEY_CONFIRM`, and the gate is not decoration.** A
peer that cannot confirm must be answered the old way, or the failure is simply
mirrored: it would retire the key we kept waiting on and nothing we sealed would
open. Unknown reads as "cannot confirm", which is what an absent capability
gives.

**Answering an exchange also drops our own outstanding initiation.** Two
rotations crossing used to leave each end sealing with a key the other held only
as superseded — fine for `PREVIOUS_KEY_GRACE`, then broken in both directions at
once. Now at most one new key per link per round: if they genuinely crossed,
neither takes and the next tick tries again with nothing broken in between.

**And a peer we hold NO session for now arms a repair too.** That path returned
`NoSession` and armed nothing, on the reasoning that there was no session to
repair — but an exchange needs no session to run, and "no key" is not a milder
version of "the wrong key", it is the same dead link.

Guards: `key_confirmation_tests` in `src/crypto/session.rs`, including
`adopting_a_key_before_the_peer_has_it_breaks_one_direction` — the old behaviour
kept as a running null control, because the fix and the defect differ by one
enum value and a test that cannot tell them apart is not a test.

**What this does NOT fix.** A decrypt failure still ends the request it lands
on. The repair arms in the same call and completes in a round trip, but by then
`failover_segment` has already exhausted a segment that usually has no standby
(every single-peer delegation, by design) — so the user sees `Segment 0 failed
with no standby available`. Making a known-transient, known-self-repairing
failure survivable is separate work: see `docs/FUTURE_WORK.md`.

**From the rules file (moved 2026-10-02):**

`SessionManager::remove_session` moves the live key into `retired` — openable,
never sealable, for `PREVIOUS_KEY_GRACE`, carrying its own replay window — and
`open` falls back to it after the current and superseded keys, including when
there is no session at all.

**It runs on every full disconnect, with no exemption.** An active pipeline is
not a reason to keep a session: `active_pipelines` is the COORDINATOR's map, so
the serving peer retires its own either way and comes back on a different key,
and `establish_session` is idempotent — nothing repairs the mismatch.
`a_disconnect_retires_the_session_even_mid_pipeline` in
`tests/repo_consistency.rs` fails the build on a gated call.

**A session the peer cannot open repairs itself.** A failed `open` calls
`request_rekey` (inside `open`, so every decrypt site inherits it) and
`key_rotation` performs one rate-limited ephemeral exchange — including when
this node holds NO session for that peer, which is the same dead link, not a
milder one. **The forward it refused is sent again once that repair lands**:
the refusal carries `ForwardRefusal::Undecryptable` (the `0x06` result
trailer, gated on `features::FORWARD_REFUSAL_REASON`) and the coordinator's
`wait_for_result` resends on `rekeyed_since` — `arch-scheduling.md`.

**The refusal names the forward it refuses** (2026-10-18, FUTURE_WORK #303).
`refusal_for_undecryptable` built a bare `LayerResult::error` — no
`answers_step` — while every other answer a serving node sends names its step.
For an unstreamed forward that was harmless: its wait is keyed by the request.
A STREAMED forward's wait — a prompt piece (#171), a streamed verify — is keyed
by its number (`WaiterKey::of_result` ← `answers_step.stream_seq`), so the
refusal found no waiter and was dropped at `resolve_pending_layer_result`
(debug only), and the resend above never happened: the piece sat out its
segment deadline. Found by #252 (b)'s `split_rig.sh peerkv` run (B failed the
10th of a 5097-token prompt's pieces with no session for A — why is #304), then
reproduced on purpose with `SWARMLLM_FAULT_REFUSE_DECRYPT=3 split_rig.sh
refusepiece`: **503 after 403.8 s** (two 105 s segment timeouts, a re-plan, A
never saw the refusal). Now the refusal carries `LayerForward::step` — the one
construction, also used by `handle_layer_forward` and `RefusalAddress::of` — and
the same rig answered **200**: the refusal reached A's wait 189 ms after the
piece was sent, the link re-keyed 28 ms later and the piece went again (A took
the refusal: 1, timed out: 0, re-planned: 0). The step comes from the frame's
cleartext, so it is the claim of the peer it goes back to (both callers answer
on the connection the frame came in on), and the waiter is still pinned to that
peer. Test: `a_refused_prompt_piece_reaches_the_wait_for_that_piece` (over the
wire codec and the delivery choke point; red without the step).

→ `docs/invariants/network.md`

### An aged-out session is retired and re-keyed, like a disconnected one (2026-10-20, #304)

**What happened.** On the 2026-10-18 `split_rig.sh peerkv` run, B opened nine of A's prompt
pieces and failed the tenth with `had_session=false had_previous=false had_retired=false`, no
disconnect at info. By elimination in `crypto/session.rs`, the path that leaves all three empty
while the link is up is `evict_stale`: every 600 s it DESTROYED each session older than
`MAX_SESSION_AGE` (600 s). A session reaches that age only when no rotation landed in the time
(each install resets `created_at`; one attempt per 600 s, no retry), and nothing told the peer —
it went on sealing with the key, so its next message opened under nothing, and this node could not
seal to it at all (`NoSession`) until something re-keyed. WireGuard's scar is exactly this: it
re-keys at `REKEY_AFTER_TIME` (120 s), retries every `REKEY_TIMEOUT` (5 s), and refuses the key
only at `REJECT_AFTER_TIME` (180 s) — the rejection is never the first sign. (Whether this was
that run's cause is not proven — its logs are gone; it is the one path that fits without a
disconnect.)

**Now.** `evict_stale` retires an aged-out session exactly as `remove_session` retires a
disconnected one — into `retired`: openable, never sealable, its own replay window, for
`PREVIOUS_KEY_GRACE` — and returns those peers; the rotation task's eviction arm starts one
ephemeral exchange with each (`initiate_exchange`), logging `DIAG: re-keying sessions no rotation
renewed`. The key stops SEALING at the same age as before; it may OPEN for up to 180 s more, as a
rotated or disconnected key already does. The removal re-checks the age under the entry
(`remove_if`), so a rotation that installed between the scan and the removal keeps its session.

**What a change must keep.** No path ends a key the peer may still be using without a grace window
to read it in and a fresh exchange to replace it. Test:
`a_session_that_ages_out_still_opens_what_the_peer_sealed_with_it` (red with the retirement
switched off: the peer's message fails to open). The same review fixed `install_with_window`'s
vacant arm, which started a fresh replay window for a key promoted into an empty slot — the
confirming frame could open twice (`the_confirming_message_cannot_be_replayed_after_the_session_aged_out`).

## A disagreement nobody can read is not an instrument

(2026-09-13.) **`state.models.disputed_shards` is the record of "we checked,
we disagree, and we are keeping our copy"**, written and cleared only through
`SharedState::note_shard_disputed` / `clear_shard_dispute`. (Moved 2026-10-03
to `ModelRegistry::bytes_disputed`, which also keeps the hash the bytes DO have —
it is what the node announces for them; § "One upload per model id". Since
2026-10-11 a check that PASSED goes through `note_shard_verified`, judged against
the hash the manifest names now, never a bare clear — door 6 there, #224.)

**Why it exists.** `mismatch_policy` (the rule above) stops a node destroying
its own bytes on a hash the model's origin never backed. It does not settle the
argument, and settling it is open work whose stated precondition is *how often
this fires in the field*. That precondition could not be met by anyone: the
count was a `u32` local to the startup verification task, logged once per
daemon run and dropped. Nothing on the dashboard, nothing in the diagnostics
report a reporter pastes, nothing in the API. The safety net shipped in
v0.3.177 was therefore field-unverifiable by construction.

**What a change must keep.**

- **Not `shards_needing_repair`.** `complete_pending_shard_fetches` begins by
  treating any shard whose file is on disk as already repaired and clearing the
  mark — and a disputed shard is on disk by definition. Marking one fetches
  nothing. The quarantine path only ever worked because it deleted the file
  first, and the first cut of the .177 fix called it anyway and claimed a
  settlement that could not happen.
- **Cleared on every successful verify and every quarantine**, not only where a
  dispute is known to exist. `DashSet::remove` on an absent key is free, and a
  clear that has to be predicted is a clear that gets forgotten. A quarantined
  shard is repaired, not disputed.
- **The diagnostics section prints at zero.** A pasted report saying `0` is a
  measurement; one that says nothing is not, and the whole point is to find out
  whether this ever happens.
- **The read self-evicts.** `SharedState::disputed_shards_now` drops any entry
  whose file has since gone, and both the count and the report go through it. A
  dispute ends three ways — a later check passes, the bytes are quarantined, or
  the file stops being here (the user deletes the part, `delete_model` takes the
  lot, auto-manage prunes it). The first two clear where they happen; the third
  is three call sites today and every future one would have to remember. A
  stale entry is not harmless, because this set exists to MEASURE how often
  disputes occur: a phantom inflates the figure the settlement decision turns
  on, and the report prints it as real. Same shape as `shard_in_backoff`, which
  self-evicts on read so the map stays bounded with no dedicated sweep and no
  obligation on code that has not been written yet.
- **The two outcomes are two events.** `verification_failure_event` and
  `verification_summary` are pure so their truth tables are pinned, because in
  both cases the branch existed in the code and was not carried through to the
  message the user reads:
  - The rescan emitted `shard_verification_failed` with a red error toast for a
    KEPT shard. `kept` was computed one line above and used only in the log.
    That key translates as "A model part failed its integrity check —
    re-downloading automatically" — false twice on this path — so the one case
    where the node deliberately stands by a possibly-last copy was reported as
    a fault with an automatic repair under way. The obvious action for the
    reader is to delete the shard, which is the destruction the policy exists
    to prevent.
  - The startup sweep's summary carried `verified`, `quarantined` and
    `unchecked` but not `disputed`, so a node keeping disagreeing bytes
    announced "Verified 20 shards". Same mistake as the one the `unchecked`
    counter was added to fix, one field later — a verifier that reports work it
    did not do reads as assurance.
- **Orange, not red.** The node is behaving correctly and deliberately;
  colouring it as a fault is what pushes an operator into the destructive
  action.

Settlement designs and the decision criteria: `docs/FUTURE_WORK.md` § "A
disputed shard is kept but the disagreement is never settled".

## The activity list reports a TRANSITION; the log may report every message

Three defects on 2026-09-14, all the same shape: a repetition lesson learned for
a **log line** and not carried to the **activity list**, which is the surface a
person actually reads.

The list is a 100-entry ring (`emit_activity`), and it is not only the Activity
panel — it is the replay a dashboard receives when it opens, and the "recent
activity" section of the pasteable diagnostics report. Anything emitted per
protocol message therefore does not merely add noise; it empties the ring of
everything the user did. Measured on the deployed .181 binary: **102 of 114
entries** were peers announcing parts.

The three, and what each already knew:

- **`shard_announced`** fired once per MODEL on every announcement.
  `note_build_tag`, one function below the holder code, had logged "ONCE per
  transition rather than once per announcement… a peer repeats itself
  indefinitely" since the build filter was written. Fixed by collapsing a
  multi-model announcement into one entry AND gating on a real change; the
  collapse is what bounds it, because a disconnect clears holder records so
  every reconnect is a genuine change for every shard.
- **`peer_connected`** fired on every Identify. `handle_identify_received`
  states at the top that "Identify re-pushes constantly" and gates its
  foreign-peer INFO on a set insert for that reason, then gates its "Peer
  connected" INFO on `connected_node_ids.insert` 350 lines later — and the
  activity event sat between the two, ungated. Three consecutive identical
  "Computer connected: …" entries for one computer was an ordinary sight. Fixed
  by moving the emit INSIDE the same transition gate as the log.
  Guard: `a_peer_connected_activity_entry_is_emitted_only_on_the_transition`,
  positional because that is exactly what the fix is.
- **The dispute count** is the inverse failure — see the section below.

**The rule for a new ActivityEvent:** ask what makes it fire. If the answer is
"a message a peer sends on a timer" or "a handler libp2p re-runs", gate it on a
state change, and prefer one entry per event over one per item inside the event.
The DIAG log beside it is the durable per-message record and is deliberately
untouched — `daemon::dispatch`'s shard-announce DIAG says so in its own comment.

⚠ **Measure this correctly.** A subscription that replays history on connect
makes the first ~100 messages look like live traffic; the first attempt here
recorded "1.9 events/second" for a node emitting **zero** live in 87 seconds,
and the wrong figure reached a commit message. Discard the connect burst before
calling anything a rate — and note that a rate and a burst want different fixes
(gotcha #613).

**In short** (the rule statement as it stood in `.claude/rules/arch-network.md`). `emit_activity`'s ring is 100 entries, and it is also the replay a dashboard
opens on and the "recent activity" of the pasteable report. An event emitted per
protocol message empties it of everything the user did — measured at 102 of 114
entries. Before adding an ActivityEvent, ask what makes it fire: if that is a
peer's timer or a handler libp2p re-runs, gate it on a state CHANGE and prefer
one entry per event over one per item inside it. Three sites had this wrong at
once, each with the identical lesson already written down for the log line
beside it. The per-message DIAG log is the durable record and stays.

## A count that reads zero while the thing happens is worse than no count

**`disputed_shards` exists so that "this node is serving bytes the swarm
disagrees with" is countable from outside the log**, because how often it
happens in the field is the open question that decides whether to build a
settlement protocol at all (`docs/FUTURE_WORK.md`). The diagnostics report
prints the section even at zero, deliberately: a pasted report saying `0` is a
measurement and one that says nothing is not.

That only holds if every path records. **Three compute `mismatch_policy` and can
land on `KeepBytes`** — `daemon::background::spawn_shard_verification` (startup
sweep), `auto_manage::scan::rescan_local_shards` (rescan), and
`auto_manage::manager::verify_pending_shards` (the drain of
`shards_pending_verification`, i.e. a held shard whose EXPECTED hash changed).
Until 2026-09-14 the third warned and returned.

**It is the path that matters most.** A node with origin provenance never gets
there: `register_manifest` refuses a contradicting claim outright, so no dispute
is created. The nodes that DO reach it are the ones whose manifests came from
peers — which is most of them, and precisely the population the count was added
to measure. Observed on an isolated node: two `A shard we are serving disagrees
with the hash the swarm reports — keeping our bytes` warnings for
llama-3.2-3b, beside its own report saying "shards kept despite disagreeing (0)
— none, every checked shard matches its expected hash".

It cost a real measurement. A reading of ZERO taken from the live node earlier
the same day had been recorded as evidence and had to be withdrawn, because it
could not be distinguished from "the path that would record it is not reached
here" (diagnosis rule 2 — absence of evidence from an incomplete source).

Three things a change here must keep:

- **The clear is unconditional on success**, on all three paths. Clearing only
  where a dispute is known is a clear that has to be predicted, and a predicted
  clear gets forgotten — the entry then outlives the disagreement.
- **Passing `KeepBytes` as a CONSTANT records nothing.** `model::acquisition`
  and `auto_manage::download` use it to ask whether a file is already on disk.
  That is a question, not an acceptance, and the guard keys on *computing* the
  policy precisely so those two stay out of scope.
- **Read through `disputed_shards_now`**, which self-evicts entries whose file
  has gone: a dispute also ends when the shard is deleted or pruned, and those
  call sites do not know about the set.

Guard: `every_path_that_keeps_disagreeing_bytes_records_the_dispute`, verified
to go red on the real pre-fix `manager.rs`.

## A holder record names a BUILD, not just a shard

**`ModelRegistry::shard_holders` filters out holders that positively claim a
different GGUF build**, against `expected_build_tag` — this node's own manifest
hash for that shard. It is the single read accessor for the holder map (~60
consumers), which is why the filter lives there and not at the call sites.

**Why.** A model id comes from a display name (`slugify_model_name`,
deliberately — it unified three disagreeing derivations, #310), so every
independent build of one model collapses into one identity. Three Q4_K_M builds
of Qwen2.5-Coder-7B were live on the swarm at once, within 800 bytes of each
other, sharing not one shard hash. Holder records keyed on `ShardId` alone
pooled them, so the scheduler routed to either: correctness was safe (every
shard is hash-verified before load) but a wrong pick is a guaranteed wasted
transfer of the whole shard. Measured live 2026-09-05 — one peer gossiped
contradicting hashes **556 times** while remaining a routing candidate **14,190
times** (gotcha #406).

Five things a change here must keep:

- **The tag is a per-shard CONTENT hash** (`build_tag_from_hash`), not the
  manifest hash the original design proposed. `merge_known_shard_hashes`
  recomputes a manifest hash locally whenever it recovers one the sender
  lacked, so two nodes on the same build routinely disagree on it — it would
  have produced false mismatches. Shard bytes have no such problem.
- **Our own manifest is the reference, and that is deliberately not a judgement
  about which build is correct.** Our hash is what a download would be verified
  against, so a holder that disagrees with it cannot hand us bytes we would
  accept, whoever is right. That is what makes the filter sound even when we
  have no origin knowledge.
- **Unknown never excludes**, on either side — `build_tags_conflict` is the one
  place that decides, so a caller cannot read "unknown" as "wrong". An older
  peer, a DHT provider record, a local registration and a partial holder's
  all-zero placeholder all land there. Same contract as
  `max_hostable_layers`, and what keeps a rollout routable.
- **A tagless re-announce must not erase a build already learned.** Peers
  re-announce on a timer, so one older-peer refresh would otherwise restore
  the pooling on the next tick.
- **The drop is reported.** `note_build_tag` logs once per *transition*, never
  per announcement — a peer repeats itself indefinitely (556 times here), and
  anything a peer repeats on a timer will be repeated at you for ever. A peer
  silently absent from every routing decision is otherwise undiagnosable from
  outside the process; `conflicting_build_holders` is the programmatic view.
- **Every count a person reads is the FILTERED one, and the drop is explained
  rather than merely applied.** Added 2026-09-14, after the live node showed
  the gap: `qwen2.5-coder-7b-instruct-q4-k-m` had two peers announcing parts of
  it, neither able to serve one, and the model card said three computers had a
  copy. The count came from `all_shard_entries`, which is documented as raw and
  whose own note allowed a consumer that renders "a count for a human" — but a
  count rendered to a human is a claim *to* that human, and this one picks the
  health sentence (`dashboard.say_safe` / `say_at_risk` / `say_only_you`) they
  read to decide whether the model keeps working. Two writers were wrong in the
  same way: `api::admin_models::listing` (`peers_hosting`) and
  `api::websocket::build_stats_message` (the per-shard `holders` in the 2 s
  `stats_update` tick) — and because both land in the SAME dashboard row, the
  unfiltered one did not merely overstate, it made the number depend on which
  writer touched the row last. Guard:
  `a_holder_count_shown_to_a_person_is_the_count_that_can_serve`, verified to
  go red on the real pre-fix `websocket.rs`.
- **"Has a part of it" and "could serve it alone" are two counts** (2026-09-21).
  `peers_hosting` counts a peer holding ANY part. That is right for "who
  contributes" — a split pipeline runs on exactly those peers — and wrong for
  the question a reader actually asks it. A plan logged four holders beside
  `total_standbys=0` and **both were true**: `find_standbys` needs a candidate
  covering the WHOLE segment, and two of those four held 7/9 and 4/9.
  `peers_complete` is BitTorrent's seeder/peer line, and is the count that can
  answer for the whole model.
  Measured on the live node the day it was added: **13 of 15 models** had more
  any-part holders than complete ones, and `thudm-glm-4-9b-0414-q4-k-m` read
  **five holders against one complete copy** — a reader given only the first
  number cannot tell a well-replicated model from a single point of failure.
  ⚠ **The dashboard's health badge was already correct** and was deliberately
  left alone: it is computed per SHARD, so `say_safe` is reached only when every
  part has ≥2 holders — a state in which the model genuinely is safe however few
  peers hold all of it. Swapping the count there would have understated it. The
  defect was the catalog, not the sentence. **Fourth firing of "a count is not a
  statement about X"** — #451 (coverage), #464 (capacity), #465 (per-segment
  availability). Guards:
  `a_model_listing_reports_who_has_a_part_and_who_has_all_of_it` plus a planted
  violation, and `complete_holders` is a pure helper so the vision sentinel and
  the empty-denominator case are unit-tested rather than argued.
  ⚠ **`u32::MAX` (mmproj) is stripped inside `complete_holders`, not by its two
  collection sites** — counted in the denominator it would leave every peer of
  every vision model incomplete for ever, and a rule two sites must remember is
  one a third will not.
- **A count that silently shrinks is worse than one that is too high**, so the
  peers dropped are reported next to the ones kept: `peers_other_build` rides
  beside `peers_hosting` in the model listing, and the card says "N other
  computers have a different version of this model, so their parts do not fit
  yours." `ModelPeerCounts` carries the pair precisely so a call site cannot
  supply one without the other. The one deliberate exception is
  `api::admin_hf::count_unique_shard_holders`, which answers "how many copies
  exist in the swarm" for a model the user has not downloaded yet — there a
  different build is still a real copy, and it is a no-op anyway because an
  absent local manifest means `BUILD_TAG_UNKNOWN`.

**`model::manifest::shard_announce` is the ONE constructor for
`ShardAnnounce`**, for the reason the "one invariant, N paths" rule gives: a
site that forgot the tag would send an announcement claiming nothing, which is
indistinguishable on the wire from an older peer — so a missed site is
invisible rather than merely wrong. Adding a field extends the helper, not the
eight call sites. `shard_announce_is_built_in_one_place` fails the build on a
bare literal.

**Switchable in the field**: `SWARMLLM_BUILD_FILTER=0` restores the old
behaviour. This is a swarm-wide protocol change and the filter can in principle
leave a model with no holders — correctly, since none of them could give us
bytes we would accept, but a node in that state used to reach the model via a
failed transfer and an origin refetch. The hatch is for diagnosing that without
a downgrade, the role `SWARMLLM_KV_RECONCILE=0` plays for #462.

**What it also closed, which the original write-up got wrong.** That entry said
"correctness is safe — every shard is hash-verified before load". True for a
model assembled on ONE node. In a distributed pipeline each node verifies its
own shards against its own manifest and **nothing compares the build between
segments**, so a chain could run layers 0-10 from one build and 10-20 from
another with both sides passing. Not garbage — both are quantisations of the
same model — but neither model's output, and silent. Closing it directly needs
a build discriminator carried per segment; that is the residual if the filter
is switched off.

**Still open**: the reverse index (`node_shards`) is unfiltered, which is
correct today because every consumer reads it about the LOCAL node. A consumer
that asked it about a peer would bypass this filter.

**From the rules file (moved 2026-10-02):**

**`ModelRegistry::shard_holders` filters out holders that positively claim a
different GGUF build**, against `expected_build_tag` — this node's own manifest
hash for that shard. It is the single read accessor for the holder map (~60
consumers), which is why the filter lives there and not at the call sites.

⚠ **"Holds a part" and "could serve it alone" are two counts, and the listing
reports both.** `peers_hosting` counts ANY part — right for "who contributes",
since a split pipeline runs on partial holders, and wrong for every question
about serving the model whole. `peers_complete` (BitTorrent's seeder/peer line)
is the one that can answer. A plan logged four holders beside
`total_standbys=0` and both were true; **13 of 15 models measured had more
any-part holders than complete ones.** Fourth firing of "a count is not a
statement about X" (#451 coverage, #464 capacity, #465 per-segment).
⚠ The dashboard health badge is per-SHARD and was already correct — do not
swap its count, which would understate a genuinely safe model.

**`all_shard_entries` is the RAW map, and a count rendered to a person is a
claim to that person.** Anything that shows or decides on a holder count asks
`shard_holders` per shard; narrowing to `contains(&local_node_id)` is the one
shape unaffected. Two writers of the same dashboard row had it wrong at once —
`peers_hosting` and the WebSocket `stats_update` tick — so the number changed
with whichever wrote last. **And the dropped peers are reported, not silently
subtracted**: `ModelPeerCounts` carries `servable` and `other_build` together
so neither can be supplied alone. Guard:
`a_holder_count_shown_to_a_person_is_the_count_that_can_serve`.

→ `docs/invariants/network.md`

## Completing libp2p Identify does not make a peer one of ours

**`network::manager::identify::peer_speaks_swarmllm`** is the single answer to
"is this libp2p node a SwarmLLM node?", and it is gated at the one point where
Identify turns a connection into a peer — BEFORE the Kademlia insert, so a
foreign node never enters the routing table either.

**The trap.** libp2p's `identify` protocol is `/ipfs/id/1.0.0` — universal to
every libp2p node on the internet, IPFS and every other rust-libp2p project
included. `handle_identify_received`
registered a peer on the strength of it alone: minting a `NodeId` from the
peer's Ed25519 key, establishing an encryption session, and counting it in
`connected_node_ids`, the number the dashboard shows. The field that carries
the peer's own statement of what it speaks — `info.protocols` — was never read
anywhere in the codebase.

Measured on the live swarm 2026-08-25/26 (gotcha #396): five foreign nodes on
Linode, port 4001, relaying through one another, appeared in every node's peer
list with no version, no shards and no latency but `healthy=true`. They
identify as `openhydra/0.1.0` on `rust-libp2p/0.45.0` — port 4001 is the
libp2p convention and identifies nobody, so reading IPFS into it was a guess;
the rejection log line reports `agent_version` precisely so the next one does
not have to be guessed at. Each one's
first real SwarmLLM request answered `OutboundFailure … The remote supports
none of the requested protocols` — the peer saying so in our own log, one
second after we adopted it. They arrive via **PEX**, which dials an address
without asking whose it is, so it spreads: a brand-new node with an empty data
directory acquired all five within 90 seconds.

**Both halves are load-bearing.** Declining to register is not sufficient:
`handle_connection_closed` re-dials any peer with no registry entry, on the
assumption it disconnected before Identify ran. So skipping registration alone
trades a wrong peer-list entry for an endless dial loop — worse, and silent.
`NetworkManager::foreign_peers` (bounded by `MAX_FOREIGN_PEERS`) records the
verdict, and BOTH that re-dial branch and the PEX dial loop consult it. A new
path that dials a peer learned from an untrusted source must do the same.

**Safe to gate** because `/swarmllm/id/1.0.0` has been the identify
`protocol_version` since the first P2P commit, so no released node fails it;
the protocol-list arm is the belt-and-braces for a future build that changes it.
Match the namespace as a PREFIX, never a substring — the peer controls those
strings.

**Declining to register is still not sufficient, and the second half needed a
third.** Not re-dialling was covered by `foreign_peers`, and every one of the
dial sites now routes through `NetworkManager::dial_checked`
(`every_dial_goes_through_the_foreign_peer_gate` in `tests/repo_consistency.rs`
keeps it that way) — **though "every" was wrong when this was written: the test
matched `self.swarm.dial(` and `discovery::bootstrap_peers` was a free function
taking `&mut Swarm`, so the one site that mattered was invisible to it for
another release (gotcha #405). The pattern is now both forms, comment lines
excluded, with the loopback probe named as the single exception.** And the node
*still* opened 5-6 connections per foreign peer
in seven minutes, each closed 43 ms later by this gate and then re-established.
`dial_checked` refused none of them across two runs, which is the measurement
that matters: **the dials come from inside libp2p, not from us.** Which behaviour
was never pinned down and no longer needs to be — `SwarmBehaviour::blocked_peers`
(`libp2p::allow_block_list`) refuses both directions at the swarm level, and
`handle_identify_received` blocks the peer before disconnecting it. Measured
5/6/6 connections → **1/1/1**, one unavoidable first contact each, healthy peers
unaffected.

**The general rule**: completing a handshake that everyone speaks proves nothing
about who you are talking to. Before treating a successful negotiation as
identity, ask which population could also complete it.

## One dial per PEER, never one per address

**`NetworkManager::dial_bootstrap_peers` + `discovery::plan_bootstrap_dials`**
are how bootstrap and cached addresses are dialled. Group by target peer, one
`dial_peer(peer, all addresses, ..)` each — it builds the `DialOpts` and calls
`dial_checked` — with `PeerCondition::DisconnectedAndNotDialing`. The one
second dial is a circuit held for its relay's connection and released with
`Disconnected` (#576, § "A circuit is dialled once its relay is connected").

**Why per-address dialling is wrong, not merely wasteful.** A bare
`swarm.dial(addr)` carries no `PeerCondition`, so libp2p's per-peer dedup cannot
see it, and it does not reach `dial_checked`, so the foreign-peer gate does not
apply either. `discovery::bootstrap_peers` did exactly that, once per address,
on every discovery tick. A peer cached at two addresses (TCP + QUIC) therefore
got two simultaneous dials whenever it was momentarily disconnected; with
request_response's own dial that reaches `max_connections_per_peer = 3`.
The vendored rr layer then spreads sends across all three (ranked, but ranked
among connections that should not all exist), and one that has quietly died
swallows its share until the failure rule (20 consecutive, or 8 after 90 s of silence) closes the peer entirely. Measured
paired against an unpatched node, same swarm, same 43 minutes: **13 connection
establishments to one peer against 3** (gotcha #405).

**It costs nothing.** `libp2p_swarm::connection::pool::concurrent_dial` is a
`FuturesUnordered` — one dial attempt RACES every address it was given, bounded
by `dial_concurrency_factor`, and yields exactly one connection. Handing one
attempt every address is the same parallelism; it just stops keeping the losers.
Do not "restore" per-address dialling for latency.

**Peer exchange dialled per address too, and it chose the TRANSPORT** (2026-10-23).
`handle_pex_response` dialled each listed address alone, so a peer's second address
was refused as "already dialling", and the first one listed decided TCP or QUIC for
the connection's life. Nothing later adds a QUIC connection: Identify gives Kademlia
only the connected address. Every fresh rig node of `realdelay.sh` reached the
Melbourne peer over TCP (6 of 6), while the live node used QUIC to it. Over TCP that
means Cubic and slow start after idle, not quinn's BBR (§ "A burst is paced by the
link"). The real-link flow measurements of 10-22/23 ran on those TCP connections.

Two causes:
- **Per-address dialling.** It now groups through `discovery::group_dials_by_peer`.
- **The sender's address cap.** `PeerInfo::addresses` took the first 8 Identify
  addresses AS ADVERTISED. The Melbourne peer advertises 12 (loopback, two Docker
  bridges, Tailscale, LAN, public; TCP and QUIC each) in a different order every
  time, so either public address could fall past the eighth. It never reached peer
  exchange, which forwards public addresses only.

`helpers::addresses_worth_passing_on` ranks the addresses before the cap: public,
then private, then this host's own (kept for nodes on one host, but first to fall);
direct before a circuit; QUIC before TCP. This is go-libp2p's `DefaultDialRanker`
order: QUIC first, TCP 250 ms later (RFC 8305), relays after both.

Measured with fresh probe nodes beside the live node (`pexrace.sh`, `pexab.sh` in
the session scratchpad):
- **Grouping alone, sender unfixed:** TCP in 3 of the 3 runs where peer exchange
  dialled first. The sender's list held only the TCP address.
- **Both fixed:** a fresh node bootstrapped from a fixed node dialled peer exchange
  first in 4 of 4 runs. Each dial carried both public addresses, and the connection
  was QUIC 4 of 4. That includes the 3 runs whose first list came from the unfixed
  live node with TCP first, so the race goes to QUIC (1 round trip to connect,
  against TCP's 3 or more).
- An older sender's list still holds both public addresses only by chance, so the
  ranking pays as the swarm updates.
- Tests: `a_peer_listed_at_tcp_then_quic_is_one_dial_carrying_both`,
  `both_public_addresses_survive_the_cap_quic_first` (the observed 12-address list,
  public QUIC ninth).

**It pays only once the SENDERS run it — and the first sender is the anchor** (2026-10-23,
the real link after the fix). Fresh harness nodes on main still reached the Melbourne peer
over TCP in 4 of 6 arms (`realquic.out`): every node's first peer exchange comes from the
bootstrap anchor, which ran 0.3.247, and its list carried the peer's TCP address alone (its
own pre-fix cap). The fixed receiver dials what it is handed. QUIC won only where another
dial (`relay_providers`, from the record's full list) went first. The probe above "passed"
because its sender was a FIXED node. So the cause clears as peers update — every peer
within minutes of a release, the anchor when its owner updates it by hand.

**Confirmed once the anchor ran it** (2026-10-24, anchor `bfbfeebc` on 0.3.249). A fresh
node (new identity, the released 0.3.249 binary, mDNS and UPnP off, 4 minutes) got the
anchor's peer exchange 0.4 s after connecting: 8 peers, each one dial with the
`/udp/…/quic-v1` address FIRST and the TCP address after. It reached Belgium and Melbourne
over QUIC within the same second. One Italian peer came with a TCP address alone and timed
out. Every remote connection of the live node was QUIC. FUTURE_WORK #330 waits on its
trigger.

**And it is worth 23% on a split**: forcing the transport by bootstrapping from the far peer
at ONE transport (`BOOT=quic|tcp`, `~/swarmllm-318/harness/realtransport.sh`; one binary,
arms ABBAABBA, 2 x 400 greedy tokens each, the 7B split TH↔AU at ~390 ms, coder-1.5B Q8_0
drafter): **QUIC 16.68 tok/s (15.6-18.2), TCP 13.52 (9.5-16.3)**, flow misses lower over QUIC.
TCP's round-trip reading also came out twice the link (784-794 ms against 391) in 3 of 4
fresh arms — the ack of the warm-up's ~160 KB prompt forward timed through slow start; QUIC
read 391-399 in every arm. A connection that landed on TCP stays there: libp2p never
migrates, and the request-response patch's ranking (fewest unanswered, then answered
before, then oldest) would never pick a second, newer QUIC connection — FUTURE_WORK #330.

Three rules a new dial site must follow:

- **Read the peer from the LAST `/p2p/` component** (`target_peer_from_address`).
  A relay circuit is `…/p2p/<relay>/p2p-circuit/p2p/<target>`; the first names
  the RELAY, so every gate then asks about the wrong node and the dial asks
  libp2p to reach the relay at an address belonging to someone else. This was
  wrong in two independent places.
- **Do not weaken the condition.** `PeerCondition::Disconnected` asks only
  whether a connection is ESTABLISHED, so two dials issued before either
  completes both pass. `DisconnectedAndNotDialing` is libp2p's own default and
  our code had explicitly opted out of it at three sites. **The mDNS site keeps
  the weaker condition deliberately** — a LAN rediscovery must be able to
  override a stale bootstrap attempt; that one has a documented reason and the
  WAN paths did not.
- **Never dial yourself.** `dial_checked` refuses it for every source. A third
  party hands your own address back — PEX relays whatever its registry holds,
  and a circuit terminating at you names you in its last hop — and the
  sender-side self-filter cannot help, because the sender is someone else.
  libp2p refuses these, so nothing broke; it was 223 wasted dials in 45 minutes
  that nothing surfaced.

**Dial attribution is logged at DEBUG** (`site` field in `dial_checked`), not
TRACE. Two investigations have turned on "was that dial ours?" and both had to
rebuild to answer it; the second only found the self-dialling because the
instrument was finally there to say so.

## An address another computer answered at is forgotten for the peer it named

**Rule.** A dial that fails `DialError::WrongPeerId` — the handshake at the address answered as ANOTHER computer —
forgets exactly that (peer, address) pair, in Kademlia's routing table and in the peer registry
(`NetworkManager::forget_address_answered_by_another`, called from the `OutgoingConnectionError` arm through
`dht::pair_proven_wrong`). Peer exchange skips this node's own id.

**What it replaced (#155, 2026-11-01).** In 4 h this node made 3,148 dials that failed "Unexpected peer ID": every
one to an identity that had once listened on this machine's own port 8800, so every one was a handshake with
itself (3,026 "Local peer ID" refusals on the listening side, ~12 a minute). None was attributed by `dial_checked`
— they were Kademlia's own lookup dials, each burst right after a `Kademlia` event. The LAN box, holding the same
identities at this machine's LAN address, opened 1,540 connections here in the same window and closed each at
once (its `WrongPeerId`; inferred — it logs at INFO). The cause is in the pinned source: libp2p-kad 0.48's
`on_dial_failure` calls `address_failed` only for `DialError::Transport`, and `address_failed` keeps a peer's LAST
address "to avoid (temporary) loss of network connectivity". A dead identity whose only address now belongs to
another computer therefore stays in the table, is dialled by every lookup that picks it, and is returned to
every node that asks — the hairpin through this house's router delivered the public form here too.

**Why it is safe.** Only the handshake proves the pair wrong, so a timeout or a refusal forgets nothing (an
unreachable address may come back). A computer answering at an address can make us forget only pairs that name
THAT address. The opposite design — backing off the PEER after a wrong answer — is not safe: anyone answering at
an address they control could name any peer there and block our dials to it. go-libp2p backs off per (peer,
address) (`DialBackoff`), which is the shape a further step would take.

**What it did not reach — measured, and closed by #413 (2026-11-06, `network::manager::stale_peers`).** Through
a restart of the LAN box at `-v`: 418 "Unexpected peer ID" dials in 25 s to 29 dead identities (all answered by
this machine's live node), only 8 from that node's own cache and 21 from other nodes' lookup answers; a fresh
node with an EMPTY cache dialled 33-48 of them 67-74 times in 90 s. Two gaps:
- **The forget never reached the disk.** `peer_cache::merge_for_save` carries every stored entry into each save,
  so a pair forgotten in the registry came back at every start, and `dial_bootstrap_peers` seeded it into
  Kademlia again. Now the pairs proven wrong this run (`ProvenWrong`) are dropped on read
  (`dialable_peer_cache`) and on save (`CacheWriter::save`'s `forget`, applied to the STORED entries only — an
  address a connected peer is known by is live). Still per (peer, address). A connection clears its peer's pairs
  (`ProvenWrong::reached`, as go-libp2p clears a peer's dial backoff): kept, a pair dropped a returned peer's live
  address from every save (pre-commit review). `LastReached` stays bounded by dropping its older half and counting
  a peer without a time from the newest dropped one (`floor`), never from the start — so a dropped time only ever
  delays an eviction.
- **Nobody evicted the dead.** libp2p-kad 0.48 evicts only when a bucket is full and keeps a last address, so an
  internet peer that cannot reach a LAN address keeps the identity for good and answers lookups with it. Now a
  peer out of reach for `UNREACHABLE_FOR` (1 h, since its last connection closed or the node started —
  `LastReached`) leaves the table on its next failed dial (`leave_the_table_if_out_of_reach`: a transport error
  or `WrongPeerId`, never `Aborted`/`Denied`), and the cache stops seeding it (it is still dialled; Identify puts a
  connected peer back). This evicts a PEER, but on its own unreachability over an hour — something a third party
  answering at one address cannot fake while the peer connects to us, and cannot extend past what its answers
  already did (they already failed the dials). Prior art: Kademlia's stale contacts; go-libp2p-kad-dht's refresh
  evicts failing peers (#283). The per-(peer, address) dial backoff go-libp2p has is out of reach: Kademlia
  supplies its addresses inside the swarm (`handle_pending_outbound_connection`, invisible to another behaviour)
  and the swarm builder wraps no transport but the bandwidth meter.

- **A restart gave every dead identity a fresh hour** (#472, 2026-11-17). Counted from the node's start, a peer
  last reached days before was "out of reach for under an hour" again after every restart: the cache seeded it into
  Kademlia's table, and every peer's refresh walks handed it round. On 11-17 three peers each opened 56-187
  connections here that closed 0.2 ms after the handshake, for ~1 h after each one's restart (~460 a day; each one
  handshake, ~1 MB a day here, nothing a user felt). Now the cache keeps when each cached peer was last reached
  (tree `peer_reached`, written with the addresses by `CacheWriter`, the connected peers at the save's time, the rest
  from `LastReached::stamps`, the newest of disk and loop winning — `peer_cache::entries_to_keep`), and
  `LastReached::seeded` starts from it: a peer last reached an hour or more before this run is out of reach at once
  (`gone`), one reached minutes before keeps the rest of its hour, one with no time counts from the start as
  before. `prune` moves a time past the hour into `gone`, never back to the floor (a seeded time would read fresh
  again). **And the cache lets a peer go** once unreached for `peer_cache::CACHE_FORGETS_AFTER` (14 days; Bitcoin
  Core's addrman forgets past its 30-day horizon, `IsTerrible`, from times it keeps in `peers.dat`) — before, an
  entry left only when the 200 cut it — and orders the departed most recently reached first, so the cut takes the
  longest gone. An entry from before the times were kept is dated by the first save that sees it (late, never
  early). Tests: `a_peer_last_reached_before_this_run_keeps_its_time`, `a_pruned_or_reached_peer_reads_what_it_should`,
  `a_peer_unreached_for_two_weeks_leaves_the_cache`, `the_departed_are_kept_most_recently_reached_first`. It fixes
  a node's OWN seeding: the swarm stops handing the dead round as its nodes update.

Re-count a fresh probe node's "Unexpected peer ID" a day after the release carrying #413: the swarm sheds the
dead identities only as its nodes update.

Test: `an_address_another_computer_answered_at_is_forgotten_for_the_peer_it_meant` (feeds the real event through
`handle_swarm_event`; red with the call removed).

From the rules file (moved 2026-11-29):

A dial that fails `WrongPeerId` proves the (peer, address) pair wrong: `NetworkManager::forget_address_answered_by_another` (from `dht::pair_proven_wrong`) removes exactly that pair from Kademlia, the peer registry and the peer cache (`stale_peers::ProvenWrong`, #413). Never back off a PEER on it. A peer evicts only on its OWN unreachability: out of reach for `stale_peers::UNREACHABLE_FOR` (across a restart too: `LastReached::seeded`, #472), its next failed dial (a transport error or `WrongPeerId`, never `Aborted`/`Denied`) takes it out of Kademlia (`leave_the_table_if_out_of_reach`) and `dial_bootstrap_peers` stops seeding it; Identify puts a connected peer back (#413).

## Peer Cache: storable vs dialable

`network/peer_cache.rs` answers two different questions and they must not be
conflated:

- **`filter_storable(addrs, local_peer_id)`** — what is worth *keeping*. Drops
  only what is junk under any circumstances: not remotely reachable
  (`addr_is_remotely_reachable`), or routing through our own peer id in ANY
  `/p2p/` hop (the relay position of a `/p2p-circuit`, not just the target).
  **Keeps private addresses regardless of where this node currently is** — a
  laptop saving its cache on a hotspot must not permanently lose the LAN peers
  it had at home. Used by `save_peer_cache`.
- **`filter_dialable(addrs, local_peer_id, local_addrs)`** — what is worth
  dialling *from here*. Everything `filter_storable` does, plus a peer's
  RFC1918 / CGNAT / IPv6-ULA addresses are dropped when EITHER: (a) our own
  reachable addresses contain no private address (`local_is_public_only` — we
  can't route to anyone else's private network), OR (b) **the peer itself
  advertises a publicly-reachable address** (`peer_has_public` — then its
  private addresses are its own LAN/Docker bridge and we reach it publicly
  instead). Used by every dial path and by `GET /api/admin/diagnostics`.

  The `peer_has_public` clause is the **Docker fix** (2026-07-23): a Docker
  node advertises its container bridge `172.17.0.1` alongside its real public
  IP, and `172.17.0.1` is not globally unique — it is the Docker gateway of
  *whichever* host dials it, so a dial loops back to the dialer's own node
  rather than failing cleanly (confirmed live). A peer with a public address is
  reached there; its private noise is dropped even when we are on a LAN too.
  A peer with ONLY private addresses (no public) is still kept, so the home
  two-machine / pool case is untouched — those peers are additionally found via
  mDNS regardless.

**`local_addrs` empty means "not bound yet", NOT "public."** `listen_multiaddrs`
is empty until the swarm finishes binding; a node seconds into starting that
concluded it was a public server would discard every LAN peer it had, breaking
the home two-machine and pool cases the cache exists for. So the
`local_is_public_only` clause treats empty as unknown → keep. The
`peer_has_public` clause is independent of local context: it keys on the peer's
own addresses, so it correctly drops a public-capable peer's Docker/LAN noise
even at startup.

**A computer keeps its newest 8 addresses, in the cache and in Kademlia's table (2026-12-29, FUTURE_WORK #805).**
A home connection whose provider hands it a new address every day or two is known by a new pair each time. The cache
merges what it held into every save and lets an entry go only with its computer (14 days unreached), so one seen daily
kept them all, and every start seeded them into Kademlia's table, whose answers carry a computer's whole list. Asked
over the wire on 2026-12-28, this node named 6 computers with 13, 1, 9, **73**, 26 and 4 addresses: the 73 are one
computer's, from more than 30 networks, TCP and QUIC each. An answer took 8.2 KB (2,484 in 3.6 h, 20.5 MB); a node that lost
it dials the list 8 at a time (`dial_concurrency_factor`), most of it somebody else's connection by now; and it took a third of the cache's 200 places.
Now `peer_cache::ADDRESSES_PER_PEER` (= `PEER_ADDRESSES_KEPT`, the registry's own limit) holds in `newest_of_each_peer`
(on save, and on read for a cache an older build wrote) and in `stale_peers::past_the_newest`, run at every
`RoutingUpdated`. The two list in opposite orders: the cache newest first (connected before stored), the table in the order added, so
the seeding goes in backwards. A `/dns*` address is not dropped from the table: a name follows its computer. An address
in the table is not moved up when it is used again, so one that came back can go before a later one; the next connection
adds it again. Tests `a_computer_whose_address_keeps_changing_keeps_only_its_newest`,
`the_routing_table_keeps_a_moving_computers_newest_addresses`. **Prior art**: `libp2p-peer-store` 0.1 keeps 8 a peer
(`record_capacity`), the least recently added going first; libp2p-kad's own list has no limit and drops an address only
when a dial of it fails, which never happens to a computer that is connected.

Nothing in `src/pool/` reads this cache — pools route through `pool_state` /
`allowed_node_set` — and mDNS discovers LAN peers independently, so a LAN pool
has a second route back regardless.

Retraction of a peer's *shard* claims is a different mechanism entirely; see
`ShardAnnounce.complete_for_models` below.

## ModelRegistry Holder Counts

**`merge_dht_providers` is the one writer of `shard_holders` that cannot remove
a holder** — it loops `record_shard_holder` over a DHT `GetProviders` result.
That matters because a provider record outlives the fact it asserts: this node
keeps one for 12 h and republishes every 4 h (`network::behaviour::KAD_*`, #91
(2f); it was 1 h / 20 min), and other peers serve it, so a node that
deleted or lost a shard is still advertised as holding it for hours. An
add-only writer wins every disagreement with a writer that removes, and its
cadence decides how fast.

Measured live 2026-08-22 on a three-way split (gotcha #364): the holder
retracted shard 2 correctly and re-announced its reduced holding every 5 minutes
(`Peer retracted shards it no longer hosts … dropped=1`, six times), the
coordinator re-merged the stale DHT record every few seconds, and every request
was then scheduled onto a node without those weights — `503 Segment failover
exhausted`, indefinitely, while a healthy node holding exactly that shard was
never considered. **Retraction alone is futile when something re-adds the claim
faster than it is withdrawn** (same shape as #163).

So `ModelRegistry::retracted_claims` records what a holder has withdrawn, and
`merge_dht_providers` skips a (shard, node) pair found there. Two halves that
must stay together: `record_shard_holder` CLEARS the entry, so a node that
genuinely re-acquires the shard is believed the moment it announces that itself;
the DHT path must NEVER clear it, which is the entire point. Honoured for
`RETRACTION_HONOURED_SECS` (26 h — deliberately longer than the provider
record's own life, or the record simply wins again at the end of the window).

A new writer of `shard_holders` fed by anything other than the holder's own word
must answer the same question first: can it remove, and if not, what stops it
resurrecting something already withdrawn?

`ModelRegistry::shard_holders` caches at most `MAX_HOLDERS_PER_SHARD = 50`
holders per shard (LRU-evicted, local node never evicted). This is the
**routing oracle** — pipeline scheduler, region eviction, busy-holder
check etc. all read this map.

`ModelRegistry::global_holder_count` holds the **uncapped swarm-wide
count** from the most recent DHT `GetProviders` response, written by
`network/manager/dht.rs::handle_dht_providers_found` with the raw
`providers.len()` (PeerId count, not the resolved NodeId count — some
PeerIds may fail to resolve but they're still distinct providers in the
DHT's view). This is the **prune-score oracle** — `model/auto_manage/
prune.rs` uses `max(cached_holder_count, global_holder_count)` for the
`redundancy_ratio` numerator and the severe-saturation bonus check.

Don't:
- Read `global_holder_count` for routing decisions — DHT staleness is
  fine for an O(hundreds of seconds) prune cadence but unacceptable for
  scheduling.
- Read `shard_holders().len()` alone for `redundancy_ratio` — at 1000-
  node scale the cache pegs at 50 and the prune score saturates.
- Forget to clear `global_holder_count` when a model is removed —
  `remove_all_model_shards` retains over both maps; new code paths that
  evict a model must do the same or stale figures will inflate future
  ShardId-reuse scores.

**A holder that disconnected is AWAY, not gone, for the download pass (2026-12-18, #625).** A disconnect removes the
peer from every part's holders at once (`remove_peer_from_all_shards`, `connections.rs`), which routing needs — a
dead holder offered as a candidate cost a 120 s first-token wait — but the download pass read the same count, so a
restart of a few minutes looked like a part short of copies. Proxmox on .351 fetched the 27B's parts 6 and 7 at
`holders=1 asks_room=Some(Scarce)` 25 s after this node went down, and pruned them at `holders=3`/`4` within a minute of
its return: three cycles in one morning, none while it stayed up, and every release's auto-update restarts the whole
fleet within minutes. The registry now remembers WHO left each part (`holders_left`), and
**`ModelRegistry::holders_away_within`** names those that left within a window and hold the part by no record since —
a reconnected peer holds nothing until its next parts list (gotcha #731). Only `scoring::gather_candidates` adds them,
for `HOLDER_MAY_RETURN_WITHIN` (10 min), and only beside a live holder or fetch: an away computer is a copy, never a
source, and a candidate's `holder_count` of 0 is what sends its fetch to the origin (`download.rs`, `has_peer_holders`).
Routing and prune never do — prune counting an away holder would shed the
last live copy. Prior art: HDFS re-replicates a datanode's blocks only once it is declared dead (~10.5 min without
heartbeats); Ceph rebalances a down OSD's data only once it is marked out (`mon_osd_down_out_interval`, 600 s). A/B
`SWARMLLM_HOLDERS_AWAY=0`.

## A report built to be handed to a stranger is a publishing surface (2026-09-01)

**`network::redact::redact_addresses`** hides every host in the diagnostics
report — an IP literal or a DNS name, in a multiaddr or in free prose — and is
called at the ONE point `api::admin::diagnostics` returns. `?full=1` is the
deliberate opt-in for an operator debugging their own machine;
`swarmllm diagnostics --full` and `examples/two_node_test.sh` are the two
callers that ask for it. `the_diagnostics_report_hides_addresses_unless_full_is_asked_for`
in `tests/repo_consistency.rs` fails the build if the default changes, and
checks the two surfaces that hand the report to a person still ask for the safe
form.

**Why it exists.** `GET /api/admin/diagnostics` has been the documented thing to
attach to a bug report for many releases; the dashboard has a one-click **Copy
diagnostics** button whose whole point is that a non-engineer does not have to
read what it copied; and its hint said *"No keys or invite codes are included"*,
which reads as *safe to post*. It also copied this machine's own addresses and
the first ten entries of the peer cache — on a live node, **other people's home
IP addresses**, verified against the real swarm (gotcha #426). A comment in
`reference-models.js` asserted the daemon had "already redacted" it, which is
the #419 shape: a stale assurance reads as verification and stops the next
person checking.

Four properties a change here must keep.

- **One pass over the finished text, not a rule per section.** Addresses reach
  the report from at least four places — the listen-address list, the peer
  cache, relay circuits, and the prose of whatever a failed dial produced — so a
  per-section rule is the "One invariant, N paths" trap below. A section added
  later inherits the redaction with no author action, pinned by a test that
  plants an address in free prose.
- **Keep the KIND, replace only the host.** Transport, port, peer id and the
  `/p2p-circuit` structure all survive, so "this node has no public address" and
  "that hop is relayed" stay legible. Deleting the lines would make `?full=1`
  the form people paste instead, which is worse than not redacting.
- **Salt the tag per report.** Two entries for one host share a tag, which is
  what keeps "ten cache entries, all one machine" readable. **IPv4 is 2^32**, so
  an unsalted digest is a reversible encoding of the thing being hidden,
  recovered by enumeration in seconds.
- **Exempt what identifies nobody.** Loopback and the unspecified address, and
  the project's own bootstrap anchor — the anchor ships in every binary, so
  hiding it protects no one and costs the most useful reading in the report. The
  exemption is derived from `default_bootstrap_peers()`, never restated, so
  moving the anchor moves the exemption.

**Peer ids and node ids are deliberately NOT redacted.** They are the swarm's
public identities, they appear throughout the rest of the report, and they are
not a coordinate anyone can dial. The address is.

**A query flag must have no invalid spelling.** `DiagnosticsQuery::full` is a
`String`, not a `bool`, because serde deserializes a `bool` from a query string
only for the literal words `true` and `false` — so `?full=1`, the form this
project's own README, `docs/DIAGNOSTICS.md` and `two_node_test.sh` all use, was
refused by the extractor with a bare-text 400 that never reached the JSON error
envelope (§ "API errors must be readable by the caller"). `query_flag_is_on` is
the shared predicate.

**The general rule.** Before writing that something is safe to share, enumerate
what is actually in it — and treat any surface built for a non-technical user to
hand to a stranger as a publishing surface, not a debug dump.

## `inference::pipeline::remote_generate::StreamReassembler`

(2026-08-09) — the
single place a remote reply's token stream is put back in order. Each token is
an independent `request_response` send, so the transport orders nothing between
them and the terminal token can overtake content still in flight. Emit through
the reassembler, never straight from the receive loop, and **never treat a
`finish_reason` as end-of-stream on its own** — that is precisely what
truncated replies from distant peers (gotcha #282).
The contract: content tokens carry `token_id` 0,1,2…; the done token carries
the total sent. An all-zero stream means the peer is too old to sequence, and
the reassembler degrades to arrival order so a mixed-version network keeps
working — do not "simplify" that away. Only the consecutive run is released, so
a lost token truncates rather than silently reordering the reply.
Any new multi-message exchange should be asked the same question — what happens
if these arrive backwards. R139's chunked activation forwards already answer it
(slot table indexed by `chunk_idx` plus a filled count); this path did not.

## A hole in a peer-served reply is FILLED, not waited out

(2026-09-02,
gotcha #438). `daemon::state::retained_replies::RetainedReplies` keeps each
fast-path reply this node streams — every content token as it is queued,
the terminal token when the decode ends — and `SwarmMessage::ResendTokens`
is answered from it, ONLY to the peer the reply was for. The requester's
`StreamReassembler` reports `has_hole` / `resend_range`, and the fast-path
loop asks after `hole_wait` (4×RTT, clamped 1-5 s), at most
`MAX_RESEND_ASKS` times, gated on the peer advertising
`features::RESEND_TOKENS`. Three things a change must keep: **a resend goes
only to the requester** (model output is the requester's and nobody else's);
**a duplicate of an emitted token is dropped by the reassembler**, or a
resend racing its original sits in `pending` for ever as a phantom hole;
and **the old deadlines still bound everything** — an exhausted ask budget
falls through to `STRAGGLER_TIMEOUT` / `INTER_TOKEN_TIMEOUT`, so a peer that
never answers cannot hold a request longer than before.
**An acknowledgement must come from the code that accepted the message.**
`requests.rs` used to send `SwarmResponse::Ack` for a `StreamingToken` its
own dispatcher had just dropped on backpressure — a drop reported as a
delivery. It now answers `SwarmResponse::Dropped` to a peer advertising the
bit (an older peer could not decode it and gets the ACK it always got), and
the serving side re-sends that token once from the retained reply, after
`STREAM_TOKEN_RESEND_DELAY_MS`; the re-send carries no `stream_token` key
in `PendingRrSend`, so it cannot loop, and anything further is the
requester's `ResendTokens` to ask for. `SWARMLLM_FAULT_DROP_STREAM_TOKEN=<n>`
drops content token `n` of every reply once — the only way to lose a token
on demand — and `SWARMLLM_RESEND_TOKENS=0` disables asking, so
`examples/dropped_token_test.sh` shows both the fix and the truncation it
replaces inside one binary.

## `NodeCapability.cpu`

(2026-08-18) — a processor described the way a graphics
card always has been. `GpuInfo` has existed since the beginning; the CPU had no
representation, so a peer without a card rendered as the bare word "CPU" and every
such machine looked identical. Additive and `#[serde(default)]`, per the
additive-protocol rule — verified in BOTH directions against the released
v0.3.101 binary: an older node ignores the new field with no deserialisation
failure, and a newer node reads `cpu: None` from an older one and falls back to
the old label. **A new capability field is not done until that pair has been run**;
the swarm is always mixed-version during a rollout.
Deliberately carries no more than the GPU already does — the `os` field's refusal
to send a build string is about identifying the INSTALL, whereas a processor model
identifies the hardware doing the work, which is what a peer needs to judge.

## `PeerInfo::ack_srtt_ms` is what routing prices a peer by

(2026-09-02).
Written by the network manager on every acknowledged tensor forward from
`AckRttEstimator::srtt_ms` (the RFC 6298 `srtt` the ACK deadline is built
from), capped at `ACK_SRTT_ROUTING_CAP_MS` (10 s) because the estimator
DOUBLES on a miss up to the deadline maximum — the right deadline for a
silent peer and the wrong latency for a route, which would take ~30 good
samples to decay. Read by `get_peer_metrics` ahead of `latency_ms`, the
health ping, which stays the fallback for a peer never forwarded to. The
ping is taken idle and cannot see the queueing a loaded event loop adds to
every forward (#386); routing prices the forward. **Local, never gossiped**
— it describes OUR path (the #341 rule). Pinned by
`a_measured_ack_latency_outranks_the_health_ping_when_choosing_a_holder`
with a control that the ping still decides without it.

## `mem_bandwidth::remeasure_keeping_the_best`

(2026-09-03 evening) — the
memory-bandwidth figure a processor-only node advertises may RISE over its
run and never fall. It was a `OnceLock` taken on the first capability
broadcast, so a node that booted busy carried a low figure for its whole
run — and since #428 that figure is what every peer's scheduler ranks it on.
Bandwidth is a hardware ceiling, so the best observation is the least
contaminated one (the argument `PASSES` already makes within one measurement).
The health monitor re-measures on a blocking thread at ten minutes and then
hourly, ONLY while no inference is in flight (a measurement under a decode
measures the decode), never on a GPU node. `best_of` treats an unmeasurable
pass as no information, not zero. A new consumer of the figure reads
`measured_gbps()` as before; a new measurement of any hardware ceiling should
be shaped the same way.

## A peer's advertised version may bring the update check FORWARD and may do nothing else

(2026-09-03 evening). `update::PeerVersionWatch` on
`state.events.peer_versions`, fed by the capability-gossip handler through
`EventBus::note_peer_version`; `state.events.update_nudge` (a `Notify`, not a
third broadcast channel — one listener, no payload) wakes `UpdateChecker::run`,
which then runs the SAME `check_for_update` the hourly poll runs, after a
random delay of up to 90 s and no closer than ten minutes to the last check.
The version is self-attested, so: two DISTINCT peers must agree; the version
must be newer AND plausibly adjacent (same major.minor, ≤ 25 patch releases
ahead); one version nudges once; a peer that reports something older
withdraws its vote; the map is capped. **Never let the gossiped value name,
select or fetch an artifact** — announcing `9.9.9` would otherwise be a
one-message way to make the whole swarm hit the update path at once.

## A look for an update that fails is made again within minutes, and by another road

(2026-12-28, FUTURE_WORK #803). **What the field showed**: an 8 GB virtual machine
(rented, short of memory) reached v0.3.364 four minutes after it was published,
v0.3.365 after more than two hours at the earliest, and v0.3.366 after two and a
half (by itself or by its owner's hand is not known), with updates on and peers of the new version around it
(so its nudged looks at about 6 and 26 minutes had found nothing). **Its own log
came the same evening**: of 26 looks that failed in 26 hours, 14 met `403 Forbidden`
from GitHub's API (an address it shares), and 12 failed at the send, from a start
of the machine until at least 11.6 minutes after it, while its peers' connections
already worked. Both updates went in at the first look the API let through. The
first and third fault below are the ones it met; the second was read from the code:

- **A failed look waited the whole interval**, an hour (nudges came at 10, 20, 40
  minutes, as for a look that found nothing). Our own node lost an hour to one
  504 on 2026-12-26. Now `after_a_failed_look`: 2, 5, 15, then 30 minutes, up to
  30 s more at random; a failed DOWNLOAD counts too; a nudge only brings it forward.
- **15 s for the whole answer**, which had grown to 2,955,019 bytes for 30
  releases of 45 files (measured; `reqwest` asks for no compression here, with it
  287,501). Now ten releases (~1 MB), 15 s of SILENCE, five minutes at most.
- **GitHub's API answers 60 requests an hour to one internet address**, and a rented
  computer shares its address with strangers. `published_releases` then reads
  the release page's feed (`releases.atom`, 93 KB, not the API's limit) and builds this
  computer's file names from the tag. The feed names bare tags too, and a withdrawn
  release leaves one: the newest is the newest whose signature file is there.
  A refusal's `Retry-After` or `x-ratelimit-reset` is kept to (`asked_to_stay_away_for`).
- **The feed's tags never enter `releases_listed`** (security review, the same day): a
  peer is cut off by how many PUBLISHED releases it lacks, and a bare tag between
  would have cut one that is a single release behind.
- Only what GitHub or the line did is tried again soon (`SwarmError::Network`): a full
  disk or a refused file would be fetched whole again to fail the same way.

**What must hold**: neither list is trusted with what is installed.
`verify_release_authenticity` binds the version and the file name in the signed
comment, `is_newer_version` refuses an older one, and the download address must
be GitHub's. The swarm is told of failing looks (`NodeCapability::update_trouble`,
in `/api/admin/peers`: how many in a row, and what the last one met, a word of ours
and never a text of the peer's), so the next computer that stays behind says why.
**What the send met is said, by `http::why_it_failed`** (the same evening): `reqwest`
prints "error sending request for url (…)" and keeps the cause in `source()`, so those
12 lines could not say whether it was the name lookup, the connection or TLS. The
helper prints the whole chain and only the address's host (a download's redirect
is signed). Every request here that puts its failure into a log or a message goes through it: the update check, HuggingFace's
searches and downloads, the cloud providers' log lines. The swarm hears `no_name`,
`not_secure` or `not_reached` (tests `a_send_that_fails_is_told_by_what_it_met`,
`a_failed_request_names_its_cause_and_not_its_signed_address`).
A node with no network at all (2026-12-28): the first look failed at 30 s and was told to
the swarm, the second came 2 min 11 s after it.
Prior art: electron-updater's GitHub provider reads the same feed and takes the
highest version, not the first; cargo-binstall remembers the limit's end; Ollama
and Syncthing wait their ordinary interval after a failure, which is what we did.

## `update::SelfUpdateBlocker` — "this node cannot update itself" carries WHY

(2026-09-04, gotcha #450). `UpdateChecker::self_update_blocker` probes and
returns the reason; `can_self_update` is a thin wrapper over it. `key()` is
the stable string the dashboard translates (21 locales), `advice()` the
English one the daemon log and `swarmllm update` print — written together,
in one match, so a new case cannot reach one surface and not the others.
**Why**: it used to be a bare bool, and each of the three surfaces rendered
its own sentence about a package manager, correct for a `.deb` under
`ProtectSystem=strict` and useless to the Mac user whose binary sat in
`/Applications`. `UpdateInfo` now also carries `install_dir`, because the
folder is the thing the person has to act on and nothing named it.
**The CLI asks before downloading**: the probe is a file create-and-delete,
and `swarmllm update` used to fetch ~1 GB before discovering the answer.
`looks_like_packaged_install` keys on the unit file the packaging installs,
not on the binary's path — `/usr/local/bin` is equally a manual install, and
the advice that follows is wrong for the other case.

## `update::InstallTarget` — an update replaces the file the node was STARTED from

(2026-12-06, FUTURE_WORK #538). The file an update replaces, the asset it asks
for, the staging file beside it, the file a restart execs and the dashboard's
Apply button all read ONE `InstallTarget` (`UpdateChecker::target`,
`install_file()`), never `current_exe` again. **Why**: inside a Linux AppImage
`current_exe` is `$APPDIR/usr/bin/swarmllm` on the runtime's read-only mount —
a swap there fails every time, and a restart exec'ing it starts the OLD image.
The file is `$APPIMAGE`; exec'ing it gives the runtime a fresh mount of the new
one. **Both variables AND the program inside `APPDIR`**, because `APPIMAGE` is
inherited: a bare binary started from an AppImage terminal would otherwise
replace the terminal's file (`a_program_outside_the_appimages_mount_updates_its_own_file`).
`APPDIR` is compared resolved: the runtime builds it from `TMPDIR` as given while
the kernel's program path has every link resolved (`runtime.c`; `APPIMAGE` is
`readlink("/proc/self/exe")`, resolved already) —
`an_appimage_mounted_under_a_linked_temp_folder_still_updates_the_image`.
`asset_name_for` takes `Packaging` as a REQUIRED argument, so no path can ask an
AppImage's update for the bare binary. Workers keep spawning `current_exe`: the
mount lives as long as the node. Prior art: electron-builder's
`AppImageUpdater` (replace the file at `process.env.APPIMAGE`, relaunch it).
**What the AppImage carries** (`packaging/appimage/build.sh`, measured on
v0.3.332's published binaries, 2026-12-06): OpenSSL 3 and libgomp by RUNPATH
(`$ORIGIN/../lib`, never `LD_LIBRARY_PATH`, which the browser and `nvidia-smi`
would inherit); glibc, libstdc++ and libgcc_s from the host (AppImage's
excludelist); never `libcuda.so.1` (the excludelist does not name it — the
reason the script picks libraries by name instead of running linuxdeploy). A
running node's `/proc/<pid>/maps`: libssl, libcrypto, libgomp from the mount,
libcuda and libstdc++ from the host. A bundled OpenSSL finds the host's
certificates through `openssl-probe` (native-tls): with OpenSSL's compiled-in
folder hidden in a user namespace (Fedora has none) `swarmllm update
--check-only` reached GitHub; with `/etc/ssl` hidden too it failed — the control.
Sizes: any computer 27.7 MB (bare 72 MB), NVIDIA 747 MB (the `.tar.gz` 747 MB);
the CUDA image builds in 25 s.
**The restart's exec hands on no descriptor but stdio**
(`update_restart::close_inherited_at_exec`). The runtime keeps its mount while
any copy of its keepalive pipe's read end is open, and creates it with plain
`pipe()` (no close-on-exec), so an exec into the new image kept the OLD mount —
and the replaced image, ~750 MB on disk — for the node's life, one more per
update. Reproduced with an AppImage that re-execs itself: 2 mounts; closing
descriptors above 2 first: 1. Guard `a_restart_hands_the_new_image_no_inherited_descriptor`.

## `ModelRegistry::manifests_to_gossip`

(2026-08-11) — the single answer to
"which manifests should this node re-broadcast?": ones it published **and ones
it holds a shard of**. Both the one-shot startup announcement
(`daemon/background.rs`) and the 30s periodic broadcast
(`health/monitor.rs::broadcast_manifests`) go through it.
**Never filter on `publisher` alone.** Doing so broke model discovery
swarm-wide: every holder used to rewrite `publisher` to itself at startup to
earn broadcast rights, and `register_manifest` overwrites unconditionally, so
holders erased each other's claim until none of them broadcast. Since there is
**no on-demand manifest fetch**, a node that joined later could never learn a
model in full — `all_shards_available` stayed false and every request answered
"No model loaded" while the dashboard listed the model as available. Measured:
`phi-3.5-mini` registered 81 times under 50 distinct publishers (gotcha #296).
The correct predicate already existed in the startup path and was missing from
the timer, so discovery worked only for peers connected during someone's boot.
Holding a shard is the honest signal, which is why the gossip handler
deliberately does NOT require `sender == publisher`. `publisher` means who
published it — do not reintroduce a self-claim to grant broadcast rights.

## `model::manifest::keep_known_hashes_over_contradicting_ones`

**The rule.** When a gossiped manifest gives a different non-zero hash for a
shard we already have a non-zero hash for, and the two manifests describe the
same SHAPE, keep ours. Shards this node HOLDS are exempt.

**What it replaced.** `merge_known_shard_hashes` protected unknown → known and
its doc comment said the converse was "deliberately NOT protected: a real
incoming hash still wins over a real stored one". The reasoning was about
genuine re-publishes, and it was right about those and wrong about the signal
that identifies one: a re-publish is a new FILE, so its shard sizes and total
size move, and `ModelRegistry::describes_a_different_build` — which compares
SHAPE, never hashes — already sees it. A hash that changes while the shape does
not is not a re-publish.

**What it was measured at.** On the live node, 2026-09-18, v0.3.188-alpha, in a
71-minute window: **2,260 of 3,392 log lines — 67%** — were
`DIAG: register_manifest` for exactly three models, at 10-12 a minute each. The
INFO is gated on `changed`, computed below the merge and the origin override
precisely so a settled swarm stays quiet, so the stored `manifest_hash` was
genuinely flapping. Two peers re-gossiping different hashes for one file
overwrote each other indefinitely; the unit test read `[1, 3, 1, 3, 1, 3, 1, 3]`.

The three models were exactly the three the node held least of — 0, 0 and
1-of-16 shards. That correlation is the mechanism, not a coincidence: the origin
override (`origin_verified_hash`) settles any shard the node downloaded itself,
so only shards with no local provenance could flap.

**Why it is not only log noise.** `ModelRegistry::shard_holders` filters holders
by `expected_build_tag`, which is *this node's own manifest hash for that
shard*. An oscillating hash oscillates the set of peers the node believes can
serve those layers, so a request's candidate set depended on which half of the
flip it arrived in. It also cost a `persist` DB write and a `recheck` walk per
flip.

**What a change must keep.**

- **The shape gate.** Without it a genuine re-publish can never be adopted.
  `a_republished_model_still_replaces_the_hashes_we_had`.
- **The held-shard exemption.** For a shard on our own disk a contradicting
  hash is a *testable* claim, and adopting it is what makes `register_manifest`
  queue the re-check — the only way a node learns from the swarm that the bytes
  it is serving are wrong (gotcha #382; the startup sweep runs before any
  corrected hash can arrive). Stabilising those would trade a log flood for a
  corrupt shard nobody can report.
  `a_held_shard_is_rechecked_when_its_expected_hash_changes`.
- **Origin provenance still outranks everything.** The override runs after this
  and is unchanged. `an_origin_hash_outranks_a_peers_contradicting_claim`.
- **Blanks still learn.** `keeping_our_hash_does_not_stop_a_blank_being_filled`.

**What it does NOT claim.** Not that our hash is the right one. Only that
alternating between two unevidenced claims is worse than holding either, and
that an origin download — not whichever peer gossiped last — is what settles
it. The disagreement is now reported once, rate-limited on the same key the
origin-contradiction warning uses.

## `model::manifest::merge_known_shard_hashes`

(2026-08-24) — the rule that a
shard hash may go from unknown to known but never back. Called from
`ModelRegistry::register_manifest`, the single funnel every adoption path uses
(gossip ingress, DB reload, disk scan, acquisition), so no caller can skip it.
**Why**: a shard's BLAKE3 hash is a property of the MODEL, but a manifest is
built from what its author holds on disk — `build_shard_infos_from_layouts`
hashes a shard file only when it exists and writes all-zero otherwise. So every
partial holder publishes real hashes for its own shards and placeholders for
the rest, and the registry's blind `insert` let a placeholder destroy a hash we
already had. That matters because `network/manager/requests.rs` verifies a
completed P2P transfer ONLY when the manifest carries a non-zero hash: lose the
hash and the bytes are taken on trust, recorded as held, and re-served to other
peers unchecked. Measured on the live node — five shards fetched against a
manifest carrying placeholders for exactly those five, one corrupt
(gotcha #381).
Three things a change here must keep. The merge is **one-directional**: a real
incoming hash still replaces a real stored one (a genuine re-publish), and only
unknown is treated as no information — so this cannot be used to pin a stale
hash. `manifest_hash` is **recomputed ONCE, below EVERY correction**, because the
stored manifest is then a local composite rather than what the publisher sent
and `load_from_dir` re-derives that hash to validate a saved copy; recomputing
also keeps the changed-detection quiet, since each correction is deterministic
and an unchanged re-gossip lands on the same bytes.
**This used to say "when anything was recovered", and that narrowness was the
bug.** `register_manifest` corrects an incoming manifest TWICE — the merge
here, and the `origin_verified` override below it — and only the first
recomputed. So a manifest whose shard hash the origin had corrected said one
thing and authenticated another, and since `manifests_to_gossip` re-broadcasts
that exact object, every peer's `verify_hash_strict` refused it. The failure
was inverted: the better informed a node was, the more of its announcements
the swarm discarded. It was intermittent rather than permanent — the stale
hash is written only on the registration where a correction fires, and the
next registration needing none rewrites it consistently — which is why one
model is refused over and over in a log while others from the same sender
pass. The change-detection MUST read the final value too, or a peer
re-gossiping a contradicted manifest every 30 s compares a corrected hash
against an uncorrected one and reports a change for ever (gotcha #472).
**A hash OF a structure has exactly one compute site: after the last thing
that touches the structure.** The accept path is the consumer
that matters: `classify_p2p_shard_acceptance` (same module) turns "do we have a
hash?" into a three-way policy rather than a yes/no gate — verify against the
hash; or, with no hash but a reachable origin, discard the peer's copy and
fetch that shard from the ORIGIN; or accept-unchecked only when neither is
possible. Enforcing verification unconditionally was shipped once and
soak-caught, which is why the third case survives — but it is now *reported* as
unchecked rather than counted as verified. The second case is self-limiting,
not a retreat from P2P: the origin download hashes what it writes, so the
manifest gains the real hash and this merge then spreads it by gossip.
Three things it must keep. The peer is NOT penalised — it may have served
perfect bytes, and "cannot tell" is neither fine nor the peer's fault. The
fetch must actually **happen** before a copy is discarded, which is why
`AutoShardManager::complete_pending_shard_fetches` sits OUTSIDE the
`auto_manage.enabled` gate — the same distinction already drawn for
`try_idle_vram_unload`: that switch means "do not decide what to fetch on my
behalf", not "abandon a shard this node already asked for". **Never throw away
data you cannot replace.** And a recovered hash is PERSISTED — via
`ModelRegistry::set_persist_hook`, installed at startup with a `Weak`, in the
same shape as `set_ram_budget_provider` — because `load_from_db` is what
repopulates the registry at boot and the disk copy is the thing carrying
placeholders. Persisting is gated on the merge having changed something, or a
peer re-gossiping placeholders writes to the DB every 30s for every model.
The sibling half is `daemon/background.rs`: a shard with no hash is counted as
`unchecked`, never as `verified`. It had been counted as verified, so the sweep
reported "all shards OK verified=21" over five shards it had never hashed. **A
check that cannot run must be reported, not rounded up into the success line.**

## `types::slugify_model_name`

(2026-08-15) — the single derivation of a model
id from a human display name. It is what
`daemon::manifest::generate_and_register_local_manifest` registers, persists
and gossips, so resolving a name a user typed, building the model's directory
path, and announcing which models this node hosts must all arrive at the same
string or they are looking for a model nobody published.
There were **three** derivations and no two agreed. Two were near-identical
slugifiers differing on any character that is neither alphanumeric nor `-`/`.`
— one DELETED it, the other REPLACED it with `-` — so `Model (Q4_K_M)`
registered as `model-q4-k-m` and resolved as `model-q4km`; quant suffixes carry
underscores, so that is an ordinary GGUF name. The third was no derivation at
all: `health::monitor`'s capability announcement sent the RAW display name, so
a node that loaded a model with `-m` advertised holdings under an id no peer
could match to a manifest — **invisible as a holder of a model it was sitting
on**, and a phantom `shard_count: 0` entry in every peer's list (gotcha #310).
**The replace-and-collapse semantics are canonical because they made the ids
already on disk and in the DHT.** `the_shared_helper_still_produces_the_ids_
already_on_disk` reproduces the old manifest algorithm verbatim and asserts
agreement, so changing the semantics renames every user's models and goes red.
A new surface that turns a name into an id calls this; it must never grow a
second copy, and a raw display name is never a `ModelId`.

## `model::huggingface::is_trusted_publisher`

(R141) — canonical
curator-allowlist check for an HF `repo_id`. Splits on the first `/`
and case-insensitively matches the prefix against
`TRUSTED_HF_PUBLISHERS` (in `huggingface/watcher.rs`). Used by BOTH
the watcher's trust-promotion path (`promote_trust_for_known_sources` →
`min_downloads_for_repo` consumes the tiered 10k/100k threshold) AND
the wishlist scorer (`compute_wishlist` Candidate-row pass — flat +10
score bonus + `wishlist.why.trusted_publisher` why-tag). Any new
surface that needs to gate on "is this from a known-good curator"
MUST go through this helper rather than re-creating the allowlist —
the allowlist is a trust delegation and divergence creates a security
/ consistency gap. Adding a curator: append to
`TRUSTED_HF_PUBLISHERS` (one place); both consumers pick it up
automatically. Removing a curator (compromise, abandoned account,
loss of trust) requires the same one-place edit; do not soft-disable
via wrappers because the trust delta is a real security event worth
surfacing in the diff.

## `SharedState::resolve_connected_peer_id_bytes`

The resolver to use for
any message that `network::manager::relay::is_relay_eligible` refuses, i.e.
everything except `RemoteGenerateRequest` / `StreamingToken` /
`CancelInference`. For those direct-only messages "reachable" means
"connected", so the ungated `resolve_peer_id_bytes` hands back a target the
send path can only drop. **Gossipsub reachability is NOT request_response
reachability**: a peer relayed to us through the mesh is frequently
undialable, and `peer_id_map` is deliberately persistent across disconnects
(its only eviction is gated behind an 8,000-entry soft cap that never trips on
a small swarm). Replying to gossip via `peer_id_map` alone produced an
unbounded 30s loop of undeliverable sends — one departed peer, 45% of a
night's log volume (gotcha #220). `connected_node_ids` is the liveness oracle;
`peer_registry` is explicitly NOT, being preserved across disconnects for
reconnect. **When adding such a gate, re-check any `else`/fallback arm below
it** — the health-pong site had a `Broadcast` fallback that a naive `None`
would have turned into mesh-wide traffic every 30s, worse than the bug.

## `ModelRegistry::describes_a_different_build`

(2026-08-29) — is this
manifest the same FILE as ours, or another build wearing the same name? A
model id comes from a display name (`slugify_model_name`), so every
independent GGUF build of one model collapses into one identity: three Q4_K_M
builds of Qwen2.5-Coder-7B-Instruct were live on the swarm at once —
4,683,073,536 / 4,683,074,144 / 4,683,074,336 bytes — sharing not one shard
hash (gotcha #406).
**Compares SHAPE, never hashes**: a manifest carries a real `size_bytes` for
every shard whether or not its author holds it, but a hash only for the ones
it does, so every partial holder would read as a different build under a hash
comparison. **Gated on `has_origin_knowledge`** — our own origin download is
the only evidence that is not just another node's assertion, the same
adjudicator `origin_verified` uses — so a genuine re-publish (new bytes, new
shape, no origin copy of ours to weigh against it) still lands.
**Why it matters**: adoption is `manifests.insert`, last-writer-wins, so
before this the other build's `shard_count`, `total_size_bytes` and per-shard
sizes overwrote ours while `origin_verified` kept our hashes — a manifest
describing one file and authenticating another, and `size_bytes` is what
decides byte-range requests.
**Still open**: `record_shard_holder` keys on `ShardId` alone, so holders of
different builds are pooled and the scheduler will route to either. Bounded —
verification catches it, so it costs a wasted transfer, never a wrong answer.
Closing it needs a build discriminator on `ShardAnnounce`; see
`docs/FUTURE_WORK.md`. (Closed 2026-09-05: `shard_holders` now drops holders
claiming a different build — § "A holder record names a BUILD, not just a shard".)

**Both rejection messages share ONE rate limiter**
(`manifest::note_manifest_rejection` over `manifest::RejectionKey`), because
they are the same event at two granularities and a peer re-gossips on a timer
for as long as it is up. The manifest arm was rate-limited on 2026-08-26
(4709 WARN lines, 14% of a month's warnings); **the per-shard arm was missed,
and it is the worse of the two — it fires once per SHARD**, so one publisher
with an 8-shard model on a 30 s cadence produced 16-28 lines a minute
indefinitely, ~10% of the whole log, measured live 2026-08-29. The key
distinguishes the two kinds so neither can silence the other, and each shard
is its own key so eight genuine disagreements still get eight lines. A new
"we are ignoring what this peer keeps telling us" warning belongs behind this
limiter, not beside it: **anything a peer repeats on a timer will be repeated
at you for ever, so the first question about such a log line is what silences
it.**

## `model::manifest::is_backup_artifact_id`

canonical check for a
model id that is a copied-folder backup (`<model>.FULLBACKUP`,
`<model>.old`, `<model>~`, `… copy`) rather than a real model identity.
A model's identity must come from the model, not from whatever a
directory was called. `ModelRegistry::register_manifest` nets this at
the single point EVERY adoption path funnels through (gossip ingress,
DB reload on startup, local disk scan, acquisition) — so a backup name
can neither be stored, persisted, nor re-gossiped regardless of how it
arrived. Belt-and-suspenders explicit guards also sit at the network
boundary (`daemon/dispatch` ModelManifest handler emits a
`security`/`manifest_rejected` activity event + skips the auto-manage
wake; ShardAnnounce + RegionShardSummary skip backup ids so holder /
region counts stay clean without a manifest) and the local disk scan
(`daemon/startup.rs`, so an artifact is never persisted). New surfaces
that accept a model id from disk or the network MUST reject via this
helper rather than re-deriving the keyword list. The keyword list is
matched against the LAST dotted segment only, so a legit id carrying
dots from its source filename (`tinyllama-1.1b-chat-v1.0.q4-k-m`) is
never caught. The v0.3.10 disk-scan-only guard was insufficient because
a peer on an older build re-gossips the name straight back in.

**Its parts are refused at the registry too** (2026-12-22, #679): `ModelRegistry::record_holder`, the one writer of a
holder record, credits nobody with a part under such a name. Until then only the MANIFEST had a net. The startup scan
skipped a backup folder's manifest and, 80 lines on, recorded this node as holding its parts. Three readers trusted that:

- the first announcement (5 s after a start) listed them; the health round, which filters the name, did not. Every restart
  of the one computer seen read 35 → 44 → 35 parts on its peers, from 2026-12-15 at the latest;
- `parts_toward_using_the_swarm` counted nine shared parts where its peers counted none (`too_few_parts`), so its own
  dashboard had no reason to say that it shares too little, prune's floor of the parts a computer needs to use the swarm
  (#518) stood nine too high, and the download pass saw nothing missing (read from the code, not from that computer);
- its owner was told "Loaded 9 parts".

**It did not cost that computer its last real model** (34 parts of a 30B, given back 2026-12-19): the floor stands aside
above `PRESSURE_URGENT`, and its disk is at its reserve (`limited_by: free_disk`, 4,695 MB of room for 4,696 held), filled
by something that is not ours. The full disk is why it holds nothing else; the copy is why nobody was told.

The startup scan now leaves such a folder alone whole and says so to the owner (`backup_copy_not_used`): what it is, how
to use it, how to free the space — its bytes still count as held, because they are on the disk. It is never adopted under
the real id, though that computer had no other copy: it is somebody's backup, and prune deletes parts it may give back.
The folder's name is INFERRED: nine parts and 4,696 MB are Llama 3.1 8B Q4_K_M's, and a peer drops such a name
unread. **Prior art**: apt skips a `.bak` in `sources.list.d` whole and says "Ignoring file … as it has an invalid
filename extension". Tests: `a_backup_copys_parts_are_not_claimed_and_its_owner_is_told`,
`no_computer_is_credited_with_a_backup_copys_part`.

## A holder claim means VERIFIED, not transferred

**Rule:** `.claude/rules/arch-network.md` § "A holder claim means VERIFIED, not
transferred".

### What happened (found 2026-09-17, by the probe v0.3.184 shipped)

A peer's withdrawn shard claim kept coming back: **3039 reinstatements over 9
days** on the live node, one peer having the same GLM-4 shard retracted **344
times** over five days at a median gap of 330 s, across only 21 restarts.
Persistent but bursty — present in 106 of ~120 hours, a 4x spike on 09-13, and
entirely quiet for hours at a time.

The chain:

1. `acquisition::maybe_broadcast_shard_progress` (since 2026-12-29
   `tell_progress_if_due`, which forces nothing at 100) broadcast the moment a
   download reached `pct == 100` — unconditionally, since its threshold check
   carries an explicit `&& pct != 100` — and sends `DownloadState::Downloading`,
   because the BLAKE3 check has not run yet.
2. `auto_manage::download` broadcasts `Complete` only AFTER that check passes.
   So a download that fails verification emits the first message and never the
   second.
3. The receiver read `state == Complete || progress_pct >= 100` as completion
   and called `record_shard_holder`, which by design clears any retraction —
   a first-hand claim is supposed to beat a stale DHT record.
4. The peer's own next `ShardAnnounce` honestly omitted the shard, so
   `retain_node_shards_for_model` dropped it again. The peer retried on backoff,
   reached 100% again, and the claim came back. Forever.

**Why it hurts:** a reinstated claim is a routing candidate. The scheduler hands
a segment to a peer that does not hold those weights, and the request spends its
first-token deadline waiting on a node that was never going to answer — the
135 s silent-peer waits seen on the live swarm.

### What a change must keep

- **`Complete` is the only wire value that asserts holding.** `Verifying` and
  `Failed` exist in `DownloadState` but are never broadcast; a percentage is a
  statement about bytes.
- **The sender's cap is for the FLEET, not for us.** Every node released up to
  and including v0.3.184 reads `progress_pct >= 100` as completion, and they do
  not all update. `IN_FLIGHT_MAX_PCT = 99` means an older peer never sees the
  value that trips it. The cadence still tracks true progress — only the
  advertised figure is capped — so the broadcast threshold is unchanged.
- **A peer at 100% stays visible as a download** until it says `Complete`;
  `health::monitor::cleanup_stale_peer_shard_downloads` sweeps one whose
  percentage stops moving, so a failed verify cannot pin the entry.

### The diagnosis lesson, which cost more than the fix

The path had been **explicitly ruled out by reading** the day before — "shard-
download progress (no such messages at all)" — and that observation was true.
It searched for `Complete` messages, and the messages doing the damage say
`Downloading`. **When a handler fires on `A || B`, grepping for A tells you
nothing about B** (diagnosis rule 2: absence of evidence is only evidence of
absence from a complete source).

The measurement the round log had specified as decisive — group the collector's
`shard announce ingested` lines by node and look for one peer sending two
different `(seen, total)` pairs — could not have settled it either: the tuple is
`(shards in this announce, shards NEWLY recorded)`, not `(seen, total)`. Its
second element drops to 0 on every re-announce **by design**, so running it
produced 64 "divergent" pairs that were the instrument working correctly. Read
the emitter before trusting a field name recorded in prose.

**From the rules file (moved 2026-10-02):**

Nothing may record a peer — or this node — as holding a shard until its BLAKE3
check has passed. `daemon::dispatch::progress_claims_the_peer_holds_it` is the
single reading of an inbound `ShardDownloadProgress` and requires
`DownloadState::Complete`; a percentage never asserts holding, because
a fetch reaches 100 while the bytes are still unverified —
`acquisition::in_flight_progress` caps the advertised figure at `IN_FLIGHT_MAX_PCT` for
exactly that reason. `Verifying` and `Failed` are never broadcast, so `Complete`
is the only wire value that means held.

BitTorrent draws the same line: BEP 3's `have` announces a piece downloaded
**and verified**, never one that merely finished transferring. This repo has
paid for it twice before — gotcha #78 (compute the hash before registering as
holder) and gotcha #184 ("when a validity check exists in several places, find
the one that writes the claim others read"). A rejected artifact that is still
advertised is worse than one simply absent: it is a routing candidate that
cannot serve.

**Which parts this node can serve from its disk has ONE answer too** (2026-10-27, #334 (1)):
`SharedState::parts_servable_here` — credited here in the registry, the file exactly the
manifest's size (`shard::shard_file_is_whole`), no download of it under way. The loader
(`auto_manage::check_and_load_model`), a peer's whole-model hand-off
(`dispatch::remote_generate::can_serve_layer_range`) and the request gate (`parts_missing_here`)
ask it. The three copies differed: a file within 10% of its size; the same without the
download check; the file's existence alone. The scans and the download pass's skip check use the
same size verdict, so a zero hash no longer has a rule of its own.

The ±10% began (sweep R24, April) as `>= 90%` "looks mostly downloaded". It was never about
real variance. A part's size is the sum of its tensors (`inference::shard_layout`). The
HuggingFace download refuses any other length, and every download syncs a `.tmp` and renames
it only once it checks. The accept gate (`verify_shard`) and the quarantine already required the
exact size. So the leeway only let a cut-short file through where nothing hashes: the loader, the
hand-off and the download pass with no manifest, which registered such a file unchecked. Where
nothing else judges a part, the rule is libtorrent's fast-resume and the HuggingFace cache's: an
exact length, with a hash for the bytes. Tests `a_part_is_whole_only_at_exactly_its_size`,
`a_part_cut_short_or_being_fetched_again_is_not_servable_here`, toggled 2026-10-27:
- the ±10% rule back fails both;
- the download check dropped fails the second;
- the request gate's old rule (the file exists) fails the second.

**An explicit download asks it too (2026-11-01, #393).** `/api/admin/hf/download-shards` — the
dashboard's Get, `swarmllm get-model`, the reference models — never looked at the disk: every part it
named was fetched from HuggingFace whole and renamed over the one held, so a Get of a model held in
half downloaded all of it (the 70B pin #389 (b) needed would have re-fetched the 15.1 GB held). It
now takes out, BEFORE it registers the download (a part the progress map marks as under way is not
servable), what `admin_hf::shards::parts_already_here` names: this answer's parts, cut exactly as the
probe cuts the file (total, count, each part's layers and size), not disputed (an explicit download
from the upload is how a dispute is settled), of a copy not withheld. A fair share's seed too.
huggingface_hub's `snapshot_download` and Ollama's `pull` skip a file held with the right digest; a
part here is credited only after its BLAKE3 check, which is that digest. Verified on a probe node off
the swarm, its own copy of TinyLlama, part 1 asked for (`memory/tools/s393_probe.sh`): the file kept
(same inode, "not fetched again"); v0.3.266 on the same copy fetched 314 MB and renamed a new file
over it. Test `a_part_already_here_is_not_fetched_again`, red with the skip off and with the dispute
rule off.

**A download credits only the parts it fetched (2026-11-07, #423).** The same handler leaves a part
another download already claims to that download (`claim_shard_download` is `None` → `continue`,
since 4b96d5e6) — and then, past the loop, credited every part it was asked for:
`generate_manifest_from_header` took a `shard_indices` list and called `record_shard_holder` for
each, and the progress entry was set `Complete` with that count verified. Seen on a probe node
(main's dev build at 45485b0e, Llama-3.2-1B parts 1-2 from HuggingFace, the model added from the swarm 4 s
later): the swarm download claimed both parts first, the HuggingFace download fetched nothing, and
logged "registered shards … shards_registered=2"; the model's ONE progress entry — the swarm
download's, at 0% — read complete with 2 verified, a "download complete" toast went out, and 19 s
later the health round found the files absent, withdrew the credit and told the owner "A piece of …
was removed from disk". The health round withdraws before it announces, so this run's claim most
likely never reached a peer — but every registry reader (the scheduler, `privacy`, the dashboard)
read it as held in between. Now the function credits NO part (the field is gone, so no caller can
pass one): a part is credited where its bytes were accepted (`announce_shard_acquired`, per part,
in the loop). The entry is settled by `admin_hf::shards::settle_finished_download`: `Complete` only
when no part left to another download is still on its way (`parts_landed_here`), else a log line and
the other download settles it; no toast from a download that fetched nothing. Prior art: BitTorrent
(BEP 3) — the `have` message names "the index which that downloader just completed and checked the
hash of"; a piece requested elsewhere is in flight, not had. Test
`a_part_left_to_another_download_keeps_the_model_downloading`.

→ `docs/invariants/network.md`

From the rules file (moved 2026-11-29):

Nothing records a peer — or this node — as holding a shard until its BLAKE3 check passed. `daemon::dispatch::progress_claims_the_peer_holds_it` is the one reading of a `ShardDownloadProgress` (needs `DownloadState::Complete`; a percentage never asserts holding, `IN_FLIGHT_MAX_PCT`; #78, #184). `SharedState::parts_servable_here` is the one answer to which parts can be served: credited, no download under way, file EXACTLY its manifest size (`shard::shard_file_is_whole`, never "within 10%", #334 (1)); its base `SharedState::parts_landed_here` is what acquisition reconciles against every 10 s (#420). A download credits only what it FETCHED (`settle_finished_download`; `manifest::generate_manifest_from_header` credits none, #423) and an explicit one asks first (`admin_hf::shards::parts_already_here`, #393).

## A held part is read again only when it changed (2026-11-18, #477)

**What it replaced.** `daemon::background::spawn_shard_verification` hashed EVERY registered part, whole, flat out,
2 s after every start; nothing recorded a part as checked. A field report (a Mac mini, 443 parts on a mechanical
disk) had 10-15 minutes of saturated reads after each start. Registration at start checks sizes only, so the pass
never gated serving — it was a bit-rot detector paid for at every boot.

**The rule.** A passing check records (size, mtime, device + inode, hash, when) in the private `parts_checked`
tree; `verify_shard`'s REQUIRED `Reread` decides whether a record answers. Accept gates (`requests.rs`'s peer
download, `acquisition.rs`'s download) read `Always`; questions about bytes held here and the background pass take
the record. A HuggingFace part kept by `accept_origin_part` is recorded from the read-back hash its download made
(`DownloadedPart::stamp`: the tmp file's stamp before the hash, equal to the final file's after the rename — a rename
keeps inode and mtime). The pass runs at start and every 6 h and reads only what is due.

**What a change must keep.**
- The stamp is compared WHOLE and taken before and after the hash: a file changed while it was read is not recorded
  (git's racy-clean problem). Every writer here writes beside a part and renames over it — a new inode — so a
  replaced part is never vouched for even where the clock's tick hides the new mtime
  (`a_part_replaced_by_a_rename_is_another_file_whatever_its_time`).
- A record names the hash its bytes MATCHED; a caller checking against another hash (gossip replaced the manifest's,
  #224) reads again (`a_record_of_another_hash_does_not_answer_a_new_expectation`).
- Only passes are recorded (`a_part_that_fails_its_check_is_never_recorded`); a damaged part is read again at the
  next start because its mtime moved (`a_part_checked_once_is_not_read_again_until_it_changes` — goes red with the
  record's answer switched off).
- `RECHECK_EVERY` (30 days) is what still catches a disk damaging bytes it never rewrote; no stamp can.
- A mismatch is acted on only if the part's stamp is the same after the read as before it. A paced read takes a
  minute at the busy pace, long enough for a repair to rename a good copy over the bad one; quarantining on the old
  inode's hash would throw the good copy away (`a_part_replaced_while_it_is_read_is_not_judged_on_the_old_bytes`,
  red without the check). `shard::judged_nothing` names that error and a stopped read; EVERY check of a held part
  skips both. At first only the background pass asked: the pending-verification pass (`verify_pending_shards`)
  struck an intact replacement from what the node announced and the rescan showed a red "failed hash verification"
  toast for it (v0.3.298's pre-release review); `no_check_of_a_held_part_judges_one_that_changed_while_it_was_read`
  now fails on a held-part check that acts on a failure without asking, and was red on exactly those two. GNU tar's
  "file changed as we read it" is the same stat-before, stat-after.
- The busy judgement compares only reads at a spinning disk's speed (`QUICKER_THAN_A_SPINNING_DISK`, 10 ms a 4 MiB
  read). Judged against a cached part, a laptop disk's own ~85 ms inner-track reads tripped any fixed floor
  (`reads_quicker_than_a_spinning_disk_never_set_the_speed_to_beat`, red with cached reads let in).
- Stale records are judged INSIDE the removing transaction (`Database::remove_json_where`): a snapshot judged first
  lost a record a check rewrote in between. **But the files are stat'ed BEFORE it** (2026-11-18, the .298
  pre-release review's point): redb takes one writer at a time and blocks the rest, and the sweep stat'ed every held
  part inside its write transaction — 443 on the field report's hard disk, every 6 h, every other writer of the
  database held for it. `PartsChecked::forget_stale` now reads every record and stats its file with no transaction
  open, opens none when nothing looks stale (the usual sweep), and inside re-judges only the rows that looked stale,
  with a fresh stat — so the race fix holds (a row rewritten in between is judged as it is now; one gone stale since
  waits for the next sweep, vouching only for the file it stamped). Optimistic concurrency control's read-then-validate
  (Kung & Robinson 1981); LMDB, single-writer too, says keep write transactions short. Test
  `a_sweep_holds_no_other_writer_while_it_reads_the_files` (a writer started during the first stat waited it out, 2 s,
  with the stats inside; and the rewritten-row half). The hold on a hard disk is unmeasured here (this machine's parts
  are on a solid-state disk and in the page cache).
- A record says nothing about the swarm: it never clears a dispute by itself. The pass calls `note_shard_verified`
  for a recorded part exactly as for a read one — the record IS a pass of these bytes against this hash.

**Measured** (2026-11-18, a probe beside the live node, qwen2.5-coder-7b's 8 parts): old behaviour in the same binary
4.69 GB read at start, with records 13.5 MB; a first pass at the cap 4,460 MiB in 141-143 s; a part damaged in place
read again alone (710 MiB) and reported. The busy-disk slowdown never fires on this machine's disk (4 MiB in
~1.5 ms with or without eight direct readers beside it), so on a mechanical disk it is unit-tested only
(`read_pace::tests`) — `busy_reads` on the summary line will show it in a field log.

**Prior art.** libtorrent's resume data (size + mtime per file, a recheck only on a mismatch); git's index (stat data
→ blob hash, racy-clean entries re-hashed; `core.trustctime` is why ctime is left out); btrfsmaintenance's and
Debian md `checkarray`'s MONTHLY scrub (the period); Linux md resync's `speed_limit_min`/`speed_limit_max`, dropping to
the minimum while the array sees other I/O (the busy-disk pace). Not taken: the OSes' background I/O priorities
(`IOPOL_THROTTLE`, `THREAD_MODE_BACKGROUND_BEGIN`, Linux `ioprio`) — three platform paths, two untestable here.

From the rules file (moved 2026-11-29):

`ShardStore::verify_shard` takes the record store (`model::parts_checked::PartsChecked`, `SharedState::parts_checked`) and a REQUIRED `Reread`: `Always` at an accept gate (bytes that just arrived), `IfChanged` / `IfChangedPaced` (the background pass) for bytes already held. A record — written ONLY by a passing `verify_shard` and `accept_origin_part`, its tree private to the module — answers only for the same file (size, mtime, device + inode, equal before AND after the hash), the same expected hash (#224), within `RECHECK_EVERY` (30 days). A mismatch, dispute or quarantine is never recorded, and a mismatch on a part that changed WHILE it was read judges nothing (`shard::judged_nothing` — every held-part check skips it, never quarantines; guard `no_check_of_a_held_part_judges_one_that_changed_while_it_was_read`). The background pass reads through `read_pace::hash_file_paced` (32 MiB/s, an eighth while the disk answers slow; page-cache and solid-state reads never set the speed to beat) and stops mid-part at shutdown. A/B `SWARMLLM_PARTS_CHECKED=0`, `SWARMLLM_PART_CHECK_PACE=0`.

## Destroying a shard we hold needs better evidence than a stranger's claim

**Rule:** `.claude/rules/arch-network.md` § "Destroying a shard we hold needs
better evidence than a stranger's claim".

### What happened (observed live, 2026-09-13)

A node restart, and eleven minutes later 507 MB of a perfectly good shard had
been deleted and re-downloaded byte-identical. The full chain, from one log:

| time (UTC) | event |
|---|---|
| 01:39:05 | `Registered manifest from local shard directory model=llama-3.2-3b-instruct-q4-k-m shards=4` — our own, from disk |
| 01:39:06 | our `expected_build` for shard 0 is still `c8e0f58e…`, the hash our file actually has |
| 01:39:07 | peer `e561df35` gossips a manifest for a different build. Shard **1**'s claim is refused — `Ignoring a shard hash that contradicts the one we took from the model's origin`. Shard **0**'s is **not**, and is adopted |
| 01:39:22 | background verification hashes shard 0, finds `c8e0f58e…` where the (now peer-supplied) manifest says `0c7f5223…`, and **quarantines the file** |
| 01:42-01:47 | `No reachable node holds layers 0-2 of llama-3.2-3b-instruct-q4-k-m`; P2P refetch dies at 150 MB, `Reconciled stalled acquisition → Failed` |
| 01:49:47 | `Fetching from the model's origin — no peer copy could be verified` |
| 01:50:06 | origin download records provenance; the guard **now** fires for shard 0 |
| — | the file that arrived hashes `c8e0f58e…` — **identical to the one deleted** |

Shard 1 survived and shard 0 did not because `origin_verified` only ever holds
shards this node itself fetched from the ORIGIN (`record_origin_downloaded_shard`,
now `accept_origin_part`, and the repair path). Shard 0 had been acquired over P2P, so there was no record,
so `register_manifest` had nothing to refuse the claim with.

### How often — six for six, on one node, in 55 hours

The log that caught this held six shard quarantines across three models. Every
one shows the same signature: the quarantine happens FIRST, and the
"contradicts the one we took from the model's origin" warning for that same
shard appears **4-11 minutes later**, i.e. the origin knowledge arrived only via
the re-download the quarantine forced.

| model / shard | quarantined | first origin-contradiction warning |
|---|---|---|
| phi-3.5-mini / 2 | 18:38:17 | 18:42:57 |
| meta-llama-3.1-8b / 0 | 22:19:31 | 22:24:46 |
| meta-llama-3.1-8b / 1 | 15:09:01 | 15:19:04 |
| meta-llama-3.1-8b / 4 | 16:08:38 | 16:14:07 |
| llama-3.2-3b / 1 | 17:03:38 | 17:09:37 |
| llama-3.2-3b / 0 | 01:39:22 | 01:50:06 |

**Be precise about what that proves.** For all six, the hash that condemned the
file had **no origin backing at the time** — the rejection warning is emitted on
first sight of a given (model, shard, claimed hash), so an earlier one would
have appeared. So all six were destroyed on evidence that did not meet the bar,
and all six would be prevented now. For exactly ONE — 2026-09-13, shard 0 — the
deleted bytes are also *proven* to have been good, because the replacement
hashed identically. The other five may have been genuinely corrupt; their
pre-deletion bytes are gone and the question cannot be reopened.

Roughly one every nine hours, each costing a ~500 MB transfer and several
minutes of that model being unservable.

### Why this is gotcha #384 again, not a new class

`daemon/state/repair.rs` already states the loop exactly: *"the wrong hash
displaces the right one and the re-check quarantines our GOOD copy, refetches,
and judges the replacement against the same wrong reference, forever."*
#384's fix — persist origin hashes, load them before any manifest — is correct
and was not enough: **its coverage is "shards we fetched from origin", and every
other held shard is still exposed.** A defence that only protects the shards
that were never at risk is the shape to watch for.

### Why the fix raises the bar for DESTRUCTION rather than widening coverage

Recording "our disk copy looks self-consistent" as origin-verified would make
that field mean something it does not say, and would lock in a genuinely bad
copy. Instead the *destructive* action now requires the evidence:

- Keeping bytes that are genuinely bad is **bounded** — whoever downloads them
  hashes them against their own manifest, and `shard_holders` already filters
  holders by build tag, so a peer on a different build never routes to us.
- Deleting bytes that are genuinely good is **not** — on a small swarm it takes
  the last copy, and the gossip that caused it is still there to judge the
  replacement.

A disagreement is still worth settling — but **this change does not settle it**,
and an earlier version of this file and of the commit message said it did. That
claim was wrong and was caught by tracing the consumer rather than the producer:
`complete_pending_shard_fetches` begins by treating any shard whose file is on
disk as already repaired and clearing its mark, so marking a shard we are
keeping by definition fetches nothing. The quarantine path worked only because
it had removed the file first. The marking is therefore not done on the kept
path, and settling is tracked as open work in `docs/FUTURE_WORK.md` § "A
disputed shard is kept but the disagreement is never settled".

What the change does deliver is the half that was destroying data: the bytes
survive, and the node keeps serving them.

### What a change here must keep

- `verify_shard`'s `OnMismatch` stays a **required** parameter. It is what
  surfaced the seventh call site (`network/manager/requests.rs`) and the one in
  `model/acquisition.rs` that quarantined as a side effect of asking *"is this
  shard still missing?"* — a destructive answer to a read-only question.
- The three re-verification passes (`daemon/background.rs`,
  `model/auto_manage/scan.rs`, `model/auto_manage/manager.rs`) ask
  `mismatch_policy`; the two accept gates (`network/manager/requests.rs`,
  `model/acquisition.rs` post-download) pass `Quarantine` unconditionally.
- On `KeepBytes` the node also **keeps advertising** the shard. De-advertising on
  an unproven claim is the same mistake as deleting on it.
- The background pass counts `disputed` separately from `quarantined` and
  `unchecked`. Folding it into either would report work that did not happen —
  the same principle that made `unchecked` its own counter.

### Candidate explanation for a field report

Open item #49 ("auto-prune evicted shards the swarm had no other copy of")
reports a node that ended up missing **shard 0 of gemma-2-2b-it** and 4 of 5 of
phi-3.5-mini, with re-acquisition then looping `stalled shard download …
stall_secs=30`. That is the same shape as the run above — shard 0, a failed
refetch, a stall — reached without prune being involved at all. **This is a
hypothesis, not an attribution**: #49 is still blocked on the one log line
already requested from the reporter, and that line discriminates both stories.

**From the rules file (moved 2026-10-02):**

**`ModelRegistry::mismatch_policy` is the single answer to "may this node
quarantine its own copy of a shard whose bytes disagree with `expected`?"** —
yes only when `expected` is the hash we took from the model's ORIGIN.
`ShardStore::verify_shard` takes `OnMismatch` as a REQUIRED parameter, so the
four paths that re-check or merely QUERY bytes already on disk can no longer
inherit the accept-gate's behaviour by omission.

A gossiped hash is a claim about the claimant's build, not evidence about our
file. The asymmetry decides it: keeping bad bytes is bounded (the downloader
hashes what it gets, and `shard_holders` filters by build tag), while deleting
good bytes can take the swarm's last copy — and the same gossip is still there
to judge the replacement.

**The disagreement is NOT settled automatically** — the bytes are kept, the node
keeps serving and advertising them, and that is all. Marking such a shard for
repair does nothing (`complete_pending_shard_fetches` clears any mark whose file
is on disk), so it is deliberately not done. Settling it is open work:
`docs/FUTURE_WORK.md` § "A disputed shard is kept but the disagreement is never
settled".

→ `docs/invariants/network.md`

From the rules file (moved 2026-11-29):

**`ModelRegistry::mismatch_policy`** is the single answer to "may this node quarantine its own copy?" — only when `expected` is the hash from the model's ORIGIN; `ShardStore::verify_shard` takes `OnMismatch` as a required parameter. A gossiped hash is a claim about the claimant's build; a disagreement is kept and served, NOT settled (`docs/FUTURE_WORK.md` § "A disputed shard is kept but the disagreement is never settled"). The one deletion on peers' word is the heal on a node with no origin to ask (`settle_by_checked_holders`, below).

**A download from the origin is voted on only by holders of the same upload (2026-12-13).** `SharedState::accept_origin_part`
keeps a HuggingFace part when a connected holder that CHECKED its copy holds the same bytes, or the previous download
brought them (#217: transfers that arrive the right size with other bytes, huggingface_hub#3643). It counted every
checked holder — and one model id is often uploaded by several publishers (Qwen's own `qwen2.5-0.5b-instruct-q4_k_m.gguf`,
491.4 MB, and another publisher's Q4_K_M, 397.8 MB, both `qwen2.5-0.5b-instruct-q4-k-m`). A test node fetching the
canonical upload had its 485.5 MB part 0 discarded because a holder had checked a 391.9 MB part of the other upload, and
the owner's download ended "try again". Fixed there (`3fb44cd57`), the rig then showed the SAME vote on a second path:
the heal (`auto_manage::canonical`, `checked_holders_disagree=[0]`) deleted the kept part 24 s later and fetched it
again — one invariant, three paths (the origin download's vote, the heal's dispute, the offline heal's quorum). So the
filter lives at the choke point: **`ModelRegistry::checked_holder_tags` takes the judged part's size as a REQUIRED
argument** and drops a holder whose tag is heard only at another size (`DownloadedPart::size` for a download, the
manifest's part size in the heal). A damaged transfer keeps the size; another upload's part rarely does. Tests
`a_checked_holder_of_another_uploads_part_is_no_vote` (the helper) and `a_holder_of_another_uploads_part_does_not_vote_on_this_one`,
both red with the filter off. What a change must keep: a same-size disagreement still costs one download (#217's
defence); a tag no manifest named is unknown, not "other", and still votes. Residual: two uploads of one size (an
imatrix and a plain quant) still vote on each other — the announcement does not name the upload a holder checked.

## One writer per shard file, and finishing one shard says nothing about the others

*Rule: `.claude/rules/arch-network.md` § "One writer per shard file, and
finishing one shard says nothing about the others". Field report, v0.3.178,
2026-09-13.*

### What was reported

A node auto-replicating an 11-shard, ~5.6 GB model saw its home connection
pegged at 10-15 Mbps with no inference running at all. Four shards landed; two
never did. The log showed, on a clean ~5-minute cadence matching
`auto_manage.interval_minutes`, for over two and a half hours:

```
HF layout drift detected (or sidecar missing) — discarding .tmp and restarting
shard=3 existing_bytes=33554432 sidecar_present=false
```

15+ full-shard attempts for the same 2-3 shards, each restarting from byte zero.
Reproduced independently on a second machine with a different config, against
the same model, failing on shards 3, 7 and 8. The reporter disabled
`auto_manage` on both nodes to stop it — which also cost them auto-pruning,
since it is the same switch.

### The mechanism

`max_concurrent_downloads` defaults to **3**, which is why 2-3 shards were
affected per machine and not one.

1. Three shards of the model download concurrently. They share ONE
   `acquisition_progress` entry, and its per-shard `Downloading` marks are what
   `is_shard_in_progress` reads.
2. The first shard finishes and calls `schedule_acquisition_cleanup`, which
   removed the whole model's entry five seconds later — unconditionally.
3. `is_shard_in_progress` now answers false for the two shards still being
   written. The next auto-manage tick re-selects them and spawns duplicates.
4. The duplicate finds a partial `.tmp` that does not sit on a coalesced-range
   boundary, so it deletes the `.tmp` AND its layout sidecar and starts a fresh
   one — while the original task keeps writing into the now-unlinked inode.
5. The original finishes its ranges, stats the `.tmp` *path* (now the
   duplicate's file), sees a size mismatch, and deletes that file and its
   sidecar as its own cleanup. Whichever ordering the two land in, one of them
   leaves a `.tmp` with no sidecar beside it — which is the `sidecar_present=false`
   in the report, logged for a sidecar the reporter could see on disk moments
   later, written by the next attempt.

Nothing here is specific to a shard index or a range count: shard 3 had
`ranges=2` and shard 7 `ranges=1`. It is specific to being still in flight when
a sibling finished.

### Why the guard was the wrong shape

`network/manager/requests.rs` already had the rule right, in a comment above its
own call: *"Remove the acquisition entry after a delay only when the entire
model is done — not after each individual shard."* Twelve other call sites did
not, which is this codebase's most-repeated defect — a shared invariant
implemented per path.

Deeper than that: exclusion between writers rested entirely on
`acquisition_progress`. That map is a PROGRESS structure — several subsystems
write it, the health monitor rewrites it, and a timer deletes from it. Using it
as a concurrency guard has now failed in the field twice: 2026-09-11 (a second
download request erased the marks of shards already in flight, fixed in
`begin_download`) and this one. The second fix is therefore not another patch to
the map but a claim that does not depend on it —
`ModelMgmt::shard_download_claims`, an RAII set written only by
`claim_shard_download` and cleared only by `Drop`, so a task that returns,
errors, panics or is aborted releases it with no cleanup call to forget.

`trigger_download` now *claims* where it used to *ask*, in one atomic step,
which also closes the window it had between asking and spawning.

### Two facts the P2P path adds

- **The `.tmp` is shared between transports.** HF writes packed tensor bytes and
  pins them with a `.tmp.layout` sidecar; P2P writes raw shard bytes at a chunk
  offset and resumes from `ShardStore::tmp_size`. An HF sidecar left beside
  P2P-written bytes describes a layout those bytes were not fetched against.
  Only the claim separates them.
- **The P2P claim is parked in `p2p_download_permits` beside the semaphore
  permit**, so the three places that release the permit (transfer complete,
  retry give-up, stall watchdog) release the claim too, by dropping the tuple.
  No new release site exists to be forgotten.

### What the prior art says

`huggingface_hub` hit the same class on its own `.incomplete` blobs and reached
a stronger conclusion: PR #4306 (merged 2026-06-05) **deleted cross-process
resume** and gave every attempt a unique `<etag>.<uuid8>.incomplete` +
`os.replace()`, because on Lustre/GPFS/NFS `flock` can silently succeed for
every caller, and *"sharing a partial file across processes is exactly what made
the corruption possible"*. Their locks now only save bandwidth; correctness does
not depend on them.

We keep resume deliberately, and the difference is why: their lock could be a
no-op on the user's filesystem, ours is an in-process set with RAII release in a
daemon that already owns its data directory exclusively (redb holds it). Keeping
resume matters here precisely because of the reporter's connection — a 512 MB
shard is 5-7 minutes at 10-15 Mbps, and losing resume means a dropped connection
costs the whole shard. If a second process ever shares a data directory, this
reasoning is void and the unique-name approach is the answer.

aria2's behaviour supplied the other half: it removes a control file whose data
file has gone (*"Removed the defunct control file… because the download file
doesn't exist"*). Startup `.tmp` cleanup removed the `.tmp` and left the
`.tmp.layout` behind, so the pair now move together.

### What a change here must keep

- A claim is released ONLY by dropping it. Never add a `release_claim` call —
  that is the cleanup path someone forgets, which is the whole bug.
- `model_has_live_shard_download` reads the claims and NOT the progress marks. A
  mark left behind by a path that gave up would otherwise pin the entry for
  ever, and the shard could never be fetched again — trading a tidy-up failure
  for an unfetchable shard. `is_shard_in_progress` reads both, because refusing
  to start a second download on stale evidence is the safe direction and
  deleting state is not.
- A terminal path must give its OWN shard a terminal progress mark. The HF
  failure arm did not, and was masked by the entry being deleted anyway.

**From the rules file (moved 2026-10-02):**

Every fetch of shard N writes the same `shard_NNN.bin.tmp`, and the HuggingFace
and P2P paths write it in different formats. Two writers corrupt it, and the
cleanup of whichever finishes first deletes the other's `.tmp` and layout
sidecar out from under it.

**`ModelMgmt::claim_shard_download` is the exclusion**, an RAII claim held for
the life of the download — moved into the spawned task on the HF path, parked
beside the semaphore permit in `p2p_download_permits` on the P2P one.
**`SharedState::remove_acquisition_if_idle` is the one place a progress entry is
removed for tidiness**, and it refuses while any shard of that model is still
being written; `a_finished_download_does_not_delete_the_progress_of_one_still_running`
in `tests/repo_consistency.rs` fails the build on a bare
`acquisition_progress.remove(`.

A per-shard completion path knows only about its own shard. Every one of them
was deleting the whole model's entry.

**Nothing but a download itself may delete that download's partial file.**
`cleanup_tmp_files_no_one_is_writing` skips any shard holding a claim; the
writer removes its own `.tmp` and layout sidecar together, which a directory
sweep cannot do. The startup sweep is the one unconditional one, and is correct
because at startup there are no writers. ⚠ **The skip protects only a writer
that CLAIMED**: two of the three ways a peer transfer started took no claim
until #418 (§ "Every peer transfer holds its file from its first ask").

**`ModelMgmt::live_cancel_flag` is the one source of a model's cancel flag**,
and every path that starts a download takes its flag from there — auto-manage
took none, so Cancel reported success and stopped nothing. A parked P2P
transfer HOLDS its flag (`P2pDownloadSlot.cancel`) rather than looking the model
up, because the map's entry is replaced when a download starts after a cancel.

→ `docs/invariants/network.md`

From the rules file (moved 2026-11-29):

One writer per `shard_NNN.bin.tmp`: `ModelMgmt::claim_shard_download` (RAII), `SharedState::remove_acquisition_if_idle` (the only tidy-up removal of a progress entry), `ModelMgmt::live_cancel_flag` (the one cancel flag). Only a download deletes its partial file, so EVERY writer claims from its first byte — a peer transfer through `handle_send_shard_request`'s REQUIRED `PartAsk` (`ModelMgmt::hold_for_a_peer_transfer`, `p2p_transfer_still_owns_the_file`; #418), a staging name through `StagingFile` (#419). A transfer resumes (`PartTransfer`); a failed check blames only a SOLE sender (`PartTransfer::sole_sender`, #191).

## Every peer transfer holds its file from its first ask (2026-11-07, #418)

*Rule: `.claude/rules/arch-network.md` § "One writer per shard file…". Found by
#191's rig, not field-reported; reachable since v0.3.213.*

**What it was.** Three things start a peer transfer: the automatic pass
(`auto_manage/download.rs`, which claims, parks a slot and then asks), a part's
Download button (`/api/admin/models/{id}/shards/{index}/download`) and adding a
model from the swarm (`/api/admin/models/{id}/add` → the acquisition manager).
The last two sent `NetworkCommand::SendShardRequest` and nothing claimed the
file. The reclaim pass (`daemon::background::spawn_failed_download_reclaim`: 60 s
after start, then every `FAILED_DOWNLOAD_RECLAIM_EVERY_SECS`, only while over
the storage budget, since v0.3.213) runs `cleanup_tmp_files_no_one_is_writing`,
which takes an unclaimed `.tmp` for an abandoned one. On a computer over its
budget it deleted the partial file of any button-started transfer older than a
minute; `write_chunk` opened a new file and wrote the next chunk at its offset —
past a hole of zeros — and the part failed its BLAKE3 check, was quarantined and
fetched again, with the sender docked for it.

**How it was separated from #191's change under test.** #191's rig failed the
hash in BOTH arms, the fix and the published control. A one-holder baseline on
v0.3.276 with no computer lost failed at 40 Mbit/s and passed unlimited (the
fast transfer finished inside the pass's first minute); `Cleaning up leftover
.tmp shard file` fired in each failing run and in none that passed. After the fix:
the one-holder 40 Mbit/s run completes, the kill run completes byte-identical at
1.00x, and the v0.3.276 control still fails with the line.

**The rule now.**
- `handle_send_shard_request` takes a REQUIRED `PartAsk`. `Starts` asks
  **`ModelMgmt::hold_for_a_peer_transfer`**: a parked slot (the automatic pass's)
  is used, else the claim is taken and a slot parked with `_permit: None` — the
  owner's transfer spends none of `max_concurrent_downloads`, which bounds the
  automatic pass. A claim held elsewhere refuses the start.
- **`ModelMgmt::p2p_transfer_still_owns_the_file`** is the one answer, asked on
  every chunk and retry through `abandon_shard_transfer_if_not_ours`: a slot is
  parked. It used to answer `true` for an UNCLAIMED shard (for the paths that
  took none), which also let a transfer the stall sweep had released write on
  with no claim. A transfer whose slot is gone stops, claimed by another or not.
- A record refuses a second start only while it waits on an answer (an ask
  out, a busy holder to ask again) AND holds its slot (`earlier_transfer`): two
  chains would write one file. Any other record is forgotten
  (`forget_part_transfer`, which drops the answers still out) — one whose slot
  the stall sweep released out of the network manager's reach, or one nothing
  will answer (an ask the pending cap dropped, a busy entry pushed out). The
  automatic pass parks its slot BEFORE it asks, so "a slot is parked" alone
  made such a record refuse every later start of its part (the commit's
  review). A holder naming a part size past the limit goes to the next holder
  (`retry_shard_or_fallback`) instead of leaving the slot parked.
- A part that failed its check, or that goes to its origin with no hash to
  check, releases its slot at once; parked until the 180 s stall sweep, its
  claim held off the very re-fetch the failure asked for.

**Prior art.** libtorrent marks a block downloading when it is REQUESTED
(`piece_picker::mark_as_downloading`), not when its bytes land — the mark the
claim plays here.

**A staging file no part owns is not the mid-life sweep's (#419).** A header
or side file between its write and its rename, and a whole-file download, have
no claim to ask, and were deleted under their writers. The sweep that meets live
writers now judges only names `claim_index_from_tmp_name` ties to a part; any
other is the startup sweep's, and its writer removes it on every failure
(`huggingface::download::StagingFile`, removed on drop unless it landed —
tempfile's `TempPath` shape). The whole-file download reads its cancel flag
per chunk; before, Cancel stopped it only by deleting its file under it.

**What a change must keep.** A new way to start a peer transfer goes through
`PartAsk::Starts`; a new writer of any `.tmp` claims before its first byte, or —
for a name no part owns — removes its own file on failure; a
sweep that skips "files someone is writing" must be checked against EVERY
writer, not the one in view (gotcha #1058). Tests
`an_owner_started_peer_transfer_keeps_its_partial_file_from_the_reclaim_pass`,
`a_transfer_whose_slot_was_released_no_longer_owns_its_file`.

## A transfer carries on from its bytes, and a failed check blames only a sole sender (2026-11-07, #191)

*Rule: `.claude/rules/arch-network.md` § "One writer per shard file…".*

A retry asked the next holder from byte 0, so a part lost late was fetched
again whole (`write_chunk` truncates at 0). The record is now a
`PartTransfer` (`shard_transfer.rs`): the next byte to ask for and who sent the
bytes before it. Every carrying-on ask (`PartAsk::Continues`: the retry, a busy
holder asked again, the not-connected failover) asks from
`resume_from(record, tmp_size)` — never past the partial file's length, which
is what reached the system because `write_chunk` writes through `std::fs` with no
buffer of its own (gotcha #424 was a buffered `tokio::fs::File`). The record
moves only after a chunk is WRITTEN; a failed write ends the transfer
(`end_transfer_after_a_write_failure` — no other computer can fix our disk, and
asking on would write past a hole and blame the sender; libtorrent pauses a
torrent on a disk error).

A part from more than one computer that fails its check blames none
(`PartTransfer::sole_sender` is `None` once a second sender, or bytes from before
the record, are in it). libtorrent's smart ban hashes each block to name the
sender of a bad one; a whole-part BLAKE3 check cannot, and irontide's parole
(re-fetch from one uninvolved peer) is the cure if blame across senders is ever
needed. Measured (`rig191.sh`, three local computers at 40 Mbit/s, the first
holder killed at 92 MB of a 452 MB part): 452,444,160 bytes taken in (1.00x),
byte-identical; v0.3.276 took in 544,718,848 (1.20x). Tests
`a_part_resumed_on_another_computer_keeps_its_bytes_and_ends_whole`,
`a_part_names_its_sender_only_while_every_byte_came_from_it`.

## Cancel means the same thing on both transports, and never takes a file from a live writer

*Rule: `.claude/rules/arch-network.md` § "One writer per shard file…". Found
2026-09-14 while fixing the restart loop above; not field-reported, but the same
collision reachable from a button.*

### What Cancel did

`POST /api/admin/hf/cancel/:model` (three entry points in the dashboard) did
three things, and two of them were wrong:

1. **It set a flag nobody was holding.** `download_cancel_flags` was written
   ONLY by `begin_download`, which only the API download paths call.
   Auto-manage registered nothing and passed `cancel_flag: None` into
   `download_shard`. So for an auto-managed download the endpoint's
   `if let Some(flag)` found nothing, set nothing, and returned
   `{"status": "cancelled"}` while the bytes kept arriving — on the connection
   the user was pressing the button to free.
2. **It deleted every `*.tmp` in the model directory.** The downloads it had
   just told to stop had not noticed (the flag is read once per chunk), so their
   partial files were removed from under them. That is exactly the collision
   that produced the restart loop: the writer continues into an unlinked inode,
   then stats a path holding somebody else's file, fails its size check, and
   deletes that one too. Pressing Cancel could start the loop.
3. It did nothing at all to a P2P transfer, which is a chain of
   request/response hops rather than a loop with a flag to read.

### The rules now

- **`ModelMgmt::live_cancel_flag` is the one source of a model's cancel flag**,
  and every path that starts a download takes its flag from there. One flag per
  model, because one press of Cancel is asking for everything being fetched for
  that model to stop. A flag that is already SET is never handed out — it
  belongs to a cancel in progress, and a fresh download given it would cancel
  itself the instant it started.
- **A live download cleans up its own `.tmp` and layout sidecar**, together.
  Nothing else may delete a partial file: `cleanup_tmp_files_no_one_is_writing`
  skips any shard holding a `ShardDownloadClaim`, so a sweep can only remove
  what a previous run left behind. The startup sweep
  (`cleanup_tmp_files_in_dir`) stays unconditional, and is correct to be — at
  startup there are no writers.
- **A parked P2P transfer holds its own cancel flag** (`P2pDownloadSlot.cancel`),
  it does not look the model up in the map. The map's entry is replaced when a
  download starts after a cancel, so a transfer consulting it could be shown a
  newer, unset flag belonging to a different download and sail straight through
  the cancel meant for it.
- **`P2pDownloadSlot` is where everything a parked transfer owns lives** —
  permit, writer claim, cancel flag, start time — so the four places that end a
  transfer release all of it by removing one entry. Adding something a transfer
  owns means adding a field, not another map with its own release sites.
- **A cancelled download is not a failed one.** The auto-manage error arm asks
  the FLAG, not the error text: a cancel recorded as a failure earns the shard
  an exponential backoff and the user a red toast for doing what they meant to.
  Asking the text would be gotcha #295 — that prose gets rewritten.
- **`abort_shard_transfer_if_cancelled` is deliberately NOT
  `retry_shard_or_fallback`.** The latter exists for a transfer that FAILED and
  its job is to find the bytes elsewhere, which for a cancel is the opposite of
  what was asked. It returns `false` (the download has ended) on the cancel
  path, never `true` (a retry is on its way).

## LAN membership is decided only from what we observed (2026-09-19)

**What it replaced.** `handle_identify_received` computed

```rust
let addr_is_lan = multiaddr_is_local(&info.observed_addr) || /* connection addr */;
```

`observed_addr` is what the PEER reports it sees our address as. It is
attacker-controlled, and it decided whether that peer sat inside our privacy
boundary: `pool::scope::allowed_node_set` (and `api/pool.rs`) admit every
`is_lan_peer` into private mode when `pool.private_mode_allow_lan` is on, which
defaults to `true` (`config/credit.rs`). A peer could therefore place itself
inside private mode by reporting that it observed us at `192.168.x.x`, and
outbound prompts would be routed to it.

**How it was found.** Not by the exploit — by a user noticing a peer listed as
LAN with nothing else filled in. Peer `9594e1ffaa2d8156`, nickname "win": public
IP `87.4.107.33`, **1220 ms** RTT, `is_lan_peer: true`, advertising a Docker
bridge address (`172.17.0.5`) and `127.0.0.1` alongside its real one.

**Two things made it hard to see.** The code already carried a comment saying it
deliberately did NOT infer LAN from `listen_addrs` — true, and reassuring, and
about a different input than the one that was wrong. And the log line read
`LAN peer detected from listen_addrs`, naming evidence the code had not used
since that comment was written. Both have been corrected; a rule that lives only
in a comment gets re-broken (gotcha #593), and here the comment actively
misdirected.

**Affected releases.** Introduced 2026-07-21 in `938e8de4`, so every release from
**v0.3.3-alpha to v0.3.191-alpha** inclusive. The flag is in-memory only and is
not persisted, so restarting on a fixed build clears any bad classification.

**What a change must keep.** The three legitimate inputs are ours: the
connection's remote address, mDNS, and a measured RTT. That address must be ONE
hop (next paragraph). `an_asset…`-style scans are not enough here — the guard
inspects the statements that COMPUTE the decision (`let addr_is_lan =` /
`let is_lan =`), because the `PeerInfo` literal legitimately stores
`addresses: info.listen_addrs` in the same statement as `is_lan_peer: is_lan`.

**An address this node dialled is text the peer wrote (security review,
2026-12-26).** This section said a relayed connection has no `ip4` hop. True of
an INBOUND circuit (`/p2p/<peer>` alone); for one this node dials, the recorded
address is the dialled one, relay and all, and the rule then answered yes
for a private hop ANYWHERE in it. Two ways in, neither needing a computer at that
address: `/ip4/192.168.1.9/tcp/8810/p2p/<relay>/p2p-circuit/p2p/<peer>` where this
node is connected to that relay already (libp2p-relay's client then never dials
the relay's address), and `/ip4/192.168.1.9/ip4/<public>/tcp/8810` (libp2p-tcp's
`multiaddr_to_socketaddr` pops from the END and ignores the rest). A stranger this
node dialled so was a LAN peer: inside private mode while
`private_mode_allow_lan` is on, and since #775 past the upload limit if it was
also under 5 ms away. Now the address counts only if it is one hop, and that hop
private. Test `a_private_hop_beside_another_is_not_a_local_connection`. Every
release up to v0.3.361 has it. Found by reading; no such peer was seen.

**Who opened the connection decides what its address says (2026-12-27, #780).**
Where a program stands between this computer and the internet and rewrites the
sender (Docker Desktop's port forwarding, a Windows `portproxy` into WSL, a
router that does the same, a tunnel ending on this host), every inbound peer
comes from a private or loopback address of ours, and each was a LAN peer. Now
`network::manager::at_home` counts an INBOUND address only inside a network this
computer has an interface in, never that network's gateway, this computer's own
address or loopback; one this computer DIALLED over TCP counts as before, the peer's
identity having been proven at it. Over UDP it is held to the inbound rule: the
stranger is told by Identify what address the forwarder showed it at, advertises
that as its own, and the QUIC dial there, sent from the listening socket, is the
reply the forwarder still waits to hand on (security review). Turned away so: a
home computer that connects to a node in a container or behind WSL's NAT, whose
address there says nothing; it counts once the node inside dials it over TCP, and
a pool needs none of this. Where Linux's routes cannot be read no inbound address
counts; a reading is good for 5 s, since strangers set how often it is asked. Prior art and the dropped rule
(loopback where the peer names our address: every node listening on all addresses
names `127.0.0.1`) are in the module's header. Left: the gateways are read on
Linux only, where containers and WSL run, so natively on Windows and macOS a
router that rewrites the sender still reads as a computer at home; and a
forwarder on ANOTHER computer of the network passes any address rule. Test
`a_stranger_handed_over_by_a_forwarder_is_not_at_home`,
`an_address_dialled_over_udp_says_no_more_than_one_that_came_in`.

⚠ **Still open**: the flag is sticky (`was_lan || addr_is_lan`, cleared only by
mDNS `Expired`), so a single spurious sub-5 ms RTT sample latches LAN for the
life of the process. No longer attacker-controlled, but worth revisiting.

**A round trip says LAN only behind this node's own router (2026-12-21, #656).**
The measured round trip was a boundary drawn by DISTANCE: a computer across the
city on the same provider answers in 1-2 ms too, and private mode would have
sent it this owner's prompts. Now `network::manager::exchange_says_lan` also
needs the peer's connection to run DIRECTLY to one of this node's own public
IPv4 addresses that the owner (`network.external_addresses`) or the router (a
UPnP mapping, withdrawn when it expires) VOUCHES for, exactly: the household's
other computer reached back through the household's router (hairpin NAT), the one
case the round trip served. The live node is a WSL2 computer whose LAN
neighbour, the Proxmox node at 192.168.1.200, is reached at the household's
UPnP-mapped 171.97.115.199 at 1-2 ms, and no other input sees it.
`network::manager::VouchedAddresses` is a type of its own so
`Swarm::external_addresses` cannot be handed to the rule. The security review
of the first draft (2026-12-21, which read `Swarm::external_addresses`, IPv6 by
/64) found three ways back in, each closed before it shipped:
(1) an AutoNAT v2 confirmation is the word of whichever peer served the probe:
libp2p-autonat 0.15's client accepts the dial-back nonce on any inbound
connection and confirms on the server's OK, so a nearby attacker answering its
own probe gets its address confirmed as ours (`v2/client/behaviour.rs`
170-186, 224-239). (2) A relay reservation confirms a `/p2p-circuit` address
whose first IP is the RELAY's, so the anchor, and any peer dialled through it,
matched; both sides must be direct transports (`relay::addr_is_direct_transport`).
(3) An IPv6 /64 is one link, but hosting providers and bridged access networks
share one among strangers; IPv6 is left to mDNS. A router whose WAN address is a
provider's shared one (carrier-grade NAT, `100.64.0.0/10`) maps nothing a
hairpinned peer arrives from, so it fails closed. Prior art: Plex counts a
connection from the server's own public address as local ("Treat WAN IP As LAN
Bandwidth"); Syncthing decides LAN by the address alone (private ranges, its
interfaces' networks), never by latency. No switch restores the round trip
alone: it would only widen a privacy boundary. The latch above stands, but only
a same-router reading can set it now. Test
`a_short_round_trip_says_lan_only_behind_this_nodes_own_router` (red under the
round trip alone, and red without the direct-transport filter).
Pre-existing and left: a forged AutoNAT confirmation still flips Kademlia to
server mode and `publicly_reachable` (`events.rs` `ExternalAddrConfirmed`).


---

**From the rules file (moved 2026-10-02):**

`is_lan_peer` is a privacy boundary, not a label: `pool::scope::allowed_node_set`
admits every LAN peer into private mode whenever `pool.private_mode_allow_lan` is
on, and that is the **default**. So its inputs are a trust decision.

**Never derive it from `identify::Info`.** Both `observed_addr` (the peer's claim
about what address it sees US on) and `listen_addrs` (its claim about itself) are
peer-controlled, and neither is evidence about where the peer is. The legitimate
inputs are the three we gather ourselves: the connection's own remote address,
mDNS (link-local multicast cannot be forged from off-link), and an RTT we
measured.

⚠ **The flag is sticky** — `was_lan || addr_is_lan`, cleared only by mDNS
`Expired` — so one wrong classification lasts for the life of the process.

Guard: `lan_membership_is_never_decided_from_what_a_peer_told_us`.

→ `docs/invariants/network.md`

## A request reaches only the nodes its scope names, on every path (2026-10-12, #251)

**`pool::scope::request_scope(shared, model_id, asked)` is the one answer to "which nodes may this
request's data reach"**: this node alone for a model kept on this computer, or for a request that
asked to stay here (`KeepAsked::OnThisComputer`, #251 (2b)); private mode's
`allowed_node_set` plus `cross_pool_extras` otherwise; `None` = unrestricted routing (never trust —
a credential still needs `is_pool_member`). `allowed_node_set` itself is for shard management, where
what moves is public weights.

### What it replaced

Private mode was a node-wide set each path asked on its own. Adding a per-model "Keep on this
computer" (report #035) meant enumerating every path a request's data leaves by, and three did not
ask at all:

- **The image encoder** (`pipeline/vision.rs`) went to the nearest holder of the model's mmproj,
  pool or not — a picture left a private-mode pool (`c84c12dd`).
- **The prefix-KV probe** (`daemon/background.rs`) asked any peer holding the cached blocks of a
  prompt's opening, sending their hashes — enough to confirm a guessed prompt.
- **`broadcast_pipeline_error`** gossiped every failed distributed request to the whole swarm with
  `e.to_string()` — the model's name, and for a policy refusal the setting. Its receivers only
  LOGGED it (`router::handle_network_message`); "so peers can update shard availability" was never
  implemented. Removed; receivers still decode `SwarmMessage::InferenceError` (additive rule).

And a fourth, outside the swarm: **cloud providers are chosen by NAME** (`providers::resolve_provider`
prefix rules), so a local model called `mistral…`, `llama-…`, `gemma…` or `deepseek…` went to that
provider (with its key saved) whenever the swarm lacked a part of it. `providers::cloud_refused_for`
refuses a kept model on the two last-resort cloud paths and skips the cloud on the Responses API's
two cloud-FIRST passthroughs, so the local path answers.

Two unscoped helpers turned out to be dead (`SharedState::best_cross_node_prefix_match`,
`try_fetch_cross_node_prefix` — the live probe is in `background.rs`) and were deleted rather than
scoped.

### What a change must keep

- A new path that sends a request's prompt, tokens, hidden states, KV, image or reply to another
  machine asks `request_scope` — `every_path_a_request_leaves_by_asks_its_scope` lists the paths and
  fails on an `allowed_node_set(` read outside shard management.
- A new path that resolves a cloud provider asks `cloud_refused_for` before its first cloud call —
  `every_cloud_path_asks_whether_the_model_is_kept_here` (ordered within each entry function).
- A kept model this computer cannot run whole is a POLICY refusal (`KeptOnThisComputer`, 503, own
  `error_type`, non-penalty, a hint that never says retry), refused up front in
  `assemble_pipeline_for` and again if `gather_candidates` finds nobody.
- `local_fast_path_for` counts only connected peers INSIDE the scope as "peers to ask".
- Private mode's own cloud hole for a swarm model closed as #251 (4).

### The same choice per request (2026-10-17, #251 (2b))

A caller asks with the header `X-SwarmLLM-Keep-On-This-Computer: true` (`true|false|1|0|yes|no`,
anything else 400), the body field `"swarmllm": {"keep_on_this_computer": true}` on
`/v1/chat/completions`, `/v1/messages` and `/v1/responses` (`deny_unknown_fields`: a misspelt key
is a 400, never a silently unkept request), or MCP's `params._meta["com.swarmllm/keep_on_this_computer"]`
(or the header on `/mcp`). `api::keep_here` reads all three; **the strictest wins and `false`
never loosens anything** — not the owner's keep, not the header when the body says `false`. The
field is never forwarded to a cloud provider (`skip_serializing` on OpenAI's shapes; a named field,
so never in Anthropic's pass-through extras). A request kept here that this computer cannot run
whole is `RequestKeptOnThisComputer` (503, `kept_on_this_computer_error`, non-penalty, its own hint
naming the instruction); where the owner also keeps the model, the owner's refusal is the one named
(`kept_here` orders Owner before Request — the owner's setting is the one the reader can change on
the Dashboard).

The instruction is a VALUE carried with the request, never looked up: `InferenceRequest.keep`
(`#[serde(skip)]` — it never crosses the wire; a peer is never told, it is simply never asked),
set by `InferenceRequest::local(.., keep)`. MCP's fan-out tools call the node's own `/v1/messages`
over loopback and put the header on each call (`dispatch_model_call`).

Enumerating the paths found two more:

- **A session's earlier route was re-run without asking the scope — in code that never ran.**
  `distributed_exec`'s "KV cache affinity" re-used a conversation's previous pipeline when every
  node on it was still connected, with no scope check. It could not fire: the router records a
  conversation (`KvCacheManager::register_multi_turn`) with an EMPTY route and nothing ever filled
  it in, so the branch's `!segments.is_empty()` was always false (the split rig's control turn
  showed no "Reusing previous pipeline" line). It was deleted rather than gated — a re-used route
  is a second planner, and one that skips the scope is the shape of every leak above. Every turn
  is planned afresh, inside its scope.
- **A kept request's prompt cache could be announced and exported.** The worker's prefix cache
  marks an entry it stores for a kept request (`Entry::kept_here`, from `IpcGenerate.keep_here`);
  its `manifest()` is then empty, so it is never announced and — export finding entries only
  through the manifest — never handed to a peer. An entry that covers a kept one inherits the mark
  (a later unkept turn of the same conversation would otherwise re-announce the kept opening). The
  mark lives on the entry, not in a side table, because the TTL sweep could drop a side mark during
  a long prompt pass and fail open. Both ends of the worker's IPC are one build (a per-spawn socket,
  close-on-exec), so no older worker can drop the flag. The worker's remote-prefix probe asks no
  peer for a kept request
  (`PrefixFetchProbe.keep_here` → `request_scope` in `background.rs`, whose scope is then this
  node alone).

A kept request for a name no manifest knows (a typo, a cloud model) is refused as
`ModelNotAvailable` (404), never with advice to download the rest of a model there is none of. An
MCP `_meta` that is not an object is a 400 (it would otherwise hide the key); a key repeated
inside `_meta` cannot be seen — the JSON-RPC body is parsed into a map that keeps the last value.

What a change must keep: a new surface reads `keep_here::asked` (or `from_mcp_meta`) before it
routes; a new caller of `InferenceRequest::local` passes the request's keep; a `KeepAsked::Unasked`
written for a request is an allowlisted, commented decision (a peer's own forward, a listing).
Tests: `the_strictest_instruction_wins`, `an_instruction_that_cannot_be_read_is_refused`,
`the_keep_instruction_reaches_the_request_and_never_a_provider`, `a_kept_requests_cache_is_reused_here_and_never_leaves`,
`a_model_kept_on_this_computer_is_never_planned_onto_a_peer`,
`private_mode_and_a_kept_model_refuse_the_cloud_for_a_model_of_the_swarm`; 7 mechanisms toggled
off and shown red; `split_rig.sh keep` checks every form live against a second computer.

### Another pool's listing is acted on only through `listed_pool_members` (2026-11-12, #443)

`cross_pool_extras` widens a private-mode request to the devices of another pool that LISTS the
model, and **`pool::scope::listed_pool_members`** is the one reading of such a pool: its state is
known (`pool_registry`, every member's acceptance signature checked on arrival) and it has at least
`share_model_catalog_min_members` devices (read live) — asked where the listing is USED, by the
routing and by the dashboard's "Models other pools serve" (`api::admin::foreign_pool_catalog_json`),
so neither shows or uses a pool the other would not. The receive side admits a listing whose pool
state has not arrived ("the next state gossip will confirm or refute"), and nothing asked the count
again once it had: one key could list models for a pool of one. A pool's own catalog counts a
device only on its OWN word (`models_the_pool_serves` → `ModelRegistry::part_has_a_holder_where`):
a DHT provider record can name any key, so a stranger could make a pool list a model its devices do
not hold. Security review of the pool switches, 2026-11-12. Tests
`cross_pool_extras_returns_foreign_members_when_eligible` (a two-device pool under a floor of
three widens nothing), `a_pool_lists_only_the_models_its_devices_hold_whole` (a part only the DHT
credits), `the_other_pools_catalog_has_one_shape_and_says_whether_it_is_used` — the first two red
with each check switched off. What it does not answer: a pool costs whoever makes it three keys, so
the switch says plainly that those computers may belong to strangers (FUTURE_WORK #443).

From the rules file (moved 2026-11-29):

`pool::scope::request_scope(shared, model_id, asked)` is the single answer to which nodes a request's data may reach — "Keep on this computer" by the owner (per model) or by the REQUEST (`KeepAsked`, #251 (2b): `api::keep_here` reads the header, the body's `swarmllm` field or MCP's `_meta`; strictest wins, unreadable is a 400) → this node alone, else private mode's set; `allowed_node_set` is for shard management only. `InferenceRequest::local` takes the keep as a REQUIRED argument; a path that writes `KeepAsked::Unasked` is listed in `KEEP_UNASKED_IS_THE_ANSWER`. A kept request's prompt-cache entries are never announced or exported (`prefix_cache::Entry::kept_here`); cloud paths ask `providers::cloud_refused_for`. A failure is never broadcast. **Another pool's listing is acted on only through `pool::scope::listed_pool_members`** (`share_model_catalog_min_members`); a pool lists a model only from its devices' OWN holder records (#443).

## A network coordinate must be published rough, and fed a MINIMUM

**Rule**: `.claude/rules/arch-network.md` § "Network coordinates".
**Added** 2026-09-20, both halves found by deploying rather than by review.

### What it replaced

`NodeCandidate::latency_ms` is OUR round trip to a candidate. The routing cost
model had nothing else, so it priced each node in isolation and summed — unable
to distinguish three peers in one city from three on three continents. Measured
the same day: a 4-segment chain alternating Thailand↔Italy ran at **0.35 tok/s**
against **6.76** for the same kind of split inside 18 ms, and the difference is
entirely per-token traversals the model could not see.

Vivaldi (Dabek et al., SIGCOMM'04) gives each node a coordinate whose distance
to another node's coordinate predicts the round trip *between those two nodes*.
Implemented in `swarmllm_types::netcoord` as the paper's adaptive-timestep form
(Figure 3), 2-D plane plus height, `c_c = c_e = 0.25`.

### The two things that were wrong, and how they were found

**1. Publishing was gated on confidence, which deadlocks the whole system.**
`network_coord_for_publication` returned `None` until `is_usable()`. A node only
refines its coordinate against a peer that publishes one; every node starts
unsettled; so every node published nothing, nobody refined, nobody settled.
Symmetric and permanent. Observed exactly so: two nodes 4 ms apart, both on the
build, both reporting no prediction indefinitely.

A rough coordinate is not a hazard to publish — the error travels WITH it and
the receiver discounts every sample by `w = e_i / (e_i + e_j)`. That weighting
**is** the paper's mechanism for high-error nodes; withholding the coordinate
removes it rather than protecting anyone. `is_usable()` belongs to whoever
routes on a coordinate.

**2. The measurable round trip is not a network measurement.**
Fed raw samples, the coordinate learned the remote node's event-loop scheduling
delay. Measured against the LAN peer, 14 consecutive samples:

```
4, 118, 3, 3, 121, 132, 120, 123, 120, 120, 158, 132, 8, 125   (ms)
```

**Bimodal** — 3-8 ms or 118-158 ms, nothing between — against an ICMP round trip
to the same host, at the same time, of **min 0.563 / avg 0.920 / max 1.539 ms**,
with the remote at load 0.35. So ~120 ms of the application-level figure is the
peer's own scheduling, not distance.

`LatencyFilter` therefore answers with the **windowed minimum**, not each raw
sample. ⚠ **This deliberately differs from the reference implementation**:
HashiCorp's Serf/Consul keeps `LatencyFilterSamples` per node and takes their
MEDIAN, which is right for a light UDP gossip probe whose noise is modest and
symmetric. Ours is neither: 10 of those 14 samples are in the slow mode, so the
median IS the contamination (120 ms) and a median filter would encode it as
distance. A minimum is correct precisely when the corruption only ever ADDS,
which queueing and scheduling do — BBR's min-RTT argument, and the same
min-of-N discipline this repo already applies to benchmarking (gotcha #367).

The window is bounded in TIME (`LATENCY_WINDOW_MS`), not only in count, so a
path that genuinely degrades is not masked for ever by one good moment.

**3. A window sized in time is only as good as the rate that fills it
(2026-09-21).** The plan for this work was "soak, then judge `predicted_rtt_ms`
against the windowed minimum". Taking that reading on the release node found
something before the judging could start: **every peer reported
`rtt_samples: 3`**, against a `LATENCY_WINDOW_MAX_SAMPLES` of 64.

The arithmetic was never done. The only sample source that runs regardless of
load is the PEX ping, at `RR_PING_INTERVAL_SECS` = 120 s
(`network/manager/mod.rs`); the other, an acknowledged tensor forward, exists
only while this node is serving distributed work. So a merely-connected peer can
put **at most 3** samples in a 5-minute window — the cap was unreachable by a
factor of 21, and the two constants live in different files and were never read
against each other.

**That makes the minimum a minimum of three**, on an input where 10 of 14
observations are in the slow mode. Scored over every prefix of the sample above
at the real ping cadence, **8 of 14 answers land in the fast mode at three
samples per window; 13 of 14 with the floor** — the rest of the time Vivaldi is
taught the remote node's event-loop delay as the distance to it. That is a
plausible contributor to the near-peer overestimate the coordinate work already
recorded, though it is *not* established as its cause: the Azureus
closest-node limitation is a separate and sufficient explanation, and both can
hold at once.

`LATENCY_WINDOW_MIN_SAMPLES` is the fix — age a sample out on the ordinary
window only while more than this many remain. `LATENCY_SAMPLE_MAX_AGE_MS`
bounds it, so a peer that went silent for an hour and came back WORSE flushes
its stale window on the first new sample instead of answering with the minimum
it had back then.

⚠ **Raising the ping rate was the other option and was rejected**: an idle node's
upload was a live field complaint fixed the day before (entry 91), and more
probing is exactly what that fix removed. The floor costs a quiet link a slower
reaction to genuine degradation — ~16 min instead of 5 — which at one sample
per 120 s is the best available anyway.

### 4. What is PUBLISHED moves only when the node has moved (2026-11-01, FUTURE_WORK #91)

A Vivaldi coordinate never rests: every sample nudges it, and a settled node
orbits a point. The capability published it as it stood, past a 5 ms deadband
(`capability_news`), and on 2026-10-31 (the live node at `-v`, 18:49-19:08Z,
v0.3.265) **16 of its 18 capability broadcasts were `why=coord`** — each a whole
capability (~5 KB from this node, ~12 KB from a peer listing ~300 parts),
forwarded across the mesh, on a node
whose idle upload was 2.7 KB/s, 2.1 of it gossip.

**Raising the deadband was the plan, and the literature says why it fails.**
Ledlie, Gardner and Seltzer ("Network Coordinates in the Wild", NSDI 2007,
§ 4.1): "A single threshold ('react if moved more than 50ms') did not work for
all nodes because the volume through which each coordinate moved was
node-dependent." Ledlie, Pietzuch and Seltzer ("Stable and Accurate Network
Coordinates", ICDCS 2006, § 5) measured four update heuristics on PlanetLab
traces: our deadband is their windowless APPLICATION heuristic, which "could
only directly trade off accuracy for stability and had a limited 'sweet spot'";
the window-based ones gained stability "before any significant decline in
accuracy". Their RELATIVE heuristic is what `netcoord::UpdateFilter` implements:
the centroid of a START window (the first 32 coordinates after the last change,
then frozen) against the centroid of a sliding RECENT window (the last 32); a
change when they differ by more than 0.3 of the distance to the nearest
neighbour (the most conservative threshold that still bought stability —
accuracy fell past it), which publishes the recent centroid and clears both.
Windows of 32 to 512 all improved both measures; 32 is the size they deployed.

**One departure, found by the test that a move is published where it went**: in
the paper's form a change publishes the recent centroid while that window still
holds positions from before the move, and both windows then refill with the new
position and never differ again — the published coordinate stays part of the
way there for as long as the node stays put (a 50 ms move against a 30 ms
threshold published at 31 ms, 19 short, for good). So whole windows decide WHEN
the published coordinate changes, and the newest quarter
(`UPDATE_SETTLED_FROM_NEWEST`, 8) says WHERE to: past the move at a change, and
again at the first full window after it (the re-centring, when the window has
moved more than `UPDATE_MIN_MOVE_MS` since — a move still under way at the
change). One broadcast per finished move, two per one still under way, none per
orbit. **A node's first full window counts as a change**: it holds the
coordinate converging from wherever it began, and its centroid published the
coordinate BEHIND where it already stood. On the live node (2026-11-01, minutes
16-25 after a start, the first form of the filter) the published coordinate's
predictions had a 10% median error beside the live coordinate's 5%, and the
first change came two minutes after the first window filled (21.8 ms). Revised
and re-measured (22:50-23:25Z, 35 min): 9 coordinate broadcasts — 8 in the first
16 minutes while the coordinate converged, one re-centring at +32 min (16 ms) —
and the published coordinate's error 4% in minutes 16-25, 3% in 26-35, beside
3% live. The first form made 14-15 in 25 minutes, as many as no filter.

**And the coordinate a peer TIMES is the one as it stands.** A sample's
reference must be the peer's position when it answered; a published one held
still is up to a threshold behind. The peer-exchange answer carries
`network_coord_now` (`PeerExchangeResponse::coord`, `#[serde(default)]`, skipped
when absent so an older peer reads the same bytes), as Serf carries the
coordinate on every ping acknowledgement (`serf/ping_delegate.go`,
`AckPayload`), and `observe_network_coord` takes it as a REQUIRED argument so a
new sample source must say whether its exchange carried one.

**A change of usability is news, however little the coordinate moved
(2026-11-01).** Routing acts only on a coordinate that `is_usable` (error under
0.5), and a starting node's error falls under that bar on a sample that may
move it less than the start-up threshold — so its last publication stayed the
UNUSABLE one, and peers routed around it until the first window filled (~16
minutes). In a settled 5-node layout the coordinate as it stands was usable
after 4 samples; without the fix the published one was not usable within 31.
`UpdateFilter` and `health::monitor::capability_news` both treat the flip as a
change. Found while building a coordinate RESTORE across restarts (Ledlie et
al., NSDI 2007 § 7.1, "begin where it left off"), which was measured and NOT
shipped: on a 5-arm rig the published coordinate's median error in minutes 0-16
was 0.16 and 0.40 for the two restore arms beside 0.40 and 0.21 for two fresh
starts — run-to-run noise larger than any gain, and the bad restore chased two
early 386/810 ms spikes, a node at the maximum error being moved by nearly a
sample's whole weight. Serf persisted coordinates and stopped (hashicorp/serf
#487/#489/#490; `snapshot.go` now skips them, "serf should re-converge"). Patch:
`memory/archive/coord_restore_91_2k_1101.patch`.

### What a change must keep

- **Publish whenever we have a coordinate.** Pinned by
  `a_brand_new_node_still_publishes_its_coordinate`; verified by restoring the
  old behaviour and watching it fail. Before its first window fills, the filter
  publishes the coordinate from its first sample, and again only past the same
  relative threshold
  (`a_node_starting_up_publishes_from_its_first_sample_and_follows_only_a_move`)
  — following every sample there cost ~14 broadcasts in a live node's first
  16 minutes (4 coordinate-publishing peers fill a 32-sample window that slowly).
- **A coordinate that became usable, or stopped being, is published**
  (`a_node_starting_up_is_published_usable_as_soon_as_it_is`; the capability's
  case in `a_capability_change_that_matters_goes_out_at_once`). Do not restore
  a coordinate across a restart without re-reading the paragraph above.
- **What the capability publishes follows a MOVE, never an orbit**
  (`a_coordinate_orbiting_one_point_is_published_once`,
  `a_coordinate_that_moves_is_published_where_it_went`,
  `a_move_still_under_way_at_the_change_is_published_where_it_ended`,
  `a_node_converging_after_start_up_is_never_published_behind_where_it_was`,
  `the_move_that_counts_scales_with_the_nearest_neighbour`). A timed answer
  carries the coordinate as it stands.
- **Feed the filtered minimum, never a raw sample.**
  `SharedState::observe_network_coord` is the single writer and does the
  filtering itself, so no caller can bypass it.
- **Record the sample even when the peer publishes no coordinate yet** — the
  window describes the link, not our current ability to use it.
- ⚠ **If the measurement source is ever replaced by a true network-level round
  trip, revisit the minimum** — over clean samples a minimum chases the low tail
  and the median becomes the better estimator again.
- **Keep the window fed enough to be a window.** `LATENCY_WINDOW_MIN_SAMPLES`
  is paired with `RR_PING_INTERVAL_SECS`; changing either without the other
  puts the filter back where it was. Guard:
  `a_quiet_peers_window_usually_finds_the_fast_mode`, which scores every prefix
  of the real sample rather than its end — asserting on the last answer alone
  passes with the floor removed, because that sample happens to finish beside a
  fast observation (gotcha #502).
- A consumer must check `is_usable()`. The one that routes on coordinates
  (`parallax::led_hop_ms`, since 2026-10-18) prices a led chain's hops from
  peers' PUBLISHED coordinates, held still between moves.

**From the rules file (moved 2026-10-02):**

`NodeCapability.coord` is a Vivaldi coordinate so any reader can estimate the
round trip between two peers, **neither of which is the reader** — the one fact
the routing cost model never had (`NodeCandidate::latency_ms` is only ever OUR
round trip). Additive, `#[serde(default)]`, gated by `features::NETWORK_COORDS`.

Two halves, both learned by deploying rather than by review:

- **Publish it however rough.** Gating publication on `is_usable()` deadlocks
  every node simultaneously: a node refines only against a peer that publishes
  one, all start unsettled, so none ever publishes and none ever settles. The
  error rides WITH the coordinate and the receiver discounts by
  `w = e_i/(e_i+e_j)` — that weighting IS Vivaldi's answer to high-error nodes.
  `is_usable()` is the CONSUMER's gate. Guard:
  `a_brand_new_node_still_publishes_its_coordinate`.
- **Feed the windowed MINIMUM, never a raw sample.** The measurable round trip
  is application-level and carries the remote event loop's scheduling delay —
  measured bimodal at 3-8 ms or 118-158 ms against a peer whose ICMP round trip
  was ~1 ms. `LatencyFilter` answers with the minimum, and ⚠ **deliberately
  differs from Serf's median** because here the slow mode is the MAJORITY, so a
  median would encode the queueing as distance. `SharedState::observe_network_coord`
  is the single writer and filters internally so no caller can bypass it.
- **A window sized in TIME must be read against the rate that fills it.**
  `LATENCY_WINDOW_MS` (5 min) and `RR_PING_INTERVAL_SECS` (120 s) live in
  different files and were never read together: a merely-connected peer put 3
  samples in a window capped at 64, so the "minimum" was a minimum of three and
  answered in the slow mode a third of the time. `LATENCY_WINDOW_MIN_SAMPLES`
  is the floor that fixes it, `LATENCY_SAMPLE_MAX_AGE_MS` the bound that stops
  the floor resurrecting an hour-old estimate. **Before trusting any windowed
  statistic here, ask what feeds it and how often.**

→ `docs/invariants/network.md`

From the rules file (moved 2026-11-29):

**Two coordinates (#91): the capability's MOVES only when the node has moved; the timed answer is the one as it stands.** `netcoord::UpdateFilter` (Ledlie et al.'s RELATIVE heuristic; change past 0.3 of the round trip to the nearest neighbour, floor `UPDATE_MIN_MOVE_MS`) is fed only by `observe_network_coord` and read only by `network_coord_for_publication`; a peer-exchange answer carries `network_coord_now` (`PeerExchangeResponse::coord`), preferred by the asker (REQUIRED `sent_with_it`). Never a fixed threshold on the raw coordinate; a restored coordinate is NOT shipped. A/B `SWARMLLM_COORD_FILTER=0`; DIAG `published network coordinate moved`.

**Two OTHER computers' distance is read from BOTH ends' published minima, at the larger (2026-12-06, #540).**
A region of computers (`docs/plans/regional_chains.md`) cannot be read from coordinates: simulated on the 12-02 fleet,
coordinate noise moved a computer in or out of its region 2.5-9.8 times an hour; the pairs' measured minima, never
(plan § 5 phase 2). Only a pair's two ends can measure it, so each node publishes its windowed minimum to its 32
nearest CONNECTED peers whose window holds `LATENCY_WINDOW_MIN_SAMPLES` (`NodeCapability::rtt_minima`,
`SharedState::published_rtt_minima`), rounded UP to 5 ms — a region's reach is ~200 ms, a coarse figure says less
about where two computers sit, and rounding up never makes a pair nearer; a reader rounds a received figure the same
way. In private mode it says nothing of a pool member or a LAN peer: a ~5 ms pair named by node id tells the public
swarm which computers share a network. `SharedState::pair_min_rtt_ms` is the one reader: this node's own window where
it is an end and still connected to the other; otherwise the LARGER of the two ends' words, `None` unless both spoke.
A computer speaks only for pairs it is one end of, so a pair with one honest end never reads nearer than that end
measured — a lie can only leave its teller out. **Two constraints on any reader (security review 2026-12-06):** two
COLLUDING ends can say anything of their own pair, so a region judges every pair of its members (complete linkage),
never a chain of pairs; and `None` is UNKNOWN, never far — a list holds its sender's 32 nearest, so 32 genuinely near
computers could crowd an honest one's other pairs out of it. A figure is as old as the capability carrying it (a
changed minimum is not news by itself — only the list first filling or emptying is, since an unchanged capability may
wait 40 minutes to repeat and a node's minima fill minutes after it starts); its teller leaves the registry 90 s after
it falls silent. The review found
no path to plant a figure under another computer's id (gossip is signed and the capability arm drops a `node_id`
that is not its sender; `NodeCapabilityUpdate` is not relayed). Prior art: Veracity (Sherr, Loo, Blaze, USENIX
2009) votes on coordinates, and the frog-boiling attack (Chan-Tin, Heorhiadi, Hopper, Kim, TISSEC 2011) shows a
consistent liar passes any check that rejects only what does not fit — so nothing here is judged by fit; Pharos keeps a
local tier of measurements beside its global coordinates. Bounded at the door (`keep_rtt_minima_bounded`: finite,
(0, 10 s], none about the sender, one per peer, 64 kept; `capability_fits` drops a capability listing over 256), and
not news as it moves (`capability_news` holds it, but for the list first filling or
emptying — `round_trip_minima_are_news_only_when_the_list_first_fills_or_empties`). Read today only by `/api/admin/peers`
(`rtt_minima`, each with `both_ends_ms`); the Region pass is its planned reader. Tests:
`a_pair_reads_as_far_as_its_farther_end_says_and_only_where_both_spoke` (red with the smaller taken, and without
the connected check), `this_node_publishes_its_nearest_connected_peers_minima_rounded_up` (red without the sample
floor), `a_node_in_private_mode_publishes_nothing_about_its_lan_peers` (red without the private filter), and the types
crate's `rtt_minima_decode_on_either_release_round_up_and_a_reader_keeps_them_bounded` (red without the self filter).
`list_peers` copies the registry out before serializing, since each row reads it again for a pair's other end
(gotcha #10's class). **Seen crossing the wire** (2026-12-06, `RIG_NETNS=1 RIG_RTT_MS=60 RIG_LINGER_S=600
RIG_PEERS_EVERY_S=60 examples/split_rig.sh split`, debug logs, `~/swarmllm-gate/rtt540/out3/`): A reached 8 samples of
B at ~6 min and published (`why=rtt_minima`); B's `/api/admin/peers` then showed A's entry for B at 65 ms (61 measured,
rounded up) with `both_ends_ms` 61 (B's own window). B samples A about half as often (6 samples at 10 min), so its list
fills ~15 min in. A first run without the first-fill news rule showed nothing in 15 min.

**A round trip over 3 s is no distance** (2026-12-25; `netcoord::LONGEST_ROUND_TRIP_MS`). A peer's first exchange after a start took 22.4 s — it
waited behind that computer's loading, not the line — and as the only sample in the window it WAS the minimum: this node's coordinate moved ~4,400 ms
from a computer on its own network. `LatencyFilter::observe` refuses such a sample; nothing on Earth is 3 s away. HashiCorp's Serf refuses a round
trip over 10 s for the same reason. Test `a_stalled_first_exchange_moves_nothing`.

## Gossip volume: what an idle node was actually saying (2026-09-21)

`docs/FUTURE_WORK.md` #91 asked for the idle rate to be re-measured on a build
carrying the 2026-09-20 manifest fix before sizing anything else. This is that
measurement, and it moved the problem twice.

### The instrument came first

The byte counters alone could not answer *why* a topic was expensive, and
estimating message sizes against publish intervals produced an answer an order
of magnitude out — twice. GossipSub already keeps the counts; `GossipMeter` was
reading two of its six families. `network/bandwidth.rs` now parses all six:

| family | what it answers |
|---|---|
| `topic_msg_published` | what THIS node originated |
| `topic_msg_sent_counts` | that plus everything it forwarded |
| `topic_msg_recv_counts_unfiltered` | every copy the mesh delivered |
| `topic_msg_recv_counts` | what survived duplicate filtering |
| `topic_msg_{sent,recv}_bytes` | the bytes, as before |

`sent / published` is what relaying costs; `unfiltered / recv` is the duplicate
factor; `sent_bytes / sent` is the average message size. All three were guesses
before, and each guess was wrong.

### And a third time, deliberately this time (2026-09-21)

`swarm/models` is 82% of an idle node's upload, and it carries **six** variants.
`docs/FUTURE_WORK.md` #91's two remaining fixes — change-gating
`NodeCapabilityUpdate`, and moving manifests off the broadcast path — target
two *different* variants on that one topic, so the per-topic counters could not
rank them. **Estimating the split from sizes and intervals is precisely what
this entry records getting wrong three times**, so the instrument came first
again: `GossipKindMeter` counts received gossip by `SwarmMessage::kind_name`.

Measured on a probe node holding no models, 217 s window, 9 peers:

| variant | msg/s | KB/s | share | B/msg |
|---|---|---|---|---|
| `ModelManifest` | 2.93 | **92.51** | **86.4%** | **32,332** |
| `ModelDemandGossip` | 16.15 | 6.53 | 6.1% | 414 |
| `NodeCapabilityUpdate` | 1.08 | 3.65 | 3.4% | 3,477 |
| `RegionShardSummary` | 5.00 | 2.19 | 2.0% | 448 |
| `HfSourceGossip` | 3.01 | 1.21 | 1.1% | 412 |
| `ShardAnnounce` | 0.12 | 0.56 | 0.5% | 4,770 |

**The ranking is decisive and it is not close.** Manifests are 86.4% of inbound
gossip bytes; the capability broadcast is 3.4%, and change-gating it cannot
recover all of that because some ticks carry a real change. **The BEP 9 shape
is the fix worth building; `NodeCapabilityUpdate` gating is not**, and that is
now a measurement rather than a preference.

⚠ **Superseded 2026-10-10**: after Trickle cut manifests to a few hundred bytes a
second, the capability broadcast became ~60% of first-copy gossip and was gated
— § "The capability, once Trickle had worked".

⚠ **A manifest averages 32 KB, not the 13 KB this entry and the work queue both
carried.** That figure came from the per-topic average over all six variants,
which the cheap ones drag down. **An average across a mixed population is not a
figure about any member of it.**

⚠ Note the highest message RATE — `ModelDemandGossip` at 16 msg/s — is 6% of
the bytes. Rate and volume rank differently, which is why both are reported.

### The same lesson again, six weeks' worth of confidence later (2026-09-21)

Six of ~28 families is still not all of them, and a tester found the next gap by
arithmetic: their node reported `swarm/models sent_bytes = 389.48 MB` against
`network_traffic.out_bytes = 178.9 MB`. **A part cannot be 2.2x its whole**, and
their marginal ratio held near 5x across three readings minutes apart.

**The counter is not wrong; its name is.** `msg_sent` is incremented at the
first statement of `send_message(peer_id, rpc)` — before the connected-peer
lookup, before the IDONTWANT check, and before
`peer.sender.send_message(rpc)`, which returns `Err` when that peer's handler
queue is full (libp2p-gossipsub 0.49.5). So `sent` means **attempted, once per
recipient**, and a forward dropped for a slow peer is counted and never sent.

Two consequences, both now written into the code:

1. **`sum(topic.sent_bytes) <= out_bytes` is NOT an invariant** and must not be
   asserted, which is what the reporter asked for. Their ask was right in spirit
   and wrong in mechanism: the gap is a measurement of dropped relaying.
2. **`GossipMeter`'s doc comment was the other half of the bug.** It claimed
   these counters were "the figure that matches what leaves the interface". The
   comment reasoned about deliveries while the counter measured attempts — the
   same trap § Timeouts records, where four of five constants had a comment
   about one quantity bounding another.

**Two drop paths, and only one has a metric.** Queue EXPIRY raises
`HandlerEvent::MessageDropped` and increments `publish_messages_dropped_per_topic`,
`forward_messages_dropped_per_topic` and `timedout_messages_dropped_per_topic`
(the last beside each of the first two, so summing all three double-counts).
Queue FULL bumps an internal `failed_messages` map and the peer score and
**touches no metric family at all** — it leaves the crate only as
`gossipsub::Event::SlowPeer`, drained per peer per heartbeat. A fix that read
only the metrics would have missed the half that actually moves on the
congested node that prompted the report.

**And the log could not have answered it.** The default filter is
`swarmllm=info`, scoped to our own crate, so libp2p's own `Send Queue full.
Could not send` WARN never appears: an 82 MB log on this node had **zero**
`libp2p_*` lines of any kind. That was nearly reported as "zero drops here" —
diagnosis rule 2, caught by asking whether the source could have shown it.

**The healthy reading, for comparison.** This node, same hour: gossip
2.674 GB against `out_bytes` 2.830 GB, ratio **0.94**, drops zero — the 5.5%
shortfall is Noise/yamux/QUIC framing. **A ratio above 1 is a node failing to
relay what the mesh hands it**, which is a capacity problem on that node and not
an accounting one.

⚠ **`sent_msgs` is not a publish rate**, and reading it as one is how
`swarm/regions` looked unfixed after v0.3.196 change-gated it. It includes
forwards times recipients. Measured on this node after the fix: **0.12
published/s against 236 sent/s** — the publish gate works, and essentially all
of the volume is relaying for a swarm still mostly on older builds.

### What it found

A probe node holding no models and serving nothing, on the live swarm:

```
topic          pub/s  sent/s  recv/s  unfil/s   dup   KB/s in   B/msg
swarm/regions   3.79  132.03   87.40   114.65  1.31      62.4      557
swarm/models    0.03    6.90    5.99     7.79  1.30      98.8   12,993
gossip total: 161.7 KB/s in, 157.4 KB/s out — ~2.6 Mbit/s to do nothing
```

Three conclusions, two of which contradicted the leading hypothesis:

1. **Duplicates were never the problem.** The duplicate factor is 1.31;
   GossipSub's deduplication was working. Tuning `mesh_n`, enabling IDONTWANT or
   disabling `flood_publish` would each have bought almost nothing.
2. **`swarm/regions` is a message-RATE problem**: 87 inbound per second at 557
   bytes. The probe itself published 113.7 messages per 30 s tick — ~93
   `ModelDemandGossip`, 20 `RegionShardSummary`, one wishlist — **about models
   it did not hold, carrying demand it had never measured.**
3. **`swarm/models` is a message-SIZE problem**: 13 KB per message, 6 per
   second, because a manifest carries every shard's full tensor table.

### The demand loop

`region_demand` is written by the inbound `ModelDemandGossip` handler AND
iterated wholesale by the publisher, which stamped `publisher: our_id` on every
entry. So each node re-originated the union of everyone's demand every 30 s, and
each round refreshed the timestamps the staleness check relies on — the entries
could not age out. A node that had served zero requests published 93 of them.

Fixed by splitting the two facts that shared one map: `local_region_demand`
(what we measured, keyed by model, maintained by `decay_request_counts`) and
`region_demand` (the merged view, still what scoring/pruning/wishlist read).
The publisher reads only the former. The key types differ, so the old code does
not compile at the publish site; `the_demand_we_gossip_is_the_demand_we_measured`
guards the rest of the file.

### The newcomer flood

`broadcast_manifests` treated "a peer we have not announced to is connected" as
a reason for a full BROADCAST round. Gossip cannot address one peer, so one join
cost every node in the swarm a full copy of every manifest. Measured directly:
restarting one probe took `swarm/models` inbound from 98.8 to **398.3 KB/s**,
and peers reconnect about 7 times an hour on an 8-peer node, so the trigger
fired roughly as often as the 5-minute periodic round — enough to about double
the full-round rate.

⚠ **An earlier version of this section said once every 80 s, and that was
wrong.** It counted `connection established` lines, which include the
post-restart dial burst (16 in one minute) and libp2p's several connections per
peer; a later sample was half OUR OWN probe node being restarted. Re-measured on
a window with no restart and no test node: **7 `io_error` closes in 57 minutes**
across 3 peers, 6 of them from 2, with dial failures bounded at 5 attempts and
exponential backoff. Note gotcha #46 — every peer fires a `clean_close` or
`idle_timeout` on KEEP_ALIVE expiry, so only `io_error` closes are a signal at
all — and `closed_findings.md` 08-29, which already settled peer churn as "that
peer's link, not our logic". The fix still stands: one join should not cost a
swarm-wide flood at any frequency, and the 98.8 → 398.3 KB/s spike per join is
measured. Its share of the steady state was overstated.

`NetworkCommand::SendDirectMessage` already carried any `SwarmMessage` over
request_response, and `requests.rs`'s fall-through dispatches it exactly as a
gossiped one — so the catch-up needed no new variant, no feature bit, and works
against peers that predate it. The periodic full round remains as the bound on a
catch-up that failed to land.

BitTorrent's answer is the same shape and older: BEP 3 sends the bitfield to the
peer that connected, over that connection, and broadcasts only per-piece `have`
deltas afterwards; BEP 9 fetches torrent metadata on demand in 16 KiB blocks,
verified against the infohash, rather than flooding it.

### Verified, not assumed

- Region summaries: published **3.79 → 0.08 msg/s**, the residual being the
  designed 5-minute anti-entropy round.
- The change-gate's null control: planting `timestamp_ms` into the digest turns
  `an_unchanged_region_summary_is_not_rebroadcast` red, which is the exact way
  this gate would silently stop gating.
- The demand guard's null control: the pre-fix read planted back into
  `health/monitor.rs` fails `the_demand_we_gossip_is_the_demand_we_measured`.
- The catch-up path: `DIAG: caught a new peer up on manifests directly` observed
  nine times with `delivered=1 of=1`.

### Still open

A manifest is still a broadcast payload; the BEP 9 shape (gossip `(model_id,
manifest_hash)`, fetch the tensor table on demand, verify against the hash) is
the remaining structural fix. The capability broadcast this section once listed
here is change-gated since 2026-10-10 — next section.

## The capability, once Trickle had worked (2026-10-10)

### What was measured

The 2026-09-21 ranking (manifests 86.4%, capability 3.4%) was taken BEFORE
Trickle. Re-read on the release node (.232, 2.6 h up, 6 peers, idle) it had
inverted: `ModelManifest` 208-428 B/s, `NodeCapabilityUpdate` 0.2 msg/s × ~4.9 KB
≈ 976 B/s — **about 60% of first-copy gossip bytes**, the largest kind left.
**A ranking is a fact about the system at the time it was taken; fixing the top
item reorders it.**

### What it replaced

Every broadcast round (30 s on a small swarm) published the capability whole,
changed or not. Now `health::monitor::capability_needs_broadcast` publishes it
when `capability_news` finds a field that differs from what was last SENT, or
every `CAPABILITY_HEARTBEAT` (5 min). The shape is Kubernetes KEP-589
("efficient node heartbeats": a small frequent lease for liveness, NodeStatus on
a meaningful change or every 5 min). The lease exists here already —
`HealthPing`, any message and the libp2p liveness tick refresh `last_seen` — and
**no version ages a capability out** (checked before building: the only readers
of how long ago a peer spoke are the 90 s eviction and the dashboard's healthy
flag, both on `last_seen`), so a slower repeat drops no peer. Nor does a
newcomer learn slower: a capability is installed only for a peer already in
`peer_registry` (`daemon/dispatch` drops it otherwise), a connection — direct or
relayed — is what puts a peer there, and identify sends our capability point to
point on every new connection (`network/manager/identify.rs`, the
`connected_node_ids` transition). The repeat only ever reached peers that had
already been sent it.

The comparison is whole-struct (serde, field by field) after carrying over what
is not news, so **a field added later is news by default**. Carried over:
`uptime_seconds` (moves every tick by construction), the observed-latency hint,
figures inside a deadband measured from the last SENT value (memory 256 MB,
disk 1 GB, coordinate 5 ms — send-on-delta, so a value on a grid line cannot
flap), and **free RAM wherever its one reader would not see it**. A worker's own
decode timing (`ResidentModelLayers::decode_us_per_layer`, FUTURE_WORK #3 (f),
2026-10-18) is retimed on every step it runs, so its deadband is a FACTOR, 1.5x
(`CAPABILITY_SPEED_DEADBAND`), and its appearing or going is news; the fastest
of 32 steps it is drawn from barely moves between rounds (guard
`a_workers_own_speed_is_news_only_past_its_deadband`).

### The field that held it open

The first gated build only halved the rate on the two-node rig (7 updates in
420 s vs 14 on .232). Making the publish NAME its changed fields
(`DIAG: capability published`, debug, field `why`) found one: `ram_available_mb`, the
host's free-memory reading, which moves with every other program on the
machine. Its only reader is `NodeCapability::memory_for_model_layers_mb`, which
falls back to it only from a node stating neither a RAM budget nor a card —
never this build. So it is carried over whenever that reader's answer would not
change, and keeps its deadband where it would.

### Verified (2026-10-10, `examples/capability_gate_rig.sh`, two empty nodes in a private network namespace)

| build | host | updates B received in 420 s | reasons A logged |
|---|---|---|---|
| .232 | idle | 14 | — (ungated) |
| gate, free RAM deadbanded | idle | 2 | `ram_available_mb` ×2 |
| gate, free RAM carried over | 1.5 GB allocated/freed every 15 s (MemAvailable swinging ~1.6 GB) | **1** | `first`, then `heartbeat` |

Null control: with the carry-over disabled,
`free_ram_is_news_only_where_a_peer_reads_it` fails.

### What a change must keep

- Liveness stays on `HealthPing`/`last_seen`. Anything that starts ageing a
  capability by its arrival time must first drop the heartbeat below its window.
- A new figure that moves on an idle node needs a deadband or a carry-over in
  `capability_news`, or it silently re-opens the gate — the publish's `why=`
  shows which.

## The manifests again, once the capability was gated (2026-10-11)

### What was measured

The release node on .234 (the capability gate's release), 3.0 → 4.1 h up, 7
peers, idle, two `/api/admin/stats` readings 1.08 h apart:

| | B/s |
|---|---|
| total out | 8,745 (5,803 gossip, 2,942 other) |
| `NodeCapabilityUpdate`, first copies | 167 (976 on .232: the gate holds on the live fleet, −83%) |
| `swarm/models` sent | 3,438 — **59% of the gossip it sent** |
| `ModelManifest`, first copies | 442 — 0.0123 a second × 36 KB, 40% of first-copy bytes |

44 manifests an hour is ~22 versions once per 30-35 min — exactly the quiet
window plus one round, so every one was a repeat. Each arrived ~4.2 times
(`recv_msgs_unfiltered / recv_msgs`), so most of the topic's bytes were copies
of a message the node already had. Nothing was being repaired: 0 messages
dropped, 0 send failures in the window.

### What changed

`MANIFEST_QUIET_WINDOW` 30 min → 2 h. Nothing reads the repeat: a change is
published the tick it happens, a newcomer — and a peer that dropped and came
back, since `peers_told_about_manifests` keeps only connected peers — is caught
up point to point until delivered, and the registry never expires a manifest
that stops being repeated. The window bounds only the repair of a gossip message
lost in flight. Two hours sits under RPL's default Trickle ceiling for the same
job, "repeat consistent state rarely" (RFC 6550 § 17: Imin 2^3 ms doubled 20
times, ~2.3 h). Expected: a quarter of the repeats; check on the next reading
once the fleet runs it (`ModelManifest` first copies ≤ ~0.004 a second).

### What was set aside, and why

FUTURE_WORK #91 (2) planned a manifest without its tensor table. The reading
says the cost is now the COPIES, not the size, and a smaller message flooded
4.2 times still floods. The standard answer to "large, rarely changing, already
held" is announce-then-pull — Bitcoin's `inv`/`getdata`, Plumtree's lazy push,
GossipSub's own IHAVE/IWANT one level up: gossip `(model, hash)` and fetch the
manifest point to point only for a version one lacks. It also keeps
`compute_hash` and the verify-before-header order as they are, which the
table-less manifest had to reorder. #91 now carries that instead.

### What a change must keep

- Anything that starts relying on the periodic repeat — a registry that ages
  out an unrepeated manifest, a heal that waits for a re-announce — must shorten
  the window first.
- The direct catch-up is the delivery guarantee; a change to who counts as
  "told" changes what the window may be.

## The repetition, not the size: holders re-announcing each other (2026-09-23)

### What was measured

The release node on v0.3.200, 1 h up, 280 s window, zero inference, no downloads:

```
transport   42.2 KB/s in, 41.9 KB/s out  (~0.34 Mbit/s each way, ~110 GB/month)
gossip      39.9 KB/s received as delivered by the mesh, ~9 KB/s after dedup
by kind     ModelManifest      86.8%   0.22 msg/s   34,892 B/msg
            NodeCapabilityUpdate 7.9%   0.20 msg/s    3,617 B/msg
            everything else      5.3%
```

So after .196/.197 the manifest is still ~87% of what an idle node receives, but
the SHAPE of the cost is now visible: 0.22 manifests a second is **~66 per
5-minute round**, and in that window the registry logged no manifest that
genuinely changed. Every one was a holder re-announcing, on its own full round,
a manifest another holder had announced minutes earlier. Holders' round
counters are phased independently (by design, so they do not burst together),
so a model held by *k* nodes went out *k* times per round.

### What it replaced, and why not the tensor-table redesign

FUTURE_WORK #91's plan was to stop SENDING the tensor table (~92% of a
manifest), letting receivers derive it from the GGUF header. Reading the code
end to end showed it was more than "reorder one security check":

1. `verify_hash_strict` runs on gossip INGESTION too (`daemon/dispatch/mod.rs`,
   the `ModelManifest` arm), not only in `acquisition.rs` — the entry said
   registration did not verify. A node that hears of a brand-new model has no
   shards and no header, so it could not verify a table-less manifest there.
2. There is no peer-to-peer way to fetch `gguf_header.bin`; a node gets it from
   shard 0, the original GGUF or HuggingFace. (Loading needs it anyway, so
   deriving at LOAD time is always possible — the problem is only ingestion.)
3. GossipSub forwards the same bytes to every mesh peer, so "omit the table
   when every CONNECTED peer supports it" still reaches older nodes two hops
   away, which reject it (a rate-limited warning, no penalty) and stop learning
   those models. The documented way to change a gossip format is a new
   versioned TOPIC and a dual-subscription window — Ethereum's consensus layer
   puts the fork digest in every topic name for exactly this
   (`consensus-specs/specs/phase0/p2p-interface.md`: "Changing gossipsub/broadcasts
   requires a coordinated upgrade where all clients start publishing to the new
   topic together").

That is a protocol migration. Suppressing the repetition gets the same order of
saving with no wire change at all.

### The rule: RFC 6206 (Trickle) suppression

"A node that has recently heard exactly what it was about to say says nothing."
Trickle was designed for this — many nodes holding consistent data, each
tempted to re-advertise it on a timer — and its central parameter is the
redundancy constant *k*: transmit only if fewer than *k* consistent copies were
heard this interval. Here *k* = 1 and the interval is `MANIFEST_QUIET_WINDOW`
(30 min):

- `state.models.manifest_heard` records `(model → hash, when)` for a manifest
  the WHOLE SWARM was handed — a verified gossiped copy, or our own broadcast.
- `broadcast_manifests` skips any manifest whose exact hash is in there and
  recent, on a full round or as a "change" it merely learned from that gossip.
- A DIFFERENT hash is never suppressed: two holders disagreeing is information.
- A version heard BEFORE this node last changed its own does not count (#224,
  2026-10-11; § "The interval starts at our own change" below).

Two details decide whether it is safe, and both are enforced by construction:

- **Only GOSSIP proves the swarm heard it.** The point-to-point catch-up a
  newcomer is sent arrives as an ordinary `ModelManifest`. Counting it as heard
  would let reconnects (~7 an hour on an 8-peer node) keep every holder of a
  model quiet while the swarm never heard it. `AuthenticatedMessage.transport`
  is now a REQUIRED field, set at each of its four construction sites, and
  `note_manifest_heard` takes it as a parameter and ignores `Direct`.
- **Recorded only after `verify_hash_strict`**, so a forged copy carrying a real
  hash cannot silence the holders who would repair it.

It also closed a latent gap: a full round used to mark every connected peer as
"told", reasoning that the broadcast had just reached them. With suppression a
full round may broadcast nothing, so "told" now means only what the direct
catch-up actually delivered, retried each tick until it lands.

What the periodic round is still for, and why 30 minutes was enough (2 h since
2026-10-11 — § "The manifests again, once the capability was gated"): changes go
out the tick they happen; newcomers are caught up point to point; the registry
never expires a manifest that stops being repeated (`registry.rs` has no
manifest `last_seen` — its only staleness sweep is for shard-holder claims).
What remains is repairing a gossip message lost in flight, and that bound moves
from one round (5 min) to the window plus one round.

### Measured after (A/B, 2026-09-23)

Two isolated nodes (private `gossip_network_id`, no mDNS, no bootstrap), both
holding tinyllama, 40 minutes per arm, identical config — only the binary moved.
Metric: `gossip_recv_by_kind[ModelManifest].recv_msgs`, which on a two-node
network is exactly what the OTHER node gossiped.

```
                     received by A   received by B
v0.3.200                  11              11        (one more every ~5 min)
Trickle build              1               3
```

The Trickle build's sends, all of them: each node's one-time startup
announcement; A's first monitor round (07:42:50); and ONE re-announcement for
the pair at 08:14:11, A's first full round after the window lapsed — B's full
round came up the same second, had already heard A's, and stayed quiet. Every
other round on both nodes (144 of 146) logged `sent=0 suppressed=1`, so the
mechanism fired rather than the outcome changing for some other reason.
Scripts: `trickle_ab_v2.sh` (session e3b7669c scratchpad).

### Re-measured once the fleet carried it — and why it only half worked (2026-09-25)

Every connected peer ran ≥ v0.3.201. The release node, 57-85 min up, idle,
1660 s window:

```
                   v0.3.200 (09-23)          fleet on Trickle (09-25)
transport          42.2 in / 41.9 out KB/s   31.3 in / 23.5 out KB/s
gossip (mesh)      39.9 KB/s                 26.0 KB/s
ModelManifest      0.22 msg/s, 86.8%         0.083 msg/s, 74.9%, 40.6 KB each
```

2.6x fewer manifests, but 138 in 28 minutes where 19 known models predict ~19.
A probe node logging every received manifest (`DIAG: manifest received`,
debug, with each part's hash prefix) settled it: **every model had ONE
publisher, and 9 of 18 arrived in 2-5 VERSIONS** — the same parts carrying
different real hashes (no placeholders): holders that disagree about a part's
bytes, `docs/FUTURE_WORK.md` #61. Those nine were 100 of 111 and 63 of 64
gossiped copies in two windows (~90%); every model whose holders agree arrived
0-2 times in ten minutes.

**Mechanism.** `manifest_heard` held only the LAST hash per model. With two
versions in the swarm each holder's last-heard hash was always the other's, so
its own never counted as heard and it re-announced every full round, for ever —
the disagreement re-published every five minutes although receivers keep their
own hashes over a stranger's (`keep_known_hashes_over_contradicting_ones`) and
learn nothing from the repeat. RFC 6206 leaves "consistent" for the protocol to
define (its §6); here consistency is per VERSION. Keyed by `(model, hash)`,
each version goes out once per window swarm-wide and a disagreement is still
published. Test: `hearing_another_version_does_not_unhear_this_one` (red with
the old last-hash-only behaviour). **Expected after the fleet updates:** about
one manifest per version per window, ~0.02 msg/s where 0.083 was measured —
to be re-measured, not assumed. The tensor-table redesign stays deferred: it
would shrink each copy, while this removes the copies.

### The interval starts at our own change (2026-10-11, #224)

`broadcast_manifests` reasoned that "a change we made ourselves cannot have been
heard by anyone yet". It can, when the change RETURNS to a version this node
broadcast before. Caught by `outvoted_rig.sh ORDER=late` (A and C healed before B
joins): A and C broadcast the agreed manifest, then — their fresh databases
holding no origin record — adopted the contradicting hash B gossiped on joining
(#382 adopts one for a held part to queue the re-check), caught B up point to
point with THAT version, deleted their part (announcing the zeroed hash) and
re-fetched it, returning to the agreed version. Its record in `manifest_heard`
was A's own broadcast from minutes before B existed, so the return was
suppressed for the 30-minute window; B, told only the contradicting version,
logged "no manifest of the same layout has named their hash yet — waiting for
one" every pass and its heal never ran (> 800 s, A and C on .234). The field
shape is any holder whose parts came from peers (no origin record) and a
newcomer caught up while its manifest is off the agreed version.

RFC 6206 §4.2 resets the interval on an inconsistency, and a node's own change
of state is one: only consistent transmissions heard in the CURRENT interval
suppress. So `HealthMonitor::last_announced_manifests` keeps WHEN each version
became ours (`note_announced`), and `manifest_needs_broadcast` counts a heard
record on the "changed" arm only when it postdates that. A change learned from
gossip was heard on arrival — after we last announced the version we are
leaving — and stays suppressed; an unchanged manifest is judged as before, so
the per-version keying above is untouched. Test:
`returning_to_a_version_heard_before_we_left_it_is_announced` (red with any
heard record counting). Rig: `ORDER=late` with A and C on the fix.

### A change a peer handed over is its sender's to announce (2026-11-20, #91 (2n))

The #224 line counts only a hearing after we left a version, and only GOSSIP is a
hearing — so a version a peer handed over POINT TO POINT read as a change of
ours. Read at `-v` on the live node's restart (2026-11-20 18:26:58-18:27:27Z,
`~/swarmllm-gate/clock_soak`): the first round sent 0 and suppressed 44; between
it and the second, 49 manifests were registered with a new hash, every one from
a peer's catch-up (`transport=Direct`, 0-3 s after its connection, four senders)
replacing the copy read off disk at the start (tinyllama's `manifest.json`:
publisher 0, both part hashes blank; the 27B's: 20 of 32 blank). The second
round **sent 32** (~56 KB each, flood-published to every peer). The 08:36Z
restart that morning read the same (sent 0, then 31).

Demers et al. 1987 draw the line: the site with an update spreads it (rumor
mongering — gossipsub relays every gossiped copy on its own); pairwise
anti-entropy — here the catch-up, digests and pulls — repairs what spreading
missed and is not spread again. So `ModelRegistry::register_peer_manifest`
answers whether this node's version became EXACTLY the sender's (a version our
corrections altered — a hash from the origin, one we knew — is ours and still
announced), dispatch notes it (`ManifestSync::note_taken`), and
`manifest_needs_broadcast`'s REQUIRED `taken_from_a_peer_at` skips that change
when it was taken after we announced the version we left
(`taken_since_we_left`). #224's return to the agreed version was this node's OWN
registration, never a take, so it still goes; a take before we announced (no
version yet) and a full round's repeat are judged as before. Test:
`a_version_taken_from_a_peer_is_not_broadcast_as_our_change` (red with the
argument ignored); DIAG `taken_from_peers` on the round's line.

## A chained hop's refusal goes to the coordinator (2026-09-25)

**What happened.** The first live run of a composite failover
(`examples/split_rig.sh failover`) spliced C and D in for a failed last
segment, then — through a separate defect (`docs/invariants/scheduling.md`,
gotcha #706) — sent D a decode step for a conversation D had never been given.
D refused in 5 s ("no longer holds the conversation"). The coordinator heard
nothing and waited out the segment deadline, 290 s. D's log shows the refusal
sent; C's log shows it RECEIVED — by C, the previous hop of the chain, which had
no waiter and dropped it.

**Why.** `layer_forward.rs` has seven places that send a `LayerResult`. The
success path and the two chained-send failures computed `reply_target` — the
coordinator when the forward names one (`requester_node_id`, the `0x07`
trailer), the sender otherwise. The four early failures — no manifest, no local
shards, an invalid layer range, and the WORKER ERROR that carries every refusal
the worker makes — answered `sender_peer_bytes`. On an unchained forward those
are the same node, which is why nothing noticed; in a chain they are not. The
coordinator was ready for it: `PendingLayerResult::chain_members` accepts an
error from any hop of the run. Only the address was wrong.

**The fix, at the type.** `reply_target` returns a `ReplyTo` newtype that
nothing else constructs, and `send_error_result` takes one — so a reply
addressed to the raw sender no longer compiles. The handler resolves it through
one closure at every send, as the success path always did, so a connection made
while the worker computed is still used. Test:
`a_chained_hop_that_fails_tells_the_coordinator_not_its_predecessor` (red with
the closure returning the sender). The tensor-parallel partial is the one
deliberate exception: a TP forward is never chained, so its sender IS the
coordinator.

"One invariant, N paths" (`architecture.md`), in the network layer: the rule
"a result goes to whoever is waiting, not whoever handed you the work" was
written down (gotcha #354) for the success path and implemented on three of
seven.

**From the rules file (moved 2026-10-02):**

**`layer_forward::reply_target` is the single answer**, and it returns a
`ReplyTo` nothing else can build, so `send_error_result` cannot be handed the
raw sender. In a chain the sender is the previous hop, which is not waiting:
four of the handler's seven reply paths (no manifest, no shards, bad range, the
worker refusing) answered it, it dropped the refusal, and the coordinator sat
out its whole segment deadline — 290 s on the first live composite failover
(gotcha #707) — for a refusal the tail gave in milliseconds. The coordinator's
waiter already accepted an error from any `chain_members` hop; only the address
was wrong. The tensor-parallel partial still goes to the sender, correctly: a
TP forward is never chained.

→ `docs/invariants/network.md` § "A chained hop's refusal goes to the coordinator"

### A refusal that cannot be addressed past its hop is passed on by that hop (2026-10-20, #305)

**What happened.** The security review of #303 found the undecryptable twin of gotcha #707: a
node that cannot open a forward answers the connection the frame came in on
(`pipeline_stream::refusal_for_undecryptable`), and in a chain that is the PREVIOUS HOP, which
held no wait and dropped it. It cannot answer the coordinator instead: the frame's
`requester_node_id` is cleartext the seal did not authenticate, so a forger could make an
honest hop refuse another node's request — and a chained run resends on nothing, so that
refusal would end it. Measured with `split_rig.sh refusechain` (TinyLlama, A driving, a decode
step travelling A → B → C, C alone running `SWARMLLM_FAULT_REFUSE_DECRYPT`): on v0.3.244 C
refused, B received the refusal and dropped it, A timed the step out — 45.8 s for a request
whose refusal was given in milliseconds.

**Now.** The hop, which recorded the coordinator from a forward whose seal DID open, passes it
on:

- **One intake for results.** Every `LayerResult` this node takes in — from a peer
  (`handle_tensor_payload`), relayed from a proven origin (`handle_relayed_tensor`), or made
  here about a forward it sent (`fail_tensor_forward`) — goes through
  `NetworkManager::dispatch_layer_result`, the choke point; the old per-path report in
  `fail_tensor_forward` is gone.
- **What a hop remembers.** `network::manager::hop_forwards::HopForwards` (it replaces
  `hop_reply_to`): coordinator, onward node (derived from the target's key), the step handed
  on. Kept PAST the next hop's receipt acknowledgement — the refusal comes after it — for
  `MAX_TENSOR_FORWARD_SECS` (600 s), replaced by a newer forward for the request, at most 1,024
  (oldest first).
- **What it passes on.** `take_onward_failure`: an `Error` finish, from the onward node, whose
  step is the one handed on or none, once. The report is the hop's own: the same reason,
  answering the recorded step, NO refusal type (the next hop's "send it again" is about the
  next hop's link, and a chained run resends nothing), attributed to the hop — a chain member
  the coordinator's wait already accepts (`PendingLayerResult::accepts`).
- **Every failed forward names its step.** `fail_tensor_forward` takes the forward's step as a
  REQUIRED argument (`OutboundForward::step` replaces the old tuple; `SendEncodedTensor` /
  `FailEncodedTensor` carry it), so a streamed wait — keyed by its number — hears of an
  undeliverable forward too, the same lesson as #303.

With it: 1.5 s, 200, B logging "passing the next hop's failure to the coordinator", A taking it,
nothing timed out. security-reviewer: nothing at MEDIUM or above — every lever is held already
by the node that would pull it (the onward node could send the coordinator the same error
itself; the coordinator accepts the hop only if it planned it into the chain); the report may be
resent once after an `OutboundFailure` and the second copy is logged as moved on. Before this the
coordinator's timeout was scored against the HEAD of the chain, an innocent peer; now nothing is.

**What a change must keep.** A new path that takes in a `LayerResult` goes through
`dispatch_layer_result`. A hop never addresses a refusal by a frame's cleartext; it passes on
only what came from its onward node. Units: unit tests in `hop_forwards.rs`; the network-level
check is `split_rig.sh refusechain` against a release that drops it.

From the rules file (moved 2026-11-29):

**`layer_forward::reply_target`** is the single answer to who is WAITING; it returns a `ReplyTo` nothing else can build, so `send_error_result` cannot be handed the raw sender (#707). A refusal that cannot be addressed past the hop it came from is PASSED ON by that hop: every `LayerResult` this node takes in goes through **`NetworkManager::dispatch_layer_result`**, which asks **`hop_forwards::HopForwards::take_onward_failure`** (an error from the onward peer about the step handed on, once) and reports it to the coordinator in its own name; `fail_tensor_forward` takes the forward's step as a REQUIRED argument (#305).

## The caller's sampling reaches a remote sampler (2026-09-25)

**What was wrong.** `LayerForward.sampling` was `#[serde(skip)]`: it carried the
request's temperature, top-p, top-k and penalties to a LOCAL last segment and
nothing to a remote one, whose worker then sampled at `SamplingParams::default()`
— 0.7 / 0.9 / 40, no penalties. Gotcha #399 had fixed the in-process half and
called the remote half "the honest state for a segment served on behalf of a
REMOTE coordinator"; that is the usual shape of a split (your computer holds the
first part, peers hold the rest), not an edge case.

**How it was found.** Not by reading: by scoring replies against llama.cpp
(`examples/score_against_reference.py`) on `examples/split_rig.sh repeat`. Four
greedy requests through one warm two-node split of llama-3.2-3b: the first takes
the n-gram path, which samples on the COORDINATOR, and was exact and repeatable;
the other three take the standard loop, which samples on the remote last segment,
and came back as three different replies with tokens the reference ranks 3rd or
4th by up to 2.05 logits. Reassociation (gotcha #370) is deterministic and moves
logits by hundredths — non-determinism plus off-rank choices is SAMPLING. A
teacher-forced rank is what separates "a near-tie flipped" from "this was
sampled", which #106 had been read as for a day.

**The fix.** A `0x0A` trailer (23 bytes) bound into the AAD through
`build_layer_forward_aad`, like every trailer before it. Gated on
`features::FORWARD_SAMPLING` at EVERY sender — the planned send, the failover
stand-in (gotcha #703: a second gate), and a chain head handing it to the next
hop; `peer_supports_pipeline_chain` requires the bit, so an older hop is never in
a chain where it would drop the parameters. The receiver clamps with
`api::clamp_peer_sampling` (gotcha #96's helper, extracted now that there are two
wire sources) — **after** rebuilding the AAD from the bytes as sent, because
clamping first rebuilds different bytes for any out-of-range value and fails the
seal, which reads as a key problem rather than a bad number.

**After.** The standard loop's three replies byte-identical, worst rank 2, largest
gap 0.41 logits. Remote `frequency_penalty` / `presence_penalty` work for the
first time: `0x08` (2026-09-21) shipped the history, but the values never arrived.
Tests: `the_callers_sampling_reaches_the_segment_that_samples_when_it_can_read_it`,
`a_hop_that_cannot_hand_down_the_callers_sampling_is_never_chained`,
`encrypted_envelope_carries_the_callers_sampling`,
`a_peers_sampling_is_clamped_after_the_seal_is_checked` — each red with its half
of the fix removed.

## A downloaded shard is hashed off the event loop (2026-09-25)

**What was wrong.** When a peer-served shard finished, `requests.rs` ran
`ShardStore::verify_shard` — a single-threaded BLAKE3 pass over the whole file —
inline, on the swarm event loop, which is the only consumer of every ping,
gossip message and tensor forward. `examples/split_rig.sh fetch` measured it on
v0.3.205: a 533 MB part of llama-3.2-3b logged `network event loop stalled …
arm=swarm_event:RequestResponse took_ms=206` at the moment it completed. Every
split this node was serving waited those 206 ms, once per part, and every
latency the node measured over that window carried them (`docs/FUTURE_WORK.md`
#108).

**Why it was not a one-line `spawn_blocking`.** It is the accept gate for
untrusted bytes, and both of its outcomes mutate state only the loop may touch:
quarantine, re-fetch, trust penalty and repair on a failure; holder
registration, the `ShardAnnounce`, the model reload and releasing the
download's claim on success.

**The shape.** libtorrent draws the same line: pieces are hashed on dedicated
threads and the verdict is posted back to the network thread. Here the hash runs
on the blocking pool and the verdict comes back through `shard_verdict_tx` — its
own channel, because the verdict carries a `SwarmError` (only a COMPLETE transfer
that hashes wrong implicates the sender) and `NetworkCommand` lives in the types
crate. `finish_p2p_shard` runs the rest on the loop. Three details the move
created: the download's claim stays parked until the verdict, so nothing else can
start writing the shard; a shard deleted while it was hashed is not registered;
and a hashing task that fails is our fault, never the peer's.

**After.** The same rig logs no stall. Guard:
`the_network_loop_never_hashes_a_shard_inline`, which flattens whitespace so a
rustfmt-wrapped call is seen, and was checked against a planted stray file.

**Its sibling on the DISPATCHER (#108b).** The manifest persist hook ran inside
`register_manifest`, which the dispatcher calls for every gossiped manifest, so
a redb commit — fsync included — ran on the only consumer of everything the
network delivers. The entry warned that a spawned write needs per-model
ordering: two quick updates must not land out of order. The answer is not to
order the writes but to make order irrelevant: the hook marks the model dirty,
and one background writer writes the registry's CURRENT record for it. One
writer means no concurrent pair; reading at write time means whichever update
came last is what the next write reads. With no runtime (a synchronous caller)
it still writes inline — there is no loop to stall. The same shape as the
nickname persist on 2026-09-24.

From the rules file (moved 2026-11-29):

Never hash a whole shard on the swarm event loop (#108): hash on the blocking pool, post the verdict back (`shard_verdict_tx` → `requests.rs::finish_p2p_shard`, ON the loop). Guard `the_network_loop_never_hashes_a_shard_inline`.

## The network loop never waits for the disk (2026-10-20, #314)

**What was wrong.** The live node (v0.3.244, serving nothing) logged 65 `DIAG:
network event loop stalled` lines on 10-19, 190 ms to 2.6 s, 43 of them in
`swarm_event:RequestResponse`, 7 in `peer_cache_interval`, and most while this
machine's disk was busy (builds, benches, rigs). Sampling every thread of the
live node every 50 ms across a full `cargo dev-test` (`examples/thread_sample.py`)
caught 8 stalls; in 6 of them a Tokio runtime worker sat in syscall 75,
`fdatasync`, in the kernel's `blk_mq_get_tag` — waiting for a free slot in the
disk's queue. Nothing in the repo calls `fdatasync`: our own syncs are
`sync_all` (`fsync`, 74). redb's commit is `sync_data`
(`file_backend/optimized.rs`), so every stall in a sync was a database commit.

**Two ways a commit stalled the loop.** (1) The loop committed itself:
`peer_cache_interval` replaced the peer-cache tree every save, inline. (2)
Another task committed on a worker that had just woken the loop — the waker's
worker puts the woken task in its LIFO slot, and tokio 1.53 lets no other worker
steal that slot, so the loop waited out the other task's commit. That is gotcha
#831's mechanism (`nvidia-smi` polled on a worker, #244), where the fix was
`without_starving_the_runtime` (`block_in_place`); tokio's `block_in_place`
moves the LIFO task to the stealable queue before it hands the worker's core to
another thread (`scheduler/multi_thread/worker.rs`, "Except for the task in the
lifo_slot, all tasks can be stolen").

**The shape.** At the one choke point every write goes through,
`Database::with_write_table` runs the transaction under
`without_starving_the_runtime` — `begin_write` too, since it waits for the
previous writer. That covers every task without a list of callers to keep up.
A task that commits still waits for its own commit, so the loop must not commit:
`NetworkManager::save_peer_cache` takes its snapshot of the connected peers and
hands the merge and the write to `peer_cache::CacheWriter` on the blocking pool;
each save is numbered and one older than the last written is dropped, since two
in flight may start in either order. The shutdown save is awaited — the cache is
what the next start dials.

**Measured.** `a_commit_does_not_hold_the_task_its_worker_just_woke` holds redb's
write lock on another thread for 400 ms, wakes a task, and commits: inline, the
woken task waited 384 ms; with the fix it runs at once (asserted < 200 ms).

**Measured against the log, 2026-10-20.** A tester's node (v0.3.245, without
this fix) logged 42 stalls (median 289 ms, max 1.7 s) from the moment an
80 MB/s rsync to its disk began, none in the 26 h before, and asked whether the
loop writes the log or the database synchronously. The log file IS written by
whichever thread logs (`logging::write_to_file`), and on ext4 with ordered data a
small append can wait on the journal (kernel bugzilla 201461). Measured here
under an rsync of 13 GB of build files (ext4, `data=ordered`): a 200-byte append
every 5 ms took at most 0.2 ms at 80 MB/s and 77 ms unlimited, never ≥ 190 ms;
the same append plus `fdatasync` every 200 ms went ≥ 190 ms 6 times in 245 at
80 MB/s (max 808 ms) and 29 in 202 unlimited (max 1.35 s) — the tester's
distribution. The commit is the stall; the log is not, and gets no writer thread.

**A stall line says what the arm's thread did.** Some of the tester's stalls
were in `liveness_interval`, an arm with no `.await` that only writes a map in
memory: a commit on another task delays such an arm only BEFORE it starts, so
the thread itself was held. `network::manager::loop_stall::ArmStart` (every
arm's first statement) records the thread's counters (`getrusage(RUSAGE_THREAD)`,
Linux) and a slow arm's line adds `on_cpu_ms`, `off_cpu_ms`, `disk_faults`
(`ru_majflt`), `waits`, `preempted` and a `likely` reading — none where the arm
ended on another thread. One syscall per arm. Test
`a_blocked_arm_and_a_busy_arm_read_differently`.

**What a change must keep.** A new database writer needs nothing: the wrapper
covers it. A new write ON the network loop is the defect — hand it to the
blocking pool as `CacheWriter` does. Two writes remain on the loop, both rare: the
first inbound connection a machine ever sees (`record_inbound_connection_observed`,
once per machine) and a peer-served part that hashes wrong (`update_trust`, once
per bad part).

**Nor does it read a model's header (2026-10-31).** The stall lines answered
their own question once counted: on the live node, 89 in 38 h (10-30 00Z → 10-31
14Z, v0.3.262-.265, against 65 in ONE day on 10-19), 84 of them in `Identify`
with 200-400 ms on the processor, each within 5 s of a burst of "Learned GGUF
geometry from the local shard header" — and every burst was a node START (84
starts: rigs and gates start nodes on this data directory). Startup's scan
learns the geometry of the models it holds PARTS of; the first peer's Identify
then ran `refresh_swarm_capacity`, whose `refused_model` asked `gguf_meta_for`
for every registry model and parsed, ON the loop, the header of each model held
as a header only (nine here, ~28 ms each: candle's `Content::read` takes the
whole vocabulary). The snapshot now asks `SharedState::refused_model_if_learned`
(no disk), and the health tick learns what is missing first, on the blocking
thread it already reads the model budget on (`learn_geometry_of_known_models`).
An unlearned model reads as "not refused" for at most one tick. Tokio's rule is
the reference: a task runs at most 10-100 µs between `.await`s (Alice Ryhl,
"Async: What is blocking?"). The other 5 stalls in those 38 h: 4 blocked
(`ConnectionEstablished` 1.46 s during #155's re-dial storm, 2 `RequestResponse`,
1 `Identify`) and 1 page fault. Test
`the_snapshot_reads_no_header_and_the_tick_learns_it`.

**Nor waits on a lock another task holds through a commit (2026-11-02).** A
"blocked" stall in `RequestResponse` (141 ms, all off the processor, ONE wait)
came while a full `cargo dev-test` loaded the disk. A sampler reading every
thread's `wchan` every 10 ms (`/proc/<pid>/task/*/wchan`; `syscall` needs ptrace)
showed no loop thread in a disk wait — the loop sat on a lock — and one runtime
worker in back-to-back flushes (`folio_wait_bit_common` then `submit_bio_wait`,
the shape of `fdatasync`) every ~95 ms for 1.16 s; the loop's wait ended in the
gap between two of them. A search for code that holds a lock across a commit
found one that the loop also takes: `TrustManager::decay_all` (every 30 s health
cycle) walked `peer_registry` with `iter_mut` and committed each peer's score from
inside the loop — every shard write-locked through its own commit, peer after
peer — and the loop's request arm touches the registry first thing
(`refresh_peer_last_seen`). That the sampled worker WAS that pass is inferred, not
seen: the database file's commits come in bursts of 3-4 about every 28 s, but the
health cycle saves other figures too.
It is the synchronous form of the DashMap-across-`.await` rule, and
`clippy.toml`'s lint cannot see it. Now `decay_scores` changes the scores under
the locks and returns what moved (it is handed no database), and one
`Database::put_json_many` writes them after; a score at the default writes
nothing. Test `a_decay_pass_commits_once_with_no_registry_entry_locked` asks the
registry, from a hook run before the commit (`Database::on_commit`, tests only),
whether any entry is locked — the old code: 58 sightings over 40 commits; now
none, one commit. The standard answer, held to here: no lock across I/O, and one
transaction for many rows rather than a commit per row. One more guard is held
across commits — `escrow::cleanup_expired` (an escrow entry and the credit
balance, one commit per expired escrow) — and nothing on the loop takes either.
To name the next one, a request-response stall line now says which message it
was (`swarm_event:RequestResponse:in:ShardTransfer`, `helpers::swarm_event_arm`).

From the rules file (moved 2026-11-29):

`storage::Database::with_write_table` hands the worker's queue off before a commit; the loop's OWN writes go to the blocking pool (`peer_cache::CacheWriter`). Every arm starts with `loop_stall::ArmStart::now()` (set `loop_stall::ArmDetail` if it runs commands or messages); the swarm is polled through `loop_stall::TimedNext`. **No header parse on the loop** (Identify asks `SharedState::refused_model_if_learned`, never `refused_model` / `gguf_meta_for`; the health tick learns geometry) and **no guard on a map the loop touches (`peer_registry`) across a database write** — change under the lock, write after, many rows in ONE commit (`Database::put_json_many`).

### A part's received chunk is written on the blocking pool (2026-12-17, #619)

**The stall.** A part's 8 MiB chunk was written in the `ShardData` arm, on the loop:
`ShardStore::write_chunk` (open, seek, `write_all`). When the kernel throttles a writer behind
dirty pages, that write sleeps. Both of this project's nodes logged it: Proxmox 7 of 8
`reply:ShardData` stalls off the processor, 150-400 ms; this node 100-185 ms off the processor,
plus two on it under WSL2 (141 and 280 ms, page reclaim). A timing of the same write pattern
with nothing else writing (3.5 ms median) missed it: the stall needs the pressure.

**The fix.** `NetworkManager::write_received_chunk` is the one place a received chunk is
written. It hands the bytes to the blocking pool. The completion comes back on
`chunk_written_rx`, and `after_chunk_write` carries the transfer on: the next chunk, or the
part's check. The next chunk is still asked only once this one is written, so at most one write
per part is in flight. An in-flight write counts as the transfer waiting
(`part_transfer_waits_on_an_answer`), so a second start of the part does not call it stranded and
open a second writer. A completion whose transfer ended meanwhile (cancelled, its file handed to
another download, or forgotten) goes no further. Prior art: libtorrent's disk thread posts a
piece's write completion back to the network thread, as #108 already does here for the hash.
Guard: `the_network_loop_never_writes_a_chunk_inline` (planted self-test). A/B:
`SWARMLLM_CHUNK_WRITE=loop`.

**Measured** (`~/swarmllm-gate/n1217/chunkrig/`, the live node stopped, one dev binary, node C
fetching 4 parts of Qwen2.5-Coder-7B, 2.2 GB, from node S over loopback). In ABBA order, the
inline arm logged 4 `reply:ShardData` stalls (721, 893, 239 and 202 ms, all off the processor)
and the off-loop arm 1 (224 ms), with throughput level (12-14 s each way). The off-loop
arm's stall appeared only at `-v`. At info logging, two more off-loop runs logged none. Log lines
are written synchronously to stdout and the log file (`logging::FileWriter`), so a heavily
logging loop can still sleep on the disk. That residual is recorded under #619. Every part
arrived and matched its source byte for byte. In a first run that reached the real swarm (the
loopback probe), the same build fetched the 4 parts from a peer, all 270 writes off the loop,
all parts verified.

### A log line is written by a thread of its own (2026-12-18, #619)

**The stall.** Every `tracing` event was written where it was logged: a `write()` to stdout and a
mutex-guarded `write()` to `logs/swarmllm.log`, on whichever runtime thread logged it — the
network loop included, which logs on nearly every arm at `-v` (a part request alone logs at info).
Two things put that write to sleep: a stdout reader that falls behind (the packaged unit's
journald, `StandardOutput=journal`; a container's log pipe in Docker's default blocking mode; a
slow console window) and the kernel holding writers back behind dirty pages. The signature is an
off-processor stall with no disk fault on an arm that opens no file —
`swarm_event:RequestResponse:in:ShardTransfer` 122-381 ms on Proxmox (3 lines since 11-27), and
`DeliverShardResponse` / `IncomingConnection` 181-202 ms on the chunk rig's SERVING node, which
writes no part at all.

**The fix.** In the daemon (`start_writer_thread`, from `init_tracing`) both layers hand each
event to a writer thread — `log-to-window` and `log-to-file`, one each, so a slow window never
holds back the file a tester sends — and model processes' forwarded lines go the same way. Each
queue is bounded in BYTES: past 8 MiB information and debug lines are left out and counted,
warnings and errors are kept to 32 MiB (Logback's `AsyncAppender` rule: the loop's own stall
report is a warning), and the count is written once the queue is back under 4 MiB. A write that
waits ≥ 100 ms is reported, at most once in 10 min a thread. `flush_before_exit` writes what is
queued before every daemon `exit` and `exec` (update restart) and at the end of `main` — at most
3 s in all, so a reader that cannot keep up loses the WINDOW's tail at exit, never the file's. A
client command keeps writing where it logs (it `exit`s in places). Prior art: `tracing-appender`'s
`non_blocking` (worker thread, bounded channel, lossy, flushed by a guard), Logback's
`AsyncAppender` (drops TRACE/DEBUG/INFO first), slog-async's `DropAndReport`, Docker's
`mode=non-blocking` log option (added because the blocking default stalls the application). Guard
`the_daemons_log_is_written_by_its_own_thread_and_flushed_before_it_ends` (planted self-test
`the_log_flush_scan_catches_a_planted_exit`); unit test
`a_log_line_never_waits_for_a_disk_that_holds_writes_back` fails with the write made synchronous
again (it waited 1.0 s). A/B: `SWARMLLM_LOG_WRITE=inline`.

**Measured** (`~/swarmllm-gate/n1218/logrig/`, the live node stopped, one dev binary, the chunk
rig's two nodes at `-v`, C fetching 4 parts of Qwen2.5-Coder-7B, 2.2 GB, from S over loopback).
`run2.sh`, each node's stdout through a FIFO to a reader held to 16 KB/s, order inline thread
thread inline: inline 82 and 83 stalls on S (106-249 ms, every one off the processor with no
disk fault, on `in:ShardTransfer`, `DeliverShardResponse`, `sent:response`, `Gossipsub`) and the
fetch took 26 and 24 s; the writer threads 0 and 0 stalls on both nodes and 12 and 12 s. The
mechanism fired only where it should: the thread arms logged `DIAG: a log line waited 132-250 ms
for the window` and twice `… 233-236 ms for the disk` (`log-to-file`, behind the fetch's own
writes), the inline arms none. Every part matched its source. `run.sh` first tried pressure from
a `dd` rewriting one 3 GB file in place: 0 stalls in either arm, 4 runs — rewritten pages are
already dirty, so it never raised the dirty count past its own size (gotcha #1329).

## A result names the step it answers (2026-09-25, #113)

**The failure.** A serving node computed a 28.8 MB prompt-pass result and its send
failed (`Tensor result fallback OutboundFailure — upstream will timeout`, field
report 3 of 2026-09-25, then quinn#2809's connection killer). The node KNEW; the
coordinator did not, and waited out its segment deadline before failing over.
The peer was still connected over another link, so one resend would have
delivered it.

**Why a plain resend was unsafe.** Every forward of a request to one segment
carries the same request id and the waiter was keyed by id and pinned node only.
If the first copy HAD arrived and only its acknowledgement was lost, the
coordinator would already be waiting on the next step — and the resend would
resolve that wait with the previous step's activations. No error; a wrong reply.
This is the at-least-once delivery problem, and the fix is the one idempotent
producers use (Kafka's producer id + sequence number): the receiver matches on
(request, step) and drops a copy of a step it has passed.

**What the step is.** `(index_pos, layer_range)`, not `sequence_num`:
`sequence_num` is 0 on the prompt pass and 1 on every forward after it
(`work_kind_for`), while within one attempt a segment's `index_pos` only grows —
prompt pass at 0, then each decode or verify step at its position. The position
ALONE was the first cut, and a reviewer found the hole the same night: the
planner may give one node two segments of one pipeline (A 0..10, B, A again
15..20), and every failover replay is sent at 0, so a resent copy of one
segment's answer could complete the other segment's wait at the same position.
The range closes it; a chained run's waiter admits every hop's range, since the
tail answers with its own and any hop may refuse with its own. A KV-truncate forward is fire-and-forget (no waiter).
A router retry restarts at 0 with the same id, but a copy from the abandoned
attempt at a matching position carries the same computation. The failover replay
is sent at 0 and its waiter expects 0.

**Wire.** `0x07 | index_pos, layer_start, layer_end` (u32 LE each) after `0x06`, set on every result a forward
produces, failures included. Harmless to an older coordinator without a gate: a
result is not sealed, and its decoder returns after the last trailer it knows and
never reads further — pinned by
`the_step_a_result_answers_rides_after_everything_an_older_decoder_reads` (frame
with = frame without + 13 bytes). The RESEND is gated
(`features::RESULT_STEP`), because only a coordinator that checks the step may be
sent a copy.

**Verified on the rig** (`split_rig.sh repeat`, llama-3.2-3b, A holds shard 0 and
coordinates, B the rest; B wrapped with `SWARMLLM_FAULT_RESULT`, which parks a
result and resends it on the 10 s sweep through the same `resend_lost_result` an
`OutboundFailure` calls):

| arm | B resends | A refused as an earlier step | router retries | reply vs control |
|---|---|---|---|---|
| control | 0 | 0 | 0 | — |
| `duplicate` (every result also resent ~10 s late) | 71 | 70 | 0 | byte-identical |
| `lose` (first eligible result withheld) | 1 (2 s later) | 0 | 0 | byte-identical |

Mixed versions through `split_rig.sh split`: a v0.3.206 coordinator with this
server, and this coordinator with a v0.3.206 server, both 200 across two segments.

**Limit.** The serving node arms a resend only once the coordinator's capability
gossip has arrived, so the first results of a pair that just met are unprotected
— the same limit as every feature gate in this protocol.

**From the rules file (moved 2026-10-02):**

A request's forwards to one segment share its id, so a result matched by id alone
cannot tell step N from N+1 — a late or resent copy would answer the NEXT step,
silently. `LayerResult::answers_step` (the `0x07` trailer, LAST but for a streamed answer's `0x08`) names the
forward — position AND layer range, because one node can serve two segments at
one position; `PendingLayerResult::expects_step` (`ExpectedStep`) refuses any
other. **Every registration sets it from the forward it actually sends** (every
hop's range for a chain; a failover replay waits on 0). `sequence_num` is a
prompt-pass flag, not a counter. Only then may a serving node
resend a result on `OutboundFailure` (`resend_lost_result`, gated on the
coordinator's `features::RESULT_STEP`, once). Test with `SWARMLLM_FAULT_RESULT=lose|duplicate`.

→ `docs/invariants/network.md` § "A result names the step it answers"

## Work a serving node will not run is refused OUT LOUD, and counted per peer whatever its kind (2026-09-26)

**What it replaced.** The dispatcher bounds work for peers with a node-wide
semaphore (8 / 24 / 64 by contribution level) and a per-peer count (half of it,
floored at 4). Three defects in how:

1. **A refused forward was dropped, silently.** `continue` after a `warn!` — but
   the network manager had already answered the `LayerForward` with
   `SwarmResponse::Ack` on arrival (§ "A tensor forward is acknowledged on
   receipt"), so the coordinator knew the peer had it and waited for a RESULT: the
   whole segment deadline, for a refusal made in microseconds. A refused
   `RemoteGenerateRequest` cost the first-token wait the same way. The same shape
   as #707 (a chained hop's refusal sent to the wrong node): the right decision,
   never delivered.
2. **Only `LayerForward` was counted per peer.** Whole-model generations and image
   encodes took the node-wide semaphore alone — and a generation holds its permit
   for the entire reply — so one peer could hold every permit for minutes.
3. **The count's release removed its entry unconditionally** once it read ≤ 1, so
   a slot taken between the decrement and the remove lost its count.

**Now.** `PeerWorkSlot::try_take` (add, check, undo on overshoot) is taken by all
three kinds of peer work and given back by `Drop`; its release removes the entry
only while it still reads zero (`remove_if`, under the map's write lock). A
refused forward is answered by `layer_forward::refuse_forward` — addressed through
`reply_target` like every other reply, stamped with the step — and a refused
generation by `remote_generate::refuse_request`, which repeats the terminal frame
like every refusal on that path. The refusal carries only the address (never the
forward's activations), since one is spawned per refusal.

**The wording is the contract**: `peer_work_refusal()` renders through
`SwarmError::ServiceUnavailable`'s Display, which the coordinator reads as "this
peer cannot serve" (`router::message_means_peer_cannot_serve`) — bar it from this
request's retry and re-plan — and does NOT read as a missing shard, so the peer's
holder claims stay. Pinned by
`a_refused_forward_is_answered_to_the_coordinator_naming_its_step` (red with the
send removed).

**Research.** Google's SRE book, "Handling Overload": an overloaded backend should
reject cheaply and explicitly so the request is retried on another backend, and
keep per-customer limits. Its "overloaded; don't retry" variant exists to stop
retry storms; not needed here, where the coordinator re-plans once with the
refusing node barred.

**What is still open.** An image-encode refusal cannot be said —
`VisionEncodeResponse` has no error field — and admission is per MESSAGE, so a
split request's later token steps compete with new requests on every step
(`docs/FUTURE_WORK.md` #123). Incidence before the change: 0 refusals of any kind
in 9 days of the live node's log.

**From the rules file (moved 2026-10-02):**

A forward was acknowledged on arrival, so dropping it at the dispatcher's caps
cost the coordinator its whole segment deadline. **Every kind of peer work takes
a `PeerWorkSlot`** (forwards, whole-model generations, image encodes — generations
were uncounted and could hold every permit), and a refusal is **answered**:
`layer_forward::refuse_forward` / `remote_generate::refuse_request`, worded by
`peer_work_refusal()` so the coordinator bars the peer and re-plans without
retracting its shards. A spawned refusal carries the ADDRESS, never the payload.
An image-encode refusal still cannot be said (no error field; #123).
**A request that has not started keeps its hands off the last quarter of the
slots** (`admits_a_new_request`) — those are for running requests' next steps.
Real per-request admission needs an end-of-request signal first (FUTURE_WORK #123).

→ `docs/invariants/network.md` § "Work a serving node will not run is refused OUT LOUD"

## A newcomer is told our capability when it is identified, not at the next broadcast (2026-09-26, #120)

A coordinator that has heard no `NodeCapabilityUpdate` from a peer computes
`max_hostable_layers = None` for it, which every routing rung treats as
unbounded (`docs/invariants/scheduling.md` § "The relaxation is scoped"). A peer
is in that state from the moment it connects until its capability first arrives
— by broadcast on its own 30 s health tick, or relayed out of the gossip mesh's
message cache once the mesh forms. Live, 2026-09-26 04:06: a plan made 0.7 s
after a connection handed a whole 14B to such a peer (`max_hostable_layers=None`,
`est_tokens_per_sec=0.0`), which refused it for memory.

**Now** the identify handler, at the "Peer connected" transition, sends
`state.local_capability` — the exact capability this node last broadcast — to the
newcomer over request_response. An existing variant on the existing direct path
(the manifest catch-up's route), so no feature bit; the receiver's handler is
update-only, and our identify reaches it before this message does. If it does
not, nothing is lost: the next broadcast covers it, as before.

**Measured** (two throwaway dev nodes beside the swarm, no models, auto-manage and
updates off, default gossip network so the live v0.3.208 node's broadcast is the
control): between the two nodes carrying the change, the capability arrived
**0.2 ms and 10 ms** after "Peer connected"; from the seven peers on v0.3.208 it
arrived **4.9-5.4 s** after — all within one gossip heartbeat, i.e. from the mesh
cache, not the 30 s broadcast. Cost: one message per new connection (~7 an hour
on an 8-peer node).

### Running requests keep a reserve (2026-09-27, #123)

`dispatch::admits_a_new_request(available, total)`: a forward that starts a
request (`sequence_num == 0`), a whole-model generation or an image encode takes a
slot only while more than `max(1, total / 4)` are free. Under load the node-wide
cap used to refuse a running reply's next step like any newcomer. A sender can
claim to be mid-request, and that only reaches the reserve — both caps still bound
it. Per-request admission proper needs an end-of-request signal; why, and in what
order, is in `docs/FUTURE_WORK.md` #123. Test:
`a_new_request_leaves_a_reserve_for_running_ones`.

## A split token crosses on the pipeline stream, one per (request, peer) (2026-09-27)

**`inference.persistent_pipeline_stream` is measured 2.4x faster on a real link
and stays OFF by default** until the stall below is root-caused. The standard distributed
loop sends each forward on a `/swarmllm/pipeline/1.0.0` stream opened once per
request and peer (`network::pipeline_stream::PipelineStreamClient`), and the peer
answers on it; request-response is the per-forward fallback.

**Measured, WAN** — the spread benchmark, qwen2.5-coder-7b split this node
(RTX 3070, Thailand) L0-14 → a peer (RTX 4050, Belgium) L14-28, one peer 412 ms
away (app-level minimum), A-B-A inside one binary with only this flag changed:
request-response 1.19 tok/s (838 ms/token), stream 2.85 (351), request-response
again 1.20 (832). Verified per result, not by the clock: in the stream arm 0 of
64 results came through the rr dispatcher (`dispatcher received LayerResult`),
64 of 64 in the others. Per-token remote segment over rr: min 669 / p50 766 /
p90 807 ms — each rr message opens a substream. It had been left off after a
LOOPBACK measurement (no win where a round trip is free), which is the wrong
place to measure a per-message cost that scales with distance.

**The key is (request, peer), and it was request alone.** `send_forward` reused
any open stream for the request whatever `peer_id` it was given, so a plan the
coordinator drives across two remote peers would have sent the second peer's
forward — sealed for the second peer — down the first peer's stream. Found by
reading the client before flipping the default (the module doc had always said
"per (peer, request_id)"). `close(request_id)` now drops every stream the
request opened. Test: `a_request_keeps_one_stream_per_peer_and_closes_them_all`.

**Why it is not the default (FUTURE_WORK #133).** With the stream on, the 4-node
composite rig (`split_rig.sh failover`) had a HEALTHY peer B log `pipeline stream
handler started` and then nothing for ten minutes: it never finished reading
A's 1.8 MB prompt-pass frame, never dispatched it, and neither side logged an
error or closed a connection (three direct A↔B connections, no relay). The
request-response path passes the same rig at every gate, and a 7.3 MB prompt
pass crossed the WAN stream fine — size alone is not it. The stream path also
has no receipt acknowledgement, so a stalled frame costs the full segment
deadline (600 s) where rr's `FORWARD_ACK` fails over in seconds. Both need
answers — the stall's cause, and an ack or read deadline — before the default
flips.

**What a change must keep:** only the coordinator's setting matters (every node
registers the acceptor since v0.1.0-alpha.2); any send failure falls back to
request-response for that forward and evicts the stream; a stream read error
resolves the pending result with an error at once (faster than rr's ACK
deadline for a peer that went away).

## A speculative verify is walked where the logits are (2026-09-27)

**What it replaced.** Every speculative verify — the n-gram loop's hits AND
misses, and DSD's rounds — asked the last segment for `spec_logits`: one
full-vocabulary f32 vector per verified position. The coordinator then ran the
acceptance rule on them. On a 128K vocabulary that is 513 KB per position,
2.5 MB for a five-position round (measured on `split_rig.sh repeat` with a
v0.3.209 tail: 66 results of 513,070 bytes, 22 of 2,565,182). On a
Thailand↔Belgium link at 20-50 Mbit/s that transfer costs more than the round
trips speculation saves (`docs/plans/split_speculation.md` projects DSD as
shipped at 1.8-3.4 tok/s against 2.85 with no speculation at all).

**What it does now.** The last segment runs `sampling::sampled_accept_reject`
itself — sample each position with the caller's sampler, keep the drafts while
the sample agrees, stop at the first disagreement with the token it sampled
there (or the bonus after all of them) — and answers with those ids. It is
SpecExec's walk (arXiv 2406.02532); for a deterministic draft (an n-gram match,
a drafter's argmax) it IS the speculative-sampling rule, so the path is exact at
any temperature and DSD lost its greedy-only gate (the argmax-accepting
single-segment Item 2 keeps it).

**Measured** (`split_rig.sh repeat`, llama-3.2-3b, A=[shard 0], B=[1,2,3], both
on the new build): all 273 results B sent were token ids of 43-59 bytes (237 ×
one token, 12 × two, 9 × three, 15 × five), none a vocabulary. Replies scored
against llama.cpp: 119 of 121 tokens rank 1, worst rank 2 by 0.130 logits,
three runs identical. With B on v0.3.209 (the sender gate withholds the walk)
the reply was byte-identical, from logits walked on the coordinator.

**What a change must keep:**
- **Gated at the SENDER** on `SPEC_WALK_AT_TAIL | FORWARD_SAMPLING |
  FORWARD_GENERATED_IDS` (`pipeline::peer_walks_at_tail`). An older peer rebuilds
  the seal's AAD from the flags it parsed (`flags & 1`), so bit 1 would fail
  every encrypted verify it was sent. Our own worker always walks.
- **One writer of the flags byte**, `layer_forward::spec_trailer_flags`, for the
  plaintext frame, the encrypted frame and the AAD; an unwalked forward encodes
  byte for byte as before (`a_walk_at_the_tail_survives_the_wire_and_changes_nothing_when_unset`).
- **A walk travels with the caller's sampling or not at all** — the pool drops
  the flag when `sampling` is absent rather than walk at the worker's defaults.
- **`VerifyReply::accept` reads the shape the tail ANSWERED in**, not the one it
  was asked for, and refuses non-finite logits, too few rows, an empty walk, or
  a "kept" token that was never drafted. The old rule answered non-finite logits
  with `(empty, 0, false)` and callers emitted token 0 as the "bonus".

**From the rules file (moved 2026-10-02):**

A verify's last segment walks the drafts with the caller's sampler and answers
with token ids (`LayerForward::spec_walk_at_tail`, `0x03` flags bit 1, gated at
the SENDER on `features::SPEC_WALK_AT_TAIL`) — 43-59 bytes back where an older
tail sends 513 KB per position (2.5 MB for five on a 128K vocabulary).
**`sampling::sampled_accept_reject` is the one rule** and runs on either side;
**`pipeline::VerifyReply::accept` is the one place** a reply of either shape
becomes accepted tokens, and it refuses what no honest tail sends (non-finite
logits, a "kept" token never drafted). **`layer_forward::spec_trailer_flags` is
the one writer of the flags byte** for the plaintext frame, the encrypted frame
and the AAD. A walk travels only with the caller's sampling beside it.

→ `docs/invariants/network.md` § "A speculative verify is walked where the logits are"

**And it can walk with the request's SHARED noise** (`LayerForward::coupling_seed`,
the `0x0B` trailer, gated on `features::COUPLED_SAMPLING`): Gumbel-max keyed by
(seed, ABSOLUTE position, token id) — `inference::coupled_noise`. Row i of a
verify at `index_pos` predicts position `index_pos + 1 + i`; a drafter keys guess
k at `current_pos + 1 + k`. **Never a relative position** — the two sides then
draw different noise for the same token and agreement collapses silently
(`a_drafter_keyed_at_the_samplers_positions_is_accepted_and_one_off_is_not`).

## A check travels a chain like a decode step does (2026-10-02)

**What it replaced.** Decode steps had chained since 2026-08 (a run of remote
segments hands activations along; the tail answers), but a speculative CHECK
visited every segment through the coordinator: `forward_verify_through_segments`
looped segments one at a time. The n-gram loop — the DEFAULT split path — sends a
check every round, hits and misses alike, so a plan of N remote segments paid N
of the coordinator's round trips per round where a plain step paid one. The
delegated split (FUTURE_WORK #143) makes the head the coordinator, which removes
the requester's distance but not this: a delegate leading [itself, C, D] still
paid C and D separately.

**The mechanism.** The coordinator plans the run with the SAME `plan_chain` the
decode loop uses, filtered to hops advertising `features::CHAINED_VERIFY`, and
sends the head one forward carrying the chain, the reply-to (`0x07`) and the
TAIL's walk (computed for the answering node, not the head). Each hop's worker
computes its layers and ignores the check fields unless it is the model's last
segment (`model_worker::want_spec_output = spec_logits_requested && is_last`),
so the forward keeps them; `layer_forward` hands them on — guesses, walk flag
(gated on the next hop's `SPEC_WALK_AT_TAIL`), seed (`COUPLED_SAMPLING`), rewind,
history (`FORWARD_GENERATED_IDS`). A run that ends short of the last segment
returns hidden states and the loop resumes after it; one that reaches it returns
the walk. Unlike a decode chain, a check may chain with penalties set: its
history rides the head's forward and every hop hands it on.

**What it must keep.** The bit gates the COORDINATOR: an older hop would forward
activations only and the tail would answer a decode step — the wrong shape,
silently. A hop that finds the next one without the bit fails the run out loud
("the next segment cannot carry it") rather than forwarding it. The waiter pins
the tail and lists every hop in `chain_members` (any may refuse), and a chained
check passes `ResendOnRefusal::Never` — the refusal may be any hop's. A failed
chained check ~~fails the request exactly as a failed star check did; nothing
re-runs it unchained mid-round (the earlier hops' caches already hold the
positions)~~ — **superseded 2026-10-20 (#318):** is re-run UNCHAINED by
`forward_verify_through_segments` itself, the run's segments cut back to
`index_pos` (the same answer to "the hops' caches already hold the positions"
the plain decode loop's chained re-run has given since 2026-08-21), and the
caller chains no more for that request (`chain_failed` → `chaining_disabled`).
Failing the request ended every reply after its first token on the 3-machine
rig, where the middle machine had not yet met the last (§ "A stream of checks
travels a chain").

**Measured** (rig, 2026-10-02, `split_rig.sh remote REMOTE_NODES=3 DELAY_B=150`, A/B by
`SWARMLLM_CHAIN_VERIFY=0`, one binary): the n-gram request 2.03 → **2.66 tok/s**
(+31%); the mechanism counted — C chained 214 forwards with it on and 121 off, the
difference exactly that request's 18 hit + 75 miss rounds. The standard loop's
request is unchanged (2.57 vs 2.55): its decode steps were already chained.

**Tests**: `a_check_travels_a_chain_of_peers_that_can_carry_it` (chain + reply-to
+ the tail's fields on the head forward; controls: `may_chain = false`, and a tail
without the bit). Rig: `split_rig.sh remote` with `REMOTE_NODES=3`, `DELAY_B`, A/B
by `SWARMLLM_CHAIN_VERIFY=0`.

**In short** (the rule statement as it stood in `.claude/rules/arch-network.md`). `forward_verify_through_segments` sends a run of remote segments ONE forward
with the rest of the run as its `chain` — every hop advertising
`features::CHAINED_VERIFY` (gated at the coordinator: an older hop hands the tail
only activations, and it answers a plain decode step). A hop copies the check's
fields — guesses, walk flag, seed, rewind, history — onto the onward forward,
each gated on the next hop's own bit; a worker ignores them unless its segment is
LAST (`want_spec_output`). The waiter pins the tail and admits every hop's
refusal; a chained check resends on nothing (`ResendOnRefusal::Never`).
`PipelineExecutor::verify_may_chain` decides; `SWARMLLM_CHAIN_VERIFY=0` is the
control arm.

From the rules file (moved 2026-11-29):

`PipelineExecutor::verify_may_chain` decides whether a run of remote segments gets ONE forward (every hop advertising `features::CHAINED_VERIFY`); a chained check resends on nothing (`ResendOnRefusal::Never`). **A chained run that fails is re-run UNCHAINED there** and sets the REQUIRED `chain_failed` — every caller passes `&mut self.chaining_disabled` (#318). A middle hop refuses what it cannot hand on BEFORE its worker (`layer_forward::onward_refusal`) and dials an unmet next hop (`NetworkCommand::DialPeer` via `dial_checked`, addresses through `filter_dialable`). **The sender names that target, so the dial is rationed** (`dial_next_hop`): `state.next_hop_dial_budget` (4/min per sender, 16 in all), none on a metered hold, a target the DHT did not know not looked up for 60 s (`NextHopMisses`). `SWARMLLM_CHAIN_VERIFY=0` is the control arm.

## Only its own re-dial spends one of a lost peer's five (2026-12-29, FUTURE_WORK #815)

A peer whose connection was lost is dialled again after 2-5 s and then 5, 15, 45, 120 and 300 s after each failure, eight minutes that
outlast a restart. Every dial that fails names its peer, though, and a lost one is dialled by others too: its cached address at each
discovery tick, a lookup, a circuit through a relay. Each of those failures spent an attempt while the peer's own re-dial still waited.
Two months of one node's log (`node.log`, 2026-10-31 to 12-29): 1,451 of 4,513 attempts went that way, and all five were gone 622 times,
a median of 75 s after the first (by design 185), 206 times in under a minute, once in 0.2 s. After that the peer came back only by a
discovery tick or by dialling us.

**What a change must keep:** a failure while a re-dial of that peer is queued counts nothing (`redial_waits`); the forwards that waited for the
peer are still failed at the FIRST failure (`fail_forwards_awaiting_departed_peer` comes before the check); five attempts stay the cap,
so nothing dials more often than the schedule says. Test: `only_its_own_re_dial_spends_one_of_a_lost_computers_five`, played through the
event a failed dial raises.

## A connection the swarm denied is forgotten (2026-10-02)

**Found** by the delegated split (FUTURE_WORK #143): its reply streams back one
request-response send per token, and the n-gram loop emits several tokens per
round, so sends leave in bursts. The first delegated request failed on every rig
run with resend asks for the SAME token ids (19-20, 31-32, …): deterministic.
Per-token DIAG showed the serving node queued them and the requester's network
layer never saw them; `-vv` plus a log in `try_send_request` showed the serving
node's request-response listing five connections to the requester where the swarm
had three (`connection limits configured max_per_peer=3`). Requests 43 and 44 —
the fourth and fifth of a five-token burst — went to ConnectionIds 34 and 35,
which had no substream, no response and no failure.

**Mechanism.** `handle_established_inbound_connection` /
`..._outbound_connection` build a handler and `preload_new_handler` pushes the
connection onto `connected`. libp2p-swarm 0.47's own docs: "when any composed
behaviour returns an error the connection will be closed and a
[`FromSwarm::ListenFailure`] / [`FromSwarm::DialFailure`] event will be emitted"
— carrying the `ConnectionId`. `connection_limits` is composed after
request-response, so a connection over the cap is handed to request-response and
then denied; upstream request-response clears only `pending_outbound_requests` on
a dial failure and ignores a listen failure, so the entry stays. A ghost has no
handler and nothing pending, and `connection_rank` ranks fewest-unanswered FIRST:
the moment each real connection has one request in flight, the next send goes to
a ghost. A capped peer is redialled every ~5 s (seen on the rig), so ghosts
accrue for as long as a node runs.

**Fix.** `forget_denied_connection(peer, connection_id)` on `ListenFailure` and
`DialFailure`: remove the entry (the peer's too when it was the last) and emit
`OutboundFailure::ConnectionClosed` for each request it was handed, which the
network manager reports or resends. Test:
`a_connection_the_swarm_denied_is_forgotten_and_its_request_fails` — a two-request
burst reaches the connection about to be denied (fixture), the denial forgets it,
its request is reported failed, the next send goes to the real connection; it
fails with the `ListenFailure` arm removed. Rig after: 0 resend asks where every
earlier run had 3-4.

**What it explains, retrospectively** (not re-measured): the 2026-08-05 warning
patched into `on_connection_closed` ("swarm reports no connections left but this
behaviour still held some", right after PEX dialled four peers); gotcha #353's
"newest connection dead in one direction" that swallowed a first send; and the
"libp2p rr can silently drop sends under load" this file's ACK-timeout section
was built to survive. Those defences stay — they bound any OTHER silent loss.

## A substream sends with its protocol proposal (V1Lazy); a ping sample is a cost, a distance is converted (2026-09-27)

**What it replaced.** libp2p negotiates every substream with multistream-select;
under `Version::V1` the dialer waits for the listener's confirmation — "always at
least one dedicated round-trip message exchange before application data"
(multistream-select 0.13.0 docs) — and request-response opens a substream per
message. So every token of a split request paid one extra round trip on each
leg. `Version::V1Lazy` sends the first message with the proposal when one
protocol is offered; it is wire-identical for the listener, so an older peer needs
nothing. Substrate runs it for every substream and measured request answer time
halved (paritytech/substrate#7606). libp2p-swarm 0.47 has no per-substream
setting, so it is the swarm-wide `with_substream_upgrade_protocol_override`;
protocols offering several versions (gossipsub) still negotiate in full.

**Measured, real link** — A/B/A in one binary (`SWARMLLM_SUBSTREAM_V1=1` = V1),
qwen2.5-coder-7b split this node (RTX 3070, TH) L0-14 → bf7b (RTX 4050, BE,
v0.3.210) L14-28, request-response path, n-gram loop off, 64 tokens × 3 per arm:
V1Lazy **1.67 tok/s** (598 ms/token) → V1 **1.23** (811) → V1Lazy **1.76** (568).
Mechanism: the PEX ping to the same peer read 248 ms lazy against 497 under V1
(ICMP 206). Only OUR dialer changed; the peer's result messages still paid V1,
so a peer on this build should take a further round trip off.

**The trap it opened (gotcha #742).** The same halving reaches every
request-response SAMPLE, `PeerInfo::latency_ms` included — the figure #356's
addendum recorded as ~2×RTT and kept. Cost readers (routing's per-hop price,
`DELEGATE_MAX_LATENCY_MS`, ACK deadlines) should move with it: every exchange they
price is that much cheaper. Two readers mean DISTANCE and must not: the LAN
heuristic (`rtt_ms < 5 → is_lan_peer`, sticky, and private mode admits LAN peers
by default) and the Vivaldi coordinate. Under V1Lazy the same 4 ms ping is one
4 ms round trip — across town — not two 2 ms ones.

**What a change must keep:**
- `network::manager::physical_rtt_ms` is the ONE conversion from an exchange
  sample to a round trip (÷ the round trips the negotiation costs); the LAN check
  (`exchange_says_lan`, `LAN_PHYSICAL_RTT_MS = 2.5`, the distance the old rule
  meant) and `observe_network_coord` go through it; prune's no-region fallback
  (`would_eliminate_region`) reads the coordinate window's least (`LatencyFilter::min`),
  not `latency_ms` (2026-12-16, FUTURE_WORK #246). Tests:
  `a_lan_boundary_means_the_same_distance_whatever_the_negotiation`,
  `a_regionless_node_reads_a_holders_nearness_from_its_least_round_trip`.
- Never compare a raw request-response sample to a distance constant.
- The negotiation mode is read ONCE (`substream_negotiation`, a `OnceLock`) so the
  swarm and the conversion cannot disagree within a process.

## Shared noise for a speculative walk (2026-09-27)

**What it adds.** A walk accepts a FIXED draft with probability p(draft), which at
temperature > 0 is well below how often a close drafter agrees with the target:
for a 3-bit copy of Qwen2.5-Coder-7B's far half, 92.5% coupled vs 71.3% fixed at
T=1.0 (`docs/plans/split_speculation.md` Phase 4). With the request's shared noise
(`inference::coupled_noise`: Philox4x64-10 keyed by seed, absolute position and
token id; Gumbel-max over each side's own filtered logits) each side still draws
an exact sample of its own distribution, and a close drafter draws the same token
(Daliri et al., arXiv 2408.07978).

**Measured** (`split_rig.sh repeat`, llama-3.2-3b, DSD with a 3-bit far-half
shadow as its drafter, γ=4, `RIG_TEMPERATURE=0.7`, n-gram lookup off, 3 requests
per arm, one binary, `SWARMLLM_SPEC_COUPLING=0` for the fixed arm): guesses
accepted **80.6% vs 70.0%**, tokens per round trip **4.11 vs 3.71**. With DSD's
n-gram cascade tried first, the coupled arm fell to 3.47 — an n-gram guess is a
fixed token — so DSD skips it whenever shared noise is on.

**What a change must keep:**
- Positions are ABSOLUTE: row i of a verify at `index_pos` samples position
  `index_pos + 1 + i` (worker `walk_verified_positions`, coordinator
  `VerifyReply::accept`), and DSD's `DraftPick::first` is `current_pos + 1`.
- The seed goes only to a peer advertising `COUPLED_SAMPLING`; the pool keeps it
  only beside a walk with the caller's sampling. A tail without it walks with its
  own draw — still exact, just in agreement less often.
- `0x0B` is written by `layer_forward::append_coupling_trailer` for the plaintext
  frame, the encrypted frame and the AAD alike; absent, a frame is byte-identical.
- Exactness is pinned by `a_coupled_sample_follows_the_ordinary_samplers_distribution`
  (with its control) and pruning by `pruning_never_changes_the_coupled_pick`.

## A stream of verifies runs in its order, and each answer names its number (2026-09-30)

**What it is for.** Split speculation's rounds are strictly serial — draft, run
the near half, send, wait a round trip for the far half's verdict, draft again —
so the drafting and the near half sit inside every round trip. A stream keeps
several verify chunks of ONE request in flight to the segment that samples, each
built on the guess that the chunks before it will be kept (`docs/plans/split_speculation.md`
§ 4b). PipeInfer (arXiv 2407.11798, SC'24) runs the same scheme across MPI
nodes; its two requirements carry over: runs are executed in the order sent
(MPI's non-overtaking rule for one sender, receiver and tag), and micro-batches
of 1-4 tokens beat large ones once several are in flight.

**What assumed one forward per request, and what each became:**
- **The serving node ran forwards as they arrived.** An encrypted forward is
  opened in its own task and the dispatcher spawns a handler per forward, so two
  a few milliseconds apart race to the worker — which writes each at its cache's
  CURRENT length while RoPE rotates by `index_pos`: swapped chunks are silently
  read into each other's positions. Now `LayerForward::stream_seq` (the `0x0C`
  trailer, sealed in the AAD) numbers a stream's forwards, and
  `daemon::state::forward_streams` makes forward N wait until N-1 has ended on
  this node (`STREAM_TURN_WAIT`, 60 s, then refused). The number's high 12 bits
  name the ATTEMPT (`types::inference::stream_seq`): a router retry reuses the
  request id, and numbered from 0 per request the retry's chunk N and the dead
  attempt's chunk N would share a number — one's answer, or one's late refusal,
  would land on the other's wait (gotcha #749). The first build restarted the
  numbering on a prompt pass instead; that closed the serving side and left the
  coordinator's waits exposed. The worker checks the result: a streamed forward
  whose `index_pos` is not the cache's length after truncation is refused.
- **A restart skips what it supersedes.** A streamed forward carrying
  `truncate_kv_to` restarts its stream — the coordinator sends one only after a
  refused guess — so every earlier turn not yet run on the serving node is
  answered unrun (`TurnRefused::Skipped`), still in turn order so no two ever run
  at the worker at once. PipeInfer's early cancellation, signalled by the restart.
  On the shared-card rig it took the stream from 17.8 to 25-27 tok/s. A stale
  chunk the node has already STARTED is not stopped: running the restart beside
  it would route one's reply to the other (gotcha #180).
- **The worker's reply routing is keyed by request id** (gotcha #180). The gate
  keeps one forward of a stream at the worker at a time, so that map needs no
  change.
- **The cancel registry held one forward per request**, so a second
  overwrote the first and the first, finishing, withdrew the second — which no
  `CancelInference` could then reach. It holds every forward of a request now
  (`inbound_forward_aborts`, `two_forwards_of_one_request_are_each_cancellable`).
- **The coordinator's waiters were keyed by request id.** `pending_layer_results`
  is keyed by `WaiterKey` (request + stream number) now, and a streamed answer
  echoes its number (`ResultStep::stream_seq`, the `0x08` result trailer, after
  `0x07` so an older decoder reads the step and stops). Position and range alone
  cannot name a chunk: a stream restarted after a refused guess sends its next
  chunk at the position a discarded chunk also started at.
- **A failure this node manufactures names no step** (a send that failed, a
  receipt that never came). It is about the LINK to one node, so with no
  unstreamed wait on the request it ends the stream's OLDEST wait pinned to that
  node — the one its coordinator reads — rather than leaving every chunk to sit
  out its deadline. Gotcha #229 is why it is pinned: a failure about node X must
  never end a wait on Y.
- **The per-peer cap counted each chunk as its own work, and a chunk it refused
  left a hole** (found by the v0.3.215 release gate, 2026-10-01, step 12e
  `failover` with speculation on: A on the card, B on the processor). B served
  the healthy request's stream until five of its chunks were in flight at once —
  one running, live ones, and ones a restart had superseded still waiting to be
  skipped — and refused the fifth at `max_forwards_per_peer`'s floor of 4. That
  refusal never reached `handle_layer_forward`, so the chunk never took its turn;
  the coordinator, meanwhile, had restarted past it. The restart and the three
  chunks after it waited `STREAM_TURN_WAIT` for that turn (B: "streamed check 21
  waited 60s for the check before it, which never came", ×4), the coordinator's
  52 s segment deadline fired first, and the request re-planned away from a
  healthy B — 200, about a minute late, with the takeover the step exists to
  watch never happening ("the reply finished before B started computing").
  Reproduced on purpose the same morning on the plain two-node shape (A card
  0-3, B processor 4-7, window 6 > the cap): .215 refused 19 chunks, 10 waited
  the 60 s, all 3 requests timed out — and with no other holder to re-plan onto,
  each ended with its first ~10 tokens, salvaged and marked `error`. The fixed
  build on the same rig: 0 refusals, 0 waits, 0 retries, 120 tokens each (window
  6 and 3). A restart skips only turns that ARRIVE, so nothing could close the hole.
  Two changes, each sufficient for this instance and both needed in general:
  **a stream is one piece of its sender's work** — `dispatch::StreamWorkSlot`
  gives a stream's chunks one shared per-peer slot while any is in flight, up to
  `MAX_STREAM_CHUNKS_HERE` (twice the coordinator's largest window), the way
  HTTP/2's `SETTINGS_MAX_CONCURRENT_STREAMS` counts streams and leaves a stream's
  frames to its own window (RFC 9113 §5.1.2, §6.9) — and one node-wide permit,
  since queued chunks compute nothing (two busy streams would otherwise fill a
  `Minimal` node's 8). This is per-STREAM admission without the end-of-request
  signal #123 says per-REQUEST admission lacks: the hold lives exactly while a
  chunk is in flight, so its own count is the signal; and **a refused chunk is
  stepped over** — `refuse_forward` calls `ForwardStreams::refused_on_arrival`,
  and the stream skips that number when it comes due, as it does a chunk that
  took its turn and failed in the handler. TCP closes a receiver's hole by the
  sender's retransmission; nobody resends a refused check, so the refusing node
  closes it. The coordinator was answered either way: it ends the stream at that
  answer, or a restart it already sent cuts both caches back past the hole.
  Gated by a feature bit with no wire change (`features::STREAM_AS_ONE_WORK`):
  v0.3.213-v0.3.215 still count each chunk, so a coordinator streams only to a
  node advertising it and gives an older one rounds.
- **The coordinator streamed only where the peer held the model's LAST layers**
  (FUTURE_WORK #152, closed 2026-10-09). On 2026-10-01 that was 4 of 78
  node-model holdings: 58 held both ends of their model, and a node holding both
  ends runs the boomerang by default ("Start and finish on this computer") —
  this node, a peer in the middle, this node — so those requests got rounds.
  Now `dsd_stream::stream_shape` takes any plan with exactly ONE peer segment.
  Where this node holds the last layers, the peer is sent hidden states with no
  walk (no guess, history or sampler — what every other step of such a reply
  sends it) and answers hidden states, and the walk is this node's own. The
  serving side needed nothing: `forward_streams` is keyed by request, layer
  range and attempt and never asked which segment a stream is. This node's
  segments after the peer's run as each answer is TAKEN, in order — run as
  answers ARRIVE, two would meet at one worker (gotcha #180), and a chunk a
  restart drops would have to be undone here; taken in order, a dropped chunk is
  never run here and the next chunk's cut (`Sent::truncate`) is all this side
  needs. Rig (`~/swarmllm-152/`, A = both ends on the card, B = the middle on the
  processor): +12% prose / +32% code at a 270 ms round trip, level at 24 ms; every
  streamed reply logged `shape="boomerang"` (or `"peer-first"`), no error on either node,
  replies scored against llama.cpp like the rounds' (`split_speculation.md` § 4b). The
  turns a restart skips are answered unrun as before, but logged at debug: logged as a
  failure, B wrote 38 warnings in one arm for the stream working as designed.

**What a change must keep:**
- A plan streams with ONE RUN of peer segments (`dsd_stream::stream_shape`) —
  one peer, or since 2026-10-20 a chain of them (§ "A stream of checks travels a
  chain"); the run's tail is asked to walk only where it holds the last layers, and in any other
  shape it is sent no guess, history or sampler. This node's segments after the
  peer's run in `take_answer`'s order, never in the waits. Pinned by
  `every_plan_with_one_peer_segment_streams` and
  `a_peer_is_asked_to_walk_only_where_it_holds_the_last_layers` (both red with
  the old last-segment-only rule, 2026-10-09).
- Streamed forwards go only to a peer advertising `features::STREAMED_VERIFY`
  AND `features::STREAM_AS_ONE_WORK`. An older peer would fail the seal on
  `0x0C` and would also run the chunks concurrently; one with the first bit only
  refuses a busy stream's chunks and stalls on the hole.
- The turn is given back by DROPPING it (`forward_streams::Turn`), on every
  exit of `handle_layer_forward` — an early refusal or an abort included —
  or every later chunk waits out `STREAM_TURN_WAIT`. **And a forward refused
  BEFORE the handler** (the dispatcher's admission caps) gives up its number
  through `refuse_forward`; a new refusal point ahead of the handler must go
  through it too. Pinned by
  `a_restart_does_not_wait_for_a_turn_refused_on_arrival` (the gate's shape) and
  `a_streams_chunks_share_one_per_peer_slot`.
- Pinned by `forwards_run_in_their_streams_order_whatever_order_they_arrive_in`,
  `a_streamed_answer_reaches_the_wait_its_number_names` (red with either the
  number's routing or the link-failure rule toggled off, 2026-09-30) and the
  codec tests `a_stream_number_*` / `a_streamed_answer_names_its_number_after_the_step`.

**From the rules file (moved 2026-10-02):**

A streamed check keeps several verify forwards of ONE request in flight
(`LayerForward::stream_seq`, `0x0C`, gated on `features::STREAMED_VERIFY`).
**`daemon::state::forward_streams` runs them in number order** — forward N waits
until N-1 has ended here, since the worker writes at its cache's length and
nothing else orders them; the turn is given back by DROPPING it, on every exit.
The number's high bits name the ATTEMPT (`types::inference::stream_seq`, #749),
and a forward carrying `truncate_kv_to` restarts the stream: earlier turns not
yet run are skipped, in order — never run beside another (#180).
**`pending_layer_results` is keyed by `WaiterKey`** (request + number) and an
answer echoes its number (`ResultStep::stream_seq`, `0x08`): position alone
cannot name a chunk once a restarted stream reuses one. A failure this node
manufactures (no step) ends the stream's OLDEST wait on that node only (#229).
The cancel registry holds every forward of a request.
**A stream is ONE piece of its sender's work, and a chunk refused on arrival is
stepped over** (2026-10-01): its chunks share one per-peer slot and one node-wide
permit (`dispatch::StreamWorkSlot`, up to `MAX_STREAM_CHUNKS_HERE`), and every admission
refusal goes through `refuse_forward`, which gives up the chunk's number
(`ForwardStreams::refused_on_arrival`). Counted one each, a stream with superseded
chunks queued was refused at the per-peer cap of 4, and every chunk after the
hole waited 60 s — a restart skips only turns that ARRIVE. A coordinator streams
only to a peer advertising `features::STREAM_AS_ONE_WORK`.

**A refusal walked at the tail skips what stood on it, before the restart
arrives** (2026-10-26). The tail knows a check refused a guess the moment its
own walk ends (`layer_forward::walk_refusal`: a walk of `g` guesses
answers `g + 1` tokens only when it kept all of them), and the coordinator
restarts after every refused check (`dsd_stream::take_answer` cuts the
frontier back; a chunk without a look-ahead had nothing sent after it). So
`Turn::refused_a_guess` marks the stream, and every later turn that does not
cut the cache back is answered `StoodOnARefusal` as it comes due — the same
refusal `Skipped` sends, so no coordinator needs anything new; the restart
clears the mark when it runs and is never skipped by it. Measured from the
70B reply 344f21c8 (2026-10-26, far end AU, layers 21-80 on a card + processor):
a check took ~1.14 s there, the restart reached it ~1.0 s after the refusal
(0.57 s of it the head preparing the restart), and 10 of the 29 decode forwards
it computed were stale — each a full check of the far end's time spent on
nothing, ahead of the restart in its queue. The saving per miss is the far
end's check less the restart's latency, plus that time freed for other work;
it grows as the far end slows relative to the round trip. Not covered: a check
already running is not stopped (#149 (b)). A/B
`SWARMLLM_STREAM_TAIL_SKIP=0`; test `a_refusal_walked_here_skips_the_turns_built_on_it`.

**A wrong look-ahead is a refusal too, once the tail is told it** (2026-10-30,
#382). A chunk's rows are its bootstrap and its drafts; the last guess, the
look-ahead, is not a row — the NEXT chunk starts from it. When the tail keeps
every draft and draws another token at the look-ahead's position, the
coordinator restarts there (`dsd_stream`: `whole = all && lookahead ==
Some(next)`), but the tail, never told the look-ahead, saw a whole walk and ran
the chunks built on it: on the 70B (far end AU, 2026-10-30 log) each wrong
look-ahead cost 0.65-1.26 s behind one or two stale chunks, one case 2.68 s
against the 1.42 s a refused draft costs — about a quarter of its restarts.
Now the coordinator names it (`LayerForward::stream_lookahead`, trailer `0x12`
after `0x11`, bound into the AAD) to a LONE far segment that walks and
advertises `features::STREAM_LOOKAHEAD` (bit 34; `dsd_stream::lookahead_to_send`
— an older tail would rebuild the AAD without the trailer and fail to open the
forward; a chained run's tail is a hop away and nothing hands it on), and
`walk_refusal` reads a whole walk whose last token is not the named
look-ahead as a refusal — the coordinator's own rule, mirrored. It shows the
far end nothing of a new kind: a tail that walks is sent the chunk's other
guesses as ids (the drafter's; the stream copies no text) and draws the reply
itself. A hostile coordinator naming a wrong one only skips its own stream's
turns. A/B `SWARMLLM_STREAM_LOOKAHEAD=0` (the coordinator names none); tests
`a_whole_walk_that_drew_other_than_the_lookahead_refused_it`,
`the_lookahead_goes_only_to_a_lone_far_end_that_walks_and_reads_it`, the
`0x12` wire and AAD tests in `protocol::{layer_forward,encrypted}`. **The mechanism
fired** (rig `~/swarmllm-gate/deep/fr/lookahead382.sh`, 2026-10-30: `split_rig.sh split` in a
namespace at an emulated 300 ms, Qwen2.5-Coder-7B with A holding part 0 and the 0.5B drafter, B the
rest on the processor, two 160-token replies an arm, arms off/on/on/off): the replies were identical
in every arm (84 chunks, 66 restarts, 17 kept whole each), and B answered 261 turns `refused a guess
it was built on` with the look-ahead named against 235 without, exact in each pair of arms — 26
stale checks never computed. Speed on the 70B is measured once AU runs a release that advertises
the bit.

**A likely refusal's restart is at the far end before the refusal** (2026-10-31, #381). The tail
skip and the look-ahead stop a far end computing stale chunks; neither can START the right one,
because every row of a restart must first pass this node's layers. On the 70B (this node [0,16),
AU [16,80), 3B drafter on the processor) a refusal left AU idle ~0.73 s — its trip back, the
restart's drafting and this node's layers, the trip out — and a 96-token prose reply had 19-24 of
them (FUTURE_WORK #381's measurement). So with a chunk M the coordinator may send ONE spare S: the
restart M needs if its walk keeps `j` guesses and draws `c′` at the next, `c′` the drafter's
runner-up there. Measured before any code (the 3B teacher-forced through six of the 70B's greedy
replies): where the drafter's first choice is wrong its second is right 60% of the time.

- **Which refusal** (`dsd_stream::spare_at`): the position with the highest `p₂(j)·Π_{i<j} p₁(i)` —
  the drafter's probability that the walk reaches `j`, refuses there and draws its runner-up — if
  at least `SWARMLLM_STREAM_SPARE_MIN` (0.08); the look-ahead's position counts only where it is
  named (#382), and a runner-up equal to its guess is no outcome. Runner-ups come from the
  drafter's own rows (`IpcDraft::runner_ups`, `split::draft::runner_up_of` — the largest logit
  but the guess, ties to the first index as every argmax here; the card shortcut stands aside
  when asked). The spare's guesses are drafted after `c′` (`draft_spare`: the drafter rewound to
  `k`, `c′` pushed, `SWARMLLM_STREAM_SPARE_GUESSES` drafted, then rewound and the main line put
  back).
- **The spare is built AFTER its chunk is sent, while the far end checks it** (`send_spare`): the
  chunk goes exactly as with spares off — drafted, a chain through this node's layers, sent — and
  only then is the spare drafted and its rows run as a branch under the row before `k`, a tree
  that CONTINUES the chunk's cached rows (`near_tree` + `LayerForward::draft_tree_from`, the
  flow's shape). The first version drafted the spare and ran both in ONE tree forward before the
  chunk went: every chunk, restarts included, waited for the spare, answers sat 10-12 s a reply
  before the coordinator took them (3 ms with spares off), and the stream ran 18% slower on the
  rig. This node's caches then hold the spare's rows past the main line, so the next forward cuts
  there (`StreamRun::near_cut`);
  after a TAKEN spare they hold the main line past `k`, so the next pass reads the reply again
  from `k` (`near_valid_to`, from the frontier's history). A family that cannot read a tree sends
  no spare; a spare's forward refused turns spares off for the reply (the chunk has already
  gone). A re-read forward's answer is cut by POSITION in its own encoding (`tensor_util::take_positions`, the inverse of
  `join_positions`; a Q8_0 row ending inside a block is decoded and sent as f32) — the first
  version split the bytes into equal parts, which a shape header and Q8_0 blocks never are, and
  the rig's every check failed on it, spares off included (gotcha #133's class).
- **A spare goes only where the far end has room for it** (`room_for_a_spare`): main chunks and
  spares out at once, the pair about to go included, stay within `MAX_STREAM_WINDOW` — the far end
  holds twice that per stream, the other half for chunks a restart leaves queued. Uncounted, a
  stream at window 8 would have its spares refused on arrival and fail whenever its check took
  one (security review, LOW-1). A forward whose branch is refused still restarts its stream when
  it cuts the cache (`layer_forward::kind_given_up`, LOW-2).
- **The far end runs a spare only on the refusal it names** (`forward_streams::Order::admit`,
  `TurnKind::Spare`): the check `of` refused with `kept` guesses kept and `token` drawn — read by
  `walk_refusal`, the coordinator's own rule mirrored (a walk that kept every guess and drew past a
  named look-ahead is a refusal at the look-ahead) — and only the first spare for that refusal.
  Otherwise it is answered `SpareNotNeeded` unrun. A spare supersedes nothing; it is the restart.
- **Once a spare ran, the stale line is skipped whatever the tail-skip switch** (`Order::stood_on`).
  With `SWARMLLM_STREAM_TAIL_SKIP=0` a chunk built on the refused guess used to run harmlessly —
  its answer thrown away, the restart cutting the cache back. Behind a spare that already cut the
  cache to `k` it would run on the spare's rows instead and leave them in the cache: the switch
  is a speed A/B, so its off arm must not break the stream.
- **A chunk after a taken spare names it** (`StreamBranch::AfterSpare`, a cut to the spare's end)
  and runs only if that spare ran (`SpareMissing`) and no later refusal stood on it. A
  coordinator that believes the spare ran never has a chunk computed on a cache that did not
  take it.
- **Pacing and rounds count the main line**: a spare shares its chunk's `Sent::order`
  (`note_arrival`'s far-end pace would otherwise read a spare's gap as the far end's speed), and
  the rounds a reply waited are `turn − (spares sent − spares taken)`.

Gated at the SENDER on `features::STREAM_SPARES` (bit 35), the same lone far segment that walks as
the look-ahead, greedy replies only (a sampled draw's runner-up under the shared noise is
FUTURE_WORK #381's residual). The trailer `0x13` is bound into the AAD. It shows the far end
nothing of a new kind — a restart's guesses already reach it as ids — and a hostile coordinator
gains nothing: a spare costs the far end at most the restart chunk it could send anyway, inside
the same stream's slot. **OFF by default; opt-in `SWARMLLM_STREAM_SPARES=1`** — the far end's
half is always on, so a coordinator can switch them on against any far end of this release.

**Measured** (rig `~/swarmllm-gate/deep/fr/spares381.sh`, 2026-10-30: `split_rig.sh split` in a
namespace at an emulated 300 ms, Qwen2.5-Coder-7B with A holding part 0 and the 0.5B drafter, B the
rest, both on the processor, two 160-token greedy replies an arm, arms off/on/on/off, floor 0.08):
the mechanism fired cleanly — ~150 spares sent a reply, 11-12 run, B skipped the rest unrun and
built nothing on a missing spare, no stream failed — but the stream ran SLOWER: 83-88 s a reply
against 70-75 off with the spare built before its chunk, 83-85 against 71-76 with it built after.
Each spare cost this node ~120 ms (three drafter calls and its rows) during which arrived answers
waited (18 s a reply against 3 ms off), and 7% of spares ran. The drafter's own score did not
predict which: spares scored 0.08-0.40 ran 3-11% of the time whatever the score (605 spares), ten
scored 0.40-0.50 ran eight times — hence the floor of 0.4. Replies: the off arms' and the on arms'
parted once, at a 0.006-logit near-tie (`score_against_reference.py`: on 160/160 rank-1, off 159
with " stood" rank 2). The rig leans against spares — both halves share one processor and the 0.5B
guesses the 7B poorly (17 of 84 chunks kept whole) — so the 70B (3B drafter, 74% kept, its second
choice right on 60% of misses) is measured once AU runs a release that reads them. What would cut
the cost: drafting a spare's guesses in the chunk's own drafter calls, as one tree (FUTURE_WORK
#381's residual).

**Which spares go: priced, not floored** (2026-10-31, `dsd_stream::spare_pays`). The floor was
tuned on a pair that guesses badly; for the 70B's 3B drafter the score IS the chance — six of the
70B's own greedy replies (748 tokens, `~/swarmllm-70b/ask70cal.sh` + `~/swarmllm-70b/spares/spare_cal.py`,
the chain stream replayed at 3 guesses + the named look-ahead): spares scored 0.10-0.20 ran 14%,
0.20-0.30 27%, 0.30-0.40 44%; one spare a chunk would run on 33% of the 28.7 restarts a reply (the
runner-up was the 70B's token on 55% of them). The floor of 0.4 sent 2.8 spares a reply. What a
spare costs is not a constant either: it is this node's time, which costs the reply something
only where it pushes back work that would otherwise run — the next chunk, and the taking of an
answer that lands meanwhile. A discrete-event replay of `run_with` over those chunks (`~/swarmllm-70b/spares/`
`spare_sim.py`: this node one server taking an arrived answer before building, the far end one
server running turns in order, the 70B's measured times: 54 ms a drafted guess, ~150 ms this
node's 16 layers, 200 ms each way, AU 396 + 97 ms a row) found the cost the floor could not see:
a spare built after a restart's chunk delays the next chunk, inside whose build the restart's own
answer then lands and waits — up to ~340 ms a time. Sending every spare (5 guesses a chunk, a
240 ms round trip) took 12% longer; had a spare cost nothing, the same spares would have saved 9%. So each spare is priced
(`spare_pays`): the chance it runs (its score × the chance no earlier chunk out is refused, which
would leave it stale) × the restart cycle it saves (round trip + a build, less its own lateness at
the far end) against the delay it causes — each earlier chunk's answer taken later (the
spare first, then the chunks the window lets go, back to back; an answer already in waits for the
spare), weighted by the chance that answer is the first refusal, plus, where everything is kept,
the far end's added wait for the next chunk. Answer times come from the far end's measured pace
per width (`FarPace`) and the round trip (`CheckCost::floor_ms`), the chunks out kept in
`StreamRun::line_out`; no spare until those and the drafter's cost are measured. Replay, against
no spares: as measured 1.10x (3 guesses) / 1.10x (5), a cheaper spare (210 ms) 1.12x, the far end
twice as slow 1.07-1.08x, a 240 ms round trip 1.08-1.09x — the best rule of those tried in every
case, never below 1.0, where the fixed floors ranged 0.90-1.09x. The replay's own baseline is
~30% faster than the live 70B (it models no prompt pass and no answer handling), so read its
ratios, not its rates. `SWARMLLM_STREAM_SPARE_MIN` set = the fixed floor (A/B); logged
`spares_declined`, `spare_ms`.

**On a rig whose far end is the bottleneck it is about even** (2026-10-31, `spares381.sh`:
Llama-3.1-8B + its 1B drafter, 4 cores a side, 200 ms; far ~1.15 s a check, this node ~330 ms a
build, 41 restarts a 160-token reply). Steady replies: none 87.4-88.2 s, priced 88.2-89.8, a fixed
0.2 floor 90.1-90.2. Priced sent ~68 spares a reply, 7-10 ran. The far end's idle gaps went 42 → 37
a reply, but each remaining gap grew ~40 ms (560 → 600): a refusal that lands while this node
builds a spare, or a chunk the spare pushed back, restarts that much later. So the price
under-charges this pair. The replies differed from the off arm's at a 0.08-logit tie; llama.cpp
ranks all of them as the model's own (off 157/160 rank-1, spares 158 and 159; gotcha #1000 for
the reference file). The rig's restart costs ~0.5 of a far check; the 70B's ~1.0.

**Not the drafter's calibration** (tried the same night, not kept). Each reply's outcomes held
the 1B's two chances to what happened (kept ÷ rated, decayed, every chosen spare scored sent or
not). The 1B's refusal chances came out at 0.79-0.87 of its word — it slightly OVER-states
refusals, so the price over-charges on that count. Its spare scores came out at 0.71-0.86 (the
spares actually sent ran ~0.57 as often as rated). Calibrated, the price sent 67-70 spares a
reply against 66-67, because most go where this node is expected to idle and price at any
chance. Same reply, calibrated 88.4-89.2 s against 87.4-88.1 s uncalibrated; none 87.7-88.7.

**Priced over the reply's arrival errors, not at a point** (2026-10-31, `spare_pays`'s
`lateness`). Logged against their predictions (`line_entry`), answers arrived a median 68-118 ms
late, from 160-290 ms early (p10) to 175-310 ms late (p90). Whole checks spread where the gaps
between them do not, as `FarPace` found on the 70B (~190 ms). At the point, a refusal due just
after a spare's build landed inside it, or inside the chunk the spare pushed back. Refused
answers waited 0.5-2.3 s a reply with spares on and 0 with them off. That waiting is the ~40 ms
each remaining gap grew. Now each spare's gain is averaged over the reply's last 16 errors, every
time in its terms shifted by each. Same rig, same steady reply: refused answers waited 0.4-1.2 s
against 1.3-5.2 s priced at the point, 56-60 spares sent against 66-74, the same 7-10 run. Reply
times: 88.8-89.5 s against 88.6-90.6 at the point; none 87.9-88.3. With spares on, the far end's
idle time fell (21.2-23.2 s a reply against 23.2-23.3) but its busy time rose 2-3 s (82-84
against 80-81). Those replies were not the off arm's text (the 0.08-logit tie). They needed one
more check (70 chunks against 69) and one more wide one, about a second of far work.

**With the same reply either way, spares paid** (same night, `PROMPT='Explain how a refrigerator
keeps food cold, in about 150 words, for someone with no science background.'`; every reply
identical across arms). Steady reply, one per arm: spares 80.0 s against 81.0 and 82.9 none; the
first ask 87.9 against 86.4 and 89.4. The far end idled 2.4 s less (16.8 against 19.1-19.2) and
worked no more (77.9 against 76.7-78.1). 6 of 56-62 spares ran, of 35 restarts. A small sample.
On this rig a restart costs ~0.5 of a far check; on the 70B ~1.0, where the replay put the
priced spares at 1.07-1.10x. A/B `SWARMLLM_STREAM_SPARE_LATENESS=0`; logged `answer_late_ms`.

**On the 70B itself, even — so the coordinator's half stays off** (2026-10-31, v0.3.264 at both
ends, `~/swarmllm-70b/ab70spares.sh`: this laptop + AU's RTX 3060, ~420 ms; arms off/on/on/off,
four asks an arm). Mean decode: off 2.61 and 2.37 tok/s, on 2.47 and 2.45. On the asks whose text
matched across arms the spares were level (ask 2: 3.99/3.77 off, 3.64/4.00 on, none of 18-22 spares
run) or slightly ahead (ask 1: 1.80 against 1.71, 9 run, round trips waited 43 against 49). An arm
sent 85-90 spares and ran 15-16, each ~300-345 ms of this node, and arrived answers waited 1.1-5.0 s
a reply (off 0-0.7 s): what a run spare saves, the ones that do not run spend. The replay's
1.07-1.10x is ~1.0x live. Two replies changed wording at a near-tie, one of them between the two
OFF arms, so a changed wording here is not the spares' doing.

Tests: `a_spare_restart_runs_for_the_refusal_it_names`,
`a_spare_restart_for_another_outcome_is_skipped`, `a_spare_supersedes_nothing_and_only_one_runs_per_refusal`,
`a_check_built_on_a_spare_that_did_not_run_is_refused`, `a_check_built_on_a_spare_that_refused_a_guess_is_skipped`,
`a_taken_spare_skips_the_stale_line_whatever_the_switch` (it and `a_spare_restart_for_another_outcome_is_skipped`
fail with their rule removed), `a_spare_bets_on_the_refusal_its_drafter_thinks_likeliest`, `a_spares_rows_branch_where_its_guess_stood`,
`a_greedy_guesses_runner_up_is_its_second_choice`, the `0x13` wire and AAD tests in
`protocol::{layer_forward,encrypted}`; the price: `a_spare_built_while_this_node_would_wait_pays_at_any_chance`,
`a_spare_that_holds_back_a_likely_refusal_pays_only_if_likely_to_run` (its 0.45 spare went under
the floor), `a_spare_that_leaves_the_far_end_waiting_is_charged_the_wait`,
`a_spare_is_priced_over_how_late_the_replys_answers_have_come` (fails with the shift removed),
`a_chunks_chance_of_a_refusal_is_its_guesses_kept_all_together`.

**A chunk is guessed whole, and every chunk is the stream's width** (2026-10-26,
`docs/plans/faster_than_local.md` § 8.6). The drafter's confidence floor (0.4)
was set for the ROUNDS, where an unsure guess ends a round and saves the far
end ~25% of its positions at no speed cost. In the stream it did something
else: a chunk the floor cut short has no look-ahead, so `Frontier::held_by`
holds the stream until its answer is back, and on a link whose round trip
(~440 ms TH↔AU) outlasts the far end's check (30-50 ms for 14 layers on a card)
each hold idles the far end for a round trip. Building past an unsure guess
costs only when the guess is wrong, and then only work an idle far end had for
free. Swept on the real link (7B, this PC's card 0-13 + coder-1.5B Q8_0 drafter,
AU's card the rest, trees and flow off): width 4-5 gained 1-3% over 3, a floor
of 0.67 cost 27%, no floor gained 16%. So `dsd_stream` drafts with
`engine_drafter::stream_confidence_floor` (none; the rounds keep
`draft_confidence_floor`, 0.4 — a REQUIRED `stop_below` on `draft()` makes each
caller name its floor). With no floor four of 16 replies stalled 10-59 s, each
ONE forward on this PC's card: the worker's first CUDA graph of a 2-row chunk
(the reply's last, cut to the room left), built at 84 h of host uptime (WSL2's
fresh card memory slows with uptime, gotcha #883); with the floor, cut chunks
came early and their graphs were built then. So every chunk goes at full width,
the last too (`dsd_stream::chunk_guesses`), its guesses past the reply's end
checked and dropped by `round_tokens_for_reply` — bounded by the context the
chain serves (`StreamRun::positions_served`: the drafter's, this node's, every
peer's `peer_served_context`; unknown keeps the narrow tail), since the RoPE
tables refuse rows past it. Verified, arms alternating on one binary: 7.66 vs
6.49 tok/s at 400 tokens, 6.67 vs 5.97 at 160, `held` 0 against 37/82, the
same replies; each worker built one card graph against 2-3 with narrow tails
(no arm stalled that run — the stall is intermittent; the full chunks remove
its trigger at no cost). The 70B (this node + AU, pinned) was level on two
prompts and 10% slower on the one with the most holds (0.91 vs 1.00/1.03 tok/s)
against an AU on v0.3.256 — without the tail skip, where its check (~1.14 s)
outlasts the round trip and a chunk on a wrong unsure guess is computed ahead
of the restart; re-measure once AU has the skip. A narrow shape can still first appear late on other
paths (FUTURE_WORK #357). A/B `SWARMLLM_STREAM_DRAFT_CONFIDENCE=0.4`,
`SWARMLLM_STREAM_FULL_CHUNKS=0`; tests
`the_stream_guesses_a_chunk_whole_and_the_rounds_keep_their_floor`,
`every_chunk_is_the_streams_width_while_the_context_allows`.

→ `docs/invariants/network.md` § "A stream of verifies runs in its order"

From the rules file (moved 2026-11-29):

Streamed verify forwards (`LayerForward::stream_seq`, `0x0C`, `features::STREAMED_VERIFY`) run in number order via `daemon::state::forward_streams`; an answer echoes its number (`0x08`). A stream is ONE piece of its sender's work (`dispatch::StreamWorkSlot`, `MAX_STREAM_CHUNKS_HERE`; refusals through `refuse_forward`; only to `features::STREAM_AS_ONE_WORK`). `dsd_stream::stream_shape` takes any plan whose peers' segments are ONE run (the boomerang too, #152): where this node holds the last layers the walk is ours and segments run as each answer is TAKEN, never as it arrives (#180). Several peers stream as a CHAIN (#318) only when every hop advertises `features::CHAINED_STREAM` (bit 27) and each machine appears once; a failed chain finishes in rounds, unchained (`EngineDrafter::follow`).

- **A likely refusal's restart goes BEFORE the refusal** (`LayerForward::stream_branch`, `0x13`, AAD-bound, `features::STREAM_SPARES` bit 35, greedy only, #381): a `Spare` runs only on the exact refusal it names, once. Which spares go is PRICED (`dsd_stream::spare_pays`; A/B `SWARMLLM_STREAM_SPARE_LATENESS=0`, `SWARMLLM_STREAM_SPARE_MIN`). The coordinator is OFF by default (opt-in `SWARMLLM_STREAM_SPARES=1`); the far end's support is always on.

## A stream of checks travels a chain, and a chain that fails finishes unchained (2026-10-20, #318)

**What it replaced.** The continuous stream streamed only where the plan had ONE
peer segment; a large model split over a RUN of peers (A → B → C) went back to
rounds, each waiting a whole trip around the ring. A run is now one stream:
`dsd_stream::stream_shape` takes a run of distinct machines that every hop can
carry (`plan_chain` over `CHAINED_VERIFY | CHAINED_STREAM`, plus
`STREAMED_VERIFY`, `STREAM_AS_ONE_WORK` and `peer_supports_pipeline_chain`), the
head is sent each chunk with the rest of the run as its chain, and the TAIL
answers. Each hop runs the chunks in their numbered order and hands the number
on (`features::CHAINED_STREAM`, bit 27: without it the next hop would run them
in arrival order and write rows into the wrong positions).

**What assumed one hop, and what each became:**
- **A hop's record of a forward it handed on was one per request**
  (`network::manager::hop_forwards`, #305): a stream has several out at once, so
  the record is keyed by (request, stream number), at most
  `MAX_STREAM_CHUNKS_HERE` per request, and a failure names the number it
  answers.
- **A restart waited for the superseded turns to come.** Superseded chunks the
  coordinator dropped may never reach a middle hop at all (the head skipped
  them), so `forward_streams` now lets a restart go the moment nothing runs
  (`Order { refused, running }`, one lock): a superseded turn arriving later is
  `Skipped`. Safe because a restart follows a check the TAIL answered — that
  check ran on every hop — and the worker refuses a streamed forward whose
  `index_pos` is not its cache's length after the cut.
- **A refused copy of the running turn was a gap** (security review 2026-10-20,
  finding 1): recording it stepped `next` past a turn still at the worker and
  refused the honest one after it. It is recorded as nothing.

**What the rig found first: a chained CHECK failed the whole reply when the
middle machine had not met the last.** `split_rig.sh repeat` with
`SHARDS_C`: C bootstraps to A only, and peer exchange took minutes to introduce
B and C. Every chained check B could not hand on came back "chained run could
not reach the next segment", `dsd` returned it, and every reply ended after its
first token (`finish_reason: error`) — the stream AND the rounds (chained checks
since 2026-10-02), at 206 ms and at 0 ms. The plain decode loop survived the
same failure (0.94 tok/s, 96 tokens): it has re-run a chained step unchained
since 2026-08-21. Three changes, each at the place every path crosses:
- **`forward_verify_through_segments` re-runs a failed chained run unchained**
  (all three check callers: `dsd`'s rounds and both `ngram_only_spec` arms), the
  run's segments cut back to `index_pos`, and sets its REQUIRED `chain_failed`
  (`PipelineExecutor::chaining_disabled`). Any failure counts: the tail answers
  for the whole run, so none of them names a hop; a second failure, unchained,
  is the check's own.
- **A chained stream that fails is finished in rounds**, unchained, from the last
  token it emitted (`dsd`: every segment cut back to it,
  `EngineDrafter::follow` keeping the drafter's cache as far as it agrees). The
  stream first awaits every chunk still out (`StreamRun::run`): an unchained
  forward is not held to the stream's order, so a chunk still on its way could
  otherwise run after the rounds' first check and write into rows it had cut.
  A wait ends on its own deadline, so the drain is bounded; one peer's stream
  that fails still ends the reply, as before.
- **A middle hop refuses a forward it cannot hand on BEFORE its worker runs it**
  (`layer_forward::onward_refusal`, asked again after the worker since the
  connection can drop meanwhile) — run, its rows are written and lost, and a
  stream's queued chunks would each be run and lost the same way — **and dials
  the next hop** (`NetworkCommand::DialPeer`, through `dial_checked` by peer id
  with `DisconnectedAndNotDialing` — gotchas #404/#405 — the registry's
  addresses as hints, plus Kademlia's and identify's; with none, a
  `get_closest_peers` lookup whose answer is dialled, at most
  `MAX_NEXT_HOP_LOOKUPS` at once, one per peer), so the swarm's next chained run
  through it can go on.
- **A next-hop dial is RATIONED, because the sender names the target.** Any peer
  that forwards to us can name any node id as the next hop, so every forward was
  a free dial or DHT lookup on its behalf (security review of `9913adf7`, three
  Lows). Now: `state.next_hop_dial_budget` grants a sender
  `NEXT_HOP_DIALS_PER_PEER` (4) a minute and the node `NEXT_HOP_DIALS_PER_NODE`
  (16) in all (`AskBudget::try_spend_within`, the prompt-room ask's window);
  nothing is dialled on a metered hold (`metered_hold_now`); a DHT answer's
  private addresses are dropped before they are dialled
  (`peer_cache::addr_is_private` — a lookup answer is a stranger's claim, and a
  LAN address in it is a probe of our LAN); and a target the DHT did not know is
  not looked up again for `NEXT_HOP_MISS_MEMORY` (60 s, at most
  `MAX_NEXT_HOP_MISSES` remembered — `NextHopMisses`). A rationed dial only
  delays a chained run: the check still finishes in rounds. Tests:
  `a_sender_buys_only_a_few_next_hop_dials`, `a_metered_connection_dials_no_next_hop`,
  `a_next_hop_nobody_knows_is_not_looked_up_again_for_a_while`.

**Measured** (`split_rig.sh repeat`, Qwen2.5-Coder-7B Q4_K_M, A parts 0-1 + the
0.5B drafter / B 2-4 / C 5-7, all on this machine's processor, `RIG_NETNS=1
RIG_RTT_MS=206`, 96 greedy tokens, warm requests 2 and 3, one binary,
2026-10-20; first build of the day before these fixes: every reply 1 token, in
every arm):

| arm | s per reply | tok/s |
|---|---|---|
| stream through the chain (`C_MEETS_B=1`) | 78.2 / 77.5 | **1.24** |
| chained rounds (`SWARMLLM_SPEC_STREAM=0`) | 89.6 / 89.6 | 1.07 |
| star rounds (`SWARMLLM_CHAIN_VERIFY=0`) | 97.7 / 91.9 | 1.04 |
| no guessing, chained decode | 93.0 / 92.9 | 1.03 |
| stream, C never met B → finished in rounds, unchained | 97.5 / 95.2 | 1.01 |

The mechanism fired: `peers=2 chunks=45 kept_whole=24 restarts=20` per reply, C
ran 180 numbered checks; replies identical in every arm. The stream's +16% over
chained rounds is small because the three "machines" share ONE 8-core
processor: a stream overlaps the hops' compute, and here there is one compute
to overlap. In the unmet arm B refused "cannot carry it" — it held no
capability for C (a `NodeCapabilityUpdate` only updates a peer already in the
registry, `dispatch/mod.rs`), so it never dialled; `onward_refusal` now asks
the connection FIRST and `dial_next_hop` derives an unmet node's peer id from
its key (`network::transport::node_id_to_peer_id`).

Re-run with that build (4 requests, 95.7 / 93.7 / 97.7 s): B refused
"unreachable" before working and started a lookup each time ("Looking up a
chained run's next hop"), every reply was whole, and every stream finished in
rounds — **the lookup never found C**. Not a defect of the lookup: on the
loopback rig C's connection to A is INBOUND (`is_dialer=false`) and C advertises
only `127.0.0.1`, which identify keeps out of Kademlia on purpose
(`addr_is_remotely_reachable`, gotcha #165 — a loopback entry would be served
to remote peers), so the DHT holds no address for C. A node with a public
address is found; a node reachable only through a relay is not, and its run
stays unchained. **So the dial after a lookup is unverified on a real link** —
FUTURE_WORK #318.

**What a change must keep:** every check caller passes `chain_failed` (a dummy
would re-chain every check of the request and pay the failure each time); the
drain stays before the rounds take over; a new refusal of a chained forward goes
through `onward_refusal`. Pinned by `a_chained_check_that_fails_is_re_run_unchained`,
`a_chained_forward_that_cannot_go_on_is_refused_before_the_work`,
`rounds_taking_over_a_stream_follow_the_reply_not_its_chunks`,
`a_refused_copy_of_the_running_turn_does_not_refuse_the_next`,
`a_restart_does_not_wait_for_superseded_turns_that_never_come`,
`each_streamed_check_handed_on_keeps_its_own_record` and
`a_run_of_peers_streams_as_a_chain` — each red with its fix toggled off
(2026-10-20).

**Security review (2026-10-20, Mythos).** Finding 1 is fixed above. Not new and
not changed: a stream and a request's cache are keyed by request id with no
binding to the sender of its first chunk (a registry peer that learns a request
id could already truncate that request's cache with an unstreamed forward — the
restart jump adds no lever), and any `chain_members` hop may resolve a chained
wait with a success, as on the chained rounds since 2026-10-02 (outcome-equivalent
to the activations a hop already controls). The trailers bind in the AAD in
one order on every encoder.

**The next-hop dial** was reviewed in the session itself (the Mythos review hit
its weekly limit before reporting). One finding, fixed: both dials took their
addresses unfiltered, and a lookup's answer is any peer's word — they now go
through `peer_cache::filter_dialable` like every other dial
(`NetworkManager::dialable_from_here`; test
`a_next_hop_is_dialled_only_at_addresses_worth_dialling_from_here`, red without
it). Checked and left: the lookup cap cannot leak — libp2p-kad 0.48 ends a
`get_closest_peers` query with exactly one event, finished or timed out
(`query_finished` / `query_timeout`), and no earlier arm of the match takes it;
private mode scopes this node's OWN requests and gates no connection, so dialling
a next hop crosses no boundary; an address a malicious peer puts in a lookup's
answer is what every Kademlia walk already dials.

## A burst is paced by the link, not by a window it never fills (2026-10-20, #318)

**What it replaced.** Our QUIC connections ran quinn's default congestion
controller, Cubic — libp2p-quic 0.13.1 hard-codes quinn's defaults and exposes
no way to choose. Cubic grows its window only while a send fills it (RFC 9002:
an application-limited sender does not grow it), and quinn PACES every send at
1.25 × window / round trip with a 10-packet burst allowance. A split's traffic
is separate bursts — one hidden-state payload per hop per pass, a 5-token check
of a 70B at Q8_0 being 43 KB — that never fill the window. So the window settles
just above one burst, and each burst is then spread over ~0.4 of a round trip on
top of the round trip itself. A loss shrinks the window (× 0.7) and checks alone
never grow it back: on a lossy long link it ratchets down for the connection's
life. A prompt pass, cwnd-limited, does grow it — so the penalty lives where the
window is small: a fresh connection, a short or cached prompt, after losses, and
connections that only ever carry checks.

**Measured** (`examples/quic_pacing_probe` as it was then, over loopback; quinn 0.11.11 as our tree resolves
it, a new stream per message as request-response opens one, a private namespace
with netem; median of 20, 2026-10-20):

| 100 ms round trip | Cubic | Cubic + 1 MB first window | BBR |
|---|---|---|---|
| 43 KB, fresh connection (floor ~102) | 142 ms | 107 | 107 |
| 280 KB (a guess tree) | 201 | 137 | 112 |
| 43 KB, 1% loss | 160 | 107 | 108 |
| 280 KB, 1% loss | 335 | 165 | 165 |

| 100 ms, 20 Mbit/s | Cubic | BBR | floor |
|---|---|---|---|
| 43 KB | 154 | 119 | ~119 |
| 280 KB | 219 | 219 | ~214 |
| 43 KB, 1% loss | 149 | 119 | |
| 280 KB, 1% loss | **493** | **219** | |

The pause between bursts does not matter (50 ms and 600 ms gaps: 143 and 144
ms) — it is the window, not idleness. After a 4 MB prompt pass Cubic's 43 KB
burst took 105 ms: the window it grew was kept.

**The rule.** `network::transport::quic_congestion` chooses the controller every
QUIC connection runs — quinn's BBR (v1), which paces by the delivery rate it
measured, so a burst goes at the link's rate whatever the window. It reaches
quinn through the vendored libp2p-quic's ONE addition, `Config::congestion`
(`vendor/libp2p-quic/src/config.rs`, Cubic by default as upstream). Sender-side
only: a peer on either controller still talks to us, so no feature bit. Rejected:
a larger first window (Cubic + 1 MB above) — it helps until losses shrink it and
does nothing for a 280 KB tree under loss. Prior art: moq (Media over QUIC) made
quinn's BBRv1 its default for the same kind of traffic, reporting a 558 ms median
round trip for Cubic against ~90 for BBRv1 at equal goodput under bufferbloat
(moq-dev/moq#2468); quinn marks its BBR experimental. Its subtractions were
read: monotonic totals, `diff` taken only past a checked comparison, `Instant`
arithmetic that saturates.

**TCP has the same shape for another reason** — slow start after idle (Linux
`net.ipv4.tcp_slow_start_after_idle = 1`, the default): a connection idle past
its retransmission timeout restarts at the initial window. Measured with a
plain-socket probe at 100 ms, 1500-byte packets: a 43 KB send after a 600 ms
pause took 206 ms (two round trips), 105 with the setting off. It is a
system-wide setting a node cannot change, and ~90% of the live node's
connections are QUIC (2026-10-20 log), so nothing changes for TCP. (⚠ A FRESH
node's were not: peer exchange dialled the first address listed, and every
real-link rig node met the Melbourne peer over TCP until 2026-10-23 — § "One
dial per PEER".) **The rig
hides it**: its loopback's 64 KB packets make the initial window ~640 KB —
`split_rig.sh` measures TCP unless `RIG_TRANSPORT=quic`.

**In the product it changed nothing measurable on the rig** (`split_rig.sh repeat`,
`RIG_TRANSPORT=quic RIG_RATE=20mbit RIG_LOSS=1% RIG_RTT_MS=206`, the 7B over three machines with
the stream, one binary, `SWARMLLM_QUIC_CC=cubic` the control; 2026-10-20): a streamed request took
77.4-79.5 s for 96 tokens under BBR and 78.9 under Cubic, the replies identical, every connection
QUIC. The rig is bound by its one processor (~800 ms a token) and a 7B row is 3.8 KB, so its
bursts are a few KB, where the probe's penalty is a few ms. The case the change is for — a 70B on
cards, a 43 KB check or a 280 KB tree per hop against a ~100 ms pass — the rig cannot reproduce;
the probe is its measurement. (Two of the Cubic arm's four requests did not stream; nothing ties
that to the controller, and it is not claimed.)

**What is left of the burst on a long link is the link** (2026-10-21, the probe at a 405 ms round
trip, no rate cap, BBR, a burst every 500 ms, median of 20): 4 KB 412 ms, 38 KB 421, 114 KB 437,
240 KB 453 — ~0.17 ms a KB over the round trip. A 7B tree check on the real TH↔AU link paid
2.3-3.2 ms a row (3.8 KB), ~0.7 ms a KB, so pacing is at most a quarter of it. The rest is the
path's rate or the two cards reading the row (~7 GFLOP over 14 layers each side); the run logged
no per-forward times at INFO to tell them apart. Either way a controller will not recover it.

**What a change must keep:** QUIC connections run BBR unless
`SWARMLLM_QUIC_CC=cubic`; a re-vendor of libp2p-quic carries `Congestion` over
(the build fails without it — our transport calls it). Tests:
`a_connection_runs_the_congestion_controller_its_config_names` (vendored; dials a
real connection and asks quinn which controller it runs — red with the BBR
mapping removed), `quic_connections_run_bbr_unless_switched_back_to_cubic` (red
with the default flipped). A/B `SWARMLLM_QUIC_CC=cubic`.

## A transfer is paced at the rate measured on the line, a burst at the window's (2026-12-29, #642)

**What happened.** This node served a part to a computer 210 ms away in pieces of 611 KB, one every 1.13 s: 4.3 Mbit/s, and 28-31% of its packets
were lost, minute after minute, while the congestion window grew from 25 MB to 370. Whatever else that connection carries, a split's rounds
included, loses packets with it.

**Cause.** quinn's BBR (0.11.x) had two bugs its maintainers know, closed there in favour of a rewrite that is not released (quinn #3017, #2798):
- In the start phase the window grows on every acknowledged byte: the check compares a gain (2.885) with a number of bytes, so it always holds. A
  connection that sends less than its line carries never leaves that phase. quinn spaces packets by the window, so with one that large each piece
  left at the speed of this computer's own link, and the first router with a short queue dropped what did not fit.
- The bandwidth estimate only ever took samples ABOVE its maximum, each from a single packet, so one spike held for the connection's life.

And quinn spaces packets by 1.25 windows a round trip also where BBR has measured a rate: its window is two round trips' worth, so a transfer that
fills the line was sent at 2.5 times the line's rate, half of it to be dropped, with everything else waiting behind the rest.

**What is done** (vendored quinn-proto, sender only, no wire change):
- quinn PR #3102 (one delivery-rate sample per batch of acknowledgements, as Linux's `tcp_rate.c`; old maxima leave the filter) and PR #3101 (no
  200 ms at the smallest window on a connection's first acknowledgement), with the 0.11.x branch's overflow fixes.
- `congestion/bbr/line_loss.rs`: in the start phase the window may stand 4 times over what the measured rate asks for, until a round trip loses over
  2% and at least 6 packets (BBRv3's `BBRLossThresh`, `BBRStartupFullLossCnt`); for a minute after that it may not.
- `Controller::pacing_rate` / `PathData::pacing_window`: a transfer that has filled the line for 4 round trips is spaced at BBR's own rate, as
  quinn's rewrite (PR #2481) and n0's `noq` do; anything else at the window's pace.

**Measured** (`examples/quic_pacing_probe`: a router whose queue holds 256 KB; the same probe on the old copy and this one, one run each, the
variants before them agreeing):

| line | what is sent | before | now |
|---|---|---|---|
| 20 Mbit/s, 210 ms | a transfer; 43 KB beside it every 300 ms | 18.9 Mbit/s, 57% lost; the 43 KB in 1,264 ms | 22.7, 9%; 251 ms |
| 50 Mbit/s, 210 ms | the same | 32.4, 77%; 729 ms | 48.6, 9%; 230 ms |
| 100 Mbit/s, 100 ms | the same | 78.7, 63%; 365 ms | 95.8, 5%; 110 ms |
| 50 Mbit/s, 210 ms, 2% lost at random | the same | 37.3, 57%; 699 ms | 48.1, 6%; 264 ms |
| 50 Mbit/s, 210 ms | 611 KB every 1.13 s | 18% lost, median 514 ms | 0.4%, 317 ms |
| 50 Mbit/s, 210 ms | 12.9 MB on a new connection | 3,873 ms | 3,203 ms |
| 100 Mbit/s, 100 ms | 280 KB every 400 ms (a guess tree) | median 123, p95 162 ms | 123, 145 ms |
| 100 Mbit/s, 100 ms | 43 KB every 300 ms (a check) | 104 ms | 104 ms |

A local network (1 and 5 Gbit/s, 1 ms) keeps its speed. The product, two nodes and the same router, four parts of a 7B fetched at once for a minute
(`~/swarmllm-gate/n1229d/partloss.sh`): the router dropped 27% before and 14% now at 50 Mbit/s, 21% and 7% at 20, the same megabytes moved (the
upload limit binds). Why 14% are left there is not established; most likely the four transfers' answers leave together, at 2.5 times the line's rate and
not steadily enough to count as filling it.

**A real split reply over the real line** (Thailand to Australia, ~140 ms; Gemma 4 26B, layers 0-3 here, prompts of ~4,300 tokens in nine pieces;
v0.3.367, this, v0.3.367 again; `~/swarmllm-gate/n1229d/split_real_line.sh`): 37.9% of the packets lost before (eight asks) and 11.2% now (four), a
prompt piece's time on the line 602 → 453 ms (median), a check's unchanged (~140-150 ms), the window 12-76 MB → 3-4 MB. The first word came after
8.2-10.6 s and 7.8-11.2: here the far computer's own work sets it (~0.75 s a piece).

**A path that becomes longer** (found by the review before the release, the same day). The window is twice what the measured rate delivers in the SMALLEST round trip, and upstream takes the smallest of the
connection's life. While the rate never fell that was only slow. With a rate that follows the line it is a spiral: over twice the smallest round trip a full window delivers less than the rate, the rate reads lower, the
window follows. Ways to get there: a busy 4G cell, somebody else's upload in the router's queue, Wi-Fi, another route. `congestion/bbr/path_length.rs`: `min_rtt` is what the last ProbeRtt measured (BBRv3's
`bbr_probe_rtt_min_delay`), and a whole round trip of a full window over twice `min_rtt` that delivered under 95% of the measured rate starts a ProbeRtt at once, at most one a second, its window cut to what is really delivered: at three quarters of the old one a line that became
SLOWER kept a queue of our own packets, read as distance (200 ms of it). The "under 95%" is what tells a longer path from a queue of our own, which delivers the full rate: without it a message of several windows on a near line set off a
probe each time (600 KB on 16 Mbit/s, 20 ms: 389-392 ms against 328; 3 MB on 30 Mbit/s, 25 ms: 941 against 864).

| line, a transfer | v0.3.367 | rate follows, lifetime minimum | now |
|---|---|---|---|
| 16 Mbit/s, 20 ms → 120 ms (real sockets, `STEP="9 120"`) | 6.5 Mbit/s in one run, 7 rising to 15.5 within 12 s in another | 0.8, for good (both runs) | 13.0 in the first 3 s, then 15.0-15.7 |
| 16 Mbit/s, 20 ms → 55 ms | | 8.3, falling to 5.3 | 14.4 in the first 3 s, then 15.2-15.6 |
| 16 → 4 Mbit/s, 20 ms; 43 KB beside it | 369 ms | 206 ms | 206 ms |
| simulated, 2 MB/s, 20 → 120 ms | | 0.06 MB/s after 14 s | 2.0 from the second second |
| simulated, 30 MB/s, 1 ms, spikes to 20 ms | | 1.3 MB/s in the worst second | 19.7 |

quiche's and Linux's own rule (a new sample every 10 s) was simulated beside them: ten seconds of the spiral each time (2.0 → 0.16 MB/s, back after 11 s). Every line of the table above was measured again with it: the same within
the runs' spread. Tests: `a_line_that_becomes_longer_keeps_its_speed`, `a_line_that_becomes_slower_is_not_taken_for_a_longer_one`, `a_line_whose_round_trip_jumps_about_keeps_its_speed`, `a_message_of_several_windows_is_not_taken_for_a_longer_path` (a simulated line; each red without its part).

**Tried and dropped:**
- *The upstream fix as it is*: a 280 KB tree took 151 ms against 123 (100 Mbit/s, 100 ms) and 280 against 233 (210 ms). The rate measured on a line that is
  never filled is a floor, and pacing by it spreads each burst out. Hence the factor of 4 while nothing is lost.
- *The measured rate wherever the line loses packets*: with 5% lost at random and pieces that do not fill the line the rate read ever lower, and
  4.4 Mbit/s became 2.9 in one of three runs. Hence only a transfer that fills the line.
- *Leaving the start phase at the first lossy round trip* (BBRv3 does): a 12.9 MB prompt at 2% random loss 5,889 ms against 3,501.

**What a change must keep:** a tree's and a check's times above with nothing lost, and both halves on a line that drops. A re-vendor carries
`line_loss.rs`, `path_length.rs`, `pacing_window` and the two PRs over unless the release has quinn's new BBR; then measure that first. Tests (each red without its half):
`on_a_line_that_loses_nothing_the_window_stands_four_times_over_the_rate`, `a_line_that_loses_part_of_a_burst_gets_the_measured_rate_for_a_minute`,
`a_transfer_that_fills_the_line_is_paced_at_the_lines_rate`, `packets_are_spaced_by_the_controllers_rate_where_it_has_one`; guard
`quic_runs_on_the_vendored_quinn_proto_that_keeps_a_lossy_stream`.

## A small message on a line that loses packets is sent twice (2026-12-26, #762)

**What happened.** The same split (Mistral 7B, Thailand → Australia) wrote code at 35-38 tok/s at a quiet hour and 21-22 at a busy one. The
round trip was the same; 5.6-7.3% of this computer's packets were lost (`network::quic_loss`). A check of 7 rows is ~24 packets, so at that rate
most checks miss a packet, and one packet short holds the check a round trip — and with it every check numbered after it. QUIC repairs a loss only
once LATER packets are acknowledged (RFC 9002 § 6.1), and the last packets of a message have none behind them: they wait for the probe timer, and
quinn's probe was a PING, which carries nothing.

**What is done, all of it on the SENDING side** (vendored quinn-proto, `connection/early_copies.rs`; no wire change, no feature bit, so an
older computer gains from it too — RFC 9000 § 2.2 lets the same stream data go in more than one packet):
- `EarlyCopies`: while a path loses 1-20% of its packets and its packet round trip shows no queue, each packet of a small finished stream is sent
  once more ~5 ms later, when nothing else waits to go. Under the congestion window and the pacer like any other data.
- A probe carries unacknowledged data (`probe_with_data`), as RFC 9002 § 6.2.4 asks.

**Prior art**: FlEC and QUIC-FEC (coding pays on tails, not bulk); Sunshine and libwebrtc (spares sized by the loss seen; padding that repeats real
data); Flach et al., SIGCOMM 2013 ("Reactive": the probe carries the last segment); RFC 9265 (repair traffic stays under congestion control).
Coded pieces (k of k + m, a sixth more upload at 24 + 4) were not built: both computers would have to speak them, and one copy already takes a
losing line to a clean one's speed. They are the next step where the upload is what binds.

**Measured.** Simulated line in the vendored tests (150 ms, 6% lost each way, 200 messages of 20 KB): 128 messages late → 18, mean delivery 188 →
94 ms; a clean line sends no copy. Two nodes on one machine, QUIC, 150 ms, `netem loss 6%`, Mistral 7B with a small helper, three replies of 160
tokens, seconds in all: clean line 45.6; losing line 53.2 and 48.0 as v0.3.360 does it, 45.3 and 45.3 with this and the guard's allowance
(`scheduling.md` § "A tree that flows", **A lost packet is no queue**). About 60% more packets on that line, none on a clean one.

**What a change must keep:** a copy joins only a datagram batch whose last datagram is FULL — a copy after a short packet starts a second datagram
as short as the first, and quinn asserts room for a packet (found by the simulation). The connection is woken for a copy only at a time still to COME
(`due_at(now)`): a copy already due waits for the window, the pacer or other data, and quinn's driver asks again at once for a timer in the past — the
first version spun a processor core through every transfer on a losing line (found in review; test
`a_transfer_that_waits_for_its_window_is_not_asked_again_and_again`). A copy is counted (`PathStats::copied_packets`, the log's
`sent_twice`) and never read as a loss. The guard `quic_runs_on_the_vendored_quinn_proto_that_keeps_a_lossy_stream` pins the call sites. libp2p-quic's
own tests need our quinn-proto: its `Cargo.toml` has a `[patch.crates-io]` of its own. A/B `SWARMLLM_QUIC_COPIES=0`; rig: `split_rig.sh` with
`RIG_TRANSPORT=quic RIG_NETNS=1 RIG_LOSS=6%`.

## A QUIC stream behind lost packets is kept, not closed (2026-11-11, #429)

**What happened.** 2026-11-08 01:23:35Z: a Gemma 4 26B split's 4,298-token prompt pass sent
12.9 MB to Australia (~130 ms); 260 ms later the connection closed `INTERNAL_ERROR: too many
gaps in stream buffer`, no standby covered the segment and the reply was lost in 3.4 s. The
receiving side raises it, so the far computer killed what we sent it. Once in ~8 days of the
node log, on quinn-proto 0.11.18 — the release that fixed #112's version of the same error.

**The cause (quinn-rs/quinn#2955, open).** The stream assembler keeps received frames as
chunks and compacts them when they hold too much memory or number over 2,048. 0.11.18's
compaction KEPT a chunk that used its allocation well, without copying, and never merged it
with its neighbours — so after ONE lost packet early in a burst, the contiguous data behind it
stayed as alternating large (kept) and small (merged) pieces, and past `MAX_CHUNKS` (1,024)
the stream was refused although it had a single real gap. And the bound was fixed: a window
of 10 MB (ours, `vendor/libp2p-quic` `max_stream_data`) under a queue losing every other
packet holds ~4,000 real gaps. The reporter reproduced it at 150 ms / 3% loss, 1 in 10-20
transfers of 180 MB. 0.11.19 (2026-09-30) has the same assembler; quinn main replaced its heap
with a sorted queue and kept the defect.

**The fix (vendored, `vendor/quinn-proto`).** quinn PR #2976 ("bound assembler gaps by the
data buffered", in review, benchmarks level with main), ported from main's queue onto
0.11.18's heap: compaction copies each run of contiguous data into ONE buffer (a copy of our
own of at least 16 KiB that still uses half its bytes stays as it is, so a long run is not
copied again), counts the DISJOINT spans, and refuses only past `max_spans(buffered)` — one
span per 1,024 bytes buffered, never below 1,024 or above 8,192. Compaction is triggered by
the chunks not yet copied (`fresh`), so data read as it arrives never compacts. Switching to
unordered reads drops copies of data already read (upstream 38b9f52f, which the PR's base
carries).

**Rejected**: a smaller stream window (10 MB is what keeps a far link's speed — the window is
the bound on bytes in flight) and retrying after the connection is gone (every request on it
dies with it).

**What a change must keep:** quinn-proto resolves from `vendor/quinn-proto` — guard
`quic_runs_on_the_vendored_quinn_proto_that_keeps_a_lossy_stream` (cargo only WARNS when a
`[patch]` goes unused). When a quinn release carries PR #2976, drop the copy and the guard.
**Re-vendored on 0.11.19 (2026-11-13)** for RUSTSEC-2026-0523 (a MAX_STREAM_DATA frame opened every
stream up to an index past the advertised limit) and -0524 (a Retry token of any length sized every
later Initial packet past the datagram): 0.11.19 leaves `assembler.rs` untouched, so the patch went
over as it was (`diff -ru` of 0.11.18 against the copy, applied with `patch -p1`, an offset only in
`tests/mod.rs`), and the copy's own suite ran on the result.
Tests (vendored, CI `vendored.yml`): `every_other_packet_lost_in_large_window` (a real
connection losing every other datagram of a 6 MB stream in an 8 MiB window — red on unpatched
0.11.18 with exactly "too many gaps in stream buffer"), `many_chunks_behind_one_gap_are_not_rejected`
(#2955's chunk state) and `every_other_packet_lost_is_not_rejected` (both red unpatched), and
randomized reassembly with compactions at random points checking the counts the assembler keeps
(`assemble_random*_compacted`).

## One upload per model id, on every node (2026-10-02, FUTURE_WORK #151)

**What it replaced.** A model id is derived from a GGUF's FILE NAME
(`model::canonical::model_id_for_gguf_filename`), so independent uploads of one
model and quantisation share an id — `bartowski/…/Qwen2.5-Coder-7B-Instruct-
Q4_K_M.gguf`, `Qwen/…/qwen2.5-coder-7b-instruct-q4_k_m.gguf` and a third-party
requant were all `qwen2.5-coder-7b-instruct-q4-k-m`, within 800 bytes and
sharing no part hash (gotcha #406). Every part was verified — against the upload
its own node fetched. Nothing made two nodes fetch the SAME upload: `hf_sources`
had six writers with six rules (the first `HfSourceGossip` heard, the dashboard
click, the first HuggingFace search hit — ordered by downloads, so it moved —,
a `hf_source.json` on disk, the auto-manage discovery). Measured 2026-10-01:
**9 of 20 models with peer holders had holders of another upload**
(`peers_other_build`), and `shard_holders` (correctly) refuses to split across
them. Three paths also MIXED uploads on one node: the auto-manage HuggingFace
download fetched part *i* from `hf_sources` and wrote its hash into whatever
manifest was registered; the dashboard download merged into an existing
directory named by the caller's `model_id`; four header fetches took
`gguf_header.bin` — the file that says where every tensor is — from
`hf_sources` beside parts a peer had supplied.

**The rule** (`model::canonical`): uploads of one model are totally ordered —
a pinned reference model first (`model::reference`), then the publisher's
position in `TRUSTED_HF_PUBLISHERS` (official authors, then curators), then
anyone, ties by name — and every node uses the best upload anyone has claimed.
Claims only grow by gossip and the choice is the maximum under a fixed order,
so it converges: a state-based max-register CRDT (Shapiro et al., 2011 — merge
is "keep the better", commutative, associative, idempotent). Petals keys a
model's swarm identity by its HuggingFace repo and Ollama resolves `name:tag` to
one manifest digest; this keeps the friendly id and makes it resolve to one file.

**Verified anonymously.** A candidate is adopted only after a probe WITHOUT the
node's HuggingFace token (`probe_public_upload`): a node with a token can read
gated or private repos the rest of the swarm cannot, and an upload chosen on its
word would be one nobody else could fetch. A refused upload is skipped for 24 h
(not found / private) or 30 min (transient), so the next-best is chosen.

**Healed, not just prevented** (`model::auto_manage::canonical`, a background
task that runs whether or not auto-manage is on — repair, like
`complete_pending_shard_fetches`):
- A node holding NONE of a model it may fetch registers the canonical upload's
  manifest (from its header) and fetches against it; the dispatcher drops a
  peer's manifest of another upload once the choice is known
  (`manifest_is_another_upload`); `canonical_allows_acquisition` holds every
  download path until the choice is made (`trigger_download`, the scorer).
- A node holding parts of the same SHAPE has each held part's first 64 KB
  compared with the upload's bytes on HuggingFace (`parts_not_from` / `part_is_from`) — uploads
  differ in tensor bytes everywhere, so this is decisive and costs 64 KB a part —
  and its header compared by BLAKE3 with the upload's; a wrong header (a
  peer-provisioned node's) is replaced with the upload's header and side files,
  and the model reloaded.
- A node holding parts that are not the upload's bytes DELETES them and fetches
  the upload's parts covering the same layers through the repair queue
  (`replace_parts`, 2026-10-03): from a peer when it knows the part's hash to check
  it against, from HuggingFace otherwise — by byte range, never a whole GGUF. A
  copy of another LAYOUT goes whole (parts, header, manifest, side files) and the
  upload's header and manifest are installed; a copy of the upload's layout loses
  only the parts that fail the byte check or are in dispute, and their hashes
  (and origin hashes) are zeroed so a replacement is checked against the
  upload's. Nothing is deleted until HuggingFace has answered in the same pass,
  and — unless the bytes are not their own table's upload, which go at once —
  not while the model is in use (withheld meanwhile). *Until 2026-10-03 this was a staged switch — fetch the whole copy
  from HuggingFace beside the old one, keep serving the old parts, swap when idle,
  one switch at a time — which held another upload's bytes on a node for as long
  as a switch could not go ahead (13 holdings on 4 peers 13 h after v0.3.221, #780),
  never fetched from peers (#157), and needed room for two copies. The user's
  instruction (2026-10-03): "nodes that are holding incorrect parts should prune
  them, and auto redownload from peers or HF correctly".*
- `hf_sources` is written ONLY by `SharedState::write_hf_source` behind
  `note_origin_claim` / `adopt_canonical_build` (and the startup restore of the
  verified choice), and a header is fetched only by `fetch_model_header`, which
  refuses a source whose file is not the size the manifest says. Guards:
  `a_models_source_is_written_only_through_the_canonical_choice`,
  `a_models_header_is_fetched_only_from_the_upload_its_parts_are` (both with
  planted-violation null controls run 2026-10-02).

**What a change must keep:**
- The ORDER of `TRUSTED_HF_PUBLISHERS` is part of the wire contract: two
  versions that rank two uploads differently move the swarm back and forth.
  Never reorder; inserting a publisher is safe.
- Every canonical layout is cut at the DEFAULT shard size
  (`canonical_shard_size_bytes`). There is no per-node size: `model.shard_size_mb`
  was removed on 2026-11-17, when five cuts were found still reading it — the
  dashboard's download, the probe, the popular-model registration and both disk
  manifest builders — while the two that cut against the swarm used the
  canonical size. A node set to 256 MB produced parts no other holder had, and
  the heal then deleted them (one invariant, N paths; gotcha #1129).
- A claim must name the model (`origin_names_model`): a file whose name gives
  another id is never a candidate, or one gossip message could move a model's
  holders onto any file.
- Offline mode keeps the old behaviour (it never reaches HuggingFace), and a
  node every candidate of which HuggingFace refuses fetches as before rather
  than never.

**Measured on a 2-node rig (2026-10-02):** A downloaded hugging-quants' Llama-3.2-1B
Q8_0, B bartowski's (same id). A first adopted its own upload (the only claim it had
heard), then bartowski's two minutes later when B's claim arrived — the max-register
in action — and switched in 27 s; 157 s from the downloads starting to both reading
`canonical` with `peers_other_build` 0. Every part, the header and both side files
came out byte-identical, and a 3-segment split across the two answered. The run also
caught a pass replacing the manifest while A's own dashboard download was between its
header and first part — `settle` now waits while a download of the model is running.

**The .220 gate (step 12k) found a fourth place two uploads can meet: the
manifest ON DISK.** A dashboard download of upload X had its registry manifest
replaced by a peer's manifest of Y before any part arrived (no origin knowledge
yet, last-writer-wins), then wrote X's manifest to disk; X's and Y's Q8_0 tensor
bytes were identical, so the part check passed and the header was replaced —
and the worker, loading the disk manifest, read every tensor 3,808 bytes off
("position … is in a missing region (total_size=<X's size>)"). `ensure_manifest`
now makes the registry AND the disk manifest describe the canonical upload
(rebuilt from its header when not), and `CanonicalBuild::describes` also compares
each part's first-tensor offset where a manifest carries its table. Verified on
the same race: "Rewrote this model's manifest", then "Paris" whole and split.

**The swarm did not converge on .221 — the heal's queue (2026-10-03, #213, gotcha
#780).** 13 h after every peer reached v0.3.221, `peers_other_build` summed to 12
over 9 models, from at least four peers — one of them (`9594e1ff`, a Docker
container) had switched NONE of its ~8 models (first misread as "all eight": its
conflict line is logged only on a change, so its silence meant nothing). Their claims named
the uploads this node had adopted — the CHOICE converged, the SWITCH did not.
"One switch at a time" was taken before the attempt, whatever came of it, so a
model that could not switch (no room to stage, HuggingFace refusing) held the
turn on every pass and blocked every model after it in name order, for ever.
`SwitchQueue` then gave the turn only to a switch that FETCHED (superseded the
same day: the prune-and-fetch heal has no queue to block — § "A node vouches only
for bytes that are the swarm's upload"); a disk shortfall
holds none and is re-checked next pass; a HuggingFace failure holds none and backs
off 10 min, doubling to 6 h — Kubernetes' scheduling queue met the same
head-of-line blocking (an unschedulable pod at the head, kubernetes#71486) and
answered with the same backoff queue. (The queue and its test,
`a_switch_that_cannot_go_ahead_does_not_hold_up_the_ones_behind_it`, went the same
day with `e4e508b1`: the prune-and-fetch heal has no queue to block.)

**Two more doors closed the same day.** A max-register converges only on claims
every node is eventually delivered, and the newcomer catch-up carried manifests
but not the claims — those rode only on broadcasts, which are suppressed while
the swarm has heard the manifest. `health::monitor::upload_claim` is now the one
builder of a node's claim, sent with every manifest on BOTH paths (Demers et
al.'s anti-entropy beside rumour mongering). And #158: before the canonical
upload is known, a peer's manifest of another BUILD may no longer replace the one
a running download fetches against (`SharedState::judge_peer_manifest`,
`ModelMgmt::model_download_under_way` — the predicate the heal already waited
on, now one method).

**What a change must keep:** a failure backs off and never blocks another model's
repair. A peer's manifest is
judged in ONE place. A node's claim travels wherever its manifests do.

**A node vouches only for bytes that are the swarm's upload (2026-10-03, after
v0.3.222).** Read from the live node 40 minutes after .222 reached the peers:
peer `4a3ac72e` (on .222) announced, for Mistral-7B parts 4 and 7, GLM-4 part 4
and xLAM-3B parts 0-1, a build tag that FLIPPED between this node's build and one
or two others every few minutes (GLM-4 part 4 cycled through three tags) — while
only ONE upload of each of those models had ever been claimed anywhere. Three
byte versions of one part, one upload: leftovers of the pre-.221 splice (#775's
first mixing path: part *i* of one source written under another's manifest), not
a second upload. And peers re-gossiping this node's own manifest carried hashes
contradicting our origin-verified ones for GLM-4 parts 1/2/4/5/6, Mistral 4/6/7,
Llama-3.1-8B 1/7 and Phi-3.5 2, 18-19 times each since 10-02 12:00. Four doors let
those bytes be vouched for as the swarm's:

1. **An announcement described the MANIFEST, not the bytes.** `shard_announce`
   took `expected_build_tag` — our manifest's hash — although the wire field is
   documented as "a property of the bytes and nothing else". `register_manifest`
   adopts a peer's contradicting hash for a part we HOLD (deliberately: it queues
   the re-check, gotcha #382), and when the re-check keeps our bytes
   (`mismatch_policy` → `KeepBytes`, no origin backing) the manifest goes on
   carrying the peer's hash — so the node announced the peer's build for bytes it
   did not have, and every coordinator expecting that build routed the layers to
   it. That is the flip: whichever peer gossiped last set the tag. Now the
   dispute record keeps the hash the bytes DO have (`SharedState::
   note_shard_disputed` takes the check's own `ShardIntegrity` verdict; the store
   is `ModelRegistry::bytes_disputed`, the one place a dispute lives), and
   `ModelRegistry::announced_build_tag` announces that — or, for bytes found wrong
   without being hashed (a size mismatch), `u64::MAX`, which equals no expectation
   (never `BUILD_TAG_UNKNOWN`, which peers read as "do not judge"). Every path that
   replaces a part's bytes ends its dispute (`record_origin_verified_hash`, a
   verified peer transfer, the canonical swap). The monitor re-announces when a
   part's TAG changes, not only when the set does. BitTorrent's rule (BEP 3): a
   peer announces a piece only once that piece's own bytes have checked out.
2. **A copy of another upload kept serving while it switched** — "the old parts
   keep serving until the new ones are in", for as long as a switch could not go
   ahead. A canonical coordinator excludes it only while its tags are truthful, and
   a coordinator holding none of the model takes the first hashes it hears
   (`merge_known_shard_hashes`), so its gossip could make it THE expected build;
   with a header from the canonical upload beside spliced bytes, that is #156's
   garbage again — for the swarm and for the node's own owner. Now such parts are
   DELETED and fetched again (`replace_parts`, the heal above). For the moment
   they cannot be — the model in use, HuggingFace not answering — the copy is
   `Holding::Replacing` and withheld: `SharedState::note_canonical_holding`, the one
   writer of `canonical_holding`, sets `ModelRegistry::set_model_withheld`;
   `shard_announce` leaves its parts out while still declaring the model complete
   (peers retract every part, within one 30 s broadcast tick), the capability
   leaves them out, `manifests_to_gossip` skips the model, the DHT is told to stop
   (the monitor's `last_withheld_models`), a `ShardTransfer` for it is answered
   empty. Parts whose bytes are not their own table's upload never wait: they are
   deleted at once, mid-request if need be.
3. **A part fetched from a peer was checked only against the manifest's hash** —
   for a part this node did not hold, a hash from gossip, which can be another
   upload's (or a spliced copy's). Where the canonical upload is known, the accept
   path now also compares the part's first 64 KB with the upload on HuggingFace
   (`auto_manage::canonical::part_is_from`, the heal's own check); a part that
   matches the hash and not the upload is discarded and fetched from the upload
   itself (`refuse_part_of_another_upload`), which writes the upload's hash into
   the manifest. No HuggingFace, no verdict: accepted on its hash, as before.
4. **The heal checked a copy once per run** — "what is on disk changes only
   through a switch" was not so: parts keep arriving after the check. `CheckedParts`
   re-checks a part added since, and one that fell into dispute after its check;
   a part in dispute is replaced by the upload's own bytes, whose hash then
   settles the dispute for good (#61, for every model whose upload is known).
5. **A part with no hash went to a peer first** and was thrown away on arrival
   (`classify_p2p_shard_acceptance` → origin): `trigger_download` now asks the
   same question before the transfer (`peer_copy_checkable`), so a part pruned for
   not being the upload's comes from HuggingFace unless a holder's gossip has
   supplied its hash.
6. **A check that passed against a hash the manifest no longer named ended the
   dispute the newer hash had recorded** (2026-10-11, FUTURE_WORK #224). Each check
   of held bytes — the startup sweep, the rescan, the re-check gossip queues —
   hashes against the hash it read when it BEGAN, and the startup sweep reads every
   manifest once and then hashes for seconds. At the .234 gate, B (no route to
   HuggingFace, its last part zeroed under a manifest vouching for the zeroes)
   heard A's and C's already-healed manifest 2.7 s after start; the re-check
   recorded the dispute at 21:33:04.426; the sweep, still hashing against B's own
   hash, logged "all shards OK" at 04.736 and cleared it. B then announced the
   SWARM's build for its zeroed bytes (`announced_build_tag` falls back to the
   manifest), `outvoted_by_checked_holders` saw its own tag among the checked
   holders' and settled nothing, and the step failed in 900 s. In all four passing
   re-runs the sweep had finished 60-90 s before the dispute. The step had failed at
   four gates (.228, .231, .232, .234) on whichever binary was B, and the .228 and
   .231 failures carry the same signature (the dispute 14 ms and 339 ms before the
   sweep finished). Now a pass goes
   through `SharedState::note_shard_verified(shard, hash_checked_against)` and a
   failure through `note_shard_disputed`, and both reach
   `ModelRegistry::note_bytes_checked`, which compares the bytes' hash with the
   hash the manifest names NOW — under the manifest's map guard, so
   `register_manifest` cannot change it between the read and the write (a hash
   changed before the read has queued its own re-check). A pass against a hash
   since replaced RECORDS the dispute; a failure on bytes the manifest names now
   records none. `clear_shard_dispute` is left for bytes that are gone or
   replaced. And `verify_pending_shards` keeps a re-check queued while the part is
   downloading — it used to drop it, so bytes landing under the hash the download
   started with were never judged against the one that arrived meanwhile. HDFS
   judges a replica report by the block's CURRENT generation stamp for the same
   reason (HDFS-4799 is the race that got it wrong). The same gate step had a
   second, independent stall — a newcomer never told the agreed hash at all —
   in the gossip suppression: § "The interval starts at our own change".

Tests that fail with the change undone: `a_part_in_dispute_is_announced_as_the_bytes_it_is`
(announcing `expected_build_tag`), `a_withheld_model_is_retracted_not_announced`
(no withheld filter), `a_part_that_arrives_after_the_check_is_checked_too`,
`a_part_goes_when_it_is_not_the_upload_or_in_dispute`,
`the_parts_fetched_again_cover_the_layers_the_deleted_ones_held`,
`pruning_a_copy_removes_every_file_of_its_upload_and_nothing_else`,
`a_pass_against_a_hash_the_manifest_has_since_replaced_keeps_the_dispute` (a pass
that clears outright; guard `a_passing_check_of_held_bytes_is_judged_against_the_hash_named_now`).
Rigs: `split_rig.sh disputed` (B serves a part whose bytes are not its manifest's),
`split_rig.sh spliced` (B's own manifest vouches for spliced bytes; asked directly
while its heal works) and `outvoted_rig.sh` with `ORDER=late` (door 6's order).

**What a change must keep:** an announced tag is the tag of the bytes, and a
check's verdict on them is judged against the hash the manifest names when it is
written, never the one the check started with; a part that
is not the canonical upload's bytes is deleted and fetched again, and until then
offered to nobody; nothing is deleted without HuggingFace having answered in the
same pass — or, on a node with no origin to ask, without enough checked holders of
the agreed bytes connected (below); the byte check against the upload runs on every
part that enters, and again on every part that changed.

**A node with no origin to ask is healed by the holders that checked theirs
(2026-10-03, after v0.3.223, FUTURE_WORK #160).** Read from the live node 1.2 h after
v0.3.223 reached the peers: three peers holding wrong parts were deleting and
re-fetching them; `9594e1ff` announced the same 70 parts under the same tags
throughout, as it had on .221 and .222 — its heal never reached `replace_parts`,
which always withdraws what it deletes. Its claims named the canonical repos, and
whole runs of parts differed (Llama-3.2-3B 0-1, Qwen2.5-14B 1-3 and 11-15). Ruled
out the same day: the platform (the released Windows build healed a spliced
TinyLlama copy on a Windows machine end to end) and a hang (`HF_META_CLIENT` has a
120 s total timeout). What the heal needed HuggingFace for was everything — which
upload is the swarm's (`resolve`), whether a part is its bytes (`parts_not_from`),
where the replacement comes from — and offline mode skipped the heal outright. A
node that once reached HuggingFace keeps the upload it verified (restored at
startup), so after losing its route it failed the byte check every pass at
`debug!` and judged nothing, for ever. Four changes:

1. **A checked copy says so.** `ShardAnnounce::origin_checked_models` (additive,
   `#[serde(default)]`; both directions pinned in the types crate's tests) lists the
   models whose copy this node's heal compared with the upload this run — exactly
   `Holding::Canonical`, set by `SharedState::note_canonical_holding` through
   `ModelRegistry::set_model_origin_checked`, built into every announcement by
   `shard_announce`, and a CHANGE of it re-announces on the next tick (the monitor's
   delta key carries it). The receiver keeps it per holder (`HolderRecord::checked`),
   set or cleared ONLY by the holder's own announcement — a DHT record or capability
   says nothing and changes nothing, the rule an unknown build tag already follows.
   A copy settled by agreeing with peers is never listed: an attestation built from
   attestations would let one checked holder count as several.
2. **A node with no origin to ask settles its parts by them**
   (`auto_manage::canonical::settle_by_checked_holders`): a part whose bytes differ
   from what `CHECKED_QUORUM` (2) CONNECTED checked holders agree on, none of them
   holding ours, is deleted at once (same layout — every read of it is the wrong
   bytes, as `Doomed::WrongBytes`), its manifest hash set to the agreed one, and
   fetched from those holders through the repair queue. The tag is 64 bits; the full
   hash a fetch is checked against comes from any manifest that carried a hash with
   that tag for a part of that size (`ModelRegistry::heard_part_hashes`, recorded in
   `register_manifest` BEFORE the merges — an origin-derived hash keeps a peer's out
   of the manifest, and that is exactly the node in question). Bytes that hash to the
   agreed hash ARE the bytes the checked holders hold (a 64-bit second preimage),
   whoever named the hash. The bytes about to go are hashed first, since a tag can lag
   its bytes while a re-check is pending (those parts wait). Why two: one is a single
   stranger's word, the bar `mismatch_policy` holds against; and the good copy must
   exist on enough peers before ours goes — HDFS invalidates a corrupt replica only
   while enough live replicas remain (HDFS-3493). Ceph's repair picks an
   "authoritative" replica and warns the pick cannot be proven without a recorded
   checksum; here every vote comes from a holder that checked against the upload.
   Offline mode now runs the heal, skipping only the HuggingFace half.
3. **A part every checked holder disagrees with is in dispute, where the origin
   answers.** The 64 KB check reads a part's first tensor only; bytes that differ past
   it passed for ever unless a gossiped hash happened to start a dispute — and an
   origin-derived hash (the splice-era parts were fetched from HuggingFace at another
   upload's offsets) keeps every gossiped one out. One disagreeing checked holder is
   enough here: the upload's own bytes settle it (`Doomed::InDispute`), so a wrong
   vote costs one download, and `CheckedParts::from_origin` stops a part the upload
   has settled this run from being asked about again — only a part `replace_parts`
   actually deleted (it returns them): one waiting for the model to be idle, or a file
   that would not go, is judged again next pass, or a deferred dispute would read as
   settled and the copy as canonical.
4. **One HuggingFace failure ends asking for the pass** (`Origin::Unreachable`):
   every call retries ~155 s, and a node with no route asked once per model per pass
   — about 18 min a pass for seven models — before judging anything.

Found on the way: `replace_parts` dropped every doomed part from the registry even
when its file could not be deleted (Windows refuses while a just-stopped worker still
holds it open) — the registry said gone, the repair found the file "already on disk",
the wrong bytes stayed. The records now follow the disk (a retry for two seconds,
then what is still there stays held and is judged again). And a `source_path` marker
exempted the parts beside it for ever, though `-m` may never be used again or the
file may be gone (a data folder moved into a container or to another machine); it
exempts now only while the file is there or there are no parts beside it to judge.

Tests that fail with the change undone: `a_peers_hash_is_heard_even_when_our_origin_hash_wins_the_manifest`,
`a_checked_holder_is_counted_only_on_its_own_word`,
`an_owners_file_exempts_its_parts_only_while_it_is_there` (all three planted off and
red, 2026-10-03), `a_part_is_outvoted_only_by_enough_checked_holders_that_agree`,
`an_announcement_says_which_models_were_checked`. Rig: `examples/outvoted_rig.sh`
(B with no route to HuggingFace, or in offline mode; v0.3.223 as B is the null
control). On the released v0.3.224 artifact (gate step 12m, 2026-10-04): no route PASS
in 248 s, offline PASS in 142 s, v0.3.223 FAIL (kept the part 600 s). In the field, the
peer that had never healed (`9594e1ff`) dropped from 70 announced parts to 12 and climbed
back within the hour after updating.

**What a change must keep:** a node's announcement says it checked a model only when
its heal compared that copy with the upload this run; only the holder's own
announcement sets or clears that; a node deletes a part on peers' word only when at
least two connected checked holders agree and none holds its bytes, and fetches the
replacement against the hash they agree on; where HuggingFace answers, peers'
disagreement is settled by the upload, never by them.

**Known limits (FUTURE_WORK #151):** a coordinator holding none of a model routes on a
manifest with placeholder hashes until a holder's gossip fills them, so for that
window `shard_holders` cannot exclude another upload's holders — narrowed by the
withholding above to holders on v0.3.222 and older; a holder known only from a DHT
provider record carries no build at all and is not judged; the byte check reads
64 KB of a part's first tensor — what lies past it is judged by the checked holders
when they disagree, and not at all when no other checked holder holds the part. A
node with no origin to ask settles only parts of the swarm's LAYOUT: a copy of
another layout is one upload's header, table and bytes, computes correctly, and
cannot be replaced without the swarm's header, which only HuggingFace serves — it
stays, announced as the build it is. A part with fewer than two connected checked
holders is not settled on such a node. Such a node trusts the checked quorum over its
OWN origin record of a part (pre-release review, 2026-10-04): the splice-era parts were
fetched from HuggingFace at another upload's offsets and carry origin records too, so
honouring the record would leave exactly `9594e1ff`'s parts in place. The cost is that two
checked holders agreeing on bytes that pass the 64 KB check but are wrong past it can
outvote a right part — and that state dissolves on its own: each of them sees any
checked holder of the right bytes disagree and re-fetches from the upload (change 3),
after which the quorum names the right bytes. "Checked" is self-asserted, so two
colluding identities could make such a node take their bytes for a part — the same trust
an origin-less node already gives the first hash it hears when it fetches. Review fixes
the same day: an unknown local tag is not judged by checked holders where the origin
answers (it would re-fetch every hashless part), and a disputed part is no longer swept
into a batch of failed ones (`split_by_reason`) — it used to come back with no hash, from
the peers that disagreed. A rig cannot plant a wrong hash recorded as
the ORIGIN's without editing a node's database, so change 3 is proven by unit tests
and by the `InDispute` path it hands the part to (the `spliced` and `disputed` rigs).

**A node that holds nothing of a model must not keep vouching for another upload of it
(2026-10-14, FUTURE_WORK #270).** Found checking the swarm after v0.3.237: the Proxmox
node refused all four holders of qwen2.5-coder-7b-instruct-q4-k-m (this node,
`99aafc41`, `aa3d1e66`, `bf7b3263`) as "a different build", 760 lines against this node
alone since 10-13, and logged "Ignoring a manifest that describes a different build …
Ours came from its origin, so it is kept" at every start. It held NO part of the model —
its directory held only a `manifest.json` dated 2026-09-04, first published by `e561df35`
(gotcha #785's peer), 608 bytes longer than the upload (4,683,074,144 vs 4,683,073,536).
The holders were right: part 3, rebuilt tensor by tensor from HuggingFace by the
manifest's table, hashed identical to this node's file (`part_vs_origin.py`, sha256
`86e44389…`), and the file on HuggingFace has not changed since 2024-11-12. What kept the
stale manifest: `register_manifest` refuses a different build whenever the node has
ANY origin hash of the model (`has_origin_knowledge`), and prune and delete take the
parts but leave those hashes — so the refusal protected nothing and outlived the copy;
and the copy repair never visited the model, because `models_to_settle` named only
models a node holds a part of or may fetch. Every holder's own copy was the upload's on
both nodes (copy repair: "the canonical upload" for all 18 held here, all 5 on Proxmox).

The fix is in the pass, not in `register_manifest`: the startup load puts origin hashes
in place BEFORE any manifest so a held copy is protected while the node boots (#384),
and making the refusal depend on held parts would reopen that window. Each pass
(`forget_origin_hashes_of_copies_gone_from_here`) forgets the origin hashes of a model
with no part on disk, no holder record of this node, no download under way and nothing
queued for repair or verification — in memory and in the database. And every directory
under `models/` is judged (`models_kept_on_disk`): a metadata-only copy's manifest is
registered again at every start, so the holds-nothing branch now also requires the
manifest ON DISK to describe the upload before it leaves the copy alone, and otherwise
installs the upload's header and manifest (`register_for_fetching`, as for a model the
node may fetch). Guards: `origin_hashes_of_parts_no_longer_held_stop_refusing_the_swarms_manifest`
(the reproduction: the refusal, then the swarm's manifest taken),
`origin_hashes_stay_while_any_part_of_the_copy_is_here_or_on_its_way`,
`a_metadata_only_directory_is_judged_by_the_copy_repair`.

**What a change must keep:** an origin hash means "bytes this node fetched and still
holds or is fetching"; a refusal resting on one must be able to end when the bytes do.
Any directory a node keeps under `models/` describes the upload, parts or not.

**From the rules file (moved 2026-10-02):**

**`model::canonical` is the single answer to "which file IS this model"**: uploads
of one model id are totally ordered (reference pin, then `TRUSTED_HF_PUBLISHERS`
position, then name) and every node uses the best one anyone has claimed, after
checking it on HuggingFace WITHOUT its token. `hf_sources` is written only through
`note_origin_claim` / `adopt_canonical_build`; a header only through
`fetch_model_header`; every download path asks `canonical_allows_acquisition`; a
peer's manifest of another upload is dropped. `auto_manage::canonical` heals a node
holding another upload — stage the canonical parts, swap when idle — and replaces a
header from another upload. ⚠ **Never reorder `TRUSTED_HF_PUBLISHERS`** — its order is
a swarm-wide contract. Nine of twenty models were held as two or three uploads that
could never be split together (#151).

→ `docs/invariants/network.md` § "One upload per model id"

From the rules file (moved 2026-11-29):

**A node vouches only for bytes that are the swarm's upload:** announced tags are the tags of the BYTES (`ModelRegistry::announced_build_tag`); verdicts reach the dispute only through `SharedState::note_shard_disputed` / `note_shard_verified` (`ModelRegistry::note_bytes_checked`); a pass never clears a dispute outright (#224). A copy waiting to be replaced is WITHHELD: `SharedState::note_canonical_holding` is the one writer of `canonical_holding` and `ModelRegistry::set_model_withheld`. A peer's part is byte-checked (`auto_manage::canonical::part_is_from`).

**A header from a peer matches the digest the manifest names (2026-12-13, FUTURE_WORK #589).** A
node that cannot reach HuggingFace (a LAN or Tailscale bridge, offline mode) fetched no header: it
loaded no segment of a model whose parts it held, and rendered every prompt from the model's NAME (a
gpt-oss reply never read as harmony). `ModelManifest::header` now carries the header's size and
BLAKE3 (`HeaderDigest`), outside `manifest_hash` like `context_length`, so old and new nodes agree on
every manifest's hash. **Where it comes from**: a node that verified the upload on HuggingFace pins
it (`ModelRegistry::pin_origin_header`, from `CanonicalBuild::header_digest`, at the adoption and at
start), and the pin outranks any gossiped value and is put on the manifest it gossips. A gossiped one
goes unknown → known and a known one is kept over a contradicting one, as a part's hash is; a
manifest of another build brings its own. **`ModelRegistry::header_digest`** is the one answer to
"what must this model's header match" — the pin, else the manifest's — for a header taken from a peer
and one served to a peer. So a header taken this way is exactly as trusted as the part hashes beside
it: both come from the same manifest. A node asks a computer holding any part of the model that
advertises `features::SERVES_MODEL_HEADER` (`SwarmRequest::ModelHeaderFetch`, answered in 8 MiB
pieces on wire tag `0x07`), after HuggingFace failed or was slow (`SharedState::model_header_here`) and
before a load (`header_for_a_load`: a part landing, a peer's first forward of a request), assembles
the pieces and keeps the header only if the whole matches, checked BEFORE the one atomic write. A
header that does not match is dropped whole, its one sender counted as failed and the next holder
asked. A holder serves only a `gguf_header.bin` that matches its own `header_digest` (checked once per
file and kept, a mismatch too, `CHECKED`, re-checked when the file changes), books nothing for one it
does not hold or holds another of (a stat and the kept verdict BEFORE the upload limit, as a part's
answer stats first — the security review of 2026-12-13 found a peer naming headers held nowhere here
booking the limit and sending nothing), reads no frame under tag `0x07` past a piece's own cap, and
serves only what it would serve as a part
(authenticated, the swarm's upload, not kept on this computer, not metered), each piece booked on the
one upload limit (#335), BUSY past it or past two asks at once. The asker asks only a holder a part
may come from (`permitted_part_sources`, private mode's set), never counts a busy holder as a failure
(asked again in a minute), takes no piece under 256 KiB short of the end (a holder's share is never
under 500 KB), never sizes anything by a peer's length (the buffer is the digest's size, at most
`MOST_HEADER_BYTES`, 64 MiB; the largest header on the live node is 15.8 MB), resolves an ask on ANY
answer (one of another kind is a refusal), and waits for one holder a minute plus the header at 32
KB/s — the security review of the first design found each of those open: one answering in slivers
held the model's one fetch for millions of round trips. A header that lands starts the load it was
missing (`spawn_check_and_load`). The holders are asked BESIDE HuggingFace, not after it
(`fetch_model_header_anywhere`, a hedged request): the origin alone for 6 s, then the holders too, the
first checked header kept. A refused or unresolvable connection is a transient error to the
HuggingFace probe, retried after 5, 30 and 120 s, so behind a blocked link the origin alone took
minutes to fail; the two-node run of 2026-12-13 (HuggingFace behind a dead proxy) sent the split to
the asker while it was still waiting, and the forward failed with no header. While no holder is known
yet (just after a start) they are looked for again every 10 s for a minute, or while HuggingFace is
still tried. **Tried first and dropped**: a proof that the header is the start of part 0, against the
part's hash (Bao / iroh `bao-tree`, BitTorrent v2's piece proofs) — a part is cut at its layers'
tensors (`CanonicalBuild::shard_first_tensor`), so no part holds the header and the proof never
verifies on a real node; the unit tests passed on a synthetic part 0 that opened with a header, and
only the two-node run caught it. Rejected: a quorum of holders announcing a header hash
(self-asserted, still a vote) and `tokenizer_hash` (written as zero everywhere). Prior art:
BitTorrent's metadata exchange (BEP 9, `ut_metadata`): a peer with only the info-hash fetches the
metadata from peers in pieces and keeps it once the WHOLE hashes to it. **A digest is ASKED for, not
waited for**: gossip repeats a manifest only when its hash changes, and the digest is outside the
hash, so a node whose manifest settled before any holder pinned one is never told it — the first
two-node run (2026-12-13) had the holder pin it 30 s after the asker held the manifest, and its
broadcast was held for the day (quiet window 86,400 s). A node with no digest sends the holders it
would ask a `ManifestPull` for the model (`ask_holders_for_the_manifest`, the `getdata` of
announce-then-pull), answered as any catch-up and merged unknown → known; a holder answers one peer
the same model once per `ANSWER_AGAIN_AFTER` (10 min), so a pull that lands before the holder's FIRST
pin is answered again only then (a pin is restored at every later start). **Verified (2026-12-13,
`~/swarmllm-gate/h589/rig.sh`)**: B holding Llama-3.2-3B's parts 1-3 and its manifest, no header, no
source, HuggingFace behind a dead proxy; A holding everything and reaching HuggingFace. B pulled A's
manifest, fetched the 7,837,984-byte header in two paced pieces (5.0 + 2.8 MB) 24 s after its start,
byte-equal to the upload's, loaded layers 3-27 by it and answered `Paris.` as the second segment of a
split A coordinated. Limit: a model with no HuggingFace upload (a local file) has no digest, so its
header is not served.
Tests `a_peers_header_is_kept_only_when_it_matches_the_digest`,
`a_header_is_served_only_where_it_matches_the_digest`,
`a_header_digest_goes_unknown_to_known_and_this_nodes_own_outranks_a_peers`.

### A part fetched from HuggingFace is cut by the probe its upload already had (2026-12-14, FUTURE_WORK #601)

**What it replaced.** Every part a computer fetched from HuggingFace by itself (auto-manage's per-part path) probed the
upload afresh — a HEAD, then a 16 MB range read of the header (`GGUF_HEADER_PROBE_SIZE`) parsed into the layouts — and
then fetched the header again (`download_gguf_header`, 7,837,984 bytes for Llama-3.2-3B) before the part itself: three
requests and ~24 MB to HuggingFace ahead of every part, the same bytes each time. The #600 rig's logs read 5 probes and
4 header fetches for a 4-part model; each auto-manage part took 5.6-8.4 s from its start to its last byte.

**Now** `model::huggingface::probe_for_parts` keeps each upload's probe (by repo, file and part size; the 16 latest) with
the ETag its HEAD answered — HuggingFace's CDN names the file's content there (`4cb1444f…` on every HEAD of the 3B's
upload, checked twice 12-14) — and uses it again only while a fresh HEAD answers the same ETag and size; no ETag, or
another, probes afresh. The HEAD stays per part, so a re-uploaded file is still seen at its next part, as before.
`ensure_gguf_header` fetches the header only when the one beside the parts does not hash (BLAKE3) to the bytes the
probe read. Both per-part paths call them (auto-manage's `download.rs`, the owner's `admin_hf/shards.rs`), and the
owner's call seeds the store auto-manage reads. Prior art: llama.cpp's `common_download_file_single_online` keeps its
HEAD and re-downloads only when the ETag differs from the one stored beside the cached file; huggingface_hub HEADs a
cached file on `main` too. A/B `SWARMLLM_PARTS_PROBE_KEPT=0` (probe and header every part, as before).

**Measured** (2026-12-14, `~/swarmllm-gate/n1214/complete/ab601.sh`: the #600 rig — one dev binary, the owner's 4-part
Llama-3.2-3B, no peer, HuggingFace through the allow-list proxy — kept, then `SWARMLLM_PARTS_PROBE_KEPT=0`): kept, **2
probes and 1 header fetch** (the owner's call and the canonical check probe; every auto-manage part read "The upload is
the one already probed" and "The header here is this upload's"); probed afresh, 5 and 4 — 71 MB and 6 requests fewer for
a 2 GB model. The three auto-manage parts took 17.8 s against 20.8 s, about 1 s a part, within one pair's noise (the
arms fetched different parts). Both answered "Paris.".

**What a change must keep.** A kept probe answers only the upload its HEAD names (ETag AND size); a header is skipped
only on a hash match. Tests `parts_probe_tests::{a_kept_probe_answers_only_the_upload_it_read,
the_oldest_kept_probe_goes_first, a_header_already_here_is_not_fetched_again}`.

## An upload in several files is read as one file (2026-12-27, FUTURE_WORK #404, #788)

**What it replaced.** HuggingFace takes no file past 50 GB, so large models come as
`…-00001-of-00003.gguf`, each piece a GGUF of its own, mostly in a folder of the repository
(unsloth, bartowski). Everything here plans, cuts, hashes and compares ONE file by byte
offsets, so such an upload was marked "not supported" and could not be taken — Qwen4
35B-A3B, 45 million downloads in a month, among them.

**Prior art.** llama.cpp opens every piece and keeps a (file, offset) for each tensor
(`llama_model_loader`), and its downloader fetches every piece and joins none
(`common/download.cpp`, `get_split_files`). Taken: the naming, its three checks
(`split.count`, `split.no`, `split.tensors.count`), a place for each tensor. Computers here
hold PARTS and compare them, so the pieces also need one common numbering of bytes.

**The rule** (`model::huggingface::several_files`). An upload is the file its pieces WOULD
make: one header (the first piece's own words about the model as they stand, then every
piece's list of tensors with only the offsets rewritten), then what follows each piece's own
header, in order, each start padded to the first piece's alignment. It is never written
anywhere. Layouts, manifests, `total_size` and hashes are of that file; `HfSource.filename`
is the FIRST piece's; `UploadFiles::place` turns a run of its offsets into one file and one
range, and a request never spans two. So nothing on the wire changed, and a peer of an older
release holds and serves such parts like any other.

- **The joined header is an identity**: each computer makes it for itself and compares it by
  hash. Its bytes may never change between releases. Golden test
  `the_joined_header_is_the_same_bytes_in_every_release`; change the code back, never the figure.
- **It is a header another computer's file chose.** No length in it sizes a buffer, and the
  alignment is refused past 64 KiB and in 64-bit types: `Content::read` reads those as "none
  named", so tensors would have been placed by one figure and read by the other. A review found
  the first shape: an alignment of 2^62 in a file anybody can upload ended the process at
  `Vec::with_capacity`, reachable by one gossip message.
- **Files that make no model** are the file's fault, not HuggingFace's (`NO_ONE_MODEL`,
  `ProbeFailure::UnreadableFile`): asked again they would be refused again, every day.
- **`is_a_repo_file` is the one check of a name**, a person's, a peer's or a listing's. A folder
  is allowed only where the file's OWN name has its quantisation: the model id is made from that
  name, so `Q4_K_M/model.gguf` and `Q8_0/model.gguf` would share one id and one directory.
- **An upload older releases can take comes first** (`OriginRank::newer_shape`,
  `is_one_file_at_the_top`), before the publisher: releases up to v0.3.363 drop a name with `/`,
  and ranked by publisher first the two would hold different uploads of one model.

- **A second file kept once for all builds** (2027-01-02). The most downloaded low-bit Qwen4
  uploads (ISTA-DASLab's GSQ-RCO, 8.9 million a month, and the copies of it) give every build
  only `…-00001-of-00002.gguf`; the second, the table of word groups, 12 to 41 GB and the same
  for all of them, is once in `ngram/…-ngram-….gguf`, numbers itself 2 of 2 inside, and their
  page tells people to link it under the missing name. Each build was refused as incomplete.
  `several_files::shared_second_file` stands it in where the repository has no second file
  of the build's own, in the search's list (`search::model_files`: one entry a build, at the size
  of both) and in the probe (`head_of_upload`). Of two such tables it is always the
  LIGHTEST: the joined header is the model's identity, so every computer must take the same
  one. It stands for a second of TWO and nothing else, and is no model itself
  (`is_the_model_file`).
- **HuggingFace's own word for a page's family is one FILE's** (2027-01-02). `gguf.architecture` in
  its answer is read off one file of the repository, and that may be the image reader (`clip`), a
  guess helper (`dflash`), a steering vector (`controlvector`) or a table of word groups
  (`strata-ple`) beside the model. The search took it for the model's and called the page one this
  build cannot run: of the fifteen most downloaded Qwen3.8 27B and Qwen4 uploads eight, 810,000,
  467,000, 401,000 and 368,000 downloads a month among them. `search::a_models_family` answers
  `None` for those, which is what a page without the field has: the file's own header judges it when
  it is fetched. On a steering vector's page only a file that names its format is offered
  (`search::offered`), because one of them holds a hundred vectors and no model; beside an image
  reader a file without a format in its name (`llava-v1.5-7b.gguf`) is the model. The table of word groups by
  itself (`ple-…`, `…-PLE-Q4`, `…-engram-…`) and a build made to be used beside one (`…-no-ple`) are
  no model files (`is_a_word_table_or_lacks_it`).

**Checked**: llama.cpp's own test model whole and in the three files it was cut into
(`ggml-org/models`), all 57 tensors byte for byte through the real probe and part downloads
(`a_real_upload_in_three_files_is_the_file_it_was_cut_from`, `#[ignore]`d: it needs the network).

## A part's download goes on where it ended (2026-12-27, FUTURE_WORK #788 (c))

**What it replaced.** `download_shard` fetches a part in one or a few range requests, and most
parts are one. A line that broke in the middle of a request returned an error and left the
partial file; the next try found that it ended at no request's boundary and began from zero. So
an unsteady line fetched the same 500 MB again and again and never finished, and Qwen4's first
part, 12 GB of which 11.5 are one tensor, would have had to come in one piece. Every restart, an
update's included, deleted the partials as well (`ShardStore::cleanup_tmp_files`).

**The rule.** A download asks for the bytes it does not have, from the exact byte
(`shards::goes_on_at`). Every connection that brought something is followed by another a second
later with a fresh count of tries; only three tries in a row that bring nothing end it
(5, 30, 120 s), and what came is kept.

**A partial file is worth what its note vouches for** (`huggingface::landing`): the layout it was
fetched for, how many bytes, and their BLAKE3 as they ARRIVED, written every 64 MB and whenever a
connection ends. The next download reads those bytes back, compares, cuts off what is behind them
and goes on, or begins again. The hash is what makes it safe: a part fetched for the first time
has no known hash, this node vouches for it afterwards (`accept_origin_part`), and a file's length
says nothing. A power cut can keep the length and lose the bytes, and a transfer from a peer
(`ShardStore::write_chunk`) goes on in the same file, whose bytes are not the origin's. The startup
sweep keeps such a pair a week (`PARTIAL_KEPT_FOR`); over the storage budget the reclaim pass takes
it sooner.

**A part is made of ONE upload** (`Landing::comes_from`, found by the review before the release). The note
also keeps the ETag each file's bytes were sent under. The layout alone does not tell two uploads apart: the same
model quantised again is laid out to the byte as before, and a partial kept for a week would have been
finished with the new file's bytes, matching its own hash. HuggingFace's ETag names the content and is the
same on every range (read off two files, 2026-12-27), so another one under the same address begins the
part again; replaced twice in one download ends it.

**A failed write ends the notes.** `tokio::fs::File` reports a write that failed to the NEXT call, when the bytes
that never landed are counted already. A note written after that vouched for them, and overwrote the good one:
after a full disk the whole part was fetched again. Test `a_failed_write_leaves_the_last_good_note`.

**Prior art.** `huggingface_hub`'s `http_get` goes on with a Range request and counts retries
afresh after any data; llama.cpp keeps the server's ETag beside the partial file; HTTP has `If-Range`
(RFC 9110 § 13.1.5) for the same question; aria2 its control file. None checks the bytes, since each has the
file's hash to hold them to at the end.

**Also.** Only `206` is taken: a server that ignores the range answers `200` with the file from
its first byte. Bytes past what was asked for are dropped. Tests: `shards::going_on`
(a server that ends the line on cue), `a_restart_keeps_the_download_it_interrupted`.

**Through a node** (2026-12-27, a fresh private node): Qwen2.5-7B's official Q4_K_M upload, two files of
3.99 and 0.69 GB. Killed with `kill -9` at 201,358,922 bytes of its first part and started again, it asked
for the rest from that byte (`already_here=201358922`); all eight parts landed, one of them cut across the
two files, and the model answered a question correctly.

**Silence does not end a download from above.** `HF_DOWNLOAD_CLIENT`'s read timeout (120 s, the wait for an answer
included) ends a silent LINE, and the part goes on from there. A second watchdog sat over it
(`admin_hf::progress`, 120 s without a new byte) and set the user's cancel flag, which throws the kept bytes away. It
read as a stall what was work: the 12.5 GB part a Qwen4 file opens with took two minutes to be read back and
compared on a slow disk, and the 40 parts behind it were dropped as "Cancelled by user" (2026-12-27). A kept
partial of that size read again, or a wait HuggingFace asks for (up to 600 s), would have ended the same way. It is gone: only a
person or a stopping node cancels. Test `a_download_that_checks_a_large_part_is_not_cancelled_for_its_silence`.

## A key derived while ANSWERING an exchange waits until the peer proves it has it

A rekey is two messages and the second can be lost, so a responder that installs
before answering can be left holding a key the initiator never saw — one
direction dead, neither end able to notice. `accept_ephemeral_exchange` parks it
in `unconfirmed` and keeps sealing with the key both ends still agree on; `open`
promotes it, carrying its replay window, on the first message that opens under
it. The initiator seals `SESSION_CONFIRM_MARKER` as it installs —
`complete_ephemeral_session` RETURNS those bytes, so the seal and the install
cannot come apart — and ordinary traffic confirms just as well.

**Gated on `features::SESSION_KEY_CONFIRM`**: a peer that cannot confirm is
answered the old way, or the failure is only mirrored. Answering an exchange also
drops our own outstanding initiation, so two crossing rotations cannot leave each
end sealing with a key the other holds only as superseded. WireGuard's rule, for
the same reason.

→ `docs/invariants/network.md`

## A tensor forward is acknowledged on receipt; a result is always its own request (2026-08-21)

`requests.rs` answers an inbound `LayerForward` with `SwarmResponse::Ack` the
moment it decodes; `tensors::handle_send_tensor_result` always sends the result
via `send_tensor_result_as_request`. There is no held `ResponseChannel` any
more — the "single substream per token" path and its map are gone.

Why: with the request held open until the result was ready, a coordinator
could not tell "computing" from "never received it", and a forward that landed
on a peer that had gone quiet cost the WHOLE segment deadline (300 s, twice in
one request on the live swarm). Now the serving node advertises
`features::FORWARD_ACK`; the coordinator's stale sweep fails an unacknowledged
forward to such a peer at `forward_ack_deadline_secs` (RTT-scaled, 10-90 s) so
the pipeline fails over in seconds. **The compute deadline stays with the
pipeline** — the sweep never reaps a slow answer, only a missing receipt; the
comment at the sweep recounts how an earlier reaper synthesised timeouts for
exactly the slow peers the measured deadlines were built for.

Rules: do not gate the fast-fail on anything but the peer's `FORWARD_ACK` bit
(an older server answers only with the result, which may take minutes); the
ACK must be sent BEFORE any work, from the network manager, so no dispatch
path can forget it; and both halves are compatible with older peers in both
directions — an old coordinator accepts an ACK response and a result arriving
as a request, an old server is never held to the ACK deadline. This also
retired the chain-specific addressing branches from earlier the same day
(gotcha #354): one rule now covers chained and unchained results.

**A result says how long its node held the forward** (2026-11-01, #388). The receipt ACK splits a
round trip into the way out and everything after, but on a far uplink the answer's own queue sits
after the receipt — in quinn's send buffer, which a small receipt passes (`send_fairness`) — so a
coordinator could not tell a far that was slow on its own from a link that queued. Swift (Kumar et
al., SIGCOMM 2020 § 3.2) has the receiver echo its own time; QUIC's `ack_delay` (RFC 9002 § 5.3)
is the same idea for a held ACK. Here `LayerResult::served_us` (trailer `0x0A`, after `0x09`) is the
time from the network task's decode of the forward to the answer reaching the transport:
dispatch, the stream's turn, the worker and the queue back are the far's; the transport's buffer
and the wire are the link's, so a queue on the far's own uplink still reads as the link's, which is
what the guard narrows for. Only `network/manager/served_time.rs` stamps it, and only
`dsd_flow::believed_served_ms` reads it.

The security review (Mythos, 2026-11-01) found nothing above LOW, and three changes came of it:

1. **Kept per sending peer.** The first design kept one table of arrivals for every peer; a peer
   sending forwards it never meant to see answered could push another coordinator's arrivals out,
   and that coordinator's guard would read whole delays. Each peer now has a share of two
   generations of 64, at most 512 peers, the stalest forgotten past that — keyed by the PeerId
   libp2p authenticated, never an address (gotcha #888). An answer reads the share of the peer it
   goes to, so a chain hop's answer, which goes to a coordinator that did not send its forward,
   carries no time — a chain reads whole delays.
2. **Rounded to the millisecond.** The guard reads milliseconds; microseconds would show a peer
   this computer's other work to the microsecond.
3. **A far cut is never kept.** A far cut (half the window, undone unless the far's queue falls)
   was persisted for the next reply as if the link had been cut; `FlowGuard::to_keep` keeps the
   link window alone.

Left as they were: a forward that arrived by relay is not stamped (its answer carries no time, the
guard reads whole delays — a gap, not a hazard); a result's integrity is the transport's, as every
other trailer's (a result is not sealed end to end); and a result carrying an error (`finish_reason`)
skips its trailers, served time included.

**How the far computer served the forward rides beside it (2026-11-13, `HOW_SERVED`, `0x0C`).**
Real-link tests run on other people's computers, whose logs nobody here can read, and #449 (a run
served from a copy already loaded) was invisible from the coordinator: a slice read as a fast
first forward, a reload as a slow one, with nothing to tell them apart (the 11-13 diagnosability
sweep). The prior art is W3C `Server-Timing`: the server names its own parts of the response
time, so the client splits server from network without the server's log. The answer now carries
`LayerResult::how_served` — `LayersFrom` (`loaded`: this run was resident as itself; `copy`: a
view of a longer loaded run; `disk`: read now), the model process's `load_us`
(`model_worker::load_for_a_forward`, timing `ensure_model_loaded`) and the daemon's `worker_us`
(from taking the forward up to the model process's answer: a stream's turn, the process's queue,
the load and the work). With `served_us` that splits a forward's wait into link (`elapsed −
served`), the node's network side (`served − worker`), and its queue and work (`worker − load`).
What a change must keep:
1. **Sent by `served_us`'s rule, on both ways an answer leaves** — only to the peer that sent the
   forward (a chained tail's report would be read as the run's head's), only where it advertises
   `HOW_SERVED`, after `0x0B` so an older decoder has stopped, and rounded to the millisecond like
   the served time. **`served_time::tell_the_recipient`** is the one rule, asked by the
   request-response answer (`handle_send_tensor_result`) AND a persistent pipeline stream's frame
   (`pipeline_stream::handle_inbound_stream`, which every node arms whatever its own setting): the
   stream's frame first left with the model process's report unrounded and to a coordinator that
   never advertised it (security review 2026-11-13). Guard:
   `both_ways_an_answer_leaves_ask_the_one_rule`.
2. **The peer's word, for the log only** — `DIAG: segment result received` (`served_ms`,
   `link_ms`, `layers_from`, `load_ms`, `worker_ms`) and the request line (`segN_from`,
   `segN_load_ms`, the prompt pass and the steps' medians apart); nothing prices or routes on it.
3. **An unknown layers code is no report**, read past (a later build may add one), never one of
   ours. Tests: `how_a_segment_served_rides_after_every_older_trailer`,
   `a_forward_reports_whether_its_layers_came_from_a_loaded_copy`,
   `a_segments_prompt_and_steps_are_reported_apart`.
4. **A disk read names WHY, only to a recipient that reads it** (2026-11-14, `HOW_SERVED_WHY`,
   bit 44, FUTURE_WORK #3 (j8)). On the real link the far end read a split's run from disk
   (868 ms, 11-13) right after its whole copy had served two hand-offs, and "disk" could not say
   whether its model process was new, had had its copy unloaded, or held a covering copy that did
   not serve the run — three different causes in three different subsystems, none readable from
   here. Kubernetes' kubelet is the shape taken: an image pull says `Pulling` or "already present
   on machine", a restart its reason (`OOMKilled`) beside its count. Codes 4-7 (`DiskFirst`,
   `DiskAgain`, `DiskBesideCover`, `DiskBesideOthers`), from what the model process held just
   before the load (`model_worker::WhatWasHeld`; "loaded before" is the process-wide
   `LOADED_A_RANGE`, a worker serving one model). **A recipient without the bit is told a plain
   `Disk`** (`LayersFrom::without_reason`, inside `tell_the_recipient`): an older coordinator reads
   an unknown code as no report and would lose the timings with it. Test
   `why_a_read_was_from_disk_goes_only_to_a_recipient_that_reads_it`.

From the rules file (moved 2026-11-29):

**A result says how long its node held the forward** (`LayerResult::served_us`, `0x0A`, after `0x09`; #388): `network::manager::served_time::ServedSince` stamps arrival at decode, per SENDING peer (authenticated PeerId, never an address, #888); only the forward's sender is told, to the millisecond, and only if it advertises `features::SERVED_TIME` (bit 36). The far's number: read only through `dsd_flow::believed_served_ms`. **And how it served it** (`LayerResult::how_served`, `0x0C` after `0x0B`, `features::HOW_SERVED` bit 43): `LayersFrom` (loaded / a copy's view, #449 / disk; the WHY only to `features::HOW_SERVED_WHY`, bit 44, else `LayersFrom::without_reason`) plus `worker_us`; `served_time::tell_the_recipient` is the ONE rule both ways an answer leaves. Logged, never priced.

## A chain hop tells its coordinator its own time, once a reply (2026-11-12, FUTURE_WORK #427)

A coordinator times a chained split only end to end. A middle hop hands its output to the next hop,
and the tail answers a coordinator that did not send it the forward, so `LayerResult::served_us`
(keyed by the peer that SENT the forward, § above) never reaches a coordinator from a chain hop.
Every hop of a chain was priced from its stated speed or from prompt passes, which carry none of a
visit's fixed cost: on 11-09's live chain (here → Denmark → Proxmox → Denmark → here, Gemma 4 31B)
545 ms predicted a pass against ~600 measured.

**The shape, after OpenTelemetry**: each service exports its own finished span straight to the
collector, never through the next service. Here each hop notes its held time per decode step
(`network/manager/hop_timings.rs::HopHeld`) and answers the coordinator's own `CancelInference`,
sent once a reply to every peer of the request (`release_request_on_peers`), with one
`SwarmMessage::HopTimings { request_id, layers, steps, median_held_us }`. **Rejected: P4 INT's
hop-by-hop metadata stack** carried on the forward. Every hop re-seals the forward for the next, so
a later hop could rewrite an earlier hop's entry; INT's spec leaves the stack unauthenticated, and
per-entry signatures would cost 64 bytes and a verify per hop per pass.

**What "held" is**: from the forward's arrival stamp (`ServedSince`, keyed by the authenticated
predecessor, taken before the inbound seal is opened) to the moment the hop starts its onward send,
or its answer to a coordinator that did not send it the forward — `layer_forward.rs` sends
`NetworkCommand::NoteHeldAsHop` just before each. It holds the inbound open, the dispatch, the wait
for the stream's turn, the worker and the queue back; the onward seal (~50-200 µs, off the loop)
comes after it. One-position decode steps only (`process_pool::forward_is_one_decode_step`, the
rule `OwnDecodeSpeed` uses). An unchained forward names no requester (`requester_of`), so nothing is
noted and `served_us` keeps its contract.

Rules a change must keep:

- **Gated at the sender** on `features::HOP_TIMINGS` (bit 40): a hop reports only to a connected
  coordinator advertising it. An older hop sends nothing and is priced as before; an older
  coordinator is never sent one.
- **Taken once, by the coordinator the FIRST step named**, and only in answer to that node's own
  authenticated `CancelInference`. A forward naming another coordinator, width or sending peer for
  the same request id spoils the record rather than redirect it. A forged `requester_node_id` is only
  ever recorded: the named node must itself cancel that id.
- **Not relay-eligible**: `HopTimings` is not in `relay::is_relay_eligible`, so an envelope carrying
  one is refused before dispatch. The dispatch arm's `MessageTransport::Direct` check excludes
  gossip only — `dispatch_authenticated_as` stamps every point-to-point message Direct, relayed
  inners included.
- **Bounded**: 256 requests, 512 steps each, forgotten 30 min after their last step, and each sending
  peer its own share of 64, so a peer minting request ids pushes out only its own records
  (`ServedSince`'s per-peer share; Bitcoin Core evicts from the largest netgroup the same way).
- What a report may move on the coordinator is in `scheduling.md` § "A chain hop's own report prices it".

**Security review (Mythos, 2026-11-12): nothing above LOW.**

1. LOW, fixed — the first build kept one table for every peer: any connected peer could evict a
   coordinator's honest records with 256 forwards under fresh ids (one admitted decode forward
   each). Now the per-peer share above; `a_flooding_peer_pushes_out_only_its_own` is red without it.
2. LOW, left — a predecessor that knows a request id can queue extra one-position forwards at its
   successor and RAISE that hop's held time. It can only price the hop slower, bounded by a round's
   own time and floored at the stated speed, and a predecessor already controls that hop's share of
   the end-to-end time: no new power.
3. INFO, fixed — "believed only direct" overstated the guard (the third rule above); the wording
   was corrected in five places.
4. INFO, left — a report's `steps` is the hop's word, checked only against `LEAST_STEPS` (4). It
   gates and is logged, never weights; hold it to the reply's round count if it ever weights.
5. INFO — one `try_send` per inbound cancel; a full channel loses only a report.

From the rules file (moved 2026-11-29):

Each hop notes its held time — arrival (`ServedSince`, keyed by the predecessor) to its onward send or its answer to a coordinator that did not send it (`NetworkCommand::NoteHeldAsHop`) — for one-position decode steps, in `network::manager::hop_timings::HopHeld` (256 requests, 512 steps, 30 min), and answers the coordinator's own `CancelInference` (authenticated sender, never gossip) with `SwarmMessage::HopTimings` (its median), once, gated at the SENDER on `features::HOP_TIMINGS` (bit 40), never relayed (not `is_relay_eligible`). Each sending peer holds its own share (`MOST_REQUESTS_A_PEER`, 64). Never a list each hop appends on the forward (every hop re-seals it). Coordinator side: `arch-scheduling.md`.

## "Is this connection direct?" — `network::relay::addr_is_direct_transport`

The single answer, for BOTH layers that choose a connection. A relay-carried
connection looks different from each end: the dialer sees
`/…/p2p-circuit/p2p/<peer>`; the LISTENER sees a bare `/p2p/<peer>` — no
transport hop at all. `is_relay_circuit_addr` catches only the first form, and
the vendored request-response layer recorded NO address for inbound connections
(upstream behaviour), classifying `None` as direct. So a relay-carried inbound
connection was "direct", and — being the newest with nothing pending — it won
every send: two LAN nodes 0.7 ms apart measured 60-800 ms to each other and
forwarded every tensor through the anchor in Europe (gotcha #356, 2026-08-21;
gotcha #179 had fixed the classifier but inbound never had an address to classify).

Rules that follow: the vendored inbound handler records the send-back address
(`vendor/libp2p-request-response/src/lib.rs`, SwarmLLM patch); the manager's
`peer_direct_conns` is gated on `addr_is_direct_transport` (a real `/ip4`,
`/ip6` or `/dns*` hop AND no circuit), not on the circuit check alone. Any new
"prefer direct" logic uses the same predicate. `latency_ms` in the peer
registry is measured over whichever connection the rr layer picks, so a wrong
pick here is not a cosmetic error — it is added to every number routing uses.

The loop-stall tripwire in `NetworkManager::run` (per-arm, ≥100 ms → `DIAG:
network event loop stalled`) exists because this investigation's first
hypothesis was the loop; a shadow node cleared it in four minutes. Keep it.

From the rules file (moved 2026-11-29):

**`network::relay::addr_is_direct_transport`** is the single answer, for both layers that choose a connection: a real `/ip4`, `/ip6` or `/dns*` hop AND no circuit. `is_relay_circuit_addr` alone misses the listener's view; the vendored request-response inbound handler records the send-back address. `peer_direct_conns` is gated on it; any new "prefer direct" logic uses it (gotchas #356, #179). Keep the loop-stall tripwire in `NetworkManager::run`.

## Centralised Wire-Format Helpers

These helpers exist as the single source of truth for invariants that
silently break at the wire if duplicated:

- **`network::protocol::build_layer_forward_aad`** — encryption AAD
  bytes for `LayerForward` envelopes. ⚠ **A new trailer is NOT a no-op for an
  older peer.** Decoders reconstruct the AAD from the trailers they PARSED, so
  one they do not know makes every encrypted forward fail to open — every
  optional trailer must be feature-gated at the sender, not merely "ignored" at
  the receiver. `0x08` (the decoded-so-far ids) is the worked example. Both encrypt
  (`network/manager/tensors.rs`, `network/pipeline_stream.rs`) and
  decrypt (`decode_layer_forward_encrypted`) MUST go through it.
  Adding a new authenticated field to `LayerForward` means extending
  this helper, not appending bytes on the encrypt side. **Every optional
  trailer the wire carries must be bound here**, and `tp_meta` (0x02) was not
  until 2026-09-14 — it decides which SLICE of a tensor-parallel layer the
  receiver computes (`tp_rank`/`tp_size` key the worker's SplitModel cache and
  drive `pre_split_for_tp`), rides in cleartext after the sealed payload, and a
  RELAY node forwarding tensor payloads for others is a legitimate endpoint that
  can flip it. The failure is a silently WRONG AllReduce contribution, not a
  rejected request. Extending the AAD only affects forwards that carry the
  trailer, which is the compatibility argument each bump rests on.
  ⚠ **A trailer a receiver CLAMPS is clamped AFTER the AAD is rebuilt**, from the
  bytes as sent — `0x0A`, the caller's sampling (gated on `FORWARD_SAMPLING`,
  → `docs/invariants/network.md` § "The caller's sampling reaches a remote
  sampler"), is the worked example; clamping first fails the seal for any
  out-of-range value and reads as a key problem. Post-R100,
  the helper covers the cleartext header AND the spec/kv-truncate
  trailer fields; the decoder reconstructs AAD via the helper after
  parsing trailers (since trailer bytes don't appear contiguously
  on the wire — sealed payload sits between header and trailers).
  Post-R139, also covers the chunk-meta trailer (0x05) so chunked
  STREAM frames can't be reordered / truncated / substituted across
  transfers without Poly1305 rejection.
- **`network::pipeline_stream::chunk_layer_forward`** (R139) — splits
  a `LayerForward` at byte-offset boundaries into K chunks for
  STREAM-style chunked send. Returns the input verbatim wrapped in a
  single-element Vec when `activations.len() ≤ chunk_size_bytes`
  (single-chunk implicit fallthrough — no chunk_meta on the wire).
  Sender call sites that opt into chunked send MUST go through this
  helper rather than re-implementing the split; the chunk_meta
  values it sets are the contract the receiver's
  `try_assemble_chunked_forward` and `build_layer_forward_aad` both
  rely on.
- **`SharedState::resolve_pending_layer_result`** — the ONLY way to deliver a
  `LayerResult` into `pending_layer_results`. Never `remove(&request_id)` +
  `tx.send(...)` from a network path. The map is keyed by `request_id`, but a
  request that has failed over has TWO forwards outstanding: the abandoned one
  and the standby's. Resolving by id alone lets the abandoned forward's late
  error (from `fail_tensor_forward`, `fail_pending_forward`, or the
  stale-forward sweep) consume the standby's waiter — which then discards the
  standby's genuine result and surfaces the empty payload downstream as
  `Internal: Tensor bytes too short`. Observed live 2026-08-01: a request that
  would have completed in ~10s via failover failed after 181s (gotcha #229).
  Waiters record the node they expect in `PendingLayerResult::awaiting`; the
  helper checks and takes in one atomic `remove_if`. A bare `remove` is only
  legitimate for owner-side cleanup — a coordinator dropping its OWN waiter on
  an error path, or the health monitor's stale sweep.
- **`daemon::dispatch::timestamp_fresh_one_sided`** — generic
  one-sided staleness check (R94). Time units must be consistent
  across `ts`/`now`/`max_age`/`skew`. Use directly for any new
  timestamp gate; gossip and pre-signed-message helpers below are
  thin wrappers around it.
- **`daemon::dispatch::gossip_timestamp_fresh`** — private `u64`-ms
  wrapper used inside `daemon/dispatch/mod.rs` itself for the four
  inbound gossip handlers (`RegionShardSummary`, `ModelDemandGossip`,
  `WishlistAnnouncement`, `PoolModelAvailability`). The
  `network::manager::events.rs` GossipSub pre-filter uses
  `timestamp_fresh_one_sided` directly via an inline closure — both
  sites share the same one-sided invariant, but via the underlying
  primitive rather than this wrapper.
- **`credit::ledger::check_signed_freshness`** — one-sided staleness
  check for `chrono::DateTime<Utc>`-typed signed messages (balance
  reports, credit transactions, pool removals). Constants
  `CLOCK_SKEW_TOLERANCE_SECS` / `BALANCE_REPORT_MAX_AGE_SECS` are
  `pub(crate)` so all callers share the same window (gotcha #32). R94
  routed `pool/manager::handle_inbound_removal` through here.
- **`pipeline::pack_verify_tokens_to_le_bytes`** (R93) — packs `&[u32]`
  speculative-verify tokens as i64-LE bytes for the worker's
  multi-token decode branch. Shared by `speculative.rs::send_verify_batch`
  and `dsd.rs::forward_verify_through_segments`.
- **`pipeline::build_spec_verify_forward`** (R93) — constructs the
  18-field `LayerForward` envelope for spec verify (R139 added the
  18th field, `chunk_meta`). Adding a new field
  to `LayerForward` extends this helper, not the call sites.
- **`pipeline::build_kv_truncate_forward`** (R95) — sibling helper
  for stop-sequence KV-truncate signals (empty activations,
  `spec_logits_requested: false`).
- **`pipeline::register_pending_layer_result`** (R93) — cap-check +
  oneshot insert + `PendingLayerResultGuard` RAII (gotcha #45). Used
  by speculative prefill, speculative verify, and DSD verify;
  `distributed.rs` keeps two inline call sites that need `&mut self`
  or skip the cap during failover.
- **`storage::Database::with_write_table`** (R96) — opens a write
  transaction, runs a closure on the data table, commits on `Ok` or
  rolls back on `Err`. Used by `put_json`, `insert_raw`, `remove`,
  `clear_tree`, `replace_tree`. Read-side dedup deferred (lifetime
  constraints on `ReadOnlyTable`).
- **`swarmllm_types::ShardResponse::empty()`** (R97) — canonical
  empty/error response for refused requests, queue-full rejections,
  and disk read/seek/open failures. 8+ rejection sites across
  `network/manager/{requests,shard_transfer}` go through it.
- **`swarmllm_types::LayerResult::error(request_id, reason)`** (R106)
  — canonical empty/error LayerResult for failed pipeline forwards.
  Five rejection sites (`network/manager/{tensors,requests,mod}.rs`,
  `network/pipeline_stream.rs`, `daemon/dispatch/layer_forward.rs`)
  go through it. Adding a new field to `LayerResult` only requires
  updating this constructor — mirrors `ShardResponse::empty()`.
- **`network/manager/connections::try_enqueue_redial`** (R97) —
  dedup + cap + push for `pending_redial`. Used by both the
  active-pipeline and unregistered-peer reconnect paths.
- **`responses::types::raw_tool_kind_or_unknown`** (R93) — extracts
  the `type` field from a `ToolDef::Raw` JSON value with `<unknown>`
  fallback. Used by both Chat and Anthropic `translate_tools` error
  arms.
- **`cli::bail_if_no_api_key` / `cli::exit_daemon_unreachable`** (R96)
  — the canonical "daemon not running" / "daemon unreachable"
  messages. Used by `cli::{bench, chat, peers, status}`.
- **`model::auto_manage::spawn_check_and_load`** — canonical
  "shard landed → reload model → refresh dashboard" spawn. Always
  performs the three steps together: compute_vram_budget →
  check_and_load_model → signal_dashboard(ModelsChanged). Used by
  `api/admin_models/shards.rs::delete_shard`,
  `network/manager/requests.rs` shard-download landing, and
  `model/acquisition.rs::register_model`. New paths that complete a
  shard or shard-set acquisition MUST go through this helper rather
  than open-coding the three-step sequence.
- **`pool::invite::{encode_invite_code, decode_invite_code}`** (R140) —
  canonical `swarmpool://` v2 invite code codec. Encode JSON-serializes
  `InviteCodePayload` → ChaCha20-Poly1305 seals with a random embedded
  key → base64url; decode reverses with version + expiry + token-length
  validation. The decoder normalizes ANY user-pasted error to
  `SwarmError::Validation` (clean UX message) rather than `Internal` —
  the most likely failure cause is a truncated/mistyped paste, not a
  daemon bug. New entry points that accept v2 codes (CLI, MCP tool, web
  API) MUST go through `decode_invite_code` rather than parsing the
  blob manually. Adding a field to `InviteCodePayload` requires bumping
  `INVITE_VERSION` AND updating the decoder's mismatch error to point
  users at a daemon upgrade. `pool::invite::looks_like_v2` is the
  prefix-sniff helper used by API + frontend to route between v2 and
  the legacy 8-char path.

From the rules file (moved 2026-11-29):

- **`pool::invite::{encode_invite_code, decode_invite_code}`** — the `swarmpool://` v2 codec (`looks_like_v2` routes it from the legacy path); **`pool::invite::addresses_for_invite`** is what a code carries: the outbound route's own address (`outbound_addresses`) + internet-reachable ones, never a Docker bridge or an overlay off the default route; a CGNAT route (a Tailscale exit node) keeps the private LAN too.

## Gossip says what CHANGED, to everyone — and what one peer lacks, to that peer

Three rules, all paid for on 2026-09-21 by measuring a node that held no models
and served nothing while spending ~2.6 Mbit/s.

- **Publish on CHANGE, never per item per tick.** `broadcast_region_summary`
  emitted one message per known model plus one per `(model, region)` demand
  entry every 30 s, unconditionally. `swarm/regions` carried **87 messages a
  second inbound at 557 bytes each** — a message-RATE problem, which no payload
  shrink would have touched. Change-gate on a digest of what is being
  ASSERTED, and **exclude any timestamp**: fold the clock in and every message
  reads as changed, so the gate suppresses nothing while looking right in
  review.
- **Gossip only what this node MEASURED.** `region_demand` is written by the
  inbound `ModelDemandGossip` handler, so publishing from it re-originated the
  whole swarm's demand table under our own id every 30 s, refreshing timestamps
  that should have been ageing out. `local_region_demand` is the measured half
  and the only one that may be published; the two have different key types, so
  the wrong one no longer compiles at the publish site. Guard:
  `the_demand_we_gossip_is_the_demand_we_measured`. **GossipSub already carries
  the originator's message to every node — re-originating is not what makes it
  travel.**
- **And of what it measured, only work done FOR PEERS** (2026-11-01, #389
  (a)). `local_region_demand` was the EMA of `model_request_counts`, which the
  router bumps for EVERY request it takes, the owner's own included, and the
  monitor published it as `ModelDemandGossip { model_id, decayed_rate,
  publisher }` under this node's id every 30 s: on a computer one person uses,
  that was the model they were using, to about ten minutes, sent to every
  peer. The wishlist announcement leaked the same fact through its score's
  regional-demand term (up to 25 of 100). Now the gossiped half reads
  `models.requests_served_for_peers`, written only by
  `SharedState::note_request_served_for_a_peer` — a whole-model hand-off and a
  split led for a peer (`dispatch::remote_generate`), and the first forward of
  a peer's request through a segment here (`dispatch::layer_forward`), whose
  asker is found by `reply_target`'s rule (`layer_forward::requester_of`): the
  coordinator a chained forward names, else the AUTHENTICATED sender. Read
  from the claim alone, an unchained split — the ordinary one, which names
  nobody, since its sender asked — exempted no one, and the owner's own pool
  device's splits were gossiped as a peer's demand (pre-release review of
  v0.3.267, before any release carried it; test
  `an_unchained_forward_was_asked_by_its_sender`) — and
  the announcement carries `WishlistEntry::announced_score`, the score without
  that term, ranked and capped by it. The owner's requests still reach
  `region_demand`, this node's own view, where they hold the owner's copies
  and the replica target. What stays visible: the capability lists the layers
  a node has LOADED, so a model kept loaded for its owner shows either way —
  why this was P2, not P1. Tests:
  `the_owners_requests_are_never_gossiped_and_a_peers_are`,
  `the_announced_score_leaves_out_the_demand_the_owner_filed`.
- **A newcomer is caught up POINT TO POINT.** Gossip cannot be addressed to one
  peer, so answering "someone new connected" with a topic-wide re-announce made
  one join cost every node a full copy of every manifest: inbound on
  `swarm/models` went **98.8 → 398.3 KB/s** after a single node joined, and
  peers reconnect about 7 times an hour on an 8-peer node, roughly doubling the
  rate of full rounds. `NetworkCommand::SendDirectMessage`
  carries any `SwarmMessage` over request_response and the receiver dispatches
  it exactly as a gossiped one, so this needs no new variant and no feature
  bit. The periodic full round stays as the bound on a catch-up that failed.
  **Our capability goes to a newcomer the moment it is identified**
  (`identify.rs`, from `state.local_capability`), not on the manifest tick: a
  peer with no capability is unbounded on every routing rung, and one was handed
  a whole 14B 0.7 s after connecting (#120). Measured: 0.2-10 ms after
  "Peer connected" between two nodes with it, ~5 s from peers without.
  BitTorrent draws the same line: BEP 3's bitfield goes to the peer that
  connected, and only per-piece `have` deltas go to everyone.
  **So does the list of parts we hold — our bitfield, literally** (2026-10-27,
  FUTURE_WORK #359). Until then the parts had NO catch-up: the manifests and the
  capability went point to point, the `ShardAnnounce` only on a change and on the
  full round (`FULL_REANNOUNCE_EVERY_TICKS`, ~5 min at ≤ 10 peers), while a
  comment over that constant said a newcomer was "sent our picture directly".
  The planner routes only to a connected peer it holds part records for, so a
  node that had just started — or a peer that had just come back, whose records
  had gone with it — planned splits without that peer for up to ~5 minutes; each
  request sent its own DHT query and gave up after the 1.5 s wait. Measured on
  the live node with Llama 3.3 70B pinned to this node + the Melbourne holder
  (430 ms): refused 4 min after a restart (the peer connected 1 s after "ready")
  and 6 s after the peer reconnected; in both the first plan had no record of
  the peer and the second, ~2.5 s later, records for all but layers 37, 42, 46
  and 69 of its 28-80 — the DHT's per-shard answers land piecemeal. The next ask
  ran. Now each health round keeps the announcement it built, gossiped or not
  (`ModelMgmt::own_shard_announce`, written only by `shard_announce_round`), and
  the identify handler sends it beside the capability. Nothing new is told: every
  part held is already a DHT provider record anyone can read. Petals makes the
  same call from the other side — a client waits for its first complete lookup
  before routing, and a missing block triggers a refresh (`sequence_manager.py`,
  `update_period` 60 s). A/B `SWARMLLM_HOLDINGS_CATCH_UP=0`. Test:
  `the_parts_list_a_newcomer_is_sent_is_this_rounds`.
- **What the swarm just HEARD is not repeated** (RFC 6206, Trickle, *k* = 1).
  Every holder re-announced its manifests on its own full round, so a model
  held by *k* nodes went out *k* times per round — **87% of an idle node's
  received gossip** (2026-09-23), none of it news. `state.models.manifest_heard`
  holds every `(model, hash)` the whole swarm was gossiped in the window;
  `broadcast_manifests` stays quiet about that exact hash for
  `MANIFEST_QUIET_WINDOW`. ⚠ **Only a GOSSIPED arrival counts** — a point-to-point
  catch-up reached one node, and counting it lets reconnects silence every
  holder. `AuthenticatedMessage.transport` is required for that reason, and
  `note_manifest_heard` ignores `Direct`. ⚠ Record only AFTER verification, and
  never suppress a DIFFERENT hash — a disagreement is information. ⚠ **Keyed
  by VERSION**: remembering only the last hash per model let two disagreeing
  versions (#61) un-hear each other, and ~90% of manifest gossip was holders
  of 9 disputed models re-announcing every round (2026-09-25). Each version
  now goes out once per window, swarm-wide.
- **What one peer lacks is pulled, not pushed** (#91 (2), 2026-10-17): a peer
  advertising `features::MANIFEST_DIGESTS` is told the versions and pulls only
  what it lacks — § "Announce, then pull" below.
- **A figure that changes on a tick is sent on the tick, and its receiver
  weighs by TIME** (#91 (2m), 2026-11-19). A computer's demand rate changes
  only at its 10-minute decay tick, yet went on gossip every 30 s round while
  above 0.01 — ~4.7 h and ~560 messages per computer and model after ONE
  request; on 2026-11-18 (v0.3.299, idle, 6 peers) `swarm/regions` was 4.6 of
  10.3 MB/h received, all `ModelDemandGossip`, ~42 a minute. Now
  `health::monitor::demand_send_due`: a model goes when new, moved ≥ 10% or
  10 min since (`DEMAND_REPEAT_AFTER`); A/B `SWARMLLM_DEMAND_SEND=every-round`.
  ⚠ **The receiver's averaging time was the cadence**: `0.8 old + 0.2 new` per
  delivered message is τ ≈ 134 s at 30 s and would have been ~45 min at 10 min,
  and a blend per message is a region's MEAN only while its publishers'
  messages interleave densely — sparse ones swing the figure to whoever spoke
  last. `SharedState::note_region_demand_heard` (`daemon/state/demand_heard.rs`)
  keeps each publisher's latest rate per (model, region) (8 a key, fresh 25 min)
  and blends their mean with weight `1 − 0.8^(Δt/30 s)` — 0.2 at the old
  cadence, so a computer one release behind reads as before. Prior art: the
  irregular-interval EMA (Polars `ewm_mean_by`, Vector `TimeEwma`), Cassandra's
  per-endpoint gossip state. Test `ten_minutes_of_demand_reach_the_same_figure_whatever_the_cadence`
  (red at a per-message weight: 0.80 against 3.95). An older RECEIVER blends a
  new sender's sparse messages per message (τ ~45 min) until it updates —
  minutes, by auto-update.

From the rules file (moved 2026-11-29):

Publish on CHANGE, never per item per tick — gate on a digest of what is ASSERTED, excluding any timestamp. A figure that changes on a tick goes on the tick (demand: `health::monitor::demand_send_due` — new, moved 10%, or 10 min), and its receiver weighs by TIME, never per message (`SharedState::note_region_demand_heard`: each publisher's latest, their mean blended by elapsed time; #91 (2m)). Gossip only what this node MEASURED (`local_region_demand`) and of that only work served FOR PEERS (`SharedState::note_request_served_for_a_peer`; `announced_score`, #389 (a); `models_served` by the DAY via `auto_manage::unused::models_served`, #452) and only what a reader uses (#91); size the mesh from the PEERS the cache names (`discovery::peers_named`), not addresses (#91 (1b)).

- **Catch a newcomer up POINT TO POINT** (`NetworkCommand::SendDirectMessage`): capability AND parts list at identify time (`ModelMgmt::own_shard_announce`, #359) and our name while shown (`identity::nickname::own_record_for_a_newcomer`, #417).
- **Don't repeat what the swarm just HEARD** (`state.models.manifest_heard`, `MANIFEST_QUIET_WINDOW`, GOSSIPED arrivals by VERSION); a version heard before this node last changed its OWN is not heard (`manifest_needs_broadcast`, #224); a change this node TOOK whole from a peer's message is its sender's to announce — the changed arm skips it (`ManifestSync::taken_at`, `taken_since_we_left`), a full round's repeat never (#91 (2n)).
- **Unchanged capability and parts list repeat at a doubling wait** — 5, 10, 20, 40 min (`health::monitor::QuietRepeat`, Trickle; no gap passes a third of the 50 min `STALE_HOLDER_AFTER`; A/B `SWARMLLM_QUIET_REPEAT=fixed`, #91).
- **A capability lists no parts** (#91 (2j), below); a v0.3.297/.298 sender's list is COUNTED against `MAX_HOSTED_SHARDS_IN_CAP` (`capability_fits`) — past it a receiver drops the WHOLE capability. **A saved-prompt announce is held to what every receiver takes**: `dispatch::blocks_for_the_announce` (`MAX_BLOCKS_PER_ANNOUNCE`, the shallowest blocks kept). → § "A capability lists no more parts than every receiver takes"
- **A model whose last part went is NAMED, never left out**: `shard_announce_round` keeps it in `complete_for_models` with no parts for `RETRACTION_REPEATED_FOR` (`retracted_models`) — a connected holder's claim never ages out, so silence kept it credited on every peer (2026-11-17). → § "A model this node stopped holding is retracted by name"
- **`health::monitor::capability_news`** compares whole capabilities, carrying over only uptime, the latency hint, free RAM where its one reader (`memory_for_model_layers_mb`) would not see it, and figures inside their deadband (memory 256 MB, disk 1 GB, coordinate 5 ms, decode timing 1.5x); a new field is news by default. Liveness is `HealthPing`'s job.
- **`features::MANIFEST_DIGESTS` peers get VERSIONS (`ManifestDigest`) and pull (`ManifestPull`) what they lack**, at catch-up and every `MANIFEST_QUIET_WINDOW` (`health::monitor::send_manifest_digest`; `daemon::state::manifest_sync`, #91 (2)). A new connection is a new catch-up (BEP 3): `ManifestSync::note_new_connection`, told again when its capability arrives (`note_capability_heard` → `want_catch_up` → `catch_up_new_connections`; `ANSWER_AGAIN_AFTER`). The gossiped repeat waits `MANIFEST_QUIET_WINDOW_WITH_DIGESTS` (24 h) only while EVERY connected peer takes digests; neither digest message goes on gossip.

## A capability lists no more parts than every receiver takes (2026-11-17)

**What happened.** A receiver refuses a WHOLE `NodeCapabilityUpdate` whose `hosted_shards` passes
`MAX_HOSTED_SHARDS_IN_CAP` (1,024) — `dispatch::capability_fits`, a memory bound from 2026-05 — and logs a WARN on its
side only. The sender never cut its list to it: `HealthMonitor::broadcast_capabilities` put every held part in. A
computer holding more than 1,024 parts (about 570 GB at this node's mix, 0.56 GB a part; a large model's parts hold whole layers and run bigger) would have had every capability refused
by every peer — its release, features, room, loaded layers and coordinates unknown, or frozen at the last one taken —
and could not see why. Nobody had crossed it: found 2026-11-17 reading peers' capabilities for #91, two of them (AU,
Italy) at 535 and 543 parts, half way, with storage on automatic by default.

**The rule.** `dispatch::parts_for_the_capability` holds the capability's copy to the one constant the receiver
checks (`MAX_HOSTED_SHARDS_IN_CAP`, now module-level). Every model keeps a part first — most readers of a peer's
list ask whether it holds ANY part of a model (`resolver`, `reject_if_unknown_model_at`, `auto_manage::unused`'s
`in_its_parts`, `status`) — then each model's next part in turn, ordered by model id and part number so the same
holdings give the same list (`capability_news` would read a reordering as news). Within the bound the list is sent as
it is. The full list still reaches peers in the parts list (`ShardAnnounce`, in pieces). Prior art: a sender holds a
variable list to the receiver's bound rather than having the whole message refused (gossipsub refuses a publish past
`max_transmit_size`; IPFS Bitswap splits a wantlist by message size). Test
`a_computer_holding_more_parts_than_a_capability_lists_is_still_heard`, red (1,102 parts) without it. #91 (2j) removes
the list from the capability altogether; until then this keeps a large holder heard.

**Superseded by #91 (2j)'s second release** (shipped in v0.3.299, 2026-11-18): a capability sends no parts
(`types::PartsNotListed`, § "A peer's parts are read from its parts lists"), so `parts_for_the_capability` and its test
went. The receiver's bound stays — a v0.3.297 or v0.3.298 sender still lists up to 1,024 — now on the COUNT decoded
(`PartsNotListed::arrived`), the list itself never kept; test `a_peers_capability_parts_list_is_only_counted`.

**The same cliff on the saved-prompt announce, closed the same night.** `PrefixCacheAnnounce` is refused whole past
`MAX_BLOCKS_PER_ANNOUNCE` (1,024) and carries every saved prompt's blocks for the model (up to 16 prompts): one
70k-token agent prompt at 64-token blocks, or sixteen of 4k, and every peer kept the last set it took. Found by
sweeping every receiver bound in dispatch for its sender (an agent's table, each row checked against the code; the
rest are cut at the sender or structurally small — wishlist 64 by a separate equal constant, pool models by a shared
one, digests and pulls TRUNCATED by the receiver, a prompt-admission ask's 16 ranges bounded by the plan).
`dispatch::blocks_for_the_announce` keeps the SHALLOWEST blocks (the chain is matched longest-prefix first, so every
saved prompt's opening stays findable — llm-d's prefix scorer and vLLM's KV events index the same chained hashes);
the loopback index keeps the whole list. Opt-in (`share_prefix_cache_with_peers`, default off). Test
`saved_prompts_past_an_announces_bound_are_announced_by_their_openings`, red (1,500 blocks) without it.

## A model this node stopped holding is retracted by name, not by silence (2026-11-17)

**What happened.** A receiver drops our parts of a model only when a `ShardAnnounce`
names the model in `complete_for_models` (the 2026-07-22 fix, before which every
retraction was a no-op). The health round named only models with a part still here
(`held_models`), so the round that lost a model's LAST part — prune giving a model
back, its folder deleted, its last part quarantined — said nothing about it, and a
round holding nothing sent nothing at all. A connected holder's first-hand claim never
ages out (`ModelRegistry::age_out_holders` skips it), so every connected peer kept
crediting us with the model until we disconnected — planning layers on parts that
were gone, and never treating the model as held by nobody (#452's "stays usable and
listed, fetched when asked" never woke). The code's own comment said the round
"actually removes the claim from peers"; it did, except for the last part. Prune,
the vanished-file check and a quarantine all lean on the round; the API delete and
the canonical heal send their own retraction and were never affected. Found
2026-11-17 by mapping the readers of `cap.hosted_shards` for #91 (2j), not in the
field — pruning v2 (live 11-16) had given nothing back here yet.

**The rule.** `health::monitor::shard_announce_round` remembers each model the last
SENT list named that is no longer held (`retracted_models`) and names it complete
with no parts in every list for `RETRACTION_REPEATED_FOR` (1 h: the change and the
5/10/20-minute repeats, so one lost gossip message does not keep the claim); a model
held again leaves the set. A node holding nothing still hands a newcomer nothing.
No wire change: receivers already read "complete, none listed" as "none held", and
`ShardAnnounce::into_pieces` places such a model in any piece. Prior art: Demers et
al., "Epidemic Algorithms for Replicated Database Maintenance" (PODC 1987) — a delete
spreads only as a death certificate kept for a while; absence from a partial update
says nothing. Tests `a_model_given_back_whole_is_retracted_on_peers` and
`the_parts_list_a_newcomer_is_sent_is_this_rounds` (its last step), both red with
the retractions left out of the list. **Run on two nodes** (`examples/split_rig.sh retract`, TinyLlama on the
processor, B's parts deleted once A had its list; 2026-11-17 ~21:15Z): the released v0.3.296 FAILED — B logged
"No longer claiming a shard", A heard nothing in 150 s — and the fixed build PASSED, A logging "Peer retracted
shards it no longer hosts … dropped=1 retained=0" 22 s after the files went.
A RESTART needs no retraction (the release review asked, 2026-11-17): the set starts empty after one, but every
peer that saw the node's last connection close already dropped ALL its claims (`remove_peer_from_all_shards`,
`network/manager/connections.rs`), so the newcomer list after the restart rebuilds them from what is held — unless the
node was in an active split with that peer, when the stale-peer sweep clears them a little later.

## A parts list longer than a receiver takes goes in pieces, each model whole (2026-11-02)

**What happened.** Every node drops a `ShardAnnounce` listing more than 512 parts
UNREAD (`MAX_SHARDS_PER_ANNOUNCE`, a memory bound in `daemon::dispatch`, warn
`ShardAnnounce exceeds shard limit — dropping`), and no sender ever split its list.
The Australian RTX 3060 node `aa3d1e66` grew past it at 07:24:43Z 11-02 (513 parts;
408 on 11-01, 565 by 13:41Z): from then on every peer ignored its whole list — 65
drops in this node's log by 13:47Z, 67 on the Proxmox box — so its 43 models read
as held by nobody. Measured on this node at 13:52Z: every other peer's announced
part count equal to what the registry credited it (91/91, 85/85, 43/43, 49/49,
50/50), `aa3d1e66` 565 announced, 2 credited (single new parts, sent alone). It
held the only copies of gemma-4-26b/31b, qwen3.6-27b/35b, qwen3.8-27b, most of
Ornith-1.5-122B and Ornith-1.5-9B's first layers — so the 11-02 "No reachable node
holds layers 0-12" for an Ornith-1.5-9B split, recorded as network state, was this.
And it moved disk: the Proxmox box, at its storage target, gave back healthy copies
(Qwen3-30B-A3B parts with 3 holders, xLAM-8B with 5) "to make room for a part the
swarm is short of" — parts `aa3d1e66` held (`holders=0 why="a part no computer
holds"`, gpt-oss-20b-q4-k-m, ornith-1.5-35b), and logged hourly that nothing could
go "without dropping a model below the number of copies the network needs".

**The fix is the sender's, so old receivers need nothing.** A receiver reads
`complete_for_models` per MESSAGE (it retracts this holder's records for a listed
model that are missing from that message), and adds every other part. So
`ShardAnnounce::into_pieces` (types crate) cuts a long list into pieces of at most
512 parts with every model's parts, build tags, complete flag and checked flag in
ONE piece; a model listed complete with no part goes with the first. Every released
receiver takes each piece as the announcement it already understands — no wire
change, no feature bit. It runs where a message LEAVES the node
(`network::manager::commands::pieces_if_too_long`, asked by the gossip publish
and the direct send), because eleven call sites build a parts list. IPFS Bitswap
sends a large want-list the same way: several messages, each saying for itself
whether it is the full list. The bound is one constant on both sides; raising it
would make a new sender's lists unreadable to every older node again.

What a change must keep: a piece never splits a model it lists complete (the
second piece would retract the first's parts — test
`every_piece_is_one_a_receiver_takes_and_together_they_say_everything` goes red with
a naive cut, "model-27 split across pieces"); every piece fits the receiver's check
(`fits_one_message`); a tag vector that is not parallel goes in no piece. DIAG
(debug) `parts list sent in pieces every receiver takes` (`parts`, `pieces`).
Verified in the field once `aa3d1e66` runs it: its credited count here equals its
announced count.

**The models named complete are bounded too (2026-11-04).** The receiver capped the
parts and `origin_checked_models` at 512 and their model ids at 256 bytes, but read
`complete_for_models` as sent — a list the other computer sized
(`architecture.md` § "A size the other computer chose is checked before it sizes
anything"), each name a pass over the message's parts and a
`retain_node_shards_for_model` call on the dispatch loop, so a gossip message of
tens of thousands of names cost that many passes. Now `fits_one_message` checks all
three lists and is what the receiver asks (`daemon::dispatch`, beside the id-length
check, which covers the third list too) — the same predicate the sender's
`pieces_if_too_long` asks, so the two ends cannot disagree on a new list. No
released sender is refused by it: every sender names complete only models it lists
parts of (the periodic re-announce, the rescan, a deletion's one model), so the
list is never longer than its parts list. `into_pieces` keeps a piece within it
too: a model named complete with no part listed (a whole retraction) goes in the
first piece with room, and in pieces of its own past that — before, every such name
went in the first piece, and a short parts list was never cut however many it
named. Bitcoin Core bounds its inventory lists the same way, at the message
(`MAX_INV_SZ`). Test `a_long_list_of_models_retracted_whole_goes_in_pieces_a_receiver_takes`.

From the rules file (moved 2026-11-29):

Every node drops a `ShardAnnounce` past **`swarmllm_types::MAX_SHARDS_PER_ANNOUNCE`** (512) unread, so a sender never sends one: **`network::manager::commands::pieces_if_too_long`** (asked by the gossip publish and the direct send, never at call sites) cuts it with **`ShardAnnounce::into_pieces`**, each model's parts, tags and flags in ONE piece. No wire change; never raise the bound. **Every list in it is bounded by ONE predicate on both sides** — `ShardAnnounce::fits_one_message`: parts, `origin_checked_models` AND `complete_for_models`; a new list joins it.


## A peer says how its model workers ended (2026-12-05, #551)

**What it replaced.** Nothing: a peer's model worker ending was invisible from every other computer. A coordinator saw
only the symptom — a request that failed or a reply that took a reload's time — and `resident` going empty, then
coming back with another card split. On 2026-12-05 Australia's RTX 3060 (`aa3d1e66`, 0.3.331) dropped its 14B within
35 s of a conversation's first reply and loaded it three more times in three turns (32, 28, 40 card layers; 37
before), and no field said whether it was stopped (idle, room, replaced) or died (crash, the system's out-of-memory
killer, the card out of memory); on 12-04 a newcomer's request died on another peer's cold load the same way.

**The rule.** A node publishes its last `MOST_WORKER_ENDS` (8) worker ends in its capability
(`NodeCapability::worker_ends`: `model_id`, `at`, `ran_secs`, `how`), oldest first. Each is recorded at the pool's one
epilogue, `ModelProcessPool::after_worker_gone_charge`, which every way out passes through (`unload_model`,
`evict_worker_where`, `evict_this_worker`, the reap); the way out is typed (`WorkerGone`), so a new one names its kind
where it is written, never by a phrase matched later. The kind is coarse on purpose — `stopped` / `exited` / `fatal` /
`lost_contact`, `unknown` for one a newer build names (`#[serde(other)]`): no exit codes, which differ on Windows,
macOS and Linux. **Shown, never planned by**: `/api/admin/peers`' `worker_ends`. **Published for a day**
(`WORKER_END_SHOWN_FOR_SECS`): kept until eight more ended, a model a computer ran once a month ago stayed named, with
when and for how long, for anyone on the gossip topic (security review 2026-12-05, low; the review's other low — a
worker crash-looping inside one 30 s tick now republishes each tick — is bounded by the tick like any changing field,
and left).

**What a change must keep.** Additive: `#[serde(default)]`, omitted when empty, no feature bit (gossip is JSON and an
older node reads past it). The list is the other computer's, so the reader bounds it at the door —
`capability_as_kept` calls `keep_worker_ends_bounded` (the newest 8, none with a model id over 256 bytes) — before any
reader sees it (`architecture.md` § "A size the other computer chose…"). The `at` stamp is the peer's clock and is
display only. A new end republishes the capability (`capability_news` compares whole capabilities); ends are rare, and
an entry never changes once written, so it adds no churn. Tests:
`worker_ends_decode_on_either_release_and_a_reader_keeps_them_bounded` (types),
`each_worker_end_is_kept_with_its_kind_the_last_eight_only`, `a_peers_worker_ends_are_kept_bounded_at_the_door` — both
fail with their line removed (checked 2026-12-05).

**Prior art.** Kubernetes keeps each container's `lastState.terminated` (`reason`: `OOMKilled` / `Error` /
`Completed`, `exitCode`, `finishedAt`) on the pod status every reader sees; Petals servers publish their state on their
DHT record. Taken: a typed reason, when, how long it ran, on the record peers already read. Not taken: the exit code.

## A peer's parts are read from its parts lists, never its capability (2026-11-18, #91 (2j))

**What it replaced.** A capability carried its node's whole parts list beside the `ShardAnnounce` that already carried
it, re-sent whole on every republish for any reason: ~3/4 of each capability (250 parts ≈ 12.8 KB of JSON; 513-535 on
two peers ≈ 28 KB), and capabilities were 467 of ~670 B/s of gossip received at steady state (FUTURE_WORK #91 (2l),
2026-11-17). Ten sites in eight files read a peer's parts from it: the peer list's count and models, the map's
region totals, the leaderboard's parts count, the "may use the swarm" count (already the larger of it and the
registry's), the forward to a pool member holding the model, the unknown-model wait, `/v1/status`'s network models,
the "nobody runs it" judgement and the model listing — whose capability half was a second writer without build tags.

**The two releases.** Release N (v0.3.298) moves every reader to the registry; release N+1 sends the list empty. No feature bit:
a computer two releases behind is disconnected (`cut_off_for`), so none still reading the list is ever sent it empty.
Prior art: Cassandra's gossiper versions each `ApplicationState` apart and a round sends only states newer than the
peer's digest (Scuttlebutt reconciliation, van Renesse et al. 2008); ours already had the parts split out.

**Why absence is "holds none", not "unknown".** The plan first carried a per-node "parts heard from" record so the two
readers where a wrong "not held" costs most — the unknown-model wait and `unused::swarm_use` — could read a missing
list as unknown. Both ask only CONNECTED computers, and a connecting computer sends its parts list straight after its
capability over the same direct path (`network/manager/identify.rs`, #359), so the gap is the two messages' flight. A
computer holding nothing sends no list at all, so the record could never be set for it: "unknown" would last for
good, and a mistyped model name would wait out every connected empty computer's 3-minute catch-up
(`manifest_sync::CATCH_UP_WITHIN`). A peer known only by gossip can have its capability before its list (both repeat
on the same ≤ 40-minute ladder); the readers that see such peers — the pool forward, the listings — skip it until its
list arrives, which a fallback and a display can afford.

**Release N+1 (shipped in v0.3.299, 2026-11-18): the list cannot be filled or read.**
`NodeCapability::hosted_shards` is a `types::PartsNotListed`: it serializes as `[]` whatever it holds, and decoding
COUNTS what a v0.3.298 sender lists (`serde::de::IgnoredAny`, nothing allocated) for `capability_fits`'s bound —
`arrived()` is its one accessor. So the wrong call is unrepresentable rather than guarded: no sender can put parts
in, no reader can take them out, and a capability re-serialized here (`HeardBeforeKnown`'s byte count, the network
manager's held catch-up) no longer carries a peer's list either. The key stays on the wire because v0.3.298's field
has no `#[serde(default)]`; ours does, so a later release may drop the key once no v0.3.298 node can connect (18
bytes; not worth an entry). Our own capability also stops being news when a part arrives or goes
(`capability_news` compares the whole serialized capability): the parts list carries that change alone — a part no
longer republishes the capability by itself, though the disk and storage figures still do past their 1 GB deadband. Tests
`a_capability_sends_no_parts_and_keeps_none_it_was_sent` (types crate) and `a_peers_capability_parts_list_is_only_counted`.

**The guard** scans production code under `src/` (test modules masked) for `.hosted_shards`, statement by statement,
allowing only `.hosted_shards.arrived()` in `daemon/dispatch/mod.rs` (`capability_fits` and its WARN) — a count read
as "holds parts" would call every peer of N+1 empty. Release N allowed `health/monitor.rs` and `.len()` in dispatch
(two log fields and `MAX_HOSTED_SHARDS_IN_CAP`). Writing it found `cfg_test_spans` taking a bodyless
`#[cfg(test)] mod tests;` as opening at the NEXT brace, masking the production item after each of seven such
declarations from every guard that reads `production_code`; `a_test_module_declared_without_a_body_masks_nothing_after_it`
pins the fix (red with it switched off).

From the rules file (moved 2026-11-29):

What a peer holds is asked of the registry its `ShardAnnounce` fills — **`ModelRegistry::holds_part_of`**, **`models_held_by`**, **`parts_credited_to`** — never its capability: `NodeCapability::hosted_shards` is a **`types::PartsNotListed`**, sent as `[]` and decoded to a COUNT only (`arrived()`, read only by `capability_fits`; the key stays because v0.3.298 requires it). Absence means "holds none": a connecting peer sends its list straight after its capability (#359), and one holding nothing sends no list. Guard: `a_peers_parts_are_read_from_its_parts_lists_never_its_capability`.

## A counter named for an outcome may only be counting the attempt

GossipSub's `sent` / `sent_bytes` count **attempts, once per recipient**:
`msg_sent` runs at the top of `send_message`, before the connected-peer lookup
and before the queue that can refuse the message. So a per-topic figure may
legitimately **exceed** `BandwidthMeter`'s total, and
`sum(topic.sent_bytes) <= out_bytes` must NOT be asserted — the GAP IS THE
SIGNAL, and it is gossip this node was asked to relay and could not.

Reported from the field 2026-09-21 (`swarm/models sent = 389 MB` on a node whose
`out_bytes` was 179 MB). `GossipMeter`'s own doc had claimed these were "the
figure that matches what leaves the interface" — **the comment reasoned about
one quantity while the counter measured another**, which is the timeouts rule's
trap in a new place.

**Both drop paths must be read; they come from different places and are
independently absent.** Queue EXPIRY raises `HandlerEvent::MessageDropped` and
increments `*_messages_dropped_per_topic`; queue FULL touches **no metric family
at all** and leaves the crate only as `gossipsub::Event::SlowPeer`. Reading only
the metrics misses the half that moves on a congested node.

⚠ **`sent_msgs` is not a publish rate** — it includes forwards times recipients.
`published_msgs` is the only field that says whether this node's own timer fires.

⚠ **Second firing of gotcha #673.** GossipSub keeps ~28 metric families; this
node parsed six, and the three that answered the question were among the
twenty-two it did not. **Before estimating the components of a total, look for
the counter you are not reading.**

## A manifest's tensor table is DERIVED data, and the shard count is its OUTPUT

The per-shard tensor table is **~92% of a manifest's bytes**, and a manifest is
86% of inbound gossip — so it is roughly **80% of all gossip traffic**. It is
also a pure function of the GGUF header and ONE integer, so a holder of the
header can rebuild it instead of being sent it. `daemon::shard_loader::derive_tensor_entries`
does; the loader uses it only as a FALLBACK, so a manifest that carries a table
is still used exactly as before.

⚠ **`manifest.shard_count` is the layout's OUTPUT (`layouts.len()`), not its
input.** The publisher passes `div_ceil(total_size, shard_size)`, and
`compute_layer_shard_layouts` can return FEWER shards than asked for — on this
node's 15 models the two differ for 5, always by one. **Feeding the recorded
count back in reproduces 10 of 15 and silently mis-places the other 5.** So the
count is SEARCHED for, and the published per-shard `size_bytes` are the oracle
that says which candidate is the publisher's.

⚠ **Do NOT "fix" the underproduction.** Its own comment claims it cannot
happen, and it does — but every shard FILE in the swarm was cut by the current
behaviour, so changing it would re-split models and make new nodes disagree
with every existing manifest. The behaviour is load-bearing.

⚠ **A wrong offset does not fail — it reads the wrong weights and answers
confidently.** Hence the oracle, and hence `derive_tensor_entries` returns
`None` rather than a partial or unverified table. Verified against all 15 real
models by `a_derived_tensor_table_matches_the_published_one` (ignored; needs
`SWARMLLM_TEST_MODEL_DIR`).

⚠ **A topic is not a message type.** `swarm/models` carries SIX variants, so
its per-topic counters cannot rank two fixes that target different variants on
it. `state.metrics.gossip_by_kind` counts received gossip by
`SwarmMessage::kind_name` — measured 2026-09-21: **`ModelManifest` is 86.4% of
inbound gossip bytes at 32 KB/msg**, `NodeCapabilityUpdate` 3.4%. **So the
manifest is the cost worth attacking and the capability change-gate is not.**
⚠ **Its REPETITION was attacked first (Trickle, above), not its size.** Dropping
the table from the wire is a gossip FORMAT change: ingestion verifies the hash
too, older nodes two hops away would receive it, and the documented route is a
new versioned topic (`docs/invariants/network.md` § "The repetition, not the
size"). ⚠ And a manifest averages **32 KB, not the 13 KB** long carried in the
queue — that came from a per-topic average across all six variants. **An
average over a mixed population is not a figure about any member of it.**
Counted on RECEIVE, because an idle node's upload is relaying and what it
relays is what it received.

→ `docs/invariants/network.md` § "Gossip volume"

`NodeCapabilityUpdate` is change-gated since 2026-10-10 (on a meaningful change
or every 5 min, KEP-589) — § "The capability, once Trickle had worked".

**A table has ONE writer** (2026-10-27, #334 (2)): `LayerShardLayout::tensor_entries` places
each tensor of a part, back to back from byte 0. The publisher's manifest
(`build_shard_infos_from_layouts`) and the derived fallback (`derive_tensor_entries`) both call
it; each had carried its own copy of the loop, with a comment saying the two must agree. Test
`a_parts_tensors_run_back_to_back_and_end_at_its_size`: every entry's offset, its place in the
original file, and the part ending at its `size_bytes` (the length `shard_file_is_whole`
requires).

→ `docs/invariants/network.md`

## Single-source-of-truth helpers — Network protocol, peers and the model registry

Each names the ONE place a decision is made. A second implementation of any of
them is this codebase's most-repeated defect — see `.claude/rules/architecture.md`
§ "One invariant, N paths". **Read the topic file before changing one.**

Full evidence: `docs/invariants/network.md`

- **`inference::pipeline::remote_generate::StreamReassembler`** — the single place a remote reply's token stream is put back in order.
- **A hole in a peer-served reply is FILLED, not waited out** — `RetainedReplies` keeps each fast-path reply this node streams, and `SwarmMessage::ResendTokens` is answered from it — only to the peer the reply was for.
- **`NodeCapability.cpu`** — a processor described the way a graphics card always has been.
- **`PeerInfo::ack_srtt_ms` is what routing prices a peer by** — written on every acknowledged tensor forward from `AckRttEstimator::srtt_ms`, capped at `ACK_SRTT_ROUTING_CAP_MS` (10 s) because the estimator DOUBLES on a miss.
- **`mem_bandwidth::remeasure_keeping_the_best`** — the memory-bandwidth figure a processor-only node advertises may RISE over its run and never fall.
- **A peer's advertised version may bring the update check FORWARD and may do nothing else** — `update::PeerVersionWatch` on `state.events.peer_versions` wakes `UpdateChecker` through `state.events.update_nudge` (a `Notify`, not a third broadcast channel); it never decides the outcome. **A nudged check that finds nothing re-arms it** (`PeerVersionWatch::rearm`, from the loop; next check no sooner than `nudged_check_spacing`: 10, 20, then 40 min): on 2026-11-18 two test nodes running the v0.3.298 DRAFT reached four peers before the publish, their nudge fired, found nothing on GitHub and stayed spent for that version, and after the publish each waited for its hourly poll (up to an hour) while a fresh .297 probe updated in 43 s. Level-triggered, as Kubernetes controllers are: act on what the peers say NOW, the hourly poll as the resync. Tests `a_nudge_whose_check_found_nothing_is_armed_again` (red with `rearm` a no-op), `a_re_armed_nudge_waits_longer_each_time_it_finds_nothing`.
- **`update::SelfUpdateBlocker` — "this node cannot update itself" carries WHY** — `UpdateChecker::self_update_blocker` returns the reason; `key()` is the stable string the dashboard translates across 21 locales, `advice()` the English one the daemon log and `swarmllm update` print.
- **`update::InstallTarget` — an update replaces the file the node was STARTED from** — inside an AppImage that is `$APPIMAGE`, not the program on its read-only mount (#538); every update path and the Apply button read it.
- **`ModelRegistry::manifests_to_gossip`** — the single answer to "which manifests should this node re-broadcast?": ones it published **and ones it holds a shard of**.
- **`model::manifest::merge_known_shard_hashes`** — the rule that a shard hash may go from unknown to known but never back.
- **`model::manifest::keep_known_hashes_over_contradicting_ones`** — the sibling rule: a hash we already hold is not replaced by a stranger's CONTRADICTING one when the two manifests describe the same shape. Shards this node HOLDS are exempt, because there the claim is testable. Without it the registry oscillated for ever between two peers.
- **`types::slugify_model_name`** — the single derivation of a model id from a human display name.
- **`model::huggingface::is_trusted_publisher`** — canonical curator-allowlist check for an HF `repo_id`.
- **`SharedState::resolve_connected_peer_id_bytes`** — the resolver to use for any message that `network::manager::relay::is_relay_eligible` refuses, i.e. everything except `RemoteGenerateRequest` / `StreamingToken` / `CancelInference`. For those, "reachable" means "connected".
- **`ModelRegistry::describes_a_different_build`** — is this manifest the same FILE as ours, or another build wearing the same name? A model id comes from a display name (`slugify_model_name`), so every independent GGUF build collapses into one identity. Compares SHAPE, never hashes, and is gated on `has_origin_knowledge`.
- **`model::manifest::is_backup_artifact_id`** — canonical check for a model id that is a copied-folder backup (`<model>.FULLBACKUP`, `<model>.old`, `<model>~`, `… copy`) rather than a real model identity. Netted at `ModelRegistry::register_manifest`, the one point every adoption path funnels through.

From the rules file (moved 2026-11-29):

- **`SharedState::publicly_reachable`** — is this node reachable from the internet (a confirmed public external address). `node_stats.nat_status` is the last per-address NAT event, never the answer (`api::admin::nat_headline`, gotcha #796).
- **`PeerInfo::ack_srtt_ms` is what routing prices a peer by** — capped at `ACK_SRTT_ROUTING_CAP_MS`. **`PeerInfo::round_trip_ms`** is the one COST reading (it, else the ping) for routing and a wait; a DISTANCE is the windowed minimum (`metrics.network_coord_samples` → `LatencyFilter::min`: the coordinate, near chains, `trees_wanted`) — the smoothed cost read 2.5-5 s on a 20 ms link through a first request.
- **`pool::types::member_is_online`** — is a pool member on line: this device, connected now, or reported within 2.5 report intervals AND not seen to go since (`credits.pool_device_left_at`, 2026-12-07); never `PoolMembership::online` (set, never cleared — a device stopped two days showed `[on]`, field report 2026-10-15). Guard: `a_pool_members_liveness_is_never_read_from_its_stored_flag`.
- **`ModelManifest::context_length`** — the model's declared context, OUTSIDE `manifest_hash` (like `mmproj`; a hashed field would make old and new nodes disagree on every manifest); filled by `SharedState::fill_declared_contexts` before gossip, kept unknown → known by `register_manifest` (#189).

## UPnP that the router refuses is said out loud

(2026-10-08, FUTURE_WORK #239.) A tester ran two nodes behind one router. The
first was mapped; the second logged nothing about UPnP at all — no mapping, no
failure — and they spent days looking at firewalls and Docker interfaces. When the
first node stopped, the second was mapped only ~40 minutes later. Three things,
all confirmed in the registry source of libp2p-upnp 0.5.0:

- **A refused mapping is silent.** `GatewayEvent::MapFailure` for a mapping that
  was never active is logged at `debug` and produces no `Event` (the enum has
  `NewExternalAddr`, `ExpiredExternalAddr`, `GatewayNotFound`,
  `NonRoutableGateway` — nothing for a refusal; still true in 0.6/0.7).
- **0.5.0 retried without pause.** A `Failed` mapping is re-requested by `renew`
  at the end of every `poll`, and the gateway's reply wakes that poll, so a node
  whose port another device held asked the router again as soon as each refusal
  arrived, for its whole life. 0.6.0's changelog: "Fix excessive retry attempts
  for failed port mappings by implementing exponential backoff … This prevents
  continuous retry loops" (libp2p PR 6128) — 30 s doubling, five attempts, then a
  `warn!` and no more. 0.6.0 builds on libp2p-swarm 0.47 / core 0.43, the versions
  libp2p 0.56 pins, so it is taken as a DIRECT dependency with the facade's `upnp`
  feature off. The lockfile still lists the facade's 0.5.0 — it is named through a
  weak `libp2p-upnp?/tokio` feature (rust-lang/cargo#10801) — but nothing builds
  it, which is why the guard reads `cargo tree`, not the lockfile.
- **A stopped node kept its ports.** Mappings are leased for an hour and renewed
  every half hour, and the daemon left without closing its listeners, so the
  router held the ports until the lease ran out — the 40 minutes.

So: `UpnpWatch` records every UPnP outcome; with UPnP on, nothing heard for
`UPNP_QUIET_AFTER` (three minutes: the gateway search is over in 10 s and three
refused attempts have passed) and no public address by any route, the router
answered and would not map — the node says which ports and the way out (another
port with `-p`, or stop the other node and restart this one; 0.6 has stopped
asking by then). And at a clean shutdown with a mapping held, the P2P listeners
are removed and the swarm runs until the router has answered for each (`Behaviour::has_mappings`, vendored
patch 4; at most `UPNP_RELEASE_WAIT`, which until 2026-12-29 every such stop lasted) so libp2p-upnp's
`RemoveMapping` reaches the router. Tests: `upnp_watch::tests::*`; guard
`upnp_is_the_release_that_backs_off` with its planted twin (re-enabling the
facade feature puts 0.5.0 back in `cargo tree` — checked). Picking another
EXTERNAL port, not done then (libp2p-upnp maps external = internal, with no
option), is done since 2026-10-24 — below.

**A router it could not even find (2026-10-23).** With UPnP turned on at the
router, this machine's node still logged "no IGD gateway found". Two causes,
one on each side:

- **Windows had the network as Public.** WSL in mirrored mode answers through the
  Hyper-V firewall, whose "WSL Inbound" allow rule covers the Private profile
  only (default inbound: Block), so the router's SSDP replies never arrived.
  Switching the network to Private let them in. Nothing in the node can fix this;
  `docs/NETWORKING.md` says where to look.
- **igd-next 0.16 built the control URL as text.** The router (a SKYWORTH GPON
  fibre box) describes its WAN service at `http://192.168.1.1:5555/ctrl?11` — an
  ABSOLUTE URL, which the UPnP device architecture allows. igd-next 0.16
  formats every request as `http://{addr}{control_url}`, so it asked
  `http://192.168.1.1:5555http://192.168.1.1:5555/ctrl?11`; the same SOAP
  `GetExternalIPAddress` sent by hand to the right URL was answered. igd-next
  0.18 joins the two with `Url::join` (`common::endpoint`) and checks the result
  is still the router's address. libp2p-upnp 0.6.0 pins igd-next 0.16 and its
  0.7.0 needs libp2p-swarm 0.48 (libp2p 0.56 is on 0.47), so `vendor/libp2p-upnp`
  is 0.6.0 with only the igd-next bump — the five igd-next calls it makes have
  the same signatures in both. Guard
  `upnp_reaches_a_router_that_lists_an_absolute_control_url` (no igd-next < 0.18
  in `cargo tree`), with its planted twin.

The 10-23 reading of libp2p PR 6459 (0.7's fix for a "mapping should exist"
panic) — that 0.6's flow here does not produce the panic — was WRONG; see the
review below. Upstream searches ONCE, at
start, and keeps no timer after `GatewayNotFound`; the vendored copy searches
again after 2 minutes, doubling to 30 (#329, below), so UPnP turned on at the
router later is used without a restart.

**A router found late is a router (2026-11-21, #439).** Upstream emits nothing when a
search SUCCEEDS, so `UpnpWatch` kept the first search's miss: a router slow to answer at
boot, found by a later search and then refusing every mapping (a port another device
holds), read as `NoRouter` and the owner was told to turn UPnP on. The vendored crate now
emits `Event::GatewayFound`; `UpnpWatch::note_gateway_found` makes the misses history and
measures the refusal's quiet period from the find (its mappings are asked for only then),
and a found router rules out WSL's mirrored-networking firewall (the router's answer got
in). Tests `a_router_found_late_that_maps_nothing_reads_as_a_refusal`,
`a_router_found_first_time_keeps_the_verdicts_but_rules_out_the_wsl_firewall`.

**Two nodes behind a router that REPLACES (2026-10-24, FUTURE_WORK #332).** This
PC's node and the Proxmox box (192.168.1.200) share one router. Its table, read
with `GetGenericPortMappingEntry`: at 00:55Z 8810/TCP and 8800/UDP forwarded to
.200 (mapped at its 00:16 restart onto 0.3.249); at 01:16Z the same two rows
forwarded to 10.255.255.254 — this PC's renewal, and WSL's internal address,
because upstream maps EVERY private listen address and that one went last. No
718 either time: this router (SKYWORTH GPON) silently replaces another client's
row. Both nodes advertised the one public address as theirs, so a peer dialling
one reached whichever renewed last, in turn every half hour. A third finding on
the way: a fired renewal `Delay` stays ready, so every poll until the reply
queued another renewal.

What others do, and why it was not enough: go-libp2p (go-nat `upnp.go`) maps a
RANDOM external port and remembers it for the run; libtorrent (`upnp.cpp`) asks
for the caller's port and moves to `40000 + random(10000)` on 718 or 501;
miniupnpc's `UPNP_GetValidIGD` hands back `lanaddr`, the address facing the
router. Neither of the first two reads the table, so neither sees a router that
replaces. igd-next 0.18 has `get_generic_port_mapping_entry` but no
GetSpecificPortMappingEntry, so the table is read by index until 713, at most
128 rows.

So `vendor/libp2p-upnp/src/choice.rs` asks, in order: the port this mapping
holds; a row the router already forwards to this computer (internal port
first); the internal port; eight ports in 40000-49999 derived from the address
(FNV-1a, the same on every run) — and never one another computer holds. "This
computer" is any of its listen addresses at the same internal port: the
10.255.255.254 rows outlive their lease on this router, and read as another
computer's they would push the node off its own port for good. A refusal
(718, 724, 501) moves to the next candidate. A removal deletes the HELD port and
only while the table still says it is ours (0.3.249 removed 8810/8800 at
shutdown whoever held them). Only the listen address facing the router is
mapped. The node logs `UPnP: peers reach this node on public port …, not …`
when the two differ.

Field check, 01:24-01:30Z, dev build, live node stopped, fresh identity: TCP
8810 → .52 (free once the old node had removed it); UDP 8800 was still held by
the .254 row (the own-addresses rule came after this run), so the probe mapped
47681 → .52:8800 and said so; no row to .254. A clean stop removed TCP 8810 and
left UDP 47681. Put down at first to two whole-table reads outlasting the 1.5 s
`UPNP_RELEASE_WAIT` — but a request takes ~3 ms on this router (timed later), so
that cause does not hold, and the run's log is gone: UNDETERMINED. A removal now
reads only up to its own row and the wait is 3 s; the second field check below
removed both rows. What the run does not prove: inbound QUIC came only from peers
this node had already spoken to, which the router's connection state explains
without any forward (gotcha #948), and no inbound TCP from a public address
arrived in its six minutes — reachability from outside is shown by a peer
dialling in cold, not by this check.

**The review after it (2026-10-24) found five more, three of them upstream's.**
libp2p #6377 (Lighthouse hit it in the field) has two panic sequences, and both
were live here: (1) an interface flap — the address expires and comes back while
its removal is in flight; upstream marked the removal `Pending`, the `Removed`
reply dropped the entry, and the next `Mapped` reply hit `expect("mapping should
exist")` in the network task; (2) a listener closing with several addresses —
upstream removed by listener once per address, and the second `Removed` panicked.
0.7 fixed it with PR 6459 (separate add/remove request tracking), which needs
libp2p-swarm 0.48. Here instead: a `Removing` state that only its own reply ends,
replies checked against the listener's CURRENT address (a stale `Mapped` hands
the row back), the entry's key replaced with its address (`HashMap::insert` keeps
the old key, so a listener whose address changed was renewed at the old one), one
mapping per listener, and an address expiry acted on only for the address mapped.
The other findings: the mapping table keeps the FIRST address seen per listener
while the search runs, so a listener whose first address was WSL's went unmapped
once the router-facing filter ran (now `waiting` + `place`); a mapped address that
went stayed confirmed with the swarm; a failed removal was re-sent at once for ever
(now 3 in all); the router-facing address was fixed
at the search, so a DHCP change left the node unmapped. Each sequence is a test
that drives the behaviour through a fake gateway, and each goes red with its fix
undone.

**A router that keeps its rows in SLOTS (measured 2026-10-24).** The second field
check (01:52-01:59Z, the fixed dev build, the live node stopped): the probe mapped
TCP 8810 and UDP 8800 to this PC (the stopped 0.3.249 node had just deleted the
LAN box's rows — .249 removes those ports whoever holds them), nothing to
10.255.255.254, and at its clean stop both rows went (`GetSpecificPortMappingEntry`
on each answered "no such entry"). But right after each stop the listing read as
EMPTY, while rows reappeared later. Throwaway rows (UDP 47996-47999, lease 300 s)
showed why: this router keeps rows in fixed slots, a deleted row leaves a slot that
answers 713 — the same code as the end of the table — the slots after it still
hold rows, and a new row fills the first empty slot. Deleting a row at the end
hides nothing; deleting slot 0 hides the whole table. So a read that stops at the
first 713 misses rows: the probe never saw its own leftover 47681 past the gap at
slot 5 (and took 8800 instead), and a node whose own row in slot 0 had gone would
have read the LAN box's port as free. A read now ends only after
`GAPS_THAT_END_THE_TABLE` (16) such answers in a row (`choice::TableRead`); at
~3 ms a request that costs ~50 ms here. A first guess — a TIMED window after any
delete, answered by reading again 500 ms on — was tested and is wrong (one
delete at the end of the table hid nothing for 150 s). Field check of the read,
02:11-02:13Z, the live node left running: two empty slots staged, then "another
computer's" row TCP 8811 → 192.168.1.200 (nothing listens there) in the slot
after them; a probe on `-p 8801` mapped TCP 40186 → this PC instead and logged
`UPnP: peers reach this node on public port 40186, not 8811`, took UDP 8801, and
at its clean stop removed both rows and left the staged one. Test
`an_empty_slot_in_the_routers_table_does_not_end_it` is red when a read stops at
the first gap. Tests: the crate's own 20, in `vendored.yml`'s `upnp` job.

**The pre-release review (v0.3.250, sonnet) found two more.** (1) A new listen
address arriving BEFORE the mapped one goes — a cable plugged in while Wi-Fi is up,
a DHCP renumbering where the new lease lands first — was dropped as "already
mapped" (upstream's early return), so once the old address went the listener had
no mapping until a restart. The earlier DHCP fix re-read the router-facing address
only for an address arriving AFTER the old one went. Now every unmapped listen
address stays in `waiting` until it expires, and when a listener's mapping ends
(removed, removal given up) `map_a_successor` maps the one facing the router — read
again if none faces the stored one, since the address that went may have been it.
go-nat (`upnp.go`) gets the same result by reading the internal address afresh for
every `AddPortMapping`; libp2p maps per address, so here it is per listener. (2) Any
error on the table's first index read as "this router will not list", and that
falls back to upstream's order — the internal port first — which on a router that
replaces takes another computer's port; a removal skipped its ownership check the
same way. A timeout (igd-next's is 10 s) or a dropped connection is now `Silent`:
asked once more, then the read is `Table::Unknown` and the mapping or removal
FAILS and is asked again later. Only an error the router answers with means it will
not list. Tests `a_new_address_that_came_before_the_old_one_went_is_mapped_when_it_goes`
and `a_router_that_does_not_answer_is_not_read_as_one_that_will_not_list`, plus an
assertion in `a_listener_closing_with_several_addresses_removes_its_mapping_once`
that an address which went is never mapped next; each goes red with its fix undone.

**Confirmed on the router with 0.3.250 on both nodes (2026-10-24).** This PC started 0.3.250
at 04:24:45Z and mapped TCP 8810. The box's old 0.3.249, stopping at 04:25:24Z, removed
8810/8800 whoever held them (0.3.249's flaw), which took this PC's row; the box's 0.3.250
then mapped both. With no restart, this PC's next renewal (04:54:02Z) read the table, found
8810 forwarded to another device and moved: `UPnP: peers reach this node on public port
48807, not 8810`, the old `…/tcp/8810` address expired. The table afterwards: box TCP 8810 +
UDP 8800, this PC TCP 48807 + UDP 47681, one row each and nothing left from the probes. A
node whose port is taken while it runs heals at its next renewal (≤ 30 min); it needs no restart.

**A computer others reach only through a relay is told what is in the way, and its fix (2026-11-09).**
A new Denmark computer (RTX 5090) was reached by relay only, and its owner had nothing on the
dashboard to say so or what to do. The dashboard now says both: `SharedState::reachability_json`
(`reachability` on all three stats surfaces, guard `every_stats_surface_carries_the_reachability_reading`)
carries `direct` — `publicly_reachable`'s answer, never UPnP's — and `upnp`, the cause
`UpnpWatch::verdict` names (`UpnpVerdict`, published to `state.metrics.upnp_verdict` after every UPnP
event and on the discovery tick). `ui.js` shows one line only while `direct` is false and the cause has
a fix. Prior art: Xbox's "Test NAT type" and Plex's Remote Access panel name the state and give ONE
fix, in this order — UPnP on at the router, a second router into bridge mode, forward the ports by
hand, and last carrier-grade NAT, which only the provider can lift. The causes map onto libp2p-upnp's
own events: `GatewayNotFound` → `no_router` (UPnP off at the router, or none), `NonRoutableGateway`
(the gateway's external address is not public) → `behind_another_nat` (bridge mode, else ask for a
public address), silence past `UPNP_QUIET_AFTER` → `refused` (another device holds the ports:
`-p` moves THIS computer's ports, the dashboard's too). Two causes are this node's own setting:
`enable_upnp = false` → `off`, and WSL2's NAT-mode safe defaults (the P2P listener on loopback,
`wsl_network_adaptation`) → `wsl_default_networking` (mirrored networking). Under mirrored WSL a router
unheard or silent is `wsl_mirrored`: Windows lets the router's answer in only on a network it classes
Private (`docs/NETWORKING.md`). **Nothing is named in the first `UPNP_QUIET_AFTER`** (`Searching`): a
server with a public address of its own needs no UPnP, and would otherwise be told to fix a router it
does not have before AutoNAT confirmed it. A mapping is never advice — the next reachability check
settles it. Test `the_verdict_names_what_stands_in_the_way`.

From the rules file (moved 2026-11-29):

UPnP is the DIRECT `libp2p-upnp` ≥ 0.6 dependency (it backs off a refused mapping); the facade's `upnp` feature stays OFF. A refused mapping emits no event, so `network::manager::upnp_watch::UpnpWatch` explains the silence once (`UPNP_QUIET_AFTER`); `release_upnp_mappings` closes the P2P listeners at a clean shutdown (#239). The PATCHED copy is `vendor/libp2p-upnp`. **The external port is CHOSEN, never assumed** (`vendor/libp2p-upnp/src/choice.rs`): never ask for a port another computer holds; an unANSWERED table read is `Table::Unknown` (the request fails, #950); never an `expect` on the mapping table (libp2p #6377); a missing gateway is searched again (2 → 30 min, #329). A relay-only computer is told what is in the way (`UpnpWatch::verdict`, `UpnpVerdict`, via `SharedState::reachability_json`).

## A circuit is dialled once its relay is connected (2026-12-11, FUTURE_WORK #576)

**The race.** libp2p-relay 0.21.1's client turns a circuit dial into a `DialReq`; with no direct connection to the
relay yet it asks the swarm to dial the relay with `DialOpts::peer_id(relay)` and libp2p's default
`PeerCondition::DisconnectedAndNotDialing` (`priv_client.rs`, the `DialReq` arm), keeping the circuit request in
`pending_handler_commands` under that dial's id. While this node's own dial to the relay is in flight the swarm
refuses that dial, `DialFailure` removes the pending request, its oneshot is dropped and the circuit fails "Response
from behaviour was canceled: oneshot canceled". At every start the bootstrap dials the relay and the cached peers
together, and peer exchange follows within 100 ms, so every circuit to a peer behind a home router failed this way
(`natdial_1211`, three restarts, 2026-12-10). A peer with one unreachable direct address then holds the whole
attempt open for the QUIC handshake timeout (10 s), and `DisconnectedAndNotDialing` refuses every later dial to it
meanwhile: the peer is back only when it redials us, on its own backoff (5 s → 100 s across four restarts).

**The rule.** Every dial that names a peer goes through `NetworkManager::dial_peer` (the `DialOpts` are built only
in its private `dial_as_given`), which splits off a circuit whose relay is not connected
(`relay::circuits_waiting_for_their_relay`) and holds it (`CircuitsAwaitingRelay`: 60 s, 256 peers, past the cap
dialled at once as before) only while this node's own dial to that relay is UNDER WAY — started there with the relay
client's own `extend`, or refused as already dialling; a relay it will not or cannot dial leaves the circuit to go
at once, as before. The dial's outcome releases the hold (`release_circuits_held_for`): a direct connection to the
relay dials the held circuits with `PeerCondition::Disconnected`, so they race the direct attempt rather than wait
out its timeout; the relay's dial failure dials them as given, so they fail as before and each peer's own failure
path runs — a hold never outlives its relay silently. **A release is ONE circuit per peer, for the first three peers**
(`relay::circuits_to_release`): the relay counts every circuit this node is either end of against
`max_circuits_per_peer` (4, `server_config_for`) and rate-limits each source, and releasing everything at once sent one
relay 51-73 requests (13-19 peers × up to four addresses that all ride the same relay connection) — 32-61 came back
RESOURCE_LIMIT_EXCEEDED and none connected (`ab576_1211`, first run). The same relay answered NO_RESERVATION to others,
which libp2p-relay 0.21.1 checks after the limits, so it was relaying and the refusals were the count. **A circuit
request is a token**: libp2p-relay 0.21.1's default `circuit_src_rate_limiters` (kept, `behaviour.rs` only adds
`ReservationsWhileRelaying` / `CircuitsWhileRelaying`) give each source peer a bucket of 30 refilled one every 2 min, and each source IP 60 refilled one
a minute (`rate_limiter.rs`: `limit` is the bucket, `interval` the refill of ONE token). A node that spends 30 at once
then gets one circuit every two minutes — the second A/B run found exactly one released circuit served per restart
after the first run's burst (124). So of a peer's circuits through a CONNECTED relay only the first is dialled
(`circuits_waiting_for_their_relay`): all of them ride the same relay connection, and each was a separate HOP request. A circuit naming no address for its relay
(`/p2p/R/p2p-circuit/…`) is never held: the relay client looks the relay up itself; the relay client is told of the connection before we are (`FromSwarm` precedes the
`SwarmEvent`), so the circuit goes to its handler, never to a second relay dial. Guard
`every_dial_by_peer_holds_its_circuits_for_their_relay`; A/B `SWARMLLM_CIRCUIT_AWAITS_RELAY=0`.

**A hold keeps its peer's failure path whole** (pre-release review, Fable, 2026-12-10). A redial's backoff advances on
every failed dial (`schedule_redial_retry`), and before #576 a peer's direct and circuit addresses were ONE dial with
ONE failure. So a hold records whether it is the peer's whole dial (`HeldCircuit::alone`: nothing else of that dial
went out, or the swarm refused it for no addresses). A failed relay dials only the whole-dial holds, as given; the
others are dropped, since their own dial still in flight fails once. A connection past the three-peer share runs the
whole-dial holds' failure path (`Release::failed_alone` → `schedule_redial_retry`), so a redial chain is never ended
silently. The relay client serves circuits over a DIRECT relay connection only (`priv_client.rs`
`directly_connected_peers`), so the outcome is the direct one: our dial to the relay answered through ANOTHER relay is
a failure, a relay that opened a relayed connection to us says nothing (our own dial's outcome is still to come), and a
dial failure releases only while no direct connection exists (`has_direct_connection`): one answer for both
handlers, `relay::RelayOutcome::of` (test `a_relays_connection_or_failure_is_read_as_the_relay_client_reads_it`, red
with each of its four answers flipped; a third review found the two decisions inline and untested). Left: a relay
reached ONLY through another relay counts as connected (`swarm.is_connected`), so a circuit through it is dialled at
once and the relay client's own relay dial is refused. Holding it would not help, since `relay_dial_under_way`'s
dial is refused the same way and nothing would release it; that needs a direct dial of a relay connected only through
a circuit. Rare: relays are the bootstrap anchors, reached directly. A peer this node will not
dial, or one connected that the condition refuses, is dialled as given before any relay dial starts. A dial is held
whole or not at all (`has_room` counts every relay before the first hold). **Not marked**: a circuit released BESIDE the
peer's own dial (the first three on a connection) moves its redial count again if both fail. A second review found
that marking it to skip the count swallowed the round's ONLY failure when the peer's own dial had already ended — the
5 s retry then refused as already dialling, the marked failure skipped, the chain stalled — so a double count, at most
three peers per relay connection and none at a start (no peer is being redialled then), is the price. A peer held
`alone` through two relays is two dials, as is a hold that expired (60 s) before any outcome: both rare.

**Prior art.** rust-libp2p discussion #5324 reports the same error on a circuit dial right after a start, with
Kademlia's bootstrap dialling the relay; unanswered, no upstream fix. go-libp2p's circuit transport dials the relay
inside the circuit dial itself, so its dial cannot be refused by a condition this way.

## A relayed circuit lasts while both ends hold it (2026-11-17, FUTURE_WORK #473 (c))

**What happened.** Our relay server cut every circuit at one hour and at 1 GiB
(`network::relay::RelayServerConfig`, raised from libp2p's 2 min / 128 KiB when
the circuit became a data path). The two ends redialled at once, so neither limit
bounded what a relay carries; each only cut the pair. Measured from this node's
own log (`DIAG: connection established` paired with `DIAG: connection closed` by
connection id, circuits only, 2026-11-03 → 11-16): 43 of 72 relayed connections
closed 58-62 min after opening, on 13 of those 14 days, across 8 peers — the
commonest way one ended. Every cut restarts the gossip mesh, the catch-up and any
request on it; the byte cap cut a pair moving parts (~500 MB each) on the second.

**Now**: `max_circuit_bytes` 0 (libp2p-relay 0.21.1 checks `> 0`; the spec's "no
limit") and `max_circuit_duration` 30 days — a backstop, because the crate always
arms the timer (0 would close a circuit at once) and panics past `u32::MAX`
seconds building the STOP message. A circuit ends when either end's connection
does; libp2p's idle timeout closes one nobody uses. What a relay carries is still
bounded by `max_circuits` (128), the circuit rate limiters and whether it relays
at all — and because a circuit no longer runs out, **a node that stops relaying
ends the ones it carries**: each discovery tick, `relay::circuits_to_end` names
each open circuit's destination once (`active_relay_circuits`, which
libp2p-relay keeps true: it reports `CircuitClosed` for every circuit a closed
connection ended), and closing that connection ends its circuits and its
reservation, so the pair meets on another relay. libp2p-relay has no call that
closes one circuit. **The health tick's sweep of that map drops only a record
older than the 30-day backstop plus an hour** (`relay::relay_circuit_record_is_stale`):
it dropped every entry past ONE hour — right while circuits were cut there — so
after #473 (c) a circuit open longer was off the record while still open, missed
by `circuits_to_end` and its relay seconds uncounted (pre-release review of
v0.3.296, caught before it shipped). Test `a_long_open_circuit_stays_on_the_record`
(red with the hour back).

**What a change must keep**: no total deadline that a redial undoes; a limit
here is a cut, not a bound. Prior art: the circuit v2 spec (a limit of 0 is none;
LIMITED relays are for hole punching) and go-libp2p's `WithInfiniteLimits`, the
option for a relay that carries data. rust-libp2p's client does not act on the
limit it is told (`priv_client`: reported in events only). Tests
`a_circuit_is_not_cut_while_both_ends_hold_it` (red with 1 h / 1 GiB),
`a_node_that_stops_relaying_ends_its_circuits`.

**Why v0.3.296's change did not take (found 2026-11-18).** It set the backstop in
`RelayServerConfig::default()`, and its test built the relay from that default. The
one place a node built its relay (`NetworkManager::new`) wrote
`max_circuit_duration` from the setting `relay_max_circuit_duration_secs`, whose
default was still 3600 — so every node from .296 on cut at the hour as before.
Seen in the field: a circuit to the Italy peer through the anchor (on .297) opened
04:45:23.247 and closed 05:45:23.032, `io_error` (libp2p-relay's timer ends the
copy with `TimedOut`, `copy_future.rs`). Now `relay::server_config_for` builds the
relay from the network settings and is the only builder; the limits are private
fields, so no caller can set them; the setting is retired (`config::RETIRED_SETTINGS`
— a config naming it is told it is ignored, never to check its spelling), which also
removes a crash: libp2p-relay `expect`s the duration to fit `u32` seconds when it
answers a circuit request (`inbound_hop.rs`). Test
`the_relay_a_node_runs_never_cuts_a_circuit_at_an_hour` builds from
`NetworkConfig::default()` — red with the setting read, green without. **A fix to a
struct's default is checked on the value the RUNNING path builds** (gotcha #1134).

From the rules file (moved 2026-11-29):

Our relay server sets no byte limit (`max_circuit_bytes` 0) and only a 30-day backstop duration: the ends redial at once, so a limit only cuts the pair. **`relay::server_config_for` is the one builder**; the limits are private to `relay.rs` and no setting reaches them (`relay_max_circuit_duration_secs` retired — it undid .296's fix on every node). A node that stops relaying ends the circuits it carries (`relay::circuits_to_end`, the discovery tick). Never add a total deadline a redial undoes.

## What a computer says of itself goes packed (2026-12-29, FUTURE_WORK #806)

**Seen.** With the reachability tests (#804) and the dead addresses (#805) gone, an idle node's traffic is what computers say of themselves
and of their models: ~10 MB an hour of gossip and 1.7 MB of models' descriptions sent straight to it. All of it is JSON whose keys, model names and
layer names repeat. Through zstd at level 3 a capability is 24% of its size (10,182 → 2,463 bytes), a model's description 9-10% (119,183 → 10,645).

**The rule.** `network::protocol::packed` packs the JSON of `tells_of_the_swarm`'s kinds: before it is sealed where it is gossiped, and under a wire tag
of its own (`SwarmRequest::Packed`, `0x08`) where it goes to one computer. A packed one is told by zstd's first four bytes, which no JSON begins with.

- **Written only where it is read** (`features::More::READS_PACKED`): to one computer when it says so (`peer_reads_packed`); as gossip while nobody is
  about who does not (`all_peers_read_packed`), since gossip has no recipient to ask. That is: every computer in the peer list says so (one that has said
  nothing yet counts as no, so a newcomer's first seconds are plain), and none further off was HEARD in the last 80 minutes whose own description lacks the
  word (`note_what_it_reads`; each describes itself at least every 40). A node that has just started has heard nobody
  yet, so its first 80 minutes are plain too (`plain_readers_until`). One two releases behind does not count: nobody updated talks to it. What waits for a
  first listener waits plain.
- **The size a frame states is judged before anything is unpacked**: at most 1 MB (the largest of 73 descriptions held here is 124 KB; go-f3's limit is
  the same) and 24 times what arrived (they pack 7-11 times smaller), and a frame stating none is refused. Every node that hears a gossiped message parses
  it on its network loop, so the limits are what a stranger's small message can cost everybody: with the first version's 4 MB and 64 times it was a 4 MB parse for 64 KB.
  `pack` keeps to the same rule, so nothing it writes is refused. The stated size is not trusted either: the output buffer is that size and no more.
- **A conversation is never packed, nor a pool's own message** — not for their size, but because a packed length tells something of the words. What goes packed is public.

**The second word of features.** `NodeCapability::features` had no bit left (#754). `features_more` is a type of its own (`features::More`), so a
feature of one word cannot be asked of the other; an older node sends none. Reports name what a peer lacks through `features::lacking`, both words.

**Prior art.** Ethereum's consensus gossip is snappy-packed, the size judged first (Lighthouse: compressed length, then `decompress_len`, then
unpack); go-f3 caps zstd at 1 MiB on both sides. Both key a message by its content; ours is keyed by the sealed bytes, which a forwarder passes on
untouched — zstd's output differs between versions, so nothing is ever packed again on the way.

**Shown.** Three nodes in a network of their own (`examples/manifest_digest_rig.sh`, 2026-12-29): the description of TinyLlama crosses in 3,693 bytes where it
took 20,360, straight and as gossip. With the third node on v0.3.366 it is sent to that one plain, and the first node's gossip turns plain when it joins. No node
logged a message it could not read in any arm (all new, one older, `SWARMLLM_PACKED_MESSAGES=0`).

## A reachability test is answered before the asker stops listening (2026-12-29, FUTURE_WORK #804)

AutoNAT v2 has a computer ask a random peer to dial ONE of its addresses, and wait on the open stream. libp2p-autonat 0.15 ends the
whole exchange at 10 s on both sides (`FuturesSet`, `FuturesMap`), and a TCP dial nothing answers — a home router drops a connection it
was not told about — runs 10 s too (`libp2p` 0.56's `DEFAULT_CONNECTION_TIMEOUT`). The exchange always ended first. No answer was sent;
the asker's client reads that as the ANSWERER's failure (`Error::Io` → `TestStatus::Untested`) and asks another peer at its next 5 s
tick, for as long as it runs. An ask about any address but the one it was seen at uploads 30-100 KB first.

**Measured** on this node 2026-12-28 (v0.3.366, 3 h 20 min up, seven peers, `by_protocol` in `/api/admin/stats`): 697 asks received,
**39.6 MB, 11.8 MB an hour** — more than all gossip (27.3 MB), and as much again on the upload of the computers behind such routers; 1,652
of its ~1,700 warnings were `inbound request handle timed out`. UPnP and QUIC hid it: a QUIC dial ends at 5 s, so only TCP addresses looped.

**`network::dial_back::DialBackServer`** wraps the library's answering side and gives a dial-back `ANSWER_WITHIN` (5 s): past it the
inner behaviour is told the dial failed, answers `E_DIAL_ERROR`, and the asker files the address as `Failed`, which it never tests
again. An older asker does the same, so each updated computer ends the loop for whoever asks it. Test
`an_asker_is_told_that_nothing_answers_at_its_address` (1.2 s; with a limit past 10 s the asker hears nothing in 25 s).
A test that fails for a slow line now stays failed until a restart where it was asked again before; the node keeps its home relay
either way, and a mapping the router made is confirmed by UPnP, not by this.

**It dials only what a computer listens at on the open internet** (`listens_on_the_open_internet`): an IP, then `tcp` or `udp` with `quic-v1`, then at most
whose it is. The library dials what it is asked to (rust-libp2p #6610), so any peer could have a node feel out the addresses behind its router, and time the
answers. Three reviews on 2026-12-28/29 each found a way past a narrower rule: names and private addresses let through for a neighbour; then the first part of an
address judged where the transports dial its LAST (`/ip4/8.8.8.8/ip4/192.168.1.1/tcp/80`: libp2p-tcp reads from the end, libp2p-dns resolves a name wherever it
stands); then "the address the asker is connected from", which behind Docker's proxy is the host's for every stranger. Private addresses need no exception: what a
test of one found is no verdict (`events::autonat_verdict`). Refused too: multicast, reserved ranges, and IPv6 addresses that carry an IPv4 one (NAT64, 6to4,
Teredo). Told as unreachable, the asker stops asking about it; an owner's `network.external_addresses`, where names stand, are never asked about. Test
`only_what_a_computer_listens_at_on_the_open_internet_is_dialled_back`.
**Prior art**: AutoNAT v1 dials only the IP the asker is seen at; go-libp2p gives the dial 10 s inside a 15 s stream (`dialBackDialTimeout`,
`streamTimeout`) and refuses private addresses; rust-libp2p has the endless asking open since 2023 (#3986, seen with v1). A wrapper and not an eighth
vendored crate: everything it needs crosses `NetworkBehaviour`.

## Every node keeps a home relay, reachable or not (2026-11-16, FUTURE_WORK #464)

**Seen.** On 11-15 01:31Z the home router restarted and its UPnP service stopped
answering, so this node lived on the anchor's relay for a day. Separately,
from ~11-16 01:38Z the Australian peer `aa3d1e66` stopped being dialable: its
public address kept changing (60.242.52.163 → 194.223.44.41 → 115.166.3.89) and it
advertised no public address and held no relay reservation. Until then this node
had dialled it direct at `60.242.52.163:8800` within 1-4 s of every start (17 starts
on 11-15 18:54-22:13Z, UPnP broken or not); from then it came only by dialling
OUR relay circuit, 51-252 s after a start. When the router was fixed (12:08Z
11-16) and this node restarted (12:11Z), UPnP mapped at once, AutoNAT never
reported an address unreachable, and so nothing reserved a relay — the only
trigger was AutoNAT's "unreachable" or the 45 s fallback's "no internet-reachable
address". India `bdd389de`, also relay-only that morning, came back after 846 s
(direct-in: it dialled the new public address), and Australia had not come back
20 min later. The US peer dialled the new public address within 3 min, so the
address itself was reachable.

**Why they could not come back.** A computer that cannot be dialled reconnects
only by dialling us, at addresses it already holds (code map, 2026-11-16):

- its redial queue dials the addresses it had — ours were the relay circuit's —
  at 2-5 s, then +5, +15, +45, +120, +300 s, and gives up ("treating it as
  departed", `connections.rs`);
- its discovery tick (300 s) dials its peer cache: the same addresses;
- Kademlia never looks a lost peer up (only a chained run's next hop does);
- identify does not push a new address (`push_listen_addr_updates` is off), and
  reaches only connected peers anyway;
- peer exchange is the one way a new address arrives — through a third node
  connected to both, within that node's 20-address answer across ALL its peers
  (`requests.rs`, `.take(20)`). An anchor knows everybody, so a given node is in
  its answer by luck. India's 14 minutes were that luck.

**The rule.** Every node reserves a relay as soon as it reaches one of its
bootstrap relays (`relay::HOME_RELAY`, `connections.rs`) and re-arms it on the
liveness tick after a lost circuit, whether or not it is directly reachable (`relay::reason_to_reserve`; an anchor that is reachable
keeps none). A peer that knows us only by the relay then gets in at its next
redial, and the connection goes direct: this node is the relayed listener, so
it starts DCUtR, and the far side can always dial a public node. The dashboard's
"direct" stays true: `publicly_reachable` counts no circuit address
(`multiaddr_is_public_relay_candidate`).

**Prior art.** Tailscale starts every connection on DERP and upgrades it to
direct; Syncthing announces its relay listener beside its direct listeners and
replaces a relayed connection when a direct one lands ("connects first over
relay and half a second later … replaced connection"). go-libp2p's AutoRelay
reserves only while private, because its peers re-find a public node through
the DHT (the routed host's `FindPeer` when it has no address) — ours find a
lost peer only by the addresses they hold — FUTURE_WORK #465, since closed: a lost peer is now looked up.

**Cost.** One reservation per node on the anchor (128 allowed,
`RelayServerConfig`); a circuit carries data only until the direct connection
lands, and request-response prefers a direct connection over a circuit
(`addr_is_direct_transport`, gotcha #164).

**The first build's reservation never landed (12:54Z, the same day).** It asked
at startup, before the relay was connected. libp2p-relay 0.21.1's client then
dials the relay itself (`priv_client.rs`, `ListenReq` with no connection), with
the default `DisconnectedAndNotDialing` — our own bootstrap dial to the same relay
was in flight, so the dial failed `DialPeerConditionFalse`, the client's
`DialFailure` arm dropped the request and its listener's sender, and the listener
closed with NO address. The `ListenerClosed` arm cleared the latch only for a
closing CIRCUIT address, so `relay_activated` stayed true over a reservation that
did not exist and nothing ever asked again: the log said "Relay listen
activated" and no circuit address followed. Seen live: Australia did not return
in 15 min. That latch hole predates the home relay — any reservation refused
before an address (a relay holding back, a dial that failed) left a NAT'd node
unreachable until a restart. Now the latch follows the LISTENER
(`relay_listener`, its id from `listen_on`), the reservation is asked once a
bootstrap relay is CONNECTED (it rides that connection), and a connected relay
is tried before one that would need a dial.

**What a change must keep.** Removing the reservation on reaching a relay, the
tick's re-arm or the listener-id reset brings a failure back
(`the_home_relay_is_reserved_on_reaching_a_relay_and_re_armed_on_the_tick`);
`a_directly_reachable_node_still_keeps_a_home_relay` pins the decision,
`a_bootstrap_entry_names_its_relay_and_never_this_node` the one reading of a
bootstrap entry as a relay.

**A refused reservation backs off, and the next try asks another relay (#467,
pre-release review the same evening).** With every node now reserving, two
gaps the home relay made worse: `listen_on` answers `Ok` before the relay has
said anything — a refusal (128 reservations taken, a relay not serving) arrives
later as `ListenerClosed` — so the loop's `break` after the first `Ok` always
took the FIRST relay in config order, the same one for every node and the same
one after every refusal; and a refusing relay was asked again every 30 s
liveness tick, forever, by every node. Now a refusal doubles the wait (`relay::relay_retry_gap`: 20 s → 10 min) and marks that relay
to be tried last (`relay_refused`); a granted reservation
(`relay::client::Event::ReservationReqAccepted`, read by nothing before) resets
both. Among relays equally connected the order is a hash of this node's id and
the relay's (`relay::relay_preference`), so nodes spread over the anchors
instead of filling the first — after a start: a node reserves on the first relay it REACHES (the
reservation rides that connection, `connected` ranks first), so at start the places spread by which anchor
answers first and the hash orders the rest (pre-release review, 2026-11-16). **No reservation in offline mode**
(`try_activate_relay` returns first): a reservation dials the relay, and offline mode is air-gapped — the review
found every offline node without a public address dialling an anchor here, a leak older than #464 that #464
widened to every node. **Only the relay's ANSWER is a refusal**
(`relay::relay_refused_us`, read off `ListenerClosed`'s reason): libp2p-relay 0.21.1
closes the listener `Err(Error::Reservation(..))` when the relay answered with an
error, and `Ok(())` when the request's channel was dropped — our dial to the relay
failing (`DialFailure`) or its connection closing. The first build counted both,
and a relay restarting at a deploy backed every node off for up to ~5 min after it
was back (review, 2026-11-16); a relay that was only gone is asked again at the
next tick, as before #467. A circuit address closing clears the latch only
while no listener of ours is tracked: an older listener's close delivered after
the tick opened a new one cleared the latch for the live one, and the next tick
opened a third beside it. Prior art: go-libp2p's AutoRelay backs a candidate off
per peer after a failed reservation (`WithBackoff`) and drops it after
`WithMaxAttempts`. Tests `a_refused_reservation_backs_off_and_a_granted_one_starts_over`,
`nodes_spread_their_home_relays_and_avoid_the_one_that_refused`; the guard
`the_home_relay_is_reserved_on_reaching_a_relay_and_re_armed_on_the_tick` also
pins the back-off gate and the reset.

From the rules file (moved 2026-11-29):

Every node reserves once it reaches a bootstrap relay (`relay::HOME_RELAY`) and the liveness tick re-arms after a lost circuit, whatever its reachability. `relay::reason_to_reserve` is the one decision (a reachable anchor keeps none); `relay::bootstrap_relay` the one reading of a bootstrap entry as a relay (never this node). **The latch follows the relay LISTENER** (`relay_listener`). **A refusal backs off** (`relay::relay_retry_gap`, 20 s doubling to 10 min, reset by a granted reservation; only the relay's ANSWER counts, `relay::relay_refused_us`) **and the next try asks another relay** (`relay::relay_preference`: connected first, the refuser last, the rest by a hash of our id — never config order, #467). Never in offline mode; never depend on AutoNAT's "unreachable". "Direct" stays `publicly_reachable`, which counts no circuit.

## A hole punch offers our confirmed addresses, handed straight to DCUtR (2026-11-16, FUTURE_WORK #466)

**Seen.** The Australian peer reached this node through its home relay (#464) at 13:50:39Z and stayed there 50
minutes at 505 ms (direct it runs ~130 ms); the hole punch failed at 13:50:56 ("Giving up after 3 dial attempts").
This node was directly reachable the whole time — UPnP had mapped `171.97.115.249` TCP 8810 and UDP 8800, and the
India peer dialled that address directly at 13:05. The upgrade off a relay is DCUtR's job, and DCUtR had nothing
to hand Australia that it could dial.

**Why.** DCUtR's `CONNECT` carries address CANDIDATES only — what peers report seeing us at — never confirmed
external addresses (libp2p-dcutr 0.12 changelog: "exchange address candidates instead of external addresses";
0.14.1 `behaviour.rs`, `observed_addresses` = the `Candidates` LRU of 20, fed by `FromSwarm::NewExternalAddrCandidate`).
And libp2p-swarm 0.47.1 forwards a candidate to the behaviours only if it is NOT already confirmed (`lib.rs`,
`ToSwarm::NewExternalAddrCandidate` → `if !self.confirmed_external_addr.contains(&addr)`). UPnP confirmed the public
address at startup, before any peer reported it, so every later report of it was dropped: the one candidate logged
after the restart at 14:35Z was a LAN peer's view, `/ip4/192.168.1.53/udp/8800/quic-v1`. The better a node's
reachability, the worse its hole-punch offer. A peer whose NAT will not punch (Australia's: 2 of ~12 punches
succeeded on 11-16, before and after UPnP) had no way off the relay but a reconnect.

**The rule.** `offer_our_addresses_for_hole_punch` hands every confirmed direct internet address
(`relay::offer_for_hole_punch`: no circuit, a public IP or a DNS name) to DCUtR by calling its `on_swarm_event` with a
`FromSwarm::NewExternalAddrCandidate` — past the swarm's filter — when an address is confirmed and on every liveness
tick (30 s), so it stays among the 20 newest candidates, which DCUtR sends first. Only the reachable side's `CONNECT`
changes, so a peer on an older release dials it at once. A DIAG line names each address offered; another names each
candidate peers report, the rest of the list.

**Prior art.** go-libp2p's hole punch offers the host's own public addresses, NAT-mapped ones included; rust-libp2p's
switch to candidates (0.12) was for nodes with no confirmed address, where an observed one is the best guess.

**The first build was a no-op its unit test passed.** It raised the addresses through a small behaviour
(`ToSwarm::NewExternalAddrCandidate`); the swarm dropped every one, and the test checked only that the behaviour
emitted them. The live run showed it: no offered address in the candidate log. Gotcha #1122.

**Verified live** (main's build, 14:59:37Z): "hole punches now offer this confirmed address" for
`171.97.115.249` TCP 8810 and UDP 8800, the relay circuit left out. No peer came by relay in that run, so a punch
over the new list is still to be seen in a log.

**What a change must keep.** Handing the addresses to DCUtR directly, on confirmation and on the tick
(`our_confirmed_addresses_reach_the_hole_punch_and_stay_fresh`, which also refuses the swarm route), and the
predicate (`a_hole_punch_partner_is_offered_our_direct_internet_addresses_only`).

## A lost peer is looked up, and peer exchange names every peer in turn (2026-11-16, FUTURE_WORK #465)

**Seen.** A node that lost a peer redialled only the addresses it held (2-5 s, then +5, +15, +45, +120, +300 s,
then "treating it as departed") and its five-minute discovery tick dialled the same ones from the peer cache.
Kademlia never looked a lost peer up (only a chained run's next hop did), identify does not push a new address
(`push_listen_addr_updates` is off), and a peer-exchange answer — the one way a new address arrived — took the
first 20 public addresses in the registry's iteration order: every address of the first few peers, the same
peers in every answer, so a node late in that order was never named however often the anchor was asked. India
came back after 14 minutes by luck; the Australian peer, which cannot be dialled and returns only by dialling
us, did not come back once a rig on our public ports answered its dial under another identity and #155's rule
made it forget our address (gotcha #1123).

**The rule.** (1) A peer whose last connection closed and that had a direct internet address
(`lost_peers::worth_looking_up`: a direct transport, internet-reachable — never only private or a circuit) at
ANY Identify this run (`LostPeers::note_dialable`, kept apart from the registry entry: a stopping computer
reconnects for a moment on its way out and names only a private address, and judged from that last Identify
the loss was never looked up — the first build, caught by its probe) is noted lost on every last close,
whatever branch the close takes, and looked up in the DHT: `kademlia.get_closest_peers(peer)` a minute after the loss (the redial goes first), then
at a gap that doubles to an hour, for a day, at most four lookups a liveness tick, one in flight a peer, 256
peers remembered (`lost_peers::LostPeers`). libp2p-kad 0.48 lists in the answer only the peers its walk
REACHED, and the walk dials the target at the addresses its neighbours return — so an online peer is usually
connected by the walk itself; the answer's public addresses are dialled too, read by the one reader both
lookups share (`addresses_the_dht_found`: the target's own entries, public only, `dialable_from_here`). A
connection established forgets the peer. Never offline, never a peer cut off for its release — such a peer, and one
whose lookup is still running, is passed over by `LostPeers::due`'s REQUIRED `waits` and keeps its turn: chosen and
then skipped by the caller, its gap doubled with no lookup made and it took one of the tick's four (v0.3.294 review,
2026-11-17; gRPC's connection backoff likewise grows only per attempt). Residual
(review, 2026-11-16): a peer names its own addresses, so many throwaway identities, each naming a public one and
leaving, can push a real lost peer out of the 256 before its lookup — a matter of priority, not load (four
lookups a tick whatever arrives). (2) A
peer-exchange answer is built by **`helpers::pex_answer`**: at most `PEX_ADDRESSES_PER_PEER` (2) a peer — its
best as the registry ranks them, then its best over the OTHER transport where it has one (`a_peers_best_for_pex`:
QUIC ranks first, so a dual-stack peer was named by two QUIC addresses and no TCP one, nothing for a receiver whose
UDP is blocked — review, 2026-11-16), connected peers before the rest, a fresh random order every answer, at
most `PEX_ANSWER_ADDRESSES` (20) — ten peers an answer, every peer named within a few.

**Prior art.** go-libp2p's routed host looks a peer up in the DHT (`FindPeer`) when it has no address to dial;
Bitcoin Core answers `getaddr` with a random subset of its address manager, never a fixed prefix. BitTorrent's
PEX (BEP 11) sends what changed, a different design for a different swarm size.

**Cost.** A lookup is a walk of a few Kademlia requests; a lost peer costs ~30 over the day it is looked for,
a node at most four lookups a 30 s tick. Peer exchange's answer stays 20 addresses.

**What a change must keep.** **Probed 2026-11-16** (two test nodes on this machine, main's build, the first with UPnP so it had a public address): stopped for 150 s, it was looked up 61 s after the loss — the answer found nothing, it was down — and forgotten when it came back. The first build's probe caught a flap: the stopping computer reconnected for a moment, its last Identify named only a private address, and the loss judged from it was never looked up; "dialable" is now remembered from any Identify of the run. On one machine every node can dial every other, so the restarted node's own DHT walk reconnected the pair first every time; the case this is for — a computer nobody can dial, looking for one that moved — shows on the swarm once its computers run this release. Tests `a_lost_peer_is_looked_up_after_a_minute_then_less_and_less_often`,
`a_found_or_long_lost_peer_is_not_looked_up`, `a_tick_starts_a_few_lookups_and_the_list_is_bounded`,
`only_a_peer_with_a_direct_internet_address_is_looked_up`, `a_peer_that_flapped_on_its_way_out_is_still_looked_up`,
`a_peer_exchange_answer_names_many_peers_a_few_addresses_each`,
`every_peer_is_named_by_some_answer_and_connected_peers_come_first` (red with the old order and no per-peer cap).

From the rules file (moved 2026-11-29):

A peer that named a direct internet address at any Identify this run (`lost_peers::worth_looking_up`, remembered by
`note_dialable` apart from the registry) is noted lost on its last close, whatever the branch, and looked up in the DHT — `get_closest_peers`, whose walk dials it — a minute after the loss, then at a gap doubling
to an hour, for a day (`network::manager::lost_peers::LostPeers`, four a liveness tick); both DHT lookups read
their answer through `addresses_the_dht_found` (public only). A peer-exchange answer is built ONLY by
**`helpers::pex_answer`**: two addresses a peer (its best, then its best over the other transport), connected peers first, a new random order each answer — never the
registry's own order, which named the same few peers in every answer. → `docs/invariants/network.md` § "A lost
peer is looked up, and peer exchange names every peer in turn"

## Offline mode dials nothing on the open internet (2026-11-17, FUTURE_WORK #468)

**The rule.** `network::transport::OfflineGate` is the one place offline mode stops an outbound connection: while
`credits.offline_mode` is on, a dial of an address `pool::invite::multiaddr_is_internet_reachable` calls the
internet (a public IP, or any DNS name) fails at once with `OfflineRefusal`, before a byte is sent, whichever
behaviour asked for it. The switch is read at each dial, so the dashboard's toggle applies to the next one.

**What it replaced.** Offline mode ("air-gapped: no internet, mDNS only") was enforced per dial SITE: the bootstrap,
cache and discovery dials, the lost-peer lookup and the relay reservation each checked the switch; peer exchange,
the connection-race redial, a chain's next hop, the relay-provider dials and Kademlia's own walks did not — and a
LAN peer names public addresses in Identify and in peer-exchange answers. Probed 2026-11-16
(`~/swarmllm-gate/deep/offline468/probe468.sh`, main's build): the live node and the Proxmox node on this LAN
dialled the offline test node B in, and B connected OUT to the internet anchor (212.132.104.177) and a peer in Italy
(95.233.105.157), and had a SYN open to a third test node's declared public address (TEST-NET 203.0.113.7) in 27 of
280 samples (`probe468_before.out`).

**Why the transport, not a behaviour or `dial_checked`.** `dial_checked` cannot see a dial's addresses
(`DialOpts::get_addresses` is crate-private in libp2p-swarm 0.47.1) and behaviours add theirs after it. A
behaviour's `handle_pending_outbound_connection` sees only the dial's own addresses — Kademlia and Identify answer
with their own tables (libp2p-swarm `lib.rs:458-469`, libp2p-kad 0.48 `behaviour.rs:2246-2258`), so a peer-only dial
shows it an empty slice — and `handle_established_outbound_connection` runs after TCP, noise and yamux have talked to
the far end. Prior art: go-libp2p's `ConnectionGater.InterceptAddrDial(peer, addr)`, asked for every address before
it is dialled; rust-libp2p has no gater (`allow_block_list` and `connection_limits` judge peers and counts).

**Where it sits.** OUTSIDE the name resolver: inside it the gate would see the resolved address after the lookup had
left the machine, so a `/dns*` dial is refused offline (mDNS names a peer by its address). INSIDE the relay client: a
circuit dial becomes a dial of its relay hop (libp2p-relay's client asks the swarm to dial it), which comes back
through the gate. The builder cannot place it there through `with_tcp` / `with_dns` (each wraps what came before),
so `swarm_transport` builds the stack by hand — TCP exactly as libp2p 0.56's `with_tcp` (`builder/phase/tcp.rs`:
nodelay, `V1Lazy`, noise, the metered yamux), QUIC with BBR and its connection metered, `or_transport` in that order,
the system resolver, the gate — handed to `with_other_transport`; the relay client and the bandwidth metrics wrap it
as before. A refusal is `TransportError::Other` carrying `OfflineRefusal`, never `MultiaddrNotSupported`, which an
`or_transport` passes to the next transport and the log reads as a missing protocol. It counts as a failed address:
Kademlia forgets it, right for a computer that cannot reach it. Once the switch is off the liveness tick rejoins at
once — cached peers, the bootstrap list, a Kademlia bootstrap (`rejoin_the_swarm_after_offline`, #564). Until
2026-12-07 this said "the discovery tick dials the bootstrap list again"; it dialled only the peer cache, five minutes
later, and the bootstrap retry stood down as soon as a LAN peer was connected, so a node started offline reached the
swarm again only after a restart.

**"The open internet"** is the predicate AutoNAT and the lost-peer lookup already share. Allowed: RFC 1918, loopback,
link-local, CGNAT 100.64/10 (Tailscale), IPv6 `::1`, `fe80::/10`, `fc00::/7`. So the guarantee is "no address on the
open internet", NOT "no packet crosses the internet": a VPN or overlay network this computer joined (a tailnet, a
company VPN handing out 10/8) counts as its own network, and its tunnel carries the packets over the internet
(security review, 2026-11-17) — a pool reached over Tailscale is a supported setup, so the ranges stay allowed and the
words say so. Judged public, so refused offline (fail closed — the review checked each): a LAN peer's GLOBAL IPv6
address (an IPv6-only LAN with global addresses needs its peers' v4 or ULA addresses), multicast, 240/4, 198.18/15,
192.0.0/24, an IPv4-mapped IPv6 address, NAT64 `64:ff9b::/96`, 6to4, Teredo.

**Arrivals and connections already open.** A connection ARRIVING from such an address (a port the router still
forwards — offline mode leaves UPnP as booted — or a peer that knew our public address from before) is dropped in the
gate's `poll` as the transport hands it up, before noise: after TCP's own handshake, or one QUIC round trip, as
go-libp2p's `InterceptAccept` is placed. One open before the switch was turned on — it would go on carrying gossip,
lookups, requests, and new relay circuits through an open relay connection (libp2p-relay dials only when it has no
connection) — is closed by the liveness tick (`NetworkManager::close_internet_connections_while_offline`, same
predicate, over `peer_remote_addrs`: one record a peer, its newest connection, so a peer whose newest connection is on
this network keeps an older one to the open internet until it closes). Probed (`toggle_probe.sh`, a fresh node
connected to the swarm, then a pool and offline mode switched on through the API): its Italian and German
connections closed by the sweep within the tick, 0 connections to the open internet after, 52 dials and 2 arrivals
refused in 45 s, the two computers on this LAN kept.

**Cost.** One atomic load per dial; a refused dial sends nothing. An offline node beside online LAN peers refused ~2
dials a second in the probe (debug log only) — the LAN peers keep naming the swarm's addresses.

**What a change must keep.** Probed on the gated build (`probe468_after.out`): 0 of 283 samples with a SYN open to
203.0.113.7, 205 refusals logged, no outbound connection to a public address, and B still reached the live node, the
Proxmox node and the third node over this LAN. An online node on the new stack reached the anchor by its `/dns4` name
(`dnscheck.sh`). Tests: `offline_mode_dials_nothing_on_the_open_internet`, `the_switch_is_read_at_every_dial`,
`an_offline_node_reaches_this_network_and_refuses_the_internet` (all three red with the gate disabled), and
`the_rows_add_up_to_the_transport_totals_on_tcp_and_quic`, now on `swarm_transport`;
`offline_mode_drops_a_connection_arriving_from_the_open_internet` and
`offline_mode_closes_the_peers_reached_over_the_open_internet` (each red with its mechanism disabled).

From the rules file (moved 2026-11-29):

`network::transport::OfflineGate` refuses, while `credits.offline_mode` is on (read at each dial), every dial of an address `pool::invite::multiaddr_is_internet_reachable` calls the internet (a public IP or any DNS name) before a byte is sent, whichever behaviour asked. It sits OUTSIDE the resolver and INSIDE the relay client, in `network::transport::swarm_transport`, the one builder of the TCP + QUIC + DNS stack: never add a transport around it in the manager (`.with_tcp(`, `.with_quic()`, `.with_dns()` there fail `every_transport_the_node_builds_is_metered_by_protocol`), never gate per dial site. Refused with `OfflineRefusal`, never `MultiaddrNotSupported`. An ARRIVING connection from such an address is dropped before noise; one open before the switch is closed by the liveness tick (`close_internet_connections_while_offline`). A VPN or overlay range (Tailscale's 100.64/10) counts as this computer's own network — never describe offline mode as "no packet crosses the internet". Prior art: go-libp2p's `ConnectionGater.InterceptAddrDial` / `InterceptAccept`.

## "Local network only" reaches no internet over HTTP either — one gate, where every client is built (2026-12-07, #564)

**The rule.** Every reqwest client this node builds comes from `http::build_client` /
`http::build_client_resolving_with`, which wrap whatever resolver the client keeps in `http::OfflineGated`, read at
every lookup: while `credits.offline_mode` is on, a name outside the machine's own network (not `localhost`, `.local`,
`.home.arpa`, `.internal`, or an address `pool::invite::ip_is_internet_reachable` calls local) is refused with
`http::OfflineRefusal` BEFORE it is looked up, and any internet address a lookup of a local name returns is dropped.
Guards: `no_client_picks_its_own_resolver` (no `.dns_resolver(` outside `http.rs`) and `every_client_is_built_here`
(no `Client::builder(`, `reqwest::Client::new(` or `reqwest::get(` in production code outside `http.rs` and the CLI).
The daemon registers the switch once (`http::read_offline_mode_from`, a `Weak` to its state); unregistered — a unit
test, the CLI — it reads as off.

**What it replaced.** #468 gated libp2p's transport, and reqwest is not libp2p: with offline mode on, the update check,
the GitHub star count, the country lookup (ip-api.com, Cloudflare) and every cloud provider still reached the
internet, because none of them asked the switch. Gating each is the per-site pattern #468 found leaking; the factory
is the choke point, so a client added later is gated without knowing it.

**The other doors, each with its own words.** Routing: `pool::scope::allowed_node_set` scoped only private mode, so a
holder the DHT named on the internet was planned, its dial refused at the transport, and the request failed as "not
enough capacity" — offline mode now scopes it too (`home_scope`), refused as `LocalNetworkOnlyUnavailable`, which
names the switch. Cloud: `api::providers::cloud_refusal` refuses every provider name as `NeedsTheInternet` (private
mode lets an owner's own cloud choice through; this switch cannot). A pool device's HTTP fallback is written with an
address no resolver sees: `peer_forward::peer_http_url` takes a REQUIRED `Reach`. The update loop treats the switch
as "off" and the manual check refuses in words; the country lookup returns at once. The network manager read the boot
snapshot (`config.pool.offline_mode`) at two sites; the Dashboard keeps the switch in `node_modes`, which wins at boot,
so both read the live atomic.

**A URL written with an address meets no resolver** (hyper connects to a literal directly), so two more halves
(security review, 2026-12-07): a REDIRECT is judged by the client's redirect policy, which `build_gated` sets
(`redirects_under_the_gate`: offline, a host outside this network is refused; otherwise reqwest's default of 10) —
reproduced before the fix, a local server's 302 to 203.0.113.9 was dialled; and a cloud provider's own address (a
custom `base_url` may be an IP) is never asked while the switch is on — the chat paths (`cloud_refused_for`), the
catalog refresh (`fetch_provider_models_inner`) and the health probe (`probe_provider_health`, each provider shown
`unreachable`) stand aside first. A program this node starts is outside the gate altogether: the `claude` CLI behind
the subscription is reached only past `cloud_refused_for`, and a dashboard Claude Code session asks the switch when it
opens and at every message (`claude_session::handlers`). The guards' scan once cut each file at its first `#[cfg(test)]`, so a test-only
field hid most of `update.rs`; it now cuts at the first `#[cfg(test)] mod`.

**Not covered.** An HTTP proxy configured on the machine is resolved in the target's place; a keep-alive connection
opened before the switch may carry one more request within reqwest's idle window, and a transfer already running when
the switch is turned on runs to its end; a name with a local suffix (`.local`, `.internal`) goes to the machine's own
resolver, which may ask a DNS server upstream — the answer is still held to this network's addresses.

**Prior art.** Ollama put local-only behind ONE switch (first "airplane mode", now "Cloud" off, `OLLAMA_NO_CLOUD`) —
the shape taken. Syncthing has none: its answer is three or four settings with traffic still seen leaving, the
failure the choke points avoid. reqwest's `ClientBuilder::dns_resolver` is the one hook every connection's address
passes through.

**What a change must keep.** Tests: `offline_an_internet_name_is_refused_before_it_is_looked_up`,
`offline_a_local_name_resolves_to_its_local_addresses_only`, `the_switch_is_read_at_every_lookup`,
`a_client_from_the_factory_is_refused_offline`, `offline_a_redirect_to_an_internet_address_is_refused`,
`local_network_only_reaches_this_network_and_never_the_internet`,
`local_network_only_never_aims_at_a_devices_internet_address`, the "Local network only" half of
`private_mode_and_a_kept_model_refuse_the_cloud_for_a_model_of_the_swarm`, and
`local_network_only_is_set_alone_kept_and_announced_once`.

## A linked computer's settings change only from its pool's owner, straight from it (2026-12-07, #565)

**The rule.** A pool's owner reads and changes a member's settings from its own dashboard
(`GET`/`PUT /api/pool/devices/{id}/settings`) with `SwarmMessage::DeviceSettingsAsk`, answered by
`DeviceSettingsAnswer` — gated at the SENDER on `features::DEVICE_SETTINGS` (bit 53), never relayed
(`is_relay_eligible` lists neither) and dropped by the dispatcher unless it arrived `Direct` with an
authenticated sender. The member (`pool::device_settings::answer_ask`) acts only when that sender IS its
pool's id; changes only `DeviceSettingsChange`'s eight settings (`deny_unknown_fields`: dashboard access,
relaying for strangers, keys and the pool itself are refused, never ignored); applies them through
`admin::save_and_apply_config_update`, the same function as its own `PUT /api/admin/config`; and refuses a
change whose `issued_at_ms` is not above the last one it applied from that owner (stored per owner in
`node_modes`). The owner's `issued_at_ms` is its clock but always above the last it sent, stored too, so a
clock set back never makes its next change look old.

**Why no signature.** A node id is the Ed25519 key the connection authenticated (`network::transport::
peer_id_to_node_id`), so a direct message's sender is already proven — what `CancelInference` and
`HopTimings` rely on. A relayed body is opened as its origin's only when the origin signed it
(`relay_seal::Opened::Proven`), and an owner never relays these kinds. The pool's other messages are
signed because they travel by gossip, where the sender is not the author. The design entry had proposed a
signature; reading `peer_id_to_node_id` showed it would prove the same fact twice.

**Why a counter.** The connection stops a stranger replaying an ask; it does not order two asks sent over
different streams. Two quick saves from two tabs could land in either order, and the older would undo the
newer — WireGuard keeps a counter per key for the same reason. Guard:
`an_owners_change_is_applied_once_and_never_undone_by_an_older_one`.

**Who the owner is must be proven too.** The rule is only as strong as `pool_state.pool_id`, set when the
device joins. Before #565 a device that pasted an invite code auto-accepted ANY pool's invitation bound to the
code's hash, and that hash travels in the device's own gossiped `JoinRequest`: any computer that heard it could
answer first with an invitation to a pool of its own (sweep R65 judged the code hash only from the owner's side).
With remote settings that would have made a stranger the administrator of the device. The `swarmpool://` code
carries the owner's pool id inside its encryption; the device pins it (`pool::manager::JoinIntent`) and
auto-accepts only that pool's invitation bound to that code. The bare 8-character code names no pool and is
refused (`invite::WHOLE_CODE_NEEDED`); nothing showed it to anyone. Tests:
`auto_accept_rejects_invitation_with_mismatched_code_hash` (a heard hash under another pool),
`a_short_code_that_names_no_pool_is_refused`. Prior art: Syncthing pins the device ID it was given when pairing;
Magic Wormhole binds the code to its peer with PAKE.

**A waiter leaves with its ask.** The owner's `pending_device_settings` entry is removed by a drop guard
(`WaiterGone`), so a dashboard that closes its request mid-wait leaves nothing behind
(`an_ask_given_up_mid_wait_leaves_no_waiter_behind`). A refusal to save names no file of the device's; the
reason stays in its own log.

**One save at a time.** `save_and_apply_config_update` holds `CONFIG_SAVE` across its read-modify-write of
config.toml: a change from the owner and one made on the computer itself can now arrive together, and the
second would otherwise build on a file the first had not yet written.

**What it replaced.** My Devices showed a contribution slider per member. `PUT /api/pool/contribution`
stored `PoolMembership::contribution_level` in the owner's pool state, which reached the member only inside
`StateGossip`, and nothing on the member read it — a control that did nothing (field report: "you can't
enable/disable auto manage, set disk limits etc."). The field, the endpoint and the pool command are gone;
an older owner's gossip still carries the field, which serde ignores.

**What the panel reads.** The answer carries `admin::device_settings_of`, which `GET /api/admin/config` also
uses for the same eight keys, so the owner's panel and the computer's own describe them alike; guard
`the_list_is_what_a_device_reports_and_what_its_own_dashboard_takes`. The panel sends only what differs from
the answer it showed (`App.settings._changedFields`), never a default it was not asked about.

Prior art: Plex (the owner's app picks a server and edits that server's own settings, stored on it),
Portainer (one UI, many agents), GPUStack (none — each worker set up on its own machine).

## ACK-Timeout Fast-Fail for rr Sends

`SendDirectMessage` carries `delivery_request_id: Option<uuid::Uuid>`.
When `Some(uuid)`, the `pending_rr_observability` entry inserted in
`handle_send_rr_message` carries that uuid; the 10s
`RR_ACK_TIMEOUT_SECS` sweep in the network manager closes
`streaming_token_txs[uuid]` if no Response or OutboundFailure event
fires (libp2p rr can silently drop sends under load — observed and
documented). Caller sees Err in ~10–20s instead of `FIRST_TOKEN_TIMEOUT`
(120s). Fire-and-forget rr paths use `None`; streaming paths
(`remote-generate` fast path) MUST set `Some(uuid)`. Pair with the
`is_transient_remote_failure` retry in `dispatch_single` so a single
silent-drop transparently re-routes to a different holder.

**A relayed send too, and an ACK is the TARGET's (2026-12-15, FUTURE_WORK #610).** A send
to a peer reached only through an application relay (`try_relay_send`) was recorded
without its delivery id, and the relay acknowledged on RECEIPT, then forwarded — or
dropped at `debug!`: forwarding off, rate-limited, not the first hop, the target not
connected — while a target whose dispatcher could not take a hand-off, relayed or direct,
acknowledged it all the same. Every one read as delivered at the sender, and the caller
waited out its first-token budget: 849 s on 2026-12-15, a split delegated to a head
reached through the IT relay, nothing back in 7 minutes. Circuit relay v2 answers the
other way — the relay's `STATUS:OK` to the initiator follows the destination's
(`specs/relay/circuit-v2.md`). Now: `handle_relayed_envelope` returns
**`relay::RelayHop`** — `Taken` (the target's dispatcher took it: ACK), `SentOn(id)` (the
hop is held on the onward send's `PendingRrSend::answer_upstream` and answered with the
target's ACK only, `answer_for_upstream`), `NotTaken` (the channel is dropped: the stream
closes and the sender fails the send at once, an `OutboundFailure` every release already
reads); a direct `RemoteGenerateRequest` the dispatcher dropped is left unanswered the
same way. The sender tracks a relayed send with one ACK deadline per hop. Bounds: a hop
is let go after `RELAY_ANSWER_WITHIN_SECS` (180 s) — held to the sender's own 600 s
request timeout it would expire as a `Timeout`, silence against the RELAY's connection
(`failure_counts_as_silence`) — and at most `MOST_HOPS_HELD_PER_PEER` (16) are held per
peer, each an open stream of the 100 a connection carries; past it a relay acknowledges
on receipt as before. Nothing new crosses the wire; an older relay still ACKs on receipt.
**A relay that will not carry it is passed over, once** (the security review, 2026-12-15):
a closed stream from a relay is charged to the TARGET by the caller
(`record_peer_delivery`; two in a row eject it from the model's plans) — so a stale learned
route, or a relay in metered hold or at its rate limit, would have ejected a healthy
target in seconds, and the route was forgotten only once no relay at all was connected.
A relayed hand-off keeps its message (`relay::RelayedHandOff`); left unanswered, the
route through that relay is forgotten (`forget_route_through`) and it goes once more
through another (`relay_hand_off_again`) — or, with none, over the connection A holds to
the target (a circuit through a relay that carries no envelopes, as `send_one_rr_message`
falls back) — before the caller hears. Past its ACK deadline it is never
resent (it may still arrive) — only the route is forgotten. **Corrected 2026-12-16 (the
.347 review's open item (a))**: "a closed stream means nothing was forwarded, so the copy
cannot run twice" holds for a relay that REFUSED, not for one whose onward hop ended after
the target took the message — the target acknowledged past the relay's 180 s hold, or a
connection dropped between its acknowledgement and the sender. The resend is byte for
byte the first message, and the target's admission keyed nothing by request id (a code
trace: `RemoteGenerateRequest` in `dispatch/mod.rs` passed the per-peer slot, the owner
check — the same sender is `Owner` — and the semaphore), so it ran the reply twice, and
the requester's `StreamReassembler`, which drops a token only by sequence number, could
splice two sampled generations into one reply. Now the target remembers each hand-off it
runs by (request id, sender, digest of the message as it arrived)
(`dispatch::hand_offs_running::claim`, BEFORE every admission gate): the same message
again is taken and left to the run answering it — never refused, which would fail that
reply — while a different message under the same id (a continuation, which can go back to
the same peer under the same id) runs as before; another sender's holds no place (the owner
check refuses it, #512). Prior art: the idempotent receiver (Enterprise Integration
Patterns) and Stripe's idempotency keys (same key + same parameters → served once).
Tests `hand_offs_running::tests::*`. The deliberate omission is
logged once a window per peer at `debug!`, never a `warn!` per request a sender can make.
Tests `a_relay_that_cannot_reach_the_target_leaves_the_hop_unanswered`,
`a_relay_passes_on_only_the_targets_acknowledgement_and_in_time`,
`a_hand_off_its_relay_would_not_carry_forgets_only_that_route`, and the `RelayHop`
asserts in `a_relayed_envelope_is_dispatched_only_when_its_origin_is_proven`. **End to end**
(`examples/relay_rig.sh`, 2026-12-15): A reaches B by a circuit through R1, which carries no
envelopes; the only envelope relay, R2, cannot reach B. The fix answered in 7.6 s — R2 left
the hop unanswered, A sent it over the circuit, B replied; see FUTURE_WORK #610 for the
control arms.

## A connection the swarm DENIED is forgotten by request-response (2026-10-02)

The vendored request-response records a connection when it is handed one
(`handle_established_*_connection`), BEFORE the swarm decides to keep it; the
per-peer cap (3) then denies some, reported as `ListenFailure` / `DialFailure`,
never `ConnectionClosed`. **`forget_denied_connection` drops the entry and fails
its requests on both.** Remembered, a ghost had nothing pending and so won every
send made while the real connections each had one outstanding — every burst lost
its tail, silently, until the 600 s timeout. This is the "silent drop under load"
the section above works around. A behaviour that keeps per-connection state must
clean up on those two events as well as on a close.

→ `docs/invariants/network.md` § "A connection the swarm denied is forgotten"

## A connection that just died is not a peer that stopped answering (2026-10-16, FUTURE_WORK #290)

`NetworkManager::note_rr_failure` closes a connection after a run of request
failures (20, or 8 after 90 s with no answer at all). It exists for ONE
condition: libp2p keeps a TCP+yamux connection up indefinitely while every
request on it times out, and the scheduler reads "connected" as "alive". The
thresholds were measured on runs of such failures (the anchor's worst healthy
run 5, departed peers 34-121).

It counted every `OutboundFailure`, and a connection the TRANSPORT loses fails
every request in flight on it at once — QUIC (quinn) reports `ConnectionLost` as
`io::ErrorKind::NotConnected`, yamux a write on a closed connection as
`WriteZero` and a read as EOF — and request-response delivers those failures
BEFORE the swarm's `ConnectionClosed`, the event that resets the count. Twenty
requests in flight were therefore "twenty unanswered". The live node's log on
2026-10-16: 16 warnings in half an hour, 14 sharing their microsecond with an
`io_error` close, 11 of the 14 logged failures "connection lost". One close
(`reason=clean_close`, `remaining=0` after an `io_error` with `remaining=1`) was
the guard taking down the peer's OTHER, healthy connection: `disconnect_peer_id`
closes all of them.

**`failure_counts_as_silence`** now decides, inside `note_rr_failure` so no
caller can skip it: `Timeout` counts, and `UnsupportedProtocols` as before
(permanent — nothing to wait for); a closed connection, a failed dial and every
I/O failure do not. Lighthouse's peer manager makes the same cut
(`handle_rpc_error`: "No penalty for a graceful disconnection"; an I/O error is
tolerated because "this could their fault or ours"). A dead TCP return path
still times out, so the condition the guard was built for is still caught.
What is not shown: that a false close ever cost a request. The fleet's warning
count after the release is the check.

→ `.claude/rules/arch-network.md` § "A request failure closes a connection only when it means silence"

## A split token crosses on the pipeline stream, keyed by (request, peer) (2026-09-27)

`inference.persistent_pipeline_stream` is 2.4x per token on a 412 ms link (1.19 →
2.85 tok/s, A-B-A in one binary) but stays OFF: a healthy peer stalled reading a
prompt pass on it in the 4-node rig, and the path has no receipt ACK (#133).
Streams are keyed by **(request, peer)** — keyed by request alone, a second
remote peer's forward went down the first's stream. Measure a per-message cost
on a REAL link, never loopback — and run the failover rigs before any default flip.

→ `docs/invariants/network.md` § "A split token crosses on the pipeline stream"

## A substream sends with its protocol proposal; a ping sample is a COST, a distance is converted (2026-09-27)

The swarm negotiates every substream it opens with multistream-select **V1Lazy**
(0-RTT for one offered protocol; `SWARMLLM_SUBSTREAM_V1=1` restores V1 for an
A/B). Under V1 each request-response message waited a round trip for the
protocol confirmation, so every split token paid one extra. Wire-identical for
the listener: older peers need nothing.

It halves every exchange sample, the PEX ping included. **`PeerInfo::latency_ms`
and ACK samples are COSTS** — routing, the hand-off bound and deadlines read them
raw and should move. **A reader that means DISTANCE goes through
`network::manager::physical_rtt_ms`**: the LAN heuristic (`exchange_says_lan`,
a privacy boundary — private mode admits LAN peers) and the coordinate
(`observe_network_coord`). Never compare a raw sample to a distance constant.

→ `docs/invariants/network.md` § "A substream sends with its protocol proposal"

## A split keeps its conversation's prompt between turns (2026-10-09, FUTURE_WORK #10)

> **A worker gone is believed to hold nothing (2026-12-23, #715).** The openings a segment keeps live in its worker's
> memory. This node's own were still believed after five idle minutes had unloaded the worker: the plan priced a second
> turn's prompt at 51 ms, the pass was refused (`PromptCacheMiss`), the whole prompt was read again, and the first word took
> 2.5 s. `ModelProcessPool::set_worker_gone_hook` → `split_prompt_cache::forget_what_a_node_held`, said wherever a worker
> ends (`after_worker_gone_charge`). A PEER's worker that went is still learned from its refusal: one more round trip,
> beside a load that takes seconds. Test `a_worker_gone_is_believed_to_hold_nothing`.

`pipeline::split_prompt_cache` is the coordinator's half; the plan is
`docs/plans/split_prompt_cache.md`. A prompt pass of a split — two or more
segments, every remote one advertising `features::SPLIT_PROMPT_CACHE` (bit 20),
no image, nothing pre-embedded, no tensor-parallel group, a tokenizer on the
coordinator and a prompt of at least two 64-token blocks — carries a
`PromptCacheHint`: the key of every full block of the prompt, and `resume_at`,
the longest block-aligned opening short of the whole prompt that EVERY segment
of this plan is believed to hold. Each segment restores that opening from its
own store, computes the rest, stores the prompt's blocks and answers how many it
kept; the coordinator believes that next turn.

**What it replaced.** An agent re-sends the whole conversation every turn, and
each segment's cache for a request is released when the request ends, so every
turn re-read the whole prompt through every segment: ~79 MB of hidden states per
hop and ~50 s of wire per turn at 25 Mbps on a 14B, before any compute; one field
report spent 847 s re-reading.

**How the systems with more scars do it, and what that changed here.**

- **vLLM's automatic prefix caching** names a block by hashing its tokens AND its
  parent's key, so a key names the whole opening up to it — `chain_keys`. The
  hash is KEYED with a secret of this process (`blake3::Hasher::new_keyed`): a
  segment holds names it cannot turn back into text, so the middle of a
  boomerang learns nothing it did not already see, and two coordinators' entries
  never meet. Not persisted: after a restart the old entries are never named
  again and age out of the segments' caches, and the belief table — in memory
  too — starts empty.
- **vLLM-Ascend KVPP**: each pipeline stage keeps its own cache. A segment here
  holds only its layers' K/V, so its entries are its own, keyed by
  `SplitModel::kv_model_key` (the layer range included).
- **Prefix-aware routing in a P2P network** (arXiv 2606.17059): stale cache
  metadata costs misses, never wrong output. So the coordinator keeps an
  OPTIMISTIC belief table — (segment node, model, layer range) → the chains that
  segment said it stored, eight per segment — and sends no probe: a hit costs
  nothing extra, a miss one prompt pass.

**The wire.** Two additive trailers, both gated at the SENDER: the forward's
`0x0D` (`block_tokens u32 | resume_at u32 | n u32 | n × 32-byte keys`, at most
`PromptCacheHint::MAX_KEYS` = 8,192 keys; truncated or oversized input decodes as
no hint) and the result's `0x09` (`prompt_blocks_stored u32`). The forward
trailer is bound in `build_layer_forward_aad`, so a relay cannot strip or alter
the keys of an encrypted forward. While a prompt is being kept the pass is not
chained, so each segment's answer — and its stored-block count — comes back to
the coordinator; a hop hands no hint onward (2026-12-26, below).

**A miss is a retry, never a penalty.** A segment that no longer holds what it
was believed to (evicted, restarted, never stored) refuses with
`SwarmError::PromptCacheMiss` before computing anything — the forward carries
only the positions after `resume_at`, so computing it would be silently wrong.
The class survives the worker's and the network's string hops through
`reclassify_flattened_error`; the coordinator forgets every segment's belief and
sends the prompt again from 0, once. That pass restores nothing, so it cannot
miss. `failure_is_penalty_worthy` lists the variant as local-only: the peer did
nothing wrong.

**Failover.** A resumed pass never sent `0..resume_at`, so it marks every
segment's retained history unrestorable: a mid-reply takeover would replay from
a hole. `failover_segment` refuses a stand-in for a resumed PROMPT pass (a
stand-in holds no entries) with the miss, so the retry from 0 runs instead, and
plans the stand-in there as usual. A failure later in such a reply is continued
by the router (`continuation_after`, #236). The retry from 0 does not clear the
mark — a request's retained history is released in one place
(`per_request_state_is_released_in_one_place`) — so a request that missed gives
up the replay too.

**What a change must keep.**

- The head is sent the prompt's TOKEN IDS from `resume_at` (packed as a
  multi-position input), never the text: the keys were made from the
  coordinator's ids, and text re-tokenized at a resume point can split
  differently.
- Every remote segment advertises the bit, or nothing is kept: an older peer
  would compute a forward that starts mid-prompt as though it started at 0.
- `SWARMLLM_SPLIT_PROMPT_CACHE=0` sends every prompt pass whole — the A/B arm.
- Rig: `split_rig.sh splitcache` (two turns through A → B; `MISS=1` restarts B
  between them; checks `resumed_from` on A and B's `HIT on a split's stored
  prompt`).
- **A segment keeps a peer's keys bound to the computer that sent them**
  (2026-12-15, FUTURE_WORK #433 (4)): `split_prompt_cache::bind_keys_to_sender`
  turns each key into `H(sender ‖ key)` (BLAKE3 `derive_key`) where a PEER's
  keys reach this node's worker — the forward's hint in `handle_layer_forward`
  (the sender the CONNECTION proves; none → no keys, so a resume is a miss) and
  a `KeepReply` in `keep_reply_for_its_owner`, honoured only from the request's
  recorded coordinator (`CancelFrom::Owner`; a hand-off originator's keep is a
  cancel). Sound because a kept prompt pass is never chained: its sender IS
  its coordinator — and since 2026-12-26 a hint on a pass that IS chained, or
  names another coordinator, keeps and finds nothing
  (`dispatch::layer_forward::keeps_prompts_for`): a hop used to hand it on, and
  the next one bound it to that HOP, so a computer that had once seen A's keys
  could send A a chained pass carrying them and be served from what A keeps
  further on, under A's own name (security review of #763's tables). The keyed secret stops a stranger naming a chain, but every
  segment of A's plan sees A's keys on the wire, and before this one that later
  coordinated through a segment it shared with A could present them: resume
  from A's prompt, or replace A's entry with rows of its own (A's next turn
  would read wrong KV). **Never bind to a claim in the message**: the first
  version bound to the named coordinator (`requester_node_id`, cleartext
  anyone writes) and its security review showed the attack still worked by
  naming A. The same review closed two doors beside it: a hand-off originator
  no longer ends a conversation recorded for ANOTHER coordinator
  (`cancel_is_the_owners`), and a hand-off under such a request id is refused
  at dispatch. Tests `a_chain_key_names_a_prompt_only_for_the_computer_that_coordinates_it`
  (red with the sender left out of the hash),
  `only_the_conversations_owner_may_cancel_it_here` (red with the originator
  overriding `NotTheOwner`). Prior art: WireGuard binds a session to the
  peer's static key; a QUIC connection id belongs to one connection.

**Measured (2026-10-09, Llama-3.2-3B split A → B on the processor, one binary)**: turn 2
of an agent conversation (2,306 prompt tokens) took 7.1 s and 8.2 s with the cache on against
65.2 s off; a miss (B restarted) re-read from 0 and answered in 70.2 s. Replies scored against
llama.cpp: on moved at one 0.067-logit near-tie, ranks ≤ 2 like off. `docs/plans/split_prompt_cache.md`
§ Measured.

### A finished reply is kept with its prompt (2026-12-15, FUTURE_WORK #433 (3))

A turn stored only its prompt, so the next turn read the previous reply again with its own question — the
part of an agent's conversation that grows fastest. Prior art: SGLang's `cache_finished_req` stores
`(origin_input_ids + output_ids)[:kv_committed_len]` (PR #16521 fixed a regression that kept only the prompt);
llama.cpp's slot keeps its generated tokens; vLLM caches full decode blocks. The detail taken is the COMMITTED
length, never the reply's.

- **What is kept**: the prompt and the reply but its last token, whose row no forward wrote, as the chain a
  prompt pass carries (`split_prompt_cache::reply_keep_keys`), from the GENERATED ids — a turn that re-tokenizes
  the reply differently misses from that block, never matches wrong text. At most `KeepReply::MOST_KEYS` (2048,
  131K positions): a key is ~130 bytes of JSON and a relayed message is sealed and re-encoded as a byte array
  (~3.5x), under the 4 MB control frame where `PromptCacheHint::MAX_KEYS` (a binary trailer) is not; a longer
  conversation keeps its prompt only, never a shorter chain over a longer one.
- **What a segment knows**: not everything its cache holds — a chain check's rejected rows stay until the next
  forward's truncate, a tree's rows are in tree order. Every forward relies on `[0, where it began)` being the
  conversation, so the worker marks that (`KvCacheEntry::forward_began`, set after a successful compute at
  `min(draft_tree_from, index_pos)`, lowered by every truncate) and stores no further
  (`KvCacheStore::known_conversation`, also never past a flowing tree's skipped rows, `LiveRows::tree_start`).
- **Ordering**: the keep is SENT in place of the cancel (`release_request_on_peers`), and to this node's own
  workers before the release on the same ordered stream (`keep_reply_here` → `release_request_kv`), so nothing
  waits: the answers are believed in a task of their own. A worker takes the keep in order (unlike a cancel,
  which its reader marks at once): a forward queued ahead runs first, and the store sees its mark.
- **Who may send it**: only the request's owner, exactly as a cancel (`end_request_here` is both arms, #512);
  only to a peer advertising `features::KEEPS_REPLY`, an older one still gets `CancelInference`. `ReplyKept` is
  believed only for a keep this node sent, of the plan's segment of that exact range on the computer answering,
  and never as less (`note_reply_kept`); a lie costs one `PromptCacheMiss` re-read.
- **Security review (2026-12-15)**: no finding above Low. Fixed: the keep's worker fan-out was sequential (one
  wedged worker cost each after it a timeout, inside the dispatch loop) — now one `join_all` under one bound, as
  `notify_every_worker`; the log lines name the message. Left, pre-existing since #10: a chain entry on a segment
  is not bound to the coordinator that stored it, so a chain member that later coordinates through the same
  segment can present another coordinator's keys and replace that entry (FUTURE_WORK #433 (4)).
- **A/B**: `SWARMLLM_KEEP_REPLY=0` (the single-computer path reads the same switch). Rig: `split_rig.sh splitcache
  TURNS=5 REPLIES=real MAX_TOKENS=96`, both arms (each in `unshare -rnmpf --mount-proc` with `RIG_IN_NETNS=1`: the rig
  refuses while any other node's process is visible).
- **Measured (2026-12-15, Llama-3.2-3B, A shard 0 → B shards 1-3, both on the processor)**: turns 3-5 resumed 64 / 128 /
  128 positions past the prompt the turn before held (`SWARMLLM_KEEP_REPLY=0`: 0), A and B each kept 4 replies (turn 1's
  short reply added no whole block), turns 2-5 took 6.4 / 6.9 / 7.2 / 7.3 s against 6.5 / 7.8 / 9.1 / 9.2 s — the gap
  grows with the conversation — and all five replies were identical between the arms.
- **A one-line question keeps its reply too** (2026-12-26). A prompt under `MIN_BLOCKS` (128 tokens) is not kept by itself, and nothing behind it
  was: a chat's second turn read its first reply again, on every machine. `split_prompt_to_keep` now notes such a prompt
  for the reply's end, and `reply_keep_keys` keeps the two together once they fill `MIN_BLOCKS`. The prompt pass itself carries no hint, as before.
  vLLM and SGLang keep every full block, whichever side wrote it. A/B `SWARMLLM_KEEP_SHORT_START=0`.
- **Not for a model whose chains meet only whole** (#643, 2026-12-20; `split_prompt_cache::keeps_the_reply`). A
  segment holding a recurrent layer stores a chain only at its pass's save point (`PrefixCache::plan_chain_insert`
  answers 0 for a state short of its own position), so it keeps nothing of a reply, and the next turn resumes only at a
  chain EVERY segment holds whole (`ChainMatch::Whole`, `resume_at`). A segment of attention layers alone — the one-layer
  tail `[63,64)` #641 made common — kept the reply, and its belief (and its entry) then held the reply's chain in place of
  the prompt's: no common chain, the second turn read its whole prompt again (Qwen3.8-27B TH → AU → TH, 300-token
  replies: `resumed_from=0` on all three second turns, 10-11 s to the first word; the 12-20 #641 A/B's 40-token replies
  added no block, so it resumed at 1,984). vLLM's hybrid KV cache manager states the rule: a request's cached prefix is
  the intersection of every cache group's hit. A/B `SWARMLLM_KEEP_REPLY=always` (the keep as before); `0` keeps no reply
  on any model.
  **Measured 2026-12-20** (CUDA build of the fix, live node, ABBA, fresh node an arm, plan TH `[0,21)` → AU `[21,63)` → TH
  `[63,64)` in every arm, two conversations an arm of a 300-token reply then a one-sentence question; `~/swarmllm-gate/n1220/keep/`):
  with the keep (`always`) all four second turns resumed at 0 — first word 11.2-11.6 s, the turn 15.1-16.4 s, the tail kept 36
  blocks and `[0,21)` 0 each time; without it the second conversation's second turn resumed at 2,048 (both local segments
  restored 2,048 positions) — first word 3.43 / 3.34 s, the turn 7.15 / 7.11 s. The FIRST conversation after each start resumed at
  0 in both arms without the keep too: a second contributor (FUTURE_WORK #644, closed) — Australia's released worker
  answered `stored=Some(0)` on the one pass that asked for a block drafter's rows past the save point, a save main keeps
  (`Capture::joined`).

- **A first conversation's opening is saved by every segment too** (2026-12-20, FUTURE_WORK #639 (1)). A model whose
  chains meet only whole restores at a position some pass SAVED, and a split's segments saved only near the prompt's
  end (`split_save_point`): a NEW conversation repeating an agent's instructions shares a chain with the first one's
  save only up to the user message, where no state is — so it read its whole opening again on every machine (the 27B
  field split's first turns are link-bound, #10's 12-19 note). The coordinator now names, on a first conversation's
  prompt pass of such a model, the whole blocks before its one user message (`PrefixCache::opening_save_point` read
  with its own tokenizer, `split_prompt_cache::opening_blocks`: at least `MIN_BLOCKS`, past `resume_at`, short of the
  save near the end), as `PromptCacheHint::opening_blocks` — the `0x18` trailer, AAD-bound, written by the one
  function the plaintext frame, the encrypted frame and the AAD call, and only where EVERY segment advertises
  `features::SPLIT_OPENING_SAVE` (decided in `split_prompt_to_keep`, stripped again at the sender gate,
  `stripped_unless_read`). Each segment's piece that reaches the point stops its pass there, saves, and goes on
  (`model_worker::split_opening_point` holds the peer's number to the hint's keys and its own piece, `checked_mul`);
  the entry is marked an opening (`PrefixCache::mark_chain_opening`) and no later save of the conversation replaces
  it (`Entry::replaced_by_chain`), eviction still applies. The coordinator believes it beside the chain
  (`note_opening_stored`, `OPENINGS_PER_SEGMENT` = 4 a segment), so `resume_at` finds it for any conversation whose
  chain repeats it. A save a segment could not make is believed anyway and costs one `PromptCacheMiss` re-read,
  never a wrong reply. Prior art: llama.cpp's server stops a pass at the last user message's start
  (`common_chat_msg_spans::is_user_start`, `server-context.cpp`, read at `4b1a27fa`); vLLM's pipeline parallelism
  shares one block table across stages, so a prefix hit is the same on every stage — here each segment keeps its own,
  hence the every-segment gate. A/B `SWARMLLM_SPLIT_OPENING_SAVE=0` (read by both ends).
  **Security review (2026-12-20, with #652)**: nothing above Low. It raised a peer replaying another coordinator's
  chain keys to plant a state that, marked an opening, no honest save would displace — already closed: dispatch binds
  every peer's keys to the computer the connection proves before the worker sees them (`bind_keys_to_sender`, #433
  (4)), so a replayed key names a different entry. Left: bytes after the last trailer are ignored rather than refused,
  as for every trailer; the AAD binds what was parsed, so nothing they carry takes effect.
  **Measured 2026-12-20** (CUDA build of the change, `split_rig.sh splitcache NEW_CONVERSATION=1`, Qwen3.5-2B, A shard 0
  → B the rest, both on the processor, in a network namespace at 10 Mbit/s and 200 ms; ABBA in ONE binary against
  `SWARMLLM_SPLIT_OPENING_SAVE=0`; `~/swarmllm-gate/n1220/open639/`): the first conversation (system prompt ~2,240 tokens
  plus a ~250-token task) named `opening_blocks=35` and both machines saved it; a NEW conversation with the same system
  prompt and another task then resumed at 2,240 positions (B restored its part) and answered in 8.47 / 8.53 s against
  30.03 / 30.15 s read from 0 — 3.5× sooner; the first conversation took 32.48 / 32.58 s against 32.41 / 32.56, so the
  extra stop costs nothing measurable. Every reply was byte-identical across the four arms.

## A split reads its prompt in pieces, every machine at once (2026-10-10, FUTURE_WORK #171)

`pipeline::prompt_chunks` is the coordinator's half; the plan is
`docs/plans/pipelined_prompt_pass.md`. A split's prompt pass ran one machine at a time;
now a pass of two or more pieces (`SWARMLLM_PROMPT_CHUNK_TOKENS`, 512 by default, at most 16
pieces) runs one driver per segment, concurrently: each takes its inputs in order from the
segment before, runs its segment on each piece, and hands each output on the moment it exists.
Sequence pipeline parallelism (Medha/Mnemosyne, arXiv 2409.17264) and llama.cpp's micro-batched
prompt across GPUs (#6017) are the same idea; Medha's point that a piece costs little even when
small (~40 positions with grouped-query attention) is why the size is chosen for overlap.

**The wire.** One additive trailer, gated at the SENDER on `features::PROMPT_CHUNKS` (bit 21):
the forward's `0x0E` (`start u32 | end u32`), after `0x0D`, written by the one function the
plaintext frame, the encrypted frame and the AAD all call — the span decides whether the
receiver starts a pass or continues one, so a relay must not change it. A peer's pieces travel
as a numbered stream (`stream_seq`) with an attempt tag of their own per segment
(`dsd_stream::NEXT_ATTEMPT`), so the coordinator's waits (keyed by request and number) never
meet and each receiver runs its pieces in order from turn 0 (`forward_streams`, keyed by
request, range and attempt); several are out at once (three full ones since 2026-12-30, two
before), so the peer never idles a round trip between pieces.

**Where it applies.** Two or more segments; no PEER twice (a worker holding two segments of
one request would cross their replies, gotcha #180) — this node may be twice, its segments
taking their turns on its worker (`drive_local`'s `local_turn`, 2026-12-20: the 27B's TH→AU→TH
first turn 21.1 → 17.2 s); every peer
advertising the bit; and this node on EVERY boundary between segments — pieces come back here,
and between two peers a whole pass is chained straight across, which a far coordinator relaying
every piece would undo — UNLESS the pass keeps its prompt for #10, which is never chained (each
segment's answer says what it stored), so its relay through here is already the whole pass's
cost and pieces only overlap it; no image, nothing pre-embedded, no tensor-parallel group; a
tokenizer here. #10's kept pass reads in pieces too: every piece carries the hint, the first restores, the
final stores (turn 2 still resumed from 2,240 with a hit on B, every arm).

**A failure is the old pass, once — if every piece was answered.** A piece failing (but the
request cancelled, or #10's cache miss, which keeps its own retry) stops new pieces and the
pieces already out are waited for. Only if every piece sent was ANSWERED by its machine
(`PiecesFailed::may_read_whole`) does the caller read the pass whole from its first
position, which starts each segment over and keeps its failover. A wait that timed out or was
ended by this node's own machinery leaves that piece — or the next, queued behind it — possibly
live at its peer, and a whole pass to the same worker would share the request's cache with it
(gotcha #180): the error goes to the router, whose re-plan bars the silent peer (but see the lost
peer, #828, at the end of this section). Found by the
code review of #171 the same day, with a second: the serving node's turn wait (60 s, sized for
a check's few positions) refused the next piece of a slow peer's pass. A piece now waits
`forward_streams::PIECE_TURN_WAIT` (= `pipeline::SEGMENT_TIMEOUT_MAX_SECS`, 600 s), and a peer
that may have to load the model is sent one piece until it has answered one (any peer, before
#818), so nothing queues behind a model load. Tests:
`a_piece_nobody_answered_forbids_reading_the_pass_whole_beside_it` (fails with either fix
off), `a_piece_waits_its_turn_as_long_as_its_coordinator_would`. A piece's
input is not retained for a stand-in's replay (the segments are marked unrestorable, as after
#10's resume): a mid-reply failure is continued by the router (#236).

**Measured** (2026-10-10, `split_rig.sh splitcache`, Llama-3.2-3B, A shards 0-1 = layers 0-12,
B shards 2-3 = 12-28, processor only, each node pinned to half of this 8-core machine with
`CPUS_A=0-7 CPUS_B=8-15`, `SWARMLLM_PROMPT_CHUNKS=0` vs on in one binary): a 2,274-token pass
71.3 / 69.6 s whole, 58.2 / 57.0 s in five pieces; replies byte-identical in all four arms, both
turns. The two nodes still share one memory bus, so the figure is a floor: B's pieces took 13.3,
11.6, 9.3, 7.6, 4.5 s — falling, where later pieces attend to more positions — as A finished its
part. Split three ways (A 0-12 / B 12-21 / C 21-28, `SHARDS_C`, nodes on thirds of the
machine), a kept pass relayed between B and C: 76.8 / 70.1 s whole, 46.5 / 47.0 s in pieces
(1.49-1.65×), replies byte-identical, turn 2 resumed with hits on B and C. Tests:
`a_prompt_read_in_pieces_runs_every_piece_through_every_segment_in_order`,
`a_piece_that_fails_ends_the_pass_with_its_own_error_and_nothing_left_out`,
`a_prompt_span_survives_the_wire_after_the_prompt_cache_trailer`,
`a_prompt_span_is_sealed_and_survives_the_encrypted_frame`.

**The first pieces are short, and go together (2026-12-30, #818).** Seen on the real line: a question of 3,282 tokens to
Gemma 4 26B, layers 0-3 here and 4-29 in Australia, 157 ms away. The first piece of 470 positions took 340 ms through the
layers here and ~300 ms over the link; it was answered 1,044 ms after it left; only then did the next one leave, and the
card there, which needs ~620 ms a piece, stood idle for the ~0.5 s of a round trip and a crossing. Two changes:

- **Pieces grow**: 128, 256, 512 (`PieceSizes`), so the next computer begins sooner; everything after that overlaps its
  work. A pass is cut from 384 positions on, where it took 1,024. An end under 64 positions joins the piece before it.
- **A peer that had its layers loaded is sent more than one from the start** (`had_its_layers`, asked before the pass). One
  that may load the model first still gets one piece until it has answered it. The window counts POSITIONS (`goes_beside`),
  as TCP's counts bytes and not segments: two full pieces' worth at first, three since the same night (below).

Measured (2026-12-30, `~/swarmllm-gate/n1230/head.sh`): Qwen3 8B, both parts on one card, 140 ms and 40 Mbit/s between
them, the same questions in the order off, on, on, off of one binary (`SWARMLLM_PROMPT_HEAD_START=0`). The prompt pass
of 1,161 tokens 1,845-2,167 → 1,317-1,320 ms, 2,020 tokens 2,615-2,621 → 1,946-1,980 ms, 3,853 tokens 4,026-4,136 →
3,381-3,386 ms. A whole answer of 12 tokens to 529 tokens, read whole before, 1.90 → 1.73 s. The words are the same in
all four runs. Tests:
`a_pass_begins_with_short_pieces_and_grows_to_full_ones`, `short_pieces_fill_the_window_full_ones_do`,
`a_piece_nobody_answered_forbids_reading_the_pass_whole_beside_it` (its second half).

**Prior art:** Medha (above) for small pieces costing little; TCP slow start for the doubling and the window in bytes
(RFC 5681); llama.cpp keeps up to four micro-batches of a prompt in flight across its cards (#6017).

**Three full pieces out, and the first ahead of the room answer (2026-12-30, #819).** A piece is out for its crossing, the
peer's compute and a round trip; with two out, a link and a computer of about the same speed left one of them idle for part of
every turn (`WINDOW_PIECES`, Little's law). And a peer is asked whether it has room for the whole prompt before the pass
(#649): a whole round trip in which nothing left. The first 256 positions of ANY prompt now go ahead of the answer to a peer
that had its layers loaded (`GOES_AHEAD_UP_TO_TOKENS`; a prompt that short did since #812); a refusal ends the pass as before.
A longer prompt's only where the plan has ONE peer (`PeersRoomAnswer::one_peer`; the one that opens the pass is sent the first
piece and asked nothing, so those asked are not the count): a first piece has its peer reserve the whole prompt's cache
and keep it until the request ends, so where another peer then refused, the re-plan would find the first one's room taken by its own
abandoned part (found by the review before v0.3.369, not seen happen). Test `a_long_prompts_first_piece_waits_where_the_plan_has_several_peers`.
A driver with pieces out waits for the answer BESIDE their answers (`PeersRoomAnswer::holds_back`): awaited in front of them,
the first piece's answer was stamped when the wait ended and priced its peer by it.

Measured (2026-12-30, the same rig, eight runs of one binary, each arm twice; "before" = v0.3.368's behaviour by its three
switches): a whole answer of 12 tokens to 894 tokens 2.12-2.21 → 1.84-1.85 s, 2,023 tokens 3.35 → 2.66, 3,855 tokens
6.10-6.25 → 5.15-5.41, 4,116 tokens 5.79 → 4.81-4.94. Of that the third piece is 4-9% of the prompt pass of the two long
questions and nothing of the shorter ones; going ahead of the answer about 0.1 s of every question. A/B
`SWARMLLM_PROMPT_WINDOW=2`, `SWARMLLM_SHORT_PROMPT_AHEAD=0`. **Prior art:** RFC 7323 § 1.1; TLS 1.3 early data (sent before the
other end has agreed, and only what may be thrown away).

**A pass is cut by what its pieces take each computer (2026-12-30, #820).** A computer that keeps some of its layers in the
machine's memory copies their weights to its card once a FORWARD, however short. Read from the live node's log of
2026-12-29: Gemma 4 26B's last 26 layers on Australia's 12 GB card took 700-800 ms for 512 positions and 541-575 for 150,
so ~500 ms of every piece was that copy, and a question of 3,282 tokens paid it seven times. (Its worker's own time: the
gap between two answers is the same, 748 against 763 ms, so it is not a wait behind the piece before.) Such a worker reads
up to 4,096 positions a forward for this very reason (`PromptReader::CardCopyingWeights`); pieces of 512 had taken that
away from it, and #818's short first ones would have cost it one copy more.

- **What is known**: each answer carries the worker's own time (`HowServed::worker_us`; this node times its own pieces).
  `daemon::state::piece_times::PieceTimes` keeps the last four times of each length, an octave apart, for 30 minutes, and the
  FASTEST answers for it: that clock runs while a piece waits behind another chat at that computer, and a wait only ever adds. The mean it
  kept first could be made to say short pieces were the dear ones by one such wait, and then prompts were read whole for 30 minutes, a pass read
  whole timing no piece. Times in which a longer piece took under 0.9 of a shorter one's say nothing. Kept apart by run of layers, four
  runs: a chain that starts and finishes here holds two, which one record wiped in turn. (Both found by the review before v0.3.369.) Not
  a pass's first piece (it wakes a card that stood idle) and none that loaded layers. It says something once two lengths differ by
  half: after one question cut the usual way.
- **What is done with it**: `prompt_chunks::cut_by` plays the usual cut and 1, 2, 3, 4, 6 and 8 equal pieces through the
  plan's computers and links (`finishes_after_ms`: one piece at a time each, in order) and takes another cut only where it
  finishes a tenth sooner. A computer with its layers on its card, or with no card, keeps the usual cut.
- **Never a price**: a peer's word on its own time still ranks nobody (#708); here it decides only how long the pieces are.
- A/B `SWARMLLM_PIECES_BY_TIME=0`. The line: `DIAG: a prompt pass cut by what its pieces take each computer`
  (twice for a pass read in pieces: once when it is asked whether to, once when it is cut).

Measured (2026-12-30, `~/swarmllm-gate/n1230/head.sh`: Qwen3 30B-A3B Q2_K, 20 layers and 28, each node held to 2,900 MB of one 8 GB
card so that most experts wait in the machine's memory, 140 ms and 40 Mbit/s between them; four runs of one binary, seconds to a
whole answer of 12 tokens, the usual pieces → the chosen cut): 2,023 tokens 8.3-8.5 → 5.8-6.6, 3,855 tokens 10.2-11.4 → 6.5-6.9,
2,131 tokens 7.7-9.1 → 4.0-5.8, 4,116 tokens 10.8 → 6.2-7.9. Read whole, the same questions take 8.0-8.8 s at 3,855 tokens. A
pass took 1-20% longer than the cut had expected of it.

On the real line (2026-12-29 18:26-18:32Z, `n1230/real_ab.sh`: Gemma 4 26B, layers 0-3 in Thailand and 4-29 on the 12 GB card in Australia, which still ran
v0.3.368; questions of 12,000 characters; #818, #819 and #820 together against all of them off, one binary, on/off/on/off): the first word of a warm copy
after 4.5-5.5 s, 5.7-6.3 s off (six questions each, means 5.05 and 5.97; every one on was sooner than every one off). The first question after a start is
not counted: it loads.

- **No piece over 2,048** (`LONGEST_PIECE_TOKENS`): a worker up to v0.3.368 sends a mixture model's experts to the processor from
  2,049 on (#821). A first build cut one pass in pieces of 2,112, and it took 49.8 s.
- A pass of 384 positions or more may also come out WHOLE: two short pieces cost such a computer a second copy.

**Before anything was timed** the same choice is made from what the peer says of its loaded copy
(`scheduler::bytes_a_prompt_copies`): layers with expert banks, or layers its card does not run, times a layer's bytes, at
24 MB a millisecond (a PCIe 4.0 card in a full slot: a slower one is cut too short, not too long). Peers have said both
since v0.3.340. Without it only the SECOND long question to a computer would have been cut right, and the first is the one a
person waits for longest.

**Prior art:** llama.cpp users raise the micro-batch (`-ub 2048`) with `--n-cpu-moe`, because the experts cross the bus once
a micro-batch (huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide); its trap, a card where 4,096 halved the speed
(sanmai.github.io, Arc B60), is why a length that was tried answers for itself. The segment size of a pipelined broadcast,
the root of the message times the cost a segment over the cost a byte (Träff; Open MPI's tuned collectives). Medha sizes each
chunk by a measured time model.

From the rules file (moved 2026-11-29):

`pipeline::prompt_chunks` runs a prompt pass of ≥ 2 pieces with one driver per segment, concurrently; a piece carries `LayerForward::prompt_span` (`0x0E`, AAD-bound, gated at the SENDER on `features::PROMPT_CHUNKS`). Never a PEER twice (this node's own segments take turns, `local_turn`); this node on EVERY boundary unless the pass keeps its prompt (#10). A failure reads the pass whole once, ONLY if every piece was answered and no peer refused up front (`PiecesFailed::may_read_whole`). One piece to a peer until it answers one; a piece waits `PIECE_TURN_WAIT` (600 s). Each piece is timed for its segment's prompt PRICE (`PassTimed::add`, `note_prompt_timed`). A/B `SWARMLLM_PROMPT_CHUNKS=0`; rig `split_rig.sh splitcache` with `CPUS_A/B`.

**A peer lost between pieces hands over to its stand-in (2026-12-30, #828).** A computer that closed, slept or dropped off
the network while it read a piece ended the request: "500 Peer departed: its connection closed and it could not be reached
again". This node makes that result itself (`locally_constructed`), so it counted as unanswered and forbade reading the pass
whole; the error went to the router, which re-plans a SILENT peer (`PeerUnresponsive`) and not this one (`Inference`). The
same prompt read whole goes to a stand-in (`failover_segment`). So since #171, for a prompt of 1,024 tokens and more; #818
begins pieces at 384, and v0.3.369's release check met it before the release did. Now such a peer is `PiecesFailed::lost`: the pass is read
whole at once (`PipelineExecutor::after_the_pieces`, the one answer for both callers), its segment goes to a stand-in
without the peer being asked, nor picked as anybody's stand-in, and no later try of the pass is cut in pieces for it. That is what keeps gotcha #180's rule: a
peer that comes back may still be running a piece, and it meets nothing of the whole pass. With no stand-in for a lost part
nothing is read again: the pass ends as `SegmentFailoverExhausted` at once, which the router re-plans with the peer barred, or
with the link's own `OutboundFailure`, which it asks again as before (the review of the fix: barred, the only holder of a part was
lost to the retry). A kept prompt that had resumed starts over, a stand-in holding none of its opening. A peer that says nothing while its
link stands goes to the router as before.

A dead WORKER at a peer is an answer: that computer starts another and is sent the prompt whole (10.4 s where the
takeover by two others took 14.9). So `split_rig.sh failover` takes the whole computer away now (`FAILOVER_KILL=worker` for the old
kill). Measured with it, Llama 3.2 3B, 563 tokens, the far computer killed as it began: v0.3.368 read the prompt whole and
its stand-ins answered; the same version made to read in pieces (`SWARMLLM_PROMPT_CHUNK_TOKENS=256`) and the first build of v0.3.369 both answered 500.
Fixed, two runs of two: the takeover logged, no retry, a reply equal to the control's, 20.0 and 20.8 s (20.7 s for v0.3.368 reading whole).
Test `a_pass_that_loses_a_peer_between_pieces_is_finished_by_its_stand_in`. **Prior art:** Petals (arXiv 2312.08361) drops a
failed server from consideration and sends its replacement every earlier input; Envoy's `previous_hosts` never retries on a
host already tried. Neither has two attempts of one request meeting at a host that came back.

## A prompt pass's rows cross rotated to a peer that reads them (2026-12-20, #647)

**The rule**: a PROMPT PASS's hidden-state rows go to a peer advertising `features::ROTATED_ROWS` (bit 61, in `ALL`)
— of a model whose family the encoding was MEASURED on (`quant::rotated::measured_on`, § "… only of a family it was
measured on" below) — as dtype tag 2 (`inference::quant::rotated`): each 32-value block turned by an orthonormal Walsh-Hadamard transform and
kept at 5 bits with an f16 scale; the first row, and any whose largest value stands 8× above the median row's, kept
Q8_0. **`network::pipeline_stream::rotated_rows_for`** is the one answer, asked at the sender-side forward gate
(`as_this_peer_reads_it`, through `rows_as_read_by`) and before a served result leaves (`dispatch::layer_forward`,
its arithmetic in `spawn_blocking`). Rows that arrived here rotated and go on to a peer without the bit — a peer's
answer handed to the next segment, a failover's replay — are widened back to Q8_0 by the same gate
(`tensor_util::q8_0_unless_read_rotated`); a persistent stream asks it before cutting the forward into frames. A
decode step's rows stay Q8_0 (the codec keeps a payload's first row whole, so one row never narrows); a check's rows
narrow only as § "A check's rows cross rotated where nothing learns from them" says, and
`inference.activation_compression = false` sends exact rows as before. Every reader of hidden-state bytes measures
them through `tensor_util::payload_len` (the #98 trap: an encoding taught to one reader makes a healthy answer read as
broken); a cut or a join by position widens rotated rows to Q8_0 first (`tensor_util::rows_are_rotated`, #652). A/B
`SWARMLLM_ROTATED_ROWS=0` (Q8_0), or 4-8 for that width.

**Why**: a far split's prompt pass is bound by its bytes. The 27B's 2,072-token prompt (TH → AU → TH) crossed
2,785,300 bytes each way a piece of 512 rows and took 10,262 ms, of which Australia computed 611-1,209 ms a piece; the
rest was the ~10 Mbit/s link (#642 showed capacity, not loss). Q8_0 is 1.06 bytes a value; 5 bits rotated is 0.69
(0.65× on a real prompt, the first row kept whole).

**Measured before it was built** (`examples/activation_width_probe.rs`: two real segments in one process, the
boundary a third of the way in, a ~2,000-token prompt's boundary rows round-tripped through each codec, 48 tokens
teacher-forced on the f32 reference's greedy reply, KL of the logits against f32): Llama-3.1-8B — Q8_0 1.00e-3 (top
token 48/49), the production path (Q8_0 rows re-encoded at 5 bits) 1.41e-3 (48/49), 6 bits 1.02e-3 (49/49), 4 bits
2.28e-3 (48/49); 4 bits rotated with NO row kept whole 4.14e-3 (45/49) — its first row carried 322 against a median
row's 1.4, the massive activation of Sun et al. (2402.17762), so keeping that row is the half that matters.
Qwen3.5-4B (hybrid) — Q8_0 2.69e-4, 5 bits 2.68e-4, 49/49 for both. Q4_K_M weights alone cost ~3e-2. Encoding
1,889 × 4,096 values took 36.5 ms, decoding 11.7 ms (release build, one thread): ~12 ms for one of the 27B's pieces.

**Measured after** (ONE release binary, `split_rig.sh split` in a network namespace with a 200 ms round trip,
Llama-3.2-1B on the processor planned A → B → A so rows cross both ways, 1,880-token prompts, ABBA, A/B
`SWARMLLM_ROTATED_ROWS=0`): at 4 Mbit/s the prompt pass took 17.6 s against 22.8 s, at 10 Mbit/s 11.8 against 13.2 s
(there the processor's compute hides most of the link); a piece crossed in 722 KB against 1,114 KB. The one reply of
five that differed between the encodings was a near-tie: llama.cpp ranks the 5-bit reply first at every token, the
Q8_0 one's second token second at a 0.134 gap.

**Security review (2026-12-20, the day it shipped to main).** No panic, out-of-payload allocation, unbounded loop,
accepted non-finite tensor or reader disagreement survived: `payload_len` is the one measure for every reader, the
bits byte is held to 4-8 before any shift, every product is checked, and the dtype tag and row map sit inside the
sealed bytes. Two low findings, both fixed: (1) re-encoding a PEER's rows (a coordinator handing an older peer's
answer to a reader) zeroed its NaN or infinite values, so the next segment met well-formed zeros instead of refusing
them — `rotated::encode` now refuses non-finite input and the rows go on as they came (gotcha #98's rule); (2) the
relay and plaintext send paths run the gate on the network loop, ~12-36 ms of arithmetic a piece — the
coordinator now narrows a prompt pass's rows on a blocking thread before it sends
(`pipeline_stream::rows_as_read_by_off_thread`, at `send_piece` and the whole pass's remote branch), and the loop's
own call finds them done (a header check). Noted, not changed: at 4 bits a payload decodes to 7.1× its bytes against
Q8_0's 3.8×, still bounded by the bytes present; and rows that arrived as Q8_0 are quantized a second time, which is
what the probe measured (it rotated Q8_0-decoded rows).

**Prior art**: Petals and SWARM send 8-bit blockwise hidden states and give no inference figure below it; 3-4 bits
appear for training (AQ-SGD 2206.01299 sends deltas; direct quantization did not converge) and tensor parallelism
(Dong et al. 2411.07942: Int4 with the largest features kept in BF16). A rotation inside 32-value blocks helps INT4 at
group 32 (2509.23202); a whole-row rotation (QuaRot) would smear a massive activation over every block — so the row
carrying one is kept Q8_0 instead.

## Rows cross rotated only of a family it was measured on (2026-12-22, #672)

**The rule**: `pipeline_stream::rows_may_rotate(model)` — the model's `general.architecture` is on
`quant::rotated::MEASURED_ON` — is part of the one decision (`prompt_rows_bits_to`), so the forward gate, a served
result, a check and the planner's price (`scheduler::PromptRowWidth`) all answer alike. Any other family's rows, and a
model this node knows no header of, cross as Q8_0. Answered from memory (`gguf_meta`), because the network loop's gate
asks it; whoever decides first off the loop reads the header in (`gguf_meta_for`).

**What it replaced.** v0.3.356 and v0.3.357 narrowed every model's rows, on the word of two (Llama 3.1 and Qwen 3.5).
Every reply of a Gemma 4 split between computers was garbage: gemma-4-12b-it over Thailand's processor `[0,9)` and
this laptop `[9,48)` answered in broken words, and correctly with `SWARMLLM_ROTATED_ROWS=0` on the sender alone —
the one switch between a right reply and a broken one. The probe on that 25-token prompt, cut at layer 9 (KL to exact rows; the exact reply's
word ranked first, of 13):

| | Q8_0 | 6 bits | 4 bits | 6 bits rotated | 5 bits rotated (shipped) |
|---|---|---|---|---|---|
| KL | 1.7e-2 | 1.8e-2 | 1.3e-2 | 6.2 | 9.3 (7.7 with the first row whole) |
| top word kept | 13 | 12 | 13 | 3 | 1 |

So it is the ROTATION, not the size of the error: 4 bits unrotated are fine.

**Why.** A rotation spreads a block's rounding error evenly over its 32 channels. The next layer reads its input over
the row's RMS TIMES a learned weight a channel (`attn_norm.weight`). Gemma 4 holds ~1% of its channels near silence —
RMS 0.001-0.003 where the median channel has 1.6 — under weights up to 480 against a median 0.21, so exactly the
channels that carry almost nothing are multiplied two thousand times, and with them the error the rotation put there.
Unrotated, a quiet channel's error is small wherever its block is quiet. The error after that norm, as a share of the
signal (the first segment's real rows of a 73-82-token English prompt, the 12B's cut 9 on the 25-token one; the worst of the cuts tried, 1-4 a model):

| family | file | Q8_0 | 5 bits rotated |
|---|---|---|---|
| gemma4 | 12B (cuts 2, 9, 20, 38, 47) | 0.22 | **4.19** (0.37 at the last cut) |
| gemma4 | 26B-A4B (5, 9) | 0.26 | **2.21** |
| glm4 | GLM-4 9B (1, 10, 38) | 0.032 | 0.087 |
| gpt-oss | 20B (2, 12) | 0.025 | 0.066 |
| qwen35 | 4B, 27B (1, 10, 30; 2, 20) | 0.027 | 0.057 |
| qwen2 | 3B (12, 34) | 0.019 | 0.056 |
| qwen3 | 1.7B, 14B (1, 9, 26; 14) | 0.017 | 0.054 |
| gemma2 | 2B (1, 8, 24) | 0.012 | 0.046 |
| qwen3moe | 30B-A3B (2, 24) | 0.011 | 0.046 |
| llama | 3.1 8B, 3.2 3B, 3.3 70B, Mistral 7B | 0.010 | 0.043 |
| phi3 | Phi-3.5, Phi-4 mini (1, 10; 10) | 0.014 | 0.043 |
| qwen35moe | 35B-A3B (1, 3) | 0.012 | 0.038 |

The 35B's parts past its fourth were not read; its norm weights were, all 41: the largest is 1.3-2.9 times the median.
Llama 4 has not been measured and keeps Q8_0; Gemma 3 has been since, and with Gemma 4 crosses as 8-bit floats (§ "Gemma's
rows cross as 8-bit floats", #757).

**Adding a family**: `SWARM_AW_ROWS=1` on `examples/activation_width_probe.rs` prints the quiet channels and
the rows' error, `SWARM_AW_ROWS_ONLY=1` needs only the parts before the cut, and the KL needs the whole model. Take cuts
near the start, the middle and the end, then add the name. **Not chosen**: a check of the rows themselves at the sender
(it does not hold the next layer's norm weights, and quiet channels alone are not the fault), and unrotated 4-6 bits for
Gemma 4 (fine here, unmeasured on longer prompts; the bytes saved are ~35% of a prompt pass).

**Released nodes** (v0.3.356/.357) still narrow a Gemma 4's rows to anyone advertising the bit; a chain through one is
wrong until it updates. **Decided**: left to the update, not closed from the receiver. A receiver could stop that only
by advertising another bit in place of 61, and 63 is the last of the 64; computers update themselves within minutes of a
release, and the one after it cuts these two off (`cut_off_for`). Tests: `a_prompt_pass_s_rows_cross_narrowed_only_to_a_peer_that_reads_them`,
`a_prompt_crossing_to_a_peer_that_reads_rotated_rows_is_charged_its_narrow_bytes`.

**Prior art**: SmoothQuant (2211.10438) and AWQ (2306.00978) both move per-channel scale between an activation and the
weight reading it because the two must be judged together; QuaRot (2404.00456) rotates activations AND folds the
rotation into the weights and norms that read them — we rotate for the wire alone, so the norm sees the raw channels.

## Gemma's rows cross as 8-bit floats (2026-12-25, #757)

**The rule**: a worker writes a Gemma 3's or 4's hidden-state rows (`ModelArch::rows_cross_as_floats`) as dtype tag 3,
`quant::float8`: Q8_0's blocks (an f16 scale, 32 bytes), each byte a sign, 4 bits of exponent and 3 of mantissa.
`tensor_util::rows_to_bytes` is the one writer, for every step and both of the worker's result paths; other families'
rows are Q8_0 as before. The DAEMON knows who comes next, the worker does not: `pipeline_stream::rows_in_an_encoding_it_reads`
puts the rows back into Q8_0 for a peer without `features::FLOAT8_ROWS` at the forward gate; a served result passes no gate
and asks `answer_in_an_encoding_it_reads` (`dispatch::layer_forward`). The bit is `WINDOWED_TREES`' (63): the word is full (#754)
and v0.3.360 is the first release with either. A/B `SWARMLLM_FLOAT8_ROWS=0`.

**What it replaced.** Q8_0 rounds 32 values to steps of a 127th of the block's largest. § above measured what that does to
Gemma 4 — an error of 0.22-0.26 of the signal behind the next layer's norm, against 0.01-0.03 for every other family —
and kept Q8_0, on a 25-token prompt whose top words all held. A 115-token prompt and 48 words of reply, with each step's
row crossing too, say otherwise. KL to exact rows, and how often the exact reply's word stayed first:

| where | cut | Q8_0 | 8-bit floats | 3 exponent bits, 4 mantissa | bf16 (twice the bytes) |
|---|---|---|---|---|---|
| Gemma 4 12B Q3_K_S, processor | 9 of 48 | **0.336**, 38 of 49 | 0.054, 43 | 0.286, 41 | 0.054, 48 |
| | 28 | 0.106, 46 | 0.048, 46 | 0.029, 48 | 0.023, 47 |
| Gemma 3 4B Q4_K_M, card | 3 of 34 | 0.0103, 126 of 129 | 0.0039, 126 | 0.0036, 129 | 0.0022, 129 |
| | 17 | 0.0080, 128 | 0.0018, 127 | 0.0016, 128 | 0.0009, 128 |
| | 27 | 0.0018, 127 | 0.0003, 128 | 0.0006, 128 | 0.0002, 129 |
| Llama 3.2 3B, card | 9 of 28 | 0.0006, 129 | 0.0006, 128 | 0.0005, 129 | 0.0004, 129 |
| Qwen2.5 3B, card | 11 of 36 | 0.0020, 129 | 0.0022, 127 | 0.0019, 129 | 0.0021, 127 |
| Gemma 2 2B, card | 8 of 26 | 0.0011, 129 | 0.0012, 128 | 0.0011, 128 | 0.0009, 128 |

Four bits of exponent and not three: Gemma 4's early layers need the range. The other families read the two alike, so
they keep Q8_0, which every released computer reads.

**In whole replies** (8 prompts, 160 greedy words each, both halves on one card, every word ranked by llama.cpp's own
logits; `learn/rows757.sh`, `acc_g3.sh`): Gemma 3 4B is first 98.0% of the time on one computer, 97.8% split with Q8_0 rows
and 97.1-97.8% with floats, so on the 4B this judge sees no difference. The 12B, where the
probe's gap is widest, does not fit two nodes on this card: its whole replies wait for the real link. The rows are not the only thing rounded: every
quantized product on a card (and llama.cpp's own, on both) reads its rows as 8-bit blocks of 32, and Gemma feels that about
as much as the wire. The same words read as checks of 2-32 rows, by whichever kernel, differ from single steps by a mean
KL of 0.004-0.006 on Gemma 3 4B, whatever the number of rows, and by 0.0007 on Llama 3.2 3B (`SWARM_AW_CHECK=2,4,8,16,32`), whose
replies are first 99.5% of the time on one computer and split alike. So a check is not at fault; the products are #759.

**Read the probe on the card** (`SWARM_AW_CARD=1`): a processor's matmuls round each row to 8 bits themselves, and Gemma 3
showed the same 0.007-0.013 there for every format, bf16 included, at cut 3. `SWARM_AW_ARMS` names the arms.

**A change must keep**: Q8_0's length for every count (the planner's price and every reader's `payload_len`); a block with
a value that is not finite says so in its scale, and the reader refuses it; a family is on this list or on
`rotated::MEASURED_ON`, never both. What a stand-in for a far run learns from these rows (`split::RunStandIn`) is ~2.5%
off per value (Q8_0: 0.2% of its block's largest): only its guesses can suffer, unmeasured. Tests:
`a_quiet_value_beside_a_loud_one_keeps_its_own_digits`, `rows_sent_as_floats_are_read_cut_and_joined`,
`a_prompt_pass_s_rows_cross_narrowed_only_to_a_peer_that_reads_them`.

**Security review (2026-12-25, before it was merged).** No panic, unbounded allocation, reader disagreement or accepted
non-finite value. Two findings, both fixed: (1) the gate asked every forward, so a persistent stream's frame or a
prompt's text that begins as a tag-3 header does (`00 00 00 00 03 00 00 00` read as no dimensions, one value) was
replaced by one block for an older peer — now only whole hidden rows are re-encoded (`rows_as_read_by` returns early for a
first segment's input and a frame), and a row header has 2-8 dimensions (`tensor_util::dtype_of`); (2) a long prompt's rows
were re-encoded on the handler's thread, and on the network loop for a chain's onward hop over the relay — both now on a
blocking thread first (`rows_as_read_by_off_thread`), the gate then finding nothing left to do.

**Prior art**: "FP8 Formats for Deep Learning" (arXiv 2209.05433) picks E4M3 for activations and weights; Shen et al.
(2309.14592) find it covers more language models than INT8, whose step the largest value sets; ZeroQuant-FP (2307.09782)
finds FP8 activations ahead of INT8. Each scales a tensor or a channel; ours keeps Q8_0's block, so no length moves. Gemma 3's
range is known from float16, which it overflows (Unsloth's notes on it).

## A check's rows cross rotated where nothing learns from them (2026-12-20, #652)

**The rule**: a reply's checks (a forward of 2+ positions after the prompt pass) send their hidden rows at #647's 5
bits to a peer that reads tag 2, unless a far-run stand-in may learn from them (`ngram_only_spec::far_run_may_learn`:
a chain that starts and ends here on a model whose checks roll back) or the plan is tensor-parallel.
`PipelineExecutor::execute` marks the reply for the attempt (`SharedState::narrowing_checks`, a guard that takes the
mark back); the sender gate reads it (`pipeline_stream::HiddenRows::of_a_forward`, the one classification:
`OfAPromptPass` / `OfACheck` / `No`). A serving node narrows its answer and its onward hop only where the check
ARRIVED narrowed (`HiddenRows::served`), so the coordinator's choice travels a chain with no new wire bit; the tail's
answer to a forward that carried no rows (a first segment's token ids) stays Q8_0. A/B `SWARMLLM_ROTATED_CHECK_ROWS=0`.

**Why not every decode row (#650)**: where `FarRunGuesses` stands in for the far run it fits Δ = the far run's
output − its input over the kept positions; 5-bit noise is large next to Δ and enters twice (the result, and the
forward along the far run's residual stream), and #650's rig measured the stand-in losing 5% of its kept guesses
(gotcha #1344). Returning Δ instead of the rows does not rescue it (#651, measured and dropped 2026-12-21): over a far
run of most of a model ‖Δ‖ is 0.96 of the rows it returns, so Δ at 5 bits carries the rows' error (Qwen3.5-4B three
segments `[0,10)`/`[10,31)`/`[31,32)`: Δ's error as a learner reads it 0.067 against the rows' 0.068, Q8_0 0.047; Llama-3.1-8B
0.053 against 0.054; `activation_width_probe` `SWARM_AW_THREE=1`). The 27B field split (Qwen3.5 recurrent, TH → AU → TH) has no stand-in on any reply — a recurrent
model's checks do not roll back a guess at a time — so there a round's ~27 KB each way of Q8_0 rows (7 rows × 5,120)
costs 25-100 ms of a ~400 ms round with nothing reading them but the next layer.

**Measured before it was built** (`examples/activation_width_probe.rs`, arms `w5d` / `w4d`: each decoded token's row
narrowed as the SECOND row of a payload, the first kept whole as the codec does; 48 tokens teacher-forced; KL against
f32): Qwen3.5-4B — Q8_0 2.69e-4 (49/49), 5-bit check rows 5.07e-4 (49/49, 1.88× Q8_0), 4-bit 9.91e-4 (49/49);
Llama-3.1-8B — Q8_0 1.00e-3 (48/49), 5-bit check rows 1.45e-3 (47/49, 1.45×), 4-bit 3.28e-3 (48/49), 6-bit 1.02e-3
(49/49). Llama's top-1 counts do not follow precision (4 bits 48, 5 bits 47) — near-ties at a reference P ≈ 0.75 —
so the KL ratio, within 2× on both, is the reading. The first run was vacuous: a one-row payload is the kept first
row, so `w5d` equalled `w5` to every digit until the probe put a context row ahead of it (`4f458945e`).

**Measured after** (2026-12-20, CUDA build of the change, both rig nodes on the processor in a network namespace at
4 Mbit/s and 200 ms, A → B → A, `SWARMLLM_FAR_RUN_GUESSES=0` in every arm, five questions of 200 tokens, ABBA in ONE
binary against `SWARMLLM_ROTATED_CHECK_ROWS=0`; `~/swarmllm-gate/n1220/chk652/`): the mechanism fired on every check
of the on arms and on none of the off arms — Llama-3.2-1B 178 checks narrowed (B answered each narrowed), 7,632 bytes a
check forward; Qwen3.5-2B (recurrent, the 27B's kind) 231, 7,160 bytes. Decode, summed over the five replies: Llama
153.7 / 153.8 s against 155.3 / 155.3 s (1.0% faster); Qwen 154.6 / 152.0 s against 154.3 / 154.2 s (0.6%, inside the
arms' spread). Qwen's replies were identical in all four arms; Llama's were identical on four of five, the fifth (a
200-token story) parting at a near-tie ("the horizon" against "the waves below"), both fluent. At 2,048 values a row
and ~4.5 rows a check the rig saves ~2.6 KB each way a check; the 27B's rows are 5,120 wide and a round's bytes were
25-100 ms of ~400 ms on the AU link, where the same third of the bytes is worth ~2-9% — to be read once AU runs a
release reading tag 2 (#647's field check).

**Prior art**: Petals (arXiv 2209.01188) sends every inference step's hidden states 8-bit blockwise; none found that
keeps a learner's rows exact while narrowing the rest.

## A request someone is waiting on is sent until it is answered (2026-10-15)

A gossip publish that succeeds says the message left; it says nothing about who
received it. A pool join sent its `JoinRequest` once, in the same millisecond
as it dialled the invite code's addresses, and printed "Join request sent!"
with exit 0. A tester on a phone connection, joining a pool across the
internet, got exactly that while the owner logged nothing: no path to the owner
existed at that instant (a network switch had just dropped the joiner's
connections). The same command a minute later, once connected, joined in a
second (field report 2026-10-15).

The fix is ordinary at-least-once delivery, both halves of it:

- **The sender repeats until answered** — `pool::manager::JoinResend`: 2, 4, 8,
  16, then every 30 s, until the invitation is accepted (the auto-accept intent
  clears) or `AUTO_ACCEPT_TIMEOUT_SECS` runs out, which is SAID
  (`pool_join_unanswered`, a toast in 21 languages). Each send is a fresh
  gossip message: the message id hashes the data, and the seal's nonce is
  random (`crypto::gossip_seal`), so a resend is never dropped as a duplicate.
- **The receiver answers a repeat** — the code is single-use, so the owner
  ignored every request after the first; a lost invitation would have left the
  joiner sending into silence. `PoolInviteCode::claimed_by` remembers who used
  it and with which invitation, and a repeat from THAT device gets the same
  invitation again — never a second invitation, never anyone else — at most
  once per `REPEAT_JOIN_ANSWER_GAP` (1 s, `repeat_answered_at`): each answer
  is a broadcast to the whole swarm, and a stream faster than the joiner's
  shortest resend step (2 s) is not a joiner waiting (pre-release security
  review, 2026-10-15). A first cut of 5 s dropped the joiner's second resend,
  4 s after its first — the test now asserts a resend at that step is answered.

And the person is told the outcome, not the attempt: `swarmllm pool join` waits
up to 60 s for the pool state to show the device in the pool, and exits 1 with
what to do if it does not. Tests: `a_join_request_is_sent_again_until_answered`,
`an_unanswered_join_request_ends_with_its_window_out_loud`,
`a_repeated_join_request_is_answered_with_the_same_invitation` (the first and
third red with the resend / the re-answer removed).

## A pool member's liveness is derived, never stored (2026-10-15)

`PoolMembership::online` was documented as "derived from last_seen < 2 min"
and was never derived: every writer set it `true` (join, report, the owner's
own entry) and nothing cleared it, so `swarmllm pool status` and the
dashboard's pool page showed a device stopped two days earlier as on line
(field report 2026-10-15). `pool::types::member_is_online` is the one reading —
this device, connected to this one now (`connected_node_ids`), or its last
report within 2.5 × the pool's `gossip_interval_secs` (one missed report is not
an absence; a member far from the viewer is heard through the owner's state
gossip, at most ~2 intervals stale). `/api/pool/state` returns it as `online`,
so the CLI and the page read it unchanged. The flag stays on the wire for older
nodes. Test `a_member_that_stopped_reporting_is_off_line`; guard
`a_pool_members_liveness_is_never_read_from_its_stored_flag` (red with the
endpoint reading `m.online`).

**A device seen to go is off line at once (2026-12-07).** The window alone kept a
switched-off device on line for up to 25 minutes (2.5 × the 600 s report), its
Settings answering "not connected right now" under a green dot — the user's
Proxmox check, and a two-node rig read B on line 5½ minutes after it stopped.
The network manager now records when it lost its LAST connection to a device of
its pool (`pool::types::note_connection_lost`, in `forget_connected_node`, the one
place a node leaves `connected_node_ids`; cleared by `note_connection_back` where
Identify puts it back) into `state.credits.pool_device_left_at`, and
`member_is_online` takes it as a REQUIRED argument: a device that left after its
last report is off line from that moment; a report AFTER the departure (a far
member heard through the owner's gossip) keeps it on, and a device this node never
had a connection to is still answered by the window. Both times on the owner are
its own clock (`last_seen` is stamped on receipt); on another member a clock gap
with the owner only falls back to the window. Kept only for pool devices, so the
map is as small as the pool. Prior art: Syncthing and Tailscale read liveness off
the connection, "last seen" beside it. Rig: B off line on A 2 s after it stopped.
Tests `a_device_seen_to_go_after_its_last_report_is_off_line_at_once` (red with
the departure check removed), `only_a_pool_devices_departure_is_kept_and_a_reconnect_clears_it`.

## An invite code carries the addresses a joiner can use (2026-10-15)

The code took `listen_multiaddrs` whole — every listener of a node bound to
`0.0.0.0`, which is every interface. A pool owner's code (1,592 characters, ten
addresses) carried its Tailscale address and two Docker bridges (`172.17.0.1`,
`172.18.0.1`) beside the LAN and public ones, on TCP and QUIC each; a tester
read the VPN and container setup of the machine out of it (field report
2026-10-15). Four of the ten could ever work: a bridge is reachable only from
containers on the owner's machine (and on a joiner's machine `172.17.0.1` is
ITS OWN bridge — the loop-back `peer_cache::filter_dialable` already guards for
peers), and an overlay only from inside it.

`pool::invite::addresses_for_invite` keeps the owner's address on its outbound
route — the interface holding the default route, read by a UDP `connect` that
sends nothing (`outbound_addresses`; the question `ip route get 1.1.1.1`
answers) — and every internet-reachable address (public, DNS, relay circuit).
Interface NAMES are not available (no `if-addrs`-style crate; libp2p reports
addresses only), and a range rule cannot tell a Docker bridge from a corporate
`172.16/12` LAN or Tailscale from carrier NAT — the route can. A device on the
owner's overlay still gets in by the internet or relay route and learns every
address once connected (identify). With no route out (an offline LAN) or
nothing left after the cut, the code keeps every address, as before.

One overlay CAN be told by the route: when the route out is CGNAT
(`100.64.0.0/10` — a Tailscale exit node) with no private-LAN address on it,
the LAN a device beside the owner shares is not the route out, so the
private-LAN addresses stay too, less Docker's default bridge
(`172.17.0.0/16`). A full-tunnel VPN that hands out a private address
(WireGuard's `10.x`) still cannot be told from a LAN; a device beside it joins
by the internet or relay route (pre-release security review, 2026-10-15).
`listen_multiaddrs` itself is unchanged — peers, redial and diagnostics still
see every address. Test `an_invite_code_carries_only_addresses_a_joiner_can_use`.

## A metered connection holds back what this node uploads for others (2026-10-15, FUTURE_WORK #277)

v0.3.239 paused the downloads nobody asked for on a metered connection
(`SharedState::metered_hold`, then `automatic_downloads_wait`). Nothing else
read it: parts served to peers, layer and whole-model work for peers and the
relay all went on over a phone's tether — the upload half of the same
person's bill (field report 2026-10-15).

**Prior art.** Windows Delivery Optimization stops uploading to internet
peers on a metered connection and keeps serving LAN peers; SyncTrayzor pauses
every device while the network is metered; Microsoft's `ConnectionCost`
guidance defers optional transfers on `Fixed`/`Variable`. All hold back the
optional direction and leave what the owner asked for alone — the shape kept
here. Delivery Optimization's LAN exemption was NOT kept: `PeerInfo::is_lan_peer`
cannot tell a peer on the same Wi-Fi from one over a VPN (Tailscale's
`100.64/10`, a WireGuard `10.x`), and a wrong yes spends the metered link.

**One answer, read two ways.** `metered_hold` (async) asks the system —
NetworkManager, or the connection cost through PowerShell — at most once per
`READING_ANSWERS_FOR` (60 s). The network and dispatch loops and the
capability must never wait on a subprocess, so they read
`metered_hold_now()`: the setting at once (`pause` / `allow`), the last
reading on `auto`. The health monitor's capability tick refreshes the reading
off the loop. While it holds:

- **The capability withdraws inference** — `can_serve_inference = false`, so a
  planner skips this node the way it skips one in an outage. Older builds read
  that field already: no new wire field, no feature bit.
- **A request that comes anyway is refused out loud** —
  `dispatch::admits_a_new_request(available, total, metered_hold)`, the
  metered answer a REQUIRED argument, so no peer-work path can be added that
  forgets it. The refusal is `ServiceUnavailable`-worded (`metered_refusal`),
  which the coordinator's existing path reads as "bar this node for the
  request and re-plan" with no penalty. It covers the window between the hold
  starting and the next capability reaching the requester.
- **Parts and prompt-cache snapshots are answered as a miss** — ShardTransfer
  with `ShardResponse::empty()`, PrefixKvFetch declined — so the requester
  fetches from another holder at once.
- **Relaying stops** — `relay_forwarding_enabled` adds the hold to the
  automatic donation (below).

Work already running for a peer finishes (a split mid-reply is not broken off);
the owner's own requests and downloads, repairs and gossip go on (throttling
gossip can partition a node, #91 (3)). An explicit `relay_forwarding = true`
or anchor mode is the owner's choice and is not held back.

**Measured** (2026-10-15, two nodes in an `unshare -rn` namespace, TinyLlama
held only by A, A on `pause`):

- B's chat while A held back: 503 in 7.6 s, A received **0**
  `RemoteGenerateRequest` — the capability alone kept B away.
- A switched to `allow`: B's chat 200 in 3.7 s through A, and A's "resumed"
  toast logged once.
- A back on `pause`, B's chat sent AT ONCE (before the capability tick): A
  logged `RemoteGenerateRequest refused — this connection is metered` and B
  had its answer in 17 ms; after the tick B's chat never reached A (A's
  request count unchanged, 2 → 2).
- B asked to add the model while A held back: A answered both part requests
  `Not serving a part — this connection is metered` (2 of 2), B held 0 parts.
  Control (A allowing from the start): B received both parts from A at once (109 MB of each within 90 s over loopback). After a refusal B sends that part to the model's origin (`shard_p2p_failed`, the existing path for every empty answer) until it lands, so in the probe's namespace, with no internet, it did not come back to A once A allowed again; on the internet the origin serves it, and offline mode drops the entry back to the peers (`pending_fetch_can_proceed`).

Tests: `a_held_back_node_refuses_new_work_and_lets_running_work_finish`
(red with the hold removed from `admits_a_new_request`),
`the_hold_is_read_without_asking_and_the_setting_answers_at_once`,
`this_node_holds_back_on_a_metered_connection_and_the_owner_is_told_once`.
Guard `every_upload_a_peer_starts_asks_whether_the_connection_is_metered`:
every dispatcher arm that takes peer work admits through
`admits_a_new_request` (planted self-test), ShardTransfer and PrefixKvFetch
ask before the read, and the capability's `can_serve_inference` expression
names the hold.

### Relaying: three defects found beside it

Wiring the hold into relaying found the relay switch did less than it said:

1. `relay_forwarding_enabled` read `relay_forwarding` and
   `relay_forwarding_auto` from the BOOT snapshot (#281's shape), so turning
   relaying off in Settings changed nothing until a restart. Now `cfg()`;
   `.config.network.relay_forwarding` joined the live-read guard's list. Test
   `relay_donation_follows_the_live_setting_and_the_metered_hold` (red with
   the boot read restored).
2. The discovery tick registered the DHT relay-service record when relaying
   began and never withdrew it. Now the falling edge calls
   `discovery::stop_providing_relay_service`. kad's `stop_providing` is LOCAL:
   records already stored on other nodes expire on their own (48 h TTL,
   republished every 12 h only while we still provide).
3. The circuit server (`relay::Behaviour`, always in the behaviour) accepted
   every reservation and circuit whatever the predicate said — the predicate
   only steered what we advertised. libp2p-relay 0.21 asks every
   `RateLimiter` on each reservation and each circuit request;
   `network::relay::ReservationsWhileRelaying` / `CircuitsWhileRelaying` answer
   with the live predicate (`SharedState::relay_for_now`, #586), and a
   refusal reaches the peer as `RESOURCE_LIMIT_EXCEEDED`, which its relay
   client treats as "try another relay".

**A circuit already open is ended** (2026-11-17, #473 (c)): it has no limit
left to run out, so the discovery tick closes each circuit's destination's
connection while this node does not relay (`relay::circuits_to_end`, below).
A split already running is left to finish; a network switch drops it with the
connection.

From the rules file (moved 2026-11-29):

**Relaying**: `SharedState::relay_forwarding_enabled` is the one answer (read live; the hold stops the AUTOMATIC donation only). It reaches the server through `SharedState::relay_for_now` — `network::relay::RelayAdmission`, a required `build_behaviour` argument, read by both limiters — and its DHT record is withdrawn on the falling edge (`discovery::stop_providing_relay_service`). Gotcha #861.

### A computer behind NAT relays for its own network (2026-12-12, FUTURE_WORK #586)

**What happened.** A processor VM whose only way out was a home computer, over Tailscale, asked that computer for
a relay reservation and was refused: the home computer sat behind double NAT, so `relay_forwarding_enabled`
(reachable from the internet, or told to) said no, and the VM could reach nothing else. A computer behind NAT is no
use as a relay to the internet — nobody outside can dial it — but it is the only way out for a machine that reaches
the swarm through it.

**Now.** `SharedState::relay_for_now` is who the circuit relay server serves: `Everyone` while
`relay_forwarding_enabled`; else `ItsOwnNetwork` while `relay_forwarding_auto` is on and the connection is not
metered; else `Nobody` (and `Nobody` whenever `network.enable_relay` is off: libp2p builds the server whatever that
setting says, so the limiters are what turn it off). Under `ItsOwnNetwork` a reservation is accepted only over a
direct connection from this host, or from a private range — RFC 1918, link-local, IPv6 unique-local or link-local,
100.64.0.0/10 — in which THIS computer holds an address of its own (`relay::reached_over_its_own_network`, read in
canonical form, against `relay::OwnAddresses`, the swarm's bound listeners), and a circuit only while such a
reservation is held.
libp2p-relay 0.21.1 hands a circuit's limiter only its SOURCE, so the destination is checked afterwards: the
reservation limiter records who reserved over the node's own network (`relay::OwnNetworkReservers`, written by
`ReservationsWhileRelaying` whoever the node relays for, so a node that loses public reachability keeps carrying
them), and a circuit to anyone else is ended as it opens (`relay::after_relay_server_event` on `CircuitReqAccepted`),
one already open when the answer changes at the next one-second check (`relay_for_seen`), and every discovery tick
checks again, busy or not (`relay::circuits_to_end`). A record leaves when its computer has no connection left (a
reservation ends per connection) or a reservation's lifetime and ten minutes after its last renewal, which libp2p's
own `ReservationReqAccepted { renewed }` refreshes; it holds at most 128 computers (`OWN_NETWORK_RESERVERS_MOST`). A
stale one costs nothing, since libp2p refuses a circuit to a computer holding no reservation.
Nothing else follows `ItsOwnNetwork`: the node advertises no relay, registers none in the DHT and forwards no
messages. Every status surface's `relaying_for_others` is `relaying_for_others_now`: everyone, or a circuit carried
for its own network.

**The address is not proof of membership.** Prior art (researched 2026-12-12): go-libp2p's relay `ACLFilter` asks
`AllowReserve(peer, addr)` and `AllowConnect(src, srcAddr, dest)`; Tailscale's peer relays serve only their own
tailnet, proven by a control-plane-vouched key, and DERP's `verifyClient` likewise; coturn's `denied-peer-ip` /
`allowed-peer-ip` gate by rule, and its loopback check was bypassed with an IPv4-mapped address (CVE-2020-26262). None
admits by the requester's address range, and for a reason: 100.64.0.0/10 is also an ISP's carrier-grade NAT, and a
port forward or container bridge numbers a stranger privately (`api::dashboard_trust::is_overlay_ip` refuses it as
proof of a tailnet for the same reason). The security review (2026-12-12) found the first build admitted a carrier's
other subscribers from 100.64 on every home node by default; a range now counts only where this computer itself
holds an address in it — a Tailscale interface does, a carrier's address sits on the router. Left as accepted: a
shared LAN (a hotel's, a campus's) is still "its own network", and a container bridge numbers every computer it
forwards. Here the range decides only WHERE relaying is of use from behind NAT; what
a computer that reached this one is given is what a reachable node gives any computer on the internet, bounded by
the same limits (`server_config_for`, the per-peer and per-IP rate limiters). The second review (2026-12-12) named the
same shape on one computer: a port forward on this host or its hypervisor — WSL2's NAT `portproxy`, `ssh -R`,
`docker-proxy`, `socat` — hands every computer it forwards a loopback or gateway address, so a node reached only that
way relays for whoever arrives through it while it advertises no relay; accepted on the same bound, upload alone. libp2p-relay already relays nothing over
a relayed connection (its handler is `dummy` there), and relay v2 connects only to a computer holding a reservation,
so an outsider cannot steer a circuit into the private network.

**Peers reach it in one exchange.** The VM still had one peer for ~5 minutes after its reservation: it cannot dial
anyone, and its own circuit address names the bridge's Tailscale address, which every peer-exchange answer drops as
non-public (`is_non_public_addr`, the guard against an answer steering a node's dials into its own network). So the
bridge names each live, connected own-network reserver in its answer by a bare circuit through itself,
`/p2p/<bridge>/p2p-circuit/p2p/<reserver>` (`helpers::circuits_to_name`, `bare_circuit_through`; at most four,
first, `pex_answer`), only while it carries circuits and only to an asker advertising `features::PEX_CIRCUITS` (an
older one would dial the bare form as given and fail: libp2p-relay 0.21.1 needs a relay address, `MissingRelayAddr`).
The receiver reads every entry through ONE function, `helpers::pex_entry_to_dial`: a circuit through the ANSWERER is
dialled behind the remote address of its own direct connection to the answerer (`NetworkManager::direct_address_of`),
whatever the entry put there, and dropped without one; any other entry only where it is public, as before. That
address is where WE reached the answerer (`connection_addrs`, dialled connections only) or, for a connection the
answerer opened, where it came from (`peer_remote_addrs`) — the second review (2026-12-12) found the first build read
only the former, and a bridge behind NAT opens every connection it has, so every circuit it named was dropped by the
very peers it was for (test `a_circuit_is_dialled_behind_a_bridge_that_reached_us_first`, red with the dialled
address alone). libp2p's
relay client opens a circuit over a connection it already holds to the relay (`priv_client.rs`, `DialReq`), so the
dial reaches nothing new and no private address of the bridge travels. Each of the bridge's peers asks it within a
peer-exchange round (2 min) and dials the VM through it. Prior art: libp2p's rendezvous protocol (a node registers at a
point others query — the bridge's answer is that point for its reservers); go-libp2p's autorelay publishes relay
addresses through identify and peer records, which here would carry the bridge's private address. Tests
`a_bridge_names_its_own_networks_reservers_only_to_an_asker_that_reads_them`,
`an_answer_names_the_computers_behind_its_answerer_first_and_few_of_them`,
`a_circuit_through_the_answerer_rides_the_connection_already_open_to_it`. Left as accepted (review 2): a circuit
dialled over a LAN connection to the bridge is recorded at the bridge's LAN address and reaches Kademlia like an
mDNS-dialled LAN peer's address already does; and a node in offline mode rides a LAN connection it already holds to a
bridge into that bridge's Tailscale reservers (`OfflineGate` judges transport dials, and the circuit makes none).

**A reservation is released when this node stops relaying for its holder.** libp2p-relay 0.21.1 cannot revoke one,
and a computer that reserved over the internet before this node stopped relaying for everyone keeps its reservation
until the renewal the limiter refuses, up to an hour. The first build ended such a computer's connection when a
circuit to it opened (`after_relay_server_event`) — which let any connected peer choose the moment, mid-request
(review 2). Now the relay server's events also keep `reserved_here`, every computer holding a reservation whatever its
network, and the flip (`relay_for_seen`) and every discovery tick release the ones no longer served with the circuits
(`circuits_to_end`): the moment is this node's, and the holder moves to a relay that serves it at once. The
event-time end stays for a reservation accepted in the race. `network.enable_relay = false` now turns
`relay_forwarding_enabled` off too: no relay server is built then, and the node had still advertised one and forwarded
messages for others.

**What a change must keep.** The reservation limiter runs LAST (`behaviour::build_behaviour`: libp2p stops at the
first refusal, so its yes is the acceptance it records). The address is canonicalised before it is classified.
Tests `a_computer_reached_over_its_own_network_is_told_from_one_on_the_internet` (red without the canonical form),
`the_relay_limiters_serve_its_own_network_and_record_who_reserved` (red admitting any address),
`relay_events_keep_the_record_and_end_a_circuit_it_no_longer_carries`, `a_node_that_stops_relaying_ends_its_circuits`
(red without `reserved_here`),
`a_node_relaying_for_its_own_network_keeps_only_those_circuits`,
`a_node_behind_nat_relays_for_its_own_network_while_it_may_relay_automatically`.

**Which dial connected is reported, not inferred (2026-12-12).** The field check (the reporter's VM behind its
bridge) turns on which of two racing mechanisms reached the VM: a circuit a peer-exchange answer named (`pex`), or
the relay record the bridge publishes (`relay_providers`). That fact lived only in a debug "Dialing" line on the
computer that dialled, so the field could not answer it. Each live connection is now kept as the network manager saw
it established (`state.metrics.peer_links`, `daemon::state::PeerLinks`): direct or a circuit through a named relay
(`relay::relay_named_by` — the peer before `/p2p-circuit`, bare circuits included), who dialled, and the site that
dialled it (`NetworkManager::dial_checked` keys the site by the dial's `ConnectionId`, taken at
`ConnectionEstablished`, dropped at `OutgoingConnectionError`, at most `MOST_DIALS_LABELLED`). `/api/admin/peers`
carries it per peer (`links`), the diagnostics report as "connections: N direct, M relayed; dialled by this node … (by
site), by peers …" with a line per relayed connection, and the relay server's reservations beside "relaying for"
(own-network ones counted apart). Display only. A probe joined to the live swarm read "9 direct, 1 relayed …
99aafc41 relayed via bfbfeebc, dialled by us (circuit_after_relay)", then the hole punch's direct connection beside
it. A circuit through a relay that DIALLED this node names the relay in no address — libp2p-relay 0.21.1's client
builds the circuit's local address from that connection's remote address and drops the relay's id
(`priv_client/transport.rs`, `relay_peer_id: _`) — so the relay is the peer whose direct connection has that remote
address (`PeerLinks::peer_at`, `relay::address_before_circuit`); a circuit is counted relayed on libp2p's own word
(`is_relayed`) whether or not its relay was named ("relayed via ?"; pre-release review, 2026-12-12). "libp2p" counts dials libp2p made itself (a hole punch, Kademlia, the relay client). Prior art: Kubo's
`ipfs swarm peers -v` (each connection's address, a circuit naming its relay, and its direction). The report's peers section gives each peer one line: its release, its connections in
those words, and the features this build has that it does not advertise, by name (`features::NAMED`, read against the
bits' own definitions by `every_feature_bit_is_named`, so a new bit cannot go unnamed) — what a split that left a peer
out, or a trailer a sender withheld, is read against; a settings line above names the longest conversation, private
mode and both relay switches. Tests
`the_report_says_which_dial_made_each_connection`, `each_connection_is_kept_until_it_closes`,
`a_circuit_names_its_relay_in_every_shape`, `every_feature_bit_is_named`.

## A hot computer takes no new work for others (2026-11-11, FUTURE_WORK #440)

**What happened.** The development laptop (Ryzen 7 5800H, RTX 3070 Laptop, 8 GB)
hard-froze under twenty minutes of sustained graphics-card load and would not
power on again until it had cooled (gotcha #1081). The load was a test of a
third-party program, but a SwarmLLM node serving the swarm puts the same load
on a volunteer's card for as long as peers ask. The telemetry showed every sign
well before the freeze: the card held at its 87 °C TARGET with clocks cut to
780 MHz (the driver's "SW Thermal Slowdown"), the processor's zone at 93-96 °C
for ~11 minutes, and `nvidia-smi` blocked for up to 17 minutes. Nothing in the
node read the card's heat at all; `inference::thermal` reads the processor,
only warns, and only in the model worker. The user: "swarmllm cant be locking
up peoples systems like that. it discourages use."

**Prior art** (searched 2026-11-11). GPU miners stop a card at a temperature
and start it again below a lower one (NBMiner: start = limit − 5; lolMiner
`--tstop`/`--tstart`). BOINC suspends GPU work while the user is active and
duty-cycles the processor, but reads no temperature. Apple's
`ProcessInfo.thermalState` asks apps to do less from `fair` on. Ollama, LM
Studio, llama.cpp, vLLM, Petals and exo have no guard. NVML's clock event
reasons separate the driver's own cooling (`sw_thermal_slowdown`, at the
target) from the hardware's protection (`hw_thermal_slowdown`, clocks at least
halved, at the slowdown temperature — 98 °C on this card). Taken: two lines
with a hold-off (no flapping), the card first, and the driver's word that it is
cooling the card, because a card at its target is not yet throttled by its
hardware.

**The rule.** `daemon::host_heat::HeatTracker` decides over successive
readings (pure, tested with a handed clock): a card at its target (within
2 °C, or the driver cooling it) for 120 s, its hardware protection on (at
once), the processor ≥ 93 °C for 300 s (laptop firmware holds ~95 °C under
load by design, so seconds there are normal), or the driver not answering for
a minute (`vram::graphics_driver_not_answering`, at once). It lets work back
only after `COOL_FOR` (60 s) with the card 7 °C under its target and the
processor ≤ 88 °C. An unknown reading is never hot and never cools a hot card
(a blocked `nvidia-smi` is the driver watch's to judge). Healthy release checks
touched 85.9-86.5 °C for a reading at most, so they never hold.

**The clock counts readings AT the hot line, and a known reading under it starts
it again** (the pre-release review, 2026-11-11). The first version
cleared the clock only at the COOL line, so between the two lines it ran on: a
card that touched 85 °C once and then sat at 81-84 °C, its driver not cutting
clocks, held after two minutes — and paced its owner's chats to half — on a
laptop's ordinary long reply. The cool line now only ENDS a hold (`card_warm` /
`processor_warm`, the last known reading above it). A card truly held at its
target keeps its clock through a dip: its driver reports the cooling
(`sw_thermal_slowdown`), which counts as at the target whatever the degrees.
Prior art: Kubernetes keeps a soft eviction threshold's first-observed time only
while the threshold is met (`thresholdsFirstObservedAt`,
pkg/kubelet/eviction/helpers.go: a threshold not met this round is dropped and
starts fresh), and the gate kit's sustained stops (`safety.sh`: card ≥ 87 °C for
120 s, zone ≥ 93 °C for 300 s) reset the same way — checked against every release
check's readings and the lock-up's. Tests
`a_card_just_under_its_target_restarts_the_clock`,
`a_processor_just_under_its_hot_line_restarts_the_clock` (red with the reset
switched off). Also from the review: a card whose target reads N/A had
`nvidia-smi -q` asked every round; the answer, N/A included, is now kept
(`HostHeatWatch::card_target_c`).

**Unknown is never hot — for long, either (the pre-release review, 2026-11-12).**
An unknown reading kept the clock running and the warm flag set, so one reading
at the target followed by a sensor that stopped answering held at 120 s,
stopped running work at 240 s and never resumed — a Linux driver updated under
a running system answers every `nvidia-smi` with an error at once, which is not
a STUCK call, so the driver watch never took over. Now a hold needs a reading at
the line NOW (`card_at_line` / `processor_at_line`), and a sensor with no known
reading for `READING_GONE_AFTER` (5 min) is forgotten — clock and warm flag —
so the hold it started ends after the hold-off. The running-work stop latched
on the hold's AGE, so a hold whose card had cooled, still in its 60 s hold-off at
120 s, stopped every peer's reply; it now latches only while a cause is present.
And the sensors themselves: only `nvidia-smi` was bounded, and the refresh held
its one-at-a-time flag while it waited for sysinfo's WMI or PDH, so a call that
never returned froze the guard in whatever state it was in — a stuck driver
unseen, a held computer held. `read_sensors_within` waits `SENSOR_READ_LIMIT`
(40 s: `nvidia-smi`'s three bounded calls at 10 s each, with room; the card's
readings are two NVML calls since #490) and reads
unknown past it; while that read is still out, the next round asks no sensor
(`sensors_out`, one stuck reader at a time, as `BoundedCommand` keeps one stuck
copy) and reads only the driver watch, which asks nothing. Prior art: kubelet's
eviction manager (`pkg/kubelet/eviction/helpers.go`): a threshold whose signal
has no observation is not met (`thresholdsMet`), a soft threshold evicts only
once MET for its grace period (`thresholdsMetGracePeriod`), a pressure condition
lasts only while observed within the transition period
(`nodeConditionsObservedSince`, kubelet's default 5 min). Tests
`a_hot_reading_followed_by_silence_holds_nothing_back`,
`a_hold_ends_once_its_sensor_has_been_silent_five_minutes`,
`running_work_is_not_stopped_on_a_computer_that_has_cooled`,
`a_sensor_that_does_not_return_is_unknown_and_never_asked_twice` — each red
with its fix off. Left (FUTURE_WORK #440): a desktop card held at its target by
its fan curve cycles; a paced step's pause is inside the timings peers keep.

**Where it applies — the metered rule's choke points.** The hold joins the
metered hold in ONE answer, `SharedState::peer_work_hold_now` → `PeerWorkHold`,
which every dispatch admission takes as a REQUIRED argument, the
prompt-admission ask answers with, and the capability withdraws inference for.
A peer that asks anyway is refused `ServiceUnavailable` ("this machine is
cooling down"), which the coordinator reads as "re-plan elsewhere" with no
penalty and nothing retracted. The owner gets one toast per change
(`heat_paused`, `card_unresponsive_paused`, `heat_resumed`) and the diagnostics
report a `heat:` line. The health tick reads the heat every round (30 s)
whatever the swarm's size; the capability is rebuilt at the broadcast cadence.

**Test nodes run without it.** `SWARMLLM_HEAT_GUARD=0` is set by every script
that starts throwaway nodes (`examples/rig_share.sh`, the standalone rigs,
`release_gate.sh`, the card rigs) — a rig measures, and the safety kit guards
the test machine. Never in the safety kit itself: `live_node_swap.sh` sources
it and restarts the user's own node with the inherited environment.

**Work already running stops too (step 3, 2026-11-11).** A split's every
step is its own forward and a whole reply runs as one task, so a hold of NEW
work alone left both running for as long as the peer kept asking. The tracker
latches a second level, `HeatTracker::stops_running`: `RUNNING_WORK_STOPS_AFTER`
(120 s) into a hold — four minutes after a card reached its target — or at once
on a stuck driver or the card's hardware protection (`HeatCause::
stops_running_at_once`); it clears only with the hold, so a driver answering
again inside the hold-off does not hand a stopped split its steps back. It
rides in the same answer, `PeerWorkHold::Heat { stops_running }`, and wins over a
metered connection there (a metered answer would let running steps through).
At that level `admit_own_forward` and `admit_stream_chunk` refuse EVERY forward
(`ForwardRefused::CoolingStopsRunning`, `heat_stop_refusal`: "has stopped the
work it was running for other machines"), and the health tick, every round
while it holds, aborts each reply in `inbound_generate_aborts` — a whole model
handed here, a split led here — whose last frame then says the same words
(`remote_generate::ended_reply_words`) instead of "task join: cancelled". The
coordinator reads `ServiceUnavailable`: a split segment fails over or the
request re-plans; a reply that already reached its reader is CONTINUED from
what it received (`router::continuation_after`, #236); a whole-model holder is
held to one layer fewer (#378), and its next forward is refused by the hold and
barred. Nobody is charged (`failure_is_penalty_worthy` exempts the class).
Prior art: Kubernetes' node-pressure eviction (a soft threshold evicts after
its grace period, a hard one at once, and the pressure condition is held a
while after the signal recovers); BOINC's suspended GPU task restarts from its
last checkpoint — ours is the coordinator's received text. Costs accepted: a
tensor-parallel group's coordinator waits one AllReduce (10 s) and fails that
request (`Internal`, not retried) — TP groups form only where a request needs
one; a step already running finishes (a pause works only between steps).
Fault for a rig: `SWARMLLM_FAULT_HOST_HEAT=file:<path>` reads the fault from the
file at each reading, the real one while it is absent, so a node can be made
hot mid-reply.

**A prompt piece starts a request (found 2026-11-11 while doing step 3).** A
long prompt goes in pieces (#171), each a chunk of ONE stream, and the stream
branch of the dispatcher took only `StreamWorkSlot` — no hold, no swarm-use
verdict. Every piece carries `sequence_num == 0` like a whole prompt pass, and
the decode steps after it are continuing work, judged by neither rule. So a
prompt long enough to go in pieces was served on a metered connection, on a
computer cooling down, and for a computer that shares nothing — the one-
invariant-N-paths shape: the rule lived in the path that admits a forward on
its own, and the second path that admits one never called it. Now
`admit_stream_chunk` judges every piece (a stream with nothing in flight here
cannot tell its first piece from a later one, and a request that has written
nothing is still new) by the hold and the requester's swarm use; the slot
reserve is not applied to a piece (a stream's pieces share one slot, and a
refusal under load would fail a pass half read). The guard counts
`admit_stream_chunk(` calls too.

**What it does not do yet** (#440's next steps): the owner's own requests are
not slowed (step 4); the processor reading is Linux's (Windows needs the
`\Thermal Zone Information` counter, stage B). *(Both since built: step 4 paces
the owner, stage B reads the zone on Windows, and stage D (2026-11-18) asks
Windows for the same zone from a WSL2 node — one long-lived `powershell.exe`,
`inference::thermal::wsl_zone` — where the kernel shows no processor sensor.
The processor rule replayed over 313 h of this laptop's zone would have held
14 times, 2.4 h, each under a rig, gate or long processor run: FUTURE_WORK
#440 (D).)*

**Tests.** The pure tracker's (`daemon::host_heat::tests`: the lock-up's own
readings hold after 120 s, a release check's burst never does, the two lines,
the hold-off, unknown readings; the running-work stop's grace, its hard
thresholds and its latch); the dispatcher's
`a_held_back_node_refuses_new_work_and_lets_running_work_finish` for both
reasons, `a_hot_node_that_stops_running_work_refuses_a_running_requests_next_step`
and `a_prompt_piece_starts_a_request_and_a_streamed_check_continues_one`;
`a_reply_ended_to_cool_down_is_continued_elsewhere_not_failed`; the guard `every_new_request_a_peer_starts_asks_whether_this_node_holds_back`
with its planted self-test; and a dev daemon started with
`SWARMLLM_FAULT_HOST_HEAT=driver` (the hold, the toast, the capability).

From the rules file (moved 2026-11-29):

`SharedState::peer_work_hold_now` is the one answer to "does this node take a peer's NEW request": `PeerWorkHold::Metered`, `Updating` (#444: `update_restart::drain` → `arch-state-and-config.md`) or `Heat` (`daemon::host_heat`: the card hot or cooling for `CARD_HOT_FOR` (120 s), its hardware protection on, the processor ≥ 93 °C for 5 min, or a reading of the card stuck a minute; resumes after `COOL_FOR` (60 s)). **Unknown is never hot**: a sensor silent `READING_GONE_AFTER` (5 min) is forgotten; sensors are read off-loop within `SENSOR_READ_LIMIT` (40 s) (`refresh_host_heat`). Every dispatch admission takes it as a REQUIRED argument (`admits_a_new_request`, `admit_own_forward`, `admit_stream_chunk`); prompt admission answers with it (`hold_refusal`); `can_serve_inference` reads the same predicate. Refused `ServiceUnavailable` (`heat_refusal`): re-plan, no penalty. **Running work stops too** (`PeerWorkHold::Heat { stops_running }`, latched): after `RUNNING_WORK_STOPS_AFTER` (120 s), at once on a stuck driver or hardware protection — forwards refused (`CoolingStopsRunning`), replies aborted (`inbound_generate_aborts`) so the coordinator fails over (#236). Off: `SWARMLLM_HEAT_GUARD=0` — every script that starts TEST nodes sets it; never the safety kit (`live_node_swap.sh`). Fault: `SWARMLLM_FAULT_HOST_HEAT=card|protecting|processor|driver|cool`, or `file:<path>`.

## A computer that shares nothing may look at the swarm, not use it (2026-11-04)

**What happened.** A node in Russia (`54c49961`, v0.3.268, 2026-11-02 → 11-04) held no parts,
ran two releases behind with its updates off, and used the swarm's models; the download ring
twice handed it parts it never fetched (FUTURE_WORK #400). Nothing stopped it: the dispatcher's
caps (`admits_a_new_request`, `PeerWorkSlot`) limit how MUCH a peer runs here, never WHO. The
user's direction (2026-11-04): a computer that does not contribute may SEE the swarm but not
use its models; once it holds a couple of parts, use works; the anchor is the only node with
none; and a computer two releases behind should not be served either.

**What was chosen, and why.**
- **A threshold on what the requester announces, judged by the SERVING node.** The book's test
  (`docs/book/src/architecture/security.md` § "Misuse of the Network"): a limit counts only if someone other than the party
  it stops enforces it. The serving node sees only the requester's capability, so the rule is a
  threshold on it, not a ledger — IPFS BitSwap's debt ratio and Petals' planned points both judge
  what the serving side can observe; BitTorrent's tit-for-tat judges observed upload, which a
  swarm with dormant credits has no record of (`docs/CREDITS_DESIGN.md`).
- **A forward is judged as the coordinator it names, not the hop that sent it** (`layer_forward::judged_as`,
  pre-release review of v0.3.271). A prompt pass between two peers is chained straight from one to the
  other (`pipeline::distributed`), so the second peer's sender is the first — a computer serving its own
  range, which can share a single part. Judged by the sender, it refused an honest coordinator's split and
  got itself barred. The name is cleartext the seal does not authenticate; a modified program naming a
  computer in good standing gains nothing it could not get by claiming parts it lacks, which this gate
  never claimed to stop. Test `a_chained_prompt_pass_is_judged_as_its_coordinator_not_the_hop_before`.
- **2 parts, not 1** (the user's "1-2 shards"): one small part kept by hand is a token.
- **Auto-manage is NOT the gate.** This project's own laptop node runs with automatic downloads
  off by choice and shares 231 parts; what a computer SHARES is the fact, how it got there is not.
  `NodeCapability::auto_manage` is shown, never judged.
- **Version: two releases behind, against THIS node's signed update check.** One behind is the
  normal state for the minutes an update takes. A peer's advertised version never sets "newest":
  one peer claiming 9.9.9 would make every node refuse itself — the rule `update::PeerVersionWatch`
  already keeps. Counted in PUBLISHED releases since the same day (§ below): an unpublished
  number (.263, .267) no longer counts.
- **The parts gate withholds only USE.** Parts keep flowing to a computer that shares too few —
  fetching is how it starts to share (and since #518, 2026-11-29, the download pass fetches its shortfall past the rules that
  spread copies, which had left a new install nothing to fetch: `docs/invariants/memory.md` § "A computer short of
  the parts it needs to use the swarm") — and it hears the swarm. The VERSION half was widened the
  same day to cost a computer its connections too (§ "A computer two releases behind loses
  contact", below).
- **The refusal reaches an older coordinator correctly**: `ServiceUnavailable`-worded, which
  `router::message_means_peer_cannot_serve` reads as "bar this peer, re-plan, no penalty, no
  retraction" on every release. A new coordinator also refuses ITSELF up front (`request_scope`
  keeps the request on self + pool; the scheduler answers the typed error when the plan needs
  parts outside that), so it does not ask peers that would say no.
- **No LAN exemption**: `is_lan_peer` cannot tell the same Wi-Fi from a VPN (the metered hold's
  reason, § "A metered connection holds back what this node uploads for others"). A household
  that wants its machines to serve each other links them in a pool.

**What the pre-release security review changed (2026-11-04, five findings).**
1. *A recorded capability played back got an honest peer refused swarm-wide.* The capability
   carries no stamp, and gossip's freshness filter covers pings, part announcements and credit
   gossip only, so any member could republish a peer's frame from its first boot (no parts) or
   from before it updated. Now a capability naming an OLDER version than the one held is never
   installed (`swarm_use::capability_may_replace`, at the installer in the dispatcher): a
   node's version changes only across a restart, and a restart drops its registry
   entry, so within one entry's life an older version is a recording. Parts are judged as the
   MORE of the capability's list and the parts its announcements credited it here
   (freshness-checked), so fewer parts in a replay do not count. Replay still degrades ROUTING
   as it did before (a stale `hosted_shards`) — FUTURE_WORK #402 stamps the capability.
   **Stamped since 2026-11-07 (#402):** `NodeCapability::issued_at_ms` (the sender's clock when it
   built the capability, `#[serde(default)]`, `0` from an older node) — a capability of the version
   held arriving on GOSSIP is installed only when built LATER than the held one (an equal stamp is
   the same frame again, which gossipsub never repeats — only a replay does; two unstamped ones are
   taken as before), and a refused one's latency readings are not merged either. One sent DIRECT
   is taken whatever its stamp: only the peer itself can send it (the connection's peer is the
   sender; the kind is never relayed), and the security review found a peer whose clock was SET
   BACK would otherwise be refused for as long as the step — its catch-up at the next connection
   now puts it right, and its gossip is ordered from there. libp2p's rule for routing records (RFC 0003: a receiver takes
   only a greater `seq`; the clock MAY be it, so nothing is kept across a restart — a restarted
   node's capability is newer by its clock, where a boot counter would need the disk). Never news
   (`capability_news` carries it over like uptime, or every round would broadcast). A stamp is
   kept at most `GOSSIP_AHEAD_SECS` (5 min) past our clock (`swarm_use::issued_at_as_kept`, in
   `capability_as_kept`): kept as sent, a clock an hour fast that was then set right would have its
   computer's capabilities refused for that hour; for such a computer (> 5 min fast) replay is
   ordered no better than before. The DHT installer went in the same change — no node ever wrote
   a `/swarm/node/` record, so it never ran. Tests
   `a_capability_built_before_the_one_held_never_replaces_it`,
   `a_stamp_far_ahead_is_kept_at_most_five_minutes_past_our_clock`, and the stamp in
   `an_idle_nodes_capability_is_not_news_round_after_round` — each red with its part off.
2. *A tag on the release page decided "newest" before any signature was checked*, and a new
   minor version counted as infinitely far: a mistyped `v0.4.0` (or a hijacked publisher) would
   have had every node refuse itself and every peer. Now only a release whose signature verifies
   at check time counts (`UpdateInfo::signature_verified`, set by `check_for_update` through the
   install's own `verify_release_authenticity` — the sidecar and its `.minisig` are small, no
   binary is fetched), and a new series' first release is ONE release, each patch one more
   (`releases_behind`, erring toward letting a computer in).
3. *A head's own refusal crossed the wire with the wrong subject.* The scheduler raised it for a
   split led here for a peer; the requester read the text as a 500 from the head, blamed it, and
   showed its owner advice about another machine. Now the scheduler raises it only for the
   owner's requests (`route_plan_override(..).lead_here` skips it), and the hand-off's one
   failure translator (`worker_failure_for_the_coordinator`) sends it as plain "cannot serve".
4. *This node's own count disagreed with its peers'.* It counted the registry's credit, which
   includes withheld copies and parts failing their checks; peers count what it ANNOUNCES. Now
   `swarm_use_here` reads `own_shard_announce` (the registry only before the first announcement).
   **Narrowed 2026-11-29**: that made the gate wait up to a health round (~30 s on the real swarm)
   after a new install's second part landed, while its peers already credited it — a download's
   `Complete` goes out on gossip and each peer records the holder on receipt
   (`progress_claims_the_peer_holds_it`). The gate now counts
   `parts_toward_using_the_swarm`, the one count the downloads and prune use (#518): the larger of
   the announcement and the registry's first-hand parts outside withheld models — so withheld
   copies still count nothing. Test
   `a_part_counts_toward_the_gate_the_moment_it_lands_unless_withheld`. Prior art: BitTorrent's
   HAVE (BEP 3), sent and counted the moment a piece's hash passes.
   Left: a host for which no update asset is published (#246's missing baseline) records no
   update, so it believes itself level while updated peers refuse it — their refusal tells its
   owner to update.
5. *A refused vision encode is silent* (the requester waits out its timeout) — the pre-existing
   shape of FUTURE_WORK #123, unchanged.

**Limits.** A modified build can announce parts and a version it does not have, and a node key is
free: this stops the released program, used as released, from taking without giving. A refused
computer's whole-held models still run there.

**What a change must keep.** The verdict is asked inside `admits_a_new_request` with the
requester's verdict REQUIRED (no path starts a peer's request without it), only at a request's
FIRST forward (`sequence_num == 0`) so a reply under way is never cut off; "newest" is never a
peer's claim nor an unsigned tag; an older-version capability never replaces a newer one; the
owner's refusal never reaches a peer as itself; the parts half gates nothing but use.
Tests: `swarm_use::tests::*`, `a_computer_that_shares_too_little_reaches_only_itself`,
`a_heads_own_swarm_use_refusal_reaches_the_requester_as_cannot_serve`,
`a_computer_that_may_not_use_the_swarm_is_refused_the_requests_it_starts`,
`cli::status::tests::a_node_that_may_not_use_the_swarm_says_why_and_how_to_lift_it`.

From the rules file (moved 2026-11-29):

`SharedState::swarm_use_of_peer` (the dispatcher, for every request a peer STARTS here: `admits_a_new_request`, a tensor-parallel prompt pass, every stream prompt piece `admit_stream_chunk`) and `swarm_use_here` (`pool::scope::request_scope`; the scheduler's `TooFewPartsToUseTheSwarm` / `TooFarBehindToUseTheSwarm`) are the one rule, `swarm_use::verdict`: at least `PARTS_TO_USE_THE_SWARM` (2) parts announced AND fewer than `RELEASES_BEHIND_TO_LOSE_USE` (2) releases behind the newest THIS node's update check found SIGNED (`UpdateInfo::signature_verified`) — never a peer's claim (`PeerVersionWatch`'s rule).

- Judged from what the peer says of itself: its capability's version and the MORE of its capability's and announced parts; this node by **`SharedState::parts_toward_using_the_swarm`** — its announcement or, from the moment a part's check passes, the parts its next one lists (withheld copies never): its peers credit a part on its gossiped `Complete`, so the gate waits for no health round (2026-11-29).
- The refusal is this node's OWNER's: never raised for a split led here for a peer; `ServiceUnavailable`-worded (`SwarmUse::peer_refusal`): bar and re-plan, no penalty. Behind is counted in PUBLISHED releases (`ReleasesKnown::behind`). The PARTS half withholds only use; the VERSION half costs connections (next rule). Display: `swarm_use_json`, `NodeCapability::{auto_manage, updates_itself}`.

## A computer two releases behind loses contact, not only use (2026-11-04)

**What happened.** The swarm-use gate (above) refused the requests of a computer two releases
behind and kept talking to it — gossip, parts and the DHT — for the stated reason that cutting
older releases off splits the swarm at every release. The user's direction the same day: *"we
need to protect the system against freeloaders, through version releases. if they dont update
they lose communication."* The Russian node (`54c49961`) was then two releases behind with its
updates off.

**Why two behind does not split the swarm at a release.** One behind keeps EVERYTHING: that is
where every node is for the minutes auto-update takes after a release, so no release separates
an updating node from anyone. A node two behind has missed a whole release — it is not updating.
The constant is the use gate's (`RELEASES_BEHIND_TO_LOSE_USE`): one rule, two consequences.

**Prior art.** Bitcoin Core disconnects a peer below `MIN_PEER_PROTO_VERSION` at the version
handshake ("using obsolete version …; disconnecting") — no ban, it may come back. Ethereum's fork
identifier (EIP-2124) is checked at the handshake too: a peer on a fork this node has passed is
rejected as STALE, while one merely behind on the current fork is accepted as SYNCING — our one
behind. Both decide BEFORE anything else is sent, which is why this build names its release in
libp2p Identify (`swarm_use::agent_version`, `swarmllm/<version>`; older releases send
`rust-libp2p/…`).

**What was chosen.**
- **Judged on the computer's OWN word only** (`SharedState::note_peers_own_version` →
  `peers_own_versions`): its Identify agent version, or a capability it sent DIRECT while
  connected (`note_capability_heard`). Never a gossiped or DHT-stored capability: they carry no
  stamp, so another node can play an old one back (the first security finding above) — and a
  disconnect is harsher than a refusal. The newest it states wins; the note goes with its last
  connection (`forget_peers_own_version`). A replayed DIRECT message is impossible: a direct
  sender is the connection's own peer, a relayed one is proven and replay-guarded (§ "A relayed
  body is its origin's only once its origin is PROVEN").
- **Acted on in ONE place, the network loop** (`NetworkManager::cut_off_peer`): at Identify,
  before the computer is registered or caught up, when its Identify names a release; else on the
  30 s liveness tick (`cut_off_peers_too_far_behind`), for an older release's capability and for
  any connected computer a newly published release has put two behind. The cut blocks the peer
  (libp2p `allow_block_list`: its connections close and new ones in either direction are refused),
  drops it from Kademlia's table, and `dial_checked` and `try_enqueue_redial` skip it.
- **At most `MAX_CUT_OFF` (1024) blocked at once** — keys are free, and each claiming an old
  release would hold a block and an entry for 10 min; past the cap a computer is disconnected,
  not blocked (the cap `foreign_peers` has, for the same reason).
- **For `CUT_OFF_FOR` (10 min), then judged again** on what it says on its next connection. An
  old computer costs one connection and Identify per 10 min per computer that cut it — and, while
  it runs a release older than v0.3.271, this node's catch-up (capability and parts list), since
  its version arrives only after. A computer that updated waits out at most the rest of 10 min at
  each computer that cut it. Bitcoin Core's plain disconnect would be re-dialled within seconds
  (libp2p re-dialled foreign peers every 20 s-4 min, § "Completing libp2p Identify").
- **Behind is counted in PUBLISHED releases** (`ReleasesKnown::behind`): the update check already
  lists the newest releases (`update::RELEASES_ASKED_FOR`, 10; 30 until 2026-12-28); it now keeps the versions listed (`UpdateState::releases_listed`).
  .266 when .268 came out was ONE release behind (.267 was folded into .268, never published) —
  counted by numbers, a disconnect a release early. The list is unsigned, so it may only LOWER the
  count of version numbers, never raise it. **No list, nobody is judged behind** — before the
  first update check (30 s after start), with checks off or GitHub unreachable, and while the
  check writes the state: the first version counted numbers there, which the security review
  showed cuts a computer one published release behind across a skipped number, every such peer
  at once on the tick that met the write. A release held from an earlier check that the next
  check no longer finds was withdrawn (.199) and is forgotten (`update::forget_a_withdrawn_update`):
  it stayed the "newest" until a restart.
- **A pool device is never cut** — the owner admitted it — and while the pool state is being
  written nobody is (`pool::scope::pool_membership` answers `None`; `is_pool_member`'s "not a
  member" on contention is the safe direction for trust and the wrong one here). Judged next tick.
- **Nor is a computer this node bootstraps from** (`SharedState::bootstraps_from`, added the same
  day): its `/p2p/` id in the live `network.bootstrap_peers` — the built-in anchor unless the
  owner opted out. Every fresh install joins through the anchor, and its updater is a separate
  root timer (`deploy/anchor/`) that had been hourly while its operator updated it by hand; two
  releases close together with that timer stalled would have had every updated computer drop it,
  and new installs could then join nobody. The id is the connection's authenticated key, so no
  other computer can claim the exemption. Bitcoin Core's `noban` permission for a peer its operator
  configured (`-whitelist`), and geth's trusted nodes, are the same exemption. The anchor's timer
  now checks every 4 minutes (a conditional request: GitHub's 304 costs no quota), so it is
  behind for minutes, not hours. Test `a_computer_this_node_bootstraps_from_is_never_cut_off`.
- **Updates still reach a cut computer**: they come from GitHub (`update::check_for_update`),
  never from peers, so an unmodified install with updates on comes back by itself; with updates
  off its dashboard says why (`netstatus.behind`, shown with no peers too — "Solo" or "Offline"
  would have hidden the reason) and so does `swarmllm status`.

**Limits.** The version is the computer's own claim: a modified build can claim the newest (the
same limit as the parts gate). A host for which no update asset is published (#246's missing
baseline) cannot update, believes itself level (its check records no update) and is cut — the
release pipeline publishes every asset, and the update notice says "no build for this computer".
While the swarm moves to v0.3.271, a computer on an older release that still talks to a cut one
may forward its gossip (GossipSub forwards without our validation): harmless, since nothing plans
with or fetches from a computer it is not connected to (`connected_node_ids`, § "Scheduler
Liveness Oracle"), and once every computer cuts it nobody forwards it. The same transition let a
cut computer's request reach this node RELAYED by a computer that had not cut it — closed in
§ "A computer this node has not heard from is not judged allowed" below (#403). A block is enforced only once the connection is
up, so the cut computer — whose older release does not know it was cut — re-dials every 2-5 s
for the 10 minutes, each attempt a Noise handshake here (logged at `debug`); measured on the
live swarm, 0 connections were let through in the 2.5 min watched. An older release's capability
that arrives before this node has finished its Identify is dropped by the sender check, and it is
sent direct only once, so such a computer goes unjudged until it reconnects — gone once older
releases are.

**Seen on the live swarm (2026-11-04, a probe node of this build, auto-manage off):** of eight
computers, the one on 0.3.268 (`54c49961`, `releases_behind=2`) was disconnected at the first
liveness tick, 33 s after it connected, from the capability it sent as it connected; the seven on
0.3.270 stayed (`releases_behind=0`), and it did not get back in over the 2.5 min watched.

**An older release is judged at Identify too (2026-11-11, gotcha #1079).** A release before
v0.3.271 names no release in Identify, so it was judged only by the capability it sends DIRECT as
it connects — and that message went missing twice. On 11-06 it arrived before Identify and was
dropped (#415, fixed by holding it). On 11-10 the v0.3.268 computer `54c49961` was cut 30 times in
a row, then reconnected at 17:38:54Z, the second it started (its `uptime_seconds`, 27210 at
01:12:24Z), and stayed connected 7.5 h, 12 releases behind, while our own peer list rated it
`too_far_behind`: a release that old sends its catch-up only once its first health round has set
`local_capability` (`git show v0.3.268-alpha:src/network/manager/identify.rs`), and its later
capabilities go by gossip, which this rule never reads. Its Identify said enough all along:
libp2p's own agent (`rust-libp2p/<identify version>`, `libp2p-identify` 0.47's default) means a
build before `agent_version` landed (e641dd2a, Cargo.toml then 0.3.270-alpha), so it runs v0.3.270
at most. `swarm_use::release_in_agent` reads it so at Identify — the newest such a computer can
run, so never judged further behind than it is; asked only of a computer that speaks SwarmLLM, on
its own authenticated connection, so the only computer it can cut off is the one that sent it. Any
other agent naming no release is judged by its capability, as before. No wire change.

**What a change must keep.** One judgment (`SharedState::cut_off_for`) and one actor (the network
loop); never a gossiped or DHT capability as the evidence; one release behind keeps everything;
"newest" signed, never a peer's claim; a pool device exempt; the list only lowers the count, and
no list judges nobody.
Tests: `a_computer_two_releases_behind_is_cut_off_and_a_pool_device_never_is`,
`a_computer_is_judged_on_the_release_it_stated_itself`,
`a_release_number_never_published_does_not_count_as_a_release`,
`this_build_names_its_release_in_identify_and_older_ones_do_not`,
`an_older_release_is_judged_by_the_libp2p_agent_it_sends`,
`a_computer_two_releases_behind_is_cut_off_at_identify`,
`the_liveness_tick_cuts_a_computer_whose_own_capability_names_an_old_release` (all red with
`cut_off_for` answering `None` / the list ignored), `computers_cut_off_are_blocked_only_up_to_a_cap`,
`update::a_withdrawn_release_is_forgotten_at_the_next_check`.

From the rules file (moved 2026-11-29):

`SharedState::cut_off_for` is the one judgment (never a pool device, never a computer this node bootstraps from — `SharedState::bootstraps_from`, Bitcoin Core's `noban` — nobody while the pool state is busy); `NetworkManager::cut_off_peer` the one actor, on the network loop: at Identify, before registering or catching up, on the release the agent version names (`swarm_use::agent_version`, `swarmllm/<version>` from v0.3.271; libp2p's own `rust-libp2p/…` reads as v0.3.270 at most — `swarm_use::release_in_agent`, #415, #1079), and on the liveness tick over `peers_own_versions` — only what the computer stated ITSELF (`note_capability_heard`), never a gossiped or DHT one. The cut blocks it (`allow_block_list`), drops it from Kademlia, and `dial_checked` / `try_enqueue_redial` skip it, for `CUT_OFF_FOR` (10 min), at most `MAX_CUT_OFF` (1024) at once. A relayed body whose PROVEN origin is cut off is refused (`origin_is_cut_off`). One release behind keeps everything; a cut computer still updates from GitHub.

## A peer's catch-up that lands before its Identify is held, not dropped (2026-11-06, #415)

**The rule.** A message a peer sends point to point reaches the dispatcher with an authenticated
sender only once this node has handled the peer's Identify — `peer_to_node` is filled there, with
the registry entry and `connected_node_ids`. Identify is its own substream, and nothing orders it
against request-response, so a peer that handled OUR Identify first can have messages land before
its own is handled here. **`NetworkManager::dispatch_authenticated` is the one choke point**: a
message from a peer with no NodeId yet is HELD (`network::manager::before_identify::HeldUntilIdentified`)
when it is a catch-up kind — `NodeCapabilityUpdate` within `dispatch::capability_fits`,
`ShardAnnounce` within `fits_one_message` — at most `HOLD_PER_PEER` (8) messages and
`HOLD_BYTES_PER_PEER` (1 MiB, counted as JSON) a peer, `HOLD_BYTES_IN_ALL` (8 MiB), `HOLD_PEERS` (32)
peers and `HOLD_PEERS_PER_NETWORK` (4) from one `NetGroup` (#299: keys are free, networks are not),
`HOLD_FOR` (10 s); the Identify handler hands them on in the order they came once the peer is
mapped, registered and connected (`release_held_until_identified`), and forgets them on every path
that refuses the peer (foreign, a forged key, cut off at Identify) and at the last close; the
liveness tick expires the rest. Anything else from such a peer is dispatched as before, with no
sender.

**What it replaced.** Every such message was dispatched with `sender: None`, and the dispatcher's
arms that require a sender dropped it at `debug!` ("Dropping unauthenticated …"). The newcomer
catch-up is exactly the pair sent at that moment (#120 the capability, #359 the parts list), so the
fix for "a restarted node plans splits blind" lost its race whenever the receiver's Identify
handling was the slower: on a busy start, or when the receiver dialled (as a QUIC client it is
established half a round trip before the peer, which then requests its Identify, gets it and sends
the catch-up while the receiver is still handling the peer's).

**Measured.** Real-link rig logs at `-v` (2026-10-29): 11 capability and 8 parts-list drops, each
seconds after a start; in `real_link_flow3/H_3_flowhalf.log` the IT peer `9594e1ff`'s pair was
dropped at 12:09:54.547 and its Identify handled at 12:09:54.892. On the live node (`info`, so only
the outcome): a v0.3.268 computer (`54c49961`, Russia, ~312 ms) was cut 28 s after each of two
connections it DIALLED to a node up for hours (13:27Z, 13:38Z), and never after either of the live
node's two STARTS (14:01Z, 14:14Z; connection ids 7 and 1, this node dialling in its first second;
its Identify handled 800 ms after the connection) — an older release names its release only in that
capability, and the cut-off takes no gossiped one (`peers_own_versions`, next section).

**Prior art.** Bitcoin Core rejects a message before `VERACK` — sound only because its handshake and
its messages share one ordered TCP stream. go-libp2p deliberately starts protocols before Identify
finishes to save a round trip (go-libp2p #2551), so the order is the application's to restore. The
hold is TCP's out-of-order queue in miniature: bounded, released in order, dropped with the
connection. Deriving the sender from the connection's key alone (it IS authenticated by the
handshake) was weighed and not taken: the handlers also assume the registry entry and the connected
set Identify creates — a capability with no registry entry is not installed, and the cut-off's note
needs the peer connected — and a peer cut off AT Identify would have had its early messages acted on.

**What a change must keep.** Hold only what a peer sends as it identifies us, within the bounds the
dispatcher applies to it; never hold a tensor forward or anything unbounded. Release only after the
mapping, the registry entry and `connected_node_ids` are in place, in arrival order; never release
for a peer refused at Identify. A new early-sent kind joins `before_identify::is_a_catch_up`. Tests
`a_capability_that_arrives_before_identify_is_handed_on_after_it` (red without the hold: the
capability reaches the dispatcher at once with no sender),
`what_a_computer_cut_off_at_identify_sent_first_is_dropped`, `before_identify::tests`.

From the rules file (moved 2026-11-29):

**`NetworkManager::dispatch_authenticated`** (the one choke point) HOLDS a catch-up kind from an unmapped peer — `NodeCapabilityUpdate` within `dispatch::capability_fits`, `ShardAnnounce` within `fits_one_message`, `NicknameGossip` within `validate_nickname`; 8 messages and 1 MiB a peer, 8 MiB in all, 32 peers and 4 a `NetGroup`, 10 s (`network::manager::before_identify`) — and the Identify handler hands them on in order once the peer is mapped, registered and connected; a refused or gone peer has them dropped. A new kind a peer sends as it identifies us joins `is_a_catch_up`; never hold a forward or anything unbounded.

**And this node's bulk sends go at most 32 in flight per peer (2026-12-10, FUTURE_WORK #569).** A
catch-up held here is no use if it never lands: libp2p request-response takes at most
`max_concurrent_streams` (100) per connection, inbound and outbound together, each held a full round trip
until its ACK, and past it DROPS an inbound stream (`WARN libp2p_request_response::handler: Dropping inbound
stream because we are at capacity`, naming no peer) and refuses an outbound one (`max sub-streams reached`).
Two computers meeting send each other their catch-ups, a manifest digest with one upload claim per model
(~70) and pull answers of up to two messages per model (≤ ~128) inside one round trip. On this laptop's
restart (14:41Z) three inbound streams were dropped and one outbound refused 130 ms after Australia's
Identify, and Australia's parts list never arrived: its `hosted_shards` read 0 here for 9+ minutes while
the LAN node listed its 373 parts; on the next restart 15 inbound drops and 2 outbound refusals hit the US
peer's burst; 89 `max sub-streams` lines since 12-06. The bulk kinds — `ManifestDigest`, `ManifestPull`,
`ModelManifest`, `HfSourceGossip`, all re-asked by the peer on its own — go through
`network::manager::bulk_window` (`BulkWindow::goes_now`): 32 in flight per peer, the rest queued in order
(≤ 256), each sent as an earlier one is answered or fails (`send_bulk_in_turn`, a dequeued message with
`BulkTurn::ItsTurn` so it is never queued again — the first draft spun the event loop that way, caught in
review), a send unanswered 60 s no longer holding its place, the queue forgotten with the peer's last
connection. A lost `ShardAnnounceCatchUp` / `CapabilityCatchUp` is sent again 3 s later, once per peer and
kind a minute (`resend_lost_catch_up`). Prior art: HTTP/2 `SETTINGS_MAX_CONCURRENT_STREAMS` (RFC 9113
§ 5.1.2: a client queues what exceeds the peer's limit), QUIC `MAX_STREAMS` (RFC 9000 § 4.6). Tests
`bulk_window::tests` (seven; `the_drain_sends_each_dequeued_message_once_and_ends`,
`an_expired_window_drains_on_the_next_ask`); A/B `SWARMLLM_BULK_WINDOW=0` turns off the window AND the re-send
(`bulk_window_on`; the re-send ignored it until the .339 pre-release review).
**Field check (2026-12-15, the fleet on v0.3.346):** 0 dropped inbound streams and 0 outbound refusals in the live
node's 157 starts 12-11 → 12-15 (2 + 18 drops, 14 + 8 refusals on 12-09/10); every peer's parts list 1-8 s after a
start. The 12-10 A/B's control arm dropped nothing either, so this is the check passing, not a proof of the cause.

## A computer this node has not heard from is not judged allowed — unless it is connected (2026-11-04, #403)

**What happened.** The use gate answered "allowed" for a peer with no capability on record —
"silence is no reason to think otherwise", since a released node sends its capability as it
connects. Traced end to end after v0.3.271 (FUTURE_WORK #403, the cut-off's security review had
called it plausible): a relayed request's origin is registered by the network manager with
`capability: None` (`ensure_relayed_origin_known`), and a computer this node cuts off loses its
registry entry with its connection (`handle_connection_closed` removes it), so its next request
RELAYED by a computer that had not cut it — an older release, one behind — re-created a blank
entry and passed both `RemoteGenerateRequest`'s "known peer" check and the gate at once. The
same held for a CURRENT computer sharing nothing: relayed, it was "allowed" until its gossiped
capability next landed in that entry (a gossiped capability is installed only into an entry that
exists — dispatch's `NodeCapabilityUpdate` arm — at most `QuietRepeat`'s 40 min away), and again
after each eviction of the entry (`MAX_UNCONNECTED_REGISTERED`, the stale sweep). A chained
forward naming a coordinator with no entry here (`layer_forward::judged_as`) was "allowed" the
same way.

**Prior art.** go-libp2p marks a relayed connection "limited" and opens no stream over one unless
the protocol opted in (`network.WithAllowLimitedConn`; go-libp2p-swarm #236: "many protocols may
not be prepared to deal with transient connections"), and over a libp2p circuit the destination
still judges the source from the source's OWN handshake, carried end to end. This relay carries
no handshake — the capability is what a computer says of itself, and a relayed one has not said
it — so the safe answer is Saltzer and Schroeder's fail-safe default: no permission until it is
heard.

**What was chosen.**
- **One rule, at the gate's one place** (`SharedState::swarm_use_of_peer` /
  `swarm_use_of_entry` → `unheard`): no capability on record is "allowed" only for a pool device
  or a computer CONNECTED here (`connected_node_ids`); otherwise `SwarmUse::NotHeardFrom`, a
  `ServiceUnavailable`-worded refusal, so a coordinator on any release bars this node for the
  request and re-plans without a penalty. Connected keeps the old answer: its capability is on
  its way, and a program that never sends one is the modified build no rule keyed on a peer's own
  word stops (§ above, Limits).
- **What it costs an honest computer.** A coordinator's registry drops a computer with its
  connection too, so an honest one asks this node while not connected to it only across a
  dropped connection or a relay, for a NEW request (a reply under way is never re-judged —
  `sequence_num == 0` only). Such a request is refused until the origin's capability arrives by
  gossip. No new message carries a capability over the relay: the case is rare, the refusal is a
  re-plan, and a wire change would need a feature bit and a review for a path the cut-off already
  makes rarer.
- **A relayed body from a computer cut off RIGHT NOW is refused before dispatch**
  (`NetworkManager::origin_is_cut_off`, both relayed handlers, after the proof — a forger naming a
  cut-off origin is refused as unproven — and before the replay memory and the registry, so the
  body takes neither): the user's "if they dont update they lose communication" includes a relay.
  After its 10 min block the gate refuses it again — `NotHeardFrom`, then `TooFarBehind` once its
  gossiped capability lands.
- **A stranger cannot empty an honest computer's entry to keep it refused** (security review of
  this change, MEDIUM). Relayed origins are held at `MAX_UNCONNECTED_REGISTERED` (64) and a key
  costs nothing, so 64 minted origins pushed out the unconnected entry unseen longest — an honest
  relay-tier coordinator, whose `last_seen` only its 30 s pings refresh — and its gossiped
  capability then had no entry to land in (dispatch's `NodeCapabilityUpdate` arm installs into an
  existing one only): refused again on every burst. Before #403 that eviction cost nothing at the
  gate; now it would. `identify::unconnected_registry_entries` gives up a BLANK entry (no
  capability) before any that holds one, oldest first within each — a minted origin never sends a
  capability, so it only displaces its own kind. Test
  `relay::tests::minted_origins_never_push_out_an_entry_whose_capability_arrived` (red with the
  rank back to `last_seen` alone).
- **A later hop of a chain takes the hop before's word for a coordinator it has not heard from**
  (pre-release review of v0.3.272, a regression this rule made). A chained prompt pass is judged as
  the coordinator it names (`judged_as`), and the scheduler plans a holder that is connected OR
  reachable only through a relay (`peer_reachable_via_relay`): such a hop at the second place or
  later is connected to no coordinator it would recognise, and a gossiped capability installs only
  into an entry that exists, so it had no record of the coordinator and refused every chain through
  it — `NotHeardFrom` for an honest split that v0.3.271 ran. Now `layer_forward::swarm_use_of_forward`
  answers `Allowed` for exactly that verdict when the forward names someone other than its
  authenticated sender and the sender's capability on record advertises
  `features::JUDGES_THE_COORDINATOR` (bit 38, in `ALL`): the hop before judged the coordinator by
  this rule before running or handing on the pass (`admit_own_forward`, `sequence_num == 0`), so
  the chain's word is rooted at the first hop, which the coordinator asked directly. A hop without
  the bit (an older release judged an unheard coordinator allowed) is not taken at its word; a
  coordinator ON RECORD as refused stays refused whoever chained it. What a modified sender gains is
  nothing new: it could already name a coordinator in good standing (the name is cleartext the seal
  does not authenticate — the rule above). No wire change: the bit is the only negotiation. Test
  `a_chained_pass_naming_an_unheard_coordinator_takes_the_judging_hops_word` (red with the helper
  back to `swarm_use_of_peer(judged_as(..))`).
- **First contact over a relay no longer waits for a repeat** (review, LOW — FIXED 2026-11-17, #405).
  A capability gossiped before the origin's first body here found no entry and was dropped, so the
  wait was the origin's next `QuietRepeat` (5, 10, 20, then 40 min) or a change, each request
  meanwhile a re-plan elsewhere. Now the dispatcher holds it (`swarm_use::HeardBeforeKnown`) and,
  at the top of the next message from that computer, installs it into the blank entry
  `ensure_relayed_origin_known` filed — before that message is judged
  (`install_capability_heard_before_known`). No wire change: it installs exactly what the next
  repeat would, the author's own signed gossip after the arm's sender check and `capability_fits`,
  `capability_as_kept` at install, and a held frame is replaced only by one
  `capability_may_replace` takes on gossip, so a recording never displaces a newer one. The same
  holds for a chain hop this node hears only through a relay: its `JUDGES_THE_COORDINATOR` bit is
  on record as soon as its entry is filed, if it gossiped first. Its pre-commit security review
  (2026-11-17) found two defects, both fixed before it landed: (a) the table was bounded by count
  only and aged only at `take`, which a minted key never reaches — 64 frames of gossipsub's 4 MiB
  (`capability_fits` counts list entries, not the names in them) held 256 MiB for good; now 1 MiB
  each, 8 MiB in all, `before_identify`'s bounds, and aged out at every hold; (b) installed for a
  CONNECTED computer it reached back past a restart: a recorded frame of a newer release, replayed
  after an honest peer rolled back, was installed ahead of the peer's own Identify catch-up, which
  `capability_may_replace` then refused as older for the connection's life; now a connected
  computer's held copy is dropped. Kept: on a relay-only computer the table still lets a replay of
  its newer-release frame land first after a rollback — what a replay arriving after its entry
  existed could already do (an older version is never installed over a newer one, #402), only an
  hour further back. Tests `a_capability_gossiped_before_its_computer_was_filed_is_installed_with_it`
  (red with the install switched off, and with the connected check off),
  `a_capability_heard_before_its_computer_is_known_is_held_newest_first`,
  `the_capabilities_held_are_bounded_oldest_out`, `the_capabilities_held_are_bounded_by_bytes_and_age`
  (red with the age-out at hold off).
- **A pool device is read through `is_pool_member`** (review, LOW — kept). It answers "no" while
  the pool state is being written (`try_read`), so a pool device that is not connected here can be
  refused `NotHeardFrom` for the length of that write — a re-plan. `cut_off_for` treats a busy
  pool state as "do not act" because its action costs a connection; here the busy answer stays on
  the refusing side, the fail-safe default this rule is built on. This node itself never contends
  (`pool_membership` answers for it before the lock).

**Limits.** A forward carrying `stream_seq` takes the `StreamWorkSlot` path and never asks the
use gate; a released coordinator never STARTS work with a stream chunk, so only a modified build
reaches it (pre-existing, outside the gate's stated reach — the last rule's Limits). Past
`MAX_CUT_OFF` (1024) a computer is disconnected but not in `cut_off`, so `origin_is_cut_off`
misses its relayed body; the gate still refuses it (`NotHeardFrom`, then `TooFarBehind`), it only
takes a replay slot and a blank entry first. The blank-first eviction raises the cost, not the
bar: gossip is signed by its author (`ValidationMode::Strict`), so a stranger that ALSO gossips a
capability for every key it mints competes on `last_seen` again — at a gossip publish per key that
every node hears. The full answer is #299's: bound unconnected entries per delivering `NetGroup`
(FUTURE_WORK #405).

**What a change must keep.** "Unknown" is never "allowed" for a computer that is not connected
here (pool devices aside); the refusal stays `ServiceUnavailable`-worded; the cut-off check runs
after the proof and before anything is learned; a blank registry entry is given up before one a
capability landed in. Tests:
`swarm_use::tests::a_computer_not_heard_from_may_use_the_swarm_only_while_connected` (red with
`unheard` answering `Allowed`), `relay::tests::a_relayed_body_from_a_computer_cut_off_here_is_refused`
(red without `origin_is_cut_off`).

## Every part this node serves shares ONE upload limit (2026-10-24, FUTURE_WORK #335)

**What it replaced.** `ResourceConfig::shard_upload_mbps` (`Minimal`, the default, 10 Mbps;
`Moderate` 50; `Maximum` unlimited; `max_bandwidth_mbps` overrides) exists so that seeding
cannot fill the owner's connection. The serving arm slept `bytes / limit` after reading each
chunk, in that request's own task, so nothing was shared: three parts fetched at once moved at
3 × 1.25 MB/s (1.65 GB in ~9 min between two rig nodes on one machine, 2026-10-24, found while
timing #331's rig), and a node serving N chunk requests uploaded at N times its limit.

**Reference.** libtorrent and Transmission meter upload with ONE session-wide limiter (and bound
how many peers they serve, unchoke slots). Here `network::manager::upload_pacer::UploadPacer` is
one next-free instant: each answer books `bytes / limit` from `max(now, next_free)` and is sent
when its share ends.

**What a shared limit has to keep.**
- **A queue needs a bound.** 30 queued 8 MiB chunks at 10 Mbps put the last ~200 s out — past
  the downloader's stall sweep (`SHARD_STALL_SECS`, 30 s since the request's last chunk, which
  restarts the part elsewhere) and the 180 s permit sweep. So an answer holds at most
  `ANSWER_HOLDS_AT_MOST` (4 s) of the limit — 5 MB of the 8 MiB asked at 10 Mbps, the whole
  chunk from 17 Mbps — and none is released later than `RELEASED_WITHIN` (20 s, two thirds of
  the stall sweep) after its request. A shorter answer needs no wire change: every downloader
  since chunking walks the part by the bytes it received (`new_offset = offset + chunk_len`).
- **Past the bound the answer is BUSY, and a busy downloader RESUMES.** Not the old refusal: an
  empty `ShardResponse` (what the inbound-queue-full path sent) makes the downloader clear the
  part's progress and start it again from offset 0 elsewhere (`retry_shard_or_fallback`).
  `ShardResponse::busy` (`total_size = u64::MAX`, 4 bytes of retry-after milliseconds) keeps the
  offset — every holder serves the same upload's bytes and the whole part is hashed at the end.
  It is a new answer shape, gated at the SENDER on `features::SHARD_BUSY` (bit 32): an older
  downloader reads a `total_size` past its cap and drops the transfer, so it is answered empty,
  as before (`answer_part_request_busy`). The queue-full path (`MAX_INBOUND_SHARD_FETCHES`)
  answers the same way.
- **The downloader** (`shard_transfer::ask_again_after_busy`) reads the marker BEFORE its
  total-size cap, which the marker would trip; records the holder busy until its wait ends
  (clamped to 1 s … `RELEASED_WITHIN`); and asks a holder that is not busy now, else the first to
  come free (`next_ask`) — through the same scoped choice as any request
  (`select_best_allowed_peer`, so private mode holds). It notes transfer progress, so the 180 s
  permit sweep does not read the wait as a stall; while it waits no request is pending, so the
  30 s sweep has nothing to reap. A wait ends in `NetworkCommand::ResumeShardAfterBusy`, which
  asks again only if the transfer is still the one that waited (its busy record, its offset, no
  request of its own in flight, not cancelled): a transfer restarted meanwhile would otherwise
  have its offset reset to the old one. After `MOST_BUSY_ANSWERS` (16, each wait ≤ 20 s) in a
  row — a landed chunk clears the record — the transfer takes the ordinary retry path.
- **Booked before the read, for the bytes the part HAS** (`upload_pacer::bytes_to_book`: the
  bytes asked, ≤ one chunk, ≤ the part's length past the offset — the read's own bound). The first
  cut booked the bytes ASKED, so a request past a part's end held 4 s of the limit and sent
  nothing: five, from any peer, answered every downloader busy, and one every 4 s kept it so
  (pre-release review of v0.3.252, confirmed in code before it shipped). A busy answer books
  nothing. The limit is read live (`cfg()`) per request. The pending-answer ticket's TTL (60 s)
  stays above the release bound plus the disk read.
- **No network holds more of the queue than a node fetching parts the usual way** (2026-10-27,
  #340). First come, first served, a peer asking for real bytes as fast as it is answered kept the
  timeline full and every other downloader was answered busy (possible before #335 too, by filling
  `MAX_INBOUND_SHARD_FETCHES`). Now every share is booked with the requester's network
  (`PeerRemote::group`, the `NetGroup` this project counts every multipliable share by: a key costs
  nothing to make, #299, #339), and a network whose shares left plus the new one would pass
  `NETWORK_HOLDS_AT_MOST` is answered busy — `Grant::Busy::network_share`, logged — for the wait
  until its own oldest share that leaves room ends (its shares run in order, so that is exact).
  Reference: libtorrent shares its one limit among peers (`bandwidth_manager` hands each queued
  peer its part of a tick's quota) and serves a few at a time (unchoke slots); a time budget per
  network is that idea on one timeline. **The bound is what a node fetching at the default
  concurrency books** — `DEFAULT_MAX_CONCURRENT_DOWNLOADS` (3) × `ANSWER_HOLDS_AT_MOST` (4 s) =
  12 s of `RELEASED_WITHIN`'s 20, leaving two answers' room for everyone else (both asserted at
  compile time) — so such a node is never bounded
  (`a_node_fetching_at_the_default_concurrency_is_never_answered_busy`, red at 10 s). The first
  bound was half the window, 10 s: the rig's B, six parts at once, had three of them answered
  busy every round, each told to come back when its network's next share ended, and all three
  raced for that one share; part 5 lost 16 times in a row in 60 s (06:45:07 → 06:46:06), took the
  ordinary retry path ("every holder stayed busy") and left a holder that was sending B its other
  five parts. The same arm without the bound took the retry path 0 times. So **a downloader's
  count of busy answers restarts whenever the holder it waits on lands another of its parts**
  (`NetworkManager::note_chunk_landed_from`, `BusyHolders::holder_is_serving_us`;
  `a_part_waiting_on_a_holder_that_serves_its_siblings_keeps_waiting`): that holder is serving
  it, not staying busy, and the wait goes to another holder only when one is free
  (`next_ask`). **A lone downloader loses nothing**: its next share is booked while the link is
  still busy with the last (`a_lone_network_keeps_the_link_busy`: twelve 4 s shares back to back
  at 1.25 MB/s). **An answer of no bytes goes at once** (`asked == 0`): it holds no share, and
  waiting behind the others it sat in the inbound queue for up to 20 s, where enough of them
  answered every other downloader busy. A/B `SWARMLLM_UPLOAD_SHARE=0`.
  **Measured** (2026-10-27, `split_rig.sh fetch` with `RIG_NETNS=1 FETCH_MBPS=8 FETCH_SHARD="1 2 3 4
  5 6" FETCH_OTHER=7 FETCH_LIMITED_FOR=90`, the coder-7B's parts, arms share/noshare/noshare/share
  in one binary, `~/swarmllm-rig/share340/run.sh`): B asks six parts at once, C — in a network
  namespace of its own on a veth pair, 10.77.0.2, so another network to A — one part when the
  window opens. **With the bound** C was never answered busy, took in 0.22 MB/s both times (B
  0.76) and had its first chunk 11.8 and 14.0 s after asking; B was answered busy 63 times for its
  network's share, asked again at its offset each time, and took the retry path 0 times. **Without
  it** C was answered busy 10 and 5 times for the whole queue, took in 0.09 and 0.13 MB/s (B 0.89
  and 0.84), and had its first chunk 25.9 and 19.8 s after asking. The link stayed full either way
  (0.97-0.98 MB/s of 1.00). Every part landed and passed its hash check once the limit was lifted
  live (B's event loop logged stalls of up to 0.1-1.1 s in every arm, all 19-40 s after the lift,
  while six parts finished at full speed beside an unrelated build: none in the window). A one-part downloader gets one answer per queued share of the other network's, 4 s in every
  ~16 s here, not half the link: a fair queue would reorder shares already promised to a sleeping
  answer. The first rigs were not valid: C on another loopback address (127.0.0.3) still reached A
  from 127.0.0.1, B's network, over TCP and over QUIC, so C was bounded with B; and the rig counted
  a busy answer (a 4-byte "chunk" of size `u64::MAX`) as C's first chunk.

**Measured** (2026-10-24, `split_rig.sh fetch` with `RIG_NETNS=1 FETCH_MBPS=8 FETCH_SHARD="1 2 3 4 5 6
7"`, the coder-7B's parts, both nodes on this build): seven parts asked at once under A's 8 Mbps
(1.00 MB/s) — B took in **1.00 MB/s** over the 120 s window (120.0 MB in 90 answers; the old arm
sends up to seven times that); A answered busy 66 times and B asked again at its offset 66 times,
no part started again; the limit lifted LIVE (`PUT /api/admin/config`), all seven landed and passed
their hash check, resumed ones included; no event-loop stall. **With B on the 0.3.251 release**
(which does not advertise the bit; 60 s window): 1.00 MB/s again; A turned two requests away and
B was answered EMPTY — never the marker (0 answers refused as too large) — so those two parts took
B's ordinary retry path, to HuggingFace (none in the namespace), and the other five landed. One
holder and no other: the retry skips the holder that refused, so an older downloader does not spin.

**Tests.** `upload_pacer::tests::parts_served_at_once_share_one_limit` (3 × 5 MB at 10 Mbps
released at 4/8/12 s — 1.25 MB/s together; red with per-request booking, as is the busy test),
`a_queue_past_its_bound_answers_busy_and_books_nothing`,
`an_answer_is_cut_only_by_a_low_limit`, `a_request_past_a_parts_end_books_nothing`;
`shard_transfer::tests::a_busy_holder_is_passed_over_and_the_first_free_one_is_waited_for`; the
types crate's `only_a_busy_answer_reads_as_busy_and_it_carries_its_wait`.

## A reply crossing this computer holds the part uploads (2026-12-21, FUTURE_WORK #642)

**The rule.** `upload_pacer::uploads_yield` is the one answer to "may a part or header go out now?", and
`UploadPacer::reserve` takes it as a REQUIRED argument. It reads `InferenceTraffic`, which the codec stamps on
every inference frame (tensor payloads, tokens, hand-offs; parts, relayed bodies, prefix fetches and headers
are left out). For `HELD_AFTER_INFERENCE` (3 s) after the last such frame, a part or header request gets BUSY
with a 5 s wait (`HELD_RETRY`). An answer that was already waiting for its share when the hold began goes busy
at release without its bytes: `DeliverShardResponse::held`, `HeaderAnswer::Busy`. For
`SMALL_ANSWERS_AFTER_INFERENCE` (120 s) after that, an answer carries at most `SMALL_ANSWER_BYTES` (256 KiB,
~0.26 s of queue at 8 Mbit/s). So the first round of a resumed conversation finds at most one small piece ahead
of it. A hold clears the timeline, because a held answer's booked slot would otherwise delay the resume. It is
logged once each way: `DIAG: part uploads held while a reply crosses this computer (#642)` and `… resumed …`,
with `held_ms`, `busy_answers` and `small_answers` — the second at the first request AFTER the hold, however
late, its `held_ms` ending with the hold (v0.3.357 counts to that request: it read 68 minutes on 2026-12-22,
with no question asked here for the last 65). A/B: `SWARMLLM_PARTS_YIELD=0`.

**A hold has a floor.** Each downloader's network still gets one `HELD_TRICKLE_BYTES` (128 KiB) piece every
`HELD_TRICKLE_PER_NETWORK` (20 s), and no two pieces go within `HELD_TRICKLE_SPACING` (2 s) of each other. A
downloader counts a run of `MOST_BUSY_ANSWERS` (16) busy answers with no chunk landing as a failing holder, about
80 s at `HELD_RETRY`. One chunk from the holder ends that run for every part the downloader fetches there (#340).
A compile-time assert ties the two figures together. The first rig run had no floor, and its holder stayed held
for the whole run: the fetch made 26-40 MB against 369 MB unheld. A check with four 400-token replies back to back
held the holder for 3.5 min. Without the floor, two of the downloader's transfers took "every holder stayed busy"
~80 s into the hold. With it they took ~3 pieces a minute and never that path, and the decode rounds did not change:
p90 215 ms both ways, max 344 ms against 425, 165.3 s of link against 165.1. Prior art: LEDBAT never takes its window below two packets (RFC 6817 § 2.4.2), so
a bulk flow is slowed but never starved. Only an answer that WAITED for its share is judged again at its release
(`turned_busy_at_release`, used by both upload paths). A second look at a piece released at once would turn
every floor piece busy.

**Why.** On 2026-12-21 the 27B split TH → AU → TH decoded at 4.4-5.1 tok/s instead of .356's 13.8-18.4. The
Australian card computed each round in ~40 ms and the link took the rest: one turn had 59 rounds, a link median
of 271 ms, and 8 rounds of 1.3-3.8 s. This node was fetching a Qwen3.5-9B part from that same computer at
0.8-0.9 MB/s, and the part filled its home uplink. Once the part had landed, the same turn decoded in 27.8 s
instead of 48.0, with a link median of 183 ms and no round over 1 s. The downloader already handles BUSY (#335):
it keeps its bytes, asks another holder, or waits ≤ 20 s. So holding costs a fetch some time and never a byte.

**Prior art.** libtorrent's uTP (LEDBAT, RFC 6817) backs bulk transfers off at ~75-100 ms of added queue delay.
Windows BITS and Delivery Optimization move bulk transfers only on otherwise idle bandwidth. Steam throttles its
downloads while a game streams. TCP-LP yields at a smaller delay than LEDBAT. Taken: yield fast (the next
request), keep a small grain afterwards (uTP keeps ~1-2 s of 16 KiB blocks queued) and resume shortly after.
Not taken: a delay controller, because the queue sits in the far end's home router and quinn's
`ControllerFactory::build` gets no peer identity; and BITS's trickle floor, which is a residual.

**What a change must keep.** The yield is judged when the request arrives AND again when its share comes due,
since an answer can wait up to `ANSWER_HOLDS_AT_MOST` (4 s), longer than a hold. A held answer counts no
`shard_bytes_out`. A downloader without `features::SHARD_BUSY` gets the empty answer, as with the metered hold
(#277).

**An answer is sized by how the last one fared.** The hold cannot recall what was sent before the first reply
crossed. An answer sized by the configured limit (Moderate, 50 Mbit/s: a whole 8 MiB chunk) is ~9 s of an 8 Mbit/s
uplink, so the first reply after a quiet spell waited 18-21 s on the rig. `UploadPacer::grant` is the one way an
upload path is given its answer (`reserve` is private to it):
- The downloader's next request for the bytes that follow an answer confirms it.
- The time from the answer's release to that request, less the least round trip to the downloader
  (`SharedState::pair_min_rtt_ms`, never a minimum of transits, which an 8 MiB answer would inflate), is how long
  the answer and everything ahead of it waited on the way.
- `next_answer_bytes`: past `ANSWER_DELAY_TARGET` (0.5 s) the next answer shrinks in proportion; under half of it,
  an answer that used its size doubles. The size starts at `ANSWER_FIRST_BYTES` (1 MiB) and stays between
  `ANSWER_LEAST_BYTES` (64 KiB) and a chunk.
- Every downloader's answers share the uplink's queue, so every size falls together. The rate is never measured:
  a rate read through a bounded queue bounds itself, and here every answer costs a round trip.
- `DIAG: answers to this downloader made smaller — they waited on the way (#642)` and `… whole again` are logged
  once each way. A/B `SWARMLLM_ANSWER_DELAY=0`.

Rig (2026-12-21, one binary, ABBA): uploads yielding in every arm, A fetching alone for 60 s before three
200-token replies, same link as above.

| | Fetched in the 60 s alone | First reply | Next two replies |
|---|---|---|---|
| Sized by delay | 66, 66 MB | 56.2, 56.8 s | 30-32 s |
| Sized by the limit | 49, 49 MB | 76.1, 63.6 s | 30-32 s |
| No fetch | — | 52.7 s | — |

The first answers were cut once an arm, from 1 MiB to ~230 KB after a 2.2 s wait. Prior art: libtorrent's
`fill_send_buffer` queues at most `send_buffer_watermark_factor` (50 %) of a peer's last-second rate, between a
10 KiB floor and a 500 KiB ceiling. draft-cheshire-sbm bounds a send buffer by time, not bytes. TCP Small Queues
needs a floor at low rates. LEDBAT (RFC 6817) backs off on queueing delay.

**Tests.** `upload_pacer::tests::a_reply_crossing_this_computer_turns_a_part_request_busy` (red with the
`Yield::Held` arm serving), `a_reply_holds_the_uploads_then_keeps_them_small_then_lets_them_go`,
`after_a_reply_an_answer_carries_a_small_piece`, `a_hold_frees_the_timeline_and_is_said_once_each_way`,
`a_long_hold_still_sends_each_downloader_a_small_piece`, `an_answer_that_waited_on_the_way_makes_the_next_smaller`,
`a_downloader_whose_answers_wait_is_given_smaller_ones` (red with `grant` passing the asked bytes through). Rig:
`split_rig.sh repeat` with `YIELD_MODEL=<model B holds whole>`. A fetches it from B across the shaped link while
the asks run, and the run prints B's hold lines and A's decode-round link figures.

### The limit is for the owner's internet connection, so a computer in the same home is not held to it (2026-12-26, FUTURE_WORK #775)

**What it replaced.** Every part was sent under the one limit, whoever asked: a second computer in the house, a millisecond away on
gigabit Ethernet, got a 500 MB part in seven minutes at the default 10 Mbit/s, and slower than HuggingFace would have sent it over the internet, though parts
go to peers first. Seen on the live node, 2026-12-26: three parts arrived from Italy at 3.9 Mbit/s together while the computer in the same house, which
held two of them, ranked at its 10 Mbit/s below a holder "without a limit".

**What it does now.** `SharedState::part_upload_limit_to(peer)` is the one reader of the limit for an upload (a part, a model's header; guard
`every_upload_of_a_part_asks_whose_connection_the_limit_is_for`): 0 for a computer `is_in_this_home`. An owner's own `max_bandwidth_mbps` counts the same way
as a level's: the setting's text says "over the internet". The hold while a reply crosses this computer (#642) still applies to it, and so does a metered
connection's. The downloader learns it from `NodeCapability::home_parts_unlimited` (additive; the 64 feature bits are all taken) and reads such a
holder, where it is in ITS home too, as one without a limit (`part_upload_share_kbps`): it ties with those and is the nearest.

**Who is in this home.** `is_lan_peer` (only what this node observed: § "LAN membership is decided only from what we observed") AND a least round trip under
5 ms (`HOME_ROUND_TRIP_MS`). The round trip is a VETO: an overlay network's address (ZeroTier, WireGuard, 10.x) looks local and crosses the internet;
Syncthing was reported lifting its limits over one. It is wider than private mode's 2.5 ms, which must prove nearness by itself: Wi-Fi takes 2-4 ms, and a wrong yes here
costs upload, never privacy. The distance to a computer on this network is forgotten when its last connection closes (`forget_the_home_distance`), so a laptop
that comes back from elsewhere is measured anew (review, 2026-12-26: its old minimum stood for about 16 minutes).

**What a change must keep.** The two ends judge separately and may disagree. The downloader then believes in a gigabit and gets 10 Mbit/s, which only a
MEASURED rate corrects (#774): never rank by the capability alone. Prior art: libtorrent puts local peers in a peer class of their own, not rate limited by default
(`session_impl.cpp`); Syncthing's `limitBandwidthInLan` is off, with a test of the interface's own subnet (`lib/connections/service.go`); Windows
Delivery Optimization's upload caps leave local peers out; qBittorrent limits them unless told otherwise. A/B `SWARMLLM_HOME_PARTS_LIMITED=1`.
Tests `only_a_computer_in_this_home_is_sent_parts_past_the_upload_limit`, `a_holder_in_this_home_is_asked_first_where_its_limit_is_not_for_us`.

## A part is asked of the holder with the most upload to spare for it (2026-11-29, FUTURE_WORK #517)

**What it replaced.** `SharedState::select_best_allowed_peer` ranked a part's holders LAN first,
then latency, then trust (2026-07, before any upload limit existed). Since #335 every part a node
serves shares ONE upload limit (`UploadPacer`), 10 Mbit/s at the default Minimal level, so two
parts asked of the nearest holder each came at half of it while a second holder sat idle. A new
computer needs two parts before it may use the swarm (`PARTS_TO_USE_THE_SWARM`), and the pass
asks for both at once — both went to the same holder, every time.

**What it does now.**
- **The holder with the most upload to spare for THIS part is asked first**: its part upload
  limit (`NodeCapability::part_upload_mbps`, advertised from `ResourceConfig::shard_upload_mbps`
  so an owner's own `max_bandwidth_mbps` counts; an older node is read at its level's limit,
  `config::part_upload_mbps_at`, one table with this node's own) divided by one more than the
  transfers it already sends us (`ModelMgmt::p2p_transfers_by_source`, the slot's `source`, set
  where every ask goes out — `handle_send_shard_request` — and by the automatic pass when it
  parks a slot, because it picks the next part's holder before that command is read). A part's
  own transfer is not counted against its holder, so a retry or a busy answer re-chooses fairly.
  Nearness (LAN, latency, trust) ranks holders with the same upload to spare.
- **A holder with no limit keeps every part it is sending**: "no limit" stands for a gigabit
  (`NO_LIMIT_STANDS_FOR_MBPS`), above any level's default, so half of it still beats a whole
  limited holder. The limit is the holder's OWN word — nothing else in the ranking is claimed (nearness is measured
  here) — so a claim above the stand-in is read as no limit: a peer naming `u64::MAX` ties an honest unlimited holder
  and the nearer is asked. A holder that claims and then stalls costs a part the 30 s stall sweep, and its bytes are
  hashed like any other.
  The one real-swarm newcomer run (#518's, 2026-11-29) took both parts from one
  such holder at ~10 MB/s each — spreading must not move one to a 1.25 MB/s holder.
- **A computer still short of the parts to use the swarm takes the origin when no holder can beat
  it** (`download::origin_before_peers`): no permitted holder has `ORIGIN_FIRST_BELOW_MBPS` (50,
  what a Moderate holder gives a part alone) to spare, the origin may serve it
  (`can_fetch_shard_from_origin`), and the part has not failed recently
  (`shard_download_backoff`: a failing origin hands the part back to peers, so an outage cannot
  hold a newcomer). Every other part still goes to peers first — the swarm seeds itself — but one
  a reply waits for (#670, below). The
  pass's two branches share one download slot: the peer branch runs only while `permit` is
  unspent (`has_peer_holders && permit.is_some()`); without that, a part the origin took was
  asked of a peer too and the second `take()` of the slot panicked.

- **A part that repairs a model somebody asked for takes the same rule (#670, 2026-12-22).** Gemma 4
  26B-A4B was refused three times with six of its 30 layers on no computer that could run them. The
  repair began within a minute, and its 508 MB parts then took 13 to 17 minutes EACH: their holders
  advertise no limit, and their uploads step aside for the replies crossing them (#642). The one part
  the peers could not vouch for came from HuggingFace in 7 s. `download::a_reply_waits_for`: asked for,
  and a hole, a carrier's part or this computer's planned part (`RoomFor`); a further copy, and any
  part of a model nobody asked for, stay with the peers — that is also how their speed gets measured.
  A holder on this network counts at what it advertises, measured or not
  (`most_upload_to_spare_kbps`). Prior art: Windows Delivery Optimization sets the wait before the HTTP
  source apart for a foreground and a background download. A/B `SWARMLLM_REPAIR_ORIGIN_FIRST=0`.
- **A holder's limit is what it ALLOWS, not what reaches us (#517 C, 2026-11-30).** Each chunk that
  lands records the holder's rate (`ModelMgmt::note_part_rate_from`: the chunk's bytes over the time
  from its ask to its landing, times the parts that holder is sending us, so its delivery to this
  node as a whole), smoothed as the mean of the last and the new while chunks keep coming within
  `PART_RATE_STANDS_FOR` (10 min), believed from `PART_RATE_SAMPLES_BELIEVED` (2) chunks — the first
  carries the connection's start — and never from a chunk under 1 MiB (a part's last chunk is mostly
  its round trip). A holder's share is its advertised share capped by that measured rate shared the
  same way (`SharedState::part_source_share_kbps`), the one figure the first choice, the newcomer's
  comparison with the origin and a switch mid-part read. At each chunk's end the rest of the part is
  asked of another connected holder whose share is at least `SWITCH_PART_SOURCE_AT` (2×) what the
  current one was measured giving it (`faster_part_source`, through `handle_send_shard_request` with
  `PartAsk::Continues`, so the bytes on disk stay and the slot records its new source). Two holders
  within 2× of each other never trade a part back and forth. A holder not yet measured ranks at what it
  advertises ("no limit" at a gigabit), so it is tried only while the current one gives less than the
  origin usually would (`ORIGIN_FIRST_BELOW_MBPS`, 50 Mbit/s): a part arriving fast never visits every
  unmeasured holder two chunks at a time; a MEASURED holder twice as fast still takes it
  (`a_fast_part_moves_only_to_a_holder_measured_faster`).
  **A move never lets bad bytes go unblamed twice** (review of `e38f097e0`, 2026-11-30): a part with two senders
  blames neither (#191), so a holder advertising "no limit" could take over the rest of slow parts and send garbage
  unblamed, a part each time. So a part that failed its check is never moved mid-transfer (`shard_p2p_failed`): its
  re-fetch comes whole from one holder, which a second failure blames. And the computer that sent the last chunk of a
  failed mixed part is never moved to again for a day (`NO_MOVE_TO_AFTER_A_FAILED_PART`, `bar_part_moves_to`). That is
  not a trust dock, since it may be honest and the earlier sender not; it loses only the move, so it costs this node at
  most one part a day. Leaving a mixed part by answering "busy" (#335) predates the move and is unchanged.
  **A rate is read off 8 MiB, or off 5 seconds, of one computer's answers — whichever comes first (#774, 2026-12-26).** It
  used to need one WHOLE 8 MiB chunk, because a part's last chunk is mostly the round trip that asked for it. Since #642
  (v0.3.357) a holder makes each answer no larger than its link carries in half a second (`next_answer_bytes`), so a whole
  chunk comes only over ~70 Mbit/s and more — and the move is for holders under 50. The two ranges do not meet: the rate was
  read only where it is not needed. This computer's log: 51 moves on 12-21, then one in the three days after, and 9 off one
  fast holder on 12-25; on 12-26 three parts came from one Mac in Italy at 3.9 Mbit/s together (pieces of 64-256 KB), still
  ranked at the gigabit "no limit" stands for, while the computer in the same house, which held two of them, was asked for
  none. Now `PartTransfer::rate_reading` sums a transfer's answers until they are a reading (`is_a_part_rate_reading`);
  another sender starts the sum over, and what is left at a part's end is dropped, so a short last chunk is still no reading
  alone. The time counted is ask to landing, round trips included: that IS what one more part would get. Prior art: aria2
  (`SpeedCalc.cc`) divides the bytes of the last 10 s by their time, whatever the pieces; two readings of 5 s are that window.
  **What a change to either side must keep:** the holder's sizing and the downloader's reading are one mechanism —
  `a_holder_too_slow_for_a_whole_chunk_is_still_measured` runs the one against the other on every link the move is for.
  A/B `SWARMLLM_PART_RATE_SMALL_ANSWERS=0`.
  Known and left: a rate is end to end, so on a computer whose own downlink is under 50 Mbit/s every holder reads
  under it. Each unmeasured holder is then tried once for two chunks (again 10 min after its reading goes stale), and
  the newcomer's origin-first check (`most_upload_to_spare_kbps`) prefers HuggingFace, which that link cannot fetch
  faster either.
  **Measured** (`split_rig.sh spread`, RIG_NETNS, dev build, processor; A advertises and gives 80 Mbit/s;
  C advertises no limit (`SPREAD_C_MBPS=1000`) but its link carries 12 Mbit/s (`SPREAD_C_RATE=12mbit`,
  netem on C's side), so C ranks first; B asks for part 1 of llama-3.2-1b-instruct-q8-0, ~430 MB):
  switch arm — asked of C, two chunks in 12 s measured 11,139 kbit/s, the rest asked of A at offset
  16 MiB, landed **62.5 s** after the ask; control (`SWARMLLM_PART_RATE_SWITCH=0`) — every byte from C,
  landed **348.4 s** after it (`~/swarmllm-gate/deep/s517c/`, 2026-11-30 17:51-18:00Z). A/B `SWARMLLM_PART_RATE_SWITCH=0`.
  Tests `a_holder_is_ranked_by_what_it_was_measured_delivering`,
  `a_part_moves_mid_transfer_only_to_a_holder_twice_as_fast`,
  `a_holders_part_rate_is_smoothed_and_goes_stale`.

**Prior art.** aria2's mirror choice (`FeedbackURISelector`) first tries a server whose host
this download is not already using, then the fastest. Its default `--uri-selector=feedback` picks
the server with the best speed it measured (its server-stat profile, forgotten 24 h after it last
spoke to the server); `--lowest-speed-limit` drops a connection at or below a rate — here the part is
not dropped, its next chunk is asked elsewhere. Windows Delivery Optimization downloads
from the HTTP source beside peers and trims HTTP only once peers reach a target speed;
BitTorrent web seeds (BEP 19) are an HTTP source asked beside slow peers. Here both choices are
made up front from the holders' advertised limits, so no part is fetched twice.

**Measured** (`examples/split_rig.sh spread`, RIG_NETNS, dev build, processor, A and C hold every
part of llama-3.2-1b-instruct-q8-0 at 80 Mbit/s each, B asks for parts 1 and 2 a second apart):
C on a network of its own 40 ms farther than A, so "nearest" is A on every ask. Spread arm: A and C,
both parts held by **58.1 / 56.9 s**; control (`SWARMLLM_SPREAD_PART_SOURCES=0`): both from A,
**87.3 / 87.8 s** (ABAB 04:47-04:53Z; the DIAG once in each spread arm, never in a control). The
first round put every node on one loopback: "nearest" was then sub-millisecond jitter and both
controls spread by chance (51-53 s each) — a control has to fix who is nearest. A first try had B
connected only to A: C, known through A's gossip, was no holder B could ask, and both parts went
to A (89 s) — the rig now connects B to both before it asks.

**Measured** (`examples/split_rig.sh newcomer`, host network — it reaches HuggingFace — the live node stopped; B is a
fresh computer with auto-manage on a 30 s pass and the HuggingFace watcher on, as installed; A holds both parts of
qwen2.5-0.5b-instruct-q8-0, 670 MB, under the Minimal 10 Mbit/s): the watcher made the model trusted at 24.8 s, the
pass chose the origin for both parts at 39.2 s (the DIAG twice, `most_upload_kbps=Some(10000)`), and both landed from
HuggingFace at **54.2 s** — 15 s of transfer, no peer ask, no panic. Control (`SWARMLLM_NEWCOMER_ORIGIN_FIRST=0`): both
from A over P2P at **610.4 s** (asked at 55.4 s, landed 585.5 / 610.4 s) — eleven times as long. The first try used llama-3.2-1b and B's pass skipped it for trust: a fresh computer
adopts only a model its watcher has made trusted (`MIN_DOWNLOADS_FOR_TRUST`, 100K; that upload has 7.6K), so the rig
runs the watcher and a model it trusts.

**A newcomer weighs only MEASURED holders, takes the origin's parts first, and settles uploads sooner (2026-12-21).**
A fresh install against the REAL swarm (`~/swarmllm-gate/n1221/firsthour/probe.sh`, processor, default config, the live
node stopped, the reference model asked every 30 s) replied first at **238 s** and, with `auto_manage` at debug, at
**254 s**. Three things stood in line, none of them the transfer (a 512 MB part from HuggingFace in 7 s):
(1) the first pass, at ~16 s, fetched nothing — every model's upload still unsettled (`canonical_allows_acquisition`);
the canonical pass ran at 30 s, before the watcher had heard any origin, and next at 150 s; (2) the pass at ~85 s took a
35B's parts as this computer's own (tier `Placed`, one or two holders) ahead of the reference model's, which the origin
could already serve; (3) those parts went to holders ADVERTISING room — one chosen at a 10 kbit/s share, the rest by
an advertised limit — whose uploads step aside for the replies crossing them (#642): unfinished after 160 s, each
moved once to the other holder (#517 C) and no faster. Now: `most_upload_to_spare_kbps` counts only a holder whose
delivery here is measured (`part_rate_kbps_from`), so a newcomer that measured nobody takes the origin
(`SWARMLLM_NEWCOMER_TRUSTS_ADVERTISED=1` restores the advertised reading); the selection takes first, while short of
the swarm, the parts the origin serves now (`download::awaited_part_from_the_origin`, the same answer
`trigger_download` acts on; `SWARMLLM_FIRST_PARTS_FAST=0`) — BitTorrent's "random first piece" (Cohen 2003, § 2.4.3;
libtorrent's `initial_picker_threshold`), the smallest of them first — a first part is wanted for how soon it
lands, and parts run from a few hundred MB to over a GB (`SWARMLLM_FIRST_PARTS_SMALLEST=0`; one binary 18:47-18:56Z,
two starts each: landed 27 / 23 s from 2.3 / 1.6 GB, against 34 / 27 s from 2.7 / 2.2 GB, a small sample); and the canonical pass runs 15 s after the start and every 20 s while the
computer is short, two uploads a pass, the reference models first (`canonical::pass_gap`, `models_to_settle`;
`SWARMLLM_SHORT_CANONICAL_PASS=0`) — and before them the uploads whose parts the download pass may TAKE (trusted
or the owner's choice): two settles spent on reference models it may not fetch ("trust=discovered") left 3 of 8 starts
asking their first parts 30-43 s in, against 19-21 s in 3 of 3 with the order. While short, the task also looks
every 2 s for an upload it may fetch parts of, unsettled and not unsettled at its last pass, and settles it at once
(`canonical::looks_for_news`, `SWARMLLM_SETTLE_ON_NEWS=0`) — Kubernetes' informer pattern: an event reconciles at
once, the periodic resync is the backstop, and a key already queued is not queued again, so a model the origin will
not settle never repeats the 16 MB probe each look. One binary, alternating, 19:11-19:18Z: first settle 5.4 / 5.3 s,
parts asked 9.9 / 9.2 s, first reply 41 / 40 s, against 17.3 / 16.7 s, 19.2 / 18.8 s and 49 / 42 s off, each upload it settles waking the download pass; and that pass, notified while the
computer has neither held nor in flight the parts it needs, waits a 10 s cooldown instead of 60
(`AutoShardManager::notify_cooldown`, `paced_as_a_newcomer`, `SWARMLLM_NEWCOMER_PASS_NOW=0`). **Both short paces end
15 minutes after the start** (`NEWCOMER_PACE_FOR`, `canonical::SHORT_PACE_FOR`): the first version let a notified pass
skip the cooldown outright, and the pre-release review found a computer that stays short for a reason no pass changes
(a metered connection, a disk under its reserve, every part in backoff) would then run a pass ~2 s after every notify,
up to ~30 a minute in a busy swarm. Re-measured with the bound (`0cf42150b`, the same probe, 17:05-17:09Z): first reply
**50 s** and **42 s**. **And the question asked meanwhile is held, not refused** (#517 (E)): a request refused because
this computer shares too few parts, while those parts are on their way (auto-manage on, no metered hold, a part being
written, or the node under 90 s old so the first pass has not asked yet), waits up to 60 s, polling each second — 120 s while a part is still being WRITTEN at the minute's end (a streamed
probe: the pass asked its parts ~57 s in, and the minute refused a request whose parts were on the wire) — and is
planned 2 s after they land — a landed part is announced at once (`announce_shard_acquired`, `finish_p2p_shard`), and
the 2 s let that announcement reach the computers that judge this one by it (`router::distributed_exec::
hold_for_own_parts`, before `assemble_awaiting_dht`'s holder wait; A/B `SWARMLLM_WAIT_FOR_OWN_PARTS=0`). Anything else
— auto-manage off, a metered hold, nothing coming, or no room for the pass to fetch a part into (the budget it plans by
leaves under 100 MB: a disk under its reserve, #1143, or its own limit; `room_to_fetch_a_part`) — is refused at once as
before, so the wait is never for nothing longer than one minute. Nor where private mode or "Local network only" would
refuse the plan once the parts landed — no computer they allow holds the model (`pool::scope::home_refusal_no_wait_lifts`,
answered before the newcomer's refusal in the scheduler; pre-release review 2026-12-21: the hold waited up to two
minutes, then the switch refused; test `a_refusal_no_wait_lifts_is_said_before_a_newcomers`). Cluster Autoscaler's rule:
wait for capacity only where capacity would make the pod fit. The node's age for the holder wait after it counts the
minute held (the review found a hold, then a stale 29 s start window: ~90 s to a refusal). While held, the chat says
so (`LivePhase::FetchingOwnParts`, "Fetching this computer's first model parts — about a minute…"), never "working
out where to run this". Verified streamed (18:12-18:13Z, `probe_stream3.sh`): the first question 1 s after a fresh
start showed "fetching_own_parts" three times, then "loading_model", then the reply at 70.6 s (held 48 s). Measured 17:33-17:37Z, one binary, the first question 1 s after the start: held 47 s, answered
(200 at 64.8 s); off, refused (503 at once), first reply 61 s. Prior art: gRPC's `wait_for_ready`.
**Measured** (`~/swarmllm-gate/n1221/firsthour/` A/B on one dev binary, the real swarm, a fresh install each run, the
reference model asked every 10 s; off = all four switches): first reply **97 s** and **72 s** on, **304 s** off
(16:21-16:32Z). On: the reference model's upload settled at ~17 s, the pass at ~44 s took one of its parts and one other
part from HuggingFace (the DIAG "taken first", 34 candidates), both landed by ~66-73 s. Off: the reference model's two parts asked
of one peer at ~91 s had not landed when the run ended at 304 s; the swarm became usable once two 70B parts came from
HuggingFace (landed ~223 s and ~280 s). In every arm
the pass ~5 s after the upload settled still skipped the model as untrusted (`debug!`, gotcha #1202): a model never held
is adopted only once the watcher's "what people run" read keeps it trusted (`keep_trusted`, ~41 s). So while short,
the watcher's first poll comes 3 s after the start, not 30 (`watcher::startup_delay`,
`SWARMLLM_NEWCOMER_WATCHER_SOON=0`), and a notified pass settles 2 s, as for the owner's own part
(`AutoShardManager::notify_settle`). Prior art: Chrome's component updater delays its background check but fetches at
once what the user waits on (`OnDemandUpdate`). Not taken: trusting the reference list itself — "nothing here is ever
fetched automatically" (`model::reference`). **Measured** (16:44-16:50Z, the same probe, one binary at `b5e7d1238`):
first reply **55 s** and **54 s**, against **62 s** with `SWARMLLM_NEWCOMER_WATCHER_SOON=0` (the 2 s settle on in all
three): parts taken at ~22 s and landed by ~37-42 s with it, taken at ~31 s (after the watcher's 30 s poll) without.
The probe asks every 10 s, so the watcher's own share is within its resolution; together with the settle the newcomer
went from 72-97 s to 54-55 s. Tests `a_newcomers_watcher_polls_soon_after_the_start`,
`a_computer_short_of_the_swarm_is_not_held_to_the_cooldown`, `a_new_install_takes_first_the_parts_that_come_from_the_origin`,
`a_newcomer_settles_the_reference_model_first_and_sooner`, `the_most_upload_to_spare_counts_what_each_holder_sends_us`.

**What a change must keep.** The holder share leaves out the part's own transfer; "no limit" ranks above every level's
default; the origin rule reads only parts HELD (`parts_toward_using_the_swarm`, not the claims) and never a part in
backoff; the peer branch runs only while the slot is unspent. Tests:
`shard_peer_scope_tests::a_second_part_is_asked_of_a_holder_not_already_sending_us_one`,
`an_unlimited_holder_keeps_a_second_part_over_a_limited_one`, `a_holders_advertised_limit_outranks_its_level`,
`the_most_upload_to_spare_counts_what_each_holder_sends_us`,
`a_limit_claimed_past_no_limit_buys_nothing_over_an_unlimited_holder` (the first three red with
`SWARMLLM_SPREAD_PART_SOURCES=0`; the fourth reads the origin rule's input, which that switch does not govern);
`origin_first_tests::a_newcomers_part_comes_from_the_origin_only_when_no_holder_is_faster`.

## A relayed body's origin is signed (2026-10-17, FUTURE_WORK #298)

**What was wrong.** The application relay (NETWORKING_PLAN Phase 1: a NAT'd node's
remote-generate traffic in `RelayedEnvelope`, a split's tensors in `RelayedTensor`) sealed each
body with `session::ephemeral_seal`, a fresh X25519 key to the target's static key. That is an
anonymous sealed box. libsodium says of its own `crypto_box_seal` that the recipient "can verify
the integrity of the message" but "cannot verify the identity of the sender". `origin` was in
the AAD, which stops a relay re-addressing a body someone else sealed, and nothing more: anyone
who knows the target's NodeId can seal a new body naming any origin. The target
(`handle_relayed_envelope`, `handle_relayed_tensor`) took a body from any connected peer, and
then did three things:

- it learned a relay route, a `peer_registry` entry and "proven features" for the named origin;
- it handed the inner message to dispatch as `Some(origin)`, so every arm trusting
  `authenticated_sender` could be spoofed;
- it never checked that the inner message was one of the four a node relays.

The module doc also claimed a replay fails Poly1305; a verbatim replay opens. Found by the
`security-reviewer` pass on #91 (2). Confirmed by reading, and by
`a_forged_origin_is_never_proven`, whose unsigned half shows a body sealed by a stranger opening
cleanly.

**The fix.**

- **The origin signs, inside the seal.** The signed digest is BLAKE3 `derive_key` (its own
  context string) over the kind (message / forward / result), origin, `relay_to`, request id,
  `sent_at_ms` and the inner bytes. The body is `"SRS1" ‖ sent_at_ms ‖ signature ‖ inner`. It
  must be inside: a relay decodes and re-encodes the envelope, so an older relay would drop an
  outer field.
- **Why each field is signed.** Covering the recipient is Davis's repair for sign-then-encrypt
  ("Defective Sign & Encrypt", USENIX 2001): without it the target could re-seal the signed body
  to a third node as if written for it (`a_signed_body_cannot_be_forwarded_to_another_node`).
  Covering the kind binds `RelayedTensor::is_result`, which travels in clear outside the AAD.
- **Gated at the sender, and only signed.** `features::RELAY_SIGNED` (bit 24) is checked per
  TARGET by `target_speaks`, which reads a proof or the capability; a message relays only to a
  target that has it (`RELAY_SIGNED`), a tensor only to one with `TENSOR_RELAY | RELAY_SIGNED`.
  Refused there, the send takes the direct path at once. A first version sent an older target
  the unsigned body it could parse; the security review showed the target's REPLY then came back
  unsigned and was dropped here, after the target had done the work.
- **What the target refuses** (`relay_seal::Opened`): an unsigned body, a signature that does
  not verify, an envelope whose inner is not `is_relay_eligible`, and a replay. Only then does
  `take_proven_relayed_origin` learn the route, registry entry and proven features
  (`RELAY | RELAY_SIGNED`, or `TENSOR_RELAY | RELAY_SIGNED`).
- **Replay** (`RelayReplayGuard`, a plain field on the network loop, the only opener). A body
  dated more than 60 s ahead or more than 5 min old is refused. The window is one-sided per
  gotcha #44, and wider than gossip's 30 s because a refusal here fails an inference. A body
  already taken within the window is refused. An entry is swept (every 10 s) only once the
  window would refuse it anyway, so the memory IS the window. When full — 262,144 entries, or
  16,384 from one origin, or 32,768 handed over from one NETWORK (#299, below) — a new body is
  refused, never an old one forgotten: forgetting early would take a replay. Entries are keyed
  by the signed digest; the shares count by the first 8 bytes of a BLAKE3 hash of the origin and
  of the network's `NetGroup::key_bytes`.
- **Refusals are said, once a window per delivering peer** (`refuse_relayed`, through
  `observe_repeated_peer_failure`). The line names `relayed_by` — the one fact a forger cannot
  choose — beside the `claimed_origin`, and the reason (`Refused`'s `Display` gives the seconds
  ahead or past the window). A forger can send refusals as fast as it likes.

**What a change must keep.** Nothing is learned from a body before it is proven. Nothing is
relayed to a target that cannot sign its reply. A new relayed kind gets its own `RelayedKind`.
The signature stays inside the seal. The replay memory refuses when full.

**Mixed versions.** A node before this build is not relayed to, and the unsigned bodies it
relays here as its own are dropped, so relaying between it and this one pauses until its
auto-update (minutes); that traffic goes direct meanwhile. An older node still RELAYS between
two new ones: the signature is inside the seal, so it forwards the body intact.

**The shares count networks, not keys (2026-10-17, FUTURE_WORK #299).** The first version
shared the memory out per delivering peer id, and #298's own review found the hole: a key pair
costs nothing, so eight of them on one machine reached the total, and every relayed body to this
node was refused while they kept sending and up to 6 min after (a body dated 60 s ahead is held
its whole window). The share is now per network the delivering peer reaches this node from,
`network::helpers::NetGroup`:

- **Bitcoin Core's rule** (`NetGroupManager::GetGroup`, the anti-eclipse bucketing of its
  address manager): a public IPv4 address counts as its /16, a public IPv6 one as its /32, an
  IPv4-mapped IPv6 address as the IPv4 it maps.
- **A private, loopback, link-local or CGN address counts as its host.** Bitcoin pools every
  unroutable address into ONE group; here a LAN relay would then share with every machine on
  the LAN. A peer can show such a source only from inside that network — whose members CAN add
  hosts (a tailnet, a LAN), an accepted risk: the network is the owner's.
- **A host name counts only if this node's configuration names it** (`ConfiguredNames`, the
  bootstrap list's `/dns*` names). libp2p records a dial by the address it was handed,
  unresolved (`libp2p-swarm` 0.47 `pool.rs`, the dial list's address), and the default anchor is
  `/dns4/swarmllm.duckdns.org/…`. Resolving the name ourselves would not do: a name's owner
  chooses what it resolves to, not where we connected. Any other name is the peer's choice.
- **No IP and no name of ours is one group for all of them** — an unconfigured DNS name, a
  circuit through a relay named only by its id, a peer whose connection is not on record.
- **A circuit is `Circuit` of its relay's network, apart from the relay's own share** — and that
  network is the one this node's own DIRECT connection to the relay was counted in
  (`manager::relay_network`, `PeerRemote::direct` — kept while any connection to the relay
  lasts, so a later circuit to the relay does not replace it; a relay never serves a circuit
  over a relayed connection, libp2p-relay 0.21 `behaviour.rs`, so a circuit through it rides a
  direct one), never an IP or name written in the
  circuit's address. libp2p-relay 0.21 opens a circuit over a connection it already has to the
  relay and never dials the address it was handed (`priv_client.rs`, the `DialReq` and reserve
  paths), so that part says whatever its advertiser wrote; the relay's PEER ID is authenticated,
  the circuit running over the connection to it. An inbound circuit's remote is a bare
  `/p2p/<source>` (libp2p-relay's listener, `priv_client/transport.rs`; gotcha #179), so the
  relay is read from the connection's local address — one group per relay, never one per source
  behind it.

**What the security review of the first version found** (it had neither the configured names
nor the separate circuit group): a NAT'd node — the default — reserves its circuit at the anchor
by that `/dns4/` address and the relay picker ranks the target's reservation relay first, so the
anchor's own deliveries, every circuit through the anchor and every peer dialed by a name it chose
fell into ONE share. One peer with one circuit through the anchor sending 32,768 signed bodies
from two minted origins (seconds; nothing rate-limits bodies addressed to this node) refused
every honest relayed body the anchor carried for 5 min, repeatably — worse than keying by peer
id. Since the fix, a peer reaching this node through a relay's circuit fills only that relay's
circuit share (`nothing_reaching_this_node_through_the_anchor_fills_the_anchors_share`). The
SECOND pass found the next hole: that version read a circuit's network from the circuit's own
address. One attacker running a relay X, connected here, answers this node's PEX request with
`/ip4/1.0.0.1/…/p2p/X/p2p-circuit/p2p/R1`, `/ip4/2.0.0.1/…/R2`, … (fake public prefixes pass
`is_non_public_addr`; `handle_pex_response` dials them); the relay client sees X connected and
opens each circuit over that connection, and each R_i was a network of its own — nine key pairs
filled the memory (`a_circuit_address_names_no_network_of_its_own`). The THIRD pass found that
version read the relay's network from its LATEST connection: an attacker relay that also opened a
circuit to this node through the anchor turned every circuit through it into one group shared by
all such relays — one extra group, and honest relays in the same position shared it
(`a_relay_that_also_came_by_circuit_keeps_its_network`). Every entry is now filed by one function,
`manager::record_peer_remote`, which the tests call too.

**What it does not close** (FUTURE_WORK #300): the per-network share keeps a flood off OTHER
deliverers, never off the honest relay carrying it — a peer sending 32,768 bodies here through
the anchor, at the anchor's per-origin forward limit, fills the anchor's share in ~82 s. That is
#298's design limit, older than this entry; the fix belongs at the relay.

It is computed from the whole `ConnectedPoint` at `ConnectionEstablished` and kept with the
address (`PeerRemote` in `peer_remote_addrs`, the latest connection's, dropped at the last
disconnect; at its 1,024-entry cap it drops only peers no longer connected, since an explicit
`max_peers` may exceed it), and both relayed kinds are admitted through one call,
`admit_relayed`. Filling the memory now takes delivering peers in eight networks — addresses in
eight /16s, a few cloud regions: a cost, not a wall. Two smaller residuals: an attacker who can
make this node dial circuits through honest relays (PEX hands out addresses) gains one group per
such relay's network, bounded by the honest relays in distinct /16s and no longer touching those
relays' own deliveries; and every unconfigured DNS-dialed peer shares one group, the price of not
trusting a name. "Let the total grow only with the relays actually connected" (the entry's other
option) was not taken, because eight minted peers ARE connected.

**Relayed origins never crowd out a connected peer (same entry).** `ensure_relayed_origin_known`
wrote `peer_registry` and `peer_id_map` for each newly proven origin with no cap (older than
#298, where an origin needed no signature at all). Worse, a relay-only entry has no measured
latency, and the identify path's cap (`MAX_PEER_REGISTRY` 200) evicted the highest-latency peer
— reading an unmeasured one as 0 — and disconnected it, so a flood of minted origins cost real
connections. One rule now serves both writers (`identify::evict_one_registered_peer`): an entry
for a node this node is not connected to (`connected_node_ids`) goes first, the one unseen
longest, then the connected peer with the highest latency; never a LAN peer, a node in a running
pipeline, or the peer just identified. A proven origin may hold one of at most
`MAX_UNCONNECTED_REGISTERED` (64) such entries beside the identified peers, the oldest making
room, and never displaces a connected one. Every proven body marks its origin seen (the review
found the first version never did, so an origin still sending was always the oldest, and minted
origins pushed it out between its body's registration and the dispatcher's "known peer" check —
an inference dropped as from an unknown peer); now minted origins, each used once, make room
among themselves. `peer_id_map` has one capped writer for both paths,
`remember_peer_id` (`MAX_PEER_TO_NODE` 10,000; at the cap a mapping for a node no longer
registered makes room, as the health monitor's `cleanup_stale_peer_id_map` would).

**Tests**, each shown red with its mechanism toggled off (10 toggles, one script, sources
restored from a saved copy, re-run after the review's changes):

| Mechanism toggled off | Red tests |
|---|---|
| unsigned accepted | `a_forged_origin_is_never_proven`, `a_relayed_{envelope,tensor}_is_dispatched_only_when_its_origin_is_proven` |
| eligibility check | the envelope test |
| replay guard | both call-site tests |
| learning before the proof | the envelope test |
| kind not signed | `tensor_seal_open_roundtrip`, the tensor test |
| recipient not signed | `a_signed_body_cannot_be_forwarded_to_another_node` |
| sweep forgets in-window bodies | `a_body_is_taken_once_and_only_inside_its_window` |
| per-origin cap | `one_origin_cannot_fill_the_replay_memory` |
| per-network cap | `one_network_cannot_fill_the_replay_memory` |
| send gate | `a_peer_that_cannot_sign_back_is_never_relayed_to` |

#299 added 12 toggles, same method, all re-run after each review pass's changes (the twelfth
added with the third pass):

| Mechanism toggled off | Red tests |
|---|---|
| share keyed per peer id again | `relays_in_one_network_share_one_share_of_the_replay_memory` |
| a public IPv4 counted as its host | `a_group_is_a_network_not_a_name`, the share test |
| an inbound circuit read from its remote | `a_circuit_is_counted_by_its_relays_own_connection`, the anchor test |
| a circuit counted as its relay's own share | the circuit test, `nothing_reaching_this_node_through_the_anchor_fills_the_anchors_share`, `a_circuit_address_names_no_network_of_its_own` |
| a circuit's network read from its own address | the circuit test, `a_circuit_address_names_no_network_of_its_own` |
| configured names ignored | `only_a_name_this_node_configured_is_a_network_of_its_own`, the anchor test |
| the relay path's registry cap | `proven_relayed_origins_never_displace_a_connected_peer` |
| the identify cap preferring unconnected entries | the same |
| a proven body not marking its origin seen | `an_origin_still_sending_keeps_its_registry_entry` |
| the relay path's `peer_id_map` cap | `a_proven_relayed_origin_is_mapped_within_the_cap` |
| a full map refusing the newest | the same |
| a relay's network read from its latest connection, a circuit | `a_relay_that_also_came_by_circuit_keeps_its_network` |

Not covered by a test: `peer_remote_addrs` keeping connected peers at its cap (it needs a live
swarm past 1,024 connections).

The two call-site tests drive a real `NetworkManager` (`Target` in `network::manager::relay`'s
tests) and watch its dispatch feed; the third gives it a learned route to a target proven to
relay but not to sign, and checks the send is refused and the route kept. `test_relay_mixed_version` takes a signed body through two
re-encoding hops.

From the rules file (moved 2026-11-29):

An ephemeral seal is anonymous (`crypto::relay_seal`): `origin` in the AAD is a claim anyone can make. A relayed message or tensor is dispatched as `Some(origin)` only when `relay_seal::Opened::Proven` (the origin's signature inside the seal), `RelayReplayGuard::admit` takes it (refuse when full, never forget early), and the inner is `is_relay_eligible`; nothing is learned from a body before that (`take_proven_relayed_origin`). A node relays ONLY to a target that `target_speaks(RELAY_SIGNED)`; refusals go through `refuse_relayed`; a new relayed kind gets its own `RelayedKind`, signed (#298).

**A share is counted by NETWORK, never by key or a name the peer chose (#299):** `network::helpers::NetGroup` (public IPv4 /16, IPv6 /32, a private host, a host name only if `ConfiguredNames` has it, else `Unaddressed`; a circuit is `Circuit` of OUR latest DIRECT connection to its relay — `manager::relay_network`, `PeerRemote::direct`, `record_peer_remote` — never the relay's own share), applied in `admit_relayed`, the one admission. A proven origin's registry entry goes through `identify::evict_one_registered_peer` / `unconnected_registry_entries` (#403; `MAX_UNCONNECTED_REGISTERED`) and its mapping through `remember_peer_id` — never a bare insert.

## Region summaries were a third of the gossip and read by nothing (2026-10-15, FUTURE_WORK #91)

**#91 (1), the re-measure.** Release node, v0.3.239 fleet, 3.3 → 4.3 h up, idle, one hour
between two `/api/admin/stats` readings: 8.8 KB/s out, 6.5 KB/s of it gossip (5.8 on
2026-10-11). `ModelManifest` first copies arrived at 0.0031 a second, under the ≤ ~0.004 the
2 h quiet window predicted (from 0.0123), so that window held. Gossip as a whole did not
shrink, and the per-topic counters said why:

| topic | sent B/s | published by us /s | copies of each message received |
|---|---|---|---|
| `swarm/models` | 3,459 | 0.022 | 6.1 |
| `swarm/regions` | 2,231 | **0.109** | 6.5 |
| `swarm/health` | 611 | 0.035 | 6.3 |
| `swarm/pools` | 107 | 0.002 | 5.9 |
| `swarm/credits` | 94 | 0.004 | 6.4 |

`RegionShardSummary` was the largest message count on the swarm: 0.68 first copies a second
received. This node published 0.109 a second, about every 9 s, and 95% of those were the
anti-entropy round. Every `FULL_REANNOUNCE_EVERY_TICKS` (5 min) it re-sent one summary per
KNOWN model (31 here, so 372 an hour), and each message reached each node ~6.5 times.

**Nothing read them.** The map they filled (`region_shard_summaries`) had three readers:

- Auto-manage scoring asked only about this node's OWN region, which the monitor rewrote
  locally every tick. It counted every holder in the region, private mode's allowed set
  ignored. The fallback beside it, `count_regional_holders` over the holders the pass had
  already filtered to the allowed set, gives the same count in the open swarm and the right
  one in private mode.
- The websocket's `region_coverage_gaps` was read by no frontend code.
- The dashboard's map builds its coverage from peers' capabilities (`api::admin`).

So the summaries are no longer built or sent. Scoring counts its region from holder records,
and the map, the change-gate digest and the TTL sweep are gone. Older nodes still send them,
so the variant still decodes and dispatch drops it (additive evolution). Guard:
`no_node_builds_a_region_summary_to_gossip`, with a planted self-test, red on a stray file
that builds one. Expected effect once the fleet updates: `swarm/regions` drops to demand
gossip alone, about a third of the gossip sent.

**What is left is the copy factor.** Every topic delivers ~6.3 copies of each message.
`network::behaviour::build_behaviour` sizes the mesh once at startup from `known_peers`, which
is the peer CACHE: 203 on the release node (`Auto-scaled GossipSub mesh parameters
known_peers=203`). The cache holds ADDRESSES, not peers, capped at 200 (`MAX_CACHED_PEERS`;
"Loaded cached peers from last session count=200"), plus 3 bootstrap. So every node that has run a
while reads ~203, and a swarm of ~8 connected nodes runs the 100+ tier (`mesh_n` 6,
`mesh_n_high` 12), which is a full mesh. A fresh node's cache is empty, so it runs the smallest
tier (`mesh_n` 2) for its first session. Flood publishing (the crate's
default) also sends each origin's message to every peer. IDONTWANT (gossipsub v1.2, messages
over 1,000 bytes) only suppresses a copy not yet sent. Sizing the mesh from the peers
actually reachable is the next lever (FUTURE_WORK #91 (1b)). It is a risky one, because a
thinner mesh partitions sooner, so it needs a rig first.

**The count was the defect, and it is fixed (2026-10-15).** `known_peers` was documented as
"the count of peers from the peer cache" and was the length of a list of ADDRESSES: each peer is
cached at every address it advertised (TCP and QUIC, LAN and public, IPv6, relay circuits). It
now counts the peers those addresses name, grouped as the startup dial groups them
(`discovery::peers_named` over `plan_bootstrap_dials`, the last `/p2p/` component). On a copy of
the release node's database, in a probe with no network: `Loaded cached peers from last session
count=200 known_peers=26`, `mesh_n=3 mesh_n_low=2 mesh_n_high=6`. That is the 10-29 tier, written
for a swarm that size. Copies of each message should fall from ~6.3 to ~3 once the fleet updates.
Duplicates grow with mesh degree while latency gains flatten (Vyzovitis et al. 2020, the
GossipSub evaluation: ~100k duplicates at D=4, ~227k at D=8). Flood publishing already hands
each message to every directly connected peer, so in a swarm this small the mesh mostly carries
copies. Test `a_node_that_cached_many_addresses_of_few_peers_runs_the_small_tier`, red with the
address count.

**Measured on the fleet, 2026-10-16** (release node, 6 peers all on v0.3.240, idle, 2.1 → 3.1 h
up, two `/api/admin/stats` readings 59 min apart): **2.7-3.2 copies** of each message on every
topic, 6.7 KB/s out (8.8 on .239), 3.3 KB/s of it gossip (6.5). `swarm/regions` now carries
demand gossip alone (`ModelDemandGossip`, 3.0 a minute). What is left is the manifests:
`swarm/models` is 84% of the gossip sent (`ModelManifest` 0.83 a minute received, ~35 KB each,
forwarded on) — the case for announce-then-pull (FUTURE_WORK #91 (2)).

## Announce, then pull: manifests (2026-10-17, FUTURE_WORK #91 (2))

**What it replaced.** After (1) and (1b), `swarm/models` was 84% of an idle node's gossip, and
the catch-up was a larger cost nobody had counted. A probe node joining the .240 fleet on
2026-10-16 was sent **84 manifests, ~2.9 MB, by 6 peers in ~20 s**: every holder's full set,
point to point, describing **26 models with exactly one version each**. All six agreed, so
none of it was news. Peers reconnect about 7 times an hour on an 8-peer node (2026-09-21), and
every reconnect repeated it.

**The design** is Bitcoin's `inv`/`getdata` and Plumtree's lazy push (Leitão et al. 2007),
which is what gossipsub's IHAVE/IWANT is too. Gossipsub cannot do it for us: an IHAVE names
message ids, and each holder's manifest is its own message (its own publish, its own nonce), so
one version from three holders is three ids. IDONTWANT (v1.2, messages over 1,000 B) only
cancels a copy not yet sent, and every message still arrived 2.7-3.2 times. So the version
itself is the announcement:

- **The messages.** `SwarmMessage::ManifestDigest { versions: [(model_id, manifest_hash,
  context_length)] }` and `ManifestPull { models }` are point to point only. They are sent only
  to a peer advertising `features::MANIFEST_DIGESTS` (bit 23). Neither is in
  `handle_broadcast`'s list, so neither can go on gossip. One ARRIVING on gossip, or without an
  authenticated sender, is not answered.
- **The sender** (`health::monitor::broadcast_manifests`). A newcomer that takes digests is sent
  the digest plus each model's upload claim (`upload_claim`). The claims are a max-register that
  converges only on what every node is eventually delivered, so they travel whether or not the
  peer pulls. Every told, connected peer that takes digests is sent them again each
  `MANIFEST_QUIET_WINDOW` (2 h). That was the repeat's interval, so a change lost in flight
  reaches it no later than before.
- **What is still gossiped.** A CHANGE goes on gossip in full: every holder of the old version
  needs it. The gossiped repeat waits `MANIFEST_QUIET_WINDOW_WITH_DIGESTS` (24 h) only while
  EVERY connected peer takes digests. One peer without the bit, or one whose capability has not
  arrived, keeps the 2 h window. The repeat is kept at all for a node connected to no holder of a
  model, which hears of it only from gossip relayed across the mesh.
- **What the receiver pulls** (`daemon::state::manifest_sync::ManifestSync`,
  `daemon::dispatch::manifest_sync`). It pulls a version it neither holds nor has seen, or one
  whose copy here, and every copy it has seen, declare another context than the sender's
  (`context_length` is outside the hash, #189). The digest carries the figure, not a flag: a
  flag would leave a copy declaring a different figure unpulled. The `ModelManifest` arm writes
  `note_seen` for EVERY transport, after verification and before the upload judgement, so a
  version this node refuses is not pulled again from the next digest. A version being pulled is
  not asked of the next peer: six peers' digests naming one version pull it once.
- **When a pull is not answered.** After `PULL_PATIENCE` (20 s) the health monitor's round asks
  EVERY connected peer that takes digests, once (`retry_overdue_pulls`). Otherwise a peer that
  named a version and never answered (slow, gone or hostile) would leave it unpulled until a
  digest up to 2 h later, where the old full catch-up always delivered. A pull costs ~100 bytes,
  and a peer holding no part of the model answers nothing. **A digest never re-arms a pull**: a
  peer that named a version first cannot hold it past the retry by naming it again, and only a
  pull asked of everyone and still unanswered may be started again by a new digest. Pulls are
  kept per VERSION, not per model: an answer carrying another version does not end the pull of
  the one named, and two peers holding two versions of one model are both pulled
  (`model::canonical` decides between them). (Tests
  `an_unanswered_pull_is_asked_of_every_peer_and_cannot_be_held` and
  `a_pull_left_unanswered_is_asked_of_every_peer_that_takes_digests`.)
- **The bounds.** At most `MAX_DIGEST_VERSIONS` (1024) versions read from a digest and
  `MAX_PULL_MODELS` (64) models a pull. The sender splits its digest at 64, so each digest can be
  pulled whole. A model id over `MAX_MODEL_ID_BYTES` (256) is not read. An answer is ~35 KB a
  model, so a pull is an amplification a peer must not be able to aim: each model is answered to
  one peer once per `ANSWER_AGAIN_AFTER` (10 min, what the full catch-up delivered per
  reconnect), and at most `ANSWERS_PER_WINDOW` (128) manifests a minute. Without the first, a
  peer could pull the same few models at the full budget every minute, ~75 KB/s for ~2 KB of
  asking. **A new connection is a new catch-up** (2026-10-20, BEP 3's bitfield, which the
  catch-up was written to follow): `handle_connection_established` calls
  `ManifestSync::note_new_connection` on EVERY connection (a crashed peer's new connection can
  open before its old one times out, so "connected again" never fires for it), which numbers it
  and forgets which models the peer was answered — the minute's count is kept — and the monitor's
  round tells a digest-taking peer again once it is on a newer connection than it was told on
  (`peers_told_about_manifests` keeps the number; a peer sent manifests in full keeps the old
  rule). Before, both memories outlived the reconnect they were sized by: rounds are 30-120 s
  apart and the told set dropped only a peer a round found gone, so a peer restarted in seconds
  stayed "told" and heard nothing until its repeat digest, up to `MANIFEST_QUIET_WINDOW` (2 h)
  later — and its pulls met the 10-minute answer memory. A node restarted on its own knew none of
  the models it held no part of: a rig's requester, restarted under the same identity, heard
  nothing of the 7B in two starts of 2 min each, while a fresh identity heard it in 15-22 s.
  The security review of the fix (10-20) bounded it twice. **The answer memory is cleared at
  most once per `ANSWER_AGAIN_AFTER`** (`Answered::forgotten_at`). Cleared at every connection, a
  peer that opened one more connection a minute — even beside its first — was answered the same
  models at the full budget, the ~75 KB/s that rule exists to stop. A restarted node's pulls land
  within seconds of its connection, so it loses nothing. **The connection record goes with the
  LAST connection, keyed as it was filed** (`peer_id_to_node_id`), not through `peer_to_node`. Only
  a peer that identified as one of ours enters `peer_to_node`, so a stranger that closed before
  Identify left its record for ever. The record also keeps WHEN: a model a peer's capability
  lists is awaited, not refused as unknown, only within `CATCH_UP_WITHIN` (3 min) of the peer's
  connection (`ManifestSync::catching_up`, read by `SharedState::reject_if_unknown_model`).
  Otherwise a peer listing popular names it never sends would turn every typo into a 10 s wait.
  **And while this node has JUST JOINED (2026-12-21, #662)** — every connection it holds under 30 s old
  (`ManifestSync::just_joined`, `JOINED_WITHIN`, #575's window; read through `SharedState::just_joined_at`) — any
  name it has not heard of is awaited, and the cold-start poll goes on past its 10 s while joining (≤ 30 s,
  `COLD_START_WAIT_WHILE_JOINING_SECS`). The catch-up rule above needs a peer's parts list to NAME the model, and after
  a restart those lists are what has not landed: a 878-part list came 15 s after its connection, in pieces up to 14 s
  apart, and the reference model's manifest 3.5 s and 13.6 s after two starts. Asked 5-6 s after a restart (rig
  `~/swarmllm-gate/n1221/firsthour/` "just_joined_rig", three restarts an arm): off — 404 "not found" in 5 ms, 3 of 3;
  on with the 10 s poll — 2 of 3 answered, one 404 after 10 s; on, waiting while joining — 3 of 3 answered in 1.0-3.5
  s. OpenAI-style clients retry a 503, never a 404, so the old answer ended an API client's session across an
  auto-update restart. Read off this node's own connections, which no peer's word makes young — each peer's
  current connected SPELL (`Connection::connected_since`, its first connection since it had none), never its newest
  connection, so a lone peer's relayed path made direct is not a join (pre-release review): a typo in those seconds
  hears its 404 after the wait. A streamed request hears nothing during the poll (≤ 30 s, then up to `hold_the_head`'s
  15 s): a client that gives up at 30 s fails only where the old 404 failed it at 10 s (pre-release review, accepted).
  The poll's permit (`COLD_START_SEMAPHORE`, 5) is given back when the poll ends, before the dispatch (`ColdStartFound`):
  held across it, a reply not streamed kept it to its end, and a sixth request in those seconds got the 404 at once.
  A/B `SWARMLLM_UNKNOWN_WAITS_AFTER_JOIN=0`; test
  `a_node_that_has_just_joined_awaits_a_name_it_has_not_heard` (red with `just_joined` false).
  **Accepted residual** (the review's re-check, Low): a peer that opens one more connection
  every three minutes stays "catching up" for good. Ending the wait on the peer's digest or
  manifest would not stop it either: every signal that the catch-up landed is one the peer
  sends or withholds. What it buys is bounded: a request for a name on its list waits the 10 s
  cold-start poll, behind the API key, and is answered as before. The answer memory is cleared
  at most once per `ANSWER_AGAIN_AFTER` even when the sweep empties the record
  (`Answered::forgotten_at` keeps it, test `a_swept_answer_record_still_remembers_a_recent_reset`):
  at most two answers of a model to one identity in ten minutes.
  (Tests `a_peer_that_reconnects_is_answered_again_within_the_window_budget`,
  `a_peer_back_on_a_new_connection_is_told_the_versions_again`,
  `a_peers_manifests_are_awaited_only_while_its_catch_up_can_be_on_its_way`.)
  **The catch-up goes the moment the peer's own capability arrives, not at the next round**
  (2026-11-12). The round runs every `gossip_broadcast_interval` (30 s up to 10 peers, 60-240 s
  beyond), so a computer that had just started knew none of its peers' models for up to that
  long, and the cold-start poll above gives up after 10 s: a rig's requester holding only the
  header was answered "not found" twice, its catch-up digest going out 30 s after it connected
  (`split_rig.sh`, 03:07:52 → 03:08:22). The capability is the moment this node learns whether
  the peer takes digests — sent direct by the peer as it identifies us — so
  `SharedState::note_capability_heard` (direct, connected) rings `ManifestSync::want_catch_up`
  and the monitor's loop runs `catch_up_new_connections`: the peers that take digests and are
  owed a catch-up (`peers_owed_a_catch_up`, the round's own rule) are told the versions, ~200
  bytes a model. A peer without the bit is left to the round, which sends it every manifest in
  full. At most one such catch-up a second (`CATCH_UP_WAKE_GAP`); a peer sending capabilities
  without pause costs one look at the connected set a second, and a peer told on its connection
  is owed nothing more. Prior art: go-ethereum's `runEthPeer` sends a new peer what its pool
  holds at connect (`syncTransactions`), later arrivals by broadcast. Test
  `a_peer_whose_capability_arrives_is_told_the_versions_at_once`; red with the ring taken
  out of `note_capability_heard` and with the catch-up emptied. Verified on the same rig: the
  requester registered its peer's model 16 ms after connecting (03:37:31.119 → .135, digest →
  pull → manifest `transport=Direct`, each side's catch-up 2 ms after the connect and 24 s before
  its round) where the build before took 29 s. A connected peer can
  name made-up models as fast as it sends digests, so at most
  `MAX_PULLS_IN_FLIGHT` (1024) pulls are out at once. One peer may hold no more of them than it
  would answer in a window (128), so it cannot fill the bound and starve every other peer. At most
  `MAX_SEEN_VERSIONS` (16,384) versions are remembered as seen, and `MAX_MANIFESTS_HEARD`
  (16,384) as heard on gossip (`ModelMgmt::note_manifest_heard`, kept a day now that the repeat
  can wait that long). Past a bound nothing new is added: a version not remembered is only pulled,
  or announced, again. (Tests `one_peer_cannot_fill_the_pulls`, `the_seen_versions_are_bounded`,
  `the_heard_versions_are_bounded`, `answers_to_one_peer_are_bounded` and
  `a_model_is_answered_once_and_never_to_a_peer_not_connected`, each red with its bound off.)
- **What a pull is answered with.** Only a manifest this node gossips (published or holding a
  part, never withheld: `ModelRegistry::manifest_to_gossip`, the one-model form of
  `manifests_to_gossip` by the same rule), with the claim beside each, exactly as the catch-up
  sent them. Everything cheap is refused before any manifest is copied: a sender not connected
  (the answer could not reach it), an over-long or duplicate id, a model this node does not
  gossip, a spent budget. Copying the whole set per pull, as the first draft did, made a
  ~40-byte request cost ~1-3 MB of copying on the dispatcher. The answer is sent from a task of
  its own, so the dispatcher never waits on the network loop.
- **Security review** (`security-reviewer`, 2026-10-17, on the whole diff): the re-arm, the
  per-model answer bound, the copy-before-refusal, the context figure and the two map bounds
  above, each fixed with its test.
- **Old peers** see no change. Without the bit, they are sent manifests in full, both ways.

**Sizes.** As JSON a version is ~200 B and a claim ~280 B, so 26 models come to ~12 KB per peer
at a catch-up, against ~480 KB per peer before. A reconnecting peer that holds every version
pulls nothing.

**Tests**, each shown red with its branch toggled off:

- `a_newcomer_that_takes_digests_is_sent_the_versions_not_the_manifests`: red with the catch-up
  branch off, and red with the periodic repeat off.
- `the_repeat_stretches_only_when_every_peer_takes_digests` and `a_digest_is_owed_once_a_window`.
- `a_digest_pulls_from_its_sender_what_this_node_lacks`: red without the transport check.
- `a_pull_is_answered_with_only_the_asked_manifests_this_node_gossips`: red without the
  asked-for filter.
- `an_unanswered_pull_is_asked_of_every_peer_and_cannot_be_held`: red with the re-ask off, and
  red with a digest allowed to re-arm a pull. `a_pull_left_unanswered_is_asked_of_every_peer_that_takes_digests`:
  red with the re-ask off; a peer without the bit is not asked.
- `daemon::state::manifest_sync::tests::*`.

**Rig** (`examples/manifest_digest_rig.sh`, 2026-10-17, dev build, three nodes on loopback in a
private network namespace):

- **The pull.** C joined after B had taken A's first broadcast. It pulled once and got the manifest
  point to point 12 ms after the digest, with nothing by gossip.
- **The reconnect.** A restarted. It caught B and C up by digest again, and neither pulled.
- **Mixed versions.** With C on .240, A caught C up in full and C learned the model. With A on
  .240, A caught both up in full and C learned it.
- **Not new** (then). A restarted holder still broadcast its manifests on its first round, because
  it kept no memory of what the swarm heard. It broadcast them twice, in fact — fixed as #91 (2c)
  below.

**The fleet** (FUTURE_WORK #91 (2b), 2026-10-17, release node, 8 peers all on .241, idle, a 60-min
window at 1.0 → 2.0 h up): `ModelManifest` arrived once in the hour, against 0.83 a minute on the
.240 fleet; `swarm/models` fell from 2.8 to 1.4 KB/s, now shard announcements and capability
updates; the upload fell from 6.7 to 5.5 KB/s.

**What it left, fixed the same day: a restart gossiped every manifest twice (#91 (2c)).** The rig's
"Not new" note undercounted. At boot `daemon::background::spawn_initial_announcements` broadcast
every manifest it gossips and recorded nothing, and the monitor's first round, a few seconds
apart (3 s on the rig) with an empty `last_announced_manifests` and an empty `manifest_heard`, sent
the set again. The release node's first 39 min after a restart: `swarm/models` sent 10.7 MB in 96
publishes, ~7.4 MB and ~74 publishes above its steady rate, holding 27 manifests.

- **The boot loop is gone.** The monitor's manifest round is the one place a manifest is gossiped.
- **A round with no peer connected gossips nothing.** Nobody hears it (GossipSub keeps the publish
  for the first peer to subscribe, which the catch-up tells point to point anyway), and its window
  cannot know whether peers take digests. The monitor's first round runs before any peer is back,
  so it would otherwise use the 2 h window against records up to a day old.
- **What the swarm heard outlives a restart.** `manifest_heard` is stored in the `manifests_heard`
  tree (`<hash hex>:<model id>` → Unix ms) by `SharedState::persist_manifests_heard`, at the end of
  each round and only when `manifest_heard_changes` moved, and read back at boot by
  `load_manifests_heard`, each record placed at its age on this boot's clock. A record older than
  the longest window (a day), dated more than `HEARD_AFTER_THE_CLOCK_MS` (5 s) in the future, or
  unreadable is left out: a lost record costs one repeat and never holds a repeat back more than
  that step past its window. One dated up to 5 s ahead is read as heard just now (age zero, RFC
  9111 § 4.2.3's `max(0, …)`): this machine wrote it, so the clock was set back since — WSL2's time
  sync steps it every ~31 s, and one step between a round's write and a restart's read lost the
  record and failed `a_restart_does_not_gossip_what_the_swarm_already_heard` once (2026-11-15). A record
  older than the machine's uptime is kept on Linux (a Rust `Instant` may go below boot time), so a
  reboot loses nothing there; where the clock cannot hold it, it costs a repeat.
- **Precedent**: Bitcoin Core's unbroadcast set (PR #18038) splits it the same way: an item is
  re-announced until a peer has asked for it, and after that only the wallet's daily rebroadcast
  repeats it — here the window's repeat.

Rig (`examples/manifest_digest_rig.sh`, dev build, 2026-10-17), B and C's manifests received by
gossip: before, 2 at A's first boot and 3 more after A's restart; after, 1 and 0. A's first round
after the restart logged `sent=0 suppressed=1 quiet_window_secs=86400`. Tests, each red with its
mechanism off (6 toggles: not restored, never stored, a write not counted, a peerless round
gossiping, a future-dated record kept, a record past the window kept):
`a_restart_does_not_gossip_what_the_swarm_already_heard` (two boots over one data directory),
`a_round_with_no_peer_connected_gossips_no_manifest`,
`a_stored_record_is_kept_only_where_this_boots_clock_can_hold_it`.

## An unchanged announcement is repeated less often the longer it stays unchanged (2026-10-29, FUTURE_WORK #91)

### What was measured

Field re-read on v0.3.261 (release node, 7 peers, idle, 14:56-15:56Z): peer lookups had halved
since 10-16 ((2h) held), but upload had DOUBLED, 2410 → 4921 B/s, all of it gossip forwarding on
`swarm/models` (2908 B/s sent there, 0.6 messages a minute of it our own). The first copies
received: `NodeCapabilityUpdate` 2.1 a minute at ~11.6 KB, `ShardAnnounce` 1.2 a minute at
~12.7 KB, each forwarded ~4 times. Both had grown with what peers hold — two hold ~300 parts,
and a capability carried its whole `hosted_shards` list then, as the parts list does. The capability
repeated every `CAPABILITY_HEARTBEAT` (5 min) and the parts list every
`FULL_REANNOUNCE_EVERY_TICKS` rounds (5 min on a swarm this size): 7 peers' fixed repeats are
1.4 a minute of each, so nearly every parts list received and two thirds of the capabilities
were repeats of something unchanged.

### What it replaced

A fixed repeat, for ever. What the repeat is still FOR: repairing a gossip message lost in
flight — a newcomer is caught up point to point at identify (#120, #359), nothing ages a
capability out (re-checked 2026-10-29: no reader of a capability's age exists), and figures
inside a deadband are never further off than the band, which is measured from what was last
SENT. The parts list's repeat also keeps a far holder's record of us fresh against
`STALE_HOLDER_AFTER`. Repair matters most just after a change, and an unchanged picture needs
it less the longer it has stood — which is RFC 6206's Trickle timer: Imin after an
inconsistency, doubled each interval up to Imax. Here without its suppression (k = ∞): each
announcement is this node's own, and no one else can say it for us.

**`health::monitor::QuietRepeat`** is the one wait, for both: `CAPABILITY_HEARTBEAT` (5 min)
after a change, doubled by each repeat up to `QUIET_REPEAT_MOST` (40 min). The capability's
gate (`capability_needs_broadcast`) returns the wait that follows each publish; the parts
list's (`parts_repeat_due`) still never repeats sooner than 10 rounds, so a busy swarm's
slower rounds stretch it as before — and since 40 < 50, the slowest period any node runs is
still 10 rounds of 5 minutes, and `STALE_HOLDER_AFTER` (3 × 50 min) still holds. The first
list of a run always goes, an all-withheld one too (it retracts what peers recorded before a
restart; the round-counter version waited for round 10 to send it).

What it costs: a peer's displayed uptime lags by up to 40 minutes (`api/admin.rs` and
`api/identity.rs` are its only readers); the observed-latency hint each capability carries
reaches peers ~8x less often at steady state — it never ranks a peer
(`a_gossiped_figure_does_not_rank_a_peer_we_have_never_used`), and an identical snapshot
merged every 5 minutes was re-weighting one figure. Steady state: ~1.5 repeats an hour of
each instead of 12. Estimated from the field figures: ~1.2 capabilities and ~1 parts list a
minute fewer received, ~1.9 KB/s less forwarded — as the swarm takes the release.

Tests (each red under `SWARMLLM_QUIET_REPEAT=fixed`, the A/B arm):
`an_unchanged_capability_is_repeated_less_often_the_longer_it_stays_unchanged`,
`a_changed_capability_goes_at_once_and_its_repeat_is_quick_again`,
`an_unchanged_parts_list_is_repeated_less_often_the_longer_it_stays_unchanged`; the bound
`no_repeat_waits_past_a_third_of_the_time_a_holder_record_goes_stale` (rounds of 1-10 ticks).

## A size the other computer chose is checked before it sizes anything (2026-10-24)

**The defect, four times over.** Each site took a number from a peer's bytes and let it decide
how much memory this node used, or where a slice began:
- **The image payload** (gotcha #901): the worker's zstd decode had no cap. It became
  `vision::decode_wire_embeddings`, capped at 50 MB, with its shape checked by `checked_mul`.
- **Tensor parallelism**: the post-attention and FFN reductions were unpacked with an uncapped
  `zstd::decode_all` of `TpAllReduceResponse::reduced_data` (`pipeline/tensor_parallel.rs`).
  zstd turns a few hundred KB of zeros into gigabytes, so any peer that knew a request id could
  answer with a bomb. The ring all-reduce's received chunks had the same flaw
  (`allreduce::ring_allreduce_network`).
- **A peer's prefix-cache snapshot** (`split::prefix_cache::deserialize_snapshot_full`): the
  header length and each layer's k/v counts were the peer's. A length that overflowed panicked
  the check, and the slice offsets were never compared with the body.
- **A peer's streamed reply** (`remote_generate::StreamReassembler`): the reorder buffer was
  keyed by the PEER's sequence number. A peer that skipped 0 and streamed 1, 2, 3, … grew it
  without end, because nothing was ever released from it.
- **A peer manifest's layer count** (2026-11-05, found by #408's security review): `num_layers`
  and each part's `layer_range` were the peer's unchecked u32s, and
  `available_layer_ranges_from_manifest` allocates a flag per layer on every plan (and on the
  scan of a model with a part here) — a manifest naming 4 billion layers cost 4 GB a plan. Now
  `manifest::declares_more_layers_than_any_model` (llama.cpp's `LLAMA_MAX_LAYERS`, 512) is asked
  at the network door beside the part-number bound, in `ModelRegistry::register_manifest`,
  which every adoption path passes, AND in `ModelRegistry::load_from_db`, which does not pass it:
  a stored manifest reloads straight into the map, so its refusals are repeated there and the row
  purged (the pre-release review of v0.3.274 found the first version's comment claiming
  otherwise). Tests `a_manifest_declaring_more_layers_than_any_model_is_refused`,
  `a_stored_manifest_declaring_more_layers_than_any_model_is_not_loaded`.
- **Adjacent**: rank 0's AllReduce partial of the wrong size was skipped in silence
  (`daemon::state::tp_allreduce`), so a zero sum went out as the reduction while the other
  ranks' partials were refused.

**What it is now.**
- `allreduce::decompress_peer_bytes(data, expected)` is `zstd::bulk::decompress` with the
  output capped at the size this node knows the answer has: its own partial's, or its own
  chunk's. Any other length is refused (`SwarmError::Inference`, the peer's fault).
- The snapshot reader checks every size with `checked_add` / `checked_mul` against the body
  before slicing.
- The reassembler stops a stream past `max_tokens + OVERRUN_SLACK` (64) and bars the peer for
  the request. Its bound is `reply_stream_bound`: on a continued reply, the whole reply's
  budget. A continuation can go back to the same peer under the same wire id (the request id,
  which the router's end-of-request `CancelInference` release is keyed by, so a fresh id
  there would leave the peer's cache to its timers, #238). A late token from the attempt
  before is then numbered past this attempt's budget but never past the reply's.
- The serving side numbers from 0 and sends one message per non-empty token
  (`dispatch/remote_generate.rs`). A peer never raises the budget (`clamp_peer_sampling`,
  `resolve_max_new_tokens`), so an honest stream never trips it.

**What a change must keep.** Guard `no_production_code_decompresses_without_a_cap_on_the_output`
fails on a `decode_all(` / `copy_decode(`, or on a zstd `Decoder` whose function never
`.take(`s, anywhere in `src/` or `crates/` outside test code. Its one listed exception is
`ring_allreduce_network` unpacking the partial this node compressed itself. Its self-test
`the_zstd_cap_guard_catches_every_uncapped_form` plants each form. Tests, each red with its fix
off: `a_peers_compressed_bytes_are_held_to_the_size_expected` (a 64 MiB bomb),
`a_rank_zero_partial_of_the_wrong_size_is_refused`,
`a_snapshot_whose_sizes_overflow_is_refused_not_a_panic`,
`a_peer_streaming_past_the_requests_max_tokens_is_stopped`,
`a_late_token_from_the_attempt_before_a_continuation_is_not_an_overrun`. The registry's bound on
the model ids peers name is the next section (#333).

**A bound too tight is a defect too (2026-12-17).** A part a peer sends states its whole size,
which sizes the file written here; it was held to twice the cut size (1 GiB). A part holding a
tensor cut whole runs past that — Llama 3.3 70B's last part, its output head, is 1,405,992,960
bytes — so no computer could fetch it from another: one computer refused it 57 times, each after
its holder had begun sending, and fell back to the origin. **`manifest::part_claim_past_its_bound`**
is the one bound: the cut-only figure, or the manifest's own larger size for the part, never past
`MOST_PART_BYTES` (4 GiB, the vision-encoder pin's ceiling); the manifest is read only for a claim
past the cut. Never stricter than before. Test `a_part_is_bounded_by_its_manifests_size_not_only_the_cut`.

**A fifth site, the model header (2026-12-27).** `gguf_file::Content::read` (vendored candle) made a buffer of a string's stated
length and a list of an array's before reading a byte of either, went a call deeper for each array inside an array, and divided by
the file's own alignment. A header comes from HuggingFace or from another computer (`network/manager/model_header.rs`), so one wrong
number ended the whole program: a failed allocation aborts, it does not unwind. Found while reading why Muse Glimmer's token table
was unpacked. Now each grows with the bytes that are there or is refused (`docs/ARCHITECTURE.md` § "A weight's outer dimensions of 1
are not counted"; `a_header_whose_numbers_lie_is_refused_and_ends_nothing`). Prior art: llama.cpp's `gguf.cpp` caps both and reads in
chunks.

## The models peers name are bounded, and one in good standing is never displaced (2026-10-24, #333)

**The defect.** A manifest under a model id new to this node was adopted whatever it named
(`judge_peer_manifest` → `register_manifest`): each one kept a registry entry and its parts'
heard hashes, and every model listing walks them all (`compute_wishlist`, `/v1/models`, the
dashboard, `manifests_to_gossip`). The checks were per manifest only (≤ 256 parts, ≤ 16,384
tensors a part, the 4 MB message), so one manifest could carry ~70,000 tensor entries, and a
peer's key costs nothing to make. Two neighbours had the same shape: a peer's `ShardAnnounce`
records a holder for ANY shard id it names (512 an announcement, 50 holders a shard, no bound
per holder), and the manifest arm checked no model-id length (a digest and an announcement both
cap it at 256 bytes).

**What systems with more scars do.** libp2p's Kademlia record store refuses a new record once it
holds `max_records` (1,024; `MemoryStore::put` → `Error::MaxRecords`). Bitcoin Core's address
manager lets a newcomer take an occupied bucket slot only from an entry that `IsTerrible` (stale,
or never seen to work) — `AddSingle`'s `fInsert` — so an entry in good standing is never pushed
out by an unknown one, and a flood displaces only the flood.

**The rule** (`daemon::state::peer_models`, asked LAST in `judge_peer_manifest`, verdict
`PeerManifest::NoRoom`):
- At most `MOST_MODELS` (1,024) models adopted as NEW from peers, weighing at most `MOST_BYTES`
  (64 MiB) and none past `MOST_BYTES_A_MODEL` (1 MiB). The weight is the manifest's stored size,
  its JSON (`weight_of`): a first cut counted rows (manifest + parts + tensors) and the security
  review sent one two-part manifest carrying 4 MB of name and licence text past it. The live
  node's 28 real manifests weigh 20-111 KB. A model known before any peer named it (this node's
  own, or its database's) is not weighed.
- Past a bound, room comes from a model NOBODY holds that this node has not acted on
  (`SharedState::acted_on_model`: downloading it or any record of trying, origin hashes, a
  verified upload, pinned or kept here by its owner, in use), the longest known first; a kept one
  goes to the back (CLOCK's second chance), and ONE arrival looks at no more than 64 across all
  the room it needs, so a flood costs a bounded walk (and ≤ 64 stored-row reads) per arrival.
  None to spare: the newcomer is refused. A model gone from the registry by another path frees its
  room and its stored row is left to that path.
- **"Holds" counts this node and the nodes CONNECTED to it only** (`holder_counts` →
  `SharedState::holder_standing`, since #339; it was `peer_registry`, where up to 64 relayed
  origins sit and anyone can mint one — #339's security review). A
  `ShardAnnounce` needs only an authenticated signer — any fresh key, any number of them over one
  connection — and until #339 (below) nothing swept the holder records of a key that never
  became a peer. The first cut counted every record, so fresh keys could announce their own
  fakes as held and block every newcomer (security review, 2026-10-24).
- The wishlist is NOT a reason to keep one: it is built from this registry, so a peer could steer
  its own entries onto it.
- A forgotten model's manifest and the heard hashes of EVERY part number it could have had go
  (`ModelRegistry::forget_a_model_nobody_holds`, 0..`MAX_SHARDS_PER_MANIFEST`): an earlier
  manifest under the same id may have named parts the last one does not. Its stored `model_meta`
  row goes too, read first — and `register_manifest` now stores a peer's enriched manifest only
  for a model with a part here (`!held_locally.is_empty()`), since `load_from_db` brought every
  stored one back at the next start as "known", outside the bound.
- At the dispatcher: a model id past `manifest_sync::MAX_MODEL_ID_BYTES` (256), a part number ≥
  `manifest::MAX_SHARDS_PER_MANIFEST` (256) or a name past `MAX_NAME_BYTES` (512 — it reaches the
  activity feed and the INFO log) is refused. The "no room" warning is rate-limited under ONE key
  (`RejectionKey::NoRoom`): a flood names a new id each time.
- One KEY is recorded holding at most `MOST_PARTS_A_HOLDER` (4,096) parts
  (`record_shard_holder_with_build`, checked before any guard is taken): a new claim past it is
  not recorded, one it already has is renewed, this node is exempt. The live node holds ~250. It
  is per key, not per computer: fresh keys are not bounded by it — a full part's list and the
  age-out are (#339, below).

**Residual, by design.** A connected peer can keep its own made-up models from being forgotten by
announcing that it holds them — at most `MOST_PARTS_A_HOLDER` of them, and only while connected
(its holder records go with its last connection). With all 1,024 so held, a NEW model is refused
until it disconnects; the owner can still fetch any model from HuggingFace, which registers it
through the local paths. An honest swarm (a few dozen models) never reaches either bound.

**Tests**, each red with its safeguard switched off (17 switches, 2026-10-24):
`past_the_bound_a_model_nobody_holds_makes_room_the_oldest_first` (the count; `pop_back` for
`pop_front`), `a_model_held_or_acted_on_is_kept_and_with_no_room_the_newcomer_is_refused` (the
held/acted-on keep; a stranger's record counting; a failed fetch; kept-here),
`what_the_learned_models_weigh_is_bounded_and_one_too_heavy_is_refused` (the total weight; the
per-model ceiling; a fresh walk budget per call),
`a_model_known_here_first_is_not_weighed_and_a_deleted_one_frees_its_room` (both halves),
`a_forgotten_models_stored_manifest_is_removed`,
`forgetting_a_model_clears_the_hashes_of_parts_its_last_manifest_did_not_name`,
`one_holder_cannot_fill_the_holder_records`, and in the registry
`a_recovered_hash_is_persisted_once_not_on_every_gossip_round` (no part here, nothing stored).

## A full holder list takes a stranger's claim only in a stale record's place, and strangers' records age out (2026-10-25, #339)

**The defect.** A `ShardAnnounce` is gossip, sealed by its sender's key (`network/manager/events.rs`,
`open_signed`) and accepted from whoever forwards it, so one neighbour can deliver the claims of
any number of fresh keys. Two things followed (code reading, the #333 security review): at
`MAX_HOLDERS_PER_SHARD` (50) `record_shard_holder_with_build` evicted the OLDEST non-local holder
for every new claim, so a flood of fresh keys naming a real part pushed its real holders out of
the list until each re-announced; and the holder sweeps (the stale-peer sweep, a disconnect)
clear only nodes in `peer_registry`, so a key that never became a peer kept its records until a
restart.

**Why "only peers" is not the fix.** A real holder several hops away reaches this node exactly the
same way and is never connected to it; refusing unknown signers would lose every far holder. So
a node not connected here is displaced first and aged out — never refused outright.

**What systems with more scars do.** libp2p-kad 0.48 `MemoryStore::add_provider`: when a key's
provider list is full the new provider is IGNORED — "this strategy can mitigate Sybil attacks, in
which an attacker floods the network with fake provider records" — and provider records expire
(`provider_record_ttl` 48 h, republished every 12 h). Bitcoin Core's peer eviction
(`SelectNodeToEvict`) protects the longest-connected peers and those of under-represented network
groups, and evicts from the group with the most connections, its newest — because connections are
what an attacker can make cheaply. Bitcoin addrman's `IsTerrible` (#333 above) is the same shape
for addresses.

**The rule** (`model::registry`):
- **Where a holder stands** — `SharedState::holder_standing`, the ONE answer, used by the
  registry's hook (`ModelRegistry::set_standing_hook`, installed by `SharedState::new` through a
  `Weak`) and by #333's `holder_counts`: `None` when the node is not connected to this one;
  `Some(network)` when it is this node or connected, `network` a key for the `NetGroup` its
  newest connection comes from (`connected_networks`, written beside `connected_node_ids` by
  the network manager at Identify and at the last close; a node with none on record has a network
  of its own). CONNECTED, not `peer_registry`: a proven relayed origin is registered by its first
  body, up to `MAX_UNCONNECTED_REGISTERED` (64, more than a list's 50) at once, and "anyone can
  mint one" (`identify.rs`). The hook reads other maps, so it is asked with no registry guard
  held, before the list's entry is taken; a holder that joined after the question counts as not
  connected, and a list that FILLED after it ignores the claim rather than judge every holder a
  stranger (second review, finding 4).
- **A full list** gives up a holder by `holder_to_give_up`, never this node's:
  - a claim from a node NOT connected takes only the place of a record that is not connected
    either and that nothing refreshed for `STALE_HOLDER_AFTER`, the oldest first; otherwise it
    is ignored (`false`, nothing recorded). A connected peer's stale record is never a
    stranger's to take (review finding 4). Only stale holders are asked about, so a flood of
    strangers' claims costs no lookup per holder.
  - a claim from a CONNECTED node whose network already holds the most places takes its own
    network's NEWEST arrival's place (`HolderRecord::since`); otherwise it takes the place of the
    longest-unrefreshed holder that is not connected, and with every holder connected, the
    network holding the most places gives up its newest arrival. A connection costs nothing per
    host, so one machine opening fifty under fresh keys is fifty connected holders that
    re-announce as often as they like: "the longest-unrefreshed goes" gave up the real peers
    (first review, finding 1), and "strangers first" gave up every far holder before any
    network rule applied (second review, finding 1). This way it takes at most as many far
    holders' places as the largest connected network holds, then pushes out its own, and a peer
    that arrives after it keeps its place.
- **`STALE_HOLDER_AFTER`** = 3 × 10 × 10 × 30 s = 2.5 h: three of the slowest full re-announce
  periods any node runs (`health::monitor` re-announces in full every
  `FULL_REANNOUNCE_EVERY_TICKS` (10) broadcast rounds; a round comes every 1-10 ticks of 30 s
  with the ANNOUNCER's peer count, so ≤ 50 min) — a far holder's period is its own, not ours.
  Since 2026-10-29 an unchanged list waits at least 10 rounds AND a wait doubling to 40 min
  (`QuietRepeat`, § "An unchanged announcement is repeated less often"), so ≤ 50 min still;
  `no_repeat_waits_past_a_third_of_the_time_a_holder_record_goes_stale` holds it to the bound.
- **The age-out**: every `FULL_REANNOUNCE_EVERY_TICKS` health-monitor ticks,
  `ModelRegistry::age_out_holders` forgets every record past the bound whose node is not
  connected — collected first, standing asked with no guard, each record re-checked stale under
  its own part's guard (a claim may have renewed it), the reverse index (`node_shards`) updated
  under that same guard as a claim updates it, and emptied lists removed. A real far holder renews
  its records on each full re-announce; a holder learned from the DHT (`merge_dht_providers`,
  on-demand lookups from the scheduler and auto-manage) is learned again by the next lookup —
  and a provider record outlives the fact it asserts by hours, so those were the likeliest to be
  stale.

**What it does not stop** (review findings 3 and 5, by design). A stranger can still take an EMPTY
place (a part with < 50 holders) and keep it by re-announcing within 2.5 h; a real holder that is
not connected here then finds no stale record and is ignored while the squatters refresh. Such
places never cost a CONNECTED peer its own, routing already skips a holder neither connected nor
relay-reachable (`scheduler`), and a download ranks unregistered holders last
(`select_best_allowed_peer`) — the cost is a failed fetch before the next source. Many machines
on as many networks, each connected, still look like as many peers (Bitcoin's limit too): with
every network holding one place the rule is "the newest goes", so one place a list can flap
between an attacker's fresh key and an honest newcomer (second review, finding 2); established
holders are untouched. One key's records are bounded by `MOST_PARTS_A_HOLDER` (#333).

**A DHT provider record is the DHT's word, not the holder's** (2026-10-27, #341). A
`GetProviders` answer lists whichever keys the answering node chooses — libp2p-kad 0.48 checks an
inbound ADD_PROVIDER against its sender (`behaviour.rs`, "Only accept a provider record from a
legitimate peer") but hands an answer's `provider_peers` on as given — and `merge_dht_providers`
wrote them through the same writer as a holder's own announcement. So a node near a key could name
this node's CONNECTED peers as holders of a part they lack: on a full list the record was judged a
connected claim (it took a fresh stranger's place), #333's `holder_counts` let it keep a
peer-learned model from being forgotten, and the stale-record sweep kept it for as long as the
peer stayed connected. Now every record says whose word it is (`HolderRecord::first_hand`, set by
every first-hand claim — the announcement, a capability, this node's own registration — never
cleared by a DHT sighting; the one writer is `record_holder`). A DHT record stands nowhere: as a
claimant it is a stranger, on a full list its holder is judged a stranger (given up before any
holder's own record), `part_has_a_holder_where` does not count it, and `age_out_holders` forgets
it when stale whoever it names — a connected holder announces its parts itself, on connecting
(#359) and at every full re-announce. It refreshes only a record the DHT alone vouches for: a
holder's own record is kept fresh by its own announcements, and a provider record outlives the
fact by hours. It is still a place to ask (`places_to_ask`), which is what a lookup is for. The
holder's own claim on such a record confirms it and counts as a new holder.

**And no count of copies reads it** (2026-11-22, #177's second half). #341 kept the rule in one
predicate (`part_has_a_holder_where`) while `shard_holders`, the accessor ~60 sites read, still
returned DHT-only records — so they counted as copies in prune's keep-or-give-back
(`live_holders_with_us`, a cooled model's two kept copies), carrying, holes, scoring and the
planner. Seen the same day, cause unconfirmed (the holder's log is out of reach): Qwen3.6-35B-A3B's
only whole copy, on the computer in Australia, was given back unused, and parts 10-39 were then
held by no connected computer ("No reachable node holds layers 10-39", 11 of 41 parts reachable).
A provider record outlives its part by hours, and `retracted_claims` (gotcha #364) only blocks a
withdrawal this node HEARD. Now `shard_holders` returns holders on their own word
(`first_hand`), and `places_to_ask` — every holder record — serves only the five places a download
looks for a source (`trigger_download`, `handle_acquire`, the dashboard's `download_shard`,
`retry_shard_or_fallback`, `ask_again_after_busy`). The planner plans only through holders on their
own word: a connected holder announces its parts on connecting (#359), and the router's DHT wait
(`assemble_awaiting_dht`) still gives such an announcement 1.5 s to land. `global_holder_count`
(one answer's uncapped `providers.len()`, a ranking input of prune's score) is believed only where
`shard_holders` counted to `MAX_HOLDERS_PER_SHARD`. The readers that start from the HOLDER read the same way
(`parts_on_its_word`: the reverse index `node_shards` lists the DHT's records too) — `parts_credited_to`, whose two
parts let a computer use the swarm (`swarm_use`; a `GetProviders` answer naming a freeloader for two parts bought it
that), `holds_part_of` (the use rule's "served by a connected holder", a pool member's hand-off) and `models_held_by`
— and the HuggingFace search's replica count walks the raw map through `holder_on_its_word`. An independent review
(sonnet, 2026-11-22) found those four after the accessor was fixed. Prior art: BitTorrent counts a piece's
availability from each peer's own bitfield and HAVE messages; its DHT only names peers to connect
to. A/B `SWARMLLM_HOLDERS_ON_THEIR_WORD=0` (both readers). Tests
`a_dht_record_naming_a_connected_peer_is_not_counted_as_a_copy`,
`global_holder_count_is_believed_only_past_the_cap`, `a_part_the_dht_alone_names_a_peer_for_is_not_credited_to_it`,
each red under the switch.

**Tests** (`model::registry`, `daemon::state::peer_models`), each red with its safeguard
switched off (14 switches, 2026-10-25):
`one_machines_connections_take_at_most_one_far_holders_place` (its own network first),
`a_list_found_full_after_the_question_ignores_the_claim` (no snapshot, no place),
`a_flood_of_strangers_keys_does_not_push_a_parts_holders_out` (a stranger takes the oldest of
all), `a_connected_peers_claim_takes_a_strangers_place_first` (strangers first),
`many_connections_from_one_network_push_out_only_their_own` (the network rule; this node exempt),
`with_every_holder_from_its_own_network_the_newest_arrival_goes` (newest, not oldest; this node
exempt), `a_strangers_claim_takes_only_a_stale_strangers_place` (the stale bound, never a
connected peer's record, never none),
`the_sweep_forgets_only_strangers_records_nobody_refreshed` (connected and renewed records kept,
the reverse index, no empty list left), `a_registered_node_that_is_not_connected_keeps_nothing`
(#333 counting `peer_registry`),
`a_holders_standing_is_its_connection_and_the_network_it_comes_from` (`connected_networks` read).
#341, each red with its line switched off (2026-10-27): `a_dht_record_is_a_place_to_ask_not_the_holders_word`
(not counted, aged out though connected, confirmed by the holder's word, no refresh of a holder's
own record), `a_dht_record_naming_a_connected_peer_takes_no_place_on_a_full_list` (the claimant a
stranger), `a_dht_only_record_is_given_up_before_a_holders_own` (the holder a stranger).

From the rules file (moved 2026-11-29):

A node not connected here is displaced first and aged out, never refused. `SharedState::holder_standing` is where a holder stands (not connected, or connected from a network: `connected_networks`, `NetGroup`) for the registry's hook AND #333's `holder_counts`; asked with NO registry guard held. `holder_to_give_up` at `MAX_HOLDERS_PER_SHARD`: a stranger takes only a stale (`STALE_HOLDER_AFTER`, 2.5 h) STRANGER's place, else is ignored; a connected node whose network already holds the most places takes its own network's NEWEST arrival's place. `age_out_holders` (every `FULL_REANNOUNCE_EVERY_TICKS` ticks) forgets unconnected records past the bound. **A DHT provider record is the DHT's word, never the holder's** (#341): `merge_dht_providers` writes `HolderRecord::first_hand = false` through the one writer `record_holder` (aged out whoever it names). **No count of copies reads it** (2026-11-22, #177): `shard_holders` returns holders on their own word, and so do the readers that start from the holder (`parts_credited_to`, `holds_part_of`, `models_held_by` — the reverse index lists DHT records too) and a raw-map count (`holder_on_its_word`); only a download looking for a source asks `places_to_ask`; `global_holder_count` is believed only past `MAX_HOLDERS_PER_SHARD`. A/B `SWARMLLM_HOLDERS_ON_THEIR_WORD=0`.

## A peer that reconnects beside an old connection is told our subscriptions again (2026-11-05)

**What was seen.** On 2026-11-05 the AU node (`aa3d1e66`, RTX 3060) showed no location in the
peer list, with `uptime_seconds` stuck at `1` while every other peer's advanced between two reads.
The network map put it under this node's own country — its capability carried no region. It had
updated itself to v0.3.272 and restarted at 01:22:28Z; our log showed its new QUIC connection
opening while the OLD one still stood (closed `TimedOut` at 01:22:38, ten seconds later), plus a
burst of duplicates closed at once. Its parts list (sent point to point at identify) arrived; no
capability after its first second did. A clean reconnect (this node restarted at 01:52:46) brought
`uptime 1831, region AU` at once — its location lookup had worked all along.

**The mechanism** (libp2p-gossipsub 0.49.5, `behaviour.rs`). `on_connection_established` sends our
SUBSCRIBEs only when `other_established == 0` — upstream: *"Not our first connection to this peer,
hence nothing to do."* The restarted peer's NEW session had never heard what we subscribe to. And
0.49.5 (GHSA-g3g5-x568-qvqx, in this repo since a8ae18ab, 2026-09-02) made `handle_graft` discard a
GRAFT for a topic the peer has not SUBSCRIBEd to — so it dropped every GRAFT we sent, never meshed
with us, and its flood-publish skipped us. Every peer holding such a connection went the same way,
so a computer whose restart outran its peers' idle timeouts went silent on gossip until each of
them reconnected in full: its capability (memory, residency, coordinate, location) frozen at its
first second, the planner reading figures from before its update. Before 0.49.5 the GRAFT was
taken and the mesh repaired the gap.

**The fix.** Vendored 0.49.5 with `send_our_subscriptions`: on a connection opening beside another,
and on one closing beside a live one. Both, because a peer's connections share ONE MPMC send
queue (`rpc::Sender::new_receiver`): what is queued while the dead connection's handler still
runs may be written into the dead link and lost; the copy queued at its close reaches a live one.
A re-sent SUBSCRIBE for a topic the receiver already holds for us changes nothing there.
**Reference**: go-libp2p-pubsub `pubsub.go` `handleDeadPeers` — *"still connected, must be a
duplicate connection being closed. we respawn the writer as we need to ensure there is a stream
active"* — and every new outbound stream opens with `getHelloPacket()`, the full subscription
list. No upstream rust-libp2p issue names it (searched 2026-11-05).

**What a change must keep.** The patch is ONE function and two calls; it adds no API, so a
`libp2p` needing a newer gossipsub would leave `[patch.crates-io]` unused with only a cargo
warning — `gossip_runs_on_the_vendored_copy_that_tells_a_reconnected_peer_our_subscriptions`
fails instead (and checks both calls are there). The crate's
`test_subscriptions_resent_to_a_peer_that_reconnects_beside_an_old_connection` was red with each
call removed in turn (2026-11-05); the crate's 152 tests run in CI `vendored.yml`. The fix acts on
the side HOLDING the old connection, so a mixed swarm heals as its nodes update.

**What let it happen, and what it showed in its place (#407).** Three more defects stood behind
the one above. (1) A restart into an update `exec`s without closing anything. TCP peers see the
kernel close the socket (close-on-exec); QUIC runs over UDP, so a QUIC peer is told nothing and
holds the dead connection until its idle timeout — exactly the window the restarted node
reconnects into. quinn's own `Endpoint::wait_idle` documents it: *"exiting immediately could force
them to wait out the idle timeout period"*; go-libp2p's `Host::Close` closes every connection for
the same reason. `update_restart::restart_into` now asks the network manager
(`state.events.close_before_restart`) and waits at most 3 s; `NetworkManager::close_every_connection`
disconnects every peer, waits ≤ 1 s for the closes (handled as events before a restart, so an exec
that fails leaves a right registry; only waited out at a stop), then 200 ms, because libp2p reports
a QUIC connection closed when the close is ASKED and quinn's driver sends the frame on its next
poll. Peers re-dial no sooner than 2 s after a close, so a redial cannot hold the wait open. The
shutdown arm closes the same way, after the peer cache is saved (the cache puts connected peers
first). (2) The country lookup was one ip-api.com call at start-up, and a failure left the node
with no country until its next restart — the first suspect here, wrongly: #406's computer HAD its
country. It now asks ip-api.com, then Cloudflare's `cdn-cgi/trace` (`loc=XX` is "not known"), again
on a backoff of 30 s doubling to 1 h. (3) The network map put a peer that named no country in OUR
country — #406's computer drew as a second dot in Thailand — and the live path
(`region_summary`) left such a peer out, so the count changed between refreshes. Both paths place
through `api::admin::map_region_of`; a country anywhere is read by `api::admin::country_code`.

**A country is normalised where it ARRIVES, not where it is read (2026-11-06, #407's residual).** The
.273 review found seven readers past `country_code`: the scheduler's region score
(`compute_region_score`), auto-manage's scoring, wishlist, manager and prune, and the relay's two
records of a route's regions. Traced, most were harmless, because both sides of each comparison
were already upper-cased — but the scheduler scored a peer whose region was padded (` de `) or not
a country (`asia`, `eu-west`) as a FAR country (0.2) where an unknown one is 0.7, and the relay
copied the text whole into its records. Seven readers, one rule: the fix is the choke point, not
seven calls. **`api::admin::capability_as_kept`** reads the region through `country_code` where a
peer's capability is installed (`daemon::dispatch`; a DHT installer in `network::manager::events`
went with #402 — nothing ever wrote the record), so the registry holds two letters or nothing and every reader inherits
it — guard `every_peer_capability_is_installed_with_its_region_read_as_a_country` (with a planted
self-test). This node's own region went the same way: `effective_region` / `effective_region_sync`
read the BOOT snapshot's `identity.region` raw (a reload's change never applied, and `eu-west` was
published as a country); both now read `cfg()` through `country_code`, and a configured value that
names no country is looked up as if unset (`background::spawn_region_detection`). The field has
always been documented as an ISO 3166-1 alpha-2 code (`IdentityConfig::region`).

**Measured end to end (2026-11-05, `~/swarmllm-gate/deep/fr/gossip406.sh`).** Two nodes over QUIC only, in a private
network namespace; B `kill -9`ed and restarted at once (back in 0.5 s; A logged B's new connection `count=2`, beside
the old one), B on the v0.3.272 release in both arms. A's view of B's `uptime_seconds` 2 / 4 / 6 / 6.5 min after the
restart: A on v0.3.272 **0 / 0 / 0 / 0**; A on main **0 / 0 / 330 / 330** — B's first repeated capability (its
`QuietRepeat`, ~5 min) reached A only with the patch, and with B still on the old release. A stop closed the
connection at once in BOTH arms (B logged `ApplicationClosed` 0.0 s after A's SIGTERM): dropping the swarm at the end
of `run` already let quinn close; main also logged `Closed this node's connections … still_open=0 closing=AtStop`. The
rig cannot run an update's `exec`, the path the close was added for; the unit tests
(`a_restart_closes_every_connection_before_it_execs`, red without the close) are its evidence.

From the rules file (moved 2026-11-29):

Gossip runs on the VENDORED `libp2p-gossipsub` 0.49.5 (`vendor/libp2p-gossipsub`, `[patch.crates-io]`): **`Behaviour::send_our_subscriptions`** re-sends every subscribed topic when a connection opens beside another (`other_established > 0`) AND when one closes beside a live one. Never drop the patch on a re-vendor; guard `gossip_runs_on_the_vendored_copy_that_tells_a_reconnected_peer_our_subscriptions`; the crate's own test runs in CI `vendored.yml`. Symptom: a peer whose `uptime_seconds` does not advance between two reads. **A node closes every connection before it restarts into an update or stops** (`NetworkManager::close_every_connection`, #407).

**`api::admin::country_code`** reads every country — a peer's text and this node's own lookup: two ASCII letters, never `XX`. **A peer's region is read as it ARRIVES**: the capability installer goes through **`api::admin::capability_as_kept`**; a new installer calls it. This node's own is `effective_region` / `_sync`: the LIVE `identity.region` through `country_code`, else the lookup (`background::region_retry_after`). **`api::admin::map_region_of`** places a peer on BOTH map paths (`network_map`, WebSocket `region_summary`): its country, ours only for a LAN peer, else `??` — counted, drawn nowhere.

## A peer's clock may run minutes fast; gossip's gate allows 5 (2026-11-06, #416)

**The rule.** The network loop's gate on timed gossip — health pings and pongs, parts lists, credit
gossip — is **`network::manager::events::gossip_out_of_time`**: a message at most
`GOSSIP_MAX_AGE_SECS` (300) old and at most `GOSSIP_AHEAD_SECS` (300) ahead of this computer's clock
— credit gossip at most the ledger's `CLOCK_SKEW_TOLERANCE_SECS` (30) ahead, because
`verify_balance_report` refuses past that anyway, with a warning per message — each bound explicit
and one-sided (gotcha #44, never `.abs()`). Other kinds pass this gate untimed.

**What it replaced, and what it cost.** The ahead bound was 30 s, inline in the gossip arm. On
2026-11-06 this node logged 150 `Dropping future-dated gossip` lines (125 health, 13 credit, 12 parts
lists), every one 32-33 s ahead, from 12:23:40Z to 13:25Z — exactly the hour `773a3e85`
(2.89.46.208) was connected (12:23:41 → 13:25:53, `TimedOut`). This node's clock was right to the
second (three HTTPS `Date` headers, `timedatectl`: synchronized), so that computer ran 33 s fast,
and every peer dropped everything it gossiped: its parts list was heard only in the catch-up sent
point to point at connect, never a change after.

**Why 30 s was too tight.** A standalone Windows PC sets its clock once a week by default
(`SpecialPollInterval` 604,800 s, Microsoft KB 3205089); a quartz clock off by 20-50 ppm drifts
12-30 s in that week, so an ordinary home computer reaches 30 s before its next sync. A WSL2 clock
falls behind after the host sleeps (a slow receiver drops everyone's gossip the same way).
**Prior art:** MIT Kerberos accepts 300 s of skew by default (`clockskew`); Bitcoin Core accepts a
block stamped up to 2 h ahead and reads its peers' clock offsets only to warn its owner
(`node/timeoffsets.cpp`; PR #28956 removed adjusting the clock by them).

**Why widening it here is safe, and why the others are not widened with it.** (Reviewed 11-06 by the
security reviewer: no exploitable path. Nothing reads a ping's or a parts list's stamp past this gate,
and the same kinds arriving over request-response were never timed at all, so the bound only ever
limited how long a captured gossip frame can be replayed by a third party: the author's stamp + 300 s,
longer only for an author whose own clock is ahead.) The three kinds are
each kept PER SENDER (a holder's own record, its own health and credit), so a message stamped ahead
can win no slot another sender holds — gotcha #73's squat needs a slot shared between senders — and
only a sender whose own clock is ahead gains replay life by it (an honest computer's message is
still dropped 300 s after it was stamped). No replay memory is sized by this window. The other timed
checks each guard something else: pool notices (`credit::ledger::CLOCK_SKEW_TOLERANCE_SECS`, 30 s,
signed replay window), nicknames (30 s, timestamp-wins per node), demand gossip (`GOSSIP_SKEW_MS`,
30 s, the cross-sender slot of gotcha #73) and relayed bodies (`relay_seal::RELAYED_SKEW_MS`, 60 s,
`RelayReplayGuard`, whose memory a wider window lengthens). Each is weighed on its own
(`docs/FUTURE_WORK.md` #416), never by raising one shared constant.

**The owner is told, from one reading no peer can move.** Beside each release check, `update::clock_ahead_now` reads the
`Date` of GitHub's answer about the caller's own request quota (`update::CLOCK_PATH`) against the request's MIDPOINT, and
skips an answer that took over 5 s (`update::clock_ahead_over_trip`, NTP's midpoint and long-delay discard — read at
arrival, a slow answer read a correct clock fast). **Only an answer no cache may keep is read** (`update::clock_ahead_of`:
`no-cache` or `no-store`, no `Age`; 2026-12-22, #674): it was read off the release list, which GitHub answers from a
cache for a minute or more under the old date and with no `Age` (against RFC 9111 § 4), so this node called its correct
clock 38-176 s fast at 44 starts and checks on 12-21 alone, and every owner's dashboard could. Measured in the same
seconds: the list 58.7 s behind, `/zen` 37.5, github.com 23.1, `/rate_limit` within 1.5 s ten times of ten and none of
the quota used; asking with `Cache-Control: no-cache`, as `htpdate` does, changes nothing. A clock
20 s or more off (`update::CLOCK_OFF_TELL_SECS`) puts `activity.clock_fast` / `activity.clock_slow`
on the dashboard, once each time the clock goes off (`update::clock_news`, `UpdateChecker::note_clock`).
20, not 30, so the owner hears before the 30 s checks above — and older releases' gossip gate — drop
anything. Bitcoin Core reads its outbound peers' median offset for the same warning
(`node/timeoffsets.cpp`; PR #28956 made it warn-only); peers' stamps here would need five connected
computers and could be moved by them. A node with update checks off reads nothing. Tests
`a_clock_off_githubs_is_read_from_the_date_header_and_told_once`,
`the_clock_is_never_read_from_an_answer_a_cache_may_have_kept`.

**Nicknames: one check of the stamp, in the type** (2026-11-06). The message loop checked a nickname
record at 30 s ahead in front of `NicknameRecordExt::verify`, which allows 5 min ahead and 24 h old —
two checks of one field (gotcha #1055), the tighter one hiding a fast computer's name from everyone.
`daemon::dispatch::take_nickname_gossip` asks only `verify`. Safe for the same reason as the gate:
the newest record wins PER computer, and two computers sharing a name are told apart by
`identity::nickname::display_name`'s suffix, so a stamp ahead outlasts only its own computer's later
records. Test `a_nickname_from_a_clock_a_minute_fast_is_taken_and_one_far_ahead_is_not`. The review
found the other half: a rename is sent ONCE, so one stamped earlier than the record peers hold (the
clock set back by a time sync, inside the window) was dropped everywhere, not delayed. A new record is
stamped after the computer's previous one — `NicknameRecordExt::new_signed`'s REQUIRED `after`, the
newest own stamp in memory or on disk; one past the 5 min orders nothing, every peer refused it —
libp2p's rule for routing records (RFC 0003: `seq` MUST increase; the clock MAY be it). Test
`a_rename_is_stamped_after_the_previous_record_even_when_the_clock_went_back`.

**A newcomer is sent our name** (2026-11-07, #417). The rename was gossiped once and `verify` refuses
a record past 24 h, so a computer connecting later never learned it — verified on three nodes (C
joining 60 s after the rename, past gossipsub's 50 s history): never on .276, in 5 s with the fix.
The identify catch-up sends `identity::nickname::own_record_for_a_newcomer`: the held record while
under 12 h, else one signed afresh after it (only the owner's key can extend a record — IPNS's
republish rule), persisted off the loop. The registry holds this computer's own record ONLY while its
name is shown — `SharedState::new` skips it for an anonymous owner — so the catch-up reads memory and
can never send a hidden name. `verify` checks the name too (`validate_nickname`): the signature is the
named computer's own, so it vouches for nothing it said about itself. ⚠ Testing it on two nodes proves
nothing: a rename with no gossip peer is buffered (`buffered_gossip`) and replayed to the first that
connects, so the old build passes too.

**What a change must keep.** Both bounds explicit and one-sided; a kind joins this gate only if it is
kept per sender; test `gossip_from_a_clock_a_minute_fast_is_heard_and_one_far_off_is_not` (33, 60
and 300 s ahead heard; 301 s ahead, an hour ahead and 301 s old dropped) fails at the old 30 s.

From the rules file (moved 2026-11-29):

`network::manager::events::gossip_out_of_time` gates timed gossip (health pings, parts lists, credit gossip): at most `GOSSIP_MAX_AGE_SECS` (300) old and `GOSSIP_AHEAD_SECS` (300) ahead — credit gossip the ledger's `CLOCK_SKEW_TOLERANCE_SECS` (30) — one-sided (gotcha #44). A kind joins the gate only if kept per sender; the other timed checks are weighed one by one (FUTURE_WORK #416) — never one shared constant raised for all. The owner is told at 20 s off GitHub's `Date` (+ `Age`) header (`update::note_clock`, `CLOCK_OFF_TELL_SECS`), never by peers' stamps. A nickname's stamp is checked ONLY by `NicknameRecordExt::verify` (5 min ahead, 24 h old); a new record is stamped after the previous one (`new_signed`'s REQUIRED `after`).

## A vision encoder is fetched by its own origin, and pinned (2026-11-07, #422)

Until #422 nothing fetched a vision encoder (`mmproj.gguf`, the part at `MMPROJ_SHARD_INDEX`):
#421 had deleted the one path, which fetched a whole file from HuggingFace by the name a PEER's
source gossip gave, sized by a peer's manifest. So a vision model read pictures only where someone
had placed the file by hand.

**Who fetches from HuggingFace.** Only this node's own HuggingFace download of the model — the
dashboard's part download (`api/admin_hf/shards.rs`, after the parts) and the download pass's
origin branch (`auto_manage/download.rs`, beside a part, asking `metered_hold`) — and only while no
computer connected here holds one, on its OWN word (`reason_not_to_fetch`: `part_has_a_holder_where`
+ `holder_standing`, #333's and #341's test). It first counted every holder record
(`mmproj_holders`): any key can announce the sentinel part and a DHT record names any key, so one
announcement — or a stale record of a holder long gone — kept the encoder off every computer
(pre-release review, 2026-11-07; test `only_a_connected_holders_own_claim_keeps_the_reader_unfetched`,
red with the old count). libp2p-kad takes a provider record only from the provider itself
(`behaviour.rs`, `provider.node_id != source`). A connected holder can still claim falsely; it is the
one pictures are sent to. A repository answered with nothing to fetch is not listed again for 6 h.

**Which file.** llama.cpp's `-hf` rule (`common/download.cpp::find_best_sibling`, keyword
`mmproj`, no tag): the model file's own folder or one above it, deepest first, then the closest
quantization width (`extract_quant_bits`), the first listed winning a tie — ported as
`best_encoder_for`. A rule over a listing agrees between nodes only while the listing does, so once
a pin exists a later origin takes the listed file whose SHA-256 is the pin's (`listed_with_sha256`)
and never chooses again. Only a projector type this build loads is fetched
(`vision::reads_projector_type`, the one answer `load_from_mmproj_gguf` builds by), read off the
file's header by range first.

**What it is held to.** HuggingFace's listing (`/api/models/<repo>?blobs=true`) gives each large
file's size and SHA-256 (`lfs.sha256`; `ggml-org/gemma-3-4b-it-GGUF`'s `mmproj-model-f16.gguf`:
851,251,104 bytes, `8c0fb064…`). The download is refused unless both match, so the bytes are the
repository's own and no peer vouches for them. Prior art: BitTorrent BEP 9 (metadata from a peer is
taken only once it hashes to the info-hash the user chose); Ollama's projector layer, named by its
sha256 digest and refused by `verifyBlob` when the pulled blob differs.

**The pin.** `ModelManifest::mmproj` = `{ size_bytes, hash (BLAKE3), sha256 }`. A manifest is
unsigned (transport-authenticated, then `judge_peer_manifest`; `manifest_hash` is self-referential
and leaves the pin out, like `context_length`), so the pin is trusted exactly as a part's hash is,
by the same rules (`manifest::keep_known_vision_encoder`, called in `register_manifest`): a known
pin is kept over none (an older node re-gossips a manifest without the field) and over a
contradicting one; this node's own fetch (`origin_verified` for the sentinel) outranks any gossiped
pin; a different build's is its own; one past `MAX_VISION_ENCODER_BYTES` (4 GiB: the largest real
file of a supported type is Gemma 3 27B's f32, 1,692,266,400 bytes) or empty is no pin. It travels
as `vision_encoder`, not `mmproj`: v0.3.276's download pass makes any `mmproj: Some` its top
candidate (5×) and then returns at once without fetching — a wasted pick every pass until it
updates — and it ignores an unknown key. `generate_manifest_from_header` keeps the pin in the copy
it saves, since a header names no encoder.

**A copy from a peer.** `manifest::expected_part` gives the sentinel's expected size and BLAKE3
from the pin, so the accept gate checks it like a part (`verify_shard`). With no pin it is
`P2pShardAcceptance::Refuse` — never `FetchFromOrigin` (a byte-range fetch means nothing for it),
never `AcceptUnchecked` (any GGUF a peer sent would become the model's image reader).

**Open (FUTURE_WORK #422 step 5):** nothing fetches a second copy from a holder.

From the rules file (moved 2026-11-29):

**A vision encoder is fetched only by its own origin, and pinned (#422):** `model::huggingface::vision_encoder::fetch_from_origin`, from this node's own HuggingFace downloads only (never a peer's manifest or gossip, #421); llama.cpp's file (`best_encoder_for`) or the pinned one by HuggingFace's listed SHA-256 (`listed_with_sha256`, never a name). The pin (`ModelManifest::mmproj`, wire `vision_encoder`: v0.3.276 acts on a `mmproj` key) is kept like a part's hash (`manifest::keep_known_vision_encoder`; `MAX_VISION_ENCODER_BYTES`); a peer's copy is checked (`manifest::expected_part`) or refused (`P2pShardAcceptance::Refuse`). → `docs/invariants/network.md` § "A vision encoder is fetched by its own origin, and pinned"

**Fetched for the first picture too (2026-12-23, #709).** On the real swarm nobody held a reader: only a node downloading the
model from HuggingFace took it along, and most parts come from peers. A picture sent to Gemma 3 4B was refused 2-9 s in, after
the plan, with one text for two causes ("does not read pictures" and "nobody has the part that does"). Now
`SharedState::picture_support` is the ONE answer — `Now`, `AfterAFetch`, `NoReader`, `TextOnly` — read by `/v1/models`
(`architecture.input_modalities`), the admin list (`pictures`), the dashboard and `router::picture_reader::settle`, which asks
before a plan is made. `AfterAFetch` needs a computer that fetches parts itself: automatic, online, no metered hold, the
model's upload known, 1 GiB of its storage room. It runs `fetch_from_origin` in a task of its own, so the file lands even if
the asker leaves, and holds the request at most 180 s (851 MB at 5 MB/s). A peer's word that it holds a reader counts only for
a model whose reader this build loads: releases before 0.3.359 announce any kind.

Three faults on the way there, each invisible because no picture had ever crossed:
- **The rows lost their header.** A picture read on another computer reached the model without the 8 bytes (rows, width) its
  reader needs, so every such request failed. The asker writes them (`vision::wire_payload`), from the answer's own two
  counts, so the wire does not change. Test `a_picture_read_on_another_computer_is_readable_by_the_model`.
- **A refusal was silent.** The holder logged why and answered nothing; the asker waited 120 s. It answers with no rows
  (`dispatch::vision::refuse`), and the asker tries the next connected holder.
- **A holder that had left was waited on** for the same 120 s: only connected ones are asked.

**A picture is waited for while its read moves (2026-12-24, #725).** A picture sent from the dashboard to Gemma 3 4B on a
volunteer's processor failed after exactly 120 s with "Try a shorter prompt", the line reading "Contacting the other computers…"
all the while. Which of two causes it was cannot be told afterwards: v0.3.358 refuses in silence (above), and an answer that came
after the limit was dropped without a line (`VisionEncodeResponse` with no waiter; it is a WARN now). Both are closed. A fixed limit
is a minimum speed for the reader's processor that nobody chose (`architecture.md` § Timeouts): Gemma 3's reader is 27 layers over
4,096 patches: 23 s on the project laptop's eight cores and 29 s on four of them (llama.cpp: 25 and 36 s), several times that on an
older processor. So the encoder tells every layer it finishes (`vision::LayersRead`, REQUIRED by `encode_images`), the
reader's computer reports them in the message a prompt's read already travels in (`PromptProgress`, to an asker that advertises it,
at most every 2 s: no new variant, no new feature bit), and the asker waits by the rule of a hand-off's first token
(`first_token_deadline_after`): 120 s of silence at first, then as long as the reports move, up to an hour. The chat line says
"Reading your picture — 40%", here and far away. A holder that declines or falls silent loses its claim until it announces the
reader again (`note_a_picture_went_unread`), the next holder is asked, and with none left this computer fetches the reader and
reads the picture itself (`picture_reader::fetch_it_here`) where it may: before, every later picture went to the same computers.
Tests `a_picture_is_waited_for_while_its_reader_says_it_moves`, `a_reader_reports_its_layers_and_not_each_one`.

**A picture is read once (2026-12-24, #730).** The OpenAI and Anthropic APIs keep no state, so a conversation sends its pictures
again with every question, and each was read again from the start: 23 s of eight cores for every follow-up, minutes on a volunteer's
older processor. Three faults in one place, `precompute_vision_embeddings`:
1. Nothing kept the rows. **`SharedState::pictures`** keeps them as a wire carries them (1.3 MB a picture for Gemma 3) under a hash
   of the model's id and the PIXELS, whoever read them, up to 64 MB and half an hour, the longest unused out first. llama.cpp's server,
   vLLM and SGLang key a picture the same way. Only the ASKING side keeps them: a picture can partly be made out from its rows, and
   a store shared between askers would tell one, by how fast it answers, what another had sent (vLLM salts its caches for that).
2. The request's pictures were read as ONE batch, and a computer without the reader refused two or more ("remote encoding only
   supports single images"). They are read one at a time, here or far away, and put together (`vision::joined_payloads`); the test
   `pictures_read_one_at_a_time_are_the_rows_of_all` holds that to the batch's rows.
3. A reader once loaded stayed until the program ended: 1.7 GB for Gemma 3's 851 MB of f16, on every computer that ever read one
   picture. It goes after `auto_manage.idle_unload_secs` without a picture, never while a read holds it. Two places loaded it, neither
   guarded against two pictures at once; **`SharedState::read_a_picture`** is the one road now. A computer without the memory for the
   reader and 1 GB beside it declines another computer's picture (`has_room_to_read_a_picture`), and the asker goes on to the next.

Rows from a peer are decoded and held to the model's width before they are kept: unusable ones would otherwise fail every later
question of the conversation, not one. Tests `a_pictures_rows_are_kept_and_its_reader_is_let_go`, `read_pictures_take_a_bounded_share_of_memory`.

## A block drafter's rows come back with the answer (2026-11-08, FUTURE_WORK #428 stage 3)

**Why.** A DFlash drafter guesses a block from the target's own hidden states at
a few layers (`target_layers`). On a split those layers run on other computers,
so their outputs have to reach the drafter. It runs beside the coordinator's
first segment (FUTURE_WORK #428 § "Stage 3 design": the n-gram loop chooses the
guesses there and the first segment's worker holds the token table), so the rows
travel BACK with each segment's answer.

**Prior art.** vLLM v1 relays EAGLE-3 / DFlash auxiliary hidden states between
pipeline ranks raw, one row per layer per position in the model's dtype
(`aux_hidden_states_{i}` in `IntermediateTensors`); SGLang drafts on the last
stage only and refuses DFlash under pipeline parallelism. Nobody shrinks the
rows; we send bf16, the precision the drafters are trained on (z-lab's
checkpoints are bf16).

**The wire.** `LayerForward::block_rows_wanted` (`0x14`) names the layers and the
most rows; it is the last forward trailer and bound into the AAD (a relay must
not change which rows come back or how many — `a_block_drafters_ask_is_sealed_and_survives_the_encrypted_frame`
fails with the binding removed). `LayerResult::block_rows` (`0x0B`) follows the
served time: layers, the first row's position, `[positions, layers × hidden]`
bf16. An older decoder reads everything before it and stops. A forward carries the
ask only to a peer advertising `features::SENDS_BLOCK_ROWS` (bit 39, in `ALL`):
an older peer would answer without rows and the drafter would wait on a gap.

**What a segment sends.** Only asked layers it runs; a forward's last
`most_rows` rows (a prompt piece asks only within `PROMPT_WINDOW` = 64 of the
prompt's end, `prompt_chunks::rows_of_the_end`: the drafter kept 92-98% of its
whole-prompt acceptance with 64); a check walked at the tail only the positions
it kept, so a refused guess's rows never reach the drafter. Intermediate
segments send every position of the check: the coordinator's worker narrows them
to the reply (`block_rows_for_the_drafter` takes, per layer, the newest piece from
each position up to `upto`).

**What the coordinator checks.** The numbers are a peer's: sizes that do not
divide into rows of the model's width, or rows that do not reach the reply
without a gap, are refused (`rows_whose_sizes_do_not_add_up_are_refused`), and a
refusal stops the drafter for the reply — never fails the reply. Rows of a layer
it did not ask for are never read.

**Held to what was asked, at both ends** (security review, 2026-11-08). The
review found the bound was the global `MOST_BLOCK_ROW_BYTES` where the rule is
"what was ASKED for", in three places:
- **the coordinator** kept any answer's rows (up to 64 MiB where 16 rows were
  asked), from any segment for any layer — so a peer could displace the rows of
  layers another segment runs. `BlockRowsAsk::note` now takes the answering
  segment and the rows its forward asked as REQUIRED arguments and drops rows of
  a layer the segment does not run or the reply did not ask, a layer named
  twice, or more rows than asked (`rows_a_segment_was_not_asked_for_are_dropped`);
  the drafter's first feed reaches back `PROMPT_WINDOW` rows, not
  `BLOCK_PROMPT_ROWS` (2,048 — 32× the catch-up a peer could make it run);
- **a serving segment's prompt pass in chunks** kept every chunk's rows of every
  asked layer to the pass's end — an 8K prompt on a 20-layer segment, ~2 GiB of f32 on
  a card, while only the last `most_rows` were ever sent; each chunk's rows are
  now folded to the ask as the pass goes (`Capture::kept_of` after every chunk;
  `a_chunked_prompt_pass_keeps_the_same_last_rows_as_the_whole_pass` crosses the
  fold);
- **a serving segment's check** captured every row (`last: usize::MAX`, a walking
  tail needs them all) and refused the result's size only after holding them —
  a 512-row check of a 40-layer, 8,192-wide segment held ~640 MiB it could not
  send. A check wider than the rows its ask allows now keeps none.
A card that ran out there would have pinned its model to the processor for up to
30 min (`CpuPins`), one forward from a peer at a time. Prior art: this repo's own
rule — `StreamReassembler`, `reply_stream_bound` — and vLLM, which sizes a
pipeline rank's auxiliary hidden states by the batch it scheduled.

**Chaining.** A chained hop forwards the activation onward and drops the ask, so
while a reply asks for rows (`PipelineExecutor::block_rows` is `Some`) the prompt
pass and every check return to the coordinator (`verify_may_chain`, the prompt
pass's chain condition and the check's own `may_chain`). The n-gram loop's checks
return here anyway; the prompt pass gives up chaining for one round trip a
segment.

**A drafter its worker refused is asked no rows** (2026-12-20, FUTURE_WORK #653). The worker
decides at a range's LOAD whether a block drafter sits beside it (`try_attach_block_drafter`:
`NoRoom`, `HeadWritesFaster`, …), but the coordinator learned it only at the reply's first draft
— after the prompt pass had asked every peer for the drafter's layers (64 rows each, ~10 KB a row
a layer at the 27B's 5,120) and a v0.3.355 peer asked for rows had skipped its recurrent prompt
save — and the block's slot went while its layers stayed in every later forward's ask to the
reply's end. On 2026-12-19 the 27B's drafter was refused so (2,270 MB against 1,851) on every
spawn. Now the worker's `WorkerMsg::CardBeside` carries the first range's `BlockDrafterState`
(sent at the load, beside its guessers' bytes), the pool keeps it on the live handle
(`ModelProcessPool::block_drafter_of_live_worker`), and `block_draft::block_refused` — a refusal
at a draft, or the live worker's word at load — decides both `SplitBlockDrafter::for_plan` and
each forward's ask (`BlockRowsAsk::wanted`, which takes the `SharedState` as a REQUIRED argument
and drops the block-only layers, `None` when nothing is left). Prior art: vLLM's model runner has
the target emit the EAGLE-3 drafter's auxiliary hidden states only once that drafter is loaded
(`set_aux_hidden_state_layers` in `load_model`). A/B `SWARMLLM_BLOCK_REFUSED_AT_LOAD=0` reads only
the refusal at a draft. Tests `a_block_drafter_its_worker_refused_at_load_is_asked_no_rows`,
`a_refusal_at_the_first_draft_narrows_the_replys_later_asks`.

**Tests.** `a_block_drafters_ask_survives_the_wire_and_a_malformed_one_is_refused`,
`a_block_drafters_ask_is_sealed_and_survives_the_encrypted_frame`,
`a_block_drafters_rows_ride_after_the_served_time`, and the worker's
`split_block_rows_tests` (which layers and rows a segment sends, how the drafter
joins them).

From the rules file (moved 2026-11-29):

A forward to a segment running a layer the block drafter reads carries `LayerForward::block_rows_wanted` (`0x14`, after every other trailer, AAD-bound: layers ≤ `MOST_BLOCK_ROW_LAYERS`, how many last rows at most), gated at the SENDER on `features::SENDS_BLOCK_ROWS` (bit 39); only `PipelineExecutor::block_rows_wanted_for` builds one. The answer's `LayerResult::block_rows` (`0x0B`, after `0x0A`) holds bf16 rows of only the asked layers the segment runs, bounded on read by `MOST_BLOCK_ROW_BYTES`; a cut-short, empty or over-bound trailer is refused, never read as absent. The coordinator holds each answer to what it asked of THAT segment (`BlockRowsAsk::note`, REQUIRED segment and rows) and again before the drafter reads it (`block_rows_for_the_drafter`; `PROMPT_WINDOW`). The serving side never holds more on its device than the ask allows; an onward hop drops the ask.

### And they come back packed to a coordinator that reads them so (2026-12-22, FUTURE_WORK #683)

A check's own rows have crossed at 5 bits a value since #652; the row a guess head (or a block drafter) reads came back
at 16. Read off the 27B's replies between this laptop `[0,21)` and Australia `[21,64)` on 2026-12-22 (320 checks, medians): the link's
part of a round 144 ms at one position and 198 at nine — 6 ms a position beside ~3 of the far end's computing — with 27 KB sent
and 65 KB brought back in a code round. So the row brought back was most of what a longer run of guesses cost.

**The rule**: `BlockRowsAsk::wanted` names `BlockRowsWanted::READS_PACKED` (`u32::MAX`, no layer any model has) among the layers it asks
of a PEER, where that model's rows may cross narrowed (`rows_may_rotate`, #672; `inference.activation_compression` on).
A segment that knows the mark answers with `block_draft::packed` rows — how many (`u32` LE), then `quant::rotated` at
`rotated_rows_bits` — and names the mark LAST among the answer's layers. The coordinator turns them back into the plain
bf16 rows as they are kept (`BlockRowsAsk::keep` → `unpacked_if_packed`), so nothing past it knows.

**No feature bit, on purpose**: one was left of 64. An older segment answers for the asked layers it RUNS
(`block_rows_here`), and runs no such layer, so it sends bf16 as ever; an older coordinator never names the mark, so is
never sent packed rows. Both trailers (`0x14`, `0x0B`) are unchanged on the wire, the ask bound into the AAD as before.

**What a change must keep**: the count, the width and the length are the peer's word — held to `most_rows` and to
`payload_len` before anything is sized; rows are packed by the segment's WORKER, off the daemon's threads; a row that is not
finite, or a width of no whole blocks, goes as bf16.

A/B `SWARMLLM_PACKED_GUESSER_ROWS=0` (the coordinator's). Test: `rows_that_crossed_packed_are_kept_as_they_were_built`.

## A hand-off's prompt read is reported while it runs (2026-11-12, FUTURE_WORK #430)

**Why.** A whole-model hand-off's first token waits for the peer to read the whole
prompt. The requester waited a fixed budget for it — 600 s, or twice a believed
floor where an earlier wait was MEASURED (`MeasuredRead`) — so a peer that reads
slower than that failed every such prompt, and the FIRST long prompt to a peer
never measured always waited the fixed 600 s: a minimum prompt speed nobody chose
(`architecture.md` § Timeouts, rule 1: prefer an inactivity timeout to a total
one). On the rig (B on ONE logical CPU, TinyLlama whole, A the header only) a
1,999-token prompt ran out at 600 s on the build before (`~/rig430/floor5/out-1112d`).

**Prior art.** llama.cpp's server streams `prompt_progress {total, cache,
processed, time_ms}` while it reads a prompt when the client asks
(`return_progress`, PR #15827; #18305 adds a 0% frame at the start) and pings a
silent stream every 30 s (`--sse-ping-interval`), its own timeout an hour; vLLM
sends SSE keep-alive comments while a request is queued or in prefill, because
proxies close a stream that sends no bytes; `reqwest`'s `read_timeout` is the
inactivity wait this repo already uses for downloads. What we take: the client
ASKS, the server reports how far it has read, and the client's wait is an
inactivity wait under a ceiling. What we do not: llama.cpp's frame names the
`cache` it held — fine for a server's own client, not for a peer whose cache other
people's requests fill (below).

**The wire.** `SwarmMessage::PromptProgress {request_id, processed, total}`, point
to point (never gossip, never relayed). The requester sets
`RemoteGenerateRequest::wants_prompt_progress` (`#[serde(default)]`, skipped when
false, so an older peer sees the request it always did) only for a WHOLE-model
hand-off to a peer advertising `features::PROMPT_PROGRESS` (bit 41, in `ALL`);
the serving peer reports only where the request asked AND the requester advertises
the bit (`dispatch::remote_generate`, `ProgressTargets::start`, at most 256 at once,
ended by a guard when the generate task ends). A/B `SWARMLLM_PROMPT_PROGRESS=0` on
the requester.

**Where the numbers come from.** The worker's SEQUENTIAL generate reads a prompt
in ONE forward inside `block_in_place`, holding the worker's only IPC writer, so
nothing could go out until the pass was over. The forward now tells the KV store
between its layers (`KvCacheStore::note_prompt_progress`, beside the cancel probe,
for forwards of ≥ 64 positions); `model_worker::PromptProgressOut` sends it as
`WorkerMsg::Progress` — the batched path's message — at most once a second, on a
second handle of the writer (`IpcWriter::second_handle`) that only exists while the
pass's window BORROWS the main one, so two writers never interleave frames
(`arch-worker-memory.md` § "A worker's stream has ONE writer at a time"). Sound
because `block_in_place` runs its closure outside the runtime context (tokio
1.54.1 `worker.rs:415`, `context::exit_runtime`), where `Handle::block_on` may
run. The daemon's progress forwarder turns a worker report into a frame at most
every 2 s and only once it moved (`ProgressTargets::frame_due`).

**A report is a share, never a position** (security review, 2026-11-12, LOW).
The first build sent `processed` as the absolute position read, which counts the
positions the peer's prompt cache restored before the pass began: its first frame
would tell the requester how much of its prompt's opening someone ELSE had sent
that computer — an exact cross-user prefix-cache probe, where the first token's
time is a noisy one. The worker now names where its pass began
(`WorkerMsg::Progress::from`, the sequential pass's `index_pos_start`, the batched
slot's `Slot::prompt_read_from`), and `frame_due` — the one builder of a frame —
sends the pass's own read in thousandths (`OUT_OF`): `(done − from) × 1000 /
(total − from)`, `total` always 1,000. Test `what_the_cache_held_is_never_reported`
(a cold and a half-cached pass report the same share), red with `from` taken as 0.
The owner's own progress display (`RequestTrace::set_progress`) keeps positions.

**The requester.** Dispatch's `PromptProgress` arm keeps a frame only over the
Direct transport, from an authenticated sender that is the attempt's
`expected_peer`, and only where it ADVANCES (`ProgressSeen::note`: the same total
as the first, `processed` rising, ≤ total). The first-token deadline becomes
`max(budget, min(last advance + silence, sent + 1 h))`
(`remote_generate::first_token_deadline_after`), the silence the larger of 120 s
and twice the longest gap between two advances — the reports come a layer apart
and a layer's time is the peer's; TCP sizes its retransmission timer from the round
trips it measured the same way (RFC 6298 § 2). A report never shortens a wait and
never prices anything; a peer that says nothing is waited for exactly as before.

**What a peer can do with it** (the same review). Hold an unmeasured hand-off up to
the hour's ceiling by reporting slow progress — about 6× the 600 s it could hold
before (LOW, accepted: the requester's reader can still leave at once, the wait is
watched for a cancel, and a peer that took the request could always answer
slowly; the ceiling is llama.cpp's own timeout). A retry to the same peer under the
same id gets no frames (its target is taken, `ProgressTargets::start` answers
`None`) and waits as before. Relay and gossip never carry the frame; a frame from
any other peer, or for another attempt, is dropped.

**Measured.** `~/rig430/rig_floor5.sh` (`out-on`, the build with the frames, before
the share and the gap rule): q2, 1,999 tokens to a peer never measured
(`measured_read=Unknown`, budget 600 s), drew 21 reports — one a layer of 22, the
first 40 s in at 90 positions, then every 39.4-40.3 s, none refused — and at 600 s
A logged `the peer is still reading the prompt` and waited on; the reply came at
898 s (200, 12 tokens). The build before ran the same prompt out at 600 s.
q3 (1,978 tokens, another opening) went out the same way — one wait that came
back is not believed until a second agrees, so still `Unknown`, 600 s — drew 21
reports 37.9-39.7 s apart and came back at 867 s. Both replies are the build
before's word for word (TinyLlama names Record 1 for both; the reports read the pass
between layers and change no arithmetic). Safety kit: 59 driver polls, 0 events.
On the final build (the share and the gap rule, `~/rig430/prog/final`, q1 + q2):
q2 again `Unknown` at 600 s, 21 reports from 45 to 954 thousandths (`total=1000`),
38.7-40.2 s apart; at 600 s A logged `longest_gap_s=40` and waited on; the reply
came at 885 s, the same words.

**A split led by a peer is reported too** (2026-11-12, #430's residual). A
requester holding none of a plan hands the whole request to the head of the split
(`HandOff::DelegatedSplit`), which drives the chain's prompt pass; its first token
waited the fixed budget, because only a whole hand-off asked for reports. The head
reads a long prompt in pieces through every machine at once (#171,
`pipeline::prompt_chunks`), and a piece the chain's LAST segment has answered has
been read by every layer — the one place that knows how far the whole chain has
read. So the requester now asks a delegate too, the head starts a target for it
under the requester's own id (`ProgressTargets::start_led`: the head runs the split
under a fresh `led_id`, and the frame must name the id the requester's sink is
keyed by), and each piece the last segment answers is reported through the same
`frame_due` (`PipelineExecutor::tell_the_requester_how_far`, the share of the pass from
`span.start`, at most every 2 s). **A target takes reports from ONE source**
(`ReadBy`, a REQUIRED argument of `frame_due`): the head's own segment runs on its
worker too, and its share of a piece says nothing of the machines after it — mixed
into the chain's reports it would have advanced first and stopped every chain
report behind it (`processed` must rise). A pass the head does not read in pieces
(under ~1,000 tokens, or one that keeps its prompt, #10) sends nothing, and an older
head ignores the flag (`#[serde(default)]`): the requester waits the fixed budget,
as before. Prior art: as above (llama.cpp `return_progress`); a pipeline's progress
is its last stage's completed micro-batches (GPipe's schedule), which is what the
head reads.

**A chain's pass that began past 0 is never reported** (its security review,
2026-11-12, MEDIUM). A split led here resumes where the split's prompt cache holds
the prompt's opening (#10: `resume_at`, believed by content chain, not by
requester) and `prompt_pass_in_pieces` cuts the rest from there in pieces of a
fixed, public size (512 tokens). Its share after k pieces is `k × 512 × 1000 /
(total − from)`; the requester knows `total` (it tokenized the same prompt), so the
first report solves for `from` — how much of its opening another conversation had
sent through this head, to the block: the cross-user probe the share was built to
close, reopened by the piece size. `frame_due` refuses a `ReadBy::Chain` report with
`from > 0` (one rule at the one builder, tested in
`a_led_split_is_reported_from_its_chain_under_the_requesters_id`). A worker's pass
moves layer by layer, a share of layers, unrelated to the token count, and keeps
its reports. A resumed pass reads only the new turn; unreported, its requester
waits the fixed budget. Accepted from the same review (both LOW): a head can hold a
delegating requester's wait to the hour's ceiling with advancing reports — as a
whole hand-off's peer can, and the head is the computer the requester chose to read
its prompt; and a re-plan on the head keeps the request's `led_id`, so the second
pass's reports stay muted until it passes the first one's mark (`processed` must
rise) — the wait never falls below the fixed budget meanwhile.

**Tests.** `a_hand_off_is_reported_to_its_requester_while_it_reads`,
`the_reports_are_bounded`, `what_the_cache_held_is_never_reported`,
`only_an_advancing_report_is_kept`,
`a_led_split_is_reported_from_its_chain_under_the_requesters_id` (`daemon::state::prompt_progress`);
`a_prompt_pass_reports_its_read_once_a_second_while_it_moves` (`model_worker`);
`a_moving_prompt_read_holds_the_first_token_wait_open_to_a_ceiling`
(`remote_generate`); `only_a_request_asking_for_prompt_progress_carries_the_field`
(types crate).

From the rules file (moved 2026-11-29):

The worker's IPC writer is the main loop's (`&mut IpcWriter`). **`IpcWriter::second_handle`** exists for ONE use: `model_worker::PromptProgressOut::open`, whose window (`ReadingPrompt`) BORROWS the writer so the prompt pass can send `WorkerMsg::Progress`. Two writers interleave frames. A forward reports through `KvCacheStore::note_prompt_progress`; a sink that is not open sends nothing.


## A hand-off's last frame says how its writer guessed (2026-11-14)

**Why.** A whole model handed to a peer is decoded THERE, and its speed is mostly
how many tokens each check keeps — whether the peer's block drafter was attached
(and if not, why: no file, no room beside one conversation, its guess head writes
faster), which guessers ran and what they kept. All of it was in the peer's own
log (`DIAG: local n-gram speculation complete`), which the requester never sees:
the 27B handed whole to the Australian computer (partly on its card) at ~6.4
tok/s (2026-11-14) could not be told apart
from "no drafter there", "drafter refused for room" or "guesses rejected" without
the peer's log. The user's rule (2026-11-13): a release ships what its real-network
tests need to be DIAGNOSED — peers' facts reach us only over the wire.

**What.** `GenerateUsage::how_guessed` (`HowGuessed`: the decode loop —
`GuessPath::{Speculated, Plain}` — the rounds, tokens written and guesses
kept, each guesser's `Guesser` counts, and `BlockDrafterState`, recorded where the
drafter is attached, `SplitModel::attach_block_drafter`). The worker sends it in
`WorkerMsg::GenerateDone` (the sequential loop from `LocalSpec::how_guessed`, the
batched loop as `Plain`), the pool hands it to the reply's token channel
(`StreamingTokenTx::note_how_guessed` — the slot pattern of the trace and the
prompt's verdict: `InferenceOutput` has two dozen builders and one reader wanted
this), and `dispatch::remote_generate::stream_reply_to_requester` puts it on the
last frame. The requester logs it once a reply
(`remote_generate::log_how_the_writer_guessed`, info).

**Rules.** Never WHY a reply was not guessed: the batched loop is taken while
another request decodes on the worker, so `Batched` would tell a peer when the
computer was busy, perhaps for its owner (#389 (a)) — it is told as `Plain`, as
log probabilities and a low payoff are. And `Speculated` only where a check RAN
(a guess kept or refused, `LocalSpec::how_guessed`): the speculating loop is
admitted only on an idle worker, so "speculating, checked nothing" would leak
the same fact from the other side (security review 2026-11-14, low). **What
remains, accepted:** `Speculated` itself tells the requester that no other
request was decoding on that worker when this one arrived, since the speculating
loop is admitted only then, and for a request the requester knows could be
guessed, `Plain` beside an attached drafter usually means the opposite (the
pre-release review of v0.3.287, 2026-11-14). The reply's pace carries the same
bit (a checked guess brings back several words a round, a batched step one),
and dropping the path or the counts would not remove it either: the record's
absence would say it. So the rule is narrower than "reveal nothing about
concurrent use": the record names no REASON a reply was not guessed, and no
field may narrow `Plain` further. SWIFT (off by default)
reads `Plain`. A record in a shape this build cannot read is `None`
(`how_guessed_or_none`, serde's `untagged` + `IgnoredAny`): the last frame ENDS
the reply, so it must decode. Counts and fixed words only — no text a peer wrote; an unknown word
decodes as `Unknown` (`#[serde(other)]`), never a failed frame. It is the peer's
word: logged, NEVER priced or used to choose. An optional JSON field an older
requester ignores (no `deny_unknown_fields` anywhere on the frame), so no feature
bit. A split led by a peer carries none (its tokens never pass the pool's
`generate`).

**Prior art.** llama.cpp's server returns `draft_n` / `draft_n_accepted` in a
reply's final timings (`tools/server/server-common.cpp`, `server_slot_stats::to_json`);
vLLM counts drafts and accepted tokens per engine (`vllm/v1/spec_decode/metrics.py`).
We take llama.cpp's per-reply shape on the final frame and add why a drafter is
absent, which neither reports.

**Tests.** `how_a_reply_was_guessed_is_additive_on_the_wire` (types crate: absent
when unknown, an older reader parses it, an unknown word is `Unknown`);
`a_reply_guessed_far_away_is_described_in_the_requesters_log` (`remote_generate`).


**The sibling (2026-12-03, #541).** The frame also carries a small sibling
model's share (`HowGuessed::sibling`) and its state (`sibling_drafter`:
attached, none held, no room, not this placement, failed to load) — how a
processor peer's whole-model replies tell us whether the small model it guesses
with found room (FUTURE_WORK #541 (c)). **Both ride only a `Speculated` frame**;
every plain frame says `unknown`. Only the lone-reply loop attaches a sibling,
so a state any plain frame told would say which loop ran. Two drafts leaked it:
the first read the reply's own attach (`unknown` from the batched loop beside a
known word from the lone one); the second kept the state on the model, which
the security review (2026-12-03, medium) showed is still written by the lone
loop alone — a requester keeps a fresh worker on the batched loop with a
logprobs request, and its next reply's `unknown` then says another request was
decoding. On a `Speculated` frame the word is that reply's own attach, and the
path already says the lone loop ran (the residual accepted above). Guard
`no_plain_frame_tells_the_siblings_state`.

**The load it waited for (2026-12-28, #424).** `HowGuessed::loaded` (`LoadTook`: the load's time, the part of it spent
reading). Why: the Mac in Italy took 14.7 s and 33.8 s to the first word of a 3B and a 4B against 0.8 s once
loaded, ~100 MB a second, and nothing said whether that was its disk, its memory or the packing. **The daemon says it, not
the worker** (`LoadRate::waited_for`, off `WorkerMsg::ModelLoadTimed`): every reply that was here before the load ended is told
of it, whoever began it, and no longer than it waited. The first draft told only the reply whose request began the load; one
that waited beside it would have read from the word's ABSENCE that another request was there first (#389 (a)). The second
draft named the megabytes read as well: 4,000 MB beside a time cut to a 30 ms wait says the same thing, so no size crosses
and the reading is cut in the time's proportion. It is asked at the reply's FIRST word: a load of other layers that ends
while the reply writes is nobody's wait. The time is the whole load, a block drafter's included (`whole_ms`); the rate this
node advertises keeps the weights' own span (`ms`, gotcha #1322). Logged only:
the price of a cold load stays `NodeCapability::model_load_ms_per_gib`. Prior art: Ollama's `load_duration` on each reply.
Tests: `a_reply_guessed_far_away_is_described_in_the_requesters_log`, and the pool's side beside `has_loaded`'s.
## Moved from arch-network.md (trimmed rule detail and field evidence)

Sentences cut from the rules file when it was shortened (2026-11-17); the rule itself stays there.

- **The network loop never waits for the disk.** Guards `the_cache_writer_keeps_the_newest_snapshot` (the cache writer keeps the newest snapshot) and `a_commit_does_not_hold_the_task_its_worker_just_woke`. 84 of 89 loop stalls were the model-header parse at a start (`refused_model` / `gguf_meta_for`), hence `refused_model_if_learned`; `TrustManager::decay_all` committed per peer inside `iter_mut`, holding a registry entry across the write. The log append is not a stall (measured 2026-10-20); `loop_stall::TimedNext` times libp2p's own work (2026-11-17).
- **A hand-off's prompt read is reported.** `daemon::state::prompt_progress::ProgressTargets` holds at most 256 targets; a fixed first-token wait was a minimum prompt speed nobody chose. A report is a share of the pass's own read because the positions a prompt cache held are other people's prompts' openings (`what_the_cache_held_is_never_reported`).
- **A stream of verifies.** `StreamRun::lateness` averages the last 16 arrival errors; `forward_streams::Order::stood_on` skips the stale line after a spare ran whatever the tail-skip switch says. Drafting a chunk with no confidence floor: +18% TH-AU without it held a round trip (`held_by`); a narrow tail was a new card graph late in a worker's life (10-59 s stalls, #883).
- **Gossip.** `HealthMonitor::catch_up_new_connections` runs at most one a second, the moment a peer's own capability arrives; a per-peer memory that outlived the connection left a restarted node blind to the swarm's models for up to 2 h, and waiting for the round left a computer that had just started answering "not found" for 30-240 s (2026-11-12). `RegionShardSummary` was a third of an idle node's gossip and read by nothing. 200 cached addresses were 26 peers, and the 100+ tier doubled every message's copies (#91 (1b)). A 565-part holder was invisible to the whole swarm for 6 h before `pieces_if_too_long`.
- **Network coordinates.** An orbit crossed a fixed 5 ms threshold on 16 of 18 broadcasts, so the capability's coordinate moves through `UpdateFilter`. The smoothed cost read 2.5-5 s on a 20 ms link through a first request, hence `round_trip_ms` for cost and the windowed minimum for distance.
- **Offline mode.** `protocol_traffic` is the known-answer test that builds the node's transport through `swarm_transport`; a dial site that did not ask was the leak.
- **A request reaches only the nodes its scope names.** Guard `a_requests_keep_instruction_is_never_replaced_by_none` (a path that writes `KeepAsked::Unasked` must be listed in `KEEP_UNASKED_IS_THE_ANSWER`).
- **A peer's question is weighed.** The first design's two HIGH findings were a wait keyed by the asker's request id and weighing under it: a request id is known to every machine on a route, so anything keyed or held by it is a peer's lever on a live request.

## A conversation served here is ended only by the computer that owns it (2026-11-28, #512)

**What it replaced.** The `CancelInference` arm checked only that its sender was authenticated, then
aborted the hand-off decoding for that request id, every forward of it running here, and told the
model process to drop its cache. Request ids are random UUIDs, so a stranger cannot name one — but
every computer of a chain sees the id on the wire, so a computer inside a chain could end another
computer's reply on a third, step after step (security review of 2026-11-28, read from the code:
`dispatch/mod.rs` the cancel arm, `process_pool::cancel_request`, `model_worker::release_caches_of_cancelled`).

**The rule.** The one legitimate cancel comes from the conversation's coordinator, sent straight
(`router::release_request_on_peers`), or a hand-off's originator. This node records, per conversation,
the coordinator its FIRST admitted forward names (`layer_forward::judged_as`: a chained forward's named
coordinator, else the sender) and a hand-off's originator (`stream_reply_to_requester`), in
`request_owners::RequestOwners` — 4,096 conversations, each 30 min past its last forward — and the
cancel arm honours a cancel only from that computer (`dispatch::cancel_is_the_owners`); any other is
logged and ignored. The first name stands; a later forward naming another coordinator does not move it —
the rule `hop_timings::HopHeld` already kept for a hop's own report (#427). A hand-off is recorded too,
so the originator's end-of-request release still drops the worker's cache after the decode ends (#238).

**No peer pushes out another's records** (the change's own security review, 2026-11-28). With one shared
bound and first-in-first-out eviction, a peer opening ~4,096 ids of its own evicted a live conversation's
record, then named itself owner by sending one forward. Each SENDER of forwards now holds at most 64
records (`MOST_A_SENDER`, the share `HopHeld` gives a peer), and a full table gives up the record seen
least recently — a decoding conversation's forwards keep its own fresh. A hand-off is noted again as its
reply ends, so its originator's release seconds later finds it however long the decode ran.

**What a change must keep.** Never act on a request id alone. A cancel for a conversation never admitted
here, or one forgotten, ends nothing: the worker's own idle eviction releases it.

**Still open** (FUTURE_WORK #512): a chain hop that names ITSELF as coordinator on the first forward a
later computer sees is recorded there as the owner — no different, unsigned, from a real coordinator; it
has already broken that reply, and keeps the cancel there for 30 min. And a forward naming the real coordinator can still clear or cut a
conversation's cache (sequence 0, `truncate_kv_to`) or skip a stream's turns from any computer of the
chain. Binding forwards to their first sender is wrong — an unchained re-run after a chain failure and a
failover legitimately send from a new computer — so it needs a destructive-forward rule or a
coordinator-signed chain. A conversation's predecessor can always poison its activations.

Prior art: WireGuard binds a session to the peer's static key; QUIC's connection ids belong to one
connection. Tests: `request_owners::tests::*`, `dispatch::cancel_owner_tests`.

From the rules file (moved 2026-11-29):

A `CancelInference` stops a hand-off, forwards or a cache here ONLY from the conversation's owner: the coordinator its FIRST admitted forward named (`layer_forward::judged_as`) or a hand-off's originator — `daemon::state::request_owners::RequestOwners` (written at forward admission and `stream_reply_to_requester`), asked through `dispatch::cancel_is_the_owners`. Never act on a request id alone: every computer of a chain sees it. Each sender of forwards holds at most `MOST_A_SENDER` (64) records, a full table gives up the least recently seen — never one shared first-in-first-out bound a peer can flood. A destructive FORWARD from another chain computer is still open (FUTURE_WORK #512).

## A picture another computer asks to have read is judged before it is opened (2026-12-24, FUTURE_WORK #733)

Found by the security review of #725 and #730, before a release carried them. The rules, each with its one place:

- **The size is read off the header first.** `vision::decode_picture` takes the most pixels allowed as an argument, refuses on the
  header's figures, and gives the decoder a memory limit besides. A PNG of one colour is a thousand times smaller than its pixels:
  20 million pixels fit in a file under 100 KB, and `image::load_from_memory` made them all before anyone compared a size. PIL does the
  same (`MAX_IMAGE_PIXELS`). The owner's own photo may be larger and is scaled down; the EXIF orientation is applied, as HuggingFace's
  `load_image` does, or a photo taken upright is read lying on its side.
- **What would refuse it is asked first**: the file's size, then whether this computer holds the reader at all
  (`has_a_picture_reader_here`), then room, and only then is it decoded. One other computer's picture is read at a time
  (`a_turn_for_another_computer`): each holds a reader's worth of memory.
- **A picture goes only where the prompt could go**: `SharedState::may_be_sent_a_picture` = the request's scope AND the trust a
  delegated prompt needs (`scheduler::peer_may_see_the_prompt`). "In reach" asks the same, so an untrusted claimant does not stop
  this computer from fetching the reader itself.
- **A report lengthens the wait, not for ever**: `MOST_READING_ELSEWHERE_TAKES` (15 min) over one picture, however many computers are
  asked and however they report (a cap for each let several made-up holders hold a question for hours); a total above 128 layers is no
  report, and each ask has an id of its own, so a late answer to an earlier ask is not taken for this one's.
- **Rows a peer computed cannot be checked**, so they end 30 minutes after they came however often they are asked for
  (`ReadBy::Another`), where rows read here are renewed by use; and there are at most `MOST_ROWS_A_PICTURE_TAKES`.

**Left**: rows are not dropped when a reply built on them fails (FUTURE_WORK #737).

### A picture's rows cross as bytes, and the picture within a message (2026-12-24, FUTURE_WORK #738)

**No picture read by another computer had ever come back.** `VisionEncodeResponse` went as JSON, which writes a byte as a number, 3.57
characters on average, and `build_json_frame` refuses a message past 4 MB: 256 rows of Gemma 3 4B are 1.31 MB as f16, 4.3 as JSON; 576 of
LLaVA's 4.7 and 16.8. The reader logged "completed, sending response", the codec failed the send, and the asker waited two minutes. Two
fixes of that wait (#709, #725) looked at its two ends and not at the wire between them; every unit test built the answer and read it
back without a frame. Found by the arithmetic of a security review of something else.

- The asker says in its request that it reads the rows as one payload (`takes_binary_rows`), and the reader answers
  `TENSOR_TAG_PICTURE_ROWS` in the frame every hidden state uses. An asker that does not say so is of an earlier release and is told "not
  read here" at once, the message every release reads: its rows could not arrive, and reading them took this computer's cores for nothing.
- A reader of an earlier release is not asked (`PICTURES_CROSS_SINCE` in `may_be_sent_a_picture`), and is no reader in reach either, so
  this computer fetches its own. By version and not by a feature bit, as `peer_runs_at_least` says: the question ends by itself.
- The payload comes in the frame that may hold 256 MB, from any peer: nothing of it is copied unless this computer waits for that answer
  from that peer, and never more than 16 MB (`decode_picture_rows`'s `waited_for`). Rows are kept as written again here, so a payload
  cannot carry megabytes beside the few it states (security review, 2026-12-24).
- `VisionEncodeResponse::busy` says "ask me about the next one": without it a holder that was only busy was struck off as a reader.
- The picture itself goes as JSON, so `vision::jpeg_for_the_wire` holds it to 1 MB: 1,344 pixels a side at first, half as much again as the
  largest reader looks at.
- Test `a_pictures_rows_cross_the_wire_whatever_the_model` writes the frame and reads it; two nodes: `n1224/two_pictures.sh` (memory).
  **A message with a new body is tested through the codec at its real size.**

### A prompt's picture travels in the forward's payload (2026-12-24, FUTURE_WORK #740)

**A model whose first part another computer holds was asked about a picture it was never shown.** `LayerForward::vision_embeddings` was
documented as "attached to the first forward", set by the coordinator, checked against the receiver's feature bit — and written by
neither binary encoder, while both decoders set `None`. Only a first segment on this computer ever read it, which is where every test and
every check had it. So a computer that holds none of a model, a newcomer's usual case, sent the text with a bare `<__media__>` in it.

- The rows go in FRONT of the prompt in the payload, behind a mark no text and no vocabulary's id begins with
  (`protocol::prompt_with_its_rows`). Not in a trailer: a trailer is authenticated and readable, the payload is sealed, and a relay
  carries both. Not a new field of the frame either: the seal's AAD is rebuilt by the receiver from the trailers it knows.
- Packed in `pipeline_stream::rows_as_read_by`, which the sender gate and the frame-by-frame send both ask; taken off once, where the
  dispatcher receives every forward (`take_the_rows_off_the_prompt`), before anything counts or reads the payload.
- `PipelineExecutor::may_hand_a_picture_to` asks the release (`SharedState::pictures_cross_to`) of the first segment and of its stand-in;
  an earlier one is barred from the request and the router plans again.
- The rows are capped at what a segment reads (`vision::MAX_VISION_EMBEDDING_BYTES`) and split off without a copy, since this runs before
  the sender's turn is asked; a payload that does not add up is ANSWERED (`refuse_forward`).
- A check of guesses or a tensor-parallel pass that brings pictures is refused in the worker (`pictures_need_a_plain_pass`): a picture's
  place is an id no embedding table has a row for, only `forward_multimodal` replaces it, and a card's gather does not check ids, which
  ends the worker for every request on it (security review, before release).
- Test `a_prompt_reaches_another_computer_with_its_pictures_rows`, whole and in frames. **A field of a wire type is on the wire when an
  encoder writes it: search the encoder for its name before trusting the field's own comment.**

## A split looks up only the parts no connected computer holds (2026-12-26, FUTURE_WORK #766)

**Rule.** `ModelRegistry::a_lookup_could_tell(part)` decides, in the one place a lookup is made (`manager::dht::handle_dht_provider_query`):
a part is looked up in the DHT where no connected computer holds it on its own word, or where this node's own count of its holders stopped
at `MAX_HOLDERS_PER_SHARD` (prune then reads the DHT's figure). Every other part is left alone.

**What it replaced.** Every split reply asked the DHT about every part of its model, before planning and again at each new plan. The answers
could change nothing about the reply: since #177 a plan reads holders on their own word only. In a swarm smaller than Kademlia's k (20) a
lookup asks EVERY node, and each answers with its whole peer list. Read once a second off the live node's own counters
(`~/swarmllm-gate/n1226/kad.py`, `by_protocol`, 7 peers), the start of one reply from Qwen3-30B-A3B (34 parts), 2026-12-25 20:31:49Z:

| second | lookup streams opened | received |
|---|---|---|
| 1 | 116 | 155 KB |
| 2 | 81 | 1,315 KB |
| 3 | 35 | 493 KB |
| 4 | 6 | 103 KB |

2.07 MB, about 295 KB out of each peer, while those same peers were being asked for the reply's first word. The lookups also dial whatever
they meet: 159 circuit dials were refused by libp2p's own limit in the two seconds after 20:29:08 ("Dropping in-flight connect request
because we are at capacity"), and ten connections were opened to computers already connected and closed at once.

**Prior art.** Bitswap asks its connected peers for a block and searches the DHT for providers only when none of them has it (Kubo,
`Internal.Bitswap.ProviderSearchDelay`, 1 s). BitTorrent asks a tracker or the DHT on an interval, never per piece.

**What a change must keep.** The two cases above: a download of a part nobody connected holds needs places to ask
(`places_to_ask`), and prune's count past the cap has no other source. Not covered: a part whose one connected holder may not be used (outside
the pool in private mode, or it sent bad bytes) while another is known only to the DHT; a holder that connects announces its parts itself. A/B `SWARMLLM_LOOK_UP_EVERY_PART=1`. Test
`only_a_part_no_connected_computer_holds_is_looked_up` (red under the switch).
