# Future Work

What is still wrong or unbuilt, and what was decided against. **Every entry here was
verified against the code on 2026-10-02** (v0.3.221-alpha), when this file was rebuilt from
the 1.2 MB, 16k-line document it had become — about 345 entries, of which roughly 150 had
long since shipped without their entries being updated.

## How to use this file

- **Numbers are stable.** An item keeps its `#NNN` for life; a new item takes the next free
  number (**next free: #842**; #505 was reserved for the carry ask, which shipped as #550, and is unused). Numbers
  below #165 come from the old triage index; #165 and
  up were given on 2026-10-02 to open items that had no number. Several old entries were
  merged into one — the entry says which numbers it absorbed, and § "Closed" lists every
  number that is no longer open, with where it went.
- **Read the entry's BODY before planning from it.** Its scope is a hypothesis (gotcha #654)
  and any line number in it drifts (#645). Trace a producer to its CONSUMER first.
- **History lives in [`FUTURE_WORK_ARCHIVE.md`](FUTURE_WORK_ARCHIVE.md)** — the old file word
  for word: measurements, rejected experiments and design reasoning. Each entry names where
  its history is ("archive row #N" — grep `^| N |`; or "archive § …"). The archive's
  statuses are frozen and often stale; **this file is authoritative**.
- **Closing an item**: move it to § "Closed" as ONE line (what closed it, in which version), delete
  its entry, and append whatever history is worth keeping to the archive's § "Closed after
  2026-10-02". Re-rank § "▶ PRIORITIES" if it was there — it is ONE list, rewritten in place.
- **An entry is its current state, not its history**: when a finding supersedes a paragraph,
  rewrite the paragraph and move the old text to the archive. The 47 longest entries were cut
  to **Now / Next / Keep** on 2026-12-21; their full bodies are in the archive's § "Entry
  bodies to 2026-12-21". Guard: `future_work_stays_a_ranked_list_not_a_history` (an entry at
  most 90 lines, a closed item a line, § PRIORITIES under 6,000 characters).
- **Deferring a sweep finding**: add an entry (or a line under § "Decided") with enough
  context that the closure is not a black hole, so later sweeps do not re-report it.
- Priority is **user-visible impact × how many users × whether it fails SILENTLY**, with new
  users first (their first hour decides whether they stay).

Each entry: a heading with its number and the problem as it stands today, a line
`priority · area · status — since · history`, then what remains (**Now:**), the next concrete
step (**Next:**) and what a planner must not lose (**Keep:** — measured numbers, dropped designs).
Status is **OPEN** (nothing material done) or **PARTIAL** (part shipped; the entry is the
residual).

## ▶ PRIORITIES — read this first

**Ranked 2026-12-25, read again at the v0.3.374 cut (2027-01-02).** ONE list, rewritten in place when the order changes; the text it replaces goes
to the archive's § "PRIORITIES as they stood". The order follows the user's standing directions: fast splits of the
models between (~14B, 27-35B, 70B) at 20-30 tok/s are THE aim, cards first, the load spread thin, new users first,
and a model-independent speed lever every night that reaches processors and the Mac.

**0. Field checks owed — no build; read the live node's log and its peers' reports first in any session.** An open
entry closes on a confirming read; a closed one is reopened only if the read contradicts it.
- **Owed from v0.3.374, first**: the packed rows to Australia, whose card works in splits again (#683); Qwen4 35B-A3B asked there (#836).
- **Owed from v0.3.373**: #836 (does Australia take Qwen4 35B-A3B, then the 27B?), the M4's long prompts in pieces of 512 (#1).
- **Owed from v0.3.372**: what the reported virtual machine's host gives back now (#793: `host_asked`, tens of seconds); `expert_banks` of a split's part (#366 (5)).
- **Owed from v0.3.370**: on somebody else's computer, a mixture beside a card (#366 (5): `a bank's step timed both ways`), a long question beside one (#829) and a chat's next turn (#830).
- **Owed from v0.3.369**: #827 on a Windows computer short of memory; a mixture
  beside a card on Linux (#663's log line, #824's `registered_mb`).
- **Owed from v0.3.367/.368**: #809 (a split's part back on the card), #808 (`near_sat_out`), #642 (3) (a part upload's loss).
- **Owed from v0.3.366**: a Mac or another ARM computer timed (#459, #424), #790's "saved prompts given back" in a log.
- **Owed from v0.3.365**: #794 (what a Mac offers), #792 (its line on a slow peer), #791 (do requests
  gather on the upload that runs?).
- **Owed from v0.3.363**: #772 on real links (gpt-oss-20b, Ornith 1.5 9B, Qwen3 8B in halves; `end_guesser` in the fleet report),
  #786 (`whose_round`), #783 (`far_rested`), Llama 3.1 8B whole on an 8 GB card (`lends=true`).
- **Owed from v0.3.360**: #751 (learned guesses from ITS end: any split with no helper here), #753 (Gemma, gpt-oss-20b in trees), #757
  (whole replies of a Gemma 4 split), #755 (a split's first reply after typing), #756/#758 (an asker without a card), #461 (3) (a far card that was full
  when a model loaded takes it back).
- **Owed from v0.3.359**: #725/#738/#740/#741 and #115 (4) (a picture read, answered and led by OTHER computers: only our rigs have shown it),
  #720, #711 on a real newcomer's first screen, #748 with a volunteer's jobs in it; the rest of its list is in the archive.
- **Owed from v0.3.358**: #669 (one popular model a day taken there), #672 (a real Gemma 4 split, every computer updated), #671 (a 70B still
  loaded two minutes after a reply); `examples/fleet_report.py` shows no part that went round (#682, #666, #687, #688, #691, #697).
- Older, still unread: #642's rounds while a computer serves parts, #517 (D)/(E) on a real newcomer's log, #541 (a sibling beside a
  hand-off), #490, #453 (a widening gate arm), #557 (the Intel Mac, offline since 12-07), #660, #637's tail, #656, #658.

**0b. Now:** **#790** — several chats at once on one card: everybody's guesses are checked in ONE pass (mostly 5-30% more).
Left: a 9B at 1, 2, 4 and 8 chats on a 12 GB card.

**1. Split speed of the models between** (the aim). To build next:
1. **#762** — a line that LOSES packets was read as full: built, as fast as a clean one on the rig. Left: a real one that loses 5% or more.
2. **#772** (→ #428, #437, #436) — a block drafter where a split ends: built, gpt-oss-20b over two computers 140 ms apart from 6.0 / 5.4 to 10.5 / 9.5 tok/s on the rig. Left: the real links, the
   near layers' share (~7% more words), more models. Apart from it, the 30B's flow test: prose ≥ 15 or code ≥ 25 tok/s in some arm, else drop it.
3. **#745** — Gemma 4's own helper at a split's last segment: 1.5-2.4x on the rig, 1.3-1.9x where that computer has no card; its file is fetched there.
   Left: the real link, the 26B.
4. **#461**'s other half — a mixture model's experts on the processor beside a card (Australia ran 22 of 24 layers of the 26B that way): built,
   prose +50% here; its guess rounds sized by its slots since 12-31; left: see it there.
5. **#836** (→ #669) — the two most run models of all (Qwen4 35B-A3B, Qwen3.8 27B) were refused while the largest card kept
   smaller ones: built, left: read it on the fleet.
6. **#637** — holdings fragment across far machines: the cluster count stays open.
7. **#577** — the 70B's first plan leaves a slice loaded that every later plan needs: field check of (a), then (b).
8. **#427** — re-read the tier table on this release; fix by the tier a fix makes usable (27-35B, then the 70B).

**2. Agents' long conversations** (OpenClaw, Claude Code: 6-40K-token turns, served mostly by processors): #639's
split room plan, #609 processor attention at depth, #606's ARM residual, #10, #337. A split's tail only ASKS for JSON (#336).

**3. Placement that lets the models between run:** #506 (rebalance a settled run), #540 (regional chains; waits on
storage room), #638 (its residual: a card takes a quiet model's run back), #633.

**4. First hour:** #517 (a new computer's first parts come from one peer), #711's residual (the
model picker), #422 (a picture reader reaches a second computer only by hand), #578 (the dashboard's logs).

**5. Reliability:** #367 (card pool fragmentation: the field read on a native-Linux RTX 3060 first), #617's residual,
#440 (C) (macOS thermal state), #434.

**6. Reach:** **#788** (Qwen4 35B-A3B is on for everyone; left: its speed), #1 Apple Silicon (the longest prompts on the graphics), #326 (cards newer than the release), #390 (families people
run), #228 / #425 / #431 (Qwen 3.5 guessing).

**Watch — nothing to build until it recurs:** #217, #220, #90, #49. Everything else is ranked by its own `P` line.

## Open items

### Wrong answers and the one-upload-per-model rule

#### #589 — A node that cannot fetch a model's header renders its prompt without the model's template (gpt-oss harmony leaks)
`P3` · api / network · **PARTIAL** — 2026-12-12 (field report, residual of #580; both halves fixed 2026-12-13 — open: the report)

**Fixed 2026-12-13 — a header on a slow link never arrived.** Since #580 every read of a missing header (the count
before the plan, the geometry, the render, the decoder) went through `SharedState::model_header_here`, which CUT the
fetch at `GEOMETRY_PROBE_BUDGET` (8 s total, sized for ~1 MB/s against a 6-9 MB header) and held the model off for
`GEOMETRY_PROBE_COOLDOWN` (10 min) at `debug`: on a slower link — a LAN/Tailscale bridge — the header never landed
and every prompt was rendered from the model's name. The fetch now runs in a task of its own, bounded by the
download's inactivity timeout; a caller waits for it until the budget past its START (one wait for a request's
several reads) and goes on without it, and only a FAILED fetch is held off — at `warn`, naming the model and why.
Which of the two halves the tester's node hit is not known (its log was at `info`); a node that holds no source
still renders from the name, now said out loud. Test `a_header_fetch_outrunning_a_callers_wait_goes_on_for_the_next`.
Prior art: Go's `singleflight.DoChan` (a caller leaves on its timer, the shared call finishes for the next).

**Fixed 2026-12-13 — a node that cannot reach HuggingFace at all.** A tester's node (internet through a
LAN/Tailscale bridge, 7 peers) asked `gpt-oss-20b-q4-k-m` on v0.3.341: `reasoning_content` empty, `content` the
analysis followed by `<|start|>assistant<|channel|>final <|constrain|>4`, `thinking: null` in `/api/admin/models` —
no header on disk. `fetch_model_header` asks only HuggingFace, for an upload `hf_sources` names; a node that heard
of the model from peers, or cannot reach huggingface.co, rendered every prompt from the model's name, and a node
holding parts loaded NONE of them (the loader reads every segment by the header). The manifest now names the
header's size and BLAKE3 (`ModelManifest::header`, outside `manifest_hash`), pinned by every node that verified the
upload on HuggingFace (`ModelRegistry::pin_origin_header`); the node asks a computer holding any part
(`SharedState::fetch_model_header_from_peers`, beside HuggingFace after 6 s, and before a load:
`header_for_a_load`) and keeps the header only once the whole matches (`ModelRegistry::header_digest`) — as
trusted as the part hashes from the same manifest. A node with no digest asks those holders for their manifest
(`ManifestPull`): gossip never repeats a manifest whose hash did not change. Gated at the SENDER on
`features::SERVES_MODEL_HEADER`; wire tag
`0x07`. The tensor-table check still runs at every load (`first_header_disagreement`). Evidence:
`docs/invariants/network.md` § "One upload per model id" (the #589 paragraph). Tests
`a_peers_header_is_kept_only_when_it_matches_the_digest`, `a_header_is_served_only_where_it_matches_the_digest`,
`a_header_digest_goes_unknown_to_known_and_this_nodes_own_outranks_a_peers`,
`a_header_frame_shaped_wrong_is_refused_unread`.
Prior art: BitTorrent BEP 9 (`ut_metadata`: metadata fetched from peers in pieces, the whole checked against the
info-hash); none of llama.cpp / vLLM / Petals fetches a header from a peer. A proof against part 0's hash was built
first and dropped — no part holds the header (the invariants paragraph says why); `ensure_gguf_header` now falls
through to `source_path` when part 0 does not begin with one.

**Report (on main 2026-12-13)**: the diagnostics report's models list marks a model with parts here and no header
("no header here: its parts do not load"). **Open:** a model with no HuggingFace upload (a local file) carries no
digest, so its header is not served.

#### #217 — A node can keep parts the checked holders disagree with until it restarts
`P2` · heal · **WATCH — nothing to build until it recurs** — 2026-10-04 (re-read 2026-10-15) · P0 → P2 2026-12-21 (re-ranked) · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #217; archive § "Closed after 2026-10-02" -> "P0-2"

**Now:** A tester's node (`e561df35`, LXC, 30 GB disk, #142) held parts of Llama-3.1-8B and GLM-4 that were not the
upload's for 3 h (02:39-05:39 on 10-04), and on 10-04 09:01 a replacement arrived wrong twice. Fixed in v0.3.225: the
HuggingFace download hashes as bytes arrive, syncs and reads back; `SharedState::accept_origin_part` keeps a download
only when a checked holder or an earlier download corroborates it; the heal's exemption covers only a part the
upload's bytes settled; `swarmllm diagnostics` prints `-- copy repair --` (`heal_verdicts`, `heal_pass_times`). No
recurrence since 10-04: on the v0.3.239 fleet every model read `peers_other_build` 0 (10-14, 10-15), since #270
(v0.3.238).

**Next:** Nothing until a recurrence's `-- copy repair --` names the state. The one buildable piece is the accepted
cost: persist `models.uncorroborated_origin_parts` beside `origin_verified` (after a restart a part kept that way
loses its exemption and is downloaded twice more per restart while holders disagree; bounded, never a loop in one
run).

**Keep:**
- The 02:39-05:39 case (parts announced as an OLD manifest's exact hashes for 3 h, never re-fetched) is NOT explained
  by the fix; suspects: `CheckedParts::from_origin`, `CheckedParts::by_model`, a stale
  `active_traces`/`serving_models`.
- The rig (`outvoted_rig.sh`, `HFLESS=none DAMAGE=tail`) heals in 167 s, so the shape alone does not hold a part.

#### #246 — A node near its storage limit fetched back a part prune had just deleted, once in six runs
`P3` · heal · **OPEN** — 2026-10-09 · history: the v0.3.232 gate, step 12t

> **2026-11-14: seen in the field — #452 defect 3.** The Proxmox box gave back 70B shard 72 three
> times in 8 days for room a 122B part never used, fetching it back between (holders 2 → 1 → 0).
> The room path's fix (all or nothing, and room freed kept for the part that asked) is #452's.

`gate232_resume.sh` 12t (`prune_loop_inner.sh`: A at 87% of its storage budget, B and C holding
every part, a request a minute): the .232 artifact deleted the middle part, fetched it back
(14:55:15 and 14:56:12 UTC, 57 s apart) and deleted it again — 3 deletions, 2 fetches in 600 s —
while .231 in the same run did 1/0. Four alternated re-runs (`r12t_ab.sh`: .231, .232, .231, .232)
were all 1/0, and every gate since .228 was 1/0 on both binaries: not the release, an input that
flips. Between the refusals (12, each `pressure_after=0.87`, holders 2) the download pass let the
part through twice, so one rule of `would_shed_copy` read differently for that pass; prune shed
it 18-28 s later on the same pressure. Not pressure (both readings logged alike), not a user lock
(`locked_shards` is user-set) and not the carry check (a processor node advertises its configured
RAM cap, not live headroom). Candidate: `would_eliminate_region`'s fallback when no region is
known — "fewer than two other holders answered a ping under 200 ms" — reads `PeerInfo::latency_ms`,
a single health-ping COST sample measured through the dispatcher, not a distance
(`arch-network.md`: a reader meaning distance goes through `physical_rtt_ms`). One slow pong keeps
the copy for one pass. **The log now names the rule** (`copy_kept_because`, "DIAG: a part prune
would keep once it landed — fetching it", and the fallback's pings): read it on the next
occurrence before changing the rule.
**2026-12-16: the fallback reads the least round trip of the window** (`network_coord_samples` →
`LatencyFilter::min`, through `physical_rtt_ms`), not the last ping — the rule every distance
reader follows (`arch-network.md`), whatever caused this flip; a holder with no window is far, as
an unpinged one was. Test `a_regionless_node_reads_a_holders_nearness_from_its_least_round_trip`.
Still OPEN: the flip was never shown to come from that input; its log line is now "DIAG: no region
known — fewer than two other holders are within 200 ms (least round trip)" with each holder's least.

#### #313 — A greedy reply on a CARD is not the same with the prompt cache on as off
`P3` · correctness · **OPEN** — 2026-10-19 · history: #179 (the processor half, closed)

#179 found why a `temperature: 0` reply changed after its first run: a prompt-cache hit runs the
last prompt token as a decode step, and the decode kernel summed a row differently from the
prompt kernel. On the processor both now share one arithmetic (`inference::attn_rows`). On a
card they still do not: a decode step is `decode_attn`'s CUDA kernel (`decode_attn::chunk_for`,
a chunk that follows the cache length), a prompt pass is `layers::matmul_attention` (cuBLAS
products and a separate softmax), so a hit can still change a card's reply. The fix has
SGLang's shape — the same split-KV of absolute position in BOTH card paths, which means a card
prompt kernel that reads a row's keys in the decode kernel's chunks. #309's chunk (16/32/64) can
stay if it remains a function of the ROW's visible length, the same function in both paths; a
row's cache length at decode is its visible length at prompt time. Measure as #179 was, on a CUDA build:
one isolated node, the same request four times with the cache on, restarted between two rounds,
the replies' md5s compared; and `examples/logits_reference_probe.rs` with
`LOGITS_PROBE_DECODE` 2 vs 3. Until then: on a card, generated text cannot compare two code
paths across a cache hit.

#### #363 — A held part a little off an adopted manifest's size is set aside, not kept as disputed
`P3` · wrong-answers · **OPEN** — 2026-10-27 · history: the v0.3.258 pre-release review (note 1)

Since #334 (1) the rescan (`auto_manage/scan.rs`) treats a part on disk that is not EXACTLY the
manifest's size as not whole and moves it aside (`quarantine_shard_if_size_mismatch` →
`.bin.mismatched`, deleted after 24 h by `sweep_expired_quarantine`, at once over budget). Before,
a part within a tenth of the size went on to the hash check, where `ModelRegistry::mismatch_policy`
KEEPS bytes condemned only by a hash the publisher never backed (`OnMismatch::KeepBytes` →
disputed, announced under the bytes' own build tag); a part a tenth or more off was already set
aside, so the protection never covered size fully. Where it bites: a node with NO origin
knowledge adopts a peer's manifest of a slightly different build (`register_manifest`: "with no
origin knowledge we … adopt as before"), whose parts differ by a few percent — its own copy is now
deleted within a day and the build its manifest names fetched, where before it was kept as
disputed. Not seen in the field; the reviewer could not construct a case that loses the swarm's
only copy of a build. The trade-off a fix must keep: a part cut short (a crashed copy, gotcha
#448's ~1 GB of truncated transfers) must still be set aside and repaired, never kept under its
name for ever. Shape: route a size mismatch through `mismatch_policy` too — `Quarantine` when the
manifest's hash is origin-backed, else hash the bytes and keep them as disputed only if they
match a build some holder or origin names; a truncated file matches none. Verify with a rig that
plants another build's manifest on a peer-only node.

### Reliability and failover

#### #610 — A split handed to a head that cannot run it waits up to 14 minutes in silence
`P3` · reliability / the models between · **FIXED 2026-12-15** (reproduced end to end: 369.6 s → 7.6 s with a reply; left: (3), a head that is really loading says nothing until its first piece) — 2026-12-15 · related: #572, #483 (b), #464, #430

**Measured 2026-12-15 18:34-18:41Z** (the live node, v0.3.346 on all 8 peers): Qwen3.6-35B-A3B — routable again
(#572's holes are gone; the preview chains US → AU → US → IT → TH) — asked once, "Name three primary colours". No
route fit the peers' advertised memory, so the planner took the ceiling rung ("routing up to what each could ever
hold; a peer may refuse and the request will re-plan") and chose US `6871fc97` [0..12) → IT Mac [12..38) → TH Proxmox
[38..40), none of it here — so the split was DELEGATED to its head, the US computer: a 4-core cloud VM advertising
`ram_available_mb` 141 and `ram_model_budget_mb` 0, nothing of ours resident, reached only through a relay (the IT
Mac). The wait was budgeted `first_token_budget_s=849` (120 s + 0.5 s a token, then 240 s for each of three cold
segments, `LoadAllowance::for_segments`; the base's 600 s cap does not bound the sum). Nothing came back in 7 minutes
— no acknowledgement line, no `PromptProgress`, no refusal; the US computer reported no worker started or ended, and
our Proxmox node (the chain's last segment) logged nothing of the request — until the HTTP client gave up.
**What the code does** (read 2026-12-15): (1) a send to a peer reachable only through a relay goes by
`try_relay_send`, which records it without its delivery id (`relay.rs`, `PendingRrSend::new("relayed")`), so the
`RR_ACK_TIMEOUT_SECS` sweep — the fast-fail every streaming send must have (`arch-network.md` § "ACK-Timeout
Fast-Fail") — never covers a relayed hand-off, and even with one the relay answers on receipt, not the target; (2) a
head accepts a delegated split after admission checks that read no memory (`dispatch` → `handle_delegated_split`:
`can_lead_a_split` reads which parts are on its DISK), so "a peer may refuse" happens only if its own router or
loader fails, and it sends nothing while it loads or plans; (3) the asker has no signal that tells a head that is
loading from one that is lost — `PromptProgress` comes only after a chain piece is answered.
**Done 2026-12-15 — (1) and the dropped hand-off**: an ACK is the TARGET's. `handle_relayed_envelope` returns
`relay::RelayHop` — a relay holds the hop until its target acknowledges (`PendingRrSend::answer_upstream`) and leaves it
unanswered when it cannot carry it on, so the sender's send fails at once; a target whose dispatcher refuses a hand-off,
relayed or direct, leaves it unanswered too; and a relayed send carries the caller's delivery id with one ACK deadline
per hop; one a relay would not carry goes once through another, the dead route forgotten (security review), or —
with none — over the circuit the sender holds to the target, as a send with no relay path always did. A
hand-off lost on the way now fails in seconds (`RR_ACK_TIMEOUT_SECS` per hop, or at once), and the asker falls back to
the plan it holds (`try_delegated_split`). Nothing new on the wire. **The head with no room is not the silence**
(`split_rig.sh remote`, `MEM_B=3G BALLOON_B=2400 C_MEETS_B=1`, v0.3.346, Llama-3.2-3B): A planned B [0..12) at the
ceiling rung and handed it the split; B's router refused in 0.28 s ("needs about 1382 MB"), A coordinated the plan
itself, B refused its forward, and the reply was a 503 "Not enough memory in the swarm" at 20.8 s — the rest A's own
start-up wait (#575, a rig node minutes old); the next ask, the decline remembered, 1.7 s. Evidence:
`docs/invariants/network.md`
§ "ACK-Timeout Fast-Fail for rr Sends" (**A relayed send too**). Prior art: circuit relay v2's HOP `STATUS:OK` follows
the destination's STOP OK. **Not the mixture of experts either** (read 2026-12-15): a processor head prices an MoE
range at EVERY expert's bytes (`auto_manage/vram.rs`, `a_moe_model_is_charged_for_every_expert`; the active-experts
discount was removed 2026-09-25) and the loader copies every tensor off the map, so a 35B-A3B range on 141 MB is
refused up front like the dense one — the relay hop is the one cause left standing. Handing the LEAD to a peer the
ceiling rung only hopes has room costs one refusal (0.28 s, measured above) and is remembered per head and model, so
it stays. **Reproduced and verified end to end 2026-12-15 20:46-20:59Z** (`examples/relay_rig.sh`, TinyLlama on the
processor, the
live node untouched): A and B on networks of their own; A reaches B by a CIRCUIT through R1, which carries no envelopes
(`relay_forwarding_auto` only); the one envelope relay, R2, reaches A but not B — the shape the field case needs, since
an asker holding no connection to a holder never plans it at all ("Insufficient network capacity"), and with one relay
for both the circuit and the envelopes, turning that relay off cuts the circuit and v0.3.346 hears of it from the
disconnect (5.0 s). One whole-model hand-off each: **v0.3.346 — 503 after 369.6 s**, "timed out waiting for token
(first=true)": R2 could not carry it on (twice) and had acknowledged it — the field's silence; **main `7236c511b` — 503
in 8.1 s**, "peer never acknowledged": R2 left the hop unanswered, the caller heard at once, but failed and charged B;
**with the circuit fallback — 200 in 7.6 s**, R2 unanswered, "sent it over the connection we hold" once, B replied.
**Left (P3)**: (3) — a head that has taken the hand-off and is really loading a large model sends nothing until its
first chain piece (`PromptProgress`), so an asker waits its budget, rightly, without knowing why. Prior art to read
first: Petals' client (a server's `throughput`/`cache` announcements gate routing, and
`sequence_manager` bans a server that times out), libp2p circuit-relay v2's per-hop STOP acknowledgement. **Weighed
2026-12-15, not built:** this node's `node.log`
(10-31 → 12-16) holds ONE first-token timeout (`timed out waiting for token (first=true)`, 11-08, at the old 600 s
budget #430 replaced), so a loading head outliving its load allowance has not been seen here; it would ride
`PromptProgress` (it only lengthens a wait) from the worker's layer loop. Taken up only on a field report of it.
**The v0.3.347 review's open item (a) — FIXED on main 2026-12-16:** "a relay that left the hop unanswered forwarded
nothing" did not hold for one whose onward hop ended after the target took the message (its ACK past the relay's
180 s hold, or a dropped connection), so the resend could run the reply twice under one id and the requester's
reassembler could splice the two. The target now leaves a repeat of the same (id, sender, message digest) to the run
answering it (`dispatch::hand_offs_running`, before every gate; never refused); a continuation under the id still
runs. Code trace, not reproduced on a rig (the race needs a late ACK). Prior art: the idempotent receiver, Stripe's
idempotency keys. Evidence: `docs/invariants/network.md` § "ACK-Timeout Fast-Fail for rr Sends".

#### #440 — A node's work can drive the computer it runs on into a thermal lock-up, and nothing watches the card
`P1` · reliability · **PARTIAL** (stages A, B and D done; C open) — 2026-11-11 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #440; gotcha #1081 (the lock-up); archive § "Thermal throttling had no measurable effect" (2026-08-10)

**Now:** The heat guard (`daemon::host_heat`) is built: one hold with a cause (`HeatCause`) from the card
(temperature, driver clock cuts, a stuck `nvidia-smi`) and the processor (Linux hwmon; Windows PDH zone, stage B; WSL2
via one long-lived `powershell.exe`, stage D, 2026-11-18, seen on v0.3.300). While held: peers' new work is refused
(`PeerWorkHold`, `ForwardRefused::Cooling`), their running work stops after ~4 min of heat or at once on a stuck
driver, the owner's own work is paced (`inference::pace`, tested half speed at ~67 W on the card), and a toast +
`heat:` diagnostics line show in 21 languages. Known gaps: a NEW tensor-parallel prompt pass is admitted during the
soft phase; a desktop card held at its target by its fan curve will cycle hold/resume (calibrated on one laptop card
only); a paced step's pause is inside its forward, so speed figures read slow while held.

**Next:** (C) macOS `thermalState`. Before changing the card line, read a desktop peer's `heat:` diagnostics line.

**Keep:**
- Tests stay unhindered: `SWARMLLM_HEAT_GUARD=0` in every script that starts test nodes (NOT in the safety kit);
  faults `SWARMLLM_FAULT_HOST_HEAT=card|protecting|processor|driver|cool|file:<path>`; pace A/B
  `SWARMLLM_PACE_PAUSE_FROM_MS`.
- Thresholds: card at target 120 s / hardware protection at once; processor >= 93 C for 5 min; resume 7 C under target
  or <= 88 C after 60 s; replayed over 313 h of this laptop's zone = 14 holds, 2.4 h (`examples/heat_rule_replay.py`).
- Prior art: BOINC duty cycling, miner stop/start temperatures, Kubernetes node-pressure eviction; rule in
  `arch-network.md`.
- Not paced: idle-time work (graph recording, refits) and the old `inference.model_path` setting; a guess head's
  work-ahead does not run while paced.

#### #167 — A speculative split decode has no mid-reply failover
`P2` · reliability · **PARTIAL** — 2026-08-25 · history: archive § "Speculative distributed decode has no failover", archive row #149 item (d)

Guessing ahead is on by default for splits, and every speculative loop fails as a unit:
`pipeline/ngram_only_spec.rs` calls `forward_verify_through_segments(...).await?` bare, and a
failure mid-reply in the continuous stream (`dsd_stream`) ends the attempt. What shipped:
`router::peer_went_silent` re-plans a `PeerUnresponsive` once onto another holder, so the
user usually gets a 200 — after the whole reply restarts (measured 2026-10-01: B unloading
mid-reply → 200 via one retry). A takeover is offered only on the prompt pass. Two shapes for
the fix: fail the segment over through `failover_segment` (the verify path must be
re-entrant; carry a `truncate_kv_to` for positions in doubt and test a peer that fails AFTER
applying them as well as before), or stop speculating for the rest of the request and
continue on the ordinary decode loop (the chained-run rewind shape — cheaper). Harness:
`split_rig.sh failover` / `kill` with `SHARDS_A=0,1,2,3 SHARDS_B=4,5,6,7` (the gate's default
plan never streams).

**What the caller sees now, by kind of request (2026-10-10).** A STREAMED reply that loses its
machine is continued from what its reader received (#236). A NON-streamed one is not: nothing
marks its first token (`ttft_ms` is stamped only by the streaming sender), so the router
re-plans it and generates it again from the first token, and only if that fails too does the
caller get the partial, as `finish_reason: "interrupted"` (`salvaged_reply_if_lost`). Measured
with `split_rig.sh continue NONSTREAM=1` (Llama-3.2-3B handed whole to one of two holders, its
worker killed 8 s in): 200 in 47.9 s, 300 tokens, the reply generated twice over. Continuing it
instead needs the RAW text of every attempt — the salvaged partial and a successful attempt's
content are both finalised (leading whitespace trimmed, scratchpad stripped), and joining two
finalised halves glues the words at the seam — so the trace would have to keep generated text
for non-streamed requests as it keeps streamed text now. In the live node's log (09-17 →
10-07, mostly test traffic) this path ran ~10 times in 898 requests.

#### #17 — A long generation whose failed segment no single standby covers cannot fail over mid-reply
`P3` · reliability · **PARTIAL** — 2026-09-08 · history: archive row #17 (its body § "A long generation with no segment redundancy is lost entirely" is frozen at 09-08 — the row overrides it)

Takeover works (`Takeover` in `pipeline/distributed.rs`, `scheduler::standby_cover_for`),
including a composite cover assembled from several nodes on the prompt pass (live runs
2026-09-25, `split_rig.sh failover` / `failover_mid` PASS). Mid-reply a composite is refused:
a stand-in needs the retained input history, which exists only for the range the coordinator
sent to, and the second part of a composite is fed by the first part's output, which nobody
retains. Lifting it needs a new retention scheme. A live mid-reply takeover has also never
been run.

#### #18 — A failover after the prompt pass cannot restore a chained or tensor-parallel segment
`P3` · reliability · **PARTIAL** — 2026-09-09 · history: archive § "A failover after the prompt pass silently loses the failed segment's KV context", row #18

The silent drift is FIXED (shapes 1 and 2, 2026-09-09: P 0.9965 vs 0.9966 after restore), and
`failover_can_restore_state` is pinned by a guard. Residual: a chained run's middle inputs
never pass through the coordinator, and a tensor-parallel segment has no single history, so
`retained_activations::mark_unrestorable` marks both and a failure there ends the reply
visibly instead of moving it. Closing it needs per-hop retention on the peers, or a
chained-run rewind that re-sends from the coordinator. (A middle worker's death with
chaining on is already recovered by re-running that segment unchained on the same node.)

#### #161 — Outlier ejection does not count a peer that loses the conversation mid-reply
`P3` · reliability · **OPEN** — 2026-10-02 · history: archive row #161

The bf7b3263 field report's 4th failure ("this computer no longer holds the conversation",
`model_worker.rs`) arrives as a peer REFUSAL, which `segment_delivery_verdict` correctly
scores as an intact delivery; `daemon::state::peer_outliers` counts timeouts, abandoned
forwards and silent whole-model replies only. Needs a typed refusal
(`ForwardRefusal::ConversationLost` beside `Undecryptable`, gated at the sender on a feature
bit) so the coordinator counts it without matching prose (#295's trap).
**Seen again 2026-12-16 15:20Z** (this node's log, `5e5a7a92`; a build of f0db16aba before its commit, AU on
v0.3.348): Qwen3.6 35B over six segments (here `[0,2)`, IT `[2,12)`, TH `[12,13)`, AU `[13,33)`, IT `[33,36)`, TH
`[36,40)`), 52 tokens into the reply AU answered "this computer no longer holds the conversation … (layers 13..33,
position 72) — its model process was restarted or its cache expired mid-reply", first to the chained run, then to the
unchained re-run; no stand-in could continue it, the router's re-plan found no route for those layers ("Not enough
memory in the swarm"), and the reader got the 52 tokens. The 35B answered the other 5 of 6 asks that day. What made
AU lose it is on AU's side and not in our log; the counting half above still applies.

#### #146 — A stalling graphics card is guarded; the cause, the high-uptime reading and segment forwards are not
`P3` · reliability · **PARTIAL** — 2026-09-28 · history: archive row #146 and § "A graphics card that stalls is handed more work (#146, 2026-09-28)"

Shipped in v0.3.213 (the archive row still says "not released"): `inference::card_pace` halves
how many generations a worker runs once its card stalls ≥ 2 s and refuses the rest as the
busy 503 the router re-plans; `inference::cuda_pool` keeps freed card memory while serving
(fresh allocations become ~1000× slower after two days of Windows uptime — microsoft/WSL#41701's
shape, gotcha #754/#755). Open: (1) the pool's effect at ~2 days of uptime
(`~/swarmllm-pool-0928/pool_ab.sh`; only tied at 5.5 h so far — a card measurement is a
stress test: safety kit, live node stopped); (2) split-pipeline segment forwards
(`Forward`/`BatchForward`) are neither observed nor refused, and sequential `handle_generate`
per-token forwards are unobserved; (3) the daemon does not advertise a tripped card to peers; (4) **the probe no
longer sees it**: at 46-51 h
(2026-11-20/21, #411) each model process stalled once 0.45-5.0 s early in its first reply, its main thread inside a
synchronous call to Windows' graphics kernel (`dxgvmb_send_sync_msg`, nvidia-smi frozen alongside), while
`cuda_pool::probe_once` read 7-8 ms — so the owner's "restart Windows" notice never fired. **Built 2026-11-21, released in
v0.3.304**: `pace::Step` judges each outermost short step (≤ 64 rows) of a model wholly on the card by the
time its thread was BLOCKED (wall − thread processor time, so a kernel compile is never a stall) ≥ 500 ms, and the owner
is told (`activity.card_stalled_restart_windows`, WSL2) once two model processes stalled within 6 h — no warm-up
exclusion, since the stall comes early in the first reply and healthy first replies stay ≤ 178 ms
(`docs/invariants/memory.md` § "… and when its short steps stall"). Open for (4): seeing it fire on a high-uptime boot
(past ~30 h) — the notice's only end-to-end check so far is `SWARMLLM_CARD_STALL_MS=0` on a healthy card. A suspected
cause — each `nvidia-smi` the node starts leaking ~15 KB of Windows' kernel memory (measured 2026-11-21) — is #490.
Prior art for (4) (searched 2026-11-21: Ollama, llama.cpp, vLLM, SGLang, TGI, PyTorch, microsoft/WSL#41701): nobody
watches for a card that is SLOW without hanging — vLLM's `VLLM_ENGINE_ITERATION_TIMEOUT_S` (60 s), SGLang's
`--watchdog-timeout` and PyTorch's NCCL heartbeat all catch hangs only; Ollama and llama.cpp have no check. #41701's
reporters (no Microsoft or NVIDIA answer) give the shape: onset after days of host uptime, guest dmesg
`dxgvmb_send_sync_msg: wait_for_completion failed`, one reporter's non-paged pool 1.5 → 10.9 GB over 5 days beside
repeated `nvidia-smi` calls; `wsl --shutdown` alone did NOT clear it, `pnputil /restart-device` or a reboot did. So for
(4): a fixed floor (a steady-state forward ≥ 500 ms where it runs 3-15 ms; 30-1000x apart, no baseline maths), told
only when two model processes stalled (each stalls once here), at most every 12 h, worded for the owner ("restart
Windows"), and never by polling the card — the detector reads the forwards it already times.
The stalls' root cause stays unknown and the guard does not need it. A card FAULT (not a stall)
and the 14-minute driver reset after it are #220.

#### #220 — A worker's card faulted once (illegal memory access), and the driver then took 14 minutes to reset
`P2` · reliability · **WATCH — nothing to run until it recurs** — 2026-10-05 (WATCH from 2026-10-17) · P1 → P2 2026-12-21 (re-ranked) · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #220; gotcha #790

**Now:** One `CUDA_ERROR_ILLEGAL_ADDRESS` (2026-10-04, v0.3.224 binary, 7B on the card + a drafter process on the same
card) followed by a 14-minute Windows driver reset. Never reproduced: ~15 min (10-10) and ~27 min (10-13) of the same
shape under `compute-sanitizer memcheck` reported nothing; the kernel is unknown. Shipped: `vram::nvidia_smi` bounded
at 10 s (10-05); a new worker goes to the processor with `CpuReason::DriverNotAnswering` while the driver is stuck
(v0.3.230); graph checks update in place (#221); the safety kit stops at the first driver event (#887). Field report
#036: 0 faults in 6 days.

**Next:** Nothing until the illegal access recurs, or a fault or reset is caught with two of our processes on the card
and not with one (then reopen (c): one CUDA process per card). Run the rig under memcheck then.

**Keep:**
- FECS events (nvlddmkm 13) alone are not evidence of our fault: two plain CUDA processes with none of our code logged
  3 at 48 h uptime (10-12) and 0 in six shorter arms; FECS came at 49-101 h uptime. Not past ~100 h (#804).
- (c) weighed 2026-10-13, not done: any two models on the card are already two CUDA processes
  (`ModelProcessPool.workers` is per model id); a one-worker redesign would key `models` by layer range alone and
  break drafter-beside-target.
- memcheck on WSL2 needs `nvlddmkm\EnableDebugInterface` = 1; the tool slows graphs ~1000x and `nvidia-smi` stalls ~30
  s.

#### #193 — A whole-model reply travels as independent messages; only the serving node dying now loses it
`P3` · reliability · **PARTIAL** — 2026-09-02 · absorbs archive § "The reply stream has no reliability layer…" and § "Intermittent token loss on the remote-generate fast path"; history: archive § "Replies truncated on the remote-generate fast path"

Shipped: the resend ladder (`ResendTokens`, `features::RESEND_TOKENS`,
`daemon/state/retained_replies.rs`), a truncated reply is a 503 "Reply truncated in transit"
rather than `finish_reason: stop`, and a per-peer delivery ratio feeds routing
(`examples/dropped_token_test.sh`: 40/40 with a dropped token, 5/40 before). Not built: one
ordered stream per reply (the R139 `pipeline_stream` machinery under a new protocol id and
feature bit, request-response kept for old peers) — a latency and robustness gain, not a
correctness fix now. Two observations never isolated: tail losses on 2026-09-17 after a
serving node swapped its resident model (needs a pinned-server two-node lab), and no
network-level test drops a `StreamingToken` (only the shell harness does).

#### #181 — A serving node reading a long prompt sends nothing until it finishes
`P3` · reliability · **OPEN** — 2026-07-27 · history: archive § "CPU prefill throughput is the dominant cost for modest nodes"

A processor-only holder can read a long prompt for minutes in silence, so the coordinator
cannot tell slow reading from a dead peer and its deadlines must stay long. (The kernel half
of that entry is closed — CPU prompt reading is level with llama.cpp, #119.) Build an
additive prefill-progress message from the serving node (feature-bit gated, per the protocol
rule) so the coordinator holds on evidence and fails fast on silence. Skipping slow holders
for long prompts when a faster one exists waits on #180.

#### #142 — Three residuals of the 2026-09-28 storage field report (node `e561df35`, LXC, 30 GB disk)
`P3` · storage · **OPEN** — 2026-09-28 · history: archive row #142

None reproduced here; the disk-full deadlock itself is fixed. (a) An update download that hits
`ENOSPC` is not retried after freeing space — reserve the update binary (~57 MB) in the
budget's free-disk clamp, or reclaim and retry once on os error 28. (b) "No candidate shards
to download" with 5,800 MB free — possibly explained now by the one-upload rule (#151); ask
for `swarmllm diagnostics` if it recurs. (c) The sign-in page after an update should tell
"your session ended" from "wrong key".

#### #132 — A peer reporting its own task cancelled reaches the caller as a 500 and costs the peer trust
`P4` · reliability · **OPEN** — seen once 2026-09-27 · history: archive row #132

"task join: … was cancelled" from a peer's own restart or cleanup is not classified as
retryable. If a second sighting shows it transient, add a rule in `reclassify_flattened_error`
(through `classify_error`, never at a call site) mapping it to a class the router re-plans,
without the penalty. Needs the peer's log first.

#### #133 — On the persistent pipeline stream, a healthy peer never finished reading a prompt pass
`P4` · reliability · **OPEN** — 2026-09-27 · history: archive row #133

Only with `inference.persistent_pipeline_stream` on (default off): the coordinator waited out
600 s. Reproduce with debug logging on both ends around `read_frame` / the writer on a 1.8 MB
frame, then add a receipt ACK or a per-frame read deadline mirroring request-response's
`FORWARD_ACK`. A prerequisite to ever defaulting the stream on (`docs/plans/faster_than_local.md`
§ 4 item 7); with V1Lazy (#136) request-response is as fast, so there is no speed reason to.

### Routing and placement

#### #703 — A full computer trades parts of its runs one at a time, and every run ends up broken
`P1` · placement · **PARTIAL** (built, field check owed) — 2026-12-23 · history: `~/swarmllm-gate/n1223day/` (`live_before.log`, `plans.txt`) · related: #534, #620, #637, #669, #682

**Now:** Australia's 12 GB card held all 21 far parts of the 27B at 16:17Z on 12-22 and served them; from 22:26Z to 01:29Z
it gave back eleven (parts 10-20), one or two at a time, while the layers it held of gpt-oss-20b went 8-7-9-11-8-6-9-13 and
of Gemma 4 12B 16-13-19-24-28-24-19: about fifty moves in 3.5 h, no run whole at the end, and the 27B's fast split gone for
everyone. On v0.3.358 it goes on (`part_moves`, 03:27Z: a gpt-oss part given back for a Gemma 4 26B part). Four causes:
- a full disk is ALWAYS at urgent pressure (0.99), where a card's run is no longer kept from the count of copies: of its
  Gemma 4 26B run it holds the nine parts one other computer has and lacks the six that two have;
- each model's run is planned into the same free room, and each fits alone;
- a part of one run is weighed against a part of another by the two models' demand, which halves in half an hour (#534);
- the parts of several runs are fetched in turn, so all of them grow at once and none is finished.

**Next:** Built 12-23 (`auto_manage/whole_runs.rs`; A/B `SWARMLLM_WHOLE_RUNS=0`), field check owed after the next release:
Australia's `part_moves` a few a day, not fifty, and every run it holds without a hole. A run is begun only where the whole
rest of it fits, the one nearest whole first; the count of copies takes no part of a run; a whole run used or finished
within the day is given up for no other; an unfinished one gives way to the one being finished, or to a part too few
computers hold; a computer that fetched nothing of its run is planned what it holds.
**Field read 12-25 (v0.3.360): not fixed there.** Australia traded one part of Gemma 4 12B for one of gpt-oss-20b and back
every 3-6 minutes from 18:42Z or earlier: a run whole at one part was planned a part wider into its own room, and as half a run it was the
other's for the taking. Built 12-26, with two more found beside it: a further copy took the room being made for a run
(Belgium), and ~40 GB of that card's disk is small models no computer ran for two days, kept (read in the code, not there)
because a card ranks first (#638), so its runs of the models between are planned one to seven layers wide. A run is now judged as it was taken; its room is its own; a quiet small
model on a card goes for a run worth more. **Read after the next release** (`examples/fleet_report.py`): its `part_moves`, the layers it holds of the 27B, gpt-oss-20b
and Gemma 4 12B, and `keeps` (new: why it gives back no more; `owner` large means its owner chose those models).
**Field read 12-26 (v0.3.361, 4 h up, `fleet_report.py`): Australia's trading has stopped** — no part went round since the update, 17 moves in the day against
15 of its last 16 before; it keeps 55 GB its owner chose, 23 in runs, 13 quiet, 19 as copies. The computer that now moves most is this project's own (40 taken, 28
given back over the limit): release builds fill its disk, which is not the node's doing.
**Left, by choice:** a full computer
whose runs are all used daily takes no new run (the freeze below), and a near chain's parts still go by the count at urgent
pressure.

**Keep:** Prior art: gang preemption evicts for a whole unit only once the whole unit then fits (kube-scheduler's dry run,
Kueue, Volcano's commit-if-pipelined); Petals moves a server only for a third more throughput; Denning's cure for thrashing
is to keep fewer working sets, whole. The trap of all of them is the opposite freeze, where nothing new ever gets in.

#### #577 — A 70B request fails when its first plan leaves a slice loaded on the computer every later plan needs
`P1` · split / the models between (70B) · **PARTIAL** — 2026-12-10 (measured); (a) built 2026-12-11 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #577 · related: #574, #484, #461, #252

**Now:** Measured 2026-12-10: a 70B ask right after a 27B ask failed 4 of 4 ("Not enough memory in the swarm") on
v0.3.338 and main alike; a clean state plans and runs it (1.08-1.29 tok/s). Three contributors: (1) a processor peer's
advertised room was gone 30 s after the plan read it (the #252 admission ask went unanswered); (2) the slice the first
plan loaded on aa3d1e66 vetoes every re-plan through #461's keep-the-card rule; (3) a 27B worker read as holding that
peer's room. (a) BUILT 2026-12-11: `replacement_keeps_the_card` counts a replacement's card layers over the whole run
(A/B `SWARMLLM_REPLACEMENT_CARD_BY=held`). Contributor 3's stale-warm reading FIXED 2026-12-13
(`SWARMLLM_WARM_BY_ITS_WORD=0`; the second 70B then kept the split, 2.20 tok/s against the hand-off's 1.15). Field
reads 12-13 and 12-15 (v0.3.342 / .346): all asks served, "so it is kept" 0, but nothing was refused, so (a)'s path
never ran. **12-28: three asks in a row refused within 80 ms, and not for any of the three reasons** (19:55:09, :12, :16Z; a 35B's reply on Australia
had ended 6-8 s before). Its room was counted again from the second ask on. Layers 63-72 and 74-79 lay on two small processor computers alone, 16
layers, which had room for 5 each then and 9 and 7 at most: parts held too thinly (#637), and a minute after a 27B had run on both.

**Next:** Field check of (a): on a release carrying it with 5bfbd36e connected, run `~/swarmllm-gate/ab70_1211/run.sh`
(the 27B, then the 70B), counting "so it is kept" by byte offset. Build (b) (a last re-plan that sends the forward
unasked when only kept copies refuse) only if (a)'s DIAG still shows the veto.

**Keep:**
- Open parts: why the admission ask to 5bfbd36e went unanswered (#252); contributor 3 inside the 6 s
  `PEERS_RECLAIM_FLOOR` (cause UNDETERMINED; this node sees only its own use); the final class "not enough memory" is
  wrong when a holder's veto is a kept copy (should become HoldersDeclined-shaped).
- Logged: `DIAG: pipeline candidate's own word` per peer (12-13). Evidence: `docs/invariants/memory.md` § "Counted
  over the whole run"; `docs/invariants/scheduling.md` § "A peer advertises the memory it will HONOUR, not the memory
  it has".
- Planner half (`NodeCandidate::copy_is_kept_against`, A/B `SWARMLLM_KEPT_COPY_PLAN=0`) designed, NOT built: alone it
  would not make the plan run, since every running plan needs aa3d1e66 to replace its copy.
- Prior art: Ollama's `processPending` (`server/sched.go`) reloads the runner and never refuses; Petals plans spans on
  loaded blocks.

#### #637 — Holdings fragment across far machines, so a split crosses long links several times a round
`P1` · placement · **OPEN** — 2026-12-19 · design chosen (design debate, Fable + Opus drafts, Opus judge)

Seen on 12-19 (a planner PREVIEW, not a request — this node last asked the 35B on 12-17, #638): the
35B-A3B's plan from here ran US `[0,15)` → IT `[15,19)` → a nearby processor
`[19,21)` → US `[21,32)` → IT `[32,40)`, about six long crossings a round (the US peer holds `[0,15)` and
`[21,39)`, IT `[15,19)` and `[32,40)`; recent replies ~0.4 tok/s). The 70B's went IT → AU → IT → AU after
this node's stretches (0.6-2.5 tok/s; 9- and 11-part plans cancelled). The 27B crossed a third link until
#635. #506 plans ONE run per card, but counts "the layers on fewest cards" over the WHOLE swarm, so a card
whose window would lift nothing below the replica target swarm-wide is never planned (the judge's reading:
the AU card left out of a 35B run that IT and the US already hold twice). **Checked the same night, that
reading is wrong for the 35B**: this node's planner gave AU's card the run `[16,36)` all evening
(`DIAG: card ranges planned`, 14:57-15:32Z: `aa3d1e66:16-36`, the three Italian and Thai processors
`0-16`, `15-19`, `32-39`), and AU advertised its disk FULL (`storage`: 145,133 of 146,360 MB held, limited
by free disk: 21 models, two builds of Qwen3-30B-A3B and the 70B among them, none of the 35B). The planned run waits
on AU's room ask (`prune::not_spare_for_room`, #534) against the
models already there, not on the plan. So the first step is AU's room: which models its disk holds, and
whether the 35B's run outranks them. **Read 2026-12-20 ~03:20Z** (this node's `/api/admin/peers` and
`/api/admin/models`): AU holds 21 models
(the 70B, two builds of Qwen3-30B-A3B, Gemma 4 26B, the 27B's `[21,63)`, both 14Bs and a dozen small whole ones —
Phi-4 mini never served there), advertises `spare_mb` 10,105 against `limit_mb` 146,720; this node's plan now
gives AU's card only `10-12` of the 35B (`DIAG: card ranges planned`, `least=0` = layers on no CARD), where a
20-layer run is ~10.5 GB. The 35B itself is complete (every part on 2-3 holders, `6871fc97` whole), so it runs;
the question is only where its copies sit, and the swarm holds four 35B uploads under four ids
(`qwen-qwen3.6-35b-a3b-q4-k-m`, `qwen3.6-35b-a3b-q4-k-m`, `qwen3.6-35b-a3b-ud-q4-k-m`, `ornith-1.5-35b-q4-k-m`),
each a separate claim on the same disks. This node last asked the 35B on 12-17: by the use rule its run is
not owed room yet. The cluster count below still answers a swarm where the far copies
are cards.
**Chosen design (merged)**: inside `card_ranges::plan_card_ranges`, count cover (`on_cards`, `shortfall`)
over the card's own CLUSTER — machines near it by the gossiped network coordinates, with a dead band — and
merge a cluster with its nearest until the cluster can cover the model on cards; copies in other clusters
count as redundancy, not cover. Under `short` in the card branch's comparator, prefer the window that
leaves the card fewer runs of the model (no islands inside its cluster's window). Prune must count copies
per cluster too (`would_shed_copy` / `kept_over_the_target_by_rank`), or it sheds what the plan fetches.
No wire message, no feature bit (older `CARD_RANGES` peers are fixed incumbents). Expected: the 35B on the
TH+AU cards, one long crossing (~8.5 tok/s code at today's ~340 ms round, ESTIMATE; 13.5-15.2 measured at
137 ms); the 27B kept as #635 left it; the 70B stays card-memory-bound (26 GB of cards against 42 GB).
**First step, no node time**: replay the 12-19 holdings of the 27B, 35B and 70B through the planner in a
test beside `the_27b_field_case_gives_every_card_one_run`: count long crossings, runs per peer and bytes
to fetch; it fails if the 35B keeps more than one long crossing or any peer is planned 90% of a model.
Then pin the 35B to TH+AU (`swarm_route`) to check the round model at today's distance. Risks named by the
judge: Europe's disks are near full (cover there may never form); the BE card comes and goes (the
cluster's makeup needs `CARRIER_PATIENCE`-like patience); near hops are still priced at a fixed 30 ms
(#560). Prior art: Petals `block_selection.py` (one contiguous span per server, incumbency), Parallax
(consecutive ranges), CRUSH (placement by failure domain: here a cluster is the domain cover is counted
in). Debate run `wf_290ccf2b-07c` (journal in the session's workflow transcripts).
**Read 2026-12-21, and a second debate on what the cluster count leaves out.** On v0.3.356 the 35B answered
at 0.65 tok/s (40 tokens in 61.8 s) over Proxmox `[0,1)` → AU `[1,23)` → IT Mac `[23,36)` → IT Windows
`[36,40)`; the plan from Proxmox all morning was AU's card `3-23`, this laptop's card `28-30`, processors for
the rest. AU's own processor is never planned: a card machine is sized by `card_layers` alone, though AU has
47 GB of RAM free and advertises no RAM budget (so it counts at its full ceiling, `coverage.rs` 275-316) —
and on 11-20 the same machine holding the 35B whole ran it for a TH asker at 33.9-37.4 tok/s. The cluster
count does not fix this today: the cards in reach hold ~31 of 40 layers, so the cluster grows to the whole
fleet and the far processors stay in it. **Verdict** (debate `wf_aea3e85a-666`, Fable + Opus drafts, Opus
judge): after the cards loop, a card machine's run may continue contiguously onto its OWN processor over
layers no card holds (`on_cards == 0`), at most `ceiling − card_layers`, counted in `on_any` never
`on_cards` (a new card still sees those layers short); each short span goes to whichever is cheaper by
`near_chain::Devices` — the card machine's processor (`tail × processor_us`) or a processor-only machine
(`span × processor_us` plus the crossing it adds); never a processor run over layers a card holds; a
planned tail is kept (as `before`/`committed` keep runs) until a card has held its layers past the
conversation gap, or one card coming and going sheds and refetches ~9 GB. Expected (ESTIMATE): 35B prose
11-17, code 26-39 tok/s for a TH asker; the 27B stays card-memory-bound (~7 prose, 15-17 code), whatever
the rule. Risks: AU would hold ~37 of 40 layers while cards are few (dissolves as cards arrive);
`held_in_runs` must count only parts a tail HOLDS, or another holder's copy goes while the tail still
fetches. Open question before code: does verifying k drafted tokens multiply a MoE processor's expert
reads (the 11-20 figure is a hand-off, not a split)? **Built 2026-12-21 (the tail; the cluster count stays
open)**: `card_ranges::processor_tails` between the cards and the processor machines, `Card::tail` from
`tail_layers` (room past the card, capped at what its processor reads in `TAIL_BUDGET_US` = 40 ms a token —
the per-span comparison with processor machines reduced to a fixed budget, since every planner must compute
alike from advertised figures; a tail's incumbency, `Card::had_tail`, and its own lease, `tail_keeps_its_place`,
from the review the same day). A/B
`SWARMLLM_CARD_TAILS=0`. Field read owed after the next release: AU's run of the 35B past `[1,23)`
(`DIAG: card ranges planned`, `(card x-y)`), the Italian processors planned none of it, and the 35B's tok/s
for a Thai asker against 0.65.

#### #639 — A Qwen 3.5 conversation's saves copy only what is new — on one computer and on a split; a split's room is still planned for a whole copy
`P3` · prompt cache / agents · **PARTIAL (built on one computer and on a split; the split's room plan and a field read are the residual)** — 2026-12-19 · P2 → P3 2026-12-21

**DONE 2026-12-19 on one computer**: a first turn's opening is saved too, where its one user message starts
(`PrefixCache::opening_save_point`, `model_worker::opening_stop`, both local paths; A/B
`SWARMLLM_OPENING_SAVE=0`). A second new conversation sharing the opening wrote its first word in 0.22 s
against 21.6 s on a processor (Qwen3.5-2B, 3,745 tokens) and 0.31-0.38 s against 3.08-3.14 s on the card
(Qwen3.5-4B, 7,754 tokens); the first turn pays ~0.18 s for the extra copy on the card. Evidence:
`docs/invariants/inference.md` § "Qwen 3.5's prompt is saved short of its end" (**A first turn saves its
opening too**). **Prior art**: llama.cpp's server stops a pass at the last user message's start
(`common_chat_msg_spans::is_user_start`, `server-context.cpp`, read at `4b1a27fa`), besides its
`checkpoint_offsets` {4 + n_ubatch, 4} before the end (PR #20288).

**DONE 2026-12-19, its residual (2): a turn copies only what is new.** A recurrent model's save replaces
its conversation's last save it extends and keeps that entry's attention runs by `Arc` (#367 (e)),
copying only the new positions and the states (`Entry::extended_by_a_recurrent_save`; `base_extends` takes
a recurrent base; `snapshot_at` copies a state whole past a base); a first turn's opening is flagged and
never replaced, so a new conversation still resumes there. No run is shared by two live entries, so the
accounting is unchanged. Over a six-turn conversation on the card (Qwen3.5-4B, 7,754-token opening, ABBA)
each later save copied 18-22 positions in 81-99 ms against the whole ~243 MB in 194-316 ms, the first
word of turns 2-6 came in 0.20-0.24 s against 0.30-0.44 s, and the cache held 2 entries against 6; on a
processor (2B) all 8 replies were byte-identical to the off arm. A/B `SWARMLLM_RECURRENT_SEGMENTS=whole`.
Evidence: `docs/invariants/memory.md` § "A save copies only what the entry it replaces lacks". **Prior
art**: llama.cpp keeps only the partial (recurrent/SWA) state in a checkpoint
(`LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`, `create_checkpoint`), the attention rows staying in the slot.

**DONE 2026-12-20, its residual (1): a split saves the opening too.** On a first conversation's prompt pass
of a model restored only whole, the coordinator names the whole blocks before its one user message
(`PromptCacheHint::opening_blocks`, trailer `0x18`, AAD-bound, only where EVERY segment advertises
`features::SPLIT_OPENING_SAVE`, bit 62); each segment stops its pass there as well, saves, and marks the entry
an opening no later save replaces (`model_worker::split_opening_point`, `PrefixCache::mark_chain_opening`); the
coordinator believes it beside the chain (`note_opening_stored`), so a NEW conversation repeating the opening
resumes there on every machine. A/B `SWARMLLM_SPLIT_OPENING_SAVE=0`. Rig (Qwen3.5-2B, two machines at 10 Mbit/s and
200 ms, ABBA, one binary): a new conversation sharing a ~2,240-token system prompt answered in 8.5 s against 30.1 s,
resuming at 2,240 positions; the first conversation's cost unchanged (32.5 s both); replies byte-identical. Evidence:
`docs/invariants/network.md` § "A split keeps its conversation's prompt between turns" (**A first conversation's
opening is saved by every segment too**). **Prior art**: llama.cpp's `is_user_start` stop (above); vLLM's
pipeline stages share one block table, so a prefix hit is every stage's — here each segment keeps its own, hence
the every-segment gate.

**DONE 2026-12-21, its residual (2) on one computer: a conversation's first save shares the opening.** It
extends the opening it resumed from without replacing it, both entries holding its runs, and every byte figure
of the cache counts a shared run once (`held_once`; an eviction credits only what it frees, `frees_now`). Card
(Qwen3.5-4B, 7,754-token opening, ABBA): a first save copied 3-4 positions in 34-87 ms against 242 MB in
144-232 ms, the second conversation's first word 0.24-0.27 s against 0.385-0.387 s, replies byte-identical.
A/B `SWARMLLM_SHARED_OPENING=0`. Evidence: `docs/invariants/memory.md` § "A save copies only what the entry it
replaces lacks" (**A conversation's first save shares the opening**). Prior art: vLLM's reference-counted
prefix blocks.

**DONE 2026-12-21, on a split: each segment's save copies only what is new.** A segment's chain save is
offered the live states (`finish_chain_insert` → `base_extends`), so a turn keeps the last turn's runs and copies
its own positions and the states whole at their position; a save that replaces nothing — the first conversation's
end, or a new conversation's first save — extends the first-conversation opening its chain starts with
(`PrefixCache::chain_opening_to_share`, `ChainBase::Staying`), both entries holding its runs. Same switches
(`SWARMLLM_RECURRENT_SEGMENTS=whole`, `SWARMLLM_SHARED_OPENING=0`); the DIAG line `stored a split's prompt` carries
`shares_the_opening`. Rig (`~/swarmllm-gate/n1221/split639/`, `split_rig.sh splitcache NEW_CONVERSATION=1 TURNS=5`,
Qwen3.5-2B, A shard 0 → B the rest, both processors, 200 ms / 10 Mbit, one CUDA release binary, ABBA): on both
machines the first conversation's end and the new one's first save kept the 2,240-position opening and copied 256,
turns 3-5 kept 2,496-2,624 and copied 64 each (off: every save whole, 2,240-2,688); B then held the runs of 2,944
positions against 7,424 (the opening and two conversations); every turn resumed at all the whole blocks the turn
before held; all 20 replies byte-identical across the arms; turn times level (the processor's copies took 2-17 ms
either way — the card's ~0.2 s a save and its bytes are what this saves, measured on one computer above).
Tests `a_split_segments_recurrent_save_keeps_its_last_runs_and_copies_its_states`,
`a_split_conversations_first_save_shares_the_opening` (red with the states withheld and the opening not offered).

**Residual.** A split's room is still planned for a whole copy (`plan_chain_insert_saving` counts no kept run),
so on a full card a save that would fit as the new positions alone is refused — the token path counts the
opening's runs as the save's own (`LetGo::of`'s `base`, `planned_on_keeping`). Field read after the next release:
the 27B split's `stored a split's prompt` lines on AU (`kept_positions` > 0).

#### #638 — A cooled model keeps its two copies by hash, so the card's run is the one given back
`P2` · placement · **PARTIAL** — 2026-12-19 · which copies stay built 2026-12-21 (in v0.3.357)

**Built 2026-12-21: a cooled part keeps its cards' copies too.** Beside the hash's two, the first two of the part's
holders with CARDS ranked first keep theirs (`coverage::OnCards`, built only by `AutoShardManager::on_cards` from
`NodeCapability::models_run_on_card`, a REQUIRED argument of `keeps_a_cooled_copy` / `keeps_the_first_cooled_copy`).
A holder keeps where EITHER order keeps it, so nothing the hash keeps is ever given back. That makes it safe beside
older releases without the feature bit this entry weighed (one is left): Raft's joint consensus, both configurations
during a change. Cost: up to two more copies of a quiet part. A/B `SWARMLLM_COOLED_CARDS_FIRST=0`. Tests
`a_cooled_part_keeps_its_cards_copies_beside_the_hashs_two`, `a_cooled_models_copy_on_a_card_stays_beside_the_hashs_two`
(red without it). Evidence: `docs/invariants/memory.md` § the use rule (**Beside the hash's two**). **12-26**: of a model some computer could run alone, a card's
first copy now yields to a run worth more (#703). **Residual**: (a)
the card cannot take a cooled model's run BACK until it is asked again (`wanted_on_cards` vetoed by AU's own
give-back record while the other nodes keep planning it; only the lease lapse corrects them, below); (b) once every
computer runs it, the hash arm may go (safe: both rules keep the cards' two). Field read: a quiet model's parts
on a card stay past the quiet window (`DIAG` prune `kept: … cooled`), the processors' extra copies go.

Found checking #637 on the live network (2026-12-19, every node on .354). AU's card (RTX 3060) had been
planned the base Qwen3.6-35B-A3B run `[16,36)`/`[13,33)` by every node's card ranges (#506), yet AU gave
the model back on 12-19 (`models_served`: served 12-18, `gave_back_unused` 12-19) while two Italian
processors, a US processor and a nearby processor kept theirs. That give-back is the use rule working as
written: AU's disk is pressed (145,133 of 146,407 MB) so its quiet window is a day, nobody served the base
id after 12-17 (the 12-19 serve was the UD build, another id), so its copy COOLED to the swarm's two of
each part (`unused::cools`, `prune::cooled_copy_kept_because`). What is wrong is WHICH two:
`coverage::keeps_a_cooled_copy` ranks a part's holders by `rendezvous(model, node)` alone
(`holders_ranked_above`), with no term for the hardware that runs it, so a quiet model keeps its copies
on processors as readily as on the card whose run made it fast. The next request then runs the
processor zigzag, and the card cannot take the run back until the model is asked again:
`card_ranges::wanted_on_cards` refuses it on AU while AU's own give-back record reads `Unused` over a
quiet swarm (`unused::judge`'s `gave_back_recently` arm), and the other nodes, which cannot see that
record, keep planning AU the run it vetoes (only the lease lapse corrects them). Root-cause pass:
S1 (the use rule) the gate, S2 (fetch only what prune keeps) the same gate, S3 (the room rank) never
reached — AU advertised 19,000 MB spare against a ~10 GB run. Not confirmed on AU's own log (its
`DIAG: card ranges planned` for the model would show it).
**Design to test**: rank a cooled part's keepers card-run holders first (a holder whose card run, as
every node computes it from the same advertisements, covers the part), then the rendezvous order — the
cards keep a quiet model's cover, the processors give theirs back first. **Mixed versions are the risk**:
an older card node ranking by hash and a newer processor node ranking the card first can BOTH shed,
leaving a part on its last-copy guard alone; gate the new ranking on every holder of the part advertising
the change (a feature bit — two left — or the version), or keep the hash ranking wherever one holder is
older. Prior art: HDFS's `BlockPlacementPolicy` chooses which excess replica to delete by policy (rack,
storage type), never arbitrarily; Ceph CRUSH places by device class. Not before a cut: it moves copies
across the fleet.

#### #633 — A split whose share here grew past its drafter's room never gives the card back to the drafter
`P2` · split speed / drafter room · **TWO TRIGGERS FIXED 2026-12-19 (`plain_plan_is_tried`, a live drafter's room); the lock-in itself open** — 2026-12-19

Once this node's share of a split grows past the room the plan left its drafter, nothing brings the drafter back to the
card for the rest of the worker's life. Two pieces hold it there:
- a held range is never given back for a drafter's room: the room question counts only the layers a plan would ADD
  (`local_layers_leaving`, #95's rule), so a worker holding `[0,26)` leaves no cut to express "hold `[0,8)`";
- a guest live on the processor answers `max_hostable_layers_beside_guest` with `None`, read as "its memory is
  charged", and a guest is never promoted (`Tenancy::Guest`), so a processor drafter never goes back to the card.

Seen 2026-12-19 on the real link (~300 ms, `~/swarmllm-gate/deep/fr/real_link_readme353f`, v0.3.353, Qwen2.5 14B with
the 1.5B drafter). The 12-17 trial of the plain plan (`13f75fb50`, load waived) grew the share `[0,8)` → `[0,26)` on the
third request and reclaimed the idle drafter's card memory. The drafter came back on the processor (46 ms a guess), the
room plan was never priced again, and every later reply streamed at 4.1-5.5 tok/s of prose and 9.1-11.0 of code. The
two before it flowed at 11.9 and 13.1, and v0.3.343 kept the drafter on the card for all twelve on 12-13.

**The trigger is narrowed (2026-12-19)**: the plain plan is tried only for a drafter that guesses ONLY in a flow
(`scheduler::plain_plan_is_tried`; A/B `SWARMLLM_PLAIN_TRIAL=all`). A drafter that also checks streams still guesses
in a plain plan, so its trial measured a processor drafter, not the arm. Test
`the_plain_plan_is_tried_only_for_a_drafter_that_guesses_only_in_a_flow`.

**A second trigger fixed (2026-12-19)**: with the trial narrowed, the split's own tail exploration (load waived) still
grew `[0,8)` → `[0,26)` on the fourth request (`real_link_ab354f` arm 1). No room cut was made while the drafter was
live, and this node's bound counted the idle drafter's card as room. A drafter live where the layers are planned now
keeps its memory (`ModelProcessPool::max_hostable_layers_beside_live_guest`, `scheduler::GuestIs::Live`; A/B
`SWARMLLM_LIVE_DRAFTER_ROOM=0`; test `a_live_drafter_keeps_its_room_and_a_plain_plan_past_it_is_priced_without_it`).
Real-link A/B 10:02-10:36Z
(`field354/ab354g.sh`, ABBA, 13 requests an arm):
- the fix: the drafter was on the card 26 of 26 times and every reply flowed, code 25.9-34.0 tok/s and prose 9.7-15.1;
- with the switch off: `[0,26)` from request 4 in both arms and 20 of 26 replies streamed, code 11.6-11.7 and prose
  5.4-6.2 after the switch.

Review residuals (2026-12-19), not blocking:
- On the card, the live cut still subtracts the to-load guest's margin (`room_a_guest_leaves_mb`, and its per-layer
  term in `local_layers_leaving`), so it can come out a layer or two under what fits beside the live drafter. This is
  conservative; a plain plan adding those layers is priced without the drafter.
- No unit test covers the card arm of `max_hostable_layers_beside_live_guest`, or the wiring in
  `candidates_leaving_room_for_the_drafter`. The real-link A/B fired it 24 times on the card.

**What still reaches the lock-in**:
- a plain plan that runs for any other reason, such as the room plan failing to route once;
- a flow-only drafter's trial, where the plain arm measured faster on the 27B, so staying there costs nothing yet.

**The fix wanted**: where the room plan wins on price and this node's worker holds card layers past the cut while its
drafter is off the card, the room question counts the held excess as room. The plan's own admission then replaces the
worker with the plan's range, as growth already does ("this node's worker will be replaced to load the plan's
layers"), and the processor guest is retired so it respawns on the card. The plain arm a stream-checking drafter
records must also be priced with the processor's draft time, or it reads as cheap: 3.4-3.75 tokens a round, each
round paying 46 ms a guess.

Prior art: bandits with switching costs (Dekel et al., STOC 2014) price a switch as part of a pull; Linux's working-set
refault detection (`mm/workingset.c`) promotes a page evicted and needed again within its refault distance, instead of
leaving it on the inactive list.

#### #574 — A peer serving a slice of a copy it holds keeps that copy's card share, so a split pays its processor
`P2` · split speed / cards across computers · **PARTIAL** — 2026-12-10; step 1 built 2026-12-18, its fresh-slice ask OFF (field A/B: no win) · P1 → P2 2026-12-21 (re-ranked) · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #574

**Now:** A run inside a loaded range is served as a view on the copy's own devices, so a split's slice can land on the
peer's processor (12-10, 27B: AU served 196-239 ms a round against ~50 on its card; the 70B is the same shape). Priced
correctly since #3 (j15). Step 1 BUILT 2026-12-18: a coordinator may ask a peer for its slice loaded on its own
(`LayerForward::fresh_slice`, trailer `0x17`, `features::FRESH_SLICE` bit 60,
`ModelProcessPool::give_way_to_a_fresh_slice`, A/B `SWARMLLM_FRESH_SLICE=0`); the planner's fresh ask is OFF
(`SWARMLLM_FRESH_ASK=1` turns it on). Field A/B 2026-12-18 (v0.3.351, main `02fef3f9d`): the ask fired only on the
3,076-token prompt and was SLOWER both times (0.99 / 1.28 tok/s against 1.79 / 2.06); short prompts never priced it.
It stays OFF. Planner-side yield fixes shipped 12-17 (`SWARMLLM_YIELD_BY_PLACEMENT`, `SWARMLLM_YIELD_BY_GUESSER`).

**Next:** Only if the offer prices what the moved cut costs the head (its layers at this node's measured rate; check
`fresh_ask` pricing first: hypothesis, not verified). The in-place host-to-card move (stage 2) only if a reload's
seconds show in first-token time.

**Keep:**
- 12-16 falsify (1) PASSED: AU loaded `[21,64)` fresh, 39 of 43 on card, 69 ms median a round, 4.43 tok/s, 159 rounds
  for 160 tokens (bound by tokens per round, not by AU's card share). Under the n-gram loop step 1 is worth ~15-25 ms
  of a ~300 ms round (5-8%); it matters where a tree is checked (the 27B's room plan and flow, the 70B).
- Falsify (3) DEAD 12-19 (the 27B's two ends here, drafter off card): flow refused for card room, 3.14 tok/s against
  the loop's 4.5-4.7; at the card's shape (8 rows a level under 32); at one row a level it is #758, on by default and timed against the loop. Flow-gate residual: carry the plan's "every
  segment on a card" answer to the flow's gate instead of `models_run_on_card` (gotcha #1321).
- Open: a second attempt to AU was refused 3.5 s after the first was accepted ("no room for this conversation", cause
  UNDETERMINED).
- Design debate 12-15: build RE-PLACE staged (reload fresh first). Prior art: llama.cpp fixes each layer's device at
  load; Petals rebalances by tearing a span down (`should_choose_other_blocks`). Evidence: `docs/invariants/memory.md`
  § "A slice asked for on its own".


#### #617 — A 27B question got no token in 15 minutes: its plan handed the head to a processor that had to load 30 layers, and the silent head was then driven again
`P2` · split reliability, the models between · **PARTIAL** ((b) the retry and (a)'s cause shipped 2026-12-17; a peer's load rate held to what it delivered is the residual) — 2026-12-17 · related: #610 (3), #574, #616, #3 (a)

**Seen 2026-12-17 21:18-21:33Z** (this node 4 min after a restart, the head build, Qwen3.8 27B, one 160-token code
question; `~/swarmllm-gate/n1216b/restart616/out/plan_1.txt`, node.log `364a93f8`): AU `aa3d1e66` held `[21,24)`,
`[30,64)` — not `[24,30)`, which it held all day (its plans were here `[0,21)` → AU `[21,64)`). The plan, at rung
`Everyone`, priced 330,928 ms: CH `b78f364b` `[0,30)` → AU `[30,64)`, led by CH (this node holds none of it). CH is a
processor (`has_gpu=false`, `est_tokens_per_sec` 5.35) holding nothing resident, its load priced from its advertised
rate at ~8.6 s a layer (`cold_load_ms` 550,656 over the whole model, ~258 s for `[0,30)`); this node, whose card holds
`[0,21)`, priced `cold_load_ms` 19,558, `card_layers` 14, `load` 1.0. The hand-off waited its budget
(`first_token_budget_s`
637, `cold_loads=2`), timed out ("timed out waiting for token (first=true)"), and the fallback "coordinating the same
plan from here instead" sent segment 0 to the SAME CH with another 600 s wait; the reader left at 900 s with no token.
CH reported `[0,30)` resident by 21:38Z, so its load did finish — past 637 s, over 2.5x its advertised rate.
**Not new in 0.3.349**: a plan found at rung `Everyone` with each computer visited once is what 0.3.348 makes —
f0db16aba/ddb0ba9ca change only plans that failed before #614 (ddb0ba9ca: "every plan made before #614 stays exactly as
it was"). A live A B A of the route preview (`n1216b/planab/`) could not show it: CH was warm with `[0,30)` in the
0.3.348 arm (both chose CH) and absent in the head's (here `[0,21)` → AU `[21,64)`) — the swarm moved between arms.
**Two defects**: (a) PLANNING — **cause found and SHIPPED 2026-12-17, not a price**: the CH-led chain was the ONLY
complete chain the search could build. Partial ranges were off (this node holds 22 of 64, so
`shares_what_its_card_cannot_hold` does not apply), and the one cut that lets a peer's range be entered where this
node's run ends (`held_here_ends`, #573 (2)) read only LOADED ranges — four minutes after a restart nothing was
loaded, so no chain could start on this node's card. Now a range held on disk cuts too, its load charged by
`cold_load_ms`; on the 12-16 candidates (a unit test whose fixture reproduces each DIAG line's whole-model price to
0.5%, and the CH-led chain at 324,762 ms against the log's 330,928) the search takes here [0,21) → CH [21,30) → AU
[30,64) at 131,995 ms. A/B `SWARMLLM_CUT_AT_HELD_HERE=resident`. **Residual (P2)**: that plan still has CH load 9
layers on a processor at the rate it ADVERTISES (`model_load_ms_per_gib`, ~8.6 s a layer), and on 12-16 CH took over
2.5x that — a peer's advertised load rate is never held to what it delivered. Field read: the 27B's first plan after
this node restarts (`DIAG: pipeline candidate` + the chosen segments) on a release carrying this.
**Seen on the real fleet 2026-12-17** (main's CUDA build as the live node, cold): the 27B's plan preview is here
`[0,21)` → AU `[21,64)` where `SWARMLLM_CUT_AT_HELD_HERE=resident` gives here `[0,1)` → AU `[1,64)`; the one question
asked took the room plan instead (#574's 12-17 read).
(b) RETRY — **SHIPPED 2026-12-17**: a delegate silent before its first token (never acknowledged, first-token
deadline, gone) is now barred from the request in both `remote_generate.rs` arms, and `try_delegated_split` never
drives a plan naming a barred computer (`plan_names_a_barred_peer`) — the error goes to the router, which re-plans
without it (`router::peer_went_silent`, first re-plan free). A delegate's SENT error keeps the same-plan fallback (the
bar, not the type, is the signal: a head's own report of a silent chain member reads back as `PeerUnresponsive`).
Tests `a_delegate_silent_before_its_first_token_is_barred_and_the_request_planned_again` and its control, each seen
red with its half off (`docs/invariants/scheduling.md` § "A peer that went silent is barred from the retry"). Not
done: #610 (3)'s alternative, a loading head saying so (`PromptProgress` from the worker's load) — where the silent
head was the ONLY holder of a part, the re-plan now fails after one budget instead of waiting a second.
Prior art: Petals' `sequence_manager` bans a server that times out for a while and re-plans around it; vLLM's router
and SGLang's load balancer take a worker out of rotation on a health-check timeout rather than resending to it.

#### #540 — A chain is not planned because one machine COULD run the model whole, and nothing ever has it fetch it
`P2` · placement · **OPEN** (first fix KILLED as built 12-02; successor design `docs/plans/regional_chains.md` not built, waits on storage room) — 2026-12-02 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #540 · seen: Qwen3-30B-A3B, 2.0-4.4 tok/s over four computers on three continents

**Now:** `coverage::near_chain::plan_over` returns `Planned::OneRunsItWhole` when one machine's ceiling covers the
model, a run carrying never fetches (no whole copies, user 2026-09-28), so no chain is planned. The patch deferring
only to a HELD whole run was built (local branch `fix-540-chain`, never pushed) and KILLED 12-02: the real fleet
through the real planner gave AU 0-47 + a one-layer tail (~326 ms a token, ~3 tok/s) against AU alone 37.8 ms. The
lever is a chain inside ONE region of the asker. Its input shipped in v0.3.333: `NodeCapability::rtt_minima`,
`SharedState::pair_min_rtt_ms`, shown in `/api/admin/peers`. Fleet read 12-06: the four European computers 35-60 ms
apart, AU-Europe 285-380, Thailand-Europe 200-375, AU-Thailand 130. On 12-03 only AU could fetch (others full or
auto-manage off), so a region chain cannot form on this fleet.

**Next:** Build the `Reach::Region` pass only once computers with room join; first the near-chain simulator
(`docs/plans/regional_pipelines.md` § Stage 3) fed the MEASURED pairs above, then a live A/B of the 30B-A3B's route.

**Keep:**
- Design priced on the 12-02 fleet: AU 0-24 (card) -> this laptop 24-48, ~149 ms a token (~6.7 tok/s vs 2.0-4.4
  measured); the region's cards cover 40 of 48 layers, so the reply cannot flow. Regions: round trip <= 200 ms,
  complete linkage; no fetched run past 2/3.
- The branch `fix-540-chain` and its `probe_540_the_30b_fleet` test are the fixture for the design's kill test.
- Prior art: Petals' clients route over whatever spans servers chose (`block_selection.py`); Parallax places by a
  global scheduler; neither defers to a placement nobody will make.

#### #506 — Each card holds one contiguous run of a model, staggered for redundancy; a placed run is never moved to rebalance
`P1` · placement · **PARTIAL** — 2026-11-27 · built `coverage/card_ranges.rs`; history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #506

**Now:** Built 11-27: each card is planned the contiguous run its card holds (weakest window first, incumbency kept,
replica target counted); the download pass fetches only the run, prune gives back off-run copies, rank by MODEL where
every holder advertises `CARD_RANGES`. 11-30: planned by USE too (`wanted_on_cards`), a run sized by the card's budget
(`NodeCapability::card_budget_mb`), a queued run's lease kept while its card works (`RUN_QUEUED_FOR` 2 h), no run of a
model prune is cooling, an owner's own download first. Live node 11-30: 11 models planned across three cards, the 27B
all-card. Flow room fixes (11-27): a flowing forward's claim credits what its begin lets go; shared states counted
once (#1188); a captured level's scratch is one pair shared by every layer. The 27B flow over two cards stays out of
reach (US's [18,64) holds ~0.8-0.9 GB of states + ~0.65 GB store against 441 MB); it waits for 3-4 cards.

**Next:** Rebalance of a SETTLED run (Petals' 0.75 hysteresis plus a cooldown); then verify on the real swarm that
AU/BE fetch one run each of the 27B (`DIAG: card ranges planned`). Also next: drop the rollback copy after a forward
(medium risk).

**Keep:**
- Residual: (1) a settled run never moves; (2) plan stands down while a chain is planned; (6) disk too small for every
  model's run: the first plans keep theirs, no cross-model ranking by use; (7) processor nodes are not planned by use
  beyond a second copy (decided 11-30: carrying and near chains still need `asked_for`).
- A/B `SWARMLLM_CARD_RANGES=0`, `SWARMLLM_CARD_RANGES_FOR=asked`; feature bits `CARD_RANGES` 48 and
  `CARD_RANGES_BY_USE` 50 (not in `ALL`).
- Prior art: Petals `block_selection.py` (`_choose_best_start`, `should_choose_other_blocks`); Kafka's
  `inter.broker.protocol.version` (KIP-584); Kubernetes node Allocatable; Ceph `mon_osd_down_out_interval`.

#### #507 — A split's first segment kept its token table on the card: hundreds of megabytes read a few rows a forward
`P3` · memory · **BUILT 2026-11-27 — open: the residuals below** · history: also filed as #347 (2026-10-25, closed into this 2026-12-15)

**Was**: the first segment of a split loaded `token_embd.weight` onto its card — the 27B's 682 MB (Q4_K,
248,320 × 5,120): two of its layers, or the 0.8B guessing model beside them. 11-27 27l: here [0, 18)
was estimated 5,685 MB of a 6,507 MB budget and the 0.8B drafter fell to the processor; the US card at
[18, 64) then had 441 MB for a flow claiming ~483 (#506 residual (5)).

**Prior art**: llama.cpp keeps its input layer on the processor always — "there is very little benefit
to offloading the input layer, so always keep it on the CPU" (`llama_model::load_tensors`,
`dev_input = cpu`; `~/llama.cpp-ref/src/llama-model.cpp:1600`). We take it for a split's first segment,
and since 2027-01-01 for every untied model but a whole mixture (its experts need that memory) and a whole one of at most 2 GiB: such a one may guess for a
larger model, feeds its card-side picks back in, and reading each back would put a wait in every step
(`docs/invariants/inference.md` § "Every model with an output head of its own…").

**Built (11-27)**: `split::token_table_in_system_memory(is_first, is_last, tied)` — a first segment not
finishing the model, of an untied model — is the one answer for the loader (the table loaded on the
processor), its card count (`segment_weight_bytes`) and the pool's (`ModelWeights::segment`: the table
moves from `head` to `host_resident`). `SplitModel::embed_tokens` reads such a table where it is and
copies the rows up; a captured decode step is handed them made before the capture (`Prepared::Embedded`
— copied inside it, they would replay from a host address no longer holding the step's rows). A tied
table stays where the segment runs (a last segment's head; a block drafter's guesses read through it).
A/B `SWARMLLM_TOKEN_TABLE=card`. Tests `a_first_segments_token_table_is_counted_in_the_machines_memory`,
`a_first_segment_with_its_table_at_home_answers_as_with_it_on_the_card` (card, bit for bit, every step
after the recording captured).

**Residual**: (1) a coordinator prices a PEER's first segment (since 2027-01-01 a whole model there too) by the same rule, so an older peer leading
a split is offered one table's room too many on its card — its refusal re-plans, and it is gone once
peers run this release; (2) on the real link (11-27 27m/27n, here [0, 21) → US [21, 64), 8 replies)
the table read at home served every reply (n-gram loop 3.07-3.12 tok/s, against 2.9-3.0 at [0, 18) with
it on the card in 27l) — three more layers here, where the card had held 18 — but the 0.8B guessing
model still does not fit beside 21 of the 27B's layers (room for 19 beside its Q8_0, 20 beside its
Q4_K_M); at [0, 18) it does, and the flow then waits on the far card's memory (#506 (5)); (3) **the
planner does not hand the room out**: this node's room for a plan is read off the WHOLE model's cost
curve (`ModelProcessPool::segment_cost_curve` → `footprint_inputs(model, None)`, which keeps the table on
the card, as a whole model does), so a head is offered the layers it was before — the 14B A/B below read
`room_for=Some(19)` beside the 1.5B drafter in both arms. The curve charges every segment the token
table and the output head alike (a middle segment loads neither); a curve per position (first / middle /
last, as `RangeWeights::excess_layers` weighs a peer) would offer the room. ⚠ Not a walk UP from the
line in `local_layers_leaving`'s guest pass (#376 walks only down): its `first_range_mb` prices `[0, n)`,
and a split starting AND finishing here also loads the output head at its last range (~640 MB on the
14B) — an over-offer there is #376's failure (the drafter to the processor, no flow, half speed); the
planner fixes the positions only after this bound. **Measured on the 14B**
(t507, 2026-11-27 16:59-17:18Z, this card + AU's 3060, the 1.5B Q8_0 drafter flowing, the planner's cut
`[0, 16)` both ways, the copy store off, ABBA, 8 replies an arm): table at home prose 22.2-26.1 (median
24.1) and code 49.0-51.9 tok/s; on the card (two arms) prose 19.6-26.2 (22.2 / 23.4) and code 43.7-49.1
(46.0 / 48.5) — at the same cut a wash to slightly faster at home (no reply went wrong); arm 1 (home) is
not counted: its head's worker was a `[0, 26)` card/processor split and refused the flow (#508).

#### #483 — A tester's nightly on 0.3.300: the owner's 14B at a quarter speed beside a peer's model on the card, and two error names new to it
`P2` · field report · **PARTIAL** — 2026-11-20 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #483; field report 2026-11-20 (RTX 3060 12 GB node, 0.3.300)

**Now:** (a) FIXED 2026-11-20: the owner's ask takes the card from a model only the swarm used lately
(`WorkerHandle::idle_secs_for`, `owner_last_used`), and back-to-back owner asks move a split model back onto the card
(`handed_out_ms`, `HAND_OUT_GRACE`). (b) the 70B's refusals: D1 (a cold peer weighed as its spawn weighs it,
`fresh_load_room`, `NodeCapability::card_room_mb`), E (refusals worded by us, `PeerRefusal::in_our_words`,
`holders_refusal_for_the_caller`) and the cooling-holder wording FIXED 2026-11-20; the re-plan itself was right (the
16 GB laptop was cooling, #440). Field read 11-20: the 70B answered 3 of 3, 2.5-3.6 tok/s. (c)
`ModelIncompleteInSwarm` on the shared 14B: UNDETERMINED, no change in 0.3.298..301 explains it. (d) Gemma 4 12B's
guesser on ONE card gains nothing (prose 19.1 vs 18.4, code 22.9 vs 22.8 tok/s).

**Next:** (c) needs the tester's log or a recurrence ("No reachable node holds {span}": whole model = no holder, a
layer span = a gap). (d): measure the 12B's guesser split across machines, where the gains were measured.

**Keep:**
- Residual (a): a tenant mid-reply when the owner asks is never preempted (#93); the owner's request is promoted at a
  later ask. Revisit only if a field report shows it. A/B `SWARMLLM_COLD_LOAD_PRICE=driver`.

#### #482 — A restart forgets every peer's measured speed, and the first replies after it take routes through the slowest peers
`P2` · speed · **NARROWED 2026-11-20: the measured case was not a restart (→ #484)** — 2026-11-19 · history: none

> **Corrected 2026-11-20.** The comparison below does not show what it was read as. Every figure it would restore
> EXPIRES ten minutes after its last sample (`peer_speed::RANKING_STALE_AFTER`; the whole-prompt floor after an hour),
> so a node up for hours prices a model it has not run for ten minutes from the priors too: at `tier_1119n` (no
> restart) the 27B's first plan read `observed_ms_per_layer=None` and `observed_delegated_ms_per_layer=None` for every
> candidate, exactly as at `tier_1119p`. What differed was Australia's card: 26 of the 27B's layers offered at `n`, 4
> at `p`, where the 35B-A3B had just run WHOLE there and, likely, its idle worker was not yet offered (#484); the
> slow 160-token asks after it were #481 (5)'s re-plan failures on 0.3.300, fixed in 0.3.301.
> What is left of this item: a restart within ten minutes of a model's last reply (an update during use) loses
> figures that would still price it — about one reply priced from the priors per model in use, per update.

Every figure the planner learns about a peer (`PeerSpeed`, `ModelSpeed`, delegated runs, hop reports, split
rounds) lives in memory only, so a restart — every auto-update restarts every node within minutes — plans from
priors again. **Measured 2026-11-19 on the live node's identity, the same six popular models, the same asks
(`~/swarmllm-gate/tier_1119{n,p,m}`)**: v0.3.300 after hours up (`n`) ran Qwen3.8-27B whole in Australia at 4.6-5.3
tok/s and Gemma 4 31B at 2.0-2.1; the SAME binary restarted (`p`, 20:19Z) split the 27B four ways through a
processor in Italy 390-400 ms away, **1.25 tok/s after five attempts**, and Gemma 4 31B five ways (here, Australia,
Proxmox, Italy, here); main restarted (`m`) did no better on Gemma 4 31B (0.9-1.1 tok/s, four ways) and 3.3-3.5 on
the 27B. Every candidate read `observed_*=None` in the plan. Prior art (#91 (2k)'s, read 2026-11-01): Ledlie,
Gardner and Seltzer advise beginning "where it left off"; Serf persisted its coordinates and stopped
(hashicorp/serf#489-#490) after a stale one stuck "essentially forever" (#487) — so a restore validates, keeps a
figure only with its age and sample count, and lets a fresh measurement replace it at once. Tor keeps its
circuit-build-time histogram (`CircuitBuildTimeBin`) in its state file across
restarts, RESETS it when the loaded count disagrees with `TotalBuildTimes` (a corrupt file), and shuffles the loaded
times so old ones still expire in order (`circuitstats.c`, read 2026-11-19) — a restored figure ages as a live one.
Mapped 2026-11-19
(read-only): split rounds ALREADY survive a restart (`SplitRounds::persist` / `restore` through `RecentByModel`, tree
`measured_here`, a `counted_as` field voiding a record counted another way; saved on the shutdown drain beside
`persist_peer_exchange` in `daemon/mod.rs` and on the health tick, restored at `SharedState` construction). What does
not: `metrics.peer_speed` — `DashMap<NodeId, PeerSpeed>`, a `ModelSpeed` per model holding the decode EMA and its
samples, the two-term `LinearFit` sums, the delegated EMA and samples, the prompt rate (no count) and the whole-prompt
floor — plus the peer's delivery ratio and `PeerInfo`'s goodput (from the network manager's per-`PeerId` estimator).
Every age is an `Instant`, which cannot be saved: a record needs a wall-clock stamp, and the health monitor evicts an
entry unused for `PEER_SPEED_MAX_AGE` (an hour), so a restored one obeys the same hour. ⚠ A `DecodeSteps` figure holds
OUR round trip at the time (#481 (1)), so it is saved with that latency and corrected against the latency measured
after the restart, not taken as is. Next: one `measured_here`-style tree for `ModelSpeed` (counts and fit sums, never a
failure streak, `counted_as` from day one), validated (finite, inside the clamps, else dropped) and aged by its stamp;
a rig that restarts the node between two identical runs (`tier_1119p` against `tier_1119n` is the shape).

#### #481 — A peer that holds a popular model whole was passed over for a split through it 8x slower
`P1` · routing · **PARTIAL** — 2026-11-19 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #481; #3 (j3), #3 (j4), #469, #10, #458

**Now:** Qwen3.6-35B-A3B went to a split at 4.3-4.5 tok/s though Australia held it whole (35-36). FIXED: (1) on main
2026-11-20 (a split is priced a token a round when its first segment's worker refused its guessers; a card-held MoE
layer priced by its experts' share, 0.281; Australia whole then delivered 33.9-37.4 tok/s, all three asks handed over
whole); (3a) in 0.3.301 (room beside the card for the BLOCK drafter); (5) in 0.3.301 plus the same-night residuals (a
split's other ranges kept room at the spawn; growth priced at the mean layer, head charged once; pool's reusable bytes
counted: rig run 2, 4 of 4 answered, 5.3-9.0 tok/s). (4) diagnosable: `NodeCapability::inference_held_because`. Open:
(2) set aside, (3b) thinking-on reply vs prior.

**Next:** (3b): measure once (3a) has run. Left in (5): the refit (#365) eats the guesser's room; a
hold set by up-front admission alone is not released (needs the ATTEMPT told apart); a worker resident whole for the
first range still refuses the tail's growth. (3c) is on main (12-22): the guess head's block and hot rows sit on the
card in room that stands free, and a guess costs 1.9-2.5 ms there against 11-15 ms in system memory; field read after
the release. Its price in the plan is still one figure wherever it runs.

**Keep:**
- Dropped: ski-rental credit for Australia's load (the whole vertex never reached the search; not shipped). Dropped:
  the guess-head room patch `guess_head_room_aside.patch` (tail ran HERE, 0.96-1.0 tok/s) until (5)'s tail was fixed.
- A/B: `SWARMLLM_MOE_BESIDE_PRICE=processor`, `SWARMLLM_SPAWN_LEAVES_PLANNED=0`, `SWARMLLM_CHARGE_GUESSERS=0`,
  `SWARMLLM_GROWTH_PRICE=line`, `SWARMLLM_SHARE_OUTPUT_HEAD=0`, `SWARMLLM_GROWTH_REUSES_POOL=0`.
- Unproven: (a) is checked only by unit tests
  (`a_split_whose_worker_refused_its_guessers_is_priced_at_a_round_a_token`).
- Prior art: SmartSpec (arXiv 2406.14066) prices no speculation as plain decode; Fiddler (arXiv 2402.07033) prices an
  expert in system memory as the processor reading its weights once a token.

#### #681 — A run held PARTLY on a card still keeps 15% of it free, where one wholly on it keeps 1 GiB
`P3` · split speed · **NARROWED** — 2027-01-02 (was: a 27B's far card left its last layers to its processor) · #481, #365, #628; evidence: `docs/invariants/memory.md` "A run wholly on the card keeps 1 GiB free"

**Now:** a run wholly on a card keeps 1 GiB of it free (`kv_budget::CardHolds`, 12-22). Seen on the real link 2026-12-28: Australia's 12 GB
card held 43 of 43 layers of Qwen3.8-27B with 1,004 MB left, and answered a check in 43 ms (median 49-57 over that day's checks of 1-14
rows) where it had taken 60-125 with two layers on the processor (`~/swarmllm-gate/n1229/sides/ab.jsonl`).

**Next:** not seen yet: a prompt of a few thousand tokens read by that copy without a refusal for room. Then the same 1 GiB for a PART on the
card: measure a long prompt on a 12 GB card WITH processor layers first (`Mlp::copied_block_tokens` would have 410 MB
for its copies against 683 on 8 GB).

#### #683 — A position more in a check of the 27B costs 6 ms of link, most of it the row that comes back
`P1` · split speed · **PARTIAL** — 2026-12-22 · #481 (3c), #648, #652, #435

**Now:** on main since 12-22: a guesser's rows come back packed at 5 bits a value (`block_draft::packed`; 65 KB → ~24 KB a
code round of the 27B between this laptop and Australia), and a split's guess head may guess 16 a round, not 8, priced
by its depth curve: 45-57% of that split's code rounds had kept all eight. Both ends must run the release for the rows.

**Seen on the real link 2026-12-28**: the rows come packed (3,520 bytes each) and a position costs about 2 ms of link (median slope over 222 checks; resampled
1.0-3.3, for few were wider than 5), 4.0 unpacked before. No arms in turn yet, so how much of that is theirs is not known.

**Next:** the packed rows on the real link, now that Australia's card works in splits again: `SWARMLLM_PACKED_GUESSER_ROWS=0` against unset, ABBA
in one binary, the same asks (`real/run.sh`, `fit.py`: 4.0 ms of link a row unpacked). The deeper guesses are read there
(12-22, with the head on the card and longer copies: code 11.6 → 15.9 tok/s, a copied passage 14.8 → 25.2).

**Keep:** no feature bit was spent (one is left of 64): the ask names a layer no model has, which an older segment passes over.

#### #682 — Parts come and go across the fleet, and two causes are only read in the code
`P1` · storage · **PARTIAL** — 2026-12-22 · #666, #533, #620, #642

**Now:** on main since 12-22: a part this computer's own rules gave back is not fetched straight back, whichever pair
of rules disagreed (a day as one more copy; three hours, doubled per give-back, where wanted here), and every peer
says which parts it took and gave back, and by which rule (`NodeCapability::part_moves`).

**Next:** the first morning after the release: `examples/fleet_report.py` on this node; a part that appears both ways
names the rule at fault. Two shapes to confirm or drop by it: a fetch that itself carries the disk past prune's 0.95
line (its size is counted, other fetches in flight may not be), and the origin's retry of a part peers failed to send,
which weighs the disk as it stands and not the room it kept (`complete_pending_shard_fetches`).

**Read twice, and built 2027-01-01 (on main):** a full card in Australia gave up a quiet Llama 3.2 3B run for room, 12-31 and 01-01, and fetched parts of
it back 2 and 45 minutes later, once the other model's run had stopped. A part of a run was exempt from the hold unless the storage limit had taken it; now it
waits three hours whichever rule took it (`docs/invariants/memory.md` § "A part given back is not fetched straight back"). **Read after the next release:** no part
of a planned run comes back within three hours on any peer.

**Keep:** the hold never covers a hole, a part nobody holds, the parts needed to use the swarm, or the owner's models.

#### #550 — A full computer holds the first ten parts of twenty models, and the swarm can run none of them
`P2` · placement · **BUILT — field check left** — 2026-12-05 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #550; #618 (the first shape's likely cause); #427, #389 (a)

**Now:** Three shapes found on the live swarm, the Mac mini holding exactly parts 0-9 of ~50 models, a roomless Linux
node holding the only servable copies, and elected carriers whose own prune gives no room. The first shape's likely
cause was a part range of 0-9 that prune kept as an operator's choice (#618, ignored since v0.3.351). Built:
carrying counts a holder by the room it published (`NodeCapability::ram_room_stood_mb`, v0.3.347); the planner's
ceiling is held to room had lately (v0.3.348; verified on the live node); card ranges and near chains use the same
rule; a carrier's part asks room as `RoomFor::Carried` and takes every copy the advertisement counted (12-18, built;
release not stated). On the fleet no computer has free disk for the 70B (Australia and the Mac are full).

**Field read 2026-12-21** (the 12-18 take shipped in v0.3.354; Proxmox's journal 12-19 → 12-21): the Proxmox node,
elected to carry the 35B-A3B, logged "fetching parts of it to carry it" (12-20 03:23:46Z), asked part 0 as
`RoomFor::Carried` the same second, and holds it; no "made no progress" since .354 (the one line, 12-19 03:19Z, ran
.353). The 35B answers (#572, closed). **Next:** AU's 14B card run before/after; the 27B needs no carrier (the TH and
AU cards hold it).

**Keep:**
- A/B switches: `SWARMLLM_CARRY_BY_ROOM=0`, `SWARMLLM_CARRY_BY_GAIN=0`, `SWARMLLM_PLAN_BY_ROOM=0`,
  `SWARMLLM_CARRY_TAKES_PROMISED=0`.
- Rig `examples/carry_test.sh` (`S_MEM=3072`, `S2=1`): by room the second request was 200, by ceiling 503.
- Dropped before commit: ranking a machine whose FREE room holds the plan first (free room counts a part while
  written, the plan only once it lands, so two carriers fetch). Fallback if the take costs AU's 14B its card cover:
  bound the take to placed copies whose model keeps another all-card cover.
- Not built: a second root-cause read of the Mac's own log (which fetch cycles made the 0-9 prefix) stayed
  UNDETERMINED.

#### #452 — Full computers keep parts of models the swarm never runs, so the models people use find no room
`P1` · placement · **BUILT — field check on the fleet open** — 2026-11-14 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #452; #389 (d), #400, #401, #246

**Now:** Built on main: the swarm-use pool (`AutoShardManager::unused_verdict`, from `NodeCapability::models_served`,
not HuggingFace), all-or-nothing room (`prune::room_this_pass_could_make`), a usable gate, a quiet model COOLS (keeps
two copies) before it goes, an owner's download lapses after unused time on a full disk, "Stop keeping it for me", and
(12-17) the storage limit is a ceiling (`prune::copies_past_the_ceiling`; a model worth a third more takes room down
to one other holder; one value per model, `coverage::model_value`). The #400 completer now asks `someone_runs` (fixed
12-17, A/B `SWARMLLM_COMPLETE_ONLY_RUN=0`). Field read 11-19: an auto-managed Proxmox node prunes as designed
(pressure stayed 0.90-1.00, so the low-water stop is not needed). Open: (a) the field check of the 12-17 ceiling; (b)
a model pruned to no holder for ROOM leaves no give-back record; (c) an owner's request for a model nobody holds
counts only here; (d) SCALE: only CONNECTED holders are asked.

**Field read 2026-12-21 (Proxmox's journal 12-19 → 12-21, v0.3.353 → .356):** (a) the ceiling fired twice
(`gave back a copy past this computer's storage limit`, Gemma 4 12B, use rank 0, 12-20 12:56Z) and the node stood
under its limit by the next pass (disk 79%, pressure 0.90). A spare copy went with two holders only where the use
rule lets the SECOND cooled copy go for room a wanted part asks (Ornith 9B for the 35B's chain part, 4 times; an origin
could give it back). On .356 the card plans held still all morning (Proxmox's 35B run `[21,28)`, 27B `[39,47)`). The
12-19 04:50Z give-back and re-fetch of seven 35B parts within 8 minutes was #631's verdict flap, on .353 before its fix.
22 room give-backs in two days, ~10 GB, each a spare copy (3-5 holders) toward a model asked for. (a) stands
confirmed on Proxmox; the US node's journal is out of reach.

**Next:** For (d) at a few hundred nodes: a gossiped served-day per model, not a wider "cannot say".

**Keep:**
- Windows: quiet 1 day (pressure >= 0.8) / 2 days below, all copies at 7 days; owner fetch lapses after 30 days unused
  at pressure >= 0.8.
- Reopen trigger for a low-water stop: a full computer falling below ~0.5 in one pass, or a model given back under
  pressure and requested within 14 days with no holder left.
- Prior art: Scarlett, Cohen-Shenker, Petals 0.75 margin, kubelet GC, TinyLFU, HDFS-11295, Kubo `StorageMax`; evidence
  `docs/invariants/memory.md`.

#### #250 — A model held whole here, which the card holds only part of, can be routed through peers at a fraction of local speed
`P3` · routing · **NARROWED** — 2026-11-06 (was P1 PARTIAL since 2026-10-12; every contributor is fixed or the setting working as designed) · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #250; report #035 (a tester, RTX 3060 12 GB, v0.3.232-.234)

**Now:** The 0.1 tok/s Qwen3-30B-A3B detour had several contributors: the soft-unload (#248, closed), a model-blind
layer price (fixed v0.3.236: `NodeCandidate::layer_work`, per-(peer, model) speeds), the prompt priced on the
processor prior (fixed since 2026-10-25, per device), an idle model holding the card (#249, closed), and a stale card
reading at planning (closed 2026-10-15, report #036). Report #036's detour route was "start and finish on this
computer" with privacy on keeping the ends here: the setting working as designed (dropping privacy for a slow route
was researched and rejected). The report's own shape (a 12 GB card, peers abroad, a 2,728-token prompt) was never
reproduced; rigs on v0.3.236 planned alone.

**Next:** Nothing to build; reopen if a report shows a hybrid route out-priced by a split again. Unknown: whether
#165's notice reached the owner who hit the privacy detour.

**Keep:**
- A/B `SWARMLLM_LAYER_PRICE=reference`; test `a_light_layer_is_not_sent_a_round_trip_away_for_a_faster_card` (red
  without the factor).
- An explicit `max_ram_mb` binds the owner too (#266): "16000 MB allowed" refusing 8 layers was the setting working.
- Prior art: Petals measures throughput per model; Ollama re-reads GPU and system memory before each placement.

#### #237 — A peer's room for a conversation is not advertised, and the hand-off counts the prompt only
`P3` · routing · **OPEN** — 2026-10-08 · history: report #005 (a tester, v0.3.230 code); related #194

**Re-ranked P2 → P3 on 2026-10-09, from what could be measured.** This node led ONE request in
the first ~10 h of v0.3.231, so its log cannot count the swarm's refusals; the user-visible failure
of #005 — a reply cut off mid-stream — is CONTINUED on another computer since v0.3.231 (#236,
`router::continuation_after` covers a peer's mid-reply refusal); #235 removed the room's most common
thief; and since #194 a card holds three times the positions in the same memory, and a coordinator
prices a peer's prompt cache as the peer keeps it (`features::KV_HALF_ON_CARD`). What remains is a
hand-off that wastes its first attempt. The shape below still stands if refusals are seen again.

The coordinator handed a 30B whole to a peer advertising `free_vram_mb=7598` and priced it at
48 layers (`max_hostable_layers`: the PROMPT's KV per layer against the advertised free memory)
while that peer's worker admitted conversations against a 469 MB KV budget. Nothing in
`NodeCapability` says how much conversation memory a peer's worker for a model would give, and
nothing reserves the REPLY on the coordinator's side (the worker itself reserves
`reply_reserve_positions` — at most one 512-position quantum — at admission, and claims the rest
as it grows). Petals' server publishes `ServerInfo.cache_tokens_left` and its client routes with
`cache_tokens_needed = max_length` (prompt + new tokens): a server without that room is
PENALISED (`alloc_delay`, 10 s on the edge), not excluded (`client/routing/sequence_manager.py`
`_has_cache_for`). Shape: a `#[serde(default)]` figure per resident model
(`ResidentModelLayers`, which is already gossiped) — the positions its worker would admit now —
reported by the worker over IPC; the hand-off and the search charge prompt + reply reserve
against it, and price (not bar) prompt + `max_tokens` beyond it, the stale-figure argument
Petals makes. #235 removed the way that room most often vanished (finished conversations kept
for the worker's life), so measure how often a refusal still happens before building this.

#### #372 — A head that holds a 70B whole, and advertises room for it, declines to lead it for memory
`P2` · routing · **PARTIAL** — 2026-10-29 · history: `docs/invariants/scheduling.md` § "A split none of which is ours is LED by its head" ("A decline is remembered")

Llama-3.3-70B, v0.3.261: the Australian RTX 3060 (`aa3d1e66`) holds all 80 layers, has
`[0,70)` loaded, publishes `max_hostable_layers=80` and room for 24 more. Handed a split to lead
(`aa3d1e66 [0,70) → 99aafc41 → 96842635`), it declined within a second: "needs about 36798 MB
of memory: 34330 MB of weights, 2208 MB of KV cache… budget allows 32620 MB… 70% of [46663 MB
free]". Driven from here, the same node serves `[0,70)` as a segment. The KV figure is 69 layers'
(f32, 4096 positions), so its own plan put ~69 layers in its memory with its card holding ~11 —
not the plan it was handed, and past its own live budget. **Shipped (requester side):** a decline
is remembered per (head, model) and both the hand-off and the planner's led pricing ask it
(`SharedState::peer_may_lead`) — every request no longer pays the decline and drives a plan chosen
for being led. **Shipped (head side, the cause by arithmetic):** the planner counted the idle
`[0,70)` worker's ~27 GB WHOLE on top of a live budget that is 70% of what is free; the spawn,
after retiring it, read 0.7 × 46,663 = 32,620 MB — the refusal's own figure.
`RamBudget::after_unloading` now prices the unload as the spawn reads it (`docs/invariants/memory.md`
§ "What the unload gives back"). **Left:** (1) the field check after the release — that head leads
a 70B within 32.6 GB or plans it elsewhere; a stale card reading (a smaller, ~2.7 GB divergence a
code trace also found: `card_budget_for_planning` keeps the stored budget while a worker lives)
may remain. (2) The request that meets a decline still drives the led-priced plan; a re-plan
inside it needs a retry class the router takes on every attempt.

#### #3 — The routing cost model mis-prices a split by regime: a chain its head leads priced as if driven from here, a long reply under-priced by its length, speculation unpriced
`P2` · routing · **OPEN** (most sub-items (a)-(j5) fixed; a few residuals below) — 2026-09-08 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #3; archive row #3 and § "The routing cost model's network term overestimates a boomerang"

**Now:** Fixed and released: reply passes capped by `max_tokens` and set to the model's mean recent reply length
(.243), a led chain priced by its hops (.243), a peer's prompt cache credited (.244), drafter gain priced (.244),
led-chain load and per-worker decode figures (.244), figures kept across restarts (10-29), unmeasured-peer round trip
(10-29), back-to-back segments, split cold start and the unsplittable whole-model range (j1, j3; v0.3.286), (j8) the
far end reading from disk (verified on the real link 11-14, ~29 tok/s hand-offs), (j13) wait for card memory back
(`await_memory_back`), (j15) slice of a loaded copy priced at the copy's placement. Open: (a2) a chain this node
drives through chaining peers still priced a round trip per segment; (h) the 70B's round compute prior (a check of K
rows records no sample); (j2) this node's own first load charged 10 s/GiB until timed; (j6) a fresh node prices a
hand-off from the peer's stated 45 tok/s against 24 delivered; (j13) a reload after a real retirement on a far
computer (seen again 11-20 on AU, cause UNREAD: 39 then 29-30 of 43 layers on the card); (j16) a forward queued behind
a peer's load ahead reads `layers_from=loaded load_ms=0`, not built; (g) a cold 3,718-token prompt priced 3.6x (read
again since #707), and a mixture-of-experts layer beside a card still priced to read a prompt at a processor's ratio.

**Next:** Log a cold request's per-segment prompt terms at `info` and compare each with its segment's time (g). For
(j13): on a far reload read `card_free_at_load_mb` (now recorded by `ask_tier.py` as `peers_loaded`) and the `DIAG: a stopped worker's card memory`
lines.

**Keep:**
- `ASSUMED_FORWARD_PASSES = 64.0` in `scheduler/parallax.rs`: the structural claim is settled; do not tune the
  constant.
- Fit script `examples/split_cost_terms.py` over `request complete ... predicted_terms=`; collect, do not tune.
  `real_link.sh` TAG runs.
- Per-term fit 10-15: warm with per-visit term 0.78, warm with `net:0` 1.53 (under-priced), cold 0.52 (fixed), drafter
  arms 0.39 (fixed).
- Measured: on a split of a 27B the hybrid hand-off beat card-first loading (6.16/5.69 vs 3.88/3.41 tok/s); an
  all-card 27B needs ~64 card layers across computers. Unverified: `max_hostable_layers` read 97-103 cold /
  `Some(145)` for 32 layers.
- Prior art: Petals' edge pricing, Ollama `waitForVRAMRecovery`; gates turning `parallax_partial_ranges` on (#180).

#### #180 — A node holding the whole model takes every request for it; partial ranges stay off by default
`P2` · routing · **PARTIAL** — 2026-07-28 · history: archive § "A node holding every shard monopolises the model"

Delegation to a faster GPU peer shipped (2026-08-18), with the delegated-versus-mid-chain cost
split (2026-08-20). But `inference.parallax_partial_ranges` defaults false (forced on only for
`encrypted_pipeline`): measured splits were slower (12.0 s vs 10.2 s median), so a busy or
slow sole holder keeps all its requests — no load spreading, no standby for a sole holder.
Re-run the A/B (whole vs split, including a prefill-dominated 585-token prompt) now that
`observed_delegated_ms_per_layer` and per-token mid-chain charging exist, on a real
multi-node swarm (confirm the PID changed and `segments=` in the log), and flip only if the
split wins. Also feed observed per-layer latency into `compute_segment_timeout` instead of
the fixed 2 s/layer guess. Depends on #3. **With it off, the GREEDY fallback plans every split
whose holders overlap** (whole ranges A 0-21 / peer 3-28 have no chain: 16 of 16 plans in
2026-10-10's #10 rigs), so greedy's pricing is the pricing those splits get — it gained the
cold-load charge that day. **On for one case since 2026-11-13, in v0.3.286-alpha** (#3 (j1)):
where this node holds every layer and its card runs only part of them
(`scheduler::shares_what_its_card_cannot_hold`). With #449 the peer serves its share from its whole
copy; on the real link the explored splits ran code 24.1 and 16.5 tok/s against 11.0-17.0 with it
off (`real_link_j1drafter`). The general flip still waits for the A/B above. The same rule for a PEER holding the whole
model with part of it on its processor was measured against on 2026-11-15 and not built (#3 (j15)): its slice is a
view of the copy it runs, so the processor share stays (2.5-3.1 tok/s split against 5.2-5.7 handed over;
loaded card-first, 3.2-3.9 against 5.7-6.2).

#### #449 — A computer serves only the exact layer range it loaded, so a part of a loaded model is loaded again
`P2` · routing / spreading the load · **PARTIAL** — 2026-11-13: built and released in v0.3.285 (published 2026-11-13 16:21:16Z)

A model worker keyed its loaded ranges by `(start, end, tp)` and ran every layer it loaded, so a
peer with a model loaded whole that was planned `[22..48)` read 26 layers from disk again and held
them twice (report #021: 19 of 48 layers, ~3.4 GB of a 14B; the real link 2026-11-13: #3 (j1)'s
peer loaded `[0..25)` beside its resident `[0..48)`, first token 4.4-4.6 s against 0.4-0.6), and
the planner rightly charged it as a cold load. **Built 2026-11-13** (`docs/invariants/memory.md`
§ "A worker serves any run inside a range it loaded"): a run inside a loaded range is a VIEW of
that copy (`split::view::view_of` — the weights shared, its own KV key, graphs and masks), the
daemon charges nothing for it (`WorkerHandle::serves_segment`), and the planner credits it
(`HeldRange::serves_slices`) for this node and for a peer advertising `features::SERVES_SLICES`
(bit 42). Prior art: Petals' `handler.py` (a server runs exactly the blocks a request names of
the ones it hosts, with a cache for those alone). A/B `SWARMLLM_ELASTIC_SPANS=0`; rig
`split_rig.sh slices` (2026-11-13: B served `[12..22)` of its loaded `[0..22)` with no load and the same
reply; with the switch off it loaded the run from disk beside its whole copy). **Hardened the same
day**: a forward for a contained run names the charged range it is counted against
(`IpcForward::served_from`), and the worker loads that range and serves the run from it or refuses
— never the run on its own, which overlapping runs could stack past the charge; and a copy keeps
at most eight views (`view::MOST_VIEWS_A_COPY`), the least recently used one not in use giving way
(in use: a conversation holds it and used it within 30 s — security review 2026-11-13), a run refused
where every one is in use (prior art: vLLM's fixed `cudagraph_capture_sizes`); a tensor-parallel
share inside a charged range is charged as itself (`process_pool::RunShape`), as before.

**Residual**: (1) ~~a peer serves slices only once it runs a release carrying this~~ — every
peer ran v0.3.285 by 2026-11-13 16:41Z, and the 3060 served `[0..24)` of its whole copy to #3 (j1)'s
explored splits with no load (its prompt pass 577 ms); #180's general A/B remains there; (2) tensor-parallel ranges
still load as themselves;
(3) a view's prompt-cache entries are its own, so a conversation a split stored under `[0..25)`
is not found by a whole-model request on the same copy (as before).

#### #129 — A model a few MB too large for the card is sent on a boomerang across continents
`P3` · routing · **PARTIAL** — 2026-09-27, narrowed through 2026-10-08 · P2 → P3 2026-12-21 (re-ranked) · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #129

**Now:** Shipped: the planner asks the device the LOADER would use (v0.3.226); the fit verdict counts what admission
would reclaim (v0.3.227: cold Coder-7B local in 11.0 s against Italy 46.5 s); a cold candidate's load is priced
(`parallax::vertex_cost` `cold_load_ms`, `NodeCapability::model_load_ms_per_gib`) and a cold load is waited for
(`pipeline::LoadAllowance`, v0.3.230); a model that fits only as a card/processor split is priced as a split
(`PipelineScheduler::local_speed_off_the_card`, v0.3.231). Left: the prompt pass keeps the processor's prior for a
split (worked in #250); a remote hop's network is charged per segment, not per crossing (regional-pipelines plan).

**Next:** Re-read a cold 7-8B's route on the live node WITH peers on a release carrying all of the above (a cold 7-8B
peer should lose to a warm one or to a truly cheaper local route); the field reading with peers has not been recorded
since .230.

**Keep:**
- Do not tune `ASSUMED_FORWARD_PASSES` (#3). Unmeasured cold-load rate is charged `UNMEASURED_LOAD_MS_PER_GIB` (10
  s/GiB).
- Benchmarking note from a tester: a first-touch reply reads ~3x worse than steady state (cold 19.7 s vs warm 5.2-6.3
  s).
- Prior art: ServerlessLLM (OSDI '24) schedules on each server's measured loading speed.

#### #192 — Nothing routes on the distance between two peers
`P2` · routing · **PARTIAL** — 2026-09-02 · absorbs archive § "Speeding up inference BETWEEN nodes" ideas 3 (ring decode) and 4 (peer-to-peer RTT); plan: `docs/plans/regional_pipelines.md`

A split is only fast when its machines are close (0.35 tok/s Thailand↔Italy against 6.76 at
18 ms). `ack_srtt_ms` measured on real forwards already feeds the coordinator's view of its
own links, and network coordinates exist (`swarmllm_types::netcoord`), but no plan prices
the A↔B hop between two peers in a chain — a 2× swing. The design and its order live in
`regional_pipelines.md` (coordinates → a `predicted_rtt_ms` consumer). ⚠ Until a consumer is
validated, coordinates may EXCLUDE the far half but must not ORDER the near half. A true
ring (the tail hands each token straight to the head) would save one more leg per token
beyond the delegated split (#143, shipped); revisit only with measured peer-to-peer RTT.

**Placement by distance — phase 1 built 2026-10-21** (`auto_manage/coverage/near_chain.rs`,
plan § Stage 3): nearby machines (measured ≤ 30 ms) plan one chain alike for an asked-for model
none of them can run whole, and each fetches and keeps its segment; chosen by simulation
(`examples/placement_sim.py`). **Verified end to end 2026-10-21** (`examples/near_chain_rig.sh`):
a near machine fetched its part and, once it gave back the layers it held loaded outside its
segment (`near_chain::loaded_outside_near_segment` — routers price a peer's room beside what it
has loaded), the next 160-token reply ran over the two near machines in 13.9 s against 36.8-41.4 s
split with a far one; the control (`SWARMLLM_NEAR_CHAIN=0`) fetched nothing. Residual: the field
read on this machine + the LAN box (the `DIAG: fetching this computer's part of a chain of nearby
machines` line, then a split over them), and phase 2 — published near lists — only if the field
shows neighbourhoods that overlap without coinciding. **Security review 2026-10-21 (v0.3.247)**:
two of four findings fixed in v0.3.247 — loaded layers are given back early only once every
machine HOLDS its segment (a peer's fetch is its own word, `chain_held_by_its_machines`), and an
unchosen model with its safety training removed is planned no chain and no header
(`may_plan_a_near_chain`). Open, both Low: (a) a peer within 30 ms can steer which of an asked-for
model's parts this node fetches, inside the owner's disk budget — the plan trusts its
neighbours' holdings as every router does; since #346 (v0.3.254) a far chain widens that to any
peer in scope where the near machines cannot carry the model, and keeps its segment at any disk
pressure, as carrying has always trusted any holder's word — still one segment within this
node's ceiling, of a model somebody asked for and trusted; (b) ten near machines (`MOST_MACHINES`) make the
exact plan up to ~10^7 memo steps, once a `CHAIN_ANSWERS_FOR` minute per model, on the
download pass — measure it before bounding it.

#### #779 — A home computer without a card: guess for the reply, or hand it to the home computer that has one
`P2` · perf-split, placement · **OPEN, guesser NOT to be built** — 2026-12-26 · seen: the user (home computers as guessers where they cannot compete on layers, far cards to fill) · related: #560, #752, #143

**Decided** (design debate, then measured): the job goes by measured figures, in this order. (1) Layers: cards first, home or far; a home processor only what no card in reach holds. (2) The end of the model: the lowest measured end (#777). (3) Leading the reply: where the asker has no card and a trusted
home computer with one can run the first layers. (4) Guessing: the asker's card, its processor, then a faster home computer. (5) Nothing, where no job gains 10%.

**A home processor guessing for a computer that asks is not worth building.** The home server's i5-10500T takes 19.5-20.3 ms a word with Qwen2.5 0.5B Q8 and 37.3-37.6 with Qwen3.5 0.8B (alone and offline, `~/swarmllm-gate/n1226day/homeguess/RESULT.md`); the laptop's own processor takes 15 (`docs/invariants/inference.md`), and is as idle during
the trip. Guessing the round after next during the trip gained 9-14% where measured (`docs/plans/faster_than_local.md`), half of it the card staying clocked.

**Open, what the debate added: leading.** Mistral 7B with Australia ran 20-24 tok/s on prose and 27-34 on code started from this laptop's card, 10.0-10.3 and 12.2-12.7 from its processor. `remote_generate::delegation_eligible` hands a reply over only where the asker holds none of the split. To measure: the home server asks, holding the
first part, this laptop leading or not. Asked for its routes on 12-26 it starts almost none itself: gpt-oss-20b, Mistral 7B, Llama 3.1 8B and the 14Bs go whole to Australia, the 27B is led from this laptop; only Gemma 4 12B began there. Traps: every home asker handing to one card makes it the queue (price its load); the leader reads the prompt, so never under prompt privacy or outside the pool's trust.

Prior art: PEARL (2408.11850) drafts during the check on a second device; its gain needs a drafter whose whole window is kept, 5% of 7-word windows at 0.65 a word. Petals and prima.cpp give a slow device fewer layers, not another job.

#### #560 — Nearby machines are chosen for being near, not for being faster: a near chain is never priced against a far one
`P2` · placement · **PARTIAL — phase 1 SHIPPED in v0.3.335 (2026-12-07)** · seen: the user ("if a user has nodes within a LAN it should utilize them based
on speed vs using wan devices, or it should intelligently split between") · history: placement by distance above (#192,
#346, #318, #356)

What already goes by speed: a REQUEST is routed by the priced search over whoever holds the layers — measured per-layer
speeds, a visit's cost, the passes — so a LAN holder wins where it is faster and a mixed chain where that is cheaper
(`docs/invariants/scheduling.md`). What does not: which parts nearby machines FETCH. `compute_near_chain`
(`auto_manage/coverage/near_chain.rs`) plans over the machines within `NEAR_RTT_MS` (30 ms) first and takes that chain
whenever they can carry the model; `Reach::Far` (every machine, hops off the published coordinates) is planned only when
they cannot, or one machine runs it whole. So (1) a near chain running most layers on processors is fetched even where a
far chain on cards prices cheaper per token — the near-first rule dates from 2026-10-21 (a split at 18 ms: 6.76 tok/s,
Thailand-Italy 0.35), before a drafter's tree flowing from the far end made far splits fast (#411: a 14B over this
laptop and AU writes 52-58 code tok/s); (2) every near hop is priced at the 30 ms bound (`NEAR_HOP_MS`), not its
measured round trip, so this laptop's 1 ms hop to its LAN box costs a token what an 18-30 ms one does. **Seen here**
(`node.log`, 884 plans 11-07 → 12-06: 849 `reach=Far`, 35 `reach=Near`, every near one this laptop `225e6fe7` + its LAN
box `96842635`): Gemma 4 12B near at 110-149 ms a token with 1-9 processor layers — the case it was built for — but
Qwen3-14B and Qwen2.5-14B near at 417-421 ms with 40-48 processor layers (every layer, the laptop's card counted out),
taken because the two COULD carry them. **Corrected 12-07 by the design review**: those were the episodes with the
laptop's card counted out; in the normal state AU's card holds both the 14B and Gemma whole (`card=40` of 40, `48`), so
the far pass plans nothing to compare. The live exposure is the 27B: the pair carries 63 of its 64 layers, one layer of
room from a ~588 ms near chain against the 221 ms far plan (est., stated speeds).
**Design: `docs/plans/lan_by_speed.md`** (design → adversarial review → response, 12-07). Decided: cards decide what is
kept, demand sizes it, price only shapes the chain — a static price ranks routes almost in reverse of measured (the 14B
far split priced 172 ms, measured 17-19); never decline a nearby CARD layer; fetch a nearby PROCESSOR layer only where the
card copies of that layer in scope fall short of `shed_target_replicas`; near hops in the ring shape at their measured
round trip + a 5 ms visit bound; among processor-bearing chains the cheaper on non-shared cost wins by 2× (4/3 after K3);
no site agreement (each computer plans over its own measured-near set, holdings converge); a 30-minute hold; an info
`DIAG:` verdict line. Rejected: published "sites" (diverge in dense neighbourhoods, cannot form in private mode, would
republish co-location at 100 µs), a cross-route static argmin before yield priors exist, a far holder priced by
`region_demand` (filed under the serving computer's country).
**Built (phase 1, 12-07)**: `near_chain::near_processors_weighed` — a near chain running layers on processors gives way
where the cards in scope hold every such layer to `shed_target_replicas` (card copies held at their 6 h maximum), or a far
alternative costs a token under half of it on unshared cost; a changed verdict (which plan is adopted,
`NearVerdict::winner`)
waits 30 min; weighed plans touch no
lease; near hops at half the pair's measured round trip (`pair_min_rtt_ms`; an unpublished pair at the triangle bound
through this node — not in the plan, found when the flat-bound unknown pair stopped a complete chain moving onto cards)
+ 5 ms; one info `DIAG:` line per verdict. Guards (each red with its mechanism off): the K1 tests in
`near_chain::tests` on the 12-02/12-06 planner figures. A/B `SWARMLLM_NEAR_VS_FAR=0`.
**Residual**: (0) a near chain ending on a processor is still weighed by its layers alone, though its end takes ~260 ms a round more there (#777, 2026-12-26); (1) the field verdicts on this laptop + its home server (the `DIAG: nearby machines' processors were
weighed` line) — read from a build of main run as the live node (`main_live.sh`) the day it lands, and again after the
release that carries it (releases go out about twice a day, so the check fits one cycle, not 48 h); (2) K3 — the
processor half's source is fixed (#493, closed 12-07: card nodes re-measure, the probe times the decode kernel, the
Ryzen and the i5 now stated 0.94 and 0.91 of what they decode); re-read `examples/hop_speeds_vs_stated.py` after the
release carries it, then move the margin 2× → 4/3 between processor chains too (a far alternative with FEWER layers on
processors wins at 3/4 since 12-22, #667); the Mac's ~22 ms a visit is #561, a card's stated speed
#563; (3) the admin route preview of the verdict (no placement preview endpoint exists; the log line is the
answer until one does); (4) phases 3-7 of the plan.
**Prior art**: Petals' client routes a request by a shortest path over each server's measured latency and throughput
(`petals/client/routing/sequence_manager.py`), and Helix (ASPLOS 2025) places layers over GPUs and links by max-flow — one
cost model in both, no fixed near tier; exo partitions a home LAN's devices by memory alone, with no speed to weigh.
distributed-llama's tensor parallelism pays only under ~1 ms links (#558's notes).

#### #561 — The Mac holds every chain step ~22-25 ms beyond its layers; nothing prices a peer's fixed cost a visit
`P2` · routing · **OPEN** — 2026-12-07 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #561 · seen: this node's hop reports (#560 K3)

**Now:** The hop reports fit held = fixed + slope x layers per peer: the Mac `99aafc41` holds ~22-25 ms fixed on every
model (Llama-3.3-70B 2 layers 44 ms, 3 layers 54-64; Qwen3.6-35B-A3B 7 layers 34, 11 layers 39-41); Proxmox ~0-2 ms,
AU's card ~0.5 ms. Held excludes the link, so the time is on the Mac. A far chain's price has no per-visit term
(`Hops::Ring`, #318), and `observed_fixed_ms_per_visit` exists only where this node timed the peer's decode, so a
chain through the Mac is priced ~22 ms a token cheap per visit. Cause UNDETERMINED.

**Next:** Read the Mac's own `DIAG: told the coordinator how long this hop held` against its worker's
`OwnDecodeSpeed`; then price a peer's reported fixed cost a visit (`HoldSteps` fit over two widths) in both routers
and `near_chain`.

**Keep:**
- Hypotheses in test order: macOS App Nap / timer coalescing; the worker hop's IPC on macOS; a per-step fixed kernel
  cost of the NEON path at one position.

#### #563 — A card's stated speed is off by model and machine, 0.33-2.34 of what it holds a step
`P3` · routing · **OPEN** — 2026-12-07 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #563 · #493 (closed 12-07: the processor half; the card's 0.55 stood on 11-24 against a 7B) · related: #561, #560 K3

**Now:** A card states `est_tokens_per_sec_7b` from its name's bandwidth x 0.55 (calibrated on a 7B decode here) and
every planner prices its layers by it through `stated_layer_ms`. Held/stated by the coordinator's hop reports (steps
>= 30, 11-18 to 11-22, `examples/hop_speeds_vs_stated.py`): AU's RTX 3060 (`aa3d1e66`) 0.92-0.93 on Llama 3.3 70B,
1.09 on Gemma 4 31B, 0.59-1.52 on Qwen3.8-27B, 1.47-2.34 on Qwen3.6-35B-A3B (a mixture of experts, slower than
priced); `5bfbd36e`'s card 0.33-0.37 on the 27B (three times faster than priced). Neither a constant nor one
direction.

**Next:** Price a card peer by its MEASURED per-layer step where hop reports exist (`decode_us_per_layer`, the
`OwnDecodeSpeed` each node already publishes, read by the router but not by placement: #560 phase 3), the stated
figure only where nothing is measured. First re-read the table after a release carrying #493's processor fix, to see
both halves on one footing.

#### #568 — A reply streamed from a far computer stalls behind each lost token
`P3` · network / streaming · **OPEN** — 2026-12-10 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #568 · related: #318, `StreamReassembler`

**Now:** A hand-off's reply arrives one `StreamingToken` per substream; the in-order `StreamReassembler` holds back
every later token behind a missing one. Measured 12-10 (Qwen2.5-14B led by the Mac in Italy, 378 ms from Thailand):
15-17 stalls of 0.6-1.6 s per 160-token reply, each ending in a burst of 2-8 tokens, 1-2 resend asks a reply with 6-9
later tokens already buffered. Total time unchanged; about a tenth of the tokens arrive 0.4-1.4 s late. Cause NOT
established (hypothesis: QUIC path loss).

**Next:** Check FIRST which path carried the reply (direct vs relayed circuit, `addr_is_direct_transport`; whether
tokens came as `RelayedMessage`s) at `-v`, then quinn's `ConnectionStats` lost-packet count across one reply. Nothing
reads quinn stats today.

**Keep:**
- A circuit-relayed connection is ONE ordered stream, so later tokens could not arrive past a hole: transport loss
  fits only a direct QUIC connection.
- Design if confirmed: each `StreamingToken` carries the previous 2-3 tokens' text (`#[serde(default)]`, gated at the
  SENDER on a feature bit, filled into holes by `StreamReassembler`, never overwriting); never for `reply_ids`. Prior
  art: RFC 2198, Opus in-band FEC.
- Vendored libp2p-quic keeps `quinn::Connection` private (`connection/connecting.rs`): the one place a patch could
  register a clone.

#### #166 — A verify round that carries several guessed tokens never teaches routing what the peer costs
`P3` · routing · **PARTIAL** — 2026-08-30 · history: archive § "Routing never learns a peer is slow on the speculative path"

The single-token half is FIXED and live-verified (16.87 s → 1.36 s). `pipeline/mod.rs` records a
`WorkKind::Decode` sample only when `verify_tokens.len() == 1`; a K-token batch recorded as
decode would inflate ms/layer ~K× and also corrupt segment-timeout sizing. So a workload whose
guesses always hit never refreshes the peer's speed. Fix at the choke point: record in
`pipeline::local::wait_for_result` with the work kind threaded through (covers `dsd.rs` and
`speculative.rs` too), or add a `WorkKind::Verify` with its own coefficient. Whether a workload
is affected: `ngram_rounds` vs `fallback_rounds` in the `SWARM-SPEC L1 ngram-only: complete`
line.

#### #178 — A peer priced slow is never measured again (the routing ratchet)
`P3` · routing · **PARTIAL** — 2026-07-28 · history: archive § "Slow nodes go dark and never come back — the routing ratchet"

Fix (1) shipped in v0.3.70: a measurement older than `RANKING_STALE_AFTER` (600 s) falls back
to the advertised prior. Not built: real exploration (occasionally route a segment or a
prefetch to a stale holder to refresh its estimate, bounded by standby failover) and
preferring slow nodes for background work. The entry's own correction stands: decay alone
does not close the ratchet. Cheapest safe first step: background/prefetch work to slow
nodes. Needs two nodes with a real speed gap and a before/after selection count. Matters
for contributor retention (modest machines that lose one comparison stay unused), not for
correctness.

#### #197 — Whether to hand a whole model to a peer is decided by two constants, not a comparison
`P3` · routing · **OPEN** — 2026-09-03 · history: archive § "Delegation distance should be a comparison, not a constant"; also § "The whole-model hand-off is a yes/no gate…" residual (3)

**Narrowed 2026-12-15 (read against the code):** `delegation_target` now asks `costs_more_than_staying_here` — this
prompt priced by the routing search's own cost model, prefill included — before either accept branch, so a peer
priced slower for THIS prompt is never handed it (the M4 case of v0.3.156). What is left are the two constants as
hedges on top of that comparison: `DELEGATE_MAX_LATENCY_MS = 1000` excludes a far peer outright, and
`DELEGATE_MIN_CPU_SPEEDUP = 2.0` asks a processor-only peer to be twice as fast as ours, though the priced comparison
already passed. Dropping either hands more requests to processor peers priced only a little faster — measure that
on two real processors before choosing (a margin for estimate error may be right). Original text:
`DELEGATE_MAX_LATENCY_MS = 1000` and `DELEGATE_MIN_CPU_SPEEDUP = 2.0` still gate
`delegation_target` where the priced search cannot run. Compare `predict_segment_ms` for the
peer plus one RTT against the local processor estimate (`is_cpu_bound_for_lack_of_vram`) and
drop both; keep the candidate ordering (pool first, reachability, latency — test
`a_nearer_peer_still_wins_over_a_distant_one`) and the exclusion of relayed or unmeasured
peers. The delegated split (#143) is a second hand-off shape that should use the same
comparison.

#### #170 — Acquisition has no speed term, so a fast node leaves most of a model on a slow peer and splits it
`P3` · storage · **OPEN** — 2026-07-24 · history: archive § "Splitting a model across the internet is a CAPACITY mechanism being used as a SPEED mechanism"

`auto_manage/scoring.rs` scores what to download without asking whether this node is
materially faster than the best current holder, so a node that could hold the whole model
runs split at the slow peer's pace (35× slower in the measured case). Cheap proof first:
download the missing parts by hand on the fast node and confirm one local segment and the
speed-up. Then add a bounded multiplicative term to scoring — and to retention in
`prune.rs`, or it loops — for parts this node lacks, can fit, and where its MEASURED speed
(`PeerSpeed::ranking_ms_per_layer`, not the advertised figure) clearly beats the holders'.
Must not make fast nodes hoover up the swarm (cap it; keep `spread_bonus` multiplicative).

**Seen again 2026-12-02 19:19-19:28Z** (the evening tier sweep on main, `~/swarmllm-gate/tiers_1202m/asks.jsonl`; this
laptop's plan lines for request `46a8b483`): Qwen3-30B-A3B, one of the popular models between (#427). Australia, whose
card serves the 14Bs and Gemma 4 12B whole at 15-31 tok/s in the same sweep, held it with gaps — layers 0-27, 32-38,
40-45, 47-48, 37 of 48 — and the only whole copy was in Belgium (222 ms, priced at ~7 tok/s). The plan went four
segments (Australia, this laptop 27-38, the LAN Proxmox 38-47, Belgium): 2.0 and 4.4 tok/s, the third ask Australia +
Belgium at 3.1. The gaps are by PLAN, not for lack of room: the card-range plan every computer computes alike (#506)
names Australia's card for 1-25 only — `DIAG: card ranges planned … copies=3 … plan=225e6fe7…:27-43
7c10ea04…:0-30(processor) 35b70672…:47-48(processor) aa3d1e66…:1-25 96842635…:37-47(processor)` (this laptop, 20:57Z)
— its card budget shared with the other models it serves whole; the layers it holds past 25 are leftovers. So a
popular mid-size model that ONE card could serve whole is staggered over cards and processors on three continents,
and every reply crosses them all. A whole copy on one card is NOT the fix — a whole copy is a reference, never the
design (user, 2026-11-29: "nobody has datacentres, or wants their gpu locked up by an entire model"). The lever is
the stagger's GEOGRAPHY: runs that chain among near cards (`coverage::near_chain`, #492's short ring) so a reply
crosses one region, not three continents, measured against the 20-30 tok/s floor (user, 2026-11-20). Why no chain
was planned for it at all: #540.

#### #190 — A GPU node with every layer but no room for the request runs it locally instead of using an idle peer
`P3` · routing · **PARTIAL** — 2026-08-03 · history: archive § "Full local coverage bypasses the network, even with no headroom" (its heading says FIXED; its body says the fix was REVERTED)

`local_fast_path_for` stands aside only for `shed_load_when_busy` (a load count) or a
processor-served model with peers; there is no headroom condition. `would_fit_on_gpu` was kept
as a primitive. `admit_prompt` refuses cleanly at token 0, but whether that re-routes is
unverified. Before re-attempting: log what `assemble_pipeline_for` returns when a gate fires,
whether the parallax search is reached or silently falls back, and whether `route=local` is
merely the label of a single-segment plan. Do not recalibrate the estimator down (measured
+5% high, correct).

#### #4 — Replica-count targets ignore how often a part's holders fail to serve it
`P3` · storage · **OPEN** — 2026-09-07 · history: archive row #4 and § "Replica counts do not react to holders being unusable"

`geo_target_replicas` (`auto_manage/scoring.rs`) takes pool size and demand only, so parts
can sit under-replicated while the system believes they are safe. Deliberately not built yet:
the failures that prompted it were a pricing bug (#022). Precondition: #022 confirmed fixed in
the field, plus a failure class that separates "unreachable / no worker"
(`remote_error_means_missing_shard`) from "refused on capacity"
(`message_means_peer_cannot_serve`). Smallest defensible version: a decayed per-(part,
holder-set) counter of the first class only, with hysteresis — never a continuous multiplier.

### Network and transport

#### #762 — A flow reads a link that LOSES packets as one that is full, and sends a third as many checks ahead
`P1` · split speed / transport · **BUILT — field check left** — 2026-12-25 · related: #642, #411, #760

**What it was:** the same split (Mistral 7B, TH → AU) wrote code at 35-38 tok/s at a quiet hour and 21.5-21.7 at a busy one. The round trip was the same
(148-165 ms) and the window never short; 5.6-7.3% of this computer's packets were lost. `FlowGuard` took each wait for a resend for a queue and cut the
checks ahead to a third, and one lost packet held its check, and those after it, a round trip.
**Built 2026-12-26:** (1) the guard allows one loss's wait, 1.25 of the line's least packet round trip, where the QUIC connection loses packets and shows no
queue (`dsd_flow::LOSS_WAIT`; A/B `SWARMLLM_FLOW_LOSS=0`); (2) on such a line each packet of a small message goes twice, and a probe carries data
(vendored quinn-proto, sender only, no wire change; A/B `SWARMLLM_QUIC_COPIES=0`). On two nodes at 150 ms and 6% lost, three replies: 53.2 and 48.0 s
before, 45.3 and 45.3 after, 45.6 on a clean line. Evidence: `docs/invariants/network.md` § "A small message on a line that loses packets is sent twice".
**The real link, two sittings of 2026-12-27** (`~/swarmllm-gate/n1227/link762.sh`, on / off / off / on, 8 prompts x 160 tokens): NOT proven. 06:52 ICT, a clean line (nothing sent twice): 28.3 tok/s on,
29.2 off. 07:35 ICT, 0-0.9% lost and unevenly (the worst arm was one with it on, 18 waits read as a loss, 7 cuts): 29.0 on, 30.0 off. "On" ran first and last both times, so 3% may be the order or a cost.
**Left:** (1) the same at 5% lost or more, and once in the order off / on / on / off to settle the 3%; (2) where the UPLOAD binds, a
copy of everything is dear: coded pieces (k of k + m) cost a sixth and need both ends to speak them. Prior art: RFC 8854, RFC 9265.

#### #642 — A far split's decode rounds queue behind part uploads on the far computer's uplink: uploads now step aside for a reply; tail loss unmeasured
`P1` · split speed / transport · **PARTIAL** — 2026-12-20 · 12-21 uploads yield to inference (in v0.3.357) · history: archive § "Entry bodies to 2026-12-21" #642
**Read on the published v0.3.368 (12-29, 11:49Z):** four questions of ~3,200 tokens between Thailand and Australia lost 2,738 of 33,612 packets, 8%
(38% on v0.3.367 with ~4,400 tokens). A part upload to a real computer is still to be read (`network::quic_loss`).

**Now:** A decode round's network time (`DIAG: segment result received`, `link_ms` = elapsed less the peer's
`served_ms`) is bimodal on bad hours: to the Australian card (ping ~135 ms) most rounds take ~150 ms, and 9-14% of
rounds spiked on 11-18, 11-23, 12-18 and 12-20. **Cause measured 2026-12-21 (03:46-04:02Z, .356 on every node, 27B
TH `[0,21)` → AU `[21,62)` → TH; `~/swarmllm-gate/n1221/field/`): queueing behind part uploads.** This node was
fetching a Qwen3.5-9B part from that same Australian computer at 0.8-0.9 MB/s (auto-manage completing a model it held
all but one part of), filling its home uplink: lists decoded at 4.4-5.1 tok/s against .356's 13.8-18.4, one turn
48.0 s of decode in 59 rounds, link 33.3 s (median 271 ms, 8 rounds 1.3-3.8 s), AU's compute ~40 ms a round. With the
part landed (04:00Z) the same turn took 27.8 s, link median 183 ms, no round over 1 s. A third conversation still
spiked with nothing fetched (median 233, p90 863 ms, 3 rounds > 1 s): a second contributor remains, most likely AU's
uploads to OTHER computers (parts it serves the swarm) or its household — the fix below covers the first once AU runs
it. **Built (12-21):** uploads step aside for a reply crossing this computer (`upload_pacer::uploads_yield`,
`docs/invariants/network.md` § "A reply crossing this computer holds the part uploads"): held for 3 s after the last
inference frame (busy answers, the downloader keeps its bytes), 256 KiB answers for 120 s after, and a floor of one
128 KiB piece per downloader every 20 s so a long hold never fails a downloader over. A/B `SWARMLLM_PARTS_YIELD=0`.
And each answer is sized by how the last one to that downloader fared (`UploadPacer::grant`): its next request more
than 0.5 s past the round trip shrinks the next answer in proportion, so what a starting reply finds queued is
bounded without knowing the uplink's rate. A/B `SWARMLLM_ANSWER_DELAY=0`. Rig (ABBA, 60 s of fetching alone, then
three replies): the first reply 56.2 / 56.8 s against 76.1 / 63.6 s sized by the limit (52.7 s with no fetch), and
the fetch 66 MB a minute against 49.
**Rig A/B (2026-12-21, one CUDA release build, ABBA + a quiet arm; `split_rig.sh repeat`, llama-3.2-3b split A=[0] →
B=[1,28) on processors over one shaped link (200 ms, 8 Mbit/s, QUIC), A fetching qwen2.5-coder-7b from B
(`YIELD_MODEL`), three 200-token replies an arm; `~/swarmllm-gate/n1221/yield/`):** uploads not yielding (two runs) — decode-round link median 206 / 4,871 ms, p90 4,402 / 5,891 ms, max 10.7 / 11.0 s,
421 / 1,404 s of link over 415 / 310 rounds, replies 218, 186, 91 s / 820, 478 s (the second run hit its 25 min
timeout with a third reply unfinished); yielding (two runs) — 206 ms median, p90 215, max 216 ms / 5.0 s (one round
behind a piece already on the wire before the first reply), 79 / 84 s of link over 380 rounds, replies 74, 31, 30 s
/ 71, 31, 30 s, B's hold logged both ways; no fetch at all — 206 / 215 / 216 ms, 79 s, replies 53, 31, 30 s. So a
reply during a fetch runs as without one, past the first reply after a quiet spell (+18-21 s: the full-size answers
already sent before any reply crossed). The fetch made 26-40 MB a yielding run against 369-1,303 MB — the price, by
design; its holder stayed held for the whole run, which is why the floor went in. **Floor check** (four 400-token replies back to back, the holder held 3.5 min):
with it A's transfers took ~3 pieces a minute and never the failure path, decode rounds unchanged (786, median 207,
p90 215, max 344 ms, 165.3 s of link); the build without it sent two transfers down "every holder stayed busy" ~80 s
into the hold (median 207, p90 215, max 425 ms, 165.1 s).
Loss (the other half of the 12-20 hypothesis): none in decode time on 12-20's reading; prompt passes lose 27-61% of
a window's packets under BBR v1 at no time cost (A/B BBR vs Cubic, 12-20) — a cost to the person's other traffic only.

**Field read 2026-12-22 (v0.3.357 on both, 04:00-04:07Z, `~/swarmllm-gate/n1222/field/`, this node fetching parts at
~1.5 MB/s throughout):** six replies of the 27B, link median 153-182 ms a round and never over 259 ms, where 12-21's
long-prompt replies on .356 read 175-233 with single rounds to 1,669 ms. One quiet hour: it shows no spike, not that
none can come. Whether AU held an upload in it is not known (its log is not read here).

**Next:** (1) The same read in a bad hour, AU's log beside it (`DIAG: part uploads held …`). (2) If a
bad hour shows decode-time loss in the 10 s QUIC lines (`DIAG: a QUIC connection lost packets`), send a decode
message's tail again at ~1.1-1.5 RTT or mark its last packet `IMMEDIATE_ACK` — a vendored `quinn-proto` patch, both
ends ours. (3) **Built 2026-12-29**: this node's own part upload to a computer 210 ms away lost 28-31% of its packets at 4.3 Mbit/s. quinn's BBR
grew its window without limit and spaced a transfer at 2.5 times the line's rate; now 43 KB beside a transfer arrive in 230-264 ms where they took
699-1,264 (bench, 210 ms lines), and a prompt pass is 7-21% faster (`docs/invariants/network.md` § "A transfer is paced at the rate measured on the line"). Left: four
parts fetched at once still lose 14% at 50 Mbit/s; the loss of a real upload to that computer once this is released (`cwnd_kb` in the 10 s lines).

**Keep:** a decode message is 5-27 KB, 4-19 packets, one in flight: a lost LAST packet waits for QUIC's probe
timeout (`srtt + max(4·rttvar, 1 ms) + max_ack_delay`, doubling — RFC 9002 § 6.2), +200-670 ms. A sent part piece
cannot be recalled: a whole 8 MiB chunk is ~10 s of a 7 Mbit/s uplink, which is what the small answers bound. Not
`time_threshold` tuning (no later packet to measure against) nor a LEDBAT controller (quinn's
`ControllerFactory::build` gets no peer identity, and the queue is the far end's router). The Italian processors'
rounds run ~140 ms over their ping on the MEDIAN, not in spikes (`served_ms` starts at the decode; a late network
loop counts as link). **Prior art**: RFC 8985 (RACK-TLP), RFC 9002 § 6.2, draft-ietf-quic-ack-frequency, "The Tail
at Scale", RFC 6817 (LEDBAT; its two-packet floor), libtorrent uTP, Windows BITS / Delivery Optimization, TCP-LP.

#### #620 — Every holder over the target gave its copy back at once, and the part was fetched again
`P2` · auto-manage / storage · **BUILT on main 2026-12-17; its v0.3.353 field check found a second loop, fixed
2026-12-19** — field check: a day of Proxmox's log on the next release shows no `Pruning over-replicated shard` followed
by a fetch of the same part · related: #452, #286, gotcha #795, #1338

**Seen 2026-12-17** (Proxmox, main's build of v0.3.350, disk pressure 0.97-1.00): the Qwen 27B's 988 MB part 0 was
fetched four times in 3.5 h (12:22, 13:35, 15:35Z, each `requesting shard download … holders=1 asks_room=Some(Scarce)`)
and given back three times (13:12 and 13:40 `holders=3 target=2`, 15:45 `holders=4 target=2`). Since 12:14Z four more
parts were given back and fetched again: gemma-4-26B part 19 twice and ornith-122b part 29, after room give-backs, and
the 70B's part 78, fetched from HuggingFace at 15:40 and given back as over-replicated at 15:45. The shape: several
computers fetch a short part at once and overshoot the target, then every one over the target gives its copy back.
The room give-back and a cooled model's copies already ranked holders so that the first `keep` stay; the plain count
did not. **Built**: `AutoShardManager::kept_over_the_target_by_rank`. Over the target, a HELD copy goes only from a
holder ranked below the target's first in rendezvous order. It is asked in `copy_kept_because` (scan and download pass)
and in the execution re-check, card-surplus branch included. A part not held here is not ranked, so the download pass
never fetches toward the rank. Prior art: HDFS's single decider for excess replicas; rendezvous hashing for holders with
no decider. Test `a_copy_over_the_target_goes_only_from_the_holder_ranked_last` (red with the rank off); A/B
`SWARMLLM_SHED_BY_RANK=0`. Evidence: `docs/invariants/memory.md` § "A copy over the target goes only from a holder
ranked below the target's first". **The overshoot, built the same evening**: a part fetched from another computer was
never announced (only HuggingFace fetches were, from 5 %), so every computer read `holders=1` and fetched. Now
`NetworkManager::announce_part_progress` says so from the first ask and every 5 % (A/B `SWARMLLM_ANNOUNCE_PEER_FETCH=0`;
same evidence section). Prior art: HDFS's pending reconstructions. Left: two computers deciding in the same second
still both fetch. If the field check still shows three or four computers fetching one part at once, rank the
scarce-room fetch the same way. Reviewed with #619 (no defect at ≥ 80 %). Below the bar: gossip's message id is its
content and source, so a
transfer restarted inside gossipsub's duplicate window sends a "0 %" receivers drop as a repeat. That part falls
back to the old, unannounced behaviour.

**Field check on v0.3.353 (Proxmox, 02:45-08:40Z 12-19): a second loop, at a pressure line.** No part was given back
by every holder at once, but parts 30 and 31 of the Qwen3.8 27B took turns: 30 given back over-replicated at 02:56
(`holders=4 target=3`), fetched for the card plan at 05:20 (`asks_room=Some(Placed)`), 31 given back at 05:51, fetched
at 06:03, 30 given back again at 06:08. Proxmox sat at disk pressure 0.95 — `PRESSURE_URGENT`, below which prune keeps
a card's run (`KEPT_IN_CARD_RUN`) and above which the count decides. The download pass asked prune's question at the
pressure the fetch lands at, so it filled to just under the line, and the next small growth (the fetch in flight is
counted at once: `pressure_urgent=true` from 05:20:28) put it over. **Built**: `fetch_passes_over` asks it
`prune::FETCH_HEADROOM` (2 points) above the landing pressure — a band under every line prune draws, 0.95 and the quiet
window's 0.8 alike. Test `a_run_part_is_fetched_only_a_band_below_where_prune_lets_it_go` (red with
`SWARMLLM_FETCH_HEADROOM=0`, the A/B). Prior art: the kubelet's image GC (frees from 85% down to 80%), kswapd's low/high
watermarks.

**Field read 2026-12-21 (Proxmox's journal, 12-19 → 12-21 07:53Z): 37 parts given back over the target and fetched
again, three shapes.** 8 are the pressure-line loop above on v0.3.353 (the 27B's parts 30 and 31, 12-19 02:56-13:38Z,
fetched back `asks_room=Some(Placed)`), none after 13:38Z that day. 27 are Gemma 4 26B's six parts given back the
minute this laptop reconnected and fetched again just past `HOLDER_MAY_RETURN_WITHIN` after it left (12-20 14:53Z →
12-21 02:11Z): a third shape, fixed as #660. 2 are gpt-oss-20b's parts 11 and 12, given back at 03:23-03:29Z on 12-20
(`holders=3 target=2`) — the second Proxmox became the 35B's carrier — and fetched back for the card plan
(`Placed`) 14-24 min later: a plan that moved once, not repeated. Field check after the next release: none of the three.

#### #619 — A downloaded part's chunk is written to disk on the network loop
`P3` · network / latency · **BUILT on main 2026-12-17** (the write moved to the blocking pool), **log-write residual BUILT 2026-12-18** — field check: no `reply:ShardData` stall line, and no off-processor no-fault stall on an arm that opens no file, on Proxmox or this node over the first week of the release that carries both; `DIAG: a log line waited` lines in their place · related: #314, gotcha #11, #1329

**Seen 2026-12-17** (the live node, v0.3.350, uptime ~1.3 h, while it fetched a Qwen3.6 35B part during the tier run):
two `DIAG: network event loop stalled` lines, both `arm=swarm_event:RequestResponse:reply:ShardData`, 132 and 267 ms,
`on_cpu_ms=141` / `280`, `off_cpu_ms=0`, `disk_faults=0`, `likely="work on the processor"`. That arm
(`network/manager/requests.rs`, `SwarmResponse::ShardData`) calls `ShardStore::write_chunk` — an `OpenOptions::open`,
a seek and a `write_all` of up to `SHARD_CHUNK_SIZE` (8 MiB) through `std::fs` — on the loop, and clones the chunk
for the acquisition manager when an owner's download is running. #314 moved database commits off the loop; a chunk
write was never measured. Every latency this node measures while a part downloads includes the stall. **Not yet
separated**: an 8 MiB write into the page cache is normally a few ms; 141-280 ms ON the processor with no wait reads
like the kernel reclaiming pages under WSL2's page-cache pressure (`env_wsl_memory.md`), which any thread writing
would pay — so first time `write_chunk` itself (a span around it at debug) against the stall lines before moving it.
**If it is the write**: hand the write to the blocking pool and continue the transfer (the next request, `landed`, the
failure paths) from its completion, in offset order per part, as `peer_cache::CacheWriter` does for the cache.
Prior art: tokio's own `tokio::fs` runs every `std::fs` call on the blocking pool (`spawn_blocking`) for exactly this
reason — a runtime thread must not block on file I/O.
**One cost removed 2026-12-17** (not shown to be the stall): the arm also cloned every chunk, 8 MiB, into
`AcquisitionCommand::ShardDataReceived` for the acquisition manager, which reads only its length — it now carries
`chunk_len`. Both stalls were during one 30B part fetched from Australia (~500 MB in 6 min, ~60 chunks).
**The write is NOT the processor cost (timed 2026-12-17 16:10Z)**: `write_chunk`'s pattern (open, seek, write 8 MiB,
close; 3 files × 64 chunks on the models' filesystem, 7.5 GB free) took a median 3.5 ms wall / 3.8 ms processor, at most
6 ms processor; one in 192 waited 167 ms OFF the processor (writeback). The stalls were 141 and 280 ms ON it with none
off, so moving the write alone would not have removed them. Next: a debug span per step of the arm (the bookkeeping:
`faster_connected_part_source` → `faster_part_source`'s ranking, `note_part_rate_from`, `acquisition_progress`) or the
thread sampler (`docs/DIAGNOSTICS.md` § "Which thread is a stalled node sitting in") across a part fetch, before
changing anything.

**Corrected 2026-12-17 ~17:30Z: the write WAS what held the loop**, in most of the stalls on record. The timing above
ran with nothing else writing. The stall needs the kernel throttling writers behind dirty pages, which then puts the
write to sleep. The record shows it. Of Proxmox's 8 `reply:ShardData` stall lines since October, 7 were 150-400 ms
OFF the processor. This node's lines from 12-01 to 12-17 were 100-185 ms off it, besides the two on it above. Those
two (likely reclaim under WSL2) are not shown either way. **Built**: `NetworkManager::write_received_chunk` writes on
the blocking pool, and `after_chunk_write` carries the transfer on from `chunk_written_rx`. Guard
`the_network_loop_never_writes_a_chunk_inline`; A/B `SWARMLLM_CHUNK_WRITE=loop`. **Measured**
(`~/swarmllm-gate/n1217/chunkrig/`, ABBA, the live node stopped, 2.2 GB over loopback): inline 4 stalls (721, 893,
239 and 202 ms, off the processor) against 1 off the loop (224 ms, at `-v` only; none in two runs at info), throughput
level (12-14 s). Evidence: `docs/invariants/network.md` § "A part's received chunk is written on the blocking pool".
**Residual BUILT 2026-12-18**: log lines were written synchronously to stdout and the log file on the thread that
logged them. Now the daemon hands each to a writer thread, one for the window and one for the file
(`logging::start_writer_thread`). Each queue is byte-bounded: past 8 MiB it leaves out information/debug lines and
counts them, and it keeps warnings to 32 MiB. It flushes before every exit and exec. **Weighed**: lines are lost
only when a sink holds 8 MiB back, and then the low-level ones first, said in a WARN. The stall it removes is
measured: a stdout reader held to 16 KB/s caused 82-83 loop stalls a run inline, 106-249 ms, and doubled the fetch
time (24-26 s against 12 s). With the writer threads there were 0 stalls (`~/swarmllm-gate/n1218/logrig/`, ABBA). The
window loses its undrained tail at exit (a 3 s flush); the file does not. Prior art: `tracing-appender`
`non_blocking`, Logback `AsyncAppender`, slog-async `DropAndReport`, Docker's `mode=non-blocking`. Evidence:
`docs/invariants/network.md` § "A log line is written by a thread of its own". A/B `SWARMLLM_LOG_WRITE=inline`.
**Reviewed** 2026-12-17 ~18:25Z (Fable, an independent read of `8f513c3c6`): no defect at ≥ 80 %.
Below that bar: a stale completion could advance a RESTARTED transfer of the same part. That needs one 8 MiB write to
outlast the 180 s permit sweep (`auto_manage/manager.rs`), whose clock is refreshed just before the spawn. A generation
number on `PartTransfer` would close it if a write that slow is ever seen.


#### #155 — AutoNAT redials a peer this node is already connected to, and the per-peer cap denies it, every ~5 s
`P3` · network · **PARTIAL** — 2026-10-02, narrowed 2026-10-07, recurred 2026-10-30/31, cause found and fixed 2026-11-02 (field check left) · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #155; archive row #155, gotcha #774, #1020

**Now:** The LAN churn was stale Kademlia records, not AutoNAT: libp2p-kad forgets an address only after a transport
failure, never after `WrongPeerId`. Fixed in v0.3.268 (`network::manager::dht`, `forget_address_answered_by_another`;
peer exchange stops dialling itself). Field check 2026-11-14 (0.3.288 both ends): steady churn gone (4 inbound closes
in ~4 h against 1,540 in 4 h on 11-01). A start-up burst remains (231 QUIC + ~90 TCP from the LAN box in ~90 s per
update, closed at once; harmless). 2026-11-30: 47 such closes in 22 min from the Belgian node (`7c10ea04`, v0.3.321),
cause UNDETERMINED (its debug log is out of reach). AutoNAT denial of dial-backs is settled in source (a denied
dial-back is a false "unreachable") but was not seen on the swarm.

**Next:** Only if the burst grows: restart the LAN box at debug WHILE this node restarts too (a box-only restart did
not reproduce, 10-24) and read which behaviour dials. If the residual is large, add a per-(peer, address) dial backoff
(go-libp2p `DialBackoff`), never per peer. Raise the per-peer cap to 4 only with evidence from a reachable node's log.

**Keep:**
- Test `an_address_another_computer_answered_at_is_forgotten_for_the_peer_it_meant` (red without the call).
- Pinned source: libp2p-autonat 0.15.0 v2 (`server/behaviour.rs`, dial-back uses `PeerCondition::Always`), libp2p-kad
  0.48.

#### #91 — An idle node still uploads ~5.5 KB/s, most of it no longer gossip, and a total traffic ceiling does not exist
`P2` · network · **PARTIAL** — 2026-10-19 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #91; archive row #91, `docs/invariants/network.md`

**Now:** Idle upload fell from ~42 KB/s (2026-09) to 4.4 MB/h out / 4.6 in on v0.3.301 (2026-11-20, 31-59 min after a
start, 7 peers): gossip 3.0 MB/h, Kademlia answers 0.57, direct 0.7. Shipped: Trickle suppression and change-gated
capability (.200-.234), manifest digests/pulls (v0.3.241), no region summaries (.240), Kademlia republish 4 h and
refresh 10 min (.243-.245), doubling repeats of an unchanged capability (2i), coordinate filter (2k), the capability
carries no parts (2j, v0.3.299: ~9x less capability bytes), demand gossip sent only on a >= 10% move or every 10 min
(2m, 0.3.301), and a manifest taken whole from a peer is no longer re-broadcast as ours (2n, verified live
2026-11-20). The README states "up to about 15 MB an hour each way" (11-19 reading).

**Read 2026-12-29 on v0.3.367 and .368 (18 h of 5-minute samples, `~/swarmllm-gate/n1229d/traffic.py`, inference and parts left out): 5-8 MB/h each
way**, 32 in and 17 out on v0.3.366 (#804, #805, #806 were the difference). Of the last 2.5 h: gossip 3.8 in and 4.7 out, Kademlia 1.3 in and
3.1 out, direct 0.9 in and 1.7 out. The README says 5 to 10.

**Next:** nothing pressing; the largest single row is gossip out, 4.7 MB/h for six connections.

**Keep:**
- Left: disk copies of manifests stay stale (a restart after the day's window gossips the disk copy once); a take
  before the first round is still sent; mesh sized once at startup from peers ever met (rig first: a thinner mesh
  partitions sooner).
- (3) a both-direction traffic ceiling at the transport is NOT built (throttling gossip can partition a node);
  `max_bandwidth_mbps` shapes part serving only. libp2p-kad 0.48 bootstraps on every insert under k=20 and its
  throttle setter is `#[cfg(test)]`.
- Dropped: restoring the coordinate across a restart measured no better than noise 11-01 (patch
  `memory/archive/coord_restore_91_2k_1101.patch`; Serf's #487 is the trap). Do not slow `swarm/regions` without a
  time-aware receiver blend. `CreditGossip` (~3% of idle gossip) is read by nothing, but read `docs/CREDITS_DESIGN.md`
  before stopping its publish.
- Meters: `direct_by_kind`, `by_protocol`, `kad_inbound`, `gossip_published_by_kind` in `/api/admin/stats`; A/B
  `SWARMLLM_QUIET_REPEAT=fixed`, `SWARMLLM_COORD_FILTER=0`, `SWARMLLM_DEMAND_SEND=every-round`,
  `SWARMLLM_KAD_REFRESH_SECS`.

#### #169 — Connection churn on multi-interface hosts: only the LAN dial is deterministic
`P3` · network · **PARTIAL** — 2026-07-25 · history: archive § "Connection churn on multi-interface hosts — deterministic dialer partial", gotcha #353

The re-dial fixes closed on 2026-08-02; the vendored `connection_rank` now picks "fewest
pending, then answered-before, then oldest", and an unacknowledged forward fails fast when a
standby exists. Open, trigger-gated: extend the deterministic-dialer discipline to
bootstrap / DHT / PEX dials only if a reproduction on distinct hosts shows a stale-route drop,
and optionally retry once on a different connection before failing over. The root cause of
the one-way-dead connection (suspected TCP port-reuse 4-tuple collision) is unproven. The
same-host churn the example scripts detect and name is environmental.

#### #195 — A node cannot test whether its LAN neighbours can reach it
`P3` · network · **PARTIAL** — 2026-08-18 · history: archive § "A node cannot test its own inbound reachability"

AutoNAT v2 answers the internet half, and `observed_inbound_connection` evidence shipped
(gotcha #335). `autonat_verdict` returns `Uninformative` for any private tested address, so a
node whose same-LAN neighbours cannot dial it (a WSL firewall, say) is only told "none has
connected" while a relay hides it at a latency cost. Extend the verdict with the server's
vantage (a probe server on our subnet makes a private address a real verdict); ask a LAN peer
only when the warning is about to fire; never feed the result to `try_activate_relay`. Worth
doing with pool onboarding (`pool::invite::any_internet_reachable` inspects addresses rather
than testing them).

#### #177 — Gossip has no peer scoring
`P3` · security · **OPEN** — 2026-07-29 · absorbs archive § "Audit deferral — R128 sweep-log triage" (its architectural deferrals); history: archive § "Gossip has no peer scoring"; second half (DHT records counted as copies) closed 2026-11-22

Strict signing, a 4 MiB cap, a freshness filter and bounded `foreign_*` maps exist, but a peer
flooding valid signed messages is never penalised or pruned (no `PeerScoreParams` anywhere).
Enable gossipsub peer scoring only after deriving parameters from measured delivery times on
a real multi-node swarm, with permissive thresholds and a per-peer score metric so a wrongly
penalised slow or CGNAT peer is visible — the risk is the mesh partitioning itself. The second
half — a DHT provider record counted as a COPY wherever `shard_holders` was counted, and prune's
redundancy reading the DHT's uncapped count — is closed (§ "Closed", 2026-11-22): copies are
counted on their holders' own word, the DHT's records are only places to ask.

#### #315 — Two key exchanges in flight to one peer: the first answer meets the second secret
`P4` · crypto · **OPEN** — 2026-10-20 · history: #304's security review (LOW, pre-existing)

`SessionManager::initiate_ephemeral_exchange` overwrites `pending_ephemeral` for the peer, and
`complete_ephemeral_session` does not match the answer's `session_id`, so two exchanges begun
within one round trip (a rotation or #304's re-key beside a `request_rekey` repair) combine the
FIRST answer with the SECOND secret: a key the peer does not hold is installed and the second
answer is dropped ("No pending ephemeral exchange"). It heals itself — the next unopenable message
asks for a repair — at the cost of one refused forward. Next: keep the session id with the pending
secret and drop an answer that names another (`EphemeralKeyExchange` carries a `session_id`;
check the answer echoes the initiator's), or skip a new exchange while one is pending for the peer.

#### #314 — The network event loop stalls 0.2-2.6 s, most often while this machine is busy
`P3` · network · **NARROWED** — 2026-11-02 · history: the live node's log, 10-19; `docs/invariants/network.md` § "The network loop never waits for the disk"

**2026-11-17 — near zero, and the rest is now named.** The live node's own count, per day
(`grep -a "network event loop stalled"` over node.log): 10-31 10, 11-01 38, 11-02 26, then 1-6 a
day; 8 from 11-15 to 11-17 08:30Z, six of them in one 3-minute window under a heavy rig load on
11-16 13:12-13:15 (worst 372 ms, against 2.6 s on 10-19), none in the 42 h since. Five of the
eight named only `inbound_cmd` or `swarm_event:Gossipsub`, and libp2p's own `Swarm::poll` was
never timed (the arm's tripwire starts after it). Now: the stall line carries `command` (the
`NetworkCommand` variant, `commands::command_name`) and `message` (the `SwarmMessage` kind a
broadcast, direct send or received gossip carried), and every poll of the swarm is timed
(`loop_stall::TimedNext`, tokio-metrics' `TaskMonitor::instrument` shape: `Instant` per poll, the
slowest past 100 ms logged as `DIAG: network event loop stalled inside libp2p's own poll` with the
event it produced). **Residual**: read those lines on the next release before moving any work off
the loop — nothing named is slow yet. Prior art: tokio-metrics slow-poll counting; Tokio's rule
that heavy synchronous work goes to `spawn_blocking`.

The live node (v0.3.244, serving nothing) logged 65 `DIAG: network event loop stalled` lines on
10-19 (190 ms-2.6 s: 43 in `swarm_event:RequestResponse`, 15 `Identify`, 7 `peer_cache_interval`),
bunched while this machine's disk was busy. Sampled across a full `cargo dev-test`, 6 of 8 stalls
had a runtime worker in `fdatasync` — a redb commit, which is the only caller of it. Fixed
(2026-10-20, released in v0.3.246): every commit hands its worker's queue off first
(`Database::with_write_table` → `without_starving_the_runtime`), so another task's commit no longer
holds the loop in that worker's LIFO slot, and the loop's own peer-cache save runs on the blocking
pool (`peer_cache::CacheWriter`). What remains: the 2 sampled stalls with no worker in a sync, and
whether the daily count falls. Next: once deployed, count the stall lines on the live node over a
day of ordinary use (10-19: 65) and sample the next one that comes while the disk is idle.
*Interim, v0.3.246, 03:27-06:50Z 10-21 (four restarts for rigs, no build on the disk):* 4 stalls,
every one the first `swarm_event:Identify` within 2 s of a start, 165-225 ms with 151-190 of it on
the processor — none in `RequestResponse`, none while running. The day's count is still owed.

A tester's node (field report 2026-10-20, v0.3.245, which lacks the fix) logged 42 stalls (median
289 ms, max 1.7 s; arms `RequestResponse`, `liveness_interval`, `Identify`) from the moment an
80 MB/s rsync to the same NVMe began, with no forward in flight, and none in the 26 h before.
Their question — is the loop doing synchronous disk I/O, log or redb? — has two answers: redb's
commit (fixed above), and the log file, which whichever thread logs writes itself
(`logging::write_to_file`: a `Mutex` and a `write` on the caller). On ext4 with ordered data a
small append can wait on the journal for 100-700 ms while another writer floods the disk (kernel
bugzilla 201461, a 6 MB/s logger; Ts'o: the ordered-mode writeback colliding with the flusher).
Measured here 2026-10-20 (ext4, `data=ordered`, an rsync of 13 GB of build files to the same disk,
`~/swarmllm-318/append_under_rsync.sh`): a 200-byte append every 5 ms took at most 0.2 ms at
80 MB/s and 77 ms unlimited (260 MB/s), never ≥ 190 ms; the same append followed by `fdatasync`
every 200 ms — a redb commit's wait — went ≥ 190 ms 6 times in 245 at 80 MB/s (max 808 ms) and 29
in 202 unlimited (max 1.35 s): the tester's distribution. So the log is not it, and the commit,
fixed above, is; no writer thread for the log. One thing neither explains: some of the tester's
stalls were in `liveness_interval`, an arm with no `.await` that only writes a map in memory, and
a commit elsewhere delays an arm only BEFORE it starts. So each stall line now says what the arm's
thread was doing (`network::manager::loop_stall`: time on and off the processor, page faults that
read the disk, waits, preemptions, and a `likely` reading). Next, besides the count above: the
first stall line from a node on this build under a large copy names its cause.
*Counted 2026-10-31 (v0.3.262-.265, 10-30 00Z → 10-31 14Z, 38 h):* 89 stall lines, and 84 of them
were ONE cause at a START: the first `Identify` refreshed the capacity snapshot, which parsed the
header of each model held as a header only (~28 ms each, nine here) on the loop. Fixed the same day:
the snapshot reads only learned geometry (`refused_model_if_learned`) and the health tick learns the
rest off the loop. On the live node (a card build of main, 2026-10-31 18:03Z, its own data): no stall
at its start, against one at each of v0.3.265's five starts that day (`Identify`, 261-368 ms, almost
all on the processor), with the same 33 models' geometry learned — two of them had been parsed twice,
the second time on the loop. So the day's count while RUNNING is 5 in 38 h (10-19: 65 in a day): 4 blocked
(`ConnectionEstablished` 1.46 s inside #155's re-dial storm, 2 `RequestResponse`, 1 `Identify`)
and 1 disk page fault. Next: none of those five is understood; the large-copy field case above
still stands.
*2026-11-02:* one "blocked" `RequestResponse` stall sampled (141 ms off the processor, one wait,
under a full `cargo dev-test`): no loop thread in a disk wait, and a runtime worker committing
back to back for 1.16 s. The one lock-across-a-commit the loop also takes: `TrustManager::decay_all`
committed each peer's decayed score from inside `peer_registry.iter_mut()`, every 30 s, so each shard
stayed write-locked through a commit (that the sampled worker was it is inferred, not seen). Fixed:
the scores change under the locks, one commit after them, none for a
score at the default (`docs/invariants/network.md` § "The network loop never waits for the disk").
A request-response stall line now names its message (`swarm_event:RequestResponse:in:<kind>`), so
the next one is attributable. Next: the running count on .268 (field and live node), read by kind.

#### #737 — What the picture reviews left (2026-12-24)
`P3` · security · **OPEN** — 2026-12-24 · history: #733

(a) Rows another computer computed cannot be checked, and are kept 30 minutes; a reply that failed on them (a shape or a value the
model refuses) should drop them, so that a retry asks someone else. (b) A computer asked to write a reply can end it early and is not
counted as unreliable for it. (c) "Trusted with what the user writes" is a trust of 0.5, where every newcomer starts: it keeps out only
computers that have failed before, for a picture as for a prompt. Earned standing (`verified_transaction_count`) would be the next bar.
(d) Pictures waiting for their turn each hold a forward slot, so two computers sending many small ones can fill a small node's slots for
a minute: one waiting picture a computer, and the slot taken with the turn.

#### #422 — A vision encoder's second copy reaches a node only by hand
`P3` · models · **OPEN** — 2026-11-07 · history: #421

**Steps 1-4 below landed 2026-11-07, released in v0.3.277** (`model::huggingface::vision_encoder`): a node downloading a
vision model from HuggingFace fetches its image reader too, when no computer connected to it holds
one on its own word (the pre-release review's fix, same day: any record had counted, so one bare
announcement kept the reader off every computer), and pins it; a peer's copy is checked against the
pin or refused. **Step 5 must also check a peer's copy BEFORE it replaces `mmproj.gguf`**: the
transfer's `finalize_shard` renames it over the file and the pin check after can delete what was
there (the review, unconfirmed — nothing starts a peer transfer of the reader yet). **Since 2026-12-23 (#709) a computer
fetches the reader from HuggingFace for the first picture sent to it.** **Open: step 5** — nothing fetches
a SECOND
copy from a holder, so a model reads pictures while its one holder is reachable (a picture is encoded
wherever one is held, `VisionEncoderUnavailable` otherwise). Before it: nothing fetched a vision
encoder at all, and no build wrote a manifest's `mmproj`. Verified live 2026-11-07 on a probe
beside the live node: part 1 of `ggml-org/gemma-3-4b-it-GGUF`'s Q4_K_M, then `mmproj-model-f16.gguf`
(llama.cpp's choice) — 851,251,104 bytes in 10 s, SHA-256 the listing's, BLAKE3 `2b24649f…` equal
to an independent hash, pinned under `vision_encoder` in `manifest.json` (no `mmproj` key); after a
restart the holder re-registered, the pin stayed and no claim was withdrawn in 150 s.

Prior art: BitTorrent BEP 9 — metadata a peer supplies is taken only once it hashes to the
info-hash the user chose, so a peer cannot add a file to a download. Ollama (`server/images.go`,
2026-11-07) ships the projector as one more manifest layer (`application/vnd.ollama.image.projector`)
named by its sha256 digest and size, and `verifyBlob` refuses a pulled blob whose digest differs.
llama.cpp's `-hf` download (`common/download.cpp::find_best_sibling`) chooses among several
(f16, bf16, Q8_0): the `*mmproj*.gguf` in the model file's own folder, an exact quant-tag match
first, else the closest bit width — a rule over the listing, so two nodes agree only while the
listing does. HuggingFace's listing (`/api/models/<repo>?blobs=true`) gives each LFS file's size
and SHA-256 (`ggml-org/gemma-3-4b-it-GGUF`: `mmproj-model-f16.gguf`, 851,251,104 bytes, `8c0fb064…`).

**Design (2026-11-07, before any code).** The manifest is UNSIGNED (transport-authenticated, then
`judge_peer_manifest`; `manifest_hash` is self-referential), so no signed field exists to hang
this on: the pin is trusted exactly as a part's hash is, and checked the same way.
1. **Only a node's own origin download fetches from HuggingFace** — the explicit part download
   (`admin_hf/shards.rs`) and the download pass's HuggingFace branch (`auto_manage/download.rs`),
   when the swarm has no holder; never on a peer's manifest or source gossip (#421). It lists the
   repository (`HfFileInfo` gains `lfs.sha256`), chooses by `find_best_sibling`'s rule, reads the
   candidate's header by range and goes on only for a `clip.projector_type` this build runs (ONE
   answer shared with `vision::load_from_mmproj_gguf`: `mlp`, `gemma3`), fetches it whole into
   `mmproj.gguf` behind a `StagingFile` inside the disk budget, refuses it unless size and SHA-256
   equal the listing's, records its BLAKE3 as origin-verified for the sentinel and announces the holder.
2. **The pin travels under a NEW key**, `vision_encoder` (`ModelManifest::mmproj` renamed on the
   wire; `MmprojInfo` gains `sha256`), outside `manifest_hash` like `context_length`. Not the old key: v0.3.276's
   download pass makes any `mmproj: Some` its top candidate (5×) and
   then returns without fetching (no `mmproj_filename` since #421) — a wasted pick every pass until
   it updates. An older node ignores an unknown field (no `deny_unknown_fields`) and re-gossips the
   manifest without it, so `register_manifest` keeps a known pin over `None` and over a
   contradicting one (`keep_known_hashes_over_contradicting_ones`' rule); this node's own origin
   fetch outranks any gossiped pin; a peer's `size_bytes` over a cap is refused with the other
   manifest caps (the cap set from the largest real file of a supported type). The final
   `generate_manifest_from_header` of a part download keeps the pin (it rebuilds the manifest).
3. **A later origin never re-chooses**: with a pin adopted it takes the sibling whose listed SHA-256
   equals the pin — no name travels, HuggingFace's own listing vouches for the file — else fetches
   nothing and leaves it to the holders.
4. **Peers fetch it from holders only, checked against the pin**: the received-part check compares
   the sentinel's size and BLAKE3 with the pin; with no pin it is refused (today's no-hash path
   would accept it unchecked), and it is never `FetchFromOrigin` (a byte-range fallback means
   nothing for it).
5. **Who keeps copies**: the download pass makes it a candidate again — #421's minus HuggingFace —
   only with a pin, a live holder and a part of the model already here, scored as a part. Open:
   whether it belongs beside the chain's head (image rows enter at layer 0); time an image
   request's extra hop before deciding. Performance argues for a cache fill on a miss: a picture
   encoded by a remote holder comes back as f16 rows, zstd'd (`vision::decode_wire_embeddings`) —
   Gemma 3 4B 256 × 2560 × 2 B ≈ 1.3 MB, LLaVA 7B 576 × 4096 × 2 B ≈ 4.7 MB, so 0.7-2.5 s a picture
   at the ~1.9 MB/s peers uploaded at on 2026-11-07, before the rows go on to the chain's head. A
   node that had a picture encoded elsewhere fetching the encoder from that holder in the
   background (checked against the pin) encodes the next one itself.
   Not worth it (measured 2026-11-07): fetching the encoder from HuggingFace in parallel ranges
   (hf_transfer's way). One stream from its CDN ran 41-44 MB/s here, four ranges 47-54 MB/s (ABBA,
   128 MB each, `curl -r`), so ~3 s saved of ~20 on the 851 MB Gemma 3 encoder; the #422 probe's own
   one-stream fetch half an hour earlier took 10 s (~85 MB/s).
Live check: a probe's part download of a Gemma 3 4B lands `mmproj.gguf` with the listing's SHA-256
and the pin; a second probe fetches it from the first; a .276 node shows no new candidate.

#### #168 — A relayed tensor forward over 32 MB is refused instead of chunked
`P4` · network · **OPEN** — 2026-07-24 · history: archive § "Tensor-relay large-forward chunking (post-plan follow-on, deferred)"

**Re-verified 2026-11-17 on main** (a read of the code, not a run). The cap is `relay_seal::MAX_RELAY_TENSOR_BYTES`
(32 MiB, checked at seal and open); a forward past it is DROPPED by `try_relay_tensor` ("relay tensor seal failed —
dropping", returning on the first candidate), then sent over a libp2p circuit if one exists, else it fails "Peer not
connected" — not refused out loud. Only the app-level relay is capped: a direct forward goes to 128 MiB
(`MAX_ACTIVATION_SIZE`), a circuit has no byte limit (our relay server's `max_circuit_bytes` 0 since #473 (c)). With
Q8_0 activation
compression (default) a forward is ~1 byte an element, so 32 MiB is ~6,000 positions of a 14B, ~3,800 of a 70B, and
a prompt read in pieces (`prompt_chunks`, ≥ 512 positions, ≤ 16 pieces) reaches it per piece only past ~60-100k
tokens; a whole pass (an older peer, a picture, a kept pass) reaches it sooner. Fix shape: cut a relayed body at the
sender into sealed `RelayedTensor` frames (a new feature bit, checked at the sender; reassembly bounded like
`StreamReassembler`, reusing `chunk_layer_forward`), or keep each piece of a relayed segment's prompt under the cap
(no wire change). Prior art: go-libp2p treats a relayed connection as LIMITED (relay v2 defaults 2 min, 128 KiB —
enough to hole-punch); Petals moved hosting to directly reachable servers. Nobody ships bulk data through a relay;
a better hole-punch rate (#466) outranks this.

**Decided 2026-11-17: left until a forward is seen dropped.** Measured on the live node's info-level log, 10-31 →
11-17 (306 MB): no `relay tensor seal failed` line — the warning this drop logs — so it has not happened here
once. Each app-relayed frame is counted by kind (`RelayedTensor` in `network_traffic.direct_by_kind`,
`/api/admin/stats` and the diagnostics report), so whether the app relay carries tensors at all is read there, not
guessed; a peer on a circuit (the usual relayed path since #464) never reaches the cap.

`crypto/relay_seal.rs` refuses above `MAX_RELAY_TENSOR_BYTES` (32 MiB). Only a pure
application-relay path with an uncompressed, very long prompt reaches it; no case has been
measured. Reuse `pipeline_stream::chunk_layer_forward` and the `pending_activation_chunks`
receiver on the relayed path (each chunk sealed separately) when a dropped relayed forward is
reported.

#### #405 — Unconnected registry entries are bounded in all, not per delivering network
`P4` · network · **PARTIAL** — 2026-11-17: the first-contact wait FIXED in v0.3.296-alpha · history: #403's security review (`docs/invariants/network.md` § "A computer this node has not heard from is not judged allowed")

**Fixed 2026-11-17 (v0.3.296-alpha): a computer reached only through a relay no longer waits for a gossip repeat
before its
first request runs.** A capability it gossiped before its first relayed body filed its entry was dropped (the
`NodeCapabilityUpdate` arm installs into an existing entry only), so its requests were refused `NotHeardFrom` for
up to its next 40-min `QuietRepeat`. The dispatcher now holds it (`swarm_use::HeardBeforeKnown`) and installs it
when the computer next sends — no wire change, so the relay-eligible capability once planned here is not needed;
it also puts a relayed chain hop's `JUDGES_THE_COORDINATOR` bit on record at once. Security-reviewed before it
landed; two defects found and fixed (evidence § above). Prior art: #415's `before_identify`, which holds a catch-up
that lands before its Identify.

**Residual (OPEN).** `MAX_UNCONNECTED_REGISTERED` bounds the unconnected entries in all, blank ones evicted first
(#403), so a stranger minting keys that ALSO gossips a capability for each competes with honest relayed origins on
`last_seen`, at one gossip publish per key that every node hears. #299's answer for the replay memory is a bound per
delivering `NetGroup`; for relayed origins the delivering network is the relay's, the DE anchor for every honest one
today, so that bucket alone does not separate them — a design is needed first. No report or log names it. Wait for
one, or for a second bootstrap relay (#473 (a)).

#### #416 — A computer whose clock runs fast is not heard: the checks besides gossip's
`P2` · network · **NARROWED** — 2026-11-06 · history: the live node's log 12:23-13:25Z 11-06 (`773a3e85`, 33 s fast)

A message stamped more than a check's tolerance ahead of the receiver's clock is dropped, and a
home computer's clock passes 30 s between two of its syncs (a standalone Windows PC syncs once a
week — `SpecialPollInterval` 604,800 s, Microsoft KB 3205089 — and 20-50 ppm drifts 12-30 s in that
week; a WSL2 clock falls behind after the host sleeps). On 2026-11-06 a computer 33 s fast was heard
by nobody: this node dropped all 150 of its health pings, parts lists and credit messages in its
hour online. **Fixed for health pings and parts lists** (§ "Closed"): the network loop's gate takes
them 5 min ahead; **and for nicknames** (§ "Closed"), checked only by the record's own `verify` (5 min).
**Left, each on its own protection, so weighed one by one** (a security review
each, CLAUDE.md's routing): credit gossip (the gate keeps the ledger's 30 s for it, since
`verify_balance_report` refuses past that anyway; credits are dormant), pool notices
(`credit::ledger::CLOCK_SKEW_TOLERANCE_SECS`, 30 s, on credit forwards and removals, each behind a
replay table — `TREE_POOL_FORWARDS` by id, `TREE_POOL_REMOVAL_REPLAYS` swept at 300 s — and a
member-left notice's own `now + 30`; a widening must keep each table covering the whole window — a JOIN carries no
sender stamp, only the invite's expiry, set and read on the owner's own clock: re-read 11-06), the
owner's roster diffs (`pool/manager/gossip.rs::handle_pool_state_diff_gossip`, **5 s** ahead — but
diffs are opt-in, `pool.state_diff_gossip` default off, and a member that drops one has the full
state at the next periodic broadcast, ≤ `gossip_interval_secs` 600 s: a delay, P4; diffs are
owner-signed and generation-ordered, so widening it is safe when someone needs it), demand gossip
(`GOSSIP_SKEW_MS`, 30 s, gotcha #73's cross-sender slot) and relayed messages
(`relay_seal::RELAYED_SKEW_MS`, 60 s, behind `RelayReplayGuard`, whose memory a wider window
lengthens). **The owner is now told** (§ "Closed"): the release check reads GitHub's `Date` header
and the dashboard says so at 20 s off, which helps against every receiver, older releases included.
A node with update checks off reads no clock and is told nothing. **Next**: none is cheap now —
demand gossip needs its shared slot keyed per sender first (gotcha #73), relayed messages a replay
memory as long as the wider window, pool notices each replay table checked against it; the owner's
warning covers all three meanwhile.

#### #473 — A computer reached only by relay is looked for only through relays this node already holds a circuit through
`P4` · network · **OPEN** — 2026-11-17 · history: the US and India peers away since 11-16 (next_up "Peers away")

Two computers with no public address (US `a661155f`, India `bdd389de`) have not come back since 11-16. Read
2026-11-17 from this node's logs: before then the US one returned within 1-7 s of each of our restarts — a circuit
dial through the DE anchor, then DCUtR to its own address — and both returned only after OUR restarts, never between
them; so most likely both are off (another identity at the US household's address, on v0.3.277, connects every 10
min and is cut off as two releases behind; its own dashboard tells its owner to update). Nothing found on our side
keeps an ONLINE one away TODAY, because every node reserves on a bootstrap relay and the default list names one (the
DE anchor), where our cache already holds their circuits. Three gaps were found for a swarm with more relays, or a peer
that lost its circuit. **(a) OPEN, needed only once the bootstrap list names a second relay**: a lost peer is looked
up only if it named a direct internet address (`lost_peers::worth_looking_up`), and Kademlia never stores a circuit
address for an inbound peer (`identify.rs`), so a peer that reserved on ANOTHER relay is found only if it dials us.
Today every node reserves on a BOOTSTRAP relay (`relay::relay_preference`) and the default list names one, the DE
anchor, so a relay-only peer's circuit address is always one our cache holds (it advertises it at Identify). Fix
shape when a second bootstrap relay is listed: for a lost relay-only peer, try `/p2p/<R>/p2p-circuit/p2p/<peer>`
through every relay this node is connected to, rationed per tick. **(b) DECIDED, not doing**: keep the direct address
DCUtR reached a peer at (US's `68.3.213.210/udp/8800`). That address answers only while the NAT mapping the punch
made lives, and only to a simultaneous open; stored, it is dialled after a restart, when the mapping has gone, and a
filtering NAT refuses a plain dial — the circuit + DCUtR path already brings the peer back in 1-7 s (US, measured
before 11-16). go-libp2p keeps a connected address only 15 min past the disconnect (`RecentlyConnectedAddrTTL`) for
the same reason. **(c) FIXED in v0.3.298 (2026-11-18) — v0.3.296's fix never took effect**: our relay server cut every
circuit at 1 h (43 of
72 relayed connections here ended at the hour). .296 set no byte limit and a 30-day backstop in
`RelayServerConfig::default()`, but the one place a node builds its relay replaced the duration with the setting
`relay_max_circuit_duration_secs`, default 3600 — and its test read the struct's default, not that path. Seen in the
field 11-18: a circuit to the Italy peer through the anchor (on .297) ended at 60:00.0. Now the relay is built only by
`relay::server_config_for` (tested on the default settings, red with the setting read), the limits are private to
`relay.rs` and the setting is retired (`config::RETIRED_SETTINGS`; a value past `u32::MAX` s also panicked
libp2p-relay). A node that stops relaying ends its circuits (`docs/invariants/network.md` § "A relayed circuit
lasts while both ends hold it"). **Field check once the anchor runs the release carrying this**: a relayed
connection outlives 62 min (`circuit_lives.py`). Prior art: go-libp2p's AutoRelay pushes a node's new circuit
addresses to its connected peers by
identify-push, which is how they reach the DHT; libp2p relay v2 reservations last 1 h by default.

#### #799 — Other computers are listened for on IPv4 only
`P3` · network / reach · **OPEN** — 2026-12-28 · from a macOS source audit

**Now:** the node listens on `/ip4` for TCP and QUIC; IPv6 is dialled but never answered. Many home and mobile lines
that share one IPv4 address have a public IPv6 one each: two such computers use the relay where IPv6 would be direct.
**Counted 2026-12-29:** none of 7: every computer is reached directly over IPv4 from here.
**Next:** wait for the first that is not; then listen on `/ip6/::` beside it (a
failure to bind is no error), behind a look at everything that judges an address (`pool` LAN membership,
`dashboard_trust`, `relay.rs`, private mode): each has to know a home IPv6 address from a public one first.

### Speed on one computer

#### #833 — A small graphics card's split is placed without the room its worker takes later
`P3` · memory · **OPEN** (by arithmetic, not measured) — 2026-12-30 · related: #365, #831

**Now:** #831 leaves that room (~900 MB) when a spawn's split is sized to what its load read of the card. The plan before it is sized to the pool's room,
which stands in for the reading, and `refit_split_to_the_load` never takes a layer off. With under ~5 GB free the first plan may hold more layers than the
reading leaves beside the worker's share: a long question there can still be refused although it was planned for.
**Next:** let the refit move layers to the processor for this, its machine memory admitted (`admit_to_cpu`, as `fit_whole_placement_to_the_load` does).
**Keep:** no admission may refuse what is already spawned. Needs a 4 GB card, or this one with `max_gpu_vram_mb` and other programs' memory held.

#### #835 — A family that runs only whole on one computer is shown as ready when its parts are spread
`P3` · api, auto-manage · **OPEN** — 2027-01-01 · related: #390, #15

**Now:** Gemma 4 E2B/E4B and, since 2027-01-01, Inkling 2 run only on ONE computer holding every part (`GgufTensorMeta::runs_only_whole`). The
route planner and the loader know it; `every_shard_has_a_holder`, the search's "Chat" button (`admin_hf::search::swarm_model_id`) and
auto-manage do not. With its parts spread and no computer holding them all, such a model looks ready and every request ends in
`InsufficientCapacity`; auto-manage may also fetch single parts of it that nobody can use. Inkling-2-Mini is 11.9 GB at Q2_K, so few hold it whole.
**Next:** one answer on the registry, "can this model be served as it is spread", reading the family from the header, asked by all four; a
download of such a family by auto-manage is whole or not at all (`whole_runs` is the pattern).
**Keep:** found by review, not by a report; no user has met it.

#### #832 — A split's part of a finished conversation is not kept in place where no copy fits
`P3` · memory, perf-split · **OPEN** — 2026-12-30 · related: #10, #321, #830

**Now:** #830 keeps a finished conversation's own cache where no home holds a whole copy, for a model that runs whole on one computer. A part of a split
copies its save (`finish_chain_insert`) while the reply is still being written, so it cannot hand its cache over; where no copy fits, the next turn reads
from its first word on every computer.
**Next:** the same at the release of the request (`DaemonMsg::ReleaseRequestKv`), keyed by its block chain.

#### #825 — The card could read a mixture's experts out of the model's files in place, and a load would copy nothing
`P3` · perf-local, memory · **OPEN** (measured, not built) — 2026-12-30 · related: #824, #366 (5)

**Now:** A 30B mixture beside a card still loads in 6.4-9.6 s here, 5-7 of them reading 10 GB the page cache already holds, and then
the machine holds them twice. Under WSL2 the driver takes a file's own cached pages (`mmap` shared and read-only,
`cuMemHostRegister` with `READ_ONLY`): 3.9 GB of parts in 0.30-0.38 s, bytes right (`~/swarmllm-gate/n1230/pin/filemap.c`). But the card
then copied out of them at 2.3-3.4 GB/s against 5.8-6.0 from memory of our own: the cache's pages lie scattered. At 38-55
experts a word that is ~8 ms on a word of 22.

**Next:** start in place and move each layer's stack to memory of our own between replies (its addresses are one table on the
card, `ExpertBank::host`), so the first word comes ~5 s sooner and a later one is as fast as now. First: is the copy as slow on native
Linux, and does its driver take file pages at all (a tester's 12 GB card)? Refused → today's way.

**Keep:** without `READ_ONLY` the driver refuses (`OUT_OF_MEMORY`); a private writable mapping is copied page by page (2.1 s).

#### #629 — A reply guessed by a guess head, a small model or the conversation's own words checks one guess a place
`P4` · perf-local, model-independent · **PARTIAL — a block drafter's guesses are a tree since 2027-01-02** — 2026-12-19 · related: #628 (coupled noise), #134 (draft trees)

**Now:** one computer checks a TREE of a block drafter's guesses, on a card and on a processor (`draft_tree::BlockTree::grown`,
`docs/invariants/inference.md` § "On one computer a block drafter's guesses are a tree"). Ternary Bonsai 2 9B on the 3070 against one line of the
same guesses: +4 to +30% greedy, +18 to +36% at temperature 0.7. The 2026-12-19 premise check had put it at 3-5%: it priced a second candidate at
ONE place, for a chain; a block names fifteen places at no extra draft, so a tree spends rows wherever they are likeliest to be kept.

**Next:** the other guessers check lines. A guess head would have to guess once a branch (each guess is a forward: 1.5 ms on the 27B), so it can
offer siblings of the words it is unsure of and nothing below them; count how often its second word is the one kept before building. A small model
(`sibling_drafter`) already grows trees for a split.

**Keep:** growing a tree for the words the reply's shared noise will draw gains nothing (measured 2026-12-19 and 2027-01-02). Published second
candidates at one place: +0.10-0.17 acceptance at 0.42-0.51 (SpecHub, arXiv 2411.05289; GLS, arXiv 2506.05632; Khisti et al., arXiv 2410.18234).
Prior art: SpecTr (arXiv 2310.15141), SpecInfer's and Sequoia's token trees, EAGLE-2's dynamic trees. Ours needs no residual distribution: every
check draws with the shared noise, and a branch is kept where it equals that draw.

#### #609 — A processor's prompt at an agent's depth is a third to two thirds attention, and its kernel leaves half a core idle
`P2` · perf-local · **OPEN (six-row tiles shipped in v0.3.347: an 8K prompt +4%; levers left below)** — 2026-12-15 · related: #606, #179, #546

**Measured 2026-12-15** (Ryzen 7 5800H, the live node stopped, `attn_bench` in Llama-3.2-3B's shape `24,8,128`,
`n1215/attn_depth`, `attn_scale`): a 512-row prompt chunk against 8,192 keys over 8 layers takes ~1.03-1.12 s on 8
threads (half cache) — ~3.7 s over the 3B's 28 layers, so attention is ~30% of an 8K prompt (~90 s), ~55% at 20K and
~70% at 40K (ESTIMATED from the chunk cost; the window's long profiles died in a heat stop, gotcha #1305). Thread
scaling, same kernel: 1 thread 38.5 GMAC/s, 4 threads 129 (0.84 a thread), 8 threads 220 (0.71) — one thread is ~55%
of a Zen 3 core's 16 MAC a cycle, and the loss past it is the all-core clock and heat, not the kernel. **Prior art**:
the kernels already tile as llama.cpp's `ggml-cpu/simd-gemm.h` does (`GEMM_RM × GEMM_RN`: 6 × 2 on AVX2 — 12 + 2 + 1
of 16 registers — 4 × 4 on NEON) and as its tiled flash attention (PR #19012, #19422); ours scores 4 × 2 and sums
values 4 rows × 16 lanes. **Tried**: six-row tiles for both (the same arithmetic per row, #179 untouched —
`the_vector_kernels_are_the_portable_arithmetic_exactly` at 5 and 6 rows), A/B window `n1215/tile_ab` (one thread,
eight threads) and `n1215/tile_e2e` (an 8K prompt through `prefill_bench`). Integer scores stay 4 rows.
**Measured 2026-12-15 17:02-17:55Z** (the live node stopped, one binary, ABBA across processes, min per arm, 512 rows
at 8,192 keys over 8 layers): one thread, half cache 5,358 ms at 4 rows → 4,808 with both six-row tiles (**−10.3%**;
values only −3.4%, scores only −6.7%), the 8-bit cache 5,339 → 4,945 (−7.4%); eight threads, half 959 → 896 (−6.6%),
8-bit 1,021 → 947 (−7.2%). **An 8,000-token prompt end to end** (`prefill_bench`, Llama-3.2-3B, the default 8-bit
cache, 8 threads, `n1215/tile_e2e`, 18:14-18:25Z, ABBA): 84.6 / 82.7 s at four rows, 79.5 / 79.9 s at six — **96.7 →
100.7 tok/s (+4.1%)**, decode at 8K 73.1 → 72.2 ms. **Six rows are the default since 2026-12-15** (`attn_rows::
score_tile_rows`, `value_tile_rows`; A/B `SWARMLLM_QK_ROWS=4`, `SWARMLLM_PV_ROWS=4`). **ARM** (CI `ubuntu-24.04-arm`, a
Neoverse, 4 threads, the same chunk, three ABBA rounds): half 3,436 → 3,303 ms (−3.9%), the 8-bit cache in integers
(value tile only — integer scores keep four rows) 3,541 → 3,471 (−2.0%). Apple M1 (CI `macos-15`, a noisy VM, min of
six): half
3,416 → 3,228 (−5.5%; median −5.7%), the 8-bit cache 3,195 → 2,761 (median level). **Decode** (one token, Qwen2.5-7B's
shape — 28 heads over 4, seven rows a key head — 8 threads, `attn_bench` ABBA, live node stopped, 18:54-18:57Z): min of
two rounds, 4 rows → 6: half 14.6 → 14.2 ms at 8K, 28.5 → 28.0 at 16K; 8-bit 11.5 → 12.0 at 8K, 21.4 → 21.1 at 16K — level
within the rounds' spread (8-bit at 8K ran 11.5-12.7 at 4 rows), so the six-row default costs a decode nothing.
**Tried 2026-12-15 19:25-20:13Z — the value sum's sub-block, no lever** (`KEY_SUB` 32 against 64, llama.cpp's
`GGML_FA_TILE_KV` in `ggml-cpu/common.h`, and 128; one binary behind a temporary `SWARMLLM_PV_KEYS`, the live node
stopped, `n1216/pv_keys`, min per arm): 512 rows at 8,192 keys, eight threads, half 889 / 895 / 888 ms, 8-bit 937 /
962 / 946; one thread half 4,806 → 4,747 (−1.2%), 8-bit 4,941 → 4,983 (+0.9%); decode at 16K (Qwen-7B shape) 7.7 →
7.6 and 6.0 → 5.8 ms; an 8K prompt end to end 100.7 / 100.2 → 99.6 / 98.9 tok/s. Level everywhere — 32 value rows
already sit in L1 beside a tile's scores; the switch was taken out. **Tried 2026-12-18 ~20:00Z — the score tile's
reduction, not reachable**: `lane_trees`' nine `hadd`s a six-row tile written as two shuffles and an add (the same bits:
a test over every ordered pair of specials held them to `hadd`'s, and caught that this Zen 3's `hadd` keeps the even
lane's NaN where Intel's pseudo-code reads the odd), behind a temporary `SWARMLLM_QK_SUMS`. Before timing, the release
`attn_bench` was disassembled: **LLVM folds the shuffles and add back into `vhaddps` for `target-cpu=znver3`** — no
new `vshufps`, six fewer `vhaddps` (the two branches merged), so both arms were the same code and nothing was timed.
Only inline assembly could test it, and an eight-vector tree is where `hadd` does useful work in every lane (llama.cpp's
`hsum_float_8` avoids it for ONE vector). Taken out (gotcha #1327). **Left**: nothing in this kernel's form — a dot per
score against llama.cpp's outer-product GEMM tile is #179's arithmetic and stays; an x86 prompt lever now has to read
fewer bytes or change that arithmetic deliberately (integer scores cost 8 operations a pair-block against the widened
path's 4 multiply-adds, so a `maddubs` tile needs a cheaper reduction per block than #606's, not just a tile).
**Measured end to end 2026-12-17** (`prefill_bench`, Llama-3.2-3B, the default 8-bit cache, 8 threads, 512-row
chunks, `SWARMLLM_PROFILE=1`, one run each, the live node stopped, `~/swarmllm-gate/n1216b/depth/`): an 8K prompt
114 tok/s, attention **33.5%** of its passes (FFN gate+up 27.8%, down 16.5%, Q/K/V 9.3%); 20K 73 tok/s (274 s),
attention **56.3%** — the estimates above held. The 20K prompt's attention is ~3.4e13 multiply-adds in 154 s,
~223 GMAC/s: the `attn_bench` chunk's rate (~220), so that microbenchmark is a faithful proxy, and a prompt lever
must raise the kernel's own rate. Decode after the prompt: 64.6 ms at 8K (attention 25%), 90.6 ms at 20K (53%) —
~2.4 and ~3.1 GB read a token (weights + 60.9 KB of 8-bit cache a position), ~34-37 GB/s, this machine's
memory-bandwidth floor: decode has no lever left but reading less (#606). 40K was stopped by the safety kit's heat
line (Windows' zone at 93 C or more for 310 s, ~19.5K positions in): this laptop cannot hold 8 threads that long,
so ~70% at 40K stays an estimate.

#### #606 — A processor's decode at an agent's depth reads the f16 cache, not the weights: an 8-bit cache halves it
`P2` · perf-local · **OPEN (steps 1-3 and 1b done: on by default in x86 AVX2 builds and on 64-bit ARM since
2026-12-15; residual: the card (step 4))** — 2026-12-14 · design debate
2026-12-14 · plan: `docs/plans/q8_kv_cache.md`

**Step 1, 2026-12-14**: both processor kernels read an 8-bit cache in registers, bit-exact against the f32 kernels on
its values; `attn_bench` (3B shape, ABBA × 4, one binary) put its attention at **0.47-0.53× of the half cache's at
32,768 positions** (61.2 against 129.3 ms on 16 threads, 52.2 against 97.7 on 8) — well under the 0.8× kill line. Not
yet: the cache itself (step 2), quality (step 3), the card (step 4).
**ARM FAILED the falsifier** (CI's Apple M1, 3 threads): 32.8 ms against the half cache's 26.3 at 8,192 positions —
there attention is bound by arithmetic, and the exact kernel does ~3× the half cache's work a value. Step 1b: the
query quantised too and K's dot in integers (`sdot`), V's scale folded into the weight (the plan's § ARM).
**Step 2, 2026-12-14**: the cache itself, behind the switch — kept as 8-bit rows, priced as held, every reader that
needs values through `kv_write::values_of`. In Llama 3.2 3B on the 5800H: decode **−17% at 12K positions** (77.7-79.5
against 94.1-94.7 ms), −10% at 8K, the cache 733 MB against 1,380 at 12K; the prompt read level with the half cache
once a many-row call widens each chunk once (83.7-84.2 against 84.4-84.5 tok/s at 8K).
**Step 3, 2026-12-15 — quality, measured** (`~/swarmllm-gate/n1214/q8_quality/`, `q8_families/`): processor-only
nodes in a network namespace, half cache against 8-bit, each reply scored token by token against llama.cpp on the
same prompt (`score_against_reference.py`). A code hidden at 10%, 50% and 90% of the prompt — Llama 3.2 3B at 8,837
tokens, Qwen2.5 Coder 7B at 5,023: all 12 replies found it (5 of 5 at 14,625 before a heat stop), the 8-bit replies at
llama.cpp's first choice for **272 of 276 tokens** (half: 303 of 304), the other four its second within 0.019-0.303
logits. Five more families (a ~2,400-token document with the code in it, and a short question; Gemma 2 2B, Phi-3.5
mini, Phi-4 mini, Qwen3 1.7B, Mistral 7B v0.3): **582 of 604 tokens rank 1 against the half cache's 584 of 608**,
every miss of either a rank-2/3 near-tie or a SentencePiece re-tokenisation artifact the scorer documents (largest
gaps 1.55 and 1.44, both on SentencePiece models); every 8-bit reply found the code (Qwen3.5 2B too, unscored).
**ON by default in x86 AVX2 builds, and on 64-bit ARM since step 1b** (`layers::Q8_CACHE_BY_DEFAULT`;
`SWARMLLM_KV_Q8_PROCESSOR=0` keeps halves).
**At 10 threads, one binary, ABBA** (`~/swarmllm-gate/pv546/ab10.out`, 8K deep, 2026-12-14 21:45-22:06Z): Llama 3.2
3B decode **70.2-70.7 ms against 80.9-86.0 (−13 to −18%)**, Qwen2.5 Coder 7B 131.2-131.7 against 134.2-140.8 (its 4
KV heads make the cache a smaller share of each step); the prompt read 1.6% slower on the 3B (97.6 against 99.2
tok/s), level on the 7B (49.0 against 48.8). `attn_bench` in the 7B's shape (`28,4,128,28`, 10 threads): 8-bit
**0.73× the half cache's attention at 8K, 0.75× at 16K**. Widening each chunk first does NOT help a decode's rows: at
the 7B's 7 query heads a KV head (two register tiles) it took 12.2-13.7 ms against 10.5-11.1 in registers, at the 3B's 3
16.1-18.7 against 14.0-14.5 — so only a prompt task (16+ rows) widens first. A saved prompt (#605) is written as the rows:
Llama 3.2 1B, 5,844 positions, **101.8 MB against 191.5**, restored in 82 ms, the turn after a restart 1.69 s, the
same reply (`n1214/saved_prompts/rig_q8.out`). **Residual**: the card (step 4).

**Step 1b BUILT 2026-12-15** (`attn_rows::QueryQ8`, `SWARMLLM_Q8_SCORES=integers|values`, default integers on ARM
only). Decode attention, Llama-3.2-3B's shape, min of 32 (CI `ubuntu-24.04-arm`, 4 threads; the M1 found no runner
twice): 2,048 / 8,192 / 16,384 positions — half 11.3 / 44.6 / 87.9 ms, 8-bit over values 13.3 / 52.0 / 103.9, 8-bit
in integers **10.8 / 42.2 / 84.2** — the 8-bit cache goes from 17% slower than halves to ~5% faster, at half their
memory. On x86 integers save nothing in a step and cost ~6% of a prompt (plan § Step 1b), so x86 stays on values.
**ARM's prompt pass, measured and fixed 2026-12-15 evening**: a 512-row chunk in eight integer lanes took 1.14× the
half cache (two conversions and two multiply-adds per pair-block ran the integer kernel at float speed); summed in
integers first (four lanes, llama.cpp's NEON q8_0 dot) it is **1.03×**, and decode **0.93×** (was 0.95×) — plan § Step
1b. **ARM keeps 8-bit rows by default since 2026-12-15 night**: on two Apple M1 runners (`macos-15`, `macos-26`) decode at
2-16K took 0.91-0.99× the half cache, a prompt chunk 0.89-0.91×; replies in integers matched values' at every depth
(Llama 3.2 3B and Qwen2.5 Coder 7B, x86, the same bits as ARM's kernels) — plan § "On Apple M1, four lanes", § "Reply
quality, integers against values".

**What it costs:** after #546 the processor's decode attention is on the memory-bandwidth floor — Llama-3.2-3B reads
114,688 bytes of f16 cache a position and slows 2.7 ms per 1,000 positions on a Ryzen 7 5800H (12-04) — so at 32K
positions it reads 3.6 GB of cache per token against ~2 GB of weights (~146 ms/token, 6.8 tok/s), at 64K ~232 ms. An
agent's conversation lives there (OpenClaw sends 6-40K tokens a turn, #604). **Plan:** an 8-bit cache read in
registers (one U8 tensor a row with its f16 block scales, 17/16 B a value; exact against the f32 kernel on the
dequantised rows, so #179 holds) — ESTIMATED 32K 146 → ~106 ms, 64K 232 → ~152 ms, the cache at 64K 7.5 → 4.0 GB; on
the core group's three cards the card step is what keeps a 16K turn of a 27-35B on cards. **First step is a
falsifier**: the kernels and an `attn_bench` arm, killed if Q8 attention is above 0.8× of f16's at 32K on x86 or not
faster at 8K on ARM. Prior art: llama.cpp `-ctk q8_0 -ctv q8_0`, Ollama `OLLAMA_KV_CACHE_TYPE=q8_0`, vLLM
`kv_cache_dtype=fp8`.

**Where an agent's depth goes now, measured 2026-12-18 ~18:20-18:36Z** (main `0f513b383` = the processor code of
v0.3.350; Llama-3.2-3B, `prefill_bench` release, 10 threads, no card, 8-bit cache, live node stopped, the safety kit;
`~/swarmllm-gate/n1218/depth/`). Prompt 8,000 tokens: 74.0 s (108.1 tok/s), then writing at 63.3 ms a token. Prompt
20,000: 288.1 s (69.4 tok/s), writing 85.0 ms. The kit's heat stop (thermal zone ≥ 93 C for 300 s) ended the run
during llama.cpp's 20K arm, before the 32K arms. Same sitting, llama.cpp `4b1a27f` (September; master has no
`llama-batched-bench`), `-npp 8000 -ntg 32`: prompt 64.9 tok/s, writing 123.6 ms. A two-point fit (time = weights +
attention, attention ∝ N² for a prompt, ∝ N for a step), to plan by, not to quote:
- **Writing**: 48.8 ms + 1.81 ms per 1,000 positions, so attention is 43% of a token at 20K (~54% at 32K). The 12,000
  positions from 8K to 20K read ~730 MB more of the 8-bit cache per token in 21.7 ms: ~34 GB/s, against this
  DDR4-3200 machine's ~42 GB/s in practice. About 20% headroom is left, short of reading fewer bytes.
- **The prompt**: weights ~172 tok/s, attention ~200 GMAC/s (f32, ~60% of what the attention kernel's peak allows on
  this Zen 3). Attention is ~60% of a 20K prompt's 288 s, and ~70% of a 32K prompt's ~10 min (extrapolated). An
  agent's long turn pays most at the prompt, so a turn that is NOT re-read pays most of all: saved prompts (#605) and
  the prefix cache. Faster arithmetic has a ceiling of ~1.6× on that 60%. Integer scores computed per row were measured
  on AVX2 on 12-15 at −6% of a prompt (above). The open design is a tile of query rows multiplying each K byte block
  once (`maddubs`, no VNNI on Zen 3).

#### #548 — A processor's tensor-parallel step dispatches its parallel work from outside the thread pool
`P3` · perf-local · **OPEN (measured, not built)** — 2026-12-04 · found measuring #547 · evidence: `docs/DIAGNOSTICS.md`
(`attn_bench`'s row), `docs/invariants/inference.md` § "The processor keeps its KV cache as f16"

**What it costs:** a rayon parallel call made from a thread outside the pool that runs it waits ~30 µs to be picked
up; from one of the pool's own threads, 2-5 µs (a micro-test on an 8-thread Ryzen 7 5800H: 2.4 µs for 16 tasks, 4.4
for 64, ~32 µs from outside). A node's decode runs inside a pool (`cpu_pools::in_phase_pool`, wrapping
`SplitModel::forward_once` and `forward_batch_once`), but `SplitModel::forward_tp_phase` (a tensor-parallel group's
half-layer, called from `model_worker`'s TP arm on a tokio `block_in_place` thread) runs `forward_attn` and the FFN
with no pool: on a processor rank every matmul, the attention's two passes and each activation pay the outside
wait, twice a layer — an estimated ~10 calls × 30 µs a layer, several ms a word-piece. Tensor parallelism is opt-in
(`inference.tensor_parallel`, default false), so only an owner who turned it on with processor computers on a LAN pays
it. Smaller, measured negligible: prompt chunks over 32 positions that are not the owner's (`in_phase_pool` returns
`f()` on the caller — a few ms against seconds of reading) and a processor guess head's scoring (`mtp_score_table`,
`block_drafter::block_logits`: one or two calls a step).
**Fix:** wrap `forward_tp_phase_unpaced`'s processor work in `cpu_pools::in_phase_pool` as `forward_once` is.
**Verify:** a two-node LAN rig on processors with `tensor_parallel = true` (none exists yet), word-pieces a second
before and after inside one binary, and the mechanism — the TP arm's step time against a pool-wrapped A/B.
**Prior art:** rayon's own documentation of `ThreadPool::install` (work submitted from outside a pool is injected and
the caller blocks; from inside it is pushed to the local deque) — none needed beyond that.
**Superseding design (12-07, `docs/plans/lan_by_speed.md` § 5):** today's LAN tensor parallelism is likely replaced,
not repaired — a feed-forward-only split (one exchange a layer, a stateless helper, the owner's own SPILL layers only,
since processor-only TP needs the owner to hold every layer) admitted by a measured break-even `s ≤ 0.4·f·t` (saving
`(f·t − s)/2` with the owner working while the frame is in flight). It is gated on a half-day kill bench (phase 4 of the
plan: the slice's ceiling at 512 and 4K depth, the home server's memory, a 10 KB echo over today's request-response);
predicted +20-35% on a processor share, never the 20-30 tok/s bar. This entry's one-line fix still applies if the old
path is kept.
**Also (2026-12-24, by arithmetic, not run):** a group's partial sums travel as JSON (`TpAllReduceRequest::partial_data`, `TpRingChunk`),
which writes a byte as 3.6 characters under a 4 MB cap: at 4,096 wide about 75 positions, and a group reads its prompt whole. So a longer
prompt's sum never leaves its computer. A kept path needs the tensor frame, as a picture's rows got in #738.

#### #543 — A card's step recordings carry their own memory allocations, so enough of them run the card out of address room
`P2` · perf-card · **OPEN (designed, not built)** — 2026-12-03 · history: gotcha #1235, `docs/invariants/inference.md`
§ "A capture the card refuses memory sheds the coldest shapes"

**What it costs:** a decode step's CUDA graph is captured while its tensors are allocated stream-ordered, so every graph
holds memory-allocation nodes; at ~460 instantiated graphs (18,173 allocation nodes) the card refused further captures
"out of memory" with 1.3 GB free, and every step after ran uncaptured (8-13% slower, the .327 re-cut). .327 sheds the
coldest shapes (`DecodeGraph::after_running_out`) and .328 keeps one exec per group across shapes (462 → 53, `c0549c319`)
— both stay under the ceiling; neither removes it. **Prior art (12-03, sources in the research note
`memory/archive/overnight_1203.md`):** PyTorch's default allocator routes a capture's allocations to a PRIVATE POOL of
blocks it `cudaMalloc`'d in relaxed capture mode (`CUDAGraph::capture_begin` → `beginAllocateToPool`), so its graphs hold
kernel nodes only, and frees nothing a live graph baked; graphs may share one pool if they replay in capture order.
llama.cpp's VMM pool reserves a large virtual range up front (`cuMemAddressReserve`, grown with `cuMemMap`) and captures
in relaxed mode, so its graphs hold no allocation nodes either; it drops its graphs when the legacy pool flushes. vLLM
and SGLang capture every batch size against ONE shared pool, largest first, into static input buffers. NVIDIA documents
no cap on allocation nodes; virtual addresses are fixed when the node is created, which fits "out of memory" with
memory free (inferred, not documented). **Design to weigh:** an arena reserved before the first capture (a VMM range
grown by mapping, as llama.cpp), every allocation made under capture handed out from it at a fixed address, an
unavoidable `cudaMalloc` in relaxed mode, nothing in it freed or reused while a graph that baked the address may replay
(one stream, capture order — what keeping one exec per group already gives). Needs candle's CUDA allocations routed
through the arena while capturing (`vendor/candle`, `cuda_pool`). Measure first: allocation nodes per graph
(`SWARMLLM_COUNT_KERNELS=1`) and whether the 53 execs of .328 still meet the ceiling on a long day.

#### #541 — A whole model on one computer guesses with nothing but n-grams where its family has a small sibling
`P1` · perf-local · **BUILT — field check left** (the processor and the card) — 2026-12-03 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #541; evidence: `docs/invariants/inference.md` § "A whole model guesses with a small sibling"

**Now:** A whole model now loads a small sibling of its family as drafter (`engine_drafter::beside_a_whole_model`,
`SplitModel::attach_sibling_drafter`), on the processor, on the card (same device and pool), and on the processor
beside a card+processor split (`SiblingSeat::OnTheProcessor`, 12-11). It lends its room back
(`SIBLING_LEAVES_CONTEXT_OVER`), is fetched where it fits, is charged by the pool, waits to read until the reply has
paid for it (ski-rental), keeps its conversation across replies, and takes rounds only where it writes faster.
Measured (greedy, replies identical): processor Qwen2.5-14B + 0.5B 2.03x code / 1.72x prose; RTX 3070 Coder-7B
1.41-1.63x code, prose 1.00-1.05x. The hybrid seat read ~3% slower on prose and code at v0.3.341 because the first
read was priced at the target's card rate; priced by the sibling's size (`split::read_price`) it stayed attached with
no read, decode within noise (12-13).

**Next:** Field: count `small sibling none (no room beside one conversation)` over a day of hand-offs, and see a
processor peer list the 0.5B beside a whole 7B/14B; the 70B on `aa3d1e66` once a release carries the hybrid seat.

**Keep:**
- Unmeasured: (d) the Mac and ARM processors. Residual: the carried pace is the LAST reply's (a prose reply between
  two code replies prices the second out until 8 replies pass); the head and block drafter still take rounds by
  acceptance.
- Dropped: reading only a window of the prompt (`SWARMLLM_SIBLING_READS_BACK`): a 1,540-token rewrite lost 15-30%.
- A/B: `SWARMLLM_SIBLING_DRAFTER=0`, `_ON_CARD=0`, `_LENDS=0`, `_START=at-once`, `_KEEPS=0`, `_ROUNDS=acceptance`,
  `_ON_HYBRID=0`, `_PACE_CARRIED=0`, `_READ_PRIOR=target`, `SWARMLLM_GRAPH_EXECS=per-shape`.
- Thin web read: a MoE target with experts on the processor got slower with a draft (38.3 -> 15.9 tok/s); (h)'s pace
  rule must refuse it there; test that case.

#### #459 — A recent Intel desktop or laptop multiplies a prompt with its newer instructions, not yet timed on one
`P3` · perf-local · **PARTIAL** — 2026-11-15 · evidence: `docs/invariants/inference.md` § "x86 reads a prompt's rows on 512-bit registers"

**Now:** an AMD Zen 4 or later and an Intel Ice Lake to Rocket Lake or server chip multiplies a prompt's rows on 512-bit
registers and, since 2026-12-29, by lanes; Intel's desktop and laptop chips from Alder Lake on, which have AVX-VNNI alone, do the
latter at 256 bits (`avx2::dot_pair_by_lanes`: the product alone 1.33-1.47x for Q4_K, 1.15-1.23x for Q5_K on servers with the wide
registers switched off). A/B `SWARMLLM_REPACK_LANES=0`, `SWARMLLM_REPACK_AVX512=0`.

**Next:** (a) a whole prompt timed on a real laptop or desktop of that kind (Australia's i7-12700; GitHub has none). Q6_K, whose
sums take a `madd` by ones, has no body for them: about 15% by instruction count.
(b) **Q5_K at 4-8 rows (a guess check) on a pool wider than half the cores**, which fetches nothing ahead
(`cpu_pools::weight_prefetch_for`): the fetch gives 1.02-1.23x there (Ryzen 7 5800H, 8 threads, 33 MB weights from memory)
and 1.9-2.6x at one thread on Zen 4 and Zen 5; one and two rows lose 2%, as the rule found. A distance for the rows and the
kind, not for the pool alone; never where `PrefetchPaused` holds (a prompt).

**Keep:** every type's unsigned side is at most 128 and its signed side at most 127, so a `maddubs` pair never saturates and
all bodies give the same i32 sums. llama.cpp uses `dpbusd` only where a `madd` by ones follows (Q4_0, Q5_x, Q8_0), never in
its Q4_K and Q6_K dots.

#### #453 — The decode-width re-check can pick a wider width that decodes slower over a whole reply
`P2` · perf-local · **BUILT — awaiting a widening gate arm** — 2026-11-14 · evidence: release checks of v0.3.284 and v0.3.288 (`~/swarmllm-gate/v0.3.28{4,8}-alpha/out/speed.moe_*.node.log`); `docs/invariants/memory.md` § "A wider pick is proved in blocks before it is kept"

**Built 2026-11-14 (option (a), in blocks)**: once the re-check takes a WIDER width, decode proves it over 4 blocks of 8
plain steps — pick, default, default, pick, the first 2 of each block not counted — and keeps it only where its steady
median is below the default's (`cpu_pools::PROVE_BLOCK_STEPS`, A/B `SWARMLLM_DECODE_PROVE=0`). Prior art: FFTW/TVM
time candidates in one burst and guard only timer noise; llama.cpp does not tune; Emurian et al. measured 8%+ between
a short run and steady state on thermally adaptive chips — none re-validates a pick under sustained load. Verified
firing on gpt-oss-20b (4 of 4 arms: kept 8 twice, went back to 4 on a tie and on a sub-5% win under the margin since
dropped; replies 17.2 on vs 17.7 off, noise). The Qwen3-30B rig never widened in 12 cooled arms, so the reversal case
itself is unmeasured: **open** — read the next gate's MoE arms' `proved=` field (gotcha #1086's middle slots are where
.284/.288 widened). The original report follows.

#396/#399's side-by-side re-check (5 samples each) settles Qwen3-30B-A3B Q2_K (experts of 26 card-held layers in RAM,
the owner's request) on 4 threads in most workers, decoding 20.6-22.2 tok/s. In three release-check workers it took a
wider width, and every one decoded slower for the whole reply: v0.3.288 `moe/cand/2` re-checked "4:68ms against
6:37ms", took 6, decoded 19.1; `moe/cand/3` "4:63ms against 8:46ms", took 8, decoded 15.8 (63 ms a token — the width it
re-checked at 46); v0.3.284 `moe/cand/2` "4:51ms against 6:38ms", took 6, decoded 16.6. The processor zone read 90-92 °C
mean in those runs, as in the runs that kept 4, so the run-level heat does not separate them; a wider width heating
the cores over a reply, which a sub-second re-check cannot see, is the first hypothesis, not established. #399 already
records the open half ("why a paired re-check reads equal widths that decode ~7% apart is not established"). Not this
release's code: v0.3.288 changed no inference path. One dip kept 4 (v0.3.286 `moe/cand/2`, 17.9), so not every slow
run is the width. The swapped re-run that day (`~/swarmllm-gate/v0.3.288-alpha-abswap-split|moe-1343/`, 4 replies an
arm) agrees: the two workers that kept 4 decoded 24.8 and 21.9 median, the two that took 6 ("4:57ms against 6:43ms")
and 8 ("4:45ms against 8:41ms") 21.7 and 20.8 — each binary drew one of each. Options to measure first: (a) re-time
the chosen width over the first reply's steady steps and fall
back to the default when it decodes slower than the default's re-check; (b) widen only on a margin that holds over a
longer re-check. Prior art to look up before building: how llama.cpp's `-t` default and any autotuner (FFTW's
measured planner, ATLAS) guard against a timing that sustained load does not reproduce. Rig: the release check's
`moe` step, `SWARMLLM_OWNER_DECODE=contribution` as the control arm.

#### #366 — A model split between the card and the processor decodes at the processor's pace; the card can guess for it
`P2` · perf-local · **PARTIAL** — 2026-10-28 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #366; evidence: `docs/invariants/inference.md` § "A whole model's processor-held layers sit early in the middle, so the card can guess"

**Now:** Shipped: the processor run sits early in the middle so the card guesses (`hybrid::processor_run`,
`CardGuesses`), 1.35-1.73x (Qwen2.5-14B, 23-24 of 48 on a 3070 Laptop); the stand-in for the skipped run with a prior
and carry (`RunStandIn`, `StandInPrior`, 1.13-1.20x at the default placement, 1.14-1.43x at 15 of 48); across
computers (10-29, 1.96x code / 1.50x prose on the Australia link); a MoE by use, BUILT 12-11 (expert bank, pool places
by use): Qwen3-30B-A3B Q2_K decode 31.5-37.8 vs 25.8-27.3 tok/s; 12-31 a missing expert is multiplied by the processor and
copied beside the step (66.5 to 80.6 tok/s, `bank_answers`). Launch cuts are done: a dense card step is bound by
the weight read (7B: 13.6 ms of kernels, ~82% of bandwidth).

**Next:** (5)(f): gpt-oss in banks shipped 12-31 (25.7 to 56.4 tok/s); its 13 MB experts answered by every core but one
for the owner's own replies since 12-31 (four before: 14% more in the mean, 7% on a cool laptop, `answer_threads`, `threads_beside_a_step`); left: that on a computer with more cores or slower ones among them. (5)(h) counted 12-31, not a lever: beside a processor BY LAYER
checks of 2-16 words pay (Qwen3 14B 11-29% less time than their words one by one, Gemma 4 12B 19%), in a bank under the slots' cap they cost 2-4% (`n1231/wide.py`). (5)(C)(a): price a banked placement from its hit rate once a peer's banked decode is measured (planner now
prices it as the by-layer share, ~1.3x slow); a peer that serves a split's part could not tell of its banks before 12-31 (`WorkerMsg::ExpertBanks`), so
read `resident.expert_banks` once it runs a release with that. Item 2: measure a split card share at P0 vs P3 before building a
keep-awake kernel (a split that cannot guess runs the card at 435 MHz, 6.6 vs 15.4 tok/s). Item 3: capture the split's
guess forward as a graph. Across computers: (a) a tree of the head's guesses, (c) choose stand-in vs drafter by kept
per round.

**Keep:**
- Dropped 12-31 by replay (`n1231/oss/{replay,uneven}.py`, traces of 512-640 words): which miss earns a copy and which slot it takes (best rule, use with a
  half-life of 16 words: 3% of a gpt-oss word, 0.5% of a 30B one; the future known 24% and 8%); slots shared unevenly by layer (1-2%).
- Dropped: guess-ahead of the next layer's experts (`expert-ahead` branch) lost 10-12%; post-verify drafting for the
  card (kept in ~3-15% of rounds); a second guess chain (item 6: +0.2 tokens for ~60-120 ms) until a check's
  per-position cost falls; mixed banked/whole layers (not built); pinning on a side thread (no gain).
- A/B: `SWARMLLM_CARD_GUESS_PRIOR=0`, `SWARMLLM_FAR_RUN_GUESSES=0`, `SWARMLLM_EXPERT_BANK=0`,
  `SWARMLLM_EXPERT_SLOTS=n`, `SWARMLLM_BANK_PROMPT_STACK=0`, `SWARMLLM_BANK_ANSWERS=0`, `SWARMLLM_COUNT_KERNELS=1`,
  `SWARMLLM_KV_WRITE_PAIR=apart`, `SWARMLLM_KV_HEADS_FIRST=apart`.
- Residuals: the prior lives in the worker's memory (every restart starts cold; keeping it needs its own decision); a
  range served for the swarm banks only where the contribution level's RAM keeps every expert.

#### #367 — Card pool fragmentation ends a native card's worker with out-of-memory (the long prompt's snapshot-copy cost is mostly fixed)
`P1` · perf-local · **NARROWED** — 2026-10-31, raised to P1 2026-11-04 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #367; evidence: `docs/invariants/inference.md` § "One prefix-cache snapshot is sized by bytes", `docs/invariants/memory.md` § "A buffer that outlives its forward has a pool of its own", § "A forward's buffer refused twice borrows the long-lived pool's idle space"

**Now:** Snapshot copy fixed: room made before the copy (100-258 ms vs 457-1,682), and a save copies only the
positions past the entry it replaces (`Segmenting`, steps 1-5, 11-29: 7-31 ms vs 37-108). Pinned memory buys nothing
(probe 11-29). (d) the field's out-of-memory: shipped (3a) ask again after trimming, (3b) rerun after the card's saved
prompts go, (3c) batched-step rerun/halves; a long-lived buffer pool + idle/between-turn packing ON by default 12-05
(stuck memory on the 7B 59/109/198/189 -> 91/45/38/93 MB); a refused forward's buffer borrows the long-lived pool's
idle space (v0.3.348); load-time join read as one weight (12-17, 8B 79 vs 111 MB stuck). Field: .331 14B on AU 16 of
16 turns answered; before that the 27B part died with 69 MB free and 1,310 MB idle in the pool.

**Next:** Field-read the 27B conversation on the tester's RTX 3060 (native Linux, saves on the card) on a release
carrying all of the above, reading the clause's pool figures. Then: the never-freed decode-graph boundary pairs and
cached layouts (112 MB stuck on a nearly full card), and the ~60-124 MB a load still sits over after idle (read
per-allocation on a CUDA build).

**Keep:**
- Dropped, measured no better: second `CUmemoryPool` as built 11-04 (hand-backs unchanged; patch
  `pool367_unshipped.patch`), forward-room margin 11-06 (`room367_unshipped.patch`), growing caches in place, chunk
  sized with a fragment quarter, `MIMALLOC_PURGE_DELAY`.
- Residual: a half-step still refused fails the whole tick, no request shed (SGLang `retract_decode` sheds one); a
  load slower than the 5 min settle (`vram::CHARGES_SETTLE_FOR`) advertises the card too wide for up to 6 h.
- A/B switches: `SWARMLLM_SNAPSHOT_ROOM=after-copy`, `SWARMLLM_PREFIX_SEGMENTS=whole`, `SWARMLLM_CUDA_CACHE_POOL=0`,
  `SWARMLLM_CUDA_CACHE_COMPACT=0|always`, `SWARMLLM_CUDA_ASK_AGAIN=0`, `SWARMLLM_FORWARD_RERUN=0`,
  `SWARMLLM_CUDA_BORROW_IDLE=0`, `SWARMLLM_JOIN_AT_READ=0`, `SWARMLLM_FAULT_CARD_OOM`.
- WSL2 lends host memory instead of failing, so the failure reproduces only on native Linux
  (`SWARMLLM_PREFIX_CACHE_HOME=card` on the test bed).

#### #411 — Where the flow's line ends under 110 ms
`P3` · perf-split · **OPEN** (narrowed 2026-11-06 and 2026-11-15; (b) closed) · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #411; evidence: `docs/invariants/scheduling.md` § "A tree that flows"; #388 (closed 2026-11-06)

**Now:** The flow's line (`dsd_tree::FLOW_LEAST_ROUND_TRIP_MS`) is 110 ms where the far end draws and 420 ms where
this node draws (`dsd_tree::FlowDraws`; since #634). On the real link at 119-133 ms the flow leads the chain stream
(14B split here + Australia: code 1.28-1.31x, prose 1.27x). Open: (a) under 110 ms nothing real is measured (the
one-card rig has the stream ahead, flow/stream 0.72-0.77 at 60-100 ms); (c) a tree drawn here lost at 127-133 and
296-307 ms, 307-420 ms unmeasured. A slowest-stage price for a flowing plan was measured on 11-16 with no gain and not
built.

**Next:** Measure a card-each-end link at 60-110 ms; revisit the balance term only on a link short enough that a
stage's forward, not the round trip, sets the pace. For the README's 14B rows, measure on a Windows boot under ~24 h,
the uptime beside each run.

**Keep:**
- The 11-20/21 prose loss (8.4-14.5 tok/s) was this laptop's graphics-driver stall that grows with Windows uptime
  (#146); on a boot 0.1 h old prose was 20.2 / 18.1 and code 43.3 / 44.5, so the README's figures at 46-48 h
  understate.
- Prior art: Ygg pre-drafts the next tree during verification (this flow's shape); EAGLE-2 (arXiv 2406.16858) grows
  the tree by the drafter's confidence, a per-reply or per-step signal; no system found picks chain vs tree by round
  trip.

#### #412 — A busy far card is busy with our own forwards: run its backlog as one
`P2` · perf-split · **OPEN** (conceptual, tests first) — 2026-11-06 · evidence: `docs/plans/faster_than_local.md` § 13; history: #388

On the real link (#388's run, the far's own time read apart) the far card's own time ran 120-255 ms
over its least of 23-54 ms, while the link's queue stayed within 17 ms; the far's trials (halve the
live budget, kept only if its queue falls) were kept 2-9 times a reply and undone 0-2 — the queue is
the flow's own forwards, served one at a time (up to 12 in flight). A card prices rows nearly
nothing (~21 ms a forward of ~23 rows, ~26 at 56), so a far that finds the same request's next
forwards waiting could run them as one forward and answer each on its own — no wire change. The
pair, for a processor far: drop rows its own walk has already killed (`large_model_splits.md`
§ "What is new here" item 2). Checked from the run's debug logs (`examples/far_queue_from_log.py`): an
answer's delay is flat to ~5 forwards out, then +~30 ms a forward ahead (385 ms at 9) — a serial
queue of our own. **Replayed in the schedule model** (2026-11-06, `examples/tree_schedule_sim.py`
`flow(merge=, out_most=)`, each shape held to its best number of forwards out, 20 replies): the gain
is set by the far's fixed cost a forward against the near's pace (~26 ms a forward of ~24 rows,
measured). Where the two are level — the 14B pair as measured, far 26.5 ms — 1.00x at 130 and
425 ms: the guard's right hold (6 out at 130 ms) already reaches the ceiling, and the merge only
forgives a hold set too loose (12 out: 13.9 against 20.6 tok/s). A far at 40 ms a forward: 1.25x at
130 ms, 1.07x at 425; at 60 ms: 1.37x and 1.13x. So it is for a far that holds the bigger share of a
LARGE model's layers (#318's 70B), not the 14B pair. **Next**, before code: the far's price a
forward on such a split (its served time in a 70B chain's debug log), and the 14B pair's own rows
at 20/40/60 on this card (`prefill_bench`). **Prior art** (searched 2026-11-06, full texts
unless noted): none found merges one request's queued forwards at a stage — FlowSpec (2507.02620
§ III) serves its segments serially and prunes each stage's rows after a verify; PipeInfer
(2407.11798 § IV-A/D) keeps a FIFO of runs and CANCELS invalid ones, a node mid-run polling a flag
— the pair's shape; SpecPipe (2504.04104 § 3) drops in-flight work on a miss, a mask snapshot
travelling with each level; SpecInfer and Orca batch DIFFERENT requests. No measured gain for the
merge, card or processor. What transfers: each merged forward keeps its OWN cache base and
positions (PipeInfer's sequence ids, SpecPipe's mask snapshot); one shared "current length" across
them is the desync "Batch Speculative Decoding Done Right" (2510.22876 § 3.1) names as the central
bug — so the merge keeps arrival order for the cache writes and stops at any prefix change. Not
read: Orca's full text, PipeSpec's KV handling, Ygg's full text, llama.cpp/vLLM same-request batching.
Re-searched 2026-11-07, still none: Petals' server runs one step at a time (`handler.py`
`_iterate_inference_steps`, `block_functions.py` `iterate_rpc_inference` advancing `prefix_length` per
step; its `can_merge_pools` merges BLOCKS into one pool call, not steps); vLLM's pipeline-parallel RFC
(#11945) keeps a prefill's microbatches separate and holds a decode request to ONE in-flight
microbatch "before we figure out how to deal with speculative decoding". Still unread: llama.cpp RPC
and exo source, DeepSpeed/Megatron micro-batching.

#### #357 — A card's first graph of a new shape, late in a worker's life, can stall one forward 10-59 s
`P3` · perf-local · **PARTIAL** (a whole model on a card records its check widths while idle, 2026-11-08; a split's first segment and every tree row count too, 2026-11-15; a reply makes no graph before that recording, 2026-11-18, (d)) — 2026-10-26 · evidence: `faster_than_local.md` § 8.6; gotcha #883; `docs/invariants/inference.md` § "A card records its check widths while the worker is idle"

Four of 16 split replies on 2026-10-26 (this PC, Windows up 84 h) each lost 10-59 s to ONE
forward on the card: the worker's first CUDA graph of a 2-row chunk (`decode graph … instantiated`
+1, the launch's recording 3 → 113 ms), with a 12-14 s gap ending at a card memory reading. The
stream no longer sends that shape (every chunk full width, § 8.6), but any path can still meet a
shape for the first time hours into a worker's life — a tree's row count, a check's width. Under
WSL2 fresh card memory slows with host uptime (#883: pool growth 0.3-5.7 s, 11.2 s), and CUDA maps
a graph's memory nodes at launch ("mapping operations can be relatively expensive"). Not
reproduced under `SWARMLLM_PROFILE=1` (the 2-row tail ran uncaptured, 2 graphs), nor in the
8-reply A/B after it.
**Narrowed 2026-10-27 (Windows up 93.8-94.6 h, live node stopped; `~/swarmllm-rig/graph357/`)
— the time is NOT in any of these:**
- graph memory nodes mapped at a graph's first launch (`first_launch_probe.cu`, 192 graphs:
  worst 3.98 ms, pool 33.6 MB);
- a kernel's first launch under lazy loading, in or out of a capture (`first_kernel_probe.cu`:
  worst 5.5 ms);
- a module's compile (`lazy_load_probe.py`: 39 ms from the driver's cache, and no cache writes
  after 10-25 04:52 local, so nothing was compiled on 10-26);
- the shape sequence itself, in a model of its own: `prefill_bench`'s
  `SWARM_BENCH_LATE_SHAPE=4x520,3,2,2,1` (this 7B's layers 0-14) captures its first 2-row graph
  after 519 4-row ones in 9.6 / 74 ms (graphs on; `run3.out`), and in 101 / 27 ms with a
  second process keeping the card 95% busy (`run4b.out`, two rounds).
What the bench lacks is the worker around the model: the 10-26 stalls each ended at a card
memory reading (`kv_budget::device_free_and_total_bytes` synchronizes first) in a daemon-spawned
worker beside the rig's other half and a drafter, both allocating. Next: the 10-26 rig itself
(`flowsweep_hold`) with `SWARMLLM_KV_DEVICE_SYNC=0` against the default, the stalled forward's
memory readings timed. Then the candidates the research named: allocate a graph's buffers
outside the capture (llama.cpp and PyTorch's way), build a new shape's graph off the forward's
path and run that forward uncaptured, or capture only a shape seen N times.
**Built for a whole model on a card, 2026-11-08** (#428 card runs 8-11, Qwen3.5-4B on the RTX 3070, Windows up ~67 h):
every forward of 300 ms or more in eight arms was a width's FIRST graph made (0.33-8.2 s; a story whose head first asked
for a width of 2 stalled 5.5-6.9 s), with the block drafter or without — so the idle worker now records every check
width ahead (`model_worker::warm_check_widths`, the second candidate above). With it no forward of a later reply took
300 ms on any arm; `SWARMLLM_CUDA_GRAPH_WARM=0` in the same binary brought the 3.7-4.0 s ones back. A question asked
again after 75 s idle (past the card's 60 s hand-back of graph memory) stalled nowhere. **Left**: (a) a worker's FIRST
reply when the model loads ON the request — idle comes only after it (the dashboard's load at the first keystroke, #424,
gives the time); (b) a LATER segment of a split records nothing (its rows come from another computer) — a split's
first segment and every tree row count are recorded since 2026-11-15 (on the 14B Thailand↔Australia split each first
graph of a tree level or chunk took 289-958 ms inside a reply on a card 2.8 GB fuller, v0.3.286); (c) gaps of 1.6-8.5 s
OUTSIDE any forward, in both arms of those runs alike — the 10-26 ones' other half (ending at a card memory reading).
**(d) A worker asked back to back is never idle, so its replies made every graph — on main 2026-11-18**: about a third of
the 7B's card replies in the .298/.299 release checks decoded 3-8x slow (8 of 24 in `v0.3.299-alpha-ab-card-1515`, 3 of 8
in step 7). The v0.3.299 binary against itself with `SWARMLLM_CUDA_GRAPH=0` (`v0.3.299-alpha-ab-card-1620`, `-v`, 6 reps
an arm, each next question sent as the reply ends, Windows up 53 h): graphs ON 23.5, 67.6, 66.7, 69.6, **9.9**, 66.6 and
65.5, 67.2, **10.0, 20.5**, 70.4 tok/s (decode); OFF 59.5-64.0 and 54.6-65.4, none slow. Every slow reply, and none of the
fast ones, made a chain width's graph mid-reply (widths 7, 6 / 6, 7, 3: 4.9-9.8 s each); the warm-ups made widths 1, 8, 4,
2, 3, 5 (0.1-1.3 s each, decode 24.7 / 42.1). The idle recording ran only after the last rep (2.7-4.6 s, its first tree
graph 4.1 s). **Now** a reply makes no graph before that recording (`cuda_graph::DecodeGraph::may_make_graph`, asked at
the one capture site; only `record_check_widths`'s forwards make one, `SplitModel::set_recording_widths`): where the
recording will come, a shape with no graph runs the ordinary way — about the OFF arm's 60-64 against the ON arm's 67-70
— and every reply after the first idle moment replays its graphs. Prior art: vLLM captures every size before serving and
pads a batch to a captured size rather than capture mid-serving; SGLang records at start-up; llama.cpp captures after
two matching calls, inside the request. A/B `SWARMLLM_CUDA_GRAPH_MADE=in-replies`; test
`a_reply_before_the_idle_recording_makes_no_graph` (red under the A/B). **Measured** (a CUDA build of main against
itself with the A/B, `v0.3.299-alpha-ab-card-1649`, back to back): new 51.7-64.9 tok/s over 14 replies, its first reply
after the load 61-63 (old 35-37); old 10.9, 15.4, 17.6, 21.1 among 65-69. Mechanism: the new arms' replies made no
graph (one "left to the recording" line per chain width); all 16 were made by the recording after the burst. **Left**:
(e) that recording's FIRST capture after the burst took 18-20 s in both arms (width 8; the 15 others then took 1.4 s;
`nvidia-smi` did not answer meanwhile), so a question arriving then waits for it — the stall now falls where nobody
is waiting, mostly, not gone. The lever named above: a graph's buffers from a pool kept OUTSIDE the capture (PyTorch's
private graph pool, llama.cpp's own buffers), so instantiation maps nothing new. What the code does now (read
2026-11-18, not measured): every candle allocation reaches cudarc's `CudaStream::alloc` → `cuMemAllocAsync` on the
device's default pool (`vendor/candle/candle-core/src/cuda_backend/device.rs` `alloc`/`alloc_zeros`), so inside a
capture each becomes a graph memory node (`cuda_graph.rs`'s own header says so), instantiated with flags 0
(`cuGraphInstantiateWithFlags(.., 0)`) and kept mapped until `trim_idle_graph_memory`'s `cuDeviceGraphMemTrim`. A
graph's memory is mapped at its first launch, from a pool separate from the one `cuda_pool::keep_freed_memory` keeps
warm — the hypothesis to test first (on the card, a CUDA build): time instantiate and first launch apart in the slow
capture, and see whether the width-8 graph's first launch is the 18-20 s. If so, the arena goes at the one choke
point, `CudaDevice::alloc`/`alloc_zeros` while the stream is capturing (where `ask_again_after_a_refusal` already
asks), bump-allocating from a buffer made before the capture whose frees are no-ops; the bypasses to cover or refuse
are cuDNN's workspace (`cudnn.rs`, direct `alloc_zeros`), the MoE kernels' own `cudaMallocAsync`
(`moe_wmma_gguf.cu`, `moe_gguf.cu`) and the ggml MMQ copy's `cudaMalloc`/pool (`ggml_mmq/.../common.cuh`); (f) a
worker NEVER idle (a client
asking back to back for hours) runs every reply uncaptured — ~8% slower than graphs, never 3-8x.

#### #147 — Prompt reading on the card: the smaller items left after f16 accumulation
`P4` · perf-local · **PARTIAL — at parity with llama.cpp's flash prompt pass on a local build; the release build read ~15% slower (MMQ at sm_80 spilled), fixed in the build 2026-11-29** — 2026-10-09 · P3 → P4 2026-12-21 (re-ranked) · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #147 and § "Prompt reading on the card (#147, 2026-09-29)"

**Now:** Shipped: >= 64 rows go through f16 dequant + cuBLAS (v0.3.213, Llama-3.1-8B ~740 -> ~1,150 tok/s), f16
accumulation on main since 10-09, MMQ also built for sm_86 (`build.rs` `MMQ_ALSO_FOR_CONSUMER_AMPERE`), the two
cancelling `ucopy_f32` gone, `silu_mul` indexed by its grid, Q's transpose + f16 cast one pass
(`fast_math::bshd_half`), `heads_first_f32` a block a row. Compute at parity: Qwen2.5-Coder-7B 1,812-token prompt
~2,380 tok/s through the API vs `llama-bench` 2,220-2,443; through one client ours answers first (0.79-0.80 s vs
0.85-0.86). The MMQ time difference is the card's clock (#522), not the kernel or tile (headers byte-identical to
llama.cpp 4b1a27f).

**Next:** The README's card-reading row is re-measured on the first release that carries the MMQ build fix. Remaining
code items are small (below); take one only with an `nsys` before/after.

**Keep:**
- Left: write Q as f16 BSHD from heads-first (~7.6 ms over the traced run) and read flash's output as f32 in place of
  the cast back; skip the output head on all but the last chunk; one untraced single-row `mul_mat_vec_q4_K` per layer;
  int8 tensor-core MMQ port (large).
- DEAD on this card: "share the f16 activation cast across q/k/v" (MMQ is used, one quantize already shared).
- Not checked at long context: Qwen 3.5 and a MoE model whole on the card. GLM-4-9B's factorial reply scores 87-88 of 95 first
  choices, the misses near-ties. Its ONE token 17.8 behind is no fault (found 2026-12-27): it is the first. GLM-4's prompt ends at
  `<|assistant|>`, the model writes the newline first and the node trims it (it counts 96 tokens, the text has 95), so the scorer judged
  "Certainly" where the model had chosen the newline. `score_against_reference.py` now scores that newline too.
- A/B: `SWARMLLM_QMATMUL_CUBLAS_ACC=32`, `SWARMLLM_SILU_ROWS=divided`, `SWARMLLM_BSHD_HALF=compose`,
  `SWARMLLM_HEADS_FIRST=divided`, `SWARMLLM_FLASH_OUT=copied`.

#### #258 — One long prompt in about ten pauses ~0.7 s in a single middle chunk on the card
`P3` · perf-local · **OPEN** — 2026-10-13 · history: none (seen while measuring #257)

Measured 2026-10-13 on the RTX 3070 Laptop, Windows up 1.4-1.8 h (`~/swarmllm-257/run{1,2}/`,
Qwen2.5-Coder-7B whole on the card, isolated node at `-v`, three unique ~4,800-token prompts
a round, `max_tokens` 1). Of 30 long prompts in ten rounds, three read at 1,200-1,264 tok/s
instead of ~1,450-1,580. In each, ONE 512-token chunk took 0.96-1.04 s against ~0.32 s for its
neighbours (positions 2,560 and 3,584; `DIAG: BatchGenerate prefill chunk ran` timestamps). The
card memory pool did not grow at that chunk, and there was one in each kind of round: snapshots
on the card, in host RAM, and the prefix cache OFF. So it is not #257's pool growth. It did not
line up with the safety kit's 10 s `nvidia-smi` readings. Next: catch one under nsys and see what the stream waits on (a
Windows-side poller, a clock change, a WDDM residency move).

#### #137 — Our processor decode trails llama.cpp by 3% at 4 threads and 5-8% at 8, both at the box's memory bandwidth
`P4` · perf-local · **PARTIAL** — the 8-thread loss fixed 2026-10-14 (idle rayon workers spin); thread scaling level with llama.cpp's 2026-10-15 — 2026-09-27 · P3 → P4 2026-12-21 (re-ranked) · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #137; archive row #137; plan: `docs/plans/faster_than_local.md` § 3.3

**Now:** The vendored `rayon-core` spins an idle worker 200 us before sleeping (v0.3.239): 4 threads 126 to 121 ms, 8
threads 172 to 123-127 ms a token (A/B `SWARMLLM_RAYON_SPIN_US=0`). One session, 2026-10-15 (Qwen2.5-Coder-7B Q4_K_M,
processor only, 256 tokens, interleaved): ours 118.4 / 117.6 ms at 4 threads and 116.2 / 115.7 at 8; llama.cpp 114.3 /
114.5 at 4 and 110.7 / 106.3 at 8. Both read weights at 38-41 GB/s at either width, which is this laptop's
dual-channel DDR4 limit.

**Next:** Only if a processor-only user's speed rises in rank: a one-region decode per layer (the gap is ~10 rayon
fork/joins a layer, 280 a token, against llama.cpp's single region synced by `ggml_barrier`, plus ~3 ms of small ops).

**Keep:**
- Refuted, do not chase: llama.cpp's Q4_K repack (its own figures were never repacked, #843; repacked it ran no
  better), huge pages (#844), the one-row split (`SWARMLLM_MATVEC` arms level, not kept), the safety kit's CPU cap,
  SMT pinning.
- A decode pool is never wider than the global pool (`cpu_pools`): `RAYON_NUM_THREADS=4 SWARMLLM_DECODE_THREADS=8`
  decodes at 4. Read `decode_threads=` in the log. Compare only within one session (the box has two regimes, gotcha
  #845).
- Evidence: `docs/invariants/inference.md` § "Idle rayon workers spin 200 µs before they sleep".

#### #295 — Gemma 4's E2B/E4B split between card and processor copies a shared layer's history every step
`P3` · perf-local · **PARTIAL** — 2026-10-17 · history: #115 (3c); (a) captured, (b) launches fixed, 2026-10-19

(a) ~~not captured as a CUDA graph~~ and (b) ~~each group launch waiting on graph memory~~ — **both
closed 2026-10-19** (§ Closed): whole on the card the E2B decodes 44.6-49.1 → 92.9-93.3 tokens a
second (llama.cpp 114.6, 0.81 — the same per-step gap as the other small models, #309) and the
E4B 33.9-39.9 → 59.8-60.4. What is left: a card/processor split of one (a card under ~3 GB since
#296) copies each shared layer's source history to the processor every step where the cut parts
them (`layers::history_beside_queries`; unmeasured, ~50 MB a step at 4K positions by the shapes):
cutting at the first source (the E2B's 13) would trade it for up to 21 more processor layers, so
measure both before choosing.

#### #308 — An unquantized model is held on a card at twice its size, and decodes at half llama.cpp's rate
`P3` · perf-local · **OPEN** — 2026-10-19 · history: gotcha #288

`candle_core::quantized::QMatMul::from_arc` turns every F16, BF16 and F32 weight into a dense f32
tensor at load, on a card as on the processor, so an unquantized upload holds twice its file on the
card (the estimator knows: `vram::unquantized_bytes_per_element`) and every decode step reads twice
its bytes. Qwen2.5-0.5B-Instruct fp16 whole on the RTX 3070 Laptop (2026-10-19 sweep, `test-split`
after the first 8 steps): 107-116 tokens a second against llama.cpp's 227.6 (median sample), 0.49 —
the worst of 16 families; its tied 151,936-row output head alone is 545 MB at f32. llama.cpp keeps
the weights at f16 and multiplies one to eight rows in `mul_mat_vec_f` (`ggml-cuda/mmvf.cu`, master
4b1a27f: f16 pairs widened to f32 and summed in f32 — or in `half2` on a card with fast f16 at the
default precision), more rows through cuBLAS at f16. Not measured: how much of the gap is the bytes
and how much cuBLAS's one-row sgemm. Next: keep an F16/BF16 weight quantized-shaped on a card (the
vendored `QCudaStorage`, like a Q-type), a one-to-eight-row kernel summing in f32 for decode and the
existing `mul_mat_via_f16_cublas` (no dequantize step) above that; the estimator's per-device bytes;
`forward_shared`, `FusedSlice`, LoRA and the prompt-card copy each checked against an f16 weight; a
replies-against-llama.cpp check (`score_against_reference.py`), since a prompt pass would then round
activations to f16 as llama.cpp's does. Who it helps: anyone who downloads a repo's "F16" file of a
small model — the drafter choice already prefers a quantized copy (gotcha #849). Beside a split the
cost is card room too: the 0.5B fp16 drafter is charged 2,991 MB, so on a 4,000 MB card the room it
left was 4 of the 7B's layers, short of the 6 this node had to hold, and no plan took the cut
(2026-10-22, `cardfill275.sh`; the Q8_0 copy, 966 MB, left 16). As a split's guesser on the card
(2026-10-23, the flow on the real link) the fp16 copy's call took 28.0-28.6 ms against the Q8_0's
14.5-15.2 for the same guesses (`docs/invariants/scheduling.md` § "A tree that flows", On the REAL
link). The drafter choice already avoids it where a quantized copy is held.

#### #309 — Small dense models decoded at 0.80-0.83 of llama.cpp on a card; 0.94-1.00 since the attention chunk follows the cache, Gemma 4 E2B 0.87
`P3` · perf-local · **PARTIAL** — 2026-10-19, the tensor-core body 2026-11-25 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #309; #307's sweep

**Now:** The attention chunk follows the cache length since 10-19 (`decode_attn::chunk_for`). Since 11-25 decode
attention runs on the tensor cores at 64, 128 and 256 dims, the 256-wide step staged through shared memory, and the
merge staged: the 7B's attention 41.7 -> 12.5 us a call (llama.cpp 13.7); decode from a 4,096-token prompt 48.5-49.2
-> 56.7-57.9 tok/s (llama-bench 60.5); Gemma 2 2B 110.1-111.4 against llama.cpp's 105.7-108.5. Gemma 4 E2B was 0.87 on
10-19 (108-109 vs 124.8).

**Next:** An nsys kernel sum of an E2B step against llama.cpp's (`docs/DIAGNOSTICS.md` step 3e) to name where its
remaining 1.2 ms a step goes; re-measure E2B after the mma bodies. Then residuals: fold the merge (8.4-9.1 us a layer
on the 7B vs llama.cpp's 3.0 fixup) into the attention kernel's last run; Gemma 4's 512-dim global layers stay on
per-position kernels.

**Keep:**
- Dropped: more loads in flight inside one block, tried twice (10-19 and 11-25, local branch `decode-attn-pipelined`);
  bit-identical, slower at short caches, level at long ones. The transposed tile is no longer needed for the 256-dim
  call.
- A/B: `SWARMLLM_DECODE_ATTN_MMA=0`, `SWARMLLM_DECODE_ATTN_MERGE=serial`, `SWARMLLM_DECODE_ATTN_STAGE=0`.
- Bench figures before 2026-11-25 were UNCAPTURED steps (`docs/DIAGNOSTICS.md` § "Asked back to back, a card times
  UNCAPTURED steps"). Prior art: llama.cpp `fattn-mma-f16.cuh` (D = 256 / 512 configs, `Q_in_reg`, stream-K fixup).

#### #293 — A split's first prompt chunk after load spends 1-6 s in its first attention, once its experts go to the card
`P3` · speed · **OPEN** — 2026-10-16 · history: found measuring #292

Gemma 4 26B-A4B Q2_K, 30 layers on the card, a 1,527-token prompt in 512-token chunks (Windows up
87 h, `~/swarmllm-g4/s292b/p_*.log`, `SWARMLLM_PROFILE=1`): the first chunk's "attention scores +
softmax + AV" took 1.2-6.0 s in 11 of 12 runs whose RAM-held experts were read on the card (once
38 ms), 41-196 ms in all 4 runs whose processor read them, and ~3 ms in every later chunk. A nsys
trace of one card run showed `cudaLaunchKernel` taking 2,972 ms over its first launches. Not
established: the cause. The guess is a first-use allocation outside the pool (cuBLAS workspace,
a lazily loaded module — `CUDA_MODULE_LOADING=LAZY` is the default) meeting #292's WSL2 stall after
pageable copies, which would make it a once-a-worker cost on any card model under WSL2. Next:
nsys a card run and name the call; try `CUDA_MODULE_LOADING=EAGER` (and its memory) or one warm
prompt-shaped forward at load; check a dense model on the card.

#### #138 — A model that does not fit the card: MoE decode level with llama.cpp since 2026-10-11, a split's prompt read on the card since 2026-10-13, a 512-token forward 1.1-1.3x llama.cpp's
`P2` · perf-local · **PARTIAL** — 2026-09-27 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #138; archive row #138; plan: `docs/plans/faster_than_local.md` § 3.2

**Now:** Shipped (Qwen3-30B-A3B Q2_K, 8 GB card + Ryzen 7 5800H): processor experts in one parallel region (-29%),
card experts stacked (one launch per projection; decode ~23 tok/s level with llama.cpp's 21.5-25.4 at 26 layers), a
split's processor-held experts, projections and whole layers read a prompt on the card (14B 888-token prompt 35 to ~3
s), prompt chunks sized by card room, experts kept in RAM before splitting by layer (stage B, 18.7-22.4 tok/s against
17.2-18.8), MoE layers captured where stacked, and on 2026-12-18 the prompt's experts through llama.cpp's MMQ (warm
forward 6,681 to 1,729 ms; prompt read 264 to ~950-1,000 tok/s) with their copy beside the card's work (976 to 1,056
tok/s median). 2026-12-19: a reserved prompt's first chunk is sized beside the cache it allocates.

**Next:** The remaining gap is decode with experts in RAM: ~72% of llama.cpp at the same placement (40 vs 29 ms;
gpt-oss-20b 22.0 vs 29.8 tok/s, 0.74x). What would close it is a decode step replayed without re-recording
(fixed-address buffers), a change to how a step allocates.

**Keep:**
- Dropped: capture in groups cut at each processor section (no faster, every step is re-recorded and the card idles at
  each pause); KTransformers' host-node-in-graph (0.29-0.85 ms a host node under WSL2, 7-21 ms a token for 25 RAM
  layers, against ~15 ms saved).
- Left: (1f) the warm forward's copies (this card has ONE async copy engine; the link tops out at 6.7 GB/s, pinned
  staging is slower); (1j) layer-by-layer prompt reading parked 2026-12-19 (local branch `layer-major-prompt` never
  fired on the 8 GB card); (1g) one layer's copies and the 256 MB ring are a transient admission does not charge.
- A/B switches: `SWARMLLM_MOE_CARD=per-expert`, `SWARMLLM_MOE_CARD_PROMPT=wmma|rows`, `SWARMLLM_MOE_PROMPT_CARD=0`,
  `SWARMLLM_PROMPT_CARD_PROJECTIONS=0`, `SWARMLLM_PROMPT_CARD_LAYERS=0`, `SWARMLLM_EXPERTS_IN_RAM=0`,
  `SWARMLLM_EXPERT_COPY_BESIDE=0`, `SWARMLLM_PROMPT_CHUNK_CACHE=kept`.
- Evidence sections in `docs/invariants/inference.md` ("A prompt's experts go to llama.cpp's MMQ", "The pool keeps
  experts in RAM before it splits by layer", and the prompt-on-the-card sections).

#### #425 — Qwen 3.5, 3.6 and 3.8 guess with the head their files carry
`P2` · perf-local · **PARTIAL — built 2026-11-07; residuals open** — 2026-11-07 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #425; plan: `docs/invariants/inference.md` § "A file's own guess head"

**Now:** `split::mtp` loads the file's next-token-prediction block beside a whole model (`model_worker::MtpGuesses`);
on a processor a guess reads the first 32,768 head rows plus the conversation's own words (`DraftWords`). Qwen3.5-4B,
96 tokens: processor code 16.7-16.8 -> 20.5 tok/s (one token at a time 9.6-10.5), card code 90-110 against 71-73. A
split that starts and finishes on the asking computer guesses with it too (built 11-09): Qwen3.6-35B-A3B here <->
Australia (~137 ms) 1.4-3.0x (palindrome 5.0 -> 13.5-15.2 tok/s), with the guess-ahead chain (`HeadChain`, 11-09)
adding ~10%.

**Next:** Price what the block costs while merely PRESENT beside the head (its 8 layers' rows asked back every
forward, ~20 ms more an answer), or judge the pair by the reply's own rate against the head alone's; a story still
sets the block aside late and runs 7.4-7.9 against the head alone's 8.5-9.0. Measure the unmeasured: the 27Bs, the
35B-A3B with experts in RAM beside a card, Qwen 3.8 27B's Q4_0 `eh_proj` (an int4 head collapsed to 0-4% in colibri,
#145).

**Keep:**
- Residuals: a tied output head (Qwen3.5-4B/2B) loads none; no planner or admission charges the block (122-856 MB) or
  the hot rows (55-140 MB); the head's cache stops at 16,384 positions; the coordinator cannot see whether the segment
  holds the head's parts (the first ask's refusal holds it off for 10 min).
- Dropped: hot rows on the card (guess 17 -> 6 ms, no reply faster; story lost on a card, 51-75 vs 75-79 tok/s); a
  block weighed by its OWN last rounds (`block_own_rounds_weighed_1109.patch`); 7 guesses a round instead of 4.
- A/B: `SWARMLLM_MTP=0`, `SWARMLLM_MTP_VOCAB`, `SWARMLLM_SPLIT_GUESS_HEAD=0`, `SWARMLLM_SPLIT_HEAD_AHEAD=0`.

#### #426 — A processor check of 9-11 rows or more is not bit for bit a step on Qwen 3.5 4B
`P3` · perf-local · **OPEN** — 2026-11-07 · history: found while checking #425

The n-gram's guessed reply of Qwen3.5-4B Q4_K_M on the processor parts from the reply written one
token at a time — the lighthouse story (`GUESS_TEST_STORY`), reply position 51, a near tie (5817
at 16.347 against 16002 at 16.258 read one token at a time). The docs promised ids EXACT on the
processor. Found 2026-11-07, root-cause agent, debug test build, guess head off (`SWARMLLM_MTP=0`):
a script replaying only round 2's check (10 guesses, all rejected) parts it; plain steps through
`LocalSpec` do not; three rejected 2-row checks do not; the same check at 3, 4 and 8 rows
(`SWARMLLM_GUESS_TEST_MOST`) does not, at 11 rows it does — the cause is row 0 of a forward 9-11
rows wide or wider (its attention K/V or its kept `SsmRows`), NOT the rewind (same 1-row replay
after every width). `SWARMLLM_QMATMUL_ROWS=per-row` and `SWARMLLM_PREFILL_SPLIT_KEYS=0` leave it
as it is (the first not confirmed to have fired). The card's switch at 8 rows
(`layers/mod.rs` `mmq_wanted`) is the card's, not this. Prior art: verify passes that are not
batch-invariant part greedy replies (LLM-42, arxiv 2601.17768). The guess head (#425) checks at
most 5 rows, so it never meets this. Next: add widths 9, 10, 11 to `a_checks_row_reads_nothing_after_it`'s
tails compared against width 1 (`SWARMLLM_ROW_TEST_AT=2`), then keep row 0's hidden state per
layer at width 1 and 11 (`forward_keeping`) to find the first layer that differs.

#### #173 — A request that joins a busy worker never speculates
`P3` · perf-local · **OPEN** — 2026-08-23 · history: archive § "Speculation inside the batched decode scheduler"

`slot_admission_eligible` sends speculating requests down the sequential path; a batched slot
is never speculated (`SlotTable` advances one token per tick). Needs a per-sequence draft and
accepted count in `step_decode_pool`, one batched `forward_verify_all_positions` per tick, a
`SlotTable` able to advance a variable number of tokens, and `truncate_request_to` on reject.
Only worth it if concurrent local serving becomes common.

#### #431 — The swarm's Qwen3.5-9B is an upload without the guess head its family carries
`P2` · perf-local · **OPEN** — 2026-11-08 · history: #425 (the head), #151 (one upload per model id), field report 2026-11-08

A tester's Qwen3.5-9B ran a flat 51 tok/s on prose and code alike, and nothing in the log said whether #425's head
was used. It was not: the swarm's `qwen3.5-9b-q4-k-m` is unsloth's `Qwen3.5-9B-Q4_K_M.gguf`, whose header has no
`nextn_predict_layers` and no `blk.32` — unsloth left the block out. bartowski's `Qwen_Qwen3.5-9B-Q4_K_M.gguf`
(6,169,341,984 bytes, id `qwen-qwen3.5-9b-q4-k-m`) keeps it; lmstudio-community's leaves it out too. #151's canonical
rule cannot move the swarm across: a different file name is a different model id. The load now says so at INFO
(`split::mtp::block_to_load`: "this file carries no guess head of its own"). **To do**: where the popular list
(`model::huggingface::popular`, one file per base model) picks the file for a family with a head (`qwen35`,
`qwen35moe`), prefer an upload whose header carries the block — a range read of the header, as #394 reads one to
refuse a file — and measure the 9B both ways on this card before changing which upload new nodes fetch.

### Speed across computers (splits)

Designs: `docs/plans/large_model_splits.md` (the target, the bound and the build order, #318),
`docs/plans/small_slices.md` (**the plan since 2026-11-20**: small slices, fast replies — ordered steps, each with
the measurement that can kill it), `docs/plans/split_speculation.md` (guess-and-check across a split),
`docs/plans/wan_parallel.md` (parallelise the reply, not the token), `docs/plans/regional_pipelines.md`
(placement by distance, #192), `docs/plans/faster_than_local.md` (the ranked list),
`docs/plans/standing_ring.md` (#492: one reply faster than local on a short ring of cards — a concept with its
kill ladder).

#### #497 — A flowing chain's middle hops tell the coordinator nothing about their own time
`P3` · network · **OPEN** — 2026-11-23 · seen: reading the 27B all-card chain's plan (here + AU + BE + US) before its next run

A chain hop reports its held time in `SwarmMessage::HopTimings` (#427, `network::manager::hop_timings::HopHeld`)
for ONE-position decode steps only. Its module header says a check of several positions is other work, and the
median it sends prices the hop (`SharedState::note_hop_report`). A tree that flows sends every forward with
several rows (8-16 a forward on the 9B), so through a chain of peers no hop before the tail reports anything. The
coordinator sees two things:

- each answer's whole round trip;
- the tail's own `served_us`, in the per-answer `DIAG: segment result received` line and in the flow line's
  `far_said_ms_median`.

So it cannot tell which hop is slow or queues. A split with ONE far peer is covered: `served_us` and `how_served`
split its time from the link's.

**Fix:** a second median for flowing forwards in `HopHeld`, keyed apart from the decode steps so the decode median
that PRICES a hop never mixes sizes. It travels as a new `#[serde(default)]` field of `HopTimings` beside the decode
median, and the coordinator logs it but never prices it. An older coordinator ignores the field; an older hop sends
none. It is a wire change, so it gets a security review before it lands.

**Prior art:** W3C Server-Timing, where each server names its own part of a response's time. #427 rejected the
in-band network telemetry metadata stack, a list each hop appends to on the forward, because every hop re-seals the
forward and a later hop could rewrite an earlier one's entry.

#### #492 — The standing ring: one reply faster than the same model run whole, on a short ring of cards
`P1` · speed · **OPEN — concept** (its counters released in v0.3.305); kill-ladder steps 1-4 measured, step 5 cannot run on today's computers — 2026-11-21 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #492 · plan: `docs/plans/standing_ring.md`

**Now:** Design (the owner's ask 2026-11-21): the fewest cards that hold a model, close together, a drafter that never
stops guessing on its own card, the asker off the ring; law `time a token = d + m x L` predicts 3-8x a member's own
computer in a region. Measured on the 14B Thailand-Australia split: `L` ~180 ms, a miss every 7.6-8.9 prose tokens,
none in code; a shorter loop pays (one card 21.6 to 33.2 tok/s from 100 to 0 ms) through rows kept, not fewer misses;
the real drafter's prose rank 0.22 passes the 0.25 line and no row policy moves prose on today's pair. The pacer (step
5) was not built (needs a card holding no slice). Asker-off-ring is already the delegated split (#143): 17.96 vs 7.75
tok/s median on a 150 ms netns rig. Led-chain pricing built 2026-11-29 (phase 1: measured only,
`parallax::led_pass_ms`, `SplitRounds::record_led`). A bigger drafter lifts prose past 20 tok/s on the real link (14B,
TH-AU, v0.3.311).

**Next:** (1) a head whose slice fills its card: nothing to build (12-23). A plan already leaves the drafter its room on
the card and prices one that does not as running without it (#275 (4)); in the 12 real-link sessions of 12-22 and 12-23
other than the one that pinned its shapes, no drafter ran off the card. Only a segment loaded before keeps its layers
(#275 (3)). (2) A led arm in `prior_for_request` only if the field shows an asker that never measures one; (3) phase 2
(a capability fact from the head) only if phase 1 shows heads that guess.

**Keep:**
- Real-link drafter A/B (14B, 118-121 ms, ABBA): prose 0.5B 17.3-18.7, 1.5B Q8_0 21.1-21.6 (+17%), 3B 19.4-21.8; code
  38-56. The 1.5B matches or beats the 3B in 7 of 8 pairings; on Qwen 3.5 9B the 2B beat the 0.8B +10% prose, +18%
  code, so `largest_that_can_draft` stays.
- Withdrawn: commit `5c62eac9a`'s `L` ~430 ms reading (the far queue); the measurement replaced it.
- Prior art: none taken as the design (owner's direction); counters take vLLM's drafted/accepted/emitted triple.

#### #490 — Every `nvidia-smi` the node starts under WSL2 leaks ~15 KB of Windows' kernel memory, ~9,500 a day
`P2` · reliability/perf · **BUILT — field check left** (fixed 2026-11-21, released in v0.3.304; open: does it remove #1151's stall) — 2026-11-21 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #490; #146 (4), #411's 11-21 note, gotcha #1151

**Now:** `model::auto_manage::nvml` serves every reading the daemon and its workers took from `nvidia-smi` through one
NVML session (guard `the_card_is_read_through_one_nvml_session`); `src/` starts none (429 an hour before, 0 after;
`strace` shows none). A burst test on v0.3.304 (2 x 2,000 launches) showed a staircase: ~5.8 KB a launch kept, held >=
37 min (the first 5,000-launch reading was ~15 KB a launch; why they differ is unknown). Native Windows reads NVML
from `System32\nvml.dll` (checked). That the pool size slows the card (#1151) is the users' hypothesis, consistent
with #1151 but not shown.

**Next:** Log the pool beside every `real_link` run and see whether high uptime still brings #1151's stall on the
fixed build. Also left: the release-check safety kit (`safety.sh`) still starts `nvidia-smi` every ~10 s while a check
runs (~2 MiB an hour), and a run on native Windows.

**Keep:**
- NVML field choices: `memory.used` via `_v2` (rounded up as `nvidia-smi` does), target temperature = lowest of the
  two within 40-120 C, a field read only on `NVML_SUCCESS`; one thread owns the session, a caller waits <= 10 s, a
  failed open retries after 30 s.
- Kept, noted apart: free = total - used overstates by the driver's reserve (7,315 vs 7,141 MB here).
- Prior art: microsoft/WSL#41701 and NVIDIA forum (CUDA under WSL2 slowing with host uptime, NVRM pool growth);
  Ollama/PyTorch/vLLM init per probe, none keep one session.
- Harness: `~/swarmllm-gate/pool490/burst490.sh`, `pool_hour.py`.

#### #488 — A split's head that runs part of its layers on the processor puts its drafter in system memory, where a guess takes 54 ms
`P3` · perf-split · **PARKED — needs a machine with the system memory** — 2026-11-20 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #488

**Now:** Seen on the 70B here [0,25) (10 layers on the 8 GB card, 15 on the processor) + Australia [25,80), 2.5-3.6
tok/s: the 3B drafter ran from system memory (`draft_ms_each=54`, γ ~2) because `guest_fit_beside` sends a guest to
system memory whenever the plan's layers here exceed the card layers that fit beside it. Inferred, not measured:
leaving the drafter's card charge free (~6 target layers on the card, the 3B on it) would give γ 4-5, ~+20% a reply.
Probed 11-20 (uncommitted patch, `~/swarmllm-gate/probe488`): it does NOT fit this pair, because the head's processor
layers already take ~8.5 GB of system memory, so the 70B had no route (Australia refused); the planner's fallback was
right. No gain measured anywhere.

**Next:** Reopen only with a machine whose system memory takes the displaced card layers, and the planner weighing
that fit itself (its cut already computes `fresh_run_withdrawn`). Kill it if an A/B on a 70B pair reads under +10%.

**Keep:**
- Design: the choice is the plan's, made once and kept by `candidates_leaving_room_for_the_drafter`,
  `guest_fit_beside` (`OnCard`) and the target's spawn and refit (#365, `PlannedHere` #481 (5)).
- Prior art: llama.cpp sizes the draft model's offload apart (`-ngld` / `--gpu-layers-draft`); vLLM loads the drafter
  before sizing caches (`GPUModelRunner.load_model`).

#### #469 — A split's yield is one figure for every kind of reply, so a prose reply can be planned onto a split slower than local
`P2` · perf-split · **PARTIAL** (per-kind split yield built; this node's whole run per kind, mid-reply switching and per-conversation priors open) — 2026-11-17 · evidence: `faster_than_local.md` § 9 ("A second far card") · history: #3 (j), #428

**Built (2026-11-17, transfer (a) below):** `pipeline::reply_kind` scores a request from itself — tools or a reply held
to JSON → Structured; a code fence in the last user turn (or in the last reply, for a follow-up under 40 characters),
or two marks of code in it → Code; any other turn of 12 characters or more → Prose; else Unsure — asked by the router
at plan time (`PromptPlan::with_guessing_ahead`'s REQUIRED `kind`) and by `note_split_rounds` at record time, the same
scoring of the same request. `SplitRounds::record` keeps each split under its tail's every-kind figure (unchanged:
exploration and Unsure read it; `ROUNDS_COUNTED_AS` stays 2) AND its kind's; `tokens_per_round` (kind REQUIRED) reads
the kind's own once four are trusted, before then its splits beside one reply at what the other kinds' say (#702). Each
kind is explored on its own (#696). The trace line prints `reply_kind=` beside
`assumed_tokens_per_round`; a DIAG names a kind priced from few splits. Tests:
`each_kind_of_reply_is_priced_by_its_own_splits`, `one_split_of_a_kind_outweighs_the_blend_it_starts_beside` (both red
with the kind read off), `a_requests_kind_of_reply_is_read_from_what_it_asks`, and the scheduler's
`a_split_whose_rounds_carry_three_tokens_…` (a prose plan reads 1.25 where code reads 6; red with it off). **Residual**:
verify on a live plan (the trace lines of a code and a prose request after code-heavy use); this node's own whole run
is still ONE EMA across kinds (`note_own_whole_run`) — a 20% gap on the US measurement beside the split's 2.3x, so the
decision there no longer turns on it; (b) and (2) below.

**Seen** (2026-11-16, Qwen2.5-14B, this laptop ↔ a US RTX 3080 Ti at a 308 ms least round trip, the flow, released
v0.3.293 both ends): code 26.9-27.2 tok/s against this laptop alone 16.0-17.2; prose 11.7-11.8 against 13.5-13.6.
**Why the planner may take it for prose**: the yield it prices a split with is one ratio of sums over the model's
(and tail's) last 32 splits (`SplitRounds::record` / `tokens_per_round`, `daemon/state/split_rounds.rs`; `RECENT` in
`recent_by_model.rs`), token-weighted and blind to the reply's kind; this node's own whole run is likewise one EMA
across kinds (`note_own_whole_run`, `peer_speed.rs` `ALPHA`). After code-heavy use the split is priced near its code
speed and a prose request is planned onto it (code-reading only, not yet seen on a live plan). **Not the fix**: routing
around the split (the user, 11-08: a slow split is the bug). **The fix order**: (1) prose faster over a long link — the
block drafter at the far end (#428), the drafter's first-choice rate (§ 7-8); (2) price a request by what its OWN
conversation's guesses kept (a later turn knows its earlier turns' acceptance; SmartSpec-style per-request acceptance
priors) rather than the model's blended figure — measure first how far a conversation's first-turn acceptance predicts
its next. **Prior art (looked up 2026-11-16, web):** SmartSpec/TurboSpec (arXiv 2406.14066) picks the
draft length by goodput from ONE global acceptance average per draft/target pair — our design, with our weakness;
BanditSpec (2505.15141) keeps per-request empirical means per configuration, cold-started by one pull of each, and
assumes acceptance stationary; Nightjar (2512.22420) is a bandit over (batch size, length) whose arms include "off",
with a penalty for switching; SpecDec++ / AdaEDL read the DRAFT's own confidence (a trained head; entropy as a bound)
— a per-token signal that costs nothing; vLLM switches speculation off by batch size, never by acceptance; acceptance
differs by task type (2604.14682, one small pair: chat high, math low). **No published system chooses its execution
plan per request from predicted acceptance**, and none measured how well one turn's acceptance predicts the next.
What transfers: (a) priors per KIND of reply (code / prose / structured), not per model — the kind scored from the
prompt, or from the drafter's own confidence over it, a figure the split's drafter computes anyway; (b) once a split
reply runs, its own rounds (BanditSpec's per-request means) can say it is below the line where local wins —
continuing locally costs a prompt read here, the switching cost Nightjar prices; (c) the line itself is known from
the US measurement (prose 0.87x, code 1.6x at 308 ms).

#### #427 — The models between (~14B, ~27-35B) and 70B: what a user gets from each is unmeasured
`P1` · perf-split · **OPEN** (measure first) — 2026-11-08 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #427; user direction 2026-11-08; #318 (the 70B)

**Now:** The usable bar is ~20 tok/s. Latest table, v0.3.357 on 12-22 04Z (every peer on it, one ask at a time, code /
prose): Qwen3-30B-A3B whole on Australia 58 / 79, Qwen3-14B whole 59 / 36; Qwen3.8-27B 11.7-14.1 / 7.7 (here ->
Australia); gpt-oss-20b 2.9 / 2.3 (here -> Italy -> Thailand, on processors past this card); Qwen3.6 35B-A3B 1.12 / 1.13
(six segments); the 70B 0.83 / 0.78 (four segments, first token 19-65 s, 165 s cold); Gemma 4 26B-A4B refused (#668, #669).
v0.3.350 on 12-17: 49.8 / 57.0, 62.7 / 39.1, 10.4 / 4.8, gpt-oss 1.3, 35B 1.13-1.19, 70B 503, Gemma 5.8 / 2.2 — it ran
at 45.1 / 51.1 while Australia held it whole; Australia gave its parts, and gpt-oss's, back for disk (#669). On v0.3.332
(12-06): the 70B 3.9 / 1.9 on three computers (#484). Usable where ONE computer with room holds a model whole.

**Read again 2026-12-28 19:46-19:55Z from the live node, v0.3.366 on every peer (code / prose tok/s, first word of the code reply; `~/swarmllm-gate/n1229/tier.jsonl`):** whole on Australia: Gemma 4 12B 88.5 / 55.3 (0.34 s),
Qwen3 14B 66.8 / 36.0 (0.26 s), gpt-oss-20b 70.0 / 68.4 (0.42 s), Qwen3.6 35B-A3B 60.9 / 65.8 (0.68 s; 27 s cold). Split: Gemma 4 26B 12.7 / 8.6 over two cards (1.87 s: #787, #808); Qwen3.8 27B 1.9 / 1.4 over six segments on
five computers (5.7 s; Australia was fetching its half). The 70B was refused three times (`SwarmShortOfMemory`, #577).

**Read 2027-01-01 12:03-12:11Z, v0.3.372 on every peer:** whole on Australia, Ornith 1.5 9B 101.7; split, Muse Glimmer 30B 1.3-1.8 over four segments that cross
the ocean four times (AU, IT, AU, IT; first word 7.4-8.1 s, 57 s cold: #637); Qwen3.8 27B and Qwen4 35B-A3B refused (#836).

**Read again 2026-12-26 from the live node, v0.3.360 and then main `f74b6596d` (warm / code / prose tok/s, first word; peers on v0.3.360, 40 min apart;
`~/swarmllm-gate/n1226/tiers/`):** Qwen3-30B-A3B 1.9 / 6.0 / 3.2 (19 / 2.4 / **71.5 s**) -> 2.9 / 6.0 / 4.2 (67 / 9.7 / **2.4 s**); Gemma 4 26B
1.9 / 3.8 / 4.1 -> 2.4 / 5.1 / 4.4; Qwen3.6 35B 0.95 / failed / failed -> 1.2 / failed / 1.9 (154 / — / 126 s), and with #768 0.87 / 2.45 / 2.2 (102 / 52 / 57 s), all three answered, 96 tokens in 27 rounds. None is near 20. What each failure was: a
cancelled part ending its computer's other part (fixed on main before this read), a trial that waived every load (#767), a refusal that said what fits and was
not planned with (#768).

**Read on v0.3.361, 2026-12-26 01:45-02:10Z, every peer on it, one ask at a time** (warm / code / prose tok/s; first word on code;
`~/swarmllm-gate/n1226/field361/`): whole on Australia's card **Gemma 4 26B 14.9 / 50.3 / 54.2** (0.87 s), **Qwen3-30B-A3B 14.5 / 44.5 / 69.9**
(0.84 s), **Qwen2.5-14B 32.6 / 68.9 / 49.8** (0.28 s); split, gpt-oss-20b 7.6 / 6.0 / 5.6 (4.1 s), Gemma 4 12B 1.1 / 2.7 / 2.3 (9.9 s), Qwen3.6 35B
1.2 / 1.7 / failed (18 s; the failure is #769). So what one card holds is far past the bar and no split is near it.
- **The 12B is placement, not computing**: this computer's card has room for 35-38 of its 48 layers, and its disk was over its limit after a
  release check (#666 then plans nothing new here for a day); Australia holds the last 4, where its card has room for all 48 and it could give back 17 GB
  (05:12Z). Four computers, two on processors. A plan with no memory of the 4 gives it all 48, one that remembers them kept the 4: fixed, #773.
- **gpt-oss went by a detour**: here `[0,16)`, a processor `[16,18)`, here `[18,19)`, Australia `[19,24)`. Straight over the two cards (`[0,14)` here,
  `[14,24)` there, `n1226day/ossdraft/`) a round took 222 ms against 226, with twice the guesses in each check. Two causes:
  (a) Australia was priced 19.8 ms a layer from steps of 8 layers that hold our 140 ms trip, so 3 layers fewer there looked 60 ms cheaper and
  are not (it served 5 layers in 21 ms and 8 in 22): fixed, #770. (b) Past 8 rows
  each half took ~180 ms for a check it answers in ~30 at 8: experts fell to an old kernel between two fast ones: fixed, #771.

**What holds the 26B down now:** Australia reads one row in ~40 ms and ~49 rows in ~254 (its experts run on the processor), so a word at a time costs 202 ms and a
wide check 208 ms a word: no width wins, and a line fitted on wide checks alone calls the next row free. The lever is that card's room for experts (#461, #669).

**Why the 35B wrote 1.1 (settled 2026-12-26 from that day's log):** links, not computing. Of a token's 891 ms, 169 went to
Australia, 257 to Italy and 391 to a third continent for ONE layer, computed in 21; a computer 1 ms away held that layer
with room for it, but a peer got one run of layers. And 157 tokens took 157 rounds: its tree cannot flow over such a
chain, and nothing else guessed. Both are fixed: `docs/invariants/scheduling.md` § "One exception since 2026-12-26 (#427)",
and a small model that guesses in rounds (`docs/plans/recurrent_flow.md` § "Rounds where no tree can flow").

**Next:** Re-read the table on the next release, one ask at a time (`~/swarmllm-gate/n1226/tiers/run.sh`); fix by
which tier a fix makes usable (27-35B first, then the 70B; models below the line: the 27B, the 70B, the 30B-A3B at Q4
with no card holder). The residual of the 11-12 hop timings (`SwarmMessage::HopTimings`, feature bit 40): measure
Gemma 4 31B live once Denmark holds it whole.

**Keep:**
- Popularity ranking (11-08): Qwen3.8-27B, Qwen3.6-35B-A3B / Ornith-1.5-35B-A3B, Gemma 4 12B/26B/31B, gpt-oss,
  Qwen3-14B / 30B-A3B, then the 70B; the 27-35B tier has the most users to win (an 8-16 GB card is 64% of Steam
  machines).
- Gaps: each top 27-35B model had ONE complete copy; the swarm cannot see its own demand (`hf_popular` lives only in a
  log line, `model_use` has no endpoint).
- `inference.encrypted_pipeline_auto` is OFF by default (11-09): the automatic privacy rule forced Gemma 4 31B onto a
  ~580 ms chain where Australia whole ran 2.5-2.9 tok/s; a `PromptPasses` figure keeps the vertex's round trip.
- Prior art: Petals / exo / llama.cpp RPC first pass done (RPC slowed 20.4 -> 15.2 tok/s at 4 machines); how each one
  PLACES a 30B is still unread.

#### #669 — A full disk keeps models nobody asks for, and popular ones it gave back never return until someone is refused
`P1` · placement / the models between · **PARTIAL** (built 2026-12-22; residual: read it on the fleet) — 2026-12-22 · found by #427's tier read; related: #668, #537, #638, #637

**Built**: a computer with a card takes a run of ONE model a day that people run outside the swarm, before anybody asks,
into free room and the room of models worth less, and keeps it while people run it (`auto_manage/outside_runs.rs`) →
`docs/invariants/memory.md` § "One model people run outside the swarm gets a card run before anybody asks".

**Residual**:
- *Read it on the fleet* after the big Australian card's first day on a release carrying it: its advertised holdings
  (`/api/admin/peers`: limit 144,816 MB, held 144,782 on 12-22) and its parts of Gemma 4 26B (6 of 30) and gpt-oss-20b (3
  of 21). Read 12-25 on v0.3.360: it holds 29 of 30 parts of the Gemma 4 26B now, 1 of 21 of gpt-oss-20b, and its disk is
  as full. Why it gives back no more travels from the next release on (`StorageRoom::kept`, printed by
  `examples/fleet_report.py`): `owner` large means its owner chose those models, `quiet` that a keep rule still holds them.
- *Speed once it runs* (ESTIMATE): 14-16 tok/s on code, 8-9 on prose over two cards by the 35B's measured split
  (13.8-16.2 / 7.8-9.0 at 126 ms). Availability, not yet the 20-30 bar; gpt-oss needs a second day and has no pinned drafter.
- *Not built*: a second advertised figure (it reads what this owner runs, #389 (a)), giving a lower build of a model back
  because a better one stands complete elsewhere, whole-model restores, a global rebalancer.

#### #841 — A file opened with `--model` is answered by the bundled llama.cpp, not by this engine
`P3` · perf-local · **OPEN** — 2027-01-02

Only the card builds have it (the others refuse `--model` and say what to do instead), and the full-file download of
`/api/admin/hf/download` loads into it too. It answers one request at a time, makes its context anew for each (a chat's second turn reads the
whole conversation again), guesses nothing and records no steps: 400 words in 3.9 s where the same file's parts take 3.5 s here, a
second turn 0.2 s against 0.1 s on a short chat and far more on a long one.

**Next:** serve an opened file through this engine where its family is supported. Its manifest, its header and a `source_path` are
written at the start already (`daemon/manifest.rs`), and `--shards` loads from that path (`daemon/shard_loader.rs`); what is missing is
`local_executor_serves` giving way to it and the registry naming this node a holder of every part. The bundled engine then stays for the
families this one does not read. Prior art: none needed, a routing change.

#### #836 — The two models people run most were refused while the largest card kept smaller ones
`P1` · placement / the models between · **PARTIAL** (built 2027-01-01; residual: read it on the fleet) — 2027-01-01 · related: #669, #787, #788, #637

**Seen** on v0.3.372 from the live node (12:03-12:11Z, `~/swarmllm-gate/n0101/f1.out`, `f2.out`): Qwen4 35B-A3B (113 million
downloads a month) and Qwen3.8 27B (42 million) answered 503, `SwarmShortOfMemory`: room for 20 of 40 layers, and for 55-57 of 64.
**Built**: how much people run a model decides whose place it takes, a mixture of experts counts one computer that can
run it alone, and a shrinking disk gives back the least run first →
`docs/invariants/memory.md` § "How MUCH people run a model decides whose place it takes".

**Read 2027-01-02 14:03Z**, hours after its update: Australia holds layers 19-40 of Qwen4 35B-A3B in memory, 16 on its card, two computers in Italy the rest.

**Next:**
- *Read it on the fleet*, once Australia (`aa3d1e66`) has been on a release carrying it for two days: in `/api/admin/peers` its
  `planned_runs` and `part_moves` should name Qwen4 35B-A3B first (41 parts, 37.3 GB), then the 27B (layers 21-64), one a day; then ask both.
- *Its disk may not have the room*: its owner chose 91 GB of what it holds, and a part goes only while another computer holds it.
  Then the card's window alone is taken, and the 35B still lacks layers.
- *One run a day* is a limit for a swarm of many cards; this one has a single large card, so the second model waits a day.
- *A stated memory can be made up* (security review, 2027-01-02): a mixture counts as runnable by the largest memory any one computer STATES
  (`coverage::most_memory_beside_a_card_mb`, unclamped, as the swarm's sum of cards has always been): hold it to what that computer was seen to carry.

**Keep:** two models trade places only where one is worth a third more; the 27B was given back on 12-30 by the order the storage
limit uses, not by the use rule, so both had to change.

#### #479 — A model refused as too big for the swarm a minute before it ran
`P2` · inference-routing · **PARTIAL** (the advice fixed 2026-11-18; residual: wait for the room and plan again) — 2026-11-18 · history: #427 (measured), #447, #218

The 11-18 tier run asked Llama 3.3 70B 19 s after its Australian holder (`aa3d1e66`) had served Qwen3-30B-A3B. Every
holder refused or was short ("room for about 73 of its 80 layers … aa3d1e66 has room for 34 of the 80 layers it
holds"), and the caller was told "This model needs more memory than the computers holding it can set aside, so trying
again won't help. Pick a smaller model…". The next ask, 69 s later, ran: AU's priced room for the 70B had gone from 28
layers (card 2) to 80 (card 23). AU's worker of the other model had not given its memory back yet: a worker counts as
room for another model only once idle 30 s (`GIVES_WAY_AFTER_IDLE_SECS`, one capability round, #447), and outside a
held conversation, so for that time its capability lists it with no `gives_way`. A user trying one model after
another meets exactly this.

**Fixed 2026-11-18 — the advice.** A holder whose capability lists a worker of ANOTHER model with no `gives_way`
(`NodeCapability::room_held_by_other_models`, the one reading beside `given_way_for`) is a `NodeCandidate` with
`room_held_by_other_models`, carried into its `HolderRoom`. `report_after_a_replan`
reports a shortfall at such a holder (`HolderRoom::short_while_busy`) as the holders declining — "busy running other
models and short of memory for now. Try again in a few minutes, or pick another model", already in all 21 languages —
never as `SwarmShortOfMemory`, whose "trying again won't help" stays for a shortfall no other model explains. This
node's own room is its loader's answer (#125) and is not read this way. Tests
`a_shortfall_at_a_holder_running_another_model_is_the_holders_declining` (red with `short_while_busy` off; its control:
the same shortfall with no other model there is still `SwarmShortOfMemory`),
`room_held_by_another_models_busy_worker_is_named_and_only_that` (types crate),
`a_peer_running_another_model_is_a_candidate_whose_room_may_come_back` (the flag copied from a registered peer's
capability; red with it forced off), and the busy holder marked in
`the_room_the_holders_offer_is_counted_once_each_and_capped_by_what_they_hold`. Known limit (pre-release review,
~60% confidence, not measured): a drafter's worker never gives way (`ModelProcessPool::gives_way` skips one guessing
for another model) and is listed among the resident layers like any worker, so a holder short of room while it holds
only a drafter reads as the holders' moment too; the capability does not say which workers are drafters. The refusal
does not NAME the busy
holder: the holders-declined message quotes the last refusal, and a shortfall at the holders' ceilings
(`scheduler::short_of_memory`, what they could ever hold) is one no other model explains, so it is not worded as one.

**Residual — wait, then plan again.** Prior art: Ollama's scheduler (`server/sched.go`) queues a request whose model
cannot fit while another runner is busy, and unloads that runner once its requests finish (`findRunnerToUnload`,
then waits for the driver's free memory to recover) rather than refusing; ModelMesh queues too. The swarm's analogue
is to hold such a refusal for the busy holders' next capability (≤ 30 s idle + one 30 s round) and plan once more,
only where `short_while_busy` names a holder and nothing has reached the reader. Not built: the wait costs a genuine
refusal (another model in steady use) up to a minute, and the room a busy worker holds is not stated (stating its
idle age would tell peers when this computer's owner last used each model — the MEDIUM the #447 review dropped).

**Measured again 2026-12-01 11:48Z (v0.3.323, `~/swarmllm-gate/tiers_1201b`).** Llama 3.3 70B asked 19 s after AU had
served Qwen3.8-27B whole (64 layers, 26 on its card): AU, handed the whole 70B, could not serve it; the re-plan held it to
5-75 (15 on its card) with this laptop at both ends, and that reply waited **352 s** for its first token (AU's
`served_ms` 338,639, a load from cold beside the model it was giving back) against 67 s when AU had been idle (02:30Z,
`tiers_1201`). The next two asks: 5.1 and 9.2 s. A user switching models on a busy holder meets this; the residual —
wait for the room and plan again — is the lever.

#### #480 — A segment serving ONE token a step for a peer that leads runs at its card's idle clocks
`P3` · inference-split-speed · **OPEN — cause CAUSED, fix deliberately NOT built** — 2026-11-19 · history: the
mechanism was measured on 2026-11-07 (§ PRIORITIES, the 70B check: P5 128 ms vs P0 26 ms; DIAGNOSTICS § "The card's
clocks, forward by forward") — this entry adds the shape where it costs most; field report 2026-11-19 (the AU operator)

**The report.** The AU operator's 14B shared (this node [0,12) on its card, theirs [12,48) leading) ran 3.3 tok/s;
they read this node's part of a step at 55 ms. Our log: 1,018 one-token forwards (`processing LayerForward locally`
`estimated_tokens=1`), 00:23-00:29Z, `elapsed_ms` min 6, median 54, p90 128, all 12 layers on the card
(`vram_after_load_mb=2378`) — ~6 ms of weights at this card's 363 GB/s. Ruled out: contention with their 70B (1,065 of
the slow forwards ran after it stopped), a processor placement, heat pacing (no pace line).

**Reproduced here alone, and removed** (`~/swarmllm-gate/deep/fr/serve480.sh`: `split_rig.sh split`, B = parts 0-3 on
the card serving A, which leads with parts 4-15 on its processor; nvidia-smi at 100 ms beside B's `elapsed_ms`, 246
one-token forwards each arm). Plain: P0 / 6,001 MHz median 9 ms (n 83), P3 24 (n 90), P5 / 810 MHz 79 (n 60), P8 128;
p75 72, max 225. With a one-block spin kernel holding P0 (2 ms of the global timer, relaunched every ~100 µs, a
separate process; `SPIN_US=2000`): every sample P0, every forward 17-24 ms — the tail gone, the floor raised from 9 to
~19 by switching between two processes' contexts. End to end the two asks decoded 28.3 / 31.6 s plain, 28.4 / 29.6 s
held: A's processor part dominates. The boomerang over the real link (`real_link.sh` `TAG=hold480`, ABBA, AU 125 ms)
decoded at P0 in 92-100% of samples and a held card changed nothing (prose 5.70 vs 5.63, code 6.23 vs 6.33 tok/s), as
11-07 found for the 14B's flow. New about keep-alives: a LIGHT one parks the card — a 1 MB read every 100 µs-2 ms (~28%
utilisation) held P5 / 810 MHz; a spin at 50-91% held P0 at ~45 W against ~20 idle (11-07's 200 µs every 10 ms: +13 W).

**Not built (2026-11-19, as on 11-07).** Only a segment that idles between one-token steps suffers, and there the
measured gain was 0-6% end to end; for the operator's shape (55 → 9-19 ms of a ~300 ms step) an estimated 12-15%, for
13-25 W on a serving card that is often a laptop pacing for heat (#440), for as long as the split is live. In the worker
it needs a second CUDA stream (against `arch-inference.md`'s one-stream rule) or a flag-polled spin on the work stream
under WDDM's 2 s TDR. The shapes that make splits fast (flows, the stream) keep the card at P0 already. **Build it if**
a split whose speed is set by such a segment (not its link) is measured losing over 25%: an in-context spin on the
worker's stream that exits on a host-mapped flag when a forward arrives, only while a split is live and
`pace::work_ahead_may_run`, behind an env A/B, judged by the segment's `elapsed_ms` by P-state as above.
Prior art: NVIDIA's forum names the symptom ("first batch after idle is much slower",
forums.developer.nvidia.com/t/369077;
"Avoiding performance mode slowdown", /t/54181) and offers only `nvidia-smi` clock locks (admin; a GeForce may not pin
P0, /t/41182). No distributed-inference project found that holds a serving card's clocks (Petals, exo, llama.cpp RPC,
searched 2026-11-19).

#### #430 — A long prompt read on ONE computer that cannot read it fast: no first token in 10 minutes
`P2` · perf-split · **NARROWED** — 2026-11-08 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #430 · #427 (measured), #171 (a prompt pass read in pieces)

**Now:** Fixed or built 2026-11-11/13: a measured figure's prompt is priced at the range's per-device ratio
(`parallax::prompt_speedup_over`), a silent only-route holder is `PeerUnresponsive` not "gone", a split's prompt rate
is per layer x token and its transfer term charges the bytes that cross (A/B `SWARMLLM_TRANSFER_BYTES=nominal`),
pieced prompts are timed piece by piece, a whole hand-off gets a prompt FLOOR
(`whole_prompt_floor_ms_per_layer_token`), the first-token wait is sized from it (v0.3.283), and `PromptProgress`
frames (bit 41; a led split's too, v0.3.284) make it an inactivity wait of 120 s or twice the longest gap past the
last report, up to an hour. Rig: a 1,999-token prompt to an unmeasured one-CPU peer completed (898 s) where the old
build ran out at 600 s. The floor is NOT read from the frames (a peer's word may price it slower, never faster).

**Next:** Time a pieced split between TWO machines against a whole pass between the same two
(`SWARMLLM_PROMPT_CHUNKS=0`): on the one-laptop processor rig a piece read 1.4-1.5x the whole pass's figure; if it
holds, the price carries a per-piece cost for pieced passes only.

**Keep:**
- Left (P3, both err toward the price): a peer's prefix cache from another coordinator reads the floor fast; a
  one-token reply leaves one step in the sample; a peer with no decode sample is ranked from a nominal 16,384-byte
  activation (`NOMINAL_DECODE_ACTIVATION_BYTES`), 1.88-3.8x slow.
- Prior art: Petals `forward_rps` apart from `inference_rps`; llama.cpp `prompt_progress`; RFC 6298 for the sizing;
  right-censoring. Evidence: `docs/invariants/network.md` § "A hand-off's prompt read is reported while it runs";
  `docs/invariants/scheduling.md` § "A prompt read in pieces is priced piece by piece".

#### #428 — Every popular model guesses 4-5 tokens a round trip: a DFlash drafter at the split's far end
`P1` · perf-split · **OPEN** (stages 1, 2, 3, 4 for Gemma 4, and 6 built and measured; stage 5 weighed, not built; gpt-oss not pinned) — 2026-11-17 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #428; #427 (the measurement), #425 (the guess head), #411 (the flow)

**Now:** A DFlash block drafter (`split::block_drafter`) drafts 7-15 guesses a round, replies exact and acceptance
level with llama.cpp's. Built: whole-model on card/processor (stage 1), Qwen3.8-27B DFlash 2 (stage 2: keeps 4.04 of 7
on code, 3.21 on prose), drafting head-side beside a split's first segment with the far rows sent back
(`SENDS_BLOCK_ROWS`, stage 3; rig over 130 ms on processors: code 1.6-1.8x, a story 1.10-1.15x; on a card whole: code
1.4-1.6x, story ~0.99-1.05x on the 11-17 re-measure), pinned drafter fetch (stage 6), and Gemma 4 12B/26B-A4B/31B
(stage 4; 12B processor code 1.74-1.81x). Real link 11-19 (Qwen3.6-35B-A3B, this card [0,8) + AU [8,40), 126 ms): code
13.8-16.2, prose 7.8-9.0 tok/s against ~5.5-6.2 plain (about 2.2x code, 1.3x prose), but the planner handed the whole
model to AU (35-36 tok/s) when free to choose. gpt-oss-20b drafter loads but is not pinned: on an 8 GB card the check
grows with positions (a decode step 43.9 ms, 8 positions 223 ms) and it was no faster.

**gpt-oss over two cards, 2026-12-26 (v0.3.361, this 8 GB card `[0,14)` + Australia `[14,24)`, 140 ms; `~/swarmllm-gate/n1226day/ossdraft/`): the
drafter was never attached** — beside the first segment it needs 1,401 MB (its weights 571, the rest its cache and the borrowed output head) and 408 were
free, and Australia holds no layer before 14 that this card could give up. Its last segment has the head and several GB free. The four arms
measured something else: the same two questions asked four times wrote 8.6 -> 11.2 -> 12.8 -> 14.5 tok/s on code and 8.0 -> 10.1 -> 13.4 -> 12.1 on prose,
drafter file or not, as the learned guesses from Australia's end kept 71 -> 98 -> 106 -> 116 of ~240. **A repeated question measures the learner.**

**Next:** Stage 2's all-card chain (this card, AU [8..20), US RTX 5080 [20..60)), once US is not held for heat;
measure gpt-oss only on a card holding it whole (>= 16 GB) before any pin. Prose lever across a split is a tree of
guesses (#437).

**Ready-made drafters (survey 2026-12-22; authors' tokens a check on code / chat unless said):** gpt-oss-20b: z-lab
DFlash 4.3 / 4.2, confirmed twice, falling to 3.0-3.8 past 4,096 tokens. **Gemma 4 26B-A4B on a Q4_K_M target: Google's
own 4-layer MTP head (`gemma-4-26B-A4B-it-assistant`, 0.4B) kept 3.22 on chat where the DFlash kept 2.65** — one report,
to be measured here beside stage 4's. Llama 3.3 70B: no block drafter; best is Nebius's one-layer EAGLE-3 (5.08 / 3.89,
unconfirmed; it reads the target's top layers, so it drafts at the far end). Qwen3-14B: DeepSeek's DSpark (5.43 / 3.70,
non-thinking), none pinned here. Qwen3-30B-A3B-2507: Red Hat's DFlash (~4.2 code, ~2.2 questions). Qwen3.8-27B: Red
Hat's DFlash 2 (4.49 / 3.87) beside the pinned one's 4.39 / 4.10. No published figure for 16-64 guesses a check over
100 ms or more. gpt-oss and Gemma split over TWO CARDS (#669's runs) are where a drafter pays first: the check there
wakes no expert on a processor, which is what made gpt-oss no faster on 8 GB.

**Keep:**
- Off switches / A/B: `SWARMLLM_BLOCK_DRAFTER=0` (`=processor` forces attach there),
  `SWARMLLM_BLOCK_DRAFTER_CAUSAL=none`, `SWARMLLM_DFLASH2_SELECTOR=0`, `SWARMLLM_BLOCK_FIRST=whole`; README method
  uses `SWARMLLM_FLOW_COPY_STORE=0`.
- Left in stage 3: summed row per segment (3b), hot-rows head beside the first segment (3c), share the borrowed head
  in an A->B->A split, head charged to the planner's budget, drafting on the fastest computer, DSD/flow paths.
- Dropped: stage 5 EAGLE-3 (does not move the 70B, bound by processor layers); a whole processor model with its own
  guess head attaches no drafter.
- Not pinned: Qwen3.5-27B's Q8_0 drafter is 2.27 GB, over `MOST_DRAFTER_BYTES` (2 GiB). A 9B on a nearly full card
  lost layers to other programs, never to the drafter (it loads after the layers).
- Prior art: SGLang trees on hybrid Qwen3-Next gain ~6% over chains; vLLM drafts on the last pipeline rank; llama.cpp
  `draft-dflash`; FR-Spec; Cascade (arXiv 2506.20675) for MoE checks.

#### #772 — A block drafter where a split ends: the near layers' share, and the models past gpt-oss
`P1` · perf-split · **PARTIAL — the drafter at the end, short of the near layers' rows, in v0.3.363** · history: #428 (the drafter beside the first segment), #745 (Gemma 4's helper at the last)

**Now:** gpt-oss-20b cut at layer 14, 140 ms apart, first askings: 10.5 / 9.5 tok/s on code / prose against 6.0 / 5.4 with v0.3.362's guesser; 1 ms apart 27.8 / 20.9 against 15.6 / 19.5. Qwen 3.5 4B 18.7 / 21.3 against 7.6 / 7.0, 9B 20.7 / 10.7 against 5.7 / 5.2. No new row on the wire. On a
PROCESSOR's end too since 2026-12-27: 4B 15.6 / 15.1 s → 8.1 / 7.1 (80 words, 140 ms apart), gpt-oss 14.3 / 15.2 → 12.1 / 12.3. Qwen3 14B with a DFlash 2 (first layers on a processor): 19.5 / 19.3 s → 9.2 / 12.0 where it ends on a card, Qwen3 8B 11.8 / 12.1 → 3.3 / 4.6, Qwen3 4B 8.1 / 7.7 → 3.6 / 3.7, Ornith 1.5 9B 13.9 / 14.7 → 5.2 / 7.0 and its uncensored copy
13.1 / 12.3 → 5.8 / 5.0; an uncensored copy takes the drafter of the model it was. Qwen 3.8 27B since 2027-01-02: 3.1-3.6 words a round instead of 1.3-1.7. What was built, the tables
and what bounds it: `docs/invariants/inference.md` § "A block drafter where a split ends".

**Left, in order:**
1. **The real links.** Asked 2026-12-27 02:48-03:09Z on v0.3.363 (`~/swarmllm-gate/n1227/g363a.out`): no route put a drafter at a split's end, so this, #786 and #783
   are still unread. gpt-oss-20b ran whole on Australia's card (62-66 tok/s), and a cut asked for after layer 14 was planned as that one segment too: it needs a pair where NEITHER computer holds the
   model whole. Beside it: Gemma 4 12B whole on a processor in Italy 15-22; Qwen 3.8 27B over this computer, Belgium and Thailand 3.0 code / 2.1 prose; Qwen 3.6 35B over four computers in three regions 1.3 / 1.3
   (~1.9 s a round, the farthest round trip 364 ms); Gemma 4 26B: #787. Before, on .362: laptop + Australia wrote 5.9-6.8 code, 5.8 prose on .362, laptop + Belgium 3.6 / 3.7 (12-26, `~/swarmllm-gate/n1227/f1.out`). The asking computer's line of the reply says who guessed (`far_by`,
   `far_drafter`: `NoRoom` or `NotHeld` there is the answer to "why not"), and every computer says it of its own ends (`end_guesser` in `examples/fleet_report.py`).
2. **The near layers' share, one 8-bit row a word** (probe: 3.34 against 3.11 words a check of code, 2.46 against 2.27 of chat, a chain of 7). The drafter's first weight has no bias, so each earlier segment adds its layers' share and ONE row crosses inside
   the check, at any chain length. It rides every forward; the tail stages the rows and commits the walked path's only. Its feature bit goes in `features::More`, asked by the sender.
3. **The reply learner's words as branches** of the drafter's tree: the learner took one question from 8.6 to 14.5 tok/s over four askings, and where the drafter sits it does not run.
4. **Three computers**: the middle one's layers are missing too; its share would come with 2.
5. **More models, each measured before it is pinned** (`block_drafter::{PINNED, AT_THE_END}`): Ornith 1.5 35B A3B (4.5 million downloads; `na0x2c6/Ornith-1.5-35B-A3B-DFlash-GGUF` Q8_0, 421 MB, SHA-256 fe60bd77ad7eb65a1357c8b959d053ef528e38a4b883a8f175afa8698ce83a6a,
   header read 2026-12-27: 6 layers, block 16, target layers 2-38 of 40, the shape of the pinned Qwen 3.5 35B's). The 35B does not fit the test laptop: measure it over two computers.
   **Qwen3-Coder-30B-A3B is measured and not pinned** (`Anbeeld/Qwen3-Coder-30B-A3B-DFlash-GGUF` Q4_K_M, 287 MB; Q2_K of the model on the 8 GB card, 2027-01-02, two runs an arm, with / without): code 42-47 / 49-50,
   an explanation 64 / 52-58, a story 60-62 / 53-59, the rest level. A check of four rows cost 47 ms beside a step of 16-20, since its experts lie half in ordinary memory and each row wakes others. On a card that
   holds the model whole (12 GB and more at Q2_K), and where a split of it ends, it is not measured.

**Keep:**
- **Prior art:** vLLM drafts on the last pipeline stage and relays every target layer's raw rows to it (#50514 for EAGLE-3, #66177 for DFlash);
  SGLang's is open (#59043). The partial sum was proposed there and closed for inactivity (#32750), unmeasured. No figure found for a
  pretrained drafter short of its early layers. Their traps: a stage's own layer numbers read as the model's, the newest word has no row yet, a stale
  draft in a reused slot.
- **The authors' 4.3 / 4.2 words a check is not met by any reader of these files.** llama.cpp (its DFlash graph given the attention biases it lacks) keeps 3.13 / 2.64 on the same six questions: ours is not at fault. Every row exact, a tree of 16: 4.10 / 3.21.
- The ~140 ms the far end waits cannot reach the next check without a second message.
- Judge first askings only. Acceptance falls to 3.0-3.8 past 4,096 tokens.

#### #435 — A split's far end sends the block drafter one row a position, not one per layer it reads
`P2` · perf-split · **OPEN** (designed 2026-11-08, not built) · history: #428 stage 3 (the rows come back)
A DFlash drafter beside the coordinator reads the target's outputs at ~5 layers spread through depth
(`dflash.target_layers`), so each check's answer carries, for every kept position, one hidden-width row per target
layer the far segment runs (`LayerResult::block_rows`, `split_block_rows`). The drafter's fusion is LINEAR before its
norm — `hidden_norm(fc(concat(rows)))`, `fc` a bias-free matrix — so `fc(concat) = Σ_l W_l · row_l` exactly: the far
end can multiply its own rows by its slice of `fc` and send ONE hidden-width partial sum per position, which the
coordinator adds to its own layers' share before the norm. The bytes the far end sends back for the drafter fall by the
number of target layers it runs (3-4× on Qwen3.6-27B/35B-A3B's splits), exact up to summation order. It matters where
the far end's UPLINK is thin: 8 kept positions × 3 layers × 5,120 × 2 bytes is ~250 KB a round on the 27B, ~100 ms
at 20 Mbit/s, against ~33 ms for the partial. Needs: the far end holds its `fc` slice (tens of MB, cut from the pinned
drafter by the coordinator and sent once per conversation, or fetched by the same pin), a new feature bit and a
`block_rows` variant carrying a partial (gated at the sender, `architecture.md` § "Additive Protocol Evolution"), and
the order of the sum fixed so a reply is the same at any split point. **Prior art: none found** — searched
2026-11-08: arXiv/Semantic Scholar for split computing / bottleneck injection (compress the activation at the split
point — lossy, learned), SPD 2605.30852 (pipeline-parallel drafter fusing features from stages: moves the features
whole), DSD 2511.11733, WANSpec 2602.18931, PipeSpec, EAGLE-3 multi-layer fusion (all move hidden states unreduced);
none pushes a feature-fusing drafter's first linear layer across the boundary. Measure first on a real thin uplink
(the field's residential peers): the rows' bytes per round against the round trip, from `served_us` and the payload size.

#### #436 — A block drafter's spare: the next block drafted before the check returns, from features this side can make
`P2` · perf-split · **OPEN** (designed 2026-11-08; both measures 2026-11-18: after #437, not built) · history: #428, #134 (b) (the flow), #366 (4) (a far run's stand-in)
Over a long link a split checks once a round trip; a small drafter's tree already FLOWS (#134 (b)) and streams
spares, but a block drafter needs the target's features at the positions it conditions on, and the far segment's
layers' rows for block n arrive only with check n's answer. This side can make them: its OWN target layers' rows for
block n exist the moment it sends the check, and the far layers' rows can be stood in for by a closed-form ridge map
from this side's boundary state, fitted online from the rows every answer already brings back (the dual kernel ridge
`split::RunStandIn` fits for a far run today, #366 (4)). So with each check send a SPARE: the next block drafted for the
likeliest (kept count, bonus token) outcomes from stood-in features, run by the far end only for the outcome its walk
reaches — up to two blocks' tokens per round trip. Prior art: SSD/Saguaro 2603.03251 precomputes the next drafts for
likely (accepted, bonus) outcomes during verification — with a drafter that reads no target features; DPara
2609.27396 drafts in parallel from feature-less anchors after fine-tuning; SPD 2605.30852 measured ~5% acceptance lost
when its drafter fused pre-step (earlier) features. **Not found** (searched 2026-11-08): a FEATURE-conditioned drafter
drafting past the verified frontier from imputed far-stage features. **First measure DONE 2026-11-18** (processor,
Qwen3.5-9B Q4_K_M + its DFlash drafter, block 15, one fixed 256-token greedy reply each; the ignored test
`a_block_drafters_spare_over_stood_in_far_rows`, `SWARMLLM_BLOCK_DRAFTER=processor`): the drafter's own rounds walk the
reply and at each next anchor the block is drafted with every row true, with the far target layers' rows of the last
round's positions stood in (`RunStandIn::for_far_run` per far layer, fitted on the committed positions), and with
those rows replaced by the boundary rows (no map). Kept a round, near side holding `[0, a)` for a = 8 / 16 / 24:
- **code** (`GUESS_TEST_CODE`, 26 spares): true 8.19; stood in **6.31 / 7.00 / 7.85** (77 / 85 / 96%); boundary rows
  4.73 / 6.04 / 8.00. The map leaves 26-50% of each far layer's change unexplained.
- **story** (`GUESS_TEST_STORY`, 101 spares): true 1.37; stood in 0.74 / 0.98 / 1.23; boundary rows 0.86 / 0.98 /
  1.29 — the map buys nothing on prose (43-72% unexplained), where a block drafter does not pay anyway.
So imputed features are not the bottleneck where block drafting pays: given the outcome, a spare keeps 77-96% of a
true round on code. **The outcome is**: kept counts are bimodal (code: 0-3 or 12-15 a round; the whole block kept 3
rounds of 26), and the bonus token after a rejection is by definition not the drafter's top guess. **Second measure
DONE 2026-11-18** (`a_spares_outcome_ranked_by_the_drafters_scores`, the same text and setup; the scores come from
`BlockDrafter::draft_scores`, test-only, the forward `draft` reads — asserted equal picks): outcomes ranked as SSD
does, `j` kept then the word `t`, scored `Σ_{i ≤ j} log p_i(g_i) + log p_{j+1}(t)` over the 8 words after each
row's pick; a whole block kept puts the next word past the drafter's rows and never hits. Tokens a round trip with
spares for the best S outcomes, each keeping what the next round keeps with every row true (an upper bound):
- **code** (27 rounds): 8.93 now; S = 1 / 4 / 16 / 64 → 9.64 / **10.95** / **12.68** / 13.39 (the outcome among them in
  7 / 30 / 44 / 52% of rounds; the whole block kept in 3, which no spare covers).
- **story** (102 rounds): 2.39 now → 2.84 / 3.21 / 3.94 / 4.00 (18 / 37 / 62 / 71%).
With the first measure's stand-in loss on code (77-96% of a true round), S = 16 adds ~30-40% a round trip on code and
~65% on prose. **The price decides it, not the yield**: a spare is checked only after the near segment has run its
rows, so the near side must run its layers over S × 16 extra rows every round and send each spare's boundary rows —
16 × 4,096 × 2 bytes = 128 KB a spare at f16, **2 MB a round for S = 16** (0.8 s at 20 Mbit/s), 512 KB for S = 4.
#437's tree, measured on the same texts the same day, reads code 9.96 / prose 3.50 at 64 nodes inside ONE check (no
extra round's bytes) against the spares' S = 16 upper bounds 12.68 / 3.94: on prose the tree takes most of a spare's
gain for a fraction of its bytes, so #437 comes first; on code spares add more (+42% against +12%) where the link has
bandwidth to spare, and the two compose (a spare can itself be a tree). (The stage-1 fixed-reply test reads code 6.96
a block / story 1.00 today against
6.47 / 1.44 on 11-08: code holds; the story's figure is one prose reply's.)

#### #437 — A split checks a TREE from the block drafter, and the recurrent layers walk it
`P2` · perf-split · **OPEN** (built 2026-11-19 and ships OFF: on the card it wrote code slower) · history: #428, #134 (trees for small drafters)
A block drafter's one forward gives a distribution at every position; DDTree (arXiv 2604.12989) builds a tree from
those marginals best-first (a node's score the sum of its path's log-probabilities, budget B, parents before children,
each row seeing its parent's row and itself) and checks it in one forward: on Qwen3.6-27B a chain of 16 keeps τ 6.82,
DDTree-64 8.49, Trees-from-Marginals-64 9.69 (2607.06763). Over a split a check costs a round trip whatever its rows,
so a 64-row tree costs little more than a 16-row chain (SpecExec's argument). The obstacle here is Qwen 3.5/3.6's
DeltaNet layers — a recurrent state per request reads no tree (`SplitModel::draft_tree_refusal`). **Prior art solves
it**: Trees from Marginals runs an ancestor-masked chunked delta rule and replays the accepted path afterwards;
TreeWY 2608.20961 (a vLLM fork) does the same with a WY form; Twig/Bole 2608.01651 also carry the convolution through
parent pointers; SpecLA 2607.16673; STree 2505.14969 for Mamba-2. Take: the ancestor mask over the delta rule (our one
kernel, `qwen35::delta_rule_into`, gains a parent-pointer mode), the accepted path replayed by the existing replay
(`SsmState::rewind_to` already replays kept rows). Build after #428's field model runs on two real peers.
**First measure DONE 2026-11-18** (processor, Qwen3.5-9B Q4_K_M + its DFlash drafter, block 15, one fixed 256-token
greedy reply each — the #436 probes' text; the ignored test `a_block_drafters_tree_from_its_marginals`): DDTree's tree
built best-first from the drafter's own scores (`BlockDrafter::draft_scores`), a check keeping the deepest path the
reply follows plus the bonus word, each arm walking the reply by its own checks. Tokens a check:
- **story** (prose): chain of 15 **2.39** (102 checks); tree of 16 **3.25 (+36%)** — one row more than the chain's
  check; 32: 3.36; 64: 3.50 (+46%); 128: 3.89 (+63%).
- **code**: chain 8.93 (27 checks); tree of 16: 8.31; 32: 10.04 (+12%); 64: 9.96; 128: 10.33 (+16%).
Keeping the chain whole and spending the rest best-first (SpecExec / Sequoia) reads the same within noise (code ±~0.5
over 24-29 checks: the chain plus ONE node read 8.61, which only the walk's own course can do). So the tree is the
prose lever a split lacks (#469's fix order (1)): at the chain's own check width it keeps a third more where a block
drafter keeps least. Both families that carry a block drafter are refused a tree today
(`SplitModel::draft_tree_refusal`): Qwen 3.5/3.6 for its recurrent layers (the build above), Gemma 4 for its sliding
windows (a window keeps keys by position) — the window's refusal is the second half of the build. Beside #428's prior
art (a) — SGLang's trees on Qwen3-Next gain ~6% over a chain, so "a strong draft, not a tree" — this measures the tree
OF a strong draft: from a block drafter's marginals the tree adds a third on prose at the chain's own width.
**Prior art for the window half** (2026-11-18, a sonnet read of main/master): vLLM REMOVED tree attention (PR #42121,
2026-05: "no plans to support it"); llama.cpp verifies chains only, its window mask is by POSITION (`is_masked_swa`)
and its windowed cache holds `n_swa + n_ubatch` cells — one micro-batch is the only rewind room; SGLang applies EAGLE's
tree mask beside the window in its Triton extend kernel but cuts the window by a row's SLOT, not its depth (a deep row
sees less than its position allows — read, not run), and EAGLE on a windowed target crashes there (#22679; Gemma 4
goes through a separate MTP worker). Take: cut each row's window at its DEPTH position (`layers::RowPositions` already
carry base + depth), keep the cache's `WINDOW_REWIND_POSITIONS` (64) ≥ the tree's depth so a rejected branch rolls
back, slide only after the verdict; on a card the tree kernel (`gqa_tree_attention_cuda`) needs the window too.
**Design for the recurrent half, 2026-11-19** (after #428's field run: prose keeps ~1 guess a round over a real split).
Prior art: Twig (arXiv 2608.01651, method read 2026-11-19) — a node's convolution inputs are its root-to-node path, read
by following PARENT LINKS (fixed width, depth-independent); the delta rule in closed form over an ancestor mask, `(I+G)U =
R` with G strictly ancestor-lower, S_i = P_i·S_pre + Σ_{j∈A(i)∪{i}} (P_i/P_j)·k_j·u_j^T; the accepted state rebuilt
from the
accepted PATH's factors, no snapshot per node (57 MB against 4.7 GB at 100 nodes, Qwen3.5-9B). Take: parent links for the
convolution; each row's delta rule started from its PARENT's state (a tree here is ≤ 32 rows,
`SsmState::MOST_ROWS_KEPT`, so
a state per row on the processor, the path re-walked from the read state on a card — no closed form needed at this size);
the commit is the replay we already have: DSD's tree settle keeps the kept guesses at consecutive rows (`rows_in_place`, a
pure chain) and re-reads the rest next round, so `SsmState::rewind_to`'s replay of a PREFIX of the kept rows is exact — no
gather. Rows ordered best child first, so the likeliest path is the in-place one. Attention layers: the tree's mask and
RoPE rows (`tree_rope_rows`). A tree check on a recurrent model is never captured (its parents reach the card per call).
**Stage A, processor half: BUILT 2026-11-19, shipped in 0.3.301** — Qwen 3.5's layers read a whole tree (≤ 32 rows) in
one forward,
each row from its parent's state; the tree's end refused until the verdict's take-back (`SsmState::mark_branched`); tests
exact (every row against its line read alone) and red under three null controls (`docs/invariants/inference.md` § "A
recurrent layer reads a tree from each row's parent's state"). No coordinator sends one yet
(`ModelArch::reads_draft_trees`).
**The card half the same day**: one launch each for the convolution (`ssm_conv_silu_tree_f32_k4`, bit for bit) and the
delta rule (`delta_rule_tree_f32_d*`, a row re-walks its line only at a branch); checked on the RTX 3070 against the
processor, red with the parents ignored. **Stages B and C BUILT the same day**: the block drafter's marginals
(`BlockDrafter::draft_ranked`) grow the tree (`GrownTree::from_marginals`, the block's own picks the trunk, the rest
best-first, ≤ 32 rows); the n-gram loop sends it through DSD's `TreeRounds` (priced rows, the kept path's tail read again
by the next check, whatever it guesses); only to peers advertising `features::BLOCK_TREES` (bit 46); the drafter
reads only the kept path's rows (the tail gathers them, the coordinator gathers the segments' before it). Off
unless `SWARMLLM_BLOCK_TREE=1` (`docs/invariants/inference.md` § "A recurrent layer reads a tree…", **The coordinator
half**).
**Stage D on the processor rig** (2026-11-19, `~/rig428/scripts/rig437.sh`: Qwen3.5-4B over two processor nodes at
130 ms, one binary): the tree drafted one level past the chain's count (default; `SWARMLLM_BLOCK_TREE_DEPTH=block` the
whole block) wrote code ~5% and a story ~6% faster than the chain (decode 17.3 vs 18.2 s, 29.1 vs 31.1 s, best of two),
one code reply even; the whole block drafted 2-4x slower and lost on prose. The first run found the worker caught no
rows for ANY tree (an old gate, gotcha #1144). **Stage D on the CARD rig (2026-11-19, `~/rig428/scripts/card437.sh`,
both nodes on the RTX 3070): code 21-68% SLOWER, prose 12-30% faster** (decode s, two arms: palindrome 5.48 / 4.10
against the chain's 3.26 / 3.39, binary tree 5.05 / 5.65 against 4.01 / 4.05, story 13.94 / 13.86 against 15.77 /
19.63): a tree round ~260 ms against ~190, its check uncaptured (it reads a mask), and fewer kept a round on code.
So it shipped OFF. **(2) BUILT the same evening, shipped in 0.3.301: a tree only for a reply read as prose**
(`block_draft::block_trees_for(pipeline::reply_kind(request))`; `SWARMLLM_BLOCK_TREE=1` / `=0` forces either for every
reply; INFO `DIAG: the block drafter's guesses go as a tree only for a reply read as prose`). Card rig
(`~/swarmllm-gate/card437_1119d`, 17:08-17:12Z, arms default / chain / default, decode s): the two code prompts read
`Code` → chain, 4.10 / 3.18 and 3.90 / 3.99 against the chain's 3.27 and 4.12; the story read `Prose` → tree, 14.07 /
16.13 against the chain's 22.67 (and 15.77 / 19.63 before). Prior art: EAGLE-2's dynamic trees size the tree by the
drafter's confidence; arXiv 2604.14682 finds acceptance differs by task — no system found chooses tree or chain by a
predicted kind of reply. Left: (1) capture the tree check on the card (would let code take a tree; a whole model's is since
2027-01-02, `layers::stage_a_tree_check`); then the field (here [0,8) ↔ AU, `~/swarmllm-gate/field428_1119/run.sh` pattern).
**(3) BUILT 2027-01-02**: grown by what held, as the end's is: prose 4.7% faster on the card rig, 217 rounds against 230
(`docs/invariants/inference.md`, "Beside a split's first segment too").

**A block drafter set aside is asked again too rarely** (read in the code 2027-01-02, speed only, not measured):
- On a processor a reply starts from the last one's record (`BlockDrafter::last_record`). Where that record is slower than plain steps and nothing else times a check, `priced` stays false, no probe is counted
  (`model_worker.rs`, the block's declines), and the drafter stays off until a copied run is checked or the model loads again. On any device a first check that stalled does the same for one reply: its
  probes are shadows, which time no check (the guess head's own case of this was fixed the same night: "a probe is checked whatever the price says").
- A probe is judged as one line of the whole block, a real round checks the few rows that pay. Fix both at once: a probe is a real check of the size `TreePrice` picks. Measure on the processor first.
- The 9B's smaller drafter is not fetched on a disk at its reserve, though the swap frees 618 MB in the end (`huggingface/block_drafter.rs`, the room asked for).

#### #559 — A processor decodes a mixture-of-experts model ~5-7 % slower than ik_llama.cpp, and reads a Q8_0 prompt ~15 % slower (was: prompts ~35 %, MoE decode ~15 %)
`P2` · perf-local · **PARTIAL** — Q4_K and Q6_K shipped v0.3.334 (2026-12-07); Q2_K, Q3_K, Q8_0, Q5_K built 2026-12-09; the one-row decode cost OPEN — 2026-12-06 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #559 · evidence: `docs/plans/processor_moe_ring.md` § 4.1, `docs/invariants/inference.md` § "A processor weight repacked"

**Now:** A processor weight is repacked at load (ik_llama.cpp's R4/R8 layouts, AVX2 + NEON, `quantized/repack.rs`; one
list `every_kind!`; A/B `SWARMLLM_CPU_REPACK=0`). 512-token prompts at 4 threads: 7B Q4_K_M 24.7 to 36.9-37.4 tok/s,
3B 54.5 to 89, Qwen3-30B-A3B Q2_K 49.2 to 70-72 (ik 61.6-63.8), Q4_K_M MoE ~1.6x, Q8_0 1.5B 90 to ~120 (ik 139-143),
Q5_K 1.5B 70 to 158. Q4_K's one-row decode closed 12-10 (`avx2::rolled_one_row`, `SWARMLLM_REPACK_ROLLED=0`: 7B
108-111 ms, level with the file's layout); Q8_K and Q8_0 quantizers vectorised (same bits). Weight prefetch built
12-13 (`SWARMLLM_REPACK_PREFETCH=0`). Qwen3-30B-A3B Q2_K decode 40.6-41.2 ms a token (ik 38.6, 12-06).

**Next:** Residual 1: one decoded row is 1.5-4% slower repacked at the memory wall (Q5_K worst: 7% at 4 threads before
prefetch, ~0.9% after), cause undetermined; ik's own repack decodes 3-4% FASTER than plain, so the cost is ours. Lead:
what a long prompt pass leaves behind for the plain stream, and the repacked weights' placement. Also: the Q8_0 prompt
lead to ik, ARM (NEON) unmeasured on a Mac, and quantizing inside the matmul's parallel section.

**Keep:**
- Residual 3: a process with a card keeps the file's layout for its processor-held layers (design point 4).
- Not it, measured: glibc mmap threshold, cache-line alignment, 2 MB pages (`MADV_COLLAPSE` read 0.6-2.6% on a 7B but
  coverage did not rise; not adopted), mimalloc purge delay, ik's per-thread split. #558's ring was killed 12-10.
- A/B: `SWARMLLM_REPACK_PAIRS=0`, `SWARMLLM_FFN_SHARES=copy`, `SWARMLLM_Q8K_QUANTIZE=scalar`,
  `SWARMLLM_Q8_0_QUANTIZE=scalar`. Verify with `prefill_bench` against ik in one sitting and replies against llama.cpp
  (`score_against_reference.py`), never byte-equality.
- Prior art: ik_llama.cpp `-rtr`, `mul_mat_q4_k_r4_q8_k` (d6960b3).

#### #318 — A large model split across machines is too slow to use
`P2` · perf-split · **OPEN** — 2026-10-20 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #318 · plan: `docs/plans/large_model_splits.md` · draws on #134, #145, #148, #149, #192

**Now:** The bound is tok/s = E_N / P. Built: BBR on QUIC (10-20); tree verification default where every segment is on
a card (5.33-5.74 vs stream 5.01-5.05 on the real TH-AU link); `CHAINED_STREAM` (bit 27); requester guesses for a head
it leads (`REQUESTER_GUESSES`, bit 28; waiting for a window +2.5%, noise); `CARRIED_ROUTE` (bit 30); planner (11-05):
far hops priced as the router does (`scheduler::hop_one_way_ms`), every card may join (`MOST_CARD_SEGMENTS`), a chain
moves for lower price AND a slowest machine <= 3/4 as slow. 70B on two machines 1.81-2.61 tok/s (hour-to-hour spread,
compare only inside one sitting). 14B led by the Mac in Italy + Belgium 4.7-5.3 then 7.9-8.7 tok/s (12-10; the far
side's state halved the pace, requester guesses changed nothing). Open: the US card named in the far chain still
fetches nothing, cause on its side unknown (11-14).

**Next:** The head fills `GenerateUsage::how_guessed` for a split it led (today `None`), with rounds, tokens, guesses
and new `#[serde(default)]` medians (a round, the head's forward, the wait for far hops), logged by the requester and
never priced. Also decide a hysteresis on coordinate usability (`NetworkCoord::is_usable`, error < 0.5; look up
Serf/Consul first).

**Keep:**
- Remaining plan steps: (d) requester still loads a drafter for a head that guesses; verdict sent to every segment
  (#149 (b)); (4) MTP at the last stage (#145)/EAGLE-3; (5) MoE tree priced by experts touched; (6) regional chains
  (#192, #540); (7) opt-in fast mode. A ~405 ms round trip a pass caps a split vs 56.6-59.1 on AU's card alone.
- A diagnosis field for "why is a named segment not fetched" must be a reason code answered only to that asker, never
  a published plan (it would leak which models an owner asks for; #389 (a)).
- A chain flips with one peer's coordinate near the usability line; this node's own coordinate was unusable for 35-68
  min after a restart.
- Projected without quality loss: 20-31 tok/s across continents, 50-80 inside a region on cards; one retracted
  projection (~40, treated the miss rate as free).
- A/B `SWARMLLM_HEAD_GUESS_WAIT=0`, `SWARMLLM_REQUESTER_GUESSES=0`.

#### #10 — Conversation prefixes across computers: a cache this node did not fill is invisible
`P2` · perf-split · **PARTIAL** — 2026-09-07 · absorbs #139 and archive § "Speeding up inference BETWEEN nodes" idea 1 (prefix-keyed remote KV); history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #10; archive row #10 and § "A conversation's later turns do not seek out the peer holding its prefix"

**Now:** Local half v0.3.208; split half v0.3.234 (`pipeline::split_prompt_cache`,
`docs/plans/split_prompt_cache.md`); routing to the holder this node knows of v0.3.235. 2026-12-19/20: a split of a
recurrent-state model (Qwen 3.5) now saves at the last 64-token block short of the end
(`model_worker::split_save_point`; rig turn 2 2.07 s against 21.5 s read from 0), a too-short turn answers the blocks
it still holds (`chain_blocks_held`), and a guesser's rows are kept across the save point
(`executor::Capture::joined`; live node first word 1.9-2.6 s against 14.4 s). A peer on v0.3.355 skips its own save
while its rows are asked, so the resume there starts once peers update. Open: a peer's cache THIS node did not fill is
invisible; caches expire at the 10-minute KV idle; a CPU requester's long prompt is not priced against a GPU peer's
rate (`faster_than_local.md` § 3.1). Accepted limits: a resumed request gives up mid-reply replay; images,
pre-embedded input and tensor-parallel groups run whole; beliefs start empty after a restart.

**Next:** Field-check the live 27B (TH -> AU -> TH) once its peers run the 12-19/20 build; then gossip prefix digests
(credit only with `cross_node_prefix_trust_min` and `share_prefix_cache_with_peers`, default off) and a RAM/disk tier
for caches past the idle expiry.

**Keep:**
- A/B `SWARMLLM_SPLIT_RECURRENT_SAVE=0`, `SWARMLLM_SPLIT_HELD_ANSWER=0`; rig `split_rig.sh splitcache` (`TURNS=6`,
  `SPARE=1 WARM_SPARE=1`).
- Dropped 12-19: a range INSIDE the stored one (written in full with feature bit 61, dropped unmeasured; patch
  `~/swarmllm-gate/n1219/inside_range_dropped.patch`); what would help is not moving the cut, a range sized for the
  conversation's growth.
- Prior art: vLLM hybrid prefix caching (Mamba state on the block grid), SGLang `MambaRadixCache`, llama.cpp
  checkpoints; Petals pins a session's chain.

#### #171 — The prompt pass through a split runs one stage at a time
`P2` · perf-split · **PARTIAL** — 2026-08-24, released in v0.3.234 for the splits this node leads · absorbs archive § "Speeding up inference BETWEEN nodes" idea 2 (prefill microbatching); history: archive § "The pipeline is idle (N-1)/N of the time during the phase that dominates a long request"

**Built 2026-10-10, released in v0.3.234 (`pipeline::prompt_chunks`, `docs/plans/pipelined_prompt_pass.md`):** a prompt
pass of two or more 512-position pieces is read in pieces, every segment at once, where no
machine appears twice and either the pass keeps its prompt for #10 (it is never chained, so the
relay through this node is already its cost — three- and four-peer splits included) or this node
is on every boundary between segments; `LayerForward::prompt_span`
(`0x0E`, `features::PROMPT_CHUNKS`, bit 21) tells the worker to start the pass at the first piece
— admitted for the WHOLE span — and continue it at the rest. Measured on Llama-3.2-3B, A layers
0-12 / B 12-28, each node pinned to half of this 8-core machine (`split_rig.sh splitcache`,
`CPUS_A/B`), a 2,274-token pass: 71.3 / 69.6 s whole, 58.2 / 57.0 s in pieces (1.22×); split
three ways, A 0-12 / B 12-21 / C 21-28 (`SHARDS_C`, a boundary between two peers): 76.8 / 70.1 s
whole, 46.5 / 47.0 s in pieces (1.49-1.65×); replies byte-identical in all eight arms. One box understates it: the two
nodes share one memory bus, and B's pieces took
13.3 → 4.5 s once A had finished its part; on two machines the pass approaches B's own time.
What is left: (a) pieces CHAINED across a boundary between two peers — each hop handing its
piece on (the "compute each chunk on arrival" form below) — for the pass that does not keep its
prompt (today it is chained whole there, since relaying every piece through a far coordinator
could cost more than it saves; a kept pass relays either way and reads in pieces); (b) a speed
sample per piece (none is recorded — a piece's wait includes the one queued before it); (c) a
measurement on two real machines.

**2026-12-20: a chain that starts and finishes HERE reads in pieces too.** #635 made the 27B's plan TH→AU→TH,
and "no machine twice" kept that pass whole: 21.0-21.5 s to the first word for ~2,050 tokens — this node's 21
layers (7 of them on the processor, the card's room) 5-10 s, then AU 9.5 s (7.1 s of it the link: 11 MB each way
at ~3 MB/s, 125 ms), then the last two layers here. The rule is now "no PEER twice": this node's segments of one
request take their turns on its worker (`drive_local`'s `local_turn`), so no two forwards of the request are out
at once there (gotcha #180), and the far peer's link and work overlap both ends. **Measured** (one CUDA build on
the live node, `SWARMLLM_PROMPT_CHUNKS=0` the control, ABBA, a fresh node and conversation an arm, 2,061
tokens, `~/swarmllm-gate/n1220/ends/ab1`): 4 pieces, first word **16.9 / 17.4 s against 21.2 / 21.0 s**
whole (−19%), replies word for word the same. What is left on this route is this node's processor share and
the link, read in turn inside each piece.

**More pieces out to a far peer — built and DROPPED after measuring (2026-12-20).** With two out, the 27B's
AU answered its first piece in 2.4 s of which it worked 0.63 s, so a window sized as that round trip over the
peer's work (a bandwidth-delay product counted in pieces, between 2 and 6) looked like it would keep the link
busy. Measured (`~/swarmllm-gate/n1220/ends/ab2`, one CUDA build, `SWARMLLM_PROMPT_PIECE_WINDOW=2` the
control, ABBA; the plan that hour was TH→AU→IT): first word **20.4 / 19.2 s against 17.2 / 16.9 s** with two
out, the pass 17.3 / 18.2 s against 16.2 / 15.9 s. The round trip was SENDING time, not distance: a 2.8 MB
piece at ~3 MB/s against a 125 ms ping, so the link's bandwidth-delay product is a sixth of a piece and two
already cover it. More pieces out only shared this node's uplink between them, and the piece the next segment
waits for arrived later. Prior art read: TCP's window, llama.cpp's `LLAMA_SCHED_MAX_COPIES` (4, one machine's
cards). What binds a link-bound pass is the BYTES through this node's link: a kept pass is relayed here at
every boundary (33 MB for 2,061 tokens on TH→AU→IT where a chain would cross this link with 11). Fewer bytes
without loss is ~9% at most (`faster_than_local.md` § 7.4), and a forward sealed for its peer (encryption is
on by default) is sealed BEFORE the codec's zstd, which cannot shrink ciphertext — the answers, not sealed
there, keep theirs: ~1 MB of the 22 MB such a pass moves, not worth a wire change on its own.

During the prompt pass — 94% of a long request's cost — only one machine of N works at a
time, so the ceiling is ~2-2.8× on long prompts. *(The original design — compute each chunk
on arrival instead of reassembling the whole forward, behind a feature bit — is what shipped in
v0.3.234 (`features::PROMPT_CHUNKS`, above); only (a)-(c) remain.)* This is also step 3 of `split_speculation.md`
(pipelined
prompt pass) and an item of `wan_parallel.md`.

#### #149 — Split speculation's continuous stream ships on by default; four refinements remain
`P3` · perf-split · **PARTIAL** — 2026-09-30 · history: archive row #149; design: `split_speculation.md` § 4b

On by default since v0.3.216 (`SWARMLLM_SPEC_STREAM=0` keeps the rounds): +20-57% over rounds
on a real link with a processor peer. Open: (a) a window sized from acceptance × round trip
(W stays 3; W=6 read −7% / +5% / +18%) — and, from #152's boomerang rig, whether to stream at
all: with a slow far node (~250 ms a check) at a 24 ms round trip the stream was only level with
rounds (+2% prose, −5% code), against +12% / +32% at 270 ms, so the round trip's share of a
check is the input; (b) cancelling a stale chunk the far node has already
STARTED — only unstarted ones are skipped, and two forwards of one request at a worker cross
their replies (gotcha #180), so it needs the worker's cancel path. Narrowed 2026-10-26: where the
far node walks the checks, an unstarted chunk stood on its OWN refused walk is skipped there at
once, without waiting a round trip for the restart (`forward_streams` `StoodOnARefusal`; the 70B
computed 10 of 29 decode checks stale). Left: a started chunk, and a wrong look-ahead, which the
tail is not sent. And from (a), 2026-10-26 (`faster_than_local.md` § 8.6): the width was not the
lever (4-5 guesses +1-3% over 3 on the 7B TH↔AU), the drafter's confidence floor was — a chunk it
cut short held the stream a round trip; the stream now drafts with no floor and sends every chunk
at full width (+18% at 400 tokens, +12% at 160). On the 70B, against an AU without the tail skip,
it was level on two prompts and 10% slower on the one with the most holds; measured again
2026-10-27 with AU on v0.3.257 it is 9% FASTER there (lighthouse 1.09 · 1.13 vs 0.99 · 1.05 tok/s,
`held` 0 vs 28) and level on the other two, so the floor does not come back (`faster_than_local.md`
§ 8.6); (c) the drafter's near
layers as the verify input where the head segment is the coordinator's own; (d) mid-reply
failover is #167. The TH↔BE two-CARD case was never measured — #151 now makes a same-build
card split possible. A same-finetune drafter is NOT better here (coder 0.5B lost to the
general 0.5B even on code); the tie-break to the general model stays.

#### #148 — A split still pays ~3.6-5.3 ms per token after each segment's forward, and two chats through a split are never batched
`P3` · perf-split · **PARTIAL** — 2026-09-29 · history: archive row #148 and § "A split on a fast link (#148, 2026-09-29)"

The main cause (the batch scheduler holding every lone decode forward 5 ms) shipped in
v0.3.213 — a 0 ms split went from 54% to ~80% of local. Both remaining items need TWO real
machines (the rig's shared card hides interleaving): (1) what each segment spends after its
forward (the card finishing, the hidden state to the host, Q8 encode, tail sampling over a
152k vocabulary); (2) whether two concurrent chats through a split interleave usefully —
measure unbatched aggregate against forced batching before changing anything. A local
segment still ends the chain when the requester holds the tail (the delegated split #143
covers only requesters holding nothing).

#### #134 — Split decode: draft trees wait for their drafter, and the drafter is chosen by size, not by its device (the pipelined prompt pass is #171)
`P3` · perf-split · **PARTIAL** — 2026-10-22 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #134; archive row #134, § Closed 2026-10-22 ((c)); plan: `split_speculation.md`, `large_model_splits.md` § "Draft trees"

**Now:** Shipped: guessing ahead on by default (v0.3.213), the continuous stream (v0.3.216), draft trees (v0.3.246;
default only where every segment AND the drafter run whole on a card and the farthest peer segment is a measured >=
300 ms), the flow (v0.3.248: default from 120 ms since 2026-11-06, #411), copied runs (code edit 23-24 to 42-47
tok/s), a guard on thin uplinks (`FlowGuard`), a split with no drafter fetches one (<= 2 GiB), and many card-side tree
costs (tree kernel, tiled attention, flash context, heads-first QKV). Real link TH-AU, 7B, ~430 ms, 400 tokens: flow
14.3-14.6 tok/s against tree rounds 11.6 and the chain stream 6.8; below 300 ms the flow beat the stream 1.15-1.26x on
prose, 0.97x on code (126-133 ms).

**Next:** Choose the drafter by expected tokens per ms on ITS device once the per-pair acceptance is measured
(`dsd_controller` keeps it): the largest is chosen whatever it runs on. Leviathan estimate at a 400 ms round: on a
processor the 0.5B beats the 1.7B by 7%, on a card the 1.7B wins by 24%.

**Keep:**
- Left: the flow on a PROCESSOR (unmeasured) and on code with coder drafters; a drafter call as one graph with rows
  chosen on the card (SGLang EAGLE); misses (16-24 a reply, each ~a round trip); the flow sends ~25 rows a token (4x
  the far peer's work); a copy source beyond this conversation (SuffixDecoding).
- Left: a fetched drafter refused for memory at request time does not lead to a smaller one; no HuggingFace lookup for
  a family the swarm holds no small model of; the real-link run of the drafter fetch on a CUDA build is owed (gotcha
  #849).
- Do not run the drafter beside the head's layers on one card: two processes time-slice it (gotcha #759).
  Same-model-at-fewer-bits drafters decided against (#144).
- A/B: `SWARMLLM_TREE_REGROW=fixed`. Evidence: `docs/invariants/scheduling.md` § "A split checks a tree of guesses",
  "A tree that flows".

#### #275 — A target already loaded keeps its layers, so the drafter's room appears only at its next cold load
`P3` · perf-split · **PARTIAL** — 2026-10-22 · history: § Closed 2026-10-14 (#275's first half), 2026-10-15 (the reply's charge; judged beside the plan), 2026-10-22 ((4), card plans)

Shipped: the drafter is asked before it is chosen, beside the layers the plan loads here; a
split leaves it room where the peers offer enough; that room is the reply's own cache, not
4,096 positions (`docs/invariants/scheduling.md` § "A split leaves room for the model that
guesses for it"); on a card, on the card (#275 (4), closed 2026-10-22). Left: (3) a target
worker already holding more layers keeps them; the room appears from its next cold load. The
room is sized for the drafter `engine_drafter::chosen` picks: the largest model, then of its
copies the one whose guess reads the fewest bytes, so a 0.5B's Q8_0 copy over its fp16. As
guessers on a card (2026-10-23, real link) the two missed alike and the Q8_0 ran +10-14%; the 1.5B
Q8_0 beat both (#134).

#### #145 — One reply uses one row of a ring pass that could carry dozens
`P3` · perf-split · **OPEN** — 2026-09-28 · history: archive row #145; plan: `docs/plans/wan_parallel.md`

Every machine in a split idles ~99% of each pass. The plan — "parallelise the reply, not the
token", within the rule that nobody holds a whole model — has its first step done (the
continuous stream, v0.3.216) and #143 done (v0.3.221). Next in its order: multi-token-prediction
heads at the last stage (Qwen 3.5 runs since v0.3.229, guesses with its own n-gram since v0.3.253 and with its head on
one computer since #425 — its draft steps touch no recurrent state; GLM-4.5+ is
unsupported), a stage batching forwards of several streams into one
visit, multi-block attention for workers sharing a cache, outline-then-expand with a
classifier router. Research-grade; the largest multiplier on the list
(`wan_parallel.md` § 6 has the projection). Prior art read 2026-10-20 (github.com/JustVugg/colibri,
a single-machine MoE engine with MTP drafting; its docs, not reproduced here): an MTP head cut to
int4 collapsed to 0-4% acceptance and is shipped at int8 (its `docs/tuning.md`) — a head we load
keeps at least Q8 — and drafting ran at half the speed of plain decoding on GLM-5.2 because the
checked rows pulled in extra experts (its `docs/experiments/glm52-4xa6000-2026-08-02.md` § 9), the
cost #318's step (5) prices.

#### #182 — SWARM-SPEC Layer 3 (conversation prefetch) is observation-only code in the request path
`P3` · perf-split · **OPEN** — since R136 · history: archive § "R136: SWARM-SPEC — proposal…" → "Layer 3 — Conversation-level: predictive prefetch (NOVEL)"

`inference/prefetch.rs` (predictor and learner) and a router decision block exist, but the
dispatch only logs "prefetch would fire — observability-only (K-layer compute deferred)" and
emits an activity event; `prefetch_enabled` defaults false. No K-layer compute, no gossip
warming, no placement precompute — a stub, against the "no stubs" rule. **Decision: delete**
`prefetch.rs`, the router block, its admin/websocket metrics and config keys, unless a
benchmark harness first shows a TTFT win for the idle-time K-layer seeding. (Its learner's
per-session response histories are a candidate input for #3 — keep that in mind when
deleting.)

#### #337 — A copied run looks only in this conversation, so an agent's first replies copy little
`P2` · perf-split · **OPEN** (the flow and the rounds done 2026-10-24, one computer 2026-11-01; residual below) · history: `docs/plans/faster_than_local.md` § 7.6

A copied run (`ngram_lookup::copied_run`, read by the flow's `copy_ahead`, the n-gram loop and local
prompt lookup) searches the prompt and the reply so far. An agent's opening calls repeat its EARLIER
sessions, which no lookup sees. Measured offline (§ 7.6): a store of earlier replies takes the share
of reply tokens a copy predicts on a session's first three replies from 28% to 60% (SWE-agent), and
over whole sessions from 64.6% to 73.3% at 256K tokens a model.

**Done for the flow (2026-10-24)** — `inference::owner_replies`, read by `dsd_flow::copy_ahead` where
the conversation has no match, written with the flow's reply at its end:
- **Only the owner's.** `OwnerReplies::for_the_owner` is the one way in. It needs
  `InferenceRequest::requested_by == Owner` (a new local field, REQUIRED in `::local`, never read off
  the wire; `api::requested_by` sets it where the key was presented and no `x-swarm-forwarded`) AND
  `worker_requester` (a split led here for another node is the swarm's). Reason: a store's matches
  show in the reply's speed (REST's datastore leaked at over 25 tokens a second, 2411.01076).
- **A peer is never shown a copy of text it has not seen.** A flow's copied rows are SENT, so each kept
  reply carries the peers that served it. A run is copied from it only where every peer of the split
  is among them. The reply's last token is not kept, because only the tail is sure to have seen it.
  A run goes to a peer as TOKEN IDS (this node runs none of the first layers) only from a reply
  that peer was sent as ids, never from one it was sent as hidden states.
- Memory only (256K tokens and 4,096 replies a model, 4 models), never saved, shared or announced.
  In a pool every device shares the key: a pool member asking this node directly is its owner.
- llama.cpp's LAX vote over the last 32 hits (−24% of the store's rows for 0.2 points). #338's cut
  saved no rows on the store and cost 0.5 points (`combo.py`), so the run is today's.
  A/B `SWARMLLM_FLOW_COPY_STORE=0`.

**Done for the rounds (2026-10-24)** — the three daemon loops (the n-gram loop, DSD's rounds, the
draft-model loop) read it at their one choke point, `speculative::ngram_lookup_drafts` (a REQUIRED
`earlier` argument). `owner_replies::Exposure` names peers AND which of them get ids, and each path
names both for a guess it SENDS (more is safe) and the reply it KEEPS (fewer is safe): the rounds
send ids to the tail (`draft_tokens`) and, chained, through every hop of the run ending there
(`verify_onward`), so a chained check through a middle peer copies nothing, and only a tail that
walks knows the reply as ids; read from the LIVE segments each round, and a
reply whose peers changed (failover) is not kept (`PipelineExecutor::exposure_of_a_check`).

**Residual**:
- The chain stream (`dsd_stream`) neither reads nor keeps the store — on the rig a reply's first
  answer ran it (the drafter not yet on the card), so the next had nothing to copy.
- ~~The worker's local prompt lookup~~ **Done 2026-11-01**: a model process keeps its own store
  (`OwnerReplies::in_this_process`), read by `LocalSpec` where the conversation has no match and kept
  by both generate paths (the one-at-a-time loop, a batched slot's finish) — so the ids are there at
  the write point and nothing crosses the pipe. Reached only where the daemon found the owner asked:
  `IpcGenerate::reads_owner_replies` ← `owner_replies::the_owner_asked(requested_by, requester)`, the
  predicate `for_the_owner` now asks too, with `requested_by` a REQUIRED argument of
  `ModelProcessPool::generate` threaded from both chat APIs' fast paths (a pool member's forward
  reaches the pool as `Requester::Owner` but `NotTheOwner`; a peer's hand-off is neither). Shown to no
  peer (`Exposure::here`), so never copied towards one. TinyLlama on the processor, the same question
  asked again as a new conversation: 45 of the reply's 96 tokens kept from guesses in 53 rounds →
  74 in 24 (8 lookups answered from the first reply), the reply identical
  (`the_owner_asked_again_is_guessed_from_the_first_reply`). **Left of it**: the model process's store
  is not the daemon's — a local reply does not copy from a split's replies (a split's never from a
  local one: shown to nobody, `Exposure::covers`) — and goes with the process when it is retired.
  **Unmeasured on a card**: on a whole model split between the card and the processor a store hit
  takes the round before the card's own guesses (`card_due` needs `found` empty — the precedence a
  copy from the conversation already has), and the store answers a bigram seen twice; whether a
  weak store copy should yield to a card guess at alpha ~0.78 wants the 14B card split, A/B
  `SWARMLLM_FLOW_COPY_STORE=0`, on a card boot (review of `bcf3127a`, 2026-11-01).
- A requester guessing for the head that leads its split (`requester_guesses`) does not read it.
- Field measurement on an agent's replayed session (the rig measures the mechanism, below).

#### #433 — A 70B split's first token grows with the conversation: 6.9 → 16.5 s over five turns
`P2` · perf-split · **PARTIAL** (one cause fixed; the field's own cause undetermined) — 2026-11-11 · history: #10 (a split's stored prompt), field report 2026-11-08

**Fixed 2026-11-12 (v0.3.282 review):** the decode step that waits for the copy now made after the answer was
read as a warm step and priced the peer's decode at 3-9× its step; it is a cold sample now
(`SharedState::note_prompt_copy_promised`; Karn's algorithm, RFC 6298 § 3). **Residuals (P3):** (a) "warm" is a
TTL since the last forward, not "the worker is resident" — the first piece after an unload inside the TTL is timed
as warm and carries a load; reading residency from the worker's own answer would end it. (b) segment 0's
whole-pass positions come off the peer's answer (`positions_borne_out` checks them against the width), where the
coordinator's own id count is exact — the pieces path already uses its own cut.

A tester's 70B, split over two computers by their harness (v0.3.278): 6/6 replies at 2.6 tok/s, the first token
56 s cold, then 6.9, 7.4, 9.8, 13.1, 16.5 s as the conversation grew. A segment that kept the conversation's opening
(#10) reads only each turn's new tokens, so the first token should stay roughly flat. The report carries no
per-turn logs, prompt sizes or placements, so its cause cannot be read from it.

**Reproduced 2026-11-11** (`split_rig.sh splitcache TURNS=5`, Llama-3.2-3B, A shard 0, B the rest, both on the
processor): every turn resumed from all the whole blocks the turn before stored, B hit each time, no miss — the
cache works on this shape. **One cost on the first token, fixed the same day**: each segment copied the WHOLE
conversation into its store before answering the prompt pass (B: 450-475 MB, 150-580 ms), the copies of a chain in
series. The store is now planned there and copied once the answer is sent (`PrefixCache::plan_chain_insert` /
`finish_chain_insert`; A/B `SWARMLLM_SPLIT_PROMPT_SAVE=before-answer`): the prompt pass −22%, −11%, −9% on turns
2, 4, 5 (ABBA, one binary), equal on turn 3, which stores nothing — the control. The copy delays the next forward
instead; replies identical. Table: `docs/invariants/memory.md` § "A split's stored prompt lives in the worker's
prefix cache". Prior art: llama.cpp's server saves a slot's prompt at slot reuse; vLLM and SGLang copy nothing.

**Left**:
1. **The field's cause.** Each candidate leaves its own line on the nodes (`docs/DIAGNOSTICS.md`, "a LATER turn
   of a conversation slow through a SPLIT"): (a) the store cut short by memory — `snapshot cut to the room beside
   the live cache` / `cut to the host memory the machine can spare` on a segment's node, after which every turn
   re-reads past the cut, a cost that grows with the conversation; (b) the plan's split points moving between
   turns — an opening is held for exactly its range (`held_openings`), so a moved boundary reads from 0; (c) a
   miss — `Prompt cache miss` on the coordinator. Ask for the next report's node logs of both computers.
2. **The restore copy** (`hydrate_request_from_snapshot`, 110-180 ms per 450 MB on the rig) is still before the
   forward, in every segment. Removing it means the stored blocks ARE the live cache's (vLLM's paged blocks,
   SGLang's radix tree, referenced, never copied) — a redesign of `LayerKv`.
3. **The reply is kept — BUILT 2026-12-15** (both paths; A/B `SWARMLLM_KEEP_REPLY=0`). A turn stored only its
   prompt, so the next read the previous reply again with its own question. One computer: the save after a reply
   keeps `prompt ++ reply[..n-1]` (`model_worker::opening_after_the_reply`); rig (qwen2.5-0.5b, 3 turns) — turn 2
   resumed at 163 = 101 + 63 − 1, turn 3 at 302 = 183 + 120 − 1, against 101 and 183 with it off; turn 3 0.34 s
   against 0.55 s. A split: the coordinator sends `KeepReply` (feature `KEEPS_REPLY`) in place of the cancel,
   each segment stores the chain only as far as its last forward began (`KvCacheStore::known_conversation`) and
   answers `ReplyKept`, which the coordinator believes as it believes a prompt pass's answer. Prior art and the
   design as built: `docs/invariants/network.md` § "A finished reply is kept with its prompt". Rig (`split_rig.sh
   splitcache TURNS=5 REPLIES=real MAX_TOKENS=96`, Llama-3.2-3B A [0] → B [1-3] on the processor, each arm in its own
   namespaces): turns 3-5 resumed 64 / 128 / 128 positions past the prompt (control: 0), both segments kept 4 replies,
   turns 2-5 6.4 / 6.9 / 7.2 / 7.3 s against 6.5 / 7.8 / 9.1 / 9.2 s, all five replies identical. The 11-12 design's
   "the release waits for the keep's answer" proved unneeded: the keep is SENT first on the same ordered stream.
4. ~~**A chain entry on a segment is not bound to the coordinator that stored it**~~ **FIXED on main 2026-12-15**
   (security review 2026-12-15, pre-existing since #10). A segment of coordinator A's plan saw A's keys (every
   `PromptCacheHint`, and `KeepReply`) and could later present them through a segment S shared with A: resume from
   A's prompt, or overwrite A's entry with its own rows. Now S keeps a peer's keys as `H(sender ‖ key)`
   (`split_prompt_cache::bind_keys_to_sender`), the sender being the computer the CONNECTION proves — sound because a
   kept pass is never chained — and a keep is honoured only from the recorded coordinator. Not the entry-owner
   design first written here: it needed the owner carried over IPC; the binding needs nothing on the wire or in the
   worker. The first cut bound to the NAMED coordinator and a Mythos review showed it forgeable; the same review
   closed two #512 doors (a hand-off originator ending another's conversation; a hand-off under its id). Evidence:
   `docs/invariants/network.md` § "A split keeps its conversation's prompt between turns".

#### #448 — A long prompt read by a split's later machines lost the earlier segments' caches at 10 minutes
`P3` · perf-split · **PARTIAL** (cause fixed 2026-11-12; two residuals, one minor) — 2026-11-12 · P2 → P3 2026-12-21 (re-ranked) · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #448; #430, #235

**Now:** Seen: Gemma 4 31B, 4,306-token prompt over four machines: this node's [0,1) cache was swept at the 600 s TTL
while the peers read, the first step was refused, the re-plan failed again, 28 min no reply. Fixed in v0.3.284
(published 2026-11-13), no wire change: a cache whose prompt pass ran here is held to `kv_cache::PROMPT_PASS_HOLD`; a
peer's question about a prompt leaves out what that request already holds; the daemon's idle unload waits for a pass's
first step. Built the same day and verified on a rig: a pass whose sender or coordinator left the swarm is released
after `PASS_PARTY_GONE_AFTER` (300 s) (#448 (d)).

**Next:** Nothing scheduled; take a residual only if seen.

**Keep:**
- Left (a): under memory pressure a cache silent for 120 s is still released for a live prompt, and a reclaim for
  another model's memory may retire a segment silent past 120 s (by design, #235).
- Left (c): a re-plan that moves a request to OTHER layers on the same peer leaves the earlier attempt's cache under
  the same id until the request ends or the TTL sweeps it.
- Left (LOW): a cancel arriving while a cold model loads can be followed by the pass's `note_forward_sent`, re-arming
  the hold (now bounded by (d)).
- A/B `SWARMLLM_PROMPT_PASS_HOLD=0`. Prior art: Petals `step_timeout`/`session_timeout`; vLLM keeps a running
  request's blocks until finish/abort; Chubby/etcd/Kubernetes node-lease heartbeats.

#### #530 — A recurrent model's flow asks for more room than a tight split has, and fails instead of fitting it
`P2` · perf-split · **NARROWED — rows half fixed (12-01), states half built (12-02, v0.3.325), pace choice and far flow out-of-memory refusal released in v0.3.326; the field check on a far card is open** — 2026-12-02 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #530; #529, `docs/plans/faster_than_local.md` § 17, `docs/plans/recurrent_flow.md` § "Stage 5 as measured"

**Now:** Shipped: a refusal for room halves the run's live rows (`dsd_flow::note_flow_refused_for_room`, 12-01); a
recurrent flow starts at 32 live rows (#535); a part with processor layers reserves its flows' room at load
(`KvPrice::flow_room`, 12-02: AU +2 processor layers, 1 of 2 flows completed); each reply's pace is kept per run and
the loop takes the run's replies while it wrote faster (`dsd_flow::the_loop_takes_this_reply`, 2.1-3.8x on the last
three replies); a flow step the card ran out of memory for is refused for room, the worker not recycled. Built 12-03,
verified on the processor only: the rollback copy is taken AFTER the walk (`SsmState::advance_walk`). Field 12-03 (AU
on .326) still refused ("339 MB in use, budget 346, step asked 43 MB"); 12-04: the natural route (here 0-21 + 63-64,
AU 21-63) starts and finishes here and does not flow, so no flow ran.

**Next:** Read the next far-end flow refusal when a natural route ends on a far card again (and verify
rollback-after-walk on AU's card); the far card's out-of-memory itself was pool fragmentation (#367), not the flow's
rows or states.

**Keep:**
- On this pair the recurrent 27B's flow never beat the n-gram loop (flow 2.0-2.6 tok/s vs loop 3.7-6.3; with the block
  drafter 9.3 on code). The block drafter's attach STAYS; reserving the flow's room against it was NOT built.
- Dropped 12-01: charging flow room at load everywhere (replies 27.7-32.3 s vs 13.9-15.8 s). Rejected: no rollback
  copy at all.
- Left: the head part's flow room is reserved by nothing (a block or guest drafter takes it); the cut never widens
  back (`ROOM_CUT_KEPT_FOR` 20 min; TCP-style additive increase if a live run shows it); a newcomer's third reply on a
  Qwen 3.5 split takes the loop once "to measure it" (P3: successive-elimination bound; `PACES_KEPT_FOR` 160 min).
- A/B `SWARMLLM_FLOW_ROOM_CUT=0`, `SWARMLLM_FLOW_ROOM_AT_LOAD=0`, `SWARMLLM_FLOW_BY_PACE=0`,
  `SWARMLLM_FLOW_ROLLBACK=before-walk`, `SWARMLLM_FLOW_OUT_OF_MEMORY=fatal`, `SWARMLLM_FLOW_LIVE`.

### Model families and platforms

#### #537 — A full computer is planned card runs on room its prune would not make for them, and each lapses after 20 minutes
`P3` · placement · **PARTIAL** (a model nobody asks for: FIXED 2026-12-02, released in v0.3.325; a model asked for a little: OPEN) — 2026-12-02 · history: #506 (card runs; its residual (6)), #534 (placed parts trade only for a model asked for more), #400 (`spare_mb`)

**Seen** on this node (100 GB budget, 102 GB held, 96 parts pinned): its own card runs of six models lapsed together
at 21:15:41Z 12-01, 28 min after main started ("a card planned a run of this model has fetched none of it — planning the
card ranges without it for a while": Qwen3-14B, Gemma 4 26B-A4B, Qwen3.8-27B, Qwen3-30B-A3B, Qwen3.5 9B, Gemma 4 12B).
**Not new**: v0.3.323 lapsed four at once at 09:51Z and 11:41-11:50Z 12-01, and on earlier days, each ~20-30 min into
a run of the node. Nothing is fetched or given back, so it costs plan churn, not bytes: the other cards are planned
around this one "for a while", then it is planned again.

**Fixed for a model nobody asks for (2026-12-02)**: such a run takes FREE room only (`coverage::RoomTaken::FreeOnly`,
a REQUIRED argument of `room_to_fetch_bytes`, chosen with the follows bit from one `asked_for`). Prune gives a placed
copy or a model held whole to a part of a model asked for MORE, so no such room was ever this run's. The sketch's
second advertised figure was not built: it reads which copies are placed here, and a near chain's part follows this
owner's own requests, which the advertised room must never tell (#389 (a)). Free room needs no wire change and reads
nothing new. Prior art: Kubernetes' non-preempting priority (KEP-902) places a pod that may evict nothing only where a
node has free room. Test `a_full_computer_is_planned_no_run_of_a_model_nobody_asks_for`. **Field, v0.3.324**: the
same six runs lapsed at 03:23:39Z 12-02, 23 min after the 03:00Z deploy. Five of the six models had no demand in any
region, so this covers them. Qwen3.8-27B had some (AU 0.15). Prune: 102,172 MB held against 100,000, "would give back
for a part asked for more: 2703 MB"; the 30B-A3B's own ask at 03:03:59Z found `candidates=0`.

**Left: a model asked for a little.** Its run is still planned on `room_mb`, room judged for a demand above any. Prune
judges the run's ask at the model's own demand, and gives no placed copy or model held whole of a model asked for as
much. Only the two ends of that scale can be advertised without telling what this owner runs: "for any demand" (today's
`spare_mb`, nothing is asked for more than it) and "for no demand" (everything is). A figure at the model's own demand
reads each held model's demand, this owner's requests among it. Next: measure how often an asked-for run lapses once
by-use runs no longer do (`has fetched none of it` lines against the plan's asked models). If it still churns, plan an
asked-for model whose demand is below every model held here on free room too, where the planner reads demand anyway.
**Field read, v0.3.325 on this node (2026-12-02 10:33-11:30Z, storage full)**: 3 lapse lines against .324's 6, all
for ASKED models (the 30B-A3B on two machines at 10:57Z, the 27B at 11:02Z); the four by-use models planned here at
10:36Z (Qwen3-14B, Gemma 4 12B and 26B-A4B, Qwen3.5 9B) lapsed none in 58 min — the by-use half holds; the residual
is these asked models' lapses.

**Why**: a run is planned only where its lacking parts fit `Card::disk_bytes` (`compute_card_ranges`), which reads the
machine's ADVERTISED `StorageRoom::room_mb` — free plus `spare_mb`, and `spare_mb` is judged against
`RoomAsk::advertised`, "a demand above any" (`prune::spare_for_any_room`). The run's real ask is judged against its own
model's demand: a placed part of a model nobody asks for now may not take another placed part's room (#534), and prune
answered the night's one ask "the copies that may go for it would not make all of it" (1,017 of 2,686 MB). Two readings
of one room — the planner's and prune's — the shape of #533.

**Fix sketch** (2026-12-02, superseded by the fix above for its by-use half): plan a by-use run (a model nobody asks
for now, `follows_bit == CARD_RANGES_BY_USE`) on the
room prune would make for THAT ask — locally `prune` can answer it exactly; for a peer the advertisement needs a second
figure (`spare_for_placed_mb`, `#[serde(default)]`, the room a placed part of an un-asked model gets) — and keep
`room_mb` for a model people ask for. Test: a full node with only placed copies to give is planned no by-use run it
lacks parts of (red today). Prior art: Kubernetes' scheduler fits a pod against a node's Allocatable less what is
already requested — the one figure the kubelet admits by; Ceph's CRUSH weight is the one capacity both placement and
backfill read.

#### #404 — IQ/TQ quantizations: every IQ type, NVFP4, Q2_0, PQ2_0 and PTQ1_0 run; llama.cpp's own ternary ones do not
`P3` · models · **PARTIAL** — 2026-11-04 · field report 2026-11-03 (the model browser recommended an IQ2_XS inside a repo folder)

**The search half is done (2026-11-04)**: `model::huggingface::cannot_host` reads a file's NAME and the
search recommends only a file it passes (`admin_hf::search::recommended_file`), marks the rest
(`cannot_host` per variant; `swarm_cta_status: "cannot_host"` when none passes) and the daily popular
pick shares it. The browser shows why per file and offers nothing for such a repo. A family this
build has no loader for is said too (`family_unsupported`: `gguf.architecture` from the same
file-list reply, `ModelArch::is_supported`; the reporter's model was `qwen4exp`, #390 (4)). The
"Trending this week" strip lists only what a computer here can take since 2026-12-24 (#732). The
header probe is still the real check (#394: a K-quant name can hide IQ4_NL tensors). **Since the
same day's .271 report**: a vision projector (`mmproj`), a multi-token-prediction head (`mtp-`) or, since
2026-12-27, a guessing helper (`dflash-`, `eagle3-`, `dspark-`), an `imatrix` or a LoRA patch is never listed, recommended or offered as the model — `model::huggingface::is_the_model_file`, the one
rule the search's file list (`search::model_files`), the trending size and the daily pick all ask
(two had their own words for it and the search had none) — and a family this build cannot load
offers no file and fits nowhere here (`admin_hf::search::offered_here`: it said `fits_vram: true` and
recommended a file, and a row the swarm runs read "Runs locally" in the browser). **Left**:
1. **IQ/TQ types in the vendored candle.** **IQ4_NL and IQ4_XS run on the processor since 2026-11-04 and on a card since
   2026-12-27**, scores llama.cpp's on both, 116-183 tokens a second for a 3B on an 8 GB laptop card where the processor writes
   19-24 → `docs/invariants/inference.md` § "IQ4_NL and IQ4_XS". **Left**:
   (a) **an IQ4 prompt on the processor** takes 3 times a Q4_K_M's (23-34 s against 8-12 s for the same documents, Llama 3.2 3B,
   2026-12-27): no repacked kernel. llama.cpp repacks IQ4_NL (`repack.cpp`, 8x8 for AVX2, 4x4 for ARM), not IQ4_XS, so look there first;
   (b) **TQ1_0, TQ2_0 and Q1_0** (ids 34, 35, 41: `split::UNREADABLE_GGML_TYPES`, the one list). No popular upload carries them (the headers
   of the most downloaded models, 2026-12-31); the popular ternary models have formats of their own, PQ2_0 and PTQ1_0 (ids 142, 143), read
   since 2027-01-02 (#837). The eight below four bits and NVFP4 run since 2027-01-01 → `docs/invariants/inference.md`
   § "The formats of three bits and less";
   (c) **unmeasured**: from how many rows a card's tile product pays for them (`mmq_fewest_rows_default` gives them a k-quant's line of 4);
   whether a repacked processor product pays (each unpacks its blocks once a call today; for the ternary weights on an ARM processor it
   does, 2.4-4.0 times, built 2027-01-02);
   (d) **a ternary prompt on a Mac's graphics** (nothing there reads these weights): worth building for a prompt, not for writing. PrismML's
   llama.cpp read a 27B's prompt at 79 tokens a second on an M3 Pro and 387 on an M5 Pro, about 2 trillion weights a second on the first where
   our processor kernel does 0.2-0.33 on an M1 (different chips: a hint only). One written word is bound by the memory there as here:
   68 GB/s caps an M1 at ~270 billion weights a second at two bits, and the processor does 137-195. Take the processor's own four rows
   interleaved at two bits, whole-number sums so the answers are its bits. Traps: a scale every 128 weights forbids one large product;
   activations narrowed to half precision overflowed (llama.cpp #26223). Prior art: PrismML's llama.cpp #452 and #504 (four rows a lane, a
   table for base 3), llama.cpp #35093 (TQ1_0 on Metal, bound by arithmetic), MLX's two-bit `quantized_matmul` (fields multiplied in place).
   Measure on a Mac that is no virtual machine.
Uploads in several files, and files in a repository folder, are taken since 2026-12-27
(`model::huggingface::several_files`; `docs/invariants/network.md` § "An upload in several files…"). Refused still, by name: a
folder's file whose own name has no quantisation (`Q8_0/model.gguf`: two builds would be one model id), and files numbered in
another way than llama.cpp's.

#### #788 — Qwen4 35B-A3B, the most downloaded open model: what is left of its speed
`P2` · models · speed · **PARTIAL — on for everyone since 2026-12-28, at any length; left: steps not captured on a card, pictures** — 2026-12-27 · found reading HuggingFace's download counts · related: #390, #228, #330

**Now:** `unsloth/Qwen4-35B-A3B-GGUF` alone had 45 million downloads in the last month, its variants as many again. Its architecture
`qwen4exp` (Qwen3.8-Flash-Next's too) is refused here. It is Qwen 3.5's hybrid with four additions, all in llama.cpp master's
`src/models/qwen4exp.cpp` (1,518 lines, read whole; header read off the real file, `~/swarmllm-gate/n1227/qwen4/head.txt`):
1. **Four residual streams** (`hyper_connection.count` 4, low rank 256) in place of layer norms. Before each half of a layer:
   RMS norm per stream × weight, `down_inject` [8192 → 256 + 4] ÷ 4, SiLU, `up` [256 → 8192], sigmoid gate × the normed streams, mean
   over the streams = the half's input; after it, each stream adds the output × 2·sigmoid(inject). The head has one more
   (`output_hc_*`), which is the output norm. What crosses a split is 4 × 2,048 values a token.
2. **The recurrent layers' output gate is a sigmoid**, not SiLU; Q|K|V|gate and beta|alpha are one matrix each (`attn_qkv_gate`,
   `ssm_beta_alpha`), as our own joining makes them.
3. **Sparse attention on every fourth layer** (`indexer.*`, blocks of `compress_ratios`, a budget of 2,048 positions): a conversation
   under the budget attends everything, so the first version may stop there and refuse longer ones by name.
4. **A table of word triples** (`per_layer_token_embd`: 160 M rows × 128, 11.5 GB at IQ4_NL; 16 rows a token, hashed from the last
   three tokens) read by ONE layer, the second. Read from disk as asked, never loaded: it is one part, wanted only where layer 1
   runs. That layer needs the tokens (as Gemma 4's E2B does) and keeps three positions of a causal convolution.
Also: a guess head (`nextn`, sparse attention too) and a DFlash of 240 MB beside it; uploads come in two files (`-00001-of-00002`,
the table in the second), taken as one since 2026-12-27; pre-tokenizer `qwen4` is known since 2026-12-27.

**Built 2026-12-27:** 1 and 2 above, and 3 as a limit of 2,048 positions: whole or cut anywhere, the numbers are llama.cpp master's
(worst cosine 0.999999 on four random files) → `docs/invariants/inference.md` § "Qwen4". Scores of the files WITH the table are kept in
`~/swarmllm-gate/n1227/qwen4/` (`t*.gguf`, `*.ref.f32`; the reference program is `../muse/dump_logits_master`).

**And 4, the same day:** the table is read from the disk row by row, its memory of the words before rides in layer 1's recurrent state, and a
split is cut behind that layer. llama.cpp's numbers again (1.000000 on 48 tokens), and a tiny file with its scores guards it in CI →
`docs/invariants/inference.md` § "Qwen4's table of word groups".

**And its upload**, two files of 24 and 12 GB (UD-Q4_K_M), is one model of 35 GB here (#404).

Its first part is 12 GB, 11.5 of them ONE tensor; since the same day a download that breaks goes on at the byte it ended at.

**And the card and a real file, the same day:** (d) and (e) are done. The 26.3 GB Q2_K stands as near llama.cpp as llama.cpp stands to itself, and
a node wrote 18-22 tok/s from it on an 8 GB laptop card with 16 GB of memory → `docs/invariants/inference.md` § "Qwen4".

**And the sparse index (f), 2026-12-28:** a conversation may be any length (`layers::KeyIndex`), checked on the real file at 3,229 tokens →
`docs/invariants/inference.md` § "Qwen4's attention chooses what it reads of a long text". `supported_list` has it.

**And a drafter, 2026-12-28:** RadixArk's DFlash 2 (240 MB) is pinned and reads what the attention layers read of the streams: 21-22 → 29-36 tokens a
second on code, 17-20 → 20-27 on prose, on the 8 GB laptop card → `docs/invariants/inference.md` § "Qwen4's drafter reads…".

**And the low-bit builds people take, 2027-01-02:** ISTA-DASLab's GSQ-RCO (8.9 million downloads a month) and its copies keep the table once
for all builds, and every build was refused as incomplete → `docs/invariants/network.md` § "An upload in several files…". Unasked, the
build at three bits and a half is taken (`huggingface::makers_pick`).

**Next:** its steps are not captured on a card (`decode_graph_ineligibility`), which matters only where the whole model is on cards; no
trees of guesses (its rows choose what they read by their place in the text); pictures.

**Keep:** no design may load the table into memory or count it as room a computer needs.

#### #390 — Families people run that this build cannot load: Qwen3-Coder-Next, gpt-oss, GLM-4.5-Air, Qwen3.8-Flash-Next, GLM-5.3-Flash
`P2` · models · **OPEN** (gpt-oss done; two families loaded but unchecked) — 2026-11-01 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #390; user-raised with #389

**Now:** gpt-oss-20b is ON and in `supported_list` (2026-11-02, v0.3.268-alpha): MXFP4 in the vendored candle
(processor and card kernels), sinks, biases, `swiglu_oai`, harmony reply and template, tokenizer 17/17; replies match
llama.cpp. Granite 4.2 runs; Qwen3-VL and Qwen2.5-VL run text only. `qwen3next` (Qwen3-Coder-Next 80B-A3B) and
`glm4moe` (GLM-4.5-Air) have loaders but are refused until a real file's reply is checked against llama.cpp.
`qwen4exp` (Qwen4, Qwen3.8-Flash-Next) is #788; `glm5-next` is held (no reference to port). `spark2_5` is a family, not a
mapping. **Muse Glimmer 30B** (`muse-glimmer`) runs since 2026-12-27, its replies llama.cpp's on the real file (`docs/invariants/inference.md` § "Muse Glimmer"). **Inkling 2 Mini** (`inkling2`) runs since 2027-01-01, whole on one computer: llama.cpp's words on the real
file, 19 tok/s on an 8 GB card where llama.cpp writes 15-17, and up to 31 with its makers' helper since 2027-01-02 (same document § "Inkling 2"). A split of it waits for its residual streams to cross. **LFM2 / LFM2.5** (`lfm2`, `lfm2moe`) run since 2027-01-02, checked on the real
1.2B and 24B-A2B, and **LFM3** (`lfm3`, 1.7B) since the same day (same document § "LFM2"). **Mistral 3** (`mistral3`: Ministral 3 3B/8B/14B, Devstral Small 2 24B) runs since 2027-01-02,
checked on the real 3B (same document § "Mistral 3"). **Hunyuan** (`hunyuan-dense`: Instruct 0.5B-7B, the Hy-MT translators) runs since 2027-01-02,
checked on two real 1.8B files (same document § "Hunyuan"). Much downloaded in December 2026 and unknown here, in the order they are worth building
(downloads a month on HuggingFace, lines estimated from llama.cpp's source): `k2-horizon` (7B, 32B; 2.2M; 300-500), `nemochonk` (Mistral 5 Nano, 95B with 7B active, 27-53 GB; 12.5M; 2,000-3,000: the one that suits
three home cards best), `nemotron_h_moe` (30B-A3B; 3.4M; ~2,000, Mamba-2). DeepSeek-V4.1-Flash (755B) is no home model.

**Next:** One REAL qwen3next file's reply against llama.cpp (bartowski Q2_K 28.2 GB or larger, on two cards or swarm
peers, never this 15 GB machine; `SWARMLLM_UNCHECKED_FAMILIES=qwen3next`), then its card split and `supported_list`;
same for glm4moe (~45 GB on peers).

**Keep:**
- Rule: a family joins `supported_list` only after a real file's header and one reply match llama.cpp (#715,
  `arch-inference.md`).
- Residuals: flash and the tree kernel read no sinks, so a sink layer's prompt pass takes the matmul path; never add
  MXFP4 to `swarmllm_types::Quantization` without a feature bit.
- Left: Qwen3-VL's and Qwen2.5-VL's image readers (`qwen3vl_merger`, `qwen2.5vl_merger`) and `qwen3vlmoe`; Granite
  3.x/4.0 multipliers (refused by `gguf_meta::unbuilt_granite_part`; plan: fold scalars into the f16 block scales at
  load, needs a card boot); `deepseek2` (MLA) loaded but not listed.
- gpt-oss map: `memory/archive/gptoss_map.md`; checks `examples/gptoss_exact_reference.py`,
  `examples/mxfp4_reference.c`.

#### #326 — A card newer than the release's machine code waits minutes for its first reply
`P2` · platform · **PARTIAL** (Linux release: flash + MoE) — 2026-11-08 · history: gotcha #928, #325 (closed)

The vendored kernel libraries (MoE, MMQ, flash attention) carry machine code for the release's
`CUDA_COMPUTE_CAP` (80, which runs on 8.x cards only) and, since 2026-10-21, its PTX. A Hopper or
Blackwell card (9.0, 12.0: the RTX 50-series) runs the PTX, which the driver compiles on first
use. Measured with `CUDA_FORCE_PTX_JIT=1` on this RTX 3070 and an empty cache
(`~/swarmllm-318/jittime.sh`; `docs/invariants/inference.md` § "A card multiplies several rows"):
flash attention's first non-causal call 66.7 s and first causal call 45.2 s at one head width,
MMQ 7.3 s (Q4_K) and 8.6 s (Q6_K) per weight type; with the cache filled, tens of ms. So a new
user's first reply on such a card waits ~2 min before a token, with nothing on screen saying why;
later replies, and later runs, read the driver's cache (34 MB for flash at one head width; the
driver's cache size limit is not checked). Before the PTX went in, the same calls ran nothing
and answered garbage. **Candle's own kernels are PTX on EVERY card** (`get_or_load_func` →
`cuModuleLoadData`), so every card compiles them, once per module, whenever a release changes
that module's PTX — until 2027-01-01: a kernel is compiled alone at its first launch
(`docs/invariants/inference.md` § "A card kernel is compiled alone, when it is first launched"). Measured 2026-10-27 on this RTX 3070 (`~/swarmllm-rig/graph357/lazy_load_probe.py`,
the release build's `quantized.ptx`, 5.7 MB, 129 kernels): **7.4 s** to load with the cache off
(`CUDA_CACHE_DISABLE=1`), lazy or eager alike — the driver compiles the WHOLE module at load,
and each function's first `cuModuleGetFunction` then costs 0.1 ms — against 39 ms from the cache.
That module is first loaded by a card's first 1-3-row multiply (a decode step); a worker that
has run only prompts and 4+-row checks (MMQ, machine code) meets it late. Untested: what the
node's own deadlines do with a 1-2 min first forward (a peer's segment is timed by the
coordinator), and the other candle modules' times. Options:
machine code for 9.0 and 12.0 beside 8.0 in the release build (nvcc 12.8 builds sm_120; the
flash kernels are cached across releases, so the cost is one cold build and the binary's size),
or a warm-up at worker start that says what it is doing. No such card is here to check either
on.

**2026-11-08 — the Linux release carries 12.0 machine code for flash attention and the MoE
kernels** (the ~2 min): `SWARMLLM_CUDA_MACHINE_CODE_ALSO=120`, set by `release.yml` and
`cache-warm.yml` for the Linux CUDA build (CUDA 12.8) and read by both vendored build scripts
(`machine_code_also`), adds `-gencode=arch=compute_120,code=sm_120` beside the floor's code and
PTX; `examples/check_card_machine_code.sh` runs after each build and fails unless `cuobjdump`
lists sm_120 in both libraries (guard `extra_machine_code_is_built_the_same_way_everywhere`).
Prior art: llama.cpp's CUDA build ships machine code for the common consumer generations (86,
89, 120a) and PTX for the rest; vLLM and PyTorch list generations the same way. **Left**: (1)
**MMQ stays on PTX** (7-9 s a weight type, once): its Blackwell device code is FP4
`mma.sync.kind::mxf4`, which assembles only for `sm_120a` (runs on 12.0 exactly), while its host
side picks the Blackwell configuration from the highest COMPILED generation at or below the
card's — so with 120a compiled, a 12.1 card (DGX Spark) would run the floor's PTX under the
Blackwell configuration, wrong with no error. Needs `blackwell_mma_available` to also require
the card's own generation to be compiled, then `120a`. (2) **Windows and Docker** build with
CUDA 12.4, which does not know sm_120: both need 12.8 (Windows code tested on Windows first).
(3) The first Cache warm after the push is the compile check on 12.8 (this machine has 13.0);
read its check step's lines. (4) No 12.0 card in the swarm or here: the machine code is
unverified on one; the release asset grows by the second image (flash 98 MB at one image + PTX).

#### #228 — Qwen 3.5: what the first version leaves out (speculation, and the 4B's decode speed)
`P2` · model-support · **PARTIAL** — 2026-10-06 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #228; #117 (closed); plan: `docs/plans/qwen35_support.md`

**Now:** Done and released: `qwen35moe` runs (v0.3.235, checked against llama.cpp on a real file), the card/processor
split (v0.3.230) with the DeltaNet-aware KV charge, the delta rule as one op per layer (4B 685-token prompt 55.8 to
~20 s on the processor), CUDA-graph decode (v0.3.235), the prefix cache saved 16 tokens short of the end (second turn
of a 2,416-token chat 16.7 / 15.0 s against 127.6 / 135.8 cold, v0.3.243), and the 4B at 70.8-75.3 tok/s through a
node against llama.cpp's 80.3 (89-94%, re-measured 2026-10-19). The 4B's logit gap to llama.cpp is not a defect (4-bit
near-ties; Llama-3.2-3B misses by more). (5) Speculation PARTIAL: the worker's own n-gram on processor and card, with
a recurrent state taken back into its last check by replaying kept rows (`SsmRows`, `SsmState::rewind_to`), and a
split's n-gram loop (v0.3.253; `features::RECURRENT_REWIND` bit 33): split code 6.5 to 13.9 tok/s.

**Next:** The chain stream, trees and flows stay off for a recurrent model as of this entry's text (one check in
flight only; later flow work on the 27B is in #574). A drafter with recurrent state guesses for a recurrent target alone,
in a flow or, since 2026-12-26, in rounds from one state kept a call (`docs/plans/recurrent_flow.md` § "Rounds where no tree can flow"). Gates: `no_speculation_on_a_model_with_recurrent_state`, SWIFT, `split::kv_cache`.

**Keep:**
- Left on a card: the 4B's 6-11% to llama.cpp (1,540 launches a step against Phi-4-mini's 804; each DeltaNet layer
  quantizes one input four times); (9) the 2-row matmuls, the kept rows' copies, the read-back. A check's first
  capture of a new width costs up to 0.56 s once per worker.
- Not charged: each DeltaNet layer's per-request state (~2 MB a layer on the 9B); the 35B itself was never run (22 GB,
  more than this machine's memory).
- A/B: `SWARMLLM_DELTA_RULE=steps`, `SWARMLLM_SSM_CONV=composed`, `SWARMLLM_SSM_REPLAY=composed`. Re-check with
  `~/llama.cpp-ref/{dump_logits,ref_generate}` (llama-cpp-python 0.3.16 cannot load `qwen35`); render a new template
  with jinja2 first (gotcha #798).
- A family in `supported_list` is a claim: check it against a REAL file's header (#715); never flip
  `ModelArch::is_supported` without a real-file comparison (`examples/logits_reference_probe.rs` +
  `compare_logits_reference.py`).

#### #1 — A Mac's graphics read prompts; left is the longest ones, and what they do not read yet
`P2` · platform · **PARTIAL — on for everyone since 2027-01-01, right on a real chip, 512 tokens a piece since the same day** — 2026-09-07 · history: archive row #1 and § "GPU on Apple Silicon: no backend is compiled, on either path"

**Now:** a prompt's matrix products and its attention are read on the graphics of an M1 or newer, the weights where they lie, every answer checked, one miss and they
are off, for good where it was a wrong answer or the Mac went down (`inference::apple_graphics`; `docs/plans/apple_gpu.md` § 5-7). The processor writes the reply: both
wait for the same memory. Seen on a real chip in the swarm 2027-01-01: no trouble, the words llama.cpp's own. Pieces of 512 (`prefill_pacer::MAC_CHUNK_TOKENS`) read 1.1 to 2.0
times as fast as 128 on GitHub's M1.
**Next:** (1) the larger pieces on a real chip: `last_prompt` tells `tokens`, `piece` and the time since this change. (2) 2,048 a piece read 3,927 tokens in 29.8 s against 40.5,
one forward lasting 15 s: only for a prompt that long, with nobody waiting. (3) Q8_0 weights are not read there (`metal.rs`: Q4_K and Q6_K), which is what Qwen3.5's guess head is stored in.
**Keep:** a Metal failure is silent, so every product is checked and one miss turns it off for good (the plan, § 3).

#### #115 — Gemma 4's drafters are unsupported
`P2` · model-support · **PARTIAL** — 2026-09-25 · history: archive row #115

Requested for gemma-4-26B-A4B. Order: ~~(1) Gemma 3 text~~, ~~(3) Gemma 4 dense text~~ (the
12B and 31B), ~~(3b) the 26B-A4B~~ and ~~(3c) the E2B/E4B~~ (closed 2026-10-16/17, § Closed;
what (3c) left is #294-#296); ~~(2a) the `gemma3` projector and pictures at their place in the
prompt~~ and ~~(2b) a picture's rows read both ways~~ (both closed 2026-10-19, § Closed);
~~(4) its two picture readers, `gemma4v` and `gemma4uv`~~ (closed 2026-12-24, § Closed); **left: (5)** the `-assistant` drafters,
which are #745. Experts carrying a gate/up scale are
refused by name (`GgufTensorMeta::unbuilt_gemma4_part`; llama.cpp reads them, no file met so far
has one). The 31B
has the 12B's layout (60 layers, 16 / 4 key/value heads) and is unchecked. Gemma 4's reference is llama.cpp MASTER
(`~/llama.cpp-ref/dump_logits`, `tok_cases`); llama-cpp-python 0.3.16 predates it.

#### #759 — Gemma's rows are rounded inside every product too
`P2` · correctness · **OPEN** — 2026-12-25 · history: #757, #325

A quantized product reads its rows as 8-bit blocks of 32, one step a block, on our card and processor kernels and in llama.cpp's. A few of Gemma's channels
are hundreds of times the rest, so the 31 values beside one are rounded to a step of its size: Gemma 3 4B's words are llama.cpp's first choice 98.0% of the
time where Llama 3.2 3B's are 99.5%, and two kernels reading the same rows part by a mean KL of 0.005 against 0.0007.
→ `docs/invariants/network.md` § "Gemma's rows cross as 8-bit floats"

**Prior art:** LLM.int8() (2208.07339) keeps the few outlier columns out of the 8-bit product and multiplies them in 16 bits.

**Next:** the reference has to be exact first (f32 products of the dequantized weights, one layer at a time); then the outlier columns taken out of a row
before it is quantized and their columns of the weight added back: `rows x k` by `k x out`, k ≈ 4-8. Kill it where the KL to exact does not halve.

#### #758 — Qwen 3.5 and 3.6 guess with a helper from a processor too
`P1` · perf-split · **BUILT — field check left** — 2026-12-25 · history: #411, #756, #751

Their recurrent layers take a refused guess back only in a tree that flows, and the flow asked for a card at both ends. It now starts from a processor on
#756's terms, one row a level: level with the n-gram loop at 130 ms, 7-17% ahead at 280 ms (Qwen 3.5 4B), chosen per run by pace.
→ `docs/invariants/inference.md` § "A computer without a card guesses with the quickest helper"

**Prior art:** none found for a recurrent target drafted from a processor (llama.cpp turns drafting off for a target whose memory cannot be cut back);
the per-run choice is BanditSpec's (ICML 2025) at two arms.

**Left:** (1) the 27B on the real link, its helper on this processor (`~/swarmllm-gate/n1225/link27.sh`); (2) the far end's learned guesses inside the flow:
they come with every answer and a row is cheap there, while a miss costs the flow a whole trip (13-24 in 160 words); (3) a Q4 helper reads half the bytes a guess.

#### #757 — A split Gemma's rows lost quality on the wire, in every version
`P1` · perf-split, correctness · **BUILT — field check left** — 2026-12-25 · history: #672, #753

Rows cross as Q8_0: 32 values share one step, a 127th of their largest. Gemma 3 and 4 hold ~1% of their channels near silence under norm weights up to
two thousand times the others', so the next layer read those as noise.
Their rows now cross as 8-bit floats, the same bytes, to a computer that reads them (`quant::float8`).
→ `docs/invariants/network.md` § "Gemma's rows cross as 8-bit floats"

**Prior art:** FP8 formats (2209.05433: E4M3 for activations), Shen et al. (2309.14592: E4M3 covers more language models than INT8 because of range outliers);
Petals and SWARM send 8-bit blockwise rows and name no family it breaks.

**Left:** (1) whole replies of Gemma 4 12B over a real link (the 4B's score alike in both formats, 97-98% llama.cpp's first choice); (2) Llama 4, whose rows nobody measured; (3) a guess learned from a Gemma's rows (`split::RunStandIn`) reads them less exactly.

#### #756 — A computer without a card guesses with the quickest helper, a few rows at a time
`P1` · perf-split · **BUILT — field check left** — 2026-12-25 · history: #134, #373, #411, #752

An asker without a card gained nothing from a helper: it took the largest, which its processor runs at 35 ms a guess, and checked chains. It now takes the
one that reads least and grows a small flowing tree. Mistral 7B at 130 ms: 26.6 / 23.0 / 25.6 s (v0.3.359) → 15.4-16.4 / 9.0-10.9 / 11.6-15.1.
→ `docs/invariants/inference.md` § "A computer without a card guesses with the quickest helper, a few rows at a time"

**Prior art:** Sequoia (2402.12374) sizes a tree by the hardware that verifies it; none found by what drafts it.

**On the real link (2026-12-26, asker without its card, the rest on Australia's):** story 15.9 and 16.3 s against 29.3 and 30.3 with the guessing off, code
13.0 and 13.4 against 26.2 and 27.0.

**Left:** (2) a slower processor, where a chain may still win (a recurrent run's `the_loop_takes_this_reply` measures both; a dense one does not);
(3) an ARM Mac; (4) the asker's own layers and the helper take turns on one processor: the far end could draft instead (its card, its room).

**Not worth building (2026-12-25, `~/swarmllm-gate/n1225/jit/flow_far_cpu.py`, simulated from Llama 3.2 1B's real chances on Mistral 7B):** the same small
tree where the FAR end runs on its processor. Over a forward of 40 or 90 ms plus 4-27 ms a row, and 30, 134 or 250 ms there and back, one line of guesses
is within 5% of the best tree or ahead of it in 22 of 24 cases (a tree of 2-3 wins by 8-10% at 250 ms where a row costs a tenth of a forward): a row
that costs its reader as much as it does here buys less than the next word of the line.

**Nor more levels a forward from a processor (2026-12-26, `~/swarmllm-gate/n1226/sizes.sh`):** this node reads its own layers' weights once a forward whatever
it carries (27 ms of a 50 ms forward, 7 layers of Mistral 7B), so two or three levels a forward cost 38 and 35 ms a level for 50. But the walk stops where the
guesses stop holding: 1.7 levels were made a word written at one a forward, 2.4 and 2.5 at two and three. Story / code / explanation, 120 words, 150 ms,
decode in seconds: 3 rows x 1 level 10.8 / 8.9 / 11.4 and 11.5 / 9.2 / 11.9; 3 x 2 under 24 live 13.0 / 8.2 / 12.0; 3 x 3 under 32 11.5 / 8.3 / 12.9; 4 x 2 under
32 11.9 / 8.6 / 11.3. What would help there is a guesser that is right more often, or fewer layers here.

**Nor a helper cut to 4 bits (2026-12-25, `~/swarmllm-gate/n1225/q4h/`):** Qwen2.5 0.5B has the big model's next word first (Mistral 7B / Phi-4 mini / Gemma 2)
0.717 / 0.734 / 0.626 of the time at 8 bits and 0.695 / 0.713 / 0.611 as Q4_0, which reads about a third less a guess: a second file to hold for ~10%.
The same rows say the 0.5B guesses other families within 1-2 points of Llama 3.2 1B (0.731 / 0.727 / 0.649) at 40% of its reading, and that **the 1B loses
nothing as Q4_K_M** (0.726 / 0.727 / 0.645; 0.8 GB instead of 1.3): the choice takes the lighter file of two the same size, so one node holding it is enough.

#### #755 — The small model that guesses loads while the owner types
`P2` · first-hour · **BUILT — field check left** — 2026-12-25 · history: #424, #516, #541, #752

A split's layers loaded while its owner typed and the model that guesses for it did not, so the first reply went a token a round trip until it had.
Both load now, and a model run whole here loads its helper the same way. → `docs/invariants/memory.md` (**The small model that guesses is loaded with it**)

**Prior art:** llama.cpp's server and vLLM load the draft model with the target at start; a node here loads on demand, so it is loaded on the same hint.

**Measured:** one computer, the first word 0.63 → 0.36 s; a split's first reply 5.1 / 5.6 → 4.5 / 5.2 s.

**Left:** (1) the API has no typing: a question from a program still meets both cold; (2) a real link.

#### #753 — Gemma and gpt-oss splits check trees of guesses, and so flow
`P1` · perf-split · **BUILT — field check left** — 2026-12-25 · history: #134, #278, #281, #752

Their windowed layers refused a tree, so a split checked one line of guesses a round trip: Gemma 2 2B took 23.9 / 14.6 / 19.1 s where Mistral 7B, twice
its size, took 12.4 / 5.9 / 8.7 with the same helper. Each row now reads its own window, by position.
→ `docs/invariants/inference.md` § "A tree of guesses through a sliding window"

**Prior art:** llama.cpp masks every cache cell by its stored position (`set_input_kq_mask`, `is_masked_swa`), so branches and windows compose.

**Measured (rig, 130 ms):** Gemma 3 4B 25.6 / 20.7 / 23.1 s (v0.3.359) → 16.6 / 5.8 / 10.2; chains of guesses 17.2 / 7.4 / 12.8.

**Left:** (1) a 12B; (2) Gemma 4's own helper guessing in trees at the far end (#745); (3) a real link.

#### #752 — One small helper for every model: a helper of another vocabulary guesses, the words matched by how they are spelled
`P1` · perf-split, perf-local · **BUILT — field check left** — 2026-12-24 · history: #134, #541, #751

A split flows only with a small model beside it that guesses, and a guess is a word's NUMBER, so that model had to share the vocabulary. Mistral, Phi, GLM,
Gemma and most fine-tunes on their own vocabulary have none: 3-6 tok/s across computers where a Qwen beside its 0.5B writes 20-45. Now a small
general model of another family guesses for them: it reads a row a word of the big model's (the word spelled the same, else the longest end of it
it has); each of its likeliest words is cut as the big model's tokenizer writes it and gives its chance to the first piece, and the rest goes on
into the next row with the share of the chance it had. A Llama 3.2 1B then has Mistral 7B's next word right 73% of the time (59% by the published
rule), Phi-3.5's 70% (57%), Phi-4 mini's 73% (72%), Gemma 2's 65% (57%).

**Prior art:** Timor et al. (arXiv 2502.05202): TLI (words spelled alike only; 1.4-1.7x across families), SLRS (a word gets the chance of every text
whose first word it is; ours sums one next word). Hugging Face's universal assisted generation re-splits the text (SLEM). llama.cpp had that
path and dropped it (PR 22838). TokenTiming (2510.15545) aligns by time warping: Phi-4 with Qwen2.5-0.5B kept 0.39 against TLI's 0.19. A row a
word of the TARGET's, and a word begun carried on from row to row, were found nowhere; the first is what leaves the trees, the flow and the shared
noise untouched.

**Where:** `split::spelled` (the match), `SplitModel::guessing_in` (every word in, every score out), `engine_drafter::Words` (the family's own first).
Off: `SWARMLLM_SPELLED_DRAFTER=0`.

**Measured on the real link** (2026-12-24, a third here, the rest on Australia's card, 148 ms, Australia still on v0.3.359): Mistral 7B prose 6.4 → 23 tok/s, code
7.1-7.4 → 35-38; GLM-4 9B 6.1 → 12-14 and 8.0 → 39-41. Again on 12-26 at temperature 0.7, Australia on v0.3.360: Mistral 7B prose 6.3 → 20-24, code
6.5-7.2 → 27-34 (new / off / off / new). → `docs/invariants/inference.md` § "A small model guesses for one of another vocabulary".

**Left:** (1) prose where the helper is right least (GLM-4: half of Mistral's gain).

**Dropped after measuring (2026-12-25, `~/swarmllm-gate/n1225/jit/flow_sim.py`, a flow simulated from the helper's real chances at 134 ms):** a faster
helper gains nothing below ~9 ms a level (27.8 tok/s at 9 ms, 26.6 at 2), nor do more rows kept ahead (27.8 at 128,
192, 256 and 448): what binds is how often the word drawn is among the 8 rows of its level, fifteen levels down. 16 rows a level give 7% for twice the
rows on the link. Six more words in a
hundred right first are worth 16%, and four more milliseconds a level cost 21%, so a second helper voting on the same card pays for itself at best.
A word the big model writes in several pieces, proposed whole in one level rather than a piece a level: 8.84 s a reply against 8.74 (Mistral 7B, three
prompts twice an arm, `learn/win1.sh`) — the same bound: levels were not what was short.

#### #751 — Every reply teaches its own guesser: speculation for any model, with no helper file, at a split's far end and on one computer
`P1` · perf-split, perf-local · **BUILT — field check left** — 2026-12-24 · history: #745, #461, #541

A model with no small sibling, head or helper guesses only what it can copy, and in a split each round then pays a whole trip for 1.2-1.6 words
(3-6 tok/s TH↔AU). This guesser needs no file and no training: a regression from (the model's final state, the word after it) to its final state at
that word, whose answer the model's own output head turns into the next word, and the next. Every checked row is an exact example, the refused
guesses' rows included.

**Prior art:** Hammal, Zweigenbaum and Corro, "Just-in-Time Speculative Decoding" (arXiv 2612.35758, 2026-12-21): the kernel (linear plus Gaussian), the refused
pairs and the two queues; 3.4-4.8 words a check on Qwen3-8B. Written from the paper, none of its code read (CC BY-NC-SA). What is ours: it sits on
a split's LAST segment, which has the true states, the head and the answer, so its guesses cross with the words the round waits for anyway;
one tree of its guesses and the conversation's copies (`GrownTree::joined`); learning in batches, so a reply it cannot help is not slowed; pairs cut
to the memory left beside the layers.

**Measured so far** (Llama 3.2 3B on the card, four prompts, greedy, 200 words each): 2.92 words a check at 1,024 pairs and 63 guesses, 25 ms a check;
cold 93% of it, so the prompt's words are not sent.

**Where:** `split::learned` (the regression), `reply_learner` (one a reply), `far_guesses` + `pipeline::far_source` (the wire and the asking side,
#745's), `MtpGuesses` (one computer). Only where the final norm runs on a card (#763). A model that runs whole on one computer
learns none since 2026-12-31 (it never paid there: `reply_learner::pays_on`); left: `MtpGuesses`' half of it (`MtpGuesses::lesson`) runs for `SWARMLLM_LEARNED_WHOLE=1` alone and goes
unless a placement is found where it pays. Switches: `SWARMLLM_LEARNED_PAIRS=0`, `SWARMLLM_FAR_GUESSES=0`.

#### #745 — Gemma 4's own helper model reads the big model's memory: no cost on a long prompt, and it belongs at a split's far end
`P1` · perf-split, perf-local · **OPEN** — 2026-12-24 · history: #115 (5), #428

Google ships a 4-layer helper for every Gemma 4 (`google/gemma-4-{E2B,E4B,12B,26B-A4B,31B}-it-assistant`, Apache 2.0; Q8_0 GGUF ~460 MB
for the 12B and 26B). Its layers have a QUERY projection and no key or value: they attend the big model's own cache, so it reads no prompt and
keeps no cache. In a split that cache (the last two layers') and the last hidden state sit on the LAST segment, which also draws the tokens:
the one place a drafter's guesses cost no trip.

**How it runs** (llama.cpp master `src/models/gemma4-assistant.cpp`, `src/llama-model.cpp` `share`, `common/speculative.cpp`; HF
`gemma4_assistant`): input = `pre_projection(concat(target_embedding(token) x sqrt(width), hidden))`; four Gemma 4 blocks with normed queries,
attention scale 1.0, windowed layers reading the big model's layer n-2 and global ones n-1; `output_norm`; logits from its own small table; the
next `hidden` = `post_projection(that row)`. The first `hidden` is the big model's AFTER its final norm. **The trap: every guess of a round
stands at the SAME position, the last committed one** (the cache holds nothing for the guesses). The centroid tensors of the E2B's and E4B's
only shorten the output table: llama.cpp ignores them.

**Published** (others', tok/s without → with): Q4_K_M 12B 40.2 → 79.8, 26B 32.6 → 58.2 (KoboldCpp #2262); 31B 40 → 125 at 8 guesses on an H100,
code 3.8x, writing 2.0x (Jarvislabs); its llama.cpp author saw no gain on the mixture model at Q8.

**Where it plugs in:** the file beside the parts like `BLOCK_DRAFTER_FILE`; a layer that attends another's cache exists
(`LayerWeights::kv_source`, the E2B's and E4B's); the round is `model_worker::MtpGuesses`' without its catch-up and its cache.

**Built 2026-12-24** (1): `split::shared_kv_head`, beside a whole model on one computer, its file `assistant.gguf` next to the parts; switch
`SWARMLLM_GEMMA_HELPER=0`. In v0.3.359 it is never asked for a guess where the model is split between a card and
the processor (#749). With #749's fix, the 12B at Q3_K_S with 36-37 of 48 layers on an 8 GB card, greedy, 256 tokens, none / helper / DFlash / helper, tok/s:
story 14.5 / 18.1 / 13.9 / 19.4, code 15.6 / 29.6 / 18.3 / 28.2, edit 19.9 / 25.7 / 21.8 / 27.8. A guess takes 3-4 ms; the card's own takes 34-45.
**(3), for a whole model, 2026-12-24:** `huggingface/block_drafter.rs` `HELPERS` pins the 12B's, 26B's and 31B's (repo, file, size, SHA-256); fetched only where every part is
held, attached first, and then no DFlash drafter beside it (`HeadWritesFaster`).
**(2), a split's last segment:** the code shipped in v0.3.360 (`inference::far_guesses`), the FILE only since 2026-12-26: it is fetched where the parts of the
model's last two layers are held, not only where all are (`block_drafter::Guesser::reads`). The 12B at Q3_K_S, its first layers on a processor, the rest on a
card 130 ms away, 120 greedy tokens of story / code / explanation: no guesses 21.9 / 18.1 / 20.4 s, learned guesses 18.2 / 17.1 / 18.1, helper 12.1 / 7.4 / 8.8.
**On a processor** every guess of v0.3.359 and .360 failed; fixed 2026-12-26 and cut to a dozen a round: a split's last segment without a card 1.3 / 1.9 / 1.6x, a
whole 12B 1.35 / 1.6 / 1.45x. An asker with a small model of its own measures that against the far end's helper, run by run (`dsd_flow::tried_first`).

**Next:** (2b) the same on the real link once Australia runs the release that fetches it (12B, 26B).
(3) the same file for a computer that runs only the last layers. The 26B's experts on a
processor make its checks dear: measure the 12B and a 26B wholly on cards first.
(4) from #749: a DFlash drafter in system memory beside a card/processor split is left out where the card guesses for itself since 2026-12-31 (Qwen3 14B 8.9 words a second with it, 12.9 without). Left: its file (0.4-1.85 GB) is still fetched on a computer
where the model never runs whole on the card; and a reply that starts as a batch slot (two chats at once) on a cut model has the card's guesses without the stand-in
(`begin_guessing` hands none over), which are kept far less often.

#### #294 — Gemma 4's E2B and E4B run only whole on one computer
`P3` · model-support · **OPEN** — 2026-10-17 · history: #115 (3c)

Every layer reads a per-layer input built from the prompt's TOKENS (`split::per_layer`), which
only the first segment sees, and the last layers (the E2B's 20 of 35) attend caches that two
earlier layers keep (`split::kv_sources`: the E2B's 13 and 14). So `GgufTensorMeta::runs_only_whole`
keeps them to one computer holding every layer: the scheduler offers only a whole holder's plan
(`assemble_pipeline_for` → `InsufficientCapacity`), no partial range or tensor-parallel group;
the loader refuses a partial range; "Start and finish on this computer" runs locally or refuses
(`PromptPrivacyUnavailable`); hidden states without their tokens are refused. At Q4_K_M the E2B
is 3.4 GB and the E4B 5.4 GB, so a computer that cannot hold one is rare; what it costs is that a
node holding PART of one cannot serve it. To split: send each forward's per-layer inputs beside
the hidden states (vLLM's Gemma 3n carries `per_layer_inputs` in its `IntermediateTensors`
between pipeline stages), behind a feature bit, and cut only where every shared layer's source
is in its segment — at or before the first source layer.

#### #116 — The DeepSeek-2 family is recognised and refused: no real file can load
`P2` · model-support · **OPEN** — 2026-09-25 · history: archive row #116

DeepSeek-V2/V2-Lite/V3/R1, Kimi-K2, GLM-4.7-Flash. The loader's MLA branch, `MlaWeights` and
`LayerVariant::DeepSeek` stay as the starting point. A real file needs: (1) the
`attn_kv_a_mqa` tensor name; (2) per-layer MLA detection when `attn_q_a` is absent
(V2-Lite); (3) the split `attn_k_b`/`attn_v_b` layout and `key_length_mla` keys; (4) YaRN on
the MLA branch, which builds its own RoPE table, with the `yarn_log_multiplier` mscale (YaRN
itself is read since #280: `split::rope::RopeScaling`); (5) routing — **mostly in since
2026-11-02** (#390 item 3, shared by every MoE family): `expert_weights_norm` defaults to false,
`expert_weights_scale` and the `exp_probs_b` selection bias are read (`moe_weights_scale`,
`MoeFfn::selection_bias`). Left: group-limited routing (`expert_group_count` > 1, DeepSeek-V3's
8 groups; llama.cpp reads the key for every family, `llama-model.cpp:1330` — a file using it is
refused at load), and deepseek2's gating default for GLM-4.7-Flash (sigmoid when the key is
absent and the model has 47-48 layers and a 154,880 vocabulary, `deepseek2.cpp:23-31`).
Verify on a tiny GGUF of each layout, then flip `is_supported` and review the MLA projections
for `arch_supports_hybrid`.

#### #114 — Mixture-of-experts: Llama-4's long-context attention is not implemented (real Qwen3/Qwen3.5 MoE files verified)
`P2` · model-support · **PARTIAL** — 2026-09-25 · history: archive row #114

Experts stay quantized, one matrix per expert (`loader::load_moe_ffn`, `split_expert_stack`);
Qwen3-MoE and Qwen2-MoE are verified on tiny random models, Llama-4 routing on tiny GGUFs
(v0.3.207). **Done:** (a) a real Qwen3-30B-A3B Q2_K file scored against llama.cpp on the
processor and the card (#138, 2026-10-11/13: median cosine 0.99952 vs llama.cpp's own 0.99955);
(c) the Qwen3.5-MoE sigmoid-gated shared expert, checked on a real `qwen35moe` file (#228 (1),
worst cos 0.999999). Open: (b) Llama-4 NoPE temperature tuning and 8,192-token chunked
attention are not implemented, so replies past 8,191 tokens differ; (d) device-side top-k only
if a profile asks. Placement on
a small card is #138.

#### #118 — StarCoder2 is recognised and refused: a LayerNorm model with biases the loader cannot read
`P3` · model-support · **OPEN** — 2026-09-25 · history: archive row #118

Needs a LayerNorm variant (mean-subtracted, with bias), bias sites on `attn_q/k/v/output` and
`ffn_up/down`, the `layer_norm_epsilon` key in `GgufTensorMeta::from_content` (it requires
`layer_norm_rms_epsilon` today), no `ffn_gate` (GELU MLP), tied output. Verify on a tiny GGUF
against llama.cpp 0.3.16, then flip `is_supported` and re-read `arch_supports_hybrid` (it lists
StarCoder2, inert while refused).

### Memory and admission

#### #520 — A conversation's history that follows its layer to the card is not charged to the card's room
`P3` · memory · **OPEN** — 2026-11-29 · history: #513's residual (its fix copies the history; nothing claims room for it)

`LayerKv::conform_to` (#513) copies a standing conversation's held positions to the device its layer now computes on,
inside the layer's write (`layers::append_to_cache` → `kv_cache.rs` `convert_main`). The forward's room claim
(`claim_room_for_forward` → `KvCacheStore::claim_room`) counts only the rows the forward ADDS, so the moved history
lands uncharged — the code says so beside the move's DIAG (`kv_cache.rs:861`). Later claims see it (`occupancy()` reads
each buffer's device), so the error is one placement change wide, not lasting.

**Size** (per standing conversation, f16, both K and V): Qwen2.5-14B moving 8 layers at 4,096 tokens = 128 MiB; a 7B
(4 KV heads) moving 4 layers = 32 MiB; linear in length and layers. A Qwen 3.5 recurrent state (#514) is separate and
larger (114 MB per state on the 27B). It needs ~8 standing 14B conversations at 4K re-placed together to pass ~1 GiB.

**If the card is short**: no `make_room` runs before the copy; a card refusal fails the step, the caches go back to
where the step began, and `forward_inner_unpaced` lets the saved prompts go and runs the forward once more (it returns
the error when nothing was freed, `executor.rs:1192`) — a failed step, not a lost conversation. A failed recurrent copy
keeps the old state. No test moves a history near a full budget (the two move tests set no budget).

**Fix when it is seen**: claim the moved bytes (`held_bytes`, already computed for the DIAG) before `conform_to` copies,
through the same `claim_room` path. Not scheduled: no field report, and the retry already recovers the common case.
Prior art: vLLM's swap-in allocates the blocks through the block manager BEFORE `CacheEngine.swap_in` copies, so a swap
that does not fit is refused, never half-done.

#### #462 — A flowing split drafts, then runs this node's layers, one after the other: overlap them
`P3` · perf-split · **OPEN** (measured: worth ~2-3 ms a forward on one card, behind #411's balance) — 2026-11-15 · evidence: `docs/invariants/scheduling.md` § "A tree that flows" (*Rows and levels, a third time*), `examples/two_device_overlap_bench.rs`

**Seen** (the 14B half and half to Australia, 8 × 3 flow, server-timed, 2026-11-15): the flow never waits for the far
computer, and this node's time is exactly its two steps in series — `flowed_ms` = `drafting_ms` + `near_ms` to within
0.2% (8,965 = 3,227 + 5,723): ~14.5 ms of drafting then ~26 ms of its 26 layers a forward, against the far end's ~30.
Neither step is slow for its work (both within ~10-15% of llama.cpp on this card), every rows/levels knob loses to the
default, and a level fewer saves its ~4.5 ms but loses a code reply's depth. What is left is the ORDER: the drafter's
next levels grow from leaves it already drafted, not from the near forward's output, so drafting call k+1 can run while
forward k's layers do. Bound: one forward ≈ max(26, 14.5) + overheads ≈ 28 ms here, so the far end's ~30 ms becomes the
limit — up to ~1.3× on prose and code alike, before the layer balance (#411 "Also").

**The catch is the one card.** The drafter is a guest worker (its own process, so its own CUDA context) and the near
segment another: two contexts are time-sliced, never run kernels side by side, so overlapping the two IPC calls buys
only what the card sits idle inside a drafter call (host walks between levels, the rank read-back, the IPC hop) — and
inside one process the ONE-stream-per-device rule (`arch-inference.md`) forbids the second stream that would let the
drafter's small launches run beside the near layers' large ones. **So measure first**: the card's busy time inside a
drafter call (CUDA events around each level, or `nsys` on the rig) against its 14.5 ms wall. Mostly idle → overlap the
calls (daemon-side in `dsd_flow`, a stale call dropped at a rebase like an answer from before it); mostly busy →
the gain needs the drafter in the near segment's process on a second stream, a larger change to weigh against the rule's
reasons (graph capture, one sync point). llama.cpp's 0.5B takes 3.1 ms for ONE row with its CUDA graphs (pp1 323 tok/s
on this card), so most of a ~4.5 ms level is likely the card's own latency over ~300 small kernels, not host gaps —
expect the two-process overlap to buy little, and the second stream to be the real question. **Measured
2026-11-15, settled**: llama.cpp's 3B (24 rows) and 0.5B (8 rows) as two processes on this card at once
(`scratchpad/llref_overlap.sh`, two passes, `-r 400` / `-r 1500`) kept 0.40 and 0.49 of their rates alone —
0.89 of the work one at a time, both passes: two contexts time-slice and lose ~11% to the switch. So overlapping
the two IPC calls is ruled out; the overlap needs the drafter and the near segment in ONE process on two streams,
which is a change to the one-stream rule (read `docs/invariants/inference.md` on why it holds first).
**Design candidate (2026-11-15, unbuilt)**: the rule is ONE STREAM PER candle DEVICE with buffers never crossing
devices (`docs/invariants/inference.md` § "The 2,625 event ops per token") — and candle already builds several
devices in one process, each with its own stream, refusing to mix their tensors. So the drafter loaded on a SECOND
`CudaDevice` of the same card, inside the first segment's worker, gets a stream of its own without breaking the rule:
nothing but token ids passes between the two, through the host (the rank read-back already lands there). The
precedent is in place — a file's MTP head and the DFlash drafter already load BESIDE the first segment (#425, #428).
What it must solve: one card's free memory read across two pools (`cuda_pool::reusable_bytes` per device, the KV
budget's one reading), the guest's charge (`Tenancy::Guest`) moved onto the segment's worker, the drafter's graphs
captured on its own stream, and the flow's drafting call (today IPC to the guest worker) answered by the segment's
worker while its forward runs. First check: two candle devices on this card, a 3B forward on one and the 0.5B's
8-row level on the other from two threads — do they overlap, unlike two processes?
**Probed the same night** (`~/swarmllm-gate/deep/streams_probe/probe.cu`, raw CUDA, two streams in one process, each
side a captured graph, 40 repeats × 3 runs, this card): 300 tiny kernels ran **100% hidden** under a chain of 26
weight reads of 160 MB (11.6 ms alone, 11.6 together) — one process's streams do run side by side here, unlike two
processes; but a drafter side that READS its 640 MB three times (5.9 ms alone at ~334 GB/s) was only **8% hidden**
under that chain, both saturating the card's ~380 GB/s. The real steps saturate nothing: the near layers read ~4.3 GB
in ~26 ms (~165 GB/s) and the drafter ~1.9 GB in ~14.5 ms (~130 GB/s), ~6.2 GB in 26 ms together (~240 GB/s) — under
the card's line, so a large share could hide; how large is the candle-devices check above.
**The candle-devices check, measured the same night** (`examples/two_device_overlap_bench.rs`: two `Device::new_cuda(0)`
in one process, the 14B's 26 near layers' weight products at 24 rows on one — 23.5 ms, uncaptured as the product runs
them — and the 0.5B's three 8-row levels on the other — 9.5 ms as graphs, 13.9 eager; 6 rounds × 8 repeats, three runs,
two passes, the live node stopped): together ~31.5-32.5 ms against ~33.5 in series — **12-20% of the drafter's products
hidden** under the near layers, **26-32% with the drafter's stream at the card's top priority** (−5, a graph launched
into it), 0-3% with both on ONE device (the control; eager-on-eager hides 6-11% there, the processor's launching). The
best repeat of each pair reached ~27.5 ms, so the overlap exists but only some repeats get it. Unlike the raw probe's
light kernels, the real ones keep the card's processors busy — MMQ's blocks at 24 rows hold the SMs — so the order is
worth ~2-3 ms of the products, plus whatever share of the drafter's other ~5 ms (attention, norms, the rank read-back,
the host walk between levels) is host gaps: ~40 → 35-37 ms a forward at best, against ~+12% for #411's balance, which
needs no new process layout. **Ranked behind the balance**; redo this check before building it, with the real steps
(attention included) if the balance lands first. Prior art for the priority arm: CUDA stream priorities schedule a
waiting block of the higher stream first as SMs free, never pre-empting a running one (CUDA programming guide § Stream
Priorities) — what the 26-32% shows.

Prior art: PEARL (arXiv 2408.11850, ICLR 2025) names it "mutual waiting" — the target idle while the draft drafts and the
reverse — and its post-verify keeps drafting while the target verifies (up to 1.5× over plain speculation); PipeInfer
(2407.11798) and AMUSD (2410.17375) run draft and verify concurrently on separate devices. None of them shares one card
between the two; here they would.

#### #504 — A split whose guesses flow is priced as the sum of its stages, but runs at its slowest stage's pace
`P2` · perf-split · **OPEN — BUILT (closed loop, `daemon::state::flow_balance` + `parallax::cut_for_the_flow`); the gap shed + reach fix RELEASED v0.3.318; 2026-11-28: the cut MEASURED on the real link (16 → 12 → 9 here: code 38.2 → 46.8 → 53.1 tok/s) and a shed now moves half the measured gap at once (`layers_to_shed`, 16 → 9 in three steps, not seven); the closed loop's own real-link run (`real_link_t504gap/`, AU holding [3,48)): the planner started at 8 here, the balance stepped back to 9 in every arm, gap vs one-layer shed the same (code 51.7 / 51.6, prose 20-22) since no shed was needed — residual: a multi-layer shed seen to fire on the real link, which needs a shape whose planner leaves too many layers here** (2026-11-27) — 2026-11-26 · evidence: `docs/plans/faster_than_local.md` § 15, `docs/plans/small_slices.md` § 2 and step 6, `docs/invariants/scheduling.md` § "A tree that flows"

**Seen** (arithmetic on measured stage times, nothing run): the planner prices a chain as the SUM of its segments'
costs (`scheduler::parallax::chain_cost_terms`, every `VertexCost` field added up). That is a reply's time when one
check is in flight at a time (rounds). A flowing split keeps several forwards in flight, so its pace is its SLOWEST
stage's forward (`time a token = τ/e0 + m·P`, small_slices § 2), and the sum is the wrong objective for it: on the
14B half and half to Australia this node is the slower side, ~40 ms a forward (its drafting ~14 + its 26 layers ~26)
against the far end's ~30, yet moving layers off this node only RAISES the sum (the far card's layers cost more each),
so the planner keeps all 26 here. The planner leaves the drafter's MEMORY room here
(`candidates_leaving_room_for_the_drafter`,
scheduler/mod.rs) but its TIME enters no segment's price. Ceiling by those stage times: 3 layers moved → τ 37 ms,
+8%; 6 → τ ~36.6, +9%. In a ring of three or more card slices the stages differ more and the sum misplaces more.

**Measure first** (`~/swarmllm-gate/deep/fr/run_bal313.sh`, ready: flowhalf 26 here / flow23 / flow20 ABCCBA on the
real link, `ARM_GAP_S=130` past #503's hold, Australia's range checked all on its card each arm). The 2026-11-16 sitting
(`real_link_bal292`) read 0.94x and 0.85x for 3 and 6 layers moved, but every arm after the first measured the far
computer's slow processor copy (#461, fixed in v0.3.312), so it decides nothing. Build only if a moved split point
wins ≥ 5% on prose AND code; otherwise close this and the balance half of #411 "Also".

**Measured 2026-11-27 — it wins** (`~/swarmllm-gate/deep/fr/real_link_bal313/`, released v0.3.313 both ends, live node
stopped, ABBA flowhalf/flow23/flow23/flowhalf, 160 tokens a request, `SWARMLLM_FLOW_COPY_STORE=0`, Australia's range
wholly on its card every arm by `bal313_au_poll.txt`: [26,48) 22 layers, then [23,48) 25; no request error). 3 layers
moved off this node: prose 16.99 / 18.48 → 20.27 / 22.53 tok/s (mean 17.7 → 21.4, **+21%**), code 44.42 / 42.55 →
46.53 / 47.06 (43.5 → 46.8, **+8%**) — both runs of the moved split above both runs of today's, on both kinds. Prose
gained more than the stage-time ceiling (+8-9%) predicted, so the drafting side costs this node more than ~14 ms a
forward on prose; flow20 (6 moved) was dropped from this sitting for time — the min-max search, not a fixed
offset, should find the point. One request per kind per arm: the DP is built and A/B'd in ONE binary.
Per forward, from the `DSD: a tree that flowed is complete` lines (`forwards`, `drafting_ms`, `near_ms`,
`here_ms_a_forward`, `far_said_ms_median`): drafting a steady **12.5-14.6 ms** both ways; this node's layers 21.7-24.2
(26) → 19.4-20.2 (23), ~0.88 ms a layer; this node's stage 34.3-38.8 → 31.9-34.4; the far end said 31-45 → 30-49
median (least 21-28) — its forward barely rose with 3 more layers. So the bottleneck WAS this node's stage, and the
drafting it carries is the missing planner input (~35-40% of the stage).

**And 6 layers moved is WORSE — the far card has a cliff** (2026-11-27 04:18-04:31Z, `real_link_bal314/`, v0.3.314
both ends, ABBA flow23/flow20/flow20/flow23, AU one range wholly on its card every poll): flow23 prose 19.90 / 17.77,
code 45.11 / 39.81; **flow20 prose 13.58 / 14.29, code 33.33 / 40.51** (−26% / −13%). The far end's forward was flat
from 22 to 25 layers (far said 27-35 ms median, longest queue 7-21 ms) and collapsed at 28 (24-70 ms median, longest
queue 27-541 ms) while this node's stage fell to 25-30. So a far stage priced LINEARLY from the planner's per-layer
figures would move ~8 layers on this link — past the cliff, slower than today. **Revised design**: balance on MEASURED
stage times, not priced ones — move a layer off the drafting node only while the far end's flow figures stay unqueued
(`far_queue_ms_most`, `far_said_ms_median` against `here_ms_a_forward`), and back when its queue grows (PipeLive's
re-partitioning as the bottleneck drifts, arXiv 2604.12171; a closed loop, Petals' `MOVE_AT_MOST`-style one step at a
time). The open-loop min-max over priced stages (PipeDream) is the wrong first build here.

**Built (2026-11-27) as that closed loop**: `FlowBalances` steps this node's leading layers one at a time — the
stages say which way (four flows' median of far said ÷ here a forward: under 0.97 shed, over 1.10 back), the flow's
wall time a forward, like for like by reply kind, says whether the step stays (3% slower than the cut it left →
undone, not tried again for 30 min); `cut_for_the_flow` re-cuts the plan `route_each_tail` chose — same machines,
fewer layers here or more, never past the room this node keeps for its drafter — and never decides the tail; A/B
`SWARMLLM_FLOW_BALANCE=0`. Rule `arch-scheduling.md` § "A flowing split is cut where its flows balanced", evidence
`docs/invariants/scheduling.md` § same. The first real-link A/B (`real_link_bal504/`, 05:53-06:27Z, a first version
deciding on the ratio, a far-cut trigger and a 30 min floor) showed the sum's [0,20) already as fast as 21, and a
noisy step to 22 held 5% slower — hence the wall-time verdict. Its A/B (`real_link_bal504/`, 06:52-07:23Z, ABBA
off/on/on/off, 68 of 68 replies served): prose 18.11 / 18.63 off against 18.53 / 19.10 on, code 42.09 / 42.15
against 41.37 / 42.04 (four a arm) — neutral, as it should be where the sum's cut is already balanced; arm 2 tried 21,
measured it slower and went back to 20 (and re-cut eight of the sum's later [0,21) plans to 20), arm 3 kept 21,
which ran as fast. **Residual**: the gain case on a real link — a day the far end queues at the sum's cut (bal314's
20, −26%) or a sum that loads this node (bal313's 26, +21% at 23) — has not yet been met by the loop itself; read
its `DIAG: a flowing split moves a layer` lines on the next split runs that show either.

**Design if it wins**: price a flow-capable plan by its bottleneck — the slowest stage's forward, this node's drafting
counted on the stage that drafts — and break ties by the sum, so rounds and a single segment price as today. The
layer search is a shortest path over a layer graph today; a bottleneck objective is the classic min-max partition
(the DP below), run beside it for plans that will flow, the cheaper by the flow model kept, logged both ways as
`chain_cost_ms` is now. Prior art: PipeDream's partitioner minimises the slowest stage with a DP over layers and
machines, A(j, m) = min over i of max(A(i, m−1), T(i+1..j)) (Narayanan et al., SOSP 2019, arXiv 1806.03377); Hyperion's
HypSplit-DP solves the same min-max over a multi-tier network; HexGen (2311.11514) and Parallax
(2509.26182, which our search follows) size stages by DP too, Parallax for LATENCY — the sum, right for rounds and the
reason our search sums; PipeLive (2604.12171) re-partitions as the bottleneck drifts.

#### #461 — A peer's split that asks a computer for a WIDER range replaces its all-card copy with a mostly-processor one, which then serves every narrower request too
`P1` · memory / admission · **OPEN again** — recurred 2026-12-23; 2026-11-15 (growth half v0.3.292; placement v0.3.299; split promotion built 2026-11-28) · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #461 · related: #3 (j12), #3 (j13), #449, #458

**Now:** Found on the real link: AU's [26..48) all-card was replaced by a [20..48) with 10 of 28 layers on the card;
forwards fell to ~1,000 ms (19.6/44.9 -> 3.2-3.7/8.3 tok/s). Fixed: the growth ladder steps aside for an idle worker
whose spawn range the new range takes in (v0.3.292, 7.56 -> 35.25 tok/s); an up-front refusal where a range would swap
a card copy for a slower one (`replacement_keeps_the_card`, v0.3.297-alpha); a range not starting the model puts the
processor on its FIRST layers (`hybrid::RunPlace::Start`, v0.3.299, bit 45 `PROCESSOR_RUN_FIRST`); a PARTIAL overlap
is placed afresh (11-25); a split moves for a split that at least doubles its card layers (11-28). Field 11-30 (14B,
AU [12..38)): 11 of 26 on the card at load, all 26 after ~4 min idle, so the split promotion appears to fire. Not yet
seen on the real link for the placement and overlap changes (need the far computer on a carrying release).

**It recurred 2026-12-23 23:53-23:59Z** (14B, `[8..48)` on Australia's 12 GB card, v0.3.358 there): 2,489 MB free when it loaded, so 3 of
40 layers on the card and 8.1 ms a layer; 10,362 MB free from the first reading (23:55:45Z) on, and still 3 of 40 over six more replies in
three minutes. The split wrote 7.9-9.0 (code) and 4.8-5.3 (prose), the laptop alone 12.6-15.5 and 12.7-13.7. Loaded afresh four minutes
later with 12,040 MB free: 40 of 40, 0.59 ms a layer, 35.9-53.8 and 20.2-22.6 (`~/swarmllm-gate/deep/fr/real_link_n1224a`, `peers_seen.jsonl`).
What held the card at the load is not known. **Why it stayed**: the slow first reply made the planner here take 26 layers, so every later reply
asked `[26..48)` of the `[8..48)` held, and an ask for less than a copy holds was refused the move before the card was read (#3 (j12)). Fixed
2026-12-24: the replacement is spawned for ALL the old copy held, one run, and serves the slice from it (`promotion_spawns_for`;
`docs/invariants/memory.md` § "A promotion never narrows what a worker holds"). A/B `SWARMLLM_NARROW_ASK_PROMOTION=0`.

**The rig here (2026-12-24, 01:06Z)**, `split_rig.sh overlap`, `OVERLAP_STEPS="split free narrow narrow"`, a 7B, both arms twice: the far part of
a step 31 / 29 ms without the move, 8 / 8 with it, one 1.1 s load. **Next:** the real link once Australia runs a release with it: its `card_layers` must reach the whole slice in a session whose replies ask it for less.

**Keep:**
- Left: held ranges with a hole between them still move only when all of them are asked for; (4) a range widened at its END still loses held layers and is refused
  up front; a far segment ending the model copies the hidden state up, down and up again (llama.cpp's order copies
  once); a worker IN USE still takes a wider range as a split and the daemon keeps charging the dropped range's base.
- Seen 2026-12-23 (AU on v0.3.358, Gemma 4 26B `[6..30)`): 2 of 24 layers' experts on the card at load (5.5 GB free), still 2
  over three later requests with 7.8 GB free. A guessed round there costs 308 ms against 172 plain. Its header allows a bank
  (`bank_shape`: Q4_K + Q5_1, 8 of 128 picked, 3.7 MB a slot, so 16 slots in each of 24 layers are 1.4 GB), so what is left is the
  machine's side: by use asks the machine to keep EVERY routed expert (11.4 GB here), by layer only those of the layers it keeps.
  The MIX (whole layers on the card until the rest's experts fit the machine, a bank in each of the rest) was built 2026-12-24,
  and a move is weighed by the work the card does (`layers_worked_by_the_card`). Here (30B-A3B Q2_K, 8,500 MB of RAM allowed, 40 layers
  banked at 31-39 of 128 slots, 8 whole; new / old / old / new): prose 42-46 tok/s against 24-32, a first code or edit reply 27-31 against
  22-33, but **a reply copied from an earlier one 33-41 against 41-53**. Why is open. A round of more than 8 tokens
  leaves the bank alone and works its banked layers on the processor (`BANK_MOST_TOKENS`), but holding rounds to 8 changed nothing: 7 guesses /
  as built / 7 guesses, repeated code 37.4 / 41.6 / 39.7, a repeated edit 38.0 / 44.1 / 47.1 tok/s. **The copies are a suspect,
  not the cause shown** (2026-12-24): a repeated code reply copied 17,029 experts (27.7 GB, ~4.3 s of bus in 8.4 s from request to end), but
  a repeated edit copied 12,679 in 5.1 s and repeated prose 6,611 in 5.3 s, so time does not follow them; and `expert-ahead` (item (5) in the
  archive) cut a reply's copies by two thirds and lost 10-12%. That was before the launch cuts of 12-12, so ask again first: one reply at
  `SWARMLLM_EXPERT_SLOTS` 40 / 30 / 40 says what a copy costs now. Not a lever either way: which expert to drop. On the recorded trace
  (`examples/expert_locality.py`'s, 40 slots) decayed frequency saves 4% of LRU's misses, 8% at 24 slots; a rule that knew the future 47%.
  At 7,000 MB the slots fall under the threshold and it places
  by layer, as before. Read on Australia's computer 2026-12-31 (v0.3.370, `[4..30)`, 11,946 MB free at the load): `card_layers` 13 of 26, which is what
  13 whole layers read as and what a bank of half the experts does too, and no bank told of: a worker told of one only at the end of a reply it WROTE, and a
  split's part writes none. Fixed 12-31 (`WorkerMsg::ExpertBanks`); which of the two it is shows once that computer runs a release with it.
- Left: a far computer that two shapes use in turn reloads at each switch (2.4 s on the 7B); their union would serve
  both as views, but `view_of` refuses Gemma 4 E2B/E4B.
- A/B `SWARMLLM_PROCESSOR_RUN_FIRST=0`, `SWARMLLM_REPLACEMENT_KEEPS_CARD=0`,
  `SWARMLLM_GROWTH_ACROSS_HELD_RANGE=split`, `SWARMLLM_SPLIT_PROMOTION=whole`.
- Prior art: llama.cpp offloads the LAST `n_gpu_layers`; Petals holds one contiguous span; Kubernetes' scheduler
  preemption never evicts for equal or lower priority; Ollama `needsReload`.

#### #458 — A range grown onto a card worker that its loader then refuses pins the WHOLE model to the processor
`P3` · memory / admission · **PARTIAL — the double head FIXED (card-checked 2026-11-16); residual (1)-(2)** — 2026-11-15 · found on the real link (`real_link27d.sh`, `TAG=c2h1115b` and `c2hfresh1115`)

**Seen** (both runs, this node's 8 GB card with ~2.8 GB held by other programs, Qwen3.8-27B, a split that starts and
finishes here): the daemon admitted `[0..15)` (4,997 MB); the worker kept the file's guess head beside it (994 MB of
output head + the 227 MB next-token block, `budget_left_mb=280`); the daemon grew the same worker by `[63..64)` at
one average layer (261 MB, headroom 144); the loader, reading 1,261 MB free against 1,336 MB of weights — the layer
AND a second copy of the head — refused with `NO_KV_CACHE_ROOM_MARKER`, a permanent card failure: the worker was
killed and the model pinned to the processor for 120 s; the retry ran at ~148 ms a round against ~15 on the card.
**Fixed 2026-11-16 (v0.3.293-alpha) — fix (c)**: a model process holds ONE copy of the head. The
worker lends the head a loaded range holds to the next load (`split::OutputHeadLent::of`, in `ensure_model_loaded`
before any covered range is dropped); a range ending the model uses it as its `output` and leaves its bytes out of
the card's room, and a first segment borrowing it for its guesses uses a last range's (`split::lent_output_head`:
only the file's `output.weight`, quantized, same type, shape and device). On a card the borrower runs on the
LENDER's device (`split::device_of_the_lent_head`, asked first by `loader::load_device`): every load had built its
own `CudaDevice`, with its own stream, so the fix's first card build refused every lend (gotcha #1118) — and "same
card" would have read and freed the head on two unordered streams. **Measured** (`real_link27d.sh`
`TAG=share458c`, 2026-11-16 06:14-06:38Z, this node `[0..13)` + `[63..64)` — two layers fewer than 11-15, so the
daemon admits the growth on a card ~260 MB tighter than then — AU `aa3d1e66` `[13..63)`, 540-580 ms, one binary,
A/B `SWARMLLM_SHARE_OUTPUT_HEAD=0`): **off** 2/2 arms refused at `[63..64)` (`weight_mb=1336`) and pinned, every
request on the processor — first word of the warm-up 16-30 s, prose 1.44 / 2.76, code 1.58 / 3.49 tok/s; **on** 0/2
refused, "The output head this model process already holds serves this range too" both arms, `[63..64)` loaded on
the card at 320 MB on `DeviceId(2)` (the first segment's), prose 5.74 / 4.91, code 6.16 / 5.06 tok/s, first word 2.0
s — level with the hand-off to AU in the same sitting (4.90 / 5.52). Replies coherent; they part from the processor
arm's at 218-248 characters, a card's usual near-tie. Test
`a_range_ending_the_model_shares_the_output_head_its_process_holds` (red with the switch off; it cannot see the
device half — `Device::Cpu` always matches). Prior art: vLLM's EAGLE/MTP drafters share the target's `lm_head`
(`Llama4ForCausalLMEagle` skips its own); llama.cpp's MTP reads `model.output`; one CUDA backend per device in
llama.cpp, vLLM's drafter on the target's stream. Evidence: `docs/invariants/memory.md` § "A model process holds one
copy of the output head".
**Left (hypotheses, not seen since the fix):** (1) a worker holding NO head (the guess head not kept — on 11-16 at
`[0..15)` it missed by 16 MB — and no block drafter) still grows an end range charged one average layer while its
loader reads the head too; a charge that adds the ends' tables needs the worker to say whether it holds the head
(the daemon cannot tell). (2) Any loader refusal of a growth is still fatal for the worker's other ranges; under
"Start and finish on this computer" a plain refusal fails the request unless the re-plan frees the first segment's
room (the loaded `[0..k)` stays — a view of it frees nothing, #449). Seen beside it, same day: at `[0..15)` the
daemon's LIVE budget (5,182 MB, its worker's CUDA context counted as another program's) refused the growth before
the loader ran, and the rig's pretended holdings left the re-plan no route — a rig shape, the swarm's AU holds every
part.

#### #454 — A long prompt on a split sized for a typical conversation is refused by megabytes, not reloaded with fewer card layers
`P3` · memory / scheduling · **FIXED for a whole model (card-checked 2026-11-15); residual (2)-(3)** — 2026-11-15 · from a field report (AU, 12 GB card, Qwen2.5-14B at 47/48 on the card)

**Seen:** first word 4.4 s at 2,066 tokens, 188 s at 4,072, 338 s at 7,064, refused at 9.5k. At 4k the card worker
evicted its saved prompts (`needed_mb=382 freed_mb=395`) and ~250 ms later a worker loaded the model on the
processor (`device=Cpu`) and ran the prompt there. **Part fixed 2026-11-15** (gotcha #1105): the eviction counted a
split's saved prompt whole as card memory; now the admission evicts only for room the card really gets back.
**Built 2026-11-15 (the reload):** 47/48 is a WHOLE admission that its load's own reading split to keep a TYPICAL
conversation (`fit_whole_placement_to_the_load`, #322 — `KvCharge::Typical`, 4,096 positions); a split admitted
short of the room is sized for the full context already (`card_kv_bytes_of_split`). Now a generate refused as too
long for such a placement (`Shortfall::TooLong` only — never one other conversations or programs cause) tells the
daemon the room it wanted (`WorkerMsg::PromptRoomWanted`, gated at the sender, gotcha #765); the pool remembers it
30 min (`LongPrompts`, rounded up to a multiple of 4,096), retires the worker where a load fitted to it keeps more
and no other request uses it (`make_room_for_a_longer_prompt`), and `generate` asks again once before the first
token. The new load is admitted as before and fitted to the prompt by its own reading (`whole_placement_kv` →
`KvCharge::LongPrompt`): fewer card layers, or whole where the machine cannot take them — never a model that stops
loading. Never a loop (the same prompt wants no more than the new load keeps). A/B `SWARMLLM_LONG_PROMPT_RELOAD=0`.
Tests: `a_whole_placement_fitted_to_a_long_prompt_keeps_room_for_it`,
`a_refused_long_prompt_retires_the_worker_only_where_a_reload_gives_room`. **Prior art:** Ollama reloads a runner
whose `num_ctx` is shorter than asked (`server/sched.go` `needsReload`), its GPU layers fitted to that context
(`llm/memory.go` `EstimateGPULayers`); llama.cpp `common/fit.cpp` (`--fit`) brings the context down to 4,096 before
layers leave the card — our first load does that, and a longer prompt asks for the room back.
**Card check, run 1 (08:01Z):** Llama-3.1-8B, context 16,384, a 15,283-token prompt. The reload FIRED: the prompt
was refused at 32 card layers and loaded again with 31. The reloaded load then ran 100 MB short during the prompt's
first forward. Its placement had been filled to the load's line by the weights and that prompt's cache, and nothing
was left for the forward's buffers. Fixed: a load fitted to one long prompt keeps `FORWARD_BUFFER_RESERVE_BYTES` off
the line too (`hybrid::SplitCard::for_one_long_prompt`, `docs/invariants/memory.md`).
**Card check, run 2 (08:19Z, the same rig with that fix, `~/swarmllm-gate/ab-1115/longprompt_swap.sh`):** PASS.
Both long prompts (15,285 and 15,248 tokens) were ANSWERED after one reload: refused at 32 card layers, loaded again
with 29 (layers 3..6 on the processor), asked again. With the reload off (`SWARMLLM_LONG_PROMPT_RELOAD=0`) both were
refused, as before. The short prompts were answered in both arms. Slow, though: first word 135 s and 101 s, the
prompt pass alone 81 s and 63 s — #456 and #457, one cause (the pass read in one forward), closed 2026-11-15.
**Left:** (2) a split's peer segment refused mid-prefill still records no `layers_fitting` (#263 records it only for
the up-front admission) — the reload covers the whole-model generate only; (3) what loaded the processor-only copy the
report saw is NOT found in code (traced 2026-11-15: `cpu_reason` never reads a refusal).

#### #455 — A split's saved prompt is planned against the card alone; its processor share is bounded only afterwards
`P3` · memory · **OPEN** — 2026-11-15 · from the pre-release review of #454's partial fix (gotcha #1105)

`model_worker::room_beside_live` plans a snapshot's positions in the model's own memory (`model.kv_home()`, the
card for a card/processor split) with that memory's growth per position. The snapshot copies every layer, so its
processor layers' copies (f32, ~0.16 MB a position on a 14B 28/20) land in machine memory unplanned. Before
gotcha #1105's fix the whole snapshot was charged to the card, which bounded them by accident. Now they are bounded
by the cache's own 2 GB beside live caches (`PrefixCache::most_beside_live`) and by the next machine-side claim, which charges
`external_in(Host)` and asks the evictor for that memory. Not seen to fail. **Build:** plan the room in each memory
the model charges (`SplitModel::kv_homes`) and keep the fewest positions, the eviction in the memory that binds.
**Prior art:** vLLM's CPU offload sizes its own block pool apart from the GPU's (`--swap-space`).

#### #376 — A near-full card loses a split's drafter to the processor: the planner's room for it is about a layer too generous
`P2` · memory / scheduling · **PARTIAL** — 2026-10-30, narrowed 2026-12-16 · history: #275, #342's residual

**Narrowed 2026-12-16 (released in 0.3.348): this node's ranges are weighed as they load.**
`NodeCandidate::range_weights` is built for this node too, in its cost curve's layer
(`ModelProcessPool::layer_price_for_planning`), and `charge_in_bound`'s local arm adds
`excess_layers` beside the held ranges — the "What it takes" below, for every reader of the
plan's charge. Field read that forced it: a re-plan (request `88b8516a`, 06:22Z) gave this node
Qwen3.8-27B's last layer on room for 2; its loader refused 1,405 MB after a peer had loaded its
part for 57 s. Tests `this_nodes_candidate_weighs_a_range_ending_the_model_with_its_head`,
`this_nodes_range_ending_the_model_is_weighed_with_its_output_head`; A/B
`SWARMLLM_LOCAL_RANGE_WEIGHTS=average`; evidence `docs/invariants/scheduling.md` § "A peer's range
is weighed as what it loads" (the 2026-12-16 correction). Prior art: llama.cpp's `common/fit.cpp`
prices the output layer whole on the last device. **Left:** arm 6's card check below — a tail
here beside the drafter is now charged its head, which should leave the guest its room.

**Shipped (the arithmetic):** where this node's first range is weighed beside a guest,
`ModelProcessPool::local_layers_leaving` now walks the room down until the FIRST range — priced
by the estimator as the spawn charges it, token table and its dequantized copy included — leaves
the guest's room (`first_range_priced_beside_guest`; a grown range is charged at the average, as
`growth_figures` charges it). llama.cpp's `common/fit.cpp` sizes a fit by the tensors each layer
holds for the same reason. Test `room_beside_a_drafter_prices_the_first_range_as_its_spawn_does`
(a 48-layer target, a 1.7B guest: the room's last layer admits the guest, one more refuses it) —
red with `SWARMLLM_DRAFTER_ROOM_FIRST=average`. **Left:** the card check — arm 6's shape, the
drafter on the card and `room_for` one lower. Tried 2026-10-30 15:00Z (`real_link.sh`, TAG `room376`,
main's card build, four arms alternating with and without the old pricing): with this boot's free
card memory both pricings gave `room_for=Some(27)` against the plan's 25 and the drafter loaded on
the card in every arm (prose 5.85-7.41 / code 14.9-19.9 tok/s), so the margin never came up. The
check needs the margin made: a `[resources] max_gpu_vram_mb` sweep in ~50 MB steps around arm 6's
6,333 MB budget, both pricings at each.

Rig `bigsend` arm 6 (2026-10-30, `~/swarmllm-gate/deep/fr/real_link_bigsend/H_6_dsdflow.log`):
Qwen2.5-14B split [0,12) + [35,48) here, [12,35) on the AU peer. The planner left room for the
0.5B drafter (`Leaving room beside this node's layers for the drafter ... room_for=Some(25)`),
the plan took all 25, and the drafter's spawn refused the card by 23 MB (`committed_mb=5390` +
`estimated_mb=966` against `vram_budget_mb=6333`) — so the reply ran the stream on the
processor-held drafter at 3.55 / 8.39 tok/s (prose / code) against 6.65 / 14.98 in arm 1 an hour
earlier. The only difference: 70 MB less free card memory at boot (6,967 against 7,037). Nothing
refused, so nothing re-planned (`note_local_memory_refusal` covers the TARGET's load, not a
guest that quietly goes to the processor).

Cause (root-cause read of both paths, figures from the logs, UNDETERMINED until the toggle): the
room is cut from `process_pool::cost_curve_of` — the whole-model line priced as a MIDDLE segment
(`head_bytes = 0`, the tables spread evenly, #342's residual), fixed term ~261-322 MB — while the
spawn charges this node's first range with its end's table through the estimator (`is_first`),
an effective ~515 MB for the 25 layers. Arm 1's bound of 26 would ALSO have been refused (by
~157 MB); 25 fitted there by 38 MB. "This node is unchanged (its loader prices its own ranges)"
(#353) holds for the target, whose refusal re-plans, not for the guest.

What it takes: price the room-leaving pass's local ranges as the spawn will — the tables at the
ends this node's ranges hold (`RangeWeights::excess_layers`, as a peer's are, #353), or the
estimator's own figure for each candidate range — then check that arm 6's `room_for` drops to
24 and the drafter lands on the card. First measurement: `segment_cost_curve` against
`estimate_gpu_footprint_mb(14B, Some((0,12)), …)` on the real header.

#### #380 — A split's first token waits a round trip for its peers' memory answer before this node reads its own layers
`P3` · perf-split / first token · **OPEN** — 2026-10-30 · history: #252 (b), #263

The 70B over the TH↔AU link, warm (`swap378.sh` ask 2, 14:16:43Z, main's build): the plan was
ready at 43.778; `admit_segments_up_front` asked AU whether the 43-token prompt fits and waited
for the answer (402 ms, one round trip) before anything ran; this node's [0,16) then read the
prompt (~0.94 s, to 45.305) and AU's [16,80) answered at 49.108 — 5.4 s to a first token, of
which the wait is ~0.4 s (7%). On a 14B flow over the same link (~1.2-1.8 s first token) it is a
quarter. The ask answers before this node's own pass would end, so the two could overlap: the
peer ask spawned, this node's first segment run meanwhile, and the verdict awaited before the
first SEND to a peer segment, a refusal re-planning as now (`note_peer_prompt_refusal`; the
local pass's cache released as a refusal at the peer's forward already is). What it takes: every
path that sends a prompt to a peer awaits the one verdict first (the rounds, the stream, the
flow, the boomerang — "one invariant, N paths"), so the wait belongs at the choke point of the
first peer send, not in each loop; vLLM's `can_allocate` precedent (the module doc) still holds,
since the question allocates nothing. A test: a refusal after the local pass re-plans with the
peer held to what fit and the reply is the same; the first token earlier by the ask's round trip.
Sized 2026-10-30: the saving is the smaller of the round trip and this node's own pass before
its first peer send — ~0.4 s of the 70B's 5.4 s first token (under 1% of a 96-token reply), but
only ~50-100 ms on a card head with a short prompt, against six send sites in the prompt pass
(the plain forward, its stream encoding, the pieces, the failover, tensor-parallel, the kept
prompt). Parked behind #381, which is where the 70B's time goes.

#### #381 — A refused guess leaves a far processor idle for a round trip: send it the likely restart beforehand
`P3` · perf-split / 70B · **BUILT, OFF BY DEFAULT — measured even on the 70B, parked** — 2026-10-30 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #381; #149, § 8.2's tail skip, SSD (2603.03251); evidence: `docs/invariants/network.md` § "A likely refusal's restart is at the far end before the refusal"

**Now:** Built 2026-10-30: `LayerForward::stream_branch` (trailer `0x13`, `features::STREAM_SPARES`, bit 35), the far
end's `forward_streams` admission (always on), and the coordinator's `dsd_stream::send_spare`, priced since 10-31
(`dsd_stream::spare_pays`). Off unless `SWARMLLM_STREAM_SPARES=1`: on the rig the stream ran 14-18% slower unpriced,
and on the 70B (this laptop + Australia's RTX 3060, v0.3.264, 10-31) priced spares were even, 2.46 vs 2.49 tok/s mean
(a spare costs this node ~300-345 ms while arrived answers wait 1.1-5.0 s a reply); the replay had said 1.07-1.10x.

**Next:** Parked. Reopen only where a restart costs this node clearly more than one far check, or with a spare that
costs it nothing while answers wait. Spare work 2-4 (spare drafted in the chunk's own calls, sampled replies,
runner-ups on the card path) is worth building only after live spares pay.

**Keep:**
- Where a 96-token 70B reply goes: ~63% is restart cycles, ~35% is the far computer idle (~0.73 s a restart, 19-24 per
  reply).
- A spare is right 60% of the time among the drafter's misses (74.3% top-1); one at the weakest guess catches 28%.
- A/B: `SWARMLLM_STREAM_SPARE_MIN` (fixed-floor control). Prior art: SSD/Saguaro (arXiv 2603.03251) pre-drafts on ONE
  machine; PipeInfer cancels stale work; neither leaves the restart at the far end.

#### #322 — A range grown whole onto a live card worker can be left no room for a conversation's cache
`P3` · memory · **OPEN (residual)** — 2026-10-20, raised 2026-11-04, spawn half closed 2026-11-04 (§ Closed) · history: field reports 2026-10-19 (a tester, RTX 3060 12 GB, v0.3.244, request `3acb5624`) and 2026-11-03 (a tester, 12 GB card, v0.3.270, Qwen2.5-14B)

**Left (2026-11-04)**: a model SPAWNED whole is weighed against its load's own card reading and
split before it loads (§ Closed, #322). A range GROWN whole onto a live card worker (`grow_worker`
→ the room) is not: the worker's reader owns its connection by then, so the spawn's
`ReadCardFree` cannot be asked, and the growth weighs the room alone. The 10-20 case below (a second
local range, L42-48, admitted with 114 MB of headroom) may be that. A reading asked through the
reader actor would serve it; nothing has been seen since. Also left: the refusal's advice blames
other programs when this node's own weights fill the card.

The first request after a cold load of Qwen3-30B-A3B (this node L0-14 and L42-48, a peer
L14-42) failed after 46 s. The second local range (L42-48, 2,262 MB) was admitted to the card
with `headroom_mb=114` (`committed_mb=5595 budget_mb=7971`), and its worker's cache budget then
read 0 (`budget_mb=0 load_time_budget_mb=187 short_by_mb=40`); the re-plan found
`layers_that_fit=0`, and the owner was told to close other programs though nothing else held
the card. The same plan answered 49 s later, in 1.3 s; in the cold run after it the range was
admitted with `headroom_mb=385` and answered. Lead, UNDETERMINED: the pool admits a range
(`card_verdict`) without the worker's own cache margin (`device_free_margin_bytes`: the larger of
5% of the card and 256 MB, ~600 MB on 12 GB), so a range admitted with less headroom than that
loads with no room for any cache; why the headroom was 114 MB once and 385 MB a minute later is
not known. Next: log the card reading (`device_free_and_total_bytes`, the pool's reusable bytes)
at the refusal at `info`, then decide whether `card_verdict` charges the margin (the spawn's
ladder would split the range instead of loading it with no cache). The refusal's advice also
blames other programs when this node's own weights fill the card.

**2026-10-28, the split half closed (#364), this half left.** The line the loader holds a card
to is `kv_budget::weights_and_caches_room` — weights and caches within 85% of the free memory
the load reads, the rest kept back, the cache given nothing past it — and #364 made both split
placements fill that share (`hybrid::split_room_bytes`). A model or range admitted WHOLE is
still weighed as `estimate_gpu_footprint_mb` (weights + the cache at `ADMISSION_KV_CONTEXT` +
320 MB) against the budget (free memory less a 5-10% reserve, 512-2048 MB), so weights between
85% of free memory and the budget less the rest are admitted and then refused at load, the
model pinned to the processor: on a 24 GB card, a 32B Q4_K_M (19.85 GB) beside 1 GB of other
use. Next: the admission's verdict asks the loader's line too, for the weights the card would
hold — one predicate for `card_verdict`, `fits_in_budget` (the planner) and the promotion — and
a refusal of that kind goes down the spawn's ladder to a split.

**2026-10-28, later: the admission half of that "Next" is WITHDRAWN — it would split models that
load whole today.** Checked against this node's own loads before writing it. The pool's room (budget
less charges) is not the free memory the load reads, and the line sits inside that difference: the
10-18 12:19:49Z GLM-4-9B whole load was admitted at 6,354 MB into a 6,490 MB room, read 7,149 MB
free at load (659 MB more), held 5,872 MB of weights — 82% of what the load read, 90.5% of the room
— and got a 5,239-token cache, more than the 4,096 admission charges. The loader's 85% applied to
the room refuses it whole whether it is asked of the estimate less the process (6,034 > 5,516) or of
the weights alone (5,872 > 5,516): the model would be split onto the processor. An optimistic
stand-in (room + reserve − the 320 MB context) is not safe either: on the field report's 12 GB card
(#364) the load read only 494 MB more than the room (11,384 vs 10,890), less than that stand-in adds
for any reserve over 814 MB. The room cannot carry a line this sharp; only the load's own reading can.
**And the gap has never been observed here**: all three whole-card refusals in this node's log
(Mistral 7B 09-23 11:17:58Z, Gemma 2 2B 09-24 09:57:05Z, GLM-4-9B [1..39) 09-26 11:39:50Z) were
admitted with 1,401, 3,116 and 3,888 MB of headroom — the card was taken between admission and load
(rig nodes on this machine those days), which no admission rule sees. llama.cpp decides the same
question with the load's own reading, by fitting first (`common/fit.cpp`, `--fit` on by default, a
1 GiB margin, context shrunk before layers move off the card). **Next (rescoped)**: the loader's
refusal of a WHOLE placement (`PermanentGpuFailure::NoKvCacheRoom` on a worker with no card split)
sends the model down the spawn's ladder to the split rung, sized from a fresh card reading, instead
of pinning it whole to the processor (`classify_worker_error` → `cpu_pins`); the mark lifts
where the pin does, and promotion counts it as a reason still holding. A refused split keeps the
processor pin. P3 still: three refusals in five weeks, all during rig work.

**2026-10-28 (#365): the card reading this needs is asked at the spawn now.** A split's spawn reads
the card before its load (`DaemonMsg::ReadCardFree` → `WorkerMsg::CardFree`, the loader's own
figure) and re-sizes the split on it (`refit_split_to_the_load`). A whole placement can ask the same
reading and go to the split rung BEFORE its load when its weights cross the loader's line, rather
than after a refusal — the case above, decided where the charges are still the spawn's.

**2026-11-04: seen in the field on every long prompt — raised to P1; the re-plan half fixed.** A
tester's 12 GB card (report of 2026-11-03, v0.3.270): Qwen2.5-14B admitted WHOLE on the pool's
budget, and the loader's line (85% of what the load read, less the weights) left about 251 MB for
conversations — a 2,588-token prompt refused in 0.2 s, `route=local`, while five connected
computers held the model. That refusal came from the fast path, which never re-planned; it now does
(`streaming::router_to_replan`, `docs/invariants/scheduling.md` § "A re-plan is warranted by a changed
fact"), so such a request is served by the other computers. The fix for a computer with no peers —
a whole placement split before its load from the card reading #365 added — closed the same day
(§ Closed).

#### #291 — A running split worker's further room is not offered to the planner, nor weighed for promotion
`P3` · memory · **OPEN** — 2026-10-16 · history: what #265's fix left

Since #265, a live card worker that cannot take a range whole takes it across the card and the
processor (`charge_segment_as_split`), so report #037's plans now run. Three narrower things are
left. (a) The planner still bounds a running worker by the card's room (`parallax::local_fits`),
so such a plan is found only on the relaxed `LocalUnbounded` rung; a separate allowance for one
further split run would find it first, but gotcha #806 is the trap (an allowance that holds for
one loader call handed out for every call). (b) A worker spawned whole on the card that grew a
split range keeps `card_split: None` on its handle, so `short_of_the_card` and promotion never
weigh it — the range stays split after the card frees until the worker is retired or unloaded.
(c) A later range's processor-held caches are bounded inside the worker by the spawn's grant
(`--kv-budget-bytes`), else by the machine; the pool charges them, the worker's own ceiling is
not raised. None of these fails a request. Next, if a field report shows (b) or (c): keep each
range's placement on the handle beside its charge (`RangeCharge`), and have `short_of_the_card`
read it.

#### #256 — On WSL, `nvidia-smi` waits for a busy card, so a reading taken mid-reply is "unknown"
`P3` · memory · **OPEN** — 2026-10-12 · history: #244's fix (archive § "Closed after 2026-10-02" → #244)

On WSL2 with the card busy, `nvidia-smi` waits in the graphics driver. Thread samples show it in
`dxgvmb_send_sync_msg` and `dxgprocess_close_adapter`. In the 12h rig shape (two nodes and their
model processes on one card) a call made mid-reply lived 20.9 s, and the 10 s bound returned
"unknown". Before #244's fix the same call lived 2.4 s, because the wait stalled the node's network
task, the split's work stopped, and the card went idle. Over a week of ordinary use the live node
hit the bound once (2026-10-05, 13 s). What it costs: a capability broadcast advertises no room for a cycle, and admission
charges no other program. If one call is held 60 s, `graphics_driver_not_answering` sends NEW
workers to the processor until it answers. Not seen outside the rig. Next: read memory through
NVML in-process with one handle held open (what `nvidia-smi` does inside, without a process start
and adapter close per reading — the closing is where it waited longest). Then the 12h shape with
the thread sampler (`examples/thread_sample.py`).

#### #252 — `/v1/models` advertises a context the card cannot hold
`P3` · memory · **PARTIAL — (a) parked; (b) (1) parked** — 2026-10-12 · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #252; report #035 (a tester, RTX 3060 12 GB, v0.3.234)

**Now:** Done: the refusal names the longest prompt that fits (`model_worker::longest_prompt_that_fits`, v0.3.236);
while the model is loaded whole here and no connected holder could take part, `/v1/models` reports what this node's
memory holds (`api::openai::context_served_here`, `WorkerMsg::ContextFits`, v0.3.237; field-confirmed by report #036:
8,192 before a load, 5,600 loaded); the coordinator asks each peer whose segment runs after other work before the
pass, and a "no" holds that peer to the layers it said fit (v0.3.244). Parked: (a) the declared figure stands with no
worker loaded; (b) (1) a gossiped figure.

**Next:** Nothing. Reopen (a) if a report names a client that sizes prompts from `/v1/models` (Open WebUI, LibreChat,
Cursor, Cline do not); reopen (b) (1) with a field refusal of a peer's segment (the 10-18 refusal was fixed by the
up-front ask).

**Keep:**
- Never shorten the context itself (`arch-worker-memory.md` § "A card's KV budget is kept whatever the context
  setting").
- (a) needs a pre-load figure from the loader's own arithmetic, not a cached last figure (it would under-report once
  the card frees up); a figure below the truth makes SDK-style clients drop context silently.
- Not folded in: the planner charges a peer the prompt's positions where the peer admits `kv_cache_reservation(prompt + reply reserve)`;
  no rig has shown "the peer refuses, the re-plan gives the excess to another, 200".

#### #187 — Head-room admission prices load and runtime on two different bases
`P3` · memory · **PARTIAL** — 2026-08-08 · history: archive § "Head-room admission: two things the live test found"

The claim arithmetic is fixed (`kv_budget::positions_to_allocate`). `kv_budget.rs` bases runtime
head-room on free card memory (`mem_get_info`, `kv_headroom_bytes`) while the load-time estimator uses the
contribution-derived budget; nobody tried to reconcile them, and no end-to-end refusal under
real pressure was ever constructed. Put both on one number, then occupy card memory before a
load so the estimator passes but the runtime budget binds, and watch the refusal. Narrow
(multi-model or another program on the card); the guard is a backstop.

Measured 2026-10-07 (the v0.3.230 gate's GLM-4-9B step, freshly booted card): admission charged
6514 MB including 4096 tokens of cache (`ADMISSION_KV_CONTEXT`) against a 6688 MB budget and
placed the model WHOLE on the card, while the loader's own head-room then covered only 3262 of
its 8192 tokens (5872 MiB of weights, ~1.1 GB reserve). On a busier card the same build places
35 of 40 layers there and keeps ~8000 tokens. So the two bases disagree in exactly the marginal
case, and a whole-card fit can cost ~60% of the context a slightly smaller split keeps. Same
figures on v0.3.229 and v0.3.230.

#### #122 — Four short chats at once on one card: the fourth is refused, not queued
`P3` · memory · **PARTIAL** — 2026-09-26 · history: archive row #122

Reserve sizing from `max_tokens` and the concurrent-case wording shipped in v0.3.208. In a swarm
the 503 re-plans to a peer; alone it is a retryable refusal. Waiting briefly behind live
requests needs a deferred-admission queue: batched admission runs inside the worker's single
message loop, so a wait there stalls every other chat's decode. Low priority.

#### #123 — Work for peers is admitted per forward, not per request
`P3` · memory · **PARTIAL** — 2026-09-26 · history: archive row #123 and § "Work for peers is admitted per FORWARD, not per request (#123, open, 2026-09-26)"

Mitigated in v0.3.209 by a running-request reserve (`dispatch::admits_a_new_request`); 0
refusals in 9 days of logs. Real per-request admission needs a completion signal: (1) the
coordinator sends it at the ONE point a request is definitively over (after router retries,
which reuse the request id); (2) the serving node then releases that request's cache
(`release_request_kv` reaches only the coordinator's own worker today — this would also free
peer memory 10 minutes early); (3) admission keyed by (peer, request id), with a short timeout
for peers lacking the feature bit. Never key on the sender-chosen `sequence_num`. Also: refused
tensor-parallel forwards are answered on a channel the AllReduce collector never reads (10 s
stall per layer; TP off by default). (An image-encode refusal is answered since 2026-12-23, #709.)

### API surface

#### #790 — Two chats at once on one card write no faster than one: every reply stops guessing when a second arrives
`P2` · perf / model-independent · **BUILT 2026-12-28** (one stack for all requests' rows, replies guess in turns or are checked in one pass; a shared pass as a captured graph measured and dropped), residual: read it on the reporting card — found by a field report's parallel test on v0.3.363; related: #624, #148, #428

**Now:** A field report's RTX 3060 (tokens a second in all, 1 / 2 / 4 / 8 at once): Qwen3.5 9B 86 / 68 / 85 / 97, Qwen2.5 14B 55 / 56 / 93 / 142,
where one alone with its drafter writes 144 and 102. Three causes, all fixed (figures: RTX 3070 Laptop, tokens a second in all):
1. **Requests shared a pass only with as many rows each, and the hybrid's layers were read once a request.** Now every request's rows lie end to end in
   one stack (`forward_attn_of_requests`, `forward_deltanet_of_requests`), whatever their number and place; the output head is read once a step.
   A/B `SWARMLLM_BATCH_DECODE=0`, `SWARMLLM_BATCH_HEAD=apart`.
2. **Nobody guessed in a batch.** Every reply keeps its guesser, and each tick `guessing_turns::who_guesses` says who runs a round of its own and who
   shares one step, by measured prices. The 4B: two chats 102 → 199, three 124 → 182, one alone as before (~165). A/B `SWARMLLM_GUESSING_TURNS=0`.
3. **Each reply's guesses were read in a pass of their own.** All of them in one (`model_worker::checked_together`), where that is measured to write
   more. The published v0.3.364 against it, a first question on code, two chats / three: the 4B 209 → 223 / 233 → 351, a 7B coder 127 → 142 / 165 → 185,
   Llama 3B 222 → 213 / 285 → 301; on a processor the 4B 18 → 20 / 19 → 25, Llama 3B three 37 → 43. A/B `SWARMLLM_CHECKS_IN_ONE_PASS=0`.
   The block drafter makes the guesses of all of them in one forward too (two chats' round 34.7 → 30.5 ms). A/B `SWARMLLM_DRAFTS_IN_ONE_PASS=0`.
   `docs/invariants/inference.md` § "Replies that share a worker guess in turns", § "Several requests' rows go through a layer as ONE stack".

**Prior art** (read 2026-12-27): nobody turns guessing off at 2-8 requests. llama.cpp's server puts every slot's token and its guesses in ONE
`llama_batch` (PR 22838); vLLM lays all requests' rows end to end (`cu_num_draft_tokens`) and picks the count per batch-size band; SGLang one count a batch
from measured acceptance; SmartSpec (arXiv 2406.14066) the count by tokens a unit of time, a linear price of a step; Nightjar (arXiv 2512.22420) learns
that price while running, zero guesses among the choices. The trap: a price is only refreshed for the way that runs, so the other must be tried again.

**Next:**
(a) DROPPED 2026-12-28, before it was finished: a shared pass as a captured graph. What a graph saves was read on the passes that have one (Llama 3B,
    600 positions, the arms in turn): a lone step 7.7-7.8 ms captured, 8.2-8.3 not; a lone check of 2 / 3 / 4 rows 8.7 / 8.8 / 9.1 against 9.7 / 9.1 / 10.0.
    So ~1 ms of a shared step's 11 at best, for a graph a number of chats and a layout. What a chat more costs is launches: 342 in a lone step, 691 with
    three chats (~6 a layer for each conversation more: its attention two, its heads one, copies, a norm). Fewer of those is the smaller lever left.
(b) The count of guesses is still chosen by what a check of the reply's OWN costs. A row in a shared pass is dearer (0.35-0.4 ms against 0.2, 4B), but worked
    out over four fixed replies the best count moves the speed by 5% at most.
(c) A prompt's chunk and the others' steps in one pass: the stack takes them, the tick still runs two.
(d) Read it on the reporting card (12 GB, the 9B's drafter fits there) once it runs the release: its own test at 1 / 2 / 4 / 8.
(e) A pass of 3 rows took 12.5 ms on Llama 3B, 6.3 of them handing its kernels to the card; most of that runs beside the card's own work, so (a) would
    not have saved it. (The same question asked again by three chats, 1,057 → 901, was no slower pass: by row count 64-99 rows take 26-32 ms whichever kernel reads them, and one pass wrote 620
    and 654 against 383 and 486 in turns, 2026-12-28; replies leave the text they copy at different words.)

#### #791 — A model people run stands as three uploads, each with one holder, and a request finds the one that cannot run
`P2` · placement / the models between · **PARTIAL** (the refusal names the upload that runs, and the picker marks the ones that do not, in v0.3.364) — 2026-12-27 · found by the same field report ("nothing of 27B or more answers"); related: #427, #669, #577, #637

**Now:** Read from the live node 2026-12-27 07:50Z. Qwen3.6 35B-A3B is three model ids: one with several near-complete holders and a route,
two whole on ONE Mac each (room for 23 of 40 layers). The 27B, the 31B, gpt-oss-20b's second upload: whole on that same Mac alone, whose memory holds
8.8 GB. Both computers with a card were full: one keeps 57 GB its owner chose and 27 GB nobody asked for lately, the other (ours) held its disk with
test files, moved off the same day. Fixed the same day: `SwarmShortOfMemory` / `HoldersDeclined` name another upload there is room for
(`PipelineScheduler::another_build_with_a_route`: planned inside what the computers offer, `Purpose::WithinOffers`, and
without those that turned the request down), gpt-oss's `-mxfp4` upload counts as the same model, and `/api/admin/models/outlook` sends the refusal
itself: from 2026-12-23, when it was added, it sent null, and the picker never put a model last as "too large now".
**Next:** (1) read what is asked for and held again a day after the release: do requests gather on the upload that runs? Only if not: hosting counts what is
asked of a MODEL over its uploads and copies the one with the most holders (`coverage::demand_for`; pruning reads it too, and rarity pulls the other
way); (2) read the holdings again once this node hosts (its card and the other one are 20 GB together: any of these fits two cards).

#### #792 — A model whose only fast start is on a slow disk: 70-114 s to the first word of a 12B
`P3` · placement / first word · **OPEN** — 2026-12-27 · found by the same field report ("peer-only small models are slow to start"); related: #129, #427, #482

**Now:** Gemma 4 12B's first word took 71 s there and 114 s from here (cold; 1.1-1.3 s for the next three requests, warm). Its holder is one Mac
that reads 1 GiB of a model in 14.0 s by its own measurement (`model_load_ms_per_gib`, ~75 MB/s: a slow disk), against 4.2 s on a ten-year-old desktop, so
the planner priced this load at 93 s and had no other holder to choose. The 26B-A4B's request that crossed this computer waited on a computer upstream: ours
was loaded 1.8 s after it was asked and saw its first forward 62 s later. Llama 3.2 3B went to a processor at 8 tokens a second, its
usual pace; the only other whole holder is that Mac, with about 30 s of loading.
**Since 2026-12-28** the wait says what it is: "Loading the model… about 90s left", from the speed the loading computer timed itself, for a hand-off and
for a model on this computer (which had read "Getting ready…" throughout), and the chat asks for that line every 2 s (it came after 15 s, then every 15).
**Next:** (1) hosting weighs a holder by the wait it means: a model asked for, whose every whole holder loads slower than, say, 30 s, counts as short of a
holder; (2) a computer that loads this slowly keeps the models it is asked for in memory longer: #424 (4), dropped 12-15 at 2.8% of unloads, waits for a
count of real waits; (3) a split driven from here still reads "Contacting the other computers…" while one of its peers loads.

#### #793 — A virtual machine whose host took back its idle memory offers room for nothing, though the memory returns when used
`P2` · placement / memory · **built 2026-12-27, in two steps**, residual: the reported machine itself · from a field report (v0.3.363); related: #219, #372, #791

**Now:** An 8 GB virtual machine, the only visible holder of an 8B, read 396 MB available with 5.5 GB in the host's balloon, and offered 0 of 36 layers;
384 MB came back within 4 s of 512 MB being touched. v0.3.364 asks the host for what the largest held model is short of, offers what came and was taken
again, and fetches it before a load. **It did not help that machine**: the ask stopped with 192 MB free, its host answers only to a shortage, and "gives
nothing" was believed for six hours. v0.3.365 to v0.3.367 made a bounded shortage for such a host; **taken out again 2026-12-29**: in a real
guest with its swap on a disk it ran the swap from 441 MB to 0 within one step, and at 20 MB a second the kernel ended the node. An ask never goes past
what is free now. How the last ask ended crosses the wire (`host_asked` in `/api/admin/peers`). `docs/invariants/memory.md` § "Memory a virtual machine's
host holds".
**Prior art (2026-12-27):** the guest's driver takes memory back by itself only when the kernel is about to kill something (`virtio_balloon.c`, an OOM
notifier); every other return is the host's own policy, and no published controller names a threshold (Proxmox: host usage, 100 MB per 10 s).
**Read on that machine, v0.3.365, 2026-12-28:** it still offers 0 of 36. Two asks: 4,548 MB wanted, 192 returned in 4 s, let go at 64 MB swapped ("swapping"); 5,043 wanted,
320 returned in 24 s, then nothing for 12 s ("stood_still"). On v0.3.366, freshly started: 2,972 wanted, 730 returned in 43 s, "stood_still" again, never pressed; it offers 1,050 MB. Beside them: 5.5 GB in the balloon, 385 MB available, 458 of 1,024 MB of swap in use; its owner sees it fill again when idle. Later that day (v0.3.366): 5,622 wanted,
384 returned in 26 s ("stood_still"), then 5,745 wanted, pressed for the first time, 192 returned in 17 s ("no_swap_left"): (2) below is what stops it.
**Prior art (2026-12-29):** `senpai` squeezes one cgroup and backs off on its pressure; `earlyoom` and `systemd-oomd` end programs at 90 % of swap used; none
runs a machine short on purpose. Taken: leave memory free, always.
**Read there on v0.3.369, 2026-12-31 (field report):** two asks, ten and a half minutes apart, over in 1.1 s each: "swapping", 0 MB back, 5.7 and 5.9 GB held, 1,102 MB
available of which most was files. TinyLlama (916 MB) refused with 213 to give. **Changed the same day:** an ask that takes what programs use steps back and holds until its host has
looked, instead of ending; what comes ask by ask adds up; a host that gave is asked again after ten minutes, one asked in vain after 10, 20, 40 minutes, up to six hours.
In a guest like it 240 MB came back in 36 s where 60 had, and no swap was lost where 366 MB had been, in half a second.
**Read there on v0.3.371, 2026-12-31 (field report):** no line of an ask in its owner's window, 6.0 GB in the balloon, 383-490 MB available. The one line was written as an
ask ENDED, up to three minutes later, and nothing said that one waits for the models in use. Now three lines do, and `host_asked` reads `asking` meanwhile (`docs/DIAGNOSTICS.md`).
**Next:** (1) the same machine left alone for six minutes: `host_asked` in `/api/admin/peers` should read tens of seconds, and its offer grow over an hour. (2) Even whole, it has ~4.5 GB for a model of 5.4: it should offer the layers that fit.
If its host returns less than 100 MB a second, a 5 GB model needs more than the 60 s a load waits: then fetch while loading, part by part.

#### #794 — A Mac offered memory its owner's programs were using
`P2` · placement / memory · **built 2026-12-27**, residual below · from a field report (v0.3.364); related: #1, #482 (gotcha), #793

**Now:** macOS's "available" as our library reads it counts every running program's memory, so a 16 GB Mac could be handed a model that pushed its owner's
programs into compression and the disk. A Mac is now read from the kernel's page counts: the swarm gets what is free without touching a program and nothing
new while the Mac says it is short; its owner's own requests also get half of what other programs hold. `docs/invariants/memory.md` § "A Mac's programs are
not free memory". Off: `SWARMLLM_MAC_MEMORY=whole`.
**Next:** (1) a Mac in the swarm, read 2026-12-28 on v0.3.366: idle, no model loaded, a 16 GB M4 had 8,282 MB free and offered 5,740 (70%), room for 38 of the 48
layers of Gemma 4 12B, which it ran whole at 15-22 tok/s on v0.3.363; over four computers it wrote 1.3. Should a Mac's figure, which no longer counts its owner's programs, still
lose 30%?; (2) an idle model of ours is
let go when the kernel says critical; (3) the compressor's and swap's growth after a load, read back as "that one was too large"; (4) graphics on a Mac (#1)
must share this one figure, never add to it.

#### #802 — A Mac that lets an idle model go for another one still refuses the other
`P2` · placement / memory · **built 2026-12-28**, residual: a real Mac on the release that has it · from a field report (v0.3.366); related: #794, #3 (j13)

**Now:** a 16 GB M4 with two idle models loaded was asked for Qwen3 8B (5,371 MB needed): both were let go, 3,816 MB read free (3,768 before), refused; the same
request 2.6 s later was answered. macOS gives a process's memory back a moment after it can be reaped, and `unload_model` waited for a card's memory only. It
now waits for the machine's too on a Mac, on the same helper (`await_memory_back`). `docs/invariants/memory.md` § "Graphics memory has ONE owner".
**Read on that Mac, v0.3.369, 2026-12-31 (field report):** Qwen3.5 4B and Llama 3.2 3B in turn, six replies, three of them straight after the other model's: none refused, none
empty (v0.3.367: six empty). Each switch is a load from its slow disk (#792): 16-39 s to the first word, 0.5-1.0 s warm.
**Next:** the same with a model of 5 GB, as first reported (its budget was 2.4-3.6 GB that day, and 8B and 9B were refused as too large, whole).
**Keep:** a busy model is never let go; the wait only follows an unload. Off: `SWARMLLM_MACHINE_MEMORY_BACK=0`; `=1` turns it on elsewhere.

#### #803 — A computer whose look for an update fails stays behind for hours, and nobody can see why
`P2` · updates · **built 2026-12-28**, residual: why the reported machine's requests fail after a start · from a field report (v0.3.365); related: #793

**Now:** a rented virtual machine with updates on ran v0.3.366 two and a half hours after it came out. Its own log (2026-12-28) names two causes: GitHub's API refused the address it
shares (14 looks), and for at least 11.6 minutes after every start of the machine nothing could be sent to GitHub at all (12 looks), though its peers were connected. Both are answered
since: the release page is read after a refusal, and a failed look is made again after 2, 5, 15, then 30 minutes. `docs/invariants/network.md` § "A look for an update that fails is
made again within minutes".
**Seen 2026-12-29, on v0.3.367:** four looks in its first 48 minutes, all `not_reached_then_not_reached`: neither GitHub's API nor its release page took a connection,
and at once, while its peers were connected. So not the name lookup, not a certificate, not a timeout: that machine's network lets nothing out to GitHub.
**A likely cause (field report of 2026-12-31, v0.3.369, probably the same machine):** a proxy in front of it asks for a login it was not given, for GitHub and for Hugging Face;
two fetches from there stalled for 120 s each while one from a peer went on.
**Next:** only its peers can bring such a computer a release: they name the version already, and a signed file needs no trust in who hands it over. Weigh it once a second
computer shows the same word. Then how long after a release each computer has it.

#### #796 — A chip with fast and slow cores reads a prompt on all of them alike
`P2` · perf / Apple and laptop processors · **OPEN** — 2026-12-28 · from a macOS source audit; related: #1, #606

**Now:** the width of a DECODE step is calibrated by timing (`cpu_pools`: cap, 3/4, 1/2, 1/4), a PROMPT is read at the
contribution's full width, on fast and slow cores alike, and no thread names a macOS quality of service. An M4 (4 fast,
6 slow cores, v0.3.365, reached over the swarm) read 6,798 tokens of Llama 3.2 3B in ~84 s, ~80 tokens a second;
writing, 31-37. llama.cpp's default on a Mac is the fast cores only (`hw.perflevel0.physicalcpu`).
**Tried and dropped (2026-12-30):** one 64-row tile a rayon leaf in place of the 3-8 rayon makes, so that a slow core holds a product up by one tile
(ggml-cpu's shared counter, llama.cpp #16833). `prefill_bench`, Llama 3.2 3B, 8 threads, 4 of the 8 cores slowed by another program: 107.0 against 107.2
tokens a second, and level on even cores, beside three busy programs and on 4 threads. Those 107 are ~95% of what the slowed cores could give, so stealing
already spreads the work; what is left is the choice of width below. The patch: `~/swarmllm-gate/n1230/fine/leaf_tiles.patch`.
**Next:** `prefill_bench` at widths 4 / 6 / 8 / 10 on a real M-series chip; GitHub's Mac runners are virtual machines
that may not show the two kinds (`sysctl hw.nperflevels`). Build only if a narrower prompt wins there.
**Keep:** work stealing already gives a slow core less; the default quality of service of a program started in Terminal
probably reaches the fast cores (not measured).

#### #816 — A computer asked about its room for a long question answers yes before its model runs, and may refuse the question later
`P3` · worker memory / splits · **residual** — 2026-12-30 · needs a security review; related: #787, #809, #461

**Fixed 2026-12-30** (it was: a 12 GB card that takes most of a split's layers keeps no room for a long question, accepts it and then fails it):
one price for "a conversation" beside a guesser (`SplitModel::one_conversation_in`, the prompt forward's width in it) and a placement that leaves the
guesser its room (`process_pool::layers_moved_for_a_guesser`) → `docs/invariants/memory.md` § "A guesser leaves a conversation the room admission will
ask for".
**Left:** `ModelProcessPool::weigh_peer_prompt` answers "fits" where no worker runs, having weighed the load and never the conversation
(`peer_load_refusal`): weigh the prompt over the placement that load would make. The prompt's length is a peer's word, so a security review goes with it.
**Not explained:** 110-140 MB more are gone after that card's load than the helper's file weighs.
**Counted 2027-01-01** (this computer's log, 10-31 to 01-01): peers' forwards refused here for a question's room 23 times on 12-23, 3 on other days, none since 12-24. It waits behind the speed work.
**Read on the real line (Gemma 4 26B, layers 4-29 on the 12 GB card in Australia, questions of ~4,450 tokens, a size it refused on v0.3.367 and .368):**
all accepted and answered, the helper attached. v0.3.369, 2026-12-30, another program of that computer holding 6.5 GB of the card: 14.6-15.0 s to the
first word (no expert on the card, 7.4 s a piece there). v0.3.370, 2026-12-31, the card free (11,946 MB at the load, 13 layers' experts on it): **5.4-6.0 s**,
1.8-2.1 s a piece; 5,300-5,800 tokens 5.9-6.5 s. The first question after a load took 36 s, the load in it. Both the card's room and the release changed between the
two reads (#829 is in .370), so neither is shown to be the whole of it (`n1231/realline`, `realline56`).

#### #810 — A model held here as two runs with a gap between them never moves onto the card
`P3` · worker memory / splits · **OPEN** — 2026-12-29 · found reading #809; related: #461, #571, #809

**Now:** a worker holding, say, layers 0-21 and 63-64 of a split, some of them on the processor since the card was full
when it loaded, stays so for as long as it is loaded: each request asks one of the two runs, a replacement must hold
all the old worker held (`promotion_keeps_what_it_holds`), and `one_run_of` joins only runs that touch. A worker
wholly on the processor does move (#571). Which split has two runs here: "Start and finish on this computer", and a
plan that gives the last layer back to the first computer.
**Counted 2027-01-01, no case found:** the only trace is a debug line ("not moving this model's worker to the card"), written before the card's room is weighed, so
it is no count of moves missed: 229 of them on 12-16 and 12-18, one 27B split, its worker with 16 of 21 layers on a card that was full of that model. The live node logs at `info`
since, so nothing later can be read.
**Next:** an `info` line, once a worker, where the move is refused for its second run alone AND the card has the room; build only if it shows.
Then: where the request's own plan names every run held (`planned_here`), the replacement may load the asked run and
the next forward grows the other beside it (`room_for_the_plans_other_ranges` already leaves its room).
**Keep:** a run no plan of this request names is never dropped (#3 (j12)).

#### #624 — Concurrent requests to one remote holder wait end to end
`P4` · scheduling · **built 2026-12-19**, residual: the across-computer measurement · from a field report's measurements (2026-12-12, v0.3.341)

Eight clients asking a 0.5B through one peer that held it got 1.4× one client's tokens a second between them
(21.5 → 30.9) while each one's first token came 8× later (2.05 → 16.5 s): the prompt reads queued at the holder.
Locally `process_pool::collection_target` batches decode steps once another request decodes the same model (1.27×,
measured 2026-08-09); nothing yet says whether a handed-over request's prompt read waits behind another's whole
reply. Next: two of our own computers, one holding a small model whole, 1/2/4 concurrent requests through the other,
under the safety kit (concurrent requests ARE a stress test), reading where each request's first token waited
(`RequestTrace`), before any change. Prior art: vLLM and SGLang admit a new prompt every step beside running decodes
(continuous batching with chunked prefill), so a waiting prompt costs a step, not a reply; a swarm can also send the
second request to another holder (the priced search can, given two).

**Mapped 2026-12-18 (code read, before any measurement):** a hand-off takes no queue of its own on the holder — the
dispatch refuses or spawns (`daemon/dispatch/mod.rs` ~1515-1568), the worker's writer lock covers only the send, and with
`continuous_batching` (default on) a second `Generate` registers a slot and is prefilled in chunks beside the first's
decode (`model_worker.rs` `step_decode_pool`), waiting at most one tick. **Except behind a solo guessing reply**: a first
request that finds the slot table empty, n-gram-eligible and no overlap lately is diverted to `handle_generate`
(`diverts_to_guess`, ~13904), which owns the main loop for its whole reply — nothing drains `ipc_rx` — so every request
arriving behind it waits out that reply; the worker learns of the overlap only then and batches the rest (gotcha #373's
burst: 29 s diverted against 12.5 s batched). The field report's shape fits that: the first of eight diverts, seven wait,
the aggregate rises only 1.4×. The code says why it stands: "vLLM ... can turn it off mid-reply, ours cannot". So the
measurement above should count diverted replies (`taking the n-gram path`, debug) per burst, and the fix it points at is
a diverted reply that yields — at a verify-round boundary, when a `Generate` is waiting, hand its state to a slot and
carry on in the batch (vLLM's `speculative_disable_by_batch_size`, applied mid-reply). (`dispatch/remote_generate.rs`'s
comment saying a generate holds the worker's socket lock for its whole decode was stale; corrected the same day.)

**Built 2026-12-19:** a diverted reply yields. The worker's reader task counts each queued `Generate`
(`REPLIES_QUEUED`); at a round's end (`LocalSpec::at_a_rounds_end`) the guessing loop hands its state to a decode
slot when one waits and the batch could take it (`JoinTheBatch`, `ReplyEnd::JoinedTheBatch`, admitted by the
dispatch), and the newcomer decodes beside it. Alone again, the slot guesses again (since 2026-12-27
it goes on guessing in turns with the others, #790). Its last frame says Plain (#389
(a)). Measured on one computer (dev build, Qwen2.5-0.5B on the processor, a 400-token copy reply and a question sent
1 s into it, ONE binary, A/B `SWARMLLM_GUESSING_YIELDS=0`, old new new old): the question's first word 6.4-8.0 s →
0.19-0.40 s; the copy reply 9.7-10.0 s → 10.8-12.2 s (14.6-14.7 s before the resume was added); every reply
identical across eight arms. Tests `a_request_waits_from_its_queueing_until_the_loop_takes_it`,
`a_reply_joins_the_batch_in_the_state_a_decode_tick_expects`,
`a_reply_alone_in_the_batch_guesses_and_is_the_reply_read_one_token_at_a_time` (real file, red when handed the token
before). `docs/invariants/inference.md` § "A guessing reply joins the batch when a request waits behind it".
**Residual:** (a) the measurement this entry asked for — two of our own computers, 1/2/4 concurrent requests through
one, counting `joined the batch` on the holder — to confirm the field report's 8x first-token wait is gone across the
wire; (b) and (c) BUILT 2026-12-19 — (b) the "overlapped lately" memory (`OVERLAP_REMEMBERED`) is read only where a
guessing reply does not yield (`remembers_overlaps`), so a lone request after a burst guesses again at once; (c) a slot
the batch took from its prompt guesses once it is the batch's only reply, as one that
guessed first already did. Rig `~/swarmllm-gate/n1219/overlap` (dev build, Qwen2.5-0.5B on the processor, ONE binary,
base = `SWARMLLM_OVERLAP_MEMORY=1 SWARMLLM_BATCH_SLOTS_GUESS_ALONE=0`, order base new new base): three copy replies
after two prose replies overlapped 16.2-16.9 → 12.3-13.2 s each; a copy reply sent beside a short prose one ended
16.9-17.2 → 12.9-13.0 s, the short one 3.0-3.1 → 3.7 s (it now guesses alone and hands over when the copy arrives —
the join #624 trades for the waiter; the pair's sum 20.0 → 16.6 s); prose alone and together within 0.2 s; every reply
identical across the four arms; `guesses again` 0 → 2 and `taking the n-gram path` 4 → 8 per arm. (d) the reply joins
for ANY queued request, and one the batch can never take (SWIFT-eligible, another layer range,
`max_tokens` 0) then runs sequentially while the joined reply waits out its whole reply — the stall any slot already
met behind such a request, now reachable from a guessing reply; rare (SWIFT is off by default). A review before the
push also
found the queued count stuck above zero after a request cancelled while it waited; fixed
before the push (counted off first in `handle_daemon_msg`, rig `~/swarmllm-gate/n1219/yield2`: on the build before the
fix the
long reply never guessed again and a later lone reply joined with nobody waiting; fixed, both guessed).

#### #545 — A surface drops a stop's leading pieces by the stop's NAME, so text before a stop that begins like it goes too
`P3` · inference/api · **PARTIAL** — 2026-12-04 (half (a) closed the same day) · found fixing #544

**Closed half (a), 2026-12-04:** the token that completes a stop now gives out the text it wrote before the stop on
every generator. `inference::stop_reached` is the one answer to where a stop ends a reply, asked as each piece is
appended by the worker's decode loop, SWIFT, the batched slots, the llama executor, the standard split loop,
`router::local_exec`'s closure and `pipeline::PartialReply::take_tokens`; `sampling::find_stop_sequence` (a whole-text
`contains`, after which each path dropped the completing piece whole) is deleted. Reproduced first on the live node
(v0.3.328, Llama 3.2 3B local, `stop: ["\n\n"]`, "Write two short paragraphs about the sea. Separate them with a blank
line."): streamed and unstreamed both ended `…breathtaking beauty and unrelenting force` with no `.` — `.\n\n` is one
token in Llama 3's vocabulary. After the fix, on an isolated probe node (dev build, processor, local worker): both end
`…both beautiful and terrifying.` — equal to the reply asked without a stop, cut at its first blank line. Tests
`inference::stop_reached_tests` (five). Prior art: llama.cpp's server erases from the stop's offset and sends what
precedes it; vLLM's `check_stop_strings` returns that offset. `docs/invariants/scheduling.md` § "Every generator ends
at a stop where the stop begins".

**What remains (b):** a surface drops a stop's leading pieces by the stop's NAME (`ReplyEnded::partial_left_behind`,
#542), so text before a stop that itself begins like the stop (`xa` before the stop `ab`, a `<` just before `</s>`)
is dropped too — streamed and unstreamed alike, and rare. **Design:** the finish says how many of the stop's bytes had
already gone out — `StopReached` knows it (`piece_from - at`) — carried by `ReplyEnded::AtStop`, the worker's
`GenerateDone`, `StreamingTokenEvent` and the hand-off's finish on the wire (a new optional field; an older peer's finish
keeps the trim by name). Prior art: llama.cpp's server holds a possible stop start back AT THE GENERATOR
(`string_find_partial_stop`, `send_text = false`) and vLLM's detokenizer holds `stop_buffer_length` characters — neither
infers the cut from the stop's name.
**Reproduction tried 2026-12-04 night: NOT reproduced on the local whole-model path**
(`~/swarmllm-gate/stops/probe545.sh`; dev build at `e9483044c`, processor, Qwen2.5-1.5B-Instruct Q8, temperature 0,
`/v1/chat/completions` streamed and not). "Reply with exactly this text … 3 <</end> done" with `stop: ["</end>"]` came
back `3 <` both ways, equal to the reply without the stop cut at its first `</end>`. The reason: `finalize_reply_text`
trims by name only when the text it is handed LACKS the stop (`matched.is_none()`); on this path the text still holds
`</end>` and is cut where the stop begins. So the over-trim needs a path that hands over text already cut short of the
stop, with the stop's first pieces at its end. The candidates are the speculative loop (`pipeline/speculative.rs`
~1604, which trims what it streamed) and the tool-call parser (`api/tool_parse.rs` ~836). Reproduce on one of those
before building the wire field.

#### #336 — Tool calls, and `response_format` on a split, are checked only after they are written
`P2` · api · **PARTIAL** — 2026-10-24 (narrowed 2026-10-30) · history: `docs/plans/faster_than_local.md` § 7.1

**Shipped (2026-10-30):** `response_format` (`json_object`, `json_schema`) and the Responses API's
`text.format` are HELD — every token masked by llguidance 1.9.1 — wherever a worker on this node
runs the whole model (the API's fast path and the router's local segment, streamed or not,
batched or not): `inference::reply_grammar`, rule and reasons in
`docs/invariants/api-surfaces.md` § "A reply held to JSON is settled at the door and held at every
worker draw". Agents (Claude Code, OpenClaw) still depend on tool calls that parse, and those are
still parsed after generation. What remains, in order:
- **Tool calls**: a LAZY grammar (llguidance's `StructTag`: free text until the family's trigger,
  then that call's schema), the trigger matched as TEXT as well as the token — the coder-7B
  writes `<tool_call>` as text, § 7.1 — and the grammar owns the closing text (`"}}\n` is one
  token). Needs the `lark` feature or the engine's tag API, and per-family triggers read off
  `tool_parse`.
- **A split** (and a whole model handed to a peer): the grammar travels with the request — a new
  optional field gated on a feature bit, since `SamplingParams::reply_grammar` is skipped on the
  wire today — and the mask applies where tokens are DRAWN: on a split the far end for every row
  (one matcher walking the tree depth-first with `consume_token` / `rollback`, vLLM's pattern on
  chains), the requester's drafter masked by the same grammar. Until then such a reply is only
  ASKED for JSON in its prompt.
- **Speculation**: the worker's n-gram checks a held reply since 2026-11-01 (each row drawn
  through the grammar, the guesses cut by `Matcher::validate_tokens`; `docs/invariants/api-surfaces.md`
  § "A reply held to JSON…"). SWIFT still runs without it: its drafts would need the same mask.
- The in-process executor fallback (`executor.generate`, no worker) still only asks.
Not a speed lever (§ 7.1: the forced tokens are 3.3% of the drafter's surprise).

#### #185 — Three API surfaces each implement streaming and non-streaming replies separately
`P3` · api · **OPEN** — 2026-07-26 · history: archive § "Collapse the parallel response paths behind one core loop"

OpenAI (`api/openai/streaming.rs`), Anthropic (`api/anthropic/handlers.rs`) and Responses
(`api/openai/responses/stream.rs`) are 4,610 lines between them (3,679 when filed) — the shape
behind this repo's most recurring defect, a rule fixed on one surface and forgotten on another
(11 recurrences in July). The proposal: one generator loop emitting neutral events
(TextDelta / ToolCall / Usage / Finish) with three thin serialisers. Needs its own release and a
live A/B on every surface (OpenAI stream / non-stream, Anthropic stream / non-stream, Responses
foreground / background, MCP). Until then: choke-point helpers (`finalize_reply_text`,
`strip_prefix_in_body`) and `.claude/rules/architecture.md` § "One invariant, N paths".

#### #141 (b) — The Anthropic surface never shows a reasoning model's scratchpad, even when the request enables thinking
`P4` · api · **OPEN** — 2026-10-19 (the OpenAI half closed) · history: archive row #141

OpenAI's chat surface now carries a finished scratchpad both ways (`message.reasoning_content`,
`delta.reasoning_content`); `/v1/messages` withholds it on both, consistently
(`ReasoningOut::Withheld`, `InferenceOutput::reasoning` unread). Anthropic's shape is a
`thinking` block, emitted only when the request sets `thinking`, and it carries a `signature`
this server cannot produce; llama.cpp's server emits one before the text under
`--reasoning-format deepseek`. Next: confirm what `api/anthropic` does with a `thinking` block a
client sends back (Claude Code does), then emit one for a request that enabled thinking, from the
same `InferenceOutput::reasoning`, streamed as `thinking_delta`.

#### #587 — Anthropic `thinking.budget_tokens` does not bound a reasoning model's scratchpad
`P3` · api · **PARTIAL** — 2026-12-12 (field report; the leak, the budget and the hand-off closed 2026-12-13) · related: #141 (b), #336

**Closed half, 2026-12-13:** a reply cut by `max_tokens` inside its scratchpad came back on `/v1/messages` as ONE
text block opening `<think>` (qwen3-4b, `thinking: {type: enabled, budget_tokens: 512}`, 1024 tokens of
scratchpad, both streamed and not): `ReasoningOut::Withheld` released an unfinished block as text at the end, and
the non-streamed reply kept it in `content`. It is now withheld like a closed one — the stream's
`StreamingToolText::pending_all`, the non-streamed `MessagesResponse::text_with_stop` (every text reply of the
surface, the legacy executor's too) and `messages_response_body` before it reads calls — held together by
`streamed_and_unstreamed_replies_strip_the_same_scratchpad`. Such a reply is now an empty text block with
`stop_reason: max_tokens`, as OpenAI's surface answers `content: ""` beside `reasoning_content`.

**Closed half, 2026-12-13 — the budget is held:** `budget_tokens` was checked at the door (#593) and then dropped.
It now rides the reply grammar's road (#336): `SamplingParams::scratchpad_budget`, carried across the worker IPC
beside the grammar, held by `HeldReply` at every worker draw (`scratchpad_budget::ScratchpadBudget`) — counted from
the opener (from the first token where the prompt opened the block), and at the budget Qwen's documented "limited
time" line and the closer are written for the model, then the answer runs. Prior art: llama.cpp's
`common/reasoning-budget.cpp` (PR #20297), vLLM's `ThinkingTokenBudgetLogitsProcessor`, SGLang's
`ThinkingBudgetLogitProcessor` (evidence: `docs/invariants/api-surfaces.md`, after § "A reply held to JSON").
Verified on a probe node (`~/swarmllm-gate/p587/probe587.sh`, the dev build, temperature 0): qwen3-1.7b asked a
word problem with `budget_tokens: 48` and `max_tokens: 700` → the closer written at 48 (logged), an answer,
`end_turn`, 254 tokens; with thinking on and no budget, 700 tokens of scratchpad, an empty answer, `max_tokens` (the
field report's shape). qwen3.5-0.8b, whose template opens the block itself, the same at 48.

**Closed half, 2026-12-13 — a request handed to a peer whole carries both:**
- `RemoteGenerateRequest` gains `reply_grammar` and `scratchpad_budget`. Both are `#[serde(default)]` and skipped
  when absent.
- They are sent only to a peer advertising `features::HELD_DRAW` (bit 56; `remote_generate::held_draw_for`). An older
  peer is handed neither, runs as before, and the asker logs it.
- The peer settles both again (`dispatch::remote_generate::sampling_as_handed`, on the hand-off and on a delegated
  split's head), because a peer is not a caller this node validated (gotcha #96).
- The grammar goes through `reply_grammar::settle_from_a_peer`: our compiler options, compiled leniently. A schema
  past `MOST_SCHEMA_BYTES` (the door's 64 KiB) or one that will not compile is held to JSON of any shape. A `written`
  text past 256 KiB (eight bytes a token of the default reply budget) lets the rest go.
- The budget is kept only below the clamped `max_tokens`.

Verified on two isolated nodes (qwen3-1.7b, `~/swarmllm-gate/h587/rig.sh`):
- A peer on this build held a schema the user's message argued against ("Do not answer in JSON") to exactly
  `{"zq_code": 1000}`, and closed a 48-token scratchpad: 254 tokens, `end_turn`.
- A peer on v0.3.342 wrote prose and 700 tokens of scratchpad, and the asker logged that neither was held.

Bounding the peer's schema found that a wide schema's compile could overflow a 2 MiB stack and end the process. Every
compile now runs on a 64 MiB stack of its own (`reply_grammar::compile`; evidence:
`docs/invariants/api-surfaces.md`). Prior art: #391's template variables, which reach a led split the same way
(`DelegatedSplit::template_vars`, `features::TEMPLATE_VARS`).

**Open (P3):** a split's tail is still not told. The grammar and the budget would ride the tail's forward, beside
`features::SAMPLING_EXTRAS`' trailer `0x16`. Until then a split's scratchpad runs to `max_tokens` and is withheld,
and a JSON reply is only asked for. After that, #141 (b): emit the scratchpad as a `thinking` block (`signature: ""`,
llama.cpp's shape) for a request that enabled thinking.

#### #203 — A streaming client cannot read time-to-first-token or time-per-token
`P4` · observability · **PARTIAL** — 2026-07-26 · history: archive § "Observability: routing, performance and per-node attribution"

`RequestTrace`, the `Server-Timing` header, diagnostics and rollups shipped. A streamed reply's
headers flush before the body, so they carry the route but not the timings; only the
dashboard's final usage event has them. If a client asks: an extra field in the final usage
chunk, without breaking the OpenAI/Anthropic wire shapes.

### Dashboard and first-hour experience

#### #711 — The model picker is a list of file names
`P2` · dashboard · **PARTIAL** — 2026-12-23 (field report, v0.3.358) · related: #709

**Done 2026-12-23:** a readable name; under it whether it is already loaded, how fast it wrote here lately (measured, so
only once it has answered since the start: `writing_speeds`), its size, context and quantisation; a mark
on models that read pictures; a search by words in any order and spelling ("qwen 35"); a model that cannot run now says
so and comes last, with the reason as its tooltip, and one not asked yet says about how fast it would be where one
computer runs it whole (`GET /api/admin/models/outlook`; a 397B was listed as ready); one model is recommended, comes
first and is where the page and `auto` start: the most capable one that would answer quickly (it was the first name).
The list on a narrow screen has the same order and words (`App.models.standing`, one answer for both).
**Left:** a split's expected speed (its estimate is 0.33-1.55 of the truth); one row per model with its variants inside; filters.

#### #578 — The dashboard's Activity and Network logs are a flood of near-identical lines, and they show little of what the node knows
`P2` · dashboard / first-hour · **PARTIAL** — 2026-12-11 (reported by the owner); 1 and 2 built 2026-12-11 · related: #517

**1 and 2 BUILT on main 2026-12-11**: an event of the same category, kind, model and computer as one of the newest ten
rows, within a minute of its last, joins that row: a count (×N), its first and last time, and the earlier texts on
demand (`notifications.js` `_pushEntry` / `_groupFor`); nothing is dropped. Every event now carries when it was made
and its place in order (`ActivityEvent::at_ms`, `seq`, set by `ActivityEvent::new`): the page shows that time, and
the 100-event ring the daemon replays on every reconnect is skipped by it, where it had been re-added with the time
it arrived (old events read "just now") and filtered only by matching text. Category chips (all, requests, models,
downloads, auto-manage, system) sit on the Activity panel, the choice kept. Of 3, the computers table now says why a
computer takes no work for others, in its own word (`inference_held_because`: graphics stopped, stopped receiving
messages from other computers, metered connection, cooling down, updating; one badge each), where it had read only
"online". **More of 3 built 2026-12-17**:
the round-trip column shows the least this node measured (`measured_min_rtt_ms`, the minimum the coordinates are fed;
the last sample on the tip, with the count) where it had shown the last raw sample, which jumps 5-150 ms against a
computer ~1 ms away — once 3 were measured and never above the last (the window also takes forward acknowledgements: a
relayed computer's first read 3,124 ms against a 578 ms last sample on the Proxmox soak); a "Relayed" tag where every
connection is a circuit, naming its relay (`PeerLinks::reached`,
`reached` + `relayed_via` on every peer list); "N releases behind" beside the version; its own 7B speed estimate on
the hardware's tip. Residual: traffic by kind, the event's peer and numbers on a row, and a dashboard opened on
another computer whose clock differs from the node's: it shows the node's times (held to its own now), where an
offset read off the HTTP `Date` header would align them (Cristian's algorithm).

**What a person sees.** The Activity feed of this node's last 100 events (the whole ring, read over the dashboard
socket 2026-12-11) held 29 "model promoted", 23 "model loaded" and 19 "quantization auto-switched": 71 of 100 lines
are three kinds in bursts. "Loaded … into VRAM — parts 13-14 (layers 12-14 of 48)" is followed by the same model's
"parts 23-25 (layers 22-25 of 48)". The Network log takes only five kinds (`NETWORK_KINDS`,
`frontend/js/components/notifications.js`: `peer_connected`, `peer_disconnected`, `shard_announced`,
`lan_peer_discovered`, `rebalance_peer_left`) and sits collapsed.

**Why.** The only dedup is an exact-text match against the last 10 entries within 30 s, and it drops the repeat
silently, with no count. Text differing by a part number never matches. A row keeps `category`, `kind`, model and
text: the event's `node_id`, `detail_num`, `detail_str` and holder counts are dropped (except prune's). There is no
grouping, no repeat count, no category or severity filter. The server replays its 100-event ring
(`ACTIVITY_HISTORY_KEPT`) on every connect and has no history endpoint. `frontend/i18n/en.json` has 93 `activity.*`
keys for roughly 100 kinds; the rest show the daemon's English.

**What the node knows and never shows.** `/api/admin/peers` returns 16 fields no frontend file reads:
`can_serve_inference`, `inference_held_because`, `serves_slices`, `worker_ends`, `est_tokens_per_sec`,
`decode_ms_per_layer`, `decode_fixed_ms_per_visit`, `measured_min_rtt_ms`, `predicted_rtt_ms`,
`predicted_rtt_published_ms`, `rtt_minima`, `rtt_samples`, `gpu_vram_available_mb`, `models_served`,
`releases_behind`, `reports_how_served`. `stats.network_traffic` carries per-kind and per-topic traffic
(`direct_by_kind`, `gossip_by_topic`, `gossip_dropped_msgs`, `shard_served_bytes`, `shard_fetched_bytes`,
`inference_in_bytes` / `out`) and `stats.swarm_spec` (segment latency, prefetch, n-gram hit rate), all unread. No
per-connection QUIC/TCP/relay indicator exists.

**Direction (not built):**
1. **Group, never drop.** Key a group on (category, kind, model, peer), never on the message: Kubernetes' aggregator
   keys "similar" events without the message and merges 10 within 600 s into "(combined from similar events)". A
   group is one row with a count and its first-to-last time ("Llama 3.3 70B: 4 ranges loaded on the card, 12:01-12:03
   ×4"), expandable to its events; a different event never hides inside one. Replace the silent 30 s drop by a count
   on the row it matched (rsyslog's "last message repeated N times" and journald's rate limit both lose what they
   drop).
2. **Category chips** (inference, models, downloads, network, automatic management, system) with the choice kept,
   and the event's peer and numbers on the row.
3. **The Network section as live state, not log lines**: per peer, how it is reached (direct, relayed, LAN), the
   measured round trip, its estimated speed, why it does not serve (`inference_held_because`, in plain words), how
   many releases behind; connect/disconnect folded into the peer's row as "last seen / left because". Syncthing
   shows a device's connection type and last error in its row; Kubo's WebUI peers table shows latency, address and
   agent version with a filter. Traffic by kind (parts, inference, gossip) beside the totals.
4. **Every new word in all 21 locales** (`i18n.md`); the counts in CLAUDE.md and `docs/ARCHITECTURE.md` move with it.
   No new WebSocket message type or broadcast channel (CLAUDE.md § Frontend): the existing `activity_event` and
   `peer_list` carry what a row needs once it keeps the fields it now drops.

Prior art: Kubernetes `client-go/tools/record/events_cache.go` (`EventAggregator`: key without the message, 10 in
600 s, count + first/last timestamp) and its event-compression design doc; Firefox's console repeat badge (bug
1615206); rsyslog `$RepeatedMsgReduction` and journald `RateLimitBurst` (the traps: silent loss, lost timestamps);
Syncthing's device panel and events API; Kubo WebUI `PeersTable.js`; Android notification groups (a summary built
from its children, expanded on tap). Take a key without the message, a count and a time range; never a silent drop.
1 and 2 are built (`79bc1f15d`, 2026-12-11); next: 3.

#### #517 — A new computer's first two parts come from ONE peer at 1.25 MB/s, so it cannot use the swarm for minutes
`P2` · first-hour · **PARTIAL** — 2026-11-29 · history: none (the night's model-independent ranking, checked in code)

**BUILT 2026-11-29** (design E, then the origin): a part is asked of the holder with the most upload to spare for IT —
the holder's advertised part limit (`NodeCapability::part_upload_mbps`, additive, an older peer read at its level's
default) shared over the parts it already sends us, then nearness (`SharedState::select_best_allowed_peer`, A/B
`SWARMLLM_SPREAD_PART_SOURCES=0`); and while a computer is short of `PARTS_TO_USE_THE_SWARM` it takes a part from
HuggingFace when no holder has 50 Mbit/s to spare for it (`download::origin_before_peers`, A/B
`SWARMLLM_NEWCOMER_ORIGIN_FIRST=0`) — every other part still goes to peers first. Measured: `split_rig.sh spread` (two
holders at 80 Mbit/s, the farther 40 ms off, ABAB) both parts by 58.1 / 56.9 s against 87.3 / 87.8 s from the nearest
alone; `split_rig.sh newcomer` (a fresh computer running the HuggingFace watcher as installed, its one holder at the
Minimal 10 Mbit/s, qwen2.5-0.5b's two parts, 670 MB) both from HuggingFace 54.2 s after the start — 15 s of transfer,
the rest the watcher's first poll — against 610.4 s from the holder. Evidence: `docs/invariants/network.md` § "A part
is asked of the holder with the most upload to spare for it". Prior art: aria2's `FeedbackURISelector` (a host this
download is not using, then the fastest); Windows Delivery Optimization (HTTP beside peers, trimmed once peers reach a
target); BitTorrent web seeds (BEP 19).

**(C) BUILT 2026-11-30: a holder is ranked by what it was MEASURED delivering, and a part moves mid-transfer.** Each
landed chunk records its holder's rate (`ModelMgmt::note_part_rate_from`, believed from two chunks, standing 10 min);
a holder's share is its advertised one capped by that (`SharedState::part_source_share_kbps`), for the first choice,
the newcomer's origin comparison and, at each chunk's end, a switch to a connected holder at least twice as fast
(`faster_part_source`; the bytes on disk stay; an unmeasured holder only while the part runs under 50 Mbit/s). A/B
`SWARMLLM_PART_RATE_SWITCH=0`. Measured (`split_rig.sh spread`, a holder advertising no limit over a 12 Mbit/s link
beside one giving 80): a ~430 MB part landed in 62.5 s against 348.4 s. Evidence: `docs/invariants/network.md`
§ "A part is asked of the holder with the most upload to spare for it". Prior art: aria2's `--uri-selector=feedback`
(the fastest server it measured) and `--lowest-speed-limit`.

**(D) BUILT 2026-12-21: the real swarm, measured — and what stood in line.** A fresh install against the REAL swarm
(processor, default config, the reference model asked until it replied) first replied at 238 s and 254 s, though a part
from HuggingFace lands in ~7 s: its first pass (~16 s) found every upload unsettled, the canonical pass came next at
150 s, the cooldown held the download pass to ~80 s, and that pass took a 35B's parts (tier `Placed`) from holders
ADVERTISING room whose uploads stepped aside for replies (#642) — unfinished after 160 s. Now, while a computer is
short: only a MEASURED holder is weighed against the origin (`most_upload_to_spare_kbps`), the parts the origin
serves now are taken first (`download::awaited_part_from_the_origin`, BitTorrent's "random first piece"), uploads
settle from 15 s every 20 s, the reference models first, and a notified pass waits 10 s instead of 60 — both short
paces only in the first 15 minutes (re-measured: 50 s / 42 s). A/B
`SWARMLLM_NEWCOMER_TRUSTS_ADVERTISED=1`, `…_FIRST_PARTS_FAST=0`, `…_SHORT_CANONICAL_PASS=0`, `…_NEWCOMER_PASS_NOW=0`.
Measured on the real swarm (one binary, a fresh install each run): first reply **97 s / 72 s** against **304 s** with
all four off. The pass ~5 s after the reference upload settled still skipped it as untrusted until the watcher's first
poll (30 s after the start) kept it trusted, so while short that poll comes at 3 s and a notified pass settles 2 s
(`SWARMLLM_NEWCOMER_WATCHER_SOON=0`): first reply **55 s / 54 s** (62 s with that switch off). Two settles a pass
were still spent on reference models the pass may not take ("trust=discovered"), so 3 of 8 starts asked their first
parts 30-43 s in: the uploads it may take settle first (`canonical::models_to_settle`) — 19-21 s in 3 of 3 after.
And of the origin's parts the smallest go first (`SWARMLLM_FIRST_PARTS_SMALLEST=0`): parts landed 27 / 23 s
against 34 / 27 s (one binary, two each, a small sample). An upload heard while short is settled at once, not at
the first pass 15 s in (`canonical::looks_for_news`, a look every 2 s, each upload waking at most one pass;
`SWARMLLM_SETTLE_ON_NEWS=0`): first settle 5.4 / 5.3 s, parts asked 9.9 / 9.2 s, first reply **41 / 40 s**, against
17.3 / 16.7 s, 19.2 / 18.8 s, 49 / 42 s off (one binary, alternating). **Measured and dropped**: letting a short
computer adopt a REFERENCE model without the "people run it" trust (gotcha #1202), for its smaller parts — fired in 1
of 2 starts and the parts landed no sooner (15.5 / 18.5 s against 14.8 / 25.3 s; at 0.3-1.1 GB HuggingFace's pace,
not the size, sets the time). Diff kept at `~/swarmllm-gate/n1221/firsthour/dropped_reference_while_short.diff`. Evidence: `docs/invariants/network.md` § "A part is asked of the holder with the
most upload to spare for it".

**(E) BUILT 2026-12-21: the first question is held, not refused.** The owner's first question usually comes before
the parts land (~30 s), and was refused "this one shares 0". Now a request refused for that while the parts are on
their way (auto-manage on, no metered hold, room to fetch a part, a part being written or the node under 90 s old; the
chat shows "Fetching this computer's first model parts") is held up to 60 s (120 s while a part is being written), then
planned 2 s after they land (`router::distributed_exec::hold_for_own_parts`, A/B `SWARMLLM_WAIT_FOR_OWN_PARTS=0`).
Measured (the real swarm, one binary, the first question at t = 1 s): held 47 s, **answered** (200 at 64.8 s); off,
refused at once (503), the first reply at 61 s on a later ask. Prior art: gRPC's `wait_for_ready` (a call waits for a
connecting channel, bounded by its deadline).

**Residual.** The dashboard's download button chooses its holder before the network manager parks the slot, so
two clicks within one command's handling can still name one holder. A fresh node learned the reference model's
manifest 48 s after its start in 1 of 14 probe starts (4-10 s in the other 13, 2026-12-21): a request NAMING it
(an API client; the chat lists only known models) was answered 404 "Model not available" until then. Since #662
(2026-12-21) such a request waits while every connection is under 30 s old, up to 30 s — the 4-10 s starts are
answered; the 48 s one still hears the 404 from 30 s to 48 s. **Measured and dropped 2026-12-21** (restarts, the
reference model asked 5 s in; diffs `~/swarmllm-gate/n1221/firsthour/dropped_*.diff`): pulling reference models first;
asking every naming peer while joining (BitTorrent's endgame); re-asking every peer 3 s after an unanswered reference
pull while joining (hedged requests: it fired 6 s in, nobody answered). One slow start in four to six every way (33-46
s). It was the RIG: it restarts one node id every ~70 s, and a peer answers one peer a model once per
`ANSWER_AGAIN_AFTER` (10 min). With a fresh identity each round (`freshid_rig.sh`, main at `a9b0a29f8`, 22:30Z) the
manifest landed 3.6-5.2 s in, 7 of 8 restarts (18.8 s the first), and no question heard a 404. Nothing left to build. In 1 of 7 later starts the second holder of the reference model
connected 107 s in, and the first holder advertised no room: "Not enough memory in the swarm" (503) for ~90 s after
the parts landed, though the second holder was KNOWN (`left_out=not connected`). **Built 2026-12-21 (dial only)**: a
plan refused for want of a holder with room dials ≤ 4 holders it heard of but is not connected to, the most-holding
first, within the request's scope (`router::distributed_exec::dial_holders_left_out`, `NetworkCommand::DialPeer` —
#318's bounded next-hop dial; prior art: libp2p request-response's `send_request` dials an unconnected peer;
`SWARMLLM_DIAL_LEFT_OUT_HOLDERS=0`); the refused request is not held, the next finds them connected. Not yet seen
firing on the real swarm: two probes' refused plans left no holder out as not connected. Left: re-plan the SAME
request once a dialled holder connects within ~10 s — a changed fact (`arch-scheduling.md`). A real newcomer's log after the release (its
first parts' DIAG lines and the first reply's time). Not: lifting the 10 Mbit/s default — that is the serving owner's
connection.

#### #516 — A split's first peer loads only when its forward arrives (≤ one ask round trip; the other two paths are closed)
`P3` · first-hour / speed · **PARTIAL** — 2026-11-29 · P2 → P3 2026-12-21 (narrowed) · history: none (code map, the night's first-hour track)

**Now:** The chat box's case is BUILT (2026-11-29): while the owner types, `/load` on a model that does not run whole
here warms the route the router would plan now (`pipeline::prompt_admission::warm_the_route_ahead`): this node's
segments load as the owner's and every planned peer — the pass's FIRST and a whole hand-off's included — is sent the
1-token `PromptAdmissionAsk` whose "go ahead" loads its ranges (no wire change, once a model a minute, A/B
`SWARMLLM_ROUTE_PRELOAD=0`). Measured (`split_rig.sh typing`, every load held 20 s, the question 25 s after `/load`):
a split 1.63 / 1.61 s against 23.30 / 23.28 s, a whole hand-off 1.37 s against 23.01 s, one load per node (evidence:
`docs/invariants/memory.md` § "A split's peers are asked about room before the pass too"). For a request that did
not come through the chat box (an API client, an agent), re-read 2026-12-21 against the code:
- **(1) the pass's first peer is never asked** (`prompt_admission::peers_to_ask` drops it when it runs one range):
  its load starts when the first forward arrives, which leaves once the other peers' asks are answered — so asking it
  would start its load at most one ask round trip sooner (~150-300 ms to a far peer), against loads of seconds.
- **(2) a coordinator with no tokenizer skips the whole ask** — closed in effect: since #580/#589 the header is
  fetched in a task of its own (HuggingFace, then any holder), and since #659 a used header is kept a day, so a
  coordinator lacks one only after a FAILED fetch (logged at `warn`, naming the model).
- **(3) the whole-model hand-off sends no ask** — nothing to overlap: it is one hop, and its request is the first
  message that peer gets, so an ask would arrive no sooner than the request that starts the load.

**Next:** (1) only if a field log shows a first peer's cold load following a long ask round: the send line's
`cold_loads` and the reply line's `first_token_ms` say it. Not: keeping workers warm for the swarm — the memory is the
owner's (#424 (4) was debated and not built).

**Keep:**
- A worker unloads after 5 idle minutes whoever it served (`prune::idle_secs_of`); #263's up-front ask
  (`PromptAdmissionAsk`, bit 25) overlaps the LATER hops' loads (`dispatch/prompt_admission.rs` loads after
  answering; Qwen3-30B over 3 peers went from 73 s of loads end to end to overlapped). A peer drops
  `prompt_tokens == 0` unanswered; its verdict is monotone in the count, so a refusal at 1 holds at any length.
- How long a cold load is (this laptop's `node.log`, 10-31 → 11-29, each `spawning worker` paired with its
  `Model loaded`, NVMe, RTX 3060-class card; script memory `tools/loads516.py`): 200 split SLICE loads p50 3.4 s, p90
  8.0 s, max 13.2 s (70B slices p50 6.4 / p90 11.6 s, n = 44; 27B 4.7 / 6.0 s, n = 48; 35B-A3B 2.2 / 3.7 s, n = 68);
  678 whole-model loads p50 1.8 s, p90 4.2 s. First reading of a cold whole hand-off (11-30): a 27B to AU, 64-token
  prompt — 34 s of 56 s before the first token.
- Prior art: none found for loading on intent to ask (searched 2026-11-29); nearest WarmServe (prewarm from a
  predicted workload), Petals (blocks kept resident), Chrome Speculation Rules (start on hover, capped); Ollama and
  LM Studio load at the first request.

#### #62 — The Network map is blank on a node that has not served across regions
`P3` · ux · **PARTIAL** — 2026-09-13 · history: archive row #62 and § "The Network map is blank on a node that has not served across regions"

The honest half shipped: the map has a key for its arcs and says, on a node that has run
nothing, why it is empty. Arcs come only from this node's own `recent_routes`, so a new user
sees pins and no traffic. Seeding from the swarm's traffic needs a new gossiped route summary
(an additive message and a feature bit) AND a privacy decision, since it would publish who
served whom. Never fake it with sample data.

#### #261 — A model's manifest carries the file's own name and placeholder metadata
`P3` · ux · **OPEN** — 2026-10-13 · history: none (a tester's report, 2026-10-13)

`model::manifest::build_manifest_from_gguf` takes `name` from the GGUF's `general.name` and
fills `quantization` (`Q4KM`), `num_params_billions` (0.0) and a coarse `architecture` as
placeholders. Seen on a tester's node: `qwen3-14b-q4-k-m` is named "Qwen3 14B Awq Compatible
Instruct" (what its uploader wrote into the file), and that name is what refusals print;
`qwen3-30b-a3b-instruct-2507-q2-k` reads `Q4KM`; both read `Qwen2` and 0.0 B. The one reader of
`quantization` (`auto_manage::quant::parse_quant_from_manifest`) already prefers the id's tag
over the placeholder, so nothing routes on it. ⚠ Every field is inside `compute_hash`: filling
them changes every model's manifest hash, so check what a new manifest version does across
the swarm (`manifest_heard`, `model::canonical`) before changing the builder. The cheaper
half is the display name: derive it from the id or the HF repo where the file's own name
disagrees with the id's size and quant tags.

#### #424 — A model's first question waits for its load: after a download, and after every 5-minute idle unload
`P3` · speed · **PARTIAL** (steps 1, 2, 3a, 3b done; 3c and 4 measured, not built) — 2026-11-07 · P2 → P3 2026-12-21 (re-ranked) · history: `docs/FUTURE_WORK_ARCHIVE.md` § "Entry bodies to 2026-12-21" #424 (the 2026-11-07 performance research round)

**Now:** Cold first token was 5.5-7.1 s for the 8B on this card against 0.23-0.30 s warm. Built 11-07: `POST /api/admin/models/{id}/load`
fired at the first keystroke (probe: 3.83/2.99 s cold against 1.23/1.16 s loaded ahead); no warm-up forward needed
(first token 112-124 ms after `Model loaded`; the rest of a warm question is the card's clocks falling to P8); (3a) no
weight-sized buffer, card load 2.25-2.86 s -> 1.55-1.78 s; (3b) chunks read while the last is copied through two
pinned buffers, warm 1.95-2.00 -> 1.67-1.79 s, cache dropped 3.54-3.76 -> 3.00-3.05 s. (3c) read-ahead measured worth
~0.25 s of a 3.0 s cold load on this WSL2 disk, not built. On the PROCESSOR (2026-12-28): a weight is packed as it is
read and nothing waits for large memory pages, an 8B 6.6-6.8 -> 2.1-2.6 s, a 3B 2.7-3.5 -> 1.0 s; and the tokenizer, the
match of two vocabularies and the small helper model no longer stand before the first word: cold first word of the 8B
10.3-10.5 -> 3.3-3.7 s, of the 3B 5.3-5.9 -> 1.7-1.8, on the 8 GB card 1.9-2.4 -> 1.0-1.3 (v0.3.365 -> main). (4) Keeping a large model past the 5-minute idle unload was
debated 2026-12-15 and NOT built: 22 of 775 unloads (2.8%) would have been avoided (under the 10% drop line); this
node's own loads never took 20 s.

**Next:** a peer that wrote a whole reply says what its load took and how much of it was reading (`HowGuessed::loaded`,
2026-12-28): ask the Mac in Italy a cold question once it runs that release (14.7 s for a 3B, 33.8 s for a 4B on v0.3.365).
Its disk: revisit (4); the rest: its loader. Also (3c) on a native NVMe machine.

**Keep:**
- A/B `SWARMLLM_LOAD_READ=fresh`, `SWARMLLM_LOAD_PINNED=0`; `DIAG: split load timed`; `SWARM_BENCH_LOADS` in
  `examples/prefill_bench.rs`.
- If (4) is built: keep = `max(configured, min(3600, 60 x LoadRate x charged GiB))`, release on card/RAM pressure from
  another program; a user-written `idle_unload_secs` stays a hard timer; risks named: a full card hides a game, a far
  part held in RAM, a warm peer priced cold.
- Not covered by the load-ahead: an API client without keystrokes, and a model the router would split or hand off.
  Unmeasured: #326's compile on a card newer than the release's machine code.
- Prior art: Ollama empty-request preload and 5 min keep-alive, llama.cpp start-up warm-up and pinned loader buffers,
  LM Studio 60 min, KServe ModelMesh LRU on pressure.

### Packaging, release and operations

#### #797 — A Mac can refuse "Start with this computer" silently
`P3` · macOS, Windows / first hour · **NARROWED 2026-12-29** ("Start with this computer" is built: `config::start_at_login`) — 2026-12-28 · from a macOS source audit

**Now:** a switch in the first-run welcome and in Settings on Windows, macOS and a Linux desktop, off until the owner turns it on; the rule, its traps and its prior art are in
`docs/invariants/state-and-config.md` § "Starting with the computer is an entry in the owner's system, made on their word".
An owner whose setup is older is asked once on the Dashboard. **Left:** (1) On a Mac a program that launchd starts
asks for Local Network access (macOS 15+), one started in Terminal does not (Apple TN3179): refused, it finds no computer at home and says nothing, so the dashboard has to.
(2) A Mac's Login Items switch cannot be read: Settings shows "on" for one its owner switched off there. (3) A program kept in Downloads or Documents may meet the Mac's folder
question at sign-in, with nobody to answer it. (4) Of a shell's variables only `SWARMLLM_NODE_DATA_DIR` is carried.
**Keep:** launchd's default limit on open files is 256 (`raise_the_open_file_limit`), and without `ProcessType` it throttles the program (measured 2026-12-28 on GitHub's
macOS 15.8.3 runner, `bench/mac-gpu/login.sh`). The entry this node writes was loaded by launchd there on 2026-12-29 (`launchctl bootstrap`, not a real sign-out and back
in): it starts from a folder with spaces and `&` in its name, opens no page, stays stopped when stopped, follows a moved program and is removed cleanly.

#### #798 — The Homebrew formula in `packaging/` is a v0.1.0 template, and an update would fight a real one
`P3` · packaging · **OPEN** — 2026-12-28 · from a macOS source audit

**Now:** `packaging/homebrew/swarmllm.rb` names v0.1.0 with a placeholder checksum; its README says unpublished. Only a
systemd package is recognised as a packaged install, so under Homebrew the self-update would rename over the Cellar.
**Next:** together with a tap: version and checksum written by `release.py`, and a program under a Homebrew prefix
leaves updating to `brew upgrade`. Until then it promises nothing to users (no document links it).


#### #557 — An Intel Mac cannot update itself, so the next release disconnects it: publish a macOS x86-64 build
`P1` · packaging · **SHIPPED in v0.3.334 (2026-12-07 02:40Z) — field check left: `765dcbaf` was offline at 02:48Z** — 2026-12-06 · seen: peer `765dcbaf` ("dada", VN) · history: #538 (the last asset added), #768 (an asset name older builds ask for), the M4 Mac nine releases behind (`update.rs` § `wants_baseline_asset`)

**Seen 2026-12-06.** A computer that joined at 04:05Z, a macOS Intel i9-9980HK (8 cores, no card used; the
leaderboard's `os` = `macos`), stayed on v0.3.332 after v0.3.333 published at 10:49Z while every other computer
moved within the hour. It holds 51 parts of 7 models — among them parts of Qwen's own Qwen3.6-35B-A3B upload, whose
unheld parts fell from 12 to 6 the same day. Releases publish `swarmllm-macos-aarch64` only (the book's installation
page: "Mac (Intel chip) — not supported yet, build from source (best-effort)"), so this node was built from source
and its updater asks for `swarmllm-macos-x86_64`, finds none, keeps v0.3.332 and shows its owner the
`no_build_for_this_computer` warning. `updates_itself` in a peer list is the SETTING (`[updates] mode`), not the
ability, and why a node cannot update (`SelfUpdateBlocker`, a missing asset) never leaves it — so a peer list cannot
tell this computer from one the release has not reached yet. **What makes it P1**: two releases behind is a lost
connection (`SharedState::cut_off_for`, no exemption but pool devices and bootstrap peers), so the next release
disconnects the swarm's first Intel Mac and the parts it holds.
**Build**: a `macOS x86_64` cell in `.github/workflows/release.yml` on the native `macos-15-intel` runner, target
`x86_64-apple-darwin`, `-C target-cpu=x86-64-v3` like the Linux and Windows builds, `bare_asset:
swarmllm-macos-x86_64` + its `.tar.gz`; the cell runs the binary it built (`--version`, the lib tests if they fit
the job's time) — the first and only Intel Mac this project can test on. Then: `release_signed_assets.txt`,
Cache warm's mirror of the matrix (`cache_warm_mirrors_the_release_matrix`), `("macos", "x86_64")` in
`every_asset_the_updater_can_request_is_published_by_the_release_workflow` — with NO `-baseline` sibling (an Intel
Mac without AVX2 predates 2013 and gets the same warning; the guard's comment says so), `sign_release`'s asset
counts, and the README + the book's installation page in that release's bump commit (never name a file the newest
release lacks). **Field check**: `765dcbaf` reports the new version within ~1 h of the publish.
**BUILT 2026-12-06** as above: the `macOS x86_64` cell (release.yml) and its twin in Cache warm, which builds it on
main whenever release.yml changes, so a broken Intel Mac build shows on main and not on a tag; both start the binary
they built after checking it is the Mach-O architecture its asset names (`lipo -archs`), skipping only the start,
with a warning, on a runner without AVX2 (GitHub does not say what processor `macos-15-intel` has — the first warm
logs it). The publish job refuses a release without `swarmllm-macos-x86_64.tar.gz`; `release_signed_assets.txt`
lists the bare binary; both repo_consistency asset guards and `asset_names_match_the_published_release_matrix` name
it (`every_published_build_asks_for_its_own_asset` reads the new cell by itself); INSTALL.txt names both Mac
downloads. **First build on main (Cache warm run 47648554410, 2026-12-06)**: green; the runner was an Intel
i7-8700B (AVX2, so the start ran), the binary `Mach-O 64-bit executable x86_64`, `--version` = `swarmllm
0.3.333-alpha`; cold build ~43 min (12:19:52 → 13:02:44Z); its cache 0.35 GB, and the CUDA release cache (1.54 GB)
survived the repo going over its 10 GB quota (10.66 GB, 24 caches — the oldest go first). The same commit's CI went
red on `Workflow lint` only: actionlint 1.7.7 carries GitHub's runner labels as a fixed list without
`macos-15-intel` (added in 1.7.10); the pin moved to 1.7.12, checked locally with shellcheck 0.9.0 (1.7.7 red with
CI's two errors, 1.7.12 green). **Left**: the README's and the book's Intel Mac rows ("not supported yet") in the
bump commit of the release that first ships it; the draft's `Build macOS x86_64` log read before signing; the field
check above.
**Prior art**: GitHub retired its macOS 13 (Intel) runner image in December 2025 and named `macos-15-intel` the last
x86-64 image, kept until fall 2027 ([changelog
2025-09-19](https://github.blog/changelog/2025-09-19-github-actions-macos-13-runner-image-is-closing-down/));
CPython moved Intel Macs to tier 2 for the same reason
([discuss.python.org](https://discuss.python.org/t/dropping-intel-mac-to-tier-2/102100/1))
and OpenJDK removed its macOS x64 Actions build ([JDK-8377375](https://bugs.openjdk.org/browse/JDK-8377375)). What
we take: build natively while the runner exists; when it goes, cross-compile on the Apple Silicon runner
(`--target x86_64-apple-darwin`) with no native test, or end the build — a decision for fall 2027, not now.

#### #474 — chrono is unmaintained (RUSTSEC-2026-0543), and every timestamp here is chrono's
`P4` · build · **OPEN** — 2026-11-17 (the sweep's `cargo audit`: a warning, not a failure — informational, no patched version) · history: `SECURITY.md` row RUSTSEC-2026-0543

Only our own two crates depend on it (`Cargo.lock`): ~550 uses over 88 files, almost all
`Utc::now()`, `DateTime<Utc>` and `Duration`, and 26 `DateTime` fields in `swarmllm-types` —
wire types, serialized by chrono's `serde` feature. No vulnerability is reported. The advisory names
`jiff` and `time`. The work is not a find-and-replace: a field another node parses must keep chrono's
exact RFC 3339 text (its fractional digits, `Z` versus `+00:00`), or an older peer fails to read the
capability or message carrying it (`architecture.md` § "Additive Protocol Evolution"); the same holds for
the redb values and HTTP bodies that hold one. Next: write a test that pins the serialized text of each
`swarmllm-types` timestamp field, then move `swarmllm-types` first behind it.

#### #241 — llama-cpp-2 is pinned at 0.1.157; 0.1.158 moved tokenisation onto the vocabulary
`P4` · build · **OPEN** — 2026-10-08 · history: Dependabot PR #34 (its llama compile-check failed)

`llama-cpp-2` 0.1.158 — a PATCH release — removed `LlamaModel::str_to_token`, `token_eos`,
`token_to_piece` and `AddBos`; they live on `LlamaModel::vocab()` now (`LlamaVocab::tokenize(bytes,
add_special, parse_special)`, `eos()`, `token_to_piece(..)`). Twelve call sites in
`inference/executor.rs` and `inference/pipeline/speculative.rs` (llama-gated). Pinned `=0.1.157` in
`Cargo.toml` and ignored in `.github/dependabot.yml` so the weekly grouped bump stops failing.
Moving: map each call to the vocabulary API keeping the old semantics (read 0.1.157's
`str_to_token` for what `AddBos` and special-token parsing meant), then build `--features cuda`
(a new llama-cpp-sys rebuilds llama.cpp's CUDA kernels — cold, about an hour here) and run the
gate's llama-path steps on the artifact.

#### #311 — RHEL 9 and its rebuilds cannot run SwarmLLM natively
`P3` · packaging · **OPEN** — 2026-10-19 · history: found closing #163

The Linux binaries are built on ubuntu-22.04, so they need glibc 2.35 (`libm.so.6(GLIBC_2.35)`
is in the .rpm's automatic requirements); RHEL 9.8 has 2.34. Measured in `ubi9/ubi`: `rpm -i
--test` refuses the .rpm with that dependency (a clean refusal, not a broken service), and the bare
binary would not start either. RHEL 10.2 (2.39) and Fedora 44 install it. Rocky / Alma 9 are the
same as RHEL 9, a large share of servers. The installation guide now says so and points them at
Docker. A fix builds the Linux assets against an older glibc — `cargo zigbuild --target
x86_64-unknown-linux-gnu.2.28` (what `memory/env_proxmox_crossbuild.md` uses) or a manylinux_2_28
container — for the CPU AND CUDA builds, each run on RHEL 9 before it ships.

#### #183 — A Windows GPU node's auto-update never refreshes the bundled CUDA libraries
`P3` · packaging · **OPEN** — 2026-08 (v0.3.20 asset audit) · history: archive § "Windows-GPU auto-update carries stale CUDA redist DLLs"

`update.rs` swaps only the executable; the CUDA redistributable DLLs ship in the `-gpu` zip
only. Safe while the Windows toolkit stays pinned to 12.x (`gpu-build-env`), and a silent
failure for every auto-updated Windows GPU node the day the CUDA major is bumped. Before
touching that pin: teach the updater to fetch and unpack the zip's DLLs (multi-file apply with
rollback), or put the CUDA major in the asset name and refuse a cross-major auto-update. Add a
pointer to this entry beside the `cuda-windows-version` default in
`.github/actions/gpu-build-env/action.yml` (the single definition of both toolkit pins).

#### #109 — The bundled Prometheus/Grafana stack scrapes nothing
`P3` · observability · **OPEN** — 2026-09-24 · history: archive row #109

`monitoring/prometheus.yml` targets `localhost:8800`, which inside the container is the
container; `docker-compose.yml` maps `host.docker.internal` but nothing uses it; and `/metrics`
is exempt from the API key only for loopback, so a bridge-network scrape gets 401 (the file's
comment now says so, and the book documents `credentials_file`, but the compose stack never
mounts one). Pick one: a compose-only scrape config targeting
`host.docker.internal:8800` with a bearer `credentials_file` mounted from the node's api_key
(its path differs per OS), or `network_mode: host` for Prometheus (Linux-first). Needs Docker
to verify. Keep `prometheus.yml` correct for bare-metal Prometheus.

#### #199 — Two major-version dependency migrations Dependabot will not do
`P4` · maintenance · **OPEN** — 2026-09-02 · history: archive § "Major-version dependency migrations Dependabot may not do"

`rand` 0.8 → 0.9 (the tree carries three copies; `thread_rng` → `rng`, `gen` → `random`,
`distributions` → `distr`) — do it when touching the RNG call sites anyway. `reqwest` 0.12 →
0.13 (HF downloads, the provider proxy, the update checker) — read its changelog (TLS backend,
timeouts) first, keep the inactivity-timeout rule, and re-run each path against real
endpoints. `candle-*` stays on 0.10 deliberately (§ "Decided").

### Security, privacy and credits

#### #656 — One round trip under 5 ms marks a peer as on this network for the life of the process, inside private mode
`P3` · privacy · **PARTIAL** — 2026-12-21 (filed from `memory/next_up.md`'s constraints, where it waited since 2026-09);
the distance rule narrowed the same day (in v0.3.357) ·
evidence: `docs/invariants/network.md` § "LAN membership is decided only from what we observed" ("Still open")

**Built 2026-12-21: a round trip says LAN only behind this node's own router.** `network::manager::exchange_says_lan`
also needs the peer's connection to run directly to one of this node's public IPv4 addresses that the owner's config or
the router's UPnP mapping vouches for (`VouchedAddresses`, never `Swarm::external_addresses`). That is the household's
other computer reached back through its router, the one case the round trip served. Here it is the Proxmox node at
192.168.1.200, which this WSL node reaches at the household's public address at 1-2 ms. A computer across the city at
1 ms on another address no longer joins private mode. The security review of the first draft closed three ways back in
before it shipped: an AutoNAT confirmation (a peer's word), a relay circuit's address (the relay's IP), and IPv6 by /64
(shared among strangers). Test `a_short_round_trip_says_lan_only_behind_this_nodes_own_router`; evidence
`docs/invariants/network.md`. **Residual**: the latch (`was_lan ||`), and a forged AutoNAT confirmation still flips
Kademlia to server mode and `publicly_reachable` (pre-existing, read in the same review).

**Now:** `exchange_says_lan(rtt_ms)` (`network/manager/requests.rs`) sets `is_lan_peer` from one exchange sample, and
the flag is sticky (`identify.rs`: `was_lan || addr_is_lan`, cleared only by mDNS `Expired`). With
`pool.private_mode_allow_lan` on — the default — `pool::scope::allowed_node_set` admits every LAN peer, so a computer
in the same city (a round trip under 5 ms, not on this network) can receive a private-mode request. A peer cannot fake
a SHORTER round trip, so this is not attacker-steered; it is a boundary drawn by distance, not by network.

**Next:** Decide whether a measured round trip may admit a peer into private mode at all (mDNS and the connection's own
private address are the other two inputs), or only after repeated samples, or never latch. A privacy boundary: research
first, then the `security-reviewer` on the change.

Credits are DORMANT — they gate nothing, and `credits_stay_dormant` fails the build if one
starts. Read `docs/CREDITS_DESIGN.md` before touching them; the credit items below are
preconditions for ever switching enforcement on, not work for now.

#### #512 — A far computer's cache for a request is keyed by the request id alone, not by who sent it
`P3` · security · **NARROWED 2026-11-28: confirmed; the CANCEL half fixed (`daemon::state::request_owners`, RELEASED v0.3.318), the FORWARD half open** — 2026-11-28 · from the security review of #510's rebase change

**Confirmed** (security review 2026-11-28, read from the code): nothing on the serving computer binds a
request id to a sender. (1) `CancelInference` was honoured from ANY authenticated computer
(`dispatch/mod.rs`, the arm checked only that a sender was authenticated): it aborted the
conversation's hand-off and forwards here and dropped its cache (`process_pool::cancel_request` →
`model_worker::release_caches_of_cancelled`), repeatable every step. (2) A forward naming the real
coordinator with `sequence_num == 0` or `truncate_kv_to` clears or cuts the conversation's cache and
writes the sender's activations in (`model_worker.rs` `clear_request` / `truncate_request_to`); the
continuity check guards only a continuation. (3) A superseding streamed forward skips the stream's
queued turns (`forward_streams`). Each needs the request id, which only a computer of the same chain
sees. (4) The follower table of a reply that ends on a processor (#763) hangs on the same id: such a forward ends it, or is sent its guesses.
**Fixed — (1)**: this node remembers the coordinator each conversation's FIRST admitted forward names
(`layer_forward::judged_as`) and a hand-off's originator, and honours a cancel only from that computer
(`request_owners::RequestOwners`, 4,096 conversations, 30 min after the last forward;
`dispatch::cancel_is_the_owners`) — the rule `hop_timings::HopHeld` already kept (#427). The one
legitimate cancel comes from the coordinator directly (`router::release_request_on_peers`), so nothing
legitimate is refused. Tests `only_the_coordinator_the_first_forward_named_may_cancel`,
`only_the_conversations_owner_may_cancel_it_here`. The change's own security review (2026-11-28) found
three holes in the first draft, all closed before it landed: one shared bound let a peer opening ~4,096
ids of its own evict a live conversation's record and then claim it (now each SENDER of forwards holds at
most 64 records, `MOST_A_SENDER`, and a full table gives up the least recently SEEN; test
`a_peer_opening_ids_by_the_thousand_pushes_out_only_its_own`); a forgotten-then-renamed id left a stale
place in the eviction order (the order list is gone); a hand-off decoding past 30 min had its
end-of-request release ignored (noted again as its reply ends).
**Residual of (1)**: a chain hop that names ITSELF as coordinator on the first forward a later computer
sees is recorded there as the owner — indistinguishable from a real coordinator without a signature. It has
already broken that reply (the later computers answer it); what it gains is the cancel there, and the real
coordinator's own cancel there is ignored until the record ages out (30 min). Closed by the same
coordinator-signed `(request_id, chain)` as (2).
**Open — (2) and (3)**: "first sender only" is the wrong rule for forwards — an unchained re-run after a
chain failure (`verify_may_chain`) and a failover that replaces a predecessor legitimately send from a
new computer. The rule the code supports: a DESTRUCTIVE forward (sequence 0 over a held cache,
`truncate_kv_to`, a superseding stream turn) only from the recorded coordinator or a computer that
already forwarded this conversation here; a continuation from a new one stays allowed. Closing it
against every in-chain computer needs the coordinator to sign `(request_id, chain)` — a wire change. The
residual that stays whatever is built: a conversation's predecessor supplies its activations and can
always poison them.

The security review of #510's `rebased_to` (2026-11-28, nothing exploitable in that change) noted in
passing, out of its scope: a far computer keys a conversation's cache by `(model_key, request_id)` off
the wire, and the reviewer found no binding of a request id to the peer that sent its forwards in
`daemon/dispatch/layer_forward.rs`. If so, a peer that LEARNS another conversation's request id — a
segment of the same chain sees it — could send forwards that truncate or clear that conversation's
cache on a computer serving another segment. Request ids are random UUIDs, so a stranger cannot guess
one; the question is only what a peer inside a chain could do. **Unverified**: read the forward and
`CancelInference` paths for a sender check (the release side, `release_request_on_peers`, names the
peers it tells) before deciding. Prior art: WireGuard binds every session to the peer's key, and
QUIC's connection ids are per connection, never a shared name another endpoint can address.

#### #450 — A peer's gossiped demand is taken at its word, and now weighs whole copies too
`P3` · security · **OPEN** — 2026-11-14 · history: #400 (the trade this widens), the security review of #400

`ModelDemandGossip` is accepted from any authenticated publisher with any finite `decayed_rate`,
under a region string the publisher chooses (`dispatch/mod.rs`, the `region.len() > 8` check is the
only bound), and `coverage::demand_for` sums every region's entry. Since #400 that figure is
`RoomWanted::demand`, and a part of a model asked for MORE takes the room of a copy of a model held
whole here. So a peer that announces one part of model X and gossips a very large rate for X makes
X's part `Scarce` on a full computer, and that computer gives back whole copies (up to the room
noted) to fetch it. Still kept: more than the floor of live holders (two others remain), not loaded,
never the owner's choice (`owner_chose`), re-checked before the delete. Before #400 the same lever
already shed copies kept by the count or region rule; the whole-model reach is new. Review: low.
A cap at the replica target's saturation (20) does not help (it still beats almost every model);
requiring first-hand demand breaks the motivating case (a 70B asked for by OTHER computers).
Likely shape: demand kept per PUBLISHER (the shared slot is per (model, region) today — gotcha #73's
shape), a model's demand the median or a trimmed sum across publishers, each bounded by what one
computer can serve. Prior art: libp2p-gossipsub's peer scoring (P4 invalid messages) bounds a
publisher's weight; Bitcoin's addrman buckets a source's claims by its network.

#### #475 — A full pool registry refuses every new pool, and nothing in it ever ages out
`P4` · privacy · **OPEN** — 2026-11-18 · history: the 11-18 sweep (consistency reviewer, dropped at 40% and kept here), #443 (what reads the registry)

`pool::manager::gossip::handle_pool_state_gossip` stores every verified `PoolState` in
`credits.pool_registry` up to `MAX_POOL_REGISTRY` (1,000), then refuses any pool it does not
already hold; the only removal is this node leaving its own pool (`pool/manager/mod.rs` ~941).
The owner signature is checked, but a pool is a keypair its maker mints for free, so one peer
can gossip 1,000 self-made pools and every later pool — a real one an owner set up afterwards —
never reaches `pool::scope`'s cross-pool readers (`listed_pool_members`, `cross_pool_extras`)
until this node restarts. Bounded in memory, so no exhaustion; the cost is the opt-in cross-pool
features going blind to new pools, and a long-lived node keeping pools that ended weeks ago.
Likely shape: #339's rule for holder lists — a newcomer takes only a STALE entry's place
(last gossip older than a few gossip intervals), never one still gossiping; the count kept per
publisher network (`NetGroup`) so one network cannot hold most slots. Not changed overnight
before a release: pool isolation is the security reviewer's to read (CLAUDE.md § Subagents).
Prior art: Bitcoin Core's addrman (`IsTerrible` entries are evicted first, a source's claims
bucketed by its network); the Kademlia routing table's replace-the-stale-entry rule.

#### #443 — "Another pool" costs whoever makes it three keys
`P3` · privacy · **OPEN** (residual: which pools — the review's two fixes and the wording done 2026-11-12) — 2026-11-12 · history: #176 (the switches), the security review of `b7ea7c31` + `fba9b343`

With Private Mode on and "Use other pools for models your devices don't have" switched on, a
request for a model none of the user's devices holds goes to the devices of ANY pool that lists
it (`pool::scope::cross_pool_extras` unions every such pool's members, no preference). A pool is
three keys and signatures their maker holds; a listing needs its owner's signature and the
member floor (`share_model_catalog_min_members`, 3), and a newcomer's trust (`DEFAULT_TRUST` 0.5)
clears the plaintext-prompt bar. So a stranger can make a pool that lists the popular models and
read the prompts of every user who turned the switch on. The switch always said "those computers
will see what you send"; the gap was that "another pool" reads, to this audience, as someone's
group of devices rather than anyone on the internet. Review: medium, plausible, consent-honest.

**Done 2026-11-12.** The switch's confirm and hint say "Anyone can start a pool, so those
computers may belong to strangers" (21 locales). The member floor is asked where the listing is
USED (`listed_pool_members`, the routing and the dashboard alike): a listing is admitted before its
pool's state may arrive, and nothing checked the count again once it did, so one key could list for
a pool of one (review, low). A pool's own catalog counts a device only on its own word
(`part_has_a_holder_where`), never a DHT provider record naming it (review, info). Tests in
`docs/invariants/network.md` § "Another pool's listing is acted on only through `listed_pool_members`".

**Residual — the owner cannot choose WHICH pools.** Not built, and why: a pool's id and name are its
maker's choice, so a tick beside a name tells a non-technical owner nothing they could check; a
trust bar above the newcomer's would never be met under private mode, where this node sends work
only to its pool and the pools it uses (trust here is earned from this node's own requests). What
would answer it: a pool reached by an invitation the owner accepted (Tailscale's node sharing — a
device is shared to you by its owner, never discovered), which needs a wire message and a consent
flow on both sides. Two smaller notes from the same review, kept here: a listing switched off is
not retracted and stays in other pools' caches up to `FOREIGN_POOL_CATALOG_MAX_AGE_MS` (2 h) —
no new exposure, since the pool's devices serve the open swarm anyway; and the switch's "ask
first" is in the dashboard only — correct, as the API key is the owner's agent.

#### #383 — A serving node's stream of checks is not tied to the peer that opened it
`P4` · network · **OPEN** — 2026-10-30 · history: #382's security review (low, pre-existing)

`daemon::state::forward_streams` keys a stream by `(request_id, layer_range, attempt)` with no
sender (`forward_streams.rs` ~121-126, used ~316), and `handle_layer_forward` never checks the
forward came from the peer that opened it. A peer that knows a live request id — in a lone far
segment's shape only the coordinator and that peer; in a chain, every hop — can send a forward in
the stream's attempt and occupy its turn, restart it, or mark it refused (#382's look-ahead is a
cheaper way to do the last). The forged forward itself already reaches the worker and corrupts that
request's cache, which is worse. Request ids are random UUIDs, so an unrelated node cannot aim at
one. No incident is known. Next: bind a stream to the sender that opened it (the authenticated
peer, as `requester_guesses` and `pending_prompt_admissions` are), and refuse another's forward
for it.

#### #301 — The router's per-conversation table (`KvCacheManager`) decides nothing
`P4` · cleanup · **OPEN** — 2026-10-17 · history: found by #251 (2b)'s split rig, whose control turn never reused a route

The router keeps a table of conversations that send `session_id` (`inference::kv_cache`,
`register_multi_turn` / `check_multi_turn_reuse`), saved to the `kv_sessions` tree at shutdown.
Every entry is recorded with an EMPTY route and nothing fills it in, so its `cache_holders` are
always empty and the "a holder went away" check can never fire; the hit/miss answer
(`cache_start_pos` in `router::mod`) only decides whether to re-register and is logged — it is
never handed to the request. The reuse that works is the worker's own prefix cache, keyed by the
prompt's tokens. The one branch that read a recorded route (`distributed_exec`'s "KV cache
affinity") could not fire and was deleted with #251 (2b). Next: confirm nothing else reads the
table (`UpdateCacheTokens`, the persisted `kv_sessions`, the diagnostics), then delete it or make
it record the route it claims to — deleting is likelier right, since the worker cache already
answers "where is this conversation's KV" by content.

#### #300 — A sender can fill the replay-memory share of the relay it sends through, refusing that relay's honest bodies here
`P3` · security · **OPEN** — 2026-10-17 · history: the second `security-reviewer` pass on #299

The relayed-body replay memory's per-network share (#299) keeps a flood from one network off
OTHER deliverers, never off the honest relay carrying it. A peer connected to the anchor sends
32,768 signed bodies addressed to this node from two minted origins (16,384 each, the per-origin
share); the anchor forwards them at its per-origin limit (`RELAY_FORWARD_MAX_PER_WINDOW`, 2,000
per 10 s, `daemon/state/relay.rs`), so in ~82 s the anchor's share here is full, and every body
the anchor relays to this node is refused for 5 min, again whenever the sender repeats it. Since
v0.3.241 (#298); #299 does not change it. Only relaying stops; direct paths are untouched. A
smaller per-origin share does not help (origins are free), and a per-target cap at the relay
only moves the refusal there. Next: have the relay count what it forwards per (sending peer's
`NetGroup`, target), so one network cannot push more than a fraction of a target's share through
one relay; size it against an honest split decode (~25 forwards and results a second per
stream). Wire → `security-reviewer` on the diff.

#### #30 — The plaintext-prompt trust bar sits exactly at the score an unknown peer starts on
`P2` · security · **OPEN** — 2026-09-10 · history: archive row #30 and § "The plaintext-prompt trust bar sits exactly at the score an unknown peer starts on"

`DELEGATE_MIN_TRUST == DEFAULT_TRUST == 0.5`, so a peer never observed — any fresh identity —
clears the bar that decides who may be handed a user's prompt in cleartext; the bar excludes
only peers with recorded misbehaviour. The equality is pinned by a test on purpose (the
coincidence must be re-affirmed, not inherited). Options: (2) separate "starting score" from
"required score" constants first — the smallest change; (1) raise the bar to
`DEFAULT_TRUST + 0.05` with a fallback when nobody is eligible (a small swarm could make a model
unservable); (3) require n observed well-formed results (BOINC-style adaptive replication). The
trust ratchet is already fixed (`a_peer_whose_output_is_always_malformed_gains_no_trust`).

#### #175 — Pipeline result sealing is never active for remote segments
`P4` · security · **OPEN** — 2026-08-21 · history: archive § "Pipeline seal — never active for remote segments; re-enable deliberately"

`dispatch/layer_forward.rs` calls `seal_layer_result(&mut result, None)`; `docs/ARCHITECTURE.md`
lists "Tier 2: Pipeline Sealing — NOT ACTIVE". Result token ids travel inside link encryption
(`network.enable_encryption`, default on) but not sealed end to end. To enable: unseal on every
coordinator result path (the decode steps in `distributed.rs`, not only `prompt.rs`), decide
whether one-hop forwards carry the `0x07` reply-to trailer (feature-bit gated), and measure the
per-token cost. First decide whether it buys anything over link encryption — the boomerang is
structural, not cryptographic, and peers see hidden states regardless.

#### #201 — A computer's claim to hold parts is self-attested — it earns credit and, since v0.3.271, use of the swarm
`P3` · network · **OPEN** — 2026-07-28, widened 2026-11-04 · history: archive § "Shard-hosting credits are self-attested — no proof of storage"; the swarm-use gate (`docs/invariants/network.md` § "A computer that shares nothing may look at the swarm")

Nothing checks that a computer holds the parts it announces. Two things now rest on that word:
hosting credit (`credit/ledger.rs`, dormant) and, since v0.3.271, whether other computers run its
requests at all (`daemon::state::swarm_use`, ≥ 2 parts). Release signing does not close it: it
proves a DOWNLOAD came from us, so a node updating itself installs only our builds, but no peer can
tell which program another computer runs — the source is public, and a build with the gate's
announcement faked speaks the same protocol. So the released program cannot take without giving;
a modified one can, by announcing parts it does not hold.
**Direction** (proof of data possession, a random-range challenge): a computer asked to serve a
peer's request checks one claimed part it ALSO holds, now and then (once per peer per hour, say) —
asks the peer for a random 64 KB of it through the ordinary part request and compares with its
own bytes; a wrong or missing answer refuses use for a while (the gate's refusal, no penalty
elsewhere). Mind: a metered hold answers parts as a miss (#277) and an upload limit answers BUSY
(#335) — neither is a failed check; a peer can relay the bytes from another holder in real time
(the known limit of a challenge without a deadline it cannot meet by fetching); and the check is
itself upload the peer pays for, so keep it rare. Other options recorded: proof of retrievability,
proof of replication, or paying only for observed service. Adjacent gaps: a Sybil can reset its
trust with a new key, and escrow token counts come from peers (#202). For credits, belongs in
`CREDITS_DESIGN.md` § 6's exit criteria.

#### #202 — A serving peer's own usage figure prices the request it served
`P4` · credits · **PARTIAL** — 2026-07-29 · history: archive § "A serving peer sets the price of the request it served"

`remote_generate.rs` adopts the peer's `usage.completion_tokens` (replaced by the coordinator's
delivered count only when the stream was truncated); `router` builds the cost from it and
escrow release clamps only at 0. Cheap bound: clamp to the request's `max_tokens`, prefer the
coordinator's own prompt-token count, and always take the completion count from tokens the
coordinator received (`stream.emitted()`). Belongs with credits enforcement.

#### #268 — Seventeen DNS advisories and a backported gossip fix wait on the libp2p 0.57 upgrade
`P3` · security · **OPEN** — 2026-10-14 (the v0.3.237 gate's `cargo audit`) · history: `SECURITY.md` rows RUSTSEC-2026-0118/0119; 0487/0489/0490/0491 added 2026-11-11 (CI's audit failed on them); 0504/0505/0511/0512/0514 added 2026-11-12 (the same); 0530/0531/0532 and gossipsub's 0534 added 2026-11-13 (the release check's audit, run by hand — guard `every_ignored_advisory_is_explained_in_security_md` since); 0549/0550/0551 added 2026-11-17 (CI's audit failed on them)

`hickory-proto 0.25.2` (an NSEC3 proof loop, an O(n²) name-compression cost, ~18 MB reserved off a
header's record counts per crafted packet, three panics parsing DNS TEXT the daemon never parses)
reaches the daemon only through `libp2p-dns` (bootstrap multiaddrs at startup) and `libp2p-mdns`
(link-local), which is why `SECURITY.md` accepts them. Five more (2026-11-12) are in DNSSEC validation, which
hickory 0.25 compiles only with a `dnssec-*` feature no build of ours enables — not in the binary at all; three
more of the same kind on 2026-11-13 (a delegation's NSEC/NSEC3 accepted as a denial) and three on 2026-11-17 (an
NSEC3 NODATA at a zone apex, an unsigned NSEC/NSEC3 in a denial, a record of another class marked secure). All
seventeen are fixed
in `hickory ≥ 0.26.2` / `hickory-net ≥ 0.26.2`. **gossipsub's RUSTSEC-2026-0534** (a PRUNE naming topics
never joined kept a backoff for each, memory a peer could fill) is fixed in 0.50.1, which needs 0.57: its fix
(PR #6707) is backported to `vendor/libp2p-gossipsub` and checked by the vendoring guard, so the upgrade
drops the backport with the copy's other patch carried over. The same day quinn-proto's two (0523: streams
opened past the limit; 0524: a Retry token sized the client's packets) were fixed by re-vendoring 0.11.19 with
PR #2976 carried over, and quinn-udp's 0538 (a receive loop that spun on macOS and the BSDs) by 0.5.16. libp2p 0.57.0
(2026-09-11) ships `libp2p-dns 0.45` on
`hickory-resolver ^0.26`, the fixed line. The upgrade is not a version bump: the vendored
`libp2p-request-response` patch must be re-applied to 0.57's crate, the direct `libp2p-gossipsub`
pin must move with the facade (two copies otherwise, see CLAUDE.md), and a 0.56 node must still
talk to a 0.57 one. Next: read 0.57's CHANGELOG for wire changes (gossipsub, identify, yamux),
then upgrade on a branch and run `split_rig.sh` with one node on each version.

### Parked — waiting on field data, a reporter, hardware or credentials

Open, but nothing to build until the named evidence arrives. Write field reports with their
leading zero (report #033 ≠ FUTURE_WORK #33).

#### #232 — A 14B split across a processor peer and an RTX 3060 took 48 s and gave no tokens
`P3` · routing · **PARKED** (field data) — 2026-10-07 · history: the report behind #230 and #231

A tester's `qwen3-14b` request on v0.3.229 split `4a3ac72e` (processor) L0-11 + `aa3d1e66` (RTX 3060)
L11-40: 48 s, 0.0 tok/s, where the processor peer alone gave 5.9-6.2 tok/s (95 s to a first token
when cold). No logs from either node. Two v0.3.230 changes bear on it — a computer that must first
load the model is waited for (+240 s) and charged for the load in routing (#129) — and a WAN split
is slow by design where the machines are far apart (`docs/plans/faster_than_local.md`). Re-check the
same shape once both peers run v0.3.230 (the coordinator's `pipeline candidate … cold_load_ms=` lines
and `DIAG: request complete`) before treating it as a defect.

#### #227 — An advertised cloud model answered 404 in ~1 ms, and the cloud catalogue read 0 until a restart
`P3` · api · **PARKED: unconfirmed since 0.3.224-0.3.228** — 2026-10-06 · history: a tester's report, 2026-10-06

On a tester's CPU node (since retired, with the provider key): `cloud_models_available` read 0 for
days and 80 after a restart (stale cached state that reads exactly like a dead API key). With 80
advertised, `mistralai/mistral-large` and `deepseek-ai/deepseek-v4-flash-0731` answered HTTP 404
in ~1 ms with a body listing only local models — never reaching the provider; `openai/gpt-oss-20b`
routed but returned `status: ok` with empty content after spending its whole token budget (a
reasoning model's output may have gone to its scratchpad). Needs a node with a provider key to
reproduce: compare `/v1/models` with what the router resolves for each listed cloud id.

#### #90 — The message dispatcher once stopped consuming for 45 minutes while the node reported itself healthy
`P2` · reliability · **PARKED: waiting for a recurrence** — 2026-09-18 · history: archive row #90, `memory/next_up.md` § "#90 — what is ELIMINATED"

Every inbound swarm message shares one consumer, so a stall is a total outage. Now detected
(`dispatch_stalled_for` / `DISPATCH_STALL_AFTER`, the liveness marker names the last message
kind — `last_dispatch_kind`, at `error!`) and the node withdraws its capacity, but the stall
itself is unexplained. The DashMap-guard-across-await fix (`clippy.toml` lint) fits best and is
unconfirmed; no genuine recurrence since 2026-09-24 (the 09-23 and 09-25 firings were a
whole-PC freeze and a host network loss). Eliminated, so not re-derived: `cancel_request`
(bounded in .189, stall recurred on .189), the manifest-arm lead, the key-rotation coincidence,
blocking DB calls (fixed in .191, fired 0 times). ⚠ Two arms log below the node's level, so the
last visible line before a wedge can be unrelated. `release_request_kv` has the same unbounded
shape but runs in a router task, and the supervisor still cannot see a hung (non-exited) task.
Field reading, report #036 (2026-10-14): 0 "The message dispatcher has taken nothing off its channel" lines in a
tester's six days of logs (0.3.229 → 0.3.238).

#### #49 — Auto-prune reportedly evicted parts the swarm held no other copy of
`P2` · storage · **PARKED: one line from the reporter's log** — 2026-09-11 · history: archive row #49

Not reproduced; do not fix on reasoning alone. Prune treats a holder claim as proof of
redundancy (`can_reacquire`) — an over-count is unsafe, an under-count only conservative. Two
changes on 2026-09-17 shifted the priors (a holder is claimed only after VERIFIED; the budget
measures the directory, with an orphan reclaim pass). Needed: whether `Peer returned empty shard
data` precedes the stalls in the reporter's log (a stale DHT provider record — see #177) or
nothing from the peer does (a vanishing request). If it recurs, check the new directory-based
disk pressure against the orphan reclaim pass first.

**The reporter's fuller account, 2026-10-06** (his CPU node, ~0.3.173, since retired):
`auto_manage.max_storage_mb = 8000` with 7839 held, `resource_pressure=0.98 pressure_urgent=true`;
afterwards gemma-2-2b-it lacked shard 0 and qwen2.5-0.5b its shard 2 — two models he believes it
was the sole holder of. Re-fetching gemma's shard 0 looped `stalled shard download — cancelling +
retrying … stall_secs=30` against two different peers, both stalling rather than refusing. He
recovered it through `/api/admin/hf/download-shards`. The question above is asked of him again
(he offered logs). Since then, on the code side: a sole live holder cannot be shed (`sheds_at`
needs more live holders than a target that never drops below `min_replicas`), and the stall
loop is the shape of a stale provider record.

#### A disputed shard is kept but the disagreement is never settled (#61)
`P3` · storage · **PARKED: one field reading, none disputed** — 2026-09-13 · history: archive row #61 and § "A disputed shard is kept but the disagreement is never settled"; report #036

Fallout of #60 and strictly better than what it replaced (deleting good data): a part that
disagrees with an unbacked hash is kept, served and recorded (`ModelRegistry::bytes_disputed`
since 2026-10-03, with the hash the bytes DO have, which is what the node now announces for
the part; guard `every_path_that_keeps_disagreeing_bytes_records_the_dispute`; a "Disagrees"
badge and a diagnostics line), but nothing settles it. For a model whose canonical upload is
known the heal now re-checks a part that falls into dispute against the upload and replaces
the copy if its bytes are not the upload's; a dispute whose bytes pass that check stays open. Do not build before a
reading: look for `-- shards
kept despite disagreeing --` in a diagnostics report from a peer-fed node. The one-upload rule
(#151, v0.3.221) should make disputes rarer. Designs: (1) self-attestation — free, but makes a
node refuse to converge on the swarm's dominant build; (2) settle from the origin without
deleting first, under a NEW marker (not `shards_needing_repair`, whose drain clears marks for
on-disk files), rate-limited, requiring an `hf_source`. A second narrow gap: the startup sweep
keeps and advertises such a part while the auto-manage rescan skips registration, so the file
sits unserved with its storage spent.
**The reading, 2026-10-14 (report #036):** a peer-fed node on v0.3.238 holding 169 parts of 29
models — `shards kept despite disagreeing (0) — none`. One node, zero disputes: still nothing to
build; read the line again in the next peer-fed report.

#### #32 — A long prompt on the boomerang path died with a card out-of-memory mid-compute
`P3` · memory · **PARKED: the reporter's card** — 2026-09-09 · history: archive row #32 and § "A long prompt on the boomerang path dies with a CUDA OOM mid-compute"

The mechanism is fixed (the cache grew by `Tensor::cat` in 512-position steps; now reserved up
front, `kv_cache::set_reserved_positions`, A/B via `SWARMLLM_KV_RESERVE`). The field OOM was
never reproduced — an 8 GB card here cannot reach 20k tokens. Closes when the reporter (or a
larger-card rig) re-runs a 20k-token prompt on v0.3.208+ with `growth_steps` 0 in the debug line
and no mid-forward `CUDA_ERROR_OUT_OF_MEMORY`. Still unmeasured: activation and workspace
memory during the prompt pass is not part of what admission charges.

#### #36 — Qwen3-8B with tools reportedly emits Harmony tokens (`<|start|>`/`<|end|>`)
`P3` · model-support · **PARKED: the reporter re-testing** — 2026-09-10 · history: archive row #36

Not reproduced; nothing in `src/` emits those tokens. #35 (a model's own tool framing was never
rendered) fixed the likely cause in v0.3.171. Needs the reporter on a current release — and, if
it survives, their model file and a request log. Close if no reply.

#### #82 — The iOS on-screen keyboard has never been exercised against the locked page shell
`P3` · ux · **PARKED: an iOS device or the #034 reporter** — 2026-09-14 · history: archive row #82

Raised by the #81 fix (the shell is locked to `dvh`, the chat input at the bottom). There is no
WebKit engine here to test. Ask the report-#034 tester whether the input stays visible with the
keyboard up; only if not, try `interactive-widget=resizes-content` in the viewport meta.

#### #434 — Two peers' 27B requests ran on the processor after the card ran out (card_mb=0)
`P2` · memory · **OPEN — the next refusal names what it was asked for (v0.3.332)** — 2026-11-08 · history: #367 (d), field report 2026-11-08, AU 2026-12-05

**Seen again from this node, 2026-12-05 19:03Z** (`~/swarmllm-gate/chain27/`, a pinned Qwen3.8-27B chain: this card
layers 0-21, AU's 3060 21-64, both on .331): AU's freshly spawned worker for 21-64 ended on its FIRST forward, an
88-token prompt pass — "worker fatal error: … q35_ffn: DriverError(CUDA_ERROR_OUT_OF_MEMORY) [the card then: 88 MB free
of 11902 MB; this worker's pool holding 10240 MB, 8735 MB of it in use (caches 16 MB, saved prompts 0 MB) and 1504 MB
kept to hand out again; its graphs 0 MB; outside them 1574 MB]" — and the model was pinned to its processor: the next
asks of AU alone read 3.3-3.8 tok/s and a 47.6 s first token, where the same route read 8.7 tok/s at 17:28Z (bench
stopped so the pin would not keep doubling for AU's users). **What the text rules out**: (3b)'s rerun had no saved
prompts to let go; a processor-held projection whose copy to the card is refused already runs on the processor
(`layers::note_projection_stayed_on_the_processor`), so the copies (#138) did not end it; the graphs held nothing.
**What it cannot say**: which request was refused. On a 3060 every product of ≥ 9 rows goes to MMQ (#325), whose
buffers are small (an 88-row product's output is 12 MB); one that finds no room falls through to the older kernels,
and at ≥ 64 rows that is `mul_mat_via_f16_cublas`, which asks for the WHOLE weight as f16 (356 MB for this 27B's
merged gate|up) — the likeliest refused request, as an MMQ refusal is swallowed and this error came through. But
the 1504 MB idle may be what the failed forward freed while unwinding, and the q8_1 kernel's buffers are MMQ's size,
so "answer MMQ's no-room with q8_1, never the f16 copy" is a rescue only if the f16 copy was what the card refused.
**Built for v0.3.332**: the report names it — "the last request turned down for good in this worker's life X MB (n
so); asked again …: n, granted: n; products MMQ found no room for: n" (vendored `allocations_refused_for_good`,
`cuda_pool::refusals_so_far`, `kv_budget::card_when_it_ran_out`; counted where the device's own buffers are asked for —
a cuDNN workspace or a copy between two cards is not, so "in this worker's life" says when), and the text reaches the
asking node in the segment's error, as tonight's did. Checked on this card with the fault switch (DIAGNOSTICS §
"Which request the card turned down"): MMQ's 22 MB output refused, the older kernels' own output refused, the worker
ended and the model went to the processor — the field's chain — and the report read "22.0 MB (3 so) … MMQ found no
room for: 1". **Next**: AU's next refusal on .332. ~356 MB after MMQ short of room → answer
`MmqFailure::NoRoom` with `mul_mat_via_q8_1` and a refused f16 copy likewise (prior art: PyTorch's cuDNN convolution,
`aten/src/ATen/native/cudnn/Conv_v7.cpp` `AlgoIterator::try_all`, catches `c10::OutOfMemoryError` on one algorithm's
workspace and tries the next — never a smaller workspace for the same one); a product-sized request with no MMQ
refusal → the forward's
working set outgrew the room a hybrid segment's admission left it (`prime_pool_for_prompt` predicts a FIRST forward
from its activations alone), and the fix is there.
**And the fallback asks for less (2026-12-14):** the f16 copy is dequantized a block of rows at a time
(≤ 64 MB; llama.cpp's matmul op takes a row range of the weight), each block's GEMM writing its rows of the result in
place (`SWARMLLM_F16_WEIGHT_BLOCK_MB=0`: whole, the A/B). A card test with MMQ's no-room injected goes red without the
blocks and green with them. Measured with every prompt product on that route (`SWARMLLM_QMATMUL_MMQ=dp4a`, an 8B whole
on this card, four alternating pairs): prompt speed 0.997×, the card's peak 320 MiB lower — evidence in
`docs/invariants/inference.md` § "A prompt pass on the card multiplies quantized weights on the tensor cores". What
stays open here is AU's next refusal: whether this request was the one the card turned down.

A tester's node (RTX 3060 12 GB, v0.3.278, its own 14B run recovering every refusal: asked_again 32, granted 26, 7
forward reruns, no pin) still loaded two peers' requests with `card_mb=0` earlier that day — qwen3.8-27b at 01:01Z and
qwen3.6-27b at 01:42Z. The report carries no log around them, so whether a pin (`CpuPins`) or the admission placed
them there is undetermined. Wanted: the node.log lines from a minute before each.

### Ideas — researched, not scheduled

Each has a reason it is not being built now. Pick one up only when its trigger appears.

- **#204 — A trained draft head (EAGLE-3)** (archive § "Tier 1" → C). 3-6× decode on supported
  models, but needs externally trained heads per model, a manifest extension to distribute
  them, and a hosting policy. Local GPU decode is already ~97% of llama.cpp. Trigger: decode
  speed against llama.cpp becomes the priority again.
- **#205 — Stream activation deltas instead of activations** (archive § "Tier 3" → H, and
  SWARM-SPEC Layer 4). 2-4× fewer bytes on the wire, but WAN splits are bound by round trips,
  not bytes (`faster_than_local.md`). Trigger: evidence that bytes bound a real WAN split.
- **#206 — Overlap send and compute inside one forward (Tier 4K)** (archive § "Tier 4" → K).
  The chunked send shipped in R139 behind `inference.streaming_chunked_send`, default OFF and
  never field-tested; request-response-path chunking (~50 LOC), the WAN bench and worker
  row-tiling remain. Trigger: `examples/3node_inference_bench.sh` with the flag on and off at
  5/25/100/200 ms between two real networks — if it never wins, delete the flag and its code.
- **#207 — FP8 activations on the wire** (archive § "Tier 5" → L). Needs Hopper/Blackwell
  hardware; consumer cards have none. Trigger: FP8-capable nodes in the swarm.
- **#208 — Size parts to each node's capability** (archive § "Adaptive shard sizing from node
  capability"). Part layout is global, so per-node sizing needs a negotiated layout or sub-part
  ranges inside one manifest — and must keep every node on the SAME upload (#151). The
  prerequisite contiguity bonus exists; measure whether it keeps pipelines shallow first.
- **#209 — Stream layers through the card for a model too big for it** (archive § "Rolling
  shard load — stream layers through the card"). Weeks of work: a layer-major streamed prompt
  pass reusing per-layer placement (`hybrid.rs`), measured at 14k tokens with
  `examples/prefill_bench.rs`; decode streaming pays only with wide speculation (#194's f16
  card cache, its prerequisite, shipped in v0.3.232).
  **What chunk-major costs today (2026-12-05, the v0.3.331 README rebench against v0.3.330's release check; an ABBA
  the same afternoon had both releases level):** Qwen2.5-14B on this 8 GB card and the processor, a 1,812-token prompt.
  With 23-26 layers on the card the prompt went in chunks of 1,124 tokens (card room 1,255 MB): two chunks, read at
  740-780 tok/s. With 25-28 on the card, chunks of 621 (room 1,061 MB): three, 600-610 tok/s, while writing rose
  15.3 → 17.1 tok/s. Every chunk reads the 20-22 processor-held layers on the card
  (`DIAG: processor-held layers read a prompt on the card`), so the third chunk cost ~0.6 s, about 3.5 GB of weights
  over the bus. Per chunk, the upload is paid again: the more of the model the card holds, the slower a hybrid reads
  its prompt, and a long prompt pays it once per ~600 tokens. A layer-major pass pays it once a layer.
  **Again 2026-12-11 (the v0.3.339 README rebench of the published v0.3.338, card idle at 698 MiB):** 27 layers on the
  card left 1,177 MB of room, chunks of 816 tokens — three for a 1,803-token prompt — read at 530-590 tok/s, against the
  release check's own 26 layers, 998-token chunks (two), 677-758 tok/s on the same binary; writing 15.1-16.4 against
  14.3-15.3. An idle card holds one layer more and reads a long prompt a quarter slower.
  **Cause, not correlation (2026-12-12 21:12-21:34Z, `DIAGNOSTICS.md` § "A split's arms differ by what held the card
  when each LOADED"):** the published v0.3.341 against itself, both orders, the candidate loading beside 300 MiB held
  only until its layers were placed: 22 processor-held layers read each 1,806-token prompt in one forward (1,399-1,483
  ms), 20 in two (1,795-1,935 ms) — reading +21%, writing −6% (medians of 16 replies a side). The two placements are a
  trade only because the prompt
  pass is chunk-major; a pass that reads the whole prompt with each layer's weights copied once keeps the most layers
  on the card AND the one-copy read. **A cheaper road than streaming, to try first:** the chunk is sized by the
  largest copied layer's per-token activations (`layers::prompt_bytes_per_token`: each projection's input and output
  rows at f32 — on the 14B, 486 KB a token, the feed-forward's 13,824-wide rows the larger part, against ~20 KB a
  token for the hidden state between layers). Run a copied layer's feed-forward over the chunk's rows in blocks
  inside its one call — its weights already on the card — and the chunk's ceiling rises toward the whole prompt at
  the same placement. Prior art: Mini-Sequence Transformer (Luo et al. 2024, arXiv 2407.15892) splits a sequence
  into mini-sequences for the MLP and LM head to cut intermediate memory; FlexGen's zig-zag block schedule (Sheng et
  al. 2023) reuses a layer's loaded weights across many rows before moving on; llama.cpp answers its op offload's
  per-ubatch copy with a larger `-ub`. To measure first: the pool's growth per token against the 486 KB counted (the
  figure errs high on purpose — its doc comment: 0.36 MB counted against 0.22-0.28 the pool grew by), so the gain is
  predicted from what the card really takes.
  **Prior art, researched 2026-12-12 (four searches):** llama.cpp's op offload copies host weights again for every
  ubatch (from `GGML_OP_OFFLOAD_MIN_BATCH`, 32), and its users raise `-ub` at a VRAM cost; its prefetch PRs (#7315,
  #21067) overlap a layer's copy with the last one's compute but need pinned memory and a staging buffer. SharpInference
  #388 is this problem, its fix tracked as one upload of each layer a prompt. Mini-Sequence Transformer's row blocks
  are exact (rows are independent). Traps: size a block from the largest SIMULTANEOUSLY live set (gate, up, their
  product, the casts), keep blocks whole tiles (≥ 512 rows, a multiple of 256), block attention over QUERY rows only
  with the whole K/V held, reuse one scratch buffer in ~600 MB of room. Pinned memory is no lever here: this card's link
  is 6.7 GB/s and pageable copies reach 6.5 (#138 (1c)). **Not the f16 weight copy either:** `mul_mat_via_f16_cublas`
  dequantizes a whole weight (283 MB for the 14B's gate|up), but on a card with int8 tensor cores MMQ runs every
  product of the prompt (`mmq_mma_layout`), so that copy is only MMQ's fallback (#434). What fills the 521 MB a
  512-token forward of the copied layers takes is the first thing to measure.
  **Step 1 done 2026-12-13 (v0.3.343):** a long chunk's feed-forward blocks share ONE copy of a
  processor-held layer's gate, up and down (`Mlp::copied_for_blocks`; A/B `SWARMLLM_FFN_BLOCK_COPIES=each`). Before, a
  chunk past 1,213 tokens on the 14B copied them once a block — the timed 1.8K prompt's first forward at either
  placement (gotcha #1288; `docs/invariants/inference.md` § "A split's processor-held layers read a prompt whole on the
  card"). Copies counted by a card test.
  **Step 2 done 2026-12-13 (v0.3.343):** a copied feed-forward is cut in 512-token blocks
  (`Mlp::copied_block_tokens`, the one answer for the forward and the slope) and the chunk slope charges its wide rows
  only up to one block (`PromptActivationBytes`: 216 KB a token past the block on the 14B against 486 before); A/B
  `SWARMLLM_COPIED_FFN_BLOCK=budget`. Predicted ~1,700-2,200 tokens a forward at the 20-layer placement.
  **Copy ring priced once, done 2026-12-13 (v0.3.343):** a measured forward that made the 256 MB
  ring counted it (one .341 arm took 521 MB for 512 tokens, the others ~266) and a forward after an idle trim made it
  unpredicted; `split::model::forward_take` now leaves it out of a take and `PromptRoom::copy_ring_to_make` adds it to
  a prediction and the prime only while the card holds none (invariants § "The copy ring is priced once"). Residual:
  a worker's first forward primes without it (unseen until made). **Speed of the three together**: the v0.3.343
  release check, A/B/B/A against v0.3.342 on the downloaded builds (all three #209 changes together; nothing else in
  .343 touches a local split's prompt), the 14B split at 21 processor layers in every arm, a 1,800-token document:
  reading 540-609 → 701-745 tokens a second, **1.29x** (AB 1.27x, BA 1.31x, first-of-pair 1.01x), writing 1.05x;
  mechanism seen in both candidate arms (`one_copy=true`, `ffn_block_tokens=512`, the ring's DIAG line, no fallback)
  and in neither previous arm (`~/swarmllm-gate/v0.3.343-alpha/out/speed.verdict`). Each step alone is still
  unmeasured (`~/swarmllm-gate/ffn1213/run2.sh`). **Next past one chunk:** a layer-major pass for
  prompts the card's room cannot hold in one forward.
- **#210 — A quantized matrix-matrix kernel (tinyBLAS-style)** (archive § "Why the quantized
  matmul plateaus at ~1.5x…"). Batching plateaus at ~1.5× because there is no quantized GEMM;
  dequantize-once measured 11.8× worse. A hand-written SIMD kernel per format and instruction
  set, aimed at the prompt pass, not decode batching.
  **2026-10-26: it is also what a split's guesses cost on a processor.** The live node served a
  peer's Llama-3.3-70B checks on its [0,19) (10 layers on the card, 9 on the processor). A check
  cost about 200 ms plus about 55 ms a guessed position (2 positions 248-330 ms, 6 positions
  444-533 ms over 19 forwards, 8 positions 518-565 ms). That is ~6 ms a processor layer a position,
  compute-bound near what 16 AVX2 threads give. Across a 70B chain's ~50 processor-held layers it
  holds the guesses a check pays for to ~3 (#351).
  **Corrected 2026-10-26 by a clean measurement** (`faster_than_local.md` § 8.1, idle box, min of
  pairs, 8 threads): the cost is NOT linear in positions. Up to 4 rows a check is nearly free
  (the 70B's layers: 1.04× at 1 row, 1.12× at 4); past that each row costs ~3-4 ms a processor
  layer (2.09× at 8, 17.4× at 64), and our kernels match llama.cpp's at every width. The live
  node's line above blends the flat part with the steep one (3, 7 and 9 rows on a loaded node).
  This kernel would lower the steep part — what a TREE on a processor pays — not a chain's 3-4 rows.
  Prior art (read 2026-10-26): llama.cpp's CPU repack, `ggml_gemm_q4_K_8x8_q8_K`
  (`ggml-cpu/arch/x86/repack.cpp`, PR #12332):
  - weights are interleaved 8 columns at a time at load (`block_q4_Kx8`), activations packed
    4 rows at a time (`block_q8_Kx4`);
  - the 4-bit unpack runs once per tile, outside the 4-row loop that runs `maddubs`;
  - it engages at `nrows > 3`, rows left over taking the one-row path;
  - measured: pp512 +61% for Q4_K_M on a Ryzen 7600X, token generation −2%;
  - there is no x86 kernel for Q6_K or Q8_0 (tinyBLAS covers Q8_0/Q4_0, not K-quants), and none
    in Rust.

  Not bit-identical to the one-row dot unless the scale arithmetic is reproduced row for row. A
  check must stay rank-identical to a one-position step, so judge it against llama.cpp, never by
  bytes.
  **Narrowed 2026-11-28 for Q8_0** (`docs/invariants/inference.md` § "Q8_0 takes two weight
  columns a pass"): llama.cpp's Q8_0 prompt on x86 is tinyBLAS's 4 × 2 tile, not a repack; ours
  now takes two columns × four rows a pass, bit-identical, with the row block sized by bytes and
  the outputs written in place — Llama-3.2-1B Q8_0 pp512 at 4 threads 108.8-111.7 → 116.6-121.5
  tok/s against llama.cpp's 147. **ONE call read 2026-11-29** (`~/swarmllm-gate/deep/fr/cmpllama_1129.sh`,
  4096 × 512 × 14336, 8 threads, two rounds): Q8_0 ggml (tinyBLAS) 131.8-136.5 ms, ours 143.3-145.9
  (one column 155.9-157.9) → the kernel is 6-10% behind, not 20%; at 4 threads ours is 238.9-240.3 ms,
  and our 1B pp512 profile spends 95% in the matmuls at a flat ~235 GFLOPS on every shape.
  **Narrowed again 2026-11-29**: the two-column pass converts its scales once a block and picks
  lanes in-lane (llamafile's way), bit-identical — that call 123.3-123.9 ms at 8 threads (194.3-198.5
  at 4) against 150.3-156.9 (241.4-246.2) the old way, and 1B Q8_0 pp512 at 4 threads 137.7-143.5
  tok/s against 116.2-118.6 (llama.cpp 147; `docs/invariants/inference.md` § "And its scales are
  converted once a block"). ggml's
  perf case cannot be held to 4 threads (`N_THREADS/2`), so where the rest of the 4-thread gap lies
  is open. ⚠ Its Q4_K (132.0-133.5 ms, ours 86.4-98.3) is NOT what llama-bench runs: the test's
  plain buffer skips the repack (`repack.cpp:5006`, AVX2 and rows % 8 → `q4_K_8x8_q8_K`, 8 columns
  × 16 rows a tile, int32 → f32 per 64 values, so not bit-identical to `vec_dot_q4_K_q8_K`).
  What is left: (a) the 4-thread Q8_0 gap — build `test-backend-ops` with `N_THREADS` at 8 (or time
  `llama-bench -t 4` against ours by op) before another kernel is guessed; (b) Q4_K / Q6_K against
  the repack, with a llama-bench model, not the perf case; ours is level only at 8 threads on the
  3B (README).
- **#470 — Keep a saved prompt on disk when memory needs its room (a third tier)** — **NARROWED 2026-12-14 by #605**:
  the owner's conversations are now written to disk at each pause (`split::saved_prompts`), so one evicted from
  memory afterwards is read back from there; what is left is a write AT eviction for a prompt read for another
  computer (never written, by design) and the restore weighed against the prompt pass. (2026-11-17, from llm-d 1.0's
  announcement, asked about on Discord). A saved prompt (`PrefixCache`) lives on the card or in host RAM and is dropped
  when room is wanted; reading a 20-50k-token agent prompt again takes minutes on a processor or a split. llm-d tiers
  it card → host → SSD (vLLM's OffloadingConnector, Mooncake, SGLang's HiCache; LMCache likewise) and reports first
  token −40% on 50k-token prompts with a networked file tier (Managed Lustre) against host RAM alone. Prior art: those
  four — read their eviction order and write-back cost before designing; llm-d's prefix scorer is already cited for #3
  (c)'s hand-off belief.
  **Read 2026-11-17 (official docs, not their source):** vLLM's OffloadingConnector copies prompt blocks to RAM as they
  are made (async DMA; `offload_prompt_only`; RAM evicts LRU/ARC; the `fs` tier is fed only through RAM, with no disk
  cap or eviction of its own; files under `<model>_<digest of model, block size, parallelism, dtype>/`; its blog names
  tiny blocks as the trap, and a copy competing with compute cost 6% at 0% hits). LMCache writes EVERY chunk (256
  tokens, one file each) through an async queue, LRU on a GB cap (default 0 = off), reads block, `use_odirect`. SGLang
  HiCache offers write-through / write-through-selective (by hit count) / write-back, and warns write-through needs spare
  bandwidth; prefetch from 256 hit tokens, host → card layer by layer. llama.cpp has NO disk tier (`--cache-ram` is RAM;
  `--slot-save-path` is a manual call that blocks its request). **None weighs a disk read against recomputing the
  prompt, and none checks a file's content** — both are ours to add. Take: write-BACK (on eviction, off the serving path;
  `make_room` already runs before the copy), a minimum length (the 8,192-token DIAG's line), a size-capped LRU directory
  keyed by a digest of the upload (`model::canonical`), KV type and format version, a hash on read, temp name + rename,
  and a restore taken only when prompt tokens × the measured prompt rate beat the file's bytes ÷ the measured disk rate.
  Trigger: a
  field log showing long prompts read again after an eviction (count prefix-cache evictions of long entries and
  `PromptCacheMiss` first). **Countable from v0.3.297** (2026-11-17): `DIAG: prefix-cache let go of a long saved prompt`
  (≥ 8,192 tokens, with why) — before it a save's line only COUNTED what it let go (`evicted_before_copy`), never how
  long, so a log could not show the trigger either way. This node's log 10-31 → 11-17: 1,212 saves (916 letting
  something go, lengths unknown), 1,200 hits, 24 room releases, 1 miss. Not llm-d's prefill/decode split or wide
  expert parallelism: both move gigabytes between
  machines a step, datacenter links only.
- **#211 — Runtime AVX2 dispatch in vendored candle** (archive § "CPU nodes ship with the fast
  quantized kernels compiled out"). Since 2026-08-06 every x86 asset is `x86-64-v3` with a
  `-baseline` sibling the updater picks (`update::host_asset_name`); one binary would mean
  carrying a SIMD patch (~21 functions in `quantized/avx.rs`, ~8 sites in `k_quants.rs`) across
  every candle upgrade (upstream huggingface/candle#1818 is open). No baseline .deb/.rpm
  exists. Trigger: reports from pre-2013 CPUs.
- **#212 — Cost a model swap on the card instead of an idle-time floor** (archive § "Cost the
  GPU swap properly, instead of using idle time as a proxy"). `VRAM_MAKE_ROOM_MIN_IDLE_SECS`
  (5 s) already banked 12×; replace it with load time versus the expected processor cost over
  the next turns only with both figures measured on a machine where they differ from the dev
  laptop (a first attempt recorded processor cold starts and was reverted).
- **#327 — Route a split's far hop through a peer with a shorter path (detour routing)**
  (2026-10-23). A flow advances E tokens a round trip, so its speed scales with the round trip,
  and the internet's own route is not always the short one. TH↔AU, the split this project
  measures on, is ~400 ms because True (Thailand) and TPG (Australia) meet in Los Angeles: traced
  Chiang Mai → Bangkok → Cogent LAX (211 ms) → Sydney → Melbourne, while from the same machine a
  Melbourne host on another network answers in 185 ms and Singapore in 41 ms. A peer in
  South-East Asia, or on another Australian network beside the far half, could carry that hop at
  about half the round trip — roughly 2× on this link (Detour, Savage et al. 1999, and RON,
  Andersen et al. 2001, found a shorter one-hop detour for a large share of internet paths). What
  it needs: peers' measured round trips to each other (a network coordinate cannot show it — a
  detour is exactly where the triangle inequality fails), a relayed tensor forward that stays
  sealed to its destination, and the relay's bandwidth asked for, not taken (~20 Mbit/s each way
  for a flowing 7B). Trigger: a peer that would shorten a split's hop by ≥ 30%; today's swarm has
  none (its Melbourne peers are all on TPG, its Thai peers on True, the rest in Europe).
- **#328 — Private work on attested hardware (confidential computing)** (2026-10-23,
  `docs/plans/private_inference.md`). The one design under which "no machine but yours and
  attested hardware reads the conversation" is TRUE: route a request marked private only to
  peers whose NVIDIA confidential-computing report (H100/H200/H20/H800, B200, HGX B300, RTX PRO
  6000 Blackwell Server Edition; no GeForce card) and TDX/SEV-SNP quote verify, nonce-bound to a
  key generated inside the attested VM, at 4-8% cost (2409.03992). The alternatives were
  measured out: cryptography is ~220 s a forward on a 390 ms link from rounds alone (PermLLM's
  ~20 a layer), and disguised states fall to the public weights (2505.18332). Needs a verifier
  for the certificate chain and measurements (security review), a capability bit, and a scope
  beside `pool::scope::request_scope`. Trigger: a swarm peer with such a card; today none.
  **2026-12-27:** masked delegation (Maverick, arXiv 2609.10264) hides the prompt from ONE untrusted machine with no
  extra work for it, and still costs four waits a layer and word: ~12 s a word for a 32B between homes 30 ms apart, and a
  table of ~1 TB on the asker's side. Its own trigger is in § 5 of that document.
- **#789 — Check a sample of a peer's products** (2026-12-27, `docs/plans/private_inference.md` § 5). A peer that answers
  fluently and wrongly earns trust today (`router/spot_check.rs` sees only malformed replies). Prior art: Freivalds'
  check, as Slalom and Maverick use it: for public weights `W` keep `r W` for a secret random row `r`, and a claimed
  `y = W x` must satisfy `r y = (r W) x`. For a 32B the rows are 84 MB in all. Streaming every product costs 13.8 MB a word, so
  a home line can carry a sample only: the peer commits to a word's products (a hash), then is asked for one at random.
  To settle first: our kernels are not exact, so the check needs a tolerance measured across card, processor and ARM; an asker
  without the part needs somebody it trusts to make `r W`; and one product says nothing of the steps between two. Trigger: a
  peer seen answering wrongly, or credits waking up (then there is a reason to cheat).
- **#330 — Move a peer that connected over TCP to QUIC** (2026-10-23). A split runs 23% faster
  over QUIC (BBR) than TCP (Cubic) on the real TH↔AU link (16.68 against 13.52 tok/s, transport
  forced per arm; `docs/invariants/network.md` § "One dial per PEER"), but a connection keeps the
  transport of the dial that won, and libp2p never migrates. Since 0.3.249 peer exchange carries
  both addresses QUIC first, so this matters only where a node was handed TCP alone (a sender on
  0.3.248 or older, an inbound dial over TCP). Shape: when the peer's own Identify lists a direct
  QUIC address and our only direct connection to it is TCP, dial that QUIC address too and move
  traffic once it has carried an exchange — the vendored request-response ranks a NEWER
  connection last on purpose (gotcha #353: a fresh connection dead in one direction held a
  request 480 s), so either it learns that a QUIC connection which answered beats TCP, or the
  TCP connection is closed while nothing is in flight on it. Trigger: the field still shows TCP
  splits once the anchor runs 0.3.249. **2026-10-24, the anchor on 0.3.249:** a fresh node's first
  peer exchange (from the anchor) listed QUIC first for every peer, and it reached Belgium and
  Melbourne over QUIC within a second; every remote connection of the live node was QUIC. Not
  fired — re-check `DSD: request complete` transports on field splits after .250.

- **#352 — Decision models: `POST /v1/systemone`, label probabilities from one forward pass**
  (field report #038, 2026-10-25, v0.3.251). A tester asked for the route llama.cpp added in PR
  #29818 (merged 2026-10-02; `tools/server/server-decision.cpp`, 1,636 lines). The request is a
  `state` plus typed `questions` (`choice` / `noul` / `score`), and the answer is one probability
  distribution per question with `output_tokens` 0. LiteLLM proxies it, and so does `/v1/decisions`.
  Checked 2026-10-26 (the report's "llama.cpp is the inference core" is wrong; ours is candle):
  - Of the five models named, three are plain readouts of next-token letter logits, all `qwen35`,
    which runs here: `ggml-org/OpenJev-GGUF` (27B), `Mapika/decider-2b-GGUF`,
    `ZY-Lee4/QJev3.5-0.8B-GGUF`.
  - Laya is a ModernBERT encoder (unsupported architecture). Kev-4B and JEV-9B need extra head
    tensors.
  - Each `<arch>.decision.type` has its own prompt rendering and calibration
    (`.decision.temperature.*`, `.decision.score_bias.*`). The fallback PR #30113 is still a draft.

  Not now: the contract is a month old and still moving, porting it is per-type rendering rather
  than a pass-through, and it serves agent builders, not the first-hour user or the split-speed
  track. A v1 would be one whole holder (never a split: one pass, RTT dominates), the readout types
  only, refused with 501 like llama.cpp for any other type. Cheap part to do with it: keep repos
  tagged `decision-model` / `typed-decisions` / `system-one` out of the chat lists
  (`huggingface::is_embedding_repo`'s rule), and have the header refusal name a GGUF carrying
  `.decision.type`; neither has been seen in the field. Trigger: a second request, or the
  llama.cpp contract stable for a release cycle.

- **#494 — What the same cards do in ONE box: reference ceilings for the models between** (llamaperf.com,
  read 2026-11-22 by a research agent; self-reported results, mostly one report each, extracted by a language model,
  licence unstated — use as references, never bundle the data). Single-box llama.cpp results on our class of card:
  - **Qwen3.8-27B, 2× RTX 3060 in one computer: 56 tok/s** decode, 497 prompt (UD-Q4_K_XL, q4_0 KV, flash attention,
    tensor split, the file's guess head) — https://llamaperf.com/report/82329a50-18b9-4195-a522-9537d43127d5. Our
    27B splits across continents run 3-7 tok/s: the gap to the 20-30 bar is the split, not the cards
    (`docs/plans/small_slices.md`, `recurrent_flow.md`, #428).
  - **Qwen3.6-35B-A3B on ONE RTX 3060 12 GB: 79 tok/s** median over 433 replies (Q4_K_M; experts in system memory,
    `--cpu-moe` with a 7,500 MiB expert cache, mlock, the guess head at ~85% kept). Its own ladder: 50-58 with
    `--n-cpu-moe 25`, 71-73 with `--cpu-moe` + the expert cache, 75-81 with mlock, 77-84 after a llama.cpp update —
    https://llamaperf.com/report/94edf301-6912-4c01-be30-db723571efd2. Bears on #138 / #366 (experts in RAM, the
    expert cache: `memory/moe_expert_cache_survey.md`) and #425 (the guess head).
  - **Guessing ahead**: 35 same-card/model/quant pairs, median 1.62x over plain (0.52-7.44); method and drafter not
    recorded. **Quant**: llama.cpp's quantize README via the site — IQ3_S 69.3 tok/s against Q4_K_S 76.7 on Llama 3.1
    8B (a K-quant reads faster than a smaller IQ quant).
  - Nothing on splits across machines (no RPC/exo results; checked its about page, guides and multi-GPU page).
  Trigger / next: measure Qwen3.6-35B-A3B on THIS card with its experts in system memory and its guess head
  (`SWARMLLM_EXPERTS_IN_RAM`, #138's path) as the one-computer REFERENCE a split of it is judged against — a reference,
  never the design (the user, 11-20: a whole copy is a reference); and compare #425's kept rate with the ~85% above.

## Decided — not doing

Each was researched or measured and decided against, or deliberately left until a trigger
appears. Listed so sweeps and future sessions do not re-file them; the reasoning is in the
archive under the named heading. Reopen one only with the evidence its line names.

**Engine and speed**
- **Graphics cards older than an RTX 30-series** (asked for once, 2027-01-02: a Tesla P100 of 16 GB, Pascal). They run
  models on the processor, and the program says so. Pascal: not. CUDA 13 builds nothing below Turing, the 580 drivers are
  its last, PyTorch stopped shipping it in 2.8; flash attention and the tensor-core products need 8.0, so every card
  lever from here on needs an older twin, nobody here can test one, and a card that computes wrongly spoils OTHER
  people's replies. What speaks for it: 16 GB at ~730 GB/s would be the swarm's largest card. **Reopen for Turing (GTX
  16, RTX 20; 7.5) first**, when several owners ask and one will test: the floor was 75 for two weeks in 2026 (archive
  § "candle side — Phase 1 DONE"). Read on 2027-01-02, not built: one binary can do it, ~20-25 files, Pascal ~5 more.
  Not by lowering the two `80`s, which would switch the fast paths off on newer cards too: candle's kernels in two
  sets, picked by the card (a missing one fails the load), and each gate that reads the BUILD's target (`decode_attn`,
  the row products, MoE, the delta rule) reading the card's, or an older card runs a `__trap()`. Every
  `cfg!(feature = "flash-attn")` becomes a question to the card; without it the cache is f32, so half the context, and
  a prompt reads 2.4-7.8 times slower (RTX 3070). Never a second download: an update that picks the wrong one leaves a
  node that cannot start.
- **#527 — keeping a sampled split's guess that loses a near-tie** (2026-12-01, killed by its own test). At a
  temperature of 0.7 the far end draws each row with the coupled noise, and a guess that loses that draw by a hair
  costs the same round trip as a wild one. Prior art: Medusa-2's typical acceptance, Judge Decoding (ICLR 2025),
  fuzzy speculative decoding (2025) — all lossy; ours would bound each token's distortion at e^δ by keeping a guess
  whose perturbed score (logit/T + Gumbel) is within δ of the draw's, decided at the far end alone. Kill line decided
  before running: corrections down ≥ 4 points per 100 AND ≥ 15% at some δ ≤ 0.5, the target's NLL up < 0.01
  (`~/swarmllm-ref/spec/relaxed_sampled.py`; Qwen2.5-Coder-7B Q4_K_M checking the 0.5B coder Q8_0, top-k 40, top-p
  0.9, γ 12, 6 prompts × 160 tokens). Exact: 37.6 corrections per 100, NLL 0.487. δ 0.25: 36.5 (−3%), δ 0.5: 32.6
  (−5.0 points, −13.3%, NLL +0.002), δ 1.0: 30.4 (−19%, NLL +0.036, past the bound). Fails both ways: under the
  bound it buys 15% more words a round trip, under the line. Logs `relaxed_sampled_c7d05-T07{,b}.{log,json}`.
  Reopen only with a drafter pair whose δ 0.5 clears the line.
- **#496 — a pool for what a captured step allocates, so a capture records no memory nodes** (2026-11-23, built as a
  prototype and measured, not merged). `examples/cuda_graph_cost_probe.cu` put an alloc/free pair beside each of
  1,000 kernels at ~2 µs (3.7-4.0 ms a token against 1.6 without), and a Qwen3.5-0.8B flowing level carries ~900
  pairs. The prototype — PyTorch's private graph pool: a vendored cudarc free hook giving a lent block back to the
  pool, candle's `CudaDevice::alloc` lending while the stream captures, blocks a capture missed made before the next
  — served nearly every captured allocation (2 rows: 26,590 lent, 86 missed over 39 levels) and the level did not
  move: 6.46-6.63 ms against 6.48-6.72 with the pool off (`flowing_levels_pace`, release card build, arms
  interleaved three times; at 8 rows captures stopped after 4-8 levels with it on, 13-15 ms against 9.1-9.4, not
  chased). The probe's rate does not hold in the real step; the cost above the kernels is elsewhere (#228 (1)).
  Prototype and logs: `~/swarmllm-gate/deep/fr/pool_1123/` (`prototype.patch`, `cudarc_free_hook.patch`,
  `pace_pool.sh`). Reopen only with a trace showing the memory nodes on a level's critical path.
- **#486 — several rounds of guesses in flight for a Qwen 3.5-family split** (2026-11-20, killed by its own
  simulator before any build). The file's guess head guesses a chain from its own output, so a round sent from the
  predicted end of the one before is kept only if that whole round AND the head's guess of the check's token were
  right — about 0.65⁵ ≈ one in nine for chains of 4. `examples/head_inflight_sim.py` (calibrated on the 27B
  here → US rig: one round of 4 at 272 ms = 5.7-5.8 tok/s against 5.0-6.2 measured) gives +4-10% at best (60 ms
  ring 11.3 → 12.4, the head on a card 14.4 → 14.8: under the plan's 15 kill line). What DOES reach the bar is the
  forward work a round: slices wholly on good cards (~30 ms a round, against today's ~117) in a 60 ms ring read
  25-28 tok/s with or without rounds in flight → `docs/plans/small_slices.md` step 2b. Prior art: PipeInfer
  (2407.11798), PEARL, SpecPipe (2504.04104). Reopen with a head whose deep guesses are kept far more often.
- **Q4_K block-interleaved repack** — the 1.8× did not survive our own kernel (ceiling
  1.24-1.27×). Archive § "Q4_K block-interleaved repack: the 1.8x does not survive our own kernel".
- **Ragged batching** — measured +25% (processor) / +23% (card) at batch 4; decode batching was
  unblocked differently. Archive § "Ragged batching — spec, and the measurement that says don't
  build it yet".
- **Lookahead decoding (the LMSYS 2-D window)** — its compute win shipped as prompt-lookup n-gram
  speculation; the residual waits for a workload where it matters. Archive § "Tier 2" → E.
- **A true radix tree for prefix sharing** — cross-request sharing shipped (block-hash chain,
  `split/prefix_cache.rs`); copy-on-write radix storage is weeks of paged-KV work for a P2P
  load pattern that does not need it. Archive § "Tier 3" → G.
- **Activation sparsity (PowerInfer / DejaVu)** and **pre-emptive layer dispatch** — research
  projects of months with model-specific tuning, no production precedent for the second.
  Archive § "Tier 3" → I, § "Tier 4" → J.
- **Hedged dispatch of slow hops** (survey Tier 1B, SWARM-SPEC Layer 2) — built and REMOVED
  2026-09-24: a hedge runs on a machine that never saw the conversation (#94).
- **Decode quantized matmuls on the processor, 7-19% behind llama.cpp** — what remained of #119
  after prompt reading reached parity; not pursued while card and split work rank higher.
- **The same model at fewer bits as the drafter** (#144) — 94% agreement, but no design may need a
  user to hold a whole model, not even a low-bit copy (user, 2026-09-28). At most a possible
  opt-in. `docs/plans/split_speculation.md` § "Draft on your own card, check on everyone else's".
- **Disk speed does not bias routing** — verified that nothing the scheduler reads comes from a
  disk benchmark; only the cold first load is unpriced (`COLD_MODEL_LOAD_ALLOWANCE_SECS`
  widens a timeout). Archive § "Not bugs, and deliberately not ranked".

**Network and distribution**
- **Separate LAN and public peer caches** — the read-time `filter_dialable` (R148) fixed the
  report; revisit only if roaming laptops reconnect poorly. Archive § "Separate LAN and public
  peer caches".
- **Pear (Holepunch) over-the-air channel** and **peeroxide / Hyperswarm as a transport** — the
  real friction (old glibc) was fixed by building on ubuntu-22.04; the signed GitHub-Releases
  updater stays the channel, and the relay covers CGNAT. Archive § "Pear (Holepunch)…", §
  "peeroxide / Hyperswarm…".
- **A per-peer backoff for failing request-response sends** — its only reproduction was a
  Windows-firewall inbound block, not an unhealthy peer, and that evidence argued against
  building it as specified. Reopen with a peer that fails independently of a directional
  transport quirk (model it on `shard_download_backoff`, and make the cooldown expire). Archive §
  "A repeatedly-failing peer is retried indefinitely with no backoff".
- **A quorum on the part hashes a coordinator holding none of a model adopts** (#159's residual,
  decided 2026-10-11) — such a node fills its zero hashes from the first canonical-SHAPED
  manifest a peer gossips (`register_manifest` → `merge_known_shard_hashes`). Shape is total
  size, every part's size and each part's first tensor at its ABSOLUTE file offset
  (`tensor_data_offset + offset`, so a header one byte longer fails it; HuggingFace uploads of
  one model differ by hundreds of bytes). A node on v0.3.223 or later never gossips a copy of
  another upload, and a part fetched against a wrong hash fails the byte check at accept. What
  is left needs, at once, a holder on v0.3.222 or older (6/6 peers on v0.3.234 at 12:20 UTC
  2026-10-11; auto-update moves a node in minutes) AND an upload of the same layout to the
  byte with different contents. A quorum would cost a provenance per adopted hash for a case no
  node can now produce. Reopen with a peer on v0.3.222 or older holding a model, or two uploads
  of one model whose shapes `CanonicalBuild::describes` cannot tell apart. Archive row #159.
- **Disk contraction below an operator's `min_replicas`** — idle card unload shipped; shrinking
  below the operator's floor is intentionally not built. Archive § "Demand-driven resource
  management — VRAM done, disk contraction deferred".

**Product scope**
- **GGUF conversion / fine-tuning from PyTorch checkpoints** — out of scope for a Rust daemon;
  users bring a converted GGUF. Archive § "GGUF conversion / fine-tune support".
- **A local model-quality eval harness gossiped into wishlist scoring** — a subsystem with
  governance questions nobody is asking. Archive § "Model quality benchmarking".
- **Generic `SWARMLLM_<SECTION>_<KEY>` environment overrides** — only seven named variables exist
  on purpose (#722); add one when a headless deployment needs it. Archive § "Generic
  `SWARMLLM_<SECTION>_<KEY>` environment overrides".
- **A request's `seed` on local models**, **per-token logprobs from local inference** and the
  other "won't fix unless a caller appears" API items — `docs/ARCHITECTURE.md` § "Deferred
  Items". (A greedy reply that is not reproducible is a defect, #179.)
- **Enforcing the `MCP-Protocol-Version` header** — would 400 newer clients; supported versions
  stop at 2025-11-25. Archive § "MCP reports every tool failure…" (its last subsection).
- **Credits never move between nodes** — by design while credits are dormant;
  `docs/CREDITS_DESIGN.md` carries the finding and the exit criteria. Archive § "Credits never
  move between nodes".
- **An emptied reply as an error** (#186, decided 2026-10-19) — a reply finalisation empties
  stays HTTP 200 with `content: ""`, as OpenAI, vLLM and llama.cpp's server answer an empty
  generation; an error would fail a legitimate reply too (a reasoning model whose answer is all
  scratchpad, #141). The WARN in `finalize_reply_text` and `swarmllm_empty_replies_total` stay the
  diagnosis: 0 on the live node, and no "reply is empty after finalisation" line in its log since
  2026-09-17. Reopen with a field node's counter above 0 and the template it names.

**Code and process**
- **`manifest.json` lost update across read-modify-write sites** (#66) — the corruption half is
  fixed (unique staging name + lock); the lost update is covered by the registry merge at boot.
  Reopen only with evidence.
- **The self-update staging file shared with a manual `swarmllm update`** (#67) — deliberate (the
  apply hand-off); `apply_update` re-hashes before the rename. A cross-process lock is not worth
  it on this evidence.
- **A release CUDA build that runs cold after a new stable rustc** (#154) — was left to a check before tagging,
  because pinning the toolchain would hide new lints until someone remembers to bump it. Decided the other way on
  2026-12-25, after Rust 1.101 arrived inside a release: the compiler is pinned (`rust-toolchain.toml`) and moves right
  after a release, and `next-rust.yml` lints with the newest one every week, so the new lints are seen.
- **Release build time beyond ~16 min** — sccache, larger Windows runners or dropping the
  baseline Windows variant only if it becomes a problem. Archive § "Release build time: what is
  left after the 2026-08-17 fix".
- **`batch_scheduler_loop` and the router's batch tasks keep no JoinHandle / catch_unwind** — a
  panic degrades to direct execution; won't fix until a concrete panic site appears. Archive §
  "Audit deferral — R128 sweep-log triage", § "Batch JoinHandle discard (wontfix)".
- **"Shard file missing on disk — skipping registration" once per boot per missing part** —
  startup cannot tell never-held from vanished; a per-model summary is the optional quieting.
  Archive § "Log noise observed on a live node".
- **`candle-*` held at 0.10** — vendored and patched; bump only when upstream carries something
  we need. Archive § "Major-version dependency migrations Dependabot may not do".

## Closed

Every number that is no longer open, one line each: what closed it and when. Numbers 6-9, 13-16 and 19-28 were
retired before the 2026-09-09 index existed. The whole entry as it was written here, to 2026-12-21, is in the
archive's § "Closed entries to 2026-12-21" (grep `^- #NNN`); older history is in its rows (grep `^| N |`).

**Closed 2026-12-28** (#795, #801)

- A model fetched whole to a computer that cannot run it never reached one that could (field report 2027-01-02) — BUILT 2027-01-02, not yet seen on the real swarm: one computer that runs all of it takes a copy, at most 8 GiB and one a day → `docs/invariants/memory.md` § "A model its holders cannot run is fetched by a machine that can"
- A fine-tune whose name does not say what it was made from was written without a drafter — BUILT 2027-01-02: it takes its base's, by the shape it kept (1.06-1.95 times as fast on two fine-tunes of Qwen3.5 9B, one card) → `docs/invariants/inference.md` § "A fine-tune takes its base's drafter"
- A computer refused a model that fitted the room it had told the swarm of two seconds before, its free memory having moved by 70 MB — FIXED 2027-01-02 (`RamBudget::kept_word_mb`) → `docs/invariants/scheduling.md` § "A peer advertises the memory it will HONOUR"
- #839 — The swarm's largest card was offered as none, NVIDIA's library giving no reading — FIXED in v0.3.374, read 2027-01-02 14:03Z on that computer: `card_unread` 18 (its owner has to restart it; until then no temperature holds work back there), 10,206 MB offered, 16 of its 21 layers of Qwen4 35B-A3B on the card at 0.77 ms each → `docs/invariants/memory.md` "A card that works and that the library does not read"
- #840 — A file opened with `--model` on a graphics card build: a prompt past 2,048 tokens ended the whole node, and every reply waited for a cache as long as the longest conversation — FIXED 2027-01-02 (a one-word reply 2.2 s → 0.2, a 14,400-token question from a crash, then 74 s, to 6.1 s) → `docs/invariants/inference.md` § "The bundled llama.cpp"
- #577 (a part of it) — A node restarted twice within ten minutes forgot what its own user asks for — FIXED 2027-01-02 → `docs/invariants/memory.md`
- #838 — Questions sent back to back never got the card's recorded steps, and a mixture wrote a third slower for it — BUILT 2027-01-02 (the first question after the load's waits for the recording, 0.8 s, then 70-72 tok/s where it was 41-49; a dense model gains too little for the wait) → `docs/invariants/inference.md` "A mixture's shapes are recorded ahead of a question that waits"
- #837 — The most downloaded low-bit models, prism-ml's Ternary Bonsai (2B, 4B, 9B, 27B; 9 million downloads a month), hold their weights in another basis, which only the header says: read as an ordinary file the 2B answered with word salad and no error — BUILT 2027-01-02 (llama.cpp's scores; the 27B whole on an 8 GB card at 31-59 tokens a second). A Mac's graphics chip leaves these products to its processor → `docs/invariants/inference.md` § "Weights stored turned"
- #138 (1k) — A Qwen 3.5 or 3.8 model kept partly on the processor read a long question with its recurrence and norms on the processor, a layer's products crossing to the card one by one — BUILT 2027-01-01 (each such layer is read whole on the card; 1.6x) → `docs/invariants/inference.md` § "A split's processor-held layers read a prompt whole on the card"
- #228 (6) — The delta rule read a prompt a row at a time where the card's tensor cores can take sixteen — BUILT 2027-01-01 (llama.cpp's chunked kernel) → same document § "Qwen 3.5's delta rule is ONE op per layer"
- #507 (whole models) — A model split between the card and the processor kept its token table on the card, room for two or three of its layers — BUILT 2027-01-01 → same document § "A split's first segment keeps its token table"
- The 27B's helper was 2 GB where the same authors' 1.1 GB copy guesses as well — FIXED 2027-01-01 → `docs/invariants/inference.md` § "DFlash 2: four convolutions a layer and a selector"
- A long question to a model whose helper runs on the processor lost 2-5 seconds while the helper read the whole question for a guess nobody needed — FIXED 2027-01-01: it starts from the newest 64 words there, and a helper that did not pay in the last reply is not tried a dozen times in the next → same document § "In system memory beside a card with no room for it"
- A 9B on an 8 GB graphics card wrote alone at 76-79 words a second because its helper lacked 100 MB, beside 500 MB of word table hardly ever read — FIXED 2027-01-01: that table stays in the computer's memory for every model but a small one or a mixture → `docs/invariants/inference.md` § "Every model with an output head of its own, but one small enough to guess"
- #834 — A release waited up to two hours for an Apple Silicon Mac at GitHub, for one file — CLOSED 2026-12-31: the file is built on an Intel Mac (`macos-15-intel`, `cross`) and `mac-start.yml` starts that very file on Apple Silicon, named by its hash, beside the check; v0.3.371 was the first cut that way (built in 24 min, started 6 min after it was up, nothing waited for it). When GitHub drops the Intel image (fall 2027) the cell goes back to `macos-15` without `cross` → `docs/plans/release_pipeline.md`
- #831 — A model kept partly on the graphics card could refuse a long question although it had planned for one that long — FIXED 2026-12-30 (`hybrid::short_of_the_planned_conversation`: what the worker takes once it is placed is left free) → `docs/invariants/memory.md` § "A split's processor share is charged to the machine"
- #826 — A re-plan within one request found a peer's room taken by the part it was first given, and could be refused for room it held itself — FIXED 2026-12-31 (a prompt pass drops what the same request left over other layers it shares, and the peer's own question counts it: `kv_cache::left_by_an_earlier_plan`)
- Asking a second model right after the first one's reply ran it mostly on the processor, 8-10 words a second against 70, until the next question — FIXED 2027-01-01 (`WorkerHandle::used_lately_only_by` answers for the owner too) → `docs/invariants/memory.md` § "`ModelProcessPool::free_vram_for_admission` + `plan_vram_reclaim`"
- #830 — Every turn of a long chat with a 20-30B mixture was read again from its first word on a computer short of memory — FIXED 2026-12-30 (`SnapshotHome::InPlace`: the finished cache is kept as it is where no copy fits) → `docs/invariants/memory.md` § "Under WSL2 a card's saved prompts live in host RAM"; a split's part: #832
- #829 — A model kept partly on the graphics card read a long question 512 tokens at a time, copying its weights to the card for each — FIXED 2026-12-30 (up to 4,096 at a time where the card has the room; what a forward takes is counted exactly) → `docs/invariants/inference.md` § "A mixture-of-experts layer keeps its experts quantized"; the slower first words after it: #832
- #828 — A computer that dropped out while it read a long prompt in pieces ended the request with an error, where a stand-in was ready — FIXED 2026-12-30 (`PiecesFailed::lost`; since #171 for prompts from 1,024 tokens; found by the release check, no release carried it for shorter ones)
- #827 — Switching models within five seconds of a reply could be refused on a computer short of memory, where the same question worked a moment later — FIXED 2026-12-30 (`ModelProcessPool::free_vram_before_refusing`: the owner's question takes the idle model's card before it is refused) → `docs/invariants/memory.md` § "`ModelProcessPool::free_vram_for_admission` + `plan_vram_reclaim`"
- #815 — A computer that restarts over and over says nothing about why — a run's end is told since v0.3.368 (`last_run`), CLOSED on a read 2026-12-30: that rented machine now runs 1.4-2.2 hours at a time and each run was stopped when asked, no `last_run` → `docs/invariants/state-and-config.md` § "A run says how it ended"
- #824, #823 — A mixture model kept beside a graphics card took 19 s to load where most of it was the driver clearing memory and one thread reading — FIXED 2026-12-30: 6.4-9.6 s, its first word after a load 22.6 → 10.5-14.8 s (`moe_bank::PinnedHost::filled`, `shard_reader::Sharing`) → `docs/invariants/inference.md` § "The experts' memory is filled first and handed to the card after"
- #663 — The 30B mixture on card and processor wrote 21-41 words a second from one run to the next, and its first word took 1.6 s or 28 — FIXED 2026-12-30: the kernel stopped the worker to make large memory pages out of a full page cache (`large_pages::before_a_forward`) → `docs/invariants/memory.md` § "Large memory pages are taken while free"
- #822 — One prompt chunk the graphics card had no room for made a model that works partly on the processor read every later question at half speed until it was loaded again — FIXED 2026-12-30 (`layers::prompt_card_hold`: ten minutes, longer each time, never for good) → `docs/invariants/inference.md` § "A split's prompt chunk is as large as the card has room for"
- #821 — A long question to a mixture model beside a graphics card was read by the processor: 52 s for 3,855 tokens that take 5-10 — FIXED 2026-12-30 (since v0.3.353: over 2,048 tokens in one forward at eight picks a token, the first call of the experts' kernel was handed the whole forward's list and refused it) → `docs/invariants/inference.md` § "The first call of a chunk cut in several hands over the whole chunk's picks"
- #820 — A computer that keeps part of its layers beside its card copied them again for every short piece of a prompt — FIXED 2026-12-30: a pass is cut by what its pieces take each computer (`prompt_chunks::cut_by`, `daemon::state::piece_times`) → `docs/invariants/network.md` § "A split reads its prompt in pieces". Read it on the real line after the release (Gemma 4 26B in Australia).
- #819 — A split's prompt waited a whole round trip for its peers' word on their room before its first piece left — FIXED 2026-12-30: the first 256 positions go ahead of it, and three full pieces are out at once → the same section
- #818 — A long question to a split left the far computer idle for half a second: its first piece was answered before the second was sent, and that first piece was a full one — FIXED 2026-12-30: short pieces first, and several at once to a computer that has its layers loaded; 11-24% off a short answer to 500-4,100 tokens over 140 ms → `docs/invariants/network.md` § "A split reads its prompt in pieces". Read it on the real line after the release.
- #817 — A computer whose disk was at its limit fetched a part back two minutes after giving it up, gave it up again within the hour and fetched it again — FIXED 2026-12-30: a part the storage limit took back waits three hours, then longer, also where it is part of the run planned for the card (`gave_back_lately`) → `docs/invariants/memory.md` § "A part given back is not fetched straight back".
- #814 — A split's first word waited for up to 2 MB of numbers whenever the guessers beside its first part had their turn — FIXED 2026-12-29 (`pipeline::rows_behind`: the word goes alone, the rows in a message behind it) → `docs/invariants/inference.md` § "The rows a guesser reads of the prompt go behind the first word"
- #787 — A mixture of experts one computer held whole and wrote at 57-68 tokens a second was broken up, and crossed an ocean at 3-11 — FIXED 2026-12-29 (`card_ranges::takes_a_mixture_whole`, in v0.3.367; read on it the same day: Gemma 4 26B whole in Australia, 56-69 tok/s from here) → `docs/invariants/memory.md` § "A card's run of layers is taken whole or not at all"
- #812 — A shared reply's first word waited for the far computer's word that it has room, also for a short question to a computer that had just run the model — FIXED 2026-12-29 (`PeersRoomAnswer::goes_ahead`)
- #813 — Every plan worked out what each range of a model weighs from the header's whole tensor table, dozens of times, ~30 ms before each shared reply — FIXED 2026-12-29 (`KeptGeometry`: the answer is kept beside the header's parse) → `docs/invariants/inference.md` § "A header read for its geometry is parsed once while its file stands".
- #811 — Every reply of a split parsed the header of its model's word guesser, the model's whole word list with it: 60-80 ms before the first word of each Gemma 4 26B reply — FIXED 2026-12-29 (`block_drafter::plan_of` reads the header this process keeps) → `docs/invariants/inference.md` § the prompt's template.
- #809 — A split's part on this computer that loaded beside another model kept the few layers it had got onto the card for as long as it was loaded, the card long free: the request's own question about room held the worker it would have moved — FIXED 2026-12-29 (`admit_prompt` steps aside for the move; a drafter leaves its room) → `docs/invariants/memory.md` § "The card too: the owner's request…".
- #808 — Every reply of a far split asked for rows only the guessers beside the first segment read, 900 KB with its first word, also where the far end guessed better each time — FIXED 2026-12-29 (`whose_round`: what a reply showed is kept, and those guessers sit out 2, 4, 8, 16 replies) → `docs/invariants/inference.md`.
- #807 — An update that could not start its new version could bring down the node, which is meant to run on: the restart changed the process before it knew whether it would succeed — FIXED 2026-12-29 (`update_restart::become_the`) → `docs/invariants/state-and-config.md` § "A restart that fails leaves the process whole".
- #806 — What computers say of themselves and their models was most of an idle node's traffic, in words that repeat — FIXED 2026-12-29 (`network::protocol::packed`: a tenth to a quarter of the bytes; the owner's HuggingFace fetch is mentioned every 5 %, not 2) → `docs/invariants/network.md` § "What a computer says of itself goes packed".
- #754 — The word that says what a computer can do was full — FIXED 2026-12-29 (`features::More`, sent as `NodeCapability::features_more`) → the same section.
- #805 — Every node was told every internet address a home computer ever had: 73 for one of them, most somebody else's by now, and a node that had lost touch tried them eight at a time — FIXED 2026-12-29: the newest 8 stay, in the stored list and in the one handed to others → `docs/invariants/network.md` § "Peer Cache: storable vs dialable".
- #804 — A computer behind a home router asked others to test its address for ever, 30-100 KB a time, and no answer reached it (11.8 MB an hour received here, most of a node's idle traffic) — FIXED 2026-12-29: the answer comes before the asker stops listening → `docs/invariants/network.md` § "A reachability test is answered before the asker stops listening".
- #800 — On AMD Zen 4 and Zen 5 llama.cpp wrote and read faster than we do — MEASURED WRONG, 2026-12-29: the bench was built without the release's optimisation. As released, v0.3.366 read a prompt at 57 tokens a second on Zen 4 (llama.cpp 48) and 108 on Zen 5 (84); with what the entry led to (products by lanes, a head read in two goes, the fetch measured) 70 and 127 → `docs/invariants/inference.md` § "The output head on the processor is read in two goes", "BY LANES".
- #801 — A settings file everybody can read stayed so until the next save — FIXED 2026-12-28: at the start, `config.toml` and `.env` in the data folder become their owner's only where every user could read them (`daemon::helpers::keep_key_files_from_other_users`); a file shared with a group, or another user's, keeps its rights. The rule for "everybody" is `open_to_everybody`, which a save asks too.
- #795 — A long prompt on a processor read about 6% slower in the README's bench than on 2026-12-24 — NOT IN THE PRODUCT 2026-12-28: through a node, no card, Llama 3.2 3B, the published builds read level: 0.3.359 (12-24, the older compiler) 141.5 tokens a second and 0.3.364 143.5-144.1 on 2,545 tokens; 0.3.360 97.7 (first run of the sitting) and 111.0, 0.3.364 107.7-111.6 on 6,645. The bench's own two sittings differ, and that stays unexplained; compare builds inside one sitting.

**Closed 2026-12-27** (#786, #780, #782)

- #782 — A computer that ran a model's first layers for somebody else read a guesser it never used (1,155 MB and 1.3 of 3.6 s on the home server) — FIXED 2026-12-27: it stays on the disk until a reply is led from there. → `docs/invariants/inference.md` § "A first segment read for another computer's reply"
- #780 — Behind a program that rewrites the sender (Docker Desktop, a Windows `portproxy`, a tunnel) every computer that connected looked like one at home, and private mode admits those by default — FIXED 2026-12-27: an address counts by who opened the connection, one dialled over UDP as one that came in; Linux reads its gateways, natively on Windows and macOS a router that rewrites the sender still passes. → `docs/invariants/network.md` § "LAN membership is decided only from what we observed"
- #786 — A split's guesser on the asking computer sat idle where the far end guesses too (v0.3.360 to .362) — FIXED 2026-12-27: each round goes to the end whose rounds write faster; Qwen 3.5 4B over two computers 140 ms apart, 80 words in 5.0 / 3.5 s, 7.0 / 6.4 before. → `docs/invariants/inference.md` § "Where both ends of a split guess"

**Closed 2026-12-26** (#761, #763, #765, #784, #785, #766, #767, #768, #769, #770, #771, #773, #774, #775, #776, #777, #778, #781, #783)
- #783 — The computer that ends a split held every answer 13-14 ms to make guesses the reply seldom kept — FIXED 2026-12-26: while they cost more than they save it is asked for one; 6% faster over
  140 ms, level at home. Evidence: `docs/invariants/inference.md` § "A split's next guesses are made where it ends" (**What they cost**).
- #785 — A computer asked to lead a split said no only after loading its first layers (109 s, a 35B) — FIXED 2026-12-26: with no copy of the model running, the layers a plan gives a computer are weighed together before any is loaded,
  by the computer that leads and by one that is asked. On a computer whose card takes part the later layers are still weighed when they load. Evidence: `docs/invariants/memory.md` § "A split's local segments are admitted together".
- #784 — A question failed on a part its computer had given back: a split was driven though one of its computers had withdrawn a part while the head was asked, and that computer then failed every later
  run of the model, whose own parts it had, on the missing layer (a 35B: no word in 240 s) — FIXED 2026-12-26: the plan is checked after the wait, a range that could not be read serves nothing.
  Evidence: `docs/invariants/scheduling.md` § "A plan is checked again after a wait", `memory.md` § "A worker serves any run inside a range it loaded".
- #765 — A published release's archives could be replaced — CLOSED 2026-12-26: GitHub locks every release from v0.3.362 on, and `gh release verify` and `verify-asset` pass on it (a file with one byte added is refused); both commands are on the installation page.
- #778 — On a processor Gemma's helper drew a dozen guesses a round, the last ones hardly ever kept — FIXED 2026-12-26: it stops where the next guess is under 37% likely to be reached; a tenth less time a reply, 15% on a story.
- #781 — One slow question sent the next ones to another continent: a prompt that waited while other layers loaded priced a home computer six times too slow, and nothing corrected
  it (Gemma 4 12B after a restart: 583-740 ms a round for ~300) — FIXED 2026-12-26: such a prompt is not timed, and the checks a computer answers bound what a prompt said of it.
  Evidence: `docs/invariants/scheduling.md` § "**One such prompt still sent every reply to another continent**".
- #777 — A computer without a graphics card at the END of a split was priced a ninth of what it takes, so a slower route through the home was chosen (Gemma 4 12B: 385-459 ms a round for 299-310) — FIXED 2026-12-26: the end costs what a round took there.
  Evidence: `docs/invariants/scheduling.md` § "The end of a split is priced at what a round took there…". Left: placement still judges a home chain by layers (#560).
- #776 — One computer on the local network was announced as "12 computers": every reconnect counted — FIXED 2026-12-26: its owner is told once a computer, with how
  many are there now (`SharedState::note_lan_peer_found`).
- #775 — A second computer in the same home was sent model parts at the limit meant for the internet connection — FIXED 2026-12-26: between two computers of one home
  there is none. Evidence: `docs/invariants/network.md` § "The limit is for the owner's internet connection…".
- #774 — A part being fetched stayed with a slow computer for as long as it took, though another could send it several times as fast — FIXED 2026-12-26: a slow
  computer's small answers are summed into a reading of its speed; since v0.3.357 only a fast one was ever measured. Evidence: `docs/invariants/network.md` § "A part is
  asked of the holder with the most upload to spare for it".
- #773 — A computer that once had little room for a model kept the few layers it was given, however much room it got later — FIXED 2026-12-26: a run grows and
  shrinks around what the computer holds of it, and never moves off that. Evidence: `docs/invariants/memory.md` § "A run grows and shrinks with the room…".
- #771 — A check of nine or more guesses took a mixture-of-experts split six times as long as one of eight, on both computers — FIXED 2026-12-26: a card reads
  9-31 rows of experts with the kernel it reads prompts with. Evidence: `docs/invariants/inference.md` § "A check of 9 rows or more reads its experts with MMQ…".
- #770 — Fewer layers on a far computer were priced as a shorter way there, so a reply over two cards was sent round by a processor and back — FIXED 2026-12-26:
  the round trip is charged once a visit. Evidence: `docs/invariants/scheduling.md` § "What a peer costs per VISIT is not what it costs per layer".
- #769 — A computer sent more layers than it had room for was left out of the next plan altogether, and a 35B's reply was lost with room for ten layers unused — FIXED
  2026-12-26: it is held to what its refusal says would fit. Evidence: `docs/invariants/scheduling.md` § "A re-plan is warranted by a changed fact, never…".
- #768 — A request ended on "10 of the 11 layers fit" with four plans left, because the attempt around that answer had taken a minute (a 35B's reply lost) — FIXED
  2026-12-26: a new answer to how much fits earns the next plan. Evidence: `docs/invariants/scheduling.md` § "A re-plan is warranted by a changed fact, never…".
- #767 — The third question to a model could go to computers with minutes of loading to do, past a chain already loaded (first word in 71.5 s for 2.4; a 35B's
  reply lost) — FIXED 2026-12-26: a trial waives 10 s of a computer's load, no more. Evidence: `docs/invariants/scheduling.md` § "A candidate that must first load…".
- #766 — Every split reply asked the whole swarm about every part of its model as it began: 2 MB in three seconds, used by nothing — FIXED 2026-12-26: only a part
  no connected computer holds is looked up. Evidence: `docs/invariants/network.md` § "A split looks up only the parts no connected computer holds".
- #763 — A computer that finishes a reply on its PROCESSOR sent no guesses with its answers — FIXED 2026-12-26: a table of the reply's own words guesses at a
  lookup a word (`word_followers.rs`), and the asker prices each row by what it costs there. Code 10-15% sooner, no reply slower at 1 and 130 ms.
  Evidence: `docs/invariants/inference.md` § "A reply that ends on a processor is guessed from a table of its own words".
- #761 — A check lost on the way into a chain of far computers, between two, or to a relay held the reply 30 s — FIXED 2026-12-26: whoever sees the loss sends
  it again, once (`ResendOnRefusal::OnlyIfLost`, `hop_forwards.rs`). Evidence: `docs/invariants/scheduling.md` § "A forward the peer could not open…".

**Closed 2026-12-25** (#750, #760, #764)
- #750 — Our checks asked for three Macs per push, and a Mac GitHub could not find turned the whole run red (108 of 395 pushes in a month) — FIXED
  2026-12-25: one macOS job on `main`, in a workflow of its own, and a job that never started is asked for again by itself. A pull request keeps all 14
  checks. Evidence: `docs/plans/release_pipeline.md`.
- #764 — A helper read a long prompt just before the reply reached its limit and never paid it back (13.2 tok/s where the same question wrote 18.2, Llama 3.2 3B
  on the processor, 128 tokens) — FIXED 2026-12-25: bought only where the tokens still allowed can repay it. Evidence: `docs/invariants/inference.md` § "The
  sibling's first read…".
- #760 — One check lost on the way to a far computer froze the reply for 30 s: the checks numbered after it waited there for it — FIXED 2026-12-25: it is
  sent again under its own number, at once and once, and every lost check of a flow is reported, not only the newest. Prior art: gRPC transparent retries
  (gRFC A6), QUIC RFC 9000 § 13.3. Evidence: `docs/invariants/scheduling.md` § "A forward the peer could not open…". A chain of several: #761, closed 12-26.

**Closed 2026-12-24** (#746, #747, #748, #749)
- #749 — A guesser trained for the model (DFlash, a guess head, Gemma 4's helper) sat loaded and unasked where a model is split between the card and the
  processor, up to 1 GB of the card, since `0000dcb36` (2026-11-07) — FIXED 2026-12-24: `SplitModel::has_a_trained_guesser` turns the card's own layer-skip
  guesses off (`card_guess_skips`). Prior art: llama.cpp `common/speculative.cpp` gives a round to a trained drafter first. Speeds: #745.
- #748 — An owner saw memory in use and a counter rising, never what their computer was doing for others (field report 2026-12-23) — FIXED
  2026-12-24: `state/work_for_others.rs`, `GET /api/admin/serving`, "Working for others" on the Dashboard and the last 50 jobs in Performance.
- #746 — A picture taken out of a message was read on (up to 15 s on a processor) and the right one waited behind it — FIXED 2026-12-24: its read
  ends at the reader's next layer unless a question joined it (`Pictures::not_wanted_any_more`; `expect-picture` with `removed`). First word of the right
  picture, Gemma 3 4B on a processor: 27.8 / 28.2 s with the wrong one read to its end, 15.6 / 15.4 s taken out.
- #747 — The first follow-up about a picture read its whole prompt again — FIXED 2026-12-24: a kept prompt's block size follows from where the last
  picture ends (32-96 positions), and the reply after a picture is kept too (`split_prompt_cache`). First word of questions
  2, 3, 4 (Gemma 3 4B on a processor): 0.3 / 0.7 / 0.4 s, was 3.2 / 3.8 / 4.1.

**Closed 2026-12-23** (#701, #702, #696, #699, #704, #705, #706, #707, #708, #709, #710, #712, #713, #714, #715, #716, #717, #718, #719, #720, #721, #722, #723, #724, #725, #726, #727, #728, #729, #730, #731, #732, #733, #734, #735, #736, #738, #739, #740, #741, #742, #743, #744)
- #718 — A small model called a tool for "Hi!" (Llama 3.2 3B: 0 of 8 plain messages answered) and its calls came back as text or with
  arguments the tool refuses — FIXED 2026-12-23: told when not to call (`llama_tools_in_the_system_turn`, `format_tool_prompt`),
  calls read as the model writes them and typed by the schema (`tool_parse::typed_by`).
- #719 — An agent on this computer was held to 60 requests a minute and told to wait a whole one: FIXED 2026-12-24, no limit
  for this computer unless its owner sets `rate_limit_rpm`, 600 for others, and `retry-after` is the real wait.
- #720 — A reply never said how much of its prompt was already in memory, so an agent showed a cache that never worked —
  FIXED 2026-12-24: `router::PromptCounts` from the worker, a peer's last frame or a split's resumed pass, to all three APIs.
- #115 (4) — Gemma 4 models read pictures: `gemma4v` (E2B, E4B, 26B, 31B) and `gemma4uv` (the 12B), each picture at its own number of
  rows — BUILT 2026-12-24 (`inference::vision_gemma4`, `vision::RowsOfEach`).
- #744 — Every Gemma 4 was offered as reading pictures, and its reader (~1 GB) fetched for nothing: its file names the reader's kind under
  `clip.vision.projector_type`, we read only `clip.projector_type` and took it for LLaVA's — FIXED 2026-12-24 (`projector_type_named`,
  `a_pin_counts` for pins older releases made). Reading them is #115 (4); files already fetched stay on their disks for it.
- #743 — A question waited for its picture to be read from the start (15 s on a processor) — FIXED 2026-12-24: read when it is attached
  (`read_a_picture_ahead`, `POST …/expect-picture`), on this computer only; the question joins a read under way.
- #742 — A picture was read on the processor whatever card the computer had (15 s for Gemma 3's reader) — FIXED 2026-12-24: read on the
  card by a program that ends with it (`inference::vision_card`), on the processor where the card has no room.
- #741 — A reply about a picture came one word a round trip where the model is wholly on other computers (≤ 7.7 tok/s to Australia) —
  FIXED 2026-12-24: the computer that starts the model writes it, given the pictures' rows with the conversation (`DelegatedSplit::pictures`).
- #740 — A model whose first part another computer holds was asked about a picture it was never shown: neither wire encoder wrote the
  rows its forward carries — FIXED 2026-12-24: they travel in front of the prompt, sealed with it (`protocol::prompt_with_its_rows`).
- #736 — A conversation with a picture read its whole prompt again on every turn — FIXED 2026-12-24: it resumes past the last picture, on
  one computer or several (`split_prompt_cache::ids_naming_the_pictures`), once a kept block ends past the picture: the first follow-ups are #747.
- #739 — A computer that once lost standing never got a whole request again: its trust came ever nearer the bar (0.5) by 1% of what was
  left, and never reached it — FIXED 2026-12-24: `credit::trust::TRUST_BACK_AT_DEFAULT`, back in 2.5-4 h. Found on the Australian card,
  docked twice by a pressed Stop (#724).
- #738 — A picture read by another computer never came back: its rows went as JSON, 4.3 MB (Gemma 3 4B) to 16 MB (LLaVA) against a
  limit of 4, and a photo over 1 MB never got there — FIXED 2026-12-24: `protocol::picture_rows`, asked for by the asker's own request
  (`takes_binary_rows`), and `vision::jpeg_for_the_wire`. Both computers need v0.3.359.
- #735 — A streamed reply whose worker failed part-way ended as if the model had finished (`stop`), and a tool call it had half
  written was closed and handed to the client to run — FIXED 2026-12-24: `streaming::what_broke_it_off`, on both streamed surfaces.
- #734 — The chat refused a phone's 50-megapixel photo, WebP and GIF; Regenerate after a reload asked about a picture it no longer
  sent; the model picker lost its search on every refresh — FIXED 2026-12-24 (`pictureToSend`, `saveSessions`, `filterDropdown`).
- #733 — A picture handed to another computer was decoded before its size, the reader or the trust between the two was looked at —
  FIXED 2026-12-24 before any release carried it: `vision::decode_picture`, `may_be_sent_a_picture`, one stranger's at a time.
- #732 — Every "I want to…" tile of the model search answered "No results", and the strip above it opened with five models nobody
  here can run — FIXED 2026-12-24: `huggingface::purpose`, `PopularSnapshot::as_trending`.
- #731 — On a phone the Models, Dashboard, Network and My Devices pages ran off the side: half of the Models tabs, the Private Mode
  switch and a panel's fold arrow were out of reach, and the computers' list was three screens wide — FIXED 2026-12-24: a panel's
  header takes the lines it needs, and a computer's figures stand under its name, each with its column's name.
- #730 — Every follow-up question read the conversation's pictures again from the start, several pictures could not be read by
  another computer at all, and a reader once loaded kept its 1.7 GB until the program ended — FIXED 2026-12-24: rows are kept by
  a hash of the picture (`SharedState::pictures`), pictures are read one at a time, and an idle reader is let go.
- #729 — More than half of a picture's read ran on ONE processor core (candle's GELU, biases and head split) — FIXED 2026-12-24:
  `inference::vision_rows`, on every core. On a card a read would take ~1 s: noted under #422.
- #728 — The first-run setup: "Continue in English" lay over the title, the steps still to come stood out more than the current one,
  a new language left lines in the old, and after a skip "Finish setup" had no cloud services to choose — FIXED 2026-12-24.
- #727 — Compare kept asking models whose ticks it had cleared, listed 193 models in no order, and could not be stopped — FIXED
  2026-12-24: the list is drawn from the choice, in the picker's order; Stop keeps what was written.
- #726 — Changing the language in Settings left the dashboard, the chat header and every count in the old one, and a reply in a
  language that reads the other way than the page had its full stops at the wrong end — FIXED 2026-12-24: the page loads again
  where that loses nothing, and written text takes its direction from its own words (`dir="auto"`, `unicode-bidi: plaintext`).
- #725 — A picture read by another computer's processor failed after two minutes however far it had got — FIXED 2026-12-24: it is
  waited for while its reader reports its layers, the chat says how far it is, and with no reader left this computer fetches one.
- #724 — Pressing Stop cost the volunteer who was writing the reply trust ("malformed": text beside a count of zero), recorded the
  half as a finished one (its length priced the model's next split) and, before the first word, showed "Inference failed" —
  FIXED 2026-12-24 (`cancel::reader_left`, `ResultCheck::StoppedByItsReader`); the router's requests were also counted twice.
- #723 — A tool call cut off by `max_tokens`, or by a computer that went away, came back completed: a runnable call with
  arguments missing — FIXED 2026-12-24: a cut reply makes only the calls it finished (`tool_parse::CutShort`).
- #722 — One person closing a chat could end the replies of others served by the same computer (500 "cancelled by the client") —
  FIXED 2026-12-24: a shared step that fails ends only its own request (`model_worker::step_each`); a whole reply a peer left
  half-written is handed back, and its reader is told the peer went silent, not that it "has gone".
- #721 — A computer whose storage was full threw away the header of every model it holds no part of, so the next question to
  one waited 2.8 s (median; worst 8.5) to fetch it again — FIXED 2026-12-24: the ones used last stay (256 MB in all,
  `prune::headers_kept_when_full`), and typing fetches a missing one (`warm_the_route_ahead`).
- #717 — A split's helper model was used only if it had been registered as it landed, which a full graphics card prevents,
  and an unload undid: replies went on unguessed with the helper on the disk — FIXED 2026-12-23: chosen from what is on the
  disk (`models_held_whole_by`, `holds_whole_here`).
- #716 — The far end of a flowing tree padded its few live rows to eight even where its layers run partly on the processor,
  where a row costs a row — FIXED 2026-12-23: padded only where steps are recorded (`draft_tree::live_rows_width`). Not yet
  measured on a real link: the far half needs the release.
- #715 — After a model was unloaded for being idle, this computer still believed it held the conversation's saved prompt, so
  the next turn was priced warm and read twice — FIXED 2026-12-23 (`forget_what_a_node_held`).
- #714 — A card's run was not fetched at all where the layers planned past it for the processor had no room — FIXED
  2026-12-23: the card's own run is taken without them (`give_up_a_tail_without_room`).
- #713 — The small model that guesses for a split stayed on the processor for as long as it was loaded, even with the card
  free — FIXED 2026-12-23: it moves into free card memory between two replies (`guest_moves_to_the_card`), and a plan
  leaves it that room.
- #712 — JSON asked of a model whose prompt opens its thinking (Qwen3.5-4B) was written into the thinking — FIXED
  2026-12-23: held to its format after the thinking closes, which may use half of the reply (`after_its_scratchpad`).
- #710 — A tool the request requires was only asked for in the prompt: a Mistral 7B called an invented one five times of
  five, answered 500 with advice to retry — FIXED 2026-12-23: held to the tool and its arguments wherever one computer
  runs the model whole (`reply_grammar::settle_forced_call`); on a split a wrong call is a 422 of its own. Left: #336.
- #709 — Nothing said which models read pictures until a picture had failed, and a picture read on ANOTHER computer always
  failed (its rows came back without their header) — FIXED 2026-12-23: one answer (`SharedState::picture_support`) for the
  model lists, the attach button and the refusal; a missing reader is fetched for the first picture. Left: #422 step 5.
- #708 — Computers passed on how fast they found each other, and the reports overwrote what a node had measured itself: a
  card timed at ~10 ms a layer was priced at 289, and the figure never expired — FIXED 2026-12-23: only a node's own
  timing, or a computer's word about itself, prices it.
- #707 — A long prompt was priced 5-30 times too high on a computer whose card holds part of the model, and on any split
  far away — FIXED 2026-12-23: priced as the card reads it, the round trip taken out. 14B over TH-AU right after a start:
  priced 2.1 s, first word 3.0 (was 90 for 4.0). Left: mixture-of-experts layers, #3 (g).
- #706 — While its guessing model still read a long prompt, a split's reply was written a word a round trip — FIXED
  2026-12-23: it copies what the prompt itself suggests. 14B over TH-AU, a 1,900-token file to give back, 200 tokens: 5.4 and
  5.6 s, was 19.2 and 19.4 (`n1223eve/copy706.py`). Nothing for a reply that repeats nothing, or a recurrent model.
- #705 — A split's guessing model read the whole conversation again at every turn — FIXED 2026-12-23: on the processor it
  keeps its prompt between turns. 14B over TH-AU, turns 2 and 3 of a 2,000-token conversation: 1.3 and 0.9 s written without
  guesses, was 14.1 and 15.8 (`n1223eve/turn705.out`). On a card it keeps nothing and was ready in time.
- #704 — A split's first word waited until the model that guesses for it had read the whole prompt — FIXED 2026-12-23: it
  goes out at once and the reply writes on meanwhile. 14B over TH-AU, ~2,000-token prompts, guesser on the processor:
  2.8-3.0 s to the first word, was 13.8-16.4; on the card unchanged, 3.2-3.5 (`n1223eve/late704.out`).
- #699 — An idle card's wake-up was charged again for every token of a long prompt, and paid at every question after a
  pause — FIXED 2026-12-23, confirmed live: the price of 1,950 tokens after short ones 1.9-2.3 s (was 7.5-10.0; it took
  2.6-2.9), and the first word 12 s after the last question 215 → 27 ms once its owner typed (`n1223eve/`).
- #702 — Two shapes of a split the planner picked wrote slower than not splitting, and one easy reply was enough to pick
  them — FIXED 2026-12-23: each untried shape is priced at its own best, one reply counts as one. Free on the real link, no
  reply went to them and 18 of 18 beat this laptop alone (`docs/plans/faster_than_local.md`, `n1223p1fix`, `n1223c1fix`).
- #696 — After one prose reply a code question's split was priced at the prose yield, and the trial that would correct it
  could not win — FIXED 2026-12-23: each kind of reply is explored by itself, at its shape's best (same runs).
- #701 — A request for a longer reply waited 8-13 ms for a credit record to reach the disk before it was planned — FIXED
  2026-12-23: the record is written beside the request (`credit::escrow::EscrowHold`).

**Closed 2026-12-22** (#618, #657, #664, #665, #666, #667, #668, #670, #671, #672, #673, #674, #675, #676, #677, #678,
#679, #680, #684, #685, #686, #687, #688, #689, #690, #691, #692, #693, #694, #695, #697, #698, #700)
- #700 — Every request read the model's whole header file again for its chat template, 36-60 ms before a 14B's first word —
  FIXED 2026-12-22: kept with the header already cached (`template_from_header`; `docs/invariants/inference.md`, header parse).
- #698 — Loading a new part of a model was timed as prompt reading, so a computer's own card looked ~20 times too slow for the
  rest of a session and splits were planned around it — FIXED 2026-12-22: a pass that loaded its layers is no sample
  (`SharedState::layers_were_loaded`; `docs/invariants/scheduling.md`, warm work only).
- #697 — After a large file had come and gone on the disk, making room for one model part could cost a computer every spare
  copy it held — FIXED 2026-12-22: a part asks for no room that would go first, and for more than its own size, to a
  shortage that has passed (`StorageReading::owed_to_the_room_lost`; `docs/invariants/memory.md`, room the disk lost).
- #695 — For up to 30 s after a computer ran part of a model, every other part of it was priced as loaded there too, so a
  whole hand-off looked free right after a split — FIXED 2026-12-22: priced by the layers this node ran there, until the
  computer says what it holds (`SharedState::ranges_peer_ran`; `docs/invariants/scheduling.md`, cold loads).
- #694 — A far computer that had just served a fast split could count as busy until the asker disconnected: the next split
  refused, a whole model placed at 15-20 of 48 card layers — FIXED 2026-12-22: a step arriving after its request ended is
  answered, not waited on (`process_pool::EndedHow`; `docs/invariants/memory.md`, "A late step of a request").
- #693 — A computer holding part of a model for a split was priced to load only the layers it lacked when offered the
  whole model, though it reads all of them again: a 14B split was left at the eighth question, 20-42 → 9-15 tok/s — FIXED
  2026-12-22: charged by the layers read (`process_pool::layers_read_by`; `docs/invariants/scheduling.md`, cold loads).
- #692 — A request trying a split at its best also waived the loading of a whole hand-off, so it could go whole to a far
  computer that then kept most of the model on its processor: 14B 18-35 → 10-15 tok/s for the rest of the session — FIXED
  2026-12-22: planned again as an ordinary one (`scheduler::runs_whole_on_one`; `docs/invariants/scheduling.md`, cold loads).
- #691 — In private mode a part held only by computers outside the pool was asked of nobody, HuggingFace neither — FIXED
  2026-12-22: it is its origin's (`SharedState::a_holder_may_be_asked_for`; same section as #687).
- #690 — A sampled reply's guess head always guessed by the check's noise, though where it predicts poorly (prose) its
  likeliest word may be right as often or more — FIXED 2026-12-22: each check judges both, the reply sends the better
  (`model_worker::GuessPicks`; `docs/invariants/inference.md`, "Which of the two picks").
- #689 — A split's guesses went over to the whole vocabulary, read from system memory at 16 times the cost, once one new
  word in six was a rare one: seven of twelve prose replies at temperature 0.7 — FIXED 2026-12-22: one in three where the
  common words are on the card (`DraftWords::one_in`; `docs/invariants/inference.md`, FR-Spec section).
- #687 — A part whose peers failed once and whose HuggingFace file was then replaced was asked of that file on every pass
  and of the computers holding it never again before a restart — FIXED 2026-12-22: another turn an hour into the
  failures (`manager::pending_turn`; `docs/invariants/state-and-config.md` § `shards_needing_repair`).
- #688 — A model's plan could change on one pass's reading after half an hour of mixed ones, and fetch its parts — FIXED
  2026-12-22: two passes in a row must read the same (`NearVerdict::other_last`; `docs/plans/lan_by_speed.md` § 3.6).
- #686 — On a split, a reply with any temperature had its guess head guess the likeliest word while each check drew on
  its own noise, so guesses were kept less often than on one computer — FIXED 2026-12-22: both draw on one noise
  (`sampling::noise_shared_with_the_guessers`; `docs/invariants/inference.md`, "A split's head draws").
- #685 — After a check that kept every guess, a split answered from guesses made on top of guesses, which are kept half
  as often as fresh ones — FIXED 2026-12-22: whichever writes faster answers (`block_draft::KeptChain`); code +11%, a
  copied passage +13% on the live 27B split (`docs/invariants/inference.md`, "A chain kept past a check").
- #684 — A split copied at most four words a round trip from the conversation, whatever they cost — FIXED 2026-12-22, up
  to 15 where the price says so (`block_draft::most_copies`; `docs/invariants/scheduling.md`, "A copied run is as long").
- #679 — A backup copy of a model in the models folder (`<model>.FULLBACKUP`) counted as shared here and nowhere else, so
  its owner was not told that their computer shares too little — FIXED 2026-12-22, field read owed on the one computer
  seen (`ModelRegistry::record_holder`; `docs/invariants/network.md` § `model::manifest::is_backup_artifact_id`).
- #680 — A part repaired from HuggingFace first (#670) was asked of a file since replaced there on every pass, never of
  the computers holding it — FIXED 2026-12-22, found by review before any release carried it (`auto_manage/download.rs`).
- #675 — With a cloud provider's key saved, a question for a model of the swarm could go to that provider because their
  names look alike: always on `/v1/responses`, elsewhere while a part was out of reach — FIXED 2026-12-22, the day it was
  found (`providers::cloud_route`; `docs/invariants/api-surfaces.md` § "A provider is sent what the caller sent").
- #676 — Codex-style requests to a provider without `/responses` (NVIDIA, Cerebras) failed as "not found" — FIXED
  2026-12-22 (`providers::has_no_responses_api`; same section).
- #677 — A model nobody runs could lose its first part before its last, which was then kept without the output head it
  reads from it — FIXED 2026-12-22, found by review, not seen on a computer (`prune::room_order`;
  `docs/invariants/inference.md` § "A side file is kept only for the parts read with it").
- #678 — A computer whose card had stopped working never let go of the runs it took for people outside the swarm — FIXED
  2026-12-22, found by review before any release carried it (`outside_runs::choose_an_outside_run`).
- #665 — OpenAI's reasoning models were sent a reply budget under a name they refuse and a temperature nobody chose, and
  Compare could not reach a model known only from its provider's list — FIXED 2026-12-22, not tried against a live key
  (`providers::cloud_route`; `docs/invariants/api-surfaces.md` § "A provider is sent what the caller sent").
- #673 — A last part from another computer had no output head and could not load, and every other part brought one: 826 MB,
  twice at once, in a new computer's first minute — FIXED 2026-12-22 (`GgufTensorMeta::side_files_for`;
  `docs/invariants/inference.md` § "A side file is kept only for the parts read with it").
- #674 — Owners of computers with a correct clock were told it ran up to 176 seconds fast: read off a release list GitHub
  had kept for minutes under its old date — CLOSED 2026-12-22, the day it was found (`update::CLOCK_PATH`;
  `docs/invariants/network.md` § "A peer's clock may run minutes fast").
- #672 — Every reply of a Gemma 4 split between computers was garbage on v0.3.356 and .357: 5-bit rotated rows and plain
  RoPE — FIXED 2026-12-22 (`quant::rotated::MEASURED_ON`, `rope::rope_freqs_here`; `docs/invariants/network.md` §
  "Rows cross rotated only of a family it was measured on").
- #671 — A split's far computers dropped their layers two minutes after a reply and read them back while the next one
  waited (the 70B: first tokens 165 / 19 / 65 s on one route) — FIXED 2026-12-22, field read owed
  (`near_chain::loaded_outside_near_segment`; `docs/invariants/memory.md` § Nearby machines).
- #670 — A model somebody was refused was repaired at 13-17 minutes a part, from home uplinks stepping aside for replies,
  where HuggingFace sent one in 7 s (Gemma 4 26B-A4B) — FIXED 2026-12-22, field read owed (`download::a_reply_waits_for`;
  `docs/invariants/network.md` § "A part is asked of the holder with the most upload to spare for it").
- #618 — A large holder listed only ~10 parts of each model for 1.5-2 hours after every restart: a `--shards` range set
  with no model run by hand — CLOSED 2026-12-22 by its field check: the Mac's first list after restarting into v0.3.357
  named all 878 of its parts within 10 s (`a_range_with_no_model_run_by_hand_binds_nothing`).
- #657 — A split's near card held the model's head beside its run, so a third of the run read on the processor —
  CONFIRMED in the field 2026-12-22 (v0.3.357): the 27B's code rounds, here `[0,21)` → Australia, fell from 464 ms to a
  median of 278-373 (11.7-14.1 tok/s). What is left here a round is the guess head on the processor (#481 (3c)).
- #668 — A computer holding layers that others ran was counted as having no memory for the ones nobody could run (Gemma
  4 26B-A4B, refused 2026-12-22 with 34 GB free here) — FIXED 2026-12-22, field read owed (`coverage::parts_to_carry`;
  `docs/invariants/memory.md` § #231). Repairing a popular model BEFORE somebody is refused it is #669's.
- #667 — Placement planned a 27B onto two nearby computers' processors (392 ms a token) over the split it was answering
  on, two cards at 214 ms: every far alternative had to cost under half — CLOSED 2026-12-22, the day it was found
  (`near_chain::far_wins`; `docs/invariants/memory.md` § Nearby machines).
- #666 — A computer with a nearly full disk gave parts back when other programs took space and fetched the same ones
  again minutes later (30 fetched, 20 given back in 25 h) — CLOSED 2026-12-22, the day it was found
  (`auto_manage::room_lost`; `docs/invariants/memory.md`).
- #664 — Requests to current Claude models with an API key were rebuilt and given defaults they refuse (temperature,
  thinking budget, lost thinking signatures, a 32,768 reply cap) — CLOSED 2026-12-22 (`anthropic::proxy::AsSent`).

**Closed 2026-12-21** (#661, #662)
- #662 — A model asked in a restart's first seconds was answered 404 "not found" before the peers' lists naming it had
  landed; OpenAI-style clients do not retry a 404 — CLOSED 2026-12-21, the day it was found
  (`SharedState::just_joined_at`).
- #661 — Asked in a restart's first seconds, a model was refused "Not enough memory in the swarm" while the holder with
  room had not yet listed its copy (#575's window waited only for a plan with no holder) — CLOSED 2026-12-21, the day
  it was found (`router::distributed_exec::wait_for_holders`).

**Closed 2026-12-20/21** (#659, #660, #572, #616, #658, #641, #643, #644, #645, #646, #647, #648, #649, #650, #651, #652, #653, #654, #655)
- #659 — The first ask of a model after a restart waited 1-3 s to fetch a header the node deleted an hour after use —
  CLOSED 2026-12-21, the day it was found.
- #660 — A copy made while a holder was away went straight back when it returned, and was fetched again at its next
  absence — CLOSED 2026-12-21, the day it was found.
- #658 — The first plan after a model's header was fetched spent up to 2 s re-reading it — CLOSED 2026-12-21, the day
  it was found.
- #572 — A part held only by a computer without room to run it counted as covered — CONFIRMED in the field 2026-12-21
  (v0.3.356): carriers fetched the 35B's parts (12-17 here, 12-20 on another node) and the 35B now answers.
- #616 — The first plans after a restart priced a peer by one raw ping — CONFIRMED in the field 2026-12-21 (v0.3.356):
  from 5 s after a restart every peer was priced at its measured least round trip (within 1.36x for 180 s) while
  raw samples read up to 2.6x it.
- #655 — A peer's room refusal that arrived after its request ended left one small entry behind — CLOSED 2026-12-21,
  the night it was filed.
- #651 — A far run could return what it ADDED to the rows, not the rows — MEASURED AND DROPPED 2026-12-21, before
  anything was built.
- #654 — A split's guessing loop latched itself off for the rest of a node's run — CLOSED 2026-12-20, the day it was
  found.
- #646 — A split with no guesser beside its first segment checks a copied run only as far as it pays — CLOSED
  2026-12-20, the day it was filed.
- #652 — A reply's checks cross at 5 bits where no far-run stand-in learns from them — CLOSED 2026-12-20, the day it
  was filed.
- #653 — A block drafter its first segment's worker refused is asked no rows — CLOSED 2026-12-20, the day it was
  filed.
- #650 — Decode and check rows crossing at 5 bits like a prompt pass's: built, measured, NOT shipped — CLOSED
  2026-12-20, the day it was filed.
- #649 — Every prompt pass of a split waited one round trip for its peers' room answer before any segment ran — now
  asked beside this node's own first segment — CLOSED 2026-12-20, the day it was filed.
- #647 — A far split's first word waited on its hidden states crossing at 8 bits: a prompt pass's rows now cross at 5
  bits, 22% faster on a link-bound split — CLOSED 2026-12-20, the day it was filed.
- #648 — A split's guess head stopped at 4 guesses a round, a cap set for one computer's loop: lists on the 27B split
  now 11-24% faster — CLOSED 2026-12-20, the day it was filed.
- #645 — A split checked every copied run first and whole, so its guess head was asked in 2 of ~200 rounds: the 27B
  split's list replies decoded at 5.3-5.9 tok/s — CLOSED 2026-12-20, the day it was filed: 13.8-15.1 tok/s (2.6×),
  quotes 7-13% faster.
- #644 — A split's first conversation after this node started resumed its second turn from 0: the PEER's released
  worker skipped its save — CLOSED 2026-12-20, the day it was filed; fixed by `ab549cc4c` (v0.3.356), reaching a peer when it runs the …
- #643 — A split of a recurrent model (Qwen 3.5/3.8) read its whole prompt again on the second turn after any reply
  past a block — CLOSED 2026-12-20, the day it was filed.
- #641 — A split that starts here sent its last layer to a far processor once a peer's range grew past where this
  node's tail begins — CLOSED 2026-12-20, the day it was filed.

**Closed 2026-12-19** (#623, #625, #626, #627, #628, #630, #631, #632, #634, #635, #636, #640)
- #640 — A card-range fetch test failed once in the full suite: a test setup fault, fixed (2026-12-19).
- #636 — A tree of the split guess head's guesses on prose: built, measured level, dropped (2026-12-19).
- #635 — A split of a model this node starts sent its last layers across a third long link, because a fresh worker
  here was held to one stretch of the model (2026-12-19).
- #634 — A tree drawn here ("Start and finish on this computer") switched on at 300 ms without a comparison there —
  CLOSED 2026-12-19, the day it was filed.
- #631 — A computer gave back a model's parts as unused, and a new placement fetched them back minutes later — CLOSED
  2026-12-19, the day it was filed.
- #632 — A prompt read beside a decoding reply stopped being paced after a one-token drift, and the reply stalled a
  full chunk a step — CLOSED 2026-12-19, found and fixed the same day.
- #623 — A streamed reply was not scrubbed of a control marker its template's stops do not name — CLOSED 2026-12-19.
- #626 — The split stream sent a finish chunk after its failure frame — CLOSED 2026-12-19.
- #625 — A holder's restart made its peers fetch its parts, and give them back when it returned — CLOSED 2026-12-19
  (field-checked).
- #630 — A carrier elected for a model the use rule has cooled said it was fetching parts it never asked for — CLOSED
  2026-12-19.
- #628 — A sampled reply's local guesses were drawn apart from its checks — CLOSED 2026-12-19.
- #627 — A local check read its rows back one at a time — CLOSED 2026-12-19.

**Closed 2026-12-18** (#621, #622)
- #622 — The same field reports' dashboard findings — CLOSED 2026-12-18.
- #621 — A field report's door findings (2026-12-18, three reports on v0.3.341-v0.3.350): each accepted and dropped,
  or refused under the wrong name — CLOSED 2026-12-18.

**Closed 2026-12-17** (#432, #573)
- #432 — A full node whose every part is kept cannot say which rule keeps them — CLOSED 2026-12-17.
- #573 — A split's guessing yield was pooled across splits that can and cannot guess — CLOSED: built 2026-12-10, field
  check passed 2026-12-17.

**Closed 2026-12-16** (#198, #611, #612, #613, #614, #615)
- #615 — A plan for a model with a block drafter beside it re-read the drafter's whole header every time — CLOSED:
  fixed on main.
- #198 — A node that appears twice in one chain was capped per segment, not in total — CLOSED: fixed on main.
- #614 — Qwen3.6-35B-A3B failed every request "not in pieces one chain of them can run in turn" while a chain fit
  every computer's figure — CLOSED: fixed on main.
- #613 — A split's first segment guessed with neither the 27B's own guess head nor its block drafter where the
  drafter's file sat beside the model — CLOSED: fixed on main.
- #612 — `privacy_mode` did not keep the owner's saved prompts off the disk — CLOSED: fixed in 0.3.348.
- #611 — A segment's wait was ended by a peer's "superseded by a retry of the same request" — CLOSED: fixed in
  0.3.348.

**Closed 2026-12-15** (#607, #608, #569, #319, #495, #317, #362, #347, #200, #397)
- #397 — A peer's tensor-parallel rank and size reached the worker unchecked — CLOSED: fixed.
- #362 — A peer identified while the peer map was full stayed "connected" after it left — CLOSED: fixed.
- #347 — `P3` — **A first segment on a card kept its token table there — CLOSED: built as #507 (2026-11-27), found
  2026-12-15.** The same defect was filed twice; `split::token_table_in_system_memory` and `Prepared::Embedded` are
  the build this entry asked for. #507 carries the residuals.
- #200 — The OpenClaw provider plugin was built but not published — CLOSED: published 2026-12-14
- #317 — Another program could hold `[::1]` on the node's port — CLOSED: fixed by #556 (2026-12-06, `445f59341`, in
  v0.3.333), found 2026-12-15.
- #495 — A model fetched from peers could not load where no peer told this computer its origin — CLOSED: fixed by #589
  (2026-12-13, in v0.3.346), found 2026-12-15.
- #319 — A node that just joined could not plan with a peer whose parts it had not been told — CLOSED: already fixed
  by #359 (2026-10-27, v0.3.258), found stale 2026-12-15.
- #569 — Two computers meeting filled their connection's 100 streams and a far peer's parts list was dropped — CLOSED:
  field check passed.
- #608 — Raising the served context to 65,536 (#604) slowed every card placement — CLOSED: fixed before the release
  shipped.
- #607 — Every request renders its chat template twice before the first forward — CLOSED: measured, not a cost; the
  entry (`b441176e3`) read the first request after a start as every request.

**Closed 2026-12-14** (#599, #600, #601, #602, #603, #604, #605)
- #605 — An agent's conversation read its whole prompt again after every pause and every restart — CLOSED: fixed.
- #604 — An agent's first turn was refused on a node left as it came — CLOSED: fixed.
- #603 — A Gemma's tied output head was never saved beside its first part — CLOSED: fixed.
- #602 — An owner who fetched a model waited a minute a part for the rest — CLOSED: fixed.
- #601 — Every part fetched from HuggingFace re-read the upload's header twice — CLOSED: fixed.
- #600 — A model its owner fetched arrived a part every five minutes where the parts took seconds — CLOSED: fixed.
- #599 — A processor offered every core decoded on all of them where half are 4.5-8% faster — CLOSED: fixed.

**Closed 2026-12-13** (#588, #590, #591, #592, #593, #594, #595, #596, #597, #598)
- #598 — A computer that refused a conversation as too long was given the next one too, and `/v1/models` kept its
  advertised length — CLOSED: fixed.
- #597 — A streamed request refused before its first token answered HTTP 200 and an `error` event, so agent clients
  asked again — CLOSED: fixed.
- #590 — A prompt longer than every holder in reach serves was refused only after the holders were asked in turn;
  `/v1/models` advertised a context the chosen route did not serve — CLOSED: fixed.
- #588 — A Gemma 4 E4B upload whose shared-cache layers carry no K or V failed every request with a 500 — CLOSED:
  fixed.
- #595 — A named `tool_choice` and `parallel_tool_calls: false` were accepted and ignored — CLOSED: fixed.
- #592 — `/v1/responses` `truncation: "auto"` changed nothing, and any value was accepted — CLOSED: fixed.
- #593 — Documented fields accepted and silently not honoured: audio, reasoning summaries, unknown enum values —
  CLOSED: fixed.
- #596 — `top_logprobs` without `logprobs` was accepted and dropped — CLOSED: fixed.
- #594 — A strict `json_schema` was answered 200 when the reply broke it, and a schema that was not one was accepted —
  CLOSED: fixed.
- #591 — Settings' "Max Disk" slider stopped at 1 TB whatever the disk — CLOSED: fixed.

**Closed 2026-12-12** (#579, #580, #581, #582, #583, #584, #585, #586)
- #586 — A computer that reaches the swarm only through a bridge waited minutes for peers, and its bridge relayed for
  it only when told to — CLOSED: fixed.
- #584 — `/v1/models` listed models no computer in reach could serve — CLOSED: fixed.
- #585 — Three settings only a hand edit could reach, and a reply that could not be asked for again — CLOSED: fixed.
- #583 — The dashboard chat had no thinking choice, no sign of how full a conversation was, and a fixed 2048-token
  reply — CLOSED: fixed.
- #582 — A model part of which NO computer holds was answered as a peer that had gone — CLOSED: fixed.
- #581 — `/v1/models` advertised this node's own context cap for a model only peers serve — CLOSED: fixed.
- #580 — A computer holding none of a model rendered its prompts from the model's name an hour after its header was
  given back: thinking could not be turned off, and gpt-oss replies leaked raw harmony — CLOSED: fixed.
- #579 — `top_k`, `min_p`, `repetition_penalty` and `seed` were accepted and did nothing — CLOSED: fixed.

**Closed 2026-12-11** (#576)
- #576 — After a restart this node could not reach a peer behind a home router; it waited for the peer to call back —
  CLOSED: fixed.

**Closed 2026-12-11** (#575)
- #575 — A split asked in a node's first seconds was refused as if a holder had gone — CLOSED: fixed.

**Closed 2026-12-10** (#558, #567, #570, #571)
- #571 — A model's layers placed on the processor for want of the card never moved back once it freed — CLOSED: fixed.
- #570 — A drafter left on the card by one model's split kept every other model's split off it — CLOSED: fixed.
- #567 — A computer's storage reading did not count the bytes still to come of downloads in flight — CLOSED: fixed.
- #558 — Computers without a graphics card serving a ~30B mixture-of-experts model as a flowing ring — CLOSED: KILLED
  by its real-ring kill test.

**Closed 2026-12-09** (#566, #562)
- #562 — A restart's first split request that starts and finishes on this card failed when no other computer could
  take its last layer — CLOSED: fixed, verified on the card.
- #566 — A computer asked to LEAD a split for another computer refused it under its own owner's "Start and finish on
  this computer" — CLOSED: built, tested.

**Closed 2026-12-08** (#538)
- #538 — Linux had no download-and-double-click file — CLOSED: shipped in v0.3.333; its field check passed 2026-12-08.

**Closed 2026-12-07** (#565)
- #565 — A linked computer's settings could be changed only on that computer — CLOSED: built, tested.

**Closed 2026-12-07** (#564)
- #564 — "Local network only" had no switch, and four doors stayed open — CLOSED: built, tested.

**Closed 2026-12-07** (#493)
- #493 — A processor's stated speed came from a loop no decode runs, and a card node never refreshed it — CLOSED:
  built, measured on two machines.

**Closed 2026-12-06** (#556)
- #556 — The browser was sent to `localhost` while the dashboard listened on IPv4 only — CLOSED: built, checked.

**Closed 2026-12-06** (#484)
- #484 — For up to a minute after a peer's last reply of one model, the next model's plan priced that peer's room as
  still held — CLOSED: built, measured on the live swarm.

**Merged 2026-12-06** (#554)
- #554 — `P3` — A split fills a one-layer gap with a computer 300 ms away while a peer's just-used worker holds the room — **MERGED into #484** the day it was filed: the same cause (a peer's room priced as held after another model's last reply); its 70B measurement is #484's v0.3.332 paragraph.

**Closed 2026-12-05** (#553)
- #553 — The first question after switching models on a computer waited for a processor load — CLOSED: built,
  measured.

**Closed 2026-12-05** (#552)
- #552 — A model a peer's computer started short of its card stayed there for as long as the peer's asks came back to
  back — CLOSED: built, measured, found and fixed the same night.

**Closed 2026-12-05** (#551)
- #549 — A request handed to another computer read "Contacting the other computers…" for its whole wait — CLOSED:
  built, both halves.
- #551 — How a peer's model workers ended was invisible from every other computer — CLOSED: built.

**Closed 2026-12-05** (#491)
- #491 — A model with holes is refilled only by a computer someone asks, and only if it has room — CLOSED: built;
  field check owed after the release.

**Closed 2026-12-04** (#544, #546, #451, #547)
- #547 — A processor's attention reads the half-width cache in registers — CLOSED: built, measured end to end.
- #451 — A block drafter in system memory beside a card with no room for it — CLOSED: built, measured ON,
  field-checked.
- #546 — A processor's decode attention summed its values one key at a time, bound by storing its accumulators —
  CLOSED: a decode step's rows take the prompt's blocked loop.
- #544 — The guessing paths matched no stop string while they generated — CLOSED: they end at a stop as they write it.

**Closed 2026-12-04** (#542)
- #542 — A reply that ends on the first characters of a stop marker loses them — CLOSED: a reply ends alike, streamed
  or not.

**Closed 2026-12-03** (#174)
- #174 — Processor attention reads its keys and values as f32 — CLOSED: the processor keeps the half cache.

**Closed 2026-12-02** (#536, #535, #539)
- #536 — A split whose layers here cannot move elsewhere guesses on the processor — CLOSED, measured: the card is no
  faster for it.
- #539 — A requester loaded its guesser for every split handed to a head that guesses its own way — FIXED (v0.3.325).
- #535 — A Qwen 3.5-family flow's far end computed every row it was sent, most of them already dead — FIXED.

**Closed 2026-12-01** (#534, #532, #533, #531, #529, #528)
- #534 — A full computer gave its planned part of one model to make room for its planned part of another, then fetched
  the first back — FIXED.
- #532 — A processor computer's parts filled the holes around another holder's: together they covered a model and
  neither held a run — FIXED in code, the live check waits for the release.
- #533 — A full computer gave back a copy every cycle to make room for a part its download pass then never fetched —
  FIXED.
- #531 — A full computer kept every part its owner had ever downloaded, and gave nothing back for the models the swarm
  asked it to hold — FIXED.
- #529 — A recurrent model's split whose flow did not fit wrote one token a round trip on every reply — FIXED.
- #528 — `P3` — **A split's first segment served from a range already loaded here ran without its guessers — FIXED.** A worker serves a run inside a range it loaded from that range's weights (#449, `SplitModel::view_of`), and every such view dropped the guess head and the block drafter, so the split ran one token a round trip and logged nothing. Seen in the 27B two-computer test's arm D (`docs/plans/faster_than_local.md` § 17): `[0..9)` was served from the previous arm's `[0..18)` with no load line, read at the time as the drafter refusing to attach (gotcha #1218). A view from the model's first layer now shares the loaded instance's guessers (`SplitModel::guessers_a_view_shares`): a first segment's as they are (the drafter an `Arc`, the borrowed head a clone), a WHOLE model's with its own head as the borrowed one and a copy of its output norm, on the guess head's device, as the head's trunk norm (`view_guess_head`, `RmsNorm::on_device`) — the case a cards-first plan makes of a card/processor whole copy cut to its card layers. Charged once, with the instance (`guessers_card_bytes` is 0 for a view). A view that still lacks one logs `DIAG: this run of layers runs without a guesser the copy it is cut from holds` (`guessers_left_behind`). Tests `a_first_segment_served_from_a_longer_one_keeps_its_guessers`, `a_first_segment_cut_from_a_whole_model_guesses_through_its_head` (the first red with the sharing switched off). Prior art: llama.cpp's DFlash drafter references the target's head and table through `ctx_other`, never a copy.

**Closed 2026-11-30** (#526, #525, #524, #523, #522, #521)
- #526 — `P3` — **A short, many-row Q8_0 product on the row kernel streams below the card's rate — ANSWERED, no change: a per-launch constant, not the grid.** The 0.5B's joined gate|up (9,728 × 896 Q8_0, 9.26 MB, 608 groups of 16) read at ~283 GB/s (32.7 µs). Suspected wave quantization (a one-warp block keeps 13 KB of shared memory, ~6-7 blocks an SM, 608 blocks in ~2.5 waves): REFUTED by one-binary nsys with the warps a large grid gets forced (an uncommitted experiment, `~/swarmllm-gate/deep/t1b1130/exp526.sh`, RTX 3070 Laptop, live node stopped) — two warps double each block's shared memory and halve the blocks an SM holds, and gate|up took 33.1 µs against 32.7 (the head 409 against 406); three warps 38.6 and 450. Per launch, t ≈ bytes / ~362 GB/s + ~7 µs fits gate|up and the 151,936-row head (144.6 MB, 406 µs = ~356 GB/s — not the ~404 the commit opening this entry said, which was derived by subtraction). The ~7 µs is each launch's ramp and drain, paid by every product in a level; only fewer, larger launches (the head's pace lever 6, a per-layer kernel) remove it. One warp a group stays. Prior art: CUTLASS stream-K for grids that do not divide into whole waves — not this case.
- #525 — `P2` — **A Qwen2.5-0.5B drafter's 8-row products missed the card's tensor-core row kernel: its width (896) is no multiple of 256.** A Q8_0 row is K/32 × 34 bytes, 16-byte aligned only at K % 256 == 0, and the kernel copied 16 bytes a `cp.async`; Q|K|V and the attention output fell to the 8-column vector kernel (~90 GB/s) and gate|up and the head to MMQ — 2.42 ms of a 3.64 ms level's products for ~519 MB. Found sizing the head's pace lever 3 (fusing the activation quantize: measured at ≤ 3.7% of a level, demoted). Fixed: `q8_0_rows_tc_copy_bytes` picks the widest copy a row's bytes allow (16, 8 or 4; Gemma 3 1B's 1,152 and gpt-oss's 2,880 too) and the last stage holds the k-blocks left over. Measured (RTX 3070 Laptop, ABBA): a pure 8-row level's card time 3.64 → 3.09 ms, a drafter's three-level call 10.8 → 9.4 ms on both 0.5Bs, an 8-row local check 4.1-4.2 → 3.5; captured = op by op on the coder 0.5B file, worst 0. Prior art: llama.cpp reads Q8_0 at any K through 2-byte-aligned int loads (`get_int_b2`). The processor's row kernels take any K already. A/B `SWARMLLM_QMATMUL_ROWS_TC_UNALIGNED=0`. → `docs/invariants/inference.md` § "2-8 rows of a Q8_0 weight: one tensor-core kernel"
- #524 — `P3` — **A captured check's graph changed topology with the context's depth: each width was rebuilt at every switch between a short and a long conversation.** The card's tree kernel reads a check's context on flash past `decode_attn::PAST_FLASH_FROM`, 2 kernels and 2 allocations a layer more, a graph the driver will not update across (`TOPOLOGY_CHANGED`): a 7B check rebuilt in 65-108 ms, 70-84 refused updates in 5 replies of the release gate's card prompt. Fixed: a layer group keeps a graph per capture topology (`cuda_graph::cuda::GroupGraphs`, up to `topologies_a_group()` = 2, matched by node count) and updates the one its capture matches. Test `a_check_that_crosses_the_flash_depth_line_updates_both_of_its_graphs` (0.5B Q8_0, 16-row checks alternating 20 and 1,100 positions): 2 made then 12 updated in place, none made; red under `SWARMLLM_GRAPH_TOPOLOGIES=1` (4 made, 0 updated). Prior art: llama.cpp's map of graphs keyed by the computation; vLLM fixes FlashAttention's split count. Not timed in a reply (the gate's prompt showed no decode cost from the rebuilds). Left: each width's first deep check is refused once (two host copies) and runs op by op that once. → `docs/invariants/inference.md` § "A layer group keeps a graph per topology"
- #523 — `P3` — **A card checked 16 guesses on a small model at the cost of 32: past 8 rows a dense check was not captured.** Fixed: `SplitModel::wide_check_may_be_captured` captures a dense model's check or tree of up to `cuda_graph::MAX_TREE_POSITIONS` (16) rows where every attention layer is tiled over the half cache and no layer has experts; a chain of 9-16 reads the tiled tree kernel through the 16-row chain table (`layers::chain_visibility_on`); the idle recording names chains and trees 1-16; the worker's own n-gram guesses check that wide (`LocalSpec`, `widest_captured_check`). Measured (RTX 3070 Laptop, `prefill_bench` at ~2,052 positions, ABBA): a 16-row check 7.4-8.0 → 4.3 ms on Qwen2.5-0.5B Q8_0, 11.7-11.9 → 8.6-8.7 on the 1.5B Q8_0, 22.0-22.1 → 19.2-19.3 on the 7B Q4_K_M; captured against op by op on Qwen3-1.7B Q8_0 and the 7B, worst logit difference 0, none refused. Prior art: vLLM captures every size in `cudagraph_capture_sizes` and pads up; llama.cpp captures any batch size keyed by shape; not padded here (a padded chain needs its cache cut back on every path). A/B `SWARMLLM_CHECK_GRAPH_WIDE=0`. Left: the graph's topology changes with the context's depth (#524). → `docs/invariants/inference.md` § "A dense check of 9-16 rows is captured"
- #522 — `P3` — **A card that idled ~2 s read the next prompt ~20% slower: its clocks drop, in every program, and an agent's tool result comes back in that window.** Fixed: a local reply whose request offered tools holds the card's clocks `clock_hold::turn_hold_for` (3 s) from the moment its worker next goes idle — the reply's end on both the batched and the sequential path (`Hold::Turn`, read off the request only by `worker_ipc::AfterTheReply::for_tools`, a REQUIRED argument of `ModelProcessPool::generate` on all four local paths) — never on battery (`clock_hold::on_mains_power`: systemd's `on_ac_power` rule over `/sys/class/power_supply`, Windows' `GetSystemPowerStatus`), paused beside our other card work and for heat as a split's hold is. Measured (`~/swarmllm-gate/deep/fr/turn_hold_1130.sh`, CUDA, one binary, held / `SWARMLLM_CARD_TURN_HOLD_MS=0` ABBA, Qwen2.5-Coder-7B whole on the RTX 3070 Laptop, a 1,929-token prompt with one tool offered, 4 asks a gap an arm): 0.3 s gap 0.80 s both; 2.5 s 0.796-0.805 held (1,680-1,710 MHz at the ask) against 0.815-1.035 (330-1,290 MHz); 4.5 s 0.852-0.888 (1,005-1,140 MHz) against 1.002-1.093 (210 MHz); 7 s 1.008-1.090 against 0.967-1.022 — an ask landing while the governor steps DOWN (P5 → P8) ramps ~0.3 s later than one at a card idle for seconds, so the hold moves that ~30-70 ms window from ~2-3 s after a reply to ~5-7 s. Power over the gap +4-5 W (4.5 s: 43.1-45.5 W against 38.7-42.0; 7 s: 36.4-38.3 against 31.7-33.5; idle 16.2), ~20-35 J a turn. A Llama 3.2 1B reply on the same card started 0.1 s into a hold: 206.6-229.3 tok/s held against 210.4-222.1 (one ~45 tok/s stall in each arm, the driver's); the hold paused 290-296 turns beside it. Holds logged 9-10 an arm held (`after_a_turn=true`), 0 off. Tests `an_agents_turn_holds_the_card_from_the_replys_end` (red with `Hold::Turn` planted out), `a_turn_holds_nothing_on_battery_or_when_switched_off`, `mains_power_is_read_as_systemd_reads_it`. Not held: a peer's whole-model hand-off — its prompt arrives rendered and nothing says its next turn comes back here. Prior art: Continuum (arXiv 2511.02230, vLLM) keeps a request's cache for a time-to-live after a reply that calls a tool; NVIDIA's locked clocks need administrator rights. → `docs/invariants/inference.md` § "A card between a split's forwards keeps its clocks" (**And after an agent's turn**).
- #521 — `P3` — **A plain 2-8 row check on a card read its attention through flash, one block a head and no split over the cache, where a tree check of the same rows read the tree kernel.** Fixed: a chain is a tree — `layers::chain_visibility_on` keeps one 8-row chain table a card (made outside any capture, gotcha #758; narrowed per call) and `run_attention_windowed` sends an offset-causal 2-8 row call with no window to `decode_attn::gqa_tree_attention_cuda` ahead of flash. RTX 3070, ABBA ×2, min of 4, ms a check at 2/4/8 rows: Qwen2.5-0.5B 2.7/3.0/3.5 against 3.3/3.4/3.9; Qwen2.5-Coder-7B level (14.8/14.8/15.6 against 14.8/14.9/15.7); decode level. Test `a_plain_checks_attention_runs_on_the_tree_kernel_and_answers_causally`; A/B `SWARMLLM_CHAIN_ATTN=flash`. Prior art: flash-decoding's split-KV for few-row queries (FlashAttention-2 `num_splits_heuristic`), FlashInfer's packed custom mask. → `docs/invariants/inference.md` § "A plain check of 2-8 rows reads its attention on the tree kernel".

**Closed 2026-11-29** (#519, #518, #515)
- #519 — `P2` — **Flash attention for 256-wide heads in the release's 8.0 image: measured, no time to win.** A `cuobjdump -res-usage` audit of the published v0.3.318 found candle's `flash_fwd_kernel` for head dim 256 at 416 / 328 / 320 bytes of stack in the 8.0 image (the one RTX 30/40 cards run) against 152 / 120 / 120 built for 8.6. Timed on Gemma 2 2B, where every layer is 256-wide (`~/swarmllm-gate/deep/fr/kprof_gemma_1129.sh`: nsys kernel sums by name over the same two asks, a 1,812-token document then one token): flash attention 53.8 ms in the published binary, 55.6 in main's floor-8.0 build with #147's MMQ for 8.6, 55.1 in a local 8.6 build — the same. All card kernels 1,006.4 / 882.8 / 878.3 ms, MMQ 597.7 / 467.8 / 465.3: #147 takes the whole gap on this model too, 12% of its card time. Not built: the flash cell stays at the floor (its cold build is ~56 min of the release). Prior art: llama.cpp's default CUDA architectures (`ggml/src/ggml-cuda/CMakeLists.txt`) are `75-virtual 80-virtual 86-real`, plus `89-real` from CUDA 11.8.
- #518 — `P1` — **A new computer could not get the parts it needs to use the swarm.** Other computers run a computer's requests only once it shares `PARTS_TO_USE_THE_SWARM` (2) parts, and the rules that choose a fetch — the replica target, the download ring, the use rule that gives back a model nobody runs — were written for computers that already share. On the real swarm a fresh install fetched NO part in 400 s, twice (2026-11-29: 140 parts off its ring place, 69 parts of models nobody runs that prune would give back, 29 at their target); a code map found no path that gives it the two, and the refusal's hint promised Auto-Download would. Fixed: a computer short of the gate fetches exactly its shortfall in one cycle past those rules (`SharedState::parts_short_of_using_the_swarm`, `ShardCandidate::to_use_the_swarm`), and prune never takes a computer under it (`KEPT_TO_USE_THE_SWARM`, counting down within a pass; not at urgent disk pressure). Prior art: BitTorrent's optimistic unchoke (Cohen 2003 § 3.4 — a newcomer is handed its first pieces so it can reciprocate), Bitswap's zero starting debt. Measured on the real swarm (2026-11-29, fresh data dir, the dev binary): refused at +69 s, two parts chosen at +190 s and landed at +257 s, the live node allowed it at +261 s and its own count followed at the next health round (+289 s) — closed the same night: the gate now counts a part the moment its check passes, as its peers do from the download's gossiped `Complete` (`SharedState::parts_toward_using_the_swarm`, test `a_part_counts_toward_the_gate_the_moment_it_lands_unless_withheld`); nine prune passes gave back nothing. A review of the change added: no fetch past prune's question at urgent pressure, a pending part kept for the shortfall, withheld copies not counted, and the room check stopping at the gate. Evidence: `docs/invariants/memory.md` § "A computer short of the parts it needs to use the swarm".
- #515 — `P2` — **A new computer waited out a per-computer delay of up to five minutes before it fetched its first model parts.** The auto-manage loop's first pass waits a phase offset (BLAKE3(node id) % interval, 0-299 s, 150 s on average) so a fleet restarting after an update does not fetch at once; a new install holds no parts, so it cannot use the swarm (`PARTS_TO_USE_THE_SWARM`) until that pass runs, and the catch-up wake-up inside the offset ran repairs only. Fixed: no offset below `PARTS_TO_USE_THE_SWARM` parts on DISK (`manager::phase_offset_secs`, `auto_manage::parts_on_disk`, read once at the loop's start); a computer sharing parts keeps its offset. A/B `SWARMLLM_NEWCOMER_OFFSET=1`. Prior art: jitter spreads synchronized periodic work (AWS "Exponential Backoff And Jitter", Kubernetes resync), never a new member's first sync (BitTorrent asks at the first handshake). Evidence: `docs/invariants/memory.md` § "A computer that cannot use the swarm yet runs its first download pass at once".

**Closed 2026-11-28** (#510, #513, #514)
- #510 — `P2` — **A split's far card computed every row of a guess tree, the ones the walk had already left too.** Built for v0.3.317 (the far gets the rows' tokens and the walk's anchor, compacts the live rows, sentinel draws for the dead, feature bit 49), the parted-walk fix in v0.3.318. Measured on the real link with .318 at both ends (2026-11-28, the 14B flowing to AU's 3060): prose 24.4 against 19.1 tok/s, code 55.1 against 42.2 (+28% / +31%), the far's own time an answer 32-56 ms against 79-147. History: archive § "#510".
- #514 — `P2` — **A Qwen 3.5 recurrent layer's state did not follow its layer to another device under a standing conversation** (#513's sibling: `SsmState` sits in the same cache entry under the same key). Fixed: `SsmState::follow(device)` at the top of `forward_deltanet_into` moves the state, its kept step and its flowing checkpoint to the device the layer now computes on (never inside a capture: a new copy's first step is never captured); counted with `kv_caches_moved`. Test `a_held_state_follows_its_layer_to_another_device` (card build: red with the move held off by its test switch, then forward, rewind into the step and forward again in both directions within 1e-4 of the all-processor run). Prior art: llama.cpp allocates a recurrent layer's state on the layer's own device (`llama-memory-recurrent.cpp`, `dev_layer(i)`); PyTorch's `Module.to()` moves buffers with parameters. **Release review 2026-11-29:** a FLOWING state's holders share tensors (the flow's start, anchor and the state before it are one state; the rollback copy shares what it did not replace) and the move copied per holder — up to nine copies of one state on the new device (114 MB a state on the 27B's far card, 441 MB budget). Now one copier for every holder (`layers::MoveOnce`, keyed by `Tensor::id`), so what they shared before the move they share after; test `a_moved_flow_keeps_one_copy_of_a_state_its_holders_share`. History: archive § "#514".
- #513 — A far computer failed a split's request when the layers it served had changed device under a standing
  conversation

**Closed 2026-11-27** (#511)
- #511 — A computer whose disk was under its reserve gave back copies of other models to make room it could never use.

**Closed 2026-11-27** (#509)
- #509 — A split's first computer evicted the small model guessing for its replies when the flow balance widened its
  layers by one, and every reply after it ran 3-4x slower.

**Closed 2026-11-27** (#508)
- #508 — A split's head whose worker held a wider range across card and processor never let its tree flow, though the
  slice it served ran wholly on the card.

**Closed 2026-11-27** (#500)
- #500 — A CUDA build's unit tests read this machine's graphics card: six failed together that each pass alone.

**Closed 2026-11-27** (#503)
- #503 — A far computer that just served one split shape refused the next shape for two minutes, then served it slow.

  #### #503 — A far computer that just served one split shape refuses the next shape for two minutes, then serves it slow
  `P1` · memory · **PARTIAL — the cause fixed on main; the real-link check waits for a release Australia runs** — 2026-11-26 · history: rig `~/swarmllm-gate/deep/fr/real_link_n312r/` (`run_n312r.sh`, the n311r arms on .313)

  On the real link to Australia (aa3d1e66, on v0.3.313), five arms of the 14B, each on a fresh node here:
  "start and finish" (dsdwfit: here [0,12) + [38,48), AU [12,38)), the flow (flowq: AU [16,48) + the head),
  dsdwfit, flowq, dsdwfit. Arms 1, 2 and 4 ran (dsdwfit prose 8.8 / code 25.7; flowq 15.9-16.3 / 34.2-38.7 tok/s).
  **Arm 3 failed every request.** Its first two asks, 44 s and 63 s after arm 2's last request ended and was
  released on AU (`Told the peers … told=1`, 13:52:32.816Z), were refused up front: "Layers 12..38 … do not fit
  beside the copy this node is running for a conversation now … try again in about 2 minutes. Of layers 12..38,
  14 would load here" (`ModelProcessPool::peer_load_refusal` → `busy_beside` → `WorkerHandle::in_use_beside`).
  So AU counted its [16,48) copy in use by ANOTHER request, though the flow's request had been released: the
  .312 step-aside (`charge_segment_as_split`'s `partly_overlaps_a_charged_range`) is skipped for a worker in use.
  The third ask (78 s after) loaded [12,38) BESIDE [16,48) (AU advertised both, 46 of their 58 layers on its card),
  wrote 31 tokens at 0.79 tok/s, then every forward timed out (52, 36, 40 s) until AU was ejected from the model's
  plans. Arm 5 found [12,38) held and ran at ~0.7x arm 1 (prose 6.3, code 18.7).

  **Cause (2026-11-26, CAUSED on the evidence that can be had from here):** straggling forwards. The flow's last request completed at 13:52:32.813Z and was released at .816, and Australia went on answering four more of its forwards (results at .845-.910 reached "No pending channel"); each stamped the released hold again. `run_n313g.sh` asked the same second shape ~130 s after the flow (past the window): Australia stepped aside, held [12,38) alone with all 26 layers on its card, and the shape ran prose 10.4 / code 32.1 tok/s. **Fixed**: a released id is remembered for the window and only a pass from the first position holds the worker again (`HoldStamp`, `WorkerHandle::released`; test `a_released_requests_straggling_forward_does_not_hold_the_worker`, red with the check off); the refusal now says what holds the copy. Prior art: HTTP/2 ignores frames in flight on a reset stream (RFC 9113 § 5.1); vLLM V1 skips output for an aborted request. Still to do: n312r's five arms again once Australia runs the release carrying it (arm 3 must step aside, not refuse); and the beside-copy's 0.79 tok/s and timeouts, a slow placement in its own right. The original hypotheses, kept for the record: (a) a flow leaves a hold on the far worker that
  the end-of-request release does not clear (`forget_conversation` clears `kv_holders` by the request id only; a
  response slot left in `responses` would also read as use); (b) any request's hold lasts the 120 s window
  whatever the release (then it is not flow-specific); (c) another requester used AU's [16,48) copy in that
  window. Runs: arm 3 again ≥ 130 s after arm 2 (past `CONVERSATION_GAP_SECS`): stepping aside → the hold is the
  cause; and a dsdw (non-flow) arm before it at the same 45 s gap → flow vs any request. ⚠ AU's own log is out
  of reach: an up-front "in use" refusal should name what holds the copy (a reply in flight or a conversation,
  how long ago), or the next report from a far computer is as blind as this one. The 0.79 tok/s and the timeouts
  of the beside-copy are their own question: the copy put 12 layers on AU's processor.

**Closed 2026-11-26** (#502)
- #502 — A coder model drew the coder drafter at a size tie, though the general one agrees with it more.

**Closed 2026-11-25** (#499, #501)
- #501 — A request sent right after another was turned down by the computer serving part of it, for memory the first
  had just finished with.
- #499 — A split reply that samples runs 9-25% slower than the greedy figure, where the offline replay said 2-4%.

**Closed 2026-11-23** (#498)
- #498 — A far computer's slice of a model ran on its processor beside a card with 10 GB free, and nothing moved it
  back.

  Field check after the release: read AU's `on_processor_because` for the 27B. `configured_cpu_only` or
  `cuda_libraries_missing` is its owner's choice or setup, and no promotion moves it.
  Prior art: a Kubernetes condition's machine-readable `reason` (KEP-1623) for (a). For (b), llama.cpp fixes
  `--n-gpu-layers` at load, and Ollama places layers at load and never moves a running model.
  Evidence: `docs/invariants/memory.md` § "A model is admitted against the card as it stands NOW". Tests
  `a_slice_wholly_on_the_processor_moves_where_the_card_takes_half_of_it`,
  `a_slice_on_the_processor_is_weighed_by_the_spawns_own_split`,
  `every_processor_reason_reaches_peers_in_its_own_words`.

**Closed 2026-11-22** (#177's second half)
- #177 (second half) — A DHT provider record counted as a copy of a part.

**Closed 2026-11-21, released in v0.3.305** (#439, #297)
- #439 — The relay hint said "turn on UPnP" where a router found late refused the ports.
- #297 — Auto-manage priced a card by the file's size, so Gemma 4's E2B/E4B read heavier than they run.

**Closed 2026-11-21, released in v0.3.304** (#489)
- #489 — The card clock hold slowed a split whose drafter model shares the card, so it was off by default.

**Closed 2026-11-20, released in v0.3.303** (#487, #485)
- #487 — A card between a split's forwards dropped its clocks, and this side's forward ran 3 times slower.
- #485 — A split whose chain ended on another computer never guessed (the Qwen 3.5 family).

**Closed 2026-11-18, shipped in 0.3.300** (#478)
- #478 — A card/processor split's first request could fail "device mismatch in cat, lhs: Cuda, rhs: Cpu".

**Closed 2026-11-18, shipped in v0.3.298** (#477)
- #477 — A restart read every held part whole, flat out.

**Closed 2026-11-18 (shipped in v0.3.297-alpha; #476 withdrawn)** (#377, #471, #188, #476)
- #476 — WITHDRAWN the hour it was filed: the claim was wrong.
- #377 — A peer's up-front refusal of a split's range quoted its machine memory where its card or a conversation
  refused.
- #471 — A subscription reply's regenerate failed, and a next turn re-sent the whole conversation.
- #188 — MCP `node_info` repeated the whole cloud-model catalogue the `models` tool also returns

**Closed 2026-11-17 (v0.3.296-alpha)** (#472)
- #472 — After every restart, dead identities were dialled for an hour at addresses another computer now holds.

**Closed 2026-11-17 (v0.3.295-alpha)** (#468; #465's review edge)
- #468 — Offline mode dialled the internet once a computer on the same network named public addresses.
- #465 — a lost peer that could not be looked up that tick lost its turn.

**Closed 2026-11-16 (v0.3.294-alpha)** (#464, #465, #466, #467)
- #465 — A computer that lost a peer never looked up the peer's new address, and peer exchange named the same few
  peers in every answer.
- #467 — With every node keeping a home relay, every node reserved on the FIRST anchor, and a full or refusing relay
  was asked again every 30 s, forever.
- #466 — A computer that met a directly reachable node through a relay stayed on the relay: the hole punch offered it
  only a LAN address.
- #464 — A computer that could not be dialled lost its way back to a node that became directly reachable.

**Closed 2026-11-16 (v0.3.293-alpha)** (#463; #458's double head — the entry keeps its residual)
- #458 (its seen cause) — A computer running both ends of a split kept two copies of the model's output layer, and the second could
  push the whole model off the card.
- #463 — Leaving the drafter room, a plan could send ONE layer to a slow third computer and come back.

**Closed 2026-11-15 (v0.3.292)** (#460, #461's growth half)
- #461 (growth half) — A range taking in the one a model's worker was started with was placed beside it, mostly on the processor.
- #460 — A split asked in the first seconds after a start found no drafter and wrote its whole reply a token a round.

**Closed 2026-11-15 (v0.3.291)** (#456, #457)
- #456 — A lone request's long prompt was read in ONE forward, and on a card/processor split it spilled the card into
  system memory.

**Closed 2026-11-14 (v0.3.287)** (#3 (j14), #400)
- #400 — A full computer took its places on the download ring and was planned chain segments it never fetched, and a
  computer full of small whole models gave a model people asked for no room.
- #3 (j14) — This computer's own run, cut in two, was priced as a split and undercut the route abroad.

**Closed 2026-11-13, released in v0.3.286 (published 2026-11-14 01:36:28Z)** (#3 (j1), (j3))
- #3 (j1) — Two computers each holding a whole model, one with part of it on its processor, could not share it.
- #3 (j3) — This node's own whole run was priced at one pass a token
- #3 (j4) — A split the planner passed over could not be read off the plan.
- #3 (j5) — A split was priced the same whichever end ran its last layers, so the planner chose the slower
  orientation.
- #3 (j12) — A far computer's whole copy was replaced by the split's slice, and its next whole reply ran at 10 tokens
  a second instead of 24.
- #3 (j11) — After a split left a few layers here, this computer priced every further layer at its processor's speed.
- #3 (j8) — A copy that had just served was narrowed for card room it did not need.
- #3 (j10) — The planner left a card drafter less room than the drafter's own check asks.
- #3 (j9) — Once every request ran a split of one tail, the other tail was never tried.
- #3 (j7) — After the first split here, this computer priced its own card's layers at its processor's speed.

**Closed 2026-11-13, released in v0.3.285 (published 2026-11-13 16:21:16Z)** (#3 (j), three of its parts)
- #3 (j) — A computer holding the whole model, with part of it on its processor, ran it all itself even where a split
  with a faster computer was priced and measured faster.

**Closed 2026-11-12, released in v0.3.284 (published 2026-11-13 02:11:09Z)** (#447)
- #447 — A computer that had served several models in turn was offered as full while its idle workers would make room.

**Closed 2026-11-12, released in v0.3.283 (published 2026-11-12 10:43:31Z)** (#446)
- #446 — A long prompt refused by several computers in turn failed with a fitting plan untried.

**Closed 2026-11-12, released in v0.3.283 (published 2026-11-12 10:43:31Z)** (#445)
- #445 — A computer that had just started answered "model not found" for up to four minutes while its peers already
  held the model.

**Closed 2026-11-12, released in v0.3.283 (published 2026-11-12 10:43:31Z)** (#444)
- #444 — An update's drain kept taking new work from other computers, so a busy node could restart mid-reply.

**Closed 2026-11-11, released in v0.3.282 (published 2026-11-12 01:30:21Z)** (#429)
- #429 — A far split's connection died on quinn's assembler bug ("too many gaps in stream buffer").

**Closed 2026-11-11, released in v0.3.282 (published 2026-11-12 01:30:21Z)** (#442)
- #442 — A guessing model left on the card by a split route kept the same model's later whole placement off the card.

**Closed 2026-11-11, released in v0.3.282 (published 2026-11-12 01:30:21Z)** (#441)
- #441 — The guessing model took the card room the model it guesses for needed for its conversations.

**Closed 2026-11-11, released in v0.3.282 (published 2026-11-12 01:30:21Z)** (#176)
- #176 — Pools could reach each other only through `config.toml`.

**Closed 2026-11-09, released in v0.3.280 (published 2026-11-09 14:21:54Z)** (#438)
- #438 — The model search judged "Runs locally" on a card computer by the card alone.

**Closed 2026-11-06/07, released in v0.3.277 (published 2026-11-07 07:45:06Z)** (#416's nicknames, #417, #402, #191, #418, #419, #421, #420, #423)
- #423 — A part download that left its parts to another download credited them here and called the model complete.
- #420 — A model added from the swarm showed a part as downloading for good while another download fetched it.
- #421 — A vision encoder was a download candidate whose one fetch was a whole file from HuggingFace that another
  computer named.
- #419 — The clean-up deleted half-written files that are not model parts from under their writers, and Cancel never
  stopped a whole-file download.
- #418 — A model part fetched from another computer was spoiled when the disk was over its storage budget.
- #191 — A part download whose computer stopped answering started again from byte 0 on the next one.
- #402 — A peer's capability could be played back by anyone, and every node installed it.
- #417 — A computer's name reached only the computers connected when it was given.
- #416 (nicknames) — A computer whose clock ran half a minute fast had its name shown to nobody.

**Closed 2026-11-06, released in v0.3.276 (published 2026-11-07 00:57:02Z)** (#416's gossip half and owner warning, #415, #414, #413, #388)
- #416 (gossip half) — Gossip from a computer whose clock runs a little fast was dropped by every peer.
- #416 (owner warning) — A computer whose clock was off told its owner nothing.
- #413 — Dead identities kept being dialled at addresses another computer now holds.
- #415 — A peer's own catch-up was dropped when it arrived before its Identify.
- #414 — A country removed while the node runs was kept until a restart.
- #388 — A flowing tree's guard took a far computer's own busy spells for a queue on the link.

**Closed 2026-11-05, released in v0.3.274** (#410, #408, #409)
- #410 — A peer manifest's layer count sized allocations unchecked.
- #408 — "The end of a model" was judged by part NUMBER.
- #409 — A short first reply switched a worker's local guessing off for the next ~25.

**Closed 2026-11-05, released in v0.3.273** (#407, #406)
- #407 — What else let #406 hide a computer, and what it showed in its place.
- #406 — A computer that restarted is heard again by every computer it was connected to.

**Closed 2026-11-04, released in v0.3.272** (#403, #401, #399, #396)
- #399 — The owner's decode step of experts kept in RAM may use every physical core, where it is faster.
- #396 — A decode width other than the default is taken only where it wins side by side.
- #401 — A full computer now makes room for a part only one computer holds, giving back a copy three computers hold.
- #403 — A computer cut off for its release, or one sharing nothing, no longer has its requests run here through a
  relay.

**Closed 2026-11-04, released in v0.3.271** (#322's spawn half)
- #322 — A model that would fill its graphics card is placed partly on the processor before it loads

**Closed 2026-11-02, released in v0.3.269** (#398)
- #398 — A model whose file carries a next-token-prediction block runs across computers.

**Closed 2026-11-01, released in v0.3.268** (#395)
- #395 — A Qwen model's tool call is a tool call, not text.

**Closed 2026-11-01, released in v0.3.268** (#394)
- #394 — A file this engine cannot read is the file's fault, wherever a probe meets it.

**Closed 2026-11-01, released in v0.3.268** (#393)
- #393 — A download of a model this computer holds in part no longer fetches the parts it has.

**Closed 2026-11-01, released in v0.3.268** (#392)
- #392 — A model whose template starts its reply inside the scratchpad answers with the answer.

**Closed 2026-11-01, released in v0.3.268** (#391)
- #391 — A caller can turn a model's thinking on or off.

**Closed 2026-11-01, released in v0.3.268** (#389)
- #389 — The swarm keeps the models people run and gives back the ones nobody does.

**Closed 2026-11-01, released in v0.3.268** (#369)
- #369 — "Start and finish on this computer" caught up with the default split.

**Closed 2026-10-31, released in v0.3.265** (#384, #385, #386, #387 — one field report, "shared vs
alone, sustained", v0.3.262)
- #384 — A model whose graphics card ran out of memory stayed on the processor until it was unloaded by hand.
- #385 — Under steady chat a model's graphics card filled up until it ran out.
- #386 — "Not enough memory in the swarm" did not say which computer was short.
- #387 — A prompt refused because the card was briefly full was told to be shorter.

**Closed 2026-10-30, released in v0.3.264** (#382, #379, #378)
- #382 — A split's far end ran checks the reply had already thrown away after a wrong look-ahead.
- #379 — A computer checking another's guesses did it on fewer cores than its owner offered.
- #378 — A peer handed the whole model that could not serve it was dropped from the request, and with it the only
  holder of most of the model.

**Closed 2026-10-30, released in v0.3.262** (#375)
- #375 — The stream's choice of width was made from a price it could not measure.

**Closed 2026-10-30, released in v0.3.262** (#374)
- #374 — The continuous stream chooses each chunk's width instead of always sending 3 guesses.

**Closed 2026-10-30, released in v0.3.262** (#373)
- #373 — A drafter that guesses on the processor is the small one, not the largest that fits.

**Closed 2026-10-29, released in v0.3.262** (#368, #370, #371, #312, #3 (g), #3 (h) network half, #3 (i))
- #3 (i) — A machine's back-to-back segments are priced as the one run its card loads.
- #312 — A tool's result sent to `/v1/responses` as text and pictures is read, not refused.
- #3 (h) — An unmeasured peer is charged its round trip once a pass, not twice.
- #3 (g) — A restart no longer prices a model's first replies and splits at the guesses.
- #371 — A full machine makes room for its part of a chain, and for a part of a large model too few computers hold
- #370 — Of two drafters the same size, the one of the target's own release line guesses
- #368 — A `models` folder linked to another drive is measured on that drive

**Closed 2026-10-28, released in v0.3.260** (#365)
- #365 — A card/processor split puts on the card what its load can hold

**Closed 2026-10-28, ships in v0.3.259** (#364)
- #364 — A card/processor split fills only the share of the card its load takes

**Closed 2026-10-27, ships in v0.3.258** (#334, #338, #340, #341, #354, #359, #360, #361)
- #334 — Four rules computed in several places are each computed once.
- #341 — A DHT record no longer passes for a computer's own word that it holds a part.
- #340 — One computer downloading model parts from yours can no longer take your whole upload limit.
- #338 — A guess copied from earlier in the conversation stops where the earlier copies of that text disagree.
- #361 — A computer running part of a model on its graphics card and the rest on its processor is priced as it runs.
- #354 — This computer is planned as a stand-in for layers it already has loaded, and a fresh worker's full share is
  on offer to the planner.
- #360 — Planning a request for a large model split across computers takes hundredths of a second, not seconds.
- #359 — A computer that has just started, or a peer that has just come back, is told at once which parts of which
  models its peers hold.

**Closed 2026-10-26, ships in v0.3.257** (#350, #355, #356, #358)
- #358 — A large model asked for just after a computer starts is no longer refused as too big for the swarm.
- #356 — Where the swarm's graphics cards can hold a large model between them, its layers are placed on cards, not
  processors.
- #355 — A large model split across the graphics card and the processor takes idle models' card memory first.
- #350 — A computer holding part of a large model offers the wider share it could load once its idle worker is
  replaced, and its own request no longer stops that replacement.

**Closed 2026-10-26, ships in v0.3.256** (#353's refusal count)
- #353 (correction) — A peer's count of what fits is weighed in its own unit.
- #353 (second correction) — A range a peer has loaded costs its width in its total.

**Closed 2026-10-26, ships in v0.3.255** (#350 (1), #351, #353)
- #350 (1) — A re-plan finds the route through the layers this node already holds.
- #353 — A peer's range is weighed as what it loads: the output head goes with the model's end, the token table with
  its start
- #351 — A large model split across computers guesses ahead again on the computer that asked for it.

**Closed 2026-10-25, ships in v0.3.255** (#348, #349)
- #349 — A computer already holding part of a model says no up front to a part it could not load, and no longer drops
  what it holds for a fresh start that cannot fit.
- #348 — A computer without a graphics card lets go of layers nothing is using to take the ones it is asked for.

**Closed 2026-10-25, ships in v0.3.254** (#343, #344, #345, #346)
- #343 — A card/processor split places each of the card's layers by its own weights.
- #346 — A model only a split can run is placed by a chain over every machine in scope where the near machines cannot
  carry it, and carrying counts each layer once.
- #345 — A computer with no worker for a model weighs the LOAD it is asked about before a split's prompt pass.
- #344 — A card computer's memory ceiling is its card plus the swarm's RAM cap.

**Closed 2026-10-25, ships in v0.3.253** (#339, #342)
- #342 — A segment is charged the tables its ends load, where the loader loads them.
- #339 — A flood of made-up computers can no longer push a model part's real holders out of this node's list, and
  their records no longer pile up.

**Closed 2026-10-24, ships in v0.3.252** (#335, #333)
- #333 — A peer can no longer fill the model registry with model ids nobody holds.
- #335 — The upload limit that protects a user's internet is one limit for the whole node, and a downloader turned
  away keeps its place.

**Closed 2026-10-24, ships in v0.3.251** (#331)
- #331 — A node already guessing with a small drafter fetches a larger one when the swarm has it, and keeps guessing
  with the old one until the new one is whole.

**Closed 2026-10-24, ships in v0.3.250** (#329, #332)
- #332 — Two nodes behind one router are both reachable: the router's table decides the external port.
- #329 — UPnP turned on at the router while a node runs is used without a restart.

**Closed 2026-10-22, released in v0.3.248** (#275 (4); #134 (c))
- #275 (4) — A large model filling the head's card leaves its drafter room there
- #134 (c) — Trees with the drafter on the card beat the chain stream on the real link

**Closed 2026-10-21, released in v0.3.247** (#324, #325)
- #325 — A card multiplies a split's check rows and a prompt with llama.cpp's current tensor-core kernel.
- #324 — A request that finds every cold-start wait place taken is answered as the wait would answer it.

**Closed 2026-10-20, released in v0.3.246** (#255, #320, #321, #323)
- #323 — Q5_0, Q4_1 and Q5_1 run on AVX2, and the five 32-value formats share a pass over several rows.
- #320 — A node holding all but a few parts of a model fetches the rest, past the replica target, and keeps them.
- #321 — A split's saved prompt opening survives a full card and the up-front admission.
- #255 — A command run without `-d` finds the running daemon's data directory, and sends its key only to the node that
  proves it holds it.

**Closed 2026-10-19, released in v0.3.245** (#316, #304, #269, #305, #184, #179, #115 (2a), #115 (2b), #91 (2h), #285, #141, #196, #302, #163, #310; #186 decided)
- #316 — `inference.local_embedding_privacy` keeps the prompt's tokens on this computer, as it says.
- #304 — A link whose key rotation did not land keeps working.
- #269 — A node that stops no longer logs its model workers' end as a warning.
- #305 — A machine in the middle of a split passes a refusal from the machine after it on to the computer that is
  waiting.
- #184 — A chain whose last machine stops mid-reply ends in seconds, not at the step's deadline — measured, no further
  change.
- #179 — A `temperature: 0` reply on the processor is the same every time, prompt cache or not.
- #310 — LLaVA reads a picture as LLaVA does.
- #163 — The .rpm creates the user its service runs as, and does everything else the .deb's scripts do.
- #302 — A request re-planned after a failure names every computer it reached, not only the route it finished on.
- #196 — An MCP tool that ran and failed answers with a result the model reads (`isError: true`), not a protocol
  error.
- #141 — A non-streamed reply carries a reasoning model's finished scratchpad, as the stream does.
- #186 — an emptied reply stays a 200: moved to § "Decided — not doing" (Product scope).
- #285 — A tensor forward is never sent unsealed while encryption is on.
- #91 (2h) — An idle node answers about half as many routing-table lookups.
- #115 (2b) — Gemma 3 reads a picture as a whole, as llama.cpp does.
- #115 (2a) — Pictures reach the model where you put them, and Gemma 3 can read images.

**Closed 2026-10-19, released in v0.3.244** (#3 (d); #307; #295 (a), (b))
- #295 (b) — Gemma 4 E2B writes replies about half as fast again on a graphics card, E4B a fifth.
- #295 (a) — Gemma 4 E2B and E4B write replies about a third faster on a graphics card.
- #307 — Replies on a graphics card no longer stall once a conversation reaches 64 tokens, and Phi-4-mini, GLM-4 and
  Qwen 3.5 decode with fewer launches.
- #3 (d) — A split that guesses ahead is priced for the rounds it takes, not the tokens it writes.

**Closed 2026-10-18, released in v0.3.244** (#306; #3 (c); #3 (e); #3 (f); #252 (b) (2))
- #3 (c) — A conversation's next turn on the same peer is priced for what that peer already read.
- #252 (b) — A split whose peer has no room for the prompt finds out before anyone reads it.
- #3 (f) — A peer inside a chain another peer leads is priced by its own measured speed.
- #3 (e) — Two peers whose loaded ranges already form a chain are planned that chain.
- #306 — A streamed reply this computer served alone now names this computer.

**Closed 2026-10-18, released in v0.3.243** (#303; #251 (3) — #251 closed; #228 (8); #3 (b); #3 (a))
- #3 (a) — A chain run entirely on other people's computers is priced by the distance between them, not by its
  distance from you.
- #3 (b) — A long reply is no longer priced as if it were 64 tokens.
- #228 (8) — Qwen 3.5 conversations no longer re-read their whole prompt every turn.
- #303 — A split no longer waits out a deadline when a peer cannot open one piece of the prompt.
- #251 (3) — Every reply now says which computers served it, streamed or not, on every surface.

**Closed 2026-10-17, released in v0.3.242 (2026-10-18 00:27 UTC)** (#299, #91 (2c), #251 (2b))
- #251 (2b) — One request can now be kept on this computer, whatever the model's setting.
- #91 (2c) — A restart no longer puts every model manifest on gossip twice.
- #299 — One machine minting key pairs can no longer stop relaying to this node, and relayed senders never crowd out a
  connected peer.

**Closed 2026-10-16/17, released in v0.3.241 (2026-10-17)** (#265, #286, #287, #288, #289, #290, #115 (3b), #292, #115 (3c), #296, #298)
- #298 — A relayed message or tensor is taken as its sender's only when the sender signed it.
- #296 — Gemma 4's E2B and E4B are priced as a card holds them.
- #115 (3c) — Gemma 4's E2B and E4B run (text), whole on one computer.
- #115 (3b) — Gemma 4's 26B-A4B runs (text).
- #292 — Gemma 4's 26B-A4B reads a prompt with its experts in RAM twice as fast (each chunk after the first 3x), and
  its card-held experts run as one launch.
- #265 — A node holding part of a model across its graphics card and its processor no longer fails a request that
  gives it a second run of layers.
- #290 — A connection that has just died no longer reads as a peer that stopped answering.
- #287 — A prompt is no longer priced from a forward that timed a load or a round trip.
- #288 — The diagnostics no longer say "suspect that peer" for this node's own refusals.
- #289 — A long prompt is planned at its real length.
- #286 — A part fetched for one request is no longer deleted again when that request's demand fades, and a model held
  whole is no longer holed by the replica count.

**Closed 2026-10-16 by the doc sweep — shipped earlier, found still listed open** (#172)
- #172 — The greedy fallback assigner prices a long prompt.

**Closed 2026-10-15/16, released in v0.3.240 (2026-10-16)** (#276, #277, #278, #279, #115 (1), #280, #115 (3), #282 calls + channel, #283, #281 (1), #281 (2), #281 (3), #281 (4), #281 (5) — #281 closed, #284, #282 closed)
- #282 (residual) — A token the model file says is never to be sampled is never sampled.
- #284 — A plain chat reaches Qwen3, Gemma 4, Phi-3.5, Phi-4-mini, GLM-4 and TinyLlama the way llama.cpp shows it.
- #281 (5) — A long Gemma conversation is kept for the next turn again.
- #281 (4) — A computer is offered a long Gemma prompt by the memory it will really use.
- #281 (1) — A windowed layer's cache keeps its window, not the whole conversation.
- #281 (2) — A Gemma model is charged for the window its sliding layers keep, not the whole conversation.
- #281 (3) — A Gemma model is placed by the memory it will use.
- #282 (calls, channel) — Gemma 4's tool calls are tool calls.
- #283 — A conversation's earlier tool calls and their answers reach the model.
- #115 (3) — Gemma 4 runs (text, the dense 12B and 31B).
- #280 — a model file that declares YaRN context extension is served as llama.cpp serves it.
- #115 (1) — Gemma 3 runs (text).
- #279 — Gemma 2 27B's attention uses its own scale.
- #278 — Gemma 2's replies past 4,096 tokens now match llama.cpp's.
- #276 — a computer with no graphics card that holds an idle model is offered the whole of the next one.
- #277 — a computer on a metered connection no longer uploads for other computers.

**Closed 2026-10-15, released in v0.3.239 (2026-10-15 10:46 UTC)** (#275's reply-sized charge; #275 (2), judged beside the plan; #250's stale card reading; #3's cold-load share)
- #3 — a restarted node no longer prices its first cold load as a slow loader.
- #250 (report #036) — a model the card holds only part of is no longer planned here whole after another program has taken the card.
- #275 (1) — the room a split leaves for its drafter is the reply's cache, not a typical conversation's.
- #275 (2) — a drafter is judged beside the layers the plan loads here, not those loaded so far.

**Closed 2026-10-14, released in v0.3.239 (2026-10-15 10:46 UTC)** (#273, #274; #137's 8-thread half; #275's first half)
- #275 (first half) — a split of a big model guesses ahead on a node without a graphics card, where the peers offer room.
- #137 (8-thread half) — processor decode no longer slows down from 4 threads to 8.
- #273 — a split of a mixture-of-experts model guesses ahead with a held small model again, and of two copies of one
  drafter the lighter one drafts.
- #274 — a speculative check on a processor costs ~20 ms an extra position instead of ~60.

**Closed 2026-10-14, released in v0.3.238 (2026-10-14 07:31 UTC)** (#270, #271, #272)
- #270 — a computer that once held another upload of a model no longer refuses the swarm's copy of it.
- #271 — a node told to stop stops, even while its update finishes downloading.
- #272 — the dashboard asks again about cloud models the node told it to wait on.

**Closed 2026-10-14, released in v0.3.237 (2026-10-14 03:01 UTC)** (#266, #267)
- #267 — the node no longer opens a new dashboard tab every time it restarts.
- #266 — your own requests are no longer held to the memory share you give the swarm.

**Closed 2026-10-13, released in v0.3.237 (2026-10-14 03:01 UTC)** (#257, #259, #260, #262, #263, #264)
- #264 — a model split between the graphics card and the processor now counts its processor side against this
  computer's memory limit.
- #262 — a model split between the graphics card and the processor no longer refuses a long conversation the card has
  room for.
- #263 — a split whose part on this computer cannot hold a long prompt's conversation memory now says so before any
  other computer reads the prompt, and the retry does not plan the same split again.
- #259 — "Keep on this computer" no longer refuses a model this computer holds whole and runs.
- #260 — a model squeezed off the graphics card by another program moves back to the card, whole, once that program
  lets go.
- #257 — under WSL2, a long prompt after a node's first no longer waits seconds on the graphics card before it is
  read.

**Closed 2026-10-12, released in v0.3.236 (2026-10-12)** (#244, #248, #249, #253, #254; #251 (1), #251 (2) per model, #251 (4) and #252 (2) of open entries)
- #244 — a split's reply no longer pauses for seconds while the node reads the graphics card's memory.
- #248 — a model no longer loses part of its place on the graphics card just because it fills the card.
- #251 (2) — a model can now be kept on this computer.
- #253 — a Linux NVIDIA download missing NVIDIA's CUDA libraries now says so at startup and runs on the processor
- #249 — an idle model gives its graphics memory back after the idle time (5 minutes by default)
- #254 — **`--gpu-layers -1` (auto) is accepted on the command line**; it was read as an
  unknown flag `-1` (report #035).

**Closed 2026-10-11, released in v0.3.235 (2026-10-12)** (#224, #137's main half, #228 (1), (3) and (4), #138's processor decode, card and prompt steps and its Q2_K/Q3_K kernels)
- #228 (4) — Qwen 3.5 writes replies faster on a graphics card
- #228 (3) — Qwen 3.5 reads a prompt about 2.7 times faster on the processor and 5 times on the card
- #138's Q2_K/Q3_K kernels — **a Q2_K mixture-of-experts file's experts multiply several prompt
  rows per pass on the processor**, as Q4_K and Q6_K already did (each weight block unpacked once
  for four rows): on Qwen3-30B-A3B Q2_K the experts' share of a 681-token prompt is 8.0-8.2 s instead of 10.0-10.2 on the processor alone and 4.2-4.4 instead of 4.8-4.9 split 26/22 (`~/swarmllm-138/rows_chunk.sh` § 1). The reply is identical, bit for bit.
- #138 — a mixture-of-experts model reads a prompt 3.5-4.7x faster when its experts are on the processor
- #138 — a mixture-of-experts model runs its experts on the graphics card as one launch per projection
- #138 — a mixture-of-experts model decodes its processor layers' experts in one parallel region per projection
- #228 (1) — **Qwen 3.5's mixture-of-experts models run** (`qwen35moe`: Qwen3.5-35B-A3B and its
  larger siblings were refused outright). Checked against llama.cpp master on a real file, whole,
  split and on the card; the numbers are in #228's entry.
- #137 — every node at the default contribution decoded outside its own thread pool.
- #224 — a node that cannot reach HuggingFace sometimes never took the checked holders' verdict (gate step 12m's proxy
  arm failed at the .228, .231, .232 and .234 gates, on whichever binary was B, and passed every re-run)

**Closed 2026-10-09 — released in v0.3.234 (2026-10-11; v0.3.233 was built and never released)** (#69, #247, #162)
- #162 — the release gate: (a) a cloned gate lost its helpers — every gate since .227 refuses to start when a `$G/`
  helper it names is missing (exit 4), and each clone's retarget script asserts every substitution
- #247 — a node in a memory-limited container planned against the HOST's memory (opened and closed 2026-10-09, found
  while making #162 b's rig deterministic)
- #69 — panels read a failed load as "there is nothing here". The `load*` helpers in `data.js` now return the cache,
  so a failed load answers with the last good value (TanStack Query's refetch-error result) and `loadReachedDaemon`
  says it failed; the cache's one …

**Closed 2026-10-09, released in v0.3.232** (#194, #152, #245)
- #245 — GitHub moves `ubuntu-latest` to Ubuntu 26 from 2026-10-19 (notice on CI run 37914655701), under the CUDA
  repository (`ubuntu2204`'s `cuda-nvcc-12-8`) and the system packages CI installs
- #152 — the continuous guess-check stream (on by default since v0.3.216) ran only where the peer held the model's
  LAST layers: 4 of 78 node-model holdings on 2026-10-01
- #194 — an agent-sized prompt filled an 8 GB card with conversation memory: a card kept the KV cache as f32 plus an
  f16 flash mirror, 6 bytes an element against llama.cpp's 2, and a node with `inference.max_seq_len_override` set
  (the README's advice to agent users) …

**Closed 2026-10-08, released in v0.3.231 (2026-10-08)** (#233, #234, #235, #236, #238, #239, #240, #242, #243)
- #243 — on a narrow screen the chat's model picker kept naming the last model picked after a switch to an older chat,
  while the chat's own model answered (report #007, a tester at 590 px)
- #242 — choosing "Unlimited" for model sharing stored a 1 Mbps cap (report #006, a tester)
- #233 — guess-and-check across a split on one card had read slower since v0.3.226 (bisected: .224 fast, .226 slow,
  one boot)
- #236 — a streamed reply whose machine refused, restarted or went silent mid-reply ended with an error after part of
  it was shown (report #005)
- #238 — a node serving a segment learned that the reply had ended only from its own timers (#235 bounded that)
- #240 — a worker split across the card and the processor was charged nothing against the card budget, so its card
  share read as another program's memory: a configured `max_gpu_vram_mb` was overrun by that share (a 14B split took
  5,782 MB against a 5,000 MB cap, found …
- #239 — a node behind a router that refused its UPnP mapping said nothing, asked again without pause for its whole
  life, and a node that stopped kept its ports on the router for up to an hour (a tester's two nodes behind one
  router, 2026-10-08)
- #234 — a node holding PART of a model was planned ranges its worker could not grow into, and the re-plan repeated
  them (a tester's report, v0.3.229: an RTX 3060 holding 28 of a 30B's 34 parts, refused layers 19..27 and 43..48 —
  "another holder will have to take that …
- #235 — a live reply was refused for conversations that had ended (report #005: 330 MB of a 469 MB budget, 71 s into
  a reply, on a peer serving a 30B)

**Closed 2026-10-07, released in v0.3.230 (2026-10-07)** (#229, #230, #231)
- #231 — a model its holders cannot run was never fetched by a machine that could (the report behind #230: the 9B's
  one holder capped below it, three graphics cards with room holding none of it)
- #230 — a peer was handed a model it could never hold (a tester's report, v0.3.229): a whole Qwen 3.5 9B (6688 MB at
  its admission) to a 6 GB peer capped at 5200 MB, refused 8.8 s later from another continent; 46 of a 30B's 48 layers
  to a 16 GB machine, refused after …
- #229 — a request forwarded to a pool member over HTTP was cut off mid-reply at its first-token budget: reqwest
  0.12's REQUEST timeout runs until the body has finished

**Closed 2026-10-06, released in v0.3.229 (2026-10-07)** (#117, #225, #226)
- #117 — Qwen 3.5 (dense) was refused; it runs now
- #225 — a graphics card advertised about half the speed it decodes at
- #226 — every contribution counter restarted with the daemon, so an operator could not tell whether their node had
  ever served anyone (a tester's node: `99.3 ms per layer served` → `(no segments served yet)` after an update)

**Closed 2026-10-06, released in v0.3.228 (2026-10-06)** (#222, #223) (`docs/invariants/memory.md` § "`AutoShardManager::would_shed_copy` is the ONE answer")
- #222 — A node near its storage limit deleted parts and fetched the same parts back, for ever (a second way in
  fixed in v0.3.229).
- #223 — a node with no region forgot its own demand every ten minutes

**Closed 2026-10-05, released in v0.3.226 (2026-10-05)** (#221) (`docs/invariants/inference.md` § "A graph pays only when it is updated")
- #221 — a speculative check's CUDA graph could never be updated in place: candle-flash-attn zero-filled its
  `softmax_lse` scratch with `alloc_zeros` inside the captured step, and the driver refuses to update ANY graph whose
  memset targets memory the graph allocates — …

**Closed 2026-10-04, released in v0.3.225 (2026-10-05)** (#150, #153, #214, #218, #219, #165, #189) (`docs/invariants/scheduling.md` §
"A holder's refusal is reported as what it was")
- #153 — on Windows a model worker that outlived its daemon held the node's QUIC port, so the next start failed
- #150 — the daemon's worker reader decoded a message's header before reading its payload, so one message from a NEWER
  worker (an update the daemon has not restarted into spawns workers from the new binary, gotcha #188) misaligned the
  stream and evicted the worker on …
- #214 — Qwen2.5-Coder-7B (Qwen's official upload) answered a tool request as the text `<{{"name": "get_time",
  "arguments": {"zone": "UTC"}}}}`, no `tool_calls`
- #189 — `/v1/models` reported `max_model_len: null` for every model this node holds none of (no header to read), so
  OpenClaw assumed 128k and its agent turns were refused
- #165 — the notice saying what prompt privacy costs never fired where the priced search decides (parallax on, more
  than one candidate — the default): `report_privacy_cost` sat on the gate's path only, so GLM-4-9B ran a five-segment
  boomerang at 95 s for 48 tokens …
- #219 — a processor-only peer offered room it then refused: `9594e1ff` offered every TinyLlama layer and refused a
  43-token prompt, "0 MB available for conversations". The offer (`live_headroom_mb`, 70 % of available memory) and
  the worker's admission (available less …
- #218 — a request every holder turned down was reported as "No reachable node holds layers X-Y of … the peer that
  held that piece has gone", or as "Insufficient network capacity": the re-plan, with the refusing holders barred,
  described its own search, not the refusal

**Closed 2026-10-03, after v0.3.223** (`docs/invariants/network.md` § "One upload per model id,
on every node", paragraph "A node with no origin to ask is healed by the holders that checked theirs")
- #160 — a node that could not reach HuggingFace never judged or replaced its copy: `9594e1ff` replaced no part on
  .221, .222 or .223 while every other peer's heal acted within the hour (its owner could not be asked; every branch
  that fits is closed)
- #216 — a part the heal deleted right after a restart waited for the auto-manage loop's per-node phase offset (up to
  300 s; 4.5 min measured on the Windows rig) before it was fetched again
- #215 — `/api/admin/models` named no peer behind `peers_other_build`: it now lists them as `peers_other_build_nodes`
  (node ids, sorted), and the count is that list's length (`ModelPeerCounts`), so the two cannot disagree

**Closed 2026-10-03, after v0.3.222** (`docs/invariants/network.md` § "One upload per model id,
on every node", paragraph "A node vouches only for bytes that are the swarm's upload"; gotcha #782)
- #164 — `.deb` installs made 2026-07-28 → 2026-10-02 with batching off: the template was fixed for new installs
  (`aa1f75c8`) and the release note shipped with v0.3.222; the project's Proxmox node had no `max_batch_size = 1` line
  at the .222 and .223 deploys
- #157 — a node holding another upload no longer stages the canonical copy from HuggingFace beside the old one: parts
  that are not the upload's bytes are DELETED and the upload's parts covering the same layers re-fetched through the
  repair queue — from peers when the …

**Closed 2026-10-03** (next release after v0.3.221; history in the archive's § "Closed after 2026-10-02")
- #156 — a node computing with a header that describes another upload than its parts: the shard loader now compares
  every tensor-table entry with the header (name, offset, size) and refuses the load as `MixedModelCopy` …
- #158 — a peer's manifest of another build replacing the one a running download fetches
  against: refused while `model_download_under_way` (`SharedState::judge_peer_manifest`, the
  dispatcher's one decision for a peer's manifest).
- #213 — one model whose switch to the canonical upload could not go ahead blocked every model after it, on every
  pass, for ever (the turn was taken before the attempt) and was retried against HuggingFace every 2 minutes

**Closed during the 2026-10-02 rebuild** (no longer open, though the archive still lists them so)
- #11 — the KV store's "wandering" `allocated_bytes` was a store-wide figure read as one
  request's; the refusal now prints `live_bytes` / `external_bytes` / `entries`. Reopen on a
  refusal with `live_entries=1` and a total above that request's cache.
- #12 — `r134_receiver_applies_diff_and_advances_generation` load-sensitivity: not reproduced in
  48 runs at load 15.95; the `try_recv` hypothesis disproved.
- #113 — a result lost in transit is resent (`RESULT_STEP`, released v0.3.207; the .219 gate's
  three arms pass). One rig observation under `SWARMLLM_FAULT_RESULT=duplicate` (92 copies sent,
  20 logged, at INFO, which is lossy) stays unexplained, with no user impact.
- #139 — merged into #10. · #140 — merged into #162: the standby loss was the shared-RAM rig, and
  guessing ahead has been on by default since v0.3.213. · #146, #147, #148 — their shipped halves
  are in v0.3.213; the entries above are the residuals.
- "A computed segment result never reaches the coordinator" (2026-08-04) — not reproduced in two
  months; the one-way-dead-connection family it most likely belongs to (gotcha #353) received
  the `connection_rank` tie-break and the ACK fast-fail. Reopen with a log naming the pair.

**Shipped** (date of the fix; the version is in CHANGELOG)
- #2 peer ranking sees loss and bandwidth (goodput; v0.3.164, verified in a shaped lab) ·
  #5 the chat-template renderer is minijinja + pycompat (2026-09-10) · #29 split points honour
  what a peer can LOAD (2026-09-09) · #31 Qwen3 requests reached the model without the question
  (2026-09-10) · #33 a context that does not fit is shrunk, not refused (2026-09-10) · #34
  `release_escrow` after a failed persist (2026-09-10) · #35 a model's own tool framing is
  rendered (2026-09-10) · #37 a stray `<think>` in a tool reply (2026-09-10) · #38 a model's
  declared EOS was not its turn end (2026-09-11; #39 the same cause, recorded twice) · #40 Phi-4's
  native tool format (2026-09-11) · #41 a template reading tools per message (2026-09-11) · #42 a
  fenced tool call followed by prose (2026-09-11) · #43 partial-RoPE models (2026-09-11) · #44 a
  template refusing a system role (2026-09-11) · #45 streams stopping at 65 tokens (2026-09-11) ·
  #46 tool schemas alphabetised (2026-09-12) · #47 `tojson` HTML-escaping (2026-09-11) · #48 the
  cloud routing catalog rebuilt only by the admin page (2026-09-11).
- #50 a warm peer's capacity bound (2026-09-11) · #51 a second download of a part already on
  its way (2026-09-11) · #52 a peer reconnecting mid-request became undecryptable (2026-09-12) ·
  #53 a finished conversation's memory never released (2026-09-12) · #54 a request routed back
  here skipped the prefix cache (2026-09-12) · #55 (two entries) the card budget charged by
  metadata (2026-09-19) and Stop belonging to the page (2026-09-12) · #56 (two entries) Docker
  on Windows bound to loopback (2026-09-17) and the macOS memory bar (2026-09-12) · #57
  `max_bandwidth_mbps` and the traffic figure (2026-09-12) · #58 the traffic figure in every
  status payload (2026-09-12) · #59 the traffic-metric rename warning (2026-09-13) · #60 a peer's
  gossip could delete a correct part (2026-09-13) · #63 the activity ticker in the model card
  (2026-09-13) · #64 a scratchpad streamed after leading whitespace (2026-09-13) · #65 one word
  each for "part" and "computer" (2026-09-14) · #68 a settings save discarded hand edits
  (2026-09-14).
- The 2026-09-14 audit round: #70 a size read as zero on a failed stat · #71 undatable parts
  lost prune protection · #72 the tensor-parallel trailer unauthenticated · #73 "used recently"
  read a signal local requests never write · #74 the rebalancer counted unusable holders · #75
  Settings overwrote the config on a failed load · #76 unsaved settings reverted after 30 s ·
  #77 five writes announcing success on refusal · #78 the "Key source" select deleted by
  translation · #79 "also on N other computers" dropped from a finished download · #80 the
  scratchpad streamed when no tools were requested · #81 iOS scrolling the whole page.
- #83 a model card counted holders that could never send the file · #84 the activity list
  flooded by announcements (both 2026-09-14) · #85 a pipeline's context-window 400 discarded the
  reply (2026-09-19) · #86 "no route" answered 500 (2026-09-19; its premises were wrong — read
  the archive row) · #87 routing previews logged at INFO (2026-09-18) · #88 partial-reply salvage
  on distributed paths (2026-09-18) · #89 a dead graphics stack still advertised (2026-09-19).
- #92 a decrypt failure ended the request (2026-09-24) · #93 a worker retired on every token
  under card pressure (v0.3.201) · #94 the hedged verify step, removed (v0.3.204) · #95 a second
  split request failed for memory · #96 GLM-4/Llama-4/DeepSeek-2 RoPE layout · #97 prompts
  mis-tokenized for four families · #98 an uncompressed peer reply treated as broken · #99 a
  layer COUNT credited where ranges are keyed · #100 our system prompt replaced the template's ·
  #101 the Private Mode LAN switch needed a restart · #102 replies without a route · #103 a
  leading space from SentencePiece models (all v0.3.204) · #104 a first request planned onto a
  refusing card (v0.3.207) · #105 an undecryptable stream forward dropped silently (v0.3.205) ·
  #106 a remote sampling segment ignored the caller's sampling (v0.3.206) · #107 a CLI/env
  override dropped by a settings save (v0.3.205) · #108 shard hashing and manifest writes on
  the event loop (v0.3.206).
- #110 a LoRA request answered by the base model · #111 a peer serving a shorter context sank
  the request · #112 quinn-proto's "too many gaps" regression (all v0.3.206) · #119 CPU prompt
  reading level with llama.cpp (v0.3.208-.209; decode residual under § "Decided") · #120 the
  first `auto` request after a restart · #121 a second long prompt refused on a card with room ·
  #124 Llama 3.x `rope_freqs.weight` never read (v0.3.208-.209).
- #125 a worker that could not grow · #126 a whole-model peer run as an n-gram loop · #127 our
  own card priced from a cold load · #128 the hand-off ignored the request's privacy override ·
  #131 the stream map keyed by request alone (all 2026-09-27) · #130 the stream's speed gap —
  obsolete since V1Lazy (#136) · #135 card/processor split under concurrency (v0.3.211) · #136
  the protocol negotiation round trip (v0.3.211) · #143 the delegated split, a requester holding
  nothing no longer pays its distance per token (v0.3.219-.221) · #151 one upload per model id
  (v0.3.221; follow-ups #156-#160).
