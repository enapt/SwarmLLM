# Using a person's computers on one network by speed, not by nearness

**Status: phase 1 SHIPPED in v0.3.335 (2026-12-07); phases 2-7 design.** Tracked as `docs/FUTURE_WORK.md` #560 (which parts nearby computers keep)
and #548 (tensor parallelism on a LAN). Settled by a design round, an adversarial review and a response (§ 9 says what
each changed). **(est.)** marks an estimate; every other figure was measured or read from code or `node.log`.

## 1. The requirement

The user, 2026-12-07: *"if a user has nodes within a LAN it should utilize them based on speed vs using wan devices.
or it should intelligently split between"* — and — *"remember we plan to scale up, users may have multiple nodes on
lan to utilize"*.

So a computer on the same network is used exactly when it makes the reply faster, never merely for being near, and a
model may be split between nearby and far computers. It has to hold for a person with several computers at home (a
gaming PC with a card, a laptop with a card, a home server) and for many such people. The standing rules bound it:
cards first and the processor only as fallback; spread the load (no design leans on one computer as N grows); no
design needs anyone to hold a whole model; every speed-up reaches processor nodes and Macs.

## 2. What happens today

**Requests already go by speed.** `parallax::route_over` prices each candidate chain per request — per-visit cost,
per-layer speed (measured, else gossiped, else stated), round trip (`PeerInfo::round_trip_ms`). A computer on the
LAN gets no special treatment: it simply has a small round trip, and a chain may mix nearby and far computers.

**Which parts nearby computers KEEP does not.** `compute_near_chain` (`auto_manage/coverage/near_chain.rs`):

- plans `Reach::Near` (every computer this one measured within `NEAR_RTT_MS` = 30 ms) FIRST and takes any chain
  those computers can carry; `Reach::Far` is tried only when they cannot, or one computer runs the model whole;
- the two are never priced against each other;
- every near hop costs a flat `NEAR_HOP_MS` = 30 ms, the first one included, with no hop back — while a far hop costs
  half the coordinate round trip plus the hop back to the head: unlike shapes, not just unlike numbers;
- speeds are the computers' STATED figures (`Devices::of`); "near" is a star around the computer planning.

**Tensor parallelism on a LAN** (`detect_tp_groups`) is opt-in (`inference.tensor_parallel = false`), never measured,
formed after the route is priced (it never enters the price), and costs two request-response exchanges a layer of
raw f32 under zstd plus a `LayerForward` to every member each half-layer.

**What this laptop and its home server actually did** (`node.log`, 884 placement plans 11-07 → 12-06):

| | figure |
|---|---|
| plans | 849 `reach=Far`, 35 `reach=Near` (every near one this laptop `225e6fe7` + the home server `96842635`) |
| AU's 3060 (12-06 planner line) | holds Qwen3-14B whole (`card=40` of 40, all 40 held) and Gemma 4 12B whole (`card=48`) — so the far pass returns "a card holds it whole" and plans nothing |
| Qwen3-14B near plans | 417-421 ms a token, 40-48 layers on processors — the episodes with the laptop's card counted out |
| Gemma 4 12B near plans | 110-149 ms a token, 1-9 processor layers |
| the live exposure | the 27B: the pair can carry 63 of its 64 layers. One more layer of room on the home server and today's code fetches a ~588 ms near chain against the 221 ms far plan (est., stated speeds) |

Distances: ping 0.445 ms minimum / 0.59 average to the home server; the node records it as 1 ms (an integer); the
network coordinates predict 3.8 ms — about 4× too high for a LAN pair.

## 3. What is decided

### 3.1 Cards decide what is kept, demand sizes it, price only shapes the chain

A static price per token ranks routes almost in reverse of what was measured. Qwen3-14B's far split prices 172 ms
and writes 17-19 ms (52-58 code tok/s, the drafter's tree flowing from the far end, #411). The laptop alone prices
169 ms and measures 61 ms. A placement decided by that price would be decided wrongly. So placement does not take a
price argmin across routes until a yield prior per route shape exists (phase 3). Which route a REQUEST takes stays
with the router, which already prices passes, rounds and measured yields.

### 3.2 Never decline a nearby card layer; a nearby processor layer only fills a card shortfall

- A nearby computer's **card** layers are never declined. Card ranges (#506/#537) keep them.
- A nearby **processor** layer is fetched only where the card copies of that layer in scope fall short of
  `shed_target_replicas`, the demand-driven replica target prune already sheds against. Card copies count whether
  held or planned in card ranges, near cards included. This is the `shortfall` card ranges already rank by.

This rule is "cards first, processor only as fallback", written per layer. It is also the spreading rule: a lone far
3060 counts as one copy, so where demand asks for two, a person's own computers keep their fallback instead of every
group leaning on one far card.

When a near chain is declined, `compute_near_chain` returns `None`. Card ranges and carrying then act again; today a
planned chain stands them down.

### 3.3 A nearby hop costs what it measures

- Near chains are priced in the same shape as far ones: a ring led by its head, the head's own segment free, the
  closing hop counted.
- A near hop is the computer's own measured windowed-minimum round trip, rounded up to 1 ms, plus a 5 ms visit bound.
  The bound is stated and pessimistic until K3 measures the visit cost.
- Far hops are unchanged: the 849 far plans and their tests do not move.
- Coordinates are never used for a near pair (~4× high here).

### 3.4 Among processor-bearing chains, the faster wins, by a margin

When cards fall short and both a near and a far chain with processor layers could fill the gap, keeping today's
near-first order would still prefer nearness. In that case the cheaper chain wins:

- The comparison uses only the cost the chains do NOT share. A margin on a total that includes a shared 130 ms hop can
  never trip (#318, `MOVE_AT_MOST`'s comment).
- The margin is 2× until K3 settles stated processor speeds against measured ones. They disagree by up to 1.66× today:
  5.9 ms a 14B layer inferred from a measured 7B, against the 8.5-9.9 ms stated. After K3 the margin is 4/3.

### 3.5 No agreement protocol

Each computer plans over its own measured-near set. It publishes nothing new, so this also works in private mode,
where pair minima for pool and LAN peers are deliberately not published (`published_rtt_minima`). Plans converge
through holdings:

- fetches in flight count as held;
- a wrong fetch is bounded by one ceiling ("both settle on what is then held", `near_chain.rs:76-81`);
- ties are broken by rendezvous.

A person's own computers measure one another ~1 ms apart, so they see the same near set and plan alike.

### 3.6 Damping and visibility

- **Damping:** a changed verdict — which plan is adopted: the near chain, the far chain, or the cards and carrying,
  never only whether the near chain gave way (pre-release review, 2026-12-07) — holds 30 minutes before the first fetch, and the last two
  passes must have read the same one (#688: after a hold of mixed readings, one pass's chose); far card copies seen within 6 hours
  still count. A far card that blinks off for an hour starts no downloads; one that comes back finds nothing to undo.
- **Visibility:** one info-level `DIAG:` line per verdict change gives:
  - the four prices: near chain, far chain, a card holding the model whole, one computer running it alone;
  - card copies against the target per layer range;
  - the winner and the reason.

  The admin route preview shows the same, so "why isn't my other computer used?" has an answer.

## 4. Worked cases (stated speeds from the 12-06 planner lines; est.)

| Who | Model | Today | After phase 1 |
|---|---|---|---|
| this laptop + home server | Qwen3-14B, normal state | far pass: AU's card holds it whole; no near chain | unchanged; the laptop keeps its 25-layer card run |
| " | Qwen3-14B, laptop's card counted out | 417-421 ms near processor chain | near processor layers only where card copies fall short of the target; against a far processor chain by § 3.4 |
| " | Gemma 4 12B | near chain, 1-9 processor layers | laptop keeps its 37-of-48 card run; the home server's processor layers only for a card shortfall |
| " | 27B | one layer of room from a ~588 ms near chain | layers AU's card covers are never fetched to a processor here; the rest by shortfall |
| gaming PC (12 GB card) + card laptop + home server | 14B | — | the PC's card holds it whole (est.); the laptop keeps its card run; the server fetches nothing |
| " | 27B | — | cards cover PC 26 + laptop 22 = 48 layers; 16 left (est.) |

For that last row, the 16 remaining layers can go two ways:

- **Processor fallback on the server:** ~253 ms a token (est.), 77% of it on the server.
- **A far card covers them:** card ranges put AU's 3060 on layers 48-64, giving an all-card chain whose far end lets
  the drafter's tree flow (#411).

With a third card on the LAN, the same 27B runs at ~74 ms (est.), hops 22% of it. A person who adds cards at home
gets all-card chains at ~1 ms a hop. That growth is what the measured near hop (§ 3.3) prices correctly, and the flat
30 ms does not.

## 5. Tensor parallelism on a LAN — decided only as far as a kill bench

- **Where:** processor layers only. Halving a 14B card layer's feed-forward block saves ≤ 0.33 ms (est.), below any
  LAN exchange. It is also limited to the owner's own SPILL layers, the ones its card cannot hold. TP over a
  processor-only model needs the owner to hold every layer, which is a whole copy, and that is ruled out.
- **Form:** split the feed-forward block only (Megatron-LM's column-then-row MLP split): one exchange a layer.
  - The owner keeps attention and the KV cache. It ships the normed rows (~10 KB a token for a hidden size of 5,120
    in f16) and adds back the helper's partial (~10 KB).
  - The helper holds no request state, so a silent helper costs one layer, which the owner recomputes, never the
    reply.
- **Break-even, with the owner working while the frame is in flight:**
  - Notation: `f` is the feed-forward share of a layer (0.81 for Qwen3-14B), `t` is one layer on the processor,
    and `s` is one exchange end to end.
  - The owner takes `½ + s/(2ft)` of the rows, so the block costs `(ft + s)/2` and saves `(ft − s)/2`. It pays only
    while `s < ft`.
  - A helper is admitted while `s ≤ 0.4·ft`, keeping ≥ 60% of the ideal saving: 1.9 ms at t = 5.9 ms, 3.2 ms at 9.8.
- **Predicted (est.):** a processor-only 14B goes from 236 to ~160 ms a token at s = 1 ms (392 → 253 at stated
  speeds). That is under 7 tok/s either way, +20-35% on a processor share. The levers that reach 20-30 tok/s are
  elsewhere: more cards (all-card chains) and the flow (#558's processor mixture-of-experts ring was killed 2026-12-10:
  its flow lost to the plain split on two processors).
- **The helper's parts:**
  - Range requests already exist (`ShardRequest::chunk_offset`). Gate/up halves are contiguous; down's column half
    is 5,120 strided ranges of ~4.9 KB a layer.
  - Verifying a slice does not exist yet. A holder is recorded only after the whole part's BLAKE3 passes, so a slice
    needs BLAKE3 tree proofs (a bao outboard, as iroh-blobs does).
  - The size is at the edge: 15 spilled 14B layers need 1.3-1.7 GB of slices, against the home server's 1.8 GB free.
- **The exchange:** never `pipeline_stream` (off by default since it hung, #133). The bench times today's
  request-response echo as one arm; the frame format is scaled f16 against Q8_0 against f32.
- **The kill bench (half a day, no wire change):**
  - On this laptop (`prefill_bench`/`attn_bench`), time a one-row 14B layer with the feed-forward block over the
    owner's fraction, at 512 and 4K depth.
  - Run the same slice on the home server inside its memory budget.
  - Measure `ping -s 10240` both ways and an echo over today's request-response.
  - **Kill if** the ceiling is under 15% at 4K, or the slices do not fit.

## 6. Owners and strangers (phase 5 — security review before building)

- **"My own computers"** is a pool flag that reuses pool invites and `JoinResend`.
  - LAN discovery only *delivers* the offer. It is accepted with a fresh one-time code under a PAKE (SPAKE2, as Magic
    Wormhole; HomeKit setup codes work the same way): one online guess, nothing offline to grind.
  - Rejected: a 6-digit code derived from static node keys. A stranger on the LAN can generate ~10⁶ keys until both
    screens show the same number.
- **An explicit own-request mark** `LayerForward::owners_own: bool` (`#[serde(default)]`):
  - It is set only by a coordinator whose own `Requester` is `Owner`.
  - It is honoured only where `asked_by_itself` names that coordinator AND the coordinator is in the receiver's
    own-computers pool.
  - Asking only "is the sender mine?" would be a confused deputy: a stranger's request relayed through the laptop
    would run as the owner's work on the home server. Today `Requester::from_peer` always returns `Swarm`, so the
    owner's second computer treats the owner as a stranger.
- **`private_mode_allow_lan` keeps its default.** The config file stores only non-default values, so flipping it
  would strip every existing private-mode user of their LAN computers on upgrade.
- **Strangers on one LAN** (an office, a dorm) are planned and routed by price like any peer. They are never tensor-
  parallel helpers, never the owner, and never get dashboard trust.

## 7. Phases

| # | Ships | Measures | Stop line |
|---|---|---|---|
| 1 | §§ 3.2-3.6 in `compute_near_chain` / `plan_over`, as listed below the table. No wire change; routing untouched. | K1 (§ 8), then the field verdicts: a build of main as the live node the day it lands, then one release cycle (~12 h) | a nearby processor fetch where card copies meet the target, or a flap inside the hold |
| 2 | rigs only | K3 + K2 | a stated speed > 25% off: fix its source first |
| 3 | yield priors per route shape from K2, replaced by measured yields where they exist; a prompt term at a stated length; then the cross-route comparison on non-shared cost | a day of verdicts against routed measured speed | a choice contradicted > 2× by routed measured speed |
| 4 | the TP kill bench (§ 5) | the bench's own figures | ceiling < 15% at 4K, or slices do not fit: TP closes |
| 5 | own computers + `owners_own` (§ 6), i18n in all 21 locales | two fresh installs paired by a non-engineer; a relayed stranger forward runs as `Swarm` | any `Owner` granted without `asked_by_itself` + pool membership |
| 6 | only if 4 passed: bao-verified slice fetch, the feed-forward slice server in the worker pool, the water-filled split | K5 (A/B on and off, quality against llama.cpp), K6 (kill the helper mid-reply) | < +15%, or a reply fails for a helper |
| 7 | a drafter bench on a second LAN card; ~~#558's ring over a measured-near processor group~~ (killed 2026-12-10) | per their plans | per their plans |

Phase 1 ships (built 12-07 — two changes from this table: a pair nobody published is priced at the triangle bound through
this computer, which private mode needs since it publishes no pair minima, and a plan only WEIGHED touches no machine's
lease, so a far machine never asked to fetch is never passed over; the admin preview is not built — no placement
preview endpoint exists yet):
- all four planner outcomes priced and logged;
- measured ring hops for near chains;
- the per-layer card shortfall rule;
- a declined chain returning `None`;
- the 30-minute hold;
- the `DIAG:` line and the admin preview;
- an A/B switch, `SWARMLLM_NEAR_VS_FAR=0`.

Sites with a published membership come back only if a simulation of dense neighbourhoods (K8) shows holdings failing
to converge, and only after the security review (§ 9).

## 8. Kill tests and guards

Every field run is driven from this node with `swarm_route`, min-of-N on an idle box, A/B inside one binary, replies
scored against llama.cpp, and asserts the mechanism (the `DIAG:` verdict line) as well as the outcome.

- **K1** — unit tests fed the 12-06 planner lines verbatim, each red with its rule off:
  - the card-counted-out 14B plans no nearby processor chain where card copies meet the target;
  - a 27B with the home server at ceiling 15 plans no nearby processor chain over layers cards cover to the target;
  - Gemma 4 12B keeps the laptop's card run;
  - a far processor chain under half the near one's non-shared cost wins.
  - (12-22, #667) a far chain with fewer layers on processors wins at three quarters.
- **K2** — Qwen3-14B three ways (laptop + AU cards flowing; laptop card + home server processor; laptop alone). 5 code
  and 5 prose prompts, min-of-3.
- **K3** — per-layer processor times for a 14B and a 27B on both computers, at the production thread count and at
  512 and 4K depth; the feed-forward share by time; the LAN visit cost from forced splits of 4/8/16 layers, reported
  as `fixed − latency_ms` with its ±1 ms resolution.
  - **First reading, from the field (12-07)** — no rig: the coordinator's hop reports against the planner's priced
    speeds (`examples/hop_speeds_vs_stated.py`). Proxmox's processor holds its stated speed (0.97-1.06 on the 27B and
    70B); the LAN hop's held fixed cost is ~0-2 ms there. This laptop's processor states ~4.6 tok/s (7B) and decodes
    8.0, so the two LAN processors are priced equal where one is 1.7× the other; the Mac carries ~22-25 ms a visit
    (FUTURE_WORK #561); cards state 1.7-3× slow on large layers (a step's fixed submissions are spread over a 7B's
    small layers, #493's card half). **The stop line holds: no single processor constant fits** — the source fix is
    a probe that times the decode kernel (#493), checked on this laptop and Proxmox, before phase 3 or the 4/3 margin.
    Still to measure by rig: 512 vs 4K depth, the feed-forward share, the coordinator's own side of a visit.
  - **The laptop's 1.7× was mostly a stale figure (12-07, idle, live node stopped)**: a card node never re-measured
    its processor, so it kept the ~27 GB/s boot reading against 37.5 on the idle machine — fixed (card nodes
    re-measure). What remains is 1.25× (states 6.4, decodes 8.02): decode/probe 0.94 here, 0.78 on Proxmox. The
    kernel-timed probe narrows it: Proxmox reads 23.8 GB/s (the sum 31.6) against ~19.5-21.4 decoded, so the
    decode is 0.85 (here) and 0.82-0.90 (there) of the kernel figure; shipped with the processor efficiency at
    0.80, both machines now stated ~0.91-0.94 of what they decode (FUTURE_WORK #493, closed). Cards stay off by
    model and machine, 0.33-2.34 (#563).
- **K8** (only if needed) — `placement_sim.py` with dense neighbourhoods, a laptop asleep 16 h a day, and a computer up
  3 h every 3 days.

## 9. What the discussion changed

1. **Draft:**
   - Proposed "sites" (≤ 8 computers all within 10 ms, agreed by a published id) as the unit.
   - Proposed one static price argmin across near and far with a 3/4 hysteresis.
   - Rebuilt LAN tensor parallelism.
   - Pairing by a code derived from both node keys.
   - Predicted the 14B moving from the 417 ms processor pair to the laptop card + AU card chain.
2. **Review:**
   - The headline case did not exist: AU's card holds the 14B whole, so no far chain is planned.
   - The static price mis-ranks routes, and there was no capacity term.
   - Sites diverge in dense neighbourhoods, cannot form in private mode, and would republish co-location at 100 µs,
     reversing the 12-06 security ruling that rounds pair minima to 5 ms.
   - TP needs a whole copy on the owner and more memory than the home server has, and its break-even was mis-derived.
   - Pairing as drafted is grindable and a confused deputy.
   - Phase 1 bundled five changes, routing among them.
3. **Response:**
   - Conceded nearly all of it.
   - Contested dividing a far holder's price by `region_demand`: it is filed under the SERVING computer's country and
     counts only work done for peers, so it is not a per-holder load. `shed_target_replicas` is used instead.
   - Contested the review's own phase 1 ("drop a near chain at 4/3 of the best alternative"), which is still a static
     argmin. Cards and capacity decide instead.
4. **Settled here:** the response left today's near-first order standing where only processor-bearing chains compete.
   § 3.4 replaces it with the cheaper chain on non-shared cost, by a 2× margin until K3. Otherwise phase 1 would still
   prefer nearness in exactly the case the user named.

## 10. Prior art — what each decision took

- **prima.cpp** (arXiv 2504.08791; home clusters on Wi-Fi):
  - prices each device's link and drops a device that costs more than it saves. Dropping a GTX 1080 Ti took a
    10-device pool from 156 to 146 ms a token;
  - found that link latency, not bandwidth, bounds a home cluster.

  Taken: hops at their measured cost; a computer is used only where it pays.
- **Petals** (`client/routing/sequence_manager.py`, `server/block_selection.py`): a hop costs rtt/2, and a server
  moves only past a 0.75 quality margin. Taken: the ring hop shape and margins on moves.
- **Parallax** (arXiv 2509.26182): allocate first, then a shortest path per request. Taken: placement and routing stay
  separate jobs, with routing deciding speed per request.
- **Helix** (ASPLOS 2025): exact max-flow placement takes hours past ~40 nodes. Taken: greedy, incremental placement
  that converges through holdings.
- **HexGen** keeps tensor parallelism off slow links. **exo** got slower going from 2 to 4 members over TCP.
  **distributed-llama** is sub-linear: 16.9 → 24.5 → 34.6 tok/s at 1/2/4 nodes on 10GbE, about 0.2 ms an exchange.
  Taken: TP on a LAN only, 2 members first, admitted by measurement.
- **Megatron-LM**: a column-then-row MLP split needs one all-reduce. Taken: feed-forward-only TP.
- **Galaxy / Jupiter** (edge LANs): reading a prompt is bandwidth-bound and is pipelined in chunks. Taken: TP for
  decode first, with a prompt rule by measured goodput later.
- **Magic Wormhole** (SPAKE2) and **HomeKit** setup codes: a short code that admits one online guess. Taken: pairing.
- **iroh-blobs / bao**: verified ranges of a BLAKE3 blob. Taken: slice fetch for a helper.
- **SWARM parallelism / Yuan et al.**: group computers into sites, then order stages across sites. Kept for later,
  only if K8 shows a need.

## 11. Open

- The LAN visit cost, and stated against measured processor speeds — both K3.
- The yield of an all-card chain on a LAN, which has never been measured. A drafter's tree needs a far end ≥ 110 ms
  (`dsd_tree.rs`), so two cards at home get the chain stream, not the flow.
- The prompt term: a processor in a chain is felt first as the wait before the first word.
- Tensor parallelism for mixture-of-experts layers, and for the Apple M4. The M4 states the fastest processor in the
  fleet, 3.2 ms a 14B layer, and has no NEON slice kernel planned.
