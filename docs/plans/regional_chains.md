# Regional chains: placing a model so a chain exists within the region that runs it

**Status: design, 2026-12-03 — NOT built.** The follow-on to `docs/FUTURE_WORK.md` #540 (whose first fix was killed
by the probe below) and #170's "Seen again 2026-12-02". Every figure in § 2 is a PRICE from the chain planner, not a
measurement; the 20-30 tokens a second a split needs is NOT claimed for the fleet it was worked on. The probe
(`probe_540_the_30b_fleet`, a test on a local branch not yet in the repo) feeds the real `plan_chain` the 12-02
Qwen3-30B-A3B fleet from the chain pass's debug line; § 5's first kill step brings it in. File:line citations are
against main at `aeb6ba361` and drift (gotcha #645).

## 0. What the code does today (the claims everything below rests on)

- **Card ranges have no distance term.** `compute_card_ranges` weighs every machine in `machines_in_scope()`
  (card_ranges.rs:817 → coverage.rs:432-445: this node plus every connected machine in scope). `plan_card_ranges`
  ranks a window by its `shortfall` against one global `copies` (card_ranges.rs:307-315, 509-533), then by held
  layers, the processor runs around it, width and start. It never reads a coordinate, a round trip or a region.
  `copies` is `shed_target_replicas`, which is global (card_ranges.rs:883-885 → scoring.rs:1128-1204).
- **Card ranges stand down when a chain is planned.** card_ranges.rs:758 calls `chain_planned_for` (near_chain.rs:1448).
  For the 30B no chain was planned, because `plan_over`'s Far pass returned `OneRunsItWhole` for Australia alone
  (near_chain.rs:1298-1311, `disk_bytes: u64::MAX`), and `compute_near_chain` maps that to `None`
  (near_chain.rs:1236-1240). That is #540.
- **Near is per observer, Far is everything.** `chain_machines` builds Near from `near_peers()`: the measured
  windowed-minimum round trip, at most `NEAR_RTT_MS` = 30 ms (near_chain.rs:103, 940-971). Far is
  `machines_in_scope()` (near_chain.rs:1036-1042). There is nothing between the two.
- **A far chain is priced as a ring its head leads.** Each hop is half the round trip the published coordinates
  predict, and the tail's hop back to the head is included (`Hops::Ring`, near_chain.rs:277-287, 786-811 →
  `parallax::hop_one_way_ms`, parallax.rs:467). A machine with no coordinate is charged 300 ms a hop
  (`FAR_HOP_MS`, near_chain.rs:115).
- **Demand is filed under the region of the SERVER, never the asker.**
  - The gossiped half is only work served FOR PEERS, sent under the publisher's own country
    (health/monitor.rs:2463-2515, `local_region_demand`).
  - The receiver files it under `(model, that country)` (demand_heard.rs:141-169).
  - The owner's own requests never leave the computer (#389 (a), docs/invariants/network.md:5403-5412).
  - `asked_for` reads any region's entry as a global yes (coverage.rs:387-398).
- **Prune's only regional rule is by country.** `would_eliminate_region` (prune.rs:1719-1785) keeps the last copy
  among holders whose advertised `region` matches. An off-run copy is given back only if it is not that copy
  (prune.rs:2351-2361).
- **A flow needs every segment on a card.** It needs `every_segment_runs_on_a_card` (pipeline/mod.rs:988) and a
  farthest round trip of at least `FLOW_LEAST_ROUND_TRIP_MS` = 110 ms (dsd_tree.rs:118). A tree drawn here keeps
  the 300 ms line (`TREES_LEAST_ROUND_TRIP_MS`, dsd_tree.rs:154).

## 1. The mechanism

**Regions are formed by capacity, model by model. Each region whose machines asked for or served the model gets one
chain inside it.** Today a model gets one global staggered cover. Under this design the replica target is counted
per region. A layer that no machine of a wanting region runs is a hole in THAT region. The region's chain is planned
over its own machines with the planner that already exists (`plan_chain`), so its runs are contiguous by
construction rather than staggered by the weakest window.

A region is built by a new `coverage::region_of(manifest, curve)` in coverage.rs. Every machine computes it alike,
from published facts only:

- `NodeCapability::coord` (node.rs:753), through `hop_one_way_ms`;
- the ceiling (`ceiling_layers`, coverage.rs:248);
- the card width (`advertised_devices`, near_chain.rs:991).

The algorithm, deterministic in rendezvous order:

1. Every machine in scope starts as its own group.
2. A group keeps merging with the nearest group while BOTH of these hold:
   - It cannot run the model as a chain of at least two machines, none past `REGION_MOST_SHARE` (2/3 of the
     layers): Σ min(ceiling, ⌈2L/3⌉) < L, or it is a lone machine. Or its cards cannot cover L and a mergeable
     group adds a card (cards first).
   - The merge is complete-linkage: every cross pair is predicted ≤ `REGION_REACH_MS`, so a region's diameter is
     bounded and a chain of 150 ms links cannot reach 300 ms.

   `REGION_REACH_MS` is 200, a hypothesis for the kill test. The flow was good on the TH↔AU link at 119-145 ms
   (faster_than_local.md § 15) and lost on prose at 308 ms (§ 9, US). Using a coordinate to EXCLUDE the far half is
   the use the coordinates are allowed (regional_pipelines.md:280-289). Coordinates never ORDER a pod: that stays
   the near pass's measured round trip.
3. A machine with no coordinate joins only a group that holds a machine of its advertised country. Otherwise it is
   left to today's rules.

Large models make large regions and small models make small ones. That is the case Parallax leaves open: a region
whose GPUs cannot hold the model (§ 6 Prior art).

`near_chain` gets a third reach, `Reach::Region` (near_chain.rs:250), between Near and Far in `compute_near_chain`
(near_chain.rs:1225-1243). The order becomes Near (a pod that carries it wins), then Region, then Far.

- `chain_machines` (near_chain.rs:1036) takes `region_of(..)` for Region.
- `Reach::hops` (near_chain.rs:259) prices Region as a `Ring`, as it does Far.
- Region differs from Far in `plan_over` (near_chain.rs:1248) in three ways:
  - (a) **`OneRunsItWhole` stands a Region chain down only for a machine that HOLDS every layer**
    (`held_layers == L`): a real copy, never one it would have to fetch. This is #540's condition, scoped to Region,
    where it is right. The probe showed that at Far it is not.
  - (b) **No segment longer than `REGION_MOST_SHARE` of L that its machine does not already hold.** This extends the
    branch's `LoneRun::NeverFetchesWhole` in `Planner::ends` from "never 48 of 48" to "never past 2/3". A 47-of-48
    run is a whole copy in spirit, and this is the cap that stops it. The letter-of-the-rule cap did not
    (FUTURE_WORK.md:1048-1056).
  - (c) **Spread wins a near tie.** Of the chains priced within 1/16 of the cheapest, the planner takes the one
    whose longest segment is shortest, then the one that fetches least. Per-node load is a score, not only speed.
- A Region chain is planned only where `region_wants(manifest, region)` says so. That predicate replaces
  `may_plan_a_near_chain` (near_chain.rs:1208) for this reach. It is true if any of these holds:
  1. `region_demand` has a positive entry under the country of any machine in the region (server-filed and already
     gossiped, so it leaks nothing new).
  2. A machine in the region advertises the model in `models_served` within `QUIET_WINDOW_SECS` (#452, already
     public).
  3. This node is in the region and its own `model_request_counts` is above 0. This one is local only (§ 4 risk 3).

  The card ranges' regional count reads the same predicate, so there is one answer.

Card ranges become regional for models that no chain places, which are mostly models wanted only by use.
`compute_card_ranges` tags each `Card` with its region and passes each region's target into `plan_card_ranges`:
1 where `region_wants` is true, 0 elsewhere.

- `on_cards` becomes per region. A card's window is ranked first by the shortfall in its OWN region against that
  region's target, then by today's global `shortfall` against `copies`, then by today's keys.
- `CardRanges::copies`/`least` and `card_range_copy`'s `held_in_runs` (card_ranges.rs:1079-1088) count a part as
  `Surplus` only where the region target's worth of followers in THIS region, and `copies` across all regions, hold
  it inside their runs.

The global `copies` stays the minimum total, so the swarm never holds fewer copies than today. They are no longer
geographically random.

## 2. The 12-02 fleet for Qwen3-30B-A3B (48 layers, 34 parts), from the probe's figures

The fleet, as set up in `probe_540_the_30b_fleet`, with the FUTURE_WORK #170/#540 holdings. All speeds are µs a
layer.

| Machine | Ceiling | Card | Card speed | Processor speed | Holds |
|---|---|---|---|---|---|
| TH laptop `225e6fe7` | 33 | 16 | 162 | 1,589 | 27-32, 40-44 |
| TH LAN Proxmox `96842635` | 10 | none | — | 1,818 | 38-42 |
| AU `aa3d1e66` | 48 | 24 | 201 | 1,374 | 39 of 48 (0-27, 32-38, 40-45, 47-48) |
| BE `7c10ea04` | 30 | none | — | 1,285 | all 48 |
| `35b70672` | 27 | none | — | 1,141 | 47-48 |

Round trips: TH↔AU 129 ms, TH↔BE ~230, AU↔BE ~290. The probe placed `35b70672` about 5 ms from BE by assumption.

**Regions.**
- **TH-AU.** The TH pod can carry 33 + 10 = 43 < 48, so it merges with its nearest group, AU at 129 ms. AU alone is
  a lone machine, so it merges too. The result is {TH laptop, TH LAN, AU}: ceilings 91, cards 16 + 24 = 40.
  BE is 230/290 ms from them, past the 200 ms reach, so it stays out.
- **EU.** {BE, `35b70672`}: ceilings 57, no card. A region only if the pair really is within 200 ms (unverified).

Both regions want the model today, because AU and BE served it for the laptop. The laptop's LAN peer counts only if
it is outside the laptop's pool (state/mod.rs:4193-4197).

**TH-AU's chain, priced the way `plan_chain` prices a ring.** The one-way TH↔AU hop is 64.5 ms.

| Chain | Price per token | tok/s | Layers on processors | Largest share | Parts fetched |
|---|---|---|---|---|---|
| C1: TH [0,16) card → AU [16,48) (card 16-40, processor 40-48) | 2.6 + 64.5 + 4.8 + 11.0 + 64.5 = **147.4 ms** | 6.8 | 8 | AU 32/48 | TH 8, AU 8 |
| C2: AU [0,24) card → TH [24,48) (card 24-40, processor 40-48) | 4.8 + 64.5 + 2.6 + 12.7 + 64.5 = **149.1 ms** | 6.7 | 8 | 24/48 each | AU 0, TH 14 |
| C3: + the LAN box as tail [40,48) | ~152 ms real; **priced 600+ ms** | — | 8 | — | — |

C3 is priced past 600 ms because the probe has no coordinate for the LAN box, so each of its hops costs 300 ms
(near_chain.rs:115). It is never chosen.

Rule (c) picks **C2**: 1.2% dearer than C1, an even split, and AU fetches nothing because it already holds 0-24.
AU's held model falls from 39 layers to 24 once its off-segment copies go back. Placement also needs
`held_outside_near_segment` (near_chain.rs:1561) to apply at Region, so that AU gives back LOADED layers outside
[0,24). Otherwise the router keeps pricing AU's 39 loaded layers.

- **TH asker:** route AU [0,24) → TH [24,48), one 129 ms ring a token. About 149 ms a token, **~6.7 tok/s** before
  guessing, against the measured 2.0 / 4.4 / 3.1 (FUTURE_WORK.md:1014-1015, 2506-2507): 1.5-3.4×.
  - TTFT adds nothing: TH is in the chain.
  - **No flow.** The 8 processor layers fail `every_segment_runs_on_a_card` (pipeline/mod.rs:988), so the reply
    streams and pays the ring every token. Only the n-gram and far-run guessers help.
- **AU asker:** the same chain, because the regions are computed alike, so one chain serves both askers. AU leads
  [0,24) and TH is the tail, or TH leads (`parallax::chain_is_led_by_its_head`). The ring is TH↔AU either way:
  **~6.7 tok/s**.
- **EU, if it is a region.** BE [0,30) + `35b70672` [30,48): 38.6 + 20.5 + ~5 = ~64 ms, **~15 tok/s, all on
  processors**.
  - Led by its head, it would cost a TH asker only ~230 ms more TTFT. The router would likely take it over TH-AU's
    149 ms ring.
  - This is legitimate under "cards first": no all-card cover exists anywhere in this fleet.
  - It is unverified. The 5 ms is the probe's guess, and `35b70672` advertises 0 disk in the probe, so it could
    fetch none of its 17 parts.

**The 20-30 tok/s floor is NOT reached on this fleet.** Card capacity within 200 ms of TH is 40 of 48 layers, so no
all-card cover exists and no flow is possible. Regional placement removes the three-continent crossing, which is
necessary but not sufficient.

The floor needs 8 more card layers inside the TH-AU region: one more card with about 3.1 GB free
(48 layers ≈ 18.6 GB). With that, C2 becomes AU [0,24) + TH [24,40) + X [40,48), all on cards, farthest leg
≥ 110 ms. That is the two-pod flow shape, measured on the 14B over the same link at 19.4 tok/s prose and 43.8 code
(faster_than_local.md:1319-1321). The 30B-A3B's flow is unmeasured.

The planner would also have to see that the flow pays. `plan_chain` prices a stream, so a third site adds a ring
hop and can price higher (§ 6 risk 4).

## 3. Per-node load as N grows

A Region chain is one copy per WANTING region. No segment exceeds 2/3 L unless already held, and every segment is
one contiguous run within its machine's ceiling, cards first.

| Fleet | Today (#506 global stagger) | Regional |
|---|---|---|
| 12-02, 5 machines | AU holds 39/48 (81%); BE 48/48 on disk with a processor run of 30; TH planned 16 | AU 24 (50%), TH 24 (50%: 16 card + 8 processor), LAN 0; EU if it wants it: BE 30, `35b70672` 18 (BE gives back 18 parts) |
| ~50 machines, ~5 regions of ~10 | every layer on `copies` cards, about log2(50) = 6 × demand 1-3, i.e. 6-18 cards a layer, wherever they are | ≤ 5 copies (one per wanting region) plus the global remainder up to `copies`; a 30B's chain over 2-4 cards of 12-24 layers |
| ~500 machines, ~20 regions | `copies` ≈ 9-27 a layer, placed at random geography | ≤ 20 copies, most of them NEAR chains (a pod carries), since dense regions shrink to pods |

**The total is about the same.** Regional uses max(`copies`, wanting regions) copies against today's `copies`, and
the wanting regions are bounded by geography (~10-20), not by N.

**What changes is where the copies sit.** A node's share of a model is bounded by its card width and by the 2/3
cap, and it does not grow with N. More nodes make more regions and more pods, so there are more parallel chains
rather than heavier nodes. That is the torrent-seed shape.

**What does not improve.** Within one chain, `plan_chain` uses the fewest segments its price allows. Near hops are
priced at 30 ms a segment (near_chain.rs:108), which over-prices a real 1-5 ms LAN hop. So a pod does not thin each
run below its card width. Spreading a single chain thinner needs a flow-aware price (§ 6 risk 4).

## 4. Interactions

**Near chains (Stage 3).**
- The Near pass runs first and is unchanged. Region runs only where this node's near machines cannot carry the
  model, and Far only where the region cannot.
- A pod is per observer, but a region is alike. So a region may name a machine whose own pod carries the model; that
  machine fetches only its near segment. The region's lease (`named_machine_keeps_its_place`, near_chain.rs:1174;
  `CARRIER_PATIENCE` 20 min) then passes it over, and the region is planned again without it. That is a 20-minute
  lag, not a loop.
- `NEAR_GRACE` / `NAMED_PART_HOLD` (near_chain.rs:137-140) apply to Region as they do to Near.
- A complete Region chain moves only on `worth_moving` (near_chain.rs:311): onto cards, cheaper, and its slowest
  machine at most 3/4 as slow.

**Carrying (#231).** Carrying stands down while any chain is planned (coverage.rs:37-39, near_chain.rs:1443-1453),
Region included. #973's shortfall, which carrying gets through `OneRunsItWhole`, is untouched at Near and Far. Region
applies the held-whole rule only to itself, so the 11 tests the #540 patch turned red stay as they are. Only fleets
with a coordinate-formed region of two or more machines change.

**Prune and `would_shed_copy`.**
- `would_shed_copy` → `copy_kept_because` (prune.rs:1886-1902, 2154). Its chain match (prune.rs:2326-2337) gets
  `PlannedNow(Reach::Region)` at Near's tier: kept below urgent pressure, because a Region chain makes the model
  fast in that region, not possible. The download pass asks the same predicate through `fetch_passes_over`, so the
  two passes still agree (gotcha #795).
- Card-run `Surplus` becomes per region (§ 1), so a TH-AU run part is never given back because two EU cards hold
  it.
- `would_eliminate_region` (prune.rs:1719) stays as a country floor beneath it.

**Mixed versions (`CARD_RANGES_BY_USE`, bit 50).** A new bit, `REGIONAL_CHAINS` (bit 52), not in `ALL`, like
`CARD_RANGES`/`BY_USE`/`PROCESSOR_RUNS` (node.rs:518-550).

- A machine that does not advertise it is weighed in a Region chain only for what it HOLDS, never named to fetch.
  That is how card ranges treat non-followers (card_ranges.rs:474-476, 855-863).
- In regional card ranges it counts as a non-follower for every region's target: a v0.3.325 node advertising
  `BY_USE` still computes the global stagger, so counting it as a regional keeper would let both give a copy back.
  This is the #506 review's lesson (coverage.rs:764-772).
- `RankBy::Model` still needs every holder to advertise `CARD_RANGES` (coverage.rs:125-135).
- The two-release cut-off bounds any mix to vN±1.

## 5. Kill test

1. **Fixture, on the branch.** Add a Region arm to `probe_540_the_30b_fleet`: `plan_chain` over {TH laptop, LAN,
   AU} with the 2/3 cap and the spread tie. The other arm is today's staggered route, priced from the 20:57Z card
   plan.
   - Expect C2 at ~149 ms. The red/green check is that the cap removes C1-style 32/48 and the #540 branch's 47+1.
   - **Stop** if the Region price is not at least 2× better than the staggered route's.
   - **Stop** if `region_of` puts AU outside TH's region with the 12-02 coordinates read from `/api/admin/peers`
     (`predicted_rtt_ms`), not the probe's synthetic ones.
     **Read 2026-12-02 22:55Z from the laptop** (predicted / measured minimum): AU 145 / 126 ms — inside the reach,
     this stop does not fire. But BE is 201 / 197 ms, ON the 200 ms line (the probe assumed ~230), so the reach is
     a knife edge for BE in a TH region; complete linkage still keeps it out while AU is in (AU↔BE, not readable
     from here, is a far longer path). `35b70672` is in FRANCE (275 / 315 ms from here), not the 5 ms from BE the
     probe assumed; a BE↔FR link of ~10-20 ms keeps § 2's EU pair plausible, still unmeasured. The probe's arm
     takes these figures, and the reach is chosen so that measurement noise (§ 6 risk 1) cannot flip a member.
   - **The arm, run 2026-12-02 ~23:10Z** (the probe on the local branch, real `plan_chain`, the region {AU, this
     laptop, the LAN box} at 145 / 3.5 ms, AU's 39 layers as a gap at the end and in the middle): with the room each
     machine ADVERTISED that night — this laptop 0 MB, the LAN box 0 MB, only AU able to fetch — **no chain at any
     cap** (whole-model, 2/3, 1/2): risk 5 is real, and the Region pass would fall to Far, i.e. today's behaviour.
     With room on this laptop: AU 0-32 → laptop 32-48 (or laptop 0-16 → AU 16-48), 8 layers on a processor,
     **~165 ms a token (~6 tok/s)**, the slowest machine ~14-16 ms; the 1/2 cap moves AU to 0-25 at ~167 ms. So the
     design's figure holds at the real round trip, and it is GATED on storage room: a machine whose storage budget
     is full of models "asked for now" (gotcha #1226) can take part in no chain. That room comes first.
   - **Real users' room, read 2026-12-03 03:2xZ** (every peer on .326; free room = limit − held, gotcha #1229): AU
     ~23 GB, bound by its disk; IT full at its disk-bound 8.6 GB; BE with automatic management off (52 GB of its
     owner's own downloads, nothing fetched automatically); the anchor holds nothing. One real computer can fetch,
     so the gate stands; step 2 waits for computers with room to join (`docs/FUTURE_WORK.md` #540).
2. **Simulator**: `examples/placement_sim.py` (regional_pipelines.md:370-381). Add a `region` policy, the 12-02 fleet
   plus the `metro` case, every model asked, 48 h. Measure re-fetches between Region chain parts and card runs,
   bytes fetched, the largest share per node, and the price per asker.
   - **Stop** if re-fetches are above 0 with the 30-minute grace and 24-hour hold.
   - **Stop** if any node's held layers rise against #506.
   - **Stop** if region membership flips more than once an hour under coordinate noise of 0.8-1.7×
     (regional_pipelines.md:276-278). That last case sends the design to phase 2 first: published per-pair measured
     minima, Pharos' second tier.
   - **Run 2026-12-03** (`python3 examples/placement_sim.py --policy region,506 --scenario fleet1202,fleet1202x,metro
     --seeds 3 --jobs 6`, 48 h; raw output and the sensitivity runs: `memory/archive/regional_1203/sim_step2_out.txt`;
     `--selftest` prices C2 at 149.12 ms, 149.128 by hand). `fleet1202x` adds IT and DE with assumed hardware; `metro`
     is 18 machines in 3 areas of 6 (~15 ms inside an area, 110-125 ms between two, > 260 ms to the third); AU↔EU
     290-300 ms and EU↔EU 15-25 ms are assumed. **Stop 1 PASSES on quiet coordinates** (0 re-fetches in every case;
     158 on the metro 70B with no grace or hold, so the sim sees the loop) and fails under noise (65-71 layers on the
     30B, 180 on the metro 70B) — the churn below. **Stop 2 fires as written** (the laptop 21 layers against 16, FR 20
     against 0) while totals fall in 5 of 9 rows and tie in 3; § 3 itself expects TH at 24, so the condition must
     read totals or each region's share. **Stop 3 FIRES**: 4.3-4.8 membership changes an hour in the fleet at 5-min
     coordinate rounds (4.7-9.8 with IT/DE), 2.5 in `metro`; 0.68 at 30-min rounds, 0.33 at 60, 0.08 at reach 250.
     **So, by this step's own rule, phase 2 comes first**: membership from published per-pair measured minima (or at
     the least a slow-moving reading of them) before any live A/B. Two design gaps it found: (a) § 4's country floor
     (`would_eliminate_region`) keeps AU at 39 layers and BE at 48 — no give-back, against step 3's "AU falls toward
     24"; with it off AU falls to 21, BE to 24; (b) a lone machine joins a region even for a model it runs whole — a
     14B forced into a split at 20.7 ms a token against 4.7 under #506; the stand-down must hold for any machine able
     to run the model whole, not only one already holding it. Not modelled: the Near pass, the global `copies` key
     for regional card ranges (the 70B's 7 askers with no chain in `fleet1202x`, 444 ms under #506).
   - **Phase 2, run 2026-12-04** (same command; variants `region-measured`, `region-measured-sticky`,
     `region-noise-sticky`; raw output `memory/archive/regional_1204/sim_phase2_out.txt`). Membership read from each
     pair's PUBLISHED measured minimum, drawn per round at truth × U[1, 1.06]: **0.00 membership changes an hour in
     every case and model** (against 2.5-9.8 on coordinates) — **stop 3 passes**. Hysteresis alone does not rescue
     coordinates: a pair already together kept to reach × 1.1 still flips the `fleet1202x` 14B 8.2 times an hour (the
     30B 0.65, `fleet1202` 0.01, `metro` 0); on measured minima it adds nothing. **So phase 2's input is the measured
     minimum, published; coordinates stay a pre-filter.** Residual against stop 1: the 30B re-fetches 1.3 layers in
     48 h (all three seeds' mean; 0 in `metro`), not from membership. Traced
     (`memory/archive/regional_1204/trace_refetch.py`): inside a stable region the chain re-chooses each 5-min round —
     seed 2 flips 195 times between AU [0,27) → laptop and AU [0,27) → LAN [27,28) → laptop, within the 1/16 tie, at
     no re-fetch (the 24 h hold keeps the LAN's layer); seed 3 moves its boundaries 20-23 in the first 35 minutes,
     before anything is held, and re-fetches 2 layers there. `worth_moving` keeps a HELD chain; nothing keeps a NAMED
     one. The fix to carry into the build: within the tie, the chain last named wins (the TinyLFU rule #534 already
     applies to copies) — before the live A/B. **Not built 2026-12-04**: the Region pass waits on storage room
     (step 1). **The published minima BUILT 2026-12-06** after their security review: `NodeCapability::rtt_minima`
     (a `#[serde(default)]` field needs no feature bit — an older build ignores it), 32 sent / 64 kept / 256 decoded,
     a moving figure kept out of `capability_news` (the list first filling is news); read only through `SharedState::pair_min_rtt_ms` (both ends, the larger). Two
     constraints the review put on the Region pass: an absent pair is UNKNOWN, never far (a peer's list holds its 32
     nearest, so 32 genuinely near computers could crowd an honest one's other pairs out); and a region judges EVERY
     pair of its members (complete linkage), never a chain of pairs — two colluding ends can say anything of their
     own pair.
   - **Phase 2 with its three gaps closed, run 2026-12-04 night** (same command; variants `region-measured-keep`,
     `region-phase2`; raw output `memory/archive/regional_1204/sim_phase2c_out.txt`). (c) **The chain last named wins
     the tie** (`keep_named`: re-priced under this round's minima, kept while it costs ≤ the new best × 1 + 1/16 and
     every member is online): the 30B's re-fetches 1.3 → **0** in `fleet1202` and `fleet1202x`, chain changes
     70.7-74.7 → 3 in 48 h; `metro` unchanged at 0. (b) **A machine whose CARD holds the model whole stands its region
     down** for #506's card run (`stand_down_able`): the 14B is back to 4.7 ms a token in both fleets (20.7 without),
     AU holding it whole on its 12 GB card. (a) **The country floor off** (`floor=False`; the prune's own check — another
     holder inside the region — stays): AU falls from 39 layers of the 30B to 21.7, BE from 48 to 24, at no re-fetch in
     either fleet; in `metro` it costs 0.7 re-fetches in 48 h for the 14B and the 70B (one seed of three, 2 layers).
     Traced (`memory/archive/regional_1204/trace_metro.py`): a machine OUTSIDE the named chain gave a layer back while
     only the other metro held it, and a later chain named it in. Measured against what the floor costs — 17 layers
     (~6.6 GB) held on AU for good, to save ~0.4 GB re-fetched once in two days in a synthetic case — **the build drops
     the country floor** (`would_eliminate_region` stays only where no region exists, i.e. under #506). Membership
     0.00 changes an hour in every case, as before. **All three gaps closed in simulation; the build still waits on
     step 1's storage room and the wire field's review.**
3. **Live A/B**, after the parts land: ABBA in one binary with `SWARMLLM_REGIONAL_CHAINS=0` against on, on an idle
   box, one request at a time. Qwen3-30B-A3B from the laptop, then from AU via `swarm_route`; six new prompts, 160
   greedy tokens, `SWARMLLM_FLOW_COPY_STORE=0`.
   - **First prove the mechanism fired:** `DIAG: a chain of machines is planned … reach=Region` with AU
     `[0,24)` / TH `[24,48)`, and a route line of 2 segments with no BE.
   - **Stop** if the median is below 4.7 tok/s (1.5× the 3.1 median of today's three asks).
   - **Stop** if the route still crosses BE.
   - **Stop** if AU's held layers do not fall from 39 toward 24 within a day.
   - The 20-30 floor is not this test's bar: the design does not claim it on a 40-card-layer region (§ 2).

## 6. Prior art, and risks

**Prior art.**
- **Petals**, read 2026-12-03.
  - Placement is by throughput only (`block_selection.py`).
  - The client routes with `_make_sequence_with_min_latency`: Dijkstra with half the client↔server round trip,
    server→server `next_pings`, and a 0.15 s default for an unknown pair (`routing/sequence_manager.py`).
  - Nothing moves blocks toward clients. A far client pays the spans' geography, which is the wall we must not hit.
- **Parallax** (arXiv 2509.26182).
  - Phase 1 should "operate on a per-region basis, constraining layer allocation within regional boundaries".
  - It picks the replica count k by maximising k^α / (T_comp + s*(k)/k · RTT).
  - It does not say what happens to a region that cannot hold the model, and its bound is aggregate. Our
    capacity-grown region is that missing case.
  - On a join, a GPU takes a contiguous slice at the least-covered layer.
- **Helix** (ASPLOS '25): MILP/max-flow placement over geo-distributed heterogeneous GPUs, with network links as
  edges. It is centralized. Taken: links in the placement objective. Not taken: a global solver, since we have no
  coordinator.
- **Cassandra `NetworkTopologyStrategy`**: a replication factor per datacenter, which is "the target counted per
  region".

**What goes past them.**
- The unit of replication is a contiguous CHAIN within the region, not a key or a block.
- Regions are formed per model by capacity, under a whole-copy cap.
- Demand selects which regions get a chain without ever naming the asker. A chain led by its head charges the asker
  only its TTFT (#143, #372), so a region's chain need not contain the asker to serve it.

**Risks.**
1. **Coordinate error at 130-230 ms** could cut TH from AU or let BE in. Complete linkage bounds the diameter.
   Measure before shipping (kill 1 and 2).
2. **Demand is filed under the server's country.** A region that served far askers "wants" the model and keeps a
   chain they may not use. The EMA decays it in hours and `NAMED_PART_HOLD` keeps it a day, so it costs one wasted
   copy at most. The EU pair in § 2 is this case, and it may also be the fastest route.
3. **Privacy.** Never file demand under the requester's region: in a two-node country that is #389 (a)'s leak
   again. The asker's own asks count only on the asker, so for a pass the asker's plan differs from its region's.
   It fetches its segment first, and the rest of the region follows once one request has crossed it.
4. **Placement prices a stream, the router flows.** `plan_chain`'s `Ring` charges every hop every token.
   - It would refuse a third card that makes the chain all-card, and so lets the reply flow, if the added hop
     outprices the 8 processor layers.
   - `worth_moving` needs the chain to be cheaper (near_chain.rs:311-316).
   - A flow-aware price for an all-card chain with its farthest leg ≥ 110 ms is the follow-on that lets a region
     reach the floor. It is not part of this design.
5. **Disk.** The probe advertises 0 disk for the laptop. If that is real (the 103 GB reserve, gotcha #1143), C2
   cannot name TH to fetch and the Region pass falls to Far. Read the laptop's `StorageRoom` before the A/B.
6. **The 2/3 cap is a judgement.** 1/2 would refuse C1 outright and keep C2. 2/3 leaves room for 3-machine regions
   with uneven cards. The simulator's largest-share figure decides it.
7. **One placement per model.** While a Region chain is planned, card ranges stand down (card_ranges.rs:758). The
   asked model then has one chain per wanting region plus the per-part replica count, not `copies` staggered card
   copies, so there are fewer warm standbys for failover.

Sources:
- [Petals sequence_manager.py](https://raw.githubusercontent.com/bigscience-workshop/petals/main/src/petals/client/routing/sequence_manager.py)
- [Parallax arXiv 2509.26182](https://arxiv.org/html/2509.26182v1)
- [Helix arXiv 2406.01566](https://arxiv.org/abs/2406.01566v2)
