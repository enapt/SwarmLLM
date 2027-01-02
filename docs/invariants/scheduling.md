# Scheduling, routing and failover

The evidence behind the rules in `.claude/rules/arch-scheduling.md`: what each
rule replaced, what it was measured at, and what a change must keep.

Every entry here was paid for. **Read the entry before changing the code it
names** — the rule statement in `architecture.md` is the summary, this is the
reasoning, and several of these describe a fix that looked obviously correct
and was not.

## A plan that names this node for the whole model is a local generation

**`inference::pipeline::local_generate::try_local_generate_fastpath`** runs a
single-segment plan assigned to this node the way the same request runs when
there is nobody to ask — through `ModelProcessPool::generate` — instead of
sending our own worker a `LayerForward` per token.

**Why.** `SharedState::local_fast_path_for` stands the API fast path aside
whenever this node would run the model on its PROCESSOR and has peers, so the
scheduler gets to consider delegating. That is right, and its doc says the cost
when nobody better is found is "only a scheduling pass". It was not. The plan
came back naming this node and the pipeline carried it out on the forward path —
**the one execution path never wired to the prefix cache**. Continuous batching,
slot admission and n-gram speculation live on the `Generate` path and were lost
with it.

Measured (report #018, 2026-09-11): `prefix-cache HIT` appears **zero times in a
week of logs**, across several models, on a processor-only node holding a
complete 14B with six peers. Every turn of every conversation re-read the whole
prompt, on exactly the machines least able to afford it.

`remote_generate::eligible` has asserted this arrangement since it was written —
it excludes the local node with "local inference is handled by `execute_local`,
which has its own faster path". True only of requests that never reached the
router.

Four things a change here must keep.

- **A node that holds the model but has no `split_models` ENTRY is still
  eligible.** That map has one writer, `auto_manage::scan`, which refuses to
  register past a ceiling on what the node offers — so absence means "the
  ceiling was full when we scanned it", not "not ours". Requiring an entry left
  this path firing ZERO times in a full day's log while the scheduler kept
  assigning this node single local segments, i.e. #018's loss restored in full
  on a report that had been closed (gotcha #638, 2026-09-17). The fallback reads
  the MANIFEST — the same source `scan.rs` derives `is_first`/`is_last` from, so
  it cannot disagree with the registration it stands in for — and requires this
  node to hold shard 0 and the LAST shard, because a whole-model range without
  them loads a model with no `tok_embeddings` and pushes raw token ids into the
  first block (gotcha #187). A budget on what to OFFER must never decide how
  work already assigned here is EXECUTED.

- **The span is checked, not assumed from the segment count.**
  `local_whole_model_segment` requires the segment to equal the complete local
  split model's range. A segment short of either end produces hidden states, not
  tokens, and handing it to `generate` would answer with the output of a
  fraction of the model.
- **Prompt privacy is NOT a disqualifier here.** What it guarantees is that the
  prompt and the sampled tokens stay on this machine; a plan running every layer
  here satisfies it completely, with no boomerang to build. The remote sibling
  declines on it because that path puts the raw prompt on the wire.
- **It changes how the answer is carried out, never what was decided.** The
  scheduler still runs, still prices the swarm, and still delegates whenever a
  peer is worth it.

**From the rules file (moved 2026-10-02):**

**`pipeline::local_generate::try_local_generate_fastpath`** runs a single-segment
plan assigned to this node through `ModelProcessPool::generate`, not as a
`LayerForward` per token to our own worker — which is the one path the prefix
cache, continuous batching and n-gram speculation are absent from. The span is
checked against the complete model, never assumed from the segment count.

**A missing `split_models` entry does not disqualify it.** That map's one writer
refuses to register past a ceiling on what the node OFFERS, so absence means the
ceiling was full when it scanned — not "not ours". Reading it as a disqualifier
made this path fire ZERO times in a full day's log (gotcha #638). The fallback
reads the MANIFEST, the same source `scan.rs` derives `is_first`/`is_last` from,
and requires shard 0 and the last shard so the worker is never handed a
whole-model range with no embedding table (#187). **A budget on what to OFFER
must not decide how work already assigned here is EXECUTED.**

→ `docs/invariants/scheduling.md`

## The component that will refuse must be asked while the plan can still change

Two halves of one rule, both learned from a 16 GB processor-only Mac mini that
was assigned 36 of a 48-layer 14B, refused them at load, retried, and produced
the identical plan (gotcha #452).

**`ModelProcessPool::max_local_hostable_layers` is the scheduler's bound on the
LOCAL node**, built from the same estimator and the same budgets the loader will
use. Every peer already carried a `max_hostable_layers` from its advertised free
memory; the local node carried `None`, on the reasoning that *"our own loader's
admission check is the authority on what we can fit"*. That is right about WHO
decides and wrong about WHEN — admission runs at load time, after the plan is
committed and too late to reshape it. The one candidate with the best
information about its own memory was the only one priced as unbounded. `None`
still means unknowable, never "no room".

**The same rule from the other side (2026-10-04, #129): the bound must also say
YES wherever the loader would.** On a card it counted the card alone, while the
loader does not refuse a model that does not fit the card whole — it splits it
(`partial_gpu_layers`: the first layers on the card, the rest on the processor,
uncharged against the RAM budget). So a cold Mistral-7B on an 8 GB card bounded
this node at 17 of 32 layers, `local_can_hold_every_layer` answered no, and the
search's boomerang through Italy (29.8 s priced, 44.7 s measured) was taken over
this node's own route priced at 16.8 s — which, forced, ran as a 17/32 hybrid in
7.2 s warm. The bound now asks `partial_gpu_layers` itself, so a plan and the
load cannot disagree in either direction. Guard:
`a_model_the_loader_would_split_is_one_this_node_can_hold`, with an
architecture the loader will not split as its control.

**And it must be asked on the device the loader uses, not the device the
request is priced at (2026-10-05).** v0.3.225 shipped the above and the field
check failed: the planner passed `serves_on_cpu` — the SPEED answer, which is
"processor" for a model too big for the card (#444) — as the device to weigh
room on. With TinyLlama already on the card, Mistral-7B "did not fit", RAM
alone held 29 of 32 layers, `local_route_available=false`, and the request went
through Italy at 47 s. The fix lived in the card branch; its test called that
branch directly. The planner now asks `max_hostable_layers_for_planning` /
`held_layer_ranges_for_planning`, which choose the device themselves
(`planning_on_card`: the card whenever one is in play — whole or split — the
processor when there is none or the model neither fits nor splits). Guard
`the_planner_weighs_a_local_model_the_loader_would_split_on_the_card` goes
through `gather_candidates` with the speed answer "processor" and RAM for
nothing: red (`Some(0)`) on the old call, `Some(32)` now.

**And the split is a SPAWN's, for ONE range (2026-10-08, #234).** The #129 bound
answered with the split's width for every plan, but only a spawn splits — and only
the range it is spawned for. A further range GROWS that worker, and
`charge_additional_segment` weighs growth against the card alone: there is no
processor rung for growth. So a plan giving this node a second run had it grow a
worker whose card the split had just filled. A tester's RTX 3060 (v0.3.229),
holding 28 of a Qwen3-30B-A3B's 34 parts beside a worker already holding 16
layers, was planned layers 19..27 and 43..48 as well; both were refused ("need
about 2608 MB more … another holder will have to take that part"), and every
request failed.

Now the two answers are two fields. `max_hostable_layers` (`max_local_hostable_layers`)
is the card's room — what a running worker can ADD, in any number of ranges.
`fresh_run_layers` (`fresh_run_layers_for_planning`) is the split's WIDTH, offered
only while a spawn can be had (no live worker of the model, or an idle one on the
card, which `grow_worker` retires and replaces; never one in use, never one
charged to system memory). The search keeps the local share of a chain to ONE run
when it leans on the split (`parallax::local_fits`, carried along the DP as the
run count and the closed run's width, and re-checked after reconstruction);
`local_can_hold_every_layer` accepts the whole model as that one run. Tests:
`the_split_a_fresh_worker_would_make_covers_one_local_run` (its control — the old
figure — hands the node both stretches; red with the one-run limit off),
`a_whole_model_the_card_would_split_stays_one_local_run`,
`a_worker_in_use_withdraws_the_fresh_worker_split`, and the pool's
`a_model_the_loader_would_split_is_one_this_node_can_hold`.

**Or the model's two ENDS, where no worker of it lives here (2026-12-19).** Since #481 (5) the spawn
of a plan's first range here leaves the card the room its other ranges will be grown into
(`room_for_the_plans_other_ranges`, noted by `admit_prompt` and now by every load ahead), so a fresh
worker DOES load two runs — but the search still held any chain of two to the card's room, which a
running worker's split had filled. Qwen3.8-27B on the live node (8 GB card, `card_layers` 24,
`fresh_run_layers` 52, `max_hostable_layers` 3): the plan gave this node `[0,21)`, Australia `[21,62)`
and an Italian processor the last two layers and the head, and each round crossed three long links —
code 2.69-2.79 tok/s, prose 1.53-3.38. With the other holders of the tail excluded
(`field354/r27b4`, 15:31Z) the same spawn placed 17 layers on the card and 4 on the processor, left
1,620 MB, grew `[62,64)` onto the card ("Charging an additional segment … on_gpu=true"), and the chain
TH → AU → TH wrote code at **7.12 tok/s** and prose at **4.53**. Now `route_over`'s `local_fits` also
lets a chain whose FIRST run starts the model here keep its second run open while both, weighed as
they load (the tail with its output head), fit `fresh_run_layers` — only where the local candidate
holds no range (`held_ranges` empty; a resident worker grows on its card alone, #806) — and the final
summed check accepts exactly that shape: `[(0, _), (_, num_layers)]`. Any other pair of runs, and a
second run a peer closes, keeps the card-only rule: two stretches inside the model on one worker are
what failed every request on 2026-10-08. Two consequences, both under the same switch: this node's
later run is priced on the card its earlier runs left (`layers_ahead_in_run`'s `earlier_runs_here`,
below) — priced afresh, the ends moved a peer card's layers onto this node's processor
(`a_card_short_of_the_whole_model_shares_the_rest_with_a_peers_card` went red) — and at an equal price
the sink with fewer local runs wins, since the second run is a growth the first need not meet. A/B
`SWARMLLM_ENDS_HERE_TOGETHER=0`. Tests `a_fresh_worker_takes_the_models_two_ends` (red with the switch
off; its resident and too-narrow halves stay off this node),
`the_split_a_fresh_worker_would_make_covers_one_local_run` (an inner second stretch, unchanged), and
the pool's `a_load_ahead_notes_the_plans_ranges_for_its_spawn`. Prior art: a Petals server holds one
contiguous span (`block_selection.py`); llama.cpp's layer split gives each device one span; none found
for one machine holding a chain's two ends.

Measured on the live node, no route forced (`~/swarmllm-gate/n1219/ends/`, ABBA, a restart and 150 s
settle per arm, 2026-12-19 16:04-16:33Z, the same 160-token code and prose prompts). With the switch
on, both arms planned TH `[0,21)` → AU `[21,62)` → TH `[62,64)`: code **7.0** and **2.99** tok/s, prose
**4.77** and **2.45**. With it off (`=0`), the tail went to an Italian processor
(TH → AU → IT): code 2.4 and 1.54, prose 0.39 (that plan went TH → IT → TH processor → IT) and 0.92.
Each A arm beat both B arms on both prompts. The two A arms ran the same route, and a2 decoded
160 tokens in 53 s against a1's 23 s: the link to Australia and that card's load vary on a live
network, which is why each arm is compared with the one beside it (a1/b1 2.9x code, b2/a2 1.9x). The
previews of the 14B, the 35B-A3B and Gemma 4 31B were the same in both arms; the 70B's differed only in
who ran layer 14 and layers 54-57 (a nearby processor and this node, or an Italian one), and planned
six stretches here in BOTH arms: holes in what this node holds, closed by others, not this change.

**The run's width is a split point too (2026-10-27, #354 (b)).** The vertex filter
admitted a range up to `fresh_run_layers` for this node, but `route_over` proposed
split points only at `max_hostable_layers` and the rung's `vertex_cap` — so a run
that wide was a vertex only where another holder's boundary happened to fall. On
2026-10-25 (15:53 UTC, Llama 3.3 70B, four candidates, this node with no worker
and a fresh run of 22) this node was planned layers 0..19; nothing proposed 22.
`route_over` now pushes `a + fresh_run` and `b − fresh_run` for this node's ranges
where `capacity.binds_local()` (one closure, `fresh_run_of`, read by the points and
the vertex filter alike), as points of the pass, so they survive the budget's
first fallback. The budget, on that plan's candidates: the declared points cost
88 vertices, with the two new points (6 and 22) 131, against
`MAX_SUBRANGE_VERTICES` = 4096. In 117 logged local candidates with a fresh run
(2026-10-25/26), 32 had a range wider than the run. Where the range is no wider
than the run, nothing is added (02:08 UTC 10-27: range 0..28, run 32). Test
`a_fresh_workers_run_is_a_split_point` (this node 0..40, room 10, run 25, a peer
holding 15..40: the route is one local run of 25), red with the points removed.

**On the card** (`~/swarmllm-rig-234/run.sh`, 2026-10-08, safety kit, 0 driver
events): a node holding Qwen2.5-14B layers 0..32 and 38..48 with
`max_gpu_vram_mb = 5000`, beside a processor node holding all 48. v0.3.230
planned BOTH stretches here — a [0..32) split (16 layers on the card) and
[38..48) grown onto the card — and answered, but only by overrunning the cap:
5,782 MB on the card, because the split's share was charged nothing (#240, fixed
beside this). The refusal the tester saw needs a CHARGED worker beside another
model, which this card did not reproduce. The fix planned [0..12) and [38..48) —
22 layers, the card's room in two runs — and 26 on the peer: 200 both, 5,114 MB,
16.2 s for 64 tokens against the overrun's 13.2 s.

**`process_pool::segment_shape` prices what the worker will actually map.**
`VramFootprintInputs` has always documented `segment_layers` as "Layers in THIS
segment, not the whole model" and `quantized_weight_bytes` as "the shard bytes
this worker will map" — and its only caller passed `block_count` and every shard
on disk, with `is_first: true`, whatever the spawn was about to load. On a node
holding every shard, which is the node most likely to be handed a fraction of a
big model, that priced a 36-of-48 segment as all 48 and a privacy boomerang's
two end layers as the entire model: such a node could never serve ANY part of a
model it could not hold whole, which is the case pipeline parallelism exists
for.

Three things a change here must keep.

- **One worker can hold several segments.** Its `models` map is keyed by
  `(layer_start, layer_end, tp_rank, tp_size)`, so `charged_segments` records
  what has been paid for and `charge_additional_segment` weighs a range the
  first time it is asked for. `add_reserved` ACCUMULATES; the overwrite it
  replaced was correct only while a spawn charged the whole model regardless.
  **The spawn path records its own segment** — the fast path is the common path,
  and without that record every later forward for the same range re-charges it.
- **Nothing restates the estimator's arithmetic.** `segment_cost_curve` gets
  `(fixed_mb, per_layer_mb)` by pricing a one-layer and a two-layer segment
  through the estimator itself and differencing them, so the planner's bound,
  the incremental charge and the loader cannot drift. The estimate is affine in
  the layer count, which is why two points determine it.
- **A refused additional range is a 503**, the answer that fails over. It
  deliberately does not reclaim memory first: a first segment is worth evicting
  an idle model for, a second range on a worker already serving is not
  obviously, and reclaiming would re-enter `unload_model` under the spawn lock.

`Some(0)` from the bound still moves one layer (`cap.max(1)` in
`route_shortest_path`), so a privacy end can always be served and the loop
terminates.

**The general rule**: asking the gate after the decision only converts a bad
plan into an error. And when a struct's own field documentation describes a
generality — "THIS segment, not the whole model" — check what its callers
actually pass.

**The bound must read what the gate reads, when the gate reads it (2026-10-15,
#250, report #036).** The fresh-worker split (`fresh_run_layers_for_planning`)
was asked of a card reading the last admission had stored and never of the
RAM admission its processor share goes through, so with another program
holding most of the card the plan put a 30B here whole and the spawn refused
it — the very conversion of a bad plan into an error this section exists to
prevent. The plan now reads the card live where a spawn could follow and
weighs the processor share against the same requester's cap. Evidence and
tests: `docs/invariants/memory.md` § "A model is admitted against the card as
it stands NOW".

**Moved from `arch-scheduling.md` § "The component that will refuse must be asked while the plan can still change" (rules-file trim):** On a card that bound is what a RUNNING worker can ADD — the card alone; the card/processor split is a fresh worker's, for ONE run of layers: **`fresh_run_layers_for_planning`** → `NodeCandidate::fresh_run_layers`, held to one run by the search (`parallax::local_fits`) and by `local_can_hold_every_layer` (#234), and proposed as a split point at both ends of each range this node holds (`route_over`'s `fresh_run_of`, the same closure as the vertex filter — else a run that wide existed only where another holder's boundary fell, #354 (b)), offered only where the spawn would admit its processor share for the same requester (#250) — the whole model's split, else the widest SEGMENT run whose processor share it would admit at BOTH ends of the model (2026-10-25: a 70B's whole-model split never fits, so this node was offered its card alone).

From the rules file (moved 2026-11-29):

- **`ModelProcessPool::max_hostable_layers_for_planning`** (+ `held_layer_ranges_for_planning`) bounds the LOCAL node from the loader's own estimator, on the device the LOADER would use — never `serves_on_cpu` (#444 vs #129); `None` = unknowable, never "no room".
- **`process_pool::segment_weights`** prices the segment the worker will map (#342).
- An idle worker of the model gives its memory to that run (`a_fresh_spawn_fits_in_place_of_the_worker`, #350).

## A split leaves room for the model that guesses for it (2026-10-14, #275)

### What it replaced

The drafter of speculation across computers (`pipeline::engine_drafter`, a
model this node holds whole) was chosen by size alone and asked for memory
only at its spawn, as a guest that takes what stands free (`Tenancy::Guest`).
The planner had already given this node's memory to the target's layers. On a
node with no card holding Qwen3-30B-A3B shards 0-9 beside a peer holding
10-19, the plan put 28 layers here (6,967 of a 7,995 MB budget), and Qwen3-1.7B
(2,899 MB: 1,743 of weights, 896 of cache at 4,096 positions) was refused on
every request — "DSD: the drafter failed", `proposed=0` — so every reply went
unguessed, with a refusal in the log each time. A card build put the layers on
the card, the drafter fitted beside them, and the same split ran twice as fast
(#273), which is why it showed only without a card.

### Measured (`share.sh`, 2026-10-14, processor-only build of `0c0d0723`, live node stopped, safety kit)

Qwen3-30B-A3B Q2_K split between this node and a peer with an RTX 3060 in
Australia (~330 ms), three prompts per arm, each arm on a freshly started node,
in the order H Q X X Q H, replies identical in every arm:

| Arm | Here | Drafter | tok/s (wall, incl. prompt) |
|---|---|---|---|
| H | shards 0-9 (28 layers) | refused for memory | 2.79 2.68 2.75 · 2.78 2.77 2.99 |
| Q | shards 0-4 | beside them: α 0.85-0.88, γ 6-7, 76-85 ms a guess | 6.32 4.51 4.88 · 5.51 3.98 5.82 |
| X | shards 0-4 | forced off (`SWARMLLM_FAULT_DRAFT_FAIL=1`) | 2.47 2.66 2.78 · 2.45 2.67 2.71 |

X ≈ H: the smaller share here is worth nothing by itself; the room it leaves is
worth ~1.9×. Without the X arm the gain would have been credited to moving
layers onto the peer's card.

### The rule

Two halves.

1. **The drafter is chosen only if it would load now**
   (`ModelProcessPool::guest_fit`, asked by
   `engine_drafter::engine_drafter_for`): the guest's own way through
   `get_or_spawn_once`, charging nothing, with the same arithmetic
   (`card_verdict` / `ram_verdict`, which `admit_to_gpu` / `admit_to_cpu` now
   call) and placement (`guest_charges_ram`). One that would not gives way to a
   smaller sibling, or to none. A/B `SWARMLLM_DRAFTER_ADMISSION=0`.
2. **Where this node cannot hold every layer, each planner first plans with
   room left for the drafter** (`PipelineScheduler::candidates_leaving_room_for_the_drafter`
   → `ModelProcessPool::max_hostable_layers_beside_guest`): this node's bound
   cut to the most layers after whose load the drafter's admission still says
   yes — against the cap its spawn uses: that of the request it guesses for
   (`process_pool::drafter_requester`; the swarm's for every request before
   #351, 2026-10-26). It is
   tried ONLY where every peer is held to what it offers: parallax's first
   rung (`CapacityBound::Everyone`) and greedy's strict pass
   (`greedy_assign_beside`). No route that way and each plans exactly as
   before. A/B `SWARMLLM_DRAFTER_ROOM=0`.

**Why only there, measured the hard way** (`room.sh`, 2026-10-14, the live
swarm, live node stopped). The first version tried the cut where it is now and
on a run of six arms it never fired — the Australian peer then offered too
little for any strict plan, every split came from greedy's relaxed pass, and
all arms ran 2.5-3.3 tok/s alike. Taking that for the cut being too timid, a
second version tried it on every rung and pass that bounds THIS node, the cut
holding its bound through greedy's relaxed pass. Its first plan came from
`PeersAtCeiling`: 14 layers here, 34 on the peer, which offered fewer than 20.
The peer refused (`gpu-kv-budget-exhausted`, no room for the conversation's
cache), the re-plan — that peer barred — found no route, and **the reply was
lost** where the uncut plan would have answered at 2.7 tok/s. A relaxed rung
holds a peer to what it could EVER hold, not what it offers now; the gamble is
taken because there is otherwise no plan (§ "The relaxation is scoped to the
figures that are actually unreliable": a figure "must never make a routable
request fail"). The cut always has another plan, so it may spend only what is
offered. Later in that run the peer offered enough (the cut fired at
`Everyone`, which holds peers to their offers): 6.94 / 4.10 / 5.09 tok/s with the drafter beside 14 layers (α
0.85-0.89, 85 of 102 guesses kept on the first), against 2.45-2.69 for the
same arm earlier, uncut.

**Two plan shapes for one model is what the cut adds — and that exposed a gap.**
After a cut plan the peer holds [14..48); an uncut plan (the cut switched off, or
not possible that request) asks it for [28..48), which its exact-key worker
would load as 20 new layers. Every such request was refused (`room.sh` runs 2
and 3: the `SWARMLLM_DRAFTER_ROOM=0` arms never answered). Fixed where the plan
is made, not by avoiding the second shape: a rung with no route is retried with
the parts that meet held ranges, so the held [14..48) is planned — § "Room for
more layers is not room for the layers already held", the peer half. Live (run
4, the arm that never answered, first): `parallax routed by meeting the ranges a
machine already holds rung=Everyone segments=[(0, 14), (14, 48)]`, 6.50 / 4.05 /
5.69 tok/s, the drafter admitted beside the 14 layers; the cut arm after it
6.55 / 4.01 / 5.75.

The drafter stays a guest — it still never reclaims anything. vLLM's answer to
the same conflict is to plan draft and target memory together, up front
(vllm-project/vllm#14067); the planner's local bound is the only up-front plan a
swarm node has, so that is where the drafter joins it.

### The room is the reply's cache, not a typical conversation's (2026-10-15)

**What it replaced.** The room left, the choice and the spawn all priced the
drafter's cache at `ADMISSION_KV_CONTEXT` (4,096 positions) whatever the reply:
896 of Qwen3-1.7B's 2,899 MB, for a chat whose prompt and first reply quantum
fill 1,024. A tenant's load is right to charge a typical conversation — it will
serve ones not seen yet — but a guest is loaded for ONE reply whose prompt is in
hand. The surplus came out of the target's layers: the cut held this node to 20
layers of Qwen3-30B-A3B where 23 leave the drafter its reply's room — three
layers more the peers had to offer before the cut had any route.

**Research.** SmartSpec (arXiv 2406.14066, the source of the γ = 0 rule) gives
the drafter as many cache slots as the target; vLLM allocates both models'
blocks per token from one pool. Here the target is admitted per request at its
prompt plus one reply quantum (`model_worker::admit_prompt_over`) — and the
drafter's own worker already admitted exactly that at its first call
(`handle_draft` → `ensure_room_for_prompt`). Only the load charge was 4,096.

**The rule.** `vram::KvCharge` says what a load's cache is charged for:
`Typical` (a tenant, and a plan with no prompt in hand) or `Conversation(n)`.
`n` is `model_worker::drafter_cache_positions` — the prompt and the reply's
reserve in whole quanta, its margin above every γ a check can ask
(`DRAFT_MARGIN_POSITIONS` > `MAX_GUESSES_PER_CHECK`, asserted at compile time),
the planner's (no reply budget known) never below the spawn's. It reaches the
spawn on `Tenancy::Guest { conversation }` (`IpcDraft::conversation_positions`),
the choice through `engine_drafter_for(.., conversation)` (`dsd.rs` tokenizes
first) and the planner through `candidates_leaving_room_for_the_drafter(..,
prompt_tokens)`. **The worker's grant does not shrink**:
`record_cpu_kv_budget` is the charged cache plus `RamBudget::headroom_after`,
whose two terms both fall by exactly the charge, so a later, longer reply may
grow the cache as far as before. A/B `SWARMLLM_DRAFTER_KV_CHARGE=typical`.

**Measured.** Live (`charge.sh`, 2026-10-15, processor-only release build, live
node stopped, safety kit, Windows up 48.8 h): on the real request the planner's
debug line read `room_for=23 … drafter_cache=Conversation(1024)` where the same
model planned without a prompt read `room_for=20 … Typical` — the predicted
three layers (672 MB at ~227 MB a layer). The speed A/B did not run: the
Australian peer refused even the uncut 20-layer share that hour ("0 MB available
for conversations"), so every arm failed alike. `~/swarmllm-275/charge.sh` (R vs
T, the peer narrowed to shards 7-19 and 8-19) is the rerun when it offers room.
Rerun the same morning against peer `aa3d1e66` (`beside.sh`'s R7/T7 arms, peer
narrowed to shards 7-19 = layers 20-48): the cut was computed as predicted
(`room_for=23` R, `room_for=20` T), but neither cut had a route at
`CapacityBound::Everyone` — the peer held 28-48 loaded (`new_layer_room=16`),
and its charge for 20-48 (8 new layers, the held layers' cache per #99, our
margin; not decomposed further) did not fit — so every plan ran uncut (local 0-28),
the drafter was rightly not chosen beside 28 layers, and R and T ran alike
(2.75-2.81 tok/s, first request 47.4 vs 48.0 / 47.7 s). The arm pair cannot
answer until a peer offers the cut's layers past the margin; the remaining arms
were stopped as unanswerable.

### The drafter is judged beside the layers its plan loads (2026-10-15)

**What it replaced.** The choice asked "would the drafter load NOW" — but it
loads after the target's layers here (`dsd.rs` reads ahead only once they are
held), so on a cold start it was weighed beside the layers loaded so far: none,
or a smaller range a worker held. Seen live: Qwen3-1.7B chosen beside 14 held
layers of Qwen3-30B-A3B, the plan grew them to 28, the drafter's spawn was
refused, and that reply ran with no guessing at all ("the drafter failed —
finishing this reply without guessing ahead") — the slowest regime, slower than
the n-gram loop a refused choice falls back to. The planner's cut prevents it
only where it fires; an uncut plan (no strict route, or `SWARMLLM_DRAFTER_ROOM=0`)
was the gap.

**Research.** vLLM loads the drafter beside the target before it measures the
memory left for caches (v1 `GPUModelRunner.load_model` → `drafter.load_model`,
then `Worker.determine_available_memory`) — it never judges one model's room
before the other's load. Here the loads are per request and in order, so the
equivalent is to judge the drafter against the memory the target's load will
leave.

**The rule.** `engine_drafter_for` takes the plan's ranges for this node and
their requester (`TargetHere`, built in `dsd.rs` from the assignment and
`pipeline::worker_requester`) — REQUIRED, so no caller can ask the old question.
`ModelProcessPool::guest_fit_beside` asks the spawn's question
(`guest_fit`) and then the planner's own: do the layers the plan
ADDS here (`layers_added_by` against `held_layer_ranges_for_planning`) fit within
`max_hostable_layers_beside_guest`? A plan the planner cut passes by
construction — its room is priced at the whole reply reserve, never below the
request's (`a_drafters_charge_covers_its_first_calls_admission`). Where it
cannot say (card plans, a drafter already loaded) it answers as before. A
refusal gives way to a smaller drafter, or to the n-gram loop. A/B
`SWARMLLM_DRAFTER_BESIDE=loaded`.

**Measured** (`~/swarmllm-275/beside.sh`, 2026-10-15, processor-only build of
`43600800`, live node stopped, safety kit; this node pretends shards 0-9 =
layers 0-28, peer `aa3d1e66` 9-19 = 26-48, so the cut has no route and the plan
loads 28 layers here against a room of 23; each arm a cold start, N N O O
interleaved as N O O N). **Mechanism:** both N arms logged `layers_to_load=28
room_beside_drafter=23` → "not choosing it" on the first request, which then
ran the n-gram loop (`ngram-only: complete … payoff_x100=111-112`); both O arms
chose Qwen3-1.7B, its spawn was refused ("the drafter failed — finishing this
reply without guessing ahead", `proposed=0`). **First request, 96 tokens:** N
51.0 / 50.4 s, O 54.9 / 52.9 s (~3 s, or 6%, to the n-gram loop over no
guessing at all). Later requests are the control — both arms then weigh the
loaded layers and refuse alike: 2.65-2.93 tok/s in every arm.

### What a change must keep

- The drafter the planner leaves room for is the one the request then
  chooses: both come from `engine_drafter::chosen`, which differ only in
  the admission filter.
- The cut is a first attempt, never a bound the ladder keeps — a drafter is
  worth layers, not a request — and only within what every peer OFFERS. Never
  on a rung or pass that relaxes a peer's bound.
- Not applied where this node runs the whole model (`local_runs_whole_model`),
  so a cut can never turn a local generation into a split.
- **On a card the room is left on the card** (#275 (4), 2026-10-22). Until
  then a card plan was not cut: the target's layers filled the card, the guest
  went to the processor, and a split's trees — which pay only with the drafter
  on a card (+41-44% on the real link, § "A split checks a tree of guesses") —
  stood aside. `max_hostable_layers_beside_guest` now leaves the guest's CARD
  footprint free on a card plan (`local_layers_leaving(.., true, .., Some(mb))`:
  what stands free after the layers, no reclaim counted, as the guest's own
  `card_verdict` will weigh it), where the guest may use the card at all
  (`spawn_may_take_the_card`, the room-free half of `guest_charges_ram`). A
  fresh worker's card/processor split (`fresh_run_layers`) fills the card
  whatever the room, so its offer alone calls for the cut and the cut withdraws
  it (`leaving_room_here`, which now decides and builds the cut, never raising
  this node's room). A card plan past the room still has a drafter where system
  memory takes it (`guest_fit_beside`), as every card plan did
  before. SpecExec (arXiv 2406.02532) makes the same trade on consumer cards:
  the drafter keeps the card, the target's layers go elsewhere. Tests:
  `room_is_left_on_the_card_beside_the_layers_for_their_drafter`,
  `a_fresh_card_split_gives_way_to_the_drafters_room`.
- Measured on the real link (2026-10-22, `~/swarmllm-318/cardfill275q8.sh`:
  Thailand↔Australia ~411 ms, Qwen2.5-Coder-7B with this machine holding
  shards 0-5 and its card capped at 4,000 MB, the peer's RTX 3060 held to
  shards 2-7, the Q8_0 0.5B drafter at 966 MB; arms alternating by node start):
  with `SWARMLLM_DRAFTER_ROOM=0` the plan put 22 layers here (20 on the card),
  the drafter on the processor (17.6 ms a guess) and no trees ran — 5.22/5.47
  tok/s at 160 tokens, 5.97/5.87 at 400; the default was cut ("Leaving room
  beside this node's layers for the drafter", `room_for=Some(16)`,
  `fresh_run_withdrawn=Some(28)`), the drafter loaded on the card (5.4 ms a
  guess) and trees ran — 7.85/11.05 and 9.13/9.94. **Only that first pair
  compares the cut**: the peer then still held layers 6-28, and both settings
  planned 0-6 here with the drafter on the card (~10 tok/s each) — the held-layers
  residual below, seen from the far side. With the fp16 copy (2,991 MB, its F16
  weights widened to f32 at load — FUTURE_WORK #308) the room was 4 layers,
  short of the 6 this node had to hold, so no plan took the cut and every arm
  ran the card-filling plan (3.3-3.4 tok/s).
- Residuals: a target worker that already HOLDS the layers keeps them (held
  layers cost the plan nothing), so the room appears from the next cold load;
  of one model's copies the drafter is the one that reads the fewest bytes
  (`largest_that_can_draft`: Q4_K_M before Q8_0 before fp16), so the room a
  card leaves is the smallest copy's — whether a Q4_K_M 0.5B guesses as well as
  the Q8_0 is unmeasured (#134 item 3, a device-aware choice); a swarm whose peers offer too little for any strict
  plan gets no room, by design (the drafter is then not chosen where the plan
  leaves it none).
- Tests: `whether_a_drafter_would_load_is_asked_without_loading_it` (the probe
  and the spawn's guest admission agree, beside 6,967 MB and 3,000 MB),
  `a_loaded_drafter_is_asked_about_its_own_range`,
  `room_is_left_beside_the_layers_for_their_drafter` (the bound is exactly the
  most layers the drafter still fits beside; one more is refused) — the first
  and third red with the mechanisms off ("30 beside the drafter, 30 alone");
  `the_drafters_room_is_only_taken_from_what_the_peers_offer` (offered 40, the
  room is left; offered 5, the relaxed pass plans exactly as uncut — red on the
  every-rung version, 10 layers here against 48).
- The room, the choice and the spawn price ONE figure for the drafter's cache
  (`drafter_cache_positions`), the spawn's never above the room's.
  `a_drafter_is_charged_the_cache_of_its_reply` (1,024 positions charge 672 MB
  less; the room grows; the spawn's own charge agrees at its edge — red with the
  spawn charged typical: "agrees beside 21 layers", and with the estimator
  ignoring the conversation: 0 vs 672),
  `a_drafters_charge_covers_its_first_calls_admission`,
  `a_smaller_drafter_charge_leaves_its_worker_the_same_room` (red with the grant
  priced typical: 2,938 vs 3,610 MB).
- The drafter is judged beside the layers the PLAN loads here, never only
  those loaded now. `a_drafter_is_judged_beside_the_layers_its_plan_loads`
  (cold: yes up to the planner's room, no one layer past it, and the spawn
  after that load agrees; warm: held layers add nothing) — red with the plan
  ignored: "a plan loading 22 layers here", true where the spawn says false.

### The room's plan is priced against the plan without it (2026-11-16, #463)

The cut's plan used to run whenever it routed — "a drafter is worth layers, not a
request", and the planner never priced the trade. On the real link (`real_link_f460end`,
2026-11-15, 21:09Z) one first request after a start, the cut at 25 of the 26 layers held
here, was planned `[0..24)` here, `[24..25)` on a computer 263 ms away, `[25..26)` here
again, then Australia: two extra 263 ms crossings a round for one layer, 2.1 tok/s. The
next request planned the plain `[0..26)` + Australia and ran with the drafter beside it
after all (42.7 tok/s once placed on the card) — the room is the planner's estimate, and
an estimate errs. 1 of ~35 first plans that night.

**`scheduler::the_plan_beside_the_drafter`** now chooses, on the rung where the cut is
tried (parallax at `CapacityBound::Everyone`, greedy's strict pass — never against a
relaxed one): the cheaper by `parallax::chain_cost_ms`, equal prices keeping the room.
The trap it avoids: every candidate carries the drafter's yield for a split
(`pipeline::split_yield_prior` asks that a drafter is HELD, never that it fits), so priced
as it stands the plain plan always looks cheaper — more layers here, fewer crossings, the
same guesses. A plain plan charging this node more than the cut's room
(`NodeCandidate::layers_charged`, the search's own charge) leaves the drafter none
(`guest_fit_beside` asks the layers the plan loads here), so it is priced at a token a
round (its candidates' `split_tokens_per_round` and far-tail figure dropped — `None` is
`rounds_entered`'s every-pass answer); one inside the room keeps the yield. Logged
"costs more than the plan without that room" with `room_plan_ms`, `plain_plan_ms`,
`plain_leaves_room`. A/B `SWARMLLM_DRAFTER_ROOM_PRICED=0`.

Contributor (1) of the entry — this node may appear twice in a chain that is not the
both-ends route (the capped-bit mask's exemption, gotcha #481) — is left: a node holding
two disjoint ranges with a peer between needs it, and the price now catches the costly
case. Prior art: llama.cpp's `--fit` fits the draft model and its context with the target,
room first (`common_fit_extra_model`, read 2026-11-16); no system found weighs the
reservation against the plan without it.

- `a_plan_leaving_the_drafter_room_runs_only_where_it_is_the_cheaper` — the #463 shape:
  the detour through 263 ms loses to the plain plan even priced at a token a round; a
  plain plan inside the room keeps the yield and wins without the detour (a far end from
  layer 25); the control (the third computer at 1 ms) keeps the room's plan — red with the
  plain plan priced at the drafter's yield (2026-11-16). A chain driven from here pays one
  round trip a peer visited, so `[0..25)` + the third computer's `[25..26)` + the far end
  costs exactly what the detour does, and the tie keeps the room.

**A plain plan leaving the drafter no room is priced at what the model's splits yielded
WITHOUT it** (2026-12-17, gotcha #1323) — no longer at a token a round. The 27B on the
real fleet (`~/swarmllm-gate/n1217/swap1322/`, six fresh starts on main's build): the
room's plan (`[0..1)` here, AU `[1..64)` with 21 of its layers on its processor) ran the
2B drafter's flow, 160 tokens in 282 round trips waited, 3.5-3.7 tok/s, 46 s; the plain
split (`[0..21)` here, AU the rest) had no room for the drafter and ran the n-gram loop
with the block drafter, 160 in 51-52 rounds, 5.7-5.9 tok/s, 27-30 s. Priced, they were
37.9 against 36.4 s: the plain plan at a token a round, the room's at the far tail's ONE
figure, which pooled both guessers (0.57 and 3.1 a round, floored to 1). So the planner
chose between them by load price and warmth, not by what they write.

Now a finished split is kept under the guesser that RAN it (`split_rounds::SplitGuesser`):
`WithoutTheDrafter` — a model the planner leaves a drafter model room for
(`scheduler::engine_drafter_room_for`, the room plan's own question) guessed without it
(`PipelineExecutor::drafter_guessed` unset: neither `try_dsd_distributed` nor
`try_speculative_distributed` returned the reply — a plain plan with no room, or the pace
arbiter giving the run to the loop), kept apart per head and tail, measured only (no
prior, no exploration) — or `AsPlanned`, every other split, under the keys every figure
was kept under, read for every candidate and explored as before. **The arm is decided by
the room the plan made, never by whether a drafter may guess**: the first cut asked
`split_yield_prior`'s question (`drafter_may_guess_for`, which needs
`speculation_can_roll_back`), false for a recurrent target whose drafter guesses only in a
flow, and the 27B's five plain replies on the fleet (05:24-05:41Z, `swap1323/`) went to
the drafter's figure — its far tail 1.05 → 1.20, the arm without it empty, the room
priced 44.4 against the plain 36.1 s with the switch on and 44.2 against 35.7 off. The
candidates carry that arm (`NodeCandidate::yields_without_the_drafter`); the no-room
branch of `the_plan_beside_the_drafter` prices on it and clears `guesses_only_in_a_flow`
— a loop's yield is no flow's, so #1321's all-on-card line does not hold it. Nothing
measured without the drafter: `None`, a token a round, exactly as before. A/B
`SWARMLLM_YIELD_BY_GUESSER=0` restores the build before on both halves (one figure, the
plain plan at a token a round).

Prior art: speculative decoding over several drafters keeps its figures per drafter —
MetaSD and BanditSpec choose among drafters as a bandit's arms, each with its own
accepted-token count; HedgeSpec (arXiv 2510.20064) scores every drafter apart. Taken:
one figure per guesser, never pooled. And, 2026-12-17, the bandit's exploration of the
second arm: measured only, the arm is empty on every fresh node, so its plain plan is priced
at a token a round against the room's drafter prior and may never run, never be measured.
`SplitRounds::without_the_drafter_prior_for_request` explores it on the tails' own doubling
schedule (the third request so priced, then the ninth, … up to every 64th; a re-plan of one
request is answered the same; never once a tail of the arm is trusted; never a split starting
on another computer), asked in `gather_candidates` only where `engine_drafter_room_for` leaves
the drafter room, with a `DIAG: a plain plan leaving this model's drafter no room is priced
OPTIMISTICALLY` line.

**The trial is a pull only for a drafter that guesses ONLY in a flow (2026-12-19,
`scheduler::plain_plan_is_tried`, `using` REQUIRED by `without_the_drafter_prior`; A/B
`SWARMLLM_PLAIN_TRIAL=all`).** A drafter that also checks streams (`DrafterUse::Anywhere`)
still guesses in a plain plan, from the processor, so the trial measured a processor
drafter rather than the arm, and it could not be undone. On the real link at ~300 ms
(`~/swarmllm-gate/deep/fr/real_link_readme353f`, v0.3.353, Qwen2.5 14B with the 1.5B
drafter, two arms of twelve replies):
- the third request was explored, with the plain plan's load waived;
- this node's share grew `[0,8)` → `[0,26)`, and the idle drafter's card memory was
  reclaimed for it (`Freeing graphics memory from an idle model`);
- the drafter came back on the processor (`draft_ms_each` 46 against 1.0), and a guest
  live there answers `max_hostable_layers_beside_guest` with `None`, so the room plan was
  never priced again;
- every later reply streamed at 4.1-5.5 tok/s of prose and 9.1-11.0 of code. The two before
  the trial flowed at 11.9 and 13.1.

The v0.3.343 run of the same rig (12-13, before the trial existed) kept `[0,8)`-`[0,10)`
and the drafter on the card for all twelve replies. The trial stays for a flow-only
drafter, the 27B it was built for, where a plain plan truly runs without the drafter (the
n-gram loop and the block drafter) and measured faster.

The lock-in under it is still open: a held range is never given back for a drafter's room,
and a guest live on the processor is never re-asked for the card. It is FUTURE_WORK #633.

**A drafter already live keeps its memory (2026-12-19, gotcha #1340,
`ModelProcessPool::max_hostable_layers_beside_live_guest`, `GuestIs::Live`; A/B
`SWARMLLM_LIVE_DRAFTER_ROOM=0`).** Narrowing the trial did not hold the 14B on the real link
(`real_link_ab354f`, arm 1 on `12be01ab1`):
- three replies ran `[0,8)` with the drafter on the card;
- the fourth request, explored by the split's own tails (`prior_for_request`, 8.0 a round,
  its load waived), grew `[0,8)` → `[0,26)` and reclaimed the drafter.

Two things combined there:
- `max_hostable_layers_beside_guest` answered `None` for a live guest ("its memory is
  charged"), so no cut was made and the room plan was never priced against the plain one;
- this node's own bound counted the idle drafter's card as room to reclaim (25 layers), and
  the plain search priced the bigger share at the DRAFTER's yield.

Now a drafter live where the layers are planned gets the cut too: the room beside it with no
reclaim, and a zero is a cut, "keep what is held". `the_plan_beside_the_drafter` then prices
a plain plan that takes its memory at the yield measured without it.

Kept: the split rung never takes a drafter (`split_reclaim_eligible`); the growth's first rung
does (`free_vram_for_admission`), which is what a plain plan the planner CHOSE needs.

**Measured 2026-12-19 10:02-10:36Z** (`~/swarmllm-gate/field354/ab354g.sh`, main `9adf3f94e`'s CUDA build, AU
`aa3d1e66` at ~300 ms, Qwen2.5 14B with the 1.5B drafter on this card, ABBA, 13 requests an arm):
- fix (arms 1, 4): this node held `[0,8)`/`[0,9)` every time and the drafter was on the card 26 of 26 times. All 26
  replies flowed, and the live cut was logged 24 times. Code ran 25.9-34.0 tok/s and prose 9.7-15.1.
- `SWARMLLM_LIVE_DRAFTER_ROOM=0` (arms 2, 3): request 4 grew to `[0,26)` in both arms, and the drafter was reclaimed
  once each and sent to the processor. 20 of 26 replies streamed: after the switch code ran 11.6-11.7 and prose 5.4-6.2.

Prior art: llama.cpp's server loads its draft model once beside the target, with its own
`-ngld` placement, and never trades it for the target's layers while it serves.

Prior art: bandits with switching costs (Dekel et al., STOC 2014) and conservative bandits
(Wu et al., ICML 2016) — a pull that changes the state the other arm needs is not a free
sample.

- `a_live_drafter_keeps_its_room_and_a_plain_plan_past_it_is_priced_without_it` — beside a
  live drafter a room of 0 is a cut, and the plain plan growing `[0,8)` to `[0,26)` loses to
  the room's plan; beside one still to load, 0 is no cut. Red with the `GuestIs::Live` arm
  taken out. `a_live_drafter_keeps_its_memory_in_the_room_beside_it` (`process_pool`) — the
  room beside a live drafter leaves out the memory the target's bound counts as reclaimable.
- `the_plain_plan_is_tried_only_for_a_drafter_that_guesses_only_in_a_flow` — twelve real
  requests of a model whose drafter also checks streams are priced measured only; a
  flow-only drafter's third is explored. Red with the `using` check taken out (request 3
  explores).
- `a_split_guessed_without_the_drafter_is_kept_apart_from_the_drafters_figure`
  (`split_rounds`) — the 27B's 282 and 52 rounds: the drafter's figure keeps its own (1.0
  floored), the arm without it reads 3.08; one record is not trusted; it moves no
  exploration. Red with `SWARMLLM_YIELD_BY_GUESSER=0`.
- `an_untried_arm_without_the_drafter_is_explored_on_the_tails_schedule` (`split_rounds`) —
  requests 3 and 9 of nine explore, a re-plan moves nothing, an explored far head is never
  priced, a trusted arm is never explored again. Red with the schedule answering "measured
  only".
- `a_plain_plan_leaving_the_drafter_no_room_is_priced_at_its_own_guessers_yield` — the
  #463 control (third computer at 1 ms) chooses the plain plan at 3.1 a round, for a
  flow-only model too where the plain plan's 26th layer here runs on the processor; with
  nothing measured the room still wins. Red with the switch off, and (the flow-only half)
  without the `guesses_only_in_a_flow` clear.

Residual: the room's plan of a FLOW-ONLY model is priced at the drafter's figure though
the pace arbiter may give its run to the loop; the price could read the better of the two
arms there.

**Moved from `arch-scheduling.md` § "A split leaves room for the model that guesses for it (2026-10-14, #275)" (rules-file trim):** **A route that way is PRICED against the plan without the cut on the same rung** (**`scheduler::the_plan_beside_the_drafter`**, #463): the cheaper runs, a plain plan charging this node past the room priced at a token a round — the candidates' split yield is the drafter's whatever the room (`split_yield_prior` asks only that one is held); taken because it routed, the cut sent ONE layer through a computer 263 ms away and back.

### A model with no engine drafter leaves room for its BLOCK drafter (2026-11-19, #481 (3))

The cut was only ever for an ENGINE drafter — a separate model, `pipeline::drafter_to_leave_room_for`.
Qwen 3.5's families take none (their recurrent state cannot be taken back by one), so their split's
guesser is the block drafter (DFlash) loaded INTO the first segment's worker, and nothing in the plan
left it room. **Measured on the live node 2026-11-19 14:57Z (v0.3.300, `~/swarmllm-gate/tier_1119n`)**:
Qwen3.6-35B-A3B split here `[0,14)` + Australia `[14,40)`; the 8 GB card held 547 MB of budget beside
the 14 layers, the drafter takes 1,172 MB with its cache and borrowed head — `block drafter not
attached: it does not fit beside one conversation`; the reply ran **159 rounds for 160 tokens** while
the plan was priced at **2.30 tokens a round** (the far tail's code figure, kept by splits WITH the
drafter that morning): 9.4 s predicted, 37.3 measured.

**Now**: where no engine drafter is chosen, `candidates_leaving_room_for_the_drafter` cuts this node's
bound by the block drafter's charge — **`pipeline::block_drafter_room_mb`** (its weights and whole
cache off its header, `split::block_drafter_charged_beside_a_first_segment`, plus `output.weight`'s size,
0 where the head is the token table) through **`ModelProcessPool::max_hostable_layers_beside_bytes`**
(the device the layers are planned on, the first range as its spawn charges it). Everything after is
the engine drafter's: the cut's plan is priced against the plain plan on the same rung, and a plain plan
charging this node past the room is priced at a token a round (`the_plan_beside_the_drafter`) — so the
plan that left the drafter no room is never again priced at the drafter's yield. The worker's own check
(one conversation beside it) keeps the last word. Test
`room_is_left_on_the_card_beside_the_layers_for_their_block_drafter`.

**With no block drafter held, the file's own guess head gets no room — measured, the room NOT shipped**
(2026-11-19, #481 (3c)). A Qwen 3.5-family split's other guesser is the next-token block the file carries
(#425 (a)); `split_yield_prior` prices every split at its yield once `split_guess_head_here` (the file and
its parts), whatever room the plan leaves it, and `block_drafter_room_mb` answers `None` without a block
drafter on disk — so no cut, no plain-plan pricing. **Main, fresh start, 19:20-19:26Z
(`~/swarmllm-gate/tier_1119m`)**: Qwen3.8-27B planned `[0,21)` here + Proxmox `[21,24)` + Australia
`[24,64)`; the 227 MB block was refused at the load (`next-token-prediction block (a guess head) …
on_card=true loaded=false`: the card's conversation budget beside 21 layers was ~166 MB, the load takes the
block only up to a quarter of it), the guesser stopped (`no block drafter or guess head beside this
segment`), and the replies ran **129 and 134 rounds for 160 tokens** (1.2 a round) against the **2.16 /
1.97** priced — 17.0 s predicted, 45.3 s measured — at 3.3-3.5 tok/s, one attempt each.

**The room, tried (`tier_1119q`, 20:07-20:18Z, patch `~/swarmllm-gate/tier_1119q/guess_head_room_aside.patch`)**:
the same cut for the head (four times its block's card bytes, the load's own rule shared by both ends) fired
(`guesser_mb=912 room_for=17 room_without_it=24`), and the plain plan, priced unguessed past the room, won
54.5 s against 59.1 — `[0,21)` here + Australia `[21,61)` + Proxmox `[61,63)` + `[63,64)` HERE. That tail is
#481 (5)'s open failure (`1 layers 63..64 … need about 261 MB more`); the re-plans then met Australia (on
v0.3.300, without `busy_beside`) refusing this request's own earlier attempt as "a conversation now", and
the first request FAILED after five; the next two answered at **0.96 and 1.0 tok/s, five attempts each**,
through Italy. Honest pricing alone moves the 27B onto routes the tail problem breaks, so it waits for
#481 (5)'s tail (a card worker's charge reconciled, then the honest tail price) — and is measured again then.

From the rules file (moved 2026-11-29):

- Where this node cannot hold every layer, or its card is short and the search may cut its range (`scheduler::plans_room_for_the_drafter`, #3 (j1)), each planner FIRST plans with its bound cut to leave the drafter room (**`PipelineScheduler::candidates_leaving_room_for_the_drafter`** → `ModelProcessPool::max_hostable_layers_beside_guest`; `scheduler::leaving_room_here`): on the CARD where planned there (#275 (4)), else system memory — ONLY where every peer is held to what it offers (`CapacityBound::Everyone`, greedy's strict pass in `greedy_assign_beside`).
- The drafter is chosen only if it would load beside the layers the PLAN loads here (`guest_fit_beside`, `engine_drafter::TargetHere` REQUIRED), through ONE `engine_drafter::chosen`; room, choice and spawn price the REPLY's cache (`model_worker::drafter_cache_positions` → `vram::KvCharge::Conversation`).

## Room for more layers is not room for the layers already held (2026-09-24, #95)

**`NodeCandidate::held_ranges` + `layers_it_would_add` — the local node is
charged, per range, only the layers a segment would ADD to what its live worker
already holds.** `max_local_hostable_layers` is room for layers NOT yet loaded,
weighed against everything committed — this model's own resident worker
included — and that is correct for what it answers. It was being read as "how
many layers can this node run".

**What it broke.** Found at the .201 gate, present in every release before it:
GLM-4-9B on an 8 GB card whose card had refused the model. Request 1 priced the
local candidate at `max_hostable_layers=Some(30)` and split three ways — [0..2)
here, [2..14) on a peer's card, [14..40) here — and answered. It left the worker
holding those two ranges (28 layers, 4595 MB). Request 2, seconds later, priced
the same node at **`Some(0)`**: no room for more. Charged at their width, both
held ranges exceeded zero, no local vertex could be built, every capacity rung
failed `no valid source vertex`, the `LocalUnbounded` rung planned the whole
model here, the loader refused it, the re-plan did the same, 503. The split that
had just worked could not be planned again because the planner could not see
that its layers were already in memory.

**Why per range and not a bigger count.** The worker keys its map by the EXACT
range (`model_worker::ensure_model_loaded`), so what a segment costs depends on
its shape, not on how many layers are resident:

- a range it holds EXACTLY is a cache hit — nothing is loaded;
- a range that strictly contains held ones drops them BEFORE it loads, so it
  costs its width less what the daemon releases for them;
- a range CONTAINED in a held superset is read from disk a second time (report
  #021), as is a partial overlap — full width.

Crediting the resident COUNT would have let the search pick, say, [20..40) under
a held [14..40) — the peer being faster — and the worker would then load 20
layers a second time into memory that is not there. `process_pool::layers_added_by`
is the worker's three cases, once, and both the planner and the tests read it.

**Three things a change here must keep.**

- **`releasable_layers` is the recorded CHARGE, not the width.** The spawn
  records its first segment at zero MB (its admission already paid), so when a
  later range subsumes it the daemon releases nothing for it. Pricing the spawn
  range at its width would plan consolidations the loader then refuses — the
  planner and the loader must be answering the same question.
- **The DP prices a local RUN, not each local vertex.** `merge_contiguous` runs
  after routing, so [0..2) + [2..14) reach the loader as [0..14) — which may
  subsume a held range or not, and so costs differently from its parts. The DP
  carries `(local_base, local_run)` along the best path; the post-reconstruction
  check merges the same way before summing.
- **Held ranges are split points.** They were cut at boundaries some earlier plan
  offered, often a CAPACITY point that has since moved (a peer that is now warm
  reaches further), so without them the one shape a full node can still run is
  not expressible.

**The loader was fixed to match** (`charge_additional_segment`): it admitted a
consolidating range at its full width against a total still counting the ranges
about to be dropped. It now admits the net peak — see `docs/invariants/memory.md`
§ "A range that subsumes loaded ranges replaces them, before it loads".

**And the refusal fact now reaches the last rung.** `LocalUnbounded` exists so
the loader decides and its refusal names the shortfall; on a request whose
loader has already refused, planning past our bound again re-attempts that load.
Both places that could — the rung itself and the parallax-failure fallback's
`local_only_assignment` — now consult `local_memory_refused_for_request`. The
router reports the ORIGINAL itemised refusal when the re-plan fails, so the user
sees no difference except one fewer doomed load.

Also: a live worker on the same device has already paid the fixed terms, so
`max_local_hostable_layers` no longer charges them to a further range —
`charge_additional_segment` never did.

Tests: `a_split_this_node_is_already_holding_is_planned_again`,
`adjacent_local_segments_are_priced_as_the_range_the_loader_is_handed`,
`holding_part_of_a_model_counts_toward_holding_all_of_it`,
`a_replan_after_a_local_refusal_does_not_plan_past_the_local_bound_again`,
`a_consolidating_range_is_admitted_for_what_it_adds_not_its_width`,
`a_consolidation_that_does_not_fit_releases_nothing`,
`held_ranges_carry_what_the_loader_would_release_for_them`,
`a_live_worker_is_not_charged_its_fixed_terms_twice`,
`layers_added_by_mirrors_what_the_worker_loads` — nine fixes toggled off one at a
time, each turning its test red. ⚠ The refusal-arm test's first cut set
`set_ram_budget_mb` on a pool inside a real `SharedState`, which installs a live
budget provider that figure never reaches; both arms planned with the machine's
whole RAM and the control passed for the wrong reason. The fixture now asserts
its own premise (`max_local_hostable_layers == Some(0)`).

### The peer half (2026-09-24, #99)

**A peer is priced by the RANGES it holds when it says which they are.**
`ResidentModelLayers::ranges` (`#[serde(default)]`, additive: gossip is JSON and
nothing denies unknown fields) carries each range a peer's worker holds and what
its loader would release for it, published by `resident_model_layers` from the
same `ranges_held_by` the local planner reads — so a coordinator prices a peer's
loader by the rules the peer prices itself by. Petals routes on exactly this:
servers announce the contiguous block spans they serve.

**What it broke.** Measured while verifying #95: the live node held [2..14) of
GLM-4 and gossiped "12 resident". `PeerResidency::Layers(12)` credits those 12
to ANY range, so the plan handed it [10..22) — the same credit, a different
range — which its worker keys exactly and so had to load in full: 12 new layers,
refused, failed over to a public peer.

**The trap the fix had to avoid.** For peers `max_hostable_layers` means TOTAL
layers, resident included, and `delegation_target`, `standby_has_room`, the
greedy fallback and `cheapest_whole_model_peer` all read it that way — so it
keeps that meaning. Only the pipeline search gets the finer figure,
`PublishedRoom`: room for NEW layers (the Cold-shaped bound over the same free
memory, from the same call) and the prompt's KV share. `capacity_charge` charges
a range `added + ceil((width − added) × kv/(weights+kv))` — the bytes inequality
`added × weights + width × kv ≤ usable`, divided through by one new layer's
price. **The KV term is not optional**: a layer a peer holds has not paid for
THIS prompt, and dropping it re-opens gotcha #447 (a warm 6 GB card handed 24
layers of an 8,111-token prompt, dead in attention 22 s in). Held-range
endpoints are split points for peers too, so the held shape is expressible.

**A peer that publishes no ranges is priced exactly as before** — every build
before this one, and `WarmAmountUnknown` keeps its generosity.

**Evidence.** `a_peer_is_planned_the_range_it_holds_not_one_of_the_same_length`
carries its own control (the count-only pricing hands the peer a range needing
more than its 8 new layers) and goes red with the DP change toggled off —
measured: `(10, 30)` instead of `(2, 14)`. Also
`a_peer_that_publishes_its_ranges_is_priced_by_them` (gather: ranges read, total
unchanged, room = total − held), `a_layer_a_peer_already_holds_still_costs_this_prompts_kv`,
the publisher assertion in `held_ranges_carry_what_the_loader_would_release_for_them`,
and `a_residency_entry_with_or_without_ranges_reads_as_it_was_sent` (types crate).
**Live, two nodes of the new build** (`candle-cuda`, the TinyLlama split rig):
request 2's per-candidate line read the peer as `held_ranges=[(12, 22)]
new_layer_room=Some(22)` — published by its worker, gossiped, read by the
planner; request 1, before anything was loaded, read `[]` / `None`.
**Exercised on a split whose plan MOVES between requests (2026-10-14, #275's
rig) — and it failed with partial ranges off, the shipped default.** This node
held layers 0-28 with room for 39; the Australian peer held [14..48) loaded
(planned by a request that left room for a drafter) with room for 5 new layers.
A plan that kept 28 layers here asked the peer for [28..48): 20 NEW layers by its
exact-key worker, refused — for eleven minutes, every request, until the peer let
the range go. The held endpoints WERE split points, but with partial ranges off a
candidate is cut at split points only when it cannot take its whole range, so
this node (room to spare) was only ever its whole (0, 28) and the peer's held
range could not be reached. The #99 test above passes `partial_ranges = true`,
which is why it never showed. **Fix: `parallax::route_shortest_path` retries a
rung that found NO route with `route_over(.., meet_held = true)`** — each
candidate also offered the parts of its range ending or beginning at a held
endpoint, and its own held ranges — so 0..14 here + the peer's own [14..48) is
planned. Only on no route, so no route that exists today is re-cut (partial
ranges stay off for the hop-pricing reason in `parallax_partial_ranges`'s doc).
Tests `a_held_range_is_reachable_from_a_neighbour_with_room` (control: no route
without the retry) and `a_route_that_exists_is_not_recut_at_a_held_range`
(control: offered unconditionally, the vertices DO re-cut a slow node's whole
route). Live: see `room.sh`'s confirm runs in § "A split leaves room for the
model that guesses for it".

**A machine's OWN held range is a vertex on every pass; only the cuts in OTHER
ranges wait for a pass with no route (2026-10-18, FUTURE_WORK #3 (e)).** The
retry above bundled two kinds of vertex: a candidate's range cut at someone
else's held endpoint (a re-cut of a route that may exist) and the candidate's
own held range (the one shape it runs with nothing to load, cutting nobody).
Behind the retry, the second was invisible whenever ANY route existed. Measured
on the live swarm, Qwen3-30B-A3B (48 layers): an Italian peer held shards
[0..19) with a worker on [0..18); a Belgian peer held every shard with a worker
on [18..48), ceiling 30. Italy's whole [0..19) fits, so it was never cut, and
the plan was [0..19) + [19..48) — 29 layers Belgium's exact-key worker reads
again (`layers_added_by`: contained in a held superset). Delegated to Italy,
which re-planned onto the two held ranges, warm repeats were priced 84.9 / 90.3 s
(78-83 s of it `cold_load_ms`) and took 19.4 / 29.4 s; driven from here, the
same plan would have made Belgium load the 29 layers. Petals routes over the
blocks each server has LOADED (`sequence_manager.py`), never a span it would
load — the same shape.

A second fault put that plan on the riskiest rung. Belgium read
`new_layer_room=Some(0)`: its room for new layers (weights + this prompt's KV)
rounded DOWN, against a held range's charge — the reused layers' KV — rounded
UP to a whole layer. 30 held layers of a 25-token prompt carry ~1.5 MB of KV
against ~360 MB a layer, yet "under one layer free" refused the peer its own
range on `Everyone` and `PeersAtFaceValue`, and the plan went to
`PeersAtCeiling` ("a peer may refuse"). `PublishedRoom` now keeps the room
unrounded (`room_for_new_layers`, `usable_bytes_for_layers` shared with
`max_hostable_layers`) and `NodeCandidate::capacity_charge` returns the
fractional charge; whole-layer arithmetic for THIS node's running total reads
`layers_charged`.

**Evidence.** `two_peers_whose_workers_already_chain_are_planned_that_chain`
(the live figures): with the own-held vertices back behind `meet_held` it plans
`[(0, 19), (19, 48)]` on `PeersAtCeiling`, the live plan; with the room and
charge rounded it finds no route on `Everyone`. Both red, both restored green.
`a_peer_with_less_than_a_layer_free_still_runs_the_range_it_holds` (charge 1
of a 0.6 room when rounded). `a_route_that_exists_is_not_recut_at_a_held_range`
stays green: the re-cut it guards is a cut in ANOTHER candidate's range. Live
(`~/swarmllm-3e/check.sh`, the dev build as this node, 14:42-14:46Z): 5/5
answered, Belgium's room read 0.39 where the release read `Some(0)`, and a
held-range route was found on `Everyone`; the morning's exact shape had moved
on by then, so the test above carries its reproduction.

**From the rules file (moved 2026-10-02):**

**`NodeCandidate::held_ranges` + `layers_it_would_add`** charge a local segment
only the layers it would ADD to what this node's live worker holds, by the
worker's own exact-key rules (`process_pool::layers_added_by`) — never its
width, and never a resident COUNT. `max_local_hostable_layers` is room for NEW
layers; reading it as "layers this node can run" 503'd the second request for
every split this node had just served (#95). The DP prices a local RUN (what
`merge_contiguous` will hand the loader), held ranges are split points, and a
re-plan after the loader's refusal never plans past the local bound again.

**A peer that publishes its ranges (`ResidentModelLayers::ranges`) is priced the
same way** — `NodeCandidate::capacity_charge` against `PublishedRoom`'s room for
NEW layers, KV of reused layers included (#99). ⚠ **`max_hostable_layers` keeps
meaning TOTAL for peers** — four consumers read it so; only the search gets the
finer figure. A peer publishing no ranges is priced as before.

→ `docs/invariants/scheduling.md`

From the rules file (moved 2026-11-29):

- **`NodeCandidate::held_ranges` + `layers_it_would_add`** charge a local segment only the layers it would ADD (`process_pool::layers_added_by`), never its width; a run INSIDE a held range adds none, and no cold load, where its holder serves slices (`HeldRange::serves_slices`, #449: this node by `split::view::elastic_spans_on`, a peer only by `features::SERVES_SLICES`; `arch-worker-memory.md`).
- Other candidates' ranges are cut at held endpoints only on a rung with no route (`parallax::route_over(.., meet_held)`).

## The hand-off gate proposes; the priced search decides

`assemble_pipeline_for` no longer RETURNS the whole-model hand-off. When the
priced search is going to run — this node on its processor, `parallax_routing`
on, more than one candidate — the gate's plan is held in `hand_off` and the
search chooses; the plan is taken only where the search declined to price
anything (`ProcessorRouteVerdict::NoComparison`, or the search failing to route
at all), and never where it made a real comparison and this node won.

**Why.** A gate that returns before the search means the one case where the gate
is confidently wrong is the one case nothing checks it. Every routing defect of
the last three releases was an instance, each fixed by teaching the gate one
more thing the search already knew: **#447** chose a card 500 ms away over the
LAN cards it structurally could not see (they hold halves, so they are not
delegation candidates at all); **#478** priced `(0, num_layers)` while assigning
a boomerang's middle; **#479** vetoed a chain on a term the search does not use.
Three fixes in two releases converging on one structural fact — there were two
decision-makers for one decision, which is the shape `graphics memory has ONE
owner` and `the storage budget has ONE accountant` already name elsewhere in
this file.

**The search only recently became able to subsume it, and both preconditions
postdate the reasoning it replaced.** `gather_candidates` has priced the local
candidate at PROCESSOR speed since #444 (2026-09-03); `route_shortest_path` has
added split points at 1 and n−1 when this node holds every layer since v0.3.163.
The note on `boomerang_assignment` — "constructed rather than searched ...
nothing in its cost model knows the local node is about to fall back to its
CPU", verified 2026-08-18 — was true of a cost model that no longer exists. **A
comment recording a verification records the date it was true.**

Four things a change here must keep.

- **This must not become "never delegate".** The same peer offered the model is
  still taken when it really is the cheapest route — pinned by
  `the_whole_model_peer_is_still_chosen_when_it_is_genuinely_cheapest`, the
  control beside `a_whole_model_peer_no_longer_ends_the_search_before_it_runs`.
  The feature exists because a processor node beside an idle card is the failure
  being fixed (#442/#444).
- **`StayHere` and `NoComparison` are different answers.** They were one `Err`
  while the only thing the caller did with either was keep the request local.
  With the hand-off as a fallback they part company: a search that priced this
  node and preferred it has overruled the gate; a search that could not price it
  has said nothing, and discarding the peer would strand a node whose own speed
  is merely not yet measured. Do not collapse them back.
- **The gate is still the whole decision where the search cannot run** — parallax
  routing off, or nothing else to compare against. `search_will_decide` is
  computed BEFORE the gate, because it decides what the gate's answer is FOR.
- **`delegation_target` keeps the one judgement the search does not make**:
  trust. Its latency and speed terms are performance heuristics the search
  prices properly; its capacity term is `max_hostable_layers`, which the search
  also honours.

**Still open**: `DELEGATE_MAX_LATENCY_MS` and `DELEGATE_MIN_CPU_SPEEDUP` are now
belt-and-braces on a plan that has to survive pricing anyway, and the gate could
in principle be reduced to the trust filter alone. Left standing because they
are the only thing deciding the fallback on a node where the search cannot run.

**Field-verified 2026-09-08, and the measurement moved the open question.** A proper
A/B — both arms the installed CUDA release binaries, same data dir and swarm,
`SWARMLLM_INFERENCE_GPU_LAYERS=0` on both, matched uptime, holder map asserted
identical — changed the plan on **5/5 models**. Two distinct behaviours, both as
designed: on privacy-on models .163's gate CONSTRUCTS a boomerang unconditionally while
.164 prices it and keeps the request local; on the privacy-off model `delegation_target`
sorts by LATENCY and takes the first survivor, so .163 took the NEAREST peer (15.2 tok/s
@ 551 ms) where the priced search took the genuinely cheaper one (23.9 tok/s @ 606 ms).
That second case is the change doing precisely what it was written for.

**But the throughput did not follow, and that is now the live risk in this design.**
meta-llama-3.1-8b, 150-token reply, warm: .163's boomerang 4.53-4.56 tok/s against
.164's all-local 3.87-4.52 — a tie, where `vertex_cost` prices the boomerang's middle at
`2 * latency * ASSUMED_FORWARD_PASSES` = ~70 s of network against ~13 s local and so
predicts local by ~5x. **Handing the decision to the search made that constant
load-bearing**: it no longer merely colours a plan the gate had already chosen, it
decides every delegation. An overestimate here biases the whole swarm toward keeping
work local, which is the opposite of what pipeline parallelism is for. Do NOT tune the
constant before establishing which half is wrong — the forward-pass count, or the
per-token `2 * latency` — and note `ack_srtt_ms` is already measured on real forwards
where `latency_ms` is a ping. See `docs/FUTURE_WORK.md` #3 ("The routing cost model's
network term overestimates a boomerang"). **Established since: both halves were wrong.**
The passes, by the reply's length and the rounds a split takes (#3 (b), (d), (g)); and
the per-token term counted the round trip TWICE — `latency_ms` is already a round trip,
so it is now one a pass (#3 (h), 2026-10-29, § "An unmeasured peer is charged one round
trip a pass").

**From the rules file (moved 2026-10-02):**

`assemble_pipeline_for` no longer RETURNS the whole-model hand-off. When the
priced search is going to run — this node on its processor, `parallax_routing`
on, more than one candidate — the gate's plan is held in `hand_off` and the
search chooses; the plan is taken only where the search declined to price
anything (`ProcessorRouteVerdict::NoComparison`, or the search failing to route
at all), and never where it made a real comparison and this node won.

→ `docs/invariants/scheduling.md`

## A peer that will read the plaintext prompt clears a trust bar, on every path that can assign it

`scheduler::trusted_with_the_plaintext_prompt` is the one bar. **Three paths can
put a node on layer 0, and it is read by all three**: `delegation_target` (the
hand-off), `route_shortest_path`'s source filter, and `greedy_assign_inner`'s
first-segment narrowing. `standby_may_take` applies it to the fourth place the
assignment can happen — a standby, which is handed the segment's input on
failover.

**Why it is shared.** `trust_score` was consulted in exactly one place in the
whole scheduler: the hand-off gate, whose own comment called it "not trusted
enough to be shown the prompt". The search applied nothing, so any chain it
built could put a docked peer on layer 0. That was invisible while the gate
returned first — and making the search the decision-maker would have retired the
only trust check there was.

**The bar shipped on two of the three paths, and the gap composed badly.**
`greedy_assign_inner` is reached whenever `parallax_routing` is off OR
`route_shortest_path` returns `Err` — and **the bar itself can cause that
`Err`**, by removing the only layer-0 source. So tightening the search increased
how often the unguarded path ran, and on that shape the docked peer took layer 0
anyway by a longer road. A confidentiality check has to be asked at every site
that can make the assignment; asking it at some of them can be worse than asking
it at none.

**The stand-down is a statement about the ROUTE, not about a vertex.**
`route_shortest_path` runs its pass seeded from trusted sources, and only if that
reaches no sink does it re-run seeded from all of them. The old form asked
whether a trusted source VERTEX existed, which gets this shape wrong: a trusted
peer holding only `(0, 4)` makes the bar "enforceable", the docked peer holding
the model whole is dropped, and with nothing covering the rest the search fails a
request it previously served — the exact opposite of what the comment beside it
promised. The second pass costs nothing in the common case, because it runs only
when the first found nothing, which is when the request was about to fail anyway.

**Prompt privacy is structural, and a standby is part of the structure.**
`find_standbys` took no `encrypted_pipeline` parameter at all, so a remote node
could stand by for the first segment (which reads the plaintext prompt) or the
last (which samples the tokens) — and one failover would have sent it exactly
what the boomerang exists to keep local. The guarantee held until the first
failure. Refusing means such a segment may have NO standby; that is the trade the
user asked for, and `segments_without_standby` reports it honestly.

Four things a change here must keep.

- **Every narrowing stands down rather than failing a routable request**, in the
  shape `CapacityBound` uses for the memory figures. A bar that refuses to serve
  is worse than the exposure it prevents. Pinned in both directions:
  `greedy_still_answers_when_every_layer_zero_holder_is_docked` and
  `the_trust_bar_stands_down_on_the_route_not_on_a_vertex`, against the controls
  `a_trusted_route_is_preferred_over_a_cheaper_docked_one` and
  `the_greedy_fallback_applies_the_prompt_trust_bar` — which use a docked peer
  priced CHEAPER, since that is when the bar actually has to bite.
- **One predicate, parameterised.** The source test was written out three times
  with subtle differences, so a clause added to one would silently desynchronise
  the others and the bar would stand down believing in an alternative the filter
  rejects. It is now `source_ok(v, apply_trust)`.
- **It does not apply to a middle segment.** Under `encrypted_pipeline` the
  source is this node by construction, and a peer running middle layers sees
  hidden states, never the token ids (structural, not cryptographic: the boomerang
  keeps the prompt's text on this machine, it does not hide the activations from
  the peer computing them) — so narrowing who may take the middle
  would cost the boomerang its whole point.
- **It is about CONFIDENTIALITY, not speed or reach.** `DELEGATE_MAX_LATENCY_MS`
  and the reach tier stay in the gate; the search prices those itself.

**And the warning that reports a stand-down is rate-limited and names its
subject.** The condition is persistent — a docked peer stays the only layer-0
holder until someone's trust or holdings change — and `assemble_pipeline_for`
runs the search up to three times per assembly as it relaxes `CapacityBound`,
with the dashboard's route preview calling it too. Unrate-limited that is three
WARN lines per request for ever, with nothing that could ever silence it
(`PROMPT_TRUST_WARN_EVERY`). It now carries the peers it let through and their
trust scores, because "no sufficiently trusted node holds layer 0" with no
structured fields gives an operator nothing to look up and no machine to act on.

**From the rules file (moved 2026-10-02):**

`scheduler::trusted_with_the_plaintext_prompt` is the one bar. **Three paths can
put a node on layer 0, and it is read by all three**: `delegation_target` (the
hand-off), `route_shortest_path`'s source filter, and `greedy_assign_inner`'s
first-segment narrowing. `standby_may_take` applies it to the fourth place the
assignment can happen — a standby, which is handed the segment's input on
failover.

→ `docs/invariants/scheduling.md`

## An unmeasured candidate is priced pessimistically, never excluded

`priced_from_a_measurement` is one predicate with one meaning — "does the cost
model have anything real about this candidate" — and both consumers must read
it the same way. They did not.

`delegation_target` treats unmeasured as PERMISSIVE: the price gate stands
aside and the peer may still be handed the whole model, because "a peer never
measured is still tried; the measurement that first request produces is what
stops the second". `pipeline_may_replace_processor_route` treated the same fact
as DISQUALIFYING, vetoing any chain containing such a peer — while its own doc
claimed to hold "the same standard". The multi-hop path was strictly stricter
than the single-hop one and nothing said why (gotcha #479).

**The prior is the conservatism.** `UNKNOWN_COMPUTE_MS` was raised from 0
precisely so an unknown competes on a pessimistic footing — "deliberately
nearer the pessimistic end so an unmeasured node does not outrank a measured
good one". A veto on top means it can never do the job it was raised to do.

**And the arithmetic says what the veto blocked.** An unpriced peer over `L`
layers costs `UNKNOWN_COMPUTE_MS * L * ASSUMED_FORWARD_PASSES` (1600·L ms) plus
one round trip × `ASSUMED_FORWARD_PASSES` (two until #3 (h)); a local processor at
`e` tok/s costs `2000·L/e`. The peer wins only below **e = 1.25 tok/s** ignoring
network, and below **~0.8 tok/s** for a peer 500 ms away taking 32 layers (~0.55
while the round trip was charged twice). The search therefore reaches for an
unmeasured peer only when running here would take minutes — the one case where
trying the unknown is warranted.

What replaced the veto: **the BASELINE must be priced.** Giving up "running it
here" is the question, so "here" needs a price; with none, stay home — home has
no network term and no peer to be wrong about. Exploration is bounded by
machinery that already exists (ACK fast-fail, `find_standbys` sorting local
FIRST, `is_transient_remote_failure`), which is the abandonability half of
hedged requests without the cost of running both.

Two things a change here must keep. **No invented desperation threshold** — the
crossover is derived from the cost model's constants, and a product judgment
about "how long is too long" is the #451 mistake. And **a routing test must pin
the local speed** (`with_local_processor_speed`): `mem_bandwidth` under-reads in
a debug build (~0.85 tok/s against ~5 in release, gotcha #427), which straddles
the 1.25 crossover, so an unpinned test asserts a property of the machine it
runs on.

## A gate named for a comparison must make it, and against a route that exists

Two reports from one machine, one knot (2026-09-07, reports #017/#018).

**`pipeline_may_replace_processor_route` now takes `RoutePrices`** — the local
figure, the chain figure, and whether running the whole model here is a route
this node's memory can actually offer. It refuses a chain priced at or above
the local processor, and the caller logs the reason the gate returned rather
than a fixed sentence.

**What it replaced.** The function checked two things, neither a price: is the
chain remote, and is our own speed measured. `local_ms` and `chain_ms` were
computed at the call site *only to be logged* — the comment said so, meaning
checked by a person afterwards. Live: a two-segment chain priced **22117 ms**
took a request from a processor priced **6313 ms**, under a log line reading
"a pipeline across peers' cards is priced faster" directly above its own
contradicting numbers.

**Why the DP does not already answer this, which is the part worth keeping.**
`route_shortest_path` minimises, so the omission looked safe and its own doc
asserted the search "has come back cheaper than running here". But the
capacity-respecting pass DROPS any vertex a candidate cannot hold, including
the local node's whole-model vertex once `max_local_hostable_layers` bounds it
(gotcha #452). What the search returns is therefore the cheapest **feasible**
chain, which is a different claim from "cheaper than staying home" — and the
two diverge exactly on the machine that provoked both reports.

**So the comparison is only sound where the local route is real.**
`local_ms` prices the whole model as one local segment; on a node whose loader
will refuse that, it prices something that cannot run — gotcha #478's error
again, one function along. `local_route_is_available` is the discriminator: when
it is false there is no baseline to give up, the chain wins at any price, and
the log says *that* instead of claiming it is faster. Adding the comparison
without this flag would have sent report #018's request home to a 503.

**And the fast path asks the same question.** A node was chosen for the whole
model on `available_ranges` alone — a fact about STORAGE — and
`local_can_hold_every_layer` is now asked beside it. Holding every shard is not
holding every layer in memory: a 14B priced at 10374 MB against 9240 MB of live
headroom was committed to the node before anything checked, and `admit_to_cpu`
has **no re-plan behind it** — it fails the spawn, the caller returns 503, and
no retry follows because `should_retry_after` sees `used_remote_segment == 0`
for a local-only assignment. Two peers had offered to serve that model. A node
that cannot hold everything now falls through to the priced search, which has
known how to give it only what it can hold since #452.

Four things a change here must keep. **Unknown never excludes** — a `None`
capacity is an unreadable footprint or an unset budget, not evidence, and plans
the request exactly as before. **Coverage and capacity stay separate
variables**: the decision below still needs to know this node holds the model in
order to explain itself, and a candidate silently withdrawn cannot say why it
went. **The all-local arm is tested first**, since a chain with no remote
segment is the fast path by another name whatever the prices say. And **every
refusal keeps its control**: a genuinely cheaper chain must still displace the
processor, or this becomes "never delegate" — the failure #444 exists to
prevent.

**The general rule.** When a function's name, its log line, or its doc asserts a
comparison, check that something performs it. Two of this project's rules
already say a comment describing a mechanism elsewhere is a claim rather than a
fact; this is the same trap turned inward — the claim was about the function's
own caller, and it had been true of nothing since before gotcha #479 edited the
function without touching it.

**From the rules file (moved 2026-10-02):**

Two reports from one machine, one knot (2026-09-07, reports #017/#018).

**`pipeline_may_replace_processor_route` now takes `RoutePrices`** — the local
figure, the chain figure, and whether running the whole model here is a route
this node's memory can actually offer. It refuses a chain priced at or above
the local processor, and the caller logs the reason the gate returned rather
than a fixed sentence.

→ `docs/invariants/scheduling.md`

## A re-plan is warranted by a changed fact, never by a failed attempt

**`SwarmError::LocalMemoryUnavailable`** is what this node's own loader returns
when its memory budget refuses a model, and it is the one local failure
`should_retry_after` re-plans with no remote segment involved. Before the retry,
the router records `SharedState::note_local_memory_refusal(request_id)`;
`local_can_hold_every_layer` lets that outrank both of its estimates, so the
second plan **cannot** hand this node the whole model.

**Retrying is the dangerous half, and the recorded fact is what makes it safe.**
A retry against an exhausted resource is the amplification pattern behind most
metastable failures — retry storms account for over half of them in the
published surveys — and admission here refuses *before* allocating anything, so
every live figure the second plan reads is the figure the first plan read. A
blanket retry would therefore re-derive the identical route and re-attempt the
load that just failed: strictly more load on the memory that ran out, and two
failures where there had been one.

The shape that makes it a failover instead is Kubernetes' scheduler: an
unschedulable pod is not retried on a timer, it is moved to `UnschedulablePods`
and requeued when a **queueing hint** says an event has occurred that could
change the answer. The loader's verdict is our event, and it is the only new
information in the system — which is why it is recorded rather than re-derived.
The retry then puts *no* further load on the exhausted budget, because the plan
it produces cannot include the load that failed.

Four things a change here must keep.

- **The wire wording is deliberately identical to `ServiceUnavailable`'s.** A
  peer's refusal crosses the network as text, `message_means_peer_cannot_serve`
  matches that prefix, and `reclassify_flattened_error` deliberately does NOT
  produce this variant — so a remote refusal is blacklisted and retried exactly
  as it always was, in both directions of a mixed-version swarm. The variant is
  a LOCAL routing distinction, not a new thing to tell anyone.
- **Its `ServiceUnavailable` sibling must NOT gain the same retry.** A dead
  worker or a failed spawn re-plans to the identical route; that is why its
  retry is gated on a remote segment having been involved, and the control test
  asserts it still is.
- **The original error survives a failed re-plan.** Where nothing else can serve
  the model, the user gets the itemised shortfall — the footprint, the budget,
  the setting to raise — not the re-plan's "no route", which is a true statement
  about a search they never asked for and can do nothing with.
- **It never docks a peer.** The failure names this machine, so
  `failure_is_penalty_worthy` exempts it beside its sibling.

Verified live: a node whose budget refused a 3074 MB model against 2200 MB
answered the request after the re-plan — `assemblies=2`, `segments=1` becoming
`segments=3`, the middle segment on a peer. And on a node with no peers at all,
the constrained-node harness confirms the refusal message is unchanged.

**The fact must bar what was refused, not only the whole model (2026-10-08, #234).**
"Cannot run the whole model" was the only record, and it bars nothing from a node
that holds PART of one: the tester's node above was re-planned the very ranges it
had refused, and the request failed with the advice "another holder will have to
take that part" never acted on, though the other holder sat 0.31 ms away. The pool
now records what a LOAD refused — the layers it would have ADDED to what the
worker holds, on the planner's device (`ModelProcessPool::note_load_refusal`, at
`forward_for_request`, `forward_batch` and `generate_attempt`); the router's
`note_local_memory_refusal` takes it into `local_memory_refusals` (the fewest across
refusals), and the re-plan gives this node at most one layer fewer to add and no
fresh-worker split. A refusal that named no layers (a conversation's memory) keeps
the old effect alone. Test: `a_replan_after_a_refused_range_gives_this_node_fewer_new_layers`
(red with the cap ignored; its control plans the estimate, and another request is
untouched).

**A refusal of the PROMPT bars all this node's layers, held ones included
(2026-10-13, #263).** A tester's node held 30 of Qwen2.5-14B's 48 layers in three
local segments between peers in Italy, Belgium and Thailand; a 6,002-token prompt's
cache did not fit beside the weights, and the LAST local segment refused it after
the peers had read the prompt (277 s, 125 s and 30 s). The refusal named no layers,
so the re-plan — which charges the local node only the layers it would ADD
(`layers_it_would_add`, right for weights: held ones cost nothing new) — built the
same 30-layer plan and failed the same way: two requests, four attempts, ~15 min of
peers' time, no reply. A held layer's WEIGHTS are free; its share of this prompt's
cache is not, which is exactly what `PublishedRoom` already charged a peer (gotcha
#447) and nothing charged us. Now the refusal comes from the up-front admission
(`ModelProcessPool::admit_prompt`, `docs/invariants/memory.md` § "A split's local
segments are admitted together") and carries the layers the cache fits at this
length (`model_worker::layers_that_fit`, rounded DOWN so the re-plan cannot fall
one layer short again); `note_local_memory_refusal` keeps it beside the load's
figure (`LocalMemoryRefusal`, each the fewest across refusals);
`gather_candidates` turns it into a TOTAL — `max_hostable_layers = min(held + room
for new, fit)` — and sets `NodeCandidate::prompt_memory_refused`, under which
`capacity_charge` is a range's WIDTH. `parallax`'s `local_added` asks
`capacity_charge` (it asked `layers_it_would_add` directly; identical for the local
node before this), so the vertex filter and the DP's running total agree. Greedy
already reads `max_hostable_layers` as a total. vLLM's `AllocStatus.NEVER` is the
same idea from the other side: a prompt that cannot fit is not re-queued for the
same answer. Tests: `a_replan_after_a_refused_prompt_holds_this_node_to_the_layers_that_fit`
(gather side) and `a_prompt_this_nodes_memory_refused_is_replanned_with_its_held_layers_counted`
(the search: 30 held layers planned as the control, ≤ 10 after) — both red with
the clamp and the width charge removed.

**…and on every pass of every planner.** The real-path rig (`split_rig.sh latekv`,
A's cache 74 MB short of a 5,097-token prompt) refused up front in 0.8 s against
the release's 261 s, but still re-planned TWICE: the search's last rung declined
to plan past the refused node ("not planning past that bound a second time"), and
the greedy fallback beneath it relaxed EVERY bound on its second pass — the local
node's included — and rebuilt the refused plan. `NodeCandidate::memory_refused_this_request`
(set for this node from `local_memory_refused_for_request`, load and prompt
refusals alike) now keeps `max_hostable_layers` in force in `greedy_assign_inner`'s
`cap_of` on the relaxed pass too, so the answer is `SwarmShortOfMemory` at once
when nobody else holds the layers. A field on the candidate, set where candidates
are built, rather than an argument each greedy caller could pass wrong. Test:
`a_relaxed_greedy_pass_keeps_this_nodes_bound_once_its_memory_refused_the_request`
(red with the field ignored).

**A peer handed the WHOLE model that cannot serve it is held short of it, not barred
(2026-10-30, #378).** Llama 3.3 70B, this node holding [0,16): the Australian RTX 3060
(`aa3d1e66`) had come to hold all 80 layers, published `max_hostable_layers=80` while
its [16,80) worker was warm, and the plan handed it the whole model. It refused for
memory within a second ("needs about 37841 MB … budget allows 31780 MB"), and the
hand-off's error arm barred it from the request, as it bars any peer whose answer
is `Service unavailable` (the 2026-07-27 rule: a peer whose binary was replaced could
start no worker, and the retry re-picked it). Barred, the re-plan had nobody for
[16,80): "no reachable node holds layers 16-79", reported as the peer's refusal —
the same peer had run [16,80) of the same model nine minutes before, at 2.14 tok/s.
Reproduced on demand (13:52:49Z, 2.3 s). A memory refusal and a worker that cannot
start reach the coordinator as the same text, so the hold is what both say: not
ALL of it — `remote_generate::after_the_whole_model_was_refused` notes a
`PeerPromptFit` of one layer fewer than the model (`LayersCounted::Unsaid`: no unit
was stated, so the bound is the tighter of the count and the weighed charge, below
the whole model whatever a range's tables weigh) through the one writer,
`note_peer_prompt_refusal`, and `gather_candidates` holds the peer as it holds one
that refused up front. The re-plan's question before the pass (#252 (b)) then hears
what DOES load; a peer that cannot start a worker fails that segment and is barred
there — one attempt later than before, inside `MAX_REPLANS`. Petals' client bans a
failing server as a whole (`sequence_manager.py`, `on_request_failure` →
`Blacklist`, backoff 2.0) but ignores its own ban wherever every server holding a
block is banned ("ignoring blacklist") — a ban that leaves a layer with no server
is worse than a retry of the one that refused. Ours can say more than Petals' (the
peer holds all of it, so "not all of it" is a fact), and keeps the bar for a
segment that fails. A/B
`SWARMLLM_WHOLE_REFUSAL=bar`. Test:
`a_peer_that_refused_the_whole_model_is_held_short_of_it_not_barred` (red with the
A/B set).

**The fast path's own refusal is planned again too (2026-11-04, field report of
2026-11-03).** A model held whole here runs through `local_fast_path_for` →
`run_split_generate` / `spawn_split_stream` (both surfaces, OpenAI and Anthropic;
the Responses API and MCP go through the router), which never pass the router — so
a `LocalMemoryUnavailable` from `ModelProcessPool::generate` WAS the reply.
Qwen2.5-14B on a tester's 12 GB card: admitted whole, left ~250 MB for caches by the
loader's 85% line, a 2,588-token prompt refused in 0.2 s with `route=local` while
five connected computers held the model. Now **`streaming::router_to_replan`**
hands such a refusal — before anything reached the reader, with a computer the
request may reach connected (`SharedState::has_peers_to_ask`, the scope
`local_fast_path_for` asks too) — to the router as `RouterCommand::Replan`: the
refusal noted under the fast path's own request id FIRST (`note_local_memory_refusal`,
so the first plan cannot name this node for the whole model), the fast path's
`RequestTrace` continued (the route names the attempt here and the computers that
served it), the caller's `swarm_route`, `KeepAsked` and `RequestedBy` carried, and a
failed plan reported by `report_after_a_replan`, so the refusal's itemised shortfall
still reaches a caller nobody else can serve. Envoy's retry predicate
`previous_hosts` is the same shape — a retry that may not pick the host it just
tried — and the recorded refusal is ours. A trace both the stream and the router
finish is counted ONCE (`RequestTrace::first_publication`, asked by
`publish_request_trace`); the stream forwards the router's tokens through a sender
carrying no trace (`reader_tx`), so the continued trace records each token once.
Tests: `a_fast_path_memory_refusal_is_planned_again_with_the_other_computers`, its
streamed sibling, `only_a_memory_refusal_with_someone_to_ask_is_planned_again`,
`a_request_is_published_once` (all red with `router_to_replan` answering `None` and
the publish guard off). The admission that let a 14B in whole with no room for its
caches is the other half, still open (FUTURE_WORK).

**A chain of fast refusals is followed to the plan they allow (2026-11-12, #446).**
Gemma 4 31B from the live node (tier re-measure `~/swarmllm-gate/tier427/1112a`), a
4,304-token prompt, request `1ba3e6a5`: the Australian computer handed the whole
model refused it for its caches (0.22 s; `after_the_whole_model_was_refused` held it
to 59 layers), the split after it was refused up front by the same computer
(`layers_that_fit=45`, 0.74 s), the next by the Italian one (`layers_that_fit=19
counted_from=1 counted=Loading`, 0.63 s) — and the request failed 2.2 s in, at
`MAX_REPLANS = 2`, its third refusal reported. Each refusal was a fact the next plan
read (#252 (b), #378), so each plan differed from the last; the cap, not the facts,
ended it. `MAX_REPLANS` is now 5, and the cap and the earning rule are one function,
`router::another_replan_is_due`: the first re-plan unconditional, every later one
only for a refusal from a remote segment in under
`A_REFUSAL_THIS_FAST_COSTS_NOTHING_TO_RETRY` (5 s) — a remote segment of the
refused attempt's OWN plan (the trace's `assemblies` read before and after it: the
trace keeps the last plan's segments, so an attempt that failed before assembling
one would read the one before it; pre-release review, 2026-11-12). A silent peer or any slow
failure still earns ONE re-plan, so the bound's worst case is five fast refusals
(< 25 s), never a second deadline — the 2026-09-16 reason for the cap. Petals'
client has no cap by default (`max_retries = None`, 1 s doubling to 60 s backoff,
a failed server banned 15 s, `client/config.py`): its retries are blind, ours each
carry a fact, so a bound past what a measured request needed is enough and a
backoff would only delay a plan the facts already allow. Live check (`~/swarmllm-gate/replan446/`, 08:06-08:44Z, the official v0.3.282 then main swapped in, the same ask): the shape did not recur — the swarm had moved on. On main the whole-model refusal (0.6 s) earned the first re-plan; the split after it waited 37 s for the Italian computer to refuse its [0,34) for memory ("its worker is already holding 7979 MB"), past the 5 s line, so no further re-plan was earned — the rule as written. Its peers were full of the tier run's idle workers (#447). Test:
`a_chain_of_fast_refusals_is_planned_through_to_the_cap` (red at `MAX_REPLANS = 2`).

**A slow attempt that ended on a new answer is planned again too (2026-12-26, #768).** The 5 s line judged the ATTEMPT, not
the refusal. Qwen3.6 35B from the live node, request `082262dc`: a first plan refused up front (18 of 26 layers fit), the
second handed to the Belgian computer to lead, which spent 60 s on plans of its own and gave it back; run from here, the
Italian one answered in 0.36 s that 10 of its 11 layers fit — and the request ended there, 63 s in, with four re-plans left and a
fact no plan had read. The 11-12 live check above ended the same way after 37 s. Now a refusal earns the next plan where it was fast
OR where the attempt left a new answer to "how much fits you" (`taught`: `SharedState::peer_prompt_fits` differs from before
it). An answer only tightens (`note_peer_prompt_refusal` keeps the fewest), so the same one cannot be new twice; silence
teaches nothing and still earns one re-plan; `MAX_REPLANS` stands. Prior art: Kubernetes' scheduler requeues an
unschedulable pod when an event could change the verdict (QueueingHint, KEP-4247), not by how long the last attempt
took. A/B `SWARMLLM_SLOW_REFUSAL=ends`. Test: `a_slow_refusal_that_said_what_fits_is_planned_with_it`.

**A computer refused at its FORWARD is held to what it has room for, not barred (2026-12-26, #769).** The two other
refusals already were: one asked up front (#252 (b)), one handed the whole model (#378). A split's part was not:
`failover_segment`, out of stand-ins, barred every computer it had tried for the rest of the request. Qwen3.6 35B from the
live node, v0.3.361, request `0cf9ce9b`: Italy's i7 had no room to grow from 13 layers to the 16 it was sent, two stand-ins
covered them between them, and the second, a Mac sent `[4..16)`, answered "needs about 6076 MB … this node's budget allows
5460 MB". The re-plan left the Mac out ("failed this request"), the others had room for 36 of the 40 layers, and the
request failed after 41 s, with room for ten layers unused on the Mac.

`remote_generate::a_refused_part_is_held_to_what_fits` notes what the refusal says instead, for the holder and for each
stand-in, the moment it refuses (so a stand-in taking over does not lose the fact):

- **A refused load states what it needs, what is allowed and what is in use.** The layers take that room in proportion,
  rounded down and always fewer than were asked (`router::layers_a_refused_load_has_room_for`): 12 × 5460 / 6076 = 10. It
  counts as `Loading`, from the first layer asked for, as the up-front answer does.
  Where free memory was the limit ("right now … MB of memory is free") the figure IS the room: what is in use has left it
  already. Only a cap on everything together has that taken off (the first version took it off both, and left out a computer
  with room; review of the same day).
- **A worker that could not grow names no room left**, so the one count it bears out is what it has loaded, any of it — and
  only where that is fewer than were asked: a count that rules nothing out sends the same part again, so it is barred.
- **Anything else is barred as before**: a card out of memory, a dead worker, a peer gone silent. So is a load refused for
  the experts it keeps in memory beside a card: that figure is not in proportion to the layers.
- **Once a request.** A peer that had counted already and refuses again is barred, so a figure that does not hold costs one
  plan. The whole-model hold is no count (`Unsaid`), so a peer handed the model and then a part may still say what fits.

The figures are read from the peer's words because the peer is on a released version; both writers
(`process_pool::{ram_refusal_words, growth_refusal_words}`, `vram::describe_cpu_refusal`) are read by the test, so a change
of wording fails it. **Prior art:** a kubelet that turns a pod away says what was asked, used and allowed, and its node stays
schedulable; a scheduler with a stale cache then picks that node again (Red Hat bug 2022507), which is why the figures go
into the next plan. Petals bans the whole server for 15 s, the shape this replaces. A/B `SWARMLLM_FORWARD_REFUSAL=bar`. Tests:
`a_part_too_big_for_a_computer_does_not_cost_the_replan_that_computer`,
`a_refused_load_says_how_many_layers_have_room`, `a_peer_with_no_room_to_grow_keeps_the_layers_it_has_loaded`.

**From the rules file (moved 2026-10-02):**

**`SwarmError::LocalMemoryUnavailable`** is what this node's own loader returns
when its memory budget refuses a model, and it is the one local failure
`should_retry_after` re-plans with no remote segment involved. Before the retry,
the router records `SharedState::note_local_memory_refusal(request_id)`;
`local_can_hold_every_layer` lets that outrank both of its estimates, so the
second plan **cannot** hand this node the whole model.

→ `docs/invariants/scheduling.md`

**Moved from `arch-scheduling.md` § "A re-plan is warranted by a changed fact, never by a failed attempt" (rules-file trim):** **A PEER that refused the prompt when asked before the pass** (#252 (b)) gets the same treatment in `gather_candidates` — `max_hostable_layers_at_ceiling` held to what it said fit (`SharedState::peer_prompt_fits_for_request`), both flags set — and is never barred. **`router::another_replan_is_due` is the one answer to "may this request be planned again"**: the first re-plan unconditional, each later one, up to `MAX_REPLANS` (5), only for a fast refusal from a remote segment (`a_further_replan_is_earned`) — a 31B's three refusals in 2.2 s, each a new fact, ended at the old cap of 2 with a fitting plan untried (#446); a slow failure still earns one. 

From the rules file (moved 2026-11-29):

- `SwarmError::LocalMemoryUnavailable` is the one local failure `should_retry_after` re-plans; the router first calls `SharedState::note_local_memory_refusal(request_id)` so `local_can_hold_every_layer` stops handing this node the whole model, and for a refused LOAD (`ModelProcessPool::note_load_refusal`) gives it fewer new layers and no fresh-worker split (`local_layers_refused_for_request`; #234).
- A PROMPT refused by conversation memory (`ModelProcessPool::admit_prompt`) holds ALL its layers to what fits (`local_layers_fitting_for_request` → `NodeCandidate::prompt_memory_refused`; #263).
- **The refused attempt gives back what it holds here before the re-plan runs** (2026-12-07, #562):
  `ModelProcessPool::release_request_kv(request.id)` in the re-plan loop, between the decision and the next
  `execute_request`. Released only when the request ended, the worker that refused stayed in use through the
  re-plan: Qwen3.8-27B's first ask after a restart had its tail `[63,64)` refused beside an 18-layer `[0,21)`;
  the re-plan handed the chain to the Mac to lead, the Mac's plan asked this node for the same tail, and this
  node refused it "beside the copy a conversation is using here" — the copy was the same request's dead first
  attempt. Safe because a re-plan is granted only before the first token (`should_retry_after`) and the next
  attempt's first piece clears the request's own caches anyway (#448). Prior art: vLLM's preemption by
  recompute frees a sequence's KV blocks before it is scheduled again from scratch. Guard:
  `a_re_plan_gives_back_what_the_refused_attempt_held_here_first`.

## What prompt privacy costs is said for the route actually taken (#165)

**`privacy_cost_of_plan`** prices the plan the planner RETURNS — a boomerang:
starts and ends here, someone else in the middle — against the search's own
cheapest route with privacy off (bounded rungs only: a route past the peers'
offers is no fair price), both through `parallax::chain_cost_ms`. It runs at the
planner's exit, beside `plan_exceeds_offered_memory`, so every rung is covered.
**`announce_privacy_cost`** is the one place the notice is decided and said, for
this pricing and the gate's one-peer pricing (`report_privacy_cost` →
`privacy_cost_ms`): the bars, the rate limit, the wording.

**What it replaced.** The only call sat on the gate's path, gated on
`!search_will_decide`, so with the priced search on (default) and more than one
candidate it never ran. GLM-4-9B, held whole here but not fitting the card, ran
a five-segment boomerang at 95 s for 48 tokens on 2026-10-04 with nothing said.

Three things a change must keep:

- **Reported, never acted on.** A downgrade triggered by slowness is one a slow
  peer can trigger; RFC 7507 is the reason (see `privacy_cost_ms`).
- **A preview never speaks**: it is nobody's request, and the rate limit it would
  spend belongs to the user's next real one.
- **Only a plan privacy shaped is priced.** A plan that never leaves this node
  costs nothing by it.

Verified on a live request (dev build): Llama-3.1-8B through `4a3ac72e`,
`privacy_extra_ms=0`, `without_privacy_ms=78060` — the far peer, not privacy, was
the cost, and nothing was said. `the_search_s_boomerang_says_what_privacy_costs`
(red without the call), `a_route_preview_never_announces_a_privacy_cost`,
`only_a_boomerang_is_priced_for_privacy`.

## Prompt privacy embeds the prompt with the first segment's own loader, or refuses (2026-10-20, #316)

`inference.local_embedding_privacy` promises that a first segment on another
computer is handed hidden states, never the prompt's token ids. ⚠ It does not
hide the prompt from that segment: layer 0's input is a row of the model's own
embedding table per token, which the segment holds and matches back EXACTLY —
describe it as keeping token ids off the wire, never as hiding the prompt
(the docs said "harder to invert" until this change). **It had never held on
a real node.** Found checking a release reviewer's finding (a Gemma 3
picture's spans dropped on this path) on `split_rig.sh repeat`: the "on" arm's
node logged `Failed to load local embedder from shard_000 ... unknown magic
0x3f800000` and its replies were the "off" arm's — the n-gram path had served
all three.

**Three defects, each enough on its own:**

1. `LocalEmbedder::load` read `shard_000.bin` as a GGUF file. Shards stopped
   being GGUF files before the feature was written (2026-02-25/28 vs 03-11):
   a part's first bytes are tensor data (`0000 803f` = 1.0f), the header is
   `gguf_header.bin`. Every load failed, `local_embedders` stayed empty, and the
   pipeline's `if local_embedder.is_some()` guard — the only check — never ran.
2. Had it loaded, the loop set `index_pos = token_count` BEFORE the prompt
   pass, so the pass went out at the prompt's length. The worker writes its
   cache at its own length but rotates by `index_pos`: every prompt row was
   rotated N..2N-1 while decode continued from N — the reply decoded from
   "before" its prompt. The same value hid a Gemma 3 picture's spans
   (`image_spans_from(index_pos)` answers nothing once `index_pos` is past
   every picture) and doubled `advertised_context_refusal`'s count.
3. The DSD, speculative and n-gram paths never asked the setting; each sends
   the first segment token ids. The hand-off and the led split did ask it.

**What replaced it.** The embedder is the first segment's loader asked for no
layers — `daemon::shard_loader::load_model_range` (extracted from the worker,
so both read a model's weights one way: a reconstructed `model.gguf`, a
`source_path`, else the parts through `first_header_disagreement` and the
tensor table), on the processor (the daemon holds no graphics context). Its
rows go through `SplitModel::embed_ids` → `embed_tokens`, the one lookup —
equal to a first segment loaded with one layer, bit for bit, on Llama 3.2 3B,
TinyLlama and Gemma 2 2B (`local_embedder_load_from_real_model`). The table is
the rows-on-demand quantized one (308 MB for Llama 3.2 3B), where the old
design dequantized the whole table to f32 (1.5 GB). It loads when a request
first asks (`local_embedder_for`, on a blocking thread), not at startup, where a
model fetched later never got one.

**Refuse rather than send.** Where it cannot be built and
`segment_zero_may_leave_this_node` (the first segment elsewhere, or a stand-in
elsewhere for layer 0), the request is `EmbeddingPrivacyUnavailable` — nothing
is sent. Its own variant: `PromptPrivacyUnavailable`'s message and hint name
"Start and finish on this computer", a dashboard switch that may be off, and
the way out here is a config-file setting. The fast paths stand aside for such a plan inside
`fastpath_request_disqualified`, which all of them ask. Failover hands a
stand-in for segment 0 an embedded prompt only if it advertises
`FORWARD_PRE_EMBEDDED` (the planned first segment already had to), and never
token ids under the setting. `SharedState::local_embedding_privacy` is the one,
live reading (the hand-off read the boot snapshot).

**Only where the first layers may leave (the review, 2026-10-20).** The first
version embedded whenever the setting was on and the embedder loaded — a
first segment run HERE too, where the token ids never reach a wire. That input
skipped everything only the token path does: the worker's pre-embedded branch
passed no LoRA adapter (a LoRA request, always a whole local plan, answered
from the base model without a word — it now applies the adapter, which changes
only the layers' projections, `model::lora`); both tensor-parallel paths read
their input as the prompt's text (the member's `EmbedOnly` step, the
non-member's plain forward to its own worker); the split prompt cache and the
prompt read in pieces both stand aside for `pre_embedded`. Now
**`PipelineExecutor::prompt_embedder`** embeds only under
`segment_zero_may_leave_this_node`, and **`tensor_parallel_group_for`** gives
no group an embedded first segment (it goes the ordinary way, which says the
input is embedded). The boomerang's read of `local_embedders` is gone: no
release ever filled the map, and filled now by this setting, an entry left
after it is turned off would have embedded a boomerang's local first segment.

**A whole hand-off asks too.** The HTTP forward to a pool member
(`api::openai::resolver::find_peer_with_model`, for a model this node does not
know) hands the peer the request whole — it renders the prompt from the text —
and asked neither privacy setting, while the libp2p hand-off and the led split
asked both. **`SharedState::privacy_refuses_a_whole_hand_off`** is now the one
question all three ask; the HTTP path answers with the setting's refusal
(`EmbeddingPrivacyUnavailable` / `PromptPrivacyUnavailable`) when a member
would have been chosen, never a "no model loaded" after the cold-start wait,
and only then — a request no member could take goes on to a cloud provider as
before.

**What a change must keep.** A new path that sends segment 0's input asks
`segment_zero_may_leave_this_node` under the setting (through
`prompt_embedder`), or goes through the plain loop. A new path that hands a
request whole asks `privacy_refuses_a_whole_hand_off`. The prompt pass is read
from position 0 on every path. The boomerang (`encrypted_pipeline_for`) never
embeds: its first segment is local by construction. Tests:
`the_prompt_is_embedded_only_where_the_first_layers_may_leave`,
`an_embedded_first_segment_is_never_run_by_a_tensor_parallel_group`,
`the_http_forward_to_a_pool_member_asks_both_privacy_settings`,
`an_embedding_privacy_refusal_names_the_setting_that_refused` — each red with
its fix off.

## A holder's refusal is reported as what it was

**`router::report_after_a_replan`** decides what the caller hears when a holder
turned a request down and the re-plan found nothing; **`router::
a_refusal_the_caller_should_hear`** decides which failure is kept for it. A
peer's refusal (`a_peer_declined`: a remote segment took part, `Service
unavailable` in its words, not our own loader) is kept beside our own memory
shortfall and a peer's context limit, in the one slot.

**What it replaced.** The refusing holder is barred for the request
(`blacklist_holder_for_request`) so the re-plan cannot return to it — right for
the retry, and the reason the re-plan's own answer was wrong for the caller. With
the only holder of a range barred, the coverage walk said "No reachable node holds
layers X-Y … the peer that held that piece has gone", or the candidate gather said
"Insufficient network capacity", about computers that were connected and had
answered in under a second. Seen 2026-10-04 on every route shape: a whole-model
hand-off refused for memory (Qwen3-30B-A3B on `4a3ac72e`), a segment refused
mid-pipeline (TinyLlama layers 12-21, arriving wrapped in
`SegmentFailoverExhausted`), and a hand-off to the one remaining holder (TinyLlama
on `9594e1ff`).

**Two variants, because the advice is opposite** (`arch-errors.md`). The user
asked whether those refusals meant the model could NEVER load there — and for two
of the three it did: the M4's budget is 80 % of its 16 GB at Maximum contribution
against an 18.7 GB model, and `9594e1ff`'s budget left 0 MB for a conversation
after TinyLlama's weights. The swarm already knew in the first case: the search
logged "no route fits even what the peers themselves advertised" and handed the
M4 all 48 layers against an offer of 0. So the scheduler records, at its exit and
for real requests only, that a plan hands some peer more layers than it offered
(`plan_exceeds_offered_memory` — peers only: this node's figure is room to ADD,
not a total — and `rooms_offered`, the figure the caller is shown, with each holder's own room).

- Refused plan past the offers → **`SwarmShortOfMemory`**, "the computers holding
  it have room for about N of its M layers between them": retrying cannot help.
- Refused plan inside the offers → **`HoldersDeclined`**, in the last holder's own
  words (the innermost `Service unavailable: …`): usually busy, retry later.
- Offers that add up to the whole model → `HoldersDeclined`: the room exists and no
  route lined it up, which a later attempt may get past; never "room for about 50
  of its 48 layers".

What a change here must keep:

- **The figure is read at the refusal**, not at the end: the re-plan runs with the
  refusing holder barred, so a later total describes fewer computers.
- **A re-plan that failed another way is that failure** — a peer that then went
  silent, our own loader's shortfall (actionable on this machine), any 4xx.
- **A peer that went SILENT and was the only route is reported as silent**
  (2026-11-11, #430 (c)). `PeerUnresponsive` after a remote segment is kept in the
  slot too, and where the re-plan found no route it is the answer — its hint says
  only what is known: the computer took the request and no reply arrived in time.
  It was "the peer that held that piece has gone", of the one holder of a 27B,
  still connected, that had held a 4,110-token prompt for ten minutes (2026-11-08).
  Test `a_silent_holder_that_was_the_only_route_is_not_reported_as_gone`.
- **A peer that DIED did not say no.** `SegmentFailoverExhausted` with "connection
  closed" is not kept, and "has gone" is then the right answer.
- **The re-plan's own `SwarmShortOfMemory` is no route, like "has gone"** (2026-10-22,
  gotcha #931). A peer that refused a prompt up front (#252 (b)) is held on the re-plan to
  its `layers_that_fit` — 0 on a busy moment — so the planner's "no plan fits the holders'
  ceilings" (`scheduler::short_of_memory`) described that one prompt's moment, and was
  passed through as the swarm's verdict: "trying again won't help", on the card rig's first
  request, with the next one 10 s later running. It now joins `no_route`, so the first
  plan's offers decide. Test `a_re_plans_shortfall_after_a_peer_said_no_is_the_holders_declining`.
- **…except where every refusal counted the layers that LOAD** (2026-11-20, #483 (b) E).
  A `LayersCounted::Loading` refusal states the size of the room a load gets on that
  computer, not a moment of this prompt's, so the re-plan held to it describes the swarm:
  `SharedState::peer_refusals_counted_loads` (every refusal noted for the request, at
  least one) makes the re-plan's `SwarmShortOfMemory` the answer, unless a holder was
  short while another model's worker held its memory (#479). Tier `tier_1120a` (Llama
  3.3 70B, v0.3.301): the Australian card could load 54 of the 60 layers asked, nobody
  else held 25-28 while the 16 GB laptop cooled, and the re-plan found "room for all 80
  of its layers between them, but not in pieces one chain of them can run in turn" — the
  caller was told instead that the holders "turned it down" and "try again in a few
  minutes". It is also the verdict the first plan reaches once it prices that computer as
  its load does (#483 (b) D1), so the same swarm gives the same answer either way.
  Test `a_re_plan_held_to_what_loads_reports_the_swarms_room_in_our_words`.
- **A peer's refusal reaches the caller in this node's words** (2026-11-20, #483 (b) E).
  A peer words a refusal for ITS owner: "this node's budget allows 22120 MB … Raise
  `resources.max_ram_mb`, or free memory by unloading another model" — quoted under
  `HoldersDeclined`, the caller read the Australian computer's setting as theirs.
  The up-front refusal (`PromptAdmissionAsk`) becomes the request's error as
  `PeerRefusal::in_our_words` — the computer, what fit of the layers it was asked for, from
  which layer, by what it counted — and the peer's text goes to the DIAG log
  (`peer_said`). Prior art: Kubernetes' scheduler reports a pod no node takes in its own
  words, a census of what each node lacked ("0/3 nodes are available: 2 Insufficient
  memory"), never a kubelet's advice to its operator. **A refusal that arrives AT a forward**
  (a peer older than `PROMPT_ADMISSION`, or a forward refused after a "go ahead") is told the
  same way (2026-11-20): `router::holders_refusal_for_the_caller`, at the one writer of
  `HoldersDeclined`'s reason. A peer's words that speak of "this node" or "this computer"
  describe the PEER to its owner — every refusal a peer addresses to whoever asked speaks
  of "this machine" (busy, cooling, metered, updating, the swarm-use rule) and passes as it
  is. The figures our own writers put in fixed phrasing are told in ours: what would load
  of the layers it was sent (`peer_load_refusal`), the range a growth could not add
  (`grow_worker`), the prompt its conversation memory had no room for and the most it
  takes (`prompt_refusal_message`), a load refused at the forward (`ram_refusal_words`);
  anything else naming "this node" is "it could not take the part of the model it was
  sent; its reason is in this computer's log", where `DIAG: a holder's refusal, worded for
  its own owner` keeps the peer's text. A writer reworded falls to that sentence, never to
  the peer's advice. Test `a_holders_refusal_at_a_forward_reaches_the_caller_in_our_words`.
- **Both tails failing reports the pass that did not fail for its own restriction**
  (#483 (b) E): `parallax::route_each_tail` returns the far pass's error where the here
  pass found only `NO_SINK` — a node not holding the last layers has no tail here by
  construction. Test `a_tail_restriction_never_hides_the_other_passes_answer`.
- **Neither variant docks a peer** (`failure_is_penalty_worthy`): a holder's
  admission check refusing is that check doing its job.

Verified live with the fixed build (2026-10-04): Qwen3-30B-A3B → "Not enough
memory in the swarm … room for about 43 of its 48 layers between them" (offers
19 + 11 + 8 + 5; the re-plan's own error was "No reachable node holds layers
0-4"); TinyLlama through `9594e1ff` alone → "… online but turned it down — the
last one said: Not enough free memory on this node for a 43-token prompt (…)".
Tests: `a_holder_that_said_no_is_not_reported_as_gone`,
`a_refused_plan_past_the_holders_offers_is_a_swarm_short_of_memory`,
`a_re_plan_that_failed_another_way_is_reported_as_itself` — red with the peer
refusal not kept; `a_plan_past_a_peers_offer_is_recognised_and_one_inside_it_is_not`
on the Qwen3-30B holders' real figures. Its sibling #219 — a peer whose offer it
could never honour, so its refusal read as "busy" — is closed under § "A peer
advertises the memory it will HONOUR".

**Moved from `arch-scheduling.md` § "A holder's refusal is reported as what it was (2026-10-04, #218)" (rules-file trim):** **The re-plan's own `SwarmShortOfMemory` is "no route" there, never the answer**: it weighs the refusing peer at what fit THAT prompt (`layers_that_fit`, 0 on a busy moment), not what it could ever hold (2026-10-22, gotcha #931).

## The relaxation is scoped to the figures that are actually unreliable

**`parallax::CapacityBound`** says whose `max_hostable_layers` a routing pass
honours, in four rungs: `Everyone`, `PeersAtFaceValue`, `PeersAtCeiling`,
`LocalUnbounded`. `assemble_pipeline_for` walks them in that order, and the
local layer budget is enforced INSIDE the DP — carried along the best path,
exactly as the capped-peer bitmask is — as well as by the exact summed check
after reconstruction.

**Why the bound is scoped at all.** The relaxation exists because a PEER's
figure is a self-report: stale by up to a health tick, zero on any node older
than v0.3.103, absent for a peer that has gossiped no capability. Such a figure
may make a route better and must never make a routable request fail. But
`respect_capacity` was one boolean over every vertex, and the local node is a
vertex — so the pass also discarded a figure that is none of those things. Ours
comes from our own loader, inside the very scheduling call that consumes it,
from live memory, from the estimator `admit_to_cpu` will use minutes later. So
dropping it never rescued a request; it moved the refusal from the planner,
where the plan can still change, to the loader, where it cannot.

Measured on a 16 GB machine (report #025, gotcha #489): `max_hostable_layers=
Some(40)` logged one line above, the constrained pass refusing 48 layers by
name, the relaxed pass then returning the identical all-local chain, and
`admit_to_cpu` refusing it 50 ms later. **Every request to that model failed,
for as long as the memory picture held.** The v0.3.162 fix (report #018)
changed which log line explained the failure, not whether it happened, because
it closed the fast path and this is the search's own second pass.

**A capacity ceiling is a split point, not only a cap** (report #029,
2026-09-09). `route_shortest_path` builds its candidate boundaries from
`available_ranges` — facts about DISK, where a candidate's shards begin and
end — plus the model's ends and, under encryption, the boomerang's. Capacity was
consulted only to CAP what a candidate is handed, and a cap can reject a range
the search proposes but cannot propose the range that would fit. So where no
declared boundary happened to fall at the point memory runs out, a
capacity-respecting route was not merely passed over: it was **not expressible**,
and every rung of `CapacityBound` refused in turn down to the one binding
nobody.

Live shape: a 48-layer model whose four candidates could hold 17, 9, 14 and 19
layers — 59 between them — with every one holding the whole model on disk, so
the only boundaries on offer were 0, 48 and the boomerang's 1 and 47. The search
cut at 1 and 29 and handed 28 layers to a peer that could take 9. It refused;
the retry produced the same two boundaries with a different peer; the request
failed. The node with 17 layers spare was fragmented into slivers of 1, 3 and
13. Eight requests in ninety seconds, same shape.

`max_hostable_layers` now contributes two points per (candidate, range): the
furthest it reaches from the range's start, and the earliest it can start and
still reach the end — **and only if they fit the same sub-range budget the
splitting is already held to** (`capacity_points_fit_budget`). The emission is
O(k²) per range in the points inside it, so two more per candidate is free for a
handful of holders and quadratic at swarm scale: with 42 candidates, keeping
them took the routing call from microseconds to **4.6 seconds**, on the
request's own scheduling path. They are an enhancement, so when they do not fit
the declared boundaries simply stand.

Note what the budget does NOT govern. A candidate that cannot hold its whole
range is split regardless — `!split_enabled && !over_capacity` continues only
for candidates that FIT — because that is a correctness bound, not the
throughput optimisation. So dropping the capacity points costs expressiveness
for candidates that fit, never correctness for those that do not. The first
version of this note assumed otherwise, and the test written on that assumption
could not fail — a candidate may take a prefix or a suffix of what it
holds, and which is useful depends on its neighbours. Pinned by
`a_route_everyone_can_afford_is_expressible_even_with_no_declared_boundary`,
whose null control removes those points and fails with `parallax: no candidate
ranges` — one of the three `constrained_err` values seen 36 times in one node's
own log on the day this was found.

**This is why the relaxation fired so often.** Both halves are the same defect
seen from opposite ends: #028 made the relaxation prefer routes that respect the
peers' figures, and #029 is why such a route was frequently not among the ones
on offer.

**Why a relaxation spends the margin first** (report #028, 2026-09-09). The
three reasons the relaxation names for unbinding a peer are *stale*, *zero on a
pre-v0.3.103 node*, and *no capability gossiped at all*. Two of those never
reach this enum: `max_hostable_layers` returns `None` for an absent capability
(`let cap = capability?`), for `free_mb == 0` ("not 'no room': no information"),
and for an uncomputable per-layer size — and `None` is unbounded on every rung.
So the only thing an unbinding rung can act on is a figure that is PRESENT and
NON-ZERO, which is to say a peer that told us a real number. Staleness is what
is left, and staleness is exactly what `DELEGATE_VRAM_MARGIN` was already
discounting for.

Hence `max_hostable_layers_at_face_value`: the same figure with the margin
spent, computed from the same call so the two cannot drift, and a rung that
uses it before any rung goes past a peer's own word. Live shape, 2026-09-09: a
coordinator planning `qwen2.5-14b` put layers 0-29 — about 5526 MB — on a peer
advertising a 4096 MB budget, twice in eleven minutes six minutes apart, and it
refused both times quoting the number it had been advertising all along.

This is where every cluster scheduler landed. Kubernetes filters on fit and
never relaxes the memory predicate to place a pod; an infeasible pod stays
Pending with the shortfall itemised ("0/2 nodes are available: 2 Insufficient
memory"). Where overcommit is allowed it is a bounded declared ratio between
request and limit (OpenShift), never the constraint being dropped. Omega's
answer to a stale view is to resolve the conflict at commit time and re-plan —
which `note_local_memory_refusal` already does here for the local node — not to
place beyond what the machine reported.

**But it is a preference, not a wall**, and report #025 is why. There the only
route ran across a peer whose figure refused it, and relaxing that figure kept
the request alive. A self-report we cannot re-ask must not fail a request
outright. So the third rung (`PeersUnbounded` until v0.3.230, `PeersAtCeiling`
since) still rescues #025; it is simply no longer reached while a route that
respects the peers' own numbers exists. Pinned by
`a_peer_is_not_handed_more_than_it_says_it_can_hold_while_a_route_exists`, whose
null control — making `PeersAtFaceValue` return `None` — hands a peer
advertising 9 layers all 48.

**Still a rescue, read 2026-11-19.** A field report asked whether a peer whose budget is
under one segment's size should be planned at all: a 70B without this node was planned
layers 0-21 on a peer that refused (11.9 GB against 7.3), the re-plan asked the requester
itself for 34-80, and both asks failed — 0 of 2, in 25 s and 4 s, no hang. Our own log
answers it: 21 lines "routing up to what each could ever hold" since 11-10; of the newest
10, six requests finished (a 70B across Italy, here and Australia among them), three were
refused "not enough memory in the swarm" (the slowest after 53 s), one left no outcome.
Each refusal is asked up front (#252 (b)) and costs seconds; dropping the rung would cost
the six. Kept.

**Never past what a peer could EVER hold** (v0.3.230, a tester's report of
2026-10-07 on v0.3.229). #025's rescue never needed "held to nothing": a peer's
CURRENT figure can sit below what its admission will grant because it is stale,
or because an idle model holds memory admission will reclaim — but never by more
than the peer's whole ceiling. The rung relaxed to nothing, and a plan past the
ceiling is a refusal booked in advance:

- the one holder of a whole Qwen 3.5 9B was a 6 GB processor-only peer in
  Australia capped at `max_ram_mb = 5200`; the model needs 6688 MB at its
  admission; handed over, refused 8.8 s later, no other route;
- a 30B was planned 1 / 46 / 1 layers, the 46 to a 16 GB machine ~16.5 GB short
  of them; refused after 87 s;
- our own node (also v0.3.229) planned the same 9B to the same peer.

The current-figure arithmetic could not see it: it charges the model's FILE bytes
per layer plus the prompt's KV, which is lighter than admission's footprint (KV
for the admission context, output head, overhead) — so 22 of TinyLlama's 22
layers "fit" a cap of 784 MB against a 980 MB footprint in the rig below.

So each node advertises `NodeCapability::model_memory_ceiling_mb` (additive,
`#[serde(default)]`; `vram::node_model_memory_ceiling_mb`): the RAM cap on a
processor node — exactly what admission refuses past — and the whole card plus
the swarm's RAM cap on a card node. (It was the card plus the whole machine's
memory, written when the loader's split did not charge the processor's share to
the RAM budget; since #264 that share is admitted against the requester's cap,
and every reader of a ceiling is a peer, judged at the swarm's `cap_mb` (#266).
Left as it was, a 12 GB card whose owner gives the swarm 24 GB advertised room
for all 80 layers of a 70B where a peer could be given ~66 — 2026-10-25, #344.)
An upper bound by construction, because a ceiling set too low would refuse
routes the peer would accept. The planner weighs it with the PEER's own admission
arithmetic, which is now ours too: `segment_cost_curve(model, processor)`, read
once per plan — a model's weights come from its HEADER on every node
(`footprint_inputs`, `docs/invariants/memory.md` § "A model's weights are its
header's"), so a coordinator holding none of the model prices a peer exactly as
the peer prices itself (the first version read this node's DISK and computed
nothing for exactly the report's case; the rig caught it, gotcha #803). The processor curve, because it
has no f16 KV mirror, so a card peer is never weighed more strictly than its own
admission weighs it; the slope is rounded UP, so the line is exact for the whole
model and never above the estimator for a shorter segment.
It is applied ONCE, where candidates are built (`clamp_to_ceiling` in
`gather_candidates`, over `max_hostable_layers`, the face value and a published room), so
every reader inherits it — the rungs and greedy, and delegation, the whole-model disqualifier
and the standbys, which read `max_hostable_layers` directly and were missed by the first cut
(the review of these commits; a peer with an unknown current figure and a known ceiling was
still handed a whole model there). A peer whose current figure is unknown is held to its
ceiling everywhere; greedy's second pass runs whenever a ceiling is known (it was skipped,
and the caller got a generic planner error); and a plan
no ceiling fits is answered by the planner itself as `SwarmShortOfMemory`
(`scheduler::short_of_memory`), "retrying won't help", before any peer is asked.
Where the holders' ceilings add up, the model is SPLIT across them instead of
handed whole to one.

That verdict needs every holder to be known, so it is given only where every layer HAS one
(`first_layers_held_by_nobody`); a layer nobody holds is `ModelIncompleteInSwarm`, which the
router waits on and plans again (`assembly_failed_for_lack_of_holders`). Greedy walks the
layers in order, so a full holder met BEFORE the gap answered first: on 2026-10-26, 3 min
after a restart (the 70B A/B's arm 2), Llama 3.3 70B was refused "not enough memory" with two
candidates — this node holding 0-28 and a peer holding 0-54 in pieces, capped at 23 — and
nobody yet known for layers 54-80; the peer holding all 80 was a candidate 20 s later and the
next ask was answered. Petals treats a block no server is known to hold the same way
(`MissingBlocksError`, retried by the request path; its client's first table update "was
likely to produce incorrect information and cause MissingBlocksErrors until the next
update"). Pinned by `a_full_holder_before_a_layer_nobody_holds_is_the_gap_not_a_shortage`.

What it needs, and what happens without it: the model's header on the
coordinator. `ensure_model_geometry` fetches it from HuggingFace before planning
(8 s budget) and keeps it, so a connected node has it from its first request; a
coordinator without it, and a peer that advertises no ceiling (older than
v0.3.230), are bounded exactly as before — unknown is never "no room".

Pinned by `a_peer_is_never_handed_more_than_it_could_ever_hold` (parallax; null
control: an older peer stays unbounded), `a_model_past_every_holders_ceiling_is_refused_before_anyone_is_asked`
(greedy) and `a_model_no_holder_could_ever_hold_is_refused_by_the_planner` (end to
end through `gather_candidates`: split at 24 + 24 of 32, refused at 11 + 11,
control unbounded; every routine figure out of `gather_candidates` is within the ceiling —
red without the clamp, `Some(32)` against 24) — all three red with `within_ceiling` ignoring
the ceiling, the last also red with a peer priced from zero bytes. Rig:
`examples/ceiling_test.sh` (two nodes, private network namespace, the server's
cap at 80% of and just above its own admission footprint).

The same work found the cost curve itself bent by #228 (2b): the estimator
charges KV by `kv_layers`, and `segment_cost_curve` scaled the layer count but
not `kv_layers`, so every point charged the WHOLE model's cache and a partial
segment was charged all of it (the local planner under-counted what fits).
`process_pool::cost_curve_of` scales it, from points at the whole model and half
of it — Pinned by `the_segment_cost_curve_recovers_the_fixed_and_per_layer_terms`
(red without the scaling).

A note on what was NOT built. Learning from the refusal itself (Omega's other
half) would need the coordinator to tell a memory refusal from any other 503,
and it cannot: `LocalMemoryUnavailable` displays as `Service unavailable: {0}`,
so it flattens to `ServiceUnavailable` across the wire and is indistinguishable
from a spawn failure or a broken pipe. Recovering it from the message prose is
the #295 trap. Carrying it structurally is an additive protocol change, and the
benefit it buys — roughly one second on a request that fails either way — did
not justify it against the risk of refusing routes that would have worked.
(The 2026-10-07 report measured that second at 8.8 s and 87 s; the ceiling above
answers it without learning from the refusal at all.)

**Why the DP, and not only the check after it.** The local node is exempt from
"a capped candidate appears at most once" — prompt privacy needs it at both ends
(gotcha #481) — so the per-vertex cap cannot bound what it takes in TOTAL:
several local sub-ranges, each inside the cap, sum to the whole model, and
`merge_contiguous` hands it exactly that. The summed check ran after path
reconstruction, where failing abandons the WHOLE search rather than the one
chain that broke the rule. So a perfectly good boomerang through the peer that
held every layer was discarded along with it. Checked inside the DP, the bad
chain is simply never built and the search returns the cheapest one that fits.

**A capped PEER's figure is a total too, and it may be entered again only where
no chain keeps it whole (2026-12-16, FUTURE_WORK #614).** Until then a capped
peer could appear at most once in a chain. The live node's Qwen3.6-35B-A3B
(40 layers, 14:19Z) was held as: this node `[0, 2)`, Italy `[0, 14) [15, 22)
[32, 36)` (figure 14), Australia `[13, 33)` (40), a LAN processor `[12, 13)
[33, 40)` (6), a US peer with no room. Layer 39 is the LAN peer's alone and its
`[33, 40)` is past its 6, and layers 33-35 are otherwise only Italy's, so the
one chain that fits goes back to Italy for three layers (`[2, 13)` + `[33, 36)`
= 14). Parallax found no path, greedy routed past the figures, the LAN peer
refused, and the re-plan reported "not in pieces one chain of them can run in
turn": every 35B request failed. Now `capped_peer_takes` sums what a chain hands
a peer against its figure, never two of its ranges back to back. Every
pass of the search keeps every capped peer to one range — both tails, both
trust settings, the held-range retry, every rung — and the router asks for a
chain entering one again (`parallax::PeerVisits::AgainWhereItFits`) only once
all of those found nothing. Asked first inside each `route_over` call (the
first build), it turned the call's `Err` into an `Ok`, and every layer above
that tries something else on an `Err` — the untrusted-source pass, the other
tail, the held-range retry, the next rung — took the revisit instead of the
one-range chain it would have found (the pre-release review). Ranked freely, a second visit won
`a_range_ending_the_model_is_weighed_with_its_output_head`'s 70B (the fast tail
peer took 7 middle layers, the slow peer came back for the last 3). Its price
sees the second hop but not the second worker the peer runs beside the first.
So a revisit may rescue a request, never displace a chain that keeps peers
whole. Test `a_capped_peer_may_be_entered_again_while_its_ranges_fit_its_figure_together`
(red under the switch); A/B `SWARMLLM_CAPPED_PEER_ONCE=1`.

**One exception since 2026-12-26 (#427): where the second run leaves a whole computer out.** The same 35B on
2026-12-22 wrote 1.1 tokens a second over Australia `[0, 24)`, the LAN processor `[24, 28)`, here `[28, 32)`, Italy
`[32, 36)`, here `[36, 39)` and a US peer `[39, 40)`. A token took 891 ms: 169 to Australia, 257 to Italy, 391 to the
US peer, which computed 21 of them. The LAN peer, 1 ms away, held layer 39 too and had room for seven; the rule above
sent that one layer to a third continent. So once a chain with every peer in one run is chosen and crosses two peers or
more, the router asks for one with a second run allowed, every computer held to its own figure, and takes it only where it crosses a
computer FEWER and is priced a tenth cheaper (`parallax::leaves_a_computer_out`). A second visit pays its own round trip
(`second_visit_ms`): a figure timed on a split's steps spreads ONE visit's trip over its layers, so a second run read as
a few layers more, and over these candidates the cheapest chain cut Italy's four layers into two visits, 238 ms a token
unseen. Both halves of the rule are needed: the price does
not see the second worker the peer runs, which is why the 70B's chain above ranked wrongly, and that chain crossed as
many computers. One computer fewer is also one fewer that can end the reply. Not where the first chain's peers stand
together, with none of this computer's layers between two of them: its checks may stream or flow, which those of a chain
entering a peer again never do (`dsd_stream::stream_shape`), and no price sees that. And a computer that runs two parts is
not cancelled when one of them fails over (`distributed::runs_another_part`): a cancel ends everything of the request
there, the other part's cache with it (review, before the push). Tests
`a_peer_takes_a_second_run_where_that_leaves_a_computer_out` (that day's candidates) and
`a_second_run_displaces_a_chain_only_for_a_computer_fewer`; DIAG "a peer takes a second run of layers"; the same switch.
**Prior art:** none lets a server appear twice. Petals' chains (`sequence_manager.py`) only move forward over one span a
server, and Parallax's fixed-pipeline router (`request_routing.py`) refuses a repeat; exo's was not read.

The rule of 2026-12-16 alone left the 35B failing in a fresh state: with partial ranges off (#180) its whole ranges met
nowhere (Italy's `[0, 14)`, Australia's `[13, 33)`), no rung found a chain, and greedy cut the model past the LAN
peer's figure. It answered only once failed attempts had loaded `[2, 14)` and `[14, 33)`, whose ends the search
offers. So where no rung finds a chain, the router widens the search BEFORE greedy, each widening only where every
narrower one found nothing: partial ranges with each capped peer in one range (`scheduler::partial_ranges_before_greedy`,
A/B `SWARMLLM_PARTIAL_BEFORE_GREEDY=0`), then a capped peer entered again — both first on the rungs that hold every
peer to its own figure, then on the two past it, so a chain within every figure is preferred to one a peer may refuse
(a peer handed past its figure refused and the reply was lost, `PeersAtCeiling`'s note). DIAG "the first search found
no chain — routed with a wider one before greedy (#614)", naming the widening. It changes no plan the search made
before. Live
node, fresh state: it fired, and the 35B wrote 120 tokens. Greedy's cut ignores a holder's figure, and it was the
only plan for every split whose holders overlap.

Four things a change here must keep.

- **`LocalUnbounded` stays, as the LAST resort.** With no route even inside our own
  memory there is nothing to protect, and the loader's itemised refusal —
  which names the footprint, the budget and what to raise — is a better answer
  to a single-node install than "no route". This is why the fix is not simply
  "respect the local bound always".
- **The DP bound is a sound bound, not a complete search.** It is carried along
  the single best path, so a cheaper predecessor that exhausts the budget can
  hide a costlier one that would have fitted — the same approximation
  `used_capped` made then (gone since #614, which sums a capped peer's ranges along the chain). Both backstops behind it are unchanged: the
  exact summed check, and the next relaxation.
- **Every pass says which one it is.** The `PeersAtCeiling` line promises a
  re-plan and can now keep it: the only refusal it invites is a peer's, and
  `should_retry_after` retries that. The `PeersAtFaceValue` line says the
  margin has been spent and no more. The `LocalUnbounded` line promises
  nothing and says the loader will decide.
- **`Some(0)` still moves one layer.** Both the DP bound and the summed check
  apply `cap.max(1)`, so a privacy end can always be served and the search
  terminates.

**The general rule.** When a flag's name, doc or log line describes one
population and its parameter reaches all of them, that gap is the bug — and a
constraint checked after a search kills the search instead of the candidate.

**From the rules file (moved 2026-10-02):**

**`parallax::CapacityBound`** says whose `max_hostable_layers` a routing pass
honours, in four rungs: `Everyone`, `PeersAtFaceValue`, `PeersAtCeiling`,
`LocalUnbounded`. `assemble_pipeline_for` walks them in that order, and the
local layer budget is enforced INSIDE the DP — carried along the best path,
exactly as the capped-peer bitmask is — as well as by the exact summed check
after reconstruction.

**A capacity ceiling is a split POINT, not only a cap.** `route_shortest_path`
builds boundaries from `available_ranges` (disk) plus the model's and the
boomerang's ends; `max_hostable_layers` now also contributes the furthest a
candidate reaches from each range's start and the earliest it can start and
still reach the end. A cap can reject a proposed range but cannot propose the
one that fits, so without these a capacity-respecting route is not passed over —
it is not expressible, and every rung refuses down to the one binding nobody.

**A relaxation spends the safety margin before it spends the peer's own
number.** `max_hostable_layers_at_face_value` is the peer taken at its word with
`DELEGATE_VRAM_MARGIN` spent, and `PeersAtFaceValue` sits above
`PeersAtCeiling` so a route that respects what peers actually claimed is always
preferred to one that does not. Unknown is unbounded on every rung and always
was — `max_hostable_layers` answers `None` for an absent capability, a gossiped
zero, or an uncomputable per-layer size — so a relaxation can only ever act on a
figure that is present and real.

→ `docs/invariants/scheduling.md`

**Moved from `arch-scheduling.md` § "The relaxation is scoped to the figures that are actually unreliable" (rules-file trim):**  **`parallax::CapacityBound`** (`Everyone`, `PeersAtFaceValue`, `PeersAtCeiling`, `LocalUnbounded`) is walked in that order by `assemble_pipeline_for`; **each rung cuts split POINTS at the bound IT applies** (`route_over`'s `vertex_cap` against `capacity_charge`, beside the first rung's figure — #350: cut at the current figure on every rung, the ceiling rung could not propose the range that filled a peer's ceiling, and a route through this node's held layers went unfound); a relaxation spends `DELEGATE_VRAM_MARGIN` (`max_hostable_layers_at_face_value`) before the peer's own number. **No rung, and no greedy pass, goes past what a peer could EVER hold** — `NodeCapability::model_memory_ceiling_mb` weighed by its own admission arithmetic (`process_pool::ModelProcessPool::segment_cost_curve`, over the shards IT holds), clamped ONCE where candidates are built (`clamp_to_ceiling` in `gather_candidates`: `max_hostable_layers`, the face value and a published room), so delegation, the whole-model disqualifier and the standbys inherit it with the rungs; `NodeCandidate::within_ceiling` only for a figure a rung computes itself.

**The ceiling is held to the room a peer has had lately (2026-12-16).** A ceiling is what no amount of freeing gives past; a computer whose owner's programs hold its memory hour after hour never frees it. `6871fc97` (US, processor, 0 MB stated in 44 of 45 plans, 72 MB the most room it kept through any half hour of six) was planned at its ceiling — 18 of Qwen3.8-27B's layers on the FIRST rung, a stated 0 reading as "told us nothing" (`usable_bytes_for_layers`, gotcha #330) — and refused in 0.4 s on every request before the re-plan routed around it. `scheduler::ceiling_held_to_room_lately` holds the ceiling to the larger of the layers its published `ram_room_stood_mb` runs (`process_pool::layers_room_stood_runs`, the reading carrying's `carry_layers` uses) and its own figure now; never below the latter, so a peer with room now plans as before; untouched where no room is published (card nodes, builds before v0.3.347). Prior art: Kubernetes' `MemoryPressure` condition taints a pressed node `NoSchedule` whatever its allocatable and holds it `eviction-pressure-transition-period` (5 min) against flapping; here the stood figure's half-hour lows over six hours are the hysteresis, and the room NOW still counts (a request cannot wait out a transition period). Tests `a_peer_with_no_room_lately_is_not_planned_at_its_ceiling`, `a_ceiling_is_held_to_the_room_a_peer_has_had_lately`; A/B `SWARMLLM_PLAN_BY_ROOM=0`.

## A result the peer sent and a result we made up are not the same delivery

`LayerResult::locally_constructed` is the discriminator, and `#[serde(skip)]`
plus an explicit `false` in the binary decoder is the whole mechanism: the field
cannot survive either codec, so **anything that arrived over the network reads
false by construction**. `pipeline::local::wait_for_result` reads it to choose
between `SegmentOutcome::Returned` and `SegmentOutcome::AbandonedLocally`.

**Why it is needed.** Three paths end a forward by handing the waiter a
manufactured `LayerResult::error` rather than letting the wait expire — the ACK
fast-fail sweep (`fail_tensor_forward`), a peer whose connection closed and whose
re-dial failed (`fail_layer_results_awaiting`), and a closed pipeline stream. All
three complete the oneshot, so they land in the same `Ok(Ok(result))` arm as a
peer's own refusal, and the arm scored every one of them as an intact delivery.
Since the ACK deadline is 10-90 s inside a segment budget that ran to 300 s (the ceiling is now `SEGMENT_TIMEOUT_MAX_SECS` = 600 s),
that was the NORMAL way a dead link was observed: the peer-reliability term
shipped in v0.3.164 credited a peer whose link had died with a perfect delivery,
and the only thing that could ever score against a peer was the local compute
deadline expiring — a slow processor, not a lossy link.

**Not a string match.** The reason is a `String` and matching on it is the #295
trap; the wire format answers the question directly and cannot be reworded.

Three things a change here must keep.

- **A peer's refusal is still an intact delivery.** Out of memory or a missing
  shard is a perfect delivery of a "no", and the distinction is compute against
  transport — the one `failure_is_penalty_worthy` draws. Pricing a refusal as a
  lossy link steers traffic away from a peer whose network is fine. Pinned by
  `a_returned_segment_is_recorded_as_an_intact_delivery`, the control beside
  `a_forward_this_node_abandoned_is_not_credited_to_the_peer`.
- **A serving-side constructor may set it freely.** `LayerResult::error` sets it
  unconditionally because the wire strips it: a refusal built on the serving node
  reaches the coordinator as false. That is what makes the rule hold with no
  per-call-site decision to forget — the failure mode this codebase keeps
  hitting.
- **A test harness standing in for a peer must clear it.** Otherwise it simulates
  our own ACK sweep rather than the peer replying.

**The intact sample is taken on the prompt pass only; a failure is always
taken.** `note_segment_delivery` owns that rule. Two reasons. The path runs once
per segment PER TOKEN while the whole-model fast path (`remote_generate`) records
once per reply, and both feed one EMA at `ALPHA = 0.3` — `1 - 0.7^n` passes 0.99
by fifteen samples, so a 150-token reply over three segments (450 samples) buried
the single failure that ended the request and left the multiplier inert on the
path it was added for. And it is real cost on the per-token forward path: a
DashMap exclusive shard lock plus a `NodeId` clone per segment per token.

**`peer_delivery_samples` is logged beside `expected_attempts`**, because the
multiplier reads 1.0 both for a reliable peer and for one nothing is recording
for — the ambiguity that hid all of this, and the reason an accessor added to
resolve it is worthless while only tests can reach it.

**What this still cannot see, and must not be stretched to cover.** Loss on a
healthy TCP path shows up as retransmission LATENCY, not delivery failure — the
forward completes, slowly. So this term catches links that break, not links that
are merely bad, and it is not the fix for the netem case in issue #21. That needs
per-peer goodput (built since: `GoodputEstimator`, in the next section). Do not weight samples by payload size
as a substitute: the ACK estimator already declines transfer-dominated samples
(`ACK_OBSERVE_MAX_BYTES`) precisely because they measure the payload rather than
the peer.

**From the rules file (moved 2026-10-02):**

`LayerResult::locally_constructed` is the discriminator, and `#[serde(skip)]`
plus an explicit `false` in the binary decoder is the whole mechanism: the field
cannot survive either codec, so **anything that arrived over the network reads
false by construction**. `pipeline::local::wait_for_result` reads it to choose
between `SegmentOutcome::Returned` and `SegmentOutcome::AbandonedLocally`.

**A peer's "superseded" answer is not a delivery either (2026-12-16, FUTURE_WORK #611).** A worker answers a
call that a later call of the same request took over at its pool with the one phrase
`error::SUPERSEDED_BY_A_RETRY` (`ModelProcessPool::reply_channel_closed`, gotcha #180). Request `653a8982`: a
chained run here → TH → Italy `[35,64)` timed out at 57 s while Italy grew its worker, the segment was re-run
unchained, and Italy was sent the SAME step direct; the direct call took the chained call's slot, the chained call
answered "superseded" — and that answer, from the awaited node with its step equal or absent, ended the direct
call's wait. The request failed in 0.5 s while Italy was still serving it. `resolve_pending_layer_result` now drops
such an answer before matching (`error::names_a_superseded_call`), only for a result that arrived over the network;
the wait keeps its deadline, so a later call that never answers still fails over. The step check
(`ExpectedStep::admits`, #113) cannot tell the two calls apart: within one attempt a re-run sends the same position
over the same layers. Test `a_peers_superseded_answer_leaves_the_wait_for_the_later_call` (another error from the
awaited node still ends the wait). Prior art: gRPC and HTTP/2 match a response to its stream, never to the logical
request, so an abandoned call's reply cannot answer a new one; the wire carries no call id here, so the answer's
own words are what this node can read.

→ `docs/invariants/scheduling.md`

## Latency wants an average; capacity wants a maximum

`AckRttEstimator` (RFC 6298 smoothing) and `GoodputEstimator` (a windowed max)
are the two halves of "how good is our path to this peer", and they are
deliberately opposite in every respect. **`ACK_OBSERVE_MAX_BYTES` and
`GOODPUT_SAMPLE_MIN_BYTES` are the same number**: the round-trip figure is taken
only from SMALL forwards, where the time is the peer's, and throughput only from
LARGE ones, where the time is the payload's. A sample is dominated by one or the
other and cannot measure both.

**Why goodput exists at all.** Loss on a healthy TCP path is absorbed by
retransmission, so it appears as a transfer taking longer and NEVER as a forward
failing. That is why the delivery-ratio term (#495) structurally cannot see it,
and why a peer at 60 ms with 3% loss out-sorted one at 81 ms with none while
being 2.9x slower on a 513 KB payload — measured from outside, in a contributor's
netem lab (issue #21). It also captures a rate limit, which no small-message
probe can detect.

**Shaped after BBR's bottleneck-bandwidth estimator**, which solves the same
problem — deriving a path's capacity from whatever transfers an application
happens to make. Three rules taken from it, each of which is easy to get wrong
and two of which were:

- **A windowed MAX, not an average.** Samples come in low for reasons that say
  nothing about capacity. This is the same argument
  `mem_bandwidth::remeasure_keeping_the_best` already makes locally, and the
  exact opposite of what latency wants.
- **An app-limited sample may RAISE the estimate but never establish or lower
  one.** BBR uses such a sample only when it exceeds the current estimate; with
  no current estimate there is nothing to exceed, so it is discarded. Both
  halves matter and the second was missing at first: the max filter already
  stops a small sample lowering anything WITHIN a window, so the rule looks
  redundant until the window rotates — and a long conversation is one prefill
  then thousands of decode steps, so two rotations later a 2 KB forward would
  have established the figure at the speed of the decode loop. **A wrongly-low
  estimate is far worse than none**, because unknown charges no transfer while a
  low one charges an enormous one and routes around a healthy peer.
- **The round trip is subtracted before dividing.** An acknowledgement is sent
  once the whole message has ARRIVED (gotcha #446), so the observed time is
  propagation plus transfer, and `vertex_cost` charges latency separately.
  Leaving it in would double-charge it and would understate throughput worst on
  exactly the distant peers this exists to rank.

**How it is consumed.** `VertexCost::transfer_ms`, a term of its own — NOT folded
into `network_ms`, which is multiplied by `ASSUMED_FORWARD_PASSES`. The large
payload crosses once, on the prompt pass; every decode step after it carries one
position. It applies only to a segment that is entered per token AND does not
start at layer 0, because a first segment receives the PROMPT
(`ActivationUnits::PromptBytes`) rather than hidden states — three orders of
magnitude smaller — and charging a transfer that does not happen would penalise
exactly the split the search should be free to choose. Only the inbound
direction is charged: the return payload varies by shape, the network term
already carries the round trip, and a conservative stated term beats a
speculative one on a cost model whose own calibration is an open question
(`ASSUMED_FORWARD_PASSES`, `docs/FUTURE_WORK.md`).

**The payload is priced as it crosses (2026-11-12).** The goodput divides the
bytes that CROSSED, so the payload is the model's own width in the wire's Q8_0
(34 bytes a 32 values, every node's default `activation_compression`):
**`scheduler::PromptRowWidth`** (the width read once a plan, the bytes a value
per peer), carried as `NodeCandidate::activation_bytes_per_token`. It was a nominal 4,096 in f32
(16,384 bytes a token) for every model: a 70B's prompt (8,704 bytes a token)
was charged 1.88× what crossed, a 4,096-wide model's 3.8×, so a split's later
segments were priced dearer than the link made them. The nominal stays where
no header is held. Prior art: Petals' `measure_network_rps` (bandwidth over
`hidden_size` × the bits a value crosses as). A/B
`SWARMLLM_TRANSFER_BYTES=nominal`; test
`a_prompt_crossing_to_a_segment_is_charged_the_bytes_that_cross`.

**To a peer that reads rotated rows, at the bits they cross in (2026-12-20,
#647's follow-up).** Since #647 a prompt pass's rows cross to a peer advertising
`features::ROTATED_ROWS` at 5 bits (22 bytes a 32 values, 0.6875 a value); the
planner kept charging Q8_0, 1.55× the bytes that cross — a far reader's later
segment priced dearer than the link made it, the 2026-11-12 error again at a
smaller ratio. The encoding is now decided per peer by the answer the sender
narrows by, `pipeline_stream::prompt_rows_bits_to`, so the two cannot drift
apart; a peer that does not read them stays at Q8_0. A chained hop's sender is
assumed to narrow as this node does. Test
`a_prompt_crossing_to_a_peer_that_reads_rotated_rows_is_charged_its_narrow_bytes`;
A/B `SWARMLLM_ROTATED_ROWS=0` (the sender's own switch: nothing narrows, nothing
is priced narrow).

**Unknown charges nothing**, so a peer never sent a large forward is priced
exactly as before this existed — the standing contract of every routing input
here. Local and NEVER gossiped, like `ack_srtt_ms`: it describes OUR path to that
peer, which is not a fact about the peer. And `goodput_samples` is published and
logged beside the estimate for the reason `peer_delivery_samples` is: an
unmeasured path and a fast one are indistinguishable from the figure alone, and
that ambiguity is what hid #495 being inert.

**A test for a max filter must cross a window boundary.** `rotate_for_test`
exists because each half-window is five minutes (`GOODPUT_WINDOW_HALF`) and the app-limited rule governs only
what happens across rotations — the first version of its test passed with the
rule disabled.

**From the rules file (moved 2026-10-02):**

`AckRttEstimator` (RFC 6298 smoothing) and `GoodputEstimator` (a windowed max)
are the two halves of "how good is our path to this peer", and they are
deliberately opposite in every respect. **`ACK_OBSERVE_MAX_BYTES` and
`GOODPUT_SAMPLE_MIN_BYTES` are the same number**: the round-trip figure is taken
only from SMALL forwards, where the time is the peer's, and throughput only from
LARGE ones, where the time is the payload's. A sample is dominated by one or the
other and cannot measure both.

→ `docs/invariants/scheduling.md`

## A peer no forward has timed is priced by the least of its last four exchanges (2026-12-17, #616)

Until a forward to a peer is acknowledged (`ack_srtt_ms`), the planner priced it by
`PeerInfo::latency_ms` — the LAST raw sample of the PEX exchange (every 120 s) or the
health pong (a ping flood-published over gossip, answered direct, every 30 s). After a
restart that is every peer, and one sample can read 3-7x its link: the 27B's first plan
on 2026-12-16 priced Australia at 956 ms against the 128 it read three minutes later,
and went Italy's processor → TH → AU, 160 tokens in 160 s (the next plan, with AU at
128, ran 5.05 tok/s); on 12-17 Italy's first sample was 1,188 against a direct-exchange
minimum of 339 (`n1216b/pingsrc/s1.txt`, the live node polled every 2 s, 4-8 min after
a restart).

**Now `SharedState::priced_round_trip_ms` is the planner's figure**: the forward's
smoothed figure where one was timed, else the least of the last four exchange samples
(`daemon/state/exchange_price.rs`, both writers, a sample older than 10 min ignored),
else the last sample. Read by `PipelineScheduler::get_peer_metrics` and
`allocate_offline`; shown as `priced_rtt_ms` beside `latency_ms` in `/api/admin/peers`.
**`latency_ms` itself stays the raw last sample** — `prompt_admission`'s answer wait and
`remote_generate`'s hole wait build DEADLINES from it, and `whole_prompt_floor`
subtracts it from a measured wait; a low figure would cut a slow peer's wait short
exactly when it is slow.

**Why the least of four**, against this section's neighbour "Latency wants an
average": the average is for the ACK estimator, whose samples are many and whose miss
must double the deadline (RFC 6298). An exchange sample after a restart is one of a
handful, and its error is one-sided — queueing behind a busy event loop or a gossip
hop only ADDS. Measured on `s1.txt` (each peer's sequence rebuilt from the polls;
worst / mean over 4.5 min against the direct minimum): RFC 6298's smoothing, seeded by
Italy's spike, priced it at 833 on average against 339; the median of three at 400; the
least of four at 340. On the other seven peers all three sat within ~15%. A genuinely
slower link is priced slower once four newer samples exist (two minutes at the pong's
rate) — `only_the_last_four_count_so_a_link_that_got_slower_is_priced_slower`.

**Prior art**: Ledlie, Pietzuch, Seltzer, "Stable and Accurate Network Coordinates"
(ICDCS 2006) § 4.1 — the Moving Percentile filter, "a variant on the Moving Median
filter": of the windows and percentiles tried on a PlanetLab trace with "rare but
persistent" high outliers, "the 25th percentile of the previous four observations
(i.e., the minimum)" best predicted the next observation, and "short histories, e.g.,
only four observations, achieve the best performance". Their NSDI 2007 Azureus study
used "a simple, short, moving median". We take the predictor for the PRICE only; the
coordinate keeps `LatencyFilter`'s 30-minute minimum, a DISTANCE.

A/B `SWARMLLM_EXCHANGE_PRICE=last` (the last sample, as before). Test
`a_peer_no_forward_has_timed_is_priced_by_its_least_recent_exchange_not_a_lone_spike`
(red under the switch). **Not covered**: a peer's first ~90 s, when its window holds one
or two samples — the first can still be the spike. The field read: `priced_rtt_ms`
against `latency_ms` in `/api/admin/peers` in the first minutes after a restart.

## What a peer costs per VISIT is not what it costs per layer

**Rule**: `.claude/rules/arch-scheduling.md` § "What a peer costs per VISIT".

### The measurement

A forced 4-segment spread on 2026-09-20 (`llama-xlam-2-8b`, gotcha #659)
produced three readings that together say the cost model was missing a term:

1. **The slow member dominates regardless of how few layers it gets.** One
   sample put **2 of 32 layers** on the slow peer and time-per-token went
   **152 ms → 3768 ms** — the other 30 layers cost less than those 2. Identical
   shape to the 2026-09-05 privacy report, where 2 of 36 layers were 55.3 s of
   73.8 s.
2. **Peer speed does not track RTT.** Solo on one model: 105 ms → 5.39 tok/s,
   1043 ms → 2.66, 643 ms → **0.48**. The peer a second away is five times
   faster than the one two-thirds of a second away.
3. **A wider spread is not costly for its hops.** The chain runs peer-to-peer;
   the coordinator makes one round trip. The cost is compute on the worst
   member.

### Why the model could not express it

`PeerSpeed` normalised every decode sample to `segment_ms / layers` and priced a
candidate at `coefficient × layers`. That is a line through the origin, so it
asserts a peer given half as many layers costs half as much — and reading (1)
says that is false by more than an order of magnitude.

The arithmetic of the mistake: a peer whose real cost is `1000 + 5 × layers`,
measured over 32 layers, records `1160/32 = 36.3` ms/layer. Priced for 2 layers
that is **73 ms**, against a true **1010 ms**. The router picked the cheapest
option available and the option was fictional.

### The fix

`LinearFit` — decayed least squares on `(layers, segment_ms)`, weighted like the
EMAs beside it so one sample moves it by `ALPHA`. Five running sums, no history
kept. `decode_terms()` solves it, and `NodeCandidate::observed_fixed_ms_per_visit`
carries the fixed half into `vertex_cost`'s existing per-visit slot — the one
already multiplied by `ASSUMED_FORWARD_PASSES` for a segment entered per token.

### What a change must keep

- **The fallback, which is most peers.** Two terms are separable only when the
  samples span differing widths; a peer holding one shard of one model is
  always given the same width, and `TWO_TERM_MIN_LAYER_VARIANCE` declines there.
  `None` prices exactly as before this existed — that is what makes this safe to
  ship without a live routing experiment.
- **The two fields are read together.** The fitted SLOPE beside a fixed cost of
  zero prices a peer below what either model says alone.
- **Never derive the fixed term from `latency_ms`.** Reading (2) is the whole
  reason it is measured; a ping says nothing about what a peer does to a chain.
- **A negative slope declines; a negative intercept clamps.** Cost falling with
  width is not a peer behaviour, it is one stall on a narrow segment. An
  intercept below zero is noise around a quantity that cannot be negative, and
  declining there would make this fire only for expensive peers — a bias, not a
  safeguard.
- **The fit expires with the ranking figure** (`RANKING_STALE_AFTER`), or a peer
  that fell out of rotation keeps its price for ever. That is the routing
  ratchet, and it falls hardest on modest hardware.

### Still open

**The precondition IS met on the live fleet** — checked rather than assumed,
2026-09-21, from the release node's own log: **12 distinct models** routed
(22 to 48 layers) and chains of 1, 2, 3, 4 and 7 segments, so a peer in regular
use is given several different widths. A fit that could never identify would
make this inert, which is the failure mode to rule out first.

**Not yet confirmed on a live multi-node run.** It is guarded by unit tests
built from the measured numbers, and a null control — reverting the one line in
`vertex_cost` turns
`a_narrow_segment_on_an_expensive_peer_is_priced_near_its_full_cost` red. What
is missing is a field reading: `observed_fixed_ms_per_visit` is on the candidate
DIAG line and on `/api/admin/peers` as `decode_fixed_ms_per_visit` precisely so
the first live occurrence can be read off rather than inferred. **Check it is
ever non-null before claiming this changed anything** — a fit that never
identifies is inert, and this repo has shipped an inert instrument twice.

**From the rules file (moved 2026-10-02):**

`PeerSpeed::decode_terms` fits `segment_ms ≈ fixed + slope × layers` per peer,
and `NodeCandidate::observed_fixed_ms_per_visit` carries the fixed half into
`vertex_cost` as the per-visit term — the one already multiplied by
`ASSUMED_FORWARD_PASSES` when a segment is entered per token.

**Sizing a segment small does not make it cheap.** A peer given 2 of 32 layers
took a chain from 152 ms/token to 3768: the other 30 layers cost less than those
2 (gotcha #659). A purely proportional coefficient prices those 2 layers at a
sixteenth of the peer, which is precisely why the router put them there.

⚠ **The fixed cost is NOT the round trip and must never be derived from one.**
On this fleet a peer 1043 ms away is five times faster than one at 643. Ping
measures the path; this measures what the peer spends per visit.

**The fallback is the safety argument, not a detail.** The two terms are only
separable when a peer's samples span differing segment widths — a peer holding
one shard of one model never does — and `None` prices it exactly as before.
`observed_latency_ms_per_layer` and `observed_fixed_ms_per_visit` are read
TOGETHER: the slope beside a zero fixed cost prices a peer lower than either
model alone.

**Until a fit has two widths, the one certain part of the visit is taken out: our round trip (2026-12-26, #770).** The proportional
EMA holds the trip spread over the layers it was timed at, so every OTHER width was priced wrong, a narrower one too cheap. gpt-oss-20b
from this laptop: Australia, 142 ms away, timed at 19.8 ms a layer over steps of 8, was priced 99 ms a pass for five layers against 158
for eight, and the plan bought those 59 ms with a processor for layers 16-17 and a second visit here for 18. It served the five layers
in 21 ms and the eight in 22: the way there is crossed whole. Once it had been timed at both widths its fit read 155.6 ms a visit and
1.24 a layer, but only after the detour had been run. Straight over the two cards a round took 222 ms with 14 + 10 layers, and 226 on the
detour with half the guesses in a check.

`NodeCandidate::visit_and_layer_ms` splits the figure in (ms a visit, ms a layer) with what `decode_figure_off_our_link` takes out;
at the width it was timed at the two add up to the figure. `vertex_cost_as` charges the visit as network, to the first part of a run on
that computer only; `second_visit_ms` adds what a second run's own visit leaves of the trip: nothing as a rule, but nearly all of it
where the layers' floor (`prior_ms_per_layer_over`) kept the trip in their price; greedy's
`estimated_cost_per_layer` takes the layers' figure alone, since it adds the trip itself (a measured far peer paid it twice). What
the peer spends on a visit beyond the trip stays in the layers until a fit finds it (#659: the fixed cost is not the round trip). Not
for a figure that never held the trip: a prompt pass's, a hop's own report, a fit's slope. Tests
`a_narrower_segment_far_away_still_pays_the_whole_trip` (the live candidates; red under the switch) and
`a_trip_is_charged_once_a_visit_however_its_run_is_cut`, `a_second_visit_costs_the_whole_trip_where_the_layers_kept_part_of_it`. A/B
`SWARMLLM_VISIT_TRIP=spread`.
Seen on the real link the same day: with the switch the planner sent the two questions round by the processor (4 segments, 5.7 and 5.5 tok/s),
without it straight over the two cards `[0,16)` + `[16,24)` (7.5 and 6.3).
Prior art: Petals prices a server's blocks and the ping into its span apart, the ping once an entry (`sequence_manager.py`).

→ `docs/invariants/scheduling.md`

## A whole hand-off is priced off our link, not by a split's round trips (2026-11-19)

**Rule**: `.claude/rules/arch-scheduling.md` § "A whole hand-off is priced off our link".

`parallax::vertex_cost_as` prices a whole-model hand-off (and a led chain's head
and later segments) from the peer's DELEGATED figure — what its whole replies
delivered. Where it had none, it fell back to the split's decode figure "as an
UPPER BOUND", on the argument that the overcharge "applies only until this peer
serves one delegated request". That argument is circular: the bound is what keeps
the hand-off from being chosen, so it is never timed, and the figure is memory
only, so every restart starts the loop again.

**Measured on the live node, 2026-11-19 14:54-15:00Z (v0.3.300, the overnight
tier run `~/swarmllm-gate/tier_1119n`)**: Qwen3.6-35B-A3B; the Australian RTX 3060
`aa3d1e66` (132 ms) holds it whole and ran it whole at 35-36 tok/s that morning
(field run #428). The first request (a 32-token warm-up) went to a split here
[0,14) + Australia [14,40) by 2 s of cold load (31.3 s against 29.4 s). Its 26
decode steps put Australia at `observed_ms_per_layer=5.86`, `DecodeSteps`, no visit
term (one width): 152 ms a step, 132 of it our round trip. From then on the whole
hand-off was priced 5.86 × 40 layers = 234 ms a token (`cost_compute_ms=26262` for
112 passes) where it delivers ~28, and the next two replies took the split: 4.45
and 4.32 tok/s, 37-38 s for 160 tokens.

**The fix**: `NodeCandidate::decode_figure_off_our_link` takes our round trip
(`latency_ms`, the AckRttEstimator's) back out of a `DecodeSteps` figure over the
width those steps were timed at (`TimedOn::DecodeSteps { layers }`, the decode fit's
weighted mean width — the same samples as the EMA), never under the per-device
prior of the range priced (a split's figure describes ITS layers' devices; a whole
run may put more on the processor), never over the figure itself; the hand-off then
pays its one round trip once. On the case above: 5.86 − 132/26 = 0.78 ms a layer,
floored at the prior's ~1.54 (13 of 40 layers on the card, 6.5 tok/s processor) →
~62 ms a token, against ~28 delivered — still pessimistic, 4x less wrong. Not where
a fit holds the visit apart (`observed_fixed_ms_per_visit`: its fixed term already
carries the trip), nor for a prompt-pass or a hop's own figure (neither carried it).
Test `a_whole_hand_off_is_not_priced_by_the_round_trips_of_a_split` (red with the
helper answering `None`: 5.86 a layer again).

**Measured on the request, 2026-11-19 21:12-21:21Z (`~/swarmllm-gate/tier_1119r`, main's card build)**: one
split forced here `[0,14)` + Australia (5.22 tok/s, as v0.3.300's warm-up), then three asks by main's own
routes. The price fired — Australia whole at `cost_compute_ms=7134` from `observed_ms_per_layer=6.09`
`DecodeSteps` — and every ask still took a split (4.50, 4.25, 4.24 tok/s; v0.3.300 4.32-4.45). So this
rule fixes the price only. ⚠ A fresh start is no test of it: with no split run first there is no
decode figure to correct, and v0.3.300 hands the 35B over whole too (27-34 tok/s, `tier_1119p`). The
other contributors, read off the plan: the split's yield was priced at 1.86 tokens a round for a first
segment whose worker had loaded without the drafter (159 rounds for 160 tokens; 12.8 s predicted, 36.9
measured), and Australia's whole run carried its cold load (~20 s of 28.2, FUTURE_WORK #481 (2)); a
prose ask took a 4-part chain priced 13.2 s over Australia whole at 7.7 under the optimistic split prior.

⚠ **This is not deriving a visit's fixed cost from ping** (§ above): what is left
after the trip comes out still holds the peer's own per-visit work, spread over the
width. It removes the one part a hand-off provably does not pay per step — our own
measured round trip — and nothing the peer spends.

Prior art: Petals keeps a server's compute throughput (self-reported, timed with
`torch.cuda.synchronize`) and the client's own ping as SEPARATE terms
(`sequence_manager.py`, #362), never one end-to-end figure.

What it does not fix (other contributors, diagnosis rule 6): the split's own price
was 4x optimistic (9.4 s predicted, 37.3 measured — 2.3 tokens a round from code
replies with thinking off, 1.2 with thinking on), and a peer warm with a split's
range is charged the rest of the model's load (32 s) on every later request, so the
split is kept while it stays warm.

## A reply is priced for no more passes than it may take

**Rule (2026-10-18, FUTURE_WORK #3, #3 (b)).** `NodeCandidate::forward_passes` is the
number of passes every per-token cost is charged for: the mean length of this
model's recent replies (`daemon::state::reply_lengths::ReplyLengths::expected`,
the last 32 that finished, once there are 4), else `ASSUMED_FORWARD_PASSES`
(64); then capped by the request's `max_tokens` where that is smaller, and at
least 1. `publish_request_trace` records each completed reply's length (the one
writer); `gather_candidates` reads the expectation (the one reader). The
router sets the budget once, where its two prompt plans meet
(`distributed_exec`: `PromptPlan::with_reply_of_at_most`); `gather_candidates`
copies it onto every candidate; `vertex_cost` (compute, a per-token hop),
greedy (`estimated_cost_per_layer`, which spreads the load and the prompt over
the passes) and `note_route_prediction` (the logged `assumed_forward_passes`)
read it. The candidate log line prints `forward_passes`.

**What it replaced.** A flat 64 for every request. The cost model weighs terms
paid ONCE (reading the prompt, loading the model, a hand-off's one trip, the
prompt pass's transfer) against terms paid per token; at 64 passes a reply
allowed 16 tokens had its per-token side priced four times over, so a load or a
long prompt counted for a quarter of what it does.

**Measured** (live node, 2026-10-18 06:32-06:38Z, `~/swarmllm-3/collect.sh`:
qwen3.5-9b, xLAM-2-8B and Qwen3-30B-A3B at `max_tokens` 16/64/160, priced
splits through AU, IT and BE peers, `examples/split_cost_terms.py --rows`):

- **The six replies capped at 16 tokens** ran at a median 0.49 of their price
  (0.10-1.08). Re-priced at 16 passes (compute and per-token hops × 16/64; the
  prompt, the load and a hand-off's one trip unchanged) the same rows read 0.97
  (0.25-1.41).
- **A reply the request does not bound is still mis-priced by its length.** Two
  whole-model hand-offs measured per token (AU, BE) ran 2.49x and 2.62x their
  price at 160 tokens, 1.18x at 64 — the error is tokens ÷ 64 where the
  per-token figure is right. **Fixed the same day (#3 (b))**: the expectation is
  the model's own recent mean, so a model answering at 160 tokens is priced for
  160 passes. A request a caller bounds below that is still capped by its bound.
  Why the MEAN: a pass costs the same wherever it falls, so the expected cost of
  a reply is the cost of its expected length; a median would price a model with
  a few very long replies as if they never happened. It is the baseline the
  length predictors in the literature are measured against (S³, Jin et al.
  2023; "Response Length Perception", Zheng et al. 2023). What it leaves: the
  spread of ONE model's replies around its mean — a request has no length the
  router can read before it is written.
- The field (2026-10-06): `max_tokens=24` replies priced 16-19x their time.

**What a change must keep.**

- **Never raise the assumption from `max_tokens`.** It is a loose ceiling — 2048
  when the caller names none (`DEFAULT_REPLY_BUDGET`) — and charging a split
  2048 crossings would price every boundary out (the reason the constant was
  fixed in the first place). Only a MEASURED length raises it.
- **Only a finished reply is a sample.** `record` takes `Outcome::Ok` replies
  with at least one token; a failure stops early and would drag the mean down
  for the routes that failed most.
- **One reading.** A path that multiplies by the bare constant prices the same
  request two ways, and the gates that compare two prices (`RoutePrices`,
  `costs_more_than_staying_here`) then compare different units.
- **The once-per-request terms are not scaled.** A load or a prompt is paid
  once whatever the reply's length; the bound changes only how many times the
  per-token side is counted beside them.

Tests: `per_token_costs_are_charged_for_no_more_passes_than_the_reply_may_take`,
`a_short_reply_is_not_sent_to_wait_for_a_faster_peer_to_load` (a 16-token reply
stays on a slow local copy rather than wait for a 4x faster peer's load), and
`a_reply_allowed_sixteen_tokens_is_priced_for_sixteen_passes` (the budget
reaches the recorded prediction, and once the model has 4 replies of 200
tokens a request allowed 2,048 is priced for 200, one allowed 16 for 16) — all
three red with the bound off, the last red with the learned length off.
`reply_lengths`: `the_expectation_is_the_mean_of_recent_replies_once_there_are_enough`,
`only_the_most_recent_replies_count`.

**Before four replies have finished, the prior is one reply beside them (2026-11-13).**
`ReplyLengths::expected` returned `None` until `BEFORE_TRUSTED` (4) replies of the model had
finished, and the planner priced every one before that at `ASSUMED_FORWARD_PASSES` — all or
nothing. On a fresh node (the rig's empty data directory, which is also a newcomer's first hour)
three 160-token hand-offs of Qwen2.5-14B to an RTX 3060 in Australia were each priced 2.9-4.2 s
and took 11.9-13.4 s (`real_link.sh` arms `flowall`, `predicted_ms=2922 … assumed_forward_passes=64`
against `total_ms=13143`): 2.5x of the 3-4x from the length alone, the rest the peer's stated
speed (1.5x) until its first warm reply was timed. Now the prior (`split_rounds::
PRIOR_REPLY_TOKENS`, the same 64, pinned by `every_prior_reply_is_the_planners_assumed_reply`) is
counted as ONE more finished reply in the same mean — 112 after one 160-token reply, 128 after
two, 136 after three, the replies alone from four. One pseudo-observation is how this crate
already starts what it has not measured (`YieldPrior`, `AcceptanceEstimate`); DB2's LEO (Stillger
et al., VLDB 2001) corrects a cost model's input from each execution rather than waiting to trust
it. Mostly a matter of honest predictions: every route's per-token terms scale with the passes, so
the length moves a choice only where a once-a-request term (a cold load, a prompt) meets a
per-token one. Test `a_first_reply_moves_the_price_beside_the_prior` (red all-or-nothing).

## A split is priced for the rounds it takes, not the tokens it writes

**Rule (2026-10-19, FUTURE_WORK #3 (d)).** `NodeCandidate::rounds_entered(range,
num_layers)` is the single answer to "how many rounds are a split segment's
per-token costs charged for": `forward_passes()` divided — for a SEGMENT (a range
short of the whole model) in a chain this node DRIVES — by the tokens a round
of this model's recent splits yielded (`daemon::state::split_rounds::SplitRounds::
tokens_per_round`: the last 32 finished splits' tokens over their rounds, once
there are 4, never below 1), at least one round. `vertex_cost` (role
`DrivenFromHere`), greedy's spread of the once-per-request terms and the logged
`assumed_tokens_per_round` (`parallax::chain_tokens_per_round`) read it. A whole
model, and a chain its head leads, keep `forward_passes()`.

- **Counted where a round LEAVES, whichever path ran**: `RequestTrace::
  note_decode_round` at `forward_through_segments` past the prompt pass (the
  plain loop) and `forward_verify_through_segments` with any guesses (the
  drafter's rounds, the n-gram loop's hits and misses). A new path that sends
  through those is counted without knowing it.
- **A path whose forwards OVERLAP counts the round trips it WAITED** (2026-10-29):
  the flowing tree (`dsd_flow`) and the continuous stream (`dsd_stream`) count,
  when they end, their decode time over the least time any forward took to be
  answered, at most one a forward (`split_rounds::round_trips_waited` →
  `SharedState::note_decode_rounds`). Counted one a forward — as both were — the
  14B's flow over TH ↔ AU (~420 ms, 0.5B drafter, `fr/real_link_{finishhere,leaf369}`)
  read 0.44-0.63 tokens a round on prose and 1.1-1.7 on code: floored to 1, a
  split that ran at 7-9 and 17-22 tokens a second was priced at ~2, and since
  the figure is per model one such reply among four tree-round replies took
  their ~4 tokens a round to 1.7. Counted as waited, the same replies read
  3.2-4.3 and 7.7-10.3 (37-50 and 15-21 rounds at a least answer of 405-474 ms),
  which at the plan's round of hop + one pass (~450 ms) is the speed they ran
  at; with the far card saturated (this node 12 of 48 layers, answers queued up
  to 2.2 s, `fr/real_link_flow`) 1.6-1.8 and 4.3-4.4, so a queue is charged as
  rounds, not hidden. The LEAST answer, not a mean: a queued answer's time is
  the queue's, which the count must show. What a change must keep: the count is
  in the PRICE's unit (a round = one crossing + one pass), so read the plan's
  round cost against the least answer before changing either; and at most one
  round a forward, so no reply is priced slower than the old count priced it.
  The figure stays per model: a lopsided split's low yield prices an even split
  of the same model too (`split_rounds` module doc).
- **A flow's yield is credited only where every segment runs all on its card**
  (2026-12-17, gotcha #1321), for a model that guesses ONLY in a flow
  (`DrafterUse::ForARecurrentTarget`, `NodeCandidate::guesses_only_in_a_flow`; since 2026-12-26 in rounds elsewhere). The
  27B on the real fleet: the plan leaving the drafter room — here `[0,1)`,
  Australia `[1,64)` with `card_layers=31`, so 32 layers on its processor — was
  priced 35,975 ms at the 1.31 tokens a round flows had yielded over an
  all-card far end, against the plain `[0,21)` + `[21,64)` at 40,157 ms; it ran
  45,005 ms, 0.66 a round, 3.6 tok/s (140 of 1,147 guesses kept, checks 864 ms
  fixed, answers queued 293-763 ms on a 131 ms link), where the plain split
  measured 4.43 tok/s the day before. Uncredited, the room plan prices 44,783.
  The queue is the mechanism: a far end running layers on its processor answers
  the flow's overlapped forwards slower than it sends them, and the count above
  charges a queue as rounds. Both halves: `NodeCandidate::rounds_entered`
  charges a vertex not all on its card (`runs_all_on_card` = `has_gpu` and
  nothing of the range beside the card, `layers_by_device`) a round a token, so
  the SEARCH sees it; `parallax::flow_yield_holds_for` strips the plan's yields
  in `priced_for_split` where any segment is not, so a card segment of a mixed
  plan is not credited either (a flow runs no faster than its far end) and the
  completion line reports no yield. A drafter that guesses on every path keeps
  its credit: a round's acceptance does not wait on the far end, and a 70B on
  this fleet has no all-card cover. Prior art: Sequoia (Chen et al., 2024)
  sizes its tree per HARDWARE because a tree's yield depends on the machine
  that verifies it; `led_passes`' "a credit this node cannot check" here.
  Test `a_flow_yield_is_credited_only_to_a_plan_whose_every_segment_runs_on_its_card`
  (fails with `SWARMLLM_YIELD_BY_PLACEMENT=0`, its plan half alone too).
  Residual: the flow's own gate still asks a peer only `models_run_on_card`
  (`pipeline::every_segment_runs_on_a_card`), and a mixed run still records
  into the per-model figure — the planner's answer is not yet carried in the
  plan (FUTURE_WORK #574).
  **Only where the yields ARE a flow's** (pre-release review, 2026-12-17):
  `scheduler::yields_are_a_flows` sets the flag only where the model guesses
  only in a flow AND `engine_drafter_room_for` leaves a drafter room — the
  record's own arm question (`SplitGuesser::AsPlanned` vs `WithoutTheDrafter`,
  gotcha #1323). The first cut asked the target alone (`DrafterUse::for_target`),
  so on a node with no drafter for a recurrent model — whose main arm holds what
  the n-gram loop wrote, which no far end queues — every plan with a processor
  share was priced at a token a round. And exploring the arm without the
  drafter waives the cold load as exploring a split's yield does
  (`scheduler::exploring_waives_the_load`): charged the plain plan's ~21-layer
  load against the room plan's one, a fresh node's one optimistic request could
  lose every time and the arm stay unmeasured. Tests
  `a_split_yield_is_a_flows_only_where_a_drafter_has_room`,
  `exploring_the_arm_without_the_drafter_waives_the_load` (red with each off).
  Open from the same review, judged too small to hold the release, and both
  FIXED on main the same day: the plan-level check (`flow_yield_holds_for`)
  asked `runs_all_on_card` with `ahead` 0 where the search passes the real
  `ahead`, so a node holding two back-to-back segments of one plan had its
  second judged as if nothing ran before it — it now walks the plan with
  `layers_ahead_in_run`, as `chain_cost_terms` prices it (test
  `a_second_segment_of_one_machines_run_is_asked_with_the_first_on_its_card`);
  and a route preview or warm-up advanced the no-drafter arm's exploration
  counter as a request does — `scheduler::without_the_drafter_prior` now asks
  the schedule only for `Purpose::Route` (test
  `a_route_preview_moves_no_exploration_of_the_arm_without_the_drafter`).
- **Recorded once per finished attempt** by `PipelineExecutor::execute`
  (`note_split_rounds`: tokens over rounds + 1, the prompt pass yielding the
  first token, so a plain loop reads exactly 1) — only for two or more segments,
  a round that ran HERE, and a request that may guess ahead.
- **One request-side question on both sides**: `pipeline::request_may_guess_ahead`
  (a guess-check path switched on — the drafter's or the n-gram loop's — no
  adapter or image, a model that can take a guess back). The router asks it
  into `PromptPlan::with_guessing_ahead`; the executor asks it before
  recording. A request it answers no for runs one round a token, and recording
  it would lower the figure for the requests it prices.
- **Kept across restarts** (2026-10-29, `daemon::state::recent_by_model`): both
  figures the price divides by and multiplies by — `split_rounds` and
  `reply_lengths` — are stored in redb (tree `measured_here`, beside the load
  rate) on the health monitor's tick and at shutdown
  (`SharedState::persist_measured_here`) and read back as the state is built
  (`restore_measured_here`). In memory only, every restart — every node at every
  auto-update — priced a model's first four splits at one round a token and its
  first four replies at 64 passes: the 70B's first three splits after .261's
  update were priced 128.6 / 138.6 / 130.4 s and took 74.7 / 56.8 / 54.9 s, 2.2
  tokens a round charged as one. Linux's `tcp_metrics` keeps a measured round
  trip the same way; Petals keeps its measured throughput on disk under a
  VERSIONED name (`server/throughput.py`, `throughput_v5.json`), so a change in
  what is measured starts afresh — here the record's `counted_as`
  (`ROUNDS_COUNTED_AS`, `LENGTHS_COUNTED_AS`): **bump it where what a round or a
  length counts changes**, or a figure counted the old way is priced. Counts
  only, per model id — nothing a reply said.

**What it replaced.** Every split was charged its compute and its hops once per
TOKEN. The guess-check paths cross once per ROUND — several tokens where the
guesses hold. On this node's #273/#275 rigs (2026-10-14/15, n=25) the splits with
a drafter ran in **0.39** of their price.

**Research.** vLLM reports exactly this figure as its "mean acceptance length"
(tokens per verification step, the bonus token included; `docs.vllm.ai` §
Per-Request Acceptance Metrics); SmartSpec (Liu et al. 2024, arXiv 2406.14066)
and SGLang's adaptive speculation steer by a running average of it. The
expectation is Leviathan et al.'s (1−α^(γ+1))/(1−α), here MEASURED rather than
derived from α and γ, so the n-gram loop, the stream and a γ that walks are all
covered by one number. SmartSpec's known trap is the one this leaves: a check of
several positions costs more than one step where a segment computes on a
processor (its batch time is linear in positions). The γ controller holds such
a check short and stops guessing where it does not pay
(`dsd_controller::best_gamma_for_check`), and the stream's overlap — counted as
whole rounds — errs the other way.

**Measured.** `examples/split_rig.sh repeat`, 2026-10-19 (`RIG_NETNS=1`, both nodes on the
processor: Qwen2.5-Coder-7B split A [shard 0] + B [the rest], the 0.5B drafter on A,
seven greedy asks of 120 tokens; `scratchpad/rounds3d.sh`). Every ask took the
drafter's stream and logged `decode_rounds=72 tokens=120` — 1.64 tokens a round —
and from the fifth ask (four to trust) the planner read
`split_tokens_per_round=Some(1.64)` and the line `assumed_tokens_per_round=1.64`.
Asks 5-7 (65.8 s each) were priced 85.4 s (0.77); priced a round a token at the
same 120-token reply length they would have been 133.4 s (0.49). What is left
is the price of a round (1.03 s priced, ~0.8 s taken), not their number.
**Why the count and not α:** the drafter's own figures (α 0.73, γ 2) give
Leviathan's 2.26 tokens a round — ~53 rounds — but the stream sent 72 chunks,
39 of them on guesses already refused, and on this rig the time followed the
chunks. A figure derived from α would have priced it ~30% low.

**What a change must keep.**

- **Measured, never derived.** A figure from α and γ prices the drafter's rounds
  and nothing else; the count is what every path actually did.
- **Never below one token a round.** A stream's chunk sent on guesses that were
  then refused overlapped another; it must not price a split above the one round
  a token it was priced at before.
- **Not for a whole model, not for a led chain.** A hand-off or a local run
  guesses inside one worker, timed as it does; a led chain's head guesses with
  what IT holds, which this node has never measured.
- **The prompt is not divided.** It is read once whatever the rounds.

Tests: `a_split_whose_rounds_carry_three_tokens_is_priced_for_a_third_of_the_rounds`
(compute and hops ÷ 3, the prompt unchanged, a request that may not guess ahead
priced as before, the prediction records 3.00),
`a_round_of_a_split_is_counted_where_it_leaves_and_the_prompt_pass_is_not`,
`a_finished_split_is_recorded_at_its_tokens_a_round_only_where_it_is_priced_so`
— each red with its part switched off (the divisor, the plain-step count, the
check count, the request gate, the split gate). `split_rounds`:
`a_models_splits_yield_their_tokens_over_their_rounds`,
`a_round_is_never_priced_at_less_than_a_token`, `only_the_most_recent_splits_count`.

**A split no split of the model has run for starts from a prior, and is now and then priced
optimistically (2026-11-13, FUTURE_WORK #3 (j)).** The figure above is learned only from splits
that RAN, so before any had, every split was priced at one round a token — and where its gain is
its guesses it lost every plan, never ran, and was never measured: the cold-start trap, #178's
ratchet at the scale of a whole split. Measured on the real link (Qwen2.5-14B Q4_K_M whole here AND
on an RTX 3060 in Australia, ~136 ms, the 0.5B drafter here, a fresh data dir per arm,
`real_link.sh`): with no prior (arms 1, 6) and with the drafter's prior (arms 2, 5) all twelve
requests went to a whole hand-off (15.6-20.1 tok/s), against a split measured at 34-37 on code the
same day. Two halves:
- **The prior** (`YieldPrior::Drafter`, chosen only by `pipeline::split_yield_prior` — a drafter may
  guess AND one is held): one 64-token pseudo-reply at Leviathan's tokens a round for the γ
  controller's opening figures (α 0.7, `GAMMA_STEP` 2: 2.19), in the same ratio of sums as the
  splits that ran, dropped at `BEFORE_TRUSTED`. The low end of what drafted splits measured here
  (1.64 on two processors, 2.2 on the 70B, 3.2-4.3 prose and 7.7-10.3 code where a tree flowed), so
  it lets a split run and never oversells one. It fired (`split_yield_from=Prior`) and the plan
  still went to the hand-off: priced honestly-low, a split that wins only at a flow's yield loses.
  **The file's own guess head counts as the drafter (2026-11-15)**: Qwen 3.5's families take no
  separate drafter (`speculation_can_roll_back` is false for their recurrent state), so their
  splits had no prior and were priced at a round a token. Where the head would guess —
  `pipeline::split_guess_head_here`: the file carries one in the shape the head runs
  (`block_draft::head_planned`), and this node holds the head's part AND layer 0's, since the head
  loads only beside a first segment from layer 0 here (`SplitBlockDrafter::for_plan`) — the split
  starts from the same prior. The head's measured yield sits in it: 2.2-2.6 tokens a round on
  Qwen3.6-35B-A3B (TH ↔ AU, `faster_than_local.md` § 14, where it took that split from 5.0-5.8 to
  11-15 tok/s on code) and 2.25-3.3 on Qwen3.8-27B (`TAG=c2h1115b`, 48-71 rounds a 160-token reply).
  Test `a_split_guessed_by_the_files_own_head_is_priced_from_the_drafters_prior` (red with the
  head dropped from the gate, and with layer 0's part not held).
- **Bounded exploration** (`SplitRounds::prior_for_request`, the one schedule, asked with the
  request id so a re-plan keeps its answer): the 3rd request is priced at the best its shape has
  measured (`YieldPrior::Explore`; one figure for all, 8 a round, until #702), then the 6th after
  it, the 12th, … at most every 64th; trusted, never. Every candidate, gate and the logged
  prediction read the one figure, so the plan is the one that would win were the split that good, and an exploration costs only where the split then
  wins — and a split that runs is measured, so the next price is its own. An explored request
  compares the routes as they run once LOADED (no cold load charged, `gather_candidates`): a load
  is paid once and a route's speed on every request after it, so the question an exploration asks
  is the steady state. In the `flowall` arms this node held no worker and had never timed a load,
  so its own whole run was priced 87-121 s for a 160-token reply at `UNMEASURED_LOAD_MS_PER_GIB`
  and 19-30 s on the explored requests (28.8 s against the hand-off's 26.5 s in one).
  ⚠ What the exploration could NOT do there: with `parallax_partial_ranges` off and not under
  "Start and finish on this computer", two computers that both hold the whole model offer only
  their whole ranges, so no split between them exists to explore — every explored request chose
  between this node's whole run and the hand-off (FUTURE_WORK #3 (j)).
  Prior art: UCB's optimism in the face of uncertainty (Auer et al. 2002 — an arm not yet pulled
  is priced at what it might be); forced exploration on a doubling schedule (ParetoBandit's new
  arm; this crate's `model_worker::Probing` and `SpecBackoff`); Envoy slow start and gRPC weighted
  round robin keep an unmeasured endpoint in rotation for the same reason; ski rental is the
  textbook answer for the load (rent until the rent paid equals the price), not built.
  A/B `SWARMLLM_SPLIT_EXPLORE=0`, `SWARMLLM_SPLIT_YIELD_PRIOR=none`; logged "priced OPTIMISTICALLY".
What a change must keep: an unmeasured split is never priced as if it had been tried and failed;
the exploration is bounded by a schedule that doubles and by the plan's own comparison; trusted
figures are measured only. Tests: `a_split_with_a_drafter_starts_from_the_prior_until_its_own_are_trusted`,
`an_untried_split_is_explored_on_a_doubling_schedule` (`split_rounds`), and the `Drafter` /
`Explore` arms of `a_split_whose_rounds_carry_three_tokens_is_priced_for_a_third_of_the_rounds`
(compute ÷ the prior; the explored plan at its shape's best with no load charged).

**Each tail of a split is its own arm** (2026-11-14, FUTURE_WORK #3 (j5)). Which computer runs a
split's LAST layers decides how its guesses travel: a tail on a card far away draws the flowing tree
there (`dsd_tree::FlowDraws::AtTheFarEnd`, the flow's 120 ms line, `stream_shape`'s `far_walks`), a
tail here keeps the stream (its own 420 ms line since 2026-12-19, under which the far link streams). Measured
on the real link (`real_link.sh` `TAG=j7`, 2026-11-13 17:29-17:41Z, Qwen2.5-14B Q4_K_M, this laptop's
3070 ↔ AU's 3060, 125-134 ms, 0.5B drafter on the card in every split), decode tok/s prose / code:

| arms | here-first (flow: here [0..24) + AU [24..48)) | peer-first (stream: AU [0..24) + here [24..48)) |
|---|---|---|
| 2 / 3 (adjacent) | 15.8 / 39.0 | 11.5 / 27.4 |
| 5 / 6 (AU's card slowed: checks 365-382 ms against 226-259) | 7.6 / 17.5 | 6.8 / 13.2 |

Here-first faster in 4 pairs of 4 (+37 / +42 %, +12 / +32 %); the flow proposed 1,900-4,200
guesses a reply at 0.6-1.0 ms each, the stream 216-279 at 3.0-4.8 ms. One figure per model priced
both alike, so the hop charges chose — and they lean to the tail here: the prompt pass's hidden
states are charged only where a PEER receives them (`vertex_cost`'s `transfer_ms`). The one split
the real link explored (`real_link_j1drafter`, 11-13 16:38Z) ran peer-first (`aa3d1e66:0-24`, then
this node `24-48`). Now: `SplitTail` keys the figures (`record` / `tokens_per_round` REQUIRE it;
`counted_as` 2 drops the pooled figures), `YieldPriors` carries one prior per tail (an exploration
aimed at ONE of them until #702, below), and `parallax::route_each_tail` searches once per tail
where the two figures differ: each pass holds a split's tail to its side and prices every vertex with that side's
figure (`priced_for_tail`; the head of a split does not know its tail, so no vertex can be priced for
it alone), whole-model vertices in both, the cheaper plan kept. `chain_cost_terms` and
`chain_tokens_per_round` price a plan by its own tail, so the logged prediction, the privacy price
and j4's runner-up read what the search read. Residual: the greedy fallback
(`parallax_routing = false`) builds layer by layer and reads the near figure.
Prior art: per-arm statistics — a bandit keeps one estimate per arm and pulls each untried arm
before trusting any (UCB, Auer et al. 2002), since an estimate pooled over two arms hides the better
one; PipeSpec (arXiv 2505.01572) and SpecPipe/PipeDec (2504.04104) arrange drafts across pipeline
stages but do not choose an orientation.
**An exploration prices every shape not yet trusted at its own best, for each kind of reply apart** (2026-12-23,
FUTURE_WORK #702, #696). One optimistic figure, 8 tokens a round, stood for every shape and kind, so the hop charges chose
among them and the exploration had to AIM: at the tail measured least, restarted only by a split of that tail (#3 (j9)),
passed to the other where nothing came of it (`Exploring::fruitless`, a tail no route here can form). Three things went
wrong with it on the real link (Thailand ↔ Australia, 2026-12-22): a turn went to three parts, here-there-here, the slowest
shape there is; the turn was spent on whichever kind of reply came third, and the other kind waited six more; and it
counted as one 64-token reply at 8 beside the other kind's splits, so after one 158-token prose reply the "optimistic"
figure for code was 2.8, where code yields 5, and lost again. Now `Shape::explored_tokens_a_round(kind)` is what each shape
has measured at its best, an exploration gives EVERY untrusted tail its own and the plan takes the one that then wins (UCB
pulls the arm of the highest index), so no aim, no restart and no memory of one that failed; each `ReplyKind` has its own
`Schedule`, counted by every request of the model, so prose and code asked in turn are both explored by their second
question; and an exploring request reads its own kind's splits beside the optimism, never another's.

The shapes measured on one build with the plan pinned (v0.3.358 on both ends, Qwen2.5-14B Q4_K_M, 131-142 ms, 160-token
replies, three prose and three code questions an arm, mirrored order, `~/swarmllm-gate/deep/fr/real_link_n1223shapes`,
2026-12-23), decode tok/s, median (all replies):

| Shape | Prose | Code |
|---|---|---|
| whole on Australia's 12 GB card, loaded | 36.7 (36.2-38.7) | 41.5 (39.0-42.4) |
| starts here, ends there (the tree flows) | 21.0 (19.6-23.0) | 37.4 (33.8-49.0) |
| starts there, ends here (a stream) | 14.8 (13.4-17.4) | 26.8 (23.9-30.6) |
| whole here (8 GB card) | 13.3 (13.0-15.9) | 16.4 (14.2-17.3) |
| three parts, here-there-here | 6.6 (5.8-7.3) | 10.7 (10.1-13.1) |

The three-part arm held 22 layers here, which left the drafter no room on the card: it guessed from the processor. Planned
freely, with the drafter's room kept, three parts made 23.6 on code (6 replies) and 11.4 on prose (4) in the sessions
before: better, and still behind the flow's 30.6 and 18.7 there. "Whole here" ran once a question, every other row twice. A
whole hand-off was priced right (4,070 ms against 4,359 real); where that copy is loaded and fits the far card, only the
flow comes near it: ahead on one code question of three (47.9 against 41.4), behind on the other two and on all prose.

With the planner free on the same link (`…n1223p1fix` prose first, `…n1223c1fix` code first, main `030190014`): one trial
split a session, on code, by its second question in either order; no three parts, no far start; every other reply the
whole hand-off, prose 36.2-38.7 and code 39.1-42.4. Not exercised there: a far computer that must still load the model when
code is asked (its first request loaded it). Known edge, not seen live: a model whose drafter is given up for the reply
records under the figure without the drafter, so the figure moved from the other kind is not replaced by it.
Prior art: UCB (Auer et al. 2002); one estimate and one bonus per arm AND context (LinUCB, Li et al. 2010).
What a change must keep: a split's yield is measured, trusted, explored and priced for its tail and its kind; the two
passes together offer every route one search would; a plan's price reads its own tail; a split of one tail or kind never
delays the other's exploration; a tail no route can form never takes a turn from one that can. Tests
`an_exploration_tries_every_shape_not_yet_trusted_at_its_own_best`, `each_kind_of_reply_is_explored_by_its_second_question`,
`an_explored_request_is_priced_at_its_shapes_best_whatever_other_kinds_made`.

**A split whose first segment's worker refused its guessers is priced at a token a round (2026-11-20, FUTURE_WORK
#481 (1)).** `pipeline::split_yield_prior` asked config, the header and the parts on disk — never what the first
segment's worker LOADED. On `~/swarmllm-gate/tier_1119r` (2026-11-19 21:12-21:21Z) Qwen3.6-35B-A3B's first segment
`[0,14)` loaded with no room for its block drafter (430 MB against 1,172) and without its guess head
(`loaded=false`); both refused on the first reply ("no block drafter or guess head beside this segment"), and
`block_draft::refused_lately` kept the next replies from asking. The plans after it still priced the split from the
drafter's prior (1.21 tokens a round, 8 when explored): it ran 159 rounds for 160 tokens, 4.2-4.5 tok/s, against
the 35 tok/s a hand-off to Australia delivers. **The fix**: `split_yield_prior` counts the file's guessers only
while **`block_draft::a_guesser_may_answer`** — the guess head, or the block drafter where its file is on disk, not
refused — the same refusals `SplitBlockDrafter::for_plan` reads, so a price and the reply it prices agree. A refusal
**stands only while the worker that gave it serves the model** (`block_draft::refusal_stands`: within
`REFUSAL_HOLDS` AND spawned no later than the refusal, `ModelProcessPool::live_worker_spawned_at`): a worker
attaches a block drafter and keeps a guess head only at load (`model_worker`'s load; in-place growth attaches
none), so one spawned since, or none at all, is asked again. Prior art: SmartSpec (Liu et al. 2024, arXiv
2406.14066) prices a step from the speculation RUNNING, and one with none as plain decode. No new worker message:
the coordinator already hears the refusal per reply. Tests `a_split_whose_worker_refused_its_guessers_is_priced_at_a_round_a_token`
(red with `a_guesser_may_answer` dropped from the gate), `a_refusal_stands_only_while_the_worker_that_gave_it_lives`
(red with the spawn condition dropped).
Tests: `a_split_is_planned_and_priced_for_the_tail_it_ends_on` (parallax — red with one search
for both), `each_tail_of_a_split_is_measured_apart` (`split_rounds`),
`a_finished_split_is_recorded_at_its_tokens_a_round_only_where_it_is_priced_so` (pipeline).

**Moved from `arch-scheduling.md` § "A split is priced for the rounds it takes (#3 (d))" (rules-file trim):** **Before four splits of a model have run, one a drafter would guess for starts from a PRIOR** (#3 (j), 2026-11-13): `split_rounds::YieldPrior::Drafter` — one 64-token pseudo-reply at Leviathan's 2.19 a round (`AcceptanceEstimate::new`'s α, `GAMMA_STEP`), in the same ratio of sums as the splits that have run, dropped at `BEFORE_TRUSTED` (the trusted figure stays measured only); chosen ONLY by **`pipeline::split_yield_prior`** (a drafter may guess — the predicate `request_may_guess_ahead` shares — AND `drafter_to_leave_room_for` names one held; or the file's own guess head would, beside a first segment from layer 0 here — **`pipeline::split_guess_head_here`**, 2026-11-15: Qwen 3.5's families take no separate drafter, and their splits were priced at a round a token), carried by `PromptPlan::with_guessing_ahead(may, prior)`, the two always set together; a REQUIRED argument of `SplitRounds::tokens_per_round`. Priced as one, the 14B's real link planned peer-first, which ran 0.7-0.9x here-first.

**Each kind of reply is priced by its own splits (2026-11-17, FUTURE_WORK #469).** A guess-check split's yield is its
drafter's agreement, which differs by kind far more than a whole run's speed: Qwen2.5-14B, this laptop ↔ a US RTX 3080
Ti at a 308 ms least round trip, the flow (2026-11-16) — code 26.9-27.2 tok/s split against 16.0-17.2 here alone,
prose 11.7-11.8 against 13.5-13.6. One figure across kinds priced a prose reply near code's yield after code-heavy use.
**`pipeline::reply_kind` is the one scoring** (Structured / Code / Prose / Unsure, from the request alone), asked by
the router (`PromptPlan::with_guessing_ahead`'s REQUIRED `kind`) and by `note_split_rounds` — so a kind's figure
describes the requests it prices, and a misjudged request is learned under the kind it was PREDICTED as. Every split
is recorded under its tail's every-kind key (what Unsure reads, unchanged in meaning, so a record
from before restores) AND `<tail key>\u{1f}<kind>`; `SplitRounds::tokens_per_round`'s `kind` is REQUIRED; a kind's own
splits are trusted at `BEFORE_TRUSTED`, and before then stand beside one reply (`PRIOR_REPLY_TOKENS`, 64 tokens) at what
the kind is believed to yield (`believed_of`: the drafter's prior and the OTHER kinds' splits, its own left out). Until #702
the belief counted for 16 tokens and held the kind's own splits as well, so ONE reply priced the next: the 14B's first prose
reply starting far away made 2.74 and 3.29 tokens a round in two sessions, the next was planned onto the same split at that
figure and made 2.08 and 2.25, slower than the whole hand-off (2026-12-22). Replayed over 96 live splits of 21 sessions (`~/swarmllm-gate/n1223day/replay702.py`, each
split priced from those before it): the typical miss on a kind with no split of its own goes from x2.09 to x1.35 on code
(x1.37 either way on prose), and on a kind with one to three from x1.27 to x1.20 on prose (x1.37 either way on code).
`recent_by_model::MAX_MODELS` rose 256 → 1,024 keys (eight a model). Prior art: SmartSpec/TurboSpec (arXiv 2406.14066)
steer by ONE global acceptance average — the weakness this fixes; BanditSpec (2505.15141) keeps means per request;
acceptance differs by task type (2604.14682). No published system plans per request from a predicted kind.
**A kind is priced from the other's splits at their measured ratio** (`split_rounds::CODE_OVER_PROSE`, 1.8, the
smaller of two models': 27B 1.8, 14B 2.4; 2026-12-22, FUTURE_WORK #696), only where this node's drafter guesses
(`Shape::told_by`: a chain led elsewhere, or a split without the drafter, may have nothing guessing and is a token a round
for both), only between code and prose, and until the kind's own splits are trusted. The drafter's prior is prose's too: a
code reply opens at 3.94, not 2.19. Taken as it was, one prose
reply priced the code questions after it at 2.08 tokens a round where code yields ~5: 13.7 s against 12.3 for the whole
hand-off, so none was split and none was measured (`~/swarmllm-gate/deep/fr/real_link_n1223z1fix`). With it, the next two
sessions split the first code question after a prose reply, at 47.6 and 50.1 tok/s (`…n1223q1fix`, `…n1223q2fix`).
A/B `SWARMLLM_OTHER_KINDS_YIELD=shared`. Prior art: partial pooling with a known group effect
(Gelman & Hill 2007, ch. 12). Tests `a_kind_is_priced_from_the_others_splits_at_their_ratio`,
`a_split_with_no_drafter_of_ours_is_priced_at_no_ratio`, `a_first_reply_that_went_well_does_not_price_the_next_alone`,
`each_kind_of_reply_is_priced_by_its_own_splits`, `one_split_of_a_kind_outweighs_the_blend_it_starts_beside`,
`a_requests_kind_of_reply_is_read_from_what_it_asks`, the scheduler's
`a_split_whose_rounds_carry_three_tokens_is_priced_for_a_third_of_the_rounds` (each red with the kind read off).

From the rules file (moved 2026-11-29):

- Rounds are counted where each LEAVES (`RequestTrace::note_decode_round`), recorded ONLY by `PipelineExecutor::execute`; a path whose forwards OVERLAP counts the round trips it WAITED (**`split_rounds::round_trips_waited`**).
- **A peer's `latency_ms` is a ROUND trip** (`PeerInfo::round_trip_ms`), charged ONCE per pass (#3 (h)) → `docs/invariants/scheduling.md` § "An unmeasured peer is charged one round trip a pass".
- **Every figure is kept per TAIL** (#3 (j5)): `split_rounds::SplitTail` REQUIRED in `record` and `tokens_per_round`; an exploration prices every untrusted tail at its shape's best (#702).
- **`parallax::route_each_tail`** searches once per tail where `split_tokens_per_round` and `split_tokens_per_round_far_tail` differ (**`parallax::priced_for_tail`** is the one reader of the far figure), keeping the cheaper — `route_shortest_path`, its held-range fallback and `cheapest_split` all through it; `chain_cost_terms` / `chain_tokens_per_round` price a plan by its own tail; greedy reads the near figure.
- **And per KIND of reply** (#469): **`pipeline::reply_kind`** is the one scoring, asked at plan time (`with_guessing_ahead`'s REQUIRED `kind`) and at record time; `ReplyKind` REQUIRED in `record`, `tokens_per_round` and `prior_for_request`.
- **And per HEAD** (FUTURE_WORK #573, 2026-12-10): a split driven from here whose FIRST layers run on another computer (`split_rounds::SplitHead::Far`) is recorded apart, per tail (`SplitRounds::record_far_head`, decided in `PipelineExecutor::note_split_rounds`), and priced from its own figure (`far_head_tokens_per_round` → `NodeCandidate::split_tokens_per_round_far_head{,_far_tail}`), whose prior is `YieldPriors::far_head`: the drafter's only where an ENGINE drafter guesses (its stream needs no layer here), `None` where only the file's guess head would (it sits beside a first segment from layer 0 HERE, `split_guess_head_here`); never explored. **`parallax::route_each_tail`** adds a pass per head where the figures differ (`cheaper_head`; `SplitEnds { head, tail }` is the restriction `route_over` takes), **`parallax::priced_for_head`** is the one reader of the far-head figures, and a plan is priced and reported at its own head and tail (`priced_for_split`, read by `chain_cost_terms` and `chain_tokens_per_round`). **Why**: Qwen3.8-27B, 160-token replies, this laptop's card on layers 0-21 against Australia's 3060 on 0-63 (2026-12-10, `~/swarmllm-gate/ab27_1210`): the split starting here took 57-63 decode rounds (2.5-2.8 tokens a round, the block drafter guessing beside layer 0), the one starting in Australia 159 (one a pass — no guesser here reaches it, and the n-gram loop's payoff gate held it plain); recorded together, both were priced at 1.34-1.45. Prior art: pipeline-parallel speculation fixes where its drafter sits (PPSD and SPD on the first stage, arXiv 2605.30852; SpecPipe on a card of its own, arXiv 2504.04104; PipeDec inside the pipeline), so its reported yield belongs to one configuration — none plans across shapes with and without a guesser; a shape is a bandit arm priced by what it paid (UCB). A/B `SWARMLLM_YIELD_BY_HEAD=0` (`SplitHead::kept_apart`, read by BOTH the planner and `SplitRounds::record_finished`: off, every head is pooled into its tail's figure as before #573 — the first build kept records apart with the switch off, so its control arm priced from a pooled figure no far-head split entered; found by the .339 pre-release review, test `switched_off_a_split_starting_elsewhere_is_pooled_as_before`). `ROUNDS_COUNTED_AS` 3, so a mixed figure of 2 is never priced. Tests: `a_split_is_priced_by_the_guessers_its_first_layers_reach` (red with the switch off), `a_split_starting_elsewhere_is_counted_apart_per_tail`, `a_finished_split_is_recorded_at_its_tokens_a_round_only_where_it_is_priced_so`.
  **Live, 2026-12-10 17:47-17:54Z** (`~/swarmllm-gate/ab573_1210/`, `c76ead8ce` CUDA, arms on/off/on
  by restart, each shaping AU `[0..63)` + here `[63..64)`, then here `[0..21)` → AU `[21..63)` → here,
  then 3 natural asks): the candidate lines carry the new figures — here-head 4.11 tokens a round
  (measured), far-head `None` (the 27B takes no engine drafter, so a split AU starts is priced at a
  round a token). **All 9 natural asks handed the model to AU whole, 7.40-9.04 tok/s**, in both arms
  of the cut — AU had loaded its whole copy by then, which the cut never enters; the forced all-card
  shape ran 6.96, 4.02, 3.98. So the cut changed no choice in that state, and the hand-off it kept is
  the fastest route measured. At 16:40Z, on `cca827dd3` (before #573), the natural plan in the same
  state was the split AU starts, at 2.80. **Not #573's pricing**: `~/swarmllm-gate/ab573y_1210/`
  (17:54-18:08Z, arms by restart with a wait for AU's parts list, `SWARMLLM_YIELD_BY_HEAD` on / off)
  handed the model to AU in BOTH arms (on 7.83-8.82, off 8.08-8.85 tok/s, 12 asks) — what moved the
  plan is AU's loaded copy, `[0..63)` at 16:40Z and the whole model since the first hand-off, which
  the hand-off serves with nothing to load. The per-head pricing has not yet met a state where it
  decides. Two arms' first ask failed "no reachable node holds layers 21-62" 1 s after a restart
  (before AU's parts list arrived): the rig's window, not the build (`diagnosis.md` § 3). **Field
  check 2026-12-17** (`~/swarmllm-gate/n1217/swap1322/D1`): the 27B's far-head figure read
  `Some(1.1444921)` beside the here-tail's 3.09 — measured (its prior is `None`); #573 closed.
- **And the split that guesses must be a ROUTE** (#573 (2), 2026-12-10): with partial ranges off, a peer's range short of the whole model is entered where one of THIS node's held ranges ends, on every pass (`parallax::route_over`, `held_here_ends`) — the remainder `(end, hi)` only, never a prefix (Petals' `sequence_manager.py` enters a span part-way and runs it to its end: "we force to go to the end of it before switching to a new one"). Without it the 27B's split starting on this laptop's card (5.2 tok/s) was no route beside Australia's [0..63) (2.8). Never a WHOLE model's range: #3 (j15) measured a slice of a peer's whole copy against the hand-off (2.5-3.1 vs 5.2-5.7 tok/s; 4.26 vs 4.39 on the 27B with Australia holding all 64) — that stays #180's A/B. A/B `SWARMLLM_CUT_AT_HELD_HERE=0`; test `a_peers_range_is_entered_where_a_range_this_node_holds_ends` (red with the switch off). **A range held on DISK cuts too** (#617 (a), 2026-12-17): the cut read only LOADED ranges, so four minutes after a restart (nothing loaded anywhere) this node's [0,21) of the 27B offered none, every chain starting on its card was no route, and the search took the one complete chain left — a processor in Switzerland leading [0,30), all 30 layers to load first, priced 330,928 ms — and no token came in 15 minutes. Now `held_here_ends` adds this node's `available_ranges` ends; what it must load is charged by `cold_load_ms` like anyone's, so the price decides (the test's third case: a load dearer than the split saves puts the peer first). On the 12-16 candidates (`a_27b_is_not_handed_to_a_processor_that_must_load_30_layers_for_want_of_a_route`, its fixture each DIAG line's whole-model price to 0.5%, the old choice 324,762 ms against the log's 330,928) the search now takes here [0,21) → CH [21,30) → AU [30,64) at 131,995 ms. A/B `SWARMLLM_CUT_AT_HELD_HERE=resident` (the loaded-only rule; both tests red under it).
- **And this node's range is entered where a PEER's range stops** (#641, 2026-12-20): the mirror at a split's far end (`parallax::enter_here_where_a_peer_stops`, `held_there_ends`, the remainder `(end, hi)` of THIS node's range only). With partial ranges off this node's ranges were offered whole and met a peer only at a shared boundary. The Australian card's loaded 27B range grew from [21,62) to [21,63), this node's [62,64) then met nobody, and the last layer went to a far processor — the kind of machine cut anywhere, because its whole copy is over its room (`over_capacity` → every sub-range) — so every round crossed three long links. One CUDA binary, ABBA on the live node (`~/swarmllm-gate/n1220/tail/ab1`, a 2,061-token prompt, two turns): the arm where the cut fired planned TH → AU → TH and wrote the second turn's 39 tokens in 7.1 s (5.5 tok/s, first word 2.13 s); the two control arms ran TH → AU → IT and TH → AU → a far processor at 17.3 and 17.7 s (2.2-2.3 tok/s, 3.36-4.03 s); the replies were identical. The other cut-on arm went far too: Australia had let its worker go (`held_ranges=[]`), and the cut read only LOADED ranges — gotcha #1319's trap, the same as #617 (a)'s for the head cut — so a peer's `available_ranges` ends cut as well. Only this node's ranges are cut: a peer's worker may key its range exactly (`serves_slices` false) and would load a slice again. A/B `SWARMLLM_ENTER_HERE_AT_PEER_END=0`; test `a_range_this_node_holds_is_entered_where_a_peers_range_stops` (red with the switch off, its disk case red under the loaded-only cut).


### The end of a split is priced at what a round took there, not by its layers (2026-12-26, FUTURE_WORK #777)

**Seen.** Gemma 4 12B from the live node on v0.3.361, a new question every ask (`~/swarmllm-gate/n1226day/home12/`): a home server without a card ran `[0,9)`, this laptop `[9,44)`, and the last four layers were
held by the home server and by a card in Australia. Ended abroad a round took 299-310 ms (13.1 tok/s on code, 7.6 on prose); over the two home computers alone 385-459 (9.0-10.0, 6.3-7.0). The planner took the home by itself in the last three
asks of the run: four layers at 8.6 ms are 34 ms, and it took 296 (235 at 2 rows, 377 at 10). Its first nine layers took 84, priced 78.

**What is dear there does not grow with the layers**: the output head (262,144 words, the weight of ~5 layers) and the next guesses where a small model draws them at the model's end (Gemma's helper, #745: ~170 ms a round on that processor, 15 on a card).
Both routes were credited the same tokens a round, so the fault was in the cost, not the credit.

**What it does now.** `forward_verify_through_segments` gives the time of every check answered by a split's last segment to `SharedState::note_split_tail_round`, whatever its rows; the priced round trip is taken out there. `ModelSpeed::tail_round` is the median of the
last 8 at one width, after 3. `parallax::tail_beyond_its_layers_ms` charges a range that ENDS the model in a chain this node drives the round and the trip to it, less what the vertex is charged already (its visit, and the timed layers at its own figure):
the timed width costs what it took, a wider one adds its layers, and a figure or a fitted cost a visit that already holds some of it is not charged twice (review, 2026-12-26: a real 135 ms round beside a fitted 100 ms visit was priced 234). Untimed: the output head as its weight in average layers, unless the figure was timed on decode steps, which may hold it.

**What a change must keep.**
- Our clock less our round trip, never `served_us`: another computer's number is logged, never priced.
- The timed round holds ONE visit, and the way to it is charged once: a fitted visit is charged in place of the trip only for the
  computer's own run further on (`entered` with nothing timed for the visit itself), and a second visit that ends the model on a
  timed figure adds nothing (`second_visit_ms`). Before the pre-release review (2026-12-26) the same end cut in two adjacent runs
  cost 128 ms less than whole, and a computer entered twice 128 ms more. Test `a_timed_end_pays_the_way_there_once_a_visit`.
- A chained run is not timed (its time is several computers'), nor a flow's (a queue is in it). A chain its head leads is not charged: its yield was timed against `led_pass_ms` as it is priced.
- An answer, never a refusal: the time is kept only past the error check.
- A full window of 8 rounds stands an hour, as `WHOLE_PROMPT_FLOOR_FOR` and for its reason: it steers requests AWAY, so nothing times that end again while it holds. Fewer (one busy moment, a load) stand ten minutes.
- A fresh slice (`fresh_arm`) drops it on purpose, as it drops every figure: it would run on the card, not where the timed run did.
- No prior for the guesses: an end never timed reads cheaper than it may be, is taken once and is then known. The other way round it would never be timed (Autodidactic Neurosurgeon, 2102.02638, has to force such samples).
- Placement does not read it (`near_chain::plan_chain` prices layers): which parts a home computer FETCHES is still judged by layers.

Prior art: Parallax adds the `lm_head` once beside `layers x decoder` (`scheduling/node.py`); prima.cpp charges the output layer to the head device alone (2504.08791, Eq. 12); drafting is charged a round in Leviathan (2211.17192, § 3.8) and Sequoia (2402.12374, `t(n) + d x c`). None
spreads either over the layers. A/B `SWARMLLM_TAIL_PRICE=0`. Tests `a_split_ends_where_the_end_of_the_model_is_really_cheap`, `the_end_of_a_model_is_priced_at_the_round_it_was_timed_at`,
`a_timed_end_is_charged_once_beside_every_kind_of_figure`, `a_check_of_several_rows_times_the_peer_that_ends_the_model`, `a_last_segments_round_is_the_median_of_its_own_width_and_lasts_an_hour`.

## An unmeasured peer is charged one round trip a pass (2026-10-29, #3 (h))

`parallax::vertex_cost_as` prices a peer with no measured figure from priors:
compute from the device-class prior, network from `NodeCandidate::latency_ms` —
which `get_peer_metrics` fills from **`PeerInfo::round_trip_ms`**, "what one
exchange with this peer costs" (the forward's acknowledgement time, else the idle
ping; one exchange under V1Lazy, gotcha #742). A pass driven from here crosses it
ONCE: the forward out, the peer's compute, the result back. The prior charged
`2 * latency_ms`, written as though the figure were one way, and the comments
around it ("`2 * latency_ms` already carries the round trip") said so.

- **Measured**: Llama-3.3-70B, [0,16) here + [16,80) on a 3060 in Australia
  (request 729234a2, 2026-10-29 10:4xZ, v0.3.261): 44 rounds in 49.5 s, 1,125 ms
  a round; the least answer to a check 1,145 ms with the coordinates' least
  round trip 400 ms inside it once. Priced 800 ms of network a pass
  (`predicted_terms=net:51200` over 64 passes, `latency_ms` 400) beside
  1,145 ms of compute.
- **Every other branch already spoke one round trip**: a measured peer's visit
  (`observed_fixed_ms_per_visit`, which carries our round trip once — the
  led-peer test's "500 ms, 400 of it our round trip"), a led chain's hops (half
  the coordinates' round trip a hop, closing hop included), and Petals'
  `_rtt_to_delay` (`rtt / 2` an edge, client → server → client = one RTT,
  `client/routing/sequence_manager.py`). Only the prior was in another unit, so
  a peer's network term HALVED the moment it was first measured. The same prior
  priced a whole-model hand-off's one trip and a led chain's head (once a
  request): one round trip now, where it was two.
- **Why it mattered more than it looked**: a model that runs only with guesses —
  the 70B streams every reply — never earns a measured figure for its peers
  (`forward_verify_through_segments` records a sample only for a ONE-token check;
  K rows over the same layers would read K times slow), so its price is the
  prior for good.
- **Left (#3 (h))**: the compute prior (1,145 ms a pass against ~745 measured
  less the link) is pessimistic BY DESIGN — "an unmeasured node does not outrank
  a measured good one"; and a speculating model's peers are never measured at
  all. Test `an_unmeasured_peer_driven_from_here_is_charged_one_round_trip_a_pass`
  (also: the prior and a measured visit of exactly the round trip charge the same
  network).

## A chain its head will lead is priced as its head leading it

**Rule (2026-10-18, FUTURE_WORK #3 (a)).** `parallax::chain_is_led_by_its_head`
is the single answer to "is this chain priced as led by its head". It is
`remote_generate::delegation_eligible`'s shape — two or more segments, none of
them this node's, the head holding layer 0 and advertising `DELEGATED_SPLIT` —
for a request the hand-off takes (`remote_generate::request_may_be_led_by_its_head`,
the request half of `delegation_eligible`, which the router asks once into
`PromptPlan::with_head_leading`), plus two conditions of the cost model's own:
every peer forwards to the next (`PIPELINE_CHAIN`) and has a usable network
coordinate (`NodeCandidate::ring`). Such a chain costs:

- the head: handed the request ONCE, as a whole-model hand-off is
  (`ChainRole::LeadsTheChain` — its network once, the delegated figure for its
  compute);
- each later peer: its compute, plus its own per-visit work where measured (the
  fixed term less OUR round trip to it), entered from the peer before it
  (`ChainRole::InLedChain`);
- every hop, the tail's back to the head included: `parallax::led_hop_ms`, half
  the round trip the two coordinates predict, once per pass.

The search runs one led pass per head that may lead (`route_over`'s `run_pass(..,
Some(h))`: seeded from that head, through peers only, closed by the hop back),
beside the driven pass, and keeps the cheapest; `chain_cost_terms` prices a
chain the same way, so the gates and the logged `predicted_terms` read the price
the chain was chosen at.

**What it replaced.** Every peer segment priced as a round trip from HERE per
pass (`2 × latency_ms` unmeasured). The delegated split (#143) had moved the
loop to the head on 2026-10-02 and nothing told the cost model: a chain of
three peers 20-300 ms apart, 220-420 ms from here, was priced at the
requester's distance three times over.

**Research.** Petals prices the same graph the same way: an edge between two
servers is `rtt / 2` from the pings each server publishes to its next servers
(`next_pings`), plus a closing edge back to the client
(`client/routing/sequence_manager.py`, `_build_inference_graph` /
`_rtt_to_delay`, read 2026-10-18). Here the "client" of a led chain is its head.

**Measured** (live node, 2026-10-18; the working-tree build run AS the local
node for five requests, `~/swarmllm-3a/check.sh`; Qwen3-30B-A3B held only by
peers, so every plan was handed to the Italian head):

- The hop price, against the morning's warm three-peer chain IT → BE → AU (64
  tokens, 25,907 ms, ~400 ms a token): one-way hops plus compute ~357 ms a
  token; a round trip per hop would be ~670.
- The network term, same peers and passes: 57,856 ms (IT, BE, 64 passes) in
  the morning, 3,620 with this; IT, BE, AU read 114,304 at 64 passes then and
  6,506 at 16 now (driven, 16 passes would be ~28,600). The coordinates against measured round trips here, the same day:
  224 → 253, 274 → 282, 417 → 454, 557 → 453 ms; a 1 ms LAN peer reads 60.
- Totals, NOT yet right, for two other reasons this check exposed (FUTURE_WORK
  #3 (e), (f)): the first, cold request priced 89,807 ms and took 99,854
  (0.90); the warm repeats priced 84,863 / 90,273 and took 19,437 / 29,448,
  because each still carried 78-83 s of loading that never happened — this
  node's plan cut the model at layer 19, the head re-planned onto the ranges its
  peers' workers hold ([0,18) and [18,48)), and a peer's worker keys ranges
  exactly. Without that term the same two read 2,261 and 12,071: the compute
  of a led chain's peers is a stated-speed prior that is never corrected, since
  a delegated reply records no speed sample.

**What a change must keep.**

- **One predicate for the price.** A chain priced led by the search and driven
  by `chain_cost_terms` (or the reverse) is chosen at one price and gated at
  another — the gates (`RoutePrices`, the hand-off comparison) compare
  `chain_cost_ms` figures.
- **The request half is the hand-off's own.** `delegation_eligible` calls
  `request_may_be_led_by_its_head`; a condition added to the hand-off goes
  THERE, or a chain the hand-off refuses is priced as handed over.
- **The driven pass still starts from a head that may lead.** A chain through a
  peer the led pass cannot price (no coordinate, no chaining) must still be a
  route; excluding such heads left it none
  (`a_chain_the_led_pass_cannot_price_is_still_routed_driven_from_here`). A chain
  the led pass can price is never cheaper driven: by the triangle inequality on
  the coordinates, one-way legs round a ring cost no more than a round trip
  from here to each machine, so the cheaper price kept is the led one.
- **Unknown prices as before**: no coordinate, no feature, a request the
  hand-off would not take — the chain is priced driven from here, exactly as it
  was.
- ⚠ **Coordinates predict a near pair poorly** (the 60 ms LAN peer above): a led
  chain between close machines is priced high, never low. Do not ORDER near
  candidates by `led_hop_ms`; it prices, it does not rank the near half.

Tests: `a_chain_its_head_leads_is_priced_by_the_hops_between_its_peers` (and
every condition that prices it driven), `a_far_requester_takes_the_chain_its_peers_lead_over_a_slower_whole_copy`
(red with led pricing off), `a_led_peer_is_charged_its_own_visit_not_our_round_trip_to_it`
(red with the fixed term kept whole), `a_chain_the_led_pass_cannot_price_is_still_routed_driven_from_here`
(red with leading heads excluded from the driven pass).

From the rules file (moved 2026-11-29):

- **`parallax::chain_is_led_by_its_head` is the single answer to "is this chain priced as led by its head"**: `delegation_eligible`'s shape, for a request the hand-off takes (`PromptPlan::with_head_leading` ← `request_may_be_led_by_its_head`, set once in `distributed_exec`), every peer forwarding (`PIPELINE_CHAIN`) with a usable coordinate (`NodeCandidate::ring`).

### A led chain is credited only the yield such chains were timed at (2026-11-29, FUTURE_WORK #492)

**Rule.** A chain its head leads is charged `NodeCandidate::led_passes` passes —
`forward_passes` over the tokens a pass such chains of the model were MEASURED
at here (`split_tokens_per_round_led` ← `SplitRounds::led_tokens_per_round`,
kept under `"{model}\u{1f}led"` and its kind, apart from both tails of a split
driven from here), at least one — for its compute (`vertex_cost_as`'s led
roles) and its hops (`led_hop_ms`). Unmeasured: one pass a token, as before. For
any request a head may lead (`PromptPlan::head_may_lead`), not only one this
node could guess for: an asker holding nothing of the model has no drafter of
its own.

**How it is measured.** At a delegated split's intact completion
(`remote_generate::note_a_led_split`) the asker takes its decode after the first
token on ITS OWN clock — what the reader waited; a peer's timing is a floor,
never a discount — over the price of one pass the plan was chosen at
(`parallax::led_pass_ms`: the chain's price at two passes less at one, so the
hand-off and the prompt cancel; kept on the request's trace beside every
prediction, `RequestTrace::note_led_pass_price`), plus the prompt pass:
`led_rounds`. A head that guesses nothing at the priced pace reads one pass a
token; the figure is never below one (`at_least_one`), so a chain slower than
priced is not penalised beyond the old price. It folds the price's own error in
with the head's guessing, which is the calibration wanted: it is applied to the
same price it was measured against.

**Why measured only, no prior.** The asker cannot know whether a head will guess:
`engine_drafter::chosen` reads only the asker's own models, where a head's drafter
lands (`DrafterPlace`) depends on card room no gossiped field carries, and a led
tree flows only if every ring member runs on a card with the farthest hop ≥ 110 ms.
A wrong credit loses: the 7B rig with its head's drafter on the processor ran led
9.4-10.2 tok/s against driven 13.1-20.4. Where the head's tree flowed (the 3B over
150 ms, `split_rig.sh remote`) led ran 17.96 tok/s against driven 7.75, and the
uncredited price could not see it.

**Not explored apart (residual, #492).** Every asker holding none of a model
delegates every eligible plan whatever its price, so the arm is pulled there and
the figure persists for when it later holds parts; an asker that has always held
part of the model never measures it.

**Measured (rig, 2026-11-29)**: `~/swarmllm-gate/deep/fr/led_price_1129.sh` (`split_rig.sh remote`,
REMOTE_NODES=2, netns 150 ms, Qwen2.5-3B + the 0.5B on B, REPEAT=14 REPEAT_GAP=40). Asks 1-6 were priced as
driven from A: B's and C's coordinates were not yet usable (`is_usable`, error < 0.5), so the chain was not
led-priced — a rig must give coordinates minutes to settle. Asks 7-10 were priced led and unmeasured, 20.1 s
predicted against 5.8-8.6 s taken, and timed at a 165.8 ms pass (the 150 ms of hops plus 36 layers of
compute) at 2.5-3.9 tokens a pass. Asks 11-14 were priced at the measured 3.24-3.33, 6.1-6.3 s predicted against
5.9-7.8 s taken.

Tests: `a_led_chain_is_credited_only_the_yield_such_chains_were_measured_at` and
`a_led_chain_wins_over_a_whole_copy_only_once_its_yield_was_measured` (both red
with `led_passes` ignoring the yield), `a_led_splits_yield_is_kept_apart_and_priced_only_once_measured`,
`a_led_splits_passes_are_its_decode_over_the_price_of_one`.

**Prior art.** vLLM reports speculation as a measured "mean acceptance length" and
SmartSpec steers by it; Petals rates a server by its measured throughput. An arm
is priced as it paid once pulled (UCB, Auer et al. 2002); an unpulled arm keeps
the old price rather than an optimistic one, because the asker cannot bound it.

## A reply whose machine failed mid-stream is continued

(2026-10-08, FUTURE_WORK #236; design `docs/plans/mid_reply_continuation.md`.) Once a
streamed reply has started, `should_retry_after` refuses a re-plan — a retry from the
prompt would show the reader the answer beginning again — so a peer that refused,
restarted or went silent mid-reply ended the reply with an error after part of it was
shown (report #005: 71 s in). Petals does not end it: `InferenceSession` replays a
failed server's input history to its replacement; vLLM recomputes a preempted sequence
from its tokens. Both resume from what was generated.

So the router resumes from what the READER RECEIVED, the one record that is exact:
`StreamingTokenTx` — the sender every emit site already goes through for TTFT —
appends each event's text to the trace once its send SUCCEEDED (a token that never
reached the reader is never resumed past; `try_send` on a full channel is the case),
kept out of every snapshot and dropped when the request finishes. `continuation_after`
decides: the re-plan's failure classes, plus a reply that lost tokens in transit, not a
peer's context limit (the continuation is longer), never once the caller left, the
budget is spent or `MAX_CONTINUATIONS` (2) is reached. The continued request carries the
text as `InferenceRequest::continuation` (`#[serde(skip)]`, local) and `max_tokens` less
what was sent; `PipelineExecutor::build_prompt_with_header` — every path's prompt —
appends it inside the opened assistant turn. A delegated split (the delegate renders
`messages`) and the in-process executor stand aside. The reply reported at the end is
everything the reader received, finalised once.

**This is not the takeover below.** That one moves a segment's KV state to a stand-in
mid-pipeline and refuses a partial replay; a continuation re-reads the whole
conversation from text on a fresh route, so it needs no retained state at all.

Rig `split_rig.sh continue` (TinyLlama, A holds the header, B and C hold the model, all
on the processor; the serving peer's worker is killed mid-reply): v0.3.230 — 32 chunks,
then an error, no continuation; main — killed after 27 chunks, continued on the other
peer 25 ms later, 300 chunks in all (`finish=length`: the budget held across both parts),
no error, the opening once, joined as "…evaporator to cool" + " a space. The compressor
is responsible". Tests: `a_reply_under_way_is_continued_only_when_another_route_could_answer`,
`the_token_channel_records_only_what_reached_the_reader`,
`a_continuation_follows_the_rendered_prompt_and_nothing_else_renders_it`, the delegated
split's case in `a_split_none_of_which_is_ours_is_led_by_its_head_and_only_that` (each
red with its half off). Not covered: the batched dispatch path, which has no re-plan of
any kind.

From the rules file (moved 2026-11-29):

- **`router::continuation_after` is the single answer** to "may a reply that already reached its reader go on after a failure": the re-plan's failure classes plus `ReplyTruncated`, at most `MAX_CONTINUATIONS`, from `RequestTrace::streamed_so_far` — text recorded by `StreamingTokenTx` only after a send SUCCEEDED.
- The continued request carries `InferenceRequest::continuation`, honoured ONLY in `PipelineExecutor::build_prompt_with_header` (every path's prompt); a path rendering elsewhere stands aside (`delegation_eligible`, `local_executor_serves`).

## A reply under way is never moved to a machine that cannot continue it

`distributed::failover_can_restore_state(sequence_num)` — true only on the
PROMPT PASS — is asked by `failover_segment` BEFORE it looks for a stand-in. A
reply already under way ends with `SegmentFailoverExhausted` carrying
`cannot_resume_message`, and the machines that just failed are barred for that
request id.

**Why.** `failover_segment` re-sends the current step and nothing else, and the
KV cache is keyed by `(layer range, request id)` — so a machine that has not
served this segment for this request holds nothing, and no path rebuilds it.
`split::executor` then derives `kv_offset` from the CACHE rather than from
`index_pos`, and the worker's decode arm has no check that the two agree. The
replacement therefore answers from the current token alone while the reply
carries on looking normal.

**Measured, so do not re-derive it** (`examples/failover_kv_probe.rs`,
llama-3.2-3b, P = probability of the token the healthy machine would have
chosen; every run carries a control holding the history, which reproduced the
healthy machine EXACTLY at cosine 1.000000):

| segment replaced | decode steps first | control | stand-in |
|---|---|---|---|
| 14 of 28 layers | 24 | 0.9966 | **0.0054** |
| 4 of 28 layers | 24 | 0.9966 | **0.1186** |
| 4 of 28 | 1 | 0.0522 | **0.0000** |

**The second half: giving the stand-in the state** (2026-09-09). The
coordinator drives every hop, so it already SEES each segment's input. Keeping
those inputs lets a replacement be replayed them; `state.retained_activations`
is where they are kept and `assemble_replay` builds the forward.

Measured with the same probe, extended with a replayed arm — the retained
inputs concatenated with the takeover step, sent as ONE forward at position 0,
which is what a fresh cache makes it:

| segment replaced | stand-in today | replayed | intact |
|---|---|---|---|
| 5 of 28 layers | 0.1186 | **0.9965** | 0.9966 |
| 14 of 28 | 0.0054 | **0.9963** | 0.9966 |
| 21 of 28 | 0.0163 | **0.9968** | 0.9966 |

The replayed cosine is 0.9997-0.9999 rather than the control's exact 1.000000.
That is accumulation ORDER — one wide prefill sums differently from a run of
single-position decodes — not the missing cache, which shows as cosine -0.08 to
0.61 in the arm beside it.

**Prior art, and it is the same design.** Petals handles the identical failure
identically: servers keep past K/V for their layers, the client keeps "past
inputs sent to a given pipeline stage", and on a disconnect it "can find another
server with that pipeline stage and use client-side cache to restore the server
state" — O(t) bytes in one round, recomputing only the failed stages rather than
re-running the pipeline (arXiv 2312.08361, Algorithm 3). Retaining the boundary
input is also the cheaper of the two things one could keep: ONE hidden vector
per position against the segment's `2 x layers x kv_dim` of KV — 12 KB vs 32 KB
per position for a 4-layer segment of llama-3.2-3b, widening linearly with
segment size, and costing no traffic until something actually fails.

**Four more things the replay half must keep.**

- **The history is keyed by LAYER RANGE, not by segment index.** A segment is
  its range and ranges do not move; an index does. Anything that inserts or
  removes a segment — which is what item 17's multi-node cover needs — shifts
  every index after it, and an index-keyed history would then be handed to the
  wrong segment: a replay assembled from another segment's inputs, rebuilding a
  cache that is plausible and wrong. Pinned by
  `a_history_belongs_to_a_layer_range_not_to_a_position`, whose two segments
  write DIFFERENT payloads on purpose — an earlier version had both write the
  same bytes and passed with the histories swapped.
- **A partial history is never replayed.** This is the whole design. A replay
  built from a history with a hole rebuilds a cache that is plausible and wrong,
  and nothing downstream can tell — the same invisibility as the defect above.
  Every way of losing a step marks the segment unrestorable rather than
  shortening the replay: the byte budget, a chained run whose middle the
  coordinator never saw, a tensor-parallel segment driven elsewhere, an
  unreadable header, or a step that does not continue the last.
  `restorable_history` proves contiguity from 0 against recorded spans.
- **The payload and the position move together.** A replay covers `0..=current`
  and is correct only at position 0; sent at the current position it rotates
  every position wrongly and stays fluent. Pinned by
  `a_replayed_failover_is_sent_from_the_position_it_was_assembled_for` — whose
  FIRST version could not fail, because `activations` is a suffix of
  `send_activations` and `contains` cannot tell them apart. Only the null
  control said so.
- **Segment 0 is excluded unless pre-embedded.** Its input is token ids, and
  `[1, seq]` ids are indistinguishable from a flat `[seq, hidden]` state by
  shape alone, so the span cannot be read. Excluded rather than guessed.
- **Retention is armed only where a standby covers the range.** A segment
  nothing can take over gains nothing from being restorable, and retaining it
  would spend the budget protecting the segments that can. It is also the bound
  that keeps this affordable, and the one place Petals is deliberately not
  followed — its client cache is unbounded and persists throughout inference;
  this node is a server for other people's traffic too.

Four things a change here must keep.

- **The prompt pass still fails over, and must.** There the stand-in is handed
  the whole prompt and builds its own cache; it is the case standbys exist for
  and the only one the existing failover tests exercise.
- **There is no safe early window.** Failing over one decode step in is WORSE,
  not gentler, because the missing state is the PROMPT rather than the decoded
  history. Do not add a "recent enough" exemption; the test is the WORK KIND.
- **Ending is not losing the reply.** `should_retry_after` retries this variant
  when a remote segment was involved, so a non-streamed request re-runs from the
  prompt on a fresh route — a correct whole answer beats a long one that is
  quietly wrong. Streamed, the retry is suppressed and the reader keeps what
  they were sent; otherwise `note_salvaged_reply` returns what was generated.
  Removing the blacklist would break this: the retry would re-learn the same
  holder and reproduce the failure.
- **The guard is on the CALL SITE, not the predicate.** The unit tests beside
  `failover_can_restore_state` and `cannot_resume_message` all still pass with
  the call removed from `failover_segment`, which is the one edit that
  reintroduces the defect —
  `a_reply_under_way_is_never_moved_to_a_machine_that_cannot_continue_it` in
  `tests/repo_consistency.rs` checks the call and its ORDERING, with a
  planted-violation self-test for both "deleted" and "present but too late".

**Confidently wrong is a real state, and margin will not catch it.** At one
decode step the stand-in's top-1 margin EXCEEDS the healthy machine's. Judge a
change here by P(the reference's token), never by confidence or entropy — and
never by raw-logit cosine, which shares a large frequency-prior component and
scored −0.076 on a case where the argmax agreed.

**Still open** (`docs/FUTURE_WORK.md` #17 and #18; since 2026-09-09 the replay half
above ships and only a composite cover, a chained middle and a tensor-parallel
segment remain unrestorable): mid-reply failover now
does not happen at all. Making it WORK needs the boundary activations retained
for segments that have a standby — and that, not more standbys, is what a
multi-node standby would need first.

**From the rules file (moved 2026-10-02):**

`distributed::failover_can_restore_state(sequence_num)` — true only on the
PROMPT PASS — is asked by `failover_segment` BEFORE it looks for a stand-in. A
reply already under way ends with `SegmentFailoverExhausted` carrying
`cannot_resume_message`, and the machines that just failed are barred for that
request id.

**Unless the stand-in can be given the state.** `state.retained_activations`
keeps what this node sent to each segment that a standby covers, and
`assemble_replay` concatenates that history with the takeover step into ONE
forward at position 0 — a prompt pass to a machine holding no cache, so no new
message type and nothing an older peer refuses. It is keyed by LAYER RANGE, never by segment index — a segment is its range and
ranges do not shift, so nothing that inserts a segment can hand one segment's
history to another. `restorable_history` answers
`None` unless it holds positions `0..index_pos` CONTIGUOUSLY, and every way of
losing a step marks the segment unrestorable rather than shortening the replay:
a partial replay rebuilds a cache that is plausible and wrong, which is the same
invisible failure the refusal exists to prevent. The replayed payload and
position 0 move together — sending the replay at the current position rotates
every position wrongly and is equally silent.

→ `docs/invariants/scheduling.md`

## A failed request hands back the work it had already done

`SharedState::salvaged_replies` holds what a request had generated when it
died, and `router::salvaged_reply_if_lost` is the single place it is handed to
the caller — called at the one point per dispatch path where the attempt is
definitively over, which is after the retry in `dispatch_single` and after the
sole attempt on the batched path.

**Why.** A 4m43s reply on a 14B, already decoding, was discarded outright when
its tail peer's connection dropped (report #028). On a streamed request the
client at least keeps the text it was sent; on a non-streaming one the caller
gets a 503 and every token is thrown away. Nothing was wrong with the error —
the peer really had gone — but "the request failed" and "there is nothing to
show for it" are two different claims, and only the first was true.

**The failure stays a failure.** `PipelineExecutor::execute` still returns the
`Err`; the salvage is recorded on the way past. So the log line, the peer
penalty, the trust update and the error broadcast in `execute_request` all fire
exactly as before, and nothing here can make a lost peer look healthy. The only
thing that changes is what the caller is handed at the very end.

**A whole reply another computer writes is kept as well (2026-12-24, #722).** `try_remote_generate_fastpath` was wrapped in
`keeping_the_partial` and never recorded a token, so the default hand-off lost everything when its peer went silent. It
records each piece as it arrives (`PartialReply::note_written_elsewhere`). And a STREAMED reply whose machine went silent
part-way, with nobody else to go on with it, is reported as that: the continuation's own "no reachable node holds layers
0-1 … the peer that held that piece has gone" was told of a computer still connected (the rule of #430 (c), which only the
re-plan before the first word kept).

**It is the last resort, never the first.** A retry that produces a COMPLETE
answer beats a truncated one, so `may_salvage` only records; the taking happens
after `should_retry_after` has had its turn. Reversing that order would trade a
whole answer for half of one on every retryable failure.

Four things a change here must keep.

- **An empty salvage is not a salvage.** `note_salvaged_reply` refuses one, and
  a failure with nothing recorded keeps its error — which carries the class, the
  hint and the peer attribution. Replacing that with a `200` carrying nothing is
  gotcha #433's lie pointing the other way, and it is the control test beside
  the positive one.
- **Streamed replies are excluded, and not only for taste.** The text has
  already reached the client, so the honest terminal event is the error it
  already gets; and `api::openai::streaming` treats "no finish event arrived" as
  "this path never streamed" and re-emits the whole content as one delta, so
  turning a streamed failure into an `Ok` would hand the reader the reply twice
  (gotcha #414).
- **The caller must be able to tell.** `inference::FINISH_REASON_INTERRUPTED`
  is `"error"`, which is vLLM's own value for this (`FinishReason::ERROR`,
  beside `ABORT`). The OpenAI schema defines no member meaning "the machinery
  gave up part-way", and reusing one that exists is the same lie in a new place:
  `"stop"` claims the model chose to end, `"length"` claims a limit was reached.
  **The Anthropic surface cannot pass it through** — that vocabulary has no
  member for an interrupted turn, and an undefined `stop_reason` was removed
  from it once already (gotcha #300) — so `map_finish_reason` gets an explicit
  arm to `max_tokens`, the only defined value meaning "incomplete, cut off".
  Without that arm the catch-all reports it as `end_turn`, which Anthropic
  defines as the turn completing naturally. `pause_turn` was considered and
  rejected: it instructs the caller to resend and continue, so a client obeying
  it would retry into the failure with nothing said.
- **Both attempts may salvage, and the longer one wins.** They describe the same
  prompt, so the reply that got further is strictly the more useful one — and
  the tie-break must be length, not arrival order, or a retry that dies early
  overwrites a first attempt that nearly finished.

**Still open, and deliberately not conflated with this** (`docs/FUTURE_WORK.md`
item 17): a standby still cannot be assembled from several nodes that cover a
segment's range between them, which is why that request had no redundancy to
fail over to in the first place. Salvage makes the loss partial; it does not
make the request survivable.

### The salvage was only on the path the fix was written in (2026-09-18, #88)

`execute_distributed` tries FIVE alternative generation paths before reaching
the decode loop the salvage lived in — `try_dsd_distributed`,
`try_speculative_distributed`, `try_ngram_only_distributed`,
`try_local_generate_fastpath`, `try_remote_generate_fastpath` — and each was
called with `?`. Each runs a complete decode of its own, so a failure part-way
through a reply left the function before the loop, the `Err` arms,
`may_salvage` and `note_salvaged_reply` had ever been reached.
`grep -c may_salvage` was **0** in `ngram_only_spec.rs`, `dsd.rs` and
`speculative.rs`. Observed on a probe: `try_ngram_only_distributed ELIGIBLE`,
~220 tokens over 40 s, failed, **no** "keeping the partial reply" line and no
"Pipeline failed and failover was unsuccessful" line either.

**And the n-gram path is the DEFAULT**, so the population was a node holding
nothing — every new user. The severity is still narrower than it looks and that
is worth keeping honest: `forward_through_segments` attempts segment failover
internally and the router retries a transient failure, so a lost reply needs
both of those to fail as well. What made it worth a round is who is on the path,
not how often it fires.

**Why a per-request accumulator rather than three more calls.** "Call the helper
in three more places" is the fix this entry is a counter-example to — a helper
nobody is *obliged* to call will eventually not be called, and the salvage had
just proved it about itself. The choke point could not assemble the reply
either: `execute_distributed` has no access to the tokens a spec path holds in
its own local. So the reply is accumulated as it is produced and the salvage is
a read:

- **`pipeline::PartialReply`** lives on the executor (a `std::sync::Mutex`, the
  same pattern and the same reason as `collected_logprobs`) and is filled by
  `emit_streaming_batch` / `emit_first_streaming_token`. Those are the one place
  all three coordinators turn accepted tokens into reply text, and
  `streamed_reply_text_goes_through_the_shared_emit_helpers` in
  `tests/repo_consistency.rs` already **obliges** a new coordinator in
  `src/inference/pipeline/` to use them. The obligation was already enforced;
  this borrows it.
- **`keeping_the_partial`** is the single reader, wrapping all five calls, so a
  sixth path added to that list inherits the salvage without knowing it exists.
- **The recording happens BEFORE `emit_streaming_batch`'s
  `token_tx`-is-`None` early return.** That return is what made the old code
  correct-looking and wrong: a non-streamed request is the only one a salvage
  is for, and it was exactly the one leaving that function having done nothing.

This is vLLM's shape, arrived at for the same reason: the accumulated output
lives in the engine's per-request state and an abort returns it, rather than
each decode strategy remembering to report what it had.

**What the accumulator stores, and why two things.** The TEXT is accumulated per
emitted batch, because the reader of a salvage has no decoder in hand — the same
granularity a streaming client receives, with the same edge (a multi-byte
character split across a batch boundary decodes to a replacement character).
The token IDS are kept beside it for two jobs a count cannot share: they are the
honest `completion_tokens` — the trace logged `tokens=0` for these failures
while ~220 had been generated, so it could not even say how much was lost — and
they are what `may_salvage` is asked about, unchanged.

**A salvaged reply is finalised.** The accumulated text has been through no
scrub at all, so `keeping_the_partial` calls `finalize_reply_text` with
`reply_stops` like every other reply source (gotcha #643, found in the same
files while researching this).

**Verified by removing the mechanism.** Restoring the pre-fix early return in
both emitters turns
`a_path_that_fails_part_way_still_hands_back_what_it_generated` red on "the
tokens it generated must be kept", while the three null controls — a streamed
request, a failure with nothing generated, and a success — stay green, which is
what says they are controls and not passengers.

**And verified on a real request, against the released binary.** Two throwaway
nodes with TinyLlama's two shards split one each, a non-streamed 200-token
request on the n-gram coordinator, and the tail peer **killed 14 s in** — report
#028's own scenario, with no standby to fail over to:

| | v0.3.187-alpha | fixed |
|---|---|---|
| HTTP | **500** | **200** |
| body | `{"error": {"message": "Inference error: spec verify segment 1: Peer departed…"}}` | 180 characters of the reply |
| `finish_reason` | — | `error` (`FINISH_REASON_INTERRUPTED`) |
| "keeping the partial reply" in the log | **0** | 1, then `salvaged_reply_if_lost` after the retry also failed |

The ordering shows in the log and is the part worth keeping: the choke point
records at 07:13:28, and the router hands it over nine minutes later only after
`should_retry_after` has had its turn and the second attempt has also died.

⚠ **Reproduction trap** (lifted 2026-12-20 for every plan whose tail walks its checks, #654): the n-gram path self-disables after one request —
`payoff_justifies_the_wire` lets an unknown figure through, this workload scores
106 against a bar of 130, and the figure is a per-process static. **A probe on
this path needs a freshly started coordinator**, not just a fresh request. The
first attempt at this probe silently measured `pipeline/distributed.rs`'s own
loop, which salvages correctly on .187 — so it read as "already fixed", and only
the `try_ngram_only_distributed ELIGIBLE` line in the log said otherwise. Assert
WHICH PATH a probe exercised before believing either result.

**From the rules file (moved 2026-10-02):**

`SharedState::salvaged_replies` holds what a request had generated when it
died, and `router::salvaged_reply_if_lost` is the single place it is handed to
the caller — called at the one point per dispatch path where the attempt is
definitively over, which is after the retry in `dispatch_single` and after the
sole attempt on the batched path.

**Recording it must not be something a path remembers.** The salvage shipped
inside `execute_distributed`'s own decode loop, and the FIVE alternative paths
it tries first — DSD, draft-model speculative, n-gram-only, local-generate,
remote-generate — were each called with `?`, so a failure part-way through a
reply propagated straight past it: ~220 tokens generated, request failed,
nothing kept (FUTURE_WORK #88). `grep -c may_salvage` was 0 in all three
speculative files. This entry is "a helper nobody is obliged to call will
eventually not be called" firing on the salvage itself.

So it is a READ, not a call: **`pipeline::PartialReply` on the executor is
filled by the shared emit helpers** — the one place those coordinators turn
accepted tokens into reply text, and a place
`streamed_reply_text_goes_through_the_shared_emit_helpers` already obliges a new
coordinator to use — and **`keeping_the_partial` is the one choke point that
reads it**, wrapping all five calls. Recording is what emitting IS, and a sixth
path inherits both. `emit_streaming_batch` records BEFORE its
`token_tx`-is-`None` early return: the non-streamed request is the only one a
salvage is for, and it was the one leaving there having done nothing.

A salvaged reply is finalised like any other (§ "A reply a PEER generated…") —
the accumulated text has been through no scrub at all.

→ `docs/invariants/scheduling.md`

## A guessing coordinator ends at a stop as it writes it (2026-12-04, FUTURE_WORK #544)

**The rule.** `pipeline::PartialReply::take_tokens` is where every guessing
coordinator's tokens become reply text — called by `emit_first_streaming_token`
and `emit_streaming_batch`, whose `stops` (the executor's `reply_stops`) are
REQUIRED. As each token is taken it searches the text for a stop, cuts the round
after the token that completed one, shows only the text before it, and sets the
finish reason to `stop`. `emit_streaming_batch` adds the round to `generated`
itself. Every coordinator that owns a reply's stream finishes through
`emit_finish`, which names the stop.

**What it replaced.** The n-gram loop (the default split path), DSD with its
stream and flow, and the draft-model loop ended only at an end-of-turn id. A
caller's `stop`, or a template marker the model wrote as text, was matched once,
in `finish_speculative`, after the reply was over. So a streamed reply showed
the stop and everything after it, an unstreamed one was cut correctly, and both
generated on to the end of the turn or `max_tokens` — card work past the stop on
every computer of the split. The standard split loop matches stops per token;
the guessing loops, which most split replies take (the n-gram loop is the
default), never did.

**Prior art.** vLLM v1's detokenizer (`check_stop_strings`) searches only a
window ending at the newly added text — `find(stop, 1 - new_chars - len(stop))`,
since an earlier stop would already have ended the reply — and drops "tokens
generated after the one completing the stop string (possible when multiple
tokens are appended in one step)". Both are taken here. One difference is
deliberate: vLLM picks the stop that completes earliest, while `take_tokens`
picks the first in list order, `finalize_reply_text`'s rule, so a stream ends
where its unstreamed twin does.

**What a change must keep.**
- `generated` is extended inside `emit_streaming_batch`, before anything can end
  the round. The draft-model loop, DSD and the stream/flow bail on a non-empty
  finish reason BEFORE their own extend; with the stop setting it, the round's
  tokens up to the stop would have been lost from the unstreamed text.
- A round is cut AFTER the token that completes a stop, never before it: the
  finaliser then finds the stop whole and cuts the text where the stream ended.
- The text a stop-completing token wrote before the stop goes out — on every
  generator since #545 (`inference::stop_reached`, the next section).
- A coordinator's finish names the stop (`emit_finish`), or a surface releases
  the stop's first pieces it held back (#542). Guard
  `a_streaming_pipeline_path_sends_its_terminal_finish_event`: a file that calls
  `emit_first_streaming_token` must call `emit_finish` (planted violation
  caught 2026-12-04).

**Tests.** `a_stop_completed_inside_a_round_ends_the_reply_there` (a round cut
mid-way, the piece's own text before the stop shown, streamed and unstreamed
alike) and `a_stop_written_over_two_rounds_ends_the_stream_where_the_reply_ends`
(the stop's first piece went out a round earlier, and a stop completed by the
first token ends the reply before any round) drive the helpers as a coordinator
does, through `finish_speculative`. Both fail with the search switched off.

**On a real split** (2026-12-04, `split_rig.sh split` in a private namespace:
TinyLlama, A part 0 and B the rest on the processor, A's log naming the n-gram
loop; a reply copying a list from its prompt, so the loop guessed; a caller's
`stop: [" zeta"]`). v0.3.328 streamed `Alpha beta gamma delta epsilon zeta eta
theta iota kappa lambda mu\n\nRepeat this list…` and finished `length`, and
generated all 40 tokens for the unstreamed ask too (`generated_tokens=40`). The
fix ends both at `Alpha beta gamma delta epsilon` with `stop`, after 9 tokens.

**The budget never overwrites a stop** (2026-12-04, the v0.3.329 pre-release
review). After each round the n-gram loop set `length` whenever the token budget
was spent, overwriting the `stop` the round had just set — so a stop (or an
end-of-turn token) completed by the budget's LAST token streamed a finish of
`length` beside `matched_stop_sequence`, while the unstreamed reply said `stop`.
The other coordinators (`dsd`, `speculative`, the standard loop) already guarded
their budget finish with `finish_reason.is_empty()`; the n-gram loop's two sites
now go through `pipeline::note_budget_spent`, which a new coordinator calls
too. llama.cpp's server orders it the same way: `STOP_TYPE_LIMIT` only while the
slot still `has_next_token`. Test
`a_stop_on_the_budget_s_last_token_still_ends_the_reply_stop` (red with the guard
removed).

## Every generator ends at a stop where the stop begins (2026-12-04, FUTURE_WORK #545)

**The rule.** `inference::stop_reached(text, piece_from, stops)` is the one
answer to "did the newest piece complete a stop, and where does the reply end".
Every generator asks it as each token's text is appended: the worker's decode
loop, SWIFT's `emit_token`, the batched slots, the llama executor, the standard
split loop (`distributed.rs`), `router::local_exec`'s template-stop closure and
the guessing coordinators' `PartialReply::take_tokens`. The token completing a
stop gives out what it wrote BEFORE the stop (`StopReached::shown_of`) and is
counted; the reply's text ends at `reply_ends_at`. `sampling::find_stop_sequence`
(a whole-text `contains`) is deleted, so no path can go back to it.

**What it replaced.** Each single-token path matched with `find_stop_sequence`
and then dropped the WHOLE piece of the token that completed the stop — the
text it wrote before the stop with it. `.\n\n` is one token in Llama 3's
vocabulary: under a caller's `stop: ["\n\n"]`, v0.3.328's live node (Llama 3.2
3B, local worker) ended "Write two short paragraphs about the sea…" with
`…breathtaking beauty and unrelenting force`, no `.`, streamed and unstreamed
alike. The standard split loop kept the `.` in its unstreamed text and dropped it
from its stream, and since #544 the guessing loops kept it — so the same request
ended differently by route and by transport.

**Prior art.** llama.cpp's server (`server-context.cpp`, `process_token`)
erases its text from the stop's offset and sends what precedes it not yet sent,
searching `word.size() + last_token_size` from the end; vLLM's
`check_stop_strings` returns the offset to truncate to. Both cut at the stop's
offset, never at a token boundary. Not taken: llama.cpp's earliest-position
choice among stops — ours is list order, the finaliser's rule.

**What a change must keep.**
- A new generator asks `stop_reached` after appending each piece; it never
  searches the whole text, and never drops the completing piece.
- The window rests on every earlier piece having been checked as it arrived.
- What remains of #545: a surface still drops a stop's leading pieces by the
  stop's NAME (`ReplyEnded::partial_left_behind`), so text before a stop that
  begins like it (`xa` before `ab`) is dropped too.

**Tests** (`inference::stop_reached_tests`):
`the_token_completing_a_stop_gives_out_what_it_wrote_before_it`,
`a_reply_ends_at_the_same_character_however_it_is_cut_into_tokens` (every
three-way cut of four replies ends where the whole text, finalised, ends),
`the_stop_chosen_is_the_first_listed_as_the_finaliser_chooses`.

## A peer that must load the model is weighed as its spawn weighs it

**Rule (2026-11-20, FUTURE_WORK #483 (b) D1).** A Cold candidate — a peer
that holds parts of the model but has no worker of it — is bounded by
`ModelProcessPool::fresh_load_room`: THIS node's copy of the peer spawn's
rungs (the run whole on the card where its estimate fits the card's room,
else the card/processor split `split_in_room` makes, the machine charged by
`machine_charge`; on a processor node the whole run's machine charge),
bisected for the widest middle run that loads, over the rooms
`scheduler::cold_load_rooms` reads off the peer's capability: on a card
node `NodeCapability::card_room_for` (the new `card_room_mb`, built by
`vram::node_card_room_mb` — the spawn's card budget less what its workers
committed, plus what idle workers of other models give way) and
`processor_beside_card`; on a processor node its stated
`ram_model_budget_mb` (through `memory_for_model_layers_mb`). Each room is
less this node's bookings since the peer's last report and over the margin,
so both rungs of the search (`DELEGATE_VRAM_MARGIN`, face value) still
apply. The caches are charged for a typical conversation, or this prompt
where longer (`KvCharge::LongPrompt`). A peer stating neither room — a card
node older than the field, a processor node with no budget, whose figure is
the system's free reading — is priced as before (`max_hostable_layers`), as
is a header this node cannot read.

**Why.** The planner priced a peer that must load the model at the driver's
free figure, each layer at its weights and this prompt's cache. The peer's
own admission (`peer_load_refusal`, the up-front `PromptAdmissionAsk`)
weighs the card budget, which keeps a 512-2048 MB reserve back; fills 85%
of the card's room (`hybrid::split_room_bytes`) with the cache charged at
the full context; and charges the machine the process (256 / 320 MB), a
typical conversation's cache and the host-resident tensors. Tier
`tier_1120a` (2026-11-20, v0.3.301): Llama 3.3 70B was planned `[20,80)`,
60 layers, on the Australian 12 GB card; its admission took 54 from 20 —
25,862 MB asked against a 22,120 MB budget — refused before the prompt
pass, and re-planned. Every cold request paid that attempt (~0.2-1.3 s and a
re-plan), and the re-plan's view fed the wrong advice (#483 (b) E).

**Prior art.** Kubernetes: a node publishes its Allocatable (capacity less
system and kube reservations), and the kubelet's admission runs the SAME
`GeneralPredicates` the scheduler ran, against it — the coordinator never
weighs a pod more leniently than the node will. Petals' servers publish
`cache_tokens_left` for the same reason (cited in `vram.rs`). What we take:
one formula both sides, the node's reservations stated by the node. What we
keep apart: Kubernetes rejects at the node; we already ask up front
(`PromptAdmissionAsk`), so a disagreement costs a question, never a load.

**What a change must keep.** `a_coordinator_weighs_a_peers_fresh_load_as_the_peer_does`
asserts, for every middle run, that `peer_load_refusal` on the peer and
`fresh_load_room` over its advertised rooms agree — on a card that splits
the run, one that takes it whole, and a processor node: a change to either
side's rungs fails it. `a_cold_peer_is_offered_what_its_own_load_would_take`
fails with `SWARMLLM_COLD_LOAD_PRICE=driver` (24 layers offered where the
load takes 11). `card_room_mb` is `#[serde(default)]` and inside the 256 MB
memory deadband of `capability_news`; no feature bit (an older coordinator
ignores it).

## A peer advertises the memory it will HONOUR, not the memory it has

**`NodeCapability::memory_for_model_layers_mb` is the single answer to "how much
memory can this peer give a model's layers"**, and `ram_model_budget_mb` is the
figure a node without a graphics card puts behind it.

**Why.** `ram_available_mb` is `sysinfo`'s raw reading with no margin. The same
node's own admission sizes a swap-safe budget from total RAM and contribution
level — `total × 0.8 × (0.5/0.8)`, so **4096 MB on an 8 GB machine at the
default level**, about half what it advertises. The scheduler routed on the
first number and the peer enforced the second, so segments were offered and
refused on arrival: measured, one peer refused 46 layers and then 28 layers
1.7 s later, each costing a round trip before the refusal was known, inside a
request whose first token took 154 s (report #022). Nothing bars a peer that
refused for capacity from being re-offered work — the blacklist fires only for
missing-shard errors — so the re-plan met the same stale figure and made the
same mistake.

**What was told is kept while it has hardly moved (2027-01-02).** The figure is told again only once it is 256 MB off
(`CAPABILITY_MEMORY_DEADBAND_MB`), and admission read the free memory of that instant: a peer that had said 2,450 MB two
seconds before refused a model of 2,444 for having 2,380, and the plan made in its place took 9 s for one word.
`RamBudget::kept_word_mb` lets a PEER's model in by the figure last told (`ModelProcessPool::note_stated_ram`, set where the
capability is published) while the true one is less than that deadband under it, never into the margin a worker leaves free, and not
where nothing new is taken. The owner's own load is judged by the memory there is. Prior art: a TCP receiver should not take back a
window it offered (RFC 9293 § 3.8.6). Guard: `a_model_that_fits_the_stated_room_is_let_in_while_memory_hardly_moved`.

**The stated budget is tested BEFORE the card, and that ordering is the
point.** The figure is computed only on the branch where models load into
system memory, so its presence carries the placement decision rather than
merely a number. A node that HAS a card and has been told not to use it
(`inference.gpu_layers = 0`) still gossips that card, because the card is
really there — so asking about `gpu` first judged it by memory its models would
never occupy while it loaded every one of them into RAM. That ordering was
right only while the card was the only thing that answered.

**The warm exemption is bounded by the model, because it is broader than its
own justification.** Free memory excludes what is resident, so charging a warm
peer for weights again double-counts — but `peer_model_is_warm` answers about
the MODEL, not which of its layers are resident, so the exemption is applied to
every layer under consideration. Charged KV only, a short prompt makes the
divisor a few hundred KB: the field reported the same peer at **97 layers cold
and 14008 warm** for a 32-layer model (2026-09-11), which is the capacity bound
quietly ceasing to bound a warm peer at all. `max_hostable_layers` now takes the
model's layer count and clamps by it. That makes the figure honest and stops a
warm peer being effectively unbounded; it does NOT make the exemption correct,
and a peer warm for part of a model can still be credited with weights it has
not paid for. `a_warm_peers_bound_cannot_exceed_the_layers_the_model_has`
carries its own control — the same inputs without the ceiling still reproduce
the field's four-digit figure.

**Then fixed properly, the same day.** `NodeCapability::resident_layers` carries
what each node has LOADED — distinct from `hosted_shards`, which is disk —
summed from each live worker's charged segments, and **`PeerResidency` replaces
the boolean with three states**, because collapsing any two of them costs
something:

- `Layers(n)` exempts n layers and charges full weight beyond them. Those
  resident layers still pay THIS prompt's KV, which the peer has not paid for,
  so a prompt whose cache will not fit beside them reduces how many this request
  can use.
- `Cold` charges everything, as before.
- **`WarmAmountUnknown` keeps the old generous pricing**, and that third state is
  the whole reason this is safe to ship into a mixed-version swarm. Reading a
  silent peer as cold would charge full weights to every node on an older build
  and route around the machines best placed to answer — the additive-protocol
  rule's exact failure, and gotcha #329 from the other side.

Absence of a model from a REPORTING peer's list is also not proof it is cold:
gossip is up to 30 s old, so a model just loaded is missing from it, and the call
site falls back to the recency signal rather than charging in full.

**Unless that list was built AFTER the serve the recency signal rests on
(2026-12-13, #577's field reading).** The lag argument holds only for a
capability that may predate the serve. One heard more than `TRANSIT_ALLOWANCE`
(5 s) after this node last saw the peer serve the model (`peer_model_warm_at`,
`PeerWorkerUses::capability_built_after`) was built after the model was
demonstrably loaded, so naming none of it (`peer_says_none_of_it_is_loaded`)
means its worker has gone. `SharedState::peer_model_is_warm` answers so for
all three readers: the planner's `PeerResidency`, the scheduler's weight
charge and `LoadAllowance`. What it fixed, on the live swarm
(`~/swarmllm-gate/f577_1213/`): the 3060 in Australia ran the 70B in a split
(here `[0, 8)` → it `[8, 74)` → 96842635 `[74, 78)` → here), then the 27B in its
room, and its capability named only the 27B. The 70B asked 41 s later read it
warm. Its whole-model hand-off was priced with `cold_load_ms` 0 at 56.5 s,
against the split's 80.8 s (36.7 s of it a load). The hand-off took 106.9 s
(first token 65.2 s, decode 1.15 tok/s); the split had taken 67.0 s (1.77
tok/s). **Verified live (07:11-07:19Z, `5bb7b4ab2` swapped in as the live node,
`~/swarmllm-gate/f577_1213/swap.sh`):** the same sequence twice. The second 70B,
asked after the 3060 had served the 70B and then the 27B again, priced it at
`cold_load_ms` 52,470 (the old binary: 0) and kept the split, here `[0, 23)` →
it `[23, 80)`: 2.20 tok/s, first token 35.8 s (the first 70B: 1.75, 35.3 s).
A/B `SWARMLLM_WARM_BY_ITS_WORD=0`. Test
`a_peers_word_built_after_its_serve_outranks_the_serve`.

Petals publishes the same fact for the same reason — its servers announce the
blocks they are actively serving, not the ones they could load
(<https://arxiv.org/pdf/2209.01188>).

`only_the_layers_a_peer_actually_holds_are_exempt_from_their_weight` is the
regression guard, verified by regressing the arm: with the old pricing a peer
holding 8 of 32 layers is credited with all 32 where the honest answer is 18.

Three further things a change here must keep. **The accessor owns the device
choice**: two callers were writing the `match &c.gpu` themselves, and a third
would have had to get it right again. **The graphics branch is otherwise
untouched** — free VRAM already excludes what is resident, which is the property
`already_warm` pricing depends on; the RAM budget has the same property because
it subtracts `ram_committed_mb`. And **unknown never excludes**: a node that has
stated neither falls back to `ram_available_mb` and behaves exactly as before,
which is what keeps a mixed-version swarm routable. The field is additive and
`#[serde(default)]` per the protocol rule; the meaning of the existing field is
deliberately NOT changed, because the peer list displays it as free memory and
that reading is legitimate and different.

**The offer is bounded by the worker's own reserve (2026-10-04, #219).** The
figure behind `ram_model_budget_mb` is `vram::live_headroom_mb` — 70 % of
available memory — while a processor worker admits a prompt against available
memory less `kv_budget::device_free_margin_bytes` (5 % of the machine, at least
256 MB). Two rules for one quantity: below about 3.3 margins of free memory the
offer exceeded what the worker honours, and `9594e1ff` offered every TinyLlama
layer, then refused a 43-token prompt with "0 MB available for conversations".
`live_headroom_mb` now takes the smaller of the two, the margin rounded UP to
whole MB (truncated, it over-offered by 1 MB on an 8 GB machine — the property
test found it). Petals states the rule plainly: a server announces
`cache_tokens_left` from the cache that admits (`server.py`,
`memory_cache.bytes_left // bytes_per_token`). Guard:
`a_node_never_offers_room_its_own_worker_would_refuse`, a sweep over 4-64 GB
machines against `budget_reconciled_with_device` itself — so a change to EITHER
side that breaks the pairing fails. It also refuses a RAM load that would leave
the worker under its margin (`a_nearly_full_machine_refuses_a_model_that_would_swap`
now refuses 1300 MB with 2 GB free on 16 GB): such a load could not have served
a single conversation.

**A candidate's room is read as THIS node knows it (2026-12-06, #484).** A peer
says an idle worker of one model gives way to another's work
(`ResidentModelLayers::gives_way`, #447) only 30 s into its idle
(`GIVES_WAY_AFTER_IDLE_SECS`), at its next capability round (30 s), while its own
admission reclaims the worker 5 s after its last use. So for up to a minute after
a reply, the next model's plan priced the peer's room as held: a 27B planned 19 s
after a 35B's reply on Australia's RTX 3060 got 42 of its 64 layers there
(v0.3.300); a 70B asked 17 s after a gpt-oss-20b reply there ran on three
computers, one layer through a Mac 317 ms away, where idle it ran on two
(v0.3.332, `~/swarmllm-gate/field332/r70b/`). The asker knows what the
capability cannot — that IT sent the worker's requests, when the last ended, and
whether one is in flight — so `gather_candidates` reads every room figure of a
peer from ONE copy, `PipelineScheduler::capability_as_this_node_knows_it`:
`SharedState::own_use_of_peer_worker` (`daemon::state::peer_worker_use`) says a
worker this node is using, or stopped using inside the peer's floor (+1 s), gives
no way whatever the capability says (a stale `gives_way` is struck); one idle past
the floor since this node's use, whose capability was HEARD before 25 s of that
idle (30 s less a 5 s transit allowance — built no later than it arrived), gives
back what its header weighs (`gives_way_by_its_header`: card layers' weights on
the card, 70 % of the rest's in the machine — less than the peer's own figure,
which adds caches and the process) until 70 s after the use, when a capability
saying so could have come. The use is recorded at the ONE way an attempt reaches a
peer, `PipelineExecutor::execute` (`using_peer_workers`, a guard that ends the use
on drop, stand-ins included); the arrival at the dispatcher's capability arms
(`note_capability_installed`; a held capability installed later reads as heard
later, which only ever withholds a credit). `room_held_by_other_models` stays
true while the peer's own word says held, so a refusal of a credited plan is still
read as the holders' moment (#479). The peer side is unchanged: its give-way
ignores who used a worker last (security review 2026-11-12), and its up-front
check stays the last word — it refuses out loud and the request re-plans. Prior
art: Kubernetes' scheduler cache overlays its own placements on the API server's
lagging view (`AssumePod`), starts their expiry only once the bind finishes
(`FinishBinding`) and drops them after a TTL; Dahlin's "load interpretation" (UT
TR98-20, after Mitzenmacher's "How useful is old information?") reads a load
report by its age. Test `a_peers_room_held_by_this_nodes_own_last_use_is_counted_once_its_floor_has_passed`
(the whole planning path: 17 → more layers, red with `SWARMLLM_OWN_USE_ROOM=0`
and with the stale offer left standing). A/B `SWARMLLM_OWN_USE_ROOM=0`. Measured
on the live swarm in one binary (2026-12-06, `~/swarmllm-gate/field484/`):
gpt-oss-20b whole on Australia, the 70B 12 s later — credited, two computers
(here 0-27 → Australia 27-80, 3.6 tok/s, the DIAG naming gpt-oss `GivesWay`); off,
four (Australia 27-73, then Thailand and Italy for the last 7 layers, 2.9 tok/s).

## A hand-off is priced as the shape it will be given, not as the whole model

**`inference::scheduler::delegated_shape_cost_ms`** is the one answer to "what
does this request cost if that peer is given `layers_to_assign` of it". The
price gate (`costs_more_than_staying_here`), the line that logs the gate's
verdict, and `privacy_cost_ms` all go through it, so none of them can price a
peer differently from the others.

**Why the shape is the whole question.** `parallax::vertex_cost` exempts
exactly one shape from per-token network — a remote candidate covering the
WHOLE model, entered once for the entire request and decoding remotely. Every
other remote range is entered once per token and charged
`2 * latency * ASSUMED_FORWARD_PASSES`; the function's own comment says so.
So the two shapes a hand-off can take differ by a factor of the token count in
their network term, and "the whole model" is the cheap one.

Prompt privacy is auto-on whenever this node holds both ends, which makes
`boomerang_assignment` — peer gets `(1, n-1)` — the COMMON shape, not an edge
case. The gate priced `(0, num_layers)` regardless. Measured on the release
pair 2026-09-06 (gotcha #478): a processor-only node holding llama-3.2-1b
whole handed the middle to a card **496 ms away** and took **9.1 s to return
one token**, against a local processor decoding that model at 4.28 tok/s.

Three things a change here must keep.

- **The site that decides the shape passes the shape.** `DelegationInput`
  already carried `layers_to_assign`, documented as "how many layers the peer
  would ACTUALLY be given ... the middle for a boomerang" — the capacity term
  read it (gotcha #454) and the price term did not. A shape parameter that only
  some terms consult is worse than none, because the ones that ignore it look
  correct in a suite where every test passes the same shape.
- **A model too short to cut a middle from is priced whole**, because
  `delegated_layer_span` hands it over whole. The two must agree by
  construction, which is why both read `BOOMERANG_MIN_LAYERS`.
- **This must not become "never delegate".** The feature exists because a
  processor node beside an idle card is the failure being fixed. The same peer
  offered the WHOLE model is still taken — pinned by
  `the_same_peer_still_gets_the_whole_model_when_that_is_the_shape`, the
  control beside
  `a_boomerangs_middle_is_priced_as_the_middle_it_will_be_given`.

**The general rule**: a cost model parameterised by shape must be handed the
shape that will actually execute. Same class as gotcha #434 — there a decode
step was budgeted as a prefill; here a boomerang was budgeted as a delegation.
Ask of any price whether the thing being priced is the thing about to be done.

## Delegation asks the same capacity bound routing does, and the retry it promises must exist

Three defects reported from one live node on v0.3.153, all in the path that
hands a whole model — or a boomerang's middle — to a single peer.

**`inference::scheduler::delegation_target` gates on `max_hostable_layers`**,
the same bound `route_shortest_path` uses, checked against
`delegated_layer_span(num_layers, encrypted)` — every layer for a whole-model
hand-off, `num_layers - 2` for a boomerang, read by both the gate and
`boomerang_assignment` so the span checked is the span handed over.

**What it replaced.** The function had two accept branches and neither could
see this request. The processor-speed branch had no memory test whatsoever, so
anything clearing `2x` our processor won; and `boomerang_assignment` checked
only `covers()` — whether the peer HOLDS those layers, never whether it can run
them. Measured: a peer whose own `max_hostable_layers` read 2-15 throughout was
handed 34 of a 36-layer model, timed out at 156 s, and answered the immediate
retry with `CUDA_ERROR_OUT_OF_MEMORY` (gotcha #454). The bound was on the very
candidate being accepted.

The whole-model branch did have a check, priced at `ADMISSION_KV_CONTEXT` — a
fixed 4,096 tokens however long the prompt is. The same peer took a 29-token
request in 0.98 s, an 8,841-token one in 238 s, and returned **nothing at all**
for an ~18,000-token one across its full 600 s deadline; proportional scaling
predicts ~486 s, so it was not merely slow (gotcha #455). The code comment
defended the constant by naming the peer's runtime head-room check as the thing
that "refuses gracefully" past it. No refusal ever arrived.

`needed` survives as the discriminator between the two accept reasons — "has a
card worth preferring to our processor" against "is a measurably faster
processor" — and can no longer admit anything the bound refuses.

**And the gate is priced on the prompt** (2026-09-05).
`costs_more_than_staying_here` runs `parallax::vertex_cost` — the routing
search's own function — over the peer and over the local candidate, and refuses
a peer that prices above running the model here. Before this the gate and the
search could disagree about the same machine, and did: a reporter's Apple M4
(`est_tokens_per_sec` 14.82 against a local 6.46, the best figure on their
network) was fully delegated two ~11-12k-token prompts and took **5-6 minutes
to the first token, twice**, while the search had priced it at ~234 minutes of
prefill and avoided it.
**Why the old terms could not see it**: `est_tokens_per_sec` is
`bandwidth / 4.4 * efficiency`, a memory-bandwidth estimate of how fast a
machine WRITES tokens. Prefill is compute-bound and `vertex_cost`'s own comment
puts the hardware spread at ~55x on prefill against ~6x on decode — so an M4,
with excellent unified-memory bandwidth and ten cores doing the matmuls, looks
fast on the decode axis and is dreadful on the one that dominates a long
prompt. **A gate comparing machines needs the axis the WORK is on.**
Unknown still never excludes — no prompt length, no local candidate, or a peer
at the shared prior all leave it open, since refusing on missing information
strands a node beside a machine that may be faster. The first request produces
the measurement that stops the second; the report showed the same peer chosen
twice because nothing learned. Unknown
capacity still never excludes, per `max_hostable_layers`'s own contract.

**Both accept branches log the same fields.** The whole-model line carried
`peer_free_vram_mb` and the boomerang line carried none, so the log written to
explain "why this peer" omitted the one number that showed the mismatch.

**`router::should_retry_after` is the whole retry decision, as four terms.**
Single-peer delegation sets `standbys: vec![]` deliberately, with a comment
naming its safety net: *"the retry in `dispatch_single` re-routes, and this node
still holds every layer, so the request can always come home."* That retry fired
on two error classes and the error a departed peer actually produces —
`SegmentFailoverExhausted` — was in neither, so both of two concurrent requests
died with the local node in the same candidate list holding every layer, and no
retry line in the log (gotcha #456).

Three things a change here must keep:

- **The bar and the retry move together.** `failover_segment`'s exhaustion arm
  blacklists the failed node and every standby it tried, for this request id
  only. `is_transient_remote_failure`'s doc already states the principle —
  *"the blacklist is what makes the retry actually work"* — and without it the
  retry re-learns the same holders and reproduces the plan that just ran out of
  memory. Pinned by `an_exhausted_segment_bars_the_machines_that_just_failed_it`,
  which is itself pinned by planting the violation (#413).
- **Nothing is retried once text has reached the client.** A retry restarts
  generation from the prompt, so on a streamed reply the reader watches the
  answer begin a second time. `TraceSnapshot::ttft_ms` is stamped on the first
  event carrying real text — empty terminal events do not set it, a
  non-streaming request never does — so it is exactly "output has left this
  node". This binds the two pre-existing classes as well.
- **The condition stays a function.** It had four terms inline, and the missing
  one could not have been tested for while it lived in the `if`.

**The general rule.** A comment describing a mechanism in another module is a
claim, not a fact: grep that mechanism for the case being relied on. Two of
these three were exactly that shape, as were #437 (a doc naming a writer nothing
writes) and #451 (a guard whose input nothing fills).

**A decision that rejects a cheaper option names it.**
`scheduler::cheapest_whole_model_peer` is reported as `cheapest_peer` /
`cheapest_peer_cost_ms` on every arm that keeps a request on this node, and the
fast-path line also carries `candidates`, `local_runs_on_processor` and
`parallax_routing` so a reader can tell which of the three ways it got there.

The candidate list has always been logged with a cost per holder, and every arm
has always logged a reason — but no arm named the peer the reason was ABOUT. One
tester filed three reports in a day off a log showing a peer priced 55x cheaper
beside a local decision that never mentioned it, twice concluding there was a
penalty mechanism overriding cost. There is none: `delegation_target` is a yes/no
gate that runs before any pricing (#447 (iii), open), and
`pipeline_may_replace_processor_route` declines a chain whose remote peers are
priced from a prior rather than a measurement (#444). Both correct, both logged,
neither legible (gotcha #460). **A reason without its subject makes a competent
reader invent a mechanism.**

**Every long wait in a request's life has a cancel checkpoint — including the
load.** `inference::cancel`'s module doc named two waits and read as complete;
the third, `ModelProcessPool::get_or_spawn`, is the longest and had none, so a
client that gave up while its segment was loading cancelled nothing and the
request went on to claim a KV cache and prefill for nobody (gotcha #459). That
one is BRACKETED by `cancel::bail_if_cancelled` rather than wrapped in
`unless_cancelled`: the wrap stops a wait by dropping the future, and dropping a
load half-done abandons a spawning subprocess and a partly-registered worker —
and the model may be exactly what the next request wants. A new wait that can run
for minutes needs one of the two forms, and the choice between them is whether
the work can safely be abandoned mid-flight.

**A failover reproduces the forward the segment was given, and the local node is
run in-process.** `FailoverInput` carries everything `failover_segment` needs —
activations, `pre_embedded`, `generated_ids`, the vision embeddings, `is_last`,
and the originating failure — as a struct, so a field added to the wire forward
has to be decided about rather than defaulted to nothing by omission.

`find_standbys` sorts the LOCAL node first, deliberately: a node holding every
shard is the most reliable fallback there is, and its own comment says so.
`failover_segment` only knew how to dial, and the local node has no
`peer_id_bytes` — so the most-preferred standby was a guaranteed second failure,
and a request whose holder died with `CUDA_ERROR_OUT_OF_MEMORY` ended one line
later with `Network error: No peer_id_bytes for backup node`, with the machine
that could have answered sitting right there (gotcha #458). The main loop has run
local segments in-process since the beginning; failover never learned to.

Three things a change must keep. **A standby that cannot be addressed is that
standby's failure, not the request's** — the `None` arm continues to the next
one, where returning `Err` ended the whole failover on the first unaddressable
entry. **The local attempt is subject to the same rule**: if running here fails,
the next standby is still tried. And **nothing is defaulted by omission** — the
three fields that had been hardcoded to nothing (`pre_embedded`,
`generated_ids`, `vision_embeddings`) each silently changed the answer rather
than failing, which is why none of them was ever reported.

**A gossiped figure is a snapshot, and a decision made between two of them must
remember itself.** `SharedState::peer_vram_commitments` holds
`request_id -> [(peer, MB)]` for work this node has scheduled onto peers and not
yet seen reflected in their capability broadcast, which arrives every 30 s on a
small swarm. `gather_candidates` subtracts it ONCE, so both consumers — the
advertised `gpu_vram_available_mb` and `max_hostable_layers` — inherit it.

Measured live: two requests 3 ms apart, both accepted whole onto one peer
against the identical `peer_free_vram_mb=Some(4598)`; sixteen seconds later one
died with `CUDA_ERROR_OUT_OF_MEMORY` inside `mlp` while the other kept decoding
on that peer, and the loser resent alone afterwards completed in 62 s
(gotcha #457).

Three things a change must keep. **The charge is what the bound weighs** — cold
peers pay weights plus this prompt's KV, warm peers pay the KV alone — so the
reservation and the capacity bound cannot come to describe different quantities.
**It is recorded on the EXECUTING path** (`assemble_awaiting_dht`), never in
`assemble_pipeline_for`, which the dashboard also calls to preview a route: a
preview that booked memory would never release it, since nothing calls
`release_request_state` for a request that does not exist. And **the request
being scheduled is excluded from its own total**, or a re-assembly charges
itself twice and routes around memory it reserved for nobody but itself.

This is not a second accountant for the peer's memory — the peer owns that, and
its own admission remains the backstop. It makes this node's estimate honest
about the commitments this node has itself made.

## A cap sized in units of the WORK is a ceiling on the product

**`inference::tensor_util::bytes_to_tensor` bounds its allocation by the
PAYLOAD, and deliberately has no ceiling on the element count.** The declared
shape is compared against the bytes actually present — `num_elements * 4` for
f32, `quant::q8_0_byte_len_checked` for Q8_0 — before `Vec::with_capacity` is
reached. That caps the allocation at roughly one message the transport already
accepted (`MAX_ACTIVATION_SIZE` 128 MB on the wire, `MAX_PAYLOAD` 512 MB over
worker IPC) and it is exact.

**What it replaced, and why the replacement is not a weakening.** A March 2026
hardening pass added `MAX_TENSOR_ELEMENTS = 32 * 1024 * 1024`, and it was right
about the hazard: the count comes off the wire, so a twelve-byte message
declaring a billion elements reserves 4 GB before the first bounds check. But
an element count is not a memory bound — it is a bound on the WORK. A hidden
state is `positions × hidden_dim` elements, so 32 M is **exactly 8192 positions
at hidden 4096** and only 4096 at the 8192-wide hidden of a 70 B. Every prompt
past that was unroutable across nodes, on every model, for six months, with a
message (`Tensor too large: 43876352 elements`) that named no model, no shape
and no prompt. Reported from the field on v0.3.153 — a 32-layer 8 B split over
two nodes, an 11.2 k-token agent prompt, four identical failures (gotcha #451).
The element count varying with prompt length was the whole tell.

**The rule to carry.** When adding a limit to something a peer declares, ask
what the EXACT bound is before reaching for a round number — it is usually the
input you are already holding. A constant that happens to be large enough today
is a product limit nobody chose, and it will be discovered by a user rather than
by a test. And when a refusal is a hard wall, its message must name the shape it
refused, or the person who hits it cannot tell a policy from a bug.

**From the rules file (moved 2026-10-02):**

**`inference::tensor_util::bytes_to_tensor` bounds its allocation by the
PAYLOAD, and deliberately has no ceiling on the element count.** The declared
shape is compared against the bytes actually present — `num_elements * 4` for
f32, `quant::q8_0_byte_len_checked` for Q8_0 — before `Vec::with_capacity` is
reached. That caps the allocation at roughly one message the transport already
accepted (`MAX_ACTIVATION_SIZE` 128 MB on the wire, `MAX_PAYLOAD` 512 MB over
worker IPC) and it is exact.

→ `docs/invariants/scheduling.md`

## A model's geometry is learned in one place, and unknown must not be silent

**`SharedState::gguf_meta_for` is the only read of `gguf_meta`**, and it learns
the geometry from the local `gguf_header.bin` on a miss.
`the_model_geometry_is_read_through_one_accessor` in
`tests/repo_consistency.rs` fails the build on a bare `gguf_meta.get(`.

**Why.** The map was filled at startup, by the admin HuggingFace shard download
and by local manifest generation — and by nothing at all on the path a model
takes when its shards arrive from the swarm while the daemon runs. Its one
reader is `gather_candidates`, which uses it to charge a peer for what THIS
prompt's KV cache costs per layer (`max_hostable_layers`, the #447 fix), and
that bound treats an absent geometry as *charge nothing*. So the bound was inert
on precisely the case it was written for — a model being distributed for the
first time — and a warm 6 GB card was handed 28 layers of an 11.2 k-token prompt
on a release that already contained the fix (gotcha #451).

Three things a change must keep. The accessor reads only an EXISTING header
(one `exists()` on a miss); materialising a header out of `shard_000` copies
megabytes and belongs on the startup and shard-landing paths, which call
`ensure_gguf_header` first. `check_and_load_model` — the choke point every
shard landing funnels through — warms it, so the routing path does not normally
pay the parse. And **`None` still means unknown, never zero**: a coordinator
holding none of a model's shards genuinely cannot know its shape, and the
capacity bound must keep declining to judge rather than charging nothing while
pretending to.

**The general shape**: a guard whose input is "unknown → do not apply" is
worthless until you check that something fills that input on the path the guard
exists for. Grep for the writer, and check it runs where the reader runs.

**From the rules file (moved 2026-10-02):**

**`SharedState::gguf_meta_for` is the only read of `gguf_meta`**, and it learns
the geometry from the local `gguf_header.bin` on a miss.
`the_model_geometry_is_read_through_one_accessor` in
`tests/repo_consistency.rs` fails the build on a bare `gguf_meta.get(`.

⚠ **"Local" is the catch: a coordinator routing a model it holds no part of has
no geometry, so `max_hostable_layers` charged peers NOTHING for the prompt's KV
cache** — weights-only, and on the `WarmAmountUnknown` branch no bound at all.
That is gotcha #447's mechanism (a warm 6 GB card handed 24 layers of an
8,111-token prompt, dead in attention 22 s in with no standby), and the
second half of the 2026-09-21 field report.

**`SharedState::ensure_model_geometry` closes it, called from
`assemble_awaiting_dht` BEFORE the plan** — `assemble_pipeline_for` is
synchronous and this is a fetch. Guard:
`a_route_learns_the_model_geometry_before_it_prices_peer_memory`, because both
orderings compile and the wrong one is silent.

- **It adds no fetch that was not already happening.** Every distributed
  coordinator's `extract_model_cache` pulls the same header into the same
  directory, so geometry already self-healed after one request — **only the
  FIRST request per model was ever exposed.** This moves that fetch ahead of
  the plan that needed it.
- **Best effort, bounded by a TOTAL timeout** — the exception to § Timeouts,
  justified because `probe_gguf_file` retries on `NETWORK_RETRY_DELAYS`
  (~155 s), no router may wait that long, and the work has a known small size
  (6-9 MB, tokenizer-dominated). **Timing out costs nothing beyond the old
  behaviour.** A failure sets a cooldown: "HuggingFace has no such file" does
  not change between two requests a second apart.
- ⚠ **The admin `pipeline_plan` preview must NOT warm.** It passes
  `prompt_tokens: None`, so its KV term is `(0, 0)` whatever the geometry, and
  it fires once per visible model card on every shard-total change — warming
  there would put a HuggingFace fetch on a dashboard refresh.

→ `docs/invariants/scheduling.md`

## A stand-in may be SEVERAL nodes, and the segment count is then read live

**`scheduler::standby_cover_for(standbys, range, tried)` is the single answer to
"what could take this layer range over"** (2026-09-19, `docs/FUTURE_WORK.md`
#17). It returns one standby holding all of the range — always preferred, and
returned as a ONE-ELEMENT cover so the pre-existing path is unchanged down to
the node chosen — or a greedy tiling from the range's start, taking at each step
the part that reaches FURTHEST past the frontier. Fewest hops, because each hop
is a network round trip on the token path.

**Why it exists.** A stand-in had to hold the whole of a failed segment by
itself. On a swarm of many small holders that is often nobody, so a segment the
swarm could collectively have replaced had none at all and the reply ended —
report #028's residual, left open because item 18's shape 2 had to land first.

**The refusals are the substance.** A cover with a HOLE, or one that stops short
of the end, answers `None`. A partial tiling would run the reply through layers
nobody executed, and nothing downstream could detect it: the coordinator
receives a well-formed activation of the right shape either way. That is the
same class of silent wrongness `failover_can_restore_state` refuses a replay
for, and the reason the greedy loop returns `None` rather than its best effort.

**Restricted to the prompt pass, and not casually liftable.** Mid-reply a
stand-in must be replayed the segment's retained input history, and
`retained_activations` holds only what the COORDINATOR sent — i.e. the input to
the whole range. The second part of a composite is fed by the first part's
OUTPUT, which never passed through the coordinator and was never retained. There
is nothing to replay onto it, so lifting this needs a new retention scheme, not
a relaxed condition.

**The splice, and the hot-path rule it forces.** A composite must persist into
every LATER decode step, not just the forward that failed over — so the
assignment genuinely changes shape and `install_takeover` splices N segments in
at the failed index. (A side map was considered and does not work for exactly
this reason.) It splices only AFTER the first part has answered, so a cover that
cannot be reached leaves the assignment untouched and the caller tries the next
one; splice-then-unwind would leave a half-installed chain the first time an
unwind was missed.

`forward_through_segments_inner` therefore reads `self.assignment.segments.len()`
LIVE, in both the loop bound and `is_last`. It used to cache it once before the
loop, which was correct only because nothing spliced. With a splice a cached
count leaves the spliced tail unrun, and — the silent half — makes `is_last`
name a middle segment. **`is_last` decides which segment SAMPLES**, so an
off-by-one there ends the pipeline early and the reply is quietly not the
model's. Only the forward that failed over could ever see the stale value, since
the function re-enters per token; that is precisely the reading that survives
casual testing. Guards:
`the_pipelines_segment_count_is_never_cached_across_the_forward_loop` (verified
by re-introducing the cached binding in the real source) and
`the_segment_count_guard_catches_a_cached_length`.

`segments_without_standby` asks through the cover too, so a plan cannot report a
composite-backed segment as bare — gotcha #451's shape, a count contradicting
what failover then does with the same plan.

**Run live 2026-09-25 (`examples/split_rig.sh failover`), and the first run
found what the unit tests and the guard could not.** Four CPU nodes on
llama-3.2-3b: A holds part 0 and coordinates, B holds the rest, C all of B's
range but the last part, D the last part — so B's segment has no single
standby. B's worker is killed the moment its prompt pass starts.

1. **The takeover of a LAST segment returned its first part's output as the
   answer.** The guard pins the loop bound and `is_last`; all three callers of
   `failover_segment` returned BEFORE the loop re-read anything, on an
   `is_last`/`run_is_last` computed before the splice. C's hidden states for
   layers 3-21 came back as the pipeline's result, D never saw the prompt, and
   the next token failed on D with "no longer holds the conversation" — the
   #93 check turning a would-be wrong reply into a refusal, then the router's
   retry through B. **A guard on the loop does not cover an early return out of
   it.** `failover_segment` now returns `Takeover::{Finished, Continue}`, so
   the function that splices is the one that says whether the pipeline is
   done. Test:
   `a_failed_last_segment_taken_over_by_several_nodes_runs_every_part_before_answering`,
   red with the old meaning restored.
2. **That refusal cost 290 s, because it went to the wrong node** — see
   `docs/invariants/network.md` and gotcha #707: four of `layer_forward.rs`'s
   seven reply paths answered the previous hop of a chain.

After both fixes: the takeover is logged, the router does not retry, the prompt
pass runs through both parts in 4.4 s including D's cold load, decode continues
at ~130 ms a token, and the reply — scored against llama.cpp by
`examples/score_against_reference.py` — ranks exactly like a same-topology run
with no failover (109 of 120 tokens at the reference's rank 1 in each). A
broken cache state would not: `failover_kv_probe.rs` measured the right token's
probability at 0.005 for a stand-in missing half the context. **Byte-equality
with the control is the wrong test** — two greedy runs of one topology split at
the same near-tie (`docs/FUTURE_WORK.md` #106 carries that lead).

⚠ Still not run live: a composite in the MIDDLE of a pipeline (unit-tested by
`a_takeover_installs_one_segment_or_the_whole_cover_in_its_place`; the rig's
shape fails the last segment), and a mid-reply composite, which is not offered
by design.

**From the rules file (moved 2026-10-02):**

**`scheduler::standby_cover_for` is the single answer to "what could take this
layer range over"** — one standby holding all of it (always preferred, returned
as a one-element cover) or several that tile it between them. A cover with a
HOLE, or one short of the end, answers `None`: a partial tiling runs the reply
through layers nobody executed, which nothing downstream can detect. Ask through
it, not `standby_covers`, or a plan reports a composite-backed segment as bare.

**Offered only on the prompt pass.** Mid-reply a stand-in must be replayed the
segment's retained input history, and part 2's input is part 1's OUTPUT, which
never passed through the coordinator and was never retained. Lifting that needs
a retention scheme that does not exist.

**`forward_through_segments_inner` therefore reads `segments.len()` LIVE**, in
the loop bound and in `is_last`. A takeover splices one segment into several, so
a count cached before the loop leaves the spliced tail unrun and — worse
silently — makes `is_last` name a middle segment, and `is_last` decides WHICH
SEGMENT SAMPLES. `install_takeover` splices only AFTER the first part answers,
so an unreachable cover leaves the assignment untouched. Guard:
`the_pipelines_segment_count_is_never_cached_across_the_forward_loop`.

**Whether a failover FINISHED the pipeline is `failover_segment`'s answer**
(`Takeover::{Finished, Continue}`), never the caller's `is_last` — that was
computed before the splice. The three callers returned part 1's hidden states
as the answer whenever the LAST segment was taken over by several nodes: the
loop guard cannot see an early return out of the loop. Found by the first live
run (`split_rig.sh failover`, gotcha #706); test
`a_failed_last_segment_taken_over_by_several_nodes_runs_every_part_before_answering`.

→ `docs/invariants/scheduling.md`

## A standby is a capacity commitment, not just a coverage claim

`scheduler::standby_has_room(max_hostable_layers, already_committed,
segment_layers)` is asked of every standby candidate, beside
`standby_covers`. The two are the same pair of questions #452 and #454 each had
to separate: `standby_covers` asks whether a node HOLDS the range,
`standby_has_room` whether it could RUN it.

**Why the running total.** `find_standbys` picks one standby per segment and
sorts the LOCAL node first — deliberately, since a node holding everything is
the most reliable fallback there is. Each pick was weighed against nothing, so a
16 GB processor-only Mac mini holding 12 of a 48-layer 14B was named standby for
all four remote segments; three failed over to it in turn and its worker was
killed mid-reply (gotcha #464). The plan logged `standbys=4` and it had the
capacity to be one — what HA practice calls "HA capable on paper".

`primary_layer_commitments` seeds the tally from the plan's primaries and each
chosen standby adds to it, so the fourth segment's search sees what the first
three committed. This is **decide-time accounting**, the same thing Kubernetes'
scheduler does with assumed pods: capacity is decremented when an assignment is
DECIDED, not when it is bound. Ours needs no cache because a plan is built
synchronously in one pass.

Four things a change must keep.

- **Primary duty counts.** A failover is precisely when a node runs its own
  segment and the one it stood in for, at the same time.
- **Standbys are charged at FULL weight**, never discounted by the chance of
  being used: `charge_additional_segment` never gives a range back, so a
  worker charged for a failed-over segment holds it for its life.
- **Unknown never excludes** — `max_hostable_layers`'s own contract, and what
  keeps a mixed-version swarm routable during a rollout.
- **This cannot lose a usable standby.** One candidate is picked per segment and
  one that does not fit is refused at `charge_additional_segment` with a 503, so
  before this the request died. Where nothing fits there was never a standby and
  `segments_without_standby` now reports that honestly instead of counting a
  fiction.

Note what the tally does NOT duplicate: `max_hostable_layers` already nets off
`peer_vram_commitments`, but that is CROSS-request and deliberately excludes the
request being scheduled — so within one plan it is always zero. This is the
missing within-plan piece, and it is not double-counting for a warm peer either,
since a warm peer's advertised free memory excludes its resident weights but not
the KV the new segment will claim.

**Each node is charged in the unit of its own bound (2026-10-27, #354 (a)).**
`NodeCandidate::charge_in_bound` is what a range takes from `max_hostable_layers`,
read by both standby checks (the whole range and each part of a cover), by the
tally's commit, and by `primary_layer_commitments`, which seeds it. A peer's bound
is a TOTAL, so a range costs what it loads (`width_in_bound`, its ends' tables
included, #353). THIS node's bound is room to ADD (#95), so a range costs
`layers_charged` — nothing for a range its worker holds loaded — until its
conversation memory refused the prompt, when its bound is a total too (#263) and
it is charged the width. Before, every check weighed this node's room against the
range's width, and the tally was seeded with bare primary widths. A node with a
full card holding 0..13 loaded was never a standby for a peer's 0..13, though
running it adds nothing — the "prefer local" comment in `find_standbys` assumes it
can — and its own loaded primaries used up room they never took. The same seed
counted a peer's tail short of its output head: `a_peers_primary_is_committed_as_it_loads`
(a 70B tail, 73..80, committed 9 against a total of 10, so a 2-layer standby does
not fit), red with bare widths. `this_node_stands_in_for_a_range_it_holds_loaded`
(this node holding 0..13 loaded, room 7, primary on 13..20; a peer primary on
0..13): a standby for 0..13, red with width charging; its null control, the held
range cleared, is not. Both predate v0.3.255; neither was seen in a field log —
found by the v0.3.256 pre-release sweep. `layers_offered_at` (now `rooms_offered_at`) reads the same figure
the same way (d5302e77).

From the rules file (moved 2026-11-29):

- `scheduler::standby_has_room(max_hostable_layers, already_committed, segment_layers)` is asked of every standby candidate, beside `standby_covers`: `standby_covers` asks whether a node HOLDS the range, `standby_has_room` whether it could RUN it (#452, #454).

## A wait on a peer's first answer allows for its load, on every path

**Rule.** `pipeline::LoadAllowance` is the single answer to "may this peer
first have to load the model before it can answer?" — cold unless the peer
answered a forward of the model within `PEER_MODEL_WARM_TTL_SECS` (15 min),
worth `COLD_MODEL_LOAD_ALLOWANCE_SECS` (240 s) per cold machine. Every wait on a
peer's FIRST answer asks it: `SegmentBudget::for_forward` (a driven split's
forward), and `remote_generate::first_token_timeout`, which takes it as a
REQUIRED argument — the whole-model hand-off (one segment), a delegated split
(every remote segment, summed: a prompt pass reaches each in turn) and the HTTP
forward to a pool peer (`resolver::PeerTarget::load`, asked where the peer is
chosen). Outside tests a `LoadAllowance` can only be built by asking about
peers (`none()` is `#[cfg(test)]`), so no caller can pass a bare duration.
The allowance is added ON TOP of the prompt's cap, as on the segment path.

**And the prompt's cap gives way to a measured read (2026-11-12, #430).**
`first_token_timeout`'s third REQUIRED argument, `remote_generate::MeasuredRead`,
is `MeasuredRead::of_whole_model` for a whole hand-off — the peer's believed
prompt floor (`observed_whole_prompt_floor_ms_per_layer_token`) × the layers ×
the prompt's tokens — and `Unknown` for a led split and the HTTP forward, whose
shape no whole-model figure describes. Known, the wait is
`120 s + 2 × that`, past the 600 s cap up to `MEASURED_FIRST_TOKEN_MAX` (an
hour), never below the prompt-scaled allowance. The rig that produced the
floor: B on one logical CPU, a 1,702-token prompt, no first token in 600 s,
recorded at 16.02 ms a layer and token over TinyLlama's 22 layers (~600 s) —
the next such prompt waits ~1,320 s. A wait that still runs out is a censored
sample averaged into the floor (α 0.3), so each failure lengthens the next wait
~1.3×. On the rig (`~/rig430/rig_floor5.sh`, 2026-11-12): the next 1,978-token ask
went out `measured_read=AtLeast(593.7s)`, budget 1,307 s, and completed in 897 s
where the build before failed it at 600. Tests `a_peer_measured_to_read_slowly_is_waited_for_past_the_old_ceiling`
(red with the margin at 0), `a_fast_measurement_never_shortens_the_wait`,
`a_measured_wait_is_capped_at_an_hour`.

**"Answered" is any answer, however short (2026-11-12).** The warm mark
(`peer_model_warm_at`) was set only by a timing sample
(`record_peer_segment_latency`), and a whole hand-off's sample needs two
tokens. The floor's rig warmed its peer with "Say the single word: ready" — one
token, no sample — so the peer stayed cold: every later ask carried 240 s for a
load that never came (`cold_loads=1`), the long prompt's run-out was not timed
(a cold wait is not the peer's read), and the ask after it went out
`measured_read=Unknown` with the same 840 s (`~/rig430/floor5/out-1112c`). The
planner reads the same mark (`PeerResidency::WarmAmountUnknown`), so a one-token
reply also left its peer planned as cold. A whole hand-off's reply now marks the
model resident whatever its length, after its sample so a first sample is
judged as before (`remote_generate::note_a_whole_reply` →
`SharedState::note_peer_model_resident`, the mark's one writer; a truncated
reply too). Prior art: Ollama restarts a model's keep-alive when any request to
it finishes. Test `a_one_token_reply_marks_the_model_resident_on_its_peer`.

**What it replaced.** The 2026-08-01 fix (archive § "The three follow-ups",
1) gave the allowance to the segment path only, for "a CPU peer took ~120 s to
load an 8B model and was cut off by a flat 120 s deadline". The hand-off — the
path most single-model requests take — kept a flat `FIRST_TOKEN_TIMEOUT`
(120 s + 0.5 s per prompt token) whose comment still claimed it covered "model
load". On 2026-10-07 00:23 UTC (v0.3.229, live node): Qwen 3.5 9B handed whole
to an Apple M4 peer that had restarted six minutes earlier (its measured latency
10-30 s while it settled) gave no first token in 132 s, was penalised, and the
re-plan had no other holder of layers 13-24 → 503; asked again 47 s later it
answered in 2.7 s. One invariant, three paths, one of them fixed.

**The wait ends when the peer leaves.** A serving node aborts a hand-off the
moment its last connection to the requester closes (no route back for tokens —
`connections::handle_connection_closed`), but the requester waited out its whole
budget, which with the allowance is minutes. The first-token wait is taken in
`PEER_PRESENCE_CHECK` (5 s) slices against an absolute deadline
(`first_token_wait`): a slice that ends with the peer out of
`connected_node_ids` fails at once as `PeerUnresponsive` ("disconnected before
its first token"), barred from the retry like any silent peer. Only the
first-token wait does this: closing the token channel from the network manager
instead would have turned a mid-reply disconnect into a truncated reply
returned as a normal `stop` (the loop treats a closed channel after tokens as
the end of the stream).

**Being generous is cheap.** An unreachable peer is still failed by the 10 s
ACK fast-fail; a vanished one by the presence check. The allowance only extends
the wait on a peer that is connected and silent — a busy machine loading, which
is the case it exists for.

**Verify** with `examples/cold_load_test.sh <server> <client>` (two nodes in a
private network namespace; the server's load delayed by
`SWARMLLM_FAULT_LOAD_DELAY_SECS`). A client predating the fix must fail the
`load` arm at ~132 s and sit out the `leave` arm for ~132 s, or the run cannot
see the fix.

**Moved from `arch-scheduling.md` § "A wait on a peer's first answer allows for its load, on every path (2026-10-07)" (rules-file trim):** **Its third REQUIRED argument, `remote_generate::MeasuredRead`** (#430): a whole hand-off to a peer with a believed prompt floor (`MeasuredRead::of_whole_model`) waits `2 × floor × layers × tokens` past the 600 s cap, up to an hour, never less than the allowance; a led split and the HTTP forward pass `Unknown`. **"Warm" is set by ANY answer** — `SharedState::note_peer_model_resident` is the mark's one writer, called by every timing sample and by a whole hand-off's reply of any length (`note_a_whole_reply`): marked only by a sample, a one-token reply left its peer cold and its next long prompt untimed (2026-11-12). 

From the rules file (moved 2026-11-29):

- **`pipeline::LoadAllowance` is the single answer to "may this peer first have to load the model"**: REQUIRED in `remote_generate::first_token_timeout`, asked by `SegmentBudget::for_forward`; outside tests built only by asking (`for_peer` / `for_segments` / `for_run`).

**A chained run's wait counts every hop's load (2026-12-16, FUTURE_WORK #611).** `SegmentBudget::for_forward` takes
the run's onward hops as a REQUIRED argument (`&[]` for one peer's segment) and asks `LoadAllowance::for_run`: the
head as before, and on a PROMPT PASS each onward hop that has not served the model lately. Request `653a8982` (this
node's `node.log`, 06:26-06:27Z): a run here → TH (warm, measured) → Italy (`[35,64)`, growing its worker) was given
57 s, `timeout_basis="measured"` — the head's speed over 43 layers, no allowance for Italy — and timed out; re-run
unchained, Italy alone was given 600 s (`default+coldload`). Only a prompt pass is charged for the hops: a hop never
answers here, so the only thing that marks it warm is a chained prompt pass that came back (`forward_through_segments`
calls `note_peer_model_resident` for each hop beside the head's timing sample); a decode step or check follows the
prompt pass that loaded it, and charging each step 240 s a hop would hold a stopped chain's wait for minutes. The four
chained waits (`forward_through_segments`, `forward_verify_through_segments`, the stream's and the flow's far run) pass
their chain; every other caller passes `&[]`. Test `a_chained_prompt_pass_allows_for_each_hop_that_may_load`
(red-checked: fails with the hops' charge off). Prior art: gRPC sizes a call's deadline for every server it passes
through; `for_segments` already summed a hand-off's segments the same way (#129).

## A candidate that must first load the model is charged for it

**Rule.** `parallax::vertex_cost` adds `cold_load_ms` =
`NodeCandidate::cold_load_ms_per_layer` × `layers_it_would_add(range)`: the
layers of the range the candidate does not hold, at its own load speed. Charged
ONCE and never multiplied by `expected_attempts` (a retry finds the model
loaded). Every price goes through `vertex_cost` — the search's vertices,
`chain_cost_ms`, the local processor price `local_ms` and the hand-off gate's
`delegated_shape_cost_ms` — so all of them see it.

**The greedy fallback was the price that did not (2026-10-10, FUTURE_WORK #10).**
Its `estimated_cost_per_layer` priced latency, compute and load, and nothing for
reading layers in — and greedy is not a corner case: with
`parallax_partial_ranges` off the search uses whole ranges only, so every split
whose holders OVERLAP has no chain and falls back (16 of 16 plans in 8 rig
runs of A 0-21 / peers 3-28 on Llama-3.2-3B logged "parallax: no reachable
source→sink path").
With a spare holding the warm peer's parts (`split_rig.sh splitcache SPARE=1`),
turn 2 went to the spare in 3 of 3 runs: it advertised 4.92 tok/s (6.35 ms a
layer) against the warm peer's MEASURED 7.08, and nothing charged it the load.
The stored prompt was left behind and turn 2 took 58-61 s against ~7. The
formula is now `NodeCandidate::cold_load_ms(range)` for both routers; greedy's
figure is per token, so it divides by covered layers and by
`ASSUMED_FORWARD_PASSES`, the factor the search multiplies compute by — the same
proportion between the two terms. Test
`greedy_keeps_a_segment_on_the_warm_holder_over_a_cold_spare` (the rig's figures;
it picks the spare with the term zeroed). The same rig on the fix: turn 2 stayed
on the warm peer and resumed from token 2,240 in 3 of 3 runs, 5.6-8.0 s.

**One residency reading.** `gather_candidates` sets the per-layer figure from the
same `PeerResidency` it bounds memory with: published ranges decide which
layers are held (`layers_it_would_add` applies the loader's own rule — a range
that strictly contains a held one re-reads all of it); `WarmAmountUnknown`
(seen serving it, nothing published) is 0, as it is "every layer exempt" for
memory; a count with no ranges covering the whole model is 0. A pricing that
read residency differently from the bound would let them disagree about the
same layers.

**A request that explores is charged all but the first 10 s of each computer's load (2026-12-26, #767).**
`scheduler::load_a_trial_waives` sets `NodeCandidate::load_waived_ms`, and `cold_load_ms(range)` takes it off. Until then the
waiver was whole and sat on EVERY candidate, so a trial — every model's third split, `SplitRounds::prior_for_request` — chose
among plans as if no computer had anything to read. The tier table of 2026-12-25 (v0.3.360, one question at a time) shows two:

- Qwen3-30B-A3B: the second question ran on the four computers still loaded from the first, first word in 2.35 s. The third, 2 min 40 s
  later, went to three that had all 48 layers to read, 20, 3 and 25 of them (78, 5 and 64 s by their own figures, priced 0): first word in
  71.5 s.
- Qwen3.6 35B-A3B: the third was given to two computers as layers 0-27 and 27-40. The first held 15 of its 27 in four pieces and would have
  read all 27 again, the second held none of its 13. The one asked to lead refused after 48 s, the plan made next was waived the same way,
  and the reply ended "not enough memory in the swarm".

*Why a bound and not this node's load alone*: the load the waiver was built for is this node's share of a split read from its own disk
(~4 s, the 14B on Thailand's card, 2026-11-13), and the arm without the drafter needs ~21 of the 27B's layers (2026-12-17); both lie
under 10 s on a disk that reads a gigabyte a second. A far computer's short load is as good a trial. A node whose disk is slower keeps
the chain that is loaded, and that chain is then the one tried and measured. The bound is per run of layers: a peer with two runs in one
chain is waived twice. This computer's own run the search may join from pieces back to back, at no price for the join, so a waiver taken off
each piece grew with the cuts (24 layers of 1 s, cut at 8, 14 and 19: free): its waiver is spread over the layers it could run
(`a_trials_load_rate_here`; test `a_trials_waiver_here_does_not_grow_with_the_cuts`, review of 2026-12-26). *Prior art*: conservative bandits (Wu et al., ICML 2016)
explore only while the loss against the known default stays within a budget. A/B `SWARMLLM_EXPLORED_LOAD=free`. Test
`a_trial_is_never_sent_to_a_computer_with_minutes_to_read` (with the waiver whole, the long load is planned: its last line).

**The rate is measured, per node, by that node.** A worker times each load
inside `ensure_model_loaded` (not the process start or a card's first context —
FUTURE_WORK #212's reverted attempt recorded those) and reports
`WorkerMsg::ModelLoadTimed` (gated on `DAEMON_READS_LOAD_TIMING`, the IPC twin of a
feature bit); `process_pool::LoadRate` averages ms per GiB over loads of at
least 256 MiB; the health monitor advertises it as
`NodeCapability::model_load_ms_per_gib` (`#[serde(default)]`). Bytes are the
model's size × the share of layers loaded — the basis the planner prices on, so
the units cancel. ServerlessLLM (OSDI '24) schedules on each server's measured
loading speed for the same reason: it varies too much to assume. Measured from
this node's own log on 2026-10-07 (335 loads): ~1.3 s/GiB onto the card, ~4 s/GiB
onto the processor; the field's slow end is ~26 s/GiB (an 8B on a processor
peer, 2026-08-01) and over 25 s/GiB (a busy Mac just restarted, 2026-10-07).

**This node is charged too.** With only peers charged, a cold local route would
look free beside a cold peer — the direction #129 already erred in (a peer
predicted at 4.5 s took 46 s, loading included).

**Unknown is the prior, not zero.** `UNMEASURED_LOAD_MS_PER_GIB` (10 s/GiB) stands
in for a node that has reported no rate (an older build, or no load timed yet —
this node too, until its first). Zero would break the symmetry above as soon as
this node measures itself; the slowest figure ever seen would rule out every
cold peer on an older build. Like `UNKNOWN_COMPUTE_MS` it sits on the pessimistic
side of the measured spread, so an unknown never outranks a measured fast
loader (gotcha #734: know what stands in when the figure is missing).

**A measured rate outlives a restart (2026-10-15).** `LoadRate` lived in memory, so
every restart — and so every node at every release's auto-update — went back to
the prior and advertised nothing until its next load: "no load timed yet" was the
state of every node after every update, not a corner. Fitting #3's logged cost
terms on this node (2026-10-14, Qwen3-30B-A3B split with an Australian peer, our
node restarted before each rig arm) found the cold term the largest single error:
34 completed first requests at 0.52× their price, ~58 s charged for a local load
that took ~9-20 s. Now `daemon::state::load_rate` stores the rate (tree
`measured_here`, written on the health monitor's tick when it changed and once at
shutdown, beside #226's lifetime record) and `SharedState::new` seeds the average
from it (`LoadRate::seed` — never over a load already timed in this run); the
next timed load moves it as before. As TCP keeps a measured round trip for the
next connection (Linux `tcp_metrics`) instead of starting each from RFC 6298's
conservative 1 s. Tests: `a_restart_keeps_the_measured_load_rate` (red with the
restore off), `an_unchanged_rate_is_not_rewritten_and_a_newer_one_wins`,
`a_failed_write_is_retried`. Startup line: "This node loads a model at the speed
an earlier run measured…".
Every figure entering the average — a timed load or the stored seed — is bounded at
`LoadRate::MAX_MS_PER_GIB` (60 s/GiB, over twice the slowest load the fleet measured):
kept, one load the machine was suspended through priced and advertised this node's
cold loads for many loads after, now across restarts too (v0.3.239's pre-release
review). A stored figure past it is taken in bounded and written back so. Test
`an_absurd_rate_is_bounded_whether_stored_or_timed`.

**What a test must do.** A routing test that plans through `gather_candidates`
now sees real load charges: pin rates where the subject is something else
(`the_search_s_boomerang_says_what_privacy_costs` gives every node 1 ms/GiB —
at the prior, ~37 s of loading entered the plan without privacy too and the
privacy notice's ratio fell under its threshold, which is true of a first
request and not that test's subject).

From the rules file (moved 2026-11-29):

- **`NodeCandidate::cold_load_ms(range)`** (`cold_load_ms_per_layer` × `layers_it_would_add`) is the one formula — 0 on a request that explores (`YieldPrior::Explore`): `parallax::vertex_cost`'s `cold_load_ms` (once per request, never × `expected_attempts`) AND greedy's `estimated_cost_per_layer` (÷ covered ÷ `ASSUMED_FORWARD_PASSES`; #10).
- Rigs: `cold_load_test.sh … price`, `split_rig.sh splitcache` with `SPARE=1`.

**An exploration that chose no split gets no load free (2026-12-22, FUTURE_WORK #692).** The waiver exists so an
untried split may win once. It covered every candidate, so on such a request a whole hand-off was priced as if already
loaded. A fresh node holding Qwen2.5 14B whole (8 GB card), a 3060 in Australia holding it too, default settings, the
planner free to choose (`real_link.sh` `TAG=n1223u`, arm `flowall`): questions 1 to 3 split, `[0,21)` here and `[21,48)`
there, all 27 of those layers on its card, at 17.9-20.6 tok/s of prose and 35.2 of code. Question 4 explored: the hand-off
was priced 6,064 ms against the split's 8,003, its 5,801 ms of loading waived. It took 21,398 ms. The peer (v0.3.357)
had dropped its slice for `[0,48)` with 20 layers on its card, and the next six replies ran at 11.3-18.7 tok/s, the
last three whole there at 11.4-12.8. Now `PipelineScheduler::assemble_pipeline_for` plans such a request again with
`PromptPlan::exploring_nothing` (every load charged, no yield optimistic) when the first plan runs the whole model on
one computer (`runs_whole_on_one`), this node or a peer. Charging the loads alone would leave the splits at the best
yield they had just lost at (review). Two passes rather than a waiver on splits alone: with every route cold, a split whose load is free
against a whole run whose load is charged would be tried where it cannot win warm. A computer that already holds the
model whole has nothing to charge and still wins. Test `an_exploration_that_chose_no_split_does_not_get_its_load_free`;
A/B `SWARMLLM_EXPLORED_WHOLE=kept`.

**It counts the layers a load READS, not the ones it ADDS (2026-12-22, FUTURE_WORK #693).** The two part at a range wider
than the one a worker holds: `model_worker::ensure_model_loaded` drops the held range first, so its memory comes back, and
reads every layer of the wider one again. The charge used the memory count (`layers_added_by`), though this section's
"One residency reading" said otherwise. With #692 fixed, the same 14B split held for seven questions
(`real_link.sh` `TAG=n1223v1fix`: prose 19.4-20.5 tok/s, code 34.2-42.6) and lost the eighth: the 3060 holding `[17,48)`
was priced 1,289 ms to load for `[0,48)`, 17 layers at its rate, and won at 8,693 ms against 10,731. It took 17,878 ms, held 20
of 48 layers on its card after it, and the questions after ran at 10.6-14.5. Read whole, that load is 3,640 ms at the rate
it published then (5,726 at the one it published before its first load), and the hand-off 11,044. Now
`process_pool::layers_read_by`; `layers_added_by` stays the memory's count. Tests
`a_split_already_loaded_is_not_left_for_a_wider_copy_priced_by_what_it_lacks`, `layers_added_by_mirrors_what_the_worker_loads`;
A/B `SWARMLLM_WIDER_LOAD_PRICE=added`. Checked and left alone: a flow's rounds are its decode over its least answer, which
already holds this node's own pass (143 ms = 18 here + 21 there + the link), so the yield is not short of one.

**A computer that served one part is charged for the rest before it has said what it holds (2026-12-22, FUTURE_WORK #695).**
A peer names what it has loaded in its capability, up to ~30 s old. Between a reply and the next one a peer that ran
`[21,48)` for this node named nothing of the model, was "warm, amount unknown" (`PeerResidency::WarmAmountUnknown`), and
every range was free there. `real_link.sh` `TAG=n1223w1fix` (#692 and #693 fixed): 10 s after the session's first split
reply the whole 14B was priced at 5,010 ms, none of it loading, against the split's 9,181. The hand-off loaded all 48
layers (first word 2.4 s) and the peer's `[21,48)` was gone, so no later question found the split loaded. Now the end of a
reply notes the ranges each peer ran in it (`PipelineExecutor::note_what_each_peer_ran` → `SharedState::note_peer_ran`),
and `NodeCandidate::ran_for_us` stands in for `held_ranges` in `cold_load_ms` until the peer names the model itself. The
LOAD only: the memory bounds stay as generous as that residency makes them. No range on record = free, as before. Test
`a_cold_candidate_is_charged_its_own_load_and_a_warm_one_nothing`; A/B `SWARMLLM_WARM_LOAD_PRICE=free`. Prior art: SGLang's
cache-aware router keeps its own approximate record of what it SENT each worker and routes by that between reports.

**What the three are worth, measured.** One free-planner session a side on the real link (nine questions, 160 tokens):
with #692 and #693 on 63.6 s, with both off 58.5 s. NOT a speed-up: that evening Australia placed its whole copy with 43
of 48 layers on its card, and there a hand-off (prose 22-27 tok/s) is as good as the split (prose ~20, code 29-43). The
sessions that ended at 9-15 tok/s had its copy at 15-20 card layers, which was #694 (`docs/invariants/memory.md`), not a
price. The prices are right by the terms they charge; the slow sessions were the peer's placement.

**The rate behind it is sampled as what the loader READ over its own time**
(2026-12-17, gotcha #1322). `cold_load_ms_per_layer` is this node's
`LoadRate` (advertised as `model_load_ms_per_gib`) × a layer's bytes. The
worker used to sample its whole load step against the planner's basis — the
model's size × its layers' share — and a split's first segment broke both
halves of that: the step holds the block drafter's load (`attach_block_drafter`,
2,270 MB for the 27B's 2B drafter), and the share leaves out the token table the
range reads. The 27B's `[0,1)` read 1,216 MB in 997 ms (`DIAG: split load
timed`), the step ran 2,907 ms, the basis was 272 MB: a sample of 11 s a GiB
for a 0.84 s/GiB load, beside the 2B drafter's honest 0.79. Three restarts on
12-17 took the kept rate 829 → 3,035 → 4,134 → 4,718; this node's cold load for
the same plan was priced 13.5 s, then 49 s, then 67 s, the plain split it would
have loaded lost to the plan leaving the drafter room (whose own load is one
layer), and that plan's load inflated the rate again — a loop. Now
`split::take_last_shard_load` carries the shard loader's own pair
(`ShardReader::read_so_far`, the load's elapsed time) to
`model_worker::load_rate_sample`; a load no loader measured keeps the
planner's basis over the load alone, ended before a drafter attaches. A/B
`SWARMLLM_LOAD_RATE_BASIS=layers`; test
`a_load_is_sampled_as_the_bytes_the_loader_read_over_its_own_time` (fails with
it). A figure kept from before is averaged away by the next loads (EMA 0.3).
What a change must keep: a sample's bytes and time describe the SAME work.

## The units decide whether a forward is a prefill, not the byte count

**`inference::pipeline::local::PipelineExecutor::forward_is_prefill(activation_bytes, units)`**
is the single answer to "is this forward doing a prefill?", for the deadline
(`compute_segment_timeout`) and for the DIAG that reports it. `SegmentBudget`
carries the resolved verdict (`is_prefill()`) so the log cannot contradict the
budget it is describing.

**The work KIND decides first (2026-09-02, gotcha #434).** `work_kind_for
(sequence_num)` is authoritative — 0 is the prompt pass, everything later is a
single-token decode step — and a decode step is a decode step whatever it
carries. Segment 0 of a DECODE step is handed the sampled token as
`PromptBytes` (that is the unit the first segment takes), and while the units
alone decided, every decode step of a remote first segment was budgeted as a
PREFILL: 240 s for 16 layers, measured live against a silent peer with a
standby idle throughout, where the decode budget is 32 s. The decode
coefficient is per-layer and never reads the byte count, so a decode-kind
forward also uses the MEASURED basis regardless of units. The spec-verify
sites pass `WorkKind::Decode` with `PromptBytes` and rely on exactly this.

**Within the prompt pass, `ActivationUnits::PromptBytes` means prefill,
unconditionally.** Segment 0 of a non-pre-embedded pipeline is handed the
prompt itself; every later hop carries hidden states. A forward carrying the
prompt performs the whole prefill by construction, however short the prompt —
so the size test does not apply to it. Only `HiddenStates` may be classified
by size, because `PREFILL_ACTIVATION_THRESHOLD_BYTES` (100_000) is a
**hidden-state** scale: one token of hidden state is thousands of bytes, one
token of prompt is a few.

**Why it is a rule.** The units were already explicit, and already honoured on
the *measured* path — `for_forward` refuses to predict from the peer-speed
coefficient for `PromptBytes`, with a comment saying that feeding those into the
same average "would silently corrupt the estimate". It then fell through to a
fallback that made exactly that unit error: prompt bytes compared against the
hidden-state threshold answered "decode" for anything under ~100 KB of text
(~25k tokens), i.e. essentially every real prompt. The forward that does the
entire prefill got `DECODE_SECS_PER_LAYER = 2` rather than
`PREFILL_SECS_PER_LAYER = 15` — 32 s instead of 240 s at 16 layers. Measured on
the live swarm 2026-08-29 (gotcha #407): a 4728-token prompt, `activation_bytes
= 24045`, holder abandoned after 32 s of a job needing minutes; the standby
answered correctly and the request succeeded, so **nothing failed and nothing
alerted** — the whole cost was a wasted deadline inside a 176 s request.

The guard existed on the sophisticated path and was missing from the crude one
beneath it. When a value's units depend on which path produced it, every
consumer needs the units — the fallback included. A threshold is a comparison
against a scale, so it is a unit conversion wearing a constant's clothes.

**Do not re-derive the verdict at a call site**, and do not widen
`PREFILL_ACTIVATION_THRESHOLD_BYTES` to "cover" prompts: that would break the
`HiddenStates` classification it was chosen for. `SegmentBudget` remains
constructible only through `for_forward` for the same reason it always was.

## A peer's stated reason is the answer; do not substitute one of your own

Two helpers in `inference::pipeline` own what happens when a serving node
refuses a forward. Both exist because the correct handling was implemented on
the **verify** hops and missing on the **prefill** hops, in the same files, with
a comment on one of them explaining exactly why it mattered.

- **`peer_error_from_result`** — recovers the peer's failure from a completed
  `LayerResult`. A serving node reports why it refused in
  `finish_reason: NetworkFinishReason::Error(msg)`, and `LayerResult::error`
  leaves `token_ids` empty when it does, so a caller testing only
  `token_ids.is_empty()` throws the reason away. It is applied at the single
  choke point: `forward_through_segments` is now a thin wrapper over
  `forward_through_segments_inner`, because the inner function has SIX `Ok`
  return sites and checking each one is the mistake being fixed. The one path
  that does not go through it — `speculative.rs`'s prefill, which awaits
  `wait_for_result` directly — carries its own call and says so.
- **`failover_segment` LOOPS over standbys, and a standby's error is a failure
  of that standby, not the segment's output** (2026-09-02, gotcha #435). It
  used to return whatever the first standby sent; a refusal (out of memory, a
  missing shard) is an error `LayerResult` with EMPTY activations, and those
  were forwarded to the next segment, which failed them as `Tensor bytes too
  short` — an internal error blamed on a segment that was fine, seen live and
  independently reported by a tester the same day. Every node already tried is
  excluded from the standby search; exhaustion carries the last standby's
  stated reason (`exhausted_message`). Every consumer of a `LayerResult` must
  check `finish_reason` before using the payload.
- **`every_holder_would_refuse`** — asked BEFORE failing over. Deliberately
  narrow: only `Validation`, because that describes the REQUEST and every holder
  reproduces it identically. A missing shard or a dead worker says nothing about
  the next holder and must still fail over; narrowing this predicate too far
  would disable failover itself, which is why the negative control test lists
  five such errors by name.

**What was measured (2026-08-30, released v0.3.135).** One over-long prompt gave
three different answers depending on topology — `500 server_error` naming an
internal mechanism, `503 Segment failover exhausted` advising
`swarmllm get-model` for a prompt that is simply too long, and `400` after a
wasted round trip per peer — while the same prompt on a LOCAL model was always a
clean `400` naming the exact number of tokens to cut. Whose fault a mistake was
depended on which machine held the model: gotcha #304's shape, on a path #304's
fix did not reach. And because the class was flattened to `Inference`,
`failure_is_penalty_worthy` (which exempts `Validation`) docked the serving peer
for the caller's mistake. Gotcha #415.

**The rule to carry.** Before failing over, ask whether the next holder could
possibly answer differently — and never replace a reason you were given with one
you invented.

From the rules file (moved 2026-11-29):

- **`pipeline::peer_error_from_result`** recovers a refusing peer's stated reason from its `LayerResult` (`finish_reason`, not `token_ids.is_empty()`) at the `forward_through_segments` choke point; **`failover_segment` loops over standbys** and a standby's error is that standby's failure, never the segment's output (#435); **`every_holder_would_refuse`** (only `Validation`) is asked BEFORE failing over.

## `ModelProcessPool::serves_on_cpu` is the whole-model delegation precondition

(2026-09-02, gotcha #442) — "would this request run on our
processor": no usable card, told to use the processor, a build without
CUDA, or a card the model does not fit. It replaced
`is_cpu_bound_for_lack_of_vram` alone, whose doc read a node with NO card
as "working normally" — so a processor-only node holding every shard ran
the model itself with GPU peers idle on the same pool. Peer-side gates in
`delegation_target` are unchanged. The case it could not reach — a model no
single peer's card holds — is the priced comparison below.

## A node holding every layer that would run the model on its processor lets the priced search compete with its fast path

(2026-09-03, gotcha #444).
`assemble_pipeline_for` answers `serves_on_cpu` ONCE (a lazy `OnceCell`,
since it prices the model against the graphics budget and reads the header
for a model with no worker) and threads it into `gather_candidates`, which
prices the LOCAL candidate by the device the request would USE: processor
speed from measured bandwidth, the processor prefill prior, and — on a node
that has a card — no `observed_latency_ms_per_layer`, because that figure
is per node and was measured on whatever the card served for someone else.
When no whole-model peer qualifies (`delegation_target` → `None`),
`pipeline_may_beat_local` skips the fast path and `route_shortest_path`
runs; `pipeline_may_replace_processor_route` then keeps the request home
for an all-local chain or one whose remote segments include a peer priced
at `UNKNOWN_COMPUTE_MS` — **a route this node can price is never given up
for one it cannot**. Greedy never makes this call (nothing to compare), and
a parallax error falls back to the fast path, not greedy. The decision line
logs `local_processor_cost_ms` and `pipeline_cost_ms` (`parallax::
chain_cost_ms`) so the choice can be checked from a log.
**A split is priced as a split (2026-10-08, FUTURE_WORK #129's last residual).** "The device the
request would use" was read as one device: a model too big for the card was priced at the
processor's speed although the loader runs part of it on the card. A token's time is the sum
of its layers' times, each on its own device (llama.cpp's partial offload, `-ngl`, behaves the
same), so `split_tokens_per_sec` blends the two speeds harmonically by the card's share of the
layers — `ModelProcessPool::card_share_for_planning`: the resident worker's own split, else the
one a fresh worker would make. `PipelineScheduler::local_speed_off_the_card` is the one answer,
read by the local candidate here AND by the hand-off gate's baseline (`delegation_target`'s
`local_cpu_tokens_per_sec`), so a peer is not judged against a slower "here" than the search
uses. The prompt pass keeps the processor's prior (`has_gpu` false) — conservative for the
card's share of the prompt. Tests `a_split_is_priced_by_the_share_of_its_layers_on_each_device`,
`a_local_model_the_loader_splits_is_priced_with_the_cards_share` (red with the processor figure).
**Checked on a `--features cuda` build run as the live node** (`~/swarmllm-129b/verify129{c,d}.sh`,
safety kit, 0 driver events, Windows up 20 h, 7-8 peers on .230 including an RTX 3060 and an RTX 4050):
Qwen2.5-14B, whole here, which the loader runs as 22 of its 48 layers on the 8 GB card. The release
priced this node at the processor's 4.55 tok/s (7B reference; `local_processor_cost_ms=106500`), the
new build at 6.95 / 6.34 (98650 / 100075). Both stayed local: no peer had room for the 48 layers
(the 3060 offered 7, then 42). Forced local, warm: 80 tokens in 19.3-19.8 s, ~4.0 tok/s — against
~3.0 predicted from the processor figure and ~4.6 from the blend. Once the split worker was
RESIDENT, the release priced it at the card's whole 56 tok/s (`serves_on_cpu` reads "card" for a
worker holding card memory); `gather_candidates` now treats any split (`card_share_for_planning`)
as off the card, and the new build priced the warm requests at 6.34 too (test: the `&|| false` arm of
`a_local_model_the_loader_splits_is_priced_with_the_cards_share`, red with that half off;
`a_resident_split_worker_reports_its_card_share_to_the_planner`).
**A range that runs partly on a card is priced per device, and a card's machine memory is offered
too (2026-10-25).** The blend above is right for a WHOLE model; for a segment it is wrong twice.
Llama-3.3-70B Q4_K_M (80 layers, ~40 GB) with this PC holding layers 0-16 on a 6.6 GB card budget:
the local candidate read `has_gpu=false`, est 7.1-7.4 (the blend, ~8 of 80 layers on the card),
`max_hostable_layers` 8-12 (the card alone) and `fresh_run_layers=None` (the only split offered was
the whole model's, whose ~32 GB processor share never fits 16 GB), so the Mac mini in Italy (est
15.4, 241 ms) was planned layers 0-13. And no card machine could offer its RAM at all:
`memory_for_model_layers_mb` is the card's free memory, so the RTX 3060 in Australia (12 GB card,
`max_ram_mb = 24000`) advertised 2 layers, the `PeersAtCeiling` rung gave it 60, its spawn went to
the processor (card full) and refused 30,432 MB against 24,000. llama.cpp's RPC backend spreads a
model's weights and cache over EVERY device, card and processor, local and remote, in proportion to
free memory (`--tensor-split` over `ggml-rpc` devices) — a card machine's RAM is part of what it can
give a split. Three changes:
(1) a card node states **`NodeCapability::machine_room_beside_card_mb`**
(`vram::node_machine_room_beside_card_mb`: the RAM budget less what its pool committed, under the
live headroom — the figure its spawn's RAM admission weighs; `SWARMLLM_HYBRID_OFFLOAD=0` states
none) and `processor_tokens_per_sec_7b`, read only through `NodeCapability::processor_beside_card`;
`gather_candidates` adds `layers_beside_card` (room ÷ margin ÷ (processor-side weights + prompt KV
per layer)) to the card's bound, its face value and its published room, still under
`clamp_to_ceiling`, and records the card's part as `NodeCandidate::card_layers`. An older card node
states nothing and is planned exactly as before.
(2) **`NodeCandidate::layers_by_device`** puts a range's first `card_layers` on the card — the
loader's order (`split::hybrid`: `offset < gpu_layers`) — and the rest at
`processor_tokens_per_sec`: decode by `prior_ms_per_layer_over` (`parallax::DecodePrice::Prior`,
greedy and `vertex_cost` alike), the prompt by `prefill_ms_per_layer` at each device's speed-up. A
MEASURED decode figure is still taken as it is — and since 2026-11-11 its PROMPT reads at the same
per-device ratio (`parallax::prompt_speedup_over`, one formula for both branches, #430 (a)). Divided
by the card's 40 whenever the machine had one, Qwen3.8-27B handed whole to a computer running 25 of
its 64 layers on the card (processor 5.74 tok/s) and measured at 200 ms a token was priced 20.8 s for
a 4,110-token prompt; it read for ten minutes and the first-token wait ran out (plan line, 2026-11-08
01:01Z, `predicted_terms=…/prompt:20760`). Reading the processor's 39 layers at 4.5× priced it ~170 s
until 2026-12-23; § "A prompt beside a card is priced as the card reads it" (#707) is what holds now,
and a computer that reads slower than its class is held up by its own timing (`observed_prompt_rate`,
the hand-off's floor, #430). Test `a_measured_figure_prices_a_prompt_per_device`. The local candidate is `has_gpu` at the card's speed with
`card_layers = on_card` wherever the loader splits; `local_speed_off_the_card` keeps the blend for
the hand-off gate, which compares whole models.
(3) **`fresh_run_layers_for_planning` offers a SEGMENT card+processor run** where the whole model's
processor share does not fit: the widest run whose machine charge (`machine_charge` over that
run's `partial_gpu_layers` split) the RAM admission takes (`machine_would_take`), weighed at BOTH
ends of the model — the width is placed wherever this node holds layers, and the ends cost most:
the first carries the token table and what the loader keeps in the machine whatever the device
(#296), the last the output head, on the card, which pushes layers onto the processor (#342) —
found by bisection; offered only where it is wider than the card alone. A run wholly on the card
is still weighed for what the loader keeps in the machine.
Tests: `the_processor_beside_a_card_is_offered_only_by_a_card_node_that_states_it` (types),
`a_card_node_offers_its_processors_room_beside_the_card`,
`a_range_split_across_card_and_processor_is_priced_per_device` (the control, priced at the blend,
routes to the farther peer), `a_model_too_big_for_the_card_and_the_machine_is_offered_as_a_segment`
(its control, with RAM for the whole processor share, offers all 80).
**A warm peer's card layers are the ones its card runs (2026-10-27, #361).** (1) above recorded
the card's part as the card's bound, and for a peer with layers loaded that bound counts every
resident layer (`max_hostable_layers`' `PeerResidency::Layers` arm: resident + what the free
memory adds) — so a peer running a model across card and processor read as running all of it on
the card. The 02:08Z 10-27 candidate line: the RTX 3060 in Australia (12 GB card) holding
`[(23,80)]`, 57 layers of the 70B at ~0.53 GB each, read `card_layers=Some(59)`; others read 66,
70 and 76 over the day. Its card holds about 20. Where the prior priced it (no measurement by this
node, no published timing of its own), those 37 processor layers were priced at the card's speed.
The same blind spot was on this node's side: `card_share_for_planning` read the SPAWN's split, so
a range grown later — on the card alone, or split itself (#265) — never counted. Now ONE count:
**`WorkerHandle::layers_on_card`**, range by range as each was placed (`RangeCharge::split`: the
spawn's split for its own range and for one placed "as the spawn said", the growth's for a split
growth, none for a card-only growth), read by `card_share_for_planning` and published as
`ResidentModelLayers::card_layers` (`#[serde(default)]`, JSON gossip, no feature bit — the type's
rule). The planner bounds a warm peer's card by `PeerResidency::Layers(card_layers)` — the KV of
its processor layers is in system memory too — and every peer's card by its whole memory over the
layer's weights, which is all an older peer's announcement allows (24 for that card). What a peer
may be GIVEN is unchanged; only the speed its layers are priced at. Still a count, not a
placement: a range starting mid-way through what it holds is priced as if its first
`card_layers` were on the card — until 2026-11-15, for a run a held copy serves without a load
(§ "A slice of a loaded copy runs where the copy's layers are"). Petals prices a span from each server's measured throughput,
not a device split (research changed nothing here; our analogue is the peer's own timing floor,
`decode_us_per_layer`, which already outranks this prior). Tests:
`a_warm_peers_card_layers_are_the_ones_its_card_runs` (scheduler),
`a_workers_card_layers_count_every_range_as_it_was_placed` (pool).
**A machine's back-to-back segments share its card (2026-10-29).** The count above was applied
per RANGE, and the search cuts a run wherever any candidate's range begins or ends — under prompt
privacy, which is on by default for a model a node holds whole, at every split point
(`partial = parallax_partial_ranges || encrypted`). Each piece then had the whole card to itself.
The live node, Qwen2.5-14B held whole, its card taking 23 of 48 layers, a 22-token prompt
(15:00Z): the gate logged `local_processor_cost_ms=29572` for the run priced whole against
`pipeline_cost_ms=17548` for the all-local chain the search returned — three local pieces cut at
other holders' boundaries, ~45 of the 48 layers priced at the card's speed, 11 s of compute that
does not exist. That chain undercut every split priced between 17.5 and 29.5 s and the request
stayed here ("the cheapest route the search found is entirely local"). Back-to-back segments on
one machine are ONE range to its loader (`PipelineScheduler::merge_contiguous`), which fills the
card from that range's first layer; the search already held such a run to its memory bound as the
merged range (`local_fits`), but priced it per piece. Now **`parallax::layers_ahead_in_run`** —
the width of the same machine's run before a segment — is passed to `vertex_cost_as` (`ahead`,
REQUIRED) and on to `layers_by_device`, by the search's DP (`run_width`, re-pricing only a vertex
that continues a run on a machine with `card_layers`) and by `chain_cost_terms` alike, so a chain is
chosen at the price it is logged at. A PEER's run after another machine's segment starts afresh: a
later run grows the worker on the card (`local_fits`), so this is not a per-machine total. THIS node's
does not since 2026-12-19: one worker holds every run a chain gives it, so its later run is priced on
the card its earlier runs left (`earlier_runs_here`, their widths, in the DP's `here_width`, in
`chain_cost_terms` and in `flow_yield_holds_for`) — the model's two ends on one fresh worker
(`ends_here_together`, § above) made a second run here common. A/B `SWARMLLM_ENDS_HERE_TOGETHER=0`. Greedy never
gives one machine two consecutive segments (its bound or its range ends the step) and passes 0.
Research: llama.cpp's `--tensor-split` and Petals' block choice place a contiguous span per
device or server and never price a span twice; nothing to borrow beyond "price what is loaded".
Test `back_to_back_segments_on_one_machine_share_its_card`: the cut run equals the whole run, and a
split across a 50 ms peer's card priced between the two is taken.
**And a machine's whole run in pieces is its whole-model vertex, never a split (2026-11-14).** The
card was priced alike, but the ROUNDS were not: each piece is a segment of a split, charged
`forward_passes ÷ split_tokens_per_round` (`NodeCandidate::rounds_entered`, #3 (d)), while the
whole-model vertex is charged every pass. Real link `TAG=readme286c`, "Start and finish on this
computer", request `cac17054` (14B, this node's card 25 of 48, the near yield 1.30 from the
drafter's prior): the search returned two segments, both here, `pipeline_cost_ms=17533` against
`local_processor_cost_ms=22438` for the same run whole (17533 ≈ 22438 × 1/1.30 plus the unscaled
prompt); `merge_contiguous` made it one segment, it ran here at 5.3 tok/s, and the route through
Australia — the reason the setting exists — was never weighed against an honest price. The
all-local chain also hid itself: two segments skip the "cheapest split it passed over" line, which
is logged only beside a one-segment choice. Now the forward DP refuses, on every pass, the step
that would make a chain ONE machine from layer 0 to the last (`run_width` of the path = its end,
and the step ends the model) wherever that machine has a whole-model vertex in the pass
(`runs_whole_as_one_vertex`) — the j4 guard of `cheapest_split` generalised. Without such a vertex
(a machine offering the model only as ranges back to back) the pieces stay its one way to run it.
Prior art: Petals' `_build_inference_graph` models staying on a server as within-server edges with
no hand-off cost and merges the path, so a route never holds two adjacent spans of one peer.
Test `one_machines_whole_run_is_never_priced_as_pieces_of_a_split`: the pieces undercut the route
through the peer, which undercuts the run whole, and the route through the peer is planned; with
the peer slow the plan is this node's one segment, under prompt privacy and without.
**Why this is not `cbbed678` again**: that pass priced local layers at a
constant 10,000 — a penalty, not a price — so the search could not see the
LAN split that was best and sent a request abroad. Here the local figure is
the same measured one every peer advertises about itself, and every remote
hop is still charged per token, so a short prompt with only distant cards
stays home (pinned by `a_short_prompt_stays_on_the_processor_when_the_
cards_are_far_away`, whose near-peer arm proves the route exists).
**Under prompt privacy the router adds split points 1 and N−1 when the
local node holds the whole model.** Privacy is auto-on for a node holding
both ends, so the tester's shape is a boomerang across SEVERAL peers —
local(0,1), card, card, local(N−1,N) — and `route_shortest_path` only cut
ranges at shard boundaries, of which a node holding everything has none in
the interior. Added only for that topology, so every other encrypted route
is exactly what it was. Test it from `assemble_pipeline_for`, not from the
router: the first cut passed the router's tests and stayed local end to
end for exactly this reason.

**A resident card/processor split is not "fits the card" for the fast path either (2026-11-13).**
The 10-08 fix above made `gather_candidates` PRICE a resident split off the card, but the gate
before it still asked `serves_on_cpu`, whose `would_fit_on_gpu` answered `Some(true)` for any worker
holding card memory (`holds_gpu_memory`) — and a card/processor split is charged to the card. So a
node with the 14B resident as 25 of its 48 layers on this 8 GB card and 23 on the processor took
the full-coverage fast path (`local_runs_on_processor=false`) and ran it here at 11.4-15.3 tok/s
under "Start and finish on this computer", the split over the 3060 in Australia never priced
(`real_link.sh` arms `dsdwall`, 2026-11-13; that split streams 27-31 on code there) — while the same
node with nothing resident priced both. `whole_model_on_card` now requires every layer held AND
none of them on the processor (`!short_of_the_card`, the question `runs_whole_on_the_card` asks);
anything else falls through to the estimate, which counts what the model's own worker holds as
reusable (`fits_in_budget`). One answer whatever is resident. The ROOM this node is weighed for is
not this question: `planning_on_card` asks a live worker's `holds_gpu_memory` itself (growth has no
processor rung, gotcha #806) — read through `would_fit_on_gpu`, a 70B worker filling the card with
layers 0-13 was weighed on the processor and offered 13 more layers
(`an_idle_workers_own_memory_is_the_fresh_runs`, red until it did). Prior art: Ollama reuses a loaded
runner only when it was loaded for what the request needs (`server/sched.go`, `needsReload`);
llama.cpp's `-ngl` partial offload IS the "does not fit" case. Test: the fourth case of
`a_worker_holding_a_segment_has_not_paid_for_the_whole_model` (red with the `short_of_the_card`
half off). What a change must keep: "charged to the card" and "on the card" are different facts.

**And the layers it holds on the card are priced on the card** (2026-11-13, the real link,
`real_link_j1drafter`). With that verdict "processor" for a worker holding only a segment, the
local candidate is priced off the card (`local_on_processor`), and per device only where
`ModelProcessPool::card_share_for_planning` names a share — which it did only for a worker with
some of its OWN layers on the processor. After the first explored split ran `[24..48)` on this
8 GB card, every later plan read this node as `has_gpu=false card_layers=None`, 6.4 tok/s, the
layers its card held priced at the processor's speed (its whole run 61.7 s for 160 tokens against
the hand-off's 10.7) — so no split here could win again, whatever the exploration measured. A
worker holding PART of a model the card cannot hold whole, all of it on the card, now reports
`(its card layers, the model's layers)`: the card's layers on the card, the rest of a run here on
the processor — what a peer is told of such a worker (`ResidentModelLayers::card_layers` ←
`layers_on_card`), so this node prices itself as its peers price it. Prior art: llama.cpp's partial
offload costs each layer on the device that holds it. Test:
`a_worker_holding_part_of_a_model_too_big_for_the_card_reports_the_cards_layers` (red with the case
off; controls: a model the card holds whole, and a worker holding every layer).

**And the layers it can still grow by on the card** (2026-11-13, FUTURE_WORK #3 (j11), real link
`TAG=j10`). "The rest of a run here on the processor" was wrong for a run the worker GROWS into: a
live worker grows on the device its spawn charged (gotcha #806), and this node's bound
(`max_hostable_layers_for_planning`, for a running card worker the card's room alone) never offers
it more. So the first split's shape decided every later one: arm 2's first split put `[44..48)`
here, and every later plan read `card_layers=Some(4)` (then 8, holding `[0..4)` too) beside
`max_hostable_layers=Some(26)` (then 22), priced everything past those layers at the processor's
5.4, and gave the far computer 40-44 of 48 layers — one of those splits ran prose at 2.4 tok/s.
`card_share_for_planning` now reports `(held card layers + the card's room, the model's layers)`,
capped at the model's: every layer a plan may give it within its bound is priced on the card. A
run wider than the bound is a fresh card/processor split replacing an idle worker
(`fresh_run_layers`), whose card share is near that figure — a few layers optimistic for the whole
run at most, against up to 26 pessimistic before. The room is `local_layers_leaving` on the card
with no guest: a live worker's fixed terms are paid, so the requester is never read there. Prior
art: Ollama places a runner by the layers that WOULD fit the card's free memory (`llm/memory.go`
`EstimateGPULayers`), never by an earlier placement. Test: the same one, asserting the share is the
held layers plus the bound (red with the room left out).

## A computer short of its card shares the rest

**Rule (2026-11-13, FUTURE_WORK #3 (j1)).** Where this node holds every layer of a model, the
search competes with its own run (`pipeline_may_beat_local`: that run would be short of the card),
and its card runs some but not all of the model's layers (the local candidate's `card_layers`),
`assemble_pipeline_for` lets the search cut ranges (`shares_what_its_card_cannot_hold`) — and the
search cuts where every candidate's card stops (`route_over`: `a + card_layers` and
`b − card_layers` for each available range, tried after the shard and memory cuts and only within
`MAX_SUBRANGE_VERTICES`).

**What it replaced.** Partial ranges are off by default outside the boomerang
(`InferenceConfig::parallax_partial_ranges`, #180's 12.0 s against 10.2 s, measured when a hop was
charged once per segment). So a node and a peer that BOTH held the 14B whole offered `[0..48)`
each, and the plan was this node's card/processor run or the whole hand-off. The split that runs
our card's layers here and the rest on the peer's card — measured at 34.0-37.5 tok/s on code and
15.5-17.1 on prose (`flowhalf`, RTX 3060 in Australia, ~140 ms, 2026-11-13), against 17-20 handed
over and 13-15 here — was not a route the search could see. The exploration built beside it
(`YieldPrior::Explore`) fired on that link ("priced OPTIMISTICALLY") and could change nothing:
every explored request compared the same two whole routes. And on the afternoon the 3060 slowed
to 5.4 tok/s, every request of two arms still went to it.

**Why the card's cut.** A card/processor machine is priced per device (`layers_by_device`: the
first `card_layers` of a run on the card). The cuts on offer were shard ends and memory bounds — 17
and 31 for that 14B, whose card runs 22 — so its cheapest share carried 9 processor layers at ~8.5
ms each where the peer's card runs one at ~0.9. In the test fixture (12 of 32 on the card, a
memory bound at 15) this node was handed 15 without the cut and exactly 12 with it.

**Prior art.** llama.cpp spreads a model's layers over every card it can reach — RPC servers
included (`--split-mode layer`, ggml-rpc) — before it offloads any to the processor; Petals routes
a client over sub-spans of servers' blocks priced by round trip and per-block compute
(`sequence_manager.py`); exo partitions layers across devices by memory.

**What a change must keep.** Partial ranges stay off for a node with no card, a node whose card
holds the whole model, and every plan this node does not compete in — #180's A/B decides those.
The card's cuts never displace the cuts that keep a route possible. A peer holding the whole model
loaded serves its part from that copy where it advertises `features::SERVES_SLICES` (#449, v0.3.285);
an older one loads it again and is charged its cold load, which an explored request leaves out once.

**Two things it needs beside it, each found on the real link (`real_link_j1drafter`, 2026-11-13).**
(1) The drafter's room: a plan that may cut this node's range is planned first with the drafter left
room on the card (`plans_room_for_the_drafter`, § "A split leaves room for the model that guesses
for it") — the whole-model guard there had kept the room off for a node holding every layer. (2) The
drafter's placement as a fact: `drafter_on_card` reads the drafter's LIVE worker
(`runs_whole_on_the_card`), and on a cold start no read-ahead had spawned it (it waits for the
target's own segments, as a guest), so the first split read `false` with the drafter loading onto
the card a moment later (`model-worker: Model loaded … device=Cuda`, 0.85 s after the prompt pass)
and streamed where its tree could have flowed. `dsd` now has the drafter read the prompt once the
first token is out and before the shape is chosen (`EngineDrafter::read_up_to_the_last`, everything
but the last token — the state a read-ahead leaves; A/B `SWARMLLM_DRAFTER_READ_FIRST=0`). The first
round would have paid the same read. The same false negative was logged on 2026-10-23's
`flowmech` ("each start's first request streamed … its drafter not yet on the card").

**A third time, for this node's OWN layers (2026-11-23).** A Qwen 3.5 reply asks whether it may flow
before its prompt pass (`dsd_flow::recurrent_flow_may_start`): outside a flow it guesses nothing,
so the answer is taken before any token. Nothing is loaded then on a node's first split request
after a start (`model metadata loaded (subprocess will load on first inference)` 0.2 s before), so
the live reading said "not on a card" and the reply ran the n-gram loop at ~7 tok/s against the
flow's 14-28 — in every arm of nine 9B ↔ AU sittings (11-22 → 11-23; the warm-ups absorbed it
until rf9b15's arm 1 measured it, prose 7.51). The round trip was NOT the cause: the PEX sent on
each connection had timed every peer (116-410 ms) a second before the request. With no worker,
**`ModelProcessPool::runs_whole_on_the_card_for_a_plan`** weighs the spawn the plan leads to as the
planner weighed this node — `planning_on_card` and no wider than `max_hostable_layers_for_planning`
— a live worker still answering for itself (test
`a_plans_layers_with_no_worker_yet_run_on_the_card_where_the_planner_gave_the_card_room`). A
refusal now logs which condition refused (`DSD: a recurrent model's tree may not flow`, `why`).
Prior art: Ollama places by the layers that WOULD fit before its runner loads (`llm/memory.go`
`EstimateGPULayers`).

**A fourth time, for a SLICE of this node's worker (2026-11-27, #508).** A live worker answered for
itself as a whole: short of the card, no flow. A head whose worker was spawned for `[0, 26)` across
card and processor (21 on the card) and then planned `[0, 16)` — the card's layers, served as a slice
(#449) — ran streamed checks for every reply after (t507 arm 1, 14B to AU: prose 13-18 and code 35-36
tok/s against the flow's 20-26 and 48-49). The worker keeps what it holds while it serves a slice
(`promotion_keeps_what_it_holds`), so nothing undid it. `runs_whole_on_the_card_for_a_plan` now takes
the plan's RANGES and a live worker answers for those (`worker_runs_ranges_on_the_card`): each inside a
range it holds and clear of that range's processor run where the loader put it (`processor_layers_of`).
*Must keep*: a range reaching the processor run, a processor placement, experts in system memory over
the range, or a range the worker does not hold answers no.

**Measured** (real link, three arms alternating on/off/on, 160-token replies, the 3060 slower and
noisier than that morning — its fixed-route flow read code 11.0-23.1): with it on the explored
requests split, peer-first (`[0..24)` on the 3060's whole copy, served with no load, + `[24..48)`
here), code 24.1 and 16.5 tok/s; with it off nothing split (code 11.0-17.0, prose 9.7-12.8). Those
splits streamed (`drafter_on_card=false`, before (2)), and they were peer-first: a tail here flows
only past 300 ms, so the shape that flows on that link is here-first — FUTURE_WORK #3 (j5).

Tests: `a_card_short_of_the_whole_model_shares_the_rest_with_a_peers_card` — red with the predicate
off (the whole hand-off) and red with the card's cuts off (15 layers here, 3 of them on the
processor); `a_split_offered_beside_a_short_card_leaves_the_drafter_room`;
`a_cold_starts_prompt_read_leaves_round_one_only_the_first_reply_token` (red reading the whole
sequence: the first round would have nothing to read).

## A slice of a loaded copy runs where the copy's layers are

**A copy is counted by the card layers it HAS (2026-12-22, FUTURE_WORK #681).** The copy's placement
below was counted from the candidate's `card_layers`, which for a peer is what its card runs PLUS
what the card's free room would take (#361) — right for layers still to load, wrong for loaded ones,
which stay where they were put. Australia's RTX 3060 held `[21..64)` of Qwen3.8-27B with 35 layers on
its card and room for ten more beside them, so the copy read as 45 of 43: all on the card. The range
was priced at 39 ms a check and took 71-101 (15:28Z; `NodeCapability::resident_layers`), and
`runs_all_on_card` credited the plan with a flow's yield. Now each range says its own count
(`ResidentLayerRange::card_layers`, from `RangeCharge::layers_on_card`; additive), read through
`ResidentModelLayers::card_layers_of` — an older peer's sum shared by width, rounded down, so a range
is never all on the card while its node says some layer is not — onto `HeldRange::card_layers`. A copy
with NO layer on the card keeps the room's count, because its next request may move it there
(`worker_should_return_to_gpu`); a run no copy covers is a load and keeps it too. Prior art: llama.cpp
fixes each layer's device at load (`dev_layer[il]`) and every later use reads it. Tests
`a_loaded_copy_is_priced_by_the_card_layers_it_has`,
`a_ranges_card_layers_are_its_own_word_or_its_share_of_the_models`. A/B `SWARMLLM_COPY_CARD_COUNT=room`.

**Rule (2026-11-15, FUTURE_WORK #3 (j15)).** `NodeCandidate::layers_by_device` prices a run that a
held copy serves without a load (`HeldRange::covers_without_a_load`: the copy itself, or a run
inside one whose holder serves slices, #449) at that COPY's placement: the loader filled the card
from the copy's first layer, a slice is a view of those weights on the devices they were loaded
to (`split::view::view_of` takes the copy's `layer_devices[from..to]`), so only the part of the run
inside the copy's first `card_layers` is on the card. A fresh load keeps the loader's order from
the run's start, `ahead` as before. A/B `SWARMLLM_SLICE_PLACEMENT=start`.

**What it replaced.** The count above, applied from the RANGE's start whatever was loaded. The
direction of 2026-11-15 (user: the cards across computers before one computer's card and
processor) asked whether this card could take the processor share of a 27B the Australian RTX
3060 runs whole. `real_link27d.sh TAG=c2h1115b` (v0.3.291 both ends, Qwen3.8-27B Q4_K_M, arms
alternating hand/c2h/c2h/hand, 160 tokens, the live node stopped): handed whole to AU, code 5.58
and 5.67, prose 5.20 and 5.29 tok/s; `[0..15)` + `[63..64)` + the file's guess head on this card
and `[15..63)` on AU, code 3.10 and 3.06, prose 2.37 and 2.68 — the head keeping 2.25-3.3 tokens a
round. AU served `[15..63)` from its resident `[0..64)`, whose card holds the first ~26-30 layers:
~11-15 of the slice ran on its card and ~33-37 on its processor, about the hand-off's processor
work, plus the link and a processor check of ~3 rows each round. Priced from the slice's start, it
read 26 card layers.

**What it decided.** A rule letting the search cut ranges because a PEER holding the whole model
runs part of it on its processor (#3 (j1)'s local rule, for every holder) was written, measured
against by the run above and not built: with the peer's copy loaded, a cut only moves a slice of
it and the processor share stays. Loaded card-first it still lost: with nothing resident on AU
(`TAG=c2hfresh1115`), AU loaded `[15..63)` fresh (~26 card, ~22 processor layers) and the split ran
code 3.88/3.89, prose 3.17/3.41 tok/s against the hand-off's 6.16/5.69 in the same run. A
card/processor peer's whole run stays the 27B's best route until the cards in reach hold the
model.

**Prior art.** llama.cpp fixes each layer's device at load (`llama_model::impl::dev_layer[il]`,
`load_tensors`) and every later use of a layer reads that entry; Helix (arXiv 2406.01566) prices a
node's span by where each layer sits.

Test: `a_slice_of_a_loaded_copy_is_priced_where_the_copys_layers_are` (red counted from the
slice's start: `[15..63)` read `(26, 22)`).

## This node's whole run is priced from what it delivered

**Rule (2026-11-13, FUTURE_WORK #3 (j3)).** Every finished request passes
`SharedState::publish_request_trace`; where it ended Ok on route `Local` with one local segment over
every layer of the model and at least two tokens, `note_own_whole_run` records its time a token
after the first (the trace's `tpot_ms`) over those layers, under this node's own id, as
`WorkKind::Delegated` — the unit and slot a whole hand-off's reply prices a peer in
(`remote_generate::note_a_whole_reply`). The local candidate reads it as its
`observed_delegated_ms_per_layer`, and `parallax::vertex_cost_as` prices this node's whole-model
vertex (`own_whole_run`: local, every layer, driven from here) from it as it prices a peer's
hand-off. A segment here is priced from its own timings, as before.

**What it replaced.** That vertex was priced from the static device priors at one pass a token:
the 14B's 22 card and 26 processor layers at ~4.2-4.65 tok/s. A whole run here was never timed for
the planner (a card node's local samples are dropped where the request runs on its processor), and
it runs 11-15 tok/s with its drafter guessing. On 2026-11-13 10:09Z the RTX 3060 in Australia
slowed to 5.4 tok/s and all twelve requests of two arms still went to it at 5.27-5.38 — its measured
26-33 s beside this node's priced 28.8-30.0 s, where a run here would have taken ~11-15 s.

**The prompt is not priced from it.** The delivered figure is a token's time with the drafter's
guesses folded in; a prompt derived from it (`prefill_ms_per_layer`'s decode fallback) would be
priced at a fraction of its read — 14.2 s against 55.6 s in the test fixture. So the vertex's
prompt keeps the decode figure it had before (`prompt_decode_price`: the local segments' timing,
or the prior).

**Prior art.** Petals prices a server's own blocks from a synthetic benchmark run at startup and
cached on disk per model, device and dtype (`server/throughput.py`, `get_server_throughput`,
`throughput_v5.json`), never re-measured from real requests. A synthetic pass a token is the very
figure this corrects — a real reply here runs with its drafter — so the figure comes from real
replies.

**Known limits.** No figure exists until this node has run the model whole twice (the first sample
is the load's, dropped as cold by `ModelSpeed::observe`), and it lapses 10 minutes after the last
(`RANKING_STALE_AFTER`, shared with every figure of the model's `ModelSpeed`). A node that always
hands the model over never measures it — the cold start's prior still prices one pass a token.

**What a change must keep.** The figure is first-hand (never gossiped: `ranking_for_gossip` reads
the ranking figure, which `Delegated` never writes), read only for the whole-model vertex, and the
prompt priced apart from it. Tests: `a_whole_reply_generated_here_prices_this_nodes_own_whole_run`
(red with the recording off), `this_nodes_whole_run_is_priced_from_what_it_delivered_and_its_prompt_as_before`
(red with the vertex reading it off — 16,000 against 4,096 ms — and red with the prompt guard off).

## A peer's capacity for a prompt is weights PLUS that prompt's KV cache

(2026-09-03 evening, gotcha #447 follow-up). `scheduler::max_hostable_layers`
takes `prompt_kv_bytes_per_layer` — `kv_bytes_per_position_per_layer(gguf_meta,
on_gpu) × prompt_tokens`, the same arithmetic the worker charges at admission,
mirror included for a GQA model on a card — on top of the weights for a cold
peer and ALONE for a warm one (since #281 (4) through the header's per-layer
layout, a windowed layer at its window where the peer advertises
`features::KV_WINDOW_SLIDES` — `docs/invariants/inference.md` § "A windowed layer
is charged as its window"). A warm peer used to be uncapped ("it has already
paid for the weights"), which is true and was the whole story until the prompt
was 8,000 tokens: the #447 card was warm. Unknown prompt or geometry → 0, and
unknown never excludes. **The peer's own admission is the backstop**:
`model_worker::handle_forward` now runs `ensure_room_for_prompt` for the prompt
pass (`sequence_num == 0`, the work kind of #434) of a SEGMENT too, so an
over-committed peer refuses at token 0 with the 503 the coordinator fails over
from, instead of dying in attention 22 s in. A new admission check on the
`Generate` path has to be asked whether the segment path got it too.

## A peer's range is weighed as what it loads, its ends' tables included (2026-10-26, field report #039, #353)

**What it replaced.** Every bound a coordinator holds a peer to is a count of
the model's layers at the file's AVERAGE: `max_hostable_layers` and the
published room divide by `weight_bytes_per_layer` (the file over its layers),
the ceiling by `segment_cost_curve`'s slope, which keeps the tables "in its
weights, spread evenly" (#342's residual). That is exact for a whole model —
`delegation_target` and the whole-model disqualifier were always right — and
wrong for a part: a range ending the model loads the whole output head, one
starting it the whole token table, a middle one neither. Llama 3.3 70B Q4_K_M:
506.8 MB a layer on average, an 822 MB head (`output.weight` + norm), a 564 MB
token table. A Proxmox peer whose ceiling (its RAM cap at the reduced-hours
level, 4096 MB) held 7 average layers was planned 73-80 by a tester's node and
refused it up front: "needs about 4387 MB but this node's budget allows 4096
MB". The up-front question (#345/#349) caught it and the re-plan found 75-80
four seconds later, so the reply ran — the cost was a refusal and a re-plan on
every cold request, and a refusal that read as a failure in the tester's log.

**How others do it.** llama.cpp prices its output layer as a unit of its own,
always whole on the last device (`common/fit.cpp`: "the last device has the
output layer, which cannot be a partial layer"; `src/llama-model.cpp` counts
it as one layer more than the model's, `max_offloadable_layers = n_layer + 1`),
and measures each device's memory rather than averaging. Petals keeps the
embeddings and the head on the client, so its servers' blocks are uniform.

**The rule.** `process_pool::RangeWeights` (one per PEER candidate, built from
the header only) gives `excess_layers(range, held)`: what loading the range
really adds — `bytes_added_by`, the byte twin of `layers_added_by` over
`ModelWeights` (the loader's own `segment_tensor` classification, one walk of
the table; `segment_weights` now reads it too) — less `layers × average`, over
one layer's price (average + this prompt's KV). About +1.4 layers for a 70B
tail, +0.5 for its first range, −0.03 a layer in its middle, 0 for the whole
model. It enters the ONE charge the search compares with a bound
(`NodeCandidate::capacity_charge`), and `width_in_bound` (rounded up, beside the
ranges the peer holds — see the second correction below) every reader of a TOTAL: parallax's capacity split points (a tail's point
moves in by its head, or the range that fits is not even a vertex), greedy's
run end (`furthest_end_in_bound`), both standby checks,
`plan_exceeds_offered_memory`; `record_peer_commitments` books the real bytes.
Auto-manage's chain planner weighs each run the same way
(`near_chain::Planner::reach`, the ceiling's slope as the price). This node is
untouched: its loader prices its own ranges (#342). A peer counted warm
without naming its ranges keeps the average — its bound divides by the KV
alone, and nothing says which layers it paid for.

**Measured** (unit, the 70B's shape — 80 × 500 MB, 564 + 822 MB tables; a
peer of 76 average layers beside a faster one holding 70-80 at 7): planned
73-80 at the average, 75-80 weighed; with 73 a declared boundary and the
charge removed, 73-80 again (`a_range_ending_the_model_is_weighed_with_its_output_head`
goes red). Chain: a machine at 7 is planned 73-80 unweighed, every run within
its machine's ceiling weighed (`a_chains_runs_are_weighed_with_the_tables_at_the_models_ends`).

**What a change must keep.** A new reader of a peer's bound weighs a range by
`capacity_charge` (a bound on NEW layers) or `width_in_bound` (a total), never
by its width; a new bound stays in average layers or changes `RangeWeights`'
average with it. A/B `SWARMLLM_PEER_RANGE_WEIGHTS=average` (`ModelWeights::for_planning`).
**Still at the average**: carrying's max-flow count and the ceilings' sum a
chain is judged carriable by (a layer and a half of slack in a count that only
decides whether to plan).

⚠ **Corrected 2026-10-26.** This section first said a refusal's
`layers_that_fit` stayed at the average "on the cautious side". It was not
cautious: that count is of REAL layers, and once the charge was weighed a peer
that said 45 light layers would load was given 47 heavier ones under it — the
v0.3.255 field check failed on exactly that. § "A peer's count of what fits is
weighed in its own unit" below.

⚠ **Corrected 2026-10-26, second** (pre-release sweep of v0.3.256, code reading).
`width_in_bound` was first written cold-shaped — `excess_layers(range, &[])`, as if
the peer held nothing. A cold peer's total is `usable / full_price`, so that was
right for it; a WARM peer's is `resident + extra` (`PeerResidency::Layers`), each
loaded layer counted as ONE with its tables already paid. A peer holding 73-80 of
the 70B with no room to spare was charged 9 of its 7 for the tail it had loaded:
no standby from it (`find_standbys`), its plan read as past its offer
(`plan_exceeds_offered_memory` — a later refusal then reported `SwarmShortOfMemory`,
"retrying cannot help", for `HoldersDeclined`), greedy's run cut at 79, and
parallax's first-pass points cut inside a held range. `RangeWeights::width_in_bound`
now takes the held ranges as a REQUIRED argument: the candidate passes its own
(`NodeCandidate::held_ranges`, from the same `ResidentModelLayers` report as
`resident`), the chain planner `&[]` (a ceiling is cold). Test
`a_range_a_peer_has_loaded_costs_its_width_in_its_total` (red with `&[]`: 9, false,
true, 79 for 7, true, false, 80).

⚠ **Corrected 2026-12-16 — this node's ranges are weighed too (#376).** The rule
above said "This node is untouched: its loader prices its own ranges (#342)". The
loader does price them, but only AFTER the plan is made, and this node's room is a
count of AVERAGE layers like a peer's (`max_local_hostable_layers` divides by
`segment_cost_curve`'s slope, which keeps the tables spread evenly, `head_bytes = 0`).
Field read (this node's `node.log`, request `88b8516a`, 06:22:53Z): Australia's
worker died mid-prompt, and the re-plan (on the first rung, `parallax routing selected
chain`) gave this node Qwen3.8-27B's layer 63 beside the 0-21 it held, on room for 2.
Its loader refused ("1 layers 63..64 … need about 1405 MB more than this node has
left") 58 s later, after Thailand had loaded its own part for 57 s, and the request
failed. `NodeCandidate::range_weights` is now built for this node too, in ITS unit:
the layer price is the cost curve's slope (`ModelProcessPool::layer_price_for_planning`,
on the device its room is weighed on), the average `weight_bytes_per_layer` on that
device; `charge_in_bound`'s local arm adds `excess_layers` beside the held ranges and
rounds up. A first range on a card is not charged its token table (the table a split's
first segment keeps in system memory is host-resident, #507). Tests
`this_nodes_candidate_weighs_a_range_ending_the_model_with_its_head` (gather: a tail
of 2 charged 4, a middle 2 charged 2) and
`this_nodes_range_ending_the_model_is_weighed_with_its_output_head` (plan: at the
average the tail 78-80 is this node's on room for 2; weighed, no route on that rung).
A/B `SWARMLLM_LOCAL_RANGE_WEIGHTS=average`. The relaxed rungs still run after it — the
peers at their ceilings first, this node's bound released last, its loader then the
judge as before.

⚠ **Recurred 2026-12-18 by a second path — the chain's local TOTAL.** The same plan
(`[0,21)` held + `[63,64)`, this node's room 3, `end_excess_layers=4.13`) was made on the
first rung twice in the #574 field A/B, and the loader refused it as before ("1405 MB
more than this node has left"); the re-plan then met the first attempt's caches on
Australia, and one ask answered 503 after 11 s. #376 weighed the tail in the VERTEX filter
(`capacity_charge`), but this node's `fresh_run_layers` (54: one run a fresh worker would
split) lets a vertex past that filter, and a chain giving this node two runs is held to
its room in layers ADDED by `route_over`'s `local_added` — bare `layers_charged`, 1 for
the tail. Both of `local_added`'s checks (the search's running total and the summed check
after reconstruction) and the drafter-room choice's `charged_here` now take
`charge_in_bound`, the one weighing. Test
`a_second_local_run_ending_the_model_is_weighed_with_its_output_head` (the fixture above
with a fresh run of 60: red with `layers_charged`, a route handing this node `(0,20)` and
the tail).

From the rules file (moved 2026-11-29):

- **`process_pool::RangeWeights::excess_layers`** puts the output head with the model's end and the token table with its start, in `NodeCandidate::capacity_charge`, `width_in_bound` (split points, greedy, both standby checks via `charge_in_bound`, `plan_exceeds_offered_memory` — beside the ranges the peer HOLDS, a REQUIRED argument; only a cold ceiling passes `&[]`), the booking, and `near_chain::Planner::reach`.

## Each rung cuts its split points at the bound it applies (2026-10-26, #350)

**What it replaced.** `route_over` adds a capacity split point where each
candidate's prefix or suffix stops fitting (report #029). It cut them at
`max_hostable_layers` — the FIRST rung's figure — on every rung, so a rung that
relaxes a peer to its ceiling held the peer to a bound no split point marked:
it could accept the range that filled the ceiling and never propose it.
Request `c2cde5c3` (2026-10-25, live node, Llama 3.3 70B), the re-plan after
two up-front refusals: this node's worker held 0-13 with the card full (room
for 0 new layers); AU held 13-73, at most 44 layers (its refusal), current
figure 40; Proxmox 28-80, 6; the Mac 0-24, 27-59, 61-62, 63-80, ceiling 23.
A route existed at `PeersAtCeiling` — 0-13 here, AU 13-57, Proxmox 57-63,
Mac 63-80 — but AU's point was 53 (13 + 40), the 13-57 vertex did not exist,
both that rung and `LocalUnbounded`'s retry after this node's loader refused
0-28 found "no reachable source→sink path", greedy found none either, and the
request failed. (FUTURE_WORK's entry said the worker held 0-19; the
candidate log reads `held_ranges=[(0, 13)]`.)

**The rule.** `route_over` asks the vertex filter's own cap (`vertex_cap`:
this node's loader answer under `binds_local`, a peer's `CapacityBound::peer_cap`)
against its own charge (`capacity_charge`) and adds the furthest prefix and
suffix that fit as points, BESIDE the first rung's (still valid, and a narrower
neighbour may need them). For this node that also cuts by what a range ADDS
beside what its worker holds, so a range can reach past the held layers by
exactly its room. Where the two sets together are past `MAX_SUBRANGE_VERTICES`,
this rung's alone are tried before the declared boundaries. Test:
`a_pass_holding_a_peer_to_its_ceiling_can_cut_its_range_there`, the request's
four candidates, red before the change with the live log's error.

## A peer's count of what fits is weighed in its own unit (2026-10-26)

**What it replaced.** A peer refusing a request up front (#252 (b), #345)
says how many layers fit, and the re-plan held its ceiling to that count. Two
counts reach that one figure: the widest run from the first asked layer whose
weights would LOAD (`peer_load_refusal`, by bisection over real layers), and
the share of the asked layers whose CACHES fit (`model_worker::layers_that_fit`,
every layer costing the prompt the same). Both were read as a bare number of
average layers — right while every bound charged a range its width, wrong once
#353 weighed a range as what it loads, the same day. The v0.3.255 field check
(live node, 07:37-07:43Z, three novel prompts to Llama 3.3 70B over TH/TH/AU/IT):
the AU node refused [16..66) — 25,312 MB — saying 45 would load, which were
[16..61), 21,585 MB of the model's lighter layers (460-484 MB). The re-plan
gave it [28..75): 47 layers of 484 MB, 22,740 MB, weighed 44.86 average layers
at the file's 506.9 — under 45. AU refused again ("needs about 24012 MB …
allows 24000 MB") and all three requests failed `HoldersDeclined`. Read off
the model's header (`gguf_weights.py` over `gguf_header.bin`: layers
460.1-518.9 MB, head 822.0, table 563.6).

**How others do it.** llama.cpp's `common/fit.cpp` never converts: it measures
each device's memory for the exact layers it would place, per layer. Here the
asked node did measure the exact run; the coordinator lost it by keeping only
its length. A count is a measurement of a SPECIFIC run, and stays one.

**The rule.** The answer says which count it is —
`PromptAdmissionVerdict::Refused::counted` (`swarmllm_types::LayersCounted`:
`Loading`, `Caches`, `Unsaid` from a node that predates it; a `#[serde(default)]`
JSON field an older coordinator ignores, pinned both ways by
`a_refusals_count_kind_crosses_between_old_and_new_nodes`) — and the
coordinator keeps it whole with the start it was counted from
(`daemon::state::PeerPromptFit`, every verdict per start and kind, the fewest
layers each). `gather_candidates` weighs each in its own unit: `Loading` →
`RangeWeights::ceiling_of_a_fit` (the charge of THAT run beside what the peer
holds, rounded down, so anything admitted weighs no more than what loaded);
`Caches` → the bare count, with the candidate never charging a range below its
width (`NodeCandidate::prompt_fit_counts_caches`, in `capacity_charge` and
`width_in_bound`: a lighter range's weights buy its caches no room); `Unsaid` →
both. The tightest verdict holds. Without a header the bare count is used, as
before #353.

**Measured** (unit, the 70B's real per-layer sizes): the fit [16..61) is held to
42; [28..75) (44.9) is out where 45 admitted it; every range the bound admits
weighs at most the 21,492 MB that loaded (an exhaustive sweep of all 3,240
ranges); a 5-layer tail with its head is 6
(`a_fit_counted_in_real_layers_is_held_to_the_charge_of_that_run`). Through
`gather_candidates` on an uneven 32-layer model: a `Loading` 18 from layer 8 →
15, with the null control that 18 admits the heavier [12..30); `Caches` 18
refuses 19 light layers the weights alone would admit; `Unsaid` both
(`a_peers_count_of_what_fits_is_weighed_in_its_own_unit`).

**End to end** (2026-10-26, `examples/split_rig.sh peerload`, dev build of
`25d94f53`, Llama-3.2-3B on the processor; A holds layers 0-21, B 12-28 and
TinyLlama whole; B starts a 600-token TinyLlama reply after A has held its room
for 40 s, then A is asked). At `RAM_B=1700`: A priced B from its idle room
(`max_hostable_layers=Some(14)`) and asked it for [21..28); B refused before the
pass ("needs about 1205 MB … budget allows 1700 MB and 980 MB is already in
use", `layers_that_fit=5`); A logged `counted_from=21 counted=Loading`, re-priced
B at 4 (`ceiling_of_a_fit`: five middle layers, under the 7 + head the range
needs), asked it nothing more, and answered `HoldersDeclined` in 2.3 s — B is
busy, so "try again" is the right advice. `RAM_B=1450`: fit 2, re-priced 11 → 1,
the same shape. The .255 field check failed on exactly this path, AU refusing
twice. With A holding everything but B's last part, no narrower route exists,
so this rig checks the refusal and the hold, not a narrower reply; at 2,200 MB
and above, B's busy room still took [21..28) and answered.

**What a change must keep.** A number a peer measured is kept with what it was
measured OVER. When a bound's unit changes, every figure compared with it is
re-read in the new unit — the refusal count was the one #353's sweep of readers
missed, because it entered as a ceiling, not as a reader (gotcha #970). A new
`LayersCounted` variant would make an older coordinator fail to decode the whole
answer (read as "go ahead"): gate it on a feature bit.

**The figure it was reported with.** The refusal read "room for about 67 of
its 80 layers" — `SwarmShortOfMemory`, "retrying cannot help" — because
`layers_offered_at` counted this node at its figure, which is room to ADD
(`layers_it_would_add`), not a total; 67 is exactly layers 13-80. It now adds
the layers this node's worker holds (`this_nodes_offer_counts_the_layers_its_worker_holds`).

## An idle worker's own memory is the fresh run's, and its own request does not pin it (2026-10-26, #350)

**What it replaced.** In request `c2cde5c3` (§ "Each rung cuts its split points
at the bound it applies") this node offered 0 layers beyond the [0..13) its 70B
worker held. The entry blamed an idle Gemma-2-2B on the card that the bound did
not count; **that was wrong**: node.log shows Gemma reclaimed for the 70B at
15:56:19 ("Freeing graphics memory from an idle model … reclaimed_mb=2367"). At
16:29 the card held only the 70B's worker — 10 of its 13 layers, filling the
6,009 MB budget — so the card bound, what a RUNNING worker can add (gotcha #806),
was rightly 0. Two other things failed, and a third check came back clean:

1. **The fresh run counted the worker's own memory as taken.** The run a fresh
   worker would take in its place — what `grow_worker` makes of a range the
   worker cannot grow into, once `a_fresh_spawn_fits_in_place_of_the_worker`
   says it loads there — was weighed against the card less every charge, the
   worker's own included. A card/processor split always fills the card, so an
   idle split worker never had a run on offer: `fresh_run_layers=None` on the
   request's FIRST plan (16:29:41), with the worker idle since ~16:15. The run
   now gets the worker's own `vram_reserved_mb` and `ram_reserved_mb` back, as
   the retirement gate does. Ollama re-places a runner the same way: one that
   needs a reload is unloaded before free GPU memory is read for its new
   placement (`server/sched.go`: `needsReload`, then `updateFreeSpace`).
2. **The request's own up-front admission pinned the worker.** Attempt 1 planned
   the held [0..13) here; `admit_prompt` admitted it and marked the worker in
   use for the request (`note_conversation`). The re-plan put [0..28) here
   (`LocalUnbounded`), the growth was refused, and the retirement answered
   `Keep` — the worker was "in use", by this same request: "28 layers 0..28 …
   need about 14644 MB more than this node has left (its worker is already
   holding 6236 MB)". The admission's verdict was about caches the forward was
   going to throw away. `admit_prompt` now skips a worker its forward will
   replace (`forward_replaces_the_worker`: not held, not grown beside what it
   holds, nothing using it, and loading in its place), as it skips a model with
   no worker. A worker in use by an earlier attempt of the same request is still
   kept: the planner then offers no fresh run (it asks `in_use` too), so no plan
   needs the retirement. Ollama never lets a request pin a runner it needs
   reloaded: a request takes its reference (`refCount++`) only when it is handed
   a LOADED runner — `useLoadedRunner`, or `load`'s goroutine after
   `WaitUntilRunning` — and the `needsReload` branch skips both, so the runner's
   count holds only OTHER requests when it is expired (`server/sched.go`,
   `processPending`, read 2026-10-26).
3. **`planning_on_card` was not a cause** (checked, 2026-10-26): it was
   suspected of weighing the 70B in system memory, but `would_fit_on_gpu`
   answers "fits" for a model whose worker holds card memory, so it read "the
   card". A test written on that theory passed with its fix switched off and
   was dropped.

The field confirms the size: the user unloaded the 70B at 16:31 and the next
spawn took 28 layers, 10 on the card, reclaiming an idle drafter's 2,290 MB of
system memory.

**Tests** (`process_pool`, the field's shape: an 80-layer 40 GB model, a 6,000 MB
card, the worker's 10 layers filling it, nothing using it):
`an_idle_workers_own_memory_is_the_fresh_runs` (the card bound stays 0; the run
offered is the one with no worker, wider than the worker holds, admitted by the
retirement's gate; none once the worker is in use, #93) and
`an_up_front_admission_leaves_alone_a_worker_its_forward_will_replace` (nothing
sent, the worker not marked used; controls: the held range, and the worker in
use). Each was red with its own fix switched off.

The load of a run that replaces an idle worker was priced by the layers it ADDS until 2026-12-22, for this node and
every peer; it mattered (#693, "A candidate that must first load the model is charged for it").

## `inference::scheduler::delegation_target`

(2026-08-18) — the single decision
to hand a WHOLE model to a peer rather than run it on this node's CPU. Fires only
when `ModelProcessPool::is_cpu_bound_for_lack_of_vram` says we have a working GPU
this model does not fit, and only for a peer that holds every layer, is directly
reachable within `DELEGATE_MAX_LATENCY_MS`, is trusted at least as much as an
ordinary peer, and advertises GPU room with margin.
**It returns a peer or nothing, and never falls through to the routing search.**
That is the whole difference from the version reverted in `cbbed678`: that one
priced a full local node at 10,000/layer and let the DP decide, which made local
layers unusable, priced out the good split (some layers here, rest on a peer 5 ms
away) and picked a node in another country. Both outcomes here are a single
segment. Do NOT reintroduce a penalty term — it distorts every other route.
**Prompt privacy changes the SHAPE, it does not disqualify the peer.** With privacy
off the peer gets the whole model. With privacy on, `boomerang_assignment` keeps
layer 0 and the final layer local — the embedding and the sampling, which is what
the guarantee actually is — and gives the peer everything between, as encrypted
activations. While `encrypted_pipeline_auto` was on by default (2026-07-27 to
2026-11-09) for any model whose ends this node holds, that was the COMMON path: treating privacy
as a veto stranded the default configuration on its CPU for no privacy gain.
**The boomerang is constructed, not searched, for the same reason.** Asked to route
it, the general search answers "all of it locally" — that satisfies the encrypted
constraint at zero network cost and nothing in its cost model knows this node is
about to fall back to its CPU. Verified 2026-08-18: merely standing the fast path
aside produced `segments=1 node=<local> layer_start=0 layer_end=28`. Teaching the
search that local compute is expensive here is what `cbbed678` did, and it
distorted every other route.
Three things made it inert until it was run on real machines, all now fixed and
all worth knowing before touching this: gotcha #329 (`would_fit_on_gpu` said yes
for a model resident on the CPU), #330 (every node gossips zero free VRAM), #331
(the latency bound was calibrated against network intuition, not against what
`peer_registry.latency_ms` actually measures).

## `inference::router::distributed_exec::failure_is_penalty_worthy`

(R146) — gates `penalty_serve_failure` on (a) the assignment actually
having had a remote segment and (b) the error not being locally
attributable. Any new automatic credit or reputation penalty MUST route
through an equivalent attribution check. `ServiceUnavailable` means
"THIS server can't serve" and `Internal` means our own bug — neither can
ever justify charging a peer.

## Trust is paid for work that was checked, and the check runs whenever the payment would

**Rule:** `.claude/rules/arch-scheduling.md` § "Trust is paid for work that was
checked, and the check runs whenever the payment would".

### What it replaced

`router/distributed_exec.rs` credited `TrustEvent::InferenceSuccess` to every
remote segment holder the moment a pipeline returned `Ok`, and only then called
a spot check that sampled 5% of results. The constants are `+0.01` for success
and `-0.1` for a spot-check failure, so the expected movement for a peer whose
output is always degenerate was:

```
+0.01  +  0.05 x (-0.1)  =  +0.005 per request
```

Positive. Not "escapes detection sometimes" — **ahead on average, forever.** The
break-even sampling rate is 10% and the configured rate was 5%. Reported by a
contributor on issue #21 (2026-09-10), who derived the arithmetic from the
source; reproduced here as a test that reads **1.0**, the clamp ceiling, with
the fix reverted.

Two things made it worse than the arithmetic suggests:

- **The credit was per SEGMENT.** A peer handed three segments of one pipeline
  was credited three times for one piece of behaviour, so taking more of a
  pipeline ratcheted faster.
- **Trust is not decorative.** `DELEGATE_MIN_TRUST` gates
  `trusted_with_the_plaintext_prompt` — who may be handed a user's prompt in
  cleartext — and `trust_score` is a tie-breaker in the candidate ordering. A
  peer drifting upward gains both.

### What the check can and cannot establish

The three checks are *well-formedness* assertions over the assembled reply:
empty text with a non-zero token count, text with a zero token count, and a long
reply that is one character repeated. **A peer returning fluent, confident,
wrong tokens passes all three**, and still earns trust. That limit is
structural, not an oversight to tighten:

- BOINC detects wrong results by **replication with consensus** — the same job
  on two hosts, accepted only if they agree — and its *spot*-checking sends work
  whose answer is already known. Its reputation is per (host, app version), and
  adaptive replication lowers the replication probability as consecutive
  validated results accumulate (Anderson, *BOINC: A Platform for Volunteer
  Computing*, J. Grid Computing 18(1), 2020).
- Sarmenta's analysis is the same shape: spot-checking works because the checked
  work has a ground truth, and combining it with voting is what shrinks the
  error rate exponentially (*Sabotage-tolerance mechanisms for volunteer
  computing systems*, FGCS 18(4), 2001).

We have no ground truth for an inference result and no second computation to
compare against, so the honest claim is the weak one the checks support. Do not
let the module's name imply more.

### What a change must keep

- **The check runs on every distributed result.** It is three assertions over a
  string already in hand — there is no cost to amortise, and that was never the
  reason it was sampled. `effective_spot_check_rate` still exists and still
  governs *credit-transaction* verification in `anti_gaming.rs`; that is a
  different question with a real cost behind it.
- **The verdict comes before the credit.** Re-ordering these re-introduces the
  defect exactly.
- **One request, one observation per peer.** Dedupe segment holders.
- **A malformed result pays nobody, and convicts nobody it cannot identify.**
  Withholding the reward needs no attribution and is by itself enough to stop
  the ratchet. The `-0.1` needs attribution, and the only case that supplies it
  is a single remote peer. Docking all participants of a multi-peer pipeline
  would let one bad node lower the trust of every honest node it shares a
  pipeline with — and since candidates are ordered by trust, that is an attack
  on competitors, not collateral damage.
- **Take no locks on this path.** It runs on every completion now. The previous
  version acquired the `anti_gaming` mutex twice per check; the helper it called
  (`report_spot_check_failure`) ignored its node argument and returned a
  constant that was only logged, alongside the real `-0.1` it had already
  applied, so the log read as though two penalties had landed. Both it and its
  single-variant `PenaltyAction` enum are gone.

### Lost trust comes back (2026-12-24, FUTURE_WORK #739)

Every 30 s a score moves 1% of the way to `DEFAULT_TRUST`, and the bar for a prompt IS that default, so a computer docked once came to
0.4999 and stayed under the bar until its next credited success, which it could earn only as a later segment of a split. Seen on the
largest card in the swarm: 0.487, 90 minutes after two replies whose reader had left (#724). `TRUST_BACK_AT_DEFAULT` (0.005) is the line where a score has arrived, as gossipsub's
`decay_to_zero` is: 2.5 h after one failed reply, 4 h from zero. It gives nobody more than a new identity has at once. Test
`a_computer_docked_once_is_back_at_the_starting_score_in_hours`. **A bar and the value its score decays to are never the same number
without a line where the decay ends.**

### What is still open

The bar this trust feeds is `DELEGATE_MIN_TRUST`, which equals `DEFAULT_TRUST` —
the score an unknown peer starts on. See `docs/FUTURE_WORK.md` #30 ("The
plaintext-prompt trust bar sits exactly at the score an unknown peer starts on").

**From the rules file (moved 2026-10-02):**

`router::spot_check::check_distributed_result` returns a verdict and
`settle_participant_trust` applies it — in that order, on **every** distributed
result. A peer earns `InferenceSuccess` only from a result judged well-formed,
once per REQUEST rather than once per segment, and a malformed result pays
nobody. The penalty is applied only where a single peer served the request,
because with several the fault is not attributable to any of them and docking
all of them is a way to demote honest competitors.

Sampling a check that gates a reward inverts the reward: crediting every
participant and then checking one result in twenty gave a peer returning
degenerate output **+0.005 per request**, and it climbed to the 1.0 ceiling.

→ `docs/invariants/scheduling.md`

## A forward the peer could not open goes to it again, once the link is re-keyed

**A numbered forward LOST on the way goes again too (2026-12-25, #760).** On the
real link a computer closed one of the two connections open to it under a flow
with eight checks out. One was lost and reported at once; six were answered
within 0.12 s; the one numbered after the lost one sat at the far end waiting
for it (`forward_streams::STREAM_TURN_WAIT`, 60 s), so the flow, which lets
every check land before it falls back, stood still until that check's own 30 s
limit, and the computer was left out of the model's plans for two minutes. The
reply came to 5.4 tokens a second, under the 6.7 it has with no helper.

`wait_for_result` now sends such a forward again at once, to the same peer,
once, under the same `stream_seq`. The number is what makes it safe: the peer
runs each once, so a second copy of one that did arrive is refused as already
run. That refusal overtakes the real answer while the check still computes, so
`resolve_pending_layer_result` lets it end no wait (`error::names_a_second_copy`;
found by review before it shipped). Nothing new on the wire: it works with a
peer on an older version. Only a loss
THIS node reports (`LayerResult::locally_constructed`) within
`LOST_FORWARD_RESEND_WITHIN` (5 s: later it is the receipt sweep's word, which
exists to fail over) to a peer still connected. It is not counted against the
peer, as gRPC's transparent retry is not (gRFC A6); QUIC re-sends lost data
under the same stream offset for the same reason (RFC 9000 § 13.3).

Beside it, `NetworkManager::tensor_forward_is_superseded` took any newer forward
of a request for a second attempt at an older one. With eight numbered checks
out, a closed connection reported only the newest. It now compares the number.

To see it: `SWARMLLM_FAULT_LOSE_FORWARD=<n>` on the asker loses every n-th
numbered forward (`<n>:arrived`: it arrives, only the receipt is lost); the log says `a streamed forward was lost on the way — sent
again under its own number`; `SWARMLLM_RESEND_LOST=0` restores the old wait.
Measured 2026-12-25 on the real link (Mistral 7B, 3 of 9 parts here, the rest in
Australia on v0.3.359; `~/swarmllm-gate/n1225/link760.sh`, one check in 25 lost):
sent again 32 of 32, no wait ran out, prose 12.1 / 11.7 s and code 9.0 / 8.4 s
for 160 tokens; without, 4 losses made 2 freezes of 30 s, the computer left the
plans twice, code 38.4 s. With the check arriving and only the receipt lost, 27
sent again, 26 refused as already run and passed over. In one sitting clean /
losing / clean: prose 14.6 / 14.5 / 14.8, code 21.5 / 21.7 / 21.7 tokens a
second. Not covered: a chain of several far computers
(#761). Guards: `a_numbered_forward_lost_on_the_way_is_sent_again_once`,
`nothing_else_that_fails_is_sent_again`,
`the_refusal_of_a_second_copy_leaves_the_wait_for_the_first_ones_answer`,
`a_later_number_does_not_hide_the_loss_of_an_earlier_one`.

(2026-09-24, FUTURE_WORK #92.) A node that cannot open a forward's seal
answers `LayerResult::error("Could not decrypt forward")` at once and, inside
`SessionManager::open`, arms a repair handshake that completes in about a
round trip and fixes the link for every later request. The request in front of
it never got that far: the coordinator treated the refusal like any other
error, `failover_segment` looked for a standby, single-peer delegation has none
by design, and the caller got `Segment 0 failed with no standby available (last
failure: Could not decrypt forward)` — both of the reporter's traces on
v0.3.193. The router's retry could not help either, because the failover bars
the node it just tried, so with one holder there was nowhere to go.

**The decision.** A decrypt failure is not what `blacklist_holder_for_request`
exists for. Envoy's `previous_hosts` rule — a host that just failed is likely
to fail again — is what justifies barring a peer, and it does not hold for a
failure whose fix is already under way. And sending the same step AGAIN to the
SAME peer is safe where failing over is not: the worker never saw the forward,
so the peer's KV cache for the conversation is exactly as it was, at any point
in a reply.

**Research (rule 0).** gRPC's gRFC A6 names it: a *transparent retry* is one
for an RPC that "has never been seen by the server application logic" — "the
client library will immediately retry it once", and transparent retries "do
not count toward the limit of configured RPC attempts" nor as failures for
throttling. WireGuard holds a packet it cannot yet send in a staged queue while
the handshake runs and sends it once the keypair exists. Both fix the same two
details this needed: retry ONCE, and only after the thing that made it fail
has changed.

**What changed.**

- `ForwardRefusal::Undecryptable` on `LayerResult::refusal`, as the `0x06`
  result trailer — LAST in the frame, because an older decoder reads 0x03-0x05
  in order and stops at the first marker it does not know. A result's seal
  does not depend on its trailers (a forward's does), so an older coordinator
  skips it harmlessly; the serving node still sends it only to a coordinator
  advertising `features::FORWARD_REFUSAL_REASON`. The message stays generic —
  it must not tell an attacker whether a forgery had the right key — and
  nothing matches on it (#295).
- `SessionManager::rekeyed_since(peer, t)`: was the key this node SEALS with
  installed after `t`? The node that failed to decrypt INITIATES the repair,
  so the coordinator is its responder, and a responder's new key waits in
  `unconfirmed` — still sealing with the old one — until the peer's
  confirmation opens. Resending on "the exchange was answered" would go out
  under the key the peer just refused.
- `pipeline::local::wait_for_result` takes a required `ResendOnRefusal`. On
  the typed refusal it polls `rekeyed_since(sent_at)` for
  `2 s + 4 × ack SRTT` (capped 10 s; 5 s with no SRTT — the repair costs round
  trips and this fleet spans ~1 ms to ~350 ms), re-registers the waiter pinned
  to the same node, rebuilds the forward through the caller's closure and
  sends it. At most once per forward; a second refusal, a wait that expires,
  or a cancelled request hands the refusal to the caller's ordinary handling —
  where it went before.
- Every coordinator wait passes it: the main loop, the failover standby loop,
  `forward_verify_through_segments` (ngram and DSD), the speculative prefill
  and `send_verify_batch`. A CHAINED forward passes `Never` — the refusal may
  come from any hop, the hops before it have already appended this step, and
  the chain branch already re-runs the segment unchained with a KV rewind.
- The forward is REBUILT by a closure rather than kept, so nothing is copied
  on the path where no refusal comes; the main loop already holds the input
  for failover.
- `SWARMLLM_FAULT_REFUSE_DECRYPT=<n>` makes a serving node refuse its `n`th
  encrypted forward, once, and arm the repair — the only way to exercise this
  on demand.

**Verified live** (2026-09-24, `split_rig.sh split`, TinyLlama A=[0] B=[1],
CPU release build, B wrapped with the fault switch): every fault run logged
`link re-keyed — sent the refused forward again to the same node` with
`repaired_after_ms` 21-23, zero failovers, 200. The refused request's reply —
refusal landing mid-reply, on a verify round — matched the unfaulted run in all
17 fault runs (the whole of the first question's reply; the first 90 characters
where the refusal landed in the second). Two early runs showed the NEXT
request's reply flipped at a near-tie; 26 later runs (13 with the fault) did
not, so the refusal is not a sufficient cause — FUTURE_WORK #106 holds that
evidence and the instrumentation that localises it.

**What a change here must keep.**

- `a_forward_the_peer_could_not_open_goes_to_it_again_once_the_link_is_rekeyed`
  — same step, same node, not before the re-key; goes red with the resend off
  and with the re-key wait skipped.
- `a_link_that_is_never_rekeyed_gets_no_resend_and_the_refusal_stands` — goes
  red if the resend does not wait for the re-key.
- `only_a_typed_refusal_on_a_path_that_allows_it_is_resent_and_only_once` —
  the untyped words, a `Never` path, and a second refusal are not resent, with
  the link repaired during each wait so a wrong resend would actually send.
- `a_link_reads_as_rekeyed_once_a_resend_would_open_and_not_before` —
  answering the exchange is not adopting its key.
- `the_refusal_trailer_is_the_last_thing_in_the_frame` — what makes the
  trailer safe for older decoders.
- **Not covered: the opt-in persistent pipeline stream**, whose receiver drops
  a forward it cannot open without answering at all → FUTURE_WORK #105 (since closed, v0.3.205).

**From the rules file (moved 2026-10-02):**

The exception to "a host that just failed is barred": a peer that could not
decrypt a forward never ran it, and has already armed the repair.
**`pipeline::local::wait_for_result` takes a REQUIRED `ResendOnRefusal`**, and
on `ForwardRefusal::Undecryptable` (a TYPE on `LayerResult`, never the
message) it waits for `SessionManager::rekeyed_since`, then rebuilds the same
forward and sends it to the same node, once — correct even mid-reply, since
the peer's KV is untouched (gRFC A6 "transparent retries"). A chained forward
passes `Never`: the refusal may come from any hop. A new wait on a remote
segment gets this by construction; do not add a second resend beside it.

→ `docs/invariants/scheduling.md` § "A forward the peer could not open"

**Into a chain, and through a relay, too (2026-12-26, #761).** #760 left out a run of several far computers, whose refusals must never send it
again: a refusal may be any hop's, after the hops before it ran. A loss this node's OWN network reports is another matter — it is of the way to the
first hop alone, which runs a number once — so a chained check waits as `ResendOnRefusal::OnlyIfLost`: a loss sends it again, a refusal ends the wait
as before. The flow and the stream both ask **`ResendOnRefusal::of_a_numbered_check`**; a check without a number is run again unchained instead.
The copy's wait is read off the forward (**`PendingLayerResult::on_forward`**, the first send's constructor too): its answer comes from the chain's TAIL.
The first version waited for the hop it was sent to and would have refused that answer until its deadline; its test handed the answer straight to the
wait and passed (found in review — a test of a wait answers through `resolve_pending_layer_result`). A loss at the relay (`LOST_TO_ITS_RELAY`) is sent
again though no connection leads to the peer itself. And a forward that travelled through a relay had its failure logged and told to nobody, so the wait ran to its limit:
`PendingRrSend::relayed_forward` names the forward, and its `OutboundFailure` goes through `fail_tensor_forward` as a direct one's does. A loss
between two hops is made good by the hop that saw it, before anyone is told (`hop_forwards::take_the_lost`): it keeps a copy of each numbered check it
hands on for 5 s, 32 MB in all, and tells the coordinator only if the second copy is lost too. Test
`a_forward_lost_on_the_way_into_a_chain_is_sent_again_and_a_refused_one_is_not`.

## A peer that went silent is barred from the retry, and the retry happens

(2026-09-12.) Three producers of `SwarmError::PeerUnresponsive`: the ACK
sweep ("never acknowledged"), the first-token wait ("remote-generate timed
out"), and the per-segment result deadline (`pipeline/local.rs::segment_timeout_error`,
"Timed out waiting for segment result"). The router's retry classifier
`is_transient_remote_failure` matched on the first two by their WORDING —
the #295 trap — so the third reached the router as a 503 and was never
retried. On the ordinary distributed path that did not matter, because
`forward_through_segments` hands a deadline expiry to `failover_segment`,
which bars the failed node at every exit and returns
`SegmentFailoverExhausted` (retryable). On the speculative verify rounds
(`forward_verify_through_segments`, used by `ngram_only_spec` and the
speculative pipelines) there is no failover: the `?` propagates the raw
variant straight to the router, and the request ended there.

And neither fast-path arm barred the silent peer before returning, so the
retry those two already had could re-plan onto the peer that had just gone
quiet and wait the same silence out again — "the retry re-assembles a fresh
pipeline that can pick the same holder; with a single holder it simply waits
the same deadline twice" (FUTURE_WORK, "Speculative distributed decode has no
failover", § Related). The pairing that makes a retry work here is stated at
`remote_peer_could_not_serve`: the blacklist is what stops the re-plan
re-learning the same holder from the DHT.

**What changed.** `blacklist_holder_for_request(request_id, node)` is called
at all three producers before the error is returned — in the deadline arm
only when `is_remote`, since the local candidate must never be barred from
its own request — and `router::peer_went_silent` (the TYPE) joins
`should_retry_after` under `used_remote_segment`, beside
`remote_peer_could_not_serve` and `segment_ran_out_of_machines`. The prose
list is untouched, so nothing that retried before stops retrying.

**Research (rule 0).** Envoy's `previous_hosts` retry-host predicate: "choose
a different host than the host where the previous request has failed, because
typically failures on that same host are likely to continue for some time and
immediate retry would have less chance of success" — the same rule, and the
same shape (per-attempt exclusion, not a global mark against the host).

**What a change here must keep.**

- `a_deadline_that_expires_bars_the_peer_from_this_request` — the bar is
  scoped to the request id; another request may still use the peer.
- `a_dropped_response_channel_does_not_bar_the_peer` — the control: our own
  dropped sender says nothing about the peer and bars nobody, the same
  attribution rule `segment_delivery_verdict` follows.
- `a_segment_deadline_is_retried_only_with_a_remote_segment_involved` — the
  variant is retried by type, never without a remote segment, and never once
  text has streamed.
- A NEW producer of `PeerUnresponsive` must bar the peer before returning.
  The retry assumes it; without it the retry waits the deadline twice.
- What is NOT changed: the speculative decode path still has no
  mid-request failover of its own (the KV-state question in that entry
  stands). What it gains is that a non-streaming request whose peer goes
  quiet is re-planned once on a different holder instead of ending.

**The delegated split, 2026-12-17 (#617 (b)).** Both fast-path arms barred
the silent peer only for a whole model or a delegate that had already
streamed: a delegate silent before its first token fell back to
`try_delegated_split`'s "run the same plan here", whose segment 0 is that
delegate. Seen 2026-12-16 on a 27B: the head was a processor still loading
30 layers, the hand-off timed out at 637 s, the same plan was then driven from
here with another 600 s on the same computer, and the reader left at 900 s
with no token. Now both arms bar every silent hand-off target, and
`try_delegated_split` returns the error instead of `Ok(None)` whenever the
plan names a barred computer (`PipelineExecutor::plan_names_a_barred_peer`).
The bar is the signal, not the type: a delegate's SENT error can read back
as `PeerUnresponsive` (its own chain member went quiet,
`reclassify_flattened_error`) and keeps the same-plan fallback, barring
nobody. Prior art as above, plus Petals' `sequence_manager` (a server that
times out is banned and the route re-planned around it).

- `a_delegate_silent_before_its_first_token_is_barred_and_the_request_planned_again`
  — red with the new arm off (the old fallback).
- `a_delegate_that_says_no_before_its_first_token_hands_the_plan_back_and_bars_nobody`
  — red where the arm is keyed on `PeerUnresponsive` instead of the bar.
- Rig: `examples/split_rig.sh silenthead` (`RIG_NETNS=1`): the head A's plan
  names is SIGSTOPped before one ask. 2026-12-17: this build barred it after the
  unacknowledged hand-off (18 s), re-planned onto the other holder of its part
  and answered 200 in 21.3 s; v0.3.349 drove the same plan to the stopped head
  and was saved only by that segment's standby, 72.4 s
  (`~/swarmllm-gate/n1217/silenthead/`).

## A prompt longer than one peer serves is that peer's limit

Field report 2026-09-25: an 8560-token agent prompt was planned through a peer
serving 8192 (the shipped default). The peer checked length one 128-token chunk
at a time (`forward_prompt_in_chunks`), so it computed 8192 positions through its
layers and refused 177 s after dispatch as "8320 tokens" — the chunk boundary, not
the prompt. The coordinator's `every_holder_would_refuse` read every `Validation`
as the request's own mistake and returned it, although the segment had a standby
and the coordinator itself served 65536. The message told the user to raise
`max_seq_len_override` — their own, which cannot change another machine's.

The 2026-08-30 rule that `Validation` never fails over was right for what it was
written against (a malformed argument is reproduced by every holder) and wrong
for this one case, because a node's served context is a property of the NODE.

**Four parts, each checkable alone:**

1. **The peer refuses the whole prompt before any layer runs** —
   `model_worker::refuse_a_prompt_past_the_served_context`, beside the
   whole-prompt KV admission. Rig: 3 ms after the model loaded, where v0.3.205
   computed 512 positions first.
2. **The refusal is read back with its numbers** — `error::longer_than_served`
   writes it, `error::served_context_refusal` reads it. The opening sentence is
   the wording every release since v0.3.101 sends, pinned by a frozen v0.3.205
   literal, so older peers are understood and older coordinators relay it as
   before. At the model's declared limit (`SharedState::model_declared_context`)
   it is still every holder's answer.
3. **Peers advertise their ceiling** (`NodeCapability::context_ceiling_tokens`,
   additive, `None` = unknown = still a candidate). The coordinator does not send
   a prompt pass to a peer that advertised too short
   (`distributed::advertised_context_refusal`, exact positions read off the
   hidden-state header) and `failover_segment` skips such standbys.
4. **Running out of machines is the caller's 400 naming whose limit it is**
   (`longer_than_the_swarm_serves`), never `SegmentFailoverExhausted` — whose
   "too few machines hold this model" advice is #295's trap.

**Deliberately not at plan time.** Routing sees only `estimate_prompt_tokens`
(bytes/4), which over-counts English prose by ~10% and would exclude peers that
could serve; the send-time check uses exact positions.

**Verified** on `examples/split_rig.sh context` (four nodes, llama-3.2-3b, a
563-token prompt, the middle holder at 512): all-v0.3.205 reproduces the report
(400, "Raise it in Settings", standbys unused); new coordinator + old peer fails
over from the refusal to the C+D composite, 200; new + new never sends to the
peer, 200; with no cover, the new 400.

### The whole-model half (2026-09-25, night)

The path where ONE peer runs the whole model (`remote_generate`, including a
delegation) returned the peer's refusal as the request's 400 and never tried
another machine. Its refusal comes from `model_worker::resolve_max_new_tokens`,
worded "…too long for {model}: N tokens of prompt against a limit of W…" (or
"…plus the reply you asked to reserve is M, and the model's limit is W"), and
**`W` is the window that worker LOADED** (`SplitModel::context_window` =
`max_seq_len`, capped at the node's ceiling by the loader) — so "the model's
limit" was the node's limit whenever the model declares more. A test had pinned
the opposite premise ("already says the model's own limit"); it was wrong and was
replaced by a frozen literal of the two released wordings (v0.3.183+).

- **Read back** by `error::served_context_refusal`, which now recognises both
  wordings; the numbers are the conversation (prompt, or prompt + the explicit
  reply budget — what another machine needs room for) and the window.
- **Decided** by the same `every_holder_would_refuse` as segments: below the
  model's declared context it is the peer's limit.
- **Acted on** by `remote_generate::longer_than_this_peer_serves`: bar the peer
  (`blacklist_holder_for_request`) and return `SwarmError::LongerThanPeerServes`
  — worded and classified like `Validation` (400), its own variant for ONE
  decision: the router re-plans it (`peer_serves_shorter_context`, gated on a
  remote segment, and a further re-plan is earned like a memory refusal's).
- **Reported** as the original refusal when the re-plan fails too, unless the
  re-plan's own error is a 4xx — this node's worker refusing at ITS limit, whose
  advice to raise the setting here is then correct
  (`router::report_after_a_replan` — ONE "first informative refusal" slot shared with the local memory shortfall, so the two cannot stack).

**Still not done, deliberately:** `delegation_target` does not read the
advertised ceiling. A delegate refuses in milliseconds (tokenize, compare) and
the re-plan follows at once, while the plan-time estimate over-counts ~10% and
would hand work that a delegate could serve to this node's processor instead.

Rig: `examples/split_rig.sh whole` (A holds only the header, B all of it at 512,
C all of it at the default).

## A warm prompt is priced warm (2026-09-26)

**Field report, v0.3.206** (CPU-only Ryzen 7 5700U, xlam-2-3b 4/4 shards, a
GPU peer with ~2.4 GB free, agent harness nanobot, ~9.2K-token prompt a turn):
turn 1 ran here in 677.8 s and cached its prompt; turn 2 — the first ~9,200
tokens identical — went `7c10ea04,bf7b3263,7c10ea04` and took 847.1 s. The
router had priced running here on all 9,280 tokens: nothing in the cost model
knew what this node's worker held. On a node without a card
`local_fast_path_allowed` stands aside whenever any peer is connected, so the
router decides every request such a node makes, every turn.

**The mechanism** (`scheduler::cached_prefix`): render the prompt exactly as the
executor will (`pipeline::render_prompt_from_header` — one function, both
callers), tokenize with the standalone tokenizer built from the same header as
the worker's, chain-hash at the worker's block size
(`ModelProcessPool::prefix_cache_block_tokens`), and count the LEADING blocks
present in `models.peer_prefix_blocks[our id][model]` — the index the loopback
forwarder rewrites from every worker insert (the full bucket's manifest, not
just the new entry). That count is `PromptPlan::cached_locally`, carried on the
LOCAL candidate as `NodeCandidate::cached_prefix_tokens`, and
`parallax::vertex_cost` takes it off the prompt of a WHOLE-MODEL vertex only.
Every price — the search, the hand-off gate (`costs_more_than_staying_here`),
the logs and `note_route_prediction` — goes through `vertex_cost` with the
candidate, so none can disagree. Tokenizing only happens when the worker has
reported a cache for the model: the common request pays one map lookup.

**Why only this node's cache.** A local whole-model plan runs through
`try_local_generate_fastpath` → `Generate`, deterministically: DSD needs two
segments, draft speculation a draft model, and the n-gram path declines a plan
that is entirely local. A PEER's whole-model plan does not: the n-gram path runs
BEFORE `remote_generate` for a remote single segment, and it sends forwards,
which never look the cache up. A peer credit would be priced and not delivered
whenever that path won — so peers get none until that is resolved (FUTURE_WORK #10).
*Resolved 2026-09-27* — the n-gram path stands aside for every plan the hand-off
takes (`ngram_only_spec::eligible` asks `remote_generate::eligible`) — and a peer
is credited since 2026-10-18 (the subsection "A peer handed a prompt…" below).

**What it keeps from SGLang** (v0.4 cache-aware routing, and
sgl-project/sglang#26263): the key is the full rendered prefill input, tools
included — keying on `messages[0]` made unrelated conversations collide — and a
hit is a PRICE that load and a faster route can still beat, never a pin.

**Errs toward cold.** Whole blocks only, and never the last token, so the credit
never exceeds what `PrefixCache::lookup` hydrates. A stale self-entry (evicted,
or lost with the worker) costs one uncached run — what the request cost before
— and that run re-announces.

**Measured** (`examples/split_rig.sh cache`, qwen2.5-0.5b, both nodes on the
processor): turn 2 of 2,744 tokens — planner credit 2,688 (42 blocks), local
plan, worker `prefix-cache HIT matched_tokens=2713`. Tests:
`a_processor_holder_keeps_a_prompt_its_worker_already_holds` (the field shape;
fails without the credit — the plan is the four-segment boomerang),
`a_small_cached_prefix_does_not_keep_a_long_prompt_off_faster_cards` (the price,
not a pin), `a_cached_prefix_is_credited_only_to_a_whole_model_run`.

**Also fixed with it:** `estimate_prompt_tokens` now counts tool definitions — an
agent sends dozens and they were priced at zero, in prefill and in the KV a peer
is asked to hold.

### A split segment is credited what this node believes it holds (2026-10-11, #10)

**The shape.** v0.3.234 made a split's prompt pass resume where every segment is
believed to hold it (`pipeline::split_prompt_cache`), but the planner never read
those beliefs. With two WARM peers able to run the same layers, only one holding
the conversation, the next turn went to whichever priced faster. Rig
(`split_rig.sh splitcache SPARE=1 WARM_SPARE=1`, Llama-3.2-3B on the processor,
A shard 0, B and C shards 1-3, debug builds): turn 1 was kept on C; B was then
asked a conversation of its own (its plan named A + C, so it handed the lead to
A, which put it on B); turn 2 went to B — measured a moment before on a short
request — and read all 2,306 tokens again, 196 / 195 s against turn 1's 184 /
180, in 2 of 2 runs.

**The mechanism.** `cached_prefix::plan_prompt` also tokenizes when the belief
table names the model (`pipeline::believes_any_of`), and asks
`pipeline::held_openings` for every (node, layer range) believed to hold this
prompt's opening, judged by `believed_tokens` — the rule a prompt pass resumes
by; `resume_at` is now the least of it over a plan's segments, so the two cannot
disagree. `gather_candidates` hands each candidate its own entries
(`NodeCandidate::split_openings`, this node's included), and
**`NodeCandidate::prompt_tokens_held(range, num_layers)` is the one accessor**:
`cached_prefix_tokens` for a whole model, the exact-range entry for a segment.
`vertex_cost` takes it off the prompt (the prefill and the transfer — held
positions are never sent), so the search, `chain_cost_ms`, the hand-off gate and
`predicted_ms` all see it.

**Greedy prices the UNREAD prompt, not a credit.** The fallback plans every split
whose holders overlap (#180) and priced no prompt at all. A credit alone, against
a model that charges nobody for the prompt, hands a slow holder a long turn a card
reads whole in a fraction of the time: holder at 7.08 ms a layer, card at 0.8,
2,306 tokens — the credit-only figure for the holder goes NEGATIVE. So greedy now
charges `parallax::prefill_ms_per_layer` (the rate `vertex_cost` uses, factored
out) for the tokens a candidate does not hold, once per request, spread over
`ASSUMED_FORWARD_PASSES` as the cold load is. Tests
`greedy_sends_the_next_turn_to_the_warm_peer_holding_its_opening`,
`greedy_does_not_keep_a_turn_on_a_holder_a_card_outpaces`.

**Exact range only, per vertex.** A worker keys stored prompts by its layer range
(`SplitModel::kv_model_key`), so a range one layer wider holds none. A split
resumes only as far as EVERY segment holds, while the credit is per vertex: a
plan pairing a credited segment with an empty one is priced as if it resumed —
wrong only where the holder is not the faster machine, by at most its credit, and
that pass stores the prompt on every segment. A delegated split (no segment of
ours) is led by its head with the head's beliefs, so a credit from ours resumes
nothing there: a bounded miss, the cost of the request before this change.

**Measured on the change** (same rig, same tree): turn 2 went to C and resumed
from token 2,240 (C's `HIT on a split's stored prompt`), 55.8 / 53.6 s against
turn 1's 184.8 / 183.8, in 2 of 2 runs; the chosen chain's `predicted_ms` for
turn 2 was 113,587 against the control's 421,272 — the credit, in the number the
router acted on. The overlapping shape (`SHARDS_A=0,1,2 SHARDS_B=1,2,3`, so greedy
plans: "falling back to greedy" on both turns of both arms): control turn 2 read
from 0, 142.8 s after turn 1's 132.0 (`predicted_ms` 825,870); the change resumed
from 2,240 on C, 52.3 s after 134.0 (`predicted_ms` 124,308). Tests: `a_split_segment_is_credited_only_for_the_range_it_holds`,
`the_next_turn_of_a_split_goes_to_the_peer_holding_its_opening` (through
`assemble_pipeline_for`; picks the faster C without the credit),
`the_planner_is_told_each_segment_holding_the_opening`.

**From the rules file (moved 2026-10-02):**

**`scheduler::cached_prefix::plan_prompt`** tokenizes the prompt the way the
executor renders it (`pipeline::render_prompt_from_header` — never a second
rendering) and counts the leading blocks our own worker holds
(`models.peer_prefix_blocks[our id]`). `vertex_cost` takes that off a
WHOLE-MODEL vertex only, via `NodeCandidate::cached_prefix_tokens` — LOCAL
only: a peer's plan can be taken by the n-gram path, which never reads its
cache. Priced cold, an agent's turn 2 left a 9,200-token hit for an 847 s chain.

**`NodeCapability::models_run_on_card`** is "does this peer's work run on its
card" — a card beside a stated `ram_model_budget_mb` (`gpu_layers = 0`) does
not. Never `gpu.is_some()`.

→ `docs/invariants/scheduling.md` § "A warm prompt is priced warm"

### A peer handed a prompt is credited its opening on the next turn (2026-10-18, FUTURE_WORK #3 (c))

**What was wrong.** The live node handed xLAM-2-8B's 505-token prompt to a peer
(BE) a second time: priced 20.2 s of prompt, the whole request took 7.1 s
(0.25x, twice). The peer's worker had read the prompt through `Generate` on the
first send and kept it in its `PrefixCache`; nothing this node prices with knew.
The paragraph above barred a peer credit because the n-gram path once ran before
the hand-off — true until 2026-09-27, stale since.

**Why not the peer's announcement.** `peer_prefix_blocks` holds a peer's own
blocks only if its owner opted in (`share_prefix_cache_with_peers`, default off
— a block hash commits to the prompt), and says nothing of whether the hand-off
will run.

**The mechanism** (`pipeline::handoff_prompt_cache`): after a whole-model
hand-off answers, this node records the prompt's block chain against that peer
and model (`note_handed_off`, the keyed `split_prompt_cache::chain_keys` at 64
tokens, the default `prefix_cache_block_tokens`; the ids from the tokenizing
the hand-off already did to size its first-token wait); a failed hand-off
forgets it. `plan_prompt` then fills `PromptPlan::handed_off` — whole blocks of
the new prompt matching a remembered chain, never the last token — only when
`remote_generate::request_may_be_handed_off` holds: the hand-off's own request
conditions, split out of `eligible` so the price and the path cannot disagree.
`gather_candidates` gives it to the peer as `cached_prefix_tokens` only while
the peer reports a resident range that IS the whole model (unloaded, or holding
part of it, the worker that read the prompt is gone), and `vertex_cost` takes it
off the whole-model vertex as it does this node's.

**Precedent and its trap.** SGLang's cache-aware router keeps an approximate
radix tree per worker from the requests it routed, never asking the worker;
llm-d's approximate prefix scorer records the pod after scheduling. Both drift:
the router never sees an eviction or a restart (llm-d's "precise" scorer exists
to close that gap with the engine's KV events — our opt-in announcement). So a
belief lasts `BELIEF_TTL` (300 s, the default idle unload — it cannot describe a
worker unloaded and loaded again), at most 8 per (peer, model), the longer of a
growing conversation replacing the shorter as the worker's covered-prefix
pruning does; and it is a price, never a pin. Unseen: an eviction under memory
pressure, a card reclaim and reload inside the window, a peer with a
non-default block size — each costs one read priced as a hit.

**Measured** (`examples/split_rig.sh handoffcache`, qwen2.5-0.5b fp16, A holding
the header only and B every part, both on the processor, dev build, 2026-10-18):
turn 2 of 2,744 tokens — A's planner credited B 2,688 (42 blocks), B's worker
`prefix-cache HIT matched_tokens=2713` on the same request id; the turn was
priced 7,847 ms and took 15,085 ms. The released v0.3.243 as A, same B: no
credit, priced 148,827 ms for 14,811 ms (10x). Turn 1 is over-priced ~2.3x on
both (151 s / 162 s for 67 s) — the rest of the cost model on a debug build,
not this credit.

Tests: `a_peer_handed_a_prompt_is_credited_its_opening_while_it_holds_the_model`
(scheduler: the slower of two warm holders wins a 4,000-token prompt it holds;
no credit once it holds part of the model), `a_peer_is_credited_the_opening_it_was_handed`,
`a_belief_ages_out_and_a_failure_forgets_it`, `a_growing_conversation_is_one_belief`.

**Moved from `arch-scheduling.md` § "A warm prompt is priced warm" (rules-file trim):**  **`scheduler::cached_prefix::plan_prompt`** prices the prompt warm for a LOCAL whole-model vertex (`NodeCandidate::cached_prefix_tokens`), for a PEER's whole-model vertex from what this node handed it in the last 300 s (`PromptPlan::handed_off` ← `pipeline::handoff_prompt_cache`, only under `remote_generate::request_may_be_handed_off` and while the peer holds the whole model resident; never from its opt-in announcement; #3 (c)), and for a split SEGMENT this node believes holds its opening for exactly that range (`PromptPlan::split_openings` ← `pipeline::held_openings`, the beliefs a prompt pass resumes from; #10), tokenized via `pipeline::render_prompt_from_header`.

## Where a peer's models RUN is not whether it owns a card (2026-09-26)

**`NodeCapability::models_run_on_card`** — a card AND no stated system-memory
budget. A node told to use its processor (`gpu_layers = 0`) still gossips its
card (the card is real) and states `ram_model_budget_mb`, which a node running
on its card leaves `None`. `memory_for_model_layers_mb` already read it that way
(the RAM budget first); the three routing readers that ask "does this peer's
work run on its card" did not: the prefill prior (`has_gpu` → 40x vs 4.5x, so
such a peer read prompts ~9x cheaper than it can), the KV booked by
`record_peer_commitments` (card-sized, with the f16 mirror), and
`gpu_vram_available_mb` (card room the hand-off gate would weigh). All three now
ask the predicate. A node predating the budget field is read as before.
Test: `a_peer_running_on_its_processor_is_not_priced_as_its_card`.

Not established as the field report's cause — its peer's configuration is not
known — but it is one way a chain is priced far below what it delivers, and
847 s against a price that preferred the chain says something did.

## A whole model on one peer is handed over, never driven token by token (2026-09-27)

**A plan `remote_generate::eligible` accepts is the hand-off's.** The n-gram loop
(`ngram_only_spec`), which `execute_distributed` tries first, asks that same
predicate and stands aside for every plan it accepts.

**What it replaced.** The n-gram loop ran first on the premise, stated at the
call site, that the hand-off gives "one token per round trip". It never has:
the peer decodes on its own card — speculating there with its OWN n-gram lookup
(`model_worker::ngram_spec_eligible`), where a miss costs nothing on the wire —
and streams the reply. The loop pays one round trip per round. Its payoff gate
switches it off after one poor request, so the cost fell on the first such
request after every restart (and nodes auto-update). Measured on the live node,
one peer (RTX 4050, Belgium) 443 ms away, 2026-09-27: the loop 0.78 tok/s
(1283 ms/token, llama-3.1-8b), the hand-off 10.64-11.15 tok/s (qwen2.5-coder-7b);
the project's own 2026-09-20 figure is 6.57 tok/s by hand-off at 1043 ms.

**And the hand-off asks privacy the way the plan was made.**
`remote_generate::eligible` now reads `encrypted_pipeline_for_request`, the form
the scheduler plans with. With the model-only form, a `swarm_route` override
that released this node's shards (so the automatic default stepped aside and the
scheduler planned a single remote segment) had the hand-off refuse that plan,
and it ran as a per-token pipeline instead — only override requests could reach
it, but they are how spread is benchmarked. An explicit per-model or global
privacy setting still refuses. `distributed.rs`'s local-embedding check still
asks the model-only form deliberately: embedding locally before a remote
segment 0 is harmless defence in depth.

**Unblocks FUTURE_WORK #10's peer credit**: the stated reason peers' prefix
caches are not priced is that the n-gram loop could take a peer's whole-model
plan and never read the cache. It no longer can (a draft-model path still can,
when one is configured).

Test: `a_single_remote_segment_is_the_hand_offs_and_never_the_n_gram_loops`
(`pipeline/local_generate.rs`) — with a positive control proving the loop's own
preconditions pass in the fixture, and a privacy control; each assertion goes
red with its half of the fix planted out.

**From the rules file (moved 2026-10-02):**

**`remote_generate::eligible` is the single answer to "does the hand-off take
this plan"**, and the n-gram loop — tried first — stands aside for every plan it
accepts. The peer speculates on its own card, where a miss costs nothing; the
loop pays a round trip per round (0.78 tok/s against the hand-off's ~11 from one
peer 443 ms away). It asks privacy with `encrypted_pipeline_for_request`, the
form the plan was made with.

→ `docs/invariants/scheduling.md` § "A whole model on one peer is handed over"

## A node is ranked on warm work only — including this node (2026-09-27)

**`PeerSpeed::ranking_ms_per_layer` falls back to the WARM prefill coefficient
(`warm_prefill_ms_per_layer_byte`), never the one that sizes timeouts.** The
timeout coefficient keeps cold samples on purpose — pessimism about how long to
wait is safe — and ranking read it as its fallback when no decode step had been
timed. The map is keyed by node id, THIS node included.

**Measured, and root-caused to seven figures** (a `root-cause` agent, CAUSED):
right after a restart, one 3-segment plan ran a 1-layer local segment that paid
for spawning a worker and loading the model — 2448 ms carrying 204,564 bytes.
`2448 / (1 × 204564) × 16384 = 196.0659`, and the next candidate line priced
this node `observed_ms_per_layer=Some(196.06593)`: an RTX 3070 that decodes in
~1 ms a layer, priced 223.6× its advertised figure (`cost_compute_ms` 401,543
against 1,796). The agent found no unconfounded route it changed in the window
read — the one candidate was under a benchmark override — but the mechanism is
a 224× input to `vertex_cost`, with no local exemption.

**Why the fallback was the only source for this node**:
`forward_verify_through_segments`'s LOCAL branch — the default n-gram verify
path for a split this node coordinates — recorded nothing, while its remote
branch has recorded single-token verifies since gotcha #418. It now records
ours the same way (single-token rule included), so this node gets real decode
samples, which outrank the fallback.

**A load is of a RANGE, the warm mark of a model (2026-12-22, FUTURE_WORK #698, `SharedState::layers_were_loaded`; A/B
`SWARMLLM_LOADS_TIMED=1`).** Once any part of a model had run on a computer, a new range loaded there was timed as prompt
reading. Seen on the free-planner sessions of that night (`~/swarmllm-gate/deep/fr/real_link_n1223y1fix`, Qwen2.5 14B):
this laptop took `[0,6)` in 1,212 ms for 62 tokens, 1,155 of them the load, and its card was priced at 3.26 ms a layer and
token, where warm passes of the same session read ~0.1-0.4. The figure fades by a third a prompt, and only where this
node's layers are used: seven questions later it stood at 2.5. The planner answered with ONE layer here and 47 on a card
that takes 43, and an agent's 2,000-token prompt would have been charged ~39 s for six layers here. Now the pass says
whether its layers were loaded BEFORE it began, a REQUIRED argument of `record_peer_segment_latency`: of this node its
process pool answers (`holds_segment`), of a peer the layers this node's last reply ran there, beside the model's mark.
Such a pass still sizes timeouts. Live (`…real_link_n1223q1fix`): `[0,7)` loaded inside a 62-token prompt, 1,257 ms, and
this card's price stayed unset until the next pass. All three paths ask: a whole pass here, a peer's (every hop of a chained run), a prompt
read in pieces. Prior art: Ollama and llama.cpp report load time apart from prompt evaluation; Karn's algorithm (RFC 6298)
takes no sample from a segment that was sent twice. Tests `a_pass_that_loaded_its_layers_prices_no_prompt`,
`layers_are_loaded_there_only_where_they_ran`.

**One such prompt still sent every reply to another continent (2026-12-26, FUTURE_WORK #781).** Gemma 4 12B from a node just
restarted (`~/swarmllm-gate/n1226day/live777/`). The second question gave the home server `[0,9)`, which it held, and `[44,48)`,
which it did not. A worker does one thing at a time: the 36-token prompt through the nine waited 3.7 s behind the load of the
four, was answered after 4.4 s as "loaded, 0 ms of loading", and priced that computer at 54 ms a layer. Its next 35 rounds took
67-206 ms for the same nine (7-23 a layer), but a check of several rows prices no layer, so nothing read them. A processor in Italy
never timed (9.7 ms a layer by what it advertises, 217 ms away) won the next six questions: 583-740 ms a round, 3.1-7.6 tok/s,
against ~300 ms and 13 with the home server first. Nothing timed the home server again, so nothing could correct it. Any node is
in this state after an update. Two rules:
- **A prompt is timed only where the computer held EVERY run the plan gives it** (`PipelineExecutor::had_its_layers`), not only
  the one the pass is for. Read from the plan, so it holds whatever release the other computer runs.
- **Checks bound what a prompt said** (`ModelSpeed::note_check_round`, `most_a_layer_by_checks`): one row takes no longer
  through those layers than the several of a check, link included. The median of the last rounds, after 3, for as long as the
  figure itself stands. An upper bound and never a price: how many rows a check has is the guesser's choice, and a far
  computer's rounds hold the link, which only makes the bound loose. The link is NOT taken out: a figure for it a few ms too high
  would bound a card's layers at nothing.

Made to happen on purpose (`n1226day/repro781.sh`: a fresh node, one short question, one held to this home so that its prompt waits
3.8 s behind the load of `[44,48)`, then three free ones). v0.3.361 believed 93.5 ms a layer of the home server and began the three in
Italy, 595-662 ms a round, 4.9 tok/s on code and 4.4 on prose. With the two rules the same wait priced nothing, the three began at the
home server, 290-311 ms a round, 11.0 and 8.4 tok/s, and its next figure was 5.9 ms a layer.
These tok/s are the daemon's `tok_per_sec`, the wait for the first word included. Writing alone, timed by the client on the raw clock:
6.5 and 4.6 before, 12.3 and 9.1 after; the README and the release notes quote that kind.

Tests `a_prompt_is_timed_only_where_every_run_it_was_given_was_loaded`, `what_a_prompt_said_of_a_layer_is_bounded_by_the_checks_since`,
`a_check_of_several_rows_times_the_peer_that_ends_the_model` (its last part).

Test: `a_cold_prefill_sample_times_a_load_and_does_not_rank` (the live
numbers; red with the fallback pointed back at the cold-inclusive coefficient),
beside `a_cold_segment_still_sizes_the_timeout`, which keeps the timeout half.

**From the rules file (moved 2026-10-02):**

`PeerSpeed::ranking_ms_per_layer` falls back to the WARM prefill coefficient; the
cold-inclusive one sizes timeouts only. The map is keyed by node id, ours too:
one cold 1-layer segment (a worker spawn) priced this RTX 3070 at 196 ms/layer,
224× its advertised speed. Every path that times a segment — local ones too —
records it (`forward_verify_through_segments` did not, for ours).

**A decode step that waited for a saved prompt copy is a COLD sample** (v0.3.282
review). Since #433 a segment copies the conversation's opening into its store
AFTER it answers the prompt (`docs/invariants/memory.md` § "When it is copied"),
so the request's first decode step there waits for that copy — 200-630 ms
against ~68 on the rig — and read warm it priced the peer's DECODE at 3-9× its
step. The step that follows a promised copy (`LayerResult::prompt_blocks_stored`
> 0, noted by `PipelineExecutor::note_prompt_blocks_stored` →
`SharedState::note_prompt_copy_promised`) is recorded cold by
`record_peer_segment_latency` when it STARTED within `PROMPT_COPY_DELAYS_FOR`
(10 s) of the promise, and the promise is taken by that one step either way —
Karn's algorithm (RFC 6298 § 3): a sample whose time includes something other
than the thing measured is not taken. It still sizes the timeout. Test
`a_decode_step_that_waited_for_a_prompt_copy_prices_nothing` (red with the skip
off).

→ `docs/invariants/scheduling.md` § "A node is ranked on warm work only"

### A prompt is priced from warm forwards that carried enough to measure a rate (2026-10-16, FUTURE_WORK #287)

**`ModelSpeed::prompt_rate` is the one figure a prompt's price is held to**
(`SharedState::observed_prompt_rate` → `NodeCandidate::observed_prompt_rate` →
`parallax::prefill_ms_per_layer`): since 2026-12-23 a RANGE (`PromptRate`, below), in
ms per layer per TOKEN of the forward timed: its positions read off the hidden
state that crossed where its bytes bear them out (`PipelineExecutor::prompt_read`),
or a prompt piece's own cut (`note_prompt_timed`).
Three figures come from the same prefill samples and want different things:

| figure | reads | keeps |
|---|---|---|
| `prefill_ms_per_layer_byte` | the segment TIMEOUT (`predict_ms`) | every sample — cold ones are pessimism, which is safe for a wait |
| `warm_prefill_ms_per_layer_byte` | RANKING, converted to ONE token (`ranking_ms_per_layer`) | warm samples — a visit's fixed cost belongs in a one-token figure |
| `prompt_rate` | a prompt's PRICE, scaled to its tokens | warm samples; one whose PROMPT (`PromptRead`, the hidden state that carried it) was under `PROMPT_RATE_MIN_BYTES` says only what the rate is at most |

**What it replaced.** The price read the timeout's figure. Report #037 (a
tester, v0.3.240): a 5-segment route through two peers was predicted
`predicted_ms=63844516` — `prompt:63277600`, 17.6 hours — and took 145 s.
Two errors multiplied: a cold sample is a model load (the reason ranking was
moved off it on 2026-09-27, above), and a forward of a few tokens to a peer
abroad spends its ~700 ms on the round trip and the peer's per-visit costs,
so ms ÷ (layers × 40 KB) is a "rate" a 3,700-token prompt multiplies by ninety.

**Why the threshold, and why it may still lower.** It is BBR's app-limited rule
turned over: a throughput sample that did not fill the pipe may RAISE the
estimate, never lower it; a per-byte TIME is the inverse, so a small forward may
LOWER the rate, never set or raise it. Same number as
`GOODPUT_SAMPLE_MIN_BYTES` (256 KB), for the same split — a sample is either
the round trip or the payload (§ "Latency wants an average; capacity wants a
maximum"). With no rate, the device-class prior prices the prompt, as for a node
never measured — pessimistic, never excluding.

**This node too.** A split's local segments have been timed under our own id
since `forward_through_segments_inner` began measuring itself, but the planner
gave the local candidate `None` behind a comment saying they never were. It
reads the same figure now; a model only ever run whole here (the `Generate`
path, untimed this way) keeps the prior.

**A timed prompt BOUNDS the rate, it does not name it (2026-12-23, #699).** The
figure was a ratio through the origin, and the field trace it waited for came:
over eight questions of ~60 tokens, 12-19 s apart (`real_link_n1223v1fix`), this
laptop's card went 0.036 → 0.094 → 0.139 → 0.203 → 0.256 ms a layer and token on
the same work, and Australia's read 0.21-0.28, so a 2,000-token prompt over 20
layers was charged ten seconds where the card needs one. The fixed part is the
card's WAKE-UP, once a request, measured on the live node with one model whole
here (`~/swarmllm-gate/n1223day/prompt699.py`, 5 asks a cell, median ms to the
first token):

| after a pause of | 60 tokens | 1,000 tokens |
|---|---|---|
| 2 s | 40 | 300 |
| 8 s | 227 | 436 |
| 20 s | 230 | 480 |

So a sample is a range (`PromptRate`): at MOST its whole time over layers ×
tokens, at LEAST that time less what a visit may cost (`VISIT_COSTS_AT_MOST_MS`
and the link's round trip). The allowance is 750 ms, the 90th percentile of 200
recorded passes of at most 80 tokens on that card, 3-30 s after its last work, with
the split's drafter reading beside it (median 167; 19 where the card was awake).
Samples narrow the range to what they all allow; one that shares nothing with it
moves it by `ALPHA`, as a changed computer should. The price is the device-class
prior held inside the range: a long prompt closes it, a short one on a fast card
leaves the prior under a ceiling, a short one that took a processor twelve seconds
closes it too. Not a two-term fit
(`LinearFit`, as decode has): the prompts of a session are often all one length,
which no fit can split, and the wake-up is there or not by the pause before it.
Prior art: passive-aggressive regression (Crammer et al. 2006) moves an estimate
only as far as the sample's tolerance asks; BBR's app-limited samples, above.
**What a change must keep**: a short prompt never raises a fast computer's price
for a long one; a slow computer's short prompt still does. Tests
`a_cards_wake_up_is_not_charged_for_every_token`,
`a_slow_computers_short_prompt_still_prices_a_long_one`,
`a_rate_follows_a_computer_that_changed`. Confirmed on the real link the same evening
(`~/swarmllm-gate/n1223eve/long_*.out`, the 14B over this laptop and Australia, six questions of
~60 tokens and then ~1,950): the prompt was priced at 10.0 and 7.5 s before, 1.9 and 2.3 after,
and its pass took 2.6-2.9 s in all four.

**Per token, never per byte (2026-11-12).** The figure was ms per (layer ×
activation byte) of the forward's RESULT, priced at a nominal 16,384 bytes a
token (width 4,096 in f32). Hidden states cross as Q8_0 by default (34 bytes a
32 values) at the model's own width, so the unit and the price disagreed by the
wire's format and the model's width together: this node's 70B segment carried
48 tokens as 417,812 bytes (8,704 a token, width 8,192) and its own prompt was
priced at 1.88× the time it took — 3.8× for a width-4,096 model — every
measured split segment's prompt dearer than an unmeasured peer's prior. A
forward's positions are the second-to-last dimension of the hidden state that
crossed (the input's, else the output's where the segment did not sample; a
sampled answer's shape says nothing of the prompt, and prices nothing). The
byte threshold stays: it separates a payload from a round trip. Prior art:
Petals prices a server's prompt per token per block (`server/throughput.py`,
`forward_rps` from a 1,024-token pass). Tests
`a_prompt_is_priced_at_the_time_it_took_whatever_its_width`,
`a_measured_prompt_is_priced_at_the_time_it_took`.

**Judged by what it READ; believed only where the bytes bear it out
(2026-11-12).** Two defects in the per-token change, one found live and one in
review:

- *The end of the model was never priced.* The size check read the bytes the
  segment SENT BACK, and a last segment answers with a token — 0 bytes, under
  256 KB, so its sample could only lower a price it never had (per byte, the
  figure returned on the 0 before it got that far). A two-computer TinyLlama
  split (`split_rig.sh split`, processor, three different ~420-token prompts)
  read `observed_prompt_ms_per_layer_token=None` for the far computer after
  three warm asks of a 909,588-byte prompt read in 7.6 s each. The forward now
  carries a `PromptRead` — the positions AND the size of the hidden state they
  were read from — and the size check reads that; the per-byte figure keeps its
  own early return. Re-run: the far end priced 1.81 ms a layer and token on the
  third ask (7,592 ms ÷ 10 layers ÷ 418), this node 1.08.
- *A peer's header was taken on its word.* `activation_positions` reads the
  shape without the payload, and nothing checks a first segment's answer (its
  input is token ids, so `activation_shape_matches` is skipped): a head claiming
  4e9 positions in a 256 KB answer would have priced its own prompts at nothing
  and pulled the rate down on every later answer. `PipelineExecutor::prompt_read`
  reads positions only through **`tensor_util::positions_borne_out`** — the
  model's own width last, a payload holding every value the shape names — so
  every position counted crossed as bytes, the bound the per-byte figure had
  (architecture.md § "A size the other computer chose is checked before it sizes
  anything"). The width is read once per prompt pass (`gguf_meta_for`); without
  a header, nothing is priced.

Tests: `a_prompt_is_priced_from_warm_forwards_large_enough_to_measure_a_rate`,
`the_end_of_the_model_is_priced_from_the_prompt_it_read`,
`a_price_believes_only_the_positions_its_bytes_carried` (each red with its fix
switched off, in one build).

**A prompt read in pieces is priced piece by piece (2026-11-12).** Every split
prompt past ~1,000 tokens is read in pieces (`pipeline::prompt_chunks`, 512
tokens a piece, #171), and no piece was ever timed: the price came only from
prompts short enough to read whole, and a computer that only ever read long ones
— a coding agent's 10K-token prompts — stayed on the prior. Each piece is now
timed with its positions taken from
the coordinator's OWN cut, never a peer's bytes; a local piece is timed around
its forward, a peer's by the FIFO service time `answered − max(sent, the answer
before it)` (`piece_service_ms`, Lindley's recursion: the peer runs its pieces in
order, and a piece queued behind another must not be charged that one's work),
the answer stamped as the driver polls the waits. **A peer's pass is ONE sample**:
its pieces' service times, positions and bytes summed (`PassTimed`) and recorded
once the pass ends (`PipelineExecutor::note_prompt_timed`; a local piece is its
own sample) — recorded piece by piece, a peer that holds its answers and lets
them go together read as one long piece and a run of 0-ms ones, each pulling
the price toward nothing, and an answer that overtakes the one before it moved
time out of the pass (v0.3.282 review). On a cold computer the pass is the
cold sample, as a whole pass's is. **A prompt timed at 0 ms prices nothing**
(`peer_speed`'s price filter, `s > 0`): a forward timed at nothing measured
nothing, on any path. Tests `a_pass_answered_all_at_once_is_timed_as_the_time_it_took`
(the sum's arithmetic only) and `a_prompt_timed_at_nothing_prices_nothing` (red
with the filter back at `is_finite`). Rig (`split_rig.sh split`,
TinyLlama A [0,12) / B [12,22), processor, three ~1,220-token prompts, three
pieces each): before, `None` for both on every request; after, A 4.17 / 4.09 and
B 5.90 / 5.69 ms a layer and token on requests 2 and 3 — B's 24 s a piece × 3
is the 72 s pass. **Pieces against a whole pass, each node on its own cores**
(the same binary, `GATE_CPU_QUOTA=1600%`, A on CPUs 0-7 and B on 8-15 — four
physical cores each — the same three prompts, `SWARMLLM_PROMPT_CHUNKS=0` for the
whole arm, 2026-11-12): the pass took 66.1 / 70.1 / 69.5 s in pieces against
82.1 / 83.9 / 82.6 s whole (−15-20%, the overlap #171 is for), and the figures
read A 3.63 / 3.64, B 5.52 / 5.59 in pieces against A 2.42, B 3.96 whole —
1.4-1.5× higher, each piece timed while the other computer computes beside it.
Whole, A 12 × 1,220 × 2.42 = 35 s plus B 10 × 1,220 × 3.96 = 48 s is the 83 s
pass, so the whole figure is the true one here. Two computers that share a
processor package share its memory bandwidth, cache and boost; two machines do
not — so the excess is read as the rig's until a pieced split between two
machines is timed against a whole pass between the same two (#430's residual).
Until then a piece's figure errs slow, never fast (#430's prices erred fast). Test
`a_queued_piece_is_timed_from_the_answer_before_it`. A forward re-sent after its
link was re-keyed (`ResendOnRefusal`, a 2-10 s wait for the new key) is not
timed on either path — piece or whole pass — since its time is the re-key's,
not the peer's work (`SessionManager::rekeyed_since`, the predicate the resend
waits on; v0.3.282 review). No test of its own: one inline condition.

**A whole hand-off's prompt is FLOORED by what its first tokens took (2026-11-12, #430).**
A split's prompt forwards are timed per (peer, model), but a WHOLE hand-off's prompt
never was — its first token was read only as decode — so the price of handing a
machine the whole model came from a ratio, and #430's processor read a 4,110-token
prompt in 430-590 s against a price of ~170 s and ran out of its 600 s wait.
`remote_generate` now times it at the coordinator (`whole_prompt_floor`: the
first-token wait less the round trip and one step, over layers × tokens, ≥ 1,024
tokens, a warm peer, none of the prompt believed held there) — and a wait that ran
out is a sample too, a right-censored duration: the read took at least the wait.
Each is a LOWER bound, so it is kept as one (`ModelSpeed::whole_prompt_floor_ms_per_layer_token`,
an hour, first-hand only; a wait that came back binds only once a second agrees, at
the lesser — alone it may hold a reload or another reply's work, and a peer priced
out by it is not measured again; a wait that ran out binds alone) and read as one: `parallax::prefill_ms_per_layer(.., whole_model)`
prices `max(floor × tokens, the price)` — never a discount, never for a segment of
the model, which may run on the same machine's card. Rig (TinyLlama, A the header
only, B every part on its processor): the prompt priced 26.9 s took ~102 s, the next (one
sample, waiting for a second) was priced 53.3 s, the third 101.4 s, and took ~102 s;
with B on one processor a 1,702-token prompt ran past the 600 s wait and the next
plan carried a floor of 16.0 ms a layer and token. Prior art: Petals times a prompt pass apart from
a decode step (`forward_rps`, `server/throughput.py`); the floor-not-discount rule of
a peer's own decode timing (#3 (f)).

**Moved from `arch-scheduling.md` § "A node is ranked on warm work only — including this node (2026-09-27)" (rules-file trim):** **A prompt is PRICED by a third figure, `ModelSpeed::prompt_rate`** (a range since #699) — warm forwards, one under `PROMPT_RATE_MIN_BYTES` only a ceiling (BBR's app-limited rule): a load or a round trip scaled to a long prompt priced one route at 17.6 h (#287). **Per TOKEN, from the positions the hidden state carried, never per byte** — a byte figure priced at a nominal width read a 70B's own prompt at 1.88× its time (Q8_0 on the wire, 2026-11-12). **A chain hop's own report prices it, never faster than it states** (#427): **`SharedState::note_hop_report`** believes a `HopTimings` only from a peer of that reply's last plan with the width it ran, once, within `hop_reports::WAIT_FOR` (120 s), over ≥ `LEAST_STEPS` (4) and no longer than the reply's time over its rounds (`expect_hop_reports`, written by `PipelineExecutor::execute` for ≥ 2 peer segments); it becomes `TimedOn::HeldSteps` (`ModelSpeed::note_held_steps`, its own clock): below decode steps timed here, above prompt passes and never under them, the round trip charged beside it, floored at the stated speed as the candidate is built (`NodeCandidate::floor_a_peers_own_word`), and NEVER in `ranking_ms_per_layer` — what is gossiped and sorts holders is what this node timed. **This node's own WHOLE run is priced from what its whole replies delivered** (#3 (j3), 2026-11-13): **`SharedState::note_own_whole_run`** (the one writer, inside `publish_request_trace`: outcome Ok, route `Local`, one local segment over every layer, ≥ 2 tokens) records the reply's time a token after the first under our own id as `WorkKind::Delegated` — the hand-off's unit; read ONLY for this node's whole-model vertex (`parallax::vertex_cost_as`'s `own_whole_run`), never for a segment here. Its PROMPT keeps the price it had (`prompt_decode_price`): the figure has the drafter's guesses in it, ~4x under one pass.

From the rules file (moved 2026-11-29):

- A/B `SWARMLLM_HOP_TIMINGS=0`.
- A/B `SWARMLLM_OWN_WHOLE_RUN_PRICE=0`.

## A split between two machines that could each run the model is measured by restricting BOTH (2026-09-27)

**`swarm_route.pretend_peer_holds` — `{"<prefix>": "4-7"}` — plans as though
that peer held only those shards**, the peer-side sibling of
`pretend_local_holds`, same grammar and 400s (`route_override::parse_holdings`,
`parse_node_prefix`), applied in `gather_candidates` beside `excludes_peer`. It
only SHRINKS the candidate set, so the override's contract holds: the plan is
still the search's, over a smaller input.

**Why it exists.** The spread benchmark had two GPUs (RTX 3070, RTX 4050) that
could each hold a 7B/8B. Every unrestricted plan was one machine — the search is
right to prefer that — so there was no split to measure, and `exclude_nodes`
cannot help (excluding the peer removes it from the split too). Restricting us
to shards 0-3 and the peer to 4-7 leaves the split as the only route. Test:
`restricting_a_peer_to_the_upper_shards_forces_a_two_machine_split`, with the
control that restricting only ourselves does NOT produce that split; red with
the filter removed. ⚠ It is a measurement tool: a plan forced this way is
evidence about what a split COSTS, never about what the router would choose.

## State that belongs to an attempt is keyed by the attempt, never by the request id (2026-09-28)

### What happened

Found by the v0.3.212 default-decision rig (`split_rig.sh failover` with speculation across
computers on, qwen2.5-coder-7b + a qwen2.5-0.5b drafter on the coordinator), before release. B's
worker was killed at the start of its prompt pass; the plan had no standby, the request failed and
the router retried it — under the same request id, as it always does. Then, in order:

1. The failed attempt's drafter read-ahead (`engine_drafter::read_ahead`, a spawned task) was still
   waiting on the drafter's worker. The retry's read-ahead registered a reply channel for the same
   id on the same worker, which displaces the older one (`claim_response_slot`).
2. `ModelProcessPool::draft`'s wait saw its channel close and took it for a dead worker: it EVICTED
   the healthy drafter. `generate` had had the check that tells the two apart since gotcha #180; the
   forward, batch and draft waits never got it.
3. The stale read-ahead then finished, and its guard (`ReadAhead`, added the night before to stop a
   leak) ran `release_request_kv(request_id)` — which is a fan-out to EVERY worker. It emptied the
   retry's cache on the TARGET's own segment worker, so the retry's first guessed round was refused
   ("this computer no longer holds the conversation", position 557) and the salvage returned one token
   as a 200.

### The rule

Anything scoped to one attempt is keyed by that attempt. `engine_drafter::draft_key()` is a fresh
UUID per speculating attempt, shared by its `ReadAhead` and `EngineDrafter`; each releases only that
key when dropped, so no attempt's release reaches another's state or the target's. And
`ModelProcessPool::reply_channel_closed` is now the ONE place a closed reply channel is judged —
superseded → plain error, closed → evict — used by generate, forward, batch and draft
(`docs/invariants/memory.md`).

### Verified

The same rig on the rebuilt binary: 0 drafter evictions, 0 lost conversations, takeover reply full
length (119/120 rank-1 vs llama.cpp, = control). Test
`a_superseded_draft_leaves_the_worker_for_the_call_that_superseded_it` is red with the supersede
check removed. What remains is separate: with the drafter resident the plan still had no standby
(FUTURE_WORK #140), which is why speculation ships off by default in v0.3.212.

### What a change must keep

Before keying anything by `request.id`, ask whether a retry of the same request could hold it at the
same moment — and whether a release keyed that way reaches workers you did not mean.

**From the rules file (moved 2026-10-02):**

The router retries a failed request under the SAME id, and the old attempt's
spawned work can still be running. Anything scoped to one attempt — the split
drafter's cache is the worked example (`engine_drafter::draft_key`, released by
the attempt's own `ReadAhead` / `EngineDrafter` on drop) — gets its own key.
Keyed by the request id, the dead attempt's read-ahead displaced the retry's call
(which evicted the drafter) and its release, which fans out to EVERY worker,
emptied the retry's target segment: a one-token reply returned as 200 (#749).
**A release keyed by request id reaches every worker, not just the one you meant.**

→ `docs/invariants/scheduling.md` § "State that belongs to an attempt"

## A split none of which is ours is LED by its head, never driven from here (2026-10-02)

**The defect it closes** (FUTURE_WORK #143, measured 2026-09-28): a requester
holding none of a split model sat inside every token's round trip. The tail
answered it, and it started the next token at the head, so a Thailand request
split among European peers 20 ms apart ran at the Thailand↔Europe loop. On the
default n-gram path it was worse: a guess-check round is star-shaped
(`forward_verify_through_segments` visits each segment through the
coordinator), so a plan of N remote segments paid N of the requester's round
trips per round.

**The rule.** `remote_generate::delegation_eligible` is the single answer to
"is this request handed to its head to lead?" — several segments, none of them
ours, the head advertising `features::DELEGATED_SPLIT`, prompt privacy off, our
private mode off, no `swarm_route` override, no LoRA/vision/TP. It runs FIRST in
`execute_distributed`, ahead of DSD and the n-gram loop, because each of those
would put the loop here. The head runs it as an ordinary request of its own router
(`dispatch::remote_generate::handle_delegated_split`), so chaining, n-gram and
drafter speculation, the continuous stream and segment failover all apply there
unchanged — the drafter, the n-gram loop and failover are `PipelineExecutor`
methods and move with the loop.

**What the delegate must keep** — `RoutePlanOverride::lead_here`, read at
candidate gathering, the one place a candidate is admitted:
- **No peer leads.** `can_be_first` is cleared on every peer, so the DP's source
  filter, the greedy first-segment narrowing and `delegation_target`'s
  whole-model hand-off all refuse a peer for layer 0. The requester applied its
  plaintext-prompt trust bar when it picked the head; a different head would read
  the prompt unvetted, and a whole-model hand-off would delegate twice.
- **No peer stands by for segment 0** (`standby_may_take`), for the same reason.
- **Its local segments are the swarm's work** (`pipeline::worker_requester` →
  `Requester::Swarm`), within the contribution level. Four sites hardcoded the
  owner because the router used to see only this node's API requests; the
  verify helper now takes the requester as a REQUIRED parameter.

**One id per attempt, and the gap a recovery needs.** The hand-off travels under
its own id (`try_delegated_split` mints it; gotchas #180/#229): after a fallback
this node sends ITS forwards to the same delegate under the request id, and a
router retry may delegate again, so a cancel of the abandoned hand-off — sent on
every failure — and its late tokens must not be able to name either. Between two
tokens a delegated stream waits `INTER_TOKEN_TIMEOUT` plus one whole-model decode
deadline: the delegate may be waiting out its own segment's and failing over.
Under `lead_here` the greedy fallback REFUSES where it would otherwise fall
through (narrow-if-non-empty is right only where a refusal fails the request; here
the requester runs the plan itself), and `detect_tp_groups` admits to a layer-0
group only a peer that may lead.

**Reading a failure.** A delegate's error may name a peer IT chose, so the
requester retracts no claim and bars nobody on it, and the reply's pace is the
plan's, not the delegate's — no speed sample. Before any token arrives, any
failure falls back to running the same plan here (`try_delegated_split` returns
`Ok(None)`); after, it is the request's failure, as for a whole-model hand-off.

**A decline is remembered, and priced (2026-10-29, #372).** Since #3 (a) the
planner prices a chain as LED by its head, so a plan may be chosen only because
someone else would drive it. Field case, v0.3.261, Llama-3.3-70B: the planner
chose `aa3d1e66 [0,70) → 99aafc41 [70,76) → 96842635 [76,80)` priced as led by
the Australian RTX 3060 (it holds all 80 layers, advertised `max_hostable_layers=80`,
70 loaded and room for 24 more). The head declined within a second, its own
memory check refusing 36,798 MB against a 32,620 MB live budget, and this node
drove the three far machines itself: 0.95-1.42 tok/s, where the plan through
this node had answered at 1.97-2.29 the day before. Nothing remembered the
decline, so all 16 requests of the 3-vs-7-guesses probe repeated it (logs
`~/swarmllm-70b/out/ab70guesses_*`). **`SharedState::peer_may_lead`** is now the
one question both readers ask — advertising the features AND not having
declined this model lately (`daemon::state::declined_leads`, keyed per (head,
model): 5 min after a decline, doubling to 60 while it keeps declining, as
Envoy's ejection grows; forgotten when it leads a split). The request that
meets the decline still drives the plan it has: re-planning inside it would
need the router to retry a class it does not, and a decline on the third
attempt would then fail a request that today completes. Tests
`a_head_that_declined_to_lead_is_not_handed_the_model_again` (hand-off),
`a_head_that_declined_to_lead_is_not_priced_as_leading_the_model` (planner),
both red under `SWARMLLM_DECLINED_LEADS=0`. Why the head declined: its planner
counted its idle `[0,70)` worker's memory whole on top of a budget that is 70% of
what is free — `docs/invariants/memory.md` § "What the unload gives back is
counted as the spawn will read it" (#372).

**Only a refusal about the head is a decline (pre-release review of v0.3.262).** The first cut noted a decline for ANY error before the first token. A head's error arrives as text and is reclassified (`reclassify_flattened_error`), and several are about the request, this node or the link: a carried route the head would not plan under (`DELEGATED_SPLIT_ROUTE_REFUSED`, per request), a prompt over a chain member's context, a validation error, `No peer_id_bytes` / a failed send here, a first token late behind a cold load (`PeerUnresponsive`, which `peer_outliers` answers). Any one of them passed a healthy head over for 5 min to an hour and drove every request of the model from here meanwhile — the 0.95-1.42 tok/s shape #372 removed. **`declined_leads::is_a_decline_to_lead`** now decides, and the one writer (`SharedState::note_head_declined_to_lead`) requires the error: `ServiceUnavailable` / `LocalMemoryUnavailable` (the field case arrived as "Service unavailable: … needs about 36798 MB", `~/swarmllm-70b/out/ab70guesses_*`) or `DELEGATED_SPLIT_NOT_LED`; anything else passes nobody over. Missing a decline costs one request a second's wait, as before #372; a wrong one costs up to an hour of a driven plan, so the list is the head's own refusals only. Tests `only_a_refusal_about_the_head_passes_it_over` (each class as it arrives off the wire) and `a_head_that_declined_to_lead_is_not_handed_the_model_again` (a refused route leaves the head eligible).

**A conversation with a picture is led there too (2026-12-24, FUTURE_WORK #741).** Every fast path refuses a picture
(`request_disqualifies_fast_paths`), so a model wholly on other computers wrote its reply one word a round trip from here:
at most 7.7 tok/s to Australia, 4-5 to Europe, whatever their cards can do. The hand-off now carries the pictures' ROWS
(`DelegatedSplit::pictures`, base64 in the JSON message, each with its turn), as `PipelineExecutor::pictures_for_the_head`
gets them: kept, read here, or read by a holder of the reader. Rows and not the pixels, because the asker has them anyway
and the head need not hold the reader. The head puts them back into their turns (`put_the_pictures_back`), each checked and
written again (`pipeline::rows_as_taken_in`, the same check an answered picture gets), and a picture with rows is never read,
keyed by its pixels or fetched a reader for. **By the headers first** (security review, 2026-12-24): every turn, every picture's
stated rows and width (`rows_bytes_as_stated`) and what all of them unpack to (`MOST_ROWS_BYTES_HANDED_OVER`, 16 MB) are
held before one is unpacked, off the runtime's threads: 16 pictures of zeros are a few KB on the wire and were 0.9 GB here.
A head that runs the model from a whole file (`local_executor_serves`) sends a picture down the split road, or it would
describe a picture it was never shown.
- One remote segment is enough (`delegation_eligible`): the whole-model hand-off sends a prompt as text.
- Only to a head of v0.3.359 or later (`may_hand_a_picture_to`) reached without a relay (`reached_without_a_relay`): a relayed
  envelope writes its bytes as JSON numbers, past what a message may be. Rows and words over 4 MB less 64 KB: run from here.
- **Never priced as led** (`request_may_be_led_by_its_head` is false for a picture): the bar is a release, which the planner's
  feature question cannot ask, and an unasked price is only too high.
- No guesses are made here for it: the small model here cannot be shown the picture.
- The delivery deadline counts the rows' bytes, twice over (`ack_deadline_with_payload`).
Tests `a_conversation_with_a_picture_is_led_where_the_model_is`, `pictures_handed_over_go_back_into_their_turns`.
A/B: `SWARMLLM_DELEGATE_SPLIT=0`.

**What it costs, knowingly.** Petals keeps the client in the loop precisely so it
can replay a failed server's input history to a replacement (arXiv 2209.01188 §
3.2; its servers also push activations straight to the next server, our
chaining). Delegation moves that replay to the delegate: a failed C or D is
still taken over, but losing the DELEGATE mid-reply loses the request, exactly
as losing the one peer of a whole-model hand-off does. Parallax (arXiv
2509.26182) runs the loop as a ring with the client outside for the same latency
reason.

**Tests**: `a_request_delegated_to_us_is_led_here_and_never_handed_on`
(scheduler; fails with the `lead_here` clause removed — the peer then runs the
whole model), `a_split_none_of_which_is_ours_is_led_by_its_head_and_only_that`,
`a_delegated_requests_local_work_is_the_swarms`, and the wire pair in
`swarmllm-types` (`a_whole_model_hand_off_carries_no_delegation_on_the_wire`).
Rig: `examples/split_rig.sh remote` (`REMOTE_NODES=2|3`, `DELAY_A=ms`), A/B in
one binary with `SWARMLLM_DELEGATE_SPLIT=0`.

**From the rules file (moved 2026-10-02):**

**`remote_generate::delegation_eligible` is the single answer** — several
segments, none ours, head advertising `DELEGATED_SPLIT`, no privacy / private
mode / `swarm_route` / LoRA / vision / TP — and `try_delegated_split` runs FIRST
in `execute_distributed`. The head runs it through its own router under
`RoutePlanOverride::lead_here`: **no peer may lead or stand by for segment 0, and
nothing is handed on** (cleared `can_be_first`, read by every path that assigns
layer 0). Its local work is the swarm's: **`pipeline::worker_requester`**, never a
hardcoded `Requester::Owner`. A delegate's SENT error blames no one; before any
token, the same plan runs here instead. A delegate SILENT before its first token
(never acknowledged, first-token deadline, gone) is barred from the request where
the silence is read, and `try_delegated_split` never drives a plan naming a barred
computer (`plan_names_a_barred_peer`): the error goes to the router, which plans
again without it (#617 (b), § "A peer that went silent is barred from the retry").

→ `docs/invariants/scheduling.md` § "A split none of which is ours is LED by its head"

**Moved from `arch-scheduling.md` § "A split none of which is ours is LED by its head (2026-10-02)" (rules-file trim):** **A head's decline is a fact about the head** (2026-10-29, #372): **`SharedState::peer_may_lead`** — it advertises what the request needs AND has not declined this model lately (`daemon::state::declined_leads`: 5 min, doubling to 60 while it keeps declining, forgotten once it leads) — is the one question, asked by `delegation_eligible` AND the planner's led pricing (`RingFacts::leads_splits`); a decline before any token is noted by `try_delegated_split`, never for a reader who left, and only a refusal about the HEAD (**`declined_leads::is_a_decline_to_lead`**, required by the one writer `note_head_declined_to_lead`: its memory or worker, or not holding the first layers — never a refused route, a too-long prompt or a send that failed here; v0.3.262 review).

## A requester guesses for the split its head leads (2026-10-20, #318)

**The gap.** A led split guesses with what the HEAD holds — usually nothing better than prompt
lookup — while the user's machine, which handed it over, often holds a small model of the family
whole. Driving the split from the user instead uses that drafter but puts the user↔head trip into
every pass. Measured on the remote rig (`~/swarmllm-318/drive318.sh`: Qwen2.5-Coder-7B over two
processor nodes, the requester holding none of it and Qwen2.5-0.5B whole, every link 206 ms):
led without guesses 1.27-1.31 tok/s, driven with the drafter (α 0.65-0.67, γ 2) 1.10. The trip
cost more than the guesses earned.

**The design.** The head leads, and waits for a guess only where the wait pays (below, 2026-10-21).
The requester follows the reply as it
streams in — it receives it anyway — and drafts ahead of it with its own drafter
(`pipeline::requester_guesses`: `EngineDrafter::follow` + `draft`, a chunk of `guesses_per_check`
at a time, kept up to four checks' worth ahead), sending each window to the head
(`SwarmMessage::RequesterGuesses { request_id: the hand-off's wire id, after, tokens }`). Each
pass the head's loop (`ngram_only_spec`) takes the newest window's guesses past its reply where
the window's overlap equals what it produced since `after` (`RequesterGuesses::guesses_after`),
else prompt lookup, else a one-token check. A late window costs rows, never a token: a guess is
kept only where the target's own sample equals it (SpecExec), at any temperature. A window stays
good across passes while the reply agrees with it, so the requester drafts past the reply rather
than once per pass. No published system does this (prior-art search 10-20); its parts are AMUSD's
rollback, PEARL's post-verify drafting and PipeInfer's handling of a stale run. "Speculation at a
Distance" (arXiv 2606.25091) prefers a drafter beside the target over a client's — the
alternative here is a head with none.

**What a change must keep:**
- **Wait for a window only where it pays** (2026-10-21, #318 (a); it was "never wait"). On the
  real TH↔AU run 65 of 109 passes checked one token: no fresh window was there, because the
  requester's drafter took 200-450 ms after a miss. Where neither the requester's window nor
  prompt lookup has anything to check, the loop asks the slot when the next window is due
  (`GuessSlot::window_due_in`: the requester's turnaround this reply — from the reply reaching a
  length to the window drafted from it arriving, the median of the last 8 — less the time since
  the reply reached its current length; `None` before any window arrived, or while the newest
  already answers the reply) and waits for it only while `W < E·(P_1 + α·P_g)/(1 + α·E) − P_g`
  (`ngram_only_spec::worth_waiting_ms`; `P_1`, `P_g` the fitted check cost at 1 and γ+1
  positions, `E = expected_tokens_per_round(α, γ)`), up to that bound, waking on the window
  (`GuessSlot::wait_for_window`, a `Notify` the offer wakes). The derivation: going now runs a
  one-token pass, during which the window lands, and it still counts at probability α (its
  first guess = the token that pass chose) — so the two choices compare as `E / (W + P_g)`
  against `(1 + α·E) / (P_1 + α·P_g)`. **The plan's first rule, `W < P·(E − 1)`, was too eager**:
  it treated the one-token pass as throwing the window away. TH↔AU's figures (`P_1` 550, `P_g`
  600, α 0.6, γ 2): ~220 ms allowed, not ~530. The bound is always under `P_1` (tested), which
  is what "the window lands during it" rests on. Unknown cost, γ = 0, or a requester whose waits
  ran out three more times than they paid (`GuessWaits::given_up`): no wait. No published
  system waits for a drafter a round trip away (AMUSD, PEARL, SwiftSpec keep it beside the
  checker; searched 2026-10-21). The completion line reports `guess_waits`, `guess_waits_paid`,
  `guess_waited_ms`, and why it did not wait: `guess_wait_asked` (passes with nothing to check),
  `guess_wait_untimed` (no window to time), and the recent medians `guess_due_ms` /
  `guess_bound_ms`. **It pays only with the requester NEAR the head and the tail far**: on the
  card-tail rig (10-21, every packet 206 ms, the requester as far as the tail) it never waited in
  ~60 one-token passes a reply — the bound was ~160-175 ms (`P_1` ≈ 348, a 4-guess check ≈ 440,
  α 0.62-0.68) and a window cannot come back sooner than a round trip. A/B
  `SWARMLLM_HEAD_GUESS_WAIT=0`; tests
  `the_head_waits_only_for_a_window_due_soon_enough_to_pay`,
  `the_bound_is_where_waiting_stops_beating_a_one_token_pass` (both policies simulated: waiting
  wins at 0.8× the bound and loses at 1.2×), `the_wait_ends_on_a_window_or_its_deadline`.
- **The reply's ids.** The head's stream carries text; a drafter reads ids. The loop records each
  token in the request's slot BEFORE it emits it (`GuessSlot::record`, the first token too), and
  the task streaming the reply attaches the new ones to the next `StreamingToken`
  (`reply_ids: Option<ReplyIds{from, ids}>`, `take_unsent`) — retained with it, so a resend
  carries them. The requester puts them together in order and drops ids past a gap
  (`ReplyIdFeed`): it follows the reply whole or not at all.
- **Shared noise.** The requester picks the seed and sends it with the hand-off
  (`DelegatedSplit::guesses = GuessesAsked { coupling_seed, prompt_tokens }`); every sample the
  head's loop draws for the reply — prompt lookup's rounds and one-token checks included — uses
  it, keyed by absolute position, so a close drafter reproduces the SAMPLE. Only where the head
  read the prompt as the same number of tokens; otherwise the guesses are checked uncoupled.
  Fixed guesses lose nothing to coupling: each is kept with its probability either way.
- **Trust.** A window is taken ONLY from the peer that handed the reply over (its authenticated
  peer id, recorded when the slot is opened) and only while the reply runs (the slot's guard drops
  with `handle_delegated_split`); at most `MAX_REQUESTER_GUESSES` (64) ids; never one that claims
  to follow more of the reply than was sent; a window that crossed a newer one does not replace it;
  each id is checked against the vocabulary before it is embedded (`requester_drafts`). A forged or
  wrong window can waste rows, never change a token — and only the requester's own reply's. The
  requester in turn takes no more ids than the reply's `max_tokens` (`ReplyIdFeed`), and its
  drafter refuses an id outside its own vocabulary (`EngineDrafter::draft`), which ends the
  guessing — a lying head only slows itself. Behind the head's vocabulary cut, every first
  segment refuses an id its embedding table has no row for (`model_worker::wire_token_ids`, the
  one reading of a forward's ids, single and batched): a card's row gather checks nothing, and
  its kernel's assert ends the worker for everyone on it. That gap predates the guesses — any
  coordinator chooses the ids it sends a first segment (security review of #318, 10-20).
- **The stream is HANDED its slot.** The requester chooses the wire id, so a second hand-off can
  name one already open here: `RequesterGuessSlots::open` refuses an open id (that reply goes on
  without guesses) and `stream_reply_to_requester` takes the slot as a required argument, never
  looking one up by the wire id — a lookup would hand the second requester the first reply's ids
  (found in the in-session review, 10-20). The loop finds its slot by the head's OWN fresh id
  (`for_led`).
- **Wire.** Bit 28 `REQUESTER_GUESSES`: the requester offers guesses and sends windows only to a
  head advertising it; the head attaches ids only to a reply that asked. The bit is NOT in
  `features::ALL`: a head advertises it only where it would open a slot —
  `daemon::state::requester_guesses::takes_guesses`, the one answer both ask
  (`health::monitor::advertised_features`). Advertised unconditionally, a head with speculation
  off made every requester load a drafter and read the prompt ahead for nothing (security review
  of #318, 10-20; test `a_head_with_speculation_off_does_not_advertise_taking_guesses`). New fields are
  `skip_serializing_if`, so an older peer sees the bytes it always did. The message is relayable
  like the hand-off it belongs to.
- **The head checks only as many guesses as pay for their positions.** A guess is free to
  the requester and NOT to the head: each checked position is a row through every segment. On
  processors a row costs about half a one-token pass (the 10-20 rig: one-token checks ~0.84 s a
  pass, checks of 3-4 guesses ~2 s, 59% kept — the guesses broke even with none). So the loop
  fits the check's cost to the positions it carried (`dsd_controller::CheckCost`, the line DSD's
  own controller fits) and the guesses' acceptance (`AcceptanceEstimate`), and asks
  `best_gamma_for_check` how many to check next — zero is an answer, and then the reply runs as
  a led split with none. Where the tail is a graphics card a row is nearly free and the count
  climbs to `guesses_per_check`. The fit is the head's own measurement, so the requester cannot
  push it. A/B `SWARMLLM_HEAD_GUESS_GAMMA=fixed` (always `guesses_per_check`); test
  `the_head_checks_as_many_guesses_as_pay_for_their_positions`.
- **Where it stands aside.** A continued reply (`InferenceRequest::continuation`) takes no
  guesses — its positions are not the ones the requester follows. A head whose owner turned
  speculation off opens no slot, and a head that takes none (that, or one running DSD with its
  own drafter) records no ids: the reply's first token reaches the requester without any, and
  the requester stops drafting there (`GuessingAhead::hear`) — a head that takes guesses records
  every token before it emits it, so its first always carries one. A head with its own drafter runs DSD first, as before. The
  prompt-lookup payoff gate is bypassed for a reply with guesses and the reply's result is not
  recorded into it: the payoff measures prompt lookup, not a model.

**Tests**: `a_window_is_taken_only_from_the_peer_the_reply_is_for`,
`an_oversized_or_impossible_window_is_refused`, `a_window_that_crossed_a_newer_one_does_not_replace_it`,
`the_reply_ids_go_out_once_in_order`, `a_slot_closes_when_its_reply_ends`,
`a_second_reply_under_an_open_id_gets_no_slot` (`daemon::state::requester_guesses`); `a_guess_outside_the_vocabulary_is_never_checked`
(`ngram_only_spec`); `the_reply_ids_are_put_together_in_order`, `the_reply_ids_stop_at_the_replys_length`,
`guesses_the_reply_agrees_with_are_kept_and_the_rest_dropped`, `a_window_is_cut_to_what_a_head_takes`,
`a_head_that_does_not_take_guesses_is_never_offered_them`, `a_head_whose_first_token_carries_no_ids_is_not_guessed_for`
(`pipeline::requester_guesses`); `a_forward_naming_a_token_the_table_has_no_row_for_is_refused`
(`model_worker`); the wire
pair in `swarmllm-types`. A/B in one binary: `SWARMLLM_REQUESTER_GUESSES=0` on the requester.

### A route instruction goes to the head with the request (2026-10-21, #318 (b))

**The gap.** Any `swarm_route` instruction switched the hand-off off
(`request_may_be_led_by_its_head`: "a peer delegated to us carries `lead_here`"), so a led split
could not be measured through chosen peers — the TH↔AU run above was led only because the
requester did not yet trust the far peer with the prompt, and its "driven" arm, sent with an
override, measured the driven path again.

**The design.** Only `lead_here` keeps a request here now. Any other instruction travels with the
hand-off (`DelegatedSplit::route` = `route_override::carried`, unchanged) to a head advertising
`features::CARRIED_ROUTE` (bit 30, in `ALL`), which plans under it read from its own side
(`route_override::led_override`): a `peer_holds` entry naming the head (the first, as everywhere) is
what the head pretends to hold; `requester_holds` — what the requester pretended about itself —
goes FIRST in the head's `peer_holds`, for the authenticated sender's id, so it decides for the
requester as it did there (a requester that said nothing is `Everything`); exclusions go on as
they are. **Every part only shrinks**: the entry naming the head stays in `peer_holds` too, since
a short prefix may name other machines, and dropping it would lift their restriction (test
`a_carried_route_never_lifts_a_restriction`). A route excluding the head, leaving it nothing,
naming a node by anything but a 4-64 character lowercase hex prefix, naming more than 64 per
list, or a range of shards that ends before it starts (the request API refuses one; the wire does
not, and one naming the head read as "holds nothing" — security review, 2026-10-21) is refused before the reply is registered (`DELEGATED_SPLIT_ROUTE_REFUSED`), and the
requester runs the plan it has, as for any refusal before a token. **One answer for "may this head
lead it"**: `remote_generate::features_a_head_needs` (`DELEGATED_SPLIT`, plus `CARRIED_ROUTE` for a
request with an instruction), asked by `delegation_eligible` AND by the planner pricing a chain as
led (`PromptPlan::head_features` → `RingFacts::leads_splits`), so a chain is never priced as led by
a head the hand-off then passes over. The head's `delegation: submitted` line says
`route_carried`. What it cannot do: make a head lead a model whose first layers it does not hold,
or reach any request but the one it came with. Tests `a_head_plans_a_carried_route_from_its_own_side`,
`a_route_the_requester_could_not_have_planned_is_refused`, the wire pair in `swarmllm-types`.

**A head that guesses its own way is not guessed for again, for that model (2026-12-02, #539).** The bit
`REQUESTER_GUESSES` is a NODE's, but whether its head loop reads a requester's windows is decided per model: only
`ngram_only_spec` does, and a head guessing with a drafter it chose for the model answers without the reply's ids.
`GuessingAhead::hear` already stopped the requester at that first token, but nothing remembered it, so every hand-off
of the model loaded the drafter here, read the prompt ahead and asked for a drafter to be fetched
(`note_split_wanting_a_drafter`) — the waste `takes_guesses`' configured-drafter rule exists to prevent, reached by
another path. Seen on the .324 tier sweep: Qwen3-30B-A3B handed to Australia three times, Qwen3-1.7B loaded on this
card each time (2.4 GB), no window sent. Now the reply stream notes a first token without ids
(`SharedState::note_head_took_no_guesses`) and one with them (`note_head_took_guesses`), and
**`SharedState::head_takes_requester_guesses`** — the bit AND no recent decline for this model — is the one answer
`requester_guesses::start` asks before anything else. The wait is `declined_leads`' (5 min, doubling to an hour while
the head keeps declining, forgotten when a reply comes with ids), keyed by head and model. Prior art: Linux's TCP Fast
Open blackhole detection (`tcp_fastopen_blackhole_timeout_sec`) stops offering Fast Open after a failure for a period
that doubles while it fails again right after re-enabling, and resets once it works. Verified on the live node
(12-02 06:31-06:36Z, `~/swarmllm-gate/guessdecl_1202/`, main's CUDA build, the 30B-A3B asked three times): the first
hand-off guessed and noted the decline (`asked_again_in_s=300`); the second and third went to the same head with no
"guessing for the split handed to its head" line, the request leaving 35-40 ms after the plan against 129 ms with the
drafter looked for. Test `a_head_that_took_no_guesses_is_not_guessed_for_again_for_that_model` (red with the bit
alone). A/B `SWARMLLM_GUESS_DECLINES=0`.

From the rules file (moved 2026-11-29):

- **A requester holding a drafter guesses for it; the head waits for a window only where it pays (#318).** `pipeline::requester_guesses::start` offers guesses (`DelegatedSplit::guesses`) only to a head advertising `features::REQUESTER_GUESSES` (bit 28) — NOT in `ALL`: advertised only where `requester_guesses::takes_guesses` says the head would open a slot, the one answer both ask.
- The n-gram loop records every token BEFORE emitting it (`StreamingToken::reply_ids`); a continued reply takes none.
- The head checks only as many guesses as its fitted check cost says pay (`ngram_only_spec::choose_guess_gamma` → `dsd_controller::best_gamma_for_check`; zero is an answer).
- The stream is HANDED its slot (`OpenSlot::slot`), never finds one by the wire id.
- **`remote_generate::features_a_head_needs` is the one answer to what a head must advertise** (`delegation_eligible`, and the planner's `PromptPlan::head_features` → `RingFacts::leads_splits`); template variables need `TEMPLATE_VARS` (bit 37, #391).

## A split checks a tree of guesses (2026-10-20, #134)

**The gap.** Over a long link a check costs a round trip whatever it carries, and a chain keeps
only the guesses before its first miss. Measured TH↔AU (2026-10-20, a 7B split between this
machine's RTX 3070 and a peer's RTX 3060, ~385 ms apart): no guessing 1.96-2.29 tok/s, rounds of
chains 3.6-8.9, the continuous stream 5.0-12.6 — every pass paid ~400-465 ms fixed and 4-18 ms
for each row it carried. A tree keeps the longest run along whichever branch the model takes, for
the same round trip (SpecInfer, SpecExec, Sequoia, EAGLE-2).

**The design.**
- **What a check carries.** Rows are `[kept tokens read again, the token the last check chose,
  the guesses]`; `LayerForward::draft_parents` gives each row's parent among the forward's rows
  (0 = the cache's last position, k = row k − 1). Trailer `0x10`, last in the frame, bound in
  the AAD, at most `draft_tree::MAX_TREE_ROWS` (512); a malformed one is REFUSED, never read as a
  chain — a tree read as a chain attends every row to its siblings and answers plausibly and
  wrongly. Sent only where `pipeline::tree_check_possible`: every peer segment advertises
  `features::DRAFT_TREES` (bit 29, in `ALL`) and the tail walks. A chained hop hands the shape on.
- **Every segment** reads it through `SplitModel::with_draft_tree`: row i rotated at
  `index_pos + depth(i)` (`layers::RowPositions`), attending the cache plus its own ancestors
  (`DraftTree::rows_for`), on standard attention (the card's flash kernel takes causality as a
  flag), never as a CUDA graph. A layer keeping keys by position or one state per request — a
  sliding window, another layer's cache, MLA, a recurrent state, a picture's spans — refuses it
  up front (`SplitModel::draft_tree_refusal` → `Validation` from `draft_tree_to_apply`), and the
  coordinator checks chains for the rest of the reply, every segment cut back to where it was.
  The families are asked first (`ModelArch::reads_draft_trees`, an allowlist: Llama, Qwen2,
  Phi3, Mistral, Glm4 — the target's and the drafter's, which grows its tree the same way).
- **The tail walks it** (`sampling::walk_verified_tree`): sample at the row before the guesses,
  descend to the child carrying the sample, repeat. A node's children carry distinct tokens, so
  "keep the child equal to the target's own draw" is SpecExec's rule along one path — exact at
  any temperature. Shared noise is keyed `index_pos + 1 + depth(row)`, as the drafter grew it
  (`base + depth(parent) + 1`).
- **After a check: cut and read again, never gather.** The drafter lays its likeliest path out
  first (`draft_tree::trunk_first`), so the kept path usually IS the first rows: every cache keeps
  the lead rows and the kept rows sitting in place after them (`TreeOutcome::rows_in_place`), is
  cut there by the next forward's `truncate_kv_to`, and the rest of the kept tokens head the next
  check (`TreeRounds::reread`). A gather would need a second trailer and a KV copy in every
  segment (FlowSpec broadcasts a retain set; more wire). While anything waits to be read again,
  the next round MUST be a tree round — a segment that stops reading trees then fails the reply.
- **The drafter grows it in one call** (`SplitModel::draft_tree_after`, the worker's
  `TreeAsk { rows, per_step, grow_for_ms, seed }` → `split::TreeGrowth`): best-first over path
  log-probability in `dsd_tree::STEPS` (8) forwards of the drafter, each expanding the best
  `per_step` unexpanded nodes and queueing their `TREE_CHILDREN` (8) likeliest followers; then its
  cache is cut back to the context. It answers tokens, parents and each node's path
  log-probability (`WorkerMsg::Drafted::scores`). **On a card it ranks the followers where the
  logits are** (`draft::likeliest_rows_where_they_are`, 2026-10-21): `k` picks of each row's
  maximum, each written over with −∞, and only those pairs come back — a Qwen step had read 8 ×
  152K logits (4.9 MB) to the host and scanned each row three times. Measured on the 0.5B drafter
  (`prefill_bench` `SWARM_BENCH_GROW=64,8`, one CUDA process): 64 rows from nothing 208 → 155 ms,
  on a seed 100 → 35 ms. Not where the noise is drawn per row (`coupled`, a sampled reply), nor on
  the processor, where one pass over a row is cheaper than `k`. A/B `SWARMLLM_TREE_RANK=host`.
- **The next tree grows while the check is on its way** (2026-10-20). Grown only before its check,
  a tree put the drafter on every round's path: on the rig, a processor drafter's ~1 s a round
  made trees 0.86× the stream, though they kept twice the tokens a round. So `dsd`'s tree round
  joins the check with a second drafter call (`tokio::join!`) that GROWS ON the tree the check
  carries (`TreeAsk::seed`: the seed's rows read in one forward, their followers queued without
  the children it holds — the queue one call would have had), best-first by path probability from
  the same root: a guess's chance of lying on the reply's path, in this check if it went out, else
  in the next. When the check answers, the part under what the round emitted
  (`GrownTree::after(kept, next, SEED_MOST)`, re-rated from its new root) is the next check's
  tree — with no drafting in its way. It is grown further first only where
  `TreeRounds::grow_before_the_check` says the tokens added outweigh the time added
  (`(1 + grown)/(check + grow) > (1 + seed)/check`). The call beside is given
  `BESIDE_SHARE` (0.85) of the check's predicted time less its recent overrun
  (`beside_budget_ms`); past it a step's guesses are added unread. The check's own time feeds
  `CheckCost`, never the round's. This is the tree version of Speculative Speculative Decoding
  (Saguaro, arXiv 2603.03251), which caches outcomes of a CHAIN and falls back to drafting on a
  miss; a tree holds the outcomes as its branches, and a miss (`seed_misses`) just grows.
- **What is sent is priced, row by row** (`draft_tree::worth_checking`): expected kept =
  Σ calibration · exp(path log-probability) over the top-n guesses by rating (closed under
  parents, so still a tree); cost = the check's fitted `fixed + (lead + n) · per_row`
  (`dsd_controller::CheckCost`, the line chain checks fit); the n maximising (E + 1) / cost is
  sent — none is an answer. The calibration is kept ÷ rated, an EWMA clamped to [0.05, 2], so a
  drafter that over-promises is trusted less. With no slope measured yet, every other round is
  capped at a quarter of the rows so the fit sees two sizes. The tree grown is
  `2 × recent sent`, in [16, 64]. A guess that would run past the reply's room is never sent.

**Measured — and why trees are on only where every segment runs on a card.** First with the
head's part on a processor (2026-10-20, `~/swarmllm-318/drafter318.sh`: a
7B split, B's parts 1-7 on this machine's RTX 3070, A's part 0 and the 0.5B drafter on its
processor, QUIC, every packet delayed for a 385 ms round trip; one CUDA release build per row,
three requests of 160 tokens, the second and third warm):

| tok/s, warm | 4-bit drafter | 8-bit drafter |
|---|---|---|
| tree grown only before its check | 4.20, 4.50 | 4.00, 4.10 |
| tree grown beside its check | 4.86, 5.06 | 4.88, 4.75 |
| continuous stream of chains | 5.03, 5.09 | 5.51, 5.52 |

Before #323's kernels (the drafter's steps 2.5-3.4x dearer) trees beside were 2.81 / 2.74 against
the stream's 4.12 / 4.09. The cheaper drafter gained trees ~80% and the stream ~10-24%, and the
stream still wins: a tree grown beside its check kept 2.9-3.3 guesses a round (warm; 3.5-4.0
grown before it) for one round trip, and still waited 180-245 ms a round for the drafter (385-494
before it), where the stream keeps several chains in flight and never waits for one. A row
there cost the check 10-19 ms on the head's processor. Replies scored against llama.cpp
(`score_trees.out` beside the rig): the stream arms 154-158 of 160 rank 1, worst rank 2.

Then on the REAL link with the head's part on a card (2026-10-21, `~/swarmllm-318/cardtree.sh`,
results in `~/swarmllm-318/cardtree/`): a 7B split, H on this machine (Thailand) holding parts
0-3 on its RTX 3070 and the 0.5B Q4 drafter kept on its processor
(`SWARMLLM_PROCESSOR_MODELS`, this boot's one-CUDA-process rule), the far half on a swarm peer's
RTX 3060 in Australia ~405-409 ms away, direct QUIC; R, a second node here holding only the
header, hands the split to H with the route pinned to those two machines (`R: nodes
970194f1,aa3d1e66` on every arm, the instruction carried, #318 (b)). One binary, the arms
interleaved over two rounds, two replies each:

| tok/s | continuous stream | trees (`SWARMLLM_DRAFT_TREES=1`) |
|---|---|---|
| 160-token reply | 5.05, 5.01, 5.02, 5.05 | 5.66, 5.74, 5.33, 5.59 |
| 28-token reply (ends at its stop) | 4.54, 3.78, 3.82, 3.81 | 3.99, 3.45, 3.52, 3.42 |

A row cost the check 2.3-3.2 ms over a 477-520 ms fixed cost, so a tree carried 28-37 rows
and kept 4.1-4.5 guesses a round (3.68 in one reply), against the stream's α 0.69-0.70.
Weighted by tokens (one long and one short reply) trees are ~6% ahead; over long replies ~11%.
**What still costs a tree round** is the drafter: a seed held the check's outcome in only 3-10
of 29-34 rounds (`tree_seed_misses` 17-20), and a miss grows the next tree from nothing before
the check goes out — 327-416 ms a round waited on the processor drafter, of a ~0.95 s round. A
short reply pays it from its first round, with no seed and an uncalibrated drafter
(`tree_calibration` 0.64-0.87 there against 1.20-1.48 over long replies): that is its loss. Replies
scored against llama.cpp (`score_open.out`): the stream 160 of 160 rank 1; trees 157-158, every
other token llama.cpp's second choice at a near-tie (largest gap 0.076 logits, once 0.345) — the
different shape of the same arithmetic (gotcha #370), not a different reply; the short replies
28 of 28 rank 1 in every arm (`score_notes.out`; prompt tokens 42 and 555, as the node counted).

Then LONGER replies on the same shape the same day (`~/swarmllm-318/longtree.sh`, one 400-token
reply of the open prompt, three per arm, the arms one after the other; results in
`~/swarmllm-318/longtree/`). A 1500-token ask was refused by the Australian peer before any of it
ran — "0 MB available for conversations… short by 14 MB": a reply's reserve is its prompt plus up
to 512 positions (`model_worker::REPLY_RESERVE_POSITIONS`), 1024 for that ask, and the peer's card
had room for one quantum only (warm-ups of 8 tokens passed; `longtree_1500/`). At 400:

| tok/s, 400-token reply | 1 | 2 | 3 |
|---|---|---|---|
| continuous stream (α 0.745) | 6.18 | 6.04 | 5.97 |
| trees | 5.05 | 6.40 | 4.82 |

The trees' replies kept 3.20 / 4.62 / 3.24 guesses a round over 95 / 71 / 94 rounds, 19-30 of
them seeded and 40-52 seed misses, waiting 289-331 ms a round for the processor drafter. The
stream grew with the reply (5.01-5.05 at 160 tokens → ~6.06 at 400; its first chunks are its
cost) and trees did not (~5.5 at both). Scored against llama.cpp (`replies400.jsonl` →
`score_open.out`): the stream 398 of 400 rank 1, trees 395-396, every other token a rank-2 near-tie
(largest gaps 0.191 and 0.121 logits).

**So trees are the default only where every segment AND the drafter run whole on a card**
(`pipeline::every_segment_runs_on_a_card`: this node by `ModelProcessPool::runs_whole_on_the_card`
— a live worker not short of the card; with none yet, `runs_whole_on_the_card_for_a_plan`, below — a peer by `NodeCapability::models_run_on_card`; the
drafter by `runs_whole_on_the_card` on its own worker, live once its prompt is read; logged as
`drafter_on_card` on `DSD: request complete`), and the stream elsewhere;
`SWARMLLM_DRAFT_TREES=1` / `=0` forces either (`dsd_tree::trees_wanted`). With the drafter on a
processor trees won at 160 tokens and lost at 28 and 400 — not a default. On a card the eight
forwards a missed seed waits for take ~40 ms instead of ~300; that shape is the default by
PROJECTION, unmeasured: this boot barred two processes on one card. **Owed before the release
that carries it: a card head with its drafter on the card, against the stream, at 160 and 400
tokens; if trees do not win there, the default goes off.** ⚠ Correction (the same day,
6057274f said otherwise): a card head's drafter is on the card only where the target's layers
leave the card room. That day a CARD plan was never cut to make it some, so a large model filling
the head's card sent the drafter to the processor and its reply took the stream. Since 2026-10-22
it is cut (#275 (4), § "A split leaves room for the model that guesses for it"); what is left is a
segment ALREADY loaded, which keeps its layers until its next cold load.

**A missed seed is regrown only as deep as pays, and trees are the default only over a long
link (2026-10-21, #134 (a)).** The schedule model (`examples/tree_schedule_sim.py`, Sequoia's
positional acceptance, within ~10% of TH↔AU) priced each shape at 400 tokens: over 425 ms every
schedule lands within ~15% of the others (card drafter: tree rounds 7.18, chain stream 7.32,
stream of trees 8.00), but over 20 ms eight drafter forwards before a ~30 ms check put tree rounds
at 0.45× the chain stream (21.7 vs 47.6), and a regrow sized by what it buys recovered most of it
(41.0). `TreeRounds::grow_size` sizes it (1, 2, 4 or 8 forwards: the most tokens per ms of the
round, from the check's fitted price, the drafter's measured forward and `level_acceptance`, a
censored geometric estimate in which a walk that stopped at a leaf is no miss). Rig
`~/swarmllm-318/regrow318.sh` (QUIC netns, B: 7B parts 1-7 on this card, A: part 0 + the Q4
0.5B drafter on the processor, trees forced, 160 tokens; tok/s of the 2nd and 3rd replies, the
1st carries the load):

| link | sized regrow | eight forwards (`SWARMLLM_TREE_REGROW=fixed`) | chain stream |
|---|---|---|---|
| 20 ms | 11.90 / 11.12 (3.2 / 3.0 forwards a regrow) | 7.33 / 7.48 (8.0) | 15.84 / 16.24 |
| 300 ms | 5.54 / 5.40 (5.5 / 5.6) | 5.12 / 5.34 (8.0) | 6.00 / 6.03 |

+57% over the short link, +4% over the long one, and with the drafter on the processor the
stream still wins both — as the default already had it. Each new test fails with its mechanism
removed (no deepest-first choice, a leaf counted as a miss, no distance gate). **Trees are
therefore the default only where the farthest peer segment is `TREES_LEAST_ROUND_TRIP_MS` (300)
or more away** — near chains (#192) are exactly the short links where they lose. **The distance
is the least round trip measured** (`metrics.network_coord_samples`'s window minimum, as the
coordinate and the near chains read it), never `PeerInfo::round_trip_ms`: on the rig's first
request that smoothed COST read 2,500-5,000 ms on a 20 ms link (forwards up to 256 KB feed it,
transfer and a loading peer included, gotcha #446), so the first request of a short link would
have taken trees (`a_plan_is_as_far_as_the_least_round_trip_measured_not_its_smoothed_cost`, red
on the cost reading). Re-run on the rig (`~/swarmllm-318/distance318.sh`, default settings): the
first request read 22 ms over the 20 ms link (2,500 before), and nothing over the 300 ms link —
no sample yet, so not far — then 21 and 301. **The card-drafter rig (2026-10-22, the first boot
that allowed two card processes; `~/swarmllm-318/cardrig247.sh` on the v0.3.247 release binary)**:
a 7B split over the real TH↔AU link (shards 0-3 and the 0.5B fp16 drafter on this machine's card,
layers 14-27 on an RTX 3060 ~405 ms away), arms alternating by node start — stream
(`SWARMLLM_DRAFT_TREES=0`), trees (the default), stream, trees — four replies a length each,
`drafter_on_card=true` on every line. Trees: 8.80 / 9.53 / 6.68 / 8.63 tok/s at 160 tokens (mean
8.41; the 6.68 a first request) and 9.95 / 9.05 / 9.69 / 8.76 at 400 (9.36); the stream: 5.88 /
5.92 / 6.05 (5.95; its first request refused — gotcha #931) and 6.42 / 6.59 / 6.58 / 6.32
(6.48). **+41% and +44%: the default stands.** Tree rounds 26-70 a reply, 4.7-5.3 tokens kept a
round, 33-49 rows. The replies differ (trees "a device that maintains…", the stream "a household
appliance designed…") at a near-tie: scored against llama.cpp
(`examples/score_against_reference.py`), every reply is rank-1 at 394-397 of 400 tokens, worst
rank 4, largest gap 0.21 (trees) / 0.05 (stream). What could widen trees further: fewer seed
misses (10-35 a reply), a tree STREAM (several trees in flight; weighed in
`docs/plans/large_model_splits.md` § "Draft trees"). #275 (4) — a card plan leaving its drafter
room on the card — is built (§ "A split leaves room for the model that guesses for it").

**A tree step pays for its tree once, and grows wide beside its check (2026-10-22, Track A).**
Where a tree round's time went on TH↔AU (`~/swarmllm-318/cardfill275q8.sh`'s default arm, 192
checks timed at their receipts): a round of 608-654 ms was ~485 ms in flight and 130-168 ms (mean)
HERE, waiting for the drafter — a seed that missed the outcome on 32-51% of rounds, was sent as it
was on 12-23%, and was grown ~8 forwards before the check on the rest. `prefill_bench` on this card
(idle, live node stopped): a tree forward paid 6 ms (0.5B drafter, 8 rows: 14.9 against a chain's
8.5) to 10 ms (7B head, 52 rows: 34.0 against 24.4) over a chain, and made 48 host-to-card copies
a step — each layer uploaded the rows' positions and gathered its rope rows again
(`row_positions_on`, gotcha #758's kind of copy); width was nearly free (a drafter forward 17.4 ms
at 32 rows against 14.9 at 8). Two changes:
- **The rows' rope tables are uploaded and gathered once per forward and table**
  (`layers::TreeRows` in the thread-local `RowPositions`, `tree_rope_rows`; llama.cpp builds one
  `inp_pos` per graph the same way). A pool job carries the positions, never the cache (#919: a
  job must set what it reads). A/B `SWARMLLM_TREE_ROPE=per-call`, `treeprof2.sh`, min of 7,
  arms adjacent: a 0.5B tree forward makes 3 host-to-card copies (positions, mask, ids) and 535
  launches against 50 and 629; it takes 12.3 / 15.0 ms at 8 / 32 rows against 16.6 / 20.5 (chain
  7.9 / 10.9); the 7B head 15.8 / 22.0 / 33.2 at 8 / 32 / 52 against 16.5 / 23.6 / 35.8; a tree grown from nothing 118.5 ms against 145.7
  (64 rows, 8 a step) and 222.1 against 272.5 (416, 32). What remains over a chain at 52 rows
  (~9 ms on the 7B) is the masked standard attention.
- **A call beside a check grows 32 rows a forward, up to 416** (`dsd_tree::beside_growth`, was 8
  and 128; A/B `SWARMLLM_TREE_BESIDE=8,128`): the same ~380 ms grows ~3.5× the tree, so the
  outcome's subtree is there more often and larger. 416 + a full seed of 96 is the 512 one tree
  may hold; a tree also grown before its check stops there (`draft_tree_after`). The schedule model
  put it at +6% over 8/128 at 425 ms (`examples/tree_schedule_sim.py`, 7.46 against 7.06). **The
  real-link A/B is owed**: at 04:44Z 10-22 (`~/swarmllm-318/beside318.sh`, the plan pinned 0-3 here
  and 4-7 on aa3d1e66) the far peer refused every prompt with no conversation room on its card
  (`holders_declined`, "0 MB available for conversations"), the warm-up excepted.
- **Next: a tree that flows** — rows streamed as grown, the far end appending them to the tree it
  holds and answering each row's pick, the requester walking: +40-47% over tree rounds in the
  schedule model at 425 ms (`docs/plans/large_model_splits.md` § "A tree that flows"; the old
  +11% stream of trees restarted every check).

**What a change must keep:**
- **The shape is bound in the AAD and refused malformed** — a relay reshaping a tree changes
  which rows a guess reads.
- **One wrapper reads it** (`with_draft_tree`): the worker's check and every step of the
  drafter's growth go through it, so both see the same positions and mask.
- **Never a gather.** The cache after a check is a prefix of the forward's rows; anything else
  is read again.
- **The refusal is a type, and the fallback only where it can go on**: `Validation` before any
  layer runs, and chains only while `reread` is empty.
- **Priced from this request's measurements**, never a fixed size: on the real link a row is the
  hidden state crossing it (~3.8 KB at Q8 for a 7B), and on a processor stage a row is compute.
- **A tree's row positions are set on the thread that runs the layers, and SET — `None`
  included — for every job a pool runs** (`cpu_pools::with_the_callers_scope`, beside the
  attention override): a pool thread waiting inside one forward's parallel work runs other jobs,
  a second forward too, which read the first one's tree ("a forward of 1 rows inside a tree of 4
  positions" between tests sharing the decode pool; at the tree's own length it would have been
  rotated wrong, silently). **Its rope rows are made once per forward and table, and never
  carried into a job** — a job reading a tree of its own makes its own, and the caller's survive
  it (`a_trees_rope_rows_are_made_once_per_forward`).

**Tests**: `a_row_reads_the_context_and_its_ancestors_only`, `a_chain_is_the_causal_mask`,
`a_tree_grown_over_several_forwards_reads_its_cached_rows`,
`a_parent_after_its_child_or_a_tree_too_large_is_refused`, `the_kept_tokens_are_read_back_as_rows`,
`the_likeliest_path_is_laid_out_first`, `a_guess_is_checked_only_while_it_pays_for_its_row`,
`the_guesses_worth_checking_are_a_tree` (`draft_tree`);
`every_row_of_a_tree_reads_what_its_own_path_reads` (with a chain over the same rows as the
control, which must differ), `a_kept_path_read_again_continues_as_if_read_alone`,
`a_tree_grown_a_step_at_a_time_reads_its_earlier_rows`,
`a_model_whose_layers_cannot_read_a_tree_refuses_it_before_running`,
`a_tree_that_does_not_fit_the_cache_is_refused_and_the_cache_kept` (`split/tests/draft_trees.rs`);
`a_grown_tree_guesses_after_each_path_what_a_fresh_read_guesses`,
`a_tree_grown_on_an_earlier_one_is_the_tree_one_call_grows`,
`a_call_out_of_time_adds_one_step_it_does_not_read` (`split/tests/drafting.rs`);
`the_tree_grown_on_gives_the_next_check_the_part_under_its_outcome` (`draft_tree`);
`a_job_reads_its_callers_tree_positions_not_the_threads_it_runs_on` (`cpu_pools`);
`a_chain_shaped_tree_walks_as_the_chain_does`, `the_walk_follows_the_branch_that_carries_each_pick`,
`a_tree_no_honest_coordinator_sends_is_refused` (`sampling`); the `dsd_tree` tests (`a_call_beside_a_check_grows_wide` among them);
`a_trees_rope_rows_are_made_once_per_forward` (`layers`);
`a_tree_of_guesses_is_applied_only_to_a_check_it_fits` (`model_worker`);
`a_tree_shape_survives_the_wire_and_a_malformed_one_is_refused`,
`a_tree_shape_is_sealed_and_survives_the_encrypted_frame` (`network::protocol`). A/B in one
binary: `SWARMLLM_DRAFT_TREES=1` / `=0` (trees forced on / off; by default on where every segment
runs on a card, above), `SWARMLLM_TREE_GROW_BESIDE=0` (each tree grown only before its check),
`SWARMLLM_PROCESSOR_MODELS=<id,…>` (those models' workers kept on the processor — the drafter
here). **Under failure** (2026-10-21, `~/swarmllm-318/treekill.sh`: `split_rig.sh kill`, a 7B split
on the processor, trees forced, the tail's worker killed after 42 results): the attempt ended at a
check (`DSD: pipeline verify failed … worker closed connection`), the router re-planned once, and
the retry checked trees for the whole reply (177 rounds) — 200, 400 tokens, the opening once.
Tests for the default: `trees_are_wanted_on_cards_unless_the_setting_says_otherwise`,
`a_plan_is_on_cards_only_where_every_segment_is`,
`only_a_worker_wholly_on_the_card_runs_whole_on_the_card`. Rigs: `~/swarmllm-318/cardtree.sh` (the
real link, above), `~/swarmllm-318/trees318.sh` (both halves on the
card — two CUDA processes, the FECS shape: one came at its 5th arm, 10:36Z 10-20),
`~/swarmllm-318/overlap318.sh` (the far half on the card, the requester's part and drafter on its
processor, QUIC, every packet delayed).

**Moved from `arch-scheduling.md` § "A split can check a TREE of guesses, and each row is checked only while it pays (2026-10-20, #134)" (rules-file trim):** **`draft_tree::worth_checking`** chooses the rows: the drafter's path probability × the calibration (`dsd_tree::TreeRounds`, kept ÷ rated) against the check's fitted cost per row (`CheckCost::fit`) — never a fixed size; on a long link a row is the hidden state crossing it. **The next tree grows while the check is on its way**: the round joins the check with a drafter call growing ON the tree it carries (`TreeAsk::seed`, the queue one call would have had), for `TreeRounds::beside_budget_ms` of the check's predicted time, 32 rows a forward up to 416 (`dsd_tree::beside_growth`: a drafter's forward costs nearly the same at 32 rows as at 8; A/B `SWARMLLM_TREE_BESIDE=8,128`); the part under what the round emitted (`GrownTree::after`) is the next tree, grown further first only where `grow_before_the_check` says it pays. A/B `SWARMLLM_TREE_REGROW=fixed`; logged `tree_steps_grown_before_each`. **On only where every segment AND the drafter run whole on a card AND the farthest peer segment is a measured `TREES_LEAST_ROUND_TRIP_MS` (300) or more away — `FLOW_LEAST_ROUND_TRIP_MS` (110 since 2026-11-15: the real link at 119-133 ms, flow 1.27-1.31× the stream on prose and code, both flat across that band; 120 from #411) where the reply's tree would FLOW from the far end** — a tree drawn HERE keeps 300 (`dsd_tree::FlowDraws`: "Start and finish on this computer" streamed 1.45-1.9× its flow at 127-133 ms) (`dsd_tree::least_round_trip_ms`; the decode loop asks `flow_possible` BEFORE the line, so a peer without bit 31 keeps the rounds' 300) (`pipeline::every_segment_runs_on_a_card` + the drafter's own worker + `pipeline::farthest_segment_round_trip_ms` ← the least round trip measured (`network_coord_samples`, never the smoothed cost), unknown is not far, → `dsd_tree::trees_wanted`; this node by `ModelProcessPool::runs_whole_on_the_card` — a LIVE worker's answer, so on a start with no read-ahead `dsd` has the drafter read the prompt first (`EngineDrafter::read_up_to_the_last`; asked before, each start's first split read false, #3 (j1); A/B `SWARMLLM_DRAFTER_READ_FIRST=0`) — a peer by `NodeCapability::models_run_on_card`; logged `drafter_on_card`, `farthest_round_trip_ms`; on a short link the schedule model, `examples/tree_schedule_sim.py`, put tree rounds at half the chain stream): with the drafter on the processor a missed seed waits ~300 ms for a fresh tree, and on the real TH↔AU link trees won at 160 tokens (5.33-5.74 vs 5.01-5.05) but lost at 400 (mean 5.42 vs 6.06) and 28 (2026-10-21); with the drafter on the card on the same link trees beat the chain stream 8.41 vs 5.95 tok/s at 160 tokens and 9.36 vs 6.48 at 400 (2026-10-22, arms alternating, replies rank-1 vs llama.cpp but for near-ties). Elsewhere the continuous stream, which also won with the head's part on a processor (rows 10-19 ms; 4.75-5.06 vs 5.03-5.52).

From the rules file (moved 2026-11-29):

- **`pipeline::tree_check_possible` is the one answer to "may this check carry a tree"** — every peer segment advertises `features::DRAFT_TREES` (bit 29, in `ALL`) and the tail walks; asked before growing one and by `forward_verify_through_segments` before sending one.
- **On only where every segment AND the drafter run whole on a card (or, flowing a few rows at a time, from a computer without one: `flows_from_a_processor`, #756) AND the farthest peer segment is a measured `TREES_LEAST_ROUND_TRIP_MS` (300) or more away — `FLOW_LEAST_ROUND_TRIP_MS` (110, #411) where the tree would FLOW from the far end**; a tree drawn HERE keeps 300 (`dsd_tree::FlowDraws`, `dsd_tree::least_round_trip_ms`; the loop asks `flow_possible` BEFORE the line) via `pipeline::every_segment_runs_on_a_card` + the drafter's worker + `pipeline::farthest_segment_round_trip_ms` (least measured, never smoothed; unknown is not far) → `dsd_tree::trees_wanted`; this node by **`ModelProcessPool::runs_whole_on_the_card_for_a_plan`** (its LIVE worker, for the plan's RANGES — a slice of a card/processor split clear of its processor run counts, `worker_runs_ranges_on_the_card`, #508; with none yet, the plan's layers here within the planner's card bound — a recurrent target asks before anything loads, 2026-11-23; `EngineDrafter::read_up_to_the_last` reads the prompt first, #3 (j1); A/B `SWARMLLM_DRAFTER_READ_FIRST=0`), a peer by `NodeCapability::models_run_on_card`; `examples/tree_schedule_sim.py`.

## A reply never waits for its drafter (2026-12-23, #704)

**What it replaced.** The drafter's prompt read runs beside the target's prompt pass (`engine_drafter::read_ahead`), and
the reply waited for it to end before its first token went out. A drafter on the processor reads slower than cards on
two computers do. Qwen3-14B over this laptop and Australia (parts 0-8 and 9-15, pinned, so the 1.7B drafter had no room
on the card): the target's pass over ~1,950 tokens took 2.6-2.9 s, the drafter's read of the same prompt ~12 s (~163
tokens a second), and the first word came after 11.4-16.4 s in seven of seven asks (`~/swarmllm-gate/n1223eve/long_*.out`,
`late704.out`). On a node's first split since a start the drafter's load was waited for as well.

**The rule.** The first token goes out the moment the prompt pass answers.
`PipelineExecutor::write_on_while_the_drafter_reads` then writes the reply on, a round trip at a time, until the read has
ended or the reply is over. On a cold start the read begins there, once the target's own segments are
loaded (the drafter is a guest). Only then is the reply's shape chosen, from where the drafter really runs, and the flow,
the stream or the rounds go on from the last token written.

**What a change must keep.**
- `EngineDrafter::prompt_read` comes before the written tokens are pushed: pushed first, they would be called read.
- The checks that hand a reply to another loop (`Ok(None)`: a prompt of another length) stay ahead of the first token, or
  it would be sent twice. llama.cpp's own drafter prefills under its lock before the first token for that reason.
- A reply over before its drafter joined tells the read to stop (`ReadAhead`'s drop), records no yield, remembers no
  verdict on guessing, and never aborts a load part-way (gotcha #459).
- The rounds written beside the read, and their tokens, are left out of the split's yield (`dsd::BesideTheRead`): a cold
  drafter's load would price this split's next replies as if each round were worth less.

**Those rounds copy what the text itself suggests (#706).** A reply that repeats its prompt is guessed from there, or from
an earlier reply of the owner's, with no drafter at all (`speculative::ngram_lookup_drafts`, the lookup every other loop
uses). What a change must keep:
- The far caches hold every guess sent. The next round cuts them (gotcha #134), and where the drafter is ready while a cut
  is owed, one more round without guesses carries it: a flow, a stream and the rounds each start from clean caches.
- Copies are priced by these rounds' own times (`dsd::CopiesBesideTheRead` over `block_draft::copies_alone`, #646): where a
  row costs — a processor's layers in the split — refused copies stop, and come back once the reply quotes again.
- Never for a recurrent target, which takes a refused guess back only in a tree that flows.
- An earlier reply is copied only to computers that saw it (`exposure_of_a_check`, #337).

Measured (`copy706.py`, the split below, one binary, a fresh start an arm, one pass each; a ~1,900-token Python file to
give back with one function renamed, 200 tokens): 18 round trips carried 199 tokens, 182 of 213 copies kept, and the whole
reply took 5.4 and 5.6 s against 19.2 and 19.4 with nothing guessed. All 19 whole lines of each reply were the file's own in
both arms.

**Measured** (`late704.out`, the same split, the build before and after, a fresh start each, ~2,000-token prompts):
first word 13.8, 16.4 and 16.2 s before, 2.8, 3.0 and 2.9 after, 67-83 tokens written before the drafter joined; the whole
160-token reply 46-49 s before and 29-34 after, of which some is the hour: short questions, where the change writes one
round at most, took 28-31 s before and 23-24 after. With the drafter on the card it was ready before the prompt pass in five
of five warm asks (first word 3.3-3.4 s before, 3.2-3.5 after), and the first ask since a start wrote 10 tokens while it loaded
and then flowed as a tree. A recurrent target does the same: Qwen3.5-9B from a fresh start wrote 16 tokens while its 2B
drafter loaded, then flowed with 100 guesses kept.

A/B inside one binary: `SWARMLLM_WRITE_BESIDE_DRAFTER_READ=0` stands still until the read has ended (the first token goes
out either way), `SWARMLLM_COPY_BESIDE_DRAFTER_READ=0` guesses nothing meanwhile. Log line: `docs/DIAGNOSTICS.md` § "A drafter that joins late". Tests
`a_reply_is_written_on_while_its_drafter_reads_the_prompt`, `a_reply_that_ends_first_does_not_wait_for_the_read`,
`the_first_token_goes_out_before_anything_waits_for_the_drafter`.

**Prior art.** None found where a drafter joins a reply late. llama.cpp's server has its draft context read each batch
before the target samples; vllm-metal #482, SGLang PR 46784 and exo PR 2576 (first token 0.79 s to 5.73 with a drafter)
pay the read in line and make it smaller. Taken from them: a read in chunks that can be stopped.

## A tree that flows (2026-10-22, #134 (b))

**What it replaced.** A tree round sends one tree, waits the whole round trip for its walk, and
grows the next tree while it waits. On TH↔AU (~411 ms) a round was 608-654 ms, and the reply
advanced only as deep as one check's tree reached, once per round trip. In a flow nothing waits
for an answer but the walk: the drafter grows ONE tree, three levels of 8 rows a call
(`SWARMLLM_FLOW_LEVELS`, `SWARMLLM_FLOW_ROWS`), each call's rows go through this node's layers and
on to the far segment at once, and the
far segment answers every row with the token the model draws there. This node walks those draws
(`draft_tree::walk_draws`) and emits each token the moment the walk reaches it. The reply stalls
only where no row holds the model's draw — a miss — and a miss costs one round trip, where a
round costs one per check.

**The rule** (`pipeline::dsd_flow`):

- **One tree, kept alike in three places.** Every segment's cache keeps each row sent since the
  tree's start (`LayerForward::draft_tree_from`, trailer `0x11`), in the order sent; every forward
  carries the whole tree's shape (`0x10`), so a row reads the context and its own ancestors and a
  lost branch stays in the caches, read by nothing. This node's `FlowTree` and the drafter's
  worker (`SplitModel::grow_flow`, a `FlowGrowth` per attempt, kept in `model_worker`'s `FlowSessions`) change the rows only by `FlowOp`s
  (Push — a miss's row —, Copy — a copied run's row —, Advance, Rebase), applied alike, and by the
  drafter's proposals: a row of its tree the moment it is made (its next level reads it), pushed
  here in its order, no op.
- **The tail DRAWS, it does not walk.** One draw per row (`sampling::draw_each_row`), its noise
  keyed by `tree_start + 1 + depth` — the draw at a row does not depend on which forward carried
  it, so the walk is exact at any temperature. A sampler reading history (penalties) cannot be
  drawn so and keeps the rounds (`flow_possible`, `refuse_draws_with_penalties`).
- **A miss is a row of its own.** The draw no child carries is pushed as a row under the walk's
  row, the walk moves onto it, and the drafter grows under it with its next call.
- **A copied run is depth the drafter does not pay for** (`FlowRun::copy_ahead`). Where the
  reply's last tokens occurred before — in the prompt, then the reply's last 500 tokens, the
  n-gram lookup's own cascade (`ngram_lookup::copied_run`) — what followed them is pushed under
  the walk's row: through the rows the tree already holds (`copy_under`), new rows for the rest,
  once a walk position, sent before the drafter's next call and within the guard's live budget.
  Its length is how far back the match goes, at least the lookup's `num_pred_tokens` and at most
  `COPY_LEAD_MOST` (32) — SuffixDecoding's (2411.04975) α·p with α = 1: a copy the walk keeps
  following runs further ahead each time. `ngram_lookup::copied_lead` is the one answer, which
  one computer's own loop asks too (2026-12-19, `docs/invariants/inference.md` § "A check's rows
  are read back once"). **And it ends where the earlier occurrences stop
  agreeing** (#338, `ngram_lookup::agreed_run`): the matched n-gram's last 32 occurrences are
  walked together, each token the one most of those still following continue with (a tie to the
  most recent), and the run ends once that token holds under 67% of them — SuffixDecoding's
  `min_token_prob`. Offline on 400 SWE-agent sessions, capped as above, the reply tokens a copy
  covered stayed at 64.6% while copied rows fell 3.29 → 2.36 a reply token (−28%); the Rust
  function replayed over 100 of them gives the script's figures (`docs/plans/faster_than_local.md`
  § 7.6). The same lookup feeds the rounds' n-gram guesses and one computer's own
  (`model_worker::LocalSpec`). A/B `SWARMLLM_COPY_AGREEMENT=0`. Its rows reach the drafter's worker as `FlowOp::Copy`,
  which rates each by the drafter's OWN log-probability of that token there (the least it listed
  when it did not list it), so a wrong copy's followers rank where the drafter would have put
  them and never crowd out its own guesses. Between this node and its own worker only — no wire
  change. Off with `inference.ngram_lookup_enabled` (read live); A/B `SWARMLLM_FLOW_COPY=0`.
- **Where this conversation has no match, the owner's EARLIER replies are looked in — only
  for the owner, and only those every peer of the split has seen** (#337,
  `inference::owner_replies`). An agent's opening calls repeat its earlier sessions; offline on
  400 SWE-agent sessions a store of earlier replies took a copy's share of a session's first
  three replies from 28% to 60%, and of whole sessions from 64.6% to 73.3% at 256K tokens a
  model (11.2 of an unbounded store's 11.7 points; `faster_than_local.md` § 7.6). Three rules
  make it safe to keep:
  1. **Only the owner's request reads it or is kept in it.** `OwnerReplies::for_the_owner` is the
     one way to a store's contents, and asks `InferenceRequest::requested_by` (local only,
     `#[serde(skip)]`, a REQUIRED argument of `InferenceRequest::local`; `Owner` only where the
     API saw this node's key and no `x-swarm-forwarded`, `api::requested_by`) AND
     `worker_requester` (a split led here for another node is the swarm's). A store's matches show
     in a reply's speed — REST's datastore leaked through it at over 25 tokens a second
     (2411.01076) — so a pool member's forward and a peer's hand-off are never the owner. One key
     per node, and its holder already reads every stored Responses reply: the key is the boundary.
  2. **A peer is never shown a copy of text it has not already seen.** A flow's copied rows are
     SENT: the first layers run them, the tail draws them, so a copy from another conversation
     shows that conversation's fragments to today's peers (and ~60% of copies are wrong, so it is
     shown text the reply never contains). Each kept reply carries the peers that served it, and
     a run is copied from it only where the split's peers are ALL among them. Its last token is
     not kept: the tail drew it, the peers before the tail may never have been sent it. **And in
     the form they saw it** (`Exposure::covers`): a run goes to a peer as TOKEN IDS only from a
     reply that peer knew as ids. Prompt privacy treats ids leaving as worse than states, and a
     reply kept under it would otherwise go out as ids once the setting was off (security
     review, 2026-10-24). Each path says who sees what twice — for a guess it would SEND (naming
     more peers or ids than it reaches is safe) and for the reply it KEEPS (naming fewer is
     safe): the flow (`dsd_flow::flow_exposure`) sends ids only to its first peer where this node
     runs none of the first layers (`shape.near` empty; the tail gets `drafts: &[]`), so both
     are that. The rounds (`PipelineExecutor::exposure_of_a_check`, read LIVE each round —
     failover rewrites the segments — and a reply whose peers changed is not kept) send a
     guess's ids to a remote first segment, to the tail that walks them (`draft_tokens`) and,
     where a check may chain, to every hop of the run ending at the tail (`verify_onward` carries
     them) — every remote segment after the last one run here, since a chain never crosses this
     node (`[me, a, me]` sends `a` none); a reply is known as ids only by a remote first segment
     (every token but the last is its input — not under prompt privacy) and a tail that WALKS
     (`peer_walks_at_tail`: sent every guess, it draws every other token, the first on the
     prompt pass), never a middle peer, nor an older tail that returns distributions (security
     review, 2026-10-24). So a chained check through a middle peer copies nothing from the
     store; a tensor-parallel group's machines count as reached, never as having seen. All three daemon loops read it at their one choke point, `speculative::ngram_lookup_drafts`
     (a REQUIRED `earlier` argument): the n-gram loop (`ngram_only_spec`), DSD's rounds (the part
     of the reply they write; a flow keeps its own, the stream's is not kept) and the draft-model
     loop.
  3. **Memory only, bounded** (256K tokens and 4,096 replies a model, 4 models, ~5.5 MB a
     model; replies of one split share one record of its peers): never saved, shared or
     announced. In a pool every device shares the key, so a pool member asking THIS node directly
     is its owner here; it could already read the node's stored Responses replies.

  The lookup is llama.cpp's for its cross-run cache (`common/ngram-cache.cpp`) at its LAX
  thresholds — the last 32 occurrences vote, the leader must hold half, a bigram must have been
  seen twice, and a longer n-gram that fails ends the lookup (no fallback): the vote cut the
  store's rows 24% for 0.2 points. #338's agreement cut, which pays on the conversation's own
  text (and runs there since 2026-10-27), saved no rows on the store and cost 0.5 points
  (`combo.py`), so the store's run is the newest leading hit's continuation. A run never crosses a reply's end, nor a match its start.
  Logged `earlier_runs` / `earlier_rows` / `earlier_walked` on the flow's line, `earlier_rounds`
  (and `earlier_checked` / `earlier_kept` in the n-gram loop) on the rounds'. A/B
  `SWARMLLM_FLOW_COPY_STORE=0`. Tests in `owner_replies` (subset rule, ids against states, owner
  only, vote, bounds), `pipeline::tests::a_checks_guesses_and_its_reply_are_counted_for_every_peer_they_reach`,
  `speculative::earlier_replies_tests`. **Rig (2026-10-24, one binary, 385 ms, the chat prompt
  three times, each a new conversation)**: with the store on, the third reply copied 29 runs —
  209 rows, 19 on the walk's path — from the second; with it off, 0. Each arm's first reply ran
  the chain stream (the drafter not yet on the card), which keeps nothing, so the second had
  nothing to copy. The replies' text varied between repeats in EVERY arm, the store's off ones
  too (greedy near-ties under the flow's batch shapes), so it is not the store's.

  **On one computer (2026-11-01)** a whole model's reply is written in its model process
  (`model_worker::LocalSpec`), which the daemon's store cannot reach a step at a time. The process
  keeps its OWN (`OwnerReplies::in_this_process`, one per process): `LocalSpec::next` looks in it
  where the conversation has no match, and both generate paths keep the reply when it is done (the
  one-at-a-time loop before `GenerateDone`; a batched slot in `finalize_slot`, its last draw — the
  end of text or one past the limit, never sent — the token `keep` leaves). Rule 1 holds by ONE
  predicate, `owner_replies::the_owner_asked(requested_by, requester)`, which `for_the_owner` asks
  and the pool sends as `IpcGenerate::reads_owner_replies` (set only by `IpcGenerate::new`, never
  off the network): `requested_by` became a REQUIRED argument of `ModelProcessPool::generate`,
  because the API's fast paths name every request `Requester::Owner` — a pool member's forward
  included — and only `requested_by` tells them apart. Rule 2 holds trivially: such a reply reaches
  no peer and its guesses are checked here, so it is kept and read as `Exposure::here()`, and a run
  is never copied from it towards a peer. Rule 3: the process's store has the same bounds and goes
  with the process when it is retired. The two stores are separate — a local reply does not copy a
  split's replies — which costs only the cross-path matches; one store would need the daemon's index
  in the process or a lookup per step across the pipe. Measured (TinyLlama-1.1B Q4_K_M, processor,
  96 greedy tokens, the same question asked again as a new conversation): guesses kept 45 in 53
  rounds → 74 in 24, 8 lookups answered from the first reply, the reply identical token for token
  (`local_speculation_tests::the_owner_asked_again_is_guessed_from_the_first_reply`, red with the
  lookup taken out; `owner_replies::tests::a_model_process_keeps_the_owners_replies_for_the_owner_alone`).
  The summary line (`DIAG: local n-gram speculation complete`, `learned`) counts `earlier`.
- **Several levels a drafter call** (`levels_a_call` 3 × `rows_a_level` 8): each level reads the
  last one's proposals in one forward and proposes after them. At ONE level a call a branch grew
  one row deeper a call and the walk with it — 0.63-0.74 tokens a call whatever the rows a call
  (8, 16, 32) or the live budget (32, 64, 128): the depth a call adds, not its rows, was the bound
  (gotcha #933). EAGLE-2 grows a draft the same way (one forward a depth, top-8, 5 deep; its
  `cnets.py`), and FlowSpec (2507.02620) grows depth 5 a step.
- **A rebase, not a cut per verdict.** At the row limit (`MAX_TREE_ROWS`, 512) or once the walk
  is `REBASE_PATH_ROWS` (128) deep, the walk's row becomes the new start: ONE forward cuts every
  cache back to the old start and reads the walk's path there, then the live rows
  (`FlowTree::rebase_forward`). It is a stream restart (`forward_streams`): turns before it not
  yet run are skipped and refused, never timed out. Answers from before it still count — mapped
  onto the kept rows through the last rebase's remap; anything older, and an old epoch's
  refusal, is dropped (`stale_answers`). **A rebase waits for the one before it to be ANSWERED**
  (`FlowRun::settled_base`): a restart is safe only where every turn it builds on ran
  (`forward_streams`' premise), and a rebase sent early could skip the one before it at the tail,
  leaving that tree's rows where its path belongs. A miss while the tree is full and a rebase is
  out holds its row (`bonus_waiting`, its token already emitted) until the answer.
- **The window**: 12 forwards out for one peer, 8 through a chain (a hop remembers 16 of a
  stream's forwards on the rule that a coordinator keeps half that out). A serving node holds 16
  of one stream (`MAX_STREAM_CHUNKS_HERE`).
- **Live rows ≤ 128** (`SWARMLLM_FLOW_LIVE`): the walk's row and those under it — **32 where the flow carries
  the walk** (a recurrent target, `dsd_flow::live_by_default`, #535): its far end reads each new row's line from
  the walk's checkpoint again, so its forward grows with the rows kept ahead. Swept 12-01 (Qwen3.5-4B, netns rig at 150 ms): 32 wrote replies
  in 8.4-9.1 / 4.8-5.6 s with the far all on its card against 128's 9.9-11.2 / 5.6-7.2 and 16's 10.1-10.7 / 7.0-7.2
  (the walk starved on the round trip), and 11.8-12.2 / 7.2 with 3 far layers on its processor against 128's
  14.9-17.5 / 9.8-14.9 (far forward 0.6-1.4 s) and 16's 10.9-13.6 / 8.7-9.7. On the REAL link (12-02
  20:19-20:24Z, `~/swarmllm-gate/deep/fr/real_link_rf9b_1202/`: Qwen3.5 9B, parts 0-4 here with the 2B guessing, 5-9 and
  the head on Australia's card on v0.3.323, ~133 ms, ABBA, 160 tokens): 32 and 128 wrote alike — prose 16.5-17.9 /
  17.7-17.8 tok/s, code 26.5-28.2 / 26.1-30.9, the far's forward 19-22 ms, so the link bound — and at 32 the far
  answered 1,294-1,957 rows a reply against 1,604-2,880: the same speed for about a third less of its work.
- **A far end all on its processor draws no tree** (`dsd_tree::trees_wanted_given`: every segment on a card), even
  skipping dead rows: on the same rig with the far all on its processor (12-02, `flow530_1201/pL*`), flows that
  skipped (13-61% of the rows sent run, the far's forward still 0.6-2.2 s median) wrote 28.0-28.4 / 24.1-26.1 s at 32
  rows and 26.1-27.5 / 18.5-27.0 at 16, against the n-gram loop's 26.4-28.8 / 23.9-24.0 — level, never past it
  (without the skip, 12-01: 40-53 s at 32, 30-36 at 16).
- **Gated** on `features::DRAFT_TREE_FLOW` (bit 31) for every peer of the run, beside
  `DRAFT_TREES`; off with `SWARMLLM_TREE_FLOW=0` (the tree rounds), on by default wherever trees
  are checked from the start (`dsd_tree::trees_wanted`).
- **A failed flow finishes in tree rounds** where the peers answered (`rounds_may_finish`:
  `Validation`, `Inference`, `Internal` — a stale reading of a peer's features, a refusal, a
  fault of the flow's own — and, since 2026-11-22, `ServiceUnavailable` /
  `LocalMemoryUnavailable`: a card too full for the flow's tree rows still holds a round's, and
  stage 5's 9B failed whole replies, three continuations each, when a peer with 301 MB for
  conversations refused its seventh flowing forward): every forward still out is answered first, every segment is cut back
  to the last start they ANSWERED at and the reply past it is read again in front of the next
  check (`rounds_take_over` → `TreeRounds::reread`, a kept path's own rule), and the drafter
  follows the reply (`EngineDrafter::follow`). ⚠ Past the tree's start a cache holds rows in the
  order SENT: the first take-over, cut to the reply's length as the chain stream's is, read those
  rows as the reply and its next token ranked 8th against llama.cpp (logit gap 4.1, `fault` arm,
  2026-10-22, gotcha #932). A peer
  gone silent is the router's to re-plan, never waited on twice. Fault switch:
  `SWARMLLM_FAULT_FLOW_FAIL=<n>`.
- **A RECURRENT target's tree is checked only in a flow** (Qwen 3.5's DeltaNet, 2026-11-22,
  `docs/plans/recurrent_flow.md` stage 4): its segments take a refused guess back only to a
  tree's start, which they keep only while the tree flows. `try_dsd_distributed` asks
  `dsd_flow::recurrent_flow_may_start` before any token (every peer advertising
  `RECURRENT_FLOW`, the tree line), chooses a drafter `DrafterUse::ForARecurrentTarget` that guesses on a
  card, and otherwise guesses in rounds of one chain (2026-12-26) or hands the reply to the n-gram loop untouched. Every flowing forward names
  the walk's row (`walk_on_the_forward`: a rebase's is the path's length). Outside a flow it
  goes a token a round: a failed flow's take-over cuts to the settled start, which every
  recurrent layer keeps, and reads the reply again as a chain. Prior art: vLLM, SGLang and
  llama.cpp verify a recurrent model's guesses one check at a time; none keeps checks in flight
  (§ Prior art of the plan). Shipped OFF on the computer driving a reply until stage 5
  measures it (`SWARMLLM_RECURRENT_FLOW=1` turns it on); every node reads the walk as a segment.
- **A run that finishes HERE flows too, its rows drawn by this node's last layers** (#369,
  2026-10-29). "Start and finish on this computer" is automatic wherever this node holds both
  ends, and that shape ran tree rounds — 1.6-2.2x slower than the flow at the same split on TH↔AU.
  Now the peers are sent hidden states and the tree's shape only (no sampler, nothing to draw) and
  answer hidden states; this node runs its layers after theirs on each answer
  (`FlowRun::finish_here`), the last of them drawing every row with the walk the far tail would
  have had. What a change must keep: (1) **those layers run each answer in the order its forward
  was SENT** (`TurnOrder`), the order every peer ran them (`forward_streams`) — the worker refuses
  rows that do not continue its cache (`model_worker::draft_tree_to_apply`), and several answers
  ready at once come out of the forwards out in any order (55 of 285 a reply were held); (2) an
  answer the peers RAN is run here whatever its epoch, so the two caches hold the same rows in the
  same order and a rebase cuts both alike — a refused one (a turn a rebase skipped) is run nowhere;
  (3) a rebase settles only once this node's layers ran it, so the rounds' take-over cut
  (`settled_base`) is one every cache holds; (4) the shared noise goes to this node's own last
  layers whatever the peers advertise. A check's recorded cost includes those layers. Measured in
  one binary on the real link (14B, 0.5B Q8_0 drafter, this machine 25 of 48 layers): tree rounds
  5.74-6.99 / 15.03-15.52 tok/s prose / code, the flow finishing here 7.44-7.80 / 17.31-18.88, the
  default shape at the same split 8.53-10.18 / 21.90-22.33 (`faster_than_local.md` § 9); a second
  run 7.52-8.28 / 18.49-20.06 against 7.74-8.05 / 19.41-27.88. The default shape stays ~1.1x ahead
  on prose and ~1.2x on code, inside its own code spread; misses are alike in both shapes and
  mostly wrong guesses, not the walk outrunning the tree — FUTURE_WORK #369. A/B
  `SWARMLLM_FLOW_FINISH_HERE=0`.
- **Answers due together are read in ONE forward of this node's last layers** (2026-10-30, #369;
  `FlowRun::due_together` + `tensor_util::join_positions`). They land in bursts (20-59% of tail
  forwards had another answer behind them, up to 18), and a card forward is bound by its weights,
  not its rows. What a change must keep, beside (1)-(4): an answer is joined only where its forward
  continues the last one's cache and tree exactly (`reads_on_from`: no `truncate`, the same tree
  start, its position the last's plus its rows, its shape the last's with its own rows appended) and
  both were answered whole (`answered_whole`); each joined answer is then taken with its OWN draws
  and arrival, as if read alone; a join is held to `TAIL_JOIN_ROWS_MOST` rows. Measured (rig
  `tailjoin1030`, TH↔AU, 0.5B drafter, three arms each interleaved on a link that degraded through
  the run): the tail's time −25-30%, every joined arm ahead of the old arm beside it — prose 7.80 /
  7.27 / 5.40 tok/s against 6.88 / 5.89 / 3.90, code 19.39 / 18.34 / 13.44 against 17.46 / 12.68 /
  9.77. On a CALM link (rig `tail1030b`, 15:38-15:55Z, same machines and drafter, five arms each
  alternating ABBA): prose 8.17 tok/s mean (7.50-8.86) against 7.69 (7.00-8.16), +6%; code level,
  18.05 (14.39-20.19) against 18.42 (17.32-19.63) — the gain is largest where the far end's answers
  bunch up, which a slowing link makes more often. A/B `SWARMLLM_FLOW_TAIL_JOIN=0`. **An answer the walk can no longer reach waits to be
  read with the next** (`dead_wait_on`, ON since 2026-11-01, A/B `SWARMLLM_FLOW_DEAD_WAIT=0`). On
  10-30 it cut the tail a further ~35% and looked no faster, its forwards queued 630-923 ms on their
  way; the "freed sends leave in a burst" reading was REFUTED from those logs on 11-01 — no forward
  left within 5 ms of the last, 65-80% of the delay sat after the far's receipt ACK, and the far's
  2-4 s spikes hit the old arm as hard (147 against 138 ms a forward): the two dead-wait arms had run
  back to back inside one. Re-measured ABBA × 3 on the release v0.3.266 binary (`deadwait1101`,
  02:24-02:45Z): prose 8.16 tok/s mean (7.46-8.67) against 6.98 (6.07-7.64), +17%, ahead of the arm
  beside it in every pair; code level (17.81 against 18.01); 108-138 dead answers waited a prose
  reply, this node's own time 3.6 against 5.2 s; scored against llama.cpp, as faithful as the old
  arms (prose 150-156 of 160 first choices against 150-154, code 157 of 160, every other token a
  near-tie, gap ≤ 0.40 logits). Against the default shape at the same split (`shape1101`, ABBA × 3,
  this machine 25 of 48 layers against 24, the dead wait on): prose 6.69 tok/s against 6.88 (7.17
  without one reply's 37 s spell on the far), code 18.52 against 17.20 — level, where v0.3.261 was
  ~1.1-1.2x behind. **Two arms run back to back are one sample of the
  link, not two** — interleave, or a slow stretch reads as the change.

**Measured.** *Correctness, on the processor* (2026-10-22, `flow318.sh CPU=1 LEN=64`, a 557-token
prompt, 7B split 0-14 | 14-28 over QUIC at 385 ms, greedy, two replies an arm): the flow ran 64-65
forwards of 10.4-10.9 rows, 1 miss and 1 rebase a reply, no stale answer and no refusal; its two
replies agreed with each other and the tree rounds' two with plain rounds' two, the two sets one
token apart (" cycle" against " process", token 46). Scored against llama.cpp
(`score_against_reference.py`): every token of every reply rank 1 but for two near-ties — token 5
(" by", gap 0.051, in all of them) and token 46, where llama.cpp itself picks the flow's " cycle"
(gap 0.011). A tree row is read on standard attention (`ForceStandardAttnGuard`), whose sums move
with the forward that carries it (#313), so arms that group rows differently may part at a
near-tie.

*Speed, on the card* (2026-10-22, `flow318.sh LEN=400 ARM_REPEAT=3`; the drafter, this node's
half and the far half all on one RTX 3070 Laptop; the 0.5B Q8_0 drafter; each arm's first request
runs before the drafter is on the card and is left out — warm replies):

| arm | tok/s | forwards a reply | rows a forward | tokens a drafter call | drafting / near s |
|---|---|---|---|---|---|
| tree rounds | 8.03-8.27 (4) | — | — | — | — |
| flow, 1 level × 16 (the first build) | 8.25-8.63 (4) | 624-657 | 16.8-16.9 | 0.61-0.64 | 24.3-24.6 / 21-22 |
| 2 levels × 8 | 8.60-9.21 | 459-468 | 17.4 | 0.86 | 29-32 / 12-13 |
| **3 levels × 8 (default)** | **8.99-9.44 (4)** | 342-380 | 24.5-25.6 | 1.05-1.17 | 30.5-32.7 / 10.4-11.5 |
| 4 levels × 8 | 8.92-9.04 | 296-302 | 33.0 | 1.32-1.35 | 32.3-32.5 / 9.3-10.7 |

A level adds ~0.24 tokens a call for ~27 ms of drafter (8 rows of a 0.5B on standard attention,
never a CUDA graph, the card shared with both halves) — about the rate the flow already runs at,
so it levels off past three. The requester is compute-bound: waiting under 1.2 s of 42-47, the
drafter ~72% of the rest; misses 16-24 a reply, rebases 15-23. The three-level replies against
llama.cpp: every token rank 1 or a rank-2 near-tie (6-8 a reply, the largest gap 0.13). **The
drafter's call beside this node's layers was a loss** (built, measured, removed: 7.53-8.24 tok/s;
drafting 31 → 46-49 s, near 10-11 → 19-21 s): two processes on one card time-slice it (gotcha
#759), and in the field the drafter and this node's half share a card too — removed. The `fault`
arm still finished in rounds (11 tokens read again, every reply whole). Short of the 1.3× exit;
what is left is the drafter's level — a graph saves ~9 ms of a 0.5B's decode step (gotcha #233),
and an 8-row tree step costs ~12 ms uncaptured on an idle card (§ "A tree step pays for its tree
once") — and the real link, where the far half is not on this card. **The level is one kernel and
one CUDA graph since 2026-10-22** (`docs/invariants/inference.md` § "A tree level on a card"): on
this rig the drafter's time fell ~9% and this node's half rose by about as much, the three
processes sharing one card.

**On a thin uplink: the rows that DIE are the cost, and a guard holds them down** (2026-10-22,
`FlowGuard`). With the netns rate limit on node↔node traffic only (`RIG_RATE`, the worker IPC is
untouched), the fixed flow lost to the tree rounds — what it sends is ~26 rows a token at 8 rows a
level, against the rounds' ~6. Every token the walk advances kills the rows not under it and the
drafter grows the tree back: a WIDE call grows rows the next advance kills before they are read,
a SMALL live budget leaves the walk too little tree ahead. Fixed settings, warm replies, 385 ms:

| link | tree rounds | 8×128 (default) | 4×128 | 2×128 | 8×64 | 8×32 | 8×16 |
|---|---|---|---|---|---|---|---|
| 5 Mbit | 6.77-7.05 | 4.49-4.79 (26-28 rows/token, waiting 53 of 82 s) | 4.85-6.17 | 6.31-6.71 (~10, near-bound) | 5.70-5.77 | 6.25-6.52 (waiting 45 s) | 4.47-4.48 |
| 10 Mbit | 7.70-7.85 | 7.65-7.69 | 8.56-8.64 | 7.07-7.17 | — | — | — |

So no fixed point wins on every link — the guard is a congestion window in rows, LEDBAT++'s
(draft-irtf-iccrg-ledbat-plus-plus-06: a 60 ms queueing-delay target over the least delay seen,
the least of the 4 latest samples, `W -= min(W/2, W·(queue/target − 1))`): a queue narrows the
rows a level first (8 → 2) and only then the live budget (128 → 32); room grows the budget back
first, then the levels; one cut per window of forwards (an answer counts only if its forward left
after the last cut, TCP's one reduction a window); rises spaced a least delay apart; the state is
kept 10 min per (model, machines) for the next reply (RFC 6817's base-delay window). ⚠ **An
answer is timed on ARRIVAL, on a task of its own** (`Arrival`): the first build read each delay
when this node got round to it — between its drafter calls and its own layers' forwards, ~100 ms
of its own work that drifts against the answers — and cut an UNTHROTTLED link 8×128 → 2×32
(24 cuts, queue up to 141 ms, 7.8-8.0 tok/s against 8.8-8.9 unguarded). RFC 6817 § 3.4.1
timestamps on arrival for the same reason; the min-of-4 filter does not cover a delay every
sample carries. The rounds' check cost (`reply.check`) reads the arrival too. Measured with
arrival timing (`guardrig2.sh`, one binary, A/B `SWARMLLM_FLOW_GUARD=0`, two warm replies an arm):

| link | guard on | guard off | where it settled |
|---|---|---|---|
| 5 Mbit | **7.44-7.50** | 4.73-4.80 (waiting 54-55 s) | 2×32-38, 16-22 cuts |
| 10 Mbit | **8.52-8.82** | 8.23 | 2×113 → 4×128 |
| none | 9.02-9.12 | 9.59-10.19 | 8×128; one reply cut 6 times in bursts of the far half's own queue (answers at 630-820 ms against a least of 462: the far half shares this rig's card), the other never |

With no limit, the reply that never cut ran 9.12 against 9.59-10.19 guard-off — the guard's code
did nothing there, so that gap is the arms (the guard-on arm always ran first). The alternating
check (`copyrig.sh`'s chat pass, below; copied runs on in both arms) found no gap: guard off
9.19-9.82 then 8.79-9.41, guard on 9.09-9.58 then 8.83-8.98 tok/s, the guard-off arm first in
one pair and second in the other.

**On the real link the guard is neutral, and its one cost is the far's own delay** (2026-11-01,
`guard1101`: release v0.3.266 binary, TH↔AU, a start-and-finish-here split, the dead wait on in
both arms, ABBA × 3, A/B `SWARMLLM_FLOW_GUARD=0`): prose 7.99 tok/s mean (7.58-8.31) guard off
against 7.66 (5.95-8.63) on, code level (17.99 against 18.36). Without its one slow reply the
guard-on prose is 8.00. That reply is the weakness the rig's unlimited link showed above: the far
was slow for 12 s (86 ms a forward over the least AFTER its receipt ACK, against 21-54 in the other
replies), the guard cut 5 times to 2 rows a level and the misses rose to 34 (20-27 elsewhere). It
read the far's own queue as the link's, and narrowing does not shorten that — on 10-30, forwards cut
130 → 33 KB left the far's spikes as long (gotcha #193). Telling the two apart is Swift's split
(Kumar et al., SIGCOMM 2020: a fabric window and an endpoint window, the far reporting its own
time); the receipt ACK splits a round trip, but a far uplink's queue can sit AFTER the receipt —
in quinn's send buffer, which a small receipt passes (quinn-proto 0.11.18
`StreamsState::write_stream_frames`: `send_fairness` defaults on, so streams of one priority take
turns a packet at a time; this repo sets neither fairness nor a priority) — so the honest split
needs the far to report its time from receipt to answer sent.

**A lost packet is no queue** (2026-12-26, #762, `dsd_flow::LOSS_WAIT`). The guard sees only how late an answer is past the link's least time.
On a line that loses packets a check is late by a whole round trip for one packet sent again, and the guard took that for a full line: 7-17 cuts a
reply to Australia, 8 levels of 128 rows down to 2 of 32-43, 35-38 tok/s down to 21-22. The two look different in QUIC's own figures: a queue
lengthens the round trip of every PACKET, a loss does not (how BBR and Copa tell them apart; Karn's rule leaves a re-sent segment's time out for the
same reason). `FlowRun::read_the_line` reads them at most every 250 ms (`quic_loss::lines_to`), and while a line on the way loses at least 0.5% of its
packets and shows no queue, up to 1.25 of the LINE's least round trips (a packet's, never an answer's: over a chain that one holds every computer's work)
of an answer's wait are not counted. Past that it is a queue whatever the line loses, so a line
that is both losing and full is still cut. A line over TCP, or one nothing was read from, is judged as before.
Replayed over the logs of 2026-12-25's replies to Australia: 54 cuts → 1, mean share of the window kept 0.84 → 1.0. On a rig losing 6% with the second
copies off: 7 cuts in three replies → 0, 18 waits read as loss (`read_as_loss` in the flow's summary). With the copies on hardly any answer is late, and
the allowance rarely has work. A/B `SWARMLLM_FLOW_LOSS=0`. Test `a_losss_wait_is_no_queue_on_a_line_that_loses_packets`.

**A far computer's own time is not the link's** (2026-11-01, #388, `FlowGuard`'s two windows). The
guard above reads one delay per answer, so a far slow on its own read as a queue on the link and
cut the tree to its least (`guard1101` arm 8, `shape1101` arm 1). Swift's split (Kumar et al.,
SIGCOMM 2020 § 3.3): the far reports how long it held each forward (`LayerResult::served_us`, from
its network task's decode to the answer reaching its transport — `docs/invariants/network.md`
§ "A result says how long its node held the forward"); the LINK's window reads the delay less that
time, the FAR's window that time alone, and the guard is the smaller of the two. A far's claim is
believed only where what it leaves is at least the least round trip measured to it
(`believed_served_ms`, RFC 9002 § 5.3's rule for `ack_delay`); a chain reads whole delays (a hop's
answer goes to a coordinator that did not send its forward). Swift cuts its endpoint window on any
endpoint delay, because in a datacenter that queue is the flows' own; a far here is shared with
other people's work, so each far cut is a TRIAL (`FarTrial`): half, kept only if the far's queue on
forwards sent after it falls to 3/4 — the outcome the cut is for, checked (gotcha #193) — else
undone, and none other tried while the far stays slow. The next reply starts from the link's window
alone (`to_keep`): a far cut on trial never outlives it.

**An answer that left behind our own rebase is not the far's queue** (2026-11-24, `dsd_flow::LeftBehind`;
A/B `SWARMLLM_FLOW_FAR_BEHIND_REBASE=read`). A rebase's forward carries the path as well as the live
rows (81-136 rows against a level's 24 on the 14B split, TH [0,24) ↔ AU [24,48), 0.5B Q8_0 drafting),
and the guard never reads its time — but the forwards sent while it was out wait behind it in the
stream's order, and the far's held time counts that wait. In `real_link_guard1124` a 133-row rebase
held 135 ms at the far (24 rows: 31) and the next four, 7-25 rows each, held 129-145 ms: their least
103 ms over the far's least of 26, so the far's window tried 8x128 → 8x64. The rebase's own end then
"shortened" the queue, the trial stood, and the reply's walk waited on the far 391-414 ms (replies
without a cut: 17-208). Across `real_link_rowsk1124` and `real_link_guard1124`, 10 of the 11 far cuts
came within five answers of an 81-136-row forward. Karn's algorithm is the prior art (Karn & Partridge
1987; RFC 6298 § 3: no round-trip sample from a segment the estimator cannot attribute): a forward
that leaves while a rebase is out (`FlowRun::unsettled`) is read by the LINK's window — its delay less
the far's time is the link's alone — and never by the far's (`FlowGuard::far_left_behind` counts them
on the reply's line). The few sent after the rebase's answer arrived but before it was taken are
skipped too: samples lost, never a wrong one. Measured in ONE binary (`real_link_farcut1124`, six
sittings interleaved, 4 code + 3 prose a sitting, the owner's reply store off): the mechanism fired
on every reply of the new rule (20-65 answers left behind a reply, none on the old) and its replies
had no far cut after the first, against 9 of 21 replies with one on the old rule. Code with a cut on
the old rule read 39.5-40.7 tok/s against 39.5-42.1 without; on the new rule after the first sitting
41.1-43.0 (mean 41.7 against 40.9); prose 18.5 against 18.9 (misses 16.3 against 16.2 a reply, the
per-forward costs the same) — both inside the sittings' spread. The first sitting's first reply ran
at 2.3 tok/s with the far's own served time at 3.9 s a forward, its next three code replies at 37.8-41.0
with no cut; the far's to explain, not counted.

**The far's lever is the forwards out, not the rows a level** (2026-11-01 rig, processor only — a
driver stop that boot kept the card off: `flow388.sh`, one binary, A/B `SWARMLLM_FLOW_SERVED_TIME=0`,
Qwen2.5-Coder-7B split in halves at 385 ms, the coder 0.5B drafting, 400-token replies, three an
arm, a fault on the far `SWARMLLM_FAULT_SLOW_TURNS=60:120:90` — each reply's turns 60-179 held 90 ms
— in two passes ABBA, and a pass without it). The first build cut the far's window as the link's
is cut, rows a level first. Request tok/s:

| pass | served time on | served time off |
|---|---|---|
| fault, on first | 1.30 / 1.73 / 2.30 | 1.62 / 2.12 / 2.54 |
| fault, off first | 1.29 / 3.53 / 3.01 | 1.73 / 2.95 / 2.41 |
| no fault, on first | 0.94 / 2.42 / 6.48 | 1.73 / 2.32 / 2.75 |

Every arm's FIRST reply — the only one that starts from a whole window, the others start from the
last reply's — was slower with it on, whatever the order (later replies level: medians 2.30 and
2.32 over all nine). The far's time was up to 4.2-9.8 s over its least, and that queue was our own
forwards: half a 7B on half a processor holds a forward ~350 ms, and the flow keeps up to 12 out.
A forward of 4 rows costs that far about what one of 8 does, so the trials' width cuts never
shortened it: 7 of 9, 6 of 8 and 2 of 2 were undone, and the flow ran wide (10.5 rows a forward,
101 stale answers against 7) where reading whole delays had cut it to 2×32. So the far's window
cuts the live BUDGET first (`Window::cut_budget_first`): each drafter call's rows leave as one
forward, so half the budget is about half the forwards out, which shortens a queue they build
whatever a row costs there — and leaves a far slow on its own as slow, so the trial still undoes
it. Measured with it (one pass, on first; its reversed pass was stopped once the next paragraph's
reason was plain): 1.45 / 1.86 / 1.86
tok/s on against 1.68 / 2.44 / 2.50 off. Every far cut was still undone (3, 1 and 2 a reply), for a
reason of the guard's own: the LINK's window had already cut below the far's, so half the far's own
window changed nothing the flow ran at (`2x32 → 2x32` in the log), was judged on a queue it never
touched, and barred every later far cut. So a far cut is taken from the window the flow RUNS at
(`a_far_cut_binds_under_a_link_window_already_cut`). And the link's window cut 39-42 times a reply
on its own: the link's share of a delay reached ~860 ms against a least of 460 — most likely each
node's network task waiting for the one processor too (an arrival stamped late here, a forward
decoded late there; not measured apart) — so the link's window rose and cut around its target
where the whole
delay had pinned 2×32 (7.3-8.3 rows a forward against 6.6-6.9, 20-26 stale answers against 0-9, the
drafter 65-76 s a reply against 44-58).

**So it was off by default** (until 2026-11-06 — the next paragraph). Neither design won on this
rig, and for a reason that is the rig's: every row costs THIS node's drafter and its own layers on
the same processor as the far, which no window here measures, so the fewest rows always win and the
whole delay's pin at the floor is the best this rig can do. A card far on the real link — where
#388 came from: a far slow on its own for 12 s and 37 s, its forwards 21-54 ms over the least
otherwise — has none of that, and is gotcha #193's "second device class", the whole test. The far
reports its time only from a release carrying `features::SERVED_TIME` (bit 36); the A/B then runs
from this node (`real_link.sh`, served time on against off, ABBA × 3, prose and code), and the
default follows the measurement.

**On the real link with a card far it wins, so it is ON** (2026-11-06; A/B `SWARMLLM_FLOW_SERVED_TIME=0`).
`~/swarmllm-gate/deep/fr/real_link.sh`, `TAG=388b`, the published v0.3.274 binary, Qwen2.5-14B Q4_K_M
with this node's card holding shards 0-3 and `aa3d1e66` (RTX 3060, AU, least round trip 127-131 ms)
4-15, the 0.5B Q8_0 drafting, 160-token replies at temperature 0, ABBA × 3. At that distance a reply
takes the stream (the flow's line is 150 ms — 2026-11-04's attempt never ran the guard), so both arms
force the tree with `SWARMLLM_DRAFT_TREES=1`; every reply flowed (24 `a tree that flowed is complete`
lines). Decode tok/s:

| | served time read (on) | whole delays (off) |
|---|---|---|
| prose, six replies | 13.92-15.54, median 14.8 | 10.56-13.97, median 11.7 |
| code, six replies | 30.57-34.10, median 32.7 | 29.43-30.47, median 30.1 |
| link window cuts a reply | 0 | 18-24 prose, 2-7 code (to 2 rows a level) |
| most queue over the least: the link / the far | 9-17 ms / 120-255 ms | 207-303 ms, read whole |
| far trials cut / undone a reply | 2-9 / 0-2 | — |
| rows a forward, prose | 20.3-21.0 | 7.6-11.1 |

The whole delay's queue was the far's own time: the link's share stayed within 17 ms of its least
while the far was busy, so the rig's ~400 ms rise in the link's share (above) was the rig's one
processor. Replies: the six code replies of each arm are the same bytes (five of six without), and
the arms part at one near-tie word ("calculates" / "computes" — the check's width moves a card's row,
`arch-inference.md`); prose parts within BOTH arms alike, at story names ("Seabrook" / "Marisport"),
so no arm is more or less exact than the other. Not scored against llama.cpp (no whole 14B here).

**Copied runs** (2026-10-22, `~/swarmllm-318/copyrig.sh`, one binary, 385 ms, no rate limit, A/B
`SWARMLLM_FLOW_COPY=0`, arms alternating, two warm 400-token replies an arm, request-level tok/s):

| prompt | copy on | copy off | copied rows → walked a reply | the drafter's time a reply |
|---|---|---|---|---|
| a code edit whose reply copies a 135-line file | **43.5-46.7, 42.1-42.4** (flowed 47.5-53.2) | 22.6-24.5, 23.3-24.1 | 259-291 → 232-263 of 400 | 3.4-4.4 s vs 8.9-10.2 |
| the rig's chat prompt | 9.09-9.58, 8.83-8.98 | 9.20-9.66, 8.72-9.00 | 292-369 → 1-6 | 24.6-27.6 s vs 26.0-28.5 |

Every edit reply was the same text with copies on and off — a copy changes what is checked,
never what the tail draws — and llama.cpp ranks it first at all 400 tokens
(`score_against_reference.py`, the 1,513-token prompt the node counted). On chat almost every copy was wrong and cost nothing measurable: its
rows die like any unread branch, and the drafter ranks their followers by its own guesses. With
the far half on this rig's card, the edit's denser forwards queued the far half's answers
(200-360 ms over the least) and the guard narrowed to 3-6×128 with copies on and off alike.

**On the REAL link** (2026-10-23 01:51-02:16Z, `~/swarmllm-318/flowreal248.sh`). This machine ran
layers 0-13 of Qwen2.5-Coder-7B Q4_K_M and the 0.5B fp16 drafter, both on its RTX 3070 Laptop.
aa3d1e66 ran layers 14-27 on an RTX 3060, on .248, at a 428-437 ms least round trip. Greedy, the
rig's chat prompt (42 tokens); each node start asked 160, 400, 160 and 400 tokens; eight starts,
arms alternating; Windows up 25.4-25.8 h. Decode tok/s, four replies an arm and length:

| arm | 160 tokens | 400 tokens |
|---|---|---|
| flow, the .248 release binary | 12.21-16.14 (mean 13.45) | 14.03-15.03 (mean 14.56) |
| flow, main `e8e649d0` (flash context + heads-first) | 13.01-16.53 (13.95) | 14.35-15.23 (14.63) |
| tree rounds (`SWARMLLM_TREE_FLOW=0`) | 10.46-11.90 (11.37) | 11.04-12.52 (11.57) |
| chain stream (`SWARMLLM_DRAFT_TREES=0`), one start | 6.18-6.24 | 6.78 |

The flow beats the tree rounds by 18% at 160 tokens and 26% at 400, and the chain stream 2.1×. The
same link with .247 on 10-22 gave trees 8.41 / 9.36 and the stream 5.95 / 6.48 (§ drafter room), so
the default is 1.6× faster at 400 tokens. ⚠ The other stream start (16.3-23.1 tok/s after a 42.8 s
first token) was not a split. A peer holding the whole model joined after the rig built its exclude
list and was handed the reply whole (gotcha #940), so that start is left out.

*Where a flowed reply's time goes* (the `DSD: a tree that flowed is complete` line, 400-token
replies). On .248, of 26.8-30.9 s: drafting 15.1-17.4 s (55-56%), this node's half 8.2-9.2 s
(29-30%), waiting 3.5-4.3 s (13-14%). That was 476-541 forwards of 23.5-24.2 rows, with 12-17
misses and 22-24 rebases a reply. On main, drafting took 30.4 ms a forward against 32.0 (−5%) and the
near half 15.2 against 17.0 (−10%). Tok/s stayed the same because main ran MORE forwards (533-549
against 476-541) for the same 400 tokens: tokens a forward fell from 0.78-0.84 to 0.73-0.75. **So
the time split misleads: a cheaper requester grows more rows, not more reply.** What binds is how far
ahead along the model's path the tree reaches each round trip: ~6 tokens a 430 ms round trip. Yet a
forward adds three levels, and 9-10 forwards fit in a round trip. (2026-11-21, MEASURED with the flow's
`voided_levels` / `verdict_ms`: a forward deepens the tree only ~1.1 levels in prose — its rows go mostly to
alternatives — and the verdict delay is ~180 ms, so "430 ms" was this reading's arithmetic, not a measured
delay; `docs/plans/standing_ring.md` § 7.) **Moving the split point says the same**
(2026-11-16, FUTURE_WORK #411 "Also", `~/swarmllm-gate/deep/fr/real_link_bal292/`): the 14B over TH↔AU at
130-149 ms, this node the slower side (~40 ms a forward with its drafting) — 3 and 6 of its 26 layers moved onto
the far card (all on the card there) ran prose at 0.94x and 0.85x of the half split, code below it too. A
balanced stage time is not the flow's pace on a link this long.

Scored against llama.cpp, every reply has worst rank 2 (gap ≤ 0.238). The tree arms part from the
stream at token 4 (" device" rank 2, gap 0.076), a near-tie.

*The knobs, on the same link* (02:20-02:43Z, `~/swarmllm-318/flowsweep.sh`, main's build, arms by
env only, two starts an arm alternating, four replies an arm and length). Each request rebuilt
its exclude list and was kept only if the node logged a two-segment split through aa3d1e66
(gotcha #940); none was dropped.

| arm | 160 tokens | 400 tokens | 400-token replies: forwards, rebases, misses, waiting |
|---|---|---|---|
| **8 rows × 3 levels, 128 live (default)** | **14.00-16.78 (15.28)** | **13.84-15.37 (14.28)** | 510-569, 23-26, 14-19, 5.0 s |
| 256 live (`SWARMLLM_FLOW_LIVE`) | 12.22-16.07 (13.79) | 12.96-16.38 (14.53) | 475-578, 23-29, 10-19, 0 |
| 448 live | 12.48-14.38 (13.45) | 13.12-14.46 (13.75) | 598-637, 31-33, 18-23, 0 |
| 4 rows × 6 levels (`SWARMLLM_FLOW_ROWS`, `_LEVELS`) | 11.65-12.66 (12.22) | 12.24-13.19 (12.68) | 425-446, 19-20, 18-21, 1.0-1.4 s |

**No knob beats the default; the defaults stand.** A larger live budget ends the waiting but buys
no reply. The extra rows die, and with 448 kept the 512-row tree (`MAX_TREE_ROWS`) refills in 2-3
forwards. A rebase may only be sent once the one before it is answered, so rebases rise to 31-33 a
reply. Deeper, narrower calls cost the drafter 52-59 ms a forward against 29-31 and miss as often.

*Rows a level, again* (2026-10-23 12:55-13:14Z, `~/swarmllm-318/harness/realwide.sh`, the 656848b5
card build, greedy, 128 live, arms ABCCBA × 2): **16 a level** (37 rows a call, 47 ms busy — 21%
cheaper a row) 15.05-16.23 tok/s, waiting 7.6-9.4 s; **8 (default)** 15.57-18.21 unqueued, waiting
4.6-4.9 s (its first arm 11.9-12.3 under a far-end queue, guard cuts 14-22); **4**: one arm under the
queue (11.6-13.5), the other ran no flow (round trip unmeasured, gotcha #942). The default stands;
wider rows grow more rows a token and wait longer.

*Rows and levels, a third time: the flow no longer waits, and 8 × 3 still wins* (2026-11-15
17:53-19:14Z, `~/swarmllm-gate/deep/fr/real_link.sh` TAG=rows292, wide292, then lev292, main at a887074b7 built
as v0.3.292 ships, the 14B split [0, 26) here on the 8 GB card + [26, 48) on the Australian 12 GB card
at 123-145 ms, flow forced, 160-token replies, server-timed — gotcha #1112; rows292 and lev292 ABBA × 2, wide292
ABCCBA × 2; the far computer's `[26, 48)` all on its card throughout, by its own `resident` after each reply). Since #357 (b) and the card's tree kernels the default flow does not wait for the far end
(`waiting_ms` 0-7 in every reply): this node is the slower side, ~40 ms a forward (drafting ~14, its 26
layers ~26) against the far end's ~30 (`after_receipt_ms`, median). So the question was whether a
cheaper forward (fewer rows) or a fuller one (more rows, more levels) now wins. Neither does:

| arm | prose tok/s | code tok/s | rows a forward | here a forward: drafting + layers (ms) | tokens a forward (prose / code) | far end a forward (median) |
|---|---|---|---|---|---|---|
| 4 rows a level (`SWARMLLM_FLOW_ROWS=4`) | 15.06-15.33 | 40.48-42.43 | 12.6-13.1 | 12-13 + 23-24 | 0.56-0.57 / 1.51-1.52 | 24 ms |
| **8 × 3 (default)**, all three sittings | **17.61-19.93** | **40.94-45.43** | 23-25 | 13-16 + 25-28 | 0.72-0.82 / 1.65-1.82 | 30-31 ms |
| 16 rows a level (`SWARMLLM_FLOW_ROWS=16`) | 15.72-17.89 | 33.57-34.72 | 41-45 | 22-26 + 33-35 | 1.02-1.13 / 1.95-2.00 | 46-47 ms |
| 4 levels (`SWARMLLM_FLOW_LEVELS=4`) | 16.85-19.38 | 40.23-41.53 | 29-34 | 18-20 + 29-30 | 0.88-1.00 / 1.98-2.03 | 36-37 ms |
| 2 levels (`SWARMLLM_FLOW_LEVELS=2`) | 18.45-19.43 | 37.45-38.93 | 15.6-17.3 | 9-11 + 23-25 | 0.65-0.68 / 1.25-1.29 | 25-26 ms |

Doubling 4 → 8 rows costs a forward ~10% here (its 26 layers' weights are read once a forward whatever
its rows) and brings 41% more prose a forward, 12% more code. Doubling again to 16 brings another 37%
of prose and 12% of code, but the drafter's level leaves the one-kernel, one-graph path built for ≤ 8 rows
(§ "A tree level on a card") — drafting 14 → 25 ms — and the far end's share passes this node's, so the
flow starts to wait (0.5-0.8 s a prose reply). A fourth level costs the drafter ~5 ms a forward and the
far end ~6, for 10-25% more tokens a forward; a level fewer saves ~4.5 ms of drafting (a forward 15% cheaper)
and costs 17% of prose a forward and 27% of code — a code reply's long runs need the depth. The default stands. What the numbers say would win: a level
wider than 8 rows at the 8-row level's price on PROSE only (code gains 12% a doubling and loses it in
cost) — a width that follows the guess's confidence (`docs/plans/faster_than_local.md` § 13.2) — and a
split that gives this node fewer layers while it also drafts (FUTURE_WORK #411, "Also"). The law below
(E per round trip) describes 10-23's flow, which waited on the far end; this one is bound by the
slower side's forward instead: tok/s ≈ tokens a forward ÷ that side's ms a forward (0.80 / 41 ms ≈ 19.5
prose, 1.76 / 40 ms ≈ 44 code — arm 7 measured 19.41 and 43.79). This node's 26 layers are not slow for their work:
llama.cpp (`llama-bench` 4b1a27f, `-fa 1`, the same card, the live node idle beside it, 7 repeats) reads 24 rows
through Qwen2.5-Coder-7B Q4_K_M at 1,023 tok/s (pp24: 23.5 ms, ~0.79 ms a layer net of the head) and 12 rows at
575 (pp12: ~0.70 ms a layer); scaled by the weights a layer (~167 MB for the 14B against ~141 MB) that is ~0.93 and
~0.83 ms, against the flow's 1.0 and 0.91 here — tree attention and the token table included, within ~10%. So the
lever is not the kernels: it is the drafting (~35% of this node's forward) and how many layers this node takes
beside it. The drafting is not slow for its work either: a level of 8 rows costs ~4.5 ms here, and llama.cpp reads
8 rows through the same 0.5B Q8_0 in ~4.1 ms (pp8 1,948 ± 338 tok/s) — a forward of a small model on a card is
bound by its launches, not its weights, so what would cut it is fewer serial drafter forwards for the same depth
(EAGLE-style one-layer heads, a block drafter), not a faster kernel.

**The law this reads as: a flow advances about E (the tokens the drafter's live rows get right)
per round trip.** 14-15 tok/s × 0.45 s ≈ 6.5 tokens. The tree rounds on the same link get 6.3-6.8 a round
(59-63 rounds for 400 tokens, ~0.58 s each, with up to 416 rows grown beside the check). The flow's win is
entirely in the period: it pays the round trip and nothing else, as the formula at the top of
`docs/plans/large_model_splits.md` (tok/s = E_N / P) says. E grows only about logarithmically with the
rows. So the next factor has to come from E itself: a drafter that guesses better on the card,
copied text where the reply repeats (§ copied runs: 2× on an edit), or a shorter round trip (near
chains). Not from rows, levels or the window.

*Levels on the recurrent 9B, captured: two beat three* (2026-11-22 21:50-22:23Z, `real_link9b.sh` flowc, TAG
rf9b11 then rf9b12, binary rf10 = main c763fce1c's code under `SWARMLLM_FLOW_GRAPH=1`, Qwen3.5-9B parts 0-4
[0, 17) here and 5-9 + the head on the Australian card, Qwen3.5-0.8B Q8_0 drafting on this card, 160-token
greedy replies, the client's decode_tok_s; ABCCBA twice; 0 refusals of any kind in 12 arms):

| levels a call | prose tok/s | code tok/s | here a forward: drafting + layers (ms) |
|---|---|---|---|
| 1 (`SWARMLLM_FLOW_LEVELS=1`, rf9b12 only) | 15.79, 14.98 | 28.27, 27.53 | 9.0-9.8 + 14.2-14.9 |
| **2 (the default for a walk-carrying flow since)** | 14.65, 15.19; 15.41, 14.54 | 25.88, 24.90; 27.95, 25.04 | 17.1-17.9 + 19.3-20.5 |
| 3 (before) | 14.38, 13.94; 14.24, 13.31 | 23.60, 23.13; 25.28, 24.39 | 25.0-27.1 + 21.5-23.8 |
| 4 (rf9b11 only) | 13.93, 14.00 | 22.04, 22.12 | 34.4-37.8 + 25.7-28.4 |

Unlike the 14B's (above), this node is the slower side by far — the far end never waited for (`waiting_ms` 0) — and
a captured drafter level costs ~8.5 ms of a ~48 ms forward, so a level fewer is ~23% of the forward for ~17% of
its tokens. One level reads best in its one sitting, within two's spread; its forward is cheaper still in this
node's layers (14 against 19-20 ms: 8 rows may be a captured step there, unchecked) and its forwards half again as
many across the link, which a slower far end would pay — measure it against two where the far end is the slower
side before moving the default (FUTURE_WORK #228). Another family's flow keeps three (`dsd_flow::levels_by_default`).
A second sitting of one level against the shipped two (rf9b14, 22:41-22:52Z, main be8b85b1c's CUDA build, ABBAAB):
one 15.63 / 16.74 / 15.75 prose and 27.12 / 27.19 / 21.67 code, two 14.83 / 14.90 / 15.33 and 24.81 / 23.65 / 24.72 —
one ahead again (pace 24-26 against 38-40 ms; 382-418 forwards a prose reply against 273-279), on a link where
this node is the slower side. Where the far end is, fewer, wider forwards serve it better (the 14B's sweep above),
so the count wants choosing by which side is slower, not a constant (FUTURE_WORK #228).
**A third sitting, and the count stays two** (2026-11-23 07:11-07:21Z, rf9b22, `run_rf9b_22.sh` ABBA, main
18088f87b + the reply line's `here_ms_a_forward` / `far_said_ms_median`; the choice built as `LevelChoice` — one
level while this node waited ≤ 5% of its recent time, two from 15% — against `SWARMLLM_FLOW_LEVELS=2`). This node
never waited, so the choice grew one level every call (444-451 of 444-451): prose 14.14 / 13.88 and code 25.24 /
23.03 tok/s against two's 14.17 / 15.24 and 22.02 / 28.37. Over the three sittings one level averaged 15.3 prose and
25.7 code against two's 14.9 and 25.2 — inside every sitting's spread — and it cost the FAR card more: 460 forwards a
prose reply at a median 19 ms of its own time (`far_said_ms_median`) against 288 at 24-25 ms, ~28% more of the far
card a reply, at 1.6× the messages. A far card serves others too, so a level fewer is not worth that for no
measured gain: the choice was not shipped, and two stay for a walk-carrying flow. Where the far end is the slower
side the count may want to be deeper, not shallower — unmeasured (the argmax design in FUTURE_WORK #228).

*Where the layers sit, on the same link: the shipped split is as good as any* (2026-11-23 05:07-05:32Z, `real_link9b.sh`
flowc, `~/swarmllm-gate/deep/fr/run_rf9b_{18,19}.sh`, TAGs rf9b18_* and rf9b19_*, main bbe2e17f4's CUDA build, Qwen3.5-9B,
the Australian RTX 3060 holding all ten parts, Qwen3.5-0.8B Q8_0 drafting on this card, 160-token greedy replies, one
sitting per shape, orders ABBA then ABCCBA). This computer drafts AND runs its own layers in turn, so fewer layers here
should shorten its forward; the far card has to take them:

| parts here (layers) | prose tok/s | code tok/s | here a forward: near ms | waiting | far queue most / guard least |
|---|---|---|---|---|---|
| **0-4 [0, 17) (shipped)** | 14.65, 14.44, 14.54, 13.31 | 24.64, 23.11, 27.92, 24.19 | 21-24 | 0% | 5-53 ms / 8x128 |
| 0-3 [0, 13) | 14.91, 14.34 | 23.89, 22.69 | 17-18 | 0-1% | 25-71 ms / 8x64-128 |
| 0-2 [0, 9) | 14.10, 14.10 | 27.80, 27.50 | 11-13.5 | 12-19% | 113-250 ms / 8x32-43 |
| 0-1 [0, 5) | 11.27, 13.17 | 18.72, 18.60 | 7-9.5 | 14-41% | 353-396 ms / 8x64 |

The forward here shrinks as planned, but the far card's grows past it: from 0-2 its forwards queue, the guard
cuts the tree (`FlowGuard`) and each forward carries fewer tokens (0.52 a prose forward at 0-2 against 0.59 at 0-4).
`far_least_ms` is the far card's FASTEST forward, not its typical one — a balance worked out from it (k ≈ 7 layers
here, ~1.35x) was wrong. Read: with a drafter on the driving card, the stages are near balance at the shipped
split; at 0-4 the far card still has slack (no cut, queue ≤ 53 ms), so what shortens THIS computer's work — the
drafter's levels above all — pays there, and moving layers does not. Prior art for the objective: PipeDream's
partitioner minimises the slowest stage; SpecPipe and FlowSpec put the drafter on a device of its own.

*The drafter, on the same link* (02:44-03:11Z, `~/swarmllm-318/flowdraft.sh` then `flowfmt.sh`,
main's build, arms by the one drafter H holds, alternating; every DSD line named that drafter with
`drafter_on_card=true`). 400-token replies:

| drafter (on the card) | tok/s | misses | drafting a forward | waiting a reply | tokens a forward |
|---|---|---|---|---|---|
| **Qwen2.5-Coder-1.5B Q8_0** (1.8 GB) | **16.30-16.77 (16.46)** | **10-11** | 25.0-25.7 ms | 4.5-5.9 s | 0.80-0.85 |
| Qwen2.5-0.5B Q8_0 (645 MB) | 14.74-16.38 (15.57) | 17-19 | 14.5-15.2 ms | 9.5-11.3 s | 0.73-0.80 |
| Qwen2.5-0.5B fp16 (1.2 GB, f32 on the card, #308) | 13.60-14.25 (13.98) | 17-22 | 28.0-28.6 ms | 4.5-5.6 s | 0.70-0.74 |
| Qwen2.5-Coder-0.5B Q8_0 (645 MB) | 11.96-12.20 (12.06) | 39-41 | 13.9-14.4 ms | 15.9-16.7 s | 0.66-0.68 |

At 160 tokens the order is the same: 16.33, 14.55, 13.87-14.19 and 10.97. The two copies of one
0.5B guess alike (17-19 misses against 17-22). The Q8_0 copy pays half the drafting, and that half
comes back as waiting, because the flow is already at its round-trip wall: +10-14% (15.57 against
13.61-14.16). The 1.5B misses half as often and wins although each of its forwards costs more,
exactly as the law above says. A miss costs about a round trip: the coder 0.5B's 40 misses at
~0.43 s are its 16 s of waiting. ⚠ **Every figure before this table used the fp16 0.5B**, a copy no
node picks over a Q8_0 one (`engine_drafter::largest_that_can_draft` sorts the largest model first,
then the fewest bytes a guess reads). With both held, a node takes the 1.5B, so the field already
runs the winner where the 1.5B is there. On this card that ranking is right; on a processor it is
unmeasured (FUTURE_WORK #134, device-aware drafter choice). The coder 0.5B lost on this chat
prompt; a code prompt is unmeasured.

**A small drafter may be HALF its target, where a card is in play** (2026-10-24,
`engine_drafter::within_reach` + `small_drafter_fraction`). The table's winner was the largest the
size rule then allowed — a quarter of the target by layers × width², set from Leviathan et al.'s
one-machine drafters, never measured here. Qwen2.5-Coder-3B Q4_K_M (151 M against the 7B's 360 M,
0.42; 1.96 GiB, under the fetch cap) was shut out. Same link and far peer (aa3d1e66, RTX 3060,
0.3.248), one binary (`~/swarmllm-318/f7/swarmllm` = `99bff582` + `SWARMLLM_DRAFTER_MAX_FRACTION`),
QUIC forced per arm and checked (`H: to the far peer over: 1 udp` every arm), greedy, both
drafters on this card, the DSD line naming each arm's drafter (`~/swarmllm-318/harness/realdraft3b.sh`
17:14-17:31Z 10-23, ABBAABBA × 2 × 400 tokens; the code edit `drafterval.sh` part 1, ABBA × 2 × 400,
`copy_edit_prompt.txt`; Windows up 10.5-10.9 h):

| drafter (on the card) | chat tok/s | chat misses | code edit tok/s | code misses |
|---|---|---|---|---|
| **Qwen2.5-Coder-3B Q4_K_M** | **16.93-19.79 (18.09)** | **0-5 (3.2)** | 62.12-64.34 (63.0) | 0 |
| Qwen2.5-Coder-1.5B Q8_0 | 12.84-17.72 (15.95) | 8-21 (10.8) | 64.29-66.30 (65.4) | 0 |

A flow call of the 3B costs ~33 ms against the 1.5B's ~25 (drafting 13.4-14.2 s of a ~21 s chat
reply, 404-427 forwards against 487-594). Where the 1.5B misses, each miss is a round trip and the
3B wins 13%; where neither misses — a code edit, 40-50 copied runs a reply — the extra drafting is
a 4% loss. Chat is the common case, so the half.

**Where it does NOT hold** — the rig (`~/swarmllm-318/harness/drafter318.sh`, QUIC netns at 5 ms,
Qwen2.5-Coder-7B split 0-3 | 4-7, arms c15, c3, c3, c15):

- **Both halves on this one card**: no room left for either drafter there, so both ran on the
  processor; the first 200-token reply took 38.2/38.7 s with the 3B against 32.6/31.0 s with the
  1.5B (its load and slower guesses), then γ = 0 for both ("guessing did not pay on these machines
  last time") and the same 42-44 tok/s.
- **Everything on the processor** (`CPU=1 FORCE_TREES=0`): the 3B kept 0.729 of its guesses against
  the 1.5B's 0.744, at 73.1-73.4 ms a guess against 64.8; first 120-token reply 1.86-1.89 tok/s
  against 2.12-2.20, then γ = 0 and 6.39-6.40 against 6.46-6.64. On a long link a chain from a processor
  spends its round guessing (a missed seed waits ~300 ms, above), so a dearer guesser that guesses
  no better can only lose there.

**So the rule**: a drafter reading at most `SMALL_DRAFTER_READS` (= `MOST_DRAFTER_BYTES_TO_FETCH`,
2 GiB) a guess may be `1 / drafter_max_fraction()` (½) of its target on a node whose card is in
play (`ModelProcessPool::card_in_play`); any larger drafter, and every drafter on a node without a
card, keeps `LARGE_DRAFTER_MAX_FRACTION` (¼). A larger one is only ever one the owner holds — a
7B for a 14B, ~3× the 3B's cost a guess, where the flow's drafter already filled 65% of the reply.
Planner, request and download pass choose through the one `largest_that_can_draft`, so the room
left (#275) is the drafter's that will be chosen. A/B `SWARMLLM_DRAFTER_MAX_FRACTION=4` (the rule
before, on a card). Tests: `the_largest_small_drafter_within_half_its_target_is_chosen` (red at 4),
`a_large_drafter_is_held_to_a_quarter_of_its_target`, `a_node_without_a_card_holds_every_drafter_to_a_quarter`.
**A drafter in system memory reads at most 2 GiB a guess, whatever its target** (2026-10-30,
#373, `engine_drafter::may_guess_there`, `ModelProcessPool::guest_fit_beside` → `GuestFit`). The
fractions above scale with the target: a quarter of Llama-3.3-70B (80 × 8192²) is a 10 GB drafter,
and Llama-3.1-8B (32 × 4096², exactly a tenth) was chosen on this card node from 10-29 18:06Z —
its worker in system memory, the card full of the 70B's [0,16). Same binary
(`~/swarmllm-70b/swarmllm-pg`), route pinned (`SWARM_ROUTE` exclude 99aafc41 + 96842635,
`pretend_peer_holds` aa3d1e66 = shards 15-78: this node [0,16) + the AU RTX 3060 [16,80)), the
continuous stream, 3 guesses a chunk, window 3, arms ABCCBA (`~/swarmllm-70b/ab70d3.sh`, 19:46-20:39Z
10-29, Windows up 36.9-37.6 h, 0 driver events); the 3B forced with `SWARMLLM_DRAFTER_MAX_FRACTION=16`
and checked by the `drafter=` field of every reply (=10 kept the 8B on the exact tie, gotcha #994):

| drafter (in system memory) | ms a guess | decode s, three 96-token replies | kept a guess |
|---|---|---|---|
| **Llama-3.2-3B Q4_K_M** (~1.65 GB a guess) | 52-62 | **133.8, 141.6** (pre-draft on: 135.9, 136.7) | 0.730-0.814 |
| Llama-3.1-8B Q4_K_M (~4.4 GB) | 130-139 | 160.2, 161.1 | 0.699-0.792 |

The stream builds each chunk by drafting it, so with the 8B three chunks (3 × 136 ms + this node's
16 layers each) outlast the ~1.25 s round trip and the window is never full. Same shape as the
everything-on-the-processor rig above (a dearer guesser that guesses no better can only lose
there), and as "Decoding Speculative Decoding" (Yan, Agarwal, Venkataraman 2024, arXiv 2402.01528,
LLaMA-65B/OPT-66B targets): the drafter's latency, not its accuracy, decides the speed-up. Offline
over 747 of the 70B's own tokens the 8B took its first choice 0.855 against the 3B's 0.846
(`~/swarmllm-70b/ranks70.out`). A drafter on a card keeps the fractions. A/B
`SWARMLLM_PROCESSOR_DRAFTER_READS=any`. Tests
`a_drafter_on_the_processor_reads_no_more_a_guess_than_a_small_one`,
`a_guests_admission_says_where_it_would_land`.

**A drafter on a card is chosen before a larger one in system memory** (2026-11-22,
`engine_drafter::largest_that_can_draft` ← `admitted`'s `DrafterPlace`). Size first took the largest
drafter admitted ANYWHERE, and #373's bound let a 1.5B (~1.6 GB a guess) into system memory beside a
0.5B that fit the card. Only a drafter whole on a card lets a tree flow (`dsd_tree::trees_wanted` asks
the drafter's worker), so the larger one did not guess worse — it turned the flow off. Qwen2.5-14B
Q4_K_M, this laptop + AU aa3d1e66 (RTX 3060), `real_link.sh` TAG=drafter1122, ten arms in one sitting
(04:38-04:53Z, Windows up 15.9-16.2 h, 0 driver events), main `295097004`'s CUDA build, 160-token
greedy replies, the client's decode_tok_s:

| arm | layers here | drafter (where) | code | prose |
|---|---|---|---|---|
| flowhalf × 2 | [0,24) | 0.5B (card) | 43.3, 41.1 | 19.2, 18.9 |
| flowhalf15 × 2 | [0,24) | 1.5B (system memory; 0 flowed trees) | 14.3, 13.9 | 7.6, 6.8 |
| flowq05 × 2 | [0,16) | 0.5B (card) | 36.3, 34.7 | 17.0, 16.6 |
| flowq15 × 2 | [0,16) | 1.5B (card) | 45.1, 41.2 | 19.2, 18.8 |
| flowq3 × 2 | [0,16) | 3B Q4_K_M (card) | 37.6, 37.5 | 19.3, 18.8 |

On the card the larger drafter still pays at a fixed split (the 1.5B +22% code, +13% prose over the
0.5B at [0,16)) — but no more than keeping 8 more layers here with the 0.5B did (flowhalf ≈ flowq15):
the far card ran 24 layers instead of 32. The 3B kept as many guesses on prose and cost its calls on
code. The node's choice: of the drafters that would guess on a card the largest, else the largest in
system memory (#373's bound still applies). A/B `SWARMLLM_DRAFTER_PLACE=size`. Prior art: llama.cpp's
guidance for a partly offloaded target is the draft model fully on the GPU (`--gpu-layers-draft`
apart from `-ngl`); vLLM and SGLang never place a drafter off the GPU. Test
`a_drafter_on_the_card_is_chosen_before_a_larger_one_in_system_memory` (red under the switch).
**Verified on the real link** (`real_link.sh` TAG=drafterfix1122, 05:55-06:05Z, the fix's CUDA build
`317b04b4`, the 0.5B and the 1.5B BOTH held — `DRAFTER2=` — at flowhalf's [0,24), ABBA): the fix chose
the 0.5B and every reply's tree flowed — code 44.3 / 44.7, prose 17.5 / 17.6; the same binary under
`SWARMLLM_DRAFTER_PLACE=size` chose the 1.5B, no tree flowed — code 12.9 / 13.5, prose 6.2 / 7.4.

**Guessing the next chunks while the window is full does not pay at 3 guesses** (same run): the
drafter growing a tree of the oldest chunk's likeliest refusals while the far end checked
(Speculative Speculative Decoding, arXiv 2603.03251) fired only once the drafter had idle time —
0-1 trees a reply with the 8B, 5-22 with the 3B, 9-21 chunks a reply taking guesses from them —
and ran past its time budget by up to 141 ms; the replies took 136.3 s against 137.7 (two arms
each, within the arms' spread). Not shipped; the patch is kept (`~/swarmllm-70b/predraft_dsd_stream.patch`)
for a wider chunk, where the simulation put its gain (5 guesses + ranks 2-3: +16-22% if the far
end's check is flat in rows) — measured at 5 the same evening, it gained nothing (§ "A chunk is as
wide as it pays").
**A node already holding a smaller drafter fetches the larger one beside it** (#331, 2026-10-24):
`drafter_to_acquire` answers the held drafter AND the next step, and prune keeps both until the
larger one is held and chosen — `docs/invariants/memory.md` § "A split with no drafter fetches one".

**With the 3B the flow keeps three levels of 8 rows and 128 live rows** (2026-10-23 night, the
real link, round trip 393-400 ms, the same binary, QUIC, greedy chat; a throwaway first arm, then
ABBAABBA or ABCCBA, 8 replies of 400 tokens an arm; `~/swarmllm-318/harness/realflow{lv8,rows,wide}.sh`).
The sweep that chose them ran with the 0.5B while the flow still waited; with the 3B it drafts, so
it was run again. Means a reply; a forward is one drafter call and this node's layers after it:

| arm | tok/s | tokens a forward | drafter ms a forward | near ms a forward | waiting s |
|---|---|---|---|---|---|
| **3 levels × 8 rows, live 128** | 15.39-18.27 (17.21-17.77 by run) | 0.90 | 33.1-33.3 | 13.9 | 1.8-2.0 |
| 2 levels × 8 | 16.69-18.34 (17.42) | 0.75 | 26.7 | 13.2 | 1.6 |
| 3 × 4 rows | 15.12-17.85 (16.60) | 0.76 | 33.1 | 12.3 | 0 |
| 3 × 16 rows, live 128 | 15.03-15.90 (15.48) | 1.14 | 43.2 | 16.7 | 4.8 |
| 3 × 16 rows, live 256 | 13.79-16.87 (15.53) | 1.06 | 48.1 | 18.3 | 0.55 |

A first ABBA read had two levels ahead by 4% (18.33 against 17.68); the longer run did not hold it.
Half the rows cost the drafter nothing less and walked a sixth less. A level of 16 rows is not
captured (`cuda_graph::MAX_POSITIONS`, 8) and costs ~10 ms more a call. At 128 live rows it filled
the budget and waited. At 256 it stopped waiting but paid more a forward than it walked.

*The drafter's call is the model, not the flow's path* (`~/swarmllm-318/harness/drafter3b_levels.sh`,
`prefill_bench SWARM_BENCH_GROW=<rows>,8`, the 3B Q4_K_M 600 deep, idle card, min of 7, two passes):
8 rows from nothing (one read of the root) 8.1-8.2 ms, 16 rows 19.2-19.5, 24 rows 30.3-30.4, 32
rows 41.3-41.4. Each level of 8 rows costs ~11.0 ms, and the flow's three-level call (33.1) is that
plus ~3. So the flow sits at two bounds at once: its reach, ~7.4 tokens a 434 ms answer, and this
node's compute, 47 ms a forward for 0.9 tokens. Every knob above trades one for the other.
Nor does the ranking: a row-level replay (`examples/flow_rows_sim.py`, which reproduces the
measured order) found nothing better than best-first by path probability. Holding back rows past
the walk's round-trip reach lost 1-9%, and a bonus for depth or 192 live rows gained under 1%.
What moved it was the drafter's first-choice rate, ~15% a reply for each 4 points.
**What is left**: a cheaper level (8 rows cost 11.0 ms against one row's 8.1), or a drafter that
guesses better for what it costs. A smaller model drafting for the 3B (staged drafting) does not
pay: `docs/plans/split_speculation.md` § "What the literature says".

**The flow's speed is the drafter's ranks** (2026-10-24, `examples/drafter_ranks.py`). A greedy
reply's far-end draws are the target's first choice at each position of that reply, so ONE
teacher-forced pass of the 7B's own reply through the 7B and through a drafter
(`logits_reference_probe` with `LOGITS_PROBE_MODEL`, on the processor, a minute each) gives every
draw's rank in the drafter's list, with no link. `flow_rows_sim.run(trace=…)` replays the flow on
those ranks at the call cost the real flow logged, and on the refrigerator prompt (400 tokens) it
reproduced the real link (table above and § "A small drafter may be HALF its target"):

| drafter (call) | first choice | outside its 8 | replay tok/s | real tok/s |
|---|---|---|---|---|
| Coder-3B Q4_K_M (33 ms) | 0.820 | 1.2% | 17.2 | 17.2-18.1 |
| Coder-1.5B Q8_0 (25 ms) | 0.820 | 2.0% | 15.8 | 15.95-16.46 |
| 0.5B fp16 (28 ms) | 0.756 | 3.7% | 14.0 | 13.98 |
| Coder-0.5B Q8_0 (14 ms) | 0.701 | 8.2% | 11.1 | 12.06 |

It counts 1.3-2× the real misses (8 against 3.2 for the 3B) but matches tokens a forward (0.93
against 0.90). Priced on the 3B, refrigerator / a code-writing prompt (23.6 tok/s replayed):
- a call at 2/3 or 1/2 its cost: +6-8% (18.2 / 25.0-25.5) — the cheaper level is worth that much;
- 16-row levels as cheap as 8 (a 16-row capture): +5-8% at best (2 × 16, 256 live, 25 ms: 18.6 /
  24.8); at the measured 16-row cost it reproduces the real loss; 256 live rows −2%, 4 levels ±0;
- a temperature on the ratings: the probabilities are near calibrated already (the 3B's log-loss
  of the target's choice is least at T 0.85, 0.560 against 0.573 at 1), and T 0.85 gave +5% / −1%;
- every draw the drafter's first choice: 26.5 / 37.5, **+54-59%**. Of that, words outside the top 8
  cost 4-6%; the draws at ranks 1-7 cost ~30% (24.5 / 34.7 made first choices). They ARE in the
  tree, but best-first put most rows under the first choice, so the walk enters a shallow branch
  and waits a round trip for rows under it.

So on a long link the flow is held by how often the target takes the drafter's second or third
choice, and no knob, ranking or cheaper call gets that back — only a drafter that agrees with the
target more often (or one fed the target's own state). The 3B over the 1.5B holds across ten prompts
(five chat, five code-writing, 3,720 positions): first choice 0.779 against 0.755 in chat and 0.916
against 0.902 in code, outside its 8 1.6% against 3.0% and 0.1% against 0.2%, and it replays faster on
nine of the ten (chat +2-14%, code +1-9%; only the one CSV prompt went to the 1.5B, 25.8 against
23.6). T 0.85 across the ten: chat +0-4%, code −0.2 to −2.7%, +0.6% on average — not a switch.
A code edit is copied: every drafter 0.998-1.000. A drafter's flow speed varies more with the
prompt than with any knob: the 3B replays 10.1 tok/s on a short story and 43.3 on a binary tree.

**For a 14B target the 3B is still the drafter to hold** (2026-10-24, `~/swarmllm-318/ranks14/`:
`gen14.py` — the 14B's own greedy replies from the llama.cpp reference GGUF, ids kept as generated —
then `run14.sh` and `sim14.py`; eleven prompts, 4,245 positions, Qwen2.5-14B-Instruct Q4_K_M as the
truth). First choice: coder-7B 0.859, coder-3B 0.838, coder-1.5B 0.817, 0.5B 0.796 (outside the 8:
0.7%, 1.2%, 2.4%, 3.2%). Replayed on the long link with the halves' compute doubled for a 14B (far
40 + 1.0 ms a row, near 19 + 0.36): the 3B at its measured 33 ms 19.9 tok/s (code 27.4, chat 10.9);
the 7B 19.4 at an assumed 55 ms a call and 17.8 at 70 (its call on the card is unmeasured; scaled
from its 18.5 ms a decoded token, ~60), the 1.5B 18.0, the 0.5B 16.3. So the 7B's +2 points pay only
if its call is ≤ 55 ms, and only in chat (12.2 against 10.9) — code goes to the 3B. Nothing to
change: the 7B (4.7 GB) is past `MOST_DRAFTER_BYTES_TO_FETCH` (2 GB), so `largest_that_can_draft`
already picks the 3B. Every draw the 3B's first choice replays 26.4 (+33%) — as for the 7B target,
the headroom is a drafter that agrees with the target more, not a larger one.

**A drafter that agrees with the target more is one trained AS the target was** (2026-10-29, #370).
Every drafter ranked above was a coder model; the 14B is the general Instruct. The general Qwen2.5
1.5B (Q8_0) and 3B (Q4_K_M) and the coder 0.5B, ranked the same way (`run_general.sh`, `run_c05.sh`;
chat = the four chat prompts, 1,438 positions; code = the six code-writing ones, 2,406):

| drafter | chat first choice | code first choice | replayed chat / code tok/s |
|---|---|---|---|
| coder 0.5B Q8_0 | 0.592 | 0.820 | — |
| general 0.5B Q8_0 | 0.691 | 0.827 | 8.30 / 22.88 |
| coder 1.5B Q8_0 | 0.698 | 0.858 | 9.23 / 25.27 |
| general 1.5B Q8_0 | 0.745 | 0.868 | 10.39 / 25.33 |
| coder 3B Q4_K_M | 0.745 | 0.868 | 10.92 / 27.40 |
| general 3B Q4_K_M | 0.784 | 0.879 | 11.78 / 26.31 |

The general one wins at every size, by 4-10 points in chat and ~1 in code; the general 1.5B equals the
coder 3B. Replayed (`sim_general.py`, the halves doubled as above) the coder 3B keeps a 4% lead on
code — its code guesses are more confident, so the tree goes deeper under them — and the general one
leads chat by 8%; by time a token over both, the general one is ~4% ahead. On the REAL TH↔AU link
(binary `cb68c5ca`, the default shape at 24 of 48 layers here, arms alternating in one run, Windows up
24.6-25.0 h, 0 driver events): the 0.5B pair in the FLOW (`TAG=drafterline05`) — prose 7.67 / 8.73
tok/s against 6.32 / 6.53, misses 17-20 a reply against 30-35, round trips waited 45 against 54-58;
code 20.4 / 28.8 against 20.7 / 22.2, misses 1-2 and 16-18 round trips both (the spread is the link's).
The 3B pair (`TAG=drafterline`) did not fit on this 8 GB card beside 24 layers (2.7 GB of it held by
the desktop) and ran the continuous stream with the drafter on the processor (62 ms a guess): prose
4.18-4.38 against 3.43-3.61 (123 of 207 guesses kept against 107 of 222; 77 round trips against
100), code 7.28-7.91 against 7.26-7.90 (148 of 174 kept both). So the line breaks a TIE in size and
nothing more: size still decides first (the coder 3B replays ahead of the general 1.5B), and a node
holding a drafter of another line fetches one the same size of the target's
(`HeldDrafter::beaten_by`) — a different model, never another copy. The line is read from the model
id (`release_line`): the general uploads' headers have no `general.basename` and name themselves
`qwen2.5-3b-instruct` where the coder's say `Qwen2.5 Coder 3B Instruct AWQ`; a misread line only
loses the tie, the order before. An id spells a two-token tag with a hyphen (`q8-0`, `q6-k`,
`iq4-xs`), and until the pre-release review the quantisation was stripped only as one token or
three, so every Q8_0 drafter — the 0.5B and 1.5B ones here — kept its tag and matched no target
(gotcha #991; `quant::inferred_base_name` now tries the last two). Literature: DistillSpec (Zhou et al., ICLR 2024, arXiv 2310.08461)
names alignment of the drafter with the target the main lever and gains 10-45% over standard
speculation by distilling the drafter toward it; a sibling fine-tuned as the target was is part of
that alignment at no cost.

**…but on a CODER target the general line drafts better too: a general line before a coder one at a size tie**
(2026-11-26, `engine_drafter::line_rank`). The rule above was measured on a GENERAL target only, and read as "trained AS
the target was" — which predicts the coder sibling wins on a coder target. It does not. Qwen2.5-Coder-7B-Instruct Q4_K_M,
its own greedy replies to the 11 rig prompts (2,200 positions: 9 prose, 2 code), `~/swarmllm-ref/spec/greedydump.py`, the
two 0.5B Q8_0 drafters (general: rebuilt from the test-models `qwen2.5-0.5b-instruct-q8-0`, reproducing the 11-22 dump
prompt for prompt; coder: `~/swarmllm-ref/spec/qwen2.5-coder-0.5b-instruct-q8_0.gguf`), scored by
`~/swarmllm-distill/score_m1.py` (standing_ring_sim's `replay`; it reproduces that plan's 14B table exactly):

| drafter | prose first choice | prose m(8, deep) | code first choice | code m(8, deep) |
|---|---|---|---|---|
| general 0.5B | 0.644 | 0.201 | 0.882 | 0.058 |
| coder 0.5B | 0.571 | 0.256 | 0.880 | 0.055 |

The general one leads on every one of the nine prose prompts (by 0.025-0.130); code is level. Together with the
10-29 table (general target, three sizes) nothing measured favours the coder line, so `line_rank` ranks a coder
line after a general one WHATEVER the target's line, then the target's own line as before — a general target's
order is unchanged. Before it, a coder target drew the coder 0.5B and a node holding the general one FETCHED the
coder one beside it (`HeldDrafter::beaten_by`). Not measured: the 1.5B and 3B pairs on a coder target (the 1.5B run
heat-stopped this laptop's processor in its first arm, gotcha #1184), and tok/s on a real link. Prior art:
llama.cpp's `--fim-qwen-7b-spec` / `--fim-qwen-14b-spec` presets draft a coder target with
`ggml-org/Qwen2.5-Coder-0.5B-Q8_0-GGUF` — for fill-in-the-middle code completion, where the two tie here.

**The flow has its own distance line: 150 ms, not the tree rounds' 300** (2026-10-23,
`FLOW_LEAST_ROUND_TRIP_MS`). The 300 ms line (`TREES_LEAST_ROUND_TRIP_MS`) was set for tree ROUNDS
before the flow existed, and the flow inherited it, so every link under 300 ms — most links between
continents: this machine reaches the Europe peers at 206-236 ms — took the chain stream. Rig:
`~/swarmllm-318/flow318.sh` (QUIC netns, every packet delayed for the round trip, Qwen2.5-Coder-7B
Q4_K_M split 0-3 | 4-7, both halves AND the 0.5B Q8_0 drafter on this one RTX 3070 Laptop), the
main build `e8e649d0`'s code (`~/swarmllm-318/f2/swarmllm`), arms by env only —
`SWARMLLM_DRAFT_TREES=1` (the flow, forced past the line) against `=0` (the chain stream) —
alternating flow, stream, flow, stream; 400-token greedy replies, the first of each node start left
out (it carries the load), so four warm replies an arm (outputs `~/swarmllm-318/flowgate{100,120,150,220,300}/`,
logs `flowgate.out`, `flowgate2.out`; Windows up 0.7-1.2 h):

| round trip | flow tok/s | chain stream tok/s | flow ÷ stream | flow waiting a reply |
|---|---|---|---|---|
| 100 ms | 19.44-21.00 (20.5) | 21.76-21.86 (21.8) | 0.94 | 0-0.1 s |
| 120 ms | 18.97-21.81 (20.0) | 18.99-19.31 (19.2) | 1.04 | 0-0.08 s |
| 150 ms | 18.85-20.04 (19.4) | 16.24-16.29 (16.3) | **1.19** | 0-0.15 s |
| 220 ms | 14.88-18.92 (16.5) | 11.60-11.69 (11.7) | **1.42** | 0.36-0.68 s |
| 300 ms | 12.56-13.28 (12.9) | 8.65-8.67 (8.7) | **1.48** | 0.7-2.2 s |

The chain stream fits `2.78 tokens ÷ (round trip + 21 ms)` at every point. Below ~220 ms the flow
stops waiting and is bound by this node's own work (drafting + its half, ~50-56 ms a forward on the
shared card), near 20 tok/s: so the two cross at ~110-120 ms here. **The rig leans against the
flow**: the far half shares this card, and the flow sends ~22 rows a forward against the stream's
few, so in the field — the far half on its own machine, the requester's forward ~30 ms (the real
link's drafter table) — the flow's ceiling is higher and the crossing nearer. The line is put where
the flow measured a clear win on this rig, 150 ms, not at the tie. **A reply whose tree cannot flow
keeps the rounds' line** (`dsd_tree::least_round_trip_ms`): a peer without bit 31 gets tree rounds,
which lose to the stream under 300 ms. So the decode loop asks `flow_possible` on the stream shape
BEFORE the line (`dsd::…`, `flow_shape_if_trees`); a flow that fails mid-reply still finishes in
tree rounds, at any distance. Test: `a_tree_that_flows_is_the_default_over_a_shorter_link_than_tree_rounds`
(red with the flow's line removed). **Mechanism**, the CUDA build of this change with no switch set
(`flowmech.out`, 200-token replies): at 220 ms the warm replies flowed (`a tree that flowed is
complete`, `farthest_round_trip_ms=Some(221)`, 14.95-15.61 tok/s) and at 120 ms they streamed
(18.27-18.50); each start's first request streamed at both, its drafter not yet on the card
(`drafter_on_card=false`).

**On the real link the line is 120 ms** (2026-11-06, #411). The one-card rig crossed at ~110-120 ms
and leans against the flow; the real link with a card far was owed. `real_link.sh` (`TAG=411`,
`TAG=411b` with `PROMPTS="prose prose2 prose3 code"`), the published v0.3.274, Qwen2.5-14B Q4_K_M
split here 0-3 (the 0.5B Q8_0 drafting on this card) | `aa3d1e66` 4-15 (RTX 3060, AU, least round
trip 126-133 ms), the far's own time read apart (#388), greedy 160-token replies, the tree forced
(`SWARMLLM_DRAFT_TREES=1`) against no switch, ABBA × 3 a sitting, two sittings 07:23-08:12Z:

| prompt | flow tok/s | chain stream tok/s | flow ÷ stream | blocks the flow led |
|---|---|---|---|---|
| prose2 (a clockmaker's story) | 15.28-17.84 (16.65) | 14.13-15.73 (14.43) | 1.15 | 3 of 3 (+0.96, +2.72, +2.13) |
| prose3 (the sky, for a child) | 15.56-18.23 (16.67) | 12.92-13.54 (13.27) | 1.26 | 3 of 3 (+4.84, +3.03, +2.71) |
| code, second sitting | 30.70-33.56 (32.31) | 32.28-33.63 (33.45) | 0.97 | 0 of 3 (−2.15, −0.83, −0.19) |
| code, first sitting | 32.00-33.44 (32.89) | 33.27-33.65 (33.50) | 0.98 | — |

Medians in brackets. Every tree arm logged `a tree that flowed is complete`, every stream arm
`streamed checks complete`, `farthest_round_trip_ms` 126-133 in both. The lighthouse prompt is left
out of the ratio: the stream wrote one story at 11.0-11.9 tok/s and another at 14.0-14.1, the tree
arms a third, so its +23-26% was mostly text (`docs/DIAGNOSTICS.md` § Benchmarks traps). So the line
moved from 150 to 120 ms: the old rig's tie, under the shortest real link the flow won on, and the
126 ms point is pinned by the test above. Code's 2-3% is the price at the line; under 120 ms no real
link has been measured. **Mechanism**, the CUDA build of this change with no switch set
(`TAG=411mech`, two node starts, 08:29-08:36Z): every measured reply flowed at 125-130 ms (`a tree
that flowed is complete`, 4 of 4; each start's warm-up streamed, its drafter not yet on the card),
code 31.92-32.03 tok/s, prose3 16.99 — and 0.92 once, where the far computer's own time ran 0.9-4.5 s
a forward (`far_least_ms=894`, against 23-54 ms on its card that morning) with the link's least at
135-163 ms: the far was slow at its end, and the guard's trial said so ("fewer forwards out did not
shorten the far computer's time").

**The one-card rig again, below the line** (2026-11-15, v0.3.291, `~/swarmllm-318/flowline.sh` — flow318
over several round trips; outputs `line_{100,80,60}/`, `flowline.out`; Windows up 2.3 h). The same split
and drafter as the 10-23 table, 160-token replies to the rig's one prose prompt, four asks an arm (the
first carries the load and is left out), the flow forced (`SWARMLLM_DRAFT_TREES=1`) against `=0`, ABBA,
and `SWARMLLM_FLOW_COPY_STORE=0` in both arms — without it the same question asked again lets the flow
copy its own earlier reply (48-80 tok/s, `flowline_copy.out`), which measures the copy, not the link:

| round trip | flow tok/s (warm asks) | chain stream tok/s | flow ÷ stream |
|---|---|---|---|
| 100 ms | 19.30-19.86 | 23.77-27.92 | ~0.77 |
| 80 ms | 19.89-21.86 | 26.48-31.59 | ~0.72 |
| 60 ms | 21.82-24.23 | 28.17-32.48 | ~0.75 |

At 100 ms the flow's ratio fell from 0.94 (10-23) to ~0.77: the stream has gained since (the chunk
width, #374/#375), the flow on this one shared card has not. So on THIS rig nothing under the line
supports moving it down. The field question stays the real link's: there, at a least round trip of
119-121 ms, v0.3.291's flow wrote code at 43.8-43.9 tok/s (two arms) against the stream's 34.2 (one
arm, the link read 119 and the reply streamed: `real_link.sh readme291`; every figure here is the node's
own `decode_ms` — the rig client's wall clock had read that stream as 26.3, gotcha #1112), so on the
real link the flow led by ~1.28× where the one-card rig has the stream ahead; while the link's own windowed
least reads 115-133 ms over a day — the line sits inside that band, so the same two computers flow or
stream by the reading of the moment.

**So the line moved to 110 ms** (2026-11-15, `FLOW_LEAST_ROUND_TRIP_MS`). The field A/B on main, forced
both ways, ABBA × 2 (`real_link.sh`, `TAG=line292`, `WARM_TOKENS=160`, 17:20-17:36Z, Windows up 3.3-3.5 h,
the link 126-133 ms; the node's own `decode_ms`):

| arm | flow code / prose | stream code / prose |
|---|---|---|
| 1-4 (A B B A) | 44.00 / 18.86, 45.32 / 18.47 | 34.29 / 14.38, 34.21 / 14.25 |
| 5-7 (A B B; 8 left out) | 43.79 / 17.75 | 33.28 / 14.33, 34.11 / 14.37 |

Flow ÷ stream 1.31 on code, 1.27 on prose, ahead in every block. With `readme291`'s 119-121 ms (flow
43.8-43.9, stream 34.2 on code) both modes ran FLAT across 119-133 ms: neither is bound by the round trip
there, so a 1.3× lead does not end 9 ms lower, and 110 puts the link's whole band (115-133) above the line.
The rig's ratio fell 0.005 a millisecond from 120 to 100 (10-23); 1.3 minus that over 10 ms is still ~1.25.
Arm 8 is left out: the far computer stalled (its latency read 1,279 ms; 3.5 / 1.5 tok/s). Every prose reply
in this sitting carried the drafter's load — the rig asked 0.3 s before the startup scan listed the drafter
(`check_and_load_model` 2.5 s after start), so the warm-up ran n-gram only at 5.8 tok/s and the drafter
loaded inside the measured prose reply, both arms alike; the code replies are clean. Mechanism: each arm's
first segment `[0..26)` recorded its 16 shapes (8 chains, 8 tree row counts) 0.1-0.8 s after it loaded,
before any reply (#357 (b)).

**Only where the far end draws** (2026-11-06, before release). Every figure above is the default
shape's; a tree drawn by this node's own last layers ("Start and finish on this computer", #369)
flowed under the new line too, and lost: one binary, ABBA × 3 at 127-133 ms
(`real_link_dsdw275ab/`, each arm's replies flowed 4 of 4 or none), the chain stream 1.63x the flow
on prose2 (12.09 against 7.42 tok/s, medians), 1.45x on prose3 (10.87 against 7.51), 1.89x on code
(26.00 against 13.76), every block. This node's last layers read every row of every answer beside
the drafter on its one card, and the far's queue cut the flow back 8-16 times a reply. So
**`dsd_tree::FlowDraws`** says who draws, and `least_round_trip_ms` gives a tree drawn here the tree
rounds' 300 ms — where it takes the rounds' place (1.2x them at 420 ms, 2026-10-29). **At 300 ms it
lost again (2026-12-19, #634)**: one binary, ABBA (`~/swarmllm-gate/field354/sft354b.sh`,
`SWARMLLM_DRAFT_TREES=1` against `=0`), Qwen2.5-14B over TH ↔ AU at a least answer of 296-307 ms, 0.5B
drafter, 160 tokens; decode tok/s, trees / stream: code 15.2 / 19.4, code2 12.8 / 14.5, code3 14.8 /
16.2, prose 5.7 / 6.6, prose2 8.7 / 9.0 — the stream ahead on all five, 13% on average, the flow
keeping 6-19% of the rows it sent (accepted 131-155 of 802-2,107). So a tree drawn here has its own
line, **`DRAWN_HERE_LEAST_ROUND_TRIP_MS` = 420**, the lowest link it was measured ahead on; between
307 and 420 ms it has never been compared. Test:
`a_tree_drawn_here_waits_for_the_link_it_was_measured_ahead_on`.

**What a change must keep.** The draw at a row must not depend on the forward that carried it
(noise by position, the row's own ancestors in its mask); the three trees change only by the
ordered ops; a rebase's forward goes out at once, before any proposal, so path + kept never
exceeds the old tree; an answer is never applied to a row it was not drawn at (the remap, the
epoch); and every forward carries the WHOLE tree's shape — a segment checks it against its real
cache (`DraftTree::rows_for`), which is what makes a wrong one a refusal, not a wrong reply.

**Tests**: `a_tree_read_in_three_forwards_reads_as_one` (`split/tests/draft_trees.rs`, a chain over
the same rows the control); `a_tree_that_flows_proposes_what_a_fresh_read_of_each_path_ranks_likeliest`
(`split/tests/drafting.rs`, red with the rows read as a chain, and its three-level call red at one
level a call: 8 proposals for 24); `a_tree_that_flows_keeps_its_live_rows_through_a_rebase`
(`draft_tree`); `walking_each_rows_draw_is_the_tails_own_walk` (`sampling`);
`a_tree_that_flows_is_applied_from_where_it_starts` (`model_worker`);
`a_flowing_trees_start_survives_the_wire_and_a_malformed_one_is_refused`,
`a_flowing_trees_start_is_sealed_and_survives_the_encrypted_frame` (`network::protocol`). Rig: `~/swarmllm-318/flow318.sh` (arms `flow`, `trees`, `rounds`,
`fault`, and `flow@NAME=v+NAME=v` for a knob; `CPU=1` the correctness pass). Security review 2026-10-22: no High or Medium; a stale
capability reading now finishes in rounds (L1); a hop flipping draw/walk semantics only fails
the step, as it could already (L2).

**Moved from `arch-scheduling.md` § "A tree flows where trees are checked from the start (2026-10-22, #134 (b))" (rules-file trim):**  **`pipeline::dsd_flow::flow_possible`** is the one answer to "may this reply's tree flow": the run's tail draws — or this node's own layers after the run do (#369: a reply that starts and finishes here, the peers sent hidden states and the tree's shape only, `FlowRun::finish_here` run on each answer in the order SENT, `TurnOrder` — the worker refuses rows that do not continue its cache; A/B `SWARMLLM_FLOW_FINISH_HERE=0`; answers due together are read there in ONE forward, `FlowRun::due_together`, every joined arm beating the old one beside it, A/B `SWARMLLM_FLOW_TAIL_JOIN=0`; an answer the walk can no longer reach waits to be read with the next — the dead wait, `dsd_flow::dead_wait_on`, prose +17% ABBA × 3, A/B `SWARMLLM_FLOW_DEAD_WAIT=0`) — the sampler reads no history, every peer of the run advertises `features::DRAFT_TREE_FLOW` (bit 31) beside `DRAFT_TREES`. Window 12 for one peer, 8 through a chain (`forwards_in_flight`). **On a thin uplink the cost is the rows that DIE; `FlowGuard` holds them down** — LEDBAT++'s window in rows: a queue past 60 ms over the least delay narrows the rows a level (8 → 2), then the live budget (128 → 32), one cut a window of forwards; kept 10 min per (model, machines). ⚠ **An answer's delay is its ARRIVAL, stamped on its own task (`Arrival`)** — read when this node got to it, the guard cut an unthrottled link to 2×32. **A far computer's own time is not the link's** (#388, Swift's two windows): where a ONE-peer run's far reports how long it held a forward (`LayerResult::served_us`), the link's window reads the delay less that time and the far's window that time alone — believed only through **`dsd_flow::believed_served_ms`** (what is left ≥ the least round trip measured, RFC 9002 § 5.3; a chain reads whole delays); a far cut is a TRIAL (`FarTrial`: half the live BUDGET first — fewer forwards out, the lever that shortens a queue OUR forwards build at the far whatever a row costs there; width cuts, its first lever, were undone 7 of 9 on a processor far whose 5-9 s queue was ours — kept only if the far's queue on forwards sent after it falls to 3/4, else undone and not tried again while the far stays slow — gotcha #193; the next reply starts from the LINK window alone, `FlowGuard::to_keep`), and taken from the window the flow RUNS at, so it binds. **ON by default since 2026-11-06** (A/B `SWARMLLM_FLOW_SERVED_TIME=0`): on the real link with a card far (TH↔AU, ABBA × 3) prose 14.8 against 11.7 tok/s, code 32.7 against 30.1 — read whole, the far's own busy spells cut the tree to 2 rows a level 18-24 times a reply while the link's share stayed within 17 ms of its least. A/B `SWARMLLM_TREE_FLOW=0` (the rounds), knobs `SWARMLLM_FLOW_ROWS` (a level) / `_LEVELS` / `_LIVE` / `_WINDOW`, ⛔ never the drafter's call beside this node's layers while they are two processes on one card (time-sliced, measured a loss, gotcha #759), faults `SWARMLLM_FAULT_FLOW_FAIL=<n>`, `SWARMLLM_FAULT_DRAFT_DELAY_MS=<ms>` (every drafter call that much longer: doubling it cost 0-4% on the real link, 2026-10-23, with the 0.5B — but with the 3B in this card's [0,16) the drafter's calls were 57% of a prose reply, ~12 ms a level, and the bigger drafter's fewer misses paid only part of it, 2026-10-30: `docs/plans/faster_than_local.md` § 10 item 10). A cheaper requester (−5-10% a forward) ran more forwards, not more reply; 256 or 448 live rows and 4×6 levels did not beat 8×3 at 128; a drafter's cheaper copy (Q8_0 against fp16) turned its saving into waiting. Only fewer misses gained: the coder-1.5B Q8_0 16.5 against the 0.5B's 14-15.6 tok/s at ~430 ms, and the coder-3B Q4_K_M 18.1 against the 1.5B's 16.0 (misses 3 against 11; 4% slower on a code edit where neither missed). **So a small drafter may be HALF its target** (`engine_drafter::within_reach`, 2026-10-24): up to `drafter_max_fraction()` (2) where it reads at most `SMALL_DRAFTER_READS` (the 2 GiB fetch cap) a guess AND this node's card is in play (`small_drafter_fraction`); a quarter past it, or on a node without a card (there the 3B guessed no better at 13% more a guess); A/B `SWARMLLM_DRAFTER_MAX_FRACTION=4`. **Of two the same size, the target's own release line drafts** (`engine_drafter::release_line` — the id less its size and quantisation; the headers do not carry it — then the bytes read, #370): for Qwen2.5-14B-Instruct the general 0.5B missed 17-20 times a prose reply in the flow against the coder 0.5B's 30-35 (8.2 against 6.4 tok/s), the general 3B 4.3 against 3.5 on the stream; code level. **On the rig the flow paid from 150 ms, tree rounds from 300** (2026-10-23: flow ÷ chain stream 0.94 at 100 ms, 1.04 at 120, 1.19 at 150, 1.42 at 220, 1.48 at 300; the rig, both halves on one card, leans against the flow) — **on the real link from 110 where the far end draws** (#411, `FLOW_LEAST_ROUND_TRIP_MS`; a tree drawn here from 300). 

**Through recurrent layers, the walk's row goes with the tree (2026-11-22, `docs/plans/recurrent_flow.md`
stage 3).** A Qwen 3.5 segment keeps ONE state a layer, so a flowing tree's rows are read from a checkpoint at the
row the coordinator's walk stands on (`qwen35::FlowRows`) and the segment must be told that row: `LayerForward::
flow_walk`, trailer `0x15 | walk u16 LE` after `0x14`, AAD-bound after it, written only beside `0x11` and a shape.
Why refused, never read as absent: a walk dropped on the way would leave a recurrent segment refusing the tree or
(worse, had it guessed) keeping its checkpoint at the wrong row; a walk with no tree that flows names a row of
nothing. Why a 400 before anything runs (`model_worker::flow_walk_to_apply`): a forward refused by a layer part-way
used to drop the conversation (a layer could rewind a flow only to a tree's start) — now put back where it began
(`SsmState::flow_begun`), but the worker refusing first spends no compute. Why the worker's chain shortcut no longer
takes a flowing tree: a tree that happens to be a chain ran as a plain forward, leaving the recurrent layers' flow
unread, and the next forward was refused. Bit 47 `RECURRENT_FLOW` in `ALL`; the onward hop hands the walk on only
to a next segment advertising it. Tests: `a_walks_row_survives_the_wire_and_a_malformed_one_is_refused`,
`a_walks_row_is_sealed_and_survives_the_encrypted_frame`,
`a_walks_row_is_applied_only_to_a_tree_that_flows_through_recurrent_layers`, and the real file
`a_flowing_tree_through_a_recurrent_model_reads_each_rows_path` (Qwen3.5-0.8B, 24 rows bit for bit the tree read
whole). Security review 2026-11-22: no High or Medium; three Low fixed (the processor's per-row states, the
unclaimed kept rows, a refused rebase left in place — `docs/plans/recurrent_flow.md` § Stage 3 (a)).

From the rules file (moved 2026-11-29):

**A tree that FLOWS is drawn at the tail, never walked there (#134 (b)).** `draft_tree_from` (`0x11`, after `0x10`, AAD-bound; gated at the SENDER on `features::DRAFT_TREE_FLOW` for every peer of the run; onward by `onward_refusal` + `draft_tree_from_onward`) appends rows to the segment's tree since `from`; the tail answers ONE draw per row (`sampling::draw_each_row`); the walk is the coordinator's. `model_worker::draft_tree_to_apply` is the one reading (refused unless `from ≤ index_pos` and the tree is `(index_pos − from) + positions` rows); a sampler reading history is refused (`refuse_draws_with_penalties`). **Through recurrent layers the walk's row goes WITH it** (`flow_walk`, `0x15`, after `0x14`, AAD-bound, written only beside `0x11` and a shape; a cut-short one or one with no tree that flows is refused, never read as absent; onward only to a segment advertising `features::RECURRENT_FLOW`, bit 47): `model_worker::flow_walk_to_apply` is the one reading — a recurrent segment's flowing tree with no walk, a walk with no flow, or one past the tree's rows is a 400 before anything runs; each flowing forward is CLAIMED (`KvCacheStore::bytes_a_flowing_forward_may_add`, security review 2026-11-22) (`docs/plans/recurrent_flow.md`).

From the rules file (moved 2026-11-29):

- **With no match in the conversation, the OWNER's earlier replies are looked in** (`inference::owner_replies`, #337): only through `OwnerReplies::for_the_owner` (`InferenceRequest::requested_by` REQUIRED in `::local`, never off the wire; AND `worker_requester`), copied only from a reply EVERY peer of the split served (`owner_replies::Exposure`, `dsd_flow::flow_exposure`, `PipelineExecutor::exposure_of_a_check`, `speculative::ngram_lookup_drafts`'s REQUIRED `earlier`).
- **A RECURRENT target (Qwen 3.5) guesses in a flow, else in rounds of one chain, never in tree rounds or the stream** (`docs/plans/recurrent_flow.md` stage 4, § "Rounds where no tree can flow"): `dsd_flow::a_recurrent_reply_guesses` is asked before any token (`None` → the n-gram loop); `flow_possible`'s `with_the_walk` needs `features::RECURRENT_FLOW` of every peer; the drafter's use is **`engine_drafter::DrafterUse::for_target`** — the ONE answer the reply, the planner's room, the download pass and `note_split_wanting_a_drafter` read (`ForARecurrentTarget` for a recurrent target, `None` with its flow off) — and a flow's must guess on a card (`guesses_on_a_card`) or from a processor on #758's terms; every flowing forward names `walk_on_the_forward`; after a flow that failed, a token a round; a peer's memory refusal is finished in rounds (`rounds_may_finish`).
- ON since stage 5 measured it (9B TH↔AU: prose 1.86×, code 3.4×); A/B `SWARMLLM_RECURRENT_FLOW=0`.
- A/B `SWARMLLM_TREE_FLOW=0`; knobs `SWARMLLM_FLOW_ROWS` / `_SIDE_ROWS` (rows a level kept for chains off the trunk, `split::side_rows_a_level`, default 0; measured null 2026-11-28: prose ±2%, code −4%) / `_LEVELS` / `_LIVE` / `_WINDOW` / `_DEPTH` (a call grows a later level only while its last is likely to be reached, `split::FlowStep::depth_floor`; off, measured null 2026-11-23); ⛔ never the drafter's call beside this node's layers while they are two processes on one card (gotcha #759; re-measured 2026-11-23, #228: 14.3 → 8.9 tok/s); faults `SWARMLLM_FAULT_SLOW_TURNS=<from>:<count>:<ms>`, `SWARMLLM_FAULT_FLOW_FAIL=<n>`, `SWARMLLM_FAULT_DRAFT_DELAY_MS=<ms>`.
- **A failed flow of a recurrent target holds its run off the flow** (#529, 2026-12-01): its rounds guess nothing, so on a run
  whose flow does not fit, every reply flowed, failed within ~1.5 s and went a token a round trip. The 27B over this laptop
  (0-9) and Australia wrote 2.79-2.84 tok/s (`~/swarmllm-gate/split27c_1201/`); the same route through the n-gram loop with
  the block drafter and guess head wrote 4.6-10.3 (`split27d_1201/`). `dsd_flow::note_recurrent_flow_failed` keys the hold by
  `run_key` (model + machines in order) for `FAILED_FLOW_HOLDS` (600 s), then one reply flows again (a circuit breaker's
  reset timeout). Prior art: llama.cpp's server sizes a draft to its slot's room (`get_n_draft_max`); sizing the flow to the
  room is #530. Test `a_failed_recurrent_flow_holds_its_runs_next_replies_off_the_flow` (red with the gate's read off).
  A/B `SWARMLLM_FAILED_FLOW_HOLD=0`. A reply its client stopped holds nothing (`a_failed_flow_holds_its_run`: the
  cancel ends the awaited forward with `request_abandoned`, which the take-over accepts; pre-release review 12-01;
  test `a_flow_its_client_stopped_holds_nothing`).
- **A refusal for room halves the run's live rows before it holds the run** (#530, 2026-12-01). What a flow costs a
  computer grows with the rows it keeps ahead of the walk: each recurrent layer keeps every such row's inputs to replay
  (`qwen35::FlowRows`; the 27B's row is 80 KB a layer, from its header: 10,240 convolution channels and 48 value heads,
  f32), its store grown half again when full; the live budget (`FlowGuard`, 128 by default) is what decides it. What
  else a far end holds (states at 3.3 MB a recurrent layer, its row store) is not read from here: Australia's 233 MB
  in use at the refusal at 32 live rows is a floor no live budget moved (live check, 12-01, `split27g_1201`). 12-01 (`~/swarmllm-gate/split27f_1201/`, arm N, hold off): five replies, five
  flows refused (three here), each finishing in rounds at 2.0-2.6 tok/s. **Now** `dsd.rs` asks
  `error::refused_room_to_continue` (the executor's one phrase, `error::NO_ROOM_TO_CONTINUE`) and
  `dsd_flow::note_flow_refused_for_room` cuts the run's live budget to half what the flow ran at (`FlowFailed::live`),
  never below `LIVE_LEAST`; `FlowGuard::new` is handed the cut as its `live_most`. Only at the least does the hold
  (#529) decide; the least is kept as the cut for `ROOM_CUT_KEPT_FOR` (twice the hold), so a held run comes back at
  it — one refused reply a hold, as before, never three while it halves from the top again. A flow that ran whole under
  the cut keeps it. **A stale answer refused for room fails the flow**: a forward from before a rebase that the far
  had no room for never reached its cache, which the rebase counted on, so every later forward was refused as "the
  stream arrived out of order" — 12-01 the flow ran on 18 s and failed on the fourth such refusal, classed as
  something else. **A failed flow is what its room refusal was, not the knock-on beside it**: the two answers land
  together (44 µs apart, 12-01) and the flow fails on whichever it takes first, so the answers it drains before the
  rounds take over are read too (`dsd_flow::refusal_for_room`, one conversion with `take_answer`); one in six failures
  had been read as "the stream arrived out of order" and held the run instead of cutting it. The refusal's words carry
  what the step asked for ("this step asked N MB more"): they are all a coordinator learns of a peer's room. Prior art:
  a report names the first cause, as `pipeline::peer_error_from_result` takes a peer's stated reason. Prior art: TCP halves what it keeps in flight on a loss (RFC 5681 § 3.1, AIMD) rather than stop
  sending; llama.cpp's server sizes each draft to its slot's room (`get_n_draft_max`). Tests
  `a_refusal_for_room_halves_the_runs_live_rows_down_to_the_least`, `a_refusal_for_room_is_told_from_the_refusals_it_causes`,
  `a_drained_refusal_for_room_is_read_from_either_side_of_the_wire`.
  A/B `SWARMLLM_FLOW_ROOM_CUT=0`. Fewer live rows are no slower where the link binds (`LIVE_LEAST`'s own measurement:
  32 ran 6.3-6.5 tok/s at 5 Mbit/s, 128 ran 4.5-4.8).
- **A recurrent run keeps the way of guessing that wrote faster on it** (#530, 2026-12-02). The failed-flow hold and the
  room cut answer a flow that FAILS; a flow that runs and is slow had no answer — every reply flowed. On the 27B over
  this laptop and Australia, given the room, the flow was the slowest reply of every arm (`~/swarmllm-gate/split27i_1202/`,
  four arms interleaved: 2.2-2.9 tok/s against the n-gram loop's 4.3-6.8, 9.3 with the block drafter; 12-01: 2.0-2.6
  against 3.7-6.3; `split27j_1202` the same evening, one prose prompt: 2.66 flowing, 4.55 in the loop), while on the 9B over the same link the flow wrote 14-28 against the loop's ~7 — which way pays is the
  run's, so it is measured per `run_key`, never fixed by family. And the flow's out-of-memory now answering as a refusal
  for room (`SplitModel::a_flows_step_without_room`, the same day) means fewer such flows end in the hold. **Now**
  `dsd.rs` and `ngram_only_spec.rs` keep each recurrent reply's pace after its first token
  (`dsd_flow::note_pace`, ≥ `PACE_LEAST_TOKENS`) and `why_a_recurrent_flow_may_not_start` asks
  `the_loop_takes_this_reply` LAST, after every condition that refuses the flow anyway: the loop takes the run's
  replies while its figure beats the flow's, until the flow's is `flow_retried_after` old, then the flow is tried once
  more — `FAILED_FLOW_HOLDS`, doubled for each re-tried flow in a row that lost again, to 8× (80 min; Akka's and
  Pekko's `CircuitBreaker` double the reset timeout per failed close the same way; a win starts it over). Re-tried every
  10 min, the TH↔AU 27B's flow was one reply at 2-3 tok/s against the loop's 6-7 every 10 min of use. Two flows and no
  loop figure give ONE reply to the loop to measure it (marked, at most one a `PACES_KEPT_FOR`, twice the longest
  wait — never after one flow, whose drafter load and captures are its own); nothing
  measured flows as before. Each way's figure is the better of its last two replies (`Pace::with`), so one stalled
  reply never decides alone (gotcha #943's shape) — the loop takes the run only once the flow has two replies, even
  where the loop already holds a figure (it ran while a failed flow was held), and a loss counts only from a flow's
  third reply on, a retry (the pre-release review of 2026-12-02: a run's first, cold flow had counted as a loss;
  `a_runs_first_flow_alone_decides_nothing_against_the_loops_figure`). Prior art: BanditSpec (Hou et al., ICML 2025)
  picks among speculative-decoding set-ups while generating as a multi-armed bandit (UCBSpec, EXP3Spec) and matches the
  best fixed choice; UCB tries every arm before trusting a mean. With two arms and one reply at a time the same shape is
  its simplest form — each tried once, the faster kept, the slower tried again when its figure ages (the circuit
  breaker's half-open retry, driven by a pace). Tests `a_recurrent_run_keeps_the_way_of_guessing_that_wrote_faster_on_it`,
  `a_ways_pace_is_the_better_of_its_last_two_replies`, `a_flow_that_keeps_losing_is_tried_again_less_often`,
  `a_short_reply_keeps_no_pace_and_a_pace_is_its_runs_own`.
  **Also a run whose far end may hold the model's own helper (2026-12-26, #745)**: `dsd_flow::tried_first` names the way tried first, the flow for a
  recurrent model, the loop for a Gemma 4 with a pinned helper (`block_drafter::a_helper_is_made_for`), since the loop takes that helper's guesses. Until
  then a small model on the asking computer always won the choice: Gemma 4 12B, 130 ms, an asker without a card, 22.8 / 12.2 / 15.4 s a reply with a 0.5B here
  against 17.0 / 8.2 / 9.5 with the helper there and no 0.5B. A loop reply too short to measure gives its try back. Every other family is unmeasured, as before: a
  measuring reply costs what the slower way costs, and nothing suggests the loop there. **A reply is left to the loop only where the loop will run it**
  (`ngram_only_spec::takes_the_far_ends_guesses`; no choice at all beside a configured `draft_model_path`): one it refuses is written with no guess at all.
  On the rig, the asker holding a 0.5B: 18.0 / 13.0 / 14.5 s, the first reply by the loop, then two flows. Test
  `a_run_whose_far_end_may_hold_a_helper_measures_the_loop_first`.
  A/B `SWARMLLM_FLOW_BY_PACE=0`. **Measured 2026-12-02** (`~/swarmllm-gate/split27k_1202/`, the 27B TH [0,9) + AU,
  hold off, five asks an arm): on, 2.14 / 2.82 flowing then 7.02 / 5.85 / 6.27 in the loop; off, 1.46-2.94 flowing
  throughout, four of five flows refused for this end's 166 MB budget. A reply the loop takes logs why at info.

## A flowing split is cut where its flows balanced (2026-11-27, #504)

**What it replaced.** The planner prices a chain as the SUM of its segments (`parallax::chain_cost_terms`) — a
reply's time when one check is in flight at a time. A flowing split keeps several forwards in flight, so it runs at
its SLOWEST stage's forward (`docs/plans/small_slices.md` § 2), and the drafting node's stage carries the drafter's
time beside its layers, which no planner input holds. Measured on the 14B, this node (8 GB card, 0.5B drafter on it)
↔ Australia (3060, all its layers on its card every poll), v0.3.313/.314 both ends, ABBA, `SWARMLLM_FLOW_COPY_STORE=0`:

| layers here | prose tok/s | code tok/s | here a forward | drafting | far said (median) | far's longest queue |
|---|---|---|---|---|---|---|
| 26 (`real_link_bal313/`, flowhalf) | 16.99 / 18.47 | 44.41 / 42.54 | 34.3-38.8 ms | 12.6-14.6 | 31-45 | 7-48 |
| 23 (bal313) | 20.27 / 22.53 | 46.53 / 47.02 | 31.9-34.4 | 12.5-14.1 | 30-49 | 23-95 |
| 23 (`real_link_bal314/`) | 19.90 / 17.77 | 45.11 / 39.80 | 30.5-34.3 | 12.0-14.0 | 27-29 | 7-21 |
| 20 (bal314) | 13.58 / 14.29 | 33.33 / 40.50 | 24.9-30.5 | 11.8-14.8 | 24-70 | 27-541 |

Three layers off this node: +21% prose, +8% code. Six: −26% / −13% — the far card's forward was flat from 22 to 25
layers and queued at 28 (the flow's guard cut the far's window 1-5 times a reply, against 0 at 26). So the stage
times are not a straight line in the layers, and a far stage priced from the planner's per-layer figures (the first
plan, `memory/issue504_design_1127.md`) would have moved about eight — slower than the sum's plan.

**What it does.** `daemon::state::flow_balance::FlowBalances` keeps, per model, the far node and drafter it was
measured with, the flows at the latest cut and each cut's measured pace. After four flows at one cut the median of
the far end's own time a forward (`far_said_ms`, its queue included) ÷ this node's (`here_ms_a_forward`, drafting
included) says WHICH WAY: under 0.97 one layer moves away (`Shed`), over 1.10 one comes back (`Back`). The flow's
WALL time a forward (`flowed_ms` ÷ `forwards`) says WHETHER IT STAYS: the first four flows at the cut a move reached
are compared with the cut it left, like for like by reply kind (`pipeline::reply_kind`; a code reply's forward runs
~6% quicker than prose's at one cut), and 3% slower undoes the move (`Undone`); a cut measured no faster is not gone
to again for 30 min (`Kept`; then tried again — the far's load changes). Prior art for the verdict: TCP BBR keeps or
drops a probe by the delivery rate it measured, not by a loss signal.

The first version stepped on the ratio alone, with a guard far-cut as a second trigger and a 30 min floor after
every step back. On the real link (`real_link_bal504/`, 11-27 05:53-06:27Z, ABBA off/on/on/off, 16 replies an arm)
the sum planned [0,20) here; the ratio read 1.3-1.4 there, yet 21 ran its forwards no faster (prose 32.4 against
32.6 ms; balance-off arms 19.98 / 19.63 prose tok/s, on 20.76 / 18.45). In the third arm two far cuts in three
flows stepped it on to 22, which ran 5% slower (37.3 against 35.5 ms a prose forward), and the floor held it there
for the rest of the arm. The far's reported time carries its queue, so the ratio overstates how much the far end
binds; the wall time is what a reply's speed is made of. A three-flow median of it spread 4-5% at one cut, hence
four flows and a 3% verdict. The verdict's own A/B on the same link (`real_link_bal504/`, 06:52-07:23Z, 68 of 68
served): prose 18.11 / 18.63 tok/s off, 18.53 / 19.10 on; code 42.09 / 42.15 off, 41.37 / 42.04 on — neutral where
the sum's cut is balanced, which is what a loop must be there. Arm 2 stepped to 21, measured it slower and shed back
to 20; arm 3 kept 21 (as fast). The days it is for — the far queuing at the sum's cut, a sum that loads this node —
did not occur in that sitting. `parallax::cut_for_the_flow` applies the cap
after `route_each_tail` chose — the far pass re-searched with the cut offered (`route_over`: a split point, and the
cut pushed for a range containing it even with partial ranges off, which is how most plans run, #180), taken only as
the SAME machines in order, at the cap or the nearest wider cut (up to four), so a far node holding none of the cap's
layers leaves the balance resting at what it can take. It grows this node's share too: on the real link the sum's
plan, with this node holding [0,26) and the far end [20,48), was [0,20) here — the cut the far card queued at — since
the sum hands the far end all it has room for where it prices it the cheaper per layer. Growth is held to the room
the candidates give this node, so in the plan that leaves the drafter room (#275) never past that room: #275's
evidence is that layers grown past it left every reply unguessed.

**What a change must keep.** The cap never decides the tail (the tail is chosen without it). A cap measured with
another far node or drafter is not applied. Every step is one layer, waits for four flows, and is kept only if its forwards ran no slower like for like. A step the plans did not take — the next four flows still at the cut it left — is not asked for again while `TRUSTED_FOR`, so no step is logged that moved nothing (the v0.3.315 pre-release review: it was asked again every four flows; `a_step_the_plans_cannot_take_is_not_asked_for_again_while_trusted`). A/B in one binary:
`SWARMLLM_FLOW_BALANCE=0` (the balance still records). Tests: `flow_balance::tests::*` (the sittings' own figures),
`parallax::tests::a_flowing_split_is_cut_where_its_flows_balanced_and_only_there`.

**Prior art.** PipeDream's partitioner minimises the slowest stage from profiled times (arXiv 1806.03377); PipeLive
re-partitions a live pipeline as its bottleneck drifts (2604.12171); Petals moves a server's blocks only where the
slowest stage falls enough (`MOVE_AT_MOST`, copied by `auto_manage::coverage::near_chain`). None steps from a
running pipeline's own stage times; this does, as TCP's congestion window does from its acks.


**A shed moves half the measured gap (2026-11-28).** On the real link (14B, AU's 3060 drawing, the 1.5B helper,
copy store off, one head binary; `~/swarmllm-gate/deep/fr/real_link_t517ab/`, `_t510fix/`, `_t510w/`) the cut
decided the speed and the balance never got there: each rig arm starts a fresh node, and one layer a step needs four
flows, so 16 → 9 would take 28 flows (and an idle hour or a restart forgets it). Cuts set by hand, arm means:

| layers here | this node a forward | the far's | code tok/s | prose tok/s (three prompts) |
|---|---|---|---|---|
| 16 (#510 on, t517ab) | 37-44 ms | 26-28 | 38.2 | 18.1 / 19.5 / 17.3 |
| 12 (t510w) | 34-36 | 29-47 | 46.8 | 17.7 / 23.1 / 23.5 |
| 9 (t510w) | 30-33 | 32-56 | 53.1 | 21.8 / 22.9 / 23.5 |

(16's sitting ran an hour earlier, its parted walks unrecovered — #510's evidence; 12 and 9 alternated ABC CBA in
one sitting.) So where the far end is ONE segment a shed now moves half the gap's width in layers
(`flow_balance::layers_to_shed`): the gap is this node's time a forward less the far's, a layer's width the sum of
this node's LAYERS' time a layer (`near_ms` over its layers — the drafter's ~24 ms left out) and the far's whole time
over its layers (its fixed costs in: it overstates the far's layer and shortens the move). From the t517ab figures:
16 → 12 → 10 → 9, three steps. Halved, and held to 4, because six layers at once ran 26% slower (`real_link_bal314/`,
the far card's cliff); a cut measured slower lately is passed over for a nearer one; the wall-time judgement still
undoes a move that ran slower. Back toward this node stays one layer: the far's time carries its queue. Tests
`a_shed_moves_half_the_measured_gap_at_once`, `a_shed_passes_over_a_cut_measured_slower`. **A step the plans did not take marks every cut they tried** (found on the real link the same day,
`real_link_t504gap/`: the far end pretending to hold [16,48), a shed from 16 asked 12, the plans kept 16, and only 12
was remembered as out of reach — so 13, 14 and 15 would each have been asked, four flows apiece). `parallax::cut_for_the_flow`
searches the asked cut, then each after it toward the sum's (`MOST_FLOW_CUTS_TRIED`, never fewer than a shed moves —
a const assertion), so where the flows then ran, every cut from the asked one up to it was refused
(`flow_balance::refused_on_the_way`); and no step asks a cut past a refused one on the same side
(`past_a_refused_cut`: a far end that cannot start at 12 cannot start at 11). Tests
`a_shed_the_plans_could_not_take_marks_every_cut_they_tried` (red with only the asked cut recorded),
`the_cuts_refused_on_the_way_are_those_before_where_the_flows_ran`. A wider level (16 rows) at
12 lost (code 38.1, prose 18.1-19.9: this node 46-50 ms a forward, its levels waiting 19-22% of the flow).

**Where the planner starts, a shed is rarely needed (2026-11-28, `real_link_t504gap/`, the `flowwide` shape: AU
holding [3,48)).** Left to itself the planner handed the far end everything it could take, [0,8) here, so the
balance only stepped BACK: 8 → 9 in all four arms after 4-12 flows (this node 31-32 ms a forward, the far's 45-53),
undone once as 7% slower. Gap shed against `SWARMLLM_FLOW_BALANCE_STEP=one`, ABBA, 24 replies an arm, all served:
code 51.7 / 51.6, prose 21.9 / 20.3, prose2 22.2 / 21.8, prose3 21.8 / 21.2 (medians) — the same, as it must be
where no shed fires. So the gap shed pays where the planner's sum leaves too many layers here (16 in the earlier
shape); the planner's own cut, near the far end's limit, already sits where the hand-set best did (8-9).

From the rules file (moved 2026-11-29):

- **`daemon::state::flow_balance::FlowBalances`** steps this node's leading layers from the flows' own times — a shed to ONE far segment moves half the measured gap at once (`layers_to_shed`: the gap over the two stages' times a layer, at most `MOST_LAYERS_A_SHED` 4, a cut measured slower passed over; 2026-11-28, one layer a step took 28 flows from 16 to 9; A/B `SWARMLLM_FLOW_BALANCE_STEP=one`; a step the plans did not take marks EVERY cut `cut_for_the_flow` tried on the way, `refused_on_the_way`, and none past one is asked, `past_a_refused_cut` — `MOST_FLOW_CUTS_TRIED` ≥ `MOST_LAYERS_A_SHED`, asserted), a chain's and a step back ONE layer: the stages say which way (`far_said_ms` median ÷ `here_ms_a_forward`: under 0.97 shed, over 1.10 back), the flow's WALL time a forward, like for like by reply kind, says whether a step stays (3% slower than the cut it left → undone, and not taken again for 30 min) — the ratio alone carries the far's queue and held a slower cut (2026-11-27) — the far card's forward is not a straight line in its layers (flat 22-25, queued at 28).
- **`parallax::cut_for_the_flow`** applies it AFTER `route_each_tail` chose (the cap never decides the tail): the far pass searched again with the cut offered (`route_over`'s `flow_cap_layers`, partial ranges or not), this node's leading run held to EXACTLY the cap, taken only as the SAME machines in order, at the cap or the nearest cut toward the sum's (`MOST_FLOW_CUTS_TRIED`) — fewer layers here or MORE (the sum often hands the far end all it has room for, 2026-11-27: [0,20) of a [0,26) here, the cut where the far card queued), never past the room the candidates give this node (the drafter's, #275).

## A chunk is as wide as it pays (2026-10-30, #374)

**The rule**: the continuous stream sends each chunk at one of two widths — the narrow one
(`SWARMLLM_SPEC_STREAM_GUESSES`, 3) or two guesses more — whichever makes more tokens a millisecond
(`dsd_stream::StreamWidth`, `chunk_rate`) at the reply's RECENT acceptance
(`AcceptanceEstimate::recent`: kept guesses come in runs) and what the chain's checks cost. The costs
are measured here: the check at each width from the fit of chunks sent ALONE (`CheckCost`, which
nothing queued ahead of), this node's own layers' share of it (timed per width), the drafter's cost a
guess and the round trip (`CheckCost::floor_ms`). The fit prices a row only after checks of two widths
(`CheckCost::slope_is_measured`), so until then chunks sent alone alternate between them and the rest
stay narrow; the fit is remembered for the next request on the same machines and decays, so a width
left unsent is tried again after ~10 lone chunks. A/B `SWARMLLM_STREAM_WIDTH=fixed` (every chunk narrow).

**What one width did** (the 70B: this node [0,16) + the AU RTX 3060 [16,80), running ~44 of its layers
on its processor, ~420 ms apart, route pinned, 3B drafter, binary `~/swarmllm-70b/swarmllm-pg`, window
3, arms ABCCBA, one binary, `~/swarmllm-70b/ab70w5.out`, 20:57-21:50Z, 0 driver events). Decode s of
three 96-token replies, both runs of each arm:

| arm | lighthouse | compost | tea | sum |
|---|---|---|---|---|
| 3 guesses | 58.0 / 60.2 | 33.0 / 33.9 | 46.0 / 45.4 | 137.0 / 139.6 |
| 5 guesses | 65.5 / 65.8 | 25.7 / 25.0 | 40.0 / 39.8 | 131.2 / 130.6 |
| 5 + pre-draft | 66.8 / 65.4 | 25.6 / 23.8 | 40.2 / 40.2 | 132.5 / 129.3 |

Five was 5% faster in all, 25% and 13% on the replies the drafter guessed at 0.81, but 11% SLOWER
on the one it guessed at 0.70 (33 of 39 chunks restarted at 5, 29 of 46 at 3). Each wider check
came back ~100-160 ms later (least answer 1118-1311 ms at 3, 1334-1451 at 5): a restart costs the
whole trip, so on a reply that restarts most chunks, two more rows buy less than they cost. The
pre-draft fired on 1-9 chunks of 22-39 and saved 1-4 of 33 restarts at 5 — the drafter, at 5 × 61 ms
a chunk, has no idle time left — so it stays out.

**The simulation** (`examples/stream_width_sim.py`): the three replies regenerated greedily through
the live node and the 3B's first choice ranked at every position offline (`~/swarmllm-70b/ids70ab.sh`,
`ranks70ab.sh` → `ranks_ab/`) give each guess's fate, and at 3 guesses the replay reproduced the
stream's chunks kept whole and restarted exactly or within one. Fitted to the six decode times: round
trip 420, drafter 61 ms a guess, this node 250 + 15 a row, the far end 600 + 40 a row (5% RMS).
Over those three replies and four earlier ones (`ranks/`, 747 positions), % faster than 3 guesses:

| setup | 4 | 5 | chosen |
|---|---|---|---|
| 70B, AU mostly processor (fitted) | +4.9 | +6.0 | +6.4 |
| 7B, far card, drafter on card, 440 ms | +4.9 | +7.9 | +7.6 |
| 7B, far card, drafter on processor | +1.6 | +1.5 | +2.2 |
| 7B, far processor, 270 ms | +0.3 | −0.6 | +2.4 |
| 7B, far processor, dear rows | −4.0 | −7.7 | +0.7 |
| LAN, far card | −8.6 | −15.8 | −0.0 |
| LAN, far processor | +0.3 | −1.1 | +3.3 |

Only the first row is a measurement; the rest are plausible shapes, and they are why the width is
chosen rather than raised: a fixed 5 loses where a row is dear beside the trip or where building
a chunk here binds (a LAN). Three things the formula needed, each found by the simulation: the
reply's RECENT acceptance (a whole-reply average chose one width for the lighthouse reply's easy and
hard stretches alike), a refusal's wait behind the chunk being built (`run_with` finishes building
before it reads an answer — without that term the LAN card case lost 3-4%), and this node's share of
the check timed rather than guessed (a 30% guess cost the dear-row case 1%).

**What did not pay, in the same simulation**: a third width (2-8: within 1% of two), a window of 4-6
(slower: more stale work at a refusal), drafting the next chunk while this node's layers run the last
(+0-3%), ending a chunk's build when a refusal arrives (+0-2.5% here; it halves a fixed 5's loss on a
LAN, which the choice already avoids), and moving the far end's processor layers here (slower: this
node's drafting and its layers are serial, so it becomes the bottleneck). The large levers left on
the 70B are the far end's fixed ~600 ms a check (200 ms less: +21%) and the drafter's misses (20%
fewer: +12%, +24% with the chosen width) — `docs/plans/large_model_splits.md`.

Research: PipeInfer (arXiv 2407.11798) keeps runs small and fixed; SmartSpec chooses γ by goodput
(tokens over a fitted step cost), which this is for a pipelined stream; PEARL (arXiv 2408.11850)
lengthens drafts after an acceptance and shortens them after a rejection; no system found gives a
width for a pipeline whose far stage is a long trip away. Ending a chunk by the drafter's confidence
(SpecDec++ 2405.19715, AdaEDL 2410.18351) was measured here and cost 27% (`stream_confidence_floor`).

Tests: `a_chunk_is_as_wide_as_it_pays`, `the_stream_learns_a_rows_price_from_chunks_sent_alone_then_chooses`
(`dsd_stream`; red under `SWARMLLM_STREAM_WIDTH=fixed`), `a_rows_price_is_measured_only_across_two_widths_and_then_forgotten`
(`dsd_controller`). The reply's line carries `wide_guesses`, `chunks_wide` and `check_slope_measured`.

**Priced by the far end's own time, read from the gaps between answers (2026-10-30, #375).** On the
rig the choice above was made at random: the fit of a row's price from chunks sent ALONE read 208,
3.7, 55 and 0 ms a row after four replies (truth ~41), so the lighthouse reply (α 0.70) went wide on
29-35 of ~45 chunks and ran 6% slower than a fixed 3 — the chooser was 3.3% faster in all
(`~/swarmllm-70b/ab70w374.out`, six arms ABBAAB). Per-chunk timing (debug line "a streamed check
answered", three arms: fixed 3, fixed 5, the chooser; `examples/stream_chunk_noise.py`) showed why:

| | fixed 3 | fixed 5 |
|---|---|---|
| a chunk sent alone, start to answer: p25-p75 (min-max) | 1318-1511 (1118-2108) ms | 1475-1599 (1419-2160) ms |
| gap between answers where the later chunk waited at the far end: p25-p75 | 752-767 ms (48 of 69 in 750-800) | 837-865 ms |
| answers that sat waiting for the loop | 0 ms on 130 chunks | 1.2 s over 96 |

Two rows cost the far end ~82 ms (41 a row — the simulation's fitted 40), buried in lone checks'
spread of ~190 ms; the gaps are twenty times steadier, because the round trip and this node's work
cancel out of a difference of two arrivals. That is packet-pair dispersion (Keshav, SIGCOMM 1991):
two packets queued back to back leave the bottleneck one service time apart. Its known trap — on a
loaded path the true time can be a LESSER mode of the gaps (Dovrolis, Ramanathan, Moore, INFOCOM
2001) — is why a median of recent gaps, never one, and why a gap counts only when the later chunk
left here a round trip before the earlier answer came back (the far end busy throughout). The chooser
arm, mixing widths, read the same 754 / 841 ms.

What was NOT the cause, checked first: the loop takes answers only between chunks it builds, so an
answer was timed when read, not when it arrived — fixed (`stamp_on_arrival`, each wait its own
task, aborted when dropped), but answers waited 0-1.2 s per run: the far end is the bottleneck, so
the loop is idle when they land (the simulation's "interrupt" lever was ~0 for the same reason).

Rule: each width's check = this node's layers (timed) + the round trip (`CheckCost::floor_ms`) +
the far end's time (`dsd_controller::FarPace`, a median of ≥ 3 gaps, remembered with the rest per model and
machines); a width without gaps is tried on chunks that queue, every other one; every 16th chunk
that queues goes the width not chosen; where no chunk ever waits at the far end (it keeps up), the
lone-check fit still prices both. At the rig's times the switch is near α 0.78. Tests:
`the_far_ends_time_is_read_from_answers_that_waited_there`,
`a_chunk_is_as_wide_as_the_far_ends_time_pays`, `an_answer_is_timed_when_it_arrives_not_when_it_is_read`,
`dropping_a_timed_wait_withdraws_it`.

A/B of this choice against a fixed 3 (`~/swarmllm-70b/ab70w375.out`, six arms ABBAAB, 00:34-01:28Z, the
far end slowing through it — its gaps read 833-882 ms at 3 and 881-1079 at 5, against 754-761 / 841-843
an hour before): fixed 144.4 / 155.8 / 152.9 s, chosen 144.6 / 149.4 / 146.4 — 2.8% faster in all;
compost −20%, tea −2%, lighthouse +6%. The lighthouse reply the choice writes is the fixed 5's text
(guessed at 0.70, against the fixed 3's at 0.73), and each arm restarts the node and explores the
wide width again — once per machines in use, remembered after. **Ruled out the same night**: an
acceptance estimate by position (each position's refusal rate given the ones before were kept, so
runs of easy guesses count) did WORSE than the recent α in the simulation on every setup (+4.0%
against +6.0% on the 70B's fitted costs), and the α choice with true costs is at or above a fixed 5
everywhere (−0.5% on a LAN card, where a fixed 5 is −16%). What decides is the price, not the
acceptance model.

⚠ The reply's TEXT depends on the width: a check of 5 rows rounds differently from one of 3, and a
near-tie flips (the fixed-3 arms matched each other byte for byte, the fixed-5 arms each other, not
across). Not a defect — replies are judged against llama.cpp, never by bytes — but an A/B across
widths compares partly different replies; compare per-prompt only where the texts match.

**Eight prompts, three ways (2026-10-30, `~/swarmllm-70b/ab70p8.out`, arms f3 ch f5 f5 ch f3, 01:37-03:03Z, binary
`swarmllm-375b` = main at `74b36e30`, route pinned as above, a warm-up ask then 8 × 96 tokens, 0 driver events).**
Decode s (total less first token) summed over the eight replies, both runs of each arm:

| arm | run 1 | run 2 | s a token |
|---|---|---|---|
| fixed 3 | 354.6 | 353.3 | 0.461 |
| chosen (the default) | 328.0 | 329.6 | 0.428 |
| fixed 5 | 332.6 | 326.8 | 0.429 |

The choice is 7.1% faster than a fixed 3 and level with a fixed 5 on this pair, with runs of an arm
within 1-2%; per prompt it was never the slowest of the three where the texts matched (prompts 4 and 5,
identical text in all six arms: 49.0 / 46.9 against 52.6 / 50.4 and 23.2 / 21.6 against 26.2 / 26.5). It
went wide on 0 chunks in the fixed arms and on 5-62 a reply in its own. It stays the default: where five
pays it matches five, and the simulation's other setups (above) are where a fixed 5 loses.

**Moved from `arch-scheduling.md` § "A stream's chunk is as wide as it pays (#374, #375)" (rules-file trim):**  **`dsd_stream::StreamWidth` chooses each chunk's width** of two — `SWARMLLM_SPEC_STREAM_GUESSES` (3) or two more — by `chunk_rate`: tokens a millisecond at the reply's RECENT acceptance against each width's check = this node's layers (timed per width) + the round trip + **the far end's own time, `dsd_controller::FarPace`** — the gap between two answers where the later chunk was already waiting there (`StreamWidth::note_arrival`; packet-pair dispersion), a median of ≥ 3, remembered per model and machines (#375). Never price a row from whole checks sent alone where chunks queue at the far end: on the 70B their spread (~190 ms) buried two rows' ~82 ms and the fit read 208, 3.7 and 55 ms a row — the choice was random. Never one fixed width: on the 70B 5 beat 3 by 5% but lost 11% on a reply guessed at 0.70, and the simulation put a fixed 5 at −16% on a LAN.

From the rules file (moved 2026-11-29):

- Never one fixed width; at most two (a new shape costs a card a capture).

## A peer that fails a model on every request is left out of its plans for a while (2026-10-02)

**What it replaced.** Field report (2026-10-01, v0.3.218): peer `bf7b3263`, a
6 GB laptop card holding layers 7..18 of qwen3-30b-a3b, answered every prompt
pass and went silent at the first decode step — 5 of 6 pipelines including it
died (3 × "segment TIMED OUT … timeout_secs=30", 1 × lost conversation), 3 of 3
without it were fine. Inside a request the rules held: the silent peer was
barred from that request's retry. Nothing carried the lesson to the NEXT
request: the delivery-reliability multiplier priced the peer at
`expected_attempts=2.04`, which a fast peer survives, so the scheduler kept
picking it and every pick cost a 30 s deadline.

**The rule** (`daemon::state::peer_outliers`, Envoy's outlier detection —
`consecutive_gateway_failure`, `base_ejection_time` × times ejected, and the
panic threshold): `FAILURES_TO_EJECT` (2) failures of one model by one peer
with no request completed in between eject it from that model's plans for
`BASE_EJECTION` (2 min), doubling per repeat up to `MAX_EJECTION` (30 min). A
request the peer sees through forgives everything. Two, not Envoy's five: each
of ours costs a person tens of seconds, each of Envoy's costs a load balancer
milliseconds.

**Where it is fed and read:** failures through `SharedState::record_peer_delivery`
— the one place a segment timeout, an abandoned forward or a silent whole-model
reply is recorded, which now takes the model as a REQUIRED argument so no
recorder can feed the reliability figure and skip the count; resets through
`note_peer_completed_request` (every remote segment of a successful distributed
request, and a whole-model reply that arrived intact). Read by
`gather_candidates`, per PART: an ejected peer is admitted for a part only when
no healthy holder of it is admitted (this node counts as healthy) — an ejection
can slow a plan, never make a model unroutable.

**What a change must keep:**
- Refusals (out of memory, prompt too long) are NOT failures here — they arrive
  fast with a reason and are re-planned inside the request.
- The prompt-pass-only sampling of INTACT deliveries
  (`pipeline::local::note_segment_delivery`) is why the reset is a completed
  REQUEST and not an intact delivery: the field failure delivered every prompt
  pass and failed every decode, so a reset on delivery would never let the count
  reach two.
- Pinned by `a_peer_failing_a_model_every_time_is_left_out_unless_it_is_the_only_way`
  (red with the ejection disabled, 2026-10-02) and the `peer_outliers` unit tests.

**From the rules file (moved 2026-10-02):**

**`daemon::state::peer_outliers`** — Envoy's outlier ejection per (peer, model):
two failures in a row (timed out, abandoned, silent — fed ONLY by
`record_peer_delivery`, model required) eject it for 2 min, doubling to 30;
a completed request (`note_peer_completed_request`) forgives. `gather_candidates`
skips an ejected peer for a part unless no healthy holder of that part is
admitted (the panic threshold). Refusals are not failures. A peer silent at every
first decode step kept being picked at a 30 s deadline each (field report).

→ `docs/invariants/scheduling.md` § "A peer that fails a model on every request"

## Speculation that does not pay steps aside — γ = 0 is an answer (2026-09-29)

**`dsd_controller::best_gamma_for_check` may choose zero guesses** (a plain round through
the same path) where guessing costs more than the round trips it saves — SmartSpec's rule. It
could not before, and DSD ran a near split at 6.8 tok/s against 38-42 plain. What a request
learned is handed to the next on the same model and machines (`recall` / `remember`), and the
drafter's cold first call never counts as a guess's cost. A new speculating path gets a way to
stop guessing, or it is only safe over long links. **The continuous stream (on by default since
v0.3.216) walks no γ**: it remembers `best_gamma_overall` over the costs it measured, so a zero
still steps the next request aside — it remembered its starting 4 until the flip (2026-10-01).

**Because a zero is remembered, one stalled check must not be able to decide it** (#244,
2026-10-12). The check-cost line (`CheckCost`, weighted least squares, decay 0.8) was taken over
by ONE check that waited ~3-4 s among ~40 ms ones: at the v0.3.235 release check it became
0 ms + 209-468 ms a position — γ 0, and the next request stepped aside for `REPROBE_AFTER`
(3 of 4 streamed runs, 28 → 21 tok/s on the request after); on the same rig later the same stall
landed at the mean position count and read as 316-770 ms FIXED (γ 6-8). `CheckCost::record` now
holds back a check over `OUTLIER_FACTOR` (3×) its expected cost — the line, or the mean scaled by
positions for a length the line has not seen — until the next round: a normal one drops it, a
second slow one fits both, so a lasting change is learned one round late. Measured on the 12h rig,
ONE binary, `SWARMLLM_DSD_CHECK_OUTLIERS=keep` the old fit, ABBA ×2 stream + ×2 rounds: the old fit
was poisoned in 3 of 4 streamed runs, the held-back fit in none, `checks_held_back=1` on every
stalled request (`DSD: request complete`). The drafter's cost already used a median for the same
reason (`RecentMedian`); robust RLS bounds one sample's influence the same way (Ruckdeschel,
arXiv 1204.3358). The stalled request itself stays slow — that is the stall, not the controller.

**The hold cannot act in a request's first rounds, so the line has a floor** (2026-10-23). The hold
needs `HOLD_AFTER` (3) fitted rounds. On the real TH↔AU link (`~/swarmllm-318/harness/realdelay.sh`
arm 2, the first request of a fresh node, the drafter not yet on the card) the stream recorded three
checks: 3 rows at ~771 ms, 3 at ~1,529 (the stall, second) and 1 at ~406. The fit was 12.4 ms +
393.1 a position (`DSD: request complete`), which made `best_gamma_overall` 0. The next two
400-token replies logged "guessing did not pay on these machines last time" and ran the n-gram loop
at 2.58 and 2.17 tok/s, against ~13 for the flow. The other five first requests of that run fitted
398-409 ms fixed + 3-6 a position.

A check that crosses to a peer costs at least the round trip there, so the fit's fixed part is
floored by it. `CheckCost::floor_ms` is the least round trip measured to the plan's farthest peer
segment (`farthest_segment_round_trip_ms`, the window's minimum). It is capped by the cheapest
check recorded, because that reading was 757-809 ms on a 380 ms link for the first request of a
fresh node in 4 of 6 arms, and a check cannot cost less than one was measured at. Where the free
intercept is under the floor, the fit is the weighted least-squares line through `(0, floor)`,
slope ≥ 0. This is bounded-variable least squares (Stark & Parker 1995): with one bound, the
optimum lies on it.

Those checks fit 406 + 243 a position, γ = 2; at the link's own 380, 380 + 253, γ = 1. A line
already above the floor is unchanged (`a_line_above_the_round_trip_is_left_alone`). The constructor
is the guard: production has no `CheckCost::default()`, only `for_a_plan` and a recalled fit's
`on_a_plan`, so neither speculating path (`dsd`, `ngram_only_spec`) can fit without the floor. Test:
`a_check_is_never_fitted_below_the_round_trip_it_crossed`, red with the floor clause removed.

**A peer not yet measured is still a peer** (2026-11-01). The floor rode on
`farthest_segment_round_trip_ms`, whose `None` means "no peer segment" AND "a peer not yet measured"
— right for trees, where unknown is neither near nor far (gotcha #942), wrong for a floor: a plan
crossing to an unmeasured peer was fitted as if every check stayed here. On the real TH↔AU link
(`real_link.sh` TAG=deadwait1101, 12 fresh rig nodes, Qwen2.5-14B) 3 nodes asked before their first
round-trip reading, and one fitted its 8-token warm-up's three streamed checks at 0 ms + 440.5 a
position (`farthest_round_trip_ms=None check_floor_ms=None final_gamma=0`). Its next two replies
logged "guessing did not pay on these machines last time" and ran at 3.5 and 4.3 tok/s, against
6.1-7.6 prose and 17.7-18.6 code in the arms beside it. #943's fix had covered a measured peer only;
the harnesses had been made to wait for the reading instead (#942), and `real_link.sh` never had.
Now `for_a_plan` / `on_a_plan` take **`dsd_controller::CheckReach`** (`Here` / `Peer { round_trip_ms }`),
built only by **`pipeline::check_reach`**; an unmeasured peer is floored by the cheapest check this
request timed — the round trip plus one check's work, BBR's way of seeding its least round trip from
the connection's own samples. The same distinction fixes `predict_beside_a_step`, which priced an
unmeasured peer's check through this computer's own step. The stream's readers of the floor as its
round trip (`StreamWidth::goes_wide`, the spares' timing) now read the cheapest check there instead of
nothing. Tests: `a_check_to_a_peer_not_yet_measured_is_floored_by_its_cheapest_check`,
`a_check_to_any_peer_is_never_priced_through_the_local_step`,
`a_plan_with_a_peer_not_yet_measured_still_reaches_a_peer`.

**On one computer the step is priced on its own** (2026-10-25, `model_worker::LocalSpec`). The
worker's n-gram checked every guess it found, up to `num_pred_tokens`, at any width. Its own
measurement (the arms of `a_guessed_reply_is_the_reply_read_one_token_at_a_time`, release build,
RTX 3070 and this laptop's processor, 96 greedy tokens, each arm run twice and the second timed,
two runs) found that a loss in as many places as a gain: Llama-3.2-3B code on the card 88-112 tok/s
against 115 one at a time, its processor 15.9-16.2 against 17.4; qwen3-1.7B prose on the processor
17.4 against 18.9. A card's step is ONE captured graph (7.7-8.8 ms); a check of up to 8 positions
is a graph of its own shape (10-13 ms warm), wider ones run op by op (17-28 ms), and a
conversation's first check of each width runs uncaptured whatever its width (`cuda_graph`: a
capture follows an ordinary step of the same shape; 25-49 ms). One line through steps and checks
prices a short check as nearly a step — the worst buy looks cheapest — so
`best_gamma_beside_a_step` takes the step's median (`RecentMedian`) and a line fitted from checks
only, and is asked per round over the guesses FOUND (two guesses can be worth less than their
check where seven are not). The acceptance is `AcceptanceEstimate::recent`
(each round weighs the ones before it by 0.9; a declined round fades it towards a prior of 0.7 over
2 trials), because whether text is being copied changes inside one reply.

**A refusal is tried again.** The first fit of the first version saw one check — the cold one —
chose zero and checked nothing more: Qwen3.5-4B's repetitive story, 102-104 tok/s with every guess
checked, stayed at 71 (72 one at a time); qwen3-1.7B code fitted 24.9 ms from its first 8-position
check and declined the rest. So after 8 rounds of declined guesses the next are checked anyway; a
check that paid (more tokens than steps in its time) starts the count over, one that did not doubles it to at most 64 —
`SpecBackoff`'s doubling, the in-request counterpart of `REPROBE_AFTER`. Measured after it, the
guesses that pay against one at a time: processor qwen3-1.7B code 17.9-19.0 → 24.6-27.6, prose
18.9-19.0 → 18.4-18.8; Llama-3.2-3B code 17.4-17.5 → 18.0-18.1, prose 17.5 → 17.1-17.9; card
qwen3-1.7B code 126.7-127.8 → 115.4-165.5 (every guess 127.7-135.3), prose 128.7-129.4 →
126.5-128.3; Llama-3.2-3B code 114.8-115.7 → 113.8-114.6, prose 112.8-113.8 → 113.1-116.5. The
card's spread is the choice turning on a few early timings.

**A one-off is not a price** (2026-10-25). Much of that spread was forwards that cost more than
their shape ever will again: the first of a shape (run the ordinary way so a capture knows its
output), one that instantiates a graph, one whose capture is refused — a Qwen3.5-4B check that made
its graph took 240-300 ms against 16-30 replayed, and one such check fitted into the line priced
every later check of the reply. `LocalSpec::next` reads `SplitModel::one_off_forwards` before and
after a round and records neither the step nor the check from a round that paid one; a probe that
paid one starts the count over, as one that paid does, instead of doubling its wait (it said
nothing of what a check costs). Qwen 3.5 guesses on a card since then (`docs/invariants/inference.md` § "A
recurrent state is taken back into its last check by replaying the rows it kept"). A/B
`SWARMLLM_LOCAL_GUESS_GAMMA=fixed` (every guess, the old rule); the test runs both arms. Tests:
`a_check_dearer_than_a_step_is_bought_only_when_its_guesses_are_kept`,
`a_recent_acceptance_follows_the_reply_and_fades_to_its_prior`.

**A width not yet timed is priced through the step** (2026-10-25,
`CheckCost::predict_beside_a_step`). A line fitted from checks of ONE width has no slope (`fit`
holds it flat until the widths spread), and a request's first checks are all as wide as it may
guess, so the count priced a check of two as the check of eleven and chose zero. Qwen3.5-4B's story
on the processor, once a rejected check stopped being read again at the head of the next (which had
varied the widths by luck): an 11-position check at 305 ms beside a 95 ms step, then 30 rounds
declined — 13.1 tok/s against 15.7 checking every guess; Qwen3.5-0.8B's code on the card declined
10-14 rounds the same way, its first check made dearer by the buffers it keeps its rows in (28.8 ms
against 12.3; counted as a one-off since, `DecodeGraph::note_not_ready` — a conversation's first
decode step and a step whose caches must grow are run uncaptured and cost more than their shape
will again). Until a second width is timed, a check is priced by the line through the step (a
forward of one position) and the mean check: 116 ms for two positions there, against 93 fitted
later — dearer than the truth, still bought, and the check of another width it buys fits the slope.
Optimism where a cost is unknown, as UCB prices an untried arm (BanditSpec, Hou et al., ICML 2025,
chooses γ that way). A check that crosses to a peer is priced by its fit alone, round trip floor
included. After it, no round declined in 16 runs of the test; the 4B story 15.9-17.0 tok/s on the
processor (10.4-10.5 one at a time). Test: `a_check_dearer_than_a_step_is_bought_only_when_its_guesses_are_kept`
(a check of one width, red with the step's line removed).

**A split's block drafter has a step of its own** (2026-11-08, #428 stage 3,
`pipeline::block_draft::SplitBlockDrafter`). It was priced from the round loop's
one fit, its step read as that fit at one position. The fit held one-token rounds
and 16-row checks, each fading (0.8 a round) while the other ran: a run of block
rounds left a flat line through the 16-row check, which priced the step as one and
the check as no dearer, so any acceptance over ~0.2 bought all 15 guesses; a run
of one-token rounds left a flat line through the step, which priced the 16-row check
as a step — 15 again. On the rig's story (Qwen3.5-9B split over 130 ms, processors)
its 54 rounds that guessed guessed 15 each (810 guesses, never fewer), 39 more
read one token, it kept ~1.1 a round, and took 85-86 s against 48 without the
drafter; the request's own end-of-reply fit
(238 ms + 64 a row) chooses 0. Now the drafter times one-token rounds on their own
(one plain round is taken before its first price) and fits checks only, as
`LocalSpec` does — and a check of the one width it has seen is priced on the line
through that step. `predict_beside_a_step` refuses a step at a peer's reach, for a
LOCAL step pricing a check that crosses the link; this step crosses the same link,
so the drafter names it `Step::OverTheChecksRoute` and the line holds there
(`a_step_timed_over_the_route_prices_a_peers_check_through_it`, which prices the
run's figures at 0 guesses and the flat fit's at 15;
`a_split_block_drafter_steps_aside_on_a_reply_it_does_not_guess`). Prior art: SmartSpec
fits its latency model over every batch width it runs, the plain step included;
BanditSpec keeps trying arms it declined — the probe after `FIRST_PROBE_AFTER`
declines, doubling to `MOST_PROBE_AFTER`, now shared with `LocalSpec` from
`dsd_controller`.

**Beside the guess head, the block is judged by the reply** (2026-11-09, #425 (a)
with #428, `SplitBlockDrafter::reply_committed`). Both guessers beside a split's
first segment (Qwen3.6-35B-A3B, [0,1) + [39,41) here on the RTX 3070, [1,39) in
Australia ~132 ms) ran SLOWER than either alone on two of three prompts
(`~/rig428/fieldb1`, .279: BST class 6.5 against the drafter's 9.7-10.4 and the
head's 7.9-8.4; a story 4.3-5.2 against the head's 6.9). Two contributors. (a) The
chooser learned the block only from rounds it CHECKED — a bandit, as BanditSpec
and MetaSD are — so a block that lost early sat out 16 rounds, came back on a
probe, and faded toward its prior α 0.7 while out: on the story it took 23-33
rounds keeping ~1 in 5. (b) While the block is present every forward to the far
segment asks its 8 layers' rows back (~35 KB a position): at the same width an
answer with rows waited a median ~20 ms more (5 positions: 233-238 against 214
ms), and the widest (16 positions, ~280 KB) sometimes twice their width's
time — 538 ms median in one arm, 462 in a drafter-only one, so that tail is the
link's or the far's, not the pairing's. Fix: full information, as HedgeSpec
(arXiv 2510.20064) scores every drafter from the checked tokens — on a round the
block does not take it drafts anyway (one forward, `shadow_the_block`), unchecked,
and the tokens the reply commits next say how many a check would have kept
(`BlockShadow`, moved to `dsd_controller` from the worker; exact under greedy
decoding). A judged block takes no probes, no sat-out and no fade on a decline.
Each guesser's acceptance is a per-depth survival curve (`DepthAcceptance`:
E(γ) = 1 + Σ S(d), each depth's stop rate shrunk toward the pooled α by
`SHRINK_ROUNDS` 2 — DIVERSED 2604.07622, SpecBlock 2605.07243): one α prices a
run kept whole or not at all (15/15 then 0/15) at ~4.4 tokens for 4 guesses and
~10 for 15 where the rounds wrote 3 and 8.5. After `SET_ASIDE_AFTER_JUDGED` (8)
judgements in a row say the block could not beat a plain step or the head's
price — a shadow's by its price, a round the block TOOK by what it wrote (tokens a
ms over its draft and check, `note_judgement`); being chosen restarts nothing, as
it did until a story's block, chosen 15-19 times while keeping ~1 in 5, was set
aside only at token ~64 (`~/rig428/fieldc1` → `fieldc2`: 50-56, once 93) — it is set aside for the reply and the rows ask narrows to the head's layer
(`block_drafter_set_aside`; a segment running none of the asked layers sends
none). **The worker is told in the same message** (`IpcBlockDraft::block_aside`,
from `SplitBlockDrafter::block_aside_for_the_worker`: the coordinator asks the block
nothing more, and never takes one back within a reply) and lets its block go before
taking the rows in — the rows no longer carry the block's layers, and until
2026-11-12 the worker's block read them and stopped itself with a WARN, "block
drafter rows: layer 1's rows start at 113, not by 112": the same second as 10 of the
11 set-asides in the live node's 11-09 field runs (`~/rig428/fieldc*`). The head
went on either way; only the log said otherwise. A/B `SWARMLLM_SPLIT_GUESS_PRICE=geometric` (the rule before). Measured
(`~/rig428/fieldc1`, one build, arms on/old/head/off/off/head/old/on, decode tok/s
of two replies an arm): palindrome both 14.3/14.9, old rule 11.6/9.8, head 11.1/12.3,
drafter 12.5/12.5; BST class 10.4/13.7, 10.6/13.5, 12.4/9.9, 13.6/10.1; story
6.8/7.5, 6.2/5.2, 7.5/7.5, 6.9/4.6. Residual: the story set the block aside only
at token 64-65, after 16-17 judgements — a round the block is CHOSEN restarts the
count, and it was chosen 15-19 times keeping ~1 in 5.

**On one computer a guesser is set aside by what it WRITES** (2026-11-08, #428
on a card, `model_worker::LocalSpec`). A guesser's count is priced from a
geometric acceptance model, and one whose guesses are kept all or nothing reads
optimistic there: the block drafter on a story read α 0.74 while keeping ~0.94
of ~4.9 guesses a round — ~18 ms a token against a 13.4 ms plain step, 54-61
tok/s where the head alone wrote 72-74 (Qwen3.5-4B Q4_K_M, RTX 3070). So each
guesser keeps a record, `dsd_controller::Delivered`: the tokens its rounds wrote
over what they cost, each round charged its check's fitted price plus the
guesser's usual time (a round the machine stalled is the machine's), and the
block is set aside where that record is below a plain step's
(`delivers_less`). **Never below another guesser's**: weighed against the
head's record, one all-or-nothing round put the block under it, and a hash
map's explanation ran 18-55 rounds on the head at ~100 tok/s where the block
wrote 125-143; the head sent first to earn a record cost code its first
captures — palindrome 110-129 tok/s against 151-152 with neither rule, the story
no better (59-63 against 54-61; card runs 3 and 6). Three things make a record
worth reading:

- **A declined guesser is asked again** — the n-gram, the card, the head and the
  block by one rule (`model_worker::Probing`: after `FIRST_PROBE_AFTER`
  declines, doubling to `MOST_PROBE_AFTER` while a probe does not pay; a block
  probe is judged against a plain step). The head, priced off a conversation's
  first (uncaptured) check, had declined a whole reply.
- **The plain step a round is weighed against is the MODEL's**
  (`SplitModel::plain_steps`, the owner's and the swarm's apart, carried across
  replies), re-timed by one plain step every `PlainSteps::RETIME_AFTER` (64)
  guessed rounds; a step under `RecentMedian::FASTER` (0.75) of the median
  starts the window over (`record_trusting_a_faster`): a slow spell's steps held
  it at 30.8-36.1 ms against a real 13.
- **So does a check** (`CheckCost::record_trusting_a_faster`, one computer only —
  a peer's round trip varies both ways): the hold lets one stalled check by,
  not two running, and two fitted the card's checks at 214 ms against 19. Every
  guesser declined at that price, each probe was judged at it and never paid,
  and the story ran without guessing to its end (run 6, arm 3).
- **A check is priced by its WIDTH** (`CheckCost::width_price`, one computer
  only: the median of that width's last 8 fitted checks once 2 are timed, a
  held-back stall not among them, else the line). One line through every width
  priced a card's narrow checks from its wide ones: the block's 8-position
  checks beside the head's 3-4 read 15.2 + 0.52 a position, the head's checks
  priced ~16.8 ms where they cost 14.4-15.3, and the head — judged by what it
  writes at that price — was declined 47-67 rounds of a story against 11-29
  without the block (card runs 15). A card's check is one recorded graph per
  width and its cost a step function of the width, not a line: the vendored
  matmul sends a k-quant's 4 rows and more to MMQ (`mmq_few_rows_line`), as
  llama.cpp's build switches at `MMVQ_MAX_BATCH_SIZE`; vLLM pads a batch to a
  recorded size and is costed per size. Priced per width (card run 16, the
  closing line's `widths`, e.g. `2:14.7 3:16.5 4:17.2 5:16.4 8:17.9`): the head
  was declined 8-18 rounds of a story, a BST class 190-193 tok/s against
  176-183 before, a hash map 118-124 against 115-125 — and the story stayed
  0.89-0.92× of the drafter's absence (77.0 against 83.5-86.7). ⚠ Corrected
  2026-11-08 night: that residual is NOT the block's first rounds on prose —
  card run 17's story ran 0.90× with the block never taking a round. It is the
  cost of feeding the drafter: its context rows made every round (~0.4 ms; now
  made at the draft, `BlockGuesses::raw`), the in-graph copies of its layers'
  rows (a step 11.8-12.3 against 11.7-11.8 ms), and the block's own rounds on
  prose (10-38 of a story's ~105, writing 42-77 tokens/s where plain steps write
  ~83, card run 18). Beside probes JUDGED by the reply the head declined 29-105
  rounds against 6-38 alone (10-40 beside checked ones) — not explained; a card
  checks its probes (`SHADOW_FROM_STEPS`). Test
  `a_width_timed_here_is_priced_at_its_own_cost`.
- **A block's probe is judged by the reply where a check of the block is dear**
  (`model_worker::BlockShadow`, `SHADOW_FROM_STEPS` = 2 plain steps, one
  computer, 2026-11-08 night). There the block drafts as for a round and the round
  goes on without it; the tokens the reply commits at its positions say how many
  of its guesses a check would have kept — a check keeps a guess only where it
  matches the token drawn there, and the committed token is a draw of the same
  distribution after the same prefix, so this is exact under greedy decoding and
  the same in distribution when sampling. It is recorded as the round a check would
  have been: its width's price, its draft. Checked, a probe read the whole block:
  on the processor ~400 ms for 16 positions against a ~97 ms step, ~4 a reply.
  Qwen3.5-4B Q4_K_M whole on the processor, a palindrome / a BST class / a story /
  a hash map, tok/s, three runs a side (`~/rig428/cpu2`): judged 16.8-19.0 /
  16.8-17.8 / 11.1-11.7 / 14.5-17.2, checked 13.8-15.0 / 15.5-16.8 / 10.2-11.8 /
  14.5-16.5, no drafter 16.0-18.0 / 17.0-19.2 / 11.9-12.2 / 15.6-19.4. **On a card
  a checked probe stays**: a check of the block is one recorded graph, ~1.5 steps,
  and keeps what it guessed right (card run 18: a story 78.3-79.0 checked against
  73.7-78.5 judged, code alike). **A reply's FIRST block was tried as a shadow too
  and dropped**: on the card a hash map's prose opening judged it unpaid and its
  code ran on the head (97-116 tok/s against 121-124, card run 17); on the
  processor the first verdict paid against plain steps and the block's live rounds
  then lost to the head's (cpu run 3). Prior art: none found for a drafter judged
  without a check (searched 2026-11-08 — SVIP's entropy, SpecDec++'s acceptance
  head and Draft & Verify's threshold predict; SGLang's average and BanditSpec
  learn only from what was checked). The drafter's reward is seen whether it ran
  or not: full information, as Hedge has, where a bandit sees only its own arm's.
- **The first block is checked NARROW** (`dsd_controller::first_block_guesses`,
  #428 (b), 2026-11-16): before any check is timed it was the whole block, so on
  the processor a reply's first round cost a 16-wide check (Gemma 4 12B, debug:
  78 + 201 ms a position against a 319 ms step, ~10 steps), and one wide check
  that kept little set the acceptance so low the block was then declined (code:
  77 of 84 rounds). Three guesses — a guess head's first count — keep the check
  and teach the line (one check and a step already price every width,
  `predict_through_a_step`). One binary, `SWARMLLM_BLOCK_FIRST=whole` the old
  arm, 96 greedy tokens, one run a side, replies identical: code 3.8 against
  3.2 tok/s (plain 3.4 / 3.5 in the same runs), the story 3.2 against 2.8 (plain
  3.5 / 3.3) — the story still ~9% under plain (`docs/FUTURE_WORK.md` #428 (b)).
  On a card the line widens at once (a 16-wide check ~1.5 steps); unmeasured
  there. Prior art: DFlash § 5.5.4, llama.cpp's DFlash `p_min` cut, HF's
  assistant schedule (narrow first). `~/swarmllm-gate/deep/gemma4_dflash/first_runs.sh`.
- **A block round is charged its whole time** (`BlockGuesses::rest_ms`: the
  rows taken in, a refused guess's take-back, the bookkeeping), weighed against
  a plain round's whole time (`LocalSpec::plain_round_per_ms`). Measured small on
  the card — 0.2-0.7 ms a round, a plain round's 0.1-0.4 — so it moves little;
  it is there so the two records are kept on the same terms. A/B
  `SWARMLLM_BLOCK_CHARGE=draft` (card run 15: the two arms within each other's
  spread).

Tests: `a_guesser_is_set_aside_only_by_a_record_another_way_beats`,
`a_faster_step_starts_a_stale_figure_over`,
`a_stalled_check_fit_starts_over_at_the_next_fast_check`,
`a_declined_guesser_is_asked_again`. Prior art: BanditSpec (Hou et al., ICML
2025, arXiv 2505.15141) chooses among speculative configurations by the tokens a
unit of time they realise, with no model of acceptance; vLLM's and SmartSpec's
goodput price a round the same way; BBR trusts the least round trip because a
queue only ever adds to it.

→ `docs/plans/split_speculation.md` § "Guessing steps aside where it does not pay"

**Moved from `arch-scheduling.md` § "Speculation that does not pay steps aside — γ = 0 is an answer (2026-09-29)" (rules-file trim):** **The line's fixed part is never under the round trip to the plan's farthest peer** (`CheckCost::floor_ms`, capped by the cheapest check recorded): a fit is built only by `CheckCost::for_a_plan(pipeline::check_reach(..))` or a recalled one's `on_a_plan` — a stall in a request's first rounds, before the hold can act, fitted a line through the origin and remembered γ = 0 (2026-10-23, TH↔AU, next replies 2.4 tok/s for up to 10 min). Logged `check_floor_ms`, `check_fit_floored`. **It is JUDGED by the reply, never probed** (#425 (a), 2026-11-09): on a round it does not take it drafts anyway, unchecked (`dsd_controller::BlockShadow`), and the tokens the reply commits record its acceptance — no probe, no sat-out, no fade on a decline; each guesser is priced by its per-depth survival curve (`dsd_controller::DepthAcceptance`); `SET_ASIDE_AFTER_JUDGED` (8) judgements in a row under a plain step or the head's price — a round it TOOK judged by what it wrote, and being chosen restarts nothing (`SplitBlockDrafter::note_judgement`) — set it aside for the reply and narrow the rows ask to the head's layer (`PipelineExecutor::block_drafter_set_aside`). Learned only from rounds it checked, both guessers ran below either alone (BST class 6.5 against 9.7-10.4 tok/s). A reply's first block stays checked: judged instead, it kept the block from a hash map's code (card −15%) and let it lose to the head on the processor. The plain step is the MODEL's (`SplitModel::plain_steps`, re-timed every `PlainSteps::RETIME_AFTER` guessed rounds), and a step or a check under 0.75× its figure starts it over (`RecentMedian::record_trusting_a_faster`, `CheckCost::record_trusting_a_faster` — a stall-fitted 214 ms check shut every guesser out of a reply). **A check on one computer is priced by its WIDTH** (`CheckCost::width_price`: that width's recent median once two are timed, else the line; a peer's check keeps the line): a card's check is one recorded graph per width, a step function of it — one line through the block's wide checks and the head's narrow ones priced the head ~2.4 ms dear and declined it 47-67 rounds of a story against 8-18. A block round is charged its WHOLE time (`BlockGuesses::rest_ms`) against a plain round's (`LocalSpec::plain_round_per_ms`); A/B `SWARMLLM_BLOCK_CHARGE=draft`. 

From the rules file (moved 2026-11-29):

- **A peer not yet measured is still a peer** (`dsd_controller::CheckReach::Peer { round_trip_ms: None }`), never "this computer".
- **On one computer** (`model_worker::LocalSpec`): **`dsd_controller::best_gamma_beside_a_step`**; A/B `SWARMLLM_LOCAL_GUESS_GAMMA=fixed`.
- **A split's block drafter is priced the same way** (`pipeline::block_draft::SplitBlockDrafter`, #428 stage 3; `dsd_controller::Step::OverTheChecksRoute`) and **JUDGED by the reply, never probed** (#425 (a); `dsd_controller::BlockShadow`, `DepthAcceptance`); `SET_ASIDE_AFTER_JUDGED` (8) judgements under a plain step or the head's price set it aside (`SplitBlockDrafter::note_judgement`, `PipelineExecutor::block_drafter_set_aside`).
- **Where a block check costs two plain steps or more** (`model_worker::SHADOW_FROM_STEPS`) **a block probe is drafted, NOT checked**; A/B `SWARMLLM_BLOCK_PROBE=check`.

- **A split's copied run goes first only while it writes faster than the guessers beside its first segment**
  (`SplitBlockDrafter::weigh_copies`, FUTURE_WORK #645, 2026-12-20): each priced at the count that writes fastest beside
  the step over the checks' route and the checks' line, a copy costing nothing to draft; none is an answer. Untimed, by
  acceptance alone — the head takes the round where its guesses have been kept more often, the rule one computer's loop
  already kept (`LocalSpec`'s `head_wants`); the split loop had never had it (one invariant, two paths). A run left
  unchecked is judged by the reply's next tokens (`block_draft::CopiedRuns`): a copy's guess is kept only where it is the
  token drawn, so the reply says what a check would have kept, and copies come back when the reply starts quoting
  (HedgeSpec, arXiv 2510.20064: every drafter's record moves without a call to the target). Measured on the live 27B
  split TH `[0,21)` → AU `[21,63)` → TH `[63,64)` (`~/swarmllm-gate/n1220/copies/`, ONE CUDA binary, ABBA, fresh
  node an arm, 2,065-token lease prompt, 300-token cap, temperature 0, `SWARMLLM_FLOW_COPY_STORE=0` in every arm; the
  replies were byte-identical across arms): a list of fees (288 tokens) decoded in 20.7/21.0 s against 53.9/53.9 with
  every copied run first (13.8 against 5.3 tok/s), a list of reporting windows (270) in 17.7/17.9 against 45.7/45.6
  (15.1 against 5.9); quoting four clauses word for word (181, 178), where copies pay, 12.6/12.4 against 14.1/14.3 and
  11.7/11.5 against 12.8/12.4 — copies still took 22-34 rounds there. Before, a two-token match was found in nearly every
  round of a prompt that repeats itself: 172-203 rounds checked copies and kept ~0.1 a round, the head (4.2 tokens a
  round) asked in 2. `copies_set_aside`, `copies_judged`, `copies_judged_kept` on `ngram-only: complete` show it firing.
- **With no guesser beside its first segment, a split's copied run is priced against its own one-token round**
  (`block_draft::copies_alone`, FUTURE_WORK #646, 2026-12-20): the loop times every split's plain step
  (`plain_step_ms`) and records every check on its line, where it used to only with a guesser; the one price of copies
  (`block_draft::copies_priced`) is shared with `weigh_copies`, none an answer, a run set aside judged by the reply.
  Untimed, the run goes whole, as before. Rig (`~/swarmllm-gate/n1220/cop646/`, processor nodes, 4 Mbit/s, 200 ms,
  A → B → A, ABBA vs `SWARMLLM_SPLIT_COPIES=first`, one binary, decode ms per reply): Llama-3.1-8B (line 317 ms + 21 a
  position, step 338 — a check of 11 ≈ 1.6 steps) a story over a 1,550-token document 68.2/68.2 s against 69.0/69.0
  (5-10 runs set aside), an explanation 65.4/65.5 against 67.4/67.4 (the same 52 copy rounds, fewer refused copies
  read); Llama-3.2-1B with far-run guesses on, a list copying its own lines 45.3/45.3 s against 47.3/47.3; on the 1B
  with far-run guesses off (an 11-row check ≈ 1.3 steps) the prose replies were level within noise and copies were
  set aside in one reply of four — where a check costs about a step, it checks. Logged: `plain_step_ms`, `check_fit`,
  `copies_set_aside`, `copies_weighed` (now every split).
- **A split's loop is never latched off by its payoff** (`ngram_only_spec::tail_ships_logits`, FUTURE_WORK #654,
  2026-12-20). `payoff_justifies_the_wire` reads one process-wide figure that only a request inside the loop moves:
  under its bar, nothing could move it back, and every later split of every model ran a plain step a token until a
  restart — copies, guess head, block drafter and far-run stand-in alike (gotcha #644 met it in September as a
  probe's trap). Its premise, a miss round shipping a vocabulary back, holds only for a tail that does not walk its
  checks; the figure now gates, and is moved by, only such a plan (`payoff_admits`). Rig
  (`~/swarmllm-gate/n1220/gate654/`, Llama-3.2-1B, processor nodes, 4 Mbit/s, 200 ms, ABBA vs
  `SWARMLLM_SPEC_PAYOFF_GATE=all`): the loop took 5 of 5 asks against 3 of 5 (payoff 150 → 135 → 125); an explanation
  over a 1,500-token document 30.8/31.0 s against 52.3/52.5, a list copying its lines 46.0/46.1 against 47.5/47.5.
- **A split's guess head may guess up to 16 a round** (`block_draft::SPLIT_HEAD_MOST_GUESSES`; 8 from 2026-12-20,
  FUTURE_WORK #648, 16 since 2026-12-22, #683); one computer's loop keeps 4 (`HEAD_MOST_GUESSES`), where a round is priced by one α that cannot see the
  deeper guesses kept less often. The split's head is priced by each depth's own survival (`DepthAcceptance`) and its
  check costs the round trip, not the rows (the 27B's checks' line: 256-311 ms fixed, 0 a position), so the depth curve
  decides how deep pays. After #645, 64-69% of the head's rounds on a list kept all four guesses a cap of 4 allowed.
  Prior art caps a recursive MTP head at 1-3 (vLLM, SGLang): there a check's every row costs a batch's compute, and a
  head trained to look one token ahead is kept less often the deeper it reads its own output — the curve prices that.
  Measured (live 27B split, ONE CUDA binary, ABBA, A/B `SWARMLLM_SPLIT_HEAD_MOST=4`): a fee list (288 tokens) 19.7/18.4 s
  against 21.0/21.4, a window list (270) 14.9/14.7 against 18.3/18.2 (18.3 against 14.8 tok/s); prose level — a
  paragraph 7.4/7.4 against 6.8/7.2 tok/s, a letter 8.0/7.4 against 8.3/7.5 (each prose prompt carried its own salt, so
  those replies differ and are compared by rate). The head guessed 7.2-7.7 a round on lists, ~3.5 on prose.
  In that arm the worker still ran its chain up to 8 past a check (`MtpGuesses::SPLIT_MOST_GUESSES`) until 2026-12-21,
  when it began reading the same switch (`MtpGuesses::split_most`); the rounds were capped at 4 by the coordinator,
  so the figures compare the rounds' cap, with the head's idle-time chain deeper than before in both arms.
  Why 16 (12-22): under the cap of 8 a code reply of the 27B between this laptop and Australia kept every guess in 20 of
  44 and 29 of 51 rounds, so the cap, not the curve, chose; a guess then cost 11-15 ms in system memory and costs ~2 on the
  card (#481 (3c)). A check's position costs that split ~3 ms of the far end's computing and 6 of link, most of the link
  part the row the head reads (packed since #683). A hybrid's check past 8 positions runs uncaptured on a card
  (`cuda_graph::MAX_POSITIONS`): the figures above already hold that, nine positions being past it. A/B
  `SWARMLLM_SPLIT_HEAD_MOST=8`.
- **A copied run is as long as its price says, up to 15 words** (`block_draft::most_copies`, 2026-12-22, FUTURE_WORK
  #684). The n-gram lookup stopped at the engine drafter's `speculative_gamma`, 4: a 27B copying a passage across the
  same link kept 135 of 144 copied words, all four in most of its 36 checks, so the cap chose. Once a reply has timed
  its step and its checks, the lookup may answer `MOST_COPIES` (16 rows with the word before them, the widest check a
  dense card records) and `copies_priced` cuts it to what pays; before that, and for an owner's own smaller
  `ngram_num_pred_tokens`, the old number stands. A/B `SWARMLLM_MOST_COPIES=4`. Test
  `a_copied_run_is_as_long_as_its_price_says`.
- **What the last three did together** (live 27B split `[0,21)` here, `[21,64)` in Australia, RTT 131 ms, ONE binary,
  two arms a side, AU still on v0.3.357 so rows crossed unpacked, 2026-12-22 16:46-16:57Z; tok/s, the v0.3.357 rules →
  head on the card + 16 guesses + 15 copies + a fresh draft every round): code 11.5/11.7 → 16.1/15.6, a second code ask
  13.8/13.8 → 16.9/16.9, prose 7.6/7.5 → 8.8/9.4, a copied passage 14.7/14.9 → 26.2/24.1.

## What a peer HOLDS on disk and what it has LOADED are different facts

`NodeCapability::hosted_shards` is disk; `NodeCapability::resident_layers` is
memory. **`inference::scheduler::PeerResidency` is the single reading of the
second**, in three states: `Layers(n)` exempts those layers' weights and charges
full price beyond them, `Cold` charges everything, and `WarmAmountUnknown` — a
peer that has published nothing — keeps the older, more generous pricing.

The third state is not politeness. Reading silence as "holding nothing" charges
full weights to every node on an older build and routes around the machines best
placed to answer, which is the additive-protocol rule's exact failure. A bare
"is it warm" boolean has the opposite fault: it exempts every layer under
consideration, so a peer warm for part of a model is credited with the whole of
it.

→ `docs/invariants/scheduling.md`

From the rules file (moved 2026-11-29):

- A peer's parts lists (`ShardAnnounce`) are disk, `resident_layers` memory.

## Three consumers have now read `standbys.len()` as an answer it cannot give

`scheduler::standby_covers` (does this standby hold that range),
`standby_has_room` (could it run it), and `peer_segment_has_standby` (can
anything take over what THIS peer is serving) are the three questions a plan's
standby list is actually asked. The bare count answers none of them, and each
consumer that used it was wrong in its own way:

- **#451** — a plan logged `standbys=1` beside "NO standby available for failed
  segment"; both true, and a tester lost an hour to the contradiction. Fixed by
  reporting `segments_without_standby`.
- **#464** — a count is not a statement about CAPACITY. One node was named
  standby for four segments it could run one of.
- **#465** — a count is not a statement about the SEGMENT in front of you.
  `request_has_standby` gated the ACK fast-fail on the whole request, so the
  four segments of a five-segment plan that had no backup were abandoned early
  anyway. Abandoning without a replica can only turn a slow success into a 503
  (Dean & Barroso, *The Tail at Scale*; measured in #386, where the result
  arrived 1.6 s after we gave up).

The three are related in the direction that matters: #464 made #465 WORSE, since
segments that used to carry a fictional standby now honestly carry none.

**Before using a collection's length as an answer, check the granularity the
question is asked at.** `standbys.len()` is a fact about a plan; every consumer
so far has wanted a fact about one segment.

## A count and an outcome that disagree are two different questions

`scheduler::standby_covers` is the one predicate for "could this standby take
that segment over", used by `segments_without_standby` (reported with the plan)
and by `pipeline::distributed::failover_segment`'s search.

Standbys are chosen per segment, so a plan can log `standbys=1` and still have
none for the range that fails — the failure then logs `total_standbys=1` beside
"NO standby available for failed segment", and both lines are true. A tester
read the pair as a contradiction and lost an hour to it. The plan now names
`segments_without_standby`, and the failure reports
`standbys_covering_this_segment` next to the total. When a summary count cannot
answer the question a reader will ask of it, print the answer, not the count.

## A layer is priced as the model it belongs to (2026-10-12, FUTURE_WORK #250)

**What it replaced.** Every node states one speed: tokens a second for a 7B Q4_K_M, from its
memory bandwidth (`vram::estimate_tokens_per_sec_7b`: bandwidth ÷ `MODEL_SIZE_7B_Q4_GB` ×
efficiency). Both routers turned it into a layer's price as `1000 / speed / 32` for EVERY model,
so a 0.5B's layer, a 30B-A3B's and a 70B's all cost one 7B layer. Between two plans that only
trade compute the error cancels. Against the network term (round trips, real milliseconds) and
the cold-load term it does not: a 30B-A3B Q4_K_M layer reads ~35 MB a token (attention plus 8 of
128 experts) against the reference's ~137 MB, so its compute was ~4× too dear, and a remote
card's advantage over this processor looked ~4× bigger than it is. That is report #035's
shape: a mixture-of-experts model this node held whole was planned through two peers. A dense
32B layer (~310 MB) was ~2.3× too cheap, the other way.

**The rule.** `scheduler::layer_work_for` gives every candidate of a model one `layer_work`:
the bytes one token reads per layer (`GgufTensorMeta::active_bytes_per_layer` — every `blk.*`
tensor, expert stacks `_exps` at `expert_used_count / expert_count`, the output projection, the
embedding only where it IS the output) over the reference's bytes per layer.
`NodeCandidate::prior_ms_per_layer` is the one prior from a stated speed, read by
`parallax::vertex_cost` and greedy's `estimated_cost_per_layer`. `est_tokens_per_sec` itself
stays in 7B units, so the ratio and sort comparisons (the hand-off gate's
`DELEGATE_MIN_CPU_SPEEDUP`, greedy's ordering) are untouched. Unknown (no header, experts without
a used count) prices as before: 1.0. Petals does the same thing by measurement: a server times
one real block of the model it serves and caches the figure per model
(`petals/server/throughput.py`, key `model_{name}_device_…_dtype_…`), so a mixture-of-experts
block counts only the experts it routes to.

**Evidence.** `a_light_layer_is_not_sent_a_round_trip_away_for_a_faster_card` (parallax): 48
layers, this node's processor at 5 tok/s against a card at 40 tok/s 50 ms away holding the
second half. At `layer_work` 1 the half goes abroad (1,200 + 6,400 ms against 9,600); at 0.28
it stays (336 + 6,400 against 2,688). Red with the factor removed from the prior, while its
control arm still chose the split. `a_layer_weighs_what_it_reads`,
`a_token_reads_the_experts_it_is_routed_to_and_the_layers_whole`. A/B inside one binary:
`SWARMLLM_LAYER_PRICE=reference`. The plan logs it (`DIAG: pipeline candidate … layer_work=`).

**The measured half: a peer's figures are kept per model (same day).** `PeerSpeed` was keyed by
NODE, so a peer timed on a 2B priced a 30B's layers at the 2B's figure — in the ranking, and in
the deadline `SegmentBudget` gives a segment (`predict_segment_ms`), where a figure from a
smaller model is too short. It now holds a `ModelSpeed` per model, and every read for pricing or
waiting goes through `SharedState::peer_model_speed(node, model)`: a model the peer has not run
for us is UNMEASURED and priced from its stated speed — the answer an unmeasured or stale peer
already got, which bounds the risk. Delivery stays per node (it measures the path, not the
model). The design first said "store per reference layer and scale"; it was not done, because
scaling a measured figure by bytes is wrong twice: a card's decode step is bound by how many
kernels it submits (a small model's layer costs more than its bytes say), and a decode figure
has the round trip folded in, which does not scale with the layer. Petals keys by model for the
same reason. Gossip is the one place a figure crosses models: `LatencyObservation` keeps
`ms_per_layer` raw (how an older node reads it) and adds `layer_work` (`#[serde(default)]`,
ignored by older nodes); a receiver divides by it — clamped to `LAYER_WORK_RANGE`, it is a
stranger's number — and puts the result on each model's scale. Display (`peer_performance_rows`,
the peer listing) shows the model measured most recently (`PeerSpeed::latest`). Tests:
`a_peer_measured_on_one_model_is_unmeasured_for_another` and
`a_peers_figure_on_one_model_never_prices_another`, both red when `PeerSpeed::model` answers with
the latest model; `gossip_is_put_on_the_scale_of_each_model_it_prices`, red without the scale.

**What a change must keep, and what is open.** Never answer a pricing or deadline read from
another model's figure (`PeerSpeed::latest` is for display only). Dense models above 7B now cost
more compute against the network, so a split onto a faster card is priced more attractive.
Before release, a WAN split rig must show that this adds no route slower than the one it
replaced (`docs/plans/regional_pipelines.md`).

From the rules file (moved 2026-11-29):

- **A measured figure is kept per (peer, model)** (`peer_speed::ModelSpeed`, read through `SharedState::peer_model_speed`); never scale another model's.
- **A peer's OWN timing is a floor under the prior, never a discount** (#3 (f)): `OwnDecodeSpeed` (the fastest of 32 decode steps run FOR PEERS, never the owner's; published after 4, withdrawn an hour after the last) gossiped as `ResidentModelLayers::decode_us_per_layer`, read as `NodeCandidate::stated_ms_per_layer`, taken as `max(it, stated speed)`; what THIS node measured outranks it.
- Rig: `split_rig.sh owntiming` (`RIG_NETNS=1`).

## A peer's own timing is a floor under its stated speed (2026-10-18, FUTURE_WORK #3 (f))

**What it replaced.** A peer this node has not timed is priced from its stated speed — memory
bandwidth for a 7B, scaled by `layer_work`. A chain its head leads (#3 (a)) is never timed from
here: the head drives it, and the coordinator records no sample for the peers behind it. So those
peers stayed on the stated-speed prior for good, and it was the optimistic side: on the live swarm
(2026-10-18, five requests on Qwen3-30B-A3B) a warm two-peer 16-token reply priced 2.3 s of compute
took 19.4 s.

**The change, after Petals.** A Petals server times its own block (`server/throughput.py`:
`inference_rps` from single-token steps on the real block, cached per model, device and dtype) and
publishes it; its client prices a span's compute from it (`sequence_manager.py`, 300 rps when
unknown). Here each worker times the decode steps it runs for PEERS — `ModelProcessPool::forward_for_request`,
the one call every segment served for a peer's pipeline passes through, and a split a peer handed
this node to lead (`Requester::Swarm`), from send to result, answered steps only, a step being
ONE position of the base model (`process_pool::forward_is_one_decode_step`: the count the serve
credit uses, `tensor_util::positions_carried`; no share of a layer, image or adapter) whatever else
it asks — into `OwnDecodeSpeed` on the
`WorkerHandle`, so a worker respawned on the other device starts with no figure (per device, as
Petals keeps it). Published per resident model
as `ResidentModelLayers::decode_us_per_layer` (`#[serde(default, skip_serializing_if)]`; an older
node reads past it, as it reads past `ranges`).

**Four choices, each against a measured or named failure:**

- **The FASTEST of the last 32 steps — not the EMA `peer_speed` keeps, and not a median.** Waiting
  only ever ADDS to a step (behind another request's prompt pass, in a batch's collection window),
  which is the round trip's shape, and the answer is the same: BBR's windowed minimum RTT, and
  `LatencyFilter` here, which takes the minimum over Serf's median because the slow mode is the
  MAJORITY (`docs/invariants/network.md` § network coordinates). The first build took a median;
  the security review (2026-10-18) found any peer that sent this node work could queue half its
  steps behind other forwards and make it publish a slow figure for an hour, steering coordinators
  away. Against the minimum it must slow EVERY step in the window — the node really being that
  busy. An EMA at 0.3 swings several-fold on one such step and back, and each swing past the
  deadband is capability news to every peer (#91); the minimum moves only when a faster step
  arrives or the fastest ages out. Published after 4 steps; withdrawn an hour after the last, and
  a step after that starts a NEW window — a figure that prices a node slow keeps away the steps
  that would correct it, `RANKING_STALE_AFTER`'s ratchet.
- **Peers' work only.** The owner's own split steps were counted at first; the review noted the
  figure's appearing and going would then tell every peer — a private pool's outsiders included,
  capability gossip has no scope — when the owner last ran a split of a model. Serving work is
  what peers already sent.
- **A floor, not a replacement**: `prior_ms_per_layer` = `max(peer's timing, stated-speed prior)`.
  The error #3 (f) measured runs that way (the prior was ~8x fast), and the max means the field
  opens no new way to look FASTER than the stated speed already allows — a peer that wants work can
  only state a speed it could always state. `stated_decode_ms_per_layer` drops 0 and holds a figure
  past 60 s a layer at the bound (dropping it would price the peer faster). Anything this node
  measured (`observed_*`) still outranks it; `priced_from_a_measurement` is unchanged.
- **A 1.5x deadband** in `health::monitor::capability_news` (`CAPABILITY_SPEED_DEADBAND`), with
  appearing and going as news.

**Tests, each red with its part switched off:** `a_led_chain_is_priced_by_its_peers_own_timing_where_nothing_was_measured_here`
(two led peers stating a card's speed and timing 8x slower lose to a whole copy measured at 3 ms a
layer; red without the timing and with a faster figure taken as a discount),
`a_peers_published_timing_reaches_its_candidate_as_a_floor_on_its_price` (red when
`gather_candidates` does not read it), `a_workers_own_decode_steps_are_published_beside_its_layers`
(red without the spawn guard: a step sent before the worker existed was run by another),
`a_workers_own_speed_is_the_fastest_of_its_latest_steps` (red as the latest step, and without the
expiry), `a_workers_own_speed_is_news_only_past_its_deadband`,
`a_one_position_check_is_timed_as_a_decode_step` (red with the batch path's test in front).

**On the wire (#333's lesson — a gossiped field nobody checks on a real node is unverified):**
`split_rig.sh owntiming`, TinyLlama on two processor nodes in a private network namespace
(`RIG_NETNS=1`, beside the live node), 2026-10-18, four checks. A's first plan read no figure for B;
after three split replies A's plan read B's `stated_ms_per_layer=Some(3.192)` beside its own timing
of B, `observed_ms_per_layer=Some(4.373)` (the round trip on top). B's plan read NO figure for A
while A had run only its own requests (the first build, which timed the owner's steps, handed B
`Some(2.592)` there — the control). After B drove a 48-token reply through A — speculating with
n-grams, so 37 of A's steps were checks of one position and 10 of several — B's plan read A's
`Some(2.284)`, its own timing `Some(3.193)`. PASS 4/4. The run before that FAILED the last check on
a 7-token reply: A served 5 such one-position checks, the batch path's test refused them all, and A
published nothing — no test reached that path, the rig did.

**What a change must keep, and what is open.** Never let the figure lower a price (the max), and
never count it as this node's measurement. A model run here only WHOLE (`Generate`) times nothing
this way, so a node that never serves a segment of it publishes no figure; its peers keep the
stated speed for it, as before.

## A chain hop's own report prices it (2026-11-12, FUTURE_WORK #427)

**What it replaced.** A chain this node drives was priced per hop from what this node could see: a
hop's own published timing as a floor under its stated speed (§ above), a `PromptPasses` figure (a
whole prompt over its layers, none of a visit's fixed cost), or a `DecodeSteps` figure where this
node had its decode forwards answered. 11-09's live chain read Denmark at `PromptPasses` 1.51 ms a
layer: 545 ms predicted a pass against ~600 measured.

**The change.** `PipelineExecutor::execute`, for a reply with two or more peer segments, records
what it awaits (`SharedState::expect_hop_reports` → `state.metrics.hop_reports_awaited`,
`daemon/state/hop_reports.rs`): the plan's (peer, layers), the reply's whole time over its rounds
and its `layer_work`. Dispatch's `HopTimings` arm calls `note_hop_report`, which believes a report
only from a peer of that reply's LAST plan, of the width it ran, once, within 120 s of the reply's
end (at most 256 replies waiting), over at least 4 steps, and no longer than a round took. A believed
report goes to `ModelSpeed::note_held_steps` and reads as `TimedOn::HeldSteps`. How the hop measures
and sends it: `network.md` § "A chain hop tells its coordinator its own time".

What it may and may never do:

- `DecodeSteps` outranks it. It outranks `PromptPasses`, but `ranking()` takes the larger of the two
  where both exist: a hop's word never prices it under what this node timed.
- It is priced WITH its link term (`carries_the_round_trip` false), as a prompt-pass figure is: a
  held time holds no wire.
- **It is floored at the stated speed** when the candidate is built (`scheduler::floor_a_peers_own_word`):
  a report can price a hop slower, never faster — believed as far as it costs the hop.
- **It is never gossiped and never sorts holders**: `ranking_ms_per_layer`, which
  `ranking_for_gossip` and holder sorting read, is `ranking_timed_here()`, which leaves it out. A
  peer's word about itself must not travel as this node's measurement.
- A/B: `SWARMLLM_HOP_TIMINGS=0` on the coordinator stops it asking.

**Measured (2026-11-12, `~/rig427/ab.sh`)**: three processor nodes, A driving B [0, 12) → C [12, 28)
→ A on Llama 3.2 3B, `RIG_NETNS=1`, `C_MEETS_B=1`, 120 tokens a reply, four asks an arm.

- Unthrottled: 8 of 8 reports believed. B held 110-113 ms over 12 layers, C 159-162 ms over 16; both
  under their stated priors (13.3-13.7 ms a layer), so both floored to them. ~445 ms predicted a
  pass against ~404 measured; asks 2-4 took 48.5-48.8 s.
- B held to two cores, one binary: off 63.1-63.6 s, on 63.3-64.6 s — no regression. Reports
  believed: 0 off (the hops still told, four each), 8 on. B held 204-207 ms, 17 ms a layer, under
  the 36.26 ms a layer its stated 0.45 tok/s gives, and the floor kept the prior. From the third ask
  both arms read a `DecodeSteps` figure for B (~16.3 ms a layer), which outranks a report, and
  predicted the same ~516-521 ms a pass against ~525 measured.
- **What that proves and does not.** The mechanism fires end to end: `DIAG` lines on both sides and
  `HeldSteps` in A's plan. The PRICE could not move on a processor rig, because every truthful
  report sat under a pessimistic stated speed, where the floor holds. The case it is for is a hop
  that states itself FASTER than it runs — 11-09's Denmark. Re-measure on Gemma 4 31B live once
  Denmark holds it whole (FUTURE_WORK #427's residual).

**Tests**, each red with its part switched off: `hop_reports::tests` (4, including
`a_report_reaches_the_price_and_nothing_else`), `peer_speed`'s `HeldSteps` test, and the parallax
floor test.

## A request after a start waits for the models held here (2026-11-15, FUTURE_WORK #460)

A split's drafter was chosen only from models in `split_models` (`engine_drafter::chosen`, `is_complete`; from what is on
the disk since #717, below),
and the startup pass (`background::spawn_model_autoload`) fills that map 2 s after the daemon starts, one
`check_and_load_model` a model. A request asked before then was planned as if this computer held nothing:
the 14B split to Australia found no drafter and wrote its whole reply a token a round. Every arm of `line292`
met it on its warm-up (5.8 tok/s against 34-45 with the drafter). Reproduced on purpose with the rig asking as
soon as the far peer is measured (`real_link.sh`, `SKIP_SCAN_WAIT=1`, `TAG=f460old`, 20:44Z): the first request
at 20:44:09.216 logged "no drafter this computer could load", the pass listed the drafter 0.31 s later, and
that reply ran at 6.1 tok/s.

**Now**: the daemon marks the models pending before its API serves (`ModelMgmt::note_local_models_pending`);
the pass holds the guard (`LocalModelsRegistered`) and drops it however it ends; `execute_request` waits on it
before any plan or drafter choice, at most `LOCAL_MODELS_REGISTERED_WAIT` (10 s), then plans without them as
before, with a warning. An anchor runs no pass and marks nothing; tests and tools start registered. Same rig,
fixed binary (`f460new`, 20:45Z): "DIAG: request waited for the startup pass to register this computer's
models" `waited_ms=2283`, no "no drafter" line, the warm-up guessed with the drafter.

**And since 2026-12-23 (#717) a drafter is what is on the DISK, registered or not.** `split_models` is filled by
`check_and_load_model`, which registers a model only where the graphics budget has room for it as its last part lands. By
that code a drafter fetched while its split's own layers fill the card is registered nowhere until the next start; this half
is read from the code, not seen in a log. An unload (the Models page, a deleted part) takes one off the list as well, and
that was seen: [0..5) of a 30B here, 4 GB of the card free, the 1.7B on the disk, and no drafter (`~/swarmllm-gate/n1224/moe30b.out`). This node's log holds ~9,000 lines of
"VRAM budget full — skipping auto-load" over its life; whether any split ran unguessed for it is not known. Now the choice
lists `ModelRegistry::models_held_whole_by` and checks the files of the one it takes (`SharedState::holds_whole_here`, the
request gate's own count, `parts_missing_here`), and the download pass asks the same before it fetches one. The wait above
stays: the registry is filled by the same startup pass. Never ask `has_complete_split_model` whether a model is HERE; it
answers whether one is registered to run whole. Test `a_drafter_on_the_disk_needs_no_registration`.

**The pass asks the card only for a model it loads.** It ran `compute_vram_budget` — an `nvidia-smi` run,
30-60 ms on WSL — for every model the registry names, and the registry holds every model the network has
announced: 40 on the rig's node, none held there, 1.75 of the 2.28 s waited. A model with no part here now
has only its geometry learned (`gguf_meta_for`, all `check_and_load_model` did for it before returning); a
part landing later is loaded by its own landing path with a fresh budget. Rebuilt with a line at the pass's
end and re-run (`f460end`, 21:09Z): the pass took 166 ms over the 38 models named (2 held here), and the first
request, waiting 662 ms, was let go 0.24 ms after the pass ended. (In `f460skip` the request came 9 s after the
pass and never waited; the held models were registered 0.12 s into the pass against 0.70 s before.)

**And the pass begins at once (2026-12-28).** It slept 2 s first "to let shard announcements propagate": written in
February, when it loaded what the network named. It registers only what lies here, so nothing it does read what those
two seconds brought, and every request after a start or an automatic update waited for them. Their only readers are
parts held here without their header or a side file, which are asked of other computers and of HuggingFace (a failed
side-file fetch is held off for ten minutes): those models go last, and the pass waits the 2 s before the first of
them. **A model is registered by what the card could ever give** (`auto_manage::vram_budget_ceiling`), not by what is
free on it that moment: nobody asks again for a model passed over here, and right after an update the last program's
model processes may still hold the card (Ollama's `waitForVRAMRecovery` waits up to 5 s for the same, 0.5-1.5 s
typical); a game open at the start had the same effect before. Registering loads nothing; a load asks the card itself.
Two more parts of a start went with it. Each held model's header was
parsed twice, once by `startup::restore_persistent_state` for its geometry and once by the pass for its template and
end tokens, one after another: now `split::HeaderCache` keeps the one parse, made four at a time (`read_ahead`). And
each held manifest was written to the database in a commit of its own, a wait for the disk apiece: now one
(`ModelRegistry::persist_manifests`). **Measured** (32 models held, no card, Ryzen 7 5800H, v0.3.365 against main,
alternating): launch to every model registered 5.9-6.0 s before, 1.7-1.9 now; the port answers after 1.4 s, 2.1-2.3
before; the pass alone 1,720-1,800 ms before, 350 now.
The daemon also kept every held model's whole vocabulary as strings from the start, and each split it led copied them
all. Only the coordinator of a split reads them (`pipeline::prompt::decode_tokens`): `SplitModelEntry::vocab` is now
`VocabularyOnDemand`, read off the header the first time and shared after (a read that failed is tried again, never
kept: an empty list would leave every later reply without a word). The program holds 424-430 MB with 32 models where it
held 668-670.
Test `a_start_registers_the_models_held_here_at_once` (red with the sleep), `a_start_reads_a_held_models_header_once`.

That run's first plan went `[0..24)` here, `[24..25)` on a third computer 263 ms away, `[25..26)` here again,
Australia — the drafter's room left 25 layers here (`room_for=Some(25)`) — and the wider `[0..26)` the next
request planned was placed beside the held `[0..24)` with 3 layers on the card (7.4 tok/s). Neither is #460's:
the room-leaving rung and this node's exemption from the once-a-chain bound predate it, and 30-odd first
requests after the pass on the old binary (`line292`, `wide292`, `lev292`, `rows292`) planned two segments.
FUTURE_WORK #463, closed 2026-11-16: the room's plan is now priced against the plain one (§ "The room's plan is
priced against the plan without it").

Prior art: llama.cpp's server answers 503 "Loading model" until its model is loaded; a Kubernetes readiness
gate holds traffic until a pod reports ready. Here the request waits rather than being refused: the wait is
seconds and bounded, and a refused request would be planned again without the half this computer holds.

**Tests**: `local_models_registered_tests` (3) — a node with no pass pending never waits, a request waits for
a pass still running only to its bound, and the pass ending wakes a waiting request at once.


**And for its peers' parts lists (2026-12-11, #575).** The models held HERE are registered within ~2 s; a peer's
parts list takes longer — the Australian holder's list of Qwen3.8-27B landed 5.1-6.4 s after each of seven
restarts on 2026-12-10, once 22 s — and the plan's wait for holders was the 1.5 s `DHT_ASSEMBLY_GRACE`. A 27B
split asked 3.7 s after a start (17:52:15Z) was refused at 17:52:17.735Z, "No reachable node holds layers 21-62
… the peer that held that piece has gone", 24 ms after that list arrived. **Now** a plan that failed for lack of
holders (`assembly_failed_for_lack_of_holders`) waits until `START_HOLDERS_WINDOW` (30 s) after this node
started, at least the grace (`holder_grace`), polling every 250 ms, so it is made the moment the list lands; a
model held here or whose holders are known is never held, and one the swarm cannot serve is answered when the
window closes. Prior art: Cassandra holds client traffic at a start until gossip settles (`Gossiper.waitToSettle`,
at least 5 s, CASSANDRA-4288); Petals' client builds no route before its first reading of the swarm. Not a global
readiness gate: most requests need no peer's list. A/B `SWARMLLM_START_HOLDERS_WAIT=0`; test
`a_plan_short_of_holders_just_after_a_start_waits_for_the_peers_lists` (red with the window off).
Live (`~/swarmllm-gate/ab575_1211/`, 18:43-18:47Z, arms by restart, the 27B asked at /health/ready): ON waited,
AU's list landed 20 s after that start and the plan was made 0.15 s later (hand-off, 4.82 tok/s); OFF refused
"layers 57-58" at 2.57 s, twice. A second ON arm waited the window out with AU's list unheard for 59 s (the fourth
restart in three minutes) and was answered short of memory — a plan that still fails at the window's end reports its
LAST attempt's failure, which inside the window may still be missing a holder's room as well as its parts.
Only a failure a holder heard later can change is waited through (`a_holder_heard_later_may_change`: no holder
known, or the known ones short of room); any other is answered at the attempt that found it — the pre-release
review's finding (2026-12-10): the retry had polled through every failure, harmless over 1.5 s, a held request over
30. How long a peer's list takes is how long its CONNECTION takes: a NAT'd peer is back when it redials this node
(28 of 29 connections to AU that day; its schedule 2-5 s, then 5 / 15 / 45 s) — this node's circuit dial to it
formed no connection (FUTURE_WORK #575's residual).

**A plan refused for ROOM in the window waits too (2026-12-21, #661).** The window was entered only by a first plan
with no holder; one whose known holders had no room was answered at once. Twice that evening the live node, asked ~20 s
after a restart, refused a 3B model "Not enough memory in the swarm" in ~150 ms: the one holder heard from had room
for 0 of 28 layers, the other — connected — listed its copy 4 s and 10 s later (878 parts go as two pieces, seconds
apart). **`router::distributed_exec::wait_for_holders`** is now the one answer to "does a first failure wait, and how
long": no holder known — the grace or the window's rest; known holders short of room — the window's rest, only inside
the window (after it the holders are settled and the refusal is the answer). A/B `SWARMLLM_START_WAIT_FOR_ROOM=0`;
test `a_plan_short_of_room_just_after_a_start_waits_for_the_peers_lists` (red with the old entry). Rig
(`~/swarmllm-gate/n1221/firsthour/` "start_room_rig", a 122B the swarm cannot fit asked 9 s after a restart, two
rounds an arm): on — the DIAG line, refused 22-26 s later at the window's end, its last plan reading "room for about
8 of its 48 layers"; off — refused in 0.4-3.8 s reading "about 3 of 48". The reading at 9 s was a third of the swarm.
## Inference Router Queue

`drain_queue` only fires on `RouterCommand::Submit` / `StreamSubmit` or
`queue_notify.notified()`. **Every code path that calls
`active_count.fetch_sub(1)` on completion MUST also call
`queue_notify.notify_one()`** — otherwise queued requests beyond the
per-tier cap (Bronze=¼ of `max_concurrent_requests`; while credits are dormant every request is `DORMANT_TIER` = Silver, i.e. ½) sit indefinitely
until a new Submit arrives. Four enforced sites:

- `ActivePipelineGuard::drop` (panic path) in `router/mod.rs`
- normal-completion arm in `dispatch_single`
- `execute_distributed_batch` spawn body + join-loop panic arm in
  `router/distributed_exec.rs`
- `BatchCleanup::complete_one` + `Drop` in `router/local_exec.rs`

Adding a new dispatch path that fetches active_count down without
notifying is a silent stall under load (gotcha #85).

## Scheduler Liveness Oracle

`inference/scheduler/mod.rs::gather_candidates` filters shard holders
against `connected_node_ids.contains(&node_id)` (skipping the local
node). `peer_registry` is intentionally preserved across mid-pipeline
disconnects (for reconnect attempts in `handle_connection_closed`'s
`in_active_pipeline` branch) so it's NOT the right oracle. Tests that
populate peers via `state.peer_registry.insert(...)` MUST also call
`state.connected_node_ids.insert(node_id.clone())` or the test peer
will be filtered out (gotcha #86).

## A reply a PEER generated is finalised here, not taken as it arrives

`inference::finalize_reply_text` is the single place reply text is finalised —
control-token scrub, leading `<think>` reasoning block, stop truncation, the
newlines that step strands. It has now been missed TWICE, and each time on the
commonest distributed shape of the day:

- **`pipeline::remote_generate`**, the path taken whenever ONE peer holds the
  whole model. A reasoning model asked over the swarm answered with its raw
  scratchpad while the same request answered locally came back clean (#634).
- **All three speculative coordinators**, which share one finaliser —
  `finish_speculative` — and gave it no stops at all. Filtering EOS *ids* is
  not finalising, so a control marker the tokenizer never declared as EOS
  reached the user as text, a `<think>` block came back as the answer, and a
  caller's `stop` was ignored outright. The n-gram one is the DEFAULT
  distributed path: a node holding nothing takes it for every request
  (2026-09-18, gotcha #643).

**`PipelineExecutor::reply_stops` is the single answer to "what stops end this
reply"** — the caller's own plus the template's, warmed by
`build_prompt_with_header` so the stops always describe the template the prompt
was built from. It is a value on the executor rather than a parameter because a
parameter is something seven call sites can get wrong, and the standard
distributed loop derived only the template half and never read
`sampling_params.stop` at all.

Finalise on the COORDINATOR, never by trusting the serving node: only the
coordinator covers peers on builds that never learned to strip anything, and the
helper is documented idempotent. **`remote_generate` is the one caller that
passes an EMPTY stop set** — there the peer ran the decode, applied the caller's
stops and its own template's, and reports what matched in `matched_stop_seq`, so
re-deciding it here against stops derived for a model this node may not hold can
truncate a reply the peer correctly kept. A coordinator that sampled the tokens
ITSELF has no such peer and must pass `reply_stops`.

An UNCLOSED `<think>` is still shown, and must stay that way: nothing knows
where an unfinished thought ends.

→ `docs/invariants/api-surfaces.md` § "A reply is finalised on the coordinator"

## A prompt longer than ONE peer serves is that peer's limit, not the request's (2026-09-25)

What a node serves is the model's context capped by ITS ceiling
(`max_seq_len_override`, else 8192), so peers disagree. `every_holder_would_refuse`
treats a length refusal as the request's own only at the MODEL's declared limit;
below it the coordinator bars the peer and fails over. **`error::longer_than_served`
writes the refusal and `error::served_context_refusal` reads it** — the wording is
wire format (every release since v0.3.101). Peers advertise
`NodeCapability::context_ceiling_tokens`; `SharedState::peer_served_context` is the
one reading, and a coordinator does not SEND a prompt pass to a peer that advertised
too short, nor pick such a standby. Running out ends on a 400 naming the other
machines' limit (`longer_than_the_swarm_serves`), never the 503 "too few machines".

**The whole-model path too** (`remote_generate`): its worker's "too long for
{model} … limit of W" names the window THAT node loaded, not the model's. Below
the declared context the coordinator bars the peer and returns
`SwarmError::LongerThanPeerServes` — 400-shaped, its own variant only so the
router re-plans it (`peer_serves_shorter_context`); a failed re-plan reports it
unless the re-plan's own answer is a 4xx (`report_after_a_replan`, one slot shared with the memory shortfall).

**Asked before the plan, not learned from refusals (2026-12-13, #590).** The failover above
skipped a peer that advertised too short only once a plan had put it in a segment; the plan
itself picked holders by speed, so a request learned the holders' limits one refusal at a
time. A 28,089-token prompt to `qwen3-30b-a3b-instruct-2507` was refused "at most 8192" for
layers 0-47 after 433 s, every holder in reach having advertised 8192 all along (field report,
2026-12-12; which waits the 433 s were was NOT reproduced — the refusal now comes before any
of them). **`scheduler::served_context`** is the one reading of what each part's holders in
reach serve — this node (its own worker shrinks, never refuses), a peer's advertised figure,
or a peer that has not said (unknown, never short) — over the reach `gather_candidates` plans
with (connected or relayed, in the request's scope). Three readers: `/v1/models`
(`context_reachable_holders_serve`: per part the best, over parts the least); the router,
which refuses a prompt no holder in reach of some part serves before planning
(`no_route_serves` → `longer_than_the_swarm_serves`, the words a failover's refusal reaches
the caller in); and `gather_candidates`, which leaves out a holder that has said less — but
never where it is the only way to its part, as an ejected peer (Envoy's panic threshold). Both
weigh only a COUNTED length (`PromptPlan::counted`, set only by `cached_prefix::plan_prompt`,
which counts every prompt estimated at 1,024 tokens or more): an estimate is off by enough to
refuse a prompt a holder would serve. The count needs the model's header, which a node holding
none of the model fetched only for the render, after the plan — `plan_prompt_off_thread` now
fetches it first (`SharedState::model_header_here`, the one bounded fetch). Test:
`a_counted_prompt_is_planned_onto_a_holder_that_serves_its_length` (the faster 8192 holder
loses a counted 20,000-token prompt to the slower 32768 one, keeps an estimated one, and is the
door's refusal once alone). Prior art: vLLM refuses a prompt past `max_model_len` before
scheduling it (`_validate_model_input`), OpenAI answers `context_length_exceeded` at the door;
a swarm has a limit per holder, so the door asks the holders.

**A refusal outranks the advertisement (2026-12-13, #598).** A computer advertises ONE ceiling for every model
(`context_ceiling_tokens`), and its worker may load a model with a smaller window (it shrinks a context its memory
cannot hold rather than refuse to load). On the live swarm (v0.3.343, 11:39-11:40Z) the Australian computer
advertised more than 40,191 tokens for Qwen3-30B-A3B and refused three successive turns (40,191, 35,581, 39,732) at
8,192 — the first after a 20 s load — because the refusal barred it for that request only, while `/v1/models` kept
listing 65,536. **`daemon::state::served_lengths::ServedLengths`** keeps the length each (computer, model) refused
past, 10 minutes, the lower figure standing while kept, written only by **`SharedState::note_peer_refused_past`**
(the hand-off's `longer_than_this_peer_serves`, a segment's and a stand-in's refusal in `distributed.rs`), and read
only inside **`SharedState::peer_served_context`**, which answers the lesser of the two — so the listing, the door and
the planner's filter all see it at once, through the reading they already share. The health tick drops aged figures.
Test: `a_holder_that_refused_a_length_is_planned_by_its_refusal_not_its_advertisement`. Prior art: path MTU discovery
(RFC 1191 § 6.3): a "fragmentation needed" names the size the path carries; the sender keeps it per path and ages it
after ~10 minutes, so a path that grew is found again — a worker loaded again with more room is found the same way.
What a change must keep: the refusal's figure is a fact the computer stated about ONE model; never apply it to the
computer's other models, never let it RAISE what is served, and never keep it past its age without a new refusal.

→ `docs/invariants/scheduling.md` § "A prompt longer than one peer serves"

## Single-source-of-truth helpers — Scheduling, routing and failover

Each names the ONE place a decision is made. A second implementation of any of
them is this codebase's most-repeated defect — see `.claude/rules/architecture.md`
§ "One invariant, N paths". **Read the topic file before changing one.**

Full evidence: `docs/invariants/scheduling.md`

- **`ModelProcessPool::serves_on_cpu` is the whole-model delegation precondition** — "would this request run on our processor": no usable card, told to use the processor, a build without CUDA, or a card the model does not fit.
- **A node holding every layer that would run the model on its processor lets the priced search compete with its fast path** — `assemble_pipeline_for` answers `serves_on_cpu` ONCE (a lazy `OnceCell`) and threads it into `gather_candidates`, which PRICES the local candidate rather than excluding it.
- **A peer's capacity for a prompt is weights PLUS that prompt's KV cache** — `scheduler::max_hostable_layers` takes `prompt_kv_bytes_per_layer` — the same arithmetic the worker charges at admission, f16 mirror included.
- **`inference::scheduler::delegation_target`** — the single decision to hand a WHOLE model to a peer rather than run it on this node's CPU.
- **`inference::router::distributed_exec::failure_is_penalty_worthy`** — gates `penalty_serve_failure` on (a) the assignment actually having had a remote segment and (b) the error not being locally attributable.
- **A peer that went silent is barred from THIS request's retry, and the retry happens** — every producer of `SwarmError::PeerUnresponsive` (the per-segment deadline in `pipeline/local.rs`, both fast-path arms in `remote_generate.rs`) calls `blacklist_holder_for_request` before returning, and `router::peer_went_silent` retries the variant by TYPE under `used_remote_segment`. Envoy's `previous_hosts` rule: a host that just failed is likely to keep failing, so the retry goes elsewhere or nowhere. A producer that bars nobody makes the retry wait the same deadline twice; a retry keyed on prose misses the producer whose words differ. → `docs/invariants/scheduling.md` § "A peer that went silent is barred from the retry"

**Moved from `arch-scheduling.md` § "Single-source-of-truth helpers — Scheduling, routing and failover" (rules-file trim):** **Where it answers yes and this node's card runs only part of the model, the search may cut ranges** (`scheduler::shares_what_its_card_cannot_hold`, #3 (j1)): partial ranges are otherwise off outside the boomerang (#180), and two computers holding the whole model then offered one indivisible range each — the 14B's split with a 3060 abroad (34-37 tok/s code, against 17-18 handed over) could not be planned.

From the rules file (moved 2026-11-29):

- - **`PipelineScheduler::local_speed_off_the_card`** — this node's speed for a model its card cannot hold whole (processor blended with the card by layer share: `ModelProcessPool::card_share_for_planning` → `split_tokens_per_sec`); the hand-off gate's baseline (`DelegationInput::local_cpu_tokens_per_sec`) and the search's local candidate where the loader would not split (#129) read it.
- - **`ModelProcessPool::serves_on_cpu`** — the whole-model delegation precondition, and the fast path's: "fits the card" only with no layer on the processor (`whole_model_on_card`: `holds_gpu_memory` AND `!short_of_the_card`).
- **Where it answers yes and the card runs only part, the search may cut ranges** (`scheduler::shares_what_its_card_cannot_hold`, #3 (j1); partial ranges are otherwise off outside the boomerang, #180), also where each candidate's CARD stops (`card_layers`, `MAX_SUBRANGE_VERTICES`).
- A/B `SWARMLLM_SPLIT_BESIDE_CARD=0`. → § "A computer short of its card shares the rest"
- - **A peer's capacity for a prompt is weights PLUS that prompt's KV cache** — weights at **`scheduler::weight_bytes_per_layer`** (less tensors its loader keeps in host memory where the peer runs on its card, `GgufTensorMeta::host_resident_bytes`, #296), in the bound, the published room, the booking and `allocate_offline`; a load's price keeps the file's figure.
- - **`RequestTrace::finish_from`** — the one reading of a result as its outcome on every router completion path (a reader that left is `Cancelled`).
- **`router::failure_worth_listing`** — what diagnostics list as a failure (never a reader who left). → § "A request its reader stopped is cancelled, not failed"

## A request its reader stopped is cancelled, not failed (2026-10-15)

A tester pressed Stop after 30 s of an embedding model repeating one word. The
node logged `outcome=error tokens=0` at warn, and its diagnostics listed the
request among "recent inference failures" as "served peer <its own id>"
(field report 2026-10-15). A day later the same list told another tester to
"suspect that peer" for two of their node's OWN memory refusals — each split
named the peer it ran through (report #037). A listed failure now carries
`RequestFailure::peer_may_be_at_fault`, the penalty's answer
(`failure_is_penalty_worthy`, never a second reading of the error); one that is
not is shown "(not that peer's doing)" and left out of the repeated-peer note
(FUTURE_WORK #288). Three things were wrong the first time, each in its own place:

- **The outcome.** Three router completion paths (`dispatch_single`, the
  batched local and distributed paths) each mapped a result to an outcome with
  `Err(_) => Error(kind), 0, 0`. `Outcome::Cancelled` existed and nothing wrote
  it. `RequestTrace::finish_from` is now the one mapping: an error that is
  `cancel::is_request_abandoned` is `Cancelled`, and any failure counts the
  tokens its reader was shown (`streamed_so_far`, read before `mark_finished`
  clears it) instead of zero.
- **The level.** `REQUEST_ABANDONED` is a `ServiceUnavailable` by design (it is
  penalty-exempt and the router does not retry it), so `failure_log_level`
  gave it a warning; it now answers `Info` for it.
- **The list.** `router::failure_worth_listing` decides what the diagnostics
  keep: never a request whose reader left; and the server it names is the first
  segment a PEER ran — the plan's first segment, which it used to take, is this
  node on every local plan.

Tests: `a_request_its_reader_left_is_cancelled_with_what_it_was_shown`,
`a_request_its_reader_left_is_logged_as_information` — each red with its half
of the fix removed.

**What was left of it (2026-12-24, #724).** Everything above reads the ERROR, and most stopped replies do not end in one:
eight loops look at the request's flag between two tokens and return what they had written as an `Ok` with `"stop"`. Three
days of one node's log held five such replies written by a computer elsewhere, and each was read four ways it should not be:

- **The volunteer lost trust.** A hand-off's token count rides on the peer's last message, which a stopped reply never
  gets, so the text came back beside a count of 0 and `check_distributed_result` called it malformed: -0.1 for the one
  peer that served it, each time its reader pressed Stop. `ResultCheck::StoppedByItsReader` pays nobody and doubts nobody,
  and forgives nothing either (`note_peer_completed_request`): that peer finished nothing.
- **A Stop during a re-send was a failed delivery** (`record_peer_delivery(.., false)` and `ReplyTruncated`).
- **It was a finished reply in the figures.** `Outcome::Ok` feeds `ReplyLengths`, which prices the model's next split by how
  long its replies run, and the latency samples.
- **Stop before the first word said "Inference failed"** to the person who pressed it (`finalize_request`'s notice).

`cancel::reader_left(request, err)` is the one answer, read from the request's FLAG; `RequestTrace::finish_from`,
`check_distributed_result` and `failure_worth_listing` take the request or the answer as a REQUIRED argument. A local stream
whose reader left returned without closing its trace at all; it goes through `SharedState::publish_left_by_its_reader`.
The flag itself had a hole: the OpenAI stream set it for a closed connection and not for a reader that stopped READING one,
nor for one gone before the stream began. Both surfaces' stream tasks now hold `api::CancelOnDisconnect` until the reply has
ended, so no way out can forget it (`a_stream_whose_reader_left_is_cancelled_however_it_left` and its Anthropic sibling).

Found beside it: a hand-off whose channel CLOSED after some tokens (its send failed late, no ACK came) was handed over as a
finished reply. `StreamReassembler::may_stand_as_it_is` is the one answer for it and for the timeout arm; it is now
`PeerUnresponsive`, so the router continues it. And `inference_requests_total` was raised in `finalize_request` as well as in
`publish_request_trace`: every request the router answered counted as two, since 2026-07-30.

Prior art: vLLM ends such a request with `FinishReason.ABORT`, apart from its finished ones; BOINC marks no host for a
workunit the project itself cancelled. Tests: `a_reply_its_reader_stopped_is_neither_paid_nor_doubted`,
`a_reply_its_reader_stopped_is_not_a_finished_one_nor_a_failure`,
`a_stream_cut_before_its_last_message_is_counted_and_never_finished`.

## Moved from arch-scheduling.md (rules-file trim)

**Moved from `arch-scheduling.md` § "A peer advertises the memory it will HONOUR, not the memory it has" (rules-file trim):** **It is asked FOR a model** (REQUIRED `model_id`, #447): the stated room plus what the peer's idle workers of OTHER models give way (`ResidentModelLayers::gives_way`, summed by `NodeCapability::given_way_for`) — on the card, beside it (`processor_beside_card(model_id)`) and in `card_free_for_mb(model_id)`; never the model's own worker. **A card node's machine memory is offered BESIDE its card (2026-10-25)**: `machine_room_beside_card_mb` + `processor_tokens_per_sec_7b`, read only through **`NodeCapability::processor_beside_card`**, added to the card's bound by `scheduler::layers_beside_card` and recorded as `NodeCandidate::card_layers` — for a warm peer, the layers its card RUNS (`ResidentModelLayers::card_layers` ← **`WorkerHandle::layers_on_card`**, range by range as each was placed, the one figure this node's `card_share_for_planning` reads too — a worker holding PART of a model too big for the card, all of it on the card, reads `(its card layers + the card's room for more, the model's)`, never "one device": read so, the layers its card held were priced at the processor's speed after the first split here, 2026-11-13 — and never its held layers alone: growth lands on the card, and read so the first split's 4 layers here priced every later one off the card, #3 (j11)), never every layer it holds, and never more than its whole card holds (an older peer's word; #361). A MEASURED decode figure is that blend already, so its prompt is divided by the range's per-device ratio (`parallax::prompt_speedup_over`), never the card's 40 alone (#430 (a): a 27B's prompt priced 21 s, read for 10 min). **A machine's back-to-back segments are ONE run there** (`merge_contiguous`): each is priced with the run before it ahead on the card, **`parallax::layers_ahead_in_run`** → `vertex_cost_as`'s REQUIRED `ahead`, in the search's DP and `chain_cost_terms` alike — priced per piece, a 14B cut in three read 45 of its 48 layers on a 23-layer card and undercut every split (2026-10-29). **A chain that is ONE machine from layer 0 to the last is its whole-model vertex, never pieces** (`route_over`, every pass, where that vertex is offered): each piece was charged a split's rounds, the vertex every pass, and this node's 14B in two pieces undercut "Start and finish"'s route abroad at 0.78 of its own whole price (2026-11-14). 

## A range that runs partly on a card is priced per device

(Written 2026-11-17: `arch-scheduling.md` had pointed here since 2026-10-25, and the section did not exist. Source:
commit `25bc290b0` and the issues the rule names.)

**What it replaced.** A computer with a graphics card offered a split only its card's memory, so a busy 12 GB card
offered room for two layers of a 70B while 24 GB of the machine's own memory sat unused, and the split could not be
planned. And the planner priced a node's whole range at ONE blended speed: holding the first 17 layers of a 70B, 12 of
which fit its card, this computer was priced as if it ran all 80 mostly on its processor, and a slower computer in
another country was given those layers.

**The rule.** A card node states the memory beside its card and its processor's speed
(`NodeCapability::processor_beside_card`: `machine_room_beside_card_mb`, `processor_tokens_per_sec_7b`; both optional,
so an older computer is planned as before), and a range is priced on the device each layer runs on
(`NodeCandidate::layers_by_device`): its first `card_layers` at the card's speed, the rest at the processor's. For a
warm peer `card_layers` is what its card RUNS (`ResidentModelLayers::card_layers` ← `WorkerHandle::layers_on_card`,
#3 (j11)), never every layer it holds and never more than its card (#361). A measured decode figure is already that
blend, so its prompt figure is divided by a ratio of the same blend (`parallax::prompt_speedup_over`, #430 (a), #707).

### A prompt beside a card is priced as the card reads it (2026-12-23, #707)

**What it replaced.** Until a computer has read a long prompt for this node, its prompt is priced from its time per
written token over a ratio of its device class. Two parts of that were wrong for a split:
1. A layer beside the card had the ratio of a processor, 4.5, measured on machines with no card. Beside one it reads
   nothing: a piece of `PROMPT_ON_CARD_MIN_TOKENS` tokens or more copies its weights to the card once and multiplies there
   (#138). Writing a token reads the same weights once from the machine's memory, so the ratio is a piece's tokens × the
   card link's speed over the memory's, whatever the model: `PREFILL_SPEEDUP_BESIDE_A_CARD`, 100, beside the card's own
   arithmetic for every layer. Measured in Australia: 34-44 ms a layer and piece for the 14B, ~37 for the 27B with 12 of
   42 layers beside the card, ~100 with 31 (the card held another model). A mixture-of-experts layer keeps 4.5: its share
   is what ONE token reads, and a piece copies nearly every expert (16 times as much for 8 of 128); unmeasured.
2. A split's time per token is a whole round trip, link included, and was multiplied by the prompt's tokens. The trip is
   taken out first (`decode_figure_off_our_link`, which only a whole hand-off asked until then), never under the prior.

**What it cost.** The 14B's `[13..40)` in Australia, 18 of 27 layers on its card because another user's model held the
rest: a 2,025-token prompt was priced 90 s and the first word took 4.0. A route priced so is not taken, so nothing times
it; figures per computer are not kept across a restart, so every start began there.

**Checked against what computers did** (`~/swarmllm-gate/n1223eve/replay707.py`: this node's plans since 2026-11-14 priced
again by both formulas, no measured prompt rate used, against each far segment's own time). 52 whole reads of 1,000+
tokens: priced over real 3.84 at the median and 15.9 at the ninth decile before, 1.16 and 3.1 after. 18 pieces with
layers beside the card (16 of them the 27B): 17.5 before, 1.85 after, at the least 0.58. 130 pieces all on a card: 74 were off by over 2x either way, 42 after;
33 were priced under half before and the same 33 after. ⚠ The replay is the formula in Python, not this code.
On the link (`price707.py`, one CUDA build, a ~2,000-token prompt right after a start, one pass a shape): `[13..40)` in
Australia priced 2.1 s, first word 3.0; `[25..40)` 1.9 and 2.5. The arm with the switch at `processor` is void: Australia's
card was held by another model and it read 12-30 s a piece, its card said to hold 40 layers by a word 12 s old. That is the
input being late, which both prices share; the rate it was timed at had put the price right by the next plan.

**Why the reads that set the old ratio no longer count.** #430's 27B (2026-11-08, 25 of 64 layers on the card) gave no
word in 602 s and the same request took 63 s on 11-18. Until v0.3.343 (2026-12-13) a card copied such a layer's
feed-forward once per small BLOCK; since then once a piece, 512 tokens at a time. No computer two releases behind stays
connected, so none here reads the old way. Why 11-08 gave nothing at all is not known.

**What a change must keep.** Never over the old price (a computer out of card memory reads on its processor). A prompt under
32 tokens is not copied for. A measured prompt rate and a hand-off's floor overrule all of it. A machine with no card keeps
4.5. A/B `SWARMLLM_PROMPT_BESIDE_CARD=processor`. Test `a_prompt_beside_a_card_is_priced_as_the_card_reads_it`.

**Prior art.** llama.cpp copies host-held weights to the card for batches of 32 and more (`GGML_OP_OFFLOAD_MIN_BATCH`);
Petals times `forward_rps` apart from `inference_rps`.

**A copy loaded processor-first is priced where its card layers are** (2026-11-18, #461 (4)). A far range's
processor now takes the range's FIRST layers (`hybrid::RunPlace::Start`, `inference.md`), so a held copy `[20..48)`
with 22 on its card holds `[26..48)` there, and a slice `[30..48)` of it runs all on the card — card-first it read
12 of 18. `NodeCandidate::processor_run_first` says which order a candidate loads in (this node by its switch, a peer
by `features::PROCESSOR_RUN_FIRST`), and `layers_by_device` places a HELD copy's card layers by it; a copy starting
the model fills its card from layer 0 either way. A FRESH run keeps the card-first count: the planner prices a
machine's run piece by piece (`ahead`, `parallax::layers_ahead_in_run`), and a piece does not know where its run
ends, so it cannot say which of its layers a processor-first load leaves on the processor. A first version placed
every piece as the run's end, and a 32-layer model held whole with 12 on its card was priced as running 20 there
(`a_card_short_of_the_whole_model_shares_the_rest_with_a_peers_card` failed: this node kept 20 layers, 8 of them
on its processor). A run holds `min(width, card)` on its card in either order and a token's time only sums its
layers (`split_tokens_per_sec`), so the counts price a fresh run exactly. Test
`a_copy_loaded_processor_first_is_priced_where_its_card_layers_are`.

**A mixture-of-experts layer beside the card is its card's, but for the experts a token reads (2026-11-20,
FUTURE_WORK #481 (1)).** The pool's `card_split` keeps a MoE segment too big for the card ON the card with the
fewest layers' routed experts in the machine's memory (`ExpertsInRam`, #138 (3)) whenever the rest fits, so a
"layer beside the card" of such a model runs its attention, router and shared expert on the card and reads only the
experts a token is routed to on the processor. Priced as a whole processor layer, Qwen3.6-35B-A3B on the Australian
3060 holding it whole read 1.39 ms a layer where it delivers ~0.7, and the 35 tok/s hand-off lost to a 4.5 tok/s
split (`tier_1119r`). **`NodeCandidate::decode_ms_by_device`** is the one split of a range's decode by device: a
layer beside the card is the processor's whole for a dense model, and for a MoE model the card's prior × (1 − s)
plus the processor's × s, where s is the routed experts' share of what a token reads
(**`GgufTensorMeta::active_expert_share`**, the tensors `split::routed_expert_bytes` counts at `expert_used_count /
expert_count`; `scheduler::experts_share_for` → `NodeCandidate::experts_share`). `prior_ms_per_layer_over` sums
it; `parallax::prompt_speedup_over` reads each part of a MoE model's at its own device's prompt ratio (#707). No wire field: a MoE model's
layers beside a card are experts-in-RAM layers wherever the loader could place the rest on the card. Prior art:
Fiddler (Kamahori et al. 2024, arXiv 2402.07033) keeps the non-expert weights on the card and prices an expert in
system memory as the processor reading its weights once a token; llama.cpp's `--n-cpu-moe` and kTransformers are
the same layer-wise hybrid. A/B `SWARMLLM_MOE_BESIDE_PRICE=processor` (every layer beside a card the processor's,
as before). Tests `a_moe_layer_beside_the_card_is_priced_by_the_experts_a_token_reads` (red with the MoE arm
dropped), `a_token_reads_the_experts_it_is_routed_to_and_the_layers_whole`.

From the rules file (moved 2026-11-29):

- **`NodeCapability::memory_for_model_layers_mb` is the single answer to "how much memory can this peer give a model's layers"**; `ram_model_budget_mb` is a card-less node's figure.
- It (`vram::live_headroom_mb`) is never more than the worker's admission honours (`kv_budget::device_free_margin_bytes`; #219) and is asked FOR a model (REQUIRED `model_id`, #447): stated room plus what idle workers of OTHER models give way (`ResidentModelLayers::gives_way`, `NodeCapability::given_way_for`), never the model's own worker.
- **A card node's machine memory is offered BESIDE its card**: read only through **`NodeCapability::processor_beside_card`** (`machine_room_beside_card_mb` + `processor_tokens_per_sec_7b`), added by `scheduler::layers_beside_card`, recorded as `NodeCandidate::card_layers` — for a warm peer the layers its card RUNS (`ResidentModelLayers::card_layers` ← **`WorkerHandle::layers_on_card`**; #3 (j11)), never every layer it holds, never more than its card (#361).
- A range is priced PER DEVICE — **`NodeCandidate::layers_by_device`**: `card_layers` of the run at the card's speed (a held copy's placement for a run it serves without a load: `HeldRange::covers_without_a_load` — its LAST layers where the holder loads a far range processor-first, `NodeCandidate::processor_run_first`, #461 (4); a fresh run is counted from its start in either order, since a piece cannot know where its run ends and the run's total holds; A/B `SWARMLLM_SLICE_PLACEMENT=start`), the rest at `processor_tokens_per_sec`, never one blended speed — except a mixture-of-experts layer beside the card, which its loader keeps ON the card with its routed experts in memory: card prior × (1 − s) + processor's × s, s the routed experts' share of a token's reads (**`NodeCandidate::decode_ms_by_device`**, the one split by device; `GgufTensorMeta::active_expert_share`; #481 (1), Fiddler; A/B `SWARMLLM_MOE_BESIDE_PRICE=processor`).
- **A chain that is ONE machine from layer 0 to the last is its whole-model vertex, never pieces** (`route_over`).

## A computer's speed is this node's own steps or that computer's own word (2026-12-23, #708)

**The rule.** `peer_speed::ModelSpeed` holds what THIS node timed (`record_peer_segment_latency`), and beside it what the
computer said of itself (`HopTimings`, `OwnDecodeSpeed`, its stated speeds). What a third computer timed of it enters
nothing and is passed on by no one: `NodeCapability::observed_latencies` is sent empty, emptied on arrival
(`capability_as_kept`) and read nowhere.

**What it replaced.** Each node gossiped its ms per layer of up to 32 others, and a receiver folded each figure into its
own EMA at 0.3 x the sender's trust (`merge_ranking_sample`, since 2026-04). 2026-08-19 stopped such a figure from
ranking a computer this node had never timed (a 4050 priced 13x over a processor 25x slower), and left two ways in:

- **It moved figures this node HAD timed.** On 2026-12-23 the 3060 in Australia, timed at ~10 ms a layer of a 14B (17
  steps), stood at 289 twenty-two minutes later after at most two more steps of its own. Watched with no request
  running (`/api/admin/performance` every 3 s): 289.2 -> 286.1, the sample count 19 throughout.
- **It put off the expiry.** Each merge reset `updated_at`, so `RANKING_STALE_AFTER` (10 min) never came: that figure was
  still in use 22 minutes after the last step.

And it echoed: a node gossiped the MERGED figure as its own, so an old number went round between nodes with nothing newly
timed behind it.

**What it priced.** A mixture-of-experts 30B's first long prompt over TH-AU: 55.8 s for a first word at 11.6. The far
card's figure read 10.35 ms a layer after 7 steps that alone average 6.0; a gossiped seed of ~60 fits the excess
(worked out, not logged). It had looked like the mixture-of-experts prompt ratio (#3 (g)); once this node had timed a
prompt there, the next five were priced 1.07-1.51x of their first word.

**Read on the live node (2026-12-23, TH-AU, the 14B, each figure read every 3 s, nothing asked meanwhile).** New build,
690 s: neither computer's figure moved, and both expired between 600 and 646 s after the last step (17 own steps each).
Old build, 640 s: nothing moved either — no computer on the swarm timed one of these two in that window — so this shows
the new rule holding, not the old fault coming back (`~/swarmllm-gate/n1223eve/watch708.out`).

**Prior art.** CONFIDANT (Buchegger & Le Boudec, EPFL IC/2003/50): only first-hand observations are published; ratings
built from others' reports are never disseminated. Petals' client pings the servers it routes over itself.

**Guards.** `a_speed_another_computer_timed_prices_nothing_here`,
`a_figure_stands_still_between_our_own_steps_and_expires_after_the_last`.

## A plan is checked again after a wait (2026-12-26, FUTURE_WORK #784)

A split is planned from what computers say they hold. A question for Qwen3.6 35B on the real network (v0.3.362) then waited 109 s for its head to say it would not lead;
19 s into that wait another computer of the plan had given back a part and announced it, the registry here had dropped the claim, and the plan was driven all the same:
28 s until the chained prompt failed on the missing layer, 5 s more to fail again without the chain, then a new plan. The question ended at its 240 s limit without a word.

After a head's refusal, `PipelineExecutor::plan_lost_a_part` asks the registry whether every other computer of the plan still holds every part its run reads
(`shard_layout::part_serves_layers`); where one does not, the attempt ends as `SegmentFailoverExhausted` and the router plans again. The refusal is noted
against the head first, so the new plan does not ask it again. Prior art: Petals makes its route anew when a session fails to open; gRPC-Go picks again for a waiting call and
checks the transport is ready at the moment it is used. Test `a_plan_is_not_driven_once_a_part_of_it_was_given_back`.

That head took 109 s to say no: it had loaded its first run of the plan, layers 0-4, and then lacked the memory for its second, 30-40. Both are weighed before the first loads since (#785,
`docs/invariants/memory.md` § "A split's local segments are admitted together").
